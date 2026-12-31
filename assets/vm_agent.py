#!/usr/bin/env python3
"""Minimal zero-dependency stdlib in-VM helper for ColabGlide.

Uploaded to /tmp/cg_agent.py inside a Google Colab runtime to handle:
  - Detached job launch + atomic exit receipt (/usr/lib64-nvidia LD_LIBRARY_PATH)
  - Monotonic dead-man's switch calling http://$TBE_RUNTIME_ADDR/unassign when host beats stop
  - Stateless SSH log/dirty-checkpoint follower (never self-refreshes host heartbeat)
  - Verify-before-unpack SHA-256 tar.gz push and finalized-only tar.gz pull over colab ssh
"""

import glob
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

SD = Path("/tmp/colabglide")
LOG = SD / "job.log"
PID = SD / "job.pid"
REC = SD / "receipt.json"
BEAT = SD / "heartbeat.txt"
PULL_ACTIVE = SD / "pull_active.txt"
TBE = SD / "tbe_addr.txt"
DRAIN = SD / "drain"
DONE = SD / "done"
OFF = SD / "follow.offset"
HASH_CACHE = SD / "hash_cache.json"
DELTA_MANIFEST_ENTRY = ".colabglide_delta_manifest.json"
SKIP_PREFIXES = (".tmp", ".staging")
SKIP_SUFFIXES = (".tmp", ".part", ".partial")


def read_text(path: Path) -> str:
    return path.read_text("utf-8", "ignore").strip() if path.is_file() else ""


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".cg_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def find_tbe() -> str:
    direct = os.environ.get("TBE_RUNTIME_ADDR", "").strip() or read_text(TBE)
    if direct:
        return direct
    for proc_env in glob.glob("/proc/*/environ"):
        try:
            for kv in Path(proc_env).read_bytes().split(b"\x00"):
                if kv.startswith(b"TBE_RUNTIME_ADDR="):
                    val = kv[17:].decode("utf-8", "ignore").strip()
                    if val:
                        return val
        except OSError:
            continue
    return ""


def post_unassign(tbe: str) -> None:
    if not tbe:
        return
    url = f"http://{tbe}/unassign"
    # Bypass HTTP_PROXY so link-local/private TBE_RUNTIME_ADDR is never hijacked by proxy env vars.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(3):
        try:
            req = urllib.request.Request(
                url, data=b"", method="POST", headers={"Content-Length": "0"}
            )
            with opener.open(req, timeout=10) as resp:
                resp.read()
                if 200 <= getattr(resp, "status", 200) < 300:
                    return
        except Exception:
            time.sleep(2.0)


def iter_finalized(base: Path):
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.lower().startswith(SKIP_PREFIXES))
        for fn in sorted(files):
            full = Path(root) / fn
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            parts = Path(rel).parts
            if any(p.lower().startswith(SKIP_PREFIXES) for p in parts):
                continue
            if parts and parts[-1].lower().endswith(SKIP_SUFFIXES):
                continue
            yield full, rel


def ckpt_fingerprint(ckpt_dir: Path | None) -> str:
    if not ckpt_dir or not ckpt_dir.is_dir():
        return ""
    rows = []
    for full, rel in iter_finalized(ckpt_dir):
        try:
            st = full.stat()
            rows.append(f"{rel}|{st.st_size}|{st.st_mtime_ns}")
        except OSError:
            continue
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:24] if rows else ""


def cmd_watchdog(lease_ttl: float, post_ttl: float) -> None:
    tbe = find_tbe()
    last_beat_val = read_text(BEAT)
    last_pull_val = read_text(PULL_ACTIVE)
    last_beat = time.monotonic()
    last_pull_at = 0.0
    rec_at: float | None = None
    poll = min(5.0, max(1.0, lease_ttl / 10.0))
    while True:
        time.sleep(poll)
        now = time.monotonic()
        # Only host-driven renewals advance BEAT; never updated by in-VM follow.
        cur_beat = read_text(BEAT)
        if cur_beat and cur_beat != last_beat_val:
            last_beat_val = cur_beat
            last_beat = now
        # Active checkpoint download advances PULL_ACTIVE only while bytes drain to host.
        cur_pull = read_text(PULL_ACTIVE)
        if cur_pull and cur_pull != last_pull_val:
            last_pull_val = cur_pull
            last_pull_at = now
            last_beat = now
        if REC.is_file():
            if rec_at is None or (last_pull_at > 0.0 and now - last_pull_at < 30.0):
                rec_at = now
            if now - rec_at >= post_ttl:
                post_unassign(tbe or find_tbe())
                return
        if now - last_beat >= lease_ttl:
            post_unassign(tbe or find_tbe())
            return


def cmd_run(payload_path: str) -> None:
    cfg = json.loads(Path(payload_path).read_text("utf-8"))
    env = os.environ.copy()
    for k, v in cfg.get("env", {}).items():
        env[str(k)] = str(v)
    if Path("/usr/lib64-nvidia").is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        if "/usr/lib64-nvidia" not in [p for p in prev.split(":") if p]:
            env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{prev}" if prev else "/usr/lib64-nvidia"

    cwd = cfg.get("cwd") or "/content"
    Path(cwd).mkdir(parents=True, exist_ok=True)
    if cfg.get("remote_ckpt"):
        Path(cfg["remote_ckpt"]).mkdir(parents=True, exist_ok=True)
    SD.mkdir(parents=True, exist_ok=True)

    rc = 0
    with open(LOG, "ab", buffering=0) as log_fh:
        for stage, cmd in (("setup", (cfg.get("setup_cmd") or "").strip()), ("train", cfg["cmd"])):
            if not cmd:
                continue
            if DRAIN.is_file():
                write_atomic(
                    REC,
                    json.dumps(
                        {"exit_code": 0, "stage": stage, "done": DONE.is_file(), "drained": True}
                    ),
                )
                return
            log_fh.write(f"[colabglide] {stage}: {cmd}\n".encode())
            proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd=cwd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            write_atomic(PID, str(proc.pid))
            rc = proc.wait()
            if stage == "setup" and rc != 0:
                write_atomic(
                    REC,
                    json.dumps(
                        {
                            "exit_code": rc,
                            "stage": "setup",
                            "done": False,
                            "drained": DRAIN.is_file(),
                        }
                    ),
                )
                return
        write_atomic(
            REC,
            json.dumps(
                {
                    "exit_code": rc,
                    "stage": "train",
                    "done": DONE.is_file(),
                    "drained": DRAIN.is_file(),
                }
            ),
        )


def cmd_start(payload_path: str) -> None:
    SD.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(payload_path).read_text("utf-8"))
    tbe = find_tbe()
    if tbe:
        write_atomic(TBE, tbe)
    for stale in (REC, DRAIN, DONE, PID, OFF, PULL_ACTIVE, HASH_CACHE):
        stale.unlink(missing_ok=True)
    LOG.write_bytes(b"")
    write_atomic(BEAT, "host-0")
    init_ckpt = Path(cfg["remote_ckpt"]) if cfg.get("remote_ckpt") else None
    init_fp = ckpt_fingerprint(init_ckpt)
    ttl = float(cfg.get("lease_ttl_secs", 480.0))
    pttl = float(cfg.get("post_exit_ttl_secs", 300.0))
    for args in (["watchdog", str(ttl), str(pttl)], ["run-wrapper", payload_path]):
        subprocess.Popen(
            [sys.executable, __file__, *args],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"CG_STARTED tbe={bool(tbe)} lease_ttl={int(ttl)} init_fp={init_fp}", flush=True)


def cmd_follow(ckpt_str: str, poll_s: float, max_secs: float, host_beat: str, acked_fp: str) -> None:
    SD.mkdir(parents=True, exist_ok=True)
    # Write the host-supplied monotonic beat token ONCE per host-initiated slice.
    # If the host sleeps/crashes/loses network, no new slice starts and watchdog fires.
    if host_beat:
        write_atomic(BEAT, host_beat)
    ckpt = Path(ckpt_str) if ckpt_str else None
    off_txt = read_text(OFF)
    off = int(off_txt) if off_txt.isdigit() else 0
    # Seed baseline strictly from the host-acknowledged fingerprint for at-least-once delivery.
    last_fp = acked_fp
    need_nl = False
    slice_end = time.monotonic() + max(5.0, max_secs)

    def flush_log(limit: int) -> None:
        nonlocal off, need_nl
        if not LOG.is_file():
            return
        with open(LOG, "rb") as fh:
            fh.seek(off)
            chunk = fh.read(limit) if limit > 0 else fh.read()
        if chunk:
            off += len(chunk)
            write_atomic(OFF, str(off))
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            need_nl = not chunk.endswith(b"\n")

    def emit_ctrl(msg: str) -> None:
        nonlocal need_nl
        if need_nl:
            sys.stdout.buffer.write(b"\n")
            need_nl = False
        sys.stdout.buffer.write((msg + "\n").encode())
        sys.stdout.buffer.flush()

    while True:
        flush_log(65536)
        fp = ckpt_fingerprint(ckpt)
        if fp and fp != last_fp:
            last_fp = fp
            emit_ctrl(f"[CG_CKPT_DIRTY] fp={fp}")
        if REC.is_file():
            flush_log(0)
            emit_ctrl(f"[CG_RECEIPT] {read_text(REC)}")
            return
        if time.monotonic() >= slice_end:
            emit_ctrl("[CG_SLICE_DONE]")
            return
        time.sleep(min(2.0, max(0.3, poll_s)))


def _signal_pid(pid: int, sig: int) -> bool:
    for kill_fn in (getattr(os, "killpg", None), os.kill):
        if kill_fn is None:
            continue
        try:
            kill_fn(pid, sig)
            return True
        except ProcessLookupError:
            return True
        except OSError:
            continue
    return False


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cmd_drain(grace: float) -> None:
    SD.mkdir(parents=True, exist_ok=True)
    write_atomic(DRAIN, "1")
    signaled_pid: int | None = None
    deadline = time.monotonic() + max(1.0, grace)
    while time.monotonic() < deadline:
        if REC.is_file():
            print(f"CG_DRAINED_RECEIPT={read_text(REC)}", flush=True)
            print("CG_DRAINED_CLEAN", flush=True)
            return
        pid_txt = read_text(PID)
        pid = int(pid_txt) if pid_txt.isdigit() else None
        if pid is not None and pid != signaled_pid:
            if _signal_pid(pid, signal.SIGTERM):
                signaled_pid = pid
        time.sleep(0.5)
    if REC.is_file():
        print(f"CG_DRAINED_RECEIPT={read_text(REC)}", flush=True)
        print("CG_DRAINED_CLEAN", flush=True)
        return
    pid_txt = read_text(PID)
    final_pid = int(pid_txt) if pid_txt.isdigit() else signaled_pid
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    if final_pid is None or not _signal_pid(final_pid, sigkill):
        sys.exit("drain failed to deliver SIGKILL to remote training PID")
    confirm_end = time.monotonic() + 5.0
    while time.monotonic() < confirm_end:
        if REC.is_file():
            print(f"CG_DRAINED_RECEIPT={read_text(REC)}", flush=True)
            print("CG_DRAINED_FORCED", flush=True)
            return
        if not _pid_exists(final_pid):
            print("CG_DRAINED_FORCED", flush=True)
            return
        time.sleep(0.25)
    if REC.is_file():
        print(f"CG_DRAINED_RECEIPT={read_text(REC)}", flush=True)
        print("CG_DRAINED_FORCED", flush=True)
        return
    if not _pid_exists(final_pid):
        print("CG_DRAINED_FORCED", flush=True)
        return
    sys.exit(f"drain failed to confirm termination of PID {final_pid} after SIGKILL")


class _HeartbeatReadWrapper:
    """Wraps an open archive file so getmembers() and multi-GB extractall() keep host watchdog alive."""

    def __init__(self, inner):
        self._inner = inner
        self._last_pulse = time.monotonic()

    def _maybe_pulse(self) -> None:
        now = time.monotonic()
        if now - self._last_pulse >= 2.0:
            self._last_pulse = now
            try:
                sys.stderr.buffer.write(b"[cg_unpack]\n")
                sys.stderr.buffer.flush()
            except OSError:
                pass

    def read(self, size: int = -1) -> bytes:
        data = self._inner.read(size)
        if data:
            self._maybe_pulse()
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._inner.seek(offset, whence)

    def tell(self) -> int:
        return self._inner.tell()

    def close(self) -> None:
        self._inner.close()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return self._inner.seekable()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def cmd_push(dst_dir: str) -> None:
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    tmp_dir = "/tmp" if Path("/tmp").is_dir() else None
    fd, tmp = tempfile.mkstemp(dir=tmp_dir, prefix="cg_push_", suffix=".tgz")
    try:
        # Single-pass streaming SHA-256 using a 76-byte sliding tail buffer (zero full-disk re-read).
        h = hashlib.sha256()
        tail = bytearray()
        with os.fdopen(fd, "wb") as out:
            while buf := sys.stdin.buffer.read(65536):
                tail.extend(buf)
                if len(tail) > 76:
                    emit = bytes(tail[:-76])
                    out.write(emit)
                    h.update(emit)
                    del tail[:-76]
        if len(tail) < 76:
            sys.exit("Incomplete upload stream (missing SHA-256 trailer)")
        trailer = bytes(tail).decode("ascii", "ignore")
        if not (trailer.startswith("\nCG_SHA256=") and trailer.endswith("\n")):
            sys.exit("Malformed SHA-256 commit trailer")
        expected = trailer.strip().split("=", 1)[1]
        if len(expected) != 64:
            sys.exit("Invalid SHA-256 length in trailer")
        got = h.hexdigest()
        if got != expected:
            sys.exit(f"SHA-256 mismatch before unpack: expected={expected} got={got}")
        root = dst.resolve()
        with open(tmp, "rb") as raw_fh, _HeartbeatReadWrapper(raw_fh) as wrapped_fh:
            with tarfile.open(fileobj=wrapped_fh, mode="r:gz") as tf:
                for member in tf.getmembers():
                    if not (member.isfile() or member.isdir()):
                        sys.exit(f"Refusing non-regular tar entry: {member.name}")
                    target = (root / member.name).resolve()
                    if target != root and root not in target.parents:
                        sys.exit(f"Refusing path traversal entry: {member.name}")
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(path=root, filter="data")
                else:
                    tf.extractall(path=root)
        print(f"CG_PUSH_SHA256={got}", flush=True)
    finally:
        Path(tmp).unlink(missing_ok=True)


class _PullPulseStream:
    """Forwards tar bytes to stdout while pulsing PULL_ACTIVE so watchdog never kills long pulls."""

    def __init__(self, inner):
        self._inner = inner
        self._last_pulse = 0.0
        self._seq = 0

    def write(self, data: bytes) -> int:
        n = self._inner.write(data)
        now = time.monotonic()
        if now - self._last_pulse >= 2.0:
            self._seq += 1
            write_atomic(PULL_ACTIVE, f"{self._seq}:{now:.3f}")
            self._last_pulse = now
        return n

    def flush(self) -> None:
        self._inner.flush()

    def close(self) -> None:
        self.flush()


def _load_hash_cache() -> dict[str, list[str]]:
    if not HASH_CACHE.is_file():
        return {}
    try:
        raw = json.loads(HASH_CACHE.read_text("utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _file_sha256_cached(
    full: Path, rel: str, cache: dict[str, list[str]], pulse_fn=None
) -> str:
    st = full.stat()
    sig = f"{st.st_size}|{st.st_mtime_ns}"
    cached = cache.get(rel)
    if isinstance(cached, list) and len(cached) == 2 and cached[0] == sig and isinstance(cached[1], str):
        return cached[1]
    h = hashlib.sha256()
    with open(full, "rb") as fh:
        while chunk := fh.read(1048576):
            h.update(chunk)
            if pulse_fn is not None:
                pulse_fn()
    digest = h.hexdigest()
    cache[rel] = [sig, digest]
    return digest


def cmd_pull(src_dir: str, delta_mode: bool = False) -> None:
    src = Path(src_dir)
    if not src.exists():
        sys.exit(f"Not found: {src}")
    known: dict[str, str] = {}
    if delta_mode:
        raw_stdin = sys.stdin.buffer.read().decode("utf-8", "ignore").strip()
        if raw_stdin:
            parsed = json.loads(raw_stdin)
            if isinstance(parsed, dict) and isinstance(parsed.get("known"), dict):
                known = {str(k): str(v) for k, v in parsed["known"].items()}
    pulse = _PullPulseStream(sys.stdout.buffer)
    write_atomic(PULL_ACTIVE, f"0:{time.monotonic():.3f}")
    try:
        if delta_mode:
            cache = _load_hash_cache()
            hash_pulse_state = [time.monotonic(), 0]

            def hash_pulse() -> None:
                now = time.monotonic()
                if now - hash_pulse_state[0] >= 2.0:
                    hash_pulse_state[0] = now
                    hash_pulse_state[1] += 1
                    write_atomic(PULL_ACTIVE, f"h{hash_pulse_state[1]}:{now:.3f}")
                    try:
                        sys.stderr.buffer.write(b"[cg_hash]\n")
                        sys.stderr.buffer.flush()
                    except OSError:
                        pass

            present: list[str] = []
            unchanged: dict[str, str] = {}
            to_send: list[tuple[Path, str]] = []
            items = (
                [(src, src.name)]
                if src.is_file()
                else list(iter_finalized(src))
            )
            for full, rel in items:
                if rel == DELTA_MANIFEST_ENTRY:
                    continue
                try:
                    digest = _file_sha256_cached(full, rel, cache, pulse_fn=hash_pulse)
                except OSError:
                    continue
                present.append(rel)
                if known.get(rel) == digest:
                    unchanged[rel] = digest
                else:
                    to_send.append((full, rel))
            # Persist hash cache BEFORE tar streaming so any transfer retry starts warm.
            try:
                write_atomic(HASH_CACHE, json.dumps(cache, separators=(",", ":")))
            except OSError:
                pass
            manifest_bytes = json.dumps(
                {
                    "schema": "colabglide.delta.v1",
                    "present": present,
                    "unchanged": unchanged,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            with tarfile.open(fileobj=pulse, mode="w|gz", compresslevel=1) as tf:
                for full, rel in to_send:
                    tf.add(full, arcname=rel, recursive=False)
                ti = tarfile.TarInfo(DELTA_MANIFEST_ENTRY)
                ti.size = len(manifest_bytes)
                ti.mtime = int(time.time())
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(manifest_bytes))
            pulse.flush()
        else:
            with tarfile.open(fileobj=pulse, mode="w|gz", compresslevel=1) as tf:
                if src.is_file():
                    tf.add(src, arcname=src.name, recursive=False)
                else:
                    for full, rel in iter_finalized(src):
                        tf.add(full, arcname=rel, recursive=False)
            pulse.flush()
    finally:
        PULL_ACTIVE.unlink(missing_ok=True)


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    args = sys.argv[2:]
    if op == "start":
        cmd_start(args[0])
    elif op == "run-wrapper":
        cmd_run(args[0])
    elif op == "watchdog":
        cmd_watchdog(float(args[0]), float(args[1]))
    elif op == "follow":
        cmd_follow(
            args[0] if args else "",
            float(args[1]) if len(args) > 1 else 5.0,
            float(args[2]) if len(args) > 2 else 45.0,
            args[3] if len(args) > 3 else "",
            args[4] if len(args) > 4 else "",
        )
    elif op == "drain":
        cmd_drain(float(args[0]) if args else 90.0)
    elif op == "push":
        cmd_push(args[0])
    elif op == "pull":
        cmd_pull(args[0], delta_mode="--delta" in args[1:])
    else:
        sys.exit(f"Unknown op: {op}")
