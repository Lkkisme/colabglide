import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

AGENT_PATH = Path(__file__).resolve().parent.parent / "assets" / "vm_agent.py"


def load_vm_agent():
    spec = importlib.util.spec_from_file_location("cg_vm_agent_test", AGENT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patch_agent_state_dir(mod, tmp_dir: Path):
    sd = tmp_dir / "sd"
    sd.mkdir(parents=True, exist_ok=True)
    return mock.patch.multiple(
        mod,
        SD=sd,
        LOG=sd / "job.log",
        PID=sd / "job.pid",
        REC=sd / "receipt.json",
        BEAT=sd / "heartbeat.txt",
        PULL_ACTIVE=sd / "pull_active.txt",
        TBE=sd / "tbe_addr.txt",
        DRAIN=sd / "drain",
        DONE=sd / "done",
        OFF=sd / "follow.offset",
        HASH_CACHE=sd / "hash_cache.json",
    )


class VmAgentTests(unittest.TestCase):
    def test_watchdog_posts_tbe_unassign_under_poisoned_proxy(self):
        mod = load_vm_agent()
        calls: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, format, *args):
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                with patch_agent_state_dir(mod, Path(td)), mock.patch.dict(
                    os.environ,
                    {
                        "TBE_RUNTIME_ADDR": f"127.0.0.1:{port}",
                        "HTTP_PROXY": "http://127.0.0.1:1",
                        "HTTPS_PROXY": "http://127.0.0.1:1",
                    },
                ):
                    mod.write_atomic(mod.BEAT, "host-0")
                    # Short lease TTL triggers unassign once beats stop.
                    mod.cmd_watchdog(lease_ttl=0.4, post_ttl=10.0)
            self.assertEqual(calls, ["/unassign"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_follow_persists_offset_emits_dirty_fp_and_receipt(self):
        mod = load_vm_agent()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "step1.bin").write_bytes(b"weights-v1")
            with patch_agent_state_dir(mod, root):
                mod.LOG.write_bytes(b"line-1\nline-2\n")
                mod.write_atomic(
                    mod.REC,
                    json.dumps({"exit_code": 0, "stage": "train", "done": True, "drained": False}),
                )
                out_buf = io.BytesIO()
                fake_stdout = mock.MagicMock()
                fake_stdout.buffer = out_buf
                with mock.patch.object(sys, "stdout", fake_stdout):
                    mod.cmd_follow(str(ckpt), 0.3, 5.0, "host-7", "")
                emitted = out_buf.getvalue().decode("utf-8")
                self.assertIn("line-1\nline-2\n", emitted)
                self.assertIn("[CG_CKPT_DIRTY] fp=", emitted)
                self.assertIn('[CG_RECEIPT] {"exit_code": 0, "stage": "train", "done": true, "drained": false}', emitted)
                self.assertEqual(mod.read_text(mod.BEAT), "host-7")
                self.assertEqual(int(mod.read_text(mod.OFF)), len(b"line-1\nline-2\n"))

    def test_drain_propagates_receipt_and_fails_closed_when_sigkill_unconfirmed(self):
        mod = load_vm_agent()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch_agent_state_dir(mod, root):
                # 1. Clean receipt observed during grace window emits CG_DRAINED_RECEIPT + CG_DRAINED_CLEAN.
                rec_json = json.dumps({"exit_code": 0, "stage": "train", "done": True, "drained": True})
                mod.write_atomic(mod.REC, rec_json)
                captured = io.StringIO()
                with mock.patch.object(sys, "stdout", captured):
                    mod.cmd_drain(1.0)
                out = captured.getvalue()
                self.assertIn(f"CG_DRAINED_RECEIPT={rec_json}", out)
                self.assertIn("CG_DRAINED_CLEAN", out)

            with patch_agent_state_dir(mod, root / "unconfirmed"):
                # 2. If SIGKILL fails (or no PID exists), cmd_drain MUST exit non-zero instead of faking CG_DRAINED_FORCED.
                mod.write_atomic(mod.PID, "999999")
                with mock.patch.object(mod, "_signal_pid", return_value=False):
                    with self.assertRaises(SystemExit):
                        mod.cmd_drain(1.0)

            with patch_agent_state_dir(mod, root / "forced_ok"):
                # 3. Confirmed SIGKILL + process disappearance emits CG_DRAINED_FORCED cleanly.
                mod.write_atomic(mod.PID, "888888")
                captured_f = io.StringIO()
                with mock.patch.object(mod, "_signal_pid", return_value=True), mock.patch.object(
                    mod, "_pid_exists", return_value=False
                ), mock.patch.object(sys, "stdout", captured_f):
                    mod.cmd_drain(1.0)
                self.assertIn("CG_DRAINED_FORCED", captured_f.getvalue())

    def test_push_streaming_sha256_accepts_valid_and_rejects_tampered_or_traversal(self):
        mod = load_vm_agent()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build valid tar.gz + 76-byte SHA-256 trailer.
            tgz = io.BytesIO()
            with tarfile.open(fileobj=tgz, mode="w:gz") as tf:
                payload = b"hello-weights"
                ti = tarfile.TarInfo("models/target/w.bin")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            raw_tgz = tgz.getvalue()
            good_sha = hashlib.sha256(raw_tgz).hexdigest()
            stream_good = raw_tgz + f"\nCG_SHA256={good_sha}\n".encode("ascii")

            dst_ok = root / "dst_ok"
            fake_in = mock.MagicMock()
            fake_in.buffer = io.BytesIO(stream_good)
            captured = io.StringIO()
            with mock.patch.object(sys, "stdin", fake_in), mock.patch.object(sys, "stdout", captured):
                mod.cmd_push(str(dst_ok))
            self.assertIn(f"CG_PUSH_SHA256={good_sha}", captured.getvalue())
            self.assertEqual((dst_ok / "models/target/w.bin").read_bytes(), b"hello-weights")

            # Tampered SHA-256 must fail BEFORE touching destination.
            dst_bad = root / "dst_bad"
            stream_bad = raw_tgz + f"\nCG_SHA256={'0' * 64}\n".encode("ascii")
            fake_in_bad = mock.MagicMock()
            fake_in_bad.buffer = io.BytesIO(stream_bad)
            with mock.patch.object(sys, "stdin", fake_in_bad):
                with self.assertRaises(SystemExit):
                    mod.cmd_push(str(dst_bad))
            self.assertFalse((dst_bad / "models/target/w.bin").exists())

            # Path traversal archive must be rejected before extraction.
            evil_tgz = io.BytesIO()
            with tarfile.open(fileobj=evil_tgz, mode="w:gz") as tf:
                ti = tarfile.TarInfo("../escape.txt")
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"evil"))
            evil_bytes = evil_tgz.getvalue()
            evil_sha = hashlib.sha256(evil_bytes).hexdigest()
            fake_in_evil = mock.MagicMock()
            fake_in_evil.buffer = io.BytesIO(evil_bytes + f"\nCG_SHA256={evil_sha}\n".encode("ascii"))
            dst_evil = root / "dst_evil"
            with mock.patch.object(sys, "stdin", fake_in_evil):
                with self.assertRaises(SystemExit):
                    mod.cmd_push(str(dst_evil))
            self.assertFalse((root / "escape.txt").exists())

    def test_pull_skips_temp_files_and_delta_omits_unchanged_cached_files(self):
        mod = load_vm_agent()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "ckpt"
            src.mkdir()
            (src / "big.bin").write_bytes(b"unchanged-multi-gb-shard")
            (src / "step.json").write_bytes(b'{"step": 2}')
            (src / "partial.tmp").write_bytes(b"in-flight")
            (src / ".staging_x").mkdir()
            (src / ".staging_x" / "ignore.bin").write_bytes(b"ignore")

            big_sha = hashlib.sha256(b"unchanged-multi-gb-shard").hexdigest()
            with patch_agent_state_dir(mod, root):
                stdin_json = json.dumps({"known": {"big.bin": big_sha}}).encode("utf-8")
                fake_in = mock.MagicMock()
                fake_in.buffer = io.BytesIO(stdin_json)
                out_buf = io.BytesIO()
                fake_out = mock.MagicMock()
                fake_out.buffer = out_buf
                with mock.patch.object(sys, "stdin", fake_in), mock.patch.object(sys, "stdout", fake_out):
                    mod.cmd_pull(str(src), delta_mode=True)

                # Hash cache must be persisted and PULL_ACTIVE cleaned up.
                self.assertTrue(mod.HASH_CACHE.is_file())
                self.assertFalse(mod.PULL_ACTIVE.exists())

                out_buf.seek(0)
                with tarfile.open(fileobj=out_buf, mode="r:gz") as tf:
                    names = sorted(m.name for m in tf.getmembers())
                    self.assertEqual(names, [mod.DELTA_MANIFEST_ENTRY, "step.json"])
                    delta = json.loads(tf.extractfile(mod.DELTA_MANIFEST_ENTRY).read().decode("utf-8"))
                    self.assertEqual(delta["schema"], "colabglide.delta.v1")
                    self.assertEqual(sorted(delta["present"]), ["big.bin", "step.json"])
                    self.assertEqual(delta["unchanged"], {"big.bin": big_sha})


if __name__ == "__main__":
    unittest.main()
