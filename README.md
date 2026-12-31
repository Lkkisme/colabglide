# ColabGlide

English | [中文](./README_CN.md)

Train past Google Colab's 12h/24h runtime wall on H100, G4, A100, L4, or T4 GPUs without babysitting sessions or leaking Compute Units.

ColabGlide is a small, zero-`unsafe` Rust CLI (`~1.2 MiB` release binary) layered directly over Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli). It keeps one continuous job running across sequential Colab runtimes, streaming logs live, pulling incremental SHA-256 checkpoints over SSH with local hardlink deduplication, draining cleanly before disconnection, and handing off to a fresh GPU automatically.

## Prerequisites & Install

1. **Install and sign in to Google's official Colab CLI (once)**:
   - On Windows, make sure [`uv`](https://docs.astral.sh/uv/) and Windows's built-in OpenSSH Client (`ssh` in `PATH`) are available.
   ```bash
   uv tool install google-colab-cli
   colab login
   ```
   > **Important OAuth pitfall**: During `colab login`, Google's consent screen leaves permission checkboxes **unchecked by default**. Check **all three** boxes (`Google Cloud Platform`, `Colaboratory`, `Google Drive`) before clicking Continue, or `colab usage` will fail with `Unauthorized`.

2. **Install `colabglide`**:
   - **Windows (no Rust required)**: download `colabglide-windows-x64.exe` from [GitHub Releases](https://github.com/Lkkisme/colabglide/releases/latest) (verify with `SHA256SUMS.txt`), rename to `colabglide.exe`, and place it in your `PATH`.
   - **Build from source (Windows / Linux / macOS, Rust 1.89+)**:
     ```bash
     cargo install --path .
     ```
   - Verify your setup:
     ```bash
     colabglide doctor
     ```

## Quick Start

ColabGlide is framework-agnostic (PyTorch, JAX, Julia, or any shell command) and injects six environment variables on every VM generation:

| Variable | Meaning |
| :--- | :--- |
| `COLABGLIDE_GENERATION` | 1-based runtime generation (`1`, `2`, `3`, ...) |
| `COLABGLIDE_EPOCH` | Monotonic epoch counter used to fence checkpoint commits |
| `COLABGLIDE_RESUME` | `0` on the first run, `1` after restoring a committed checkpoint |
| `COLABGLIDE_CKPT_DIR` | Checkpoint directory inside the VM (default `/content/checkpoints`) |
| `COLABGLIDE_DRAIN_FILE` | Created right before `SIGTERM` during a planned handover |
| `COLABGLIDE_DONE_FILE` | Optional marker file: touch it before exiting to signal final completion even during drain |

### Example: Multi-Day 80 GiB Run (`H100` -> `G4` -> `A100`)

**Windows PowerShell** (use single quotes around `--cmd` so `$COLABGLIDE_CKPT_DIR` expands on the Linux VM, not locally):

```powershell
colabglide relay `
  --job llama-sft `
  --gpus H100,G4,A100:hm,A100 `
  --min-vram-gb 80 `
  --code ./src `
  --setup-cmd "pip install -q -r requirements.txt" `
  --cmd 'python3 -u train.py --ckpt-dir $COLABGLIDE_CKPT_DIR' `
  --max-hours 11.5 `
  --cu-floor 20 `
  --max-waste-cu 1.5
```

**Linux / macOS Bash**:

```bash
colabglide relay \
  --job llama-sft \
  --gpus H100,G4,A100:hm,A100 \
  --min-vram-gb 80 \
  --code ./src \
  --setup-cmd "pip install -q -r requirements.txt" \
  --cmd "python3 -u train.py --ckpt-dir \$COLABGLIDE_CKPT_DIR" \
  --max-hours 11.5 \
  --cu-floor 20 \
  --max-waste-cu 1.5
```

*(For models that fit in `<= 24 GiB` VRAM, drop `--min-vram-gb 80` and use `--gpus L4,T4`. For free dry-run tests, pass `--gpus CPU`.)*

### Minimal Resumable Training Script (20 Lines)

Write checkpoints atomically via a `.tmp` file + `os.replace()` so periodic pulls never capture a half-written file, and handle `SIGTERM` to save cleanly on handover:

```python
import json, os, signal, time
from pathlib import Path

ckpt_dir = Path(os.environ["COLABGLIDE_CKPT_DIR"])
state_file = ckpt_dir / "state.json"
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().update(stop=True))

step = json.loads(state_file.read_text())["step"] if state_file.is_file() else 0
for s in range(step + 1, 1001):
    time.sleep(1.0)  # your training step here
    tmp = ckpt_dir / "state.json.tmp"
    tmp.write_text(json.dumps({"step": s}))
    os.replace(tmp, state_file)  # atomic commit picked up by ColabGlide
    if stop or Path(os.environ["COLABGLIDE_DRAIN_FILE"]).exists():
        print(f"Saved step {s} for clean handover", flush=True)
        raise SystemExit(0)

Path(os.environ["COLABGLIDE_DONE_FILE"]).write_text("done")
```

If your script uses a different command on resume, pass `--resume-cmd`. Press `Ctrl+C` once for a graceful drain + final checkpoint pull; press `Ctrl+C` a second time to force-abort an in-flight pull and release the VM immediately.

## Built-In Safeguards

1. **Orphan-VM defense (`COLAB_CLI_ASSIGN_RETRIES=0`)**
   Google's allocation endpoint occasionally returns HTTP `503` or times out after the backend already created a billable runtime. ColabGlide disables hidden client retries, snapshots active endpoints before each call, reconciles late-arriving runtimes across `5s / 15s / 35s`, and stops confirmed runtimes by raw endpoint ID (`m-s-...`) before verifying disappearance in `colab sessions`. Pass `--exclusive-account` only if no one else is manually launching runtimes on the same account.

2. **Live `nvidia-smi` VRAM check and single-shape guard**
   Rejects invalid `:hm` requests on single-shape GPUs (`H100`, `G4`, `L4`) before calling Colab, then runs `nvidia-smi` right after allocation so an A100 40 GiB instance is released immediately when `--min-vram-gb 80` is set.

3. **In-VM monotonic dead-man's switch**
   Every VM runs a lightweight stdlib watchdog keyed to `time.monotonic()`. If your laptop sleeps, crashes, or loses Wi-Fi and heartbeats stop past the dynamic lease TTL (`max(120s, 3600 * max_waste_cu / rate_cu_hr - 15s)`, capped at `1800s`), the VM posts `POST http://$TBE_RUNTIME_ADDR/unassign` (bypassing `HTTP_PROXY`) to release itself.

4. **Incremental SHA-256 SSH checkpoints with hardlink deduplication (no `rclone`)**
   Transfers code and finalized checkpoints directly over `colab ssh` without `--proxy-mode` (so a vanished session never implicitly spawns a second billable VM). Periodic and final pulls negotiate a content-addressed delta (`--delta`), skipping unchanged multi-GB shards over the wire and hardlinking them locally across snapshots with exact set-conservation checks. Uploads verify a single-pass 76-byte SHA-256 commit trailer before unpacking, restore snapshots verbatim (`0` skipped entries + exact file-count verification), and run under a monotonic byte-activity stall watchdog (`180s`).

5. **Proxy-token refresh reattach and confirmed handover drain**
   Colab proxy tokens rotate roughly every hour. On an unexpected log stream EOF, ColabGlide queries `colab sessions` first and reattaches instead of spawning a duplicate GPU. During scheduled handover, `drain` retries across token refreshes, propagates the real remote receipt (`done: true` preserved), and fails closed instead of pulling live in-flight weights if process termination cannot be confirmed.

## Commands

```bash
colabglide doctor                      # Check colab CLI, auth, CU balance, and active sessions
colabglide usage                       # Print Compute Unit balance, burn rate, and live runtimes
colabglide status --state-dir <DIR>    # Show current relay phase, epoch, and latest checkpoint
colabglide reap --state-dir <DIR>      # Stop and confirm cleanup of a tracked runtime
colabglide reap --target <ID>          # Stop a specific session name or raw endpoint ID
colabglide reap --all-unnamed          # Stop all unnamed `[?]` runtimes on the account
```

## Notes on Scope

ColabGlide orchestrates a single authenticated Google Colab account through the official `google-colab-cli`. It does not rotate multiple accounts, bypass Colab quotas, or mount Google Drive with `rclone`.

## License

MIT
