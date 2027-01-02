# ColabGlide

English | [中文](./README_CN.md)

Train past Google Colab's 12h/24h runtime wall on H100, G4, A100, L4, or T4 GPUs without babysitting sessions.

ColabGlide is a small, zero-`unsafe` Rust CLI (`~1.2 MiB` Windows release binary) layered directly over Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli). It keeps one continuous job running across sequential Colab runtimes, streaming logs live, pulling incremental SHA-256 checkpoints over SSH with local hardlink deduplication, draining cleanly before disconnection, and handing off to a fresh GPU automatically.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/colabglide-relay-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./assets/colabglide-relay-light.png">
    <img src="./assets/colabglide-relay-light.png" alt="ColabGlide >24h GPU relay timeline, SHA-256 delta hardlink sync, and in-VM dead-man's switch" width="820">
  </picture>
</p>

## Prerequisites & Install

1. **Install and sign in to Google's official Colab CLI (once)**:
   - Make sure OpenSSH Client (`ssh` in `PATH`) and a default Ed25519/ECDSA SSH key (`~/.ssh/id_ed25519.pub` or `id_ecdsa.pub`, required by `google-colab-cli` for `colab ssh` — run `ssh-keygen -t ed25519` if you don't have one) are present. On Windows, install [`uv`](https://docs.astral.sh/uv/) as well.
   ```bash
   uv tool install google-colab-cli
   colab login
   ```
   > **Important OAuth pitfall**: During `colab login`, Google's consent screen leaves permission checkboxes **unchecked by default**. Check **all three** boxes (`Google Cloud Platform`, `Colaboratory`, `Google Drive`) before clicking Continue, or `colab usage` will fail with `Unauthorized`.

2. **Install `colabglide` (no Rust required)**:
   - **Prebuilt binaries** from [GitHub Releases](https://github.com/Lkkisme/colabglide/releases/latest) (checksums published in `SHA256SUMS.txt`):
     - **macOS (Apple Silicon)**:
       ```bash
       mkdir -p ~/.local/bin && curl -fsSL https://github.com/Lkkisme/colabglide/releases/latest/download/colabglide-macos-arm64 -o ~/.local/bin/colabglide && chmod +x ~/.local/bin/colabglide
       ```
     - **Linux (static x64)**:
       ```bash
       mkdir -p ~/.local/bin && curl -fsSL https://github.com/Lkkisme/colabglide/releases/latest/download/colabglide-linux-x64 -o ~/.local/bin/colabglide && chmod +x ~/.local/bin/colabglide
       ```
     - **Windows (x64)**: download `colabglide-windows-x64.exe` from [Releases](https://github.com/Lkkisme/colabglide/releases/latest), rename to `colabglide.exe`, and place it in your `PATH`.
   - **Build from source (Windows / Linux / macOS, Rust 1.89+)**:
     ```bash
     git clone https://github.com/Lkkisme/colabglide && cd colabglide && cargo install --path .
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

### Example: Multi-Day 80 GB Run (`H100` -> `G4` -> `A100`)

**Windows PowerShell** (use single quotes around `--cmd` so `$COLABGLIDE_CKPT_DIR` expands on the Linux VM, not locally):

```powershell
colabglide relay `
  --job llama-sft `
  --gpus "H100,G4,A100:hm,A100" `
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

*(For models up to 24 GB VRAM, use `--gpus L4 --min-vram-gb 20`, or `--gpus T4` for <= 16 GB workloads. For a free CPU smoke test, pass `--gpus CPU`.)*

### Minimal Resumable Training Script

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

If your script uses a different command on resume, pass `--resume-cmd`. Press `Ctrl+C` once for a graceful drain and final checkpoint pull. Press `Ctrl+C` a second time to force-abort an in-flight pull and release the VM immediately.

## Built-In Safeguards

1. **Orphan-VM defense (`COLAB_CLI_ASSIGN_RETRIES=0`)**
   Google's allocation endpoint occasionally returns HTTP `503` or times out after the backend already created a billable runtime. ColabGlide disables hidden client retries, snapshots active endpoints before each call, reconciles late-arriving runtimes across `5s / 15s / 35s`, and stops confirmed runtimes by raw endpoint ID (`m-s-...`) before verifying disappearance in `colab sessions`. Pass `--exclusive-account` only if no one else is manually launching runtimes on the same account.

2. **Live `nvidia-smi` VRAM check and single-shape guard**
   Rejects invalid `:hm` requests on single-shape GPUs (`H100`, `G4`, `L4`) before calling Colab, then runs `nvidia-smi` right after allocation so an A100 40 GB instance is released immediately when `--min-vram-gb 80` is set.

3. **In-VM monotonic dead-man's switch**
   Once the training job starts, each VM runs a lightweight stdlib watchdog keyed to `time.monotonic()`. If your laptop sleeps, crashes, or loses Wi-Fi and heartbeats stop past the dynamic lease TTL (`max(120s, 3600 * max_waste_cu / rate_cu_hr - 15s)`, capped at `1800s`), the VM posts `http://$TBE_RUNTIME_ADDR/unassign` (bypassing `HTTP_PROXY`) to release itself and limit idle billing risk.

4. **Incremental SHA-256 SSH checkpoints with hardlink deduplication (no `rclone`)**
   Transfers code and finalized checkpoints directly over `colab ssh` on an existing session (avoiding `rclone` and implicit VM allocation). Periodic and final pulls negotiate a content-addressed delta, skipping unchanged multi-GB shards over the wire and hardlinking unchanged cached files locally across snapshots. Uploads verify a SHA-256 digest before unpacking, restore snapshots verbatim, and run under a monotonic byte-activity stall watchdog (`180s`).

5. **Proxy-token refresh reattach and confirmed handover drain**
   On an unexpected log-stream disconnect (including around hourly proxy-token rotations), ColabGlide queries `colab sessions` first and reattaches instead of spawning a duplicate GPU. During scheduled handover, `drain` retries across token refreshes, preserves real remote completion status, and fails closed instead of pulling live in-flight weights if runner process exit cannot be confirmed.

## Commands

By default, `--job <NAME>` stores local state and downloaded checkpoints under `.colabglide/<NAME>/` (pass `--state-dir` to override):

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
