# ColabGlide

English | [中文](./README_CN.md)

Train past Google Colab's 12h/24h runtime wall on H100, G4, A100, L4, or T4 GPUs without babysitting sessions or leaking Compute Units.

ColabGlide is a small, zero-`unsafe` Rust CLI (`~1.1 MiB` release binary) layered directly over Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli). It keeps one continuous job running across multiple sequential Colab runtimes, streaming logs live, pulling verified checkpoints over SSH, draining cleanly before disconnection, and handing off to a fresh GPU automatically.

## Prerequisites

1. Install and sign in to Google's official Colab CLI once:
   ```bash
   uv tool install google-colab-cli
   colab login
   ```
2. Build `colabglide` (requires Rust 1.89+):
   ```bash
   cargo install --path .
   colabglide doctor
   ```

## Quick Start

ColabGlide is framework-agnostic. It runs any shell command and passes six environment variables to your script on every VM generation:

| Variable | Meaning |
| :--- | :--- |
| `COLABGLIDE_GENERATION` | 1-based runtime generation (`1`, `2`, `3`, ...) |
| `COLABGLIDE_EPOCH` | Monotonic epoch counter used to fence checkpoint commits |
| `COLABGLIDE_RESUME` | `0` on the first run, `1` after restoring a committed checkpoint |
| `COLABGLIDE_CKPT_DIR` | Checkpoint directory inside the VM (default `/content/checkpoints`) |
| `COLABGLIDE_DRAIN_FILE` | Created right before `SIGTERM` during a planned handover |
| `COLABGLIDE_DONE_FILE` | Optional marker file: touch it before exiting to signal final completion even during drain |

Run an unattended multi-day job with H100-first fallback and an 80 GiB VRAM gate:

```bash
colabglide relay \
  --job llama-sft \
  --gpus H100,G4,A100:hm,A100,L4 \
  --min-vram-gb 80 \
  --code ./src \
  --setup-cmd "pip install -q -r requirements.txt" \
  --cmd "python3 -u train.py --ckpt-dir \$COLABGLIDE_CKPT_DIR" \
  --max-hours 11.5 \
  --cu-floor 20 \
  --max-waste-cu 1.5
```

If your script uses a different command on resume, pass `--resume-cmd`. When your script finishes and exits `0` without a drain signal (or creates `$COLABGLIDE_DONE_FILE`), ColabGlide pulls the final checkpoint, confirms the VM is stopped, and exits cleanly. If your script catches `SIGTERM` during a scheduled handover, saves its checkpoint, and exits `0`, ColabGlide treats that as a clean drain and boots the next GPU generation automatically.

## Built-In Safeguards

Running multi-day jobs on paid Colab GPUs has a handful of subtle failure modes that silently burn Compute Units or corrupt checkpoints. ColabGlide handles them by default:

1. **Orphan-VM defense (`COLAB_CLI_ASSIGN_RETRIES=0`)**
   Google's Colab allocation endpoint occasionally returns HTTP `503` or times out after the backend already created a billable runtime. ColabGlide disables hidden client retries, snapshots active endpoints before each call, reconciles late-arriving runtimes across `5s / 15s / 35s`, and stops confirmed runtimes by raw endpoint ID (`m-s-...`) before verifying disappearance in `colab sessions`. Pass `--exclusive-account` only if no one else is manually launching runtimes on the same account.

2. **Live `nvidia-smi` VRAM check and single-shape guard**
   Rejects invalid `:hm` requests on single-shape GPUs (`H100`, `G4`, `L4`) before calling Colab, then runs `nvidia-smi` right after allocation so an A100 40 GiB instance is released immediately when `--min-vram-gb 80` is set.

3. **In-VM monotonic dead-man's switch**
   Every VM runs a lightweight stdlib watchdog keyed to `time.monotonic()`. If your laptop sleeps, crashes, or loses Wi-Fi and heartbeats stop past the dynamic lease TTL (`max(120s, 3600 * max_waste_cu / rate_cu_hr - 15s)`, capped at `1800s`), the VM posts `POST http://$TBE_RUNTIME_ADDR/unassign` to release itself.

4. **Verified SSH checkpoint transfer (no `rclone` inside Colab)**
   Transfers code and finalized checkpoints directly over `colab ssh` without `--proxy-mode` (so a vanished session never implicitly spawns a second billable VM). Uploads verify a 76-byte SHA-256 commit trailer before unpacking. Pulls skip `.tmp`/`.part`/symlinks and commit locally through an atomic, monotonically fenced `(epoch, seq)` manifest.

5. **Proxy-token refresh reattach**
   Colab runtime proxy tokens rotate roughly every hour, which can drop the live log stream while training is still running. On an unexpected EOF without an exit receipt, ColabGlide queries `colab sessions` first and reattaches to the same endpoint instead of spawning a duplicate GPU.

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
