use crate::cli_client::{
    kill_child_tree, ColabCliConfig, GpuSpec, ProvisionOutcome, ReconcileResult, SessionEntry,
    UsageInfo,
};
use crate::state::{
    compute_drain_budget_secs, compute_lease_ttl_secs, now_unix_secs, prune_old_snapshots,
    shared_account_lock_dir, AccountLockGuard, CheckpointManifest, RelayLedger, RelayPhase,
};
use crate::transfer::{
    pull_dir_via_ssh, push_dir_via_ssh, IncrementalBase, UploadFilterMode,
    DEFAULT_TRANSFER_STALL_SECS,
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const VM_AGENT_PY: &str = include_str!("../assets/vm_agent.py");

#[derive(Debug, Clone)]
pub struct RelayConfig {
    pub job_id: String,
    pub gpus: Vec<GpuSpec>,
    pub min_vram_gb: f64,
    pub max_hours_per_gen: f64,
    pub max_generations: u64,
    pub max_provision_retries: u32,
    pub sync_interval_secs: u64,
    pub drain_grace_secs: u64,
    pub safety_margin_secs: u64,
    pub max_waste_cu: f64,
    pub cu_floor: f64,
    pub keep_checkpoints: usize,
    pub exclusive_account: bool,
    pub code_dir: Option<PathBuf>,
    pub remote_workdir: String,
    pub remote_ckpt: String,
    pub state_dir: PathBuf,
    pub setup_cmd: Option<String>,
    pub cmd: String,
    pub resume_cmd: Option<String>,
    pub extra_env: BTreeMap<String, String>,
    pub verbose_heartbeats: bool,
}

#[derive(Debug, Clone)]
pub struct RelaySummary {
    pub job_id: String,
    pub generations_run: u64,
    pub final_epoch: u64,
    pub checkpoints_committed: u64,
    pub latest_snapshot_dir: Option<PathBuf>,
    pub outcome: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RemoteReceipt {
    pub exit_code: i32,
    pub stage: String,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub drained: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationVerdict {
    Completed,
    DrainedForHandover,
    CancelledByUser,
    JobFailed { exit_code: i32, stage: String },
}

pub fn classify_receipt(receipt: &RemoteReceipt, user_cancelled: bool) -> GenerationVerdict {
    if receipt.done {
        return GenerationVerdict::Completed;
    }
    if user_cancelled {
        return GenerationVerdict::CancelledByUser;
    }
    if receipt.drained {
        return GenerationVerdict::DrainedForHandover;
    }
    if receipt.exit_code == 0 {
        GenerationVerdict::Completed
    } else {
        GenerationVerdict::JobFailed {
            exit_code: receipt.exit_code,
            stage: receipt.stage.clone(),
        }
    }
}

/// Per-GPU-pool exponential cooldown tracker for waterfall selection.
pub struct GpuPoolScheduler {
    pub specs: Vec<GpuSpec>,
    cooldown_until: Vec<Instant>,
    streaks: Vec<u32>,
}

impl GpuPoolScheduler {
    pub fn new(specs: Vec<GpuSpec>) -> Self {
        let now = Instant::now();
        let n = specs.len();
        Self {
            specs,
            cooldown_until: vec![now; n],
            streaks: vec![0; n],
        }
    }

    /// Pick the highest-priority GPU pool ready at `now`, or return the earliest wait duration.
    pub fn pick(&self, now: Instant) -> Result<usize, (usize, Duration)> {
        for (i, &ready_at) in self.cooldown_until.iter().enumerate() {
            if ready_at <= now {
                return Ok(i);
            }
        }
        let (best_idx, best_at) = self
            .cooldown_until
            .iter()
            .enumerate()
            .min_by_key(|(_, &t)| t)
            .expect("non-empty GPU list");
        Err((best_idx, best_at.saturating_duration_since(now)))
    }

    pub fn record_failure(&mut self, idx: usize, now: Instant) -> Duration {
        self.streaks[idx] = self.streaks[idx].saturating_add(1).min(8);
        let shift = (self.streaks[idx] - 1).min(5);
        let secs = (15u64 << shift).min(300);
        let d = Duration::from_secs(secs);
        self.cooldown_until[idx] = now + d;
        d
    }

    pub fn record_success(&mut self, idx: usize) {
        self.streaks[idx] = 0;
        self.cooldown_until[idx] = Instant::now();
    }
}

/// RAII lease guard ensuring any provisioned Colab VM is stopped on panic or early `?` exit.
struct SessionLeaseGuard<'a> {
    cli: &'a ColabCliConfig,
    target: Option<String>,
    ledger_path: PathBuf,
    ledger: RelayLedger,
}

impl<'a> SessionLeaseGuard<'a> {
    fn new(cli: &'a ColabCliConfig, ledger_path: PathBuf, ledger: RelayLedger) -> Self {
        Self {
            cli,
            target: None,
            ledger_path,
            ledger,
        }
    }

    fn arm(&mut self, name_or_endpoint: String) {
        self.target = Some(name_or_endpoint);
    }

    fn release_now(&mut self) -> Result<(), String> {
        let Some(target) = self.target.take() else {
            return Ok(());
        };
        self.ledger.phase = RelayPhase::Releasing;
        let _ = self.ledger.save(&self.ledger_path);
        let res = self.cli.stop_and_confirm(&target);
        if res.is_ok() {
            self.ledger.session_name = None;
            self.ledger.active_endpoint = None;
            self.ledger.phase = RelayPhase::Idle;
            let _ = self.ledger.save(&self.ledger_path);
        } else {
            // Re-arm so Drop gets a last chance on unwind if release_now failed transiently.
            self.target = Some(target);
        }
        res
    }
}

impl Drop for SessionLeaseGuard<'_> {
    fn drop(&mut self) {
        if let Some(target) = self.target.take() {
            eprintln!("[colabglide] Releasing active runtime {target} on unwind/exit...");
            if let Err(e) = self.cli.stop_and_confirm(&target) {
                eprintln!("[colabglide] WARNING: failed confirming stop for {target}: {e}");
            } else {
                self.ledger.session_name = None;
                self.ledger.active_endpoint = None;
                self.ledger.phase = RelayPhase::Idle;
                let _ = self.ledger.save(&self.ledger_path);
            }
        }
    }
}

/// Ensures any in-flight remote `drain` SSH thread finishes before releasing/stopping the VM.
struct JoinOnDrop(Option<thread::JoinHandle<()>>);

impl JoinOnDrop {
    fn join_now(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = h.join();
        }
    }
}

impl Drop for JoinOnDrop {
    fn drop(&mut self) {
        self.join_now();
    }
}

fn sleep_interruptible(dur: Duration, cancel: &AtomicBool) -> bool {
    let end = Instant::now() + dur;
    while Instant::now() < end {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        let rem = end.saturating_duration_since(Instant::now());
        thread::sleep(rem.min(Duration::from_millis(500)));
    }
    !cancel.load(Ordering::Acquire)
}

fn sanitize_session_prefix(job_id: &str) -> String {
    let cleaned: String = job_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "job".to_string()
    } else {
        trimmed.chars().take(18).collect()
    }
}

fn bootstrap_vm_agent(cli: &ColabCliConfig, session_name: &str) -> Result<(), String> {
    let b64 = base64::engine::general_purpose::STANDARD.encode(VM_AGENT_PY.as_bytes());
    let script = format!(
        concat!(
            "import base64, pathlib\n",
            "p = pathlib.Path('/tmp/cg_agent.py')\n",
            "p.write_bytes(base64.b64decode({b64:?}))\n",
            "p.chmod(0o755)\n",
            "print('CG_AGENT_READY', len(p.read_bytes()), flush=True)\n"
        ),
        b64 = b64
    );
    let (code, out, err) =
        cli.exec_python_script(session_name, &script, 30, Duration::from_secs(60))?;
    if code != 0 || !out.contains("CG_AGENT_READY") {
        return Err(format!(
            "Failed bootstrapping /tmp/cg_agent.py (exit {code}): {} {}",
            out.trim(),
            err.trim()
        ));
    }
    Ok(())
}

fn start_remote_job(
    cli: &ColabCliConfig,
    session_name: &str,
    payload_json: &str,
) -> Result<String, String> {
    let b64 = base64::engine::general_purpose::STANDARD.encode(payload_json.as_bytes());
    let script = format!(
        concat!(
            "import base64, pathlib, subprocess, sys\n",
            "d = pathlib.Path('/tmp/colabglide')\n",
            "d.mkdir(parents=True, exist_ok=True)\n",
            "pf = d / 'payload.json'\n",
            "pf.write_bytes(base64.b64decode({b64:?}))\n",
            "p = subprocess.run([sys.executable, '/tmp/cg_agent.py', 'start', str(pf)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
            "if p.stdout:\n",
            "    print(p.stdout, end='', flush=True)\n",
            "if p.returncode != 0:\n",
            "    raise RuntimeError(f'cg_agent start exited {{p.returncode}}')\n"
        ),
        b64 = b64
    );
    let (code, out, err) =
        cli.exec_python_script(session_name, &script, 30, Duration::from_secs(60))?;
    if code != 0 || !out.contains("CG_STARTED") {
        return Err(format!(
            "Failed starting remote job (exit {code}): {} {}",
            out.trim(),
            err.trim()
        ));
    }
    let trimmed = out.trim();
    eprintln!("[colabglide] {trimmed}");
    let init_fp = trimmed
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("init_fp="))
        .unwrap_or("")
        .to_string();
    Ok(init_fp)
}

fn sync_checkpoint_now(
    cli: &ColabCliConfig,
    session_name: &str,
    cfg: &RelayConfig,
    epoch: u64,
    seq: &mut u64,
    manifest_path: &Path,
    cancel: &Arc<AtomicBool>,
) -> Result<Option<PathBuf>, String> {
    let next_seq = *seq + 1;
    let snapshots_root = cfg.state_dir.join("snapshots");
    fs::create_dir_all(&snapshots_root)
        .map_err(|e| format!("Failed creating {}: {e}", snapshots_root.display()))?;
    let staging = snapshots_root.join(format!(
        ".staging_e{epoch:04}_s{next_seq:04}_{}",
        now_unix_secs()
    ));
    let prev_manifest = CheckpointManifest::load(manifest_path)?;
    let prev_snap_dir = prev_manifest
        .as_ref()
        .map(|m| snapshots_root.join(&m.snapshot_rel_dir))
        .filter(|p| p.is_dir());
    let base = match (&prev_manifest, &prev_snap_dir) {
        (Some(m), Some(dir)) if !m.files.is_empty() => Some(IncrementalBase {
            manifest: m,
            snapshot_dir: dir.as_path(),
        }),
        _ => None,
    };
    let pull_res = pull_dir_via_ssh(
        cli,
        session_name,
        &cfg.remote_ckpt,
        &staging,
        base.as_ref(),
        cancel,
        DEFAULT_TRANSFER_STALL_SECS,
    );
    let outcome = match pull_res {
        Ok(ok) => ok,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    if outcome.files.is_empty() {
        let _ = fs::remove_dir_all(&staging);
        return Ok(None);
    }
    let rel_dir = format!("epoch_{epoch:04}_seq_{next_seq:04}");
    let final_dir = snapshots_root.join(&rel_dir);
    if final_dir.exists() {
        let _ = fs::remove_dir_all(&final_dir);
    }
    fs::rename(&staging, &final_dir).map_err(|e| {
        let _ = fs::remove_dir_all(&staging);
        format!(
            "Failed committing snapshot dir {}: {e}",
            final_dir.display()
        )
    })?;
    let manifest = CheckpointManifest {
        schema: "colabglide.ckpt_manifest.v1".to_string(),
        job_id: cfg.job_id.clone(),
        epoch,
        seq: next_seq,
        snapshot_rel_dir: rel_dir.clone(),
        archive_sha256: outcome.archive_sha256,
        files: outcome.files,
        committed_at: now_unix_secs(),
    };
    manifest.commit(manifest_path)?;
    *seq = next_seq;
    let _ = prune_old_snapshots(&snapshots_root, cfg.keep_checkpoints, &rel_dir);
    if outcome.reused_count > 0 {
        eprintln!(
            "[colabglide] Committed checkpoint epoch={epoch} seq={next_seq} ({} files: {} downloaded, {} hardlink-reused) -> {}",
            manifest.files.len(),
            outcome.downloaded_count,
            outcome.reused_count,
            final_dir.display()
        );
    } else {
        eprintln!(
            "[colabglide] Committed checkpoint epoch={epoch} seq={next_seq} ({} files) -> {}",
            manifest.files.len(),
            final_dir.display()
        );
    }
    Ok(Some(final_dir))
}

fn sync_checkpoint_with_retries(
    cli: &ColabCliConfig,
    session_name: &str,
    cfg: &RelayConfig,
    epoch: u64,
    seq: &mut u64,
    manifest_path: &Path,
    force_cancel: &Arc<AtomicBool>,
) -> Result<Option<PathBuf>, String> {
    let delays = [0u64, 3, 8];
    let mut last_err = String::new();
    for (idx, &delay_s) in delays.iter().enumerate() {
        if force_cancel.load(Ordering::Acquire) {
            return Err("Final checkpoint pull force-cancelled by user".to_string());
        }
        if delay_s > 0 {
            eprintln!(
                "[colabglide] Retrying final checkpoint pull (attempt {}/{}) in {delay_s}s...",
                idx + 1,
                delays.len()
            );
            if !sleep_interruptible(Duration::from_secs(delay_s), force_cancel) {
                return Err("Final checkpoint pull force-cancelled by user".to_string());
            }
        }
        match sync_checkpoint_now(
            cli,
            session_name,
            cfg,
            epoch,
            seq,
            manifest_path,
            force_cancel,
        ) {
            Ok(res) => return Ok(res),
            Err(e) => {
                eprintln!(
                    "[colabglide] Final checkpoint pull attempt {}/{} failed: {e}",
                    idx + 1,
                    delays.len()
                );
                last_err = e;
            }
        }
    }
    Err(last_err)
}

enum FollowEvent {
    Line(String),
    Eof,
}

enum FollowOutcome {
    Receipt(RemoteReceipt),
    Preempted,
    Interrupted { safe_to_pull: bool },
    DrainUnconfirmed,
}

struct FollowCtx<'a> {
    cli: &'a ColabCliConfig,
    session_name: &'a str,
    endpoint: &'a str,
    cfg: &'a RelayConfig,
    epoch: u64,
    lease_ttl_secs: u64,
    initial_acked_fp: String,
    seq: &'a mut u64,
    checkpoints_committed: &'a mut u64,
    latest_snapshot: &'a mut Option<PathBuf>,
    manifest_path: &'a Path,
    drain_deadline: Instant,
    cancel: &'a Arc<AtomicBool>,
    ledger_path: &'a Path,
    ledger: &'a mut RelayLedger,
}

fn stream_until_done_or_preempted(ctx: &mut FollowCtx<'_>) -> Result<FollowOutcome, String> {
    let cli = ctx.cli;
    let session_name = ctx.session_name;
    let endpoint = ctx.endpoint;
    let cfg = ctx.cfg;
    let epoch = ctx.epoch;
    let manifest_path = ctx.manifest_path;
    let drain_deadline = ctx.drain_deadline;
    let cancel = ctx.cancel;
    let ledger_path = ctx.ledger_path;

    let mut drain_sent = false;
    let drain_done = Arc::new(AtomicBool::new(false));
    let drain_confirmed = Arc::new(AtomicBool::new(false));
    let drain_receipt: Arc<Mutex<Option<RemoteReceipt>>> = Arc::new(Mutex::new(None));
    let mut drain_done_seen_at: Option<Instant> = None;
    let mut drain_guard = JoinOnDrop(None);
    let mut reattach_count = 0u32;
    let mut slice_spawn_failures = 0u32;
    let mut slice_seq = 0u64;
    let mut last_sync = Instant::now();
    let mut ckpt_dirty = false;
    let mut last_acked_fp = ctx.initial_acked_fp.clone();
    let mut pending_fp: Option<String> = None;
    let sync_interval = Duration::from_secs(cfg.sync_interval_secs.max(3));
    // Single-variable closed-form ceiling for all `lease_ttl_secs >= 120`:
    //   `slice_secs = (ttl / 6).clamp(15, 30)` and `slice_ceiling_secs = 2 * slice_secs + 15`.
    // Guarantees BOTH full leftover-cell absorption `[55s, 75s]` AND worst-case two-beat gap
    // `3 * slice_secs + 30 <= 0.75 * lease_ttl_secs` (`>= 30s` reconnect margin even at 120s TTL).
    let slice_secs = (ctx.lease_ttl_secs / 6).clamp(15, 30);
    let slice_ceiling_secs = 2 * slice_secs + 15;

    loop {
        slice_seq += 1;
        let beat_token = format!("host-{slice_seq}");
        if cfg.verbose_heartbeats {
            eprintln!("[CG_HOST_SLICE] beat={beat_token} max_secs={slice_secs}");
        }
        let poll_s = (cfg.sync_interval_secs as f64 / 2.0).clamp(1.0, 5.0);
        let (mut child, _tmp_guard) = match cli.spawn_follow_slice(
            session_name,
            &cfg.remote_ckpt,
            poll_s,
            slice_secs,
            &beat_token,
            &last_acked_fp,
        ) {
            Ok(pair) => {
                slice_spawn_failures = 0;
                pair
            }
            Err(e) => {
                slice_spawn_failures += 1;
                if slice_spawn_failures >= 3 {
                    drain_guard.join_now();
                    return Err(format!(
                        "Failed spawning follow slice 3 consecutive times: {e}"
                    ));
                }
                eprintln!(
                    "[colabglide] Transient follow slice spawn warning ({slice_spawn_failures}/3): {e}; retrying..."
                );
                let _ = sleep_interruptible(Duration::from_secs(3), cancel);
                continue;
            }
        };
        let stdout_pipe = child.stdout.take().ok_or("Missing follow stdout")?;
        let stderr_pipe = child.stderr.take().ok_or("Missing follow stderr")?;

        let (tx, rx) = mpsc::channel::<FollowEvent>();
        let t_out = thread::spawn(move || {
            let reader = BufReader::new(stdout_pipe);
            for line in reader.lines().map_while(Result::ok) {
                if tx.send(FollowEvent::Line(line)).is_err() {
                    break;
                }
            }
            let _ = tx.send(FollowEvent::Eof);
        });
        let t_err = thread::spawn(move || {
            let reader = BufReader::new(stderr_pipe);
            for line in reader.lines().map_while(Result::ok) {
                if !line.trim().is_empty() {
                    eprintln!("[colabglide:follow-err] {line}");
                }
            }
        });

        let mut received_receipt: Option<RemoteReceipt> = None;
        let mut slice_completed_cleanly = false;
        let mut drain_grace_finished = false;
        let mut saw_eof = false;
        // Host-side slice ceiling defeats silent half-open WebSocket hangs on #106 token expiry
        // so the host always breaks out, reattaches, and refreshes heartbeat before lease_ttl_secs.
        let mut slice_deadline = Instant::now() + Duration::from_secs(slice_ceiling_secs);

        loop {
            if Instant::now() >= slice_deadline {
                eprintln!(
                    "[colabglide] Follow slice exceeded host ceiling ({slice_ceiling_secs}s); resetting stream to verify liveness and renew heartbeat..."
                );
                break;
            }

            // Trigger graceful drain when wall-clock/CU deadline or Ctrl+C hits.
            let user_cancel = cancel.load(Ordering::Acquire);
            if !drain_sent && (Instant::now() >= drain_deadline || user_cancel) {
                drain_sent = true;
                ctx.ledger.phase = RelayPhase::Draining;
                let _ = ctx.ledger.save(ledger_path);
                let reason = if user_cancel {
                    "Ctrl+C interrupt"
                } else {
                    "graceful generation handover deadline"
                };
                eprintln!(
                    "[colabglide] Triggering graceful drain ({reason}; grace={}s)...",
                    cfg.drain_grace_secs
                );
                let cli_clone = cli.clone();
                let sess_owned = session_name.to_string();
                let grace = cfg.drain_grace_secs;
                let done_bg = Arc::clone(&drain_done);
                let confirmed_bg = Arc::clone(&drain_confirmed);
                let receipt_bg = Arc::clone(&drain_receipt);
                drain_guard = JoinOnDrop(Some(thread::spawn(move || {
                    let arg = grace.to_string();
                    let delays = [0u64, 5, 10];
                    for (idx, &delay_s) in delays.iter().enumerate() {
                        if delay_s > 0 {
                            let _ = cli_clone.list_sessions_with_retry(2);
                            thread::sleep(Duration::from_secs(delay_s));
                        }
                        match cli_clone.run_ssh_agent_op(
                            &sess_owned,
                            "drain",
                            &arg,
                            Duration::from_secs(grace + 30),
                        ) {
                            Ok((0, out, _))
                                if out.contains("CG_DRAINED_CLEAN")
                                    || out.contains("CG_DRAINED_FORCED") =>
                            {
                                if let Some(json_str) = out
                                    .lines()
                                    .find_map(|l| l.trim().strip_prefix("CG_DRAINED_RECEIPT="))
                                {
                                    if let Ok(rec) =
                                        serde_json::from_str::<RemoteReceipt>(json_str.trim())
                                    {
                                        if let Ok(mut slot) = receipt_bg.lock() {
                                            *slot = Some(rec);
                                        }
                                    }
                                }
                                confirmed_bg.store(true, Ordering::Release);
                                eprintln!("[colabglide] remote drain: {}", out.trim());
                                done_bg.store(true, Ordering::Release);
                                return;
                            }
                            Ok((code, out, err)) => {
                                eprintln!(
                                    "[colabglide] remote drain attempt {}/{} unconfirmed (exit {code}): {} {}",
                                    idx + 1,
                                    delays.len(),
                                    out.trim(),
                                    err.trim()
                                );
                            }
                            Err(e) => {
                                eprintln!(
                                    "[colabglide] remote drain attempt {}/{} failed: {e}",
                                    idx + 1,
                                    delays.len()
                                );
                            }
                        }
                    }
                    done_bg.store(true, Ordering::Release);
                })));
            }

            if drain_done.load(Ordering::Acquire) {
                let seen = *drain_done_seen_at.get_or_insert_with(Instant::now);
                // Grant `cmd_follow` a 5s flush window (covering its 2s poll period) to drain
                // remaining job.log tail and deliver `[CG_RECEIPT]` before closing out.
                if seen.elapsed() >= Duration::from_secs(5) {
                    drain_grace_finished = true;
                    break;
                }
            }

            if ckpt_dirty && !drain_sent && last_sync.elapsed() >= sync_interval {
                let sync_start = Instant::now();
                match sync_checkpoint_now(
                    cli,
                    session_name,
                    cfg,
                    epoch,
                    ctx.seq,
                    manifest_path,
                    cancel,
                ) {
                    Ok(Some(path)) => {
                        *ctx.checkpoints_committed += 1;
                        *ctx.latest_snapshot = Some(path);
                        if let Some(fp) = pending_fp.take() {
                            last_acked_fp = fp;
                        }
                        ckpt_dirty = false;
                        // Extend slice deadline ONLY after a verified pull (PULL_ACTIVE kept watchdog alive).
                        slice_deadline += sync_start.elapsed();
                    }
                    Ok(None) => {
                        // Do NOT advance `last_acked_fp` on empty/transient pull so next slice
                        // re-emits `[CG_CKPT_DIRTY]` if the checkpoint files are still on disk.
                        ckpt_dirty = false;
                        slice_deadline += sync_start.elapsed();
                    }
                    Err(e) => {
                        // Keep `ckpt_dirty = true` and do NOT extend `slice_deadline` on failed pull
                        // (SSH may have stalled before `cmd_pull` pulsed `PULL_ACTIVE`).
                        eprintln!(
                            "[colabglide] Periodic checkpoint sync warning (will retry): {e}"
                        );
                    }
                }
                last_sync = Instant::now();
            }

            match rx.recv_timeout(Duration::from_millis(400)) {
                Ok(FollowEvent::Line(line)) => {
                    if let Some(rest) = line.strip_prefix("[CG_CKPT_DIRTY]") {
                        if let Some(fp) = rest
                            .split_whitespace()
                            .find_map(|tok| tok.strip_prefix("fp="))
                        {
                            pending_fp = Some(fp.to_string());
                        }
                        ckpt_dirty = true;
                    } else if line.trim() == "[CG_SLICE_DONE]" {
                        slice_completed_cleanly = true;
                        break;
                    } else if let Some(json_str) = line.strip_prefix("[CG_RECEIPT] ") {
                        match serde_json::from_str::<RemoteReceipt>(json_str.trim()) {
                            Ok(rec) => {
                                received_receipt = Some(rec);
                                break;
                            }
                            Err(e) => {
                                eprintln!("[colabglide] Malformed receipt '{json_str}': {e}");
                            }
                        }
                    } else {
                        println!("{line}");
                        let _ = io::stdout().flush();
                    }
                }
                Ok(FollowEvent::Eof) => {
                    saw_eof = true;
                    break;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    saw_eof = true;
                    break;
                }
            }
        }

        // On clean slice rollover or receipt, give `colab exec` up to 2s to exit cleanly
        // so normal 45s rollovers join reader threads with zero leaked grandchildren/threads.
        let mut exited_cleanly = saw_eof;
        if !exited_cleanly && (slice_completed_cleanly || received_receipt.is_some()) {
            let grace_end = Instant::now() + Duration::from_secs(2);
            while Instant::now() < grace_end {
                match child.try_wait() {
                    Ok(Some(_)) => {
                        exited_cleanly = true;
                        break;
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(50)),
                    Err(_) => break,
                }
            }
        }
        if exited_cleanly {
            let _ = child.wait();
            let _ = t_out.join();
            let _ = t_err.join();
        } else {
            kill_child_tree(&mut child);
            drop(t_out);
            drop(t_err);
        }

        if let Some(rec) = received_receipt {
            drain_guard.join_now();
            return Ok(FollowOutcome::Receipt(rec));
        }

        if drain_grace_finished {
            drain_guard.join_now();
            if let Some(rec) = drain_receipt.lock().ok().and_then(|mut s| s.take()) {
                return Ok(FollowOutcome::Receipt(rec));
            }
            let confirmed = drain_confirmed.load(Ordering::Acquire);
            if cancel.load(Ordering::Acquire) {
                return Ok(FollowOutcome::Interrupted {
                    safe_to_pull: confirmed,
                });
            }
            if confirmed {
                return Ok(FollowOutcome::Receipt(RemoteReceipt {
                    exit_code: 143,
                    stage: "train".to_string(),
                    done: false,
                    drained: true,
                }));
            }
            return Ok(FollowOutcome::DrainUnconfirmed);
        }

        // Normal bounded slice rollover: immediately start next slice with a fresh host beat.
        if slice_completed_cleanly {
            reattach_count = 0;
            continue;
        }

        // Unexpected EOF without receipt or clean slice rollover -> #106 check via `colab sessions`
        // (also refreshes proxy token). NEVER treat a transient API error as dead VM!
        let sessions = cli.list_sessions_with_retry(4).map_err(|e| {
            drain_guard.join_now();
            format!(
                "Follow stream closed and `colab sessions` failed 4 retries (refusing to assume VM dead and risk double-billing): {e}"
            )
        })?;
        let still_alive = sessions
            .iter()
            .any(|s| s.endpoint == endpoint || s.name == session_name);

        if still_alive {
            reattach_count += 1;
            eprintln!(
                "[colabglide] Follow slice dropped while runtime {endpoint} is still active (~1h proxy token refresh #{reattach_count}); reattaching cleanly..."
            );
            let _ = sleep_interruptible(Duration::from_secs(2), cancel);
            continue;
        }

        drain_guard.join_now();
        if let Some(rec) = drain_receipt.lock().ok().and_then(|mut s| s.take()) {
            return Ok(FollowOutcome::Receipt(rec));
        }
        if cancel.load(Ordering::Acquire) {
            return Ok(FollowOutcome::Interrupted {
                safe_to_pull: drain_confirmed.load(Ordering::Acquire),
            });
        }
        return Ok(FollowOutcome::Preempted);
    }
}

pub fn run_relay(
    cli: &ColabCliConfig,
    cfg: &RelayConfig,
    cancel: Arc<AtomicBool>,
    force_cancel: Arc<AtomicBool>,
) -> Result<RelaySummary, String> {
    if cfg.gpus.is_empty() {
        return Err("At least one accelerator must be specified via --gpus".to_string());
    }
    if cfg.cmd.trim().is_empty() {
        return Err("--cmd cannot be empty".to_string());
    }
    if cfg.max_generations == 0 {
        return Err("--max-generations must be >= 1".to_string());
    }
    if !cfg.max_hours_per_gen.is_finite() || cfg.max_hours_per_gen <= 0.0 {
        return Err("--max-hours must be a finite positive number".to_string());
    }
    if !cfg.min_vram_gb.is_finite() || cfg.min_vram_gb < 0.0 {
        return Err("--min-vram-gb must be a finite number >= 0".to_string());
    }
    if !cfg.cu_floor.is_finite() || cfg.cu_floor < 0.0 {
        return Err("--cu-floor must be a finite number >= 0".to_string());
    }
    if !cfg.max_waste_cu.is_finite() || cfg.max_waste_cu <= 0.0 {
        return Err("--max-waste-cu must be a finite positive number".to_string());
    }

    fs::create_dir_all(&cfg.state_dir)
        .map_err(|e| format!("Failed creating state dir {}: {e}", cfg.state_dir.display()))?;
    // Acquire lock in the shared per-user lock directory so two jobs on the same account
    // serialize safely instead of racing on `colab sessions` / #398 cleanup.
    let _account_lock = AccountLockGuard::acquire(&shared_account_lock_dir(), &cli.account_key())?;

    let ledger_path = cfg.state_dir.join("relay_state.json");
    let manifest_path = cfg.state_dir.join("manifest_committed.json");

    let mut ledger =
        RelayLedger::load(&ledger_path)?.unwrap_or_else(|| RelayLedger::new(&cfg.job_id));
    let existing_manifest = CheckpointManifest::load(&manifest_path)?;
    if let Some(ref m) = existing_manifest {
        ledger.epoch = ledger.epoch.max(m.epoch);
    }

    // Boot-Reap: if a previous crash left a tracked VM active, stop and confirm it first.
    if let Some(stale_ep) = ledger
        .active_endpoint
        .clone()
        .or_else(|| ledger.session_name.clone())
    {
        eprintln!("[colabglide] Boot-Reap: stopping leftover runtime {stale_ep} from prior run...");
        cli.stop_and_confirm(&stale_ep)?;
        ledger.active_endpoint = None;
        ledger.session_name = None;
        ledger.phase = RelayPhase::Idle;
        ledger.save(&ledger_path)?;
    }

    let mut scheduler = GpuPoolScheduler::new(cfg.gpus.clone());
    let mut checkpoints_committed = 0u64;
    let mut latest_snapshot: Option<PathBuf> = existing_manifest
        .as_ref()
        .map(|m| cfg.state_dir.join("snapshots").join(&m.snapshot_rel_dir));
    let mut generations_run = 0u64;
    let mut consecutive_provision_failures = 0u32;
    let prefix = sanitize_session_prefix(&cfg.job_id);

    while generations_run < cfg.max_generations {
        if cancel.load(Ordering::Acquire) {
            return Ok(RelaySummary {
                job_id: cfg.job_id.clone(),
                generations_run,
                final_epoch: ledger.epoch,
                checkpoints_committed,
                latest_snapshot_dir: latest_snapshot,
                outcome: "cancelled_before_generation".to_string(),
            });
        }
        if cfg.max_provision_retries > 0
            && consecutive_provision_failures >= cfg.max_provision_retries
        {
            return Err(format!(
                "Exhausted {} consecutive runtime allocation/startup attempts across all requested accelerators; aborting cleanly.",
                cfg.max_provision_retries
            ));
        }

        // Select next accelerator from waterfall with cooldown respect FIRST so free standard
        // CPU specs are not blocked by a CU-billed balance check.
        let pool_idx = match scheduler.pick(Instant::now()) {
            Ok(idx) => idx,
            Err((idx, wait_dur)) => {
                eprintln!(
                    "[colabglide] All accelerator pools cooling down; waiting {}s for {}...",
                    wait_dur.as_secs(),
                    scheduler.specs[idx]
                );
                if !sleep_interruptible(wait_dur, &cancel) {
                    break;
                }
                idx
            }
        };
        let spec = scheduler.specs[pool_idx].clone();

        // Query live CU balance before provisioning whenever the selected spec is CU-billed
        // (any GPU or CPU:hm) and --cu-floor > 0. Transient API errors retry; genuine low
        // balance aborts immediately.
        if spec.is_billed() && cfg.cu_floor > 0.0 {
            let u = match cli.usage_with_retry(3) {
                Ok(u) => u,
                Err(e) => {
                    consecutive_provision_failures += 1;
                    eprintln!(
                        "[colabglide] Transient CU balance query error before allocating {} (attempt {}): {e}; retrying in 10s...",
                        spec, consecutive_provision_failures
                    );
                    if !sleep_interruptible(Duration::from_secs(10), &cancel) {
                        break;
                    }
                    continue;
                }
            };
            if !u.balance_cu.is_finite() || u.balance_cu <= cfg.cu_floor {
                return Err(format!(
                    "Compute unit balance ({:.2} CU) is at or below --cu-floor ({:.2} CU); refusing to provision billed runtime {}.",
                    u.balance_cu, cfg.cu_floor, spec
                ));
            }
        }

        // Snapshot S_before BEFORE single-shot assign (#398 defense).
        let before_sessions = match cli.list_sessions_with_retry(4) {
            Ok(s) => s,
            Err(e) => {
                consecutive_provision_failures += 1;
                eprintln!(
                    "[colabglide] Transient `colab sessions` snapshot error (attempt {}): {e}; retrying in 10s...",
                    consecutive_provision_failures
                );
                if !sleep_interruptible(Duration::from_secs(10), &cancel) {
                    break;
                }
                continue;
            }
        };
        let baseline_endpoints: BTreeSet<String> =
            before_sessions.iter().map(|s| s.endpoint.clone()).collect();

        let next_epoch = ledger.epoch + 1;
        let next_gen = ledger.generation + 1;
        let session_name = if consecutive_provision_failures == 0 {
            format!("cg-{prefix}-g{next_gen}")
        } else {
            format!(
                "cg-{prefix}-g{next_gen}-r{}",
                consecutive_provision_failures + 1
            )
        };

        ledger.phase = RelayPhase::Provisioning;
        ledger.session_name = Some(session_name.clone());
        ledger.active_endpoint = None;
        ledger.gpu_spec = Some(spec.label());
        ledger.save(&ledger_path)?;

        eprintln!(
            "[colabglide] Generation #{next_gen} (epoch={next_epoch}): provisioning {} as [{session_name}]...",
            spec
        );

        let claimed_entry: SessionEntry = match cli.provision_single_shot(&session_name, &spec) {
            ProvisionOutcome::ConfirmedReady => {
                let sessions = cli.list_sessions_with_retry(3)?;
                if let Some(entry) = sessions.into_iter().find(|s| s.name == session_name) {
                    entry
                } else {
                    // Eventual consistency or unnamed runtime: reconcile against S_before
                    // instead of blindly allocating another GPU!
                    eprintln!(
                        "[colabglide] Session [{session_name}] reported READY but not yet listed; running #398 reconciliation..."
                    );
                    let cancel_ref = &cancel;
                    match cli.reconcile_after_ambiguous(
                        &session_name,
                        &baseline_endpoints,
                        cfg.exclusive_account,
                        &|| cancel_ref.load(Ordering::Acquire),
                    )? {
                        ReconcileResult::ClaimedNamed(entry) => entry,
                        ReconcileResult::CleanedOrphans(n) => {
                            consecutive_provision_failures += 1;
                            let d = scheduler.record_failure(pool_idx, Instant::now());
                            eprintln!(
                                "[colabglide] Stopped {n} unnamed runtime(s) after missing-READY; backing off {}s.",
                                d.as_secs()
                            );
                            ledger.session_name = None;
                            ledger.phase = RelayPhase::Idle;
                            ledger.save(&ledger_path)?;
                            continue;
                        }
                        ReconcileResult::ConfirmedNoneCreated => {
                            consecutive_provision_failures += 1;
                            let d = scheduler.record_failure(pool_idx, Instant::now());
                            eprintln!(
                                "[colabglide] Confirmed 0 VMs created; backing off {}s.",
                                d.as_secs()
                            );
                            ledger.session_name = None;
                            ledger.phase = RelayPhase::Idle;
                            ledger.save(&ledger_path)?;
                            continue;
                        }
                        ReconcileResult::Cancelled => break,
                    }
                }
            }
            ProvisionOutcome::ConfirmedRejected(reason) => {
                consecutive_provision_failures += 1;
                let d = scheduler.record_failure(pool_idx, Instant::now());
                eprintln!(
                    "[colabglide] {} rejected ({reason}); cooling down pool for {}s.",
                    spec,
                    d.as_secs()
                );
                ledger.session_name = None;
                ledger.phase = RelayPhase::Idle;
                ledger.save(&ledger_path)?;
                continue;
            }
            ProvisionOutcome::AmbiguousMustReconcile(reason) => {
                eprintln!(
                    "[colabglide] Ambiguous assign error ({reason}); running #398 5s/15s/35s orphan reconciliation..."
                );
                let cancel_ref = &cancel;
                match cli.reconcile_after_ambiguous(
                    &session_name,
                    &baseline_endpoints,
                    cfg.exclusive_account,
                    &|| cancel_ref.load(Ordering::Acquire),
                )? {
                    ReconcileResult::ClaimedNamed(entry) => entry,
                    ReconcileResult::CleanedOrphans(n) => {
                        consecutive_provision_failures += 1;
                        let d = scheduler.record_failure(pool_idx, Instant::now());
                        eprintln!(
                            "[colabglide] Reconciled & stopped {n} late unnamed orphan(s); cooling down {} for {}s.",
                            spec,
                            d.as_secs()
                        );
                        ledger.session_name = None;
                        ledger.phase = RelayPhase::Idle;
                        ledger.save(&ledger_path)?;
                        continue;
                    }
                    ReconcileResult::ConfirmedNoneCreated => {
                        consecutive_provision_failures += 1;
                        let d = scheduler.record_failure(pool_idx, Instant::now());
                        eprintln!(
                            "[colabglide] Confirmed 0 late VMs created; cooling down {} for {}s.",
                            spec,
                            d.as_secs()
                        );
                        ledger.session_name = None;
                        ledger.phase = RelayPhase::Idle;
                        ledger.save(&ledger_path)?;
                        continue;
                    }
                    ReconcileResult::Cancelled => break,
                }
            }
        };

        // Commit generation/epoch bump only once a runtime is genuinely allocated,
        // and arm the RAII guard immediately with authoritative endpoint ID (`m-s-...`).
        // Do NOT reset `consecutive_provision_failures` yet — wait until startup succeeds and
        // the generation runs stably so persistent post-provision failures (e.g. A100 40G lottery)
        // cannot bypass `--max-provision-retries`.
        ledger.epoch = next_epoch;
        ledger.generation = next_gen;
        ledger.active_endpoint = Some(claimed_entry.endpoint.clone());
        ledger.phase = RelayPhase::Active;
        ledger.save(&ledger_path)?;
        let mut lease_guard = SessionLeaseGuard::new(cli, ledger_path.clone(), ledger.clone());
        lease_guard.arm(claimed_entry.endpoint.clone());

        eprintln!(
            "[colabglide] Attached [{session_name}] -> {} ({} / {})",
            claimed_entry.endpoint, claimed_entry.hardware, claimed_entry.shape
        );

        // Defeat A100 40G/80G lottery via live nvidia-smi probe before paying for hours of run.
        if spec.is_gpu() && cfg.min_vram_gb > 0.0 {
            match cli.probe_gpu_vram(&session_name) {
                Ok(Some((gpu_name, vram_gb))) => {
                    eprintln!("[colabglide] Verified GPU: {gpu_name} ({vram_gb:.1} GiB VRAM)");
                    // Allow 1.0 GiB hardware reporting slack (e.g. H100 81559 MiB = 79.65 GiB).
                    if vram_gb + 1.0 < cfg.min_vram_gb {
                        eprintln!(
                            "[colabglide] VRAM {:.1} GiB < required {:.1} GiB; releasing VM and falling back...",
                            vram_gb, cfg.min_vram_gb
                        );
                        lease_guard.release_now()?;
                        ledger = lease_guard.ledger.clone();
                        consecutive_provision_failures += 1;
                        scheduler.record_failure(pool_idx, Instant::now());
                        continue;
                    }
                }
                Ok(None) => {
                    eprintln!(
                        "[colabglide] Expected GPU but nvidia-smi reported NONE; releasing VM..."
                    );
                    lease_guard.release_now()?;
                    ledger = lease_guard.ledger.clone();
                    consecutive_provision_failures += 1;
                    scheduler.record_failure(pool_idx, Instant::now());
                    continue;
                }
                Err(e) => {
                    eprintln!(
                        "[colabglide] Transient GPU VRAM probe failure on {session_name}: {e}; releasing VM and retrying..."
                    );
                    lease_guard.release_now()?;
                    ledger = lease_guard.ledger.clone();
                    consecutive_provision_failures += 1;
                    scheduler.record_failure(pool_idx, Instant::now());
                    continue;
                }
            }
        }

        // Bootstrap VM agent, upload code, and restore latest committed checkpoint (if any).
        // Transient remote/network failures release the VM cleanly and retry on a fresh runtime.
        if let Err(e) = bootstrap_vm_agent(cli, &session_name) {
            eprintln!(
                "[colabglide] Transient VM agent bootstrap failed on {session_name}: {e}; releasing VM and retrying..."
            );
            lease_guard.release_now()?;
            ledger = lease_guard.ledger.clone();
            consecutive_provision_failures += 1;
            scheduler.record_failure(pool_idx, Instant::now());
            continue;
        }
        if let Some(ref code_dir) = cfg.code_dir {
            match push_dir_via_ssh(
                cli,
                &session_name,
                code_dir,
                &cfg.remote_workdir,
                UploadFilterMode::Workspace,
                &cancel,
                DEFAULT_TRANSFER_STALL_SECS,
            ) {
                Ok((sha, n_files)) => {
                    eprintln!(
                        "[colabglide] Synced code ({n_files} files, sha256={}..) -> {}",
                        &sha[..12],
                        cfg.remote_workdir
                    );
                }
                Err(e) => {
                    if cancel.load(Ordering::Acquire) {
                        lease_guard.release_now()?;
                        break;
                    }
                    eprintln!(
                        "[colabglide] Transient code upload failed on {session_name}: {e}; releasing VM and retrying..."
                    );
                    lease_guard.release_now()?;
                    ledger = lease_guard.ledger.clone();
                    consecutive_provision_failures += 1;
                    scheduler.record_failure(pool_idx, Instant::now());
                    continue;
                }
            }
        }

        let committed = CheckpointManifest::load(&manifest_path)?;
        let resuming = if let Some(ref m) = committed {
            let snap_dir = cfg.state_dir.join("snapshots").join(&m.snapshot_rel_dir);
            if !snap_dir.is_dir() {
                lease_guard.release_now()?;
                return Err(format!(
                    "Committed checkpoint directory missing on disk: {}",
                    snap_dir.display()
                ));
            }
            let (sha, n_files) = match push_dir_via_ssh(
                cli,
                &session_name,
                &snap_dir,
                &cfg.remote_ckpt,
                UploadFilterMode::Verbatim,
                &cancel,
                DEFAULT_TRANSFER_STALL_SECS,
            ) {
                Ok(res) => res,
                Err(e) => {
                    if cancel.load(Ordering::Acquire) {
                        lease_guard.release_now()?;
                        break;
                    }
                    eprintln!(
                        "[colabglide] Transient checkpoint restore upload failed on {session_name}: {e}; releasing VM and retrying..."
                    );
                    lease_guard.release_now()?;
                    ledger = lease_guard.ledger.clone();
                    consecutive_provision_failures += 1;
                    scheduler.record_failure(pool_idx, Instant::now());
                    continue;
                }
            };
            if n_files != m.files.len() {
                lease_guard.release_now()?;
                return Err(format!(
                    "Checkpoint restore cardinality mismatch for epoch={} seq={}: pushed {} files from {} but manifest committed {} files; released runtime.",
                    m.epoch,
                    m.seq,
                    n_files,
                    snap_dir.display(),
                    m.files.len()
                ));
            }
            eprintln!(
                "[colabglide] Restored checkpoint epoch={} seq={} ({n_files} files, sha256={}..) -> {}",
                m.epoch,
                m.seq,
                &sha[..12],
                cfg.remote_ckpt
            );
            true
        } else {
            false
        };

        // Re-read live post-allocation CU balance & burn rate AFTER VM allocation so TTL and
        // `--cu-floor` drain budget use the true active runtime burn rate (never stale pre-allocation 0.0).
        let observed_usage = match observe_post_allocation_usage(
            &spec,
            cfg.cu_floor,
            &[0, 3, 6, 10, 15],
            || cli.usage_with_retry(2),
            thread::sleep,
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            PostAllocUsageOutcome::LowBalanceAbort(err) => {
                lease_guard.release_now()?;
                return Err(err);
            }
            PostAllocUsageOutcome::RetryableFailure(err) => {
                eprintln!(
                    "[colabglide] Post-allocation usage observation failed on {session_name}: {err}; releasing VM and retrying..."
                );
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                consecutive_provision_failures += 1;
                scheduler.record_failure(pool_idx, Instant::now());
                continue;
            }
        };
        if let Some(ref warn) = observed_usage.warning {
            eprintln!("[colabglide] WARNING: {warn}");
        }
        let usage_live = observed_usage.usage;
        let live_rate = usage_live
            .as_ref()
            .map(|u| u.rate_cu_per_hr)
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(0.0);
        let lease_ttl_secs = compute_lease_ttl_secs(cfg.max_waste_cu, live_rate, 15.0, 480);
        let drain_budget_secs = compute_drain_budget_secs(
            cfg.max_hours_per_gen,
            usage_live.as_ref().map(|u| u.balance_cu),
            cfg.cu_floor,
            usage_live.as_ref().map(|u| u.rate_cu_per_hr),
            cfg.safety_margin_secs,
        );

        let mut env_map = cfg.extra_env.clone();
        env_map.insert("COLABGLIDE_GENERATION".to_string(), next_gen.to_string());
        env_map.insert("COLABGLIDE_EPOCH".to_string(), next_epoch.to_string());
        env_map.insert(
            "COLABGLIDE_RESUME".to_string(),
            if resuming { "1" } else { "0" }.to_string(),
        );
        env_map.insert("COLABGLIDE_CKPT_DIR".to_string(), cfg.remote_ckpt.clone());
        env_map.insert(
            "COLABGLIDE_DRAIN_FILE".to_string(),
            "/tmp/colabglide/drain".to_string(),
        );
        env_map.insert(
            "COLABGLIDE_DONE_FILE".to_string(),
            "/tmp/colabglide/done".to_string(),
        );

        let active_cmd = if resuming {
            cfg.resume_cmd.as_deref().unwrap_or(&cfg.cmd)
        } else {
            &cfg.cmd
        };
        let payload = serde_json::json!({
            "cmd": active_cmd,
            "setup_cmd": cfg.setup_cmd,
            "cwd": cfg.remote_workdir,
            "remote_ckpt": cfg.remote_ckpt,
            "lease_ttl_secs": lease_ttl_secs,
            "post_exit_ttl_secs": 300,
            "env": env_map,
        });
        let initial_acked_fp = match start_remote_job(cli, &session_name, &payload.to_string()) {
            Ok(fp) => fp,
            Err(e) => {
                eprintln!(
                    "[colabglide] Transient remote job start failed on {session_name}: {e}; releasing VM and retrying..."
                );
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                consecutive_provision_failures += 1;
                scheduler.record_failure(pool_idx, Instant::now());
                continue;
            }
        };

        let gen_started = Instant::now();
        let drain_deadline = gen_started + Duration::from_secs(drain_budget_secs);
        eprintln!(
            "[colabglide] Streaming live logs (handover deadline in {}s, host-paced dead-man TTL={}s)...",
            drain_budget_secs, lease_ttl_secs
        );

        let mut seq = 0u64;
        let follow_outcome = match stream_until_done_or_preempted(&mut FollowCtx {
            cli,
            session_name: &session_name,
            endpoint: &claimed_entry.endpoint,
            cfg,
            epoch: next_epoch,
            lease_ttl_secs,
            initial_acked_fp,
            seq: &mut seq,
            checkpoints_committed: &mut checkpoints_committed,
            latest_snapshot: &mut latest_snapshot,
            manifest_path: &manifest_path,
            drain_deadline,
            cancel: &cancel,
            ledger_path: &ledger_path,
            ledger: &mut lease_guard.ledger,
        }) {
            Ok(out) => out,
            Err(e) => {
                eprintln!(
                    "[colabglide] Follow stream aborted with transport error on {session_name}: {e}; confirming runtime release before retry..."
                );
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                consecutive_provision_failures += 1;
                scheduler.record_failure(pool_idx, Instant::now());
                continue;
            }
        };

        generations_run += 1;
        let ran_secs = gen_started.elapsed().as_secs();

        match follow_outcome {
            FollowOutcome::Receipt(receipt) => {
                // Pull final checkpoint with retries BEFORE releasing the VM.
                // Pass `force_cancel` (NOT `cancel`) so 1st Ctrl+C graceful saves complete cleanly.
                let final_pull_res = sync_checkpoint_with_retries(
                    cli,
                    &session_name,
                    cfg,
                    next_epoch,
                    &mut seq,
                    &manifest_path,
                    &force_cancel,
                );
                if let Ok(Some(ref path)) = final_pull_res {
                    checkpoints_committed += 1;
                    latest_snapshot = Some(path.clone());
                }

                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                consecutive_provision_failures = 0;
                scheduler.record_success(pool_idx);

                let verdict = classify_receipt(&receipt, cancel.load(Ordering::Acquire));
                match verdict {
                    GenerationVerdict::Completed => {
                        if let Err(pull_err) = final_pull_res {
                            ledger.phase = RelayPhase::Failed;
                            ledger.save(&ledger_path)?;
                            return Err(format!(
                                "Remote job exited 0 on generation #{next_gen}, but final checkpoint pull failed after 3 attempts (refusing to report completed with unverified final weights): {pull_err}"
                            ));
                        }
                        ledger.phase = RelayPhase::Completed;
                        ledger.save(&ledger_path)?;
                        return Ok(RelaySummary {
                            job_id: cfg.job_id.clone(),
                            generations_run,
                            final_epoch: ledger.epoch,
                            checkpoints_committed,
                            latest_snapshot_dir: latest_snapshot,
                            outcome: "completed".to_string(),
                        });
                    }
                    GenerationVerdict::DrainedForHandover => {
                        if let Err(pull_err) = final_pull_res {
                            ledger.phase = RelayPhase::Failed;
                            ledger.save(&ledger_path)?;
                            return Err(format!(
                                "Generation #{next_gen} drained cleanly, but final checkpoint pull failed after 3 attempts (refusing to boot next generation on stale weights): {pull_err}"
                            ));
                        }
                        eprintln!(
                            "[colabglide] Generation #{next_gen} drained cleanly after {ran_secs}s; handing over to next VM..."
                        );
                        ledger.phase = RelayPhase::Idle;
                        ledger.save(&ledger_path)?;
                    }
                    GenerationVerdict::CancelledByUser => {
                        if let Err(pull_err) = final_pull_res {
                            eprintln!(
                                "[colabglide] WARNING: final checkpoint pull failed on Ctrl+C cancel: {pull_err}"
                            );
                        }
                        ledger.phase = RelayPhase::Idle;
                        ledger.save(&ledger_path)?;
                        return Ok(RelaySummary {
                            job_id: cfg.job_id.clone(),
                            generations_run,
                            final_epoch: ledger.epoch,
                            checkpoints_committed,
                            latest_snapshot_dir: latest_snapshot,
                            outcome: "cancelled_cleanly".to_string(),
                        });
                    }
                    GenerationVerdict::JobFailed { exit_code, stage } => {
                        if let Err(pull_err) = final_pull_res {
                            eprintln!(
                                "[colabglide] Post-failure checkpoint pull warning: {pull_err}"
                            );
                        }
                        ledger.phase = RelayPhase::Failed;
                        ledger.save(&ledger_path)?;
                        return Err(format!(
                            "Remote job failed in stage '{stage}' with exit code {exit_code} on generation #{next_gen} (refusing to spin up duplicate VMs for a failing script)."
                        ));
                    }
                }
            }
            FollowOutcome::Interrupted { safe_to_pull } => {
                if safe_to_pull {
                    let pull_res = sync_checkpoint_with_retries(
                        cli,
                        &session_name,
                        cfg,
                        next_epoch,
                        &mut seq,
                        &manifest_path,
                        &force_cancel,
                    );
                    match pull_res {
                        Ok(Some(path)) => {
                            checkpoints_committed += 1;
                            latest_snapshot = Some(path);
                        }
                        Ok(None) => {}
                        Err(e) => {
                            eprintln!("[colabglide] WARNING: interrupt checkpoint pull failed: {e}")
                        }
                    }
                } else {
                    eprintln!(
                        "[colabglide] Skipping live pull on unconfirmed interrupt drain to preserve last verified snapshot."
                    );
                }
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                ledger.phase = RelayPhase::Idle;
                ledger.save(&ledger_path)?;
                return Ok(RelaySummary {
                    job_id: cfg.job_id.clone(),
                    generations_run,
                    final_epoch: ledger.epoch,
                    checkpoints_committed,
                    latest_snapshot_dir: latest_snapshot,
                    outcome: "interrupted_cleanly".to_string(),
                });
            }
            FollowOutcome::DrainUnconfirmed => {
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                ledger.phase = RelayPhase::Failed;
                ledger.save(&ledger_path)?;
                return Err(format!(
                    "Scheduled handover drain on generation #{next_gen} ({session_name}) could not be confirmed across 3 retries; released runtime without pulling live in-flight weights and aborted fail-closed to protect committed checkpoint state."
                ));
            }
            FollowOutcome::Preempted => {
                eprintln!(
                    "[colabglide] Runtime {} was preempted/disconnected after {ran_secs}s; confirming cleanup before continuing relay...",
                    claimed_entry.endpoint
                );
                // Fail closed: never allocate a replacement GPU if we cannot confirm the old one is gone!
                lease_guard.release_now()?;
                ledger = lease_guard.ledger.clone();
                ledger.phase = RelayPhase::Idle;
                ledger.save(&ledger_path)?;
                if ran_secs < 60 {
                    consecutive_provision_failures += 1;
                    scheduler.record_failure(pool_idx, Instant::now());
                } else {
                    consecutive_provision_failures = 0;
                    scheduler.record_success(pool_idx);
                }
            }
        }
    }

    let outcome = if cancel.load(Ordering::Acquire) {
        "cancelled_before_generation".to_string()
    } else {
        format!("reached_max_generations ({})", cfg.max_generations)
    };
    Ok(RelaySummary {
        job_id: cfg.job_id.clone(),
        generations_run,
        final_epoch: ledger.epoch,
        checkpoints_committed,
        latest_snapshot_dir: latest_snapshot,
        outcome,
    })
}

#[derive(Debug, Clone, PartialEq)]
struct ObservedUsage {
    usage: Option<UsageInfo>,
    warning: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum PostAllocUsageOutcome {
    Ready(ObservedUsage),
    LowBalanceAbort(String),
    RetryableFailure(String),
}

/// Observe live post-allocation CU balance and burn rate, decoupling burn-rate observation from
/// `--cu-floor` fail-closed enforcement:
/// - For CU-billed runtimes (`spec.is_billed()`: any GPU or `CPU:hm`), polls `wait_schedule_secs`
///   to observe a strictly positive finite burn rate (`rate_cu_per_hr > 0.0`). When `cu_floor > 0.0`,
///   immediately aborts on genuine low balance (`balance_cu <= cu_floor`) and returns
///   `RetryableFailure` (release + retry) if API errors or billing lag prevent positive rate observation.
/// - For standard free `CPU` (`!spec.is_billed()`), accepts legitimate `0.00 CU/hr` immediately
///   without false failures under default `--cu-floor 5.0`, while still enforcing `cu_floor` if
///   Colab ever reports a positive burn rate on that runtime.
/// - When `cu_floor <= 0.0`, retains the best observed `Ok(UsageInfo)` and surfaces an explicit
///   warning on errors or non-positive GPU burn rates instead of silently dropping errors.
fn observe_post_allocation_usage<F, S>(
    spec: &GpuSpec,
    cu_floor: f64,
    wait_schedule_secs: &[u64],
    mut fetch_usage: F,
    mut sleep_fn: S,
) -> PostAllocUsageOutcome
where
    F: FnMut() -> Result<UsageInfo, String>,
    S: FnMut(Duration),
{
    let billed = spec.is_billed();
    let mut best_usage: Option<UsageInfo> = None;
    let mut has_positive_rate = false;
    let mut last_err: Option<String> = None;
    let mut had_fetch_err = false;

    for &wait_s in wait_schedule_secs {
        if wait_s > 0 {
            sleep_fn(Duration::from_secs(wait_s));
        }
        match fetch_usage() {
            Ok(u) => {
                let positive_rate = u.rate_cu_per_hr.is_finite() && u.rate_cu_per_hr > 0.0;
                if cu_floor > 0.0
                    && (billed || positive_rate)
                    && (!u.balance_cu.is_finite() || u.balance_cu <= cu_floor)
                {
                    return PostAllocUsageOutcome::LowBalanceAbort(format!(
                        "Post-allocation Compute Unit balance ({:.2} CU) is at or below --cu-floor ({:.2} CU); released runtime.",
                        u.balance_cu, cu_floor
                    ));
                }
                if positive_rate || !has_positive_rate {
                    best_usage = Some(u.clone());
                }
                if positive_rate {
                    has_positive_rate = true;
                    break;
                }
                // Standard free CPU legitimately reports 0.00 CU/hr on both free and Pro accounts.
                if !billed {
                    break;
                }
                last_err = Some(format!(
                    "post-allocation usage reported non-positive burn rate ({:.4} CU/hr) on {}",
                    u.rate_cu_per_hr, spec
                ));
            }
            Err(e) => {
                had_fetch_err = true;
                last_err = Some(e);
            }
        }
    }

    if cu_floor > 0.0 {
        if has_positive_rate || (!billed && best_usage.is_some()) {
            return PostAllocUsageOutcome::Ready(ObservedUsage {
                usage: best_usage,
                warning: None,
            });
        }
        return PostAllocUsageOutcome::RetryableFailure(format!(
            "Failed observing live post-allocation burn rate on {} for --cu-floor {:.2}: {}",
            spec,
            cu_floor,
            last_err.unwrap_or_else(|| "unknown error".to_string())
        ));
    }

    let warning = if best_usage.is_none() {
        Some(format!(
            "Failed observing post-allocation usage on {}: {}; falling back to default lease TTL.",
            spec,
            last_err.unwrap_or_else(|| "unknown error".to_string())
        ))
    } else if billed && !has_positive_rate {
        let detail = last_err.unwrap_or_else(|| "non-positive burn rate".to_string());
        Some(format!(
            "Post-allocation usage on billed runtime {} did not report a positive burn rate ({detail}); falling back to default lease TTL.",
            spec
        ))
    } else if had_fetch_err && !has_positive_rate {
        Some(format!(
            "Transient post-allocation usage error on {} ({}); proceeding with best observed usage.",
            spec,
            last_err.unwrap_or_else(|| "unknown error".to_string())
        ))
    } else {
        None
    };

    PostAllocUsageOutcome::Ready(ObservedUsage {
        usage: best_usage,
        warning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drained_exit_zero_hands_over_instead_of_false_completion() {
        let rec = RemoteReceipt {
            exit_code: 0,
            stage: "train".to_string(),
            done: false,
            drained: true,
        };
        assert_eq!(
            classify_receipt(&rec, false),
            GenerationVerdict::DrainedForHandover
        );

        let rec_done = RemoteReceipt {
            exit_code: 0,
            stage: "train".to_string(),
            done: true,
            drained: true,
        };
        assert_eq!(
            classify_receipt(&rec_done, false),
            GenerationVerdict::Completed
        );

        let rec_fail = RemoteReceipt {
            exit_code: 1,
            stage: "train".to_string(),
            done: false,
            drained: false,
        };
        assert_eq!(
            classify_receipt(&rec_fail, false),
            GenerationVerdict::JobFailed {
                exit_code: 1,
                stage: "train".to_string()
            }
        );
    }

    #[test]
    fn gpu_scheduler_falls_back_on_cooldown() {
        let specs = vec![
            GpuSpec::parse("H100").unwrap(),
            GpuSpec::parse("A100:hm").unwrap(),
        ];
        let mut sched = GpuPoolScheduler::new(specs);
        let now = Instant::now();
        assert_eq!(sched.pick(now).unwrap(), 0);
        let wait = sched.record_failure(0, now);
        assert_eq!(wait, Duration::from_secs(15));
        assert_eq!(sched.pick(now).unwrap(), 1);
        let _ = sched.record_failure(1, now);
        assert!(sched.pick(now).is_err());
    }

    #[test]
    fn post_allocation_usage_enforces_cu_floor_and_gpu_polling_independently() {
        let gpu = GpuSpec::parse("H100").unwrap();
        let cpu_hm = GpuSpec::parse("CPU:hm").unwrap();
        let cpu = GpuSpec::parse("CPU").unwrap();

        // 1. GPU with --cu-floor 0 still polls past stale t=0 zero rate to observe active burn rate.
        let mut calls = 0usize;
        let mut sleeps = Vec::new();
        let obs = match observe_post_allocation_usage(
            &gpu,
            0.0,
            &[0, 3, 6, 10, 15],
            || {
                calls += 1;
                Ok(UsageInfo {
                    balance_cu: 100.0,
                    rate_cu_per_hr: if calls == 1 { 0.0 } else { 11.5 },
                    active_assignments: 1,
                })
            },
            |d| sleeps.push(d.as_secs()),
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            other => panic!("expected Ready, got {other:?}"),
        };
        assert_eq!(obs.usage.unwrap().rate_cu_per_hr, 11.5);
        assert!(obs.warning.is_none());
        assert_eq!(sleeps, vec![3]);

        // 2. Paid CPU:hm with --cu-floor > 0 accepts low positive rate (0.02 CU/hr) and enforces balance.
        let obs_cpu = match observe_post_allocation_usage(
            &cpu_hm,
            5.0,
            &[0, 3, 6],
            || {
                Ok(UsageInfo {
                    balance_cu: 50.0,
                    rate_cu_per_hr: 0.02,
                    active_assignments: 1,
                })
            },
            |_| {},
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            other => panic!("expected Ready, got {other:?}"),
        };
        assert_eq!(obs_cpu.usage.unwrap().rate_cu_per_hr, 0.02);

        let low_bal = observe_post_allocation_usage(
            &cpu_hm,
            5.0,
            &[0, 3, 6],
            || {
                Ok(UsageInfo {
                    balance_cu: 4.5,
                    rate_cu_per_hr: 0.07,
                    active_assignments: 1,
                })
            },
            |_| {},
        );
        assert!(matches!(low_bal, PostAllocUsageOutcome::LowBalanceAbort(_)));

        let api_err = observe_post_allocation_usage(
            &cpu_hm,
            5.0,
            &[0, 3, 6],
            || Err("HTTP 503".to_string()),
            |_| {},
        );
        assert!(matches!(
            api_err,
            PostAllocUsageOutcome::RetryableFailure(_)
        ));

        // 3. Free standard CPU works out-of-the-box EVEN under default --cu-floor 5.0 (0 sleeps).
        let mut free_sleeps = 0usize;
        let obs_free_default = match observe_post_allocation_usage(
            &cpu,
            5.0,
            &[0, 3, 6, 10, 15],
            || {
                Ok(UsageInfo {
                    balance_cu: 0.0,
                    rate_cu_per_hr: 0.0,
                    active_assignments: 1,
                })
            },
            |_| free_sleeps += 1,
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            other => panic!("expected Ready for free standard CPU, got {other:?}"),
        };
        assert_eq!(free_sleeps, 0);
        assert!(obs_free_default.warning.is_none());

        // 4. GPU with --cu-floor 0 emits explicit warning instead of silently dropping errors.
        let obs_warn = match observe_post_allocation_usage(
            &gpu,
            0.0,
            &[0, 3, 6],
            || Err("network timeout".to_string()),
            |_| {},
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            other => panic!("expected Ready with warning, got {other:?}"),
        };
        assert!(obs_warn.usage.is_none());
        assert!(obs_warn
            .warning
            .as_deref()
            .unwrap_or("")
            .contains("network timeout"));

        // 5. Billed CPU:hm with --cu-floor 0 also warns if burn rate stayed non-positive.
        let obs_cpu_hm_warn = match observe_post_allocation_usage(
            &cpu_hm,
            0.0,
            &[0, 3],
            || {
                Ok(UsageInfo {
                    balance_cu: 100.0,
                    rate_cu_per_hr: 0.0,
                    active_assignments: 1,
                })
            },
            |_| {},
        ) {
            PostAllocUsageOutcome::Ready(obs) => obs,
            other => panic!("expected Ready with warning for billed CPU:hm, got {other:?}"),
        };
        assert!(obs_cpu_hm_warn
            .warning
            .as_deref()
            .unwrap_or("")
            .contains("billed runtime CPU:hm"));
    }
}
