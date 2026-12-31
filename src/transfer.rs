use crate::cli_client::{kill_child_tree, kill_pid_tree, ColabCliConfig};
use crate::state::{CheckpointFileEntry, CheckpointManifest};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_TRANSFER_STALL_SECS: u64 = 180;
pub const DELTA_MANIFEST_ENTRY: &str = ".colabglide_delta_manifest.json";

fn elapsed_ms(origin: Instant) -> u64 {
    origin.elapsed().as_millis().min(u64::MAX as u128) as u64
}

struct ActivityWriter<W: Write> {
    inner: W,
    origin: Instant,
    last_activity_ms: Arc<AtomicU64>,
}

impl<W: Write> Write for ActivityWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        if n > 0 {
            self.last_activity_ms
                .store(elapsed_ms(self.origin), Ordering::Release);
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ActivityReader<R: Read> {
    inner: R,
    origin: Instant,
    last_activity_ms: Arc<AtomicU64>,
}

impl<R: Read> Read for ActivityReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.last_activity_ms
                .store(elapsed_ms(self.origin), Ordering::Release);
        }
        Ok(n)
    }
}

struct TransferStallWatchdog {
    stop_tx: Option<mpsc::Sender<()>>,
    handle: Option<thread::JoinHandle<()>>,
    stalled: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}

impl TransferStallWatchdog {
    fn spawn(
        child_pid: u32,
        origin: Instant,
        last_activity_ms: Arc<AtomicU64>,
        stall_timeout_secs: u64,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let stalled = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        let stalled_bg = Arc::clone(&stalled);
        let cancelled_bg = Arc::clone(&cancelled);
        let timeout_ms = stall_timeout_secs.max(10).saturating_mul(1000);
        let handle = thread::spawn(move || loop {
            match stop_rx.recv_timeout(Duration::from_millis(250)) {
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.load(Ordering::Acquire) {
                        cancelled_bg.store(true, Ordering::Release);
                        kill_pid_tree(child_pid);
                        break;
                    }
                    let idle_ms =
                        elapsed_ms(origin).saturating_sub(last_activity_ms.load(Ordering::Acquire));
                    if idle_ms >= timeout_ms {
                        stalled_bg.store(true, Ordering::Release);
                        kill_pid_tree(child_pid);
                        break;
                    }
                }
            }
        });
        Self {
            stop_tx: Some(stop_tx),
            handle: Some(handle),
            stalled,
            cancelled,
        }
    }

    fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for TransferStallWatchdog {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct IncrementalBase<'a> {
    pub manifest: &'a CheckpointManifest,
    pub snapshot_dir: &'a Path,
}

#[derive(Debug, Clone)]
pub struct PullOutcome {
    pub archive_sha256: String,
    pub files: Vec<CheckpointFileEntry>,
    pub downloaded_count: usize,
    pub reused_count: usize,
}

#[derive(Debug, Deserialize)]
struct RemoteDeltaManifest {
    schema: String,
    present: Vec<String>,
    unchanged: BTreeMap<String, String>,
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn validate_safe_rel_path(rel: &Path) -> Result<(), String> {
    if rel.as_os_str().is_empty() {
        return Err("Empty archive entry path".to_string());
    }
    for c in rel.components() {
        match c {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Unsafe archive entry path: {}", rel.display()));
            }
        }
    }
    Ok(())
}

struct ChannelWriter {
    tx: mpsc::SyncSender<Vec<u8>>,
    hasher: Option<Sha256>,
}

impl Write for ChannelWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(ref mut h) = self.hasher {
            h.update(buf);
        }
        self.tx
            .send(buf.to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "stream receiver closed"))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct ChannelReader {
    rx: mpsc::Receiver<Vec<u8>>,
    cur: Vec<u8>,
    pos: usize,
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.cur.len() {
            match self.rx.recv() {
                Ok(buf) => {
                    self.cur = buf;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = (self.cur.len() - self.pos).min(out.len());
        out[..n].copy_from_slice(&self.cur[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

struct HashingReader<R: Read> {
    inner: R,
    hasher: Sha256,
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadFilterMode {
    /// Filtered workspace upload: excludes VCS/env directories (`.git`, `__pycache__`,
    /// `.venv`, `node_modules`, `.colabglide`), Cargo/cache `target/` directories, and
    /// ColabGlide staging prefixes (`.tmp*`, `.staging*`).
    Workspace,
    /// Verbatim checkpoint restore: skips zero regular files or subdirectories so
    /// pull -> push preserves exact bijection with `CheckpointManifest.files`.
    Verbatim,
}

fn should_skip_workspace_entry(name: &str, cur: &Path, entry_path: &Path, is_dir: bool) -> bool {
    if name.starts_with(".tmp") || name.starts_with(".staging") {
        return true;
    }
    if !is_dir {
        return false;
    }
    if matches!(
        name,
        ".git" | "__pycache__" | ".venv" | "node_modules" | ".colabglide" | ".colab-relay"
    ) {
        return true;
    }
    if name == "target" {
        return cur.join("Cargo.toml").is_file() || entry_path.join("CACHEDIR.TAG").is_file();
    }
    false
}

fn append_dir_recursive<W: Write>(
    builder: &mut tar::Builder<W>,
    base: &Path,
    cur: &Path,
    filter: UploadFilterMode,
    count: &mut usize,
) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(cur)
        .map_err(|e| format!("read_dir {}: {e}", cur.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        let p = entry.path();
        let meta = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if filter == UploadFilterMode::Workspace
            && should_skip_workspace_entry(&name, cur, &p, meta.is_dir())
        {
            continue;
        }
        let rel = p.strip_prefix(base).map_err(|e| e.to_string())?;
        validate_safe_rel_path(rel)?;
        if meta.is_dir() {
            builder.append_dir(rel, &p).map_err(|e| e.to_string())?;
            append_dir_recursive(builder, base, &p, filter, count)?;
        } else if meta.is_file() {
            builder
                .append_path_with_name(&p, rel)
                .map_err(|e| e.to_string())?;
            *count += 1;
        }
    }
    Ok(())
}

/// Stream a local directory over `colab ssh -s <session> -- python3 /tmp/cg_agent.py push <remote_dst>`
/// with an atomic 76-byte SHA-256 commit trailer verified BEFORE remote extraction and a byte-activity
/// stall watchdog that terminates hung half-open SSH sockets cleanly.
pub fn push_dir_via_ssh(
    cli: &ColabCliConfig,
    session_name: &str,
    local_src: &Path,
    remote_dst: &str,
    filter: UploadFilterMode,
    cancel: &Arc<AtomicBool>,
    stall_timeout_secs: u64,
) -> Result<(String, usize), String> {
    if !local_src.is_dir() {
        return Err(format!(
            "Local upload directory not found: {}",
            local_src.display()
        ));
    }
    if remote_dst.trim().is_empty() || remote_dst.contains('\0') || remote_dst.contains('\n') {
        return Err("Invalid remote destination path".to_string());
    }

    let mut cmd = cli.base_command();
    // NEVER pass --proxy-mode: prevents implicit billable VM creation if session disappeared.
    cmd.args([
        "ssh",
        "-s",
        session_name,
        "--",
        "python3",
        "/tmp/cg_agent.py",
        "push",
        remote_dst,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning colab ssh push: {e}"))?;
    let child_pid = child.id();
    let origin = Instant::now();
    let last_activity_ms = Arc::new(AtomicU64::new(0));
    let mut watchdog = TransferStallWatchdog::spawn(
        child_pid,
        origin,
        Arc::clone(&last_activity_ms),
        stall_timeout_secs,
        Arc::clone(cancel),
    );
    let stdin_pipe = child.stdin.take().ok_or("Missing colab ssh stdin")?;
    let stdout_pipe = child.stdout.take().ok_or("Missing colab ssh stdout")?;
    let stderr_pipe = child.stderr.take().ok_or("Missing colab ssh stderr")?;

    let out_act = Arc::clone(&last_activity_ms);
    let t_out = thread::spawn(move || {
        let mut reader = ActivityReader {
            inner: stdout_pipe,
            origin,
            last_activity_ms: out_act,
        };
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    });
    let err_act = Arc::clone(&last_activity_ms);
    let t_err = thread::spawn(move || {
        let mut reader = ActivityReader {
            inner: stderr_pipe,
            origin,
            last_activity_ms: err_act,
        };
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    });

    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let pipe_closed = Arc::new(AtomicBool::new(false));
    let pipe_closed_prod = Arc::clone(&pipe_closed);
    let src_owned = local_src.to_path_buf();

    let producer = thread::spawn(move || -> Result<(String, usize), String> {
        let cw = ChannelWriter {
            tx: tx.clone(),
            hasher: Some(Sha256::new()),
        };
        let mut gz = GzEncoder::new(cw, Compression::fast());
        let mut count = 0usize;
        {
            let mut tb = tar::Builder::new(&mut gz);
            tb.follow_symlinks(false);
            if let Err(e) =
                append_dir_recursive(&mut tb, &src_owned, &src_owned, filter, &mut count)
            {
                if e.contains("stream receiver closed") {
                    pipe_closed_prod.store(true, Ordering::Release);
                }
                return Err(e);
            }
            if let Err(e) = tb.finish() {
                if e.kind() == io::ErrorKind::BrokenPipe {
                    pipe_closed_prod.store(true, Ordering::Release);
                }
                return Err(e.to_string());
            }
        }
        let cw = match gz.finish() {
            Ok(cw) => cw,
            Err(e) => {
                if e.kind() == io::ErrorKind::BrokenPipe {
                    pipe_closed_prod.store(true, Ordering::Release);
                }
                return Err(e.to_string());
            }
        };
        let sha = hex_encode(&cw.hasher.unwrap().finalize());
        let trailer = format!("\nCG_SHA256={sha}\n");
        debug_assert_eq!(trailer.len(), 76);
        if tx.send(trailer.into_bytes()).is_err() {
            pipe_closed_prod.store(true, Ordering::Release);
            return Err("Upload stream closed before SHA-256 commit trailer".to_string());
        }
        Ok((sha, count))
    });

    let mut reader = ChannelReader {
        rx,
        cur: Vec::new(),
        pos: 0,
    };
    let mut act_stdin = ActivityWriter {
        inner: stdin_pipe,
        origin,
        last_activity_ms: Arc::clone(&last_activity_ms),
    };
    let copy_res = io::copy(&mut reader, &mut act_stdin);
    let flush_res = act_stdin.flush();
    // Drop both stdin_pipe and reader (owning `rx`) BEFORE waiting/joining producer so a broken
    // stdin pipe can never deadlock `producer` blocked on the bounded sync_channel.
    drop(act_stdin);
    drop(reader);

    let prod_res = producer
        .join()
        .map_err(|_| "tar upload producer panicked".to_string())?;
    // Wait for remote stdout EOF (unpack complete or killed by watchdog) BEFORE stopping watchdog
    // and BEFORE calling child.wait(), eliminating any PID-reuse kill race.
    let out_bytes = t_out.join().unwrap_or_default();
    watchdog.stop();
    let stalled = watchdog.stalled.load(Ordering::Acquire);
    let cancelled = watchdog.cancelled.load(Ordering::Acquire);
    if stalled || cancelled {
        kill_child_tree(&mut child);
        drop(t_err);
        if cancelled {
            return Err("Upload cancelled by user".to_string());
        }
        return Err(format!(
            "Upload stalled with zero byte progress for {stall_timeout_secs}s (terminated SSH transfer)"
        ));
    }
    let status = child
        .wait()
        .map_err(|e| format!("colab ssh push wait failed: {e}"))?;
    let err_bytes = t_err.join().unwrap_or_default();

    let code = status.code().unwrap_or(-1);
    if !pipe_closed.load(Ordering::Acquire) {
        if let Err(prod_err) = &prod_res {
            return Err(format!("Local upload packaging failed: {prod_err}"));
        }
    }
    if code != 0 {
        return Err(format!(
            "Remote push failed (exit {code}): {}",
            String::from_utf8_lossy(&err_bytes).trim()
        ));
    }
    copy_res.map_err(|e| format!("Upload stream write failed: {e}"))?;
    flush_res.map_err(|e| format!("Upload stream flush failed: {e}"))?;
    if pipe_closed.load(Ordering::Acquire) {
        return Err("Upload stream closed prematurely".to_string());
    }
    let (local_sha, count) = prod_res?;
    let remote_sha = String::from_utf8_lossy(&out_bytes)
        .lines()
        .find_map(|l| l.trim().strip_prefix("CG_PUSH_SHA256="))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if remote_sha != local_sha {
        return Err(format!(
            "Push SHA-256 mismatch: local={local_sha}, remote={remote_sha}"
        ));
    }
    Ok((local_sha, count))
}

fn unpack_verified_tar_gz_internal<R: Read>(
    reader: R,
    dst_dir: &Path,
    allow_delta_manifest: bool,
) -> Result<
    (
        String,
        Vec<CheckpointFileEntry>,
        Option<RemoteDeltaManifest>,
    ),
    String,
> {
    fs::create_dir_all(dst_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", dst_dir.display()))?;
    let hr = HashingReader {
        inner: reader,
        hasher: Sha256::new(),
    };
    let gz = GzDecoder::new(hr);
    let mut archive = tar::Archive::new(gz);
    archive.set_preserve_permissions(false);
    archive.set_unpack_xattrs(false);

    let mut files = Vec::new();
    let mut delta_manifest: Option<RemoteDeltaManifest> = None;
    for entry_res in archive.entries().map_err(|e| e.to_string())? {
        let mut entry = entry_res.map_err(|e| e.to_string())?;
        let et = entry.header().entry_type();
        if matches!(et, tar::EntryType::XGlobalHeader | tar::EntryType::XHeader) {
            continue;
        }
        if !et.is_file() && !et.is_dir() {
            return Err(format!("Refusing non-regular archive entry: {et:?}"));
        }
        let rel = entry.path().map_err(|e| e.to_string())?.into_owned();
        validate_safe_rel_path(&rel)?;
        let rel_norm = rel.to_string_lossy().replace('\\', "/");
        if allow_delta_manifest && et.is_file() && rel_norm == DELTA_MANIFEST_ENTRY {
            let mut raw = Vec::new();
            entry
                .read_to_end(&mut raw)
                .map_err(|e| format!("Failed reading delta manifest entry: {e}"))?;
            let parsed: RemoteDeltaManifest = serde_json::from_slice(&raw)
                .map_err(|e| format!("Malformed remote delta manifest: {e}"))?;
            if parsed.schema != "colabglide.delta.v1" {
                return Err(format!(
                    "Unsupported remote delta manifest schema '{}'",
                    parsed.schema
                ));
            }
            delta_manifest = Some(parsed);
            continue;
        }
        let out_p = dst_dir.join(&rel);
        if et.is_dir() {
            fs::create_dir_all(&out_p).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_p.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out_f = fs::File::create(&out_p).map_err(|e| e.to_string())?;
            let mut fh = Sha256::new();
            let mut buf = [0u8; 65536];
            let mut total = 0u64;
            loop {
                let n = entry.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                out_f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                fh.update(&buf[..n]);
                total += n as u64;
            }
            out_f.sync_all().map_err(|e| e.to_string())?;
            files.push(CheckpointFileEntry {
                rel_path: rel_norm,
                bytes: total,
                sha256: hex_encode(&fh.finalize()),
            });
        }
    }
    let mut gz = archive.into_inner();
    io::copy(&mut gz, &mut io::sink())
        .map_err(|e| format!("Corrupt or truncated gzip stream: {e}"))?;
    let hr = gz.into_inner();
    let archive_sha = hex_encode(&hr.hasher.finalize());
    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok((archive_sha, files, delta_manifest))
}

#[cfg(test)]
fn unpack_verified_tar_gz<R: Read>(
    reader: R,
    dst_dir: &Path,
) -> Result<(String, Vec<CheckpointFileEntry>), String> {
    let (sha, files, _) = unpack_verified_tar_gz_internal(reader, dst_dir, false)?;
    Ok((sha, files))
}

fn materialize_delta_snapshot(
    staging_dir: &Path,
    downloaded_files: Vec<CheckpointFileEntry>,
    delta: RemoteDeltaManifest,
    base: &IncrementalBase<'_>,
) -> Result<(Vec<CheckpointFileEntry>, usize, usize), String> {
    let base_map: BTreeMap<&str, &CheckpointFileEntry> = base
        .manifest
        .files
        .iter()
        .map(|f| (f.rel_path.as_str(), f))
        .collect();
    let downloaded_count = downloaded_files.len();
    let mut merged: BTreeMap<String, CheckpointFileEntry> = BTreeMap::new();
    for f in downloaded_files {
        let rel = f.rel_path.clone();
        if merged.insert(rel.clone(), f).is_some() {
            return Err(format!(
                "Malformed checkpoint archive: duplicate transmitted entry '{rel}'"
            ));
        }
    }

    let mut reused_count = 0usize;
    for (rel, expected_sha) in &delta.unchanged {
        validate_safe_rel_path(Path::new(rel))?;
        if merged.contains_key(rel) {
            return Err(format!(
                "Malformed delta manifest: '{rel}' was both transmitted in tar stream and listed as unchanged"
            ));
        }
        let base_entry = base_map.get(rel.as_str()).ok_or_else(|| {
            format!("Delta manifest referenced '{rel}' not present in prior committed manifest")
        })?;
        if base_entry.sha256 != *expected_sha {
            return Err(format!(
                "Delta SHA-256 mismatch for unchanged file '{rel}': base={} remote={expected_sha}",
                base_entry.sha256
            ));
        }
        let src = base.snapshot_dir.join(rel);
        if !src.is_file() {
            return Err(format!(
                "Prior snapshot file missing for hardlink reuse: {}",
                src.display()
            ));
        }
        let dst = staging_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst).map_err(|e| {
                format!(
                    "Failed reusing prior snapshot file {} -> {}: {e}",
                    src.display(),
                    dst.display()
                )
            })?;
        }
        merged.insert(
            rel.clone(),
            CheckpointFileEntry {
                rel_path: rel.clone(),
                bytes: base_entry.bytes,
                sha256: base_entry.sha256.clone(),
            },
        );
        reused_count += 1;
    }

    let expected_present: BTreeSet<String> = delta.present.into_iter().collect();
    let actual_present: BTreeSet<String> = merged.keys().cloned().collect();
    if expected_present != actual_present {
        return Err(format!(
            "Incremental snapshot conservation mismatch: remote reported {} files, materialized {} files",
            expected_present.len(),
            actual_present.len()
        ));
    }

    let files: Vec<CheckpointFileEntry> = merged.into_values().collect();
    Ok((files, downloaded_count, reused_count))
}

/// Stream finalized checkpoint files from Colab VM straight to a local staging directory via `colab ssh`.
/// When `base` is provided, negotiates a content-addressed delta pull (`--delta`) and hardlinks
/// unchanged verified files locally to avoid re-downloading multi-GB weights.
pub fn pull_dir_via_ssh(
    cli: &ColabCliConfig,
    session_name: &str,
    remote_src: &str,
    local_staging_dir: &Path,
    base: Option<&IncrementalBase<'_>>,
    cancel: &Arc<AtomicBool>,
    stall_timeout_secs: u64,
) -> Result<PullOutcome, String> {
    if remote_src.trim().is_empty() || remote_src.contains('\0') || remote_src.contains('\n') {
        return Err("Invalid remote checkpoint path".to_string());
    }
    let use_delta = base.is_some();
    let mut cmd = cli.base_command();
    let mut args = vec![
        "ssh",
        "-s",
        session_name,
        "--",
        "python3",
        "/tmp/cg_agent.py",
        "pull",
        remote_src,
    ];
    if use_delta {
        args.push("--delta");
    }
    cmd.args(&args)
        .stdin(if use_delta {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning colab ssh pull: {e}"))?;
    let child_pid = child.id();
    let origin = Instant::now();
    let last_activity_ms = Arc::new(AtomicU64::new(0));
    let mut watchdog = TransferStallWatchdog::spawn(
        child_pid,
        origin,
        Arc::clone(&last_activity_ms),
        stall_timeout_secs,
        Arc::clone(cancel),
    );
    let stdin_writer = if let Some(b) = base {
        let mut stdin_pipe = child.stdin.take().ok_or("Missing colab ssh pull stdin")?;
        let known: BTreeMap<String, String> = b
            .manifest
            .files
            .iter()
            .map(|f| (f.rel_path.clone(), f.sha256.clone()))
            .collect();
        let payload = serde_json::json!({ "known": known }).to_string();
        Some(thread::spawn(move || {
            let _ = stdin_pipe.write_all(payload.as_bytes());
            let _ = stdin_pipe.flush();
            drop(stdin_pipe);
        }))
    } else {
        None
    };

    let stdout_pipe = child.stdout.take().ok_or("Missing colab ssh stdout")?;
    let stderr_pipe = child.stderr.take().ok_or("Missing colab ssh stderr")?;

    let err_act = Arc::clone(&last_activity_ms);
    let t_err = thread::spawn(move || {
        let mut reader = ActivityReader {
            inner: stderr_pipe,
            origin,
            last_activity_ms: err_act,
        };
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    });

    let mut act_stdout = ActivityReader {
        inner: stdout_pipe,
        origin,
        last_activity_ms: Arc::clone(&last_activity_ms),
    };
    let unpack_res = unpack_verified_tar_gz_internal(&mut act_stdout, local_staging_dir, use_delta);
    // Drop stdout_pipe BEFORE waiting so a failed/early-aborted unpack can never deadlock
    // a remote `colab ssh` child blocked on a full stdout pipe buffer.
    drop(act_stdout);
    watchdog.stop();
    let stalled = watchdog.stalled.load(Ordering::Acquire);
    let cancelled = watchdog.cancelled.load(Ordering::Acquire);
    if unpack_res.is_err() || stalled || cancelled {
        kill_child_tree(&mut child);
        drop(t_err);
        if let Some(tw) = stdin_writer {
            let _ = tw.join();
        }
        if cancelled {
            return Err("Checkpoint pull cancelled by user".to_string());
        }
        if stalled {
            return Err(format!(
                "Checkpoint pull stalled with zero byte progress for {stall_timeout_secs}s (terminated SSH transfer)"
            ));
        }
        return Err(unpack_res.unwrap_err());
    }
    let status = child
        .wait()
        .map_err(|e| format!("colab ssh pull wait failed: {e}"))?;
    if let Some(tw) = stdin_writer {
        let _ = tw.join();
    }
    let err_bytes = t_err.join().unwrap_or_default();
    let code = status.code().unwrap_or(-1);
    let (archive_sha256, downloaded_files, delta_manifest) = unpack_res?;
    if code != 0 {
        return Err(format!(
            "Remote pull failed (exit {code}): {}",
            String::from_utf8_lossy(&err_bytes).trim()
        ));
    }

    if let Some(b) = base {
        let delta = delta_manifest.ok_or_else(|| {
            "Remote delta pull did not emit .colabglide_delta_manifest.json".to_string()
        })?;
        let (files, downloaded_count, reused_count) =
            materialize_delta_snapshot(local_staging_dir, downloaded_files, delta, b)?;
        Ok(PullOutcome {
            archive_sha256,
            files,
            downloaded_count,
            reused_count,
        })
    } else {
        let downloaded_count = downloaded_files.len();
        Ok(PullOutcome {
            archive_sha256,
            files: downloaded_files,
            downloaded_count,
            reused_count: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_path_traversal_entries() {
        assert!(validate_safe_rel_path(Path::new("../escape.bin")).is_err());
        assert!(validate_safe_rel_path(Path::new("/etc/passwd")).is_err());
        assert!(validate_safe_rel_path(Path::new("step_100/model.pt")).is_ok());
    }

    #[test]
    fn tar_gz_roundtrip_computes_file_sha256() {
        let data = b"weights-v1-exact-bytes";
        let mut raw_tgz = Vec::new();
        {
            let gz = GzEncoder::new(&mut raw_tgz, Compression::fast());
            let mut tb = tar::Builder::new(gz);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(data.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tb.append_data(&mut hdr, "ckpt/model.bin", &data[..])
                .unwrap();
            tb.into_inner().unwrap().finish().unwrap();
        }
        let dst = tempfile::tempdir().unwrap();
        let (archive_sha, files) = unpack_verified_tar_gz(&raw_tgz[..], dst.path()).unwrap();
        assert_eq!(archive_sha, hex_encode(&Sha256::digest(&raw_tgz)));
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].rel_path, "ckpt/model.bin");
        assert_eq!(files[0].bytes, data.len() as u64);
        assert_eq!(files[0].sha256, hex_encode(&Sha256::digest(data)));
        assert_eq!(
            fs::read(dst.path().join("ckpt/model.bin")).unwrap(),
            b"weights-v1-exact-bytes"
        );
    }

    #[test]
    fn verbatim_preserves_all_entries_while_workspace_scopes_target_and_vcs() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path();

        // ML checkpoint / data structures using "target" (must NEVER be dropped in Verbatim,
        // nor dropped in Workspace unless target/ is an actual Cargo/cache build directory).
        fs::create_dir_all(base.join("models/target")).unwrap();
        fs::write(base.join("models/target/encoder.pt"), b"dino-target").unwrap();
        fs::write(base.join("target"), b"regular-file-named-target").unwrap();
        fs::create_dir_all(base.join("rust_pkg/target")).unwrap();
        fs::write(base.join("rust_pkg/Cargo.toml"), b"[package]\nname=\"x\"\n").unwrap();
        fs::write(base.join("rust_pkg/target/build.o"), b"obj").unwrap();
        fs::create_dir_all(base.join(".git")).unwrap();
        fs::write(base.join(".git/HEAD"), b"ref").unwrap();
        fs::write(base.join(".tmp_partial"), b"tmp").unwrap();

        // Verbatim mode: 100% of regular files conserved (6 files).
        let mut raw_verbatim = Vec::new();
        let mut v_count = 0usize;
        {
            let gz = GzEncoder::new(&mut raw_verbatim, Compression::fast());
            let mut tb = tar::Builder::new(gz);
            append_dir_recursive(
                &mut tb,
                base,
                base,
                UploadFilterMode::Verbatim,
                &mut v_count,
            )
            .unwrap();
            tb.into_inner().unwrap().finish().unwrap();
        }
        let dst_v = tempfile::tempdir().unwrap();
        let (_, v_files) = unpack_verified_tar_gz(&raw_verbatim[..], dst_v.path()).unwrap();
        assert_eq!(v_count, 6);
        assert_eq!(v_files.len(), 6);
        assert!(v_files
            .iter()
            .any(|f| f.rel_path == "models/target/encoder.pt"));
        assert!(v_files.iter().any(|f| f.rel_path == "target"));
        assert!(v_files.iter().any(|f| f.rel_path == ".tmp_partial"));

        // Workspace mode: skips .git/, .tmp_partial, and Cargo rust_pkg/target/,
        // while keeping models/target/encoder.pt, regular file "target", and rust_pkg/Cargo.toml.
        let mut raw_ws = Vec::new();
        let mut ws_count = 0usize;
        {
            let gz = GzEncoder::new(&mut raw_ws, Compression::fast());
            let mut tb = tar::Builder::new(gz);
            append_dir_recursive(
                &mut tb,
                base,
                base,
                UploadFilterMode::Workspace,
                &mut ws_count,
            )
            .unwrap();
            tb.into_inner().unwrap().finish().unwrap();
        }
        let dst_ws = tempfile::tempdir().unwrap();
        let (_, ws_files) = unpack_verified_tar_gz(&raw_ws[..], dst_ws.path()).unwrap();
        let ws_paths: Vec<&str> = ws_files.iter().map(|f| f.rel_path.as_str()).collect();
        assert_eq!(ws_count, 3);
        assert_eq!(
            ws_paths,
            vec!["models/target/encoder.pt", "rust_pkg/Cargo.toml", "target"]
        );
    }

    #[test]
    fn incremental_delta_materializes_hardlinks_and_detects_missing_base() {
        let workspace = tempfile::tempdir().unwrap();
        let prev_dir = workspace.path().join("prev");
        let stage_dir = workspace.path().join("stage");
        fs::create_dir_all(prev_dir.join("shards")).unwrap();
        fs::create_dir_all(&stage_dir).unwrap();
        let big_bytes = b"multi-gb-unchanged-weight-shard";
        let big_sha = hex_encode(&Sha256::digest(big_bytes));
        fs::write(prev_dir.join("shards/model.bin"), big_bytes).unwrap();

        let prev_manifest = CheckpointManifest {
            schema: "colabglide.ckpt_manifest.v1".to_string(),
            job_id: "j1".to_string(),
            epoch: 1,
            seq: 1,
            snapshot_rel_dir: "epoch_0001_seq_0001".to_string(),
            archive_sha256: "0".repeat(64),
            files: vec![CheckpointFileEntry {
                rel_path: "shards/model.bin".to_string(),
                bytes: big_bytes.len() as u64,
                sha256: big_sha.clone(),
            }],
            committed_at: 100,
        };
        let base = IncrementalBase {
            manifest: &prev_manifest,
            snapshot_dir: prev_dir.as_path(),
        };

        // Stream contains ONLY the changed step.json + delta manifest referencing unchanged shards/model.bin.
        let step_bytes = b"{\"step\":200}";
        let delta_json = serde_json::json!({
            "schema": "colabglide.delta.v1",
            "present": ["shards/model.bin", "step.json"],
            "unchanged": { "shards/model.bin": big_sha },
        })
        .to_string();
        let mut raw_tgz = Vec::new();
        {
            let gz = GzEncoder::new(&mut raw_tgz, Compression::fast());
            let mut tb = tar::Builder::new(gz);
            for (name, data) in [
                ("step.json", step_bytes.as_slice()),
                (DELTA_MANIFEST_ENTRY, delta_json.as_bytes()),
            ] {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(data.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                tb.append_data(&mut hdr, name, data).unwrap();
            }
            tb.into_inner().unwrap().finish().unwrap();
        }
        let (_, downloaded, delta_opt) =
            unpack_verified_tar_gz_internal(&raw_tgz[..], &stage_dir, true).unwrap();
        assert_eq!(downloaded.len(), 1);
        assert!(!stage_dir.join(DELTA_MANIFEST_ENTRY).exists());
        let (merged, dl_n, reuse_n) =
            materialize_delta_snapshot(&stage_dir, downloaded, delta_opt.unwrap(), &base).unwrap();
        assert_eq!(dl_n, 1);
        assert_eq!(reuse_n, 1);
        assert_eq!(merged.len(), 2);
        assert_eq!(
            fs::read(stage_dir.join("shards/model.bin")).unwrap(),
            big_bytes
        );
        assert_eq!(fs::read(stage_dir.join("step.json")).unwrap(), step_bytes);

        // Verify true same-volume hardlink inode sharing (distinct from fs::copy fallback) via in-place write.
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .open(stage_dir.join("shards/model.bin"))
                .unwrap();
            f.write_all(b"X").unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(
            fs::read(prev_dir.join("shards/model.bin")).unwrap()[0],
            b'X'
        );
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .open(stage_dir.join("shards/model.bin"))
                .unwrap();
            f.write_all(big_bytes).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(
            fs::read(prev_dir.join("shards/model.bin")).unwrap(),
            big_bytes
        );

        // Tampered base SHA must fail closed.
        let bad_delta = RemoteDeltaManifest {
            schema: "colabglide.delta.v1".to_string(),
            present: vec!["shards/model.bin".to_string()],
            unchanged: BTreeMap::from([("shards/model.bin".to_string(), "f".repeat(64))]),
        };
        let bad_stage = workspace.path().join("bad_stage");
        fs::create_dir_all(&bad_stage).unwrap();
        assert!(materialize_delta_snapshot(&bad_stage, vec![], bad_delta, &base).is_err());

        // Overlapping entry present in both downloaded tar stream and delta.unchanged must fail closed.
        let overlap_stage = workspace.path().join("overlap_stage");
        fs::create_dir_all(overlap_stage.join("shards")).unwrap();
        fs::write(overlap_stage.join("shards/model.bin"), b"newer-bytes").unwrap();
        let overlap_downloaded = vec![CheckpointFileEntry {
            rel_path: "shards/model.bin".to_string(),
            bytes: 11,
            sha256: hex_encode(&Sha256::digest(b"newer-bytes")),
        }];
        let overlap_delta = RemoteDeltaManifest {
            schema: "colabglide.delta.v1".to_string(),
            present: vec!["shards/model.bin".to_string()],
            unchanged: BTreeMap::from([("shards/model.bin".to_string(), big_sha.clone())]),
        };
        assert!(materialize_delta_snapshot(
            &overlap_stage,
            overlap_downloaded,
            overlap_delta,
            &base
        )
        .is_err());

        // Missing base_map entry (delta.unchanged references path absent from prev_manifest.files) must fail closed.
        let absent_stage = workspace.path().join("absent_stage");
        fs::create_dir_all(&absent_stage).unwrap();
        let absent_manifest_delta = RemoteDeltaManifest {
            schema: "colabglide.delta.v1".to_string(),
            present: vec!["shards/unknown.bin".to_string()],
            unchanged: BTreeMap::from([("shards/unknown.bin".to_string(), big_sha.clone())]),
        };
        assert!(
            materialize_delta_snapshot(&absent_stage, vec![], absent_manifest_delta, &base)
                .is_err()
        );

        // Missing backing file on disk inside base.snapshot_dir must fail closed even when manifest SHA matches.
        fs::remove_file(prev_dir.join("shards/model.bin")).unwrap();
        let missing_disk_stage = workspace.path().join("missing_disk_stage");
        fs::create_dir_all(&missing_disk_stage).unwrap();
        let missing_disk_delta = RemoteDeltaManifest {
            schema: "colabglide.delta.v1".to_string(),
            present: vec!["shards/model.bin".to_string()],
            unchanged: BTreeMap::from([("shards/model.bin".to_string(), big_sha)]),
        };
        assert!(
            materialize_delta_snapshot(&missing_disk_stage, vec![], missing_disk_delta, &base)
                .is_err()
        );
    }
}
