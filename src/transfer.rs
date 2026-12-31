use crate::cli_client::ColabCliConfig;
use crate::state::CheckpointFileEntry;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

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
        ".git" | "__pycache__" | ".venv" | "node_modules" | ".colabglide"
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
/// with an atomic 76-byte SHA-256 commit trailer verified BEFORE remote extraction.
pub fn push_dir_via_ssh(
    cli: &ColabCliConfig,
    session_name: &str,
    local_src: &Path,
    remote_dst: &str,
    filter: UploadFilterMode,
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
    let mut stdin_pipe = child.stdin.take().ok_or("Missing colab ssh stdin")?;
    let mut stdout_pipe = child.stdout.take().ok_or("Missing colab ssh stdout")?;
    let mut stderr_pipe = child.stderr.take().ok_or("Missing colab ssh stderr")?;

    let t_out = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let t_err = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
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
        let cw = gz.finish().map_err(|e| e.to_string())?;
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
    let copy_res = io::copy(&mut reader, &mut stdin_pipe);
    let flush_res = stdin_pipe.flush();
    // Drop both stdin_pipe and reader (owning `rx`) BEFORE waiting/joining producer so a broken
    // stdin pipe can never deadlock `producer` blocked on the bounded sync_channel.
    drop(stdin_pipe);
    drop(reader);

    let status = child
        .wait()
        .map_err(|e| format!("colab ssh push wait failed: {e}"))?;
    let out_bytes = t_out.join().unwrap_or_default();
    let err_bytes = t_err.join().unwrap_or_default();
    let prod_res = producer
        .join()
        .map_err(|_| "tar upload producer panicked".to_string())?;

    let code = status.code().unwrap_or(-1);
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

pub fn unpack_verified_tar_gz<R: Read>(
    reader: R,
    dst_dir: &Path,
) -> Result<(String, Vec<CheckpointFileEntry>), String> {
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
                rel_path: rel.to_string_lossy().replace('\\', "/"),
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
    Ok((archive_sha, files))
}

/// Stream finalized checkpoint files from Colab VM straight to a local staging directory via `colab ssh`.
pub fn pull_dir_via_ssh(
    cli: &ColabCliConfig,
    session_name: &str,
    remote_src: &str,
    local_staging_dir: &Path,
) -> Result<(String, Vec<CheckpointFileEntry>), String> {
    if remote_src.trim().is_empty() || remote_src.contains('\0') || remote_src.contains('\n') {
        return Err("Invalid remote checkpoint path".to_string());
    }
    let mut cmd = cli.base_command();
    cmd.args([
        "ssh",
        "-s",
        session_name,
        "--",
        "python3",
        "/tmp/cg_agent.py",
        "pull",
        remote_src,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed spawning colab ssh pull: {e}"))?;
    let mut stdout_pipe = child.stdout.take().ok_or("Missing colab ssh stdout")?;
    let mut stderr_pipe = child.stderr.take().ok_or("Missing colab ssh stderr")?;

    let t_err = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let unpack_res = unpack_verified_tar_gz(&mut stdout_pipe, local_staging_dir);
    // Drop stdout_pipe BEFORE waiting so a failed/early-aborted unpack can never deadlock
    // a remote `colab ssh` child blocked on a full stdout pipe buffer.
    drop(stdout_pipe);
    if unpack_res.is_err() {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|e| format!("colab ssh pull wait failed: {e}"))?;
    let err_bytes = t_err.join().unwrap_or_default();
    let code = status.code().unwrap_or(-1);
    let unpacked = unpack_res?;
    if code != 0 {
        return Err(format!(
            "Remote pull failed (exit {code}): {}",
            String::from_utf8_lossy(&err_bytes).trim()
        ));
    }
    Ok(unpacked)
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
}
