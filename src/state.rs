use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn short_sha256(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Windows-safe atomic file writer (`NamedTempFile` + `sync_all` + bounded persist retry).
pub fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| format!("Failed creating dir {}: {e}", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| format!("Failed creating temp file in {}: {e}", parent.display()))?;
    tmp.write_all(bytes)
        .map_err(|e| format!("Failed writing temp file for {}: {e}", target.display()))?;
    tmp.as_file()
        .sync_all()
        .map_err(|e| format!("Failed fsyncing temp file for {}: {e}", target.display()))?;

    let mut pending = tmp;
    for attempt in 0..5u64 {
        match pending.persist(target) {
            Ok(_) => return Ok(()),
            Err(pe) => {
                if attempt == 4 {
                    return Err(format!(
                        "Failed persisting {}: {}",
                        target.display(),
                        pe.error
                    ));
                }
                pending = pe.file;
                thread::sleep(Duration::from_millis(25 * (attempt + 1)));
            }
        }
    }
    Ok(())
}

/// Shared per-user lock directory so two concurrent jobs targeting the same Colab account
/// always contend on the exact same OS kernel lock file.
pub fn shared_account_lock_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".colabglide").join("locks"))
        .unwrap_or_else(|| std::env::temp_dir().join("colabglide-locks"))
}

/// OS kernel file lock preventing concurrent relays from racing on the same Colab account.
pub struct AccountLockGuard {
    _file: File,
}

impl AccountLockGuard {
    pub fn acquire(lock_dir: &Path, account_key: &str) -> Result<Self, String> {
        fs::create_dir_all(lock_dir)
            .map_err(|e| format!("Failed creating lock dir {}: {e}", lock_dir.display()))?;
        let lock_path = lock_dir.join(format!("account_{}.lock", short_sha256(account_key)));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("Failed opening account lock {}: {e}", lock_path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(format!(
                "Another colabglide relay is already active for this Colab account (lock: {}).",
                lock_path.display()
            )),
            Err(TryLockError::Error(e)) => {
                Err(format!("OS error locking {}: {e}", lock_path.display()))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RelayPhase {
    Idle,
    Provisioning,
    Active,
    Draining,
    Releasing,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayLedger {
    pub schema: String,
    pub job_id: String,
    pub phase: RelayPhase,
    pub epoch: u64,
    pub generation: u64,
    pub session_name: Option<String>,
    pub active_endpoint: Option<String>,
    pub gpu_spec: Option<String>,
    pub updated_at: u64,
}

impl RelayLedger {
    pub fn new(job_id: &str) -> Self {
        Self {
            schema: "colabglide.relay_state.v1".to_string(),
            job_id: job_id.to_string(),
            phase: RelayPhase::Idle,
            epoch: 0,
            generation: 0,
            session_name: None,
            active_endpoint: None,
            gpu_spec: None,
            updated_at: now_unix_secs(),
        }
    }

    pub fn load(path: &Path) -> Result<Option<Self>, String> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading ledger {}: {e}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("Malformed ledger {}: {e}", path.display()))?;
        Ok(Some(parsed))
    }

    pub fn save(&mut self, path: &Path) -> Result<(), String> {
        self.updated_at = now_unix_secs();
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("Failed serializing ledger: {e}"))?;
        atomic_write_bytes(path, &body)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointFileEntry {
    pub rel_path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointManifest {
    pub schema: String,
    pub job_id: String,
    pub epoch: u64,
    pub seq: u64,
    pub snapshot_rel_dir: String,
    pub archive_sha256: String,
    pub files: Vec<CheckpointFileEntry>,
    pub committed_at: u64,
}

impl CheckpointManifest {
    pub fn load(path: &Path) -> Result<Option<Self>, String> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading manifest {}: {e}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("Malformed manifest {}: {e}", path.display()))?;
        Ok(Some(parsed))
    }

    /// Monotonic fencing rule: stale zombie VMs from an older epoch can never overwrite newer progress.
    pub fn can_supersede(existing: Option<&Self>, new_epoch: u64, new_seq: u64) -> bool {
        match existing {
            None => true,
            Some(prev) => new_epoch > prev.epoch || (new_epoch == prev.epoch && new_seq > prev.seq),
        }
    }

    pub fn commit(&self, manifest_path: &Path) -> Result<(), String> {
        let existing = Self::load(manifest_path)?;
        if !Self::can_supersede(existing.as_ref(), self.epoch, self.seq) {
            return Err(format!(
                "Stale checkpoint rejected by monotonic fence: candidate (epoch={}, seq={}) <= published (epoch={}, seq={})",
                self.epoch,
                self.seq,
                existing.as_ref().map(|m| m.epoch).unwrap_or(0),
                existing.as_ref().map(|m| m.seq).unwrap_or(0),
            ));
        }
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("Failed serializing manifest: {e}"))?;
        atomic_write_bytes(manifest_path, &body)
    }
}

fn parse_snapshot_order(name: &str) -> Option<(u64, u64)> {
    let rest = name.strip_prefix("epoch_")?;
    let (ep_s, seq_s) = rest.split_once("_seq_")?;
    Some((ep_s.parse::<u64>().ok()?, seq_s.parse::<u64>().ok()?))
}

/// Remove old snapshot directories beyond the newest `keep_k`, sorted numerically by `(epoch, seq)`
/// and never deleting `active_rel_dir`.
pub fn prune_old_snapshots(
    snapshots_root: &Path,
    keep_k: usize,
    active_rel_dir: &str,
) -> Result<usize, String> {
    if keep_k == 0 || !snapshots_root.is_dir() {
        return Ok(0);
    }
    let mut dirs: Vec<((u64, u64), String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(snapshots_root)
        .map_err(|e| format!("read_dir {}: {e}", snapshots_root.display()))?
    {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.is_dir() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(key) = parse_snapshot_order(&name) {
                dirs.push((key, name, p));
            }
        }
    }
    dirs.sort_by_key(|(key, _, _)| *key);
    let mut removed = 0usize;
    while dirs.len() > keep_k {
        let (_, name, path) = dirs.remove(0);
        if name == active_rel_dir {
            continue;
        }
        if fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

/// Closed-form lease TTL bounding worst-case wasted Compute Units if host loses power/Wi-Fi,
/// clamped to `[max(120, ceil(3 * max(poll_s, 5))), 1800]` seconds (or `max(fallback, min_ttl)`
/// when `rate_cu_per_hr` or `max_waste_cu` is not strictly positive and finite).
pub fn compute_lease_ttl_secs(
    max_waste_cu: f64,
    rate_cu_per_hr: f64,
    poll_secs: f64,
    fallback_ttl_secs: u64,
) -> u64 {
    let poll = if poll_secs.is_finite() {
        poll_secs.max(5.0)
    } else {
        5.0
    };
    let min_ttl = ((3.0 * poll).ceil() as u64).max(120);
    if !rate_cu_per_hr.is_finite()
        || rate_cu_per_hr <= 0.0
        || !max_waste_cu.is_finite()
        || max_waste_cu <= 0.0
    {
        return fallback_ttl_secs.max(min_ttl);
    }
    let raw = (3600.0 * max_waste_cu / rate_cu_per_hr) - poll;
    let clamped = raw.clamp(min_ttl as f64, 1800.0);
    clamped.round() as u64
}

/// Compute graceful drain deadline in seconds from generation start, accounting for both
/// wall-clock lifetime budget (`max_hours`) and remaining CU balance above `cu_floor`
/// whenever both `balance_cu` and a strictly positive finite `rate_cu_per_hr > 0.0` are known.
pub fn compute_drain_budget_secs(
    max_hours: f64,
    balance_cu: Option<f64>,
    cu_floor: f64,
    rate_cu_per_hr: Option<f64>,
    safety_margin_secs: u64,
) -> u64 {
    let time_budget = (max_hours.max(0.005) * 3600.0).round() as u64;
    let cu_budget = match (balance_cu, rate_cu_per_hr) {
        (Some(bal), Some(rate)) if bal.is_finite() && rate.is_finite() && rate > 0.0 => {
            let usable = (bal - cu_floor).max(0.0);
            let secs = (usable / rate) * 3600.0;
            if secs.is_finite() && secs < u64::MAX as f64 {
                secs.floor() as u64
            } else {
                u64::MAX
            }
        }
        _ => u64::MAX,
    };
    let hard = time_budget.min(cu_budget);
    // Keep short E2E tests functional while protecting multi-hour runs with full safety margin.
    let eff_margin = safety_margin_secs.min(hard / 4);
    hard.saturating_sub(eff_margin).max(15)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_fence_rejects_stale_epochs_and_seqs() {
        let m1 = CheckpointManifest {
            schema: "colabglide.ckpt_manifest.v1".to_string(),
            job_id: "j1".to_string(),
            epoch: 2,
            seq: 5,
            snapshot_rel_dir: "epoch_0002_seq_0005".to_string(),
            archive_sha256: "a".repeat(64),
            files: vec![],
            committed_at: 100,
        };
        assert!(!CheckpointManifest::can_supersede(Some(&m1), 1, 999));
        assert!(!CheckpointManifest::can_supersede(Some(&m1), 2, 5));
        assert!(CheckpointManifest::can_supersede(Some(&m1), 2, 6));
        assert!(CheckpointManifest::can_supersede(Some(&m1), 3, 1));
    }

    #[test]
    fn lease_ttl_bounds_waste_for_h100() {
        // H100 ~11.5 CU/hr, max waste 1.5 CU -> ~455s (~7.5 min)
        let ttl = compute_lease_ttl_secs(1.5, 11.5, 15.0, 480);
        assert!((440..=470).contains(&ttl), "ttl={ttl}");
        // Tight --max-waste-cu clamps to safe >=120s floor so slice_secs + buffer + connect < lease_ttl.
        assert_eq!(compute_lease_ttl_secs(0.1, 11.5, 15.0, 480), 120);
        // Free CPU 0 CU/hr -> fallback
        assert_eq!(compute_lease_ttl_secs(1.5, 0.0, 15.0, 480), 480);
    }

    #[test]
    fn drain_budget_respects_cu_floor() {
        // 11.5h limit vs 10 CU remaining at 10 CU/hr with 2 CU floor -> 0.8h (2880s) - 300s = 2580s
        let secs = compute_drain_budget_secs(11.5, Some(10.0), 2.0, Some(10.0), 300);
        assert_eq!(secs, 2580);
        // Low positive paid-CPU burn rate (e.g. 0.04 CU/hr) must still be enforced without a 0.05 cutoff.
        let low_rate_secs = compute_drain_budget_secs(1000.0, Some(10.0), 0.0, Some(0.04), 0);
        assert_eq!(low_rate_secs, 900_000);
        // Low positive rate also computes TTL from formula (clamped to 1800s upper bound).
        assert_eq!(compute_lease_ttl_secs(1.5, 0.04, 15.0, 480), 1800);
    }

    #[test]
    fn atomic_write_and_account_lock_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("relay_state.json");
        let mut ledger = RelayLedger::new("demo");
        ledger.epoch = 3;
        ledger.save(&p).unwrap();
        let loaded = RelayLedger::load(&p).unwrap().unwrap();
        assert_eq!(loaded.epoch, 3);

        let g1 = AccountLockGuard::acquire(dir.path(), "default").unwrap();
        assert!(AccountLockGuard::acquire(dir.path(), "default").is_err());
        drop(g1);
        assert!(AccountLockGuard::acquire(dir.path(), "default").is_ok());
    }

    #[test]
    fn prune_snapshots_sorts_numerically_past_10000() {
        let dir = tempfile::tempdir().unwrap();
        for seq in [9997u64, 9998, 9999, 10000, 10001] {
            fs::create_dir_all(dir.path().join(format!("epoch_0001_seq_{seq:04}"))).unwrap();
        }
        let removed = prune_old_snapshots(dir.path(), 3, "epoch_0001_seq_10001").unwrap();
        assert_eq!(removed, 2);
        assert!(!dir.path().join("epoch_0001_seq_9997").exists());
        assert!(!dir.path().join("epoch_0001_seq_9998").exists());
        assert!(dir.path().join("epoch_0001_seq_9999").exists());
        assert!(dir.path().join("epoch_0001_seq_10000").exists());
        assert!(dir.path().join("epoch_0001_seq_10001").exists());
    }
}
