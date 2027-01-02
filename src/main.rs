#![forbid(unsafe_code)]

mod cli_client;
mod relay;
mod state;
mod transfer;

use clap::{Args, Parser, Subcommand};
use cli_client::{ColabCliConfig, GpuSpec};
use relay::{run_relay, RelayConfig};
use state::{CheckpointManifest, RelayLedger};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(
    name = "colabglide",
    version,
    about = "Unattended >24h Google Colab GPU/CPU auto-relay CLI with orphan-VM defense, VRAM verification, and monotonic checkpoints."
)]
struct Cli {
    /// Path to the official `colab` CLI executable.
    #[arg(long, default_value = "colab", global = true)]
    colab_bin: String,

    /// Optional custom google-colab-cli config file path (passed to `colab --config`).
    #[arg(long, global = true)]
    colab_config: Option<PathBuf>,

    /// Optional auth mode passed to `colab --auth` (`oauth2` or `adc`).
    #[arg(long, global = true)]
    auth: Option<String>,

    /// Use `colab --public-api`.
    #[arg(long, global = true)]
    public_api: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug)]
struct RelayArgs {
    /// Logical job name (used for session naming and default state directory).
    #[arg(long, default_value = "train")]
    job: String,

    /// Comma-separated accelerator fallback list (e.g. `H100,G4,A100:hm,A100,L4` or `CPU`).
    #[arg(long, default_value = "H100,A100:hm,A100,L4")]
    gpus: String,

    /// Minimum required GPU VRAM in GiB (e.g. `80` defeats the A100 40G/80G lottery). Ignored on CPU.
    #[arg(long, default_value_t = 0.0)]
    min_vram_gb: f64,

    /// Shell command to execute on the Colab runtime (initial run, or every run if `--resume-cmd` is omitted).
    #[arg(long)]
    cmd: String,

    /// Optional shell command used when resuming from a committed checkpoint (`COLABGLIDE_RESUME=1`).
    #[arg(long)]
    resume_cmd: Option<String>,

    /// Optional one-time per-VM setup command run before `--cmd` (e.g. `pip install -q -r requirements.txt`).
    #[arg(long)]
    setup_cmd: Option<String>,

    /// Local source directory to upload into `--remote-workdir` on each fresh VM.
    #[arg(long)]
    code: Option<PathBuf>,

    /// Working directory inside the Colab VM.
    #[arg(long, default_value = "/content/work")]
    remote_workdir: String,

    /// Checkpoint directory inside the Colab VM (`COLABGLIDE_CKPT_DIR`).
    #[arg(long, default_value = "/content/checkpoints")]
    remote_ckpt: String,

    /// Local directory for relay state, lockfile, and committed checkpoint snapshots.
    #[arg(long)]
    state_dir: Option<PathBuf>,

    /// Soft wall-clock limit per VM generation in hours before graceful drain & handover.
    #[arg(long, default_value_t = 11.5)]
    max_hours: f64,

    /// Maximum number of sequential VM generations to chain.
    #[arg(long, default_value_t = 20)]
    max_generations: u64,

    /// Maximum consecutive allocation failures across all pools before aborting (`0` = unlimited).
    #[arg(long, default_value_t = 20)]
    max_provision_retries: u32,

    /// Minimum interval (seconds) between periodic dirty-checkpoint pulls during training.
    #[arg(long, default_value_t = 60)]
    sync_interval_secs: u64,

    /// Seconds to wait after SIGTERM during graceful drain before SIGKILL.
    #[arg(long, default_value_t = 90)]
    drain_grace_secs: u64,

    /// Safety margin (seconds) subtracted from `--max-hours` / CU exhaustion before starting drain.
    #[arg(long, default_value_t = 300)]
    safety_margin_secs: u64,

    /// Target wasted Compute Units used to size the in-VM dead-man lease TTL (clamped to 120–1800s).
    #[arg(long, default_value_t = 1.5)]
    max_waste_cu: f64,

    /// Refuse to provision new runtimes once Compute Unit balance drops to or below this floor (`0` disables).
    #[arg(long, default_value_t = 5.0)]
    cu_floor: f64,

    /// Number of recent committed checkpoint snapshots to keep locally.
    #[arg(long, default_value_t = 3)]
    keep_checkpoints: usize,

    /// Allow automatic stopping of newly created unnamed `[?]` runtimes after ambiguous 503/timeout errors.
    /// Only enable if no one else is manually starting Colab runtimes on this same account.
    #[arg(long)]
    exclusive_account: bool,

    /// Extra environment variables passed to the remote job (`KEY=VALUE`, repeatable).
    #[arg(long = "env")]
    envs: Vec<String>,

    /// Print host heartbeat renewal lines to stderr.
    #[arg(long)]
    verbose_heartbeats: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a continuous job across multiple Colab generations with automatic checkpoint relay.
    Relay(Box<RelayArgs>),

    /// Verify official `colab` CLI installation, auth status, CU balance, and active sessions.
    Doctor,

    /// Print current Google Colab Compute Unit balance and active runtime sessions.
    Usage,

    /// Inspect local relay state and latest committed checkpoint manifest.
    Status {
        /// Local state directory to inspect.
        #[arg(long)]
        state_dir: PathBuf,
    },

    /// Stop a tracked relay runtime (from `--state-dir`) or an explicit session/endpoint ID.
    Reap {
        /// Stop the active runtime recorded in this relay state directory.
        #[arg(long)]
        state_dir: Option<PathBuf>,

        /// Explicitly stop a specific session name or endpoint ID (`m-s-...`).
        #[arg(long)]
        target: Option<String>,

        /// Stop ALL unnamed `[?]` runtimes currently returned by `colab sessions`.
        #[arg(long)]
        all_unnamed: bool,
    },
}

fn parse_env_pairs(pairs: &[String]) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for item in pairs {
        let Some((k, v)) = item.split_once('=') else {
            return Err(format!("Invalid --env '{item}' (expected KEY=VALUE)"));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(format!("Empty key in --env '{item}'"));
        }
        map.insert(key.to_string(), v.to_string());
    }
    Ok(map)
}

/// Resolve `~` matching CPython 3.8+ `os.path.expanduser("~")` (used by `google-colab-cli` `colab ssh`).
fn resolve_colab_home(
    is_windows: bool,
    home: Option<&OsStr>,
    userprofile: Option<&OsStr>,
    homedrive: Option<&OsStr>,
    homepath: Option<&OsStr>,
) -> Option<PathBuf> {
    fn non_empty(v: Option<&OsStr>) -> Option<&OsStr> {
        v.filter(|s| !s.is_empty())
    }
    if is_windows {
        if let Some(up) = non_empty(userprofile) {
            return Some(PathBuf::from(up));
        }
        if let Some(hp) = non_empty(homepath) {
            let mut combined = OsString::new();
            if let Some(hd) = non_empty(homedrive) {
                combined.push(hd);
            }
            combined.push(hp);
            return Some(PathBuf::from(combined));
        }
        None
    } else {
        non_empty(home).map(PathBuf::from)
    }
}

fn find_default_ssh_pubkey() -> Option<PathBuf> {
    let home = resolve_colab_home(
        cfg!(windows),
        std::env::var_os("HOME").as_deref(),
        std::env::var_os("USERPROFILE").as_deref(),
        std::env::var_os("HOMEDRIVE").as_deref(),
        std::env::var_os("HOMEPATH").as_deref(),
    )?;
    let ssh_dir = home.join(".ssh");
    for name in ["id_ed25519.pub", "id_ecdsa.pub"] {
        let candidate = ssh_dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn cmd_doctor(cli: &ColabCliConfig) -> Result<(), String> {
    println!("colabglide doctor");
    let ver = cli.version()?;
    println!("  [OK] colab CLI     : {ver}");
    println!("  [OK] retry guard   : COLAB_CLI_ASSIGN_RETRIES=0 (enforced per-process)");
    match find_default_ssh_pubkey() {
        Some(key) => println!("  [OK] SSH pubkey    : {}", key.display()),
        None => {
            println!("  [WARN] SSH pubkey  : no ~/.ssh/id_ed25519.pub or id_ecdsa.pub found");
            println!("         Tip: `colab ssh` requires a default Ed25519/ECDSA key; run `ssh-keygen -t ed25519`.");
        }
    }
    match cli.usage() {
        Ok(u) => println!(
            "  [OK] compute units : {:.2} CU (burn {:.2}/hr, active={})",
            u.balance_cu, u.rate_cu_per_hr, u.active_assignments
        ),
        Err(e) => {
            println!("  [WARN] usage probe : {e}");
            println!("         Tip: run `colab login` first if OAuth credentials are missing.");
        }
    }
    let sessions = cli.list_sessions()?;
    println!("  [OK] live sessions : {}", sessions.len());
    for s in sessions {
        let tag = if s.is_unnamed() {
            "UNNAMED ORPHAN"
        } else {
            &s.name
        };
        println!(
            "       - [{}] {} | {} | {}",
            tag, s.endpoint, s.hardware, s.shape
        );
    }
    Ok(())
}

fn cmd_usage(cli: &ColabCliConfig) -> Result<(), String> {
    let u = cli.usage()?;
    println!(
        "Balance: {:.2} CU | Rate: {:.2}/hr | Active assignments: {}",
        u.balance_cu, u.rate_cu_per_hr, u.active_assignments
    );
    let sessions = cli.list_sessions()?;
    if sessions.is_empty() {
        println!("Active sessions: none");
    } else {
        for s in sessions {
            println!(
                "  [{}] {} | Hardware: {} | Shape: {} | Variant: {}",
                s.name, s.endpoint, s.hardware, s.shape, s.variant
            );
        }
    }
    Ok(())
}

fn cmd_status(state_dir: &Path) -> Result<(), String> {
    let ledger_path = state_dir.join("relay_state.json");
    let manifest_path = state_dir.join("manifest_committed.json");
    match RelayLedger::load(&ledger_path)? {
        Some(l) => {
            println!(
                "Job: {} | Phase: {:?} | Epoch: {} | Gen: {}",
                l.job_id, l.phase, l.epoch, l.generation
            );
            println!(
                "Active runtime: {} ({})",
                l.session_name.as_deref().unwrap_or("none"),
                l.active_endpoint.as_deref().unwrap_or("-")
            );
        }
        None => println!("No relay_state.json found in {}", state_dir.display()),
    }
    match CheckpointManifest::load(&manifest_path)? {
        Some(m) => {
            println!(
                "Latest checkpoint: epoch={} seq={} ({} files) -> {}",
                m.epoch,
                m.seq,
                m.files.len(),
                state_dir
                    .join("snapshots")
                    .join(&m.snapshot_rel_dir)
                    .display()
            );
        }
        None => println!("No committed checkpoint yet."),
    }
    Ok(())
}

fn cmd_reap(
    cli: &ColabCliConfig,
    state_dir: Option<PathBuf>,
    target: Option<String>,
    all_unnamed: bool,
) -> Result<(), String> {
    let mut stopped = 0usize;
    if let Some(t) = target {
        println!("Stopping target {t}...");
        cli.stop_and_confirm(&t)?;
        println!("Confirmed stopped: {t}");
        stopped += 1;
    }
    if let Some(dir) = state_dir {
        let lp = dir.join("relay_state.json");
        if let Some(mut ledger) = RelayLedger::load(&lp)? {
            if let Some(t) = ledger
                .active_endpoint
                .clone()
                .or(ledger.session_name.clone())
            {
                println!("Stopping tracked runtime {t} from {}...", dir.display());
                cli.stop_and_confirm(&t)?;
                ledger.active_endpoint = None;
                ledger.session_name = None;
                ledger.phase = state::RelayPhase::Idle;
                ledger.save(&lp)?;
                println!("Confirmed stopped: {t}");
                stopped += 1;
            }
        }
    }
    if all_unnamed {
        let sessions = cli.list_sessions()?;
        for s in sessions.into_iter().filter(|s| s.is_unnamed()) {
            println!("Stopping unnamed orphan {} ({})...", s.endpoint, s.hardware);
            cli.stop_and_confirm(&s.endpoint)?;
            println!("Confirmed stopped: {}", s.endpoint);
            stopped += 1;
        }
    }
    if stopped == 0 {
        println!("Nothing to reap (specify --state-dir, --target <id>, or --all-unnamed).");
    }
    Ok(())
}

fn real_main() -> Result<(), String> {
    let args = Cli::parse();
    let cli_cfg = ColabCliConfig {
        colab_bin: args.colab_bin,
        config_path: args.colab_config,
        auth_mode: args.auth,
        public_api: args.public_api,
    };

    match args.command {
        Commands::Doctor => cmd_doctor(&cli_cfg),
        Commands::Usage => cmd_usage(&cli_cfg),
        Commands::Status { state_dir } => cmd_status(&state_dir),
        Commands::Reap {
            state_dir,
            target,
            all_unnamed,
        } => cmd_reap(&cli_cfg, state_dir, target, all_unnamed),
        Commands::Relay(relay_args) => {
            let RelayArgs {
                job,
                gpus,
                min_vram_gb,
                cmd,
                resume_cmd,
                setup_cmd,
                code,
                remote_workdir,
                remote_ckpt,
                state_dir,
                max_hours,
                max_generations,
                max_provision_retries,
                sync_interval_secs,
                drain_grace_secs,
                safety_margin_secs,
                max_waste_cu,
                cu_floor,
                keep_checkpoints,
                exclusive_account,
                envs,
                verbose_heartbeats,
            } = *relay_args;
            let gpu_list: Vec<GpuSpec> = gpus
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(GpuSpec::parse)
                .collect::<Result<Vec<_>, _>>()?;
            let extra_env = parse_env_pairs(&envs)?;
            let resolved_state_dir =
                state_dir.unwrap_or_else(|| PathBuf::from(".colabglide").join(&job));

            let cancel = Arc::new(AtomicBool::new(false));
            let force_cancel = Arc::new(AtomicBool::new(false));
            let cancel_sig = Arc::clone(&cancel);
            let force_sig = Arc::clone(&force_cancel);
            let _ = ctrlc::set_handler(move || {
                if cancel_sig.swap(true, Ordering::AcqRel) {
                    force_sig.store(true, Ordering::Release);
                    eprintln!("\n[colabglide] Second Ctrl+C received; force-aborting in-flight checkpoint pull and releasing VM...");
                } else {
                    eprintln!("\n[colabglide] Ctrl+C received; draining remote job, pulling checkpoint, and stopping VM...");
                }
            });

            let relay_cfg = RelayConfig {
                job_id: job,
                gpus: gpu_list,
                min_vram_gb,
                max_hours_per_gen: max_hours,
                max_generations,
                max_provision_retries,
                sync_interval_secs,
                drain_grace_secs,
                safety_margin_secs,
                max_waste_cu,
                cu_floor,
                keep_checkpoints,
                exclusive_account,
                code_dir: code,
                remote_workdir,
                remote_ckpt,
                state_dir: resolved_state_dir,
                setup_cmd,
                cmd,
                resume_cmd,
                extra_env,
                verbose_heartbeats,
            };
            let summary = run_relay(&cli_cfg, &relay_cfg, cancel, force_cancel)?;
            println!(
                "\n[colabglide] Finished job={} outcome={} generations={} final_epoch={} checkpoints_committed={}",
                summary.job_id,
                summary.outcome,
                summary.generations_run,
                summary.final_epoch,
                summary.checkpoints_committed
            );
            if let Some(dir) = summary.latest_snapshot_dir {
                println!(
                    "[colabglide] Latest committed checkpoint: {}",
                    dir.display()
                );
            }
            Ok(())
        }
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("[colabglide] ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_colab_home_matches_python_expanduser_and_skips_empty_vars() {
        // Windows ignores HOME (e.g., Git Bash / MSYS2) and prefers non-empty USERPROFILE.
        assert_eq!(
            resolve_colab_home(
                true,
                Some(OsStr::new(r"C:\msys64\home\alice")),
                Some(OsStr::new(r"C:\Users\alice")),
                Some(OsStr::new("D:")),
                Some(OsStr::new(r"\Users\fallback")),
            ),
            Some(PathBuf::from(r"C:\Users\alice"))
        );

        // Windows falls back to HOMEDRIVE + HOMEPATH when USERPROFILE is empty or unset.
        assert_eq!(
            resolve_colab_home(
                true,
                Some(OsStr::new(r"C:\msys64\home\alice")),
                Some(OsStr::new("")),
                Some(OsStr::new("C:")),
                Some(OsStr::new(r"\Users\alice")),
            ),
            Some(PathBuf::from(r"C:\Users\alice"))
        );

        // Unix uses non-empty HOME only and does not collapse empty HOME="" to relative "./".
        assert_eq!(
            resolve_colab_home(
                false,
                Some(OsStr::new("")),
                Some(OsStr::new("/ignored")),
                None,
                None,
            ),
            None
        );
        assert_eq!(
            resolve_colab_home(false, Some(OsStr::new("/home/alice")), None, None, None),
            Some(PathBuf::from("/home/alice"))
        );
    }
}
