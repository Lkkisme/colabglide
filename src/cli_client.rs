use std::collections::BTreeSet;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(unix)]
use std::os::unix::process::CommandExt as UnixCommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSpec {
    pub gpu: Option<String>,
    pub high_mem: bool,
}

impl GpuSpec {
    /// Parse specs like `H100`, `G4`, `A100:hm`, `A100`, `L4`, `T4:hm`, `T4`, `CPU:hm`, `CPU`.
    /// Enforces the Colab single-shape rule: `--high-mem` is rejected on H100/G4/L4 (avoids HTTP 400).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Empty GPU spec".to_string());
        }
        let (base_raw, hm_raw) = match trimmed.split_once(':') {
            Some((b, s)) => (b.trim(), Some(s.trim().to_ascii_lowercase())),
            None => (trimmed, None),
        };
        let high_mem = match hm_raw.as_deref() {
            None | Some("std") | Some("standard") => false,
            Some("hm") | Some("high-mem") | Some("highmem") => true,
            Some(other) => {
                return Err(format!(
                    "Unknown shape suffix ':{other}' in '{raw}' (use ':hm' or omit)"
                ));
            }
        };
        let upper = base_raw.to_ascii_uppercase();
        let gpu = match upper.as_str() {
            "CPU" => None,
            "H100" | "G4" | "A100" | "L4" | "T4" => Some(upper.clone()),
            _ => {
                return Err(format!(
                    "Unsupported accelerator '{base_raw}'. Supported: H100, G4, A100, L4, T4, CPU"
                ));
            }
        };
        if high_mem && matches!(gpu.as_deref(), Some("H100") | Some("G4") | Some("L4")) {
            return Err(format!(
                "Single-shape GPU '{}' does not accept ':hm' (--high-mem causes HTTP 400 on Colab)",
                gpu.as_deref().unwrap_or("")
            ));
        }
        Ok(Self { gpu, high_mem })
    }

    pub fn label(&self) -> String {
        match (&self.gpu, self.high_mem) {
            (Some(g), true) => format!("{g}:hm"),
            (Some(g), false) => g.clone(),
            (None, true) => "CPU:hm".to_string(),
            (None, false) => "CPU".to_string(),
        }
    }

    pub fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Returns `true` for Compute-Unit-billed runtimes (any GPU or high-RAM `CPU:hm`),
    /// and `false` for standard `CPU` runtimes which legitimately report `0.00 CU/hr`.
    pub fn is_billed(&self) -> bool {
        self.gpu.is_some() || self.high_mem
    }
}

impl fmt::Display for GpuSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionEntry {
    pub name: String,
    pub endpoint: String,
    pub hardware: String,
    pub shape: String,
    pub variant: String,
}

impl SessionEntry {
    pub fn is_unnamed(&self) -> bool {
        self.name == "?" || self.name.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UsageInfo {
    pub balance_cu: f64,
    pub rate_cu_per_hr: f64,
    pub active_assignments: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProvisionOutcome {
    ConfirmedReady,
    ConfirmedRejected(String),
    AmbiguousMustReconcile(String),
}

#[derive(Debug, Clone)]
pub struct ColabCliConfig {
    pub colab_bin: String,
    pub config_path: Option<PathBuf>,
    pub auth_mode: Option<String>,
    pub public_api: bool,
}

impl Default for ColabCliConfig {
    fn default() -> Self {
        Self {
            colab_bin: "colab".to_string(),
            config_path: None,
            auth_mode: None,
            public_api: false,
        }
    }
}

impl ColabCliConfig {
    pub fn account_key(&self) -> String {
        let cfg = self
            .config_path
            .as_ref()
            .map(|p| {
                std::fs::canonicalize(p)
                    .unwrap_or_else(|_| p.clone())
                    .to_string_lossy()
                    .into_owned()
            })
            .unwrap_or_else(|| "default".to_string());
        let auth = self.auth_mode.as_deref().unwrap_or("oauth2");
        format!("{cfg}|{auth}")
    }

    pub fn base_command(&self) -> Command {
        let mut cmd = Command::new(&self.colab_bin);
        #[cfg(windows)]
        {
            cmd.creation_flags(CREATE_NO_WINDOW_FLAG);
        }
        #[cfg(unix)]
        {
            // Put each child CLI in its own process group so interactive Ctrl+C SIGINT never
            // kills in-flight drain/pull SSH transfers and `kill -9 -<pid>` cleans the full tree.
            cmd.process_group(0);
        }
        // CRITICAL (#398): client.py loops `range(retries + 1)`.
        // Setting `0` guarantees true single-shot allocation with zero hidden duplicate POSTs.
        cmd.env("COLAB_CLI_ASSIGN_RETRIES", "0");
        // Ensure `colab` CLI never block-buffers piped logs or crashes on UTF-8/tqdm chars on Windows.
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONUTF8", "1");
        cmd.env("PYTHONIOENCODING", "utf-8:replace");
        if let Some(ref cfg) = self.config_path {
            cmd.arg("--config").arg(cfg);
        }
        if let Some(ref auth) = self.auth_mode {
            cmd.arg("--auth").arg(auth);
        }
        if self.public_api {
            cmd.arg("--public-api");
        }
        cmd
    }

    pub fn run_captured(
        &self,
        args: &[String],
        timeout: Duration,
    ) -> Result<(i32, String, String), String> {
        let mut cmd = self.base_command();
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed spawning `{}`: {e}", self.colab_bin))?;
        wait_child_with_timeout(&mut child, timeout)
    }

    pub fn version(&self) -> Result<String, String> {
        let (code, out, err) =
            self.run_captured(&["version".to_string()], Duration::from_secs(20))?;
        if code != 0 {
            return Err(format!(
                "colab version failed (exit {code}): {}",
                combine_out(&out, &err)
            ));
        }
        Ok(out.trim().to_string())
    }

    pub fn usage(&self) -> Result<UsageInfo, String> {
        let (code, out, err) =
            self.run_captured(&["usage".to_string()], Duration::from_secs(30))?;
        if code != 0 {
            return Err(format!(
                "colab usage failed (exit {code}): {}",
                combine_out(&out, &err)
            ));
        }
        parse_usage_output(&out)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionEntry>, String> {
        let (code, out, err) =
            self.run_captured(&["sessions".to_string()], Duration::from_secs(30))?;
        if code != 0 {
            return Err(format!(
                "colab sessions failed (exit {code}): {}",
                combine_out(&out, &err)
            ));
        }
        parse_sessions_output(&out)
    }

    pub fn list_sessions_with_retry(&self, attempts: usize) -> Result<Vec<SessionEntry>, String> {
        let mut last_err = String::new();
        for attempt in 0..attempts.max(1) {
            match self.list_sessions() {
                Ok(list) => return Ok(list),
                Err(e) => {
                    last_err = e;
                    if attempt + 1 < attempts.max(1) {
                        thread::sleep(Duration::from_secs(2 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        Err(last_err)
    }

    pub fn usage_with_retry(&self, attempts: usize) -> Result<UsageInfo, String> {
        let mut last_err = String::new();
        for attempt in 0..attempts.max(1) {
            match self.usage() {
                Ok(u) => return Ok(u),
                Err(e) => {
                    last_err = e;
                    if attempt + 1 < attempts.max(1) {
                        thread::sleep(Duration::from_secs(2 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        Err(last_err)
    }

    /// Single-shot allocation with `COLAB_CLI_ASSIGN_RETRIES=0` and 3-state commit classification.
    pub fn provision_single_shot(&self, session_name: &str, spec: &GpuSpec) -> ProvisionOutcome {
        let mut args = vec![
            "new".to_string(),
            "-s".to_string(),
            session_name.to_string(),
        ];
        if let Some(ref gpu) = spec.gpu {
            args.push("--gpu".to_string());
            args.push(gpu.clone());
        }
        if spec.high_mem {
            args.push("--high-mem".to_string());
        }
        match self.run_captured(&args, Duration::from_secs(75)) {
            Ok((0, out, err)) => {
                let text = combine_out(&out, &err);
                if text.contains("Session READY") || !text.to_ascii_lowercase().contains("error") {
                    ProvisionOutcome::ConfirmedReady
                } else {
                    ProvisionOutcome::AmbiguousMustReconcile(text)
                }
            }
            Ok((code, out, err)) => classify_assign_failure(code, &combine_out(&out, &err)),
            Err(e) => ProvisionOutcome::AmbiguousMustReconcile(e),
        }
    }

    /// Stop by session name OR raw endpoint ID (`m-s-...` for unnamed `[?]` orphans).
    pub fn stop_target(&self, name_or_endpoint: &str) -> Result<String, String> {
        let args = vec![
            "stop".to_string(),
            "-s".to_string(),
            name_or_endpoint.to_string(),
        ];
        let (code, out, err) = self.run_captured(&args, Duration::from_secs(45))?;
        let combined = combine_out(&out, &err);
        if code == 0 || combined.to_ascii_lowercase().contains("not found") {
            return Ok(combined);
        }
        Err(format!(
            "colab stop -s {name_or_endpoint} failed (exit {code}): {combined}"
        ))
    }

    /// Stop and double-verify disappearance from `colab sessions` (refuses silent orphan leaks).
    pub fn stop_and_confirm(&self, name_or_endpoint: &str) -> Result<(), String> {
        stop_and_confirm_with(
            name_or_endpoint,
            &[1, 3, 6],
            |target| self.stop_target(target).map(|_| ()),
            || self.list_sessions(),
            thread::sleep,
        )
    }

    /// Execute a local Python file inside the session's Jupyter kernel (`colab exec -s <name> -f <file>`).
    pub fn exec_python_script(
        &self,
        session_name: &str,
        script_body: &str,
        idle_timeout_secs: u64,
        wall_timeout: Duration,
    ) -> Result<(i32, String, String), String> {
        let mut tmp = tempfile::Builder::new()
            .prefix("cg_exec_")
            .suffix(".py")
            .tempfile()
            .map_err(|e| format!("Failed creating temp exec script: {e}"))?;
        tmp.write_all(script_body.as_bytes())
            .map_err(|e| format!("Failed writing temp exec script: {e}"))?;
        tmp.flush().map_err(|e| e.to_string())?;
        let path_str = tmp.path().to_string_lossy().into_owned();
        let args = vec![
            "exec".to_string(),
            "-s".to_string(),
            session_name.to_string(),
            "--timeout".to_string(),
            idle_timeout_secs.to_string(),
            "-f".to_string(),
            path_str,
        ];
        self.run_captured(&args, wall_timeout)
    }

    /// Spawn a bounded `colab exec` follow slice (`max_secs`, typically 30–45s) carrying a
    /// host-authored `beat_token`. This simultaneously:
    ///   1. Keeps the exclusive `colab ssh` slot 100% free for checkpoint pulls & `drain` (zero HTTP 429);
    ///   2. Proves true host liveness to `cmd_watchdog` (no new slice on host sleep/crash -> `/unassign`);
    ///   3. Resets Colab's 90m Jupyter idle timer while guaranteeing the kernel cell self-terminates
    ///      within `max_secs` so `#106` ~1h token drops never queue behind a stuck long-running cell.
    pub fn spawn_follow_slice(
        &self,
        session_name: &str,
        remote_ckpt: &str,
        poll_secs: f64,
        max_secs: u64,
        beat_token: &str,
        acked_fp: &str,
    ) -> Result<(Child, tempfile::NamedTempFile), String> {
        let launcher =
            format_follow_launcher(remote_ckpt, poll_secs, max_secs, beat_token, acked_fp)?;
        let mut tmp = tempfile::Builder::new()
            .prefix("cg_follow_")
            .suffix(".py")
            .tempfile()
            .map_err(|e| format!("Failed creating temp follow launcher: {e}"))?;
        tmp.write_all(launcher.as_bytes())
            .map_err(|e| format!("Failed writing temp follow launcher: {e}"))?;
        tmp.flush().map_err(|e| e.to_string())?;
        let path_str = tmp.path().to_string_lossy().into_owned();
        let mut cmd = self.base_command();
        cmd.args([
            "exec",
            "-s",
            session_name,
            "--timeout",
            "0",
            "-f",
            &path_str,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed spawning colab exec follow slice: {e}"))?;
        Ok((child, tmp))
    }

    /// Invoke a non-streaming op on `/tmp/cg_agent.py` over `colab ssh` (never `--proxy-mode`).
    pub fn run_ssh_agent_op(
        &self,
        session_name: &str,
        op: &str,
        arg: &str,
        timeout: Duration,
    ) -> Result<(i32, String, String), String> {
        let args = vec![
            "ssh".to_string(),
            "-s".to_string(),
            session_name.to_string(),
            "--".to_string(),
            "python3".to_string(),
            "/tmp/cg_agent.py".to_string(),
            op.to_string(),
            arg.to_string(),
        ];
        self.run_captured(&args, timeout)
    }

    /// Probe actual GPU name and total VRAM (in GiB) directly via `nvidia-smi` to defeat A100 40G/80G lottery.
    pub fn probe_gpu_vram(&self, session_name: &str) -> Result<Option<(String, f64)>, String> {
        let script = r#"
import subprocess
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=15,
    ).strip().splitlines()
    if out:
        print("CG_GPU=" + out[0].strip())
    else:
        print("CG_GPU=NONE")
except Exception:
    print("CG_GPU=NONE")
"#;
        let (code, out, err) =
            self.exec_python_script(session_name, script, 30, Duration::from_secs(45))?;
        if code != 0 {
            return Err(format!(
                "VRAM probe failed (exit {code}): {}",
                combine_out(&out, &err)
            ));
        }
        parse_gpu_vram_probe(&out)
    }

    /// Reconcile late-arriving #398 VMs across 5s / 15s / 35s windows against `S_before`.
    /// Tolerates transient `list_sessions` failures on early windows; never claims 0 VMs created
    /// unless at least one clean server listing succeeded on the final window.
    pub fn reconcile_after_ambiguous(
        &self,
        session_name: &str,
        baseline_endpoints: &BTreeSet<String>,
        exclusive_account: bool,
        cancel_check: &dyn Fn() -> bool,
    ) -> Result<ReconcileResult, String> {
        let mut saw_successful_poll = false;
        let mut last_poll_err: Option<String> = None;
        for wait_s in [5u64, 10, 20] {
            if cancel_check() {
                return Ok(ReconcileResult::Cancelled);
            }
            thread::sleep(Duration::from_secs(wait_s));
            let sessions = match self.list_sessions() {
                Ok(list) => {
                    saw_successful_poll = true;
                    last_poll_err = None;
                    list
                }
                Err(e) => {
                    eprintln!(
                        "[colabglide] Transient `colab sessions` error during #398 reconciliation: {e}"
                    );
                    last_poll_err = Some(e);
                    continue;
                }
            };
            if let Some(named) = sessions.iter().find(|s| s.name == session_name) {
                return Ok(ReconcileResult::ClaimedNamed(named.clone()));
            }
            let new_unnamed: Vec<SessionEntry> = sessions
                .into_iter()
                .filter(|s| s.is_unnamed() && !baseline_endpoints.contains(&s.endpoint))
                .collect();
            if !new_unnamed.is_empty() {
                if exclusive_account {
                    for orphan in &new_unnamed {
                        eprintln!(
                            "[colabglide] #398 late unnamed orphan detected ({} | {}); stopping to prevent silent billing...",
                            orphan.endpoint, orphan.hardware
                        );
                        self.stop_and_confirm(&orphan.endpoint)?;
                    }
                    return Ok(ReconcileResult::CleanedOrphans(new_unnamed.len()));
                }
                let list = new_unnamed
                    .iter()
                    .map(|o| {
                        format!(
                            "colab stop -s {}  # {} ({})",
                            o.endpoint, o.hardware, o.shape
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n  ");
                return Err(format!(
                    "Ambiguous late unnamed Colab runtime(s) appeared after 503/timeout, and --exclusive-account is not set.\nRefusing to kill potentially manual sessions or spawn another GPU. Inspect and stop manually:\n  {list}"
                ));
            }
        }
        if !saw_successful_poll || last_poll_err.is_some() {
            return Err(format!(
                "Could not confirm 0 late VMs during #398 reconciliation (final `colab sessions` failed): {}",
                last_poll_err.unwrap_or_else(|| "unknown error".to_string())
            ));
        }
        Ok(ReconcileResult::ConfirmedNoneCreated)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileResult {
    ClaimedNamed(SessionEntry),
    CleanedOrphans(usize),
    ConfirmedNoneCreated,
    Cancelled,
}

fn combine_out(out: &str, err: &str) -> String {
    let o = out.trim();
    let e = err.trim();
    match (o.is_empty(), e.is_empty()) {
        (true, true) => String::new(),
        (false, true) => o.to_string(),
        (true, false) => e.to_string(),
        (false, false) => format!("{o}\n{e}"),
    }
}

/// Build a Python launcher script for `colab exec` using strict JSON string encoding so
/// non-ASCII / Unicode checkpoint paths never produce invalid Rust Debug `\u{...}` escapes.
pub fn format_follow_launcher(
    remote_ckpt: &str,
    poll_secs: f64,
    max_secs: u64,
    beat_token: &str,
    acked_fp: &str,
) -> Result<String, String> {
    let args_json = serde_json::to_string(&[
        remote_ckpt.to_string(),
        format!("{poll_secs:.2}"),
        max_secs.to_string(),
        beat_token.to_string(),
        acked_fp.to_string(),
    ])
    .map_err(|e| format!("Failed serializing follow slice args: {e}"))?;
    Ok(format!(
        concat!(
            "import json, subprocess, sys\n",
            "args = json.loads({args_lit})\n",
            "p = subprocess.Popen([sys.executable, '-u', '/tmp/cg_agent.py', 'follow', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n",
            "for raw in iter(p.stdout.readline, b''):\n",
            "    sys.stdout.write(raw.decode('utf-8', 'replace'))\n",
            "    sys.stdout.flush()\n",
            "rc = p.wait()\n",
            "if rc != 0:\n",
            "    raise RuntimeError(f'cg_agent follow exited {{rc}}')\n"
        ),
        args_lit = serde_json::to_string(&args_json)
            .map_err(|e| format!("Failed quoting follow args JSON: {e}"))?,
    ))
}

fn stop_and_confirm_with<FS, FL, FT>(
    name_or_endpoint: &str,
    wait_schedule_secs: &[u64],
    mut stop_fn: FS,
    mut list_fn: FL,
    mut sleep_fn: FT,
) -> Result<(), String>
where
    FS: FnMut(&str) -> Result<(), String>,
    FL: FnMut() -> Result<Vec<SessionEntry>, String>,
    FT: FnMut(Duration),
{
    let _ = stop_fn(name_or_endpoint);
    for &wait_s in wait_schedule_secs {
        let sessions = list_fn()?;
        let found = sessions
            .iter()
            .find(|s| s.name == name_or_endpoint || s.endpoint == name_or_endpoint);
        let Some(entry) = found else {
            return Ok(());
        };
        let _ = stop_fn(&entry.endpoint);
        sleep_fn(Duration::from_secs(wait_s));
    }
    // Always re-check AFTER the final sleep so a runtime that disappeared during the last
    // wait window is confirmed gone rather than falsely flagged as OrphanSuspected.
    let final_sessions = list_fn()?;
    if !final_sessions
        .iter()
        .any(|s| s.name == name_or_endpoint || s.endpoint == name_or_endpoint)
    {
        return Ok(());
    }
    Err(format!(
        "OrphanSuspected: target '{name_or_endpoint}' still present in `colab sessions` after stop retries"
    ))
}

/// Best-effort cross-platform process-tree termination by PID (`#![forbid(unsafe_code)]`).
/// Guards against `pid == 0` so Unix never signals `-0` (the caller's own process group).
pub fn kill_pid_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        let mut tk = Command::new("taskkill");
        tk.creation_flags(CREATE_NO_WINDOW_FLAG);
        let _ = tk
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let neg_pgid = format!("-{pid}");
        // Try util-linux/GNU `-- -<pid>` first, then macOS/BSD `-<pid>` fallback.
        let ok = Command::new("kill")
            .args(["-9", "--", &neg_pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            let _ = Command::new("kill")
                .args(["-9", &neg_pgid])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

/// Terminate a spawned CLI process AND its full descendant process tree/group (`colab` -> `ssh`
/// -> `ProxyCommand` / `python`) so inherited pipe handles cannot leak threads on forced kill.
pub fn kill_child_tree(child: &mut Child) {
    kill_pid_tree(child.id());
    let _ = child.kill();
    let _ = child.wait();
}

fn wait_child_with_timeout(
    child: &mut Child,
    timeout: Duration,
) -> Result<(i32, String, String), String> {
    let mut stdout_pipe = child.stdout.take().ok_or("Missing child stdout")?;
    let mut stderr_pipe = child.stderr.take().ok_or("Missing child stderr")?;
    let t_out = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stdout_pipe, &mut buf);
        buf
    });
    let t_err = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stderr_pipe, &mut buf);
        buf
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    kill_child_tree(child);
                    // Detach reader threads as fallback in case an OS handle lingers.
                    drop(t_out);
                    drop(t_err);
                    return Err(format!("Command timed out after {}s", timeout.as_secs()));
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("try_wait failed: {e}")),
        }
    };
    let out_bytes = t_out.join().unwrap_or_default();
    let err_bytes = t_err.join().unwrap_or_default();
    Ok((
        status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out_bytes).into_owned(),
        String::from_utf8_lossy(&err_bytes).into_owned(),
    ))
}

pub fn classify_assign_failure(exit_code: i32, combined: &str) -> ProvisionOutcome {
    let low = combined.to_ascii_lowercase();
    // Ambiguous transport/edge errors ALWAYS require #398 reconciliation before retrying!
    let ambiguous_markers = [
        "503",
        "502",
        "504",
        "408",
        "412",
        "timed out",
        "timeout",
        "connection reset",
        "connection aborted",
        "remotedisconnected",
        "<!doctype html",
        "<html",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "precondition failed",
    ];
    if ambiguous_markers.iter().any(|m| low.contains(m)) {
        return ProvisionOutcome::AmbiguousMustReconcile(format!(
            "exit {exit_code}: {}",
            combined.chars().take(400).collect::<String>()
        ));
    }
    let rejected_markers = [
        "http 400",
        "http 401",
        "http 403",
        "400 bad request",
        "401 unauthorized",
        "403 forbidden",
        "status 400",
        "status 401",
        "status 403",
        "backend rejected accelerator",
        "unauthorized",
        "insufficient",
        "not eligible",
        "no_runtimes",
        "no runtimes",
        "unsupported",
        "invalid accelerator",
        "cannot allocate",
        "quota",
        "compute units",
    ];
    if rejected_markers.iter().any(|m| low.contains(m)) {
        return ProvisionOutcome::ConfirmedRejected(format!(
            "exit {exit_code}: {}",
            combined.chars().take(400).collect::<String>()
        ));
    }
    ProvisionOutcome::AmbiguousMustReconcile(format!(
        "exit {exit_code}: {}",
        combined.chars().take(400).collect::<String>()
    ))
}

pub fn parse_sessions_output(stdout: &str) -> Result<Vec<SessionEntry>, String> {
    let mut entries = Vec::new();
    let mut saw_known_line = false;
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[colab]") {
            saw_known_line = true;
            continue;
        }
        if line.starts_with('[') {
            if let Some((bracketed, rest)) = line.split_once(']') {
                let name = bracketed.trim_start_matches('[').trim().to_string();
                let parts: Vec<&str> = rest.split('|').map(|s| s.trim()).collect();
                if let Some(endpoint) = parts.first().filter(|s| !s.is_empty()) {
                    let mut hardware = String::new();
                    let mut shape = String::new();
                    let mut variant = String::new();
                    for part in &parts[1..] {
                        if let Some(v) = part.strip_prefix("Hardware:") {
                            hardware = v.trim().to_string();
                        } else if let Some(v) = part.strip_prefix("Shape:") {
                            shape = v.trim().to_string();
                        } else if let Some(v) = part.strip_prefix("Variant:") {
                            variant = v.trim().to_string();
                        }
                    }
                    entries.push(SessionEntry {
                        name,
                        endpoint: (*endpoint).to_string(),
                        hardware,
                        shape,
                        variant,
                    });
                    saw_known_line = true;
                    continue;
                }
            }
        }
    }
    if entries.is_empty() && !saw_known_line && !stdout.trim().is_empty() {
        return Err(format!(
            "Unrecognized `colab sessions` output format (refusing to assume 0 sessions): {}",
            stdout.trim().chars().take(240).collect::<String>()
        ));
    }
    Ok(entries)
}

pub fn parse_usage_output(stdout: &str) -> Result<UsageInfo, String> {
    let mut balance: Option<f64> = None;
    let mut rate: Option<f64> = None;
    let mut active: Option<u32> = None;
    for raw in stdout.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("Current balance:") {
            let num = rest.split_whitespace().next().unwrap_or("");
            balance = num.parse::<f64>().ok();
        } else if let Some(rest) = line.strip_prefix("Usage rate:") {
            let num = rest.trim().trim_end_matches("/hr").trim();
            rate = num.parse::<f64>().ok();
        } else if let Some(rest) = line.strip_prefix("Active assignments:") {
            active = rest.trim().parse::<u32>().ok();
        }
    }
    match (balance, rate, active) {
        (Some(balance_cu), Some(rate_cu_per_hr), Some(active_assignments)) => Ok(UsageInfo {
            balance_cu,
            rate_cu_per_hr,
            active_assignments,
        }),
        _ => Err(format!(
            "Could not parse `colab usage` output: {}",
            stdout.trim().chars().take(240).collect::<String>()
        )),
    }
}

pub fn parse_gpu_vram_probe(stdout: &str) -> Result<Option<(String, f64)>, String> {
    for line in stdout.lines() {
        if let Some(rest) = line.trim().strip_prefix("CG_GPU=") {
            if rest == "NONE" || rest.is_empty() {
                return Ok(None);
            }
            if let Some((name, mib_str)) = rest.rsplit_once(',') {
                let mib = mib_str
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid nvidia-smi memory.total: '{mib_str}'"))?;
                return Ok(Some((name.trim().to_string(), mib / 1024.0)));
            }
        }
    }
    Err(format!(
        "VRAM probe produced no CG_GPU marker: {}",
        stdout.trim().chars().take(200).collect::<String>()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_spec_rejects_high_mem_on_single_shape_gpus() {
        assert!(GpuSpec::parse("H100").is_ok());
        assert!(GpuSpec::parse("H100:hm").is_err());
        assert!(GpuSpec::parse("G4:hm").is_err());
        assert!(GpuSpec::parse("L4:hm").is_err());
        let a100_hm = GpuSpec::parse("A100:hm").unwrap();
        assert_eq!(a100_hm.gpu.as_deref(), Some("A100"));
        assert!(a100_hm.high_mem);
        let cpu = GpuSpec::parse("cpu").unwrap();
        assert!(!cpu.is_gpu());
    }

    #[test]
    fn parses_real_colab_sessions_and_orphans() {
        let sample = "\
[colab] Pruned 1 stale local session(s).
[cg-run-1] m-s-use4a7-nkbxlcvwc33x | Hardware: A100 | Shape: High-RAM | Variant: GPU
[?] m-s-usc1c6-orphan99999 | Hardware: H100 | Shape: Standard | Variant: GPU
";
        let rows = parse_sessions_output(sample).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].name, "cg-run-1");
        assert_eq!(rows[0].endpoint, "m-s-use4a7-nkbxlcvwc33x");
        assert!(!rows[0].is_unnamed());
        assert!(rows[1].is_unnamed());
        assert_eq!(rows[1].hardware, "H100");
    }

    #[test]
    fn refuses_unrecognized_sessions_output_instead_of_fake_empty() {
        assert!(parse_sessions_output("<html>502 Bad Gateway</html>").is_err());
        assert_eq!(
            parse_sessions_output("[colab] No active sessions found on server.")
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn parses_real_colab_usage() {
        let sample =
            "Current balance: 891.88 compute units\nUsage rate: 6.77/hr\nActive assignments: 1\n";
        let u = parse_usage_output(sample).unwrap();
        assert!((u.balance_cu - 891.88).abs() < 1e-6);
        assert!((u.rate_cu_per_hr - 6.77).abs() < 1e-6);
        assert_eq!(u.active_assignments, 1);
    }

    #[test]
    fn classifies_503_and_412_as_ambiguous_must_reconcile() {
        assert!(matches!(
            classify_assign_failure(1, "HTTP 503 Service Unavailable on POST /tun/m/assign"),
            ProvisionOutcome::AmbiguousMustReconcile(_)
        ));
        assert!(matches!(
            classify_assign_failure(1, "HTTP 412 Precondition Failed"),
            ProvisionOutcome::AmbiguousMustReconcile(_)
        ));
        assert!(matches!(
            classify_assign_failure(1, "HTTP 400 Bad Request: unsupported accelerator"),
            ProvisionOutcome::ConfirmedRejected(_)
        ));
        // Bare 3-digit trace IDs containing "400" must NOT skip #398 reconciliation!
        assert!(matches!(
            classify_assign_failure(1, "HTTP 500 Internal Error (trace_id: 9400182)"),
            ProvisionOutcome::AmbiguousMustReconcile(_)
        ));
        assert!(matches!(
            classify_assign_failure(1, "HTTP 500 Internal Error (trace_id: 400)"),
            ProvisionOutcome::AmbiguousMustReconcile(_)
        ));
    }

    #[test]
    fn parses_nvidia_smi_vram_output() {
        let r = parse_gpu_vram_probe("CG_GPU=NVIDIA A100-SXM4-80GB, 81920\n").unwrap();
        let (name, gb) = r.unwrap();
        assert!(name.contains("A100"));
        assert!((gb - 80.0).abs() < 0.01);
        assert!(parse_gpu_vram_probe("CG_GPU=NONE\n").unwrap().is_none());
    }

    #[test]
    fn stop_and_confirm_rechecks_after_final_sleep_and_formats_unicode_follow_launcher() {
        // Runtime disappears during the final 6s wait -> must confirm Ok on post-sleep check.
        let mut list_calls = 0usize;
        let mut sleeps = Vec::new();
        let res = stop_and_confirm_with(
            "m-s-final",
            &[1, 3, 6],
            |_| Ok(()),
            || {
                list_calls += 1;
                if list_calls <= 3 {
                    Ok(vec![SessionEntry {
                        name: "cg-j-g1".to_string(),
                        endpoint: "m-s-final".to_string(),
                        hardware: "T4".to_string(),
                        shape: "standard".to_string(),
                        variant: "default".to_string(),
                    }])
                } else {
                    Ok(vec![])
                }
            },
            |d| sleeps.push(d.as_secs()),
        );
        assert!(res.is_ok());
        assert_eq!(list_calls, 4);
        assert_eq!(sleeps, vec![1, 3, 6]);

        // Unicode/non-ASCII checkpoint path must NOT contain Rust Debug `\u{...}` syntax.
        let script = format_follow_launcher("/content/模型断点", 2.0, 30, "host-1", "").unwrap();
        assert!(!script.contains("\\u{"));
        assert!(script.contains("json.loads("));
        assert!(!GpuSpec::parse("CPU").unwrap().is_billed());
        assert!(GpuSpec::parse("CPU:hm").unwrap().is_billed());
        assert!(GpuSpec::parse("H100").unwrap().is_billed());
    }
}
