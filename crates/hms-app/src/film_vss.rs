//! #film-vss  Reading a `.temp` that MCC holds open with a share mode that forbids readers
//! (Windows error 32), through a Volume Shadow Copy snapshot, for a user who can use
//! administrator rights.
//!
//! No open flag can get past that share mode, so the only way to see the file while MCC has it is
//! to read a COPY of the volume. The rules:
//!
//! 1. **Nothing is elevated unless the user clicks it.** Not elevated, the open fails with
//!    [`NEEDS_ADMIN`] and the UI offers "Relaunch as administrator" ([`relaunch_as_admin`]).
//! 2. **Elevated, snapshot the film's volume** with `Win32_ShadowCopy.Create` through
//!    `powershell.exe` (`vssadmin create shadow` is Server-only) and read the file from
//!    `\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopyN\<path from the volume root>`. The script is
//!    fixed text; the only things ever put into it are a drive letter and a GUID, each checked
//!    ([`parse_drive_root`], [`is_guid`]) BEFORE a process is spawned.
//! 3. **A snapshot is frozen**, holding what MCC had flushed when it was taken, so a follower
//!    takes a fresh one when the last is older than [`MAX_AGE`] and the live file is still locked,
//!    and deletes the previous one first: at most ONE snapshot of ours exists at a time.
//! 4. **Never leave one behind.** Delete on drop, on the finalise handover, on exit; and every id
//!    we create is written to a ledger in the settings folder, so the next elevated start deletes
//!    exactly the ids listed there (never a snapshot this app did not create).
//! 5. **A failure keeps today's behaviour**: the specific reason is appended to the error text
//!    next to the "wait for the .mov" advice, and every step is logged (names only, never a
//!    user directory) to `film_open.log`.
//!
//! Everything but the process spawn, the token query and the ShellExecute is platform independent
//! and driven by a [`Runner`], so the tests feed it canned PowerShell output.

#![cfg_attr(not(windows), allow(dead_code))] // the snapshot machinery is only reached on Windows

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The sentence a not-elevated open failure carries; the UI keys the relaunch button on it.
pub const NEEDS_ADMIN: &str = "MCC has this recording open; reading it live needs administrator rights";
/// What a snapshot-sourced film is called wherever its source is shown.
pub const LABEL: &str = "snapshot, may lag the game";
/// A snapshot older than this is replaced when the live file is still locked.
pub const MAX_AGE: Duration = Duration::from_secs(4);
const LEDGER_FILE: &str = "film_vss_ledger.txt";
const OK_TAG: &str = "HMSVSS-OK";
const ERR_TAG: &str = "HMSVSS-ERR";
const DEL_TAG: &str = "HMSVSS-DEL";
const DEVICE_MARK: &str = r"\Device\HarddiskVolumeShadowCopy";

// ---------------------------------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Not a local drive-letter path (UNC, relative, device path).
    BadPath,
    NotWindows,
    AccessDenied,
    VolumeNotFound,
    Unsupported,
    NoSpace,
    Busy,
    Limit,
    ProviderVeto,
    ServiceUnavailable,
    /// `powershell.exe` could not be started, timed out or failed.
    Spawn,
    /// PowerShell ran but its answer could not be understood.
    Output,
    /// The snapshot exists but the film could not be opened inside it.
    Open,
    Other,
}

#[derive(Clone, Debug)]
pub struct VssError {
    pub kind: Kind,
    pub reason: String,
}

impl std::fmt::Display for VssError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

fn err(kind: Kind, reason: impl Into<String>) -> VssError {
    VssError { kind, reason: reason.into() }
}

// ---------------------------------------------------------------------------------------------
// pure pieces: validation, paths, scripts, output
// ---------------------------------------------------------------------------------------------

/// `^[A-Za-z]:\\$` -- exactly a drive root, nothing after it. The only text from outside that
/// reaches a script.
pub fn parse_drive_root(s: &str) -> Option<char> {
    let b = s.as_bytes();
    (b.len() == 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\').then(|| (b[0] as char).to_ascii_uppercase())
}

/// `{8-4-4-4-12}` hex, the shape of a `Win32_ShadowCopy` id.
pub fn is_guid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 38 && b[0] == b'{' && b[37] == b'}' && b[1..37].iter().enumerate().all(|(i, c)| if matches!(i, 8 | 13 | 18 | 23) { *c == b'-' } else { c.is_ascii_hexdigit() })
}

/// Split a film path into its drive letter and the part below the volume root. Only
/// `X:\...` (optionally `\\?\X:\...`) is accepted: a share, a device path, a `..` or a stream
/// suffix (`:`) would name something other than the file.
pub fn split_path(text: &str) -> Result<(char, String), VssError> {
    let bad = |why: &str| err(Kind::BadPath, format!("{why}, so a shadow copy cannot be used for it"));
    let t = text.strip_prefix(r"\\?\").unwrap_or(text);
    if t.starts_with(r"UNC\") || t.starts_with(r"\\") {
        return Err(bad("this film is on a network share"));
    }
    let b = t.as_bytes();
    if b.len() < 4 || !b[0].is_ascii_alphabetic() || b[1] != b':' || !matches!(b[2], b'\\' | b'/') {
        return Err(bad("this film is not on a local drive letter"));
    }
    let rel = t[3..].replace('/', "\\");
    let rel = rel.trim_start_matches('\\').to_string();
    if rel.is_empty() || rel.contains(':') || rel.contains('\0') || rel.split('\\').any(|s| s == ".." || s == ".") {
        return Err(bad("this film path is not a plain file path"));
    }
    Ok(((b[0] as char).to_ascii_uppercase(), rel))
}

/// `\Device\HarddiskVolumeShadowCopyN` out of whatever `DeviceObject` looked like
/// (`\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy12\`, with or without the prefix/suffix).
pub fn extract_device(s: &str) -> Option<String> {
    let at = s.find(DEVICE_MARK)?;
    let digits: String = s[at + DEVICE_MARK.len()..].chars().take_while(|c| c.is_ascii_digit()).collect();
    let rest = &s[at + DEVICE_MARK.len() + digits.len()..];
    (!digits.is_empty() && (rest.is_empty() || rest.starts_with('\\'))).then(|| format!("{DEVICE_MARK}{digits}"))
}

/// The path a film is read from inside a snapshot.
pub fn device_path(device: &str, rel: &str) -> String {
    format!(r"\\?\GLOBALROOT{device}\{rel}")
}

/// For the log: the snapshot device and the file NAME, nothing of the directories between.
pub fn redact_device_path(p: &str) -> String {
    let dev = extract_device(p).unwrap_or_else(|| "?".into());
    let name = p.rsplit('\\').next().unwrap_or("");
    format!(r"\\?\GLOBALROOT{dev}\...\{name}")
}

const CREATE_SCRIPT: &str = "\
$ErrorActionPreference = 'Stop'
try {
  $r = Invoke-CimMethod -ClassName Win32_ShadowCopy -MethodName Create -Arguments @{ Volume = '@@L@@:\\'; Context = 'ClientAccessible' }
  if ($r.ReturnValue -ne 0) { Write-Output ('HMSVSS-ERR rv=' + $r.ReturnValue); exit 3 }
  $s = Get-CimInstance -ClassName Win32_ShadowCopy | Where-Object { $_.ID -eq $r.ShadowID } | Select-Object -First 1
  Write-Output ('HMSVSS-OK ' + $r.ShadowID + ' ' + $s.DeviceObject)
} catch {
  Write-Output ('HMSVSS-ERR ex=' + (($_.Exception.Message) -replace '\\s+', ' '))
  exit 4
}";

const DELETE_SCRIPT: &str = "\
$ErrorActionPreference = 'Stop'
try {
  $n = 0
  Get-CimInstance -ClassName Win32_ShadowCopy | Where-Object { $_.ID -eq '@@ID@@' } | ForEach-Object { Remove-CimInstance -InputObject $_; $n++ }
  Write-Output ('HMSVSS-DEL ' + $n)
} catch {
  Write-Output ('HMSVSS-ERR ex=' + (($_.Exception.Message) -replace '\\s+', ' '))
  exit 4
}";

fn create_script(letter: char) -> String {
    debug_assert!(letter.is_ascii_alphabetic());
    CREATE_SCRIPT.replace("@@L@@", &letter.to_string())
}

fn delete_script(id: &str) -> Option<String> {
    is_guid(id).then(|| DELETE_SCRIPT.replace("@@ID@@", id))
}

/// `-EncodedCommand` text: base64 of the UTF-16LE script, which sidesteps every quoting rule of
/// the command line.
pub fn encode_command(script: &str) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = script.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

/// A failure line (`rv=N` from `Win32_ShadowCopy.Create`, or `ex=<message>`) as a specific reason.
fn classify_err(detail: &str) -> VssError {
    let d = detail.trim();
    if let Some(rv) = d.strip_prefix("rv=") {
        let code: u32 = rv.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(u32::MAX);
        return match code {
            1 => err(Kind::AccessDenied, "Windows denied creating a shadow copy (administrator rights are required)"),
            3 => err(Kind::VolumeNotFound, "Windows could not find that volume for a shadow copy"),
            4 | 5 | 11 => err(Kind::Unsupported, "that volume does not support shadow copies (it is not a local NTFS volume)"),
            6 => err(Kind::NoSpace, "there is not enough free space on the volume for a shadow copy"),
            7 | 9 => err(Kind::Busy, "Windows is busy with another shadow copy operation; try again in a moment"),
            8 => err(Kind::Limit, "the maximum number of shadow copies on that volume has been reached"),
            10 | 12 => err(Kind::ProviderVeto, "the shadow copy provider refused to make a snapshot"),
            n => err(Kind::Other, format!("Windows shadow copy creation failed (return value {n})")),
        };
    }
    let msg = d.strip_prefix("ex=").unwrap_or(d);
    let low = msg.to_ascii_lowercase();
    if low.contains("denied") || low.contains("privilege") {
        err(Kind::AccessDenied, "Windows denied creating a shadow copy (administrator rights are required)")
    } else if low.contains("service") || low.contains("vss") || low.contains("provider") {
        err(Kind::ServiceUnavailable, "the Volume Shadow Copy service is not running or is disabled")
    } else if low.contains("not supported") || low.contains("unsupported") {
        err(Kind::Unsupported, "that volume does not support shadow copies (it is not a local NTFS volume)")
    } else {
        err(Kind::Other, format!("shadow copy creation failed: {}", msg.chars().take(160).collect::<String>()))
    }
}

/// `(shadow id, \Device\HarddiskVolumeShadowCopyN)` out of the create script's output, or the
/// reason it failed.
pub fn parse_create(out: &str) -> Result<(String, String), VssError> {
    for line in out.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix(OK_TAG) {
            let mut it = rest.split_whitespace();
            let id = it.next().unwrap_or("");
            let dev = it.next().and_then(extract_device);
            return match (is_guid(id), dev) {
                (true, Some(d)) => Ok((id.to_string(), d)),
                _ => Err(err(Kind::Output, "the shadow copy was made but Windows gave no usable device path for it")),
            };
        }
        if let Some(rest) = line.strip_prefix(ERR_TAG) {
            return Err(classify_err(rest));
        }
    }
    Err(err(Kind::Output, "PowerShell gave an answer that could not be understood"))
}

fn parse_delete(out: &str) -> Result<(), VssError> {
    for line in out.lines().map(str::trim) {
        if line.strip_prefix(DEL_TAG).is_some() {
            return Ok(()); // 0 removed = already gone, which is the state wanted
        }
        if let Some(rest) = line.strip_prefix(ERR_TAG) {
            return Err(classify_err(rest));
        }
    }
    Err(err(Kind::Output, "PowerShell gave an answer that could not be understood"))
}

/// What an open failure should do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Report the plain failure.
    Plain,
    /// Report it with the "needs administrator rights" explanation.
    AskAdmin,
    /// Try a snapshot.
    Snapshot,
}

pub fn plan(in_progress: bool, sharing_violation: bool, elevated: bool) -> Plan {
    match (in_progress && sharing_violation, elevated) {
        (false, _) => Plan::Plain,
        (true, false) => Plan::AskAdmin,
        (true, true) => Plan::Snapshot,
    }
}

/// `--open-film <path>`: how a relaunched (elevated) copy finds the film to reopen.
pub fn film_arg(args: &[String]) -> Option<PathBuf> {
    let i = args.iter().position(|a| a == "--open-film")?;
    args.get(i + 1).filter(|p| !p.is_empty() && !p.starts_with("--")).map(PathBuf::from)
}

// ---------------------------------------------------------------------------------------------
// the snapshot lifecycle
// ---------------------------------------------------------------------------------------------

/// Runs a fixed PowerShell script and returns its stdout. Injected so the lifecycle is testable.
pub trait Runner {
    fn powershell(&mut self, script: &str) -> Result<String, String>;
    fn log(&mut self, _line: &str) {}
}

#[derive(Clone, Debug)]
pub struct Live {
    pub id: String,
    pub device: String,
    pub letter: char,
    pub taken: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The live snapshot is recent enough and on the same volume.
    Reuse,
    Create,
    /// Delete the live one first (stale or another volume), then create.
    ReplaceThenCreate,
}

/// The staleness rule.
pub fn decide(live: Option<(char, Instant)>, letter: char, now: Instant, max_age: Duration) -> Decision {
    match live {
        None => Decision::Create,
        Some((l, taken)) if l == letter && now.saturating_duration_since(taken) <= max_age => Decision::Reuse,
        Some(_) => Decision::ReplaceThenCreate,
    }
}

pub struct Manager<R: Runner> {
    runner: R,
    ledger: Option<PathBuf>,
    live: Option<Live>,
    swept: bool,
}

fn ledger_read(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p).map(|s| s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()).unwrap_or_default()
}

fn ledger_write(p: &Path, ids: &[String]) {
    if ids.is_empty() {
        let _ = std::fs::write(p, b"");
    } else {
        let _ = std::fs::write(p, ids.join("\n") + "\n");
    }
}

impl<R: Runner> Manager<R> {
    pub fn new(runner: R, ledger: Option<PathBuf>) -> Manager<R> {
        Manager { runner, ledger, live: None, swept: false }
    }

    pub fn live(&self) -> Option<&Live> {
        self.live.as_ref()
    }

    fn ledger_add(&mut self, id: &str) {
        if let Some(p) = &self.ledger {
            let mut v = ledger_read(p);
            if !v.iter().any(|x| x == id) {
                v.push(id.to_string());
            }
            ledger_write(p, &v);
        }
    }

    fn ledger_remove(&mut self, id: &str) {
        if let Some(p) = &self.ledger {
            let v: Vec<String> = ledger_read(p).into_iter().filter(|x| x != id).collect();
            ledger_write(p, &v);
        }
    }

    /// Delete one snapshot by id. The id is checked as a GUID first: nothing else reaches the
    /// script.
    fn delete(&mut self, id: &str) -> Result<(), VssError> {
        let script = delete_script(id).ok_or_else(|| err(Kind::Other, "not a shadow copy id"))?;
        let t0 = Instant::now();
        let r = self.runner.powershell(&script).map_err(|e| err(Kind::Spawn, e)).and_then(|o| parse_delete(&o));
        match &r {
            Ok(()) => {
                self.runner.log(&format!("vss delete ok id={id} ms={}", t0.elapsed().as_millis()));
                self.ledger_remove(id);
            }
            Err(e) => self.runner.log(&format!("vss delete FAILED id={id} reason={}", e.reason)),
        }
        r
    }

    /// Delete the snapshots an earlier run of this app created and never got to delete: exactly
    /// the valid ids in the ledger. A failed delete stays listed for the next start. Runs once
    /// per process; returns how many were deleted.
    pub fn sweep_stale(&mut self) -> usize {
        if std::mem::replace(&mut self.swept, true) {
            return 0;
        }
        let Some(p) = self.ledger.clone() else { return 0 };
        let mut n = 0;
        for id in ledger_read(&p) {
            if !is_guid(&id) {
                self.runner.log("vss ledger: dropped an entry that is not a shadow copy id");
                self.ledger_remove(&id);
            } else if self.live.as_ref().map_or(true, |l| l.id != id) && self.delete(&id).is_ok() {
                n += 1;
            }
        }
        n
    }

    /// The device path of a current snapshot of drive `root` (`X:\`): the live one when it is
    /// recent enough, otherwise the live one is deleted and a new one made. The root is validated
    /// before anything is spawned.
    pub fn acquire(&mut self, root: &str, now: Instant) -> Result<String, VssError> {
        let letter = parse_drive_root(root).ok_or_else(|| err(Kind::BadPath, "the film is not on a local drive letter, so a shadow copy cannot be used for it"))?;
        self.sweep_stale();
        match decide(self.live.as_ref().map(|l| (l.letter, l.taken)), letter, now, MAX_AGE) {
            Decision::Reuse => return Ok(self.live.as_ref().map(|l| l.device.clone()).unwrap_or_default()),
            Decision::ReplaceThenCreate => self.release(),
            Decision::Create => {}
        }
        let t0 = Instant::now();
        let out = self.runner.powershell(&create_script(letter)).map_err(|e| err(Kind::Spawn, format!("PowerShell could not be run: {e}")));
        let (id, device) = match out.and_then(|o| parse_create(&o)) {
            Ok(v) => v,
            Err(e) => {
                self.runner.log(&format!("vss create FAILED volume={letter}: reason={:?} ({:?}) ms={}", e.reason, e.kind, t0.elapsed().as_millis()));
                return Err(e);
            }
        };
        self.ledger_add(&id);
        self.runner.log(&format!("vss create ok volume={letter}: id={id} device={device} ms={}", t0.elapsed().as_millis()));
        self.live = Some(Live { id, device: device.clone(), letter, taken: now });
        Ok(device)
    }

    /// Delete the live snapshot, if any. It is forgotten even when the delete fails; the ledger
    /// keeps a failed id so the next start retries it.
    pub fn release(&mut self) {
        if let Some(l) = self.live.take() {
            let _ = self.delete(&l.id);
        }
    }
}

impl<R: Runner> Drop for Manager<R> {
    fn drop(&mut self) {
        self.release();
    }
}

// ---------------------------------------------------------------------------------------------
// process-wide state (what the UI and the follower read without waiting on a snapshot)
// ---------------------------------------------------------------------------------------------

/// Unix milliseconds the live snapshot was taken, 0 = none. Atomic so the UI thread can ask
/// without waiting behind a PowerShell run.
static LIVE_SINCE_MS: AtomicU64 = AtomicU64::new(0);

fn unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// A snapshot of ours is the source of what is on screen.
pub fn snapshot_active() -> bool {
    LIVE_SINCE_MS.load(Ordering::Relaxed) != 0
}

/// True when the next read would take a new snapshot (none, or older than [`MAX_AGE`]).
pub fn snapshot_due() -> bool {
    let t = LIVE_SINCE_MS.load(Ordering::Relaxed);
    t == 0 || unix_ms().saturating_sub(t) > MAX_AGE.as_millis() as u64
}

#[allow(dead_code)] // only the Windows build ever takes one
fn publish<R: Runner>(m: &Manager<R>) {
    LIVE_SINCE_MS.store(if m.live.is_some() { unix_ms() } else { 0 }, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------------------------
// the platform edge
// ---------------------------------------------------------------------------------------------

#[cfg(windows)]
mod win {
    use super::*;
    use std::sync::Mutex;

    pub struct WinRunner;

    impl Runner for WinRunner {
        fn powershell(&mut self, script: &str) -> Result<String, String> {
            use std::io::Read;
            use std::os::windows::process::CommandExt;
            use std::process::{Command, Stdio};
            // the system's own copy, not whatever the PATH finds first
            let exe = std::env::var_os("SystemRoot").map(|r| PathBuf::from(r).join(r"System32\WindowsPowerShell\v1.0\powershell.exe")).filter(|p| p.exists()).unwrap_or_else(|| "powershell.exe".into());
            let mut child = Command::new(exe)
                .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", &encode_command(script)])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
                .spawn()
                .map_err(|e| e.to_string())?;
            let mut so = child.stdout.take().ok_or("no stdout")?;
            let reader = std::thread::spawn(move || {
                let mut s = String::new();
                let _ = so.read_to_string(&mut s);
                s
            });
            let start = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if start.elapsed() > Duration::from_secs(60) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("it did not finish within 60 s".into());
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(40)),
                    Err(e) => return Err(e.to_string()),
                }
            }
            reader.join().map_err(|_| "reader thread failed".to_string())
        }
        fn log(&mut self, line: &str) {
            crate::film_reader::log_diag(line);
        }
    }

    static GLOBAL: Mutex<Option<Manager<WinRunner>>> = Mutex::new(None);

    fn with<T>(f: impl FnOnce(&mut Manager<WinRunner>) -> T) -> T {
        let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(|| Manager::new(WinRunner, crate::project::settings_dir().map(|d| d.join(LEDGER_FILE))));
        let r = f(m);
        publish(m);
        r
    }

    pub fn is_elevated() -> bool {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::Security::{GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY};
        use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
        unsafe {
            let mut tok = HANDLE::default();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok).is_err() {
                return false;
            }
            let mut e = TOKEN_ELEVATION::default();
            let mut got = 0u32;
            let ok = GetTokenInformation(tok, TokenElevation, Some(&mut e as *mut _ as *mut _), std::mem::size_of::<TOKEN_ELEVATION>() as u32, &mut got).is_ok();
            let _ = CloseHandle(tok);
            ok && e.TokenIsElevated != 0
        }
    }

    pub fn relaunch(film: &Path) -> Result<(), String> {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::Shell::ShellExecuteW;
        use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let film = film.to_string_lossy();
        if film.contains('"') {
            return Err("the film path contains a quote".into());
        }
        let w = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let (verb, file, args) = (w("runas"), w(&exe.to_string_lossy()), w(&format!("--open-film \"{film}\"")));
        // > 32 is success; anything else (including the user declining the prompt = 5) is a failure
        let r = unsafe { ShellExecuteW(HWND::default(), PCWSTR(verb.as_ptr()), PCWSTR(file.as_ptr()), PCWSTR(args.as_ptr()), PCWSTR::null(), SW_SHOWNORMAL) };
        if r.0 as isize > 32 {
            Ok(())
        } else {
            Err(format!("Windows did not start the elevated copy (code {})", r.0 as isize))
        }
    }

    pub fn open_snapshot(path: &Path) -> Result<File, VssError> {
        let t0 = Instant::now();
        let text = path.to_string_lossy().into_owned();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let (letter, rel) = split_path(&text)?;
        let dev = with(|m| m.acquire(&format!("{letter}:\\"), Instant::now()))?;
        let full = device_path(&dev, &rel);
        let r = crate::film_reader::open_shared(Path::new(&full)).map_err(|e| err(Kind::Open, format!("the snapshot was made but {name} could not be read from it (OS error {})", e.raw_os_error().map_or("none".into(), |c| c.to_string()))));
        crate::film_reader::log_diag(&format!("vss open name={name} device_path={} ok={} ms={}", redact_device_path(&full), r.is_ok(), t0.elapsed().as_millis()));
        r
    }

    pub fn release() {
        with(|m| m.release());
    }

    pub fn startup() {
        if is_elevated() {
            std::thread::spawn(|| {
                with(|m| m.sweep_stale());
            });
        }
    }
}

/// Is this process running with an elevated token? (Always false off Windows.)
pub fn elevated() -> bool {
    #[cfg(windows)]
    return win::is_elevated();
    #[cfg(not(windows))]
    false
}

/// Open `path` (a locked `.temp`) as it is inside a fresh-enough snapshot of its volume. The
/// handle must not outlive the next [`release`] or refresh; read it and drop it.
pub fn open_snapshot(path: &Path) -> Result<File, VssError> {
    #[cfg(windows)]
    return win::open_snapshot(path);
    #[cfg(not(windows))]
    {
        let _ = path;
        Err(err(Kind::NotWindows, "shadow copies exist only on Windows"))
    }
}

/// Delete our live snapshot (finalise handover, a follower ending, app exit).
pub fn release() {
    #[cfg(windows)]
    if snapshot_active() {
        win::release();
    }
}

/// Start-up housekeeping: when elevated, delete snapshots an earlier run left in the ledger.
pub fn startup() {
    #[cfg(windows)]
    win::startup();
}

/// Ask Windows to start this program again as administrator, reopening `film`.
pub fn relaunch_as_admin(film: &Path) -> Result<(), String> {
    #[cfg(windows)]
    return win::relaunch(film);
    #[cfg(not(windows))]
    {
        let _ = film;
        Err("only available on Windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    const G1: &str = "{11111111-2222-3333-4444-555555555555}";
    const G2: &str = "{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}";
    const G3: &str = "{00000000-0000-0000-0000-000000000003}";

    /// Records every script and answers from a queue (or a default that follows the script).
    #[derive(Clone, Default)]
    struct Fake {
        calls: Rc<RefCell<Vec<String>>>,
        replies: Rc<RefCell<Vec<Result<String, String>>>>,
        next_id: Rc<RefCell<u32>>,
        fail_deletes: bool,
    }

    impl Runner for Fake {
        fn powershell(&mut self, script: &str) -> Result<String, String> {
            self.calls.borrow_mut().push(script.to_string());
            if !self.replies.borrow().is_empty() {
                return self.replies.borrow_mut().remove(0);
            }
            if script.contains("Create -Arguments") {
                let n = {
                    let mut c = self.next_id.borrow_mut();
                    *c += 1;
                    *c
                };
                return Ok(format!("{OK_TAG} {{00000000-0000-0000-0000-{n:012}}} \\\\?\\GLOBALROOT\\Device\\HarddiskVolumeShadowCopy{n}\\\n"));
            }
            if self.fail_deletes {
                return Ok(format!("{ERR_TAG} ex=The RPC server is unavailable\n"));
            }
            Ok(format!("{DEL_TAG} 1\n"))
        }
    }

    impl Fake {
        fn creates(&self) -> usize {
            self.calls.borrow().iter().filter(|s| s.contains("Create -Arguments")).count()
        }
        fn deletes(&self) -> Vec<String> {
            self.calls.borrow().iter().filter(|s| s.contains("Remove-CimInstance")).cloned().collect()
        }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("hms-film-vss-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn an_invalid_drive_root_is_rejected_before_any_process_is_spawned() {
        let f = Fake::default();
        let mut m = Manager::new(f.clone(), None);
        for bad in ["", "C:", "C:\\x", "CC:\\", "1:\\", "\\\\srv\\share\\", "C:\\'; calc; '", "C:/", " C:\\", "C:\\\n"] {
            let e = m.acquire(bad, Instant::now()).unwrap_err();
            assert_eq!(e.kind, Kind::BadPath, "{bad:?}");
        }
        assert!(f.calls.borrow().is_empty(), "no script may run for an invalid root");
        assert_eq!(parse_drive_root("c:\\"), Some('C'));
        // and a script id that is not a GUID cannot be built at all
        assert!(delete_script("{x'; Remove-Item *; '}").is_none());
        assert!(delete_script(G1).unwrap().contains(G1));
    }

    #[test]
    fn a_successful_create_reads_from_the_snapshot_device_and_is_listed_in_the_ledger() {
        let d = dir("create");
        let led = d.join(LEDGER_FILE);
        let f = Fake::default();
        let mut m = Manager::new(f.clone(), Some(led.clone()));
        let dev = m.acquire("D:\\", Instant::now()).unwrap();
        assert_eq!(dev, r"\Device\HarddiskVolumeShadowCopy1");
        assert_eq!(device_path(&dev, r"Users\a\x.temp"), r"\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy1\Users\a\x.temp");
        assert_eq!(ledger_read(&led), vec!["{00000000-0000-0000-0000-000000000001}"]);
        assert!(f.calls.borrow()[0].contains("Volume = 'D:\\'"));
        drop(m);
        assert_eq!(f.deletes().len(), 1, "dropping the manager deletes the snapshot");
        assert!(ledger_read(&led).is_empty(), "and clears the ledger");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn failures_give_the_specific_reason() {
        let cases: &[(&str, Kind, &str)] = &[
            ("HMSVSS-ERR rv=1", Kind::AccessDenied, "denied"),
            ("HMSVSS-ERR rv=3", Kind::VolumeNotFound, "find that volume"),
            ("HMSVSS-ERR rv=4", Kind::Unsupported, "NTFS"),
            ("HMSVSS-ERR rv=7", Kind::Busy, "busy"),
            ("HMSVSS-ERR rv=8", Kind::Limit, "maximum"),
            ("HMSVSS-ERR ex=Access is denied.", Kind::AccessDenied, "denied"),
            ("HMSVSS-ERR ex=The VSS service is not running", Kind::ServiceUnavailable, "not running"),
            ("noise\nHMSVSS-OK {11111111-2222-3333-4444-555555555555}", Kind::Output, "device path"),
            ("some unrelated text", Kind::Output, "understood"),
            ("", Kind::Output, "understood"),
        ];
        for (out, kind, needle) in cases {
            let f = Fake::default();
            f.replies.borrow_mut().push(Ok(out.to_string()));
            let mut m = Manager::new(f.clone(), None);
            let e = m.acquire("C:\\", Instant::now()).unwrap_err();
            assert_eq!(e.kind, *kind, "{out:?} -> {e}");
            assert!(e.reason.contains(needle), "{out:?} -> {e}");
            assert!(m.live().is_none(), "a failed create leaves nothing to delete");
        }
        let f = Fake::default();
        f.replies.borrow_mut().push(Err("not found".into()));
        let e = Manager::new(f, None).acquire("C:\\", Instant::now()).unwrap_err();
        assert_eq!(e.kind, Kind::Spawn);
        assert!(e.reason.contains("PowerShell could not be run"));
    }

    #[test]
    fn stale_snapshots_in_the_ledger_are_deleted_exactly_once_and_only_those() {
        let d = dir("stale");
        let led = d.join(LEDGER_FILE);
        // two real ids, one injection attempt, one blank
        std::fs::write(&led, format!("{G1}\n{G2}\n{{x'; Remove-Item C:\\*; '}}\n\n")).unwrap();
        let f = Fake::default();
        let mut m = Manager::new(f.clone(), Some(led.clone()));
        assert_eq!(m.sweep_stale(), 2);
        let dels = f.deletes();
        assert_eq!(dels.len(), 2, "one delete per listed id");
        assert!(dels[0].contains(G1) && dels[1].contains(G2));
        assert!(f.calls.borrow().iter().all(|s| !s.contains("Remove-Item")), "a malformed entry never reaches PowerShell");
        assert!(ledger_read(&led).is_empty());
        assert_eq!(m.sweep_stale(), 0, "a second sweep does nothing");
        assert_eq!(f.calls.borrow().len(), 2);
        // a delete that fails keeps its id for the next start
        std::fs::write(&led, format!("{G3}\n")).unwrap();
        let f2 = Fake { fail_deletes: true, ..Fake::default() };
        let mut m2 = Manager::new(f2.clone(), Some(led.clone()));
        assert_eq!(m2.sweep_stale(), 0);
        assert_eq!(ledger_read(&led), vec![G3]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn at_most_one_snapshot_is_live_and_a_stale_one_is_deleted_before_the_next_is_made() {
        let d = dir("one");
        let led = d.join(LEDGER_FILE);
        let f = Fake::default();
        let mut m = Manager::new(f.clone(), Some(led.clone()));
        let t0 = Instant::now();
        m.acquire("C:\\", t0).unwrap();
        m.acquire("C:\\", t0 + Duration::from_secs(2)).unwrap();
        assert_eq!(f.creates(), 1, "a recent snapshot of the same volume is reused");
        m.acquire("C:\\", t0 + MAX_AGE + Duration::from_secs(1)).unwrap();
        assert_eq!(f.creates(), 2);
        let order: Vec<&str> = f.calls.borrow().iter().map(|s| if s.contains("Create -Arguments") { "create" } else { "delete" }).collect();
        assert_eq!(order, ["create", "delete", "create"], "delete the old one BEFORE making the next");
        assert_eq!(ledger_read(&led).len(), 1, "one snapshot of ours exists at a time");
        // another volume replaces it too
        m.acquire("E:\\", t0 + MAX_AGE + Duration::from_secs(1)).unwrap();
        assert_eq!(ledger_read(&led).len(), 1);
        m.release();
        assert!(ledger_read(&led).is_empty());
        assert_eq!(f.deletes().len(), 3);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn staleness_and_plan_decisions() {
        let t = Instant::now();
        assert_eq!(decide(None, 'C', t, MAX_AGE), Decision::Create);
        assert_eq!(decide(Some(('C', t)), 'C', t + MAX_AGE, MAX_AGE), Decision::Reuse);
        assert_eq!(decide(Some(('C', t)), 'C', t + MAX_AGE + Duration::from_millis(1), MAX_AGE), Decision::ReplaceThenCreate);
        assert_eq!(decide(Some(('C', t)), 'D', t, MAX_AGE), Decision::ReplaceThenCreate);
        // violation on a .temp: ask for rights, or snapshot; anything else is the plain failure
        assert_eq!(plan(true, true, false), Plan::AskAdmin);
        assert_eq!(plan(true, true, true), Plan::Snapshot);
        assert_eq!(plan(false, true, true), Plan::Plain, "a finished .mov is never snapshotted");
        assert_eq!(plan(true, false, true), Plan::Plain, "only a sharing violation is");
    }

    #[test]
    fn paths_and_encoding() {
        assert_eq!(split_path(r"C:\Users\a b\x.temp").unwrap(), ('C', r"Users\a b\x.temp".to_string()));
        assert_eq!(split_path(r"\\?\d:/Films/x.temp").unwrap(), ('D', r"Films\x.temp".to_string()));
        for bad in [r"\\server\share\x.temp", r"\\?\UNC\server\share\x.temp", "x.temp", r"C:\a\..\b.temp", r"C:\x.temp:evil", r"C:\", r"C:x.temp"] {
            assert_eq!(split_path(bad).unwrap_err().kind, Kind::BadPath, "{bad}");
        }
        assert_eq!(extract_device(r"\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy12\").unwrap(), r"\Device\HarddiskVolumeShadowCopy12");
        assert!(extract_device(r"\Device\HarddiskVolumeShadowCopyX").is_none());
        assert!(extract_device(r"\Device\HarddiskVolumeShadowCopy1evil").is_none());
        assert_eq!(redact_device_path(r"\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy3\Users\sopitive\x.temp"), r"\\?\GLOBALROOT\Device\HarddiskVolumeShadowCopy3\...\x.temp");
        // base64(UTF-16LE): "A" = 41 00 -> QQA=
        assert_eq!(encode_command("A"), "QQA=");
        assert_eq!(encode_command("Hi"), "SABpAA==");
        assert_eq!(film_arg(&["a".into(), "--open-film".into(), r"C:\x.temp".into()]), Some(PathBuf::from(r"C:\x.temp")));
        assert_eq!(film_arg(&["--open-film".into()]), None);
        assert_eq!(film_arg(&["--open-film".into(), "--x".into()]), None);
    }

    #[test]
    fn off_windows_there_is_no_snapshot_and_no_elevation() {
        if cfg!(windows) {
            return;
        }
        assert!(!elevated());
        assert_eq!(open_snapshot(Path::new("/tmp/x.temp")).unwrap_err().kind, Kind::NotWindows);
    }
}
