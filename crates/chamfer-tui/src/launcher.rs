use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectedTerminal {
    Ghostty,
    WezTerm,
    Kitty,
    Alacritty,
    ITerm2,
    MacTerminalApp,
    GnomeTerminal,
    WindowsTerminal,
    XTermFallback,
}

/// Auto-detects the user's native OS terminal emulator so Chamfer can pop out separate
/// multi-monitor OS windows attached to live IPC agent streams—zero `tmux` required!
pub fn detect_host_terminal() -> DetectedTerminal {
    let term_prog = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if term_prog.contains("ghostty") || std::env::var("GHOSTTY_RESOURCES_DIR").is_ok() {
        return DetectedTerminal::Ghostty;
    }
    if term_prog.contains("wezterm") || std::env::var("WEZTERM_EXECUTABLE").is_ok() {
        return DetectedTerminal::WezTerm;
    }
    if std::env::var("KITTY_PID").is_ok() || term_prog.contains("kitty") {
        return DetectedTerminal::Kitty;
    }
    if term_prog.contains("alacritty") {
        return DetectedTerminal::Alacritty;
    }
    if term_prog.contains("iterm") {
        return DetectedTerminal::ITerm2;
    }
    if cfg!(target_os = "macos") {
        return DetectedTerminal::MacTerminalApp;
    }
    if cfg!(target_os = "windows") {
        return DetectedTerminal::WindowsTerminal;
    }
    if std::env::var("GNOME_TERMINAL_SCREEN").is_ok() {
        return DetectedTerminal::GnomeTerminal;
    }
    DetectedTerminal::XTermFallback
}

/// Builds the OS command + args to spawn a brand-new native OS terminal window running
/// `chamfer watch --socket <sock> --agent <agent_id>`.
pub fn build_popout_window_command(
    terminal: &DetectedTerminal,
    chamfer_exe: &Path,
    socket_path: &Path,
    agent_id: &str,
) -> (String, Vec<String>) {
    let exe = chamfer_exe.to_string_lossy().into_owned();
    let sock = socket_path.to_string_lossy().into_owned();

    match terminal {
        DetectedTerminal::Ghostty => (
            "open".into(),
            vec![
                "-na".into(),
                "Ghostty.app".into(),
                "--args".into(),
                "-e".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::WezTerm => (
            "wezterm".into(),
            vec![
                "start".into(),
                "--".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::Kitty => (
            "kitty".into(),
            vec![
                "--detach".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::Alacritty => (
            "alacritty".into(),
            vec![
                "-e".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::ITerm2 => {
            let shell_cmd = format!(
                "'{}' watch --socket '{}' --agent '{}'",
                exe.replace('\'', "'\\''"),
                sock.replace('\'', "'\\''"),
                agent_id.replace('\'', "'\\''")
            );
            let script = format!(
                "tell application \"iTerm\" to create window with default profile command \"{shell_cmd}\""
            );
            ("osascript".into(), vec!["-e".into(), script])
        }
        DetectedTerminal::MacTerminalApp => {
            let shell_cmd = format!(
                "'{}' watch --socket '{}' --agent '{}'",
                exe.replace('\'', "'\\''"),
                sock.replace('\'', "'\\''"),
                agent_id.replace('\'', "'\\''")
            );
            let script = format!(
                "tell application \"Terminal\"\n  activate\n  do script \"{shell_cmd}\"\nend tell"
            );
            ("osascript".into(), vec!["-e".into(), script])
        }
        DetectedTerminal::GnomeTerminal => (
            "gnome-terminal".into(),
            vec![
                "--".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::WindowsTerminal => (
            "wt.exe".into(),
            vec![
                "new-window".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
        DetectedTerminal::XTermFallback => (
            "x-terminal-emulator".into(),
            vec![
                "-e".into(),
                exe,
                "watch".into(),
                "--socket".into(),
                sock,
                "--agent".into(),
                agent_id.into(),
            ],
        ),
    }
}

pub fn spawn_popout_os_window(socket_path: &Path, agent_id: &str) -> Result<String> {
    let exe = std::env::current_exe().context("failed resolving current chamfer binary path")?;
    let term = detect_host_terminal();
    let (program, args) = build_popout_window_command(&term, &exe, socket_path, agent_id);
    Command::new(&program)
        .args(&args)
        .spawn()
        .with_context(|| format!("failed spawning pop-out OS window via {program}"))?;
    Ok(format!("Spawned {term:?} window for agent '{agent_id}'"))
}
