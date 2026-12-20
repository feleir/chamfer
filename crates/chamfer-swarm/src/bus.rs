use anyhow::{Context, Result};
use chamfer_core::{ControlCommand, SessionEvent, decode_ndjson, encode_ndjson};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Notify, broadcast};

#[derive(Debug, Clone)]
pub enum ReviewDecision {
    Approved,
    RejectedWithSteer(String),
}

#[derive(Debug, Default)]
struct AgentControlSlot {
    paused: bool,
    cancelled: bool,
    max_token_budget: Option<u32>,
    review_decision: Option<ReviewDecision>,
}

/// Shared Coordinator IPC Bus connecting the execution runtime to the primary TUI
/// and any number of popped-out native OS terminal windows simultaneously.
#[derive(Clone)]
pub struct CoordinatorBus {
    session_id: String,
    event_tx: broadcast::Sender<SessionEvent>,
    control_tx: broadcast::Sender<ControlCommand>,
    history: Arc<Mutex<Vec<SessionEvent>>>,
    controls: Arc<Mutex<HashMap<String, AgentControlSlot>>>,
    aborted: Arc<Mutex<bool>>,
    notify: Arc<Notify>,
    socket_path: Option<PathBuf>,
}

impl CoordinatorBus {
    pub fn new(session_id: impl Into<String>, socket_path: Option<PathBuf>) -> Self {
        let session_id = session_id.into();
        let safe_socket_path = socket_path.map(|p| {
            // macOS `sockaddr_un.sun_path` (`SUN_LEN`) caps Unix socket paths at 104 bytes;
            // fall back to `/tmp/chamfer-<session>.sock` for deeply nested folders.
            if p.as_os_str().len() > 92 {
                let base = if Path::new("/tmp").is_dir() {
                    PathBuf::from("/tmp")
                } else {
                    std::env::temp_dir()
                };
                base.join(format!("chamfer-{session_id}.sock"))
            } else {
                p
            }
        });
        let (event_tx, _) = broadcast::channel(2048);
        let (control_tx, _) = broadcast::channel(256);
        Self {
            session_id,
            event_tx,
            control_tx,
            history: Arc::new(Mutex::new(Vec::new())),
            controls: Arc::new(Mutex::new(HashMap::new())),
            aborted: Arc::new(Mutex::new(false)),
            notify: Arc::new(Notify::new()),
            socket_path: safe_socket_path,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn socket_path(&self) -> Option<&Path> {
        self.socket_path.as_deref()
    }

    pub fn publish(&self, event: SessionEvent) {
        {
            let mut hist = self.history.lock().expect("bus history mutex");
            // Keep bounded replay log so late-attaching pop-out windows hydrate cleanly
            if hist.len() < 4000 {
                hist.push(event.clone());
            }
        }
        let _ = self.event_tx.send(event);
    }

    pub fn subscribe(&self) -> (Vec<SessionEvent>, broadcast::Receiver<SessionEvent>) {
        let hist = self.history.lock().expect("bus history mutex").clone();
        let rx = self.event_tx.subscribe();
        (hist, rx)
    }

    pub fn subscribe_controls(&self) -> broadcast::Receiver<ControlCommand> {
        self.control_tx.subscribe()
    }

    pub fn apply_control(&self, cmd: ControlCommand) {
        let _ = self.control_tx.send(cmd.clone());
        match cmd {
            ControlCommand::SubscribeSnapshot
            | ControlCommand::SubmitTask { .. }
            | ControlCommand::CreateTaskWindow { .. }
            | ControlCommand::ApplyAgentWorktree { .. }
            | ControlCommand::UndoLastApply { .. }
            | ControlCommand::RequestModelsList
            | ControlCommand::RefreshDreamScorecard
            | ControlCommand::DeactivateDreamRule { .. }
            | ControlCommand::PromoteDreamRuleToRepo { .. } => {}
            ControlCommand::CancelAgent { agent_id } => {
                let mut map = self.controls.lock().unwrap();
                let slot = map.entry(agent_id).or_default();
                slot.cancelled = true;
                slot.paused = false;
                self.notify.notify_waiters();
            }
            ControlCommand::PauseAgent { agent_id } => {
                let mut map = self.controls.lock().unwrap();
                map.entry(agent_id).or_default().paused = true;
            }
            ControlCommand::ResumeAgent { agent_id } => {
                let mut map = self.controls.lock().unwrap();
                map.entry(agent_id).or_default().paused = false;
                self.notify.notify_waiters();
            }
            ControlCommand::ApproveAgent { agent_id } => {
                let mut map = self.controls.lock().unwrap();
                let slot = map.entry(agent_id).or_default();
                slot.paused = false;
                slot.review_decision = Some(ReviewDecision::Approved);
                self.notify.notify_waiters();
            }
            ControlCommand::RejectAndSteer { agent_id, note } => {
                let mut map = self.controls.lock().unwrap();
                let slot = map.entry(agent_id).or_default();
                slot.paused = false;
                slot.review_decision = Some(ReviewDecision::RejectedWithSteer(note));
                self.notify.notify_waiters();
            }
            ControlCommand::SetBudget {
                agent_id,
                max_tokens,
            } => {
                let mut map = self.controls.lock().unwrap();
                map.entry(agent_id).or_default().max_token_budget = Some(max_tokens);
                self.notify.notify_waiters();
            }
            ControlCommand::AbortSession => {
                *self.aborted.lock().unwrap() = true;
                self.notify.notify_waiters();
            }
        }
    }

    pub fn is_aborted(&self) -> bool {
        *self.aborted.lock().unwrap()
    }

    pub fn is_agent_cancelled(&self, agent_id: &str) -> bool {
        self.controls
            .lock()
            .unwrap()
            .get(agent_id)
            .is_some_and(|s| s.cancelled)
    }

    pub fn clear_agent_cancelled(&self, agent_id: &str) {
        if let Some(slot) = self.controls.lock().unwrap().get_mut(agent_id) {
            slot.cancelled = false;
        }
    }

    pub fn effective_budget(&self, agent_id: &str, default_budget: u32) -> u32 {
        self.controls
            .lock()
            .unwrap()
            .get(agent_id)
            .and_then(|s| s.max_token_budget)
            .unwrap_or(default_budget)
    }

    pub fn take_review_decision(&self, agent_id: &str) -> Option<ReviewDecision> {
        self.controls
            .lock()
            .unwrap()
            .get_mut(agent_id)
            .and_then(|s| s.review_decision.take())
    }

    pub async fn wait_if_paused(&self, agent_id: &str) {
        loop {
            if self.is_aborted() {
                return;
            }
            let paused = self
                .controls
                .lock()
                .unwrap()
                .get(agent_id)
                .map(|s| s.paused)
                .unwrap_or(false);
            if !paused {
                return;
            }
            self.notify.notified().await;
        }
    }

    /// Starts the local Unix Domain Socket server at `.chamfer/run/<session>.sock` so
    /// popped-out native OS windows (`chamfer watch`) can stream live events & send controls.
    pub fn start_unix_ipc_server(&self) -> Result<PathBuf> {
        let sock_path = self
            .socket_path
            .clone()
            .context("socket_path not configured on CoordinatorBus")?;
        if let Some(parent) = sock_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if sock_path.exists() {
            let _ = std::fs::remove_file(&sock_path);
        }

        let listener = UnixListener::bind(&sock_path)
            .with_context(|| format!("failed binding Unix IPC socket {}", sock_path.display()))?;
        let bus = self.clone();

        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let client_bus = bus.clone();
                tokio::spawn(async move {
                    let _ = handle_ipc_client(stream, client_bus).await;
                });
            }
        });

        Ok(sock_path)
    }
}

async fn handle_ipc_client(stream: UnixStream, bus: CoordinatorBus) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let (snapshot, mut rx) = bus.subscribe();

    // Hydrate newly connected window with session replay history
    for ev in snapshot {
        if let Ok(line) = encode_ndjson(&ev)
            && write_half.write_all(line.as_bytes()).await.is_err()
        {
            return Ok(());
        }
    }

    let write_task = tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            if let Ok(line) = encode_ndjson(&ev)
                && write_half.write_all(line.as_bytes()).await.is_err()
            {
                break;
            }
        }
    });

    let mut lines = BufReader::new(read_half).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if let Ok(cmd) = decode_ndjson::<ControlCommand>(&line) {
            bus.apply_control(cmd);
        }
    }

    write_task.abort();
    Ok(())
}

/// Connects to an active Chamfer session Unix Domain Socket as a remote/pop-out window client.
pub async fn connect_ipc_client(
    socket_path: &Path,
) -> Result<(
    tokio::sync::mpsc::Receiver<SessionEvent>,
    tokio::sync::mpsc::Sender<ControlCommand>,
)> {
    let stream = UnixStream::connect(socket_path)
        .await
        .with_context(|| format!("failed connecting to IPC socket {}", socket_path.display()))?;
    let (read_half, mut write_half) = stream.into_split();

    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel(1024);
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<ControlCommand>(128);

    tokio::spawn(async move {
        let mut lines = BufReader::new(read_half).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Ok(ev) = decode_ndjson::<SessionEvent>(&line)
                && ev_tx.send(ev).await.is_err()
            {
                break;
            }
        }
    });

    tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            if let Ok(line) = encode_ndjson(&cmd)
                && write_half.write_all(line.as_bytes()).await.is_err()
            {
                break;
            }
        }
    });

    Ok((ev_rx, cmd_tx))
}
