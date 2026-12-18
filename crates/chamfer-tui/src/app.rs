use crate::launcher::spawn_popout_os_window;
use crate::layout::{WindowLayoutMode, compute_window_rects};
use anyhow::Result;
use chamfer_core::{
    AgentStage, ControlCommand, SessionEvent, TokenBreakdown, TokenUsage, VerificationSummary,
};
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Wrap},
};
use std::io;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct AgentPaneState {
    pub agent_id: String,
    pub role: String,
    pub model: String,
    pub worktree_path: String,
    pub branch: String,
    pub stage: AgentStage,
    pub token_budget: u32,
    pub preflight: TokenBreakdown,
    pub usage: TokenUsage,
    pub thinking_stream: String,
    pub content_stream: String,
    pub unified_diff: String,
    pub files_changed: Vec<String>,
    pub last_request_wire: String,
    pub last_response_wire: String,
    pub verification: Option<VerificationSummary>,
    pub scroll_offset: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ActiveModal {
    #[default]
    None,
    WireInspector,
    DreamJournal,
    SteerPrompt(String),
}

pub struct MultiWindowApp {
    pub session_id: String,
    pub topology: String,
    pub panes: Vec<AgentPaneState>,
    pub focused_idx: usize,
    pub layout_mode: WindowLayoutMode,
    pub modal: ActiveModal,
    pub dream_logs: Vec<String>,
    pub status_toast: String,
    pub filter_agent: Option<String>,
    pub socket_path: Option<PathBuf>,
    pub should_quit: bool,
}

impl MultiWindowApp {
    pub fn new(filter_agent: Option<String>, socket_path: Option<PathBuf>) -> Self {
        Self {
            session_id: "initializing".into(),
            topology: "single".into(),
            panes: Vec::new(),
            focused_idx: 0,
            layout_mode: WindowLayoutMode::BspGrid,
            modal: ActiveModal::None,
            dream_logs: Vec::new(),
            status_toast: "Press [l] layout, [z] zoom, [i] raw wire I/O, [d] dream log, [w] pop-out OS window, [a] approve, [q] quit".into(),
            filter_agent,
            socket_path,
            should_quit: false,
        }
    }

    pub fn ingest_event(&mut self, ev: SessionEvent) {
        match ev {
            SessionEvent::SessionStarted {
                session_id,
                topology,
                ..
            } => {
                self.session_id = session_id;
                self.topology = topology;
            }
            SessionEvent::AgentSpawned {
                agent_id,
                role,
                model,
                worktree_path,
                branch,
                token_budget,
            } => {
                if let Some(ref only) = self.filter_agent
                    && &agent_id != only
                {
                    return;
                }
                if !self.panes.iter().any(|p| p.agent_id == agent_id) {
                    self.panes.push(AgentPaneState {
                        agent_id,
                        role,
                        model,
                        worktree_path,
                        branch,
                        stage: AgentStage::Idle,
                        token_budget,
                        preflight: TokenBreakdown::default(),
                        usage: TokenUsage::default(),
                        thinking_stream: String::new(),
                        content_stream: String::new(),
                        unified_diff: String::new(),
                        files_changed: Vec::new(),
                        last_request_wire: String::new(),
                        last_response_wire: String::new(),
                        verification: None,
                        scroll_offset: 0,
                    });
                }
            }
            SessionEvent::AgentStageChanged { agent_id, stage } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.stage = stage;
                }
            }
            SessionEvent::PreFlightMetered {
                agent_id,
                breakdown,
                ..
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.preflight = breakdown;
                }
            }
            SessionEvent::StreamThinking { agent_id, delta } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.thinking_stream.push_str(&delta);
                }
            }
            SessionEvent::StreamContent { agent_id, delta } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.content_stream.push_str(&delta);
                }
            }
            SessionEvent::WireExchangeRecorded {
                agent_id,
                request_preview,
                response_preview,
                usage,
                ..
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.last_request_wire = request_preview;
                    p.last_response_wire = response_preview;
                    p.usage.accumulate(&usage);
                }
            }
            SessionEvent::PatchUpdated {
                agent_id,
                files_changed,
                unified_diff,
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.files_changed = files_changed;
                    p.unified_diff = unified_diff;
                }
            }
            SessionEvent::VerificationUpdated { agent_id, summary } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.verification = Some(summary);
                }
            }
            SessionEvent::AgentFinished {
                agent_id,
                cumulative_usage,
                message,
                ..
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.usage = cumulative_usage;
                }
                self.status_toast = format!("Agent '{agent_id}' finished: {message}");
            }
            SessionEvent::SwarmCombined {
                integration_branch,
                tier_used,
                conflicts_remaining,
                ..
            } => {
                self.status_toast = format!(
                    "Swarm combined on '{integration_branch}' via {tier_used} ({conflicts_remaining} conflicts)"
                );
            }
            SessionEvent::DreamEntryCreated {
                journal_id,
                pass_name,
                summary,
                token_delta_est,
            } => {
                self.dream_logs.push(format!(
                    "[{journal_id}] ({pass_name}) delta={token_delta_est} tok: {summary}"
                ));
            }
        }
    }

    fn pane_mut(&mut self, agent_id: &str) -> Option<&mut AgentPaneState> {
        self.panes.iter_mut().find(|p| p.agent_id == agent_id)
    }

    pub fn cumulative_session_usage(&self) -> TokenUsage {
        let mut total = TokenUsage::default();
        for p in &self.panes {
            total.accumulate(&p.usage);
        }
        total
    }

    pub fn render(&self, frame: &mut Frame<'_>) {
        let outer = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2),
                Constraint::Min(8),
                Constraint::Length(1),
            ])
            .split(frame.area());

        self.render_top_bar(frame, outer[0]);
        self.render_agent_windows(frame, outer[1]);
        self.render_bottom_bar(frame, outer[2]);

        match &self.modal {
            ActiveModal::None => {}
            ActiveModal::WireInspector => self.render_wire_inspector_modal(frame),
            ActiveModal::DreamJournal => self.render_dream_modal(frame),
            ActiveModal::SteerPrompt(buf) => self.render_steer_modal(frame, buf),
        }
    }

    fn render_top_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let tot = self.cumulative_session_usage();
        let line1 = Line::from(vec![
            Span::styled(
                " CHAMFER ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " Session: {} ({}) | Layout: {} | Windows: {} ",
                self.session_id,
                self.topology,
                self.layout_mode.label(),
                self.panes.len()
            )),
        ]);
        let line2 = Line::from(vec![
            Span::styled(
                " TOKENS ",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                "In: {} ({} cached) | Out: {} code / {} think | Yield: {:.1}% | Cost: ${:.5} (${:.5} cloud ref)",
                tot.input_tokens,
                tot.cached_input_tokens,
                tot.code_output_tokens,
                tot.reasoning_tokens,
                tot.code_yield_pct(),
                tot.cost_usd,
                tot.cloud_equiv_usd
            )),
        ]);
        frame.render_widget(Paragraph::new(vec![line1, line2]), area);
    }

    fn render_agent_windows(&self, frame: &mut Frame<'_>, area: Rect) {
        if self.panes.is_empty() {
            let block = Block::default()
                .title(" Waiting for Chamfer Agents... ")
                .borders(Borders::ALL);
            frame.render_widget(block, area);
            return;
        }

        let allocations =
            compute_window_rects(area, self.panes.len(), self.focused_idx, self.layout_mode);

        for (idx, rect) in allocations {
            let pane = &self.panes[idx];
            let is_focused = idx == self.focused_idx;
            let border_color = match &pane.stage {
                AgentStage::Succeeded => Color::Green,
                AgentStage::Failed { .. } => Color::Red,
                AgentStage::Paused | AgentStage::AwaitingBudgetApproval => Color::Yellow,
                _ if is_focused => Color::Cyan,
                _ => Color::DarkGray,
            };

            let title = format!(
                " [{}] {} ({}) [{}] | {} in / {} out ({:.1} tok/s) | ${:.4} ",
                idx + 1,
                pane.agent_id,
                pane.model,
                pane.stage,
                pane.usage.input_tokens,
                pane.usage.total_output_tokens(),
                pane.usage.generation_tok_per_sec(),
                pane.usage.cost_usd
            );

            let ver_badge = match &pane.verification {
                Some(v) => format!(
                    " Sandbox: {} | AST: {} | UTs: {} pass / {} fail | Dir: {} ",
                    v.sandbox_backend,
                    if v.syntax_ok { "OK" } else { "ERR" },
                    v.tests_passed,
                    v.tests_failed,
                    pane.worktree_path
                ),
                None => format!(" Branch: {} | Dir: {} ", pane.branch, pane.worktree_path),
            };

            let block = Block::default()
                .title(title)
                .title_bottom(ver_badge)
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color));

            let inner = block.inner(rect);
            frame.render_widget(block, rect);

            if inner.height < 2 {
                continue;
            }
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(1)])
                .split(inner);

            let meter = Paragraph::new(pane.preflight.format_compact_bar())
                .style(Style::default().fg(Color::DarkGray));
            frame.render_widget(meter, chunks[0]);

            let body_source = if !pane.unified_diff.is_empty() {
                &pane.unified_diff
            } else if !pane.content_stream.is_empty() {
                &pane.content_stream
            } else {
                &pane.thinking_stream
            };

            let styled_lines: Vec<Line<'_>> = body_source
                .lines()
                .map(|l| {
                    if l.starts_with('+') && !l.starts_with("+++") {
                        Line::styled(l.to_string(), Style::default().fg(Color::Green))
                    } else if l.starts_with('-') && !l.starts_with("---") {
                        Line::styled(l.to_string(), Style::default().fg(Color::Red))
                    } else if l.starts_with("@@")
                        || l.starts_with("<<<<<<<")
                        || l.starts_with("=======")
                        || l.starts_with(">>>>>>>")
                    {
                        Line::styled(l.to_string(), Style::default().fg(Color::Cyan))
                    } else {
                        Line::raw(l.to_string())
                    }
                })
                .collect();

            let body = Paragraph::new(styled_lines)
                .scroll((pane.scroll_offset, 0))
                .wrap(Wrap { trim: false });
            frame.render_widget(body, chunks[1]);
        }
    }

    fn render_bottom_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let bar = Paragraph::new(format!(" {}", self.status_toast))
            .style(Style::default().fg(Color::Black).bg(Color::White));
        frame.render_widget(bar, area);
    }

    fn render_wire_inspector_modal(&self, frame: &mut Frame<'_>) {
        let popup = centered_rect(90, 84, frame.area());
        frame.render_widget(Clear, popup);
        let Some(pane) = self.panes.get(self.focused_idx) else {
            return;
        };
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(popup);

        let left = Paragraph::new(pane.last_request_wire.as_str())
            .block(
                Block::default()
                    .title(format!(" Verbatim HTTP Request Wire ({}) ", pane.agent_id))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Yellow)),
            )
            .wrap(Wrap { trim: false });

        let right = Paragraph::new(pane.last_response_wire.as_str())
            .block(
                Block::default()
                    .title(" Verbatim Streamed Response Wire ([i] close) ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Green)),
            )
            .wrap(Wrap { trim: false });

        frame.render_widget(left, cols[0]);
        frame.render_widget(right, cols[1]);
    }

    fn render_dream_modal(&self, frame: &mut Frame<'_>) {
        let popup = centered_rect(80, 70, frame.area());
        frame.render_widget(Clear, popup);
        let text = if self.dream_logs.is_empty() {
            "No Dream consolidation events recorded in this session yet.\nRun `chamfer dream run` or `chamfer-dreamd` to consolidate episodic traces offline.".to_string()
        } else {
            self.dream_logs.join("\n")
        };
        let widget = Paragraph::new(text)
            .block(
                Block::default()
                    .title(" Chamfer Dream Journal & Self-Improvement Provenance ([d] close) ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Magenta)),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, popup);
    }

    fn render_steer_modal(&self, frame: &mut Frame<'_>, buf: &str) {
        let popup = centered_rect(70, 20, frame.area());
        frame.render_widget(Clear, popup);
        let widget = Paragraph::new(format!("> {buf}_")).block(
            Block::default()
                .title(" Reject & Steer Agent ([Enter] send, [Esc] cancel) ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan)),
        );
        frame.render_widget(widget, popup);
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

/// Runs the interactive 60fps multi-window terminal event loop connected to `event_rx` & `control_tx`.
pub async fn run_interactive_tui(
    mut app: MultiWindowApp,
    mut event_rx: mpsc::Receiver<SessionEvent>,
    control_tx: mpsc::Sender<ControlCommand>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let loop_res: Result<()> = async {
        while !app.should_quit {
            while let Ok(ev) = event_rx.try_recv() {
                app.ingest_event(ev);
            }

            terminal.draw(|f| app.render(f))?;

            if event::poll(Duration::from_millis(33))?
                && let Event::Key(key) = event::read()?
                && key.kind == KeyEventKind::Press
            {
                handle_keypress(&mut app, key.code, &control_tx).await;
            }
        }
        Ok(())
    }
    .await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    loop_res
}

async fn handle_keypress(
    app: &mut MultiWindowApp,
    code: KeyCode,
    control_tx: &mpsc::Sender<ControlCommand>,
) {
    if let ActiveModal::SteerPrompt(ref mut buf) = app.modal {
        match code {
            KeyCode::Esc => app.modal = ActiveModal::None,
            KeyCode::Enter => {
                let note = buf.clone();
                app.modal = ActiveModal::None;
                if let Some(pane) = app.panes.get(app.focused_idx) {
                    let _ = control_tx
                        .send(ControlCommand::RejectAndSteer {
                            agent_id: pane.agent_id.clone(),
                            note,
                        })
                        .await;
                }
            }
            KeyCode::Backspace => {
                buf.pop();
            }
            KeyCode::Char(c) => buf.push(c),
            _ => {}
        }
        return;
    }

    match code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Esc => {
            if app.modal != ActiveModal::None {
                app.modal = ActiveModal::None;
            } else {
                app.should_quit = true;
            }
        }
        KeyCode::Tab => {
            if !app.panes.is_empty() {
                app.focused_idx = (app.focused_idx + 1) % app.panes.len();
            }
        }
        KeyCode::BackTab => {
            if !app.panes.is_empty() {
                app.focused_idx = (app.focused_idx + app.panes.len() - 1) % app.panes.len();
            }
        }
        KeyCode::Char(d @ '1'..='9') => {
            let idx = (d as usize) - ('1' as usize);
            if idx < app.panes.len() {
                app.focused_idx = idx;
            }
        }
        KeyCode::Char('l') => {
            app.layout_mode = app.layout_mode.next();
        }
        KeyCode::Char('z') => {
            app.layout_mode = if app.layout_mode == WindowLayoutMode::Zoomed {
                WindowLayoutMode::BspGrid
            } else {
                WindowLayoutMode::Zoomed
            };
        }
        KeyCode::Char('i') => {
            app.modal = if app.modal == ActiveModal::WireInspector {
                ActiveModal::None
            } else {
                ActiveModal::WireInspector
            };
        }
        KeyCode::Char('d') => {
            app.modal = if app.modal == ActiveModal::DreamJournal {
                ActiveModal::None
            } else {
                ActiveModal::DreamJournal
            };
        }
        KeyCode::Char('r') => {
            app.modal = ActiveModal::SteerPrompt(String::new());
        }
        KeyCode::Char(' ') => {
            if let Some(pane) = app.panes.get(app.focused_idx) {
                let cmd = if pane.stage == AgentStage::Paused {
                    ControlCommand::ResumeAgent {
                        agent_id: pane.agent_id.clone(),
                    }
                } else {
                    ControlCommand::PauseAgent {
                        agent_id: pane.agent_id.clone(),
                    }
                };
                let _ = control_tx.send(cmd).await;
            }
        }
        KeyCode::Char('a') => {
            if let Some(pane) = app.panes.get(app.focused_idx) {
                let _ = control_tx
                    .send(ControlCommand::ApproveAgent {
                        agent_id: pane.agent_id.clone(),
                    })
                    .await;
                app.status_toast = format!("Sent Approve signal to '{}'", pane.agent_id);
            }
        }
        KeyCode::Char('w') => {
            if let (Some(sock), Some(pane)) = (&app.socket_path, app.panes.get(app.focused_idx)) {
                match spawn_popout_os_window(sock, &pane.agent_id) {
                    Ok(msg) => app.status_toast = msg,
                    Err(e) => app.status_toast = format!("Pop-out error: {e}"),
                }
            } else {
                app.status_toast = "No active IPC socket for OS pop-out window".into();
            }
        }
        KeyCode::Down | KeyCode::Char('j') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.scroll_offset = pane.scroll_offset.saturating_add(3);
            }
        }
        KeyCode::Up | KeyCode::Char('k') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.scroll_offset = pane.scroll_offset.saturating_sub(3);
            }
        }
        _ => {}
    }
}
