use crate::launcher::spawn_popout_os_window;
use crate::layout::{WindowLayoutMode, compute_window_rects};
use anyhow::Result;
use chamfer_core::{
    AgentStage, ControlCommand, ModelPickerItem, SessionEvent, TokenBreakdown, TokenUsage,
    VerificationSummary,
};
use crossterm::{
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
        KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    },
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
use std::cell::RefCell;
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
    ModelPicker {
        items: Vec<ModelPickerItem>,
        selected_idx: usize,
    },
}

#[derive(Debug, Clone, Default)]
pub struct HitRegions {
    pub pane_rects: Vec<(usize, Rect)>,
    pub prompt_rect: Option<Rect>,
    pub new_task_btn: Option<Rect>,
    pub model_btn: Option<Rect>,
    pub modal_rect: Option<Rect>,
}

fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    col >= r.x
        && col < r.x.saturating_add(r.width)
        && row >= r.y
        && row < r.y.saturating_add(r.height)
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
    pub interactive_mode: bool,
    pub input_focused: bool,
    pub prompt_buffer: String,
    pub repo_label: String,
    pub active_model_label: String,
    pub auto_apply: bool,
    pub focus_next_spawned: bool,
    pub hit_regions: RefCell<HitRegions>,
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
            status_toast: "Press [l] layout, [z] zoom, [i] raw wire I/O, [d] dream log, [w] pop-out OS window, [a] apply/approve, [q] quit".into(),
            filter_agent,
            socket_path,
            should_quit: false,
            interactive_mode: false,
            input_focused: false,
            prompt_buffer: String::new(),
            repo_label: String::new(),
            active_model_label: String::new(),
            auto_apply: false,
            focus_next_spawned: false,
            hit_regions: RefCell::new(HitRegions::default()),
        }
    }

    pub fn new_interactive(
        repo_label: String,
        active_model_label: String,
        auto_apply: bool,
        socket_path: Option<PathBuf>,
    ) -> Self {
        Self {
            session_id: "interactive".into(),
            topology: "workspace".into(),
            panes: Vec::new(),
            focused_idx: 0,
            layout_mode: WindowLayoutMode::BspGrid,
            modal: ActiveModal::None,
            dream_logs: Vec::new(),
            status_toast: "Click any window (or Tab) to target it | [+ New Task] or Ctrl+N opens a new window | /model picks model".into(),
            filter_agent: None,
            socket_path,
            should_quit: false,
            interactive_mode: true,
            input_focused: true,
            prompt_buffer: String::new(),
            repo_label,
            active_model_label,
            auto_apply,
            focus_next_spawned: false,
            hit_regions: RefCell::new(HitRegions::default()),
        }
    }

    pub fn focused_target_agent_id(&self) -> Option<String> {
        self.panes.get(self.focused_idx).map(|p| p.agent_id.clone())
    }

    pub fn ingest_event(&mut self, ev: SessionEvent) {
        match ev {
            SessionEvent::SessionStarted {
                session_id,
                topology,
                repo_root,
            } => {
                self.session_id = session_id;
                self.topology = topology;
                if self.repo_label.is_empty() {
                    self.repo_label = repo_root;
                }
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
                if let Some(existing) = self.pane_mut(&agent_id) {
                    existing.model = model;
                    existing.worktree_path = worktree_path;
                    existing.branch = branch;
                    existing.unified_diff.clear();
                    if !existing.content_stream.is_empty() {
                        existing
                            .content_stream
                            .push_str("\n\n─── Follow-up Turn ───\n");
                    }
                    existing.scroll_offset = 0;
                } else {
                    let is_manual = role.contains("Manual");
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
                    // Keep `coordinator` focused when it dispatches background workers so the user can push
                    // multiple tasks cleanly; auto-focus when opening the initial pane or a manual `+ New Task` window!
                    if self.interactive_mode
                        && (self.panes.len() == 1 || self.focus_next_spawned || is_manual)
                    {
                        self.focused_idx = self.panes.len() - 1;
                        self.focus_next_spawned = false;
                    }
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
            SessionEvent::StatusMessage { message } => {
                self.status_toast = message;
            }
            SessionEvent::WorkspaceConfigUpdated { model, auto_apply } => {
                self.active_model_label = model.clone();
                self.auto_apply = auto_apply;
                if let Some(main_pane) = self.pane_mut("main") {
                    main_pane.model = model;
                }
            }
            SessionEvent::ModelsCatalogLoaded {
                items,
                active_model,
            } => {
                self.active_model_label = active_model.clone();
                let selected_idx = items
                    .iter()
                    .position(|it| it.spec == active_model)
                    .unwrap_or(0);
                self.modal = ActiveModal::ModelPicker {
                    items,
                    selected_idx,
                };
                self.status_toast =
                    "Model Picker: [Up/Down or j/k] select model, [Enter] switch, [Esc] cancel"
                        .into();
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
        if self.interactive_mode {
            let outer = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(2),
                    Constraint::Min(8),
                    Constraint::Length(3),
                    Constraint::Length(1),
                ])
                .split(frame.area());

            self.render_top_bar(frame, outer[0]);
            self.render_agent_windows(frame, outer[1]);
            self.render_prompt_bar(frame, outer[2]);
            self.render_bottom_bar(frame, outer[3]);
        } else {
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
        }

        match &self.modal {
            ActiveModal::None => {}
            ActiveModal::WireInspector => self.render_wire_inspector_modal(frame),
            ActiveModal::DreamJournal => self.render_dream_modal(frame),
            ActiveModal::SteerPrompt(buf) => self.render_steer_modal(frame, buf),
            ActiveModal::ModelPicker {
                items,
                selected_idx,
            } => self.render_model_picker_modal(frame, items, *selected_idx),
        }
    }

    fn render_top_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let tot = self.cumulative_session_usage();
        let mut spans = vec![
            Span::styled(
                " CHAMFER ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " {} | Layout: {} | Win: {} ",
                self.session_id,
                self.layout_mode.label(),
                self.panes.len()
            )),
        ];

        let mut new_btn_rect = None;
        let mut model_btn_rect = None;
        if self.interactive_mode {
            let cur_x: u16 = area.x
                + spans
                    .iter()
                    .map(|s| s.content.chars().count() as u16)
                    .sum::<u16>();
            let new_label = " [ + New Task ] ";
            let new_w = new_label.chars().count() as u16;
            new_btn_rect = Some(Rect::new(cur_x, area.y, new_w, 1));
            spans.push(Span::styled(
                new_label,
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(" "));

            let model_x = cur_x + new_w + 1;
            let model_label = format!(" [ Model: {} ] ", self.active_model_label);
            let model_w = model_label.chars().count() as u16;
            model_btn_rect = Some(Rect::new(model_x, area.y, model_w, 1));
            spans.push(Span::styled(
                model_label,
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(format!(
                " | Auto-Apply: {} | Repo: {}",
                if self.auto_apply { "ON" } else { "OFF" },
                self.repo_label
            )));
        }
        {
            let mut hr = self.hit_regions.borrow_mut();
            hr.new_task_btn = new_btn_rect;
            hr.model_btn = model_btn_rect;
        }
        let line1 = Line::from(spans);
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
            if self.interactive_mode {
                let welcome = vec![
                    Line::raw(""),
                    Line::styled(
                        "  Chamfer Multi-Window Interactive Workspace (No tmux Required)",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Line::raw(format!("  Working Folder : {}", self.repo_label)),
                    Line::raw(format!("  Active Model   : {}", self.active_model_label)),
                    Line::raw(format!(
                        "  Auto-Apply     : {} (verified patches write to your folder automatically; or press [a] on any window)",
                        if self.auto_apply { "ON" } else { "OFF" }
                    )),
                    Line::raw(""),
                    Line::styled(
                        "  Interactive Prompt Commands (type in the box below and press [Enter]):",
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Line::raw(
                        "    <any coding task>          Spawn a sandboxed Git-worktree agent window (launch several in parallel!)",
                    ),
                    Line::raw(
                        "    What does this repo do?    Ask questions about this folder (or /ask <question> — reads local files directly)",
                    ),
                    Line::raw(
                        "    Refactor @src/lib.rs ...   Pin specific target files inline with @path",
                    ),
                    Line::raw(
                        "    /race <task>               Race multiple models side-by-side in parallel tiled windows",
                    ),
                    Line::raw(
                        "    /model                     Open live interactive Model Picker (queries local Ollama API & cloud keys!)",
                    ),
                    Line::raw(
                        "    /model <spec>              Or switch directly (e.g. /model ollama/qwen3.5:4b)",
                    ),
                    Line::raw(
                        "    /apply                     Apply focused window's worktree diff onto your working folder",
                    ),
                    Line::raw(
                        "    /autoapply                 Toggle automatic apply on verified pass",
                    ),
                    Line::raw(
                        "    /dream                     Run offline NREM Dream rule consolidation in background",
                    ),
                    Line::raw("    /quit                      Exit Chamfer"),
                    Line::raw(""),
                    Line::styled(
                        "  Window Manager Keys (press [Esc] when typing to use single-key shortcuts, [Enter] or [n] to type again):",
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Line::raw(
                        "    [Tab / 1-9] Focus Window  | [l] BSP / Columns / Stack  | [z] Zoom Focused Window | [j / k] Scroll Diff",
                    ),
                    Line::raw(
                        "    [w] Pop Out Native OS Terminal Window  | [a] Apply Window Patch  | [i] Raw HTTP Wire I/O  | [d] Dream Log  | [q] Quit",
                    ),
                ];
                let block = Paragraph::new(welcome)
                    .block(
                        Block::default()
                            .title(" Chamfer Interactive Workspace ")
                            .borders(Borders::ALL)
                            .border_style(Style::default().fg(Color::DarkGray)),
                    )
                    .wrap(Wrap { trim: false });
                frame.render_widget(block, area);
            } else {
                let block = Block::default()
                    .title(" Waiting for Chamfer Agents... ")
                    .borders(Borders::ALL);
                frame.render_widget(block, area);
            }
            return;
        }

        let allocations =
            compute_window_rects(area, self.panes.len(), self.focused_idx, self.layout_mode);
        self.hit_regions.borrow_mut().pane_rects = allocations.clone();

        for (idx, rect) in allocations {
            let pane = &self.panes[idx];
            let is_focused = idx == self.focused_idx;
            let border_color = if is_focused {
                Color::Cyan
            } else {
                match &pane.stage {
                    AgentStage::Succeeded => Color::Green,
                    AgentStage::Failed { .. } => Color::Red,
                    AgentStage::Paused | AgentStage::AwaitingBudgetApproval => Color::Yellow,
                    _ => Color::DarkGray,
                }
            };

            let target_tag = if is_focused && self.interactive_mode {
                "▶ TARGET "
            } else {
                ""
            };
            let title = format!(
                " {target_tag}[{}] {} ({} · {}) [{}] | {} in / {} out ",
                idx + 1,
                pane.agent_id,
                pane.role,
                pane.model,
                pane.stage,
                pane.usage.input_tokens,
                pane.usage.total_output_tokens(),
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

            let styled_lines: Vec<Line<'_>> = if body_source.is_empty() {
                match &pane.stage {
                    AgentStage::Localizing | AgentStage::Slicing => vec![
                        Line::raw(""),
                        Line::styled(
                            "  Indexing local workspace files & ranking AST symbol slices...",
                            Style::default().fg(Color::Yellow),
                        ),
                    ],
                    AgentStage::Generating | AgentStage::Repairing { .. } => vec![
                        Line::raw(""),
                        Line::styled(
                            format!(
                                "  Waiting for '{}' first token (prefilling ~{} workspace tokens)...",
                                pane.model,
                                pane.preflight.total_estimated_input()
                            ),
                            Style::default().fg(Color::Cyan),
                        ),
                        Line::styled(
                            "  Tip: first cold request loads model weights into Ollama RAM; type `/model` to switch to fast `ollama/qwen3.5:4b`.",
                            Style::default().fg(Color::DarkGray),
                        ),
                    ],
                    AgentStage::Idle => vec![
                        Line::raw(""),
                        Line::styled(
                            if pane.agent_id == "main" {
                                "  Main Agent Window — talk directly to `main` for repository questions, code edits, and iterative follow-ups.\n  • When a task splits cleanly into parallel independent files/modules (or via `/swarm <goal>`), `main` automatically spins up `subagent-1`, `subagent-2`, ... windows and coordinates/merges their Git worktrees back via 3-Tier AST merge.\n  • Click any subagent or task window with your mouse (or press Tab / 1-9) to steer or enter data directly into it.\n  • Click `[ + New Task ]` in the top bar (or press Ctrl+N / `/new`) to manually open an independent task window.\n  • Click `[ Model: ... ]` (or type `/model` or `/vllm <hf-model>`) to switch Ollama, Cloud, or auto-start Apple Silicon `vllm-mlx` (`/vllm stop` to turn off)."
                            } else {
                                "  Idle Task Window — click this window to select it, then type instructions in the Prompt Bar below."
                            },
                            Style::default().fg(Color::DarkGray),
                        ),
                    ],
                    _ => Vec::new(),
                }
            } else {
                body_source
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
                    .collect()
            };

            let body = Paragraph::new(styled_lines)
                .scroll((pane.scroll_offset, 0))
                .wrap(Wrap { trim: false });
            frame.render_widget(body, chunks[1]);
        }
    }

    fn render_prompt_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        self.hit_regions.borrow_mut().prompt_rect = Some(area);
        let target_desc = match self.panes.get(self.focused_idx) {
            Some(p) if p.agent_id == "main" => {
                "main (Main Agent — executes directly; spins up & coordinates subagents when parallel)".to_string()
            }
            Some(p) => format!("{} (Direct input to this window)", p.agent_id),
            None => "main".to_string(),
        };

        let (border_color, title, content) = if self.input_focused {
            (
                Color::Cyan,
                format!(
                    " Prompt → [{target_desc}] ([Enter] send | [Click window/Tab] switch target | [Ctrl+N] +New Task | [/model] model | [Esc] keys) "
                ),
                format!(" > {}█", self.prompt_buffer),
            )
        } else {
            (
                Color::DarkGray,
                format!(
                    " Prompt → [{target_desc}] (Click here or press [Enter] to type — window keys active: [n] +New | [m] Model | [w] Pop-Out | [a] Apply | [i] Wire | [q] Quit) "
                ),
                if self.prompt_buffer.is_empty() {
                    format!(
                        " > (click any window to select target, or press [Enter] to send to {})",
                        self.focused_target_agent_id()
                            .unwrap_or_else(|| "workspace".into())
                    )
                } else {
                    format!(" > {}", self.prompt_buffer)
                },
            )
        };
        let widget = Paragraph::new(content).block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color)),
        );
        frame.render_widget(widget, area);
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

    fn render_model_picker_modal(
        &self,
        frame: &mut Frame<'_>,
        items: &[ModelPickerItem],
        selected_idx: usize,
    ) {
        let popup = centered_rect(78, 68, frame.area());
        self.hit_regions.borrow_mut().modal_rect = Some(popup);
        frame.render_widget(Clear, popup);

        let mut lines = vec![
            Line::styled(
                " Use [↑/↓] or [j/k] to highlight a model, [Enter] to activate, [Esc] to close:",
                Style::default().fg(Color::DarkGray),
            ),
            Line::raw(""),
        ];

        if items.is_empty() {
            lines.push(Line::raw(
                "   (No models discovered — ensure `ollama serve` is running or a cloud key is configured)",
            ));
        } else {
            for (idx, it) in items.iter().enumerate() {
                let is_sel = idx == selected_idx;
                let is_active = it.spec == self.active_model_label;
                let cursor = if is_sel { " ▶ " } else { "   " };
                let active_badge = if is_active { " ● ACTIVE" } else { "" };
                let style = if is_sel {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else if is_active {
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::White)
                };
                lines.push(Line::styled(
                    format!("{cursor}{:<38} | {}{active_badge}", it.spec, it.detail),
                    style,
                ));
            }
        }

        let scroll_top = selected_idx.saturating_sub(10) as u16;
        let widget = Paragraph::new(lines)
            .scroll((scroll_top, 0))
            .block(
                Block::default()
                    .title(" Select Active Model / Cascade (Live Ollama API + Cloud Profiles) ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan)),
            )
            .wrap(Wrap { trim: false });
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
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let loop_res: Result<()> = async {
        while !app.should_quit {
            while let Ok(ev) = event_rx.try_recv() {
                app.ingest_event(ev);
            }

            terminal.draw(|f| app.render(f))?;

            if event::poll(Duration::from_millis(33))? {
                match event::read()? {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        handle_keypress(&mut app, key, &control_tx).await;
                    }
                    Event::Mouse(mouse) => {
                        handle_mouse(&mut app, mouse, &control_tx).await;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
    .await;

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )?;
    terminal.show_cursor()?;
    loop_res
}

async fn handle_keypress(
    app: &mut MultiWindowApp,
    key: KeyEvent,
    control_tx: &mpsc::Sender<ControlCommand>,
) {
    let code = key.code;
    if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(code, KeyCode::Char('c')) {
        app.should_quit = true;
        return;
    }
    if app.interactive_mode
        && key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(code, KeyCode::Char('n'))
    {
        app.input_focused = true;
        app.focus_next_spawned = true;
        let _ = control_tx
            .send(ControlCommand::CreateTaskWindow { label: None })
            .await;
        return;
    }

    if let ActiveModal::ModelPicker {
        ref items,
        ref mut selected_idx,
    } = app.modal
    {
        match code {
            KeyCode::Esc | KeyCode::Char('q') => {
                app.modal = ActiveModal::None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if !items.is_empty() {
                    *selected_idx = if *selected_idx == 0 {
                        items.len() - 1
                    } else {
                        *selected_idx - 1
                    };
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !items.is_empty() {
                    *selected_idx = (*selected_idx + 1) % items.len();
                }
            }
            KeyCode::Enter => {
                if let Some(chosen) = items.get(*selected_idx).cloned() {
                    app.modal = ActiveModal::None;
                    if app.interactive_mode {
                        app.input_focused = true;
                    }
                    let _ = control_tx
                        .send(ControlCommand::SubmitTask {
                            prompt: format!("/model {}", chosen.spec),
                            target_agent_id: None,
                        })
                        .await;
                } else {
                    app.modal = ActiveModal::None;
                }
            }
            _ => {}
        }
        return;
    }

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

    if app.interactive_mode && app.input_focused && app.modal == ActiveModal::None {
        match code {
            KeyCode::Esc => {
                app.input_focused = false;
                app.status_toast = "Window keys active: [Enter/n] new task, [Tab/1-9] focus, [l] layout, [z] zoom, [w] pop-out OS window, [a] apply, [i] wire, [d] dream, [q] quit".into();
            }
            KeyCode::Enter => {
                let submitted = app.prompt_buffer.trim().to_string();
                app.prompt_buffer.clear();
                if submitted.is_empty() {
                    return;
                }
                if matches!(submitted.as_str(), "/quit" | "/exit" | "/q") {
                    app.should_quit = true;
                    return;
                }
                if matches!(submitted.as_str(), "/model" | "/models" | "/vllm") {
                    app.status_toast =
                        "Querying live Ollama, vLLM-MLX (cached & recommended), and Cloud models..."
                            .into();
                    let _ = control_tx.send(ControlCommand::RequestModelsList).await;
                    return;
                }
                if submitted == "/new" {
                    app.focus_next_spawned = true;
                    let _ = control_tx
                        .send(ControlCommand::CreateTaskWindow { label: None })
                        .await;
                    app.input_focused = true;
                    return;
                }
                if submitted.starts_with("/new ") {
                    app.focus_next_spawned = true;
                }
                let keep_input_focus = submitted.starts_with("/model")
                    || submitted.starts_with("/vllm")
                    || submitted.starts_with("/autoapply")
                    || submitted.starts_with("/apply")
                    || submitted.starts_with("/dream")
                    || submitted.starts_with("/new ");
                let target_agent_id = app.focused_target_agent_id();
                let _ = control_tx
                    .send(ControlCommand::SubmitTask {
                        prompt: submitted,
                        target_agent_id,
                    })
                    .await;
                if !keep_input_focus {
                    app.input_focused = true;
                }
            }
            KeyCode::Backspace => {
                app.prompt_buffer.pop();
            }
            KeyCode::Tab => {
                if !app.panes.is_empty() {
                    app.focused_idx = (app.focused_idx + 1) % app.panes.len();
                }
            }
            KeyCode::Char(c) => {
                app.prompt_buffer.push(c);
            }
            _ => {}
        }
        return;
    }

    match code {
        KeyCode::Enter if app.interactive_mode && app.modal == ActiveModal::None => {
            app.input_focused = true;
        }
        KeyCode::Char('n') if app.interactive_mode && app.modal == ActiveModal::None => {
            app.input_focused = true;
            app.focus_next_spawned = true;
            let _ = control_tx
                .send(ControlCommand::CreateTaskWindow { label: None })
                .await;
        }
        KeyCode::Char('c') if app.interactive_mode && app.modal == ActiveModal::None => {
            if let Some(pos) = app.panes.iter().position(|p| p.agent_id == "main") {
                app.focused_idx = pos;
                app.input_focused = true;
                app.status_toast =
                    "Selected 'main' (Main Agent) — executes tasks directly and coordinates subagents when needed"
                        .into();
            }
        }
        KeyCode::Char('/') if app.interactive_mode && app.modal == ActiveModal::None => {
            app.input_focused = true;
            if app.prompt_buffer.is_empty() {
                app.prompt_buffer.push('/');
            }
        }
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Esc => {
            if app.modal != ActiveModal::None {
                app.modal = ActiveModal::None;
            } else if app.interactive_mode {
                app.input_focused = true;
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
        KeyCode::Char('m') if app.interactive_mode && app.modal == ActiveModal::None => {
            app.status_toast = "Querying live Ollama API & configured cloud models...".into();
            let _ = control_tx.send(ControlCommand::RequestModelsList).await;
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
                if app.interactive_mode {
                    let _ = control_tx
                        .send(ControlCommand::ApplyAgentWorktree {
                            agent_id: pane.agent_id.clone(),
                        })
                        .await;
                } else {
                    app.status_toast = format!("Sent Approve signal to '{}'", pane.agent_id);
                }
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

pub async fn handle_mouse(
    app: &mut MultiWindowApp,
    mouse: MouseEvent,
    control_tx: &mpsc::Sender<ControlCommand>,
) {
    let col = mouse.column;
    let row = mouse.row;
    let hr = app.hit_regions.borrow().clone();

    if let ActiveModal::ModelPicker {
        ref items,
        ref mut selected_idx,
    } = app.modal
    {
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if !items.is_empty() {
                    *selected_idx = selected_idx.saturating_sub(1);
                }
            }
            MouseEventKind::ScrollDown => {
                if !items.is_empty() {
                    *selected_idx = (*selected_idx + 1).min(items.len() - 1);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(popup) = hr.modal_rect
                    && rect_contains(popup, col, row)
                {
                    if row > popup.y && row < popup.y.saturating_add(popup.height).saturating_sub(1)
                    {
                        let scroll_top = selected_idx.saturating_sub(10) as u16;
                        let line_idx = (row - (popup.y + 1) + scroll_top) as usize;
                        if line_idx >= 2 {
                            let item_idx = line_idx - 2;
                            if let Some(chosen) = items.get(item_idx).cloned() {
                                app.modal = ActiveModal::None;
                                if app.interactive_mode {
                                    app.input_focused = true;
                                }
                                let _ = control_tx
                                    .send(ControlCommand::SubmitTask {
                                        prompt: format!("/model {}", chosen.spec),
                                        target_agent_id: None,
                                    })
                                    .await;
                            }
                        }
                    }
                } else {
                    app.modal = ActiveModal::None;
                }
            }
            _ => {}
        }
        return;
    }

    if matches!(
        app.modal,
        ActiveModal::WireInspector | ActiveModal::DreamJournal
    ) {
        if matches!(mouse.kind, MouseEventKind::Down(MouseButton::Left)) {
            app.modal = ActiveModal::None;
        }
        return;
    }

    if matches!(app.modal, ActiveModal::SteerPrompt(_)) {
        return;
    }

    match mouse.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            if app.interactive_mode
                && hr
                    .new_task_btn
                    .is_some_and(|btn| rect_contains(btn, col, row))
            {
                app.input_focused = true;
                app.focus_next_spawned = true;
                let _ = control_tx
                    .send(ControlCommand::CreateTaskWindow { label: None })
                    .await;
                return;
            }
            if app.interactive_mode && hr.model_btn.is_some_and(|btn| rect_contains(btn, col, row))
            {
                app.status_toast = "Querying live Ollama API & configured cloud models...".into();
                let _ = control_tx.send(ControlCommand::RequestModelsList).await;
                return;
            }
            if app.interactive_mode && hr.prompt_rect.is_some_and(|pr| rect_contains(pr, col, row))
            {
                app.input_focused = true;
                return;
            }
            if let Some((idx, _)) = hr
                .pane_rects
                .iter()
                .find(|(_, r)| rect_contains(*r, col, row))
            {
                app.focused_idx = *idx;
                if app.interactive_mode {
                    app.input_focused = true;
                    if let Some(pane) = app.panes.get(*idx) {
                        app.status_toast = if pane.agent_id == "main" {
                            "Selected [1] main (Main Agent) — executes tasks directly and coordinates subagents when needed".into()
                        } else {
                            format!(
                                "Selected [{}] {} — prompt below now sends directly into '{}'",
                                idx + 1,
                                pane.agent_id,
                                pane.agent_id
                            )
                        };
                    }
                }
            }
        }
        MouseEventKind::ScrollDown => {
            let target_idx = hr
                .pane_rects
                .iter()
                .find(|(_, r)| rect_contains(*r, col, row))
                .map(|(i, _)| *i)
                .unwrap_or(app.focused_idx);
            if let Some(pane) = app.panes.get_mut(target_idx) {
                pane.scroll_offset = pane.scroll_offset.saturating_add(3);
            }
        }
        MouseEventKind::ScrollUp => {
            let target_idx = hr
                .pane_rects
                .iter()
                .find(|(_, r)| rect_contains(*r, col, row))
                .map(|(i, _)| *i)
                .unwrap_or(app.focused_idx);
            if let Some(pane) = app.panes.get_mut(target_idx) {
                pane.scroll_offset = pane.scroll_offset.saturating_sub(3);
            }
        }
        _ => {}
    }
}
