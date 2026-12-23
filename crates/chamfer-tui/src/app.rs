use crate::clipboard::copy_to_system_clipboard;
use crate::editor::{
    AutocompleteState, apply_autocomplete_selection, backspace_at, clamp_char_boundary,
    delete_forward_at, delete_prev_word_at, delete_to_end_at, delete_to_start_at, insert_char_at,
    insert_str_at, next_char_boundary, next_word_boundary, prev_char_boundary, prev_word_boundary,
    recompute_autocomplete,
};
use crate::launcher::spawn_popout_os_window;
use crate::layout::{WindowLayoutMode, compute_window_rects};
use crate::markdown::{count_diff_hunks, render_diff_lines_with_staging, render_markdown_lines};
use crate::theme::ChamferTheme;
use anyhow::Result;
use chamfer_core::{
    AgentStage, ControlCommand, DreamScorecard, ModelPickerItem, SessionEvent, TokenBreakdown,
    TokenUsage, VerificationSummary,
};
use crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
        MouseEventKind,
    },
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, BorderType, Borders, Clear, Paragraph, Scrollbar, ScrollbarOrientation,
        ScrollbarState, Wrap,
    },
};
use std::cell::{Cell, RefCell};
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const BRAILLE_SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaneViewMode {
    #[default]
    Auto,
    Diff,
    Output,
    Thinking,
    Verify,
}

impl PaneViewMode {
    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::Diff,
            Self::Diff => Self::Output,
            Self::Output => Self::Thinking,
            Self::Thinking => Self::Verify,
            Self::Verify => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Diff => "DIFF",
            Self::Output => "OUTPUT",
            Self::Thinking => "THINK",
            Self::Verify => "VERIFY",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SwarmCombineBadge {
    pub tier_used: String,
    pub conflicts_remaining: usize,
    pub tests_passed: u32,
    pub tests_failed: u32,
}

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
    pub follow_tail: bool,
    pub last_max_scroll: Cell<u16>,
    pub applied_to_repo: bool,
    pub view_mode: PaneViewMode,
    pub stage_started_at: Instant,
    pub stream_started_at: Option<Instant>,
    pub streamed_chars_in_turn: usize,
    pub hunk_staged: Vec<bool>,
    pub focused_hunk_idx: usize,
}

impl AgentPaneState {
    pub fn is_busy(&self) -> bool {
        !matches!(
            self.stage,
            AgentStage::Idle | AgentStage::Succeeded | AgentStage::Failed { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ActiveModal {
    #[default]
    None,
    WireInspector,
    DreamJournal,
    HelpCheatsheet,
    SteerPrompt(String),
    ModelPicker {
        items: Vec<ModelPickerItem>,
        filter_query: String,
        selected_idx: usize,
    },
}

#[derive(Debug, Clone, Default)]
pub struct HitRegions {
    pub pane_rects: Vec<(usize, Rect)>,
    pub prompt_rect: Option<Rect>,
    pub new_task_btn: Option<Rect>,
    pub model_btn: Option<Rect>,
    pub auto_apply_btn: Option<Rect>,
    pub mouse_mode_btn: Option<Rect>,
    pub help_btn: Option<Rect>,
    pub modal_rect: Option<Rect>,
    pub modal_left_rect: Option<Rect>,
    pub modal_right_rect: Option<Rect>,
    pub modal_row_to_item: Vec<Option<usize>>,
    pub autocomplete_rect: Option<Rect>,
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
    pub modal_scroll: u16,
    pub modal_right_scroll: u16,
    pub dream_logs: Vec<String>,
    pub dream_scorecard: Option<DreamScorecard>,
    pub selected_dream_rule_idx: usize,
    pub airgapped_offline: bool,
    pub status_toast: String,
    pub toast_set_at: Option<Instant>,
    pub filter_agent: Option<String>,
    pub socket_path: Option<PathBuf>,
    pub should_quit: bool,
    pub interactive_mode: bool,
    pub input_focused: bool,
    pub prompt_buffer: String,
    pub prompt_cursor: usize,
    pub prompt_history: Vec<String>,
    pub prompt_history_idx: Option<usize>,
    pub prompt_draft: String,
    pub autocomplete: AutocompleteState,
    pub workspace_files: Vec<String>,
    pub repo_label: String,
    pub active_model_label: String,
    pub auto_apply: bool,
    pub focus_next_spawned: bool,
    pub mouse_capture_enabled: bool,
    pub started_at: Instant,
    pub last_interrupt_at: Option<Instant>,
    pub last_combine: Option<SwarmCombineBadge>,
    pub theme: ChamferTheme,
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
            modal_scroll: 0,
            modal_right_scroll: 0,
            dream_logs: Vec::new(),
            dream_scorecard: None,
            selected_dream_rule_idx: 0,
            airgapped_offline: false,
            status_toast: String::new(),
            toast_set_at: None,
            filter_agent,
            socket_path,
            should_quit: false,
            interactive_mode: false,
            input_focused: false,
            prompt_buffer: String::new(),
            prompt_cursor: 0,
            prompt_history: Vec::new(),
            prompt_history_idx: None,
            prompt_draft: String::new(),
            autocomplete: AutocompleteState::default(),
            workspace_files: Vec::new(),
            repo_label: String::new(),
            active_model_label: String::new(),
            auto_apply: false,
            focus_next_spawned: false,
            mouse_capture_enabled: true,
            started_at: Instant::now(),
            last_interrupt_at: None,
            last_combine: None,
            theme: ChamferTheme::detect(),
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
            modal_scroll: 0,
            modal_right_scroll: 0,
            dream_logs: Vec::new(),
            dream_scorecard: None,
            selected_dream_rule_idx: 0,
            airgapped_offline: false,
            status_toast: String::new(),
            toast_set_at: None,
            filter_agent: None,
            socket_path,
            should_quit: false,
            interactive_mode: true,
            input_focused: true,
            prompt_buffer: String::new(),
            prompt_cursor: 0,
            prompt_history: Vec::new(),
            prompt_history_idx: None,
            prompt_draft: String::new(),
            autocomplete: AutocompleteState::default(),
            workspace_files: Vec::new(),
            repo_label,
            active_model_label,
            auto_apply,
            focus_next_spawned: false,
            mouse_capture_enabled: true,
            started_at: Instant::now(),
            last_interrupt_at: None,
            last_combine: None,
            theme: ChamferTheme::detect(),
            hit_regions: RefCell::new(HitRegions::default()),
        }
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = msg.into();
        self.toast_set_at = Some(Instant::now());
    }

    pub fn focused_target_agent_id(&self) -> Option<String> {
        self.panes.get(self.focused_idx).map(|p| p.agent_id.clone())
    }

    fn sync_cursor_and_autocomplete(&mut self) {
        self.prompt_cursor = clamp_char_boundary(&self.prompt_buffer, self.prompt_cursor);
        if self.interactive_mode && self.input_focused && self.modal == ActiveModal::None {
            recompute_autocomplete(
                &self.prompt_buffer,
                self.prompt_cursor,
                &self.workspace_files,
                &mut self.autocomplete,
            );
        } else {
            self.autocomplete.close();
        }
    }

    pub fn insert_paste(&mut self, pasted: &str) {
        let normalized = pasted.replace("\r\n", "\n").replace('\r', "\n");
        if let ActiveModal::SteerPrompt(ref mut buf) = self.modal {
            buf.push_str(&normalized.replace('\n', " "));
            return;
        }
        if self.interactive_mode && self.modal == ActiveModal::None {
            self.input_focused = true;
            if self.prompt_cursor > self.prompt_buffer.len() {
                self.prompt_cursor = self.prompt_buffer.len();
            }
            insert_str_at(
                &mut self.prompt_buffer,
                &mut self.prompt_cursor,
                &normalized,
            );
            self.sync_cursor_and_autocomplete();
        }
    }

    fn spinner_glyph(&self) -> &'static str {
        let idx = (self.started_at.elapsed().as_millis() / 80) as usize % BRAILLE_SPINNER.len();
        BRAILLE_SPINNER[idx]
    }

    fn has_multi_agent_topology(&self) -> bool {
        self.panes.len() > 1
            && self
                .panes
                .iter()
                .any(|p| p.agent_id.starts_with("subagent-") || p.agent_id.starts_with("race-"))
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
                    existing.hunk_staged.clear();
                    existing.focused_hunk_idx = 0;
                    existing.applied_to_repo = false;
                    existing.view_mode = PaneViewMode::Auto;
                    if !existing.content_stream.is_empty() {
                        existing
                            .content_stream
                            .push_str("\n\n─── Follow-up Turn ───\n");
                    }
                    existing.scroll_offset = 0;
                    existing.follow_tail = true;
                    existing.stage_started_at = Instant::now();
                    existing.stream_started_at = None;
                    existing.streamed_chars_in_turn = 0;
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
                        follow_tail: true,
                        last_max_scroll: Cell::new(0),
                        applied_to_repo: false,
                        view_mode: PaneViewMode::Auto,
                        stage_started_at: Instant::now(),
                        stream_started_at: None,
                        streamed_chars_in_turn: 0,
                        hunk_staged: Vec::new(),
                        focused_hunk_idx: 0,
                    });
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
                    if matches!(stage, AgentStage::Generating | AgentStage::Repairing { .. }) {
                        p.stream_started_at = None;
                        p.streamed_chars_in_turn = 0;
                    }
                    p.stage = stage;
                    p.stage_started_at = Instant::now();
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
                    if p.stream_started_at.is_none() {
                        p.stream_started_at = Some(Instant::now());
                    }
                    p.streamed_chars_in_turn += delta.len();
                    p.thinking_stream.push_str(&delta);
                }
            }
            SessionEvent::StreamContent { agent_id, delta } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    if p.stream_started_at.is_none() {
                        p.stream_started_at = Some(Instant::now());
                    }
                    p.streamed_chars_in_turn += delta.len();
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
                    p.stream_started_at = None;
                }
            }
            SessionEvent::PatchUpdated {
                agent_id,
                files_changed,
                unified_diff,
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    let num_hunks = count_diff_hunks(&unified_diff);
                    p.files_changed = files_changed;
                    p.unified_diff = unified_diff;
                    p.hunk_staged = vec![true; num_hunks];
                    p.focused_hunk_idx = 0;
                    p.scroll_offset = 0;
                    p.follow_tail = false;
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
                let auto_applied = self.auto_apply;
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.usage = cumulative_usage;
                    if message == "passed" && auto_applied && !p.unified_diff.is_empty() {
                        p.applied_to_repo = true;
                    }
                }
                self.set_toast(format!("Agent '{agent_id}' finished: {message}"));
            }
            SessionEvent::SwarmCombined {
                integration_branch,
                tier_used,
                conflicts_remaining,
                verification,
                ..
            } => {
                self.last_combine = Some(SwarmCombineBadge {
                    tier_used: tier_used.clone(),
                    conflicts_remaining,
                    tests_passed: verification.tests_passed,
                    tests_failed: verification.tests_failed,
                });
                self.set_toast(format!(
                    "Swarm combined on '{integration_branch}' via {tier_used} ({conflicts_remaining} conflicts)"
                ));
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
                self.set_toast(message);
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
                    filter_query: String::new(),
                    selected_idx,
                };
                self.modal_scroll = 0;
                self.set_toast(
                    "Model Picker: type to filter, [Up/Down] select, [Enter] switch, [Esc] close",
                );
            }
            SessionEvent::WorkspaceFilesLoaded { files } => {
                self.workspace_files = files;
                self.sync_cursor_and_autocomplete();
            }
            SessionEvent::PatchApplyStateChanged {
                agent_id,
                applied,
                files,
            } => {
                if let Some(p) = self.pane_mut(&agent_id) {
                    p.applied_to_repo = applied;
                }
                if !files.is_empty() {
                    let verb = if applied { "Applied" } else { "Reverted" };
                    self.set_toast(format!(
                        "{verb} {} file(s) on '{agent_id}': {}",
                        files.len(),
                        files.join(", ")
                    ));
                }
            }
            SessionEvent::DreamScorecardLoaded { scorecard } => {
                let rule_len = scorecard.active_rules.len();
                if self.selected_dream_rule_idx >= rule_len && rule_len > 0 {
                    self.selected_dream_rule_idx = rule_len - 1;
                }
                self.dream_scorecard = Some(*scorecard);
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

    pub fn active_pane_copyable_text(&self) -> String {
        if self.modal == ActiveModal::WireInspector
            && let Some(p) = self.panes.get(self.focused_idx)
        {
            return format!(
                "=== HTTP REQUEST ===\n{}\n\n=== HTTP RESPONSE ===\n{}",
                p.last_request_wire, p.last_response_wire
            );
        }
        let Some(p) = self.panes.get(self.focused_idx) else {
            return String::new();
        };
        match p.view_mode {
            PaneViewMode::Diff if !p.unified_diff.is_empty() => p.unified_diff.clone(),
            PaneViewMode::Output if !p.content_stream.is_empty() => p.content_stream.clone(),
            PaneViewMode::Thinking if !p.thinking_stream.is_empty() => p.thinking_stream.clone(),
            _ => {
                if !p.unified_diff.is_empty() {
                    p.unified_diff.clone()
                } else if !p.content_stream.is_empty() {
                    p.content_stream.clone()
                } else {
                    p.thinking_stream.clone()
                }
            }
        }
    }

    pub fn render(&self, frame: &mut Frame<'_>) {
        let top_rows = if self.has_multi_agent_topology() {
            3
        } else {
            2
        };

        if self.interactive_mode {
            let prompt_inner_w = frame.area().width.saturating_sub(6).max(20) as usize;
            let raw_lines: usize = self
                .prompt_buffer
                .split('\n')
                .map(|ln| (ln.chars().count() / prompt_inner_w) + 1)
                .sum();
            let prompt_height = (raw_lines.clamp(1, 5) as u16) + 2;

            let outer = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(top_rows),
                    Constraint::Min(8),
                    Constraint::Length(prompt_height),
                    Constraint::Length(1),
                ])
                .split(frame.area());

            self.render_top_bar(frame, outer[0]);
            self.render_agent_windows(frame, outer[1]);
            self.render_prompt_bar(frame, outer[2]);
            self.render_bottom_bar(frame, outer[3]);

            if self.autocomplete.is_open() && self.modal == ActiveModal::None {
                self.render_autocomplete_popup(frame, outer[2]);
            } else {
                self.hit_regions.borrow_mut().autocomplete_rect = None;
            }
        } else {
            let outer = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(top_rows),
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
            ActiveModal::HelpCheatsheet => self.render_help_cheatsheet_modal(frame),
            ActiveModal::SteerPrompt(buf) => self.render_steer_modal(frame, buf),
            ActiveModal::ModelPicker {
                items,
                filter_query,
                selected_idx,
            } => self.render_model_picker_modal(frame, items, filter_query, *selected_idx),
        }
    }

    fn render_top_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let th = &self.theme;
        let tot = self.cumulative_session_usage();
        let compact = area.width < 100;

        let mut spans = vec![
            Span::styled(
                " CHAMFER ",
                Style::default()
                    .fg(Color::Black)
                    .bg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if compact {
                    format!(
                        " {} · {}({}) ",
                        self.session_id,
                        self.layout_mode.label(),
                        self.panes.len()
                    )
                } else {
                    format!(
                        " {} │ {} · {} Win ",
                        self.session_id,
                        self.layout_mode.label(),
                        self.panes.len()
                    )
                },
                Style::default().fg(th.text_secondary),
            ),
        ];

        let mut new_btn_rect = None;
        let mut model_btn_rect = None;
        let mut auto_btn_rect = None;
        let mut mouse_btn_rect = None;
        let mut help_btn_rect = None;

        if self.interactive_mode {
            let mut cur_x: u16 = area.x
                + spans
                    .iter()
                    .map(|s| s.content.chars().count() as u16)
                    .sum::<u16>();

            let new_label = if compact {
                "[+ New Task]"
            } else {
                " [ + New Task ] "
            };
            let new_w = new_label.chars().count() as u16;
            if cur_x < area.x + area.width {
                new_btn_rect = Some(Rect::new(
                    cur_x,
                    area.y,
                    new_w.min((area.x + area.width).saturating_sub(cur_x)),
                    1,
                ));
            }
            spans.push(Span::styled(
                new_label,
                Style::default()
                    .fg(Color::Black)
                    .bg(th.pass_fg)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(" "));
            cur_x = cur_x.saturating_add(new_w + 1);

            let display_model = if compact && self.active_model_label.chars().count() > 22 {
                shorten_model_label(&self.active_model_label, 22)
            } else {
                self.active_model_label.clone()
            };
            let model_label = if compact {
                format!("[{display_model} ▾]")
            } else {
                format!(" [ Model: {display_model} ▾ ] ")
            };
            let model_w = model_label.chars().count() as u16;
            if cur_x < area.x + area.width {
                model_btn_rect = Some(Rect::new(
                    cur_x,
                    area.y,
                    model_w.min((area.x + area.width).saturating_sub(cur_x)),
                    1,
                ));
            }
            spans.push(Span::styled(
                model_label,
                Style::default()
                    .fg(Color::Black)
                    .bg(th.warn_fg)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(" "));
            cur_x = cur_x.saturating_add(model_w + 1);

            let auto_label = if compact {
                format!("Auto:{}", if self.auto_apply { "ON" } else { "OFF" })
            } else {
                format!(
                    " Auto-Apply: {} ",
                    if self.auto_apply { "ON" } else { "OFF" }
                )
            };
            let auto_w = auto_label.chars().count() as u16;
            if cur_x < area.x + area.width {
                auto_btn_rect = Some(Rect::new(
                    cur_x,
                    area.y,
                    auto_w.min((area.x + area.width).saturating_sub(cur_x)),
                    1,
                ));
            }
            spans.push(Span::styled(
                auto_label,
                Style::default().fg(if self.auto_apply {
                    th.pass_fg
                } else {
                    th.text_secondary
                }),
            ));
            cur_x = cur_x.saturating_add(auto_w);

            if !self.mouse_capture_enabled {
                let m_lbl = " [SELECT MODE · Alt+M] ";
                let m_w = m_lbl.chars().count() as u16;
                if cur_x < area.x + area.width {
                    mouse_btn_rect = Some(Rect::new(
                        cur_x,
                        area.y,
                        m_w.min((area.x + area.width).saturating_sub(cur_x)),
                        1,
                    ));
                }
                spans.push(Span::styled(
                    m_lbl,
                    Style::default()
                        .fg(Color::Black)
                        .bg(th.tok_dream)
                        .add_modifier(Modifier::BOLD),
                ));
                cur_x = cur_x.saturating_add(m_w);
            }

            if !compact {
                let help_lbl = " [?] ";
                let help_w = help_lbl.chars().count() as u16;
                if cur_x < area.x + area.width {
                    help_btn_rect = Some(Rect::new(
                        cur_x,
                        area.y,
                        help_w.min((area.x + area.width).saturating_sub(cur_x)),
                        1,
                    ));
                }
                spans.push(Span::styled(help_lbl, Style::default().fg(th.accent_brand)));
            }

            let repo_shown = if compact {
                shorten_tail_path(&self.repo_label, 20)
            } else {
                self.repo_label.clone()
            };
            spans.push(Span::styled(
                format!(" │ {repo_shown}"),
                Style::default().fg(th.text_secondary),
            ));
        }

        {
            let mut hr = self.hit_regions.borrow_mut();
            hr.new_task_btn = new_btn_rect;
            hr.model_btn = model_btn_rect;
            hr.auto_apply_btn = auto_btn_rect;
            hr.mouse_mode_btn = mouse_btn_rect;
            hr.help_btn = help_btn_rect;
        }

        let line1 = Line::from(spans);

        let kv_pct = if tot.input_tokens > 0 {
            (tot.cached_input_tokens as f64 / tot.input_tokens as f64) * 100.0
        } else {
            0.0
        };
        let mut line2_spans = vec![
            Span::styled(
                " TOKENS ",
                Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" In: {} ", tot.input_tokens),
                Style::default().fg(th.text_primary),
            ),
        ];
        if tot.cached_input_tokens > 0 {
            line2_spans.push(Span::styled(
                format!(
                    "(⚡ {:.0}% KV · {} cached) ",
                    kv_pct, tot.cached_input_tokens
                ),
                Style::default().fg(th.tok_deps),
            ));
        } else {
            line2_spans.push(Span::styled(
                "(0 cached) ",
                Style::default().fg(th.text_dim),
            ));
        }
        line2_spans.push(Span::styled(
            format!(
                "│ Out: {} code / {} think │ Yield: {:.1}% │ ",
                tot.code_output_tokens,
                tot.reasoning_tokens,
                tot.code_yield_pct()
            ),
            Style::default().fg(th.text_secondary),
        ));
        if tot.cost_usd == 0.0 && tot.cloud_equiv_usd > 0.0 {
            line2_spans.push(Span::styled(
                format!("$0.00 (saved ${:.4} cloud ref)", tot.cloud_equiv_usd),
                Style::default().fg(th.pass_fg).add_modifier(Modifier::BOLD),
            ));
        } else {
            line2_spans.push(Span::styled(
                format!(
                    "Cost: ${:.5} (${:.5} cloud ref)",
                    tot.cost_usd, tot.cloud_equiv_usd
                ),
                Style::default().fg(th.text_secondary),
            ));
        }

        if self.airgapped_offline {
            line2_spans.push(Span::styled(
                "  [🔒 AIR-GAPPED]",
                Style::default().fg(th.pass_fg).add_modifier(Modifier::BOLD),
            ));
        }

        let mut rows = vec![line1, Line::from(line2_spans)];
        if area.height >= 3 && self.has_multi_agent_topology() {
            rows.push(self.build_topology_strip_line());
        }

        let header = Paragraph::new(rows).style(Style::default().bg(th.surface_bar));
        frame.render_widget(header, area);
    }

    fn build_topology_strip_line(&self) -> Line<'static> {
        let th = &self.theme;
        let spin = self.spinner_glyph();
        let mut spans = vec![
            Span::styled(
                " TOPOLOGY ",
                Style::default()
                    .fg(th.tok_dream)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                " ◈ main ──▶ ",
                Style::default()
                    .fg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            ),
        ];

        for (i, p) in self
            .panes
            .iter()
            .filter(|p| p.agent_id != "main")
            .enumerate()
        {
            if i > 0 {
                spans.push(Span::styled(" · ", Style::default().fg(th.text_dim)));
            }
            let (glyph, col) = match &p.stage {
                AgentStage::Succeeded => ("✓", th.pass_fg),
                AgentStage::Failed { .. } => ("✗", th.fail_fg),
                AgentStage::Idle => ("○", th.text_secondary),
                _ => (spin, th.active_border),
            };
            spans.push(Span::styled(
                format!("[{} {glyph}]", p.agent_id),
                Style::default().fg(col),
            ));
        }

        if let Some(ref comb) = self.last_combine {
            let col = if comb.conflicts_remaining == 0 && comb.tests_failed == 0 {
                th.pass_fg
            } else {
                th.warn_fg
            };
            spans.push(Span::styled(
                format!(
                    " ──▶ ⑂ {} ({} conflicts, {} pass/{} fail)",
                    comb.tier_used, comb.conflicts_remaining, comb.tests_passed, comb.tests_failed
                ),
                Style::default().fg(col).add_modifier(Modifier::BOLD),
            ));
        }
        Line::from(spans)
    }

    fn render_agent_windows(&self, frame: &mut Frame<'_>, area: Rect) {
        let th = &self.theme;
        if self.panes.is_empty() {
            self.hit_regions.borrow_mut().pane_rects.clear();
            if self.interactive_mode {
                let welcome = vec![
                    Line::raw(""),
                    Line::styled(
                        "  Chamfer Multi-Window Interactive Workspace (No tmux Required)",
                        Style::default()
                            .fg(th.accent_brand)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Line::styled(
                        format!("  Working Folder : {}", self.repo_label),
                        Style::default().fg(th.text_primary),
                    ),
                    Line::styled(
                        format!("  Active Model   : {}", self.active_model_label),
                        Style::default().fg(th.text_primary),
                    ),
                    Line::styled(
                        format!(
                            "  Auto-Apply     : {} (press [u] or /undo anytime to revert an applied patch)",
                            if self.auto_apply { "ON" } else { "OFF" }
                        ),
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::raw(""),
                    Line::styled(
                        "  Quickstart Commands (type `/` for live command palette or `@` for fuzzy file autocomplete):",
                        Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
                    ),
                    Line::styled(
                        "    <coding task>              Edit in an isolated sandboxed Git worktree (auto-spawns subagents when parallel)",
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::styled(
                        "    What does this repo do?    Ask questions about this folder (reads local files directly, formatted Markdown)",
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::styled(
                        "    Refactor @src/lib.rs ...   Type `@` to fuzzy-complete and pin specific workspace files",
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::styled(
                        "    /model  |  /vllm           Filter & switch Ollama, Apple Silicon vLLM-MLX, or Cloud models",
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::styled(
                        "    /undo   |  /copy           Revert last applied patch ([u]) or copy window output/diff ([y])",
                        Style::default().fg(th.text_secondary),
                    ),
                    Line::styled(
                        "    /help   |  [?] or [F1]     Open full Keyboard & Slash-Command Cheatsheet",
                        Style::default().fg(th.text_secondary),
                    ),
                ];
                let block = Paragraph::new(welcome)
                    .block(
                        Block::default()
                            .title(" Chamfer Interactive Workspace ")
                            .borders(Borders::ALL)
                            .border_type(BorderType::Rounded)
                            .border_style(Style::default().fg(th.idle_border)),
                    )
                    .wrap(Wrap { trim: false });
                frame.render_widget(block, area);
            } else {
                let block = Block::default()
                    .title(" Waiting for Chamfer Agents... ")
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(th.idle_border));
                frame.render_widget(block, area);
            }
            return;
        }

        let allocations =
            compute_window_rects(area, self.panes.len(), self.focused_idx, self.layout_mode);
        self.hit_regions.borrow_mut().pane_rects = allocations.clone();
        let spin = self.spinner_glyph();

        for (idx, rect) in allocations {
            let Some(pane) = self.panes.get(idx) else {
                continue;
            };
            let is_focused = idx == self.focused_idx;

            let (border_type, border_color) = if is_focused {
                (BorderType::Thick, th.target_border)
            } else {
                match &pane.stage {
                    AgentStage::Succeeded => (BorderType::Rounded, th.pass_fg),
                    AgentStage::Failed { .. } => (BorderType::Rounded, th.fail_fg),
                    AgentStage::Paused => (BorderType::Rounded, th.warn_fg),
                    AgentStage::Idle => (BorderType::Rounded, th.idle_border),
                    _ => (BorderType::Rounded, th.active_border),
                }
            };

            let mut title_spans = Vec::new();
            if is_focused && self.interactive_mode {
                title_spans.push(Span::styled(
                    " ▶ TARGET ",
                    Style::default()
                        .fg(Color::Black)
                        .bg(th.target_border)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            title_spans.push(Span::styled(
                format!(" [{}] {} ", idx + 1, pane.agent_id),
                Style::default()
                    .fg(th.text_primary)
                    .add_modifier(Modifier::BOLD),
            ));

            if rect.width >= 58 {
                let model_col = provider_pill_color(&pane.model, th);
                title_spans.push(Span::styled(
                    format!("({}) ", shorten_model_label(&pane.model, 26)),
                    Style::default().fg(model_col),
                ));
            }

            let stage_badge = if pane.is_busy() {
                let secs = pane.stage_started_at.elapsed().as_secs_f32();
                if let Some(st) = pane.stream_started_at {
                    let est_tok = (pane.streamed_chars_in_turn / 4).max(1);
                    let tps = est_tok as f64 / st.elapsed().as_secs_f64().max(0.05);
                    format!(
                        " {spin} {} {:.1}s · {:.0} tok/s ",
                        pane.stage.badge(),
                        secs,
                        tps
                    )
                } else {
                    format!(" {spin} {} {:.1}s ", pane.stage.badge(), secs)
                }
            } else {
                format!(" [{}] ", pane.stage.badge())
            };
            let stage_color = match &pane.stage {
                AgentStage::Succeeded => th.pass_fg,
                AgentStage::Failed { .. } => th.fail_fg,
                AgentStage::Idle => th.text_secondary,
                _ => th.warn_fg,
            };
            title_spans.push(Span::styled(
                stage_badge,
                Style::default()
                    .fg(stage_color)
                    .add_modifier(Modifier::BOLD),
            ));

            if !pane.unified_diff.is_empty() {
                if pane.applied_to_repo {
                    title_spans.push(Span::styled(
                        "[✓ APPLIED · u:undo] ",
                        Style::default().fg(th.pass_fg),
                    ));
                } else {
                    title_spans.push(Span::styled(
                        "[● DIFF · a:apply] ",
                        Style::default().fg(th.warn_fg),
                    ));
                }
            }
            if pane.view_mode != PaneViewMode::Auto {
                title_spans.push(Span::styled(
                    format!("[view:{}] ", pane.view_mode.label()),
                    Style::default().fg(th.tok_dream),
                ));
            }
            if rect.width >= 72 {
                title_spans.push(Span::styled(
                    format!(
                        "│ {} in / {} out ",
                        pane.usage.input_tokens,
                        pane.usage.total_output_tokens()
                    ),
                    Style::default().fg(th.text_secondary),
                ));
            }

            let short_dir = shorten_worktree_label(&pane.worktree_path, &self.repo_label);
            let mut bottom_spans = match &pane.verification {
                Some(v) => vec![
                    Span::styled(
                        format!(" {} │ ", v.sandbox_backend),
                        Style::default().fg(th.text_secondary),
                    ),
                    Span::styled(
                        if v.syntax_ok { "✓ AST " } else { "✗ AST " },
                        Style::default().fg(if v.syntax_ok { th.pass_fg } else { th.fail_fg }),
                    ),
                    Span::styled(
                        format!("│ {} pass / {} fail ", v.tests_passed, v.tests_failed),
                        Style::default().fg(if v.tests_failed == 0 {
                            th.pass_fg
                        } else {
                            th.fail_fg
                        }),
                    ),
                    Span::styled(format!("│ {short_dir} "), Style::default().fg(th.text_dim)),
                ],
                None => vec![Span::styled(
                    format!(" Branch: {} │ {short_dir} ", pane.branch),
                    Style::default().fg(th.text_dim),
                )],
            };

            let preflight_line =
                render_preflight_bar(&pane.preflight, pane.token_budget, rect.width, th);

            // Select which body stream to render according to `pane.view_mode`
            enum BodyKind<'a> {
                Empty,
                Diff(&'a str),
                Markdown(&'a str),
                Thinking(&'a str),
                Verify,
            }
            let body_kind = match pane.view_mode {
                PaneViewMode::Diff if !pane.unified_diff.is_empty() => {
                    BodyKind::Diff(&pane.unified_diff)
                }
                PaneViewMode::Output if !pane.content_stream.is_empty() => {
                    BodyKind::Markdown(&pane.content_stream)
                }
                PaneViewMode::Thinking if !pane.thinking_stream.is_empty() => {
                    BodyKind::Thinking(&pane.thinking_stream)
                }
                PaneViewMode::Verify => BodyKind::Verify,
                _ => {
                    if !pane.unified_diff.is_empty() {
                        BodyKind::Diff(&pane.unified_diff)
                    } else if !pane.content_stream.is_empty() {
                        BodyKind::Markdown(&pane.content_stream)
                    } else if !pane.thinking_stream.is_empty() {
                        BodyKind::Thinking(&pane.thinking_stream)
                    } else {
                        BodyKind::Empty
                    }
                }
            };

            let styled_lines: Vec<Line<'static>> = match body_kind {
                BodyKind::Diff(diff_txt) => {
                    let foc_hunk = if is_focused && !pane.is_busy() && !pane.hunk_staged.is_empty()
                    {
                        Some(pane.focused_hunk_idx.min(pane.hunk_staged.len() - 1))
                    } else {
                        None
                    };
                    render_diff_lines_with_staging(diff_txt, &pane.hunk_staged, foc_hunk, th)
                }
                BodyKind::Markdown(md_txt) => render_markdown_lines(md_txt, th),
                BodyKind::Thinking(th_txt) => {
                    let mut v = vec![Line::styled(
                        format!("  💭 Reasoning Scratchpad ({} chars):", th_txt.len()),
                        Style::default()
                            .fg(th.tok_dream)
                            .add_modifier(Modifier::ITALIC),
                    )];
                    for ln in th_txt.lines() {
                        v.push(Line::styled(
                            format!("  {ln}"),
                            Style::default().fg(th.text_secondary),
                        ));
                    }
                    v
                }
                BodyKind::Verify => self.render_verify_drawer_lines(pane),
                BodyKind::Empty => self.render_empty_pane_state(pane, spin),
            };

            let viewport_h = rect.height.saturating_sub(3) as usize;
            let inner_w = rect.width.saturating_sub(2).max(10) as usize;
            let est_wrapped_lines: usize = styled_lines
                .iter()
                .map(|ln| {
                    let chars: usize = ln.spans.iter().map(|s| s.content.chars().count()).sum();
                    (chars / inner_w) + 1
                })
                .sum();
            let total_lines = est_wrapped_lines.max(styled_lines.len());
            let max_scroll = total_lines.saturating_sub(viewport_h.max(1)) as u16;
            pane.last_max_scroll.set(max_scroll);

            let effective_scroll = if pane.follow_tail
                && matches!(body_kind, BodyKind::Markdown(_) | BodyKind::Thinking(_))
            {
                max_scroll
            } else {
                pane.scroll_offset.min(max_scroll)
            };

            if total_lines > viewport_h && viewport_h > 0 {
                bottom_spans.push(Span::styled(
                    format!("[Ln {}/{}] ", effective_scroll + 1, total_lines),
                    Style::default().fg(th.accent_brand),
                ));
            }

            let block = Block::default()
                .title(Line::from(title_spans))
                .title_bottom(Line::from(bottom_spans))
                .borders(Borders::ALL)
                .border_type(border_type)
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

            frame.render_widget(Paragraph::new(preflight_line), chunks[0]);

            let body = Paragraph::new(styled_lines)
                .scroll((effective_scroll, 0))
                .wrap(Wrap { trim: false });
            frame.render_widget(body, chunks[1]);

            if total_lines > chunks[1].height as usize {
                let mut sb_state = ScrollbarState::new(max_scroll as usize + 1)
                    .position(effective_scroll as usize);
                let sb = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                    .begin_symbol(Some("▲"))
                    .end_symbol(Some("▼"))
                    .track_symbol(Some("░"))
                    .thumb_symbol("█")
                    .thumb_style(Style::default().fg(if is_focused {
                        th.target_border
                    } else {
                        th.text_dim
                    }));
                frame.render_stateful_widget(sb, chunks[1], &mut sb_state);
            }
        }
    }

    fn render_empty_pane_state(&self, pane: &AgentPaneState, spin: &str) -> Vec<Line<'static>> {
        let th = &self.theme;
        let secs = pane.stage_started_at.elapsed().as_secs_f32();
        if pane.is_busy() {
            let stepper = render_stage_stepper(&pane.stage, spin, secs, th);
            let detail = match &pane.stage {
                AgentStage::Localizing | AgentStage::Slicing => {
                    format!(
                        "  {spin} Indexing local workspace files & ranking AST symbol slices ({secs:.1}s)..."
                    )
                }
                AgentStage::Generating | AgentStage::Repairing { .. } => {
                    format!(
                        "  {spin} Prefilling ~{} surgical workspace tokens into '{}' ({secs:.1}s elapsed)...",
                        pane.preflight.total_estimated_input(),
                        pane.model
                    )
                }
                AgentStage::RunningSandboxedTests => {
                    format!(
                        "  {spin} Executing read-only locked unit tests inside OS kernel sandbox ({secs:.1}s)..."
                    )
                }
                _ => format!("  {spin} Stage {} ({secs:.1}s)...", pane.stage.badge()),
            };
            return vec![
                Line::raw(""),
                stepper,
                Line::raw(""),
                Line::styled(detail, Style::default().fg(th.accent_brand)),
                Line::styled(
                    "    Tip: press Ctrl+C (or /cancel) to abort active turn, or `/model` to switch local/vLLM-MLX/Cloud models.".to_string(),
                    Style::default().fg(th.text_secondary),
                ),
            ];
        }

        if pane.agent_id == "main" {
            vec![
                Line::raw(""),
                Line::styled(
                    "  ◈ Main Agent Ready — ask about this repository, request surgical edits, or launch parallel work:"
                        .to_string(),
                    Style::default()
                        .fg(th.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ),
                Line::styled(
                    "    • Type `/` for live Slash-Command Palette (`/model`, `/vllm`, `/race`, `/swarm`, `/undo`, `/copy`, `/help`)"
                        .to_string(),
                    Style::default().fg(th.text_secondary),
                ),
                Line::styled(
                    "    • Type `@` to fuzzy-autocomplete and pin specific workspace files (e.g. `Refactor @src/...`)"
                        .to_string(),
                    Style::default().fg(th.text_secondary),
                ),
                Line::styled(
                    "    • Multi-module tasks automatically spawn `subagent-1..N` panes and combine via 3-Tier Tree-sitter AST merge"
                        .to_string(),
                    Style::default().fg(th.text_secondary),
                ),
                Line::styled(
                    "    • Click any window (or Tab / Alt+1-9) to steer it  │  [y] Copy output  │  [u] Undo apply  │  [i] Raw HTTP Wire  │  [?] Cheatsheet"
                        .to_string(),
                    Style::default().fg(th.text_secondary),
                ),
            ]
        } else {
            vec![
                Line::raw(""),
                Line::styled(
                    format!(
                        "  ○ Window '{}' Idle — click here (or press Tab) and type below to work in this isolated Git worktree.",
                        pane.agent_id
                    ),
                    Style::default().fg(th.text_secondary),
                ),
            ]
        }
    }

    fn render_prompt_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let th = &self.theme;
        self.hit_regions.borrow_mut().prompt_rect = Some(area);
        let target_label = match self.panes.get(self.focused_idx) {
            Some(p) if p.agent_id == "main" => "1: main · ◈ Main Agent".to_string(),
            Some(p) => format!("{}: {}", self.focused_idx + 1, p.agent_id),
            None => "main".to_string(),
        };

        let (border_type, border_color, right_hint) = if self.input_focused {
            (
                BorderType::Thick,
                th.target_border,
                " [/] cmds · [@] file · [Enter] send · [Tab] target · [Esc] keys ",
            )
        } else {
            (
                BorderType::Rounded,
                th.idle_border,
                " [Enter] type · [a] apply · [u] undo · [y] copy · [z] zoom · [?] help ",
            )
        };

        let mut block = Block::default()
            .title(Line::styled(
                format!(" Prompt → [{target_label}] "),
                Style::default()
                    .fg(if self.input_focused {
                        th.target_border
                    } else {
                        th.text_secondary
                    })
                    .add_modifier(Modifier::BOLD),
            ))
            .borders(Borders::ALL)
            .border_type(border_type)
            .border_style(Style::default().fg(border_color));

        if area.width >= 86 {
            block = block.title_top(
                Line::styled(right_hint, Style::default().fg(th.text_secondary)).right_aligned(),
            );
        }

        let inner = block.inner(area);
        frame.render_widget(block, area);
        if inner.width < 4 || inner.height == 0 {
            return;
        }

        if !self.input_focused && self.prompt_buffer.is_empty() {
            let placeholder = format!(
                " > (press [Enter] or click here to message '{}', or [?] for shortcuts)",
                self.focused_target_agent_id()
                    .unwrap_or_else(|| "main".into())
            );
            frame.render_widget(
                Paragraph::new(placeholder).style(Style::default().fg(th.text_dim)),
                inner,
            );
            return;
        }

        // Style inline `/command` and `@file` tokens live as the user types!
        let mut display_lines: Vec<Line<'static>> = Vec::new();
        for (line_idx, raw_ln) in self.prompt_buffer.split('\n').enumerate() {
            let prefix = if line_idx == 0 { " > " } else { "   " };
            let mut spans = vec![Span::styled(
                prefix,
                Style::default()
                    .fg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            )];
            spans.extend(style_prompt_tokens(raw_ln, line_idx == 0, th));
            display_lines.push(Line::from(spans));
        }

        let usable_w = inner.width.saturating_sub(3).max(1) as usize;
        let safe_cur = clamp_char_boundary(&self.prompt_buffer, self.prompt_cursor);
        let before = &self.prompt_buffer[..safe_cur];
        let mut cur_row: usize = 0;
        let mut cur_col: usize = 0;
        for (idx, seg) in before.split('\n').enumerate() {
            let seg_chars = seg.chars().count();
            if idx > 0 {
                cur_row += 1;
            }
            cur_row += seg_chars / usable_w;
            cur_col = seg_chars % usable_w;
        }

        let v_scroll = cur_row.saturating_sub((inner.height as usize).saturating_sub(1)) as u16;
        let widget = Paragraph::new(display_lines)
            .scroll((v_scroll, 0))
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, inner);

        if self.input_focused && self.modal == ActiveModal::None {
            let screen_x = (inner.x + 3 + cur_col as u16).min(inner.x + inner.width - 1);
            let screen_y = (inner.y + (cur_row as u16).saturating_sub(v_scroll))
                .min(inner.y + inner.height - 1);
            frame.set_cursor_position(Position::new(screen_x, screen_y));
        }
    }

    fn render_autocomplete_popup(&self, frame: &mut Frame<'_>, prompt_area: Rect) {
        let th = &self.theme;
        let rows_count = self.autocomplete.candidates.len().min(8) as u16;
        if rows_count == 0 || prompt_area.y < 3 {
            return;
        }
        let popup_h = (rows_count + 2).min(prompt_area.y);
        let popup_w = prompt_area.width.min(86).max(36.min(prompt_area.width));
        let popup = Rect::new(
            prompt_area.x + 1,
            prompt_area.y.saturating_sub(popup_h),
            popup_w,
            popup_h,
        );
        self.hit_regions.borrow_mut().autocomplete_rect = Some(popup);
        frame.render_widget(Clear, popup);

        let title = match self.autocomplete.kind {
            Some(crate::editor::AutocompleteKind::SlashCommand) => {
                " Slash Commands ([↑/↓] select · [Tab/Enter] complete · [Esc] close) "
            }
            Some(crate::editor::AutocompleteKind::FilePin { .. }) => {
                " Pin Workspace File ([↑/↓] select · [Tab/Enter] insert · [Esc] close) "
            }
            None => " Complete ",
        };

        let visible_rows = popup_h.saturating_sub(2) as usize;
        let start = self
            .autocomplete
            .selected_idx
            .saturating_sub(visible_rows.saturating_sub(1));
        let mut lines = Vec::new();
        for (idx, (cmd, desc, _)) in self
            .autocomplete
            .candidates
            .iter()
            .enumerate()
            .skip(start)
            .take(visible_rows)
        {
            let is_sel = idx == self.autocomplete.selected_idx;
            if is_sel {
                lines.push(Line::styled(
                    format!(" ▶ {cmd:<24} {desc}"),
                    Style::default()
                        .fg(Color::Black)
                        .bg(th.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ));
            } else {
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("   {cmd:<24} "),
                        Style::default()
                            .fg(th.accent_brand)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(desc.clone(), Style::default().fg(th.text_secondary)),
                ]));
            }
        }

        let block = Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(th.accent_brand))
            .style(Style::default().bg(th.surface_bar));
        frame.render_widget(Paragraph::new(lines).block(block), popup);
    }

    fn render_bottom_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let th = &self.theme;
        let show_toast = !self.status_toast.is_empty()
            && self
                .toast_set_at
                .is_none_or(|t| t.elapsed() < Duration::from_secs(7));

        let spans = if show_toast {
            let lower = self.status_toast.to_ascii_lowercase();
            let (badge, col) = if lower.contains("error") || lower.contains("failed") {
                (" ✗ ALERT ", th.fail_fg)
            } else if lower.contains("applied")
                || lower.contains("ready")
                || lower.contains("copied")
                || lower.contains("reverted")
            {
                (" ✓ OK ", th.pass_fg)
            } else {
                (" ● INFO ", th.accent_brand)
            };
            vec![
                Span::styled(
                    badge,
                    Style::default()
                        .fg(Color::Black)
                        .bg(col)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" {}", self.status_toast),
                    Style::default().fg(th.text_primary),
                ),
            ]
        } else if self.interactive_mode && self.input_focused {
            vec![
                Span::styled(
                    " INPUT ",
                    Style::default()
                        .fg(Color::Black)
                        .bg(th.target_border)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    " [/] commands  [@] pin file  [PgUp/PgDn] scroll  [Ctrl+N] +task  [Alt+M] select text  [Ctrl+C] clear/cancel  [F1] help",
                    Style::default().fg(th.text_secondary),
                ),
            ]
        } else {
            vec![
                Span::styled(
                    " WINDOW ",
                    Style::default()
                        .fg(Color::Black)
                        .bg(th.warn_fg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    " [Enter] type  [j/k/PgUp/PgDn] scroll  [a] apply  [u] undo  [y] copy  [v] view  [l/z] layout  [i] wire  [w] pop-out  [?] help",
                    Style::default().fg(th.text_secondary),
                ),
            ]
        };

        let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(th.surface_bar));
        frame.render_widget(bar, area);
    }

    fn render_wire_inspector_modal(&self, frame: &mut Frame<'_>) {
        let th = &self.theme;
        let popup = centered_rect(92, 84, frame.area());
        frame.render_widget(Clear, popup);
        let Some(pane) = self.panes.get(self.focused_idx) else {
            return;
        };
        let dir = if frame.area().width < 100 {
            Direction::Vertical
        } else {
            Direction::Horizontal
        };
        let cols = Layout::default()
            .direction(dir)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(popup);
        {
            let mut hr = self.hit_regions.borrow_mut();
            hr.modal_rect = Some(popup);
            hr.modal_left_rect = Some(cols[0]);
            hr.modal_right_rect = Some(cols[1]);
        }

        let left = Paragraph::new(pane.last_request_wire.as_str())
            .scroll((self.modal_scroll, 0))
            .block(
                Block::default()
                    .title(format!(
                        " Verbatim HTTP Request Wire ({}) [j/k scroll · y copy] ",
                        pane.agent_id
                    ))
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(th.warn_fg)),
            )
            .wrap(Wrap { trim: false });

        let right = Paragraph::new(pane.last_response_wire.as_str())
            .scroll((self.modal_right_scroll, 0))
            .block(
                Block::default()
                    .title(" Verbatim Streamed Response Wire ([i/Esc] close) ")
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(th.pass_fg)),
            )
            .wrap(Wrap { trim: false });

        frame.render_widget(left, cols[0]);
        frame.render_widget(right, cols[1]);
    }

    fn render_verify_drawer_lines(&self, pane: &AgentPaneState) -> Vec<Line<'static>> {
        let th = &self.theme;
        let mut lines = vec![
            Line::raw(""),
            Line::styled(
                "  🛡️  Kernel Sandbox & Verification Receipt ([t] or [v] to return)",
                Style::default()
                    .fg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            ),
            Line::raw(""),
        ];
        match pane.verification {
            None => {
                lines.push(Line::styled(
                    "    No verification run recorded on this window yet.",
                    Style::default().fg(th.text_secondary),
                ));
            }
            Some(ref v) => {
                lines.push(Line::styled(
                    format!(
                        "    • Sandbox Policy: {} │ net:DENY │ .git:READ-ONLY │ Locked Tests: ACTIVE",
                        v.sandbox_backend
                    ),
                    Style::default().fg(th.pass_fg),
                ));
                lines.push(Line::styled(
                    format!(
                        "    • Command:        {}",
                        v.command_executed
                            .as_deref()
                            .unwrap_or("(0-ms Tree-sitter AST gate only)")
                    ),
                    Style::default().fg(th.text_primary),
                ));
                lines.push(Line::styled(
                    format!(
                        "    • Verdict:        AST={} │ {} passed / {} failed",
                        if v.syntax_ok { "CLEAN" } else { "ERROR" },
                        v.tests_passed,
                        v.tests_failed
                    ),
                    Style::default().fg(if v.syntax_ok && v.tests_failed == 0 {
                        th.pass_fg
                    } else {
                        th.fail_fg
                    }),
                ));
                if let Some(ref fail) = v.distilled_failure {
                    lines.push(Line::raw(""));
                    lines.push(Line::styled(
                        "    • Distilled Compiler / Unit-Test Diagnostics:",
                        Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
                    ));
                    for fl in fail.lines() {
                        lines.push(Line::styled(
                            format!("      {fl}"),
                            Style::default().fg(th.text_secondary),
                        ));
                    }
                }
            }
        }
        lines
    }

    fn render_dream_modal(&self, frame: &mut Frame<'_>) {
        let th = &self.theme;
        let popup = centered_rect(86, 80, frame.area());
        self.hit_regions.borrow_mut().modal_rect = Some(popup);
        frame.render_widget(Clear, popup);

        let mut lines: Vec<Line<'static>> = Vec::new();
        if let Some(ref sc) = self.dream_scorecard {
            let p1_delta = sc.recent_first_shot_pct - sc.early_first_shot_pct;
            let sign = if p1_delta >= 0.0 { "+" } else { "" };
            lines.push(Line::styled(
                format!(
                    "  ▍ Repo Intelligence Growth Scorecard  │  Episodes: {}  │  Cloud-$ Saved: ${:.2} ($0.00 local)",
                    sc.total_episodes, sc.cloud_saved_usd
                ),
                Style::default()
                    .fg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            ));
            lines.push(Line::styled(
                format!(
                    "    First-Shot Pass@1: {:.1}% → {:.1}% ({sign}{:.1} pts)   │   Avg Retries: {:.2} → {:.2}   │   Implicit Human Edits Captured: {}",
                    sc.early_first_shot_pct,
                    sc.recent_first_shot_pct,
                    p1_delta,
                    sc.early_avg_retries,
                    sc.recent_avg_retries,
                    sc.human_corrections_captured
                ),
                Style::default().fg(th.pass_fg),
            ));
            match sc.active_adapter {
                Some(ref ad) => {
                    lines.push(Line::styled(
                        format!(
                            "    Active Local LoRA Weights: {} ({}, rank={}, {}L, KL={:.4}, {} eps)",
                            ad.adapter_id,
                            ad.tier,
                            ad.rank,
                            ad.num_layers,
                            ad.anchor_kl_nats,
                            ad.train_episodes_count
                        ),
                        Style::default().fg(th.tok_dream).add_modifier(Modifier::BOLD),
                    ));
                }
                None => {
                    lines.push(Line::styled(
                        format!(
                            "    Pass-4 On-Device MLX QLoRA/ORPO Weights: standby ({}/60 green episodes accumulated; or run `chamfer dream train-lora`)",
                            sc.total_episodes
                        ),
                        Style::default().fg(th.text_secondary),
                    ));
                }
            }
            lines.push(Line::raw(""));
            lines.push(Line::styled(
                format!(
                    "  ▍ Active Scoped Dream Micro-Rules ({}/{} tok cap · {} team rules in .chamfer/rules.toml)  [[↑/↓] select · [x] mute · [p] promote to Git]",
                    sc.active_rule_tokens, sc.max_rule_tokens, sc.shared_repo_rules_count
                ),
                Style::default()
                    .fg(th.tok_dream)
                    .add_modifier(Modifier::BOLD),
            ));
            if sc.active_rules.is_empty() {
                lines.push(Line::styled(
                    "    (No active SQLite rules yet — type `/dream` or accumulate 5 episodes for auto-consolidation)",
                    Style::default().fg(th.text_dim),
                ));
            } else {
                for (idx, r) in sc.active_rules.iter().enumerate() {
                    let sel = idx == self.selected_dream_rule_idx;
                    let cur = if sel { "▶ " } else { "  " };
                    let st = if sel {
                        Style::default()
                            .fg(th.text_primary)
                            .bg(th.surface_bar)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(th.text_secondary)
                    };
                    lines.push(Line::styled(
                        format!(
                            "  {cur}[{}] ({} · {} tok · {} hits): {}",
                            r.id, r.scope_glob, r.token_count, r.match_count, r.rule_text
                        ),
                        st,
                    ));
                }
            }

            if !sc.top_priors.is_empty() {
                lines.push(Line::raw(""));
                lines.push(Line::styled(
                    "  ▍ Learned RepoMap Co-Edit & Context-Diet Priors",
                    Style::default()
                        .fg(th.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ));
                for p in sc.top_priors.iter().take(5) {
                    let label = if p.file_a == p.file_b {
                        format!(
                            "    • {} (self-utility: {} hits / {} misses)",
                            p.file_a, p.hit_count, p.miss_count
                        )
                    } else {
                        format!(
                            "    • {} ↔ {} (boost +{:.2}, {} co-edits)",
                            p.file_a, p.file_b, p.weight_boost, p.hit_count
                        )
                    };
                    lines.push(Line::styled(label, Style::default().fg(th.text_secondary)));
                }
            }

            if !sc.recent_journal.is_empty() {
                lines.push(Line::raw(""));
                lines.push(Line::styled(
                    "  ▍ Recent Dream Provenance Journal (`chamfer dream revert <id>` to roll back)",
                    Style::default().fg(th.text_primary).add_modifier(Modifier::BOLD),
                ));
                for j in sc.recent_journal.iter().take(6) {
                    let rev = if j.reverted { " [REVERTED]" } else { "" };
                    lines.push(Line::styled(
                        format!(
                            "    [{}] ({}){} Δ={} tok: {}",
                            j.id, j.pass_name, rev, j.token_delta_est, j.summary
                        ),
                        Style::default().fg(th.text_dim),
                    ));
                }
            }
        } else if self.dream_logs.is_empty() {
            lines.push(Line::styled(
                "  Loading Repo Intelligence Scorecard from `.chamfer/ledger/chamfer.sqlite`...",
                Style::default().fg(th.text_secondary),
            ));
        }
        for l in &self.dream_logs {
            lines.push(Line::styled(
                format!("    {l}"),
                Style::default().fg(th.text_secondary),
            ));
        }

        let widget = Paragraph::new(lines)
            .scroll((self.modal_scroll, 0))
            .block(
                Block::default()
                    .title(" Chamfer Repo Intelligence Scorecard & Dream Rules ([↑/↓] select · [x] mute · [p] promote · [d/Esc] close) ")
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(th.tok_dream)),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, popup);
    }

    fn render_help_cheatsheet_modal(&self, frame: &mut Frame<'_>) {
        let th = &self.theme;
        let popup = centered_rect(86, 80, frame.area());
        self.hit_regions.borrow_mut().modal_rect = Some(popup);
        frame.render_widget(Clear, popup);

        let lines = vec![
            Line::styled(
                "  ▍ Prompt Bar & Editing (Active when typing)",
                Style::default()
                    .fg(th.accent_brand)
                    .add_modifier(Modifier::BOLD),
            ),
            Line::styled(
                "    /                     Open live Slash-Command Palette (`/model`, `/vllm`, `/race`, `/swarm`, `/undo`, `/copy`)",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    @path                 Fuzzy-autocomplete & pin workspace files (e.g. `Fix bug in @src/lib.rs`)",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    ←/→ · Alt+←/→ · Home  Move cursor by char, word, or start/end (`Ctrl+A` / `Ctrl+E`)",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    ↑ / ↓                 Recall previous prompts in session history",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    Ctrl+W · Ctrl+U       Delete previous word or clear line before cursor (multi-line paste supported!)",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    Shift+Enter / Ctrl+J  Insert newline without sending  │  Enter: send to ▶ TARGET window",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    Ctrl+C                Clear prompt → cancel active window turn → press twice to quit (`Ctrl+D` exits)",
                Style::default().fg(th.text_secondary),
            ),
            Line::raw(""),
            Line::styled(
                "  ▍ Multi-Window, Diff Review & Clipboard Controls ([Esc] enters Window Mode, [Enter] resumes typing)",
                Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
            ),
            Line::styled(
                "    Click Window / Tab    Target any window (`main`, `subagent-1..N`, `task-1..N`) or `Alt+1..9` anytime",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    Ctrl+N  or  /new      Open an independent sandboxed Git-worktree task window",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    [a] Apply  │ [u] Undo Apply window diff onto working folder, or revert last applied patch (`/undo`)",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    [y] Copy   │ Alt+M    Copy active diff/output/wire to clipboard (`/copy`), or toggle native mouse text select",
                Style::default().fg(th.text_primary),
            ),
            Line::styled(
                "    [v] View   │ [l / z]  Cycle Auto/Diff/Output/Thinking view; cycle BSP/Stack layout or Zoom focused pane",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    [i] Wire   │ [d] Log  Inspect verbatim HTTP JSON payloads or offline `chamfer-dreamd` learned rules",
                Style::default().fg(th.text_secondary),
            ),
            Line::styled(
                "    [w] Pop-Out Window    Spawn a standalone native OS terminal window synchronized live over Unix IPC",
                Style::default().fg(th.text_secondary),
            ),
        ];

        let widget = Paragraph::new(lines)
            .scroll((self.modal_scroll, 0))
            .block(
                Block::default()
                    .title(" Chamfer Console Cheatsheet ([?/F1/Esc] close) ")
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(th.accent_brand))
                    .style(Style::default().bg(th.surface_bar)),
            )
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, popup);
    }

    fn render_steer_modal(&self, frame: &mut Frame<'_>, buf: &str) {
        let th = &self.theme;
        let popup = centered_rect(72, 20, frame.area());
        self.hit_regions.borrow_mut().modal_rect = Some(popup);
        frame.render_widget(Clear, popup);
        let block = Block::default()
            .title(" Reject & Steer Agent ([Enter] send · [Esc] cancel) ")
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(th.accent_brand));
        let inner = block.inner(popup);
        frame.render_widget(block, popup);
        frame.render_widget(Paragraph::new(format!(" > {buf}")), inner);
        if inner.width > 4 && inner.height > 0 {
            let cx = (inner.x + 3 + buf.chars().count() as u16).min(inner.x + inner.width - 1);
            frame.set_cursor_position(Position::new(cx, inner.y));
        }
    }

    fn render_model_picker_modal(
        &self,
        frame: &mut Frame<'_>,
        items: &[ModelPickerItem],
        filter_query: &str,
        selected_idx: usize,
    ) {
        let th = &self.theme;
        let popup = centered_rect(92, 76, frame.area());
        frame.render_widget(Clear, popup);

        let q = filter_query.trim().to_ascii_lowercase();
        let filtered: Vec<(usize, &ModelPickerItem)> = items
            .iter()
            .enumerate()
            .filter(|(_, it)| {
                q.is_empty()
                    || it.spec.to_ascii_lowercase().contains(&q)
                    || it.detail.to_ascii_lowercase().contains(&q)
            })
            .collect();

        let clamped_sel = if filtered.is_empty() {
            0
        } else {
            selected_idx.min(filtered.len() - 1)
        };

        let filter_display = if filter_query.is_empty() {
            format!(
                " 🔍 Type to filter models (showing {} models) — [↑/↓] move · [Enter] activate · [Esc] close",
                items.len()
            )
        } else {
            format!(
                " 🔍 Filter: {filter_query}█  ({} of {} matching) — [Backspace] edit · [Enter] activate · [Esc] close",
                filtered.len(),
                items.len()
            )
        };

        let mut lines = vec![
            Line::styled(filter_display, Style::default().fg(th.accent_brand)),
            Line::styled(
                " ──────────────────────────────────────────────────────────────────────────────────",
                Style::default().fg(th.text_dim),
            ),
        ];
        let mut row_map: Vec<Option<usize>> = vec![None, None];

        if filtered.is_empty() {
            lines.push(Line::styled(
                "   (No matching models — press Backspace to clear filter or ensure `ollama serve` is running)",
                Style::default().fg(th.text_secondary),
            ));
            row_map.push(None);
        } else {
            for (vis_idx, (orig_idx, it)) in filtered.iter().enumerate() {
                let is_sel = vis_idx == clamped_sel;
                let is_active = it.spec == self.active_model_label;
                let cursor = if is_sel { " ▶ " } else { "   " };
                let badge = provider_tag_label(&it.spec);
                let active_badge = if is_active {
                    "● ACTIVE "
                } else {
                    "         "
                };
                row_map.push(Some(*orig_idx));

                if is_sel {
                    lines.push(Line::styled(
                        format!(
                            "{cursor}{badge:<11} {active_badge}{:<36} │ {}",
                            it.spec, it.detail
                        ),
                        Style::default()
                            .fg(Color::Black)
                            .bg(th.accent_brand)
                            .add_modifier(Modifier::BOLD),
                    ));
                } else {
                    let is_rec_default = it.detail.contains("★ RECOMMENDED");
                    let spec_style = if is_active {
                        Style::default().fg(th.pass_fg).add_modifier(Modifier::BOLD)
                    } else if is_rec_default {
                        Style::default()
                            .fg(th.accent_brand)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(th.text_primary)
                    };
                    let detail_style = if is_rec_default {
                        Style::default().fg(th.text_primary)
                    } else {
                        Style::default().fg(th.text_secondary)
                    };
                    lines.push(Line::from(vec![
                        Span::raw(cursor),
                        Span::styled(
                            format!("{badge:<11} "),
                            Style::default().fg(provider_pill_color(&it.spec, th)),
                        ),
                        Span::styled(
                            active_badge,
                            Style::default().fg(th.pass_fg).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(format!("{:<36} ", it.spec), spec_style),
                        Span::styled(format!("│ {}", it.detail), detail_style),
                    ]));
                }
            }
        }

        let visible_h = popup.height.saturating_sub(4).max(4) as usize;
        let scroll_top = clamped_sel.saturating_sub(visible_h.saturating_sub(2)) as u16;
        {
            let mut hr = self.hit_regions.borrow_mut();
            hr.modal_rect = Some(popup);
            hr.modal_row_to_item = row_map;
        }

        // Disable line wrapping so 1 item == 1 exact clickable row!
        let widget = Paragraph::new(lines).scroll((scroll_top, 0)).block(
            Block::default()
                .title(
                    " Select Active Model / Cascade (Live Ollama + Apple Silicon vLLM-MLX + Cloud) ",
                )
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(th.accent_brand))
                .style(Style::default().bg(th.surface_bar)),
        );
        frame.render_widget(widget, popup);
    }
}

fn provider_pill_color(spec: &str, th: &ChamferTheme) -> Color {
    let low = spec.to_ascii_lowercase();
    if spec.contains(',') {
        th.warn_fg
    } else if low.starts_with("vllm/chamfer-") || low.starts_with("vllm/feleir/chamfer-") {
        th.accent_brand
    } else if spec.starts_with("vllm") || spec.starts_with("mlx") {
        th.pill_vllm_fg
    } else if spec.starts_with("ollama") {
        th.pill_ollama_fg
    } else {
        th.pill_cloud_fg
    }
}

fn provider_tag_label(spec: &str) -> &'static str {
    let low = spec.to_ascii_lowercase();
    if spec.contains(',') {
        "[CASCADE]"
    } else if low.starts_with("vllm/chamfer-") || low.starts_with("vllm/feleir/chamfer-") {
        "[CHAMFER ★]"
    } else if spec.starts_with("vllm") || spec.starts_with("mlx") {
        "[MLX METAL]"
    } else if spec.starts_with("ollama") {
        "[OLLAMA $0]"
    } else {
        "[CLOUD API]"
    }
}

fn shorten_model_label(spec: &str, max_chars: usize) -> String {
    if spec.chars().count() <= max_chars {
        return spec.to_string();
    }
    let compact = spec.replace("mlx-community/", "");
    if compact.chars().count() <= max_chars {
        return compact;
    }
    let mut s: String = compact.chars().take(max_chars.saturating_sub(1)).collect();
    s.push('…');
    s
}

fn shorten_tail_path(path: &str, max_chars: usize) -> String {
    let count = path.chars().count();
    if count <= max_chars {
        return path.to_string();
    }
    let tail: String = path
        .chars()
        .rev()
        .take(max_chars.saturating_sub(1))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("…{tail}")
}

fn shorten_worktree_label(wt_path: &str, repo_root: &str) -> String {
    if wt_path == repo_root {
        return "wt:repo-root".into();
    }
    if let Some(idx) = wt_path.find(".chamfer/worktrees/") {
        let rest = &wt_path[idx + ".chamfer/worktrees/".len()..];
        if let Some((_, agent)) = rest.split_once('/') {
            return format!("wt:{agent}");
        }
        return format!("wt:{rest}");
    }
    shorten_tail_path(wt_path, 28)
}

fn render_stage_stepper(
    stage: &AgentStage,
    spin: &str,
    secs: f32,
    th: &ChamferTheme,
) -> Line<'static> {
    let active_step = match stage {
        AgentStage::Localizing => 0,
        AgentStage::Slicing => 1,
        AgentStage::Generating | AgentStage::Repairing { .. } => 2,
        AgentStage::ApplyingPatch | AgentStage::CheckingSyntax => 3,
        AgentStage::RunningSandboxedTests => 4,
        AgentStage::Succeeded => 5,
        _ => 2,
    };
    let steps = ["Locate", "Slice", "Generate", "AST Gate", "Sandbox UT"];
    let mut spans = vec![Span::raw("  ")];
    for (i, name) in steps.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(" ──▶ ", Style::default().fg(th.text_dim)));
        }
        if i < active_step {
            spans.push(Span::styled(
                format!("✓ {name}"),
                Style::default().fg(th.pass_fg),
            ));
        } else if i == active_step {
            spans.push(Span::styled(
                format!("{spin} {name} ({secs:.1}s)"),
                Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(
                format!("○ {name}"),
                Style::default().fg(th.text_dim),
            ));
        }
    }
    Line::from(spans)
}

fn render_preflight_bar(
    bd: &TokenBreakdown,
    budget: u32,
    width: u16,
    th: &ChamferTheme,
) -> Line<'static> {
    let total = bd.total_estimated_input();
    let cap = budget.max(1);
    let pct = ((total as f64 / cap as f64) * 100.0).min(100.0);
    let filled = (((total as usize) * 10) / (cap as usize)).clamp(usize::from(total > 0), 10);

    let bar_col = if pct > 85.0 {
        th.fail_fg
    } else if pct > 60.0 {
        th.warn_fg
    } else {
        th.accent_brand
    };

    let mut spans = vec![
        Span::styled(" ", Style::default()),
        Span::styled("▰".repeat(filled), Style::default().fg(bar_col)),
        Span::styled("▱".repeat(10 - filled), Style::default().fg(th.text_dim)),
        Span::styled(
            format!(" {total} tok ({pct:.0}%) │ "),
            Style::default().fg(th.text_secondary),
        ),
        Span::styled(
            format!("Sys:{} ", bd.system_tokens),
            Style::default().fg(th.tok_sys),
        ),
    ];

    if width >= 54 {
        spans.extend([
            Span::styled(
                format!("Dream:{} ", bd.dream_rule_tokens),
                Style::default().fg(th.tok_dream),
            ),
            Span::styled(
                format!("RepoMap:{} ", bd.repomap_tokens),
                Style::default().fg(th.tok_repomap),
            ),
            Span::styled(
                format!("Deps:{} ", bd.dependency_sig_tokens),
                Style::default().fg(th.tok_deps),
            ),
            Span::styled(
                format!("Slices:{} ", bd.editable_slice_tokens),
                Style::default().fg(th.tok_slices),
            ),
            Span::styled(
                format!("Spec/UT:{}", bd.spec_ut_tokens),
                Style::default().fg(th.tok_spec),
            ),
        ]);
    }
    Line::from(spans)
}

fn style_prompt_tokens(line: &str, is_first_line: bool, th: &ChamferTheme) -> Vec<Span<'static>> {
    if line.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    let mut idx = 0usize;
    let mut first_word = is_first_line;
    while idx < line.len() {
        let rest = &line[idx..];
        if let Some(ws_end) = rest.find(|c: char| !c.is_whitespace()) {
            if ws_end > 0 {
                spans.push(Span::raw(rest[..ws_end].to_string()));
                idx += ws_end;
                continue;
            }
        } else {
            spans.push(Span::raw(rest.to_string()));
            break;
        }
        let rest = &line[idx..];
        let tok_len = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let tok = &rest[..tok_len];
        if first_word && tok.starts_with('/') {
            spans.push(Span::styled(
                tok.to_string(),
                Style::default().fg(th.warn_fg).add_modifier(Modifier::BOLD),
            ));
        } else if tok.starts_with('@') && tok.len() > 1 {
            spans.push(Span::styled(
                tok.to_string(),
                Style::default()
                    .fg(th.accent_brand)
                    .bg(th.surface_code)
                    .add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(
                tok.to_string(),
                Style::default().fg(th.text_primary),
            ));
        }
        first_word = false;
        idx += tok_len;
    }
    spans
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

/// Runs the interactive multi-window terminal event loop connected to `event_rx` & `control_tx`.
pub async fn run_interactive_tui(
    mut app: MultiWindowApp,
    mut event_rx: mpsc::Receiver<SessionEvent>,
    control_tx: mpsc::Sender<ControlCommand>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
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
                    Event::Paste(pasted) => {
                        app.insert_paste(&pasted);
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
        DisableMouseCapture,
        DisableBracketedPaste
    )?;
    terminal.show_cursor()?;
    loop_res
}

fn toggle_live_mouse_capture(app: &mut MultiWindowApp, update_terminal: bool) {
    app.mouse_capture_enabled = !app.mouse_capture_enabled;
    if update_terminal {
        let mut out = io::stdout();
        if app.mouse_capture_enabled {
            let _ = execute!(out, EnableMouseCapture);
        } else {
            let _ = execute!(out, DisableMouseCapture);
        }
    }
    if app.mouse_capture_enabled {
        app.set_toast("Mouse window targeting ON (press Alt+M or /mouse for native drag-select)");
    } else {
        app.set_toast("Native terminal text selection ON — drag with mouse to select/copy, press Alt+M to restore window clicks");
    }
}

pub async fn handle_keypress(
    app: &mut MultiWindowApp,
    key: KeyEvent,
    control_tx: &mpsc::Sender<ControlCommand>,
) {
    let code = key.code;
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);

    // 1) Smart 4-Tier Ctrl+C: close modal/popup -> clear prompt -> cancel active window -> double-Ctrl+C quits!
    if ctrl && matches!(code, KeyCode::Char('c')) {
        if app.modal != ActiveModal::None {
            app.modal = ActiveModal::None;
            return;
        }
        if app.autocomplete.is_open() {
            app.autocomplete.close();
            return;
        }
        if app.interactive_mode && !app.prompt_buffer.is_empty() {
            app.prompt_draft = app.prompt_buffer.clone();
            app.prompt_buffer.clear();
            app.prompt_cursor = 0;
            app.autocomplete.close();
            app.set_toast(
                "Cleared prompt input (press Ctrl+C again to cancel active turn or exit)",
            );
            return;
        }
        if app.interactive_mode
            && let Some(pane) = app.panes.get(app.focused_idx)
            && pane.is_busy()
        {
            let aid = pane.agent_id.clone();
            let _ = control_tx
                .send(ControlCommand::CancelAgent {
                    agent_id: aid.clone(),
                })
                .await;
            app.set_toast(format!("Sent cancel signal to '{aid}'"));
            return;
        }
        if !app.interactive_mode
            || app
                .last_interrupt_at
                .is_some_and(|t| t.elapsed() < Duration::from_millis(1500))
        {
            app.should_quit = true;
        } else {
            app.last_interrupt_at = Some(Instant::now());
            app.set_toast("Press Ctrl+C again (or Ctrl+D / /quit) to exit Chamfer");
        }
        return;
    }

    if ctrl && matches!(code, KeyCode::Char('d')) && app.prompt_buffer.is_empty() {
        app.should_quit = true;
        return;
    }

    if matches!(code, KeyCode::F(1)) {
        app.modal = if app.modal == ActiveModal::HelpCheatsheet {
            ActiveModal::None
        } else {
            app.modal_scroll = 0;
            ActiveModal::HelpCheatsheet
        };
        return;
    }

    if alt && matches!(code, KeyCode::Char('m') | KeyCode::Char('M')) {
        toggle_live_mouse_capture(app, true);
        return;
    }

    if alt && let KeyCode::Char(d @ '1'..='9') = code {
        let idx = (d as usize) - ('1' as usize);
        if idx < app.panes.len() {
            app.focused_idx = idx;
        }
        return;
    }

    if app.interactive_mode
        && ctrl
        && matches!(code, KeyCode::Char('n'))
        && !app.autocomplete.is_open()
    {
        app.input_focused = true;
        app.focus_next_spawned = true;
        let _ = control_tx
            .send(ControlCommand::CreateTaskWindow { label: None })
            .await;
        return;
    }

    // 2) Active Modal Key Routing
    if let ActiveModal::ModelPicker {
        ref items,
        ref mut filter_query,
        ref mut selected_idx,
    } = app.modal
    {
        let q = filter_query.trim().to_ascii_lowercase();
        let filtered_specs: Vec<String> = items
            .iter()
            .filter(|it| {
                q.is_empty()
                    || it.spec.to_ascii_lowercase().contains(&q)
                    || it.detail.to_ascii_lowercase().contains(&q)
            })
            .map(|it| it.spec.clone())
            .collect();
        let count = filtered_specs.len();

        match code {
            KeyCode::Esc => {
                app.modal = ActiveModal::None;
            }
            KeyCode::Up => {
                if count > 0 {
                    *selected_idx = if *selected_idx == 0 {
                        count - 1
                    } else {
                        (*selected_idx).min(count - 1) - 1
                    };
                }
            }
            KeyCode::Down => {
                if count > 0 {
                    *selected_idx = ((*selected_idx).min(count - 1) + 1) % count;
                }
            }
            KeyCode::Char('p') if ctrl => {
                if count > 0 {
                    *selected_idx = if *selected_idx == 0 {
                        count - 1
                    } else {
                        (*selected_idx).min(count - 1) - 1
                    };
                }
            }
            KeyCode::Char('n') if ctrl => {
                if count > 0 {
                    *selected_idx = ((*selected_idx).min(count - 1) + 1) % count;
                }
            }
            KeyCode::Char('u') if ctrl => {
                filter_query.clear();
                *selected_idx = 0;
            }
            KeyCode::Backspace => {
                filter_query.pop();
                *selected_idx = 0;
            }
            KeyCode::Enter => {
                if let Some(chosen_spec) = filtered_specs
                    .get((*selected_idx).min(count.saturating_sub(1)))
                    .cloned()
                {
                    app.modal = ActiveModal::None;
                    if app.interactive_mode {
                        app.input_focused = true;
                    }
                    let _ = control_tx
                        .send(ControlCommand::SubmitTask {
                            prompt: format!("/model {chosen_spec}"),
                            target_agent_id: None,
                        })
                        .await;
                } else {
                    app.modal = ActiveModal::None;
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                filter_query.push(c);
                *selected_idx = 0;
            }
            _ => {}
        }
        return;
    }

    if app.modal == ActiveModal::DreamJournal {
        match code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('d') => {
                app.modal = ActiveModal::None;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                let len = app
                    .dream_scorecard
                    .as_ref()
                    .map_or(0, |s| s.active_rules.len());
                if len > 0 && app.selected_dream_rule_idx + 1 < len {
                    app.selected_dream_rule_idx += 1;
                } else {
                    app.modal_scroll = app.modal_scroll.saturating_add(2);
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if app.selected_dream_rule_idx > 0 {
                    app.selected_dream_rule_idx -= 1;
                } else {
                    app.modal_scroll = app.modal_scroll.saturating_sub(2);
                }
            }
            KeyCode::Char('x') => {
                if let Some(rule_id) = app
                    .dream_scorecard
                    .as_ref()
                    .and_then(|s| s.active_rules.get(app.selected_dream_rule_idx))
                    .map(|r| r.id.clone())
                {
                    let _ = control_tx
                        .send(ControlCommand::DeactivateDreamRule { rule_id })
                        .await;
                }
            }
            KeyCode::Char('p') => {
                if let Some(rule_id) = app
                    .dream_scorecard
                    .as_ref()
                    .and_then(|s| s.active_rules.get(app.selected_dream_rule_idx))
                    .map(|r| r.id.clone())
                {
                    let _ = control_tx
                        .send(ControlCommand::PromoteDreamRuleToRepo { rule_id })
                        .await;
                }
            }
            KeyCode::Char('r') => {
                let _ = control_tx.send(ControlCommand::RefreshDreamScorecard).await;
            }
            _ => {}
        }
        return;
    }

    if matches!(
        app.modal,
        ActiveModal::WireInspector | ActiveModal::HelpCheatsheet
    ) {
        match code {
            KeyCode::Esc
            | KeyCode::Char('q')
            | KeyCode::Char('i')
            | KeyCode::Char('d')
            | KeyCode::Char('?') => {
                app.modal = ActiveModal::None;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                app.modal_scroll = app.modal_scroll.saturating_add(3);
                app.modal_right_scroll = app.modal_right_scroll.saturating_add(3);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                app.modal_scroll = app.modal_scroll.saturating_sub(3);
                app.modal_right_scroll = app.modal_right_scroll.saturating_sub(3);
            }
            KeyCode::PageDown => {
                app.modal_scroll = app.modal_scroll.saturating_add(12);
                app.modal_right_scroll = app.modal_right_scroll.saturating_add(12);
            }
            KeyCode::PageUp => {
                app.modal_scroll = app.modal_scroll.saturating_sub(12);
                app.modal_right_scroll = app.modal_right_scroll.saturating_sub(12);
            }
            KeyCode::Char('y') => {
                let txt = app.active_pane_copyable_text();
                match copy_to_system_clipboard(&txt, true) {
                    Ok(n) => app.set_toast(format!("Copied {n} wire lines to clipboard")),
                    Err(e) => app.set_toast(format!("Copy: {e}")),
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
            KeyCode::Char(c) if !ctrl => buf.push(c),
            _ => {}
        }
        return;
    }

    // 3) Interactive Prompt Editor Mode (`input_focused == true`)
    if app.interactive_mode && app.input_focused {
        app.prompt_cursor = clamp_char_boundary(&app.prompt_buffer, app.prompt_cursor);

        // Non-modal pane scroll even while typing
        if matches!(code, KeyCode::PageUp) {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let cur = if pane.follow_tail {
                    pane.last_max_scroll.get()
                } else {
                    pane.scroll_offset
                };
                pane.follow_tail = false;
                pane.scroll_offset = cur.saturating_sub(10);
            }
            return;
        }
        if matches!(code, KeyCode::PageDown) {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let max_s = pane.last_max_scroll.get();
                let next = pane.scroll_offset.saturating_add(10).min(max_s);
                pane.scroll_offset = next;
                if next >= max_s {
                    pane.follow_tail = true;
                }
            }
            return;
        }

        // Autocomplete popup navigation when open
        if app.autocomplete.is_open() {
            match code {
                KeyCode::Esc => {
                    app.autocomplete.close();
                    return;
                }
                KeyCode::Up => {
                    app.autocomplete.move_up();
                    return;
                }
                KeyCode::Down => {
                    app.autocomplete.move_down();
                    return;
                }
                KeyCode::Char('p') if ctrl => {
                    app.autocomplete.move_up();
                    return;
                }
                KeyCode::Char('n') if ctrl => {
                    app.autocomplete.move_down();
                    return;
                }
                KeyCode::Tab => {
                    let _ = apply_autocomplete_selection(
                        &mut app.prompt_buffer,
                        &mut app.prompt_cursor,
                        &mut app.autocomplete,
                        false,
                    );
                    app.sync_cursor_and_autocomplete();
                    return;
                }
                KeyCode::Enter if !shift && !alt => {
                    let should_submit_now = apply_autocomplete_selection(
                        &mut app.prompt_buffer,
                        &mut app.prompt_cursor,
                        &mut app.autocomplete,
                        true,
                    );
                    if !should_submit_now {
                        app.sync_cursor_and_autocomplete();
                        return;
                    }
                    // Fall through to submit the zero-arg slash command!
                }
                _ => {}
            }
        }

        // Multi-line newline insertion via Shift+Enter / Alt+Enter / Ctrl+J
        if (matches!(code, KeyCode::Enter) && (shift || alt))
            || (ctrl && matches!(code, KeyCode::Char('j')))
        {
            insert_char_at(&mut app.prompt_buffer, &mut app.prompt_cursor, '\n');
            app.sync_cursor_and_autocomplete();
            return;
        }

        match code {
            KeyCode::Esc => {
                app.autocomplete.close();
                app.input_focused = false;
                app.set_toast(
                    "Window keys active: [Enter] type · [a] apply · [u] undo · [y] copy · [v] view · [z] zoom · [i] wire · [?] help",
                );
            }
            KeyCode::Enter => {
                let submitted = app.prompt_buffer.trim().to_string();
                app.prompt_buffer.clear();
                app.prompt_cursor = 0;
                app.prompt_history_idx = None;
                app.autocomplete.close();
                if submitted.is_empty() {
                    return;
                }
                if app.prompt_history.last() != Some(&submitted) {
                    app.prompt_history.push(submitted.clone());
                }
                submit_interactive_command(app, submitted, control_tx).await;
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
            KeyCode::Left if alt || ctrl => {
                app.prompt_cursor = prev_word_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Right if alt || ctrl => {
                app.prompt_cursor = next_word_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('b') if alt => {
                app.prompt_cursor = prev_word_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('f') if alt => {
                app.prompt_cursor = next_word_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Left => {
                app.prompt_cursor = prev_char_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Right => {
                app.prompt_cursor = next_char_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('b') if ctrl => {
                app.prompt_cursor = prev_char_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('f') if ctrl => {
                app.prompt_cursor = next_char_boundary(&app.prompt_buffer, app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Home => {
                app.prompt_cursor = 0;
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('a') if ctrl => {
                app.prompt_cursor = 0;
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::End => {
                app.prompt_cursor = app.prompt_buffer.len();
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('e') if ctrl => {
                app.prompt_cursor = app.prompt_buffer.len();
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Backspace if alt => {
                delete_prev_word_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('w') if ctrl => {
                delete_prev_word_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('u') if ctrl => {
                delete_to_start_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Char('k') if ctrl => {
                delete_to_end_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Backspace => {
                backspace_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Delete => {
                delete_forward_at(&mut app.prompt_buffer, &mut app.prompt_cursor);
                app.sync_cursor_and_autocomplete();
            }
            KeyCode::Up => {
                if !app.prompt_history.is_empty() {
                    let next_idx = match app.prompt_history_idx {
                        None => {
                            app.prompt_draft = app.prompt_buffer.clone();
                            app.prompt_history.len() - 1
                        }
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    app.prompt_history_idx = Some(next_idx);
                    app.prompt_buffer = app.prompt_history[next_idx].clone();
                    app.prompt_cursor = app.prompt_buffer.len();
                    app.autocomplete.close();
                }
            }
            KeyCode::Down => {
                if let Some(i) = app.prompt_history_idx {
                    if i + 1 < app.prompt_history.len() {
                        app.prompt_history_idx = Some(i + 1);
                        app.prompt_buffer = app.prompt_history[i + 1].clone();
                    } else {
                        app.prompt_history_idx = None;
                        app.prompt_buffer = app.prompt_draft.clone();
                    }
                    app.prompt_cursor = app.prompt_buffer.len();
                    app.autocomplete.close();
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                insert_char_at(&mut app.prompt_buffer, &mut app.prompt_cursor, c);
                app.sync_cursor_and_autocomplete();
            }
            _ => {}
        }
        return;
    }

    // 4) Window-Command Mode (`input_focused == false` or watch-only mode)
    match code {
        KeyCode::Char('q') => app.should_quit = true,
        KeyCode::Char('?') => {
            app.modal_scroll = 0;
            app.modal = ActiveModal::HelpCheatsheet;
        }
        KeyCode::Enter | KeyCode::Char('n') if app.interactive_mode => {
            app.input_focused = true;
            app.sync_cursor_and_autocomplete();
        }
        KeyCode::Esc => {
            if app.interactive_mode {
                app.input_focused = true;
                app.sync_cursor_and_autocomplete();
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
        KeyCode::Char('v') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.view_mode = pane.view_mode.next();
                let lbl = pane.view_mode.label();
                app.set_toast(format!("View mode switched to {lbl}"));
            }
        }
        KeyCode::Char('t') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.view_mode = if pane.view_mode == PaneViewMode::Verify {
                    PaneViewMode::Auto
                } else {
                    PaneViewMode::Verify
                };
                let lbl = pane.view_mode.label();
                app.set_toast(format!("Sandbox & Verification drawer: {lbl}"));
            }
        }
        KeyCode::Char('n') | KeyCode::Char(']') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx)
                && !pane.hunk_staged.is_empty()
            {
                pane.focused_hunk_idx = (pane.focused_hunk_idx + 1) % pane.hunk_staged.len();
                let cur = pane.focused_hunk_idx + 1;
                let tot = pane.hunk_staged.len();
                app.set_toast(format!(
                    "Focused diff hunk {cur}/{tot} ([Space] stage/skip · [a] apply)"
                ));
            }
        }
        KeyCode::Char('p') | KeyCode::Char('[') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx)
                && !pane.hunk_staged.is_empty()
            {
                pane.focused_hunk_idx =
                    (pane.focused_hunk_idx + pane.hunk_staged.len() - 1) % pane.hunk_staged.len();
                let cur = pane.focused_hunk_idx + 1;
                let tot = pane.hunk_staged.len();
                app.set_toast(format!(
                    "Focused diff hunk {cur}/{tot} ([Space] stage/skip · [a] apply)"
                ));
            }
        }
        KeyCode::Char('y') => {
            let txt = app.active_pane_copyable_text();
            let aid = app
                .focused_target_agent_id()
                .unwrap_or_else(|| "window".into());
            match copy_to_system_clipboard(&txt, true) {
                Ok(n) => app.set_toast(format!("Copied {n} lines from '{aid}' to clipboard")),
                Err(e) => app.set_toast(format!("Copy: {e}")),
            }
        }
        KeyCode::Char('u') if app.interactive_mode => {
            let target = app.focused_target_agent_id();
            let _ = control_tx
                .send(ControlCommand::UndoLastApply { agent_id: target })
                .await;
        }
        KeyCode::Char('M') => {
            toggle_live_mouse_capture(app, true);
        }
        KeyCode::Char('m') if app.interactive_mode => {
            app.set_toast("Querying live Ollama, vLLM-MLX & Cloud models...");
            let _ = control_tx.send(ControlCommand::RequestModelsList).await;
        }
        KeyCode::Char('i') => {
            app.modal_scroll = 0;
            app.modal_right_scroll = 0;
            app.modal = ActiveModal::WireInspector;
        }
        KeyCode::Char('d') => {
            app.modal_scroll = 0;
            app.modal = ActiveModal::DreamJournal;
            let _ = control_tx.send(ControlCommand::RefreshDreamScorecard).await;
        }
        KeyCode::Char('r') => {
            app.modal = ActiveModal::SteerPrompt(String::new());
        }
        KeyCode::Char(' ') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                if !pane.is_busy() && !pane.hunk_staged.is_empty() {
                    let idx = pane.focused_hunk_idx.min(pane.hunk_staged.len() - 1);
                    pane.hunk_staged[idx] = !pane.hunk_staged[idx];
                    let staged_now = pane.hunk_staged[idx];
                    let tot = pane.hunk_staged.len();
                    let checked_cnt = pane.hunk_staged.iter().filter(|&&b| b).count();
                    let msg = if staged_now {
                        format!(
                            "Hunk {}/{tot} STAGED ({checked_cnt}/{tot} checked)",
                            idx + 1
                        )
                    } else {
                        format!(
                            "Hunk {}/{tot} SKIPPED ({checked_cnt}/{tot} checked — skipped hunk trains Dream negative signal on [a] apply)",
                            idx + 1
                        )
                    };
                    app.set_toast(msg);
                    return;
                }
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
                let selected_hunk_indices = if pane.hunk_staged.is_empty()
                    || pane.hunk_staged.iter().all(|&b| b)
                {
                    None
                } else {
                    let checked: Vec<usize> = pane
                        .hunk_staged
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &b)| if b { Some(i) } else { None })
                        .collect();
                    if checked.is_empty() {
                        app.set_toast(
                            "0 hunks staged — check at least 1 hunk with [Space] before pressing [a]",
                        );
                        return;
                    }
                    Some(checked)
                };
                let _ = control_tx
                    .send(ControlCommand::ApproveAgent {
                        agent_id: pane.agent_id.clone(),
                    })
                    .await;
                if app.interactive_mode {
                    let _ = control_tx
                        .send(ControlCommand::ApplyAgentWorktree {
                            agent_id: pane.agent_id.clone(),
                            selected_hunk_indices,
                        })
                        .await;
                } else {
                    let aid = pane.agent_id.clone();
                    app.set_toast(format!("Sent Approve signal to '{aid}'"));
                }
            }
        }
        KeyCode::Char('w') => {
            if let (Some(sock), Some(pane)) = (&app.socket_path, app.panes.get(app.focused_idx)) {
                match spawn_popout_os_window(sock, &pane.agent_id) {
                    Ok(msg) => app.set_toast(msg),
                    Err(e) => app.set_toast(format!("Pop-out error: {e}")),
                }
            } else {
                app.set_toast("No active IPC socket for OS pop-out window");
            }
        }
        KeyCode::Down | KeyCode::Char('j') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let max_s = pane.last_max_scroll.get();
                let next = pane.scroll_offset.saturating_add(3).min(max_s);
                pane.scroll_offset = next;
                pane.follow_tail = next >= max_s;
            }
        }
        KeyCode::Up | KeyCode::Char('k') => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let cur = if pane.follow_tail {
                    pane.last_max_scroll.get()
                } else {
                    pane.scroll_offset
                };
                pane.follow_tail = false;
                pane.scroll_offset = cur.saturating_sub(3);
            }
        }
        KeyCode::PageDown => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let max_s = pane.last_max_scroll.get();
                let next = pane.scroll_offset.saturating_add(12).min(max_s);
                pane.scroll_offset = next;
                pane.follow_tail = next >= max_s;
            }
        }
        KeyCode::PageUp => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                let cur = if pane.follow_tail {
                    pane.last_max_scroll.get()
                } else {
                    pane.scroll_offset
                };
                pane.follow_tail = false;
                pane.scroll_offset = cur.saturating_sub(12);
            }
        }
        KeyCode::Char('g') | KeyCode::Home => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.scroll_offset = 0;
                pane.follow_tail = false;
            }
        }
        KeyCode::Char('G') | KeyCode::End => {
            if let Some(pane) = app.panes.get_mut(app.focused_idx) {
                pane.scroll_offset = pane.last_max_scroll.get();
                pane.follow_tail = true;
            }
        }
        _ => {}
    }
}

async fn submit_interactive_command(
    app: &mut MultiWindowApp,
    submitted: String,
    control_tx: &mpsc::Sender<ControlCommand>,
) {
    if matches!(submitted.as_str(), "/quit" | "/exit" | "/q") {
        app.should_quit = true;
        return;
    }
    if matches!(submitted.as_str(), "/help" | "/?") {
        app.modal_scroll = 0;
        app.modal = ActiveModal::HelpCheatsheet;
        return;
    }
    if submitted == "/mouse" {
        toggle_live_mouse_capture(app, true);
        return;
    }
    if submitted == "/copy" || submitted.starts_with("/copy ") {
        let txt = app.active_pane_copyable_text();
        let aid = app
            .focused_target_agent_id()
            .unwrap_or_else(|| "window".into());
        match copy_to_system_clipboard(&txt, true) {
            Ok(n) => app.set_toast(format!("Copied {n} lines from '{aid}' to clipboard")),
            Err(e) => app.set_toast(format!("Copy: {e}")),
        }
        return;
    }
    if submitted == "/undo" || submitted.starts_with("/undo ") {
        let arg = submitted.strip_prefix("/undo").unwrap_or("").trim();
        let target = if arg.is_empty() {
            app.focused_target_agent_id()
        } else {
            Some(arg.to_string())
        };
        let _ = control_tx
            .send(ControlCommand::UndoLastApply { agent_id: target })
            .await;
        return;
    }
    if submitted == "/cancel" || submitted == "/stop" || submitted.starts_with("/cancel ") {
        let arg = submitted.strip_prefix("/cancel").unwrap_or("").trim();
        let target = if arg.is_empty() {
            app.focused_target_agent_id()
        } else {
            Some(arg.to_string())
        };
        if let Some(aid) = target {
            let _ = control_tx
                .send(ControlCommand::CancelAgent { agent_id: aid })
                .await;
        }
        return;
    }
    if matches!(submitted.as_str(), "/model" | "/models" | "/vllm") {
        app.set_toast("Querying live Ollama, vLLM-MLX (cached & recommended), and Cloud models...");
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
    let target = app.focused_target_agent_id();
    let _ = control_tx
        .send(ControlCommand::SubmitTask {
            prompt: submitted,
            target_agent_id: target,
        })
        .await;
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
        ref filter_query,
        ref mut selected_idx,
    } = app.modal
    {
        let q = filter_query.trim().to_ascii_lowercase();
        let filtered_count = items
            .iter()
            .filter(|it| {
                q.is_empty()
                    || it.spec.to_ascii_lowercase().contains(&q)
                    || it.detail.to_ascii_lowercase().contains(&q)
            })
            .count();

        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if filtered_count > 0 {
                    *selected_idx = selected_idx.saturating_sub(1);
                }
            }
            MouseEventKind::ScrollDown => {
                if filtered_count > 0 {
                    *selected_idx = (*selected_idx + 1).min(filtered_count - 1);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(popup) = hr.modal_rect
                    && rect_contains(popup, col, row)
                {
                    if row > popup.y && row < popup.y.saturating_add(popup.height).saturating_sub(1)
                    {
                        let visible_h = popup.height.saturating_sub(4).max(4) as usize;
                        let scroll_top =
                            selected_idx.saturating_sub(visible_h.saturating_sub(2)) as u16;
                        let line_idx = (row - (popup.y + 1) + scroll_top) as usize;
                        if let Some(Some(orig_idx)) = hr.modal_row_to_item.get(line_idx)
                            && let Some(chosen) = items.get(*orig_idx).cloned()
                        {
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
        ActiveModal::WireInspector | ActiveModal::DreamJournal | ActiveModal::HelpCheatsheet
    ) {
        match mouse.kind {
            MouseEventKind::ScrollDown => {
                if app.modal == ActiveModal::WireInspector
                    && hr
                        .modal_right_rect
                        .is_some_and(|r| rect_contains(r, col, row))
                {
                    app.modal_right_scroll = app.modal_right_scroll.saturating_add(3);
                } else {
                    app.modal_scroll = app.modal_scroll.saturating_add(3);
                }
            }
            MouseEventKind::ScrollUp => {
                if app.modal == ActiveModal::WireInspector
                    && hr
                        .modal_right_rect
                        .is_some_and(|r| rect_contains(r, col, row))
                {
                    app.modal_right_scroll = app.modal_right_scroll.saturating_sub(3);
                } else {
                    app.modal_scroll = app.modal_scroll.saturating_sub(3);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                // Only dismiss modal when clicking OUTSIDE the modal card (backdrop click)!
                if hr
                    .modal_rect
                    .is_none_or(|popup| !rect_contains(popup, col, row))
                {
                    app.modal = ActiveModal::None;
                }
            }
            _ => {}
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
                app.set_toast("Querying live Ollama, vLLM-MLX & Cloud models...");
                let _ = control_tx.send(ControlCommand::RequestModelsList).await;
                return;
            }
            if app.interactive_mode
                && hr
                    .auto_apply_btn
                    .is_some_and(|btn| rect_contains(btn, col, row))
            {
                let _ = control_tx
                    .send(ControlCommand::SubmitTask {
                        prompt: "/autoapply".into(),
                        target_agent_id: None,
                    })
                    .await;
                return;
            }
            if app.interactive_mode
                && hr
                    .mouse_mode_btn
                    .is_some_and(|btn| rect_contains(btn, col, row))
            {
                toggle_live_mouse_capture(app, true);
                return;
            }
            if app.interactive_mode && hr.help_btn.is_some_and(|btn| rect_contains(btn, col, row)) {
                app.modal_scroll = 0;
                app.modal = ActiveModal::HelpCheatsheet;
                return;
            }
            if app.interactive_mode && hr.prompt_rect.is_some_and(|pr| rect_contains(pr, col, row))
            {
                app.input_focused = true;
                app.sync_cursor_and_autocomplete();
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
                    app.sync_cursor_and_autocomplete();
                    if let Some(pane) = app.panes.get(*idx) {
                        let aid = pane.agent_id.clone();
                        if aid == "main" {
                            app.set_toast(
                                "Targeted [1] main (Main Agent) — executes directly & coordinates subagents when parallel",
                            );
                        } else {
                            app.set_toast(format!(
                                "Targeted [{}] {aid} — prompt below now sends directly into '{aid}'",
                                idx + 1
                            ));
                        }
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
                let max_s = pane.last_max_scroll.get();
                let next = pane.scroll_offset.saturating_add(3).min(max_s);
                pane.scroll_offset = next;
                pane.follow_tail = next >= max_s;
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
                let cur = if pane.follow_tail {
                    pane.last_max_scroll.get()
                } else {
                    pane.scroll_offset
                };
                pane.follow_tail = false;
                pane.scroll_offset = cur.saturating_sub(3);
            }
        }
        _ => {}
    }
}
