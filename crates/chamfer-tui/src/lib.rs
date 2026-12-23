pub mod app;
pub mod clipboard;
pub mod editor;
pub mod launcher;
pub mod layout;
pub mod markdown;
pub mod theme;

pub use app::{
    ActiveModal, AgentPaneState, MultiWindowApp, PaneViewMode, SwarmCombineBadge, handle_keypress,
    handle_mouse, run_interactive_tui,
};
pub use launcher::{
    DetectedTerminal, build_popout_window_command, detect_host_terminal, spawn_popout_os_window,
};
pub use layout::{WindowLayoutMode, compute_window_rects};
pub use theme::ChamferTheme;

#[cfg(test)]
mod tests {
    use super::*;
    use chamfer_core::{AgentStage, ControlCommand, SessionEvent, TokenBreakdown};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::{Terminal, backend::TestBackend, layout::Rect};
    use std::path::Path;
    use tokio::sync::mpsc;

    #[test]
    fn bsp_tiling_allocates_non_overlapping_windows_for_4_swarm_agents() {
        let screen = Rect::new(0, 0, 160, 48);
        let rects = compute_window_rects(screen, 4, 0, WindowLayoutMode::BspGrid);
        assert_eq!(rects.len(), 4);
        for (_, r) in &rects {
            assert!(r.width >= 40);
            assert!(r.height >= 20);
        }
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                let a = rects[i].1;
                let b = rects[j].1;
                let disjoint = a.x + a.width <= b.x
                    || b.x + b.width <= a.x
                    || a.y + a.height <= b.y
                    || b.y + b.height <= a.y;
                assert!(disjoint, "panes {a:?} and {b:?} overlapped");
            }
        }
    }

    #[test]
    fn narrow_80x24_bsp_falls_back_to_readable_master_above_stack() {
        let narrow = Rect::new(0, 0, 80, 18);
        let rects = compute_window_rects(narrow, 3, 1, WindowLayoutMode::BspGrid);
        assert_eq!(rects.len(), 3);
        let focused_rect = rects.iter().find(|(idx, _)| *idx == 1).unwrap().1;
        assert_eq!(focused_rect.width, 80);
        assert!(focused_rect.height >= 10);
    }

    #[test]
    fn headless_test_backend_renders_multi_window_token_bars_and_wire_inspector() {
        let backend = TestBackend::new(120, 36);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = MultiWindowApp::new(None, None);

        app.ingest_event(SessionEvent::SessionStarted {
            session_id: "s-tui".into(),
            topology: "race".into(),
            repo_root: "/repo".into(),
        });
        for id in ["race-1", "race-2"] {
            app.ingest_event(SessionEvent::AgentSpawned {
                agent_id: id.into(),
                role: "Contender".into(),
                model: "ollama/qwen3.5:9b".into(),
                worktree_path: format!(".chamfer/worktrees/s-tui/{id}"),
                branch: format!("chamfer/s-tui/{id}"),
                token_budget: 8192,
            });
            app.ingest_event(SessionEvent::PreFlightMetered {
                agent_id: id.into(),
                turn_index: 0,
                breakdown: TokenBreakdown {
                    system_tokens: 58,
                    dream_rule_tokens: 40,
                    repomap_tokens: 220,
                    dependency_sig_tokens: 90,
                    editable_slice_tokens: 310,
                    spec_ut_tokens: 75,
                },
            });
        }

        terminal.draw(|f| app.render(f)).unwrap();
        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(rendered.contains("CHAMFER"));
        assert!(rendered.contains("race-1"));
        assert!(rendered.contains("race-2"));
        assert!(rendered.contains("Sys:58"));
        assert!(rendered.contains("TOPOLOGY"));

        app.modal = ActiveModal::WireInspector;
        terminal.draw(|f| app.render(f)).unwrap();
        let modal_str: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(modal_str.contains("Verbatim HTTP Request Wire"));
    }

    #[test]
    fn os_window_launcher_builds_valid_native_commands_without_tmux() {
        let (prog, args) = build_popout_window_command(
            &DetectedTerminal::MacTerminalApp,
            Path::new("/usr/local/bin/chamfer"),
            Path::new("/repo/.chamfer/run/s1.sock"),
            "coder-2",
        );
        assert_eq!(prog, "osascript");
        assert!(args[1].contains("watch --socket"));
        assert!(args[1].contains("coder-2"));
    }

    #[test]
    fn interactive_workspace_renders_welcome_dashboard_and_prompt_bar() {
        let backend = TestBackend::new(130, 38);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = MultiWindowApp::new_interactive(
            "/Users/dev/my-app".into(),
            "ollama/qwen3.5:4b,ollama/qwen3.5:9b".into(),
            true,
            None,
        );
        app.prompt_buffer = "Add retry backoff to @src/client.rs".into();

        terminal.draw(|f| app.render(f)).unwrap();
        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(rendered.contains("Chamfer Multi-Window Interactive Workspace"));
        assert!(rendered.contains("/Users/dev/my-app"));
        assert!(rendered.contains("Prompt →"));
        assert!(rendered.contains("+ New Task"));
        assert!(rendered.contains("Add retry backoff to @src/client.rs"));
    }

    #[tokio::test]
    async fn mouse_clicks_select_target_task_window_and_trigger_new_task_button() {
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

        let backend = TestBackend::new(140, 40);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = MultiWindowApp::new_interactive(
            "/Users/dev/repo".into(),
            "ollama/qwen3.5:4b".into(),
            true,
            None,
        );

        for (id, role) in [
            ("main", "Main Agent"),
            ("subagent-1", "Subagent"),
            ("subagent-2", "Subagent"),
        ] {
            app.ingest_event(SessionEvent::AgentSpawned {
                agent_id: id.into(),
                role: role.into(),
                model: "ollama/qwen3.5:4b".into(),
                worktree_path: format!("/Users/dev/repo/.chamfer/worktrees/s1/{id}"),
                branch: format!("chamfer/s1/{id}"),
                token_budget: 8192,
            });
        }
        assert_eq!(app.focused_target_agent_id().as_deref(), Some("main"));

        terminal.draw(|f| app.render(f)).unwrap();

        let (tx, mut rx) = mpsc::channel(8);
        let hr = app.hit_regions.borrow().clone();
        assert_eq!(hr.pane_rects.len(), 3);

        app.input_focused = false;
        let sub1_rect = hr.pane_rects.iter().find(|(i, _)| *i == 1).unwrap().1;
        handle_mouse(
            &mut app,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: sub1_rect.x + 2,
                row: sub1_rect.y + 2,
                modifiers: KeyModifiers::NONE,
            },
            &tx,
        )
        .await;
        assert_eq!(app.focused_target_agent_id().as_deref(), Some("subagent-1"));
        assert!(app.input_focused);

        let main_rect = hr.pane_rects.iter().find(|(i, _)| *i == 0).unwrap().1;
        handle_mouse(
            &mut app,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: main_rect.x + 2,
                row: main_rect.y + 2,
                modifiers: KeyModifiers::NONE,
            },
            &tx,
        )
        .await;
        assert_eq!(app.focused_target_agent_id().as_deref(), Some("main"));

        let new_btn = hr.new_task_btn.expect("new task button rect");
        handle_mouse(
            &mut app,
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: new_btn.x + 1,
                row: new_btn.y,
                modifiers: KeyModifiers::NONE,
            },
            &tx,
        )
        .await;
        let cmd = rx.try_recv().expect("CreateTaskWindow command");
        assert!(matches!(cmd, ControlCommand::CreateTaskWindow { .. }));
        assert!(app.focus_next_spawned);

        app.ingest_event(SessionEvent::AgentSpawned {
            agent_id: "task-3".into(),
            role: "Manual Task".into(),
            model: "ollama/qwen3.5:4b".into(),
            worktree_path: "/Users/dev/repo/.chamfer/worktrees/s1/task-3".into(),
            branch: "chamfer/s1/task-3".into(),
            token_budget: 8192,
        });
        assert_eq!(app.focused_target_agent_id().as_deref(), Some("task-3"));
    }

    #[tokio::test]
    async fn model_picker_modal_renders_and_filters_on_typing_qwen_without_closing() {
        let backend = TestBackend::new(130, 38);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut app = MultiWindowApp::new_interactive(
            "/Users/dev/cardmarket".into(),
            "ollama/qwen3.5:9b".into(),
            true,
            None,
        );
        app.ingest_event(SessionEvent::ModelsCatalogLoaded {
            items: vec![
                chamfer_core::ModelPickerItem {
                    spec: "vllm/chamfer-qwen2.5-coder-7b-v1".into(),
                    detail: "★ RECOMMENDED (16GB Default) · 3.99 GiB · 35.3 tok/s (2× Speculative GEMM) [Cached · $0]".into(),
                },
                chamfer_core::ModelPickerItem {
                    spec: "ollama/gemma4:e4b".into(),
                    detail: "Local Ollama · 9.4 GB · $0.00".into(),
                },
                chamfer_core::ModelPickerItem {
                    spec: "ollama/qwen3.5:9b".into(),
                    detail: "Local Ollama · 7.64 GB · mlx · $0.00 [WARM IN RAM]".into(),
                },
            ],
            active_model: "ollama/qwen3.5:9b".into(),
        });
        assert!(matches!(
            app.modal,
            ActiveModal::ModelPicker {
                selected_idx: 2,
                ..
            }
        ));

        terminal.draw(|f| app.render(f)).unwrap();
        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(rendered.contains("Select Active Model / Cascade"));
        assert!(rendered.contains("[CHAMFER ★]"));
        assert!(rendered.contains("★ RECOMMENDED"));
        assert!(rendered.contains("ollama/qwen3.5:9b"));
        assert!(rendered.contains("ACTIVE"));

        // Typing 'q' inside ModelPicker filters for "qwen" instead of closing the modal!
        let (tx, _rx) = mpsc::channel(4);
        handle_keypress(
            &mut app,
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE),
            &tx,
        )
        .await;
        assert!(matches!(app.modal, ActiveModal::ModelPicker { .. }));
        terminal.draw(|f| app.render(f)).unwrap();
        let filtered_render: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(filtered_render.contains("Filter: q"));
        assert!(filtered_render.contains("ollama/qwen3.5:9b"));
        assert!(!filtered_render.contains("ollama/gemma4:e4b"));
    }

    #[tokio::test]
    async fn prompt_editor_supports_autocomplete_multiline_paste_and_smart_ctrl_c() {
        let mut app = MultiWindowApp::new_interactive(
            "/Users/dev/repo".into(),
            "ollama/qwen3.5:4b".into(),
            true,
            None,
        );
        app.ingest_event(SessionEvent::AgentSpawned {
            agent_id: "main".into(),
            role: "Main Agent".into(),
            model: "ollama/qwen3.5:4b".into(),
            worktree_path: "/Users/dev/repo".into(),
            branch: "main".into(),
            token_budget: 8192,
        });
        app.ingest_event(SessionEvent::WorkspaceFilesLoaded {
            files: vec!["src/client.rs".into(), "src/router.rs".into()],
        });

        let (tx, mut rx) = mpsc::channel(8);

        // 1) Typing `/` opens Slash-Command Palette; Tab completes `/model `
        for ch in ['/', 'm', 'o'] {
            handle_keypress(
                &mut app,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &tx,
            )
            .await;
        }
        assert!(app.autocomplete.is_open());
        handle_keypress(
            &mut app,
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            &tx,
        )
        .await;
        assert_eq!(app.prompt_buffer, "/model ");

        // 2) First Ctrl+C clears non-empty prompt without quitting!
        handle_keypress(
            &mut app,
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &tx,
        )
        .await;
        assert!(app.prompt_buffer.is_empty());
        assert!(!app.should_quit);

        // 3) `@` fuzzy file autocomplete completes `@src/client.rs ` without stealing window focus
        app.insert_paste("Fix @cli");
        assert!(app.autocomplete.is_open());
        handle_keypress(
            &mut app,
            KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
            &tx,
        )
        .await;
        assert_eq!(app.prompt_buffer, "Fix @src/client.rs ");

        // 4) Multi-line paste preserves newlines instead of prematurely submitting!
        app.insert_paste("line1\r\nline2");
        assert!(app.prompt_buffer.contains("line1\nline2"));
        assert!(rx.try_recv().is_err());

        // 5) Ctrl+C on empty prompt while `main` is busy sends `CancelAgent { agent_id: "main" }`
        app.prompt_buffer.clear();
        app.prompt_cursor = 0;
        app.ingest_event(SessionEvent::AgentStageChanged {
            agent_id: "main".into(),
            stage: AgentStage::Generating,
        });
        handle_keypress(
            &mut app,
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &tx,
        )
        .await;
        assert!(!app.should_quit);
        let cmd = rx.try_recv().expect("CancelAgent command");
        assert!(matches!(cmd, ControlCommand::CancelAgent { ref agent_id } if agent_id == "main"));
    }

    #[test]
    fn markdown_styler_renders_bullets_and_headings_distinct_from_red_diff_deletions() {
        let th = ChamferTheme::truecolor();
        let md_lines = markdown::render_markdown_lines(
            "# Overview\n- Uses `NativeOsSandbox` safely\n- Zero tool bloat",
            &th,
        );
        assert_eq!(md_lines.len(), 3);
        // Bullet lines must use brand accent `•`, never `diff_del_fg`!
        for ln in &md_lines[1..] {
            assert!(ln.spans[0].content.contains("•"));
            assert_ne!(ln.spans[0].style.fg, Some(th.diff_del_fg));
        }

        let diff_lines = markdown::render_diff_lines(
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,2 +1,2 @@\n-old\n+new",
            &th,
        );
        assert!(
            diff_lines
                .iter()
                .any(|l| { l.spans.iter().any(|s| s.content.contains("src/lib.rs")) })
        );

        // Per-hunk staging badges `[✓ Stage]` and `[✗ Skip]` render cleanly
        let two_hunks = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,2 +1,2 @@\n-a\n+b\n@@ -10,2 +10,2 @@\n-c\n+d\n";
        assert_eq!(markdown::count_diff_hunks(two_hunks), 2);
        let staged_lines =
            markdown::render_diff_lines_with_staging(two_hunks, &[true, false], Some(1), &th);
        let flat: String = staged_lines
            .iter()
            .flat_map(|l| l.spans.iter().map(|s| s.content.as_ref()))
            .collect::<Vec<_>>()
            .join("");
        assert!(flat.contains("[✓ Stage 1/2]"));
        assert!(flat.contains("[✗ Skip  2/2]"));
    }
}
