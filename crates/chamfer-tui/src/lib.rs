pub mod app;
pub mod launcher;
pub mod layout;

pub use app::{ActiveModal, AgentPaneState, MultiWindowApp, run_interactive_tui};
pub use launcher::{
    DetectedTerminal, build_popout_window_command, detect_host_terminal, spawn_popout_os_window,
};
pub use layout::{WindowLayoutMode, compute_window_rects};

#[cfg(test)]
mod tests {
    use super::*;
    use chamfer_core::{SessionEvent, TokenBreakdown};
    use ratatui::{Terminal, backend::TestBackend, layout::Rect};
    use std::path::Path;

    #[test]
    fn bsp_tiling_allocates_non_overlapping_windows_for_4_swarm_agents() {
        let screen = Rect::new(0, 0, 160, 48);
        let rects = compute_window_rects(screen, 4, 0, WindowLayoutMode::BspGrid);
        assert_eq!(rects.len(), 4);
        for (_, r) in &rects {
            assert!(r.width >= 40);
            assert!(r.height >= 20);
        }
        // Verify pairwise non-overlap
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

        // Open Verbatim Wire Inspector modal `[i]`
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
        assert!(rendered.contains("Task Prompt"));
        assert!(rendered.contains("Add retry backoff to @src/client.rs"));
    }

    #[test]
    fn model_picker_modal_renders_live_ollama_and_cloud_catalog() {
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
                    spec: "ollama/qwen3.5:4b".into(),
                    detail: "Local Ollama · 3.97 GB · mlx · fast · $0.00".into(),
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
                selected_idx: 1,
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
        assert!(rendered.contains("ollama/qwen3.5:4b"));
        assert!(rendered.contains("ACTIVE"));
    }
}
