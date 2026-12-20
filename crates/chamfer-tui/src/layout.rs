use ratatui::layout::{Constraint, Direction, Layout, Rect};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindowLayoutMode {
    #[default]
    BspGrid,
    MasterStack,
    Zoomed,
}

impl WindowLayoutMode {
    pub fn next(self) -> Self {
        match self {
            Self::BspGrid => Self::MasterStack,
            Self::MasterStack => Self::Zoomed,
            Self::Zoomed => Self::BspGrid,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BspGrid => "BSP-TILING",
            Self::MasterStack => "MASTER-STACK",
            Self::Zoomed => "ZOOMED",
        }
    }
}

/// Computes exact sub-window `Rect` allocations for `count` simultaneous agent windows
/// inside a single terminal without needing `tmux` or `zellij`.
pub fn compute_window_rects(
    area: Rect,
    count: usize,
    focused_idx: usize,
    mode: WindowLayoutMode,
) -> Vec<(usize, Rect)> {
    if count == 0 {
        return Vec::new();
    }
    let clamped_focus = focused_idx.min(count - 1);
    if count == 1 || mode == WindowLayoutMode::Zoomed {
        return vec![(clamped_focus, area)];
    }

    match mode {
        WindowLayoutMode::Zoomed => vec![(clamped_focus, area)],
        WindowLayoutMode::MasterStack => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(64), Constraint::Percentage(36)])
                .split(area);
            let mut out = vec![(clamped_focus, cols[0])];
            let others: Vec<usize> = (0..count).filter(|&i| i != clamped_focus).collect();
            let ratio = (100 / others.len().max(1)) as u16;
            let constraints: Vec<Constraint> = others
                .iter()
                .map(|_| Constraint::Percentage(ratio))
                .collect();
            let stack_rects = Layout::default()
                .direction(Direction::Vertical)
                .constraints(constraints)
                .split(cols[1]);
            for (idx, r) in others.into_iter().zip(stack_rects.iter().copied()) {
                out.push((idx, r));
            }
            out.sort_by_key(|(idx, _)| *idx);
            out
        }
        WindowLayoutMode::BspGrid => {
            // On narrow 80x24 terminals with 3+ panes, fall back to a vertical focused master
            // above stacked compact panes so the active window always retains readable viewport width.
            if count >= 3 && (area.width < 88 || area.height < 18) {
                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
                    .split(area);
                let mut out = vec![(clamped_focus, rows[0])];
                let others: Vec<usize> = (0..count).filter(|&i| i != clamped_focus).collect();
                let ratio = (100 / others.len().max(1)) as u16;
                let constraints: Vec<Constraint> = others
                    .iter()
                    .map(|_| Constraint::Percentage(ratio))
                    .collect();
                let stack_rects = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints(constraints)
                    .split(rows[1]);
                for (idx, r) in others.into_iter().zip(stack_rects.iter().copied()) {
                    out.push((idx, r));
                }
                out.sort_by_key(|(idx, _)| *idx);
                return out;
            }
            let indices: Vec<usize> = (0..count).collect();
            let mut out = Vec::with_capacity(count);
            bsp_partition(area, &indices, 0, &mut out);
            out
        }
    }
}

fn bsp_partition(area: Rect, indices: &[usize], depth: usize, out: &mut Vec<(usize, Rect)>) {
    if indices.is_empty() {
        return;
    }
    if indices.len() == 1 {
        out.push((indices[0], area));
        return;
    }

    let mid = indices.len() / 2;
    let left_ratio = ((mid * 100) / indices.len()) as u16;
    let right_ratio = 100u16.saturating_sub(left_ratio);

    // Choose split orientation based on terminal aspect ratio (characters are ~2x taller than wide)
    let dir = if area.width >= area.height.saturating_mul(2) || depth.is_multiple_of(2) {
        Direction::Horizontal
    } else {
        Direction::Vertical
    };

    let chunks = Layout::default()
        .direction(dir)
        .constraints([
            Constraint::Percentage(left_ratio),
            Constraint::Percentage(right_ratio),
        ])
        .split(area);

    bsp_partition(chunks[0], &indices[..mid], depth + 1, out);
    bsp_partition(chunks[1], &indices[mid..], depth + 1, out);
}
