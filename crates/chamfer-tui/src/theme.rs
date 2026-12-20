use ratatui::style::Color;

#[derive(Debug, Clone, Copy)]
pub struct ChamferTheme {
    pub no_color: bool,
    pub text_primary: Color,
    pub text_secondary: Color,
    pub text_dim: Color,
    pub surface_bar: Color,
    pub surface_code: Color,
    pub accent_brand: Color,
    pub target_border: Color,
    pub active_border: Color,
    pub idle_border: Color,
    pub pass_fg: Color,
    pub fail_fg: Color,
    pub warn_fg: Color,
    pub diff_add_fg: Color,
    pub diff_add_bg: Color,
    pub diff_del_fg: Color,
    pub diff_del_bg: Color,
    pub diff_hunk_fg: Color,
    pub pill_ollama_fg: Color,
    pub pill_vllm_fg: Color,
    pub pill_cloud_fg: Color,
    pub tok_sys: Color,
    pub tok_dream: Color,
    pub tok_repomap: Color,
    pub tok_deps: Color,
    pub tok_slices: Color,
    pub tok_spec: Color,
}

impl Default for ChamferTheme {
    fn default() -> Self {
        Self::detect()
    }
}

impl ChamferTheme {
    pub fn detect() -> Self {
        if std::env::var_os("NO_COLOR").is_some() {
            return Self::monochrome();
        }
        let colorterm = std::env::var("COLORTERM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        if colorterm.contains("truecolor") || colorterm.contains("24bit") {
            Self::truecolor()
        } else {
            Self::ansi256()
        }
    }

    pub fn truecolor() -> Self {
        Self {
            no_color: false,
            text_primary: Color::Reset,
            text_secondary: Color::Rgb(160, 174, 192),
            text_dim: Color::Rgb(100, 116, 139),
            surface_bar: Color::Rgb(24, 28, 39),
            surface_code: Color::Rgb(30, 36, 50),
            accent_brand: Color::Rgb(56, 189, 248),
            target_border: Color::Rgb(34, 211, 238),
            active_border: Color::Rgb(250, 204, 21),
            idle_border: Color::Rgb(71, 85, 105),
            pass_fg: Color::Rgb(74, 222, 128),
            fail_fg: Color::Rgb(248, 113, 113),
            warn_fg: Color::Rgb(251, 191, 36),
            diff_add_fg: Color::Rgb(134, 239, 172),
            diff_add_bg: Color::Rgb(16, 44, 28),
            diff_del_fg: Color::Rgb(252, 165, 165),
            diff_del_bg: Color::Rgb(52, 20, 26),
            diff_hunk_fg: Color::Rgb(125, 211, 252),
            pill_ollama_fg: Color::Rgb(74, 222, 128),
            pill_vllm_fg: Color::Rgb(216, 180, 254),
            pill_cloud_fg: Color::Rgb(147, 197, 253),
            tok_sys: Color::Rgb(148, 163, 184),
            tok_dream: Color::Rgb(192, 132, 252),
            tok_repomap: Color::Rgb(56, 189, 248),
            tok_deps: Color::Rgb(45, 212, 191),
            tok_slices: Color::Rgb(250, 204, 21),
            tok_spec: Color::Rgb(244, 114, 182),
        }
    }

    pub fn ansi256() -> Self {
        Self {
            no_color: false,
            text_primary: Color::Reset,
            text_secondary: Color::Indexed(248),
            text_dim: Color::Indexed(243),
            surface_bar: Color::Indexed(235),
            surface_code: Color::Indexed(236),
            accent_brand: Color::Indexed(75),
            target_border: Color::Indexed(44),
            active_border: Color::Indexed(220),
            idle_border: Color::Indexed(240),
            pass_fg: Color::Indexed(78),
            fail_fg: Color::Indexed(203),
            warn_fg: Color::Indexed(214),
            diff_add_fg: Color::Indexed(114),
            diff_add_bg: Color::Indexed(22),
            diff_del_fg: Color::Indexed(210),
            diff_del_bg: Color::Indexed(52),
            diff_hunk_fg: Color::Indexed(117),
            pill_ollama_fg: Color::Indexed(78),
            pill_vllm_fg: Color::Indexed(183),
            pill_cloud_fg: Color::Indexed(111),
            tok_sys: Color::Indexed(247),
            tok_dream: Color::Indexed(177),
            tok_repomap: Color::Indexed(75),
            tok_deps: Color::Indexed(43),
            tok_slices: Color::Indexed(220),
            tok_spec: Color::Indexed(211),
        }
    }

    pub fn monochrome() -> Self {
        Self {
            no_color: true,
            text_primary: Color::Reset,
            text_secondary: Color::Reset,
            text_dim: Color::Reset,
            surface_bar: Color::Reset,
            surface_code: Color::Reset,
            accent_brand: Color::Reset,
            target_border: Color::Reset,
            active_border: Color::Reset,
            idle_border: Color::Reset,
            pass_fg: Color::Reset,
            fail_fg: Color::Reset,
            warn_fg: Color::Reset,
            diff_add_fg: Color::Reset,
            diff_add_bg: Color::Reset,
            diff_del_fg: Color::Reset,
            diff_del_bg: Color::Reset,
            diff_hunk_fg: Color::Reset,
            pill_ollama_fg: Color::Reset,
            pill_vllm_fg: Color::Reset,
            pill_cloud_fg: Color::Reset,
            tok_sys: Color::Reset,
            tok_dream: Color::Reset,
            tok_repomap: Color::Reset,
            tok_deps: Color::Reset,
            tok_slices: Color::Reset,
            tok_spec: Color::Reset,
        }
    }
}
