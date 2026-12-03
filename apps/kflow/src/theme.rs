//! Bundled Korean/Latin Pretendard + IBM Plex Mono font installation and refined
//! engineering dark/light themes for KFlow (`egui 0.35`).

use std::sync::Arc;

use egui::{Color32, CornerRadius, Stroke, Style, Visuals};

pub const PRETENDARD_FONT: &[u8] =
    include_bytes!("../../../assets/fonts/Pretendard-Regular.subset.ttf");
pub const PLEX_MONO_FONT: &[u8] =
    include_bytes!("../../../assets/fonts/IBMPlexMono-Regular.ttf");

pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "Pretendard".to_owned(),
        Arc::new(egui::FontData::from_static(PRETENDARD_FONT)),
    );
    fonts.font_data.insert(
        "IBMPlexMono".to_owned(),
        Arc::new(egui::FontData::from_static(PLEX_MONO_FONT)),
    );

    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, "Pretendard".to_owned());
    }
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .insert(0, "IBMPlexMono".to_owned());

    ctx.set_fonts(fonts);
}

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg_panel: Color32,
    pub bg_card: Color32,
    pub border: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub safe: Color32,
    pub caution: Color32,
    pub critical: Color32,
}

impl Palette {
    pub fn dark() -> Self {
        Self {
            bg_panel: Color32::from_rgb(20, 24, 31),
            bg_card: Color32::from_rgb(28, 33, 43),
            border: Color32::from_rgb(48, 56, 70),
            text: Color32::from_rgb(232, 237, 244),
            text_muted: Color32::from_rgb(148, 160, 178),
            accent: Color32::from_rgb(38, 178, 184), // crisp aerodynamic teal-cyan (not purple!)
            safe: Color32::from_rgb(46, 196, 126),
            caution: Color32::from_rgb(242, 174, 48),
            critical: Color32::from_rgb(235, 84, 78),
        }
    }

    pub fn light() -> Self {
        Self {
            bg_panel: Color32::from_rgb(244, 246, 250),
            bg_card: Color32::from_rgb(255, 255, 255),
            border: Color32::from_rgb(212, 219, 229),
            text: Color32::from_rgb(24, 30, 40),
            text_muted: Color32::from_rgb(94, 106, 124),
            accent: Color32::from_rgb(14, 134, 148),
            safe: Color32::from_rgb(22, 152, 92),
            caution: Color32::from_rgb(196, 126, 14),
            critical: Color32::from_rgb(204, 52, 52),
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, dark: bool) -> Palette {
    apply_theme_mode(ctx, dark, cfg!(target_os = "android"))
}

pub fn apply_theme_mode(ctx: &egui::Context, dark: bool, touch_mode: bool) -> Palette {
    let pal = if dark {
        Palette::dark()
    } else {
        Palette::light()
    };
    let mut style: Style = (*ctx.global_style()).clone();
    let mut vis = if dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };

    vis.panel_fill = pal.bg_panel;
    vis.window_fill = pal.bg_card;
    vis.extreme_bg_color = if dark {
        Color32::from_rgb(14, 17, 22)
    } else {
        Color32::from_rgb(234, 238, 244)
    };
    vis.selection.bg_fill = pal.accent.linear_multiply(0.32);
    vis.selection.stroke = Stroke::new(1.0, pal.accent);
    vis.widgets.noninteractive.bg_stroke = Stroke::new(1.0, pal.border);
    let radius = if touch_mode { 9 } else { 6 };
    vis.widgets.inactive.corner_radius = CornerRadius::same(radius);
    vis.widgets.hovered.corner_radius = CornerRadius::same(radius);
    vis.widgets.active.corner_radius = CornerRadius::same(radius);

    style.visuals = vis;
    if touch_mode {
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 8.0);
        style.spacing.interact_size = egui::vec2(42.0, 36.0);
        style.spacing.slider_width = 148.0;
        style.spacing.slider_rail_height = 12.0;
        style.spacing.scroll.bar_width = 10.0;
    } else {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size = egui::vec2(36.0, 22.0);
        style.spacing.slider_width = 110.0;
        style.spacing.slider_rail_height = 7.0;
        style.spacing.scroll.bar_width = 8.0;
    }

    for (ts, fid) in style.text_styles.iter_mut() {
        fid.size = if touch_mode {
            match ts {
                egui::TextStyle::Small => 12.0,
                egui::TextStyle::Body | egui::TextStyle::Button => 14.5,
                egui::TextStyle::Monospace => 13.0,
                egui::TextStyle::Heading => 18.5,
                egui::TextStyle::Name(_) => fid.size.max(13.0),
            }
        } else {
            match ts {
                egui::TextStyle::Small => 11.5,
                egui::TextStyle::Body | egui::TextStyle::Button => 13.5,
                egui::TextStyle::Monospace => 12.5,
                egui::TextStyle::Heading => 17.5,
                egui::TextStyle::Name(_) => fid.size.max(12.0),
            }
        };
    }

    ctx.set_global_style(style);
    pal
}
