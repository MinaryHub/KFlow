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
    // Arrows, box drawing and math signs that the proportional fonts lack
    for name in ["IBMPlexMono", "Hack"] {
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push(name.to_owned());
    }

    ctx.set_fonts(fonts);
}

/// Semantic color tokens shared by every KFlow panel, card, HUD and chart.
///
/// Surfaces step up in lightness (dark) / stay white with soft borders (light):
/// `bg_app` (window backdrop) < `bg_panel` (side/top bars) < `bg_card` (cards, popups)
/// < `bg_elevated` (hover / inputs inside cards).
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub bg_app: Color32,
    pub bg_panel: Color32,
    pub bg_card: Color32,
    pub bg_elevated: Color32,
    pub border: Color32,
    pub border_strong: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    pub text_faint: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    /// Low-alpha accent wash for selected rows / active chips
    pub accent_soft: Color32,
    /// Text drawn on top of solid `accent` / status fills
    pub on_accent: Color32,
    pub info: Color32,
    pub safe: Color32,
    pub caution: Color32,
    pub critical: Color32,
    /// Translucent floating HUD card fill over the 3D viewport
    pub hud_fill: Color32,
    pub shadow: Color32,
    pub dark: bool,
}

impl Palette {
    pub fn dark() -> Self {
        Self {
            bg_app: Color32::from_rgb(13, 16, 22),
            bg_panel: Color32::from_rgb(19, 23, 30),
            bg_card: Color32::from_rgb(26, 31, 40),
            bg_elevated: Color32::from_rgb(34, 40, 52),
            border: Color32::from_rgb(43, 50, 63),
            border_strong: Color32::from_rgb(64, 74, 92),
            text: Color32::from_rgb(230, 235, 243),
            text_muted: Color32::from_rgb(150, 161, 179),
            text_faint: Color32::from_rgb(133, 144, 163),
            accent: Color32::from_rgb(34, 176, 184), // crisp aerodynamic teal-cyan
            accent_hover: Color32::from_rgb(52, 198, 206),
            accent_soft: Color32::from_rgba_unmultiplied(34, 176, 184, 40),
            on_accent: Color32::from_rgb(8, 16, 22),
            info: Color32::from_rgb(96, 165, 250),
            safe: Color32::from_rgb(52, 199, 129),
            caution: Color32::from_rgb(240, 172, 52),
            critical: Color32::from_rgb(244, 110, 104),
            hud_fill: Color32::from_rgba_unmultiplied(22, 27, 36, 222),
            shadow: Color32::from_black_alpha(110),
            dark: true,
        }
    }

    pub fn light() -> Self {
        Self {
            bg_app: Color32::from_rgb(236, 240, 245),
            bg_panel: Color32::from_rgb(246, 248, 251),
            bg_card: Color32::from_rgb(255, 255, 255),
            bg_elevated: Color32::from_rgb(240, 243, 248),
            border: Color32::from_rgb(218, 224, 233),
            border_strong: Color32::from_rgb(186, 196, 210),
            text: Color32::from_rgb(22, 28, 38),
            text_muted: Color32::from_rgb(88, 100, 118),
            text_faint: Color32::from_rgb(100, 111, 129),
            accent: Color32::from_rgb(10, 118, 131),
            accent_hover: Color32::from_rgb(8, 102, 114),
            accent_soft: Color32::from_rgba_unmultiplied(10, 118, 131, 32),
            on_accent: Color32::WHITE,
            info: Color32::from_rgb(37, 99, 235),
            safe: Color32::from_rgb(16, 122, 74),
            caution: Color32::from_rgb(158, 94, 4),
            critical: Color32::from_rgb(196, 44, 44),
            hud_fill: Color32::from_rgba_unmultiplied(255, 255, 255, 232),
            shadow: Color32::from_black_alpha(38),
            dark: false,
        }
    }

    /// Semi-transparent tint of `c` suitable for status banners / pills backgrounds.
    pub fn tint(&self, c: Color32) -> Color32 {
        let a = if self.dark { 38 } else { 30 };
        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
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
    vis.window_stroke = Stroke::new(1.0, pal.border);
    vis.faint_bg_color = if dark {
        Color32::from_rgb(30, 36, 46)
    } else {
        Color32::from_rgb(246, 248, 251)
    };
    vis.extreme_bg_color = if dark {
        Color32::from_rgb(14, 17, 23)
    } else {
        Color32::from_rgb(250, 251, 253)
    };
    vis.code_bg_color = pal.bg_elevated;
    vis.hyperlink_color = pal.info;
    vis.warn_fg_color = pal.caution;
    vis.error_fg_color = pal.critical;
    vis.selection.bg_fill = pal.accent.gamma_multiply(if dark { 0.38 } else { 0.22 });
    vis.selection.stroke = Stroke::new(1.0, pal.accent);

    let radius = if touch_mode { 9 } else { 6 };
    let w = &mut vis.widgets;
    w.noninteractive.bg_fill = pal.bg_card;
    w.noninteractive.weak_bg_fill = pal.bg_card;
    w.noninteractive.bg_stroke = Stroke::new(1.0, pal.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, pal.text);
    w.noninteractive.corner_radius = CornerRadius::same(radius);

    w.inactive.bg_fill = pal.bg_elevated;
    w.inactive.weak_bg_fill = pal.bg_elevated;
    w.inactive.bg_stroke = Stroke::new(1.0, pal.border);
    w.inactive.fg_stroke = Stroke::new(1.0, pal.text);
    w.inactive.corner_radius = CornerRadius::same(radius);

    w.hovered.bg_fill = if dark {
        Color32::from_rgb(44, 52, 66)
    } else {
        Color32::from_rgb(230, 235, 242)
    };
    w.hovered.weak_bg_fill = w.hovered.bg_fill;
    w.hovered.bg_stroke = Stroke::new(1.0, pal.accent.gamma_multiply(0.8));
    w.hovered.fg_stroke = Stroke::new(1.5, pal.text);
    w.hovered.corner_radius = CornerRadius::same(radius);
    w.hovered.expansion = 0.0;

    w.active.bg_fill = pal.accent.gamma_multiply(if dark { 0.55 } else { 0.30 });
    w.active.weak_bg_fill = w.active.bg_fill;
    w.active.bg_stroke = Stroke::new(1.0, pal.accent);
    w.active.fg_stroke = Stroke::new(1.5, pal.text);
    w.active.corner_radius = CornerRadius::same(radius);
    w.active.expansion = 0.0;

    w.open.bg_fill = pal.bg_elevated;
    w.open.weak_bg_fill = pal.bg_elevated;
    w.open.bg_stroke = Stroke::new(1.0, pal.accent);
    w.open.fg_stroke = Stroke::new(1.0, pal.text);
    w.open.corner_radius = CornerRadius::same(radius);

    vis.window_corner_radius = CornerRadius::same(if touch_mode { 14 } else { 10 });
    vis.menu_corner_radius = CornerRadius::same(if touch_mode { 10 } else { 8 });
    vis.window_shadow = egui::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: pal.shadow,
    };
    vis.popup_shadow = egui::Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: pal.shadow,
    };
    vis.striped = true;
    vis.slider_trailing_fill = true;
    vis.collapsing_header_frame = false;
    vis.indent_has_left_vline = true;

    style.visuals = vis;
    style.spacing.window_margin = egui::Margin::same(if touch_mode { 14 } else { 12 });
    style.spacing.menu_margin = egui::Margin::same(if touch_mode { 10 } else { 7 });
    style.spacing.combo_height = 320.0;
    if touch_mode {
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 8.0);
        style.spacing.interact_size = egui::vec2(42.0, 36.0);
        style.spacing.slider_width = 148.0;
        style.spacing.slider_rail_height = 12.0;
        style.spacing.scroll.bar_width = 10.0;
        style.spacing.icon_width = 18.0;
        style.spacing.icon_width_inner = 10.0;
    } else {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size = egui::vec2(36.0, 22.0);
        style.spacing.slider_width = 120.0;
        style.spacing.slider_rail_height = 6.0;
        style.spacing.scroll.bar_width = 8.0;
        style.spacing.icon_width = 15.0;
        style.spacing.icon_width_inner = 8.0;
    }
    // Room of its own for the scroll bar, so that it does not cover the cards
    style.spacing.scroll.floating_allocated_width = 7.0;
    style.spacing.scroll.foreground_color = false;
    style.interaction.tooltip_delay = 0.35;
    style.interaction.show_tooltips_only_when_still = false;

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

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG contrast ratio of two opaque colours.
    fn contrast(a: Color32, b: Color32) -> f32 {
        let lum = |c: Color32| {
            let [r, g, b, _] = egui::Rgba::from(c).to_array();
            0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
        };
        lum(a).max(lum(b)) / lum(a).min(lum(b))
    }

    #[test]
    fn text_is_readable_in_both_themes() {
        for pal in [Palette::dark(), Palette::light()] {
            let texts = [
                pal.text, pal.text_muted, pal.text_faint, pal.accent, pal.info, pal.safe,
                pal.caution, pal.critical,
            ];
            for surface in [pal.bg_panel, pal.bg_card, pal.bg_elevated] {
                for text in texts {
                    let c = contrast(text, surface);
                    assert!(c >= 4.5, "{text:?} on {surface:?}: {c:.2} (dark {})", pal.dark);
                }
            }
            for fill in [pal.accent, pal.safe, pal.caution, pal.critical, pal.info] {
                let c = contrast(pal.on_accent, fill);
                assert!(c >= 4.5, "label on {fill:?}: {c:.2} (dark {})", pal.dark);
            }
        }
    }

    /// Every character in the UI sources has a glyph (no empty boxes on screen).
    #[test]
    fn fonts_cover_every_character_of_the_ui() {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        let sources = [
            include_str!("ui.rs"),
            include_str!("app.rs"),
            include_str!("playback.rs"),
            include_str!("../../../crates/kflow-model/src/i18n.rs"),
            include_str!("../../../crates/kflow-model/src/presets.rs"),
            include_str!("../../../crates/kflow-model/src/project.rs"),
            include_str!("../../../crates/kflow-model/src/materials.rs"),
            include_str!("../../../crates/kflow-solver/src/post.rs"),
            include_str!("../../../crates/kflow-solver/src/sweep.rs"),
            include_str!("../../../crates/kflow-solver/src/benchmarks.rs"),
        ];
        let chars: std::collections::BTreeSet<char> =
            sources.iter().flat_map(|s| s.chars()).filter(|c| !c.is_ascii()).collect();
        let _ = ctx.run_ui(egui::RawInput::default(), |_| {});
        // Where the character's picture sits in the font atlas; missing ones share one picture
        let picture = |c: char| {
            let font = egui::FontId::proportional(14.0);
            let galley =
                ctx.fonts_mut(|f| f.layout_no_wrap(c.to_string(), font, Color32::WHITE));
            let uv = galley.rows[0].glyphs[0].uv_rect;
            (uv.min, uv.max)
        };
        let placeholder = picture('\u{e123}');
        let missing: Vec<char> = chars.into_iter().filter(|&c| picture(c) == placeholder).collect();
        assert!(missing.is_empty(), "no glyph for {missing:?}");
    }
}
