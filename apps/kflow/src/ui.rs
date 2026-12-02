//! Beginner-friendly 6-step CFD/Thermal workflow UI + Expert controls + Floating 3D Viewport HUD.

use egui::{Align, Color32, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, Vec2};
use kflow_model::{
    builtin_fluids, help_topic, list_presets, parse_quantity, FaceBoundary, FaceId, GridPreset,
    Language, PartRole, PartShape, PartThermalMode, Project, QuantityKind, SolidMaterial,
    SolverBackendPref, TurbulenceModel, WarningSeverity,
};
use kflow_render::{OrbitCamera, PartShadeMode, SliceAxis, ViewportSettings};
use kflow_solver::{
    ColormapKind, FieldKind, GridStudyRow, PointProbe, ProbeHistoryPoint, ResidualPoint,
    SafetyVerdict, SimulationSummary, SweepParam, SweepRow,
};

use crate::theme::Palette;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WizardStep {
    ModelKreate = 0,
    FluidDomain = 1,
    BoundaryHeat = 2,
    PhysicsSolver = 3,
    RunMonitor = 4,
    ResultsReport = 5,
}

impl WizardStep {
    pub const ALL: [Self; 6] = [
        Self::ModelKreate,
        Self::FluidDomain,
        Self::BoundaryHeat,
        Self::PhysicsSolver,
        Self::RunMonitor,
        Self::ResultsReport,
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::ModelKreate, true) => "1. 모델·Kreate",
            (Self::ModelKreate, false) => "1. Model",
            (Self::FluidDomain, true) => "2. 유체·격자",
            (Self::FluidDomain, false) => "2. Fluid",
            (Self::BoundaryHeat, true) => "3. 경계·발열",
            (Self::BoundaryHeat, false) => "3. Thermal",
            (Self::PhysicsSolver, true) => "4. 난류·물리",
            (Self::PhysicsSolver, false) => "4. Physics",
            (Self::RunMonitor, true) => "5. 실행·센서",
            (Self::RunMonitor, false) => "5. Run",
            (Self::ResultsReport, true) => "6. 결과·스윕",
            (Self::ResultsReport, false) => "6. Results",
        }
    }
}

pub enum UiAction {
    LoadPreset(String),
    OpenFileDialog,
    SaveProjectDialog,
    ExportDialog(&'static str),
    KreateImportLive { selected_only: bool },
    KreateSendStreamlines,
    KreateToggleSession,
    RebuildSolver,
    StepOnce(usize),
    ResetSolver,
    Undo,
    Redo,
    FitCamera,
    StandardView(&'static str),
    ToggleTheme,
    PickPartAtUv([f32; 2], f32),
    ProbeAtUv([f32; 2], f32),
    PinActiveProbe,
    AddCenterProbe,
    RemoveProbe(u64),
    RunParametricSweep,
    ExportSweepCsv,
    RunGridStudy,
    ExportGridStudyCsv,
    ExportProbeHistoryCsv,
    CancelWorker,
    FixMmToMeters,
    MarkGeomDirty,
}

pub struct UiState {
    pub step: WizardStep,
    pub lang: Language,
    pub dark: bool,
    pub running: bool,
    pub steps_per_frame: usize,
    pub thermal_substeps: usize,
    pub show_sidebar: bool,
    pub kreate_session_addr: String,
    pub kreate_session_key: String,
    pub kreate_session_active: bool,
    pub kreate_status: String,
    pub status_banner: String,
    pub active_help: Option<&'static str>,
    pub expr_buf: String,
    pub bridge_port: Option<u16>,
    pub field_min: f32,
    pub field_max: f32,
    pub hotspot_pos: Option<[f32; 3]>,
    pub hotspot_temp_c: f32,
    pub can_undo: bool,
    pub can_redo: bool,
    pub probe_mode: bool,
    pub last_click_probe: Option<PointProbe>,
    pub sweep_param: SweepParam,
    pub sweep_values_str: String,
    pub sweep_steps: usize,
    pub sweep_results: Vec<SweepRow>,
    pub grid_steps: usize,
    pub grid_results: Vec<GridStudyRow>,
    pub worker_busy: Option<&'static str>,
    pub worker_progress: Option<(usize, usize)>,
    pub custom_mat_name: String,
    pub custom_mat_k_xy: f32,
    pub custom_mat_k_z: f32,
    pub custom_mat_rho: f32,
    pub custom_mat_cp: f32,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            step: WizardStep::ModelKreate,
            lang: Language::Ko,
            dark: true,
            running: true,
            steps_per_frame: 3,
            thermal_substeps: 4,
            show_sidebar: true,
            kreate_session_addr: "127.0.0.1:7878".into(),
            kreate_session_key: String::new(),
            kreate_session_active: false,
            kreate_status: String::new(),
            status_banner: "프리셋이 준비되었습니다 — '실행' 중 실시간 열·유동이 계산됩니다.".into(),
            active_help: None,
            expr_buf: String::new(),
            bridge_port: None,
            field_min: 20.0,
            field_max: 80.0,
            hotspot_pos: None,
            hotspot_temp_c: 0.0,
            can_undo: false,
            can_redo: false,
            probe_mode: false,
            last_click_probe: None,
            sweep_param: SweepParam::InletVelocity,
            sweep_values_str: SweepParam::InletVelocity.default_values_str().into(),
            sweep_steps: 80,
            sweep_results: Vec::new(),
            grid_steps: 70,
            grid_results: Vec::new(),
            worker_busy: None,
            worker_progress: None,
            custom_mat_name: "Custom PCB / Alloy".into(),
            custom_mat_k_xy: 35.0,
            custom_mat_k_z: 1.0,
            custom_mat_rho: 2200.0,
            custom_mat_cp: 950.0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_shell(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    view: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    summary: &SimulationSummary,
    history: &[ResidualPoint],
    probe_history: &[ProbeHistoryPoint],
    viewport_tex_id: egui::TextureId,
    actions: &mut Vec<UiAction>,
) -> Rect {
    let ko = state.lang.is_ko();
    let total_w = ui.max_rect().width();
    let narrow = total_w < 780.0;

    // Global keyboard shortcuts (Ctrl+Z / Ctrl+Y)
    if ui.input(|i| i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::Z))
        && state.can_undo
    {
        actions.push(UiAction::Undo);
    }
    if ui.input(|i| {
        i.modifiers.command
            && (i.key_pressed(egui::Key::Y)
                || (i.modifiers.shift && i.key_pressed(egui::Key::Z)))
    }) && state.can_redo
    {
        actions.push(UiAction::Redo);
    }

    // 1. Top Command Ribbon
    egui::Panel::top("kflow_top_bar")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin::symmetric(12, 8))
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if narrow {
                    let toggle_lbl = if state.show_sidebar { "✕ 패널" } else { "☰ 설정" };
                    if ui.button(toggle_lbl).clicked() {
                        state.show_sidebar = !state.show_sidebar;
                    }
                }

                ui.label(
                    RichText::new("KFlow")
                        .strong()
                        .size(17.0)
                        .color(pal.accent),
                );
                ui.label(
                    RichText::new(if ko { "3D 열·유체 시뮬레이터" } else { "3D CFD & Thermal" })
                        .size(12.5)
                        .color(pal.text_muted),
                );
                ui.separator();

                // Play / Pause + Step + Reset + Undo / Redo
                let run_btn = if state.running {
                    egui::Button::new(
                        RichText::new(if ko { "⏸ 일시정지" } else { "⏸ Pause" })
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(pal.caution)
                } else {
                    egui::Button::new(
                        RichText::new(if ko { "▶ 해석 실행" } else { "▶ Run" })
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(pal.accent)
                };
                if ui.add(run_btn).clicked() {
                    state.running = !state.running;
                }
                if ui.button(if ko { "+50 스텝" } else { "+50 Steps" }).clicked() {
                    actions.push(UiAction::StepOnce(50));
                }
                if ui.button(if ko { "↺ 초기화" } else { "↺ Reset" }).clicked() {
                    actions.push(UiAction::ResetSolver);
                }
                if ui
                    .add_enabled(state.can_undo, egui::Button::new("↩"))
                    .on_hover_text(if ko { "실행 취소 (Ctrl+Z)" } else { "Undo (Ctrl+Z)" })
                    .clicked()
                {
                    actions.push(UiAction::Undo);
                }
                if ui
                    .add_enabled(state.can_redo, egui::Button::new("↪"))
                    .on_hover_text(if ko { "다시 실행 (Ctrl+Y)" } else { "Redo (Ctrl+Y)" })
                    .clicked()
                {
                    actions.push(UiAction::Redo);
                }

                ui.separator();

                // Quick Preset Picker
                egui::ComboBox::from_id_salt("top_preset")
                    .selected_text(format!("📦 {}", project.name))
                    .width(if narrow { 170.0 } else { 240.0 })
                    .show_ui(ui, |ui| {
                        for p in list_presets() {
                            let title = if ko { p.title_ko } else { p.title_en };
                            let selected = project.preset_id.as_deref() == Some(p.id);
                            if ui.selectable_label(selected, title).clicked() {
                                actions.push(UiAction::LoadPreset(p.id.to_string()));
                            }
                        }
                    });

                if !narrow {
                    if ui.button(if ko { "📂 열기" } else { "📂 Open" }).clicked() {
                        actions.push(UiAction::OpenFileDialog);
                    }
                    if ui.button(if ko { "💾 저장" } else { "💾 Save" }).clicked() {
                        actions.push(UiAction::SaveProjectDialog);
                    }
                    if ui
                        .button(if ko { "🔗 Kreate 가져오기" } else { "🔗 Pull Kreate" })
                        .on_hover_text(if ko {
                            "실행 중인 Kreate의 3D 모델을 즉시 불러옵니다"
                        } else {
                            "Pull live 3D geometry from running Kreate"
                        })
                        .clicked()
                    {
                        actions.push(UiAction::KreateImportLive {
                            selected_only: false,
                        });
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .button(if state.dark { "☀" } else { "🌙" })
                        .on_hover_text(if ko { "라이트 / 다크 테마 전환" } else { "Toggle Theme" })
                        .clicked()
                    {
                        actions.push(UiAction::ToggleTheme);
                    }
                    if ui.button(if ko { "EN" } else { "한국어" }).clicked() {
                        state.lang = if ko { Language::En } else { Language::Ko };
                    }
                    // Safety Verdict Pill
                    let v_col = verdict_color(summary.overall_verdict, pal);
                    Frame::NONE
                        .fill(v_col.linear_multiply(0.18))
                        .stroke(Stroke::new(1.0, v_col))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} · {:.1} °C",
                                    summary.overall_verdict.label(ko),
                                    summary.max_temp_c
                                ))
                                .size(12.0)
                                .strong()
                                .color(v_col),
                            );
                        });
                });
            });
        });

    // 2. Bottom Status Bar
    egui::Panel::bottom("kflow_status_bar")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin::symmetric(12, 5))
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Step {}  |  t = {:.2} s  |  {}×{}×{} ({:.2} mm)  |  {}",
                        summary.steps,
                        summary.sim_time_s,
                        summary.grid_dims[0],
                        summary.grid_dims[1],
                        summary.grid_dims[2],
                        summary.cell_size_mm,
                        summary.backend_name
                    ))
                    .monospace()
                    .size(11.5)
                    .color(pal.text_muted),
                );
                if summary.converged {
                    ui.separator();
                    ui.label(
                        RichText::new(if ko { "✅ 수렴 완료" } else { "✅ Converged" })
                            .strong()
                            .size(11.5)
                            .color(pal.safe),
                    );
                }
                if let Some(port) = state.bridge_port {
                    ui.separator();
                    ui.label(
                        RichText::new(format!("MCP Bridge :{}", port))
                            .monospace()
                            .size(11.5)
                            .color(pal.accent),
                    );
                }
                if !state.status_banner.is_empty() {
                    ui.separator();
                    ui.label(RichText::new(&state.status_banner).size(11.5).color(pal.text));
                }
            });
        });

    // 3. Left Guided 6-Step Sidebar
    let show_side = if narrow { state.show_sidebar } else { true };
    if show_side {
        let side_w = if narrow {
            (total_w * 0.86).clamp(280.0, 360.0)
        } else {
            355.0
        };
        egui::Panel::left("kflow_wizard_panel")
            .resizable(!narrow)
            .default_size(side_w)
            .min_size(280.0)
            .max_size(470.0)
            .frame(
                Frame::NONE
                    .fill(pal.bg_panel)
                    .inner_margin(Margin::same(10))
                    .stroke(Stroke::new(1.0, pal.border)),
            )
            .show(ui, |ui| {
                // 6-step navigation pills (2 rows of 3)
                egui::Grid::new("wizard_nav_grid")
                    .num_columns(3)
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        for (i, step) in WizardStep::ALL.iter().enumerate() {
                            let active = state.step == *step;
                            let btn = egui::Button::new(
                                RichText::new(step.label(ko))
                                    .size(12.0)
                                    .color(if active { Color32::WHITE } else { pal.text }),
                            )
                            .fill(if active { pal.accent } else { pal.bg_card })
                            .min_size(Vec2::new(98.0, 26.0));
                            if ui.add(btn).clicked() {
                                state.step = *step;
                            }
                            if i % 3 == 2 {
                                ui.end_row();
                            }
                        }
                    });
                ui.add_space(6.0);
                ui.separator();

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match state.step {
                        WizardStep::ModelKreate => {
                            draw_step_model_kreate(ui, pal, state, project, actions, ko);
                        }
                        WizardStep::FluidDomain => {
                            draw_step_fluid_domain(ui, pal, state, project, actions, ko);
                        }
                        WizardStep::BoundaryHeat => {
                            draw_step_boundary_heat(ui, pal, state, project, view, actions, ko);
                        }
                        WizardStep::PhysicsSolver => {
                            draw_step_physics(ui, pal, state, project, actions, ko);
                        }
                        WizardStep::RunMonitor => {
                            draw_step_run_monitor(
                                ui,
                                pal,
                                state,
                                project,
                                summary,
                                history,
                                probe_history,
                                actions,
                                ko,
                            );
                        }
                        WizardStep::ResultsReport => {
                            draw_step_results(ui, pal, state, project, summary, actions, ko);
                        }
                    });
            });
    }

    // 4. Central 3D Interactive Viewport + Floating HUD + Colorbar + Probe Card
    let mut viewport_rect = Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(640.0, 480.0));
    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(ui, |ui| {
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
            viewport_rect = rect;

            // Render the wgpu offscreen viewport texture cleanly
            ui.painter().image(
                viewport_tex_id,
                rect,
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );

            // Floating 3D Virtual Thermocouple Labels & Peak Hotspot Pill projected into screen-space
            {
                let aspect = rect.width() / rect.height().max(1.0);
                let painter = ui.painter().with_clip_rect(rect);
                if view.show_probes && !summary.probe_readings.is_empty() {
                    for pr in &summary.probe_readings {
                        if let Some(uv) = camera.project_to_uv(pr.probe.position, aspect) {
                            let px = rect.left() + uv[0] * rect.width();
                            let py = rect.top() + uv[1] * rect.height() - 18.0;
                            let text = format!("{}: {:.1} °C", pr.name, pr.probe.temperature_c);
                            let galley = painter.layout_no_wrap(
                                text,
                                egui::FontId::monospace(11.0),
                                Color32::WHITE,
                            );
                            let pad = Vec2::new(6.0, 3.0);
                            let pill = Rect::from_center_size(
                                egui::pos2(px, py),
                                galley.size() + pad * 2.0,
                            );
                            painter.rect_filled(
                                pill,
                                CornerRadius::same(4),
                                Color32::from_rgba_unmultiplied(15, 22, 34, 220),
                            );
                            painter.rect_stroke(
                                pill,
                                CornerRadius::same(4),
                                Stroke::new(1.0, pal.accent),
                                egui::StrokeKind::Outside,
                            );
                            painter.galley(pill.min + pad, galley, Color32::WHITE);
                        }
                    }
                }
                if view.show_hotspot {
                    if let Some(hp) = state.hotspot_pos {
                        if let Some(uv) = camera.project_to_uv(hp, aspect) {
                            let px = rect.left() + uv[0] * rect.width();
                            let py = rect.top() + uv[1] * rect.height() - 20.0;
                            let text = format!("Peak {:.1} °C", state.hotspot_temp_c);
                            let galley = painter.layout_no_wrap(
                                text,
                                egui::FontId::monospace(11.0),
                                Color32::WHITE,
                            );
                            let pad = Vec2::new(6.0, 3.0);
                            let pill = Rect::from_center_size(
                                egui::pos2(px, py),
                                galley.size() + pad * 2.0,
                            );
                            painter.rect_filled(
                                pill,
                                CornerRadius::same(4),
                                Color32::from_rgba_unmultiplied(150, 28, 22, 225),
                            );
                            painter.rect_stroke(
                                pill,
                                CornerRadius::same(4),
                                Stroke::new(1.1, Color32::from_rgb(255, 165, 92)),
                                egui::StrokeKind::Outside,
                            );
                            painter.galley(pill.min + pad, galley, Color32::WHITE);
                        }
                    }
                }
            }

            // Camera interaction (desktop mouse + Android multi-touch gestures)
            if resp.dragged() {
                let d = resp.drag_delta();
                let pan_mode = resp.dragged_by(egui::PointerButton::Middle)
                    || resp.dragged_by(egui::PointerButton::Secondary)
                    || ui.input(|i| i.modifiers.shift);
                if pan_mode {
                    camera.pan(d.x, d.y);
                } else {
                    camera.orbit(d.x, d.y);
                }
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.1 {
                    camera.zoom(1.0 - (scroll * 0.002).clamp(-0.25, 0.25));
                }
                let zoom_pinch = ui.input(|i| i.zoom_delta());
                if (zoom_pinch - 1.0).abs() > 0.001 {
                    camera.zoom(1.0 / zoom_pinch);
                }
            }
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let uv = [
                        (pos.x - rect.left()) / rect.width().max(1.0),
                        (pos.y - rect.top()) / rect.height().max(1.0),
                    ];
                    let aspect = rect.width() / rect.height().max(1.0);
                    if state.probe_mode {
                        actions.push(UiAction::ProbeAtUv(uv, aspect));
                    } else {
                        actions.push(UiAction::PickPartAtUv(uv, aspect));
                    }
                }
            }

            // Floating Top-Left Visualization HUD inside the viewport
            draw_viewport_hud(ui, pal, rect, state, view, actions, ko, narrow);

            // Floating Top-Right Interactive 3D XYZ Orientation Triad Gizmo
            if !narrow {
                draw_orientation_gizmo(ui, pal, rect, camera, actions);
            }

            // Floating Bottom-Left Click-to-Probe Readout Card
            draw_probe_hud(ui, pal, rect, state, view, actions, ko);

            // Floating Bottom-Right Colorbar Legend (with Manual Scale Lock)
            draw_colorbar_hud(
                ui,
                pal,
                rect,
                view,
                state.field_min,
                state.field_max,
                actions,
                ko,
            );
        });

    // Optional Contextual Help Modal
    if let Some(key) = state.active_help {
        let topic = help_topic(key, state.lang);
        let mut open = true;
        egui::Window::new(format!("?  {}", topic.title))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ui.ctx(), |ui| {
                ui.set_max_width(420.0);
                ui.label(topic.body);
                ui.add_space(8.0);
                if ui.button(if ko { "닫기" } else { "Close" }).clicked() {
                    state.active_help = None;
                }
            });
        if !open {
            state.active_help = None;
        }
    }

    viewport_rect
}

fn draw_step_model_kreate(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let diags = project.diagnose_setup();
    if !diags.is_empty() {
        Frame::NONE
            .fill(pal.caution.linear_multiply(0.14))
            .stroke(Stroke::new(1.2, pal.caution))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(9))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new(if ko {
                        "⚠ 사전 모델·설정 진단"
                    } else {
                        "⚠ Pre-Flight Setup Diagnostics"
                    })
                    .strong()
                    .size(12.5)
                    .color(pal.caution),
                );
                for w in &diags {
                    let col = match w.severity {
                        WarningSeverity::Warning => pal.caution,
                        WarningSeverity::Info => pal.accent,
                    };
                    let msg = if ko { &w.message_ko } else { &w.message_en };
                    ui.label(RichText::new(format!("• {msg}")).size(11.5).color(col));
                    if w.suggest_mm_to_m
                        && ui
                            .small_button(if ko {
                                "🔧 원클릭 mm → m (×0.001) 보정"
                            } else {
                                "🔧 1-Click mm → m (×0.001) Fix"
                            })
                            .clicked()
                    {
                        actions.push(UiAction::FixMmToMeters);
                    }
                }
            });
        ui.add_space(6.0);
    }

    card(ui, pal, if ko { "🔗 Kreate 실시간 양방향 연동" } else { "🔗 Kreate Live Integration" }, Some("kreate_link"), state, |ui, state| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(if ko { "Kreate 전체 씬 가져오기" } else { "Pull All from Kreate" })
                .clicked()
            {
                actions.push(UiAction::KreateImportLive {
                    selected_only: false,
                });
            }
            if ui
                .button(if ko { "선택 부품만" } else { "Selected Only" })
                .clicked()
            {
                actions.push(UiAction::KreateImportLive {
                    selected_only: true,
                });
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "세션 주소" } else { "Relay" });
            ui.add(
                egui::TextEdit::singleline(&mut state.kreate_session_addr)
                    .desired_width(130.0),
            );
            let lbl = if state.kreate_session_active {
                if ko { "세션 끊기" } else { "Disconnect" }
            } else if ko {
                "세션 연결"
            } else {
                "Join"
            };
            if ui.button(lbl).clicked() {
                actions.push(UiAction::KreateToggleSession);
            }
        });
        ui.horizontal(|ui| {
            ui.label(if ko { "세션 키" } else { "Key" });
            ui.add(
                egui::TextEdit::singleline(&mut state.kreate_session_key)
                    .hint_text(if ko { "(선택)" } else { "(optional)" })
                    .desired_width(160.0),
            );
        });
        ui.add_space(4.0);
        if ui
            .button(if ko { "🌊 3D 유선을 Kreate 씬으로 보내기" } else { "🌊 Send 3D Streamlines to Kreate" })
            .clicked()
        {
            actions.push(UiAction::KreateSendStreamlines);
        }
        if !state.kreate_status.is_empty() {
            ui.label(RichText::new(&state.kreate_status).size(11.5).color(pal.accent));
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📂 파일 불러오기 (.kreate · CAD)" } else { "📂 Open .kreate / CAD Files" }, None, state, |ui, _| {
        ui.label(
            RichText::new(if ko {
                "지원: .kflow, .kreate, STEP, STL, OBJ, glTF/GLB, 3MF, PLY, FBX"
            } else {
                "Formats: .kflow, .kreate, STEP, STL, OBJ, glTF/GLB, 3MF, PLY, FBX"
            })
            .size(11.5)
            .color(pal.text_muted),
        );
        ui.horizontal(|ui| {
            if ui.button(if ko { "파일 열기…" } else { "Open File…" }).clicked() {
                actions.push(UiAction::OpenFileDialog);
            }
            if ui.button(if ko { "프로젝트 저장…" } else { "Save .kflow…" }).clicked() {
                actions.push(UiAction::SaveProjectDialog);
            }
        });
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "⚡ 원클릭 예제 시나리오" } else { "⚡ 1-Click Starter Presets" }, None, state, |ui, _| {
        for p in list_presets() {
            let selected = project.preset_id.as_deref() == Some(p.id);
            let title = if ko { p.title_ko } else { p.title_en };
            let sub = if ko { p.subtitle_ko } else { p.subtitle_en };
            let frame = Frame::NONE
                .fill(if selected {
                    pal.accent.linear_multiply(0.18)
                } else {
                    pal.bg_panel
                })
                .stroke(Stroke::new(
                    1.0,
                    if selected { pal.accent } else { pal.border },
                ))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(7));
            frame.show(ui, |ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new(title).strong().size(12.5))
                            .frame(false),
                    )
                    .clicked()
                {
                    actions.push(UiAction::LoadPreset(p.id.to_string()));
                }
                ui.label(RichText::new(sub).size(11.0).color(pal.text_muted));
            });
            ui.add_space(3.0);
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "➕ 빠른 부품 추가" } else { "➕ Add Quick Primitive" }, None, state, |ui, _| {
        ui.horizontal_wrapped(|ui| {
            if ui.button(if ko { "+ 발열 칩 (25 W)" } else { "+ 25 W Chip" }).clicked() {
                let c = [
                    0.5 * (project.domain.min[0] + project.domain.max[0]),
                    0.5 * (project.domain.min[1] + project.domain.max[1]),
                    project.domain.min[2] + 0.008,
                ];
                let r = (project.domain.size()[0] * 0.08).max(0.008);
                project.add_part(
                    if ko { "추가 발열 소자 (25 W)" } else { "Added Chip (25 W)" },
                    PartShape::Box {
                        min: [c[0] - r, c[1] - r, c[2]],
                        max: [c[0] + r, c[1] + r, c[2] + r * 0.5],
                    },
                    PartRole::Solid {
                        material_id: "silicon_die".into(),
                        thermal: PartThermalMode::HeatPower { watts: 25.0 },
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
            if ui.button(if ko { "+ 가이드 배플" } else { "+ Guide Baffle" }).clicked() {
                let c = [
                    0.5 * (project.domain.min[0] + project.domain.max[0]),
                    0.5 * (project.domain.min[1] + project.domain.max[1]),
                    0.5 * (project.domain.min[2] + project.domain.max[2]),
                ];
                let s = (project.domain.size()[0] * 0.12).max(0.01);
                project.add_part(
                    if ko { "유동 가이드 배플" } else { "Flow Guide Baffle" },
                    PartShape::Box {
                        min: [c[0] - s * 0.15, c[1] - s, c[2] - s * 0.5],
                        max: [c[0] + s * 0.15, c[1] + s, c[2] + s * 0.5],
                    },
                    PartRole::Solid {
                        material_id: "al_6061".into(),
                        thermal: PartThermalMode::Conduction,
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
            if ui.button(if ko { "+ 축류팬 (P-Q)" } else { "+ Axial Fan" }).clicked() {
                let sz = project.domain.size();
                let c = [
                    project.domain.min[0] + sz[0] * 0.16,
                    0.5 * (project.domain.min[1] + project.domain.max[1]),
                    0.5 * (project.domain.min[2] + project.domain.max[2]),
                ];
                let rad = (sz[1].min(sz[2]) * 0.34).max(0.015);
                let thick = (sz[0] * 0.08).max(0.008);
                project.add_part(
                    if ko { "회전 축류팬 (3600 RPM)" } else { "Axial Fan (3600 RPM)" },
                    PartShape::Cylinder {
                        center_a: [c[0] - 0.5 * thick, c[1], c[2]],
                        center_b: [c[0] + 0.5 * thick, c[1], c[2]],
                        radius: rad,
                    },
                    PartRole::AxialFan {
                        axis: [1.0, 0.0, 0.0],
                        max_pressure_pa: 85.0,
                        max_flow_m3s: 0.035,
                        rpm: 3600.0,
                        supply_temp_c: None,
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
            if ui.button(if ko { "+ CO₂ 발생원" } else { "+ CO₂ Source" }).clicked() {
                let c = [
                    0.5 * (project.domain.min[0] + project.domain.max[0]),
                    0.5 * (project.domain.min[1] + project.domain.max[1]),
                    project.domain.min[2] + project.domain.size()[2] * 0.4,
                ];
                let r = (project.domain.size()[0] * 0.08).max(0.015);
                project.domain.species_enabled = true;
                project.add_part(
                    if ko { "CO₂ 발생 구역" } else { "CO₂ Source Zone" },
                    PartShape::Box {
                        min: [c[0] - r, c[1] - r, c[2] - r],
                        max: [c[0] + r, c[1] + r, c[2] + r],
                    },
                    PartRole::SpeciesSource {
                        emission_rate_ppm_m3s: 150.0,
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
        });
    });
}

fn draw_step_fluid_domain(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let mut dirty = false;
    card(ui, pal, if ko { "💧 작동 유체 (Working Fluid)" } else { "💧 Working Fluid" }, None, state, |ui, state| {
        let fluids = builtin_fluids();
        let cur = project.domain.fluid();
        egui::ComboBox::from_id_salt("fluid_combo")
            .selected_text(if ko { &cur.name_ko } else { &cur.name_en })
            .width(280.0)
            .show_ui(ui, |ui| {
                for f in &fluids {
                    let lbl = if ko { &f.name_ko } else { &f.name_en };
                    if ui
                        .selectable_label(project.domain.fluid_id == f.id, lbl)
                        .clicked()
                    {
                        project.domain.fluid_id = f.id.clone();
                        dirty = true;
                    }
                }
            });
        ui.add_space(4.0);
        let cur = project.domain.fluid();
        ui.label(
            RichText::new(format!(
                "ρ = {:.2} kg/m³  |  ν = {:.2e} m²/s\nk = {:.4} W/m·K  |  cp = {:.0} J/kg·K  |  Pr = {:.2}",
                cur.density,
                cur.kinematic_viscosity,
                cur.thermal_conductivity,
                cur.specific_heat,
                cur.prandtl()
            ))
            .monospace()
            .size(11.5)
            .color(pal.text_muted),
        );

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "주변 기준 온도 (°C)" } else { "Ambient Temp (°C)" });
            if ui
                .add(
                    egui::DragValue::new(&mut project.domain.ambient_temp_c)
                        .speed(0.5)
                        .range(-40.0..=150.0)
                        .suffix(" °C"),
                )
                .changed()
            {
                dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(if ko { "설치 고도 (해발고도)" } else { "Altitude (ASL)" });
            if ui
                .add(
                    egui::DragValue::new(&mut project.domain.altitude_m)
                        .speed(50.0)
                        .range(0.0..=10_000.0)
                        .suffix(" m"),
                )
                .changed()
            {
                dirty = true;
            }
            if ui.small_button("?").clicked() {
                state.active_help = Some("altitude");
            }
        });
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📐 계산 격자 & GPU 가속" } else { "📐 Grid Resolution & GPU" }, None, state, |ui, _| {
        for gp in [
            GridPreset::Fast,
            GridPreset::Standard,
            GridPreset::Fine,
            GridPreset::Ultra,
        ] {
            if ui
                .radio_value(&mut project.domain.grid_preset, gp, gp.label(ko))
                .changed()
            {
                dirty = true;
            }
        }
        let (dims, dx) = project.domain.resolved_grid();
        let total = dims[0] * dims[1] * dims[2];
        ui.label(
            RichText::new(format!(
                "격자: {} × {} × {} = {} 셀  (Δx = {:.2} mm)",
                dims[0],
                dims[1],
                dims[2],
                total,
                dx * 1000.0
            ))
            .monospace()
            .size(11.5)
            .color(pal.accent),
        );

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "연산 백엔드" } else { "Backend" });
            if ui
                .radio_value(
                    &mut project.domain.backend_pref,
                    SolverBackendPref::AutoGpu,
                    "GPU (wgpu)",
                )
                .changed()
            {
                dirty = true;
            }
            if ui
                .radio_value(
                    &mut project.domain.backend_pref,
                    SolverBackendPref::Cpu,
                    "CPU (Rayon)",
                )
                .changed()
            {
                dirty = true;
            }
        });

        ui.add_space(6.0);
        if ui
            .button(if ko { "🎯 모델 크기에 맞춰 도메인 자동 맞춤" } else { "🎯 Auto-Fit Domain to Parts" })
            .clicked()
        {
            project.fit_domain_around_parts(0.6, 1.4, 0.5);
            actions.push(UiAction::FitCamera);
            dirty = true;
        }
    });

    if dirty {
        actions.push(UiAction::RebuildSolver);
    }
}

fn draw_step_boundary_heat(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let mut dirty = false;
    card(ui, pal, if ko { "🌬 외곽 6면 경계조건" } else { "🌬 Outer Domain Boundaries" }, Some("robin_bc"), state, |ui, _| {
        for face in FaceId::ALL {
            let bc = project.domain.boundaries.get_mut(face);
            ui.horizontal(|ui| {
                ui.label(RichText::new(face.label(ko)).size(12.0));
                egui::ComboBox::from_id_salt(("face_bc", face))
                    .selected_text(bc.kind_label(ko))
                    .width(165.0)
                    .show_ui(ui, |ui| {
                        let amb = project.domain.ambient_temp_c;
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::VelocityInlet { .. }),
                                if ko { "유속 입구 (급기)" } else { "Velocity Inlet" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::VelocityInlet {
                                velocity: [2.0, 0.0, 0.0],
                                temperature_c: amb,
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::PressureOutlet { .. }),
                                if ko { "압력 출구 (배기)" } else { "Pressure Outlet" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::PressureOutlet {
                                gauge_pa: 0.0,
                                backflow_temp_c: amb,
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NoSlipAdiabatic),
                                if ko { "단열 벽면" } else { "Adiabatic Wall" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NoSlipAdiabatic;
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NoSlipIsothermal { .. }),
                                if ko { "등온 벽면" } else { "Isothermal Wall" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NoSlipIsothermal { temperature_c: amb };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NoSlipConvection { .. }),
                                if ko { "외부 대류 벽면 (h_ext)" } else { "Convection Wall (h)" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NoSlipConvection {
                                h_w_m2k: 10.0,
                                ambient_temp_c: amb,
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NoSlipHeatFlux { .. }),
                                if ko { "열유속 벽면 (W/m²)" } else { "Heat Flux Wall (q'')" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NoSlipHeatFlux { flux_w_m2: 500.0 };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::FreeSlipSymmetry),
                                if ko { "대칭/슬립 벽면" } else { "Symmetry" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::FreeSlipSymmetry;
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NaturalVent { .. }),
                                if ko { "자연 통풍구" } else { "Natural Vent" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NaturalVent {
                                ambient_temp_c: amb,
                            };
                            dirty = true;
                        }
                    });
            });

            match bc {
                FaceBoundary::VelocityInlet {
                    velocity,
                    temperature_c,
                } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("Vx:");
                        dirty |= ui
                            .add(egui::DragValue::new(&mut velocity[0]).speed(0.1).suffix(" m/s"))
                            .changed();
                        ui.label("T:");
                        dirty |= ui
                            .add(egui::DragValue::new(temperature_c).speed(0.5).suffix(" °C"))
                            .changed();
                    });
                }
                FaceBoundary::NoSlipIsothermal { temperature_c }
                | FaceBoundary::NaturalVent {
                    ambient_temp_c: temperature_c,
                } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("T:");
                        dirty |= ui
                            .add(egui::DragValue::new(temperature_c).speed(0.5).suffix(" °C"))
                            .changed();
                    });
                }
                FaceBoundary::NoSlipConvection {
                    h_w_m2k,
                    ambient_temp_c,
                } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("h:");
                        dirty |= ui
                            .add(
                                egui::DragValue::new(h_w_m2k)
                                    .speed(0.5)
                                    .range(0.1..=5000.0)
                                    .suffix(" W/m²K"),
                            )
                            .changed();
                        ui.label("T∞:");
                        dirty |= ui
                            .add(egui::DragValue::new(ambient_temp_c).speed(0.5).suffix(" °C"))
                            .changed();
                    });
                }
                FaceBoundary::NoSlipHeatFlux { flux_w_m2 } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("q'':");
                        dirty |= ui
                            .add(
                                egui::DragValue::new(flux_w_m2)
                                    .speed(10.0)
                                    .range(-100_000.0..=500_000.0)
                                    .suffix(" W/m²"),
                            )
                            .changed();
                    });
                }
                _ => {}
            }
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "🔥 부품별 재질 · 발열(W) · 팬 설정" } else { "🔥 Parts · Materials · Heat Sources" }, Some("anisotropic_pcb"), state, |ui, state| {
        ui.label(
            RichText::new(if ko {
                "3D 뷰에서 부품을 클릭하거나 아래 목록에서 선택하세요."
            } else {
                "Click a part in the 3D viewport or pick from the list below."
            })
            .size(11.5)
            .color(pal.text_muted),
        );
        let solids = project.all_solids();
        let mut remove_id = None;
        let mut duplicate_id = None;

        for part in &mut project.parts {
            let selected = view.selected_part_id == Some(part.id);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut part.visible, "").changed() {
                    dirty = true;
                }
                let lbl = format!("{} — {}", part.name, part.role.summary_label(ko));
                if ui.selectable_label(selected, lbl).clicked() {
                    view.selected_part_id = if selected { None } else { Some(part.id) };
                }
            });

            if selected {
                Frame::NONE
                    .fill(pal.bg_panel)
                    .stroke(Stroke::new(1.0, pal.accent))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(if ko { "역할" } else { "Role" });
                            let cur_is_heat = matches!(
                                part.role,
                                PartRole::Solid {
                                    thermal: PartThermalMode::HeatPower { .. },
                                    ..
                                }
                            );
                            let cur_is_cond = matches!(
                                part.role,
                                PartRole::Solid {
                                    thermal: PartThermalMode::Conduction,
                                    ..
                                }
                            );
                            let cur_is_fixed = matches!(
                                part.role,
                                PartRole::Solid {
                                    thermal: PartThermalMode::FixedTemperature { .. },
                                    ..
                                }
                            );
                            let cur_is_fan = matches!(part.role, PartRole::SupplyFan { .. });
                            let cur_is_axial = matches!(part.role, PartRole::AxialFan { .. });
                            let cur_is_liquid = matches!(part.role, PartRole::LiquidRegion { .. });
                            let cur_is_species = matches!(part.role, PartRole::SpeciesSource { .. });
                            let cur_mat = part
                                .role
                                .solid_material()
                                .map(|m| m.id)
                                .unwrap_or_else(|| "al_6061".into());

                            if ui
                                .selectable_label(cur_is_cond, if ko { "방열/전도" } else { "CHT" })
                                .clicked()
                            {
                                part.role = PartRole::Solid {
                                    material_id: cur_mat.clone(),
                                    thermal: PartThermalMode::Conduction,
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_heat, if ko { "발열(W)" } else { "Heat" })
                                .clicked()
                            {
                                part.role = PartRole::Solid {
                                    material_id: cur_mat.clone(),
                                    thermal: PartThermalMode::HeatPower { watts: 35.0 },
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_fixed, if ko { "고정온도" } else { "Temp" })
                                .clicked()
                            {
                                part.role = PartRole::Solid {
                                    material_id: cur_mat,
                                    thermal: PartThermalMode::FixedTemperature {
                                        temperature_c: 60.0,
                                    },
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_fan, if ko { "급기구" } else { "Supply" })
                                .clicked()
                            {
                                part.role = PartRole::SupplyFan {
                                    velocity: [2.0, 0.0, 0.0],
                                    supply_temp_c: 20.0,
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_axial, if ko { "축류팬" } else { "Axial" })
                                .clicked()
                            {
                                part.role = PartRole::AxialFan {
                                    axis: [1.0, 0.0, 0.0],
                                    max_pressure_pa: 85.0,
                                    max_flow_m3s: 0.035,
                                    rpm: 3600.0,
                                    supply_temp_c: None,
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_liquid, if ko { "액체(VOF)" } else { "Liquid" })
                                .clicked()
                            {
                                project.domain.multiphase_vof = true;
                                part.role = PartRole::LiquidRegion {
                                    initial_temp_c: 20.0,
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_species, if ko { "CO₂원" } else { "CO₂" })
                                .clicked()
                            {
                                project.domain.species_enabled = true;
                                part.role = PartRole::SpeciesSource {
                                    emission_rate_ppm_m3s: 150.0,
                                };
                                dirty = true;
                            }
                        });

                        match &mut part.role {
                            PartRole::Solid {
                                material_id,
                                thermal,
                            } => {
                                let cur_m = solids
                                    .iter()
                                    .find(|s| s.id == *material_id)
                                    .cloned()
                                    .unwrap_or_else(|| kflow_model::find_solid(material_id));
                                egui::ComboBox::from_id_salt(("mat", part.id))
                                    .selected_text(if ko { &cur_m.name_ko } else { &cur_m.name_en })
                                    .width(250.0)
                                    .show_ui(ui, |ui| {
                                        for s in &solids {
                                            let t = if ko { &s.name_ko } else { &s.name_en };
                                            if ui
                                                .selectable_label(*material_id == s.id, t)
                                                .clicked()
                                            {
                                                *material_id = s.id.clone();
                                                dirty = true;
                                            }
                                        }
                                    });
                                let k_str = if let Some([kx, _, kz]) = cur_m.k_xyz {
                                    format!("k_xy={kx:.1} / k_z={kz:.2}")
                                } else {
                                    format!("k={:.1}", cur_m.thermal_conductivity)
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "{k_str} W/m·K | ρ·cp={:.2e} | ε={:.2}",
                                        cur_m.density * cur_m.specific_heat,
                                        cur_m.emissivity
                                    ))
                                    .monospace()
                                    .size(10.5)
                                    .color(pal.text_muted),
                                );

                                // TIM Contact Thermal Resistance
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "TIM 접촉저항" } else { "TIM R''c" });
                                    dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut part.contact_resistance_k_cm2_w)
                                                .speed(0.05)
                                                .range(0.0..=50.0)
                                                .suffix(" K·cm²/W"),
                                        )
                                        .changed();
                                    if ui.small_button("?").clicked() {
                                        state.active_help = Some("tim_contact");
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    for (lbl_ko, lbl_en, val) in [
                                        ("이상(0)", "Ideal", 0.0f32),
                                        ("그리스(0.25)", "Grease", 0.25),
                                        ("패드(3.0)", "Pad", 3.0),
                                        ("건조(5.0)", "Dry", 5.0),
                                    ] {
                                        if ui
                                            .small_button(if ko { lbl_ko } else { lbl_en })
                                            .clicked()
                                        {
                                            part.contact_resistance_k_cm2_w = val;
                                            dirty = true;
                                        }
                                    }
                                });

                                match thermal {
                                    PartThermalMode::HeatPower { watts } => {
                                        ui.horizontal(|ui| {
                                            ui.label(if ko { "발열량" } else { "Power" });
                                            dirty |= ui
                                                .add(
                                                    egui::DragValue::new(watts)
                                                        .speed(1.0)
                                                        .range(0.0..=50_000.0)
                                                        .suffix(" W"),
                                                )
                                                .changed();
                                        });
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                egui::TextEdit::singleline(&mut state.expr_buf)
                                                    .hint_text("예: 65 W, 0.1 kW, =12*5")
                                                    .desired_width(155.0),
                                            );
                                            if ui.button(if ko { "적용" } else { "Set" }).clicked() {
                                                if let Ok(v) =
                                                    parse_quantity(&state.expr_buf, QuantityKind::Power)
                                                {
                                                    *watts = v.max(0.0);
                                                    state.expr_buf.clear();
                                                    dirty = true;
                                                }
                                            }
                                        });
                                    }
                                    PartThermalMode::FixedTemperature { temperature_c } => {
                                        ui.horizontal(|ui| {
                                            ui.label(if ko { "고정 온도" } else { "Fixed T" });
                                            dirty |= ui
                                                .add(
                                                    egui::DragValue::new(temperature_c)
                                                        .speed(0.5)
                                                        .range(-50.0..=600.0)
                                                        .suffix(" °C"),
                                                )
                                                .changed();
                                        });
                                    }
                                    _ => {}
                                }
                            }
                            PartRole::SupplyFan {
                                velocity,
                                supply_temp_c,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label("Vx:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[0]).speed(0.1)).changed();
                                    ui.label("Vy:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[1]).speed(0.1)).changed();
                                    ui.label("Vz:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[2]).speed(0.1)).changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "급기 온도" } else { "Supply T" });
                                    dirty |= ui
                                        .add(egui::DragValue::new(supply_temp_c).speed(0.5).suffix(" °C"))
                                        .changed();
                                });
                            }
                            PartRole::AxialFan {
                                max_pressure_pa,
                                max_flow_m3s,
                                rpm,
                                ..
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label("RPM:");
                                    dirty |= ui
                                        .add(egui::DragValue::new(rpm).speed(50.0).range(0.0..=30_000.0))
                                        .changed();
                                    ui.label("ΔP_max:");
                                    dirty |= ui
                                        .add(egui::DragValue::new(max_pressure_pa).speed(2.0).range(0.0..=5000.0).suffix(" Pa"))
                                        .changed();
                                });
                                ui.horizontal(|ui| {
                                    let mut cfm = *max_flow_m3s * 2118.88;
                                    ui.label(if ko { "최대 풍량 Q_max" } else { "Max Flow" });
                                    if ui
                                        .add(egui::DragValue::new(&mut cfm).speed(1.0).range(1.0..=5000.0).suffix(" CFM"))
                                        .changed()
                                    {
                                        *max_flow_m3s = cfm / 2118.88;
                                        dirty = true;
                                    }
                                });
                            }
                            PartRole::PorousFilter { loss_coeff } => {
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "저항 계수 K" } else { "Loss K" });
                                    dirty |= ui
                                        .add(egui::DragValue::new(loss_coeff).speed(1.0).range(0.0..=500.0).suffix(" /m"))
                                        .changed();
                                });
                            }
                            PartRole::LiquidRegion { initial_temp_c } => {
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "초기 수온" } else { "Liquid T" });
                                    dirty |= ui
                                        .add(egui::DragValue::new(initial_temp_c).speed(0.5).suffix(" °C"))
                                        .changed();
                                });
                            }
                            PartRole::SpeciesSource {
                                emission_rate_ppm_m3s,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "CO₂ 발생률" } else { "Emission" });
                                    dirty |= ui
                                        .add(
                                            egui::DragValue::new(emission_rate_ppm_m3s)
                                                .speed(5.0)
                                                .range(0.0..=10_000.0)
                                                .suffix(" ppm·m³/s"),
                                        )
                                        .changed();
                                });
                            }
                            _ => {}
                        }

                        // CAD Position & Size mm-precision editing
                        ui.separator();
                        let (blo, bhi) = part.shape.bounds();
                        let mut c_mm = [
                            0.5 * (blo[0] + bhi[0]) * 1000.0,
                            0.5 * (blo[1] + bhi[1]) * 1000.0,
                            0.5 * (blo[2] + bhi[2]) * 1000.0,
                        ];
                        let mut moved = false;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(if ko { "중심(mm)" } else { "Pos(mm)" }).size(11.0));
                            moved |= ui.add(egui::DragValue::new(&mut c_mm[0]).speed(0.5).prefix("X:")).changed();
                            moved |= ui.add(egui::DragValue::new(&mut c_mm[1]).speed(0.5).prefix("Y:")).changed();
                            moved |= ui.add(egui::DragValue::new(&mut c_mm[2]).speed(0.5).prefix("Z:")).changed();
                        });
                        if moved {
                            part.shape
                                .set_center([c_mm[0] * 1e-3, c_mm[1] * 1e-3, c_mm[2] * 1e-3]);
                            dirty = true;
                        }
                        if matches!(part.shape, PartShape::Box { .. }) {
                            let mut s_mm = [
                                (bhi[0] - blo[0]) * 1000.0,
                                (bhi[1] - blo[1]) * 1000.0,
                                (bhi[2] - blo[2]) * 1000.0,
                            ];
                            let mut resized = false;
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(if ko { "크기(mm)" } else { "Size(mm)" }).size(11.0));
                                resized |= ui
                                    .add(egui::DragValue::new(&mut s_mm[0]).speed(0.5).range(0.5..=20_000.0).prefix("L:"))
                                    .changed();
                                resized |= ui
                                    .add(egui::DragValue::new(&mut s_mm[1]).speed(0.5).range(0.5..=20_000.0).prefix("W:"))
                                    .changed();
                                resized |= ui
                                    .add(egui::DragValue::new(&mut s_mm[2]).speed(0.5).range(0.5..=20_000.0).prefix("H:"))
                                    .changed();
                            });
                            if resized {
                                part.shape
                                    .set_box_size([s_mm[0] * 1e-3, s_mm[1] * 1e-3, s_mm[2] * 1e-3]);
                                dirty = true;
                            }
                        }

                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .button(if ko { "↻ 90° Z회전" } else { "↻ Rot 90° Z" })
                                .clicked()
                            {
                                part.shape.rotate_z_90();
                                dirty = true;
                            }
                            if ui
                                .button(if ko { "📋 복제" } else { "📋 Duplicate" })
                                .clicked()
                            {
                                duplicate_id = Some(part.id);
                            }
                            if ui
                                .button(RichText::new(if ko { "🗑 삭제" } else { "🗑 Remove" }).color(pal.critical))
                                .clicked()
                            {
                                remove_id = Some(part.id);
                            }
                        });
                    });
            }
        }

        if let Some(did) = duplicate_id {
            let offset = (project.domain.size()[0] * 0.08).max(0.01);
            if let Some(new_id) = project.duplicate_part(did, [offset, 0.0, 0.0]) {
                view.selected_part_id = Some(new_id);
                dirty = true;
            }
        }
        if let Some(rid) = remove_id {
            project.parts.retain(|p| p.id != rid);
            view.selected_part_id = None;
            dirty = true;
        }

        ui.add_space(6.0);
        egui::CollapsingHeader::new(if ko {
            "➕ 커스텀 고체 재질 등록 (등방/이방성 k_xy·k_z)"
        } else {
            "➕ Register Custom Solid Material (k_xy / k_z)"
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(if ko { "이름" } else { "Name" });
                ui.add(egui::TextEdit::singleline(&mut state.custom_mat_name).desired_width(160.0));
            });
            ui.horizontal(|ui| {
                ui.label("k_xy:");
                ui.add(
                    egui::DragValue::new(&mut state.custom_mat_k_xy)
                        .speed(0.5)
                        .range(0.05..=2000.0)
                        .suffix(" W/mK"),
                );
                ui.label("k_z:");
                ui.add(
                    egui::DragValue::new(&mut state.custom_mat_k_z)
                        .speed(0.1)
                        .range(0.05..=2000.0)
                        .suffix(" W/mK"),
                );
            });
            ui.horizontal(|ui| {
                ui.label("ρ:");
                ui.add(
                    egui::DragValue::new(&mut state.custom_mat_rho)
                        .speed(50.0)
                        .range(100.0..=25_000.0),
                );
                ui.label("cp:");
                ui.add(
                    egui::DragValue::new(&mut state.custom_mat_cp)
                        .speed(20.0)
                        .range(100.0..=5000.0),
                );
            });
            if ui
                .small_button(if ko { "+ 재질 목록에 추가" } else { "+ Add Material" })
                .clicked()
            {
                let idx = project.custom_solids.len() + 1;
                let id = format!("custom_mat_{idx}");
                let name = if state.custom_mat_name.trim().is_empty() {
                    format!("Custom #{idx}")
                } else {
                    state.custom_mat_name.trim().to_string()
                };
                let k_xy = state.custom_mat_k_xy.max(0.05);
                let k_z = state.custom_mat_k_z.max(0.05);
                let is_aniso = (k_xy - k_z).abs() > 0.01;
                project.custom_solids.push(SolidMaterial {
                    id,
                    name_ko: name.clone(),
                    name_en: name,
                    thermal_conductivity: (k_xy * k_z).sqrt(),
                    k_xyz: is_aniso.then_some([k_xy, k_xy, k_z]),
                    density: state.custom_mat_rho.max(100.0),
                    specific_heat: state.custom_mat_cp.max(100.0),
                    emissivity: 0.80,
                    warning_temp_c: 95.0,
                    max_temp_c: 125.0,
                    color_rgb: [0.46, 0.56, 0.68],
                });
                state.status_banner = if ko {
                    format!("커스텀 재질 등록 완료 (총 {}개)", project.custom_solids.len())
                } else {
                    format!("Registered custom solid ({} total)", project.custom_solids.len())
                };
            }
        });
    });

    if dirty {
        actions.push(UiAction::RebuildSolver);
    }
}

fn draw_step_physics(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let mut dirty = false;
    card(ui, pal, if ko { "🌀 난류 모델 (LES)" } else { "🌀 Turbulence Model" }, Some("turbulence"), state, |ui, _| {
        dirty |= ui
            .radio_value(
                &mut project.domain.turbulence,
                TurbulenceModel::SmagorinskyLes,
                if ko { "Smagorinsky LES (권장 · 전문가용)" } else { "Smagorinsky LES (Recommended)" },
            )
            .changed();
        dirty |= ui
            .radio_value(
                &mut project.domain.turbulence,
                TurbulenceModel::Laminar,
                if ko { "층류 (Laminar · 저레이놀즈 검증)" } else { "Laminar (Low-Re verification)" },
            )
            .changed();

        if project.domain.turbulence == TurbulenceModel::SmagorinskyLes {
            ui.horizontal(|ui| {
                ui.label("Smagorinsky Cs");
                dirty |= ui
                    .add(egui::Slider::new(&mut project.domain.smagorinsky_cs, 0.08..=0.22))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label("Turbulent Pr_t");
                dirty |= ui
                    .add(egui::Slider::new(&mut project.domain.turbulent_prandtl, 0.65..=1.05))
                    .changed();
            });
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "🌡 자연대류 부력 (Boussinesq)" } else { "🌡 Buoyancy (Boussinesq)" }, Some("buoyancy"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.buoyancy_enabled,
                if ko { "열부력 활성화 (공기 상승·자연대류)" } else { "Enable Thermal Buoyancy" },
            )
            .changed();
        if project.domain.buoyancy_enabled {
            ui.horizontal(|ui| {
                ui.label(if ko { "중력 gz" } else { "Gravity gz" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.gravity[2])
                            .speed(0.1)
                            .suffix(" m/s²"),
                    )
                    .changed();
            });
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "☀ 표면 복사 열전달 (Stefan-Boltzmann)" } else { "☀ Surface Thermal Radiation" }, Some("radiation"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.radiation_enabled,
                if ko { "표면 복사 냉각 활성화 (ε·σ·T⁴)" } else { "Enable Stefan-Boltzmann Radiation" },
            )
            .changed();
        if project.domain.radiation_enabled {
            ui.horizontal(|ui| {
                ui.label(if ko { "외벽 복사 기준 온도" } else { "Radiative Ambient" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.radiation_ambient_c)
                            .speed(0.5)
                            .range(-50.0..=300.0)
                            .suffix(" °C"),
                    )
                    .changed();
            });
            ui.label(
                RichText::new(if ko {
                    "고체 재질별 방사율(ε)이 자동 적용됩니다 (흑색 아노다이징 Al: 0.85)."
                } else {
                    "Per-material emissivity ε applies automatically (black anodized Al: 0.85)."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "🌊 자유표면 다상 유동 (VOF + CSF)" } else { "🌊 Multiphase Free-Surface (VOF)" }, Some("vof"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.multiphase_vof,
                if ko { "물-공기 자유표면 VOF 추적 활성화" } else { "Enable Water-Air VOF Tracking" },
            )
            .changed();
        if project.domain.multiphase_vof {
            ui.horizontal(|ui| {
                ui.label(if ko { "액체 밀도 ρ_L" } else { "Liquid ρ_L" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.vof_liquid_density)
                            .speed(10.0)
                            .range(100.0..=5000.0)
                            .suffix(" kg/m³"),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(if ko { "표면장력 σ (CSF)" } else { "Surface Tension σ" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.vof_surface_tension)
                            .speed(0.002)
                            .range(0.0..=0.5)
                            .suffix(" N/m"),
                    )
                    .changed();
            });
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "💨 가스 / CO₂ 확산 해석 (Species)" } else { "💨 CO₂ / Passive Species Transport" }, Some("species"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.species_enabled,
                if ko { "실내 CO₂·연기 확산 추적 활성화" } else { "Enable CO₂ / Species Transport" },
            )
            .changed();
        if project.domain.species_enabled {
            ui.horizontal(|ui| {
                ui.label(if ko { "외기 기준 농도" } else { "Ambient Conc." });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.species_ambient_ppm)
                            .speed(10.0)
                            .range(0.0..=5000.0)
                            .suffix(" ppm"),
                    )
                    .changed();
            });
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "⏱ 비정상 과도 열해석 (ρ·cp·∂T/∂t)" } else { "⏱ Transient Thermal Inertia" }, Some("transient"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.transient_thermal,
                if ko { "시간 의존 과도 열해석 활성화 (열용량 반영)" } else { "Enable Transient Thermal (Backward-Euler)" },
            )
            .changed();
        if project.domain.transient_thermal {
            ui.horizontal(|ui| {
                ui.label(if ko { "스텝당 물리 시간 Δt" } else { "Time Step Δt" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.thermal_dt_s)
                            .speed(0.1)
                            .range(0.05..=60.0)
                            .suffix(" s/step"),
                    )
                    .changed();
            });
            ui.label(
                RichText::new(if ko {
                    "고체·유체 열용량(ρ·cp)을 반영해 예열·과열 곡선 T(t)을 실시간 추적합니다."
                } else {
                    "Integrates per-material ρ·cp storage to track realistic warm-up/cool-down curves T(t)."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "🎯 자동 수렴 정지 (Auto-Stop)" } else { "🎯 Auto-Convergence Stopping" }, Some("convergence"), state, |ui, _| {
        ui.checkbox(
            &mut project.domain.auto_stop_converged,
            if ko { "수렴 기준 도달 시 자동 일시정지" } else { "Auto-pause when converged" },
        );
        if project.domain.auto_stop_converged {
            ui.horizontal(|ui| {
                ui.label(if ko { "온도 허용 오차" } else { "Temp Tol." });
                ui.add(
                    egui::DragValue::new(&mut project.domain.convergence_temp_tol_c)
                        .speed(0.005)
                        .range(0.001..=1.0)
                        .suffix(" °C"),
                );
            });
            ui.horizontal(|ui| {
                ui.label(if ko { "속도 잔차 기준" } else { "Vel Tol." });
                ui.add(
                    egui::DragValue::new(&mut project.domain.convergence_vel_tol)
                        .speed(0.0005)
                        .range(0.0001..=0.05),
                );
            });
        }
    });

    if dirty {
        actions.push(UiAction::RebuildSolver);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_step_run_monitor(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    summary: &SimulationSummary,
    history: &[ResidualPoint],
    probe_history: &[ProbeHistoryPoint],
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    card(ui, pal, if ko { "▶ 실시간 솔버 제어" } else { "▶ Live Solver Control" }, None, state, |ui, state| {
        ui.horizontal(|ui| {
            let lbl = if state.running {
                if ko { "⏸ 일시정지" } else { "⏸ Pause" }
            } else if ko {
                "▶ 연속 실행"
            } else {
                "▶ Run Live"
            };
            if ui.button(lbl).clicked() {
                state.running = !state.running;
            }
            if ui.button("+100").clicked() {
                actions.push(UiAction::StepOnce(100));
            }
            if ui.button(if ko { "초기화" } else { "Reset" }).clicked() {
                actions.push(UiAction::ResetSolver);
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "프레임당 스텝" } else { "Steps / frame" });
            ui.add(egui::Slider::new(&mut state.steps_per_frame, 1..=12));
        });
        ui.horizontal(|ui| {
            ui.label(if ko { "열전달 부반복" } else { "CHT substeps" });
            ui.add(egui::Slider::new(&mut state.thermal_substeps, 2..=12));
        });
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📈 수렴 잔차 & 최고 온도 추이" } else { "📈 Convergence & Peak Temp History" }, Some("convergence"), state, |ui, _| {
        ui.label(
            RichText::new(format!(
                "Step {}  |  t = {:.2} s  |  T_max = {:.2} °C",
                summary.steps, summary.sim_time_s, summary.max_temp_c
            ))
            .monospace()
            .size(11.5),
        );
        if summary.converged {
            ui.label(
                RichText::new(if ko {
                    "✅ 정상상태 수렴 기준 충족"
                } else {
                    "✅ Steady-state convergence achieved"
                })
                .strong()
                .size(11.5)
                .color(pal.safe),
            );
        }
        draw_sparkline(
            ui,
            pal,
            history.iter().map(|p| p.max_temp_c).collect(),
            if ko { "최고 온도 (°C)" } else { "Peak Temp (°C)" },
            pal.critical,
        );
        ui.add_space(6.0);
        draw_sparkline(
            ui,
            pal,
            history
                .iter()
                .map(|p| (p.velocity_residual.max(1e-6)).log10())
                .collect(),
            if ko { "속도 잔차 log10(ε)" } else { "Velocity Residual log10(ε)" },
            pal.accent,
        );
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "⚖ 질량 · 에너지 보존성 감사" } else { "⚖ Mass & Energy Conservation Audit" }, None, state, |ui, _| {
        let m_col = if summary.mass_balance_err_pct <= 5.0 {
            pal.safe
        } else if summary.mass_balance_err_pct <= 15.0 {
            pal.caution
        } else {
            pal.critical
        };
        let e_col = if summary.energy_balance_err_pct <= 10.0 {
            pal.safe
        } else if summary.energy_balance_err_pct <= 25.0 {
            pal.caution
        } else {
            pal.critical
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(if ko { "질량 유량 (입/출)" } else { "Mass Flow (In/Out)" }).size(11.5).color(pal.text_muted));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{:.4} / {:.4} kg/s ({:.1}%)",
                        summary.inlet_mass_flow_kg_s,
                        summary.outlet_mass_flow_kg_s,
                        summary.mass_balance_err_pct
                    ))
                    .monospace()
                    .size(11.0)
                    .color(m_col),
                );
            });
        });
        if summary.total_heat_watts > 0.05 && !project.domain.transient_thermal {
            ui.horizontal(|ui| {
                ui.label(RichText::new(if ko { "열수지 (입력 vs 방출)" } else { "Heat (In vs Out)" }).size(11.5).color(pal.text_muted));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{:.1} W vs {:.1} W ({:.1}%)",
                            summary.total_heat_watts,
                            summary.convective_heat_out_watts + summary.radiation_heat_watts,
                            summary.energy_balance_err_pct
                        ))
                        .monospace()
                        .size(11.0)
                        .color(e_col),
                    );
                });
            });
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📍 가상 열전대 / 모니터 센서" } else { "📍 Virtual Thermocouple Probes" }, Some("probes"), state, |ui, state| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(
                    state.probe_mode,
                    if ko { "🎯 3D 단면 클릭 측정" } else { "🎯 Click-to-Probe" },
                )
                .clicked()
            {
                state.probe_mode = !state.probe_mode;
            }
            if ui
                .small_button(if ko { "+ 중심 센서 추가" } else { "+ Center Probe" })
                .clicked()
            {
                actions.push(UiAction::AddCenterProbe);
            }
            if !probe_history.is_empty()
                && ui
                    .small_button(if ko { "이력 CSV" } else { "History CSV" })
                    .clicked()
            {
                actions.push(UiAction::ExportProbeHistoryCsv);
            }
        });
        ui.add_space(4.0);
        if summary.probe_readings.is_empty() {
            ui.label(
                RichText::new(if ko {
                    "고정된 센서가 없습니다. 3D 단면을 클릭해 측정하거나 센서를 추가하세요."
                } else {
                    "No pinned probes yet. Toggle Click-to-Probe and click any point on the 3D slice."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
        } else {
            for pr in &summary.probe_readings {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("📍").color(pal.accent));
                    ui.label(RichText::new(&pr.name).strong().size(11.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("✕").clicked() {
                            actions.push(UiAction::RemoveProbe(pr.id));
                        }
                        ui.label(
                            RichText::new(format!(
                                "{:.1} °C · {:.2} m/s",
                                pr.probe.temperature_c, pr.probe.speed
                            ))
                            .monospace()
                            .size(11.0)
                            .color(pal.text),
                        );
                    });
                });
            }
            if probe_history.len() >= 2 {
                ui.add_space(6.0);
                draw_multi_probe_chart(ui, pal, project, probe_history, ko);
            }
        }
    });
}

fn draw_step_results(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    // 1. Plain-Language Safety Verdict Card
    let v_col = verdict_color(summary.overall_verdict, pal);
    Frame::NONE
        .fill(v_col.linear_multiply(0.14))
        .stroke(Stroke::new(1.5, v_col))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!("●  {}", summary.overall_verdict.label(ko)))
                    .strong()
                    .size(15.0)
                    .color(v_col),
            );
            ui.add_space(3.0);
            ui.label(if ko {
                &summary.headline_ko
            } else {
                &summary.headline_en
            });
        });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📊 핵심 공학 지표" } else { "📊 Engineering KPIs" }, Some("thermal_resistance"), state, |ui, _| {
        egui::Grid::new("kpi_grid")
            .num_columns(2)
            .striped(true)
            .spacing([14.0, 4.0])
            .show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                    ui.label(RichText::new(v).monospace().strong().size(12.5));
                    ui.end_row();
                };
                row(if ko { "최고 온도 T_max" } else { "Peak Temp" }, format!("{:.2} °C", summary.max_temp_c));
                row(if ko { "유체 평균 온도" } else { "Mean Fluid T" }, format!("{:.2} °C", summary.mean_fluid_temp_c));
                if let Some(rt) = summary.thermal_resistance_k_w {
                    row(if ko { "시스템 열저항 Rθ" } else { "Thermal Res. Rθ" }, format!("{:.4} K/W", rt));
                }
                if project.domain.radiation_enabled {
                    row(if ko { "표면 복사 방열 Q_rad" } else { "Radiation Q_rad" }, format!("{:.2} W", summary.radiation_heat_watts));
                }
                if summary.fan_flow_cfm > 0.05 {
                    row(if ko { "축류팬 작동 풍량" } else { "Axial Fan Flow" }, format!("{:.1} CFM", summary.fan_flow_cfm));
                }
                if project.domain.multiphase_vof {
                    row(if ko { "VOF 액체 체적" } else { "VOF Liquid Vol" }, format!("{:.3} L", summary.liquid_volume_liters));
                }
                if project.domain.species_enabled {
                    row(
                        if ko { "CO₂ 평균 / 최고" } else { "CO₂ Mean / Peak" },
                        format!("{:.0} / {:.0} ppm", summary.mean_species_ppm, summary.peak_species_ppm),
                    );
                }
                row("Nusselt (Nu)", format!("{:.2}", summary.nusselt_number));
                row("Reynolds (Re)", format!("{:.0}", summary.reynolds_number));
                row("Rayleigh (Ra)", format!("{:.2e}", summary.rayleigh_number));
                row(if ko { "최대 유속 |u|" } else { "Max Speed" }, format!("{:.2} m/s", summary.max_velocity_m_s));
                row(if ko { "정압 강하 ΔP" } else { "Pressure Drop" }, format!("{:.2} Pa", summary.pressure_drop_pa));
                row("Cd / Cl", format!("{:.3} / {:.3}", summary.drag_coeff_cd, summary.lift_coeff_cl));
                row(if ko { "환기 ACH / 공기연령" } else { "ACH / Air Age" }, format!("{:.1} / {:.1} s", summary.air_changes_per_hour, summary.mean_air_age_s));
                row(if ko { "정체 구역 (Dead-zone)" } else { "Dead-zone %" }, format!("{:.1} %", summary.dead_zone_pct));
                row(if ko { "질량 보존 오차" } else { "Mass Bal. Err" }, format!("{:.1} %", summary.mass_balance_err_pct));
            });
    });

    if !summary.part_summaries.is_empty() {
        ui.add_space(6.0);
        card(ui, pal, if ko { "🧩 부품별 온도 판정" } else { "🧩 Component Temperatures" }, None, state, |ui, _| {
            for p in &summary.part_summaries {
                let pc = verdict_color(p.verdict, pal);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(pc));
                    ui.label(RichText::new(&p.name).size(12.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.1} / {:.0} °C", p.max_temp_c, p.max_limit_c))
                                .monospace()
                                .size(11.5)
                                .color(pc),
                        );
                    });
                });
            }
        });
    }

    ui.add_space(6.0);
    card(ui, pal, if ko { "⚡ 파라메트릭 설계 스윕 (A/B 비교)" } else { "⚡ Parametric Design Sweep" }, Some("sweep"), state, |ui, state| {
        let mut param_changed = false;
        egui::ComboBox::from_id_salt("sweep_param_combo")
            .selected_text(state.sweep_param.label(ko))
            .width(265.0)
            .show_ui(ui, |ui| {
                for sp in SweepParam::ALL {
                    if ui
                        .selectable_label(state.sweep_param == sp, sp.label(ko))
                        .clicked()
                    {
                        state.sweep_param = sp;
                        param_changed = true;
                    }
                }
            });
        if param_changed {
            state.sweep_values_str = state.sweep_param.default_values_str().into();
            state.sweep_results.clear();
        }
        ui.horizontal(|ui| {
            ui.label(if ko { "비교 값" } else { "Values" });
            ui.add(
                egui::TextEdit::singleline(&mut state.sweep_values_str)
                    .hint_text("1.0, 2.5, 4.5")
                    .desired_width(175.0),
            );
        });
        ui.horizontal(|ui| {
            ui.label(if ko { "점당 스텝" } else { "Steps/pt" });
            ui.add(egui::Slider::new(&mut state.sweep_steps, 40..=180));
        });
        ui.horizontal(|ui| {
            let run_btn = egui::Button::new(
                RichText::new(if ko { "▶ 스윕 실행 (A/B)" } else { "▶ Run Sweep" })
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(pal.accent);
            if ui
                .add_enabled(state.worker_busy.is_none(), run_btn)
                .clicked()
            {
                actions.push(UiAction::RunParametricSweep);
            }
            if state.worker_busy == Some("sweep")
                && ui
                    .button(RichText::new(if ko { "⏹ 취소" } else { "⏹ Cancel" }).color(pal.critical))
                    .clicked()
            {
                actions.push(UiAction::CancelWorker);
            }
            if !state.sweep_results.is_empty()
                && ui.button(if ko { "CSV 저장" } else { "Save CSV" }).clicked()
            {
                actions.push(UiAction::ExportSweepCsv);
            }
        });
        if state.worker_busy == Some("sweep") {
            if let Some((done, total)) = state.worker_progress {
                let frac = if total > 0 {
                    done as f32 / total as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .text(format!("{done} / {total}"))
                        .animate(true),
                );
            }
        }
        if !state.sweep_results.is_empty() {
            ui.add_space(4.0);
            egui::Grid::new("sweep_res_grid")
                .num_columns(5)
                .striped(true)
                .spacing([8.0, 3.0])
                .show(ui, |ui| {
                    ui.label(RichText::new(state.sweep_param.unit()).strong().size(11.0));
                    ui.label(RichText::new("T_max").strong().size(11.0));
                    ui.label(RichText::new("Rθ").strong().size(11.0));
                    ui.label(RichText::new("ΔP").strong().size(11.0));
                    ui.label(RichText::new(if ko { "판정" } else { "Status" }).strong().size(11.0));
                    ui.end_row();
                    for r in &state.sweep_results {
                        let vc = verdict_color(r.verdict, pal);
                        ui.label(RichText::new(format!("{:.2}", r.param_value)).monospace().size(11.0));
                        ui.label(RichText::new(format!("{:.1}°C", r.max_temp_c)).monospace().size(11.0));
                        ui.label(
                            RichText::new(
                                r.thermal_resistance_k_w
                                    .map(|v| format!("{v:.3}"))
                                    .unwrap_or_else(|| "-".into()),
                            )
                            .monospace()
                            .size(11.0),
                        );
                        ui.label(RichText::new(format!("{:.1}Pa", r.pressure_drop_pa)).monospace().size(11.0));
                        ui.label(RichText::new("●").color(vc));
                        ui.end_row();
                    }
                });
        }
    });

    ui.add_space(6.0);
    card(
        ui,
        pal,
        if ko {
            "🔬 격자 독립성 검증 (GCI · Fast→Fine)"
        } else {
            "🔬 Grid-Independence Study (GCI)"
        },
        Some("grid_study"),
        state,
        |ui, state| {
            ui.horizontal(|ui| {
                ui.label(if ko { "레벨당 스텝" } else { "Steps/lvl" });
                ui.add(egui::Slider::new(&mut state.grid_steps, 40..=160));
            });
            ui.horizontal(|ui| {
                let btn = egui::Button::new(
                    RichText::new(if ko { "▶ 격자 검증 실행" } else { "▶ Run Grid Study" })
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(pal.accent);
                if ui.add_enabled(state.worker_busy.is_none(), btn).clicked() {
                    actions.push(UiAction::RunGridStudy);
                }
                if state.worker_busy == Some("grid")
                    && ui
                        .button(
                            RichText::new(if ko { "⏹ 취소" } else { "⏹ Cancel" }).color(pal.critical),
                        )
                        .clicked()
                {
                    actions.push(UiAction::CancelWorker);
                }
                if !state.grid_results.is_empty()
                    && ui.button(if ko { "CSV 저장" } else { "Save CSV" }).clicked()
                {
                    actions.push(UiAction::ExportGridStudyCsv);
                }
            });
            if state.worker_busy == Some("grid") {
                if let Some((done, total)) = state.worker_progress {
                    let frac = if total > 0 {
                        done as f32 / total as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("{done} / {total}"))
                            .animate(true),
                    );
                }
            }
            if !state.grid_results.is_empty() {
                ui.add_space(4.0);
                egui::Grid::new("grid_study_res_grid")
                    .num_columns(5)
                    .striped(true)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new(if ko { "격자" } else { "Mesh" }).strong().size(11.0));
                        ui.label(RichText::new("Δx").strong().size(11.0));
                        ui.label(RichText::new("T_max").strong().size(11.0));
                        ui.label(RichText::new("ΔP").strong().size(11.0));
                        ui.label(RichText::new("GCI").strong().size(11.0));
                        ui.end_row();
                        for r in &state.grid_results {
                            ui.label(RichText::new(&r.preset_label).size(11.0));
                            ui.label(
                                RichText::new(format!("{:.2}mm", r.cell_size_mm))
                                    .monospace()
                                    .size(11.0),
                            );
                            ui.label(
                                RichText::new(format!("{:.1}°C", r.max_temp_c))
                                    .monospace()
                                    .size(11.0),
                            );
                            ui.label(
                                RichText::new(format!("{:.1}Pa", r.pressure_drop_pa))
                                    .monospace()
                                    .size(11.0),
                            );
                            let (gci_txt, gci_col) = match r.gci_pct {
                                Some(v) if v < 3.0 => (format!("{v:.1}%"), pal.safe),
                                Some(v) if v < 8.0 => (format!("{v:.1}%"), pal.caution),
                                Some(v) => (format!("{v:.1}%"), pal.critical),
                                None => ("-".into(), pal.text_muted),
                            };
                            ui.label(RichText::new(gci_txt).monospace().size(11.0).color(gci_col));
                            ui.end_row();
                        }
                    });
            }
        },
    );

    ui.add_space(6.0);
    card(ui, pal, if ko { "💡 설계 개선 조언" } else { "💡 Design Advice" }, Some("nusselt"), state, |ui, _| {
        let tips = if ko { &summary.advice_ko } else { &summary.advice_en };
        for tip in tips {
            ui.label(RichText::new(format!("• {tip}")).size(12.0));
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📤 내보내기 · Kreate 전송" } else { "📤 Export & Kreate Sync" }, None, state, |ui, _| {
        ui.horizontal_wrapped(|ui| {
            if ui.button(if ko { "📝 보고서 (.md)" } else { "📝 Report (.md)" }).clicked() {
                actions.push(UiAction::ExportDialog("md"));
            }
            if ui.button("ParaView (.vtk)").clicked() {
                actions.push(UiAction::ExportDialog("vtk"));
            }
            if ui.button(if ko { "단면 CSV" } else { "Slice CSV" }).clicked() {
                actions.push(UiAction::ExportDialog("csv"));
            }
            if ui.button(if ko { "유선 OBJ" } else { "Streamlines OBJ" }).clicked() {
                actions.push(UiAction::ExportDialog("obj"));
            }
        });
        ui.add_space(4.0);
        if ui
            .button(if ko { "🌊 3D 유선을 Kreate로 보내기" } else { "🌊 Send Streamlines to Kreate" })
            .clicked()
        {
            actions.push(UiAction::KreateSendStreamlines);
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new(if ko {
                "※ 본 결과는 설계 검토 참고용이며, 최종 안전 판단은 자격 있는 기술자가 확인해야 합니다."
            } else {
                "Note: Numerical guidance only; final engineering certification requires a qualified engineer."
            })
            .size(10.5)
            .color(pal.text_muted),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_viewport_hud(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
    narrow: bool,
) {
    let pos = vp_rect.left_top() + Vec2::new(10.0, 10.0);
    egui::Area::new(egui::Id::new("kflow_vp_hud"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.88))
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    let mut viz_dirty = false;
                    ui.horizontal_wrapped(|ui| {
                        let prev_field = view.field;
                        egui::ComboBox::from_id_salt("hud_field")
                            .selected_text(view.field.label(ko))
                            .width(128.0)
                            .show_ui(ui, |ui| {
                                for f in FieldKind::ALL {
                                    ui.selectable_value(&mut view.field, f, f.label(ko));
                                }
                            });
                        if view.field != prev_field {
                            viz_dirty = true;
                        }

                        if !narrow {
                            let prev_cmap = view.colormap;
                            egui::ComboBox::from_id_salt("hud_cmap")
                                .selected_text(view.colormap.label(ko))
                                .width(114.0)
                                .show_ui(ui, |ui| {
                                    for cm in ColormapKind::ALL {
                                        ui.selectable_value(&mut view.colormap, cm, cm.label(ko));
                                    }
                                });
                            if view.colormap != prev_cmap {
                                viz_dirty = true;
                            }
                        }

                        if ui
                            .checkbox(&mut view.show_slice, if ko { "단면" } else { "Slice" })
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if view.show_slice {
                            for (ax, lbl) in [
                                (SliceAxis::X, "X"),
                                (SliceAxis::Y, "Y"),
                                (SliceAxis::Z, "Z"),
                            ] {
                                if ui.selectable_label(view.slice_axis == ax, lbl).clicked()
                                    && view.slice_axis != ax
                                {
                                    view.slice_axis = ax;
                                    viz_dirty = true;
                                }
                            }
                            if ui
                                .add(
                                    egui::Slider::new(&mut view.slice_pos, 0.05..=0.95)
                                        .show_value(false)
                                        .max_decimals(2),
                                )
                                .changed()
                            {
                                viz_dirty = true;
                            }
                            if !narrow {
                                if ui
                                    .checkbox(
                                        &mut view.show_contours,
                                        if ko { "등고선" } else { "Contours" },
                                    )
                                    .changed()
                                {
                                    viz_dirty = true;
                                }
                                ui.label(
                                    RichText::new(if ko { "투명" } else { "α" })
                                        .size(11.0)
                                        .color(pal.text_muted),
                                );
                                if ui
                                    .add_sized(
                                        [56.0, 16.0],
                                        egui::Slider::new(&mut view.slice_opacity, 0.20..=0.98)
                                            .show_value(false),
                                    )
                                    .on_hover_text(if ko {
                                        "단면 불투명도 조절"
                                    } else {
                                        "Slice plane opacity"
                                    })
                                    .changed()
                                {
                                    viz_dirty = true;
                                }
                            }
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(&mut view.show_streamlines, if ko { "유선" } else { "Lines" })
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if ui
                            .checkbox(&mut view.show_vectors, if ko { "벡터(→)" } else { "Vec" })
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if ui
                            .checkbox(&mut view.show_particles, if ko { "입자" } else { "Flow" })
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if ui
                            .checkbox(
                                &mut view.show_isosurface,
                                if ko { "등온/와류면" } else { "Iso" },
                            )
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if ui
                            .checkbox(&mut view.show_probes, if ko { "센서핀" } else { "Pins" })
                            .changed()
                        {
                            viz_dirty = true;
                        }
                        if ui
                            .checkbox(&mut view.show_hotspot, if ko { "핫스팟" } else { "Peak" })
                            .on_hover_text(if ko {
                                "최고 온도 지점(T_max) 자동 3D 비콘 표시"
                            } else {
                                "Highlight 3D peak thermal hotspot (T_max)"
                            })
                            .changed()
                        {
                            viz_dirty = true;
                        }

                        let probe_btn = egui::Button::new(
                            RichText::new(if ko { "📍 프로브" } else { "📍 Probe" })
                                .size(11.5)
                                .color(if state.probe_mode { Color32::WHITE } else { pal.text }),
                        )
                        .fill(if state.probe_mode { pal.accent } else { pal.bg_panel });
                        if ui
                            .add(probe_btn)
                            .on_hover_text(if ko {
                                "활성화 후 3D 단면 위를 클릭하면 온도·유속·압력을 즉시 측정합니다"
                            } else {
                                "Click anywhere on the 3D slice plane to inspect T, |u|, Δp"
                            })
                            .clicked()
                        {
                            state.probe_mode = !state.probe_mode;
                        }

                        ui.separator();
                        if ui
                            .selectable_label(
                                view.part_mode == PartShadeMode::ThermalSurface,
                                if ko { "열화상 CAD" } else { "Thermal CAD" },
                            )
                            .clicked()
                            && view.part_mode != PartShadeMode::ThermalSurface
                        {
                            view.part_mode = PartShadeMode::ThermalSurface;
                            viz_dirty = true;
                        }
                        if ui
                            .selectable_label(
                                view.part_mode == PartShadeMode::TranslucentXray,
                                "X-Ray",
                            )
                            .clicked()
                            && view.part_mode != PartShadeMode::TranslucentXray
                        {
                            view.part_mode = PartShadeMode::TranslucentXray;
                            viz_dirty = true;
                        }

                        if !narrow {
                            ui.separator();
                            if ui.small_button("Fit").clicked() {
                                actions.push(UiAction::FitCamera);
                            }
                        }
                    });

                    if viz_dirty {
                        actions.push(UiAction::MarkGeomDirty);
                    }
                });
        });
}

/// Interactive top-right 3D XYZ Orientation Triad Gizmo with quick-snap camera view buttons.
fn draw_orientation_gizmo(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    camera: &OrbitCamera,
    actions: &mut Vec<UiAction>,
) {
    let gizmo_w = 104.0f32;
    let pos = egui::pos2(vp_rect.right() - gizmo_w - 12.0, vp_rect.top() + 10.0);
    egui::Area::new(egui::Id::new("kflow_orient_gizmo"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.84))
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(6, 6))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        let (dial_rect, _) =
                            ui.allocate_exact_size(Vec2::new(82.0, 82.0), Sense::hover());
                        let painter = ui.painter_at(dial_rect);
                        let center = dial_rect.center();
                        let outer_r = 37.0f32;
                        let shaft_r = 25.0f32;

                        // Frosted studio compass disc
                        painter.circle_filled(
                            center,
                            outer_r,
                            Color32::from_rgba_unmultiplied(12, 18, 28, 175),
                        );
                        painter.circle_stroke(
                            center,
                            outer_r,
                            Stroke::new(1.0, pal.border.linear_multiply(1.15)),
                        );

                        let (right, up, fwd) = camera.basis_axes();
                        let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

                        struct AxisDraw {
                            label: &'static str,
                            dir: [f32; 3],
                            color: Color32,
                            depth: f32,
                            sx: f32,
                            sy: f32,
                        }

                        let mut axes = [
                            (
                                "X",
                                [1.0, 0.0, 0.0],
                                Color32::from_rgb(239, 83, 80),
                            ),
                            (
                                "Y",
                                [0.0, 1.0, 0.0],
                                Color32::from_rgb(76, 175, 80),
                            ),
                            (
                                "Z",
                                [0.0, 0.0, 1.0],
                                Color32::from_rgb(66, 165, 245),
                            ),
                        ]
                        .map(|(label, dir, color)| {
                            let sx = dot3(dir, right);
                            let sy = -dot3(dir, up);
                            let depth = dot3(dir, fwd);
                            AxisDraw {
                                label,
                                dir,
                                color,
                                depth,
                                sx,
                                sy,
                            }
                        });

                        // Sort back-to-front (larger dot(dir, fwd) is further into the screen)
                        axes.sort_by(|a, b| {
                            b.depth
                                .partial_cmp(&a.depth)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });

                        // Subtle negative axis stubs for depth cue
                        for a in &axes {
                            let neg_tip = center - Vec2::new(a.sx, a.sy) * (shaft_r * 0.42);
                            painter.line_segment(
                                [center, neg_tip],
                                Stroke::new(1.1, a.color.linear_multiply(0.32)),
                            );
                        }

                        // Origin hub
                        painter.circle_filled(center, 2.6, Color32::from_rgb(210, 222, 238));

                        // Positive axes + circular end-cap badges
                        for a in &axes {
                            let _ = a.dir;
                            let tip = center + Vec2::new(a.sx, a.sy) * shaft_r;
                            let front_boost = if a.depth <= 0.0 { 1.0 } else { 0.65 };
                            let col = a.color.linear_multiply(front_boost);
                            painter.line_segment([center, tip], Stroke::new(2.2, col));
                            painter.circle_filled(tip, 7.2, col);
                            painter.text(
                                tip,
                                egui::Align2::CENTER_CENTER,
                                a.label,
                                egui::FontId::proportional(9.5),
                                Color32::WHITE,
                            );
                        }

                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for (cmd, lbl) in [
                                ("iso", "ISO"),
                                ("front", "F"),
                                ("right", "R"),
                                ("top", "T"),
                            ] {
                                let btn = egui::Button::new(RichText::new(lbl).size(9.5))
                                    .min_size(Vec2::new(19.0, 16.0));
                                if ui.add(btn).clicked() {
                                    actions.push(UiAction::StandardView(cmd));
                                }
                            }
                        });
                    });
                });
        });
}

fn draw_probe_hud(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let Some(pr) = state.last_click_probe.clone() else {
        return;
    };
    let h = 84.0f32;
    let pos = egui::pos2(vp_rect.left() + 12.0, vp_rect.bottom() - h - 12.0);
    egui::Area::new(egui::Id::new("kflow_probe_hud"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.92))
                .stroke(Stroke::new(1.2, pal.accent))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "📍 ({:.1}, {:.1}, {:.1}) mm",
                                pr.position[0] * 1000.0,
                                pr.position[1] * 1000.0,
                                pr.position[2] * 1000.0
                            ))
                            .strong()
                            .size(11.5)
                            .color(pal.accent),
                        );
                        if ui.small_button(if ko { "+ 센서 고정" } else { "+ Pin" }).clicked() {
                            actions.push(UiAction::PinActiveProbe);
                        }
                        if ui.small_button("✕").clicked() {
                            state.last_click_probe = None;
                            view.active_probe = None;
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "T = {:.2} °C  |  |u| = {:.3} m/s  |  Δp = {:.2} Pa",
                            pr.temperature_c, pr.speed, pr.pressure_pa
                        ))
                        .monospace()
                        .size(11.5)
                        .color(pal.text),
                    );
                    ui.label(
                        RichText::new(format!(
                            "τ_age = {:.1} s  |  CO₂ = {:.0} ppm  |  α = {:.2}",
                            pr.air_age_s, pr.species_ppm, pr.liquid_alpha
                        ))
                        .monospace()
                        .size(10.5)
                        .color(pal.text_muted),
                    );
                });
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_colorbar_hud(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    view: &mut ViewportSettings,
    v_min: f32,
    v_max: f32,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let w = 228.0f32;
    let h = if view.scale_lock { 82.0f32 } else { 60.0f32 };
    let pos = egui::pos2(vp_rect.right() - w - 12.0, vp_rect.bottom() - h - 12.0);
    egui::Area::new(egui::Id::new("kflow_colorbar"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.88))
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width(w - 20.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(view.field.label(ko))
                                .strong()
                                .size(11.5)
                                .color(pal.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let lock_lbl = if view.scale_lock { "🔒" } else { "🔓" };
                            if ui
                                .small_button(lock_lbl)
                                .on_hover_text(if ko {
                                    "컬러바 범위 수동 잠금 (설계안 A/B 동일 스케일 비교)"
                                } else {
                                    "Lock colorbar min/max range for A/B comparisons"
                                })
                                .clicked()
                            {
                                view.scale_lock = !view.scale_lock;
                                if view.scale_lock {
                                    view.scale_min = v_min;
                                    view.scale_max = (v_max).max(v_min + 0.1);
                                }
                                actions.push(UiAction::MarkGeomDirty);
                            }
                        });
                    });
                    let (bar_rect, _) =
                        ui.allocate_exact_size(Vec2::new(w - 22.0, 12.0), Sense::hover());
                    let segs = 32usize;
                    let seg_w = bar_rect.width() / segs as f32;
                    for s in 0..segs {
                        let t = s as f32 / (segs - 1) as f32;
                        let rgb = view.colormap.sample(t);
                        let col = Color32::from_rgb(
                            (rgb[0] * 255.0) as u8,
                            (rgb[1] * 255.0) as u8,
                            (rgb[2] * 255.0) as u8,
                        );
                        let r = Rect::from_min_size(
                            egui::pos2(bar_rect.left() + s as f32 * seg_w, bar_rect.top()),
                            Vec2::new(seg_w + 0.6, bar_rect.height()),
                        );
                        ui.painter().rect_filled(r, 0.0, col);
                    }
                    if view.scale_lock {
                        ui.horizontal(|ui| {
                            let mut changed = false;
                            changed |= ui
                                .add(egui::DragValue::new(&mut view.scale_min).speed(0.5))
                                .changed();
                            ui.label("~");
                            changed |= ui
                                .add(egui::DragValue::new(&mut view.scale_max).speed(0.5))
                                .changed();
                            ui.label(RichText::new(view.field.unit()).size(10.5).color(pal.text_muted));
                            if changed {
                                if view.scale_max <= view.scale_min + 0.01 {
                                    view.scale_max = view.scale_min + 0.1;
                                }
                                actions.push(UiAction::MarkGeomDirty);
                            }
                        });
                    } else {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{:.1}", v_min)).monospace().size(11.0));
                            ui.with_layout(
                                Layout::centered_and_justified(egui::Direction::LeftToRight),
                                |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{:.1} {}",
                                            0.5 * (v_min + v_max),
                                            view.field.unit()
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(pal.text_muted),
                                    );
                                },
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{:.1}", v_max)).monospace().size(11.0),
                                );
                            });
                        });
                    }
                });
        });
}

fn draw_multi_probe_chart(
    ui: &mut egui::Ui,
    pal: Palette,
    project: &Project,
    history: &[ProbeHistoryPoint],
    ko: bool,
) {
    let colors = [
        Color32::from_rgb(56, 189, 248),
        Color32::from_rgb(248, 113, 113),
        Color32::from_rgb(74, 222, 128),
        Color32::from_rgb(250, 204, 21),
        Color32::from_rgb(192, 132, 252),
    ];
    ui.label(
        RichText::new(if ko {
            "센서 온도 시계열 T(t) (°C)"
        } else {
            "Probe Time-History T(t) (°C)"
        })
        .size(11.5)
        .color(pal.text_muted),
    );
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 68.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(4), pal.bg_panel);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, pal.border),
        egui::StrokeKind::Inside,
    );

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for pt in history {
        for &(_, t) in &pt.readings {
            lo = lo.min(t);
            hi = hi.max(t);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return;
    }
    let span = (hi - lo).abs().max(0.5);
    let n = history.len().max(2);
    for (pi, probe) in project.probes.iter().enumerate() {
        let col = colors[pi % colors.len()];
        let pts: Vec<egui::Pos2> = history
            .iter()
            .enumerate()
            .filter_map(|(i, pt)| {
                let (_, t) = pt.readings.iter().find(|(id, _)| *id == probe.id)?;
                let x = rect.left() + 4.0 + (rect.width() - 8.0) * (i as f32 / (n - 1) as f32);
                let y = rect.bottom() - 4.0 - (rect.height() - 8.0) * ((*t - lo) / span);
                Some(egui::pos2(x, y))
            })
            .collect();
        if pts.len() >= 2 {
            ui.painter().add(egui::Shape::line(pts, Stroke::new(1.7, col)));
        }
    }
    ui.horizontal_wrapped(|ui| {
        for (pi, probe) in project.probes.iter().enumerate() {
            let col = colors[pi % colors.len()];
            ui.label(RichText::new(format!("■ {}", probe.name)).size(10.5).color(col));
        }
    });
}

fn draw_sparkline(
    ui: &mut egui::Ui,
    pal: Palette,
    values: Vec<f32>,
    title: &str,
    color: Color32,
) {
    ui.label(RichText::new(title).size(11.5).color(pal.text_muted));
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 56.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(4), pal.bg_panel);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, pal.border),
        egui::StrokeKind::Inside,
    );
    if values.len() < 2 {
        return;
    }
    let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (hi - lo).abs().max(1e-4);
    let pts: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = rect.left() + 4.0 + (rect.width() - 8.0) * (i as f32 / (values.len() - 1) as f32);
            let y = rect.bottom() - 4.0 - (rect.height() - 8.0) * ((v - lo) / span);
            egui::pos2(x, y)
        })
        .collect();
    ui.painter().add(egui::Shape::line(pts, Stroke::new(1.8, color)));
}

fn card(
    ui: &mut egui::Ui,
    pal: Palette,
    title: &str,
    help_key: Option<&'static str>,
    state: &mut UiState,
    body: impl FnOnce(&mut egui::Ui, &mut UiState),
) {
    Frame::NONE
        .fill(pal.bg_card)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).strong().size(13.0).color(pal.text));
                if let Some(hk) = help_key {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("?").clicked() {
                            state.active_help = Some(hk);
                        }
                    });
                }
            });
            ui.add_space(4.0);
            body(ui, state);
        });
}

fn verdict_color(v: SafetyVerdict, pal: Palette) -> Color32 {
    match v {
        SafetyVerdict::Safe => pal.safe,
        SafetyVerdict::Caution => pal.caution,
        SafetyVerdict::Critical => pal.critical,
    }
}
