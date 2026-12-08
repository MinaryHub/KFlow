//! Beginner-friendly 6-step pure 3D Fluid Dynamics (CFD) workflow UI + Expert controls + Floating 3D Viewport HUD.

use std::path::PathBuf;

use egui::{Align, Color32, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, Vec2};
use kflow_model::{
    altitude_density_factor, builtin_fluids, help_topic, list_presets, parse_quantity,
    FaceBoundary, FaceId, FlowDirection, GridPreset, Language, PartRole, PartShape, Project,
    QuantityKind, SimulationGoal, SolverBackendPref, TurbulenceModel, WarningSeverity,
};
use kflow_render::{OrbitCamera, PartShadeMode, SliceAxis, ViewportSettings};
use kflow_solver::{
    cd_realworld_hint, speed_realworld_hint, ColormapKind, FieldKind, GridStudyRow, LineRakePoint,
    PointProbe, ProbeHistoryPoint, ResidualPoint, SafetyVerdict, SimulationSummary, SweepParam,
    SweepRow,
};
use kflow_updater::{InstallOutcome, ReleaseInfo, TargetPlatform, CURRENT_VERSION};

use crate::theme::Palette;

#[derive(Clone, Debug, Default)]
pub enum UpdateUiStatus {
    #[default]
    Idle,
    Checking,
    UpToDate {
        latest: String,
        html_url: String,
    },
    Available(ReleaseInfo),
    Downloading {
        release: ReleaseInfo,
        downloaded: u64,
        total: Option<u64>,
    },
    Installed {
        release: ReleaseInfo,
        outcome: InstallOutcome,
    },
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EasyStep {
    #[default]
    ModelGoal = 0,
    FlowQuality = 1,
    ResultsCompare = 2,
}

impl EasyStep {
    pub const ALL: [Self; 3] = [Self::ModelGoal, Self::FlowQuality, Self::ResultsCompare];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::ModelGoal, true) => "1. 모델·목적",
            (Self::ModelGoal, false) => "1. Model",
            (Self::FlowQuality, true) => "2. 유동·품질",
            (Self::FlowQuality, false) => "2. Flow",
            (Self::ResultsCompare, true) => "3. 결과·비교",
            (Self::ResultsCompare, false) => "3. Results",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoSolvePhase {
    Warmup,
    Stabilizing,
    TimeAveraging,
    Completed,
}

impl AutoSolvePhase {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Warmup, true) => "1/3 유동 워밍업 (소프트 스타트)…",
            (Self::Warmup, false) => "1/3 Flow Warmup (Soft Ramp)…",
            (Self::Stabilizing, true) => "2/3 유동 안정화·수렴 확인 중…",
            (Self::Stabilizing, false) => "2/3 Stabilizing Flow…",
            (Self::TimeAveraging, true) => "3/3 정밀 시간 평균화 수집 중…",
            (Self::TimeAveraging, false) => "3/3 Collecting Time-Averaged Stats…",
            (Self::Completed, true) => "✅ 자동 해석 완료!",
            (Self::Completed, false) => "✅ Auto-Solve Complete!",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AutoSolveState {
    pub phase: AutoSolvePhase,
    pub start_step: u64,
    pub warmup_target: u64,
    pub stabilize_target: u64,
    pub avg_target: u64,
    pub washout_reset_done: bool,
}

impl AutoSolveState {
    pub fn new(current_step: u64, grid: GridPreset) -> Self {
        let (w, s, a) = match grid {
            GridPreset::Fast => (36, 90, 140),
            GridPreset::Standard | GridPreset::Custom => (40, 110, 170),
            GridPreset::Fine => (44, 130, 200),
            GridPreset::Ultra => (48, 150, 220),
        };
        Self {
            phase: AutoSolvePhase::Warmup,
            start_step: current_step,
            warmup_target: current_step + w,
            stabilize_target: current_step + s,
            avg_target: current_step + a,
            washout_reset_done: false,
        }
    }

    pub fn progress(&self, current_step: u64) -> f32 {
        let span = self.avg_target.saturating_sub(self.start_step).max(1) as f32;
        let done = current_step.saturating_sub(self.start_step) as f32;
        (done / span).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct BaselineSnapshot {
    pub label: String,
    pub grid_label: String,
    pub max_speed_m_s: f32,
    pub pressure_drop_pa: f32,
    pub drag_coeff_cd: f32,
    pub dead_zone_pct: f32,
    pub mean_species_ppm: f32,
    pub max_temp_c: f32,
    pub fan_flow_cfm: f32,
}

impl BaselineSnapshot {
    pub fn capture(project: &Project, summary: &SimulationSummary, ko: bool) -> Self {
        Self {
            label: project.name.clone(),
            grid_label: format!(
                "{} ({}×{}×{})",
                project.domain.grid_preset.label(ko),
                summary.grid_dims[0],
                summary.grid_dims[1],
                summary.grid_dims[2]
            ),
            max_speed_m_s: summary.max_velocity_m_s,
            pressure_drop_pa: summary.pressure_drop_pa,
            drag_coeff_cd: summary.drag_coeff_cd,
            dead_zone_pct: summary.dead_zone_pct,
            mean_species_ppm: summary.mean_species_ppm,
            max_temp_c: summary.max_temp_c,
            fan_flow_cfm: summary.fan_flow_cfm,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WizardStep {
    ModelKreate = 0,
    FluidDomain = 1,
    BoundaryFlow = 2,
    PhysicsSolver = 3,
    RunMonitor = 4,
    ResultsReport = 5,
}

impl WizardStep {
    pub const ALL: [Self; 6] = [
        Self::ModelKreate,
        Self::FluidDomain,
        Self::BoundaryFlow,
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
            (Self::BoundaryFlow, true) => "3. 경계·유동원",
            (Self::BoundaryFlow, false) => "3. Flow BCs",
            (Self::PhysicsSolver, true) => "4. 난류·열·다상",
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
    ResetTimeAverages,
    SampleLineRake,
    ExportLineRakeCsv,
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
    FixExpandDomain,
    ApplyGoalWizard,
    StartAutoSolve,
    CancelAutoSolve,
    WarmStartRefine(GridPreset),
    SaveBaselineA,
    ClearBaselineA,
    MarkGeomDirty,
    CheckForUpdates { silent: bool },
    StartUpdateInstall,
    CancelUpdate,
    SkipUpdateVersion(String),
    ToggleAutoUpdateCheck(bool),
    OpenUpdateReleasePage(Option<String>),
    RelaunchUpdatedApp(PathBuf),
    InstallAndroidApk(PathBuf),
    ToggleMobileLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MobileTab {
    #[default]
    View,
    Model,
    Flow,
    Run,
    Results,
}

impl MobileTab {
    pub const ALL: [Self; 5] = [
        Self::View,
        Self::Model,
        Self::Flow,
        Self::Run,
        Self::Results,
    ];

    pub fn icon(self) -> &'static str {
        match self {
            Self::View => "🌐",
            Self::Model => "📦",
            Self::Flow => "🌀",
            Self::Run => "▶",
            Self::Results => "📊",
        }
    }

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::View, true) => "뷰",
            (Self::View, false) => "View",
            (Self::Model, true) => "모델",
            (Self::Model, false) => "Model",
            (Self::Flow, true) => "경계",
            (Self::Flow, false) => "Flow",
            (Self::Run, true) => "실행",
            (Self::Run, false) => "Run",
            (Self::Results, true) => "결과",
            (Self::Results, false) => "Results",
        }
    }
}

pub struct UiState {
    pub easy_mode: bool,
    pub easy_step: EasyStep,
    pub step: WizardStep,
    pub lang: Language,
    pub dark: bool,
    pub running: bool,
    pub steps_per_frame: usize,
    pub show_sidebar: bool,
    pub goal_wizard_open: bool,
    pub wizard_goal: SimulationGoal,
    pub wizard_dir: FlowDirection,
    pub wizard_speed: f32,
    pub wizard_quality: GridPreset,
    pub auto_solve: Option<AutoSolveState>,
    pub baseline_a: Option<BaselineSnapshot>,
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
    pub peak_pos: Option<[f32; 3]>,
    pub peak_value: f32,
    pub can_undo: bool,
    pub can_redo: bool,
    pub probe_mode: bool,
    pub last_click_probe: Option<PointProbe>,
    pub rake_show_3d: bool,
    pub rake_norm_a: [f32; 3],
    pub rake_norm_b: [f32; 3],
    pub rake_metric: u8,
    pub rake_points: Vec<LineRakePoint>,
    pub sweep_param: SweepParam,
    pub sweep_values_str: String,
    pub sweep_steps: usize,
    pub sweep_results: Vec<SweepRow>,
    pub grid_steps: usize,
    pub grid_results: Vec<GridStudyRow>,
    pub worker_busy: Option<&'static str>,
    pub worker_progress: Option<(usize, usize)>,
    pub update_status: UpdateUiStatus,
    pub update_modal_open: bool,
    pub auto_update_check: bool,
    pub skipped_update_tag: Option<String>,
    pub mobile_force: bool,
    pub mobile_tab: MobileTab,
    pub mobile_sheet_expanded: bool,
    pub mobile_viz_open: bool,
    pub mobile_pan_mode: bool,
    pub mobile_menu_open: bool,
    pub mobile_view_cycle: usize,
    pub touch_theme_applied: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            easy_mode: true,
            easy_step: EasyStep::ModelGoal,
            step: WizardStep::ModelKreate,
            lang: Language::Ko,
            dark: true,
            running: true,
            steps_per_frame: 3,
            show_sidebar: true,
            goal_wizard_open: false,
            wizard_goal: SimulationGoal::WindTunnel,
            wizard_dir: FlowDirection::PlusX,
            wizard_speed: SimulationGoal::WindTunnel.default_speed(),
            wizard_quality: GridPreset::Standard,
            auto_solve: None,
            baseline_a: None,
            kreate_session_addr: "127.0.0.1:7878".into(),
            kreate_session_key: String::new(),
            kreate_session_active: false,
            kreate_status: String::new(),
            status_banner: "프리셋이 준비되었습니다 — '원클릭 자동 해석' 또는 실시간 3D 유동을 확인하세요.".into(),
            active_help: None,
            expr_buf: String::new(),
            bridge_port: None,
            field_min: 0.0,
            field_max: 15.0,
            peak_pos: None,
            peak_value: 0.0,
            can_undo: false,
            can_redo: false,
            probe_mode: false,
            last_click_probe: None,
            rake_show_3d: false,
            rake_norm_a: [0.06, 0.5, 0.5],
            rake_norm_b: [0.94, 0.5, 0.5],
            rake_metric: 0,
            rake_points: Vec::new(),
            sweep_param: SweepParam::InletVelocity,
            sweep_values_str: SweepParam::InletVelocity.default_values_str().into(),
            sweep_steps: 80,
            sweep_results: Vec::new(),
            grid_steps: 70,
            grid_results: Vec::new(),
            worker_busy: None,
            worker_progress: None,
            update_status: UpdateUiStatus::Idle,
            update_modal_open: false,
            auto_update_check: true,
            skipped_update_tag: None,
            mobile_force: cfg!(target_os = "android"),
            mobile_tab: MobileTab::View,
            mobile_sheet_expanded: false,
            mobile_viz_open: false,
            mobile_pan_mode: false,
            mobile_menu_open: false,
            mobile_view_cycle: 0,
            touch_theme_applied: cfg!(target_os = "android"),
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
    let total_h = ui.max_rect().height();
    let is_mobile = cfg!(target_os = "android") || total_w < 820.0 || state.mobile_force;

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

    let viewport_rect = if is_mobile {
        draw_mobile_shell(
            ui,
            pal,
            state,
            project,
            view,
            camera,
            summary,
            history,
            probe_history,
            viewport_tex_id,
            actions,
            ko,
            total_w,
            total_h,
        )
    } else {
        draw_desktop_shell(
            ui,
            pal,
            state,
            project,
            view,
            camera,
            summary,
            history,
            probe_history,
            viewport_tex_id,
            actions,
            ko,
        )
    };

    // Optional Contextual Help Modal (responsive width for narrow phones)
    if let Some(key) = state.active_help {
        let topic = help_topic(key, state.lang);
        let mut open = true;
        let max_w = (total_w - 32.0).clamp(260.0, 420.0);
        egui::Window::new(format!("?  {}", topic.title))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ui.ctx(), |ui| {
                ui.set_max_width(max_w);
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

    // Optional Auto-Update Modal
    if state.update_modal_open {
        draw_update_modal(ui.ctx(), pal, state, actions, ko, total_w);
    }

    // Optional Goal-Based 3-Question CAD Auto-Setup Wizard Modal
    if state.goal_wizard_open {
        draw_goal_wizard_modal(ui.ctx(), pal, state, actions, ko, total_w);
    }

    viewport_rect
}

#[allow(clippy::too_many_arguments)]
fn draw_desktop_shell(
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
    ko: bool,
) -> Rect {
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
                ui.label(
                    RichText::new("KFlow")
                        .strong()
                        .size(17.0)
                        .color(pal.accent),
                );
                let ver_btn = egui::Button::new(
                    RichText::new(format!("v{CURRENT_VERSION}"))
                        .monospace()
                        .size(11.0)
                        .color(pal.text_muted),
                )
                .fill(pal.bg_card)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(10));
                if ui
                    .add(ver_btn)
                    .on_hover_text(if ko {
                        format!("KFlow v{CURRENT_VERSION} · 클릭하여 업데이트 확인")
                    } else {
                        format!("KFlow v{CURRENT_VERSION} · Click to check for updates")
                    })
                    .clicked()
                {
                    state.update_modal_open = true;
                    if matches!(
                        state.update_status,
                        UpdateUiStatus::Idle
                            | UpdateUiStatus::UpToDate { .. }
                            | UpdateUiStatus::Error(_)
                    ) {
                        actions.push(UiAction::CheckForUpdates { silent: false });
                    }
                }
                ui.separator();

                // Easy Mode ↔ Pro Mode Segmented Pill
                let easy_btn = egui::Button::new(
                    RichText::new(if ko { "✨ 간편" } else { "✨ Easy" })
                        .size(11.5)
                        .strong()
                        .color(if state.easy_mode { Color32::WHITE } else { pal.text_muted }),
                )
                .fill(if state.easy_mode { pal.accent } else { pal.bg_card })
                .corner_radius(CornerRadius::same(10));
                if ui
                    .add(easy_btn)
                    .on_hover_text(if ko {
                        "비전문가용 3단계 간편 모드 (자동 설정 · 원클릭 해석 · 생활 단위 번역)"
                    } else {
                        "3-Step Easy Mode (Goal Wizard · 1-Click Auto-Solve · Plain-Language Metrics)"
                    })
                    .clicked()
                {
                    state.easy_mode = true;
                }
                let pro_btn = egui::Button::new(
                    RichText::new(if ko { "⚙ 전문가" } else { "⚙ Pro" })
                        .size(11.5)
                        .strong()
                        .color(if !state.easy_mode { Color32::WHITE } else { pal.text_muted }),
                )
                .fill(if !state.easy_mode { pal.accent } else { pal.bg_card })
                .corner_radius(CornerRadius::same(10));
                if ui
                    .add(pro_btn)
                    .on_hover_text(if ko {
                        "전문가용 6단계 CFD 워크벤치 (WALE LES · 경계조건 · 라인 레이크 · 파라메트릭 스윕)"
                    } else {
                        "6-Step Pro CFD Workbench (WALE LES · Full BCs · Line Rake · Parametric Sweep)"
                    })
                    .clicked()
                {
                    state.easy_mode = false;
                }
                ui.separator();

                // Play / Pause + Auto-Solve + Step + Reset + Undo / Redo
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
                    if !state.running {
                        state.auto_solve = None;
                    }
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(if ko { "🪄 자동 설정" } else { "🪄 Auto-Setup" })
                                .size(11.5)
                                .color(pal.text),
                        )
                        .fill(pal.bg_card),
                    )
                    .on_hover_text(if ko {
                        "3가지 질문으로 유동 방향·속도·물성·격자를 자동 설정합니다"
                    } else {
                        "3-question Goal-Based CAD Auto-Setup Wizard"
                    })
                    .clicked()
                {
                    state.goal_wizard_open = true;
                }
                if !state.easy_mode && ui.button(if ko { "+50 스텝" } else { "+50 Steps" }).clicked() {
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
                    .width(210.0)
                    .show_ui(ui, |ui| {
                        for p in list_presets() {
                            let title = if ko { p.title_ko } else { p.title_en };
                            let selected = project.preset_id.as_deref() == Some(p.id);
                            if ui.selectable_label(selected, title).clicked() {
                                actions.push(UiAction::LoadPreset(p.id.to_string()));
                            }
                        }
                    });

                if ui.button(if ko { "📂 열기" } else { "📂 Open" }).clicked() {
                    actions.push(UiAction::OpenFileDialog);
                }
                if ui.button(if ko { "💾 저장" } else { "💾 Save" }).clicked() {
                    actions.push(UiAction::SaveProjectDialog);
                }
                if ui
                    .button(if ko { "🔗 Kreate" } else { "🔗 Kreate" })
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

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .button(if state.dark { "☀" } else { "🌙" })
                        .on_hover_text(if ko { "라이트 / 다크 테마 전환" } else { "Toggle Theme" })
                        .clicked()
                    {
                        actions.push(UiAction::ToggleTheme);
                    }
                    if ui
                        .button("📱")
                        .on_hover_text(if ko {
                            "모바일 · 터치 UI 모드로 전환"
                        } else {
                            "Switch to Mobile / Touch UI"
                        })
                        .clicked()
                    {
                        actions.push(UiAction::ToggleMobileLayout);
                    }
                    if ui.button(if ko { "EN" } else { "한국어" }).clicked() {
                        state.lang = if ko { Language::En } else { Language::Ko };
                    }
                    // Manual Check-for-Updates Button
                    if ui
                        .button("🔄")
                        .on_hover_text(if ko {
                            format!("업데이트 확인 (현재 v{CURRENT_VERSION})")
                        } else {
                            format!("Check for Updates (v{CURRENT_VERSION})")
                        })
                        .clicked()
                    {
                        state.update_modal_open = true;
                        if matches!(
                            state.update_status,
                            UpdateUiStatus::Idle
                                | UpdateUiStatus::UpToDate { .. }
                                | UpdateUiStatus::Error(_)
                        ) {
                            actions.push(UiAction::CheckForUpdates { silent: false });
                        }
                    }

                    draw_update_badge_pill(ui, pal, state, ko);

                    // Fluid Verdict Pill
                    let v_col = verdict_color(summary.overall_verdict, pal);
                    Frame::NONE
                        .fill(v_col.linear_multiply(0.18))
                        .stroke(Stroke::new(1.0, v_col))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} · {:.1} m/s",
                                    summary.overall_verdict.label(ko),
                                    summary.max_velocity_m_s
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
                if summary.steps > 0 {
                    ui.separator();
                    let conf_col = if summary.confidence_pct >= 80.0 {
                        pal.safe
                    } else if summary.confidence_pct >= 55.0 {
                        pal.caution
                    } else {
                        pal.text_muted
                    };
                    ui.label(
                        RichText::new(if ko {
                            format!("신뢰도 {:.0}%", summary.confidence_pct)
                        } else {
                            format!("Confidence {:.0}%", summary.confidence_pct)
                        })
                        .strong()
                        .size(11.5)
                        .color(conf_col),
                    );
                }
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

    // 3. Left Guided Sidebar (3-Step Easy Mode OR 6-Step Pro Mode)
    egui::Panel::left("kflow_wizard_panel")
        .resizable(true)
        .default_size(355.0)
        .min_size(280.0)
        .max_size(470.0)
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin::same(10))
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            if state.easy_mode {
                // 3-step clean Easy Mode navigation pills
                egui::Grid::new("easy_nav_grid")
                    .num_columns(3)
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        for step in EasyStep::ALL {
                            let active = state.easy_step == step;
                            let btn = egui::Button::new(
                                RichText::new(step.label(ko))
                                    .size(12.5)
                                    .strong()
                                    .color(if active { Color32::WHITE } else { pal.text }),
                            )
                            .fill(if active { pal.accent } else { pal.bg_card })
                            .min_size(Vec2::new(102.0, 30.0));
                            if ui.add(btn).clicked() {
                                state.easy_step = step;
                            }
                        }
                        ui.end_row();
                    });
                ui.add_space(6.0);
                ui.separator();
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_easy_sidebar(ui, pal, state, project, view, summary, actions, ko);
                    });
            } else {
                // 6-step Pro navigation pills (2 rows of 3)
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
                    .show(ui, |ui| {
                        draw_active_wizard_step(
                            ui,
                            pal,
                            state,
                            project,
                            view,
                            summary,
                            history,
                            probe_history,
                            actions,
                            ko,
                        );
                    });
            }
        });

    // 4. Central 3D Interactive Viewport + Floating HUD + Colorbar + Probe Card
    let mut viewport_rect = Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(640.0, 480.0));
    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(ui, |ui| {
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
            viewport_rect = rect;

            ui.painter().image(
                viewport_tex_id,
                rect,
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );

            draw_viewport_3d_labels(ui, pal, rect, state, view, camera, summary);
            handle_viewport_gestures(ui, rect, &resp, state, camera, actions, false);

            draw_viewport_hud(ui, pal, rect, state, view, actions, ko, false);
            draw_orientation_gizmo(ui, pal, rect, camera, actions);
            draw_probe_hud(ui, pal, rect, state, view, actions, ko, false);
            draw_colorbar_hud(
                ui,
                pal,
                rect,
                view,
                state.field_min,
                state.field_max,
                actions,
                ko,
                false,
            );
        });

    viewport_rect
}

fn short_mobile_title(name: &str) -> String {
    let trimmed = name.split('(').next().unwrap_or(name).trim();
    let max_chars = 16;
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(max_chars - 1).collect();
        s.push('…');
        s
    }
}

/// Touch-native Mobile & Tablet Shell:
/// - Safe-area compact top app bar with Brand + clickable Version pill, Preset selector, Update badge, Run/Pause pill, & Overflow menu
/// - Thumb-reachable 5-tab bottom navigation bar (`뷰 · 모델 · 경계 · 실행 · 결과`) with active accent bar & live status dots
/// - Expandable bottom sheet (`Half 46%` / `Full 80%`) with interactive grab-handle & pill sub-step switcher
/// - Unobstructed full-screen 3D CFD viewport with 2-finger pinch/pan, labeled right-edge thumb action rail,
///   scrollable visualization drawer, interactive telemetry chip, floating status toast, and compact colorbar
#[allow(clippy::too_many_arguments)]
fn draw_mobile_shell(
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
    ko: bool,
    total_w: f32,
    total_h: f32,
) -> Rect {
    // Respect Android punch-hole status bar & gesture navigation pill safe areas
    let top_inset: i8 = if cfg!(target_os = "android") { 34 } else { 8 };
    let bottom_inset: i8 = if cfg!(target_os = "android") { 20 } else { 8 };

    // 1. Compact Mobile Top App Bar (Brand + Version Pill + Preset + Play/Pause + Menu)
    egui::Panel::top("kflow_mobile_top_bar")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin {
                    left: 10,
                    right: 10,
                    top: top_inset,
                    bottom: 8,
                })
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                ui.label(
                    RichText::new("KFlow")
                        .strong()
                        .size(16.5)
                        .color(pal.accent),
                );

                // Tappable Version Pill (`v0.7.0`) -> opens Update & Version Info modal
                let ver_pill = egui::Button::new(
                    RichText::new(format!("v{CURRENT_VERSION}"))
                        .monospace()
                        .size(10.5)
                        .color(pal.text_muted),
                )
                .fill(pal.bg_card)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(10))
                .min_size(Vec2::new(46.0, 24.0));
                if ui.add(ver_pill).clicked() {
                    state.mobile_menu_open = false;
                    state.update_modal_open = true;
                }

                // Compact Preset Dropdown with trimmed label so it never crowds right controls
                let combo_w = (total_w - 255.0).clamp(84.0, 195.0);
                egui::ComboBox::from_id_salt("mobile_top_preset")
                    .selected_text(format!("📦 {}", short_mobile_title(&project.name)))
                    .width(combo_w)
                    .show_ui(ui, |ui| {
                        for p in list_presets() {
                            let title = if ko { p.title_ko } else { p.title_en };
                            let selected = project.preset_id.as_deref() == Some(p.id);
                            if ui.selectable_label(selected, title).clicked() {
                                actions.push(UiAction::LoadPreset(p.id.to_string()));
                            }
                        }
                    });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    // Overflow Menu Button (Version / Theme / Lang / Update / File / Undo / Desktop Mode)
                    let menu_btn = egui::Button::new(
                        RichText::new("⋮")
                            .strong()
                            .size(18.0)
                            .color(if state.mobile_menu_open {
                                Color32::WHITE
                            } else {
                                pal.text
                            }),
                    )
                    .fill(if state.mobile_menu_open {
                        pal.accent
                    } else {
                        pal.bg_card
                    })
                    .corner_radius(CornerRadius::same(10))
                    .min_size(Vec2::new(38.0, 36.0));
                    if ui.add(menu_btn).clicked() {
                        state.mobile_menu_open = !state.mobile_menu_open;
                    }

                    // Tactile Play / Pause Pill
                    let run_btn = if state.running {
                        egui::Button::new(
                            RichText::new("⏸")
                                .strong()
                                .size(15.5)
                                .color(Color32::WHITE),
                        )
                        .fill(pal.caution)
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(42.0, 36.0))
                    } else {
                        egui::Button::new(
                            RichText::new("▶")
                                .strong()
                                .size(15.5)
                                .color(Color32::WHITE),
                        )
                        .fill(pal.accent)
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(42.0, 36.0))
                    };
                    if ui.add(run_btn).clicked() {
                        state.running = !state.running;
                    }

                    // Update available pill (if any)
                    draw_update_badge_pill(ui, pal, state, ko);
                });
            });
        });

    // 2. Thumb-Reachable 5-Tab Bottom Navigation Bar (Material-3 Tinted Pill + Accent Top Indicator)
    egui::Panel::bottom("kflow_mobile_bottom_nav")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin {
                    left: 8,
                    right: 8,
                    top: 6,
                    bottom: bottom_inset,
                })
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            let tab_w = ((total_w - 36.0) / 5.0).max(52.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for tab in MobileTab::ALL {
                    let active = state.mobile_tab == tab;
                    let text = format!("{}\n{}", tab.icon(), tab.label(ko));
                    let fill = if active {
                        pal.accent.linear_multiply(0.20)
                    } else {
                        Color32::TRANSPARENT
                    };
                    let fg = if active { pal.accent } else { pal.text_muted };
                    let btn = egui::Button::new(
                        RichText::new(text)
                            .size(11.5)
                            .strong()
                            .color(fg),
                    )
                    .fill(fill)
                    .stroke(if active {
                        Stroke::new(1.0, pal.accent.linear_multiply(0.55))
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(12))
                    .min_size(Vec2::new(tab_w, 46.0));

                    let resp = ui.add(btn);

                    // Crisp top accent bar for active tab
                    if active {
                        let r = resp.rect;
                        let bar_w = (r.width() * 0.42).clamp(18.0, 32.0);
                        let bar = Rect::from_center_size(
                            egui::pos2(r.center().x, r.top() + 2.5),
                            Vec2::new(bar_w, 3.0),
                        );
                        ui.painter().rect_filled(bar, CornerRadius::same(2), pal.accent);
                    }

                    // Live status dot on Run (running green) and Results (verdict color)
                    if tab == MobileTab::Run && state.running {
                        let dot_pos = egui::pos2(resp.rect.right() - 10.0, resp.rect.top() + 9.0);
                        ui.painter().circle_filled(dot_pos, 3.5, pal.safe);
                    } else if tab == MobileTab::Results && summary.steps > 0 {
                        let dot_pos = egui::pos2(resp.rect.right() - 10.0, resp.rect.top() + 9.0);
                        ui.painter()
                            .circle_filled(dot_pos, 3.5, verdict_color(summary.overall_verdict, pal));
                    }

                    if resp.clicked() {
                        state.mobile_menu_open = false;
                        if active && tab != MobileTab::View {
                            // Tap active sheet tab again -> collapse to full-screen 3D view
                            state.mobile_tab = MobileTab::View;
                        } else {
                            state.mobile_tab = tab;
                            state.mobile_viz_open = false;
                            match tab {
                                MobileTab::View => {}
                                MobileTab::Model => {
                                    if !matches!(
                                        state.step,
                                        WizardStep::ModelKreate | WizardStep::FluidDomain
                                    ) {
                                        state.step = WizardStep::ModelKreate;
                                    }
                                }
                                MobileTab::Flow => {
                                    if !matches!(
                                        state.step,
                                        WizardStep::BoundaryFlow | WizardStep::PhysicsSolver
                                    ) {
                                        state.step = WizardStep::BoundaryFlow;
                                    }
                                }
                                MobileTab::Run => state.step = WizardStep::RunMonitor,
                                MobileTab::Results => state.step = WizardStep::ResultsReport,
                            }
                        }
                    }
                }
            });
        });

    // 3. Expandable Bottom Sheet (Half 46% / Full 80%) with Interactive Grab Handle
    if state.mobile_tab != MobileTab::View {
        let sheet_h = if state.mobile_sheet_expanded {
            (total_h * 0.80).clamp(270.0, total_h - 115.0)
        } else {
            (total_h * 0.46).clamp(220.0, total_h * 0.56)
        };
        egui::Panel::bottom("kflow_mobile_sheet")
            .exact_size(sheet_h)
            .frame(
                Frame::NONE
                    .fill(pal.bg_panel)
                    .corner_radius(CornerRadius {
                        nw: 16,
                        ne: 16,
                        sw: 0,
                        se: 0,
                    })
                    .inner_margin(Margin::symmetric(12, 6))
                    .stroke(Stroke::new(1.2, pal.border)),
            )
            .show(ui, |ui| {
                // Interactive Centered Grab Pill Handle (tap to toggle Half <-> Full height)
                let (handle_rect, handle_resp) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 16.0), Sense::click());
                let pill = Rect::from_center_size(handle_rect.center(), Vec2::new(42.0, 4.5));
                let pill_col = if handle_resp.hovered() {
                    pal.accent
                } else {
                    pal.text_muted.linear_multiply(0.55)
                };
                ui.painter().rect_filled(pill, CornerRadius::same(3), pill_col);
                if handle_resp.clicked() {
                    state.mobile_sheet_expanded = !state.mobile_sheet_expanded;
                }

                // Sub-Step Pill Switcher + Expand/Collapse Controls
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    match state.mobile_tab {
                        MobileTab::Model => {
                            for (st, lbl_ko, lbl_en) in [
                                (WizardStep::ModelKreate, "1. 모델·CAD", "1. Model"),
                                (WizardStep::FluidDomain, "2. 유체·격자", "2. Fluid"),
                            ] {
                                let sel = state.step == st;
                                let pill_btn = egui::Button::new(
                                    RichText::new(if ko { lbl_ko } else { lbl_en })
                                        .strong()
                                        .size(12.5)
                                        .color(if sel { Color32::WHITE } else { pal.text }),
                                )
                                .fill(if sel { pal.accent } else { pal.bg_card })
                                .corner_radius(CornerRadius::same(10))
                                .min_size(Vec2::new(88.0, 32.0));
                                if ui.add(pill_btn).clicked() {
                                    state.step = st;
                                }
                            }
                        }
                        MobileTab::Flow => {
                            for (st, lbl_ko, lbl_en) in [
                                (WizardStep::BoundaryFlow, "3. 경계·유동원", "3. Flow BCs"),
                                (WizardStep::PhysicsSolver, "4. 난류·다상", "4. Physics"),
                            ] {
                                let sel = state.step == st;
                                let pill_btn = egui::Button::new(
                                    RichText::new(if ko { lbl_ko } else { lbl_en })
                                        .strong()
                                        .size(12.5)
                                        .color(if sel { Color32::WHITE } else { pal.text }),
                                )
                                .fill(if sel { pal.accent } else { pal.bg_card })
                                .corner_radius(CornerRadius::same(10))
                                .min_size(Vec2::new(88.0, 32.0));
                                if ui.add(pill_btn).clicked() {
                                    state.step = st;
                                }
                            }
                        }
                        MobileTab::Run => {
                            ui.label(
                                RichText::new(if ko {
                                    "▶ 5. 솔버 · 유동 센서"
                                } else {
                                    "▶ 5. Solver & Probes"
                                })
                                .strong()
                                .size(13.5),
                            );
                        }
                        MobileTab::Results => {
                            ui.label(
                                RichText::new(if ko {
                                    "📊 6. 결과 · 프로파일 · 스윕"
                                } else {
                                    "📊 6. Results · Rake · Sweep"
                                })
                                .strong()
                                .size(13.5),
                            );
                        }
                        MobileTab::View => {}
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close_btn = egui::Button::new(RichText::new("✕").size(13.0))
                            .fill(pal.bg_card)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(32.0, 30.0));
                        if ui.add(close_btn).clicked() {
                            state.mobile_tab = MobileTab::View;
                        }
                        let exp_lbl = if state.mobile_sheet_expanded {
                            "⬇"
                        } else {
                            "⬆"
                        };
                        let exp_btn = egui::Button::new(RichText::new(exp_lbl).size(13.0))
                            .fill(pal.bg_card)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(32.0, 30.0));
                        if ui.add(exp_btn).clicked() {
                            state.mobile_sheet_expanded = !state.mobile_sheet_expanded;
                        }
                        if state.mobile_tab == MobileTab::Run {
                            let step_btn = egui::Button::new(
                                RichText::new("+50").monospace().strong().size(11.5),
                            )
                            .fill(pal.bg_card)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(40.0, 30.0));
                            if ui.add(step_btn).clicked() {
                                actions.push(UiAction::StepOnce(50));
                            }
                        }
                    });
                });
                ui.add_space(2.0);
                ui.separator();

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_active_wizard_step(
                            ui,
                            pal,
                            state,
                            project,
                            view,
                            summary,
                            history,
                            probe_history,
                            actions,
                            ko,
                        );
                    });
            });
    }

    // 4. Full-Screen Touch-Native 3D Viewport
    let mut viewport_rect = Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(360.0, 480.0));
    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(ui, |ui| {
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
            viewport_rect = rect;

            // Dismiss open overflow menu cleanly when interacting with the 3D viewport
            if state.mobile_menu_open && (resp.clicked() || resp.drag_started()) {
                state.mobile_menu_open = false;
            }

            ui.painter().image(
                viewport_tex_id,
                rect,
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );

            draw_viewport_3d_labels(ui, pal, rect, state, view, camera, summary);
            handle_viewport_gestures(ui, rect, &resp, state, camera, actions, true);

            // Only overlay viewport controls when enough viewport height is visible
            if rect.height() > 140.0 {
                // Floating Right-Edge Labeled Thumb Action Rail
                draw_mobile_action_rail(ui, pal, rect, state, actions, ko);

                if state.mobile_viz_open {
                    draw_mobile_viz_sheet(ui, pal, rect, state, view, actions, ko);
                } else {
                    draw_mobile_telemetry_pill(ui, pal, rect, state, view, summary, ko);
                }

                // Dismissible Status Toast Banner (only when viewport has room & no probe card overlap)
                if !state.status_banner.is_empty() && rect.height() > 210.0 {
                    draw_mobile_toast(ui, pal, rect, state, view);
                }

                // Bottom-Left Probe Readout Card & Bottom-Right Compact Colorbar
                draw_probe_hud(ui, pal, rect, state, view, actions, ko, true);
                draw_colorbar_hud(
                    ui,
                    pal,
                    rect,
                    view,
                    state.field_min,
                    state.field_max,
                    actions,
                    ko,
                    true,
                );
            }
        });

    // Mobile Quick Overflow Menu (floating top-right below app bar)
    if state.mobile_menu_open {
        draw_mobile_overflow_menu(
            ui.ctx(),
            pal,
            state,
            summary,
            actions,
            ko,
            total_w,
            top_inset as f32,
        );
    }

    viewport_rect
}

#[allow(clippy::too_many_arguments)]
fn draw_active_wizard_step(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    view: &mut ViewportSettings,
    summary: &SimulationSummary,
    history: &[ResidualPoint],
    probe_history: &[ProbeHistoryPoint],
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    match state.step {
        WizardStep::ModelKreate => {
            draw_step_model_kreate(ui, pal, state, project, actions, ko);
        }
        WizardStep::FluidDomain => {
            draw_step_fluid_domain(ui, pal, state, project, actions, ko);
        }
        WizardStep::BoundaryFlow => {
            draw_step_boundary_flow(ui, pal, state, project, view, actions, ko);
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
    }
}

fn draw_update_badge_pill(ui: &mut egui::Ui, pal: Palette, state: &mut UiState, ko: bool) {
    match &state.update_status {
        UpdateUiStatus::Available(rel)
            if state.skipped_update_tag.as_deref() != Some(rel.tag_name.as_str()) =>
        {
            let pill_lbl = if ko {
                format!("⬆ {}", rel.tag_name)
            } else {
                format!("⬆ {}", rel.tag_name)
            };
            let btn = egui::Button::new(
                RichText::new(pill_lbl)
                    .size(11.5)
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(pal.safe)
            .corner_radius(CornerRadius::same(12));
            if ui.add(btn).clicked() {
                state.update_modal_open = true;
            }
        }
        UpdateUiStatus::Downloading {
            downloaded, total, ..
        } => {
            let pct = total
                .filter(|&t| t > 0)
                .map(|t| format!("{}%", (downloaded * 100) / t))
                .unwrap_or_else(|| "…".into());
            let btn = egui::Button::new(
                RichText::new(format!("⬇ {pct}"))
                    .size(11.5)
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(pal.accent)
            .corner_radius(CornerRadius::same(12));
            if ui.add(btn).clicked() {
                state.update_modal_open = true;
            }
        }
        UpdateUiStatus::Installed { .. } => {
            let btn = egui::Button::new(
                RichText::new(if ko { "🔄 재시작" } else { "🔄 Restart" })
                    .size(11.5)
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(pal.safe)
            .corner_radius(CornerRadius::same(12));
            if ui.add(btn).clicked() {
                state.update_modal_open = true;
            }
        }
        _ => {}
    }
}

fn draw_viewport_3d_labels(
    ui: &mut egui::Ui,
    pal: Palette,
    rect: Rect,
    state: &UiState,
    view: &ViewportSettings,
    camera: &OrbitCamera,
    summary: &SimulationSummary,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let painter = ui.painter().with_clip_rect(rect);
    if view.show_probes && !summary.probe_readings.is_empty() {
        for pr in &summary.probe_readings {
            if let Some(uv) = camera.project_to_uv(pr.probe.position, aspect) {
                let px = rect.left() + uv[0] * rect.width();
                let py = rect.top() + uv[1] * rect.height() - 18.0;
                let text = format!(
                    "{}: {:.2} m/s ({:.1} Pa)",
                    pr.name, pr.probe.speed, pr.probe.pressure_pa
                );
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::monospace(11.0),
                    Color32::WHITE,
                );
                let pad = Vec2::new(6.0, 3.0);
                let pill = Rect::from_center_size(egui::pos2(px, py), galley.size() + pad * 2.0);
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
    if view.show_peak {
        if let Some(hp) = state.peak_pos {
            if let Some(uv) = camera.project_to_uv(hp, aspect) {
                let px = rect.left() + uv[0] * rect.width();
                let py = rect.top() + uv[1] * rect.height() - 20.0;
                let text = format!("Peak {:.2} {}", state.peak_value, view.field.unit());
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::monospace(11.0),
                    Color32::WHITE,
                );
                let pad = Vec2::new(6.0, 3.0);
                let pill = Rect::from_center_size(egui::pos2(px, py), galley.size() + pad * 2.0);
                painter.rect_filled(
                    pill,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(16, 82, 130, 225),
                );
                painter.rect_stroke(
                    pill,
                    CornerRadius::same(4),
                    Stroke::new(1.1, Color32::from_rgb(96, 214, 255)),
                    egui::StrokeKind::Outside,
                );
                painter.galley(pill.min + pad, galley, Color32::WHITE);
            }
        }
    }
}

/// Unified Desktop Mouse + Mobile Multi-Touch camera & picking gestures.
fn handle_viewport_gestures(
    ui: &egui::Ui,
    rect: Rect,
    resp: &egui::Response,
    state: &UiState,
    camera: &mut OrbitCamera,
    actions: &mut Vec<UiAction>,
    is_mobile: bool,
) {
    // 1. Multi-touch 2-finger pinch zoom + 2-finger pan (takes priority over 1-finger orbit!)
    let mut handled_multitouch = false;
    if let Some(mt) = ui.input(|i| i.multi_touch()) {
        if rect.contains(mt.center_pos) {
            handled_multitouch = true;
            if (mt.zoom_delta - 1.0).abs() > 0.001 {
                camera.zoom(1.0 / mt.zoom_delta);
            }
            if mt.translation_delta.length_sq() > 0.01 {
                camera.pan(mt.translation_delta.x, mt.translation_delta.y);
            }
        }
    }

    // 2. Single-finger / mouse drag -> Orbit or Pan
    if !handled_multitouch && resp.dragged() {
        let d = resp.drag_delta();
        let pan_mode = (is_mobile && state.mobile_pan_mode)
            || resp.dragged_by(egui::PointerButton::Middle)
            || resp.dragged_by(egui::PointerButton::Secondary)
            || ui.input(|i| i.modifiers.shift);
        if pan_mode {
            camera.pan(d.x, d.y);
        } else {
            camera.orbit(d.x, d.y);
        }
    }

    // 3. Mouse wheel & trackpad zoom
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            camera.zoom(1.0 - (scroll * 0.002).clamp(-0.25, 0.25));
        }
        if !handled_multitouch {
            let zoom_pinch = ui.input(|i| i.zoom_delta());
            if (zoom_pinch - 1.0).abs() > 0.001 {
                camera.zoom(1.0 / zoom_pinch);
            }
        }
    }

    // 4. Double-tap / double-click -> Fit Camera cleanly
    if resp.double_clicked() {
        actions.push(UiAction::FitCamera);
    } else if resp.clicked() {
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
}

/// Interactive floating top-left telemetry chip for mobile 3D viewport (tap to open Viz drawer).
fn draw_mobile_telemetry_pill(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &ViewportSettings,
    summary: &SimulationSummary,
    ko: bool,
) {
    let pos = vp_rect.left_top() + Vec2::new(10.0, 10.0);
    let v_col = verdict_color(summary.overall_verdict, pal);
    egui::Area::new(egui::Id::new("kflow_mobile_telemetry"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            let resp = Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.88))
                .stroke(Stroke::new(1.0, v_col.linear_multiply(0.75)))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("●").color(v_col).size(11.0));
                        ui.label(
                            RichText::new(format!(
                                "{:.1} m/s · ΔP {:.1} Pa",
                                summary.max_velocity_m_s, summary.pressure_drop_pa
                            ))
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(pal.text),
                        );
                    });
                    let mode_hint = if state.probe_mode {
                        if ko { "📍 프로브 탭" } else { "📍 Tap-Probe" }
                    } else if state.mobile_pan_mode {
                        if ko { "✋ 이동 모드" } else { "✋ Pan Mode" }
                    } else if summary.converged {
                        if ko { "✅ 수렴 완료" } else { "✅ Converged" }
                    } else {
                        view.field.label(ko)
                    };
                    let sub = format!("Step {} · {mode_hint}", summary.steps);
                    ui.label(
                        RichText::new(sub)
                            .monospace()
                            .size(10.5)
                            .color(pal.text_muted),
                    );
                })
                .response
                .interact(Sense::click());
            if resp.clicked() {
                state.mobile_viz_open = true;
                state.mobile_menu_open = false;
            }
        });
}

/// Dismissible floating status toast for mobile 3D viewport (shows convergence, probe, save & update feedback).
fn draw_mobile_toast(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &ViewportSettings,
) {
    let max_w = (vp_rect.width() - 80.0).clamp(180.0, 340.0);
    let bottom_clear = if view.scale_lock {
        98.0
    } else if state.last_click_probe.is_some() {
        92.0
    } else {
        70.0
    };
    let pos = egui::pos2(vp_rect.left() + 10.0, vp_rect.bottom() - bottom_clear - 32.0);
    if pos.y < vp_rect.top() + 72.0 {
        return;
    }
    egui::Area::new(egui::Id::new("kflow_mobile_toast"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.92))
                .stroke(Stroke::new(1.0, pal.accent.linear_multiply(0.65)))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(9, 5))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&state.status_banner)
                                .size(11.0)
                                .color(pal.text),
                        );
                        if ui.small_button("✕").clicked() {
                            state.status_banner.clear();
                        }
                    });
                });
        });
}

/// Floating right-edge thumb action rail on mobile with crisp micro-labels (no hover tooltips needed!).
fn draw_mobile_action_rail(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let rail_w = 56.0f32;
    let pos = egui::pos2(vp_rect.right() - rail_w - 8.0, vp_rect.top() + 10.0);
    egui::Area::new(egui::Id::new("kflow_mobile_rail"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.88))
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;

                        let rail_btn = |ui: &mut egui::Ui, icon: &str, label: &str, active: bool| {
                            let mut job = egui::text::LayoutJob::default();
                            job.halign = Align::Center;
                            job.append(
                                icon,
                                0.0,
                                egui::TextFormat {
                                    font_id: egui::FontId::proportional(14.5),
                                    color: if active { Color32::WHITE } else { pal.text },
                                    ..Default::default()
                                },
                            );
                            job.append(
                                &format!("\n{label}"),
                                0.0,
                                egui::TextFormat {
                                    font_id: egui::FontId::proportional(9.5),
                                    color: if active { Color32::WHITE } else { pal.text_muted },
                                    ..Default::default()
                                },
                            );
                            ui.add(
                                egui::Button::new(job)
                                    .fill(if active { pal.accent } else { pal.bg_panel })
                                    .corner_radius(CornerRadius::same(10))
                                    .min_size(Vec2::new(46.0, 40.0)),
                            )
                            .clicked()
                        };

                        if rail_btn(
                            ui,
                            "👁",
                            if ko { "시각" } else { "Viz" },
                            state.mobile_viz_open,
                        ) {
                            state.mobile_viz_open = !state.mobile_viz_open;
                            state.mobile_menu_open = false;
                        }
                        if rail_btn(
                            ui,
                            if state.mobile_pan_mode { "✋" } else { "🔄" },
                            if state.mobile_pan_mode {
                                if ko { "이동" } else { "Pan" }
                            } else if ko {
                                "회전"
                            } else {
                                "Orbit"
                            },
                            state.mobile_pan_mode,
                        ) {
                            state.mobile_pan_mode = !state.mobile_pan_mode;
                        }
                        if rail_btn(
                            ui,
                            "📍",
                            if ko { "프로브" } else { "Probe" },
                            state.probe_mode,
                        ) {
                            state.probe_mode = !state.probe_mode;
                        }
                        if rail_btn(ui, "🎯", if ko { "맞춤" } else { "Fit" }, false) {
                            actions.push(UiAction::FitCamera);
                        }
                        if rail_btn(ui, "🧭", if ko { "시점" } else { "View" }, false) {
                            let views = ["iso", "front", "top", "right"];
                            state.mobile_view_cycle = (state.mobile_view_cycle + 1) % views.len();
                            actions.push(UiAction::StandardView(views[state.mobile_view_cycle]));
                        }
                    });
                });
        });
}

/// Collapsible, scrollable touch-friendly visualization control card on mobile.
#[allow(clippy::too_many_arguments)]
fn draw_mobile_viz_sheet(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let max_w = (vp_rect.width() - 84.0).clamp(210.0, 320.0);
    let max_h = (vp_rect.height() - 28.0).clamp(140.0, 440.0);
    let pos = vp_rect.left_top() + Vec2::new(10.0, 10.0);
    egui::Area::new(egui::Id::new("kflow_mobile_viz_sheet"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.95))
                .stroke(Stroke::new(1.2, pal.accent))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    let mut viz_dirty = false;

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(if ko { "👁 3D 시각화 설정" } else { "👁 3D Visualization" })
                                .strong()
                                .size(13.0)
                                .color(pal.accent),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let close_btn = egui::Button::new(RichText::new("✕").size(12.0))
                                .fill(pal.bg_panel)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(28.0, 26.0));
                            if ui.add(close_btn).clicked() {
                                state.mobile_viz_open = false;
                            }
                        });
                    });
                    ui.add_space(4.0);

                    egui::ScrollArea::vertical()
                        .max_height((max_h - 46.0).max(100.0))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            let prev_field = view.field;
                            egui::ComboBox::from_id_salt("mob_field")
                                .selected_text(view.field.label(ko))
                                .width(max_w - 20.0)
                                .show_ui(ui, |ui| {
                                    for f in FieldKind::ALL {
                                        ui.selectable_value(&mut view.field, f, f.label(ko));
                                    }
                                });
                            if view.field != prev_field {
                                viz_dirty = true;
                            }

                            let prev_cmap = view.colormap;
                            egui::ComboBox::from_id_salt("mob_cmap")
                                .selected_text(view.colormap.label(ko))
                                .width(max_w - 20.0)
                                .show_ui(ui, |ui| {
                                    for cm in ColormapKind::ALL {
                                        ui.selectable_value(&mut view.colormap, cm, cm.label(ko));
                                    }
                                });
                            if view.colormap != prev_cmap {
                                viz_dirty = true;
                            }

                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_slice, if ko { "단면" } else { "Slice" })
                                    .changed();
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
                                }
                            });
                            if view.show_slice {
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.slice_pos, 0.05..=0.95)
                                            .text(if ko { "위치" } else { "Pos" }),
                                    )
                                    .changed();
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.slice_opacity, 0.20..=0.98)
                                            .text(if ko { "불투명도" } else { "Opacity" }),
                                    )
                                    .changed();
                            }

                            ui.add_space(2.0);
                            ui.horizontal_wrapped(|ui| {
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_contours, if ko { "등고선" } else { "Contours" })
                                    .changed();
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_streamlines, if ko { "유선" } else { "Lines" })
                                    .changed();
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_vectors, if ko { "벡터(→)" } else { "Vec" })
                                    .changed();
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_particles, if ko { "입자" } else { "Flow" })
                                    .changed();
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_isosurface, if ko { "등치면" } else { "Iso" })
                                    .changed();
                                viz_dirty |= ui
                                    .checkbox(&mut view.show_peak, if ko { "최댓값" } else { "Peak" })
                                    .changed();
                            });

                            if view.show_streamlines || view.show_particles {
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.streamline_count, 16..=96)
                                            .text(if ko { "유선 밀도" } else { "Flow Density" }),
                                    )
                                    .changed();
                            }

                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                for (mode, lko, len) in [
                                    (PartShadeMode::SolidCad, "솔리드", "Solid"),
                                    (PartShadeMode::PressureSurface, "표면 압력", "Surface Δp"),
                                    (PartShadeMode::TranslucentXray, "X-Ray", "X-Ray"),
                                ] {
                                    if ui
                                        .selectable_label(view.part_mode == mode, if ko { lko } else { len })
                                        .clicked()
                                        && view.part_mode != mode
                                    {
                                        view.part_mode = mode;
                                        viz_dirty = true;
                                    }
                                }
                            });
                        });

                    if viz_dirty {
                        actions.push(UiAction::MarkGeomDirty);
                    }
                });
        });
}

/// Mobile top-right overflow menu with Version & Engine Info Card, Solver Controls, Files, Theme, Language & Updates.
#[allow(clippy::too_many_arguments)]
fn draw_mobile_overflow_menu(
    ctx: &egui::Context,
    pal: Palette,
    state: &mut UiState,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
    total_w: f32,
    top_inset: f32,
) {
    let menu_w = 240.0f32;
    let pos = egui::pos2((total_w - menu_w - 10.0).max(8.0), top_inset + 52.0);
    egui::Area::new(egui::Id::new("kflow_mobile_overflow_menu"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.bg_card)
                .stroke(Stroke::new(1.2, pal.border))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(menu_w - 20.0);

                    // Version & Engine Header Card
                    Frame::NONE
                        .fill(pal.bg_panel)
                        .stroke(Stroke::new(1.0, pal.border))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_width(menu_w - 40.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("KFlow v{CURRENT_VERSION}"))
                                        .strong()
                                        .size(13.0)
                                        .color(pal.accent),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let plat = if cfg!(target_os = "android") {
                                        "Android"
                                    } else {
                                        "Touch UI"
                                    };
                                    ui.label(
                                        RichText::new(plat)
                                            .monospace()
                                            .size(10.0)
                                            .color(pal.text_muted),
                                    );
                                });
                            });
                            let upd_note = match &state.update_status {
                                UpdateUiStatus::Available(rel) => (
                                    if ko {
                                        format!("✨ 새 버전 {} 업데이트 가능", rel.tag_name)
                                    } else {
                                        format!("✨ Update {} available", rel.tag_name)
                                    },
                                    pal.safe,
                                ),
                                UpdateUiStatus::UpToDate { .. } => (
                                    if ko {
                                        "✓ 최신 버전입니다".to_string()
                                    } else {
                                        "✓ Up to date".to_string()
                                    },
                                    pal.text_muted,
                                ),
                                _ => (summary.backend_name.clone(), pal.text_muted),
                            };
                            ui.label(
                                RichText::new(upd_note.0)
                                    .size(10.5)
                                    .color(upd_note.1),
                            );
                        });

                    ui.add_space(6.0);
                    let item = |ui: &mut egui::Ui, label: &str| {
                        ui.add_sized(
                            [menu_w - 22.0, 36.0],
                            egui::Button::new(label).corner_radius(CornerRadius::same(9)),
                        )
                        .clicked()
                    };

                    if item(
                        ui,
                        if ko {
                            "🪄 목적별 자동 설정 마법사"
                        } else {
                            "🪄 Goal Auto-Setup Wizard"
                        },
                    ) {
                        state.goal_wizard_open = true;
                        state.mobile_menu_open = false;
                    }
                    if item(
                        ui,
                        if state.easy_mode {
                            if ko {
                                "⚙ 전문가 모드 (6단계)로 전환"
                            } else {
                                "⚙ Switch to Pro Mode"
                            }
                        } else if ko {
                            "✨ 간편 모드 (3단계)로 전환"
                        } else {
                            "✨ Switch to Easy Mode"
                        },
                    ) {
                        state.easy_mode = !state.easy_mode;
                        state.mobile_menu_open = false;
                    }
                    ui.add_space(2.0);

                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                state.can_undo,
                                egui::Button::new(if ko { "↩ 취소" } else { "↩ Undo" })
                                    .corner_radius(CornerRadius::same(9))
                                    .min_size(Vec2::new(102.0, 34.0)),
                            )
                            .clicked()
                        {
                            actions.push(UiAction::Undo);
                            state.mobile_menu_open = false;
                        }
                        if ui
                            .add_enabled(
                                state.can_redo,
                                egui::Button::new(if ko { "↪ 다시" } else { "↪ Redo" })
                                    .corner_radius(CornerRadius::same(9))
                                    .min_size(Vec2::new(102.0, 34.0)),
                            )
                            .clicked()
                        {
                            actions.push(UiAction::Redo);
                            state.mobile_menu_open = false;
                        }
                    });
                    ui.add_space(2.0);
                    if item(ui, if ko { "+50 스텝 실행" } else { "+50 Steps" }) {
                        actions.push(UiAction::StepOnce(50));
                        state.mobile_menu_open = false;
                    }
                    if item(ui, if ko { "↺ 솔버 초기화" } else { "↺ Reset Solver" }) {
                        actions.push(UiAction::ResetSolver);
                        state.mobile_menu_open = false;
                    }
                    ui.separator();
                    if item(ui, if ko { "📂 파일 열기 (.kflow / CAD)" } else { "📂 Open File" }) {
                        actions.push(UiAction::OpenFileDialog);
                        state.mobile_menu_open = false;
                    }
                    if item(ui, if ko { "💾 체크포인트 저장" } else { "💾 Save Checkpoint" }) {
                        actions.push(UiAction::SaveProjectDialog);
                        state.mobile_menu_open = false;
                    }
                    ui.separator();
                    if item(
                        ui,
                        if ko {
                            if state.dark { "☀ 라이트 테마" } else { "🌙 다크 테마" }
                        } else if state.dark {
                            "☀ Light Theme"
                        } else {
                            "🌙 Dark Theme"
                        },
                    ) {
                        actions.push(UiAction::ToggleTheme);
                        state.mobile_menu_open = false;
                    }
                    if item(
                        ui,
                        if ko { "🌐 English로 전환" } else { "🌐 한국어로 전환" },
                    ) {
                        state.lang = if ko { Language::En } else { Language::Ko };
                        state.mobile_menu_open = false;
                    }
                    if item(
                        ui,
                        if ko {
                            "🔄 업데이트 확인"
                        } else {
                            "🔄 Check for Updates"
                        },
                    ) {
                        state.mobile_menu_open = false;
                        state.update_modal_open = true;
                        actions.push(UiAction::CheckForUpdates { silent: false });
                    }
                    if !cfg!(target_os = "android")
                        && total_w >= 820.0
                        && item(
                            ui,
                            if ko {
                                "🖥 데스크톱 UI로 복귀"
                            } else {
                                "🖥 Switch to Desktop UI"
                            },
                        )
                    {
                        state.mobile_menu_open = false;
                        actions.push(UiAction::ToggleMobileLayout);
                    }
                });
        });
}

fn draw_update_modal(
    ctx: &egui::Context,
    pal: Palette,
    state: &mut UiState,
    actions: &mut Vec<UiAction>,
    ko: bool,
    total_w: f32,
) {
    let mut open = state.update_modal_open;
    let mut close_clicked = false;
    let title = if ko {
        "🔄 KFlow 소프트웨어 자동 업데이트"
    } else {
        "🔄 KFlow Auto-Update"
    };
    let modal_max_w = (total_w - 28.0).clamp(270.0, 460.0);
    let modal_min_w = modal_max_w.min(380.0);
    egui::Window::new(title)
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            ui.set_min_width(modal_min_w);
            ui.set_max_width(modal_max_w);

            let plat_lbl = TargetPlatform::current()
                .map(TargetPlatform::label)
                .unwrap_or("Unknown");
            ui.label(
                RichText::new(format!(
                    "{}: v{CURRENT_VERSION}  |  {plat_lbl}",
                    if ko { "현재 버전" } else { "Current" }
                ))
                .monospace()
                .size(11.5)
                .color(pal.text_muted),
            );
            ui.add_space(6.0);

            let status = state.update_status.clone();
            match status {
                UpdateUiStatus::Idle => {
                    ui.label(if ko {
                        "GitHub 릴리즈에서 최신 버전을 확인할 수 있습니다."
                    } else {
                        "Check GitHub Releases for the latest KFlow version."
                    });
                    ui.add_space(6.0);
                    if ui
                        .button(if ko { "🔍 지금 업데이트 확인" } else { "🔍 Check Now" })
                        .clicked()
                    {
                        actions.push(UiAction::CheckForUpdates { silent: false });
                    }
                }
                UpdateUiStatus::Checking => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(if ko {
                            "GitHub 릴리즈에서 최신 버전을 확인하는 중…"
                        } else {
                            "Checking GitHub Releases…"
                        });
                    });
                }
                UpdateUiStatus::UpToDate { latest, html_url } => {
                    Frame::NONE
                        .fill(pal.safe.linear_multiply(0.14))
                        .stroke(Stroke::new(1.0, pal.safe))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(if ko {
                                    format!("✅ 최신 버전입니다! (v{latest})")
                                } else {
                                    format!("✅ You are up to date (v{latest})")
                                })
                                .strong()
                                .color(pal.safe),
                            );
                        });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(if ko { "🔄 다시 확인" } else { "🔄 Re-check" })
                            .clicked()
                        {
                            actions.push(UiAction::CheckForUpdates { silent: false });
                        }
                        if ui
                            .button(if ko { "🌐 릴리즈 페이지" } else { "🌐 Release Page" })
                            .clicked()
                        {
                            actions.push(UiAction::OpenUpdateReleasePage(Some(html_url)));
                        }
                    });
                }
                UpdateUiStatus::Available(rel) => {
                    Frame::NONE
                        .fill(pal.accent.linear_multiply(0.14))
                        .stroke(Stroke::new(1.2, pal.accent))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(if ko {
                                    format!("🎉 새 버전 출시: {}", rel.tag_name)
                                } else {
                                    format!("🎉 New Version Available: {}", rel.tag_name)
                                })
                                .strong()
                                .size(14.0)
                                .color(pal.accent),
                            );
                            if let Some(asset) = &rel.asset {
                                ui.label(
                                    RichText::new(format!(
                                        "{} ({:.1} MB · SHA-256 검증 지원)",
                                        asset.name,
                                        asset.size_bytes as f64 / (1024.0 * 1024.0)
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(pal.text_muted),
                                );
                            }
                        });

                    if !rel.notes.trim().is_empty() {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(if ko { "변경 사항" } else { "Release Notes" })
                                .strong()
                                .size(12.0),
                        );
                        Frame::NONE
                            .fill(pal.bg_panel)
                            .stroke(Stroke::new(1.0, pal.border))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(8))
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical()
                                    .max_height(160.0)
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(
                                            RichText::new(&rel.notes)
                                                .size(11.5)
                                                .color(pal.text),
                                        );
                                    });
                            });
                    }

                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        let has_asset = rel.asset.is_some();
                        let install_btn = egui::Button::new(
                            RichText::new(if ko {
                                "⬇ 자동 업데이트 설치"
                            } else {
                                "⬇ Download & Install"
                            })
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(pal.accent);
                        if ui.add_enabled(has_asset, install_btn).clicked() {
                            actions.push(UiAction::StartUpdateInstall);
                        }
                        if ui
                            .button(if ko { "🌐 릴리즈 페이지" } else { "🌐 Release Page" })
                            .clicked()
                        {
                            actions.push(UiAction::OpenUpdateReleasePage(Some(
                                rel.html_url.clone(),
                            )));
                        }
                        if ui
                            .button(if ko { "이 버전 건너뛰기" } else { "Skip Version" })
                            .clicked()
                        {
                            actions.push(UiAction::SkipUpdateVersion(rel.tag_name.clone()));
                        }
                    });
                }
                UpdateUiStatus::Downloading {
                    release,
                    downloaded,
                    total,
                } => {
                    ui.label(
                        RichText::new(if ko {
                            format!("⬇ {} 다운로드 및 SHA-256 무결성 검증 중…", release.tag_name)
                        } else {
                            format!("⬇ Downloading & verifying {}…", release.tag_name)
                        })
                        .strong(),
                    );
                    ui.add_space(4.0);
                    let (frac, text) = match total.filter(|&t| t > 0) {
                        Some(tot) => (
                            (downloaded as f32 / tot as f32).clamp(0.0, 1.0),
                            format!(
                                "{:.1} / {:.1} MB ({:.0}%)",
                                downloaded as f64 / (1024.0 * 1024.0),
                                tot as f64 / (1024.0 * 1024.0),
                                (downloaded as f64 / tot as f64) * 100.0
                            ),
                        ),
                        None => (
                            0.5,
                            format!("{:.1} MB", downloaded as f64 / (1024.0 * 1024.0)),
                        ),
                    };
                    ui.add(egui::ProgressBar::new(frac).text(text).animate(true));
                    ui.add_space(6.0);
                    if ui
                        .button(
                            RichText::new(if ko { "⏹ 다운로드 취소" } else { "⏹ Cancel" })
                                .color(pal.critical),
                        )
                        .clicked()
                    {
                        actions.push(UiAction::CancelUpdate);
                    }
                }
                UpdateUiStatus::Installed { release, outcome } => match outcome {
                    InstallOutcome::RestartReady {
                        launch_exe,
                        updated_files,
                        sha256,
                    } => {
                        Frame::NONE
                            .fill(pal.safe.linear_multiply(0.14))
                            .stroke(Stroke::new(1.2, pal.safe))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    RichText::new(if ko {
                                        format!(
                                            "✅ {} 업데이트 설치 완료! (SHA-256 검증 통과)",
                                            release.tag_name
                                        )
                                    } else {
                                        format!(
                                            "✅ {} installed & SHA-256 verified!",
                                            release.tag_name
                                        )
                                    })
                                    .strong()
                                    .color(pal.safe),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{}: {}",
                                        if ko { "교체된 바이너리" } else { "Updated" },
                                        updated_files.join(", ")
                                    ))
                                    .size(11.5),
                                );
                                ui.label(
                                    RichText::new(format!("SHA-256: {}…", &sha256[..16.min(sha256.len())]))
                                        .monospace()
                                        .size(10.5)
                                        .color(pal.text_muted),
                                );
                            });
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            let restart_btn = egui::Button::new(
                                RichText::new(if ko {
                                    "🔄 지금 재시작하여 적용"
                                } else {
                                    "🔄 Restart Now"
                                })
                                .strong()
                                .color(Color32::WHITE),
                            )
                            .fill(pal.safe);
                            if ui.add(restart_btn).clicked() {
                                actions.push(UiAction::RelaunchUpdatedApp(launch_exe));
                            }
                            if ui
                                .button(if ko { "나중에 재시작" } else { "Later" })
                                .clicked()
                            {
                                close_clicked = true;
                            }
                        });
                    }
                    InstallOutcome::ApkDownloaded { apk_path, sha256 } => {
                        ui.label(
                            RichText::new(if ko {
                                format!("✅ {} APK 다운로드 및 SHA-256 검증 완료!", release.tag_name)
                            } else {
                                format!("✅ {} APK downloaded & verified!", release.tag_name)
                            })
                            .strong()
                            .color(pal.safe),
                        );
                        ui.label(
                            RichText::new(format!("{}", apk_path.display()))
                                .monospace()
                                .size(11.0),
                        );
                        ui.label(
                            RichText::new(format!("SHA-256: {}…", &sha256[..16.min(sha256.len())]))
                                .monospace()
                                .size(10.5)
                                .color(pal.text_muted),
                        );
                        ui.label(if ko {
                            "시스템 설치 창이 자동으로 열립니다. 창이 보이지 않으면 아래 버튼을 눌러 기존 앱 위로 바로 업데이트하세요."
                        } else {
                            "Android's package installer opens automatically. Tap below to re-launch the in-place update anytime."
                        });
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let install_btn = egui::Button::new(
                                RichText::new(if ko {
                                    "📲 지금 업데이트 설치"
                                } else {
                                    "📲 Install Update Now"
                                })
                                .strong()
                                .color(Color32::WHITE),
                            )
                            .fill(pal.safe);
                            if ui.add(install_btn).clicked() {
                                actions.push(UiAction::InstallAndroidApk(apk_path));
                            }
                        });
                    }
                    InstallOutcome::ManualInstallNeeded {
                        archive_path,
                        reason,
                        sha256,
                    } => {
                        ui.label(
                            RichText::new(reason).color(pal.caution).size(12.0),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{}: {}",
                                if ko { "검증된 패키지 경로" } else { "Verified archive" },
                                archive_path.display()
                            ))
                            .monospace()
                            .size(11.0),
                        );
                        ui.label(
                            RichText::new(format!("SHA-256: {}…", &sha256[..16.min(sha256.len())]))
                                .monospace()
                                .size(10.5)
                                .color(pal.text_muted),
                        );
                        ui.add_space(4.0);
                        if ui
                            .button(if ko { "🌐 릴리즈 페이지 열기" } else { "🌐 Open Release Page" })
                            .clicked()
                        {
                            actions.push(UiAction::OpenUpdateReleasePage(Some(
                                release.html_url,
                            )));
                        }
                    }
                },
                UpdateUiStatus::Error(err) => {
                    Frame::NONE
                        .fill(pal.critical.linear_multiply(0.14))
                        .stroke(Stroke::new(1.0, pal.critical))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(if ko {
                                    "⚠ 업데이트 확인/설치 중 오류 발생"
                                } else {
                                    "⚠ Update Error"
                                })
                                .strong()
                                .color(pal.critical),
                            );
                            ui.label(RichText::new(err).size(11.5));
                        });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(if ko { "🔄 다시 시도" } else { "🔄 Retry" })
                            .clicked()
                        {
                            actions.push(UiAction::CheckForUpdates { silent: false });
                        }
                        if ui
                            .button(if ko { "🌐 릴리즈 페이지" } else { "🌐 Release Page" })
                            .clicked()
                        {
                            actions.push(UiAction::OpenUpdateReleasePage(None));
                        }
                    });
                }
            }

            ui.add_space(8.0);
            ui.separator();
            ui.horizontal(|ui| {
                let mut auto = state.auto_update_check;
                if ui
                    .checkbox(
                        &mut auto,
                        if ko {
                            "앱 시작 시 자동으로 업데이트 확인"
                        } else {
                            "Automatically check for updates on startup"
                        },
                    )
                    .changed()
                {
                    state.auto_update_check = auto;
                    actions.push(UiAction::ToggleAutoUpdateCheck(auto));
                }
            });
        });
    state.update_modal_open = open && !close_clicked;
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
                    if w.suggest_expand_domain
                        && ui
                            .small_button(if ko {
                                "📐 원클릭 풍동 영역 자동 확장"
                            } else {
                                "📐 1-Click Expand Wind-Tunnel Domain"
                            })
                            .clicked()
                    {
                        actions.push(UiAction::FixExpandDomain);
                    }
                }
            });
        ui.add_space(6.0);
    }

    if ui
        .add_sized(
            [ui.available_width(), 30.0],
            egui::Button::new(
                RichText::new(if ko {
                    "🪄 목적별 CAD 자동 설정 마법사 (3질문)"
                } else {
                    "🪄 Goal-Based CAD Auto-Setup Wizard"
                })
                .strong()
                .color(Color32::WHITE),
            )
            .fill(pal.accent),
        )
        .clicked()
    {
        state.goal_wizard_open = true;
    }
    ui.add_space(6.0);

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
            if ui.button(if ko { "+ 장애물 블록" } else { "+ Obstacle Box" }).clicked() {
                let c = project.domain.center();
                let r = (project.domain.size()[0] * 0.08).max(0.012);
                project.add_part(
                    if ko { "유동 장애물 블록" } else { "Flow Obstacle Block" },
                    PartShape::Box {
                        min: [c[0] - r, c[1] - r, c[2] - r],
                        max: [c[0] + r, c[1] + r, c[2] + r],
                    },
                    PartRole::SolidObstacle {
                        color_rgb: [0.56, 0.62, 0.70],
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
            if ui.button(if ko { "+ 가이드 배플" } else { "+ Guide Baffle" }).clicked() {
                let c = project.domain.center();
                let s = (project.domain.size()[0] * 0.12).max(0.01);
                project.add_part(
                    if ko { "유동 가이드 배플" } else { "Flow Guide Baffle" },
                    PartShape::Box {
                        min: [c[0] - s * 0.15, c[1] - s, c[2] - s * 0.5],
                        max: [c[0] + s * 0.15, c[1] + s, c[2] + s * 0.5],
                    },
                    PartRole::SolidObstacle {
                        color_rgb: [0.45, 0.54, 0.66],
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
                    },
                );
                actions.push(UiAction::RebuildSolver);
            }
            if ui.button(if ko { "+ 다공성 필터" } else { "+ Porous Filter" }).clicked() {
                let sz = project.domain.size();
                let c = project.domain.center();
                let thick = (sz[0] * 0.07).max(0.008);
                project.add_part(
                    if ko { "다공성 필터 (K=20/m)" } else { "Porous Filter (K=20/m)" },
                    PartShape::Box {
                        min: [c[0] - thick * 0.5, project.domain.min[1] + sz[1] * 0.1, project.domain.min[2] + sz[2] * 0.1],
                        max: [c[0] + thick * 0.5, project.domain.max[1] - sz[1] * 0.1, project.domain.max[2] - sz[2] * 0.1],
                    },
                    PartRole::PorousFilter { loss_coeff: 20.0 },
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
        let rho_factor = if cur.density < 50.0 {
            altitude_density_factor(project.domain.altitude_m)
        } else {
            1.0
        };
        ui.label(
            RichText::new(format!(
                "ρ = {:.3} kg/m³  |  ν = {:.2e} m²/s\nμ = {:.2e} Pa·s  |  고도 보정 ×{:.2}",
                cur.density * rho_factor,
                cur.kinematic_viscosity,
                cur.dynamic_viscosity() * rho_factor,
                rho_factor
            ))
            .monospace()
            .size(11.5)
            .color(pal.text_muted),
        );

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "설치 고도 (ICAO 기체 밀도)" } else { "Altitude (ICAO Density)" });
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

fn draw_step_boundary_flow(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let mut dirty = false;
    card(ui, pal, if ko { "🌬 외곽 6면 유동 경계조건" } else { "🌬 Outer Domain Flow BCs" }, Some("pressure_drop"), state, |ui, _| {
        for face in FaceId::ALL {
            let bc = project.domain.boundaries.get_mut(face);
            ui.horizontal(|ui| {
                ui.label(RichText::new(face.label(ko)).size(12.0));
                egui::ComboBox::from_id_salt(("face_bc", face))
                    .selected_text(bc.kind_label(ko))
                    .width(165.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::VelocityInlet { .. }),
                                if ko { "유속 입구 (급기)" } else { "Velocity Inlet" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::VelocityInlet {
                                velocity: [5.0, 0.0, 0.0],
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
                            *bc = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::NoSlipWall),
                                if ko { "점착 벽면 (No-Slip)" } else { "No-Slip Wall" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::NoSlipWall;
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::FreeSlipSymmetry),
                                if ko { "대칭/슬립 벽면" } else { "Symmetry / Slip" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::FreeSlipSymmetry;
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::OpenVent),
                                if ko { "개방 통풍구" } else { "Open Vent" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::OpenVent;
                            dirty = true;
                        }
                    });
            });

            match bc {
                FaceBoundary::VelocityInlet { velocity } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("Vx:");
                        dirty |= ui
                            .add(egui::DragValue::new(&mut velocity[0]).speed(0.1).suffix(" m/s"))
                            .changed();
                        ui.label("Vy:");
                        dirty |= ui
                            .add(egui::DragValue::new(&mut velocity[1]).speed(0.1))
                            .changed();
                        ui.label("Vz:");
                        dirty |= ui
                            .add(egui::DragValue::new(&mut velocity[2]).speed(0.1))
                            .changed();
                    });
                }
                FaceBoundary::PressureOutlet { gauge_pa } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label("Δp:");
                        dirty |= ui
                            .add(egui::DragValue::new(gauge_pa).speed(1.0).suffix(" Pa"))
                            .changed();
                    });
                }
                _ => {}
            }
        }
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "🌀 부품별 유동 역할 · 팬 · 필터" } else { "🌀 Parts · Fans · Filters" }, Some("axial_fan"), state, |ui, state| {
        ui.label(
            RichText::new(if ko {
                "3D 뷰에서 부품을 클릭하거나 아래 목록에서 선택하세요."
            } else {
                "Click a part in the 3D viewport or pick from the list below."
            })
            .size(11.5)
            .color(pal.text_muted),
        );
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
                            let cur_is_solid = matches!(part.role, PartRole::SolidObstacle { .. });
                            let cur_is_fan = matches!(part.role, PartRole::SupplyFan { .. });
                            let cur_is_axial = matches!(part.role, PartRole::AxialFan { .. });
                            let cur_is_exhaust = matches!(part.role, PartRole::ExhaustVent { .. });
                            let cur_is_porous = matches!(part.role, PartRole::PorousFilter { .. });
                            let cur_is_liquid = matches!(part.role, PartRole::LiquidRegion);
                            let cur_is_species = matches!(part.role, PartRole::SpeciesSource { .. });

                            if ui
                                .selectable_label(cur_is_solid, if ko { "고체 장애물" } else { "Solid" })
                                .clicked()
                            {
                                part.role = PartRole::SolidObstacle {
                                    color_rgb: [0.56, 0.62, 0.70],
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_fan, if ko { "급기구" } else { "Supply" })
                                .clicked()
                            {
                                part.role = PartRole::SupplyFan {
                                    velocity: [2.5, 0.0, 0.0],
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
                                };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_exhaust, if ko { "배기구" } else { "Exhaust" })
                                .clicked()
                            {
                                part.role = PartRole::ExhaustVent { gauge_pa: 0.0 };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_porous, if ko { "필터" } else { "Porous" })
                                .clicked()
                            {
                                part.role = PartRole::PorousFilter { loss_coeff: 20.0 };
                                dirty = true;
                            }
                            if ui
                                .selectable_label(cur_is_liquid, if ko { "액체(VOF)" } else { "Liquid" })
                                .clicked()
                            {
                                project.domain.multiphase_vof = true;
                                part.role = PartRole::LiquidRegion;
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
                            PartRole::SolidObstacle { color_rgb } => {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(if ko { "표시 색상" } else { "Color" });
                                    for (lbl_ko, lbl_en, rgb) in [
                                        ("스틸", "Steel", [0.56f32, 0.62, 0.70]),
                                        ("티타늄", "Titanium", [0.42, 0.48, 0.56]),
                                        ("카본", "Carbon", [0.22, 0.25, 0.30]),
                                        ("아크릴", "Slate", [0.34, 0.52, 0.68]),
                                        ("오렌지", "Orange", [0.85, 0.45, 0.22]),
                                    ] {
                                        if ui
                                            .small_button(if ko { lbl_ko } else { lbl_en })
                                            .clicked()
                                        {
                                            *color_rgb = rgb;
                                            actions.push(UiAction::MarkGeomDirty);
                                        }
                                    }
                                });
                            }
                            PartRole::SupplyFan { velocity } => {
                                ui.horizontal(|ui| {
                                    ui.label("Vx:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[0]).speed(0.1)).changed();
                                    ui.label("Vy:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[1]).speed(0.1)).changed();
                                    ui.label("Vz:");
                                    dirty |= ui.add(egui::DragValue::new(&mut velocity[2]).speed(0.1)).changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut state.expr_buf)
                                            .hint_text("예: 10 m/s, 36 km/h, 500 fpm")
                                            .desired_width(155.0),
                                    );
                                    if ui.button(if ko { "Vx 적용" } else { "Set Vx" }).clicked() {
                                        if let Ok(v) =
                                            parse_quantity(&state.expr_buf, QuantityKind::Velocity)
                                        {
                                            velocity[0] = v;
                                            state.expr_buf.clear();
                                            dirty = true;
                                        }
                                    }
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
                            PartRole::ExhaustVent { gauge_pa } => {
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "출구 정압 Δp" } else { "Gauge Δp" });
                                    dirty |= ui
                                        .add(egui::DragValue::new(gauge_pa).speed(1.0).suffix(" Pa"))
                                        .changed();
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
                            PartRole::LiquidRegion => {
                                ui.label(
                                    RichText::new(if ko {
                                        "초기 자유표면 액체 영역 (α = 1.0)"
                                    } else {
                                        "Initial VOF liquid volume region (α = 1.0)"
                                    })
                                    .size(11.0)
                                    .color(pal.text_muted),
                                );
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
                TurbulenceModel::WaleLes,
                TurbulenceModel::WaleLes.label(ko),
            )
            .changed();
        dirty |= ui
            .radio_value(
                &mut project.domain.turbulence,
                TurbulenceModel::SmagorinskyLes,
                TurbulenceModel::SmagorinskyLes.label(ko),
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
                ui.label(if ko { "중력 gz" } else { "Gravity gz" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.gravity[2])
                            .speed(0.1)
                            .suffix(" m/s²"),
                    )
                    .changed();
            });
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
    card(ui, pal, if ko { "🔥 열전달 · 자연대류 부력 (Boussinesq)" } else { "🔥 Thermal Transport & Buoyancy" }, None, state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.thermal_enabled,
                if ko {
                    "3D 온도장 + 열부력 상승기류 해석 켜기"
                } else {
                    "Enable 3D Thermal & Natural Convection Buoyancy"
                },
            )
            .changed();
        if project.domain.thermal_enabled {
            ui.horizontal(|ui| {
                ui.label(if ko { "주위 공기 온도" } else { "Ambient Temp" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.ambient_temp_c)
                            .speed(0.5)
                            .range(-40.0..=120.0)
                            .suffix(" °C"),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(if ko { "발열 부품 표면 온도" } else { "Heat Source Temp" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.heat_source_temp_c)
                            .speed(1.0)
                            .range(-20.0..=300.0)
                            .suffix(" °C"),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(if ko { "열팽창 계수 β" } else { "Thermal β" });
                dirty |= ui
                    .add(
                        egui::DragValue::new(&mut project.domain.thermal_expansion_beta)
                            .speed(0.0002)
                            .range(0.0..=0.02)
                            .suffix(" 1/K"),
                    )
                    .changed();
            });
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
    draw_auto_solve_widget(ui, pal, state, project, summary, actions, ko);
    ui.add_space(6.0);
    draw_warm_start_widget(ui, pal, project, summary, actions, ko);
    ui.add_space(6.0);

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
                if !state.running {
                    state.auto_solve = None;
                }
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
            ui.add(egui::Slider::new(&mut state.steps_per_frame, 1..=16));
        });
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📈 수렴 잔차 & 유동 추이" } else { "📈 Convergence & Flow History" }, Some("convergence"), state, |ui, _| {
        ui.label(
            RichText::new(format!(
                "Step {}  |  t = {:.2} s  |  |u|_max = {:.2} m/s  |  ΔP = {:.1} Pa",
                summary.steps, summary.sim_time_s, summary.max_velocity_m_s, summary.pressure_drop_pa
            ))
            .monospace()
            .size(11.0),
        );
        if summary.converged {
            ui.label(
                RichText::new(if ko {
                    "✅ 정상상태 유동 수렴 기준 충족"
                } else {
                    "✅ Steady-state flow convergence achieved"
                })
                .strong()
                .size(11.5)
                .color(pal.safe),
            );
        }
        draw_sparkline(
            ui,
            pal,
            history.iter().map(|p| p.max_speed_m_s).collect(),
            if ko { "최대 유속 |u|_max (m/s)" } else { "Max Speed |u|_max (m/s)" },
            pal.safe,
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
    card(ui, pal, if ko { "⚖ 질량 보존성 감사 (Mass Balance)" } else { "⚖ Mass Conservation Audit" }, None, state, |ui, _| {
        let m_col = if summary.mass_balance_err_pct <= 5.0 {
            pal.safe
        } else if summary.mass_balance_err_pct <= 15.0 {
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
    });

    ui.add_space(6.0);
    card(ui, pal, if ko { "📍 가상 유동 센서 (풍속·압력계)" } else { "📍 Virtual Flow Probes" }, Some("probes"), state, |ui, state| {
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
                                "{:.2} m/s · {:.1} Pa",
                                pr.probe.speed, pr.probe.pressure_pa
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
    // 1. Plain-Language Fluid Verdict + Confidence Score Card
    draw_confidence_verdict_card(ui, pal, summary, ko);

    ui.add_space(6.0);
    // 1b. 1-Click A/B Baseline Design Comparison
    draw_ab_compare_card(ui, pal, state, project, summary, actions, ko);

    ui.add_space(6.0);
    card(ui, pal, if ko { "📊 핵심 유체 공학 지표" } else { "📊 Fluid Engineering KPIs" }, Some("pressure_drop"), state, |ui, _| {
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
                row(if ko { "최대 유속 |u|_max" } else { "Max Speed" }, format!("{:.2} m/s", summary.max_velocity_m_s));
                row(if ko { "체감 유속 환산" } else { "Real-World Speed" }, speed_realworld_hint(summary.max_velocity_m_s, ko));
                row(if ko { "평균 유속 |u|_mean" } else { "Mean Speed" }, format!("{:.2} m/s", summary.mean_velocity_m_s));
                row(if ko { "정압 강하 ΔP" } else { "Pressure Drop" }, format!("{:.2} Pa", summary.pressure_drop_pa));
                row(if ko { "정압 범위 (min/max)" } else { "Pressure (min/max)" }, format!("{:.1} / {:.1} Pa", summary.min_pressure_pa, summary.max_pressure_pa));
                row("Cd / Cl", format!("{:.3} / {:.3}", summary.drag_coeff_cd, summary.lift_coeff_cl));
                if summary.drag_coeff_cd > 0.01 {
                    row(if ko { "공력 수준 비교" } else { "Aero Benchmark" }, cd_realworld_hint(summary.drag_coeff_cd, ko).to_string());
                }
                row(if ko { "공력 힘 (Fx / Fz)" } else { "Aero Force (Fx/Fz)" }, format!("{:.3} / {:.3} N", summary.aero_force_n[0], summary.aero_force_n[2]));
                row("Reynolds (Re)", format!("{:.0}", summary.reynolds_number));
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
                if project.domain.thermal_enabled {
                    row(
                        if ko { "온도 평균 / 최고" } else { "Temp Mean / Peak" },
                        format!("{:.1} / {:.1} °C", summary.mean_temp_c, summary.max_temp_c),
                    );
                }
                row(if ko { "환기 ACH / 공기연령" } else { "ACH / Air Age" }, format!("{:.1} / {:.1} s", summary.air_changes_per_hour, summary.mean_air_age_s));
                row(if ko { "정체 구역 (Dead-zone)" } else { "Dead-zone %" }, format!("{:.1} %", summary.dead_zone_pct));
                row(if ko { "벽면 y+ / 최대 τ_w" } else { "Wall y+ / Max WSS" }, format!("{:.1} / {:.3} Pa", summary.mean_y_plus, summary.max_wss_pa));
                row(if ko { "격자 품질 평가" } else { "Grid Quality" }, if ko { summary.grid_quality_ko.clone() } else { summary.grid_quality_en.clone() });
                row(if ko { "질량 보존 오차" } else { "Mass Bal. Err" }, format!("{:.1} %", summary.mass_balance_err_pct));
            });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(if ko {
                    format!("시간 평균 누적: {} 샘플", summary.avg_samples)
                } else {
                    format!("Time-Avg Samples: {}", summary.avg_samples)
                })
                .size(11.0)
                .color(pal.text_muted),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .small_button(if ko { "🔄 통계 초기화" } else { "🔄 Reset Avg" })
                    .clicked()
                {
                    actions.push(UiAction::ResetTimeAverages);
                }
            });
        });
    });

    ui.add_space(6.0);
    card(
        ui,
        pal,
        if ko { "📈 라인 프로파일 (Line Rake XY)" } else { "📈 Line Rake XY Profile" },
        None,
        state,
        |ui, state| {
            let mut changed = false;
            ui.horizontal_wrapped(|ui| {
                if ui.small_button(if ko { "중심선 X" } else { "Center X" }).clicked() {
                    state.rake_norm_a = [0.06, 0.5, 0.5];
                    state.rake_norm_b = [0.94, 0.5, 0.5];
                    state.rake_show_3d = true;
                    changed = true;
                }
                if ui.small_button(if ko { "횡단면 Y" } else { "Cross Y" }).clicked() {
                    state.rake_norm_a = [0.65, 0.06, 0.5];
                    state.rake_norm_b = [0.65, 0.94, 0.5];
                    state.rake_show_3d = true;
                    changed = true;
                }
                if ui.small_button(if ko { "경계층 Z" } else { "Vert Z" }).clicked() {
                    state.rake_norm_a = [0.65, 0.5, 0.04];
                    state.rake_norm_b = [0.65, 0.5, 0.96];
                    state.rake_show_3d = true;
                    changed = true;
                }
                if ui
                    .checkbox(&mut state.rake_show_3d, if ko { "3D 표시" } else { "Show 3D" })
                    .changed()
                {
                    changed = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                for (id, lko, len) in [
                    (0u8, "|u|", "|u|"),
                    (1u8, "평균 |ū|", "Mean |ū|"),
                    (2u8, "정압 Δp", "Δp"),
                    (3u8, "난류 u'_rms", "u'_rms"),
                ] {
                    if ui
                        .selectable_label(state.rake_metric == id, if ko { lko } else { len })
                        .clicked()
                    {
                        state.rake_metric = id;
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if !state.rake_points.is_empty()
                        && ui.small_button(if ko { "CSV" } else { "CSV" }).clicked()
                    {
                        actions.push(UiAction::ExportLineRakeCsv);
                    }
                    if ui.small_button(if ko { "샘플링" } else { "Sample" }).clicked() {
                        changed = true;
                    }
                });
            });
            if changed {
                actions.push(UiAction::SampleLineRake);
                actions.push(UiAction::MarkGeomDirty);
            }
            if state.rake_points.len() >= 2 {
                ui.add_space(4.0);
                draw_line_rake_chart(ui, pal, &state.rake_points, state.rake_metric, ko);
            } else {
                ui.label(
                    RichText::new(if ko {
                        "위 프리셋(중심선 X / 횡단면 Y / 경계층 Z)을 누르면 3D 레이저 라인과 XY 그래프가 표시됩니다."
                    } else {
                        "Click a preset above to inspect 1D velocity/pressure/RMS profiles along a 3D laser line."
                    })
                    .size(11.0)
                    .color(pal.text_muted),
                );
            }
        },
    );

    if !summary.part_summaries.is_empty() {
        ui.add_space(6.0);
        card(ui, pal, if ko { "🧩 부품별 표면 압력 · 공력 하중" } else { "🧩 Component Surface Pressure & Force" }, None, state, |ui, _| {
            for p in &summary.part_summaries {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(pal.accent));
                    ui.label(RichText::new(&p.name).size(12.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Δp {:.1} Pa · Fx {:.3} N",
                                p.peak_pressure_pa, p.force_n[0]
                            ))
                            .monospace()
                            .size(11.0)
                            .color(pal.text),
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
                    .hint_text("5.0, 10.0, 15.0")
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
                    ui.label(RichText::new("|u|_max").strong().size(11.0));
                    ui.label(RichText::new("ΔP").strong().size(11.0));
                    ui.label(RichText::new("Cd").strong().size(11.0));
                    ui.label(RichText::new(if ko { "판정" } else { "Status" }).strong().size(11.0));
                    ui.end_row();
                    for r in &state.sweep_results {
                        let vc = verdict_color(r.verdict, pal);
                        ui.label(RichText::new(format!("{:.2}", r.param_value)).monospace().size(11.0));
                        ui.label(RichText::new(format!("{:.2}m/s", r.max_velocity_m_s)).monospace().size(11.0));
                        ui.label(RichText::new(format!("{:.1}Pa", r.pressure_drop_pa)).monospace().size(11.0));
                        ui.label(RichText::new(format!("{:.2}", r.drag_coeff_cd)).monospace().size(11.0));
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
                        ui.label(RichText::new("|u|_max").strong().size(11.0));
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
                                RichText::new(format!("{:.2}m/s", r.max_velocity_m_s))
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
    card(ui, pal, if ko { "💡 유동 설계 개선 조언" } else { "💡 Flow Design Advice" }, Some("pressure_drop"), state, |ui, _| {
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
            if ui.button("ParaView (.vti)").on_hover_text(if ko {
                "압축 바이너리 VTK XML — ParaView에서 모든 유동·벽면 y+·WSS 필드를 빠르게 로드"
            } else {
                "Zlib-compressed binary VTK XML ImageData with all fluid, mean, RMS, WSS & y+ fields"
            }).clicked() {
                actions.push(UiAction::ExportDialog("vti"));
            }
            if ui.button("VTK (.vtk)").clicked() {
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
                "※ 본 결과는 유동 설계 검토 참고용이며, 최종 안전 판단은 자격 있는 기술자가 확인해야 합니다."
            } else {
                "Note: Numerical CFD guidance only; final engineering certification requires a qualified engineer."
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
                                if ko { "등치면" } else { "Iso" },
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
                            .checkbox(&mut view.show_peak, if ko { "최댓값" } else { "Peak" })
                            .on_hover_text(if ko {
                                "현재 활성 유동 필드의 최댓값 지점 3D 비콘 표시"
                            } else {
                                "Highlight 3D peak beacon of the active fluid field"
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
                                "활성화 후 3D 단면 위를 클릭하면 유속·정압·공기연령을 즉시 측정합니다"
                            } else {
                                "Click anywhere on the 3D slice plane to inspect |u|, Δp, τ_age"
                            })
                            .clicked()
                        {
                            state.probe_mode = !state.probe_mode;
                        }

                        if view.show_streamlines || view.show_particles {
                            ui.separator();
                            let prev_sw = ui.spacing().slider_width;
                            ui.spacing_mut().slider_width = 64.0;
                            if ui
                                .add(
                                    egui::Slider::new(&mut view.streamline_count, 16..=96)
                                        .text(if ko { "유선" } else { "Flow" }),
                                )
                                .on_hover_text(if ko {
                                    "3D 유선 및 와류 스트리머 밀도 조절 (16~96)"
                                } else {
                                    "Adjust 3D streamline & wake ribbon density (16..96)"
                                })
                                .changed()
                            {
                                viz_dirty = true;
                            }
                            ui.spacing_mut().slider_width = prev_sw;
                        }

                        ui.separator();
                        if ui
                            .selectable_label(
                                view.part_mode == PartShadeMode::SolidCad,
                                if ko { "솔리드 CAD" } else { "Solid CAD" },
                            )
                            .clicked()
                            && view.part_mode != PartShadeMode::SolidCad
                        {
                            view.part_mode = PartShadeMode::SolidCad;
                            viz_dirty = true;
                        }
                        if ui
                            .selectable_label(
                                view.part_mode == PartShadeMode::PressureSurface,
                                if ko { "표면 압력" } else { "Surface Δp" },
                            )
                            .clicked()
                            && view.part_mode != PartShadeMode::PressureSurface
                        {
                            view.part_mode = PartShadeMode::PressureSurface;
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

#[allow(clippy::too_many_arguments)]
fn draw_probe_hud(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
    compact: bool,
) {
    let Some(pr) = state.last_click_probe.clone() else {
        return;
    };
    let h = if compact { 76.0f32 } else { 84.0f32 };
    let pad = if compact { 8.0 } else { 12.0 };
    let pos = egui::pos2(vp_rect.left() + pad, vp_rect.bottom() - h - pad);
    egui::Area::new(egui::Id::new("kflow_probe_hud"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.92))
                .stroke(Stroke::new(1.2, pal.accent))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(if compact { 8 } else { 10 }, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "📍 ({:.0}, {:.0}, {:.0}) mm",
                                pr.position[0] * 1000.0,
                                pr.position[1] * 1000.0,
                                pr.position[2] * 1000.0
                            ))
                            .strong()
                            .size(if compact { 10.5 } else { 11.5 })
                            .color(pal.accent),
                        );
                        if ui
                            .small_button(if compact {
                                "+"
                            } else if ko {
                                "+ 센서 고정"
                            } else {
                                "+ Pin"
                            })
                            .clicked()
                        {
                            actions.push(UiAction::PinActiveProbe);
                        }
                        if ui.small_button("✕").clicked() {
                            state.last_click_probe = None;
                            view.active_probe = None;
                        }
                    });
                    ui.label(
                        RichText::new(format!(
                            "|u| = {:.2} m/s | Δp = {:.1} Pa",
                            pr.speed, pr.pressure_pa
                        ))
                        .monospace()
                        .size(if compact { 10.5 } else { 11.5 })
                        .color(pal.text),
                    );
                    if !compact {
                        ui.label(
                            RichText::new(format!(
                                "τ_age = {:.1} s  |  CO₂ = {:.0} ppm  |  α = {:.2}",
                                pr.air_age_s, pr.species_ppm, pr.liquid_alpha
                            ))
                            .monospace()
                            .size(10.5)
                            .color(pal.text_muted),
                        );
                    }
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
    compact: bool,
) {
    let w = if compact { 158.0f32 } else { 228.0f32 };
    let h = if view.scale_lock {
        82.0f32
    } else if compact {
        54.0f32
    } else {
        60.0f32
    };
    let margin = if compact { 8.0 } else { 12.0 };
    let pos = egui::pos2(vp_rect.right() - w - margin, vp_rect.bottom() - h - margin);
    egui::Area::new(egui::Id::new("kflow_colorbar"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card.linear_multiply(0.88))
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(if compact { 8 } else { 10 }, 6))
                .show(ui, |ui| {
                    ui.set_width(w - if compact { 16.0 } else { 20.0 });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(if compact {
                                view.field.unit()
                            } else {
                                view.field.label(ko)
                            })
                            .strong()
                            .size(if compact { 10.5 } else { 11.5 })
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
            "센서 유속 시계열 |u|(t) (m/s)"
        } else {
            "Probe Speed History |u|(t) (m/s)"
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

fn draw_line_rake_chart(
    ui: &mut egui::Ui,
    pal: Palette,
    points: &[LineRakePoint],
    metric: u8,
    ko: bool,
) {
    let (label, unit, line_col) = match metric {
        1 => (
            if ko { "시간평균 |ū|" } else { "Mean |ū|" },
            "m/s",
            Color32::from_rgb(56, 211, 159),
        ),
        2 => (
            if ko { "정압 Δp" } else { "Pressure Δp" },
            "Pa",
            Color32::from_rgb(245, 176, 65),
        ),
        3 => (
            if ko { "난류 u'_rms" } else { "Turb u'_rms" },
            "m/s",
            Color32::from_rgb(236, 98, 168),
        ),
        _ => (
            if ko { "유속 |u|" } else { "Speed |u|" },
            "m/s",
            pal.accent,
        ),
    };

    let sample_val = |pt: &LineRakePoint| -> f32 {
        match metric {
            1 => pt.mean_speed,
            2 => pt.pressure_pa,
            3 => pt.vel_rms,
            _ => pt.speed,
        }
    };

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut fluid_cnt = 0usize;
    for pt in points {
        if !pt.in_solid {
            let v = sample_val(pt);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                sum += v as f64;
                fluid_cnt += 1;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let mean = if fluid_cnt > 0 {
        (sum / fluid_cnt as f64) as f32
    } else {
        0.0
    };
    let span = (hi - lo).abs().max(1e-4);
    let pad_y = span * 0.08;
    let y_min = if metric == 2 { lo - pad_y } else { (lo - pad_y).max(0.0) };
    let y_max = hi + pad_y;
    let y_span = (y_max - y_min).max(1e-4);

    let total_len_mm = points.last().map(|p| p.s_m * 1000.0).unwrap_or(0.0);

    ui.horizontal(|ui| {
        ui.label(RichText::new(label).strong().size(11.0).color(line_col));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(format!(
                    "max {hi:.2} · avg {mean:.2} {unit}"
                ))
                .monospace()
                .size(10.5)
                .color(pal.text_muted),
            );
        });
    });

    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 96.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(5), pal.bg_panel);
    painter.rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, pal.border),
        egui::StrokeKind::Inside,
    );

    let inner = rect.shrink2(Vec2::new(6.0, 8.0));
    if inner.width() <= 4.0 || inner.height() <= 4.0 || points.len() < 2 {
        return;
    }

    // Horizontal reference gridlines (25%, 50%, 75%)
    for frac in [0.25f32, 0.5, 0.75] {
        let gy = inner.bottom() - inner.height() * frac;
        painter.line_segment(
            [egui::pos2(inner.left(), gy), egui::pos2(inner.right(), gy)],
            Stroke::new(0.7, pal.border.linear_multiply(0.65)),
        );
    }

    let n = points.len();
    let dx_px = inner.width() / (n - 1) as f32;

    // Shaded solid obstacle intersection bands
    for (i, pt) in points.iter().enumerate() {
        if pt.in_solid {
            let x0 = (inner.left() + (i as f32 - 0.5) * dx_px).max(inner.left());
            let x1 = (inner.left() + (i as f32 + 0.5) * dx_px).min(inner.right());
            let band = Rect::from_min_max(egui::pos2(x0, inner.top()), egui::pos2(x1, inner.bottom()));
            painter.rect_filled(
                band,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(120, 130, 148, 55),
            );
        }
    }

    // Continuous fluid polyline segments (split cleanly across solid bodies)
    let mut seg: Vec<egui::Pos2> = Vec::with_capacity(n);
    for (i, pt) in points.iter().enumerate() {
        if pt.in_solid {
            if seg.len() >= 2 {
                painter.add(egui::Shape::line(std::mem::take(&mut seg), Stroke::new(2.0, line_col)));
            } else {
                seg.clear();
            }
            continue;
        }
        let x = inner.left() + i as f32 * dx_px;
        let y = inner.bottom() - inner.height() * ((sample_val(pt) - y_min) / y_span).clamp(0.0, 1.0);
        seg.push(egui::pos2(x, y));
    }
    if seg.len() >= 2 {
        painter.add(egui::Shape::line(seg, Stroke::new(2.0, line_col)));
    }

    // Axis corner labels
    painter.text(
        egui::pos2(inner.left() + 2.0, inner.top() + 1.0),
        egui::Align2::LEFT_TOP,
        format!("{hi:.2} {unit}"),
        egui::FontId::monospace(9.5),
        pal.text_muted,
    );
    painter.text(
        egui::pos2(inner.left() + 2.0, inner.bottom() - 1.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{lo:.2}"),
        egui::FontId::monospace(9.5),
        pal.text_muted,
    );
    painter.text(
        egui::pos2(inner.right() - 2.0, inner.bottom() - 1.0),
        egui::Align2::RIGHT_BOTTOM,
        format!("0 → {total_len_mm:.0} mm"),
        egui::FontId::monospace(9.5),
        pal.text_muted,
    );
}

/// Non-expert 3-step guided sidebar (`1. 모델·목적` → `2. 유동·품질` → `3. 결과·비교`)
/// hiding raw CFD jargon while powering the exact same commercial WALE LES / Bouzidi / Thermal solver.
#[allow(clippy::too_many_arguments)]
fn draw_easy_sidebar(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &mut Project,
    view: &mut ViewportSettings,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    match state.easy_step {
        EasyStep::ModelGoal => {
            // Pre-flight diagnostics with 1-click fixes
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
                                "⚠ 자동 모델 점검 안내"
                            } else {
                                "⚠ Pre-Flight Check"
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
                                        "🔧 원클릭 mm → m 보정"
                                    } else {
                                        "🔧 1-Click mm → m Fix"
                                    })
                                    .clicked()
                            {
                                actions.push(UiAction::FixMmToMeters);
                            }
                            if w.suggest_expand_domain
                                && ui
                                    .small_button(if ko {
                                        "📐 원클릭 풍동 영역 자동 확장"
                                    } else {
                                        "📐 1-Click Expand Domain"
                                    })
                                    .clicked()
                            {
                                actions.push(UiAction::FixExpandDomain);
                            }
                        }
                    });
                ui.add_space(6.0);
            }

            // Hero Goal-Based Auto-Setup Card
            card(
                ui,
                pal,
                if ko { "🪄 무엇을 분석하고 싶으신가요?" } else { "🪄 What Do You Want to Simulate?" },
                None,
                state,
                |ui, state| {
                    ui.label(
                        RichText::new(if ko {
                            "3D 모델을 열거나 프리셋을 고른 뒤, 목적만 선택하면 유동·경계·격자가 자동 설정됩니다."
                        } else {
                            "Open any 3D model or pick a preset — choose your goal and KFlow configures boundaries, fluid, and mesh automatically."
                        })
                        .size(11.5)
                        .color(pal.text_muted),
                    );
                    ui.add_space(6.0);
                    if ui
                        .add_sized(
                            [ui.available_width(), 34.0],
                            egui::Button::new(
                                RichText::new(if ko {
                                    "🪄 3질문 목적별 자동 설정 열기"
                                } else {
                                    "🪄 Open 3-Question Auto-Setup"
                                })
                                .strong()
                                .size(13.0)
                                .color(Color32::WHITE),
                            )
                            .fill(pal.accent),
                        )
                        .clicked()
                    {
                        state.goal_wizard_open = true;
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(if ko { "📂 3D CAD 열기…" } else { "📂 Open CAD…" })
                            .clicked()
                        {
                            actions.push(UiAction::OpenFileDialog);
                        }
                        if ui
                            .button(if ko { "🔗 Kreate 불러오기" } else { "🔗 Pull Kreate" })
                            .clicked()
                        {
                            actions.push(UiAction::KreateImportLive {
                                selected_only: false,
                            });
                        }
                    });
                },
            );

            ui.add_space(6.0);
            card(
                ui,
                pal,
                if ko { "⚡ 원클릭 예제 바로 체험" } else { "⚡ 1-Click Starter Scenarios" },
                None,
                state,
                |ui, _| {
                    for p in list_presets() {
                        let selected = project.preset_id.as_deref() == Some(p.id);
                        let title = if ko { p.title_ko } else { p.title_en };
                        let sub = if ko { p.subtitle_ko } else { p.subtitle_en };
                        Frame::NONE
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
                            .inner_margin(Margin::same(7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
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
                },
            );

            ui.add_space(6.0);
            if ui
                .add_sized(
                    [ui.available_width(), 32.0],
                    egui::Button::new(
                        RichText::new(if ko {
                            "다음 단계: 2. 유동·품질 설정 →"
                        } else {
                            "Next: 2. Flow & Quality →"
                        })
                        .strong(),
                    ),
                )
                .clicked()
            {
                state.easy_step = EasyStep::FlowQuality;
            }
        }

        EasyStep::FlowQuality => {
            // 1-Click Auto-Solve Hero Widget
            draw_auto_solve_widget(ui, pal, state, project, summary, actions, ko);
            ui.add_space(6.0);

            // Plain-Language Flow Speed & Thermal Controls
            let mut dirty = false;
            card(
                ui,
                pal,
                if ko { "💨 바람 · 유체 속도 & 발열" } else { "💨 Flow Speed & Heat Source" },
                None,
                state,
                |ui, _| {
                    // Find first VelocityInlet face for intuitive single-slider speed adjustment
                    let mut current_inlet: Option<(FaceId, [f32; 3], f32)> = None;
                    for f in FaceId::ALL {
                        if let FaceBoundary::VelocityInlet { velocity } =
                            *project.domain.boundaries.get(f)
                        {
                            let mag = (velocity[0] * velocity[0]
                                + velocity[1] * velocity[1]
                                + velocity[2] * velocity[2])
                            .sqrt();
                            current_inlet = Some((f, velocity, mag));
                            break;
                        }
                    }
                    if let Some((inlet_face, orig_v, mut spd)) = current_inlet {
                        ui.horizontal(|ui| {
                            ui.label(if ko { "유입 속도" } else { "Flow Speed" });
                            if ui
                                .add(
                                    egui::Slider::new(&mut spd, 0.2..=40.0)
                                        .suffix(" m/s")
                                        .logarithmic(true),
                                )
                                .changed()
                            {
                                let dir = if orig_v[0].abs() + orig_v[1].abs() + orig_v[2].abs()
                                    > 1e-4
                                {
                                    let inv = 1.0
                                        / (orig_v[0] * orig_v[0]
                                            + orig_v[1] * orig_v[1]
                                            + orig_v[2] * orig_v[2])
                                        .sqrt()
                                        .max(1e-6);
                                    [orig_v[0] * inv, orig_v[1] * inv, orig_v[2] * inv]
                                } else {
                                    [1.0, 0.0, 0.0]
                                };
                                *project.domain.boundaries.get_mut(inlet_face) =
                                    FaceBoundary::VelocityInlet {
                                        velocity: [dir[0] * spd, dir[1] * spd, dir[2] * spd],
                                    };
                                dirty = true;
                            }
                        });
                        ui.label(
                            RichText::new(format!("↳ {}", speed_realworld_hint(spd, ko)))
                                .size(11.5)
                                .color(pal.accent),
                        );
                    } else {
                        ui.label(
                            RichText::new(if ko {
                                "현재 시나리오는 팬·중력·자연대류 구동 방식입니다."
                            } else {
                                "This scenario is driven by fan, gravity, or thermal buoyancy."
                            })
                            .size(11.5)
                            .color(pal.text_muted),
                        );
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);
                    let prev_th = project.domain.thermal_enabled;
                    dirty |= ui
                        .checkbox(
                            &mut project.domain.thermal_enabled,
                            if ko {
                                "🔥 발열·자연대류(열상승) 시뮬레이션 켜기"
                            } else {
                                "🔥 Enable Heat-Source Natural Convection"
                            },
                        )
                        .changed();
                    if project.domain.thermal_enabled {
                        if !prev_th {
                            view.field = FieldKind::TemperatureC;
                            view.colormap = ColormapKind::Inferno;
                        }
                        ui.horizontal(|ui| {
                            ui.label(if ko { "발열체 온도" } else { "Heater Temp" });
                            dirty |= ui
                                .add(
                                    egui::Slider::new(&mut project.domain.heat_source_temp_c, 25.0..=150.0)
                                        .suffix(" °C"),
                                )
                                .changed();
                        });
                    }
                },
            );

            ui.add_space(6.0);
            // Plain-Language Grid Quality Selector + Multi-Grid Warm-Start
            card(
                ui,
                pal,
                if ko { "🎯 해석 정밀도 (격자 해상도)" } else { "🎯 Simulation Accuracy" },
                None,
                state,
                |ui, _| {
                    let presets = [
                        (
                            GridPreset::Fast,
                            "⚡ 빠름 (초안)",
                            "⚡ Fast (Draft)",
                            "수 초 내 전체 흐름 미리보기",
                            "Instant flow preview in seconds",
                        ),
                        (
                            GridPreset::Standard,
                            "⚖ 표준 (권장)",
                            "⚖ Standard (Balanced)",
                            "일반 설계 검토·비교용 균형 품질",
                            "Balanced speed & engineering accuracy",
                        ),
                        (
                            GridPreset::Fine,
                            "🔬 정밀 (상용급)",
                            "🔬 Fine (High-Detail)",
                            "와류·경계층·항력 정밀 검증",
                            "Sharp wakes, drag & boundary layers",
                        ),
                        (
                            GridPreset::Ultra,
                            "💎 초정밀 (최종)",
                            "💎 Ultra (Final)",
                            "최종 리포트·발표용 고해상도",
                            "Highest fidelity for final reports",
                        ),
                    ];
                    for (gp, lko, len, dko, den) in presets {
                        let sel = project.domain.grid_preset == gp;
                        let frame = Frame::NONE
                            .fill(if sel {
                                pal.accent.linear_multiply(0.18)
                            } else {
                                pal.bg_panel
                            })
                            .stroke(Stroke::new(1.0, if sel { pal.accent } else { pal.border }))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(8, 5));
                        frame.show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if ko { lko } else { len })
                                            .strong()
                                            .size(12.0),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                project.domain.grid_preset = gp;
                                dirty = true;
                            }
                            ui.label(
                                RichText::new(if ko { dko } else { den })
                                    .size(10.5)
                                    .color(pal.text_muted),
                            );
                        });
                        ui.add_space(3.0);
                    }
                },
            );

            ui.add_space(6.0);
            draw_warm_start_widget(ui, pal, project, summary, actions, ko);

            if dirty {
                actions.push(UiAction::RebuildSolver);
            }

            ui.add_space(6.0);
            if ui
                .add_sized(
                    [ui.available_width(), 32.0],
                    egui::Button::new(
                        RichText::new(if ko {
                            "다음 단계: 3. 결과·A/B 비교 보기 →"
                        } else {
                            "Next: 3. Results & A/B Compare →"
                        })
                        .strong(),
                    ),
                )
                .clicked()
            {
                state.easy_step = EasyStep::ResultsCompare;
            }
        }

        EasyStep::ResultsCompare => {
            draw_confidence_verdict_card(ui, pal, summary, ko);
            ui.add_space(6.0);
            draw_ab_compare_card(ui, pal, state, project, summary, actions, ko);
            ui.add_space(6.0);

            // Plain-Language Real-World Metric Summary Card
            card(
                ui,
                pal,
                if ko { "🌍 알기 쉬운 핵심 결과 요약" } else { "🌍 Plain-Language Summary" },
                None,
                state,
                |ui, _| {
                    let mut metric = |title: &str, big: String, sub: String| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(title).size(12.0).color(pal.text_muted));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new(big).strong().monospace().size(13.0));
                            });
                        });
                        if !sub.is_empty() {
                            ui.label(RichText::new(format!("  ↳ {sub}")).size(11.0).color(pal.accent));
                        }
                        ui.add_space(3.0);
                    };

                    metric(
                        if ko { "최고 바람/유속" } else { "Peak Flow Speed" },
                        format!("{:.2} m/s", summary.max_velocity_m_s),
                        speed_realworld_hint(summary.max_velocity_m_s, ko),
                    );
                    if summary.drag_coeff_cd > 0.01 {
                        metric(
                            if ko { "공기저항 계수 (Cd)" } else { "Drag Coeff (Cd)" },
                            format!("{:.3}", summary.drag_coeff_cd),
                            cd_realworld_hint(summary.drag_coeff_cd, ko).to_string(),
                        );
                    }
                    metric(
                        if ko { "압력 손실 (ΔP)" } else { "Pressure Drop (ΔP)" },
                        format!("{:.1} Pa", summary.pressure_drop_pa),
                        String::new(),
                    );
                    metric(
                        if ko { "바람 정체 구역" } else { "Stagnant Dead-Zone" },
                        format!("{:.1} %", summary.dead_zone_pct),
                        if ko {
                            if summary.dead_zone_pct < 20.0 {
                                "전체적으로 유동이 고르게 순환됨".into()
                            } else {
                                "일부 모서리·후류에 정체 구역 존재".into()
                            }
                        } else if summary.dead_zone_pct < 20.0 {
                            "Well-swept circulation throughout".into()
                        } else {
                            "Recirculation / stagnant pockets present".into()
                        },
                    );
                    if project.domain.thermal_enabled {
                        metric(
                            if ko { "최고 / 평균 온도" } else { "Peak / Mean Temp" },
                            format!("{:.1} / {:.1} °C", summary.max_temp_c, summary.mean_temp_c),
                            if ko {
                                format!("주위 {}°C 기준 상승폭 +{:.1}°C", project.domain.ambient_temp_c as i32, (summary.max_temp_c - project.domain.ambient_temp_c).max(0.0))
                            } else {
                                format!("+{:.1}°C above ambient", (summary.max_temp_c - project.domain.ambient_temp_c).max(0.0))
                            },
                        );
                    }
                    if project.domain.species_enabled {
                        metric(
                            if ko { "실내 CO₂ (평균)" } else { "Indoor CO₂ (Mean)" },
                            format!("{:.0} ppm", summary.mean_species_ppm),
                            if summary.mean_species_ppm <= 1000.0 {
                                if ko { "쾌적 (ASHRAE 권장 1000 ppm 이하)" } else { "Comfortable (≤ 1000 ppm)" }.into()
                            } else {
                                if ko { "환기량 증대 권장 (> 1000 ppm)" } else { "Increase ventilation (> 1000 ppm)" }.into()
                            },
                        );
                    }
                    metric(
                        if ko { "격자 품질" } else { "Grid Quality" },
                        format!("{}×{}×{}", summary.grid_dims[0], summary.grid_dims[1], summary.grid_dims[2]),
                        if ko { summary.grid_quality_ko.clone() } else { summary.grid_quality_en.clone() },
                    );
                },
            );

            ui.add_space(6.0);
            draw_warm_start_widget(ui, pal, project, summary, actions, ko);

            ui.add_space(6.0);
            card(
                ui,
                pal,
                if ko { "📄 보고서 · 데이터 내보내기" } else { "📄 Export Report & Data" },
                None,
                state,
                |ui, state| {
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(if ko { "📝 보고서 (.md)" } else { "📝 Report (.md)" }).clicked() {
                            actions.push(UiAction::ExportDialog("md"));
                        }
                        if ui.button("ParaView (.vti)").clicked() {
                            actions.push(UiAction::ExportDialog("vti"));
                        }
                        if ui.button("CSV").clicked() {
                            actions.push(UiAction::ExportDialog("csv"));
                        }
                    });
                    ui.add_space(4.0);
                    if ui
                        .small_button(if ko {
                            "⚙ 전문가 모드에서 상세 그래프·스윕 보기"
                        } else {
                            "⚙ Open Pro Mode for Line Rake & Sweeps"
                        })
                        .clicked()
                    {
                        state.easy_mode = false;
                        state.step = WizardStep::ResultsReport;
                    }
                },
            );
        }
    }
}

/// 3-Question Goal-Based CAD Auto-Setup Modal (`Q1: Goal`, `Q2: Direction & Speed`, `Q3: Accuracy`).
fn draw_goal_wizard_modal(
    ctx: &egui::Context,
    pal: Palette,
    state: &mut UiState,
    actions: &mut Vec<UiAction>,
    ko: bool,
    total_w: f32,
) {
    let mut open = true;
    let max_w = (total_w - 32.0).clamp(300.0, 520.0);
    egui::Window::new(if ko {
        "🪄 목적별 CAD 자동 설정 마법사"
    } else {
        "🪄 Goal-Based CAD Auto-Setup Wizard"
    })
    .open(&mut open)
    .collapsible(false)
    .resizable(false)
    .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
    .show(ctx, |ui| {
        ui.set_max_width(max_w);
        ui.label(
            RichText::new(if ko {
                "전문 CFD 용어를 몰라도 3가지만 고르면 유동 영역·경계·물성·난류 모델이 자동 구성됩니다."
            } else {
                "Answer 3 simple questions — KFlow configures domain sizing, BCs, fluid properties, and LES automatically."
            })
            .size(12.0)
            .color(pal.text_muted),
        );
        ui.add_space(8.0);

        // Q1: Simulation Goal
        ui.label(
            RichText::new(if ko { "1️⃣ 무엇을 분석하나요?" } else { "1️⃣ What are you analyzing?" })
                .strong()
                .size(13.0),
        );
        ui.add_space(4.0);
        for goal in SimulationGoal::ALL {
            let sel = state.wizard_goal == goal;
            let frame = Frame::NONE
                .fill(if sel {
                    pal.accent.linear_multiply(0.20)
                } else {
                    pal.bg_card
                })
                .stroke(Stroke::new(1.2, if sel { pal.accent } else { pal.border }))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::symmetric(10, 6));
            frame.show(ui, |ui| {
                ui.set_width(ui.available_width());
                let title = format!("{}  {}", goal.icon(), goal.label(ko));
                if ui
                    .add(egui::Button::new(RichText::new(title).strong().size(12.5)).frame(false))
                    .clicked()
                {
                    state.wizard_goal = goal;
                    state.wizard_speed = goal.default_speed();
                }
                ui.label(
                    RichText::new(goal.description(ko))
                        .size(11.0)
                        .color(pal.text_muted),
                );
            });
            ui.add_space(3.0);
        }

        ui.add_space(8.0);
        // Q2: Flow Direction & Speed
        ui.label(
            RichText::new(if ko {
                "2️⃣ 바람/유체 방향과 속도를 선택하세요"
            } else {
                "2️⃣ Flow Direction & Speed"
            })
            .strong()
            .size(13.0),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for dir in FlowDirection::ALL {
                let sel = state.wizard_dir == dir;
                if ui
                    .selectable_label(sel, dir.label(ko))
                    .clicked()
                {
                    state.wizard_dir = dir;
                }
            }
        });
        ui.add_space(4.0);
        if !matches!(
            state.wizard_goal,
            SimulationGoal::WaterFlow | SimulationGoal::ThermalCooling
        ) {
            ui.horizontal(|ui| {
                ui.label(if ko { "속도" } else { "Speed" });
                ui.add(
                    egui::Slider::new(&mut state.wizard_speed, 0.2..=45.0)
                        .suffix(" m/s")
                        .logarithmic(true),
                );
            });
            ui.label(
                RichText::new(format!("↳ {}", speed_realworld_hint(state.wizard_speed, ko)))
                    .size(11.5)
                    .color(pal.accent),
            );
        } else if state.wizard_goal == SimulationGoal::ThermalCooling {
            ui.label(
                RichText::new(if ko {
                    "↳ 자연대류(열부력 상승기류) 모드로 자동 구성됩니다 (주위 22°C, 발열체 70°C)."
                } else {
                    "↳ Configured for natural-convection rising thermal plume (22°C ambient, 70°C heated body)."
                })
                .size(11.5)
                .color(pal.accent),
            );
        } else {
            ui.label(
                RichText::new(if ko {
                    "↳ 중력 구동 자유표면(VOF) 물 흐름으로 자동 구성됩니다."
                } else {
                    "↳ Configured for gravity-driven VOF water free-surface flow."
                })
                .size(11.5)
                .color(pal.accent),
            );
        }

        ui.add_space(8.0);
        // Q3: Quality Preset
        ui.label(
            RichText::new(if ko {
                "3️⃣ 해석 품질을 선택하세요"
            } else {
                "3️⃣ Choose Quality Preset"
            })
            .strong()
            .size(13.0),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for gp in [GridPreset::Fast, GridPreset::Standard, GridPreset::Fine] {
                if ui
                    .selectable_label(state.wizard_quality == gp, gp.label(ko))
                    .clicked()
                {
                    state.wizard_quality = gp;
                }
            }
        });

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_sized(
                    [220.0, 34.0],
                    egui::Button::new(
                        RichText::new(if ko {
                            "🚀 자동 설정 적용 & 해석 시작"
                        } else {
                            "🚀 Apply & Start Auto-Solve"
                        })
                        .strong()
                        .color(Color32::WHITE),
                    )
                    .fill(pal.accent),
                )
                .clicked()
            {
                actions.push(UiAction::ApplyGoalWizard);
            }
            if ui.button(if ko { "취소" } else { "Cancel" }).clicked() {
                state.goal_wizard_open = false;
            }
        });
    });
    if !open {
        state.goal_wizard_open = false;
    }
}

/// 1-Click Auto-Solve Hero Card (`Warmup → Stabilizing → TimeAveraging → Completed`).
fn draw_auto_solve_widget(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let active_phase = state.auto_solve.as_ref().map(|a| (a.phase, a.progress(summary.steps)));
    Frame::NONE
        .fill(pal.accent.linear_multiply(0.12))
        .stroke(Stroke::new(1.2, pal.accent))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(if ko {
                    "🚀 원클릭 자동 해석 (Auto-Solve)"
                } else {
                    "🚀 1-Click Auto-Solve"
                })
                .strong()
                .size(13.0)
                .color(pal.accent),
            );
            if let Some((phase, prog)) = active_phase {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(phase.label(ko))
                        .strong()
                        .size(12.0)
                        .color(if phase == AutoSolvePhase::Completed {
                            pal.safe
                        } else {
                            pal.text
                        }),
                );
                ui.add(
                    egui::ProgressBar::new(prog)
                        .show_percentage()
                        .animate(phase != AutoSolvePhase::Completed),
                );
                ui.add_space(4.0);
                if phase != AutoSolvePhase::Completed {
                    if ui
                        .small_button(if ko { "⏹ 자동 해석 중지" } else { "⏹ Stop Auto-Solve" })
                        .clicked()
                    {
                        actions.push(UiAction::CancelAutoSolve);
                    }
                } else if ui
                    .small_button(if ko {
                        "🔄 다시 자동 해석 실행"
                    } else {
                        "🔄 Run Auto-Solve Again"
                    })
                    .clicked()
                {
                    actions.push(UiAction::StartAutoSolve);
                }
            } else {
                ui.label(
                    RichText::new(if ko {
                        format!(
                            "워밍업 → 안정화 → 시간 평균화까지 '{}' 격자에서 자동으로 완료합니다.",
                            project.domain.grid_preset.label(true)
                        )
                    } else {
                        format!(
                            "Automatically runs warmup, stabilization, and time-averaging on {} grid.",
                            project.domain.grid_preset.label(false)
                        )
                    })
                    .size(11.0)
                    .color(pal.text_muted),
                );
                ui.add_space(5.0);
                if ui
                    .add_sized(
                        [ui.available_width(), 32.0],
                        egui::Button::new(
                            RichText::new(if ko {
                                "🚀 원클릭 자동 해석 시작"
                            } else {
                                "🚀 Start 1-Click Auto-Solve"
                            })
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(pal.accent),
                    )
                    .clicked()
                {
                    actions.push(UiAction::StartAutoSolve);
                }
            }
        });
}

/// 1-Click Multi-Grid Warm-Start Upgrade (`Fast -> Standard -> Fine -> Ultra`) without resetting to zero.
fn draw_warm_start_widget(
    ui: &mut egui::Ui,
    pal: Palette,
    project: &Project,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let next_grid = match project.domain.grid_preset {
        GridPreset::Fast => Some(GridPreset::Standard),
        GridPreset::Standard => Some(GridPreset::Fine),
        GridPreset::Fine => Some(GridPreset::Ultra),
        GridPreset::Ultra | GridPreset::Custom => None,
    };
    let Some(next) = next_grid else {
        return;
    };
    if summary.steps < 10 {
        return;
    }

    Frame::NONE
        .fill(pal.safe.linear_multiply(0.11))
        .stroke(Stroke::new(1.0, pal.safe))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(if ko {
                    "⚡ 멀티그리드 이어하기 (Warm-Start)"
                } else {
                    "⚡ Multi-Grid Warm-Start Upgrade"
                })
                .strong()
                .size(12.0)
                .color(pal.safe),
            );
            ui.label(
                RichText::new(if ko {
                    "현재 유동장을 그대로 보간해 0부터 다시 계산하지 않고 다음 정밀 격자로 즉시 승격합니다."
                } else {
                    "Prolongates the current 3D flow field directly onto the next finer grid — 2–3× faster convergence."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new(
                        RichText::new(if ko {
                            format!("⚡ {} → {} 이어서 정밀화", project.domain.grid_preset.label(true), next.label(true))
                        } else {
                            format!("⚡ Refine {} → {} (Warm-Start)", project.domain.grid_preset.label(false), next.label(false))
                        })
                        .strong()
                        .color(Color32::WHITE),
                    )
                    .fill(pal.safe),
                )
                .clicked()
            {
                actions.push(UiAction::WarmStartRefine(next));
            }
        });
}

/// Plain-Language Verdict Card + Numerical Confidence Score Gauge (`0–100%`).
fn draw_confidence_verdict_card(
    ui: &mut egui::Ui,
    pal: Palette,
    summary: &SimulationSummary,
    ko: bool,
) {
    let v_col = verdict_color(summary.overall_verdict, pal);
    Frame::NONE
        .fill(v_col.linear_multiply(0.14))
        .stroke(Stroke::new(1.5, v_col))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("●  {}", summary.overall_verdict.label(ko)))
                        .strong()
                        .size(15.0)
                        .color(v_col),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let conf = summary.confidence_pct;
                    let c_col = if conf >= 80.0 {
                        pal.safe
                    } else if conf >= 55.0 {
                        pal.caution
                    } else {
                        pal.text_muted
                    };
                    Frame::NONE
                        .fill(c_col.linear_multiply(0.20))
                        .stroke(Stroke::new(1.0, c_col))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(if ko {
                                    format!("신뢰도 {:.0}%", conf)
                                } else {
                                    format!("Confidence {:.0}%", conf)
                                })
                                .strong()
                                .size(11.5)
                                .color(c_col),
                            );
                        });
                });
            });
            ui.add_space(3.0);
            ui.label(if ko {
                &summary.headline_ko
            } else {
                &summary.headline_en
            });
        });
}

/// 1-Click A/B Baseline Design Comparison Card showing live delta `%` badges between Baseline A and Current Design B.
fn draw_ab_compare_card(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let base_opt = state.baseline_a.clone();
    card(
        ui,
        pal,
        if ko { "⚖ 설계안 A/B 실시간 비교" } else { "⚖ A/B Design Comparison" },
        None,
        state,
        |ui, _| {
            if let Some(base) = base_opt {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if ko {
                            format!("기준안 A: {} ({})", base.label, base.grid_label)
                        } else {
                            format!("Baseline A: {} ({})", base.label, base.grid_label)
                        })
                        .size(11.0)
                        .color(pal.text_muted),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button(if ko { "지우기" } else { "Clear" }).clicked() {
                            actions.push(UiAction::ClearBaselineA);
                        }
                        if ui.small_button(if ko { "덮어쓰기" } else { "Update A" }).clicked() {
                            actions.push(UiAction::SaveBaselineA);
                        }
                    });
                });
                ui.add_space(4.0);
                egui::Grid::new("ab_compare_grid")
                    .num_columns(4)
                    .striped(true)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new(if ko { "지표" } else { "Metric" }).strong().size(11.0));
                        ui.label(RichText::new("A").strong().size(11.0));
                        ui.label(RichText::new("B").strong().size(11.0));
                        ui.label(RichText::new("Δ%").strong().size(11.0));
                        ui.end_row();

                        let mut cmp_row = |name: &str, a: f32, b: f32, lower_is_better: bool, prec: usize| {
                            ui.label(RichText::new(name).size(11.0).color(pal.text_muted));
                            ui.label(RichText::new(format!("{a:.prec$}")).monospace().size(11.0));
                            ui.label(RichText::new(format!("{b:.prec$}")).monospace().strong().size(11.0));
                            let pct = if a.abs() > 1e-4 {
                                (b - a) / a.abs() * 100.0
                            } else {
                                0.0
                            };
                            let improved = if lower_is_better { pct < -0.5 } else { pct > 0.5 };
                            let worse = if lower_is_better { pct > 0.5 } else { pct < -0.5 };
                            let col = if improved {
                                pal.safe
                            } else if worse {
                                pal.critical
                            } else {
                                pal.text_muted
                            };
                            ui.label(
                                RichText::new(format!("{pct:+.1}%"))
                                    .monospace()
                                    .strong()
                                    .size(11.0)
                                    .color(col),
                            );
                            ui.end_row();
                        };

                        cmp_row(if ko { "최대유속" } else { "Max |u|" }, base.max_speed_m_s, summary.max_velocity_m_s, false, 2);
                        cmp_row("ΔP (Pa)", base.pressure_drop_pa, summary.pressure_drop_pa, true, 1);
                        if base.drag_coeff_cd > 0.01 || summary.drag_coeff_cd > 0.01 {
                            cmp_row("Cd", base.drag_coeff_cd, summary.drag_coeff_cd, true, 3);
                        }
                        cmp_row(if ko { "정체%" } else { "Dead%" }, base.dead_zone_pct, summary.dead_zone_pct, true, 1);
                        if project.domain.species_enabled {
                            cmp_row("CO₂", base.mean_species_ppm, summary.mean_species_ppm, true, 0);
                        }
                        if project.domain.thermal_enabled {
                            cmp_row("T_max°C", base.max_temp_c, summary.max_temp_c, true, 1);
                        }
                        if base.fan_flow_cfm > 0.1 || summary.fan_flow_cfm > 0.1 {
                            cmp_row("CFM", base.fan_flow_cfm, summary.fan_flow_cfm, false, 1);
                        }
                    });
            } else {
                ui.label(
                    RichText::new(if ko {
                        "현재 해석 결과를 기준(A)으로 저장하면, 형상이나 속도를 바꾼 뒤 개선율(Δ%)을 즉시 비교할 수 있습니다."
                    } else {
                        "Snapshot this run as Baseline A to compare live Δ% improvements after editing geometry or flow speed."
                    })
                    .size(11.0)
                    .color(pal.text_muted),
                );
                ui.add_space(4.0);
                if ui
                    .button(if ko {
                        "📌 현재 결과를 기준안 A로 저장"
                    } else {
                        "📌 Save Current Run as Baseline A"
                    })
                    .clicked()
                {
                    actions.push(UiAction::SaveBaselineA);
                }
            }
        },
    );
}


