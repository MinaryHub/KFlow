//! Beginner-friendly 6-step pure 3D Fluid Dynamics (CFD) workflow UI + Expert controls + Floating 3D Viewport HUD.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use egui::{Align, Color32, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, Vec2};
use kflow_model::{
    altitude_density_factor, builtin_fan_datasheets, builtin_fluids, builtin_solids,
    builtin_thermal_presets, display_name, find_solid, help_topic, list_presets, parse_quantity, AblTerrain,
    FaceBoundary, FaceId, FlowDirection, FlowRateUnit, GridPreset, Language, PartRole, PartShape,
    PartThermal, Project, QuantityKind, SimulationGoal, SolverBackendPref, SolverPrecisionMode,
    TurbulenceModel, WarningSeverity,
};
use kflow_render::{OrbitCamera, PartShadeMode, SliceAxis, ViewportSettings};
use kflow_solver::{
    cd_realworld_hint, speed_realworld_hint, BottleneckKind, ColormapKind, DesignCandidateRow,
    FieldKind, GridStudyRow, LineRakePoint, PointProbe, ProbeHistoryPoint, ResidualPoint,
    SafetyVerdict, SimulationSummary, SweepParam, SweepRow, MAX_CASE_STEPS,
};
use kflow_updater::{InstallOutcome, ReleaseInfo, TargetPlatform, CURRENT_VERSION};

use crate::theme::Palette;
use crate::worker::RoiWatch;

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
    /// The focus refinement that follows the averaging.
    Refining,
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
            (Self::Refining, true) => "마무리: 관심 영역 정밀 해석 중…",
            (Self::Refining, false) => "Finishing: refining the region of interest…",
            (Self::Completed, true) => "✅ 자동 해석 완료!",
            (Self::Completed, false) => "✅ Auto-Solve Complete!",
        }
    }
}

/// What the app has to do after [`AutoSolveState::advance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoSolveEvent {
    None,
    /// The start-up transient is over: time averages start from here.
    StartAveraging,
    Finished,
}

/// Progress of the one-click solution.
///
/// Phases follow how often the flow has crossed the domain, not a fixed number of steps: until the
/// first crossing the outlet does not even know about the inflow.
#[derive(Clone, Debug)]
pub struct AutoSolveState {
    pub phase: AutoSolvePhase,
    start_steps: u64,
    start_crossings: f32,
    /// Crossings and steps when averaging started.
    averaging_from: (f32, u64),
    progress: f32,
}

impl AutoSolveState {
    /// Crossings after which an unsteady flow counts as developed even if it never converges.
    const DEVELOPED: f32 = 3.0;
    /// Crossings that the averages cover.
    const AVERAGED: f32 = 0.5;
    /// Averages also need a minimum number of samples.
    const MIN_SAMPLES: u32 = 12;

    pub fn new(summary: &SimulationSummary) -> Self {
        Self {
            phase: AutoSolvePhase::Warmup,
            start_steps: summary.steps,
            start_crossings: summary.flow_throughs,
            averaging_from: (0.0, 0),
            progress: 0.0,
        }
    }

    pub fn advance(&mut self, s: &SimulationSummary) -> AutoSolveEvent {
        let steps = s.steps.saturating_sub(self.start_steps);
        // A very slow or resting flow would never cross the domain
        let step_limit = 40 * s.grid_dims.into_iter().max().unwrap_or(1).max(16) as u64;
        let crossed = s.flow_throughs;
        let mut event = AutoSolveEvent::None;
        let target = match self.phase {
            AutoSolvePhase::Warmup => {
                let by_steps = 2.0 * steps as f32 / step_limit as f32;
                if (crossed >= 1.0 && s.steps >= 40) || by_steps >= 1.0 {
                    self.phase = AutoSolvePhase::Stabilizing;
                }
                0.4 * crossed.max(by_steps).min(1.0)
            }
            AutoSolvePhase::Stabilizing => {
                // Continuing a developed run still gets one more crossing to settle
                let goal = Self::DEVELOPED.max(self.start_crossings + 1.0);
                if s.converged || crossed >= goal || steps >= step_limit {
                    self.phase = AutoSolvePhase::TimeAveraging;
                    self.averaging_from = (crossed, s.steps);
                    event = AutoSolveEvent::StartAveraging;
                }
                0.4 + 0.35 * ((crossed - 1.0) / (goal - 1.0)).max(steps as f32 / step_limit as f32)
            }
            AutoSolvePhase::TimeAveraging => {
                let (from, from_step) = self.averaging_from;
                let covered = ((crossed - from) / Self::AVERAGED)
                    .max(5.0 * s.steps.saturating_sub(from_step) as f32 / step_limit as f32);
                if covered >= 1.0 && s.avg_samples >= Self::MIN_SAMPLES {
                    event = AutoSolveEvent::Finished;
                }
                0.75 + 0.25 * covered.min(1.0)
            }
            AutoSolvePhase::Refining | AutoSolvePhase::Completed => 1.0,
        };
        self.progress = self.progress.max(target.clamp(0.0, 1.0));
        event
    }

    pub fn progress(&self) -> f32 {
        if self.phase == AutoSolvePhase::Completed {
            1.0
        } else {
            self.progress.min(0.99)
        }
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
    pub summary: SimulationSummary,
}

impl BaselineSnapshot {
    pub fn capture(project: &Project, summary: &SimulationSummary, ko: bool) -> Self {
        Self {
            label: display_name(&project.name, ko).into_owned(),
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
            summary: summary.clone(),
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

    /// One-line description shown as a tooltip on the workflow stepper.
    pub fn description(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::ModelKreate, true) => "프리셋 선택, CAD/Kreate 모델 가져오기, 부품 추가",
            (Self::ModelKreate, false) => "Pick a preset, import CAD / Kreate models, add parts",
            (Self::FluidDomain, true) => "작동 유체, 고도, 계산 격자 해상도, GPU/CPU 백엔드",
            (Self::FluidDomain, false) => "Working fluid, altitude, grid resolution, GPU/CPU backend",
            (Self::BoundaryFlow, true) => "외곽 6면 경계조건, 팬·필터·배기구 등 부품 역할",
            (Self::BoundaryFlow, false) => "Outer boundary conditions and part roles (fans, filters, vents)",
            (Self::PhysicsSolver, true) => "LES 난류, VOF 자유표면, CO₂ 확산, 자동 수렴 정지",
            (Self::PhysicsSolver, false) => "LES turbulence, VOF free surface, CO₂ transport, auto-stop",
            (Self::RunMonitor, true) => "솔버 실행, 수렴 잔차, 질량 보존, 가상 유동 센서",
            (Self::RunMonitor, false) => "Run the solver, residuals, mass balance, virtual probes",
            (Self::ResultsReport, true) => "핵심 지표, 파라메트릭 스윕, GCI 격자 검증, 내보내기",
            (Self::ResultsReport, false) => "KPIs, parametric sweeps, GCI grid study, exports",
        }
    }
}

/// What to do with unsaved changes when the window closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitChoice {
    Save,
    Discard,
    Cancel,
}

pub enum UiAction {
    /// Answer to the unsaved-changes question
    ResolveExit(ExitChoice),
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
    ToggleAutoInstallUpdates(bool),
    DismissUpdateToast,
    OpenUpdateReleasePage(Option<String>),
    RelaunchUpdatedApp(PathBuf),
    InstallAndroidApk(PathBuf),
    ToggleMobileLayout,
    /// Step one recorded frame back (`-1`) or forward (`+1`); forward from live advances the solver.
    FrameStep(i32),
    /// Jump the replay cursor to a fractional recorded-frame index (pauses the solver).
    ReplaySeek(f32),
    /// Leave replay and return to the live solver state.
    ReplayLive,
    /// 1-Click Standalone Client-Ready HTML5 & Print-to-PDF Report with embedded 3D renders.
    ExportClientHtmlReport,
    /// Solves the surroundings of the parts again on a 2:1 or 4:1 finer grid.
    RunRoiFocusPass,
    CancelRoiFocusPass,
    /// 2-Click CAD Open Port Rim Cap Snapper (`is_inlet = true` -> SupplyFan, `false` -> ExhaustVent).
    SnapCadPort {
        port_index: usize,
        is_inlet: bool,
        flow_cmh: f32,
    },
    /// Background physics-guided Auto-Design Optimizer.
    RunAutoOptimizer,
    /// Apply ranked candidate design from `state.opt_results[idx]`.
    ApplyDesignCandidate(usize),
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
    /// A focus refinement is being computed.
    pub roi_watch: Option<Arc<RoiWatch>>,
    pub baseline_a: Option<BaselineSnapshot>,
    pub kreate_session_addr: String,
    pub kreate_session_key: String,
    pub kreate_session_active: bool,
    pub kreate_status: String,
    pub status_banner: String,
    /// The unsaved-changes question is on screen.
    pub confirm_exit: bool,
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
    pub opt_results: Vec<DesignCandidateRow>,
    pub show_bottleneck_pins: bool,
    pub cad_port_cmh: f32,
    pub last_roi_info: Option<String>,
    pub worker_busy: Option<&'static str>,
    pub worker_progress: Option<(usize, usize)>,
    pub update_status: UpdateUiStatus,
    pub update_modal_open: bool,
    pub auto_update_check: bool,
    pub auto_install_updates: bool,
    pub update_toast_dismissed: bool,
    pub update_last_checked_unix: u64,
    pub skipped_update_tag: Option<String>,
    pub mobile_force: bool,
    pub mobile_tab: MobileTab,
    pub mobile_sheet_expanded: bool,
    pub mobile_viz_open: bool,
    pub mobile_pan_mode: bool,
    pub mobile_menu_open: bool,
    pub mobile_view_cycle: usize,
    pub touch_theme_applied: bool,
    /// Animate streamline pulses & comet tracers (off = fully idle viewport when paused)
    pub animate_flow: bool,
    /// Subtle distance fog depth cue in the 3D viewport
    pub depth_fog: bool,
    /// Smoothed frame time (ms) for the status bar performance readout
    pub frame_ms: f32,
    /// Smoothed solver throughput (LBM steps / second)
    pub steps_per_sec: f32,
    /// Duration of the last static 3D geometry rebuild (ms)
    pub geom_build_ms: f32,
    /// Keyboard-shortcut reference window (F1)
    pub show_shortcuts: bool,
    /// Collapse the floating viewport visualization HUD to a single compact row
    /// The 3D view is too small for the full set of controls.
    pub small_viewport: bool,
    /// Viewport controls folded away; until the user decides, small windows fold them.
    pub hud_collapsed: Option<bool>,
    /// Playback speed (× of the standard viewing speed) for tracers, slice streaks and replay
    pub playback_speed: f32,
    /// Also scale the live solver stepping rate by the playback speed
    pub sync_solver_speed: bool,
    /// Physical seconds shown per real second at the current speed (slow-motion readout)
    pub realtime_factor: f32,
    /// Number of animated tracer particles currently drawn
    pub particle_count: usize,
    /// Recorded frames available for slow-motion replay
    pub replay_len: usize,
    /// Current replay cursor (fractional frame index); `None` = live
    pub replay_pos: Option<f32>,
    /// Solver step shown by the replay cursor
    pub replay_step: u64,
    /// First / last recorded solver step
    pub replay_range: (u64, u64),
}

impl UiState {
    /// `true` while Auto-Solve is stepping or refining.
    pub fn auto_solve_active(&self) -> bool {
        self.auto_solve
            .as_ref()
            .is_some_and(|a| !matches!(a.phase, AutoSolvePhase::Completed | AutoSolvePhase::Refining))
    }

    /// Switches between Korean and English; the last status message is in the old language, so it goes.
    pub fn toggle_language(&mut self) {
        self.lang = if self.lang.is_ko() { Language::En } else { Language::Ko };
        self.status_banner.clear();
    }

    /// Runs or pauses the solver; pausing also ends Auto-Solve.
    pub fn toggle_running(&mut self) {
        self.running = !self.running;
        if !self.running && self.auto_solve_active() {
            self.auto_solve = None;
        }
    }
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
            roi_watch: None,
            baseline_a: None,
            kreate_session_addr: "127.0.0.1:7878".into(),
            kreate_session_key: String::new(),
            kreate_session_active: false,
            kreate_status: String::new(),
            status_banner: String::new(),
            confirm_exit: false,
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
            sweep_steps: MAX_CASE_STEPS,
            sweep_results: Vec::new(),
            grid_steps: MAX_CASE_STEPS,
            grid_results: Vec::new(),
            opt_results: Vec::new(),
            show_bottleneck_pins: true,
            cad_port_cmh: 180.0,
            last_roi_info: None,
            worker_busy: None,
            worker_progress: None,
            update_status: UpdateUiStatus::Idle,
            update_modal_open: false,
            auto_update_check: true,
            auto_install_updates: true,
            update_toast_dismissed: false,
            update_last_checked_unix: 0,
            skipped_update_tag: None,
            mobile_force: cfg!(target_os = "android"),
            mobile_tab: MobileTab::View,
            mobile_sheet_expanded: false,
            mobile_viz_open: false,
            mobile_pan_mode: false,
            mobile_menu_open: false,
            mobile_view_cycle: 0,
            touch_theme_applied: cfg!(target_os = "android"),
            animate_flow: true,
            depth_fog: true,
            frame_ms: 0.0,
            steps_per_sec: 0.0,
            geom_build_ms: 0.0,
            show_shortcuts: false,
            hud_collapsed: None,
            small_viewport: false,
            playback_speed: crate::playback::DEFAULT_SPEED,
            sync_solver_speed: true,
            realtime_factor: 0.0,
            particle_count: 0,
            replay_len: 0,
            replay_pos: None,
            replay_step: 0,
            replay_range: (0, 0),
        }
    }
}

/// Granularity (physical pixels) of the offscreen viewport texture allocation.
pub const VIEWPORT_SIZE_BUCKET: u32 = 64;

/// Physical pixel size of the visible 3D viewport region for a logical `rect`.
pub fn viewport_pixel_size(rect: Rect, pixels_per_point: f32) -> (u32, u32) {
    let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };
    let w = (rect.width() * ppp).round();
    let h = (rect.height() * ppp).round();
    let clamp = |v: f32| if v.is_finite() { v.clamp(64.0, 8192.0) as u32 } else { 64 };
    (clamp(w), clamp(h))
}

/// Size-bucketed texture allocation that contains `px` (rounded up to 64 px steps), so that
/// interactive window resizes re-use GPU textures instead of reallocating every frame.
pub fn viewport_bucket_size(px: (u32, u32)) -> (u32, u32) {
    let b = VIEWPORT_SIZE_BUCKET;
    (px.0.max(b).div_ceil(b) * b, px.1.max(b).div_ceil(b) * b)
}

/// Paints the offscreen 3D viewport texture into `rect`, sampling only the live sub-region
/// of the size-bucketed texture so the image is never stretched (and picking/labels align).
fn paint_viewport_image(ui: &egui::Ui, rect: Rect, tex_id: egui::TextureId) {
    let px = viewport_pixel_size(rect, ui.ctx().pixels_per_point());
    let tex = viewport_bucket_size(px);
    let uv = Rect::from_min_max(
        egui::pos2(0.0, 0.0),
        egui::pos2(px.0 as f32 / tex.0 as f32, px.1 as f32 / tex.1 as f32),
    );
    ui.painter().image(tex_id, rect, uv, Color32::WHITE);
}

/// Compact human formatting for scalar field values (adaptive decimals, k/M suffixes).
pub fn fmt_value(v: f32, span: f32) -> String {
    if !v.is_finite() {
        return "–".into();
    }
    let a = v.abs();
    if a >= 1.0e6 {
        return format!("{:.2}M", v / 1.0e6);
    }
    if a >= 1.0e4 {
        return format!("{:.1}k", v / 1.0e3);
    }
    let span = span.abs().max(a * 1e-3).max(1e-9);
    let decimals = if span >= 100.0 {
        0
    } else if span >= 10.0 {
        1
    } else if span >= 1.0 {
        2
    } else if span >= 0.1 {
        3
    } else {
        4
    };
    format!("{v:.decimals$}")
}

/// Global keyboard shortcuts (ignored while a text field has keyboard focus).
fn handle_shortcuts(ui: &egui::Ui, state: &mut UiState, actions: &mut Vec<UiAction>) {
    use egui::{Key, KeyboardShortcut, Modifiers};
    let typing = ui.ctx().egui_wants_keyboard_input();
    let ctx = ui.ctx();
    let cmd = |k: Key| KeyboardShortcut::new(Modifiers::COMMAND, k);
    let cmd_shift = |k: Key| KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, k);

    // F1 / Escape work everywhere
    if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F1)) {
        state.show_shortcuts = !state.show_shortcuts;
    }
    if !typing && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
        if state.confirm_exit {
            actions.push(UiAction::ResolveExit(ExitChoice::Cancel));
        } else if state.show_shortcuts {
            state.show_shortcuts = false;
        } else if state.active_help.is_some() {
            state.active_help = None;
        } else if state.mobile_menu_open {
            state.mobile_menu_open = false;
        } else if state.probe_mode {
            state.probe_mode = false;
        }
    }
    if typing {
        // Leave Ctrl+Z / Ctrl+Y etc. to the focused text field's own undo stack
        return;
    }

    ctx.input_mut(|i| {
        if i.consume_shortcut(&cmd_shift(Key::Z)) || i.consume_shortcut(&cmd(Key::Y)) {
            if state.can_redo {
                actions.push(UiAction::Redo);
            }
        } else if i.consume_shortcut(&cmd(Key::Z)) && state.can_undo {
            actions.push(UiAction::Undo);
        }
        if i.consume_shortcut(&cmd(Key::O)) {
            actions.push(UiAction::OpenFileDialog);
        }
        if i.consume_shortcut(&cmd(Key::S)) {
            actions.push(UiAction::SaveProjectDialog);
        }
        if i.consume_shortcut(&cmd(Key::B)) {
            state.show_sidebar = !state.show_sidebar;
        }
        for (k, step) in [
            (Key::Num1, WizardStep::ModelKreate),
            (Key::Num2, WizardStep::FluidDomain),
            (Key::Num3, WizardStep::BoundaryFlow),
            (Key::Num4, WizardStep::PhysicsSolver),
            (Key::Num5, WizardStep::RunMonitor),
            (Key::Num6, WizardStep::ResultsReport),
        ] {
            if i.consume_shortcut(&cmd(k)) {
                state.step = step;
                state.show_sidebar = true;
            }
        }
        if i.consume_key(Modifiers::NONE, Key::Space) {
            state.toggle_running();
        }
        if i.consume_key(Modifiers::NONE, Key::N) {
            actions.push(UiAction::StepOnce(50));
        }
        if i.consume_key(Modifiers::NONE, Key::F) || i.consume_key(Modifiers::NONE, Key::Home) {
            actions.push(UiAction::FitCamera);
        }
        if i.consume_key(Modifiers::NONE, Key::P) {
            state.probe_mode = !state.probe_mode;
        }
        if i.consume_key(Modifiers::NONE, Key::A) {
            state.animate_flow = !state.animate_flow;
        }
        if i.consume_key(Modifiers::NONE, Key::H) {
            state.hud_collapsed = Some(!state.hud_collapsed.unwrap_or(state.small_viewport));
        }
        // Playback: [ / ] slower / faster, , / . frame back / forward, End = back to live
        if i.consume_key(Modifiers::NONE, Key::OpenBracket) {
            state.playback_speed = crate::playback::step_speed(state.playback_speed, false);
        }
        if i.consume_key(Modifiers::NONE, Key::CloseBracket) {
            state.playback_speed = crate::playback::step_speed(state.playback_speed, true);
        }
        if i.consume_key(Modifiers::NONE, Key::Comma) {
            actions.push(UiAction::FrameStep(-1));
        }
        if i.consume_key(Modifiers::NONE, Key::Period) {
            actions.push(UiAction::FrameStep(1));
        }
        if i.consume_key(Modifiers::NONE, Key::End) && state.replay_pos.is_some() {
            actions.push(UiAction::ReplayLive);
        }
        for (k, v) in [
            (Key::Num0, "iso"),
            (Key::Num1, "front"),
            (Key::Num3, "right"),
            (Key::Num7, "top"),
        ] {
            if i.consume_key(Modifiers::NONE, k) {
                actions.push(UiAction::StandardView(v));
            }
        }
    });
}

/// Keyboard shortcut reference window (F1).
/// Asks what to do with unsaved changes before the window closes.
fn draw_exit_modal(
    ctx: &egui::Context,
    pal: Palette,
    project: &Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
    total_w: f32,
) {
    let modal = egui::Modal::new(egui::Id::new("kflow_exit_modal")).show(ctx, |ui| {
        ui.set_width((total_w - 48.0).clamp(240.0, 400.0));
        ui.label(
            RichText::new(if ko {
                "저장하지 않은 변경 사항이 있습니다"
            } else {
                "You have unsaved changes"
            })
            .strong()
            .size(16.0),
        );
        ui.add_space(4.0);
        let name = display_name(&project.name, ko);
        ui.label(
            RichText::new(if ko {
                format!("닫기 전에 '{name}' 프로젝트를 저장할까요?")
            } else {
                format!("Save “{name}” before closing?")
            })
            .color(pal.text_muted),
        );
        ui.add_space(12.0);
        ui.horizontal_wrapped(|ui| {
            let size = Vec2::new(96.0, 32.0);
            let save = egui::Button::new(
                RichText::new(if ko { "저장" } else { "Save" }).strong().color(pal.on_accent),
            )
            .fill(pal.accent)
            .min_size(size);
            if ui.add(save).clicked() {
                actions.push(UiAction::ResolveExit(ExitChoice::Save));
            }
            let discard = egui::Button::new(
                RichText::new(if ko { "저장 안 함" } else { "Don't save" }).color(pal.critical),
            )
            .min_size(size);
            if ui.add(discard).clicked() {
                actions.push(UiAction::ResolveExit(ExitChoice::Discard));
            }
            let cancel = egui::Button::new(if ko { "취소" } else { "Cancel" }).min_size(size);
            if ui.add(cancel).clicked() {
                actions.push(UiAction::ResolveExit(ExitChoice::Cancel));
            }
        });
    });
    if modal.backdrop_response.clicked() {
        actions.push(UiAction::ResolveExit(ExitChoice::Cancel));
    }
}

fn draw_shortcuts_window(ctx: &egui::Context, pal: Palette, state: &mut UiState, ko: bool) {
    let mut open = state.show_shortcuts;
    let rows: &[(&str, &str, &str)] = &[
        ("Space", "해석 실행 / 일시정지 (재생 중이면 기록 재생)", "Run / pause (plays the recording while replaying)"),
        ("[ · ]", "재생 속도 느리게 · 빠르게", "Slower · faster playback"),
        (", · .", "한 프레임 뒤로 · 앞으로", "Frame back · forward"),
        ("End", "기록 재생 종료 → 실시간", "Leave replay → live"),
        ("N", "+50 스텝 진행", "Advance +50 steps"),
        ("F · Home", "카메라 자동 맞춤", "Fit camera to domain"),
        ("0 · 1 · 3 · 7", "ISO · 정면 · 측면 · 상면 시점", "ISO / front / right / top view"),
        ("P", "클릭 프로브 모드", "Click-to-probe mode"),
        ("A", "유동 애니메이션 켜기/끄기", "Toggle flow animation"),
        ("H", "뷰포트 HUD 접기/펼치기", "Collapse viewport HUD"),
        ("Ctrl+B", "사이드바 표시/숨기기", "Toggle sidebar"),
        ("Ctrl+1…6", "단계 1~6 바로 이동", "Jump to workflow step"),
        ("Ctrl+O · Ctrl+S", "파일 열기 · 저장", "Open · save project"),
        ("Ctrl+Z · Ctrl+Y", "실행 취소 · 다시 실행", "Undo · redo"),
        ("Esc", "프로브 모드/창 닫기", "Exit probe mode / close"),
        ("F1", "이 도움말", "This help"),
    ];
    let mouse: &[(&str, &str, &str)] = &[
        ("좌클릭 드래그 · Drag", "회전 (Orbit)", "Orbit"),
        ("우클릭/휠 드래그 · Shift", "이동 (Pan)", "Pan"),
        ("휠 · 핀치", "확대/축소", "Zoom"),
        ("더블클릭", "카메라 맞춤", "Fit camera"),
        ("클릭", "부품 선택 / 프로브", "Select part / probe"),
    ];
    egui::Window::new(if ko { "⌨ 단축키 · 조작법" } else { "⌨ Shortcuts & Controls" })
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            ui.set_min_width(340.0);
            let table = |ui: &mut egui::Ui, id: &str, rows: &[(&str, &str, &str)]| {
                egui::Grid::new(id)
                    .num_columns(2)
                    .spacing([18.0, 5.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for (key, lko, len) in rows {
                            key_chip(ui, pal, key);
                            ui.label(RichText::new(if ko { *lko } else { *len }).color(pal.text));
                            ui.end_row();
                        }
                    });
            };
            section_label(ui, pal, if ko { "키보드" } else { "Keyboard" });
            table(ui, "kbd_table", rows);
            ui.add_space(8.0);
            section_label(ui, pal, if ko { "마우스 · 터치" } else { "Mouse · Touch" });
            table(ui, "mouse_table", mouse);
        });
    state.show_shortcuts = open;
}

/// Small rounded "keycap" chip for shortcut hints.
fn key_chip(ui: &mut egui::Ui, pal: Palette, key: &str) {
    Frame::NONE
        .fill(pal.bg_elevated)
        .stroke(Stroke::new(1.0, pal.border_strong))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(key).monospace().size(11.0).color(pal.text));
        });
}

/// Uppercase-ish muted section caption used inside panels and windows.
fn section_label(ui: &mut egui::Ui, pal: Palette, text: &str) {
    ui.label(RichText::new(text).size(11.0).strong().color(pal.text_faint));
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

    // Global keyboard shortcuts (skipped while typing into a text field)
    handle_shortcuts(ui, state, actions);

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

    if state.show_shortcuts {
        draw_shortcuts_window(ui.ctx(), pal, state, ko);
    }

    // Optional Auto-Update Modal & Non-Blocking Toast Banner
    if state.update_modal_open {
        draw_update_modal(ui.ctx(), pal, state, actions, ko, total_w);
    } else if !state.update_toast_dismissed {
        draw_update_toast(ui.ctx(), pal, state, actions, ko, total_w, is_mobile);
    }

    // Optional Goal-Based 3-Question CAD Auto-Setup Wizard Modal
    if state.goal_wizard_open {
        draw_goal_wizard_modal(ui.ctx(), pal, state, actions, ko, total_w);
    }

    if state.confirm_exit {
        draw_exit_modal(ui.ctx(), pal, project, actions, ko, total_w);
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
    let avail_w = ui.max_rect().width();
    // Below ~1460 logical px the ribbon drops secondary text labels and keeps icons + tooltips
    let compact = avail_w < 1460.0;

    // 1. Top Command Ribbon
    egui::Panel::top("kflow_top_bar")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin::symmetric(12, 7))
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Sidebar toggle + brand + clickable version badge
                if toolbar_icon(
                    ui,
                    pal,
                    "☰",
                    state.show_sidebar,
                    &tip(ko, "작업 단계 사이드바 표시/숨기기", "Toggle workflow sidebar", "Ctrl+B"),
                )
                .clicked()
                {
                    state.show_sidebar = !state.show_sidebar;
                }
                ui.label(RichText::new("KFlow").strong().size(17.0).color(pal.accent));
                if avail_w >= 1240.0 {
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
                }
                toolbar_divider(ui, pal);

                // Easy Mode ↔ Pro Mode Segmented Pill
                let easy_btn = egui::Button::new(
                    RichText::new(if ko { "✨ 간편" } else { "✨ Easy" })
                        .size(11.5)
                        .strong()
                        .color(if state.easy_mode { pal.on_accent } else { pal.text_muted }),
                )
                .fill(if state.easy_mode { pal.accent } else { pal.bg_elevated })
                .corner_radius(CornerRadius::same(10))
                .min_size(Vec2::new(56.0, 26.0));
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
                        .color(if !state.easy_mode { pal.on_accent } else { pal.text_muted }),
                )
                .fill(if !state.easy_mode { pal.accent } else { pal.bg_elevated })
                .corner_radius(CornerRadius::same(10))
                .min_size(Vec2::new(62.0, 26.0));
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
                toolbar_divider(ui, pal);

                // Primary run control
                let (run_txt, run_fill) = if state.running {
                    (if ko { "⏸ 일시정지" } else { "⏸ Pause" }, pal.caution)
                } else {
                    (if ko { "▶ 해석 실행" } else { "▶ Run" }, pal.accent)
                };
                let run_btn = egui::Button::new(
                    RichText::new(run_txt).strong().color(pal.on_accent),
                )
                .fill(run_fill)
                .min_size(Vec2::new(if compact { 74.0 } else { 96.0 }, 26.0));
                if ui
                    .add(run_btn)
                    .on_hover_text(tip(ko, "실시간 3D 유동 해석 실행/일시정지", "Run / pause live solver", "Space"))
                    .clicked()
                {
                    state.toggle_running();
                }
                if toolbar_button(
                    ui,
                    pal,
                    "🎯",
                    if ko { "자동 설정" } else { "Auto" },
                    compact,
                    if ko {
                        "3가지 질문으로 유동 방향·속도·물성·격자를 자동 설정합니다"
                    } else {
                        "3-question Goal-Based CAD Auto-Setup Wizard"
                    },
                )
                .clicked()
                {
                    state.goal_wizard_open = true;
                }
                if !state.easy_mode
                    && toolbar_button(
                        ui,
                        pal,
                        "⏭",
                        "+50",
                        compact,
                        &tip(ko, "50 스텝 진행", "Advance 50 steps", "N"),
                    )
                    .clicked()
                {
                    actions.push(UiAction::StepOnce(50));
                }
                if toolbar_button(ui, pal, "↺", if ko { "초기화" } else { "Reset" }, compact,
                    &tip(ko, "유동장을 초기 상태로 재설정", "Reset flow field to initial state", "")).clicked()
                {
                    actions.push(UiAction::ResetSolver);
                }
                toolbar_divider(ui, pal);
                if ui
                    .add_enabled(state.can_undo, egui::Button::new("↩").min_size(Vec2::new(28.0, 26.0)))
                    .on_hover_text(tip(ko, "실행 취소", "Undo", "Ctrl+Z"))
                    .clicked()
                {
                    actions.push(UiAction::Undo);
                }
                if ui
                    .add_enabled(state.can_redo, egui::Button::new("↪").min_size(Vec2::new(28.0, 26.0)))
                    .on_hover_text(tip(ko, "다시 실행", "Redo", "Ctrl+Y"))
                    .clicked()
                {
                    actions.push(UiAction::Redo);
                }
                toolbar_divider(ui, pal);

                // Quick Preset Picker
                let width = (avail_w - 945.0).clamp(130.0, 260.0);
                ui.scope(|ui| {
                    ui.set_max_width(width + 24.0);
                    egui::ComboBox::from_id_salt("top_preset")
                        .selected_text(
                            RichText::new(format!("📦 {}", display_name(&project.name, ko))).color(pal.text),
                        )
                        .width(width)
                        .truncate()
                        .show_ui(ui, |ui| {
                            for p in list_presets() {
                                let title = if ko { p.title_ko } else { p.title_en };
                                let sub = if ko { p.subtitle_ko } else { p.subtitle_en };
                                let selected = project.preset_id.as_deref() == Some(p.id);
                                if ui
                                    .selectable_label(selected, title)
                                    .on_hover_text(sub)
                                    .clicked()
                                {
                                    actions.push(UiAction::LoadPreset(p.id.to_string()));
                                }
                            }
                        })
                        .response
                        .on_hover_text(if ko { "원클릭 예제 프리셋" } else { "1-click starter presets" });
                });

                if toolbar_button(ui, pal, "📂", if ko { "열기" } else { "Open" }, compact,
                    &tip(ko, ".kflow · .kreate · CAD 파일 열기 (드래그&드롭 지원)", "Open .kflow / .kreate / CAD (drag & drop supported)", "Ctrl+O")).clicked()
                {
                    actions.push(UiAction::OpenFileDialog);
                }
                if toolbar_button(ui, pal, "💾", if ko { "저장" } else { "Save" }, compact,
                    &tip(ko, "체크포인트(.kflow) 저장", "Save .kflow checkpoint", "Ctrl+S")).clicked()
                {
                    actions.push(UiAction::SaveProjectDialog);
                }
                if toolbar_button(ui, pal, "🔗", "Kreate", compact,
                    &tip(ko, "실행 중인 Kreate의 3D 모델을 즉시 불러옵니다", "Pull live 3D geometry from running Kreate", "")).clicked()
                {
                    actions.push(UiAction::KreateImportLive {
                        selected_only: false,
                    });
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if toolbar_icon(ui, pal, if state.dark { "☀" } else { "🌙" }, false,
                        if ko { "라이트 / 다크 테마 전환" } else { "Toggle light / dark theme" }).clicked()
                    {
                        actions.push(UiAction::ToggleTheme);
                    }
                    if toolbar_icon(ui, pal, "⌨", state.show_shortcuts,
                        &tip(ko, "단축키 · 조작법", "Shortcuts & controls", "F1")).clicked()
                    {
                        state.show_shortcuts = !state.show_shortcuts;
                    }
                    if toolbar_icon(ui, pal, "📱", false,
                        if ko { "모바일 · 터치 UI 모드로 전환" } else { "Switch to mobile / touch UI" }).clicked()
                    {
                        actions.push(UiAction::ToggleMobileLayout);
                    }
                    if ui
                        .add(egui::Button::new(RichText::new(if ko { "EN" } else { "한" }).size(12.0))
                            .min_size(Vec2::new(30.0, 26.0)))
                        .on_hover_text(if ko { "Switch to English" } else { "한국어로 전환" })
                        .clicked()
                    {
                        state.toggle_language();
                    }
                    // Manual Check-for-Updates Button
                    if toolbar_icon(
                        ui,
                        pal,
                        "🔄",
                        false,
                        &if ko {
                            format!("업데이트 확인 (현재 v{CURRENT_VERSION})")
                        } else {
                            format!("Check for updates (v{CURRENT_VERSION})")
                        },
                    )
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
                    let full_txt = format!(
                        "● {} · {:.1} m/s",
                        summary.overall_verdict.label(ko),
                        summary.max_velocity_m_s
                    );
                    let font = egui::FontId::proportional(12.0);
                    let full_w = ui.painter().layout_no_wrap(full_txt.clone(), font, v_col).size().x + 24.0;
                    // Never let the pill draw over the left-hand ribbon buttons
                    let pill_txt = if ui.available_width() >= full_w {
                        full_txt
                    } else if ui.available_width() >= 86.0 {
                        format!("● {:.1} m/s", summary.max_velocity_m_s)
                    } else {
                        "●".to_string()
                    };
                    Frame::NONE
                        .fill(pal.tint(v_col))
                        .stroke(Stroke::new(1.0, v_col.gamma_multiply(0.8)))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(pill_txt)
                                .size(12.0)
                                .strong()
                                .color(v_col),
                            );
                        })
                        .response
                        .on_hover_text(if ko { &summary.headline_ko } else { &summary.headline_en });
                });
            });
        });

    // 2. Bottom Status Bar
    draw_status_bar(ui, pal, state, summary, ko);

    // 3. Left Guided Sidebar (3-Step Easy Mode OR 6-Step Pro Mode; Ctrl+B toggles)
    if state.show_sidebar {
        egui::Panel::left("kflow_wizard_panel")
            .resizable(true)
            .default_size(360.0)
            .min_size(290.0)
            .max_size(520.0)
            .frame(
                Frame::NONE
                    .fill(pal.bg_panel)
                    .inner_margin(Margin::same(10))
                    .stroke(Stroke::new(1.0, pal.border)),
            )
            .show(ui, |ui| {
                if state.easy_mode {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let width = (ui.available_width() - 8.0) / 3.0;
                        for step in EasyStep::ALL {
                            let active = state.easy_step == step;
                            let btn = egui::Button::new(
                                RichText::new(step.label(ko))
                                    .size(12.5)
                                    .strong()
                                    .color(if active { pal.on_accent } else { pal.text }),
                            )
                            .fill(if active { pal.accent } else { pal.bg_card });
                            if ui.add_sized([width, 30.0], btn).clicked() {
                                state.easy_step = step;
                            }
                        }
                    });
                    ui.add_space(6.0);
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            draw_easy_sidebar(ui, pal, state, project, view, summary, actions, ko);
                            ui.add_space(8.0);
                        });
                } else {
                    draw_wizard_stepper(ui, pal, state, ko);
                    ui.add_space(6.0);

                    // Footer with previous / next navigation stays pinned to the bottom
                    egui::Panel::bottom("kflow_wizard_footer")
                        .frame(Frame::NONE.inner_margin(Margin {
                            left: 0,
                            right: 0,
                            top: 6,
                            bottom: 0,
                        }))
                        .show_separator_line(true)
                        .show(ui, |ui| {
                            draw_wizard_footer(ui, pal, state, ko);
                        });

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
                            ui.add_space(8.0);
                        });
                }
            });
    }

    // 4. Central 3D Interactive Viewport + Floating HUD + Colorbar + Probe Card
    let mut viewport_rect = Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(640.0, 480.0));
    egui::CentralPanel::default()
        .frame(Frame::NONE)
        .show(ui, |ui| {
            // Docked playback / slow-motion timeline bar under the viewport
            egui::Panel::bottom("kflow_playback_bar")
                .frame(
                    Frame::NONE
                        .fill(pal.bg_panel)
                        .inner_margin(Margin::symmetric(10, 5))
                        .stroke(Stroke::new(1.0, pal.border)),
                )
                .show(ui, |ui| {
                    draw_playback_bar(ui, pal, state, summary, actions, ko);
                });

            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
            viewport_rect = rect;

            paint_viewport_image(ui, rect, viewport_tex_id);

            draw_viewport_3d_labels(ui, pal, rect, state, view, camera, summary);
            handle_viewport_gestures(ui, rect, &resp, state, camera, actions, false);

            draw_viewport_hud(ui, pal, rect, state, view, actions, ko);
            draw_orientation_gizmo(ui, pal, rect, camera, actions, ko);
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
                    .selected_text(format!("📦 {}", short_mobile_title(&display_name(&project.name, ko))))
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
                        RichText::new("≡")
                            .strong()
                            .size(18.0)
                            .color(if state.mobile_menu_open {
                                pal.on_accent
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
                                .color(pal.on_accent),
                        )
                        .fill(pal.caution)
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(42.0, 36.0))
                    } else {
                        egui::Button::new(
                            RichText::new("▶")
                                .strong()
                                .size(15.5)
                                .color(pal.on_accent),
                        )
                        .fill(pal.accent)
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(42.0, 36.0))
                    };
                    if ui.add(run_btn).clicked() {
                        state.toggle_running();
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
                        pal.accent.gamma_multiply(0.20)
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
                        Stroke::new(1.0, pal.accent.gamma_multiply(0.55))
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
                    pal.text_muted.gamma_multiply(0.55)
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
                                        .color(if sel { pal.on_accent } else { pal.text }),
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
                                        .color(if sel { pal.on_accent } else { pal.text }),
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
                        let close_btn = egui::Button::new(RichText::new("✖").size(13.0))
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

            paint_viewport_image(ui, rect, viewport_tex_id);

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
                    draw_mobile_toast(ui, pal, rect, state);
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
            let pill_lbl = format!("⬆ {}", rel.tag_name);
            let btn = egui::Button::new(
                RichText::new(pill_lbl)
                    .size(11.5)
                    .strong()
                    .color(pal.on_accent),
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
                .map(|t| format!("{}%", (downloaded.saturating_mul(100) / t).min(100)))
                .unwrap_or_else(|| "…".into());
            let btn = egui::Button::new(
                RichText::new(format!("⬇ {pct}"))
                    .size(11.5)
                    .strong()
                    .color(pal.on_accent),
            )
            .fill(pal.accent)
            .corner_radius(CornerRadius::same(12));
            if ui.add(btn).clicked() {
                state.update_modal_open = true;
            }
        }
        UpdateUiStatus::Installed { outcome, .. } => {
            let lbl = match outcome {
                InstallOutcome::ApkDownloaded { .. } => {
                    if ko { "📲 설치" } else { "📲 Install" }
                }
                _ => {
                    if ko { "🔄 재시작" } else { "🔄 Restart" }
                }
            };
            let btn = egui::Button::new(
                RichText::new(lbl)
                    .size(11.5)
                    .strong()
                    .color(pal.on_accent),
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

/// Playback transport, slow-motion speed control and replay timeline.
fn draw_playback_bar(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    use crate::playback::{fmt_realtime, fmt_speed, SPEED_MAX, SPEED_MIN, SPEED_PRESETS};
    let w = ui.available_width();
    // Preset chips need ~250 px; the physical slow-motion readout moves into a tooltip first
    let compact = w < 860.0;
    let show_realtime = w >= 1120.0;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let replaying = state.replay_pos.is_some();
        let can_back = state.replay_len >= 2 && state.replay_pos.is_none_or(|p| p > 0.01);
        if ui
            .add_enabled(can_back, egui::Button::new("⏮").min_size(Vec2::new(28.0, 24.0)))
            .on_hover_text(tip(ko, "한 프레임 뒤로 (기록 재생)", "Step one recorded frame back", ","))
            .clicked()
        {
            actions.push(UiAction::FrameStep(-1));
        }
        let (play_txt, play_fill) = if state.running {
            ("⏸", pal.caution)
        } else {
            ("▶", pal.accent)
        };
        if ui
            .add(
                egui::Button::new(RichText::new(play_txt).strong().color(pal.on_accent))
                    .fill(play_fill)
                    .min_size(Vec2::new(34.0, 24.0)),
            )
            .on_hover_text(tip(
                ko,
                if replaying { "기록 재생 / 일시정지" } else { "해석 실행 / 일시정지" },
                if replaying { "Play / pause recording" } else { "Run / pause solver" },
                "Space",
            ))
            .clicked()
        {
            state.toggle_running();
        }
        if ui
            .add(egui::Button::new("⏭").min_size(Vec2::new(28.0, 24.0)))
            .on_hover_text(tip(
                ko,
                "한 프레임 앞으로 (실시간이면 솔버를 한 프레임만큼 진행)",
                "Step one frame forward (advances the solver when live)",
                ".",
            ))
            .clicked()
        {
            actions.push(UiAction::FrameStep(1));
        }
        let anim_lbl = if state.animate_flow { "🌊" } else { "⏹" };
        if ui
            .add(
                egui::Button::new(anim_lbl)
                    .selected(state.animate_flow)
                    .min_size(Vec2::new(28.0, 24.0)),
            )
            .on_hover_text(tip(
                ko,
                "입자·유선 애니메이션 켜기/끄기 (해석과 무관)",
                "Tracer & streamline animation on/off (independent of the solver)",
                "A",
            ))
            .clicked()
        {
            state.animate_flow = !state.animate_flow;
        }
        toolbar_divider(ui, pal);

        // Speed
        ui.label(RichText::new(if ko { "속도" } else { "Speed" }).size(11.5).color(pal.text_muted));
        if !compact {
            for p in SPEED_PRESETS {
                let sel = (state.playback_speed - p).abs() < 1e-3;
                if ui
                    .add(egui::Button::new(RichText::new(fmt_speed(p)).size(11.0)).selected(sel))
                    .clicked()
                {
                    state.playback_speed = p;
                }
            }
        }
        let prev_sw = ui.spacing().slider_width;
        ui.spacing_mut().slider_width = if compact { 70.0 } else { 86.0 };
        ui.add(
            egui::Slider::new(&mut state.playback_speed, SPEED_MIN..=SPEED_MAX)
                .logarithmic(true)
                .show_value(false),
        )
        .on_hover_text(tip(ko, "재생 속도 (연속 조절)", "Playback speed (continuous)", "[ / ]"));
        ui.spacing_mut().slider_width = prev_sw;
        let realtime_tip = if ko {
            format!(
                "{} — 입자·흐름결은 실제 물리 속도에 비례해 움직입니다",
                fmt_realtime(state.realtime_factor, ko)
            )
        } else {
            format!(
                "{} — tracers & slice streaks move proportionally to the physical velocity",
                fmt_realtime(state.realtime_factor, ko)
            )
        };
        ui.label(
            RichText::new(fmt_speed(state.playback_speed))
                .monospace()
                .strong()
                .size(11.5)
                .color(pal.accent),
        )
        .on_hover_text(&realtime_tip);
        if show_realtime {
            ui.label(
                RichText::new(fmt_realtime(state.realtime_factor, ko))
                    .size(11.0)
                    .color(pal.text_faint),
            )
            .on_hover_text(if ko {
                "입자·흐름결은 실제 물리 속도에 비례해 움직이며, 이 값만큼 느리게 보여집니다"
            } else {
                "Tracers & slice streaks move proportionally to the physical velocity, slowed by this factor"
            });
        }
        ui.checkbox(
            &mut state.sync_solver_speed,
            RichText::new(if ko { "솔버 연동" } else { "Sync solver" }).size(11.5),
        )
        .on_hover_text(if ko {
            "켜면 해석(유동 발달·자유수면) 진행 속도도 재생 속도에 맞춰 느려집니다"
        } else {
            "Also slow down the live solver (flow development, free surface) with the playback speed"
        });
        toolbar_divider(ui, pal);

        // Timeline / replay scrubber
        let len = state.replay_len;
        let live_btn = egui::Button::new(
            RichText::new(if replaying { "LIVE" } else { "● LIVE" })
                .size(11.0)
                .strong()
                .color(if replaying { pal.text_muted } else { pal.on_accent }),
        )
        .fill(if replaying { pal.bg_elevated } else { pal.critical });
        let label_w = 128.0;
        let live_w = 52.0;
        let scrub_w = (ui.available_width() - label_w - live_w - 16.0).max(60.0);
        if len >= 2 {
            let max = (len - 1) as f32;
            let mut pos = state.replay_pos.unwrap_or(max);
            let prev_sw = ui.spacing().slider_width;
            ui.spacing_mut().slider_width = scrub_w;
            let r = ui
                .add(egui::Slider::new(&mut pos, 0.0..=max).show_value(false))
                .on_hover_text(if ko {
                    "기록된 프레임 타임라인 — 드래그하면 일시정지 후 해당 시점을 보여줍니다"
                } else {
                    "Recorded-frame timeline — drag to pause and inspect any moment"
                });
            ui.spacing_mut().slider_width = prev_sw;
            if r.changed() {
                actions.push(UiAction::ReplaySeek(pos));
            }
        } else {
            ui.add_sized(
                [scrub_w, 18.0],
                egui::Label::new(
                    RichText::new(if ko { "타임라인 기록 중…" } else { "Recording timeline…" })
                        .size(11.0)
                        .color(pal.text_faint),
                ),
            );
        }
        if ui
            .add(live_btn)
            .on_hover_text(tip(ko, "실시간 해석 화면으로 복귀", "Back to the live solver", "End"))
            .clicked()
            && replaying
        {
            actions.push(UiAction::ReplayLive);
        }
        let step_txt = if replaying {
            format!("{} / {}", state.replay_step, summary.steps)
        } else {
            format!("Step {}", summary.steps)
        };
        ui.label(
            RichText::new(step_txt)
                .monospace()
                .size(11.0)
                .color(if replaying { pal.caution } else { pal.text_muted }),
        )
        .on_hover_text(if ko {
            format!(
                "기록 범위: Step {} – {} ({}프레임)",
                state.replay_range.0, state.replay_range.1, len
            )
        } else {
            format!(
                "Recorded range: step {} – {} ({len} frames)",
                state.replay_range.0, state.replay_range.1
            )
        });
    });
}

/// Small painted disclosure triangle (font-independent, so it never renders as a tofu box).
fn chevron_toggle(ui: &mut egui::Ui, open: bool, color: Color32, hover: Color32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(14.0, 18.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let c = rect.center();
        let s = 4.0;
        let pts = if open {
            vec![
                c + Vec2::new(-s, -s * 0.5),
                c + Vec2::new(s, -s * 0.5),
                c + Vec2::new(0.0, s * 0.75),
            ]
        } else {
            vec![
                c + Vec2::new(-s * 0.5, -s),
                c + Vec2::new(s * 0.75, 0.0),
                c + Vec2::new(-s * 0.5, s),
            ]
        };
        let col = if resp.hovered() { hover } else { color };
        ui.painter().add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Moves a label to the free spot nearest to where it wants to be: up and down first, then to the
/// sides. Without a free spot it stays put, inside `bounds`.
fn place_label(pill: Rect, placed: &mut Vec<Rect>, bounds: Rect) -> Rect {
    let area = bounds.shrink(3.0);
    let keep_inside = |r: Rect| {
        let dx = (area.left() - r.left()).max(0.0) - (r.right() - area.right()).max(0.0);
        let dy = (area.top() - r.top()).max(0.0) - (r.bottom() - area.bottom()).max(0.0);
        r.translate(Vec2::new(dx, dy))
    };
    let step = pill.height() + 4.0;
    let side = pill.width() * 0.5 + 12.0;
    let spot = [0.0, -side, side]
        .into_iter()
        .flat_map(|dx| {
            (0..15).map(move |i| {
                let k = ((i + 1) / 2) as f32;
                Vec2::new(dx, if i % 2 == 1 { -k * step } else { k * step })
            })
        })
        .map(|offset| keep_inside(pill.translate(offset)))
        .find(|r| !placed.iter().any(|p| p.expand(2.0).intersects(*r)))
        .unwrap_or_else(|| keep_inside(pill));
    placed.push(spot);
    spot
}

/// Shortest line from an anchor to its label, or none when the label sits right at it.
fn label_leader(anchor: egui::Pos2, pill: Rect, stroke: Stroke) -> Option<egui::Shape> {
    let end = pill.clamp(anchor);
    (end.distance(anchor) > 10.0).then(|| egui::Shape::line_segment([anchor, end], stroke))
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
    let ko = state.lang.is_ko();
    // Lines and markers are drawn below every label, whichever label they belong to
    let line_layer = painter.add(egui::Shape::Noop);
    let mut lines = Vec::new();
    // Labels keep clear of the floating panels
    let mut placed: Vec<Rect> = [
        "kflow_vp_hud",
        "kflow_orient_gizmo",
        "kflow_colorbar",
        "kflow_probe_hud",
        "kflow_mobile_telemetry",
        "kflow_mobile_rail",
        "kflow_mobile_toast",
        "kflow_mobile_viz_sheet",
    ]
        .into_iter()
        .filter_map(|id| ui.ctx().memory(|m| m.area_rect(egui::Id::new(id))))
        .collect();
    // Peak label is placed first so probe pills move out of its way (it is the more transient one)
    if view.show_peak {
        if let Some(hp) = state.peak_pos {
            if let Some(uv) = camera.project_to_uv(hp, aspect) {
                let px = rect.left() + uv[0] * rect.width();
                let py = rect.top() + uv[1] * rect.height() - 20.0;
                let text = format!(
                    "{} {:.2} {}",
                    if ko { "최댓값" } else { "Peak" },
                    state.peak_value,
                    view.field.unit()
                );
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::proportional(11.5),
                    Color32::WHITE,
                );
                let pad = Vec2::new(6.0, 3.0);
                let pill = Rect::from_center_size(egui::pos2(px, py), galley.size() + pad * 2.0);
                let pill = place_label(pill, &mut placed, rect);
                let anchor = egui::pos2(px, py + 20.0);
                lines.extend(label_leader(anchor, pill, Stroke::new(1.0, Color32::from_rgb(96, 214, 255))));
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
    if view.show_probes && !summary.probe_readings.is_empty() {
        for (idx, pr) in summary.probe_readings.iter().enumerate() {
            if let Some(uv) = camera.project_to_uv(pr.probe.position, aspect) {
                let px = rect.left() + uv[0] * rect.width();
                let py = rect.top() + uv[1] * rect.height() - 18.0;
                let name = display_name(&pr.name, ko);
                let text = format!(
                    "{name} · {:.2} m/s · {:.1} Pa",
                    pr.probe.speed, pr.probe.pressure_pa
                );
                let galley = painter.layout_no_wrap(
                    text,
                    egui::FontId::proportional(11.5),
                    pal.text,
                );
                let pad = Vec2::new(7.0, 3.0);
                let anchor = egui::pos2(px, py + 18.0);
                let pill = Rect::from_center_size(egui::pos2(px, py), galley.size() + pad * 2.0);
                let pill = place_label(pill, &mut placed, rect);
                lines.extend(label_leader(anchor, pill, Stroke::new(1.0, pal.accent.gamma_multiply(0.7))));
                if pr.dominant_freq_hz > 0.0 {
                    ui.interact(pill, egui::Id::new(("kflow_probe_pill", idx)), Sense::hover())
                        .on_hover_text(format!(
                            "{name}\n{}: {:.1} Hz · St = {:.3}",
                            if ko { "주 진동수" } else { "Dominant frequency" },
                            pr.dominant_freq_hz,
                            pr.strouhal_number
                        ));
                }
                painter.rect_filled(pill.translate(Vec2::new(0.0, 1.5)), CornerRadius::same(6), pal.shadow);
                painter.rect_filled(pill, CornerRadius::same(6), pal.hud_fill);
                painter.rect_stroke(
                    pill,
                    CornerRadius::same(6),
                    Stroke::new(1.0, pal.accent),
                    egui::StrokeKind::Outside,
                );
                painter.galley(pill.min + pad, galley, pal.text);
            }
        }
    }

    // Top-3 3D Bottleneck Diagnostic Pins (red / amber) with leader lines & actionable engineering hover tooltips
    // (only once the flow has crossed the domain: before that they mark the start-up transient)
    if state.show_bottleneck_pins && summary.flow_throughs >= 1.0 && !summary.bottlenecks.is_empty() {
        for (idx, pin) in summary.bottlenecks.iter().enumerate() {
            if let Some(uv) = camera.project_to_uv(pin.position, aspect) {
                let px = rect.left() + uv[0] * rect.width();
                let py = rect.top() + uv[1] * rect.height();
                let anchor = egui::pos2(px, py);
                let is_red = matches!(
                    pin.kind,
                    BottleneckKind::PressureLossCore | BottleneckKind::ThermalHotspot
                );
                let border_col = if is_red { pal.critical } else { pal.caution };
                let bg_col = if is_red {
                    Color32::from_rgba_unmultiplied(125, 22, 28, 232)
                } else {
                    Color32::from_rgba_unmultiplied(120, 58, 12, 230)
                };

                let title = if ko { &pin.title_ko } else { &pin.title_en };
                let short_txt = format!("#{} {}", idx + 1, title);
                let galley = painter.layout_no_wrap(
                    short_txt,
                    egui::FontId::proportional(11.5),
                    Color32::WHITE,
                );
                let pad = Vec2::new(7.0, 3.5);
                let pill0 = Rect::from_center_size(
                    egui::pos2(px, py - 24.0),
                    galley.size() + pad * 2.0,
                );
                let pill = place_label(pill0, &mut placed, rect);
                lines.extend(label_leader(anchor, pill, Stroke::new(1.2, border_col)));
                lines.push(egui::Shape::circle_filled(anchor, 4.5, border_col));
                lines.push(egui::Shape::circle_stroke(anchor, 6.5, Stroke::new(1.2, Color32::WHITE)));
                painter.rect_filled(
                    pill.translate(Vec2::new(0.0, 1.5)),
                    CornerRadius::same(7),
                    pal.shadow,
                );
                painter.rect_filled(pill, CornerRadius::same(7), bg_col);
                painter.rect_stroke(
                    pill,
                    CornerRadius::same(7),
                    Stroke::new(1.2, border_col),
                    egui::StrokeKind::Outside,
                );
                painter.galley(pill.min + pad, galley, Color32::WHITE);

                let tip_txt = format!(
                    "{} — {}\nXYZ = ({:.3}, {:.3}, {:.3}) m\n💡 {}",
                    pin.kind.badge(ko),
                    title,
                    pin.position[0],
                    pin.position[1],
                    pin.position[2],
                    if ko { &pin.fix_ko } else { &pin.fix_en }
                );
                ui.interact(
                    pill,
                    egui::Id::new(("kflow_bneck_pin", idx)),
                    Sense::hover(),
                )
                .on_hover_text(tip_txt);
            }
        }
    }
    painter.set(line_layer, egui::Shape::Vec(lines));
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
                .fill(pal.hud_fill)
                .stroke(Stroke::new(1.0, v_col.gamma_multiply(0.75)))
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
) {
    // A message shows for a few seconds and then gives the view back
    const SHOWN_FOR: f64 = 7.0;
    let id = egui::Id::new("kflow_mobile_toast");
    let now = ui.input(|i| i.time);
    let since = ui.data_mut(|d| {
        let shown = d.get_temp_mut_or_insert_with(id, || (String::new(), now));
        if shown.0 != state.status_banner {
            *shown = (state.status_banner.clone(), now);
        }
        shown.1
    });
    let left = since + SHOWN_FOR - now;
    if left <= 0.0 {
        return;
    }
    ui.ctx().request_repaint_after_secs(left as f32);

    let max_w = (vp_rect.width() - 80.0).clamp(180.0, 340.0);
    // Sits on top of whatever panel is at the bottom of the view
    let floor = ["kflow_colorbar", "kflow_probe_hud"]
        .into_iter()
        .filter_map(|id| ui.ctx().memory(|m| m.area_rect(egui::Id::new(id))))
        .map(|r| r.top())
        .fold(vp_rect.bottom() - 4.0, f32::min);
    let pos = egui::pos2(vp_rect.left() + 10.0, floor - 6.0);
    if pos.y < vp_rect.top() + 240.0 {
        return;
    }
    egui::Area::new(egui::Id::new("kflow_mobile_toast"))
        .pivot(egui::Align2::LEFT_BOTTOM)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.bg_card)
                .stroke(Stroke::new(1.0, pal.accent.gamma_multiply(0.65)))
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
                        if ui.small_button("✖").clicked() {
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
                .fill(pal.hud_fill)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;

                        let rail_btn = |ui: &mut egui::Ui, icon: &str, label: &str, active: bool| {
                            let (rect, resp) =
                                ui.allocate_exact_size(Vec2::new(48.0, 44.0), Sense::click());
                            let (fill, icon_color, text_color) = if active {
                                (pal.accent, pal.on_accent, pal.on_accent)
                            } else if resp.is_pointer_button_down_on() {
                                (pal.bg_elevated, pal.text, pal.text)
                            } else {
                                (pal.bg_panel, pal.text, pal.text_muted)
                            };
                            let painter = ui.painter();
                            painter.rect(
                                rect,
                                CornerRadius::same(10),
                                fill,
                                Stroke::new(1.0, pal.border),
                                egui::StrokeKind::Inside,
                            );
                            for (y, text, size, color) in
                                [(15.0, icon, 16.0, icon_color), (33.0, label, 11.0, text_color)]
                            {
                                painter.text(
                                    rect.center_top() + Vec2::new(0.0, y),
                                    egui::Align2::CENTER_CENTER,
                                    text,
                                    egui::FontId::proportional(size),
                                    color,
                                );
                            }
                            resp.widget_info(|| {
                                egui::WidgetInfo::selected(egui::WidgetType::Button, true, active, label)
                            });
                            resp.clicked()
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
                        if rail_btn(ui, "🌐", if ko { "시점" } else { "View" }, false) {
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
                .fill(pal.bg_panel)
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
                            let close_btn = egui::Button::new(RichText::new("✖").size(12.0))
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
                                view.scale_lock = false;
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
                                ui.checkbox(&mut state.animate_flow, if ko { "애니메이션" } else { "Animate" });
                            });

                            // Playback speed (slow motion) + frame stepping
                            ui.add_space(2.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(if ko { "속도" } else { "Speed" }).size(12.0).color(pal.text_muted));
                                for p in [0.1f32, 0.25, 0.5, 1.0] {
                                    let sel = (state.playback_speed - p).abs() < 1e-3;
                                    if ui
                                        .add(
                                            egui::Button::new(crate::playback::fmt_speed(p))
                                                .selected(sel)
                                                .min_size(Vec2::new(40.0, 28.0)),
                                        )
                                        .clicked()
                                    {
                                        state.playback_speed = p;
                                    }
                                }
                                if ui.add(egui::Button::new("⏮").min_size(Vec2::new(34.0, 28.0))).clicked() {
                                    actions.push(UiAction::FrameStep(-1));
                                }
                                if ui.add(egui::Button::new("⏭").min_size(Vec2::new(34.0, 28.0))).clicked() {
                                    actions.push(UiAction::FrameStep(1));
                                }
                                if state.replay_pos.is_some()
                                    && ui.add(egui::Button::new("LIVE").min_size(Vec2::new(42.0, 28.0))).clicked()
                                {
                                    actions.push(UiAction::ReplayLive);
                                }
                            });
                            ui.add(
                                egui::Slider::new(&mut state.playback_speed, crate::playback::SPEED_MIN..=crate::playback::SPEED_MAX)
                                    .logarithmic(true)
                                    .custom_formatter(|v, _| crate::playback::fmt_speed(v as f32))
                                    .text(if ko { "재생 속도" } else { "Playback" }),
                            );

                            if view.show_streamlines || view.show_particles {
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.streamline_count, 16..=128)
                                            .text(if ko { "유선 밀도" } else { "Flow Density" }),
                                    )
                                    .changed();
                            }
                            if view.show_particles {
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.particle_density, 1.0..=24.0)
                                            .max_decimals(0)
                                            .text(if ko { "입자 밀도" } else { "Tracers" }),
                                    )
                                    .changed();
                                viz_dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.trail_length, 0.02..=0.6)
                                            .show_value(false)
                                            .text(if ko { "꼬리 길이" } else { "Trail" }),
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
    let area = egui::Area::new(egui::Id::new("kflow_mobile_overflow_menu"))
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
                            "🎯 목적별 자동 설정 마법사"
                        } else {
                            "🎯 Goal Auto-Setup Wizard"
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
                        state.toggle_language();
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
    // Tap anywhere outside the menu closes it (except the ≡ button itself, handled by its toggle)
    let clicked_outside = ctx.input(|i| {
        i.pointer.any_click()
            && i
                .pointer
                .interact_pos()
                .is_some_and(|p| !area.response.rect.expand(4.0).contains(p) && p.y > top_inset + 44.0)
    });
    if clicked_outside {
        state.mobile_menu_open = false;
    }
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
                        .fill(pal.safe.gamma_multiply(0.14))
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
                        .fill(pal.accent.gamma_multiply(0.14))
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
                            .color(pal.on_accent),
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
                    progress_bar(ui, pal, frac, &text);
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
                            .fill(pal.safe.gamma_multiply(0.14))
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
                                .color(pal.on_accent),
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
                                .color(pal.on_accent),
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
                        .fill(pal.critical.gamma_multiply(0.14))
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
            let mut auto_check = state.auto_update_check;
            if ui
                .checkbox(
                    &mut auto_check,
                    if ko {
                        "앱 시작 시 및 주기적(4시간마다)으로 업데이트 자동 확인"
                    } else {
                        "Automatically check for updates on startup & every 4 hours"
                    },
                )
                .changed()
            {
                state.auto_update_check = auto_check;
                actions.push(UiAction::ToggleAutoUpdateCheck(auto_check));
            }
            let mut auto_install = state.auto_install_updates;
            if ui
                .add_enabled(
                    state.auto_update_check,
                    egui::Checkbox::new(
                        &mut auto_install,
                        if ko {
                            "새 버전 발견 시 백그라운드에서 자동 다운로드 · 설치"
                        } else {
                            "Automatically download & install updates in background"
                        },
                    ),
                )
                .changed()
            {
                state.auto_install_updates = auto_install;
                actions.push(UiAction::ToggleAutoInstallUpdates(auto_install));
            }
            if state.update_last_checked_unix > 0 {
                let now_unix = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let elapsed = now_unix.saturating_sub(state.update_last_checked_unix);
                let ago = if elapsed < 60 {
                    if ko { "방금 전".to_string() } else { "just now".to_string() }
                } else if elapsed < 3600 {
                    let m = elapsed / 60;
                    if ko { format!("{m}분 전") } else { format!("{m}m ago") }
                } else {
                    let h = elapsed / 3600;
                    if ko { format!("{h}시간 전") } else { format!("{h}h ago") }
                };
                ui.add_space(2.0);
                ui.label(
                    RichText::new(if ko {
                        format!(
                            "업데이트 채널: {} · 마지막 확인: {ago}",
                            kflow_updater::DEFAULT_GITHUB_REPO
                        )
                    } else {
                        format!(
                            "Channel: {} · Last checked: {ago}",
                            kflow_updater::DEFAULT_GITHUB_REPO
                        )
                    })
                    .size(10.5)
                    .color(pal.text_faint),
                );
            }
        });
    state.update_modal_open = open && !close_clicked;
}

/// Non-blocking floating toast shown when an automatic update is ready to restart/install
/// (or when a new release is available while background auto-install is turned off).
fn draw_update_toast(
    ctx: &egui::Context,
    pal: Palette,
    state: &mut UiState,
    actions: &mut Vec<UiAction>,
    ko: bool,
    total_w: f32,
    is_mobile: bool,
) {
    let status = state.update_status.clone();
    let should_show = match &status {
        UpdateUiStatus::Installed { .. } => true,
        UpdateUiStatus::Available(rel) => {
            !state.auto_install_updates
                && state.skipped_update_tag.as_deref() != Some(rel.tag_name.as_str())
        }
        _ => false,
    };
    if !should_show {
        return;
    }

    let (align, offset) = if is_mobile {
        (egui::Align2::CENTER_TOP, Vec2::new(0.0, 52.0))
    } else {
        (egui::Align2::RIGHT_TOP, Vec2::new(-16.0, 56.0))
    };
    let max_w = (total_w - 24.0).clamp(240.0, 380.0);

    egui::Area::new(egui::Id::new("kflow_auto_update_toast"))
        .order(egui::Order::Foreground)
        .anchor(align, offset)
        .interactable(true)
        .show(ctx, |ui| {
            let accent = match &status {
                UpdateUiStatus::Installed { .. } => pal.safe,
                _ => pal.accent,
            };
            Frame::NONE
                .fill(pal.bg_card)
                .stroke(Stroke::new(1.2, accent))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 8))
                .shadow(egui::Shadow {
                    offset: [0, 4],
                    blur: 14,
                    spread: 0,
                    color: Color32::from_black_alpha(110),
                })
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    match status {
                        UpdateUiStatus::Installed { release, outcome } => match outcome {
                            InstallOutcome::RestartReady { launch_exe, .. } => {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if ko {
                                            format!("🔄 KFlow {} 자동 업데이트 완료", release.tag_name)
                                        } else {
                                            format!("🔄 KFlow {} ready to apply", release.tag_name)
                                        })
                                        .strong()
                                        .size(12.0)
                                        .color(pal.safe),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.small_button("✖").clicked() {
                                            actions.push(UiAction::DismissUpdateToast);
                                        }
                                    });
                                });
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let btn = egui::Button::new(
                                        RichText::new(if ko {
                                            "지금 재시작"
                                        } else {
                                            "Restart Now"
                                        })
                                        .strong()
                                        .size(11.5)
                                        .color(pal.on_accent),
                                    )
                                    .fill(pal.safe);
                                    if ui.add(btn).clicked() {
                                        actions.push(UiAction::RelaunchUpdatedApp(launch_exe));
                                    }
                                    if ui
                                        .button(
                                            RichText::new(if ko { "자세히" } else { "Details" })
                                                .size(11.5),
                                        )
                                        .clicked()
                                    {
                                        state.update_modal_open = true;
                                    }
                                });
                            }
                            InstallOutcome::ApkDownloaded { apk_path, .. } => {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if ko {
                                            format!("📲 KFlow {} 업데이트 준비됨", release.tag_name)
                                        } else {
                                            format!("📲 KFlow {} update ready", release.tag_name)
                                        })
                                        .strong()
                                        .size(12.0)
                                        .color(pal.safe),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.small_button("✖").clicked() {
                                            actions.push(UiAction::DismissUpdateToast);
                                        }
                                    });
                                });
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let btn = egui::Button::new(
                                        RichText::new(if ko {
                                            "📲 지금 설치"
                                        } else {
                                            "📲 Install Now"
                                        })
                                        .strong()
                                        .size(11.5)
                                        .color(pal.on_accent),
                                    )
                                    .fill(pal.safe);
                                    if ui.add(btn).clicked() {
                                        actions.push(UiAction::InstallAndroidApk(apk_path));
                                    }
                                    if ui
                                        .button(
                                            RichText::new(if ko { "자세히" } else { "Details" })
                                                .size(11.5),
                                        )
                                        .clicked()
                                    {
                                        state.update_modal_open = true;
                                    }
                                });
                            }
                            InstallOutcome::ManualInstallNeeded { .. } => {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if ko {
                                            format!("📦 KFlow {} 패키지 다운로드 완료", release.tag_name)
                                        } else {
                                            format!("📦 KFlow {} package downloaded", release.tag_name)
                                        })
                                        .strong()
                                        .size(12.0)
                                        .color(pal.caution),
                                    );
                                    if ui
                                        .small_button(if ko { "열기" } else { "Open" })
                                        .clicked()
                                    {
                                        state.update_modal_open = true;
                                    }
                                    if ui.small_button("✖").clicked() {
                                        actions.push(UiAction::DismissUpdateToast);
                                    }
                                });
                            }
                        },
                        UpdateUiStatus::Available(release) => {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if ko {
                                        format!("🎉 새 버전 {} 출시", release.tag_name)
                                    } else {
                                        format!("🎉 KFlow {} available", release.tag_name)
                                    })
                                    .strong()
                                    .size(12.0)
                                    .color(pal.accent),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.small_button("✖").clicked() {
                                        actions.push(UiAction::DismissUpdateToast);
                                    }
                                });
                            });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let btn = egui::Button::new(
                                    RichText::new(if ko {
                                        "⬇ 지금 업데이트"
                                    } else {
                                        "⬇ Update Now"
                                    })
                                    .strong()
                                    .size(11.5)
                                    .color(pal.on_accent),
                                )
                                .fill(pal.accent);
                                if ui.add(btn).clicked() {
                                    actions.push(UiAction::StartUpdateInstall);
                                }
                                if ui
                                    .button(
                                        RichText::new(if ko { "변경 사항" } else { "Notes" })
                                            .size(11.5),
                                    )
                                    .clicked()
                                {
                                    state.update_modal_open = true;
                                }
                            });
                        }
                        _ => {}
                    }
                });
        });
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
            .fill(pal.caution.gamma_multiply(0.14))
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
                    "🎯 목적별 CAD 자동 설정 마법사 (3질문)"
                } else {
                    "🎯 Goal-Based CAD Auto-Setup Wizard"
                })
                .strong()
                .color(pal.on_accent),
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
                    pal.accent.gamma_multiply(0.18)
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
                let bid = project.add_part(
                    if ko { "유동 가이드 배플" } else { "Flow Guide Baffle" },
                    PartShape::Box {
                        min: [c[0] - s * 0.03, c[1] - s, c[2] - s * 0.5],
                        max: [c[0] + s * 0.03, c[1] + s, c[2] + s * 0.5],
                    },
                    PartRole::SolidObstacle {
                        color_rgb: [0.45, 0.54, 0.66],
                    },
                );
                if let Some(bp) = project.parts.iter_mut().find(|p| p.id == bid) {
                    bp.thin_baffle = true;
                }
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
            if ui.button(if ko { "+ MRF 회전영역" } else { "+ MRF Rotor Zone" }).clicked() {
                let sz = project.domain.size();
                let c = project.domain.center();
                let rad = (sz[1].min(sz[2]) * 0.34).max(0.015);
                let thick = (sz[0] * 0.16).max(0.012);
                project.add_part(
                    if ko { "MRF 실형상 블레이드 회전영역" } else { "MRF Real-Blade Rotating Zone" },
                    PartShape::Cylinder {
                        center_a: [c[0] - 0.5 * thick, c[1], c[2]],
                        center_b: [c[0] + 0.5 * thick, c[1], c[2]],
                        radius: rad,
                    },
                    PartRole::RotatingZoneMrf {
                        axis: [1.0, 0.0, 0.0],
                        center: c,
                        rpm: 2400.0,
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
                    PartRole::PorousFilter { loss_coeff: 300.0 },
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
    card(ui, pal, if ko { "📐 계산 격자 & 초정밀 물리 엔진 (FP16 / D3Q27 FP32)" } else { "📐 Grid Resolution & Dual-Precision Solver" }, None, state, |ui, _| {
        for gp in [
            GridPreset::Fast,
            GridPreset::Standard,
            GridPreset::Fine,
            GridPreset::Ultra,
            GridPreset::Contract,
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

        ui.add_space(5.0);
        ui.label(
            RichText::new(if ko {
                "솔버 수치 정밀도 등급 (Precision Tier)"
            } else {
                "Solver Numerical Precision Tier"
            })
            .strong()
            .size(11.5),
        );
        for pm in [
            SolverPrecisionMode::Balanced,
            SolverPrecisionMode::HighPrecisionFp32,
        ] {
            if ui
                .radio_value(&mut project.domain.precision_mode, pm, pm.label(ko))
                .changed()
            {
                dirty = true;
            }
        }

        ui.add_space(4.0);
        dirty |= ui
            .checkbox(
                &mut project.domain.auto_focus_mesh,
                if ko {
                    "🔍 주요 부품/후류 국소 정밀 격자 자동 적용"
                } else {
                    "🔍 Local ROI Auto-Focus Mesh around CAD & Wake"
                },
            )
            .changed();
        ui.horizontal(|ui| {
            ui.label(if ko { "국소 AMR 배율:" } else { "Local AMR Ratio:" });
            dirty |= ui
                .selectable_value(&mut project.domain.amr_levels, 1, if ko { "2:1 (1단계)" } else { "2:1 (1-Level)" })
                .changed();
            dirty |= ui
                .selectable_value(
                    &mut project.domain.amr_levels,
                    2,
                    if ko { "4:1 (2단계)" } else { "4:1 (2-Level)" },
                )
                .changed();
        });
        dirty |= ui
            .checkbox(
                &mut project.domain.auto_heal_cad,
                if ko {
                    "🔧 비수밀(Dirty) CAD 미세 틈새 자동 복원"
                } else {
                    "🔧 Auto-Heal Non-Watertight CAD Micro-Pinholes"
                },
            )
            .changed();

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "출구 무반사 스펀지:" } else { "Outlet Sponge:" });
            dirty |= ui
                .add(
                    egui::DragValue::new(&mut project.domain.outlet_sponge_cells)
                        .speed(0.2)
                        .range(0..=10)
                        .suffix(if ko { " 셀" } else { " cells" }),
                )
                .changed();
            ui.label(if ko { "유입 난류강도 Tu:" } else { "Inlet Tu:" });
            dirty |= ui
                .add(
                    egui::DragValue::new(&mut project.domain.inlet_turbulence_pct)
                        .speed(0.2)
                        .range(0.0..=25.0)
                        .suffix(" %"),
                )
                .changed();
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(if ko { "연산 백엔드" } else { "Backend" });
            if ui
                .radio_value(
                    &mut project.domain.backend_pref,
                    SolverBackendPref::AutoGpu,
                    if project.domain.precision_mode == SolverPrecisionMode::HighPrecisionFp32 {
                        "GPU (D3Q27 FP32 wgpu)"
                    } else {
                        "GPU (D3Q19 FP16S wgpu)"
                    },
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

/// 2-Click CAD Open Port Rim Auto-Detection & Boundary Cap Snapper Card.
fn draw_cad_open_ports_card(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let ports = project.detect_cad_open_ports();
    if ports.is_empty() {
        return;
    }
    card(
        ui,
        pal,
        if ko {
            "🎯 열린 CAD 배관/덕트 포트 자동 감지 (2클릭 스냅)"
        } else {
            "🎯 Auto-Detected Open CAD Ports (2-Click Snap)"
        },
        None,
        state,
        |ui, state| {
            ui.label(
                RichText::new(if ko {
                    "가져온 3D CAD 메쉬에서 열린 입구/출구 테두리를 찾았습니다. 클릭 한 번으로 급기/배기 캡을 자동 생성합니다."
                } else {
                    "Detected open pipe/duct rim loops on imported CAD meshes. Click once to cap as Supply Inlet or Exhaust Outlet."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
            ui.horizontal(|ui| {
                ui.label(if ko { "급기 풍량:" } else { "Inlet Flow:" });
                ui.add(
                    egui::DragValue::new(&mut state.cad_port_cmh)
                        .speed(5.0)
                        .range(1.0..=50_000.0)
                        .suffix(" CMH"),
                );
            });
            ui.add_space(3.0);
            for (idx, port) in ports.iter().take(6).enumerate() {
                let d_mm = 2.0 * port.radius_m * 1000.0;
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "#{idx} Ø{d_mm:.0}mm ({:.2},{:.2},{:.2}m)",
                            port.center[0], port.center[1], port.center[2]
                        ))
                        .monospace()
                        .size(11.0),
                    );
                    if ui
                        .small_button(if ko { "➡ 급기 입구" } else { "➡ Inlet" })
                        .clicked()
                    {
                        actions.push(UiAction::SnapCadPort {
                            port_index: idx,
                            is_inlet: true,
                            flow_cmh: state.cad_port_cmh,
                        });
                    }
                    if ui
                        .small_button(if ko { "⬅ 배기 출구" } else { "⬅ Outlet" })
                        .clicked()
                    {
                        actions.push(UiAction::SnapCadPort {
                            port_index: idx,
                            is_inlet: false,
                            flow_cmh: 0.0,
                        });
                    }
                });
            }
        },
    );
    ui.add_space(6.0);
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
    draw_cad_open_ports_card(ui, pal, state, project, actions, ko);

    let mut dirty = false;
    let fluid_rho = project.domain.fluid().density;
    card(ui, pal, if ko { "💨 외곽 6면 유동 경계조건 (실무 유량·ABL 지원)" } else { "💨 Outer Domain Flow BCs (CMH/LPM & ABL)" }, Some("pressure_drop"), state, |ui, _| {
        dirty |= ui
            .checkbox(
                &mut project.domain.non_reflecting_outlet,
                if ko {
                    "무반사 특성 출구(CBC) 적용 — 음향 반사파 억제 (권장)"
                } else {
                    "Characteristic Non-Reflecting Outlet (CBC) acoustic damping"
                },
            )
            .changed();
        ui.add_space(4.0);

        for face in FaceId::ALL {
            let bc = project.domain.boundaries.get_mut(face);
            ui.horizontal(|ui| {
                ui.label(RichText::new(face.label(ko)).size(12.0));
                egui::ComboBox::from_id_salt(("face_bc", face))
                    .selected_text(bc.kind_label(ko))
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::VelocityInlet { .. }),
                                if ko { "유속 입구 (m/s)" } else { "Velocity Inlet (m/s)" },
                            )
                            .clicked()
                        {
                            let n = face.inward_normal();
                            *bc = FaceBoundary::VelocityInlet {
                                velocity: [n[0] * 5.0, n[1] * 5.0, n[2] * 5.0],
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::VolumeFlowInlet { .. }),
                                if ko { "유량/풍량 입구 (CMH·LPM)" } else { "Flow-Rate Inlet (CMH·LPM)" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::VolumeFlowInlet {
                                flow_m3_s: 300.0 / 3600.0,
                                unit: FlowRateUnit::Cmh,
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::AblWindInlet { .. }),
                                if ko { "대기경계층 바람 (ABL)" } else { "ABL Wind Profile" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::AblWindInlet {
                                ref_speed_m_s: 10.0,
                                ref_height_m: 10.0,
                                terrain: AblTerrain::Urban,
                            };
                            dirty = true;
                        }
                        if ui
                            .selectable_label(
                                matches!(bc, FaceBoundary::PressureOutlet { .. }),
                                if ko { "압력 출구 (비반사 배기)" } else { "Pressure Outlet (CBC)" },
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
                                matches!(bc, FaceBoundary::MovingWall { .. }),
                                if ko { "이동 지면/벽면 (Moving Wall)" } else { "Moving Ground / Wall" },
                            )
                            .clicked()
                        {
                            *bc = FaceBoundary::MovingWall {
                                velocity: [15.0, 0.0, 0.0],
                            };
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
                FaceBoundary::VelocityInlet { velocity }
                | FaceBoundary::MovingWall { velocity } => {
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
                FaceBoundary::VolumeFlowInlet { flow_m3_s, unit } => {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        let mut val = unit.from_m3_s(*flow_m3_s, fluid_rho);
                        if ui
                            .add(egui::DragValue::new(&mut val).speed(1.0).range(0.0..=1_000_000.0))
                            .changed()
                        {
                            *flow_m3_s = unit.to_m3_s(val, fluid_rho);
                            dirty = true;
                        }
                        egui::ComboBox::from_id_salt(("flow_unit", face))
                            .selected_text(unit.label())
                            .width(108.0)
                            .show_ui(ui, |ui| {
                                for u in FlowRateUnit::ALL {
                                    if ui.selectable_value(unit, u, u.label()).changed() {
                                        dirty = true;
                                    }
                                }
                            });
                    });
                }
                FaceBoundary::AblWindInlet {
                    ref_speed_m_s,
                    ref_height_m,
                    terrain,
                } => {
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(12.0);
                        ui.label("U_ref:");
                        dirty |= ui
                            .add(
                                egui::DragValue::new(ref_speed_m_s)
                                    .speed(0.2)
                                    .range(0.1..=80.0)
                                    .suffix(" m/s"),
                            )
                            .changed();
                        ui.label("@ z_ref:");
                        dirty |= ui
                            .add(
                                egui::DragValue::new(ref_height_m)
                                    .speed(0.5)
                                    .range(0.5..=200.0)
                                    .suffix(" m"),
                            )
                            .changed();
                        egui::ComboBox::from_id_salt(("abl_terrain", face))
                            .selected_text(terrain.label(ko))
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                for t in AblTerrain::ALL {
                                    if ui.selectable_value(terrain, t, t.label(ko)).changed() {
                                        dirty = true;
                                    }
                                }
                            });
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
    card(ui, pal, if ko { "🌀 부품별 역할 · 팬 P-Q · 발열(CHT)" } else { "🌀 Parts · Fan P-Q · CHT Thermal" }, Some("axial_fan"), state, |ui, state| {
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
                let th_badge = match &part.thermal {
                    PartThermal::PowerWatts { watts, .. } => format!(" [🔥{watts:.0}W]"),
                    PartThermal::ConductingSolid { material_id } => {
                        let mat = find_solid(material_id);
                        format!(" [{}]", if ko { mat.name_ko } else { mat.name_en })
                    }
                    PartThermal::FixedTempC { temp_c } => format!(" [{temp_c:.0}°C]"),
                    PartThermal::DefaultRole => String::new(),
                };
                let name = display_name(&part.name, ko);
                let lbl = format!("{name} — {}{}", part.role.summary_label(ko), th_badge);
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
                            let cur_is_mrf = matches!(part.role, PartRole::RotatingZoneMrf { .. });
                            let cur_is_exhaust = matches!(part.role, PartRole::ExhaustVent { .. });
                            let cur_is_porous = matches!(part.role, PartRole::PorousFilter { .. });
                            let cur_is_liquid = matches!(part.role, PartRole::LiquidRegion);
                            let cur_is_species = matches!(part.role, PartRole::SpeciesSource { .. });

                            if ui
                                .selectable_label(cur_is_solid, if ko { "고체/발열체" } else { "Solid/CHT" })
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
                                .selectable_label(cur_is_mrf, if ko { "MRF회전" } else { "MRF" })
                                .on_hover_text(if ko {
                                    "내부에 포함된 실형상 3D 블레이드(고체)를 지정 RPM으로 실제 회전시켜 후류 선회와 토크(N·m)를 해석합니다"
                                } else {
                                    "Spins enclosed real 3D CAD rotor blades at RPM with Coriolis frame turning and shaft torque output"
                                })
                                .clicked()
                            {
                                let (blo, bhi) = part.shape.bounds();
                                let c = [
                                    0.5 * (blo[0] + bhi[0]),
                                    0.5 * (blo[1] + bhi[1]),
                                    0.5 * (blo[2] + bhi[2]),
                                ];
                                part.role = PartRole::RotatingZoneMrf {
                                    axis: [1.0, 0.0, 0.0],
                                    center: c,
                                    rpm: 2400.0,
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
                                part.role = PartRole::PorousFilter { loss_coeff: 300.0 };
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
                                        ("구리", "Copper", [0.78, 0.48, 0.30]),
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
                                dirty |= ui
                                    .checkbox(
                                        &mut part.thin_baffle,
                                        if ko {
                                            "박판 배플·핀 (두께 비대화 0% Cut-Link 무누설 벽)"
                                        } else {
                                            "Zero-Bloat Thin Baffle / Fin Sheet (Cut-Link Wall)"
                                        },
                                    )
                                    .changed();

                                // Beginner & Expert 1-Click CHT Thermal Component & Solid Material Selector
                                ui.add_space(4.0);
                                let th_summary = match &part.thermal {
                                    PartThermal::DefaultRole => if ko {
                                        "일반 단열/기본 고체".to_string()
                                    } else {
                                        "Default Solid".to_string()
                                    },
                                    PartThermal::PowerWatts {
                                        watts, material_id, ..
                                    } => {
                                        let m = find_solid(material_id);
                                        format!(
                                            "🔥 {watts:.1} W · {}",
                                            if ko { m.name_ko } else { m.name_en }
                                        )
                                    }
                                    PartThermal::ConductingSolid { material_id } => {
                                        let m = find_solid(material_id);
                                        format!(
                                            "❄ 방열 고체 · {} (k={:.0})",
                                            if ko { m.name_ko } else { m.name_en },
                                            m.thermal_conductivity_w_mk
                                        )
                                    }
                                    PartThermal::FixedTempC { temp_c } => {
                                        format!("🔥 고정 온도 {temp_c:.1} °C")
                                    }
                                };
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "🔥 발열/재질:" } else { "🔥 Thermal/CHT:" });
                                    egui::ComboBox::from_id_salt(("part_thermal_preset", part.id))
                                        .selected_text(th_summary)
                                        .width(185.0)
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(
                                                    matches!(part.thermal, PartThermal::DefaultRole),
                                                    if ko { "기본 고체 (발열 없음)" } else { "Passive Solid" },
                                                )
                                                .clicked()
                                            {
                                                part.thermal = PartThermal::DefaultRole;
                                                dirty = true;
                                            }
                                            ui.separator();
                                            for tp in builtin_thermal_presets() {
                                                let lbl = format!(
                                                    "🔥 {}",
                                                    if ko { tp.name_ko } else { tp.name_en }
                                                );
                                                if ui.selectable_label(false, lbl).clicked() {
                                                    project.domain.thermal_enabled = true;
                                                    let m = find_solid(tp.material_id);
                                                    part.emissivity = m.default_emissivity;
                                                    part.thermal = PartThermal::PowerWatts {
                                                        watts: tp.watts,
                                                        material_id: tp.material_id.to_string(),
                                                        max_safe_temp_c: tp.max_safe_temp_c,
                                                    };
                                                    dirty = true;
                                                }
                                            }
                                            ui.separator();
                                            for sm in builtin_solids() {
                                                let lbl = format!(
                                                    "❄ {}",
                                                    if ko { &sm.name_ko } else { &sm.name_en }
                                                );
                                                if ui.selectable_label(false, lbl).clicked() {
                                                    project.domain.thermal_enabled = true;
                                                    part.emissivity = sm.default_emissivity;
                                                    part.thermal = PartThermal::ConductingSolid {
                                                        material_id: sm.id.to_string(),
                                                    };
                                                    dirty = true;
                                                }
                                            }
                                            ui.separator();
                                            if ui
                                                .selectable_label(
                                                    matches!(part.thermal, PartThermal::FixedTempC { .. }),
                                                    if ko { "🔥 고정 표면 온도 (°C)" } else { "🔥 Fixed Temp (°C)" },
                                                )
                                                .clicked()
                                            {
                                                project.domain.thermal_enabled = true;
                                                part.thermal = PartThermal::FixedTempC { temp_c: 65.0 };
                                                dirty = true;
                                            }
                                        });
                                });
                                match &mut part.thermal {
                                    PartThermal::PowerWatts {
                                        watts, material_id, ..
                                    } => {
                                        ui.horizontal(|ui| {
                                            ui.label(if ko { "발열량:" } else { "Power:" });
                                            if ui
                                                .add(
                                                    egui::DragValue::new(watts)
                                                        .speed(1.0)
                                                        .range(0.0..=50_000.0)
                                                        .suffix(" W"),
                                                )
                                                .changed()
                                            {
                                                project.domain.thermal_enabled = true;
                                                dirty = true;
                                            }
                                            let cur_m = find_solid(material_id);
                                            egui::ComboBox::from_id_salt(("cht_mat", part.id))
                                                .selected_text(if ko { cur_m.name_ko } else { cur_m.name_en })
                                                .width(120.0)
                                                .show_ui(ui, |ui| {
                                                    for sm in builtin_solids() {
                                                        if ui
                                                            .selectable_label(
                                                                *material_id == sm.id,
                                                                if ko { sm.name_ko } else { sm.name_en },
                                                            )
                                                            .clicked()
                                                        {
                                                            *material_id = sm.id.to_string();
                                                            part.emissivity = sm.default_emissivity;
                                                            dirty = true;
                                                        }
                                                    }
                                                });
                                        });
                                    }
                                    PartThermal::FixedTempC { temp_c } => {
                                        ui.horizontal(|ui| {
                                            ui.label(if ko { "표면 온도:" } else { "Temp:" });
                                            dirty |= ui
                                                .add(
                                                    egui::DragValue::new(temp_c)
                                                        .speed(1.0)
                                                        .range(-50.0..=350.0)
                                                        .suffix(" °C"),
                                                )
                                                .changed();
                                        });
                                    }
                                    _ => {}
                                }
                                if project.domain.thermal_enabled
                                    || !matches!(part.thermal, PartThermal::DefaultRole)
                                {
                                    ui.horizontal(|ui| {
                                        ui.label(if ko { "방사율 ε:" } else { "Emissivity ε:" });
                                        dirty |= ui
                                            .add(
                                                egui::DragValue::new(&mut part.emissivity)
                                                    .speed(0.01)
                                                    .range(0.0..=1.0),
                                            )
                                            .changed();
                                        ui.label(if ko { "접촉저항 TIM:" } else { "TIM R_c:" });
                                        dirty |= ui
                                            .add(
                                                egui::DragValue::new(
                                                    &mut part.contact_resistance_cm2_kw,
                                                )
                                                .speed(0.1)
                                                .range(0.0..=50.0)
                                                .suffix(" °C·cm²/W"),
                                            )
                                            .changed();
                                    });
                                }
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
                                    ui.label(if ko { "상용 팬 규격:" } else { "Datasheet:" });
                                    egui::ComboBox::from_id_salt(("fan_ds", part.id))
                                        .selected_text(if part.fan_curve_pts.is_empty() {
                                            if ko { "기본 2차 P-Q 곡선" } else { "Quadratic P-Q" }
                                        } else if ko {
                                            "실측 다점 P-Q 데이터시트"
                                        } else {
                                            "Multi-Point Datasheet P-Q"
                                        })
                                        .width(165.0)
                                        .show_ui(ui, |ui| {
                                            for ds in builtin_fan_datasheets() {
                                                let lbl = if ko { ds.name_ko } else { ds.name_en };
                                                if ui.selectable_label(false, lbl).clicked() {
                                                    *rpm = ds.rpm;
                                                    *max_pressure_pa = ds.max_pressure_pa;
                                                    *max_flow_m3s = ds.max_flow_m3s;
                                                    part.fan_curve_pts = ds.pq_curve;
                                                    dirty = true;
                                                }
                                            }
                                        });
                                });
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
                            PartRole::RotatingZoneMrf { axis, center, rpm } => {
                                ui.horizontal(|ui| {
                                    ui.label("RPM:");
                                    dirty |= ui
                                        .add(
                                            egui::DragValue::new(rpm)
                                                .speed(50.0)
                                                .range(-60_000.0..=60_000.0),
                                        )
                                        .changed();
                                    ui.label(if ko { "회전축:" } else { "Axis:" });
                                    for (lbl, ax) in [
                                        ("+X", [1.0f32, 0.0, 0.0]),
                                        ("+Y", [0.0, 1.0, 0.0]),
                                        ("+Z", [0.0, 0.0, 1.0]),
                                    ] {
                                        if ui.small_button(lbl).clicked() {
                                            *axis = ax;
                                            dirty = true;
                                        }
                                    }
                                });
                                let mut rc_mm = [
                                    center[0] * 1000.0,
                                    center[1] * 1000.0,
                                    center[2] * 1000.0,
                                ];
                                let mut c_ch = false;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if ko { "축 중심(mm)" } else { "Hub(mm)" })
                                            .size(11.0),
                                    );
                                    c_ch |= ui
                                        .add(egui::DragValue::new(&mut rc_mm[0]).speed(0.5).prefix("X:"))
                                        .changed();
                                    c_ch |= ui
                                        .add(egui::DragValue::new(&mut rc_mm[1]).speed(0.5).prefix("Y:"))
                                        .changed();
                                    c_ch |= ui
                                        .add(egui::DragValue::new(&mut rc_mm[2]).speed(0.5).prefix("Z:"))
                                        .changed();
                                });
                                if c_ch {
                                    *center = [rc_mm[0] * 1e-3, rc_mm[1] * 1e-3, rc_mm[2] * 1e-3];
                                    dirty = true;
                                }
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
                                    ui.label(if ko { "저항 K" } else { "Resistance K" });
                                    dirty |= ui
                                        .add(egui::DragValue::new(loss_coeff).speed(5.0).range(0.0..=100_000.0).suffix(" /m"))
                                        .on_hover_text(if ko {
                                            "두께 1 m당 손실계수: ΔP = K × 두께 × ½ρu²\n예) 두께 10 mm, 손실계수 3인 필터 → K = 300 /m"
                                        } else {
                                            "Loss coefficient per metre: ΔP = K × thickness × ½ρu²\nExample: a 10 mm filter with loss coefficient 3 → K = 300 /m"
                                        })
                                        .changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.label(if ko { "축별 추가 저항" } else { "Extra per axis" });
                                    for (axis, c2) in ["X", "Y", "Z"].iter().zip(&mut part.porous_inertial_c2) {
                                        dirty |= ui
                                            .add(egui::DragValue::new(c2).speed(5.0).range(0.0..=60_000.0))
                                            .on_hover_text(format!("{axis} (1/m)"))
                                            .changed();
                                    }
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
            dirty |= ui
                .checkbox(
                    &mut project.domain.thermal_radiation_enabled,
                    if ko {
                        "☀ 표면-주위 스테판·볼츠만 복사 열전달 켜기 (εσ(T⁴−T_amb⁴))"
                    } else {
                        "☀ Stefan-Boltzmann Surface-to-Ambient Thermal Radiation"
                    },
                )
                .changed();
            dirty |= ui
                .checkbox(
                    &mut project.domain.temp_dependent_fluid,
                    if ko {
                        "🔥 온도 의존 유체 점성·열전도도 ν(T), k(T) (Sutherland / NIST)"
                    } else {
                        "🔥 Temperature-Dependent Fluid ν(T), k(T) (Sutherland / NIST)"
                    },
                )
                .changed();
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
    draw_auto_solve_widget(ui, pal, state, project, actions, ko);
    ui.add_space(6.0);
    draw_warm_start_widget(ui, pal, project, summary, actions, ko);
    draw_focus_refinement(ui, pal, state, project, summary, actions, ko);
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
                state.toggle_running();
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
        ui.checkbox(
            &mut state.show_bottleneck_pins,
            if ko {
                "🔴 3D 뷰포트 병목 진단 핀 표시"
            } else {
                "🔴 Show 3D Bottleneck Diagnostic Pins"
            },
        );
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
    card(ui, pal, if ko { "📍 가상 유동 센서 (풍속·압력·FFT 주파수)" } else { "📍 Virtual Flow Probes & FFT Spectrum" }, Some("probes"), state, |ui, state| {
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
                    ui.label(RichText::new(display_name(&pr.name, ko)).strong().size(11.5));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("✖").clicked() {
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
                if pr.dominant_freq_hz > 0.0 || pr.ci95_half_width > 0.0 {
                    ui.label(
                        RichText::new(format!(
                            "   ↳ FFT f = {:.2} Hz (St = {:.3}) · RMS = {:.3} m/s · ±95%CI {:.3}",
                            pr.dominant_freq_hz,
                            pr.strouhal_number,
                            pr.amplitude_rms,
                            pr.ci95_half_width
                        ))
                        .monospace()
                        .size(10.5)
                        .color(pal.accent),
                    );
                }
            }
            if probe_history.len() >= 2 {
                ui.add_space(6.0);
                draw_multi_probe_chart(ui, pal, project, probe_history, ko);
            }
        }
    });
}

fn draw_auto_optimizer_card(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    card(
        ui,
        pal,
        if ko {
            "✨ 물리 기반 자동 설계 개선안 탐색"
        } else {
            "✨ Auto-Design Optimizer"
        },
        None,
        state,
        |ui, state| {
            ui.label(
                RichText::new(if ko {
                    "현재 병목(압력손실·최고온도·정체율·항력)을 자동 감지해 유량·팬·필터·배치 대안을 시뮬레이션하고 최적안을 순위화합니다."
                } else {
                    "Diagnoses active bottlenecks (ΔP, T_max, dead-zone, drag) and evaluates candidate modifications in background."
                })
                .size(11.0)
                .color(pal.text_muted),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let btn = egui::Button::new(
                    RichText::new(if ko {
                        "✨ 최적 개선안 자동 탐색"
                    } else {
                        "✨ Find Best Design Improvement"
                    })
                    .strong()
                    .color(pal.on_accent),
                )
                .fill(pal.accent);
                if ui.add_enabled(state.worker_busy.is_none(), btn).clicked() {
                    actions.push(UiAction::RunAutoOptimizer);
                }
                if state.worker_busy == Some("opt")
                    && ui
                        .button(
                            RichText::new(if ko { "⏹ 취소" } else { "⏹ Cancel" })
                                .color(pal.critical),
                        )
                        .clicked()
                {
                    actions.push(UiAction::CancelWorker);
                }
            });
            if state.worker_busy == Some("opt") {
                if let Some((done, total)) = state.worker_progress {
                    let frac = if total > 0 {
                        done as f32 / total as f32
                    } else {
                        0.0
                    };
                    progress_bar(ui, pal, frac, &format!("{done} / {total}"));
                }
            }
            if !state.opt_results.is_empty() {
                ui.add_space(5.0);
                for (idx, cand) in state.opt_results.iter().enumerate() {
                    let imp = cand.improvement_pct;
                    let col = if imp > 1.0 {
                        pal.safe
                    } else if imp > -1.0 {
                        pal.text_muted
                    } else {
                        pal.caution
                    };
                    let is_best = idx == 1 && !cand.is_baseline && imp > 0.5;
                    Frame::NONE
                        .fill(if is_best {
                            pal.safe.gamma_multiply(0.11)
                        } else {
                            pal.bg_panel
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if is_best { pal.safe } else { pal.border },
                        ))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let prefix = if cand.is_baseline {
                                "📌".to_string()
                            } else {
                                format!("🏆 #{idx}")
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{prefix} {}",
                                    if ko { &cand.label_ko } else { &cand.label_en }
                                ))
                                .strong()
                                .size(11.5),
                            );
                            let about = if cand.steady { "" } else { "≈" };
                            let temp = if project.domain.thermal_enabled {
                                format!(" · T_max {:.1}°C", cand.max_temp_c)
                            } else {
                                String::new()
                            };
                            let dead = if ko { "정체" } else { "Dead" };
                            ui.label(
                                RichText::new(format!(
                                    "{about}ΔP {:.1} Pa{temp} · {dead} {:.1}% · Cd {:.3}",
                                    cand.pressure_drop_pa, cand.dead_zone_pct, cand.drag_coeff_cd
                                ))
                                .monospace()
                                .size(10.5)
                                .color(pal.text_muted),
                            );
                            if cand.is_baseline {
                                return;
                            }
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if ko {
                                        format!("개선 {imp:+.1}%")
                                    } else {
                                        format!("Improvement {imp:+.1}%")
                                    })
                                    .monospace()
                                    .strong()
                                    .size(11.0)
                                    .color(col),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .small_button(if ko { "적용 ▶" } else { "Apply ▶" })
                                        .clicked()
                                    {
                                        actions.push(UiAction::ApplyDesignCandidate(idx));
                                    }
                                });
                            });
                        });
                    ui.add_space(3.0);
                }
                unsteady_note(ui, pal, state.opt_results.iter().all(|r| r.steady), ko);
            }
        },
    );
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
    // 1. Plain-Language Fluid Verdict + Confidence Score + QA Sign-Off Card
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
                if summary.projected_area_m2 > 1e-6 {
                    row(
                        if ko { "투영 전면면적 A_ref" } else { "Frontal Area A_ref" },
                        format!("{:.4} m²", summary.projected_area_m2),
                    );
                }
                if summary.drag_coeff_cd > 0.01 {
                    row(if ko { "공력 수준 비교" } else { "Aero Benchmark" }, cd_realworld_hint(summary.drag_coeff_cd, ko).to_string());
                }
                row(if ko { "항력 / 양력" } else { "Drag / Lift" }, format!("{:.3} / {:.3} N", summary.drag_force_n, summary.lift_force_n));
                row("Reynolds (Re)", format!("{:.0}", summary.reynolds_number));
                if summary.flow_coeff_cv > 0.01 {
                    row(
                        if ko { "밸브·배관 Cv / Kv" } else { "Valve Cv / Kv" },
                        format!("{:.2} / {:.2}", summary.flow_coeff_cv, summary.flow_coeff_kv),
                    );
                }
                if summary.fan_flow_cfm > 0.05 {
                    row(if ko { "축류팬 작동 풍량" } else { "Axial Fan Flow" }, format!("{:.1} CFM", summary.fan_flow_cfm));
                }
                if summary.mrf_torque_nm > 1e-5 {
                    row(
                        if ko { "MRF 로터 토크 / 축동력" } else { "MRF Rotor Torque / Power" },
                        format!("{:.4} N·m / {:.2} W", summary.mrf_torque_nm, summary.mrf_shaft_power_w),
                    );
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
                if !summary.precision_tier_label.is_empty() {
                    row(
                        if ko { "솔버 수치 정밀도" } else { "Solver Precision Tier" },
                        summary.precision_tier_label.clone(),
                    );
                }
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

    if summary.outlet_splits.len() >= 2 {
        ui.add_space(6.0);
        card(
            ui,
            pal,
            if ko {
                "🔀 다중 토출구 유량 분배율 (Flow Split)"
            } else {
                "🔀 Multi-Outlet Flow Split Balance"
            },
            None,
            state,
            |ui, _| {
                egui::Grid::new("outlet_split_grid")
                    .num_columns(4)
                    .striped(true)
                    .spacing([10.0, 3.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new(if ko { "토출구" } else { "Outlet" }).strong().size(11.0));
                        ui.label(RichText::new("%").strong().size(11.0));
                        ui.label(RichText::new("CMH").strong().size(11.0));
                        ui.label(RichText::new("L/min").strong().size(11.0));
                        ui.end_row();
                        for o in &summary.outlet_splits {
                            ui.label(RichText::new(display_name(&o.label, ko)).size(11.0));
                            ui.label(RichText::new(format!("{:.1}%", o.share_pct)).monospace().strong().size(11.0));
                            ui.label(RichText::new(format!("{:.1}", o.flow_cmh)).monospace().size(11.0));
                            ui.label(RichText::new(format!("{:.1}", o.flow_lpm)).monospace().size(11.0));
                            ui.end_row();
                        }
                    });
            },
        );
    }

    if !summary.bottlenecks.is_empty() {
        ui.add_space(6.0);
        card(
            ui,
            pal,
            if ko {
                "🔴 3D 유동·방열 병목 자동 진단 (Top-3)"
            } else {
                "🔴 Top-3 3D Bottleneck Diagnostics"
            },
            None,
            state,
            |ui, state| {
                ui.checkbox(
                    &mut state.show_bottleneck_pins,
                    if ko {
                        "3D 뷰포트 위에 병목 위치 핀 표시"
                    } else {
                        "Overlay bottleneck pins on 3D viewport"
                    },
                );
                ui.add_space(3.0);
                for (i, b) in summary.bottlenecks.iter().enumerate() {
                    let title = if ko { &b.title_ko } else { &b.title_en };
                    let fix = if ko { &b.fix_ko } else { &b.fix_en };
                    ui.label(
                        RichText::new(format!(
                            "#{} {} [{:.0}%] @ ({:.0},{:.0},{:.0})mm",
                            i + 1,
                            title,
                            b.severity_pct,
                            b.position[0] * 1000.0,
                            b.position[1] * 1000.0,
                            b.position[2] * 1000.0
                        ))
                        .strong()
                        .size(11.5)
                        .color(pal.caution),
                    );
                    ui.label(RichText::new(format!("  ↳ {fix}")).size(11.0).color(pal.text_muted));
                    ui.add_space(2.0);
                }
            },
        );
    }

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
        card(ui, pal, if ko { "🔧 부품별 6자유도 하중 · 방열(CHT)" } else { "🔧 Component 6-DOF Loads & CHT Thermal" }, None, state, |ui, _| {
            for p in &summary.part_summaries {
                let m_mag = (p.moment_nm[0] * p.moment_nm[0]
                    + p.moment_nm[1] * p.moment_nm[1]
                    + p.moment_nm[2] * p.moment_nm[2])
                    .sqrt();
                let extra = if p.thermal_resistance_c_w > 1e-4 {
                    format!(
                        " · T {:.1}°C · R_th {:.2}°C/W",
                        p.max_temp_c, p.thermal_resistance_c_w
                    )
                } else if project.domain.thermal_enabled {
                    format!(" · T {:.1}°C", p.max_temp_c)
                } else {
                    format!(" · |M| {m_mag:.3} N·m")
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(pal.accent));
                    ui.add(
                        egui::Label::new(
                            RichText::new(display_name(&p.name, ko)).strong().size(11.5),
                        )
                        .truncate(),
                    );
                });
                ui.label(
                    RichText::new(format!(
                        "Fx {:.3} N · Δp {:.1} Pa{extra}",
                        p.force_n[0], p.peak_pressure_pa
                    ))
                    .monospace()
                    .size(10.8)
                    .color(pal.text),
                );
                ui.add_space(3.0);
            }
        });
    }

    ui.add_space(6.0);
    draw_auto_optimizer_card(ui, pal, state, project, actions, ko);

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
            step_limit_slider(ui, &mut state.sweep_steps, ko);
        });
        ui.horizontal(|ui| {
            let run_btn = egui::Button::new(
                RichText::new(if ko { "▶ 스윕 실행 (A/B)" } else { "▶ Run Sweep" })
                    .strong()
                    .color(pal.on_accent),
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
                progress_bar(ui, pal, frac, &format!("{done} / {total}"));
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
                        let about = if r.steady { "" } else { "≈" };
                        ui.label(RichText::new(format!("{about}{:.1}Pa", r.pressure_drop_pa)).monospace().size(11.0));
                        ui.label(RichText::new(format!("{about}{:.2}", r.drag_coeff_cd)).monospace().size(11.0));
                        ui.label(RichText::new("●").color(vc));
                        ui.end_row();
                    }
                });
            unsteady_note(ui, pal, state.sweep_results.iter().all(|r| r.steady), ko);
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
                step_limit_slider(ui, &mut state.grid_steps, ko);
            });
            ui.horizontal(|ui| {
                let btn = egui::Button::new(
                    RichText::new(if ko { "▶ 격자 검증 실행" } else { "▶ Run Grid Study" })
                        .strong()
                        .color(pal.on_accent),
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
                    progress_bar(ui, pal, frac, &format!("{done} / {total}"));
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
                                RichText::new(format!(
                                    "{}{:.1}Pa",
                                    if r.steady { "" } else { "≈" },
                                    r.pressure_drop_pa
                                ))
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
                unsteady_note(ui, pal, state.grid_results.iter().all(|r| r.steady), ko);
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
    card(ui, pal, if ko { "📤 고객 납품 보고서 · 데이터 내보내기" } else { "📤 Client Report & Data Export" }, None, state, |ui, _| {
        if ui
            .add_sized(
                [ui.available_width(), 34.0],
                egui::Button::new(
                    RichText::new(if ko {
                        "📄 고객 납품용 보고서 생성 (HTML5 / 인쇄 PDF)"
                    } else {
                        "📄 Export Client Deliverable Report (HTML5 / Print PDF)"
                    })
                    .strong()
                    .size(12.5)
                    .color(pal.on_accent),
                )
                .fill(pal.accent),
            )
            .on_hover_text(if ko {
                "4각도 3D 스튜디오 렌더링 이미지 + SVG 수렴/센서 차트 + QA 등급 + 6자유도/CHT 부록이 포함된 단일 HTML(A4 PDF 인쇄 지원) 보고서를 생성하고 브라우저에서 엽니다"
            } else {
                "Generates a standalone 2-page A4 client report with 4 embedded 3D renders, inline SVG charts, QA sign-off & 6-DOF/CHT tables"
            })
            .clicked()
        {
            actions.push(UiAction::ExportClientHtmlReport);
        }
        ui.add_space(6.0);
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
                "• 본 결과는 유동 설계 검토 참고용이며, 최종 안전 판단은 자격 있는 기술자가 확인해야 합니다."
            } else {
                "Note: Numerical CFD guidance only; final engineering certification requires a qualified engineer."
            })
            .size(10.5)
            .color(pal.text_muted),
        );
    });
}

/// Keeps a group of controls together: the whole group moves to the next line when it does not fit.
fn hud_group(ui: &mut egui::Ui, width: f32, add: impl FnOnce(&mut egui::Ui)) {
    let size = Vec2::new(width, ui.spacing().interact_size.y);
    ui.allocate_ui_with_layout(size, Layout::left_to_right(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        add(ui);
    });
}

/// Joined buttons for mutually exclusive options; returns `true` when the choice changed.
fn segmented<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    pal: Palette,
    value: &mut T,
    options: &[(T, &str)],
) -> bool {
    let mut changed = false;
    Frame::NONE
        .fill(pal.bg_elevated)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(1))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 1.0;
            ui.spacing_mut().button_padding = Vec2::new(8.0, 2.0);
            for &(option, label) in options {
                let on = *value == option;
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(12.0)
                        .color(if on { pal.on_accent } else { pal.text }),
                )
                .fill(if on { pal.accent } else { Color32::TRANSPARENT })
                .stroke(Stroke::NONE)
                .min_size(Vec2::new(24.0, 20.0));
                if ui.add(btn).clicked() && !on {
                    *value = option;
                    changed = true;
                }
            }
        });
    changed
}

fn draw_viewport_hud(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    state: &mut UiState,
    view: &mut ViewportSettings,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let pos = vp_rect.left_top() + Vec2::new(10.0, 10.0);
    let max_w = (vp_rect.width() - GIZMO_WIDTH - 60.0).clamp(240.0, 900.0);
    state.small_viewport = vp_rect.width() < 780.0 || vp_rect.height() < 540.0;
    let t = |k: &'static str, e: &'static str| if ko { k } else { e };
    let small = |text: &str| RichText::new(text).size(11.5).color(pal.text_muted);
    let mut dirty = false;
    egui::Area::new(egui::Id::new("kflow_vp_hud"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.hud_fill)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.spacing_mut().item_spacing = Vec2::new(12.0, 5.0);
                    let collapsed = state.hud_collapsed.unwrap_or(state.small_viewport);

                    // Colour field and slice plane
                    ui.horizontal_wrapped(|ui| {
                        hud_group(ui, if collapsed { 260.0 } else { 300.0 }, |ui| {
                            if chevron_toggle(ui, !collapsed, pal.text_muted, pal.text)
                                .on_hover_text(tip(
                                    ko,
                                    "시각화 옵션 접기/펼치기",
                                    "Collapse / expand visualization options",
                                    "H",
                                ))
                                .clicked()
                            {
                                state.hud_collapsed = Some(!collapsed);
                            }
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
                                // A locked colour range belongs to the previous field's units
                                view.scale_lock = false;
                                dirty = true;
                            }
                            if collapsed {
                                let anim_lbl = if state.animate_flow { "⏸" } else { "▶" };
                                if ui
                                    .button(anim_lbl)
                                    .on_hover_text(tip(ko, "유동 애니메이션", "Flow animation", "A"))
                                    .clicked()
                                {
                                    state.animate_flow = !state.animate_flow;
                                }
                                if ui
                                    .button(t("맞춤", "Fit"))
                                    .on_hover_text(tip(ko, "카메라 맞춤", "Fit camera", "F"))
                                    .clicked()
                                {
                                    actions.push(UiAction::FitCamera);
                                }
                                return;
                            }
                            let prev_cmap = view.colormap;
                            egui::ComboBox::from_id_salt("hud_cmap")
                                .selected_text(view.colormap.label(ko))
                                .width(114.0)
                                .show_ui(ui, |ui| {
                                    for cm in ColormapKind::ALL {
                                        ui.selectable_value(&mut view.colormap, cm, cm.label(ko));
                                    }
                                });
                            dirty |= view.colormap != prev_cmap;
                        });
                        if collapsed {
                            return;
                        }
                        hud_group(ui, if view.show_slice { 270.0 } else { 60.0 }, |ui| {
                            dirty |= ui.checkbox(&mut view.show_slice, t("단면", "Slice")).changed();
                            if !view.show_slice {
                                return;
                            }
                            dirty |= segmented(
                                ui,
                                pal,
                                &mut view.slice_axis,
                                &[(SliceAxis::X, "X"), (SliceAxis::Y, "Y"), (SliceAxis::Z, "Z")],
                            );
                            dirty |= ui
                                .add(
                                    egui::Slider::new(&mut view.slice_pos, 0.05..=0.95)
                                        .show_value(false),
                                )
                                .on_hover_text(t("단면 위치", "Slice position"))
                                .changed();
                        });
                        if view.show_slice {
                            hud_group(ui, 100.0, |ui| {
                                ui.label(small(t("불투명도", "Opacity")));
                                ui.spacing_mut().slider_width = 56.0;
                                dirty |= ui
                                    .add(
                                        egui::Slider::new(&mut view.slice_opacity, 0.20..=0.98)
                                            .show_value(false),
                                    )
                                    .on_hover_text(t("단면 불투명도 조절", "Slice plane opacity"))
                                    .changed();
                            });
                            dirty |= ui
                                .checkbox(&mut view.show_contours, t("등고선", "Contours"))
                                .changed();
                            dirty |= ui
                                .checkbox(&mut view.slice_flow_texture, t("흐름결", "Streaks"))
                                .on_hover_text(t(
                                    "단면 위에 국소 유속 방향·속도로 흐르는 결(LIC 스타일) 표시",
                                    "Animated LIC-style streaks on the slice following the local flow",
                                ))
                                .changed();
                        }
                    });
                    if collapsed {
                        return;
                    }

                    // Streamlines, tracers and other flow graphics
                    ui.horizontal_wrapped(|ui| {
                        let traced = view.show_streamlines || view.show_particles;
                        hud_group(ui, if traced { 170.0 } else { 60.0 }, |ui| {
                            dirty |= ui
                                .checkbox(&mut view.show_streamlines, t("유선", "Lines"))
                                .changed();
                            if traced {
                                ui.spacing_mut().slider_width = 64.0;
                                dirty |= ui
                                    .add(egui::Slider::new(&mut view.streamline_count, 16..=256))
                                    .on_hover_text(t(
                                        "3D 유선 개수 (많을수록 세밀, 16~256)",
                                        "Number of 3D streamlines (more = finer detail, 16..256)",
                                    ))
                                    .changed();
                            }
                        });
                        hud_group(ui, if view.show_particles { 270.0 } else { 60.0 }, |ui| {
                            dirty |= ui
                                .checkbox(&mut view.show_particles, t("입자", "Tracers"))
                                .changed();
                            if !view.show_particles {
                                return;
                            }
                            ui.spacing_mut().slider_width = 64.0;
                            dirty |= ui
                                .add(
                                    egui::Slider::new(&mut view.particle_density, 1.0..=40.0)
                                        .max_decimals(0),
                                )
                                .on_hover_text(if ko {
                                    format!(
                                        "유선마다 방출되는 입자 밀도 (현재 {}개 표시)",
                                        state.particle_count
                                    )
                                } else {
                                    format!(
                                        "Tracer release density per streamline ({} drawn)",
                                        state.particle_count
                                    )
                                })
                                .changed();
                            ui.label(small(t("꼬리", "Trail")));
                            dirty |= ui
                                .add(
                                    egui::Slider::new(&mut view.trail_length, 0.02..=0.6)
                                        .show_value(false),
                                )
                                .on_hover_text(t(
                                    "입자 꼬리 길이 (지난 이동 경로를 서서히 흐리게 표시)",
                                    "Tracer tail length (fading history of recent motion)",
                                ))
                                .changed();
                        });
                        if traced {
                            dirty |= ui
                                .checkbox(
                                    &mut view.trace_color_by_field,
                                    t("유선 = 필드색", "Lines = field"),
                                )
                                .on_hover_text(t(
                                    "유선·입자를 현재 필드(컬러바)로 색칠 — 와도·Q-기준 선택 시 와류 강조. 끄면 항상 |u| 색",
                                    "Colour streamlines & tracers by the active field (colour bar) — pick vorticity / Q to highlight vortices. Off = always |u|",
                                ))
                                .changed();
                        }
                        dirty |= ui
                            .checkbox(&mut view.show_vectors, t("벡터", "Vectors"))
                            .changed();
                        dirty |= ui
                            .checkbox(&mut view.show_isosurface, t("등치면", "Isosurface"))
                            .changed();
                        ui.checkbox(&mut state.animate_flow, t("애니메이션", "Animate"))
                            .on_hover_text(tip(
                                ko,
                                "유선 펄스·입자 애니메이션 (끄면 일시정지 중 GPU 사용 0)",
                                "Streamline pulses & tracer animation (off = zero GPU use while paused)",
                                "A",
                            ));
                    });

                    // Parts, markers and tools
                    ui.horizontal_wrapped(|ui| {
                        hud_group(ui, if ko { 260.0 } else { 290.0 }, |ui| {
                            ui.label(small(t("형상", "Parts")));
                            dirty |= segmented(
                                ui,
                                pal,
                                &mut view.part_mode,
                                &[
                                    (PartShadeMode::SolidCad, t("솔리드", "Solid")),
                                    (PartShadeMode::PressureSurface, t("표면 압력", "Surface Δp")),
                                    (PartShadeMode::TranslucentXray, "X-Ray"),
                                ],
                            );
                        });
                        dirty |= ui
                            .checkbox(&mut view.show_probes, t("센서핀", "Sensors"))
                            .changed();
                        dirty |= ui
                            .checkbox(&mut view.show_peak, t("최댓값", "Peak"))
                            .on_hover_text(t(
                                "현재 활성 유동 필드의 최댓값 지점 3D 비콘 표시",
                                "Highlight 3D peak beacon of the active fluid field",
                            ))
                            .changed();
                        ui.checkbox(&mut state.depth_fog, t("깊이감", "Depth"))
                            .on_hover_text(t(
                                "먼 거리의 형상을 배경으로 부드럽게 흐리는 깊이 안개",
                                "Subtle depth fog fading distant geometry into the backdrop",
                            ));
                        let on = state.probe_mode;
                        let probe_btn = egui::Button::new(
                            RichText::new(t("📍 프로브", "📍 Probe"))
                                .size(12.0)
                                .color(if on { pal.on_accent } else { pal.text }),
                        )
                        .fill(if on { pal.accent } else { pal.bg_elevated });
                        if ui
                            .add(probe_btn)
                            .on_hover_text(t(
                                "활성화 후 3D 단면 위를 클릭하면 유속·정압·공기연령을 즉시 측정합니다",
                                "Click anywhere on the 3D slice plane to inspect |u|, Δp, τ_age",
                            ))
                            .clicked()
                        {
                            state.probe_mode = !on;
                        }
                        if ui
                            .button(RichText::new(t("⛶ 맞춤", "⛶ Fit")).size(12.0))
                            .on_hover_text(tip(ko, "카메라 맞춤", "Fit camera", "F"))
                            .clicked()
                        {
                            actions.push(UiAction::FitCamera);
                        }
                    });
                });
        });
    if dirty {
        actions.push(UiAction::MarkGeomDirty);
    }
}

/// Width of the orientation gizmo panel.
const GIZMO_WIDTH: f32 = 128.0;

/// Interactive top-right 3D XYZ Orientation Triad Gizmo with quick-snap camera view buttons.
fn draw_orientation_gizmo(
    ui: &mut egui::Ui,
    pal: Palette,
    vp_rect: Rect,
    camera: &OrbitCamera,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let gizmo_w = GIZMO_WIDTH;
    let pos = egui::pos2(vp_rect.right() - gizmo_w - 12.0, vp_rect.top() + 10.0);
    egui::Area::new(egui::Id::new("kflow_orient_gizmo"))
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.hud_fill)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(6, 6))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        let (dial_rect, dial) =
                            ui.allocate_exact_size(Vec2::new(82.0, 82.0), Sense::click());
                        let painter = ui.painter_at(dial_rect);
                        let center = dial_rect.center();
                        let outer_r = 37.0f32;
                        let shaft_r = 25.0f32;

                        // Frosted studio compass disc
                        painter.circle_filled(
                            center,
                            outer_r,
                            if pal.dark {
                                Color32::from_rgba_unmultiplied(12, 18, 28, 175)
                            } else {
                                pal.bg_elevated
                            },
                        );
                        painter.circle_stroke(
                            center,
                            outer_r,
                            Stroke::new(1.0, pal.border.gamma_multiply(1.15)),
                        );

                        let (right, up, fwd) = camera.basis_axes();
                        let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

                        struct AxisDraw {
                            label: &'static str,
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
                                Stroke::new(1.1, a.color.gamma_multiply(0.32)),
                            );
                        }

                        // Origin hub
                        painter.circle_filled(center, 2.6, pal.text_muted);

                        // Positive axes + circular end-cap badges
                        for a in &axes {
                            let tip = center + Vec2::new(a.sx, a.sy) * shaft_r;
                            let front_boost = if a.depth <= 0.0 { 1.0 } else { 0.65 };
                            let col = a.color.gamma_multiply(front_boost);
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

                        let clicked = dial
                            .interact_pointer_pos()
                            .filter(|_| dial.clicked())
                            .and_then(|at| {
                                let dist = |a: &AxisDraw| {
                                    (center + Vec2::new(a.sx, a.sy) * shaft_r).distance(at)
                                };
                                axes.iter()
                                    .min_by(|a, b| dist(a).total_cmp(&dist(b)))
                                    .filter(|a| dist(a) < 14.0)
                            });
                        if let Some(a) = clicked {
                            // A second click on the axis that already faces the viewer flips the view
                            let facing = a.depth < -0.99;
                            actions.push(UiAction::StandardView(match (a.label, facing) {
                                ("X", false) => "right",
                                ("X", true) => "left",
                                ("Y", false) => "back",
                                ("Y", true) => "front",
                                (_, false) => "top",
                                (_, true) => "bottom",
                            }));
                        }
                        dial.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(if ko {
                            "축을 클릭하면 그 방향에서 봅니다 (다시 클릭하면 반대편)"
                        } else {
                            "Click an axis to look along it (again for the opposite side)"
                        });

                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            ui.spacing_mut().button_padding.x = 2.0;
                            for (cmd, lbl, name_ko, name_en) in [
                                ("iso", "ISO", "등각 뷰", "Isometric view"),
                                ("front", "F", "정면 뷰", "Front view"),
                                ("right", "R", "우측면 뷰", "Right view"),
                                ("top", "T", "평면 뷰", "Top view"),
                            ] {
                                let btn = egui::Button::new(RichText::new(lbl).size(11.0))
                                    .min_size(Vec2::new(if cmd == "iso" { 32.0 } else { 25.0 }, 22.0));
                                if ui
                                    .add(btn)
                                    .on_hover_text(if ko { name_ko } else { name_en })
                                    .clicked()
                                {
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
    let pad = if compact { 8.0 } else { 12.0 };
    let pos = egui::pos2(vp_rect.left() + pad, vp_rect.bottom() - pad);
    egui::Area::new(egui::Id::new("kflow_probe_hud"))
        .pivot(egui::Align2::LEFT_BOTTOM)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.hud_fill)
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
                        if ui.small_button("✖").clicked() {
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
    let w = if compact { 168.0f32 } else { 248.0f32 };
    let margin = if compact { 8.0 } else { 12.0 };
    // Anchor by the bottom-right corner so the card never overflows whatever its height
    let pos = egui::pos2(vp_rect.right() - margin, vp_rect.bottom() - margin);
    egui::Area::new(egui::Id::new("kflow_colorbar"))
        .pivot(egui::Align2::RIGHT_BOTTOM)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            Frame::NONE
                .fill(pal.hud_fill)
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
                    let bar_w = w - if compact { 18.0 } else { 22.0 };
                    let (bar_rect, bar_resp) =
                        ui.allocate_exact_size(Vec2::new(bar_w, 12.0), Sense::hover());
                    paint_colormap_bar(ui.painter(), bar_rect, view.colormap, pal);
                    if let Some(hp) = bar_resp.hover_pos() {
                        let t = ((hp.x - bar_rect.left()) / bar_rect.width()).clamp(0.0, 1.0);
                        let (lo, hi) = if view.scale_lock {
                            (view.scale_min, view.scale_max)
                        } else {
                            (v_min, v_max)
                        };
                        let val = lo + (hi - lo) * t;
                        ui.painter().line_segment(
                            [egui::pos2(hp.x, bar_rect.top() - 2.0), egui::pos2(hp.x, bar_rect.bottom() + 2.0)],
                            Stroke::new(1.5, pal.text),
                        );
                        bar_resp.on_hover_text(format!("{} {}", fmt_value(val, hi - lo), view.field.unit()));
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
                        // 5 evenly spaced tick labels under the gradient (3 when compact)
                        let ticks = if compact { 3 } else { 5 };
                        let span = v_max - v_min;
                        let (row_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 14.0), Sense::hover());
                        let painter = ui.painter();
                        for k in 0..ticks {
                            let t = k as f32 / (ticks - 1) as f32;
                            let x = row_rect.left() + t * row_rect.width();
                            painter.line_segment(
                                [egui::pos2(x, row_rect.top() - 3.0), egui::pos2(x, row_rect.top())],
                                Stroke::new(1.0, pal.text_muted),
                            );
                            let align = if k == 0 {
                                egui::Align2::LEFT_TOP
                            } else if k == ticks - 1 {
                                egui::Align2::RIGHT_TOP
                            } else {
                                egui::Align2::CENTER_TOP
                            };
                            painter.text(
                                egui::pos2(x, row_rect.top() + 1.0),
                                align,
                                fmt_value(v_min + span * t, span),
                                egui::FontId::monospace(10.5),
                                if k == 0 || k == ticks - 1 { pal.text } else { pal.text_muted },
                            );
                        }
                        if compact {
                            ui.label(RichText::new(view.field.label(ko)).size(10.0).color(pal.text_faint));
                        }
                    }
                });
        });
}

/// Smooth colormap gradient bar drawn as a single vertex-colored mesh (no banding seams).
fn paint_colormap_bar(painter: &egui::Painter, rect: Rect, cmap: ColormapKind, pal: Palette) {
    let segs = 48usize;
    let mut mesh = egui::Mesh::default();
    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        let rgb = cmap.sample(t);
        let col = Color32::from_rgb(
            (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        );
        let x = rect.left() + t * rect.width();
        mesh.colored_vertex(egui::pos2(x, rect.top()), col);
        mesh.colored_vertex(egui::pos2(x, rect.bottom()), col);
        if s > 0 {
            let i = (s * 2) as u32;
            mesh.add_triangle(i - 2, i - 1, i);
            mesh.add_triangle(i - 1, i + 1, i);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, pal.border_strong),
        egui::StrokeKind::Outside,
    );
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
            ui.label(RichText::new(format!("■ {}", display_name(&probe.name, ko))).size(10.5).color(col));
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
    let values: Vec<f32> = values.into_iter().filter(|v| v.is_finite()).collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).size(11.5).color(pal.text_muted));
        if let Some(last) = values.last() {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(format!("{last:.3}")).monospace().size(11.0).color(color));
            });
        }
    });
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 60.0), Sense::hover());
    let painter = ui.painter_at(rect.expand(1.0));
    painter.rect_filled(rect, CornerRadius::same(6), pal.bg_elevated);
    // Faint horizontal guide lines
    for k in 1..4 {
        let y = rect.top() + rect.height() * k as f32 / 4.0;
        painter.line_segment(
            [egui::pos2(rect.left() + 4.0, y), egui::pos2(rect.right() - 4.0, y)],
            Stroke::new(1.0, pal.border.gamma_multiply(0.6)),
        );
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, pal.border),
        egui::StrokeKind::Inside,
    );
    if values.len() < 2 {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "—",
            egui::FontId::proportional(12.0),
            pal.text_faint,
        );
        return;
    }
    let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (hi - lo).abs().max(1e-4);
    let n = values.len();
    let to_pos = |i: usize, v: f32| {
        let x = rect.left() + 4.0 + (rect.width() - 8.0) * (i as f32 / (n - 1) as f32);
        let y = rect.bottom() - 5.0 - (rect.height() - 10.0) * ((v - lo) / span);
        egui::pos2(x, y)
    };
    let pts: Vec<egui::Pos2> = values.iter().enumerate().map(|(i, &v)| to_pos(i, v)).collect();

    // Soft area fill under the curve
    let mut mesh = egui::Mesh::default();
    let fill_top = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70);
    let fill_bot = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0);
    for (i, p) in pts.iter().enumerate() {
        mesh.colored_vertex(*p, fill_top);
        mesh.colored_vertex(egui::pos2(p.x, rect.bottom() - 2.0), fill_bot);
        if i > 0 {
            let k = (i * 2) as u32;
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k + 1, k);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    if let Some(last) = pts.last() {
        painter.circle_filled(*last, 2.8, color);
    }
    painter.add(egui::Shape::line(pts, Stroke::new(1.8, color)));
    resp.on_hover_text(format!("min {lo:.4} · max {hi:.4} · n = {n}"));
}

/// Collapsible titled card used for every settings / results group. The open state is
/// remembered per card, so users can fold away sections they do not need.
fn card(
    ui: &mut egui::Ui,
    pal: Palette,
    title: &str,
    help_key: Option<&'static str>,
    state: &mut UiState,
    body: impl FnOnce(&mut egui::Ui, &mut UiState),
) {
    let id = ui.make_persistent_id(("kflow_card", title));
    let mut collapse =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, true);
    Frame::NONE
        .fill(pal.bg_card)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(11, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let open = collapse.is_open();
                let hover_txt = if open { "접기 · Collapse" } else { "펼치기 · Expand" };
                let chev = chevron_toggle(ui, open, pal.text_muted, pal.text).on_hover_text(hover_txt);
                let header = ui
                    .add(
                        egui::Button::new(RichText::new(title).strong().size(13.0).color(pal.text))
                            .frame(false),
                    )
                    .on_hover_text(hover_txt);
                if header.clicked() || chev.clicked() {
                    collapse.toggle(ui);
                }
                if let Some(hk) = help_key {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("?").size(11.5).color(pal.text_muted))
                                    .fill(pal.bg_elevated)
                                    .corner_radius(CornerRadius::same(9))
                                    .min_size(Vec2::new(20.0, 18.0)),
                            )
                            .on_hover_text("도움말 · Help")
                            .clicked()
                        {
                            state.active_help = Some(hk);
                        }
                    });
                }
            });
            collapse.show_body_unindented(ui, |ui| {
                ui.add_space(2.0);
                ui.separator();
                ui.add_space(2.0);
                body(ui, state);
            });
        });
    ui.add_space(2.0);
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
            Stroke::new(0.7, pal.border.gamma_multiply(0.65)),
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
                    .fill(pal.caution.gamma_multiply(0.14))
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

            draw_cad_open_ports_card(ui, pal, state, project, actions, ko);

            // Hero Goal-Based Auto-Setup Card
            card(
                ui,
                pal,
                if ko { "🎯 무엇을 분석하고 싶으신가요?" } else { "🎯 What Do You Want to Simulate?" },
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
                                    "🎯 3질문 목적별 자동 설정 열기"
                                } else {
                                    "🎯 Open 3-Question Auto-Setup"
                                })
                                .strong()
                                .size(13.0)
                                .color(pal.on_accent),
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
                                pal.accent.gamma_multiply(0.18)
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
            draw_auto_solve_widget(ui, pal, state, project, actions, ko);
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
                                "🔥 발열·고체 복합열전달(CHT) 시뮬레이션 켜기"
                            } else {
                                "🔥 Enable Heat-Source & Solid CHT Simulation"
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
                            "High fidelity for final reports",
                        ),
                        (
                            GridPreset::Contract,
                            "🏆 수주 납품급 (FP16)",
                            "🏆 Contract (FP16 Max)",
                            "FP16 초고밀도 상용 납품 최고 품질",
                            "FP16 ultra-dense contract deliverable",
                        ),
                    ];
                    for (gp, lko, len, dko, den) in presets {
                        let sel = project.domain.grid_preset == gp;
                        let frame = Frame::NONE
                            .fill(if sel {
                                pal.accent.gamma_multiply(0.18)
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
                    ui.add_space(4.0);
                    let mut hi_prec =
                        project.domain.precision_mode == SolverPrecisionMode::HighPrecisionFp32;
                    if ui
                        .checkbox(
                            &mut hi_prec,
                            if ko {
                                "🎯 학술·수주 검증용 초정밀 물리 엔진 켜기 (D3Q27 Cumulant · FP32)"
                            } else {
                                "🎯 High-Precision Verification Engine (D3Q27 Cumulant · FP32)"
                            },
                        )
                        .on_hover_text(if ko {
                            "27방향 완전 등방성 Cumulant 충돌자 + 단정밀도(FP32) + 2차 곡면 Bouzidi를 활성화해 초고레이놀즈수(Re > 10⁷) 및 항력·박리 오차를 최소화합니다."
                        } else {
                            "Enables 27-velocity Parametrized Cumulant LBM + FP32 + Quadratic Bouzidi for ultra-high Re and benchmark-grade accuracy."
                        })
                        .changed()
                    {
                        project.domain.precision_mode = if hi_prec {
                            SolverPrecisionMode::HighPrecisionFp32
                        } else {
                            SolverPrecisionMode::Balanced
                        };
                        dirty = true;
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
                |ui, state| {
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
                    ui.checkbox(
                        &mut state.show_bottleneck_pins,
                        if ko {
                            "🔴 3D 화면에 병목 위치 핀 표시"
                        } else {
                            "🔴 Show 3D Bottleneck Pins"
                        },
                    );
                },
            );

            ui.add_space(6.0);
            draw_warm_start_widget(ui, pal, project, summary, actions, ko);
            draw_focus_refinement(ui, pal, state, project, summary, actions, ko);

            ui.add_space(6.0);
            draw_auto_optimizer_card(ui, pal, state, project, actions, ko);

            ui.add_space(6.0);
            card(
                ui,
                pal,
                if ko { "📄 고객 납품 보고서 · 내보내기" } else { "📄 Client Report & Export" },
                None,
                state,
                |ui, state| {
                    if ui
                        .add_sized(
                            [ui.available_width(), 34.0],
                            egui::Button::new(
                                RichText::new(if ko {
                                    "📄 고객 납품용 보고서 (HTML5 / 인쇄 PDF)"
                                } else {
                                    "📄 Client Deliverable Report (HTML5 / PDF)"
                                })
                                .strong()
                                .size(12.5)
                                .color(pal.on_accent),
                            )
                            .fill(pal.accent),
                        )
                        .clicked()
                    {
                        actions.push(UiAction::ExportClientHtmlReport);
                    }
                    ui.add_space(5.0);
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
        "🎯 목적별 CAD 자동 설정 마법사"
    } else {
        "🎯 Goal-Based CAD Auto-Setup Wizard"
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
            RichText::new(if ko { "1⃣ 무엇을 분석하나요?" } else { "1⃣ What are you analyzing?" })
                .strong()
                .size(13.0),
        );
        ui.add_space(4.0);
        for goal in SimulationGoal::ALL {
            let sel = state.wizard_goal == goal;
            let frame = Frame::NONE
                .fill(if sel {
                    pal.accent.gamma_multiply(0.20)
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
                "2⃣ 바람/유체 방향과 속도를 선택하세요"
            } else {
                "2⃣ Flow Direction & Speed"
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
                "3⃣ 해석 품질을 선택하세요"
            } else {
                "3⃣ Choose Quality Preset"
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
                        .color(pal.on_accent),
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

/// Button, progress and result of solving the surroundings of the parts on a finer grid.
fn draw_focus_refinement(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &UiState,
    project: &Project,
    summary: &SimulationSummary,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    if project.domain.multiphase_vof || summary.steps < 10 {
        return;
    }
    ui.add_space(4.0);
    if let Some(watch) = &state.roi_watch {
        let p = watch.progress();
        let label = if ko { "정밀 집중 해석" } else { "Focus refinement" };
        progress_bar(ui, pal, p, &format!("{label} {:.0}%", p * 100.0));
        if ui.small_button(if ko { "⏹ 중지" } else { "⏹ Stop" }).clicked() {
            actions.push(UiAction::CancelRoiFocusPass);
        }
        // The solver thread does not wake the window until it is done
        ui.ctx().request_repaint_after(Duration::from_millis(150));
        return;
    }
    let ratio = if project.domain.amr_levels >= 2 { 4 } else { 2 };
    let label = if ko {
        format!("🔍 부품 주변 {ratio}배 정밀 집중 해석")
    } else {
        format!("🔍 Refine {ratio}× around the parts")
    };
    let button = egui::Button::new(RichText::new(label).strong().color(pal.accent))
        .fill(pal.accent_soft)
        .stroke(Stroke::new(1.0, pal.accent));
    if ui
        .add_sized([ui.available_width(), 28.0], button)
        .on_hover_text(if ko {
            "부품과 후류 주변만 촘촘한 격자로 정상 상태까지 다시 풀어 힘과 유속을 더 정확하게 구합니다.\n전체 유동이 정상 상태가 된 뒤에 실행하세요. 격자에 따라 몇 초에서 1분 정도 걸립니다."
        } else {
            "Solves only the surroundings and the wake of the parts again on a finer grid until the flow is steady, for more accurate forces and speeds.\nRun it once the whole flow is steady. Takes from seconds to about a minute."
        })
        .clicked()
    {
        actions.push(UiAction::RunRoiFocusPass);
    }
    if let Some(info) = &state.last_roi_info {
        ui.label(RichText::new(info).size(10.5).color(pal.safe));
    }
}

/// 1-Click Auto-Solve Hero Card (`Warmup → Stabilizing → TimeAveraging → Completed`).
fn draw_auto_solve_widget(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &mut UiState,
    project: &Project,
    actions: &mut Vec<UiAction>,
    ko: bool,
) {
    let refining = state.roi_watch.as_ref().map(|w| w.progress());
    let active_phase = state.auto_solve.as_ref().map(|a| match a.phase {
        // The refinement counts from 0 again: it can take longer than everything before it
        AutoSolvePhase::Refining => (a.phase, refining.unwrap_or(0.0)),
        phase => (phase, a.progress()),
    });
    if refining.is_some() {
        ui.ctx().request_repaint_after(Duration::from_millis(150));
    }
    Frame::NONE
        .fill(pal.accent.gamma_multiply(0.12))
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
                progress_bar(ui, pal, prog, &format!("{:.0}%", prog * 100.0));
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
                            .color(pal.on_accent),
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

/// 1-Click Multi-Grid Warm-Start Upgrade (`Fast -> Standard -> Fine -> Ultra -> Contract`) without resetting to zero.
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
        GridPreset::Ultra => Some(GridPreset::Contract),
        GridPreset::Contract | GridPreset::Custom => None,
    };
    let Some(next) = next_grid else {
        return;
    };
    if summary.steps < 10 {
        return;
    }

    Frame::NONE
        .fill(pal.safe.gamma_multiply(0.11))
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
                        .color(pal.on_accent),
                    )
                    .fill(pal.safe),
                )
                .clicked()
            {
                actions.push(UiAction::WarmStartRefine(next));
            }
        });
}

/// Plain-Language Verdict Card + Numerical Confidence Score Gauge (`0–100%`) + QA Sign-Off Grade.
fn draw_confidence_verdict_card(
    ui: &mut egui::Ui,
    pal: Palette,
    summary: &SimulationSummary,
    ko: bool,
) {
    let v_col = verdict_color(summary.overall_verdict, pal);
    Frame::NONE
        .fill(v_col.gamma_multiply(0.14))
        .stroke(Stroke::new(1.5, v_col))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(format!("●  {}", summary.overall_verdict.label(ko)))
                    .strong()
                    .size(15.0)
                    .color(v_col),
            );
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let conf = summary.confidence_pct;
                let c_col = if conf >= 80.0 {
                    pal.safe
                } else if conf >= 55.0 {
                    pal.caution
                } else {
                    pal.text_muted
                };
                Frame::NONE
                    .fill(c_col.gamma_multiply(0.20))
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
                let g_col = if summary.sign_off.grade.starts_with('A')
                    || summary.sign_off.grade.starts_with('B')
                {
                    pal.safe
                } else {
                    pal.caution
                };
                let qa_tip = {
                    let items = if ko {
                        &summary.sign_off.checks_ko
                    } else {
                        &summary.sign_off.checks_en
                    };
                    items
                        .iter()
                        .map(|(ok, txt)| format!("{} {}", if *ok { "✓" } else { "⚠" }, txt))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                Frame::NONE
                    .fill(g_col.gamma_multiply(0.18))
                    .stroke(Stroke::new(1.0, g_col))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(7, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("QA {}", summary.sign_off.grade))
                                .strong()
                                .size(11.0)
                                .color(g_col),
                        )
                        .on_hover_text(qa_tip);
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
                            format!("기준안 A: {} ({})", display_name(&base.label, true), base.grid_label)
                        } else {
                            format!("Baseline A: {} ({})", display_name(&base.label, false), base.grid_label)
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


/// Tooltip text with an optional keyboard shortcut hint suffix.
fn tip(ko: bool, text_ko: &str, text_en: &str, shortcut: &str) -> String {
    let t = if ko { text_ko } else { text_en };
    if shortcut.is_empty() {
        t.to_string()
    } else {
        format!("{t}  ({shortcut})")
    }
}

/// Square, icon-only toolbar button with tooltip; `active` renders it as a toggled-on chip.
fn toolbar_icon(
    ui: &mut egui::Ui,
    pal: Palette,
    icon: &str,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(icon)
            .size(14.0)
            .color(if active { pal.on_accent } else { pal.text }),
    )
    .fill(if active { pal.accent } else { pal.bg_elevated })
    .min_size(Vec2::new(28.0, 26.0));
    ui.add(btn).on_hover_text(tooltip)
}

/// Toolbar button that shows `icon label` normally and just the icon in compact layouts.
fn toolbar_button(
    ui: &mut egui::Ui,
    pal: Palette,
    icon: &str,
    label: &str,
    compact: bool,
    tooltip: &str,
) -> egui::Response {
    let text = if compact {
        icon.to_string()
    } else {
        format!("{icon} {label}")
    };
    let btn = egui::Button::new(RichText::new(text).color(pal.text))
        .fill(pal.bg_elevated)
        .min_size(Vec2::new(28.0, 26.0));
    ui.add(btn).on_hover_text(tooltip)
}

/// Thin vertical divider between toolbar groups.
/// Progress bar whose text stays readable at every fill level.
fn progress_bar(ui: &mut egui::Ui, pal: Palette, frac: f32, text: &str) {
    let size = Vec2::new(ui.available_width(), 18.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let radius = CornerRadius::same(5);
    let painter = ui.painter();
    painter.rect(
        rect,
        radius,
        pal.bg_app,
        Stroke::new(1.0, pal.border),
        egui::StrokeKind::Inside,
    );
    let mut fill = rect;
    fill.set_width(rect.width() * frac.clamp(0.0, 1.0));
    painter
        .with_clip_rect(fill.intersect(ui.clip_rect()))
        .rect_filled(rect, radius, pal.accent.gamma_multiply(0.45));
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        text,
        egui::FontId::proportional(11.5),
        pal.text,
    );
    resp.widget_info(|| {
        let mut info = egui::WidgetInfo::labeled(egui::WidgetType::ProgressIndicator, true, text);
        info.value = Some(frac as f64);
        info
    });
}

/// Upper limit of solver steps for each case of a study.
fn step_limit_slider(ui: &mut egui::Ui, steps: &mut usize, ko: bool) {
    let hint = if ko {
        "각 경우를 유동이 정상 상태가 될 때까지 풉니다. 이 스텝 수에 이르면 정상 상태가 아니어도 멈춥니다."
    } else {
        "Every case is solved until the flow is steady. At this many steps it stops anyway."
    };
    ui.label(if ko { "최대 스텝" } else { "Step limit" }).on_hover_text(hint);
    ui.add(
        egui::Slider::new(steps, 500..=20_000)
            .logarithmic(true)
            .step_by(100.0),
    )
    .on_hover_text(hint);
}

/// Explains the "≈" in front of values of cases that had not become steady.
fn unsteady_note(ui: &mut egui::Ui, pal: Palette, all_steady: bool, ko: bool) {
    if !all_steady {
        ui.label(
            RichText::new(if ko {
                "≈ 최대 스텝까지 정상 상태가 되지 않은 값 (자유표면·주기 유동이거나 스텝 부족)"
            } else {
                "≈ not steady at the step limit (free surface, periodic flow, or too few steps)"
            })
            .size(10.5)
            .color(pal.caution),
        );
    }
}

fn toolbar_divider(ui: &mut egui::Ui, pal: Palette) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(9.0, 20.0), Sense::hover());
    ui.painter().line_segment(
        [rect.center_top(), rect.center_bottom()],
        Stroke::new(1.0, pal.border_strong),
    );
}

/// Bottom status bar: run state, solver telemetry, performance, background jobs & messages.
fn draw_status_bar(
    ui: &mut egui::Ui,
    pal: Palette,
    state: &UiState,
    summary: &SimulationSummary,
    ko: bool,
) {
    egui::Panel::bottom("kflow_status_bar")
        .frame(
            Frame::NONE
                .fill(pal.bg_panel)
                .inner_margin(Margin::symmetric(12, 4))
                .stroke(Stroke::new(1.0, pal.border)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let (dot_col, run_lbl) = if state.replay_pos.is_some() {
                    (
                        pal.caution,
                        if state.running {
                            if ko { "기록 재생" } else { "Replaying" }
                        } else if ko {
                            "기록 보기"
                        } else {
                            "Replay paused"
                        },
                    )
                } else if state.running {
                    (pal.safe, if ko { "실행 중" } else { "Running" })
                } else if summary.converged {
                    (pal.accent, if ko { "수렴 완료" } else { "Converged" })
                } else {
                    (pal.text_faint, if ko { "일시정지" } else { "Paused" })
                };
                ui.label(RichText::new("●").size(11.0).color(dot_col));
                ui.label(RichText::new(run_lbl).size(11.5).strong().color(pal.text));
                let mono = |t: String| RichText::new(t).monospace().size(11.0).color(pal.text_muted);
                if state.replay_pos.is_some() {
                    ui.label(
                        RichText::new(format!("⏪ Step {} / {}", state.replay_step, summary.steps))
                            .monospace()
                            .size(11.0)
                            .color(pal.caution),
                    )
                    .on_hover_text(if ko {
                        "기록된 프레임을 보고 있습니다 (End: 실시간으로 복귀)"
                    } else {
                        "Viewing a recorded frame (End: back to live)"
                    });
                } else {
                    ui.label(mono(format!("Step {}", summary.steps)))
                        .on_hover_text(if ko { "누적 LBM 스텝" } else { "Accumulated LBM steps" });
                }
                ui.label(mono(format!("▷ {}", crate::playback::fmt_speed(state.playback_speed))))
                    .on_hover_text(if ko { "재생 속도 ( [ / ] )" } else { "Playback speed ( [ / ] )" });
                ui.label(mono(format!("t = {:.2} s", summary.sim_time_s)))
                    .on_hover_text(if ko { "물리 시뮬레이션 시간" } else { "Physical simulated time" });
                ui.label(mono(format!(
                    "{}×{}×{} · Δx {:.2} mm",
                    summary.grid_dims[0], summary.grid_dims[1], summary.grid_dims[2], summary.cell_size_mm
                )))
                .on_hover_text(if ko { "계산 격자 · 셀 크기" } else { "Grid dimensions · cell size" });
                ui.label(mono(summary.backend_name.clone()));
                if summary.steps > 0 {
                    let conf = summary.confidence_pct;
                    let conf_col = if conf >= 75.0 {
                        pal.safe
                    } else if conf >= 45.0 {
                        pal.caution
                    } else {
                        pal.critical
                    };
                    ui.label(
                        RichText::new(if ko {
                            format!("신뢰도 {conf:.0}%")
                        } else {
                            format!("Conf {conf:.0}%")
                        })
                        .monospace()
                        .size(11.0)
                        .strong()
                        .color(conf_col),
                    )
                    .on_hover_text(if ko {
                        "해석 신뢰도 점수 (수렴도 · 격자 y+ · 도메인 여백 종합)"
                    } else {
                        "Simulation confidence score (convergence, y+, and domain clearance)"
                    });
                }

                if let (Some(kind), Some((done, total))) = (state.worker_busy, state.worker_progress) {
                    let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                    let lbl = match kind {
                        "sweep" => if ko { "스윕" } else { "Sweep" },
                        "opt" => if ko { "자동 최적화" } else { "Auto-Opt" },
                        _ => if ko { "격자 검증" } else { "Grid study" },
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(110.0)
                            .desired_height(12.0)
                            .text(RichText::new(format!("{lbl} {done}/{total}")).size(10.0)),
                    );
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    ui.label(RichText::new(if ko { "F1 단축키" } else { "F1 shortcuts" }).size(11.0).color(pal.text_faint));
                    if let Some(port) = state.bridge_port {
                        ui.label(
                            RichText::new(format!("MCP :{port}"))
                                .monospace()
                                .size(11.0)
                                .color(pal.accent),
                        )
                        .on_hover_text(if ko {
                            "AI 에이전트(MCP) 브리지가 이 창의 시뮬레이션을 제어할 수 있습니다"
                        } else {
                            "AI agents (MCP) can drive this window's simulation via the bridge"
                        });
                    }
                    if state.frame_ms > 0.0 {
                        let fps = 1000.0 / state.frame_ms.max(0.1);
                        let perf = if state.running
                            && state.replay_pos.is_none()
                            && state.steps_per_sec > 0.0
                        {
                            format!("{fps:.0} fps · {:.0} steps/s", state.steps_per_sec)
                        } else {
                            format!("{fps:.0} fps")
                        };
                        ui.label(mono(perf)).on_hover_text(format!(
                            "{}: {:.1} ms\n{}: {:.1} ms",
                            if ko { "프레임 시간" } else { "Frame time" },
                            state.frame_ms,
                            if ko { "3D 지오메트리 재생성" } else { "3D geometry rebuild" },
                            state.geom_build_ms
                        ));
                    }
                    if !state.status_banner.is_empty() {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&state.status_banner).size(11.5).color(pal.text),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&state.status_banner);
                    }
                });
            });
        });
}

/// Numbered 6-step workflow stepper (2 rows × 3) with descriptive tooltips.
fn draw_wizard_stepper(ui: &mut egui::Ui, pal: Palette, state: &mut UiState, ko: bool) {
    let cols = 3usize;
    let gap = 4.0;
    let w = ((ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32).max(60.0);
    let cur = state.step as usize;
    egui::Grid::new("wizard_nav_grid")
        .num_columns(cols)
        .spacing([gap, gap])
        .striped(false)
        .show(ui, |ui| {
            for (i, step) in WizardStep::ALL.iter().enumerate() {
                let active = state.step == *step;
                let done = i < cur;
                let (fill, fg, stroke) = if active {
                    (pal.accent, pal.on_accent, Stroke::new(1.0, pal.accent))
                } else if done {
                    (pal.accent_soft, pal.text, Stroke::new(1.0, pal.accent.gamma_multiply(0.5)))
                } else {
                    (pal.bg_card, pal.text_muted, Stroke::new(1.0, pal.border))
                };
                let btn = egui::Button::new(RichText::new(step.label(ko)).size(12.0).color(fg))
                    .fill(fill)
                    .stroke(stroke)
                    .min_size(Vec2::new(w, 28.0));
                if ui
                    .add(btn)
                    .on_hover_text(format!("{}  (Ctrl+{})", step.description(ko), i + 1))
                    .clicked()
                {
                    state.step = *step;
                }
                if i % cols == cols - 1 {
                    ui.end_row();
                }
            }
        });
}

/// Previous / next navigation and step position indicator at the bottom of the sidebar.
fn draw_wizard_footer(ui: &mut egui::Ui, pal: Palette, state: &mut UiState, ko: bool) {
    let idx = state.step as usize;
    let n = WizardStep::ALL.len();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(idx > 0, egui::Button::new(if ko { "◀ 이전" } else { "◀ Back" }))
            .clicked()
        {
            state.step = WizardStep::ALL[idx - 1];
        }
        ui.label(
            RichText::new(format!("{} / {n}", idx + 1))
                .monospace()
                .size(11.0)
                .color(pal.text_faint),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let next_btn = egui::Button::new(
                RichText::new(if ko { "다음 ▶" } else { "Next ▶" }).color(pal.on_accent),
            )
            .fill(pal.accent);
            if ui.add_enabled(idx + 1 < n, next_btn).clicked() {
                state.step = WizardStep::ALL[idx + 1];
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs Auto-Solve against a made-up flow; returns the steps where averaging starts and ends.
    fn auto_solve(mut s: SimulationSummary, per_step: f32, converges_at: f32) -> (u64, u64) {
        let mut auto = AutoSolveState::new(&s);
        let (mut averaging_at, mut last) = (0, 0.0);
        for _ in 0..10_000 {
            s.steps += 20;
            s.flow_throughs += 20.0 * per_step;
            s.avg_samples += 1;
            s.converged = s.flow_throughs >= converges_at;
            let event = auto.advance(&s);
            assert!(auto.progress() >= last, "progress went backwards");
            last = auto.progress();
            match event {
                AutoSolveEvent::StartAveraging => {
                    averaging_at = s.steps;
                    s.avg_samples = 0;
                }
                AutoSolveEvent::Finished => return (averaging_at, s.steps),
                AutoSolveEvent::None => {}
            }
        }
        panic!("never finished");
    }

    fn summary_64() -> SimulationSummary {
        let mut p = Project::default();
        p.domain.grid_preset = GridPreset::Custom;
        p.domain.custom_cells = [16, 8, 8];
        let mut s = kflow_solver::SimulationEngine::new_cpu(&p).summary(&p);
        s.grid_dims = [64, 32, 32];
        s
    }

    #[test]
    fn auto_solve_waits_for_the_flow_to_cross_the_domain() {
        let per_step = 1.0 / 600.0;
        // A small residual does not count before the first crossing
        let (avg, end) = auto_solve(summary_64(), per_step, 0.0);
        assert!((600..700).contains(&avg) && end >= avg + 300, "{avg} {end}");
        // Unsteady flow: averaging starts after three crossings
        let (avg, _) = auto_solve(summary_64(), per_step, f32::MAX);
        assert!((1800..1900).contains(&avg), "{avg}");
        // Resting fluid still finishes
        let (_, end) = auto_solve(summary_64(), 0.0, f32::MAX);
        assert!(end < 4000, "{end}");
        // Continuing a developed run is shorter
        let mut s = summary_64();
        (s.steps, s.flow_throughs) = (3000, 5.0);
        let (_, end) = auto_solve(s, per_step, 0.0);
        assert!(end - 3000 < 500, "{end}");
    }
}
