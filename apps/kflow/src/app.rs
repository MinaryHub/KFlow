//! Native cross-platform winit + wgpu + egui application loop for Windows, macOS, Linux, and Android.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use kflow_kreate::{
    read_kreate_or_cad_file, KreateBridgeClient, KreateSessionLink, SessionEvent,
};
use kflow_mcp_core::bridge::{BridgeRequest, BridgeServer};
use kflow_mcp_core::{execute_on_parts, run_report, run_study, Host, RunRequest};
use kflow_model::{display_name, preset_by_id, Project};
use kflow_render::{
    build_scene_geometry, render_png_with_device, DrawOptions, OrbitCamera, SceneGeometryBuffers,
    ViewportRenderer, ViewportSettings,
};
use kflow_solver::{
    encode_png_base64, export_client_html_report, export_colored_mesh_obj, export_grid_study_csv,
    export_line_rake_csv, export_markdown_report, export_probe_history_csv, export_slice_csv,
    export_sweep_csv, export_vti_xml, export_vtk, load_checkpoint_file, probe_at_point,
    run_auto_design_optimizer, run_grid_independence_study, run_parametric_sweep_with_progress,
    save_checkpoint_file, DesignCandidateRow, GridStudyRow,
    ProbeHistoryPoint, ResidualPoint, RoiRefinementResult, SimulationEngine, SimulationSummary,
    SweepRow, MAX_CASE_STEPS,
};
use kflow_updater::{
    check_for_update, cleanup_previous_update, download_and_install_update_with_options,
    is_current_exe_auto_install_eligible, open_release_page, relaunch_binary,
    trigger_android_apk_install, InstallOutcome, ReleaseInfo, UpdateCheck, UpdaterPrefs,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowId};

use crate::playback::{FrameRecorder, ViewPrefs};
use crate::theme::{apply_theme, apply_theme_mode, install_fonts, Palette};
use crate::ui::{
    draw_shell, viewport_bucket_size, viewport_pixel_size, AutoSolveEvent, AutoSolvePhase,
    AutoSolveState, BaselineSnapshot, EasyStep, ExitChoice, UiAction, UiState, UpdateUiStatus,
};
use crate::worker::{
    BatchDone, BatchJob, EngineSlot, RoiWatch, SharedGpu, SolverWorker, WorkerLost,
};

/// Shortest pause between two live batches: the picture changes at most ~30 times per second.
const MIN_BATCH_INTERVAL: Duration = Duration::from_millis(33);
/// Longest time the live solver runs before it reports back (keeps the view fluid).
const LIVE_BATCH_SECS: f32 = 0.06;
/// Batch length while Auto-Solve runs flat out.
const AUTO_BATCH_SECS: f32 = 0.12;
/// Longest batch when the window is so slow that short ones would leave the solver idle.
const MAX_BATCH_SECS: f32 = 0.4;
/// Batch length while the user is changing the view, so that edits show up quickly.
const EDIT_BATCH_SECS: f32 = 0.015;
/// Batches that may crash in a row before the solver stops retrying the project.
const MAX_WORKER_FAILURES: u32 = 2;

#[derive(Debug)]
pub enum UserWake {
    /// The solver thread finished a batch.
    SolverBatch,
    BridgeRequest,
    WorkerUpdate,
}

enum WorkerMessage {
    SweepProgress(usize, usize),
    SweepDone {
        rows: Vec<SweepRow>,
        cancelled: bool,
    },
    GridProgress(usize, usize),
    GridDone {
        rows: Vec<GridStudyRow>,
        cancelled: bool,
    },
    OptProgress(usize, usize),
    OptDone {
        rows: Vec<DesignCandidateRow>,
        cancelled: bool,
    },
}

enum UpdateWorkerMessage {
    CheckDone {
        silent: bool,
        result: Result<UpdateCheck, String>,
    },
    DownloadProgress {
        downloaded: u64,
        total: Option<u64>,
    },
    InstallDone {
        release: ReleaseInfo,
        silent: bool,
        result: Result<InstallOutcome, String>,
    },
}

struct ViewportTarget {
    _texture: wgpu::Texture,
    render_view: wgpu::TextureView,
    egui_id: egui::TextureId,
    size: (u32, u32),
}

impl ViewportTarget {
    fn new(
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) -> Self {
        let size = (width.max(64), height.max(64));
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kflow viewport target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ViewportRenderer::TARGET_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[ViewportRenderer::SAMPLED_FORMAT],
        });
        let render_view = texture.create_view(&Default::default());
        let sampled_view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(ViewportRenderer::SAMPLED_FORMAT),
            ..Default::default()
        });
        let egui_id =
            egui_renderer.register_native_texture(device, &sampled_view, wgpu::FilterMode::Linear);
        Self {
            _texture: texture,
            render_view,
            egui_id,
            size,
        }
    }

    fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        // `width`/`height` are already bucketed (multiples of 64 px) by `viewport_bucket_size`,
        // so small window resizes re-use the texture; the renderer only draws the live region.
        let wanted = (width.max(64), height.max(64));
        if wanted != self.size {
            egui_renderer.free_texture(&self.egui_id);
            *self = Self::new(device, egui_renderer, wanted.0, wanted.1);
        }
    }
}

struct GfxState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    software_gpu: bool,
    /// Set by wgpu when the device is gone (driver reset, GPU unplugged).
    lost: Arc<AtomicBool>,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    vp_renderer: ViewportRenderer,
    vp_target: ViewportTarget,
}

impl GfxState {
    /// Opens the GPU for `window`, falling back to a software adapter where there is no GPU.
    fn new(window: Arc<Window>, egui_ctx: &egui::Context) -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc.with_env());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let request = |force_fallback_adapter| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter,
            }))
        };
        let adapter = request(false)
            .or_else(|_| request(true))
            .map_err(|e| e.to_string())?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kflow device"),
            required_features: wgpu::Features::empty(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let lost = Arc::new(AtomicBool::new(false));
        let flag = lost.clone();
        device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::Relaxed));

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        // egui blends text and translucent panels as designed only on a non-sRGB format
        let format = egui_wgpu::preferred_framebuffer_format(&caps.formats)
            .map_err(|e| format!("the GPU cannot draw to this window: {e}"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let mut egui_renderer =
            egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let vp_renderer = ViewportRenderer::new(&device);
        let vp_target = ViewportTarget::new(&device, &mut egui_renderer, 960, 640);
        Ok(Self {
            window,
            surface,
            config,
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            software_gpu: info.device_type == wgpu::DeviceType::Cpu,
            lost,
            egui_state,
            egui_renderer,
            vp_renderer,
            vp_target,
        })
    }
}

/// A simulation that an MCP client asked for and that runs in the window's own solver.
struct RemoteRun {
    req: BridgeRequest,
    /// Steps still to do.
    left: usize,
    until_converged: bool,
}

/// Runs MCP tools with the window's graphics device.
struct WindowHost {
    solver_gpu: Option<SharedGpu>,
    viewport: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)>,
    /// The tool replaced the solver.
    replaced: Cell<bool>,
}

impl Host for WindowHost {
    fn new_engine(&self, project: &Project) -> SimulationEngine {
        self.replaced.set(true);
        SimulationEngine::new(project, self.solver_gpu.clone())
    }

    fn render_png(
        &self,
        project: &Project,
        engine: &SimulationEngine,
        view: &ViewportSettings,
        camera: &OrbitCamera,
        size: [u32; 2],
    ) -> Result<Vec<u8>, String> {
        let (grid, fields, [w, h]) = (engine.grid(), engine.fields(), size);
        match &self.viewport {
            Some((device, queue)) => {
                render_png_with_device(device, queue, project, grid, fields, view, camera, w, h)
            }
            None => kflow_render::render_headless_png(project, grid, fields, view, camera, w, h),
        }
    }
}

pub struct KFlowApp {
    proxy: EventLoopProxy<UserWake>,
    egui_ctx: egui::Context,
    palette: Palette,
    gfx: Option<GfxState>,
    project: Project,
    undo_stack: Vec<Project>,
    redo_stack: Vec<Project>,
    /// The solver; empty while `solver` works on a batch.
    engine: EngineSlot,
    solver: SolverWorker,
    /// Consecutive batches that ended in a panic.
    worker_failures: u32,
    summary: SimulationSummary,
    /// Histories as of the last finished batch, for drawing while the engine is away.
    shown_history: Vec<ResidualPoint>,
    shown_probe_history: Vec<ProbeHistoryPoint>,
    view: ViewportSettings,
    camera: OrbitCamera,
    ui_state: UiState,
    cached_geom: Option<SceneGeometryBuffers>,
    /// Immediate static-geometry rebuild requested (user edits, view option changes).
    geom_dirty: bool,
    /// The grid was replaced: draw nothing until its geometry is ready.
    scene_replaced: bool,
    /// Solver fields advanced; static geometry rebuild may be throttled while running.
    fields_dirty: bool,
    last_static_build: Instant,
    last_static_build_cost: Duration,
    /// Committed project state used as the undo base (avoids cloning the project every frame).
    undo_base: Project,
    /// Solver rebuild deferred until the pointer is released (debounces slider / drag edits).
    pending_rebuild: bool,
    pending_undo_snapshot: Option<Project>,
    /// Visual animation clock [s]: advances by `real dt × playback speed` while animating.
    anim_clock: f32,
    /// Fractional solver steps owed to the live run.
    step_accum: f32,
    last_accum_at: Instant,
    last_batch_at: Instant,
    /// When the live run is due for its next batch.
    next_batch_at: Option<Instant>,
    /// Smoothed solver time per step [s] (0 = not measured yet).
    secs_per_step: f32,
    /// Steps requested by "step once" / frame stepping.
    step_request: usize,
    /// How long finished batches wait for the window on average.
    batch_idle_secs: f32,
    reset_avg_request: bool,
    /// Fine steps of a requested focus refinement.
    roi_request: bool,
    /// The line profile needs resampling although nothing else changed.
    rake_dirty: bool,
    /// Recorded field snapshots for slow-motion replay / frame stepping.
    recorder: FrameRecorder,
    /// Replay cursor (fractional recorded-frame index); `None` = live solver state.
    replay_pos: Option<f32>,
    /// Last persisted visualization / playback preferences.
    saved_prefs: ViewPrefs,
    last_frame_at: Instant,
    /// Next time egui asked to be repainted (tooltips, animations, cursor blink).
    next_repaint_at: Option<Instant>,
    bridge: Option<BridgeServer>,
    /// Requests of MCP clients that wait for the running one.
    remote_queue: VecDeque<BridgeRequest>,
    remote_run: Option<RemoteRun>,
    kreate_session: Option<KreateSessionLink>,
    initial_file: Option<PathBuf>,
    worker_rx: Option<mpsc::Receiver<WorkerMessage>>,
    worker_cancel: Arc<AtomicBool>,
    update_rx: Option<mpsc::Receiver<UpdateWorkerMessage>>,
    update_cancel: Arc<AtomicBool>,
    last_update_check_at: Instant,
    update_check_interval: Duration,
    pending_exit: bool,
    /// The project as last saved, opened or loaded; anything else is unsaved work.
    saved_project: Project,
    /// File the project was last opened from or saved to.
    project_path: Option<PathBuf>,
    /// Updated program to start once the unsaved-changes question is answered.
    relaunch: Option<PathBuf>,
    window_title: String,
}

impl KFlowApp {
    pub fn new(proxy: EventLoopProxy<UserWake>, initial_file: Option<PathBuf>) -> Self {
        cleanup_previous_update();
        let updater_prefs = UpdaterPrefs::load();
        let saved_prefs = ViewPrefs::load();

        let project = Project::default();
        let engine = SimulationEngine::new_cpu(&project);
        let summary = engine.summary(&project);
        let solver = Self::spawn_solver(&proxy);
        let mut camera = OrbitCamera::default();
        camera.fit_bounds(project.domain.min, project.domain.max);

        let egui_ctx = egui::Context::default();
        install_fonts(&egui_ctx);
        let palette = apply_theme(&egui_ctx, saved_prefs.dark);

        let mut ui_state = UiState {
            auto_update_check: updater_prefs.auto_check_on_startup,
            auto_install_updates: updater_prefs.auto_install_updates,
            update_last_checked_unix: updater_prefs.last_checked_unix,
            skipped_update_tag: updater_prefs.skipped_version.clone(),
            ..UiState::default()
        };

        let wake_proxy = proxy.clone();
        let bridge = match BridgeServer::start(move || {
            let _ = wake_proxy.send_event(UserWake::BridgeRequest);
        }) {
            Ok(b) => {
                ui_state.bridge_port = Some(b.port);
                Some(b)
            }
            Err(_) => None,
        };

        let undo_base = project.clone();
        let saved_project = project.clone();
        let update_check_interval = Duration::from_secs(updater_prefs.check_interval_secs());
        let mut app = Self {
            proxy,
            egui_ctx,
            palette,
            gfx: None,
            project,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            engine: EngineSlot::new(engine),
            solver,
            worker_failures: 0,
            summary,
            shown_history: Vec::new(),
            shown_probe_history: Vec::new(),
            view: ViewportSettings::default(),
            camera,
            ui_state,
            cached_geom: None,
            geom_dirty: true,
            scene_replaced: true,
            fields_dirty: false,
            last_static_build: Instant::now(),
            last_static_build_cost: Duration::ZERO,
            undo_base,
            pending_rebuild: false,
            pending_undo_snapshot: None,
            anim_clock: 0.0,
            step_accum: 0.0,
            last_accum_at: Instant::now(),
            last_batch_at: Instant::now(),
            next_batch_at: None,
            secs_per_step: 0.0,
            step_request: 0,
            batch_idle_secs: 0.0,
            reset_avg_request: false,
            roi_request: false,
            rake_dirty: false,
            recorder: FrameRecorder::new(if cfg!(target_os = "android") {
                48 << 20
            } else {
                160 << 20
            }),
            replay_pos: None,
            saved_prefs,
            last_frame_at: Instant::now(),
            next_repaint_at: None,
            bridge,
            remote_queue: VecDeque::new(),
            remote_run: None,
            kreate_session: None,
            initial_file,
            worker_rx: None,
            worker_cancel: Arc::new(AtomicBool::new(false)),
            update_rx: None,
            update_cancel: Arc::new(AtomicBool::new(false)),
            last_update_check_at: Instant::now(),
            update_check_interval,
            pending_exit: false,
            saved_project,
            project_path: None,
            relaunch: None,
            window_title: String::new(),
        };

        app.saved_prefs.apply(&mut app.ui_state, &mut app.view);
        app.say(
            "프리셋이 준비되었습니다 — '원클릭 자동 해석' 또는 실시간 3D 유동을 확인하세요.",
            "Preset ready — try one-click auto solve or watch the live 3D flow.",
        );
        app.reset_recorder();
        if updater_prefs.auto_check_on_startup {
            app.start_update_check(true);
        }
        app
    }

    /// Without a window there is nothing to run: say why and quit instead of crashing.
    fn fail_startup(&mut self, event_loop: &ActiveEventLoop, reason: &str) {
        tracing::error!("cannot open the KFlow window: {reason}");
        show_fatal_error(self.ui_state.lang.is_ko(), reason);
        event_loop.exit();
    }

    /// Clears the replay timeline (new solver / reset) and records the initial state.
    fn reset_recorder(&mut self) {
        self.replay_pos = None;
        self.step_accum = 0.0;
        self.recorder
            .clear(self.ui_state.steps_per_frame.max(1) as u64 * 2);
        self.recorder
            .maybe_capture(self.engine.step_count(), self.engine.fields());
    }

    fn spawn_solver(proxy: &EventLoopProxy<UserWake>) -> SolverWorker {
        let proxy = proxy.clone();
        SolverWorker::spawn(move || {
            let _ = proxy.send_event(UserWake::SolverBatch);
        })
    }

    /// The window's device for the solver; none when it is a software rasteriser, on which the
    /// compute shaders are much slower than the CPU solver.
    fn shared_gpu(&self) -> Option<SharedGpu> {
        self.gfx
            .as_ref()
            .filter(|g| !g.software_gpu)
            .map(|g| (g.device.clone(), g.queue.clone(), g.adapter_name.clone()))
    }

    /// Shows a status message in the UI language.
    fn say(&mut self, ko: impl Into<String>, en: impl Into<String>) {
        self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
            ko.into()
        } else {
            en.into()
        };
    }

    /// Waits for the running batch, so that the engine can be used directly.
    ///
    /// A focus refinement can take many seconds and is stopped.
    fn settle(&mut self) {
        self.stop_refinement();
        if let Some(res) = self.solver.wait() {
            self.finish_batch(res);
        }
    }

    fn stop_refinement(&self) {
        if let Some(watch) = &self.ui_state.roi_watch {
            watch.cancel();
        }
    }

    /// Ends the running batch without using its result (the solver is about to be replaced).
    fn discard_batch(&mut self) {
        self.stop_refinement();
        self.ui_state.roi_watch = None;
        if matches!(self.solver.wait(), Some(Err(WorkerLost))) {
            self.solver = Self::spawn_solver(&self.proxy);
        }
    }

    /// Takes a finished batch back and starts the next one when something is due.
    fn pump_solver(&mut self) {
        if let Some(res) = self.solver.poll() {
            self.finish_batch(res);
        }
        self.start_batch();
    }

    /// Hands the engine to the solver thread when stepping or new geometry is due.
    fn start_batch(&mut self) {
        self.next_batch_at = None;
        let now = Instant::now();
        let since_accum = now.duration_since(self.last_accum_at).as_secs_f32();
        if self.solver.busy()
            || self.gfx.is_none()
            || self.worker_failures >= MAX_WORKER_FAILURES
        {
            return;
        }

        let live = self.ui_state.running && !self.pending_rebuild && self.replay_pos.is_none();
        let auto = self.ui_state.auto_solve_active();
        let remote = self.remote_run.as_ref().map(|run| run.left);
        let mut steps = std::mem::take(&mut self.step_request);
        self.last_accum_at = now;
        if live || remote.is_some() {
            let budget = if self.geom_dirty {
                EDIT_BATCH_SECS
            } else if auto || remote.is_some() {
                (2.0 * self.batch_idle_secs).clamp(AUTO_BATCH_SECS, MAX_BATCH_SECS)
            } else {
                LIVE_BATCH_SECS
            };
            let max_steps = if self.secs_per_step > 0.0 {
                (budget / self.secs_per_step).clamp(1.0, 512.0) as usize
            } else {
                self.ui_state.steps_per_frame.max(1)
            };
            if let Some(left) = remote {
                steps += max_steps.min(left);
            } else if auto {
                steps += max_steps;
            } else {
                let rate = if self.ui_state.sync_solver_speed {
                    self.ui_state.playback_speed
                } else {
                    1.0
                };
                // "Steps per frame" refers to a 60 Hz display, whatever the real refresh rate is
                let per_sec = self.ui_state.steps_per_frame.max(1) as f32 * 60.0 * rate;
                self.step_accum =
                    (self.step_accum + per_sec * since_accum).min(max_steps as f32 + 0.999);
                let due = self.last_batch_at + MIN_BATCH_INTERVAL;
                if now >= due && self.step_accum >= 1.0 {
                    steps += self.step_accum as usize;
                    self.step_accum = self.step_accum.fract();
                } else {
                    let missing = ((1.0 - self.step_accum) / per_sec).clamp(0.0, 1.0);
                    self.next_batch_at = Some(due.max(now + Duration::from_secs_f32(missing)));
                }
            }
        } else {
            self.step_accum = 0.0;
        }

        let playing = (self.ui_state.running && !self.pending_rebuild) || remote.is_some();
        let fields_changed = self.fields_dirty || steps > 0;
        let geometry_due = self.geom_dirty
            || self.cached_geom.is_none()
            || (fields_changed
                && (!playing
                    || self.last_static_build.elapsed() >= self.static_rebuild_interval(auto)));
        let reset_averages = std::mem::take(&mut self.reset_avg_request);
        let roi = std::mem::take(&mut self.roi_request).then(Arc::<RoiWatch>::default);
        let rake_wanted = self.rake_dirty || (self.ui_state.rake_show_3d && fields_changed);
        if steps == 0 && !geometry_due && !reset_averages && roi.is_none() && !self.rake_dirty {
            if fields_changed && playing {
                let due = self.last_static_build + self.static_rebuild_interval(auto);
                self.next_batch_at = Some(self.next_batch_at.map_or(due, |at| at.min(due)));
            }
            return;
        }

        let replay = self
            .replay_pos
            .filter(|_| geometry_due)
            .and_then(|p| self.recorder.fields_at(p).cloned());
        let rake = rake_wanted.then(|| self.rake_line());
        self.sync_histories();
        let shared_gpu = self.shared_gpu();
        let Some(engine) = self.engine.take() else {
            return;
        };
        self.ui_state.roi_watch = roi.clone();
        self.solver.submit(BatchJob {
            engine,
            project: self.project.clone(),
            view: self.view.clone(),
            steps,
            reset_averages,
            roi: roi.map(|watch| (watch, shared_gpu)),
            rake,
            geometry: geometry_due.then_some(self.anim_clock),
            replay,
            capture_from_step: (steps > 0).then(|| self.recorder.next_due_step()),
        });
        self.last_batch_at = now;
        self.rake_dirty = false;
        if geometry_due {
            self.geom_dirty = false;
            self.fields_dirty = false;
        } else {
            self.fields_dirty |= fields_changed;
        }
    }

    /// Applies everything a finished batch produced.
    fn finish_batch(&mut self, res: Result<Box<BatchDone>, WorkerLost>) {
        let roi_watch = self.ui_state.roi_watch.take();
        let done = match res {
            Ok(done) => *done,
            Err(WorkerLost) => return self.recover_solver(),
        };
        self.engine.put(done.engine);
        self.worker_failures = 0;
        let idle = done.finished_at.elapsed().as_secs_f32();
        self.batch_idle_secs = self.batch_idle_secs * 0.8 + idle * 0.2;
        if done.steps > 0 {
            let per_step = (done.step_time.as_secs_f32() / done.steps as f32).max(1e-7);
            self.secs_per_step = if self.secs_per_step > 0.0 {
                self.secs_per_step * 0.7 + per_step * 0.3
            } else {
                per_step
            };
            self.ui_state.steps_per_sec = 1.0 / self.secs_per_step;
        }
        if let Some(summary) = done.summary {
            self.summary = summary;
        }
        if done.probe.is_some() && self.view.active_probe.is_some() {
            self.ui_state.last_click_probe = done.probe;
        }
        if let Some(points) = done.rake {
            self.ui_state.rake_points = points;
        }
        if let Some((step, fields)) = done.frame {
            // Adding a frame can thin the timeline, which would move a replay in progress
            if self.replay_pos.is_none() {
                self.recorder.push(step, fields);
            }
        }
        if let Some((geom, cost)) = done.geometry {
            self.show_geometry(geom, cost);
        }
        self.sync_histories();
        if self.engine.gpu_lost() {
            self.recover_gpu_loss();
            return;
        }
        if let Some(roi) = done.roi {
            self.finish_roi_pass(roi, roi_watch.is_some_and(|w| w.cancelled()));
        }
        if done.steps > 0 {
            self.drive_auto_solve();
            self.drive_remote_run(done.steps);
        }
    }

    /// Answers the MCP client once its simulation has run.
    fn drive_remote_run(&mut self, steps: usize) {
        let Some(run) = self.remote_run.as_mut() else {
            return;
        };
        run.left = run.left.saturating_sub(steps);
        let steady = run.until_converged && self.engine.is_converged(&self.project);
        if run.left > 0 && !steady {
            return;
        }
        if let Some(run) = self.remote_run.take() {
            let step = self.engine.step_count();
            run.req.answer(Ok(run_report(&self.project, &self.engine)));
            self.geom_dirty = true;
            self.say(
                format!("🔌 MCP 요청 해석 완료 (Step {step})"),
                format!("🔌 Simulation requested over MCP finished (step {step})"),
            );
        }
    }

    /// The solver thread died: start over from the initial state instead of taking the app down.
    fn recover_solver(&mut self) {
        self.worker_failures += 1;
        self.solver = Self::spawn_solver(&self.proxy);
        self.ui_state.running = false;
        self.ui_state.auto_solve = None;
        self.roi_request = false;
        let failures = self.worker_failures;
        self.rebuild_solver();
        self.worker_failures = failures;
        self.say(
            "⚠ 해석 중 내부 오류가 발생해 초기 상태로 되돌렸습니다. 조건이나 격자를 바꿔 다시 실행해 주세요.",
            "⚠ The solver hit an internal error and was reset. Change the setup or grid and run again.",
        );
    }

    /// The graphics device is gone: continue on the CPU from the last known fields.
    fn recover_gpu_loss(&mut self) {
        let step = self.engine.step_count();
        self.engine.move_to_cpu(&self.project);
        self.secs_per_step = 0.0;
        self.summary = self.engine.summary(&self.project);
        self.geom_dirty = true;
        self.say(
            format!("⚠ GPU 장치 연결이 끊겨 CPU 해석으로 전환했습니다 (Step {step}부터 계속)."),
            format!("⚠ The GPU device was lost — continuing on the CPU from step {step}."),
        );
    }

    /// Reopens the GPU for the existing window after a device loss.
    fn recover_graphics(&mut self) {
        let Some(old) = self.gfx.take() else {
            return;
        };
        self.settle();
        let window = old.window.clone();
        // The old surface has to go before the window can get a new one
        drop(old);
        match GfxState::new(window, &self.egui_ctx) {
            Ok(gfx) => {
                gfx.window.request_redraw();
                self.gfx = Some(gfx);
                // The new renderer needs the whole font atlas again
                install_fonts(&self.egui_ctx);
            }
            Err(e) => {
                tracing::error!("could not reopen the GPU: {e}");
                show_fatal_error(self.ui_state.lang.is_ko(), &e);
                if self.project != self.saved_project {
                    self.save_project_dialog();
                }
                self.pending_exit = true;
            }
        }
    }

    /// Copies what the solver appended to its histories since the last call.
    fn sync_histories(&mut self) {
        fn sync<T: Clone>(shown: &mut Vec<T>, live: &[T], step: impl Fn(&T) -> u64) {
            let n = shown.len();
            let continues = n > 0
                && live.len() >= n
                && step(&live[0]) == step(&shown[0])
                && step(&live[n - 1]) == step(&shown[n - 1]);
            if continues {
                shown.extend_from_slice(&live[n..]);
            } else {
                shown.clear();
                shown.extend_from_slice(live);
            }
        }
        let Some(engine) = self.engine.get() else {
            return;
        };
        sync(&mut self.shown_history, &engine.history, |p| p.step);
        sync(&mut self.shown_probe_history, &engine.probe_history, |p| p.step);
    }

    fn show_geometry(&mut self, mut geom: SceneGeometryBuffers, cost: Duration) {
        if let Some(prev) = &self.cached_geom {
            geom.inherit_animation_state(prev);
            geom.update_particles(self.anim_clock);
        }
        self.last_static_build_cost = cost;
        self.last_static_build = Instant::now();
        self.ui_state.field_min = geom.field_min;
        self.ui_state.field_max = geom.field_max;
        self.ui_state.peak_pos = geom.peak_pos;
        self.ui_state.peak_value = geom.peak_value;
        self.ui_state.geom_build_ms = cost.as_secs_f32() * 1000.0;
        self.cached_geom = Some(geom);
    }

    /// Moves Auto-Solve through its phases and pauses a converged live run.
    fn drive_auto_solve(&mut self) {
        if self.ui_state.auto_solve_active() {
            let auto = self.ui_state.auto_solve.as_mut().expect("active");
            match auto.advance(&self.summary) {
                AutoSolveEvent::None => {}
                AutoSolveEvent::StartAveraging => self.reset_avg_request = true,
                AutoSolveEvent::Finished => {
                    self.ui_state.running = false;
                    if self.project.domain.auto_focus_mesh && !self.project.domain.multiphase_vof {
                        auto.phase = AutoSolvePhase::Refining;
                        self.roi_request = true;
                    } else {
                        self.complete_auto_solve();
                    }
                }
            }
        } else if self.ui_state.running
            && self.project.domain.auto_stop_converged
            && self.summary.converged
        {
            self.ui_state.running = false;
            let step = self.summary.steps;
            self.say(
                format!("✅ 수렴 기준 도달 (Step {step}) — 자동 일시정지됨"),
                format!("✅ Converged at step {step} — paused automatically"),
            );
        }
    }

    fn complete_auto_solve(&mut self) {
        if let Some(auto) = self.ui_state.auto_solve.as_mut() {
            auto.phase = AutoSolvePhase::Completed;
        }
        self.geom_dirty = true;
        if self.ui_state.easy_mode {
            self.ui_state.easy_step = EasyStep::ResultsCompare;
        }
        let (steps, conf) = (self.summary.steps, self.summary.confidence_pct);
        let grade = self.summary.sign_off.grade.clone();
        self.say(
            format!("✅ 원클릭 자동 해석 완료 (Step {steps}, 신뢰도 {conf:.0}%, QA {grade})"),
            format!("✅ Auto-Solve complete (Step {steps}, Confidence {conf:.0}%, QA {grade})"),
        );
    }

    fn finish_roi_pass(&mut self, res: Option<RoiRefinementResult>, cancelled: bool) {
        self.geom_dirty = true;
        let ko = self.ui_state.lang.is_ko();
        let info = res.map(|r| {
            let ratio = if r.amr_levels_used >= 2 { "4:1" } else { "2:1" };
            let [nx, ny, nz] = r.fine_dims;
            let head = if ko {
                format!("✓ {ratio} 정밀 격자 결과 반영됨")
            } else {
                format!("✓ {ratio} fine-grid result applied")
            };
            let note = match (r.steady, ko) {
                (true, _) => "",
                (false, true) => " · 변동 유동의 평균값",
                (false, false) => " · average of a fluctuating flow",
            };
            format!(
                "{head} ({nx}×{ny}×{nz}, Δx = {:.2} mm, |u|_max = {:.2} m/s{note})",
                r.fine_dx_mm, r.fine_max_speed_m_s
            )
        });
        self.ui_state.last_roi_info = info.clone();
        let auto = self.ui_state.auto_solve.as_ref();
        if auto.is_some_and(|a| a.phase == AutoSolvePhase::Refining) {
            self.complete_auto_solve();
        } else if let Some(info) = info {
            self.ui_state.status_banner = info;
        } else if cancelled {
            self.say("⏹ 정밀 집중 해석을 중지했습니다.", "⏹ Focus refinement stopped.");
        } else {
            self.say(
                "ℹ 현재 도메인은 이미 충분히 조밀하거나 관심영역(ROI) 세분화 대상 부품이 없습니다.",
                "ℹ Domain is already fine or has no sub-region parts for 2:1 ROI refinement.",
            );
        }
    }

    /// One frame back / forward through the recording (forward from live advances the solver).
    fn frame_step(&mut self, dir: i32) {
        self.ui_state.running = false;
        let len = self.recorder.len();
        if dir < 0 {
            if len == 0 {
                return;
            }
            let target = match self.replay_pos {
                Some(p) => (p.ceil() - 1.0).max(0.0),
                None => {
                    // The newest frame usually *is* the live state: step to the one before it
                    let last_is_live = self.recorder.last_step() == Some(self.summary.steps);
                    if last_is_live {
                        len.saturating_sub(2) as f32
                    } else {
                        (len - 1) as f32
                    }
                }
            };
            self.replay_pos = Some(target);
            self.geom_dirty = true;
        } else if let Some(p) = self.replay_pos {
            let next = p.floor() + 1.0;
            if next as usize >= len.saturating_sub(1)
                && self.recorder.last_step() == Some(self.summary.steps)
            {
                self.replay_pos = None;
            } else {
                self.replay_pos = Some(next.min(len.saturating_sub(1) as f32));
            }
            self.geom_dirty = true;
        } else {
            // Live: advance exactly one recording interval so the new state lands on the timeline
            self.step_request += self.recorder.interval().max(1) as usize;
            self.geom_dirty = true;
        }
    }

    fn push_undo_snapshot(&mut self, snapshot: Project) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 40 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.ui_state.can_undo = !self.undo_stack.is_empty();
        self.ui_state.can_redo = false;
    }

    /// Snapshot to push before an in-place UI edit is committed: the state before the first
    /// frame of the (possibly multi-frame) drag, not the half-edited current project.
    fn edit_undo_snapshot(&mut self) -> Project {
        self.pending_undo_snapshot
            .take()
            .unwrap_or_else(|| self.undo_base.clone())
    }

    fn sync_undo_base(&mut self) {
        self.undo_base = self.project.clone();
    }

    fn rebuild_solver(&mut self) {
        self.discard_batch();
        self.engine
            .put(SimulationEngine::new(&self.project, self.shared_gpu()));
        self.solver_replaced();
    }

    /// Brings everything that belonged to the previous solver in line with a new one.
    fn solver_replaced(&mut self) {
        self.summary = self.engine.summary(&self.project);
        self.ui_state.last_click_probe = self
            .view
            .active_probe
            .map(|ap| probe_at_point(ap, self.engine.grid(), self.engine.fields()));
        if let Some(run) = self.remote_run.take() {
            run.req.answer(Err(
                "the setup changed in the KFlow window during the run; run the simulation again".into(),
            ));
        }
        self.worker_failures = 0;
        self.secs_per_step = 0.0;
        self.step_request = 0;
        self.reset_avg_request = false;
        self.roi_request = false;
        self.shown_history.clear();
        self.shown_probe_history.clear();
        self.view.active_rake = None;
        if self.ui_state.rake_show_3d {
            self.refresh_line_rake();
        } else {
            self.ui_state.rake_points.clear();
        }
        self.geom_dirty = true;
        self.scene_replaced = true;
        self.pending_rebuild = false;
        self.pending_undo_snapshot = None;
        self.ui_state.last_roi_info = None;
        if self.ui_state.auto_solve_active() {
            self.ui_state.auto_solve = Some(AutoSolveState::new(&self.summary));
        }
        self.sync_undo_base();
        self.reset_recorder();
    }

    fn open_path(&mut self, path: &std::path::Path) {
        let prev = self.project.clone();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if ext == "kflow" || ext == "json" {
            match load_checkpoint_file(path) {
                Ok((proj, ckpt)) => {
                    self.push_undo_snapshot(prev);
                    self.project = proj;
                    self.saved_project = self.project.clone();
                    self.project_path = Some(path.to_path_buf());
                    self.ui_state.opt_results.clear();
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    if let Some(c) = ckpt {
                        let step = c.step_count;
                        self.engine.restore_checkpoint(c);
                        self.summary = self.engine.summary(&self.project);
                        self.reset_recorder();
                        self.geom_dirty = true;
                        self.ui_state.running = false;
                        self.ui_state.auto_solve = None;
                        self.say(
                            format!("💾 체크포인트 복원 완료 (Step {step}): {}", path.display()),
                            format!("💾 Checkpoint restored (step {step}): {}", path.display()),
                        );
                    } else {
                        self.say(
                            format!("프로젝트 열기 완료: {}", path.display()),
                            format!("Project opened: {}", path.display()),
                        );
                    }
                }
                Err(e) => self.say(format!("열기 실패: {e}"), format!("Could not open: {e}")),
            }
        } else {
            match read_kreate_or_cad_file(path, None, 1) {
                Ok(parts) => {
                    self.push_undo_snapshot(prev);
                    self.project.name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Imported Model")
                        .to_string();
                    self.project.preset_id = None;
                    self.project_path = None;
                    self.project.replace_parts(parts);
                    self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
                    self.view.selected_part_id = None;
                    self.ui_state.opt_results.clear();
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.ui_state.auto_solve = None;
                    self.ui_state.goal_wizard_open = true;
                    let (n, file) = (self.project.parts.len(), path.display());
                    self.say(
                        format!("CAD/Kreate 모델 가져오기 완료 ({n}개 부품) — 목적별 자동 설정을 선택하세요: {file}"),
                        format!("Imported {n} CAD/Kreate part(s) — pick a goal for the automatic setup: {file}"),
                    );
                }
                Err(e) => self.say(
                    format!("모델 가져오기 실패: {e}"),
                    format!("Could not import the model: {e}"),
                ),
            }
        }
    }

    fn process_actions(&mut self, actions: Vec<UiAction>, pointer_down: bool) {
        let mut pushed_undo_this_frame = false;
        for act in actions {
            match act {
                UiAction::LoadPreset(id) => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(self.project.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project = preset_by_id(&id);
                    self.saved_project = self.project.clone();
                    self.project_path = None;
                    self.view.selected_part_id = None;
                    self.view.active_probe = None;
                    self.ui_state.last_click_probe = None;
                    self.ui_state.auto_solve = None;
                    self.ui_state.sweep_results.clear();
                    self.ui_state.grid_results.clear();
                    self.ui_state.opt_results.clear();
                    self.view.scale_lock = false;
                    if self.project.domain.multiphase_vof {
                        self.view.field = kflow_solver::FieldKind::LiquidFraction;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = false;
                        self.view.show_particles = false;
                    } else if self.project.domain.thermal_enabled {
                        self.view.field = kflow_solver::FieldKind::TemperatureC;
                        self.view.colormap = kflow_solver::ColormapKind::Inferno;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    } else if self.project.domain.species_enabled {
                        self.view.field = kflow_solver::FieldKind::SpeciesConc;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    } else {
                        self.view.field = kflow_solver::FieldKind::VelocityMag;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    }
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    let ko = self.ui_state.lang.is_ko();
                    let name = display_name(&self.project.name, ko).into_owned();
                    self.say(format!("프리셋 로드됨: {name}"), format!("Preset loaded: {name}"));
                }
                UiAction::OpenFileDialog => {
                    #[cfg(not(target_os = "android"))]
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter(
                                "KFlow / Kreate / CAD",
                                &[
                                    "kflow", "kreate", "step", "stp", "stl", "obj", "glb", "gltf",
                                    "3mf", "ply", "fbx",
                                ],
                            )
                            .pick_file()
                        {
                            self.open_path(&p);
                        }
                    }
                    #[cfg(target_os = "android")]
                    {
                        self.say(
                            "Android에서는 앱 Documents 폴더 또는 Kreate 세션 연결을 사용해 주세요.",
                            "On Android, use the app's Documents folder or a Kreate session.",
                        );
                    }
                }
                UiAction::SaveProjectDialog => {
                    self.save_project_dialog();
                }
                UiAction::ResolveExit(choice) => {
                    let leave = match choice {
                        ExitChoice::Save => self.save_project_dialog(),
                        ExitChoice::Discard => true,
                        ExitChoice::Cancel => false,
                    };
                    self.ui_state.confirm_exit = false;
                    let relaunch = self.relaunch.take();
                    if leave {
                        self.exit_now(relaunch);
                    }
                }
                UiAction::ExportDialog(ext) => {
                    #[cfg(not(target_os = "android"))]
                    let path_opt = rfd::FileDialog::new()
                        .set_file_name(format!("kflow_result.{ext}"))
                        .add_filter(ext, &[ext])
                        .save_file();
                    #[cfg(target_os = "android")]
                    let path_opt = std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join(format!("Documents/kflow_result.{ext}")));

                    if let Some(p) = path_opt {
                        self.settle();
                        let res = match ext {
                            "vti" => {
                                let fluid = self.project.domain.fluid();
                                std::fs::write(
                                    &p,
                                    export_vti_xml(
                                        self.engine.grid(),
                                        self.engine.fields(),
                                        fluid.kinematic_viscosity,
                                        fluid.density,
                                    ),
                                )
                                .map_err(|e| e.to_string())
                            }
                            "vtk" => std::fs::write(
                                &p,
                                export_vtk(self.engine.grid(), self.engine.fields()),
                            )
                            .map_err(|e| e.to_string()),
                            "csv" => {
                                let ax = self.view.slice_axis.index();
                                let last = self.engine.grid().dims[ax].saturating_sub(1);
                                let idx = ((self.view.slice_pos.clamp(0.0, 1.0) * last as f32)
                                    .round() as usize)
                                    .min(last);
                                std::fs::write(
                                    &p,
                                    export_slice_csv(
                                        self.engine.grid(),
                                        self.engine.fields(),
                                        ax,
                                        idx,
                                    ),
                                )
                                .map_err(|e| e.to_string())
                            }
                            "obj" => {
                                let geom = build_scene_geometry(
                                    &self.project,
                                    self.engine.grid(),
                                    self.engine.fields(),
                                    &self.view,
                                    0.0,
                                );
                                std::fs::write(
                                    &p,
                                    export_colored_mesh_obj(
                                        &geom.streamline_mesh,
                                        "KFlow_Streamlines",
                                    ),
                                )
                                .map_err(|e| e.to_string())
                            }
                            _ => std::fs::write(
                                &p,
                                export_markdown_report(
                                    &self.project,
                                    &self.summary,
                                    self.ui_state.lang,
                                ),
                            )
                            .map_err(|e| e.to_string()),
                        };
                        match res {
                            Ok(()) => self.say(
                                format!("내보내기 완료: {}", p.display()),
                                format!("Exported: {}", p.display()),
                            ),
                            Err(e) => self
                                .say(format!("내보내기 실패: {e}"), format!("Export failed: {e}")),
                        }
                    }
                }
                UiAction::KreateImportLive { selected_only } => {
                    match KreateBridgeClient::connect()
                        .and_then(|c| c.import_live_parts(selected_only, 1))
                    {
                        Ok((parts, msg)) => {
                            self.push_undo_snapshot(self.project.clone());
                            self.project.name = if self.ui_state.lang.is_ko() {
                                "Kreate 실시간 연동 씬".into()
                            } else {
                                "Live Kreate scene".into()
                            };
                            self.project.preset_id = None;
                            self.project.replace_parts(parts);
                            self.view.selected_part_id = None;
                            self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
                            self.camera
                                .fit_bounds(self.project.domain.min, self.project.domain.max);
                            self.rebuild_solver();
                            self.ui_state.kreate_status = msg.clone();
                            self.ui_state.status_banner = msg;
                        }
                        Err(e) => {
                            self.ui_state.kreate_status = e.clone();
                            self.ui_state.status_banner = e;
                        }
                    }
                }
                UiAction::KreateSendStreamlines => {
                    self.settle();
                    let geom = build_scene_geometry(
                        &self.project,
                        self.engine.grid(),
                        self.engine.fields(),
                        &self.view,
                        0.0,
                    );
                    match KreateBridgeClient::connect()
                        .and_then(|c| c.send_visual_mesh(&geom.streamline_mesh, "KFlow_Streamlines"))
                    {
                        Ok(msg) => {
                            self.ui_state.kreate_status = msg.clone();
                            self.ui_state.status_banner = msg;
                        }
                        Err(e) => {
                            self.ui_state.kreate_status = e.clone();
                            self.ui_state.status_banner = e;
                        }
                    }
                }
                UiAction::KreateToggleSession => {
                    if self.kreate_session.is_some() {
                        self.kreate_session = None;
                        self.ui_state.kreate_session_active = false;
                        self.ui_state.kreate_status = if self.ui_state.lang.is_ko() {
                            "Kreate 공동 편집 세션 연결 종료됨".into()
                        } else {
                            "Left the Kreate co-editing session".into()
                        };
                    } else {
                        let link = KreateSessionLink::new(
                            &self.ui_state.kreate_session_addr,
                            &self.ui_state.kreate_session_key,
                        );
                        self.ui_state.kreate_status = if self.ui_state.lang.is_ko() {
                            format!("Kreate 세션({}) 접속 시도 중…", link.address())
                        } else {
                            format!("Connecting to Kreate session {}…", link.address())
                        };
                        self.kreate_session = Some(link);
                        self.ui_state.kreate_session_active = true;
                    }
                }
                UiAction::RebuildSolver => {
                    if pointer_down {
                        // Slider / DragValue still being dragged: keep the pre-drag snapshot and
                        // defer the (expensive) voxelization + solver re-allocation until release.
                        if self.pending_undo_snapshot.is_none() {
                            self.pending_undo_snapshot = Some(self.undo_base.clone());
                        }
                        self.pending_rebuild = true;
                        self.geom_dirty = true;
                        continue;
                    }
                    if !pushed_undo_this_frame {
                        let snap = self.edit_undo_snapshot();
                        self.push_undo_snapshot(snap);
                        pushed_undo_this_frame = true;
                    }
                    self.rebuild_solver();
                }
                UiAction::ResetSolver => {
                    self.rebuild_solver();
                }
                UiAction::Undo => {
                    if let Some(prev) = self.undo_stack.pop() {
                        let cur = std::mem::replace(&mut self.project, prev);
                        self.redo_stack.push(cur);
                        self.ui_state.can_undo = !self.undo_stack.is_empty();
                        self.ui_state.can_redo = !self.redo_stack.is_empty();
                        self.view.selected_part_id = None;
                        self.rebuild_solver();
                        self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                            "↩ 이전 상태로 실행 취소됨".into()
                        } else {
                            "↩ Undid last edit".into()
                        };
                    }
                }
                UiAction::Redo => {
                    if let Some(next) = self.redo_stack.pop() {
                        let cur = std::mem::replace(&mut self.project, next);
                        self.undo_stack.push(cur);
                        self.ui_state.can_undo = !self.undo_stack.is_empty();
                        self.ui_state.can_redo = !self.redo_stack.is_empty();
                        self.view.selected_part_id = None;
                        self.rebuild_solver();
                        self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                            "↪ 다시 실행됨".into()
                        } else {
                            "↪ Redid edit".into()
                        };
                    }
                }
                UiAction::StepOnce(n) => {
                    self.replay_pos = None;
                    self.step_request += n;
                    self.geom_dirty = true;
                }
                UiAction::FrameStep(dir) => {
                    self.frame_step(dir);
                }
                UiAction::ReplaySeek(pos) => {
                    let max = self.recorder.len().saturating_sub(1) as f32;
                    if max > 0.0 && pos.is_finite() {
                        self.ui_state.running = false;
                        self.replay_pos = Some(pos.clamp(0.0, max));
                        self.geom_dirty = true;
                    }
                }
                UiAction::ReplayLive => {
                    if self.replay_pos.take().is_some() {
                        self.geom_dirty = true;
                    }
                }
                UiAction::FitCamera => {
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                }
                UiAction::StandardView(v) => {
                    self.camera.set_standard_view(v);
                }
                UiAction::ToggleTheme => {
                    self.ui_state.dark = !self.ui_state.dark;
                    self.view.dark_background = self.ui_state.dark;
                    self.palette = apply_theme_mode(
                        &self.egui_ctx,
                        self.ui_state.dark,
                        self.ui_state.touch_theme_applied,
                    );
                }
                UiAction::PickPartAtUv(uv, aspect) => {
                    let hit = self.camera.pick_part(uv, aspect, &self.project);
                    self.view.selected_part_id = hit;
                    if let Some(pid) = hit {
                        if let Some(p) = self.project.parts.iter().find(|p| p.id == pid) {
                            let role = p.role.summary_label(self.ui_state.lang.is_ko());
                            let name = display_name(&p.name, self.ui_state.lang.is_ko());
                            let label = format!("{name} ({role})");
                            self.say(format!("선택됨: {label}"), format!("Selected: {label}"));
                        }
                    }
                    self.geom_dirty = true;
                }
                UiAction::ProbeAtUv(uv, aspect) => {
                    if let Some(pt) =
                        self.camera
                            .pick_slice_point(uv, aspect, &self.project, &self.view)
                    {
                        self.settle();
                        let pr = probe_at_point(pt, self.engine.grid(), self.engine.fields());
                        self.view.active_probe = Some(pt);
                        self.ui_state.status_banner = format!(
                            "📍 ({:.1}, {:.1}, {:.1}) mm — |u| = {:.2} m/s, Δp = {:.2} Pa, τ = {:.1} s",
                            pt[0] * 1000.0,
                            pt[1] * 1000.0,
                            pt[2] * 1000.0,
                            pr.speed,
                            pr.pressure_pa,
                            pr.air_age_s
                        );
                        self.ui_state.last_click_probe = Some(pr);
                        self.geom_dirty = true;
                    } else {
                        self.say(
                            "📍 색이 칠해진 단면 위를 클릭하면 그 지점의 유속과 압력을 표시합니다.",
                            "📍 Click on the coloured slice to read the speed and pressure there.",
                        );
                    }
                }
                UiAction::PinActiveProbe => {
                    if let Some(pt) = self.view.active_probe {
                        if !pushed_undo_this_frame {
                            self.push_undo_snapshot(self.project.clone());
                            pushed_undo_this_frame = true;
                        }
                        let name = format!("P-{}", self.project.next_probe_id);
                        self.project.add_probe(&name, pt);
                        self.settle();
                        self.engine.record_probes(&self.project);
                        self.summary = self.engine.summary(&self.project);
                        self.geom_dirty = true;
                        self.sync_undo_base();
                        self.say(
                            format!("📍 유동 센서 고정됨: {name}"),
                            format!("📍 Flow sensor pinned: {name}"),
                        );
                    }
                }
                UiAction::AddCenterProbe => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(self.project.clone());
                        pushed_undo_this_frame = true;
                    }
                    let c = self.project.domain.center();
                    let name = format!("P-{}", self.project.next_probe_id);
                    self.project.add_probe(&name, c);
                    self.settle();
                    self.engine.record_probes(&self.project);
                    self.summary = self.engine.summary(&self.project);
                    self.geom_dirty = true;
                    self.sync_undo_base();
                    self.say(
                        format!("📍 중심 유동 센서 추가됨: {name}"),
                        format!("📍 Flow sensor added at the centre: {name}"),
                    );
                }
                UiAction::RemoveProbe(id) => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(self.project.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project.probes.retain(|p| p.id != id);
                    self.settle();
                    self.summary = self.engine.summary(&self.project);
                    self.geom_dirty = true;
                    self.sync_undo_base();
                }
                UiAction::RunParametricSweep => {
                    if self.worker_rx.is_some() {
                        continue;
                    }
                    let values: Option<Vec<f32>> = self
                        .ui_state
                        .sweep_values_str
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
                        .collect();
                    let values = values.unwrap_or_default();
                    if values.is_empty() {
                        self.say(
                            "스윕 값 형식 오류 (예: 1.0, 2.5, 4.5)",
                            "Sweep values must be numbers separated by commas, e.g. 1.0, 2.5, 4.5",
                        );
                    } else {
                        let base = self.project.clone();
                        let param = self.ui_state.sweep_param;
                        let steps = self.ui_state.sweep_steps;
                        let total = values.len();
                        let (tx, rx) = mpsc::channel();
                        self.worker_cancel.store(false, Ordering::Relaxed);
                        let cancel = self.worker_cancel.clone();
                        let proxy = self.proxy.clone();
                        self.worker_rx = Some(rx);
                        self.ui_state.worker_busy = Some("sweep");
                        self.ui_state.worker_progress = Some((0, total));
                        self.say(
                            format!("⚡ 파라메트릭 스윕 백그라운드 실행 중… (0/{total})"),
                            format!("⚡ Parametric sweep running in the background… (0/{total})"),
                        );
                        std::thread::spawn(move || {
                            let rows = run_parametric_sweep_with_progress(
                                &base,
                                param,
                                &values,
                                steps,
                                true,
                                &cancel,
                                |done, tot| {
                                    let _ = tx.send(WorkerMessage::SweepProgress(done, tot));
                                    let _ = proxy.send_event(UserWake::WorkerUpdate);
                                },
                            );
                            let cancelled = cancel.load(Ordering::Relaxed);
                            let _ = tx.send(WorkerMessage::SweepDone { rows, cancelled });
                            let _ = proxy.send_event(UserWake::WorkerUpdate);
                        });
                    }
                }
                UiAction::RunGridStudy => {
                    if self.worker_rx.is_some() {
                        continue;
                    }
                    let base = self.project.clone();
                    let steps = self.ui_state.grid_steps;
                    let (tx, rx) = mpsc::channel();
                    self.worker_cancel.store(false, Ordering::Relaxed);
                    let cancel = self.worker_cancel.clone();
                    let proxy = self.proxy.clone();
                    self.worker_rx = Some(rx);
                    self.ui_state.worker_busy = Some("grid");
                    self.ui_state.worker_progress = Some((0, 3));
                    self.say(
                        "🔬 격자 독립성 검증(Fast→Standard→Fine) 백그라운드 실행 중…",
                        "🔬 Grid-independence study (Fast→Standard→Fine) running in the background…",
                    );
                    std::thread::spawn(move || {
                        let rows =
                            run_grid_independence_study(&base, steps, &cancel, |done, tot| {
                                let _ = tx.send(WorkerMessage::GridProgress(done, tot));
                                let _ = proxy.send_event(UserWake::WorkerUpdate);
                            });
                        let cancelled = cancel.load(Ordering::Relaxed);
                        let _ = tx.send(WorkerMessage::GridDone { rows, cancelled });
                        let _ = proxy.send_event(UserWake::WorkerUpdate);
                    });
                }
                UiAction::CancelWorker => {
                    self.worker_cancel.store(true, Ordering::Relaxed);
                    self.say("⏹ 백그라운드 작업 취소 요청 중…", "⏹ Cancelling the background job…");
                }
                UiAction::ExportSweepCsv => {
                    if !self.ui_state.sweep_results.is_empty() {
                        let csv = export_sweep_csv(
                            self.ui_state.sweep_param,
                            &self.ui_state.sweep_results,
                        );
                        self.save_csv_dialog("kflow_sweep.csv", &csv, "스윕 CSV", "Sweep CSV");
                    }
                }
                UiAction::ExportGridStudyCsv => {
                    if !self.ui_state.grid_results.is_empty() {
                        let csv = export_grid_study_csv(&self.ui_state.grid_results);
                        self.save_csv_dialog("kflow_grid_study.csv", &csv, "격자 검증 CSV", "Grid-study CSV");
                    }
                }
                UiAction::ExportProbeHistoryCsv => {
                    if !self.shown_probe_history.is_empty() {
                        let csv = export_probe_history_csv(&self.project, &self.shown_probe_history);
                        self.save_csv_dialog(
                            "kflow_probe_history.csv",
                            &csv,
                            "센서 시계열 CSV",
                            "Sensor time-series CSV",
                        );
                    }
                }
                UiAction::FixMmToMeters => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(self.project.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project.scale_all_parts(0.001);
                    self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.say(
                        "🔧 모든 CAD 부품을 mm → m (×0.001) 단위로 자동 보정했습니다.",
                        "🔧 Rescaled every CAD part from mm to m (×0.001).",
                    );
                }
                UiAction::FixExpandDomain => {
                    if !pushed_undo_this_frame {
                        let snap = self.edit_undo_snapshot();
                        self.push_undo_snapshot(snap);
                        pushed_undo_this_frame = true;
                    }
                    self.project.fit_domain_around_parts(1.2, 2.4, 1.3);
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "📐 풍동 해석 영역을 여유 있게 자동 확장했습니다 (벽면 간섭 최소화).".into()
                    } else {
                        "📐 Expanded wind-tunnel domain to eliminate wall blockage.".into()
                    };
                }
                UiAction::ApplyGoalWizard => {
                    if !pushed_undo_this_frame {
                        let snap = self.edit_undo_snapshot();
                        self.push_undo_snapshot(snap);
                        pushed_undo_this_frame = true;
                    }
                    let goal = self.ui_state.wizard_goal;
                    let dir = self.ui_state.wizard_dir;
                    let spd = self.ui_state.wizard_speed;
                    let qual = self.ui_state.wizard_quality;
                    self.project.apply_goal_wizard(goal, dir, spd, qual);
                    if self.project.domain.multiphase_vof {
                        self.view.field = kflow_solver::FieldKind::LiquidFraction;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = false;
                        self.view.show_particles = false;
                    } else if self.project.domain.thermal_enabled {
                        self.view.field = kflow_solver::FieldKind::TemperatureC;
                        self.view.colormap = kflow_solver::ColormapKind::Inferno;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    } else if self.project.domain.species_enabled {
                        self.view.field = kflow_solver::FieldKind::SpeciesConc;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    } else {
                        self.view.field = kflow_solver::FieldKind::VelocityMag;
                        self.view.colormap = kflow_solver::ColormapKind::Turbo;
                        self.view.show_streamlines = true;
                        self.view.show_particles = true;
                    }
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.ui_state.goal_wizard_open = false;
                    self.ui_state.auto_solve =
                        Some(AutoSolveState::new(&self.summary));
                    self.ui_state.running = true;
                    if self.ui_state.easy_mode {
                        self.ui_state.easy_step = EasyStep::FlowQuality;
                    }
                    let ko = self.ui_state.lang.is_ko();
                    self.ui_state.status_banner = if ko {
                        format!("🎯 '{}' 자동 설정 적용 완료 — 원클릭 자동 해석을 시작합니다.", goal.label(true))
                    } else {
                        format!("🎯 Applied '{}' auto-setup — starting 1-Click Auto-Solve.", goal.label(false))
                    };
                }
                UiAction::StartAutoSolve => {
                    self.replay_pos = None;
                    self.ui_state.auto_solve = Some(AutoSolveState::new(&self.summary));
                    self.ui_state.running = true;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "🚀 원클릭 자동 해석 시작 (워밍업 → 안정화 → 시간 평균화)…".into()
                    } else {
                        "🚀 Starting 1-Click Auto-Solve (Warmup → Stabilizing → Averaging)…".into()
                    };
                }
                UiAction::CancelAutoSolve => {
                    self.stop_refinement();
                    self.ui_state.auto_solve = None;
                    self.ui_state.running = false;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "⏹ 자동 해석이 중지되었습니다.".into()
                    } else {
                        "⏹ Auto-Solve stopped.".into()
                    };
                }
                UiAction::WarmStartRefine(next_grid) => {
                    if !pushed_undo_this_frame {
                        let snap = self.edit_undo_snapshot();
                        self.push_undo_snapshot(snap);
                        pushed_undo_this_frame = true;
                    }
                    self.settle();
                    self.project.domain.grid_preset = next_grid;
                    let shared_gpu = self.shared_gpu();
                    self.engine.refine_with_warm_start(&self.project, shared_gpu);
                    self.summary = self.engine.summary(&self.project);
                    self.secs_per_step = 0.0;
                    if self.ui_state.rake_show_3d {
                        self.refresh_line_rake();
                    }
                    // The recorded frames belong to the old grid
                    self.reset_recorder();
                    self.sync_undo_base();
                    self.geom_dirty = true;
                    self.ui_state.running = true;
                    let ko = self.ui_state.lang.is_ko();
                    self.ui_state.status_banner = if ko {
                        format!(
                            "⚡ 멀티그리드 이어하기 완료 — {} ({}×{}×{}) 격자로 승격되어 계속 해석합니다.",
                            next_grid.label(true),
                            self.summary.grid_dims[0],
                            self.summary.grid_dims[1],
                            self.summary.grid_dims[2]
                        )
                    } else {
                        format!(
                            "⚡ Multi-Grid Warm-Start refined to {} ({}×{}×{}) — continuing live.",
                            next_grid.label(false),
                            self.summary.grid_dims[0],
                            self.summary.grid_dims[1],
                            self.summary.grid_dims[2]
                        )
                    };
                }
                UiAction::SaveBaselineA => {
                    let ko = self.ui_state.lang.is_ko();
                    self.ui_state.baseline_a =
                        Some(BaselineSnapshot::capture(&self.project, &self.summary, ko));
                    self.ui_state.status_banner = if ko {
                        "📌 현재 해석 결과를 기준안 A로 저장했습니다. 조건 변경 후 Δ%를 비교하세요.".into()
                    } else {
                        "📌 Saved current run as Baseline A for live A/B comparison.".into()
                    };
                }
                UiAction::ClearBaselineA => {
                    self.ui_state.baseline_a = None;
                }
                UiAction::MarkGeomDirty => {
                    self.geom_dirty = true;
                }
                UiAction::CheckForUpdates { silent } => {
                    self.start_update_check(silent);
                }
                UiAction::StartUpdateInstall => {
                    if let UpdateUiStatus::Available(release) = self.ui_state.update_status.clone()
                    {
                        self.start_update_install(release, false);
                    }
                }
                UiAction::CancelUpdate => {
                    self.update_cancel.store(true, Ordering::Relaxed);
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "⏹ 업데이트 다운로드 취소 요청 중…".into()
                    } else {
                        "⏹ Cancelling update download…".into()
                    };
                }
                UiAction::SkipUpdateVersion(tag) => {
                    self.ui_state.skipped_update_tag = Some(tag.clone());
                    let mut prefs = UpdaterPrefs::load();
                    prefs.skipped_version = Some(tag.clone());
                    prefs.save();
                    self.ui_state.update_modal_open = false;
                    self.ui_state.update_toast_dismissed = true;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        format!("⏭ {tag} 버전 업데이트 알림을 건너뜁니다.")
                    } else {
                        format!("⏭ Skipped update notifications for {tag}")
                    };
                }
                UiAction::ToggleAutoUpdateCheck(enabled) => {
                    self.ui_state.auto_update_check = enabled;
                    let mut prefs = UpdaterPrefs::load();
                    prefs.auto_check_on_startup = enabled;
                    prefs.save();
                }
                UiAction::ToggleAutoInstallUpdates(enabled) => {
                    self.ui_state.auto_install_updates = enabled;
                    let mut prefs = UpdaterPrefs::load();
                    prefs.auto_install_updates = enabled;
                    prefs.save();
                    if enabled && self.update_rx.is_none() && is_current_exe_auto_install_eligible()
                    {
                        if let UpdateUiStatus::Available(release) =
                            self.ui_state.update_status.clone()
                        {
                            let skipped = self.ui_state.skipped_update_tag.as_deref()
                                == Some(release.tag_name.as_str());
                            if !skipped && release.asset.is_some() {
                                self.start_update_install(release, true);
                            }
                        }
                    }
                }
                UiAction::DismissUpdateToast => {
                    self.ui_state.update_toast_dismissed = true;
                }
                UiAction::OpenUpdateReleasePage(url) => {
                    if let Err(e) = open_release_page(url.as_deref()) {
                        self.ui_state.status_banner = e;
                    }
                }
                UiAction::RelaunchUpdatedApp(exe_path) => self.request_exit(Some(exe_path)),
                UiAction::InstallAndroidApk(apk_path) => {
                    match trigger_android_apk_install(&apk_path) {
                        Ok(()) => {
                            self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                                "📲 Android 업데이트 설치 창을 열었습니다.".into()
                            } else {
                                "📲 Launched Android package installer for update.".into()
                            };
                        }
                        Err(e) => {
                            self.ui_state.status_banner = e;
                        }
                    }
                }
                UiAction::ToggleMobileLayout => {
                    self.ui_state.mobile_force = !self.ui_state.mobile_force;
                    self.ui_state.mobile_menu_open = false;
                    self.ui_state.status_banner = if self.ui_state.mobile_force {
                        if self.ui_state.lang.is_ko() {
                            "📱 모바일 · 터치 UI 모드로 전환됨".into()
                        } else {
                            "📱 Switched to Mobile / Touch UI mode".into()
                        }
                    } else if self.ui_state.lang.is_ko() {
                        "🖥 데스크톱 UI 모드로 전환됨".into()
                    } else {
                        "🖥 Switched to Desktop UI mode".into()
                    };
                }
                UiAction::ResetTimeAverages => {
                    self.reset_avg_request = true;
                    self.rake_dirty |= self.ui_state.rake_show_3d;
                    self.geom_dirty = true;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "🔄 시간 평균(ū, p̄, u'_rms) 통계를 초기화했습니다.".into()
                    } else {
                        "🔄 Reset Welford time-averaging statistics (ū, p̄, u'_rms).".into()
                    };
                }
                UiAction::SampleLineRake => {
                    self.refresh_line_rake();
                    self.geom_dirty = true;
                }
                UiAction::ExportLineRakeCsv => {
                    if !self.ui_state.rake_points.is_empty() {
                        let csv = export_line_rake_csv(&self.ui_state.rake_points);
                        self.save_csv_dialog("kflow_line_rake.csv", &csv, "라인 프로파일 CSV", "Line-profile CSV");
                    }
                }
                UiAction::ExportClientHtmlReport => {
                    #[cfg(not(target_os = "android"))]
                    let path_opt = rfd::FileDialog::new()
                        .set_file_name("kflow_engineering_report.html")
                        .add_filter("HTML5 / Print-PDF Report", &["html"])
                        .save_file();
                    #[cfg(target_os = "android")]
                    let path_opt = std::env::var_os("HOME").map(|h| {
                        PathBuf::from(h).join("Documents/kflow_engineering_report.html")
                    });

                    if let Some(p) = path_opt {
                        self.settle();
                        let ko = self.ui_state.lang.is_ko();
                        let shots = self.capture_studio_report_shots(ko);
                        let shot_refs: Vec<(&str, String)> =
                            shots.into_iter().map(|(c, b)| (c, b)).collect();
                        let base_sum = self.ui_state.baseline_a.as_ref().map(|b| &b.summary);
                        let html = export_client_html_report(
                            &self.project,
                            &self.summary,
                            &self.engine.history,
                            &self.engine.probe_history,
                            base_sum,
                            &shot_refs,
                            self.ui_state.lang,
                        );
                        match std::fs::write(&p, html) {
                            Ok(()) => {
                                open_html_in_browser(&p);
                                self.ui_state.status_banner = if ko {
                                    format!(
                                        "📄 고객 납품용 HTML5/PDF 보고서 저장 및 열기 완료: {}",
                                        p.display()
                                    )
                                } else {
                                    format!(
                                        "📄 Exported Client HTML5/PDF Deliverable Report: {}",
                                        p.display()
                                    )
                                };
                            }
                            Err(e) => {
                                self.say(
                                    format!("보고서 저장 실패: {e}"),
                                    format!("Could not save the report: {e}"),
                                );
                            }
                        }
                    }
                }
                UiAction::RunRoiFocusPass => {
                    self.replay_pos = None;
                    self.roi_request = true;
                    self.ui_state.running = false;
                    if self.summary.converged {
                        self.say(
                            "🔬 부품 주변을 정밀 격자로 해석하는 중…",
                            "🔬 Solving the surroundings of the parts on a fine grid…",
                        );
                    } else {
                        self.say(
                            "🔬 정밀 격자로 해석하는 중… 전체 유동이 아직 정상 상태가 아니어서 결과가 부정확할 수 있습니다.",
                            "🔬 Solving on a fine grid… The flow around it is not steady yet, so the result may be off.",
                        );
                    }
                }
                UiAction::CancelRoiFocusPass => self.stop_refinement(),
                UiAction::SnapCadPort {
                    port_index,
                    is_inlet,
                    flow_cmh,
                } => {
                    let ports = self.project.detect_cad_open_ports();
                    if let Some(port) = ports.get(port_index).cloned() {
                        if !pushed_undo_this_frame {
                            let snap = self.edit_undo_snapshot();
                            self.push_undo_snapshot(snap);
                            pushed_undo_this_frame = true;
                        }
                        self.project.snap_cad_port_boundary(
                            &port,
                            is_inlet,
                            flow_cmh.max(0.5),
                            Some(kflow_model::FlowRateUnit::Cmh),
                        );
                        self.camera
                            .fit_bounds(self.project.domain.min, self.project.domain.max);
                        self.rebuild_solver();
                        let ko = self.ui_state.lang.is_ko();
                        self.ui_state.status_banner = if ko {
                            format!(
                                "🔌 CAD 포트 #{} ({})에 {} 캡을 스냅하고 내부 유로 도메인을 자동 밀폐했습니다.",
                                port_index + 1,
                                port.part_name,
                                if is_inlet {
                                    format!("급기 입구 {:.1} CMH", flow_cmh)
                                } else {
                                    "압력 출구 (0 Pa)".into()
                                }
                            )
                        } else {
                            format!(
                                "🔌 Snapped {} cap onto CAD Port #{} ({}).",
                                if is_inlet { "Inlet" } else { "Outlet" },
                                port_index + 1,
                                port.part_name
                            )
                        };
                    }
                }
                UiAction::RunAutoOptimizer => {
                    if self.worker_rx.is_some() {
                        continue;
                    }
                    let base = self.project.clone();
                    let (tx, rx) = mpsc::channel();
                    self.worker_cancel.store(false, Ordering::Relaxed);
                    let cancel = self.worker_cancel.clone();
                    let proxy = self.proxy.clone();
                    self.worker_rx = Some(rx);
                    self.ui_state.worker_busy = Some("opt");
                    self.ui_state.worker_progress = Some((0, 4));
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "✨ 물리 기반 자동 설계 개선안 백그라운드 탐색 중… (0/4)".into()
                    } else {
                        "✨ Running physics-guided Auto-Design Optimizer in background… (0/4)"
                            .into()
                    };
                    std::thread::spawn(move || {
                        let rows = run_auto_design_optimizer(&base, MAX_CASE_STEPS, &cancel, |done, tot| {
                            let _ = tx.send(WorkerMessage::OptProgress(done, tot));
                            let _ = proxy.send_event(UserWake::WorkerUpdate);
                        });
                        let cancelled = cancel.load(Ordering::Relaxed);
                        let _ = tx.send(WorkerMessage::OptDone { rows, cancelled });
                        let _ = proxy.send_event(UserWake::WorkerUpdate);
                    });
                }
                UiAction::ApplyDesignCandidate(idx) => {
                    if let Some(cand) = self.ui_state.opt_results.get(idx).cloned() {
                        let ko = self.ui_state.lang.is_ko();
                        if self.ui_state.baseline_a.is_none() && self.summary.steps >= 5 {
                            self.ui_state.baseline_a =
                                Some(BaselineSnapshot::capture(&self.project, &self.summary, ko));
                        }
                        if !pushed_undo_this_frame {
                            self.push_undo_snapshot(self.project.clone());
                            pushed_undo_this_frame = true;
                        }
                        let lbl = if ko {
                            cand.label_ko.clone()
                        } else {
                            cand.label_en.clone()
                        };
                        self.project = cand.candidate_project;
                        self.camera
                            .fit_bounds(self.project.domain.min, self.project.domain.max);
                        self.rebuild_solver();
                        self.ui_state.auto_solve =
                            Some(AutoSolveState::new(&self.summary));
                        self.ui_state.running = true;
                        self.ui_state.status_banner = if ko {
                            format!(
                                "✨ 최적 설계안 적용됨 ({lbl}, 예상 개선 {:+.1}%) — 정밀 재해석을 시작합니다.",
                                cand.improvement_pct
                            )
                        } else {
                            format!(
                                "✨ Applied '{lbl}' ({:+.1}% expected gain) — starting Auto-Solve.",
                                cand.improvement_pct
                            )
                        };
                    }
                }
            }
        }
    }

    fn capture_studio_report_shots(&self, ko: bool) -> Vec<(&'static str, String)> {
        let dev_pair = self.gfx.as_ref().map(|g| (g.device.clone(), g.queue.clone()));
        let render_view = |vs: &ViewportSettings, cam: &OrbitCamera| -> Option<String> {
            let png = if let Some((dev, queue)) = &dev_pair {
                render_png_with_device(
                    dev,
                    queue,
                    &self.project,
                    self.engine.grid(),
                    self.engine.fields(),
                    vs,
                    cam,
                    960,
                    560,
                )
                .ok()?
            } else {
                kflow_render::render_headless_png(
                    &self.project,
                    self.engine.grid(),
                    self.engine.fields(),
                    vs,
                    cam,
                    960,
                    560,
                )
                .ok()?
            };
            Some(encode_png_base64(&png))
        };

        kflow_render::report_views(&self.project, &self.view, &self.camera, ko)
            .iter()
            .filter_map(|(caption, vs, cam)| Some((*caption, render_view(vs, cam)?)))
            .collect()
    }

    /// World-space end points of the line profile.
    fn rake_line(&self) -> ([f32; 3], [f32; 3]) {
        let d = &self.project.domain;
        let to_world = |n: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|k| d.min[k] + (d.max[k] - d.min[k]) * n[k].clamp(0.0, 1.0))
        };
        (
            to_world(self.ui_state.rake_norm_a),
            to_world(self.ui_state.rake_norm_b),
        )
    }

    /// Has the line profile sampled again along its current end points.
    fn refresh_line_rake(&mut self) {
        self.view.active_rake = self.ui_state.rake_show_3d.then(|| self.rake_line());
        self.rake_dirty = true;
    }

    fn start_update_check(&mut self, silent: bool) {
        if self.update_rx.is_some() {
            return;
        }
        self.last_update_check_at = Instant::now();
        if !silent {
            self.ui_state.update_status = UpdateUiStatus::Checking;
        }
        let (tx, rx) = mpsc::channel();
        let proxy = self.proxy.clone();
        self.update_rx = Some(rx);
        std::thread::spawn(move || {
            let result = check_for_update();
            let _ = tx.send(UpdateWorkerMessage::CheckDone { silent, result });
            let _ = proxy.send_event(UserWake::WorkerUpdate);
        });
    }

    fn start_update_install(&mut self, release: ReleaseInfo, silent: bool) {
        if self.update_rx.is_some() {
            return;
        }
        self.update_cancel.store(false, Ordering::Relaxed);
        let cancel = self.update_cancel.clone();
        let total_hint = release.asset.as_ref().map(|a| a.size_bytes).filter(|&s| s > 0);
        self.ui_state.update_status = UpdateUiStatus::Downloading {
            release: release.clone(),
            downloaded: 0,
            total: total_hint,
        };
        if silent {
            self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                format!("⬇ 새 버전 {} 백그라운드 자동 업데이트 다운로드 중…", release.tag_name)
            } else {
                format!("⬇ Downloading KFlow {} update in background…", release.tag_name)
            };
        }
        let auto_launch_android = !silent;
        let (tx, rx) = mpsc::channel();
        let proxy = self.proxy.clone();
        self.update_rx = Some(rx);
        std::thread::spawn(move || {
            let mut last_sent = 0u64;
            let result = download_and_install_update_with_options(
                &release,
                &cancel,
                auto_launch_android,
                |dl, tot| {
                    // Throttle UI channel updates to every ~256 KB
                    if dl == 0 || dl.saturating_sub(last_sent) >= 256 * 1024 || tot == Some(dl) {
                        last_sent = dl;
                        let _ = tx.send(UpdateWorkerMessage::DownloadProgress {
                            downloaded: dl,
                            total: tot,
                        });
                        let _ = proxy.send_event(UserWake::WorkerUpdate);
                    }
                },
            );
            let _ = tx.send(UpdateWorkerMessage::InstallDone {
                release,
                silent,
                result,
            });
            let _ = proxy.send_event(UserWake::WorkerUpdate);
        });
    }

    fn poll_updater(&mut self) {
        let mut finished = false;
        let mut auto_install_release: Option<ReleaseInfo> = None;
        if let Some(rx) = &self.update_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    UpdateWorkerMessage::CheckDone { silent, result } => {
                        finished = true;
                        self.last_update_check_at = Instant::now();
                        let last_ts = UpdaterPrefs::load().last_checked_unix;
                        if last_ts > 0 {
                            self.ui_state.update_last_checked_unix = last_ts;
                        }
                        match result {
                            Ok(UpdateCheck::UpdateAvailable { release, .. }) => {
                                let skipped = self.ui_state.skipped_update_tag.as_deref()
                                    == Some(release.tag_name.as_str());
                                let should_auto_install = silent
                                    && !skipped
                                    && self.ui_state.auto_install_updates
                                    && release.asset.is_some()
                                    && is_current_exe_auto_install_eligible();
                                if !skipped || !silent {
                                    self.ui_state.update_toast_dismissed = false;
                                }
                                if should_auto_install {
                                    auto_install_release = Some(release.clone());
                                } else if !skipped || !silent {
                                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                                        format!(
                                            "🎉 새 버전 {} 출시! 상단 업데이트 버튼으로 설치할 수 있습니다.",
                                            release.tag_name
                                        )
                                    } else {
                                        format!(
                                            "🎉 KFlow {} is available! Click the top Update pill to install.",
                                            release.tag_name
                                        )
                                    };
                                }
                                self.ui_state.update_status = UpdateUiStatus::Available(release);
                            }
                            Ok(UpdateCheck::UpToDate {
                                latest, html_url, ..
                            }) => {
                                if !silent {
                                    self.ui_state.update_status = UpdateUiStatus::UpToDate {
                                        latest: latest.to_string(),
                                        html_url,
                                    };
                                }
                            }
                            Err(e) => {
                                if !silent {
                                    self.ui_state.update_status = UpdateUiStatus::Error(e);
                                }
                            }
                        }
                    }
                    UpdateWorkerMessage::DownloadProgress { downloaded, total } => {
                        if let UpdateUiStatus::Downloading {
                            downloaded: d,
                            total: t,
                            ..
                        } = &mut self.ui_state.update_status
                        {
                            *d = downloaded;
                            if total.is_some() {
                                *t = total;
                            }
                        }
                    }
                    UpdateWorkerMessage::InstallDone {
                        release,
                        silent,
                        result,
                    } => {
                        finished = true;
                        match result {
                            Ok(outcome) => {
                                self.ui_state.update_toast_dismissed = false;
                                self.ui_state.status_banner = match &outcome {
                                    InstallOutcome::ApkDownloaded { .. } => {
                                        if self.ui_state.lang.is_ko() {
                                            format!(
                                                "📲 KFlow {} 업데이트 다운로드 완료! '지금 설치'를 눌러 바로 업데이트하세요.",
                                                release.tag_name
                                            )
                                        } else {
                                            format!(
                                                "📲 KFlow {} APK ready! Tap 'Install Now' to update.",
                                                release.tag_name
                                            )
                                        }
                                    }
                                    _ => {
                                        if self.ui_state.lang.is_ko() {
                                            format!(
                                                "✅ KFlow {} 자동 업데이트 설치 완료! 재시작하여 새 버전을 적용하세요.",
                                                release.tag_name
                                            )
                                        } else {
                                            format!(
                                                "✅ KFlow {} installed! Restart to apply the update.",
                                                release.tag_name
                                            )
                                        }
                                    }
                                };
                                self.ui_state.update_status =
                                    UpdateUiStatus::Installed { release, outcome };
                            }
                            Err(e) => {
                                if self.update_cancel.load(Ordering::Relaxed) {
                                    self.ui_state.update_status =
                                        UpdateUiStatus::Available(release);
                                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                                        "⏹ 업데이트 다운로드가 취소되었습니다.".into()
                                    } else {
                                        "⏹ Update download cancelled.".into()
                                    };
                                } else if silent {
                                    // Quietly fall back to Available on transient background failure
                                    self.ui_state.update_status =
                                        UpdateUiStatus::Available(release);
                                } else {
                                    self.ui_state.update_status = UpdateUiStatus::Error(e.clone());
                                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                                        format!("업데이트 실패: {e}")
                                    } else {
                                        format!("Update failed: {e}")
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
        if finished {
            self.update_rx = None;
        }
        if let Some(release) = auto_install_release {
            self.start_update_install(release, true);
        } else if self.ui_state.auto_update_check
            && self.update_rx.is_none()
            && matches!(
                self.ui_state.update_status,
                UpdateUiStatus::Idle | UpdateUiStatus::UpToDate { .. }
            )
            && self.last_update_check_at.elapsed() >= self.update_check_interval
        {
            self.start_update_check(true);
        }
    }

    fn sync_window_title(&mut self) {
        let ko = self.ui_state.lang.is_ko();
        let title = format!(
            "{} — KFlow {} {}",
            display_name(&self.project.name, ko),
            env!("CARGO_PKG_VERSION"),
            if ko { "3D 유체 시뮬레이터" } else { "3D CFD" },
        );
        if title != self.window_title {
            if let Some(g) = &self.gfx {
                g.window.set_title(&title);
                self.window_title = title;
            }
        }
    }

    /// Closes the window, or first asks about unsaved changes. A second request goes through, so
    /// that the window can always be closed.
    fn request_exit(&mut self, relaunch: Option<PathBuf>) {
        if self.project == self.saved_project || self.ui_state.confirm_exit {
            self.exit_now(relaunch);
        } else {
            self.relaunch = relaunch;
            self.ui_state.confirm_exit = true;
        }
    }

    fn exit_now(&mut self, relaunch: Option<PathBuf>) {
        match relaunch.map(|exe| relaunch_binary(&exe)) {
            Some(Err(e)) => self.ui_state.status_banner = e,
            _ => self.pending_exit = true,
        }
    }

    /// Asks where to save and saves; `false` when cancelled or failed.
    fn save_project_dialog(&mut self) -> bool {
        #[cfg(not(target_os = "android"))]
        let path = {
            let known = self.project_path.as_deref();
            let name = known
                .and_then(|p| p.file_name())
                .map_or("simulation.kflow".into(), |n| n.to_string_lossy());
            let mut dialog = rfd::FileDialog::new()
                .set_file_name(name)
                .add_filter("KFlow Project", &["kflow"]);
            if let Some(dir) = known.and_then(|p| p.parent()) {
                dialog = dialog.set_directory(dir);
            }
            dialog.save_file()
        };
        #[cfg(target_os = "android")]
        let path = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("Documents/simulation.kflow"));

        let Some(mut path) = path else { return false };
        // Some file dialogs do not add the extension, without which the file would open as CAD
        if path.extension().is_none() {
            path.set_extension("kflow");
        }
        self.save_project(&path)
    }

    /// Writes project and solver state to `path` and reports the outcome.
    fn save_project(&mut self, path: &std::path::Path) -> bool {
        self.settle();
        match save_checkpoint_file(path, &self.project, &self.engine) {
            Ok(()) => {
                self.saved_project = self.project.clone();
                self.project_path = Some(path.to_path_buf());
                let (step, file) = (self.summary.steps, path.display());
                self.say(
                    format!("💾 체크포인트 저장 완료 (Step {step}): {file}"),
                    format!("💾 Checkpoint saved (step {step}): {file}"),
                );
                true
            }
            Err(e) => {
                self.say(format!("저장 실패: {e}"), format!("Could not save: {e}"));
                false
            }
        }
    }

    fn save_csv_dialog(&mut self, default_name: &str, csv: &str, label_ko: &str, label_en: &str) {
        #[cfg(not(target_os = "android"))]
        let path_opt = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("CSV", &["csv"])
            .save_file();
        #[cfg(target_os = "android")]
        let path_opt = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(format!("Documents/{default_name}")));
        if let Some(p) = path_opt {
            match std::fs::write(&p, csv) {
                Ok(()) => self.say(
                    format!("{label_ko} 저장 완료: {}", p.display()),
                    format!("{label_en} saved: {}", p.display()),
                ),
                Err(e) => self.say(format!("저장 실패: {e}"), format!("Could not save: {e}")),
            }
        }
    }

    fn poll_worker(&mut self) {
        let mut finished = false;
        let ko = self.ui_state.lang.is_ko();
        if let Some(rx) = &self.worker_rx {
            loop {
                let msg = match rx.try_recv() {
                    Ok(msg) => msg,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        // The job ended without a result (it panicked)
                        if !finished {
                            self.ui_state.status_banner = if ko {
                                "⚠ 백그라운드 작업이 내부 오류로 중단되었습니다.".into()
                            } else {
                                "⚠ The background job stopped because of an internal error.".into()
                            };
                        }
                        finished = true;
                        break;
                    }
                };
                match msg {
                    WorkerMessage::SweepProgress(done, total) => {
                        self.ui_state.worker_progress = Some((done, total));
                        self.ui_state.status_banner = if ko {
                            format!("⚡ 파라메트릭 스윕 실행 중… ({done}/{total})")
                        } else {
                            format!("⚡ Parametric sweep running… ({done}/{total})")
                        };
                    }
                    WorkerMessage::SweepDone { rows, cancelled } => {
                        let n = rows.len();
                        self.ui_state.sweep_results = rows;
                        self.ui_state.status_banner = match (cancelled, ko) {
                            (true, true) => format!("⏹ 파라메트릭 스윕 취소됨 ({n}개 완료)"),
                            (true, false) => format!("⏹ Sweep cancelled ({n} points done)"),
                            (false, true) => format!("⚡ 파라메트릭 스윕 완료 ({n}개 설계점)"),
                            (false, false) => format!("⚡ Sweep complete ({n} design points)"),
                        };
                        finished = true;
                    }
                    WorkerMessage::GridProgress(done, total) => {
                        self.ui_state.worker_progress = Some((done, total));
                        self.ui_state.status_banner = if ko {
                            format!("🔬 격자 독립성 검증 진행 중… ({done}/{total})")
                        } else {
                            format!("🔬 Grid-independence study running… ({done}/{total})")
                        };
                    }
                    WorkerMessage::GridDone { rows, cancelled } => {
                        let gci_str = rows
                            .last()
                            .and_then(|r| r.gci_pct)
                            .map(|g| format!(" · GCI = {g:.2}%"))
                            .unwrap_or_default();
                        let n = rows.len();
                        self.ui_state.grid_results = rows;
                        self.ui_state.status_banner = match (cancelled, ko) {
                            (true, true) => format!("⏹ 격자 검증 취소됨 ({n}/3 레벨 완료)"),
                            (true, false) => format!("⏹ Grid study cancelled ({n}/3 levels done)"),
                            (false, true) => format!("🔬 격자 독립성 검증 완료 ({n}단계{gci_str})"),
                            (false, false) => {
                                format!("🔬 Grid-independence study complete ({n} levels{gci_str})")
                            }
                        };
                        finished = true;
                    }
                    WorkerMessage::OptProgress(done, total) => {
                        self.ui_state.worker_progress = Some((done, total));
                        self.ui_state.status_banner = if ko {
                            format!("✨ 자동 설계 개선안 탐색 중… ({done}/{total})")
                        } else {
                            format!("✨ Auto-Design Optimizer running… ({done}/{total})")
                        };
                    }
                    WorkerMessage::OptDone { rows, cancelled } => {
                        let best_gain = rows
                            .iter()
                            .filter(|r| !r.is_baseline)
                            .map(|r| r.improvement_pct)
                            .fold(0.0f32, f32::max);
                        let n = rows.iter().filter(|r| !r.is_baseline).count();
                        self.ui_state.opt_results = rows;
                        self.ui_state.status_banner = if cancelled {
                            if ko {
                                format!("⏹ 자동 설계 최적화 취소됨 ({n}개 대안 평가)")
                            } else {
                                format!("⏹ Auto-Optimizer cancelled ({n} variants)")
                            }
                        } else if ko {
                            format!(
                                "✨ 자동 설계 개선안 탐색 완료 ({n}개 대안 · 최고 예상 개선 {:+.1}%)",
                                best_gain
                            )
                        } else {
                            format!(
                                "✨ Auto-Design Optimizer complete ({n} variants · best {:+.1}%)",
                                best_gain
                            )
                        };
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.worker_rx = None;
            self.ui_state.worker_busy = None;
            self.ui_state.worker_progress = None;
        }
    }

    fn poll_kreate_session(&mut self) {
        let Some(link) = self.kreate_session.as_mut() else {
            return;
        };
        let mut updated_parts = None;
        let ko = self.ui_state.lang.is_ko();
        for ev in link.poll() {
            match ev {
                SessionEvent::Joined { site, peers } => {
                    self.ui_state.kreate_status = if ko {
                        format!("Kreate 세션 참가 완료 (site {site}, 참여자 {peers}명)")
                    } else {
                        format!("Joined the Kreate session (site {site}, {peers} participants)")
                    };
                }
                SessionEvent::WaitingForScene => {
                    self.ui_state.kreate_status = if ko {
                        "Kreate 세션이 열려 있으나 아직 씬이 없습니다. 대기 중…".into()
                    } else {
                        "The Kreate session is open but has no scene yet. Waiting…".into()
                    };
                }
                SessionEvent::SceneUpdated { part_count, edits } => {
                    self.ui_state.kreate_status = if ko {
                        format!("Kreate 실시간 동기화 완료 ({part_count}개 메시 · 편집 #{edits})")
                    } else {
                        format!("Kreate live sync done ({part_count} meshes · edit #{edits})")
                    };
                    if let Ok(parts) = link.extract_parts(1) {
                        updated_parts = Some(parts);
                    }
                }
                SessionEvent::Offline(why) => {
                    self.ui_state.kreate_status = if ko {
                        format!("Kreate 세션 재연결 대기: {why}")
                    } else {
                        format!("Waiting to reconnect to the Kreate session: {why}")
                    };
                }
            }
        }
        if let Some(parts) = updated_parts {
            self.project.replace_parts(parts);
            self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
            self.rebuild_solver();
        }
    }

    /// Answers requests of MCP clients in the order they came in.
    fn poll_mcp_bridge(&mut self) {
        if let Some(bridge) = self.bridge.as_ref() {
            self.remote_queue.extend(bridge.pending());
        }
        while self.remote_run.is_none() {
            let Some(req) = self.remote_queue.pop_front() else {
                return;
            };
            self.answer_remote(req);
        }
    }

    fn answer_remote(&mut self, req: BridgeRequest) {
        let method = req.method.as_str();
        if method == "run_simulation" {
            match RunRequest::parse(&self.project, &req.params) {
                Ok(run) => {
                    let steps = run.steps;
                    self.remote_run = Some(RemoteRun {
                        req,
                        left: steps,
                        until_converged: run.until_converged,
                    });
                    self.replay_pos = None;
                    self.say(
                        format!("🔌 MCP 요청 해석 실행 중… (최대 {steps} 스텝)"),
                        format!("🔌 Running a simulation requested over MCP… (up to {steps} steps)"),
                    );
                    self.pump_solver();
                }
                Err(why) => req.answer(Err(why)),
            }
            return;
        }
        if matches!(method, "run_parametric_sweep" | "run_grid_independence") {
            // Works on copies of the project, so the window can go on
            let project = self.project.clone();
            self.say(
                "🔌 MCP 요청 비교 해석을 백그라운드에서 실행 중…",
                "🔌 Running a study requested over MCP in the background…",
            );
            std::thread::spawn(move || {
                let never = AtomicBool::new(false);
                let res = run_study(&project, &req.method, &req.params, &never);
                req.answer(res.unwrap_or_else(|| Err("unknown study".into())));
            });
            return;
        }

        self.settle();
        let before = self.project.clone();
        let host = WindowHost {
            solver_gpu: self.shared_gpu(),
            viewport: self.gfx.as_ref().map(|g| (g.device.clone(), g.queue.clone())),
            replaced: Cell::new(false),
        };
        let res = execute_on_parts(
            &mut self.project,
            &mut self.engine,
            &mut self.view,
            &mut self.camera,
            method,
            &req.params,
            &host,
        );
        if res.is_ok() {
            let path = req.params.get("path").and_then(|p| p.as_str()).map(PathBuf::from);
            let is_project = path
                .as_ref()
                .and_then(|p| p.extension())
                .is_some_and(|e| e.eq_ignore_ascii_case("kflow") || e.eq_ignore_ascii_case("json"));
            match method {
                "load_preset" => {
                    self.saved_project = self.project.clone();
                    self.project_path = None;
                }
                "open_file" if is_project => {
                    self.saved_project = self.project.clone();
                    self.project_path = path;
                }
                "open_file" => self.project_path = None,
                "save_project" => {
                    self.saved_project = self.project.clone();
                    self.project_path = path;
                }
                _ => {}
            }
        }
        if self.project != before {
            self.push_undo_snapshot(before);
        }
        if host.replaced.get() {
            let restored = self.engine.step_count() > 0;
            self.solver_replaced();
            if restored {
                self.ui_state.running = false;
                self.ui_state.auto_solve = None;
            }
        } else {
            self.summary = self.engine.summary(&self.project);
            self.sync_undo_base();
        }
        self.sync_histories();
        self.geom_dirty = true;
        req.answer(res);
    }

    /// Minimum interval between full geometry rebuilds while the solver is running. Adapts to the
    /// measured build cost so that large scenes leave the solver thread enough time to step.
    fn static_rebuild_interval(&self, auto_solve: bool) -> Duration {
        let (share, shortest) = if auto_solve { (6.0, 200) } else { (2.0, 33) };
        self.last_static_build_cost
            .mul_f32(share)
            .clamp(Duration::from_millis(shortest), Duration::from_millis(600))
    }

    /// `true` while the picture changes on every display refresh. Solver results and background
    /// jobs wake the window themselves.
    fn wants_continuous_redraw(&self) -> bool {
        let animating = self.ui_state.animate_flow
            && self
                .cached_geom
                .as_ref()
                .is_some_and(|g| g.has_animated_particles() || g.has_animated_slice());
        let replaying = self.ui_state.running && self.replay_pos.is_some();
        animating
            || replaying
            || self.pending_rebuild
            || matches!(self.ui_state.update_status, UpdateUiStatus::Downloading { .. })
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame_at).as_secs_f32().min(0.25);
        self.last_frame_at = now;
        self.ui_state.playback_speed = crate::playback::clamp_speed(self.ui_state.playback_speed);
        let speed = self.ui_state.playback_speed;
        if self.ui_state.animate_flow {
            // Visual time is decoupled from frame rate and solver rate: dt_visual = dt × speed
            self.anim_clock += dt * speed;
        }
        // Exponential moving average of the frame time for the status bar readout
        let ms = dt * 1000.0;
        self.ui_state.frame_ms = if self.ui_state.frame_ms <= 0.0 {
            ms
        } else {
            self.ui_state.frame_ms * 0.9 + ms * 0.1
        };

        if self.gfx.as_ref().is_some_and(|g| g.lost.load(Ordering::Relaxed)) {
            self.recover_graphics();
        }
        self.poll_worker();
        self.poll_updater();
        self.poll_kreate_session();
        self.poll_mcp_bridge();

        // Deferred solver rebuild once the user lets go of a slider / drag value
        let pointer_down_prev = self.egui_ctx.input(|i| i.pointer.any_down());
        if self.pending_rebuild && !pointer_down_prev {
            let snap = self.edit_undo_snapshot();
            self.push_undo_snapshot(snap);
            self.rebuild_solver();
        }

        if self.ui_state.running && !self.pending_rebuild && self.replay_pos.is_some() {
            // Replay playback: walk the recording at the same pace the live solver would run
            let pos = self.replay_pos.unwrap_or(0.0);
            let gap = self.recorder.step_gap_at(pos) as f32;
            let adv = self.ui_state.steps_per_frame.max(1) as f32 * 60.0 * dt * speed / gap;
            let max = self.recorder.len().saturating_sub(1) as f32;
            let next = pos + adv;
            if next >= max {
                // Reached the end of the recording: continue live
                self.replay_pos = None;
                self.geom_dirty = true;
            } else {
                self.replay_pos = Some(next);
                self.fields_dirty = true;
            }
        }
        self.pump_solver();
        if self.scene_replaced && self.gfx.is_some() {
            // Never show the old scene from the new camera
            self.settle();
            self.scene_replaced = false;
        }

        // Skip all GPU work while minimized / zero-sized (avoids surface errors & wasted power),
        // but keep a slow tick alive so a running simulation / background job still progresses.
        let minimized = self.gfx.as_ref().is_some_and(|g| {
            g.window.is_minimized() == Some(true) || g.config.width < 2 || g.config.height < 2
        });
        if minimized {
            // The solver keeps going: finished batches wake `user_event`
            self.next_repaint_at = None;
            return;
        }

        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };

        let sf = gfx.window.scale_factor().max(1.0) as f32;
        let logical_w = gfx.config.width as f32 / sf;
        let want_touch =
            cfg!(target_os = "android") || logical_w < 820.0 || self.ui_state.mobile_force;
        if want_touch != self.ui_state.touch_theme_applied {
            self.ui_state.touch_theme_applied = want_touch;
            self.palette = apply_theme_mode(&self.egui_ctx, self.ui_state.dark, want_touch);
        }
        // Level of detail: phones / tablets get a smaller tracer budget and streamline cap
        let budget = if cfg!(target_os = "android") || want_touch { 900 } else { 2400 };
        if self.view.particle_budget != budget {
            self.view.particle_budget = budget;
            self.geom_dirty = true;
        }
        if want_touch && self.view.streamline_count > 128 {
            self.view.streamline_count = 128;
            self.geom_dirty = true;
        }

        let raw_input = gfx.egui_state.take_egui_input(&gfx.window);
        let mut actions = Vec::new();
        let mut vp_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640.0, 480.0));

        let output = self.egui_ctx.run_ui(raw_input, |ui| {
            vp_rect = draw_shell(
                ui,
                self.palette,
                &mut self.ui_state,
                &mut self.project,
                &mut self.view,
                &mut self.camera,
                &self.summary,
                &self.shown_history,
                &self.shown_probe_history,
                gfx.vp_target.egui_id,
                &mut actions,
            );
        });

        gfx.egui_state
            .handle_platform_output(&gfx.window, output.platform_output);

        // Apply viewport texture updates BEFORE acquiring swapchain surface
        for (id, delta) in &output.textures_delta.set {
            gfx.egui_renderer
                .update_texture(&gfx.device, &gfx.queue, *id, delta);
        }

        let ppp = output.pixels_per_point;
        let region = viewport_pixel_size(vp_rect, ppp);
        let bucket = viewport_bucket_size(region);
        gfx.vp_target
            .ensure_size(&gfx.device, &mut gfx.egui_renderer, bucket.0, bucket.1);

        // Streamline pulse phase (shader) and tracer clock both follow the playback-scaled clock
        let pulse_phase = self.anim_clock * 0.42;
        if self.ui_state.animate_flow {
            // Only re-samples the animated comet tracers along the cached streamlines
            if let Some(geom) = self.cached_geom.as_mut() {
                geom.update_particles(self.anim_clock);
            }
        }
        if let Some(geom) = &self.cached_geom {
            self.ui_state.realtime_factor = geom.phys_seconds_per_visual * speed;
            self.ui_state.particle_count = geom.particle_count;
        }
        self.ui_state.replay_len = self.recorder.len();
        self.ui_state.replay_pos = self.replay_pos;
        self.ui_state.replay_step = self
            .replay_pos
            .map(|p| self.recorder.step_at_pos(p))
            .unwrap_or(self.summary.steps);
        self.ui_state.replay_range = (
            self.recorder.step_at(0).unwrap_or(0),
            self.recorder.last_step().unwrap_or(0),
        );

        if let Some(geom) = &self.cached_geom {
            gfx.vp_renderer.draw_region(
                &gfx.device,
                &gfx.queue,
                &gfx.vp_target.render_view,
                gfx.vp_target.size,
                region,
                &self.camera,
                geom,
                DrawOptions {
                    dark_bg: self.view.dark_background,
                    show_contours: self.view.show_contours,
                    anim_phase: pulse_phase,
                    depth_fog: self.ui_state.depth_fog,
                },
            );
        }

        use wgpu::CurrentSurfaceTexture as Acquired;
        let frame = match gfx.surface.get_current_texture() {
            Acquired::Success(f) => Some(f),
            Acquired::Suboptimal(f) => {
                gfx.surface.configure(&gfx.device, &gfx.config);
                Some(f)
            }
            Acquired::Outdated | Acquired::Lost => {
                gfx.surface.configure(&gfx.device, &gfx.config);
                None
            }
            _ => None,
        };

        if let Some(frame) = frame {
            let view = frame.texture.create_view(&Default::default());
            let paint_jobs = self.egui_ctx.tessellate(output.shapes, ppp);
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [gfx.config.width, gfx.config.height],
                pixels_per_point: ppp,
            };
            let mut encoder = gfx.device.create_command_encoder(&Default::default());
            let extra = gfx.egui_renderer.update_buffers(
                &gfx.device,
                &gfx.queue,
                &mut encoder,
                &paint_jobs,
                &screen,
            );
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("kflow egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                gfx.egui_renderer
                    .render(&mut pass.forget_lifetime(), &paint_jobs, &screen);
            }
            gfx.queue
                .submit(extra.into_iter().chain(Some(encoder.finish())));
            frame.present();
        }

        for id in &output.textures_delta.free {
            gfx.egui_renderer.free_texture(id);
        }

        // egui's own repaint scheduling (tooltips, spinners, text cursor blink, animations)
        let egui_delay = output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|v| v.repaint_delay)
            .unwrap_or(Duration::MAX);

        let pointer_down = self.egui_ctx.input(|i| i.pointer.any_down());
        if !actions.is_empty() {
            self.process_actions(actions, pointer_down);
        }
        self.pump_solver();

        self.sync_window_title();

        // Persist playback / visualization preferences once a drag has finished
        if !pointer_down {
            let prefs = ViewPrefs::capture(&self.ui_state, &self.view);
            if prefs != self.saved_prefs {
                prefs.save();
                self.saved_prefs = prefs;
            }
        }

        // Event-driven redraw: idle viewports no longer spin the GPU/CPU at full vsync.
        self.next_repaint_at = None;
        if self.wants_continuous_redraw() || egui_delay.is_zero() || self.scene_replaced {
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        } else if egui_delay < Duration::from_secs(3600) {
            self.next_repaint_at = Some(Instant::now() + egui_delay);
        }
    }
}

fn load_window_icon() -> Option<winit::window::Icon> {
    const ICON_PNG: &[u8] = include_bytes!("../../../assets/icons/kflow-icon-128.png");
    let img = image::load_from_memory_with_format(ICON_PNG, image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    winit::window::Icon::from_rgba(rgba.into_raw(), w, h).ok()
}

impl ApplicationHandler<UserWake> for KFlowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("KFlow")
            .with_inner_size(LogicalSize::new(1360.0, 840.0));
        if let Some(icon) = load_window_icon() {
            attrs = attrs.with_window_icon(Some(icon));
        }
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => return self.fail_startup(event_loop, &e.to_string()),
        };
        match GfxState::new(window.clone(), &self.egui_ctx) {
            Ok(gfx) => self.gfx = Some(gfx),
            Err(e) => return self.fail_startup(event_loop, &e),
        }

        // Move the solver to the window's GPU
        self.rebuild_solver();
        if let Some(p) = self.initial_file.take() {
            self.open_path(&p);
        }
        window.request_redraw();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserWake) {
        match event {
            // Keep the solver busy without waiting for the next display refresh
            UserWake::SolverBatch => {
                self.pump_solver();
                if self.remote_run.is_none() && !self.remote_queue.is_empty() {
                    self.poll_mcp_bridge();
                }
            }
            // A minimised window is not redrawn but still has to answer
            UserWake::BridgeRequest => self.poll_mcp_bridge(),
            _ => {}
        }
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        // Periodic background auto-update check (zero CPU while idle — wakes once per interval)
        let update_due_at = if self.ui_state.auto_update_check
            && self.update_rx.is_none()
            && matches!(
                self.ui_state.update_status,
                UpdateUiStatus::Idle | UpdateUiStatus::UpToDate { .. }
            ) {
            let due = self.last_update_check_at + self.update_check_interval;
            if now >= due {
                self.start_update_check(true);
                None
            } else {
                Some(due)
            }
        } else {
            None
        };

        let repaint_wake = match self.next_repaint_at {
            Some(at) if now >= at => {
                self.next_repaint_at = None;
                if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
                None
            }
            other => other,
        };

        if self.next_batch_at.is_some_and(|at| now >= at) {
            self.pump_solver();
        }

        let next = [repaint_wake, update_due_at, self.next_batch_at]
            .into_iter()
            .flatten()
            .min();
        event_loop.set_control_flow(next.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(gfx) = &mut self.gfx {
            let resp = gfx.egui_state.on_window_event(&gfx.window, &event);
            if resp.repaint {
                gfx.window.request_redraw();
            }
        }
        match event {
            WindowEvent::CloseRequested => {
                self.request_exit(None);
                if self.pending_exit {
                    event_loop.exit();
                } else if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gfx) = &mut self.gfx {
                    if new_size.width > 0 && new_size.height > 0 {
                        gfx.config.width = new_size.width;
                        gfx.config.height = new_size.height;
                        gfx.surface.configure(&gfx.device, &gfx.config);
                    }
                    gfx.window.request_redraw();
                }
            }
            WindowEvent::DroppedFile(path) => {
                self.open_path(&path);
                if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if self.pending_exit {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
}

pub fn run_event_loop(event_loop: EventLoop<UserWake>, initial_file: Option<PathBuf>) {
    let proxy = event_loop.create_proxy();
    let mut app = KFlowApp::new(proxy, initial_file);
    let _ = event_loop.run_app(&mut app);
}

fn show_fatal_error(ko: bool, reason: &str) {
    let text = if ko {
        format!(
            "3D 화면을 표시할 그래픽 장치를 열 수 없습니다.\n그래픽 드라이버를 최신 버전으로 업데이트한 뒤 다시 실행해 주세요.\n\n({reason})"
        )
    } else {
        format!(
            "KFlow could not open a graphics device for its 3D view.\nPlease update the graphics driver and start KFlow again.\n\n({reason})"
        )
    };
    eprintln!("KFlow: {text}");
    #[cfg(not(target_os = "android"))]
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("KFlow")
        .set_description(text)
        .show();
}

fn open_html_in_browser(path: &std::path::Path) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("rundll32.exe")
            .arg("url.dll,FileProtocolHandler")
            .arg(path)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
    #[cfg(target_os = "android")]
    {
        let _ = path;
    }
}

