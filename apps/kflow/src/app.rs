//! Native cross-platform winit + wgpu + egui application loop for Windows, macOS, Linux, and Android.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use kflow_kreate::{
    read_kreate_or_cad_file, KreateBridgeClient, KreateSessionLink, SessionEvent,
};
use kflow_mcp_core::bridge::BridgeServer;
use kflow_mcp_core::execute_on_parts;
use kflow_model::{preset_by_id, Project};
use kflow_render::{
    build_scene_geometry, render_png_with_device, OrbitCamera, SceneGeometryBuffers,
    ViewportRenderer, ViewportSettings,
};
use kflow_solver::{
    export_colored_mesh_obj, export_grid_study_csv, export_line_rake_csv, export_markdown_report,
    export_probe_history_csv, export_slice_csv, export_sweep_csv, export_vti_xml, export_vtk,
    load_checkpoint_file, probe_at_point, run_grid_independence_study,
    run_parametric_sweep_with_progress, sample_line_rake, save_checkpoint_file, GridStudyRow,
    SimulationEngine, SimulationSummary, SweepRow,
};
use kflow_updater::{
    check_for_update, cleanup_previous_update, download_and_install_update, open_release_page,
    relaunch_binary, trigger_android_apk_install, InstallOutcome, ReleaseInfo, UpdateCheck,
    UpdaterPrefs,
};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowId};

use crate::theme::{apply_theme, apply_theme_mode, install_fonts, Palette};
use crate::ui::{
    draw_shell, AutoSolvePhase, AutoSolveState, BaselineSnapshot, EasyStep, UiAction, UiState,
    UpdateUiStatus,
};

#[derive(Debug)]
pub enum UserWake {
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
        let round = |v: u32| v.max(64).div_ceil(64) * 64;
        let wanted = (round(width), round(height));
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
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    vp_renderer: ViewportRenderer,
    vp_target: ViewportTarget,
}

pub struct KFlowApp {
    proxy: EventLoopProxy<UserWake>,
    egui_ctx: egui::Context,
    palette: Palette,
    gfx: Option<GfxState>,
    project: Project,
    undo_stack: Vec<Project>,
    redo_stack: Vec<Project>,
    engine: SimulationEngine,
    summary: SimulationSummary,
    view: ViewportSettings,
    camera: OrbitCamera,
    ui_state: UiState,
    cached_geom: Option<SceneGeometryBuffers>,
    geom_dirty: bool,
    started_at: Instant,
    last_visual_sync: Instant,
    bridge: Option<BridgeServer>,
    kreate_session: Option<KreateSessionLink>,
    initial_file: Option<PathBuf>,
    worker_rx: Option<mpsc::Receiver<WorkerMessage>>,
    worker_cancel: Arc<AtomicBool>,
    update_rx: Option<mpsc::Receiver<UpdateWorkerMessage>>,
    update_cancel: Arc<AtomicBool>,
    pending_exit: bool,
}

impl KFlowApp {
    pub fn new(proxy: EventLoopProxy<UserWake>, initial_file: Option<PathBuf>) -> Self {
        cleanup_previous_update();
        let updater_prefs = UpdaterPrefs::load();

        let project = Project::default();
        let engine = SimulationEngine::new_cpu(&project);
        let summary = engine.summary(&project);
        let mut camera = OrbitCamera::default();
        camera.fit_bounds(project.domain.min, project.domain.max);

        let egui_ctx = egui::Context::default();
        install_fonts(&egui_ctx);
        let palette = apply_theme(&egui_ctx, true);

        let mut ui_state = UiState::default();
        ui_state.auto_update_check = updater_prefs.auto_check_on_startup;
        ui_state.skipped_update_tag = updater_prefs.skipped_version.clone();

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

        let mut app = Self {
            proxy,
            egui_ctx,
            palette,
            gfx: None,
            project,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            engine,
            summary,
            view: ViewportSettings::default(),
            camera,
            ui_state,
            cached_geom: None,
            geom_dirty: true,
            started_at: Instant::now(),
            last_visual_sync: Instant::now(),
            bridge,
            kreate_session: None,
            initial_file,
            worker_rx: None,
            worker_cancel: Arc::new(AtomicBool::new(false)),
            update_rx: None,
            update_cancel: Arc::new(AtomicBool::new(false)),
            pending_exit: false,
        };

        if updater_prefs.auto_check_on_startup {
            app.start_update_check(true);
        }
        app
    }

    fn push_undo_snapshot(&mut self, snapshot: Project) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 30 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.ui_state.can_undo = !self.undo_stack.is_empty();
        self.ui_state.can_redo = false;
    }

    fn rebuild_solver(&mut self) {
        let shared_gpu = self
            .gfx
            .as_ref()
            .map(|g| (g.device.clone(), g.queue.clone(), g.adapter_name.clone()));
        self.engine = SimulationEngine::new(&self.project, shared_gpu);
        self.summary = self.engine.summary(&self.project);
        if self.ui_state.rake_show_3d {
            self.refresh_line_rake();
        } else {
            self.view.active_rake = None;
            self.ui_state.rake_points.clear();
        }
        self.geom_dirty = true;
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
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    if let Some(c) = ckpt {
                        let step = c.step_count;
                        self.engine.restore_checkpoint(c);
                        self.summary = self.engine.summary(&self.project);
                        self.geom_dirty = true;
                        self.ui_state.running = false;
                        self.ui_state.status_banner = format!(
                            "💾 체크포인트 복원 완료 (Step {step}): {}",
                            path.display()
                        );
                    } else {
                        self.ui_state.status_banner =
                            format!("프로젝트 열기 완료: {}", path.display());
                    }
                }
                Err(e) => self.ui_state.status_banner = format!("열기 실패: {e}"),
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
                    self.project.parts = parts;
                    self.project.next_part_id = self.project.parts.len() as u64 + 1;
                    self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.ui_state.auto_solve = None;
                    self.ui_state.goal_wizard_open = true;
                    self.ui_state.status_banner = format!(
                        "CAD/Kreate 모델 가져오기 완료 ({}개 부품) — 목적별 자동 설정을 선택하세요: {}",
                        self.project.parts.len(),
                        path.display()
                    );
                }
                Err(e) => self.ui_state.status_banner = format!("모델 가져오기 실패: {e}"),
            }
        }
    }

    fn process_actions(&mut self, actions: Vec<UiAction>, pre_ui_snapshot: Project) {
        let mut pushed_undo_this_frame = false;
        for act in actions {
            match act {
                UiAction::LoadPreset(id) => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project = preset_by_id(&id);
                    self.view.selected_part_id = None;
                    self.view.active_probe = None;
                    self.ui_state.last_click_probe = None;
                    self.ui_state.auto_solve = None;
                    self.ui_state.sweep_results.clear();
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
                    self.ui_state.status_banner = format!("프리셋 로드됨: {}", self.project.name);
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
                        self.ui_state.status_banner =
                            "Android에서는 앱 Documents 폴더 또는 Kreate 세션 연결을 사용해 주세요."
                                .into();
                    }
                }
                UiAction::SaveProjectDialog => {
                    #[cfg(not(target_os = "android"))]
                    let path_opt = rfd::FileDialog::new()
                        .set_file_name("simulation.kflow")
                        .add_filter("KFlow Project", &["kflow"])
                        .save_file();
                    #[cfg(target_os = "android")]
                    let path_opt = std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join("Documents/simulation.kflow"));

                    if let Some(p) = path_opt {
                        match save_checkpoint_file(&p, &self.project, &self.engine) {
                            Ok(()) => {
                                self.ui_state.status_banner = format!(
                                    "💾 체크포인트 저장 완료 (Step {}): {}",
                                    self.engine.step_count(),
                                    p.display()
                                );
                            }
                            Err(e) => self.ui_state.status_banner = format!("저장 실패: {e}"),
                        }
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
                                let idx = ((self.view.slice_pos
                                    * (self.engine.grid().dims[ax] - 1) as f32)
                                    .round() as usize)
                                    .min(self.engine.grid().dims[ax] - 1);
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
                            Ok(()) => {
                                self.ui_state.status_banner =
                                    format!("내보내기 완료: {}", p.display())
                            }
                            Err(e) => self.ui_state.status_banner = format!("내보내기 실패: {e}"),
                        }
                    }
                }
                UiAction::KreateImportLive { selected_only } => {
                    match KreateBridgeClient::connect()
                        .and_then(|c| c.import_live_parts(selected_only, 1))
                    {
                        Ok((parts, msg)) => {
                            self.project.name = "Kreate 실시간 연동 씬".into();
                            self.project.preset_id = None;
                            self.project.parts = parts;
                            self.project.next_part_id = self.project.parts.len() as u64 + 1;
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
                        self.ui_state.kreate_status = "Kreate 공동 편집 세션 연결 종료됨".into();
                    } else {
                        let link = KreateSessionLink::new(
                            &self.ui_state.kreate_session_addr,
                            &self.ui_state.kreate_session_key,
                        );
                        self.ui_state.kreate_status =
                            format!("Kreate 세션({}) 접속 시도 중…", link.address());
                        self.kreate_session = Some(link);
                        self.ui_state.kreate_session_active = true;
                    }
                }
                UiAction::RebuildSolver => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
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
                    self.engine.step_n(n);
                    self.engine.record_probes(&self.project);
                    self.summary = self.engine.summary(&self.project);
                    if let Some(ap) = self.view.active_probe {
                        self.ui_state.last_click_probe =
                            Some(probe_at_point(ap, self.engine.grid(), self.engine.fields()));
                    }
                    if self.ui_state.rake_show_3d {
                        self.refresh_line_rake();
                    }
                    self.geom_dirty = true;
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
                            self.ui_state.status_banner = format!(
                                "선택됨: {} ({})",
                                p.name,
                                p.role.summary_label(self.ui_state.lang.is_ko())
                            );
                        }
                    }
                    self.geom_dirty = true;
                }
                UiAction::ProbeAtUv(uv, aspect) => {
                    if let Some(pt) =
                        self.camera
                            .pick_slice_point(uv, aspect, &self.project, &self.view)
                    {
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
                    }
                }
                UiAction::PinActiveProbe => {
                    if let Some(pt) = self.view.active_probe {
                        if !pushed_undo_this_frame {
                            self.push_undo_snapshot(pre_ui_snapshot.clone());
                            pushed_undo_this_frame = true;
                        }
                        let name = format!("P-{}", self.project.next_probe_id);
                        self.project.add_probe(&name, pt);
                        self.engine.record_probes(&self.project);
                        self.summary = self.engine.summary(&self.project);
                        self.geom_dirty = true;
                        self.ui_state.status_banner = format!("📍 유동 센서 고정됨: {name}");
                    }
                }
                UiAction::AddCenterProbe => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
                        pushed_undo_this_frame = true;
                    }
                    let c = self.project.domain.center();
                    let name = format!("P-{}", self.project.next_probe_id);
                    self.project.add_probe(&name, c);
                    self.engine.record_probes(&self.project);
                    self.summary = self.engine.summary(&self.project);
                    self.geom_dirty = true;
                    self.ui_state.status_banner = format!("📍 중심 유동 센서 추가됨: {name}");
                }
                UiAction::RemoveProbe(id) => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project.probes.retain(|p| p.id != id);
                    self.summary = self.engine.summary(&self.project);
                    self.geom_dirty = true;
                }
                UiAction::RunParametricSweep => {
                    if self.worker_rx.is_some() {
                        continue;
                    }
                    let values: Vec<f32> = self
                        .ui_state
                        .sweep_values_str
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f32>().ok())
                        .collect();
                    if values.is_empty() {
                        self.ui_state.status_banner =
                            "스윕 값 형식 오류 (예: 1.0, 2.5, 4.5)".into();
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
                        self.ui_state.status_banner = format!(
                            "⚡ 파라메트릭 스윕 백그라운드 실행 중… (0/{total})"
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
                    self.ui_state.status_banner =
                        "🔬 격자 독립성 검증(Fast→Standard→Fine) 백그라운드 실행 중…".into();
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
                    self.ui_state.status_banner = "⏹ 백그라운드 작업 취소 요청 중…".into();
                }
                UiAction::ExportSweepCsv => {
                    if !self.ui_state.sweep_results.is_empty() {
                        let csv = export_sweep_csv(
                            self.ui_state.sweep_param,
                            &self.ui_state.sweep_results,
                        );
                        self.save_csv_dialog("kflow_sweep.csv", &csv, "스윕 CSV");
                    }
                }
                UiAction::ExportGridStudyCsv => {
                    if !self.ui_state.grid_results.is_empty() {
                        let csv = export_grid_study_csv(&self.ui_state.grid_results);
                        self.save_csv_dialog("kflow_grid_study.csv", &csv, "격자 검증 CSV");
                    }
                }
                UiAction::ExportProbeHistoryCsv => {
                    if !self.engine.probe_history.is_empty() {
                        let csv =
                            export_probe_history_csv(&self.project, &self.engine.probe_history);
                        self.save_csv_dialog("kflow_probe_history.csv", &csv, "센서 시계열 CSV");
                    }
                }
                UiAction::FixMmToMeters => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project.scale_all_parts(0.001);
                    self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
                    self.camera
                        .fit_bounds(self.project.domain.min, self.project.domain.max);
                    self.rebuild_solver();
                    self.ui_state.status_banner =
                        "🔧 모든 CAD 부품을 mm → m (×0.001) 단위로 자동 보정했습니다.".into();
                }
                UiAction::FixExpandDomain => {
                    if !pushed_undo_this_frame {
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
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
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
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
                        Some(AutoSolveState::new(0, self.project.domain.grid_preset));
                    self.ui_state.running = true;
                    if self.ui_state.easy_mode {
                        self.ui_state.easy_step = EasyStep::FlowQuality;
                    }
                    let ko = self.ui_state.lang.is_ko();
                    self.ui_state.status_banner = if ko {
                        format!("🪄 '{}' 자동 설정 적용 완료 — 원클릭 자동 해석을 시작합니다.", goal.label(true))
                    } else {
                        format!("🪄 Applied '{}' auto-setup — starting 1-Click Auto-Solve.", goal.label(false))
                    };
                }
                UiAction::StartAutoSolve => {
                    let cur_step = self.engine.step_count();
                    self.ui_state.auto_solve =
                        Some(AutoSolveState::new(cur_step, self.project.domain.grid_preset));
                    self.ui_state.running = true;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        "🚀 원클릭 자동 해석 시작 (워밍업 → 안정화 → 시간 평균화)…".into()
                    } else {
                        "🚀 Starting 1-Click Auto-Solve (Warmup → Stabilizing → Averaging)…".into()
                    };
                }
                UiAction::CancelAutoSolve => {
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
                        self.push_undo_snapshot(pre_ui_snapshot.clone());
                        pushed_undo_this_frame = true;
                    }
                    self.project.domain.grid_preset = next_grid;
                    let shared_gpu = self
                        .gfx
                        .as_ref()
                        .map(|g| (g.device.clone(), g.queue.clone(), g.adapter_name.clone()));
                    self.engine.refine_with_warm_start(&self.project, shared_gpu);
                    self.summary = self.engine.summary(&self.project);
                    if self.ui_state.rake_show_3d {
                        self.refresh_line_rake();
                    }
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
                        self.start_update_install(release);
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
                UiAction::OpenUpdateReleasePage(url) => {
                    if let Err(e) = open_release_page(url.as_deref()) {
                        self.ui_state.status_banner = e;
                    }
                }
                UiAction::RelaunchUpdatedApp(exe_path) => match relaunch_binary(&exe_path) {
                    Ok(()) => {
                        self.pending_exit = true;
                    }
                    Err(e) => {
                        self.ui_state.status_banner = e;
                    }
                },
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
                    self.engine.reset_time_averages();
                    self.summary = self.engine.summary(&self.project);
                    if self.ui_state.rake_show_3d {
                        self.refresh_line_rake();
                    }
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
                        self.save_csv_dialog("kflow_line_rake.csv", &csv, "라인 프로파일 CSV");
                    }
                }
            }
        }
    }

    fn refresh_line_rake(&mut self) {
        let dmin = self.project.domain.min;
        let dmax = self.project.domain.max;
        let to_world = |n: [f32; 3]| -> [f32; 3] {
            [
                dmin[0] + (dmax[0] - dmin[0]) * n[0].clamp(0.0, 1.0),
                dmin[1] + (dmax[1] - dmin[1]) * n[1].clamp(0.0, 1.0),
                dmin[2] + (dmax[2] - dmin[2]) * n[2].clamp(0.0, 1.0),
            ]
        };
        let a = to_world(self.ui_state.rake_norm_a);
        let b = to_world(self.ui_state.rake_norm_b);
        self.view.active_rake = if self.ui_state.rake_show_3d {
            Some((a, b))
        } else {
            None
        };
        self.ui_state.rake_points =
            sample_line_rake(a, b, 64, self.engine.grid(), self.engine.fields());
    }

    fn start_update_check(&mut self, silent: bool) {
        if self.update_rx.is_some() {
            return;
        }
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

    fn start_update_install(&mut self, release: ReleaseInfo) {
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
        let (tx, rx) = mpsc::channel();
        let proxy = self.proxy.clone();
        self.update_rx = Some(rx);
        std::thread::spawn(move || {
            let mut last_sent = 0u64;
            let result = download_and_install_update(&release, &cancel, |dl, tot| {
                // Throttle UI channel updates to every ~256 KB
                if dl == 0 || dl.saturating_sub(last_sent) >= 256 * 1024 || tot == Some(dl) {
                    last_sent = dl;
                    let _ = tx.send(UpdateWorkerMessage::DownloadProgress {
                        downloaded: dl,
                        total: tot,
                    });
                    let _ = proxy.send_event(UserWake::WorkerUpdate);
                }
            });
            let _ = tx.send(UpdateWorkerMessage::InstallDone { release, result });
            let _ = proxy.send_event(UserWake::WorkerUpdate);
        });
    }

    fn poll_updater(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.update_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    UpdateWorkerMessage::CheckDone { silent, result } => {
                        finished = true;
                        match result {
                            Ok(UpdateCheck::UpdateAvailable { release, .. }) => {
                                let skipped = self.ui_state.skipped_update_tag.as_deref()
                                    == Some(release.tag_name.as_str());
                                if !skipped || !silent {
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
                    UpdateWorkerMessage::InstallDone { release, result } => {
                        finished = true;
                        match result {
                            Ok(outcome) => {
                                self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                                    format!(
                                        "✅ KFlow {} 업데이트 설치 완료! 재시작하여 새 버전을 적용하세요.",
                                        release.tag_name
                                    )
                                } else {
                                    format!(
                                        "✅ KFlow {} installed! Restart to apply the update.",
                                        release.tag_name
                                    )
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
                                } else {
                                    self.ui_state.update_status = UpdateUiStatus::Error(e.clone());
                                    self.ui_state.status_banner = format!("업데이트 실패: {e}");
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
    }

    fn save_csv_dialog(&mut self, default_name: &str, csv: &str, label: &str) {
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
                Ok(()) => {
                    self.ui_state.status_banner = format!("{label} 저장 완료: {}", p.display());
                }
                Err(e) => {
                    self.ui_state.status_banner = format!("저장 실패: {e}");
                }
            }
        }
    }

    fn poll_worker(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.worker_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    WorkerMessage::SweepProgress(done, total) => {
                        self.ui_state.worker_progress = Some((done, total));
                        self.ui_state.status_banner =
                            format!("⚡ 파라메트릭 스윕 실행 중… ({done}/{total})");
                    }
                    WorkerMessage::SweepDone { rows, cancelled } => {
                        let n = rows.len();
                        self.ui_state.sweep_results = rows;
                        self.ui_state.status_banner = if cancelled {
                            format!("⏹ 파라메트릭 스윕 취소됨 ({n}개 완료)")
                        } else {
                            format!("⚡ 파라메트릭 스윕 완료 ({n}개 설계점)")
                        };
                        finished = true;
                    }
                    WorkerMessage::GridProgress(done, total) => {
                        self.ui_state.worker_progress = Some((done, total));
                        self.ui_state.status_banner =
                            format!("🔬 격자 독립성 검증 진행 중… ({done}/{total})");
                    }
                    WorkerMessage::GridDone { rows, cancelled } => {
                        let gci_str = rows
                            .last()
                            .and_then(|r| r.gci_pct)
                            .map(|g| format!(" · GCI = {g:.2}%"))
                            .unwrap_or_default();
                        let n = rows.len();
                        self.ui_state.grid_results = rows;
                        self.ui_state.status_banner = if cancelled {
                            format!("⏹ 격자 검증 취소됨 ({n}/3 레벨 완료)")
                        } else {
                            format!("🔬 격자 독립성 검증 완료 ({n}단계{gci_str})")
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
        for ev in link.poll() {
            match ev {
                SessionEvent::Joined { site, peers } => {
                    self.ui_state.kreate_status =
                        format!("Kreate 세션 참가 완료 (site {site}, 참여자 {peers}명)");
                }
                SessionEvent::WaitingForScene => {
                    self.ui_state.kreate_status =
                        "Kreate 세션이 열려 있으나 아직 씬이 없습니다. 대기 중…".into();
                }
                SessionEvent::SceneUpdated { part_count, edits } => {
                    self.ui_state.kreate_status =
                        format!("Kreate 실시간 동기화 완료 ({part_count}개 메시 · 편집 #{edits})");
                    if let Ok(parts) = link.extract_parts(1) {
                        updated_parts = Some(parts);
                    }
                }
                SessionEvent::Offline(why) => {
                    self.ui_state.kreate_status = format!("Kreate 세션 재연결 대기: {why}");
                }
            }
        }
        if let Some(parts) = updated_parts {
            self.project.parts = parts;
            self.project.next_part_id = self.project.parts.len() as u64 + 1;
            self.project.fit_domain_around_parts(0.6, 1.4, 0.5);
            self.rebuild_solver();
        }
    }

    fn poll_mcp_bridge(&mut self) {
        let Some(bridge) = self.bridge.as_ref() else {
            return;
        };
        let pending = bridge.pending();
        if pending.is_empty() {
            return;
        }
        for req in pending {
            let dev_pair = self.gfx.as_ref().map(|g| (g.device.clone(), g.queue.clone()));
            let capture_fn = |proj: &Project,
                              eng: &SimulationEngine,
                              view: &ViewportSettings,
                              cam: &OrbitCamera,
                              w: u32,
                              h: u32|
             -> Result<Vec<u8>, String> {
                if let Some((dev, queue)) = &dev_pair {
                    render_png_with_device(
                        dev,
                        queue,
                        proj,
                        eng.grid(),
                        eng.fields(),
                        view,
                        cam,
                        w,
                        h,
                    )
                } else {
                    kflow_render::render_headless_png(proj, eng.grid(), eng.fields(), view, cam, w, h)
                }
            };
            let res = execute_on_parts(
                &mut self.project,
                &mut self.engine,
                &mut self.view,
                &mut self.camera,
                &req.method,
                &req.params,
                Some(&capture_fn),
            );
            req.answer(res);
            self.summary = self.engine.summary(&self.project);
            self.geom_dirty = true;
        }
    }

    fn render_frame(&mut self) {
        self.poll_worker();
        self.poll_updater();
        self.poll_kreate_session();
        self.poll_mcp_bridge();

        if self.ui_state.running {
            let auto_active = self
                .ui_state
                .auto_solve
                .as_ref()
                .is_some_and(|a| a.phase != AutoSolvePhase::Completed);
            let sync_now = !self.engine.is_gpu()
                || self.project.domain.multiphase_vof
                || self.last_visual_sync.elapsed().as_millis() >= 85
                || auto_active;
            if self
                .engine
                .step_n_fast(self.ui_state.steps_per_frame, sync_now)
                .is_some()
            {
                self.last_visual_sync = Instant::now();
                self.engine.record_probes(&self.project);
                self.summary = self.engine.summary(&self.project);
                if let Some(ap) = self.view.active_probe {
                    self.ui_state.last_click_probe =
                        Some(probe_at_point(ap, self.engine.grid(), self.engine.fields()));
                }
                if self.ui_state.rake_show_3d {
                    self.refresh_line_rake();
                }
                self.geom_dirty = true;

                // Drive 1-Click Auto-Solve state machine: Warmup -> Stabilizing -> TimeAveraging -> Completed
                let mut auto_finished = false;
                let mut reset_avg_now = false;
                if let Some(auto) = self.ui_state.auto_solve.as_mut() {
                    let cur = self.summary.steps;
                    if cur < auto.warmup_target {
                        auto.phase = AutoSolvePhase::Warmup;
                    } else if cur < auto.stabilize_target && !self.summary.converged {
                        auto.phase = AutoSolvePhase::Stabilizing;
                    } else if cur < auto.avg_target {
                        if !auto.washout_reset_done {
                            auto.washout_reset_done = true;
                            reset_avg_now = true;
                        }
                        auto.phase = AutoSolvePhase::TimeAveraging;
                    } else {
                        auto.phase = AutoSolvePhase::Completed;
                        auto_finished = true;
                    }
                }
                if reset_avg_now {
                    self.engine.reset_time_averages();
                }
                if auto_finished {
                    self.summary = self.engine.summary(&self.project);
                    self.ui_state.running = false;
                    if self.ui_state.easy_mode {
                        self.ui_state.easy_step = EasyStep::ResultsCompare;
                    }
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        format!(
                            "✅ 원클릭 자동 해석 완료 (Step {}, 해석 신뢰도 {:.0}%)",
                            self.summary.steps, self.summary.confidence_pct
                        )
                    } else {
                        format!(
                            "✅ Auto-Solve complete (Step {}, Confidence {:.0}%)",
                            self.summary.steps, self.summary.confidence_pct
                        )
                    };
                } else if !auto_active
                    && self.project.domain.auto_stop_converged
                    && self.summary.converged
                {
                    self.ui_state.running = false;
                    self.ui_state.status_banner = if self.ui_state.lang.is_ko() {
                        format!(
                            "✅ 수렴 기준 도달 (Step {}) — 자동 일시정지됨",
                            self.summary.steps
                        )
                    } else {
                        format!("✅ Converged at Step {} — auto-paused", self.summary.steps)
                    };
                }
            }
        }

        let pre_ui_snapshot = self.project.clone();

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
                &self.engine.history,
                &self.engine.probe_history,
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
        let vp_w = (vp_rect.width() * ppp).round().max(64.0) as u32;
        let vp_h = (vp_rect.height() * ppp).round().max(64.0) as u32;
        gfx.vp_target
            .ensure_size(&gfx.device, &mut gfx.egui_renderer, vp_w, vp_h);

        let anim_time = self.started_at.elapsed().as_secs_f32() * 0.42;
        if self.geom_dirty || self.view.show_particles || self.cached_geom.is_none() {
            let geom = build_scene_geometry(
                &self.project,
                self.engine.grid(),
                self.engine.fields(),
                &self.view,
                anim_time,
            );
            self.ui_state.field_min = geom.field_min;
            self.ui_state.field_max = geom.field_max;
            self.ui_state.peak_pos = geom.peak_pos;
            self.ui_state.peak_value = geom.peak_value;
            self.cached_geom = Some(geom);
            self.geom_dirty = false;
        }

        if let Some(geom) = &self.cached_geom {
            gfx.vp_renderer.draw(
                &gfx.device,
                &gfx.queue,
                &gfx.vp_target.render_view,
                gfx.vp_target.size.0,
                gfx.vp_target.size.1,
                &self.camera,
                geom,
                self.view.dark_background,
                self.view.show_contours,
                anim_time,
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

        if !actions.is_empty() {
            self.process_actions(actions, pre_ui_snapshot);
        }

        if let Some(g) = &self.gfx {
            g.window.request_redraw();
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
            .with_title(format!(
                "KFlow {} — 3D 유체 시뮬레이터 (CFD)",
                env!("CARGO_PKG_VERSION")
            ))
            .with_inner_size(LogicalSize::new(1360.0, 840.0));
        if let Some(icon) = load_window_icon() {
            attrs = attrs.with_window_icon(Some(icon));
        }
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc.with_env());
        let surface = instance
            .create_surface(window.clone())
            .expect("create wgpu surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("find suitable GPU/Vulkan adapter");

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kflow device"),
            required_features: wgpu::Features::empty(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("request wgpu device");

        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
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

        self.gfx = Some(GfxState {
            window: window.clone(),
            surface,
            config,
            device,
            queue,
            adapter_name,
            egui_state,
            egui_renderer,
            vp_renderer,
            vp_target,
        });

        // Upgrade solver to shared GPU compute device!
        if let Some(p) = self.initial_file.take() {
            self.open_path(&p);
        } else {
            self.rebuild_solver();
        }
        window.request_redraw();
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: UserWake) {
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(gfx) = &mut self.gfx {
            let _ = gfx.egui_state.on_window_event(&gfx.window, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(gfx) = &mut self.gfx {
                    if new_size.width > 0 && new_size.height > 0 {
                        gfx.config.width = new_size.width;
                        gfx.config.height = new_size.height;
                        gfx.surface.configure(&gfx.device, &gfx.config);
                    }
                }
            }
            WindowEvent::DroppedFile(path) => {
                self.open_path(&path);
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
