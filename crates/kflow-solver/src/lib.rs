//! `kflow-solver`: Contract-Grade 3D Fluid Dynamics & CHT Thermal Solver (CPU Rayon + GPU wgpu Compute).

pub mod benchmarks;
pub mod checkpoint;
pub mod lbm_cpu;
pub mod lbm_gpu;
pub mod post;
pub mod report_html;
pub mod sweep;
pub mod voxel;

use std::sync::Arc;

use kflow_model::{GridPreset, Project, SolverBackendPref};
use serde::{Deserialize, Serialize};

pub use benchmarks::{
    benchmark_backward_facing_step, benchmark_cylinder_bouzidi, benchmark_lid_driven_cavity,
    benchmark_poiseuille_channel, export_vv_markdown_report, run_vv_benchmark_suite,
    BenchmarkResult,
};
pub use checkpoint::{
    load_checkpoint_bytes, load_checkpoint_file, save_checkpoint_bytes, save_checkpoint_file,
    LoadedCheckpoint, ProbeHistoryPoint,
};
pub use lbm_cpu::{
    inlet_ramp_factor, solid_fluid_h_conv, step_temperature_field, werner_wengle_tau_over_rho,
    CpuSolver, LatticeScaling, MacroFields,
};
pub use lbm_gpu::GpuSolver;
pub use post::{
    cd_realworld_hint, compute_scalar_field, compute_scalar_field_full, export_colored_mesh_obj,
    export_line_rake_csv, export_markdown_report, export_slice_csv, export_vti_xml, export_vtk,
    extract_isosurface_mesh, probe_at_point, sample_line_rake, speed_realworld_hint,
    streamlines_to_tube_mesh, summarize_simulation, trace_streamlines, BottleneckKind,
    BottleneckPin, ColoredMesh, ColormapKind, EngineeringSignOff, FieldKind, LineRakePoint,
    OutletFlowSplit, PartFlowSummary, PointProbe, ProbeReading, SafetyVerdict, SimulationSummary,
    StreamlinePoint,
};
pub use report_html::{encode_png_base64, export_client_html_report};
pub use sweep::{
    export_grid_study_csv, export_probe_history_csv, export_sweep_csv, run_auto_design_optimizer,
    run_grid_independence_study, run_parametric_sweep, run_parametric_sweep_with_progress,
    DesignCandidateRow, GridStudyRow, SweepParam, SweepRow,
};
pub use voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL, CELL_OUTLET, CELL_POROUS,
    CELL_SOLID, THERMAL_MODE_CHT_SOLID, THERMAL_MODE_FIXED_T, THERMAL_MODE_FLUID,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ResidualPoint {
    pub step: u64,
    pub velocity_residual: f32,
    pub max_speed_m_s: f32,
    pub pressure_drop_pa: f32,
}

/// Summary returned by a coupled 2:1 nested local ROI Auto-Focus mesh refinement pass.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoiRefinementResult {
    pub roi_min: [f32; 3],
    pub roi_max: [f32; 3],
    pub coarse_dx_mm: f32,
    pub fine_dx_mm: f32,
    pub fine_dims: [usize; 3],
    pub fine_aero_force_n: [f32; 3],
    pub fine_max_speed_m_s: f32,
    pub fine_max_temp_c: f32,
}

enum ActiveBackend {
    Gpu(Box<GpuSolver>),
    Cpu(Box<CpuSolver>),
}

pub struct SimulationEngine {
    backend: ActiveBackend,
    backend_label: String,
    pub history: Vec<ResidualPoint>,
    pub probe_history: Vec<ProbeHistoryPoint>,
}

impl SimulationEngine {
    /// Creates a solver using a shared `wgpu` device when available and requested, or falls back cleanly to CPU `rayon`.
    /// Both 3D fluid dynamics (FP16S RR-LBM) and 3D Thermal Buoyancy + Conjugate Heat Transfer (`CHT`) execute natively on GPU!
    pub fn new(
        project: &Project,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) -> Self {
        let grid = VoxelGrid::build(project);
        if project.domain.backend_pref == SolverBackendPref::AutoGpu {
            if let Some((dev, queue, name)) = shared_gpu {
                if let Ok(gpu) =
                    GpuSolver::with_device(dev, queue, name.clone(), project, grid.clone())
                {
                    return Self {
                        backend_label: format!("GPU · {name}"),
                        backend: ActiveBackend::Gpu(Box::new(gpu)),
                        history: Vec::new(),
                        probe_history: Vec::new(),
                    };
                }
            } else if let Ok(gpu) = GpuSolver::try_new_headless(project, grid.clone()) {
                let label = format!("GPU · {}", gpu.adapter_name());
                return Self {
                    backend_label: label,
                    backend: ActiveBackend::Gpu(Box::new(gpu)),
                    history: Vec::new(),
                    probe_history: Vec::new(),
                };
            }
        }

        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
            probe_history: Vec::new(),
        }
    }

    pub fn new_cpu(project: &Project) -> Self {
        let grid = VoxelGrid::build(project);
        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
            probe_history: Vec::new(),
        }
    }

    /// Multi-Grid Warm-Start: trilinearly prolongates current solved 3D fields onto the new grid
    /// defined by `project` (`Fast -> Standard -> Fine -> Ultra -> Contract`), rebuilding the solver
    /// without throwing away the developed flow or CHT solid temperatures!
    pub fn refine_with_warm_start(
        &mut self,
        project: &Project,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) {
        let prev_steps = self.step_count().max(32);
        let old_fields = self.fields().clone();
        let old_history = std::mem::take(&mut self.history);
        let old_probes = std::mem::take(&mut self.probe_history);

        let mut next = Self::new(project, shared_gpu);
        let prolonged = old_fields.prolong_to_grid(next.grid(), project.domain.ambient_temp_c);
        match &mut next.backend {
            ActiveBackend::Gpu(g) => g.restore_state(prolonged, prev_steps),
            ActiveBackend::Cpu(c) => c.restore_state(prolonged, prev_steps),
        }
        next.history = old_history;
        next.probe_history = old_probes;
        *self = next;
    }

    /// Coupled 2:1 Nested Local ROI Auto-Focus Mesh Refinement:
    /// Zooms `2×` finer (`dx_fine ≈ 0.5 * dx_coarse`) onto `project.roi_focus_bounds()`, pins interior
    /// cut-plane boundary conditions from the global solution, advances `steps` iterations, and embeds
    /// the high-resolution wake, boundary layer, forces, and CHT hotspot temperatures back into `self`!
    pub fn run_roi_focus_pass(
        &mut self,
        project: &Project,
        steps: usize,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) -> Option<RoiRefinementResult> {
        if project.domain.multiphase_vof {
            return None;
        }
        let (roi_min, roi_max) = project.roi_focus_bounds()?;
        let coarse_dx = self.grid().dx;
        let roi_span = (roi_max[0] - roi_min[0])
            .max(roi_max[1] - roi_min[1])
            .max(roi_max[2] - roi_min[2]);
        if roi_span <= coarse_dx * 3.0 {
            return None;
        }
        let target_dx = (0.5 * coarse_dx).max(1e-5);
        let fine_max_dim = ((roi_span / target_dx).round() as usize).clamp(32, 152);

        let mut roi_proj = project.clone();
        roi_proj.domain.min = roi_min;
        roi_proj.domain.max = roi_max;
        roi_proj.domain.grid_preset = GridPreset::Custom;
        let f_nx = (((roi_max[0] - roi_min[0]) / roi_span * fine_max_dim as f32).round() as usize)
            .clamp(8, fine_max_dim);
        let f_ny = (((roi_max[1] - roi_min[1]) / roi_span * fine_max_dim as f32).round() as usize)
            .clamp(8, fine_max_dim);
        let f_nz = (((roi_max[2] - roi_min[2]) / roi_span * fine_max_dim as f32).round() as usize)
            .clamp(8, fine_max_dim);
        roi_proj.domain.custom_cells = [f_nx, f_ny, f_nz];
        roi_proj.domain.non_reflecting_outlet = true;

        let mut roi_grid = VoxelGrid::build(&roi_proj);
        if roi_grid.dx >= coarse_dx * 0.92 {
            return None;
        }
        let prolonged = self
            .fields()
            .prolong_to_grid(&roi_grid, project.domain.ambient_temp_c);

        // Pin any ROI boundary face that lies inside the parent fluid domain from the coarse 3D field
        let [rnx, rny, rnz] = roi_grid.dims;
        let tol = 0.75 * coarse_dx;
        let cut_min_x = (roi_min[0] - project.domain.min[0]).abs() > tol;
        let cut_max_x = (roi_max[0] - project.domain.max[0]).abs() > tol;
        let cut_min_y = (roi_min[1] - project.domain.min[1]).abs() > tol;
        let cut_max_y = (roi_max[1] - project.domain.max[1]).abs() > tol;
        let cut_min_z = (roi_min[2] - project.domain.min[2]).abs() > tol;
        let cut_max_z = (roi_max[2] - project.domain.max[2]).abs() > tol;

        for iz in 0..rnz {
            for iy in 0..rny {
                for ix in 0..rnx {
                    let mut inward: Option<[f32; 3]> = None;
                    if ix == 0 && cut_min_x {
                        inward = Some([1.0, 0.0, 0.0]);
                    } else if ix + 1 == rnx && cut_max_x {
                        inward = Some([-1.0, 0.0, 0.0]);
                    } else if iy == 0 && cut_min_y {
                        inward = Some([0.0, 1.0, 0.0]);
                    } else if iy + 1 == rny && cut_max_y {
                        inward = Some([0.0, -1.0, 0.0]);
                    } else if iz == 0 && cut_min_z {
                        inward = Some([0.0, 0.0, 1.0]);
                    } else if iz + 1 == rnz && cut_max_z {
                        inward = Some([0.0, 0.0, -1.0]);
                    }
                    let Some(n_in) = inward else {
                        continue;
                    };
                    let idx = roi_grid.idx(ix, iy, iz);
                    if roi_grid.part_index[idx] != u16::MAX {
                        continue;
                    }
                    let vc = prolonged.velocity[idx];
                    let vn = vc[0] * n_in[0] + vc[1] * n_in[1] + vc[2] * n_in[2];
                    if vn >= -0.02 {
                        roi_grid.cell_type[idx] = CELL_INLET;
                        roi_grid.prescribed_vel[idx] = vc;
                        roi_grid.thermal_mode[idx] = THERMAL_MODE_FLUID;
                    } else {
                        roi_grid.cell_type[idx] = CELL_OUTLET;
                        roi_grid.outlet_gauge_pa[idx] = prolonged.pressure_pa[idx];
                        roi_grid.thermal_mode[idx] = THERMAL_MODE_FLUID;
                    }
                }
            }
        }

        let fine_dims = roi_grid.dims;
        let fine_dx = roi_grid.dx;

        let fine_fields = if project.domain.backend_pref == SolverBackendPref::AutoGpu {
            let gpu_opt = if let Some((dev, queue, name)) = shared_gpu {
                GpuSolver::with_device(dev, queue, name, &roi_proj, roi_grid.clone()).ok()
            } else {
                GpuSolver::try_new_headless(&roi_proj, roi_grid.clone()).ok()
            };
            if let Some(mut gpu) = gpu_opt {
                gpu.restore_state(prolonged, 64);
                gpu.step_n(steps.max(40));
                gpu.fields
            } else {
                let mut cpu = CpuSolver::new(&roi_proj, roi_grid.clone());
                cpu.restore_state(prolonged, 64);
                cpu.step_n(steps.max(40));
                cpu.fields
            }
        } else {
            let mut cpu = CpuSolver::new(&roi_proj, roi_grid.clone());
            cpu.restore_state(prolonged, 64);
            cpu.step_n(steps.max(40));
            cpu.fields
        };

        let mut fine_max_speed = 0.0f32;
        let mut fine_max_temp = project.domain.ambient_temp_c;
        for (i, &ct) in roi_grid.cell_type.iter().enumerate() {
            if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                let v = fine_fields.velocity[i];
                fine_max_speed =
                    fine_max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            }
            if i < fine_fields.temperature_c.len()
                && (ct != CELL_SOLID || roi_grid.part_index[i] != u16::MAX)
            {
                fine_max_temp = fine_max_temp.max(fine_fields.temperature_c[i]);
            }
        }
        let fine_aero_force_n = fine_fields.aero_force_n;

        // Restrict/embed the 2x fine ROI interior solution back into the global coarse fields
        let mut updated_coarse = self.fields().clone();
        let [cnx, cny, cnz] = self.grid().dims;
        let inv_fdx = 1.0 / fine_dx.max(1e-6);
        let margin = 1.5 * fine_dx;
        for iz in 1..cnz.saturating_sub(1) {
            for iy in 1..cny.saturating_sub(1) {
                for ix in 1..cnx.saturating_sub(1) {
                    let ci = self.grid().idx(ix, iy, iz);
                    let cc = self.grid().cell_center(ix, iy, iz);
                    if cc[0] < roi_min[0] + margin
                        || cc[0] > roi_max[0] - margin
                        || cc[1] < roi_min[1] + margin
                        || cc[1] > roi_max[1] - margin
                        || cc[2] < roi_min[2] + margin
                        || cc[2] > roi_max[2] - margin
                    {
                        continue;
                    }
                    let fx = ((cc[0] - roi_min[0]) * inv_fdx - 0.5)
                        .round()
                        .clamp(1.0, (rnx.saturating_sub(2)) as f32)
                        as usize;
                    let fy = ((cc[1] - roi_min[1]) * inv_fdx - 0.5)
                        .round()
                        .clamp(1.0, (rny.saturating_sub(2)) as f32)
                        as usize;
                    let fz = ((cc[2] - roi_min[2]) * inv_fdx - 0.5)
                        .round()
                        .clamp(1.0, (rnz.saturating_sub(2)) as f32)
                        as usize;
                    let fi = roi_grid.idx(fx, fy, fz);

                    if self.grid().cell_type[ci] != CELL_SOLID
                        && self.grid().cell_type[ci] != CELL_MOVING_WALL
                        && roi_grid.cell_type[fi] != CELL_SOLID
                        && roi_grid.cell_type[fi] != CELL_MOVING_WALL
                    {
                        updated_coarse.velocity[ci] = fine_fields.velocity[fi];
                        updated_coarse.mean_velocity[ci] = fine_fields.velocity[fi];
                        updated_coarse.pressure_pa[ci] = fine_fields.pressure_pa[fi];
                        updated_coarse.eddy_viscosity[ci] = fine_fields.eddy_viscosity[fi];
                    }
                    if ci < updated_coarse.temperature_c.len()
                        && fi < fine_fields.temperature_c.len()
                    {
                        updated_coarse.temperature_c[ci] = fine_fields.temperature_c[fi];
                    }
                }
            }
        }
        updated_coarse.aero_force_n = fine_aero_force_n;
        let cur_steps = self.step_count().max(64);
        match &mut self.backend {
            ActiveBackend::Gpu(g) => {
                g.restore_state(updated_coarse, cur_steps);
                g.fields.aero_force_n = fine_aero_force_n;
            }
            ActiveBackend::Cpu(c) => {
                c.restore_state(updated_coarse, cur_steps);
                c.fields.aero_force_n = fine_aero_force_n;
            }
        }

        Some(RoiRefinementResult {
            roi_min,
            roi_max,
            coarse_dx_mm: coarse_dx * 1000.0,
            fine_dx_mm: fine_dx * 1000.0,
            fine_dims,
            fine_aero_force_n,
            fine_max_speed_m_s: fine_max_speed,
            fine_max_temp_c: fine_max_temp,
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self.backend, ActiveBackend::Gpu(_))
    }

    pub fn step_count(&self) -> u64 {
        match &self.backend {
            ActiveBackend::Gpu(g) => g.step_count,
            ActiveBackend::Cpu(c) => c.step_count,
        }
    }

    pub fn grid(&self) -> &VoxelGrid {
        match &self.backend {
            ActiveBackend::Gpu(g) => &g.grid,
            ActiveBackend::Cpu(c) => &c.grid,
        }
    }

    pub fn fields(&self) -> &MacroFields {
        match &self.backend {
            ActiveBackend::Gpu(g) => &g.fields,
            ActiveBackend::Cpu(c) => &c.fields,
        }
    }

    pub fn scaling(&self) -> &LatticeScaling {
        match &self.backend {
            ActiveBackend::Gpu(g) => &g.scaling,
            ActiveBackend::Cpu(c) => &c.scaling,
        }
    }

    /// Restores full 3D checkpoint fields and convergence/probe histories onto the active CPU or GPU solver.
    pub fn restore_checkpoint(&mut self, ckpt: LoadedCheckpoint) {
        match &mut self.backend {
            ActiveBackend::Gpu(g) => g.restore_state(ckpt.fields, ckpt.step_count),
            ActiveBackend::Cpu(c) => c.restore_state(ckpt.fields, ckpt.step_count),
        }
        self.history = ckpt.history;
        self.probe_history = ckpt.probe_history;
    }

    /// Samples all virtual flow probes defined in `project.probes` and appends a time-history point.
    pub fn record_probes(&mut self, project: &Project) {
        if project.probes.is_empty() {
            return;
        }
        let step = self.step_count();
        if self.probe_history.last().is_some_and(|p| p.step == step) {
            return;
        }
        let grid = self.grid();
        let fields = self.fields();
        let readings = project
            .probes
            .iter()
            .map(|p| (p.id, probe_at_point(p.position, grid, fields).speed))
            .collect::<Vec<_>>();
        if !readings.is_empty() {
            self.probe_history.push(ProbeHistoryPoint {
                step,
                sim_time_s: fields.sim_time_s,
                readings,
            });
            if self.probe_history.len() > 2000 {
                self.probe_history.drain(0..500);
            }
        }
    }

    /// Returns `true` when steady-state velocity residual stays below tolerance
    /// for at least 3 consecutive batches after warm-up (`step >= 40`).
    pub fn is_converged(&self, project: &Project) -> bool {
        if project.domain.multiphase_vof || self.step_count() < 40 || self.history.len() < 3 {
            return false;
        }
        let v_tol = project.domain.convergence_vel_tol.max(1e-5);
        self.history
            .iter()
            .rev()
            .take(3)
            .all(|pt| pt.velocity_residual <= v_tol)
    }

    /// Resets running time-averaging (`ū`, `p̄`) and RMS turbulence (`u'_rms`) statistics.
    pub fn reset_time_averages(&mut self) {
        match &mut self.backend {
            ActiveBackend::Gpu(g) => g.fields.reset_time_averages(),
            ActiveBackend::Cpu(c) => c.fields.reset_time_averages(),
        }
    }

    /// Advances `n_steps` with optional GPU readback throttling (`sync_visuals = false` keeps
    /// compute GPU-resident with zero CPU `map_async` stall for smooth interactive frame rates).
    pub fn step_n_fast(&mut self, n_steps: usize, sync_visuals: bool) -> Option<ResidualPoint> {
        let vel_res = match &mut self.backend {
            ActiveBackend::Gpu(g) => {
                let r = g.step_n_throttled(n_steps, sync_visuals)?;
                g.fields.update_time_averages(&g.grid);
                r
            }
            ActiveBackend::Cpu(c) => {
                let r = c.step_n(n_steps);
                c.fields.update_time_averages(&c.grid);
                r
            }
        };
        Some(self.push_residual(vel_res))
    }

    pub fn step_n(&mut self, n_steps: usize) -> ResidualPoint {
        self.step_n_fast(n_steps, true)
            .expect("sync_visuals = true always produces a ResidualPoint")
    }

    fn push_residual(&mut self, vel_res: f32) -> ResidualPoint {
        let fields = self.fields();
        let grid = self.grid();
        let mut max_sp = 0.0f32;
        let mut sum_in_p = 0.0f64;
        let mut cnt_in = 0usize;
        let mut sum_out_p = 0.0f64;
        let mut cnt_out = 0usize;
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                let v = fields.velocity[i];
                max_sp = max_sp.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            }
            if ct == CELL_INLET {
                sum_in_p += fields.pressure_pa[i] as f64;
                cnt_in += 1;
            } else if ct == CELL_OUTLET {
                sum_out_p += fields.pressure_pa[i] as f64;
                cnt_out += 1;
            }
        }
        let p_in = if cnt_in > 0 {
            (sum_in_p / cnt_in as f64) as f32
        } else {
            0.0
        };
        let p_out = if cnt_out > 0 {
            (sum_out_p / cnt_out as f64) as f32
        } else {
            0.0
        };

        let pt = ResidualPoint {
            step: self.step_count(),
            velocity_residual: vel_res,
            max_speed_m_s: max_sp,
            pressure_drop_pa: (p_in - p_out).abs(),
        };
        self.history.push(pt);
        if self.history.len() > 2000 {
            self.history.drain(0..500);
        }
        pt
    }

    pub fn summary(&self, project: &Project) -> SimulationSummary {
        let mut sum = summarize_simulation(
            project,
            self.grid(),
            self.fields(),
            self.step_count(),
            &self.backend_label,
        );
        sum.converged = self.is_converged(project);
        if sum.converged {
            sum.confidence_pct = (sum.confidence_pct + 8.0).min(99.0);
        }
        sum
    }
}
