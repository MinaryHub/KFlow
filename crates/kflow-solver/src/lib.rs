//! `kflow-solver`: High-Precision Dual-Engine 3D Fluid Dynamics & CHT Thermal Solver (CPU Rayon + GPU wgpu Compute).

pub mod benchmarks;
pub mod checkpoint;
pub mod lbm_cpu;
pub mod lbm_gpu;
mod lbm_simd;
pub mod post;
pub mod report_html;
pub mod sweep;
pub mod voxel;

use std::sync::Arc;

use kflow_model::{GridPreset, PartRole, Project, SolverBackendPref};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use benchmarks::{
    benchmark_backward_facing_step, benchmark_cht_fin_heatsink_rth, benchmark_cylinder_bouzidi,
    benchmark_cylinder_strouhal_fft, benchmark_lid_driven_cavity, benchmark_poiseuille_channel,
    benchmark_sphere_3d_drag, benchmark_turbulent_channel_loglaw, export_vv_markdown_report,
    run_vv_benchmark_suite, BenchmarkResult,
};
pub use checkpoint::{
    load_checkpoint_bytes, load_checkpoint_file, save_checkpoint_bytes, save_checkpoint_file,
    LoadedCheckpoint, ProbeHistoryPoint,
};
pub use lbm_cpu::{
    inlet_ramp_factor, integrate_aero_surface_forces, integrate_part_aero_6dof,
    kader_solid_fluid_h_conv, solid_fluid_h_conv, step_temperature_field,
    werner_wengle_tau_over_rho, CpuSolver, LatticeScaling, MacroFields, MAX_U_LB,
};
pub use lbm_gpu::GpuSolver;
pub use post::{
    analyze_probe_spectrum, cd_realworld_hint, compute_scalar_field, compute_scalar_field_full,
    export_colored_mesh_obj, export_line_rake_csv, export_markdown_report, export_slice_csv,
    export_vti_xml, export_vtk, extract_isosurface_mesh, finite_range, populate_probe_spectra,
    probe_at_point, sample_line_rake, speed_realworld_hint, streamlines_to_tube_mesh,
    summarize_simulation, trace_streamlines, BottleneckKind, BottleneckPin, ColoredMesh,
    ColormapKind, EngineeringSignOff, FieldKind, LineRakePoint, OutletFlowSplit, PartFlowSummary,
    PointProbe, ProbeReading, SafetyVerdict, SimulationSummary, StreamlinePoint,
};
pub use report_html::{encode_png_base64, export_client_html_report};
pub use sweep::{solve_case, CaseResult, MAX_CASE_STEPS, 
    export_grid_study_csv, export_probe_history_csv, export_sweep_csv, run_auto_design_optimizer,
    run_grid_independence_study, run_parametric_sweep, run_parametric_sweep_with_progress,
    DesignCandidateRow, GridStudyRow, SweepParam, SweepRow,
};
pub use voxel::{
    AeroSurfacePatch, FlatBvh, VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL,
    CELL_OUTLET, CELL_POROUS, CELL_SOLID, THERMAL_MODE_CHT_SOLID, THERMAL_MODE_FIXED_T,
    THERMAL_MODE_FLUID,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ResidualPoint {
    pub step: u64,
    pub velocity_residual: f32,
    pub max_speed_m_s: f32,
    pub pressure_drop_pa: f32,
    /// Hottest cell [°C]; 0 without heat transfer.
    #[serde(default)]
    pub max_temp_c: f32,
}

/// Summary returned by a coupled 2-Way Multi-Level Lagrava AMR (`2:1` / `4:1`) Auto-Focus mesh refinement pass.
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
    #[serde(default)]
    pub amr_levels_used: u8,
    /// The flow on the finer grid stopped changing before the step limit was reached.
    #[serde(default)]
    pub steady: bool,
}

/// Result of [`SimulationEngine::run_until_steady`].
#[derive(Clone, Copy, Debug)]
pub struct SettledFlow {
    pub steps: usize,
    /// The flow stopped changing before the step limit was reached. Otherwise the values below are
    /// averages over the last half domain crossing.
    pub steady: bool,
    pub max_speed_m_s: f32,
    pub pressure_drop_pa: f32,
    pub force_n: [f32; 3],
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
    pub fn new(
        project: &Project,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) -> Self {
        let grid = VoxelGrid::build(project);
        let tier_tag = if project.domain.precision_mode.is_d3q27_cumulant() {
            "D3Q27·FP32"
        } else {
            "D3Q19·FP16S"
        };
        if project.domain.backend_pref == SolverBackendPref::AutoGpu {
            if let Some(gpu) = auto_gpu_solver(project, &grid, shared_gpu) {
                return Self {
                    backend_label: format!("GPU ({tier_tag}) · {}", gpu.adapter_name()),
                    backend: ActiveBackend::Gpu(Box::new(gpu)),
                    history: Vec::new(),
                    probe_history: Vec::new(),
                };
            }
        }

        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU ({tier_tag}) · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
            probe_history: Vec::new(),
        }
    }

    pub fn new_cpu(project: &Project) -> Self {
        let grid = VoxelGrid::build(project);
        let tier_tag = if project.domain.precision_mode.is_d3q27_cumulant() {
            "D3Q27·FP32"
        } else {
            "D3Q19·FP16S"
        };
        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU ({tier_tag}) · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
            probe_history: Vec::new(),
        }
    }

    /// Multi-Grid Warm-Start: trilinearly prolongates current solved 3D fields onto the new grid
    /// defined by `project`, reconstructing Lagrava non-equilibrium stress tensors!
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

    /// Solves the surroundings of the parts again on a grid with half the cell size
    /// (`amr_levels = 2`: also a tight box around them with a quarter of it).
    ///
    /// Velocity and pressure at the edge of the finer grid come from the present solution, which
    /// should be steady. The finer flow is solved until it is steady as well, for at most
    /// `max_steps` steps per level, and then copied back together with the forces on the parts.
    /// `watch` receives the progress (0..1) and cancels by returning `false`; the solution then
    /// stays as it was.
    pub fn run_roi_focus_pass(
        &mut self,
        project: &Project,
        max_steps: usize,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
        watch: &dyn Fn(f32) -> bool,
    ) -> Option<RoiRefinementResult> {
        if project.domain.multiphase_vof {
            return None;
        }
        let (roi_min, roi_max) = project.roi_focus_bounds()?;
        let coarse_dx = self.grid().dx;
        let roi_span = (0..3).map(|k| roi_max[k] - roi_min[k]).fold(0.0, f32::max);
        if roi_span <= coarse_dx * 3.0 {
            return None;
        }
        let two_levels = project.domain.amr_levels >= 2;
        let share = if two_levels { 0.5 } else { 1.0 };

        let (mut inner, inner_project) = nested_engine(
            project,
            self.fields(),
            (roi_min, roi_max),
            0.5 * coarse_dx,
            152,
            shared_gpu.clone(),
        )?;
        if inner.grid().dx >= coarse_dx * 0.92 {
            return None;
        }
        let settled =
            inner.run_until_steady(&inner_project, max_steps, &mut |p| watch(p * share))?;
        let ambient = project.domain.ambient_temp_c;
        let (peak, hot) = peak_speed_and_temperature(inner.grid(), inner.fields(), ambient);
        let mut res = RoiRefinementResult {
            roi_min,
            roi_max,
            coarse_dx_mm: coarse_dx * 1000.0,
            fine_dx_mm: inner.grid().dx * 1000.0,
            fine_dims: inner.grid().dims,
            fine_aero_force_n: settled.force_n,
            fine_max_speed_m_s: peak,
            fine_max_temp_c: hot,
            amr_levels_used: 1,
            steady: settled.steady,
        };
        let mut inner_fields = inner.fields().clone();

        let tight = tight_surface_amr_bounds(project, roi_min, roi_max).filter(|_| two_levels);
        let tightest = tight.and_then(|bounds| {
            let dx = inner.grid().dx;
            nested_engine(&inner_project, &inner_fields, bounds, 0.5 * dx, 128, shared_gpu)
                .filter(|(engine, _)| engine.grid().dx < dx * 0.90)
        });
        if let Some((mut engine, tight_project)) = tightest {
            let settled = engine
                .run_until_steady(&tight_project, max_steps, &mut |p| watch(0.5 + 0.5 * p))?;
            let (peak, hot) = peak_speed_and_temperature(engine.grid(), engine.fields(), ambient);
            res.fine_dx_mm = engine.grid().dx * 1000.0;
            res.fine_dims = engine.grid().dims;
            res.fine_aero_force_n = settled.force_n;
            res.fine_max_speed_m_s = res.fine_max_speed_m_s.max(peak);
            res.fine_max_temp_c = res.fine_max_temp_c.max(hot);
            res.amr_levels_used = 2;
            res.steady &= settled.steady;
            let (grid, fields) = (engine.grid(), engine.fields());
            inner_fields = box_filter_restrict_to_parent(inner.grid(), &inner_fields, grid, fields);
        }

        let mut fields =
            box_filter_restrict_to_parent(self.grid(), self.fields(), inner.grid(), &inner_fields);
        fields.aero_force_n = res.fine_aero_force_n;
        let step = self.step_count();
        match &mut self.backend {
            ActiveBackend::Gpu(g) => g.restore_state(fields, step),
            ActiveBackend::Cpu(c) => c.restore_state(fields, step),
        }
        Some(res)
    }

    /// Runs until the flow is steady, for at most `max_steps` steps. `watch` receives the progress
    /// (0..1) and cancels by returning `false`.
    pub fn run_until_steady(
        &mut self,
        project: &Project,
        max_steps: usize,
        watch: &mut dyn FnMut(f32) -> bool,
    ) -> Option<SettledFlow> {
        // Every look at the result is a read-back on the GPU
        let batch = if self.is_gpu() { 40 } else { 20 };
        let max_steps = max_steps.max(1);
        let length = self.grid().dims.into_iter().max().unwrap_or(1) as f32 * self.scaling().dx;
        let start_time = self.fields().sim_time_s;
        let (mut steps, mut steady, mut crossings) = (0, false, 0.0f32);
        // (peak speed, pressure drop, force) after every batch
        let mut trace: Vec<(f32, f32, [f32; 3])> = Vec::new();
        while steps < max_steps && !steady {
            if !watch((steps as f32 / max_steps as f32).max(0.9 * crossings.min(1.0))) {
                return None;
            }
            let n = (max_steps - steps).min(batch);
            let pt = self.step_n(n);
            steps += n;
            trace.push((pt.max_speed_m_s, pt.pressure_drop_pa, self.fields().aero_force_n));
            crossings = (self.fields().sim_time_s - start_time) * pt.max_speed_m_s / length;
            steady = self.is_converged(project);
        }
        // Flows that keep fluctuating are averaged over their last half crossing
        let span = if steady || project.domain.multiphase_vof || crossings < 1.0 {
            1
        } else {
            (0.5 * trace.len() as f32 / crossings).ceil() as usize
        };
        let last = &trace[trace.len() - span.clamp(1, trace.len())..];
        let mean = |f: &dyn Fn(&(f32, f32, [f32; 3])) -> f32| {
            last.iter().map(f).sum::<f32>() / last.len() as f32
        };
        Some(SettledFlow {
            steps,
            steady,
            max_speed_m_s: mean(&|t| t.0),
            pressure_drop_pa: mean(&|t| t.1),
            force_n: [0, 1, 2].map(|axis| mean(&|t| t.2[axis])),
        })
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self.backend, ActiveBackend::Gpu(_))
    }

    /// `true` once the GPU device this solver runs on is gone (driver reset, GPU unplugged).
    pub fn gpu_lost(&self) -> bool {
        matches!(&self.backend, ActiveBackend::Gpu(g) if g.is_lost())
    }

    /// Continues on the CPU from the last fields that were read back.
    pub fn move_to_cpu(&mut self, project: &Project) {
        let mut next = Self::new_cpu(project);
        let step = self.step_count();
        if let ActiveBackend::Cpu(c) = &mut next.backend {
            c.restore_state(self.fields().clone(), step);
        }
        next.history = std::mem::take(&mut self.history);
        next.probe_history = std::mem::take(&mut self.probe_history);
        *self = next;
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

    /// Returns `true` once the flow has crossed the domain, its velocity hardly changes any more and
    /// pressure drop, peak speed and peak temperature have stayed level for half a crossing.
    pub fn is_converged(&self, project: &Project) -> bool {
        let steps = self.step_count();
        if project.domain.multiphase_vof || steps < 40 || self.history.len() < 3 {
            return false;
        }
        // Before the first flow-through the residual is small only because the inflow has not
        // reached the outlet yet.
        let length = self.grid().dims.into_iter().max().unwrap_or(1) as f32 * self.scaling().dx;
        let peak = self.history.last().map_or(0.0, |pt| pt.max_speed_m_s);
        let crossings = self.fields().sim_time_s * peak / length;
        if crossings < 1.0 {
            return false;
        }
        let v_tol = project.domain.convergence_vel_tol.max(1e-5);
        if !self.history.iter().rev().take(3).all(|pt| pt.velocity_residual <= v_tol) {
            return false;
        }
        // Pressure waves from the start-up fade much more slowly than the velocity residual
        let since = steps - (0.5 * steps as f32 / crossings) as u64;
        let mut drop = (f32::MAX, f32::MIN);
        let (mut speed, mut temp) = (drop, drop);
        for (i, pt) in self.history.iter().rev().enumerate() {
            if i >= 3 && pt.step < since {
                break;
            }
            drop = (drop.0.min(pt.pressure_drop_pa), drop.1.max(pt.pressure_drop_pa));
            speed = (speed.0.min(pt.max_speed_m_s), speed.1.max(pt.max_speed_m_s));
            temp = (temp.0.min(pt.max_temp_c), temp.1.max(pt.max_temp_c));
        }
        let dynamic = 0.5 * self.scaling().rho_phys * peak * peak;
        // Solids heat up more slowly than the flow develops
        let heating = (temp.1 - project.domain.ambient_temp_c).abs().max(1.0);
        drop.1 - drop.0 <= 0.05 * dynamic.max(drop.1)
            && speed.1 - speed.0 <= 0.03 * speed.1
            && (!project.domain.thermal_enabled || temp.1 - temp.0 <= 0.01 * heating)
    }

    /// Resets running time-averaging (`ū`, `p̄`) and RMS turbulence (`u'_rms`) statistics.
    pub fn reset_time_averages(&mut self) {
        match &mut self.backend {
            ActiveBackend::Gpu(g) => g.fields.reset_time_averages(),
            ActiveBackend::Cpu(c) => c.fields.reset_time_averages(),
        }
    }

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
        // Peak speed plus pressure sums over the inlet and outlet cells, reduced in fixed chunks so
        // the result does not depend on the number of threads.
        const CHUNK: usize = 16 * 1024;
        let chunks: Vec<(f32, [(f64, usize); 2])> = grid
            .cell_type
            .par_chunks(CHUNK)
            .zip(fields.velocity.par_chunks(CHUNK))
            .zip(fields.pressure_pa.par_chunks(CHUNK))
            .map(|((cells, vel), prs)| {
                let mut max_sq = 0.0f32;
                let mut port = [(0.0f64, 0usize); 2];
                for ((&ct, v), &p) in cells.iter().zip(vel).zip(prs) {
                    if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                        max_sq = max_sq.max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    }
                    if ct == CELL_INLET || ct == CELL_OUTLET {
                        let slot = &mut port[usize::from(ct == CELL_OUTLET)];
                        slot.0 += p as f64;
                        slot.1 += 1;
                    }
                }
                (max_sq.sqrt(), port)
            })
            .collect();
        let mut max_sp = 0.0f32;
        let mut port = [(0.0f64, 0usize); 2];
        for (sp, chunk) in chunks {
            max_sp = max_sp.max(sp);
            for (a, b) in port.iter_mut().zip(chunk) {
                a.0 += b.0;
                a.1 += b.1;
            }
        }
        let [p_in, p_out] = port.map(|(sum, n)| (sum / n.max(1) as f64) as f32);
        let max_temp_c = if self.scaling().thermal_enabled {
            fields.temperature_c.par_iter().copied().reduce(|| f32::MIN, f32::max)
        } else {
            0.0
        };

        let pt = ResidualPoint {
            step: self.step_count(),
            velocity_residual: vel_res,
            max_speed_m_s: max_sp,
            pressure_drop_pa: (p_in - p_out).abs(),
            max_temp_c,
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
            lbm_cpu::MAX_U_LB * self.scaling().vel_scale,
        );
        populate_probe_spectra(
            &mut sum.probe_readings,
            &self.probe_history,
            project,
            sum.max_velocity_m_s.max(0.01),
        );
        sum.converged = self.is_converged(project);
        if sum.converged {
            sum.confidence_pct = (sum.confidence_pct + 8.0).min(99.0);
        }
        sum
    }
}

/// A GPU solver on the window's device or, without one, on a hardware GPU of its own.
fn auto_gpu_solver(
    project: &Project,
    grid: &VoxelGrid,
    shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
) -> Option<GpuSolver> {
    if let Some((dev, queue, name)) = shared_gpu {
        return GpuSolver::with_device(dev, queue, name, project, grid.clone()).ok();
    }
    // The CPU solver is many times faster than compute shaders on an emulated GPU
    if lbm_gpu::headless_device().ok()?.software {
        return None;
    }
    GpuSolver::try_new_headless(project, grid.clone()).ok()
}

/// A solver for the box `(min, max)` inside the domain of `project` with about `target_dx` cells,
/// whose boundary data come from `parent`, the solution on the coarser grid.
fn nested_engine(
    project: &Project,
    parent: &MacroFields,
    (box_min, box_max): ([f32; 3], [f32; 3]),
    target_dx: f32,
    max_axis_cells: usize,
    shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
) -> Option<(SimulationEngine, Project)> {
    let target_dx = target_dx.max(1e-5);
    let size = [0, 1, 2].map(|k| box_max[k] - box_min[k]);
    let span = size.into_iter().fold(0.0, f32::max);
    if span <= target_dx * 4.0 {
        return None;
    }
    let most = ((span / target_dx).round() as usize).clamp(24, max_axis_cells);
    let mut sub = project.clone();
    sub.domain.min = box_min;
    sub.domain.max = box_max;
    sub.domain.grid_preset = GridPreset::Custom;
    sub.domain.custom_cells =
        size.map(|len| ((len / span * most as f32).round() as usize).clamp(8, most));
    sub.domain.non_reflecting_outlet = true;
    // The solution around the box already has the sponge and the gusts of the inlet in it
    sub.domain.outlet_sponge_cells = 0;
    sub.domain.inlet_turbulence_pct = 0.0;

    let mut grid = VoxelGrid::build(&sub);
    let mut fields = parent.prolong_to_grid(&grid, project.domain.ambient_temp_c);
    fields.sim_time_s = 0.0;
    // Faces inside the parent's domain; the others keep their own boundary condition
    let tol = 1.5 * target_dx;
    let cut = [0, 1, 2].map(|k| {
        let outer = &project.domain;
        [(box_min[k] - outer.min[k]).abs() > tol, (box_max[k] - outer.max[k]).abs() > tol]
    });
    grid.nested = true;
    let dims = grid.dims;
    for iz in 0..dims[2] {
        for iy in 0..dims[1] {
            for ix in 0..dims[0] {
                let at = [ix, iy, iz];
                let on_cut = (0..3)
                    .any(|k| (at[k] == 0 && cut[k][0]) || (at[k] + 1 == dims[k] && cut[k][1]));
                let i = grid.idx(ix, iy, iz);
                if on_cut && grid.part_index[i] == u16::MAX {
                    grid.cell_type[i] = CELL_INLET;
                    grid.prescribed_vel[i] = fields.velocity[i];
                    grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                }
            }
        }
    }

    // Past the ramp-up of the inlets
    const STEP: u64 = 64;
    let gpu = (project.domain.backend_pref == SolverBackendPref::AutoGpu)
        .then(|| auto_gpu_solver(&sub, &grid, shared_gpu))
        .flatten();
    let backend = if let Some(mut gpu) = gpu {
        gpu.restore_state(fields, STEP);
        ActiveBackend::Gpu(Box::new(gpu))
    } else {
        let mut cpu = CpuSolver::new(&sub, grid);
        cpu.restore_state(fields, STEP);
        ActiveBackend::Cpu(Box::new(cpu))
    };
    let engine = SimulationEngine {
        backend,
        backend_label: String::new(),
        history: Vec::new(),
        probe_history: Vec::new(),
    };
    Some((engine, sub))
}

/// 2×2×2 Box-Filtered Lagrava Restriction from a fine AMR block back into its parent grid.
fn box_filter_restrict_to_parent(
    parent_grid: &VoxelGrid,
    parent_fields: &MacroFields,
    fine_grid: &VoxelGrid,
    fine_fields: &MacroFields,
) -> MacroFields {
    let [cnx, cny, cnz] = parent_grid.dims;
    let [fnx, fny, fnz] = fine_grid.dims;
    let f_min = fine_grid.origin;
    let f_max = [
        f_min[0] + fnx as f32 * fine_grid.dx,
        f_min[1] + fny as f32 * fine_grid.dx,
        f_min[2] + fnz as f32 * fine_grid.dx,
    ];
    let inv_fdx = 1.0 / fine_grid.dx.max(1e-6);
    let margin = 1.5 * fine_grid.dx;

    // Restricted `(cell, [u, v, w, p, nu_t] if fluid, temperature)` per parent plane
    type Restricted = (usize, Option<[f32; 5]>, Option<f32>);
    let restrict_plane = |iz: usize| -> Vec<Restricted> {
        let mut out = Vec::new();
        for iy in 1..cny.saturating_sub(1) {
            for ix in 1..cnx.saturating_sub(1) {
                let ci = parent_grid.idx(ix, iy, iz);
                let cc = parent_grid.cell_center(ix, iy, iz);
                if cc[0] < f_min[0] + margin
                    || cc[0] > f_max[0] - margin
                    || cc[1] < f_min[1] + margin
                    || cc[1] > f_max[1] - margin
                    || cc[2] < f_min[2] + margin
                    || cc[2] > f_max[2] - margin
                {
                    continue;
                }
                let fx0 = (((cc[0] - f_min[0]) * inv_fdx - 0.5).floor() as isize)
                    .clamp(1, fnx.saturating_sub(2) as isize) as usize;
                let fy0 = (((cc[1] - f_min[1]) * inv_fdx - 0.5).floor() as isize)
                    .clamp(1, fny.saturating_sub(2) as isize) as usize;
                let fz0 = (((cc[2] - f_min[2]) * inv_fdx - 0.5).floor() as isize)
                    .clamp(1, fnz.saturating_sub(2) as isize) as usize;
                let fx1 = (fx0 + 1).min(fnx.saturating_sub(2));
                let fy1 = (fy0 + 1).min(fny.saturating_sub(2));
                let fz1 = (fz0 + 1).min(fnz.saturating_sub(2));

                let mut sum_v = [0.0f64; 3];
                let mut sum_p = 0.0f64;
                let mut sum_nut = 0.0f64;
                let mut fl_n = 0usize;
                let mut sum_t = 0.0f64;
                let mut t_n = 0usize;

                for fz in [fz0, fz1] {
                    for fy in [fy0, fy1] {
                        for fx in [fx0, fx1] {
                            let fi = fine_grid.idx(fx, fy, fz);
                            let fct = fine_grid.cell_type[fi];
                            if fct != CELL_SOLID && fct != CELL_MOVING_WALL {
                                sum_v[0] += fine_fields.velocity[fi][0] as f64;
                                sum_v[1] += fine_fields.velocity[fi][1] as f64;
                                sum_v[2] += fine_fields.velocity[fi][2] as f64;
                                sum_p += fine_fields.pressure_pa[fi] as f64;
                                sum_nut += fine_fields.eddy_viscosity[fi] as f64;
                                fl_n += 1;
                            }
                            if fi < fine_fields.temperature_c.len() {
                                sum_t += fine_fields.temperature_c[fi] as f64;
                                t_n += 1;
                            }
                        }
                    }
                }

                let is_fluid = parent_grid.cell_type[ci] != CELL_SOLID
                    && parent_grid.cell_type[ci] != CELL_MOVING_WALL
                    && fl_n > 0;
                let flow = is_fluid.then(|| {
                    let inv = 1.0 / (fl_n as f64);
                    [sum_v[0], sum_v[1], sum_v[2], sum_p, sum_nut].map(|s| (s * inv) as f32)
                });
                let temp = (t_n > 0).then(|| (sum_t / (t_n as f64)) as f32);
                out.push((ci, flow, temp));
            }
        }
        out
    };
    let planes: Vec<Vec<Restricted>> = (1..cnz.saturating_sub(1))
        .into_par_iter()
        .map(restrict_plane)
        .collect();

    let mut updated = parent_fields.clone();
    for (ci, flow, temp) in planes.into_iter().flatten() {
        if let Some([u, v, w, p, nut]) = flow {
            updated.velocity[ci] = [u, v, w];
            updated.mean_velocity[ci] = [u, v, w];
            updated.pressure_pa[ci] = p;
            updated.eddy_viscosity[ci] = nut;
        }
        if let (Some(t), Some(dst)) = (temp, updated.temperature_c.get_mut(ci)) {
            *dst = t;
        }
    }
    updated
}

/// Tight Level-2 (`4:1`) surface-boundary-layer box around active solid CAD obstacles inside the Level-1 ROI.
fn tight_surface_amr_bounds(
    project: &Project,
    roi_min: [f32; 3],
    roi_max: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for p in project.parts.iter().filter(|p| p.visible) {
        if matches!(p.role, PartRole::LiquidRegion) {
            continue;
        }
        let (plo, phi) = p.shape.bounds();
        if !(0..3).all(|k| plo[k].is_finite() && phi[k].is_finite() && plo[k] <= phi[k]) {
            continue;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(plo[k]);
            hi[k] = hi[k].max(phi[k]);
        }
        any = true;
    }
    if !any {
        return None;
    }
    let span = [
        (hi[0] - lo[0]).max(0.015),
        (hi[1] - lo[1]).max(0.015),
        (hi[2] - lo[2]).max(0.015),
    ];
    let l2_lo = [
        (lo[0] - span[0] * 0.30).max(roi_min[0]),
        (lo[1] - span[1] * 0.30).max(roi_min[1]),
        (lo[2] - span[2] * 0.28).max(roi_min[2]),
    ];
    let l2_hi = [
        (hi[0] + span[0] * 0.55).min(roi_max[0]),
        (hi[1] + span[1] * 0.30).min(roi_max[1]),
        (hi[2] + span[2] * 0.30).min(roi_max[2]),
    ];
    if (0..3).all(|k| l2_hi[k] - l2_lo[k] > 1e-3) {
        Some((l2_lo, l2_hi))
    } else {
        None
    }
}

fn peak_speed_and_temperature(grid: &VoxelGrid, fields: &MacroFields, amb_temp: f32) -> (f32, f32) {
    let mut max_sp = 0.0f32;
    let mut max_t = amb_temp;
    for (i, &ct) in grid.cell_type.iter().enumerate() {
        if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
            let v = fields.velocity[i];
            max_sp = max_sp.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        }
        if i < fields.temperature_c.len() && (ct != CELL_SOLID || grid.part_index[i] != u16::MAX) {
            max_t = max_t.max(fields.temperature_c[i]);
        }
    }
    (max_sp, max_t)
}
