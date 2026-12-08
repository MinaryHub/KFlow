//! `kflow-solver`: Pure 3D Fluid Dynamics (CFD) Solver (CPU Rayon + GPU wgpu Compute).

pub mod benchmarks;
pub mod checkpoint;
pub mod lbm_cpu;
pub mod lbm_gpu;
pub mod post;
pub mod sweep;
pub mod voxel;

use std::sync::Arc;

use kflow_model::{Project, SolverBackendPref};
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
    inlet_ramp_factor, step_temperature_field, werner_wengle_tau_over_rho, CpuSolver,
    LatticeScaling, MacroFields,
};
pub use lbm_gpu::GpuSolver;
pub use post::{
    cd_realworld_hint, compute_scalar_field, compute_scalar_field_full, export_colored_mesh_obj,
    export_line_rake_csv, export_markdown_report, export_slice_csv, export_vti_xml, export_vtk,
    extract_isosurface_mesh, probe_at_point, sample_line_rake, speed_realworld_hint,
    streamlines_to_tube_mesh, summarize_simulation, trace_streamlines, ColormapKind, ColoredMesh,
    FieldKind, LineRakePoint, PartFlowSummary, PointProbe, ProbeReading, SafetyVerdict,
    SimulationSummary, StreamlinePoint,
};
pub use sweep::{
    export_grid_study_csv, export_probe_history_csv, export_sweep_csv,
    run_grid_independence_study, run_parametric_sweep, run_parametric_sweep_with_progress,
    GridStudyRow, SweepParam, SweepRow,
};
pub use voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_OUTLET, CELL_POROUS, CELL_SOLID,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ResidualPoint {
    pub step: u64,
    pub velocity_residual: f32,
    pub max_speed_m_s: f32,
    pub pressure_drop_pa: f32,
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
    /// When 3D thermal natural-convection buoyancy (`thermal_enabled`) is active, routes cleanly to CPU Rayon
    /// for exact 2-way per-substep Boussinesq coupling.
    pub fn new(
        project: &Project,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) -> Self {
        let grid = VoxelGrid::build(project);
        if project.domain.thermal_enabled {
            let threads = rayon::current_num_threads();
            return Self {
                backend_label: format!("CPU · Rayon ({threads}T · Thermal Buoyancy)"),
                backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
                history: Vec::new(),
                probe_history: Vec::new(),
            };
        }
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
    /// defined by `project` (e.g. `Fast -> Standard -> Fine -> Ultra`), rebuilding the solver
    /// without throwing away the developed flow!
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
            if ct != CELL_SOLID {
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
