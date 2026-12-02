//! `kflow-solver`: Unified 3D Fluid Dynamics & Conjugate Heat Transfer Solver.

pub mod lbm_cpu;
pub mod lbm_gpu;
pub mod post;
pub mod sweep;
pub mod voxel;

use std::sync::Arc;

use kflow_model::{Project, SolverBackendPref};
use serde::{Deserialize, Serialize};

pub use lbm_cpu::{CpuSolver, LatticeScaling, MacroFields, SIGMA_SB};
pub use lbm_gpu::GpuSolver;
pub use post::{
    compute_scalar_field, export_colored_mesh_obj, export_markdown_report, export_slice_csv,
    export_vtk, extract_isosurface_mesh, probe_at_point, streamlines_to_tube_mesh,
    summarize_simulation, trace_streamlines, ColormapKind, ColoredMesh, FieldKind,
    PartThermalSummary, PointProbe, ProbeReading, SafetyVerdict, SimulationSummary,
    StreamlinePoint,
};
pub use sweep::{export_sweep_csv, run_parametric_sweep, SweepParam, SweepRow};
pub use voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_OUTLET, CELL_POROUS, CELL_SOLID,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ResidualPoint {
    pub step: u64,
    pub velocity_residual: f32,
    pub thermal_delta_c: f32,
    pub max_temp_c: f32,
    pub max_speed_m_s: f32,
}

enum ActiveBackend {
    Gpu(Box<GpuSolver>),
    Cpu(Box<CpuSolver>),
}

pub struct SimulationEngine {
    backend: ActiveBackend,
    backend_label: String,
    pub history: Vec<ResidualPoint>,
}

impl SimulationEngine {
    /// Creates a solver using a shared `wgpu` device when available and requested, or falls back cleanly to CPU `rayon`.
    pub fn new(
        project: &Project,
        shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
    ) -> Self {
        let grid = VoxelGrid::build(project);
        if project.domain.backend_pref == SolverBackendPref::AutoGpu {
            if let Some((dev, queue, name)) = shared_gpu {
                if let Ok(gpu) = GpuSolver::with_device(dev, queue, name.clone(), project, grid.clone()) {
                    return Self {
                        backend_label: format!("GPU · {name}"),
                        backend: ActiveBackend::Gpu(Box::new(gpu)),
                        history: Vec::new(),
                    };
                }
            } else if let Ok(gpu) = GpuSolver::try_new_headless(project, grid.clone()) {
                let label = format!("GPU · {}", gpu.adapter_name());
                return Self {
                    backend_label: label,
                    backend: ActiveBackend::Gpu(Box::new(gpu)),
                    history: Vec::new(),
                };
            }
        }

        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
        }
    }

    pub fn new_cpu(project: &Project) -> Self {
        let grid = VoxelGrid::build(project);
        let threads = rayon::current_num_threads();
        Self {
            backend_label: format!("CPU · Rayon ({threads} threads)"),
            backend: ActiveBackend::Cpu(Box::new(CpuSolver::new(project, grid))),
            history: Vec::new(),
        }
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

    /// Returns `true` when steady-state velocity and thermal residuals have stayed below tolerances
    /// for at least 3 consecutive batches after warm-up (`step >= 40`).
    pub fn is_converged(&self, project: &Project) -> bool {
        if project.domain.transient_thermal
            || project.domain.multiphase_vof
            || self.step_count() < 40
            || self.history.len() < 3
        {
            return false;
        }
        let t_tol = project.domain.convergence_temp_tol_c.max(1e-4);
        let v_tol = project.domain.convergence_vel_tol.max(1e-5);
        self.history
            .iter()
            .rev()
            .take(3)
            .all(|pt| pt.thermal_delta_c <= t_tol && pt.velocity_residual <= v_tol)
    }

    pub fn step_n(&mut self, n_steps: usize, thermal_substeps: usize) -> ResidualPoint {
        let (vel_res, th_res) = match &mut self.backend {
            ActiveBackend::Gpu(g) => g.step_n(n_steps, thermal_substeps),
            ActiveBackend::Cpu(c) => c.step_n(n_steps, thermal_substeps),
        };

        let fields = self.fields();
        let grid = self.grid();
        let mut max_t = f32::NEG_INFINITY;
        let mut max_sp = 0.0f32;
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            if !(ct == CELL_SOLID && grid.fixed_temp_mask[i] == 0 && grid.conductivity[i] < 1e-4) {
                max_t = max_t.max(fields.temperature_c[i]);
            }
            if ct != CELL_SOLID {
                let v = fields.velocity[i];
                max_sp = max_sp.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            }
        }
        let pt = ResidualPoint {
            step: self.step_count(),
            velocity_residual: vel_res,
            thermal_delta_c: th_res,
            max_temp_c: if max_t.is_finite() { max_t } else { 0.0 },
            max_speed_m_s: max_sp,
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
        sum
    }
}
