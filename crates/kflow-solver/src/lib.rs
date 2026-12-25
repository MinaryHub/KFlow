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

    /// Coupled 2-Way Multi-Level Lagrava AMR (`amr_levels = 1 -> 2:1`, `amr_levels = 2 -> 4:1`) Auto-Focus Refinement:
    /// Advances synchronized 2-Way coarse ↔ fine sub-stepping cycles (`Δt_f = Δt_c / 2`) with Lagrava et al. (2012)
    /// non-equilibrium stress-consistent interface transfer and 2×2×2 box-filtered restriction feedback into `self`,
    /// followed by an optional nested Level-2 (`4:1`, `Δx_c / 4`) tight body-surface boundary-layer block!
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

        let Some((mut lvl1_backend, cut_faces_1, l1_dims, l1_dx)) = build_amr_level_solver(
            project,
            self.fields(),
            project.domain.min,
            project.domain.max,
            roi_min,
            roi_max,
            (0.5 * coarse_dx).max(1e-5),
            152,
            shared_gpu.clone(),
        ) else {
            return None;
        };
        if l1_dx >= coarse_dx * 0.92 {
            return None;
        }

        // Synchronized 2-Way coarse <-> Level-1 stepping (`Δt_1 ≈ 0.5 * Δt_c`)
        let total_fine_steps = steps.max(40);
        let cycles = 3usize;
        let fine_per_cycle = (total_fine_steps / cycles).max(8);
        let coarse_per_cycle = (fine_per_cycle / 2).max(4);

        for cyc in 0..cycles {
            if cyc > 0 {
                self.step_n_fast(coarse_per_cycle, true);
                match &mut lvl1_backend {
                    ActiveBackend::Gpu(g) => g.update_amr_interface_from_coarse(
                        self.fields(),
                        cut_faces_1,
                        project.domain.ambient_temp_c,
                    ),
                    ActiveBackend::Cpu(c) => c.update_amr_interface_from_coarse(
                        self.fields(),
                        cut_faces_1,
                        project.domain.ambient_temp_c,
                    ),
                }
            }
            match &mut lvl1_backend {
                ActiveBackend::Gpu(g) => {
                    g.step_n(fine_per_cycle);
                }
                ActiveBackend::Cpu(c) => {
                    c.step_n(fine_per_cycle);
                }
            }
            let (l1_grid, l1_fields) = match &lvl1_backend {
                ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
            };
            let restricted =
                box_filter_restrict_to_parent(self.grid(), self.fields(), l1_grid, l1_fields);
            let cur_steps = self.step_count().max(64);
            match &mut self.backend {
                ActiveBackend::Gpu(g) => g.restore_state(restricted, cur_steps),
                ActiveBackend::Cpu(c) => c.restore_state(restricted, cur_steps),
            }
        }

        let mut deepest_dims = l1_dims;
        let mut deepest_dx = l1_dx;
        let mut amr_levels_used = 1u8;
        let (mut fine_aero_force_n, mut fine_max_speed, mut fine_max_temp) = {
            let (g, f) = match &lvl1_backend {
                ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
            };
            scan_amr_metrics(g, f, project.domain.ambient_temp_c)
        };

        // Optional Level-2 (`4:1`, `Δx ≈ 0.25 * Δx_coarse`) tight body-surface shell refinement!
        if project.domain.amr_levels >= 2 {
            if let Some((l2_min, l2_max)) = tight_surface_amr_bounds(project, roi_min, roi_max) {
                let l1_fields_snap = match &lvl1_backend {
                    ActiveBackend::Gpu(g) => g.fields.clone(),
                    ActiveBackend::Cpu(c) => c.fields.clone(),
                };
                if let Some((mut lvl2_backend, cut_faces_2, l2_dims, l2_dx)) =
                    build_amr_level_solver(
                        project,
                        &l1_fields_snap,
                        roi_min,
                        roi_max,
                        l2_min,
                        l2_max,
                        (0.5 * l1_dx).max(1e-5),
                        128,
                        shared_gpu,
                    )
                {
                    if l2_dx < l1_dx * 0.90 {
                        let l2_cycles = 2usize;
                        let l2_steps = (total_fine_steps / 2).max(20);
                        for cyc in 0..l2_cycles {
                            if cyc > 0 {
                                match &mut lvl1_backend {
                                    ActiveBackend::Gpu(g) => {
                                        g.step_n((l2_steps / 2).max(6));
                                    }
                                    ActiveBackend::Cpu(c) => {
                                        c.step_n((l2_steps / 2).max(6));
                                    }
                                }
                                let l1_f = match &lvl1_backend {
                                    ActiveBackend::Gpu(g) => &g.fields,
                                    ActiveBackend::Cpu(c) => &c.fields,
                                };
                                match &mut lvl2_backend {
                                    ActiveBackend::Gpu(g) => g.update_amr_interface_from_coarse(
                                        l1_f,
                                        cut_faces_2,
                                        project.domain.ambient_temp_c,
                                    ),
                                    ActiveBackend::Cpu(c) => c.update_amr_interface_from_coarse(
                                        l1_f,
                                        cut_faces_2,
                                        project.domain.ambient_temp_c,
                                    ),
                                }
                            }
                            match &mut lvl2_backend {
                                ActiveBackend::Gpu(g) => {
                                    g.step_n(l2_steps);
                                }
                                ActiveBackend::Cpu(c) => {
                                    c.step_n(l2_steps);
                                }
                            }
                            // 2-Way restrict Level-2 -> Level-1 -> Coarse!
                            let (l2_grid, l2_fields) = match &lvl2_backend {
                                ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                                ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
                            };
                            let l1_updated = {
                                let (l1_g, l1_f) = match &lvl1_backend {
                                    ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                                    ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
                                };
                                box_filter_restrict_to_parent(l1_g, l1_f, l2_grid, l2_fields)
                            };
                            match &mut lvl1_backend {
                                ActiveBackend::Gpu(g) => g.restore_state(l1_updated, 96),
                                ActiveBackend::Cpu(c) => c.restore_state(l1_updated, 96),
                            }
                        }

                        let (l2_g, l2_f) = match &lvl2_backend {
                            ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                            ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
                        };
                        let (f2, s2, t2) =
                            scan_amr_metrics(l2_g, l2_f, project.domain.ambient_temp_c);
                        if (f2[0] * f2[0] + f2[1] * f2[1] + f2[2] * f2[2]) > 1e-16 {
                            fine_aero_force_n = f2;
                        }
                        fine_max_speed = fine_max_speed.max(s2);
                        fine_max_temp = fine_max_temp.max(t2);
                        deepest_dims = l2_dims;
                        deepest_dx = l2_dx;
                        amr_levels_used = 2;

                        // Final restriction from updated Level-1 into global coarse solver
                        let (l1_g, l1_f) = match &lvl1_backend {
                            ActiveBackend::Gpu(g) => (&g.grid, &g.fields),
                            ActiveBackend::Cpu(c) => (&c.grid, &c.fields),
                        };
                        let restricted =
                            box_filter_restrict_to_parent(self.grid(), self.fields(), l1_g, l1_f);
                        let cur_steps = self.step_count().max(64);
                        match &mut self.backend {
                            ActiveBackend::Gpu(g) => g.restore_state(restricted, cur_steps),
                            ActiveBackend::Cpu(c) => c.restore_state(restricted, cur_steps),
                        }
                    }
                }
            }
        }

        match &mut self.backend {
            ActiveBackend::Gpu(g) => g.fields.aero_force_n = fine_aero_force_n,
            ActiveBackend::Cpu(c) => c.fields.aero_force_n = fine_aero_force_n,
        }

        Some(RoiRefinementResult {
            roi_min,
            roi_max,
            coarse_dx_mm: coarse_dx * 1000.0,
            fine_dx_mm: deepest_dx * 1000.0,
            fine_dims: deepest_dims,
            fine_aero_force_n,
            fine_max_speed_m_s: fine_max_speed,
            fine_max_temp_c: fine_max_temp,
            amr_levels_used,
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

#[allow(clippy::too_many_arguments)]
fn build_amr_level_solver(
    project: &Project,
    parent_fields: &MacroFields,
    parent_min: [f32; 3],
    parent_max: [f32; 3],
    box_min: [f32; 3],
    box_max: [f32; 3],
    target_dx: f32,
    max_axis_cells: usize,
    shared_gpu: Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)>,
) -> Option<(ActiveBackend, [bool; 6], [usize; 3], f32)> {
    let span = (box_max[0] - box_min[0])
        .max(box_max[1] - box_min[1])
        .max(box_max[2] - box_min[2]);
    if span <= target_dx * 4.0 {
        return None;
    }
    let fine_max_dim = ((span / target_dx).round() as usize).clamp(24, max_axis_cells);
    let mut sub_proj = project.clone();
    sub_proj.domain.min = box_min;
    sub_proj.domain.max = box_max;
    sub_proj.domain.grid_preset = GridPreset::Custom;
    let f_nx = (((box_max[0] - box_min[0]) / span * fine_max_dim as f32).round() as usize)
        .clamp(8, fine_max_dim);
    let f_ny = (((box_max[1] - box_min[1]) / span * fine_max_dim as f32).round() as usize)
        .clamp(8, fine_max_dim);
    let f_nz = (((box_max[2] - box_min[2]) / span * fine_max_dim as f32).round() as usize)
        .clamp(8, fine_max_dim);
    sub_proj.domain.custom_cells = [f_nx, f_ny, f_nz];
    sub_proj.domain.non_reflecting_outlet = true;
    sub_proj.domain.outlet_sponge_cells = 0; // Interior AMR cut-planes use exact Latt-Chopard Non-Eq BCs without sponge

    let mut sub_grid = VoxelGrid::build(&sub_proj);
    let prolonged = parent_fields.prolong_to_grid(&sub_grid, project.domain.ambient_temp_c);

    let tol = 1.5 * target_dx;
    let cut_faces = [
        (box_min[0] - parent_min[0]).abs() > tol,
        (box_max[0] - parent_max[0]).abs() > tol,
        (box_min[1] - parent_min[1]).abs() > tol,
        (box_max[1] - parent_max[1]).abs() > tol,
        (box_min[2] - parent_min[2]).abs() > tol,
        (box_max[2] - parent_max[2]).abs() > tol,
    ];
    let [rnx, rny, rnz] = sub_grid.dims;
    for iz in 0..rnz {
        for iy in 0..rny {
            for ix in 0..rnx {
                let mut inward: Option<[f32; 3]> = None;
                if ix == 0 && cut_faces[0] {
                    inward = Some([1.0, 0.0, 0.0]);
                } else if ix + 1 == rnx && cut_faces[1] {
                    inward = Some([-1.0, 0.0, 0.0]);
                } else if iy == 0 && cut_faces[2] {
                    inward = Some([0.0, 1.0, 0.0]);
                } else if iy + 1 == rny && cut_faces[3] {
                    inward = Some([0.0, -1.0, 0.0]);
                } else if iz == 0 && cut_faces[4] {
                    inward = Some([0.0, 0.0, 1.0]);
                } else if iz + 1 == rnz && cut_faces[5] {
                    inward = Some([0.0, 0.0, -1.0]);
                }
                let Some(n_in) = inward else {
                    continue;
                };
                let idx = sub_grid.idx(ix, iy, iz);
                if sub_grid.part_index[idx] != u16::MAX {
                    continue;
                }
                let vc = prolonged.velocity[idx];
                let vn = vc[0] * n_in[0] + vc[1] * n_in[1] + vc[2] * n_in[2];
                if vn >= -0.02 {
                    sub_grid.cell_type[idx] = CELL_INLET;
                    sub_grid.prescribed_vel[idx] = vc;
                    sub_grid.thermal_mode[idx] = THERMAL_MODE_FLUID;
                } else {
                    sub_grid.cell_type[idx] = CELL_OUTLET;
                    sub_grid.outlet_gauge_pa[idx] = prolonged.pressure_pa[idx];
                    sub_grid.thermal_mode[idx] = THERMAL_MODE_FLUID;
                }
            }
        }
    }

    let dims = sub_grid.dims;
    let dx = sub_grid.dx;
    let backend = if project.domain.backend_pref == SolverBackendPref::AutoGpu {
        if let Some(mut gpu) = auto_gpu_solver(&sub_proj, &sub_grid, shared_gpu) {
            gpu.restore_state(prolonged, 64);
            ActiveBackend::Gpu(Box::new(gpu))
        } else {
            let mut cpu = CpuSolver::new(&sub_proj, sub_grid);
            cpu.restore_state(prolonged, 64);
            ActiveBackend::Cpu(Box::new(cpu))
        }
    } else {
        let mut cpu = CpuSolver::new(&sub_proj, sub_grid);
        cpu.restore_state(prolonged, 64);
        ActiveBackend::Cpu(Box::new(cpu))
    };

    Some((backend, cut_faces, dims, dx))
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

fn scan_amr_metrics(grid: &VoxelGrid, fields: &MacroFields, amb_temp: f32) -> ([f32; 3], f32, f32) {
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
    (fields.aero_force_n, max_sp, max_t)
}
