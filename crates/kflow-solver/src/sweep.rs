//! Parametric Design Sweep & Grid-Independence Study Engine (Pure Fluid CFD).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use kflow_model::{
    FaceBoundary, FaceId, GridPreset, PartRole, PartShape, PartThermal, Project, ScenarioCategory,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{SafetyVerdict, SimulationEngine, SimulationSummary};

/// Usual upper limit of solver steps for one case of a study. A steady flow needs far fewer.
pub const MAX_CASE_STEPS: usize = 4000;
/// Free-surface cases never become steady; they are compared after this many steps.
const TRANSIENT_STEPS: usize = 400;
/// Solver steps between two looks at the result.
const CASE_BATCH: usize = 20;

/// Result of solving one case of a study.
#[derive(Clone, Debug)]
pub struct CaseResult {
    pub summary: SimulationSummary,
    pub steps: usize,
    /// The flow stopped changing before the step limit was reached.
    pub steady: bool,
}

/// Solves a project from rest until the flow is steady, for at most `max_steps` steps.
///
/// Flows that keep fluctuating are averaged over their last half domain crossing. Returns `None`
/// when cancelled.
pub fn solve_case(project: &Project, max_steps: usize, cancel: &AtomicBool) -> Option<CaseResult> {
    let limit = if project.domain.multiphase_vof {
        max_steps.min(TRANSIENT_STEPS)
    } else {
        max_steps
    }
    .max(1);
    let mut engine = SimulationEngine::new_cpu(project);
    let (mut steps, mut steady) = (0, false);
    // (peak speed, pressure drop, force) after every batch
    let mut trace = Vec::new();
    while steps < limit && !steady {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let batch = (limit - steps).min(CASE_BATCH);
        let pt = engine.step_n(batch);
        steps += batch;
        trace.push((pt.max_speed_m_s, pt.pressure_drop_pa, engine.fields().aero_force_n));
        steady = engine.is_converged(project);
    }
    let mut summary = engine.summary(project);
    if !steady && !project.domain.multiphase_vof && summary.flow_throughs >= 1.0 {
        let span = (0.5 * trace.len() as f32 / summary.flow_throughs).ceil() as usize;
        let last = &trace[trace.len() - span.clamp(1, trace.len())..];
        let mean = |f: &dyn Fn(&(f32, f32, [f32; 3])) -> f32| {
            last.iter().map(f).sum::<f32>() / last.len() as f32
        };
        let now = summary.aero_force_n[0];
        let force = [0, 1, 2].map(|axis| mean(&|t| t.2[axis]));
        if now.abs() > 1e-9 {
            summary.drag_coeff_cd *= force[0] / now;
        }
        summary.aero_force_n = force;
        summary.max_velocity_m_s = mean(&|t| t.0);
        summary.pressure_drop_pa = mean(&|t| t.1);
    }
    Some(CaseResult { summary, steps, steady })
}

/// Solves several cases side by side and reports `(finished, total)`. Cancelled cases are `None`.
fn solve_cases(
    projects: &[Project],
    max_steps: usize,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize) + Send,
) -> Vec<Option<CaseResult>> {
    let total = projects.len();
    let progress = Mutex::new((0usize, on_progress));
    if let Ok(mut p) = progress.lock() {
        (p.1)(0, total);
    }
    // The slowest case usually has the most cells; `with_max_len` lets idle threads take single cases
    projects
        .par_iter()
        .with_max_len(1)
        .map(|project| {
            let res = solve_case(project, max_steps, cancel)?;
            if let Ok(mut p) = progress.lock() {
                p.0 += 1;
                let done = p.0;
                (p.1)(done, total);
            }
            Some(res)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SweepParam {
    InletVelocity,
    FanPressure,
    PorousResistance,
    AltitudeM,
}

impl SweepParam {
    pub const ALL: [Self; 4] = [
        Self::InletVelocity,
        Self::FanPressure,
        Self::PorousResistance,
        Self::AltitudeM,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::InletVelocity => "inlet_velocity",
            Self::FanPressure => "fan_pressure",
            Self::PorousResistance => "porous_resistance",
            Self::AltitudeM => "altitude_m",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "inlet_velocity" | "velocity" | "airflow" => Some(Self::InletVelocity),
            "fan_pressure" | "fan" | "pressure" => Some(Self::FanPressure),
            "porous_resistance" | "porous" | "filter" => Some(Self::PorousResistance),
            "altitude_m" | "altitude" => Some(Self::AltitudeM),
            _ => None,
        }
    }

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::InletVelocity, true) => "입구 유속 / 급기 속도 (m/s)",
            (Self::InletVelocity, false) => "Inlet / Supply Velocity (m/s)",
            (Self::FanPressure, true) => "축류팬 최대 정압 (Pa)",
            (Self::FanPressure, false) => "Axial Fan Shut-off Pressure (Pa)",
            (Self::PorousResistance, true) => "다공성 필터 저항 K (1/m)",
            (Self::PorousResistance, false) => "Porous Filter Resistance K (1/m)",
            (Self::AltitudeM, true) => "설치 고도 (m)",
            (Self::AltitudeM, false) => "Altitude (m)",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::InletVelocity => "m/s",
            Self::FanPressure => "Pa",
            Self::PorousResistance => "1/m",
            Self::AltitudeM => "m",
        }
    }

    pub fn default_values_str(self) -> &'static str {
        match self {
            Self::InletVelocity => "5.0, 10.0, 15.0",
            Self::FanPressure => "50.0, 95.0, 150.0",
            Self::PorousResistance => "100.0, 300.0, 1000.0",
            Self::AltitudeM => "0.0, 2000.0, 4000.0",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SweepRow {
    pub param_value: f32,
    pub max_velocity_m_s: f32,
    pub pressure_drop_pa: f32,
    pub drag_coeff_cd: f32,
    pub fan_flow_cfm: f32,
    pub dead_zone_pct: f32,
    pub verdict: SafetyVerdict,
    /// Solver steps this case took.
    #[serde(default)]
    pub steps: usize,
    /// The flow became steady; otherwise the values describe a flow that still changes.
    #[serde(default)]
    pub steady: bool,
}

fn apply_sweep_param(base: &Project, param: SweepParam, value: f32) -> Project {
    let mut proj = base.clone();
    match param {
        SweepParam::InletVelocity => {
            let v_mag = value.max(0.05);
            let with_speed = |v: &mut [f32; 3]| {
                let cur = v.iter().map(|c| c * c).sum::<f32>().sqrt();
                if cur > 1e-5 {
                    *v = v.map(|c| c * v_mag / cur);
                } else {
                    *v = [v_mag, 0.0, 0.0];
                }
            };
            let size = proj.domain.size();
            let mut has_supply = false;
            for face in FaceId::ALL {
                let area = match face {
                    FaceId::MinX | FaceId::MaxX => size[1] * size[2],
                    FaceId::MinY | FaceId::MaxY => size[0] * size[2],
                    FaceId::MinZ | FaceId::MaxZ => size[0] * size[1],
                };
                match proj.domain.boundaries.get_mut(face) {
                    FaceBoundary::VelocityInlet { velocity } => with_speed(velocity),
                    FaceBoundary::AblWindInlet { ref_speed_m_s, .. } => *ref_speed_m_s = v_mag,
                    FaceBoundary::VolumeFlowInlet { flow_m3_s, .. } => *flow_m3_s = v_mag * area,
                    _ => continue,
                }
                has_supply = true;
            }
            for part in &mut proj.parts {
                if let PartRole::SupplyFan { velocity } = &mut part.role {
                    with_speed(velocity);
                    has_supply = true;
                }
            }
            if !has_supply {
                // Only fans move the air: give them this free-delivery speed (fan laws)
                for part in &mut proj.parts {
                    let (lo, hi) = part.shape.bounds();
                    if let PartRole::AxialFan {
                        axis,
                        max_pressure_pa,
                        max_flow_m3s,
                        rpm,
                    } = &mut part.role
                    {
                        let thrust = (0..3).fold(0, |a, b| if axis[b].abs() > axis[a].abs() { b } else { a });
                        let area: f32 = (0..3).filter(|&a| a != thrust).map(|a| hi[a] - lo[a]).product();
                        let ratio = v_mag * area.max(1e-6) / max_flow_m3s.max(1e-6);
                        *max_flow_m3s *= ratio;
                        *max_pressure_pa *= ratio * ratio;
                        *rpm *= ratio;
                    }
                }
            }
        }
        SweepParam::FanPressure => {
            let dp_new = value.max(1.0);
            for part in &mut proj.parts {
                if let PartRole::AxialFan {
                    max_pressure_pa,
                    max_flow_m3s,
                    rpm,
                    ..
                } = &mut part.role
                {
                    let ratio = (dp_new / max_pressure_pa.max(1.0)).sqrt().clamp(0.25, 4.0);
                    *max_pressure_pa = dp_new;
                    *max_flow_m3s *= ratio;
                    *rpm *= ratio;
                }
            }
        }
        SweepParam::PorousResistance => {
            let k_new = value.max(0.0);
            for part in &mut proj.parts {
                if let PartRole::PorousFilter { loss_coeff } = &mut part.role {
                    *loss_coeff = k_new;
                }
            }
        }
        SweepParam::AltitudeM => {
            proj.domain.altitude_m = value.clamp(0.0, 15_000.0);
        }
    }
    proj
}

/// Solves the project for every value of `param` until the flow is steady (at most `max_steps`
/// steps per value), returning one `SweepRow` per value.
pub fn run_parametric_sweep(
    base: &Project,
    param: SweepParam,
    values: &[f32],
    max_steps: usize,
    use_fast_grid: bool,
) -> Vec<SweepRow> {
    let cancel = std::sync::atomic::AtomicBool::new(false);
    run_parametric_sweep_with_progress(
        base,
        param,
        values,
        max_steps,
        use_fast_grid,
        &cancel,
        |_, _| {},
    )
}

/// Cancellable parametric sweep with live `(completed, total)` progress reporting for background workers.
pub fn run_parametric_sweep_with_progress(
    base: &Project,
    param: SweepParam,
    values: &[f32],
    max_steps: usize,
    use_fast_grid: bool,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize) + Send,
) -> Vec<SweepRow> {
    let projects: Vec<Project> = values
        .iter()
        .map(|&value| {
            let mut proj = apply_sweep_param(base, param, value);
            if use_fast_grid {
                proj.domain.grid_preset = GridPreset::Fast;
            }
            proj
        })
        .collect();
    solve_cases(&projects, max_steps, cancel, on_progress)
        .into_iter()
        .zip(values)
        .filter_map(|(case, &param_value)| {
            let CaseResult { summary: sum, steps, steady } = case?;
            Some(SweepRow {
                param_value,
                max_velocity_m_s: sum.max_velocity_m_s,
                pressure_drop_pa: sum.pressure_drop_pa,
                drag_coeff_cd: sum.drag_coeff_cd,
                fan_flow_cfm: sum.fan_flow_cfm,
                dead_zone_pct: sum.dead_zone_pct,
                verdict: sum.overall_verdict,
                steps,
                steady,
            })
        })
        .collect()
}

/// Single grid resolution point in a Fast → Standard → Fine Grid-Independence Study.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GridStudyRow {
    pub preset_label: String,
    pub dims: [usize; 3],
    pub cell_size_mm: f32,
    pub max_velocity_m_s: f32,
    pub pressure_drop_pa: f32,
    pub drag_coeff_cd: f32,
    /// Roache Grid Convergence Index estimate (%) relative to previous coarser mesh.
    pub gci_pct: Option<f32>,
    /// Solver steps this grid took.
    #[serde(default)]
    pub steps: usize,
    /// The flow became steady; otherwise the values describe a flow that still changes.
    #[serde(default)]
    pub steady: bool,
}

/// Runs a 3-level Grid-Independence Study (`Fast → Standard → Fine`) with Roache GCI estimate.
///
/// Every grid is solved until the flow is steady, for at most `max_steps` steps.
pub fn run_grid_independence_study(
    base: &Project,
    max_steps: usize,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize) + Send,
) -> Vec<GridStudyRow> {
    let presets = [
        ("Fast", GridPreset::Fast),
        ("Standard", GridPreset::Standard),
        ("Fine", GridPreset::Fine),
    ];
    let projects = presets.map(|(_, preset)| {
        let mut proj = base.clone();
        proj.domain.grid_preset = preset;
        proj
    });
    let cases = solve_cases(&projects, max_steps, cancel, on_progress);
    let mut rows: Vec<GridStudyRow> = Vec::with_capacity(presets.len());
    for (((label, _), project), case) in presets.iter().zip(&projects).zip(cases) {
        // Each grid is judged against the next coarser one
        let Some(CaseResult { summary: sum, steps, steady }) = case else {
            break;
        };
        let (dims, dx) = project.domain.resolved_grid();
        let gci_pct = rows.last().map(|prev| {
            let r = (prev.cell_size_mm / (dx * 1000.0).max(1e-4)).max(1.05);
            let denom = (r * r - 1.0).max(0.25);
            let rel_err = if sum.pressure_drop_pa > 0.5 {
                (sum.pressure_drop_pa - prev.pressure_drop_pa).abs()
                    / sum.pressure_drop_pa.abs().max(1.0)
            } else {
                (sum.max_velocity_m_s - prev.max_velocity_m_s).abs()
                    / sum.max_velocity_m_s.abs().max(0.1)
            };
            1.25 * rel_err / denom * 100.0
        });
        rows.push(GridStudyRow {
            preset_label: (*label).to_string(),
            dims,
            cell_size_mm: dx * 1000.0,
            max_velocity_m_s: sum.max_velocity_m_s,
            pressure_drop_pa: sum.pressure_drop_pa,
            drag_coeff_cd: sum.drag_coeff_cd,
            gci_pct,
            steps,
            steady,
        });
    }
    rows
}

/// Exports grid-independence study rows as CSV.
pub fn export_grid_study_csv(rows: &[GridStudyRow]) -> String {
    let mut out = String::from(
        "preset,nx,ny,nz,cell_size_mm,max_velocity_m_s,pressure_drop_Pa,drag_coeff_Cd,gci_pct,steps,steady\n",
    );
    for r in rows {
        let gci = r.gci_pct.map(|v| format!("{v:.3}")).unwrap_or_default();
        let _ = writeln!(
            out,
            "{},{},{},{},{:.3},{:.3},{:.4},{:.4},{},{},{}",
            r.preset_label,
            r.dims[0],
            r.dims[1],
            r.dims[2],
            r.cell_size_mm,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            gci,
            r.steps,
            r.steady
        );
    }
    out
}

/// Exports multi-probe time-history (`|u|(t)` for every flow probe) as CSV.
pub fn export_probe_history_csv(
    project: &Project,
    history: &[crate::checkpoint::ProbeHistoryPoint],
) -> String {
    let mut out = String::from("step,sim_time_s");
    for p in &project.probes {
        let clean = p.name.replace(',', "_");
        let _ = write!(out, ",{clean}_m_s");
    }
    out.push('\n');
    for pt in history {
        let _ = write!(out, "{},{:.4}", pt.step, pt.sim_time_s);
        for p in &project.probes {
            let val = pt
                .readings
                .iter()
                .find(|(id, _)| *id == p.id)
                .map(|(_, v)| format!("{v:.4}"))
                .unwrap_or_default();
            let _ = write!(out, ",{val}");
        }
        out.push('\n');
    }
    out
}

/// Exports parametric sweep results as a spreadsheet-ready CSV table.
pub fn export_sweep_csv(param: SweepParam, rows: &[SweepRow]) -> String {
    let mut out = format!(
        "{} ({}),max_velocity_m_s,pressure_drop_Pa,drag_coeff_Cd,fan_flow_CFM,dead_zone_pct,verdict,steps,steady\n",
        param.id(),
        param.unit()
    );
    for r in rows {
        let _ = writeln!(
            out,
            "{:.4},{:.3},{:.3},{:.4},{:.2},{:.1},{:?},{},{}",
            r.param_value,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            r.fan_flow_cfm,
            r.dead_zone_pct,
            r.verdict,
            r.steps,
            r.steady
        );
    }
    out
}

/// One physics-evaluated design variant produced by `run_auto_design_optimizer`, ready for 1-click UI application.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DesignCandidateRow {
    pub is_baseline: bool,
    pub label_ko: String,
    pub label_en: String,
    pub pressure_drop_pa: f32,
    pub max_velocity_m_s: f32,
    pub drag_coeff_cd: f32,
    pub dead_zone_pct: f32,
    pub max_temp_c: f32,
    pub verdict: SafetyVerdict,
    /// The flow became steady; otherwise the values describe a flow that still changes.
    #[serde(default)]
    pub steady: bool,
    /// Composite objective improvement over Baseline (`> 0%` = better engineering performance).
    pub improvement_pct: f32,
    /// Full modified `Project` (preserving original `grid_preset`) for instant 1-click application.
    pub candidate_project: Project,
}

fn scale_project_airflow(proj: &mut Project, factor: f32) {
    let faces = [
        &mut proj.domain.boundaries.min_x,
        &mut proj.domain.boundaries.max_x,
        &mut proj.domain.boundaries.min_y,
        &mut proj.domain.boundaries.max_y,
        &mut proj.domain.boundaries.min_z,
        &mut proj.domain.boundaries.max_z,
    ];
    for f in faces {
        match f {
            FaceBoundary::VelocityInlet { velocity } => {
                velocity[0] *= factor;
                velocity[1] *= factor;
                velocity[2] *= factor;
            }
            FaceBoundary::VolumeFlowInlet { flow_m3_s, .. } => {
                *flow_m3_s *= factor;
            }
            FaceBoundary::AblWindInlet { ref_speed_m_s, .. } => {
                *ref_speed_m_s *= factor;
            }
            _ => {}
        }
    }
    for p in &mut proj.parts {
        match &mut p.role {
            PartRole::SupplyFan { velocity } => {
                velocity[0] *= factor;
                velocity[1] *= factor;
                velocity[2] *= factor;
            }
            PartRole::AxialFan {
                max_pressure_pa,
                max_flow_m3s,
                rpm,
                ..
            } => {
                *max_flow_m3s *= factor;
                *max_pressure_pa *= factor * factor;
                *rpm *= factor;
            }
            _ => {}
        }
    }
}

/// Narrows every obstacle across the flow (Y) without changing its length or height where possible.
fn slim_obstacles_lateral(proj: &mut Project, shrink_yz: f32) {
    let s = shrink_yz.clamp(0.65, 1.0);
    for p in &mut proj.parts {
        if !matches!(p.role, PartRole::SolidObstacle { .. }) {
            continue;
        }
        // Do not shrink power-dissipating chips
        if matches!(p.thermal, PartThermal::PowerWatts { .. }) {
            continue;
        }
        match &mut p.shape {
            PartShape::Box { min, max } => {
                let cy = 0.5 * (min[1] + max[1]);
                let hy = 0.5 * (max[1] - min[1]) * s;
                min[1] = cy - hy;
                max[1] = cy + hy;
            }
            PartShape::Sphere { radius, .. } => *radius *= s.sqrt(),
            PartShape::Cylinder {
                center_a,
                center_b,
                radius,
            } => {
                let len = (0..3)
                    .map(|k| (center_b[k] - center_a[k]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                if (center_b[1] - center_a[1]).abs() > 0.7 * len {
                    // Lies across the flow: its length is the width
                    let mid = 0.5 * (center_a[1] + center_b[1]);
                    for end in [center_a, center_b] {
                        end[1] = mid + (end[1] - mid) * s;
                    }
                } else {
                    *radius *= s;
                }
            }
            PartShape::TriMesh { vertices, .. } => {
                if !vertices.is_empty() {
                    let mut cy = 0.0f32;
                    for v in vertices.iter() {
                        cy += v[1];
                    }
                    cy /= vertices.len() as f32;
                    for v in Arc::make_mut(vertices) {
                        v[1] = cy + (v[1] - cy) * s;
                    }
                }
            }
        }
    }
}

fn upgrade_thermal_and_porous(proj: &mut Project, porous_factor: f32) {
    for p in &mut proj.parts {
        if let PartRole::PorousFilter { loss_coeff } = &mut p.role {
            *loss_coeff *= porous_factor;
            p.porous_inertial_c2[0] *= porous_factor;
            p.porous_inertial_c2[1] *= porous_factor;
            p.porous_inertial_c2[2] *= porous_factor;
        }
        if proj.domain.thermal_enabled {
            match &mut p.thermal {
                PartThermal::ConductingSolid { material_id } => {
                    *material_id = "copper_c1100".into();
                }
                PartThermal::PowerWatts { material_id, .. }
                    if material_id == "fr4_pcb" || material_id == "al_6061" =>
                {
                    *material_id = "copper_c1100".into();
                }
                _ => {}
            }
        }
    }
}

fn candidate_objective_cost(project: &Project, sum: &SimulationSummary) -> f32 {
    if project.domain.thermal_enabled {
        let dt = (sum.max_temp_c - project.domain.ambient_temp_c).max(0.5);
        dt + 0.06 * sum.pressure_drop_pa + 0.15 * sum.dead_zone_pct
    } else if project.domain.species_enabled
        || project.category == ScenarioCategory::IndoorVentilation
    {
        sum.dead_zone_pct
            + 0.025 * (sum.mean_species_ppm - project.domain.species_ambient_ppm).max(0.0)
            + 0.25 * sum.mean_air_age_s
    } else if project.category == ScenarioCategory::ExternalWindTunnel {
        // Force rather than Cd, whose reference area changes with the shape
        sum.aero_force_n[0].abs()
    } else {
        sum.pressure_drop_pa.max(0.2) + 0.8 * sum.dead_zone_pct
    }
}

/// Evaluates Baseline + 3 physics-guided candidate design improvements on a fast screening grid,
/// ranking the non-baseline variants by objective improvement (`improvement_pct`).
///
/// Every variant is solved until the flow is steady, for at most `max_steps` steps.
pub fn run_auto_design_optimizer(
    base: &Project,
    max_steps: usize,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize) + Send,
) -> Vec<DesignCandidateRow> {
    let user_preset = base.domain.grid_preset;

    // Synthesize 4 scenario-aware candidates: 0 = Baseline, 1..=3 = Physics-guided improvements
    let wants_more_flow = base.domain.thermal_enabled
        || base.domain.species_enabled
        || matches!(
            base.category,
            ScenarioCategory::IndoorVentilation | ScenarioCategory::FanTurbomachinery
        );

    let mut cand1 = base.clone();
    let (c1_ko, c1_en) = if base.category == ScenarioCategory::ExternalWindTunnel {
        slim_obstacles_lateral(&mut cand1, 0.84);
        (
            "안 1: 전면 폭 16% 유선형 슬림화".to_string(),
            "Option 1: -16% Streamlined Frontal Profile".to_string(),
        )
    } else if wants_more_flow {
        scale_project_airflow(&mut cand1, 1.25);
        (
            "안 1: 급기/팬 풍량 +25% 증대".to_string(),
            "Option 1: +25% Supply / Fan Airflow Boost".to_string(),
        )
    } else {
        slim_obstacles_lateral(&mut cand1, 0.76);
        (
            "안 1: 내부 배플·장애물 유선화 (통과 단면적 확장)".to_string(),
            "Option 1: Streamline Internal Baffles (+24% Passage)".to_string(),
        )
    };

    let mut cand2 = base.clone();
    let has_porous = base
        .parts
        .iter()
        .any(|p| matches!(p.role, PartRole::PorousFilter { .. }));
    let (c2_ko, c2_en) = if base.domain.thermal_enabled {
        upgrade_thermal_and_porous(&mut cand2, 0.60);
        (
            "안 2: 고전도 구리(C1100) 방열판 전환".to_string(),
            "Option 2: High-k Copper (C1100) CHT Upgrade".to_string(),
        )
    } else if has_porous {
        upgrade_thermal_and_porous(&mut cand2, 0.50);
        slim_obstacles_lateral(&mut cand2, 0.86);
        (
            "안 2: 저차압 필터 여재 (저항 -50%) + 유로 정류".to_string(),
            "Option 2: Low-ΔP Filter (-50% Loss) + Passage Trim".to_string(),
        )
    } else {
        slim_obstacles_lateral(&mut cand2, 0.82);
        if base.category == ScenarioCategory::ExternalWindTunnel {
            (
                "안 2: 물체 폭 18% 축소".to_string(),
                "Option 2: -18% Body Width".to_string(),
            )
        } else {
            (
                "안 2: 내부 유로 간극 18% 확장".to_string(),
                "Option 2: +18% Internal Passage Clearance".to_string(),
            )
        }
    };

    let mut cand3 = base.clone();
    cand3.domain.non_reflecting_outlet = true;
    let (c3_ko, c3_en) = if base.category == ScenarioCategory::ExternalWindTunnel {
        slim_obstacles_lateral(&mut cand3, 0.78);
        (
            "안 3: 저항력 유선화 + 무반사 출구 패키지".to_string(),
            "Option 3: Low-Drag Taper + CBC Outlet Package".to_string(),
        )
    } else if wants_more_flow {
        scale_project_airflow(&mut cand3, 1.22);
        upgrade_thermal_and_porous(&mut cand3, 0.60);
        slim_obstacles_lateral(&mut cand3, 0.88);
        (
            "안 3: 복합 최적 패키지 (풍량 +22% · 저저항/고방열)".to_string(),
            "Option 3: Combined Optimal (+22% Flow + Low-Loss/CHT)".to_string(),
        )
    } else {
        upgrade_thermal_and_porous(&mut cand3, 0.45);
        slim_obstacles_lateral(&mut cand3, 0.72);
        (
            "안 3: 동일 유량 저차압 패키지 (필터 -55% + 배플 슬림화)".to_string(),
            "Option 3: Iso-Flow Low-ΔP Package (-55% Filter + Slim Baffles)".to_string(),
        )
    };

    let specs = vec![
        (
            true,
            "현재 설계 (Baseline)".to_string(),
            "Current Design (Baseline)".to_string(),
            base.clone(),
        ),
        (false, c1_ko, c1_en, cand1),
        (false, c2_ko, c2_en, cand2),
        (false, c3_ko, c3_en, cand3),
    ];

    let screening: Vec<Project> = specs
        .iter()
        .map(|(_, _, _, design)| {
            let mut proj = design.clone();
            proj.domain.grid_preset = GridPreset::Fast;
            proj
        })
        .collect();
    let cases = solve_cases(&screening, max_steps, cancel, on_progress);
    if cases.iter().any(Option::is_none) {
        return Vec::new();
    }
    let cost = |proj: &Project, sum: &SimulationSummary| candidate_objective_cost(proj, sum).max(1e-9);
    let mut base_cost = 1.0f32;
    let mut results = Vec::with_capacity(specs.len());
    for (((is_baseline, label_ko, label_en, mut design), run), case) in
        specs.into_iter().zip(&screening).zip(cases.into_iter().flatten())
    {
        design.domain.grid_preset = user_preset;
        let sum = case.summary;
        let cost = cost(run, &sum);
        if is_baseline {
            base_cost = cost;
        }
        results.push(DesignCandidateRow {
            is_baseline,
            label_ko,
            label_en,
            pressure_drop_pa: sum.pressure_drop_pa,
            max_velocity_m_s: sum.max_velocity_m_s,
            drag_coeff_cd: sum.drag_coeff_cd,
            dead_zone_pct: sum.dead_zone_pct,
            max_temp_c: sum.max_temp_c,
            verdict: sum.overall_verdict,
            steady: case.steady,
            improvement_pct: ((base_cost - cost) / base_cost * 100.0).clamp(-99.0, 99.0),
            candidate_project: design,
        });
    }

    // Keep Baseline at index 0, sort remaining candidates descending by improvement_pct
    if results.len() > 2 {
        results[1..].sort_by(|a, b| {
            b.improvement_pct
                .partial_cmp(&a.improvement_pct)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    results
}

