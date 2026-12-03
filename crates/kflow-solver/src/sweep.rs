//! Parametric Design Sweep & Grid-Independence Study Engine (Pure Fluid CFD).

use std::fmt::Write as _;

use kflow_model::{FaceBoundary, GridPreset, PartRole, Project};
use serde::{Deserialize, Serialize};

use crate::{SafetyVerdict, SimulationEngine};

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
            Self::PorousResistance => "5.0, 20.0, 50.0",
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
}

fn apply_sweep_param(base: &Project, param: SweepParam, value: f32) -> Project {
    let mut proj = base.clone();
    match param {
        SweepParam::InletVelocity => {
            let v_mag = value.max(0.05);
            let faces = [
                &mut proj.domain.boundaries.min_x,
                &mut proj.domain.boundaries.max_x,
                &mut proj.domain.boundaries.min_y,
                &mut proj.domain.boundaries.max_y,
                &mut proj.domain.boundaries.min_z,
                &mut proj.domain.boundaries.max_z,
            ];
            for f in faces {
                if let FaceBoundary::VelocityInlet { velocity } = f {
                    let cur = (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2))
                        .sqrt();
                    if cur > 1e-5 {
                        let s = v_mag / cur;
                        velocity[0] *= s;
                        velocity[1] *= s;
                        velocity[2] *= s;
                    } else {
                        velocity[0] = v_mag;
                    }
                }
            }
            for part in &mut proj.parts {
                match &mut part.role {
                    PartRole::SupplyFan { velocity } => {
                        let cur =
                            (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2))
                                .sqrt();
                        if cur > 1e-5 {
                            let s = v_mag / cur;
                            velocity[0] *= s;
                            velocity[1] *= s;
                            velocity[2] *= s;
                        } else {
                            velocity[0] = v_mag;
                        }
                    }
                    PartRole::AxialFan {
                        max_pressure_pa,
                        max_flow_m3s,
                        rpm,
                        ..
                    } => {
                        let ratio = (v_mag / 5.0).clamp(0.25, 4.0);
                        *max_flow_m3s *= ratio;
                        *max_pressure_pa *= ratio * ratio;
                        *rpm *= ratio;
                    }
                    _ => {}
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

/// Runs a multi-point parametric fluid study over `values`, returning one `SweepRow` per point.
pub fn run_parametric_sweep(
    base: &Project,
    param: SweepParam,
    values: &[f32],
    steps: usize,
    use_fast_grid: bool,
) -> Vec<SweepRow> {
    let cancel = std::sync::atomic::AtomicBool::new(false);
    run_parametric_sweep_with_progress(
        base,
        param,
        values,
        steps,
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
    steps: usize,
    use_fast_grid: bool,
    cancel: &std::sync::atomic::AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Vec<SweepRow> {
    use std::sync::atomic::Ordering;

    let n_steps = steps.clamp(20, 600);
    let total = values.len();
    let mut rows = Vec::with_capacity(total);
    on_progress(0, total);
    for (idx, &val) in values.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let mut proj = apply_sweep_param(base, param, val);
        if use_fast_grid {
            proj.domain.grid_preset = GridPreset::Fast;
        }
        let mut engine = SimulationEngine::new_cpu(&proj);
        let mut done = 0usize;
        while done < n_steps {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let chunk = (n_steps - done).min(20);
            engine.step_n(chunk);
            done += chunk;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let sum = engine.summary(&proj);
        rows.push(SweepRow {
            param_value: val,
            max_velocity_m_s: sum.max_velocity_m_s,
            pressure_drop_pa: sum.pressure_drop_pa,
            drag_coeff_cd: sum.drag_coeff_cd,
            fan_flow_cfm: sum.fan_flow_cfm,
            dead_zone_pct: sum.dead_zone_pct,
            verdict: sum.overall_verdict,
        });
        on_progress(idx + 1, total);
    }
    rows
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
}

/// Runs a 3-level Grid-Independence Study (`Fast → Standard → Fine`) with Roache GCI estimate.
pub fn run_grid_independence_study(
    base: &Project,
    steps: usize,
    cancel: &std::sync::atomic::AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Vec<GridStudyRow> {
    use std::sync::atomic::Ordering;

    let presets = [
        ("Fast", GridPreset::Fast),
        ("Standard", GridPreset::Standard),
        ("Fine", GridPreset::Fine),
    ];
    let n_steps = steps.clamp(30, 600);
    let mut rows: Vec<GridStudyRow> = Vec::with_capacity(presets.len());
    on_progress(0, presets.len());

    for (idx, (label, preset)) in presets.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let mut proj = base.clone();
        proj.domain.grid_preset = *preset;
        let (dims, dx) = proj.domain.resolved_grid();
        let mut engine = SimulationEngine::new_cpu(&proj);
        let mut done = 0usize;
        while done < n_steps {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let chunk = (n_steps - done).min(20);
            engine.step_n(chunk);
            done += chunk;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let sum = engine.summary(&proj);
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
        });
        on_progress(idx + 1, presets.len());
    }
    rows
}

/// Exports grid-independence study rows as CSV.
pub fn export_grid_study_csv(rows: &[GridStudyRow]) -> String {
    let mut out = String::from(
        "preset,nx,ny,nz,cell_size_mm,max_velocity_m_s,pressure_drop_Pa,drag_coeff_Cd,gci_pct\n",
    );
    for r in rows {
        let gci = r.gci_pct.map(|v| format!("{v:.3}")).unwrap_or_default();
        let _ = writeln!(
            out,
            "{},{},{},{},{:.3},{:.3},{:.4},{:.4},{}",
            r.preset_label,
            r.dims[0],
            r.dims[1],
            r.dims[2],
            r.cell_size_mm,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            gci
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
        "{} ({}),max_velocity_m_s,pressure_drop_Pa,drag_coeff_Cd,fan_flow_CFM,dead_zone_pct,verdict\n",
        param.id(),
        param.unit()
    );
    for r in rows {
        let _ = writeln!(
            out,
            "{:.4},{:.3},{:.3},{:.4},{:.2},{:.1},{:?}",
            r.param_value,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            r.fan_flow_cfm,
            r.dead_zone_pct,
            r.verdict
        );
    }
    out
}
