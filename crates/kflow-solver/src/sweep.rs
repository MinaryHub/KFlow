//! Parametric Design Sweep & A/B Trade-Study Engine.
//!
//! Runs automated multi-point CFD & CHT evaluations across inlet velocity, heat load scale,
//! ambient temperature, or Thermal Interface Material (TIM) contact resistance, returning
//! structured comparison tables and CSV exports for real-world thermal engineering decisions.

use std::fmt::Write as _;

use kflow_model::{FaceBoundary, GridPreset, PartRole, PartThermalMode, Project};
use serde::{Deserialize, Serialize};

use crate::{SafetyVerdict, SimulationEngine};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SweepParam {
    InletVelocity,
    HeatScale,
    AmbientTempC,
    ContactResistance,
}

impl SweepParam {
    pub const ALL: [Self; 4] = [
        Self::InletVelocity,
        Self::HeatScale,
        Self::AmbientTempC,
        Self::ContactResistance,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::InletVelocity => "inlet_velocity",
            Self::HeatScale => "heat_scale",
            Self::AmbientTempC => "ambient_temp_c",
            Self::ContactResistance => "contact_resistance",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "inlet_velocity" | "velocity" | "airflow" => Some(Self::InletVelocity),
            "heat_scale" | "power" | "heat" => Some(Self::HeatScale),
            "ambient_temp_c" | "ambient" | "temp" => Some(Self::AmbientTempC),
            "contact_resistance" | "tim" => Some(Self::ContactResistance),
            _ => None,
        }
    }

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::InletVelocity, true) => "입구 풍속 / 팬 속도 (m/s)",
            (Self::InletVelocity, false) => "Inlet / Fan Velocity (m/s)",
            (Self::HeatScale, true) => "발열량 배율 (×Q)",
            (Self::HeatScale, false) => "Heat Load Scale (×Q)",
            (Self::AmbientTempC, true) => "주변 온도 (°C)",
            (Self::AmbientTempC, false) => "Ambient Temperature (°C)",
            (Self::ContactResistance, true) => "TIM 접촉 열저항 (K·cm²/W)",
            (Self::ContactResistance, false) => "TIM Contact Resistance (K·cm²/W)",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::InletVelocity => "m/s",
            Self::HeatScale => "×",
            Self::AmbientTempC => "°C",
            Self::ContactResistance => "K·cm²/W",
        }
    }

    pub fn default_values_str(self) -> &'static str {
        match self {
            Self::InletVelocity => "1.0, 2.5, 4.5",
            Self::HeatScale => "0.5, 1.0, 1.5",
            Self::AmbientTempC => "20.0, 30.0, 40.0",
            Self::ContactResistance => "0.0, 0.25, 3.0",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SweepRow {
    pub param_value: f32,
    pub max_temp_c: f32,
    pub mean_fluid_temp_c: f32,
    pub thermal_resistance_k_w: Option<f32>,
    pub pressure_drop_pa: f32,
    pub radiation_heat_watts: f32,
    pub fan_flow_cfm: f32,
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
                if let FaceBoundary::VelocityInlet { velocity, .. } = f {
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
                    PartRole::SupplyFan { velocity, .. } => {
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
                        // Scale fan affinity laws: Q ~ N, dP ~ N^2 relative to baseline 2.5 m/s reference
                        let ratio = (v_mag / 2.5).clamp(0.25, 4.0);
                        *max_flow_m3s *= ratio;
                        *max_pressure_pa *= ratio * ratio;
                        *rpm *= ratio;
                    }
                    _ => {}
                }
            }
        }
        SweepParam::HeatScale => {
            let scale = value.max(0.0);
            for part in &mut proj.parts {
                if let PartRole::Solid {
                    thermal: PartThermalMode::HeatPower { watts },
                    ..
                } = &mut part.role
                {
                    *watts *= scale;
                }
            }
        }
        SweepParam::AmbientTempC => {
            let old_amb = base.domain.ambient_temp_c;
            proj.domain.ambient_temp_c = value;
            proj.domain.radiation_ambient_c = value;
            let faces = [
                &mut proj.domain.boundaries.min_x,
                &mut proj.domain.boundaries.max_x,
                &mut proj.domain.boundaries.min_y,
                &mut proj.domain.boundaries.max_y,
                &mut proj.domain.boundaries.min_z,
                &mut proj.domain.boundaries.max_z,
            ];
            for f in faces {
                if let FaceBoundary::VelocityInlet { temperature_c, .. } = f {
                    if (*temperature_c - old_amb).abs() < 1.0 {
                        *temperature_c = value;
                    }
                }
            }
        }
        SweepParam::ContactResistance => {
            let r_val = value.max(0.0);
            let mut applied = false;
            for part in &mut proj.parts {
                if matches!(
                    part.role,
                    PartRole::Solid {
                        thermal: PartThermalMode::HeatPower { .. },
                        ..
                    }
                ) {
                    part.contact_resistance_k_cm2_w = r_val;
                    applied = true;
                }
            }
            if !applied {
                for part in &mut proj.parts {
                    if matches!(part.role, PartRole::Solid { .. }) {
                        part.contact_resistance_k_cm2_w = r_val;
                        break;
                    }
                }
            }
        }
    }
    proj
}

/// Runs a multi-point parametric study over `values`, returning one `SweepRow` per design point.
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
            engine.step_n(chunk, 6);
            done += chunk;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let sum = engine.summary(&proj);
        rows.push(SweepRow {
            param_value: val,
            max_temp_c: sum.max_temp_c,
            mean_fluid_temp_c: sum.mean_fluid_temp_c,
            thermal_resistance_k_w: sum.thermal_resistance_k_w,
            pressure_drop_pa: sum.pressure_drop_pa,
            radiation_heat_watts: sum.radiation_heat_watts,
            fan_flow_cfm: sum.fan_flow_cfm,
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
    pub max_temp_c: f32,
    pub thermal_resistance_k_w: Option<f32>,
    pub pressure_drop_pa: f32,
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
            engine.step_n(chunk, 6);
            done += chunk;
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let sum = engine.summary(&proj);
        let gci_pct = rows.last().map(|prev| {
            let r = (prev.cell_size_mm / (dx * 1000.0).max(1e-4)).max(1.05);
            let denom = (r * r - 1.0).max(0.25);
            let rel_err =
                (sum.max_temp_c - prev.max_temp_c).abs() / sum.max_temp_c.abs().max(1.0);
            1.25 * rel_err / denom * 100.0
        });
        rows.push(GridStudyRow {
            preset_label: (*label).to_string(),
            dims,
            cell_size_mm: dx * 1000.0,
            max_temp_c: sum.max_temp_c,
            thermal_resistance_k_w: sum.thermal_resistance_k_w,
            pressure_drop_pa: sum.pressure_drop_pa,
            gci_pct,
        });
        on_progress(idx + 1, presets.len());
    }
    rows
}

/// Exports grid-independence study rows as CSV.
pub fn export_grid_study_csv(rows: &[GridStudyRow]) -> String {
    let mut out = String::from(
        "preset,nx,ny,nz,cell_size_mm,max_temp_C,thermal_resistance_K_W,pressure_drop_Pa,gci_pct\n",
    );
    for r in rows {
        let rth = r
            .thermal_resistance_k_w
            .map(|v| format!("{v:.4}"))
            .unwrap_or_default();
        let gci = r.gci_pct.map(|v| format!("{v:.3}")).unwrap_or_default();
        let _ = writeln!(
            out,
            "{},{},{},{},{:.3},{:.3},{},{:.4},{}",
            r.preset_label,
            r.dims[0],
            r.dims[1],
            r.dims[2],
            r.cell_size_mm,
            r.max_temp_c,
            rth,
            r.pressure_drop_pa,
            gci
        );
    }
    out
}

/// Exports multi-probe time-history (`T(t)` for every thermocouple) as CSV.
pub fn export_probe_history_csv(
    project: &Project,
    history: &[crate::checkpoint::ProbeHistoryPoint],
) -> String {
    let mut out = String::from("step,sim_time_s");
    for p in &project.probes {
        let clean = p.name.replace(',', "_");
        let _ = write!(out, ",{clean}_C");
    }
    out.push('\n');
    for pt in history {
        let _ = write!(out, "{},{:.4}", pt.step, pt.sim_time_s);
        for p in &project.probes {
            let val = pt
                .readings
                .iter()
                .find(|(id, _)| *id == p.id)
                .map(|(_, t)| format!("{t:.3}"))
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
        "{} ({}),max_temp_C,mean_fluid_temp_C,thermal_resistance_K_W,pressure_drop_Pa,radiation_W,fan_flow_CFM,verdict\n",
        param.id(),
        param.unit()
    );
    for r in rows {
        let rt = r
            .thermal_resistance_k_w
            .map(|v| format!("{v:.4}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "{:.4},{:.3},{:.3},{},{:.3},{:.3},{:.2},{:?}",
            r.param_value,
            r.max_temp_c,
            r.mean_fluid_temp_c,
            rt,
            r.pressure_drop_pa,
            r.radiation_heat_watts,
            r.fan_flow_cfm,
            r.verdict
        );
    }
    out
}
