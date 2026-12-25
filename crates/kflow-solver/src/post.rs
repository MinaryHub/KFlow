//! Post-processing for pure 3D Fluid Dynamics (CFD):
//! scalar fields, colormaps, RK4 3D streamlines, iso-surfaces, flow KPIs (Re, ΔP, Cd/Cl, CFM, ACH, CO₂, VOF),
//! safety verdicts, and VTK/CSV/OBJ/Markdown export.

use std::fmt::Write as _;

use glam::Vec3;
use kflow_model::{
    display_name, FaceBoundary, FaceId, Language, PartRole, PartShape, PartThermal, Project, ScenarioCategory,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::checkpoint::ProbeHistoryPoint;
use crate::lbm_cpu::{
    integrate_part_aero_6dof, werner_wengle_tau_over_rho, LatticeScaling, MacroFields,
};
use crate::voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_INLET, CELL_MOVING_WALL, CELL_OUTLET, CELL_SOLID,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FieldKind {
    #[default]
    VelocityMag,
    MeanVelocityMag,
    Pressure,
    Vorticity,
    QCriterion,
    TurbulenceRms,
    WallShearStress,
    YPlus,
    TurbulentViscosity,
    AirAge,
    LiquidFraction,
    SpeciesConc,
    TemperatureC,
}

impl FieldKind {
    /// Name used by the command line and the MCP server.
    pub fn id(self) -> &'static str {
        match self {
            Self::VelocityMag => "velocity",
            Self::MeanVelocityMag => "mean_velocity",
            Self::Pressure => "pressure",
            Self::Vorticity => "vorticity",
            Self::QCriterion => "q_criterion",
            Self::TurbulenceRms => "vel_rms",
            Self::WallShearStress => "wss",
            Self::YPlus => "y_plus",
            Self::TurbulentViscosity => "eddy_viscosity",
            Self::AirAge => "air_age",
            Self::LiquidFraction => "liquid_alpha",
            Self::SpeciesConc => "species_ppm",
            Self::TemperatureC => "temperature",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        let id = match id.trim().to_ascii_lowercase().as_str() {
            "nut" => "eddy_viscosity".to_string(),
            "temp" => "temperature".to_string(),
            other => other.to_string(),
        };
        Self::ALL.into_iter().find(|f| f.id() == id)
    }

    /// Field that shows the point of a project at first sight.
    pub fn main_of(project: &Project) -> Self {
        if project.domain.multiphase_vof {
            Self::LiquidFraction
        } else if project.domain.thermal_enabled {
            Self::TemperatureC
        } else if project.domain.species_enabled {
            Self::SpeciesConc
        } else {
            Self::VelocityMag
        }
    }

    /// Colours that suit the field.
    pub fn default_colormap(self) -> ColormapKind {
        match self {
            Self::SpeciesConc | Self::TurbulenceRms | Self::YPlus => ColormapKind::Viridis,
            Self::Pressure => ColormapKind::Coolwarm,
            Self::WallShearStress | Self::TemperatureC => ColormapKind::Inferno,
            _ => ColormapKind::Turbo,
        }
    }

    pub const ALL: [Self; 13] = [
        Self::VelocityMag,
        Self::MeanVelocityMag,
        Self::Pressure,
        Self::Vorticity,
        Self::QCriterion,
        Self::TurbulenceRms,
        Self::WallShearStress,
        Self::YPlus,
        Self::TurbulentViscosity,
        Self::AirAge,
        Self::LiquidFraction,
        Self::SpeciesConc,
        Self::TemperatureC,
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::VelocityMag, true) => "유속 |u| (m/s)",
            (Self::VelocityMag, false) => "Velocity |u| (m/s)",
            (Self::MeanVelocityMag, true) => "평균 유속 |ū| (m/s)",
            (Self::MeanVelocityMag, false) => "Mean Velocity |ū| (m/s)",
            (Self::Pressure, true) => "정압 Δp (Pa)",
            (Self::Pressure, false) => "Gauge Pressure (Pa)",
            (Self::Vorticity, true) => "와도 |ω| (1/s)",
            (Self::Vorticity, false) => "Vorticity |ω| (1/s)",
            (Self::QCriterion, true) => "와류 핵 Q-기준 (1/s²)",
            (Self::QCriterion, false) => "Q-Criterion (1/s²)",
            (Self::TurbulenceRms, true) => "난류 변동 u'_rms (m/s)",
            (Self::TurbulenceRms, false) => "Turbulence u'_rms (m/s)",
            (Self::WallShearStress, true) => "벽면 전단응력 τ_w (Pa)",
            (Self::WallShearStress, false) => "Wall Shear Stress τ_w (Pa)",
            (Self::YPlus, true) => "벽면 무차원 거리 y+",
            (Self::YPlus, false) => "Wall Distance y+",
            (Self::TurbulentViscosity, true) => "난류 점성비 νt/ν",
            (Self::TurbulentViscosity, false) => "Eddy Viscosity νt/ν",
            (Self::AirAge, true) => "공기 연령 τ (s)",
            (Self::AirAge, false) => "Mean Air Age (s)",
            (Self::LiquidFraction, true) => "액체 체적률 α (VOF)",
            (Self::LiquidFraction, false) => "Liquid Fraction α (VOF)",
            (Self::SpeciesConc, true) => "CO₂ / 가스 농도 (ppm)",
            (Self::SpeciesConc, false) => "CO₂ / Species (ppm)",
            (Self::TemperatureC, true) => "온도 T (°C)",
            (Self::TemperatureC, false) => "Temperature T (°C)",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::VelocityMag | Self::MeanVelocityMag | Self::TurbulenceRms => "m/s",
            Self::Pressure | Self::WallShearStress => "Pa",
            Self::Vorticity => "1/s",
            Self::QCriterion => "1/s²",
            Self::YPlus => "y+",
            Self::TurbulentViscosity => "×ν",
            Self::AirAge => "s",
            Self::LiquidFraction => "α",
            Self::SpeciesConc => "ppm",
            Self::TemperatureC => "°C",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ColormapKind {
    #[default]
    Turbo,
    Viridis,
    Coolwarm,
    Inferno,
}

impl ColormapKind {
    pub const ALL: [Self; 4] = [Self::Turbo, Self::Viridis, Self::Coolwarm, Self::Inferno];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Turbo, true) => "표준 유체 (Turbo)",
            (Self::Turbo, false) => "Turbo (CFD)",
            (Self::Viridis, true) => "색각 친화 (Viridis)",
            (Self::Viridis, false) => "Viridis (Colorblind-safe)",
            (Self::Coolwarm, true) => "양방향 압력 (Coolwarm)",
            (Self::Coolwarm, false) => "Coolwarm (Diverging)",
            (Self::Inferno, true) => "고대비 (Inferno)",
            (Self::Inferno, false) => "Inferno (High-Contrast)",
        }
    }

    pub fn sample(self, t: f32) -> [f32; 3] {
        let x = t.clamp(0.0, 1.0);
        let stops: &[[f32; 3]] = match self {
            Self::Turbo => &[
                [0.19, 0.07, 0.23],
                [0.25, 0.42, 0.96],
                [0.12, 0.84, 0.76],
                [0.64, 0.96, 0.24],
                [0.98, 0.62, 0.12],
                [0.72, 0.08, 0.08],
            ],
            Self::Viridis => &[
                [0.267, 0.005, 0.329],
                [0.230, 0.322, 0.546],
                [0.128, 0.567, 0.551],
                [0.369, 0.788, 0.383],
                [0.993, 0.906, 0.144],
            ],
            Self::Coolwarm => &[
                [0.230, 0.299, 0.754],
                [0.554, 0.690, 0.996],
                [0.895, 0.895, 0.895],
                [0.958, 0.602, 0.483],
                [0.706, 0.016, 0.150],
            ],
            Self::Inferno => &[
                [0.05, 0.07, 0.18],
                [0.18, 0.22, 0.56],
                [0.62, 0.16, 0.42],
                [0.91, 0.36, 0.15],
                [0.98, 0.72, 0.16],
                [0.99, 0.96, 0.74],
            ],
        };
        let scaled = x * (stops.len() - 1) as f32;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = scaled - idx as f32;
        let a = stops[idx];
        let b = stops[idx + 1];
        [
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
        ]
    }
}

/// Computes any fluid scalar field over the entire 3D grid along with its `(min, max)` range.
pub fn compute_scalar_field(
    kind: FieldKind,
    grid: &VoxelGrid,
    fields: &MacroFields,
    nu_phys: f32,
) -> (Vec<f32>, f32, f32) {
    compute_scalar_field_full(kind, grid, fields, nu_phys, 1.204)
}

/// Computes any fluid scalar field with explicit physical fluid density `rho_phys` [kg/m³]
/// (used for accurate Wall Shear Stress `τ_w` in Pa across air, water, and oil).
pub fn compute_scalar_field_full(
    kind: FieldKind,
    grid: &VoxelGrid,
    fields: &MacroFields,
    nu_phys: f32,
    rho_phys: f32,
) -> (Vec<f32>, f32, f32) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    let mut out = vec![0.0f32; total];
    let inv_2dx = 0.5 / grid.dx.max(1e-6);

    out.par_chunks_mut(nx)
        .enumerate()
        .with_min_len(16)
        .for_each(|(row, out)| {
            let (iz, iy) = (row / ny, row % ny);
            for (ix, out) in out.iter_mut().enumerate() {
                let idx = row * nx + ix;
                *out = match kind {
                    FieldKind::VelocityMag => {
                        let v = fields.velocity[idx];
                        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
                    }
                    FieldKind::MeanVelocityMag => {
                        let v = fields
                            .mean_velocity
                            .get(idx)
                            .copied()
                            .unwrap_or(fields.velocity[idx]);
                        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
                    }
                    FieldKind::Pressure => fields.pressure_pa[idx],
                    FieldKind::TurbulenceRms => fields.vel_rms.get(idx).copied().unwrap_or(0.0),
                    FieldKind::TurbulentViscosity => {
                        fields.eddy_viscosity[idx] / nu_phys.max(1e-12)
                    }
                    FieldKind::WallShearStress | FieldKind::YPlus => {
                        if grid.cell_type[idx] == CELL_SOLID {
                            0.0
                        } else {
                            let near_wall = (ix > 0
                                && grid.cell_type[grid.idx(ix - 1, iy, iz)] == CELL_SOLID)
                                || (ix + 1 < nx
                                    && grid.cell_type[grid.idx(ix + 1, iy, iz)] == CELL_SOLID)
                                || (iy > 0
                                    && grid.cell_type[grid.idx(ix, iy - 1, iz)] == CELL_SOLID)
                                || (iy + 1 < ny
                                    && grid.cell_type[grid.idx(ix, iy + 1, iz)] == CELL_SOLID)
                                || (iz > 0
                                    && grid.cell_type[grid.idx(ix, iy, iz - 1)] == CELL_SOLID)
                                || (iz + 1 < nz
                                    && grid.cell_type[grid.idx(ix, iy, iz + 1)] == CELL_SOLID);
                            if !near_wall {
                                0.0
                            } else {
                                let v = fields.velocity[idx];
                                let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                                let y_wall =
                                    (grid.solid_sdf_dx[idx].clamp(0.10, 1.0) * grid.dx).max(1e-6);
                                let tau_over_rho = if fields.eddy_viscosity[idx] > 0.0 {
                                    werner_wengle_tau_over_rho(spd, y_wall, nu_phys)
                                } else {
                                    nu_phys.max(1e-12) * spd / y_wall
                                };
                                if kind == FieldKind::WallShearStress {
                                    rho_phys.max(0.1) * tau_over_rho
                                } else {
                                    let u_tau = tau_over_rho.max(0.0).sqrt();
                                    y_wall * u_tau / nu_phys.max(1e-12)
                                }
                            }
                        }
                    }
                    FieldKind::AirAge => fields.air_age_s[idx],
                    FieldKind::LiquidFraction => fields.liquid_alpha[idx],
                    FieldKind::SpeciesConc => fields.species_ppm[idx],
                    FieldKind::TemperatureC => {
                        fields.temperature_c.get(idx).copied().unwrap_or(22.0)
                    }
                    FieldKind::Vorticity | FieldKind::QCriterion => {
                        if grid.cell_type[idx] == CELL_SOLID {
                            0.0
                        } else {
                            let xm = grid.idx(ix.saturating_sub(1), iy, iz);
                            let xp = grid.idx((ix + 1).min(nx - 1), iy, iz);
                            let ym = grid.idx(ix, iy.saturating_sub(1), iz);
                            let yp = grid.idx(ix, (iy + 1).min(ny - 1), iz);
                            let zm = grid.idx(ix, iy, iz.saturating_sub(1));
                            let zp = grid.idx(ix, iy, (iz + 1).min(nz - 1));

                            let dudx = (fields.velocity[xp][0] - fields.velocity[xm][0]) * inv_2dx;
                            let dvdx = (fields.velocity[xp][1] - fields.velocity[xm][1]) * inv_2dx;
                            let dwdx = (fields.velocity[xp][2] - fields.velocity[xm][2]) * inv_2dx;

                            let dudy = (fields.velocity[yp][0] - fields.velocity[ym][0]) * inv_2dx;
                            let dvdy = (fields.velocity[yp][1] - fields.velocity[ym][1]) * inv_2dx;
                            let dwdy = (fields.velocity[yp][2] - fields.velocity[ym][2]) * inv_2dx;

                            let dudz = (fields.velocity[zp][0] - fields.velocity[zm][0]) * inv_2dx;
                            let dvdz = (fields.velocity[zp][1] - fields.velocity[zm][1]) * inv_2dx;
                            let dwdz = (fields.velocity[zp][2] - fields.velocity[zm][2]) * inv_2dx;

                            let wx = dwdy - dvdz;
                            let wy = dudz - dwdx;
                            let wz = dvdx - dudy;
                            if kind == FieldKind::Vorticity {
                                (wx * wx + wy * wy + wz * wz).sqrt()
                            } else {
                                let omega2 = 0.5 * (wx * wx + wy * wy + wz * wz);
                                let s_xy = 0.5 * (dudy + dvdx);
                                let s_xz = 0.5 * (dudz + dwdx);
                                let s_yz = 0.5 * (dwdy + dvdz);
                                let s2 = dudx * dudx
                                    + dvdy * dvdy
                                    + dwdz * dwdz
                                    + 2.0 * (s_xy * s_xy + s_xz * s_xz + s_yz * s_yz);
                                (0.5 * (omega2 - s2)).max(0.0)
                            }
                        }
                    }
                };
            }
        });

    let (mut lo, mut hi) = finite_range(&out, |i| {
        let wall = grid.cell_type[i] == CELL_SOLID || grid.cell_type[i] == CELL_MOVING_WALL;
        // Temperatures inside solid parts belong to the colour range, the outer casing does not
        !wall || (kind == FieldKind::TemperatureC && grid.part_index[i] != u16::MAX)
    });
    if kind == FieldKind::LiquidFraction {
        lo = 0.0;
        hi = 1.0;
    } else {
        if !lo.is_finite() || !hi.is_finite() {
            lo = 0.0;
            hi = 1.0;
        }
        if (hi - lo).abs() < 1e-6 {
            hi = lo + 1.0;
        }
    }
    (out, lo, hi)
}

/// Cells handled per rayon job in whole-grid reductions. Fixed, so that reductions are summed in
/// the same order on every machine.
const REDUCE_CHUNK: usize = 16 * 1024;

/// `(min, max)` of the finite values whose index passes `keep`; `(∞, −∞)` when there are none.
pub fn finite_range(values: &[f32], keep: impl Fn(usize) -> bool + Sync) -> (f32, f32) {
    values
        .par_chunks(REDUCE_CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (i, &v) in chunk.iter().enumerate() {
                if v.is_finite() && keep(c * REDUCE_CHUNK + i) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            (lo, hi)
        })
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointProbe {
    pub position: [f32; 3],
    pub cell_indices: [usize; 3],
    pub is_solid: bool,
    pub velocity: [f32; 3],
    pub speed: f32,
    pub pressure_pa: f32,
    pub air_age_s: f32,
    pub liquid_alpha: f32,
    pub species_ppm: f32,
}

/// Fractional cell-centre coordinates of a world position, clamped to the grid.
fn grid_coords(pos: [f32; 3], grid: &VoxelGrid) -> [f32; 3] {
    std::array::from_fn(|k| {
        ((pos[k] - grid.origin[k]) / grid.dx - 0.5).clamp(0.0, (grid.dims[k] - 1) as f32)
    })
}

pub fn probe_at_point(pos: [f32; 3], grid: &VoxelGrid, fields: &MacroFields) -> PointProbe {
    let [fx, fy, fz] = grid_coords(pos, grid);
    let ix = fx.round() as usize;
    let iy = fy.round() as usize;
    let iz = fz.round() as usize;
    let idx = grid.idx(ix, iy, iz);
    let v = sample_trilinear_vec3(&fields.velocity, grid.dims, fx, fy, fz);
    let p = sample_trilinear_f32(&fields.pressure_pa, grid.dims, fx, fy, fz);
    let age = sample_trilinear_f32(&fields.air_age_s, grid.dims, fx, fy, fz);
    let alpha = sample_trilinear_f32(&fields.liquid_alpha, grid.dims, fx, fy, fz);
    let species = sample_trilinear_f32(&fields.species_ppm, grid.dims, fx, fy, fz);
    PointProbe {
        position: pos,
        cell_indices: [ix, iy, iz],
        is_solid: grid.cell_type[idx] == CELL_SOLID,
        velocity: v,
        speed: (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(),
        pressure_pa: p,
        air_age_s: age,
        liquid_alpha: alpha,
        species_ppm: species,
    }
}

/// Single trilinearly-sampled fluid point along a 3D Line Rake profile (`start -> end`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineRakePoint {
    /// Distance along the rake from `start` [m].
    pub s_m: f32,
    pub pos: [f32; 3],
    pub in_solid: bool,
    pub velocity: [f32; 3],
    pub speed: f32,
    pub mean_speed: f32,
    pub pressure_pa: f32,
    pub vel_rms: f32,
    pub liquid_alpha: f32,
    pub species_ppm: f32,
}

/// Samples a smooth trilinear 1D engineering XY profile along any 3D segment `[start, end]`.
pub fn sample_line_rake(
    start: [f32; 3],
    end: [f32; 3],
    samples: usize,
    grid: &VoxelGrid,
    fields: &MacroFields,
) -> Vec<LineRakePoint> {
    let n = samples.clamp(2, 512);
    let [nx, ny, nz] = grid.dims;
    let p0 = Vec3::from_array(start);
    let p1 = Vec3::from_array(end);
    let total_len = (p1 - p0).length();
    let has_mean = fields.mean_velocity.len() == fields.velocity.len();
    let has_rms = fields.vel_rms.len() == fields.velocity.len();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let p = p0.lerp(p1, t);
        let fx = ((p.x - grid.origin[0]) / grid.dx - 0.5).clamp(0.0, (nx - 1) as f32);
        let fy = ((p.y - grid.origin[1]) / grid.dx - 0.5).clamp(0.0, (ny - 1) as f32);
        let fz = ((p.z - grid.origin[2]) / grid.dx - 0.5).clamp(0.0, (nz - 1) as f32);
        let ix = fx.round() as usize;
        let iy = fy.round() as usize;
        let iz = fz.round() as usize;
        let in_solid = grid.cell_type[grid.idx(ix, iy, iz)] == CELL_SOLID;

        let v = if in_solid {
            [0.0; 3]
        } else {
            sample_trilinear_vec3(&fields.velocity, grid.dims, fx, fy, fz)
        };
        let mv = if in_solid {
            [0.0; 3]
        } else if has_mean {
            sample_trilinear_vec3(&fields.mean_velocity, grid.dims, fx, fy, fz)
        } else {
            v
        };
        let p_pa = if in_solid {
            0.0
        } else {
            sample_trilinear_f32(&fields.pressure_pa, grid.dims, fx, fy, fz)
        };
        let rms = if in_solid || !has_rms {
            0.0
        } else {
            sample_trilinear_f32(&fields.vel_rms, grid.dims, fx, fy, fz)
        };
        let alpha = sample_trilinear_f32(&fields.liquid_alpha, grid.dims, fx, fy, fz);
        let species = sample_trilinear_f32(&fields.species_ppm, grid.dims, fx, fy, fz);

        out.push(LineRakePoint {
            s_m: t * total_len,
            pos: p.to_array(),
            in_solid,
            velocity: v,
            speed: (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(),
            mean_speed: (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt(),
            pressure_pa: p_pa,
            vel_rms: rms,
            liquid_alpha: alpha,
            species_ppm: species,
        });
    }
    out
}

/// Exports a sampled 3D Line Rake profile to CSV for Excel / MATLAB / Python post-processing.
pub fn export_line_rake_csv(points: &[LineRakePoint]) -> String {
    let mut csv = String::from(
        "s_m,x_m,y_m,z_m,in_solid,ux_m_s,uy_m_s,uz_m_s,speed_m_s,mean_speed_m_s,pressure_Pa,vel_rms_m_s,liquid_alpha,species_ppm\n",
    );
    for pt in points {
        let _ = writeln!(
            csv,
            "{:.6},{:.6},{:.6},{:.6},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.4},{:.5},{:.4},{:.2}",
            pt.s_m,
            pt.pos[0],
            pt.pos[1],
            pt.pos[2],
            u8::from(pt.in_solid),
            pt.velocity[0],
            pt.velocity[1],
            pt.velocity[2],
            pt.speed,
            pt.mean_speed,
            pt.pressure_pa,
            pt.vel_rms,
            pt.liquid_alpha,
            pt.species_ppm,
        );
    }
    csv
}

fn sample_trilinear_f32(arr: &[f32], dims: [usize; 3], fx: f32, fy: f32, fz: f32) -> f32 {
    let [nx, ny, nz] = dims;
    let x0 = (fx.floor() as usize).min(nx - 1);
    let y0 = (fy.floor() as usize).min(ny - 1);
    let z0 = (fz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);
    let at = |x: usize, y: usize, z: usize| arr[(z * ny + y) * nx + x];
    let c00 = at(x0, y0, z0) * (1.0 - tx) + at(x1, y0, z0) * tx;
    let c10 = at(x0, y1, z0) * (1.0 - tx) + at(x1, y1, z0) * tx;
    let c01 = at(x0, y0, z1) * (1.0 - tx) + at(x1, y0, z1) * tx;
    let c11 = at(x0, y1, z1) * (1.0 - tx) + at(x1, y1, z1) * tx;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tz) + c1 * tz
}

fn sample_trilinear_vec3(arr: &[[f32; 3]], dims: [usize; 3], fx: f32, fy: f32, fz: f32) -> [f32; 3] {
    let [nx, ny, nz] = dims;
    let x0 = (fx.floor() as usize).min(nx - 1);
    let y0 = (fy.floor() as usize).min(ny - 1);
    let z0 = (fz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);
    let at = |x: usize, y: usize, z: usize| Vec3::from_array(arr[(z * ny + y) * nx + x]);
    let c00 = at(x0, y0, z0).lerp(at(x1, y0, z0), tx);
    let c10 = at(x0, y1, z0).lerp(at(x1, y1, z0), tx);
    let c01 = at(x0, y0, z1).lerp(at(x1, y0, z1), tx);
    let c11 = at(x0, y1, z1).lerp(at(x1, y1, z1), tx);
    let c0 = c00.lerp(c10, ty);
    let c1 = c01.lerp(c11, ty);
    c0.lerp(c1, tz).to_array()
}

#[derive(Clone, Debug)]
pub struct StreamlinePoint {
    pub pos: [f32; 3],
    pub speed: f32,
    /// Accumulated physical advection travel time along this streamline [s].
    pub time_s: f32,
}

#[derive(Clone, Debug)]
pub struct ColoredMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    /// Optional per-vertex UV attributes (e.g. `[arc_progress, speed_norm]` on streamlines).
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn recompute_streamline_time(pts: &mut [StreamlinePoint]) {
    if pts.is_empty() {
        return;
    }
    pts[0].time_s = 0.0;
    for i in 1..pts.len() {
        let p0 = Vec3::from_array(pts[i - 1].pos);
        let p1 = Vec3::from_array(pts[i].pos);
        let seg_len = (p1 - p0).length();
        let avg_spd = (0.5 * (pts[i - 1].speed + pts[i].speed)).max(1e-3);
        pts[i].time_s = pts[i - 1].time_s + seg_len / avg_spd;
    }
}

fn smooth_streamline(pts: Vec<StreamlinePoint>) -> Vec<StreamlinePoint> {
    if pts.len() < 4 {
        return pts;
    }
    // 1. Endpoint-preserving Chaikin subdivision when length is moderate for silky aerodynamics
    let mut cur = if pts.len() <= 150 {
        let mut sub = Vec::with_capacity(pts.len() * 2);
        sub.push(pts[0].clone());
        for w in pts.windows(2) {
            let p0 = Vec3::from_array(w[0].pos);
            let p1 = Vec3::from_array(w[1].pos);
            sub.push(StreamlinePoint {
                pos: p0.lerp(p1, 0.25).to_array(),
                speed: w[0].speed * 0.75 + w[1].speed * 0.25,
                time_s: 0.0,
            });
            sub.push(StreamlinePoint {
                pos: p0.lerp(p1, 0.75).to_array(),
                speed: w[0].speed * 0.25 + w[1].speed * 0.75,
                time_s: 0.0,
            });
        }
        sub.push(pts[pts.len() - 1].clone());
        sub
    } else {
        pts
    };

    // 2. Two gentle endpoint-preserving Laplacian passes remove RK4 micro-kinks around corners
    let n = cur.len();
    let mut next_pos = vec![[0.0f32; 3]; n];
    let mut next_spd = vec![0.0f32; n];
    for _ in 0..2 {
        next_pos[0] = cur[0].pos;
        next_spd[0] = cur[0].speed;
        next_pos[n - 1] = cur[n - 1].pos;
        next_spd[n - 1] = cur[n - 1].speed;
        for i in 1..n - 1 {
            let pm = Vec3::from_array(cur[i - 1].pos);
            let pc = Vec3::from_array(cur[i].pos);
            let pp = Vec3::from_array(cur[i + 1].pos);
            next_pos[i] = (pm * 0.22 + pc * 0.56 + pp * 0.22).to_array();
            next_spd[i] = cur[i - 1].speed * 0.22 + cur[i].speed * 0.56 + cur[i + 1].speed * 0.22;
        }
        for i in 0..n {
            cur[i].pos = next_pos[i];
            cur[i].speed = next_spd[i];
        }
    }
    recompute_streamline_time(&mut cur);
    cur
}

/// Integrates fine 3D streamlines using 4th-order Runge-Kutta (`RK4`) with organic jittered
/// inlet/fan seeding, automatic high-vorticity bidirectional wake/eddy seeding, physical travel
/// time tracking, and Chaikin + Laplacian curve smoothing.
pub fn trace_streamlines(
    grid: &VoxelGrid,
    fields: &MacroFields,
    max_lines: usize,
) -> Vec<Vec<StreamlinePoint>> {
    let target_lines = max_lines.max(4);
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let lo = Vec3::from_array(grid.origin) + Vec3::splat(dx * 0.55);
    let hi = Vec3::new(
        grid.origin[0] + (nx as f32 - 0.55) * dx,
        grid.origin[1] + (ny as f32 - 0.55) * dx,
        grid.origin[2] + (nz as f32 - 0.55) * dx,
    );

    let sample_v = |p: Vec3| -> Option<Vec3> {
        if p.cmplt(lo).any() || p.cmpgt(hi).any() {
            return None;
        }
        let fx = (p.x - grid.origin[0]) / dx - 0.5;
        let fy = (p.y - grid.origin[1]) / dx - 0.5;
        let fz = (p.z - grid.origin[2]) / dx - 0.5;
        let ix = (fx.round() as isize).clamp(0, nx as isize - 1) as usize;
        let iy = (fy.round() as isize).clamp(0, ny as isize - 1) as usize;
        let iz = (fz.round() as isize).clamp(0, nz as isize - 1) as usize;
        if grid.cell_type[grid.idx(ix, iy, iz)] == CELL_SOLID {
            return None;
        }
        Some(Vec3::from_array(sample_trilinear_vec3(
            &fields.velocity,
            grid.dims,
            fx.clamp(0.0, (nx - 1) as f32),
            fy.clamp(0.0, (ny - 1) as f32),
            fz.clamp(0.0, (nz - 1) as f32),
        )))
    };

    // (seed_pos, bidirectional)
    let mut seeds: Vec<(Vec3, bool)> = Vec::with_capacity(target_lines);

    // 1. Primary Inlet & Axial Fan seeds (~72% quota) with organic golden-ratio sub-cell jitter
    let mut inlet_candidates = Vec::new();
    for iz in 1..nz.saturating_sub(1) {
        for iy in 1..ny.saturating_sub(1) {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let ct = grid.cell_type[idx];
                if ct == CELL_INLET || ct == CELL_FAN_DISK {
                    let c = Vec3::from_array(grid.cell_center(ix, iy, iz));
                    let v = Vec3::from_array(grid.prescribed_vel[idx]);
                    let nudge = v.normalize_or_zero() * (dx * 1.05);
                    inlet_candidates.push(((c + nudge).clamp(lo, hi), v.normalize_or_zero()));
                }
            }
        }
    }

    let inlet_quota = ((target_lines as f32) * 0.72).round().max(1.0) as usize;
    if !inlet_candidates.is_empty() {
        let count = inlet_candidates.len().min(inlet_quota);
        // True 2D/3D farthest-point blue-noise sampling guarantees uniform cross-section coverage
        // (avoids 1D array-stride aliasing bands on rectangular inlets and circular fan disks).
        let centroid = inlet_candidates
            .iter()
            .fold(Vec3::ZERO, |acc, (p, _)| acc + *p)
            / (inlet_candidates.len() as f32);
        let first_idx = inlet_candidates
            .iter()
            .enumerate()
            .min_by(|(_, (a, _)), (_, (b, _))| {
                (*a - centroid)
                    .length_squared()
                    .total_cmp(&(*b - centroid).length_squared())
            })
            .map(|(i, _)| i)
            .unwrap_or(0);

        let mut chosen_indices = Vec::with_capacity(count);
        let mut min_d2 = vec![f32::INFINITY; inlet_candidates.len()];
        let mut last = first_idx;
        for step_i in 0..count {
            chosen_indices.push(last);
            let p_last = inlet_candidates[last].0;
            let mut best_idx = 0usize;
            let mut best_d2 = -1.0f32;
            for (ci, (pc, _)) in inlet_candidates.iter().enumerate() {
                let d2 = (*pc - p_last).length_squared();
                if d2 < min_d2[ci] {
                    min_d2[ci] = d2;
                }
                if min_d2[ci] > best_d2 {
                    best_d2 = min_d2[ci];
                    best_idx = ci;
                }
            }
            if step_i + 1 < count {
                last = best_idx;
            }
        }

        for (i, idx) in chosen_indices.into_iter().enumerate() {
            let (base_p, dir) = inlet_candidates[idx];
            // Subtle deterministic golden-ratio transverse jitter keeps ribbons organic
            let j1 = ((i as f32 * 0.618_034).fract() - 0.5) * 0.56 * dx;
            let j2 = ((i as f32 * 0.381_966 + 0.27).fract() - 0.5) * 0.56 * dx;
            let ref_up = if dir.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
            let t1 = if dir.length_squared() > 0.1 {
                dir.cross(ref_up).normalize_or_zero()
            } else {
                Vec3::Y
            };
            let t2 = if dir.length_squared() > 0.1 {
                t1.cross(dir).normalize_or_zero()
            } else {
                Vec3::Z
            };
            let jittered = (base_p + t1 * j1 + t2 * j2).clamp(lo, hi);
            let p = if sample_v(jittered).is_some() {
                jittered
            } else {
                base_p
            };
            seeds.push((p, false));
        }
    }

    // 2. High-vorticity wake & eddy seeds (~28% quota, traced bidirectionally so vortices form sleek loops)
    let wake_quota = target_lines.saturating_sub(seeds.len());
    if wake_quota > 0 && nx >= 4 && ny >= 4 && nz >= 4 {
        let inv2dx = 0.5 / dx.max(1e-6);
        let stride = if nx * ny * nz > 120_000 { 2 } else { 1 };
        let planes: Vec<usize> = (2..nz.saturating_sub(2)).step_by(stride).collect();
        let plane_candidates = |&iz: &usize| {
            let mut found: Vec<(f32, Vec3)> = Vec::new();
            for iy in (2..ny.saturating_sub(2)).step_by(stride) {
                for ix in (2..nx.saturating_sub(2)).step_by(stride) {
                    let idx = grid.idx(ix, iy, iz);
                    if grid.cell_type[idx] == CELL_SOLID {
                        continue;
                    }
                    let vc = fields.velocity[idx];
                    let spd2 = vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2];
                    if spd2 < 1e-5 {
                        continue;
                    }
                    let vxp = fields.velocity[grid.idx(ix + 1, iy, iz)];
                    let vxm = fields.velocity[grid.idx(ix - 1, iy, iz)];
                    let vyp = fields.velocity[grid.idx(ix, iy + 1, iz)];
                    let vym = fields.velocity[grid.idx(ix, iy - 1, iz)];
                    let vzp = fields.velocity[grid.idx(ix, iy, iz + 1)];
                    let vzm = fields.velocity[grid.idx(ix, iy, iz - 1)];
                    let wx = (vyp[2] - vym[2] - (vzp[1] - vzm[1])) * inv2dx;
                    let wy = (vzp[0] - vzm[0] - (vxp[2] - vxm[2])) * inv2dx;
                    let wz = (vxp[1] - vxm[1] - (vyp[0] - vym[0])) * inv2dx;
                    let omega = (wx * wx + wy * wy + wz * wz).sqrt();
                    if omega > 1e-3 {
                        found.push((omega, Vec3::from_array(grid.cell_center(ix, iy, iz))));
                    }
                }
            }
            found
        };
        let mut vort_candidates: Vec<(f32, Vec3)> = planes
            .par_iter()
            .map(plane_candidates)
            .collect::<Vec<_>>()
            .concat();
        vort_candidates.par_sort_by(|a, b| b.0.total_cmp(&a.0));
        let min_sep2 = (dx * 2.5).powi(2);
        let mut wake_added = 0usize;
        let mut wake_pts: Vec<Vec3> = Vec::with_capacity(wake_quota);
        for (_, p) in vort_candidates {
            if wake_added >= wake_quota {
                break;
            }
            if wake_pts.iter().all(|q| (*q - p).length_squared() >= min_sep2) {
                wake_pts.push(p);
                seeds.push((p, true));
                wake_added += 1;
            }
        }
    }

    // 3. Fallback active interior seeds (e.g., closed dam-break tank or buoyancy-driven domains without inlets)
    if seeds.len() < target_lines / 2 {
        let mut active_candidates: Vec<(f32, Vec3)> = Vec::new();
        let s2 = ((nx.max(ny).max(nz)) / 8).max(2);
        for iz in (2..nz.saturating_sub(2)).step_by(s2) {
            for iy in (2..ny.saturating_sub(2)).step_by(s2) {
                for ix in (2..nx.saturating_sub(2)).step_by(s2) {
                    let idx = grid.idx(ix, iy, iz);
                    if grid.cell_type[idx] == CELL_SOLID {
                        continue;
                    }
                    let v = fields.velocity[idx];
                    let spd2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if spd2 > 1e-6 {
                        active_candidates.push((spd2, Vec3::from_array(grid.cell_center(ix, iy, iz))));
                    }
                }
            }
        }
        active_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let min_sep2 = (dx * 2.4).powi(2);
        for (_, p) in active_candidates {
            if seeds.len() >= target_lines {
                break;
            }
            if seeds.iter().all(|(q, _)| (*q - p).length_squared() >= min_sep2) {
                seeds.push((p, true));
            }
        }
    }

    let max_steps = (nx + ny + nz) * 4;
    let step_len = dx * 0.36;

    let integrate_one_dir = |start: Vec3, sign: f32, limit: usize| -> Vec<StreamlinePoint> {
        let mut pts = Vec::with_capacity(limit.min(128));
        let mut p = start;
        for _ in 0..limit {
            let Some(v1) = sample_v(p) else { break };
            let sp = v1.length();
            if sp < 1e-4 {
                break;
            }
            pts.push(StreamlinePoint {
                pos: p.to_array(),
                speed: sp,
                time_s: 0.0,
            });

            let d1 = (v1 / sp) * sign;
            let Some(v2) = sample_v(p + d1 * (0.5 * step_len)) else {
                break;
            };
            let d2 = v2.normalize_or_zero() * sign;
            let Some(v3) = sample_v(p + d2 * (0.5 * step_len)) else {
                break;
            };
            let d3 = v3.normalize_or_zero() * sign;
            let Some(v4) = sample_v(p + d3 * step_len) else {
                break;
            };
            let d4 = v4.normalize_or_zero() * sign;
            let dir = (d1 + 2.0 * d2 + 2.0 * d3 + d4) * (1.0 / 6.0);
            if dir.length_squared() < 1e-6 {
                break;
            }
            p += dir.normalize() * step_len;
        }
        pts
    };

    let trace = |(seed, bidirectional): (Vec3, bool)| {
        let raw = if bidirectional {
            let half = (max_steps / 2).max(24);
            let mut back = integrate_one_dir(seed, -1.0, half);
            let fwd = integrate_one_dir(seed, 1.0, half);
            if back.len() > 1 {
                back.reverse();
                // Avoid duplicating the shared seed point
                if !fwd.is_empty() {
                    back.pop();
                }
                back.extend(fwd);
                back
            } else {
                fwd
            }
        } else {
            integrate_one_dir(seed, 1.0, max_steps)
        };

        (raw.len() >= 5).then(|| smooth_streamline(raw))
    };
    seeds.into_par_iter().filter_map(trace).collect()
}

/// Converts 3D streamlines into sleek 8-sided parallel-transport fluid filaments with tapered
/// needle tips, speed-modulated girth, and `[arc_progress, speed_norm]` UVs for GPU flow-wave shading.
pub fn streamlines_to_tube_mesh(
    lines: &[Vec<StreamlinePoint>],
    radius: f32,
    val_min: f32,
    val_max: f32,
    cmap: ColormapKind,
) -> ColoredMesh {
    const SIDES: usize = 8;
    let denom = (val_max - val_min).abs().max(1e-6);
    let circle: [(f32, f32); SIDES] = std::array::from_fn(|s| {
        let ang = (s as f32) * std::f32::consts::TAU / (SIDES as f32);
        (ang.cos(), ang.sin())
    });

    let tube = |line: &Vec<StreamlinePoint>| {
        let n = line.len() * SIDES;
        let mut mesh = ColoredMesh {
            positions: Vec::with_capacity(n),
            normals: Vec::with_capacity(n),
            colors: Vec::with_capacity(n),
            uvs: Vec::with_capacity(n),
            indices: Vec::with_capacity(n * 6),
        };
        if line.len() < 2 {
            return mesh;
        }
        let mut arc = Vec::with_capacity(line.len());
        arc.push(0.0f32);
        for i in 1..line.len() {
            let d = (Vec3::from_array(line[i].pos) - Vec3::from_array(line[i - 1].pos)).length();
            arc.push(arc[i - 1] + d);
        }
        let total_len = arc.last().copied().unwrap_or(1.0).max(1e-6);

        let mut prev_up = Vec3::Z;

        for (i, pt) in line.iter().enumerate() {
            let p = Vec3::from_array(pt.pos);
            let tangent = if i == 0 {
                (Vec3::from_array(line[1].pos) - p).normalize_or_zero()
            } else if i + 1 < line.len() {
                (Vec3::from_array(line[i + 1].pos) - Vec3::from_array(line[i - 1].pos))
                    .normalize_or_zero()
            } else {
                (p - Vec3::from_array(line[i - 1].pos)).normalize_or_zero()
            };
            if tangent.abs_diff_eq(Vec3::ZERO, 1e-6) {
                continue;
            }
            // Parallel-transport frame prevents sudden twisting around tight vortex bends
            let mut up = prev_up - tangent * prev_up.dot(tangent);
            if up.length_squared() < 1e-4 {
                let fallback = if tangent.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
                up = fallback - tangent * fallback.dot(tangent);
            }
            up = up.normalize_or_zero();
            let right = tangent.cross(up).normalize_or_zero();
            up = right.cross(tangent).normalize_or_zero();
            prev_up = up;

            let u = (arc[i] / total_len).clamp(0.0, 1.0);
            let t = ((pt.speed - val_min) / denom).clamp(0.0, 1.0);
            let rgb = cmap.sample(t);

            // Delicate needle taper at inlet start & downstream tail + subtle speed-girth modulation
            let head_taper = smoothstep_f32(0.0, 0.075, u);
            let tail_taper = smoothstep_f32(0.0, 0.12, 1.0 - u);
            let taper = 0.22 + 0.78 * (head_taper * tail_taper);
            let speed_mod = 0.78 + 0.38 * t;
            let local_r = radius * taper * speed_mod;

            for (cos, sin) in circle {
                let n = right * cos + up * sin;
                mesh.positions.push((p + n * local_r).to_array());
                mesh.normals.push(n.to_array());
                mesh.colors.push([rgb[0], rgb[1], rgb[2], 0.94]);
                mesh.uvs.push([u, t]);
            }
        }

        let rings = mesh.positions.len() as u32 / (SIDES as u32);
        for r in 0..rings.saturating_sub(1) {
            let r0 = r * (SIDES as u32);
            let r1 = r0 + (SIDES as u32);
            for s in 0..(SIDES as u32) {
                let sn = (s + 1) % (SIDES as u32);
                mesh.indices.extend_from_slice(&[r0 + s, r1 + s, r1 + sn]);
                mesh.indices.extend_from_slice(&[r0 + s, r1 + sn, r0 + sn]);
            }
        }
        mesh
    };
    let tubes: Vec<ColoredMesh> = lines.par_iter().map(tube).collect();

    let n: usize = tubes.iter().map(|t| t.positions.len()).sum();
    let mut mesh = ColoredMesh {
        positions: Vec::with_capacity(n),
        normals: Vec::with_capacity(n),
        colors: Vec::with_capacity(n),
        uvs: Vec::with_capacity(n),
        indices: Vec::with_capacity(tubes.iter().map(|t| t.indices.len()).sum()),
    };
    for t in &tubes {
        let base = mesh.positions.len() as u32;
        mesh.positions.extend_from_slice(&t.positions);
        mesh.normals.extend_from_slice(&t.normals);
        mesh.colors.extend_from_slice(&t.colors);
        mesh.uvs.extend_from_slice(&t.uvs);
        mesh.indices.extend(t.indices.iter().map(|i| base + i));
    }
    mesh
}

/// Extracts a continuous sub-voxel Surface Nets iso-surface mesh with volume-preserving Taubin
/// fairing and smooth area-weighted vertex normals for `scalar >= threshold` in fluid cells.
pub fn extract_isosurface_mesh(
    scalar: &[f32],
    grid: &VoxelGrid,
    threshold: f32,
    rgba: [f32; 4],
) -> ColoredMesh {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    if nx < 3 || ny < 3 || nz < 3 {
        return ColoredMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        };
    }

    let sample_val = |ix: usize, iy: usize, iz: usize| -> f32 {
        let i = grid.idx(ix, iy, iz);
        if grid.cell_type[i] == CELL_SOLID {
            // Treat solid wall/obstacle boundaries slightly below threshold so the iso-surface
            // closes cleanly against tank walls without shrinking away.
            threshold - 0.55
        } else {
            scalar[i]
        }
    };

    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7), // X
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7), // Y
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7), // Z
    ];

    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let cube_idx = |cx: usize, cy: usize, cz: usize| -> usize { (cz * cy_n + cy) * cx_n + cx };
    // Most of the grid lies entirely on one side of the surface: classify every node once.
    let mut above = vec![false; nx * ny * nz];
    above
        .par_iter_mut()
        .enumerate()
        .with_min_len(REDUCE_CHUNK)
        .for_each(|(i, a)| *a = grid.cell_type[i] != CELL_SOLID && scalar[i] >= threshold);
    let above = &above;

    // 1. Place one sub-voxel dual vertex inside every 2x2x2 cube containing an iso-crossing.
    //    Every z-layer numbers its own vertices; the offsets are applied afterwards.
    let layer_vertices = |(cz, layer): (usize, &mut [u32])| {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut pin_mask: Vec<u8> = Vec::new();
        for cy in 0..cy_n {
            let rows = [
                grid.idx(0, cy, cz),
                grid.idx(0, cy + 1, cz),
                grid.idx(0, cy, cz + 1),
                grid.idx(0, cy + 1, cz + 1),
            ]
            .map(|r| &above[r..r + nx]);
            for cx in 0..cx_n {
                let first = rows[0][cx];
                if rows.iter().all(|r| r[cx] == first && r[cx + 1] == first) {
                    continue;
                }
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                let mut touches_solid = false;
                for c in 0..8 {
                    let ox = c & 1;
                    let oy = (c >> 1) & 1;
                    let oz = (c >> 2) & 1;
                    let ix = cx + ox;
                    let iy = cy + oy;
                    let iz = cz + oz;
                    if grid.cell_type[grid.idx(ix, iy, iz)] == CELL_SOLID {
                        touches_solid = true;
                    }
                    let v = sample_val(ix, iy, iz);
                    vals[c] = v;
                    if v >= threshold {
                        mask |= 1 << c;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }

                let mut sum = Vec3::ZERO;
                let mut cross_n = 0u32;
                for &(a, b) in &EDGES {
                    let in_a = (mask & (1 << a)) != 0;
                    let in_b = (mask & (1 << b)) != 0;
                    if in_a == in_b {
                        continue;
                    }
                    let va = vals[a];
                    let vb = vals[b];
                    let denom = vb - va;
                    let t = if denom.abs() > 1e-6 {
                        ((threshold - va) / denom).clamp(0.05, 0.95)
                    } else {
                        0.5
                    };
                    let pa = Vec3::new(
                        (cx + (a & 1)) as f32 + 0.5,
                        (cy + ((a >> 1) & 1)) as f32 + 0.5,
                        (cz + ((a >> 2) & 1)) as f32 + 0.5,
                    );
                    let pb = Vec3::new(
                        (cx + (b & 1)) as f32 + 0.5,
                        (cy + ((b >> 1) & 1)) as f32 + 0.5,
                        (cz + ((b >> 2) & 1)) as f32 + 0.5,
                    );
                    sum += pa.lerp(pb, t);
                    cross_n += 1;
                }
                if cross_n == 0 {
                    continue;
                }
                let avg = sum / (cross_n as f32);
                let world_p = [
                    grid.origin[0] + avg.x * dx,
                    grid.origin[1] + avg.y * dx,
                    grid.origin[2] + avg.z * dx,
                ];
                let id = positions.len() as u32;
                positions.push(world_p);

                // Pin wall-hugging vertices along wall axes so liquid stays flush with glass tank walls
                let mut pm = 0u8;
                if cx == 0 || cx + 1 == cx_n {
                    pm |= 1;
                }
                if cy == 0 || cy + 1 == cy_n {
                    pm |= 2;
                }
                if cz == 0 || cz + 1 == cz_n {
                    pm |= 4;
                }
                if touches_solid {
                    pm |= 8;
                }
                pin_mask.push(pm);
                layer[cy * cx_n + cx] = id;
            }
        }
        (positions, pin_mask)
    };
    let mut cube_vert = vec![u32::MAX; cx_n * cy_n * cz_n];
    let layers: Vec<(Vec<[f32; 3]>, Vec<u8>)> = cube_vert
        .par_chunks_mut(cx_n * cy_n)
        .enumerate()
        .map(layer_vertices)
        .collect();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut pin_mask: Vec<u8> = Vec::new();
    let mut layer_base = Vec::with_capacity(cz_n);
    for (pos, pin) in &layers {
        layer_base.push(positions.len() as u32);
        positions.extend_from_slice(pos);
        pin_mask.extend_from_slice(pin);
    }
    let vert = |cx: usize, cy: usize, cz: usize| -> u32 {
        match cube_vert[cube_idx(cx, cy, cz)] {
            u32::MAX => u32::MAX,
            local => layer_base[cz] + local,
        }
    };

    // 2. Emit outward-oriented dual quads for every sign-changing grid edge
    let emit_quad = |indices: &mut Vec<u32>, [v0, v1, v2, v3]: [u32; 4], flip: bool| {
        if v0 == u32::MAX || v1 == u32::MAX || v2 == u32::MAX || v3 == u32::MAX {
            return;
        }
        if !flip {
            indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        } else {
            indices.extend_from_slice(&[v0, v3, v2, v0, v2, v1]);
        }
    };

    // X-edges: (x, y, z) -> (x+1, y, z)
    let edges_x = (1..nz - 1).into_par_iter().map(|z| {
        let mut indices = Vec::new();
        for y in 1..ny - 1 {
            for x in 0..nx - 1 {
                let i = grid.idx(x, y, z);
                let in0 = above[i];
                if in0 != above[i + 1] {
                    let quad = [
                        vert(x, y - 1, z - 1),
                        vert(x, y, z - 1),
                        vert(x, y, z),
                        vert(x, y - 1, z),
                    ];
                    emit_quad(&mut indices, quad, !in0);
                }
            }
        }
        indices
    });

    // Y-edges: (x, y, z) -> (x, y+1, z)
    let edges_y = (1..nz - 1).into_par_iter().map(|z| {
        let mut indices = Vec::new();
        for y in 0..ny - 1 {
            for x in 1..nx - 1 {
                let i = grid.idx(x, y, z);
                let in0 = above[i];
                if in0 != above[i + nx] {
                    let quad = [
                        vert(x - 1, y, z - 1),
                        vert(x - 1, y, z),
                        vert(x, y, z),
                        vert(x, y, z - 1),
                    ];
                    emit_quad(&mut indices, quad, !in0);
                }
            }
        }
        indices
    });

    // Z-edges: (x, y, z) -> (x, y, z+1)
    let edges_z = (0..nz - 1).into_par_iter().map(|z| {
        let mut indices = Vec::new();
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let i = grid.idx(x, y, z);
                let in0 = above[i];
                if in0 != above[i + nx * ny] {
                    let quad = [
                        vert(x - 1, y - 1, z),
                        vert(x, y - 1, z),
                        vert(x, y, z),
                        vert(x - 1, y, z),
                    ];
                    emit_quad(&mut indices, quad, !in0);
                }
            }
        }
        indices
    });

    let indices = edges_x
        .chain(edges_y)
        .chain(edges_z)
        .collect::<Vec<Vec<u32>>>()
        .concat();

    let vcount = positions.len();
    if vcount > 0 && !indices.is_empty() {
        // Vertex adjacency in compressed rows: every triangle corner contributes two neighbours
        // at most, duplicates are dropped on insertion.
        let mut row = vec![0u32; vcount + 1];
        for &i in &indices {
            row[i as usize + 1] += 2;
        }
        for i in 0..vcount {
            row[i + 1] += row[i];
        }
        let mut nbrs = vec![0u32; row[vcount] as usize];
        let mut degree = vec![0u32; vcount];
        let mut link = |a: u32, b: u32| {
            let (start, n) = (row[a as usize] as usize, &mut degree[a as usize]);
            let end = start + *n as usize;
            if !nbrs[start..end].contains(&b) {
                nbrs[end] = b;
                *n += 1;
            }
        };
        for tri in indices.chunks_exact(3) {
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                link(u, v);
                link(v, u);
            }
        }

        // 3 gentle passes of Taubin volume-preserving fairing for liquid-smooth free surfaces
        let mut scratch = positions.clone();
        for _ in 0..3 {
            for &factor in &[0.38f32, -0.40f32] {
                let smooth = |(i, out): (usize, &mut [f32; 3])| {
                    let start = row[i] as usize;
                    let nbrs = &nbrs[start..start + degree[i] as usize];
                    if nbrs.is_empty() {
                        *out = positions[i];
                        return;
                    }
                    let mut avg = Vec3::ZERO;
                    for &nb in nbrs {
                        avg += Vec3::from_array(positions[nb as usize]);
                    }
                    avg /= nbrs.len() as f32;
                    let cur = Vec3::from_array(positions[i]);
                    let mask = pin_mask[i];
                    // Dampen smoothing slightly near solid obstacles while allowing free-surface ripples to fair smoothly
                    let eff = if (mask & 8) != 0 { factor * 0.45 } else { factor };
                    let mut moved = cur + (avg - cur) * eff;
                    if (mask & 1) != 0 {
                        moved.x = cur.x;
                    }
                    if (mask & 2) != 0 {
                        moved.y = cur.y;
                    }
                    if (mask & 4) != 0 {
                        moved.z = cur.z;
                    }
                    *out = moved.to_array();
                };
                scratch
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(2048)
                    .for_each(smooth);
                std::mem::swap(&mut positions, &mut scratch);
            }
        }
    }

    // Recompute smooth area-weighted per-vertex normals
    let mut acc_normals = vec![Vec3::ZERO; vcount];
    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let pa = Vec3::from_array(positions[ia]);
        let pb = Vec3::from_array(positions[ib]);
        let pc = Vec3::from_array(positions[ic]);
        let fnrm = (pb - pa).cross(pc - pa);
        acc_normals[ia] += fnrm;
        acc_normals[ib] += fnrm;
        acc_normals[ic] += fnrm;
    }
    let normals: Vec<[f32; 3]> = acc_normals
        .into_iter()
        .map(|n| {
            if n.length_squared() > 1e-12 {
                n.normalize().to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    ColoredMesh {
        positions,
        normals,
        colors: vec![rgba; vcount],
        uvs: vec![[0.0, 0.0]; vcount],
        indices,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyVerdict {
    Safe,
    Caution,
    Critical,
}

impl SafetyVerdict {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Safe, true) => "양호 · 경고 없음",
            (Self::Safe, false) => "OPTIMAL · Healthy Flow",
            (Self::Caution, true) => "주의 · 차압/정체 검토",
            (Self::Caution, false) => "CAUTION · High ΔP / Stagnation",
            (Self::Critical, true) => "경고 · 심각한 정체/오염",
            (Self::Critical, false) => "CRITICAL · Severe Stagnation / IAQ",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartFlowSummary {
    pub part_id: u64,
    pub name: String,
    pub wetted_area_m2: f32,
    pub mean_pressure_pa: f32,
    pub peak_pressure_pa: f32,
    pub force_n: [f32; 3],
    /// 6-DOF aerodynamic/hydrodynamic torque `[Mx, My, Mz]` [N·m] about the part's geometric center.
    #[serde(default)]
    pub moment_nm: [f32; 3],
    /// Surface pressure-weighted Center of Pressure `[x, y, z]` [m].
    #[serde(default)]
    pub center_of_pressure: [f32; 3],
    /// Peak temperature `[°C]` inside/on this solid part (active when `thermal_enabled`).
    #[serde(default)]
    pub max_temp_c: f32,
    /// Mean temperature `[°C]` inside this solid part (active when `thermal_enabled`).
    #[serde(default)]
    pub mean_temp_c: f32,
    /// Configured thermal heat dissipation `[W]` (`0.0` if passive/isothermal).
    #[serde(default)]
    pub power_watts: f32,
    /// Junction-to-ambient thermal resistance `R_th = (T_max - T_amb) / P` `[°C/W]` (`0.0` if `power_watts == 0`).
    #[serde(default)]
    pub thermal_resistance_c_w: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OutletFlowSplit {
    pub label: String,
    pub flow_m3s: f32,
    pub flow_cmh: f32,
    pub flow_lpm: f32,
    pub mass_flow_kg_s: f32,
    pub share_pct: f32,
    pub mean_pressure_pa: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineeringSignOff {
    pub grade: String,
    pub passed_checks: usize,
    pub total_checks: usize,
    pub checks_ko: Vec<(bool, String)>,
    pub checks_en: Vec<(bool, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BottleneckKind {
    PressureLossCore,
    RecirculationVortex,
    DeadZonePocket,
    ThermalHotspot,
}

impl BottleneckKind {
    pub fn badge(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::PressureLossCore, true) => "🔴 차압 병목",
            (Self::PressureLossCore, false) => "🔴 ΔP Choke",
            (Self::RecirculationVortex, true) => "🔶 박리 와류",
            (Self::RecirculationVortex, false) => "🔶 Wake Vortex",
            (Self::DeadZonePocket, true) => "🔶 정체 사각지대",
            (Self::DeadZonePocket, false) => "🔶 Dead-Zone",
            (Self::ThermalHotspot, true) => "🔴 과열 집중점",
            (Self::ThermalHotspot, false) => "🔴 Thermal Hotspot",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BottleneckPin {
    pub position: [f32; 3],
    pub kind: BottleneckKind,
    /// Normalized severity `[0, 100]`%.
    pub severity_pct: f32,
    pub title_ko: String,
    pub title_en: String,
    pub fix_ko: String,
    pub fix_en: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeReading {
    pub id: u64,
    pub name: String,
    pub position: [f32; 3],
    pub probe: PointProbe,
    /// Dominant vortex-shedding / pulsation frequency `[Hz]` from Hann-windowed DFT (`0.0` if steady / `< 8` samples).
    #[serde(default)]
    pub dominant_freq_hz: f32,
    /// Dimensionless Strouhal number `St = f · L_char / U_ref`.
    #[serde(default)]
    pub strouhal_number: f32,
    /// RMS velocity fluctuation amplitude `[m/s]` over the stationary analysis window.
    #[serde(default)]
    pub amplitude_rms: f32,
    /// 95% statistical confidence interval half-width `±1.96 σ / √N` `[m/s]`.
    #[serde(default)]
    pub ci95_half_width: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationSummary {
    pub steps: u64,
    pub sim_time_s: f32,
    /// How many times the fastest flow has crossed the longest side of the domain so far.
    #[serde(default)]
    pub flow_throughs: f32,
    /// The start-up transient is over: the flow is steady or, if it keeps fluctuating, has crossed
    /// the domain often enough for averages. Until then the numbers still change.
    #[serde(default)]
    pub settled: bool,
    pub converged: bool,
    pub backend_name: String,
    /// Active discretization & precision tier (`D3Q19 RR-LBM · FP16S` or `D3Q27 Cumulant · FP32`).
    #[serde(default)]
    pub precision_tier_label: String,
    pub grid_dims: [usize; 3],
    pub cell_size_mm: f32,
    pub max_velocity_m_s: f32,
    pub mean_velocity_m_s: f32,
    pub max_pressure_pa: f32,
    pub min_pressure_pa: f32,
    /// Inlet mass flow rate [kg/s]
    pub inlet_mass_flow_kg_s: f32,
    /// Outlet mass flow rate [kg/s]
    pub outlet_mass_flow_kg_s: f32,
    /// Relative mass conservation discrepancy `|m_in - m_out| / max(m_in, m_out) * 100` [%]
    pub mass_balance_err_pct: f32,
    /// Operating volumetric airflow through rotating axial fan disks or MRF rotors [CFM]
    pub fan_flow_cfm: f32,
    /// Total reaction shaft torque `[N·m]` on real 3D CAD blades inside `PartRole::RotatingZoneMrf`.
    #[serde(default)]
    pub mrf_torque_nm: f32,
    /// Total mechanical shaft power `P = |T · ω|` `[W]` on real 3D CAD blades inside `PartRole::RotatingZoneMrf`.
    #[serde(default)]
    pub mrf_shaft_power_w: f32,
    /// Total VOF liquid volume [L] (`sum(alpha * dx³) * 1000`)
    pub liquid_volume_liters: f32,
    /// Peak passive scalar species / CO₂ concentration in fluid [ppm]
    pub peak_species_ppm: f32,
    /// Volume-averaged passive scalar species / CO₂ concentration in fluid [ppm]
    pub mean_species_ppm: f32,
    pub reynolds_number: f32,
    pub pressure_drop_pa: f32,
    pub aero_force_n: [f32; 3],
    /// Force along the inflow [N].
    #[serde(default)]
    pub drag_force_n: f32,
    /// Upward force across the inflow [N] (along X when the air comes from above or below).
    #[serde(default)]
    pub lift_force_n: f32,
    /// Direction of the inflow; `+X` when nothing is blown in.
    #[serde(default)]
    pub inflow_dir: [f32; 3],
    /// Dynamic pressure times `projected_area_m2` [N]: the force that `Cd = 1` stands for.
    #[serde(default)]
    pub reference_force_n: f32,
    pub drag_coeff_cd: f32,
    pub lift_coeff_cl: f32,
    /// Exact projected frontal area `A_ref` [m²] used for `Cd` / `Cl`.
    #[serde(default)]
    pub projected_area_m2: f32,
    /// Piping / valve flow factor `Kv` [m³/h at 1 bar ΔP].
    #[serde(default)]
    pub flow_coeff_kv: f32,
    /// Piping / valve flow coefficient `Cv` [US GPM at 1 psi ΔP].
    #[serde(default)]
    pub flow_coeff_cv: f32,
    /// Indoor ventilation: Air Changes per Hour [1/h]
    pub air_changes_per_hour: f32,
    /// Mean Age of Air [s]
    pub mean_air_age_s: f32,
    /// Fraction of fluid volume with near-stagnant flow [%]
    pub dead_zone_pct: f32,
    /// Mean near-wall dimensionless distance `y+` across solid obstacle & wall cells
    pub mean_y_plus: f32,
    /// Peak wall shear stress `τ_w` [Pa] on solid obstacle & wall surfaces
    pub max_wss_pa: f32,
    /// Number of time-averaging samples accumulated in `mean_velocity` / `vel_rms`
    pub avg_samples: u32,
    /// Overall numerical reliability score `[0, 100]`% combining convergence, mass balance & grid quality
    pub confidence_pct: f32,
    /// Plain-language grid & wall-resolution rating (Korean / English)
    pub grid_quality_ko: String,
    pub grid_quality_en: String,
    /// Peak & fluid-mean temperature [°C] (active when `thermal_enabled`)
    pub max_temp_c: f32,
    pub mean_temp_c: f32,
    pub overall_verdict: SafetyVerdict,
    pub headline_ko: String,
    pub headline_en: String,
    pub advice_ko: Vec<String>,
    pub advice_en: Vec<String>,
    pub part_summaries: Vec<PartFlowSummary>,
    pub probe_readings: Vec<ProbeReading>,
    /// Multi-outlet / multi-port flow distribution table.
    #[serde(default)]
    pub outlet_splits: Vec<OutletFlowSplit>,
    /// Automated contract-grade Engineering QA Sign-Off checklist.
    #[serde(default)]
    pub sign_off: EngineeringSignOff,
    /// Top-3 3D diagnostic bottleneck pins (`(x, y, z)` + actionable fix).
    #[serde(default)]
    pub bottlenecks: Vec<BottleneckPin>,
}

/// Translates physical flow speed `[m/s]` into intuitive real-world units (`km/h` + analogy).
pub fn speed_realworld_hint(m_s: f32, ko: bool) -> String {
    let kmh = m_s * 3.6;
    if ko {
        let ref_txt = if m_s < 0.25 {
            "거의 정지 (실내 미풍 미만)"
        } else if m_s < 1.5 {
            "산들바람 수준"
        } else if m_s < 4.5 {
            "선풍기 약~강풍"
        } else if m_s < 10.0 {
            "강풍 / 자전거 주행"
        } else if m_s < 22.0 {
            "시내~국도 주행풍"
        } else {
            "고속도로 / 강풍 터널"
        };
        format!("{kmh:.1} km/h · {ref_txt}")
    } else {
        let ref_txt = if m_s < 0.25 {
            "Near-still air"
        } else if m_s < 1.5 {
            "Gentle breeze"
        } else if m_s < 4.5 {
            "Desk fan breeze"
        } else if m_s < 10.0 {
            "Cycling headwind"
        } else if m_s < 22.0 {
            "City / suburban drive"
        } else {
            "Highway / wind-tunnel"
        };
        format!("{kmh:.1} km/h · {ref_txt}")
    }
}

/// Translates aerodynamic drag coefficient `Cd` into everyday vehicle/shape benchmarks.
pub fn cd_realworld_hint(cd: f32, ko: bool) -> &'static str {
    if ko {
        if cd < 0.25 {
            "초유선형 (전기차·스포츠카 수준)"
        } else if cd < 0.38 {
            "우수 유선형 (승용 세단 수준)"
        } else if cd < 0.55 {
            "보통 (SUV·구형 차량 수준)"
        } else if cd < 0.90 {
            "항력 높음 (원기둥·박스형 수준)"
        } else {
            "매우 높은 항력 (평판·트럭 전면 수준)"
        }
    } else if cd < 0.25 {
        "Ultra-streamlined (EV / sports car)"
    } else if cd < 0.38 {
        "Streamlined (modern sedan)"
    } else if cd < 0.55 {
        "Moderate drag (SUV / crossover)"
    } else if cd < 0.90 {
        "High drag (bluff / boxy body)"
    } else {
        "Very high drag (flat plate / truck front)"
    }
}

/// Whole-grid sums and extrema behind [`summarize_simulation`].
struct CellTotals {
    max_vel: f32,
    sum_vel: f64,
    min_p: f32,
    max_p: f32,
    sum_age: f64,
    sum_alpha: f64,
    sum_species: f64,
    peak_species: f32,
    sum_temp: f64,
    max_temp: f32,
    fl_count: usize,
    sum_inlet_p: f64,
    sum_inlet_spd: f64,
    sum_inlet_vel: [f64; 3],
    cnt_inlet: usize,
    sum_outlet_p: f64,
    cnt_outlet: usize,
    inlet_vol_flow: f64,
    open_inflow_vol: f64,
    outlet_vol_flow: f64,
    /// Outflow through the domain faces `[MinX, MaxX, MinY, MaxY, MinZ, MaxZ]`.
    face_out: [OutletTotals; 6],
    /// Outflow through `ExhaustVent` parts.
    part_out: Vec<OutletTotals>,
}

#[derive(Clone, Copy, Default)]
struct OutletTotals {
    vol_flow: f64,
    sum_p: f64,
    cells: usize,
}

impl OutletTotals {
    fn merge(&mut self, o: &Self) {
        self.vol_flow += o.vol_flow;
        self.sum_p += o.sum_p;
        self.cells += o.cells;
    }
}

impl CellTotals {
    fn new(n_parts: usize) -> Self {
        Self {
            max_vel: 0.0,
            sum_vel: 0.0,
            min_p: f32::INFINITY,
            max_p: f32::NEG_INFINITY,
            sum_age: 0.0,
            sum_alpha: 0.0,
            sum_species: 0.0,
            peak_species: f32::NEG_INFINITY,
            sum_temp: 0.0,
            max_temp: f32::NEG_INFINITY,
            fl_count: 0,
            sum_inlet_p: 0.0,
            sum_inlet_spd: 0.0,
            sum_inlet_vel: [0.0; 3],
            cnt_inlet: 0,
            sum_outlet_p: 0.0,
            cnt_outlet: 0,
            inlet_vol_flow: 0.0,
            open_inflow_vol: 0.0,
            outlet_vol_flow: 0.0,
            face_out: [OutletTotals::default(); 6],
            part_out: vec![OutletTotals::default(); n_parts],
        }
    }

    fn merge(&mut self, o: &Self) {
        self.max_vel = self.max_vel.max(o.max_vel);
        self.sum_vel += o.sum_vel;
        self.min_p = self.min_p.min(o.min_p);
        self.max_p = self.max_p.max(o.max_p);
        self.sum_age += o.sum_age;
        self.sum_alpha += o.sum_alpha;
        self.sum_species += o.sum_species;
        self.peak_species = self.peak_species.max(o.peak_species);
        self.sum_temp += o.sum_temp;
        self.max_temp = self.max_temp.max(o.max_temp);
        self.fl_count += o.fl_count;
        self.sum_inlet_p += o.sum_inlet_p;
        self.sum_inlet_spd += o.sum_inlet_spd;
        for k in 0..3 {
            self.sum_inlet_vel[k] += o.sum_inlet_vel[k];
        }
        self.cnt_inlet += o.cnt_inlet;
        self.sum_outlet_p += o.sum_outlet_p;
        self.cnt_outlet += o.cnt_outlet;
        self.inlet_vol_flow += o.inlet_vol_flow;
        self.open_inflow_vol += o.open_inflow_vol;
        self.outlet_vol_flow += o.outlet_vol_flow;
        for (a, b) in self.face_out.iter_mut().zip(&o.face_out) {
            a.merge(b);
        }
        for (a, b) in self.part_out.iter_mut().zip(&o.part_out) {
            a.merge(b);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn add(
        &mut self,
        ct: u8,
        i: usize,
        [nx, ny, nz]: [usize; 3],
        cell_area: f64,
        has_temp: bool,
        grid: &VoxelGrid,
        fields: &MacroFields,
    ) {
        if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
            let v = fields.velocity[i];
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            self.max_vel = self.max_vel.max(sp);
            self.sum_vel += sp as f64;
            let p = fields.pressure_pa[i];
            self.min_p = self.min_p.min(p);
            self.max_p = self.max_p.max(p);
            self.sum_age += fields.air_age_s[i] as f64;
            self.sum_alpha += fields.liquid_alpha[i].clamp(0.0, 1.0) as f64;
            let ppm = fields.species_ppm[i];
            self.sum_species += ppm as f64;
            self.peak_species = self.peak_species.max(ppm);
            if has_temp {
                let tc = fields.temperature_c[i];
                self.sum_temp += tc as f64;
                self.max_temp = self.max_temp.max(tc);
            }
            self.fl_count += 1;
        } else if has_temp && grid.part_index[i] != u16::MAX {
            // Include CHT / heated solid part junction temperatures in overall max_temp_c!
            self.max_temp = self.max_temp.max(fields.temperature_c[i]);
        }
        if ct == CELL_INLET {
            self.sum_inlet_p += fields.pressure_pa[i] as f64;
            self.cnt_inlet += 1;
            let v = grid.prescribed_vel[i];
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() as f64;
            self.sum_inlet_spd += sp;
            for (sum, v) in self.sum_inlet_vel.iter_mut().zip(v) {
                *sum += v as f64;
            }
            self.inlet_vol_flow += sp * cell_area;
        } else if ct == CELL_OUTLET {
            let p = fields.pressure_pa[i] as f64;
            self.sum_outlet_p += p;
            self.cnt_outlet += 1;
            let slice = nx * ny;
            let (iz, rem) = (i / slice, i % slice);
            let (iy, ix) = (rem / nx, rem % nx);
            let v = fields.velocity[i];
            let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let part = self.part_out.get_mut(grid.part_index[i] as usize);
            let (u_out, slot) = if part.is_some() {
                (speed, part)
            } else if ix == nx - 1 {
                (v[0], Some(&mut self.face_out[1]))
            } else if ix == 0 {
                (-v[0], Some(&mut self.face_out[0]))
            } else if iy == ny - 1 {
                (v[1], Some(&mut self.face_out[3]))
            } else if iy == 0 {
                (-v[1], Some(&mut self.face_out[2]))
            } else if iz == nz - 1 {
                (v[2], Some(&mut self.face_out[5]))
            } else if iz == 0 {
                (-v[2], Some(&mut self.face_out[4]))
            } else {
                (speed, None)
            };
            let qv = (u_out as f64) * cell_area;
            if qv >= 0.0 {
                self.outlet_vol_flow += qv;
                if let Some(slot) = slot {
                    slot.merge(&OutletTotals {
                        vol_flow: qv,
                        sum_p: p,
                        cells: 1,
                    });
                }
            } else {
                self.open_inflow_vol += -qv;
            }
        }
    }
}

pub fn summarize_simulation(
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    steps: u64,
    backend_name: &str,
    speed_limit: f32,
    converged: bool,
) -> SimulationSummary {
    let fluid = project.domain.fluid();
    let dx = grid.dx;
    let [nx, ny, nz] = grid.dims;
    let cell_area = (dx as f64) * (dx as f64);

    let has_temp = fields.temperature_c.len() == grid.cell_type.len();
    let n_parts = project.parts.len();
    let cell_totals = |(c, cells): (usize, &[u8])| {
        let mut t = CellTotals::new(n_parts);
        for (i, &ct) in (c * REDUCE_CHUNK..).zip(cells) {
            t.add(ct, i, [nx, ny, nz], cell_area, has_temp, grid, fields);
        }
        t
    };
    let mut totals = CellTotals::new(n_parts);
    totals.peak_species = project.domain.species_ambient_ppm;
    totals.max_temp = project.domain.ambient_temp_c;
    let chunks: Vec<CellTotals> = grid
        .cell_type
        .par_chunks(REDUCE_CHUNK)
        .enumerate()
        .map(cell_totals)
        .collect();
    for c in &chunks {
        totals.merge(c);
    }
    let CellTotals {
        max_vel,
        sum_vel,
        mut min_p,
        mut max_p,
        sum_age,
        sum_alpha,
        sum_species,
        mut peak_species,
        sum_temp,
        max_temp,
        fl_count,
        sum_inlet_p,
        sum_inlet_spd,
        sum_inlet_vel,
        cnt_inlet,
        sum_outlet_p,
        cnt_outlet,
        mut inlet_vol_flow,
        open_inflow_vol,
        outlet_vol_flow,
        face_out,
        part_out,
    } = totals;

    if !min_p.is_finite() {
        min_p = 0.0;
        max_p = 0.0;
    }
    let mean_vel = if fl_count > 0 {
        (sum_vel / fl_count as f64) as f32
    } else {
        0.0
    };
    let mean_age = if fl_count > 0 {
        (sum_age / fl_count as f64) as f32
    } else {
        0.0
    };
    let liquid_volume_liters = (sum_alpha * (dx as f64).powi(3) * 1000.0) as f32;
    let mean_species_ppm = if fl_count > 0 && project.domain.species_enabled {
        (sum_species / fl_count as f64) as f32
    } else {
        project.domain.species_ambient_ppm
    };
    if !project.domain.species_enabled {
        peak_species = project.domain.species_ambient_ppm;
    }
    let (mean_temp_c, max_temp_c) = if fl_count > 0 && has_temp && project.domain.thermal_enabled {
        ((sum_temp / fl_count as f64) as f32, max_temp)
    } else {
        (project.domain.ambient_temp_c, project.domain.ambient_temp_c)
    };

    let stag_thresh = (mean_vel * 0.12).max(0.015);
    let stagnant_cnt = grid
        .cell_type
        .par_iter()
        .zip(&fields.velocity)
        .with_min_len(REDUCE_CHUNK)
        .filter(|(&ct, v)| {
            ct != CELL_SOLID
                && ct != CELL_MOVING_WALL
                && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() < stag_thresh
        })
        .count();
    let dead_zone_pct = if fl_count > 0 {
        100.0 * stagnant_cnt as f32 / fl_count as f32
    } else {
        0.0
    };

    // Per-part wetted surface pressure, 6-DOF force & torque, CoP, CHT temperatures + Axial Fan CFM
    let part_centers: Vec<[f64; 3]> = project
        .parts
        .iter()
        .map(|p| {
            let (lo, hi) = p.shape.bounds();
            [
                0.5 * (lo[0] + hi[0]) as f64,
                0.5 * (lo[1] + hi[1]) as f64,
                0.5 * (lo[2] + hi[2]) as f64,
            ]
        })
        .collect();
    let mut part_wet_faces = vec![0usize; n_parts];
    let mut part_sum_p = vec![0.0f64; n_parts];
    let mut part_peak_p = vec![f32::NEG_INFINITY; n_parts];
    let mut part_force = vec![[0.0f64; 3]; n_parts];
    let mut part_moment = vec![[0.0f64; 3]; n_parts];
    let mut part_cop_num = vec![[0.0f64; 3]; n_parts];
    let mut part_cop_den = vec![0.0f64; n_parts];
    let mut part_temp_sum = vec![0.0f64; n_parts];
    let mut part_temp_max = vec![f32::NEG_INFINITY; n_parts];
    let mut part_temp_cnt = vec![0usize; n_parts];
    let mut fan_uax_vol = vec![0.0f64; n_parts];

    let face_dirs: [(i32, i32, i32, usize, f64); 6] = [
        (-1, 0, 0, 0, 1.0),
        (1, 0, 0, 0, -1.0),
        (0, -1, 0, 1, 1.0),
        (0, 1, 0, 1, -1.0),
        (0, 0, -1, 2, 1.0),
        (0, 0, 1, 2, -1.0),
    ];

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let pi = grid.part_index[idx] as usize;
                if pi < n_parts {
                    let ct = grid.cell_type[idx];
                    if has_temp {
                        let tc = fields.temperature_c[idx];
                        part_temp_sum[pi] += tc as f64;
                        part_temp_max[pi] = part_temp_max[pi].max(tc);
                        part_temp_cnt[pi] += 1;
                    }
                    if ct == CELL_FAN_DISK {
                        let ax = grid.prescribed_vel[idx];
                        let v = fields.velocity[idx];
                        let u_ax = (v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2]) as f64;
                        fan_uax_vol[pi] += u_ax * (dx as f64).powi(3);
                    }
                    if ct == CELL_SOLID || ct == CELL_MOVING_WALL {
                        let cc = grid.cell_center(ix, iy, iz);
                        let pc = part_centers[pi];
                        for (ox, oy, oz, axis, push_sign) in face_dirs {
                            let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                            if nxi >= 0
                                && nxi < nx as i32
                                && nyi >= 0
                                && nyi < ny as i32
                                && nzi >= 0
                                && nzi < nz as i32
                            {
                                let nb = grid.idx(nxi as usize, nyi as usize, nzi as usize);
                                if grid.cell_type[nb] != CELL_SOLID
                                    && grid.cell_type[nb] != CELL_MOVING_WALL
                                {
                                    let p_nb = fields.pressure_pa[nb];
                                    part_wet_faces[pi] += 1;
                                    part_sum_p[pi] += p_nb as f64;
                                    part_peak_p[pi] = part_peak_p[pi].max(p_nb);

                                    let mut df = [0.0f64; 3];
                                    df[axis] = (p_nb as f64) * cell_area * push_sign;
                                    part_force[pi][0] += df[0];
                                    part_force[pi][1] += df[1];
                                    part_force[pi][2] += df[2];

                                    let f_pos = [
                                        cc[0] as f64 + 0.5 * (ox as f64) * (dx as f64),
                                        cc[1] as f64 + 0.5 * (oy as f64) * (dx as f64),
                                        cc[2] as f64 + 0.5 * (oz as f64) * (dx as f64),
                                    ];
                                    let r = [f_pos[0] - pc[0], f_pos[1] - pc[1], f_pos[2] - pc[2]];
                                    part_moment[pi][0] += r[1] * df[2] - r[2] * df[1];
                                    part_moment[pi][1] += r[2] * df[0] - r[0] * df[2];
                                    part_moment[pi][2] += r[0] * df[1] - r[1] * df[0];

                                    let w_cop = (p_nb.abs() as f64).max(1e-3) * cell_area;
                                    part_cop_num[pi][0] += w_cop * f_pos[0];
                                    part_cop_num[pi][1] += w_cop * f_pos[1];
                                    part_cop_num[pi][2] += w_cop * f_pos[2];
                                    part_cop_den[pi] += w_cop;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Override voxel-staircase 6-DOF forces/moments & wetted areas with exact de-staircased surface quadrature patches!
    let scaling_ref = LatticeScaling::from_project(project, grid);
    let part_centers_f32: Vec<[f32; 3]> = part_centers
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let patch_6dof = integrate_part_aero_6dof(
        grid,
        &scaling_ref,
        &fields.velocity,
        &fields.pressure_pa,
        &part_centers_f32,
    );
    let mut patch_area_by_part = vec![0.0f64; n_parts];
    let mut patch_p_sum = vec![0.0f64; n_parts];
    let mut patch_p_cnt = vec![0usize; n_parts];
    let patch_pressure: Vec<f32> = grid
        .aero_patches
        .par_iter()
        .with_min_len(1024)
        .map(|patch| {
            let at = |k: usize| patch.pos[k] + patch.normal[k] * 0.85 * dx;
            let [fx, fy, fz] = grid_coords([at(0), at(1), at(2)], grid);
            sample_trilinear_f32(&fields.pressure_pa, grid.dims, fx, fy, fz)
        })
        .collect();
    for (patch, &p_near) in grid.aero_patches.iter().zip(&patch_pressure) {
        let pi = patch.part_idx as usize;
        if pi < n_parts {
            patch_area_by_part[pi] += patch.area_m2 as f64;
            patch_p_sum[pi] += p_near as f64;
            patch_p_cnt[pi] += 1;
            part_peak_p[pi] = part_peak_p[pi].max(p_near);
        }
    }
    for pi in 0..n_parts {
        if patch_area_by_part[pi] > 1e-12 && pi < patch_6dof.len() {
            part_force[pi] = patch_6dof[pi].0;
            part_moment[pi] = patch_6dof[pi].1;
        }
    }

    let mut fan_vol_flow_m3s = 0.0f64;
    let mut mrf_torque_nm = 0.0f64;
    let mut mrf_shaft_power_w = 0.0f64;

    for (pi, part) in project.parts.iter().enumerate() {
        if !part.visible {
            continue;
        }
        if let PartRole::AxialFan { axis, .. } = &part.role {
            let ax = Vec3::from_array(*axis).normalize_or(Vec3::X);
            let disk_len = match &part.shape {
                PartShape::Cylinder {
                    center_a, center_b, ..
                } => (Vec3::from_array(*center_b) - Vec3::from_array(*center_a))
                    .dot(ax)
                    .abs()
                    .max(dx) as f64,
                _ => {
                    let (blo, bhi) = part.shape.bounds();
                    let span = Vec3::new(
                        (bhi[0] - blo[0]).max(dx),
                        (bhi[1] - blo[1]).max(dx),
                        (bhi[2] - blo[2]).max(dx),
                    );
                    (span.x * ax.x.abs() + span.y * ax.y.abs() + span.z * ax.z.abs()).max(dx)
                        as f64
                }
            };
            fan_vol_flow_m3s += (fan_uax_vol[pi] / disk_len).max(0.0);
        } else if let PartRole::RotatingZoneMrf { axis, center, rpm } = &part.role {
            let ax = Vec3::from_array(*axis).normalize_or(Vec3::X);
            let omega_mag = (*rpm as f64) * std::f64::consts::TAU / 60.0;
            let (mlo, mhi) = part.shape.bounds();
            let zone_len = ((mhi[0] - mlo[0]) * ax.x.abs()
                + (mhi[1] - mlo[1]) * ax.y.abs()
                + (mhi[2] - mlo[2]) * ax.z.abs())
            .max(dx) as f64;
            let mut mrf_uax_vol = 0.0f64;
            for (cid, &om) in grid.mrf_omega.iter().enumerate() {
                if (om[0] * om[0] + om[1] * om[1] + om[2] * om[2]) > 1e-6 {
                    let v = fields.velocity[cid];
                    mrf_uax_vol +=
                        ((v[0] * ax.x + v[1] * ax.y + v[2] * ax.z) as f64) * (dx as f64).powi(3);
                }
            }
            fan_vol_flow_m3s += (mrf_uax_vol.abs() / zone_len).max(0.0);

            // Sum shaft reaction torque & mechanical power across all SolidObstacle rotor parts overlapping the MRF zone
            for (bi, bpart) in project.parts.iter().enumerate() {
                if !bpart.visible || !matches!(bpart.role, PartRole::SolidObstacle { .. }) {
                    continue;
                }
                let bc = part_centers[bi];
                if bc[0] < mlo[0] as f64 - dx as f64
                    || bc[0] > mhi[0] as f64 + dx as f64
                    || bc[1] < mlo[1] as f64 - dx as f64
                    || bc[1] > mhi[1] as f64 + dx as f64
                    || bc[2] < mlo[2] as f64 - dx as f64
                    || bc[2] > mhi[2] as f64 + dx as f64
                {
                    continue;
                }
                let f_b = part_force[bi];
                let m_b = part_moment[bi];
                let r_shift = [
                    bc[0] - center[0] as f64,
                    bc[1] - center[1] as f64,
                    bc[2] - center[2] as f64,
                ];
                let m_axis = [
                    m_b[0] + (r_shift[1] * f_b[2] - r_shift[2] * f_b[1]),
                    m_b[1] + (r_shift[2] * f_b[0] - r_shift[0] * f_b[2]),
                    m_b[2] + (r_shift[0] * f_b[1] - r_shift[1] * f_b[0]),
                ];
                let t_ax = m_axis[0] * ax.x as f64
                    + m_axis[1] * ax.y as f64
                    + m_axis[2] * ax.z as f64;
                mrf_torque_nm += t_ax.abs();
                mrf_shaft_power_w += (t_ax * omega_mag).abs();
            }
        }
    }
    let fan_flow_cfm = (fan_vol_flow_m3s * 2118.88) as f32;
    let total_in_vol_flow = inlet_vol_flow + open_inflow_vol;
    if inlet_vol_flow < 1e-9 && fan_vol_flow_m3s > 0.0 {
        inlet_vol_flow = fan_vol_flow_m3s;
    }
    let inlet_mass_flow_kg_s = (total_in_vol_flow * fluid.density as f64) as f32;
    let outlet_mass_flow_kg_s = (outlet_vol_flow * fluid.density as f64) as f32;
    let max_mflow = inlet_mass_flow_kg_s.max(outlet_mass_flow_kg_s);
    let mass_balance_err_pct = if max_mflow > 1e-7 {
        ((inlet_mass_flow_kg_s - outlet_mass_flow_kg_s).abs() / max_mflow * 100.0).min(100.0)
    } else {
        0.0
    };

    // Build Multi-Outlet Flow Split table
    let mut outlet_splits = Vec::new();
    let face_ids = [
        FaceId::MinX,
        FaceId::MaxX,
        FaceId::MinY,
        FaceId::MaxY,
        FaceId::MinZ,
        FaceId::MaxZ,
    ];
    for (fs, fid) in face_ids.iter().enumerate() {
        if matches!(
            project.domain.boundaries.get(*fid),
            FaceBoundary::PressureOutlet { .. }
        ) && face_out[fs].cells > 0
        {
            let q = face_out[fs].vol_flow as f32;
            let share = if outlet_vol_flow > 1e-10 {
                (face_out[fs].vol_flow / outlet_vol_flow * 100.0) as f32
            } else {
                0.0
            };
            outlet_splits.push(OutletFlowSplit {
                label: format!("Outlet {}", fid.short_label()),
                flow_m3s: q,
                flow_cmh: q * 3600.0,
                flow_lpm: q * 60_000.0,
                mass_flow_kg_s: q * fluid.density,
                share_pct: share,
                mean_pressure_pa: (face_out[fs].sum_p / face_out[fs].cells as f64) as f32,
            });
        }
    }
    for (pi, part) in project.parts.iter().enumerate() {
        if part.visible
            && matches!(part.role, PartRole::ExhaustVent { .. })
            && part_out[pi].cells > 0
        {
            let q = part_out[pi].vol_flow as f32;
            let share = if outlet_vol_flow > 1e-10 {
                (part_out[pi].vol_flow / outlet_vol_flow * 100.0) as f32
            } else {
                0.0
            };
            outlet_splits.push(OutletFlowSplit {
                label: part.name.clone(),
                flow_m3s: q,
                flow_cmh: q * 3600.0,
                flow_lpm: q * 60_000.0,
                mass_flow_kg_s: q * fluid.density,
                share_pct: share,
                mean_pressure_pa: (part_out[pi].sum_p / part_out[pi].cells as f64) as f32,
            });
        }
    }

    let mut part_summaries = Vec::new();
    for (pi, part) in project.parts.iter().enumerate() {
        if !part.visible || (part_wet_faces[pi] == 0 && patch_area_by_part[pi] <= 1e-12) {
            continue;
        }
        if !matches!(part.role, PartRole::SolidObstacle { .. }) {
            continue;
        }
        let pc = part_centers[pi];
        let cop = if part_cop_den[pi] > 1e-12 {
            [
                (part_cop_num[pi][0] / part_cop_den[pi]) as f32,
                (part_cop_num[pi][1] / part_cop_den[pi]) as f32,
                (part_cop_num[pi][2] / part_cop_den[pi]) as f32,
            ]
        } else {
            [pc[0] as f32, pc[1] as f32, pc[2] as f32]
        };
        let (p_mean_t, p_max_t) = if project.domain.thermal_enabled && part_temp_cnt[pi] > 0 {
            (
                (part_temp_sum[pi] / part_temp_cnt[pi] as f64) as f32,
                part_temp_max[pi],
            )
        } else {
            (project.domain.ambient_temp_c, project.domain.ambient_temp_c)
        };
        let power_watts = match &part.thermal {
            PartThermal::PowerWatts { watts, .. } => (*watts).max(0.0),
            _ => 0.0,
        };
        let thermal_resistance_c_w = if project.domain.thermal_enabled && power_watts > 0.01 {
            ((p_max_t - project.domain.ambient_temp_c).max(0.0)) / power_watts
        } else {
            0.0
        };
        let wetted_area = if patch_area_by_part[pi] > 1e-12 {
            patch_area_by_part[pi] as f32
        } else {
            (part_wet_faces[pi] as f32) * dx * dx
        };
        let mean_p = if part_wet_faces[pi] > 0 {
            (part_sum_p[pi] / part_wet_faces[pi] as f64) as f32
        } else if patch_p_cnt[pi] > 0 {
            (patch_p_sum[pi] / patch_p_cnt[pi] as f64) as f32
        } else {
            0.0
        };
        let peak_p = if part_peak_p[pi].is_finite() {
            part_peak_p[pi]
        } else {
            0.0
        };

        part_summaries.push(PartFlowSummary {
            part_id: part.id,
            name: part.name.clone(),
            wetted_area_m2: wetted_area,
            mean_pressure_pa: mean_p,
            peak_pressure_pa: peak_p,
            force_n: [
                part_force[pi][0] as f32,
                part_force[pi][1] as f32,
                part_force[pi][2] as f32,
            ],
            moment_nm: [
                part_moment[pi][0] as f32,
                part_moment[pi][1] as f32,
                part_moment[pi][2] as f32,
            ],
            center_of_pressure: cop,
            max_temp_c: p_max_t,
            mean_temp_c: p_mean_t,
            power_watts,
            thermal_resistance_c_w,
        });
    }

    let d_size = project.domain.size();
    let l_char = (d_size[0].min(d_size[1]).max(d_size[2] * 0.5)).max(0.01);
    let u_ref = max_vel.max(mean_vel).max(1e-4);
    let re = (u_ref * l_char / fluid.kinematic_viscosity).max(0.0);

    let p_in = if cnt_inlet > 0 {
        (sum_inlet_p / cnt_inlet as f64) as f32
    } else {
        0.0
    };
    let p_out = if cnt_outlet > 0 {
        (sum_outlet_p / cnt_outlet as f64) as f32
    } else {
        0.0
    };
    let dp = (p_in - p_out).abs();

    let visible_solids: Vec<_> = project
        .parts
        .iter()
        .filter(|p| p.visible && matches!(p.role, PartRole::SolidObstacle { .. }))
        .collect();
    let inflow = Vec3::from_array(sum_inlet_vel.map(|v| v as f32)).normalize_or(Vec3::X);
    let flow_axis = inflow.abs().max_position();
    let (side_a, side_b) = ((flow_axis + 1) % 3, (flow_axis + 2) % 3);
    let frontal_area = if visible_solids.len() == 1 {
        match &visible_solids[0].shape {
            PartShape::Sphere { radius, .. } => std::f32::consts::PI * radius * radius,
            PartShape::Cylinder {
                center_a,
                center_b,
                radius,
            } => {
                let axis_v = Vec3::from_array(*center_b) - Vec3::from_array(*center_a);
                let across = axis_v[side_a].hypot(axis_v[side_b]);
                if across > 0.5 * axis_v.length() {
                    2.0 * radius * across
                } else {
                    std::f32::consts::PI * radius * radius
                }
            }
            PartShape::Box { min, max } => {
                let side = |k: usize| (max[k] - min[k]).abs();
                (side(side_a) * side(side_b)).max(dx * dx)
            }
            PartShape::TriMesh { .. } => projected_solid_area(grid, flow_axis),
        }
    } else {
        projected_solid_area(grid, flow_axis)
    };
    let u_inlet_mean = if cnt_inlet > 0 {
        (sum_inlet_spd / cnt_inlet as f64) as f32
    } else {
        0.0
    };
    let u_aero = if u_inlet_mean > 0.05 {
        u_inlet_mean
    } else {
        mean_vel.max(max_vel * 0.7)
    };
    let q_dyn = 0.5 * fluid.density * u_aero * u_aero;
    let reference_force = (q_dyn * frontal_area.max(dx * dx)).max(1e-6);
    let [drag, lift, cd, cl] = aero_loads(fields.aero_force_n, inflow, reference_force);

    let q_flow_m3s = inlet_vol_flow.max(outlet_vol_flow) as f32;
    let (flow_coeff_kv, flow_coeff_cv) = if dp > 0.5 && q_flow_m3s > 1e-7 {
        let q_m3h = q_flow_m3s * 3600.0;
        let sg = (fluid.density / 998.2).max(1e-4);
        let dp_bar = (dp / 100_000.0).max(1e-7);
        let kv = q_m3h * (sg / dp_bar).sqrt();
        (kv, kv * 1.156)
    } else {
        (0.0, 0.0)
    };

    let fluid_vol = (fl_count as f64) * (dx as f64).powi(3);
    let ach = if fluid_vol > 1e-9 {
        ((inlet_vol_flow * 3600.0) / fluid_vol) as f32
    } else {
        0.0
    };

    let mut overall_verdict = SafetyVerdict::Safe;
    if project.category == ScenarioCategory::IndoorVentilation && dead_zone_pct > 45.0 {
        overall_verdict = SafetyVerdict::Caution;
    }
    if project.domain.species_enabled {
        if mean_species_ppm > 1500.0 || peak_species > 2500.0 {
            overall_verdict = SafetyVerdict::Critical;
        } else if (mean_species_ppm > 1000.0 || peak_species > 1200.0)
            && overall_verdict == SafetyVerdict::Safe
        {
            overall_verdict = SafetyVerdict::Caution;
        }
    }
    if project.domain.thermal_enabled {
        if max_temp_c > 105.0 {
            overall_verdict = SafetyVerdict::Critical;
        } else if max_temp_c > 85.0 && overall_verdict == SafetyVerdict::Safe {
            overall_verdict = SafetyVerdict::Caution;
        }
    }
    if !project.domain.multiphase_vof && dp > 500.0 && overall_verdict == SafetyVerdict::Safe {
        overall_verdict = SafetyVerdict::Caution;
    }

    let probe_readings: Vec<ProbeReading> = project
        .probes
        .iter()
        .map(|mp| ProbeReading {
            id: mp.id,
            name: mp.name.clone(),
            position: mp.position,
            probe: probe_at_point(mp.position, grid, fields),
            dominant_freq_hz: 0.0,
            strouhal_number: 0.0,
            amplitude_rms: 0.0,
            ci95_half_width: 0.0,
        })
        .collect();

    let (mut headline_ko, mut headline_en, advice_ko, advice_en) = build_plain_advice(
        project,
        overall_verdict,
        max_vel,
        dp,
        cd,
        dead_zone_pct,
        ach,
        fan_flow_cfm,
        liquid_volume_liters,
        peak_species,
        mean_species_ppm,
    );

    let (yplus_field, _, _) = compute_scalar_field_full(
        FieldKind::YPlus,
        grid,
        fields,
        fluid.kinematic_viscosity,
        fluid.density,
    );
    let (wss_field, _, _) = compute_scalar_field_full(
        FieldKind::WallShearStress,
        grid,
        fields,
        fluid.kinematic_viscosity,
        fluid.density,
    );
    let mut sum_yp = 0.0f64;
    let mut cnt_yp = 0usize;
    let mut max_wss_pa = 0.0f32;
    for (&yp, &wss) in yplus_field.iter().zip(wss_field.iter()) {
        if yp > 0.0 {
            sum_yp += yp as f64;
            cnt_yp += 1;
        }
        if wss > max_wss_pa {
            max_wss_pa = wss;
        }
    }
    let mean_y_plus = if cnt_yp > 0 {
        (sum_yp / cnt_yp as f64) as f32
    } else {
        0.0
    };

    let min_dim = nx.min(ny).min(nz);
    let (grid_quality_ko, grid_quality_en) = if min_dim >= 40 && mean_y_plus <= 120.0 {
        (
            "매우 우수 (정밀 경계층·벽함수 적합)".to_string(),
            "Excellent (fine boundary-layer & wall-model fit)".to_string(),
        )
    } else if min_dim >= 24 && mean_y_plus <= 250.0 {
        (
            "양호 (표준 공학 설계 검증 적합)".to_string(),
            "Good (standard engineering design accuracy)".to_string(),
        )
    } else {
        (
            "빠른 탐색용 (정밀 격자로 업그레이드 권장)".to_string(),
            "Quick preview (upgrade to Fine grid recommended)".to_string(),
        )
    };

    // Development of the flow: it says little before it has crossed the domain a few times.
    let length = nx.max(ny).max(nz) as f32 * grid.dx;
    let flow_throughs = fields.sim_time_s * max_vel / length.max(1e-6);
    let mut developed = (steps as f32 / 140.0).min(1.0);
    if !converged && !project.domain.multiphase_vof {
        developed = developed.min(flow_throughs / 3.0);
    }
    let settled = converged || developed >= 1.0;
    if !settled && steps > 0 && overall_verdict == SafetyVerdict::Safe {
        headline_ko = format!(
            "최대 유속 {max_vel:.2} m/s · 정압 강하 {dp:.1} Pa — 유동이 아직 자리 잡는 중이라 수치가 계속 바뀝니다."
        );
        headline_en = format!(
            "Peak speed {max_vel:.2} m/s · ΔP = {dp:.1} Pa — the flow is still settling, so the numbers keep changing."
        );
    }
    let step_score = developed * if converged { 45.0 } else { 35.0 };
    let avg_bonus = ((fields.avg_samples as f32) / 10.0).clamp(0.0, 1.0) * 15.0;
    let mass_score = if max_mflow > 1e-7 {
        (1.0 - (mass_balance_err_pct / 25.0).clamp(0.0, 1.0)) * 25.0
    } else {
        22.0
    };
    let grid_score = if min_dim >= 40 {
        15.0
    } else if min_dim >= 24 {
        11.0
    } else {
        7.0
    };
    let confidence_pct = if steps == 0 {
        0.0
    } else {
        let bonus = if converged { 8.0 } else { 0.0 };
        let most = if settled { 99.0 } else { 55.0 };
        (step_score + avg_bonus + mass_score + grid_score + bonus).clamp(5.0, most)
    };

    let sign_off = build_engineering_sign_off(
        (settled, flow_throughs, steps),
        max_mflow,
        mass_balance_err_pct,
        min_dim,
        mean_y_plus,
        max_vel >= 0.99 * speed_limit,
        overall_verdict,
    );
    let bottlenecks = detect_3d_bottlenecks(
        project,
        grid,
        fields,
        dp,
        max_vel,
        mean_vel,
        mean_age,
        &part_summaries,
    );
    let precision_tier_label = if project.domain.precision_mode.is_d3q27_cumulant() {
        "D3Q27 Cumulant · FP32".to_string()
    } else {
        "D3Q19 RR-LBM · FP16S".to_string()
    };

    SimulationSummary {
        steps,
        sim_time_s: fields.sim_time_s,
        flow_throughs,
        settled,
        converged,
        backend_name: backend_name.to_string(),
        precision_tier_label,
        grid_dims: grid.dims,
        cell_size_mm: dx * 1000.0,
        max_velocity_m_s: max_vel,
        mean_velocity_m_s: mean_vel,
        max_pressure_pa: max_p,
        min_pressure_pa: min_p,
        inlet_mass_flow_kg_s,
        outlet_mass_flow_kg_s,
        mass_balance_err_pct,
        fan_flow_cfm,
        mrf_torque_nm: mrf_torque_nm as f32,
        mrf_shaft_power_w: mrf_shaft_power_w as f32,
        liquid_volume_liters,
        peak_species_ppm: peak_species,
        mean_species_ppm,
        reynolds_number: re,
        pressure_drop_pa: dp,
        aero_force_n: fields.aero_force_n,
        drag_force_n: drag,
        lift_force_n: lift,
        inflow_dir: inflow.to_array(),
        reference_force_n: reference_force,
        drag_coeff_cd: cd,
        lift_coeff_cl: cl,
        projected_area_m2: frontal_area,
        flow_coeff_kv,
        flow_coeff_cv,
        air_changes_per_hour: ach,
        mean_air_age_s: mean_age,
        dead_zone_pct,
        mean_y_plus,
        max_wss_pa,
        avg_samples: fields.avg_samples,
        confidence_pct,
        grid_quality_ko,
        grid_quality_en,
        max_temp_c,
        mean_temp_c,
        overall_verdict,
        headline_ko,
        headline_en,
        advice_ko,
        advice_en,
        part_summaries,
        probe_readings,
        outlet_splits,
        sign_off,
        bottlenecks,
    }
}

/// Extracts dominant oscillation frequency `[Hz]`, dimensionless Strouhal number `St = f · L_char / U_ref`,
/// RMS fluctuation amplitude, and 95% statistical confidence interval half-width from a probe time series
/// using linear detrending, Hann windowing, `4×` zero-padded continuous-time DFT, and parabolic peak interpolation.
pub fn analyze_probe_spectrum(
    times_s: &[f32],
    values: &[f32],
    l_char_m: f32,
    u_ref_m_s: f32,
) -> (f32, f32, f32, f32) {
    let n_all = times_s.len().min(values.len());
    if n_all < 8 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let start = if n_all >= 24 { n_all * 3 / 10 } else { 0 };
    let t_slice = &times_s[start..n_all];
    let y_slice = &values[start..n_all];
    let m = t_slice.len();
    let t0 = t_slice[0] as f64;
    let span_t = (t_slice[m - 1] as f64 - t0).max(0.0);
    if span_t <= 1e-7 || m < 8 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    // Linear least-squares detrending y(t) - (a + b*(t - t_mean))
    let t_mean: f64 = t_slice.iter().map(|&t| t as f64 - t0).sum::<f64>() / (m as f64);
    let y_mean: f64 = y_slice.iter().map(|&y| y as f64).sum::<f64>() / (m as f64);
    let mut s_tt = 0.0f64;
    let mut s_ty = 0.0f64;
    for (&ti, &yi) in t_slice.iter().zip(y_slice.iter()) {
        let dt = (ti as f64 - t0) - t_mean;
        let dy = yi as f64 - y_mean;
        s_tt += dt * dt;
        s_ty += dt * dy;
    }
    let slope = if s_tt > 1e-18 { s_ty / s_tt } else { 0.0 };

    let mut detrended = Vec::with_capacity(m);
    let mut var_sum = 0.0f64;
    for (&ti, &yi) in t_slice.iter().zip(y_slice.iter()) {
        let dt = (ti as f64 - t0) - t_mean;
        let r = (yi as f64 - y_mean) - slope * dt;
        var_sum += r * r;
        detrended.push(r);
    }
    let rms = (var_sum / (m as f64)).sqrt();
    let ci95 = 1.96 * rms / (m as f64).sqrt();
    if rms <= 1e-6 {
        return (0.0, 0.0, rms as f32, ci95 as f32);
    }

    // Hann-windowed 4x oversampled continuous-time DFT up to Nyquist
    let oversample = 4usize;
    let df = 1.0 / ((oversample as f64) * span_t);
    let nyquist_hz = 0.48 * ((m - 1) as f64) / span_t;
    let max_bin = ((nyquist_hz / df).floor() as usize).min(2048);
    let min_bin = oversample; // require >= 1.0 full cycle inside window
    if max_bin <= min_bin + 1 {
        return (0.0, 0.0, rms as f32, ci95 as f32);
    }

    let mut powers = vec![0.0f64; max_bin + 1];
    let mut best_bin = min_bin;
    let mut best_p = 0.0f64;
    let denom_hann = (m - 1).max(1) as f64;

    for (bin, p_slot) in powers.iter_mut().enumerate().take(max_bin + 1).skip(min_bin) {
        let freq = (bin as f64) * df;
        let omega = std::f64::consts::TAU * freq;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, (&ti, &ri)) in t_slice.iter().zip(detrended.iter()).enumerate() {
            let w = 0.5 * (1.0 - (std::f64::consts::TAU * (i as f64) / denom_hann).cos());
            let ang = omega * (ti as f64 - t0);
            let (s, c) = ang.sin_cos();
            re += w * ri * c;
            im -= w * ri * s;
        }
        let p = re * re + im * im;
        *p_slot = p;
        if p > best_p {
            best_p = p;
            best_bin = bin;
        }
    }

    if best_p <= 1e-18 {
        return (0.0, 0.0, rms as f32, ci95 as f32);
    }

    // 3-point parabolic interpolation around peak bin for sub-bin frequency accuracy
    let mut peak_bin_f = best_bin as f64;
    if best_bin > min_bin && best_bin < max_bin {
        let p_m = (powers[best_bin - 1].max(1e-30)).ln();
        let p_0 = (powers[best_bin].max(1e-30)).ln();
        let p_p = (powers[best_bin + 1].max(1e-30)).ln();
        let denom = p_m - 2.0 * p_0 + p_p;
        if denom.abs() > 1e-12 {
            let delta = (0.5 * (p_m - p_p) / denom).clamp(-0.5, 0.5);
            peak_bin_f += delta;
        }
    }
    let freq_hz = (peak_bin_f * df) as f32;
    let st = if u_ref_m_s > 1e-5 && l_char_m > 1e-6 {
        freq_hz * l_char_m / u_ref_m_s
    } else {
        0.0
    };
    (freq_hz, st, rms as f32, ci95 as f32)
}

/// Populates FFT / DFT spectral metrics (`dominant_freq_hz`, `strouhal_number`, `amplitude_rms`, `ci95_half_width`)
/// on `ProbeReading`s using recorded `ProbeHistoryPoint` time-series data and obstacle characteristic diameter/width.
pub fn populate_probe_spectra(
    readings: &mut [ProbeReading],
    history: &[ProbeHistoryPoint],
    project: &Project,
    fallback_u_ref: f32,
) {
    if readings.is_empty() || history.len() < 8 {
        return;
    }
    // Characteristic bluff-body width `L_char` (prefer primary visible SolidObstacle cross-stream diameter/width)
    let mut l_char = 0.0f32;
    for p in project.parts.iter().filter(|p| p.visible) {
        if !matches!(p.role, PartRole::SolidObstacle { .. }) {
            continue;
        }
        let d = match &p.shape {
            PartShape::Cylinder { radius, .. } | PartShape::Sphere { radius, .. } => 2.0 * *radius,
            _ => {
                let (lo, hi) = p.shape.bounds();
                (hi[1] - lo[1]).min(hi[2] - lo[2]).max(1e-4)
            }
        };
        if d > l_char {
            l_char = d;
        }
    }
    if l_char <= 1e-5 {
        let sz = project.domain.size();
        l_char = sz[1].min(sz[2]).max(0.01);
    }

    // Characteristic free-stream velocity `U_ref` (prefer prescribed inlet velocity if present)
    let mut u_ref = 0.0f32;
    for fid in FaceId::ALL {
        match project.domain.boundaries.get(fid) {
            FaceBoundary::VelocityInlet { velocity } => {
                let sp = (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2)).sqrt();
                u_ref = u_ref.max(sp);
            }
            FaceBoundary::AblWindInlet { ref_speed_m_s, .. } => {
                u_ref = u_ref.max(*ref_speed_m_s);
            }
            _ => {}
        }
    }
    if u_ref <= 1e-4 {
        u_ref = fallback_u_ref.max(0.01);
    }

    for r in readings.iter_mut() {
        let mut ts = Vec::with_capacity(history.len());
        let mut vs = Vec::with_capacity(history.len());
        for pt in history {
            if let Some(&(_, val)) = pt.readings.iter().find(|&&(id, _)| id == r.id) {
                ts.push(pt.sim_time_s);
                vs.push(val);
            }
        }
        let (f_hz, st, rms, ci95) = analyze_probe_spectrum(&ts, &vs, l_char, u_ref);
        r.dominant_freq_hz = f_hz;
        r.strouhal_number = st;
        r.amplitude_rms = rms;
        r.ci95_half_width = ci95;
    }
}

/// Shadow of the solid parts on a plane across `axis` [m²].
fn projected_solid_area(grid: &VoxelGrid, axis: usize) -> f32 {
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let inner = |k: usize| 1..grid.dims[k].saturating_sub(1);
    let mut cells = 0.0f32;
    let mut at = [0usize; 3];
    for ia in inner(a) {
        for ib in inner(b) {
            (at[a], at[b]) = (ia, ib);
            let mut min_sdf = f32::INFINITY;
            for i in inner(axis) {
                at[axis] = i;
                let id = grid.idx(at[0], at[1], at[2]);
                if grid.part_index[id] != u16::MAX && grid.cell_type[id] == CELL_SOLID {
                    min_sdf = min_sdf.min(grid.solid_sdf_dx[id]);
                }
            }
            if min_sdf <= 0.0 {
                // Smooth sub-cell boundary coverage weight eliminates staircase jaggedness
                cells += (-min_sdf / 0.5).clamp(0.35, 1.0);
            }
        }
    }
    cells * grid.dx * grid.dx
}

/// `[drag, lift, Cd, Cl]` of a force on the parts.
fn aero_loads(force_n: [f32; 3], inflow: Vec3, reference_force_n: f32) -> [f32; 4] {
    let force = Vec3::from_array(force_n);
    let up = if inflow.z.abs() > 0.8 { Vec3::X } else { Vec3::Z };
    let (drag, lift) = (force.dot(inflow), force.dot(up));
    let per_reference = 1.0 / reference_force_n.max(1e-6);
    // Without an inflow (fans, buoyancy) the sign of the drag has no meaning
    let cd = (drag * per_reference).abs().min(9.99);
    [drag, lift, cd, (lift * per_reference).clamp(-9.99, 9.99)]
}

impl SimulationSummary {
    /// Sets the total force on the parts with the drag, lift and coefficients that follow from it.
    pub fn set_aero_force(&mut self, force_n: [f32; 3]) {
        self.aero_force_n = force_n;
        let inflow = Vec3::from_array(self.inflow_dir);
        [self.drag_force_n, self.lift_force_n, self.drag_coeff_cd, self.lift_coeff_cl] =
            aero_loads(force_n, inflow, self.reference_force_n);
    }

    /// Replaces the momentary values of a fluctuating flow by averages.
    pub fn set_mean_flow(&mut self, flow: &crate::SettledFlow) {
        self.max_velocity_m_s = flow.max_speed_m_s;
        self.pressure_drop_pa = flow.pressure_drop_pa;
        self.set_aero_force(flow.force_n);
    }
}

fn build_engineering_sign_off(
    (settled, flow_throughs, steps): (bool, f32, u64),
    max_mflow: f32,
    mass_balance_err_pct: f32,
    min_dim: usize,
    mean_y_plus: f32,
    speed_limited: bool,
    verdict: SafetyVerdict,
) -> EngineeringSignOff {
    let c_mass = max_mflow <= 1e-7 || mass_balance_err_pct <= 8.0;
    let c_grid = min_dim >= 24 && (mean_y_plus <= 250.0 || mean_y_plus == 0.0);
    let c_mach = !speed_limited;
    let c_safe = verdict != SafetyVerdict::Critical;

    let checks_ko = vec![
        (
            settled,
            format!("유동 정상 상태 도달 (도메인 통과 {flow_throughs:.1}회, {steps} 스텝)"),
        ),
        (
            c_mass,
            format!("입·출구 질량 보존 오차 ({mass_balance_err_pct:.1}%, 권장 ≤ 8%)"),
        ),
        (
            c_grid,
            format!("격자 및 경계층 해상도 (최소 축 {min_dim}셀, 평균 y+ = {mean_y_plus:.1})"),
        ),
        (
            c_mach,
            "최고 유속이 솔버 속도 한계 이내 (저마하 비압축성 가정)".to_string(),
        ),
        (
            c_safe,
            format!("운전 안전/열/환기 임계치 판정 ({})", verdict.label(true)),
        ),
    ];
    let checks_en = vec![
        (
            settled,
            format!("Flow has settled ({flow_throughs:.1} domain crossings, {steps} steps)"),
        ),
        (
            c_mass,
            format!("Global mass conservation ({mass_balance_err_pct:.1}%, target ≤ 8%)"),
        ),
        (
            c_grid,
            format!("Mesh & wall-layer resolution (min dim {min_dim}, mean y+ = {mean_y_plus:.1})"),
        ),
        (
            c_mach,
            "Peak speed below the solver's limit (low-Mach assumption)".to_string(),
        ),
        (
            c_safe,
            format!("Operational safety & thermal limit ({})", verdict.label(false)),
        ),
    ];

    let passed_checks = checks_ko.iter().filter(|(ok, _)| *ok).count();
    let total_checks = checks_ko.len();
    let grade = match passed_checks {
        _ if !settled => "C (Preliminary Screening)".to_string(),
        5 if min_dim >= 36 => "A+ (Contract Sign-Off)".to_string(),
        5 => "A (Verified)".to_string(),
        4 => "B (Engineering Review)".to_string(),
        _ => "C (Preliminary Screening)".to_string(),
    };
    EngineeringSignOff {
        grade,
        passed_checks,
        total_checks,
        checks_ko,
        checks_en,
    }
}

#[allow(clippy::too_many_arguments)]
fn detect_3d_bottlenecks(
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    dp_global: f32,
    max_vel: f32,
    mean_vel: f32,
    mean_age: f32,
    part_summaries: &[PartFlowSummary],
) -> Vec<BottleneckPin> {
    let [nx, ny, nz] = grid.dims;
    if nx < 4 || ny < 4 || nz < 4 || max_vel < 1e-4 {
        return Vec::new();
    }
    let dx = grid.dx;
    let d_size = project.domain.size();
    let diag = (d_size[0] * d_size[0] + d_size[1] * d_size[1] + d_size[2] * d_size[2])
        .sqrt()
        .max(dx * 4.0);
    let min_sep2 = (0.16 * diag).powi(2);

    let mut pins: Vec<BottleneckPin> = Vec::new();
    let is_far_enough = |pos: [f32; 3], existing: &[BottleneckPin]| -> bool {
        existing.iter().all(|p| {
            let dxp = p.position[0] - pos[0];
            let dyp = p.position[1] - pos[1];
            let dzp = p.position[2] - pos[2];
            dxp * dxp + dyp * dyp + dzp * dzp >= min_sep2
        })
    };

    // 1. Thermal Hotspot pin (highest priority when thermal CHT / heating is active)
    if project.domain.thermal_enabled && fields.temperature_c.len() == nx * ny * nz {
        if let Some(hot_part) = part_summaries
            .iter()
            .filter(|p| p.max_temp_c > project.domain.ambient_temp_c + 12.0)
            .max_by(|a, b| a.max_temp_c.partial_cmp(&b.max_temp_c).unwrap_or(std::cmp::Ordering::Equal))
        {
            let rth_note_ko = if hot_part.thermal_resistance_c_w > 0.001 {
                format!(" (R_th = {:.2} °C/W)", hot_part.thermal_resistance_c_w)
            } else {
                String::new()
            };
            let rth_note_en = if hot_part.thermal_resistance_c_w > 0.001 {
                format!(" (R_th = {:.2} °C/W)", hot_part.thermal_resistance_c_w)
            } else {
                String::new()
            };
            let sev = ((hot_part.max_temp_c - project.domain.ambient_temp_c) / 65.0 * 100.0)
                .clamp(25.0, 99.0);
            pins.push(BottleneckPin {
                position: hot_part.center_of_pressure,
                kind: BottleneckKind::ThermalHotspot,
                severity_pct: sev,
                title_ko: format!(
                    "{} 최고 {:.1}°C{}",
                    hot_part.name, hot_part.max_temp_c, rth_note_ko
                ),
                title_en: format!(
                    "{} Peak {:.1}°C{}",
                    display_name(&hot_part.name, false),
                    hot_part.max_temp_c,
                    rth_note_en
                ),
                fix_ko: "방열판 재질을 구리(C1100)로 상향하거나 냉각 팬 풍량을 25% 증대하세요.".into(),
                fix_en: "Upgrade heatsink to Copper (C1100) or boost local fan airflow by +25%.".into(),
            });
        }
    }

    // Scan interior fluid volume for (a) steepest pressure-loss throttle core, (b) wake vortex core, (c) dead-zone pocket
    let mut best_dp = (0.0f32, [0.0f32; 3], 0.0f32);
    let mut best_vort = (0.0f32, [0.0f32; 3]);
    let mut best_stag = (0.0f32, [0.0f32; 3], 0.0f32);
    let inv_2dx = 0.5 / dx.max(1e-6);

    for iz in 2..nz.saturating_sub(2) {
        for iy in 2..ny.saturating_sub(2) {
            for ix in 2..nx.saturating_sub(2) {
                let idx = grid.idx(ix, iy, iz);
                if grid.cell_type[idx] == CELL_SOLID || grid.cell_type[idx] == CELL_MOVING_WALL {
                    continue;
                }
                let pos = grid.cell_center(ix, iy, iz);
                let v = fields.velocity[idx];
                let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();

                let xm = grid.idx(ix - 1, iy, iz);
                let xp = grid.idx(ix + 1, iy, iz);
                let ym = grid.idx(ix, iy - 1, iz);
                let yp = grid.idx(ix, iy + 1, iz);
                let zm = grid.idx(ix, iy, iz - 1);
                let zp = grid.idx(ix, iy, iz + 1);

                // Local pressure gradient magnitude * local speed (throttling hydraulic power loss density!)
                let gp_x = (fields.pressure_pa[xp] - fields.pressure_pa[xm]) * inv_2dx;
                let gp_y = (fields.pressure_pa[yp] - fields.pressure_pa[ym]) * inv_2dx;
                let gp_z = (fields.pressure_pa[zp] - fields.pressure_pa[zm]) * inv_2dx;
                let grad_p = (gp_x * gp_x + gp_y * gp_y + gp_z * gp_z).sqrt();
                let loss_score = grad_p * (0.3 + spd);
                if loss_score > best_dp.0 && is_far_enough(pos, &pins) {
                    best_dp = (loss_score, pos, grad_p * dx * 2.0);
                }

                // Q-criterion vortex core
                let dudy = (fields.velocity[yp][0] - fields.velocity[ym][0]) * inv_2dx;
                let dudz = (fields.velocity[zp][0] - fields.velocity[zm][0]) * inv_2dx;
                let dvdx = (fields.velocity[xp][1] - fields.velocity[xm][1]) * inv_2dx;
                let dvdz = (fields.velocity[zp][1] - fields.velocity[zm][1]) * inv_2dx;
                let dwdx = (fields.velocity[xp][2] - fields.velocity[xm][2]) * inv_2dx;
                let dwdy = (fields.velocity[yp][2] - fields.velocity[ym][2]) * inv_2dx;
                let wx = dwdy - dvdz;
                let wy = dudz - dwdx;
                let wz = dvdx - dudy;
                let vort_mag = (wx * wx + wy * wy + wz * wz).sqrt();
                if vort_mag > best_vort.0 && grid.solid_sdf_dx[idx] > 0.75 {
                    best_vort = (vort_mag, pos);
                }

                // Stagnation / Dead-zone pocket away from walls
                if grid.solid_sdf_dx[idx] >= 1.2 && spd < (mean_vel * 0.18).max(0.03) {
                    let age = fields.air_age_s[idx];
                    let stag_score = age + (mean_vel - spd).max(0.0) * 10.0;
                    if stag_score > best_stag.0 {
                        best_stag = (stag_score, pos, age);
                    }
                }
            }
        }
    }

    if best_dp.0 > 1e-2 && is_far_enough(best_dp.1, &pins) && pins.len() < 3 {
        let sev = ((dp_global / 220.0).max(best_dp.2 / 40.0) * 75.0).clamp(28.0, 96.0);
        pins.push(BottleneckPin {
            position: best_dp.1,
            kind: BottleneckKind::PressureLossCore,
            severity_pct: sev,
            title_ko: format!("급격한 차압 병목 (국소 Δp ≈ {:.1} Pa)", best_dp.2.max(0.5)),
            title_en: format!("Throttling ΔP Choke (local Δp ≈ {:.1} Pa)", best_dp.2.max(0.5)),
            fix_ko: "유로 협소 구간 단면을 넓히거나 진입 모서리에 라운딩(챔퍼)을 적용하세요.".into(),
            fix_en: "Widen the constricted passage or add inlet corner filleting/chamfers.".into(),
        });
    }

    if best_vort.0 > (max_vel / diag.max(0.1)) * 1.5
        && is_far_enough(best_vort.1, &pins)
        && pins.len() < 3
    {
        let sev = ((best_vort.0 / (max_vel / dx.max(1e-3)).max(1.0)) * 180.0).clamp(24.0, 92.0);
        pins.push(BottleneckPin {
            position: best_vort.1,
            kind: BottleneckKind::RecirculationVortex,
            severity_pct: sev,
            title_ko: format!("박리 재순환 와류 핵 (|ω| = {:.0} 1/s)", best_vort.0),
            title_en: format!("Separated Wake Vortex Core (|ω| = {:.0} 1/s)", best_vort.0),
            fix_ko: "후류 박리 구간에 테이퍼(유선형) 형상이나 가이드 베인을 추가하세요.".into(),
            fix_en: "Add downstream streamlining taper or turning guide vanes.".into(),
        });
    }

    if best_stag.0 > 0.5
        && !project.domain.multiphase_vof
        && is_far_enough(best_stag.1, &pins)
        && pins.len() < 3
    {
        let age_ratio = if mean_age > 1e-3 {
            best_stag.2 / mean_age
        } else {
            1.5
        };
        let sev = (age_ratio * 35.0).clamp(22.0, 90.0);
        pins.push(BottleneckPin {
            position: best_stag.1,
            kind: BottleneckKind::DeadZonePocket,
            severity_pct: sev,
            title_ko: format!("유동 정체 사각지대 (공기연령 {:.1} s)", best_stag.2),
            title_en: format!("Stagnant Dead-Zone Pocket (air age {:.1} s)", best_stag.2),
            fix_ko: "해당 사각지대 근처로 배기구를 이동하거나 보조 순환 팬을 배치하세요.".into(),
            fix_en: "Relocate an exhaust vent toward this pocket or add a booster fan.".into(),
        });
    }

    pins
}

#[allow(clippy::too_many_arguments)]
fn build_plain_advice(
    project: &Project,
    verdict: SafetyVerdict,
    max_vel: f32,
    dp: f32,
    cd: f32,
    dead_zone_pct: f32,
    ach: f32,
    fan_cfm: f32,
    liquid_liters: f32,
    peak_species_ppm: f32,
    mean_species_ppm: f32,
) -> (String, String, Vec<String>, Vec<String>) {
    let (head_ko, head_en) = if project.domain.multiphase_vof {
        (
            format!(
                "자유표면 VOF 다상 유동 해석 중 — 수체 총 부피 {liquid_liters:.2} L (질량 보존), 최대 유속 {max_vel:.2} m/s."
            ),
            format!(
                "Multiphase VOF free-surface tracking active — conserved liquid volume {liquid_liters:.2} L, peak speed {max_vel:.2} m/s."
            ),
        )
    } else {
        match verdict {
            SafetyVerdict::Safe => (
                format!(
                    "최대 유속 {max_vel:.2} m/s · 정압 강하 {dp:.1} Pa — 안정적인 유동 분포를 유지하고 있습니다."
                ),
                format!(
                    "Peak speed {max_vel:.2} m/s · ΔP = {dp:.1} Pa — healthy, well-balanced flow field."
                ),
            ),
            SafetyVerdict::Caution => (
                format!(
                    "최대 유속 {max_vel:.2} m/s · 정압 강하 {dp:.1} Pa — 차압 또는 정체 구역 개선이 권장됩니다."
                ),
                format!(
                    "Peak speed {max_vel:.2} m/s · ΔP = {dp:.1} Pa — elevated pressure drop or recirculation detected."
                ),
            ),
            SafetyVerdict::Critical => (
                format!(
                    "환기/유동 경고 — CO₂ 최고 {peak_species_ppm:.0} ppm 또는 심각한 유동 정체가 감지되었습니다!"
                ),
                format!(
                    "Flow / IAQ critical — peak CO₂ {peak_species_ppm:.0} ppm or severe stagnation detected!"
                ),
            ),
        }
    };

    let mut adv_ko = Vec::new();
    let mut adv_en = Vec::new();

    if project.category == ScenarioCategory::ExternalWindTunnel {
        adv_ko.push(format!(
            "공력 항력 계수 Cd = {cd:.3}, 정압 강하 ΔP = {dp:.1} Pa. 후류 와류(Vorticity / Q-기준)가 큰 구간은 형상 유선화로 항력을 낮출 수 있습니다."
        ));
        adv_en.push(format!(
            "Aerodynamic drag coefficient Cd = {cd:.3}, ΔP = {dp:.1} Pa. Streamlining high-vorticity wake regions will reduce form drag."
        ));
    }
    if fan_cfm > 0.1 {
        adv_ko.push(format!(
            "회전 축류팬 작동 풍량 Q = {fan_cfm:.1} CFM (P-Q 곡선 + 블레이드 스월 반영). 필터 손실이나 베인 간격이 변하면 작동 풍량이 자동 재계산됩니다."
        ));
        adv_en.push(format!(
            "Rotating axial fan operating flow Q = {fan_cfm:.1} CFM (P-Q curve + helical swirl coupled to system impedance)."
        ));
    }
    if project.domain.species_enabled {
        let iaq_ko = if mean_species_ppm <= 1000.0 {
            "ASHRAE 권장 기준(1000 ppm 이하) 양호"
        } else {
            "환기량 증대 필요 (1000 ppm 초과)"
        };
        let iaq_en = if mean_species_ppm <= 1000.0 {
            "within ASHRAE 1000 ppm guideline"
        } else {
            "exceeds 1000 ppm guideline — increase fresh-air supply"
        };
        adv_ko.push(format!(
            "실내 CO₂ 농도 평균 {mean_species_ppm:.0} ppm / 최고 {peak_species_ppm:.0} ppm — {iaq_ko}."
        ));
        adv_en.push(format!(
            "Indoor CO₂ concentration mean {mean_species_ppm:.0} ppm / peak {peak_species_ppm:.0} ppm — {iaq_en}."
        ));
    }
    if dead_zone_pct > 25.0 && !project.domain.multiphase_vof {
        adv_ko.push(format!(
            "유동 정체 구역(Dead-zone)이 전체 유체 체적의 {dead_zone_pct:.0}%를 차지합니다. 배기구 위치 조정이나 가이드 배플 추가가 효과적입니다."
        ));
        adv_en.push(format!(
            "Stagnant recirculation zones occupy {dead_zone_pct:.0}% of fluid volume. Relocating the exhaust or adding a guide vane will improve sweep efficiency."
        ));
    }
    if project.category == ScenarioCategory::IndoorVentilation {
        adv_ko.push(format!(
            "시간당 환기 횟수 {ach:.1} ACH — 사무/실내 공간 권장 기준(4~8 ACH)과 비교해 급기 풍량을 조절하세요."
        ));
        adv_en.push(format!(
            "Ventilation rate {ach:.1} ACH (recommended indoor range: 4–8 ACH)."
        ));
    }
    if dp > 120.0 {
        adv_ko.push(format!(
            "입·출구 정압 강하 ΔP = {dp:.1} Pa — 유로 저항이 크므로 필터 저항(K) 또는 배플 간격을 검토하세요."
        ));
        adv_en.push(format!(
            "Static pressure drop ΔP = {dp:.1} Pa — verify fan/pump head margin or widen flow passages."
        ));
    }
    if adv_ko.is_empty() {
        adv_ko.push(
            "현재 속도장과 압력 분포가 안정적으로 형성되어 있습니다. 정밀 격자 모드로 후류·경계층을 최종 검증해 보세요."
                .into(),
        );
        adv_en.push(
            "Velocity and pressure fields are well-balanced. Run Fine grid preset for final wake verification."
                .into(),
        );
    }

    (head_ko, head_en, adv_ko, adv_en)
}

/// Exports 3D fluid fields as Legacy ASCII VTK (`STRUCTURED_POINTS`) readable directly by ParaView / VisIt.
pub fn export_vtk(grid: &VoxelGrid, fields: &MacroFields) -> String {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    let mut s = String::with_capacity(total * 64);
    let _ = writeln!(s, "# vtk DataFile Version 3.0");
    let _ = writeln!(s, "KFlow 3D Fluid Dynamics (CFD)");
    let _ = writeln!(s, "ASCII");
    let _ = writeln!(s, "DATASET STRUCTURED_POINTS");
    let _ = writeln!(s, "DIMENSIONS {} {} {}", nx, ny, nz);
    let _ = writeln!(
        s,
        "ORIGIN {:.6} {:.6} {:.6}",
        grid.origin[0] + 0.5 * grid.dx,
        grid.origin[1] + 0.5 * grid.dx,
        grid.origin[2] + 0.5 * grid.dx
    );
    let _ = writeln!(s, "SPACING {:.6} {:.6} {:.6}", grid.dx, grid.dx, grid.dx);
    let _ = writeln!(s, "POINT_DATA {}", total);

    let _ = writeln!(s, "SCALARS pressure_Pa float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &p in &fields.pressure_pa {
        let _ = writeln!(s, "{p:.4}");
    }

    let _ = writeln!(s, "SCALARS air_age_s float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &age in &fields.air_age_s {
        let _ = writeln!(s, "{age:.3}");
    }

    let _ = writeln!(s, "SCALARS liquid_alpha float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &a in &fields.liquid_alpha {
        let _ = writeln!(s, "{a:.4}");
    }

    let _ = writeln!(s, "SCALARS species_ppm float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &c in &fields.species_ppm {
        let _ = writeln!(s, "{c:.2}");
    }

    let _ = writeln!(s, "SCALARS cell_type int 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &c in &grid.cell_type {
        let _ = writeln!(s, "{c}");
    }

    let _ = writeln!(s, "VECTORS velocity_m_s float");
    for &[vx, vy, vz] in &fields.velocity {
        let _ = writeln!(s, "{vx:.5} {vy:.5} {vz:.5}");
    }
    s
}

fn encode_vti_zlib_base64(raw: &[u8]) -> String {
    use base64::Engine as _;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write as _;

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(raw);
    let compressed = enc.finish().unwrap_or_default();

    let header: [u32; 4] = [1, raw.len() as u32, 0, compressed.len() as u32];
    let mut header_bytes = [0u8; 16];
    for (i, &w) in header.iter().enumerate() {
        header_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let engine = base64::engine::general_purpose::STANDARD;
    let mut out = String::with_capacity(32 + (compressed.len() * 4) / 3 + 8);
    out.push_str(&engine.encode(header_bytes));
    out.push_str(&engine.encode(&compressed));
    out
}

/// Exports all 3D fluid & wall-resolution fields as ParaView-standard zlib-compressed binary
/// VTK XML ImageData (`.vti`), ~5–10× smaller and faster to load than Legacy ASCII `.vtk`.
pub fn export_vti_xml(
    grid: &VoxelGrid,
    fields: &MacroFields,
    nu_phys: f32,
    rho_phys: f32,
) -> String {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    let (vort, _, _) = compute_scalar_field_full(FieldKind::Vorticity, grid, fields, nu_phys, rho_phys);
    let (wss, _, _) =
        compute_scalar_field_full(FieldKind::WallShearStress, grid, fields, nu_phys, rho_phys);
    let (yplus, _, _) = compute_scalar_field_full(FieldKind::YPlus, grid, fields, nu_phys, rho_phys);
    let (nut_ratio, _, _) = compute_scalar_field_full(
        FieldKind::TurbulentViscosity,
        grid,
        fields,
        nu_phys,
        rho_phys,
    );

    let pack_f32 = |slice: &[f32]| -> Vec<u8> {
        let mut buf = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    };
    let pack_vec3 = |slice: &[[f32; 3]]| -> Vec<u8> {
        let mut buf = Vec::with_capacity(slice.len() * 12);
        for &[x, y, z] in slice {
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
            buf.extend_from_slice(&z.to_le_bytes());
        }
        buf
    };

    let mut xml = String::with_capacity(total * 16);
    let _ = writeln!(xml, r#"<?xml version="1.0"?>"#);
    let _ = writeln!(
        xml,
        r#"<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">"#
    );
    let _ = writeln!(
        xml,
        r#"  <ImageData WholeExtent="0 {} 0 {} 0 {}" Origin="{:.6} {:.6} {:.6}" Spacing="{:.6} {:.6} {:.6}">"#,
        nx.saturating_sub(1),
        ny.saturating_sub(1),
        nz.saturating_sub(1),
        grid.origin[0] + 0.5 * grid.dx,
        grid.origin[1] + 0.5 * grid.dx,
        grid.origin[2] + 0.5 * grid.dx,
        grid.dx,
        grid.dx,
        grid.dx
    );
    let _ = writeln!(
        xml,
        r#"    <Piece Extent="0 {} 0 {} 0 {}">"#,
        nx.saturating_sub(1),
        ny.saturating_sub(1),
        nz.saturating_sub(1)
    );
    let _ = writeln!(xml, r#"      <PointData Vectors="Velocity" Scalars="Pressure_Pa">"#);

    let mut write_arr = |name: &str, typ: &str, comps: u32, raw: &[u8]| {
        let b64 = encode_vti_zlib_base64(raw);
        let _ = writeln!(
            xml,
            r#"        <DataArray type="{typ}" Name="{name}" NumberOfComponents="{comps}" format="binary">{b64}</DataArray>"#
        );
    };

    write_arr("Velocity", "Float32", 3, &pack_vec3(&fields.velocity));
    if fields.mean_velocity.len() == total {
        write_arr("MeanVelocity", "Float32", 3, &pack_vec3(&fields.mean_velocity));
    }
    write_arr("Pressure_Pa", "Float32", 1, &pack_f32(&fields.pressure_pa));
    if fields.mean_pressure_pa.len() == total {
        write_arr(
            "MeanPressure_Pa",
            "Float32",
            1,
            &pack_f32(&fields.mean_pressure_pa),
        );
    }
    if fields.vel_rms.len() == total {
        write_arr("VelRMS_m_s", "Float32", 1, &pack_f32(&fields.vel_rms));
    }
    write_arr("Vorticity_1_s", "Float32", 1, &pack_f32(&vort));
    write_arr("WSS_Pa", "Float32", 1, &pack_f32(&wss));
    write_arr("YPlus", "Float32", 1, &pack_f32(&yplus));
    write_arr("EddyViscosityRatio", "Float32", 1, &pack_f32(&nut_ratio));
    write_arr("AirAge_s", "Float32", 1, &pack_f32(&fields.air_age_s));
    write_arr("LiquidAlpha", "Float32", 1, &pack_f32(&fields.liquid_alpha));
    write_arr("Species_ppm", "Float32", 1, &pack_f32(&fields.species_ppm));
    if fields.temperature_c.len() == total {
        write_arr("Temperature_C", "Float32", 1, &pack_f32(&fields.temperature_c));
    }
    write_arr("CellType", "UInt8", 1, &grid.cell_type);

    let _ = writeln!(xml, "      </PointData>");
    let _ = writeln!(xml, "      <CellData/>");
    let _ = writeln!(xml, "    </Piece>");
    let _ = writeln!(xml, "  </ImageData>");
    let _ = writeln!(xml, "</VTKFile>");
    xml
}

/// Exports a 2D slice plane (`axis`: 0=X, 1=Y, 2=Z; `index`: slice index) to CSV.
pub fn export_slice_csv(
    grid: &VoxelGrid,
    fields: &MacroFields,
    axis: usize,
    index: usize,
) -> String {
    let [nx, ny, nz] = grid.dims;
    let mut csv = String::from(
        "x_m,y_m,z_m,cell_type,ux_m_s,uy_m_s,uz_m_s,speed_m_s,pressure_Pa,air_age_s,liquid_alpha,species_ppm\n",
    );

    let emit = |ix: usize, iy: usize, iz: usize, out: &mut String| {
        let idx = grid.idx(ix, iy, iz);
        let c = grid.cell_center(ix, iy, iz);
        let v = fields.velocity[idx];
        let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let _ = writeln!(
            out,
            "{:.5},{:.5},{:.5},{},{:.5},{:.5},{:.5},{:.5},{:.3},{:.3},{:.4},{:.2}",
            c[0],
            c[1],
            c[2],
            grid.cell_type[idx],
            v[0],
            v[1],
            v[2],
            sp,
            fields.pressure_pa[idx],
            fields.air_age_s[idx],
            fields.liquid_alpha[idx],
            fields.species_ppm[idx],
        );
    };

    match axis {
        0 => {
            let ix = index.min(nx - 1);
            for iz in 0..nz {
                for iy in 0..ny {
                    emit(ix, iy, iz, &mut csv);
                }
            }
        }
        1 => {
            let iy = index.min(ny - 1);
            for iz in 0..nz {
                for ix in 0..nx {
                    emit(ix, iy, iz, &mut csv);
                }
            }
        }
        _ => {
            let iz = index.min(nz - 1);
            for iy in 0..ny {
                for ix in 0..nx {
                    emit(ix, iy, iz, &mut csv);
                }
            }
        }
    }
    csv
}

/// Exports a Wavefront `.obj` mesh with vertex RGB colors (`v x y z r g b`) for Kreate / Blender / CAD import.
pub fn export_colored_mesh_obj(mesh: &ColoredMesh, name: &str) -> String {
    let mut out = String::with_capacity(mesh.positions.len() * 64);
    let _ = writeln!(out, "# Generated by KFlow 3D Fluid CFD Simulator");
    let _ = writeln!(out, "o {name}");
    for (p, c) in mesh.positions.iter().zip(mesh.colors.iter()) {
        let _ = writeln!(
            out,
            "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
            p[0], p[1], p[2], c[0], c[1], c[2]
        );
    }
    for n in &mesh.normals {
        let _ = writeln!(out, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]);
    }
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] + 1, tri[1] + 1, tri[2] + 1);
        let _ = writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}");
    }
    out
}

/// Generates a clean Markdown engineering CFD analysis report.
pub fn export_markdown_report(project: &Project, sum: &SimulationSummary, lang: Language) -> String {
    let ko = lang.is_ko();
    let mut md = String::new();
    if ko {
        let _ = writeln!(md, "# KFlow 3D 유체역학(CFD) 해석 보고서 — {}", project.name);
        let _ = writeln!(
            md,
            "\n> **종합 판정**: **{}** — {}\n",
            sum.overall_verdict.label(true),
            sum.headline_ko
        );
        let _ = writeln!(md, "## 1. 해석 조건 요약");
        let _ = writeln!(md, "- **해석 분류**: {}", project.category.label(true));
        let _ = writeln!(
            md,
            "- **작동 유체**: {} (ρ = {:.3} kg/m³, ν = {:.3e} m²/s)",
            project.domain.fluid().name_ko,
            project.domain.fluid().density,
            project.domain.fluid().kinematic_viscosity,
        );
        let _ = writeln!(
            md,
            "- **활성 유체 모델**: 난류({:?}) · 다상 VOF({}) · CO₂ 확산({})",
            project.domain.turbulence,
            if project.domain.multiphase_vof { "ON" } else { "OFF" },
            if project.domain.species_enabled { "ON" } else { "OFF" },
        );
        let _ = writeln!(
            md,
            "- **격자 해상도**: `{} × {} × {}` (셀 간격 `{:.2} mm`), 가속 엔진: `{}` ({} 스텝, 물리 시간 `t = {:.3} s`{})",
            sum.grid_dims[0],
            sum.grid_dims[1],
            sum.grid_dims[2],
            sum.cell_size_mm,
            sum.backend_name,
            sum.steps,
            sum.sim_time_s,
            if sum.converged { ", 수렴 완료" } else { "" }
        );
        let _ = writeln!(
            md,
            "- **질량 유량 보존 오차**: `{:.1}%` (입구 `{:.4} kg/s`, 출구 `{:.4} kg/s`)\n",
            sum.mass_balance_err_pct, sum.inlet_mass_flow_kg_s, sum.outlet_mass_flow_kg_s
        );

        let _ = writeln!(md, "## 2. 핵심 유체 공학 지표");
        let _ = writeln!(md, "| 지표 | 값 | 비고 |");
        let _ = writeln!(md, "|---|---:|---|");
        let _ = writeln!(
            md,
            "| 최대 / 평균 유속 | {:.2} / {:.2} m/s | 정체 구역 비율 {:.1}% |",
            sum.max_velocity_m_s, sum.mean_velocity_m_s, sum.dead_zone_pct
        );
        let _ = writeln!(
            md,
            "| 정압 강하 ΔP | {:.2} Pa | 범위 {:.1} ~ {:.1} Pa |",
            sum.pressure_drop_pa, sum.min_pressure_pa, sum.max_pressure_pa
        );
        let _ = writeln!(
            md,
            "| 레이놀즈수 Re | {:.0} | 공력 Cd = {:.3}, Cl = {:.3} |",
            sum.reynolds_number, sum.drag_coeff_cd, sum.lift_coeff_cl
        );
        let _ = writeln!(
            md,
            "| 유체 작용력 (Fx, Fy, Fz) | ({:.3}, {:.3}, {:.3}) N | 내부 장애물 합력 |",
            sum.aero_force_n[0], sum.aero_force_n[1], sum.aero_force_n[2]
        );
        if sum.fan_flow_cfm > 0.05 {
            let _ = writeln!(
                md,
                "| 축류팬 작동 풍량 | {:.1} CFM | P-Q 곡선 + 회전 스월 |",
                sum.fan_flow_cfm
            );
        }
        if project.domain.multiphase_vof {
            let _ = writeln!(
                md,
                "| VOF 액체 총 부피 | {:.3} L | 자유표면 다상 유동 |",
                sum.liquid_volume_liters
            );
        }
        if project.domain.species_enabled {
            let _ = writeln!(
                md,
                "| CO₂ 농도 (평균 / 최고) | {:.0} / {:.0} ppm | 실내 공기질 (IAQ) |",
                sum.mean_species_ppm, sum.peak_species_ppm
            );
        }
        let _ = writeln!(
            md,
            "| 환기 횟수 / 공기 연령 | {:.2} ACH / {:.1} s | 환기 효율 지표 |\n",
            sum.air_changes_per_hour, sum.mean_air_age_s
        );

        if !sum.part_summaries.is_empty() {
            let _ = writeln!(md, "## 3. 장애물별 표면 압력 및 유체력");
            let _ = writeln!(md, "| 부품명 | 침수 면적 (m²) | 평균 정압 (Pa) | 최대 정압 (Pa) | 항력 Fx (N) |");
            let _ = writeln!(md, "|---|---:|---:|---:|---:|");
            for p in &sum.part_summaries {
                let _ = writeln!(
                    md,
                    "| {} | {:.4} | {:.2} | {:.2} | {:.3} |",
                    p.name, p.wetted_area_m2, p.mean_pressure_pa, p.peak_pressure_pa, p.force_n[0]
                );
            }
            md.push('\n');
        }

        let _ = writeln!(md, "## 4. 설계 개선 조언");
        for tip in &sum.advice_ko {
            let _ = writeln!(md, "- {tip}");
        }
        let _ = writeln!(
            md,
            "\n---\n*면책 고지: 본 해석 결과는 설계 검토 및 공학적 참고용이며, 최종 안전·인증 판단은 자격을 갖춘 엔지니어의 검증을 거쳐야 합니다.*"
        );
    } else {
        let _ = writeln!(md, "# KFlow 3D Fluid Dynamics (CFD) Report — {}", display_name(&project.name, false));
        let _ = writeln!(
            md,
            "\n> **Verdict**: **{}** — {}\n",
            sum.overall_verdict.label(false),
            sum.headline_en
        );
        let _ = writeln!(md, "## 1. Simulation Setup");
        let _ = writeln!(md, "- **Category**: {}", project.category.label(false));
        let _ = writeln!(
            md,
            "- **Fluid**: {} (ρ = {:.3} kg/m³, ν = {:.3e} m²/s)",
            project.domain.fluid().name_en,
            project.domain.fluid().density,
            project.domain.fluid().kinematic_viscosity
        );
        let _ = writeln!(
            md,
            "- **Grid**: `{} × {} × {}` (`dx = {:.2} mm`), Backend: `{}` (`{} steps`, `t = {:.3} s`)\n",
            sum.grid_dims[0],
            sum.grid_dims[1],
            sum.grid_dims[2],
            sum.cell_size_mm,
            sum.backend_name,
            sum.steps,
            sum.sim_time_s
        );
        let _ = writeln!(md, "## 2. Key Fluid Engineering Metrics");
        let _ = writeln!(md, "| Metric | Value | Notes |");
        let _ = writeln!(md, "|---|---:|---|");
        let _ = writeln!(
            md,
            "| Peak / Mean Speed | {:.2} / {:.2} m/s | Dead-zone {:.1}% |",
            sum.max_velocity_m_s, sum.mean_velocity_m_s, sum.dead_zone_pct
        );
        let _ = writeln!(
            md,
            "| Pressure Drop ΔP | {:.2} Pa | Cd = {:.3}, Cl = {:.3} |",
            sum.pressure_drop_pa, sum.drag_coeff_cd, sum.lift_coeff_cl
        );
        let _ = writeln!(
            md,
            "| Reynolds Number Re | {:.0} | Mass err {:.1}% |",
            sum.reynolds_number, sum.mass_balance_err_pct
        );
        if sum.fan_flow_cfm > 0.05 {
            let _ = writeln!(md, "| Axial Fan Flow | {:.1} CFM | P-Q + Swirl |", sum.fan_flow_cfm);
        }
        if project.domain.multiphase_vof {
            let _ = writeln!(
                md,
                "| VOF Liquid Volume | {:.3} L | Free-surface |",
                sum.liquid_volume_liters
            );
        }
        if project.domain.species_enabled {
            let _ = writeln!(
                md,
                "| CO₂ Mean / Peak | {:.0} / {:.0} ppm | IAQ |",
                sum.mean_species_ppm, sum.peak_species_ppm
            );
        }
        md.push('\n');
        let _ = writeln!(md, "## 3. Engineering Advice");
        for tip in &sum.advice_en {
            let _ = writeln!(md, "- {tip}");
        }
        let _ = writeln!(
            md,
            "\n---\n*Disclaimer: Numerical guidance for engineering review; final safety certification requires verification by a qualified engineer.*"
        );
    }
    md
}
