//! Post-processing: scalar fields, colormaps, 2D slice rendering, RK4 3D streamlines,
//! iso-surfaces, engineering dimensionless numbers, safety verdicts, and VTK/CSV/Report export.

use std::fmt::Write as _;

use glam::Vec3;
use kflow_model::{find_solid, Language, PartRole, PartThermalMode, Project, ScenarioCategory};
use serde::{Deserialize, Serialize};

use crate::lbm_cpu::{MacroFields, SIGMA_SB};
use crate::voxel::{VoxelGrid, CELL_FAN_DISK, CELL_INLET, CELL_OUTLET, CELL_SOLID};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FieldKind {
    #[default]
    Temperature,
    VelocityMag,
    Pressure,
    Vorticity,
    QCriterion,
    TurbulentViscosity,
    AirAge,
    LiquidFraction,
    SpeciesConc,
}

impl FieldKind {
    pub const ALL: [Self; 9] = [
        Self::Temperature,
        Self::VelocityMag,
        Self::Pressure,
        Self::Vorticity,
        Self::QCriterion,
        Self::TurbulentViscosity,
        Self::AirAge,
        Self::LiquidFraction,
        Self::SpeciesConc,
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Temperature, true) => "온도 T (°C)",
            (Self::Temperature, false) => "Temperature (°C)",
            (Self::VelocityMag, true) => "유속 |u| (m/s)",
            (Self::VelocityMag, false) => "Velocity |u| (m/s)",
            (Self::Pressure, true) => "정압 Δp (Pa)",
            (Self::Pressure, false) => "Gauge Pressure (Pa)",
            (Self::Vorticity, true) => "와도 |ω| (1/s)",
            (Self::Vorticity, false) => "Vorticity |ω| (1/s)",
            (Self::QCriterion, true) => "와류 핵 Q-기준 (1/s²)",
            (Self::QCriterion, false) => "Q-Criterion (1/s²)",
            (Self::TurbulentViscosity, true) => "난류 점성비 νt/ν",
            (Self::TurbulentViscosity, false) => "Eddy Viscosity νt/ν",
            (Self::AirAge, true) => "공기 연령 τ (s)",
            (Self::AirAge, false) => "Mean Air Age (s)",
            (Self::LiquidFraction, true) => "액체 체적률 α (VOF)",
            (Self::LiquidFraction, false) => "Liquid Fraction α (VOF)",
            (Self::SpeciesConc, true) => "CO₂ / 가스 농도 (ppm)",
            (Self::SpeciesConc, false) => "CO₂ / Species (ppm)",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::Temperature => "°C",
            Self::VelocityMag => "m/s",
            Self::Pressure => "Pa",
            Self::Vorticity => "1/s",
            Self::QCriterion => "1/s²",
            Self::TurbulentViscosity => "×ν",
            Self::AirAge => "s",
            Self::LiquidFraction => "α",
            Self::SpeciesConc => "ppm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ColormapKind {
    #[default]
    Thermal,
    Turbo,
    Viridis,
    Coolwarm,
}

impl ColormapKind {
    pub const ALL: [Self; 4] = [Self::Thermal, Self::Turbo, Self::Viridis, Self::Coolwarm];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Thermal, true) => "열화상 (Inferno)",
            (Self::Thermal, false) => "Thermal (Inferno)",
            (Self::Turbo, true) => "표준 유체 (Turbo)",
            (Self::Turbo, false) => "Turbo",
            (Self::Viridis, true) => "색각 친화 (Viridis)",
            (Self::Viridis, false) => "Viridis (Colorblind-safe)",
            (Self::Coolwarm, true) => "양방향 압력 (Coolwarm)",
            (Self::Coolwarm, false) => "Coolwarm (Diverging)",
        }
    }

    pub fn sample(self, t: f32) -> [f32; 3] {
        let x = t.clamp(0.0, 1.0);
        let stops: &[[f32; 3]] = match self {
            Self::Thermal => &[
                [0.05, 0.07, 0.18],
                [0.18, 0.22, 0.56],
                [0.62, 0.16, 0.42],
                [0.91, 0.36, 0.15],
                [0.98, 0.72, 0.16],
                [0.99, 0.96, 0.74],
            ],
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

/// Computes any scalar field over the entire 3D grid along with its `(min, max)` range.
pub fn compute_scalar_field(
    kind: FieldKind,
    grid: &VoxelGrid,
    fields: &MacroFields,
    nu_phys: f32,
) -> (Vec<f32>, f32, f32) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    let mut out = vec![0.0f32; total];
    let inv_2dx = 0.5 / grid.dx.max(1e-6);

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let val = match kind {
                    FieldKind::Temperature => fields.temperature_c[idx],
                    FieldKind::VelocityMag => {
                        let v = fields.velocity[idx];
                        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
                    }
                    FieldKind::Pressure => fields.pressure_pa[idx],
                    FieldKind::TurbulentViscosity => {
                        fields.eddy_viscosity[idx] / nu_phys.max(1e-12)
                    }
                    FieldKind::AirAge => fields.air_age_s[idx],
                    FieldKind::LiquidFraction => fields.liquid_alpha[idx],
                    FieldKind::SpeciesConc => fields.species_ppm[idx],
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
                                // Q = 0.5 * (||Omega||^2 - ||S||^2)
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
                out[idx] = val;
            }
        }
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for (i, &v) in out.iter().enumerate() {
        // For non-thermal fields, exclude solid interior from range calculation
        if kind != FieldKind::Temperature && grid.cell_type[i] == CELL_SOLID {
            continue;
        }
        // Also exclude adiabatic dummy solids from temperature range
        if kind == FieldKind::Temperature
            && grid.cell_type[i] == CELL_SOLID
            && grid.fixed_temp_mask[i] == 0
            && grid.conductivity[i] < 1e-4
        {
            continue;
        }
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointProbe {
    pub position: [f32; 3],
    pub cell_indices: [usize; 3],
    pub is_solid: bool,
    pub velocity: [f32; 3],
    pub speed: f32,
    pub pressure_pa: f32,
    pub temperature_c: f32,
    pub air_age_s: f32,
    pub liquid_alpha: f32,
    pub species_ppm: f32,
}

pub fn probe_at_point(pos: [f32; 3], grid: &VoxelGrid, fields: &MacroFields) -> PointProbe {
    let [nx, ny, nz] = grid.dims;
    let fx = ((pos[0] - grid.origin[0]) / grid.dx - 0.5).clamp(0.0, (nx - 1) as f32);
    let fy = ((pos[1] - grid.origin[1]) / grid.dx - 0.5).clamp(0.0, (ny - 1) as f32);
    let fz = ((pos[2] - grid.origin[2]) / grid.dx - 0.5).clamp(0.0, (nz - 1) as f32);
    let ix = fx.round() as usize;
    let iy = fy.round() as usize;
    let iz = fz.round() as usize;
    let idx = grid.idx(ix, iy, iz);
    let v = sample_trilinear_vec3(&fields.velocity, grid.dims, fx, fy, fz);
    let temp = sample_trilinear_f32(&fields.temperature_c, grid.dims, fx, fy, fz);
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
        temperature_c: temp,
        air_age_s: age,
        liquid_alpha: alpha,
        species_ppm: species,
    }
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
    pub temp_c: f32,
}

#[derive(Clone, Debug)]
pub struct ColoredMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

/// Integrates 3D streamlines using 4th-order Runge-Kutta (`RK4`) from inlets, axial fans, and buoyant plumes.
pub fn trace_streamlines(
    grid: &VoxelGrid,
    fields: &MacroFields,
    max_lines: usize,
) -> Vec<Vec<StreamlinePoint>> {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let lo = Vec3::from_array(grid.origin) + Vec3::splat(dx * 0.6);
    let hi = Vec3::new(
        grid.origin[0] + (nx as f32 - 0.6) * dx,
        grid.origin[1] + (ny as f32 - 0.6) * dx,
        grid.origin[2] + (nz as f32 - 0.6) * dx,
    );

    let mut seeds = Vec::new();
    // Collect inlet, supply-fan, and rotating axial-fan disk seeds first
    let stride = ((nx.max(ny).max(nz)) / 8).max(2);
    for iz in (1..nz.saturating_sub(1)).step_by(stride) {
        for iy in (1..ny.saturating_sub(1)).step_by(stride) {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let ct = grid.cell_type[idx];
                if ct == CELL_INLET || ct == CELL_FAN_DISK {
                    let c = grid.cell_center(ix, iy, iz);
                    let v = Vec3::from_array(grid.prescribed_vel[idx]);
                    let nudge = v.normalize_or_zero() * (dx * 1.1);
                    seeds.push((Vec3::from_array(c) + nudge).clamp(lo, hi));
                }
            }
        }
    }

    // If natural convection (few or no inlets), seed throughout warm buoyant fluid regions
    if seeds.len() < max_lines / 2 {
        let s2 = ((nx.max(ny).max(nz)) / 5).max(2);
        for iz in (2..nz.saturating_sub(2)).step_by(s2) {
            for iy in (2..ny.saturating_sub(2)).step_by(s2) {
                for ix in (2..nx.saturating_sub(2)).step_by(s2) {
                    let idx = grid.idx(ix, iy, iz);
                    if grid.cell_type[idx] == CELL_SOLID {
                        continue;
                    }
                    let v = fields.velocity[idx];
                    if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > 1e-6 {
                        seeds.push(Vec3::from_array(grid.cell_center(ix, iy, iz)));
                    }
                }
            }
        }
    }

    if seeds.len() > max_lines {
        let step = (seeds.len() as f32 / max_lines as f32).max(1.0);
        seeds = (0..max_lines)
            .map(|i| seeds[((i as f32 * step) as usize).min(seeds.len() - 1)])
            .collect();
    }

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

    let max_steps = (nx + ny + nz) * 2;
    let step_len = dx * 0.65;
    let mut lines = Vec::new();

    for seed in seeds {
        let mut pts = Vec::with_capacity(max_steps);
        let mut p = seed;
        for _ in 0..max_steps {
            let Some(v1) = sample_v(p) else { break };
            let sp = v1.length();
            if sp < 1e-4 {
                break;
            }
            let fx = ((p.x - grid.origin[0]) / dx - 0.5).clamp(0.0, (nx - 1) as f32);
            let fy = ((p.y - grid.origin[1]) / dx - 0.5).clamp(0.0, (ny - 1) as f32);
            let fz = ((p.z - grid.origin[2]) / dx - 0.5).clamp(0.0, (nz - 1) as f32);
            let temp = sample_trilinear_f32(&fields.temperature_c, grid.dims, fx, fy, fz);
            pts.push(StreamlinePoint {
                pos: p.to_array(),
                speed: sp,
                temp_c: temp,
            });

            // Normalized spatial RK4 step (`ds = step_len`) so streamlines advance smoothly at any speed
            let d1 = v1 / sp;
            let Some(v2) = sample_v(p + d1 * (0.5 * step_len)) else { break };
            let d2 = v2.normalize_or_zero();
            let Some(v3) = sample_v(p + d2 * (0.5 * step_len)) else { break };
            let d3 = v3.normalize_or_zero();
            let Some(v4) = sample_v(p + d3 * step_len) else { break };
            let d4 = v4.normalize_or_zero();
            let dir = (d1 + 2.0 * d2 + 2.0 * d3 + d4) * (1.0 / 6.0);
            if dir.length_squared() < 1e-6 {
                break;
            }
            p += dir.normalize() * step_len;
        }
        if pts.len() >= 4 {
            lines.push(pts);
        }
    }
    lines
}

/// Converts 3D streamlines into a lit hexagonal-section 3D tube mesh colored by `field`.
pub fn streamlines_to_tube_mesh(
    lines: &[Vec<StreamlinePoint>],
    radius: f32,
    color_by_temp: bool,
    val_min: f32,
    val_max: f32,
    cmap: ColormapKind,
) -> ColoredMesh {
    const SIDES: usize = 6;
    let mut mesh = ColoredMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
    };
    let denom = (val_max - val_min).abs().max(1e-6);

    for line in lines {
        if line.len() < 2 {
            continue;
        }
        let base_v = mesh.positions.len() as u32;
        let mut prev_up = Vec3::Z;

        for (i, pt) in line.iter().enumerate() {
            let p = Vec3::from_array(pt.pos);
            let tangent = if i + 1 < line.len() {
                (Vec3::from_array(line[i + 1].pos) - p).normalize_or_zero()
            } else {
                (p - Vec3::from_array(line[i - 1].pos)).normalize_or_zero()
            };
            if tangent.abs_diff_eq(Vec3::ZERO, 1e-6) {
                continue;
            }
            if tangent.dot(prev_up).abs() > 0.92 {
                prev_up = if tangent.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
            }
            let right = tangent.cross(prev_up).normalize_or_zero();
            let up = right.cross(tangent).normalize_or_zero();
            prev_up = up;

            let scalar = if color_by_temp { pt.temp_c } else { pt.speed };
            let t = ((scalar - val_min) / denom).clamp(0.0, 1.0);
            let rgb = cmap.sample(t);

            for s in 0..SIDES {
                let ang = (s as f32) * std::f32::consts::TAU / (SIDES as f32);
                let n = right * ang.cos() + up * ang.sin();
                mesh.positions.push((p + n * radius).to_array());
                mesh.normals.push(n.to_array());
                mesh.colors.push([rgb[0], rgb[1], rgb[2], 1.0]);
            }
        }

        let rings = (mesh.positions.len() as u32 - base_v) / (SIDES as u32);
        for r in 0..rings.saturating_sub(1) {
            let r0 = base_v + r * (SIDES as u32);
            let r1 = r0 + (SIDES as u32);
            for s in 0..(SIDES as u32) {
                let sn = (s + 1) % (SIDES as u32);
                mesh.indices.extend_from_slice(&[r0 + s, r1 + s, r1 + sn]);
                mesh.indices.extend_from_slice(&[r0 + s, r1 + sn, r0 + sn]);
            }
        }
    }
    mesh
}

/// Extracts a smooth voxel-boundary iso-surface mesh for `scalar >= threshold` in fluid cells.
pub fn extract_isosurface_mesh(
    scalar: &[f32],
    grid: &VoxelGrid,
    threshold: f32,
    rgba: [f32; 4],
) -> ColoredMesh {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let mut mesh = ColoredMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
    };

    let active = |ix: isize, iy: isize, iz: isize| -> bool {
        if ix < 0 || ix >= nx as isize || iy < 0 || iy >= ny as isize || iz < 0 || iz >= nz as isize
        {
            return false;
        }
        let i = grid.idx(ix as usize, iy as usize, iz as usize);
        grid.cell_type[i] != CELL_SOLID && scalar[i] >= threshold
    };

    let mut add_quad = |verts: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = mesh.positions.len() as u32;
        mesh.positions.extend_from_slice(&verts);
        mesh.normals.extend_from_slice(&[normal; 4]);
        mesh.colors.extend_from_slice(&[rgba; 4]);
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    for iz in 1..nz.saturating_sub(1) as isize {
        for iy in 1..ny.saturating_sub(1) as isize {
            for ix in 1..nx.saturating_sub(1) as isize {
                if !active(ix, iy, iz) {
                    continue;
                }
                let x0 = grid.origin[0] + ix as f32 * dx;
                let y0 = grid.origin[1] + iy as f32 * dx;
                let z0 = grid.origin[2] + iz as f32 * dx;
                let (x1, y1, z1) = (x0 + dx, y0 + dx, z0 + dx);

                if !active(ix - 1, iy, iz) {
                    add_quad(
                        [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                        [-1.0, 0.0, 0.0],
                    );
                }
                if !active(ix + 1, iy, iz) {
                    add_quad(
                        [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
                        [1.0, 0.0, 0.0],
                    );
                }
                if !active(ix, iy - 1, iz) {
                    add_quad(
                        [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                        [0.0, -1.0, 0.0],
                    );
                }
                if !active(ix, iy + 1, iz) {
                    add_quad(
                        [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
                        [0.0, 1.0, 0.0],
                    );
                }
                if !active(ix, iy, iz - 1) {
                    add_quad(
                        [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]],
                        [0.0, 0.0, -1.0],
                    );
                }
                if !active(ix, iy, iz + 1) {
                    add_quad(
                        [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                        [0.0, 0.0, 1.0],
                    );
                }
            }
        }
    }
    mesh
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
            (Self::Safe, true) => "안전 · 양호",
            (Self::Safe, false) => "SAFE · Optimal",
            (Self::Caution, true) => "주의 · 여유 부족",
            (Self::Caution, false) => "CAUTION · Marginal",
            (Self::Critical, true) => "위험 · 과열/정체",
            (Self::Critical, false) => "CRITICAL · Overheat / Stagnation",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartThermalSummary {
    pub part_id: u64,
    pub name: String,
    pub heat_watts: f32,
    pub mean_temp_c: f32,
    pub max_temp_c: f32,
    pub warning_limit_c: f32,
    pub max_limit_c: f32,
    pub verdict: SafetyVerdict,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeReading {
    pub id: u64,
    pub name: String,
    pub position: [f32; 3],
    pub probe: PointProbe,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationSummary {
    pub steps: u64,
    pub sim_time_s: f32,
    pub converged: bool,
    pub backend_name: String,
    pub grid_dims: [usize; 3],
    pub cell_size_mm: f32,
    pub max_velocity_m_s: f32,
    pub mean_velocity_m_s: f32,
    pub min_temp_c: f32,
    pub mean_fluid_temp_c: f32,
    pub max_temp_c: f32,
    pub hottest_part_name: Option<String>,
    pub total_heat_watts: f32,
    /// Net surface-to-ambient thermal radiation heat loss [W] (Stefan-Boltzmann)
    pub radiation_heat_watts: f32,
    /// Net fluid enthalpy carried out across open boundaries [W]
    pub convective_heat_out_watts: f32,
    /// Inlet mass flow rate [kg/s]
    pub inlet_mass_flow_kg_s: f32,
    /// Outlet mass flow rate [kg/s]
    pub outlet_mass_flow_kg_s: f32,
    /// Relative mass conservation discrepancy `|m_in - m_out| / max(m_in, m_out) * 100` [%]
    pub mass_balance_err_pct: f32,
    /// Relative thermal energy balance discrepancy `|Q_in - (Q_conv + Q_rad)| / Q_in * 100` [%]
    pub energy_balance_err_pct: f32,
    /// Operating volumetric airflow through rotating axial fan disks [CFM]
    pub fan_flow_cfm: f32,
    /// Total VOF liquid volume [L] (`sum(alpha * dx³) * 1000`)
    pub liquid_volume_liters: f32,
    /// Peak passive scalar species / CO₂ concentration in fluid [ppm]
    pub peak_species_ppm: f32,
    /// Volume-averaged passive scalar species / CO₂ concentration in fluid [ppm]
    pub mean_species_ppm: f32,
    /// Junction-to-ambient thermal resistance `R_theta = (T_max - T_amb) / Q` [K/W]
    pub thermal_resistance_k_w: Option<f32>,
    /// Effective convective heat transfer coefficient `h` [W/(m²·K)]
    pub convective_h_w_m2k: Option<f32>,
    pub nusselt_number: f32,
    pub reynolds_number: f32,
    pub rayleigh_number: f32,
    pub prandtl_number: f32,
    pub pressure_drop_pa: f32,
    pub aero_force_n: [f32; 3],
    pub drag_coeff_cd: f32,
    pub lift_coeff_cl: f32,
    /// Indoor HVAC: Air Changes per Hour [1/h]
    pub air_changes_per_hour: f32,
    /// Mean Age of Air [s]
    pub mean_air_age_s: f32,
    /// Fraction of fluid volume with near-stagnant flow (`|u| < 0.05 * u_mean`) [%]
    pub dead_zone_pct: f32,
    pub overall_verdict: SafetyVerdict,
    pub headline_ko: String,
    pub headline_en: String,
    pub advice_ko: Vec<String>,
    pub advice_en: Vec<String>,
    pub part_summaries: Vec<PartThermalSummary>,
    pub probe_readings: Vec<ProbeReading>,
}

pub fn summarize_simulation(
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    steps: u64,
    backend_name: &str,
) -> SimulationSummary {
    let fluid = project.domain.fluid();
    let dx = grid.dx;
    let t_amb = project.domain.ambient_temp_c;
    let [nx, ny, nz] = grid.dims;
    let slice = nx * ny;
    let rho_cp_fl = (fluid.density * fluid.specific_heat) as f64;
    let cell_area = (dx as f64) * (dx as f64);

    let mut max_vel = 0.0f32;
    let mut sum_vel = 0.0f64;
    let mut sum_fl_temp = 0.0f64;
    let mut sum_age = 0.0f64;
    let mut sum_alpha = 0.0f64;
    let mut sum_species = 0.0f64;
    let mut peak_species = project.domain.species_ambient_ppm;
    let mut fl_count = 0usize;
    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;

    let mut sum_inlet_p = 0.0f64;
    let mut cnt_inlet = 0usize;
    let mut sum_outlet_p = 0.0f64;
    let mut cnt_outlet = 0usize;
    let mut inlet_vol_flow = 0.0f64;
    let mut open_inflow_vol = 0.0f64;
    let mut outlet_vol_flow = 0.0f64;
    let mut conv_heat_out = 0.0f64;

    for (i, &ct) in grid.cell_type.iter().enumerate() {
        let t = fields.temperature_c[i];
        if !(ct == CELL_SOLID && grid.fixed_temp_mask[i] == 0 && grid.conductivity[i] < 1e-4) {
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }
        if ct != CELL_SOLID {
            let v = fields.velocity[i];
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            max_vel = max_vel.max(sp);
            sum_vel += sp as f64;
            sum_fl_temp += t as f64;
            sum_age += fields.air_age_s[i] as f64;
            sum_alpha += fields.liquid_alpha[i].clamp(0.0, 1.0) as f64;
            let sp_ppm = fields.species_ppm[i];
            sum_species += sp_ppm as f64;
            peak_species = peak_species.max(sp_ppm);
            fl_count += 1;
        }
        if ct == CELL_INLET {
            sum_inlet_p += fields.pressure_pa[i] as f64;
            cnt_inlet += 1;
            let v = grid.prescribed_vel[i];
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() as f64;
            let qv = sp * cell_area;
            inlet_vol_flow += qv;
            conv_heat_out -= rho_cp_fl * qv * ((t - t_amb) as f64);
        } else if ct == CELL_OUTLET {
            sum_outlet_p += fields.pressure_pa[i] as f64;
            cnt_outlet += 1;
            let iz = i / slice;
            let rem = i - iz * slice;
            let iy = rem / nx;
            let ix = rem - iy * nx;
            let v = fields.velocity[i];
            let u_out = if ix == nx - 1 {
                v[0]
            } else if ix == 0 {
                -v[0]
            } else if iy == ny - 1 {
                v[1]
            } else if iy == 0 {
                -v[1]
            } else if iz == nz - 1 {
                v[2]
            } else if iz == 0 {
                -v[2]
            } else {
                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
            } as f64;
            let qv = u_out * cell_area;
            if qv >= 0.0 {
                outlet_vol_flow += qv;
                conv_heat_out += rho_cp_fl * qv * ((t - t_amb) as f64);
            } else {
                open_inflow_vol += -qv;
                conv_heat_out -= rho_cp_fl * (-qv) * ((t - t_amb) as f64);
            }
        }
    }

    if !min_t.is_finite() {
        min_t = t_amb;
        max_t = t_amb;
    }
    let mean_vel = if fl_count > 0 {
        (sum_vel / fl_count as f64) as f32
    } else {
        0.0
    };
    let mean_fl_temp = if fl_count > 0 {
        (sum_fl_temp / fl_count as f64) as f32
    } else {
        t_amb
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

    let mut stagnant_cnt = 0usize;
    let stag_thresh = (mean_vel * 0.12).max(0.015);
    for (i, &ct) in grid.cell_type.iter().enumerate() {
        if ct != CELL_SOLID {
            let v = fields.velocity[i];
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if sp < stag_thresh {
                stagnant_cnt += 1;
            }
        }
    }
    let dead_zone_pct = if fl_count > 0 {
        100.0 * stagnant_cnt as f32 / fl_count as f32
    } else {
        0.0
    };

    // Per-part thermal summaries, Stefan-Boltzmann surface radiation integral, and Axial Fan operating CFM
    let mut part_sum_t = vec![0.0f64; project.parts.len()];
    let mut part_max_t = vec![f32::NEG_INFINITY; project.parts.len()];
    let mut part_cnt = vec![0usize; project.parts.len()];
    let mut fan_uax_vol = vec![0.0f64; project.parts.len()];
    let mut solid_wet_area = 0.0f32;
    let mut rad_watts = 0.0f64;
    let t_rad_k = (project.domain.radiation_ambient_c + 273.15).clamp(50.0, 2500.0) as f64;
    let t_rad_k4 = t_rad_k.powi(4);

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let pi = grid.part_index[idx] as usize;
                let ct = grid.cell_type[idx];
                if pi < project.parts.len() {
                    let t = fields.temperature_c[idx];
                    part_sum_t[pi] += t as f64;
                    part_max_t[pi] = part_max_t[pi].max(t);
                    part_cnt[pi] += 1;

                    if ct == CELL_FAN_DISK {
                        let ax = grid.prescribed_vel[idx];
                        let v = fields.velocity[idx];
                        let u_ax = (v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2]) as f64;
                        fan_uax_vol[pi] += u_ax * (dx as f64).powi(3);
                    }

                    if ct == CELL_SOLID {
                        let eps = grid.emissivity[idx] as f64;
                        let t_s_k4 = ((t as f64 + 273.15).clamp(150.0, 2500.0)).powi(4);
                        for (ox, oy, oz) in [
                            (-1i32, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ] {
                            let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                            if nxi >= 0
                                && nxi < nx as i32
                                && nyi >= 0
                                && nyi < ny as i32
                                && nzi >= 0
                                && nzi < nz as i32
                            {
                                let nb = grid.idx(nxi as usize, nyi as usize, nzi as usize);
                                if grid.cell_type[nb] != CELL_SOLID {
                                    solid_wet_area += dx * dx;
                                    if project.domain.radiation_enabled && eps > 0.0 {
                                        rad_watts +=
                                            eps * (SIGMA_SB as f64) * (dx as f64 * dx as f64) * (t_s_k4 - t_rad_k4);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut fan_vol_flow_m3s = 0.0f64;
    for (pi, part) in project.parts.iter().enumerate() {
        if let PartRole::AxialFan { axis, .. } = &part.role {
            let ax = Vec3::from_array(*axis).normalize_or(Vec3::X);
            let disk_len = match &part.shape {
                kflow_model::PartShape::Cylinder {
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
                    (span.x * ax.x.abs() + span.y * ax.y.abs() + span.z * ax.z.abs()).max(dx) as f64
                }
            };
            fan_vol_flow_m3s += (fan_uax_vol[pi] / disk_len).max(0.0);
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

    let mut part_summaries = Vec::new();
    let mut overall_verdict = SafetyVerdict::Safe;
    let mut hottest_part_name = None;
    let mut hottest_part_temp = f32::NEG_INFINITY;

    for (pi, part) in project.parts.iter().enumerate() {
        if !part.visible || part_cnt[pi] == 0 {
            continue;
        }
        let PartRole::Solid {
            material_id,
            thermal,
        } = &part.role
        else {
            continue;
        };
        if matches!(thermal, PartThermalMode::Adiabatic) {
            continue;
        }
        let mat = find_solid(material_id);
        let watts = match thermal {
            PartThermalMode::HeatPower { watts } => *watts,
            _ => 0.0,
        };
        let p_mean = (part_sum_t[pi] / part_cnt[pi] as f64) as f32;
        let p_max = part_max_t[pi];
        if p_max > hottest_part_temp {
            hottest_part_temp = p_max;
            hottest_part_name = Some(part.name.clone());
        }
        let verdict = if p_max >= mat.max_temp_c {
            SafetyVerdict::Critical
        } else if p_max >= mat.warning_temp_c {
            SafetyVerdict::Caution
        } else {
            SafetyVerdict::Safe
        };
        if verdict == SafetyVerdict::Critical {
            overall_verdict = SafetyVerdict::Critical;
        } else if verdict == SafetyVerdict::Caution && overall_verdict == SafetyVerdict::Safe {
            overall_verdict = SafetyVerdict::Caution;
        }

        part_summaries.push(PartThermalSummary {
            part_id: part.id,
            name: part.name.clone(),
            heat_watts: watts,
            mean_temp_c: p_mean,
            max_temp_c: p_max,
            warning_limit_c: mat.warning_temp_c,
            max_limit_c: mat.max_temp_c,
            verdict,
        });
    }

    let total_q = project.total_heat_watts();
    let delta_t = (max_t - t_amb).max(0.0);
    let r_theta = if total_q > 0.05 {
        Some(delta_t / total_q)
    } else {
        None
    };
    let conv_h = if total_q > 0.05 && solid_wet_area > 1e-8 && delta_t > 0.05 {
        Some(total_q / (solid_wet_area * delta_t))
    } else {
        None
    };

    let d_size = project.domain.size();
    let l_char = (d_size[0].min(d_size[1]).max(d_size[2] * 0.5)).max(0.01);
    let u_ref = max_vel.max(mean_vel).max(1e-4);
    let re = (u_ref * l_char / fluid.kinematic_viscosity).max(0.0);
    let g_mag = (project.domain.gravity[0].powi(2)
        + project.domain.gravity[1].powi(2)
        + project.domain.gravity[2].powi(2))
    .sqrt();
    let ra = (g_mag * fluid.thermal_expansion * delta_t.max(0.1) * l_char.powi(3))
        / (fluid.kinematic_viscosity * fluid.thermal_diffusivity()).max(1e-18);
    let pr = fluid.prandtl();
    let nu = if let Some(h) = conv_h {
        (h * l_char / fluid.thermal_conductivity).max(1.0)
    } else {
        (0.664 * re.sqrt() * pr.cbrt()).max(1.0)
    };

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

    // Frontal reference area for Cd / Cl
    let mut proj_yz = 0.0f32;
    for iy in 1..ny.saturating_sub(1) {
        for iz in 1..nz.saturating_sub(1) {
            let any_part = (1..nx.saturating_sub(1)).any(|ix| {
                let id = grid.idx(ix, iy, iz);
                grid.cell_type[id] == CELL_SOLID && grid.part_index[id] != u16::MAX
            });
            if any_part {
                proj_yz += dx * dx;
            }
        }
    }
    let q_dyn = 0.5 * fluid.density * mean_vel.max(max_vel * 0.7).powi(2);
    let denom_aero = (q_dyn * proj_yz.max(dx * dx)).max(1e-6);
    let cd = (fields.aero_force_n[0].abs() / denom_aero).clamp(0.0, 9.99);
    let cl = (fields.aero_force_n[2] / denom_aero).clamp(-9.99, 9.99);

    let fluid_vol = (fl_count as f64) * (dx as f64).powi(3);
    let ach = if fluid_vol > 1e-9 {
        ((inlet_vol_flow * 3600.0) / fluid_vol) as f32
    } else {
        0.0
    };

    if project.category == ScenarioCategory::IndoorHvac
        && dead_zone_pct > 45.0
        && overall_verdict == SafetyVerdict::Safe
    {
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

    let rad_w_f32 = rad_watts as f32;
    let convective_heat_out_watts = conv_heat_out as f32;
    let energy_balance_err_pct = if total_q > 0.05 && !project.domain.transient_thermal {
        ((total_q - (convective_heat_out_watts + rad_w_f32)).abs() / total_q * 100.0).min(100.0)
    } else {
        0.0
    };
    let probe_readings: Vec<ProbeReading> = project
        .probes
        .iter()
        .map(|mp| ProbeReading {
            id: mp.id,
            name: mp.name.clone(),
            position: mp.position,
            probe: probe_at_point(mp.position, grid, fields),
        })
        .collect();

    let (headline_ko, headline_en, advice_ko, advice_en) = build_plain_advice(
        project,
        overall_verdict,
        max_t,
        mean_fl_temp,
        r_theta,
        dp,
        dead_zone_pct,
        ach,
        rad_w_f32,
        fan_flow_cfm,
        liquid_volume_liters,
        peak_species,
        mean_species_ppm,
        &hottest_part_name,
    );

    SimulationSummary {
        steps,
        sim_time_s: fields.sim_time_s,
        converged: false,
        backend_name: backend_name.to_string(),
        grid_dims: grid.dims,
        cell_size_mm: dx * 1000.0,
        max_velocity_m_s: max_vel,
        mean_velocity_m_s: mean_vel,
        min_temp_c: min_t,
        mean_fluid_temp_c: mean_fl_temp,
        max_temp_c: max_t,
        hottest_part_name,
        total_heat_watts: total_q,
        radiation_heat_watts: rad_w_f32,
        convective_heat_out_watts,
        inlet_mass_flow_kg_s,
        outlet_mass_flow_kg_s,
        mass_balance_err_pct,
        energy_balance_err_pct,
        fan_flow_cfm,
        liquid_volume_liters,
        peak_species_ppm: peak_species,
        mean_species_ppm,
        thermal_resistance_k_w: r_theta,
        convective_h_w_m2k: conv_h,
        nusselt_number: nu,
        reynolds_number: re,
        rayleigh_number: ra,
        prandtl_number: pr,
        pressure_drop_pa: dp,
        aero_force_n: fields.aero_force_n,
        drag_coeff_cd: cd,
        lift_coeff_cl: cl,
        air_changes_per_hour: ach,
        mean_air_age_s: mean_age,
        dead_zone_pct,
        overall_verdict,
        headline_ko,
        headline_en,
        advice_ko,
        advice_en,
        part_summaries,
        probe_readings,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_plain_advice(
    project: &Project,
    verdict: SafetyVerdict,
    max_t: f32,
    mean_fl_t: f32,
    r_theta: Option<f32>,
    dp: f32,
    dead_zone_pct: f32,
    ach: f32,
    rad_watts: f32,
    fan_cfm: f32,
    liquid_liters: f32,
    peak_species_ppm: f32,
    mean_species_ppm: f32,
    hottest: &Option<String>,
) -> (String, String, Vec<String>, Vec<String>) {
    let part_ko = hottest.as_deref().unwrap_or("핵심 부품");
    let part_en = hottest.as_deref().unwrap_or("Peak component");

    let (head_ko, head_en) = if project.domain.multiphase_vof {
        (
            format!(
                "자유표면 VOF 다상 유동 해석 중 — 수체 총 부피 {liquid_liters:.2} L (질량 보존), 최대 유속을 실시간 추적합니다."
            ),
            format!(
                "Multiphase VOF free-surface tracking active — conserved liquid volume {liquid_liters:.2} L."
            ),
        )
    } else {
        match verdict {
            SafetyVerdict::Safe => (
                format!(
                    "최고 온도 {max_t:.1} °C ({part_ko}) — 허용 한도 이내에서 안정적으로 냉각·유동 중입니다."
                ),
                format!(
                    "Peak temperature {max_t:.1} °C ({part_en}) — safely within thermal & flow limits."
                ),
            ),
            SafetyVerdict::Caution => (
                format!(
                    "최고 온도 {max_t:.1} °C ({part_ko}) — 주의 구간에 근접해 방열·환기 여유 확보가 권장됩니다."
                ),
                format!(
                    "Peak temperature {max_t:.1} °C ({part_en}) — approaching caution threshold; margin improvement advised."
                ),
            ),
            SafetyVerdict::Critical => (
                format!(
                    "최고 온도 {max_t:.1} °C ({part_ko}) — 허용 한도를 초과했거나 심각한 열·공기 정체가 발생했습니다!"
                ),
                format!(
                    "Peak temperature {max_t:.1} °C ({part_en}) — exceeds safe thermal or IAQ operating limit!"
                ),
            ),
        }
    };

    let mut adv_ko = Vec::new();
    let mut adv_en = Vec::new();

    if let Some(rt) = r_theta {
        adv_ko.push(format!(
            "전체 열저항 Rθ = {rt:.3} K/W (발열 1 W당 {rt:.2} °C 상승). 풍속을 1.5배 높이면 대류 경계층이 얇아져 열저항을 약 18~22% 낮출 수 있습니다."
        ));
        adv_en.push(format!(
            "Junction-to-ambient thermal resistance Rθ = {rt:.3} K/W. Increasing airflow velocity by 1.5× typically reduces convective resistance by ~18–22%."
        ));
    }
    if project.domain.radiation_enabled && rad_watts.abs() > 0.05 {
        adv_ko.push(format!(
            "표면 복사 방열량 Q_rad = {rad_watts:.2} W (Stefan-Boltzmann). 흑색 아노다이징(ε = 0.85) 적용 시 자연대류 구간의 방열 성능이 크게 향상됩니다."
        ));
        adv_en.push(format!(
            "Surface thermal radiation Q_rad = {rad_watts:.2} W (Stefan-Boltzmann). Black anodizing (ε = 0.85) markedly improves passive cooling."
        ));
    }
    if fan_cfm > 0.1 {
        adv_ko.push(format!(
            "회전 축류팬 작동 풍량 Q = {fan_cfm:.1} CFM (P-Q 곡선 + 블레이드 스월 반영). 필터 손실이나 핀 간격이 변하면 작동 풍량이 자동 재계산됩니다."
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
            "유동 정체 구역(Dead-zone)이 전체 유체 체적의 {dead_zone_pct:.0}%를 차지합니다. 배기구 위치 조정이나 가이드 베인(Kreate에서 배플 모델링) 추가가 효과적입니다."
        ));
        adv_en.push(format!(
            "Stagnant recirculation zones occupy {dead_zone_pct:.0}% of fluid volume. Adding a guide baffle in Kreate or relocating the exhaust vent will improve sweep efficiency."
        ));
    }
    if project.category == ScenarioCategory::IndoorHvac {
        adv_ko.push(format!(
            "실내 평균 기온 {mean_fl_t:.1} °C, 시간당 환기 횟수 {ach:.1} ACH — 사무 공간 권장 기준(4~8 ACH, 22~26 °C)과 비교해 급기 풍량·온도를 조절하세요."
        ));
        adv_en.push(format!(
            "Mean room air temperature {mean_fl_t:.1} °C, ventilation rate {ach:.1} ACH (recommended office range: 4–8 ACH, 22–26 °C)."
        ));
    }
    if dp > 120.0 {
        adv_ko.push(format!(
            "입·출구 정압 강하 ΔP = {dp:.1} Pa — 핀 간격이 좁아 팬 정압 부하가 큽니다. 핀 개수를 줄이거나 핀 간격을 넓혀 팬 작동점을 확인하세요."
        ));
        adv_en.push(format!(
            "Static pressure drop ΔP = {dp:.1} Pa — verify fan P-Q curve margin or widen fin spacing."
        ));
    }
    if adv_ko.is_empty() {
        adv_ko.push("현재 유동 분포와 온도 구배가 고르게 형성되어 있습니다. 정밀 격자 모드로 최종 검증해 보세요.".into());
        adv_en.push("Flow and temperature gradients are well-balanced. Run Fine grid preset for final verification.".into());
    }

    (head_ko, head_en, adv_ko, adv_en)
}

/// Exports 3D fields as Legacy ASCII VTK (`STRUCTURED_POINTS`) readable directly by ParaView / VisIt.
pub fn export_vtk(grid: &VoxelGrid, fields: &MacroFields) -> String {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    let mut s = String::with_capacity(total * 64);
    let _ = writeln!(s, "# vtk DataFile Version 3.0");
    let _ = writeln!(s, "KFlow 3D Multiphysics CFD & Conjugate Heat Transfer");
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

    let _ = writeln!(s, "SCALARS temperature_C float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &t in &fields.temperature_c {
        let _ = writeln!(s, "{t:.4}");
    }

    let _ = writeln!(s, "SCALARS pressure_Pa float 1");
    let _ = writeln!(s, "LOOKUP_TABLE default");
    for &p in &fields.pressure_pa {
        let _ = writeln!(s, "{p:.4}");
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

/// Exports a 2D slice plane (`axis`: 0=X, 1=Y, 2=Z; `index`: slice index) to CSV.
pub fn export_slice_csv(
    grid: &VoxelGrid,
    fields: &MacroFields,
    axis: usize,
    index: usize,
) -> String {
    let [nx, ny, nz] = grid.dims;
    let mut csv = String::from(
        "x_m,y_m,z_m,cell_type,ux_m_s,uy_m_s,uz_m_s,speed_m_s,pressure_Pa,temperature_C,air_age_s,liquid_alpha,species_ppm\n",
    );

    let emit = |ix: usize, iy: usize, iz: usize, out: &mut String| {
        let idx = grid.idx(ix, iy, iz);
        let c = grid.cell_center(ix, iy, iz);
        let v = fields.velocity[idx];
        let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let _ = writeln!(
            out,
            "{:.5},{:.5},{:.5},{},{:.5},{:.5},{:.5},{:.5},{:.3},{:.3},{:.3},{:.4},{:.2}",
            c[0],
            c[1],
            c[2],
            grid.cell_type[idx],
            v[0],
            v[1],
            v[2],
            sp,
            fields.pressure_pa[idx],
            fields.temperature_c[idx],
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
    let _ = writeln!(out, "# Generated by KFlow CFD Simulator");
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

/// Generates a clean Markdown engineering analysis report with disclaimer (matching KStruct standards).
pub fn export_markdown_report(project: &Project, sum: &SimulationSummary, lang: Language) -> String {
    let ko = lang.is_ko();
    let mut md = String::new();
    if ko {
        let _ = writeln!(md, "# KFlow 다중물리 열·유동 해석 보고서 — {}", project.name);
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
            "- **작동 유체**: {} (주변 온도 {:.1} °C)",
            project.domain.fluid().name_ko,
            project.domain.ambient_temp_c
        );
        let _ = writeln!(
            md,
            "- **활성 물리 모델**: 부력({}) · 표면 복사({}) · 다상 VOF({}) · CO₂ 확산({})",
            if project.domain.buoyancy_enabled { "ON" } else { "OFF" },
            if project.domain.radiation_enabled { "ON" } else { "OFF" },
            if project.domain.multiphase_vof { "ON" } else { "OFF" },
            if project.domain.species_enabled { "ON" } else { "OFF" },
        );
        let _ = writeln!(
            md,
            "- **격자 해상도**: `{} × {} × {}` (셀 간격 `{:.2} mm`), 가속 엔진: `{}` ({} 스텝, 물리 시간 `t = {:.2} s`{})",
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
            "- **총 발열량**: `{:.2} W` · **질량 보존 오차**: `{:.1}%` · **에너지 수지 오차**: `{:.1}%`\n",
            sum.total_heat_watts, sum.mass_balance_err_pct, sum.energy_balance_err_pct
        );

        let _ = writeln!(md, "## 2. 핵심 공학 지표");
        let _ = writeln!(md, "| 지표 | 값 | 비고 |");
        let _ = writeln!(md, "|---|---:|---|");
        let _ = writeln!(
            md,
            "| 최고 온도 $T_{{\\max}}$ | {:.2} °C | {} |",
            sum.max_temp_c,
            sum.hottest_part_name.as_deref().unwrap_or("-")
        );
        let _ = writeln!(
            md,
            "| 유체 평균 온도 $T_{{\\text{{fluid}}}}$ | {:.2} °C | 최저 {:.2} °C |",
            sum.mean_fluid_temp_c, sum.min_temp_c
        );
        if let Some(rt) = sum.thermal_resistance_k_w {
            let _ = writeln!(
                md,
                "| 시스템 열저항 $R_\\theta$ | {:.4} K/W | $(T_{{\\max}} - T_{{\\text{{amb}}}}) / Q$ |",
                rt
            );
        }
        if project.domain.radiation_enabled {
            let _ = writeln!(
                md,
                "| 표면 복사 방열량 $Q_{{\\text{{rad}}}}$ | {:.2} W | Stefan-Boltzmann 복사 냉각 |",
                sum.radiation_heat_watts
            );
        }
        if sum.fan_flow_cfm > 0.05 {
            let _ = writeln!(
                md,
                "| 축류팬 작동 풍량 $Q_{{\\text{{fan}}}}$ | {:.1} CFM | P-Q 곡선 + 회전 스월 |",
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
            "| 평균 Nusselt 수 $Nu$ | {:.2} | Pr = {:.2}, Re = {:.0}, Ra = {:.2e} |",
            sum.nusselt_number, sum.prandtl_number, sum.reynolds_number, sum.rayleigh_number
        );
        let _ = writeln!(
            md,
            "| 최대 / 평균 유속 | {:.2} / {:.2} m/s | 정체 구역 비율 {:.1}% |",
            sum.max_velocity_m_s, sum.mean_velocity_m_s, sum.dead_zone_pct
        );
        let _ = writeln!(
            md,
            "| 정압 강하 $\\Delta P$ | {:.2} Pa | 공력 $C_d = {:.3}, C_l = {:.3}$ |",
            sum.pressure_drop_pa, sum.drag_coeff_cd, sum.lift_coeff_cl
        );
        let _ = writeln!(
            md,
            "| 환기 횟수 / 공기 연령 | {:.2} ACH / {:.1} s | 실내 공조 지표 |",
            sum.air_changes_per_hour, sum.mean_air_age_s
        );
        let _ = writeln!(
            md,
            "| 질량 유량 (입구 / 출구) | {:.4} / {:.4} kg/s | 오차 {:.1}% |\n",
            sum.inlet_mass_flow_kg_s, sum.outlet_mass_flow_kg_s, sum.mass_balance_err_pct
        );

        if !sum.part_summaries.is_empty() {
            let _ = writeln!(md, "## 3. 부품별 열 안전 판정");
            let _ = writeln!(
                md,
                "| 부품명 | 발열량 (W) | 평균 온도 (°C) | 최고 온도 (°C) | 허용 한계 (°C) | 판정 |"
            );
            let _ = writeln!(md, "|---|---:|---:|---:|---:|---|");
            for p in &sum.part_summaries {
                let _ = writeln!(
                    md,
                    "| {} | {:.1} | {:.1} | {:.1} | {:.0} | {} |",
                    p.name,
                    p.heat_watts,
                    p.mean_temp_c,
                    p.max_temp_c,
                    p.max_limit_c,
                    p.verdict.label(true)
                );
            }
            let _ = writeln!(md);
        }

        if !sum.probe_readings.is_empty() {
            let _ = writeln!(md, "## 4. 가상 열전대 / 모니터 프로브 측정값");
            let _ = writeln!(
                md,
                "| 센서명 | 위치 (mm) | 온도 (°C) | 유속 (m/s) | 정압 (Pa) |"
            );
            let _ = writeln!(md, "|---|---:|---:|---:|---:|");
            for pr in &sum.probe_readings {
                let _ = writeln!(
                    md,
                    "| {} | ({:.1}, {:.1}, {:.1}) | {:.2} | {:.3} | {:.2} |",
                    pr.name,
                    pr.position[0] * 1000.0,
                    pr.position[1] * 1000.0,
                    pr.position[2] * 1000.0,
                    pr.probe.temperature_c,
                    pr.probe.speed,
                    pr.probe.pressure_pa
                );
            }
            let _ = writeln!(md);
        }

        let _ = writeln!(md, "## 5. 설계 개선 조언");
        for tip in &sum.advice_ko {
            let _ = writeln!(md, "- {tip}");
        }
        let _ = writeln!(md, "\n---\n*본 해석 결과는 초기 설계 검토를 돕는 수치 시뮬레이션 참고 자료이며, 실제 제작 및 안전 인증 여부는 자격을 갖춘 엔지니어가 최종 판단해야 합니다.*");
    } else {
        let _ = writeln!(
            md,
            "# KFlow Multiphysics CFD & Thermal Analysis Report — {}",
            project.name
        );
        let _ = writeln!(
            md,
            "\n> **Verdict**: **{}** — {}\n",
            sum.overall_verdict.label(false),
            sum.headline_en
        );
        let _ = writeln!(
            md,
            "- **Grid**: `{} × {} × {}` (`{:.2} mm`), Backend: `{}` ({} steps, `t = {:.2} s`{})",
            sum.grid_dims[0],
            sum.grid_dims[1],
            sum.grid_dims[2],
            sum.cell_size_mm,
            sum.backend_name,
            sum.steps,
            sum.sim_time_s,
            if sum.converged { ", converged" } else { "" }
        );
        let _ = writeln!(
            md,
            "- **Peak Temp**: `{:.2} °C`, **Q_rad**: `{:.2} W`, **Fan**: `{:.1} CFM`, **CO₂**: `{:.0} ppm`, **VOF Vol**: `{:.2} L`",
            sum.max_temp_c,
            sum.radiation_heat_watts,
            sum.fan_flow_cfm,
            sum.peak_species_ppm,
            sum.liquid_volume_liters
        );
        let _ = writeln!(
            md,
            "- **Conservation Audit**: Mass balance error `{:.1}%` (`{:.4}` vs `{:.4} kg/s`), Energy balance error `{:.1}%`\n",
            sum.mass_balance_err_pct,
            sum.inlet_mass_flow_kg_s,
            sum.outlet_mass_flow_kg_s,
            sum.energy_balance_err_pct
        );
        if !sum.probe_readings.is_empty() {
            let _ = writeln!(md, "## Virtual Thermocouple Probes");
            let _ = writeln!(md, "| Sensor | Position (mm) | Temp (°C) | Speed (m/s) | Pressure (Pa) |");
            let _ = writeln!(md, "|---|---:|---:|---:|---:|");
            for pr in &sum.probe_readings {
                let _ = writeln!(
                    md,
                    "| {} | ({:.1}, {:.1}, {:.1}) | {:.2} | {:.3} | {:.2} |",
                    pr.name,
                    pr.position[0] * 1000.0,
                    pr.position[1] * 1000.0,
                    pr.position[2] * 1000.0,
                    pr.probe.temperature_c,
                    pr.probe.speed,
                    pr.probe.pressure_pa
                );
            }
            let _ = writeln!(md);
        }
        for tip in &sum.advice_en {
            let _ = writeln!(md, "- {tip}");
        }
        let _ = writeln!(md, "\n---\n*Simulation results are intended for engineering design guidance; final safety certification must be verified by a qualified engineer.*");
    }
    md
}
