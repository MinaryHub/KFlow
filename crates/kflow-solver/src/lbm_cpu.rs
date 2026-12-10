//! Multi-threaded CPU 3D pure fluid dynamics (CFD) solver:
//! - Fluid Momentum: D3Q19 Regularized LBM + Smagorinsky SGS LES + Axial Fan P-Q/Swirl + Porous Darcy Forcing
//! - Multiphase Free-Surface: Conservative MULES VOF + Gravity + Brackbill CSF Surface Tension
//! - Ventilation & Transport: Passive Scalar Species (CO₂) & Mean Age of Air (`tau_age` [s])

use kflow_model::{FaceBoundary, Project, TurbulenceModel};
use rayon::prelude::*;

use crate::voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL, CELL_OUTLET, CELL_POROUS,
    CELL_SOLID, THERMAL_MODE_CHT_SOLID, THERMAL_MODE_FIXED_T,
};

pub const Q: usize = 19;

pub const CX: [i32; Q] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
pub const CY: [i32; Q] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
pub const CZ: [i32; Q] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];

pub const OPP: [usize; Q] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
];

pub const WEIGHTS: [f32; Q] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Specular reflection lookup when hitting a Free-Slip Symmetry plane normal to X, Y, or Z.
pub fn reflect_dir(dir: usize, flip_x: bool, flip_y: bool, flip_z: bool) -> usize {
    let tx = if flip_x { -CX[dir] } else { CX[dir] };
    let ty = if flip_y { -CY[dir] } else { CY[dir] };
    let tz = if flip_z { -CZ[dir] } else { CZ[dir] };
    for k in 0..Q {
        if CX[k] == tx && CY[k] == ty && CZ[k] == tz {
            return k;
        }
    }
    dir
}

/// Number of initial LBM steps over which prescribed inlet velocity ramps smoothly (0.25 -> 1.0)
/// to eliminate startup acoustic shockwaves.
pub const INLET_RAMP_STEPS: u64 = 32;

/// Smooth cosine inlet velocity startup ramp factor in `[0.25, 1.0]`.
#[inline]
pub fn inlet_ramp_factor(step_count: u64) -> f32 {
    if step_count >= INLET_RAMP_STEPS {
        return 1.0;
    }
    let t = (step_count as f32) / (INLET_RAMP_STEPS as f32);
    0.25 + 0.75 * 0.5 * (1.0 - (std::f32::consts::PI * t).cos())
}

/// Evaluates normalized fan P-Q thrust factor from a 4-point LUT `[p(0.25), p(0.50), p(0.75), p(1.00)]`.
#[inline]
pub fn eval_fan_lut_factor(ratio: f32, lut: [f32; 4]) -> f32 {
    if ratio <= 0.0 {
        return (1.0 - 0.5 * ratio).clamp(0.0, 1.25);
    }
    if ratio >= 1.0 {
        return (lut[3] - (ratio - 1.0)).clamp(-0.5, 1.0);
    }
    let scaled = ratio * 4.0;
    let seg = (scaled.floor() as usize).min(3);
    let t = scaled - seg as f32;
    let (y0, y1) = match seg {
        0 => (1.0, lut[0]),
        1 => (lut[0], lut[1]),
        2 => (lut[1], lut[2]),
        _ => (lut[2], lut[3]),
    };
    (y0 + (y1 - y0) * t).clamp(-0.5, 1.2)
}

/// Analytical explicit Werner-Wengle (1993) 1/7th power-law wall model returning `τ_w / ρ = u_τ²` [m²/s²].
/// Matches the viscous sublayer continuously at `y+ = 11.81` (`u_c = 139.476 * ν / y`) without Newton iterations.
#[inline]
pub fn werner_wengle_tau_over_rho(speed: f32, y_wall: f32, nu_phys: f32) -> f32 {
    let u = speed.abs();
    let y = y_wall.max(1e-6);
    let nu = nu_phys.max(1e-12);
    let u_c = 139.476 * nu / y;
    if u <= u_c {
        nu * u / y
    } else {
        let u_tau = (u / 8.3).powf(0.875) * (nu / y).powf(0.125);
        u_tau * u_tau
    }
}

#[derive(Clone, Debug)]
pub struct LatticeScaling {
    pub dx: f32,
    pub dt: f32,
    pub vel_scale: f32, // u_phys = u_lb * vel_scale (where vel_scale = dx / dt)
    pub tau0: f32,
    pub nu_lb: f32,
    pub cs_les: f32,
    pub wale_les: bool,
    pub non_reflecting_outlet: bool,
    pub rho_phys: f32,
    pub nu_phys: f32,
    pub cp_fluid: f32,
    pub k_fluid: f32,
    pub gravity_phys: [f32; 3],
    pub multiphase_vof: bool,
    pub vof_liquid_density: f32,
    pub vof_surface_tension: f32,
    pub species_enabled: bool,
    pub species_ambient_ppm: f32,
    pub species_diffusivity: f32,
    pub thermal_enabled: bool,
    pub ambient_temp_c: f32,
    pub heat_source_temp_c: f32,
    pub thermal_expansion_beta: f32,
}

impl LatticeScaling {
    pub fn from_project(project: &Project, grid: &VoxelGrid) -> Self {
        let fluid = project.domain.fluid();
        let dx = grid.dx;

        // Estimate characteristic physical velocity from inlets, moving walls, rotating fans, VOF wave speed, or buoyancy.
        let mut u_max_forced = 0.0f32;
        let mut any_cht_power = false;
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            if ct == CELL_INLET || ct == CELL_MOVING_WALL {
                let v = grid.prescribed_vel[i];
                let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                u_max_forced = u_max_forced.max(sp);
            } else if ct == CELL_FAN_DISK {
                u_max_forced = u_max_forced.max(grid.fan_pq[i][1] * 0.55);
            }
            if grid.thermal_mode[i] == THERMAL_MODE_CHT_SOLID && grid.thermal_power_or_temp[i] > 0.0
            {
                any_cht_power = true;
            }
        }

        let size = project.domain.size();
        let g_mag = (project.domain.gravity[0].powi(2)
            + project.domain.gravity[1].powi(2)
            + project.domain.gravity[2].powi(2))
        .sqrt()
        .max(0.1);

        let u_char = if project.domain.multiphase_vof {
            let h_est = size[2].max(0.05);
            (1.15 * (g_mag * h_est).sqrt()).max(u_max_forced).clamp(0.4, 8.0)
        } else if u_max_forced > 1e-3 {
            u_max_forced
        } else if project.domain.thermal_enabled {
            let h_est = size[2].max(0.05);
            let dt_est = (project.domain.heat_source_temp_c - project.domain.ambient_temp_c)
                .abs()
                .max(if any_cht_power { 35.0 } else { 1.0 });
            let beta = project.domain.thermal_expansion_beta.max(1e-5);
            (g_mag * beta * dt_est * h_est).sqrt().clamp(0.25, 4.0)
        } else {
            1.0
        };

        let target_u_lb = if project.domain.multiphase_vof {
            0.135f32
        } else {
            0.065f32
        };
        let vel_scale = (u_char / target_u_lb).max(fluid.kinematic_viscosity / (dx * 0.14));
        let dt = dx / vel_scale;
        let nu_lb = fluid.kinematic_viscosity * dt / (dx * dx);
        // 3rd-order Recursive-Regularized LBM (Malaspinas 2015) remains stable down to tau0 = 0.5012
        let tau0 = (0.5 + 3.0 * nu_lb).clamp(0.5012, 1.45);

        let (cs_les, wale_les) = match project.domain.turbulence {
            TurbulenceModel::WaleLes => (0.0, true),
            TurbulenceModel::SmagorinskyLes => {
                (project.domain.smagorinsky_cs.clamp(0.05, 0.25), false)
            }
            TurbulenceModel::Laminar => (0.0, false),
        };

        let cp_fluid = if fluid.density > 100.0 { 4182.0 } else { 1006.0 };
        let pr_fluid = if fluid.density > 100.0 { 6.2 } else { 0.71 };
        let k_fluid = (fluid.density * cp_fluid * fluid.kinematic_viscosity / pr_fluid).max(0.01);

        Self {
            dx,
            dt,
            vel_scale,
            tau0,
            nu_lb,
            cs_les,
            wale_les,
            non_reflecting_outlet: project.domain.non_reflecting_outlet,
            rho_phys: fluid.density,
            nu_phys: fluid.kinematic_viscosity,
            cp_fluid,
            k_fluid,
            gravity_phys: project.domain.gravity,
            multiphase_vof: project.domain.multiphase_vof,
            vof_liquid_density: project.domain.vof_liquid_density.max(10.0),
            vof_surface_tension: project.domain.vof_surface_tension.max(0.0),
            species_enabled: project.domain.species_enabled,
            species_ambient_ppm: project.domain.species_ambient_ppm.max(0.0),
            species_diffusivity: project.domain.species_diffusivity.max(1e-7),
            thermal_enabled: project.domain.thermal_enabled,
            ambient_temp_c: project.domain.ambient_temp_c,
            heat_source_temp_c: project.domain.heat_source_temp_c,
            thermal_expansion_beta: project.domain.thermal_expansion_beta.clamp(0.0, 0.05),
        }
    }
}

#[inline]
pub fn feq(dir: usize, rho: f32, u: [f32; 3]) -> f32 {
    let cu = CX[dir] as f32 * u[0] + CY[dir] as f32 * u[1] + CZ[dir] as f32 * u[2];
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    WEIGHTS[dir] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
}

#[derive(Clone, Debug)]
pub struct MacroFields {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub dx: f32,
    /// Physical velocity `[ux, uy, uz]` [m/s]
    pub velocity: Vec<[f32; 3]>,
    /// Physical static gauge pressure [Pa]
    pub pressure_pa: Vec<f32>,
    /// Subgrid turbulent eddy kinematic viscosity `nu_t` [m²/s]
    pub eddy_viscosity: Vec<f32>,
    /// Mean age of air `tau_age` [s]
    pub air_age_s: Vec<f32>,
    /// VOF liquid volume fraction `α ∈ [0, 1]` (1 = water/liquid, 0 = air)
    pub liquid_alpha: Vec<f32>,
    /// Passive scalar species concentration [ppm] (e.g. CO₂ / smoke)
    pub species_ppm: Vec<f32>,
    /// 3D fluid & heat-source temperature field `T` [°C] (active when `thermal_enabled`)
    pub temperature_c: Vec<f32>,
    /// Running time-averaged physical velocity `ū` [m/s]
    pub mean_velocity: Vec<[f32; 3]>,
    /// Running time-averaged static gauge pressure `p̄` [Pa]
    pub mean_pressure_pa: Vec<f32>,
    /// Running RMS velocity fluctuation `u'_rms = sqrt(⟨|u - ū|²⟩ / 3)` [m/s]
    pub vel_rms: Vec<f32>,
    /// Internal Welford sum-of-squares accumulator for numerically stable `vel_rms`
    pub vel_m2: Vec<f32>,
    /// Number of samples accumulated into `mean_velocity` / `vel_rms`
    pub avg_samples: u32,
    /// Integrated aerodynamic force `[Fx, Fy, Fz]` [N] on interior solid obstacles
    pub aero_force_n: [f32; 3],
    /// Accumulated physical simulation time [s]
    pub sim_time_s: f32,
}

impl MacroFields {
    /// Trilinearly prolongates (interpolates) solved 3D coarse fields onto a finer `dst` grid
    /// for Multi-Grid Warm-Start (`Fast -> Standard -> Fine -> Ultra`) without resetting to zero.
    pub fn prolong_to_grid(&self, dst: &VoxelGrid, default_temp_c: f32) -> MacroFields {
        let [snx, sny, snz] = self.dims;
        let [dnx, dny, dnz] = dst.dims;
        let d_total = dnx * dny * dnz;
        let s_total = snx * sny * snz;
        let has_temp = self.temperature_c.len() == s_total;

        let sample_f32 = |arr: &[f32], fx: f32, fy: f32, fz: f32| -> f32 {
            let x0 = (fx.floor() as usize).min(snx - 1);
            let y0 = (fy.floor() as usize).min(sny - 1);
            let z0 = (fz.floor() as usize).min(snz - 1);
            let x1 = (x0 + 1).min(snx - 1);
            let y1 = (y0 + 1).min(sny - 1);
            let z1 = (z0 + 1).min(snz - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let ty = (fy - y0 as f32).clamp(0.0, 1.0);
            let tz = (fz - z0 as f32).clamp(0.0, 1.0);
            let at = |x: usize, y: usize, z: usize| arr[(z * sny + y) * snx + x];
            let c00 = at(x0, y0, z0) * (1.0 - tx) + at(x1, y0, z0) * tx;
            let c10 = at(x0, y1, z0) * (1.0 - tx) + at(x1, y1, z0) * tx;
            let c01 = at(x0, y0, z1) * (1.0 - tx) + at(x1, y0, z1) * tx;
            let c11 = at(x0, y1, z1) * (1.0 - tx) + at(x1, y1, z1) * tx;
            let c0 = c00 * (1.0 - ty) + c10 * ty;
            let c1 = c01 * (1.0 - ty) + c11 * ty;
            c0 * (1.0 - tz) + c1 * tz
        };
        let sample_vec3 = |arr: &[[f32; 3]], fx: f32, fy: f32, fz: f32| -> [f32; 3] {
            let x0 = (fx.floor() as usize).min(snx - 1);
            let y0 = (fy.floor() as usize).min(sny - 1);
            let z0 = (fz.floor() as usize).min(snz - 1);
            let x1 = (x0 + 1).min(snx - 1);
            let y1 = (y0 + 1).min(sny - 1);
            let z1 = (z0 + 1).min(snz - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let ty = (fy - y0 as f32).clamp(0.0, 1.0);
            let tz = (fz - z0 as f32).clamp(0.0, 1.0);
            let at = |x: usize, y: usize, z: usize| arr[(z * sny + y) * snx + x];
            let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
                [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]
            };
            let c00 = lerp3(at(x0, y0, z0), at(x1, y0, z0), tx);
            let c10 = lerp3(at(x0, y1, z0), at(x1, y1, z0), tx);
            let c01 = lerp3(at(x0, y0, z1), at(x1, y0, z1), tx);
            let c11 = lerp3(at(x0, y1, z1), at(x1, y1, z1), tx);
            let c0 = lerp3(c00, c10, ty);
            let c1 = lerp3(c01, c11, ty);
            lerp3(c0, c1, tz)
        };

        let mut velocity = vec![[0.0f32; 3]; d_total];
        let mut pressure_pa = vec![0.0f32; d_total];
        let mut eddy_viscosity = vec![0.0f32; d_total];
        let mut air_age_s = vec![0.0f32; d_total];
        let mut liquid_alpha = vec![0.0f32; d_total];
        let mut species_ppm = vec![0.0f32; d_total];
        let mut temperature_c = vec![default_temp_c; d_total];

        let inv_sdx = 1.0 / self.dx.max(1e-6);
        for iz in 0..dnz {
            for iy in 0..dny {
                for ix in 0..dnx {
                    let i = dst.idx(ix, iy, iz);
                    let c = dst.cell_center(ix, iy, iz);
                    let fx = ((c[0] - self.origin[0]) * inv_sdx - 0.5).clamp(0.0, (snx - 1) as f32);
                    let fy = ((c[1] - self.origin[1]) * inv_sdx - 0.5).clamp(0.0, (sny - 1) as f32);
                    let fz = ((c[2] - self.origin[2]) * inv_sdx - 0.5).clamp(0.0, (snz - 1) as f32);

                    if dst.thermal_mode[i] == THERMAL_MODE_FIXED_T {
                        temperature_c[i] = dst.thermal_power_or_temp[i];
                    } else if has_temp {
                        temperature_c[i] = sample_f32(&self.temperature_c, fx, fy, fz);
                    }

                    if dst.cell_type[i] == CELL_SOLID {
                        continue;
                    }
                    if dst.cell_type[i] == CELL_MOVING_WALL {
                        velocity[i] = dst.prescribed_vel[i];
                        continue;
                    }

                    velocity[i] = if dst.cell_type[i] == CELL_INLET {
                        dst.prescribed_vel[i]
                    } else {
                        sample_vec3(&self.velocity, fx, fy, fz)
                    };
                    pressure_pa[i] = sample_f32(&self.pressure_pa, fx, fy, fz);
                    eddy_viscosity[i] = sample_f32(&self.eddy_viscosity, fx, fy, fz);
                    air_age_s[i] = sample_f32(&self.air_age_s, fx, fy, fz);
                    liquid_alpha[i] = sample_f32(&self.liquid_alpha, fx, fy, fz).clamp(0.0, 1.0);
                    species_ppm[i] = sample_f32(&self.species_ppm, fx, fy, fz);
                }
            }
        }

        let mean_velocity = velocity.clone();
        let mean_pressure_pa = pressure_pa.clone();
        MacroFields {
            dims: dst.dims,
            origin: dst.origin,
            dx: dst.dx,
            velocity,
            pressure_pa,
            eddy_viscosity,
            air_age_s,
            liquid_alpha,
            species_ppm,
            temperature_c,
            mean_velocity,
            mean_pressure_pa,
            vel_rms: vec![0.0; d_total],
            vel_m2: vec![0.0; d_total],
            avg_samples: 0,
            aero_force_n: self.aero_force_n,
            sim_time_s: self.sim_time_s,
        }
    }

    /// Accumulates current velocity & pressure into online Welford time-averaging statistics.
    pub fn update_time_averages(&mut self, grid: &VoxelGrid) {
        let total = self.velocity.len();
        if self.mean_velocity.len() != total {
            self.mean_velocity = self.velocity.clone();
            self.mean_pressure_pa = self.pressure_pa.clone();
            self.vel_rms = vec![0.0; total];
            self.vel_m2 = vec![0.0; total];
            self.avg_samples = 1;
            return;
        }
        self.avg_samples = self.avg_samples.saturating_add(1);
        let n = self.avg_samples as f32;
        let inv_n = 1.0 / n;
        let inv_3n = 1.0 / (3.0 * n);
        for i in 0..total {
            if grid.cell_type[i] == CELL_SOLID {
                self.mean_velocity[i] = [0.0; 3];
                self.mean_pressure_pa[i] = 0.0;
                self.vel_rms[i] = 0.0;
                self.vel_m2[i] = 0.0;
                continue;
            }
            let v = self.velocity[i];
            let m = self.mean_velocity[i];
            let d0 = [v[0] - m[0], v[1] - m[1], v[2] - m[2]];
            let m_new = [
                m[0] + d0[0] * inv_n,
                m[1] + d0[1] * inv_n,
                m[2] + d0[2] * inv_n,
            ];
            let d1 = [v[0] - m_new[0], v[1] - m_new[1], v[2] - m_new[2]];
            self.mean_velocity[i] = m_new;
            self.vel_m2[i] += d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2];
            self.vel_rms[i] = if self.avg_samples > 1 {
                (self.vel_m2[i].max(0.0) * inv_3n).sqrt()
            } else {
                0.0
            };
            self.mean_pressure_pa[i] += (self.pressure_pa[i] - self.mean_pressure_pa[i]) * inv_n;
        }
    }

    /// Resets running time-averaging & RMS turbulence statistics (e.g. after initial transient washout).
    pub fn reset_time_averages(&mut self) {
        let total = self.velocity.len();
        self.mean_velocity = self.velocity.clone();
        self.mean_pressure_pa = self.pressure_pa.clone();
        self.vel_rms = vec![0.0; total];
        self.vel_m2 = vec![0.0; total];
        self.avg_samples = 0;
    }
}

pub struct CpuSolver {
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    pub sym_faces: [bool; 6],
    f_curr: Vec<[f32; Q]>,
    f_next: Vec<[f32; Q]>,
    age_next: Vec<f32>,
    temp_prev: Vec<f32>,
    pub fields: MacroFields,
    pub step_count: u64,
}

impl CpuSolver {
    pub fn new(project: &Project, grid: VoxelGrid) -> Self {
        let scaling = LatticeScaling::from_project(project, &grid);
        let [nx, ny, nz] = grid.dims;
        let total = nx * ny * nz;

        let mut f_curr = vec![[0.0f32; Q]; total];
        let mut velocity = vec![[0.0f32; 3]; total];
        let mut temperature_c = vec![scaling.ambient_temp_c; total];
        let ramp0 = inlet_ramp_factor(0);

        for i in 0..total {
            if scaling.thermal_enabled && grid.thermal_mode[i] == THERMAL_MODE_FIXED_T {
                temperature_c[i] = grid.thermal_power_or_temp[i];
            }
            let u_phys = if grid.cell_type[i] == CELL_INLET {
                let pv = grid.prescribed_vel[i];
                [pv[0] * ramp0, pv[1] * ramp0, pv[2] * ramp0]
            } else {
                [0.0; 3]
            };
            velocity[i] = u_phys;
            let inv_vs = 1.0 / scaling.vel_scale;
            let u_lb = [
                (u_phys[0] * inv_vs).clamp(-0.18, 0.18),
                (u_phys[1] * inv_vs).clamp(-0.18, 0.18),
                (u_phys[2] * inv_vs).clamp(-0.18, 0.18),
            ];
            for k in 0..Q {
                f_curr[i][k] = feq(k, 1.0, u_lb);
            }
        }

        let b = &project.domain.boundaries;
        let sym_faces = [
            matches!(b.min_x, FaceBoundary::FreeSlipSymmetry),
            matches!(b.max_x, FaceBoundary::FreeSlipSymmetry),
            matches!(b.min_y, FaceBoundary::FreeSlipSymmetry),
            matches!(b.max_y, FaceBoundary::FreeSlipSymmetry),
            matches!(b.min_z, FaceBoundary::FreeSlipSymmetry),
            matches!(b.max_z, FaceBoundary::FreeSlipSymmetry),
        ];

        let liquid_alpha = grid.initial_alpha.clone();
        let species_ppm = vec![scaling.species_ambient_ppm; total];
        let mean_velocity = velocity.clone();
        let temp_prev = temperature_c.clone();

        Self {
            f_next: f_curr.clone(),
            f_curr,
            age_next: vec![0.0; total],
            temp_prev,
            fields: MacroFields {
                dims: grid.dims,
                origin: grid.origin,
                dx: grid.dx,
                velocity,
                pressure_pa: vec![0.0; total],
                eddy_viscosity: vec![0.0; total],
                air_age_s: vec![0.0; total],
                liquid_alpha,
                species_ppm,
                temperature_c,
                mean_velocity,
                mean_pressure_pa: vec![0.0; total],
                vel_rms: vec![0.0; total],
                vel_m2: vec![0.0; total],
                avg_samples: 0,
                aero_force_n: [0.0; 3],
                sim_time_s: 0.0,
            },
            grid,
            scaling,
            sym_faces,
            step_count: 0,
        }
    }

    /// Restores full 3D macroscopic fields and re-initializes equilibrium LBM populations from a checkpoint.
    pub fn restore_state(&mut self, mut fields: MacroFields, step_count: u64) {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        if fields.dims != self.grid.dims || fields.velocity.len() != total {
            return;
        }
        if fields.temperature_c.len() != total {
            fields.temperature_c = vec![self.scaling.ambient_temp_c; total];
        }
        let inv_vs = 1.0 / self.scaling.vel_scale;
        let inv_rho_cs2 =
            3.0 / (self.scaling.rho_phys * self.scaling.vel_scale * self.scaling.vel_scale);
        for i in 0..total {
            let v = fields.velocity[i];
            let u_lb = [
                (v[0] * inv_vs).clamp(-0.18, 0.18),
                (v[1] * inv_vs).clamp(-0.18, 0.18),
                (v[2] * inv_vs).clamp(-0.18, 0.18),
            ];
            let rho_lb = (1.0 + fields.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
            for k in 0..Q {
                let f = feq(k, rho_lb, u_lb);
                self.f_curr[i][k] = f;
                self.f_next[i][k] = f;
            }
        }
        self.age_next.copy_from_slice(&fields.air_age_s);
        self.temp_prev.copy_from_slice(&fields.temperature_c);
        self.fields = fields;
        self.step_count = step_count;
    }

    /// Advances `n_steps` of coupled D3Q19 fluid RR-LBM + Rotating Fan + VOF + Species + CHT Thermal + Air-Age.
    pub fn step_n(&mut self, n_steps: usize) -> f32 {
        let mut vel_res = 0.0f32;
        for _ in 0..n_steps.max(1) {
            vel_res = self.step_fluid_once();
            if self.scaling.multiphase_vof {
                step_vof_field(&self.grid, &self.scaling, &mut self.fields, 2);
            }
            if self.scaling.species_enabled {
                step_species_field(&self.grid, &self.scaling, &mut self.fields, 2);
            }
            if self.scaling.thermal_enabled {
                step_temperature_field_with_prev(
                    &self.grid,
                    &self.scaling,
                    &mut self.fields,
                    Some(&mut self.temp_prev),
                    6,
                );
            }
            self.step_air_age_once(0.80);
            self.fields.sim_time_s += self.scaling.dt;
            self.step_count += 1;
        }
        vel_res
    }

    fn step_fluid_once(&mut self) -> f32 {
        let [nx, ny, nz] = self.grid.dims;
        let slice = nx * ny;
        let sc = &self.scaling;
        let inv_vs = 1.0 / sc.vel_scale;
        let accel_to_lb = (sc.dt * sc.dt) / sc.dx;
        let p_scale = (1.0 / 3.0) * sc.rho_phys * sc.vel_scale * sc.vel_scale;
        let nu_scale = sc.dx * sc.vel_scale;
        let force_link_scale = sc.rho_phys * sc.dx * sc.dx * sc.vel_scale * sc.vel_scale;

        let f_curr = &self.f_curr;
        let grid = &self.grid;
        let alpha_field = &self.fields.liquid_alpha;
        let temp_field = &self.fields.temperature_c;
        let inlet_ramp = inlet_ramp_factor(self.step_count);
        let wall_func_on = sc.wale_les || sc.cs_les > 0.0;
        let sym = self.sym_faces;

        let old_vel = &self.fields.velocity;
        let mut new_vel = vec![[0.0f32; 3]; nx * ny * nz];
        let mut new_p = vec![0.0f32; nx * ny * nz];
        let mut new_nut = vec![0.0f32; nx * ny * nz];

        let stats: (f64, f64, [f64; 3]) = self
            .f_next
            .par_iter_mut()
            .zip(new_vel.par_iter_mut())
            .zip(new_p.par_iter_mut())
            .zip(new_nut.par_iter_mut())
            .enumerate()
            .map(|(idx, (((f_out, v_out), p_out), nut_out))| {
                let iz = idx / slice;
                let rem = idx - iz * slice;
                let iy = rem / nx;
                let ix = rem - iy * nx;

                let ct = grid.cell_type[idx];
                if ct == CELL_SOLID || ct == CELL_MOVING_WALL {
                    *v_out = if ct == CELL_MOVING_WALL {
                        grid.prescribed_vel[idx]
                    } else {
                        [0.0; 3]
                    };
                    *p_out = 0.0;
                    *nut_out = 0.0;
                    for k in 0..Q {
                        f_out[k] = WEIGHTS[k];
                    }
                    return (0.0, 0.0, [0.0; 3]);
                }

                // 1. Pull-stream from neighbors (Bouzidi curved bounce-back on solids, Ladd on MovingWall, specular on symmetry)
                let mut f_in = [0.0f32; Q];
                let mut f_aero = [0.0f64; 3];
                let mut touched_solid = false;

                for k in 0..Q {
                    let sx = ix as i32 - CX[k];
                    let sy = iy as i32 - CY[k];
                    let sz = iz as i32 - CZ[k];

                    let flip_x = (sx < 0 && sym[0]) || (sx >= nx as i32 && sym[1]);
                    let flip_y = (sy < 0 && sym[2]) || (sy >= ny as i32 && sym[3]);
                    let flip_z = (sz < 0 && sym[4]) || (sz >= nz as i32 && sym[5]);

                    if sx < 0
                        || sx >= nx as i32
                        || sy < 0
                        || sy >= ny as i32
                        || sz < 0
                        || sz >= nz as i32
                    {
                        if flip_x || flip_y || flip_z {
                            let sx_c = sx.clamp(0, nx as i32 - 1) as usize;
                            let sy_c = sy.clamp(0, ny as i32 - 1) as usize;
                            let sz_c = sz.clamp(0, nz as i32 - 1) as usize;
                            let rk = reflect_dir(k, flip_x, flip_y, flip_z);
                            f_in[k] = f_curr[(sz_c * ny + sy_c) * nx + sx_c][rk];
                        } else {
                            f_in[k] = f_curr[idx][OPP[k]];
                            touched_solid = true;
                        }
                    } else {
                        let nb = (sz as usize * ny + sy as usize) * nx + sx as usize;
                        let nb_ct = grid.cell_type[nb];
                        if nb_ct == CELL_MOVING_WALL {
                            touched_solid = true;
                            let opp = OPP[k];
                            let f_out_wall = f_curr[idx][opp];
                            let uw = grid.prescribed_vel[nb];
                            let cu_w = (CX[k] as f32 * uw[0]
                                + CY[k] as f32 * uw[1]
                                + CZ[k] as f32 * uw[2])
                                * inv_vs;
                            f_in[k] = (f_out_wall + 6.0 * WEIGHTS[k] * cu_w).max(0.0);
                        } else if nb_ct == CELL_SOLID {
                            touched_solid = true;
                            let opp = OPP[k];
                            let f_out_wall = f_curr[idx][opp];
                            let phi_f = grid.solid_sdf_dx[idx].max(0.02);
                            let phi_s = grid.solid_sdf_dx[nb].min(-0.02);
                            let q = (phi_f / (phi_f - phi_s)).clamp(0.10, 0.95);
                            let bounced = if (q - 0.5).abs() < 0.02 {
                                f_out_wall
                            } else if q < 0.5 {
                                let fx2 = ix as i32 + CX[k];
                                let fy2 = iy as i32 + CY[k];
                                let fz2 = iz as i32 + CZ[k];
                                if fx2 >= 0
                                    && fx2 < nx as i32
                                    && fy2 >= 0
                                    && fy2 < ny as i32
                                    && fz2 >= 0
                                    && fz2 < nz as i32
                                {
                                    let nb2 =
                                        (fz2 as usize * ny + fy2 as usize) * nx + fx2 as usize;
                                    if grid.cell_type[nb2] != CELL_SOLID
                                        && grid.cell_type[nb2] != CELL_MOVING_WALL
                                    {
                                        (2.0 * q * f_out_wall + (1.0 - 2.0 * q) * f_curr[nb2][opp])
                                            .max(0.0)
                                    } else {
                                        f_out_wall
                                    }
                                } else {
                                    f_out_wall
                                }
                            } else {
                                let inv_2q = 0.5 / q;
                                (inv_2q * f_out_wall + (1.0 - inv_2q) * f_curr[idx][k]).max(0.0)
                            };
                            f_in[k] = bounced;
                            if grid.part_index[nb] != u16::MAX {
                                let impulse = ((f_out_wall + bounced) * force_link_scale) as f64;
                                f_aero[0] += impulse * (CX[opp] as f64);
                                f_aero[1] += impulse * (CY[opp] as f64);
                                f_aero[2] += impulse * (CZ[opp] as f64);
                            }
                        } else {
                            f_in[k] = f_curr[nb][k];
                        }
                    }
                }

                // 2. Boundary cells: prescribed Velocity Inlet (soft startup ramp) or Characteristic Non-Reflecting Outlet
                if ct == CELL_INLET {
                    let vp_raw = grid.prescribed_vel[idx];
                    let vp = [
                        vp_raw[0] * inlet_ramp,
                        vp_raw[1] * inlet_ramp,
                        vp_raw[2] * inlet_ramp,
                    ];
                    let u_lb = [
                        (vp[0] * inv_vs).clamp(-0.18, 0.18),
                        (vp[1] * inv_vs).clamp(-0.18, 0.18),
                        (vp[2] * inv_vs).clamp(-0.18, 0.18),
                    ];
                    let mut rho = 1.0f32;
                    for k in 1..7 {
                        let nx_i = ix as i32 + CX[k];
                        let ny_i = iy as i32 + CY[k];
                        let nz_i = iz as i32 + CZ[k];
                        if nx_i >= 0
                            && nx_i < nx as i32
                            && ny_i >= 0
                            && ny_i < ny as i32
                            && nz_i >= 0
                            && nz_i < nz as i32
                        {
                            let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID
                                || nb_ct == CELL_POROUS
                                || nb_ct == CELL_FAN_DISK
                            {
                                let rho_nb: f32 = f_curr[nb].iter().sum();
                                rho = rho_nb.clamp(0.85, 1.15);
                                break;
                            }
                        }
                    }
                    for k in 0..Q {
                        f_out[k] = feq(k, rho, u_lb);
                    }
                    *v_out = vp;
                    *p_out = (rho - 1.0) * p_scale;
                    *nut_out = 0.0;
                    return (0.0, 0.0, f_aero);
                }

                if ct == CELL_OUTLET {
                    let p_target = grid.outlet_gauge_pa[idx];
                    let rho_target = (1.0 + p_target / p_scale.max(1e-6)).clamp(0.88, 1.12);
                    let mut u_nb = [0.0f32; 3];
                    let mut nb_found = None;
                    for k in 1..7 {
                        let nx_i = ix as i32 + CX[k];
                        let ny_i = iy as i32 + CY[k];
                        let nz_i = iz as i32 + CZ[k];
                        if nx_i >= 0
                            && nx_i < nx as i32
                            && ny_i >= 0
                            && ny_i < ny as i32
                            && nz_i >= 0
                            && nz_i < nz as i32
                        {
                            let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID
                                || nb_ct == CELL_POROUS
                                || nb_ct == CELL_FAN_DISK
                            {
                                u_nb = [
                                    (old_vel[nb][0] * inv_vs).clamp(-0.18, 0.18),
                                    (old_vel[nb][1] * inv_vs).clamp(-0.18, 0.18),
                                    (old_vel[nb][2] * inv_vs).clamp(-0.18, 0.18),
                                ];
                                nb_found = Some(nb);
                                break;
                            }
                        }
                    }
                    let u_out_lb = if sc.non_reflecting_outlet {
                        // Characteristic Convective Outflow (CBC): smooths acoustic waves exiting domain
                        let prev = [
                            (old_vel[idx][0] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][1] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][2] * inv_vs).clamp(-0.18, 0.18),
                        ];
                        [
                            0.35 * prev[0] + 0.65 * u_nb[0],
                            0.35 * prev[1] + 0.65 * u_nb[1],
                            0.35 * prev[2] + 0.65 * u_nb[2],
                        ]
                    } else {
                        u_nb
                    };
                    if sc.non_reflecting_outlet {
                        if let Some(nb) = nb_found {
                            let rho_nb = f_curr[nb].iter().sum::<f32>().clamp(0.85, 1.15);
                            for k in 0..Q {
                                let f_neq_nb = f_curr[nb][k] - feq(k, rho_nb, u_nb);
                                f_out[k] = (feq(k, rho_target, u_out_lb) + 0.45 * f_neq_nb).max(0.0);
                            }
                        } else {
                            for k in 0..Q {
                                f_out[k] = feq(k, rho_target, u_out_lb);
                            }
                        }
                    } else {
                        for k in 0..Q {
                            f_out[k] = feq(k, rho_target, u_out_lb);
                        }
                    }
                    *v_out = [
                        u_out_lb[0] * sc.vel_scale,
                        u_out_lb[1] * sc.vel_scale,
                        u_out_lb[2] * sc.vel_scale,
                    ];
                    *p_out = p_target;
                    *nut_out = 0.0;
                    return (0.0, 0.0, f_aero);
                }

                // 3. Macroscopic moments + Axial Fan P-Q/Swirl + VOF Gravity/CSF + Boussinesq Buoyancy + Porous Drag
                let mut rho = 0.0f32;
                let mut mx = 0.0f32;
                let mut my = 0.0f32;
                let mut mz = 0.0f32;
                for k in 0..Q {
                    let fk = f_in[k];
                    rho += fk;
                    mx += fk * CX[k] as f32;
                    my += fk * CY[k] as f32;
                    mz += fk * CZ[k] as f32;
                }
                rho = rho.clamp(0.75, 1.25);
                let inv_rho = 1.0 / rho;

                let mut fx = 0.0f32;
                let mut fy = 0.0f32;
                let mut fz = 0.0f32;

                // Rotating Axial Fan / Impeller Actuator Disk (Multi-point datasheet P-Q LUT + helical swirl)
                if ct == CELL_FAN_DISK {
                    let ax = grid.prescribed_vel[idx];
                    let [a_max, u_max] = grid.fan_pq[idx];
                    let v_sw = grid.fan_swirl_vel[idx];
                    let u_pre = [
                        mx * inv_rho * sc.vel_scale,
                        my * inv_rho * sc.vel_scale,
                        mz * inv_rho * sc.vel_scale,
                    ];
                    let u_ax = u_pre[0] * ax[0] + u_pre[1] * ax[1] + u_pre[2] * ax[2];
                    let ratio = u_ax / u_max.max(0.1);
                    let pq_factor = eval_fan_lut_factor(ratio, grid.fan_pq_lut[idx]);
                    let a_ax = a_max * pq_factor;

                    let u_tx = u_pre[0] - ax[0] * u_ax;
                    let u_ty = u_pre[1] - ax[1] * u_ax;
                    let u_tz = u_pre[2] - ax[2] * u_ax;
                    let inv_tau_sw = 1.0 / (4.0 * sc.dt).max(1e-5);

                    let a_fan_x = ax[0] * a_ax + (v_sw[0] - u_tx) * inv_tau_sw;
                    let a_fan_y = ax[1] * a_ax + (v_sw[1] - u_ty) * inv_tau_sw;
                    let a_fan_z = ax[2] * a_ax + (v_sw[2] - u_tz) * inv_tau_sw;

                    let mut dfx = rho * a_fan_x * accel_to_lb;
                    let mut dfy = rho * a_fan_y * accel_to_lb;
                    let mut dfz = rho * a_fan_z * accel_to_lb;
                    let df_mag = (dfx * dfx + dfy * dfy + dfz * dfz).sqrt();
                    if df_mag > 0.045 {
                        let s = 0.045 / df_mag;
                        dfx *= s;
                        dfy *= s;
                        dfz *= s;
                    }
                    fx += dfx;
                    fy += dfy;
                    fz += dfz;
                }

                // Multiphase Free-Surface VOF Hydrostatic Gravity + Brackbill CSF Surface Tension
                if sc.multiphase_vof {
                    let a = alpha_field[idx].clamp(0.0, 1.0);
                    if a > 0.005 {
                        let mut g_fx = 1.85 * rho * a * sc.gravity_phys[0] * accel_to_lb;
                        let mut g_fy = 1.85 * rho * a * sc.gravity_phys[1] * accel_to_lb;
                        let mut g_fz = 1.85 * rho * a * sc.gravity_phys[2] * accel_to_lb;
                        let g_mag = (g_fx * g_fx + g_fy * g_fy + g_fz * g_fz).sqrt();
                        if g_mag > 0.035 {
                            let s = 0.035 / g_mag;
                            g_fx *= s;
                            g_fy *= s;
                            g_fz *= s;
                        }
                        fx += g_fx;
                        fy += g_fy;
                        fz += g_fz;
                    }
                    if sc.vof_surface_tension > 0.0
                        && a > 0.02
                        && a < 0.98
                        && ix > 0
                        && ix + 1 < nx
                        && iy > 0
                        && iy + 1 < ny
                        && iz > 0
                        && iz + 1 < nz
                    {
                        let inv_2dx = 0.5 / sc.dx;
                        let gx_a = (alpha_field[idx + 1] - alpha_field[idx - 1]) * inv_2dx;
                        let gy_a = (alpha_field[idx + nx] - alpha_field[idx - nx]) * inv_2dx;
                        let gz_a = (alpha_field[idx + slice] - alpha_field[idx - slice]) * inv_2dx;
                        let g_norm = (gx_a * gx_a + gy_a * gy_a + gz_a * gz_a).sqrt();
                        if g_norm > 1e-4 {
                            let lap_a = (alpha_field[idx + 1]
                                + alpha_field[idx - 1]
                                + alpha_field[idx + nx]
                                + alpha_field[idx - nx]
                                + alpha_field[idx + slice]
                                + alpha_field[idx - slice]
                                - 6.0 * a)
                                / (sc.dx * sc.dx);
                            let kappa = (-lap_a / g_norm).clamp(-2.0 / sc.dx, 2.0 / sc.dx);
                            let rho_mix = sc.rho_phys + a * (sc.vof_liquid_density - sc.rho_phys);
                            let pref = rho
                                * (sc.vof_surface_tension / rho_mix.max(1.0))
                                * kappa
                                * accel_to_lb;
                            let mut cfx = pref * gx_a;
                            let mut cfy = pref * gy_a;
                            let mut cfz = pref * gz_a;
                            let c_mag = (cfx * cfx + cfy * cfy + cfz * cfz).sqrt();
                            if c_mag > 0.008 {
                                let s = 0.008 / c_mag;
                                cfx *= s;
                                cfy *= s;
                                cfz *= s;
                            }
                            fx += cfx;
                            fy += cfy;
                            fz += cfz;
                        }
                    }
                }

                // 3D Thermal Natural Convection Boussinesq Buoyancy: a_b = -beta * (T - T_amb) * g
                if sc.thermal_enabled && idx < temp_field.len() {
                    let dt_c = temp_field[idx] - sc.ambient_temp_c;
                    if dt_c.abs() > 1e-4 {
                        let pref = -rho * sc.thermal_expansion_beta * dt_c * accel_to_lb;
                        let mut bfx = pref * sc.gravity_phys[0];
                        let mut bfy = pref * sc.gravity_phys[1];
                        let mut bfz = pref * sc.gravity_phys[2];
                        let b_mag = (bfx * bfx + bfy * bfy + bfz * bfz).sqrt();
                        if b_mag > 0.008 {
                            let s = 0.008 / b_mag;
                            bfx *= s;
                            bfy *= s;
                            bfz *= s;
                        }
                        fx += bfx;
                        fy += bfy;
                        fz += bfz;
                    }
                }

                let mut ux = (mx + 0.5 * fx) * inv_rho;
                let mut uy = (my + 0.5 * fy) * inv_rho;
                let mut uz = (mz + 0.5 * fz) * inv_rho;

                // Anisotropic Darcy + Forchheimer quadratic porous resistance
                if ct == CELL_POROUS {
                    let k_lin = grid.porous_loss[idx];
                    let c2 = grid.porous_c2[idx];
                    let spd_phys = (ux * ux + uy * uy + uz * uz).sqrt() * sc.vel_scale;
                    ux /= 1.0 + 0.5 * (k_lin + 0.5 * c2[0] * spd_phys) * sc.dx;
                    uy /= 1.0 + 0.5 * (k_lin + 0.5 * c2[1] * spd_phys) * sc.dx;
                    uz /= 1.0 + 0.5 * (k_lin + 0.5 * c2[2] * spd_phys) * sc.dx;
                }

                let u_mag2 = ux * ux + uy * uy + uz * uz;
                let max_u_lb = 0.19f32;
                if u_mag2 > max_u_lb * max_u_lb {
                    let scale = max_u_lb / u_mag2.sqrt();
                    ux *= scale;
                    uy *= scale;
                    uz *= scale;
                }
                let u = [ux, uy, uz];

                // 4. Second-order non-equilibrium momentum flux tensor `Pi^(1)`
                let mut p_xx = fx * ux;
                let mut p_yy = fy * uy;
                let mut p_zz = fz * uz;
                let mut p_xy = 0.5 * (fx * uy + fy * ux);
                let mut p_xz = 0.5 * (fx * uz + fz * ux);
                let mut p_yz = 0.5 * (fy * uz + fz * uy);

                for k in 0..Q {
                    let f_neq = f_in[k] - feq(k, rho, u);
                    let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                    p_xx += cx * cx * f_neq;
                    p_yy += cy * cy * f_neq;
                    p_zz += cz * cz * f_neq;
                    p_xy += cx * cy * f_neq;
                    p_xz += cx * cz * f_neq;
                    p_yz += cy * cz * f_neq;
                }

                // 5. Subgrid LES relaxation time: WALE (Nicoud & Ducros 1999) or Smagorinsky SGS
                //    + Analytical Werner-Wengle (1993) Log-Law Wall Model on near-wall turbulent cells.
                let mut tau_eff = if sc.wale_les {
                    let nu_t_lb = compute_wale_nut_lb(old_vel, grid, ix, iy, iz, inv_vs);
                    sc.tau0 + 3.0 * nu_t_lb
                } else if sc.cs_les > 0.0 {
                    let pi_norm = (p_xx * p_xx
                        + p_yy * p_yy
                        + p_zz * p_zz
                        + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz))
                    .sqrt();
                    let c2 = sc.cs_les * sc.cs_les;
                    0.5 * (sc.tau0
                        + (sc.tau0 * sc.tau0
                            + 18.0 * std::f32::consts::SQRT_2 * c2 * pi_norm * inv_rho)
                            .sqrt())
                } else {
                    sc.tau0
                };
                if touched_solid && wall_func_on {
                    let spd_phys = (ux * ux + uy * uy + uz * uz).sqrt() * sc.vel_scale;
                    if spd_phys > 1e-4 {
                        let y_wall = (grid.solid_sdf_dx[idx].clamp(0.10, 1.0) * sc.dx).max(1e-6);
                        let tau_w_rho = werner_wengle_tau_over_rho(spd_phys, y_wall, sc.nu_phys);
                        let y_plus = y_wall * tau_w_rho.max(0.0).sqrt() / sc.nu_phys.max(1e-12);
                        if y_plus > 35.0 {
                            let blend = ((y_plus - 35.0) / 55.0).clamp(0.0, 1.0);
                            let nu_wall_phys =
                                blend * (tau_w_rho * y_wall / spd_phys - sc.nu_phys).max(0.0);
                            let nu_wall_lb = (nu_wall_phys / nu_scale).clamp(0.0, 0.18);
                            tau_eff = tau_eff.max(sc.tau0 + 3.0 * nu_wall_lb);
                        }
                    }
                }
                let nu_t_lb = ((tau_eff - sc.tau0) / 3.0).max(0.0);
                *nut_out = nu_t_lb * nu_scale;

                // 6. 3rd-Order Recursive-Regularized Hermite projection (RR-LBM, Malaspinas 2015) + Guo forcing
                let omega = 1.0 / tau_eff;
                let one_minus_omega = 1.0 - omega;
                let force_pref = 1.0 - 0.5 * omega;

                // 3rd-order Hermite coefficients: equilibrium cubic Mach correction + recursive non-equilibrium
                let a_xxy = rho * ux * ux * uy + one_minus_omega * (2.0 * ux * p_xy + uy * p_xx);
                let a_xxz = rho * ux * ux * uz + one_minus_omega * (2.0 * ux * p_xz + uz * p_xx);
                let a_yyx = rho * uy * uy * ux + one_minus_omega * (2.0 * uy * p_xy + ux * p_yy);
                let a_yyz = rho * uy * uy * uz + one_minus_omega * (2.0 * uy * p_yz + uz * p_yy);
                let a_zzx = rho * uz * uz * ux + one_minus_omega * (2.0 * uz * p_xz + ux * p_zz);
                let a_zzy = rho * uz * uz * uy + one_minus_omega * (2.0 * uz * p_yz + uy * p_zz);

                for k in 0..Q {
                    let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                    let wk = WEIGHTS[k];
                    let h_xx = cx * cx - (1.0 / 3.0);
                    let h_yy = cy * cy - (1.0 / 3.0);
                    let h_zz = cz * cz - (1.0 / 3.0);
                    let f_reg1 = 4.5
                        * wk
                        * (h_xx * p_xx
                            + h_yy * p_yy
                            + h_zz * p_zz
                            + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                    let f_reg3 = 13.5
                        * wk
                        * (h_xx * (cy * a_xxy + cz * a_xxz)
                            + h_yy * (cx * a_yyx + cz * a_yyz)
                            + h_zz * (cx * a_zzx + cy * a_zzy));

                    let cu = cx * ux + cy * uy + cz * uz;
                    let cf = cx * fx + cy * fy + cz * fz;
                    let c_minus_u_f = (cx - ux) * fx + (cy - uy) * fy + (cz - uz) * fz;
                    let s_guo = force_pref * wk * (3.0 * c_minus_u_f + 9.0 * cu * cf);

                    f_out[k] = feq(k, rho, u) + one_minus_omega * f_reg1 + f_reg3 + s_guo;
                }

                let vx_p = ux * sc.vel_scale;
                let vy_p = uy * sc.vel_scale;
                let vz_p = uz * sc.vel_scale;
                let dv2 = ((vx_p - old_vel[idx][0]).powi(2)
                    + (vy_p - old_vel[idx][1]).powi(2)
                    + (vz_p - old_vel[idx][2]).powi(2)) as f64;
                let v2 = (vx_p * vx_p + vy_p * vy_p + vz_p * vz_p) as f64;

                *v_out = [vx_p, vy_p, vz_p];
                *p_out = (rho - 1.0) * p_scale;
                (dv2, v2, f_aero)
            })
            .reduce(
                || (0.0, 0.0, [0.0; 3]),
                |a, b| {
                    (
                        a.0 + b.0,
                        a.1 + b.1,
                        [a.2[0] + b.2[0], a.2[1] + b.2[1], a.2[2] + b.2[2]],
                    )
                },
            );

        std::mem::swap(&mut self.f_curr, &mut self.f_next);
        self.fields.velocity = new_vel;
        self.fields.pressure_pa = new_p;
        self.fields.eddy_viscosity = new_nut;
        self.fields.aero_force_n = [
            stats.2[0] as f32,
            stats.2[1] as f32,
            stats.2[2] as f32,
        ];

        if stats.1 > 1e-18 {
            (stats.0 / stats.1).sqrt() as f32
        } else {
            0.0
        }
    }

    /// Passive scalar Mean Age of Air `div(u * tau) = div(D_eff * grad(tau)) + 1` (fresh inlets = 0 s).
    fn step_air_age_once(&mut self, relax: f32) {
        let [nx, ny, nz] = self.grid.dims;
        let slice = nx * ny;
        let dx = self.scaling.dx;
        let area = dx * dx;
        let vol = dx * dx * dx;
        let nu0 = self.scaling.nu_phys;

        let grid = &self.grid;
        let vel = &self.fields.velocity;
        let nut = &self.fields.eddy_viscosity;
        let age_curr = &self.fields.air_age_s;

        self.age_next
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, a_out)| {
                let ct = grid.cell_type[idx];
                if ct == CELL_SOLID || ct == CELL_INLET {
                    *a_out = 0.0;
                    return;
                }
                let iz = idx / slice;
                let rem = idx - iz * slice;
                let iy = rem / nx;
                let ix = rem - iy * nx;
                let d_p = nu0 + nut[idx] / 0.7;

                let neighbors: [(i32, i32, i32, usize, f32); 6] = [
                    (-1, 0, 0, 0, -1.0),
                    (1, 0, 0, 0, 1.0),
                    (0, -1, 0, 1, -1.0),
                    (0, 1, 0, 1, 1.0),
                    (0, 0, -1, 2, -1.0),
                    (0, 0, 1, 2, 1.0),
                ];

                let mut sum_a = 0.0f32;
                let mut sum_at = 0.0f32;
                let mut net_f = 0.0f32;

                for (ox, oy, oz, axis, sign) in neighbors {
                    let (nx_i, ny_i, nz_i) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                    if nx_i < 0
                        || nx_i >= nx as i32
                        || ny_i < 0
                        || ny_i >= ny as i32
                        || nz_i < 0
                        || nz_i >= nz as i32
                    {
                        continue;
                    }
                    let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                    if grid.cell_type[nb] == CELL_SOLID {
                        continue;
                    }
                    let d_nb = nu0 + nut[nb] / 0.7;
                    let d_face = 0.5 * (d_p + d_nb) * area / dx;
                    let u_f = 0.5 * (vel[idx][axis] + vel[nb][axis]) * sign;
                    let f_face = u_f * area;
                    let pe = if d_face > 1e-15 {
                        (f_face / d_face).abs()
                    } else {
                        1e6
                    };
                    let w = if pe < 10.0 {
                        (1.0 - 0.1 * pe).powi(5)
                    } else {
                        0.0
                    };
                    let a_nb = d_face * w + (-f_face).max(0.0);
                    sum_a += a_nb;
                    sum_at += a_nb * age_curr[nb];
                    net_f += f_face;
                }

                let a_p = sum_a + net_f.max(0.0);
                if a_p > 1e-15 {
                    let target = ((sum_at + net_f.max(0.0) * age_curr[idx] + vol) / a_p)
                        .clamp(0.0, 7200.0);
                    *a_out = (1.0 - relax) * age_curr[idx] + relax * target;
                } else {
                    *a_out = age_curr[idx];
                }
            });

        std::mem::swap(&mut self.fields.air_age_s, &mut self.age_next);
    }
}

/// Conservative MULES-style flux-limited 3D Volume-of-Fluid (VOF) advection with
/// algebraic interface compression. Guarantees strict boundedness `α ∈ [0, 1]` and
/// exact liquid volume conservation across closed solid tank walls.
pub fn step_vof_field(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    substeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    if total == 0 || fields.liquid_alpha.len() != total {
        return;
    }
    let slice = nx * ny;
    let steps = substeps.max(1);
    let dt_sub = scaling.dt / (steps as f32);
    let dt_over_dx = dt_sub / scaling.dx.max(1e-6);

    let mut out_sum = vec![0.0f32; total];
    let mut in_sum = vec![0.0f32; total];
    let mut lam_out = vec![1.0f32; total];
    let mut lam_in = vec![1.0f32; total];

    let face_transfer = |a: usize, b: usize, axis: usize, alpha: &[f32]| -> (usize, usize, f32) {
        let u_n = 0.5 * (fields.velocity[a][axis] + fields.velocity[b][axis]);
        let co = (u_n * dt_over_dx).clamp(-0.45, 0.45);
        let (donor, acceptor, c_abs) = if co >= 0.0 {
            (a, b, co)
        } else {
            (b, a, -co)
        };
        let a_d = alpha[donor];
        let a_a = alpha[acceptor];
        let a_f = (a_d + 0.60 * a_d * (1.0 - a_d) * (a_a - a_d)).clamp(0.0, 1.0);
        (donor, acceptor, c_abs * a_f)
    };

    for _ in 0..steps {
        out_sum.fill(0.0);
        in_sum.fill(0.0);

        for iz in 0..nz {
            let z_off = iz * slice;
            for iy in 0..ny {
                let yz_off = z_off + iy * nx;
                for ix in 0..nx {
                    let a = yz_off + ix;
                    if grid.cell_type[a] == CELL_SOLID {
                        continue;
                    }
                    if ix + 1 < nx {
                        let b = a + 1;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 0, &fields.liquid_alpha);
                            out_sum[d] += df;
                            in_sum[ac] += df;
                        }
                    }
                    if iy + 1 < ny {
                        let b = a + nx;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 1, &fields.liquid_alpha);
                            out_sum[d] += df;
                            in_sum[ac] += df;
                        }
                    }
                    if iz + 1 < nz {
                        let b = a + slice;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 2, &fields.liquid_alpha);
                            out_sum[d] += df;
                            in_sum[ac] += df;
                        }
                    }
                }
            }
        }

        for i in 0..total {
            let a = fields.liquid_alpha[i].clamp(0.0, 1.0);
            lam_out[i] = if out_sum[i] > 1e-12 {
                (a / out_sum[i]).min(1.0)
            } else {
                1.0
            };
            lam_in[i] = if in_sum[i] > 1e-12 {
                ((1.0 - a) / in_sum[i]).min(1.0)
            } else {
                1.0
            };
        }

        let mut next = fields.liquid_alpha.clone();
        for iz in 0..nz {
            let z_off = iz * slice;
            for iy in 0..ny {
                let yz_off = z_off + iy * nx;
                for ix in 0..nx {
                    let a = yz_off + ix;
                    if grid.cell_type[a] == CELL_SOLID {
                        next[a] = 0.0;
                        continue;
                    }
                    if ix + 1 < nx {
                        let b = a + 1;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 0, &fields.liquid_alpha);
                            let fl = df * lam_out[d].min(lam_in[ac]);
                            next[d] -= fl;
                            next[ac] += fl;
                        }
                    }
                    if iy + 1 < ny {
                        let b = a + nx;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 1, &fields.liquid_alpha);
                            let fl = df * lam_out[d].min(lam_in[ac]);
                            next[d] -= fl;
                            next[ac] += fl;
                        }
                    }
                    if iz + 1 < nz {
                        let b = a + slice;
                        if grid.cell_type[b] != CELL_SOLID {
                            let (d, ac, df) = face_transfer(a, b, 2, &fields.liquid_alpha);
                            let fl = df * lam_out[d].min(lam_in[ac]);
                            next[d] -= fl;
                            next[ac] += fl;
                        }
                    }
                }
            }
        }

        for a in &mut next {
            *a = a.clamp(0.0, 1.0);
        }
        fields.liquid_alpha = next;
    }
}

/// Patankar Power-Law Finite-Volume 3D passive scalar species / CO₂ advection-diffusion solver
/// with turbulent Schmidt number `Sc_t = 0.7`, fresh-air Dirichlet inlets, and volumetric sources.
pub fn step_species_field(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    sweeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    if total == 0 || fields.species_ppm.len() != total {
        return;
    }
    let slice = nx * ny;
    let dx = scaling.dx;
    let area = dx * dx;
    let vol = dx * dx * dx;
    let d0 = scaling.species_diffusivity;
    let c_amb = scaling.species_ambient_ppm;
    let relax = 0.85f32;
    let mut next = fields.species_ppm.clone();

    for _ in 0..sweeps.max(1) {
        let vel = &fields.velocity;
        let nut = &fields.eddy_viscosity;
        let c_curr = &fields.species_ppm;

        next.par_iter_mut().enumerate().for_each(|(idx, c_out)| {
            let ct = grid.cell_type[idx];
            if ct == CELL_SOLID || ct == CELL_INLET {
                *c_out = c_amb;
                return;
            }
            let iz = idx / slice;
            let rem = idx - iz * slice;
            let iy = rem / nx;
            let ix = rem - iy * nx;

            let d_eff_p = d0 + nut[idx] / 0.7;
            let neighbors: [(i32, i32, i32, usize, f32); 6] = [
                (-1, 0, 0, 0, -1.0),
                (1, 0, 0, 0, 1.0),
                (0, -1, 0, 1, -1.0),
                (0, 1, 0, 1, 1.0),
                (0, 0, -1, 2, -1.0),
                (0, 0, 1, 2, 1.0),
            ];

            let mut sum_a = 0.0f32;
            let mut sum_ac = 0.0f32;
            let mut net_f = 0.0f32;

            for (ox, oy, oz, axis, sign) in neighbors {
                let (nx_i, ny_i, nz_i) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                if nx_i < 0
                    || nx_i >= nx as i32
                    || ny_i < 0
                    || ny_i >= ny as i32
                    || nz_i < 0
                    || nz_i >= nz as i32
                {
                    continue;
                }
                let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                if grid.cell_type[nb] == CELL_SOLID {
                    continue;
                }
                let d_eff_nb = d0 + nut[nb] / 0.7;
                let d_face = 0.5 * (d_eff_p + d_eff_nb) * area / dx;
                let u_f = 0.5 * (vel[idx][axis] + vel[nb][axis]) * sign;
                let f_face = u_f * area;
                let pe = if d_face > 1e-15 {
                    (f_face / d_face).abs()
                } else {
                    1e6
                };
                let w = if pe < 10.0 {
                    (1.0 - 0.1 * pe).powi(5)
                } else {
                    0.0
                };
                let a_nb = d_face * w + (-f_face).max(0.0);
                sum_a += a_nb;
                sum_ac += a_nb * c_curr[nb];
                net_f += f_face;
            }

            let source = grid.species_source_ppm_s[idx] * vol;
            let a_p = sum_a + net_f.max(0.0);
            if a_p > 1e-15 {
                let c_target =
                    ((sum_ac + net_f.max(0.0) * c_curr[idx] + source) / a_p).clamp(0.0, 50_000.0);
                *c_out = ((1.0 - relax) * c_curr[idx] + relax * c_target).clamp(0.0, 50_000.0);
            } else {
                *c_out = c_curr[idx];
            }
        });

        std::mem::swap(&mut fields.species_ppm, &mut next);
    }
}

/// Computes WALE (Wall-Adapting Local Eddy-Viscosity, Nicoud & Ducros 1999) turbulent kinematic
/// viscosity in lattice units (`Δ = 1`, `C_w = 0.325`), naturally decaying as `O(y³)` at walls.
#[inline]
fn compute_wale_nut_lb(
    vel: &[[f32; 3]],
    grid: &VoxelGrid,
    ix: usize,
    iy: usize,
    iz: usize,
    inv_vs: f32,
) -> f32 {
    let [nx, ny, nz] = grid.dims;
    let sample_u = |x: usize, y: usize, z: usize| -> [f32; 3] {
        let i = grid.idx(x, y, z);
        if grid.cell_type[i] == CELL_SOLID {
            [0.0; 3]
        } else {
            let v = vel[i];
            [v[0] * inv_vs, v[1] * inv_vs, v[2] * inv_vs]
        }
    };

    let xm = ix.saturating_sub(1);
    let xp = (ix + 1).min(nx - 1);
    let ym = iy.saturating_sub(1);
    let yp = (iy + 1).min(ny - 1);
    let zm = iz.saturating_sub(1);
    let zp = (iz + 1).min(nz - 1);

    let inv_dx = if xp > xm { 1.0 / (xp - xm) as f32 } else { 0.0 };
    let inv_dy = if yp > ym { 1.0 / (yp - ym) as f32 } else { 0.0 };
    let inv_dz = if zp > zm { 1.0 / (zp - zm) as f32 } else { 0.0 };

    let uxp = sample_u(xp, iy, iz);
    let uxm = sample_u(xm, iy, iz);
    let uyp = sample_u(ix, yp, iz);
    let uym = sample_u(ix, ym, iz);
    let uzp = sample_u(ix, iy, zp);
    let uzm = sample_u(ix, iy, zm);

    let g00 = (uxp[0] - uxm[0]) * inv_dx;
    let g10 = (uxp[1] - uxm[1]) * inv_dx;
    let g20 = (uxp[2] - uxm[2]) * inv_dx;

    let g01 = (uyp[0] - uym[0]) * inv_dy;
    let g11 = (uyp[1] - uym[1]) * inv_dy;
    let g21 = (uyp[2] - uym[2]) * inv_dy;

    let g02 = (uzp[0] - uzm[0]) * inv_dz;
    let g12 = (uzp[1] - uzm[1]) * inv_dz;
    let g22 = (uzp[2] - uzm[2]) * inv_dz;

    let s2 = g00 * g00
        + g11 * g11
        + g22 * g22
        + 0.5 * ((g01 + g10).powi(2) + (g02 + g20).powi(2) + (g12 + g21).powi(2));

    let g2_00 = g00 * g00 + g01 * g10 + g02 * g20;
    let g2_11 = g10 * g01 + g11 * g11 + g12 * g21;
    let g2_22 = g20 * g02 + g21 * g12 + g22 * g22;
    let tr3 = (g2_00 + g2_11 + g2_22) * (1.0 / 3.0);

    let sd00 = g2_00 - tr3;
    let sd11 = g2_11 - tr3;
    let sd22 = g2_22 - tr3;
    let sd01 = 0.5 * ((g00 * g01 + g01 * g11 + g02 * g21) + (g10 * g00 + g11 * g10 + g12 * g20));
    let sd02 = 0.5 * ((g00 * g02 + g01 * g12 + g02 * g22) + (g20 * g00 + g21 * g10 + g22 * g20));
    let sd12 = 0.5 * ((g10 * g02 + g11 * g12 + g12 * g22) + (g20 * g01 + g21 * g11 + g22 * g21));

    let sd2 =
        sd00 * sd00 + sd11 * sd11 + sd22 * sd22 + 2.0 * (sd01 * sd01 + sd02 * sd02 + sd12 * sd12);
    if sd2 <= 1e-24 {
        return 0.0;
    }
    let denom = s2.powf(2.5) + sd2.powf(1.25);
    if denom <= 1e-18 {
        return 0.0;
    }
    const CW2: f32 = 0.325 * 0.325;
    (CW2 * sd2.powf(1.5) / denom).clamp(0.0, 0.25)
}

/// Convective film heat transfer coefficient `h` [W/(m²·K)] between a solid surface and adjacent fluid cell.
/// Blends exact local turbulent/molecular half-cell Fourier conduction (`2 * k_eff / dx`) with an empirical
/// Nusselt correlation for air and liquid coolants so both coarse and fine meshes yield accurate `R_th [°C/W]`.
#[inline]
pub fn solid_fluid_h_conv(
    u_speed: f32,
    nut_nb: f32,
    k_fluid: f32,
    rho_phys: f32,
    cp_fluid: f32,
    dx: f32,
) -> f32 {
    let k_eff_f = k_fluid + rho_phys * cp_fluid * nut_nb.max(0.0) / 0.85;
    let h_fourier = 2.0 * k_eff_f / dx.max(1e-6);
    let spd = u_speed.max(0.0);
    let h_corr = if rho_phys > 100.0 {
        180.0 + 950.0 * spd.powf(0.8)
    } else {
        5.8 + 14.5 * spd.powf(0.8)
    };
    h_corr.max(h_fourier)
}

/// Conservative 3D upwind advection + turbulent thermal diffusion (`Pr = 0.71`, `Pr_t = 0.85`)
/// coupled with 3D Conjugate Heat Transfer (`THERMAL_MODE_CHT_SOLID` solid conduction + `Watts` heat generation)
/// and isothermal parts/boundaries (`THERMAL_MODE_FIXED_T`, ambient inlets).
pub fn step_temperature_field(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    substeps: usize,
) {
    step_temperature_field_with_prev(grid, scaling, fields, None, substeps);
}

/// Internal CHT + Fluid thermal stepper with optional persistent `temp_prev` buffer enabling
/// Heavy-Ball second-order momentum acceleration (`O(1/sqrt(λ))` convergence) inside high-`k` metal solids.
pub fn step_temperature_field_with_prev(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    temp_prev_opt: Option<&mut Vec<f32>>,
    substeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    if total == 0 {
        return;
    }
    let t_amb = scaling.ambient_temp_c;
    let t_src = scaling.heat_source_temp_c;
    if fields.temperature_c.len() != total {
        fields.temperature_c = vec![t_amb; total];
    }
    let t_lo = (t_amb.min(t_src) - 40.0).max(-100.0);
    let t_hi = t_amb.max(t_src + 15.0).max(380.0);

    let slice = nx * ny;
    let dx = scaling.dx.max(1e-6);
    let area = dx * dx;
    let vol = area * dx;
    let rho_cp = (scaling.rho_phys * scaling.cp_fluid).max(1.0);
    let steps = substeps.max(1);
    let dt_sub = scaling.dt / (steps as f32);
    let dt_over_dx = dt_sub / dx;
    let dt_over_dx2 = dt_sub / area;
    // Physical molecular diffusivity + mesh-scaled subgrid thermal boundary-layer conduction (vanishes as dx -> 0)
    let alpha_lam = (scaling.k_fluid / rho_cp) + 0.008 * dx * (scaling.vel_scale * 0.065);

    let mut local_scratch;
    let next: &mut Vec<f32> = match temp_prev_opt {
        Some(prev) => {
            if prev.len() != total {
                *prev = fields.temperature_c.clone();
            }
            prev
        }
        None => {
            local_scratch = fields.temperature_c.clone();
            &mut local_scratch
        }
    };

    for _ in 0..steps {
        let vel = &fields.velocity;
        let nut = &fields.eddy_viscosity;
        let t_curr = &fields.temperature_c;

        next.par_iter_mut().enumerate().for_each(|(idx, t_out)| {
            let ct = grid.cell_type[idx];
            let tm = grid.thermal_mode[idx];

            if tm == THERMAL_MODE_FIXED_T {
                *t_out = grid.thermal_power_or_temp[idx];
                return;
            }
            if ct == CELL_INLET {
                *t_out = t_amb;
                return;
            }

            let iz = idx / slice;
            let rem = idx - iz * slice;
            let iy = rem / nx;
            let ix = rem - iy * nx;

            let neighbors: [(i32, i32, i32, usize, f32); 6] = [
                (-1, 0, 0, 0, -1.0),
                (1, 0, 0, 0, 1.0),
                (0, -1, 0, 1, -1.0),
                (0, 1, 0, 1, 1.0),
                (0, 0, -1, 2, -1.0),
                (0, 0, 1, 2, 1.0),
            ];

            let tc = t_curr[idx];

            // Conjugate Heat Transfer (CHT) solid cell: Fourier conduction + volumetric Watts + Robin convection
            if tm == THERMAL_MODE_CHT_SOLID {
                let t_prev_i = *t_out; // holds T^{n-1}_i from ping-pong buffer!
                let k_i = grid.thermal_k_w_mk[idx].max(0.02);
                let g_cond_i = 2.0 * k_i * dx; // [W/K] half-cell conductance
                let p_voxel_w = grid.thermal_power_or_temp[idx]; // [W]

                let mut g_sum = 0.0f32;
                let mut q_net = p_voxel_w;

                for (ox, oy, oz, _, _) in neighbors {
                    let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                    if nxi < 0
                        || nxi >= nx as i32
                        || nyi < 0
                        || nyi >= ny as i32
                        || nzi < 0
                        || nzi >= nz as i32
                    {
                        continue;
                    }
                    let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                    let tm_nb = grid.thermal_mode[nb];
                    let t_nb = if tm_nb == THERMAL_MODE_FIXED_T {
                        grid.thermal_power_or_temp[nb]
                    } else {
                        t_curr[nb]
                    };

                    let g_face = if tm_nb == THERMAL_MODE_CHT_SOLID || tm_nb == THERMAL_MODE_FIXED_T
                    {
                        let k_nb = grid.thermal_k_w_mk[nb].max(0.02);
                        let g_cond_nb = 2.0 * k_nb * dx;
                        (g_cond_i * g_cond_nb) / (g_cond_i + g_cond_nb).max(1e-12)
                    } else {
                        let v_nb = vel[nb];
                        let spd = (v_nb[0] * v_nb[0] + v_nb[1] * v_nb[1] + v_nb[2] * v_nb[2]).sqrt();
                        let h_conv = solid_fluid_h_conv(
                            spd,
                            nut[nb],
                            scaling.k_fluid,
                            scaling.rho_phys,
                            scaling.cp_fluid,
                            dx,
                        );
                        let g_conv = h_conv * area;
                        (g_cond_i * g_conv) / (g_cond_i + g_conv).max(1e-12)
                    };

                    g_sum += g_face;
                    q_net += g_face * (t_nb - tc);
                }

                if g_sum > 1e-12 {
                    // Jury-stable Heavy-Ball 2nd-order accelerated relaxation (alpha < 1 + mu, 0 <= mu < 1)
                    const MU_HB: f32 = 0.90;
                    const ALPHA_HB: f32 = 0.92;
                    let t_next = tc + MU_HB * (tc - t_prev_i) + ALPHA_HB * (q_net / g_sum);
                    *t_out = t_next.clamp(t_lo, t_hi);
                } else {
                    *t_out = tc.clamp(t_lo, t_hi);
                }
                return;
            }

            // Fluid cell: upwind advection + turbulent thermal diffusion + solid-fluid convective flux
            let alpha_p = alpha_lam + nut[idx].max(0.0) / 0.85;
            let v_p = vel[idx];
            let spd_p = (v_p[0] * v_p[0] + v_p[1] * v_p[1] + v_p[2] * v_p[2]).sqrt();
            let mut delta_t = 0.0f32;

            for (ox, oy, oz, axis, sign) in neighbors {
                let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                if nxi < 0
                    || nxi >= nx as i32
                    || nyi < 0
                    || nyi >= ny as i32
                    || nzi < 0
                    || nzi >= nz as i32
                {
                    continue;
                }
                let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                let tm_nb = grid.thermal_mode[nb];
                if tm_nb == THERMAL_MODE_FIXED_T {
                    if grid.part_index[nb] != u16::MAX {
                        let t_s = grid.thermal_power_or_temp[nb];
                        delta_t += 0.055 * (t_s - tc);
                    }
                    continue;
                }
                if tm_nb == THERMAL_MODE_CHT_SOLID {
                    let t_s = t_curr[nb];
                    let k_s = grid.thermal_k_w_mk[nb].max(0.02);
                    let g_cond_s = 2.0 * k_s * dx;
                    let h_conv = solid_fluid_h_conv(
                        spd_p,
                        nut[idx],
                        scaling.k_fluid,
                        scaling.rho_phys,
                        scaling.cp_fluid,
                        dx,
                    );
                    let g_conv = (h_conv * area).max(1e-12);
                    let g_sf = (g_cond_s * g_conv) / (g_cond_s + g_conv);
                    let fo_phys = (g_sf * dt_sub) / (rho_cp * vol);
                    let fo_film = fo_phys.max(0.024 * (g_sf / g_conv)).min(0.11);
                    delta_t += fo_film * (t_s - tc);
                    continue;
                }

                let t_nb = t_curr[nb];
                // Upwind advection flux
                let u_f = 0.5 * (vel[idx][axis] + vel[nb][axis]) * sign;
                let co = (u_f * dt_over_dx).clamp(-0.42, 0.42);
                if co < 0.0 {
                    delta_t += (-co) * (t_nb - tc);
                }
                // Effective thermal diffusion (stability-clamped Fourier number)
                let alpha_nb = alpha_lam + nut[nb].max(0.0) / 0.85;
                let fo = (0.5 * (alpha_p + alpha_nb) * dt_over_dx2).clamp(0.0, 0.12);
                delta_t += fo * (t_nb - tc);
            }

            *t_out = (tc + delta_t).clamp(t_lo, t_hi);
        });

        std::mem::swap(&mut fields.temperature_c, next);
    }
}


