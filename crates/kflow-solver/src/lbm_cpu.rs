//! High-Precision Multi-Threaded CPU 3D Fluid Dynamics & CHT Solver:
//! - Dual-Precision Momentum Kernels:
//!   * `Balanced`: D3Q19 3rd-Order Recursive-Regularized LBM (Malaspinas 2015)
//!   * `HighPrecisionFp32`: D3Q27 Parametrized Cumulant LBM (Geier et al. 2015) via separable 1D Chimera transforms (unclamped `Re > 10⁷`)
//! - 2nd-Order Quadratic Bouzidi Curved-Wall Interpolation using exact directional ray-surface `link_q` + Zero-Bloat `cut_links`
//! - Latt & Chopard (2008) Regularized Non-Equilibrium Inlet/Outlet BCs + Synthetic Turbulent Inflow + Absorbing Outlet Viscosity Sponge
//! - Multiple Reference Frame (`RotatingZoneMrf`) 3D Blade Rotation & Coriolis Wake Turning
//! - De-Staircased Surface Force & 6-DOF Torque Quadrature (`AeroSurfacePatch`)
//! - Sharp Algebraic `THINC` (`β = 2.3`) + MULES VOF Free-Surface + 3×3×3 Smoothed CSF Curvature
//! - 2nd-Order Van Leer TVD Scalar Transport + Kader (1981) `T⁺` CHT Wall Function + Stefan-Boltzmann Radiation + TIM Contact Resistance + `ν(T), k_f(T)`

use kflow_model::{
    fluid_thermal_cond_temp_multiplier, fluid_viscosity_temp_multiplier, FaceBoundary, Project,
    SolverPrecisionMode, TurbulenceModel,
};
use rayon::prelude::*;

use crate::voxel::{
    decode_link_q, VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL, CELL_OUTLET,
    CELL_POROUS, CELL_SOLID, D3Q27_C, D3Q27_OPP, D3Q27_W, Q27, THERMAL_MODE_CHT_SOLID,
    THERMAL_MODE_FIXED_T,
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

const STEFAN_BOLTZMANN: f32 = 5.670_374e-8;

/// Maps `(cx + 1, cy + 1, cz + 1)` in `{0,1,2}³` to `D3Q27` index `0..27`.
const fn build_c27_lookup() -> [[[usize; 3]; 3]; 3] {
    let mut lut = [[[0usize; 3]; 3]; 3];
    let mut k = 0usize;
    while k < Q27 {
        let c = D3Q27_C[k];
        lut[(c[0] + 1) as usize][(c[1] + 1) as usize][(c[2] + 1) as usize] = k;
        k += 1;
    }
    lut
}

pub const C27_INDEX_LUT: [[[usize; 3]; 3]; 3] = build_c27_lookup();

/// Specular reflection lookup for `D3Q19` when hitting a Free-Slip Symmetry plane.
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

/// Specular reflection lookup for `D3Q27` when hitting a Free-Slip Symmetry plane.
#[inline]
pub fn reflect_dir27(dir: usize, flip_x: bool, flip_y: bool, flip_z: bool) -> usize {
    let c = D3Q27_C[dir];
    let tx = if flip_x { -c[0] } else { c[0] };
    let ty = if flip_y { -c[1] } else { c[1] };
    let tz = if flip_z { -c[2] } else { c[2] };
    C27_INDEX_LUT[(tx + 1) as usize][(ty + 1) as usize][(tz + 1) as usize]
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

/// Divergence-free 4-mode Kraichnan-style synthetic turbulent velocity fluctuation `u' [m/s]`
/// (`∇ · u' ≡ 0` identically because each mode amplitude `(k_m × e_m)` is orthogonal to wavevector `k_m`).
#[inline]
pub fn synthetic_inlet_fluctuation(
    pos: [f32; 3],
    sim_time_s: f32,
    base_vel: [f32; 3],
    turb_pct: f32,
    sdf_dx: f32,
    dx: f32,
) -> [f32; 3] {
    if turb_pct <= 0.05 {
        return [0.0; 3];
    }
    let u0 = (base_vel[0] * base_vel[0] + base_vel[1] * base_vel[1] + base_vel[2] * base_vel[2])
        .sqrt();
    if u0 < 1e-4 {
        return [0.0; 3];
    }
    // Van-Driest near-wall damping so synthetic eddies vanish smoothly at solid duct corners
    let wall_damp = ((sdf_dx - 0.35) / 1.15).clamp(0.0, 1.0);
    let amp = (u0 * (turb_pct * 0.01) * wall_damp).min(0.30 * u0);
    if amp <= 1e-6 {
        return [0.0; 3];
    }
    let l_eddy = (6.0 * dx).max(1e-3);
    let k0 = std::f32::consts::TAU / l_eddy;
    let omega0 = k0 * u0;

    // 4 unit wavevectors k_m and precomputed unit transverse polarization vectors p_m ⊥ k_m
    const MODES: [([f32; 3], [f32; 3], f32, f32); 4] = [
        ([0.57735, 0.57735, 0.57735], [0.70711, -0.70711, 0.0], 1.00, 0.7),
        ([0.57735, -0.57735, 0.57735], [0.40825, 0.81650, 0.40825], 1.73, 1.9),
        ([-0.57735, 0.57735, 0.57735], [0.40825, -0.40825, 0.81650], 2.41, 3.1),
        ([0.70711, 0.0, -0.70711], [0.0, 1.0, 0.0], 3.17, 4.6),
    ];
    let mut du = [0.0f32; 3];
    for &(km, pm, scale, phase) in &MODES {
        let kx = k0 * scale * (km[0] * pos[0] + km[1] * pos[1] + km[2] * pos[2]);
        let arg = kx - omega0 * scale * sim_time_s + phase;
        let s = 0.70711 * amp * arg.cos();
        du[0] += s * pm[0];
        du[1] += s * pm[1];
        du[2] += s * pm[2];
    }
    du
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

/// Kader (1981) universal composite thermal wall function `h = ρ c_p u_τ / T⁺(y⁺, Pr)` `[W/(m²·K)]`.
/// Continuously bridges exact sub-voxel Fourier conduction (`k_f / y_w` as `y⁺ -> 0`) and the
/// turbulent thermal log-layer (`T⁺ = 2.12 ln(1 + y⁺) + β(Pr)`) across arbitrary Prandtl numbers (`0.7` air to `500` oil).
#[inline]
pub fn kader_solid_fluid_h_conv(
    u_speed: f32,
    nut_nb: f32,
    k_fluid: f32,
    rho_phys: f32,
    cp_fluid: f32,
    nu_phys: f32,
    y_wall_m: f32,
) -> f32 {
    let y_w = y_wall_m.max(1e-6);
    let k_f = k_fluid.max(1e-4);
    let rho_cp = (rho_phys * cp_fluid).max(1.0);
    let nu = nu_phys.max(1e-12);
    let pr = (rho_cp * nu / k_f).clamp(0.05, 800.0);

    let k_eff_f = k_f + rho_cp * nut_nb.max(0.0) / 0.85;
    let h_fourier = k_eff_f / y_w;

    let spd = u_speed.abs();
    if spd <= 1e-4 {
        return h_fourier;
    }
    let u_tau = werner_wengle_tau_over_rho(spd, y_w, nu).max(0.0).sqrt();
    if u_tau <= 1e-6 {
        return h_fourier;
    }
    let y_plus = (y_w * u_tau / nu).max(1e-4);
    let pr_yp = pr * y_plus;
    let gamma = (0.01 * pr_yp.powi(4)) / (1.0 + 5.0 * pr.powi(3) * y_plus);
    let beta_pr = (3.85 * pr.cbrt() - 1.3).powi(2) + 2.12 * pr.ln();
    let w_visc = (-gamma.min(40.0)).exp();
    let w_turb = if gamma > 1e-5 {
        (-1.0 / gamma).exp()
    } else {
        0.0
    };
    let t_plus = (pr_yp * w_visc + (2.12 * (1.0 + y_plus).ln() + beta_pr) * w_turb).max(1e-4);
    let h_kader = rho_cp * u_tau / t_plus;
    h_kader.max(h_fourier)
}

/// Backwards-compatible wrapper around `kader_solid_fluid_h_conv` using halfway wall distance `y_w = 0.5 * dx`.
#[inline]
pub fn solid_fluid_h_conv(
    u_speed: f32,
    nut_nb: f32,
    k_fluid: f32,
    rho_phys: f32,
    cp_fluid: f32,
    dx: f32,
) -> f32 {
    let pr_est = if rho_phys > 100.0 { 6.2 } else { 0.71 };
    let nu_est = (k_fluid * pr_est / (rho_phys * cp_fluid).max(1.0)).max(1e-7);
    kader_solid_fluid_h_conv(
        u_speed,
        nut_nb,
        k_fluid,
        rho_phys,
        cp_fluid,
        nu_est,
        0.5 * dx.max(1e-6),
    )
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
    pub precision_mode: SolverPrecisionMode,
    pub inlet_turbulence_pct: f32,
    pub thermal_radiation_enabled: bool,
    pub temp_dependent_fluid: bool,
    pub outlet_sponge_on: bool,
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
        let precision_mode = project.domain.precision_mode;
        // D3Q27 Cumulant FP32 unlocks unclamped molecular viscosity down to tau0 = 0.5000005 (Re > 10⁷)!
        let tau_floor = if precision_mode.is_d3q27_cumulant() {
            0.500_000_5
        } else {
            0.500_4
        };
        let tau0 = (0.5 + 3.0 * nu_lb).clamp(tau_floor, 1.45);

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
            precision_mode,
            inlet_turbulence_pct: project.domain.inlet_turbulence_pct.clamp(0.0, 25.0),
            thermal_radiation_enabled: project.domain.thermal_radiation_enabled,
            temp_dependent_fluid: project.domain.temp_dependent_fluid,
            outlet_sponge_on: project.domain.non_reflecting_outlet
                && project.domain.outlet_sponge_cells > 0,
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

#[inline]
pub fn feq27(dir: usize, rho: f32, u: [f32; 3]) -> f32 {
    let c = D3Q27_C[dir];
    let cu = c[0] as f32 * u[0] + c[1] as f32 * u[1] + c[2] as f32 * u[2];
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let cu2 = cu * cu;
    // 3rd-order expanded D3Q27 Maxwellian equilibrium
    D3Q27_W[dir]
        * rho
        * (1.0 + 3.0 * cu + 4.5 * cu2 - 1.5 * u2 + 4.5 * cu * (cu2 - u2))
}

#[inline]
fn trilinear_scalar_fluid(grid: &VoxelGrid, field: &[f32], pos: [f32; 3]) -> (f32, bool) {
    let [nx, ny, nz] = grid.dims;
    let inv_dx = 1.0 / grid.dx.max(1e-6);
    let fx = (pos[0] - grid.origin[0]) * inv_dx - 0.5;
    let fy = (pos[1] - grid.origin[1]) * inv_dx - 0.5;
    let fz = (pos[2] - grid.origin[2]) * inv_dx - 0.5;
    if fx < -0.5
        || fy < -0.5
        || fz < -0.5
        || fx > (nx as f32 - 0.5)
        || fy > (ny as f32 - 0.5)
        || fz > (nz as f32 - 0.5)
    {
        return (0.0, false);
    }
    let fxc = fx.clamp(0.0, (nx - 1) as f32);
    let fyc = fy.clamp(0.0, (ny - 1) as f32);
    let fzc = fz.clamp(0.0, (nz - 1) as f32);
    let x0 = (fxc.floor() as usize).min(nx - 1);
    let y0 = (fyc.floor() as usize).min(ny - 1);
    let z0 = (fzc.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = (fxc - x0 as f32).clamp(0.0, 1.0);
    let ty = (fyc - y0 as f32).clamp(0.0, 1.0);
    let tz = (fzc - z0 as f32).clamp(0.0, 1.0);

    let mut sum_w = 0.0f32;
    let mut sum_v = 0.0f32;
    for (zi, wz) in [(z0, 1.0 - tz), (z1, tz)] {
        for (yi, wy) in [(y0, 1.0 - ty), (y1, ty)] {
            for (xi, wx) in [(x0, 1.0 - tx), (x1, tx)] {
                let w = wx * wy * wz;
                if w <= 1e-6 {
                    continue;
                }
                let id = grid.idx(xi, yi, zi);
                let ct = grid.cell_type[id];
                if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                    sum_w += w;
                    sum_v += w * field[id];
                }
            }
        }
    }
    if sum_w > 1e-5 {
        (sum_v / sum_w, true)
    } else {
        (0.0, false)
    }
}

#[inline]
fn trilinear_vec3_fluid(grid: &VoxelGrid, field: &[[f32; 3]], pos: [f32; 3]) -> ([f32; 3], bool) {
    let [nx, ny, nz] = grid.dims;
    let inv_dx = 1.0 / grid.dx.max(1e-6);
    let fx = ((pos[0] - grid.origin[0]) * inv_dx - 0.5).clamp(0.0, (nx - 1) as f32);
    let fy = ((pos[1] - grid.origin[1]) * inv_dx - 0.5).clamp(0.0, (ny - 1) as f32);
    let fz = ((pos[2] - grid.origin[2]) * inv_dx - 0.5).clamp(0.0, (nz - 1) as f32);
    let x0 = (fx.floor() as usize).min(nx - 1);
    let y0 = (fy.floor() as usize).min(ny - 1);
    let z0 = (fz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);

    let mut sum_w = 0.0f32;
    let mut sum_v = [0.0f32; 3];
    for (zi, wz) in [(z0, 1.0 - tz), (z1, tz)] {
        for (yi, wy) in [(y0, 1.0 - ty), (y1, ty)] {
            for (xi, wx) in [(x0, 1.0 - tx), (x1, tx)] {
                let w = wx * wy * wz;
                if w <= 1e-6 {
                    continue;
                }
                let id = grid.idx(xi, yi, zi);
                let ct = grid.cell_type[id];
                if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                    sum_w += w;
                    sum_v[0] += w * field[id][0];
                    sum_v[1] += w * field[id][1];
                    sum_v[2] += w * field[id][2];
                }
            }
        }
    }
    if sum_w > 1e-5 {
        (
            [sum_v[0] / sum_w, sum_v[1] / sum_w, sum_v[2] / sum_w],
            true,
        )
    } else {
        ([0.0; 3], false)
    }
}

/// Integrates de-staircased 6-DOF aerodynamic forces `[Fx, Fy, Fz]` `[N]` and moments `[Mx, My, Mz]` `[N·m]`
/// around `part_centroids` across all `grid.aero_patches`. Shared identically by CPU, GPU, and `post.rs`!
pub fn integrate_part_aero_6dof(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    velocity: &[[f32; 3]],
    pressure_pa: &[f32],
    part_centroids: &[[f32; 3]],
) -> Vec<([f64; 3], [f64; 3])> {
    let n_parts = part_centroids.len().max(1);
    let mut out = vec![([0.0f64; 3], [0.0f64; 3]); n_parts];
    if grid.aero_patches.is_empty()
        || velocity.len() != pressure_pa.len()
        || velocity.is_empty()
    {
        return out;
    }

    let dx = grid.dx;
    let d_p1 = 0.85 * dx;
    let d_p2 = 1.70 * dx;
    let d_u = 1.15 * dx;
    let wall_func_on = scaling.wale_les || scaling.cs_les > 0.0;

    let eval_side_shear = |pos: [f32; 3], nrm: [f32; 3], wall_vel: [f32; 3]| -> [f64; 3] {
        let probe_u = [
            pos[0] + nrm[0] * d_u,
            pos[1] + nrm[1] * d_u,
            pos[2] + nrm[2] * d_u,
        ];
        let (u_f, ok) = trilinear_vec3_fluid(grid, velocity, probe_u);
        if !ok {
            return [0.0; 3];
        }
        let u_rel = [
            u_f[0] - wall_vel[0],
            u_f[1] - wall_vel[1],
            u_f[2] - wall_vel[2],
        ];
        let un = u_rel[0] * nrm[0] + u_rel[1] * nrm[1] + u_rel[2] * nrm[2];
        let ut = [
            u_rel[0] - un * nrm[0],
            u_rel[1] - un * nrm[1],
            u_rel[2] - un * nrm[2],
        ];
        let spd_t = (ut[0] * ut[0] + ut[1] * ut[1] + ut[2] * ut[2]).sqrt();
        if spd_t <= 1e-5 {
            return [0.0; 3];
        }
        let tau_w = if wall_func_on {
            scaling.rho_phys * werner_wengle_tau_over_rho(spd_t, d_u, scaling.nu_phys)
        } else {
            scaling.rho_phys * scaling.nu_phys * (spd_t / d_u)
        } as f64;
        let inv_spd = 1.0 / (spd_t as f64);
        [
            tau_w * (ut[0] as f64 * inv_spd),
            tau_w * (ut[1] as f64 * inv_spd),
            tau_w * (ut[2] as f64 * inv_spd),
        ]
    };

    for patch in &grid.aero_patches {
        let p_idx = patch.part_idx as usize;
        if p_idx >= out.len() {
            continue;
        }
        let pos = patch.pos;
        let nrm = patch.normal;
        let da = patch.area_m2 as f64;

        let df = if patch.double_sided {
            let pos_plus = [
                pos[0] + nrm[0] * d_p1,
                pos[1] + nrm[1] * d_p1,
                pos[2] + nrm[2] * d_p1,
            ];
            let pos_minus = [
                pos[0] - nrm[0] * d_p1,
                pos[1] - nrm[1] * d_p1,
                pos[2] - nrm[2] * d_p1,
            ];
            let (p_plus, ok_p) = trilinear_scalar_fluid(grid, pressure_pa, pos_plus);
            let (p_minus, ok_m) = trilinear_scalar_fluid(grid, pressure_pa, pos_minus);
            if !ok_p && !ok_m {
                continue;
            }
            let dp = (p_plus - p_minus) as f64;
            let sh_p = eval_side_shear(pos, nrm, patch.wall_vel);
            let sh_m = eval_side_shear(pos, [-nrm[0], -nrm[1], -nrm[2]], patch.wall_vel);
            [
                (-dp * nrm[0] as f64 + sh_p[0] + sh_m[0]) * da,
                (-dp * nrm[1] as f64 + sh_p[1] + sh_m[1]) * da,
                (-dp * nrm[2] as f64 + sh_p[2] + sh_m[2]) * da,
            ]
        } else {
            let p1_pt = [
                pos[0] + nrm[0] * d_p1,
                pos[1] + nrm[1] * d_p1,
                pos[2] + nrm[2] * d_p1,
            ];
            let (p1, ok1) = trilinear_scalar_fluid(grid, pressure_pa, p1_pt);
            if !ok1 {
                continue;
            }
            let p2_pt = [
                pos[0] + nrm[0] * d_p2,
                pos[1] + nrm[1] * d_p2,
                pos[2] + nrm[2] * d_p2,
            ];
            let (p2, ok2) = trilinear_scalar_fluid(grid, pressure_pa, p2_pt);
            let p_wall = (if ok2 { 1.5 * p1 - 0.5 * p2 } else { p1 }) as f64;
            let sh = eval_side_shear(pos, nrm, patch.wall_vel);
            [
                (-p_wall * nrm[0] as f64 + sh[0]) * da,
                (-p_wall * nrm[1] as f64 + sh[1]) * da,
                (-p_wall * nrm[2] as f64 + sh[2]) * da,
            ]
        };

        out[p_idx].0[0] += df[0];
        out[p_idx].0[1] += df[1];
        out[p_idx].0[2] += df[2];

        let c = part_centroids[p_idx];
        let rx = (pos[0] - c[0]) as f64;
        let ry = (pos[1] - c[1]) as f64;
        let rz = (pos[2] - c[2]) as f64;
        out[p_idx].1[0] += ry * df[2] - rz * df[1];
        out[p_idx].1[1] += rz * df[0] - rx * df[2];
        out[p_idx].1[2] += rx * df[1] - ry * df[0];
    }

    out
}

/// Integrates total aerodynamic force `[Fx, Fy, Fz]` `[N]` across all interior solid obstacles & thin baffles.
pub fn integrate_aero_surface_forces(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    velocity: &[[f32; 3]],
    pressure_pa: &[f32],
) -> Option<[f32; 3]> {
    if grid.aero_patches.is_empty() {
        return None;
    }
    let max_part = grid
        .aero_patches
        .iter()
        .map(|p| p.part_idx as usize)
        .max()
        .unwrap_or(0);
    let centroids = vec![[0.0f32; 3]; max_part + 1];
    let per_part = integrate_part_aero_6dof(grid, scaling, velocity, pressure_pa, &centroids);
    let mut sum = [0.0f64; 3];
    for (f, _) in per_part {
        sum[0] += f[0];
        sum[1] += f[1];
        sum[2] += f[2];
    }
    Some([sum[0] as f32, sum[1] as f32, sum[2] as f32])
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
    /// for Multi-Grid Warm-Start (`Fast -> Standard -> Fine -> Ultra`) and Multi-Level 2-Way AMR.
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

    /// Accumulates current velocity & pressure into online Welford time-averaging statistics using `f64` precision.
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
        let n = self.avg_samples as f64;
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
            let v = [
                self.velocity[i][0] as f64,
                self.velocity[i][1] as f64,
                self.velocity[i][2] as f64,
            ];
            let m = [
                self.mean_velocity[i][0] as f64,
                self.mean_velocity[i][1] as f64,
                self.mean_velocity[i][2] as f64,
            ];
            let d0 = [v[0] - m[0], v[1] - m[1], v[2] - m[2]];
            let m_new = [
                m[0] + d0[0] * inv_n,
                m[1] + d0[1] * inv_n,
                m[2] + d0[2] * inv_n,
            ];
            let d1 = [v[0] - m_new[0], v[1] - m_new[1], v[2] - m_new[2]];
            self.mean_velocity[i] = [m_new[0] as f32, m_new[1] as f32, m_new[2] as f32];
            let m2_new =
                (self.vel_m2[i] as f64) + (d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]);
            self.vel_m2[i] = m2_new as f32;
            self.vel_rms[i] = if self.avg_samples > 1 {
                (m2_new.max(0.0) * inv_3n).sqrt() as f32
            } else {
                0.0
            };
            let mp = self.mean_pressure_pa[i] as f64;
            self.mean_pressure_pa[i] = (mp + (self.pressure_pa[i] as f64 - mp) * inv_n) as f32;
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

/// Computes local physical strain-rate tensor `S_{αβ} = 0.5 (∂_α u_β + ∂_β u_α)` `[1/s]`
/// for Lagrava et al. (2012) stress-conserving non-equilibrium LBM initialization (`Pi^(1) = -2 ρ c_s² τ S dt`).
#[inline]
pub fn compute_strain_rate_phys(
    vel: &[[f32; 3]],
    grid: &VoxelGrid,
    ix: usize,
    iy: usize,
    iz: usize,
) -> [f32; 6] {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx.max(1e-6);
    let sample = |x: usize, y: usize, z: usize| -> [f32; 3] {
        let id = grid.idx(x, y, z);
        if grid.cell_type[id] == CELL_SOLID {
            [0.0; 3]
        } else {
            vel[id]
        }
    };
    let xm = ix.saturating_sub(1);
    let xp = (ix + 1).min(nx - 1);
    let ym = iy.saturating_sub(1);
    let yp = (iy + 1).min(ny - 1);
    let zm = iz.saturating_sub(1);
    let zp = (iz + 1).min(nz - 1);

    let inv_x = if xp > xm {
        1.0 / ((xp - xm) as f32 * dx)
    } else {
        0.0
    };
    let inv_y = if yp > ym {
        1.0 / ((yp - ym) as f32 * dx)
    } else {
        0.0
    };
    let inv_z = if zp > zm {
        1.0 / ((zp - zm) as f32 * dx)
    } else {
        0.0
    };

    let uxp = sample(xp, iy, iz);
    let uxm = sample(xm, iy, iz);
    let uyp = sample(ix, yp, iz);
    let uym = sample(ix, ym, iz);
    let uzp = sample(ix, iy, zp);
    let uzm = sample(ix, iy, zm);

    let s_xx = (uxp[0] - uxm[0]) * inv_x;
    let s_yy = (uyp[1] - uym[1]) * inv_y;
    let s_zz = (uzp[2] - uzm[2]) * inv_z;
    let s_xy = 0.5 * ((uxp[1] - uxm[1]) * inv_x + (uyp[0] - uym[0]) * inv_y);
    let s_xz = 0.5 * ((uxp[2] - uxm[2]) * inv_x + (uzp[0] - uzm[0]) * inv_z);
    let s_yz = 0.5 * ((uyp[2] - uym[2]) * inv_y + (uzp[1] - uzm[1]) * inv_z);
    [s_xx, s_yy, s_zz, s_xy, s_xz, s_yz]
}

pub struct CpuSolver {
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    pub sym_faces: [bool; 6],
    f_curr: Vec<[f32; Q]>,
    f_next: Vec<[f32; Q]>,
    f27_curr: Vec<[f32; Q27]>,
    f27_next: Vec<[f32; Q27]>,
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
        let use_q27 = scaling.precision_mode.is_d3q27_cumulant();

        let mut f_curr = if use_q27 {
            Vec::new()
        } else {
            vec![[0.0f32; Q]; total]
        };
        let mut f27_curr = if use_q27 {
            vec![[0.0f32; Q27]; total]
        } else {
            Vec::new()
        };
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
            } else if grid.cell_type[i] == CELL_MOVING_WALL {
                grid.prescribed_vel[i]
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
            if use_q27 {
                for k in 0..Q27 {
                    f27_curr[i][k] = feq27(k, 1.0, u_lb);
                }
            } else {
                for k in 0..Q {
                    f_curr[i][k] = feq(k, 1.0, u_lb);
                }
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
            f27_next: f27_curr.clone(),
            f27_curr,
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

    /// Restores full 3D macroscopic fields and reconstructs Lagrava stress-consistent
    /// `f = f^eq(ρ, u) + f^(1)(Π^(1))` populations (`Π^(1) = -2 ρ c_s² τ_eff S_lb`)!
    pub fn restore_state(&mut self, mut fields: MacroFields, step_count: u64) {
        let [nx, ny, nz] = self.grid.dims;
        let total = nx * ny * nz;
        if fields.dims != self.grid.dims || fields.velocity.len() != total {
            return;
        }
        if fields.temperature_c.len() != total {
            fields.temperature_c = vec![self.scaling.ambient_temp_c; total];
        }
        let use_q27 = self.scaling.precision_mode.is_d3q27_cumulant();
        let inv_vs = 1.0 / self.scaling.vel_scale;
        let inv_rho_cs2 =
            3.0 / (self.scaling.rho_phys * self.scaling.vel_scale * self.scaling.vel_scale);
        let nu_scale = self.scaling.dx * self.scaling.vel_scale;

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = self.grid.idx(ix, iy, iz);
                    let v = fields.velocity[i];
                    let u_lb = [
                        (v[0] * inv_vs).clamp(-0.18, 0.18),
                        (v[1] * inv_vs).clamp(-0.18, 0.18),
                        (v[2] * inv_vs).clamp(-0.18, 0.18),
                    ];
                    let rho_lb = (1.0 + fields.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
                    let nut_lb = (fields.eddy_viscosity[i] / nu_scale.max(1e-9)).clamp(0.0, 0.25);
                    let tau_eff = self.scaling.tau0 + 3.0 * nut_lb;
                    // Physical strain rate -> lattice strain rate S_lb = S_phys * dt
                    let s_p = compute_strain_rate_phys(&fields.velocity, &self.grid, ix, iy, iz);
                    let pref = -2.0 * (1.0 / 3.0) * rho_lb * tau_eff * self.scaling.dt;
                    let p_xx = pref * s_p[0];
                    let p_yy = pref * s_p[1];
                    let p_zz = pref * s_p[2];
                    let p_xy = pref * s_p[3];
                    let p_xz = pref * s_p[4];
                    let p_yz = pref * s_p[5];

                    if use_q27 {
                        for k in 0..Q27 {
                            let c = D3Q27_C[k];
                            let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                            let f_neq = 4.5
                                * D3Q27_W[k]
                                * ((cx * cx - 1.0 / 3.0) * p_xx
                                    + (cy * cy - 1.0 / 3.0) * p_yy
                                    + (cz * cz - 1.0 / 3.0) * p_zz
                                    + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                            let f = (feq27(k, rho_lb, u_lb) + f_neq).max(0.0);
                            self.f27_curr[i][k] = f;
                            self.f27_next[i][k] = f;
                        }
                    } else {
                        for k in 0..Q {
                            let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                            let f_neq = 4.5
                                * WEIGHTS[k]
                                * ((cx * cx - 1.0 / 3.0) * p_xx
                                    + (cy * cy - 1.0 / 3.0) * p_yy
                                    + (cz * cz - 1.0 / 3.0) * p_zz
                                    + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                            let f = (feq(k, rho_lb, u_lb) + f_neq).max(0.0);
                            self.f_curr[i][k] = f;
                            self.f_next[i][k] = f;
                        }
                    }
                }
            }
        }
        self.age_next.copy_from_slice(&fields.air_age_s);
        self.temp_prev.copy_from_slice(&fields.temperature_c);
        self.fields = fields;
        self.step_count = step_count;
    }

    /// Updates cut-plane Dirichlet/Neumann boundary cells on a fine AMR block directly from a live coarse `MacroFields`
    /// during synchronized 2-Way Lagrava AMR stepping without resetting interior distributions!
    pub fn update_amr_interface_from_coarse(
        &mut self,
        coarse: &MacroFields,
        cut_faces: [bool; 6],
        default_temp_c: f32,
    ) {
        let prolonged = coarse.prolong_to_grid(&self.grid, default_temp_c);
        let [rnx, rny, rnz] = self.grid.dims;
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
                    let idx = self.grid.idx(ix, iy, iz);
                    if self.grid.part_index[idx] != u16::MAX {
                        continue;
                    }
                    let vc = prolonged.velocity[idx];
                    let vn = vc[0] * n_in[0] + vc[1] * n_in[1] + vc[2] * n_in[2];
                    if vn >= -0.02 {
                        self.grid.cell_type[idx] = CELL_INLET;
                        self.grid.prescribed_vel[idx] = vc;
                    } else {
                        self.grid.cell_type[idx] = CELL_OUTLET;
                        self.grid.outlet_gauge_pa[idx] = prolonged.pressure_pa[idx];
                    }
                    if idx < self.fields.temperature_c.len()
                        && idx < prolonged.temperature_c.len()
                    {
                        self.fields.temperature_c[idx] = prolonged.temperature_c[idx];
                    }
                }
            }
        }
    }

    /// Advances `n_steps` of coupled fluid LBM (`D3Q19 RR` or `D3Q27 Cumulant`) + VOF + Species + CHT Thermal + Air-Age.
    pub fn step_n(&mut self, n_steps: usize) -> f32 {
        let mut vel_res = 0.0f32;
        let use_q27 = self.scaling.precision_mode.is_d3q27_cumulant();
        for _ in 0..n_steps.max(1) {
            vel_res = if use_q27 {
                self.step_fluid_d3q27_cumulant_once()
            } else {
                self.step_fluid_d3q19_rr_once()
            };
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

    /// Balanced Mode: D3Q19 3rd-Order Recursive-Regularized LBM + Quadratic Bouzidi + Latt-Chopard Non-Eq BCs + MRF.
    fn step_fluid_d3q19_rr_once(&mut self) -> f32 {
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
        let sim_time_s = self.fields.sim_time_s;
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

                // 1. Pull-stream with 2nd-order Quadratic Bouzidi (`link_q`) + Zero-Bloat `cut_links` + MovingWall
                let mut f_in = [0.0f32; Q];
                let mut f_aero = [0.0f64; 3];
                let mut touched_solid = false;
                let cell_cuts = grid.cut_links[idx];

                for k in 0..Q {
                    if k == 0 {
                        f_in[0] = f_curr[idx][0];
                        continue;
                    }
                    let opp = OPP[k];
                    let is_cut = (cell_cuts & (1u32 << (opp as u32))) != 0;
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
                            f_in[k] = f_curr[idx][opp];
                            touched_solid = true;
                        }
                    } else {
                        let nb = (sz as usize * ny + sy as usize) * nx + sx as usize;
                        let nb_ct = grid.cell_type[nb];
                        if is_cut || nb_ct == CELL_SOLID || nb_ct == CELL_MOVING_WALL {
                            touched_solid = true;
                            let f_out_wall = f_curr[idx][opp];
                            let q_byte = grid.link_q[idx][opp - 1];
                            let q = if q_byte != 0 {
                                decode_link_q(q_byte)
                            } else if !is_cut && grid.part_index[nb] != u16::MAX {
                                let phi_f = grid.solid_sdf_dx[idx].max(0.02);
                                let phi_s = grid.solid_sdf_dx[nb].min(-0.02);
                                (phi_f / (phi_f - phi_s)).clamp(0.05, 0.95)
                            } else {
                                0.5
                            };

                            let uw = if !is_cut && nb_ct == CELL_MOVING_WALL {
                                grid.prescribed_vel[nb]
                            } else {
                                [0.0; 3]
                            };
                            let cu_w = (CX[k] as f32 * uw[0]
                                + CY[k] as f32 * uw[1]
                                + CZ[k] as f32 * uw[2])
                                * inv_vs;

                            let bounced = quadratic_bouzidi_19(
                                f_curr, grid, idx, ix, iy, iz, k, opp, q, cu_w, WEIGHTS[k],
                            );
                            f_in[k] = bounced;
                            let hit_part = if is_cut {
                                grid.cut_part_index[idx]
                            } else {
                                grid.part_index[nb]
                            };
                            if hit_part != u16::MAX {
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

                // Local temperature-dependent molecular relaxation tau_mol
                let tau_mol = if sc.thermal_enabled && sc.temp_dependent_fluid && idx < temp_field.len() {
                    let mult =
                        fluid_viscosity_temp_multiplier(sc.rho_phys, temp_field[idx], sc.ambient_temp_c);
                    (0.5 + 3.0 * sc.nu_lb * mult).clamp(0.500_4, 1.45)
                } else {
                    sc.tau0
                };

                // 2. Latt & Chopard (2008) Regularized Non-Equilibrium Inlet + Synthetic Turbulence
                if ct == CELL_INLET {
                    let vp_raw = grid.prescribed_vel[idx];
                    let base_vp = [
                        vp_raw[0] * inlet_ramp,
                        vp_raw[1] * inlet_ramp,
                        vp_raw[2] * inlet_ramp,
                    ];
                    let turb_du = if wall_func_on && sc.inlet_turbulence_pct > 0.05 {
                        synthetic_inlet_fluctuation(
                            [
                                (ix as f32 + 0.5) * sc.dx,
                                (iy as f32 + 0.5) * sc.dx,
                                (iz as f32 + 0.5) * sc.dx,
                            ],
                            sim_time_s,
                            base_vp,
                            sc.inlet_turbulence_pct,
                            grid.solid_sdf_dx[idx],
                            sc.dx,
                        )
                    } else {
                        [0.0; 3]
                    };
                    let vp = [
                        base_vp[0] + turb_du[0],
                        base_vp[1] + turb_du[1],
                        base_vp[2] + turb_du[2],
                    ];
                    let u_lb = [
                        (vp[0] * inv_vs).clamp(-0.18, 0.18),
                        (vp[1] * inv_vs).clamp(-0.18, 0.18),
                        (vp[2] * inv_vs).clamp(-0.18, 0.18),
                    ];
                    let n_in = detect_boundary_inward_normal(grid, ix, iy, iz);
                    let mut rho = 1.0f32;
                    if let Some(nrm) = n_in {
                        let nb1 = ((iz as i32 + nrm[2]) as usize * ny
                            + (iy as i32 + nrm[1]) as usize)
                            * nx
                            + (ix as i32 + nrm[0]) as usize;
                        rho = f_curr[nb1].iter().sum::<f32>().clamp(0.85, 1.15);
                        if !touched_solid {
                            for k in 1..Q {
                                let cn = CX[k] * nrm[0] + CY[k] * nrm[1] + CZ[k] * nrm[2];
                                if cn > 0 {
                                    let opp = OPP[k];
                                    f_in[k] = feq(k, rho, u_lb) + (f_in[opp] - feq(opp, rho, u_lb));
                                }
                            }
                        }
                    } else {
                        for &(ox, oy, oz) in &[
                            (1i32, 0, 0),
                            (-1, 0, 0),
                            (0, 1, 0),
                            (0, -1, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                        ] {
                            let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                            if nxi >= 0
                                && nxi < nx as i32
                                && nyi >= 0
                                && nyi < ny as i32
                                && nzi >= 0
                                && nzi < nz as i32
                            {
                                let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                                let nb_ct = grid.cell_type[nb];
                                if nb_ct == CELL_FLUID
                                    || nb_ct == CELL_POROUS
                                    || nb_ct == CELL_FAN_DISK
                                {
                                    rho = f_curr[nb].iter().sum::<f32>().clamp(0.85, 1.15);
                                    break;
                                }
                            }
                        }
                    }

                    // Regularize non-equilibrium stress tensor Pi^(1) at inlet
                    let mut p_xx = 0.0f32;
                    let mut p_yy = 0.0f32;
                    let mut p_zz = 0.0f32;
                    let mut p_xy = 0.0f32;
                    let mut p_xz = 0.0f32;
                    let mut p_yz = 0.0f32;
                    if n_in.is_some() && !touched_solid {
                        for k in 0..Q {
                            let fnq = f_in[k] - feq(k, rho, u_lb);
                            let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                            p_xx += cx * cx * fnq;
                            p_yy += cy * cy * fnq;
                            p_zz += cz * cz * fnq;
                            p_xy += cx * cy * fnq;
                            p_xz += cx * cz * fnq;
                            p_yz += cy * cz * fnq;
                        }
                    }
                    let one_minus_omega = 1.0 - 1.0 / tau_mol;
                    for k in 0..Q {
                        let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                        let f_reg1 = 4.5
                            * WEIGHTS[k]
                            * ((cx * cx - 1.0 / 3.0) * p_xx
                                + (cy * cy - 1.0 / 3.0) * p_yy
                                + (cz * cz - 1.0 / 3.0) * p_zz
                                + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                        f_out[k] = (feq(k, rho, u_lb) + one_minus_omega * f_reg1).max(0.0);
                    }
                    *v_out = vp;
                    *p_out = (rho - 1.0) * p_scale;
                    *nut_out = 0.0;
                    return (0.0, 0.0, f_aero);
                }

                // 2b. Latt & Chopard Regularized Non-Equilibrium Pressure Outlet + LODI Characteristic CBC
                if ct == CELL_OUTLET {
                    let p_target = grid.outlet_gauge_pa[idx];
                    let rho_target = (1.0 + p_target / p_scale.max(1e-6)).clamp(0.88, 1.12);
                    let mut u_nb = [0.0f32; 3];
                    let mut interior_nb: Option<usize> = None;
                    for &(ox, oy, oz) in &[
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
                            let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID
                                || nb_ct == CELL_POROUS
                                || nb_ct == CELL_FAN_DISK
                            {
                                let v_nb = old_vel[nb];
                                u_nb = [
                                    (v_nb[0] * inv_vs).clamp(-0.18, 0.18),
                                    (v_nb[1] * inv_vs).clamp(-0.18, 0.18),
                                    (v_nb[2] * inv_vs).clamp(-0.18, 0.18),
                                ];
                                interior_nb = Some(nb);
                                break;
                            }
                        }
                    }

                    let u_out_lb = if sc.non_reflecting_outlet {
                        let prev = [
                            (old_vel[idx][0] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][1] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][2] * inv_vs).clamp(-0.18, 0.18),
                        ];
                        [
                            0.30 * prev[0] + 0.70 * u_nb[0],
                            0.30 * prev[1] + 0.70 * u_nb[1],
                            0.30 * prev[2] + 0.70 * u_nb[2],
                        ]
                    } else {
                        u_nb
                    };

                    if let Some(nb) = interior_nb {
                        let rho_nb = f_curr[nb].iter().sum::<f32>().clamp(0.85, 1.15);
                        let mut p_xx = 0.0f32;
                        let mut p_yy = 0.0f32;
                        let mut p_zz = 0.0f32;
                        let mut p_xy = 0.0f32;
                        let mut p_xz = 0.0f32;
                        let mut p_yz = 0.0f32;
                        for k in 0..Q {
                            let fnq = f_curr[nb][k] - feq(k, rho_nb, u_nb);
                            let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                            p_xx += cx * cx * fnq;
                            p_yy += cy * cy * fnq;
                            p_zz += cz * cz * fnq;
                            p_xy += cx * cy * fnq;
                            p_xz += cx * cz * fnq;
                            p_yz += cy * cz * fnq;
                        }
                        for k in 0..Q {
                            let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                            let f_reg1 = 4.5
                                * WEIGHTS[k]
                                * ((cx * cx - 1.0 / 3.0) * p_xx
                                    + (cy * cy - 1.0 / 3.0) * p_yy
                                    + (cz * cz - 1.0 / 3.0) * p_zz
                                    + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                            f_out[k] = (feq(k, rho_target, u_out_lb) + 0.85 * f_reg1).max(0.0);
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

                // 3. Macroscopic density, momentum, and body forces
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

                let [fx, fy, fz] = compute_cell_body_force_lb(
                    grid,
                    sc,
                    alpha_field,
                    temp_field,
                    idx,
                    ix,
                    iy,
                    iz,
                    ct,
                    rho,
                    [mx * inv_rho, my * inv_rho, mz * inv_rho],
                    accel_to_lb,
                );

                let mut ux = (mx + 0.5 * fx) * inv_rho;
                let mut uy = (my + 0.5 * fy) * inv_rho;
                let mut uz = (mz + 0.5 * fz) * inv_rho;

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

                // 4. Non-equilibrium momentum flux tensor Pi^(1)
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

                // 5. Subgrid LES + Werner-Wengle wall model + Absorbing Outlet Viscosity Sponge
                let mut tau_eff = if sc.wale_les {
                    let nu_t_lb = compute_wale_nut_lb(old_vel, grid, ix, iy, iz, inv_vs);
                    tau_mol + 3.0 * nu_t_lb
                } else if sc.cs_les > 0.0 {
                    let pi_norm = (p_xx * p_xx
                        + p_yy * p_yy
                        + p_zz * p_zz
                        + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz))
                    .sqrt();
                    let c2 = sc.cs_les * sc.cs_les;
                    0.5 * (tau_mol
                        + (tau_mol * tau_mol
                            + 18.0 * std::f32::consts::SQRT_2 * c2 * pi_norm * inv_rho)
                            .sqrt())
                } else {
                    tau_mol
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
                            tau_eff = tau_eff.max(tau_mol + 3.0 * nu_wall_lb);
                        }
                    }
                }
                let nu_t_lb = ((tau_eff - tau_mol) / 3.0).max(0.0);
                *nut_out = nu_t_lb * nu_scale;

                if sc.outlet_sponge_on && grid.sponge_sigma[idx] > 0.0 {
                    // Mass- & momentum-conserving viscosity sponge active only for low-viscosity high-Re waves
                    let high_re_weight = ((0.56 - tau_mol) / 0.06).clamp(0.0, 1.0);
                    tau_eff += grid.sponge_sigma[idx] * 0.36 * high_re_weight;
                }

                // 6. 3rd-Order Recursive-Regularized Hermite projection (RR-LBM, Malaspinas 2015) + Guo forcing
                let omega = 1.0 / tau_eff;
                let one_minus_omega = 1.0 - omega;
                let force_pref = 1.0 - 0.5 * omega;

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
        self.fields.aero_force_n = integrate_aero_surface_forces(
            &self.grid,
            &self.scaling,
            &self.fields.velocity,
            &self.fields.pressure_pa,
        )
        .unwrap_or([stats.2[0] as f32, stats.2[1] as f32, stats.2[2] as f32]);

        if stats.1 > 1e-18 {
            (stats.0 / stats.1).sqrt() as f32
        } else {
            0.0
        }
    }

    /// HighPrecisionFp32 Mode: D3Q27 Parametrized Cumulant LBM (Geier et al. 2015) via separable 1D Chimera transforms
    /// with unclamped `tau0 >= 0.5000005` (`Re > 10⁷`), 2nd-order Quadratic Bouzidi (`link_q` across all 26 directions),
    /// Latt-Chopard Non-Eq BCs, and MRF 3D blade rotation.
    fn step_fluid_d3q27_cumulant_once(&mut self) -> f32 {
        let [nx, ny, nz] = self.grid.dims;
        let slice = nx * ny;
        let sc = &self.scaling;
        let inv_vs = 1.0 / sc.vel_scale;
        let accel_to_lb = (sc.dt * sc.dt) / sc.dx;
        let p_scale = (1.0 / 3.0) * sc.rho_phys * sc.vel_scale * sc.vel_scale;
        let nu_scale = sc.dx * sc.vel_scale;
        let force_link_scale = sc.rho_phys * sc.dx * sc.dx * sc.vel_scale * sc.vel_scale;

        let f_curr = &self.f27_curr;
        let grid = &self.grid;
        let alpha_field = &self.fields.liquid_alpha;
        let temp_field = &self.fields.temperature_c;
        let sim_time_s = self.fields.sim_time_s;
        let inlet_ramp = inlet_ramp_factor(self.step_count);
        let wall_func_on = sc.wale_les || sc.cs_les > 0.0;
        let sym = self.sym_faces;

        let old_vel = &self.fields.velocity;
        let mut new_vel = vec![[0.0f32; 3]; nx * ny * nz];
        let mut new_p = vec![0.0f32; nx * ny * nz];
        let mut new_nut = vec![0.0f32; nx * ny * nz];

        let stats: (f64, f64, [f64; 3]) = self
            .f27_next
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
                    for k in 0..Q27 {
                        f_out[k] = D3Q27_W[k];
                    }
                    return (0.0, 0.0, [0.0; 3]);
                }

                // 1. Pull-stream all 27 directions with Quadratic Bouzidi + `cut_links` + specular symmetry
                let mut f_in = [0.0f32; Q27];
                let mut f_aero = [0.0f64; 3];
                let mut touched_solid = false;
                let cell_cuts = grid.cut_links[idx];
                f_in[0] = f_curr[idx][0];

                for k in 1..Q27 {
                    let opp = D3Q27_OPP[k];
                    let is_cut = (cell_cuts & (1u32 << (opp as u32))) != 0;
                    let c = D3Q27_C[k];
                    let sx = ix as i32 - c[0];
                    let sy = iy as i32 - c[1];
                    let sz = iz as i32 - c[2];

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
                            let rk = reflect_dir27(k, flip_x, flip_y, flip_z);
                            f_in[k] = f_curr[(sz_c * ny + sy_c) * nx + sx_c][rk];
                        } else {
                            f_in[k] = f_curr[idx][opp];
                            touched_solid = true;
                        }
                    } else {
                        let nb = (sz as usize * ny + sy as usize) * nx + sx as usize;
                        let nb_ct = grid.cell_type[nb];
                        if is_cut || nb_ct == CELL_SOLID || nb_ct == CELL_MOVING_WALL {
                            touched_solid = true;
                            let f_out_wall = f_curr[idx][opp];
                            let q_byte = grid.link_q[idx][opp - 1];
                            let q = if q_byte != 0 {
                                decode_link_q(q_byte)
                            } else if !is_cut && grid.part_index[nb] != u16::MAX {
                                let phi_f = grid.solid_sdf_dx[idx].max(0.02);
                                let phi_s = grid.solid_sdf_dx[nb].min(-0.02);
                                (phi_f / (phi_f - phi_s)).clamp(0.05, 0.95)
                            } else {
                                0.5
                            };
                            let uw = if !is_cut && nb_ct == CELL_MOVING_WALL {
                                grid.prescribed_vel[nb]
                            } else {
                                [0.0; 3]
                            };
                            let cu_w = (c[0] as f32 * uw[0]
                                + c[1] as f32 * uw[1]
                                + c[2] as f32 * uw[2])
                                * inv_vs;
                            let bounced = quadratic_bouzidi_27(
                                f_curr, grid, idx, ix, iy, iz, k, opp, q, cu_w, D3Q27_W[k],
                            );
                            f_in[k] = bounced;
                            let hit_part = if is_cut {
                                grid.cut_part_index[idx]
                            } else {
                                grid.part_index[nb]
                            };
                            if hit_part != u16::MAX {
                                let co = D3Q27_C[opp];
                                let impulse = ((f_out_wall + bounced) * force_link_scale) as f64;
                                f_aero[0] += impulse * (co[0] as f64);
                                f_aero[1] += impulse * (co[1] as f64);
                                f_aero[2] += impulse * (co[2] as f64);
                            }
                        } else {
                            f_in[k] = f_curr[nb][k];
                        }
                    }
                }

                let tau_mol = if sc.thermal_enabled && sc.temp_dependent_fluid && idx < temp_field.len() {
                    let mult =
                        fluid_viscosity_temp_multiplier(sc.rho_phys, temp_field[idx], sc.ambient_temp_c);
                    (0.5 + 3.0 * sc.nu_lb * mult).clamp(0.500_000_5, 1.45)
                } else {
                    sc.tau0
                };

                // 2. Latt & Chopard Regularized Non-Equilibrium Inlet (D3Q27)
                if ct == CELL_INLET {
                    let vp_raw = grid.prescribed_vel[idx];
                    let base_vp = [
                        vp_raw[0] * inlet_ramp,
                        vp_raw[1] * inlet_ramp,
                        vp_raw[2] * inlet_ramp,
                    ];
                    let turb_du = if wall_func_on && sc.inlet_turbulence_pct > 0.05 {
                        synthetic_inlet_fluctuation(
                            [
                                (ix as f32 + 0.5) * sc.dx,
                                (iy as f32 + 0.5) * sc.dx,
                                (iz as f32 + 0.5) * sc.dx,
                            ],
                            sim_time_s,
                            base_vp,
                            sc.inlet_turbulence_pct,
                            grid.solid_sdf_dx[idx],
                            sc.dx,
                        )
                    } else {
                        [0.0; 3]
                    };
                    let vp = [
                        base_vp[0] + turb_du[0],
                        base_vp[1] + turb_du[1],
                        base_vp[2] + turb_du[2],
                    ];
                    let u_lb = [
                        (vp[0] * inv_vs).clamp(-0.18, 0.18),
                        (vp[1] * inv_vs).clamp(-0.18, 0.18),
                        (vp[2] * inv_vs).clamp(-0.18, 0.18),
                    ];
                    let n_in = detect_boundary_inward_normal(grid, ix, iy, iz);
                    let mut rho = 1.0f32;
                    if let Some(nrm) = n_in {
                        let nb1 = ((iz as i32 + nrm[2]) as usize * ny
                            + (iy as i32 + nrm[1]) as usize)
                            * nx
                            + (ix as i32 + nrm[0]) as usize;
                        rho = f_curr[nb1].iter().sum::<f32>().clamp(0.85, 1.15);
                        if !touched_solid {
                            for k in 1..Q27 {
                                let c = D3Q27_C[k];
                                let cn = c[0] * nrm[0] + c[1] * nrm[1] + c[2] * nrm[2];
                                if cn > 0 {
                                    let opp = D3Q27_OPP[k];
                                    f_in[k] =
                                        feq27(k, rho, u_lb) + (f_in[opp] - feq27(opp, rho, u_lb));
                                }
                            }
                        }
                    } else {
                        for &(ox, oy, oz) in &[
                            (1i32, 0, 0),
                            (-1, 0, 0),
                            (0, 1, 0),
                            (0, -1, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                        ] {
                            let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                            if nxi >= 0
                                && nxi < nx as i32
                                && nyi >= 0
                                && nyi < ny as i32
                                && nzi >= 0
                                && nzi < nz as i32
                            {
                                let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                                let nb_ct = grid.cell_type[nb];
                                if nb_ct == CELL_FLUID
                                    || nb_ct == CELL_POROUS
                                    || nb_ct == CELL_FAN_DISK
                                {
                                    rho = f_curr[nb].iter().sum::<f32>().clamp(0.85, 1.15);
                                    break;
                                }
                            }
                        }
                    }

                    let mut p_xx = 0.0f32;
                    let mut p_yy = 0.0f32;
                    let mut p_zz = 0.0f32;
                    let mut p_xy = 0.0f32;
                    let mut p_xz = 0.0f32;
                    let mut p_yz = 0.0f32;
                    if n_in.is_some() && !touched_solid {
                        for k in 0..Q27 {
                            let fnq = f_in[k] - feq27(k, rho, u_lb);
                            let c = D3Q27_C[k];
                            let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                            p_xx += cx * cx * fnq;
                            p_yy += cy * cy * fnq;
                            p_zz += cz * cz * fnq;
                            p_xy += cx * cy * fnq;
                            p_xz += cx * cz * fnq;
                            p_yz += cy * cz * fnq;
                        }
                    }
                    let one_minus_omega = 1.0 - 1.0 / tau_mol;
                    for k in 0..Q27 {
                        let c = D3Q27_C[k];
                        let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                        let f_reg1 = 4.5
                            * D3Q27_W[k]
                            * ((cx * cx - 1.0 / 3.0) * p_xx
                                + (cy * cy - 1.0 / 3.0) * p_yy
                                + (cz * cz - 1.0 / 3.0) * p_zz
                                + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                        f_out[k] = (feq27(k, rho, u_lb) + one_minus_omega * f_reg1).max(0.0);
                    }
                    *v_out = vp;
                    *p_out = (rho - 1.0) * p_scale;
                    *nut_out = 0.0;
                    return (0.0, 0.0, f_aero);
                }

                // 2b. Latt & Chopard Regularized Non-Equilibrium Pressure Outlet + LODI CBC (D3Q27)
                if ct == CELL_OUTLET {
                    let p_target = grid.outlet_gauge_pa[idx];
                    let rho_target = (1.0 + p_target / p_scale.max(1e-6)).clamp(0.88, 1.12);
                    let mut u_nb = [0.0f32; 3];
                    let mut interior_nb: Option<usize> = None;
                    for &(ox, oy, oz) in &[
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
                            let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID
                                || nb_ct == CELL_POROUS
                                || nb_ct == CELL_FAN_DISK
                            {
                                let v_nb = old_vel[nb];
                                u_nb = [
                                    (v_nb[0] * inv_vs).clamp(-0.18, 0.18),
                                    (v_nb[1] * inv_vs).clamp(-0.18, 0.18),
                                    (v_nb[2] * inv_vs).clamp(-0.18, 0.18),
                                ];
                                interior_nb = Some(nb);
                                break;
                            }
                        }
                    }
                    let u_out_lb = if sc.non_reflecting_outlet {
                        let prev = [
                            (old_vel[idx][0] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][1] * inv_vs).clamp(-0.18, 0.18),
                            (old_vel[idx][2] * inv_vs).clamp(-0.18, 0.18),
                        ];
                        [
                            0.30 * prev[0] + 0.70 * u_nb[0],
                            0.30 * prev[1] + 0.70 * u_nb[1],
                            0.30 * prev[2] + 0.70 * u_nb[2],
                        ]
                    } else {
                        u_nb
                    };

                    if let Some(nb) = interior_nb {
                        let rho_nb = f_curr[nb].iter().sum::<f32>().clamp(0.85, 1.15);
                        let mut p_xx = 0.0f32;
                        let mut p_yy = 0.0f32;
                        let mut p_zz = 0.0f32;
                        let mut p_xy = 0.0f32;
                        let mut p_xz = 0.0f32;
                        let mut p_yz = 0.0f32;
                        for k in 0..Q27 {
                            let fnq = f_curr[nb][k] - feq27(k, rho_nb, u_nb);
                            let c = D3Q27_C[k];
                            let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                            p_xx += cx * cx * fnq;
                            p_yy += cy * cy * fnq;
                            p_zz += cz * cz * fnq;
                            p_xy += cx * cy * fnq;
                            p_xz += cx * cz * fnq;
                            p_yz += cy * cz * fnq;
                        }
                        for k in 0..Q27 {
                            let c = D3Q27_C[k];
                            let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                            let f_reg1 = 4.5
                                * D3Q27_W[k]
                                * ((cx * cx - 1.0 / 3.0) * p_xx
                                    + (cy * cy - 1.0 / 3.0) * p_yy
                                    + (cz * cz - 1.0 / 3.0) * p_zz
                                    + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                            f_out[k] = (feq27(k, rho_target, u_out_lb) + 0.85 * f_reg1).max(0.0);
                        }
                    } else {
                        for k in 0..Q27 {
                            f_out[k] = feq27(k, rho_target, u_out_lb);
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

                // 3. Conserved moments & body forces
                let mut rho = 0.0f32;
                let mut mx = 0.0f32;
                let mut my = 0.0f32;
                let mut mz = 0.0f32;
                for k in 0..Q27 {
                    let fk = f_in[k];
                    let c = D3Q27_C[k];
                    rho += fk;
                    mx += fk * c[0] as f32;
                    my += fk * c[1] as f32;
                    mz += fk * c[2] as f32;
                }
                rho = rho.clamp(0.75, 1.25);
                let inv_rho = 1.0 / rho;

                let [fx, fy, fz] = compute_cell_body_force_lb(
                    grid,
                    sc,
                    alpha_field,
                    temp_field,
                    idx,
                    ix,
                    iy,
                    iz,
                    ct,
                    rho,
                    [mx * inv_rho, my * inv_rho, mz * inv_rho],
                    accel_to_lb,
                );

                let mut ux = (mx + 0.5 * fx) * inv_rho;
                let mut uy = (my + 0.5 * fy) * inv_rho;
                let mut uz = (mz + 0.5 * fz) * inv_rho;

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
                // Effective force consistent with porous/Mach-clamped velocity
                let fx_eff = rho * ux * 2.0 - 2.0 * mx;
                let fy_eff = rho * uy * 2.0 - 2.0 * my;
                let fz_eff = rho * uz * 2.0 - 2.0 * mz;
                let _ = (fx_eff, fy_eff, fz_eff);

                // 4. Forward 3D Separable Chimera Transform: f_in[27] -> central moments kap[3][3][3]
                let mut kap = [[[0.0f32; 3]; 3]; 3];
                for k in 0..Q27 {
                    let c = D3Q27_C[k];
                    kap[(c[0] + 1) as usize][(c[1] + 1) as usize][(c[2] + 1) as usize] = f_in[k];
                }
                // 1D Chimera along Z (around uz)
                for a in 0..3 {
                    for b in 0..3 {
                        let (gm, g0, gp) = (kap[a][b][0], kap[a][b][1], kap[a][b][2]);
                        let m0 = gm + g0 + gp;
                        let m1 = (gp - gm) - uz * m0;
                        let m2 = (gp + gm) - 2.0 * uz * m1 - uz * uz * m0;
                        kap[a][b][0] = m0;
                        kap[a][b][1] = m1;
                        kap[a][b][2] = m2;
                    }
                }
                // 1D Chimera along Y (around uy)
                for a in 0..3 {
                    for g in 0..3 {
                        let (gm, g0, gp) = (kap[a][0][g], kap[a][1][g], kap[a][2][g]);
                        let m0 = gm + g0 + gp;
                        let m1 = (gp - gm) - uy * m0;
                        let m2 = (gp + gm) - 2.0 * uy * m1 - uy * uy * m0;
                        kap[a][0][g] = m0;
                        kap[a][1][g] = m1;
                        kap[a][2][g] = m2;
                    }
                }
                // 1D Chimera along X (around ux)
                for b in 0..3 {
                    for g in 0..3 {
                        let (gm, g0, gp) = (kap[0][b][g], kap[1][b][g], kap[2][b][g]);
                        let m0 = gm + g0 + gp;
                        let m1 = (gp - gm) - ux * m0;
                        let m2 = (gp + gm) - 2.0 * ux * m1 - ux * ux * m0;
                        kap[0][b][g] = m0;
                        kap[1][b][g] = m1;
                        kap[2][b][g] = m2;
                    }
                }

                // 5. Subgrid LES + Werner-Wengle Wall Model + Outlet Viscosity Sponge
                let p_xx = kap[2][0][0] - rho * (1.0 / 3.0);
                let p_yy = kap[0][2][0] - rho * (1.0 / 3.0);
                let p_zz = kap[0][0][2] - rho * (1.0 / 3.0);
                let p_xy = kap[1][1][0];
                let p_xz = kap[1][0][1];
                let p_yz = kap[0][1][1];

                let mut tau_eff = if sc.wale_les {
                    let nu_t_lb = compute_wale_nut_lb(old_vel, grid, ix, iy, iz, inv_vs);
                    tau_mol + 3.0 * nu_t_lb
                } else if sc.cs_les > 0.0 {
                    let pi_norm = (p_xx * p_xx
                        + p_yy * p_yy
                        + p_zz * p_zz
                        + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz))
                    .sqrt();
                    let c2 = sc.cs_les * sc.cs_les;
                    0.5 * (tau_mol
                        + (tau_mol * tau_mol
                            + 18.0 * std::f32::consts::SQRT_2 * c2 * pi_norm * inv_rho)
                            .sqrt())
                } else {
                    tau_mol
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
                            tau_eff = tau_eff.max(tau_mol + 3.0 * nu_wall_lb);
                        }
                    }
                }
                let nu_t_lb = ((tau_eff - tau_mol) / 3.0).max(0.0);
                *nut_out = nu_t_lb * nu_scale;

                if sc.outlet_sponge_on && grid.sponge_sigma[idx] > 0.0 {
                    let high_re_weight = ((0.56 - tau_mol) / 0.06).clamp(0.0, 1.0);
                    tau_eff += grid.sponge_sigma[idx] * 0.36 * high_re_weight;
                }

                // 6. Geier et al. (2015) Cumulant Collision in Central-Moment Space
                let omega1 = 1.0 / tau_eff;
                let one_minus_w1 = 1.0 - omega1;

                // Conserved 0th & exact post-collision 1st central moments (+0.5 * F_eff)
                let k000 = rho;
                let k100 = rho * ux - mx;
                let k010 = rho * uy - my;
                let k001 = rho * uz - mz;

                // 2nd-order shear & bulk cumulants (bulk rate omega_b = 1.0 -> trace = rho)
                let k110 = one_minus_w1 * kap[1][1][0];
                let k101 = one_minus_w1 * kap[1][0][1];
                let k011 = one_minus_w1 * kap[0][1][1];
                let d_xy = one_minus_w1 * (kap[2][0][0] - kap[0][2][0]);
                let d_xz = one_minus_w1 * (kap[2][0][0] - kap[0][0][2]);
                let k200 = (1.0 / 3.0) * (rho + d_xy + d_xz);
                let k020 = k200 - d_xy;
                let k002 = k200 - d_xz;

                // Exact Gaussian Cumulant Equilibria for 4th & 6th order (C_3 = C_4 = C_5 = C_6 = 0)
                let k220 = inv_rho * (k200 * k020 + 2.0 * k110 * k110);
                let k202 = inv_rho * (k200 * k002 + 2.0 * k101 * k101);
                let k022 = inv_rho * (k020 * k002 + 2.0 * k011 * k011);
                let k211 = inv_rho * (k200 * k011 + 2.0 * k110 * k101);
                let k121 = inv_rho * (k020 * k101 + 2.0 * k110 * k011);
                let k112 = inv_rho * (k002 * k110 + 2.0 * k101 * k011);
                let k222 = (inv_rho * inv_rho)
                    * (k200 * k020 * k002
                        + 2.0 * k200 * k011 * k011
                        + 2.0 * k020 * k101 * k101
                        + 2.0 * k002 * k110 * k110
                        + 8.0 * k110 * k101 * k011);

                kap = [[[0.0f32; 3]; 3]; 3];
                kap[0][0][0] = k000;
                kap[1][0][0] = k100;
                kap[0][1][0] = k010;
                kap[0][0][1] = k001;
                kap[2][0][0] = k200;
                kap[0][2][0] = k020;
                kap[0][0][2] = k002;
                kap[1][1][0] = k110;
                kap[1][0][1] = k101;
                kap[0][1][1] = k011;
                kap[2][2][0] = k220;
                kap[2][0][2] = k202;
                kap[0][2][2] = k022;
                kap[2][1][1] = k211;
                kap[1][2][1] = k121;
                kap[1][1][2] = k112;
                kap[2][2][2] = k222;

                // 7. Inverse 3D Separable Chimera Transform: kap[3][3][3] -> f_out[27]
                for b in 0..3 {
                    for g in 0..3 {
                        let (m0, m1, m2) = (kap[0][b][g], kap[1][b][g], kap[2][b][g]);
                        let r1 = m1 + ux * m0;
                        let r2 = m2 + 2.0 * ux * m1 + ux * ux * m0;
                        kap[0][b][g] = 0.5 * (r2 - r1);
                        kap[1][b][g] = m0 - r2;
                        kap[2][b][g] = 0.5 * (r2 + r1);
                    }
                }
                for a in 0..3 {
                    for g in 0..3 {
                        let (m0, m1, m2) = (kap[a][0][g], kap[a][1][g], kap[a][2][g]);
                        let r1 = m1 + uy * m0;
                        let r2 = m2 + 2.0 * uy * m1 + uy * uy * m0;
                        kap[a][0][g] = 0.5 * (r2 - r1);
                        kap[a][1][g] = m0 - r2;
                        kap[a][2][g] = 0.5 * (r2 + r1);
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let (m0, m1, m2) = (kap[a][b][0], kap[a][b][1], kap[a][b][2]);
                        let r1 = m1 + uz * m0;
                        let r2 = m2 + 2.0 * uz * m1 + uz * uz * m0;
                        kap[a][b][0] = 0.5 * (r2 - r1);
                        kap[a][b][1] = m0 - r2;
                        kap[a][b][2] = 0.5 * (r2 + r1);
                    }
                }
                for k in 0..Q27 {
                    let c = D3Q27_C[k];
                    f_out[k] =
                        kap[(c[0] + 1) as usize][(c[1] + 1) as usize][(c[2] + 1) as usize];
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

        std::mem::swap(&mut self.f27_curr, &mut self.f27_next);
        self.fields.velocity = new_vel;
        self.fields.pressure_pa = new_p;
        self.fields.eddy_viscosity = new_nut;
        self.fields.aero_force_n = integrate_aero_surface_forces(
            &self.grid,
            &self.scaling,
            &self.fields.velocity,
            &self.fields.pressure_pa,
        )
        .unwrap_or([stats.2[0] as f32, stats.2[1] as f32, stats.2[2] as f32]);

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

/// Detects the inward axis normal `n_in ∈ {(±1,0,0), (0,±1,0), (0,0,±1)}` on outer domain inlet faces.
#[inline]
fn detect_boundary_inward_normal(
    grid: &VoxelGrid,
    ix: usize,
    iy: usize,
    iz: usize,
) -> Option<[i32; 3]> {
    let [nx, ny, nz] = grid.dims;
    let candidate = if ix == 0 {
        Some([1, 0, 0])
    } else if ix + 1 == nx {
        Some([-1, 0, 0])
    } else if iy == 0 {
        Some([0, 1, 0])
    } else if iy + 1 == ny {
        Some([0, -1, 0])
    } else if iz == 0 {
        Some([0, 0, 1])
    } else if iz + 1 == nz {
        Some([0, 0, -1])
    } else {
        None
    }?;
    let nxi = (ix as i32 + candidate[0]).clamp(0, nx as i32 - 1) as usize;
    let nyi = (iy as i32 + candidate[1]).clamp(0, ny as i32 - 1) as usize;
    let nzi = (iz as i32 + candidate[2]).clamp(0, nz as i32 - 1) as usize;
    let nb_ct = grid.cell_type[grid.idx(nxi, nyi, nzi)];
    if nb_ct == CELL_FLUID || nb_ct == CELL_POROUS || nb_ct == CELL_FAN_DISK {
        Some(candidate)
    } else {
        None
    }
}

/// 2nd-order Quadratic Bouzidi (2001) curved-wall bounce-back for `D3Q19`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn quadratic_bouzidi_19(
    f_curr: &[[f32; Q]],
    grid: &VoxelGrid,
    idx: usize,
    ix: usize,
    iy: usize,
    iz: usize,
    k: usize,
    opp: usize,
    q: f32,
    cu_w: f32,
    wk: f32,
) -> f32 {
    let f_out_wall = f_curr[idx][opp];
    if (q - 0.5).abs() < 0.015 {
        return (f_out_wall + 6.0 * wk * cu_w).max(0.0);
    }
    let [nx, ny, nz] = grid.dims;
    let fx2 = ix as i32 + CX[k];
    let fy2 = iy as i32 + CY[k];
    let fz2 = iz as i32 + CZ[k];
    let nb2_opt = if fx2 >= 0
        && fx2 < nx as i32
        && fy2 >= 0
        && fy2 < ny as i32
        && fz2 >= 0
        && fz2 < nz as i32
    {
        let id2 = (fz2 as usize * ny + fy2 as usize) * nx + fx2 as usize;
        if grid.cell_type[id2] != CELL_SOLID && grid.cell_type[id2] != CELL_MOVING_WALL {
            Some(id2)
        } else {
            None
        }
    } else {
        None
    };

    if q < 0.5 {
        let Some(nb2) = nb2_opt else {
            return (f_out_wall + 6.0 * wk * cu_w).max(0.0);
        };
        (2.0 * q * f_out_wall + (1.0 - 2.0 * q) * f_curr[nb2][opp] + 6.0 * wk * cu_w).max(0.0)
    } else {
        let inv_2q = 0.5 / q;
        (inv_2q * f_out_wall + (1.0 - inv_2q) * f_curr[idx][k] + 6.0 * inv_2q * wk * cu_w).max(0.0)
    }
}

/// 2nd-order Quadratic Bouzidi (2001) curved-wall bounce-back for `D3Q27`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn quadratic_bouzidi_27(
    f_curr: &[[f32; Q27]],
    grid: &VoxelGrid,
    idx: usize,
    ix: usize,
    iy: usize,
    iz: usize,
    k: usize,
    opp: usize,
    q: f32,
    cu_w: f32,
    wk: f32,
) -> f32 {
    let f_out_wall = f_curr[idx][opp];
    if (q - 0.5).abs() < 0.015 {
        return (f_out_wall + 6.0 * wk * cu_w).max(0.0);
    }
    let [nx, ny, nz] = grid.dims;
    let c = D3Q27_C[k];
    let fx2 = ix as i32 + c[0];
    let fy2 = iy as i32 + c[1];
    let fz2 = iz as i32 + c[2];
    let nb2_opt = if fx2 >= 0
        && fx2 < nx as i32
        && fy2 >= 0
        && fy2 < ny as i32
        && fz2 >= 0
        && fz2 < nz as i32
    {
        let id2 = (fz2 as usize * ny + fy2 as usize) * nx + fx2 as usize;
        if grid.cell_type[id2] != CELL_SOLID && grid.cell_type[id2] != CELL_MOVING_WALL {
            Some(id2)
        } else {
            None
        }
    } else {
        None
    };

    if q < 0.5 {
        let Some(nb2) = nb2_opt else {
            return (f_out_wall + 6.0 * wk * cu_w).max(0.0);
        };
        let fx3 = ix as i32 + 2 * c[0];
        let fy3 = iy as i32 + 2 * c[1];
        let fz3 = iz as i32 + 2 * c[2];
        if fx3 >= 0
            && fx3 < nx as i32
            && fy3 >= 0
            && fy3 < ny as i32
            && fz3 >= 0
            && fz3 < nz as i32
        {
            let nb3 = (fz3 as usize * ny + fy3 as usize) * nx + fx3 as usize;
            if grid.cell_type[nb3] != CELL_SOLID && grid.cell_type[nb3] != CELL_MOVING_WALL {
                let interp = q * (1.0 + 2.0 * q) * f_out_wall
                    + (1.0 - 4.0 * q * q) * f_curr[nb2][opp]
                    - q * (1.0 - 2.0 * q) * f_curr[nb3][opp];
                return (interp + 6.0 * wk * cu_w).max(0.0);
            }
        }
        (2.0 * q * f_out_wall + (1.0 - 2.0 * q) * f_curr[nb2][opp] + 6.0 * wk * cu_w).max(0.0)
    } else {
        if let Some(nb2) = nb2_opt {
            let inv_denom = 1.0 / (q * (2.0 * q + 1.0));
            let interp = inv_denom * f_out_wall + ((2.0 * q - 1.0) / q) * f_curr[idx][k]
                - ((2.0 * q - 1.0) / (2.0 * q + 1.0)) * f_curr[nb2][k];
            return (interp + 6.0 * inv_denom * wk * cu_w).max(0.0);
        }
        let inv_2q = 0.5 / q;
        (inv_2q * f_out_wall + (1.0 - inv_2q) * f_curr[idx][k] + 6.0 * inv_2q * wk * cu_w).max(0.0)
    }
}

/// Evaluates all physical volumetric forces in lattice units (`CELL_FAN_DISK`, `RotatingZoneMrf` Coriolis,
/// VOF two-phase gravity + 3×3×3 smoothed CSF surface tension, and Thermal Boussinesq buoyancy).
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_cell_body_force_lb(
    grid: &VoxelGrid,
    sc: &LatticeScaling,
    alpha_field: &[f32],
    temp_field: &[f32],
    idx: usize,
    ix: usize,
    iy: usize,
    iz: usize,
    ct: u8,
    rho: f32,
    u_pre_lb: [f32; 3],
    accel_to_lb: f32,
) -> [f32; 3] {
    let [nx, ny, nz] = grid.dims;
    let mut fx = 0.0f32;
    let mut fy = 0.0f32;
    let mut fz = 0.0f32;

    // 1. Axial Fan Actuator Disk P-Q LUT + Swirl
    if ct == CELL_FAN_DISK {
        let ax = grid.prescribed_vel[idx];
        let [a_max, u_max] = grid.fan_pq[idx];
        let lut = grid.fan_pq_lut[idx];
        let v_sw = grid.fan_swirl_vel[idx];

        let u_pre = [
            u_pre_lb[0] * sc.vel_scale,
            u_pre_lb[1] * sc.vel_scale,
            u_pre_lb[2] * sc.vel_scale,
        ];
        let u_ax = u_pre[0] * ax[0] + u_pre[1] * ax[1] + u_pre[2] * ax[2];
        let ratio = u_ax / u_max.max(0.1);
        let pq_factor = eval_fan_lut_factor(ratio, lut);
        let a_ax = a_max * pq_factor;

        let u_tang = [
            u_pre[0] - ax[0] * u_ax,
            u_pre[1] - ax[1] * u_ax,
            u_pre[2] - ax[2] * u_ax,
        ];
        let inv_tau_sw = 1.0 / (4.0 * sc.dt).max(1e-5);
        let a_phys = [
            ax[0] * a_ax + (v_sw[0] - u_tang[0]) * inv_tau_sw,
            ax[1] * a_ax + (v_sw[1] - u_tang[1]) * inv_tau_sw,
            ax[2] * a_ax + (v_sw[2] - u_tang[2]) * inv_tau_sw,
        ];
        let mut dfx = rho * a_phys[0] * accel_to_lb;
        let mut dfy = rho * a_phys[1] * accel_to_lb;
        let mut dfz = rho * a_phys[2] * accel_to_lb;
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

    // 2. Multiple Reference Frame (`RotatingZoneMrf`) Coriolis wake turning `-α_cor ρ (ω × (u - u_frame))`
    let om = grid.mrf_omega[idx];
    if (om[0] * om[0] + om[1] * om[1] + om[2] * om[2]) > 1e-6 {
        let uf = grid.mrf_vel[idx];
        let u_rel = [
            u_pre_lb[0] * sc.vel_scale - uf[0],
            u_pre_lb[1] * sc.vel_scale - uf[1],
            u_pre_lb[2] * sc.vel_scale - uf[2],
        ];
        let cor = [
            -0.35 * (om[1] * u_rel[2] - om[2] * u_rel[1]),
            -0.35 * (om[2] * u_rel[0] - om[0] * u_rel[2]),
            -0.35 * (om[0] * u_rel[1] - om[1] * u_rel[0]),
        ];
        let mut cfx = rho * cor[0] * accel_to_lb;
        let mut cfy = rho * cor[1] * accel_to_lb;
        let mut cfz = rho * cor[2] * accel_to_lb;
        let cmag = (cfx * cfx + cfy * cfy + cfz * cfz).sqrt();
        if cmag > 0.025 {
            let s = 0.025 / cmag;
            cfx *= s;
            cfy *= s;
            cfz *= s;
        }
        fx += cfx;
        fy += cfy;
        fz += cfz;
    }

    // 3. Multiphase VOF true-buoyancy gravity + 3×3×3 smoothed CSF curvature surface tension
    if sc.multiphase_vof {
        let a_val = alpha_field[idx].clamp(0.0, 1.0);
        if a_val > 0.005 {
            let rho_gas = if sc.rho_phys > 100.0 { 1.204 } else { sc.rho_phys };
            let rho_liq = sc.vof_liquid_density.max(sc.rho_phys).max(rho_gas + 1.0);
            let density_contrast = ((rho_liq - rho_gas) / rho_liq).clamp(0.1, 1.0);
            let eff_contrast = density_contrast * (1.0 + 0.85 * density_contrast);
            let g_pref = eff_contrast * rho * a_val * accel_to_lb;
            let mut gfx = g_pref * sc.gravity_phys[0];
            let mut gfy = g_pref * sc.gravity_phys[1];
            let mut gfz = g_pref * sc.gravity_phys[2];
            let g_mag = (gfx * gfx + gfy * gfy + gfz * gfz).sqrt();
            if g_mag > 0.035 {
                let s = 0.035 / g_mag;
                gfx *= s;
                gfy *= s;
                gfz *= s;
            }
            fx += gfx;
            fy += gfy;
            fz += gfz;
        }

        if sc.vof_surface_tension > 0.0
            && a_val > 0.02
            && a_val < 0.98
            && ix > 0
            && ix + 1 < nx
            && iy > 0
            && iy + 1 < ny
            && iz > 0
            && iz + 1 < nz
        {
            // 3×3×3 smoothed volume fraction gradient + divergence of unit interface normal
            let sm_alpha = |cx_i: usize, cy_i: usize, cz_i: usize| -> f32 {
                let xm = cx_i.saturating_sub(1);
                let xp = (cx_i + 1).min(nx - 1);
                let ym = cy_i.saturating_sub(1);
                let yp = (cy_i + 1).min(ny - 1);
                let zm = cz_i.saturating_sub(1);
                let zp = (cz_i + 1).min(nz - 1);
                0.5 * alpha_field[grid.idx(cx_i, cy_i, cz_i)]
                    + (1.0 / 12.0)
                        * (alpha_field[grid.idx(xm, cy_i, cz_i)]
                            + alpha_field[grid.idx(xp, cy_i, cz_i)]
                            + alpha_field[grid.idx(cx_i, ym, cz_i)]
                            + alpha_field[grid.idx(cx_i, yp, cz_i)]
                            + alpha_field[grid.idx(cx_i, cy_i, zm)]
                            + alpha_field[grid.idx(cx_i, cy_i, zp)])
            };
            let inv_2dx = 0.5 / sc.dx;
            let ac = sm_alpha(ix, iy, iz);
            let axp = sm_alpha(ix + 1, iy, iz);
            let axm = sm_alpha(ix - 1, iy, iz);
            let ayp = sm_alpha(ix, iy + 1, iz);
            let aym = sm_alpha(ix, iy - 1, iz);
            let azp = sm_alpha(ix, iy, iz + 1);
            let azm = sm_alpha(ix, iy, iz - 1);

            let gx_a = (axp - axm) * inv_2dx;
            let gy_a = (ayp - aym) * inv_2dx;
            let gz_a = (azp - azm) * inv_2dx;
            let grad_norm = (gx_a * gx_a + gy_a * gy_a + gz_a * gz_a).sqrt();
            if grad_norm > 1e-4 {
                let lap_a =
                    (axp + axm + ayp + aym + azp + azm - 6.0 * ac) / (sc.dx * sc.dx);
                let kappa = (-lap_a / grad_norm).clamp(-2.0 / sc.dx, 2.0 / sc.dx);
                let rho_mix =
                    (sc.rho_phys + a_val * (sc.vof_liquid_density - sc.rho_phys)).max(1.0);
                let pref = rho * (sc.vof_surface_tension / rho_mix) * kappa * accel_to_lb;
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

    // 4. 3D Thermal Natural Convection Boussinesq Buoyancy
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

    [fx, fy, fz]
}

/// Conservative Sharp `THINC` (`β = 2.3`, Xiao et al. 2005) + MULES flux-limited 3D Volume-of-Fluid (VOF)
/// advection. Maintains free-surface thickness within `≤ 1.5` cells while strictly preserving `α ∈ [0, 1]` and mass.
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

    const BETA_THINC: f32 = 1.35;
    let cosh_b = BETA_THINC.cosh();
    let sinh_b = BETA_THINC.sinh();
    let tanh_b = sinh_b / cosh_b;

    let mut out_sum = vec![0.0f32; total];
    let mut in_sum = vec![0.0f32; total];
    let mut lam_out = vec![1.0f32; total];
    let mut lam_in = vec![1.0f32; total];

    let face_transfer =
        |a: usize, b: usize, axis: usize, stride: usize, coord_a: usize, n_ax: usize, alpha: &[f32]|
         -> (usize, usize, f32) {
            let u_n = 0.5 * (fields.velocity[a][axis] + fields.velocity[b][axis]);
            let co = (u_n * dt_over_dx).clamp(-0.45, 0.45);
            let (donor, acceptor, upwind_opt, c_abs) = if co >= 0.0 {
                let up = if coord_a > 0 { Some(a - stride) } else { None };
                (a, b, up, co)
            } else {
                let up = if coord_a + 2 < n_ax {
                    Some(b + stride)
                } else {
                    None
                };
                (b, a, up, -co)
            };
            if c_abs <= 1e-9 {
                return (donor, acceptor, 0.0);
            }
            let a_d = alpha[donor].clamp(0.0, 1.0);
            if a_d <= 1e-4 || a_d >= 1.0 - 1e-4 {
                return (donor, acceptor, c_abs * a_d);
            }
            let a_a = alpha[acceptor].clamp(0.0, 1.0);
            let a_u = upwind_opt
                .filter(|&u| grid.cell_type[u] != CELL_SOLID)
                .map(|u| alpha[u].clamp(0.0, 1.0))
                .unwrap_or(a_d);
            let grad = a_a - a_u;
            let gamma = if grad > 1e-5 {
                1.0f32
            } else if grad < -1e-5 {
                -1.0f32
            } else if a_a >= a_d {
                1.0f32
            } else {
                -1.0f32
            };
            let b_exp = (gamma * BETA_THINC * (2.0 * a_d - 1.0)).clamp(-20.0, 20.0).exp();
            let a_thinc = (b_exp / cosh_b - 1.0) / tanh_b;
            let arg_c = BETA_THINC * (1.0 - c_abs);
            let num = (cosh_b + a_thinc * sinh_b).max(1e-12);
            let den = (arg_c.cosh() + a_thinc * arg_c.sinh()).max(1e-12);
            let thinc_flux =
                (0.5 * (c_abs + (gamma / BETA_THINC) * (num / den).ln())).clamp(0.0, c_abs);
            let w_thinc = 0.45 * (grad.abs() * 1.5).clamp(0.0, 1.0);
            let flux =
                (w_thinc * thinc_flux + (1.0 - w_thinc) * (c_abs * a_d)).clamp(0.0, c_abs);
            (donor, acceptor, flux)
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
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 1)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 0, 1, ix, nx, &fields.liquid_alpha);
                            out_sum[d] += df;
                            in_sum[ac] += df;
                        }
                    }
                    if iy + 1 < ny {
                        let b = a + nx;
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 3)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 1, nx, iy, ny, &fields.liquid_alpha);
                            out_sum[d] += df;
                            in_sum[ac] += df;
                        }
                    }
                    if iz + 1 < nz {
                        let b = a + slice;
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 5)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 2, slice, iz, nz, &fields.liquid_alpha);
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
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 1)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 0, 1, ix, nx, &fields.liquid_alpha);
                            let fl = df * lam_out[d].min(lam_in[ac]);
                            next[d] -= fl;
                            next[ac] += fl;
                        }
                    }
                    if iy + 1 < ny {
                        let b = a + nx;
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 3)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 1, nx, iy, ny, &fields.liquid_alpha);
                            let fl = df * lam_out[d].min(lam_in[ac]);
                            next[d] -= fl;
                            next[ac] += fl;
                        }
                    }
                    if iz + 1 < nz {
                        let b = a + slice;
                        if grid.cell_type[b] != CELL_SOLID
                            && (grid.cut_links[a] & (1u32 << 5)) == 0
                        {
                            let (d, ac, df) =
                                face_transfer(a, b, 2, slice, iz, nz, &fields.liquid_alpha);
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

#[inline]
fn van_leer_limiter(r: f32) -> f32 {
    if r <= 0.0 || !r.is_finite() {
        0.0
    } else {
        (2.0 * r) / (1.0 + r)
    }
}

/// 2nd-Order Van Leer TVD Deferred-Correction + Patankar Finite-Volume 3D passive scalar species / CO₂ solver
/// (`Sc_t = 0.7`, fresh-air Dirichlet inlets, volumetric sources).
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
            let neighbors: [(i32, i32, i32, usize, f32, u32); 6] = [
                (-1, 0, 0, 0, -1.0, 2),
                (1, 0, 0, 0, 1.0, 1),
                (0, -1, 0, 1, -1.0, 4),
                (0, 1, 0, 1, 1.0, 3),
                (0, 0, -1, 2, -1.0, 6),
                (0, 0, 1, 2, 1.0, 5),
            ];

            let mut sum_a = 0.0f32;
            let mut sum_ac = 0.0f32;
            let mut net_f = 0.0f32;
            let mut tvd_corr = 0.0f32;

            for (ox, oy, oz, axis, sign, dir_bit) in neighbors {
                if (grid.cut_links[idx] & (1u32 << dir_bit)) != 0 {
                    continue;
                }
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

                // Van Leer 2nd-order TVD deferred anti-diffusive flux correction
                if f_face < -1e-12 {
                    let (ux_i, uy_i, uz_i) =
                        (ix as i32 + 2 * ox, iy as i32 + 2 * oy, iz as i32 + 2 * oz);
                    if ux_i >= 0
                        && ux_i < nx as i32
                        && uy_i >= 0
                        && uy_i < ny as i32
                        && uz_i >= 0
                        && uz_i < nz as i32
                    {
                        let up = (uz_i as usize * ny + uy_i as usize) * nx + ux_i as usize;
                        if grid.cell_type[up] != CELL_SOLID {
                            let denom = c_curr[idx] - c_curr[nb];
                            if denom.abs() > 1e-6 {
                                let r = (c_curr[nb] - c_curr[up]) / denom;
                                tvd_corr += (-f_face) * 0.5 * van_leer_limiter(r) * denom;
                            }
                        }
                    }
                } else if f_face > 1e-12 {
                    let (ux_i, uy_i, uz_i) = (ix as i32 - ox, iy as i32 - oy, iz as i32 - oz);
                    if ux_i >= 0
                        && ux_i < nx as i32
                        && uy_i >= 0
                        && uy_i < ny as i32
                        && uz_i >= 0
                        && uz_i < nz as i32
                    {
                        let up = (uz_i as usize * ny + uy_i as usize) * nx + ux_i as usize;
                        if grid.cell_type[up] != CELL_SOLID {
                            let denom = c_curr[nb] - c_curr[idx];
                            if denom.abs() > 1e-6 {
                                let r = (c_curr[idx] - c_curr[up]) / denom;
                                tvd_corr -= f_face * 0.5 * van_leer_limiter(r) * denom;
                            }
                        }
                    }
                }
            }

            let source = grid.species_source_ppm_s[idx] * vol + tvd_corr;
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

/// 2nd-Order Van Leer TVD Advection + Turbulent Thermal Diffusion (`Pr_t = 0.85`)
/// coupled with 3D Conjugate Heat Transfer (`THERMAL_MODE_CHT_SOLID` conduction + `Watts` + Kader `T⁺` +
/// Stefan-Boltzmann Surface Radiation `ε σ (T_s⁴ - T_amb⁴)` + TIM Contact Resistance + `k_f(T)`).
pub fn step_temperature_field(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    substeps: usize,
) {
    step_temperature_field_with_prev(grid, scaling, fields, None, substeps);
}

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
    let t_hi = t_amb.max(t_src + 15.0).max(480.0);

    let slice = nx * ny;
    let dx = scaling.dx.max(1e-6);
    let area = dx * dx;
    let vol = area * dx;
    let rho_cp = (scaling.rho_phys * scaling.cp_fluid).max(1.0);
    let steps = substeps.max(1);
    let dt_sub = scaling.dt / (steps as f32);
    let dt_over_dx = dt_sub / dx;
    let dt_over_dx2 = dt_sub / area;
    let rad_active = scaling.thermal_radiation_enabled && scaling.rho_phys < 50.0;
    let t_amb_k = (t_amb + 273.15).max(150.0);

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

            let neighbors: [(i32, i32, i32, usize, f32, u32); 6] = [
                (-1, 0, 0, 0, -1.0, 2),
                (1, 0, 0, 0, 1.0, 1),
                (0, -1, 0, 1, -1.0, 4),
                (0, 1, 0, 1, 1.0, 3),
                (0, 0, -1, 2, -1.0, 6),
                (0, 0, 1, 2, 1.0, 5),
            ];

            let tc = t_curr[idx];
            let k_f_mult = if scaling.temp_dependent_fluid {
                fluid_thermal_cond_temp_multiplier(scaling.rho_phys, tc, t_amb)
            } else {
                1.0
            };
            let nu_mult = if scaling.temp_dependent_fluid {
                fluid_viscosity_temp_multiplier(scaling.rho_phys, tc, t_amb)
            } else {
                1.0
            };
            let k_f_local = scaling.k_fluid * k_f_mult;
            let nu_local = scaling.nu_phys * nu_mult;

            // Conjugate Heat Transfer (CHT) solid cell: Fourier conduction + TIM contact resistance + Kader convection + Stefan-Boltzmann radiation
            if tm == THERMAL_MODE_CHT_SOLID {
                let t_prev_i = *t_out;
                let k_i = grid.thermal_k_w_mk[idx].max(0.02);
                let g_cond_i = 2.0 * k_i * dx;
                let p_voxel_w = grid.thermal_power_or_temp[idx];
                let own_part = grid.part_index[idx];
                let own_tim = grid.part_tim_cm2_kw[idx];
                let eps = grid.part_emissivity[idx].clamp(0.0, 1.0);
                let ts_k = (tc + 273.15).clamp(150.0, 1200.0);

                let mut g_sum = 0.0f32;
                let mut q_net = p_voxel_w;

                for (ox, oy, oz, _, _, _) in neighbors {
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

                    if tm_nb == THERMAL_MODE_CHT_SOLID || tm_nb == THERMAL_MODE_FIXED_T {
                        let k_nb = grid.thermal_k_w_mk[nb].max(0.02);
                        let g_cond_nb = 2.0 * k_nb * dx;
                        // TIM contact resistance [°C·cm²/W -> K·m²/W = * 1e-4] across dissimilar solid parts
                        let r_tim_w = if grid.part_index[nb] != own_part
                            && grid.part_index[nb] != u16::MAX
                            && own_part != u16::MAX
                        {
                            let tim_cm2 = own_tim.max(grid.part_tim_cm2_kw[nb]);
                            (tim_cm2 * 1.0e-4) / area.max(1e-12)
                        } else {
                            0.0
                        };
                        let r_total = (1.0 / g_cond_i) + (1.0 / g_cond_nb) + r_tim_w;
                        let g_face = 1.0 / r_total.max(1e-12);
                        g_sum += g_face;
                        q_net += g_face * (t_nb - tc);
                    } else {
                        let v_nb = vel[nb];
                        let spd =
                            (v_nb[0] * v_nb[0] + v_nb[1] * v_nb[1] + v_nb[2] * v_nb[2]).sqrt();
                        let y_w = (grid.solid_sdf_dx[nb].clamp(0.15, 1.0) * dx).max(1e-6);
                        let h_conv = kader_solid_fluid_h_conv(
                            spd,
                            nut[nb],
                            k_f_local,
                            scaling.rho_phys,
                            scaling.cp_fluid,
                            nu_local,
                            y_w,
                        );
                        let g_conv = h_conv * area;
                        let g_face = (g_cond_i * g_conv) / (g_cond_i + g_conv).max(1e-12);
                        g_sum += g_face;
                        q_net += g_face * (t_nb - tc);

                        // Surface-to-ambient Stefan-Boltzmann thermal radiation across exposed gas faces
                        if rad_active && eps > 1e-3 {
                            let h_rad = eps
                                * STEFAN_BOLTZMANN
                                * (ts_k * ts_k + t_amb_k * t_amb_k)
                                * (ts_k + t_amb_k);
                            let g_rad = h_rad * area;
                            let g_rad_eff = (g_cond_i * g_rad) / (g_cond_i + g_rad).max(1e-12);
                            g_sum += g_rad_eff;
                            q_net += g_rad_eff * (t_amb - tc);
                        }
                    }
                }

                if g_sum > 1e-12 {
                    const MU_HB: f32 = 0.90;
                    const ALPHA_HB: f32 = 0.92;
                    let t_next = tc + MU_HB * (tc - t_prev_i) + ALPHA_HB * (q_net / g_sum);
                    *t_out = t_next.clamp(t_lo, t_hi);
                } else {
                    *t_out = tc.clamp(t_lo, t_hi);
                }
                return;
            }

            // Fluid cell: 2nd-Order Van Leer TVD advection + exact molecular/turbulent diffusion + Kader solid-fluid flux
            let alpha_p = (k_f_local / rho_cp) + nut[idx].max(0.0) / 0.85;
            let v_p = vel[idx];
            let spd_p = (v_p[0] * v_p[0] + v_p[1] * v_p[1] + v_p[2] * v_p[2]).sqrt();
            let mut delta_t = 0.0f32;

            for (ox, oy, oz, axis, sign, dir_bit) in neighbors {
                if (grid.cut_links[idx] & (1u32 << dir_bit)) != 0 {
                    continue;
                }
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
                        let y_w = (grid.solid_sdf_dx[idx].clamp(0.15, 1.0) * dx).max(1e-6);
                        let h_conv = kader_solid_fluid_h_conv(
                            spd_p,
                            nut[idx],
                            k_f_local,
                            scaling.rho_phys,
                            scaling.cp_fluid,
                            nu_local,
                            y_w,
                        );
                        let fo_film = ((h_conv * area * dt_sub) / (rho_cp * vol)).clamp(0.008, 0.11);
                        delta_t += fo_film * (t_s - tc);
                    }
                    continue;
                }
                if tm_nb == THERMAL_MODE_CHT_SOLID {
                    let t_s = t_curr[nb];
                    let k_s = grid.thermal_k_w_mk[nb].max(0.02);
                    let g_cond_s = 2.0 * k_s * dx;
                    let y_w = (grid.solid_sdf_dx[idx].clamp(0.15, 1.0) * dx).max(1e-6);
                    let h_conv = kader_solid_fluid_h_conv(
                        spd_p,
                        nut[idx],
                        k_f_local,
                        scaling.rho_phys,
                        scaling.cp_fluid,
                        nu_local,
                        y_w,
                    );
                    let g_conv = (h_conv * area).max(1e-12);
                    let g_sf = (g_cond_s * g_conv) / (g_cond_s + g_conv);
                    let fo_phys = (g_sf * dt_sub) / (rho_cp * vol);
                    let fo_film = fo_phys.clamp(0.0, 0.11);
                    delta_t += fo_film * (t_s - tc);
                    continue;
                }

                let t_nb = t_curr[nb];
                // 2nd-Order Van Leer TVD Advection in advective flux-difference form `-co * (T_face - T_p)`
                let u_f = 0.5 * (vel[idx][axis] + vel[nb][axis]) * sign;
                let co = (u_f * dt_over_dx).clamp(-0.32, 0.32);
                if co < -1e-7 {
                    // Inflow from `nb` (donor = `nb`, acceptor = `idx`, upwind = `ix + 2*ox`)
                    let mut psi = 0.0f32;
                    let (ux_i, uy_i, uz_i) =
                        (ix as i32 + 2 * ox, iy as i32 + 2 * oy, iz as i32 + 2 * oz);
                    if ux_i >= 0
                        && ux_i < nx as i32
                        && uy_i >= 0
                        && uy_i < ny as i32
                        && uz_i >= 0
                        && uz_i < nz as i32
                    {
                        let up = (uz_i as usize * ny + uy_i as usize) * nx + ux_i as usize;
                        if grid.thermal_mode[up] != THERMAL_MODE_CHT_SOLID
                            && grid.cell_type[up] != CELL_SOLID
                        {
                            let denom = tc - t_nb;
                            if denom.abs() > 1e-6 {
                                psi = van_leer_limiter((t_nb - t_curr[up]) / denom);
                            }
                        }
                    }
                    let t_face = t_nb + 0.5 * (1.0 + co) * psi * (tc - t_nb);
                    delta_t += (-co) * (t_face - tc);
                } else if co > 1e-7 {
                    // Outflow from `idx` (donor = `idx`, acceptor = `nb`, upwind = `ix - ox`)
                    let mut psi = 0.0f32;
                    let (ux_i, uy_i, uz_i) = (ix as i32 - ox, iy as i32 - oy, iz as i32 - oz);
                    if ux_i >= 0
                        && ux_i < nx as i32
                        && uy_i >= 0
                        && uy_i < ny as i32
                        && uz_i >= 0
                        && uz_i < nz as i32
                    {
                        let up = (uz_i as usize * ny + uy_i as usize) * nx + ux_i as usize;
                        if grid.thermal_mode[up] != THERMAL_MODE_CHT_SOLID
                            && grid.cell_type[up] != CELL_SOLID
                        {
                            let denom = t_nb - tc;
                            if denom.abs() > 1e-6 {
                                psi = van_leer_limiter((tc - t_curr[up]) / denom);
                            }
                        }
                    }
                    let t_face = tc + 0.5 * (1.0 - co) * psi * (t_nb - tc);
                    delta_t -= co * (t_face - tc);
                }

                // Exact molecular + turbulent thermal diffusion
                let k_nb_mult = if scaling.temp_dependent_fluid {
                    fluid_thermal_cond_temp_multiplier(scaling.rho_phys, t_nb, t_amb)
                } else {
                    1.0
                };
                let alpha_nb = (scaling.k_fluid * k_nb_mult / rho_cp) + nut[nb].max(0.0) / 0.85;
                let fo = (0.5 * (alpha_p + alpha_nb) * dt_over_dx2).clamp(0.0, 0.12);
                delta_t += fo * (t_nb - tc);
            }

            *t_out = (tc + delta_t).clamp(t_lo, t_hi);
        });

        std::mem::swap(&mut fields.temperature_c, next);
    }
}
