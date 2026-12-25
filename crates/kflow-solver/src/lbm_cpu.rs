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

use crate::lbm_simd::{
    age_block, detect_avx2, flow19_block, flow27_block, next_run, species_block, stream_offsets19,
    stream_offsets27, thermal_block, van_leer_limiter, AgeCtx, CellClasses, FlowCtx, FlowScratch,
    SpeciesCtx, ThermalCtx, TransportCtx, BULK, COLLIDE, THERMAL, TRANSPORT,
};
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

/// Lattice speed limit of the solver (Mach 0.33); faster cells are slowed down to it.
pub const MAX_U_LB: f32 = 0.19;

/// Mean speed [m/s] through the narrowest cross-section between inlet faces and their opposite side.
fn peak_section_speed(grid: &VoxelGrid) -> f32 {
    let mut peak = 0.0f32;
    for axis in 0..3 {
        let n = grid.dims[axis];
        let mut open = vec![0u32; n];
        let mut inflow = [0.0f32; 2];
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            let at = match axis {
                0 => i % grid.dims[0],
                1 => (i / grid.dims[0]) % grid.dims[1],
                _ => i / (grid.dims[0] * grid.dims[1]),
            };
            open[at] += u32::from(ct != CELL_SOLID && ct != CELL_MOVING_WALL);
            if ct == CELL_INLET && (at == 0 || at == n - 1) {
                let v = grid.prescribed_vel[i][axis];
                let side = usize::from(at != 0);
                inflow[side] += if side == 0 { v } else { -v }.max(0.0);
            }
        }
        let flow = inflow[0].max(inflow[1]);
        // The first and last planes are boundary cells
        if let Some(narrowest) = open[1..n - 1].iter().copied().filter(|&c| c > 0).min() {
            peak = peak.max(flow / narrowest as f32);
        }
    }
    peak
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
        // Constrictions speed the flow up; its peak (up to ~2.5 x the mean speed of the narrowest
        // section) has to stay below the lattice speed limit.
        let vel_scale = (u_char / target_u_lb)
            .max(2.5 * peak_section_speed(grid) / (0.95 * MAX_U_LB))
            .max(fluid.kinematic_viscosity / (dx * 0.14));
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
        // Tangential slip velocity relative to the wall at distance `d` along the normal
        let slip_at = |d: f32| -> Option<[f32; 3]> {
            let probe = std::array::from_fn(|k| pos[k] + nrm[k] * d);
            let (u, ok) = trilinear_vec3_fluid(grid, velocity, probe);
            let rel: [f32; 3] = std::array::from_fn(|k| u[k] - wall_vel[k]);
            let un = rel[0] * nrm[0] + rel[1] * nrm[1] + rel[2] * nrm[2];
            ok.then(|| std::array::from_fn(|k| rel[k] - un * nrm[k]))
        };
        let Some(mut ut) = slip_at(d_u) else {
            return [0.0; 3];
        };
        if !wall_func_on {
            // Second-order one-sided wall gradient: a boundary layer is curved, so `u(d) / d` alone
            // underestimates the shear on coarse grids.
            if let Some(far) = slip_at(2.0 * d_u) {
                ut = std::array::from_fn(|k| 2.0 * ut[k] - 0.5 * far[k]);
            }
        }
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
        let slice = dnx * dny;
        velocity
            .par_chunks_mut(slice)
            .zip(pressure_pa.par_chunks_mut(slice))
            .zip(eddy_viscosity.par_chunks_mut(slice))
            .zip(air_age_s.par_chunks_mut(slice))
            .zip(liquid_alpha.par_chunks_mut(slice))
            .zip(species_ppm.par_chunks_mut(slice))
            .zip(temperature_c.par_chunks_mut(slice))
            .enumerate()
            .for_each(|(iz, ((((((vel, prs), nut), age), alpha), ppm), temp))| {
                for l in 0..slice {
                    let (iy, ix) = (l / dnx, l % dnx);
                    let i = iz * slice + l;
                    let c = dst.cell_center(ix, iy, iz);
                    let fx = ((c[0] - self.origin[0]) * inv_sdx - 0.5).clamp(0.0, (snx - 1) as f32);
                    let fy = ((c[1] - self.origin[1]) * inv_sdx - 0.5).clamp(0.0, (sny - 1) as f32);
                    let fz = ((c[2] - self.origin[2]) * inv_sdx - 0.5).clamp(0.0, (snz - 1) as f32);

                    if dst.thermal_mode[i] == THERMAL_MODE_FIXED_T {
                        temp[l] = dst.thermal_power_or_temp[i];
                    } else if has_temp {
                        temp[l] = sample_f32(&self.temperature_c, fx, fy, fz);
                    }

                    if dst.cell_type[i] == CELL_SOLID {
                        continue;
                    }
                    if dst.cell_type[i] == CELL_MOVING_WALL {
                        vel[l] = dst.prescribed_vel[i];
                        continue;
                    }

                    vel[l] = if dst.cell_type[i] == CELL_INLET {
                        dst.prescribed_vel[i]
                    } else {
                        sample_vec3(&self.velocity, fx, fy, fz)
                    };
                    prs[l] = sample_f32(&self.pressure_pa, fx, fy, fz);
                    nut[l] = sample_f32(&self.eddy_viscosity, fx, fy, fz);
                    age[l] = sample_f32(&self.air_age_s, fx, fy, fz);
                    alpha[l] = sample_f32(&self.liquid_alpha, fx, fy, fz).clamp(0.0, 1.0);
                    ppm[l] = sample_f32(&self.species_ppm, fx, fy, fz);
                }
            });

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
        let first = self.avg_samples <= 1;
        let (velocity, pressure) = (&self.velocity, &self.pressure_pa);
        self.mean_velocity
            .par_iter_mut()
            .zip(self.mean_pressure_pa.par_iter_mut())
            .zip(self.vel_rms.par_iter_mut())
            .zip(self.vel_m2.par_iter_mut())
            .enumerate()
            .with_min_len(8192)
            .for_each(|(i, (((mean, mean_p), rms), m2))| {
                if grid.cell_type[i] == CELL_SOLID {
                    *mean = [0.0; 3];
                    *mean_p = 0.0;
                    *rms = 0.0;
                    *m2 = 0.0;
                    return;
                }
                let mut sum = 0.0f64;
                for (m, v) in mean.iter_mut().zip(velocity[i]) {
                    let (v, old) = (v as f64, *m as f64);
                    let new = old + (v - old) * inv_n;
                    sum += (v - old) * (v - new);
                    *m = new as f32;
                }
                let m2_new = *m2 as f64 + sum;
                *m2 = m2_new as f32;
                *rms = if first {
                    0.0
                } else {
                    (m2_new.max(0.0) * inv_3n).sqrt() as f32
                };
                let mp = *mean_p as f64;
                *mean_p = (mp + (pressure[i] as f64 - mp) * inv_n) as f32;
            });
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

/// Absorbing pressure outlet: one step of the local one-dimensional characteristic (LODI) relations.
///
/// The outgoing invariant `J⁺ = c_s ρ' + u_n` is taken from the interior neighbour. The incoming one,
/// `J⁻ = c_s ρ' - u_n`, keeps its previous value and only drifts slowly towards the prescribed
/// pressure, so sound waves leave the domain instead of being reflected, while the steady state still
/// has exactly `ρ = rho_target`. A plain pressure outlet turns every start-up transient into an
/// organ-pipe oscillation that takes thousands of steps to decay.
///
/// `side` is the sign of the outward normal along `axis`, `cells` the domain length along it.
/// States are `(ρ, u)` in lattice units; the WGSL shaders implement the same relations.
#[inline]
fn absorbing_outlet(
    axis: usize,
    side: f32,
    cells: usize,
    (rho_prev, u_prev): (f32, [f32; 3]),
    (rho_nb, u_nb): (f32, [f32; 3]),
    rho_target: f32,
    strength: f32,
) -> (f32, [f32; 3]) {
    const CS: f32 = 0.577_350_26;
    let relax = strength * CS / cells.max(1) as f32;
    let out = CS * (rho_nb - 1.0) + u_nb[axis] * side;
    let back = CS * (rho_prev - 1.0) - u_prev[axis] * side - relax * CS * (rho_prev - rho_target);
    let mut u: [f32; 3] = std::array::from_fn(|k| 0.30 * u_prev[k] + 0.70 * u_nb[k]);
    u[axis] = (0.5 * (out - back) * side).clamp(-0.18, 0.18);
    let rho = (1.0 + 0.5 * (out + back) / CS).clamp(0.85, 1.15);
    (rho, u)
}

/// Strength of the pull towards the prescribed outlet pressure (Rudy & Strikwerda's `σ`): larger
/// values settle the mean pressure faster but reflect more of the long waves.
///
/// Behind a velocity inlet the reflections are what keeps the flow from settling. Without one the
/// domain is open at every port and the flow is driven from inside (fan, buoyancy): there is no
/// trapped wave, and a stiffer outlet lets the flow rate develop faster.
pub(crate) fn outlet_relaxation(grid: &VoxelGrid) -> f32 {
    if grid.cell_type.contains(&CELL_INLET) {
        1.0
    } else {
        4.0
    }
}

pub struct CpuSolver {
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    pub sym_faces: [bool; 6],
    f_curr: Vec<[f32; Q]>,
    f_next: Vec<[f32; Q]>,
    f27_curr: Vec<[f32; Q27]>,
    f27_next: Vec<[f32; Q27]>,
    temp_prev: Vec<f32>,
    /// Back buffers swapped with `fields` every step (no per-step allocation).
    macro_next: MacroBuffers,
    transport: TransportScratch,
    /// Any volumetric force can act on plain fluid cells.
    body_force: bool,
    /// Momentum-exchange force of the last step, used when the grid has no surface patches.
    link_force_n: [f32; 3],
    outlet_strength: f32,
    pub fields: MacroFields,
    pub step_count: u64,
}

#[derive(Default)]
struct MacroBuffers {
    velocity: Vec<[f32; 3]>,
    pressure_pa: Vec<f32>,
    eddy_viscosity: Vec<f32>,
}

impl MacroBuffers {
    fn resize(&mut self, total: usize) {
        self.velocity.resize(total, [0.0; 3]);
        self.pressure_pa.resize(total, 0.0);
        self.eddy_viscosity.resize(total, 0.0);
    }
}

/// Reusable work buffers and the per-grid cell classification of the scalar transport solvers
/// (VOF, species, temperature, age of air), shared by the CPU and GPU back ends.
pub struct TransportScratch {
    cells: CellClasses,
    avx2: bool,
    a: Vec<f32>,
    b: Vec<f32>,
    next: Vec<f32>,
    faces: Vec<[f32; 3]>,
}

impl TransportScratch {
    pub fn new(grid: &VoxelGrid) -> Self {
        Self {
            cells: CellClasses::new(grid),
            avx2: detect_avx2(),
            a: Vec::new(),
            b: Vec::new(),
            next: Vec::new(),
            faces: Vec::new(),
        }
    }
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

        let inv_vs = 1.0 / scaling.vel_scale;
        for i in 0..total {
            if scaling.thermal_enabled && grid.thermal_mode[i] == THERMAL_MODE_FIXED_T {
                temperature_c[i] = grid.thermal_power_or_temp[i];
            }
            velocity[i] = match grid.cell_type[i] {
                CELL_INLET => grid.prescribed_vel[i].map(|v| v * ramp0),
                CELL_MOVING_WALL => grid.prescribed_vel[i],
                _ => [0.0; 3],
            };
        }
        let u_lb = |i: usize| velocity[i].map(|v| (v * inv_vs).clamp(-0.18, 0.18));
        let init19 = |(i, f): (usize, &mut [f32; Q])| {
            let u = u_lb(i);
            *f = std::array::from_fn(|k| feq(k, 1.0, u));
        };
        let init27 = |(i, f): (usize, &mut [f32; Q27])| {
            let u = u_lb(i);
            *f = std::array::from_fn(|k| feq27(k, 1.0, u));
        };
        f_curr.par_iter_mut().enumerate().with_min_len(4096).for_each(init19);
        f27_curr.par_iter_mut().enumerate().with_min_len(4096).for_each(init27);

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
        let body_force = scaling.multiphase_vof
            || scaling.thermal_enabled
            || grid.mrf_omega.iter().any(|om| om != &[0.0; 3]);

        Self {
            f_next: f_curr.clone(),
            f_curr,
            f27_next: f27_curr.clone(),
            f27_curr,
            temp_prev,
            macro_next: MacroBuffers::default(),
            transport: TransportScratch::new(&grid),
            outlet_strength: outlet_relaxation(&grid),
            body_force,
            link_force_n: [0.0; 3],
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

        let (grid, sc, src) = (&self.grid, &self.scaling, &fields);
        // Density, lattice velocity and non-equilibrium stress of one cell
        let moments = |i: usize| -> (f32, [f32; 3], [f32; 6]) {
            let slice = nx * ny;
            let (iz, rem) = (i / slice, i % slice);
            let (iy, ix) = (rem / nx, rem % nx);
            let u_lb = src.velocity[i].map(|v| (v * inv_vs).clamp(-0.18, 0.18));
            let rho_lb = (1.0 + src.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
            let nut_lb = (src.eddy_viscosity[i] / nu_scale.max(1e-9)).clamp(0.0, 0.25);
            let tau_eff = sc.tau0 + 3.0 * nut_lb;
            // Physical strain rate -> lattice strain rate S_lb = S_phys * dt
            let s_p = compute_strain_rate_phys(&src.velocity, grid, ix, iy, iz);
            let pref = -2.0 * (1.0 / 3.0) * rho_lb * tau_eff * sc.dt;
            (rho_lb, u_lb, s_p.map(|s| pref * s))
        };
        let f_neq = |w: f32, c: [f32; 3], p: &[f32; 6]| {
            let [cx, cy, cz] = c;
            4.5 * w
                * ((cx * cx - 1.0 / 3.0) * p[0]
                    + (cy * cy - 1.0 / 3.0) * p[1]
                    + (cz * cz - 1.0 / 3.0) * p[2]
                    + 2.0 * (cx * cy * p[3] + cx * cz * p[4] + cy * cz * p[5]))
        };
        if use_q27 {
            self.f27_curr
                .par_iter_mut()
                .enumerate()
                .with_min_len(1024)
                .for_each(|(i, f)| {
                    let (rho, u, p) = moments(i);
                    *f = std::array::from_fn(|k| {
                        let c = D3Q27_C[k].map(|c| c as f32);
                        (feq27(k, rho, u) + f_neq(D3Q27_W[k], c, &p)).max(0.0)
                    });
                });
            self.f27_next.copy_from_slice(&self.f27_curr);
        } else {
            self.f_curr
                .par_iter_mut()
                .enumerate()
                .with_min_len(1024)
                .for_each(|(i, f)| {
                    let (rho, u, p) = moments(i);
                    *f = std::array::from_fn(|k| {
                        let c = [CX[k] as f32, CY[k] as f32, CZ[k] as f32];
                        (feq(k, rho, u) + f_neq(WEIGHTS[k], c, &p)).max(0.0)
                    });
                });
            self.f_next.copy_from_slice(&self.f_curr);
        }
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
            let (grid, sc, tr) = (&self.grid, &self.scaling, &mut self.transport);
            if sc.multiphase_vof {
                step_vof_field(grid, sc, &mut self.fields, tr, 2);
            }
            if sc.species_enabled {
                step_species_field(grid, sc, &mut self.fields, tr, 2);
            }
            if sc.thermal_enabled {
                step_temperature_field_with_prev(
                    grid,
                    sc,
                    &mut self.fields,
                    Some(&mut self.temp_prev),
                    tr,
                    6,
                );
            }
            relax_air_age(grid, sc, &mut self.fields, tr, 0.80, 1);
            self.fields.sim_time_s += self.scaling.dt;
            self.step_count += 1;
        }
        // Only the state after the last step is observable, so the surface quadrature runs once.
        self.fields.aero_force_n = integrate_aero_surface_forces(
            &self.grid,
            &self.scaling,
            &self.fields.velocity,
            &self.fields.pressure_pa,
        )
        .unwrap_or(self.link_force_n);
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
        // Pull-streaming of one cell that touches a wall, a thin plate or the domain boundary:
        // returns the incoming populations, the momentum exchanged with parts [N] and whether a
        // wall was met.
        let stream_cell = |idx: usize, ix: usize, iy: usize, iz: usize| {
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
            (f_in, f_aero, touched_solid)
        };

        let boundary_cell = |idx: usize,
                             f_out: &mut [f32; Q],
                             v_out: &mut [f32; 3],
                             p_out: &mut f32,
                             nut_out: &mut f32|
         -> (f64, f64, [f64; 3]) {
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

            let (mut f_in, f_aero, touched_solid) = stream_cell(idx, ix, iy, iz);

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
            {
                let p_target = grid.outlet_gauge_pa[idx];
                let rho_target = (1.0 + p_target / p_scale.max(1e-6)).clamp(0.88, 1.12);
                let mut u_nb = [0.0f32; 3];
                let mut interior_nb: Option<(usize, usize, f32)> = None;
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
                            let axis = if ox != 0 { 0 } else { 1 + usize::from(oz != 0) };
                            interior_nb = Some((nb, axis, -((ox + oy + oz) as f32)));
                            break;
                        }
                    }
                }

                let (rho_out, u_out_lb) = match interior_nb {
                    Some((nb, axis, side)) if sc.non_reflecting_outlet => absorbing_outlet(
                        axis,
                        side,
                        grid.dims[axis],
                        (
                            1.0 + self.fields.pressure_pa[idx] / p_scale.max(1e-6),
                            old_vel[idx].map(|v| (v * inv_vs).clamp(-0.18, 0.18)),
                        ),
                        (f_curr[nb].iter().sum::<f32>(), u_nb),
                        rho_target,
                        self.outlet_strength,
                    ),
                    _ => (rho_target, u_nb),
                };

                if let Some((nb, _, _)) = interior_nb {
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
                        f_out[k] = (feq(k, rho_out, u_out_lb) + 0.85 * f_reg1).max(0.0);
                    }
                } else {
                    for k in 0..Q {
                        f_out[k] = feq(k, rho_out, u_out_lb);
                    }
                }
                *v_out = [
                    u_out_lb[0] * sc.vel_scale,
                    u_out_lb[1] * sc.vel_scale,
                    u_out_lb[2] * sc.vel_scale,
                ];
                *p_out = (rho_out - 1.0) * p_scale;
                *nut_out = 0.0;
                (0.0, 0.0, f_aero)
            }
        };

        let ctx = FlowCtx {
            grid,
            sc,
            f_curr,
            old_vel,
            alpha: alpha_field,
            temp: temp_field,
            inv_vs,
            accel_to_lb,
            p_scale,
            nu_scale,
            tau_floor: 0.500_4,
            body_force: self.body_force,
            wall_func_on,
        };
        let offsets = stream_offsets19(grid);
        let (flags, avx2) = (&self.transport.cells.flags, self.transport.avx2);
        let total = nx * ny * nz;
        let mut next = std::mem::take(&mut self.macro_next);
        next.resize(total);

        // One job per x-row; row sums are folded in grid order, so the residual does not depend on
        // how rayon happened to split the work.
        let rows: Vec<(f64, f64, [f64; 3])> = self
            .f_next
            .par_chunks_mut(nx)
            .zip(next.velocity.par_chunks_mut(nx))
            .zip(next.pressure_pa.par_chunks_mut(nx))
            .zip(next.eddy_viscosity.par_chunks_mut(nx))
            .enumerate()
            .with_min_len(8)
            .map_init(FlowScratch::<Q>::new, |scratch, (row, (((f, v), p), nut))| {
                let base = row * nx;
                let (iz, iy) = (row / ny, row % ny);
                let flags = &flags[base..base + nx];
                let mut acc = (0.0f64, 0.0f64, [0.0f64; 3]);
                let mut ix = 0;
                while ix < nx {
                    let (collides, end) = next_run(flags, COLLIDE, ix);
                    if collides {
                        scratch.begin();
                        let mut i = ix;
                        while i < end {
                            let (is_bulk, stop) = next_run(&flags[..end], BULK, i);
                            if is_bulk {
                                scratch.stream_bulk(&ctx, &offsets, i - ix, base + i, stop - i);
                            } else {
                                for x in i..stop {
                                    let idx = base + x;
                                    let (f_in, f_aero, touched) = stream_cell(idx, x, iy, iz);
                                    let ct = grid.cell_type[idx];
                                    scratch.set_cell(&ctx, x - ix, [x, iy, iz], ct, &f_in, touched);
                                    for a in 0..3 {
                                        acc.2[a] += f_aero[a];
                                    }
                                }
                            }
                            i = stop;
                        }
                        let r = ix..end;
                        let (dv2, v2) = flow19_block(
                            avx2,
                            &ctx,
                            scratch,
                            base + ix,
                            &mut f[r.clone()],
                            &mut v[r.clone()],
                            &mut p[r.clone()],
                            &mut nut[r],
                        );
                        acc.0 += dv2;
                        acc.1 += v2;
                    } else {
                        for i in ix..end {
                            let c =
                                boundary_cell(base + i, &mut f[i], &mut v[i], &mut p[i], &mut nut[i]);
                            for a in 0..3 {
                                acc.2[a] += c.2[a];
                            }
                        }
                    }
                    ix = end;
                }
                acc
            })
            .collect();

        std::mem::swap(&mut self.f_curr, &mut self.f_next);
        std::mem::swap(&mut self.fields.velocity, &mut next.velocity);
        std::mem::swap(&mut self.fields.pressure_pa, &mut next.pressure_pa);
        std::mem::swap(&mut self.fields.eddy_viscosity, &mut next.eddy_viscosity);
        self.macro_next = next;

        let mut stats = (0.0f64, 0.0f64, [0.0f64; 3]);
        for r in rows {
            stats.0 += r.0;
            stats.1 += r.1;
            for a in 0..3 {
                stats.2[a] += r.2[a];
            }
        }
        self.link_force_n = [stats.2[0] as f32, stats.2[1] as f32, stats.2[2] as f32];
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
        // Pull-streaming of one cell that touches a wall, a thin plate or the domain boundary:
        // returns the incoming populations, the momentum exchanged with parts [N] and whether a
        // wall was met.
        let stream_cell = |idx: usize, ix: usize, iy: usize, iz: usize| {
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
            (f_in, f_aero, touched_solid)
        };

        let boundary_cell = |idx: usize,
                             f_out: &mut [f32; Q27],
                             v_out: &mut [f32; 3],
                             p_out: &mut f32,
                             nut_out: &mut f32|
         -> (f64, f64, [f64; 3]) {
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

            let (mut f_in, f_aero, touched_solid) = stream_cell(idx, ix, iy, iz);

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
            {
                let p_target = grid.outlet_gauge_pa[idx];
                let rho_target = (1.0 + p_target / p_scale.max(1e-6)).clamp(0.88, 1.12);
                let mut u_nb = [0.0f32; 3];
                let mut interior_nb: Option<(usize, usize, f32)> = None;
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
                            let axis = if ox != 0 { 0 } else { 1 + usize::from(oz != 0) };
                            interior_nb = Some((nb, axis, -((ox + oy + oz) as f32)));
                            break;
                        }
                    }
                }
                let (rho_out, u_out_lb) = match interior_nb {
                    Some((nb, axis, side)) if sc.non_reflecting_outlet => absorbing_outlet(
                        axis,
                        side,
                        grid.dims[axis],
                        (
                            1.0 + self.fields.pressure_pa[idx] / p_scale.max(1e-6),
                            old_vel[idx].map(|v| (v * inv_vs).clamp(-0.18, 0.18)),
                        ),
                        (f_curr[nb].iter().sum::<f32>(), u_nb),
                        rho_target,
                        self.outlet_strength,
                    ),
                    _ => (rho_target, u_nb),
                };

                if let Some((nb, _, _)) = interior_nb {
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
                        f_out[k] = (feq27(k, rho_out, u_out_lb) + 0.85 * f_reg1).max(0.0);
                    }
                } else {
                    for k in 0..Q27 {
                        f_out[k] = feq27(k, rho_out, u_out_lb);
                    }
                }
                *v_out = [
                    u_out_lb[0] * sc.vel_scale,
                    u_out_lb[1] * sc.vel_scale,
                    u_out_lb[2] * sc.vel_scale,
                ];
                *p_out = (rho_out - 1.0) * p_scale;
                *nut_out = 0.0;
                (0.0, 0.0, f_aero)
            }
        };

        let ctx = FlowCtx {
            grid,
            sc,
            f_curr,
            old_vel,
            alpha: alpha_field,
            temp: temp_field,
            inv_vs,
            accel_to_lb,
            p_scale,
            nu_scale,
            tau_floor: 0.500_000_5,
            body_force: self.body_force,
            wall_func_on,
        };
        let offsets = stream_offsets27(grid);
        let (flags, avx2) = (&self.transport.cells.flags, self.transport.avx2);
        let total = nx * ny * nz;
        let mut next = std::mem::take(&mut self.macro_next);
        next.resize(total);

        // One job per x-row; row sums are folded in grid order, so the residual does not depend on
        // how rayon happened to split the work.
        let rows: Vec<(f64, f64, [f64; 3])> = self
            .f27_next
            .par_chunks_mut(nx)
            .zip(next.velocity.par_chunks_mut(nx))
            .zip(next.pressure_pa.par_chunks_mut(nx))
            .zip(next.eddy_viscosity.par_chunks_mut(nx))
            .enumerate()
            .with_min_len(8)
            .map_init(FlowScratch::<Q27>::new, |scratch, (row, (((f, v), p), nut))| {
                let base = row * nx;
                let (iz, iy) = (row / ny, row % ny);
                let flags = &flags[base..base + nx];
                let mut acc = (0.0f64, 0.0f64, [0.0f64; 3]);
                let mut ix = 0;
                while ix < nx {
                    let (collides, end) = next_run(flags, COLLIDE, ix);
                    if collides {
                        scratch.begin();
                        let mut i = ix;
                        while i < end {
                            let (is_bulk, stop) = next_run(&flags[..end], BULK, i);
                            if is_bulk {
                                scratch.stream_bulk(&ctx, &offsets, i - ix, base + i, stop - i);
                            } else {
                                for x in i..stop {
                                    let idx = base + x;
                                    let (f_in, f_aero, touched) = stream_cell(idx, x, iy, iz);
                                    let ct = grid.cell_type[idx];
                                    scratch.set_cell(&ctx, x - ix, [x, iy, iz], ct, &f_in, touched);
                                    for a in 0..3 {
                                        acc.2[a] += f_aero[a];
                                    }
                                }
                            }
                            i = stop;
                        }
                        let r = ix..end;
                        let (dv2, v2) = flow27_block(
                            avx2,
                            &ctx,
                            scratch,
                            base + ix,
                            &mut f[r.clone()],
                            &mut v[r.clone()],
                            &mut p[r.clone()],
                            &mut nut[r],
                        );
                        acc.0 += dv2;
                        acc.1 += v2;
                    } else {
                        for i in ix..end {
                            let c =
                                boundary_cell(base + i, &mut f[i], &mut v[i], &mut p[i], &mut nut[i]);
                            for a in 0..3 {
                                acc.2[a] += c.2[a];
                            }
                        }
                    }
                    ix = end;
                }
                acc
            })
            .collect();

        std::mem::swap(&mut self.f27_curr, &mut self.f27_next);
        std::mem::swap(&mut self.fields.velocity, &mut next.velocity);
        std::mem::swap(&mut self.fields.pressure_pa, &mut next.pressure_pa);
        std::mem::swap(&mut self.fields.eddy_viscosity, &mut next.eddy_viscosity);
        self.macro_next = next;

        let mut stats = (0.0f64, 0.0f64, [0.0f64; 3]);
        for r in rows {
            stats.0 += r.0;
            stats.1 += r.1;
            for a in 0..3 {
                stats.2[a] += r.2[a];
            }
        }
        self.link_force_n = [stats.2[0] as f32, stats.2[1] as f32, stats.2[2] as f32];
        if stats.1 > 1e-18 {
            (stats.0 / stats.1).sqrt() as f32
        } else {
            0.0
        }
    }
}

/// Updates a scalar field in place of `out`: `block(base, out)` handles runs of cells carrying
/// `mask`, `cell(idx, out)` everything else. One rayon job per group of x-rows.
fn sweep_rows(
    out: &mut [f32],
    nx: usize,
    flags: &[u8],
    mask: u8,
    block: impl Fn(usize, &mut [f32]) + Sync,
    cell: impl Fn(usize, &mut f32) + Sync,
) {
    out.par_chunks_mut(nx)
        .enumerate()
        .with_min_len(8)
        .for_each(|(row, out)| {
            let base = row * nx;
            let flags = &flags[base..base + nx];
            let mut ix = 0;
            while ix < nx {
                let (hit, end) = next_run(flags, mask, ix);
                if hit {
                    block(base + ix, &mut out[ix..end]);
                } else {
                    for (i, o) in out[ix..end].iter_mut().enumerate() {
                        cell(base + ix + i, o);
                    }
                }
                ix = end;
            }
        });
}

/// Passive scalar Mean Age of Air `div(u * tau) = div(D_eff * grad(tau)) + 1` (fresh inlets = 0 s).
/// Shared by the CPU solver (one sweep per step) and the GPU solver (a few sweeps per read-back).
pub(crate) fn relax_air_age(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    scratch: &mut TransportScratch,
    relax: f32,
    sweeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let mut next = std::mem::take(&mut scratch.next);
    next.resize(nx * ny * nz, 0.0);
    for _ in 0..sweeps {
        let ctx = AgeCtx {
            geo: TransportCtx {
                vel: &fields.velocity,
                open: &scratch.cells.open,
                nx,
                slice: nx * ny,
            },
            nut: &fields.eddy_viscosity,
            age: &fields.air_age_s,
            dx: scaling.dx,
            nu0: scaling.nu_phys,
            relax,
        };
        sweep_rows(
            &mut next,
            nx,
            &scratch.cells.flags,
            TRANSPORT,
            |base, out| age_block(scratch.avx2, &ctx, base, out),
            |_, wall_or_inlet| *wall_or_inlet = 0.0,
        );
        std::mem::swap(&mut fields.air_age_s, &mut next);
    }
    scratch.next = next;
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
pub(crate) fn compute_cell_body_force_lb(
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
    scratch: &mut TransportScratch,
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

    let face_transfer =
        |vel: &[[f32; 3]],
         alpha: &[f32],
         a: usize,
         b: usize,
         axis: usize,
         stride: usize,
         coord_a: usize,
         n_ax: usize|
         -> f32 {
            let u_n = 0.5 * (vel[a][axis] + vel[b][axis]);
            let co = (u_n * dt_over_dx).clamp(-0.45, 0.45);
            // Signed volume fraction crossing the face: positive when cell `a` is the donor
            let sign = if co >= 0.0 { 1.0f32 } else { -1.0f32 };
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
                return 0.0;
            }
            let a_d = alpha[donor].clamp(0.0, 1.0);
            if a_d <= 1e-4 || a_d >= 1.0 - 1e-4 {
                return sign * (c_abs * a_d);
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
            sign * flux
        };

    let TransportScratch {
        a: lam_out,
        b: lam_in,
        next,
        faces,
        ..
    } = scratch;
    lam_out.resize(total, 1.0);
    lam_in.resize(total, 1.0);
    next.resize(total, 0.0);
    faces.resize(total, [0.0; 3]);

    // Fluxes entering through the three lower faces of `c`, then leaving through its three upper
    // faces (each signed along its axis, zero across walls).
    let cell_faces = |faces: &[[f32; 3]], c: usize| -> [(usize, f32); 6] {
        let (iz, rem) = (c / slice, c % slice);
        let (iy, ix) = (rem / nx, rem % nx);
        let own = faces[c];
        let low = |inside: bool, stride: usize, axis: usize| {
            if inside {
                (c - stride, faces[c - stride][axis])
            } else {
                (c, 0.0)
            }
        };
        let up = |stride: usize, axis: usize| ((c + stride).min(total - 1), -own[axis]);
        [
            low(iz > 0, slice, 2),
            low(iy > 0, nx, 1),
            low(ix > 0, 1, 0),
            up(1, 0),
            up(nx, 1),
            up(slice, 2),
        ]
    };

    for _ in 0..steps {
        // 1. Every face flux exactly once
        let (alpha, vel) = (&fields.liquid_alpha, &fields.velocity);
        faces
            .par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .for_each(|(a, out)| {
                *out = [0.0; 3];
                if grid.cell_type[a] == CELL_SOLID {
                    return;
                }
                let (iz, rem) = (a / slice, a % slice);
                let (iy, ix) = (rem / nx, rem % nx);
                for (axis, (coord, n_ax, stride)) in
                    [(ix, nx, 1), (iy, ny, nx), (iz, nz, slice)].into_iter().enumerate()
                {
                    if coord + 1 < n_ax
                        && grid.cell_type[a + stride] != CELL_SOLID
                        && (grid.cut_links[a] & (1u32 << (2 * axis + 1))) == 0
                    {
                        out[axis] =
                            face_transfer(vel, alpha, a, a + stride, axis, stride, coord, n_ax);
                    }
                }
            });
        let faces = &*faces;

        // 2. MULES limiters: no cell may lose more than it holds or fill beyond 1
        lam_out
            .par_iter_mut()
            .zip(lam_in.par_iter_mut())
            .enumerate()
            .with_min_len(2048)
            .for_each(|(c, (l_out, l_in))| {
                let (mut out_sum, mut in_sum) = (0.0f32, 0.0f32);
                for (_, df) in cell_faces(faces, c) {
                    if df > 0.0 {
                        in_sum += df;
                    } else {
                        out_sum += -df;
                    }
                }
                let a = alpha[c].clamp(0.0, 1.0);
                *l_out = if out_sum > 1e-12 { (a / out_sum).min(1.0) } else { 1.0 };
                *l_in = if in_sum > 1e-12 { ((1.0 - a) / in_sum).min(1.0) } else { 1.0 };
            });
        let (lam_out, lam_in) = (&*lam_out, &*lam_in);

        // 3. Conservative update: both cells of a face apply the identical limited flux
        next.par_iter_mut()
            .enumerate()
            .with_min_len(2048)
            .for_each(|(c, out)| {
                if grid.cell_type[c] == CELL_SOLID {
                    *out = 0.0;
                    return;
                }
                let mut a = alpha[c];
                for (nb, df) in cell_faces(faces, c) {
                    if df > 0.0 {
                        a += df * lam_out[nb].min(lam_in[c]);
                    } else if df < 0.0 {
                        a -= -df * lam_out[c].min(lam_in[nb]);
                    }
                }
                *out = a.clamp(0.0, 1.0);
            });
        std::mem::swap(&mut fields.liquid_alpha, next);
    }
}

/// 2nd-Order Van Leer TVD Deferred-Correction + Patankar Finite-Volume 3D passive scalar species / CO₂ solver
/// (`Sc_t = 0.7`, fresh-air Dirichlet inlets, volumetric sources).
pub fn step_species_field(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    scratch: &mut TransportScratch,
    sweeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let total = nx * ny * nz;
    if total == 0 || fields.species_ppm.len() != total {
        return;
    }
    let c_amb = scaling.species_ambient_ppm;
    let mut next = std::mem::take(&mut scratch.next);
    next.resize(total, 0.0);
    for _ in 0..sweeps.max(1) {
        let ctx = SpeciesCtx {
            geo: TransportCtx {
                vel: &fields.velocity,
                open: &scratch.cells.open,
                nx,
                slice: nx * ny,
            },
            nut: &fields.eddy_viscosity,
            conc: &fields.species_ppm,
            source: &grid.species_source_ppm_s,
            dx: scaling.dx,
            d0: scaling.species_diffusivity,
            relax: 0.85,
        };
        sweep_rows(
            &mut next,
            nx,
            &scratch.cells.flags,
            TRANSPORT,
            |base, out| species_block(scratch.avx2, &ctx, base, out),
            |_, wall_or_inlet| *wall_or_inlet = c_amb,
        );
        std::mem::swap(&mut fields.species_ppm, &mut next);
    }
    scratch.next = next;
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
    let mut scratch = TransportScratch::new(grid);
    step_temperature_field_with_prev(grid, scaling, fields, None, &mut scratch, substeps);
}

pub fn step_temperature_field_with_prev(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    temp_prev_opt: Option<&mut Vec<f32>>,
    scratch: &mut TransportScratch,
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

    let mut diffusivity = std::mem::take(&mut scratch.b);
    diffusivity.resize(total, 0.0);

    for sub in 0..steps {
        let vel = &fields.velocity;
        let nut = &fields.eddy_viscosity;
        let t_curr = &fields.temperature_c;

        // Molecular + turbulent diffusivity once per cell instead of once per face; it only changes
        // between sub-steps when the conductivity follows the temperature.
        if sub == 0 || scaling.temp_dependent_fluid {
            diffusivity
                .par_iter_mut()
                .enumerate()
                .with_min_len(2048)
                .for_each(|(i, d)| {
                    let k_mult = if scaling.temp_dependent_fluid {
                        fluid_thermal_cond_temp_multiplier(scaling.rho_phys, t_curr[i], t_amb)
                    } else {
                        1.0
                    };
                    *d = (scaling.k_fluid * k_mult / rho_cp) + nut[i].max(0.0) / 0.85;
                });
        }
        let diffusivity = &diffusivity;
        let ctx = ThermalCtx {
            geo: TransportCtx {
                vel,
                open: &scratch.cells.open,
                nx,
                slice,
            },
            temp: t_curr,
            diffusivity,
            dt_over_dx,
            dt_over_dx2,
            t_lo,
            t_hi,
        };

        let update_cell = |idx: usize, t_out: &mut f32| {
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
            let alpha_p = diffusivity[idx];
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
                let alpha_nb = diffusivity[nb];
                let fo = (0.5 * (alpha_p + alpha_nb) * dt_over_dx2).clamp(0.0, 0.12);
                delta_t += fo * (t_nb - tc);
            }

            *t_out = (tc + delta_t).clamp(t_lo, t_hi);
        };
        sweep_rows(
            next,
            nx,
            &scratch.cells.flags,
            THERMAL,
            |base, out| thermal_block(scratch.avx2, &ctx, base, out),
            update_cell,
        );

        std::mem::swap(&mut fields.temperature_c, next);
    }
    scratch.b = diffusivity;
}
