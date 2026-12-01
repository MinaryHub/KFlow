//! Multi-threaded CPU 3D solver:
//! - Fluid Momentum: D3Q19 Regularized LBM + Smagorinsky SGS LES + Guo Buoyancy/Porous Forcing
//! - Thermal Energy: Patankar Power-Law Finite-Volume Conjugate Heat Transfer (CHT) with
//!   Harmonic Interface Conductivity & Prandtl-Pohlhausen Wall Boundary-Layer Law
//! - Ventilation Scalar: Advection-Diffusion Mean Age of Air (`tau_age` [s])

use kflow_model::{FaceBoundary, Project, TurbulenceModel};
use rayon::prelude::*;

use crate::voxel::{VoxelGrid, CELL_FLUID, CELL_INLET, CELL_OUTLET, CELL_POROUS, CELL_SOLID};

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

#[derive(Clone, Debug)]
pub struct LatticeScaling {
    pub dx: f32,
    pub dt: f32,
    pub vel_scale: f32, // u_phys = u_lb * vel_scale (where vel_scale = dx / dt)
    pub tau0: f32,
    pub nu_lb: f32,
    pub cs_les: f32,
    pub rho_phys: f32,
    pub cp_phys: f32,
    pub nu_phys: f32,
    pub k_fluid_phys: f32,
    pub prandtl: f32,
    pub prandtl_turb: f32,
    pub beta: f32,
    pub ambient_temp_c: f32,
    pub gravity_phys: [f32; 3],
    pub buoyancy_enabled: bool,
    /// Enable convective boundary-layer wall enhancement when `Re_dx > 2`.
    pub wall_bl_enhancement: bool,
}

impl LatticeScaling {
    pub fn from_project(project: &Project, grid: &VoxelGrid) -> Self {
        let fluid = project.domain.fluid();
        let dx = grid.dx;

        // Estimate characteristic physical velocity from inlets/fans or natural-convection plume.
        let mut u_max_inlet = 0.0f32;
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            if ct == CELL_INLET {
                let v = grid.prescribed_vel[i];
                let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                u_max_inlet = u_max_inlet.max(sp);
            }
        }

        let size = project.domain.size();
        let char_len = size[0].max(size[1]).max(size[2]).max(1e-3);
        let u_char = if u_max_inlet > 1e-3 {
            u_max_inlet
        } else if project.domain.buoyancy_enabled {
            let g_mag = (project.domain.gravity[0].powi(2)
                + project.domain.gravity[1].powi(2)
                + project.domain.gravity[2].powi(2))
            .sqrt()
            .max(0.1);
            // Plume velocity estimate `0.5 * sqrt(g * beta * dT * H)` with dT ~ 25 K.
            (0.5 * (g_mag * fluid.thermal_expansion * 25.0 * char_len).sqrt()).clamp(0.08, 2.5)
        } else {
            1.0
        };

        // Keep lattice Mach number safely incompressible (`u_lb_char = 0.065` => Ma = 0.11).
        let target_u_lb = 0.065f32;
        let vel_scale = (u_char / target_u_lb).max(fluid.kinematic_viscosity / (dx * 0.14));
        let dt = dx / vel_scale;
        let nu_lb = fluid.kinematic_viscosity * dt / (dx * dx);
        // Baseline relaxation time clamped to `[0.508, 1.4]` — Regularized LBM + LES keeps `0.508` rock-solid!
        let tau0 = (0.5 + 3.0 * nu_lb).clamp(0.508, 1.45);

        let cs_les = match project.domain.turbulence {
            TurbulenceModel::SmagorinskyLes => project.domain.smagorinsky_cs.clamp(0.05, 0.25),
            TurbulenceModel::Laminar => 0.0,
        };

        Self {
            dx,
            dt,
            vel_scale,
            tau0,
            nu_lb,
            cs_les,
            rho_phys: fluid.density,
            cp_phys: fluid.specific_heat,
            nu_phys: fluid.kinematic_viscosity,
            k_fluid_phys: fluid.thermal_conductivity,
            prandtl: fluid.prandtl(),
            prandtl_turb: project.domain.turbulent_prandtl.max(0.4),
            beta: fluid.thermal_expansion,
            ambient_temp_c: project.domain.ambient_temp_c,
            gravity_phys: project.domain.gravity,
            buoyancy_enabled: project.domain.buoyancy_enabled,
            wall_bl_enhancement: true,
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
    /// Temperature [°C] (defined in both fluid and CHT solid cells!)
    pub temperature_c: Vec<f32>,
    /// Subgrid turbulent eddy kinematic viscosity `nu_t` [m²/s]
    pub eddy_viscosity: Vec<f32>,
    /// Mean age of air `tau_age` [s]
    pub air_age_s: Vec<f32>,
    /// Integrated aerodynamic force `[Fx, Fy, Fz]` [N] on interior solid parts
    pub aero_force_n: [f32; 3],
}

pub struct CpuSolver {
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    pub sym_faces: [bool; 6],
    f_curr: Vec<[f32; Q]>,
    f_next: Vec<[f32; Q]>,
    temp_next: Vec<f32>,
    age_next: Vec<f32>,
    pub fields: MacroFields,
    pub step_count: u64,
}

impl CpuSolver {
    pub fn new(project: &Project, grid: VoxelGrid) -> Self {
        let scaling = LatticeScaling::from_project(project, &grid);
        let [nx, ny, nz] = grid.dims;
        let total = nx * ny * nz;
        let t_amb = project.domain.ambient_temp_c;

        let mut f_curr = vec![[0.0f32; Q]; total];
        let mut velocity = vec![[0.0f32; 3]; total];
        let mut temperature_c = vec![t_amb; total];

        for i in 0..total {
            if grid.fixed_temp_mask[i] != 0 {
                temperature_c[i] = grid.prescribed_temp_c[i];
            }
            let u_phys = if grid.cell_type[i] == CELL_INLET {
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

        Self {
            f_next: f_curr.clone(),
            f_curr,
            temp_next: temperature_c.clone(),
            age_next: vec![0.0; total],
            fields: MacroFields {
                dims: grid.dims,
                origin: grid.origin,
                dx: grid.dx,
                velocity,
                pressure_pa: vec![0.0; total],
                temperature_c,
                eddy_viscosity: vec![0.0; total],
                air_age_s: vec![0.0; total],
                aero_force_n: [0.0; 3],
            },
            grid,
            scaling,
            sym_faces,
            step_count: 0,
        }
    }

    pub fn set_wall_bl_enhancement(&mut self, enabled: bool) {
        self.scaling.wall_bl_enhancement = enabled;
    }

    /// Advances `n_steps` of coupled D3Q19 fluid LBM + CHT energy + air-age, returning
    /// `(velocity_l2_residual, thermal_max_delta_c)`.
    pub fn step_n(&mut self, n_steps: usize, thermal_substeps: usize) -> (f32, f32) {
        let mut vel_res = 0.0f32;
        let mut th_res = 0.0f32;
        let t_iters = thermal_substeps.max(2);
        for _ in 0..n_steps.max(1) {
            vel_res = self.step_fluid_once();
            for _ in 0..t_iters {
                th_res = self.step_thermal_once(0.85);
            }
            self.step_air_age_once(0.80);
            self.step_count += 1;
        }
        (vel_res, th_res)
    }

    fn step_fluid_once(&mut self) -> f32 {
        let [nx, ny, nz] = self.grid.dims;
        let slice = nx * ny;
        let sc = &self.scaling;
        let inv_vs = 1.0 / sc.vel_scale;
        // Conversion from physical acceleration [m/s²] to lattice force `a_lb = a_phys * dt² / dx`
        let accel_to_lb = (sc.dt * sc.dt) / sc.dx;
        // Pressure scale: `p_phys = (rho_lb - 1.0) * c_s² * rho_phys * vel_scale²`
        let p_scale = (1.0 / 3.0) * sc.rho_phys * sc.vel_scale * sc.vel_scale;
        let nu_scale = sc.dx * sc.vel_scale;
        let force_link_scale = sc.rho_phys * sc.dx * sc.dx * sc.vel_scale * sc.vel_scale;

        let f_curr = &self.f_curr;
        let grid = &self.grid;
        let temp_c = &self.fields.temperature_c;
        let sym = self.sym_faces;

        // Pull-streaming + Regularized Collision + Guo Forcing + Momentum Exchange in parallel!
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
                if ct == CELL_SOLID {
                    *v_out = [0.0; 3];
                    *p_out = 0.0;
                    *nut_out = 0.0;
                    for k in 0..Q {
                        f_out[k] = WEIGHTS[k];
                    }
                    return (0.0, 0.0, [0.0; 3]);
                }

                // 1. Pull-stream from neighbors (with half-way bounce-back on solids & specular on symmetry)
                let mut f_in = [0.0f32; Q];
                let mut f_aero = [0.0f64; 3];

                for k in 0..Q {
                    let sx = ix as i32 - CX[k];
                    let sy = iy as i32 - CY[k];
                    let sz = iz as i32 - CZ[k];

                    let flip_x = (sx < 0 && sym[0]) || (sx >= nx as i32 && sym[1]);
                    let flip_y = (sy < 0 && sym[2]) || (sy >= ny as i32 && sym[3]);
                    let flip_z = (sz < 0 && sym[4]) || (sz >= nz as i32 && sym[5]);

                    if sx < 0 || sx >= nx as i32 || sy < 0 || sy >= ny as i32 || sz < 0 || sz >= nz as i32 {
                        if flip_x || flip_y || flip_z {
                            let sx_c = sx.clamp(0, nx as i32 - 1) as usize;
                            let sy_c = sy.clamp(0, ny as i32 - 1) as usize;
                            let sz_c = sz.clamp(0, nz as i32 - 1) as usize;
                            let rk = reflect_dir(k, flip_x, flip_y, flip_z);
                            f_in[k] = f_curr[(sz_c * ny + sy_c) * nx + sx_c][rk];
                        } else {
                            f_in[k] = f_curr[idx][OPP[k]];
                        }
                    } else {
                        let nb = (sz as usize * ny + sy as usize) * nx + sx as usize;
                        if grid.cell_type[nb] == CELL_SOLID {
                            // Half-way bounce-back from stationary solid wall
                            let bounced = f_curr[idx][OPP[k]];
                            f_in[k] = bounced;
                            // Momentum-exchange force on interior CAD/scene parts (exclude outer domain walls)
                            if grid.part_index[nb] != u16::MAX {
                                // Outgoing direction toward solid is `OPP[k]`; momentum imparted to solid is `2 * f_out_prev * c_opp`
                                let opp = OPP[k];
                                let impulse = (2.0 * bounced * force_link_scale) as f64;
                                f_aero[0] += impulse * (CX[opp] as f64);
                                f_aero[1] += impulse * (CY[opp] as f64);
                                f_aero[2] += impulse * (CZ[opp] as f64);
                            }
                        } else {
                            f_in[k] = f_curr[nb][k];
                        }
                    }
                }

                // 2. Boundary cells: prescribed Velocity Inlet or non-reflecting Pressure Outlet
                if ct == CELL_INLET {
                    let vp = grid.prescribed_vel[idx];
                    let u_lb = [
                        (vp[0] * inv_vs).clamp(-0.18, 0.18),
                        (vp[1] * inv_vs).clamp(-0.18, 0.18),
                        (vp[2] * inv_vs).clamp(-0.18, 0.18),
                    ];
                    // Extrapolate acoustic density fluctuation from fluid neighbor for smooth pressure wave absorption
                    let mut rho = 1.0f32;
                    for k in 1..7 {
                        let nx_i = ix as i32 + CX[k];
                        let ny_i = iy as i32 + CY[k];
                        let nz_i = iz as i32 + CZ[k];
                        if nx_i >= 0 && nx_i < nx as i32 && ny_i >= 0 && ny_i < ny as i32 && nz_i >= 0 && nz_i < nz as i32 {
                            let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                            if grid.cell_type[nb] == CELL_FLUID {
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
                    // Zero-gradient velocity extrapolation from interior neighbor + fixed gauge density `rho = 1.0`
                    let mut u_nb = [0.0f32; 3];
                    for k in 1..7 {
                        let nx_i = ix as i32 + CX[k];
                        let ny_i = iy as i32 + CY[k];
                        let nz_i = iz as i32 + CZ[k];
                        if nx_i >= 0 && nx_i < nx as i32 && ny_i >= 0 && ny_i < ny as i32 && nz_i >= 0 && nz_i < nz as i32 {
                            let nb = (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                            if grid.cell_type[nb] == CELL_FLUID {
                                u_nb = [
                                    (old_vel[nb][0] * inv_vs).clamp(-0.18, 0.18),
                                    (old_vel[nb][1] * inv_vs).clamp(-0.18, 0.18),
                                    (old_vel[nb][2] * inv_vs).clamp(-0.18, 0.18),
                                ];
                                break;
                            }
                        }
                    }
                    for k in 0..Q {
                        f_out[k] = feq(k, 1.0, u_nb);
                    }
                    *v_out = [
                        u_nb[0] * sc.vel_scale,
                        u_nb[1] * sc.vel_scale,
                        u_nb[2] * sc.vel_scale,
                    ];
                    *p_out = 0.0;
                    *nut_out = 0.0;
                    return (0.0, 0.0, f_aero);
                }

                // 3. Macroscopic moments + Boussinesq buoyancy & porous resistance force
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

                // Boussinesq acceleration `a = -beta * (T - T_amb) * g`
                let mut fx = 0.0f32;
                let mut fy = 0.0f32;
                let mut fz = 0.0f32;
                if sc.buoyancy_enabled {
                    let dt_temp = (temp_c[idx] - sc.ambient_temp_c).clamp(-200.0, 400.0);
                    let factor = -rho * sc.beta * dt_temp * accel_to_lb;
                    fx += factor * sc.gravity_phys[0];
                    fy += factor * sc.gravity_phys[1];
                    fz += factor * sc.gravity_phys[2];
                }

                let inv_rho = 1.0 / rho;
                let mut ux = (mx + 0.5 * fx) * inv_rho;
                let mut uy = (my + 0.5 * fy) * inv_rho;
                let mut uz = (mz + 0.5 * fz) * inv_rho;

                if ct == CELL_POROUS {
                    let damp = 1.0 / (1.0 + 0.5 * grid.porous_loss[idx] * sc.dx);
                    ux *= damp;
                    uy *= damp;
                    uz *= damp;
                }

                // Mach-number safety limiter so harsh transient startup never diverges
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

                // 5. Analytical Smagorinsky SGS LES relaxation time
                let pi_norm = (p_xx * p_xx
                    + p_yy * p_yy
                    + p_zz * p_zz
                    + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz))
                .sqrt();

                let tau_eff = if sc.cs_les > 0.0 {
                    let c2 = sc.cs_les * sc.cs_les;
                    0.5 * (sc.tau0
                        + (sc.tau0 * sc.tau0 + 18.0 * std::f32::consts::SQRT_2 * c2 * pi_norm * inv_rho)
                            .sqrt())
                } else {
                    sc.tau0
                };
                let nu_t_lb = ((tau_eff - sc.tau0) / 3.0).max(0.0);
                *nut_out = nu_t_lb * nu_scale;

                // 6. Regularized Hermite projection + Guo exact forcing collision
                let omega = 1.0 / tau_eff;
                let one_minus_omega = 1.0 - omega;
                let force_pref = 1.0 - 0.5 * omega;

                for k in 0..Q {
                    let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                    let h_xx = cx * cx - (1.0 / 3.0);
                    let h_yy = cy * cy - (1.0 / 3.0);
                    let h_zz = cz * cz - (1.0 / 3.0);
                    let f_reg1 = 4.5
                        * WEIGHTS[k]
                        * (h_xx * p_xx
                            + h_yy * p_yy
                            + h_zz * p_zz
                            + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));

                    let cu = cx * ux + cy * uy + cz * uz;
                    let cf = cx * fx + cy * fy + cz * fz;
                    let c_minus_u_f = (cx - ux) * fx + (cy - uy) * fy + (cz - uz) * fz;
                    let s_guo = force_pref * WEIGHTS[k] * (3.0 * c_minus_u_f + 9.0 * cu * cf);

                    f_out[k] = feq(k, rho, u) + one_minus_omega * f_reg1 + s_guo;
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
                |a, b| (a.0 + b.0, a.1 + b.1, [a.2[0] + b.2[0], a.2[1] + b.2[1], a.2[2] + b.2[2]]),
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

    /// Patankar Power-Law Finite-Volume Conjugate Heat Transfer (CHT) 2-color Red-Black SOR sweep.
    fn step_thermal_once(&mut self, relax: f32) -> f32 {
        let [nx, ny, nz] = self.grid.dims;
        let slice = nx * ny;
        let dx = self.scaling.dx;
        let area = dx * dx;
        let vol = dx * dx * dx;
        let rho_cp = self.scaling.rho_phys * self.scaling.cp_phys;
        let inv_prt = 1.0 / self.scaling.prandtl_turb;
        let pr_cbrt = self.scaling.prandtl.cbrt();
        let inv_nu = 1.0 / self.scaling.nu_phys.max(1e-12);
        let bl_enhance = self.scaling.wall_bl_enhancement;
        // Over-relaxation for 2-color Red-Black Gauss-Seidel accelerates elliptic CHT diffusion ~8x.
        let omega = (relax * 1.65).clamp(0.5, 1.55);

        let mut max_delta = 0.0f32;
        for color in 0..2usize {
            let grid = &self.grid;
            let vel = &self.fields.velocity;
            let nut = &self.fields.eddy_viscosity;
            let t_curr = &self.fields.temperature_c;

            let pass_delta = self
                .temp_next
                .par_iter_mut()
                .enumerate()
                .map(|(idx, t_out)| {
                    if grid.fixed_temp_mask[idx] != 0 {
                        *t_out = grid.prescribed_temp_c[idx];
                        return 0.0f32;
                    }
                    let iz = idx / slice;
                    let rem = idx - iz * slice;
                    let iy = rem / nx;
                    let ix = rem - iy * nx;
                    if ((ix + iy + iz) & 1) != color {
                        *t_out = t_curr[idx];
                        return 0.0f32;
                    }

                    let ct = grid.cell_type[idx];
                    if ct == CELL_SOLID
                        && grid.conductivity[idx] < 1e-4
                        && grid.heat_source_w_m3[idx] == 0.0
                    {
                        *t_out = t_curr[idx];
                        return 0.0f32;
                    }

                    let k_p = if ct == CELL_SOLID {
                        grid.conductivity[idx]
                    } else {
                        grid.conductivity[idx] + rho_cp * nut[idx] * inv_prt
                    };

                    let neighbors: [(i32, i32, i32, usize, f32); 6] = [
                        (-1, 0, 0, 0, -1.0),
                        (1, 0, 0, 0, 1.0),
                        (0, -1, 0, 1, -1.0),
                        (0, 1, 0, 1, 1.0),
                        (0, 0, -1, 2, -1.0),
                        (0, 0, 1, 2, 1.0),
                    ];

                    let mut sum_a_nb = 0.0f32;
                    let mut sum_a_t = 0.0f32;
                    let mut net_f = 0.0f32;

                    for (ox, oy, oz, axis, normal_sign) in neighbors {
                        let nx_i = ix as i32 + ox;
                        let ny_i = iy as i32 + oy;
                        let nz_i = iz as i32 + oz;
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
                        let ct_nb = grid.cell_type[nb];

                        if ct_nb == CELL_SOLID
                            && grid.fixed_temp_mask[nb] == 0
                            && grid.conductivity[nb] < 1e-4
                        {
                            continue;
                        }

                        let mut k_nb = if ct_nb == CELL_SOLID {
                            grid.conductivity[nb]
                        } else {
                            grid.conductivity[nb] + rho_cp * nut[nb] * inv_prt
                        };

                        let is_solid_fluid = (ct == CELL_SOLID) != (ct_nb == CELL_SOLID);
                        let mut k_harm = (2.0 * k_p * k_nb) / (k_p + k_nb).max(1e-12);
                        if bl_enhance && is_solid_fluid {
                            let fl_idx = if ct == CELL_SOLID { nb } else { idx };
                            let vf = vel[fl_idx];
                            let speed = (vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2]).sqrt();
                            let re_dx = speed * dx * inv_nu;
                            if re_dx > 2.2 {
                                let nu_bl = (0.664 * re_dx.sqrt() * pr_cbrt).max(1.0);
                                let k_fl_eff = grid.conductivity[fl_idx] * nu_bl
                                    + rho_cp * nut[fl_idx] * inv_prt;
                                if ct == CELL_SOLID {
                                    k_nb = k_fl_eff;
                                    k_harm = (2.0 * k_p * k_nb) / (k_p + k_nb).max(1e-12);
                                } else {
                                    k_harm =
                                        (2.0 * k_fl_eff * k_nb) / (k_fl_eff + k_nb).max(1e-12);
                                }
                            }
                        }

                        let d_face = k_harm * area / dx;

                        let f_face = if ct != CELL_SOLID && ct_nb != CELL_SOLID {
                            let u_f = 0.5 * (vel[idx][axis] + vel[nb][axis]) * normal_sign;
                            rho_cp * u_f * area
                        } else {
                            0.0
                        };

                        let pe = if d_face > 1e-15 {
                            (f_face / d_face).abs()
                        } else {
                            1e6
                        };
                        let weight = if pe < 10.0 {
                            (1.0 - 0.1 * pe).powi(5)
                        } else {
                            0.0
                        };
                        let a_nb = d_face * weight + (-f_face).max(0.0);
                        sum_a_nb += a_nb;
                        sum_a_t += a_nb * t_curr[nb];
                        net_f += f_face;
                    }

                    let source_w = grid.heat_source_w_m3[idx] * vol;
                    let a_p = sum_a_nb + net_f.max(0.0);
                    if a_p > 1e-15 {
                        let gs_target = ((sum_a_t + net_f.max(0.0) * t_curr[idx] + source_w) / a_p)
                            .clamp(-100.0, 1200.0);
                        let cell_omega = if ct == CELL_SOLID { omega } else { relax.min(1.0) };
                        let updated = ((1.0 - cell_omega) * t_curr[idx] + cell_omega * gs_target)
                            .clamp(-100.0, 1200.0);
                        let delta = (updated - t_curr[idx]).abs();
                        *t_out = updated;
                        delta
                    } else {
                        *t_out = t_curr[idx];
                        0.0
                    }
                })
                .reduce(|| 0.0f32, f32::max);

            std::mem::swap(&mut self.fields.temperature_c, &mut self.temp_next);
            max_delta = max_delta.max(pass_delta);
        }
        max_delta
    }

    /// Solves steady/pseudo-transient Mean Age of Air `div(u * tau) - div(D_eff grad(tau)) = 1`.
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

                let d_eff_p = nu0 + nut[idx] / 0.7;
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
                    let d_eff_nb = nu0 + nut[nb] / 0.7;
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
