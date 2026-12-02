//! Multi-threaded CPU 3D solver:
//! - Fluid Momentum: D3Q19 Regularized LBM + Smagorinsky SGS LES + Guo Buoyancy/Porous Forcing
//! - Thermal Energy: Patankar Power-Law Finite-Volume Conjugate Heat Transfer (CHT) with
//!   Harmonic Interface Conductivity & Prandtl-Pohlhausen Wall Boundary-Layer Law
//! - Ventilation Scalar: Advection-Diffusion Mean Age of Air (`tau_age` [s])

use kflow_model::{FaceBoundary, Project, TurbulenceModel};
use rayon::prelude::*;

use crate::voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_OUTLET, CELL_POROUS, CELL_SOLID,
};

pub const SIGMA_SB: f32 = 5.670_374e-8;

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
    pub radiation_enabled: bool,
    pub radiation_ambient_k: f32,
    pub multiphase_vof: bool,
    pub vof_liquid_density: f32,
    pub vof_surface_tension: f32,
    pub species_enabled: bool,
    pub species_ambient_ppm: f32,
    pub species_diffusivity: f32,
    pub transient_thermal: bool,
    pub thermal_dt_s: f32,
}

impl LatticeScaling {
    pub fn from_project(project: &Project, grid: &VoxelGrid) -> Self {
        let fluid = project.domain.fluid();
        let dx = grid.dx;

        // Estimate characteristic physical velocity from inlets, rotating axial fans, VOF wave speed, or buoyancy plume.
        let mut u_max_forced = 0.0f32;
        for (i, &ct) in grid.cell_type.iter().enumerate() {
            if ct == CELL_INLET {
                let v = grid.prescribed_vel[i];
                let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                u_max_forced = u_max_forced.max(sp);
            } else if ct == CELL_FAN_DISK {
                u_max_forced = u_max_forced.max(grid.fan_pq[i][1] * 0.55);
            }
        }

        let size = project.domain.size();
        let char_len = size[0].max(size[1]).max(size[2]).max(1e-3);
        let g_mag = (project.domain.gravity[0].powi(2)
            + project.domain.gravity[1].powi(2)
            + project.domain.gravity[2].powi(2))
        .sqrt()
        .max(0.1);

        let u_char = if project.domain.multiphase_vof {
            // Shallow-water gravity wave speed `sqrt(g * H)` keeps VOF dam-break cleanly in incompressible LBM regime.
            let h_est = size[2].max(0.05);
            (1.15 * (g_mag * h_est).sqrt()).max(u_max_forced).clamp(0.4, 8.0)
        } else if u_max_forced > 1e-3 {
            u_max_forced
        } else if project.domain.buoyancy_enabled {
            (0.5 * (g_mag * fluid.thermal_expansion * 25.0 * char_len).sqrt()).clamp(0.08, 2.5)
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
            radiation_enabled: project.domain.radiation_enabled,
            radiation_ambient_k: (project.domain.radiation_ambient_c + 273.15).clamp(50.0, 2500.0),
            multiphase_vof: project.domain.multiphase_vof,
            vof_liquid_density: project.domain.vof_liquid_density.max(10.0),
            vof_surface_tension: project.domain.vof_surface_tension.max(0.0),
            species_enabled: project.domain.species_enabled,
            species_ambient_ppm: project.domain.species_ambient_ppm.max(0.0),
            species_diffusivity: project.domain.species_diffusivity.max(1e-7),
            transient_thermal: project.domain.transient_thermal,
            thermal_dt_s: project.domain.thermal_dt_s.max(1e-3),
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
    /// VOF liquid volume fraction `α ∈ [0, 1]` (1 = water/liquid, 0 = air)
    pub liquid_alpha: Vec<f32>,
    /// Passive scalar species concentration [ppm] (e.g. CO₂ / smoke)
    pub species_ppm: Vec<f32>,
    /// Integrated aerodynamic force `[Fx, Fy, Fz]` [N] on interior solid parts
    pub aero_force_n: [f32; 3],
    /// Accumulated physical simulation time [s]
    pub sim_time_s: f32,
}

pub struct CpuSolver {
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    pub sym_faces: [bool; 6],
    f_curr: Vec<[f32; Q]>,
    f_next: Vec<[f32; Q]>,
    temp_next: Vec<f32>,
    temp_prev_step: Vec<f32>,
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
            if grid.fixed_temp_mask[i] != 0 || grid.initial_alpha[i] > 0.5 {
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

        let liquid_alpha = grid.initial_alpha.clone();
        let species_ppm = vec![scaling.species_ambient_ppm; total];

        Self {
            f_next: f_curr.clone(),
            f_curr,
            temp_next: temperature_c.clone(),
            temp_prev_step: temperature_c.clone(),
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
                liquid_alpha,
                species_ppm,
                aero_force_n: [0.0; 3],
                sim_time_s: 0.0,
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

    /// Restores full 3D macroscopic fields and re-initializes equilibrium LBM populations from a checkpoint.
    pub fn restore_state(&mut self, fields: MacroFields, step_count: u64) {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        if fields.dims != self.grid.dims || fields.temperature_c.len() != total {
            return;
        }
        let inv_vs = 1.0 / self.scaling.vel_scale;
        let inv_rho_cs2 = 3.0 / (self.scaling.rho_phys * self.scaling.vel_scale * self.scaling.vel_scale);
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
        self.temp_next.copy_from_slice(&fields.temperature_c);
        self.temp_prev_step.copy_from_slice(&fields.temperature_c);
        self.age_next.copy_from_slice(&fields.air_age_s);
        self.fields = fields;
        self.step_count = step_count;
    }

    /// Advances `n_steps` of coupled D3Q19 fluid LBM + Rotating Fan + VOF + CHT/Radiation + Species + Air-Age.
    pub fn step_n(&mut self, n_steps: usize, thermal_substeps: usize) -> (f32, f32) {
        let mut vel_res = 0.0f32;
        let mut th_res = 0.0f32;
        let t_iters = if self.scaling.transient_thermal {
            thermal_substeps.max(28)
        } else {
            thermal_substeps.max(2)
        };
        for _ in 0..n_steps.max(1) {
            vel_res = self.step_fluid_once();
            if self.scaling.multiphase_vof {
                step_vof_field(&self.grid, &self.scaling, &mut self.fields, 2);
            }
            if self.scaling.transient_thermal {
                self.temp_prev_step.copy_from_slice(&self.fields.temperature_c);
            }
            for _ in 0..t_iters {
                th_res = self.step_thermal_once(0.85);
            }
            if self.scaling.species_enabled {
                step_species_field(&self.grid, &self.scaling, &mut self.fields, 2);
            }
            self.step_air_age_once(0.80);
            self.fields.sim_time_s += if self.scaling.transient_thermal {
                self.scaling.thermal_dt_s
            } else {
                self.scaling.dt
            };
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
        let alpha_field = &self.fields.liquid_alpha;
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
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID || nb_ct == CELL_POROUS || nb_ct == CELL_FAN_DISK {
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
                            let nb_ct = grid.cell_type[nb];
                            if nb_ct == CELL_FLUID || nb_ct == CELL_POROUS || nb_ct == CELL_FAN_DISK {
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

                // 3. Macroscopic moments + Boussinesq buoyancy, Axial Fan P-Q/Swirl, VOF Gravity/CSF & Porous Drag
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

                // Rotating Axial Fan / Impeller Actuator Disk (Quadratic P-Q curve + helical swirl)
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
                    let pq_factor = (1.0 - ratio * ratio.abs()).clamp(-0.5, 1.0);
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

                // Multiphase Free-Surface VOF Hydrostatic Gravity (Atwood-compensated) + Brackbill CSF Surface Tension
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
                        // Discrete Laplacian proxy for smooth interface curvature `kappa ≈ -div(grad(alpha)/|grad(alpha)|)`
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
                            let pref = rho * (sc.vof_surface_tension / rho_mix.max(1.0)) * kappa * accel_to_lb;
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
        let rad_enabled = self.scaling.radiation_enabled;
        let t_rad_k = self.scaling.radiation_ambient_k;
        let transient = self.scaling.transient_thermal;
        let thermal_dt = self.scaling.thermal_dt_s.max(1e-4);
        // Over-relaxation for 2-color Red-Black Gauss-Seidel accelerates elliptic CHT diffusion ~8x.
        let omega = (relax * 1.65).clamp(0.5, 1.55);

        let mut max_delta = 0.0f32;
        for color in 0..2usize {
            let grid = &self.grid;
            let vel = &self.fields.velocity;
            let nut = &self.fields.eddy_viscosity;
            let t_curr = &self.fields.temperature_c;
            let t_prev = &self.temp_prev_step;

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

                        let k_p_ax = if ct == CELL_SOLID {
                            k_p * grid.k_aniso[idx][if axis == 2 { 1 } else { 0 }]
                        } else {
                            k_p
                        };
                        let mut k_nb = if ct_nb == CELL_SOLID {
                            grid.conductivity[nb] * grid.k_aniso[nb][if axis == 2 { 1 } else { 0 }]
                        } else {
                            grid.conductivity[nb] + rho_cp * nut[nb] * inv_prt
                        };

                        let is_solid_fluid = (ct == CELL_SOLID) != (ct_nb == CELL_SOLID);
                        let mut k_harm = (2.0 * k_p_ax * k_nb) / (k_p_ax + k_nb).max(1e-12);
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
                                    k_harm = (2.0 * k_p_ax * k_nb) / (k_p_ax + k_nb).max(1e-12);
                                } else {
                                    k_harm =
                                        (2.0 * k_fl_eff * k_nb) / (k_fl_eff + k_nb).max(1e-12);
                                }
                            }
                        }

                        // External Convection Robin Wall (`part_index == u16::MAX` & fixed_temp & R_ext = 1/h)
                        // OR Thermal Interface Material (TIM) contact resistance across distinct solid parts.
                        let d_face = if ct_nb == CELL_SOLID
                            && grid.part_index[nb] == u16::MAX
                            && grid.fixed_temp_mask[nb] != 0
                            && grid.contact_res_m2k_w[nb] > 0.0
                        {
                            area / (0.5 * dx / k_p_ax.max(1e-12) + grid.contact_res_m2k_w[nb])
                        } else if ct == CELL_SOLID
                            && ct_nb == CELL_SOLID
                            && grid.part_index[idx] != u16::MAX
                            && grid.part_index[nb] != u16::MAX
                            && grid.part_index[idx] != grid.part_index[nb]
                        {
                            let r_c = grid.contact_res_m2k_w[idx].max(grid.contact_res_m2k_w[nb]);
                            if r_c > 0.0 {
                                area / (dx / k_harm.max(1e-12) + r_c)
                            } else {
                                k_harm * area / dx
                            }
                        } else {
                            k_harm * area / dx
                        };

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

                        // Surface-to-ambient Stefan-Boltzmann thermal radiation (Newton-tangent linearized)
                        if rad_enabled && ct == CELL_SOLID && ct_nb != CELL_SOLID {
                            let eps = grid.emissivity[idx];
                            if eps > 0.0 {
                                let t_s_k = (t_curr[idx] + 273.15).clamp(150.0, 2500.0);
                                let t_s2 = t_s_k * t_s_k;
                                let t_r2 = t_rad_k * t_rad_k;
                                let h_rad = 4.0 * eps * SIGMA_SB * t_s2 * t_s_k;
                                let q0 = eps * SIGMA_SB * (t_s2 * t_s2 - t_r2 * t_r2);
                                let t_eff_c = t_curr[idx] - q0 / h_rad.max(1e-12);
                                let a_rad = h_rad * area;
                                sum_a_nb += a_rad;
                                sum_a_t += a_rad * t_eff_c;
                            }
                        }
                    }

                    let source_w = grid.heat_source_w_m3[idx] * vol;
                    let a_p0 = if transient {
                        grid.rho_cp[idx] * vol / thermal_dt
                    } else {
                        0.0
                    };
                    let a_p = sum_a_nb + net_f.max(0.0) + a_p0;
                    if a_p > 1e-15 {
                        let gs_target = ((sum_a_t
                            + net_f.max(0.0) * t_curr[idx]
                            + a_p0 * t_prev[idx]
                            + source_w)
                            / a_p)
                            .clamp(-100.0, 1200.0);
                        let cell_omega = if transient {
                            if ct == CELL_SOLID {
                                let mu = (sum_a_nb / a_p).clamp(0.0, 0.995);
                                (2.0 / (1.0 + (1.0 - mu * mu).max(0.0).sqrt())).clamp(1.0, 1.72)
                            } else {
                                0.95
                            }
                        } else if ct == CELL_SOLID {
                            omega
                        } else {
                            relax.min(1.0)
                        };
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
        // Algebraic interface compression sharpens the free surface without oscillations
        let a_f = (a_d + 0.60 * a_d * (1.0 - a_d) * (a_a - a_d)).clamp(0.0, 1.0);
        (donor, acceptor, c_abs * a_f)
    };

    for _ in 0..steps {
        out_sum.fill(0.0);
        in_sum.fill(0.0);

        // Pass 1: Accumulate raw outgoing & incoming face fluxes on all interior fluid-fluid faces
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

        // Pass 2: Compute MULES flux limiters guaranteeing `0 <= alpha_new <= 1`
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

        // Pass 3: Apply symmetrically limited conservative face fluxes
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

