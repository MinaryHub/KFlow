//! 3D Voxelizer for primitives and arbitrary Kreate / CAD triangle meshes.
//!
//! Combines conservative surface-shell voxelization (ensuring thin sheet-metal
//! walls, baffles, and heatsink fins never leak even when thinner than `dx`)
//! with X-ray parity interior classification for closed 3D solids.

use glam::Vec3;
use kflow_model::{
    DomainConfig, FaceBoundary, PartRole, PartShape, PartThermalMode, Project,
};
use rayon::prelude::*;

pub const CELL_FLUID: u8 = 0;
pub const CELL_SOLID: u8 = 1;
pub const CELL_INLET: u8 = 2;
pub const CELL_OUTLET: u8 = 3;
pub const CELL_POROUS: u8 = 4;
pub const CELL_FAN_DISK: u8 = 5;

#[derive(Clone, Debug)]
pub struct VoxelGrid {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub dx: f32,
    /// Cell classification (`CELL_FLUID`, `CELL_SOLID`, `CELL_INLET`, `CELL_OUTLET`, `CELL_POROUS`, `CELL_FAN_DISK`).
    pub cell_type: Vec<u8>,
    /// Index into `Project::parts` (`u16::MAX` if domain/background fluid or boundary).
    pub part_index: Vec<u16>,
    /// Solid or fluid base thermal conductivity `k` [W/(m·K)].
    pub conductivity: Vec<f32>,
    /// Orthotropic conductivity ratios `[k_xy / k_base, k_z / k_base]` (`[1.0, 1.0]` for isotropic).
    pub k_aniso: Vec<[f32; 2]>,
    /// Surface thermal emissivity `ε ∈ [0, 1]` on solid cells for Stefan-Boltzmann radiation.
    pub emissivity: Vec<f32>,
    /// Volumetric heat capacity `ρ·cp` [J/(m³·K)] for implicit transient thermal inertia.
    pub rho_cp: Vec<f32>,
    /// Interfacial TIM thermal contact resistance `R''_c` [m²·K/W] applied across distinct solid parts,
    /// or external convective resistance `1/h_ext` [m²·K/W] on Robin outer walls (`part_index == u16::MAX`).
    pub contact_res_m2k_w: Vec<f32>,
    /// Volumetric heat source `q'''` [W/m³].
    pub heat_source_w_m3: Vec<f32>,
    /// Fixed temperature flag (`1` if Dirichlet fixed temperature, `0` if free).
    pub fixed_temp_mask: Vec<u8>,
    /// Prescribed temperature [°C] where `fixed_temp_mask == 1` or at inlets.
    pub prescribed_temp_c: Vec<f32>,
    /// Prescribed velocity `[ux, uy, uz]` [m/s] for `CELL_INLET`, or unit thrust axis for `CELL_FAN_DISK`.
    pub prescribed_vel: Vec<[f32; 3]>,
    /// Porous resistance `K` [1/m] for `CELL_POROUS`, or `[a_max, u_max]` for `CELL_FAN_DISK`.
    pub porous_loss: Vec<f32>,
    /// Per-cell axial fan P-Q parameters `[a_max_m_s2, u_max_m_s]` for `CELL_FAN_DISK`.
    pub fan_pq: Vec<[f32; 2]>,
    /// Per-cell tangential swirl target velocity `[vx, vy, vz]` [m/s] for `CELL_FAN_DISK`.
    pub fan_swirl_vel: Vec<[f32; 3]>,
    /// Initial VOF liquid volume fraction `α ∈ [0, 1]` (`1.0` inside `LiquidRegion`).
    pub initial_alpha: Vec<f32>,
    /// Volumetric species / CO₂ source `[ppm / s]` inside `SpeciesSource` zones.
    pub species_source_ppm_s: Vec<f32>,
}

impl VoxelGrid {
    #[inline]
    pub fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.dims[1] + iy) * self.dims[0] + ix
    }

    #[inline]
    pub fn cell_center(&self, ix: usize, iy: usize, iz: usize) -> [f32; 3] {
        [
            self.origin[0] + (ix as f32 + 0.5) * self.dx,
            self.origin[1] + (iy as f32 + 0.5) * self.dx,
            self.origin[2] + (iz as f32 + 0.5) * self.dx,
        ]
    }

    pub fn build(project: &Project) -> Self {
        let (dims, dx) = project.domain.resolved_grid();
        let [nx, ny, nz] = dims;
        let total = nx * ny * nz;
        let fluid = project.domain.fluid();
        let fluid_rho_cp = (fluid.density * fluid.specific_heat).max(1.0);
        let t_amb = project.domain.ambient_temp_c;

        let mut grid = Self {
            dims,
            origin: project.domain.min,
            dx,
            cell_type: vec![CELL_FLUID; total],
            part_index: vec![u16::MAX; total],
            conductivity: vec![fluid.thermal_conductivity; total],
            k_aniso: vec![[1.0, 1.0]; total],
            emissivity: vec![0.0; total],
            rho_cp: vec![fluid_rho_cp; total],
            contact_res_m2k_w: vec![0.0; total],
            heat_source_w_m3: vec![0.0; total],
            fixed_temp_mask: vec![0; total],
            prescribed_temp_c: vec![t_amb; total],
            prescribed_vel: vec![[0.0; 3]; total],
            porous_loss: vec![0.0; total],
            fan_pq: vec![[0.0; 2]; total],
            fan_swirl_vel: vec![[0.0; 3]; total],
            initial_alpha: vec![0.0; total],
            species_source_ppm_s: vec![0.0; total],
        };

        // 1. Apply outer domain boundary conditions on the 6 faces.
        apply_domain_boundaries(&mut grid, &project.domain);

        // 2. Voxelize each visible scene part in order.
        for (p_idx, part) in project.parts.iter().enumerate() {
            if !part.visible {
                continue;
            }
            let mask = voxelize_shape(&part.shape, dims, grid.origin, dx);
            let voxel_count: usize = mask.iter().map(|&b| usize::from(b)).sum();
            if voxel_count == 0 {
                continue;
            }
            let total_part_vol = (voxel_count as f32) * dx * dx * dx;
            let (blo, bhi) = part.shape.bounds();
            let part_center = Vec3::new(
                0.5 * (blo[0] + bhi[0]),
                0.5 * (blo[1] + bhi[1]),
                0.5 * (blo[2] + bhi[2]),
            );
            let part_span = Vec3::new(
                (bhi[0] - blo[0]).max(dx),
                (bhi[1] - blo[1]).max(dx),
                (bhi[2] - blo[2]).max(dx),
            );
            let part_rc_m2k_w = part.contact_resistance_k_cm2_w.max(0.0) * 1.0e-4;

            for (i, &inside) in mask.iter().enumerate() {
                if !inside {
                    continue;
                }
                match &part.role {
                    PartRole::Solid {
                        material_id,
                        thermal,
                    } => {
                        let mat = project.find_solid(material_id);
                        let mat_rho_cp = (mat.density * mat.specific_heat).max(1.0);
                        let mat_aniso = mat.anisotropy_ratios();
                        let existing_is_heat = grid.heat_source_w_m3[i] > 0.0;
                        let existing_is_fixed = grid.fixed_temp_mask[i] != 0;
                        match thermal {
                            PartThermalMode::Adiabatic => {
                                if existing_is_heat || existing_is_fixed {
                                    continue;
                                }
                                grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                                grid.cell_type[i] = CELL_SOLID;
                                grid.prescribed_vel[i] = [0.0; 3];
                                grid.porous_loss[i] = 0.0;
                                grid.conductivity[i] = 1e-6;
                                grid.k_aniso[i] = [1.0, 1.0];
                                grid.emissivity[i] = 0.0;
                                grid.rho_cp[i] = mat_rho_cp;
                                grid.contact_res_m2k_w[i] = 0.0;
                                grid.heat_source_w_m3[i] = 0.0;
                                grid.fixed_temp_mask[i] = 0;
                            }
                            PartThermalMode::Conduction => {
                                if existing_is_heat || existing_is_fixed {
                                    grid.conductivity[i] =
                                        grid.conductivity[i].max(mat.thermal_conductivity);
                                    grid.emissivity[i] = grid.emissivity[i].max(mat.emissivity);
                                    grid.contact_res_m2k_w[i] =
                                        grid.contact_res_m2k_w[i].max(part_rc_m2k_w);
                                    continue;
                                }
                                grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                                grid.cell_type[i] = CELL_SOLID;
                                grid.prescribed_vel[i] = [0.0; 3];
                                grid.porous_loss[i] = 0.0;
                                grid.conductivity[i] = mat.thermal_conductivity;
                                grid.k_aniso[i] = mat_aniso;
                                grid.emissivity[i] = mat.emissivity;
                                grid.rho_cp[i] = mat_rho_cp;
                                grid.contact_res_m2k_w[i] = part_rc_m2k_w;
                                grid.heat_source_w_m3[i] = 0.0;
                                grid.fixed_temp_mask[i] = 0;
                            }
                            PartThermalMode::HeatPower { watts } => {
                                grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                                grid.cell_type[i] = CELL_SOLID;
                                grid.prescribed_vel[i] = [0.0; 3];
                                grid.porous_loss[i] = 0.0;
                                grid.conductivity[i] = mat.thermal_conductivity;
                                grid.k_aniso[i] = mat_aniso;
                                grid.emissivity[i] = mat.emissivity;
                                grid.rho_cp[i] = mat_rho_cp;
                                grid.contact_res_m2k_w[i] = part_rc_m2k_w;
                                grid.heat_source_w_m3[i] += watts / total_part_vol.max(1e-12);
                                grid.fixed_temp_mask[i] = 0;
                            }
                            PartThermalMode::FixedTemperature { temperature_c } => {
                                grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                                grid.cell_type[i] = CELL_SOLID;
                                grid.prescribed_vel[i] = [0.0; 3];
                                grid.porous_loss[i] = 0.0;
                                grid.conductivity[i] = mat.thermal_conductivity;
                                grid.k_aniso[i] = mat_aniso;
                                grid.emissivity[i] = mat.emissivity;
                                grid.rho_cp[i] = mat_rho_cp;
                                grid.contact_res_m2k_w[i] = part_rc_m2k_w;
                                grid.heat_source_w_m3[i] = 0.0;
                                grid.fixed_temp_mask[i] = 1;
                                grid.prescribed_temp_c[i] = *temperature_c;
                            }
                        }
                    }
                    PartRole::SupplyFan {
                        velocity,
                        supply_temp_c,
                    } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_INLET;
                        grid.conductivity[i] = fluid.thermal_conductivity;
                        grid.heat_source_w_m3[i] = 0.0;
                        grid.fixed_temp_mask[i] = 1;
                        grid.prescribed_temp_c[i] = *supply_temp_c;
                        grid.prescribed_vel[i] = *velocity;
                    }
                    PartRole::AxialFan {
                        axis,
                        max_pressure_pa,
                        max_flow_m3s,
                        rpm,
                        supply_temp_c,
                    } => {
                        let iz = i / (nx * ny);
                        let rem = i - iz * (nx * ny);
                        let iy = rem / nx;
                        let ix = rem - iy * nx;
                        let cell_pos = Vec3::from_array(grid.cell_center(ix, iy, iz));

                        let ax_unit = Vec3::from_array(*axis).normalize_or(Vec3::X);
                        let disk_len = match &part.shape {
                            PartShape::Cylinder {
                                center_a, center_b, ..
                            } => (Vec3::from_array(*center_b) - Vec3::from_array(*center_a))
                                .dot(ax_unit)
                                .abs()
                                .max(dx),
                            _ => (part_span.x * ax_unit.x.abs()
                                + part_span.y * ax_unit.y.abs()
                                + part_span.z * ax_unit.z.abs())
                            .max(dx),
                        };
                        let disk_area = (total_part_vol / disk_len).max(dx * dx);
                        let u_max = (max_flow_m3s / disk_area).clamp(0.2, 60.0);
                        let a_max = (max_pressure_pa / (fluid.density * disk_len)).max(0.0);

                        // Tangential swirl velocity from blade rotation `omega × r_perp` (slip factor 0.26)
                        let omega_rad_s = rpm * std::f32::consts::TAU / 60.0;
                        let rel = cell_pos - part_center;
                        let r_perp = rel - ax_unit * rel.dot(ax_unit);
                        let swirl = (ax_unit * omega_rad_s).cross(r_perp) * 0.26;

                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_FAN_DISK;
                        grid.conductivity[i] = fluid.thermal_conductivity;
                        grid.prescribed_vel[i] = ax_unit.to_array();
                        grid.fan_pq[i] = [a_max, u_max];
                        grid.fan_swirl_vel[i] = swirl.to_array();
                        if let Some(tc) = supply_temp_c {
                            grid.fixed_temp_mask[i] = 1;
                            grid.prescribed_temp_c[i] = *tc;
                        }
                    }
                    PartRole::ExhaustVent { .. } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_OUTLET;
                        grid.conductivity[i] = fluid.thermal_conductivity;
                        grid.heat_source_w_m3[i] = 0.0;
                        grid.fixed_temp_mask[i] = 0;
                        grid.prescribed_vel[i] = [0.0; 3];
                    }
                    PartRole::PorousFilter { loss_coeff } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_POROUS;
                        grid.conductivity[i] = fluid.thermal_conductivity;
                        grid.porous_loss[i] = *loss_coeff;
                    }
                    PartRole::LiquidRegion { initial_temp_c } => {
                        if grid.cell_type[i] != CELL_SOLID {
                            grid.initial_alpha[i] = 1.0;
                            grid.prescribed_temp_c[i] = *initial_temp_c;
                        }
                    }
                    PartRole::SpeciesSource {
                        emission_rate_ppm_m3s,
                    } => {
                        if grid.cell_type[i] != CELL_SOLID {
                            grid.species_source_ppm_s[i] +=
                                emission_rate_ppm_m3s / total_part_vol.max(1e-12);
                        }
                    }
                }
            }
        }

        apply_wall_heat_fluxes(&mut grid, &project.domain);

        grid
    }
}

fn apply_wall_heat_fluxes(grid: &mut VoxelGrid, domain: &DomainConfig) {
    let [nx, ny, nz] = grid.dims;
    if nx < 3 || ny < 3 || nz < 3 {
        return;
    }
    let inv_dx = 1.0 / grid.dx.max(1e-6);

    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.min_x {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iz in 1..nz - 1 {
                for iy in 1..ny - 1 {
                    let i = grid.idx(1, iy, iz);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.max_x {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iz in 1..nz - 1 {
                for iy in 1..ny - 1 {
                    let i = grid.idx(nx - 2, iy, iz);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.min_y {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iz in 1..nz - 1 {
                for ix in 1..nx - 1 {
                    let i = grid.idx(ix, 1, iz);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.max_y {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iz in 1..nz - 1 {
                for ix in 1..nx - 1 {
                    let i = grid.idx(ix, ny - 2, iz);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.min_z {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    let i = grid.idx(ix, iy, 1);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
    if let FaceBoundary::NoSlipHeatFlux { flux_w_m2 } = domain.boundaries.max_z {
        if flux_w_m2.abs() > 1e-9 {
            let qv = flux_w_m2 * inv_dx;
            for iy in 1..ny - 1 {
                for ix in 1..nx - 1 {
                    let i = grid.idx(ix, iy, nz - 2);
                    grid.heat_source_w_m3[i] += qv;
                }
            }
        }
    }
}

fn apply_domain_boundaries(grid: &mut VoxelGrid, domain: &DomainConfig) {
    let [nx, ny, nz] = grid.dims;
    let fluid_k = domain.fluid().thermal_conductivity;

    let mut apply_cell = |ix: usize, iy: usize, iz: usize, bc: &FaceBoundary| {
        let i = grid.idx(ix, iy, iz);
        match bc {
            FaceBoundary::VelocityInlet {
                velocity,
                temperature_c,
            } => {
                grid.cell_type[i] = CELL_INLET;
                grid.conductivity[i] = fluid_k;
                grid.fixed_temp_mask[i] = 1;
                grid.prescribed_temp_c[i] = *temperature_c;
                grid.prescribed_vel[i] = *velocity;
            }
            FaceBoundary::PressureOutlet {
                backflow_temp_c, ..
            } => {
                grid.cell_type[i] = CELL_OUTLET;
                grid.conductivity[i] = fluid_k;
                grid.fixed_temp_mask[i] = 0;
                grid.prescribed_temp_c[i] = *backflow_temp_c;
            }
            FaceBoundary::NaturalVent { ambient_temp_c } => {
                grid.cell_type[i] = CELL_OUTLET;
                grid.conductivity[i] = fluid_k;
                grid.fixed_temp_mask[i] = 0;
                grid.prescribed_temp_c[i] = *ambient_temp_c;
            }
            FaceBoundary::NoSlipAdiabatic | FaceBoundary::NoSlipHeatFlux { .. } => {
                grid.cell_type[i] = CELL_SOLID;
                grid.conductivity[i] = 1e-6;
                grid.fixed_temp_mask[i] = 0;
                grid.contact_res_m2k_w[i] = 0.0;
            }
            FaceBoundary::NoSlipIsothermal { temperature_c } => {
                grid.cell_type[i] = CELL_SOLID;
                grid.conductivity[i] = 1.0e6;
                grid.fixed_temp_mask[i] = 1;
                grid.prescribed_temp_c[i] = *temperature_c;
                grid.contact_res_m2k_w[i] = 0.0;
            }
            FaceBoundary::NoSlipConvection {
                h_w_m2k,
                ambient_temp_c,
            } => {
                grid.cell_type[i] = CELL_SOLID;
                grid.conductivity[i] = 1.0e6;
                grid.fixed_temp_mask[i] = 1;
                grid.prescribed_temp_c[i] = *ambient_temp_c;
                grid.contact_res_m2k_w[i] = 1.0 / h_w_m2k.max(0.05);
            }
            FaceBoundary::FreeSlipSymmetry => {
                // Handled in LBM streaming as specular reflection; remains fluid cell!
            }
        }
    };

    // Apply walls/symmetry first, then inlets/outlets last so corner edges favour open flow.
    for pass in 0..2 {
        let is_open = |bc: &FaceBoundary| {
            matches!(
                bc,
                FaceBoundary::VelocityInlet { .. }
                    | FaceBoundary::PressureOutlet { .. }
                    | FaceBoundary::NaturalVent { .. }
            )
        };

        for iz in 0..nz {
            for iy in 0..ny {
                if is_open(&domain.boundaries.min_x) == (pass == 1) {
                    apply_cell(0, iy, iz, &domain.boundaries.min_x);
                }
                if is_open(&domain.boundaries.max_x) == (pass == 1) {
                    apply_cell(nx - 1, iy, iz, &domain.boundaries.max_x);
                }
            }
        }
        for iz in 0..nz {
            for ix in 0..nx {
                if is_open(&domain.boundaries.min_y) == (pass == 1) {
                    apply_cell(ix, 0, iz, &domain.boundaries.min_y);
                }
                if is_open(&domain.boundaries.max_y) == (pass == 1) {
                    apply_cell(ix, ny - 1, iz, &domain.boundaries.max_y);
                }
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                if is_open(&domain.boundaries.min_z) == (pass == 1) {
                    apply_cell(ix, iy, 0, &domain.boundaries.min_z);
                }
                if is_open(&domain.boundaries.max_z) == (pass == 1) {
                    apply_cell(ix, iy, nz - 1, &domain.boundaries.max_z);
                }
            }
        }
    }
}

fn voxelize_shape(shape: &PartShape, dims: [usize; 3], origin: [f32; 3], dx: f32) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut mask = vec![false; total];

    let to_range = |lo: f32, hi: f32, orig: f32, n: usize| -> (usize, usize) {
        let i0 = (((lo - orig) / dx).floor() as isize - 1).clamp(0, n as isize - 1) as usize;
        let i1 = (((hi - orig) / dx).ceil() as isize + 1).clamp(0, n as isize) as usize;
        (i0, i1.max(i0))
    };

    match shape {
        PartShape::Box { min, max } => {
            let axis_indices = |lo: f32, hi: f32, orig: f32, n: usize| -> Vec<usize> {
                let mut out = Vec::new();
                for i in 0..n {
                    let c = orig + (i as f32 + 0.5) * dx;
                    if c >= lo && c < hi {
                        out.push(i);
                    }
                }
                if out.is_empty() {
                    let mid = 0.5 * (lo + hi);
                    if mid >= orig - dx && mid <= orig + (n as f32 + 1.0) * dx {
                        let snap = (((mid - orig) / dx).floor() as isize)
                            .clamp(0, n as isize - 1) as usize;
                        out.push(snap);
                    }
                }
                out
            };
            let xs = axis_indices(min[0], max[0], origin[0], nx);
            let ys = axis_indices(min[1], max[1], origin[1], ny);
            let zs = axis_indices(min[2], max[2], origin[2], nz);
            for &iz in &zs {
                for &iy in &ys {
                    for &ix in &xs {
                        mask[(iz * ny + iy) * nx + ix] = true;
                    }
                }
            }
        }
        PartShape::Cylinder {
            center_a,
            center_b,
            radius,
        } => {
            let (lo, hi) = shape.bounds();
            let (x0, x1) = to_range(lo[0], hi[0], origin[0], nx);
            let (y0, y1) = to_range(lo[1], hi[1], origin[1], ny);
            let (z0, z1) = to_range(lo[2], hi[2], origin[2], nz);
            let a = Vec3::from_array(*center_a);
            let b = Vec3::from_array(*center_b);
            let ab = b - a;
            let ab_len2 = ab.length_squared().max(1e-12);
            let r_eff = radius.max(dx * 0.55);
            let r2 = r_eff * r_eff;
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let p = Vec3::new(
                            origin[0] + (ix as f32 + 0.5) * dx,
                            origin[1] + (iy as f32 + 0.5) * dx,
                            origin[2] + (iz as f32 + 0.5) * dx,
                        );
                        let t = (p - a).dot(ab) / ab_len2;
                        if (0.0..=1.0).contains(&t) && (p - (a + ab * t)).length_squared() <= r2 {
                            mask[(iz * ny + iy) * nx + ix] = true;
                        }
                    }
                }
            }
        }
        PartShape::Sphere { center, radius } => {
            let (lo, hi) = shape.bounds();
            let (x0, x1) = to_range(lo[0], hi[0], origin[0], nx);
            let (y0, y1) = to_range(lo[1], hi[1], origin[1], ny);
            let (z0, z1) = to_range(lo[2], hi[2], origin[2], nz);
            let c = Vec3::from_array(*center);
            let r2 = radius.max(dx * 0.55).powi(2);
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let p = Vec3::new(
                            origin[0] + (ix as f32 + 0.5) * dx,
                            origin[1] + (iy as f32 + 0.5) * dx,
                            origin[2] + (iz as f32 + 0.5) * dx,
                        );
                        if (p - c).length_squared() <= r2 {
                            mask[(iz * ny + iy) * nx + ix] = true;
                        }
                    }
                }
            }
        }
        PartShape::TriMesh {
            vertices, indices, ..
        } => {
            voxelize_trimesh(vertices, indices, dims, origin, dx, &mut mask);
        }
    }

    mask
}

fn voxelize_trimesh(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    dims: [usize; 3],
    origin: [f32; 3],
    dx: f32,
    mask: &mut [bool],
) {
    let [nx, ny, nz] = dims;
    if vertices.is_empty() || indices.is_empty() {
        return;
    }

    // Step 1: Surface shell rasterization (handles thin CAD shells, baffles, non-manifold sheets).
    let pad = dx * 0.55;
    for tri in indices {
        let (Some(&va), Some(&vb), Some(&vc)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let a = Vec3::from_array(va);
        let b = Vec3::from_array(vb);
        let c = Vec3::from_array(vc);
        let lo = a.min(b).min(c) - Vec3::splat(pad);
        let hi = a.max(b).max(c) + Vec3::splat(pad);
        let x0 = (((lo.x - origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let x1 = (((hi.x - origin[0]) / dx).ceil() as isize).clamp(0, nx as isize) as usize;
        let y0 = (((lo.y - origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let y1 = (((hi.y - origin[1]) / dx).ceil() as isize).clamp(0, ny as isize) as usize;
        let z0 = (((lo.z - origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1) as usize;
        let z1 = (((hi.z - origin[2]) / dx).ceil() as isize).clamp(0, nz as isize) as usize;

        for iz in z0..z1 {
            for iy in y0..y1 {
                for ix in x0..x1 {
                    let p = Vec3::new(
                        origin[0] + (ix as f32 + 0.5) * dx,
                        origin[1] + (iy as f32 + 0.5) * dx,
                        origin[2] + (iz as f32 + 0.5) * dx,
                    );
                    if point_triangle_dist_sq(p, a, b, c) <= pad * pad {
                        mask[(iz * ny + iy) * nx + ix] = true;
                    }
                }
            }
        }
    }

    // Step 2: 2D YZ-binned +X ray-parity fill for closed solid interiors (parallelized over Z slices).
    let mut mesh_lo = Vec3::splat(f32::INFINITY);
    let mut mesh_hi = Vec3::splat(f32::NEG_INFINITY);
    let mut tris = Vec::with_capacity(indices.len());
    for tri in indices {
        if let (Some(&va), Some(&vb), Some(&vc)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) {
            let (a, b, c) = (
                Vec3::from_array(va),
                Vec3::from_array(vb),
                Vec3::from_array(vc),
            );
            mesh_lo = mesh_lo.min(a).min(b).min(c);
            mesh_hi = mesh_hi.max(a).max(b).max(c);
            tris.push((a, b, c));
        }
    }

    let z0 = (((mesh_lo.z - origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1) as usize;
    let z1 = (((mesh_hi.z - origin[2]) / dx).ceil() as isize).clamp(0, nz as isize) as usize;
    let y0 = (((mesh_lo.y - origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1) as usize;
    let y1 = (((mesh_hi.y - origin[1]) / dx).ceil() as isize).clamp(0, ny as isize) as usize;

    let slice_stride = nx * ny;
    mask[z0 * slice_stride..z1 * slice_stride]
        .par_chunks_mut(slice_stride)
        .enumerate()
        .for_each(|(dz, z_slice)| {
            let iz = z0 + dz;
            // Deterministic irrational jitter prevents grazing edge double-counts.
            let rz = origin[2] + (iz as f32 + 0.501_37) * dx;
            let mut z_tris = Vec::new();
            for &(a, b, c) in &tris {
                let tmin_z = a.z.min(b.z).min(c.z);
                let tmax_z = a.z.max(b.z).max(c.z);
                if rz >= tmin_z && rz <= tmax_z {
                    z_tris.push((a, b, c));
                }
            }
            if z_tris.is_empty() {
                return;
            }
            let mut hits = Vec::with_capacity(16);
            for iy in y0..y1 {
                let ry = origin[1] + (iy as f32 + 0.498_71) * dx;
                hits.clear();
                for &(a, b, c) in &z_tris {
                    let tmin_y = a.y.min(b.y).min(c.y);
                    let tmax_y = a.y.max(b.y).max(c.y);
                    if ry < tmin_y || ry > tmax_y {
                        continue;
                    }
                    if let Some(x_hit) = ray_plus_x_triangle(ry, rz, a, b, c) {
                        hits.push(x_hit);
                    }
                }
                if hits.len() >= 2 && hits.len() % 2 == 0 {
                    hits.sort_by(|a, b| a.total_cmp(b));
                    for pair in hits.chunks_exact(2) {
                        let ix0 = (((pair[0] - origin[0]) / dx - 0.5).ceil() as isize)
                            .clamp(0, nx as isize - 1) as usize;
                        let ix1 = (((pair[1] - origin[0]) / dx - 0.5).floor() as isize)
                            .clamp(0, nx as isize - 1) as usize;
                        if ix1 >= ix0 {
                            for ix in ix0..=ix1 {
                                z_slice[iy * nx + ix] = true;
                            }
                        }
                    }
                }
            }
        });
}

fn ray_plus_x_triangle(ry: f32, rz: f32, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    // Möller–Trumbore for ray origin `(0, ry, rz)` and direction `(+1, 0, 0)`.
    let e1 = b - a;
    let e2 = c - a;
    // dir = (1, 0, 0), so pvec = dir × e2 = (0, -e2.z, e2.y)
    let pvec = Vec3::new(0.0, -e2.z, e2.y);
    let det = e1.dot(pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = Vec3::new(-a.x, ry - a.y, rz - a.z);
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = qvec.x * inv_det; // dir.dot(qvec) = qvec.x
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let x_intersect = e2.dot(qvec) * inv_det;
    Some(x_intersect)
}

fn point_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}
