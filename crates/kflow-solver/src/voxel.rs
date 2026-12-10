//! 3D Voxelizer for primitives and arbitrary Kreate / CAD triangle meshes (pure fluid CFD).
//!
//! Combines conservative surface-shell voxelization (ensuring thin walls,
//! baffles, and guide vanes never leak even when thinner than `dx`)
//! with X-ray parity interior classification for closed 3D solids.

use glam::Vec3;
use kflow_model::{
    eval_fan_pq_pressure, find_solid, DomainConfig, FaceBoundary, FaceId, PartRole, PartShape,
    PartThermal, Project,
};
use rayon::prelude::*;

pub const CELL_FLUID: u8 = 0;
pub const CELL_SOLID: u8 = 1;
pub const CELL_INLET: u8 = 2;
pub const CELL_OUTLET: u8 = 3;
pub const CELL_POROUS: u8 = 4;
pub const CELL_FAN_DISK: u8 = 5;
pub const CELL_MOVING_WALL: u8 = 6;

pub const THERMAL_MODE_FLUID: u8 = 0;
pub const THERMAL_MODE_FIXED_T: u8 = 1;
pub const THERMAL_MODE_CHT_SOLID: u8 = 2;

#[derive(Clone, Debug)]
pub struct VoxelGrid {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub dx: f32,
    /// Cell classification (`CELL_FLUID`, `CELL_SOLID`, `CELL_INLET`, `CELL_OUTLET`, `CELL_POROUS`, `CELL_FAN_DISK`, `CELL_MOVING_WALL`).
    pub cell_type: Vec<u8>,
    /// Index into `Project::parts` (`u16::MAX` if domain/background fluid or boundary).
    pub part_index: Vec<u16>,
    /// Prescribed velocity `[ux, uy, uz]` [m/s] for `CELL_INLET`/`CELL_MOVING_WALL`, or unit thrust axis for `CELL_FAN_DISK`.
    pub prescribed_vel: Vec<[f32; 3]>,
    /// Target static gauge pressure [Pa] for `CELL_OUTLET`.
    pub outlet_gauge_pa: Vec<f32>,
    /// Porous Darcy viscous/linear resistance `K` [1/m] for `CELL_POROUS`.
    pub porous_loss: Vec<f32>,
    /// Anisotropic Forchheimer inertial quadratic loss `[C2_x, C2_y, C2_z]` [1/m] for `CELL_POROUS`.
    pub porous_c2: Vec<[f32; 3]>,
    /// Per-cell axial fan P-Q parameters `[a_max_m_s2, u_max_m_s]` for `CELL_FAN_DISK`.
    pub fan_pq: Vec<[f32; 2]>,
    /// Normalized 4-point P-Q curve lookup `[p(0.25 Qmax), p(0.50 Qmax), p(0.75 Qmax), p(1.00 Qmax)] / Pmax`.
    /// Empty/quadratic fan uses `[0.9375, 0.75, 0.4375, 0.0]`.
    pub fan_pq_lut: Vec<[f32; 4]>,
    /// Per-cell tangential swirl target velocity `[vx, vy, vz]` [m/s] for `CELL_FAN_DISK`.
    pub fan_swirl_vel: Vec<[f32; 3]>,
    /// Initial VOF liquid volume fraction `α ∈ [0, 1]` (`1.0` inside `LiquidRegion`).
    pub initial_alpha: Vec<f32>,
    /// Volumetric species / CO₂ source `[ppm / s]` inside `SpeciesSource` zones.
    pub species_source_ppm_s: Vec<f32>,
    /// Sub-voxel signed distance to nearest solid obstacle wall in units of `dx`
    /// (`> 0` in fluid, `< 0` inside solid). Enables Bouzidi (2001) curved-wall bounce-back
    /// and accurate near-wall `y+` / wall shear stress (`WSS`).
    pub solid_sdf_dx: Vec<f32>,
    /// Thermal classification (`THERMAL_MODE_FLUID`, `THERMAL_MODE_FIXED_T`, `THERMAL_MODE_CHT_SOLID`).
    pub thermal_mode: Vec<u8>,
    /// Thermal conductivity `k` [W/(m·K)] for CHT solids (or fluid molecular `k_f`).
    pub thermal_k_w_mk: Vec<f32>,
    /// Per-voxel heat generation `[W]` for `THERMAL_MODE_CHT_SOLID`, or fixed `T [°C]` for `THERMAL_MODE_FIXED_T`.
    pub thermal_power_or_temp: Vec<f32>,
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
        // Estimate fluid molecular thermal conductivity k_f = rho * cp * (nu / Pr)
        let cp_fluid = if fluid.density > 100.0 { 4182.0 } else { 1006.0 };
        let pr_fluid = if fluid.density > 100.0 { 6.2 } else { 0.71 };
        let k_fluid = (fluid.density * cp_fluid * fluid.kinematic_viscosity / pr_fluid).max(0.01);

        let mut grid = Self {
            dims,
            origin: project.domain.min,
            dx,
            cell_type: vec![CELL_FLUID; total],
            part_index: vec![u16::MAX; total],
            prescribed_vel: vec![[0.0; 3]; total],
            outlet_gauge_pa: vec![0.0; total],
            porous_loss: vec![0.0; total],
            porous_c2: vec![[0.0; 3]; total],
            fan_pq: vec![[0.0; 2]; total],
            fan_pq_lut: vec![[0.9375, 0.75, 0.4375, 0.0]; total],
            fan_swirl_vel: vec![[0.0; 3]; total],
            initial_alpha: vec![0.0; total],
            species_source_ppm_s: vec![0.0; total],
            solid_sdf_dx: vec![2.0; total],
            thermal_mode: vec![THERMAL_MODE_FLUID; total],
            thermal_k_w_mk: vec![k_fluid; total],
            thermal_power_or_temp: vec![project.domain.ambient_temp_c; total],
        };

        // 1. Apply outer domain boundary conditions on the 6 faces.
        apply_domain_boundaries(&mut grid, &project.domain);
        for i in 0..total {
            if grid.cell_type[i] == CELL_SOLID || grid.cell_type[i] == CELL_MOVING_WALL {
                grid.thermal_mode[i] = THERMAL_MODE_FIXED_T;
                grid.thermal_power_or_temp[i] = project.domain.ambient_temp_c;
            }
        }

        // 2. Voxelize each visible scene part in order.
        for (p_idx, part) in project.parts.iter().enumerate() {
            if !part.visible {
                continue;
            }
            let mut mask = voxelize_shape(&part.shape, dims, grid.origin, dx);
            if project.domain.auto_heal_cad && matches!(part.shape, PartShape::TriMesh { .. }) {
                heal_cad_micro_pinholes(&mut mask, dims);
            }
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

            for (i, &inside) in mask.iter().enumerate() {
                if !inside {
                    continue;
                }
                match &part.role {
                    PartRole::SolidObstacle { .. } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_SOLID;
                        grid.prescribed_vel[i] = [0.0; 3];
                        grid.porous_loss[i] = 0.0;
                        grid.porous_c2[i] = [0.0; 3];
                        match &part.thermal {
                            PartThermal::DefaultRole => {
                                grid.thermal_mode[i] = THERMAL_MODE_FIXED_T;
                                grid.thermal_k_w_mk[i] = 167.0;
                                grid.thermal_power_or_temp[i] = project.domain.heat_source_temp_c;
                            }
                            PartThermal::FixedTempC { temp_c } => {
                                grid.thermal_mode[i] = THERMAL_MODE_FIXED_T;
                                grid.thermal_k_w_mk[i] = 167.0;
                                grid.thermal_power_or_temp[i] = *temp_c;
                            }
                            PartThermal::PowerWatts {
                                watts, material_id, ..
                            } => {
                                let mat = find_solid(material_id);
                                grid.thermal_mode[i] = THERMAL_MODE_CHT_SOLID;
                                grid.thermal_k_w_mk[i] = mat.thermal_conductivity_w_mk.max(0.05);
                                grid.thermal_power_or_temp[i] =
                                    (*watts).max(0.0) / (voxel_count as f32);
                            }
                            PartThermal::ConductingSolid { material_id } => {
                                let mat = find_solid(material_id);
                                grid.thermal_mode[i] = THERMAL_MODE_CHT_SOLID;
                                grid.thermal_k_w_mk[i] = mat.thermal_conductivity_w_mk.max(0.05);
                                grid.thermal_power_or_temp[i] = 0.0;
                            }
                        }
                    }
                    PartRole::SupplyFan { velocity } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_INLET;
                        grid.prescribed_vel[i] = *velocity;
                        grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                    }
                    PartRole::AxialFan {
                        axis,
                        max_pressure_pa,
                        max_flow_m3s,
                        rpm,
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
                        let q_max_eff = max_flow_m3s.max(1e-5);
                        let p_max_eff = max_pressure_pa.max(0.1);
                        let u_max = (q_max_eff / disk_area).clamp(0.2, 80.0);
                        let a_max = (p_max_eff / (fluid.density * disk_len)).max(0.0);

                        let lut = if part.fan_curve_pts.len() >= 2 {
                            [0.25f32, 0.50, 0.75, 1.00].map(|f| {
                                (eval_fan_pq_pressure(
                                    &part.fan_curve_pts,
                                    f * q_max_eff,
                                    p_max_eff,
                                    q_max_eff,
                                ) / p_max_eff)
                                    .clamp(-0.5, 1.2)
                            })
                        } else {
                            [0.9375, 0.75, 0.4375, 0.0]
                        };

                        // Tangential swirl velocity from blade rotation `omega × r_perp` (slip factor 0.26)
                        let omega_rad_s = rpm * std::f32::consts::TAU / 60.0;
                        let rel = cell_pos - part_center;
                        let r_perp = rel - ax_unit * rel.dot(ax_unit);
                        let swirl = (ax_unit * omega_rad_s).cross(r_perp) * 0.26;

                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_FAN_DISK;
                        grid.prescribed_vel[i] = ax_unit.to_array();
                        grid.fan_pq[i] = [a_max, u_max];
                        grid.fan_pq_lut[i] = lut;
                        grid.fan_swirl_vel[i] = swirl.to_array();
                        grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                    }
                    PartRole::ExhaustVent { gauge_pa } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_OUTLET;
                        grid.prescribed_vel[i] = [0.0; 3];
                        grid.outlet_gauge_pa[i] = *gauge_pa;
                        grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                    }
                    PartRole::PorousFilter { loss_coeff } => {
                        grid.part_index[i] = p_idx.min(u16::MAX as usize - 1) as u16;
                        grid.cell_type[i] = CELL_POROUS;
                        grid.porous_loss[i] = *loss_coeff;
                        grid.porous_c2[i] = part.porous_inertial_c2;
                        grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                    }
                    PartRole::LiquidRegion => {
                        if grid.cell_type[i] != CELL_SOLID {
                            grid.initial_alpha[i] = 1.0;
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

            if matches!(part.role, PartRole::SolidObstacle { .. }) {
                accumulate_solid_sdf(&mut grid, &part.shape);
            }
        }

        // 3. Enforce exact sign consistency for solid_sdf_dx (halfway ±0.5 on outer domain walls)
        for i in 0..total {
            if grid.cell_type[i] == CELL_SOLID || grid.cell_type[i] == CELL_MOVING_WALL {
                if grid.part_index[i] == u16::MAX {
                    grid.solid_sdf_dx[i] = -0.5;
                } else {
                    grid.solid_sdf_dx[i] = grid.solid_sdf_dx[i].min(-0.02);
                }
            } else {
                grid.solid_sdf_dx[i] = grid.solid_sdf_dx[i].clamp(0.02, 2.0);
            }
        }
        // Set halfway +0.5 distance on fluid cells bordering flat outer domain walls
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = grid.idx(ix, iy, iz);
                    if grid.cell_type[i] == CELL_SOLID || grid.cell_type[i] == CELL_MOVING_WALL {
                        continue;
                    }
                    let is_outer_wall = |nb_idx: usize| {
                        (grid.cell_type[nb_idx] == CELL_SOLID
                            || grid.cell_type[nb_idx] == CELL_MOVING_WALL)
                            && grid.part_index[nb_idx] == u16::MAX
                    };
                    let borders_outer_wall = (ix > 0 && is_outer_wall(grid.idx(ix - 1, iy, iz)))
                        || (ix + 1 < nx && is_outer_wall(grid.idx(ix + 1, iy, iz)))
                        || (iy > 0 && is_outer_wall(grid.idx(ix, iy - 1, iz)))
                        || (iy + 1 < ny && is_outer_wall(grid.idx(ix, iy + 1, iz)))
                        || (iz > 0 && is_outer_wall(grid.idx(ix, iy, iz - 1)))
                        || (iz + 1 < nz && is_outer_wall(grid.idx(ix, iy, iz + 1)));
                    if borders_outer_wall {
                        grid.solid_sdf_dx[i] = grid.solid_sdf_dx[i].min(0.5);
                    }
                }
            }
        }

        grid
    }
}

/// Seals sub-voxel pinhole leaks (`<= 1 dx` isolated cracks) in dirty non-watertight CAD meshes
/// without thickening sharp external edges.
fn heal_cad_micro_pinholes(mask: &mut [bool], dims: [usize; 3]) {
    let [nx, ny, nz] = dims;
    if nx < 3 || ny < 3 || nz < 3 {
        return;
    }
    let snap = mask.to_vec();
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    for iz in 1..nz - 1 {
        for iy in 1..ny - 1 {
            for ix in 1..nx - 1 {
                let i = idx(ix, iy, iz);
                if snap[i] {
                    continue;
                }
                let solid_nbs = usize::from(snap[idx(ix - 1, iy, iz)])
                    + usize::from(snap[idx(ix + 1, iy, iz)])
                    + usize::from(snap[idx(ix, iy - 1, iz)])
                    + usize::from(snap[idx(ix, iy + 1, iz)])
                    + usize::from(snap[idx(ix, iy, iz - 1)])
                    + usize::from(snap[idx(ix, iy, iz + 1)]);
                // Seal pinhole when 5+ of 6 neighbors are solid, OR opposite pairs along 2 axes are solid
                let opp_pairs = usize::from(snap[idx(ix - 1, iy, iz)] && snap[idx(ix + 1, iy, iz)])
                    + usize::from(snap[idx(ix, iy - 1, iz)] && snap[idx(ix, iy + 1, iz)])
                    + usize::from(snap[idx(ix, iy, iz - 1)] && snap[idx(ix, iy, iz + 1)]);
                if solid_nbs >= 5 || (opp_pairs >= 2 && solid_nbs >= 4) {
                    mask[i] = true;
                }
            }
        }
    }
}

/// Evaluates analytical sub-voxel signed distance (in units of `dx`) around a solid obstacle
/// so curved boundaries (`Sphere`, `Cylinder`, slanted `TriMesh`) get Bouzidi (2001) interpolation.
fn accumulate_solid_sdf(grid: &mut VoxelGrid, shape: &PartShape) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let (lo, hi) = shape.bounds();
    let pad = 2.0 * dx;
    let x0 = (((lo[0] - pad - grid.origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1)
        as usize;
    let x1 = (((hi[0] + pad - grid.origin[0]) / dx).ceil() as isize).clamp(0, nx as isize) as usize;
    let y0 = (((lo[1] - pad - grid.origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1)
        as usize;
    let y1 = (((hi[1] + pad - grid.origin[1]) / dx).ceil() as isize).clamp(0, ny as isize) as usize;
    let z0 = (((lo[2] - pad - grid.origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1)
        as usize;
    let z1 = (((hi[2] + pad - grid.origin[2]) / dx).ceil() as isize).clamp(0, nz as isize) as usize;

    match shape {
        PartShape::Sphere { center, radius } => {
            let c = Vec3::from_array(*center);
            let r = *radius;
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let p = Vec3::from_array(grid.cell_center(ix, iy, iz));
                        let sd_dx = ((p - c).length() - r) / dx;
                        let idx = grid.idx(ix, iy, iz);
                        grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(sd_dx);
                    }
                }
            }
        }
        PartShape::Cylinder {
            center_a,
            center_b,
            radius,
        } => {
            let a = Vec3::from_array(*center_a);
            let b = Vec3::from_array(*center_b);
            let ab = b - a;
            let len = ab.length().max(1e-6);
            let ax = ab / len;
            let mid = 0.5 * (a + b);
            let half_h = 0.5 * len;
            let r = *radius;
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let p = Vec3::from_array(grid.cell_center(ix, iy, iz)) - mid;
                        let h_proj = p.dot(ax).abs() - half_h;
                        let r_proj = (p - ax * p.dot(ax)).length() - r;
                        let out_d = h_proj.max(0.0).hypot(r_proj.max(0.0));
                        let in_d = h_proj.max(r_proj).min(0.0);
                        let sd_dx = (out_d + in_d) / dx;
                        let idx = grid.idx(ix, iy, iz);
                        grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(sd_dx);
                    }
                }
            }
        }
        PartShape::Box { min, max } => {
            let c = Vec3::new(
                0.5 * (min[0] + max[0]),
                0.5 * (min[1] + max[1]),
                0.5 * (min[2] + max[2]),
            );
            let he = Vec3::new(
                0.5 * (max[0] - min[0]),
                0.5 * (max[1] - min[1]),
                0.5 * (max[2] - min[2]),
            );
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let q = (Vec3::from_array(grid.cell_center(ix, iy, iz)) - c).abs() - he;
                        let out_d = q.max(Vec3::ZERO).length();
                        let in_d = q.x.max(q.y.max(q.z)).min(0.0);
                        let sd_dx = (out_d + in_d) / dx;
                        let idx = grid.idx(ix, iy, iz);
                        grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(sd_dx);
                    }
                }
            }
        }
        PartShape::TriMesh {
            vertices, indices, ..
        } => {
            // Evaluate exact unsigned distance to nearby triangles on surface-adjacent band cells
            let tris: Vec<[Vec3; 3]> = indices
                .iter()
                .filter_map(|t| {
                    let a = vertices.get(t[0] as usize)?;
                    let b = vertices.get(t[1] as usize)?;
                    let c = vertices.get(t[2] as usize)?;
                    Some([Vec3::from_array(*a), Vec3::from_array(*b), Vec3::from_array(*c)])
                })
                .collect();
            if tris.is_empty() || tris.len() > 20_000 {
                // For very dense meshes, keep halfway ±0.5 SDF to maintain instant voxelization speed
                for iz in z0..z1 {
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            let idx = grid.idx(ix, iy, iz);
                            if grid.cell_type[idx] == CELL_SOLID {
                                grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(-0.5);
                            }
                        }
                    }
                }
                return;
            }
            for iz in z0..z1 {
                for iy in y0..y1 {
                    for ix in x0..x1 {
                        let idx = grid.idx(ix, iy, iz);
                        let is_solid = grid.cell_type[idx] == CELL_SOLID;
                        // Only compute triangle distance on boundary-adjacent band (solid or touching solid)
                        let mut near_interface = false;
                        for (ox, oy, oz) in [
                            (-1isize, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ] {
                            let nx_i = ix as isize + ox;
                            let ny_i = iy as isize + oy;
                            let nz_i = iz as isize + oz;
                            if nx_i >= 0
                                && nx_i < nx as isize
                                && ny_i >= 0
                                && ny_i < ny as isize
                                && nz_i >= 0
                                && nz_i < nz as isize
                            {
                                let nb = grid.idx(nx_i as usize, ny_i as usize, nz_i as usize);
                                if (grid.cell_type[nb] == CELL_SOLID) != is_solid {
                                    near_interface = true;
                                    break;
                                }
                            }
                        }
                        if !near_interface {
                            if is_solid {
                                grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(-0.5);
                            }
                            continue;
                        }
                        let p = Vec3::from_array(grid.cell_center(ix, iy, iz));
                        let mut best_d2 = (2.0 * dx) * (2.0 * dx);
                        for tri in &tris {
                            let d2 = point_tri_dist_sq(p, tri[0], tri[1], tri[2]);
                            if d2 < best_d2 {
                                best_d2 = d2;
                            }
                        }
                        let dist_dx = best_d2.sqrt() / dx;
                        let signed_dx = if is_solid { -dist_dx } else { dist_dx };
                        grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(signed_dx);
                    }
                }
            }
        }
    }
}

fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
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
        let v = d1 / (d1 - d3).max(1e-12);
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
        let w = d2 / (d2 - d6).max(1e-12);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

fn apply_domain_boundaries(grid: &mut VoxelGrid, domain: &DomainConfig) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let z_ground = domain.min[2];

    let face_area = |face: FaceId| -> f32 {
        let cells = match face {
            FaceId::MinX | FaceId::MaxX => ny * nz,
            FaceId::MinY | FaceId::MaxY => nx * nz,
            FaceId::MinZ | FaceId::MaxZ => nx * ny,
        };
        (cells as f32 * dx * dx).max(dx * dx)
    };

    let mut apply_cell = |ix: usize, iy: usize, iz: usize, face: FaceId, bc: &FaceBoundary| {
        let i = grid.idx(ix, iy, iz);
        let nrm = face.inward_normal();
        match bc {
            FaceBoundary::VelocityInlet { velocity } => {
                grid.cell_type[i] = CELL_INLET;
                grid.prescribed_vel[i] = *velocity;
            }
            FaceBoundary::VolumeFlowInlet { flow_m3_s, .. } => {
                let speed = (*flow_m3_s / face_area(face)).clamp(0.0, 120.0);
                grid.cell_type[i] = CELL_INLET;
                grid.prescribed_vel[i] = [nrm[0] * speed, nrm[1] * speed, nrm[2] * speed];
            }
            FaceBoundary::AblWindInlet {
                ref_speed_m_s,
                ref_height_m,
                terrain,
            } => {
                let z_cell = grid.origin[2] + (iz as f32 + 0.5) * dx;
                let z_rel = (z_cell - z_ground).max(0.25 * dx);
                let factor = (z_rel / ref_height_m.max(0.1))
                    .powf(terrain.exponent())
                    .clamp(0.08, 2.25);
                let speed = (ref_speed_m_s * factor).clamp(0.0, 120.0);
                grid.cell_type[i] = CELL_INLET;
                grid.prescribed_vel[i] = [nrm[0] * speed, nrm[1] * speed, nrm[2] * speed];
            }
            FaceBoundary::PressureOutlet { gauge_pa } => {
                grid.cell_type[i] = CELL_OUTLET;
                grid.outlet_gauge_pa[i] = *gauge_pa;
            }
            FaceBoundary::OpenVent => {
                grid.cell_type[i] = CELL_OUTLET;
                grid.outlet_gauge_pa[i] = 0.0;
            }
            FaceBoundary::NoSlipWall => {
                grid.cell_type[i] = CELL_SOLID;
            }
            FaceBoundary::MovingWall { velocity } => {
                grid.cell_type[i] = CELL_MOVING_WALL;
                grid.prescribed_vel[i] = *velocity;
            }
            FaceBoundary::FreeSlipSymmetry => {
                // Handled in LBM streaming as specular reflection; remains fluid cell!
            }
        }
    };

    // Apply walls/symmetry first, then inlets/outlets last so corner edges favour open flow.
    for pass in 0..2 {
        let is_open = |bc: &FaceBoundary| bc.is_inflow() || bc.is_outlet();

        for iz in 0..nz {
            for iy in 0..ny {
                if is_open(&domain.boundaries.min_x) == (pass == 1) {
                    apply_cell(0, iy, iz, FaceId::MinX, &domain.boundaries.min_x);
                }
                if is_open(&domain.boundaries.max_x) == (pass == 1) {
                    apply_cell(nx - 1, iy, iz, FaceId::MaxX, &domain.boundaries.max_x);
                }
            }
        }
        for iz in 0..nz {
            for ix in 0..nx {
                if is_open(&domain.boundaries.min_y) == (pass == 1) {
                    apply_cell(ix, 0, iz, FaceId::MinY, &domain.boundaries.min_y);
                }
                if is_open(&domain.boundaries.max_y) == (pass == 1) {
                    apply_cell(ix, ny - 1, iz, FaceId::MaxY, &domain.boundaries.max_y);
                }
            }
        }
        for iy in 0..ny {
            for ix in 0..nx {
                if is_open(&domain.boundaries.min_z) == (pass == 1) {
                    apply_cell(ix, iy, 0, FaceId::MinZ, &domain.boundaries.min_z);
                }
                if is_open(&domain.boundaries.max_z) == (pass == 1) {
                    apply_cell(ix, iy, nz - 1, FaceId::MaxZ, &domain.boundaries.max_z);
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
    let e1 = b - a;
    let e2 = c - a;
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
    let v = qvec.x * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(e2.dot(qvec) * inv_det)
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
