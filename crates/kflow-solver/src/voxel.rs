//! High-Precision 3D Voxelizer, Flat-BVH CAD Preprocessor, Link-Wise Ray-Surface `q_k`,
//! Zero-Bloat Thin-Plate `Cut-Link` Baffles, Multiple Reference Frame (`MRF`), and
//! De-Staircased Surface Force Quadrature Patches.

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

/// Unified 27-velocity lattice table (`0..19` identical to `D3Q19`, `19..27` the 8 3D corners).
pub const Q27: usize = 27;

pub const D3Q27_C: [[i32; 3]; Q27] = [
    [0, 0, 0],
    // 1..=6: Axial links (|c|² = 1)
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    // 7..=18: 2D face-diagonal links (|c|² = 2)
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
    // 19..=26: 3D space-diagonal corners (|c|² = 3)
    [1, 1, 1],
    [-1, -1, -1],
    [1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [-1, 1, -1],
    [1, -1, -1],
    [-1, 1, 1],
];

pub const D3Q27_OPP: [usize; Q27] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26,
    25,
];

pub const D3Q27_W: [f32; Q27] = [
    8.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
];

#[inline]
pub fn encode_link_q(q: f32) -> u8 {
    (q.clamp(0.01, 0.99) * 255.0).round().clamp(1.0, 254.0) as u8
}

#[inline]
pub fn decode_link_q(byte: u8) -> f32 {
    if byte == 0 {
        0.5
    } else {
        (byte as f32 / 255.0).clamp(0.01, 0.99)
    }
}

/// De-staircased surface quadrature element on a solid obstacle or thin baffle (`Sphere`, `Cylinder`, `Box`, `TriMesh`).
/// Eliminates the `4/π ≈ 1.273×` voxel staircase area inflation during aerodynamic pressure & shear integration.
#[derive(Clone, Copy, Debug)]
pub struct AeroSurfacePatch {
    pub part_idx: u16,
    /// Patch surface centroid `[x, y, z]` in world metres.
    pub pos: [f32; 3],
    /// Outward unit normal `[nx, ny, nz]` pointing from solid surface into fluid.
    pub normal: [f32; 3],
    /// Exact geometric patch area `[m²]`.
    pub area_m2: f32,
    /// Local wall velocity `[ux, uy, uz]` `[m/s]` (`[0,0,0]` for stationary parts, `ω × r` inside `RotatingZoneMrf`).
    pub wall_vel: [f32; 3],
    /// True if patch is a zero-thickness double-sided thin baffle / open CAD shell (`Δp = p_+ - p_-`).
    pub double_sided: bool,
}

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
    pub fan_pq_lut: Vec<[f32; 4]>,
    /// Per-cell tangential swirl target velocity `[vx, vy, vz]` [m/s] for `CELL_FAN_DISK`.
    pub fan_swirl_vel: Vec<[f32; 3]>,
    /// Initial VOF liquid volume fraction `α ∈ [0, 1]` (`1.0` inside `LiquidRegion`).
    pub initial_alpha: Vec<f32>,
    /// Volumetric species / CO₂ source `[ppm / s]` inside `SpeciesSource` zones.
    pub species_source_ppm_s: Vec<f32>,
    /// Sub-voxel signed distance to nearest solid obstacle wall in units of `dx` (`> 0` in fluid, `< 0` inside solid).
    pub solid_sdf_dx: Vec<f32>,
    /// Exact directional wall intersection fraction `q_k ∈ (0, 1)` along `D3Q27_C[1..=26]` (`0` = default halfway `0.5`).
    pub link_q: Vec<[u8; 26]>,
    /// Bitmask (`bit k` for `k = 1..=26`) of outgoing lattice links blocked by zero-bloat thin plates / open CAD shells.
    pub cut_links: Vec<u32>,
    /// `part_index` owning `cut_links` on this cell (`u16::MAX` if none).
    pub cut_part_index: Vec<u16>,
    /// Absorbing outlet sponge profile `σ(x) ∈ [0, 1]` over `outlet_sponge_cells` upstream of pressure outlets.
    pub sponge_sigma: Vec<f32>,
    /// Thermal classification (`THERMAL_MODE_FLUID`, `THERMAL_MODE_FIXED_T`, `THERMAL_MODE_CHT_SOLID`).
    pub thermal_mode: Vec<u8>,
    /// Thermal conductivity `k` [W/(m·K)] for CHT solids (or fluid molecular `k_f`).
    pub thermal_k_w_mk: Vec<f32>,
    /// Per-voxel heat generation `[W]` for `THERMAL_MODE_CHT_SOLID`, or fixed `T [°C]` for `THERMAL_MODE_FIXED_T`.
    pub thermal_power_or_temp: Vec<f32>,
    /// Surface infrared emissivity `ε ∈ [0, 1]` on solid parts for Stefan-Boltzmann radiation.
    pub part_emissivity: Vec<f32>,
    /// Solid-to-solid TIM contact thermal resistance `[°C·cm²/W]` across dissimilar `part_index` interfaces.
    pub part_tim_cm2_kw: Vec<f32>,
    /// Local rotating-frame angular velocity `ω` `[rad/s]` for fluid cells inside `PartRole::RotatingZoneMrf`.
    pub mrf_omega: Vec<[f32; 3]>,
    /// Local rotating-frame entrainment velocity `ω × (r - r_0)` `[m/s]` for fluid cells inside `PartRole::RotatingZoneMrf`.
    pub mrf_vel: Vec<[f32; 3]>,
    /// Precomputed de-staircased surface quadrature patches across all visible solid obstacles & thin baffles.
    pub aero_patches: Vec<AeroSurfacePatch>,
}

/// Cache-coherent flat Bounding Volume Hierarchy (`FlatBvh`) for arbitrary high-poly `TriMesh` CAD models.
#[derive(Clone, Debug)]
pub struct FlatBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
}

#[derive(Clone, Copy, Debug)]
struct BvhTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    centroid: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    /// For leaf (`tri_count > 0`): start index into `tris`. For internal (`tri_count == 0`): left child index.
    left_or_start: u32,
    /// For internal (`tri_count == 0`): right child index.
    right_child: u32,
    tri_count: u32,
}

impl FlatBvh {
    pub fn build(vertices: &[[f32; 3]], indices: &[[u32; 3]]) -> Self {
        let mut tris = Vec::with_capacity(indices.len());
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
            if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                continue;
            }
            if (b - a).cross(c - a).length_squared() < 1e-20 {
                continue;
            }
            let aabb_min = a.min(b).min(c);
            let aabb_max = a.max(b).max(c);
            let centroid = (a + b + c) * (1.0 / 3.0);
            tris.push(BvhTri {
                a,
                b,
                c,
                centroid,
                aabb_min,
                aabb_max,
            });
        }
        if tris.is_empty() {
            return Self {
                tris,
                nodes: Vec::new(),
            };
        }
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        let total_tris = tris.len();
        Self::build_recursive(&mut tris, &mut nodes, 0, total_tris, 0);
        Self { tris, nodes }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn build_recursive(
        tris: &mut [BvhTri],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
        depth: u32,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut cent_min = Vec3::splat(f32::INFINITY);
        let mut cent_max = Vec3::splat(f32::NEG_INFINITY);
        for t in &tris[start..end] {
            aabb_min = aabb_min.min(t.aabb_min);
            aabb_max = aabb_max.max(t.aabb_max);
            cent_min = cent_min.min(t.centroid);
            cent_max = cent_max.max(t.centroid);
        }
        let count = end - start;
        nodes.push(BvhNode {
            aabb_min,
            aabb_max,
            left_or_start: start as u32,
            right_child: 0,
            tri_count: count as u32,
        });

        let extent = cent_max - cent_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if count <= 6 || depth >= 26 || extent[axis] <= 1e-9 {
            return node_idx;
        }

        let mid_rel = count / 2;
        tris[start..end].select_nth_unstable_by(mid_rel, |lhs, rhs| {
            lhs.centroid[axis].total_cmp(&rhs.centroid[axis])
        });
        let mid = start + mid_rel;
        let left = Self::build_recursive(tris, nodes, start, mid, depth + 1);
        let right = Self::build_recursive(tris, nodes, mid, end, depth + 1);
        nodes[node_idx as usize].left_or_start = left;
        nodes[node_idx as usize].right_child = right;
        nodes[node_idx as usize].tri_count = 0;
        node_idx
    }

    /// Squared Euclidean distance from point `p` to nearest triangle, bounded by `max_dist_sq`.
    pub fn closest_point_dist_sq(&self, p: Vec3, max_dist_sq: f32) -> f32 {
        if self.nodes.is_empty() {
            return max_dist_sq;
        }
        let mut best = max_dist_sq;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if aabb_point_dist_sq(p, node.aabb_min, node.aabb_max) >= best {
                continue;
            }
            if node.tri_count > 0 {
                let s = node.left_or_start as usize;
                let e = s + node.tri_count as usize;
                for t in &self.tris[s..e] {
                    let d2 = point_tri_dist_sq(p, t.a, t.b, t.c);
                    if d2 < best {
                        best = d2;
                    }
                }
            } else if sp + 2 <= stack.len() {
                let dl = aabb_point_dist_sq(
                    p,
                    self.nodes[node.left_or_start as usize].aabb_min,
                    self.nodes[node.left_or_start as usize].aabb_max,
                );
                let dr = aabb_point_dist_sq(
                    p,
                    self.nodes[node.right_child as usize].aabb_min,
                    self.nodes[node.right_child as usize].aabb_max,
                );
                // Push farther child first so nearer child is popped first
                if dl <= dr {
                    if dr < best {
                        stack[sp] = node.right_child;
                        sp += 1;
                    }
                    if dl < best {
                        stack[sp] = node.left_or_start;
                        sp += 1;
                    }
                } else {
                    if dl < best {
                        stack[sp] = node.left_or_start;
                        sp += 1;
                    }
                    if dr < best {
                        stack[sp] = node.right_child;
                        sp += 1;
                    }
                }
            }
        }
        best
    }

    /// Finds the smallest normalized intersection `t ∈ (0.004, 0.996)` along segment `orig + t * delta`.
    pub fn ray_segment_min_t(&self, orig: Vec3, delta: Vec3) -> Option<f32> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_d = Vec3::new(
            if delta.x.abs() > 1e-12 {
                1.0 / delta.x
            } else {
                1e12_f32.copysign(delta.x)
            },
            if delta.y.abs() > 1e-12 {
                1.0 / delta.y
            } else {
                1e12_f32.copysign(delta.y)
            },
            if delta.z.abs() > 1e-12 {
                1.0 / delta.z
            } else {
                1e12_f32.copysign(delta.z)
            },
        );
        let mut best_t = 0.996f32;
        let mut hit = false;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !ray_aabb_intersects(orig, inv_d, node.aabb_min, node.aabb_max, best_t) {
                continue;
            }
            if node.tri_count > 0 {
                let s = node.left_or_start as usize;
                let e = s + node.tri_count as usize;
                for t in &self.tris[s..e] {
                    if let Some(th) = ray_segment_triangle(orig, delta, t.a, t.b, t.c) {
                        if th > 0.004 && th < best_t {
                            best_t = th;
                            hit = true;
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_child;
                stack[sp + 1] = node.left_or_start;
                sp += 2;
            }
        }
        if hit {
            Some(best_t)
        } else {
            None
        }
    }

    /// Classifies whether point `p` is strictly inside a closed watertight mesh via 3-axis majority ray-parity.
    /// Open single-sheet shells return `false` (`total_hits` odd along rays -> rejected as open sheet).
    pub fn is_inside_closed_mesh(&self, p: Vec3, jitter_eps: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let root = &self.nodes[0];
        if p.x < root.aabb_min.x
            || p.x > root.aabb_max.x
            || p.y < root.aabb_min.y
            || p.y > root.aabb_max.y
            || p.z < root.aabb_min.z
            || p.z > root.aabb_max.z
        {
            return false;
        }
        let dirs = [
            Vec3::new(1.0, 0.001_37, -0.000_91),
            Vec3::new(-0.001_13, 1.0, 0.001_49),
            Vec3::new(0.000_83, -0.001_27, 1.0),
        ];
        let span = (root.aabb_max - root.aabb_min).length() * 2.5 + 1.0;
        let mut inside_votes = 0usize;
        let mut closed_votes = 0usize;

        for (ax, &dir_unit) in dirs.iter().enumerate() {
            let p_jit = p + Vec3::new(
                jitter_eps * 0.31 * ((ax + 1) as f32),
                -jitter_eps * 0.23 * ((ax + 1) as f32),
                jitter_eps * 0.19 * ((ax + 1) as f32),
            );
            let fwd = self.count_ray_hits(p_jit, dir_unit * span);
            let bwd = self.count_ray_hits(p_jit, -dir_unit * span);
            let total = fwd + bwd;
            if total >= 2 && total % 2 == 0 {
                closed_votes += 1;
                if fwd % 2 == 1 {
                    inside_votes += 1;
                }
            }
        }
        closed_votes >= 2 && inside_votes * 2 > closed_votes
    }

    fn count_ray_hits(&self, orig: Vec3, delta: Vec3) -> usize {
        let inv_d = Vec3::new(
            if delta.x.abs() > 1e-12 {
                1.0 / delta.x
            } else {
                1e12_f32.copysign(delta.x)
            },
            if delta.y.abs() > 1e-12 {
                1.0 / delta.y
            } else {
                1e12_f32.copysign(delta.y)
            },
            if delta.z.abs() > 1e-12 {
                1.0 / delta.z
            } else {
                1e12_f32.copysign(delta.z)
            },
        );
        let mut count = 0usize;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !ray_aabb_intersects(orig, inv_d, node.aabb_min, node.aabb_max, 1.0) {
                continue;
            }
            if node.tri_count > 0 {
                let s = node.left_or_start as usize;
                let e = s + node.tri_count as usize;
                for t in &self.tris[s..e] {
                    if let Some(th) = ray_segment_triangle(orig, delta, t.a, t.b, t.c) {
                        if th > 1e-6 && th < 1.0 {
                            count += 1;
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_child;
                stack[sp + 1] = node.left_or_start;
                sp += 2;
            }
        }
        count
    }
}

#[inline]
fn aabb_point_dist_sq(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    let clamped = p.clamp(lo, hi);
    (p - clamped).length_squared()
}

#[inline]
fn ray_aabb_intersects(orig: Vec3, inv_d: Vec3, lo: Vec3, hi: Vec3, t_max: f32) -> bool {
    let t1 = (lo - orig) * inv_d;
    let t2 = (hi - orig) * inv_d;
    let tmin = t1.min(t2);
    let tmax = t1.max(t2);
    let enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let exit = tmax.x.min(tmax.y).min(tmax.z).min(t_max);
    enter <= exit + 1e-6
}

#[inline]
fn ray_segment_triangle(orig: Vec3, delta: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = delta.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = orig - a;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = delta.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if (0.0..=1.0).contains(&t) {
        Some(t)
    } else {
        None
    }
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
            link_q: vec![[0u8; 26]; total],
            cut_links: vec![0u32; total],
            cut_part_index: vec![u16::MAX; total],
            sponge_sigma: vec![0.0; total],
            thermal_mode: vec![THERMAL_MODE_FLUID; total],
            thermal_k_w_mk: vec![k_fluid; total],
            thermal_power_or_temp: vec![project.domain.ambient_temp_c; total],
            part_emissivity: vec![0.85; total],
            part_tim_cm2_kw: vec![0.0; total],
            mrf_omega: vec![[0.0; 3]; total],
            mrf_vel: vec![[0.0; 3]; total],
            aero_patches: Vec::new(),
        };

        // 1. Apply outer domain boundary conditions on the 6 faces.
        apply_domain_boundaries(&mut grid, &project.domain);
        for i in 0..total {
            if grid.cell_type[i] == CELL_SOLID || grid.cell_type[i] == CELL_MOVING_WALL {
                grid.thermal_mode[i] = THERMAL_MODE_FIXED_T;
                grid.thermal_power_or_temp[i] = project.domain.ambient_temp_c;
            }
        }

        // Pre-build FlatBvh once per TriMesh part so voxelization, SDF, link_q, cut_links, and surface patches share it.
        let part_bvhs: Vec<Option<FlatBvh>> = project
            .parts
            .iter()
            .map(|p| {
                if !p.visible {
                    return None;
                }
                if let PartShape::TriMesh {
                    vertices, indices, ..
                } = &p.shape
                {
                    Some(FlatBvh::build(vertices, indices))
                } else {
                    None
                }
            })
            .collect();

        // 2. Voxelize each visible non-MRF scene part in order.
        for (p_idx, part) in project.parts.iter().enumerate() {
            if !part.visible || matches!(part.role, PartRole::RotatingZoneMrf { .. }) {
                continue;
            }
            let p_u16 = p_idx.min(u16::MAX as usize - 1) as u16;
            let bvh_opt = part_bvhs[p_idx].as_ref();
            let is_solid_obstacle = matches!(part.role, PartRole::SolidObstacle { .. });
            let needs_cht_voxels = matches!(
                part.thermal,
                PartThermal::PowerWatts { .. } | PartThermal::ConductingSolid { .. }
            );
            let zero_bloat_baffle = part.thin_baffle && is_solid_obstacle && !needs_cht_voxels;

            let mut mask = if zero_bloat_baffle {
                vec![false; total]
            } else {
                voxelize_shape(
                    &part.shape,
                    bvh_opt,
                    dims,
                    grid.origin,
                    dx,
                    !is_solid_obstacle || needs_cht_voxels,
                )
            };

            if !zero_bloat_baffle
                && project.domain.auto_heal_cad
                && matches!(part.shape, PartShape::TriMesh { .. })
            {
                heal_cad_micro_pinholes(&mut mask, dims);
            }

            let voxel_count: usize = mask.iter().map(|&b| usize::from(b)).sum();
            let total_part_vol = (voxel_count.max(1) as f32) * dx * dx * dx;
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

            if voxel_count > 0 {
                for (i, &inside) in mask.iter().enumerate() {
                    if !inside {
                        continue;
                    }
                    match &part.role {
                        PartRole::SolidObstacle { .. } => {
                            grid.part_index[i] = p_u16;
                            grid.cell_type[i] = CELL_SOLID;
                            grid.prescribed_vel[i] = [0.0; 3];
                            grid.porous_loss[i] = 0.0;
                            grid.porous_c2[i] = [0.0; 3];
                            grid.part_emissivity[i] = part.emissivity.clamp(0.0, 1.0);
                            grid.part_tim_cm2_kw[i] = part.contact_resistance_cm2_kw.max(0.0);
                            match &part.thermal {
                                PartThermal::DefaultRole => {
                                    grid.thermal_mode[i] = THERMAL_MODE_FIXED_T;
                                    grid.thermal_k_w_mk[i] = 167.0;
                                    grid.thermal_power_or_temp[i] =
                                        project.domain.heat_source_temp_c;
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
                                    grid.thermal_k_w_mk[i] =
                                        mat.thermal_conductivity_w_mk.max(0.05);
                                    grid.thermal_power_or_temp[i] =
                                        (*watts).max(0.0) / (voxel_count as f32);
                                }
                                PartThermal::ConductingSolid { material_id } => {
                                    let mat = find_solid(material_id);
                                    grid.thermal_mode[i] = THERMAL_MODE_CHT_SOLID;
                                    grid.thermal_k_w_mk[i] =
                                        mat.thermal_conductivity_w_mk.max(0.05);
                                    grid.thermal_power_or_temp[i] = 0.0;
                                }
                            }
                        }
                        PartRole::SupplyFan { velocity } => {
                            grid.part_index[i] = p_u16;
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

                            let omega_rad_s = rpm * std::f32::consts::TAU / 60.0;
                            let rel = cell_pos - part_center;
                            let r_perp = rel - ax_unit * rel.dot(ax_unit);
                            let swirl = (ax_unit * omega_rad_s).cross(r_perp) * 0.26;

                            grid.part_index[i] = p_u16;
                            grid.cell_type[i] = CELL_FAN_DISK;
                            grid.prescribed_vel[i] = ax_unit.to_array();
                            grid.fan_pq[i] = [a_max, u_max];
                            grid.fan_pq_lut[i] = lut;
                            grid.fan_swirl_vel[i] = swirl.to_array();
                            grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                        }
                        PartRole::RotatingZoneMrf { .. } => {}
                        PartRole::ExhaustVent { gauge_pa } => {
                            grid.part_index[i] = p_u16;
                            grid.cell_type[i] = CELL_OUTLET;
                            grid.prescribed_vel[i] = [0.0; 3];
                            grid.outlet_gauge_pa[i] = *gauge_pa;
                            grid.thermal_mode[i] = THERMAL_MODE_FLUID;
                        }
                        PartRole::PorousFilter { loss_coeff } => {
                            grid.part_index[i] = p_u16;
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
            }

            if is_solid_obstacle {
                accumulate_solid_sdf_and_links(
                    &mut grid,
                    &part.shape,
                    bvh_opt,
                    p_u16,
                    part.thin_baffle,
                );
            }
        }

        // 3. Apply `PartRole::RotatingZoneMrf` zones:
        //    - Enclosed `CELL_SOLID` CAD rotor blades become `CELL_MOVING_WALL` with `u_w = ω × (r - r_0)` (preserving `part_index`!)
        //    - Enclosed `CELL_FLUID` voxels get `mrf_omega` & `mrf_vel` for rotating-frame Coriolis wake turning.
        let mut mrf_zones: Vec<(Vec<bool>, Vec3, Vec3)> = Vec::new();
        for (p_idx, part) in project.parts.iter().enumerate() {
            if !part.visible {
                continue;
            }
            let PartRole::RotatingZoneMrf { axis, center, rpm } = &part.role else {
                continue;
            };
            let bvh_opt = part_bvhs[p_idx].as_ref();
            let mask = voxelize_shape(&part.shape, bvh_opt, dims, grid.origin, dx, true);
            let ax_unit = Vec3::from_array(*axis).normalize_or(Vec3::X);
            let omega_vec = ax_unit * (*rpm * std::f32::consts::TAU / 60.0);
            let c_vec = Vec3::from_array(*center);

            for (i, &inside) in mask.iter().enumerate() {
                if !inside {
                    continue;
                }
                let iz = i / (nx * ny);
                let rem = i - iz * (nx * ny);
                let iy = rem / nx;
                let ix = rem - iy * nx;
                let pos = Vec3::from_array(grid.cell_center(ix, iy, iz));
                let u_rot = omega_vec.cross(pos - c_vec).to_array();

                if grid.cell_type[i] == CELL_SOLID && grid.part_index[i] != u16::MAX {
                    grid.cell_type[i] = CELL_MOVING_WALL;
                    grid.prescribed_vel[i] = u_rot;
                } else if grid.cell_type[i] == CELL_FLUID {
                    grid.mrf_omega[i] = omega_vec.to_array();
                    grid.mrf_vel[i] = u_rot;
                }
            }
            mrf_zones.push((mask, omega_vec, c_vec));
        }

        // 4. Enforce exact sign consistency for solid_sdf_dx (halfway ±0.5 on outer domain walls)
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

        // 5. Build smooth sin² absorbing viscosity-sponge band upstream of CELL_OUTLET faces.
        if project.domain.non_reflecting_outlet && project.domain.outlet_sponge_cells > 0 {
            build_outlet_sponge(&mut grid, project.domain.outlet_sponge_cells as usize);
        }

        // 6. Build de-staircased surface quadrature patches (`aero_patches`) for all solid obstacles & thin baffles.
        build_aero_surface_patches(&mut grid, project, &mrf_zones);

        grid
    }
}

/// Populates a smooth `sin²` absorbing sponge weight `sponge_sigma ∈ [0, 1]` over `n_sponge` cells
/// immediately upstream of outer `CELL_OUTLET` domain faces.
fn build_outlet_sponge(grid: &mut VoxelGrid, n_sponge: usize) {
    let [nx, ny, nz] = grid.dims;
    let ns = n_sponge.clamp(1, 12);
    let profile = |dist_cells: usize| -> f32 {
        if dist_cells == 0 || dist_cells > ns {
            return 0.0;
        }
        let s = (ns + 1 - dist_cells) as f32 / (ns as f32);
        let arg = 0.5 * std::f32::consts::PI * s.clamp(0.0, 1.0);
        arg.sin().powi(2)
    };

    for iz in 0..nz {
        for iy in 0..ny {
            if nx > ns + 2 && grid.cell_type[grid.idx(0, iy, iz)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(d, iy, iz);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
            if nx > ns + 2 && grid.cell_type[grid.idx(nx - 1, iy, iz)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(nx - 1 - d, iy, iz);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
        }
    }
    for iz in 0..nz {
        for ix in 0..nx {
            if ny > ns + 2 && grid.cell_type[grid.idx(ix, 0, iz)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(ix, d, iz);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
            if ny > ns + 2 && grid.cell_type[grid.idx(ix, ny - 1, iz)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(ix, ny - 1 - d, iz);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
        }
    }
    for iy in 0..ny {
        for ix in 0..nx {
            if nz > ns + 2 && grid.cell_type[grid.idx(ix, iy, 0)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(ix, iy, d);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
            if nz > ns + 2 && grid.cell_type[grid.idx(ix, iy, nz - 1)] == CELL_OUTLET {
                for d in 1..=ns {
                    let id = grid.idx(ix, iy, nz - 1 - d);
                    if grid.cell_type[id] == CELL_FLUID {
                        grid.sponge_sigma[id] = grid.sponge_sigma[id].max(profile(d));
                    }
                }
            }
        }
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

/// Exact analytical / FlatBvh ray intersection `t ∈ (0.004, 0.996)` along `orig + t * delta`.
fn ray_shape_min_t(
    shape: &PartShape,
    bvh_opt: Option<&FlatBvh>,
    thin_baffle: bool,
    orig: Vec3,
    delta: Vec3,
) -> Option<f32> {
    match shape {
        PartShape::Sphere { center, radius } => {
            let oc = orig - Vec3::from_array(*center);
            let a = delta.length_squared();
            if a < 1e-16 {
                return None;
            }
            let half_b = oc.dot(delta);
            let c = oc.length_squared() - radius * radius;
            let disc = half_b * half_b - a * c;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            let t1 = (-half_b - sq) / a;
            if (0.004..0.996).contains(&t1) {
                return Some(t1);
            }
            let t2 = (-half_b + sq) / a;
            if (0.004..0.996).contains(&t2) {
                return Some(t2);
            }
            None
        }
        PartShape::Cylinder {
            center_a,
            center_b,
            radius,
        } => {
            let pa = Vec3::from_array(*center_a);
            let pb = Vec3::from_array(*center_b);
            let ab = pb - pa;
            let len = ab.length();
            if len < 1e-9 {
                return None;
            }
            let ax = ab / len;
            let m = orig - pa;
            let m_z = m.dot(ax);
            let d_z = delta.dot(ax);
            let m_perp = m - ax * m_z;
            let d_perp = delta - ax * d_z;

            let mut best: Option<f32> = None;
            let mut consider = |t: f32| {
                if (0.004..0.996).contains(&t) && best.is_none_or(|b| t < b) {
                    best = Some(t);
                }
            };

            let a = d_perp.length_squared();
            if a > 1e-14 {
                let half_b = m_perp.dot(d_perp);
                let c = m_perp.length_squared() - radius * radius;
                let disc = half_b * half_b - a * c;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    for t in [(-half_b - sq) / a, (-half_b + sq) / a] {
                        let z = m_z + t * d_z;
                        if z >= -1e-6 && z <= len + 1e-6 {
                            consider(t);
                        }
                    }
                }
            }
            if d_z.abs() > 1e-12 {
                for z_cap in [0.0f32, len] {
                    let t = (z_cap - m_z) / d_z;
                    if (0.004..0.996).contains(&t)
                        && (m_perp + d_perp * t).length_squared() <= radius * radius + 1e-8
                    {
                        consider(t);
                    }
                }
            }
            best
        }
        PartShape::Box { min, max } => {
            if thin_baffle {
                // Intersect zero-thickness mid-plane along thinnest box axis
                let spans = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
                let thin_ax = if spans[0] <= spans[1] && spans[0] <= spans[2] {
                    0
                } else if spans[1] <= spans[2] {
                    1
                } else {
                    2
                };
                if delta[thin_ax].abs() < 1e-12 {
                    return None;
                }
                let mid = 0.5 * (min[thin_ax] + max[thin_ax]);
                let t = (mid - orig[thin_ax]) / delta[thin_ax];
                if !(0.004..0.996).contains(&t) {
                    return None;
                }
                let hit = orig + delta * t;
                for ax in 0..3 {
                    if ax != thin_ax && (hit[ax] < min[ax] - 1e-6 || hit[ax] > max[ax] + 1e-6) {
                        return None;
                    }
                }
                return Some(t);
            }
            let lo = Vec3::from_array(*min);
            let hi = Vec3::from_array(*max);
            let mut t_enter = -f32::INFINITY;
            let mut t_exit = f32::INFINITY;
            for ax in 0..3 {
                if delta[ax].abs() < 1e-12 {
                    if orig[ax] < lo[ax] || orig[ax] > hi[ax] {
                        return None;
                    }
                } else {
                    let inv = 1.0 / delta[ax];
                    let t1 = (lo[ax] - orig[ax]) * inv;
                    let t2 = (hi[ax] - orig[ax]) * inv;
                    t_enter = t_enter.max(t1.min(t2));
                    t_exit = t_exit.min(t1.max(t2));
                }
            }
            if t_enter <= t_exit {
                if (0.004..0.996).contains(&t_enter) {
                    return Some(t_enter);
                }
                if (0.004..0.996).contains(&t_exit) {
                    return Some(t_exit);
                }
            }
            None
        }
        PartShape::TriMesh { .. } => bvh_opt.and_then(|bvh| bvh.ray_segment_min_t(orig, delta)),
    }
}

/// Evaluates analytical / FlatBvh sub-voxel signed distance (`solid_sdf_dx`), exact directional
/// link intersection fractions (`link_q[1..=26]`), and zero-bloat thin-plate `cut_links`.
fn accumulate_solid_sdf_and_links(
    grid: &mut VoxelGrid,
    shape: &PartShape,
    bvh_opt: Option<&FlatBvh>,
    part_idx: u16,
    thin_baffle: bool,
) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let (lo, hi) = shape.bounds();
    let pad = 2.2 * dx;
    let x0 = (((lo[0] - pad - grid.origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1)
        as usize;
    let x1 = (((hi[0] + pad - grid.origin[0]) / dx).ceil() as isize).clamp(0, nx as isize) as usize;
    let y0 = (((lo[1] - pad - grid.origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1)
        as usize;
    let y1 = (((hi[1] + pad - grid.origin[1]) / dx).ceil() as isize).clamp(0, ny as isize) as usize;
    let z0 = (((lo[2] - pad - grid.origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1)
        as usize;
    let z1 = (((hi[2] + pad - grid.origin[2]) / dx).ceil() as isize).clamp(0, nz as isize) as usize;

    // Step A: Signed distance field `solid_sdf_dx` (used by y+, Kader T+, and visualization)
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
                        let in_d = if thin_baffle {
                            0.0
                        } else {
                            q.x.max(q.y.max(q.z)).min(0.0)
                        };
                        let sd_dx = (out_d + in_d) / dx;
                        let idx = grid.idx(ix, iy, iz);
                        grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(sd_dx);
                    }
                }
            }
        }
        PartShape::TriMesh { .. } => {
            if let Some(bvh) = bvh_opt {
                if !bvh.is_empty() {
                    let max_d2 = (2.1 * dx) * (2.1 * dx);
                    for iz in z0..z1 {
                        for iy in y0..y1 {
                            for ix in x0..x1 {
                                let idx = grid.idx(ix, iy, iz);
                                let p = Vec3::from_array(grid.cell_center(ix, iy, iz));
                                let d2 = bvh.closest_point_dist_sq(p, max_d2);
                                if d2 < max_d2 {
                                    let dist_dx = d2.sqrt() / dx;
                                    let signed_dx = if grid.cell_type[idx] == CELL_SOLID {
                                        -dist_dx.max(0.02)
                                    } else {
                                        dist_dx.max(0.02)
                                    };
                                    grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(signed_dx);
                                } else if grid.cell_type[idx] == CELL_SOLID {
                                    grid.solid_sdf_dx[idx] = grid.solid_sdf_dx[idx].min(-0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Step B: Exact link-wise ray-surface `q_k` along all 26 D3Q27 directions + zero-bloat `cut_links`
    let supports_cut_links = thin_baffle || matches!(shape, PartShape::TriMesh { .. });
    for iz in z0..z1 {
        for iy in y0..y1 {
            for ix in x0..x1 {
                let idx = grid.idx(ix, iy, iz);
                if grid.cell_type[idx] == CELL_SOLID || grid.cell_type[idx] == CELL_MOVING_WALL {
                    continue;
                }
                // Fast narrow-band filter: only cells within ~1.85 dx of the surface can intersect a D3Q27 link (|c| <= sqrt(3) ≈ 1.732)
                if grid.solid_sdf_dx[idx] > 1.85 {
                    continue;
                }
                let orig = Vec3::from_array(grid.cell_center(ix, iy, iz));
                for dir in 1..Q27 {
                    let c = D3Q27_C[dir];
                    let nxi = ix as i32 + c[0];
                    let nyi = iy as i32 + c[1];
                    let nzi = iz as i32 + c[2];
                    if nxi < 0
                        || nxi >= nx as i32
                        || nyi < 0
                        || nyi >= ny as i32
                        || nzi < 0
                        || nzi >= nz as i32
                    {
                        continue;
                    }
                    let nb = grid.idx(nxi as usize, nyi as usize, nzi as usize);
                    let nb_solid =
                        grid.cell_type[nb] == CELL_SOLID || grid.cell_type[nb] == CELL_MOVING_WALL;
                    if !nb_solid && !supports_cut_links {
                        continue;
                    }
                    let delta = Vec3::new(c[0] as f32 * dx, c[1] as f32 * dx, c[2] as f32 * dx);
                    if let Some(t) = ray_shape_min_t(shape, bvh_opt, thin_baffle, orig, delta) {
                        let q_enc = encode_link_q(t);
                        let cur = grid.link_q[idx][dir - 1];
                        if cur == 0 || q_enc < cur {
                            grid.link_q[idx][dir - 1] = q_enc;
                        }
                        if !nb_solid && supports_cut_links {
                            grid.cut_links[idx] |= 1u32 << (dir as u32);
                            grid.cut_part_index[idx] = part_idx;
                        }
                    } else if nb_solid && grid.part_index[nb] == part_idx && grid.link_q[idx][dir - 1] == 0 {
                        // Analytical fallback from directional SDF endpoints if tangent/grazing ray missed by ulp
                        let phi_f = grid.solid_sdf_dx[idx].max(0.02);
                        let phi_s = grid.solid_sdf_dx[nb].min(-0.02);
                        grid.link_q[idx][dir - 1] =
                            encode_link_q(phi_f / (phi_f - phi_s).max(1e-4));
                    }
                }
            }
        }
    }
}

/// Builds de-staircased surface quadrature patches (`AeroSurfacePatch`) on the true geometric surface
/// of every visible `SolidObstacle` so aerodynamic drag, lift, side-force, and MRF rotor shaft torque
/// are free of the `4/π` voxel staircase over-count.
fn build_aero_surface_patches(
    grid: &mut VoxelGrid,
    project: &Project,
    mrf_zones: &[(Vec<bool>, Vec3, Vec3)],
) {
    let dx = grid.dx;
    let [nx, ny, nz] = grid.dims;
    let dom_min = project.domain.min;
    let dom_max = project.domain.max;
    let wall_eps = 0.35 * dx;
    let mut patches: Vec<AeroSurfacePatch> = Vec::new();

    let is_on_closed_outer_face = |p: [f32; 3]| -> bool {
        let b = &project.domain.boundaries;
        let closed = |bc: &FaceBoundary| {
            matches!(
                bc,
                FaceBoundary::NoSlipWall
                    | FaceBoundary::MovingWall { .. }
                    | FaceBoundary::FreeSlipSymmetry
            )
        };
        (p[0] <= dom_min[0] + wall_eps && closed(&b.min_x))
            || (p[0] >= dom_max[0] - wall_eps && closed(&b.max_x))
            || (p[1] <= dom_min[1] + wall_eps && closed(&b.min_y))
            || (p[1] >= dom_max[1] - wall_eps && closed(&b.max_y))
            || (p[2] <= dom_min[2] + wall_eps && closed(&b.min_z))
            || (p[2] >= dom_max[2] - wall_eps && closed(&b.max_z))
    };

    let patch_wall_vel = |pos: [f32; 3]| -> [f32; 3] {
        if mrf_zones.is_empty() {
            return [0.0; 3];
        }
        let ix = (((pos[0] - grid.origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1)
            as usize;
        let iy = (((pos[1] - grid.origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1)
            as usize;
        let iz = (((pos[2] - grid.origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1)
            as usize;
        let id = grid.idx(ix, iy, iz);
        for (mask, omega, center) in mrf_zones {
            if mask[id] {
                return omega.cross(Vec3::from_array(pos) - *center).to_array();
            }
        }
        [0.0; 3]
    };

    let fluid_exposed = |pos: [f32; 3], nrm: [f32; 3], own_part: u16| -> bool {
        if pos[0] < dom_min[0] - 1e-5
            || pos[0] > dom_max[0] + 1e-5
            || pos[1] < dom_min[1] - 1e-5
            || pos[1] > dom_max[1] + 1e-5
            || pos[2] < dom_min[2] - 1e-5
            || pos[2] > dom_max[2] + 1e-5
        {
            return false;
        }
        if is_on_closed_outer_face(pos) {
            return false;
        }
        let probe = [
            pos[0] + nrm[0] * 0.85 * dx,
            pos[1] + nrm[1] * 0.85 * dx,
            pos[2] + nrm[2] * 0.85 * dx,
        ];
        let ix = (((probe[0] - grid.origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1)
            as usize;
        let iy = (((probe[1] - grid.origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1)
            as usize;
        let iz = (((probe[2] - grid.origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1)
            as usize;
        let id = grid.idx(ix, iy, iz);
        let ct = grid.cell_type[id];
        if (ct == CELL_SOLID || ct == CELL_MOVING_WALL) && grid.part_index[id] != own_part {
            return false;
        }
        true
    };

    let h_target = (0.65 * dx).max(1e-4);

    for (p_idx, part) in project.parts.iter().enumerate() {
        if !part.visible || !matches!(part.role, PartRole::SolidObstacle { .. }) {
            continue;
        }
        let p_u16 = p_idx.min(u16::MAX as usize - 1) as u16;
        match &part.shape {
            PartShape::Cylinder {
                center_a,
                center_b,
                radius,
            } => {
                let a = Vec3::from_array(*center_a);
                let b = Vec3::from_array(*center_b);
                let ab = b - a;
                let len = ab.length();
                if len < 1e-7 || *radius < 1e-7 {
                    continue;
                }
                let ax = ab / len;
                let ref_v = if ax.x.abs() < 0.85 { Vec3::X } else { Vec3::Y };
                let e1 = ax.cross(ref_v).normalize_or(Vec3::Y);
                let e2 = ax.cross(e1).normalize_or(Vec3::Z);

                let n_th = (((std::f32::consts::TAU * *radius) / h_target).ceil() as usize)
                    .clamp(24, 180);
                let n_z = ((len / h_target).ceil() as usize).clamp(1, 128);
                let dth = std::f32::consts::TAU / (n_th as f32);
                let dz_seg = len / (n_z as f32);
                // Exact chord-corrected arc area so sum(|cos θ| dA) == 2 * D * L identically
                let chord_factor = (0.5 * dth).sin() / (0.5 * dth).max(1e-6);
                let da_barrel = (*radius * dth * chord_factor) * dz_seg;

                for iz_s in 0..n_z {
                    let z_mid = (iz_s as f32 + 0.5) * dz_seg;
                    let base = a + ax * z_mid;
                    for ith in 0..n_th {
                        let th = (ith as f32 + 0.5) * dth;
                        let nrm_v = e1 * th.cos() + e2 * th.sin();
                        let pos_v = base + nrm_v * *radius;
                        let pos = pos_v.to_array();
                        let nrm = nrm_v.to_array();
                        if fluid_exposed(pos, nrm, p_u16) {
                            patches.push(AeroSurfacePatch {
                                part_idx: p_u16,
                                pos,
                                normal: nrm,
                                area_m2: da_barrel,
                                wall_vel: patch_wall_vel(pos),
                                double_sided: false,
                            });
                        }
                    }
                }
                // End caps at z = 0 (`-ax`) and z = len (`+ax`)
                let n_r = ((*radius / h_target).ceil() as usize).clamp(2, 32);
                let dr = *radius / (n_r as f32);
                for &(cap_center, cap_nrm) in &[(a, -ax), (b, ax)] {
                    let nrm = cap_nrm.to_array();
                    if is_on_closed_outer_face(cap_center.to_array()) {
                        continue;
                    }
                    for ir in 0..n_r {
                        let r0 = ir as f32 * dr;
                        let r1 = (ir + 1) as f32 * dr;
                        let r_mid = 0.5 * (r0 + r1);
                        let n_ring = (((std::f32::consts::TAU * r_mid) / h_target).ceil() as usize)
                            .clamp(8, 96);
                        let da_cap =
                            std::f32::consts::PI * (r1 * r1 - r0 * r0) / (n_ring as f32);
                        let dphi = std::f32::consts::TAU / (n_ring as f32);
                        for ip in 0..n_ring {
                            let phi = (ip as f32 + 0.5) * dphi;
                            let radial = e1 * phi.cos() + e2 * phi.sin();
                            let pos = (cap_center + radial * r_mid).to_array();
                            if fluid_exposed(pos, nrm, p_u16) {
                                patches.push(AeroSurfacePatch {
                                    part_idx: p_u16,
                                    pos,
                                    normal: nrm,
                                    area_m2: da_cap,
                                    wall_vel: patch_wall_vel(pos),
                                    double_sided: false,
                                });
                            }
                        }
                    }
                }
            }
            PartShape::Sphere { center, radius } => {
                if *radius < 1e-7 {
                    continue;
                }
                let c = Vec3::from_array(*center);
                let n_lat =
                    (((std::f32::consts::PI * *radius) / h_target).ceil() as usize).clamp(16, 96);
                let dtheta = std::f32::consts::PI / (n_lat as f32);
                for ilat in 0..n_lat {
                    let th0 = ilat as f32 * dtheta;
                    let th1 = (ilat + 1) as f32 * dtheta;
                    let th_mid = 0.5 * (th0 + th1);
                    let sin_th = th_mid.sin();
                    let cos_th = th_mid.cos();
                    let n_lon = (((std::f32::consts::TAU * *radius * sin_th.max(0.1)) / h_target)
                        .ceil() as usize)
                        .clamp(12, 160);
                    let dphi = std::f32::consts::TAU / (n_lon as f32);
                    let band_area =
                        std::f32::consts::TAU * *radius * *radius * (th0.cos() - th1.cos());
                    let da = band_area / (n_lon as f32);
                    for ilon in 0..n_lon {
                        let phi = (ilon as f32 + 0.5) * dphi;
                        let nrm_v = Vec3::new(sin_th * phi.cos(), sin_th * phi.sin(), cos_th);
                        let pos = (c + nrm_v * *radius).to_array();
                        let nrm = nrm_v.to_array();
                        if fluid_exposed(pos, nrm, p_u16) {
                            patches.push(AeroSurfacePatch {
                                part_idx: p_u16,
                                pos,
                                normal: nrm,
                                area_m2: da,
                                wall_vel: patch_wall_vel(pos),
                                double_sided: false,
                            });
                        }
                    }
                }
            }
            PartShape::Box { min, max } => {
                let spans = [
                    (max[0] - min[0]).max(0.0),
                    (max[1] - min[1]).max(0.0),
                    (max[2] - min[2]).max(0.0),
                ];
                if part.thin_baffle {
                    let thin_ax = if spans[0] <= spans[1] && spans[0] <= spans[2] {
                        0
                    } else if spans[1] <= spans[2] {
                        1
                    } else {
                        2
                    };
                    let u_ax = (thin_ax + 1) % 3;
                    let v_ax = (thin_ax + 2) % 3;
                    let nu = ((spans[u_ax] / h_target).ceil() as usize).clamp(1, 96);
                    let nv = ((spans[v_ax] / h_target).ceil() as usize).clamp(1, 96);
                    let du = spans[u_ax] / (nu as f32);
                    let dv = spans[v_ax] / (nv as f32);
                    let da = du * dv;
                    if da > 1e-10 {
                        let mut nrm = [0.0f32; 3];
                        nrm[thin_ax] = 1.0;
                        let mid = 0.5 * (min[thin_ax] + max[thin_ax]);
                        for iu in 0..nu {
                            for iv in 0..nv {
                                let mut pos = [0.0f32; 3];
                                pos[thin_ax] = mid;
                                pos[u_ax] = min[u_ax] + (iu as f32 + 0.5) * du;
                                pos[v_ax] = min[v_ax] + (iv as f32 + 0.5) * dv;
                                if !is_on_closed_outer_face(pos) {
                                    patches.push(AeroSurfacePatch {
                                        part_idx: p_u16,
                                        pos,
                                        normal: nrm,
                                        area_m2: da,
                                        wall_vel: patch_wall_vel(pos),
                                        double_sided: true,
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }
                let faces: [(usize, f32, [f32; 3]); 6] = [
                    (0, min[0], [-1.0, 0.0, 0.0]),
                    (0, max[0], [1.0, 0.0, 0.0]),
                    (1, min[1], [0.0, -1.0, 0.0]),
                    (1, max[1], [0.0, 1.0, 0.0]),
                    (2, min[2], [0.0, 0.0, -1.0]),
                    (2, max[2], [0.0, 0.0, 1.0]),
                ];
                for &(ax, coord, nrm) in &faces {
                    let u_ax = (ax + 1) % 3;
                    let v_ax = (ax + 2) % 3;
                    if spans[u_ax] <= 1e-8 || spans[v_ax] <= 1e-8 {
                        continue;
                    }
                    let nu = ((spans[u_ax] / h_target).ceil() as usize).clamp(1, 96);
                    let nv = ((spans[v_ax] / h_target).ceil() as usize).clamp(1, 96);
                    let du = spans[u_ax] / (nu as f32);
                    let dv = spans[v_ax] / (nv as f32);
                    let da = du * dv;
                    for iu in 0..nu {
                        for iv in 0..nv {
                            let mut pos = [0.0f32; 3];
                            pos[ax] = coord;
                            pos[u_ax] = min[u_ax] + (iu as f32 + 0.5) * du;
                            pos[v_ax] = min[v_ax] + (iv as f32 + 0.5) * dv;
                            if fluid_exposed(pos, nrm, p_u16) {
                                patches.push(AeroSurfacePatch {
                                    part_idx: p_u16,
                                    pos,
                                    normal: nrm,
                                    area_m2: da,
                                    wall_vel: patch_wall_vel(pos),
                                    double_sided: false,
                                });
                            }
                        }
                    }
                }
            }
            PartShape::TriMesh {
                vertices, indices, ..
            } => {
                // Check if mesh has any solid interior voxels; if 0, treat as double-sided thin shell!
                let has_solid_interior = grid.part_index.contains(&p_u16);
                let double_sided = part.thin_baffle || !has_solid_interior;
                let max_patch_area = (dx * dx).max(1e-8);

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
                    let cross = (b - a).cross(c - a);
                    let area = 0.5 * cross.length();
                    if area < 1e-12 || !area.is_finite() {
                        continue;
                    }
                    let mut nrm_v = cross / (2.0 * area);
                    let sub_n = ((area / max_patch_area).sqrt().ceil() as usize).clamp(1, 16);
                    let da = area / ((sub_n * sub_n) as f32);

                    if !double_sided {
                        // Auto-orient outward normal toward higher `solid_sdf_dx` (fluid side)
                        let cent = (a + b + c) * (1.0 / 3.0);
                        let p_plus = cent + nrm_v * (0.65 * dx);
                        let p_minus = cent - nrm_v * (0.65 * dx);
                        let sdf_at = |pt: Vec3| -> f32 {
                            let ix = (((pt.x - grid.origin[0]) / dx).floor() as isize)
                                .clamp(0, nx as isize - 1)
                                as usize;
                            let iy = (((pt.y - grid.origin[1]) / dx).floor() as isize)
                                .clamp(0, ny as isize - 1)
                                as usize;
                            let iz = (((pt.z - grid.origin[2]) / dx).floor() as isize)
                                .clamp(0, nz as isize - 1)
                                as usize;
                            grid.solid_sdf_dx[grid.idx(ix, iy, iz)]
                        };
                        if sdf_at(p_minus) > sdf_at(p_plus) + 0.05 {
                            nrm_v = -nrm_v;
                        }
                    }
                    let nrm = nrm_v.to_array();

                    // Uniform barycentric sub-triangle subdivision (`sub_n²` equal-area sub-triangles)
                    let inv_n = 1.0 / (sub_n as f32);
                    for i in 0..sub_n {
                        for j in 0..(sub_n - i) {
                            let u0 = i as f32 * inv_n;
                            let v0 = j as f32 * inv_n;
                            let p00 = a + (b - a) * u0 + (c - a) * v0;
                            let p10 = a + (b - a) * (u0 + inv_n) + (c - a) * v0;
                            let p01 = a + (b - a) * u0 + (c - a) * (v0 + inv_n);
                            let cent1 = ((p00 + p10 + p01) * (1.0 / 3.0)).to_array();
                            if double_sided || fluid_exposed(cent1, nrm, p_u16) {
                                patches.push(AeroSurfacePatch {
                                    part_idx: p_u16,
                                    pos: cent1,
                                    normal: nrm,
                                    area_m2: da,
                                    wall_vel: patch_wall_vel(cent1),
                                    double_sided,
                                });
                            }
                            if i + j + 1 < sub_n {
                                let p11 = a + (b - a) * (u0 + inv_n) + (c - a) * (v0 + inv_n);
                                let cent2 = ((p10 + p11 + p01) * (1.0 / 3.0)).to_array();
                                if double_sided || fluid_exposed(cent2, nrm, p_u16) {
                                    patches.push(AeroSurfacePatch {
                                        part_idx: p_u16,
                                        pos: cent2,
                                        normal: nrm,
                                        area_m2: da,
                                        wall_vel: patch_wall_vel(cent2),
                                        double_sided,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    grid.aero_patches = patches;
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
            FaceBoundary::FreeSlipSymmetry => {}
        }
    };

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

fn voxelize_shape(
    shape: &PartShape,
    bvh_opt: Option<&FlatBvh>,
    dims: [usize; 3],
    origin: [f32; 3],
    dx: f32,
    fallback_thin_shell: bool,
) -> Vec<bool> {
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
            voxelize_trimesh(
                vertices,
                indices,
                bvh_opt,
                dims,
                origin,
                dx,
                fallback_thin_shell,
                &mut mask,
            );
        }
    }

    mask
}

/// Zero-bloat closed-volume `TriMesh` voxelizer via parallel 3-axis majority ray-parity through `FlatBvh`.
/// Open shells / thin baffles leave `mask` un-bloated and are sealed directly via `cut_links` + `link_q`,
/// while volumetric roles (`PorousFilter`, `SupplyFan`, CHT `PowerWatts`) get a minimal `0.52 * dx` fallback layer if thinner than `dx`.
#[allow(clippy::too_many_arguments)]
fn voxelize_trimesh(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    bvh_opt: Option<&FlatBvh>,
    dims: [usize; 3],
    origin: [f32; 3],
    dx: f32,
    fallback_thin_shell: bool,
    mask: &mut [bool],
) {
    let [nx, ny, nz] = dims;
    if vertices.is_empty() || indices.is_empty() {
        return;
    }
    let owned_bvh;
    let bvh = match bvh_opt {
        Some(b) => b,
        None => {
            owned_bvh = FlatBvh::build(vertices, indices);
            &owned_bvh
        }
    };
    if bvh.is_empty() {
        return;
    }

    let root = &bvh.nodes[0];
    let x0 = (((root.aabb_min.x - origin[0]) / dx).floor() as isize).clamp(0, nx as isize - 1)
        as usize;
    let x1 =
        (((root.aabb_max.x - origin[0]) / dx).ceil() as isize).clamp(0, nx as isize) as usize;
    let y0 = (((root.aabb_min.y - origin[1]) / dx).floor() as isize).clamp(0, ny as isize - 1)
        as usize;
    let y1 =
        (((root.aabb_max.y - origin[1]) / dx).ceil() as isize).clamp(0, ny as isize) as usize;
    let z0 = (((root.aabb_min.z - origin[2]) / dx).floor() as isize).clamp(0, nz as isize - 1)
        as usize;
    let z1 =
        (((root.aabb_max.z - origin[2]) / dx).ceil() as isize).clamp(0, nz as isize) as usize;

    if z1 > z0 {
        let slice_stride = nx * ny;
        let jitter = 1e-4 * dx;
        mask[z0 * slice_stride..z1 * slice_stride]
            .par_chunks_mut(slice_stride)
            .enumerate()
            .for_each(|(dz, z_slice)| {
                let iz = z0 + dz;
                let pz = origin[2] + (iz as f32 + 0.5) * dx;
                for iy in y0..y1 {
                    let py = origin[1] + (iy as f32 + 0.5) * dx;
                    for ix in x0..x1 {
                        let px = origin[0] + (ix as f32 + 0.5) * dx;
                        if bvh.is_inside_closed_mesh(Vec3::new(px, py, pz), jitter) {
                            z_slice[iy * nx + ix] = true;
                        }
                    }
                }
            });
    }

    // Minimal 1-cell fallback shell ONLY for volumetric non-obstacle / CHT roles thinner than `dx`
    if fallback_thin_shell && !mask.iter().any(|&b| b) {
        let pad = dx * 0.52;
        let pad2 = pad * pad;
        let sx0 = (((root.aabb_min.x - pad - origin[0]) / dx).floor() as isize)
            .clamp(0, nx as isize - 1) as usize;
        let sx1 = (((root.aabb_max.x + pad - origin[0]) / dx).ceil() as isize)
            .clamp(0, nx as isize) as usize;
        let sy0 = (((root.aabb_min.y - pad - origin[1]) / dx).floor() as isize)
            .clamp(0, ny as isize - 1) as usize;
        let sy1 = (((root.aabb_max.y + pad - origin[1]) / dx).ceil() as isize)
            .clamp(0, ny as isize) as usize;
        let sz0 = (((root.aabb_min.z - pad - origin[2]) / dx).floor() as isize)
            .clamp(0, nz as isize - 1) as usize;
        let sz1 = (((root.aabb_max.z + pad - origin[2]) / dx).ceil() as isize)
            .clamp(0, nz as isize) as usize;

        for iz in sz0..sz1 {
            for iy in sy0..sy1 {
                for ix in sx0..sx1 {
                    let p = Vec3::new(
                        origin[0] + (ix as f32 + 0.5) * dx,
                        origin[1] + (iy as f32 + 0.5) * dx,
                        origin[2] + (iz as f32 + 0.5) * dx,
                    );
                    if bvh.closest_point_dist_sq(p, pad2 + 1e-12) <= pad2 {
                        mask[(iz * ny + iy) * nx + ix] = true;
                    }
                }
            }
        }
    }
}
