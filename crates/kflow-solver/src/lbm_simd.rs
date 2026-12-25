//! Vectorised collision and scalar-transport kernels of the CPU solver.
//!
//! Cells are processed in x-runs of up to [`LANES`] cells, structure-of-arrays, in simple inner
//! loops the compiler turns into SIMD:
//!
//! * **Flow.** [`crate::lbm_cpu`] streams populations into a [`FlowScratch`] block. Cells whose whole
//!   stencil is open fluid use a plain strided copy ([`FlowScratch::stream_bulk`]), cells next to
//!   walls go through the Bouzidi / thin-plate code one by one. The collision then runs on the block.
//! * **Scalars.** Age of air, species and temperature use one bit per face ([`CellClasses::open`])
//!   instead of branching on neighbour types.
//!
//! No fused multiply-add is used, so results do not depend on the CPU the simulation runs on.

use crate::lbm_cpu::{
    compute_cell_body_force_lb, werner_wengle_tau_over_rho, LatticeScaling, CX, CY, CZ, MAX_U_LB, Q,
    WEIGHTS,
};
use crate::voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL, CELL_POROUS, CELL_SOLID,
    D3Q27_C, Q27, THERMAL_MODE_FLUID,
};
use kflow_model::fluid_viscosity_temp_multiplier;

/// Maximum number of cells processed per block (multiple of every SIMD width in use).
pub(crate) const LANES: usize = 32;

type Lane = [f32; LANES];

/// The full 26-neighbour stencil is open fluid: streaming is a plain copy.
pub(crate) const BULK: u8 = 1;
/// Cell collides like fluid (fluid, porous medium or fan disk).
pub(crate) const COLLIDE: u8 = 2;
/// Cell transports passive scalars (everything except walls and inlets).
pub(crate) const TRANSPORT: u8 = 4;
/// Cell transports heat and has no thermally active solid next to it.
pub(crate) const THERMAL: u8 = 8;

/// Per-cell classification derived once from the voxel grid.
pub(crate) struct CellClasses {
    /// Combination of [`BULK`], [`COLLIDE`], [`TRANSPORT`] and [`THERMAL`].
    pub flags: Vec<u8>,
    /// Bit `f` is set when face `f` (−x, +x, −y, +y, −z, +z) is open, i.e. leads to a non-wall cell
    /// and is not covered by a thin plate.
    pub open: Vec<u8>,
}

#[inline]
fn is_wall(ct: u8) -> bool {
    ct == CELL_SOLID || ct == CELL_MOVING_WALL
}

impl CellClasses {
    pub(crate) fn new(grid: &VoxelGrid) -> Self {
        use rayon::prelude::*;
        let [nx, ny, nz] = grid.dims;
        let slice = nx * ny;
        let mut flags = vec![0u8; slice * nz];
        let mut open = vec![0u8; slice * nz];
        // `cut_links` bit of each face direction, in face order.
        const CUT_BIT: [u32; 6] = [2, 1, 4, 3, 6, 5];
        flags
            .par_iter_mut()
            .zip(open.par_iter_mut())
            .enumerate()
            .with_min_len(1024)
            .for_each(|(idx, (flags, open))| {
                let ct = grid.cell_type[idx];
                if is_wall(ct) {
                    return;
                }
                let (iz, rem) = (idx / slice, idx % slice);
                let (iy, ix) = (rem / nx, rem % nx);
                let cuts = grid.cut_links[idx];
                let faces = [
                    (ix > 0, idx.wrapping_sub(1)),
                    (ix + 1 < nx, idx + 1),
                    (iy > 0, idx.wrapping_sub(nx)),
                    (iy + 1 < ny, idx + nx),
                    (iz > 0, idx.wrapping_sub(slice)),
                    (iz + 1 < nz, idx + slice),
                ];
                let mut heated = false;
                for (f, (inside, nb)) in faces.into_iter().enumerate() {
                    if !inside || cuts & (1 << CUT_BIT[f]) != 0 {
                        continue;
                    }
                    if is_wall(grid.cell_type[nb]) {
                        heated |= grid.part_index[nb] != u16::MAX;
                    } else if grid.cut_links[nb] & (1 << CUT_BIT[f ^ 1]) == 0 {
                        *open |= 1 << f;
                    }
                }
                if ct != CELL_INLET {
                    *flags |= TRANSPORT;
                    if !heated && grid.thermal_mode[idx] == THERMAL_MODE_FLUID {
                        *flags |= THERMAL;
                    }
                }
                if ct == CELL_FLUID || ct == CELL_POROUS || ct == CELL_FAN_DISK {
                    *flags |= COLLIDE;
                }
                let interior = (1..nx - 1).contains(&ix)
                    && (1..ny - 1).contains(&iy)
                    && (1..nz - 1).contains(&iz);
                if ct == CELL_FLUID && cuts == 0 && interior {
                    let row_clear =
                        |c: usize| grid.cell_type[c - 1..c + 2].iter().all(|&ct| !is_wall(ct));
                    let plane_clear =
                        |c: usize| row_clear(c - nx) && row_clear(c) && row_clear(c + nx);
                    if plane_clear(idx - slice) && plane_clear(idx) && plane_clear(idx + slice) {
                        *flags |= BULK;
                    }
                }
            });
        Self { flags, open }
    }
}

/// Next run of an x-row starting at `ix`: `(cells carry mask, end)`, at most [`LANES`] cells long.
#[inline]
pub(crate) fn next_run(flags: &[u8], mask: u8, ix: usize) -> (bool, usize) {
    let hit = flags[ix] & mask != 0;
    let limit = flags.len().min(ix + LANES);
    let mut end = ix + 1;
    while end < limit && (flags[end] & mask != 0) == hit {
        end += 1;
    }
    (hit, end)
}

/// `true` when the 256-bit kernels can run on this machine.
pub(crate) fn detect_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Defines `$name`, which runs the `#[inline(always)]` body `$body` compiled for AVX2 when
/// available and for the baseline instruction set (SSE2 / NEON) otherwise.
macro_rules! dispatch {
    ($(#[$m:meta])* $name:ident / $avx:ident => $body:ident, ($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)?) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        fn $avx($($arg: $ty),*) $(-> $ret)? {
            $body($($arg),*)
        }
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        #[inline]
        pub(crate) fn $name(avx2: bool, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: `avx2` is only ever `true` when `detect_avx2()` confirmed the feature.
                return unsafe { $avx($($arg),*) };
            }
            let _ = avx2;
            $body($($arg),*)
        }
    };
}

/// Read-only inputs shared by all blocks of one fluid step.
pub(crate) struct FlowCtx<'a, const N: usize> {
    pub grid: &'a VoxelGrid,
    pub sc: &'a LatticeScaling,
    pub f_curr: &'a [[f32; N]],
    pub old_vel: &'a [[f32; 3]],
    pub alpha: &'a [f32],
    pub temp: &'a [f32],
    pub inv_vs: f32,
    pub accel_to_lb: f32,
    pub p_scale: f32,
    pub nu_scale: f32,
    pub tau_floor: f32,
    /// Any volumetric force can act on plain fluid cells (VOF, buoyancy, rotating frames).
    pub body_force: bool,
    /// A subgrid model is active, which also enables the wall model.
    pub wall_func_on: bool,
}

/// Per-thread block of up to [`LANES`] consecutive cells being streamed and collided.
pub(crate) struct FlowScratch<const N: usize> {
    f: [Lane; N],
    g: [Lane; N],
    rho: Lane,
    inv_rho: Lane,
    m: [Lane; 3],
    u: [Lane; 3],
    fo: [Lane; 3],
    /// `Pi^(1)` as `[xx, yy, zz, xy, xz, yz]`.
    p: [Lane; 6],
    tau_mol: Lane,
    tau_eff: Lane,
    /// Velocity gradient `∂u_i/∂x_j` at `3 i + j` (lattice units, filled only for WALE).
    grad: [Lane; 9],
    d2: Lane,
    v2: Lane,
    /// Bit per lane: streaming met a wall, so the wall model applies.
    touched: u32,
    /// The block holds porous or fan cells.
    special: bool,
}

impl<const N: usize> FlowScratch<N> {
    pub(crate) fn new() -> Self {
        const Z: Lane = [0.0; LANES];
        Self {
            // Padding lanes past the end of a short run must hold ordinary finite numbers.
            f: [[1.0 / N as f32; LANES]; N],
            g: [Z; N],
            rho: Z,
            inv_rho: Z,
            m: [Z; 3],
            u: [Z; 3],
            fo: [Z; 3],
            p: [Z; 6],
            tau_mol: Z,
            tau_eff: Z,
            grad: [Z; 9],
            d2: Z,
            v2: Z,
            touched: 0,
            special: false,
        }
    }

    /// Starts a new block.
    #[inline]
    pub(crate) fn begin(&mut self) {
        self.touched = 0;
        self.special = false;
    }

    /// Stores the streamed populations of one cell that needed boundary treatment.
    #[inline]
    pub(crate) fn set_cell(
        &mut self,
        ctx: &FlowCtx<'_, N>,
        l: usize,
        pos: [usize; 3],
        ct: u8,
        f_in: &[f32; N],
        touched: bool,
    ) {
        for (lane, &f) in self.f.iter_mut().zip(f_in) {
            lane[l] = f;
        }
        self.touched |= u32::from(touched) << l;
        self.special |= ct != CELL_FLUID;
        if ctx.sc.wale_les {
            let g = velocity_gradient_lb(ctx.old_vel, ctx.grid, pos, ctx.inv_vs);
            for (lane, v) in self.grad.iter_mut().zip(g) {
                lane[l] = v;
            }
        }
    }

    /// Streams the bulk cells `base .. base + n` into lanes `l0 .. l0 + n`: every upstream cell is
    /// open fluid, so this is a plain strided copy.
    #[inline]
    pub(crate) fn stream_bulk(
        &mut self,
        ctx: &FlowCtx<'_, N>,
        offsets: &[isize; N],
        l0: usize,
        base: usize,
        n: usize,
    ) {
        for (k, (lane, off)) in self.f.iter_mut().zip(offsets).enumerate() {
            let start = (base as isize - off) as usize;
            for (dst, src) in lane[l0..l0 + n]
                .iter_mut()
                .zip(&ctx.f_curr[start..start + n])
            {
                *dst = src[k];
            }
        }
        if ctx.sc.wale_les {
            let [nx, ny, _] = ctx.grid.dims;
            for (j, step) in [1, nx, nx * ny].into_iter().enumerate() {
                let hi = &ctx.old_vel[base + step..base + step + n];
                let lo = &ctx.old_vel[base - step..base - step + n];
                let [a, b, c] = [j, 3 + j, 6 + j];
                for (l, (h, o)) in hi.iter().zip(lo).enumerate() {
                    self.grad[a][l0 + l] = (h[0] * ctx.inv_vs - o[0] * ctx.inv_vs) * 0.5;
                    self.grad[b][l0 + l] = (h[1] * ctx.inv_vs - o[1] * ctx.inv_vs) * 0.5;
                    self.grad[c][l0 + l] = (h[2] * ctx.inv_vs - o[2] * ctx.inv_vs) * 0.5;
                }
            }
        }
    }
}

/// Index offset of every lattice direction.
pub(crate) fn stream_offsets19(grid: &VoxelGrid) -> [isize; Q] {
    let [nx, ny, _] = grid.dims.map(|d| d as isize);
    std::array::from_fn(|k| (CZ[k] as isize * ny + CY[k] as isize) * nx + CX[k] as isize)
}

/// Index offset of every lattice direction.
pub(crate) fn stream_offsets27(grid: &VoxelGrid) -> [isize; Q27] {
    let [nx, ny, _] = grid.dims.map(|d| d as isize);
    D3Q27_C.map(|c| (c[2] as isize * ny + c[1] as isize) * nx + c[0] as isize)
}

/// Velocity gradient in lattice units: central differences, one-sided at the domain faces, with
/// no-slip (zero) velocity inside solids.
#[inline]
fn velocity_gradient_lb(
    vel: &[[f32; 3]],
    grid: &VoxelGrid,
    pos: [usize; 3],
    inv_vs: f32,
) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    for axis in 0..3 {
        let (mut lo, mut hi) = (pos, pos);
        lo[axis] = pos[axis].saturating_sub(1);
        hi[axis] = (pos[axis] + 1).min(grid.dims[axis] - 1);
        if hi[axis] == lo[axis] {
            continue;
        }
        let inv = 1.0 / (hi[axis] - lo[axis]) as f32;
        let at = |p: [usize; 3]| {
            let i = grid.idx(p[0], p[1], p[2]);
            if grid.cell_type[i] == CELL_SOLID {
                [0.0; 3]
            } else {
                vel[i].map(|v| v * inv_vs)
            }
        };
        let (h, l) = (at(hi), at(lo));
        for c in 0..3 {
            out[3 * c + axis] = (h[c] - l[c]) * inv;
        }
    }
    out
}

/// Rounds a run length up so the inner loops never fall into their scalar remainder.
#[inline(always)]
fn padded(n: usize) -> usize {
    (n.min(LANES) + 7) & !7
}

/// `cx·a + cy·b + cz·c` for the first member of a mirrored direction pair, without the zero terms.
#[inline(always)]
fn lin<const X: i32, const Y: i32, const Z: i32>(a: f32, b: f32, c: f32) -> f32 {
    match (X, Y, Z) {
        (1, 0, 0) => a,
        (0, 1, 0) => b,
        (0, 0, 1) => c,
        (1, 1, 0) => a + b,
        (1, -1, 0) => a - b,
        (1, 0, 1) => a + c,
        (1, 0, -1) => a - c,
        (0, 1, 1) => b + c,
        _ => b - c,
    }
}

/// WALE model (`Δ = 1`, `C_w = 0.325`) from the velocity gradient `g[3 i + j] = ∂u_i/∂x_j`.
///
/// The half-integer powers are written with square roots: exact to rounding, far cheaper than
/// `powf`, and vectorisable.
#[inline(always)]
fn wale_from_gradient(g: [f32; 9]) -> f32 {
    let [g00, g01, g02, g10, g11, g12, g20, g21, g22] = g;
    let sq = |x: f32| x * x;
    let s2 =
        g00 * g00 + g11 * g11 + g22 * g22 + 0.5 * (sq(g01 + g10) + sq(g02 + g20) + sq(g12 + g21));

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
    let sd2_r = sd2.sqrt();
    let denom = s2 * s2 * s2.sqrt() + sd2 * sd2_r.sqrt();
    const CW2: f32 = 0.325 * 0.325;
    let nut = (CW2 * (sd2 * sd2_r) / denom).clamp(0.0, 0.25);
    if sd2 <= 1e-24 || denom <= 1e-18 {
        0.0
    } else {
        nut
    }
}

/// Density, momentum, body force and velocity of the populations in `s.f`.
#[inline(always)]
fn moments_and_velocity<const N: usize>(
    ctx: &FlowCtx<'_, N>,
    s: &mut FlowScratch<N>,
    base: usize,
    n: usize,
) {
    let m = padded(n);
    let s = &mut *s;
    for l in 0..m {
        s.rho[l] = s.rho[l].clamp(0.75, 1.25);
        s.inv_rho[l] = 1.0 / s.rho[l];
    }
    if ctx.body_force || s.special {
        let [nx, ny, _] = ctx.grid.dims;
        let (iy, iz) = ((base / nx) % ny, base / (nx * ny));
        let ix0 = base % nx;
        for l in 0..n.min(LANES) {
            let (rho, ir) = (s.rho[l], s.inv_rho[l]);
            let f = compute_cell_body_force_lb(
                ctx.grid,
                ctx.sc,
                ctx.alpha,
                ctx.temp,
                base + l,
                ix0 + l,
                iy,
                iz,
                ctx.grid.cell_type[base + l],
                rho,
                [s.m[0][l] * ir, s.m[1][l] * ir, s.m[2][l] * ir],
                ctx.accel_to_lb,
            );
            s.fo[0][l] = f[0];
            s.fo[1][l] = f[1];
            s.fo[2][l] = f[2];
        }
        for a in 0..3 {
            for l in 0..m {
                s.u[a][l] = (s.m[a][l] + 0.5 * s.fo[a][l]) * s.inv_rho[l];
            }
        }
    } else {
        for a in 0..3 {
            for l in 0..m {
                s.u[a][l] = s.m[a][l] * s.inv_rho[l];
            }
        }
    }

    if s.special {
        // Implicit drag of porous cells: solves v (1 + a |v|) = u with a = (K + C2) dx / 2
        for l in 0..n.min(LANES) {
            if ctx.grid.cell_type[base + l] != CELL_POROUS {
                continue;
            }
            let loss = ctx.grid.porous_c2[base + l]
                .map(|c2| 0.5 * (ctx.grid.porous_loss[base + l] + c2) * ctx.sc.dx);
            let sq: [f32; 3] = std::array::from_fn(|a| s.u[a][l] * s.u[a][l]);
            let u2 = sq[0] + sq[1] + sq[2];
            if u2 > 0.0 {
                // Resistance along the flow
                let along = (loss[0] * sq[0] + loss[1] * sq[1] + loss[2] * sq[2]) / u2;
                let u = u2.sqrt();
                let speed = 2.0 * u / (1.0 + (1.0 + 4.0 * along * u).sqrt());
                for a in 0..3 {
                    s.u[a][l] /= 1.0 + loss[a] * speed;
                }
            }
        }
    }

    // Mach limiter: rare, so only evaluated when a lane needs it.
    let mut u2_max = 0.0f32;
    for l in 0..m {
        let u2 = s.u[0][l] * s.u[0][l] + s.u[1][l] * s.u[1][l] + s.u[2][l] * s.u[2][l];
        s.d2[l] = u2;
        u2_max = if u2 > u2_max { u2 } else { u2_max };
    }
    if u2_max > MAX_U_LB * MAX_U_LB {
        for l in 0..m {
            let u2 = s.d2[l];
            if u2 > MAX_U_LB * MAX_U_LB {
                let k = MAX_U_LB / u2.sqrt();
                s.u[0][l] *= k;
                s.u[1][l] *= k;
                s.u[2][l] *= k;
            }
        }
    }

    if ctx.sc.thermal_enabled && ctx.sc.temp_dependent_fluid && base + n <= ctx.temp.len() {
        for l in 0..n.min(LANES) {
            let mult = fluid_viscosity_temp_multiplier(
                ctx.sc.rho_phys,
                ctx.temp[base + l],
                ctx.sc.ambient_temp_c,
            );
            s.tau_mol[l] = (0.5 + 3.0 * ctx.sc.nu_lb * mult).clamp(ctx.tau_floor, 1.45);
        }
    } else {
        s.tau_mol[..m].fill(ctx.sc.tau0);
    }
}

/// Subgrid model, eddy-viscosity output and outlet sponge: leaves the relaxation time in `tau_eff`.
#[inline(always)]
fn relaxation_time<const N: usize>(
    ctx: &FlowCtx<'_, N>,
    s: &mut FlowScratch<N>,
    base: usize,
    n: usize,
    nut_out: &mut [f32],
) {
    let m = padded(n);
    let sc = ctx.sc;
    if sc.wale_les {
        let g = &s.grad;
        for l in 0..m {
            let nu_t = wale_from_gradient([
                g[0][l], g[1][l], g[2][l], g[3][l], g[4][l], g[5][l], g[6][l], g[7][l], g[8][l],
            ]);
            s.tau_eff[l] = s.tau_mol[l] + 3.0 * nu_t;
        }
    } else if sc.cs_les > 0.0 {
        let c2 = sc.cs_les * sc.cs_les;
        for l in 0..m {
            let [xx, yy, zz, xy, xz, yz] = [
                s.p[0][l], s.p[1][l], s.p[2][l], s.p[3][l], s.p[4][l], s.p[5][l],
            ];
            let pi_norm =
                (xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz)).sqrt();
            let t = s.tau_mol[l];
            s.tau_eff[l] = 0.5
                * (t + (t * t + 18.0 * std::f32::consts::SQRT_2 * c2 * pi_norm * s.inv_rho[l])
                    .sqrt());
        }
    } else {
        s.tau_eff[..m].copy_from_slice(&s.tau_mol[..m]);
    }
    let nu_scale = ctx.nu_scale;
    if ctx.wall_func_on && s.touched != 0 {
        for l in 0..n.min(LANES) {
            if s.touched & (1 << l) != 0 {
                let u = [s.u[0][l], s.u[1][l], s.u[2][l]];
                let y_wall = ctx.grid.solid_sdf_dx[base + l];
                s.tau_eff[l] = wall_model_tau(sc, nu_scale, u, y_wall, s.tau_mol[l], s.tau_eff[l]);
            }
        }
    }
    for (l, out) in nut_out[..n].iter_mut().enumerate().take(LANES) {
        *out = ((s.tau_eff[l] - s.tau_mol[l]) / 3.0).max(0.0) * nu_scale;
    }
    if sc.outlet_sponge_on {
        // Mass- and momentum-conserving viscosity sponge, only for low-viscosity (high-Re) waves
        let sigma = &ctx.grid.sponge_sigma[base..base + n];
        for (l, &sg) in sigma.iter().enumerate().take(LANES) {
            let high_re = ((0.56 - s.tau_mol[l]) / 0.06).clamp(0.0, 1.0);
            let add = sg * 0.36 * high_re;
            s.tau_eff[l] += if sg > 0.0 { add } else { 0.0 };
        }
    }
}

/// Werner-Wengle wall model: raises the relaxation time of a wall-adjacent cell whose first grid
/// point lies outside the viscous sublayer.
#[inline(never)]
fn wall_model_tau(
    sc: &LatticeScaling,
    nu_scale: f32,
    u: [f32; 3],
    wall_dist_dx: f32,
    tau_mol: f32,
    tau_eff: f32,
) -> f32 {
    let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() * sc.vel_scale;
    if speed <= 1e-4 {
        return tau_eff;
    }
    let y_wall = (wall_dist_dx.clamp(0.10, 1.0) * sc.dx).max(1e-6);
    let tau_w_rho = werner_wengle_tau_over_rho(speed, y_wall, sc.nu_phys);
    let y_plus = y_wall * tau_w_rho.max(0.0).sqrt() / sc.nu_phys.max(1e-12);
    if y_plus <= 35.0 {
        return tau_eff;
    }
    let blend = ((y_plus - 35.0) / 55.0).clamp(0.0, 1.0);
    let nu_wall_phys = blend * (tau_w_rho * y_wall / speed - sc.nu_phys).max(0.0);
    let nu_wall_lb = (nu_wall_phys / nu_scale).clamp(0.0, 0.18);
    tau_eff.max(tau_mol + 3.0 * nu_wall_lb)
}

/// Share of the finite-difference stress that [`damp_stress`] blends into cells next to a wall.
const WALL_STRESS_FD: f32 = 0.1;
/// The same for all other cells.
const BULK_STRESS_FD: f32 = 0.02;

/// Hybrid recursive regularisation (Jacob, Malaspinas & Sagaut 2018).
///
/// At high Reynolds number the relaxation time approaches 1/2, so the non-equilibrium stress changes
/// sign every step almost undamped. This excites a two-step oscillation: strongly next to bounce-back
/// walls (± the free-stream speed on a coarse grid), slowly growing in free shear layers. Blending in
/// a small share of the stress `-2/3 ρ τ S` obtained from the velocity field removes those modes
/// without adding viscosity.
#[inline(always)]
fn damp_stress<const N: usize>(s: &mut FlowScratch<N>, m: usize) {
    let mut share = [BULK_STRESS_FD; LANES];
    if s.touched != 0 {
        for (l, w) in share.iter_mut().enumerate() {
            if s.touched & (1 << l) != 0 {
                *w = WALL_STRESS_FD;
            }
        }
    }
    let g = &s.grad;
    for (t, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        .into_iter()
        .enumerate()
    {
        for l in 0..m {
            let fd = -s.rho[l] * s.tau_eff[l] / 3.0 * (g[3 * a + b][l] + g[3 * b + a][l]);
            s.p[t][l] += share[l] * (fd - s.p[t][l]);
        }
    }
}

/// Writes velocity / pressure and returns `(Σ|Δu|², Σ|u|²)` for the residual.
#[inline(always)]
fn store_macro<const N: usize>(
    ctx: &FlowCtx<'_, N>,
    s: &mut FlowScratch<N>,
    base: usize,
    n: usize,
    v_out: &mut [[f32; 3]],
    p_out: &mut [f32],
) -> (f64, f64) {
    let vs = ctx.sc.vel_scale;
    let old = &ctx.old_vel[base..base + n];
    for ((l, v), o) in v_out[..n].iter_mut().enumerate().take(LANES).zip(old) {
        let vx = s.u[0][l] * vs;
        let vy = s.u[1][l] * vs;
        let vz = s.u[2][l] * vs;
        let (dx, dy, dz) = (vx - o[0], vy - o[1], vz - o[2]);
        s.d2[l] = dx * dx + dy * dy + dz * dz;
        s.v2[l] = vx * vx + vy * vy + vz * vz;
        *v = [vx, vy, vz];
    }
    for (l, p) in p_out[..n].iter_mut().enumerate().take(LANES) {
        *p = (s.rho[l] - 1.0) * ctx.p_scale;
    }
    let (mut dv2, mut v2) = (0.0f64, 0.0f64);
    for l in 0..n.min(LANES) {
        dv2 += s.d2[l] as f64;
        v2 += s.v2[l] as f64;
    }
    (dv2, v2)
}

/// Second-order equilibrium for a mirrored direction pair.
#[inline(always)]
fn feq_pair<const X: i32, const Y: i32, const Z: i32>(s: &mut FlowScratch<Q>, k: usize, m: usize) {
    let w = WEIGHTS[k];
    let (gp, gm) = s.g.split_at_mut(k + 1);
    let (gp, gm) = (&mut gp[k], &mut gm[0]);
    let [ux, uy, uz] = &s.u;
    for l in 0..m {
        let cu = lin::<X, Y, Z>(ux[l], uy[l], uz[l]);
        let t = 3.0 * cu;
        let a = 4.5 * cu * cu;
        let b = 1.5 * s.d2[l];
        let wr = w * s.rho[l];
        gp[l] = wr * (1.0 + t + a - b);
        gm[l] = wr * (1.0 - t + a - b);
    }
}

/// Recursive-regularised reconstruction for a mirrored direction pair.
#[inline(always)]
fn project_pair<const X: i32, const Y: i32, const Z: i32, const FORCE: bool>(
    s: &mut FlowScratch<Q>,
    a: &[Lane; 6],
    omo: &Lane,
    force_pref: &Lane,
    k: usize,
    m: usize,
) {
    const THIRD: f32 = 1.0 / 3.0;
    const H1: f32 = 1.0 - THIRD;
    const H0: f32 = 0.0 - THIRD;
    let h_xx = if X != 0 { H1 } else { H0 };
    let h_yy = if Y != 0 { H1 } else { H0 };
    let h_zz = if Z != 0 { H1 } else { H0 };
    let w = WEIGHTS[k];
    let (w1, w3) = (4.5 * w, 13.5 * w);
    let [xx, yy, zz, xy, xz, yz] = &s.p;
    let [xxy, xxz, yyx, yyz, zzx, zzy] = a;
    let [ux, uy, uz] = &s.u;
    let [fx, fy, fz] = &s.fo;
    let (fp, fm) = s.f.split_at_mut(k + 1);
    let (fp, fm) = (&mut fp[k], &mut fm[0]);
    let (gp, gm) = (&s.g[k], &s.g[k + 1]);
    for l in 0..m {
        let diag = h_xx * xx[l] + h_yy * yy[l] + h_zz * zz[l];
        let q = match (X, Y, Z) {
            (1, 1, 0) => diag + 2.0 * xy[l],
            (1, -1, 0) => diag - 2.0 * xy[l],
            (1, 0, 1) => diag + 2.0 * xz[l],
            (1, 0, -1) => diag - 2.0 * xz[l],
            (0, 1, 1) => diag + 2.0 * yz[l],
            (0, 1, -1) => diag - 2.0 * yz[l],
            _ => diag,
        };
        let reg1 = omo[l] * (w1 * q);
        let c3 = match (X, Y, Z) {
            (1, 0, 0) => h_yy * yyx[l] + h_zz * zzx[l],
            (0, 1, 0) => h_xx * xxy[l] + h_zz * zzy[l],
            (0, 0, 1) => h_xx * xxz[l] + h_yy * yyz[l],
            (1, 1, 0) => h_xx * xxy[l] + h_yy * yyx[l] + h_zz * (zzx[l] + zzy[l]),
            (1, -1, 0) => h_xx * -xxy[l] + h_yy * yyx[l] + h_zz * (zzx[l] - zzy[l]),
            (1, 0, 1) => h_xx * xxz[l] + h_yy * (yyx[l] + yyz[l]) + h_zz * zzx[l],
            (1, 0, -1) => h_xx * -xxz[l] + h_yy * (yyx[l] - yyz[l]) + h_zz * zzx[l],
            (0, 1, 1) => h_xx * (xxy[l] + xxz[l]) + h_yy * yyz[l] + h_zz * zzy[l],
            _ => h_xx * (xxy[l] - xxz[l]) + h_yy * -yyz[l] + h_zz * zzy[l],
        };
        let reg3 = w3 * c3;
        let mut op = gp[l] + reg1 + reg3;
        let mut om = gm[l] + reg1 - reg3;
        if FORCE {
            let (cx, cy, cz) = (X as f32, Y as f32, Z as f32);
            let cu = lin::<X, Y, Z>(ux[l], uy[l], uz[l]);
            let cf = lin::<X, Y, Z>(fx[l], fy[l], fz[l]);
            let n9 = 9.0 * cu * cf;
            let dp = (cx - ux[l]) * fx[l] + (cy - uy[l]) * fy[l] + (cz - uz[l]) * fz[l];
            let dm = (-cx - ux[l]) * fx[l] + (-cy - uy[l]) * fy[l] + (-cz - uz[l]) * fz[l];
            let pw = force_pref[l] * w;
            op += pw * (3.0 * dp + n9);
            om += pw * (3.0 * dm + n9);
        }
        fp[l] = op;
        fm[l] = om;
    }
}

#[inline(always)]
fn flow19_body(
    ctx: &FlowCtx<'_, Q>,
    s: &mut FlowScratch<Q>,
    base: usize,
    f_out: &mut [[f32; Q]],
    v_out: &mut [[f32; 3]],
    p_out: &mut [f32],
    nut_out: &mut [f32],
) -> (f64, f64) {
    if ctx.body_force || s.special {
        flow19_impl::<true>(ctx, s, base, f_out, v_out, p_out, nut_out)
    } else {
        flow19_impl::<false>(ctx, s, base, f_out, v_out, p_out, nut_out)
    }
}

#[inline(always)]
fn flow19_impl<const FORCE: bool>(
    ctx: &FlowCtx<'_, Q>,
    s: &mut FlowScratch<Q>,
    base: usize,
    f_out: &mut [[f32; Q]],
    v_out: &mut [[f32; 3]],
    p_out: &mut [f32],
    nut_out: &mut [f32],
) -> (f64, f64) {
    let n = f_out.len().min(LANES);
    let m = padded(n);

    // 1. Conserved moments
    s.rho = s.f[0];
    s.m = [[0.0; LANES]; 3];
    for k in 1..Q {
        for l in 0..m {
            s.rho[l] += s.f[k][l];
        }
        for (a, c) in [CX[k], CY[k], CZ[k]].into_iter().enumerate() {
            if c > 0 {
                for l in 0..m {
                    s.m[a][l] += s.f[k][l];
                }
            } else if c < 0 {
                for l in 0..m {
                    s.m[a][l] -= s.f[k][l];
                }
            }
        }
    }
    moments_and_velocity(ctx, s, base, n);

    // 2. Equilibrium (reused by the reconstruction below)
    for l in 0..m {
        s.d2[l] = s.u[0][l] * s.u[0][l] + s.u[1][l] * s.u[1][l] + s.u[2][l] * s.u[2][l];
        s.g[0][l] = WEIGHTS[0] * s.rho[l] * (1.0 - 1.5 * s.d2[l]);
    }
    feq_pair::<1, 0, 0>(s, 1, m);
    feq_pair::<0, 1, 0>(s, 3, m);
    feq_pair::<0, 0, 1>(s, 5, m);
    feq_pair::<1, 1, 0>(s, 7, m);
    feq_pair::<1, -1, 0>(s, 9, m);
    feq_pair::<1, 0, 1>(s, 11, m);
    feq_pair::<1, 0, -1>(s, 13, m);
    feq_pair::<0, 1, 1>(s, 15, m);
    feq_pair::<0, 1, -1>(s, 17, m);

    // 3. Non-equilibrium momentum flux Pi^(1)
    if FORCE {
        for l in 0..m {
            let (fx, fy, fz) = (s.fo[0][l], s.fo[1][l], s.fo[2][l]);
            let (ux, uy, uz) = (s.u[0][l], s.u[1][l], s.u[2][l]);
            s.p[0][l] = fx * ux;
            s.p[1][l] = fy * uy;
            s.p[2][l] = fz * uz;
            s.p[3][l] = 0.5 * (fx * uy + fy * ux);
            s.p[4][l] = 0.5 * (fx * uz + fz * ux);
            s.p[5][l] = 0.5 * (fy * uz + fz * uy);
        }
    } else {
        s.p = [[0.0; LANES]; 6];
    }
    for k in 1..Q {
        let c = [CX[k], CY[k], CZ[k]];
        // Components of c⊗c that are non-zero for this direction, with their sign.
        for (t, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
            .into_iter()
            .enumerate()
        {
            let cc = c[a] * c[b];
            if cc > 0 {
                for l in 0..m {
                    s.p[t][l] += s.f[k][l] - s.g[k][l];
                }
            } else if cc < 0 {
                for l in 0..m {
                    s.p[t][l] -= s.f[k][l] - s.g[k][l];
                }
            }
        }
    }

    // 4. Relaxation time (LES + wall model + sponge)
    relaxation_time(ctx, s, base, n, nut_out);
    if ctx.sc.wale_les {
        damp_stress(s, m);
    }

    // 5. 3rd-order recursive-regularised projection + Guo forcing
    let mut omo = [0.0f32; LANES];
    let mut force_pref = [0.0f32; LANES];
    let mut a = [[0.0f32; LANES]; 6];
    for l in 0..m {
        let omega = 1.0 / s.tau_eff[l];
        omo[l] = 1.0 - omega;
        force_pref[l] = 1.0 - 0.5 * omega;
        let o = omo[l];
        let rho = s.rho[l];
        let (ux, uy, uz) = (s.u[0][l], s.u[1][l], s.u[2][l]);
        let [xx, yy, zz, xy, xz, yz] = [
            s.p[0][l], s.p[1][l], s.p[2][l], s.p[3][l], s.p[4][l], s.p[5][l],
        ];
        a[0][l] = rho * ux * ux * uy + o * (2.0 * ux * xy + uy * xx);
        a[1][l] = rho * ux * ux * uz + o * (2.0 * ux * xz + uz * xx);
        a[2][l] = rho * uy * uy * ux + o * (2.0 * uy * xy + ux * yy);
        a[3][l] = rho * uy * uy * uz + o * (2.0 * uy * yz + uz * yy);
        a[4][l] = rho * uz * uz * ux + o * (2.0 * uz * xz + ux * zz);
        a[5][l] = rho * uz * uz * uy + o * (2.0 * uz * yz + uy * zz);
    }
    const H0: f32 = 0.0 - 1.0 / 3.0;
    for l in 0..m {
        let q = H0 * s.p[0][l] + H0 * s.p[1][l] + H0 * s.p[2][l];
        s.f[0][l] = s.g[0][l] + omo[l] * (4.5 * WEIGHTS[0] * q);
        if FORCE {
            let d = (0.0 - s.u[0][l]) * s.fo[0][l]
                + (0.0 - s.u[1][l]) * s.fo[1][l]
                + (0.0 - s.u[2][l]) * s.fo[2][l];
            s.f[0][l] += force_pref[l] * WEIGHTS[0] * (3.0 * d);
        }
    }
    project_pair::<1, 0, 0, FORCE>(s, &a, &omo, &force_pref, 1, m);
    project_pair::<0, 1, 0, FORCE>(s, &a, &omo, &force_pref, 3, m);
    project_pair::<0, 0, 1, FORCE>(s, &a, &omo, &force_pref, 5, m);
    project_pair::<1, 1, 0, FORCE>(s, &a, &omo, &force_pref, 7, m);
    project_pair::<1, -1, 0, FORCE>(s, &a, &omo, &force_pref, 9, m);
    project_pair::<1, 0, 1, FORCE>(s, &a, &omo, &force_pref, 11, m);
    project_pair::<1, 0, -1, FORCE>(s, &a, &omo, &force_pref, 13, m);
    project_pair::<0, 1, 1, FORCE>(s, &a, &omo, &force_pref, 15, m);
    project_pair::<0, 1, -1, FORCE>(s, &a, &omo, &force_pref, 17, m);

    for (l, out) in f_out[..n].iter_mut().enumerate().take(LANES) {
        for k in 0..Q {
            out[k] = s.f[k][l];
        }
    }
    store_macro(ctx, s, base, n, v_out, p_out)
}

dispatch! {
    /// Collides the streamed block of `f_out.len()` cells starting at `base` (`D3Q19`, 3rd-order
    /// recursive-regularised) and returns its residual sums.
    flow19_block / flow19_avx2 => flow19_body,
    (
        ctx: &FlowCtx<'_, Q>,
        s: &mut FlowScratch<Q>,
        base: usize,
        f_out: &mut [[f32; Q]],
        v_out: &mut [[f32; 3]],
        p_out: &mut [f32],
        nut_out: &mut [f32],
    ) -> (f64, f64)
}

/// Storage slot of direction `(cx, cy, cz)` in the separable moment cube.
const fn cube(c: [i32; 3]) -> usize {
    ((c[0] + 1) * 9 + (c[1] + 1) * 3 + (c[2] + 1)) as usize
}

/// Index triples of the 1-D transforms along z, y and x inside the moment cube.
const fn cube_lines(stride: usize) -> [[usize; 3]; 9] {
    let mut out = [[0usize; 3]; 9];
    let mut n = 0;
    let mut i = 0;
    while i < 27 {
        if (i / stride) % 3 == 0 {
            out[n] = [i, i + stride, i + 2 * stride];
            n += 1;
        }
        i += 1;
    }
    out
}

const LINES: [[[usize; 3]; 9]; 3] = [cube_lines(9), cube_lines(3), cube_lines(1)];

/// Forward (populations → central moments) 1-D transform along `axis`.
#[inline(always)]
fn chimera_forward(cube: &mut [Lane; Q27], u: &Lane, axis: usize, m: usize) {
    for [i0, i1, i2] in LINES[axis] {
        let (a, rest) = cube.split_at_mut(i1);
        let (b, c) = rest.split_at_mut(i2 - i1);
        let (a, b, c) = (&mut a[i0], &mut b[0], &mut c[0]);
        for l in 0..m {
            let (gm, g0, gp, v) = (a[l], b[l], c[l], u[l]);
            let m0 = gm + g0 + gp;
            let m1 = (gp - gm) - v * m0;
            let m2 = (gp + gm) - 2.0 * v * m1 - v * v * m0;
            a[l] = m0;
            b[l] = m1;
            c[l] = m2;
        }
    }
}

/// Inverse (central moments → populations) 1-D transform along `axis`.
#[inline(always)]
fn chimera_inverse(cube: &mut [Lane; Q27], u: &Lane, axis: usize, m: usize) {
    for [i0, i1, i2] in LINES[axis] {
        let (a, rest) = cube.split_at_mut(i1);
        let (b, c) = rest.split_at_mut(i2 - i1);
        let (a, b, c) = (&mut a[i0], &mut b[0], &mut c[0]);
        for l in 0..m {
            let (m0, m1, m2, v) = (a[l], b[l], c[l], u[l]);
            let r1 = m1 + v * m0;
            let r2 = m2 + 2.0 * v * m1 + v * v * m0;
            a[l] = 0.5 * (r2 - r1);
            b[l] = m0 - r2;
            c[l] = 0.5 * (r2 + r1);
        }
    }
}

#[inline(always)]
fn flow27_body(
    ctx: &FlowCtx<'_, Q27>,
    s: &mut FlowScratch<Q27>,
    base: usize,
    f_out: &mut [[f32; Q27]],
    v_out: &mut [[f32; 3]],
    p_out: &mut [f32],
    nut_out: &mut [f32],
) -> (f64, f64) {
    let n = f_out.len().min(LANES);
    let m = padded(n);

    s.rho = s.f[0];
    s.m = [[0.0; LANES]; 3];
    for k in 1..Q27 {
        for l in 0..m {
            s.rho[l] += s.f[k][l];
        }
        for (a, c) in D3Q27_C[k].into_iter().enumerate() {
            if c > 0 {
                for l in 0..m {
                    s.m[a][l] += s.f[k][l];
                }
            } else if c < 0 {
                for l in 0..m {
                    s.m[a][l] -= s.f[k][l];
                }
            }
        }
    }
    moments_and_velocity(ctx, s, base, n);

    // Populations -> central moments (z, then y, then x)
    for k in 0..Q27 {
        s.g[cube(D3Q27_C[k])] = s.f[k];
    }
    chimera_forward(&mut s.g, &s.u[2], 2, m);
    chimera_forward(&mut s.g, &s.u[1], 1, m);
    chimera_forward(&mut s.g, &s.u[0], 0, m);

    const fn at(x: i32, y: i32, z: i32) -> usize {
        cube([x - 1, y - 1, z - 1])
    }
    for l in 0..m {
        let third = s.rho[l] * (1.0 / 3.0);
        s.p[0][l] = s.g[at(2, 0, 0)][l] - third;
        s.p[1][l] = s.g[at(0, 2, 0)][l] - third;
        s.p[2][l] = s.g[at(0, 0, 2)][l] - third;
        s.p[3][l] = s.g[at(1, 1, 0)][l];
        s.p[4][l] = s.g[at(1, 0, 1)][l];
        s.p[5][l] = s.g[at(0, 1, 1)][l];
    }
    relaxation_time(ctx, s, base, n, nut_out);

    // Cumulant collision (Geier et al. 2015)
    const ZEROED: [usize; 10] = [
        at(1, 1, 1),
        at(2, 1, 0),
        at(2, 0, 1),
        at(1, 2, 0),
        at(0, 2, 1),
        at(1, 0, 2),
        at(0, 1, 2),
        at(2, 2, 1),
        at(2, 1, 2),
        at(1, 2, 2),
    ];
    for l in 0..m {
        let (rho, inv_rho) = (s.rho[l], s.inv_rho[l]);
        let one_minus_w1 = 1.0 - 1.0 / s.tau_eff[l];
        let k110 = one_minus_w1 * s.g[at(1, 1, 0)][l];
        let k101 = one_minus_w1 * s.g[at(1, 0, 1)][l];
        let k011 = one_minus_w1 * s.g[at(0, 1, 1)][l];
        let d_xy = one_minus_w1 * (s.g[at(2, 0, 0)][l] - s.g[at(0, 2, 0)][l]);
        let d_xz = one_minus_w1 * (s.g[at(2, 0, 0)][l] - s.g[at(0, 0, 2)][l]);
        let k200 = (1.0 / 3.0) * (rho + d_xy + d_xz);
        let k020 = k200 - d_xy;
        let k002 = k200 - d_xz;
        s.g[at(0, 0, 0)][l] = rho;
        s.g[at(1, 0, 0)][l] = rho * s.u[0][l] - s.m[0][l];
        s.g[at(0, 1, 0)][l] = rho * s.u[1][l] - s.m[1][l];
        s.g[at(0, 0, 1)][l] = rho * s.u[2][l] - s.m[2][l];
        s.g[at(2, 0, 0)][l] = k200;
        s.g[at(0, 2, 0)][l] = k020;
        s.g[at(0, 0, 2)][l] = k002;
        s.g[at(1, 1, 0)][l] = k110;
        s.g[at(1, 0, 1)][l] = k101;
        s.g[at(0, 1, 1)][l] = k011;
        s.g[at(2, 2, 0)][l] = inv_rho * (k200 * k020 + 2.0 * k110 * k110);
        s.g[at(2, 0, 2)][l] = inv_rho * (k200 * k002 + 2.0 * k101 * k101);
        s.g[at(0, 2, 2)][l] = inv_rho * (k020 * k002 + 2.0 * k011 * k011);
        s.g[at(2, 1, 1)][l] = inv_rho * (k200 * k011 + 2.0 * k110 * k101);
        s.g[at(1, 2, 1)][l] = inv_rho * (k020 * k101 + 2.0 * k110 * k011);
        s.g[at(1, 1, 2)][l] = inv_rho * (k002 * k110 + 2.0 * k101 * k011);
        s.g[at(2, 2, 2)][l] = (inv_rho * inv_rho)
            * (k200 * k020 * k002
                + 2.0 * k200 * k011 * k011
                + 2.0 * k020 * k101 * k101
                + 2.0 * k002 * k110 * k110
                + 8.0 * k110 * k101 * k011);
    }
    for i in ZEROED {
        s.g[i] = [0.0; LANES];
    }
    chimera_inverse(&mut s.g, &s.u[0], 0, m);
    chimera_inverse(&mut s.g, &s.u[1], 1, m);
    chimera_inverse(&mut s.g, &s.u[2], 2, m);

    for (l, out) in f_out[..n].iter_mut().enumerate().take(LANES) {
        for k in 0..Q27 {
            out[k] = s.g[cube(D3Q27_C[k])][l];
        }
    }
    store_macro(ctx, s, base, n, v_out, p_out)
}

dispatch! {
    /// Collides the streamed block of `f_out.len()` cells starting at `base` (`D3Q27` cumulant)
    /// and returns its residual sums.
    flow27_block / flow27_avx2 => flow27_body,
    (
        ctx: &FlowCtx<'_, Q27>,
        s: &mut FlowScratch<Q27>,
        base: usize,
        f_out: &mut [[f32; Q27]],
        v_out: &mut [[f32; 3]],
        p_out: &mut [f32],
        nut_out: &mut [f32],
    ) -> (f64, f64)
}

/// Patankar power-law weight `max(0, (1 - 0.1 |Pe|)^5)`.
#[inline(always)]
fn power_law(flux: f32, diff: f32) -> f32 {
    let pe = if diff > 1e-15 {
        (flux / diff).abs()
    } else {
        1e6
    };
    let b = 1.0 - 0.1 * pe;
    let b2 = b * b;
    if pe < 10.0 {
        b2 * b2 * b
    } else {
        0.0
    }
}

/// Van Leer limiter `2r / (1 + r)` for `r > 0`, else 0 (also for non-finite ratios).
#[inline(always)]
pub(crate) fn van_leer_limiter(r: f32) -> f32 {
    let v = (2.0 * r) / (1.0 + r);
    if r > 0.0 && r <= f32::MAX {
        v
    } else {
        0.0
    }
}

/// Loads `src[start + l]` into lane `l` through `get`; lanes that fall outside the field (rows at the
/// grid corners) read as `T::default()` and are masked by the face bits.
#[inline(always)]
fn load_with<S, T: Copy + Default>(
    src: &[S],
    start: isize,
    n: usize,
    dst: &mut [T; LANES],
    get: impl Fn(&S) -> T,
) {
    if let Some(full) = usize::try_from(start)
        .ok()
        .and_then(|s| src.get(s..s + LANES))
    {
        for (d, s) in dst.iter_mut().zip(full) {
            *d = get(s);
        }
    } else {
        for (l, d) in dst.iter_mut().enumerate() {
            let s = usize::try_from(start + l as isize)
                .ok()
                .and_then(|i| src.get(i));
            *d = match s {
                Some(s) if l < n => get(s),
                _ => T::default(),
            };
        }
    }
}

#[inline(always)]
fn load(src: &[f32], start: isize, n: usize, dst: &mut Lane) {
    load_with(src, start, n, dst, |v| *v);
}

/// The six faces of a run: `(face bit, axis, outward sign, index offset)`.
#[inline(always)]
fn faces(nx: usize, slice: usize) -> [(u32, usize, f32, isize); 6] {
    let (nx, slice) = (nx as isize, slice as isize);
    [
        (0, 0, -1.0, -1),
        (1, 0, 1.0, 1),
        (2, 1, -1.0, -nx),
        (3, 1, 1.0, nx),
        (4, 2, -1.0, -slice),
        (5, 2, 1.0, slice),
    ]
}

type Bits = [u32; LANES];

/// Geometry and velocity shared by the scalar transport kernels.
pub(crate) struct TransportCtx<'a> {
    pub vel: &'a [[f32; 3]],
    pub open: &'a [u8],
    pub nx: usize,
    pub slice: usize,
}

impl TransportCtx<'_> {
    #[inline(always)]
    fn center(&self, base: usize, n: usize) -> ([Lane; 3], Bits) {
        let mut u = [[0.0f32; LANES]; 3];
        let mut open = [0u32; LANES];
        for (a, lane) in u.iter_mut().enumerate() {
            load_with(self.vel, base as isize, n, lane, |v| v[a]);
        }
        load_with(self.open, base as isize, n, &mut open, |&o| u32::from(o));
        (u, open)
    }
}

/// Inputs of one steady age-of-air relaxation sweep.
pub(crate) struct AgeCtx<'a> {
    pub geo: TransportCtx<'a>,
    pub nut: &'a [f32],
    pub age: &'a [f32],
    pub dx: f32,
    pub nu0: f32,
    pub relax: f32,
}

#[inline(always)]
fn age_body(c: &AgeCtx<'_>, base: usize, out: &mut [f32]) {
    const Z: Lane = [0.0; LANES];
    let n = out.len().min(LANES);
    let m = padded(n);
    let (dx, nu0, relax) = (c.dx, c.nu0, c.relax);
    let area = dx * dx;
    let vol = dx * dx * dx;
    let start = base as isize;
    let (u_p, open) = c.geo.center(base, n);
    let (mut nut_p, mut a_p) = (Z, Z);
    let (mut nut_nb, mut age_nb, mut u_nb) = (Z, Z, Z);
    let (mut sum_a, mut sum_at, mut net_f) = (Z, Z, Z);
    load(c.nut, start, n, &mut nut_p);
    load(c.age, start, n, &mut a_p);
    for (bit, axis, sign, off) in faces(c.geo.nx, c.geo.slice) {
        load(c.nut, start + off, n, &mut nut_nb);
        load(c.age, start + off, n, &mut age_nb);
        load_with(c.geo.vel, start + off, n, &mut u_nb, |v| v[axis]);
        for l in 0..m {
            let d_p = nu0 + nut_p[l] / 0.7;
            let d_face = 0.5 * (d_p + (nu0 + nut_nb[l] / 0.7)) * area / dx;
            let f_face = 0.5 * (u_p[axis][l] + u_nb[l]) * sign * area;
            let a_nb = d_face * power_law(f_face, d_face) + (-f_face).max(0.0);
            let is_open = (open[l] >> bit) & 1 != 0;
            let (a_nb, f_face) = if is_open { (a_nb, f_face) } else { (0.0, 0.0) };
            sum_a[l] += a_nb;
            sum_at[l] += a_nb * age_nb[l];
            net_f[l] += f_face;
        }
    }
    for (l, o) in out[..n].iter_mut().enumerate().take(LANES) {
        let outflow = net_f[l].max(0.0);
        let coef = sum_a[l] + outflow;
        let target = ((sum_at[l] + outflow * a_p[l] + vol) / coef).clamp(0.0, 7200.0);
        let relaxed = (1.0 - relax) * a_p[l] + relax * target;
        *o = if coef > 1e-15 { relaxed } else { a_p[l] };
    }
}

dispatch! {
    /// One relaxation sweep of the mean age of air over a run of [`TRANSPORT`] cells.
    age_block / age_avx2 => age_body,
    (c: &AgeCtx<'_>, base: usize, out: &mut [f32])
}

/// Inputs of one species relaxation sweep.
pub(crate) struct SpeciesCtx<'a> {
    pub geo: TransportCtx<'a>,
    pub nut: &'a [f32],
    pub conc: &'a [f32],
    pub source: &'a [f32],
    pub dx: f32,
    pub d0: f32,
    pub relax: f32,
}

#[inline(always)]
fn species_body(c: &SpeciesCtx<'_>, base: usize, out: &mut [f32]) {
    const Z: Lane = [0.0; LANES];
    let n = out.len().min(LANES);
    let m = padded(n);
    let (dx, d0, relax) = (c.dx, c.d0, c.relax);
    let area = dx * dx;
    let vol = dx * dx * dx;
    let start = base as isize;
    let (u_p, open) = c.geo.center(base, n);
    let (mut nut_p, mut c_p, mut src) = (Z, Z, Z);
    let (mut nut_nb, mut c_nb, mut c_far, mut c_opp, mut u_nb) = (Z, Z, Z, Z, Z);
    let (mut sum_a, mut sum_ac, mut net_f, mut tvd) = (Z, Z, Z, Z);
    let mut open_nb: Bits = [0; LANES];
    load(c.nut, start, n, &mut nut_p);
    load(c.conc, start, n, &mut c_p);
    load(c.source, start, n, &mut src);
    for (bit, axis, sign, off) in faces(c.geo.nx, c.geo.slice) {
        load(c.nut, start + off, n, &mut nut_nb);
        load(c.conc, start + off, n, &mut c_nb);
        load(c.conc, start + 2 * off, n, &mut c_far);
        load(c.conc, start - off, n, &mut c_opp);
        load_with(c.geo.vel, start + off, n, &mut u_nb, |v| v[axis]);
        load_with(c.geo.open, start + off, n, &mut open_nb, |&o| u32::from(o));
        for l in 0..m {
            let d_p = d0 + nut_p[l] / 0.7;
            let d_face = 0.5 * (d_p + (d0 + nut_nb[l] / 0.7)) * area / dx;
            let f_face = 0.5 * (u_p[axis][l] + u_nb[l]) * sign * area;
            let a_nb = d_face * power_law(f_face, d_face) + (-f_face).max(0.0);
            let is_open = (open[l] >> bit) & 1 != 0;
            let (a_nb, f_face) = if is_open { (a_nb, f_face) } else { (0.0, 0.0) };
            sum_a[l] += a_nb;
            sum_ac[l] += a_nb * c_nb[l];
            net_f[l] += f_face;

            // 2nd-order TVD deferred anti-diffusive correction, upwinded on the face flux
            let inflow = f_face < 0.0;
            let donor = if inflow { c_nb[l] } else { c_p[l] };
            let accept = if inflow { c_p[l] } else { c_nb[l] };
            let upwind = if inflow { c_far[l] } else { c_opp[l] };
            let up_open = if inflow {
                open_nb[l] >> bit
            } else {
                open[l] >> (bit ^ 1)
            } & 1
                != 0;
            let denom = accept - donor;
            let mag = f_face.abs();
            let corr = mag * 0.5 * van_leer_limiter((donor - upwind) / denom) * denom;
            let corr = if up_open && denom.abs() > 1e-6 && mag > 1e-12 {
                corr
            } else {
                0.0
            };
            tvd[l] = if inflow { tvd[l] + corr } else { tvd[l] - corr };
        }
    }
    for (l, o) in out[..n].iter_mut().enumerate().take(LANES) {
        let source = src[l] * vol + tvd[l];
        let outflow = net_f[l].max(0.0);
        let coef = sum_a[l] + outflow;
        let target = ((sum_ac[l] + outflow * c_p[l] + source) / coef).clamp(0.0, 50_000.0);
        let relaxed = ((1.0 - relax) * c_p[l] + relax * target).clamp(0.0, 50_000.0);
        *o = if coef > 1e-15 { relaxed } else { c_p[l] };
    }
}

dispatch! {
    /// One species relaxation sweep over a run of [`TRANSPORT`] cells.
    species_block / species_avx2 => species_body,
    (c: &SpeciesCtx<'_>, base: usize, out: &mut [f32])
}

/// Inputs of one explicit temperature sub-step.
pub(crate) struct ThermalCtx<'a> {
    pub geo: TransportCtx<'a>,
    pub temp: &'a [f32],
    /// Total (molecular + turbulent) thermal diffusivity of every cell [m²/s].
    pub diffusivity: &'a [f32],
    pub dt_over_dx: f32,
    pub dt_over_dx2: f32,
    pub t_lo: f32,
    pub t_hi: f32,
}

#[inline(always)]
fn thermal_body(c: &ThermalCtx<'_>, base: usize, out: &mut [f32]) {
    const Z: Lane = [0.0; LANES];
    let n = out.len().min(LANES);
    let m = padded(n);
    let start = base as isize;
    let (u_p, open) = c.geo.center(base, n);
    let (mut a_p, mut t_p, mut delta) = (Z, Z, Z);
    let (mut a_nb, mut t_nb, mut t_far, mut t_opp, mut u_nb) = (Z, Z, Z, Z, Z);
    let mut open_nb: Bits = [0; LANES];
    load(c.diffusivity, start, n, &mut a_p);
    load(c.temp, start, n, &mut t_p);
    let (kx, kd) = (c.dt_over_dx, c.dt_over_dx2);
    for (bit, axis, sign, off) in faces(c.geo.nx, c.geo.slice) {
        load(c.diffusivity, start + off, n, &mut a_nb);
        load(c.temp, start + off, n, &mut t_nb);
        load(c.temp, start + 2 * off, n, &mut t_far);
        load(c.temp, start - off, n, &mut t_opp);
        load_with(c.geo.vel, start + off, n, &mut u_nb, |v| v[axis]);
        load_with(c.geo.open, start + off, n, &mut open_nb, |&o| u32::from(o));
        for l in 0..m {
            let co = (0.5 * (u_p[axis][l] + u_nb[l]) * sign * kx).clamp(-0.32, 0.32);
            let inflow = co < 0.0;
            let donor = if inflow { t_nb[l] } else { t_p[l] };
            let accept = if inflow { t_p[l] } else { t_nb[l] };
            let upwind = if inflow { t_far[l] } else { t_opp[l] };
            let up_open = if inflow {
                open_nb[l] >> bit
            } else {
                open[l] >> (bit ^ 1)
            } & 1
                != 0;
            let denom = accept - donor;
            let psi = van_leer_limiter((donor - upwind) / denom);
            let psi = if up_open && denom.abs() > 1e-6 {
                psi
            } else {
                0.0
            };
            let mag = co.abs();
            let t_face = donor + 0.5 * (1.0 - mag) * psi * denom;
            let adv = mag * (t_face - t_p[l]);
            let adv = if mag > 1e-7 { adv } else { 0.0 };
            let d = if inflow {
                delta[l] + adv
            } else {
                delta[l] - adv
            };
            let fo = (0.5 * (a_p[l] + a_nb[l]) * kd).clamp(0.0, 0.12);
            let d = d + fo * (t_nb[l] - t_p[l]);
            delta[l] = if (open[l] >> bit) & 1 != 0 {
                d
            } else {
                delta[l]
            };
        }
    }
    for (l, o) in out[..n].iter_mut().enumerate().take(LANES) {
        *o = (t_p[l] + delta[l]).clamp(c.t_lo, c.t_hi);
    }
}

dispatch! {
    /// One explicit advection-diffusion sub-step of temperature over a run of [`THERMAL`] cells.
    thermal_block / thermal_avx2 => thermal_body,
    (c: &ThermalCtx<'_>, base: usize, out: &mut [f32])
}
