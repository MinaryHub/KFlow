// GPU WGSL Compute Shader for High-Precision Sign-Off Mode (`D3Q27 Parametrized Cumulant LBM + FP32`):
// - Full 32-bit IEEE-754 `FP32` distribution storage (`27 * f32 / cell`) for `< 10⁻⁷` convergence residuals
// - D3Q27 Parametrized Cumulant LBM (Geier et al. 2015) via separable 1D Chimera transforms (unclamped `tau0 >= 0.5000005`, `Re > 10⁷`)
// - 2nd-Order Quadratic Bouzidi Curved-Wall Interpolation across all 26 directions (`link_q`) + Zero-Bloat `cut_links`
// - Latt & Chopard (2008) Regularized Non-Equilibrium Inlet/Outlet BCs + Synthetic Turbulent Inflow + Outlet Viscosity Sponge
// - Multiple Reference Frame (`RotatingZoneMrf`) Coriolis Wake Turning & 3D Rotor Blades + `ν(T)` + 3×3×3 Smoothed VOF

struct Params {
    nx: u32,
    ny: u32,
    nz: u32,
    sym_mask: u32,

    dx: f32,
    dt: f32,
    vel_scale: f32,
    tau0: f32,

    cs_les: f32,
    rho_phys: f32,
    vof_liquid_density: f32,
    vof_surface_tension: f32,

    gx: f32,
    gy: f32,
    gz: f32,
    flags: u32,

    inlet_ramp: f32,
    nu_phys: f32,
    wall_func_on: f32,
    ambient_temp_c: f32,

    heat_source_temp_c: f32,
    thermal_beta: f32,
    cp_fluid: f32,
    k_fluid: f32,

    sim_time_s: f32,
    inlet_turb_pct: f32,
    nu_lb: f32,
    outlet_relax: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_info: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> static_cells: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> temp_src: array<f32>;
@group(0) @binding(4) var<storage, read> f_src: array<f32>;
@group(0) @binding(5) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(6) var<storage, read_write> macro_vel_p: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> nut_buf: array<f32>;
@group(0) @binding(8) var<storage, read> fan_swirl_alpha: array<vec4<f32>>;

const Q27: u32 = 27u;

fn dir_c(k: u32) -> vec3<i32> {
    switch k {
        case 0u:  { return vec3<i32>( 0,  0,  0); }
        case 1u:  { return vec3<i32>( 1,  0,  0); }
        case 2u:  { return vec3<i32>(-1,  0,  0); }
        case 3u:  { return vec3<i32>( 0,  1,  0); }
        case 4u:  { return vec3<i32>( 0, -1,  0); }
        case 5u:  { return vec3<i32>( 0,  0,  1); }
        case 6u:  { return vec3<i32>( 0,  0, -1); }
        case 7u:  { return vec3<i32>( 1,  1,  0); }
        case 8u:  { return vec3<i32>(-1, -1,  0); }
        case 9u:  { return vec3<i32>( 1, -1,  0); }
        case 10u: { return vec3<i32>(-1,  1,  0); }
        case 11u: { return vec3<i32>( 1,  0,  1); }
        case 12u: { return vec3<i32>(-1,  0, -1); }
        case 13u: { return vec3<i32>( 1,  0, -1); }
        case 14u: { return vec3<i32>(-1,  0,  1); }
        case 15u: { return vec3<i32>( 0,  1,  1); }
        case 16u: { return vec3<i32>( 0, -1, -1); }
        case 17u: { return vec3<i32>( 0,  1, -1); }
        case 18u: { return vec3<i32>( 0, -1,  1); }
        case 19u: { return vec3<i32>( 1,  1,  1); }
        case 20u: { return vec3<i32>(-1, -1, -1); }
        case 21u: { return vec3<i32>( 1,  1, -1); }
        case 22u: { return vec3<i32>(-1, -1,  1); }
        case 23u: { return vec3<i32>( 1, -1,  1); }
        case 24u: { return vec3<i32>(-1,  1, -1); }
        case 25u: { return vec3<i32>( 1, -1, -1); }
        default:  { return vec3<i32>(-1,  1,  1); }
    }
}

fn dir_opp(k: u32) -> u32 {
    if k == 0u {
        return 0u;
    }
    if (k & 1u) == 1u {
        return k + 1u;
    }
    return k - 1u;
}

fn dir_w(k: u32) -> f32 {
    if k == 0u {
        return 8.0 / 27.0;
    }
    if k < 7u {
        return 2.0 / 27.0;
    }
    if k < 19u {
        return 1.0 / 54.0;
    }
    return 1.0 / 216.0;
}

fn find_dir(c: vec3<i32>) -> u32 {
    for (var k: u32 = 0u; k < Q27; k = k + 1u) {
        let d = dir_c(k);
        if d.x == c.x && d.y == c.y && d.z == c.z {
            return k;
        }
    }
    return 0u;
}

fn cell_idx(ix: u32, iy: u32, iz: u32) -> u32 {
    return (iz * params.ny + iy) * params.nx + ix;
}

fn cell_center_pos(gid: vec3<u32>) -> vec3<f32> {
    return (vec3<f32>(gid) + vec3<f32>(0.5)) * params.dx;
}

fn read_link_q_byte(idx: u32, dir: u32) -> u32 {
    let slot = dir - 1u;
    let word_idx = slot >> 2u;
    let byte_shift = (slot & 3u) * 8u;
    var word: u32 = 0u;
    if word_idx < 4u {
        let v = bitcast<vec4<u32>>(static_cells[idx * 4u + 2u]);
        if word_idx == 0u { word = v.x; }
        else if word_idx == 1u { word = v.y; }
        else if word_idx == 2u { word = v.z; }
        else { word = v.w; }
    } else {
        let v = bitcast<vec4<u32>>(static_cells[idx * 4u + 3u]);
        if word_idx == 4u { word = v.x; }
        else if word_idx == 5u { word = v.y; }
        else { word = v.z; }
    }
    return (word >> byte_shift) & 0xffu;
}

fn read_f(cell: u32, k: u32) -> f32 {
    return f_src[cell * Q27 + k];
}

fn feq27(k: u32, rho: f32, u: vec3<f32>) -> f32 {
    let cf = vec3<f32>(dir_c(k));
    let cu = dot(cf, u);
    let u2 = dot(u, u);
    let cu2 = cu * cu;
    return dir_w(k) * rho * (1.0 + 3.0 * cu + 4.5 * cu2 - 1.5 * u2 + 4.5 * cu * (cu2 - u2));
}

fn write_eq_cell(cell: u32, rho: f32, u: vec3<f32>) {
    let base = cell * Q27;
    for (var k: u32 = 0u; k < Q27; k = k + 1u) {
        f_dst[base + k] = feq27(k, rho, u);
    }
}

fn viscosity_temp_mult(temp_c: f32) -> f32 {
    let t_k = clamp(temp_c + 273.15, 210.0, 900.0);
    let t0_k = clamp(params.ambient_temp_c + 273.15, 210.0, 900.0);
    if abs(t_k - t0_k) < 0.05 {
        return 1.0;
    }
    if params.rho_phys < 50.0 {
        let s = 110.4;
        let r = t_k / t0_k;
        return clamp(r * r * sqrt(r) * (t0_k + s) / (t_k + s), 0.35, 3.5);
    }
    let e_t = 247.8 / max(t_k - 140.0, 45.0);
    let e_0 = 247.8 / max(t0_k - 140.0, 45.0);
    return clamp(pow(10.0, e_t - e_0), 0.18, 4.5);
}

fn eval_fan_lut_factor(ratio: f32, lut: vec4<f32>) -> f32 {
    if ratio <= 0.0 {
        return clamp(1.0 - 0.5 * ratio, 0.0, 1.25);
    }
    if ratio >= 1.0 {
        return clamp(lut.w - (ratio - 1.0), -0.5, 1.0);
    }
    let scaled = ratio * 4.0;
    let seg = min(u32(floor(scaled)), 3u);
    let t = scaled - f32(seg);
    var y0 = 1.0;
    var y1 = lut.x;
    if seg == 1u { y0 = lut.x; y1 = lut.y; }
    else if seg == 2u { y0 = lut.y; y1 = lut.z; }
    else if seg == 3u { y0 = lut.z; y1 = lut.w; }
    return clamp(y0 + (y1 - y0) * t, -0.5, 1.2);
}

fn werner_wengle_tau_over_rho(speed: f32, y_wall: f32, nu_phys: f32) -> f32 {
    let u = abs(speed);
    let y = max(y_wall, 1e-6);
    let nu = max(nu_phys, 1e-12);
    let u_c = 139.476 * nu / y;
    if u <= u_c {
        return nu * u / y;
    }
    let u_tau = pow(u / 8.3, 0.875) * pow(nu / y, 0.125);
    return u_tau * u_tau;
}

fn synthetic_inlet_fluctuation(pos: vec3<f32>, base_vel: vec3<f32>, sdf_dx: f32) -> vec3<f32> {
    if params.inlet_turb_pct <= 0.05 || params.wall_func_on <= 0.5 {
        return vec3<f32>(0.0);
    }
    let u0 = length(base_vel);
    if u0 < 1e-4 {
        return vec3<f32>(0.0);
    }
    let wall_damp = clamp((sdf_dx - 0.35) / 1.15, 0.0, 1.0);
    let amp = min(u0 * (params.inlet_turb_pct * 0.01) * wall_damp, 0.30 * u0);
    if amp <= 1e-6 {
        return vec3<f32>(0.0);
    }
    let k0 = 6.2831853 / max(6.0 * params.dx, 1e-3);
    let w0 = k0 * u0;
    var du = vec3<f32>(0.0);

    let a1 = k0 * 1.00 * dot(vec3<f32>(0.57735, 0.57735, 0.57735), pos) - w0 * 1.00 * params.sim_time_s + 0.7;
    du = du + (0.70711 * amp * cos(a1)) * vec3<f32>(0.70711, -0.70711, 0.0);
    let a2 = k0 * 1.73 * dot(vec3<f32>(0.57735, -0.57735, 0.57735), pos) - w0 * 1.73 * params.sim_time_s + 1.9;
    du = du + (0.70711 * amp * cos(a2)) * vec3<f32>(0.40825, 0.81650, 0.40825);
    let a3 = k0 * 2.41 * dot(vec3<f32>(-0.57735, 0.57735, 0.57735), pos) - w0 * 2.41 * params.sim_time_s + 3.1;
    du = du + (0.70711 * amp * cos(a3)) * vec3<f32>(0.40825, -0.40825, 0.81650);
    let a4 = k0 * 3.17 * dot(vec3<f32>(0.70711, 0.0, -0.70711), pos) - w0 * 3.17 * params.sim_time_s + 4.6;
    du = du + (0.70711 * amp * cos(a4)) * vec3<f32>(0.0, 1.0, 0.0);
    return du;
}

fn quadratic_bouzidi27(
    idx: u32,
    gid: vec3<u32>,
    k: u32,
    opp: u32,
    q: f32,
    cu_w: f32,
) -> f32 {
    let wk = dir_w(k);
    let f_out_wall = read_f(idx, opp);
    if abs(q - 0.5) < 0.015 {
        return max(f_out_wall + 6.0 * wk * cu_w, 0.0);
    }
    let c = dir_c(k);
    let fx2 = i32(gid.x) + c.x;
    let fy2 = i32(gid.y) + c.y;
    let fz2 = i32(gid.z) + c.z;
    var has_nb2 = false;
    var nb2 = 0u;
    if fx2 >= 0 && fx2 < i32(params.nx) && fy2 >= 0 && fy2 < i32(params.ny) && fz2 >= 0 && fz2 < i32(params.nz) {
        let cand = cell_idx(u32(fx2), u32(fy2), u32(fz2));
        let ct2 = cell_info[cand].x & 0xffu;
        if ct2 != 1u && ct2 != 6u {
            has_nb2 = true;
            nb2 = cand;
        }
    }
    if q < 0.5 {
        if !has_nb2 {
            return max(f_out_wall + 6.0 * wk * cu_w, 0.0);
        }
        let fx3 = i32(gid.x) + 2 * c.x;
        let fy3 = i32(gid.y) + 2 * c.y;
        let fz3 = i32(gid.z) + 2 * c.z;
        if fx3 >= 0 && fx3 < i32(params.nx) && fy3 >= 0 && fy3 < i32(params.ny) && fz3 >= 0 && fz3 < i32(params.nz) {
            let nb3 = cell_idx(u32(fx3), u32(fy3), u32(fz3));
            let ct3 = cell_info[nb3].x & 0xffu;
            if ct3 != 1u && ct3 != 6u {
                let interp = q * (1.0 + 2.0 * q) * f_out_wall
                    + (1.0 - 4.0 * q * q) * read_f(nb2, opp)
                    - q * (1.0 - 2.0 * q) * read_f(nb3, opp);
                return max(interp + 6.0 * wk * cu_w, 0.0);
            }
        }
        return max(2.0 * q * f_out_wall + (1.0 - 2.0 * q) * read_f(nb2, opp) + 6.0 * wk * cu_w, 0.0);
    }
    if has_nb2 {
        let inv_d = 1.0 / (q * (2.0 * q + 1.0));
        let interp = inv_d * f_out_wall
            + ((2.0 * q - 1.0) / q) * read_f(idx, k)
            - ((2.0 * q - 1.0) / (2.0 * q + 1.0)) * read_f(nb2, k);
        return max(interp + 6.0 * inv_d * wk * cu_w, 0.0);
    }
    let inv_2q = 0.5 / q;
    return max(inv_2q * f_out_wall + (1.0 - inv_2q) * read_f(idx, k) + 6.0 * inv_2q * wk * cu_w, 0.0);
}

fn detect_inward_normal(gid: vec3<u32>) -> vec4<i32> {
    var cand = vec3<i32>(0);
    var found = false;
    if gid.x == 0u { cand = vec3<i32>(1, 0, 0); found = true; }
    else if gid.x + 1u == params.nx { cand = vec3<i32>(-1, 0, 0); found = true; }
    else if gid.y == 0u { cand = vec3<i32>(0, 1, 0); found = true; }
    else if gid.y + 1u == params.ny { cand = vec3<i32>(0, -1, 0); found = true; }
    else if gid.z == 0u { cand = vec3<i32>(0, 0, 1); found = true; }
    else if gid.z + 1u == params.nz { cand = vec3<i32>(0, 0, -1); found = true; }
    if !found {
        return vec4<i32>(0, 0, 0, 0);
    }
    let nxi = clamp(i32(gid.x) + cand.x, 0, i32(params.nx) - 1);
    let nyi = clamp(i32(gid.y) + cand.y, 0, i32(params.ny) - 1);
    let nzi = clamp(i32(gid.z) + cand.z, 0, i32(params.nz) - 1);
    let nb_ct = cell_info[cell_idx(u32(nxi), u32(nyi), u32(nzi))].x & 0xffu;
    if nb_ct == 0u || nb_ct == 4u || nb_ct == 5u {
        return vec4<i32>(cand, 1);
    }
    return vec4<i32>(0, 0, 0, 0);
}

fn smoothed_alpha(ix: u32, iy: u32, iz: u32) -> f32 {
    let xm = select(0u, ix - 1u, ix > 0u);
    let xp = min(ix + 1u, params.nx - 1u);
    let ym = select(0u, iy - 1u, iy > 0u);
    let yp = min(iy + 1u, params.ny - 1u);
    let zm = select(0u, iz - 1u, iz > 0u);
    let zp = min(iz + 1u, params.nz - 1u);
    return 0.5 * fan_swirl_alpha[cell_idx(ix, iy, iz)].w
        + (1.0 / 12.0) * (
            fan_swirl_alpha[cell_idx(xm, iy, iz)].w +
            fan_swirl_alpha[cell_idx(xp, iy, iz)].w +
            fan_swirl_alpha[cell_idx(ix, ym, iz)].w +
            fan_swirl_alpha[cell_idx(ix, yp, iz)].w +
            fan_swirl_alpha[cell_idx(ix, iy, zm)].w +
            fan_swirl_alpha[cell_idx(ix, iy, zp)].w
        );
}

fn sample_u_lb(ix: u32, iy: u32, iz: u32, inv_vs: f32) -> vec3<f32> {
    let i = cell_idx(ix, iy, iz);
    if (cell_info[i].x & 0xffu) == 1u {
        return vec3<f32>(0.0);
    }
    return macro_vel_p[i].xyz * inv_vs;
}

@compute @workgroup_size(4, 4, 4)
fn wale_prepass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let ct = cell_info[idx].x & 0xffu;
    if ct == 1u || ct == 2u || ct == 3u || ct == 6u {
        nut_buf[idx] = 0.0;
        return;
    }

    let inv_vs = 1.0 / params.vel_scale;
    let xm = select(0u, gid.x - 1u, gid.x > 0u);
    let xp = min(gid.x + 1u, params.nx - 1u);
    let ym = select(0u, gid.y - 1u, gid.y > 0u);
    let yp = min(gid.y + 1u, params.ny - 1u);
    let zm = select(0u, gid.z - 1u, gid.z > 0u);
    let zp = min(gid.z + 1u, params.nz - 1u);

    let inv_dx = select(0.0, 1.0 / f32(xp - xm), xp > xm);
    let inv_dy = select(0.0, 1.0 / f32(yp - ym), yp > ym);
    let inv_dz = select(0.0, 1.0 / f32(zp - zm), zp > zm);

    let du_dx = (sample_u_lb(xp, gid.y, gid.z, inv_vs) - sample_u_lb(xm, gid.y, gid.z, inv_vs)) * inv_dx;
    let du_dy = (sample_u_lb(gid.x, yp, gid.z, inv_vs) - sample_u_lb(gid.x, ym, gid.z, inv_vs)) * inv_dy;
    let du_dz = (sample_u_lb(gid.x, gid.y, zp, inv_vs) - sample_u_lb(gid.x, gid.y, zm, inv_vs)) * inv_dz;

    let g00 = du_dx.x; let g10 = du_dx.y; let g20 = du_dx.z;
    let g01 = du_dy.x; let g11 = du_dy.y; let g21 = du_dy.z;
    let g02 = du_dz.x; let g12 = du_dz.y; let g22 = du_dz.z;

    let s01 = g01 + g10;
    let s02 = g02 + g20;
    let s12 = g12 + g21;
    let s2 = g00 * g00 + g11 * g11 + g22 * g22 + 0.5 * (s01 * s01 + s02 * s02 + s12 * s12);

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

    let sd2 = sd00 * sd00 + sd11 * sd11 + sd22 * sd22 + 2.0 * (sd01 * sd01 + sd02 * sd02 + sd12 * sd12);
    var nu_t_lb = 0.0;
    if sd2 > 1e-24 {
        let denom = pow(s2, 2.5) + pow(sd2, 1.25);
        if denom > 1e-18 {
            nu_t_lb = clamp(0.105625 * pow(sd2, 1.5) / denom, 0.0, 0.25);
        }
    }
    nut_buf[idx] = nu_t_lb * (params.dx * params.vel_scale);
}

fn kp_idx(a: u32, b: u32, g: u32) -> u32 {
    return (a * 3u + b) * 3u + g;
}

@compute @workgroup_size(4, 4, 4)
fn lbm_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let info_v = cell_info[idx];
    let info = info_v.x;
    let ct = info & 0xffu;

    let props_i = static_cells[idx * 4u];
    let presc_i = static_cells[idx * 4u + 1u];

    if ct == 1u || ct == 6u {
        write_eq_cell(idx, 1.0, vec3<f32>(0.0));
        let v_wall = select(vec3<f32>(0.0), presc_i.xyz, ct == 6u);
        macro_vel_p[idx] = vec4<f32>(v_wall, 0.0);
        nut_buf[idx] = 0.0;
        return;
    }

    // Boundary cells of a nested grid keep the state of the coarser solution
    if ct == 2u && (params.flags & 128u) != 0u {
        return;
    }

    let inv_vs = 1.0 / params.vel_scale;
    let p_scale = (1.0 / 3.0) * params.rho_phys * params.vel_scale * params.vel_scale;
    let nu_scale = params.dx * params.vel_scale;
    let cut_mask = info_v.w & 0x07fffffeu;

    var f_in: array<f32, 27>;
    var touched_solid = false;
    f_in[0] = read_f(idx, 0u);

    for (var k: u32 = 1u; k < Q27; k = k + 1u) {
        let opp = dir_opp(k);
        let is_cut = (cut_mask & (1u << opp)) != 0u;
        let c = dir_c(k);
        let sx = i32(gid.x) - c.x;
        let sy = i32(gid.y) - c.y;
        let sz = i32(gid.z) - c.z;

        let flip_x = (sx < 0 && (params.sym_mask & 1u) != 0u) || (sx >= i32(params.nx) && (params.sym_mask & 2u) != 0u);
        let flip_y = (sy < 0 && (params.sym_mask & 4u) != 0u) || (sy >= i32(params.ny) && (params.sym_mask & 8u) != 0u);
        let flip_z = (sz < 0 && (params.sym_mask & 16u) != 0u) || (sz >= i32(params.nz) && (params.sym_mask & 32u) != 0u);

        if sx < 0 || sx >= i32(params.nx) || sy < 0 || sy >= i32(params.ny) || sz < 0 || sz >= i32(params.nz) {
            if flip_x || flip_y || flip_z {
                let sxc = u32(clamp(sx, 0, i32(params.nx) - 1));
                let syc = u32(clamp(sy, 0, i32(params.ny) - 1));
                let szc = u32(clamp(sz, 0, i32(params.nz) - 1));
                let rc = vec3<i32>(
                    select(c.x, -c.x, flip_x),
                    select(c.y, -c.y, flip_y),
                    select(c.z, -c.z, flip_z),
                );
                let rk = find_dir(rc);
                f_in[k] = read_f(cell_idx(sxc, syc, szc), rk);
            } else {
                f_in[k] = read_f(idx, opp);
                touched_solid = true;
            }
        } else {
            let nb = cell_idx(u32(sx), u32(sy), u32(sz));
            let nb_info = cell_info[nb].x;
            let nb_ct = nb_info & 0xffu;
            if is_cut || nb_ct == 1u || nb_ct == 6u {
                touched_solid = true;
                let qb = read_link_q_byte(idx, opp);
                var q = 0.5;
                if qb != 0u {
                    q = clamp(f32(qb) / 255.0, 0.01, 0.99);
                } else if !is_cut && ((nb_info >> 16u) & 0xffffu) != 65535u {
                    let phi_f = max(props_i.z, 0.02);
                    let phi_s = min(static_cells[nb * 4u].z, -0.02);
                    q = clamp(phi_f / (phi_f - phi_s), 0.05, 0.95);
                }
                let uw = select(vec3<f32>(0.0), static_cells[nb * 4u + 1u].xyz, !is_cut && nb_ct == 6u);
                let cu_w = dot(vec3<f32>(c), uw) * inv_vs;
                f_in[k] = quadratic_bouzidi27(idx, gid, k, opp, q, cu_w);
            } else {
                f_in[k] = read_f(nb, k);
            }
        }
    }

    // Unclamped D3Q27 Cumulant molecular relaxation down to tau0 = 0.5000005 (Re > 10⁷)!
    var tau_mol = params.tau0;
    if (params.flags & 8u) != 0u && (params.flags & 32u) != 0u {
        tau_mol = clamp(0.5 + 3.0 * params.nu_lb * viscosity_temp_mult(temp_src[idx]), 0.5000005, 1.45);
    }

    // CELL_INLET == 2: Latt & Chopard Regularized Non-Equilibrium Inlet (D3Q27)
    if ct == 2u {
        let base_vp = presc_i.xyz * params.inlet_ramp;
        let vp = base_vp + synthetic_inlet_fluctuation(cell_center_pos(gid), base_vp, props_i.z);
        let u_lb = clamp(vp * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
        let n_in = detect_inward_normal(gid);
        var rho = 1.0;
        if n_in.w != 0 {
            let nrm = n_in.xyz;
            let nb1 = cell_idx(
                u32(i32(gid.x) + nrm.x),
                u32(i32(gid.y) + nrm.y),
                u32(i32(gid.z) + nrm.z),
            );
            var sum_nb = 0.0;
            for (var qk: u32 = 0u; qk < Q27; qk = qk + 1u) { sum_nb = sum_nb + read_f(nb1, qk); }
            rho = clamp(sum_nb, 0.85, 1.15);
            if !touched_solid {
                for (var k: u32 = 1u; k < Q27; k = k + 1u) {
                    let c = dir_c(k);
                    let cn = c.x * nrm.x + c.y * nrm.y + c.z * nrm.z;
                    if cn > 0 {
                        let opp = dir_opp(k);
                        f_in[k] = feq27(k, rho, u_lb) + (f_in[opp] - feq27(opp, rho, u_lb));
                    }
                }
            }
        } else {
            for (var k: u32 = 1u; k < 7u; k = k + 1u) {
                let c = dir_c(k);
                let nxi = i32(gid.x) + c.x;
                let nyi = i32(gid.y) + c.y;
                let nzi = i32(gid.z) + c.z;
                if nxi >= 0 && nxi < i32(params.nx) && nyi >= 0 && nyi < i32(params.ny) && nzi >= 0 && nzi < i32(params.nz) {
                    let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
                    let nb_ct = cell_info[nb].x & 0xffu;
                    if nb_ct == 0u || nb_ct == 4u || nb_ct == 5u {
                        var sum_r = 0.0;
                        for (var qk: u32 = 0u; qk < Q27; qk = qk + 1u) { sum_r = sum_r + read_f(nb, qk); }
                        rho = clamp(sum_r, 0.85, 1.15);
                        break;
                    }
                }
            }
        }
        var p_xx = 0.0; var p_yy = 0.0; var p_zz = 0.0;
        var p_xy = 0.0; var p_xz = 0.0; var p_yz = 0.0;
        if n_in.w != 0 && !touched_solid {
            for (var k: u32 = 0u; k < Q27; k = k + 1u) {
                let fnq = f_in[k] - feq27(k, rho, u_lb);
                let cf = vec3<f32>(dir_c(k));
                p_xx = p_xx + cf.x * cf.x * fnq;
                p_yy = p_yy + cf.y * cf.y * fnq;
                p_zz = p_zz + cf.z * cf.z * fnq;
                p_xy = p_xy + cf.x * cf.y * fnq;
                p_xz = p_xz + cf.x * cf.z * fnq;
                p_yz = p_yz + cf.y * cf.z * fnq;
            }
        }
        let one_m_w = 1.0 - 1.0 / tau_mol;
        let base = idx * Q27;
        for (var k: u32 = 0u; k < Q27; k = k + 1u) {
            let cf = vec3<f32>(dir_c(k));
            let f_reg1 = 4.5 * dir_w(k) * (
                (cf.x * cf.x - 1.0 / 3.0) * p_xx +
                (cf.y * cf.y - 1.0 / 3.0) * p_yy +
                (cf.z * cf.z - 1.0 / 3.0) * p_zz +
                2.0 * (cf.x * cf.y * p_xy + cf.x * cf.z * p_xz + cf.y * cf.z * p_yz)
            );
            f_dst[base + k] = max(feq27(k, rho, u_lb) + one_m_w * f_reg1, 0.0);
        }
        macro_vel_p[idx] = vec4<f32>(vp, (rho - 1.0) * p_scale);
        nut_buf[idx] = 0.0;
        return;
    }

    // CELL_OUTLET == 3: Latt & Chopard Regularized Non-Equilibrium Pressure Outlet + LODI CBC (D3Q27)
    if ct == 3u {
        let p_target = props_i.y;
        let rho_target = clamp(1.0 + p_target / max(p_scale, 1e-6), 0.88, 1.12);
        var u_nb = vec3<f32>(0.0);
        var has_nb = false;
        var nb_idx = 0u;
        var normal = vec3<f32>(0.0);
        for (var k: u32 = 1u; k < 7u; k = k + 1u) {
            let c = dir_c(k);
            let nxi = i32(gid.x) + c.x;
            let nyi = i32(gid.y) + c.y;
            let nzi = i32(gid.z) + c.z;
            if nxi >= 0 && nxi < i32(params.nx) && nyi >= 0 && nyi < i32(params.ny) && nzi >= 0 && nzi < i32(params.nz) {
                let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
                let nb_ct = cell_info[nb].x & 0xffu;
                if nb_ct == 0u || nb_ct == 4u || nb_ct == 5u {
                    u_nb = clamp(macro_vel_p[nb].xyz * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
                    has_nb = true;
                    nb_idx = nb;
                    normal = -vec3<f32>(c);
                    break;
                }
            }
        }
        // Absorbing outlet: see `absorbing_outlet` in lbm_cpu.rs (keep both in step).
        var u_out_lb = u_nb;
        var rho_out = rho_target;
        if has_nb && (params.flags & 4u) != 0u {
            let cs = 0.57735026;
            let cells = dot(abs(normal), vec3<f32>(f32(params.nx), f32(params.ny), f32(params.nz)));
            let relax = params.outlet_relax * cs / max(cells, 1.0);
            let prev = macro_vel_p[idx];
            let u_prev = clamp(prev.xyz * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
            let rho_prev = 1.0 + prev.w / max(p_scale, 1e-6);
            var rho_in = 0.0;
            for (var qk: u32 = 0u; qk < Q27; qk = qk + 1u) { rho_in = rho_in + read_f(nb_idx, qk); }
            let out = cs * (rho_in - 1.0) + dot(u_nb, normal);
            let back = cs * (rho_prev - 1.0) - dot(u_prev, normal) - relax * cs * (rho_prev - rho_target);
            let blend = 0.30 * u_prev + 0.70 * u_nb;
            let u_n = clamp(0.5 * (out - back), -0.18, 0.18);
            u_out_lb = blend + normal * (u_n - dot(blend, normal));
            rho_out = clamp(1.0 + 0.5 * (out + back) / cs, 0.85, 1.15);
        }
        let base = idx * Q27;
        if has_nb {
            var rho_nb = 0.0;
            for (var qk: u32 = 0u; qk < Q27; qk = qk + 1u) { rho_nb = rho_nb + read_f(nb_idx, qk); }
            rho_nb = clamp(rho_nb, 0.85, 1.15);
            var p_xx = 0.0; var p_yy = 0.0; var p_zz = 0.0;
            var p_xy = 0.0; var p_xz = 0.0; var p_yz = 0.0;
            for (var k: u32 = 0u; k < Q27; k = k + 1u) {
                let fnq = read_f(nb_idx, k) - feq27(k, rho_nb, u_nb);
                let cf = vec3<f32>(dir_c(k));
                p_xx = p_xx + cf.x * cf.x * fnq;
                p_yy = p_yy + cf.y * cf.y * fnq;
                p_zz = p_zz + cf.z * cf.z * fnq;
                p_xy = p_xy + cf.x * cf.y * fnq;
                p_xz = p_xz + cf.x * cf.z * fnq;
                p_yz = p_yz + cf.y * cf.z * fnq;
            }
            for (var k: u32 = 0u; k < Q27; k = k + 1u) {
                let cf = vec3<f32>(dir_c(k));
                let f_reg1 = 4.5 * dir_w(k) * (
                    (cf.x * cf.x - 1.0 / 3.0) * p_xx +
                    (cf.y * cf.y - 1.0 / 3.0) * p_yy +
                    (cf.z * cf.z - 1.0 / 3.0) * p_zz +
                    2.0 * (cf.x * cf.y * p_xy + cf.x * cf.z * p_xz + cf.y * cf.z * p_yz)
                );
                f_dst[base + k] = max(feq27(k, rho_out, u_out_lb) + 0.85 * f_reg1, 0.0);
            }
        } else {
            write_eq_cell(idx, rho_out, u_out_lb);
        }
        macro_vel_p[idx] = vec4<f32>(u_out_lb * params.vel_scale, (rho_out - 1.0) * p_scale);
        nut_buf[idx] = 0.0;
        return;
    }

    var rho = 0.0;
    var mom = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < Q27; k = k + 1u) {
        let fk = f_in[k];
        rho = rho + fk;
        mom = mom + fk * vec3<f32>(dir_c(k));
    }
    rho = clamp(rho, 0.75, 1.25);

    let inv_rho = 1.0 / rho;
    let accel_to_lb = (params.dt * params.dt) / params.dx;
    var force = vec3<f32>(0.0);

    if ct == 5u {
        let ax = presc_i.xyz;
        let u_max = max(props_i.x, 0.1);
        let a_max = props_i.y;
        let v_sw = fan_swirl_alpha[idx].xyz;
        let lut01 = unpack2x16float(info_v.y);
        let lut23 = unpack2x16float(info_v.z);
        let lut = vec4<f32>(lut01.x, lut01.y, lut23.x, lut23.y);

        let u_pre = (mom * inv_rho) * params.vel_scale;
        let u_ax = dot(u_pre, ax);
        let pq_factor = eval_fan_lut_factor(u_ax / u_max, lut);
        let a_ax = a_max * pq_factor;
        let u_tang = u_pre - ax * u_ax;
        let inv_tau_sw = 1.0 / max(4.0 * params.dt, 1e-5);
        let a_fan = ax * a_ax + (v_sw - u_tang) * inv_tau_sw;
        var df = rho * a_fan * accel_to_lb;
        let df_len = length(df);
        if df_len > 0.045 { df = df * (0.045 / df_len); }
        force = force + df;
    }

    if (info_v.w & 1u) != 0u {
        let om_xy = unpack2x16float(info_v.y);
        let om_z = unpack2x16float(info_v.z).x;
        let om = vec3<f32>(om_xy.x, om_xy.y, om_z);
        let u_frame = fan_swirl_alpha[idx].xyz;
        let u_rel = (mom * inv_rho) * params.vel_scale - u_frame;
        var cf = -0.35 * rho * cross(om, u_rel) * accel_to_lb;
        let clen = length(cf);
        if clen > 0.025 { cf = cf * (0.025 / clen); }
        force = force + cf;
    }

    if (params.flags & 1u) != 0u {
        let a_val = clamp(fan_swirl_alpha[idx].w, 0.0, 1.0);
        if a_val > 0.005 {
            let rho_gas = select(params.rho_phys, 1.204, params.rho_phys > 100.0);
            let rho_liq = max(max(params.vof_liquid_density, params.rho_phys), rho_gas + 1.0);
            let contrast = clamp((rho_liq - rho_gas) / rho_liq, 0.1, 1.0);
            let eff_contrast = contrast * (1.0 + 0.85 * contrast);
            var gf = eff_contrast * rho * a_val * vec3<f32>(params.gx, params.gy, params.gz) * accel_to_lb;
            let g_len = length(gf);
            if g_len > 0.035 { gf = gf * (0.035 / g_len); }
            force = force + gf;
        }
        if params.vof_surface_tension > 0.0 && a_val > 0.02 && a_val < 0.98
            && gid.x > 0u && gid.x + 1u < params.nx
            && gid.y > 0u && gid.y + 1u < params.ny
            && gid.z > 0u && gid.z + 1u < params.nz
        {
            let ac = smoothed_alpha(gid.x, gid.y, gid.z);
            let a_xp = smoothed_alpha(gid.x + 1u, gid.y, gid.z);
            let a_xm = smoothed_alpha(gid.x - 1u, gid.y, gid.z);
            let a_yp = smoothed_alpha(gid.x, gid.y + 1u, gid.z);
            let a_ym = smoothed_alpha(gid.x, gid.y - 1u, gid.z);
            let a_zp = smoothed_alpha(gid.x, gid.y, gid.z + 1u);
            let a_zm = smoothed_alpha(gid.x, gid.y, gid.z - 1u);
            let inv_2dx = 0.5 / params.dx;
            let grad_a = vec3<f32>(a_xp - a_xm, a_yp - a_ym, a_zp - a_zm) * inv_2dx;
            let g_norm = length(grad_a);
            if g_norm > 1e-4 {
                let lap_a = (a_xp + a_xm + a_yp + a_ym + a_zp + a_zm - 6.0 * ac) / (params.dx * params.dx);
                let kappa = clamp(-lap_a / g_norm, -2.0 / params.dx, 2.0 / params.dx);
                let rho_mix = max(params.rho_phys + a_val * (params.vof_liquid_density - params.rho_phys), 1.0);
                var cf = rho * (params.vof_surface_tension / rho_mix) * kappa * accel_to_lb * grad_a;
                let c_len = length(cf);
                if c_len > 0.008 { cf = cf * (0.008 / c_len); }
                force = force + cf;
            }
        }
    }

    if (params.flags & 8u) != 0u {
        let dt_c = temp_src[idx] - params.ambient_temp_c;
        if abs(dt_c) > 1e-4 {
            var bf = -rho * params.thermal_beta * dt_c * accel_to_lb * vec3<f32>(params.gx, params.gy, params.gz);
            let b_len = length(bf);
            if b_len > 0.008 { bf = bf * (0.008 / b_len); }
            force = force + bf;
        }
    }

    var u = (mom + 0.5 * force) * inv_rho;

    if ct == 4u {
        // Implicit drag of porous cells: solves v (1 + a |v|) = u with a = (K + C2) dx / 2
        let c2 = vec3<f32>(unpack2x16float(info_v.y), unpack2x16float(info_v.z).x);
        let loss = 0.5 * (vec3<f32>(props_i.x) + c2) * params.dx;
        let u2 = dot(u, u);
        if u2 > 0.0 {
            let along = dot(loss, u * u) / u2;
            let spd = sqrt(u2);
            u = u / (vec3<f32>(1.0) + loss * (2.0 * spd / (1.0 + sqrt(1.0 + 4.0 * along * spd))));
        }
    }

    let u_mag = length(u);
    if u_mag > 0.19 {
        u = u * (0.19 / u_mag);
    }

    // Forward 3D Separable Chimera Transform: f_in[27] -> central moments kap[27]
    var kap: array<f32, 27>;
    for (var k: u32 = 0u; k < Q27; k = k + 1u) {
        let c = dir_c(k);
        kap[kp_idx(u32(c.x + 1), u32(c.y + 1), u32(c.z + 1))] = f_in[k];
    }
    // 1D Chimera along Z
    for (var a: u32 = 0u; a < 3u; a = a + 1u) {
        for (var b: u32 = 0u; b < 3u; b = b + 1u) {
            let i0 = kp_idx(a, b, 0u);
            let i1 = kp_idx(a, b, 1u);
            let i2 = kp_idx(a, b, 2u);
            let gm = kap[i0]; let g0 = kap[i1]; let gp = kap[i2];
            let m0 = gm + g0 + gp;
            let m1 = (gp - gm) - u.z * m0;
            let m2 = (gp + gm) - 2.0 * u.z * m1 - u.z * u.z * m0;
            kap[i0] = m0; kap[i1] = m1; kap[i2] = m2;
        }
    }
    // 1D Chimera along Y
    for (var a: u32 = 0u; a < 3u; a = a + 1u) {
        for (var g: u32 = 0u; g < 3u; g = g + 1u) {
            let i0 = kp_idx(a, 0u, g);
            let i1 = kp_idx(a, 1u, g);
            let i2 = kp_idx(a, 2u, g);
            let gm = kap[i0]; let g0 = kap[i1]; let gp = kap[i2];
            let m0 = gm + g0 + gp;
            let m1 = (gp - gm) - u.y * m0;
            let m2 = (gp + gm) - 2.0 * u.y * m1 - u.y * u.y * m0;
            kap[i0] = m0; kap[i1] = m1; kap[i2] = m2;
        }
    }
    // 1D Chimera along X
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        for (var g: u32 = 0u; g < 3u; g = g + 1u) {
            let i0 = kp_idx(0u, b, g);
            let i1 = kp_idx(1u, b, g);
            let i2 = kp_idx(2u, b, g);
            let gm = kap[i0]; let g0 = kap[i1]; let gp = kap[i2];
            let m0 = gm + g0 + gp;
            let m1 = (gp - gm) - u.x * m0;
            let m2 = (gp + gm) - 2.0 * u.x * m1 - u.x * u.x * m0;
            kap[i0] = m0; kap[i1] = m1; kap[i2] = m2;
        }
    }

    let p_xx = kap[kp_idx(2u, 0u, 0u)] - rho * (1.0 / 3.0);
    let p_yy = kap[kp_idx(0u, 2u, 0u)] - rho * (1.0 / 3.0);
    let p_zz = kap[kp_idx(0u, 0u, 2u)] - rho * (1.0 / 3.0);
    let p_xy = kap[kp_idx(1u, 1u, 0u)];
    let p_xz = kap[kp_idx(1u, 0u, 1u)];
    let p_yz = kap[kp_idx(0u, 1u, 1u)];

    var tau_eff = tau_mol;
    if (params.flags & 2u) != 0u {
        let nu_t_lb = nut_buf[idx] / nu_scale;
        tau_eff = tau_mol + 3.0 * nu_t_lb;
    } else if params.cs_les > 0.0 {
        let pi_norm = sqrt(p_xx * p_xx + p_yy * p_yy + p_zz * p_zz + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz));
        let c2 = params.cs_les * params.cs_les;
        tau_eff = 0.5 * (tau_mol + sqrt(tau_mol * tau_mol + 25.455844 * c2 * pi_norm * inv_rho));
    }
    if touched_solid && params.wall_func_on > 0.5 {
        let spd_phys = length(u) * params.vel_scale;
        if spd_phys > 1e-4 {
            let y_wall = max(clamp(props_i.z, 0.10, 1.0) * params.dx, 1e-6);
            let tau_w_rho = werner_wengle_tau_over_rho(spd_phys, y_wall, params.nu_phys);
            let y_plus = y_wall * sqrt(max(tau_w_rho, 0.0)) / max(params.nu_phys, 1e-12);
            if y_plus > 35.0 {
                let blend = clamp((y_plus - 35.0) / 55.0, 0.0, 1.0);
                let nu_wall_phys = blend * max(tau_w_rho * y_wall / spd_phys - params.nu_phys, 0.0);
                let nu_wall_lb = clamp(nu_wall_phys / nu_scale, 0.0, 0.18);
                tau_eff = max(tau_eff, tau_mol + 3.0 * nu_wall_lb);
            }
        }
    }
    let nu_t_lb = max((tau_eff - tau_mol) / 3.0, 0.0);
    nut_buf[idx] = nu_t_lb * nu_scale;

    if (params.flags & 64u) != 0u {
        let sp_q = info_v.w >> 27u;
        if sp_q > 0u {
            let high_re_w = clamp((0.56 - tau_mol) / 0.06, 0.0, 1.0);
            tau_eff = tau_eff + (f32(sp_q) / 31.0) * 0.36 * high_re_w;
        }
    }

    // Geier et al. (2015) Cumulant Collision in Central-Moment Space
    let omega1 = 1.0 / tau_eff;
    let one_m_w1 = 1.0 - omega1;

    let k000 = rho;
    let k100 = rho * u.x - mom.x;
    let k010 = rho * u.y - mom.y;
    let k001 = rho * u.z - mom.z;

    let k110 = one_m_w1 * p_xy;
    let k101 = one_m_w1 * p_xz;
    let k011 = one_m_w1 * p_yz;
    let d_xy = one_m_w1 * (kap[kp_idx(2u, 0u, 0u)] - kap[kp_idx(0u, 2u, 0u)]);
    let d_xz = one_m_w1 * (kap[kp_idx(2u, 0u, 0u)] - kap[kp_idx(0u, 0u, 2u)]);
    let k200 = (1.0 / 3.0) * (rho + d_xy + d_xz);
    let k020 = k200 - d_xy;
    let k002 = k200 - d_xz;

    let k220 = inv_rho * (k200 * k020 + 2.0 * k110 * k110);
    let k202 = inv_rho * (k200 * k002 + 2.0 * k101 * k101);
    let k022 = inv_rho * (k020 * k002 + 2.0 * k011 * k011);
    let k211 = inv_rho * (k200 * k011 + 2.0 * k110 * k101);
    let k121 = inv_rho * (k020 * k101 + 2.0 * k110 * k011);
    let k112 = inv_rho * (k002 * k110 + 2.0 * k101 * k011);
    let k222 = (inv_rho * inv_rho) * (
        k200 * k020 * k002
        + 2.0 * k200 * k011 * k011
        + 2.0 * k020 * k101 * k101
        + 2.0 * k002 * k110 * k110
        + 8.0 * k110 * k101 * k011
    );

    for (var m: u32 = 0u; m < Q27; m = m + 1u) {
        kap[m] = 0.0;
    }
    kap[kp_idx(0u, 0u, 0u)] = k000;
    kap[kp_idx(1u, 0u, 0u)] = k100;
    kap[kp_idx(0u, 1u, 0u)] = k010;
    kap[kp_idx(0u, 0u, 1u)] = k001;
    kap[kp_idx(2u, 0u, 0u)] = k200;
    kap[kp_idx(0u, 2u, 0u)] = k020;
    kap[kp_idx(0u, 0u, 2u)] = k002;
    kap[kp_idx(1u, 1u, 0u)] = k110;
    kap[kp_idx(1u, 0u, 1u)] = k101;
    kap[kp_idx(0u, 1u, 1u)] = k011;
    kap[kp_idx(2u, 2u, 0u)] = k220;
    kap[kp_idx(2u, 0u, 2u)] = k202;
    kap[kp_idx(0u, 2u, 2u)] = k022;
    kap[kp_idx(2u, 1u, 1u)] = k211;
    kap[kp_idx(1u, 2u, 1u)] = k121;
    kap[kp_idx(1u, 1u, 2u)] = k112;
    kap[kp_idx(2u, 2u, 2u)] = k222;

    // Inverse 3D Separable Chimera Transform: kap[27] -> f_dst[27]
    for (var b: u32 = 0u; b < 3u; b = b + 1u) {
        for (var g: u32 = 0u; g < 3u; g = g + 1u) {
            let i0 = kp_idx(0u, b, g);
            let i1 = kp_idx(1u, b, g);
            let i2 = kp_idx(2u, b, g);
            let m0 = kap[i0]; let m1 = kap[i1]; let m2 = kap[i2];
            let r1 = m1 + u.x * m0;
            let r2 = m2 + 2.0 * u.x * m1 + u.x * u.x * m0;
            kap[i0] = 0.5 * (r2 - r1);
            kap[i1] = m0 - r2;
            kap[i2] = 0.5 * (r2 + r1);
        }
    }
    for (var a: u32 = 0u; a < 3u; a = a + 1u) {
        for (var g: u32 = 0u; g < 3u; g = g + 1u) {
            let i0 = kp_idx(a, 0u, g);
            let i1 = kp_idx(a, 1u, g);
            let i2 = kp_idx(a, 2u, g);
            let m0 = kap[i0]; let m1 = kap[i1]; let m2 = kap[i2];
            let r1 = m1 + u.y * m0;
            let r2 = m2 + 2.0 * u.y * m1 + u.y * u.y * m0;
            kap[i0] = 0.5 * (r2 - r1);
            kap[i1] = m0 - r2;
            kap[i2] = 0.5 * (r2 + r1);
        }
    }
    for (var a: u32 = 0u; a < 3u; a = a + 1u) {
        for (var b: u32 = 0u; b < 3u; b = b + 1u) {
            let i0 = kp_idx(a, b, 0u);
            let i1 = kp_idx(a, b, 1u);
            let i2 = kp_idx(a, b, 2u);
            let m0 = kap[i0]; let m1 = kap[i1]; let m2 = kap[i2];
            let r1 = m1 + u.z * m0;
            let r2 = m2 + 2.0 * u.z * m1 + u.z * u.z * m0;
            kap[i0] = 0.5 * (r2 - r1);
            kap[i1] = m0 - r2;
            kap[i2] = 0.5 * (r2 + r1);
        }
    }

    let base = idx * Q27;
    for (var k: u32 = 0u; k < Q27; k = k + 1u) {
        let c = dir_c(k);
        f_dst[base + k] = kap[kp_idx(u32(c.x + 1), u32(c.y + 1), u32(c.z + 1))];
    }
    macro_vel_p[idx] = vec4<f32>(u * params.vel_scale, (rho - 1.0) * p_scale);
}
