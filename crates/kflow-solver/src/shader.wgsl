// GPU WGSL Compute Shader for Contract-Grade 3D Fluid Dynamics:
// - FP16S Shifted Distribution Storage (`pack2x16float` / `unpack2x16float`, 47.4% VRAM reduction, zero extensions)
// - D3Q19 3rd-Order Recursive-Regularized LBM (RR-LBM, Malaspinas 2015) for high-Re accuracy & stability
// - WALE / Smagorinsky LES + Werner-Wengle Wall Model + Bouzidi (2001) Curved-Wall & Ladd Moving-Wall Bounce-Back
// - Characteristic Non-Reflecting Outlet (CBC) + Multi-Point Datasheet Fan P-Q & Swirl + Anisotropic Forchheimer Porous
// - 3D Thermal Boussinesq Natural Convection Buoyancy + Multiphase VOF Gravity & CSF Surface Tension

struct Params {
    nx: u32,
    ny: u32,
    nz: u32,
    sym_mask: u32, // bits 0..5 for -X,+X,-Y,+Y,-Z,+Z FreeSlipSymmetry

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
    flags: u32, // bit 0: multiphase_vof, bit 1: wale_les, bit 2: non_reflecting_outlet, bit 3: thermal_enabled

    inlet_ramp: f32,
    nu_phys: f32,
    wall_func_on: f32,
    ambient_temp_c: f32,

    heat_source_temp_c: f32,
    thermal_beta: f32,
    cp_fluid: f32,
    k_fluid: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
// .x: low 8 = cell_type, bits 8..15 = thermal_mode, bits 16..31 = part_index
// .y: pack2x16float(fan_lut[0..1] or porous_c2.xy)
// .z: pack2x16float(fan_lut[2..3] or vec2(porous_c2.z, 0.0))
@group(0) @binding(1) var<storage, read> cell_info: array<vec4<u32>>;
// Interleaved per-cell static properties (2 * idx + 0 = props, 2 * idx + 1 = presc_vel):
// props: (x: porous_loss or fan_u_max, y: fan_a_max or outlet_gauge_pa, z: solid_sdf_dx, w: thermal_k_w_mk)
// presc: (xyz: inlet/moving_wall vel or fan_axis, w: thermal_power_or_temp)
@group(0) @binding(2) var<storage, read> static_cells: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> temp_src: array<f32>;
@group(0) @binding(4) var<storage, read> f_src: array<u32>;
@group(0) @binding(5) var<storage, read_write> f_dst: array<u32>;
@group(0) @binding(6) var<storage, read_write> macro_vel_p: array<vec4<f32>>; // xyz: vel [m/s], w: p [Pa]
@group(0) @binding(7) var<storage, read_write> nut_buf: array<f32>;
@group(0) @binding(8) var<storage, read> fan_swirl_alpha: array<vec4<f32>>; // xyz: fan swirl [m/s], w: VOF liquid alpha

const Q: u32 = 19u;
const WORDS_PER_CELL: u32 = 10u;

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
        default:  { return vec3<i32>( 0, -1,  1); }
    }
}

fn dir_opp(k: u32) -> u32 {
    switch k {
        case 0u:  { return 0u; }
        case 1u:  { return 2u; }
        case 2u:  { return 1u; }
        case 3u:  { return 4u; }
        case 4u:  { return 3u; }
        case 5u:  { return 6u; }
        case 6u:  { return 5u; }
        case 7u:  { return 8u; }
        case 8u:  { return 7u; }
        case 9u:  { return 10u; }
        case 10u: { return 9u; }
        case 11u: { return 12u; }
        case 12u: { return 11u; }
        case 13u: { return 14u; }
        case 14u: { return 13u; }
        case 15u: { return 16u; }
        case 16u: { return 15u; }
        case 17u: { return 18u; }
        default:  { return 17u; }
    }
}

fn dir_w(k: u32) -> f32 {
    if k == 0u {
        return 1.0 / 3.0;
    }
    if k < 7u {
        return 1.0 / 18.0;
    }
    return 1.0 / 36.0;
}

fn find_dir(c: vec3<i32>) -> u32 {
    for (var k: u32 = 0u; k < Q; k = k + 1u) {
        let d = dir_c(k);
        if d.x == c.x && d.y == c.y && d.z == c.z {
            return k;
        }
    }
    return 0u;
}

fn feq(k: u32, rho: f32, u: vec3<f32>) -> f32 {
    let c = vec3<f32>(dir_c(k));
    let cu = dot(c, u);
    let u2 = dot(u, u);
    return dir_w(k) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
}

fn read_f(c_idx: u32, k: u32) -> f32 {
    let pair = unpack2x16float(f_src[c_idx * WORDS_PER_CELL + (k >> 1u)]);
    let df = select(pair.x, pair.y, (k & 1u) != 0u);
    return dir_w(k) + df;
}

fn write_rest_cell(c_idx: u32) {
    let base = c_idx * WORDS_PER_CELL;
    for (var w: u32 = 0u; w < WORDS_PER_CELL; w = w + 1u) {
        f_dst[base + w] = 0u;
    }
}

fn write_eq_cell(c_idx: u32, rho: f32, u: vec3<f32>) {
    let base = c_idx * WORDS_PER_CELL;
    for (var w: u32 = 0u; w < 9u; w = w + 1u) {
        let k0 = w * 2u;
        let k1 = k0 + 1u;
        let df0 = feq(k0, rho, u) - dir_w(k0);
        let df1 = feq(k1, rho, u) - dir_w(k1);
        f_dst[base + w] = pack2x16float(vec2<f32>(df0, df1));
    }
    f_dst[base + 9u] = pack2x16float(vec2<f32>(feq(18u, rho, u) - dir_w(18u), 0.0));
}

fn cell_idx(ix: u32, iy: u32, iz: u32) -> u32 {
    return (iz * params.ny + iy) * params.nx + ix;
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
    if seg == 1u {
        y0 = lut.x;
        y1 = lut.y;
    } else if seg == 2u {
        y0 = lut.y;
        y1 = lut.z;
    } else if seg >= 3u {
        y0 = lut.z;
        y1 = lut.w;
    }
    return clamp(y0 + (y1 - y0) * t, -0.5, 1.2);
}

fn sample_u_lb(ix: u32, iy: u32, iz: u32, inv_vs: f32) -> vec3<f32> {
    let i = cell_idx(ix, iy, iz);
    if (cell_info[i].x & 0xffu) == 1u {
        return vec3<f32>(0.0);
    }
    return macro_vel_p[i].xyz * inv_vs;
}

/// Race-free WALE (Nicoud & Ducros 1999) prepass: reads `macro_vel_p` and writes lattice `nu_t_lb` into `nut_buf`.
@compute @workgroup_size(4, 4, 4)
fn wale_prepass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let ct = cell_info[idx].x & 0xffu;
    if ct == 1u || ct == 6u {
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

    let gx_v = (sample_u_lb(xp, gid.y, gid.z, inv_vs) - sample_u_lb(xm, gid.y, gid.z, inv_vs)) * inv_dx;
    let gy_v = (sample_u_lb(gid.x, yp, gid.z, inv_vs) - sample_u_lb(gid.x, ym, gid.z, inv_vs)) * inv_dy;
    let gz_v = (sample_u_lb(gid.x, gid.y, zp, inv_vs) - sample_u_lb(gid.x, gid.y, zm, inv_vs)) * inv_dz;

    let g00 = gx_v.x; let g10 = gx_v.y; let g20 = gx_v.z;
    let g01 = gy_v.x; let g11 = gy_v.y; let g21 = gy_v.z;
    let g02 = gz_v.x; let g12 = gz_v.y; let g22 = gz_v.z;

    let s2 = g00 * g00 + g11 * g11 + g22 * g22
        + 0.5 * ((g01 + g10) * (g01 + g10) + (g02 + g20) * (g02 + g20) + (g12 + g21) * (g12 + g21));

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
        let denom = pow(max(s2, 0.0), 2.5) + pow(sd2, 1.25);
        if denom > 1e-18 {
            nu_t_lb = clamp(0.105625 * pow(sd2, 1.5) / denom, 0.0, 0.25);
        }
    }
    nut_buf[idx] = nu_t_lb;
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

@compute @workgroup_size(4, 4, 4)
fn lbm_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let info_v = cell_info[idx];
    let ct = info_v.x & 0xffu;

    // CELL_SOLID == 1 or CELL_MOVING_WALL == 6
    if ct == 1u || ct == 6u {
        let vw = select(vec3<f32>(0.0), static_cells[idx * 2u + 1u].xyz, ct == 6u);
        macro_vel_p[idx] = vec4<f32>(vw, 0.0);
        nut_buf[idx] = 0.0;
        write_rest_cell(idx);
        return;
    }

    let props_i = static_cells[idx * 2u];
    let presc_i = static_cells[idx * 2u + 1u];
    let inv_vs = 1.0 / params.vel_scale;
    let p_scale = (1.0 / 3.0) * params.rho_phys * params.vel_scale * params.vel_scale;

    var f_in: array<f32, 19>;
    var touched_solid = false;
    for (var k: u32 = 0u; k < Q; k = k + 1u) {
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
                f_in[k] = read_f(idx, dir_opp(k));
                touched_solid = true;
            }
        } else {
            let nb = cell_idx(u32(sx), u32(sy), u32(sz));
            let nb_ct = cell_info[nb].x & 0xffu;
            if nb_ct == 6u {
                // Ladd (1994) moving-wall momentum bounce-back
                touched_solid = true;
                let opp = dir_opp(k);
                let f_out_wall = read_f(idx, opp);
                let uw = static_cells[nb * 2u + 1u].xyz;
                let cu_w = dot(vec3<f32>(c), uw) * inv_vs;
                f_in[k] = max(f_out_wall + 6.0 * dir_w(k) * cu_w, 0.0);
            } else if nb_ct == 1u {
                touched_solid = true;
                let opp = dir_opp(k);
                let f_out_wall = read_f(idx, opp);
                let phi_f = max(props_i.z, 0.02);
                let phi_s = min(static_cells[nb * 2u].z, -0.02);
                let q = clamp(phi_f / (phi_f - phi_s), 0.10, 0.95);
                if abs(q - 0.5) < 0.02 {
                    f_in[k] = f_out_wall;
                } else if q < 0.5 {
                    let fx2 = i32(gid.x) + c.x;
                    let fy2 = i32(gid.y) + c.y;
                    let fz2 = i32(gid.z) + c.z;
                    if fx2 >= 0 && fx2 < i32(params.nx) && fy2 >= 0 && fy2 < i32(params.ny) && fz2 >= 0 && fz2 < i32(params.nz) {
                        let nb2 = cell_idx(u32(fx2), u32(fy2), u32(fz2));
                        let nb2_ct = cell_info[nb2].x & 0xffu;
                        if nb2_ct != 1u && nb2_ct != 6u {
                            f_in[k] = max(2.0 * q * f_out_wall + (1.0 - 2.0 * q) * read_f(nb2, opp), 0.0);
                        } else {
                            f_in[k] = f_out_wall;
                        }
                    } else {
                        f_in[k] = f_out_wall;
                    }
                } else {
                    let inv_2q = 0.5 / q;
                    f_in[k] = max(inv_2q * f_out_wall + (1.0 - inv_2q) * read_f(idx, k), 0.0);
                }
            } else {
                f_in[k] = read_f(nb, k);
            }
        }
    }

    // CELL_INLET == 2 (soft startup velocity ramp)
    if ct == 2u {
        let vp = presc_i.xyz * params.inlet_ramp;
        let u_lb = clamp(vp * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
        var rho = 1.0;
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
                    for (var q: u32 = 0u; q < Q; q = q + 1u) {
                        sum_r = sum_r + read_f(nb, q);
                    }
                    rho = clamp(sum_r, 0.85, 1.15);
                    break;
                }
            }
        }
        write_eq_cell(idx, rho, u_lb);
        macro_vel_p[idx] = vec4<f32>(vp, (rho - 1.0) * p_scale);
        nut_buf[idx] = 0.0;
        return;
    }

    // CELL_OUTLET == 3 (Characteristic Non-Reflecting Convective Outlet CBC + gauge pressure)
    if ct == 3u {
        let p_target = props_i.y;
        let rho_target = clamp(1.0 + p_target / max(p_scale, 1e-6), 0.88, 1.12);
        var u_nb = vec3<f32>(0.0);
        var has_nb = false;
        var nb_idx = 0u;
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
                    break;
                }
            }
        }
        let cbc_on = (params.flags & 4u) != 0u;
        var u_out_lb = u_nb;
        if cbc_on {
            let prev = clamp(macro_vel_p[idx].xyz * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
            u_out_lb = 0.35 * prev + 0.65 * u_nb;
        }
        if cbc_on && has_nb {
            var rho_nb = 0.0;
            for (var q: u32 = 0u; q < Q; q = q + 1u) {
                rho_nb = rho_nb + read_f(nb_idx, q);
            }
            rho_nb = clamp(rho_nb, 0.85, 1.15);
            var f_cbc: array<f32, 19>;
            for (var k: u32 = 0u; k < Q; k = k + 1u) {
                let f_neq_nb = read_f(nb_idx, k) - feq(k, rho_nb, u_nb);
                f_cbc[k] = max(feq(k, rho_target, u_out_lb) + 0.45 * f_neq_nb, 0.0);
            }
            let base = idx * WORDS_PER_CELL;
            for (var w: u32 = 0u; w < 9u; w = w + 1u) {
                let k0 = w * 2u;
                let k1 = k0 + 1u;
                f_dst[base + w] = pack2x16float(vec2<f32>(f_cbc[k0] - dir_w(k0), f_cbc[k1] - dir_w(k1)));
            }
            f_dst[base + 9u] = pack2x16float(vec2<f32>(f_cbc[18] - dir_w(18u), 0.0));
        } else {
            write_eq_cell(idx, rho_target, u_out_lb);
        }
        macro_vel_p[idx] = vec4<f32>(u_out_lb * params.vel_scale, p_target);
        nut_buf[idx] = 0.0;
        return;
    }

    var rho = 0.0;
    var mom = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < Q; k = k + 1u) {
        let fk = f_in[k];
        rho = rho + fk;
        mom = mom + fk * vec3<f32>(dir_c(k));
    }
    rho = clamp(rho, 0.75, 1.25);

    let inv_rho = 1.0 / rho;
    let accel_to_lb = (params.dt * params.dt) / params.dx;

    var force = vec3<f32>(0.0);

    // CELL_FAN_DISK == 5: Multi-point datasheet P-Q LUT axial thrust + rotating blade helical swirl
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
        let ratio = u_ax / u_max;
        let pq_factor = eval_fan_lut_factor(ratio, lut);
        let a_ax = a_max * pq_factor;
        let u_tang = u_pre - ax * u_ax;
        let inv_tau_sw = 1.0 / max(4.0 * params.dt, 1e-5);
        let a_fan = ax * a_ax + (v_sw - u_tang) * inv_tau_sw;
        var df = rho * a_fan * accel_to_lb;
        let df_len = length(df);
        if df_len > 0.045 {
            df = df * (0.045 / df_len);
        }
        force = force + df;
    }

    // Multiphase VOF hydrostatic gravity + Brackbill CSF
    if (params.flags & 1u) != 0u {
        let a_val = clamp(fan_swirl_alpha[idx].w, 0.0, 1.0);
        if a_val > 0.005 {
            var gf = 1.85 * rho * a_val * vec3<f32>(params.gx, params.gy, params.gz) * accel_to_lb;
            let g_len = length(gf);
            if g_len > 0.035 {
                gf = gf * (0.035 / g_len);
            }
            force = force + gf;
        }
        if params.vof_surface_tension > 0.0
            && a_val > 0.02
            && a_val < 0.98
            && gid.x > 0u
            && gid.x + 1u < params.nx
            && gid.y > 0u
            && gid.y + 1u < params.ny
            && gid.z > 0u
            && gid.z + 1u < params.nz
        {
            let a_xp = fan_swirl_alpha[cell_idx(gid.x + 1u, gid.y, gid.z)].w;
            let a_xm = fan_swirl_alpha[cell_idx(gid.x - 1u, gid.y, gid.z)].w;
            let a_yp = fan_swirl_alpha[cell_idx(gid.x, gid.y + 1u, gid.z)].w;
            let a_ym = fan_swirl_alpha[cell_idx(gid.x, gid.y - 1u, gid.z)].w;
            let a_zp = fan_swirl_alpha[cell_idx(gid.x, gid.y, gid.z + 1u)].w;
            let a_zm = fan_swirl_alpha[cell_idx(gid.x, gid.y, gid.z - 1u)].w;
            let inv_2dx = 0.5 / params.dx;
            let grad_a = vec3<f32>(a_xp - a_xm, a_yp - a_ym, a_zp - a_zm) * inv_2dx;
            let g_norm = length(grad_a);
            if g_norm > 1e-4 {
                let lap_a = (a_xp + a_xm + a_yp + a_ym + a_zp + a_zm - 6.0 * a_val) / (params.dx * params.dx);
                let kappa = clamp(-lap_a / g_norm, -2.0 / params.dx, 2.0 / params.dx);
                let rho_mix = max(params.rho_phys + a_val * (params.vof_liquid_density - params.rho_phys), 1.0);
                var cf = rho * (params.vof_surface_tension / rho_mix) * kappa * accel_to_lb * grad_a;
                let c_len = length(cf);
                if c_len > 0.008 {
                    cf = cf * (0.008 / c_len);
                }
                force = force + cf;
            }
        }
    }

    // 3D Thermal Natural Convection Boussinesq Buoyancy: a_b = -beta * (T - T_amb) * g
    if (params.flags & 8u) != 0u {
        let dt_c = temp_src[idx] - params.ambient_temp_c;
        if abs(dt_c) > 1e-4 {
            var bf = -rho * params.thermal_beta * dt_c * accel_to_lb * vec3<f32>(params.gx, params.gy, params.gz);
            let b_len = length(bf);
            if b_len > 0.008 {
                bf = bf * (0.008 / b_len);
            }
            force = force + bf;
        }
    }

    var u = (mom + 0.5 * force) * inv_rho;
    if ct == 4u {
        let k_lin = props_i.x;
        let c2_xy = unpack2x16float(info_v.y);
        let c2_z = unpack2x16float(info_v.z).x;
        let c2 = vec3<f32>(c2_xy.x, c2_xy.y, c2_z);
        let spd_phys = length(u) * params.vel_scale;
        let denom = vec3<f32>(1.0) + 0.5 * (vec3<f32>(k_lin) + 0.5 * c2 * spd_phys) * params.dx;
        u = u / denom;
    }
    let u_len = length(u);
    if u_len > 0.19 {
        u = u * (0.19 / u_len);
    }

    var p_xx = force.x * u.x;
    var p_yy = force.y * u.y;
    var p_zz = force.z * u.z;
    var p_xy = 0.5 * (force.x * u.y + force.y * u.x);
    var p_xz = 0.5 * (force.x * u.z + force.z * u.x);
    var p_yz = 0.5 * (force.y * u.z + force.z * u.y);

    for (var k: u32 = 0u; k < Q; k = k + 1u) {
        let f_neq = f_in[k] - feq(k, rho, u);
        let c = vec3<f32>(dir_c(k));
        p_xx = p_xx + c.x * c.x * f_neq;
        p_yy = p_yy + c.y * c.y * f_neq;
        p_zz = p_zz + c.z * c.z * f_neq;
        p_xy = p_xy + c.x * c.y * f_neq;
        p_xz = p_xz + c.x * c.z * f_neq;
        p_yz = p_yz + c.y * c.z * f_neq;
    }

    var tau_eff = params.tau0;
    if (params.flags & 2u) != 0u {
        let nu_t_lb = clamp(nut_buf[idx], 0.0, 0.25);
        tau_eff = params.tau0 + 3.0 * nu_t_lb;
    } else if params.cs_les > 0.0 {
        let pi_norm = sqrt(p_xx * p_xx + p_yy * p_yy + p_zz * p_zz + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz));
        let c2 = params.cs_les * params.cs_les;
        tau_eff = 0.5 * (params.tau0 + sqrt(params.tau0 * params.tau0 + 25.455845 * c2 * pi_norm * inv_rho));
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
                let nu_scale = params.dx * params.vel_scale;
                let nu_wall_lb = clamp(nu_wall_phys / nu_scale, 0.0, 0.18);
                tau_eff = max(tau_eff, params.tau0 + 3.0 * nu_wall_lb);
            }
        }
    }
    nut_buf[idx] = max((tau_eff - params.tau0) / 3.0, 0.0) * params.dx * params.vel_scale;

    // 3rd-Order Recursive-Regularized Hermite projection (RR-LBM, Malaspinas 2015) + Guo forcing
    let omega = 1.0 / tau_eff;
    let one_minus_omega = 1.0 - omega;
    let force_pref = 1.0 - 0.5 * omega;

    let a_xxy = rho * u.x * u.x * u.y + one_minus_omega * (2.0 * u.x * p_xy + u.y * p_xx);
    let a_xxz = rho * u.x * u.x * u.z + one_minus_omega * (2.0 * u.x * p_xz + u.z * p_xx);
    let a_yyx = rho * u.y * u.y * u.x + one_minus_omega * (2.0 * u.y * p_xy + u.x * p_yy);
    let a_yyz = rho * u.y * u.y * u.z + one_minus_omega * (2.0 * u.y * p_yz + u.z * p_yy);
    let a_zzx = rho * u.z * u.z * u.x + one_minus_omega * (2.0 * u.z * p_xz + u.x * p_zz);
    let a_zzy = rho * u.z * u.z * u.y + one_minus_omega * (2.0 * u.z * p_yz + u.y * p_zz);

    var f_post: array<f32, 19>;
    for (var k: u32 = 0u; k < Q; k = k + 1u) {
        let c = vec3<f32>(dir_c(k));
        let w = dir_w(k);
        let h_xx = c.x * c.x - 0.33333334;
        let h_yy = c.y * c.y - 0.33333334;
        let h_zz = c.z * c.z - 0.33333334;
        let f_reg1 = 4.5 * w * (
            h_xx * p_xx +
            h_yy * p_yy +
            h_zz * p_zz +
            2.0 * (c.x * c.y * p_xy + c.x * c.z * p_xz + c.y * c.z * p_yz)
        );
        let f_reg3 = 13.5 * w * (
            h_xx * (c.y * a_xxy + c.z * a_xxz) +
            h_yy * (c.x * a_yyx + c.z * a_yyz) +
            h_zz * (c.x * a_zzx + c.y * a_zzy)
        );
        let cu = dot(c, u);
        let cf = dot(c, force);
        let s_guo = force_pref * w * (3.0 * dot(c - u, force) + 9.0 * cu * cf);
        f_post[k] = feq(k, rho, u) + one_minus_omega * f_reg1 + f_reg3 + s_guo;
    }

    let base = idx * WORDS_PER_CELL;
    for (var w: u32 = 0u; w < 9u; w = w + 1u) {
        let k0 = w * 2u;
        let k1 = k0 + 1u;
        f_dst[base + w] = pack2x16float(vec2<f32>(f_post[k0] - dir_w(k0), f_post[k1] - dir_w(k1)));
    }
    f_dst[base + 9u] = pack2x16float(vec2<f32>(f_post[18] - dir_w(18u), 0.0));

    macro_vel_p[idx] = vec4<f32>(u * params.vel_scale, (rho - 1.0) * p_scale);
}
