// GPU WGSL Compute Shader for Pure 3D Fluid Dynamics:
// D3Q19 Regularized LBM + WALE / Smagorinsky LES + Bouzidi (2001) Curved-Wall Bounce-Back
// + Rotating Axial Fan (P-Q + Swirl) + Porous Darcy Media + 3D VOF Gravity & CSF Surface Tension.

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
    flags: u32, // bit 0: multiphase_vof, bit 1: wale_les

    inlet_ramp: f32,
    nu_phys: f32,
    wall_func_on: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_info: array<u32>; // low 8: cell_type, bits 16..31: part_index
@group(0) @binding(2) var<storage, read> cell_props: array<vec4<f32>>; // x: porous_loss or fan u_max, y: fan a_max, z: solid_sdf_dx
@group(0) @binding(3) var<storage, read> presc_vel: array<vec4<f32>>; // xyz: inlet vel or fan axis
@group(0) @binding(4) var<storage, read> f_src: array<f32>;
@group(0) @binding(5) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(6) var<storage, read_write> macro_vel_p: array<vec4<f32>>; // xyz: vel [m/s], w: p [Pa]
@group(0) @binding(7) var<storage, read_write> nut_buf: array<f32>;
@group(0) @binding(8) var<storage, read> fan_swirl_alpha: array<vec4<f32>>; // xyz: fan swirl [m/s], w: VOF liquid alpha

const Q: u32 = 19u;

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

fn cell_idx(ix: u32, iy: u32, iz: u32) -> u32 {
    return (iz * params.ny + iy) * params.nx + ix;
}

fn sample_u_lb(ix: u32, iy: u32, iz: u32, inv_vs: f32) -> vec3<f32> {
    let i = cell_idx(ix, iy, iz);
    if (cell_info[i] & 0xffu) == 1u {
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
    if (cell_info[idx] & 0xffu) == 1u {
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
    let info = cell_info[idx];
    let ct = info & 0xffu;

    // CELL_SOLID == 1
    if ct == 1u {
        macro_vel_p[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        nut_buf[idx] = 0.0;
        for (var k: u32 = 0u; k < Q; k = k + 1u) {
            f_dst[idx * Q + k] = dir_w(k);
        }
        return;
    }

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
                f_in[k] = f_src[cell_idx(sxc, syc, szc) * Q + rk];
            } else {
                f_in[k] = f_src[idx * Q + dir_opp(k)];
                touched_solid = true;
            }
        } else {
            let nb = cell_idx(u32(sx), u32(sy), u32(sz));
            if (cell_info[nb] & 0xffu) == 1u {
                touched_solid = true;
                let opp = dir_opp(k);
                let f_out_wall = f_src[idx * Q + opp];
                let phi_f = max(cell_props[idx].z, 0.02);
                let phi_s = min(cell_props[nb].z, -0.02);
                let q = clamp(phi_f / (phi_f - phi_s), 0.10, 0.95);
                if abs(q - 0.5) < 0.02 {
                    f_in[k] = f_out_wall;
                } else if q < 0.5 {
                    let fx2 = i32(gid.x) + c.x;
                    let fy2 = i32(gid.y) + c.y;
                    let fz2 = i32(gid.z) + c.z;
                    if fx2 >= 0 && fx2 < i32(params.nx) && fy2 >= 0 && fy2 < i32(params.ny) && fz2 >= 0 && fz2 < i32(params.nz) {
                        let nb2 = cell_idx(u32(fx2), u32(fy2), u32(fz2));
                        if (cell_info[nb2] & 0xffu) != 1u {
                            f_in[k] = max(2.0 * q * f_out_wall + (1.0 - 2.0 * q) * f_src[nb2 * Q + opp], 0.0);
                        } else {
                            f_in[k] = f_out_wall;
                        }
                    } else {
                        f_in[k] = f_out_wall;
                    }
                } else {
                    let inv_2q = 0.5 / q;
                    f_in[k] = max(inv_2q * f_out_wall + (1.0 - inv_2q) * f_src[idx * Q + k], 0.0);
                }
            } else {
                f_in[k] = f_src[nb * Q + k];
            }
        }
    }

    // CELL_INLET == 2 (soft startup velocity ramp)
    if ct == 2u {
        let vp = presc_vel[idx].xyz * params.inlet_ramp;
        let u_lb = clamp(vp * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
        var rho = 1.0;
        for (var k: u32 = 1u; k < 7u; k = k + 1u) {
            let c = dir_c(k);
            let nxi = i32(gid.x) + c.x;
            let nyi = i32(gid.y) + c.y;
            let nzi = i32(gid.z) + c.z;
            if nxi >= 0 && nxi < i32(params.nx) && nyi >= 0 && nyi < i32(params.ny) && nzi >= 0 && nzi < i32(params.nz) {
                let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
                let nb_ct = cell_info[nb] & 0xffu;
                if nb_ct == 0u || nb_ct == 4u || nb_ct == 5u {
                    var sum_r = 0.0;
                    for (var q: u32 = 0u; q < Q; q = q + 1u) {
                        sum_r = sum_r + f_src[nb * Q + q];
                    }
                    rho = clamp(sum_r, 0.85, 1.15);
                    break;
                }
            }
        }
        for (var k: u32 = 0u; k < Q; k = k + 1u) {
            f_dst[idx * Q + k] = feq(k, rho, u_lb);
        }
        macro_vel_p[idx] = vec4<f32>(vp, (rho - 1.0) * p_scale);
        nut_buf[idx] = 0.0;
        return;
    }

    // CELL_OUTLET == 3
    if ct == 3u {
        var u_nb = vec3<f32>(0.0);
        for (var k: u32 = 1u; k < 7u; k = k + 1u) {
            let c = dir_c(k);
            let nxi = i32(gid.x) + c.x;
            let nyi = i32(gid.y) + c.y;
            let nzi = i32(gid.z) + c.z;
            if nxi >= 0 && nxi < i32(params.nx) && nyi >= 0 && nyi < i32(params.ny) && nzi >= 0 && nzi < i32(params.nz) {
                let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
                let nb_ct = cell_info[nb] & 0xffu;
                if nb_ct == 0u || nb_ct == 4u || nb_ct == 5u {
                    u_nb = clamp(macro_vel_p[nb].xyz * inv_vs, vec3<f32>(-0.18), vec3<f32>(0.18));
                    break;
                }
            }
        }
        for (var k: u32 = 0u; k < Q; k = k + 1u) {
            f_dst[idx * Q + k] = feq(k, 1.0, u_nb);
        }
        macro_vel_p[idx] = vec4<f32>(u_nb * params.vel_scale, 0.0);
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

    // CELL_FAN_DISK == 5: Quadratic P-Q axial thrust + rotating blade helical swirl
    if ct == 5u {
        let ax = presc_vel[idx].xyz;
        let u_max = max(cell_props[idx].x, 0.1);
        let a_max = cell_props[idx].y;
        let v_sw = fan_swirl_alpha[idx].xyz;
        let u_pre = (mom * inv_rho) * params.vel_scale;
        let u_ax = dot(u_pre, ax);
        let ratio = u_ax / u_max;
        let pq_factor = clamp(1.0 - ratio * abs(ratio), -0.5, 1.0);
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

    // Multiphase VOF hydrostatic gravity (Atwood-compensated for single-density LBM) + Brackbill CSF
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

    var u = (mom + 0.5 * force) * inv_rho;
    if ct == 4u {
        let damp = 1.0 / (1.0 + 0.5 * cell_props[idx].x * params.dx);
        u = u * damp;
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
            let y_wall = max(clamp(cell_props[idx].z, 0.10, 1.0) * params.dx, 1e-6);
            let tau_w_rho = werner_wengle_tau_over_rho(spd_phys, y_wall, params.nu_phys);
            let nu_wall_phys = max(tau_w_rho * y_wall / spd_phys - params.nu_phys, 0.0);
            let nu_scale = params.dx * params.vel_scale;
            let nu_wall_lb = clamp(nu_wall_phys / nu_scale, 0.0, 0.18);
            tau_eff = max(tau_eff, params.tau0 + 3.0 * nu_wall_lb);
        }
    }
    nut_buf[idx] = max((tau_eff - params.tau0) / 3.0, 0.0) * params.dx * params.vel_scale;

    let omega = 1.0 / tau_eff;
    let one_minus_omega = 1.0 - omega;
    let force_pref = 1.0 - 0.5 * omega;

    for (var k: u32 = 0u; k < Q; k = k + 1u) {
        let c = vec3<f32>(dir_c(k));
        let w = dir_w(k);
        let f_reg1 = 4.5 * w * (
            (c.x * c.x - 0.33333334) * p_xx +
            (c.y * c.y - 0.33333334) * p_yy +
            (c.z * c.z - 0.33333334) * p_zz +
            2.0 * (c.x * c.y * p_xy + c.x * c.z * p_xz + c.y * c.z * p_yz)
        );
        let cu = dot(c, u);
        let cf = dot(c, force);
        let s_guo = force_pref * w * (3.0 * dot(c - u, force) + 9.0 * cu * cf);
        f_dst[idx * Q + k] = feq(k, rho, u) + one_minus_omega * f_reg1 + s_guo;
    }

    macro_vel_p[idx] = vec4<f32>(u * params.vel_scale, (rho - 1.0) * p_scale);
}
