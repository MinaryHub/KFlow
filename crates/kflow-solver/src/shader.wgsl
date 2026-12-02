// GPU WGSL Compute Shader for 3D D3Q19 Regularized LBM + Smagorinsky LES + Guo Buoyancy
// + Patankar Power-Law Harmonic-Interface Conjugate Heat Transfer (CHT).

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
    cp_phys: f32,
    nu_phys: f32,

    prandtl: f32,
    prandtl_turb: f32,
    beta: f32,
    ambient_temp_c: f32,

    gx: f32,
    gy: f32,
    gz: f32,
    flags: u32, // bit 0: buoyancy, bit 1: wall_bl, bit 2: radiation, bit 3: multiphase_vof, bit 4: transient_thermal

    rad_ambient_k: f32,
    vof_liquid_density: f32,
    vof_surface_tension: f32,
    thermal_dt_s: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_info: array<u32>; // low 8: cell_type, bit 8: fixed_temp, bits 16..31: part_index
@group(0) @binding(2) var<storage, read> cell_props: array<vec4<f32>>; // x: cond, y: q_w_m3, z: presc_temp, w: porous_loss or fan u_max
@group(0) @binding(3) var<storage, read> presc_vel: array<vec4<f32>>; // xyz: inlet vel or fan axis, w: emissivity (solid) or fan a_max (fan)
@group(0) @binding(4) var<storage, read> f_src: array<f32>;
@group(0) @binding(5) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(6) var<storage, read_write> macro_vel_p: array<vec4<f32>>; // xyz: vel [m/s], w: p [Pa]
@group(0) @binding(7) var<storage, read> temp_src: array<f32>;
@group(0) @binding(8) var<storage, read_write> temp_dst: array<f32>;
@group(0) @binding(9) var<storage, read_write> nut_buf: array<f32>;
@group(0) @binding(10) var<storage, read> fan_swirl_alpha: array<vec4<f32>>; // xyz: fan swirl [m/s], w: VOF liquid alpha
@group(0) @binding(11) var<storage, read> thermal_props: array<vec4<f32>>; // x: rho_cp, y: contact_res/R_ext, z: k_xy_ratio, w: k_z_ratio
@group(0) @binding(12) var<storage, read_write> temp_prev: array<f32>;

const Q: u32 = 19u;
const SIGMA_SB: f32 = 5.670374e-8;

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
            }
        } else {
            let nb = cell_idx(u32(sx), u32(sy), u32(sz));
            if (cell_info[nb] & 0xffu) == 1u {
                f_in[k] = f_src[idx * Q + dir_opp(k)];
            } else {
                f_in[k] = f_src[nb * Q + k];
            }
        }
    }

    // CELL_INLET == 2
    if ct == 2u {
        let vp = presc_vel[idx].xyz;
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
    if (params.flags & 1u) != 0u {
        let dt_temp = clamp(temp_src[idx] - params.ambient_temp_c, -200.0, 400.0);
        let factor = -rho * params.beta * dt_temp * accel_to_lb;
        force = force + factor * vec3<f32>(params.gx, params.gy, params.gz);
    }

    // CELL_FAN_DISK == 5: Quadratic P-Q axial thrust + rotating blade helical swirl
    if ct == 5u {
        let pv = presc_vel[idx];
        let ax = pv.xyz;
        let a_max = pv.w;
        let u_max = max(cell_props[idx].w, 0.1);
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
    if (params.flags & 8u) != 0u {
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
        let damp = 1.0 / (1.0 + 0.5 * cell_props[idx].w * params.dx);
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

    let pi_norm = sqrt(p_xx * p_xx + p_yy * p_yy + p_zz * p_zz + 2.0 * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz));
    var tau_eff = params.tau0;
    if params.cs_les > 0.0 {
        let c2 = params.cs_les * params.cs_les;
        tau_eff = 0.5 * (params.tau0 + sqrt(params.tau0 * params.tau0 + 25.455845 * c2 * pi_norm * inv_rho));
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

fn thermal_cell(gid: vec3<u32>, color: u32) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let info = cell_info[idx];
    let props = cell_props[idx];
    if (info & 0x100u) != 0u {
        temp_dst[idx] = props.z;
        return;
    }
    if ((gid.x + gid.y + gid.z) & 1u) != color {
        temp_dst[idx] = temp_src[idx];
        return;
    }
    let ct = info & 0xffu;
    if ct == 1u && props.x < 1e-4 && props.y == 0.0 {
        temp_dst[idx] = temp_src[idx];
        return;
    }

    let dx = params.dx;
    let area = dx * dx;
    let vol = dx * dx * dx;
    let rho_cp = params.rho_phys * params.cp_phys;
    let inv_prt = 1.0 / params.prandtl_turb;
    let pr_cbrt = pow(params.prandtl, 1.0 / 3.0);
    let inv_nu = 1.0 / max(params.nu_phys, 1e-12);
    let bl_enhance = (params.flags & 2u) != 0u;
    let rad_enabled = (params.flags & 4u) != 0u;
    let transient = (params.flags & 16u) != 0u;
    let part_idx = info >> 16u;
    let t_rad_k = params.rad_ambient_k;
    let eps_solid = presc_vel[idx].w;
    let t_old = temp_src[idx];

    var k_p = props.x;
    if ct != 1u {
        k_p = k_p + rho_cp * nut_buf[idx] * inv_prt;
    }

    var sum_a_nb = 0.0;
    var sum_a_t = 0.0;
    var net_f = 0.0;

    let offsets = array<vec3<i32>, 6>(
        vec3<i32>(-1, 0, 0),
        vec3<i32>( 1, 0, 0),
        vec3<i32>( 0,-1, 0),
        vec3<i32>( 0, 1, 0),
        vec3<i32>( 0, 0,-1),
        vec3<i32>( 0, 0, 1),
    );

    let vel_p = macro_vel_p[idx].xyz;

    for (var n: u32 = 0u; n < 6u; n = n + 1u) {
        let off = offsets[n];
        let nxi = i32(gid.x) + off.x;
        let nyi = i32(gid.y) + off.y;
        let nzi = i32(gid.z) + off.z;
        if nxi < 0 || nxi >= i32(params.nx) || nyi < 0 || nyi >= i32(params.ny) || nzi < 0 || nzi >= i32(params.nz) {
            continue;
        }
        let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
        let info_nb = cell_info[nb];
        let ct_nb = info_nb & 0xffu;
        let part_idx_nb = info_nb >> 16u;
        let props_nb = cell_props[nb];

        if ct_nb == 1u && (info_nb & 0x100u) == 0u && props_nb.x < 1e-4 {
            continue;
        }

        let k_p_ax = select(
            k_p,
            k_p * select(thermal_props[idx].z, thermal_props[idx].w, off.z != 0),
            ct == 1u,
        );

        var k_nb = props_nb.x;
        if ct_nb != 1u {
            k_nb = k_nb + rho_cp * nut_buf[nb] * inv_prt;
        } else {
            k_nb = k_nb * select(thermal_props[nb].z, thermal_props[nb].w, off.z != 0);
        }

        var k_harm = (2.0 * k_p_ax * k_nb) / max(k_p_ax + k_nb, 1e-12);
        let is_sf = (ct == 1u) != (ct_nb == 1u);
        if bl_enhance && is_sf {
            let fl_idx = select(idx, nb, ct == 1u);
            let speed = length(macro_vel_p[fl_idx].xyz);
            let re_dx = speed * dx * inv_nu;
            if re_dx > 2.2 {
                let nu_bl = max(0.664 * sqrt(re_dx) * pr_cbrt, 1.0);
                let k_fl = cell_props[fl_idx].x * nu_bl + rho_cp * nut_buf[fl_idx] * inv_prt;
                let k_sol = select(k_nb, k_p_ax, ct == 1u);
                k_harm = (2.0 * k_fl * k_sol) / max(k_fl + k_sol, 1e-12);
            }
        }

        var d_face = k_harm * area / dx;
        if ct_nb == 1u && part_idx_nb == 0xffffu && (info_nb & 0x100u) != 0u && thermal_props[nb].y > 0.0 {
            d_face = area / (0.5 * dx / max(k_p_ax, 1e-12) + thermal_props[nb].y);
        } else if ct == 1u && ct_nb == 1u && part_idx != 0xffffu && part_idx_nb != 0xffffu && part_idx != part_idx_nb {
            let r_c = max(thermal_props[idx].y, thermal_props[nb].y);
            if r_c > 0.0 {
                d_face = area / (dx / max(k_harm, 1e-12) + r_c);
            }
        }

        var f_face = 0.0;
        if ct != 1u && ct_nb != 1u {
            let vel_nb = macro_vel_p[nb].xyz;
            let u_avg = 0.5 * (vel_p + vel_nb);
            let u_n = dot(u_avg, vec3<f32>(off));
            f_face = rho_cp * u_n * area;
        }

        var pe = 1e6;
        if d_face > 1e-15 {
            pe = abs(f_face / d_face);
        }
        var weight = 0.0;
        if pe < 10.0 {
            let base = 1.0 - 0.1 * pe;
            let b2 = base * base;
            weight = b2 * b2 * base;
        }
        let a_nb = d_face * weight + max(-f_face, 0.0);
        sum_a_nb = sum_a_nb + a_nb;
        sum_a_t = sum_a_t + a_nb * temp_src[nb];
        net_f = net_f + f_face;

        if rad_enabled && ct == 1u && ct_nb != 1u && eps_solid > 0.0 {
            let t_s_k = clamp(t_old + 273.15, 150.0, 2500.0);
            let t_s2 = t_s_k * t_s_k;
            let t_r2 = t_rad_k * t_rad_k;
            let h_rad = 4.0 * eps_solid * SIGMA_SB * t_s2 * t_s_k;
            let q0 = eps_solid * SIGMA_SB * (t_s2 * t_s2 - t_r2 * t_r2);
            let t_eff_c = t_old - q0 / max(h_rad, 1e-12);
            let a_rad = h_rad * area;
            sum_a_nb = sum_a_nb + a_rad;
            sum_a_t = sum_a_t + a_rad * t_eff_c;
        }
    }

    let source_w = props.y * vol;
    var a_p0 = 0.0;
    if transient {
        a_p0 = thermal_props[idx].x * vol / max(params.thermal_dt_s, 1e-4);
    }
    let a_p = sum_a_nb + max(net_f, 0.0) + a_p0;
    if a_p > 1e-15 {
        let t_target = clamp((sum_a_t + max(net_f, 0.0) * t_old + a_p0 * temp_prev[idx] + source_w) / a_p, -100.0, 1200.0);
        let steady_omega = select(0.85, 1.4025, ct == 1u);
        let mu = clamp(sum_a_nb / a_p, 0.0, 0.995);
        let tr_omega = clamp(2.0 / (1.0 + sqrt(max(1.0 - mu * mu, 0.0))), 1.0, 1.72);
        let cell_omega = select(steady_omega, select(0.95, tr_omega, ct == 1u), transient);
        temp_dst[idx] = clamp((1.0 - cell_omega) * t_old + cell_omega * t_target, -100.0, 1200.0);
    } else {
        temp_dst[idx] = t_old;
    }
}

@compute @workgroup_size(4, 4, 4)
fn snapshot_temp_prev(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    temp_prev[idx] = temp_src[idx];
}

@compute @workgroup_size(4, 4, 4)
fn thermal_step_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    thermal_cell(gid, 0u);
}

@compute @workgroup_size(4, 4, 4)
fn thermal_step_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    thermal_cell(gid, 1u);
}
