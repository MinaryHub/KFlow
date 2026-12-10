// GPU WGSL Compute Shader for 3D Conjugate Heat Transfer (CHT) + Turbulent Fluid Thermal Advection-Diffusion.
// Solves steady/pseudo-transient Heavy-Ball Fourier conduction (`k [W/m·K]`, `Watts`) in solid assemblies
// coupled via exact harmonic Robin convective conductance (`h_conv`) to 3D fluid advection-diffusion.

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
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cell_info: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> static_cells: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> macro_vel_p: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> nut_buf: array<f32>;
@group(0) @binding(5) var<storage, read> temp_src: array<f32>;
@group(0) @binding(6) var<storage, read_write> temp_dst: array<f32>;

const THERMAL_SUBSTEPS: f32 = 6.0;

fn cell_idx(ix: u32, iy: u32, iz: u32) -> u32 {
    return (iz * params.ny + iy) * params.nx + ix;
}

fn solid_fluid_h_conv(u_speed: f32, nut_nb: f32, dx: f32) -> f32 {
    let k_eff_f = params.k_fluid + params.rho_phys * params.cp_fluid * max(nut_nb, 0.0) / 0.85;
    let h_fourier = 2.0 * k_eff_f / max(dx, 1e-6);
    let spd = max(u_speed, 0.0);
    let p08 = select(0.0, pow(spd, 0.8), spd > 1e-6);
    let h_corr = select(5.8 + 14.5 * p08, 180.0 + 950.0 * p08, params.rho_phys > 100.0);
    return max(h_corr, h_fourier);
}

fn nb_offset(d: u32) -> vec3<i32> {
    switch d {
        case 0u: { return vec3<i32>(-1,  0,  0); }
        case 1u: { return vec3<i32>( 1,  0,  0); }
        case 2u: { return vec3<i32>( 0, -1,  0); }
        case 3u: { return vec3<i32>( 0,  1,  0); }
        case 4u: { return vec3<i32>( 0,  0, -1); }
        default: { return vec3<i32>( 0,  0,  1); }
    }
}

@compute @workgroup_size(4, 4, 4)
fn thermal_cht_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let info = cell_info[idx].x;
    let ct = info & 0xffu;
    let tm = (info >> 8u) & 0xffu;

    let props_i = static_cells[idx * 2u];
    let presc_i = static_cells[idx * 2u + 1u];

    // THERMAL_MODE_FIXED_T == 1
    if tm == 1u {
        temp_dst[idx] = presc_i.w;
        return;
    }
    // CELL_INLET == 2
    if ct == 2u {
        temp_dst[idx] = params.ambient_temp_c;
        return;
    }

    let t_amb = params.ambient_temp_c;
    let t_src = params.heat_source_temp_c;
    let t_lo = max(min(t_amb, t_src) - 40.0, -100.0);
    let t_hi = max(max(t_amb, t_src + 15.0), 380.0);

    let dx = max(params.dx, 1e-6);
    let area = dx * dx;
    let vol = area * dx;
    let rho_cp = max(params.rho_phys * params.cp_fluid, 1.0);
    let dt_sub = params.dt / THERMAL_SUBSTEPS;
    let dt_over_dx = dt_sub / dx;
    let dt_over_dx2 = dt_sub / area;
    let alpha_lam = (params.k_fluid / rho_cp) + 0.008 * dx * (params.vel_scale * 0.065);

    let tc = temp_src[idx];

    // THERMAL_MODE_CHT_SOLID == 2: Heavy-Ball accelerated 3D Fourier conduction + Watts + Robin convection
    if tm == 2u {
        let t_prev_i = temp_dst[idx]; // holds T^{n-1}_i from ping-pong buffer
        let k_i = max(props_i.w, 0.02);
        let g_cond_i = 2.0 * k_i * dx;
        let p_voxel_w = presc_i.w;

        var g_sum = 0.0;
        var q_net = p_voxel_w;

        for (var d: u32 = 0u; d < 6u; d = d + 1u) {
            let off = nb_offset(d);
            let nxi = i32(gid.x) + off.x;
            let nyi = i32(gid.y) + off.y;
            let nzi = i32(gid.z) + off.z;
            if nxi < 0 || nxi >= i32(params.nx) || nyi < 0 || nyi >= i32(params.ny) || nzi < 0 || nzi >= i32(params.nz) {
                continue;
            }
            let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
            let tm_nb = (cell_info[nb].x >> 8u) & 0xffu;
            let t_nb = select(temp_src[nb], static_cells[nb * 2u + 1u].w, tm_nb == 1u);

            var g_face = 0.0;
            if tm_nb == 2u || tm_nb == 1u {
                let k_nb = max(static_cells[nb * 2u].w, 0.02);
                let g_cond_nb = 2.0 * k_nb * dx;
                g_face = (g_cond_i * g_cond_nb) / max(g_cond_i + g_cond_nb, 1e-12);
            } else {
                let spd = length(macro_vel_p[nb].xyz);
                let h_conv = solid_fluid_h_conv(spd, nut_buf[nb], dx);
                let g_conv = h_conv * area;
                g_face = (g_cond_i * g_conv) / max(g_cond_i + g_conv, 1e-12);
            }
            g_sum = g_sum + g_face;
            q_net = q_net + g_face * (t_nb - tc);
        }

        if g_sum > 1e-12 {
            let t_next = tc + 0.90 * (tc - t_prev_i) + 0.92 * (q_net / g_sum);
            temp_dst[idx] = clamp(t_next, t_lo, t_hi);
        } else {
            temp_dst[idx] = clamp(tc, t_lo, t_hi);
        }
        return;
    }

    // THERMAL_MODE_FLUID == 0
    let alpha_p = alpha_lam + max(nut_buf[idx], 0.0) / 0.85;
    let vel_p = macro_vel_p[idx].xyz;
    let spd_p = length(vel_p);
    var delta_t = 0.0;

    for (var d: u32 = 0u; d < 6u; d = d + 1u) {
        let off = nb_offset(d);
        let nxi = i32(gid.x) + off.x;
        let nyi = i32(gid.y) + off.y;
        let nzi = i32(gid.z) + off.z;
        if nxi < 0 || nxi >= i32(params.nx) || nyi < 0 || nyi >= i32(params.ny) || nzi < 0 || nzi >= i32(params.nz) {
            continue;
        }
        let nb = cell_idx(u32(nxi), u32(nyi), u32(nzi));
        let nb_info = cell_info[nb].x;
        let tm_nb = (nb_info >> 8u) & 0xffu;

        if tm_nb == 1u {
            let part_nb = (nb_info >> 16u) & 0xffffu;
            if part_nb != 65535u {
                let t_s = static_cells[nb * 2u + 1u].w;
                delta_t = delta_t + 0.055 * (t_s - tc);
            }
            continue;
        }
        if tm_nb == 2u {
            let t_s = temp_src[nb];
            let k_s = max(static_cells[nb * 2u].w, 0.02);
            let g_cond_s = 2.0 * k_s * dx;
            let h_conv = solid_fluid_h_conv(spd_p, nut_buf[idx], dx);
            let g_conv = max(h_conv * area, 1e-12);
            let g_sf = (g_cond_s * g_conv) / (g_cond_s + g_conv);
            let fo_phys = (g_sf * dt_sub) / (rho_cp * vol);
            let fo_film = min(max(fo_phys, 0.024 * (g_sf / g_conv)), 0.11);
            delta_t = delta_t + fo_film * (t_s - tc);
            continue;
        }

        let t_nb = temp_src[nb];
        let vel_nb = macro_vel_p[nb].xyz;
        var u_f = 0.0;
        if d == 0u { u_f = -0.5 * (vel_p.x + vel_nb.x); }
        else if d == 1u { u_f = 0.5 * (vel_p.x + vel_nb.x); }
        else if d == 2u { u_f = -0.5 * (vel_p.y + vel_nb.y); }
        else if d == 3u { u_f = 0.5 * (vel_p.y + vel_nb.y); }
        else if d == 4u { u_f = -0.5 * (vel_p.z + vel_nb.z); }
        else { u_f = 0.5 * (vel_p.z + vel_nb.z); }

        let co = clamp(u_f * dt_over_dx, -0.42, 0.42);
        if co < 0.0 {
            delta_t = delta_t + (-co) * (t_nb - tc);
        }
        let alpha_nb = alpha_lam + max(nut_buf[nb], 0.0) / 0.85;
        let fo = clamp(0.5 * (alpha_p + alpha_nb) * dt_over_dx2, 0.0, 0.12);
        delta_t = delta_t + fo * (t_nb - tc);
    }

    temp_dst[idx] = clamp(tc + delta_t, t_lo, t_hi);
}
