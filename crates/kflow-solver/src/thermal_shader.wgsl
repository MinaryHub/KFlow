// GPU WGSL Compute Shader for High-Precision 3D Conjugate Heat Transfer (CHT) + 2nd-Order TVD Fluid Thermal Transport:
// - 2nd-Order Van Leer TVD Advection (zero artificial `0.008 * dx` smearing)
// - Kader (1981) Universal Thermal Wall Function `T⁺(y⁺, Pr)` using local Werner-Wengle `u_τ` & sub-voxel `solid_sdf_dx`
// - Stefan-Boltzmann Surface-to-Ambient Thermal Radiation `q_rad = ε σ (T_s⁴ - T_amb⁴)`
// - Solid-to-Solid TIM Contact Thermal Resistance `[°C·cm²/W]` across dissimilar `part_index` interfaces
// - Temperature-Dependent Fluid Thermal Conductivity `k_f(T)` & Kinematic Viscosity `ν(T)`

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
@group(0) @binding(3) var<storage, read> macro_vel_p: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> nut_buf: array<f32>;
@group(0) @binding(5) var<storage, read> temp_src: array<f32>;
@group(0) @binding(6) var<storage, read_write> temp_dst: array<f32>;

const THERMAL_SUBSTEPS: f32 = 6.0;
const STEFAN_BOLTZMANN: f32 = 5.670374e-8;

fn cell_idx(ix: u32, iy: u32, iz: u32) -> u32 {
    return (iz * params.ny + iy) * params.nx + ix;
}

fn viscosity_temp_mult(temp_c: f32) -> f32 {
    if (params.flags & 32u) == 0u {
        return 1.0;
    }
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

fn thermal_cond_temp_mult(temp_c: f32) -> f32 {
    if (params.flags & 32u) == 0u {
        return 1.0;
    }
    let t_k = clamp(temp_c + 273.15, 210.0, 900.0);
    let t0_k = clamp(params.ambient_temp_c + 273.15, 210.0, 900.0);
    if abs(t_k - t0_k) < 0.05 {
        return 1.0;
    }
    if params.rho_phys < 50.0 {
        return clamp(pow(t_k / t0_k, 0.81), 0.5, 2.5);
    }
    return clamp(1.0 + 0.0019 * (t_k - t0_k), 0.75, 1.35);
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

fn kader_h_conv(u_speed: f32, nut_nb: f32, k_f_local: f32, nu_local: f32, y_wall_m: f32) -> f32 {
    let y_w = max(y_wall_m, 1e-6);
    let k_f = max(k_f_local, 1e-4);
    let rho_cp = max(params.rho_phys * params.cp_fluid, 1.0);
    let nu = max(nu_local, 1e-12);
    let pr = clamp(rho_cp * nu / k_f, 0.05, 800.0);

    let k_eff_f = k_f + rho_cp * max(nut_nb, 0.0) / 0.85;
    let h_fourier = k_eff_f / y_w;

    let spd = abs(u_speed);
    if spd <= 1e-4 {
        return h_fourier;
    }
    let u_tau = sqrt(max(werner_wengle_tau_over_rho(spd, y_w, nu), 0.0));
    if u_tau <= 1e-6 {
        return h_fourier;
    }
    let y_plus = max(y_w * u_tau / nu, 1e-4);
    let pr_yp = pr * y_plus;
    let pr_yp2 = pr_yp * pr_yp;
    let gamma = (0.01 * pr_yp2 * pr_yp2) / (1.0 + 5.0 * pr * pr * pr * y_plus);
    let b_term = 3.85 * pow(pr, 1.0 / 3.0) - 1.3;
    let beta_pr = b_term * b_term + 2.12 * log(pr);
    let w_visc = exp(-min(gamma, 40.0));
    let w_turb = select(0.0, exp(-1.0 / max(gamma, 1e-5)), gamma > 1e-5);
    let t_plus = max(pr_yp * w_visc + (2.12 * log(1.0 + y_plus) + beta_pr) * w_turb, 1e-4);
    let h_kader = rho_cp * u_tau / t_plus;
    return max(h_kader, h_fourier);
}

fn van_leer(r: f32) -> f32 {
    if r <= 0.0 {
        return 0.0;
    }
    return (2.0 * r) / (1.0 + r);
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

fn nb_dir_bit(d: u32) -> u32 {
    switch d {
        case 0u: { return 2u; }
        case 1u: { return 1u; }
        case 2u: { return 4u; }
        case 3u: { return 3u; }
        case 4u: { return 6u; }
        default: { return 5u; }
    }
}

fn unpack_eps_tim(idx: u32) -> vec2<f32> {
    let raw_u32 = bitcast<u32>(static_cells[idx * 4u + 3u].w);
    return unpack2x16float(raw_u32);
}

@compute @workgroup_size(4, 4, 4)
fn thermal_cht_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz {
        return;
    }
    let idx = cell_idx(gid.x, gid.y, gid.z);
    let info_v = cell_info[idx];
    let info = info_v.x;
    let ct = info & 0xffu;
    let tm = (info >> 8u) & 0xffu;
    let own_part = (info >> 16u) & 0xffffu;
    let cut_mask = info_v.w & 0x07fffffeu;

    let props_i = static_cells[idx * 4u];
    let presc_i = static_cells[idx * 4u + 1u];

    if tm == 1u {
        temp_dst[idx] = presc_i.w;
        return;
    }
    if ct == 2u {
        temp_dst[idx] = params.ambient_temp_c;
        return;
    }

    let t_amb = params.ambient_temp_c;
    let t_src = params.heat_source_temp_c;
    let t_lo = max(min(t_amb, t_src) - 40.0, -100.0);
    let t_hi = max(max(t_amb, t_src + 15.0), 480.0);

    let dx = max(params.dx, 1e-6);
    let area = dx * dx;
    let vol = area * dx;
    let rho_cp = max(params.rho_phys * params.cp_fluid, 1.0);
    let dt_sub = params.dt / THERMAL_SUBSTEPS;
    let dt_over_dx = dt_sub / dx;
    let dt_over_dx2 = dt_sub / area;
    let rad_active = (params.flags & 16u) != 0u && params.rho_phys < 50.0;
    let t_amb_k = max(t_amb + 273.15, 150.0);

    let tc = temp_src[idx];
    let k_f_local = params.k_fluid * thermal_cond_temp_mult(tc);
    let nu_local = params.nu_phys * viscosity_temp_mult(tc);

    // THERMAL_MODE_CHT_SOLID == 2: Fourier conduction + TIM contact resistance + Kader T+ + Stefan-Boltzmann radiation
    if tm == 2u {
        let t_prev_i = temp_dst[idx];
        let k_i = max(props_i.w, 0.02);
        let g_cond_i = 2.0 * k_i * dx;
        let p_voxel_w = presc_i.w;
        let eps_tim = unpack_eps_tim(idx);
        let eps = clamp(eps_tim.x, 0.0, 1.0);
        let own_tim = max(eps_tim.y, 0.0);
        let ts_k = clamp(tc + 273.15, 150.0, 1200.0);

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
            let nb_info = cell_info[nb].x;
            let tm_nb = (nb_info >> 8u) & 0xffu;
            let part_nb = (nb_info >> 16u) & 0xffffu;
            let t_nb = select(temp_src[nb], static_cells[nb * 4u + 1u].w, tm_nb == 1u);

            if tm_nb == 2u || tm_nb == 1u {
                let k_nb = max(static_cells[nb * 4u].w, 0.02);
                let g_cond_nb = 2.0 * k_nb * dx;
                var r_tim_w = 0.0;
                if part_nb != own_part && part_nb != 65535u && own_part != 65535u {
                    let nb_tim = max(unpack_eps_tim(nb).y, 0.0);
                    r_tim_w = (max(own_tim, nb_tim) * 1.0e-4) / max(area, 1e-12);
                }
                let r_total = (1.0 / g_cond_i) + (1.0 / g_cond_nb) + r_tim_w;
                let g_face = 1.0 / max(r_total, 1e-12);
                g_sum = g_sum + g_face;
                q_net = q_net + g_face * (t_nb - tc);
            } else {
                let spd = length(macro_vel_p[nb].xyz);
                let y_w = max(clamp(static_cells[nb * 4u].z, 0.15, 1.0) * dx, 1e-6);
                let h_conv = kader_h_conv(spd, nut_buf[nb], k_f_local, nu_local, y_w);
                let g_conv = h_conv * area;
                let g_face = (g_cond_i * g_conv) / max(g_cond_i + g_conv, 1e-12);
                g_sum = g_sum + g_face;
                q_net = q_net + g_face * (t_nb - tc);

                if rad_active && eps > 1e-3 {
                    let h_rad = eps * STEFAN_BOLTZMANN * (ts_k * ts_k + t_amb_k * t_amb_k) * (ts_k + t_amb_k);
                    let g_rad = h_rad * area;
                    let g_rad_eff = (g_cond_i * g_rad) / max(g_cond_i + g_rad, 1e-12);
                    g_sum = g_sum + g_rad_eff;
                    q_net = q_net + g_rad_eff * (t_amb - tc);
                }
            }
        }

        if g_sum > 1e-12 {
            let t_next = tc + 0.90 * (tc - t_prev_i) + 0.92 * (q_net / g_sum);
            temp_dst[idx] = clamp(t_next, t_lo, t_hi);
        } else {
            temp_dst[idx] = clamp(tc, t_lo, t_hi);
        }
        return;
    }

    // THERMAL_MODE_FLUID == 0: 2nd-Order Van Leer TVD Advection + Molecular/Turbulent Diffusion + Kader CHT coupling
    let alpha_p = (k_f_local / rho_cp) + max(nut_buf[idx], 0.0) / 0.85;
    let vel_p = macro_vel_p[idx].xyz;
    let spd_p = length(vel_p);
    let y_w_p = max(clamp(props_i.z, 0.15, 1.0) * dx, 1e-6);
    var delta_t = 0.0;

    for (var d: u32 = 0u; d < 6u; d = d + 1u) {
        if (cut_mask & (1u << nb_dir_bit(d))) != 0u {
            continue;
        }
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
                let t_s = static_cells[nb * 4u + 1u].w;
                let h_conv = kader_h_conv(spd_p, nut_buf[idx], k_f_local, nu_local, y_w_p);
                let fo_film = clamp((h_conv * area * dt_sub) / (rho_cp * vol), 0.008, 0.11);
                delta_t = delta_t + fo_film * (t_s - tc);
            }
            continue;
        }
        if tm_nb == 2u {
            let t_s = temp_src[nb];
            let k_s = max(static_cells[nb * 4u].w, 0.02);
            let g_cond_s = 2.0 * k_s * dx;
            let h_conv = kader_h_conv(spd_p, nut_buf[idx], k_f_local, nu_local, y_w_p);
            let g_conv = max(h_conv * area, 1e-12);
            let g_sf = (g_cond_s * g_conv) / (g_cond_s + g_conv);
            let fo_phys = (g_sf * dt_sub) / (rho_cp * vol);
            let fo_film = clamp(fo_phys, 0.0, 0.11);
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

        let co = clamp(u_f * dt_over_dx, -0.32, 0.32);
        if co < -1e-7 {
            var psi = 0.0;
            let uxi = i32(gid.x) + 2 * off.x;
            let uyi = i32(gid.y) + 2 * off.y;
            let uzi = i32(gid.z) + 2 * off.z;
            if uxi >= 0 && uxi < i32(params.nx) && uyi >= 0 && uyi < i32(params.ny) && uzi >= 0 && uzi < i32(params.nz) {
                let up = cell_idx(u32(uxi), u32(uyi), u32(uzi));
                let up_info = cell_info[up].x;
                if (up_info & 0xffu) != 1u && ((up_info >> 8u) & 0xffu) != 2u {
                    let denom = tc - t_nb;
                    if abs(denom) > 1e-6 {
                        psi = van_leer((t_nb - temp_src[up]) / denom);
                    }
                }
            }
            let t_face = t_nb + 0.5 * (1.0 + co) * psi * (tc - t_nb);
            delta_t = delta_t + (-co) * (t_face - tc);
        } else if co > 1e-7 {
            var psi = 0.0;
            let uxi = i32(gid.x) - off.x;
            let uyi = i32(gid.y) - off.y;
            let uzi = i32(gid.z) - off.z;
            if uxi >= 0 && uxi < i32(params.nx) && uyi >= 0 && uyi < i32(params.ny) && uzi >= 0 && uzi < i32(params.nz) {
                let up = cell_idx(u32(uxi), u32(uyi), u32(uzi));
                let up_info = cell_info[up].x;
                if (up_info & 0xffu) != 1u && ((up_info >> 8u) & 0xffu) != 2u {
                    let denom = t_nb - tc;
                    if abs(denom) > 1e-6 {
                        psi = van_leer((tc - temp_src[up]) / denom);
                    }
                }
            }
            let t_face = tc + 0.5 * (1.0 - co) * psi * (t_nb - tc);
            delta_t = delta_t - co * (t_face - tc);
        }

        let alpha_nb = (params.k_fluid * thermal_cond_temp_mult(t_nb) / rho_cp) + max(nut_buf[nb], 0.0) / 0.85;
        let fo = clamp(0.5 * (alpha_p + alpha_nb) * dt_over_dx2, 0.0, 0.12);
        delta_t = delta_t + fo * (t_nb - tc);
    }

    temp_dst[idx] = clamp(tc + delta_t, t_lo, t_hi);
}
