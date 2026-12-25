//! Dual-Precision GPU (`wgpu` WGSL Compute) 3D Lattice Boltzmann & High-Precision CHT Accelerator:
//! - `Balanced` Tier: `D3Q19 RR-LBM + FP16S` (`10 * u32 / cell`, 47.4% VRAM reduction via core WGSL `pack2x16float`)
//! - `HighPrecisionFp32` Tier: `D3Q27 Parametrized Cumulant LBM + FP32` (`27 * f32 / cell`, Geier et al. 2015, unclamped `Re > 10⁷`)
//! - Exact directional `link_q[1..=26]` + 2nd-Order Quadratic Bouzidi + Zero-Bloat `cut_links`
//! - Latt & Chopard (2008) Regularized Non-Equilibrium Inlet/Outlet BCs + Synthetic Turbulent Inflow + Outlet Viscosity Sponge
//! - Multiple Reference Frame (`RotatingZoneMrf`) 3D Rotor Blades & Coriolis Wake Turning
//! - 2nd-Order Van Leer TVD Thermal Advection + Kader (1981) `T⁺` + Stefan-Boltzmann Radiation + TIM Contact Resistance + `ν(T), k_f(T)`

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytemuck::{Pod, Zeroable};
use kflow_model::{FaceBoundary, Project};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::lbm_cpu::{
    compute_strain_rate_phys, feq, feq27, inlet_ramp_factor, integrate_aero_surface_forces, outlet_relaxation,
    relax_air_age, step_species_field, step_vof_field, werner_wengle_tau_over_rho, LatticeScaling,
    MacroFields, TransportScratch, CX, CY, CZ, INLET_RAMP_STEPS, Q, WEIGHTS,
};
use crate::voxel::{
    VoxelGrid, CELL_FAN_DISK, CELL_FLUID, CELL_INLET, CELL_MOVING_WALL, CELL_OUTLET, CELL_POROUS,
    CELL_SOLID, D3Q27_C, D3Q27_W, Q27, THERMAL_MODE_FIXED_T,
};

const WORDS_PER_CELL_FP16S: usize = 10;

/// Pure-Rust IEEE-754 binary32 -> binary16 bit conversion matching WGSL `pack2x16float`.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_m = (m >> shift) as u16;
        let round_bit = ((m >> (shift - 1)) & 1) as u16;
        return sign | (half_m + round_bit);
    }
    let half_m = (mant >> 13) as u16;
    let round_bit = ((mant >> 12) & 1) as u16;
    sign | (((new_exp as u16) << 10) + half_m + round_bit)
}

#[inline]
pub fn pack2x16_u32(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16_bits(a)) | (u32::from(f32_to_f16_bits(b)) << 16)
}

/// Packs 4 quantized `link_q` bytes into an IEEE-754 `f32` guaranteed never to have exponent `0xff` (`NaN`/`Inf`),
/// avoiding any driver NaN-payload canonicalization when uploaded inside `array<vec4<f32>>`!
#[inline]
fn pack_4_link_q_f32(b0: u8, b1: u8, b2: u8, mut b3: u8) -> f32 {
    if (b3 & 0x7f) == 0x7f {
        b3 = b3.wrapping_add(1);
    }
    let word = u32::from(b0)
        | (u32::from(b1) << 8)
        | (u32::from(b2) << 16)
        | (u32::from(b3) << 24);
    f32::from_bits(word)
}

#[inline]
fn pack_eps_tim_f32(emissivity: f32, tim_cm2_kw: f32) -> f32 {
    let word = pack2x16_u32(emissivity.clamp(0.0, 1.0), tim_cm2_kw.clamp(0.0, 100.0));
    f32::from_bits(word)
}

#[inline]
fn pack_fp16s_cell(dst_10: &mut [u32], f_vals: &[f32; Q]) {
    for w in 0..9 {
        let k0 = w * 2;
        let k1 = k0 + 1;
        let df0 = f_vals[k0] - WEIGHTS[k0];
        let df1 = f_vals[k1] - WEIGHTS[k1];
        dst_10[w] = pack2x16_u32(df0, df1);
    }
    dst_10[9] = pack2x16_u32(f_vals[18] - WEIGHTS[18], 0.0);
}

#[inline]
fn pack_fp16s_eq_cell(dst_10: &mut [u32], rho: f32, u_lb: [f32; 3]) {
    let mut f_vals = [0.0f32; Q];
    for k in 0..Q {
        f_vals[k] = feq(k, rho, u_lb);
    }
    pack_fp16s_cell(dst_10, &f_vals);
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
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

pub struct GpuSolver {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    use_d3q27_fp32: bool,
    wale_pipeline: wgpu::ComputePipeline,
    lbm_pipeline: wgpu::ComputePipeline,
    thermal_pipeline: wgpu::ComputePipeline,
    bind_group_ab: wgpu::BindGroup,
    bind_group_ba: wgpu::BindGroup,
    thermal_bg_ab: wgpu::BindGroup,
    thermal_bg_ba: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    info_buf: wgpu::Buffer,
    static_buf: wgpu::Buffer,
    cell_info_host: Vec<[u32; 4]>,
    static_cells_host: Vec<[f32; 4]>,
    gpu_params: GpuParams,
    f_a_buf: wgpu::Buffer,
    f_b_buf: wgpu::Buffer,
    temp_a_buf: wgpu::Buffer,
    temp_b_buf: wgpu::Buffer,
    macro_vel_p_buf: wgpu::Buffer,
    nut_buf: wgpu::Buffer,
    fan_swirl_alpha_buf: wgpu::Buffer,
    fan_swirl_alpha_host: Vec<[f32; 4]>,
    f_parity: bool,
    pending_gpu_steps: usize,
    /// Read-back buffer kept across syncs: velocity + pressure, eddy viscosity, temperature.
    staging: Option<wgpu::Buffer>,
    transport: TransportScratch,
    lost: bool,
    pub fields: MacroFields,
    pub step_count: u64,
}

/// The window-less wgpu device, shared by every solver of this process.
#[derive(Clone)]
pub(crate) struct HeadlessDevice {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    /// The adapter is a CPU rasteriser such as llvmpipe or WARP.
    pub(crate) software: bool,
    lost: Arc<AtomicBool>,
}

/// Opens the best GPU, or returns the one opened earlier. Sweeps and design studies create many
/// solvers in a row, and opening a device takes much longer than building one.
pub(crate) fn headless_device() -> Result<HeadlessDevice, String> {
    static DEVICE: Mutex<Option<HeadlessDevice>> = Mutex::new(None);
    let mut slot = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(gpu) = slot.as_ref().filter(|g| !g.lost.load(Ordering::Relaxed)) {
        return Ok(gpu.clone());
    }
    *slot = None;

    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc.with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .map_err(|e| format!("no GPU adapter available: {e}"))?;

    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("kflow compute device"),
        required_features: wgpu::Features::empty(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| format!("GPU device request failed: {e}"))?;

    let lost = Arc::new(AtomicBool::new(false));
    let flag = lost.clone();
    device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::Relaxed));
    let gpu = HeadlessDevice {
        device: Arc::new(device),
        queue: Arc::new(queue),
        adapter_name: format!("{} ({:?})", info.name, info.backend),
        software: info.device_type == wgpu::DeviceType::Cpu,
        lost,
    };
    *slot = Some(gpu.clone());
    Ok(gpu)
}

impl GpuSolver {
    /// Creates a solver on a device of its own, for use without a window.
    pub fn try_new_headless(project: &Project, grid: VoxelGrid) -> Result<Self, String> {
        let gpu = headless_device()?;
        Self::with_device(gpu.device, gpu.queue, gpu.adapter_name, project, grid)
    }

    pub fn with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
        project: &Project,
        grid: VoxelGrid,
    ) -> Result<Self, String> {
        let scaling = LatticeScaling::from_project(project, &grid);
        let use_d3q27_fp32 = scaling.precision_mode.is_d3q27_cumulant();
        let [nx, ny, nz] = grid.dims;
        let total = nx * ny * nz;
        let f_bytes = if use_d3q27_fp32 {
            (total * Q27 * std::mem::size_of::<f32>()) as u64
        } else {
            (total * WORDS_PER_CELL_FP16S * std::mem::size_of::<u32>()) as u64
        };
        let static_bytes = (total * 4 * std::mem::size_of::<[f32; 4]>()) as u64;
        let max_bind = device.limits().max_storage_buffer_binding_size;
        if f_bytes > max_bind || static_bytes > max_bind {
            return Err("grid exceeds GPU max_storage_buffer_binding_size".into());
        }

        let b = &project.domain.boundaries;
        let mut sym_mask = 0u32;
        if matches!(b.min_x, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 1;
        }
        if matches!(b.max_x, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 2;
        }
        if matches!(b.min_y, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 4;
        }
        if matches!(b.max_y, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 8;
        }
        if matches!(b.min_z, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 16;
        }
        if matches!(b.max_z, FaceBoundary::FreeSlipSymmetry) {
            sym_mask |= 32;
        }

        let flags = u32::from(scaling.multiphase_vof)
            | (u32::from(scaling.wale_les) << 1)
            | (u32::from(scaling.non_reflecting_outlet) << 2)
            | (u32::from(scaling.thermal_enabled) << 3)
            | (u32::from(scaling.thermal_radiation_enabled) << 4)
            | (u32::from(scaling.temp_dependent_fluid) << 5)
            | (u32::from(scaling.outlet_sponge_on) << 6);
        let ramp0 = inlet_ramp_factor(0);
        let wall_func_on = if scaling.wale_les || scaling.cs_les > 0.0 {
            1.0
        } else {
            0.0
        };

        let gpu_params = GpuParams {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            sym_mask,
            dx: scaling.dx,
            dt: scaling.dt,
            vel_scale: scaling.vel_scale,
            tau0: scaling.tau0,
            cs_les: scaling.cs_les,
            rho_phys: scaling.rho_phys,
            vof_liquid_density: scaling.vof_liquid_density,
            vof_surface_tension: scaling.vof_surface_tension,
            gx: scaling.gravity_phys[0],
            gy: scaling.gravity_phys[1],
            gz: scaling.gravity_phys[2],
            flags,
            inlet_ramp: ramp0,
            nu_phys: scaling.nu_phys,
            wall_func_on,
            ambient_temp_c: scaling.ambient_temp_c,
            heat_source_temp_c: scaling.heat_source_temp_c,
            thermal_beta: scaling.thermal_expansion_beta,
            cp_fluid: scaling.cp_fluid,
            k_fluid: scaling.k_fluid,
            sim_time_s: 0.0,
            inlet_turb_pct: scaling.inlet_turbulence_pct,
            nu_lb: scaling.nu_lb,
            outlet_relax: outlet_relaxation(&grid),
        };

        let mut cell_info_host = vec![[0u32; 4]; total];
        let mut static_cells_host = vec![[0.0f32; 4]; total * 4];
        let mut fan_swirl_alpha_host = vec![[0.0f32; 4]; total];
        let mut macro_init = vec![[0.0f32; 4]; total];
        let mut temperature_c = vec![scaling.ambient_temp_c; total];
        let inv_vs = 1.0 / scaling.vel_scale;

        let mut f19_init = if use_d3q27_fp32 {
            Vec::new()
        } else {
            vec![0u32; total * WORDS_PER_CELL_FP16S]
        };
        let mut f27_init = if use_d3q27_fp32 {
            vec![0.0f32; total * Q27]
        } else {
            Vec::new()
        };

        for i in 0..total {
            let ct = grid.cell_type[i];
            let tm = grid.thermal_mode[i];
            let sdf_dx = grid.solid_sdf_dx[i];
            let info0 =
                u32::from(ct) | (u32::from(tm) << 8) | (u32::from(grid.part_index[i]) << 16);

            let om = grid.mrf_omega[i];
            let mrf_active =
                ct == CELL_FLUID && (om[0] * om[0] + om[1] * om[1] + om[2] * om[2]) > 1e-6;

            let (extra_y, extra_z) = if ct == CELL_FAN_DISK {
                let lut = grid.fan_pq_lut[i];
                (pack2x16_u32(lut[0], lut[1]), pack2x16_u32(lut[2], lut[3]))
            } else if ct == CELL_POROUS {
                let c2 = grid.porous_c2[i];
                (pack2x16_u32(c2[0], c2[1]), pack2x16_u32(c2[2], 0.0))
            } else if mrf_active {
                (pack2x16_u32(om[0], om[1]), pack2x16_u32(om[2], 0.0))
            } else {
                (0, 0)
            };

            let sponge_q = ((grid.sponge_sigma[i].clamp(0.0, 1.0) * 31.0).round() as u32).min(31);
            let info3 = u32::from(mrf_active)
                | (grid.cut_links[i] & 0x07ff_fffe)
                | (sponge_q << 27);
            cell_info_host[i] = [info0, extra_y, extra_z, info3];

            let k_th = grid.thermal_k_w_mk[i];
            let p_or_t = grid.thermal_power_or_temp[i];
            if scaling.thermal_enabled && tm == THERMAL_MODE_FIXED_T {
                temperature_c[i] = p_or_t;
            }

            let props = if ct == CELL_FAN_DISK {
                [grid.fan_pq[i][1], grid.fan_pq[i][0], sdf_dx, k_th]
            } else if ct == CELL_OUTLET {
                [0.0, grid.outlet_gauge_pa[i], sdf_dx, k_th]
            } else {
                [grid.porous_loss[i], 0.0, sdf_dx, k_th]
            };
            let pv_xyz = if ct == CELL_INLET || ct == CELL_MOVING_WALL || ct == CELL_FAN_DISK {
                grid.prescribed_vel[i]
            } else {
                [0.0; 3]
            };
            let lq = grid.link_q[i];
            static_cells_host[i * 4] = props;
            static_cells_host[i * 4 + 1] = [pv_xyz[0], pv_xyz[1], pv_xyz[2], p_or_t];
            static_cells_host[i * 4 + 2] = [
                pack_4_link_q_f32(lq[0], lq[1], lq[2], lq[3]),
                pack_4_link_q_f32(lq[4], lq[5], lq[6], lq[7]),
                pack_4_link_q_f32(lq[8], lq[9], lq[10], lq[11]),
                pack_4_link_q_f32(lq[12], lq[13], lq[14], lq[15]),
            ];
            static_cells_host[i * 4 + 3] = [
                pack_4_link_q_f32(lq[16], lq[17], lq[18], lq[19]),
                pack_4_link_q_f32(lq[20], lq[21], lq[22], lq[23]),
                pack_4_link_q_f32(lq[24], lq[25], 0, 0),
                pack_eps_tim_f32(grid.part_emissivity[i], grid.part_tim_cm2_kw[i]),
            ];

            let sw = if mrf_active {
                grid.mrf_vel[i]
            } else {
                grid.fan_swirl_vel[i]
            };
            fan_swirl_alpha_host[i] = [sw[0], sw[1], sw[2], grid.initial_alpha[i]];

            let vp = if ct == CELL_INLET {
                let raw = grid.prescribed_vel[i];
                [raw[0] * ramp0, raw[1] * ramp0, raw[2] * ramp0]
            } else if ct == CELL_MOVING_WALL {
                grid.prescribed_vel[i]
            } else {
                [0.0; 3]
            };
            macro_init[i] = [vp[0], vp[1], vp[2], 0.0];
            let u_lb = if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                [
                    (vp[0] * inv_vs).clamp(-0.18, 0.18),
                    (vp[1] * inv_vs).clamp(-0.18, 0.18),
                    (vp[2] * inv_vs).clamp(-0.18, 0.18),
                ]
            } else {
                [0.0; 3]
            };
            if use_d3q27_fp32 {
                let base = i * Q27;
                for k in 0..Q27 {
                    f27_init[base + k] = feq27(k, 1.0, u_lb);
                }
            } else if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                pack_fp16s_eq_cell(
                    &mut f19_init[i * WORDS_PER_CELL_FP16S..(i + 1) * WORDS_PER_CELL_FP16S],
                    1.0,
                    u_lb,
                );
            }
        }

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow params"),
            contents: bytemuck::bytes_of(&gpu_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let info_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow cell_info"),
            contents: bytemuck::cast_slice(&cell_info_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let static_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow static_cells"),
            contents: bytemuck::cast_slice(&static_cells_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let f_init_bytes: &[u8] = if use_d3q27_fp32 {
            bytemuck::cast_slice(&f27_init)
        } else {
            bytemuck::cast_slice(&f19_init)
        };
        let f_a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow f_a"),
            contents: f_init_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let f_b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow f_b"),
            contents: f_init_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let temp_a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow temp_a"),
            contents: bytemuck::cast_slice(&temperature_c),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let temp_b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow temp_b"),
            contents: bytemuck::cast_slice(&temperature_c),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let macro_vel_p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow macro_vel_p"),
            contents: bytemuck::cast_slice(&macro_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let nut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow nut"),
            // Eddy viscosity followed by the packed strain rate (see shader.wgsl)
            contents: bytemuck::cast_slice(&vec![0.0f32; 4 * total]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let fan_swirl_alpha_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow fan_swirl_alpha"),
            contents: bytemuck::cast_slice(&fan_swirl_alpha_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let shader_src = if use_d3q27_fp32 {
            include_str!("d3q27_shader.wgsl")
        } else {
            include_str!("shader.wgsl")
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kflow lbm_fluid shader"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });
        let thermal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kflow thermal_cht shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("thermal_shader.wgsl").into()),
        });

        let entry_u = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entry_s_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entry_s_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // 8 storage buffers max — compatible with strict mobile & desktop WebGPU/Vulkan limits
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kflow lbm bgl"),
            entries: &[
                entry_u(0),
                entry_s_ro(1),
                entry_s_ro(2),
                entry_s_ro(3),
                entry_s_ro(4),
                entry_s_rw(5),
                entry_s_rw(6),
                entry_s_rw(7),
                entry_s_ro(8),
            ],
        });

        // 6 storage buffers max for CHT thermal substeps
        let thermal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kflow thermal bgl"),
            entries: &[
                entry_u(0),
                entry_s_ro(1),
                entry_s_ro(2),
                entry_s_ro(3),
                entry_s_ro(4),
                entry_s_ro(5),
                entry_s_rw(6),
            ],
        });

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kflow compute pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let thermal_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kflow thermal pl"),
            bind_group_layouts: &[Some(&thermal_bgl)],
            immediate_size: 0,
        });

        let wale_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kflow wale_prepass"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("wale_prepass"),
            compilation_options: Default::default(),
            cache: None,
        });
        let lbm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kflow lbm_step"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("lbm_step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let thermal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kflow thermal_cht_step"),
            layout: Some(&thermal_pl_layout),
            module: &thermal_shader,
            entry_point: Some("thermal_cht_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_bg = |f_in: &wgpu::Buffer, f_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kflow lbm bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: info_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: static_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: temp_a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: f_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: f_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: macro_vel_p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: nut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: fan_swirl_alpha_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let make_thermal_bg = |t_in: &wgpu::Buffer, t_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kflow thermal bg"),
                layout: &thermal_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: info_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: static_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: macro_vel_p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: nut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: t_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: t_out.as_entire_binding(),
                    },
                ],
            })
        };

        let bind_group_ab = make_bg(&f_a_buf, &f_b_buf);
        let bind_group_ba = make_bg(&f_b_buf, &f_a_buf);
        let thermal_bg_ab = make_thermal_bg(&temp_a_buf, &temp_b_buf);
        let thermal_bg_ba = make_thermal_bg(&temp_b_buf, &temp_a_buf);

        let velocity: Vec<[f32; 3]> = macro_init.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let mean_velocity = velocity.clone();
        let liquid_alpha = grid.initial_alpha.clone();
        let species_ppm = vec![scaling.species_ambient_ppm; total];
        let transport = TransportScratch::new(&grid);
        Ok(Self {
            device,
            queue,
            adapter_name,
            fields: MacroFields {
                dims: grid.dims,
                origin: grid.origin,
                dx: grid.dx,
                velocity,
                pressure_pa: vec![0.0; total],
                eddy_viscosity: vec![0.0; total],
                air_age_s: vec![0.0; total],
                liquid_alpha,
                species_ppm,
                temperature_c,
                mean_velocity,
                mean_pressure_pa: vec![0.0; total],
                vel_rms: vec![0.0; total],
                vel_m2: vec![0.0; total],
                avg_samples: 0,
                aero_force_n: [0.0; 3],
                sim_time_s: 0.0,
            },
            grid,
            scaling,
            use_d3q27_fp32,
            wale_pipeline,
            lbm_pipeline,
            thermal_pipeline,
            bind_group_ab,
            bind_group_ba,
            thermal_bg_ab,
            thermal_bg_ba,
            params_buf,
            info_buf,
            static_buf,
            cell_info_host,
            static_cells_host,
            gpu_params,
            f_a_buf,
            f_b_buf,
            temp_a_buf,
            temp_b_buf,
            macro_vel_p_buf,
            nut_buf,
            fan_swirl_alpha_buf,
            fan_swirl_alpha_host,
            f_parity: false,
            pending_gpu_steps: 0,
            staging: None,
            transport,
            lost: false,
            step_count: 0,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Uploads full 3D checkpoint / prolonged AMR fields and Lagrava stress-consistent
    /// `f = f^eq(ρ, u) + f^(1)(Π^(1))` populations back to GPU buffers (`FP16S` or `D3Q27 FP32`).
    pub fn restore_state(&mut self, mut fields: MacroFields, step_count: u64) {
        let [nx, ny, nz] = self.grid.dims;
        let total = nx * ny * nz;
        if fields.dims != self.grid.dims || fields.velocity.len() != total {
            return;
        }
        if fields.temperature_c.len() != total {
            fields.temperature_c = vec![self.scaling.ambient_temp_c; total];
        }
        let inv_vs = 1.0 / self.scaling.vel_scale;
        let inv_rho_cs2 =
            3.0 / (self.scaling.rho_phys * self.scaling.vel_scale * self.scaling.vel_scale);
        let nu_scale = self.scaling.dx * self.scaling.vel_scale;
        let mut macro_buf = vec![[0.0f32; 4]; total];

        if self.use_d3q27_fp32 {
            let mut f27_buf = vec![0.0f32; total * Q27];
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let i = self.grid.idx(ix, iy, iz);
                        let v = fields.velocity[i];
                        macro_buf[i] = [v[0], v[1], v[2], fields.pressure_pa[i]];
                        let ct = self.grid.cell_type[i];
                        let base = i * Q27;
                        if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                            let u_lb = [
                                (v[0] * inv_vs).clamp(-0.18, 0.18),
                                (v[1] * inv_vs).clamp(-0.18, 0.18),
                                (v[2] * inv_vs).clamp(-0.18, 0.18),
                            ];
                            let rho_lb =
                                (1.0 + fields.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
                            let nut_lb =
                                (fields.eddy_viscosity[i] / nu_scale.max(1e-9)).clamp(0.0, 0.25);
                            let tau_eff = self.scaling.tau0 + 3.0 * nut_lb;
                            let s_p =
                                compute_strain_rate_phys(&fields.velocity, &self.grid, ix, iy, iz);
                            let pref = -2.0 * (1.0 / 3.0) * rho_lb * tau_eff * self.scaling.dt;
                            let (p_xx, p_yy, p_zz, p_xy, p_xz, p_yz) = (
                                pref * s_p[0],
                                pref * s_p[1],
                                pref * s_p[2],
                                pref * s_p[3],
                                pref * s_p[4],
                                pref * s_p[5],
                            );
                            for k in 0..Q27 {
                                let c = D3Q27_C[k];
                                let (cx, cy, cz) = (c[0] as f32, c[1] as f32, c[2] as f32);
                                let f_neq = 4.5
                                    * D3Q27_W[k]
                                    * ((cx * cx - 1.0 / 3.0) * p_xx
                                        + (cy * cy - 1.0 / 3.0) * p_yy
                                        + (cz * cz - 1.0 / 3.0) * p_zz
                                        + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                                f27_buf[base + k] = (feq27(k, rho_lb, u_lb) + f_neq).max(0.0);
                            }
                        } else {
                            for k in 0..Q27 {
                                f27_buf[base + k] = D3Q27_W[k];
                            }
                        }
                        self.fan_swirl_alpha_host[i][3] = fields.liquid_alpha[i];
                    }
                }
            }
            self.queue
                .write_buffer(&self.f_a_buf, 0, bytemuck::cast_slice(&f27_buf));
            self.queue
                .write_buffer(&self.f_b_buf, 0, bytemuck::cast_slice(&f27_buf));
        } else {
            let mut f_buf = vec![0u32; total * WORDS_PER_CELL_FP16S];
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let i = self.grid.idx(ix, iy, iz);
                        let v = fields.velocity[i];
                        macro_buf[i] = [v[0], v[1], v[2], fields.pressure_pa[i]];
                        let ct = self.grid.cell_type[i];
                        if ct != CELL_SOLID && ct != CELL_MOVING_WALL {
                            let u_lb = [
                                (v[0] * inv_vs).clamp(-0.18, 0.18),
                                (v[1] * inv_vs).clamp(-0.18, 0.18),
                                (v[2] * inv_vs).clamp(-0.18, 0.18),
                            ];
                            let rho_lb =
                                (1.0 + fields.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
                            let nut_lb =
                                (fields.eddy_viscosity[i] / nu_scale.max(1e-9)).clamp(0.0, 0.25);
                            let tau_eff = self.scaling.tau0 + 3.0 * nut_lb;
                            let s_p =
                                compute_strain_rate_phys(&fields.velocity, &self.grid, ix, iy, iz);
                            let pref = -2.0 * (1.0 / 3.0) * rho_lb * tau_eff * self.scaling.dt;
                            let (p_xx, p_yy, p_zz, p_xy, p_xz, p_yz) = (
                                pref * s_p[0],
                                pref * s_p[1],
                                pref * s_p[2],
                                pref * s_p[3],
                                pref * s_p[4],
                                pref * s_p[5],
                            );
                            let mut f_vals = [0.0f32; Q];
                            for k in 0..Q {
                                let (cx, cy, cz) = (CX[k] as f32, CY[k] as f32, CZ[k] as f32);
                                let f_neq = 4.5
                                    * WEIGHTS[k]
                                    * ((cx * cx - 1.0 / 3.0) * p_xx
                                        + (cy * cy - 1.0 / 3.0) * p_yy
                                        + (cz * cz - 1.0 / 3.0) * p_zz
                                        + 2.0 * (cx * cy * p_xy + cx * cz * p_xz + cy * cz * p_yz));
                                f_vals[k] = (feq(k, rho_lb, u_lb) + f_neq).max(0.0);
                            }
                            pack_fp16s_cell(
                                &mut f_buf
                                    [i * WORDS_PER_CELL_FP16S..(i + 1) * WORDS_PER_CELL_FP16S],
                                &f_vals,
                            );
                        }
                        self.fan_swirl_alpha_host[i][3] = fields.liquid_alpha[i];
                    }
                }
            }
            self.queue
                .write_buffer(&self.f_a_buf, 0, bytemuck::cast_slice(&f_buf));
            self.queue
                .write_buffer(&self.f_b_buf, 0, bytemuck::cast_slice(&f_buf));
        }

        self.queue
            .write_buffer(&self.temp_a_buf, 0, bytemuck::cast_slice(&fields.temperature_c));
        self.queue
            .write_buffer(&self.temp_b_buf, 0, bytemuck::cast_slice(&fields.temperature_c));
        self.queue
            .write_buffer(&self.macro_vel_p_buf, 0, bytemuck::cast_slice(&macro_buf));
        self.queue
            .write_buffer(&self.nut_buf, 0, bytemuck::cast_slice(&fields.eddy_viscosity));
        self.queue.write_buffer(
            &self.fan_swirl_alpha_buf,
            0,
            bytemuck::cast_slice(&self.fan_swirl_alpha_host),
        );
        self.gpu_params.inlet_ramp = inlet_ramp_factor(step_count);
        self.gpu_params.sim_time_s = fields.sim_time_s;
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.gpu_params));
        self.f_parity = false;
        self.pending_gpu_steps = 0;
        self.fields = fields;
        self.step_count = step_count;
    }

    /// Updates cut-plane Dirichlet/Neumann boundary cells on a fine GPU AMR block directly from a live coarse `MacroFields`
    /// during synchronized 2-Way Lagrava AMR stepping without resetting interior GPU populations!
    pub fn update_amr_interface_from_coarse(
        &mut self,
        coarse: &MacroFields,
        cut_faces: [bool; 6],
        default_temp_c: f32,
    ) {
        let prolonged = coarse.prolong_to_grid(&self.grid, default_temp_c);
        let [rnx, rny, rnz] = self.grid.dims;
        let mut dirty = false;
        for iz in 0..rnz {
            for iy in 0..rny {
                for ix in 0..rnx {
                    let mut inward: Option<[f32; 3]> = None;
                    if ix == 0 && cut_faces[0] {
                        inward = Some([1.0, 0.0, 0.0]);
                    } else if ix + 1 == rnx && cut_faces[1] {
                        inward = Some([-1.0, 0.0, 0.0]);
                    } else if iy == 0 && cut_faces[2] {
                        inward = Some([0.0, 1.0, 0.0]);
                    } else if iy + 1 == rny && cut_faces[3] {
                        inward = Some([0.0, -1.0, 0.0]);
                    } else if iz == 0 && cut_faces[4] {
                        inward = Some([0.0, 0.0, 1.0]);
                    } else if iz + 1 == rnz && cut_faces[5] {
                        inward = Some([0.0, 0.0, -1.0]);
                    }
                    let Some(n_in) = inward else {
                        continue;
                    };
                    let idx = self.grid.idx(ix, iy, iz);
                    if self.grid.part_index[idx] != u16::MAX {
                        continue;
                    }
                    let vc = prolonged.velocity[idx];
                    let vn = vc[0] * n_in[0] + vc[1] * n_in[1] + vc[2] * n_in[2];
                    if vn >= -0.02 {
                        self.grid.cell_type[idx] = CELL_INLET;
                        self.grid.prescribed_vel[idx] = vc;
                        self.cell_info_host[idx][0] =
                            (self.cell_info_host[idx][0] & !0xffu32) | u32::from(CELL_INLET);
                        self.static_cells_host[idx * 4 + 1][0] = vc[0];
                        self.static_cells_host[idx * 4 + 1][1] = vc[1];
                        self.static_cells_host[idx * 4 + 1][2] = vc[2];
                    } else {
                        self.grid.cell_type[idx] = CELL_OUTLET;
                        self.grid.outlet_gauge_pa[idx] = prolonged.pressure_pa[idx];
                        self.cell_info_host[idx][0] =
                            (self.cell_info_host[idx][0] & !0xffu32) | u32::from(CELL_OUTLET);
                        self.static_cells_host[idx * 4][1] = prolonged.pressure_pa[idx];
                    }
                    dirty = true;
                }
            }
        }
        if dirty {
            self.queue.write_buffer(
                &self.info_buf,
                0,
                bytemuck::cast_slice(&self.cell_info_host),
            );
            self.queue.write_buffer(
                &self.static_buf,
                0,
                bytemuck::cast_slice(&self.static_cells_host),
            );
        }
    }

    pub fn step_n(&mut self, n_steps: usize) -> f32 {
        self.step_n_throttled(n_steps, true).unwrap_or(0.0)
    }

    /// The device this solver runs on, for creating further solvers on it.
    pub fn shared_device(&self) -> (Arc<wgpu::Device>, Arc<wgpu::Queue>, String) {
        (self.device.clone(), self.queue.clone(), self.adapter_name.clone())
    }

    /// `true` once a read-back failed because the GPU device was lost.
    pub fn is_lost(&self) -> bool {
        self.lost
    }

    /// Executes `n_steps` on GPU; when `readback == false` (and VOF is off), skips CPU `map_async`
    /// stall so interactive rendering stays smooth while fluid & CHT thermal run 100% GPU-resident.
    pub fn step_n_throttled(&mut self, n_steps: usize, readback: bool) -> Option<f32> {
        let total_steps = n_steps.max(1);
        let force_sync = self.scaling.multiphase_vof;
        let synth_turb = self.gpu_params.wall_func_on > 0.5 && self.scaling.inlet_turbulence_pct > 0.05;
        let chunk = if force_sync {
            2
        } else if synth_turb {
            4
        } else {
            total_steps
        };
        let mut remaining = total_steps;
        let mut last_res = None;

        while remaining > 0 {
            let batch = if self.step_count < INLET_RAMP_STEPS {
                1
            } else {
                remaining.min(chunk)
            };
            let target_ramp = inlet_ramp_factor(self.step_count);
            let target_time = self.fields.sim_time_s;
            if (self.gpu_params.inlet_ramp - target_ramp).abs() > 1e-6
                || (synth_turb && (self.gpu_params.sim_time_s - target_time).abs() > 1e-7)
            {
                self.gpu_params.inlet_ramp = target_ramp;
                self.gpu_params.sim_time_s = target_time;
                self.queue
                    .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.gpu_params));
            }
            self.dispatch_compute_only(batch);
            self.pending_gpu_steps += batch;
            remaining -= batch;

            let should_sync = force_sync || (readback && remaining == 0);
            if should_sync {
                let steps_since_sync = self.pending_gpu_steps.max(1);
                self.pending_gpu_steps = 0;
                last_res = Some(self.sync_fields_from_gpu(steps_since_sync));
            }
        }
        last_res
    }

    fn dispatch_compute_only(&mut self, n_steps: usize) {
        let [nx, ny, nz] = self.grid.dims;
        let wx = (nx as u32).div_ceil(4);
        let wy = (ny as u32).div_ceil(4);
        let wz = (nz as u32).div_ceil(4);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kflow step_n"),
            });

        for _ in 0..n_steps.max(1) {
            let bg = if self.f_parity {
                &self.bind_group_ba
            } else {
                &self.bind_group_ab
            };
            if self.scaling.wale_les {
                let mut wpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wale_prepass"),
                    timestamp_writes: None,
                });
                wpass.set_pipeline(&self.wale_pipeline);
                wpass.set_bind_group(0, bg, &[]);
                wpass.dispatch_workgroups(wx, wy, wz);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lbm_step"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.lbm_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(wx, wy, wz);
            }
            if self.scaling.thermal_enabled {
                for sub in 0..6 {
                    let t_bg = if sub % 2 == 0 {
                        &self.thermal_bg_ab
                    } else {
                        &self.thermal_bg_ba
                    };
                    let mut tpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("thermal_cht_step"),
                        timestamp_writes: None,
                    });
                    tpass.set_pipeline(&self.thermal_pipeline);
                    tpass.set_bind_group(0, t_bg, &[]);
                    tpass.dispatch_workgroups(wx, wy, wz);
                }
            }
            self.f_parity = !self.f_parity;
            self.fields.sim_time_s += self.scaling.dt;
            self.step_count += 1;
        }

        self.queue.submit(Some(encoder.finish()));
    }

    fn sync_fields_from_gpu(&mut self, batch_steps: usize) -> f32 {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        let thermal = self.scaling.thermal_enabled;
        let vec4_bytes = total * std::mem::size_of::<[f32; 4]>();
        let f32_bytes = total * std::mem::size_of::<f32>();
        let bytes = vec4_bytes + f32_bytes * if thermal { 2 } else { 1 };

        let stage = self.staging.take().unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kflow readback staging"),
                size: bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kflow readback"),
            });
        let (v4, f1) = (vec4_bytes as u64, f32_bytes as u64);
        enc.copy_buffer_to_buffer(&self.macro_vel_p_buf, 0, &stage, 0, v4);
        enc.copy_buffer_to_buffer(&self.nut_buf, 0, &stage, v4, f1);
        if thermal {
            enc.copy_buffer_to_buffer(&self.temp_a_buf, 0, &stage, v4 + f1, f1);
        }
        self.queue.submit(Some(enc.finish()));
        if !map_for_read(&self.device, &stage) {
            // Device lost (driver reset, GPU unplugged): keep the last good fields and let the
            // engine carry on from them on the CPU.
            self.lost = true;
            return f32::MAX;
        }

        const CHUNK: usize = 16 * 1024;
        let (dv2, v2) = {
            let data = stage.slice(..).get_mapped_range();
            let (vel_p, rest) = data.split_at(vec4_bytes);
            let (nut, temp) = rest.split_at(f32_bytes);
            let vel_p: &[[f32; 4]] = bytemuck::cast_slice(vel_p);
            self.fields
                .eddy_viscosity
                .copy_from_slice(bytemuck::cast_slice(nut));
            if thermal {
                let temp: &[f32] = bytemuck::cast_slice(&temp[..f32_bytes]);
                self.fields.temperature_c.resize(total, 0.0);
                self.fields.temperature_c.copy_from_slice(temp);
            }
            let sums: Vec<(f64, f64)> = self
                .fields
                .velocity
                .par_chunks_mut(CHUNK)
                .zip(self.fields.pressure_pa.par_chunks_mut(CHUNK))
                .zip(vel_p.par_chunks(CHUNK))
                .map(|((vel, prs), src)| {
                    let (mut dv2, mut v2) = (0.0f64, 0.0f64);
                    for ((old, p_out), &[vx, vy, vz, p]) in vel.iter_mut().zip(prs).zip(src) {
                        let (dx, dy, dz) = (vx - old[0], vy - old[1], vz - old[2]);
                        dv2 += (dx * dx + dy * dy + dz * dz) as f64;
                        v2 += (vx * vx + vy * vy + vz * vz) as f64;
                        *old = [vx, vy, vz];
                        *p_out = p;
                    }
                    (dv2, v2)
                })
                .collect();
            sums.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        stage.unmap();
        self.staging = Some(stage);

        if self.scaling.multiphase_vof {
            for _ in 0..batch_steps.max(1) {
                step_vof_field(
                    &self.grid,
                    &self.scaling,
                    &mut self.fields,
                    &mut self.transport,
                    2,
                );
            }
            for (dst, &a) in self
                .fan_swirl_alpha_host
                .iter_mut()
                .zip(self.fields.liquid_alpha.iter())
            {
                dst[3] = a;
            }
            self.queue.write_buffer(
                &self.fan_swirl_alpha_buf,
                0,
                bytemuck::cast_slice(&self.fan_swirl_alpha_host),
            );
        }

        if self.scaling.species_enabled {
            step_species_field(
                &self.grid,
                &self.scaling,
                &mut self.fields,
                &mut self.transport,
                (2 * batch_steps).clamp(2, 16),
            );
        }

        self.fields.aero_force_n = integrate_aero_surface_forces(
            &self.grid,
            &self.scaling,
            &self.fields.velocity,
            &self.fields.pressure_pa,
        )
        .unwrap_or_else(|| estimate_surface_aero_force(&self.grid, &self.scaling, &self.fields));
        relax_air_age(
            &self.grid,
            &self.scaling,
            &mut self.fields,
            &mut self.transport,
            0.80,
            3,
        );

        // Change per step, the same measure the CPU solver reports: the convergence tolerance must not
        // depend on how many steps lie between two read-backs.
        if v2 > 1e-18 {
            (dv2 / v2).sqrt() as f32 / batch_steps.max(1) as f32
        } else {
            0.0
        }
    }
}

/// Maps `buf` for reading and waits until it is ready; `false` when the device is gone.
///
/// `Device::poll(Wait)` keeps wgpu's fence locked for the whole wait, and `Queue::submit` needs that
/// lock: a solver thread waiting that way would freeze the UI thread drawing on the same device.
/// Polling in short intervals lets both make progress.
fn map_for_read(device: &wgpu::Device, buf: &wgpu::Buffer) -> bool {
    const PENDING: u8 = 0;
    const READY: u8 = 1;
    const FAILED: u8 = 2;
    let state = Arc::new(AtomicU8::new(PENDING));
    let done = state.clone();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        done.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
    });
    let mut spins = 0u32;
    loop {
        let polled = device.poll(wgpu::PollType::Poll);
        match state.load(Ordering::Acquire) {
            READY => return true,
            FAILED => return false,
            _ if polled.is_err() => return false,
            _ => {}
        }
        spins += 1;
        if spins < 16 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(if spins < 64 { 50 } else { 200 }));
        }
    }
}

/// Fallback voxel-boundary force integrator used only when `grid.aero_patches` is empty.
fn estimate_surface_aero_force(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &MacroFields,
) -> [f32; 3] {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let area = (dx * dx) as f64;
    let mut force = [0.0f64; 3];
    let faces: [(i32, i32, i32, usize, f64); 6] = [
        (-1, 0, 0, 0, 1.0),
        (1, 0, 0, 0, -1.0),
        (0, -1, 0, 1, 1.0),
        (0, 1, 0, 1, -1.0),
        (0, 0, -1, 2, 1.0),
        (0, 0, 1, 2, -1.0),
    ];

    for iz in 1..nz.saturating_sub(1) {
        for iy in 1..ny.saturating_sub(1) {
            for ix in 1..nx.saturating_sub(1) {
                let idx = grid.idx(ix, iy, iz);
                if (grid.cell_type[idx] != CELL_SOLID && grid.cell_type[idx] != CELL_MOVING_WALL)
                    || grid.part_index[idx] == u16::MAX
                {
                    continue;
                }
                let mut exposed_cnt = 0u32;
                for &(ox, oy, oz, _, _) in &faces {
                    let nb = grid.idx(
                        (ix as i32 + ox) as usize,
                        (iy as i32 + oy) as usize,
                        (iz as i32 + oz) as usize,
                    );
                    if grid.cell_type[nb] != CELL_SOLID && grid.cell_type[nb] != CELL_MOVING_WALL {
                        exposed_cnt += 1;
                    }
                }
                if exposed_cnt == 0 {
                    continue;
                }
                let shear_area = area / (exposed_cnt as f64).sqrt();

                for &(ox, oy, oz, axis, push_sign) in &faces {
                    let nb = grid.idx(
                        (ix as i32 + ox) as usize,
                        (iy as i32 + oy) as usize,
                        (iz as i32 + oz) as usize,
                    );
                    let nb_ct = grid.cell_type[nb];
                    if nb_ct == CELL_SOLID || nb_ct == CELL_MOVING_WALL {
                        continue;
                    }
                    force[axis] += (fields.pressure_pa[nb] as f64) * area * push_sign;

                    let mut v_t = fields.velocity[nb];
                    v_t[axis] = 0.0;
                    let spd_t = (v_t[0] * v_t[0] + v_t[1] * v_t[1] + v_t[2] * v_t[2]).sqrt();
                    if spd_t > 1e-5 {
                        let y_wall = (grid.solid_sdf_dx[nb].clamp(0.10, 1.0) * dx).max(1e-6);
                        let tau_w = (scaling.rho_phys
                            * werner_wengle_tau_over_rho(spd_t, y_wall, scaling.nu_phys))
                            as f64;
                        let inv_spd = 1.0 / (spd_t as f64);
                        force[0] += tau_w * shear_area * (v_t[0] as f64 * inv_spd);
                        force[1] += tau_w * shear_area * (v_t[1] as f64 * inv_spd);
                        force[2] += tau_w * shear_area * (v_t[2] as f64 * inv_spd);
                    }
                }
            }
        }
    }
    [force[0] as f32, force[1] as f32, force[2] as f32]
}
