//! GPU (`wgpu` WGSL Compute) 3D Lattice Boltzmann & Conjugate Heat Transfer accelerator.
//!
//! Shares an existing `wgpu::Device` & `wgpu::Queue` (from the interactive viewport) or
//! initializes a headless GPU adapter on demand for CLI/batch runs.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use kflow_model::{FaceBoundary, Project};
use wgpu::util::DeviceExt;

use crate::lbm_cpu::{
    feq, step_species_field, step_vof_field, LatticeScaling, MacroFields, Q,
};
use crate::voxel::{VoxelGrid, CELL_FAN_DISK, CELL_INLET, CELL_SOLID};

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
    cp_phys: f32,
    nu_phys: f32,

    prandtl: f32,
    prandtl_turb: f32,
    beta: f32,
    ambient_temp_c: f32,

    gx: f32,
    gy: f32,
    gz: f32,
    flags: u32,

    rad_ambient_k: f32,
    vof_liquid_density: f32,
    vof_surface_tension: f32,
    thermal_dt_s: f32,
}

pub struct GpuSolver {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    lbm_pipeline: wgpu::ComputePipeline,
    snapshot_temp_pipeline: wgpu::ComputePipeline,
    thermal_red_pipeline: wgpu::ComputePipeline,
    thermal_black_pipeline: wgpu::ComputePipeline,
    bind_group_ab: wgpu::BindGroup,
    bind_group_ba: wgpu::BindGroup,
    bind_group_th_ab: wgpu::BindGroup,
    bind_group_th_ba: wgpu::BindGroup,
    f_a_buf: wgpu::Buffer,
    f_b_buf: wgpu::Buffer,
    macro_vel_p_buf: wgpu::Buffer,
    temp_a_buf: wgpu::Buffer,
    temp_b_buf: wgpu::Buffer,
    temp_prev_buf: wgpu::Buffer,
    nut_buf: wgpu::Buffer,
    fan_swirl_alpha_buf: wgpu::Buffer,
    fan_swirl_alpha_host: Vec<[f32; 4]>,
    f_parity: bool,
    t_parity: bool,
    pub fields: MacroFields,
    pub step_count: u64,
}

impl GpuSolver {
    pub fn try_new_headless(project: &Project, grid: VoxelGrid) -> Result<Self, String> {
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
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kflow compute device"),
            required_features: wgpu::Features::empty(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| format!("GPU device request failed: {e}"))?;

        Self::with_device(Arc::new(device), Arc::new(queue), adapter_name, project, grid)
    }

    pub fn with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
        project: &Project,
        grid: VoxelGrid,
    ) -> Result<Self, String> {
        let scaling = LatticeScaling::from_project(project, &grid);
        let [nx, ny, nz] = grid.dims;
        let total = nx * ny * nz;
        let f_bytes = (total * Q * std::mem::size_of::<f32>()) as u64;
        if f_bytes > device.limits().max_storage_buffer_binding_size as u64 {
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

        let mut flags = 0u32;
        if scaling.buoyancy_enabled {
            flags |= 1;
        }
        if scaling.wall_bl_enhancement {
            flags |= 2;
        }
        if scaling.radiation_enabled {
            flags |= 4;
        }
        if scaling.multiphase_vof {
            flags |= 8;
        }
        if scaling.transient_thermal {
            flags |= 16;
        }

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
            cp_phys: scaling.cp_phys,
            nu_phys: scaling.nu_phys,
            prandtl: scaling.prandtl,
            prandtl_turb: scaling.prandtl_turb,
            beta: scaling.beta,
            ambient_temp_c: scaling.ambient_temp_c,
            gx: scaling.gravity_phys[0],
            gy: scaling.gravity_phys[1],
            gz: scaling.gravity_phys[2],
            flags,
            rad_ambient_k: scaling.radiation_ambient_k,
            vof_liquid_density: scaling.vof_liquid_density,
            vof_surface_tension: scaling.vof_surface_tension,
            thermal_dt_s: scaling.thermal_dt_s,
        };

        let mut cell_info = vec![0u32; total];
        let mut cell_props = vec![[0.0f32; 4]; total];
        let mut presc_vel = vec![[0.0f32; 4]; total];
        let mut fan_swirl_alpha_host = vec![[0.0f32; 4]; total];
        let mut thermal_props_host = vec![[0.0f32; 4]; total];
        let mut f_init = vec![0.0f32; total * Q];
        let mut macro_init = vec![[0.0f32; 4]; total];
        let mut temp_init = vec![project.domain.ambient_temp_c; total];
        let inv_vs = 1.0 / scaling.vel_scale;

        for i in 0..total {
            let ct = grid.cell_type[i];
            let mut info = u32::from(ct) | (u32::from(grid.part_index[i]) << 16);
            if grid.fixed_temp_mask[i] != 0 {
                info |= 0x100;
                temp_init[i] = grid.prescribed_temp_c[i];
            } else if grid.initial_alpha[i] > 0.5 {
                temp_init[i] = grid.prescribed_temp_c[i];
            }
            cell_info[i] = info;
            thermal_props_host[i] = [
                grid.rho_cp[i],
                grid.contact_res_m2k_w[i],
                grid.k_aniso[i][0],
                grid.k_aniso[i][1],
            ];
            let prop_w = if ct == CELL_FAN_DISK {
                grid.fan_pq[i][1]
            } else {
                grid.porous_loss[i]
            };
            cell_props[i] = [
                grid.conductivity[i],
                grid.heat_source_w_m3[i],
                grid.prescribed_temp_c[i],
                prop_w,
            ];
            let (pv_xyz, pv_w) = if ct == CELL_INLET {
                (grid.prescribed_vel[i], 0.0)
            } else if ct == CELL_FAN_DISK {
                (grid.prescribed_vel[i], grid.fan_pq[i][0])
            } else if ct == CELL_SOLID {
                ([0.0; 3], grid.emissivity[i])
            } else {
                ([0.0; 3], 0.0)
            };
            presc_vel[i] = [pv_xyz[0], pv_xyz[1], pv_xyz[2], pv_w];
            let sw = grid.fan_swirl_vel[i];
            fan_swirl_alpha_host[i] = [sw[0], sw[1], sw[2], grid.initial_alpha[i]];

            let vp = if ct == CELL_INLET {
                grid.prescribed_vel[i]
            } else {
                [0.0; 3]
            };
            macro_init[i] = [vp[0], vp[1], vp[2], 0.0];
            let u_lb = [
                (vp[0] * inv_vs).clamp(-0.18, 0.18),
                (vp[1] * inv_vs).clamp(-0.18, 0.18),
                (vp[2] * inv_vs).clamp(-0.18, 0.18),
            ];
            for k in 0..Q {
                f_init[i * Q + k] = feq(k, 1.0, u_lb);
            }
        }

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow params"),
            contents: bytemuck::bytes_of(&gpu_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let info_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow cell_info"),
            contents: bytemuck::cast_slice(&cell_info),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let props_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow cell_props"),
            contents: bytemuck::cast_slice(&cell_props),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pvel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow presc_vel"),
            contents: bytemuck::cast_slice(&presc_vel),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let f_a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow f_a"),
            contents: bytemuck::cast_slice(&f_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let f_b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow f_b"),
            contents: bytemuck::cast_slice(&f_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let macro_vel_p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow macro_vel_p"),
            contents: bytemuck::cast_slice(&macro_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let temp_a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow temp_a"),
            contents: bytemuck::cast_slice(&temp_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let temp_b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow temp_b"),
            contents: bytemuck::cast_slice(&temp_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let nut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow nut"),
            contents: bytemuck::cast_slice(&vec![0.0f32; total]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let fan_swirl_alpha_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow fan_swirl_alpha"),
            contents: bytemuck::cast_slice(&fan_swirl_alpha_host),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let thermal_props_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow thermal_props"),
            contents: bytemuck::cast_slice(&thermal_props_host),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let temp_prev_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kflow temp_prev"),
            contents: bytemuck::cast_slice(&temp_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kflow lbm_cht shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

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

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kflow bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                entry_s_ro(1),
                entry_s_ro(2),
                entry_s_ro(3),
                entry_s_ro(4),
                entry_s_rw(5),
                entry_s_rw(6),
                entry_s_ro(7),
                entry_s_rw(8),
                entry_s_rw(9),
                entry_s_ro(10),
                entry_s_ro(11),
                entry_s_rw(12),
            ],
        });

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kflow compute pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let lbm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kflow lbm_step"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("lbm_step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let snapshot_temp_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("kflow snapshot_temp_prev"),
                layout: Some(&pl_layout),
                module: &shader,
                entry_point: Some("snapshot_temp_prev"),
                compilation_options: Default::default(),
                cache: None,
            });
        let thermal_red_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("kflow thermal_step_red"),
                layout: Some(&pl_layout),
                module: &shader,
                entry_point: Some("thermal_step_red"),
                compilation_options: Default::default(),
                cache: None,
            });
        let thermal_black_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("kflow thermal_step_black"),
                layout: Some(&pl_layout),
                module: &shader,
                entry_point: Some("thermal_step_black"),
                compilation_options: Default::default(),
                cache: None,
            });

        let make_bg = |f_in: &wgpu::Buffer,
                       f_out: &wgpu::Buffer,
                       t_in: &wgpu::Buffer,
                       t_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kflow bg"),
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
                        resource: props_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pvel_buf.as_entire_binding(),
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
                        resource: t_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: t_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: nut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: fan_swirl_alpha_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: thermal_props_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: temp_prev_buf.as_entire_binding(),
                    },
                ],
            })
        };

        // Four combinations of `(f_parity, t_parity)` so fluid and thermal ping-pong independently
        let bind_group_ab = make_bg(&f_a_buf, &f_b_buf, &temp_a_buf, &temp_b_buf);
        let bind_group_ba = make_bg(&f_b_buf, &f_a_buf, &temp_a_buf, &temp_b_buf);
        let bind_group_th_ab = make_bg(&f_a_buf, &f_b_buf, &temp_a_buf, &temp_b_buf);
        let bind_group_th_ba = make_bg(&f_a_buf, &f_b_buf, &temp_b_buf, &temp_a_buf);

        let velocity = macro_init.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let liquid_alpha = grid.initial_alpha.clone();
        let species_ppm = vec![scaling.species_ambient_ppm; total];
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
                temperature_c: temp_init,
                eddy_viscosity: vec![0.0; total],
                air_age_s: vec![0.0; total],
                liquid_alpha,
                species_ppm,
                aero_force_n: [0.0; 3],
                sim_time_s: 0.0,
            },
            grid,
            scaling,
            lbm_pipeline,
            snapshot_temp_pipeline,
            thermal_red_pipeline,
            thermal_black_pipeline,
            bind_group_ab,
            bind_group_ba,
            bind_group_th_ab,
            bind_group_th_ba,
            f_a_buf,
            f_b_buf,
            macro_vel_p_buf,
            temp_a_buf,
            temp_b_buf,
            temp_prev_buf,
            nut_buf,
            fan_swirl_alpha_buf,
            fan_swirl_alpha_host,
            f_parity: false,
            t_parity: false,
            step_count: 0,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Uploads full 3D checkpoint fields and equilibrium LBM populations back to GPU buffers.
    pub fn restore_state(&mut self, fields: MacroFields, step_count: u64) {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        if fields.dims != self.grid.dims || fields.temperature_c.len() != total {
            return;
        }
        let inv_vs = 1.0 / self.scaling.vel_scale;
        let inv_rho_cs2 =
            3.0 / (self.scaling.rho_phys * self.scaling.vel_scale * self.scaling.vel_scale);
        let mut f_buf = vec![0.0f32; total * Q];
        let mut macro_buf = vec![[0.0f32; 4]; total];
        for i in 0..total {
            let v = fields.velocity[i];
            macro_buf[i] = [v[0], v[1], v[2], fields.pressure_pa[i]];
            let u_lb = [
                (v[0] * inv_vs).clamp(-0.18, 0.18),
                (v[1] * inv_vs).clamp(-0.18, 0.18),
                (v[2] * inv_vs).clamp(-0.18, 0.18),
            ];
            let rho_lb = (1.0 + fields.pressure_pa[i] * inv_rho_cs2).clamp(0.85, 1.15);
            for k in 0..Q {
                f_buf[i * Q + k] = feq(k, rho_lb, u_lb);
            }
            self.fan_swirl_alpha_host[i][3] = fields.liquid_alpha[i];
        }
        self.queue
            .write_buffer(&self.f_a_buf, 0, bytemuck::cast_slice(&f_buf));
        self.queue
            .write_buffer(&self.f_b_buf, 0, bytemuck::cast_slice(&f_buf));
        self.queue
            .write_buffer(&self.macro_vel_p_buf, 0, bytemuck::cast_slice(&macro_buf));
        self.queue
            .write_buffer(&self.temp_a_buf, 0, bytemuck::cast_slice(&fields.temperature_c));
        self.queue
            .write_buffer(&self.temp_b_buf, 0, bytemuck::cast_slice(&fields.temperature_c));
        self.queue.write_buffer(
            &self.temp_prev_buf,
            0,
            bytemuck::cast_slice(&fields.temperature_c),
        );
        self.queue
            .write_buffer(&self.nut_buf, 0, bytemuck::cast_slice(&fields.eddy_viscosity));
        self.queue.write_buffer(
            &self.fan_swirl_alpha_buf,
            0,
            bytemuck::cast_slice(&self.fan_swirl_alpha_host),
        );
        self.f_parity = false;
        self.t_parity = false;
        self.fields = fields;
        self.step_count = step_count;
    }

    pub fn step_n(&mut self, n_steps: usize, thermal_substeps: usize) -> (f32, f32) {
        let total_steps = n_steps.max(1);
        let chunk = if self.scaling.multiphase_vof {
            2
        } else {
            total_steps
        };
        let mut remaining = total_steps;
        let mut last_res = (0.0f32, 0.0f32);
        while remaining > 0 {
            let batch = remaining.min(chunk);
            last_res = self.dispatch_batch(batch, thermal_substeps);
            remaining -= batch;
        }
        last_res
    }

    fn dispatch_batch(&mut self, n_steps: usize, thermal_substeps: usize) -> (f32, f32) {
        let [nx, ny, nz] = self.grid.dims;
        let wx = (nx as u32).div_ceil(4);
        let wy = (ny as u32).div_ceil(4);
        let wz = (nz as u32).div_ceil(4);
        // Each Red+Black pair performs 2 passes, returning temperature to `temp_a_buf` cleanly!
        let t_iters = if self.scaling.transient_thermal {
            thermal_substeps.max(28)
        } else {
            thermal_substeps.max(2)
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kflow step_n"),
            });

        for _ in 0..n_steps.max(1) {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("lbm_step"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.lbm_pipeline);
                let bg = if self.f_parity {
                    &self.bind_group_ba
                } else {
                    &self.bind_group_ab
                };
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(wx, wy, wz);
            }
            self.f_parity = !self.f_parity;

            if self.scaling.transient_thermal {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("snapshot_temp_prev"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.snapshot_temp_pipeline);
                let bg = if self.t_parity {
                    &self.bind_group_th_ba
                } else {
                    &self.bind_group_th_ab
                };
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(wx, wy, wz);
            }

            for _ in 0..t_iters {
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("thermal_step_red"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.thermal_red_pipeline);
                    let bg = if self.t_parity {
                        &self.bind_group_th_ba
                    } else {
                        &self.bind_group_th_ab
                    };
                    cpass.set_bind_group(0, bg, &[]);
                    cpass.dispatch_workgroups(wx, wy, wz);
                }
                self.t_parity = !self.t_parity;

                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("thermal_step_black"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.thermal_black_pipeline);
                    let bg = if self.t_parity {
                        &self.bind_group_th_ba
                    } else {
                        &self.bind_group_th_ab
                    };
                    cpass.set_bind_group(0, bg, &[]);
                    cpass.dispatch_workgroups(wx, wy, wz);
                }
                self.t_parity = !self.t_parity;
            }
            self.fields.sim_time_s += if self.scaling.transient_thermal {
                self.scaling.thermal_dt_s
            } else {
                self.scaling.dt
            };
            self.step_count += 1;
        }

        self.queue.submit(Some(encoder.finish()));
        self.sync_fields_from_gpu(n_steps)
    }

    fn sync_fields_from_gpu(&mut self, batch_steps: usize) -> (f32, f32) {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        let vec4_bytes = (total * std::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = (total * std::mem::size_of::<f32>()) as u64;

        let stage_vel = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_vel"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_temp = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_temp"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_nut = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_nut"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let src_temp = if self.t_parity {
            &self.temp_b_buf
        } else {
            &self.temp_a_buf
        };

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kflow readback"),
            });
        enc.copy_buffer_to_buffer(&self.macro_vel_p_buf, 0, &stage_vel, 0, vec4_bytes);
        enc.copy_buffer_to_buffer(src_temp, 0, &stage_temp, 0, f32_bytes);
        enc.copy_buffer_to_buffer(&self.nut_buf, 0, &stage_nut, 0, f32_bytes);
        self.queue.submit(Some(enc.finish()));

        let s_vel = stage_vel.slice(..);
        let s_tmp = stage_temp.slice(..);
        let s_nut = stage_nut.slice(..);
        s_vel.map_async(wgpu::MapMode::Read, |_| {});
        s_tmp.map_async(wgpu::MapMode::Read, |_| {});
        s_nut.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mut dv2 = 0.0f64;
        let mut v2 = 0.0f64;
        {
            let data = s_vel.get_mapped_range();
            let arr: &[[f32; 4]] = bytemuck::cast_slice(&data);
            for (i, &[vx, vy, vz, p]) in arr.iter().enumerate() {
                let old = self.fields.velocity[i];
                dv2 += ((vx - old[0]).powi(2) + (vy - old[1]).powi(2) + (vz - old[2]).powi(2))
                    as f64;
                v2 += (vx * vx + vy * vy + vz * vz) as f64;
                self.fields.velocity[i] = [vx, vy, vz];
                self.fields.pressure_pa[i] = p;
            }
        }
        let mut max_dt = 0.0f32;
        {
            let data = s_tmp.get_mapped_range();
            let arr: &[f32] = bytemuck::cast_slice(&data);
            for (i, &t) in arr.iter().enumerate() {
                max_dt = max_dt.max((t - self.fields.temperature_c[i]).abs());
                self.fields.temperature_c[i] = t;
            }
        }
        {
            let data = s_nut.get_mapped_range();
            let arr: &[f32] = bytemuck::cast_slice(&data);
            self.fields.eddy_viscosity.copy_from_slice(arr);
        }

        // Advance coupled VOF free-surface and push updated `alpha` back to GPU
        if self.scaling.multiphase_vof {
            for _ in 0..batch_steps.max(1) {
                step_vof_field(&self.grid, &self.scaling, &mut self.fields, 2);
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
                (2 * batch_steps).clamp(2, 16),
            );
        }

        // Compute surface pressure + shear drag estimate on interior CAD parts
        self.fields.aero_force_n = estimate_surface_pressure_force(&self.grid, &self.fields);
        update_air_age_from_velocity(&self.grid, &self.scaling, &mut self.fields, 3);

        let vel_res = if v2 > 1e-18 {
            (dv2 / v2).sqrt() as f32
        } else {
            0.0
        };
        (vel_res, max_dt)
    }
}

fn estimate_surface_pressure_force(grid: &VoxelGrid, fields: &MacroFields) -> [f32; 3] {
    let [nx, ny, nz] = grid.dims;
    let area = grid.dx * grid.dx;
    let mut force = [0.0f64; 3];
    for iz in 1..nz.saturating_sub(1) {
        for iy in 1..ny.saturating_sub(1) {
            for ix in 1..nx.saturating_sub(1) {
                let idx = grid.idx(ix, iy, iz);
                if grid.cell_type[idx] != CELL_SOLID || grid.part_index[idx] == u16::MAX {
                    continue;
                }
                let faces: [(i32, i32, i32, usize, f64); 6] = [
                    (-1, 0, 0, 0, 1.0), // fluid on -X pushes solid toward +X
                    (1, 0, 0, 0, -1.0),
                    (0, -1, 0, 1, 1.0),
                    (0, 1, 0, 1, -1.0),
                    (0, 0, -1, 2, 1.0),
                    (0, 0, 1, 2, -1.0),
                ];
                for (ox, oy, oz, axis, push_sign) in faces {
                    let nb = grid.idx(
                        (ix as i32 + ox) as usize,
                        (iy as i32 + oy) as usize,
                        (iz as i32 + oz) as usize,
                    );
                    if grid.cell_type[nb] != CELL_SOLID {
                        force[axis] += (fields.pressure_pa[nb] as f64) * (area as f64) * push_sign;
                    }
                }
            }
        }
    }
    // Scale by 1.15 to account for viscous skin friction alongside static pressure drag
    [
        (force[0] * 1.15) as f32,
        (force[1] * 1.15) as f32,
        (force[2] * 1.15) as f32,
    ]
}

fn update_air_age_from_velocity(
    grid: &VoxelGrid,
    scaling: &LatticeScaling,
    fields: &mut MacroFields,
    sweeps: usize,
) {
    let [nx, ny, nz] = grid.dims;
    let slice = nx * ny;
    let dx = scaling.dx;
    let area = dx * dx;
    let vol = dx * dx * dx;
    let nu0 = scaling.nu_phys;
    let mut next = fields.air_age_s.clone();

    for _ in 0..sweeps {
        for idx in 0..(nx * ny * nz) {
            let ct = grid.cell_type[idx];
            if ct == CELL_SOLID || ct == CELL_INLET {
                next[idx] = 0.0;
                continue;
            }
            let iz = idx / slice;
            let rem = idx - iz * slice;
            let iy = rem / nx;
            let ix = rem - iy * nx;
            let d_p = nu0 + fields.eddy_viscosity[idx] / 0.7;
            let neighbors: [(i32, i32, i32, usize, f32); 6] = [
                (-1, 0, 0, 0, -1.0),
                (1, 0, 0, 0, 1.0),
                (0, -1, 0, 1, -1.0),
                (0, 1, 0, 1, 1.0),
                (0, 0, -1, 2, -1.0),
                (0, 0, 1, 2, 1.0),
            ];
            let mut sum_a = 0.0f32;
            let mut sum_at = 0.0f32;
            let mut net_f = 0.0f32;
            for (ox, oy, oz, axis, sign) in neighbors {
                let (nxi, nyi, nzi) = (ix as i32 + ox, iy as i32 + oy, iz as i32 + oz);
                if nxi < 0
                    || nxi >= nx as i32
                    || nyi < 0
                    || nyi >= ny as i32
                    || nzi < 0
                    || nzi >= nz as i32
                {
                    continue;
                }
                let nb = (nzi as usize * ny + nyi as usize) * nx + nxi as usize;
                if grid.cell_type[nb] == CELL_SOLID {
                    continue;
                }
                let d_face = 0.5 * (d_p + nu0 + fields.eddy_viscosity[nb] / 0.7) * area / dx;
                let f_face = 0.5 * (fields.velocity[idx][axis] + fields.velocity[nb][axis]) * sign * area;
                let pe = if d_face > 1e-15 {
                    (f_face / d_face).abs()
                } else {
                    1e6
                };
                let w = if pe < 10.0 {
                    (1.0 - 0.1 * pe).powi(5)
                } else {
                    0.0
                };
                let a_nb = d_face * w + (-f_face).max(0.0);
                sum_a += a_nb;
                sum_at += a_nb * fields.air_age_s[nb];
                net_f += f_face;
            }
            let a_p = sum_a + net_f.max(0.0);
            next[idx] = if a_p > 1e-15 {
                0.2 * fields.air_age_s[idx]
                    + 0.8
                        * ((sum_at + net_f.max(0.0) * fields.air_age_s[idx] + vol) / a_p)
                            .clamp(0.0, 7200.0)
            } else {
                fields.air_age_s[idx]
            };
        }
        std::mem::swap(&mut fields.air_age_s, &mut next);
    }
}
