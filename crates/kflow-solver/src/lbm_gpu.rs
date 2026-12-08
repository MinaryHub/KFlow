//! GPU (`wgpu` WGSL Compute) Pure 3D Lattice Boltzmann Fluid Dynamics Accelerator.
//!
//! Shares an existing `wgpu::Device` & `wgpu::Queue` (from the interactive viewport) or
//! initializes a headless GPU adapter on demand for CLI/batch runs.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use kflow_model::{FaceBoundary, Project};
use wgpu::util::DeviceExt;

use crate::lbm_cpu::{
    feq, inlet_ramp_factor, step_species_field, step_vof_field, LatticeScaling, MacroFields,
    INLET_RAMP_STEPS, Q,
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
    vof_liquid_density: f32,
    vof_surface_tension: f32,

    gx: f32,
    gy: f32,
    gz: f32,
    flags: u32,

    inlet_ramp: f32,
    nu_phys: f32,
    wall_func_on: f32,
    _pad: f32,
}

pub struct GpuSolver {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    pub grid: VoxelGrid,
    pub scaling: LatticeScaling,
    wale_pipeline: wgpu::ComputePipeline,
    lbm_pipeline: wgpu::ComputePipeline,
    bind_group_ab: wgpu::BindGroup,
    bind_group_ba: wgpu::BindGroup,
    params_buf: wgpu::Buffer,
    gpu_params: GpuParams,
    f_a_buf: wgpu::Buffer,
    f_b_buf: wgpu::Buffer,
    macro_vel_p_buf: wgpu::Buffer,
    nut_buf: wgpu::Buffer,
    fan_swirl_alpha_buf: wgpu::Buffer,
    fan_swirl_alpha_host: Vec<[f32; 4]>,
    f_parity: bool,
    pending_gpu_steps: usize,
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

        let flags = u32::from(scaling.multiphase_vof) | (u32::from(scaling.wale_les) << 1);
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
            _pad: 0.0,
        };

        let mut cell_info = vec![0u32; total];
        let mut cell_props = vec![[0.0f32; 4]; total];
        let mut presc_vel = vec![[0.0f32; 4]; total];
        let mut fan_swirl_alpha_host = vec![[0.0f32; 4]; total];
        let mut f_init = vec![0.0f32; total * Q];
        let mut macro_init = vec![[0.0f32; 4]; total];
        let inv_vs = 1.0 / scaling.vel_scale;

        for i in 0..total {
            let ct = grid.cell_type[i];
            let sdf_dx = grid.solid_sdf_dx[i];
            cell_info[i] = u32::from(ct) | (u32::from(grid.part_index[i]) << 16);
            if ct == CELL_FAN_DISK {
                cell_props[i] = [grid.fan_pq[i][1], grid.fan_pq[i][0], sdf_dx, 0.0];
            } else {
                cell_props[i] = [grid.porous_loss[i], 0.0, sdf_dx, 0.0];
            }
            let pv_xyz = if ct == CELL_INLET || ct == CELL_FAN_DISK {
                grid.prescribed_vel[i]
            } else {
                [0.0; 3]
            };
            presc_vel[i] = [pv_xyz[0], pv_xyz[1], pv_xyz[2], 0.0];
            let sw = grid.fan_swirl_vel[i];
            fan_swirl_alpha_host[i] = [sw[0], sw[1], sw[2], grid.initial_alpha[i]];

            let vp = if ct == CELL_INLET {
                let raw = grid.prescribed_vel[i];
                [raw[0] * ramp0, raw[1] * ramp0, raw[2] * ramp0]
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kflow lbm_fluid shader"),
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
                entry_s_rw(7),
                entry_s_ro(8),
            ],
        });

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kflow compute pl"),
            bind_group_layouts: &[Some(&bgl)],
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

        let make_bg = |f_in: &wgpu::Buffer, f_out: &wgpu::Buffer| {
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
                        resource: nut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: fan_swirl_alpha_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let bind_group_ab = make_bg(&f_a_buf, &f_b_buf);
        let bind_group_ba = make_bg(&f_b_buf, &f_a_buf);

        let velocity: Vec<[f32; 3]> = macro_init.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let mean_velocity = velocity.clone();
        let liquid_alpha = grid.initial_alpha.clone();
        let species_ppm = vec![scaling.species_ambient_ppm; total];
        let temperature_c = vec![scaling.ambient_temp_c; total];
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
            wale_pipeline,
            lbm_pipeline,
            bind_group_ab,
            bind_group_ba,
            params_buf,
            gpu_params,
            f_a_buf,
            f_b_buf,
            macro_vel_p_buf,
            nut_buf,
            fan_swirl_alpha_buf,
            fan_swirl_alpha_host,
            f_parity: false,
            pending_gpu_steps: 0,
            step_count: 0,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Uploads full 3D checkpoint fields and equilibrium LBM populations back to GPU buffers.
    pub fn restore_state(&mut self, mut fields: MacroFields, step_count: u64) {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        if fields.dims != self.grid.dims || fields.velocity.len() != total {
            return;
        }
        if fields.temperature_c.len() != total {
            fields.temperature_c = vec![self.scaling.ambient_temp_c; total];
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
            .write_buffer(&self.nut_buf, 0, bytemuck::cast_slice(&fields.eddy_viscosity));
        self.queue.write_buffer(
            &self.fan_swirl_alpha_buf,
            0,
            bytemuck::cast_slice(&self.fan_swirl_alpha_host),
        );
        self.gpu_params.inlet_ramp = inlet_ramp_factor(step_count);
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.gpu_params));
        self.f_parity = false;
        self.pending_gpu_steps = 0;
        self.fields = fields;
        self.step_count = step_count;
    }

    pub fn step_n(&mut self, n_steps: usize) -> f32 {
        self.step_n_throttled(n_steps, true).unwrap_or(0.0)
    }

    /// Executes `n_steps` on GPU; when `readback == false` (and VOF is off), skips CPU `map_async`
    /// stall so interactive rendering stays smooth while the solver runs GPU-resident.
    pub fn step_n_throttled(&mut self, n_steps: usize, readback: bool) -> Option<f32> {
        let total_steps = n_steps.max(1);
        let force_sync = self.scaling.multiphase_vof;
        let chunk = if force_sync { 2 } else { total_steps };
        let mut remaining = total_steps;
        let mut last_res = None;

        while remaining > 0 {
            let batch = if self.step_count < INLET_RAMP_STEPS {
                1
            } else {
                remaining.min(chunk)
            };
            let target_ramp = inlet_ramp_factor(self.step_count);
            if (self.gpu_params.inlet_ramp - target_ramp).abs() > 1e-6 {
                self.gpu_params.inlet_ramp = target_ramp;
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
            self.f_parity = !self.f_parity;
            self.fields.sim_time_s += self.scaling.dt;
            self.step_count += 1;
        }

        self.queue.submit(Some(encoder.finish()));
    }

    fn sync_fields_from_gpu(&mut self, batch_steps: usize) -> f32 {
        let total = self.grid.dims[0] * self.grid.dims[1] * self.grid.dims[2];
        let vec4_bytes = (total * std::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = (total * std::mem::size_of::<f32>()) as u64;

        let stage_vel = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_vel"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_nut = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_nut"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kflow readback"),
            });
        enc.copy_buffer_to_buffer(&self.macro_vel_p_buf, 0, &stage_vel, 0, vec4_bytes);
        enc.copy_buffer_to_buffer(&self.nut_buf, 0, &stage_nut, 0, f32_bytes);
        self.queue.submit(Some(enc.finish()));

        let s_vel = stage_vel.slice(..);
        let s_nut = stage_nut.slice(..);
        s_vel.map_async(wgpu::MapMode::Read, |_| {});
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
        {
            let data = s_nut.get_mapped_range();
            let arr: &[f32] = bytemuck::cast_slice(&data);
            self.fields.eddy_viscosity.copy_from_slice(arr);
        }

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

        self.fields.aero_force_n = estimate_surface_pressure_force(&self.grid, &self.fields);
        update_air_age_from_velocity(&self.grid, &self.scaling, &mut self.fields, 3);

        if v2 > 1e-18 {
            (dv2 / v2).sqrt() as f32
        } else {
            0.0
        }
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
                    (-1, 0, 0, 0, 1.0),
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
                let f_face =
                    0.5 * (fields.velocity[idx][axis] + fields.velocity[nb][axis]) * sign * area;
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
