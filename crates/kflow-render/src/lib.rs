//! 3D Scientific & CAD Viewport Renderer (`wgpu` 29) for KFlow.
//!
//! Renders:
//! - CAD / Kreate 3D parts (opaque, ghosted X-ray, or colored live by CHT surface temperature!)
//! - Domain bounding box, floor grid, and inlet/outlet direction glyphs
//! - X / Y / Z cross-section colormap slice plane with iso-contour lines
//! - 3D lit streamline tubes & animated Lagrangian tracer particles
//! - Semi-transparent thermal / vortex iso-surfaces
//! - Offscreen headless PNG export (for `kflow-mcp` `capture_viewport` & CLI verification)

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use image::{ImageBuffer, Rgba};
use kflow_model::{FaceBoundary, PartShape, Project};
use kflow_solver::{
    compute_scalar_field, extract_isosurface_mesh, streamlines_to_tube_mesh, trace_streamlines,
    ColormapKind, ColoredMesh, FieldKind, MacroFields, VoxelGrid, CELL_SOLID,
};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SliceAxis {
    X,
    #[default]
    Y,
    Z,
}

impl SliceAxis {
    pub fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PartShadeMode {
    /// Colors conducting/heating solids directly by their CHT temperature!
    #[default]
    ThermalSurface,
    /// Displays CAD material colors cleanly
    MaterialSolid,
    /// Translucent X-ray parts so internal flow & streamlines shine through
    TranslucentXray,
}

fn default_true() -> bool {
    true
}

fn default_scale_max() -> f32 {
    100.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewportSettings {
    pub field: FieldKind,
    pub colormap: ColormapKind,
    pub show_slice: bool,
    pub slice_axis: SliceAxis,
    /// Normalized slice position `[0.0 .. 1.0]` along `slice_axis`
    pub slice_pos: f32,
    pub show_streamlines: bool,
    pub streamline_count: usize,
    pub show_particles: bool,
    pub show_isosurface: bool,
    /// Normalized threshold `[0.0 .. 1.0]` between `field_min` and `field_max`
    pub iso_level_norm: f32,
    pub part_mode: PartShadeMode,
    pub show_domain_box: bool,
    #[serde(default = "default_true")]
    pub show_probes: bool,
    #[serde(default)]
    pub active_probe: Option<[f32; 3]>,
    #[serde(default)]
    pub scale_lock: bool,
    #[serde(default)]
    pub scale_min: f32,
    #[serde(default = "default_scale_max")]
    pub scale_max: f32,
    pub dark_background: bool,
    pub selected_part_id: Option<u64>,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            field: FieldKind::Temperature,
            colormap: ColormapKind::Thermal,
            show_slice: true,
            slice_axis: SliceAxis::Y,
            slice_pos: 0.5,
            show_streamlines: true,
            streamline_count: 34,
            show_particles: true,
            show_isosurface: false,
            iso_level_norm: 0.55,
            part_mode: PartShadeMode::ThermalSurface,
            show_domain_box: true,
            show_probes: true,
            active_probe: None,
            scale_lock: false,
            scale_min: 20.0,
            scale_max: 100.0,
            dark_background: true,
            selected_part_id: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrbitCamera {
    pub target: [f32; 3],
    pub distance: f32,
    /// Azimuth in radians around +Z
    pub yaw: f32,
    /// Elevation in radians above XY plane
    pub pitch: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: [0.03, 0.0, 0.025],
            distance: 0.24,
            yaw: -0.82,
            pitch: 0.52,
            fov_y_rad: 42.0f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn fit_bounds(&mut self, min: [f32; 3], max: [f32; 3]) {
        self.target = [
            0.5 * (min[0] + max[0]),
            0.5 * (min[1] + max[1]),
            0.5 * (min[2] + max[2]),
        ];
        let diag = ((max[0] - min[0]).powi(2)
            + (max[1] - min[1]).powi(2)
            + (max[2] - min[2]).powi(2))
        .sqrt()
        .max(0.02);
        self.distance = diag * 1.42;
    }

    pub fn set_standard_view(&mut self, preset: &str) {
        match preset {
            "front" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.04;
            }
            "right" => {
                self.yaw = 0.0;
                self.pitch = 0.04;
            }
            "top" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 1.48;
            }
            _ => {
                self.yaw = -0.82;
                self.pitch = 0.52;
            }
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.cos(),
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
        );
        Vec3::from_array(self.target) + offset
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye();
        let target = Vec3::from_array(self.target);
        let view = Mat4::look_at_rh(eye, target, Vec3::Z);
        let near = (self.distance * 0.01).max(1e-4);
        let far = (self.distance * 25.0).max(10.0);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), near, far);
        proj * view
    }

    pub fn orbit(&mut self, dx_px: f32, dy_px: f32) {
        self.yaw -= dx_px * 0.0075;
        self.pitch = (self.pitch + dy_px * 0.0075).clamp(-1.50, 1.50);
    }

    pub fn pan(&mut self, dx_px: f32, dy_px: f32) {
        let eye = self.eye();
        let fwd = (Vec3::from_array(self.target) - eye).normalize_or_zero();
        let right = fwd.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        let scale = self.distance * 0.0014;
        let t = Vec3::from_array(self.target) - right * (dx_px * scale) + up * (dy_px * scale);
        self.target = t.to_array();
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(0.005, 500.0);
    }

    /// Ray-AABB picking against visible `Project::parts` from normalized screen coords `uv` in `[0..1]²`.
    pub fn pick_part(&self, uv: [f32; 2], aspect: f32, project: &Project) -> Option<u64> {
        let inv_vp = self.view_proj(aspect).inverse();
        let ndc_x = uv[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - uv[1] * 2.0;
        let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let orig = near_h.truncate() / near_h.w;
        let dir = ((far_h.truncate() / far_h.w) - orig).normalize_or_zero();

        let mut best: Option<(f32, u64)> = None;
        for part in project.parts.iter().filter(|p| p.visible) {
            let (lo, hi) = part.shape.bounds();
            if let Some(t) = ray_aabb(orig, dir, Vec3::from_array(lo), Vec3::from_array(hi)) {
                if best.is_none_or(|(bt, _)| t < bt) {
                    best = Some((t, part.id));
                }
            }
        }
        best.map(|(_, id)| id)
    }

    /// Intersects the viewport click ray with the active X/Y/Z cross-section slice plane for Click-to-Probe.
    pub fn pick_slice_point(
        &self,
        uv: [f32; 2],
        aspect: f32,
        project: &Project,
        settings: &ViewportSettings,
    ) -> Option<[f32; 3]> {
        let inv_vp = self.view_proj(aspect).inverse();
        let ndc_x = uv[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - uv[1] * 2.0;
        let near_h = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let orig = near_h.truncate() / near_h.w;
        let dir = ((far_h.truncate() / far_h.w) - orig).normalize_or_zero();

        let ax = settings.slice_axis.index();
        if dir[ax].abs() < 1e-6 {
            return None;
        }
        let lo = project.domain.min;
        let hi = project.domain.max;
        let plane_coord = lo[ax] + settings.slice_pos.clamp(0.0, 1.0) * (hi[ax] - lo[ax]);
        let t = (plane_coord - orig[ax]) / dir[ax];
        if t <= 0.0 {
            return None;
        }
        let hit = orig + dir * t;
        let size = project.domain.size();
        for k in 0..3 {
            let margin = size[k] * 0.05;
            if hit[k] < lo[k] - margin || hit[k] > hi[k] + margin {
                return None;
            }
        }
        Some([
            hit.x.clamp(lo[0], hi[0]),
            hit.y.clamp(lo[1], hi[1]),
            hit.z.clamp(lo[2], hi[2]),
        ])
    }

    /// Projects a 3D world point onto normalized viewport screen coordinates `uv` in `[0..1]²`.
    /// Returns `None` if the point lies behind the camera or outside the clip frustum.
    pub fn project_to_uv(&self, world: [f32; 3], aspect: f32) -> Option<[f32; 2]> {
        let clip = self.view_proj(aspect) * Vec4::new(world[0], world[1], world[2], 1.0);
        if clip.w <= 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < 0.0 || ndc.z > 1.0 || ndc.x.abs() > 1.05 || ndc.y.abs() > 1.05 {
            return None;
        }
        Some([0.5 * (ndc.x + 1.0), 0.5 * (1.0 - ndc.y)])
    }
}

fn ray_aabb(orig: Vec3, dir: Vec3, lo: Vec3, hi: Vec3) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for k in 0..3 {
        if dir[k].abs() < 1e-8 {
            if orig[k] < lo[k] || orig[k] > hi[k] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[k];
            let mut t1 = (lo[k] - orig[k]) * inv;
            let mut t2 = (hi[k] - orig[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    light_dir: [f32; 4],
    bg_top: [f32; 4],
    bg_bottom: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    uv: [f32; 2],
    mode: u32,
}

static NEXT_GEOM_GEN: AtomicU64 = AtomicU64::new(1);

pub struct SceneGeometryBuffers {
    pub generation: u64,
    opaque_verts: Vec<GpuVertex>,
    opaque_indices: Vec<u32>,
    alpha_verts: Vec<GpuVertex>,
    alpha_indices: Vec<u32>,
    line_verts: Vec<GpuVertex>,
    pub field_min: f32,
    pub field_max: f32,
    pub streamline_mesh: ColoredMesh,
}

pub fn build_scene_geometry(
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    settings: &ViewportSettings,
    anim_phase: f32,
) -> SceneGeometryBuffers {
    let nu_phys = project.domain.fluid().kinematic_viscosity;
    let (scalar, auto_f_min, auto_f_max) =
        compute_scalar_field(settings.field, grid, fields, nu_phys);
    let (_, auto_t_min, auto_t_max) =
        compute_scalar_field(FieldKind::Temperature, grid, fields, nu_phys);
    let (f_min, f_max) = if settings.scale_lock && settings.scale_max > settings.scale_min + 1e-4 {
        (settings.scale_min, settings.scale_max)
    } else {
        (auto_f_min, auto_f_max)
    };
    let (t_min, t_max) = if settings.scale_lock
        && settings.field == FieldKind::Temperature
        && settings.scale_max > settings.scale_min + 1e-4
    {
        (settings.scale_min, settings.scale_max)
    } else {
        (auto_t_min, auto_t_max)
    };
    let f_span = (f_max - f_min).abs().max(1e-6);
    let t_span = (t_max - t_min).abs().max(1e-6);

    let mut opaque_verts = Vec::new();
    let mut opaque_indices = Vec::new();
    let mut alpha_verts = Vec::new();
    let mut alpha_indices = Vec::new();
    let mut line_verts = Vec::new();

    // 1. CAD / Scene Parts
    for part in project.parts.iter().filter(|p| p.visible) {
        let selected = settings.selected_part_id == Some(part.id);

        // When VOF is active, render `LiquidRegion` only as an initial-state outline; the live 3D water surface is rendered dynamically below.
        if matches!(
            part.role,
            kflow_model::PartRole::LiquidRegion { .. } | kflow_model::PartRole::SpeciesSource { .. }
        ) {
            let (blo, bhi) = part.shape.bounds();
            let col = if selected {
                [0.98, 0.74, 0.18, 1.0]
            } else if matches!(part.role, kflow_model::PartRole::LiquidRegion { .. }) {
                [0.18, 0.62, 0.96, 0.45]
            } else {
                [0.54, 0.86, 0.36, 0.55]
            };
            push_box_wireframe(&mut line_verts, blo, bhi, col);
            continue;
        }

        let (pos_list, nrm_list, idx_list) = tessellate_part_shape(&part.shape);
        let translucent = settings.part_mode == PartShadeMode::TranslucentXray
            || !matches!(part.role, kflow_model::PartRole::Solid { .. });
        let alpha = if matches!(part.role, kflow_model::PartRole::AxialFan { .. }) {
            0.48
        } else if translucent {
            0.34
        } else {
            1.0
        };

        let target_v = if translucent {
            &mut alpha_verts
        } else {
            &mut opaque_verts
        };
        let target_i = if translucent {
            &mut alpha_indices
        } else {
            &mut opaque_indices
        };

        let base_idx = target_v.len() as u32;
        let base_rgb = part.display_color();

        for (p, n) in pos_list.iter().zip(nrm_list.iter()) {
            let rgb = if settings.part_mode == PartShadeMode::ThermalSurface
                && matches!(part.role, kflow_model::PartRole::Solid { .. })
            {
                let ix = (((p[0] - grid.origin[0]) / grid.dx - 0.5).round() as isize)
                    .clamp(0, grid.dims[0] as isize - 1) as usize;
                let iy = (((p[1] - grid.origin[1]) / grid.dx - 0.5).round() as isize)
                    .clamp(0, grid.dims[1] as isize - 1) as usize;
                let iz = (((p[2] - grid.origin[2]) / grid.dx - 0.5).round() as isize)
                    .clamp(0, grid.dims[2] as isize - 1) as usize;
                let temp = fields.temperature_c[grid.idx(ix, iy, iz)];
                let nt = ((temp - t_min) / t_span).clamp(0.0, 1.0);
                let c = ColormapKind::Thermal.sample(nt);
                // Subtle blend with metallic CAD tint so part geometry remains crisp
                [
                    0.78 * c[0] + 0.22 * base_rgb[0],
                    0.78 * c[1] + 0.22 * base_rgb[1],
                    0.78 * c[2] + 0.22 * base_rgb[2],
                ]
            } else {
                base_rgb
            };

            let final_rgb = if selected {
                [
                    (rgb[0] * 0.75 + 0.25).min(1.0),
                    (rgb[1] * 0.75 + 0.19).min(1.0),
                    (rgb[2] * 0.75 + 0.04).min(1.0),
                ]
            } else {
                rgb
            };

            target_v.push(GpuVertex {
                pos: *p,
                normal: *n,
                color: [final_rgb[0], final_rgb[1], final_rgb[2], alpha],
                uv: [0.0, 0.0],
                mode: 0,
            });
        }
        for &i in &idx_list {
            target_i.push(base_idx + i);
        }

        if selected {
            let (blo, bhi) = part.shape.bounds();
            let pad = grid.dx * 0.25;
            push_box_wireframe(
                &mut line_verts,
                [blo[0] - pad, blo[1] - pad, blo[2] - pad],
                [bhi[0] + pad, bhi[1] + pad, bhi[2] + pad],
                [0.98, 0.74, 0.18, 1.0],
            );
        }
    }

    // 2. 3D Streamlines & Animated Flow Particles
    let mut streamline_mesh = ColoredMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
    };
    if settings.show_streamlines || settings.show_particles {
        let lines = trace_streamlines(grid, fields, settings.streamline_count.max(8));
        if settings.show_streamlines && !lines.is_empty() {
            let color_by_temp = settings.field == FieldKind::Temperature;
            let (s_min, s_max) = if color_by_temp {
                (t_min, t_max)
            } else {
                let (_, vmin, vmax) =
                    compute_scalar_field(FieldKind::VelocityMag, grid, fields, nu_phys);
                (vmin, vmax)
            };
            let radius = (grid.dx * 0.24).max(0.0006);
            streamline_mesh = streamlines_to_tube_mesh(
                &lines,
                radius,
                color_by_temp,
                s_min,
                s_max,
                settings.colormap,
            );
            append_colored_mesh(&mut opaque_verts, &mut opaque_indices, &streamline_mesh, 0);
        }

        if settings.show_particles && !lines.is_empty() {
            let p_rad = (grid.dx * 0.42).max(0.001);
            for (li, line) in lines.iter().enumerate() {
                if line.len() < 5 {
                    continue;
                }
                for seed_k in 0..3 {
                    let frac = (anim_phase + (li as f32) * 0.17 + (seed_k as f32) * 0.33).fract();
                    let pos_idx = ((frac * (line.len() - 1) as f32) as usize).min(line.len() - 1);
                    let pt = &line[pos_idx];
                    let next_pt = &line[(pos_idx + 1).min(line.len() - 1)];
                    let dir = (Vec3::from_array(next_pt.pos) - Vec3::from_array(pt.pos))
                        .normalize_or_zero();
                    push_arrow_diamond(
                        &mut opaque_verts,
                        &mut opaque_indices,
                        Vec3::from_array(pt.pos),
                        dir,
                        p_rad,
                        [0.98, 0.96, 0.88, 1.0],
                    );
                }
            }
        }
    }

    // 3. Cross-Section Colormap Slice Plane (rendered into alpha pass with contour mode = 2)
    if settings.show_slice {
        append_slice_plane(
            &mut alpha_verts,
            &mut alpha_indices,
            &mut line_verts,
            grid,
            &scalar,
            f_min,
            f_span,
            settings,
        );
    }

    // 4. Live Dynamic 3D VOF Free-Surface Water Iso-Mesh (always visible when multiphase_vof is on)
    if project.domain.multiphase_vof {
        let water_mesh = extract_isosurface_mesh(
            &fields.liquid_alpha,
            grid,
            0.5,
            [0.12, 0.54, 0.94, 0.72],
        );
        append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &water_mesh, 0);
    }

    // 5. Optional 3D Iso-Surface (e.g. thermal plume / vortex core / CO2 cloud)
    if settings.show_isosurface {
        let thresh = f_min + settings.iso_level_norm.clamp(0.05, 0.95) * f_span;
        let rgb = settings
            .colormap
            .sample(settings.iso_level_norm.clamp(0.0, 1.0));
        let iso_mesh =
            extract_isosurface_mesh(&scalar, grid, thresh, [rgb[0], rgb[1], rgb[2], 0.42]);
        append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &iso_mesh, 0);
    }

    // 5. Domain Box, Floor Grid & Coordinate Triad
    if settings.show_domain_box {
        let wire_col = if settings.dark_background {
            [0.42, 0.48, 0.56, 0.85]
        } else {
            [0.32, 0.36, 0.44, 0.85]
        };
        push_box_wireframe(
            &mut line_verts,
            project.domain.min,
            project.domain.max,
            wire_col,
        );
        push_floor_grid(
            &mut line_verts,
            project.domain.min,
            project.domain.max,
            settings.dark_background,
        );
        push_inlet_arrows(&mut line_verts, &project.domain);
    }

    // 6. 3D Virtual Thermocouple Monitor Probes & Click-to-Probe Reticle
    let pin_r = (grid.dx * 0.85).max(0.0018);
    let stem_h = (grid.dx * 3.0).max(0.0055);
    if settings.show_probes {
        let pin_col = [0.14, 0.92, 0.88, 1.0];
        let tip_col = [1.0, 0.82, 0.20, 1.0];
        for probe in &project.probes {
            let p = Vec3::from_array(probe.position);
            let head = p + Vec3::Z * stem_h;
            push_polyline(&mut line_verts, &[p.to_array(), head.to_array()], pin_col);
            push_polyline(
                &mut line_verts,
                &[
                    (p - Vec3::X * pin_r * 1.4).to_array(),
                    (p + Vec3::X * pin_r * 1.4).to_array(),
                ],
                tip_col,
            );
            push_polyline(
                &mut line_verts,
                &[
                    (p - Vec3::Y * pin_r * 1.4).to_array(),
                    (p + Vec3::Y * pin_r * 1.4).to_array(),
                ],
                tip_col,
            );
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                head,
                -Vec3::Z,
                pin_r * 0.95,
                pin_col,
            );
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                p,
                Vec3::Z,
                pin_r * 0.45,
                tip_col,
            );
        }
    }
    if let Some(ap) = settings.active_probe {
        let p = Vec3::from_array(ap);
        let ret_col = [1.0, 0.84, 0.14, 1.0];
        let arm = pin_r * 2.2;
        push_polyline(
            &mut line_verts,
            &[(p - Vec3::X * arm).to_array(), (p + Vec3::X * arm).to_array()],
            ret_col,
        );
        push_polyline(
            &mut line_verts,
            &[(p - Vec3::Y * arm).to_array(), (p + Vec3::Y * arm).to_array()],
            ret_col,
        );
        push_polyline(
            &mut line_verts,
            &[(p - Vec3::Z * arm).to_array(), (p + Vec3::Z * arm).to_array()],
            ret_col,
        );
        push_arrow_diamond(
            &mut opaque_verts,
            &mut opaque_indices,
            p,
            Vec3::Z,
            pin_r * 0.75,
            ret_col,
        );
    }

    SceneGeometryBuffers {
        generation: NEXT_GEOM_GEN.fetch_add(1, Ordering::Relaxed),
        opaque_verts,
        opaque_indices,
        alpha_verts,
        alpha_indices,
        line_verts,
        field_min: f_min,
        field_max: f_max,
        streamline_mesh,
    }
}

fn append_colored_mesh(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    mesh: &ColoredMesh,
    mode: u32,
) {
    let base = verts.len() as u32;
    for i in 0..mesh.positions.len() {
        verts.push(GpuVertex {
            pos: mesh.positions[i],
            normal: mesh.normals[i],
            color: mesh.colors[i],
            uv: [0.0, 0.0],
            mode,
        });
    }
    for &idx in &mesh.indices {
        indices.push(base + idx);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_slice_plane(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    lines: &mut Vec<GpuVertex>,
    grid: &VoxelGrid,
    scalar: &[f32],
    f_min: f32,
    f_span: f32,
    settings: &ViewportSettings,
) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let pos_norm = settings.slice_pos.clamp(0.0, 1.0);

    let cell_color = |idx: usize| -> ([f32; 4], f32) {
        if settings.field != FieldKind::Temperature && grid.cell_type[idx] == CELL_SOLID {
            return ([0.20, 0.23, 0.28, 0.35], 0.0);
        }
        let s = ((scalar[idx] - f_min) / f_span).clamp(0.0, 1.0);
        let rgb = settings.colormap.sample(s);
        ([rgb[0], rgb[1], rgb[2], 0.86], s)
    };

    match settings.slice_axis {
        SliceAxis::X => {
            let ix = ((pos_norm * (nx - 1) as f32).round() as usize).min(nx - 1);
            let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iz in 0..nz {
                for iy in 0..ny {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, s) = cell_color(idx);
                    let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
                    let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [1.0, 0.0, 0.0],
                        color: col,
                        uv: [s, 0.0],
                        mode: 2,
                    });
                }
            }
            for iz in 0..nz.saturating_sub(1) {
                for iy in 0..ny.saturating_sub(1) {
                    let i00 = base + (iz * ny + iy) as u32;
                    let i10 = i00 + 1;
                    let i01 = base + ((iz + 1) * ny + iy) as u32;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                }
            }
            let (y0, y1) = (grid.origin[1], grid.origin[1] + ny as f32 * dx);
            let (z0, z1) = (grid.origin[2], grid.origin[2] + nz as f32 * dx);
            push_polyline(
                lines,
                &[[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1], [x, y0, z0]],
                [0.24, 0.82, 0.78, 0.9],
            );
        }
        SliceAxis::Y => {
            let iy = ((pos_norm * (ny - 1) as f32).round() as usize).min(ny - 1);
            let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iz in 0..nz {
                for ix in 0..nx {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, s) = cell_color(idx);
                    let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
                    let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [0.0, 1.0, 0.0],
                        color: col,
                        uv: [s, 0.0],
                        mode: 2,
                    });
                }
            }
            for iz in 0..nz.saturating_sub(1) {
                for ix in 0..nx.saturating_sub(1) {
                    let i00 = base + (iz * nx + ix) as u32;
                    let i10 = i00 + 1;
                    let i01 = base + ((iz + 1) * nx + ix) as u32;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                }
            }
            let (x0, x1) = (grid.origin[0], grid.origin[0] + nx as f32 * dx);
            let (z0, z1) = (grid.origin[2], grid.origin[2] + nz as f32 * dx);
            push_polyline(
                lines,
                &[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1], [x0, y, z0]],
                [0.24, 0.82, 0.78, 0.9],
            );
        }
        SliceAxis::Z => {
            let iz = ((pos_norm * (nz - 1) as f32).round() as usize).min(nz - 1);
            let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, s) = cell_color(idx);
                    let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
                    let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [0.0, 0.0, 1.0],
                        color: col,
                        uv: [s, 0.0],
                        mode: 2,
                    });
                }
            }
            for iy in 0..ny.saturating_sub(1) {
                for ix in 0..nx.saturating_sub(1) {
                    let i00 = base + (iy * nx + ix) as u32;
                    let i10 = i00 + 1;
                    let i01 = base + ((iy + 1) * nx + ix) as u32;
                    let i11 = i01 + 1;
                    indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                }
            }
            let (x0, x1) = (grid.origin[0], grid.origin[0] + nx as f32 * dx);
            let (y0, y1) = (grid.origin[1], grid.origin[1] + ny as f32 * dx);
            push_polyline(
                lines,
                &[[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, y0, z]],
                [0.24, 0.82, 0.78, 0.9],
            );
        }
    }
}

fn push_arrow_diamond(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    dir: Vec3,
    r: f32,
    col: [f32; 4],
) {
    let fwd = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::X
    };
    let ref_up = if fwd.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
    let right = fwd.cross(ref_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    let tip = center + fwd * (r * 2.2);
    let tail = center - fwd * (r * 1.1);
    let p0 = center + right * r;
    let p1 = center + up * r;
    let p2 = center - right * r;
    let p3 = center - up * r;

    let base = verts.len() as u32;
    for (p, n) in [
        (tip, fwd),
        (p0, right),
        (p1, up),
        (p2, -right),
        (p3, -up),
        (tail, -fwd),
    ] {
        verts.push(GpuVertex {
            pos: p.to_array(),
            normal: n.to_array(),
            color: col,
            uv: [0.0, 0.0],
            mode: 0,
        });
    }
    let tris: &[[u32; 3]] = &[
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [5, 2, 1],
        [5, 3, 2],
        [5, 4, 3],
        [5, 1, 4],
    ];
    for t in tris {
        indices.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
    }
}

fn tessellate_part_shape(shape: &PartShape) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    match shape {
        PartShape::Box { min, max } => {
            let mut pos = Vec::with_capacity(24);
            let mut nrm = Vec::with_capacity(24);
            let mut idx = Vec::with_capacity(36);
            let (x0, y0, z0) = (min[0], min[1], min[2]);
            let (x1, y1, z1) = (max[0], max[1], max[2]);
            let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
                ([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1.0, 0.0, 0.0]),
                ([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]),
                ([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]),
                ([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], [0.0, 1.0, 0.0]),
                ([[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], [0.0, 0.0, -1.0]),
                ([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]),
            ];
            for (quad, n) in faces {
                let b = pos.len() as u32;
                pos.extend_from_slice(&quad);
                nrm.extend_from_slice(&[n; 4]);
                idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            }
            (pos, nrm, idx)
        }
        PartShape::Cylinder {
            center_a,
            center_b,
            radius,
        } => {
            const SEG: usize = 20;
            let a = Vec3::from_array(*center_a);
            let b = Vec3::from_array(*center_b);
            let axis = (b - a).normalize_or_zero();
            let up_ref = if axis.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
            let u = axis.cross(up_ref).normalize_or_zero();
            let v = u.cross(axis).normalize_or_zero();
            let mut pos = Vec::new();
            let mut nrm = Vec::new();
            let mut idx = Vec::new();
            for s in 0..SEG {
                let th0 = (s as f32) * std::f32::consts::TAU / (SEG as f32);
                let th1 = ((s + 1) as f32) * std::f32::consts::TAU / (SEG as f32);
                let n0 = u * th0.cos() + v * th0.sin();
                let n1 = u * th1.cos() + v * th1.sin();
                let base = pos.len() as u32;
                pos.extend_from_slice(&[
                    (a + n0 * *radius).to_array(),
                    (b + n0 * *radius).to_array(),
                    (b + n1 * *radius).to_array(),
                    (a + n1 * *radius).to_array(),
                ]);
                nrm.extend_from_slice(&[n0.to_array(), n0.to_array(), n1.to_array(), n1.to_array()]);
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

                // End caps
                let cap_b = pos.len() as u32;
                pos.extend_from_slice(&[
                    b.to_array(),
                    (b + n0 * *radius).to_array(),
                    (b + n1 * *radius).to_array(),
                ]);
                nrm.extend_from_slice(&[axis.to_array(); 3]);
                idx.extend_from_slice(&[cap_b, cap_b + 1, cap_b + 2]);
            }
            (pos, nrm, idx)
        }
        PartShape::Sphere { center, radius } => {
            const RINGS: usize = 12;
            const SECTS: usize = 20;
            let c = Vec3::from_array(*center);
            let mut pos = Vec::new();
            let mut nrm = Vec::new();
            let mut idx = Vec::new();
            for r in 0..=RINGS {
                let phi = std::f32::consts::PI * (r as f32) / (RINGS as f32);
                for s in 0..=SECTS {
                    let theta = std::f32::consts::TAU * (s as f32) / (SECTS as f32);
                    let n = Vec3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos());
                    pos.push((c + n * *radius).to_array());
                    nrm.push(n.to_array());
                }
            }
            let stride = (SECTS + 1) as u32;
            for r in 0..(RINGS as u32) {
                for s in 0..(SECTS as u32) {
                    let i0 = r * stride + s;
                    let i1 = i0 + stride;
                    idx.extend_from_slice(&[i0, i1, i1 + 1, i0, i1 + 1, i0 + 1]);
                }
            }
            (pos, nrm, idx)
        }
        PartShape::TriMesh {
            vertices, indices, ..
        } => {
            let mut nrm = vec![Vec3::ZERO; vertices.len()];
            let mut flat_idx = Vec::with_capacity(indices.len() * 3);
            for tri in indices {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                    continue;
                }
                let a = Vec3::from_array(vertices[i0]);
                let b = Vec3::from_array(vertices[i1]);
                let c = Vec3::from_array(vertices[i2]);
                let fnrm = (b - a).cross(c - a);
                nrm[i0] += fnrm;
                nrm[i1] += fnrm;
                nrm[i2] += fnrm;
                flat_idx.extend_from_slice(tri);
            }
            let normals = nrm
                .into_iter()
                .map(|n| n.normalize_or(Vec3::Z).to_array())
                .collect();
            (vertices.clone(), normals, flat_idx)
        }
    }
}

fn push_line(lines: &mut Vec<GpuVertex>, a: [f32; 3], b: [f32; 3], col: [f32; 4]) {
    lines.push(GpuVertex {
        pos: a,
        normal: [0.0, 0.0, 1.0],
        color: col,
        uv: [0.0, 0.0],
        mode: 1,
    });
    lines.push(GpuVertex {
        pos: b,
        normal: [0.0, 0.0, 1.0],
        color: col,
        uv: [0.0, 0.0],
        mode: 1,
    });
}

fn push_polyline(lines: &mut Vec<GpuVertex>, pts: &[[f32; 3]], col: [f32; 4]) {
    for w in pts.windows(2) {
        push_line(lines, w[0], w[1], col);
    }
}

fn push_box_wireframe(lines: &mut Vec<GpuVertex>, min: [f32; 3], max: [f32; 3], col: [f32; 4]) {
    let (x0, y0, z0) = (min[0], min[1], min[2]);
    let (x1, y1, z1) = (max[0], max[1], max[2]);
    let edges = [
        ([x0, y0, z0], [x1, y0, z0]),
        ([x1, y0, z0], [x1, y1, z0]),
        ([x1, y1, z0], [x0, y1, z0]),
        ([x0, y1, z0], [x0, y0, z0]),
        ([x0, y0, z1], [x1, y0, z1]),
        ([x1, y0, z1], [x1, y1, z1]),
        ([x1, y1, z1], [x0, y1, z1]),
        ([x0, y1, z1], [x0, y0, z1]),
        ([x0, y0, z0], [x0, y0, z1]),
        ([x1, y0, z0], [x1, y0, z1]),
        ([x1, y1, z0], [x1, y1, z1]),
        ([x0, y1, z0], [x0, y1, z1]),
    ];
    for (a, b) in edges {
        push_line(lines, a, b, col);
    }
}

fn push_floor_grid(lines: &mut Vec<GpuVertex>, min: [f32; 3], max: [f32; 3], dark: bool) {
    let col = if dark {
        [0.20, 0.24, 0.30, 0.55]
    } else {
        [0.72, 0.75, 0.80, 0.65]
    };
    let z = min[2];
    let divs = 8;
    for i in 1..divs {
        let t = i as f32 / divs as f32;
        let x = min[0] + (max[0] - min[0]) * t;
        let y = min[1] + (max[1] - min[1]) * t;
        push_line(lines, [x, min[1], z], [x, max[1], z], col);
        push_line(lines, [min[0], y, z], [max[0], y, z], col);
    }
    // RGB XYZ axis triad at domain min corner
    let span = ((max[0] - min[0]).min(max[1] - min[1])) * 0.14;
    push_line(lines, min, [min[0] + span, min[1], min[2]], [0.92, 0.32, 0.32, 1.0]);
    push_line(lines, min, [min[0], min[1] + span, min[2]], [0.32, 0.84, 0.44, 1.0]);
    push_line(lines, min, [min[0], min[1], min[2] + span], [0.32, 0.62, 0.96, 1.0]);
}

fn push_inlet_arrows(lines: &mut Vec<GpuVertex>, domain: &kflow_model::DomainConfig) {
    if let FaceBoundary::VelocityInlet { velocity, .. } = domain.boundaries.min_x {
        let v = Vec3::from_array(velocity).normalize_or_zero();
        let len = (domain.max[0] - domain.min[0]) * 0.08;
        if len > 0.0 && v.length_squared() > 0.1 {
            for iy in 0..3 {
                for iz in 0..2 {
                    let y = domain.min[1] + (domain.max[1] - domain.min[1]) * (0.25 + 0.25 * iy as f32);
                    let z = domain.min[2] + (domain.max[2] - domain.min[2]) * (0.33 + 0.34 * iz as f32);
                    let start = Vec3::new(domain.min[0] - len * 0.9, y, z);
                    let tip = start + v * len;
                    push_line(lines, start.to_array(), tip.to_array(), [0.22, 0.80, 0.92, 0.95]);
                }
            }
        }
    }
}

struct CachedGpuMeshes {
    generation: u64,
    op_vb: Option<wgpu::Buffer>,
    op_ib: Option<wgpu::Buffer>,
    op_count: u32,
    al_vb: Option<wgpu::Buffer>,
    al_ib: Option<wgpu::Buffer>,
    al_count: u32,
    ln_vb: Option<wgpu::Buffer>,
    ln_count: u32,
}

pub struct ViewportRenderer {
    bg_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    alpha_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    cached_depth: Option<((u32, u32), wgpu::Texture, wgpu::TextureView)>,
    cached_meshes: Option<CachedGpuMeshes>,
}

impl ViewportRenderer {
    pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    pub const SAMPLED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kflow viewport shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("viewport.wgsl").into()),
        });

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kflow cam_buf"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kflow vp bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kflow vp bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kflow vp layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 40,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32,
                    offset: 48,
                    shader_location: 4,
                },
            ],
        };

        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kflow vp bg"),
            layout: Some(&pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: Self::TARGET_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: Self::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let make_mesh_pl = |label: &str,
                            topology: wgpu::PrimitiveTopology,
                            blend: Option<wgpu::BlendState>,
                            depth_write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: std::slice::from_ref(&vbuf_layout),
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: Self::TARGET_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: Self::DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let opaque_pipeline = make_mesh_pl(
            "kflow opaque",
            wgpu::PrimitiveTopology::TriangleList,
            None,
            true,
        );
        let alpha_pipeline = make_mesh_pl(
            "kflow alpha",
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
        );
        let line_pipeline = make_mesh_pl(
            "kflow lines",
            wgpu::PrimitiveTopology::LineList,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
        );

        Self {
            bg_pipeline,
            opaque_pipeline,
            alpha_pipeline,
            line_pipeline,
            cam_buf,
            cam_bg,
            cached_depth: None,
            cached_meshes: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        camera: &OrbitCamera,
        geom: &SceneGeometryBuffers,
        dark_bg: bool,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let aspect = w as f32 / h as f32;
        let eye = camera.eye();
        let (bg_top, bg_bot) = if dark_bg {
            ([0.075, 0.090, 0.115, 1.0], [0.042, 0.050, 0.066, 1.0])
        } else {
            ([0.945, 0.955, 0.970, 1.0], [0.875, 0.895, 0.925, 1.0])
        };

        let u_cam = CameraUniform {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [0.52, -0.64, 0.78, 0.0],
            bg_top,
            bg_bottom: bg_bot,
        };
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&u_cam));

        let need_depth = self
            .cached_depth
            .as_ref()
            .is_none_or(|((cw, ch), _, _)| *cw != w || *ch != h);
        if need_depth {
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("kflow vp depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: Self::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&Default::default());
            self.cached_depth = Some(((w, h), depth_tex, depth_view));
        }

        let need_upload = self
            .cached_meshes
            .as_ref()
            .is_none_or(|m| m.generation != geom.generation);
        if need_upload {
            let mk_vbuf = |v: &[GpuVertex]| {
                (!v.is_empty()).then(|| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("vp vbuf"),
                        contents: bytemuck::cast_slice(v),
                        usage: wgpu::BufferUsages::VERTEX,
                    })
                })
            };
            let mk_ibuf = |i: &[u32]| {
                (!i.is_empty()).then(|| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("vp ibuf"),
                        contents: bytemuck::cast_slice(i),
                        usage: wgpu::BufferUsages::INDEX,
                    })
                })
            };
            self.cached_meshes = Some(CachedGpuMeshes {
                generation: geom.generation,
                op_vb: mk_vbuf(&geom.opaque_verts),
                op_ib: mk_ibuf(&geom.opaque_indices),
                op_count: geom.opaque_indices.len() as u32,
                al_vb: mk_vbuf(&geom.alpha_verts),
                al_ib: mk_ibuf(&geom.alpha_indices),
                al_count: geom.alpha_indices.len() as u32,
                ln_vb: mk_vbuf(&geom.line_verts),
                ln_count: geom.line_verts.len() as u32,
            });
        }

        let depth_view = &self.cached_depth.as_ref().unwrap().2;
        let meshes = self.cached_meshes.as_ref().unwrap();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kflow vp draw"),
        });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kflow vp pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            rpass.set_bind_group(0, &self.cam_bg, &[]);
            rpass.set_pipeline(&self.bg_pipeline);
            rpass.draw(0..3, 0..1);

            if let (Some(vb), Some(ib)) = (&meshes.op_vb, &meshes.op_ib) {
                rpass.set_pipeline(&self.opaque_pipeline);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..meshes.op_count, 0, 0..1);
            }

            if let Some(vb) = &meshes.ln_vb {
                rpass.set_pipeline(&self.line_pipeline);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.draw(0..meshes.ln_count, 0..1);
            }

            if let (Some(vb), Some(ib)) = (&meshes.al_vb, &meshes.al_ib) {
                rpass.set_pipeline(&self.alpha_pipeline);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..meshes.al_count, 0, 0..1);
            }
        }
        queue.submit(Some(enc.finish()));
    }
}

/// Renders an offscreen PNG snapshot of the 3D viewport (works with or without a window!).
pub fn render_headless_png(
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    settings: &ViewportSettings,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(desc.with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .map_err(|e| format!("no GPU/Vulkan adapter for offscreen render: {e}"))?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("kflow headless render"),
        required_features: wgpu::Features::empty(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;

    render_png_with_device(&device, &queue, project, grid, fields, settings, camera, width, height)
}

#[allow(clippy::too_many_arguments)]
pub fn render_png_with_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    project: &Project,
    grid: &VoxelGrid,
    fields: &MacroFields,
    settings: &ViewportSettings,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let w = width.clamp(64, 4096);
    let h = height.clamp(64, 4096);
    let mut vp = ViewportRenderer::new(device);
    let geom = build_scene_geometry(project, grid, fields, settings, 0.35);

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("kflow png tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ViewportRenderer::TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[ViewportRenderer::SAMPLED_FORMAT],
    });
    let view = tex.create_view(&Default::default());
    vp.draw(
        device,
        queue,
        &view,
        w,
        h,
        camera,
        &geom,
        settings.dark_background,
    );

    let padded_bpr = (w * 4).div_ceil(256) * 256;
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("png readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = stage.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let mapped = slice.get_mapped_range();
    let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(w, h);
    for y in 0..h {
        let row = &mapped[(y * padded_bpr) as usize..(y * padded_bpr + w * 4) as usize];
        for x in 0..w {
            let o = (x * 4) as usize;
            img.put_pixel(x, y, Rgba([row[o], row[o + 1], row[o + 2], 255]));
        }
    }
    drop(mapped);
    stage.unmap();

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(png_bytes)
}
