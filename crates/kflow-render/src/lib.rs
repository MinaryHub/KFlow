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

fn default_slice_opacity() -> f32 {
    0.84
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewportSettings {
    pub field: FieldKind,
    pub colormap: ColormapKind,
    pub show_slice: bool,
    pub slice_axis: SliceAxis,
    /// Normalized slice position `[0.0 .. 1.0]` along `slice_axis`
    pub slice_pos: f32,
    #[serde(default = "default_slice_opacity")]
    pub slice_opacity: f32,
    #[serde(default = "default_true")]
    pub show_contours: bool,
    #[serde(default)]
    pub show_vectors: bool,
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
    #[serde(default = "default_true")]
    pub show_hotspot: bool,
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
            slice_opacity: 0.84,
            show_contours: true,
            show_vectors: false,
            show_streamlines: true,
            streamline_count: 34,
            show_particles: true,
            show_isosurface: false,
            iso_level_norm: 0.55,
            part_mode: PartShadeMode::ThermalSurface,
            show_domain_box: true,
            show_probes: true,
            show_hotspot: true,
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

    /// Returns camera screen-space orthonormal basis `(right, up, forward)` for 3D orientation gizmos.
    pub fn basis_axes(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let eye = self.eye();
        let fwd = (Vec3::from_array(self.target) - eye).normalize_or_zero();
        let right = fwd.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        (right.to_array(), up.to_array(), fwd.to_array())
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
    viewport_params: [f32; 4],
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
    pub hotspot_pos: Option<[f32; 3]>,
    pub hotspot_temp_c: f32,
    pub streamline_mesh: ColoredMesh,
}

fn sample_trilinear_scalar(grid: &VoxelGrid, field: &[f32], pos: [f32; 3]) -> f32 {
    let [nx, ny, nz] = grid.dims;
    let fx = ((pos[0] - grid.origin[0]) / grid.dx - 0.5).clamp(0.0, (nx - 1) as f32);
    let fy = ((pos[1] - grid.origin[1]) / grid.dx - 0.5).clamp(0.0, (ny - 1) as f32);
    let fz = ((pos[2] - grid.origin[2]) / grid.dx - 0.5).clamp(0.0, (nz - 1) as f32);
    let x0 = (fx.floor() as usize).min(nx - 1);
    let y0 = (fy.floor() as usize).min(ny - 1);
    let z0 = (fz.floor() as usize).min(nz - 1);
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;
    let c000 = field[grid.idx(x0, y0, z0)];
    let c100 = field[grid.idx(x1, y0, z0)];
    let c010 = field[grid.idx(x0, y1, z0)];
    let c110 = field[grid.idx(x1, y1, z0)];
    let c001 = field[grid.idx(x0, y0, z1)];
    let c101 = field[grid.idx(x1, y0, z1)];
    let c011 = field[grid.idx(x0, y1, z1)];
    let c111 = field[grid.idx(x1, y1, z1)];
    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    c0 + (c1 - c0) * tz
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

    // 1. CAD / Scene Parts (subdivided smooth thermal mapping + crisp CAD crease edges)
    let crease_col = if settings.dark_background {
        [0.06, 0.08, 0.12, 0.52]
    } else {
        [0.14, 0.18, 0.24, 0.48]
    };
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
            0.30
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
                let temp = sample_trilinear_scalar(grid, &fields.temperature_c, *p);
                let nt = ((temp - t_min) / t_span).clamp(0.0, 1.0);
                let c = settings.colormap.sample(nt);
                // Crisp 84% scientific thermal + 16% CAD material identity tint
                [
                    0.84 * c[0] + 0.16 * base_rgb[0],
                    0.84 * c[1] + 0.16 * base_rgb[1],
                    0.84 * c[2] + 0.16 * base_rgb[2],
                ]
            } else {
                base_rgb
            };

            let final_rgb = if selected {
                [
                    (rgb[0] * 0.72 + 0.28).min(1.0),
                    (rgb[1] * 0.72 + 0.20).min(1.0),
                    (rgb[2] * 0.72 + 0.04).min(1.0),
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

        // Subtle crisp CAD edge wireframe on boxes so adjacent fins/chips separate clearly
        if let PartShape::Box { min, max } = part.shape {
            if !translucent {
                push_box_wireframe(&mut line_verts, min, max, crease_col);
            }
        }

        if selected {
            let (blo, bhi) = part.shape.bounds();
            let pad = grid.dx * 0.22;
            push_box_wireframe(
                &mut line_verts,
                [blo[0] - pad, blo[1] - pad, blo[2] - pad],
                [bhi[0] + pad, bhi[1] + pad, bhi[2] + pad],
                [1.0, 0.76, 0.18, 1.0],
            );
        }
    }

    // 2. 3D Streamlines & Animated Glowing Flow Darts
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
            let radius = (grid.dx * 0.20).max(0.00055);
            streamline_mesh = streamlines_to_tube_mesh(
                &lines,
                radius,
                color_by_temp,
                s_min,
                s_max,
                settings.colormap,
            );
            if settings.dark_background {
                for c in &mut streamline_mesh.colors {
                    let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    if luma < 0.24 {
                        let lift = (1.0 - luma / 0.24).clamp(0.0, 1.0);
                        c[0] = (c[0] + 0.18 * lift).min(1.0);
                        c[1] = (c[1] + 0.34 * lift).min(1.0);
                        c[2] = (c[2] + 0.56 * lift).min(1.0);
                    }
                }
            }
            append_colored_mesh(&mut opaque_verts, &mut opaque_indices, &streamline_mesh, 0);
        }

        if settings.show_particles && !lines.is_empty() {
            let p_rad = (grid.dx * 0.38).max(0.0009);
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
                    let nt = ((pt.temp_c - t_min) / t_span).clamp(0.0, 1.0);
                    let c = settings.colormap.sample(nt);
                    let dart_col = [
                        (c[0] * 0.45 + 0.55).min(1.0),
                        (c[1] * 0.45 + 0.55).min(1.0),
                        (c[2] * 0.45 + 0.55).min(1.0),
                        1.0,
                    ];
                    push_arrow_diamond(
                        &mut opaque_verts,
                        &mut opaque_indices,
                        Vec3::from_array(pt.pos),
                        dir,
                        p_rad,
                        dart_col,
                        3,
                    );
                }
            }
        }
    }

    // 3. Cross-Section Colormap Slice Plane (mode = 2 with anti-aliased major/minor contours)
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

    // 3b. Optional 3D Velocity Vector Arrows on Active Slice Plane
    if settings.show_vectors {
        append_velocity_vectors(
            &mut opaque_verts,
            &mut opaque_indices,
            &mut line_verts,
            grid,
            fields,
            settings,
        );
    }

    // 4. Live Dynamic 3D VOF Free-Surface Water Iso-Mesh (always visible when multiphase_vof is on)
    if project.domain.multiphase_vof {
        let water_mesh = extract_isosurface_mesh(
            &fields.liquid_alpha,
            grid,
            0.5,
            [0.10, 0.56, 0.96, 0.74],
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
            extract_isosurface_mesh(&scalar, grid, thresh, [rgb[0], rgb[1], rgb[2], 0.44]);
        append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &iso_mesh, 0);
    }

    // 6. Domain Box, Floor Grid & 3D Inlet/Outlet Boundary Cones
    if settings.show_domain_box {
        let wire_col = if settings.dark_background {
            [0.36, 0.44, 0.56, 0.72]
        } else {
            [0.28, 0.34, 0.44, 0.72]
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
        push_boundary_glyphs(
            &mut opaque_verts,
            &mut opaque_indices,
            &mut line_verts,
            &project.domain,
        );
    }

    // 7. Automatic Peak Thermal Hotspot 3D Beacon
    let [nx, ny, nz] = grid.dims;
    let mut best_t = f32::NEG_INFINITY;
    let mut best_pos: Option<[f32; 3]> = None;
    for iz in 1..nz.saturating_sub(1) {
        for iy in 1..ny.saturating_sub(1) {
            for ix in 1..nx.saturating_sub(1) {
                let i = grid.idx(ix, iy, iz);
                if grid.cell_type[i] == CELL_SOLID
                    && grid.fixed_temp_mask[i] == 0
                    && grid.conductivity[i] < 1e-4
                {
                    continue;
                }
                let t = fields.temperature_c[i];
                if t > best_t {
                    best_t = t;
                    best_pos = Some(grid.cell_center(ix, iy, iz));
                }
            }
        }
    }
    let pin_r = (grid.dx * 0.85).max(0.0018);
    let stem_h = (grid.dx * 3.0).max(0.0055);
    let hotspot_pos = if best_t > project.domain.ambient_temp_c + 1.5 {
        best_pos
    } else {
        None
    };
    if settings.show_hotspot {
        if let Some(hp) = hotspot_pos {
            let p = Vec3::from_array(hp);
            let hot_col = [1.0, 0.28, 0.14, 1.0];
            let crown_col = [1.0, 0.56, 0.18, 1.0];
            let arm = pin_r * 1.9;
            let crown_z = (p.z + stem_h * 1.6).max(project.domain.max[2] + grid.dx * 0.6);
            let crown = Vec3::new(p.x, p.y, crown_z);
            push_line(&mut line_verts, (p - Vec3::X * arm).to_array(), (p + Vec3::X * arm).to_array(), hot_col);
            push_line(&mut line_verts, (p - Vec3::Y * arm).to_array(), (p + Vec3::Y * arm).to_array(), hot_col);
            push_line(&mut line_verts, p.to_array(), crown.to_array(), crown_col);
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                p,
                Vec3::Z,
                pin_r * 0.72,
                hot_col,
                3,
            );
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                crown,
                -Vec3::Z,
                pin_r * 0.92,
                hot_col,
                3,
            );
        }
    }

    // 8. 3D Virtual Thermocouple Monitor Probes & Click-to-Probe Reticle
    if settings.show_probes {
        let pin_col = [0.12, 0.94, 0.90, 1.0];
        let tip_col = [1.0, 0.84, 0.22, 1.0];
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
                pin_r * 0.92,
                pin_col,
                3,
            );
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                p,
                Vec3::Z,
                pin_r * 0.45,
                tip_col,
                3,
            );
        }
    }
    if let Some(ap) = settings.active_probe {
        let p = Vec3::from_array(ap);
        let ret_col = [1.0, 0.86, 0.18, 1.0];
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
            3,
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
        hotspot_pos,
        hotspot_temp_c: if best_t.is_finite() { best_t } else { 0.0 },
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
    let alpha = settings.slice_opacity.clamp(0.15, 0.98);

    let cell_color = |idx: usize| -> ([f32; 4], [f32; 2]) {
        if settings.field != FieldKind::Temperature && grid.cell_type[idx] == CELL_SOLID {
            return ([0.14, 0.17, 0.22, alpha * 0.45], [0.0, 1.0]);
        }
        let s = ((scalar[idx] - f_min) / f_span).clamp(0.0, 1.0);
        let rgb = settings.colormap.sample(s);
        ([rgb[0], rgb[1], rgb[2], alpha], [s, 0.0])
    };

    match settings.slice_axis {
        SliceAxis::X => {
            let ix = ((pos_norm * (nx - 1) as f32).round() as usize).min(nx - 1);
            let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iz in 0..nz {
                for iy in 0..ny {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, uv) = cell_color(idx);
                    let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
                    let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [1.0, 0.0, 0.0],
                        color: col,
                        uv,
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
                [0.24, 0.88, 0.86, 0.92],
            );
        }
        SliceAxis::Y => {
            let iy = ((pos_norm * (ny - 1) as f32).round() as usize).min(ny - 1);
            let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iz in 0..nz {
                for ix in 0..nx {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, uv) = cell_color(idx);
                    let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
                    let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [0.0, 1.0, 0.0],
                        color: col,
                        uv,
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
                [0.24, 0.88, 0.86, 0.92],
            );
        }
        SliceAxis::Z => {
            let iz = ((pos_norm * (nz - 1) as f32).round() as usize).min(nz - 1);
            let z = grid.origin[2] + (iz as f32 + 0.5) * dx;
            let base = verts.len() as u32;
            for iy in 0..ny {
                for ix in 0..nx {
                    let idx = grid.idx(ix, iy, iz);
                    let (col, uv) = cell_color(idx);
                    let x = grid.origin[0] + (ix as f32 + 0.5) * dx;
                    let y = grid.origin[1] + (iy as f32 + 0.5) * dx;
                    verts.push(GpuVertex {
                        pos: [x, y, z],
                        normal: [0.0, 0.0, 1.0],
                        color: col,
                        uv,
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
                [0.24, 0.88, 0.86, 0.92],
            );
        }
    }
}

/// Renders 3D velocity vector arrows sampled cleanly across the active cross-section slice plane.
fn append_velocity_vectors(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    lines: &mut Vec<GpuVertex>,
    grid: &VoxelGrid,
    fields: &MacroFields,
    settings: &ViewportSettings,
) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let pos_norm = settings.slice_pos.clamp(0.0, 1.0);

    // Find max speed on fluid cells for crisp arrow scaling
    let mut v_max = 0.0f32;
    for (i, &ct) in grid.cell_type.iter().enumerate() {
        if ct != CELL_SOLID {
            let v = fields.velocity[i];
            v_max = v_max.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        }
    }
    if v_max < 1e-4 {
        return;
    }

    let stride = (nx.max(ny).max(nz) / 14).clamp(2, 6);
    let max_len = dx * (stride as f32) * 0.92;

    let mut emit_cell = |ix: usize, iy: usize, iz: usize| {
        let idx = grid.idx(ix, iy, iz);
        if grid.cell_type[idx] == CELL_SOLID {
            return;
        }
        let v = Vec3::from_array(fields.velocity[idx]);
        let spd = v.length();
        if spd < v_max * 0.03 {
            return;
        }
        let norm = (spd / v_max).clamp(0.0, 1.0);
        let dir = v / spd;
        let len = max_len * (0.28 + 0.72 * norm.sqrt());
        let p0 = Vec3::from_array(grid.cell_center(ix, iy, iz));
        let rgb = ColormapKind::Turbo.sample(norm);
        let col = [rgb[0], rgb[1], rgb[2], 1.0];
        push_cone_arrow(verts, indices, lines, p0, dir, len, dx * 0.30, col);
    };

    match settings.slice_axis {
        SliceAxis::X => {
            let ix = ((pos_norm * (nx - 1) as f32).round() as usize).min(nx - 1);
            for iz in (1..nz.saturating_sub(1)).step_by(stride) {
                for iy in (1..ny.saturating_sub(1)).step_by(stride) {
                    emit_cell(ix, iy, iz);
                }
            }
        }
        SliceAxis::Y => {
            let iy = ((pos_norm * (ny - 1) as f32).round() as usize).min(ny - 1);
            for iz in (1..nz.saturating_sub(1)).step_by(stride) {
                for ix in (1..nx.saturating_sub(1)).step_by(stride) {
                    emit_cell(ix, iy, iz);
                }
            }
        }
        SliceAxis::Z => {
            let iz = ((pos_norm * (nz - 1) as f32).round() as usize).min(nz - 1);
            for iy in (1..ny.saturating_sub(1)).step_by(stride) {
                for ix in (1..nx.saturating_sub(1)).step_by(stride) {
                    emit_cell(ix, iy, iz);
                }
            }
        }
    }
}

fn push_cone_arrow(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    lines: &mut Vec<GpuVertex>,
    origin: Vec3,
    dir: Vec3,
    length: f32,
    head_radius: f32,
    col: [f32; 4],
) {
    let fwd = dir.normalize_or_zero();
    if fwd.length_squared() < 0.5 || length <= 1e-6 {
        return;
    }
    let shaft_end = origin + fwd * (length * 0.68);
    let tip = origin + fwd * length;
    push_line(lines, origin.to_array(), shaft_end.to_array(), col);

    let ref_up = if fwd.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
    let right = fwd.cross(ref_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    const SEG: usize = 6;
    let base = verts.len() as u32;
    verts.push(GpuVertex {
        pos: tip.to_array(),
        normal: fwd.to_array(),
        color: col,
        uv: [0.0, 0.0],
        mode: 0,
    });
    for s in 0..SEG {
        let th = (s as f32) * std::f32::consts::TAU / (SEG as f32);
        let n = (right * th.cos() + up * th.sin()).normalize_or_zero();
        let p = shaft_end + n * head_radius;
        verts.push(GpuVertex {
            pos: p.to_array(),
            normal: (n * 0.85 + fwd * 0.52).normalize_or_zero().to_array(),
            color: col,
            uv: [0.0, 0.0],
            mode: 0,
        });
    }
    for s in 0..SEG {
        let i1 = base + 1 + s as u32;
        let i2 = base + 1 + ((s + 1) % SEG) as u32;
        indices.extend_from_slice(&[base, i1, i2]);
    }
}

fn push_arrow_diamond(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    dir: Vec3,
    r: f32,
    col: [f32; 4],
    mode: u32,
) {
    let fwd = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::X
    };
    let ref_up = if fwd.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
    let right = fwd.cross(ref_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    let tip = center + fwd * (r * 2.3);
    let tail = center - fwd * (r * 1.15);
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
            mode,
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
            // Subdivide each face into 6×6 quads so ThermalSurface CHT gradients render silky-smooth
            const SUB: usize = 6;
            let mut pos = Vec::with_capacity(6 * (SUB + 1) * (SUB + 1));
            let mut nrm = Vec::with_capacity(6 * (SUB + 1) * (SUB + 1));
            let mut idx = Vec::with_capacity(6 * SUB * SUB * 6);
            let (x0, y0, z0) = (min[0], min[1], min[2]);
            let (x1, y1, z1) = (max[0], max[1], max[2]);
            let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [
                ([x0, y0, z0], [0.0, 0.0, z1 - z0], [0.0, y1 - y0, 0.0], [-1.0, 0.0, 0.0]),
                ([x1, y0, z0], [0.0, y1 - y0, 0.0], [0.0, 0.0, z1 - z0], [1.0, 0.0, 0.0]),
                ([x0, y0, z0], [x1 - x0, 0.0, 0.0], [0.0, 0.0, z1 - z0], [0.0, -1.0, 0.0]),
                ([x0, y1, z0], [0.0, 0.0, z1 - z0], [x1 - x0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                ([x0, y0, z0], [0.0, y1 - y0, 0.0], [x1 - x0, 0.0, 0.0], [0.0, 0.0, -1.0]),
                ([x0, y0, z1], [x1 - x0, 0.0, 0.0], [0.0, y1 - y0, 0.0], [0.0, 0.0, 1.0]),
            ];
            let stride = (SUB + 1) as u32;
            for (orig, du, dv, n) in faces {
                let b = pos.len() as u32;
                for j in 0..=SUB {
                    let fv = j as f32 / SUB as f32;
                    for i in 0..=SUB {
                        let fu = i as f32 / SUB as f32;
                        pos.push([
                            orig[0] + du[0] * fu + dv[0] * fv,
                            orig[1] + du[1] * fu + dv[1] * fv,
                            orig[2] + du[2] * fu + dv[2] * fv,
                        ]);
                        nrm.push(n);
                    }
                }
                for j in 0..SUB as u32 {
                    for i in 0..SUB as u32 {
                        let i00 = b + j * stride + i;
                        let i10 = i00 + 1;
                        let i01 = b + (j + 1) * stride + i;
                        let i11 = i01 + 1;
                        idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                    }
                }
            }
            (pos, nrm, idx)
        }
        PartShape::Cylinder {
            center_a,
            center_b,
            radius,
        } => {
            const SEG: usize = 24;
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

                // Both end caps (A and B)
                let cap_b = pos.len() as u32;
                pos.extend_from_slice(&[
                    b.to_array(),
                    (b + n0 * *radius).to_array(),
                    (b + n1 * *radius).to_array(),
                ]);
                nrm.extend_from_slice(&[axis.to_array(); 3]);
                idx.extend_from_slice(&[cap_b, cap_b + 1, cap_b + 2]);

                let cap_a = pos.len() as u32;
                pos.extend_from_slice(&[
                    a.to_array(),
                    (a + n1 * *radius).to_array(),
                    (a + n0 * *radius).to_array(),
                ]);
                nrm.extend_from_slice(&[(-axis).to_array(); 3]);
                idx.extend_from_slice(&[cap_a, cap_a + 1, cap_a + 2]);
            }
            (pos, nrm, idx)
        }
        PartShape::Sphere { center, radius } => {
            const RINGS: usize = 16;
            const SECTS: usize = 24;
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
        [0.18, 0.23, 0.31, 0.48]
    } else {
        [0.64, 0.69, 0.76, 0.58]
    };
    let z = min[2];
    let divs = 10;
    for i in 1..divs {
        let t = i as f32 / divs as f32;
        let x = min[0] + (max[0] - min[0]) * t;
        let y = min[1] + (max[1] - min[1]) * t;
        push_line(lines, [x, min[1], z], [x, max[1], z], col);
        push_line(lines, [min[0], y, z], [max[0], y, z], col);
    }
    // RGB XYZ axis triad at domain min corner
    let span = ((max[0] - min[0]).min(max[1] - min[1])) * 0.14;
    push_line(lines, min, [min[0] + span, min[1], min[2]], [0.96, 0.30, 0.30, 1.0]);
    push_line(lines, min, [min[0], min[1] + span, min[2]], [0.28, 0.88, 0.44, 1.0]);
    push_line(lines, min, [min[0], min[1], min[2] + span], [0.28, 0.64, 0.98, 1.0]);
}

/// Renders 3D cyan inlet cones and warm amber outlet/vent cones on open outer domain faces.
fn push_boundary_glyphs(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    lines: &mut Vec<GpuVertex>,
    domain: &kflow_model::DomainConfig,
) {
    let lo = Vec3::from_array(domain.min);
    let hi = Vec3::from_array(domain.max);
    let sz = hi - lo;
    let diag = sz.length().max(0.02);
    let len = (diag * 0.055).max(0.004);
    let head_r = len * 0.18;

    let faces: [(&FaceBoundary, Vec3, Vec3, Vec3, Vec3); 6] = [
        (
            &domain.boundaries.min_x,
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(0.0, sz.y, 0.0),
            Vec3::new(0.0, 0.0, sz.z),
            Vec3::X,
        ),
        (
            &domain.boundaries.max_x,
            Vec3::new(hi.x, lo.y, lo.z),
            Vec3::new(0.0, sz.y, 0.0),
            Vec3::new(0.0, 0.0, sz.z),
            -Vec3::X,
        ),
        (
            &domain.boundaries.min_y,
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(sz.x, 0.0, 0.0),
            Vec3::new(0.0, 0.0, sz.z),
            Vec3::Y,
        ),
        (
            &domain.boundaries.max_y,
            Vec3::new(lo.x, hi.y, lo.z),
            Vec3::new(sz.x, 0.0, 0.0),
            Vec3::new(0.0, 0.0, sz.z),
            -Vec3::Y,
        ),
        (
            &domain.boundaries.min_z,
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(sz.x, 0.0, 0.0),
            Vec3::new(0.0, sz.y, 0.0),
            Vec3::Z,
        ),
        (
            &domain.boundaries.max_z,
            Vec3::new(lo.x, lo.y, hi.z),
            Vec3::new(sz.x, 0.0, 0.0),
            Vec3::new(0.0, sz.y, 0.0),
            -Vec3::Z,
        ),
    ];

    for (bc, orig, u_vec, v_vec, inward_n) in faces {
        let (dir, col, is_inlet) = match bc {
            FaceBoundary::VelocityInlet { velocity, .. } => {
                let d = Vec3::from_array(*velocity).normalize_or_zero();
                let d = if d.length_squared() > 0.1 { d } else { inward_n };
                (d, [0.16, 0.86, 0.96, 1.0], true)
            }
            FaceBoundary::PressureOutlet { .. } | FaceBoundary::NaturalVent { .. } => {
                (-inward_n, [0.96, 0.56, 0.24, 0.90], false)
            }
            _ => continue,
        };
        for iu in 0..2 {
            for iv in 0..2 {
                let fu = 0.30 + 0.40 * iu as f32;
                let fv = 0.30 + 0.40 * iv as f32;
                let face_pt = orig + u_vec * fu + v_vec * fv;
                let start = if is_inlet {
                    face_pt - dir * (len * 1.15)
                } else {
                    face_pt + dir * (len * 0.15)
                };
                push_cone_arrow(verts, indices, lines, start, dir, len, head_r, col);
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

struct CachedMsaaTargets {
    size: (u32, u32),
    _msaa_color: wgpu::Texture,
    msaa_color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

pub struct ViewportRenderer {
    bg_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    alpha_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    cached_targets: Option<CachedMsaaTargets>,
    cached_meshes: Option<CachedGpuMeshes>,
}

impl ViewportRenderer {
    pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    pub const SAMPLED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
    const SAMPLE_COUNT: u32 = 4;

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

        let msaa_state = wgpu::MultisampleState {
            count: Self::SAMPLE_COUNT,
            mask: !0,
            alpha_to_coverage_enabled: false,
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
            multisample: msaa_state,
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
                multisample: msaa_state,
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
            cached_targets: None,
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
        show_contours: bool,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let aspect = w as f32 / h as f32;
        let eye = camera.eye();
        // Rich studio sRGB palette (converted to linear inside viewport.wgsl)
        let (bg_top, bg_bot) = if dark_bg {
            ([0.095, 0.125, 0.175, 1.0], [0.038, 0.052, 0.082, 1.0])
        } else {
            ([0.960, 0.968, 0.980, 1.0], [0.855, 0.882, 0.922, 1.0])
        };

        let u_cam = CameraUniform {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [0.52, -0.60, 0.80, 0.0],
            bg_top,
            bg_bottom: bg_bot,
            viewport_params: [
                w as f32,
                h as f32,
                if show_contours { 1.0 } else { 0.0 },
                if dark_bg { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(&u_cam));

        let need_targets = self
            .cached_targets
            .as_ref()
            .is_none_or(|t| t.size != (w, h));
        if need_targets {
            let msaa_color = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("kflow vp msaa color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: Self::SAMPLE_COUNT,
                dimension: wgpu::TextureDimension::D2,
                format: Self::TARGET_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let msaa_color_view = msaa_color.create_view(&Default::default());

            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("kflow vp depth msaa"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: Self::SAMPLE_COUNT,
                dimension: wgpu::TextureDimension::D2,
                format: Self::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&Default::default());
            self.cached_targets = Some(CachedMsaaTargets {
                size: (w, h),
                _msaa_color: msaa_color,
                msaa_color_view,
                _depth_tex: depth_tex,
                depth_view,
            });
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

        let targets = self.cached_targets.as_ref().unwrap();
        let meshes = self.cached_meshes.as_ref().unwrap();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kflow vp draw"),
        });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kflow vp pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.msaa_color_view,
                    resolve_target: Some(color_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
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
        settings.show_contours,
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
