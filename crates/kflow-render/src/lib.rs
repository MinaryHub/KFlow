//! 3D Scientific & CAD Viewport Renderer (`wgpu` 29) for KFlow.
//!
//! Renders:
//! - CAD / Kreate 3D parts (opaque studio PBR, ghosted X-ray, or live surface pressure Δp mapping)
//! - Domain bounding box, floor grid, and inlet/outlet direction glyphs
//! - X / Y / Z cross-section colormap slice plane with iso-contour lines
//! - 3D lit streamline tubes, velocity vector arrows & animated Lagrangian tracer particles
//! - Semi-transparent velocity / vorticity / VOF iso-surfaces
//! - Offscreen headless PNG export (for `kflow-mcp` `capture_viewport` & CLI verification)

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use image::{ImageBuffer, Rgba};
use kflow_model::{FaceBoundary, PartShape, Project};
use kflow_solver::{
    compute_scalar_field_full, extract_isosurface_mesh, finite_range,
    streamlines_to_tube_mesh, trace_streamlines, ColormapKind, ColoredMesh, FieldKind, MacroFields,
    StreamlinePoint, VoxelGrid, CELL_MOVING_WALL, CELL_SOLID,
};
use rayon::prelude::*;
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
    /// Displays sleek studio CAD material colors cleanly
    #[default]
    SolidCad,
    /// Maps local fluid surface gauge pressure Δp onto solid obstacle faces
    PressureSurface,
    /// Translucent X-ray parts so internal flow & streamlines shine through
    TranslucentXray,
}

fn default_true() -> bool {
    true
}

fn default_scale_max() -> f32 {
    20.0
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
    pub show_peak: bool,
    #[serde(default)]
    pub active_probe: Option<[f32; 3]>,
    /// Optional 3D Line Rake segment `(start, end)` rendered as a luminous laser profile line
    #[serde(default)]
    pub active_rake: Option<([f32; 3], [f32; 3])>,
    #[serde(default)]
    pub scale_lock: bool,
    #[serde(default)]
    pub scale_min: f32,
    #[serde(default = "default_scale_max")]
    pub scale_max: f32,
    pub dark_background: bool,
    pub selected_part_id: Option<u64>,
    /// Tracer particles released per reference domain-crossing time on each streamline.
    #[serde(default = "default_particle_density")]
    pub particle_density: f32,
    /// Tracer tail duration as a fraction of the reference domain-crossing time.
    #[serde(default = "default_trail_length")]
    pub trail_length: f32,
    /// Upper bound on simultaneously drawn tracer particles (level-of-detail cap).
    #[serde(default = "default_particle_budget")]
    pub particle_budget: usize,
    /// Animated flow-aligned streak texture (LIC-style) on the slice plane.
    #[serde(default = "default_true")]
    pub slice_flow_texture: bool,
    /// Colour streamlines & tracers by the active field so they match the colour bar
    /// (off = always colour them by local speed `|u|`).
    #[serde(default = "default_true")]
    pub trace_color_by_field: bool,
}

fn default_particle_density() -> f32 {
    6.0
}

fn default_trail_length() -> f32 {
    0.12
}

fn default_particle_budget() -> usize {
    2400
}

/// Visual seconds a tracer moving at the reference speed needs to cross the domain at 1× playback.
pub const VISUAL_CROSSING_SECONDS: f32 = 6.0;

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            field: FieldKind::VelocityMag,
            colormap: ColormapKind::Turbo,
            show_slice: true,
            slice_axis: SliceAxis::Y,
            slice_pos: 0.5,
            slice_opacity: 0.84,
            show_contours: true,
            show_vectors: false,
            show_streamlines: true,
            streamline_count: 96,
            show_particles: true,
            show_isosurface: false,
            iso_level_norm: 0.55,
            part_mode: PartShadeMode::SolidCad,
            show_domain_box: true,
            show_probes: true,
            show_peak: true,
            active_probe: None,
            active_rake: None,
            scale_lock: false,
            scale_min: 0.0,
            scale_max: 20.0,
            dark_background: true,
            selected_part_id: None,
            particle_density: default_particle_density(),
            trail_length: default_trail_length(),
            particle_budget: default_particle_budget(),
            slice_flow_texture: true,
            trace_color_by_field: true,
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
            "back" => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                self.pitch = 0.04;
            }
            "left" => {
                self.yaw = std::f32::consts::PI;
                self.pitch = 0.04;
            }
            "top" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 1.48;
            }
            "bottom" => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = -1.48;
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
    /// x: fog start distance, y: fog end distance, z: fog strength `[0..1]`, w: reserved
    fog_params: [f32; 4],
    /// x: animation clock [visual s], y: slice streak rate [tiles / visual s at |u| = u_max],
    /// z: streak tile size [m], w: slice flow texture enabled (0/1)
    flow_params: [f32; 4],
}

/// Per-frame presentation options for [`ViewportRenderer::draw_region`].
#[derive(Clone, Copy, Debug)]
pub struct DrawOptions {
    pub dark_bg: bool,
    pub show_contours: bool,
    /// Continuous animation phase driving streamline pulses (seconds-ish, monotonic).
    pub anim_phase: f32,
    /// Subtle atmospheric depth cue that fades distant geometry toward the backdrop.
    pub depth_fog: bool,
}

impl Default for DrawOptions {
    fn default() -> Self {
        Self {
            dark_bg: true,
            show_contours: true,
            anim_phase: 0.0,
            depth_fog: true,
        }
    }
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

/// Cached inputs needed to re-animate Lagrangian comet tracers without re-tracing streamlines.
///
/// Tracers advance in *physical* advection time along each streamline, so faster flow moves
/// visibly faster. The physical clock is derived from the (playback-speed scaled) visual clock
/// through `phys_per_visual`, and every streamline keeps its own release offset that is advanced
/// incrementally: changing the playback speed or re-tracing the streamlines never makes the
/// tracers jump.
struct ParticleLayer {
    enabled: bool,
    lines: Vec<Vec<StreamlinePoint>>,
    /// Normalised colour-bar coordinate per streamline vertex.
    line_colors: Vec<Vec<f32>>,
    v_min: f32,
    v_span: f32,
    head_r: f32,
    colormap: ColormapKind,
    /// Physical seconds between successive tracers released along one streamline.
    spacing_s: f32,
    /// Physical duration covered by a tracer tail.
    tail_s: f32,
    /// Physical seconds advanced per visual second at 1× playback.
    phys_per_visual: f32,
    max_per_line: usize,
    /// Grid spacing, used to pick the tail tessellation density.
    cell: f32,
    /// Per-streamline release clock in `[0, spacing_s)`.
    offsets: Vec<f32>,
    /// Visual clock value of the last update.
    clock: Option<f32>,
}

impl ParticleLayer {
    fn empty(colormap: ColormapKind) -> Self {
        Self {
            enabled: false,
            lines: Vec::new(),
            line_colors: Vec::new(),
            v_min: 0.0,
            v_span: 1.0,
            head_r: 0.0,
            colormap,
            spacing_s: 1.0,
            tail_s: 0.0,
            phys_per_visual: 0.0,
            max_per_line: 48,
            cell: 0.01,
            offsets: Vec::new(),
            clock: None,
        }
    }

    /// Advances the per-line release clocks to the visual time `anim_seconds`.
    fn advance(&mut self, anim_seconds: f32) {
        let dt_vis = match self.clock {
            Some(c) => {
                let d = anim_seconds - c;
                if d.is_finite() && (0.0..=1.0).contains(&d) {
                    d
                } else {
                    0.0
                }
            }
            None => 0.0,
        };
        self.clock = Some(anim_seconds);
        let spacing = self.spacing_s;
        if !(spacing.is_finite() && spacing > 0.0) {
            return;
        }
        if self.offsets.len() != self.lines.len() {
            self.offsets = (0..self.lines.len())
                .map(|i| ((i as f32) * 0.618_034).fract() * spacing)
                .collect();
        }
        let adv = dt_vis * self.phys_per_visual;
        if adv > 0.0 && adv.is_finite() {
            for o in &mut self.offsets {
                *o = (*o + adv).rem_euclid(spacing);
            }
        }
    }
}

pub struct SceneGeometryBuffers {
    /// Changes whenever the static (non-animated) layers are rebuilt.
    pub generation: u64,
    /// Changes whenever the animated tracer-particle layer is regenerated.
    pub particle_generation: u64,
    opaque_verts: Vec<GpuVertex>,
    opaque_indices: Vec<u32>,
    alpha_verts: Vec<GpuVertex>,
    alpha_indices: Vec<u32>,
    line_verts: Vec<GpuVertex>,
    particle_verts: Vec<GpuVertex>,
    particle_indices: Vec<u32>,
    particles: ParticleLayer,
    pub field_min: f32,
    pub field_max: f32,
    pub peak_pos: Option<[f32; 3]>,
    pub peak_value: f32,
    pub streamline_mesh: ColoredMesh,
    /// Physical seconds shown per visual second at 1× playback (≪ 1 = slow motion).
    pub phys_seconds_per_visual: f32,
    /// Number of tracer particles emitted by the last particle update.
    pub particle_count: usize,
    /// Slice streak texture: `[rate (tiles / visual s at u_max), tile size (m), enabled]`.
    slice_flow: [f32; 3],
}

impl SceneGeometryBuffers {
    /// `true` when the scene contains animated flow tracers that change every frame.
    pub fn has_animated_particles(&self) -> bool {
        self.particles.enabled && !self.particles.lines.is_empty()
    }

    /// Regenerates only the animated comet-tracer layer for a new animation phase.
    ///
    /// This is orders of magnitude cheaper than [`build_scene_geometry`]: streamlines are
    /// traced once per static rebuild and merely re-sampled here, so idle viewports can keep
    /// animating smoothly without re-running field evaluation, iso-surfacing or tessellation.
    ///
    /// `anim_seconds` is the visual animation clock (already scaled by the playback speed).
    pub fn update_particles(&mut self, anim_seconds: f32) {
        self.particles.advance(anim_seconds);
        if !self.has_animated_particles() && self.particle_verts.is_empty() {
            return;
        }
        self.particle_verts.clear();
        self.particle_indices.clear();
        self.particle_count = 0;
        if self.has_animated_particles() {
            self.particle_count = build_particle_layer(
                &mut self.particle_verts,
                &mut self.particle_indices,
                &self.particles,
            );
        }
        self.particle_generation = NEXT_GEOM_GEN.fetch_add(1, Ordering::Relaxed);
    }

    /// Carries the tracer release clocks over from the previous geometry so that a static
    /// rebuild (new field snapshot, re-traced streamlines) continues the animation seamlessly.
    pub fn inherit_animation_state(&mut self, prev: &SceneGeometryBuffers) {
        let spacing = self.particles.spacing_s;
        if let Some(c) = prev.particles.clock {
            self.particles.clock = Some(c);
        }
        if spacing.is_finite() && spacing > 0.0 {
            for (o, po) in self
                .particles
                .offsets
                .iter_mut()
                .zip(prev.particles.offsets.iter())
            {
                *o = po.rem_euclid(spacing);
            }
        }
    }

    /// Visual animation clock of the last particle update [s].
    pub fn anim_clock(&self) -> f32 {
        self.particles.clock.unwrap_or(0.0)
    }

    /// `true` when the slice plane carries the animated flow streak texture.
    pub fn has_animated_slice(&self) -> bool {
        self.slice_flow[2] > 0.5
    }

    /// Number of tracer particles currently emitted (for diagnostics / LOD readouts).
    pub fn particle_vertex_count(&self) -> usize {
        self.particle_verts.len()
    }
}

/// Emits all tracer comets for the layer's current clock; returns the number of tracers drawn.
fn build_particle_layer(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    layer: &ParticleLayer,
) -> usize {
    let spacing = layer.spacing_s;
    if !(spacing.is_finite() && spacing > 0.0) {
        return 0;
    }
    // Streamlines are independent: build groups of them in parallel, then splice the meshes.
    const GROUP: usize = 12;
    let groups: Vec<(Vec<GpuVertex>, Vec<u32>, usize)> = layer
        .lines
        .par_chunks(GROUP)
        .enumerate()
        .map(|(g, lines)| {
            let (mut verts, mut indices) = (Vec::new(), Vec::new());
            let n = build_tracers(&mut verts, &mut indices, layer, g * GROUP, lines);
            (verts, indices, n)
        })
        .collect();
    let mut emitted = 0usize;
    for (v, i, n) in groups {
        let base = verts.len() as u32;
        verts.extend_from_slice(&v);
        indices.extend(i.iter().map(|i| base + i));
        emitted += n;
    }
    emitted
}

/// Tracer comets of `lines`, which start at streamline number `first` of the layer.
fn build_tracers(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    layer: &ParticleLayer,
    first: usize,
    lines: &[Vec<StreamlinePoint>],
) -> usize {
    let spacing = layer.spacing_s;
    let head_r = layer.head_r;
    let mut emitted = 0usize;
    for (li, line) in (first..).zip(lines) {
        if line.len() < 6 {
            continue;
        }
        let total_t = line.last().map(|p| p.time_s).unwrap_or(0.0);
        if total_t.is_nan() || total_t <= 1e-5 {
            continue;
        }
        let colors = layer.line_colors.get(li).filter(|c| c.len() == line.len());
        let window = total_t.min(spacing * layer.max_per_line as f32);
        // Tracers fade in right after release and fade out before the end of their streamline
        let fade = (spacing * 0.75).min(window * 0.25).max(1e-6);
        let mut t = layer.offsets.get(li).copied().unwrap_or(0.0);
        while t < window {
            let life = smoothstep(0.0, fade, t) * smoothstep(0.0, fade, window - t);
            if life > 0.02 {
                let (lo, hi, f) = locate_streamline_time(line, t);
                let p0 = Vec3::from_array(line[lo].pos);
                let p1 = Vec3::from_array(line[hi].pos);
                let head_pos = p0.lerp(p1, f);
                let head_dir = (p1 - p0).normalize_or_zero();
                let head_spd = line[lo].speed + (line[hi].speed - line[lo].speed) * f;
                let nv_spd = ((head_spd - layer.v_min) / layer.v_span).clamp(0.0, 1.0);
                let nv_col = match colors {
                    Some(c) => (c[lo] + (c[hi] - c[lo]) * f).clamp(0.0, 1.0),
                    None => nv_spd,
                };
                let c = layer.colormap.sample(nv_col);
                // Bright, slightly whitened heads stand out against the colour-mapped tubes while
                // keeping the colour-bar hue; tails carry the plain colour-map value.
                let head_col = [
                    (c[0] * 0.45 + 0.55).min(1.0),
                    (c[1] * 0.45 + 0.55).min(1.0),
                    (c[2] * 0.45 + 0.55).min(1.0),
                    0.98 * life,
                ];
                let tail_base_col = [c[0], c[1], c[2], 1.0];
                // Faster tracers are slightly bolder and more opaque; tail length already
                // scales with speed because it spans a fixed physical duration.
                let r = head_r * (0.8 + 0.45 * nv_spd);
                let alpha = life * (0.55 + 0.45 * nv_spd);
                let tail_len = head_spd * layer.tail_s;
                let segs = ((tail_len / (layer.cell * 0.5).max(1e-6)).ceil() as usize).clamp(6, 24);
                push_comet_tail(
                    verts,
                    indices,
                    line,
                    t,
                    layer.tail_s,
                    r * 0.86,
                    tail_base_col,
                    alpha,
                    segs,
                );
                push_arrow_diamond(verts, indices, head_pos, head_dir, r, head_col, 3);
                emitted += 1;
            }
            t += spacing;
        }
    }
    emitted
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn is_wall(ct: u8) -> bool {
    ct == CELL_SOLID || ct == CELL_MOVING_WALL
}

/// Minimum/maximum of `|u|` over fluid cells without allocating a full scalar field.
fn fluid_speed_range(grid: &VoxelGrid, fields: &MacroFields) -> (f32, f32) {
    let (lo, hi) = grid
        .cell_type
        .par_iter()
        .zip(&fields.velocity)
        .with_min_len(16 * 1024)
        .filter(|(&ct, _)| !is_wall(ct))
        .map(|(_, v)| v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        .filter(|s| s.is_finite())
        .fold(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lo, hi), s| (lo.min(s), hi.max(s)),
        )
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    sanitize_range(lo.sqrt(), hi.max(0.0).sqrt())
}

/// Minimum/maximum of gauge pressure over fluid cells without allocating a full scalar field.
fn fluid_pressure_range(grid: &VoxelGrid, fields: &MacroFields) -> (f32, f32) {
    let (lo, hi) = finite_range(&fields.pressure_pa, |i| !is_wall(grid.cell_type[i]));
    sanitize_range(lo, hi)
}

fn sanitize_range(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if (hi - lo).abs() < 1e-6 {
        return (lo, lo + 1.0);
    }
    (lo, hi)
}

/// Rounds `raw` up to a "nice" 1 / 2 / 5 × 10ⁿ step for engineering grids and axis ticks.
pub fn nice_step(raw: f32) -> f32 {
    if !(raw.is_finite() && raw > 0.0) {
        return 1.0;
    }
    let exp = raw.log10().floor();
    let base = 10f32.powf(exp);
    let frac = raw / base;
    let nice = if frac <= 1.0 {
        1.0
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * base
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
    let fluid = project.domain.fluid();
    let nu_phys = fluid.kinematic_viscosity;
    let (scalar, auto_f_min, auto_f_max) =
        compute_scalar_field_full(settings.field, grid, fields, nu_phys, fluid.density);
    // Reuse the active field's range when it already is |u| / Δp instead of re-evaluating
    // (and re-allocating) whole-grid scalar fields every rebuild.
    let (auto_v_min, auto_v_max) = if settings.field == FieldKind::VelocityMag {
        (auto_f_min, auto_f_max)
    } else {
        fluid_speed_range(grid, fields)
    };
    let needs_pressure = settings.part_mode == PartShadeMode::PressureSurface
        && project
            .parts
            .iter()
            .any(|p| p.visible && matches!(p.role, kflow_model::PartRole::SolidObstacle { .. }));
    let (auto_p_min, auto_p_max) = if settings.field == FieldKind::Pressure {
        (auto_f_min, auto_f_max)
    } else if needs_pressure {
        fluid_pressure_range(grid, fields)
    } else {
        (0.0, 1.0)
    };
    let scale_ok = settings.scale_min.is_finite()
        && settings.scale_max.is_finite()
        && settings.scale_max > settings.scale_min + 1e-4;
    let (f_min, f_max) = if settings.scale_lock && scale_ok {
        (settings.scale_min, settings.scale_max)
    } else {
        (auto_f_min, auto_f_max)
    };
    let f_span = (f_max - f_min).abs().max(1e-6);
    let v_min = auto_v_min;
    let v_max = auto_v_max;
    let v_span = (v_max - v_min).abs().max(1e-6);
    let p_min = auto_p_min;
    let p_span = (auto_p_max - auto_p_min).abs().max(1e-6);

    let mut opaque_verts = Vec::new();
    let mut opaque_indices = Vec::new();
    let mut alpha_verts = Vec::new();
    let mut alpha_indices = Vec::new();
    let mut line_verts = Vec::new();

    // 0. Soft studio ground shadow beneath the domain (drawn first in the blended pass)
    if settings.show_domain_box {
        push_ground_shadow(
            &mut alpha_verts,
            &mut alpha_indices,
            project.domain.min,
            project.domain.max,
            settings.dark_background,
        );
    }

    // 1. CAD / Scene Parts (studio solid CAD or surface-pressure Cp mapping + crisp CAD crease edges)
    let crease_col = if settings.dark_background {
        [0.06, 0.08, 0.12, 0.52]
    } else {
        [0.14, 0.18, 0.24, 0.48]
    };
    for part in project.parts.iter().filter(|p| p.visible) {
        let selected = settings.selected_part_id == Some(part.id);

        // When VOF is active, render `LiquidRegion` only as an initial-state outline; live 3D water surface is rendered dynamically below.
        if matches!(
            part.role,
            kflow_model::PartRole::LiquidRegion | kflow_model::PartRole::SpeciesSource { .. }
        ) {
            let (blo, bhi) = part.shape.bounds();
            let col = if selected {
                [0.98, 0.74, 0.18, 1.0]
            } else if matches!(part.role, kflow_model::PartRole::LiquidRegion) {
                [0.18, 0.62, 0.96, 0.45]
            } else {
                [0.54, 0.86, 0.36, 0.55]
            };
            push_box_wireframe(&mut line_verts, blo, bhi, col);
            continue;
        }
        if matches!(part.role, kflow_model::PartRole::RotatingZoneMrf { .. }) {
            let (blo, bhi) = part.shape.bounds();
            let col = if selected {
                [0.98, 0.74, 0.18, 0.95]
            } else {
                [0.64, 0.42, 0.96, 0.60]
            };
            push_box_wireframe(&mut line_verts, blo, bhi, col);
        }

        let (pos_list, nrm_list, idx_list) = tessellate_part_shape(&part.shape);
        let is_solid = matches!(part.role, kflow_model::PartRole::SolidObstacle { .. });
        let translucent = settings.part_mode == PartShadeMode::TranslucentXray || !is_solid;
        let alpha = if matches!(part.role, kflow_model::PartRole::RotatingZoneMrf { .. }) {
            0.16
        } else if matches!(part.role, kflow_model::PartRole::AxialFan { .. }) {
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

        let shade = |(p, n): (&[f32; 3], &[f32; 3])| -> GpuVertex {
            let rgb = if settings.part_mode == PartShadeMode::PressureSurface && is_solid {
                // Sample fluid static gauge pressure just outside the obstacle surface along the outward normal
                let sample_pos = [
                    p[0] + n[0] * grid.dx * 0.85,
                    p[1] + n[1] * grid.dx * 0.85,
                    p[2] + n[2] * grid.dx * 0.85,
                ];
                let p_surf = sample_trilinear_scalar(grid, &fields.pressure_pa, sample_pos);
                let np = ((p_surf - p_min) / p_span).clamp(0.0, 1.0);
                let c = ColormapKind::Coolwarm.sample(np);
                [
                    0.82 * c[0] + 0.18 * base_rgb[0],
                    0.82 * c[1] + 0.18 * base_rgb[1],
                    0.82 * c[2] + 0.18 * base_rgb[2],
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

            GpuVertex {
                pos: *p,
                normal: *n,
                color: [final_rgb[0], final_rgb[1], final_rgb[2], alpha],
                uv: [0.0, 0.0],
                mode: 0,
            }
        };
        target_v.par_extend(
            pos_list
                .par_iter()
                .zip(&nrm_list)
                .with_min_len(4096)
                .map(shade),
        );
        target_i.extend(idx_list.iter().map(|i| base_idx + i));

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

    // 2. Cross-Section Colormap Slice Plane (mode = 2 with 2x sub-cell smooth contours)
    if settings.show_slice {
        let flow = settings
            .slice_flow_texture
            .then_some((fields.velocity.as_slice(), 1.0 / v_max.abs().max(1e-4)));
        append_slice_plane(
            &mut alpha_verts,
            &mut alpha_indices,
            &mut line_verts,
            grid,
            &scalar,
            f_min,
            f_span,
            settings,
            flow,
        );
    }

    // 2b. Optional 3D Velocity Vector Arrows on Active Slice Plane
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

    // 3. Live Dynamic 3D VOF Free-Surface Water Iso-Mesh (Taubin-smoothed glassy Fresnel water, mode = 5)
    if project.domain.multiphase_vof {
        let water_mesh = extract_isosurface_mesh(
            &fields.liquid_alpha,
            grid,
            0.5,
            [0.10, 0.56, 0.94, 0.78],
        );
        append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &water_mesh, 5);
    }

    // 4. Optional 3D Iso-Surface (Taubin-smoothed vortex core / high-speed jet / CO2 cloud)
    if settings.show_isosurface {
        let thresh = f_min + settings.iso_level_norm.clamp(0.05, 0.95) * f_span;
        let rgb = settings
            .colormap
            .sample(settings.iso_level_norm.clamp(0.0, 1.0));
        let iso_mesh =
            extract_isosurface_mesh(&scalar, grid, thresh, [rgb[0], rgb[1], rgb[2], 0.44]);
        append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &iso_mesh, 0);
    }

    // 5. Silky 3D Streamline Filaments (mode = 4 animated pulses) & Continuous Sub-Vertex Comet Streaks
    let mut streamline_mesh = ColoredMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        colors: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    // Reference advection time scale: a tracer at ~70 % of the peak speed crossing the domain.
    let [gnx, gny, gnz] = grid.dims;
    let l_ref = (gnx.max(gny).max(gnz) as f32 * grid.dx).max(1e-4);
    let u_ref = (v_max * 0.7).max(1e-3);
    let t_ref = l_ref / u_ref;
    let phys_per_visual = t_ref / VISUAL_CROSSING_SECONDS;

    let mut particle_layer = ParticleLayer::empty(settings.colormap);
    particle_layer.v_min = v_min;
    particle_layer.v_span = v_span;
    particle_layer.phys_per_visual = phys_per_visual;
    particle_layer.cell = grid.dx;
    if settings.show_streamlines || settings.show_particles {
        let lines = trace_streamlines(grid, fields, settings.streamline_count.clamp(8, 512));
        // Colour coordinate along each streamline: the active field (matches the colour bar)
        // or the local speed.
        let by_field = settings.trace_color_by_field;
        let color_value = |pos: [f32; 3], speed: f32| -> f32 {
            if by_field {
                ((sample_trilinear_scalar(grid, &scalar, pos) - f_min) / f_span).clamp(0.0, 1.0)
            } else {
                ((speed - v_min) / v_span).clamp(0.0, 1.0)
            }
        };
        if settings.show_streamlines && !lines.is_empty() {
            // Denser line sets get finer filaments so detail increases without clutter
            let density_k = (56.0 / lines.len().max(1) as f32).sqrt().clamp(0.55, 1.15);
            let radius = (grid.dx * 0.14 * density_k).max(0.0004);
            streamline_mesh = streamlines_to_tube_mesh(
                &lines,
                radius,
                v_min,
                v_max,
                settings.colormap,
            );
            if by_field {
                // Tube rings are emitted as consecutive groups of 8 vertices centred on the
                // streamline vertex: re-colour each ring from the active field at its centre.
                const RING: usize = 8;
                let n_rings = streamline_mesh.positions.len() / RING;
                for r in 0..n_rings {
                    let ring = &streamline_mesh.positions[r * RING..(r + 1) * RING];
                    let mut c = Vec3::ZERO;
                    for p in ring {
                        c += Vec3::from_array(*p);
                    }
                    c /= RING as f32;
                    let rgb = settings.colormap.sample(color_value(c.to_array(), 0.0));
                    for col in &mut streamline_mesh.colors[r * RING..(r + 1) * RING] {
                        col[0] = rgb[0];
                        col[1] = rgb[1];
                        col[2] = rgb[2];
                    }
                }
            }
            if settings.dark_background {
                for c in &mut streamline_mesh.colors {
                    let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    if luma < 0.28 {
                        let lift = (1.0 - luma / 0.28).clamp(0.0, 1.0);
                        c[0] = (c[0] + 0.16 * lift).min(1.0);
                        c[1] = (c[1] + 0.34 * lift).min(1.0);
                        c[2] = (c[2] + 0.58 * lift).min(1.0);
                    }
                }
            }
            append_colored_mesh(&mut alpha_verts, &mut alpha_indices, &streamline_mesh, 4);
        }

        if settings.show_particles && !lines.is_empty() {
            let density = if settings.particle_density.is_finite() {
                settings.particle_density.clamp(1.0, 60.0)
            } else {
                default_particle_density()
            };
            let mut spacing = t_ref / density;
            // Level of detail: cap tracers per streamline relative to the budget, then widen the
            // release spacing until the total fits.
            let budget = settings.particle_budget.clamp(64, 50_000) as f32;
            let n_lines = lines.len().max(1) as f32;
            let mut max_per_line = (budget / n_lines * 1.5).ceil().clamp(4.0, 48.0);
            let count_for = |spacing: f32, cap: f32| -> f32 {
                lines
                    .iter()
                    .map(|l| {
                        let tt = l.last().map(|p| p.time_s).unwrap_or(0.0);
                        if tt.is_finite() && tt > 0.0 {
                            (tt.min(spacing * cap) / spacing).ceil()
                        } else {
                            0.0
                        }
                    })
                    .sum()
            };
            for _ in 0..4 {
                let count = count_for(spacing, max_per_line);
                if count <= budget {
                    break;
                }
                spacing *= count / budget;
            }
            if count_for(spacing, max_per_line) > budget {
                max_per_line = (budget / n_lines).floor().max(1.0);
            }
            particle_layer.max_per_line = max_per_line as usize;
            particle_layer.enabled = true;
            particle_layer.head_r = (grid.dx * 0.23).max(0.0006);
            particle_layer.spacing_s = spacing;
            particle_layer.tail_s = settings.trail_length.clamp(0.02, 1.0) * t_ref;
            particle_layer.line_colors = lines
                .par_iter()
                .map(|l| l.iter().map(|p| color_value(p.pos, p.speed)).collect())
                .collect();
            particle_layer.lines = lines;
        }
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

    // 7. Automatic 3D Peak Fluid Field Beacon (highlights max of active scalar field in interior fluid)
    let [nx, ny, nz] = grid.dims;
    let slice = nx * ny;
    let plane_peak = |iz: usize| -> (f32, usize) {
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        for iy in 1..ny.saturating_sub(1) {
            let row = grid.idx(0, iy, iz);
            for i in row + 1..row + nx.saturating_sub(1) {
                if scalar[i] > best.0 && scalar[i].is_finite() && !is_wall(grid.cell_type[i]) {
                    best = (scalar[i], i);
                }
            }
        }
        best
    };
    let (best_val, best_idx) = (1..nz.saturating_sub(1))
        .into_par_iter()
        .with_min_len(4)
        .map(plane_peak)
        // First cell wins ties, independent of how the planes were split
        .reduce(
            || (f32::NEG_INFINITY, usize::MAX),
            |a, b| if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { b } else { a },
        );
    let best_pos = (best_idx != usize::MAX).then(|| {
        let (iz, rem) = (best_idx / slice, best_idx % slice);
        grid.cell_center(rem % nx, rem / nx, iz)
    });
    let pin_r = (grid.dx * 0.85).max(0.0018);
    let stem_h = (grid.dx * 3.0).max(0.0055);
    let peak_pos = if best_val.is_finite() && best_val > f_min + f_span * 0.05 {
        best_pos
    } else {
        None
    };
    if settings.show_peak {
        if let Some(hp) = peak_pos {
            let p = Vec3::from_array(hp);
            let peak_col = [1.0, 0.36, 0.18, 1.0];
            let crown_col = [1.0, 0.64, 0.20, 1.0];
            let arm = pin_r * 1.9;
            let crown_z = (p.z + stem_h * 1.6).max(project.domain.max[2] + grid.dx * 0.6);
            let crown = Vec3::new(p.x, p.y, crown_z);
            push_line(&mut line_verts, (p - Vec3::X * arm).to_array(), (p + Vec3::X * arm).to_array(), peak_col);
            push_line(&mut line_verts, (p - Vec3::Y * arm).to_array(), (p + Vec3::Y * arm).to_array(), peak_col);
            push_line(&mut line_verts, p.to_array(), crown.to_array(), crown_col);
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                p,
                Vec3::Z,
                pin_r * 0.72,
                peak_col,
                3,
            );
            push_arrow_diamond(
                &mut opaque_verts,
                &mut opaque_indices,
                crown,
                -Vec3::Z,
                pin_r * 0.92,
                peak_col,
                3,
            );
        }
    }

    // 8. 3D Virtual Anemometer / Pressure Monitor Probes & Click-to-Probe Reticle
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
    if let Some((a, b)) = settings.active_rake {
        let pa = Vec3::from_array(a);
        let pb = Vec3::from_array(b);
        let dir = (pb - pa).normalize_or_zero();
        let rake_col = [0.98, 0.32, 0.88, 1.0];
        let end_col = [0.24, 0.96, 1.0, 1.0];
        push_line(&mut line_verts, a, b, rake_col);
        push_arrow_diamond(
            &mut opaque_verts,
            &mut opaque_indices,
            pa,
            if dir.length_squared() > 0.1 { dir } else { Vec3::X },
            pin_r * 0.78,
            end_col,
            3,
        );
        push_arrow_diamond(
            &mut opaque_verts,
            &mut opaque_indices,
            pb,
            if dir.length_squared() > 0.1 { -dir } else { -Vec3::X },
            pin_r * 0.78,
            rake_col,
            3,
        );
        // Tick crosshairs at 25%, 50%, 75% along the Line Rake
        let perp = if dir.z.abs() < 0.85 {
            dir.cross(Vec3::Z).normalize_or_zero()
        } else {
            dir.cross(Vec3::X).normalize_or_zero()
        };
        let tick = pin_r * 1.1;
        for frac in [0.25f32, 0.50, 0.75] {
            let m = pa.lerp(pb, frac);
            push_line(
                &mut line_verts,
                (m - perp * tick).to_array(),
                (m + perp * tick).to_array(),
                [1.0, 0.74, 0.96, 0.90],
            );
        }
    }

    let mut out = SceneGeometryBuffers {
        generation: NEXT_GEOM_GEN.fetch_add(1, Ordering::Relaxed),
        particle_generation: 0,
        opaque_verts,
        opaque_indices,
        alpha_verts,
        alpha_indices,
        line_verts,
        particle_verts: Vec::new(),
        particle_indices: Vec::new(),
        particles: particle_layer,
        field_min: f_min,
        field_max: f_max,
        peak_pos,
        peak_value: if best_val.is_finite() { best_val } else { 0.0 },
        streamline_mesh,
        phys_seconds_per_visual: phys_per_visual,
        particle_count: 0,
        slice_flow: {
            let tile = grid.dx * 2.2;
            let on = settings.show_slice && settings.slice_flow_texture;
            [
                v_max.abs() * phys_per_visual / tile.max(1e-6),
                tile,
                if on { 1.0 } else { 0.0 },
            ]
        },
    };
    out.update_particles(anim_phase);
    out
}

fn append_colored_mesh(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    mesh: &ColoredMesh,
    mode: u32,
) {
    let base = verts.len() as u32;
    verts.extend((0..mesh.positions.len()).map(|i| GpuVertex {
        pos: mesh.positions[i],
        normal: mesh.normals[i],
        color: mesh.colors[i],
        uv: mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
        mode,
    }));
    indices.extend(mesh.indices.iter().map(|i| base + i));
}

/// Samples exact sub-vertex position, flow tangent, and local speed along a streamline at physical time `t_query`.
fn sample_streamline_at_time(line: &[StreamlinePoint], t_query: f32) -> (Vec3, Vec3, f32) {
    let n = line.len();
    if n == 0 {
        return (Vec3::ZERO, Vec3::X, 0.0);
    }
    if n == 1 || t_query <= line[0].time_s {
        let p0 = Vec3::from_array(line[0].pos);
        let dir = if n > 1 {
            (Vec3::from_array(line[1].pos) - p0).normalize_or_zero()
        } else {
            Vec3::X
        };
        return (p0, dir, line[0].speed);
    }
    let last = n - 1;
    if t_query >= line[last].time_s {
        let p1 = Vec3::from_array(line[last].pos);
        let dir = (p1 - Vec3::from_array(line[last - 1].pos)).normalize_or_zero();
        return (p1, dir, line[last].speed);
    }
    let (lo, hi, f) = locate_streamline_time(line, t_query);
    let p0 = Vec3::from_array(line[lo].pos);
    let p1 = Vec3::from_array(line[hi].pos);
    let pos = p0.lerp(p1, f);
    let dir = (p1 - p0).normalize_or_zero();
    let spd = line[lo].speed + (line[hi].speed - line[lo].speed) * f;
    (pos, dir, spd)
}

/// Bracketing vertex indices `(lo, hi)` and blend factor for physical time `t_query` (`len >= 2`).
fn locate_streamline_time(line: &[StreamlinePoint], t_query: f32) -> (usize, usize, f32) {
    let last = line.len().saturating_sub(1);
    if last == 0 {
        return (0, 0, 0.0);
    }
    let hi = line.partition_point(|pt| pt.time_s < t_query).clamp(1, last);
    let lo = hi - 1;
    let dt = (line[hi].time_s - line[lo].time_s).max(1e-6);
    let f = ((t_query - line[lo].time_s) / dt).clamp(0.0, 1.0);
    (lo, hi, f)
}

/// Emits a sleek 4-sided tapered luminous comet wake trailing smoothly along exact streamline curvature.
#[allow(clippy::too_many_arguments)]
fn push_comet_tail(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    line: &[StreamlinePoint],
    t_head: f32,
    tail_dt: f32,
    max_radius: f32,
    base_col: [f32; 4],
    alpha_scale: f32,
    segs: usize,
) {
    const SIDES: usize = 4;
    let segs = segs.max(2);
    if tail_dt <= 1e-6 || t_head <= 1e-6 {
        return;
    }
    let t_start = (t_head - tail_dt).max(0.0);
    let span = t_head - t_start;
    if span <= 1e-6 {
        return;
    }

    let base_v = verts.len() as u32;
    let mut prev_up = Vec3::Z;
    let mut rings = 0u32;
    let circle: [(f32, f32); SIDES] = std::array::from_fn(|k| {
        let ang = (k as f32) * std::f32::consts::TAU / (SIDES as f32);
        (ang.cos(), ang.sin())
    });

    for s_idx in 0..=segs {
        let u = s_idx as f32 / segs as f32; // 0 = far tail tip, 1 = just behind droplet head
        let t_q = t_start + span * u;
        let (pos, tangent, _) = sample_streamline_at_time(line, t_q);
        if tangent.length_squared() < 1e-4 {
            continue;
        }
        let mut up = prev_up - tangent * prev_up.dot(tangent);
        if up.length_squared() < 1e-4 {
            let fb = if tangent.z.abs() < 0.85 { Vec3::Z } else { Vec3::X };
            up = fb - tangent * fb.dot(tangent);
        }
        up = up.normalize_or_zero();
        let right = tangent.cross(up).normalize_or_zero();
        up = right.cross(tangent).normalize_or_zero();
        prev_up = up;

        // Smooth needle-thin wake widening toward head with bright core fade-in
        let r = max_radius * (0.14 + 0.86 * u * u);
        let alpha = 0.82 * u * u * alpha_scale;
        let lift = 0.35 * u;
        let col = [
            (base_col[0] + (1.0 - base_col[0]) * lift).min(1.0),
            (base_col[1] + (1.0 - base_col[1]) * lift).min(1.0),
            (base_col[2] + (1.0 - base_col[2]) * lift).min(1.0),
            alpha,
        ];

        for (cos, sin) in circle {
            let n = right * cos + up * sin;
            verts.push(GpuVertex {
                pos: (pos + n * r).to_array(),
                normal: n.to_array(),
                color: col,
                uv: [u, 0.0],
                mode: 3,
            });
        }
        rings += 1;
    }

    for r in 0..rings.saturating_sub(1) {
        let r0 = base_v + r * (SIDES as u32);
        let r1 = r0 + (SIDES as u32);
        for s in 0..(SIDES as u32) {
            let sn = (s + 1) % (SIDES as u32);
            indices.extend_from_slice(&[r0 + s, r1 + s, r1 + sn]);
            indices.extend_from_slice(&[r0 + s, r1 + sn, r0 + sn]);
        }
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
    flow: Option<(&[[f32; 3]], f32)>,
) {
    let [nx, ny, nz] = grid.dims;
    let dx = grid.dx;
    let pos_norm = settings.slice_pos.clamp(0.0, 1.0);
    // Mode 7 = slice with animated flow streaks: the (otherwise unused, constant) slice normal
    // carries the normalised in-plane velocity `[a, b]` plus the slice axis code.
    let slice_mode = if flow.is_some() { 7 } else { 2 };
    let sample_plane_vel = |fx: f32, fy: f32, fz: f32, axis: usize| -> [f32; 3] {
        let Some((vel, inv_vmax)) = flow else {
            let mut n = [0.0; 3];
            n[axis] = 1.0;
            return n;
        };
        let x0 = (fx.floor().max(0.0) as usize).min(nx.saturating_sub(1));
        let y0 = (fy.floor().max(0.0) as usize).min(ny.saturating_sub(1));
        let z0 = (fz.floor().max(0.0) as usize).min(nz.saturating_sub(1));
        let x1 = (x0 + 1).min(nx.saturating_sub(1));
        let y1 = (y0 + 1).min(ny.saturating_sub(1));
        let z1 = (z0 + 1).min(nz.saturating_sub(1));
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        let mut w_sum = 0.0f32;
        let mut v = Vec3::ZERO;
        for &(cz, wz) in &[(z0, 1.0 - tz), (z1, tz)] {
            for &(cy, wy) in &[(y0, 1.0 - ty), (y1, ty)] {
                for &(cx, wx) in &[(x0, 1.0 - tx), (x1, tx)] {
                    let w = wx * wy * wz;
                    let idx = grid.idx(cx, cy, cz);
                    if w > 0.0 && grid.cell_type[idx] != CELL_SOLID {
                        w_sum += w;
                        v += Vec3::from_array(vel[idx]) * w;
                    }
                }
            }
        }
        if w_sum < 1e-6 {
            return [0.0, 0.0, axis as f32];
        }
        let v = v / w_sum * inv_vmax;
        let (a, b) = match axis {
            0 => (v.y, v.z),
            1 => (v.x, v.z),
            _ => (v.x, v.y),
        };
        [a.clamp(-1.5, 1.5), b.clamp(-1.5, 1.5), axis as f32]
    };
    let alpha = settings.slice_opacity.clamp(0.15, 0.98);

    // Fluid-aware trilinear sampling prevents solid-cell zero bleeding while yielding silky 2x contours
    let sample_fluid_color = |fx: f32, fy: f32, fz: f32| -> ([f32; 4], [f32; 2]) {
        let ix_n = (fx.round() as isize).clamp(0, nx as isize - 1) as usize;
        let iy_n = (fy.round() as isize).clamp(0, ny as isize - 1) as usize;
        let iz_n = (fz.round() as isize).clamp(0, nz as isize - 1) as usize;
        let near_idx = grid.idx(ix_n, iy_n, iz_n);
        if grid.cell_type[near_idx] == CELL_SOLID {
            return ([0.14, 0.17, 0.22, alpha * 0.45], [0.0, 1.0]);
        }

        let x0 = (fx.floor() as usize).min(nx.saturating_sub(1));
        let y0 = (fy.floor() as usize).min(ny.saturating_sub(1));
        let z0 = (fz.floor() as usize).min(nz.saturating_sub(1));
        let x1 = (x0 + 1).min(nx.saturating_sub(1));
        let y1 = (y0 + 1).min(ny.saturating_sub(1));
        let z1 = (z0 + 1).min(nz.saturating_sub(1));
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let mut w_sum = 0.0f32;
        let mut v_sum = 0.0f32;
        let xs = [(x0, 1.0 - tx), (x1, tx)];
        let ys = [(y0, 1.0 - ty), (y1, ty)];
        let zs = [(z0, 1.0 - tz), (z1, tz)];
        for &(cz, wz) in &zs {
            for &(cy, wy) in &ys {
                for &(cx, wx) in &xs {
                    let w = wx * wy * wz;
                    if w <= 0.0 {
                        continue;
                    }
                    let idx = grid.idx(cx, cy, cz);
                    if grid.cell_type[idx] != CELL_SOLID {
                        w_sum += w;
                        v_sum += scalar[idx] * w;
                    }
                }
            }
        }
        let val = if w_sum > 1e-6 {
            v_sum / w_sum
        } else {
            scalar[near_idx]
        };
        let s = ((val - f_min) / f_span).clamp(0.0, 1.0);
        let rgb = settings.colormap.sample(s);
        ([rgb[0], rgb[1], rgb[2], alpha], [s, 0.0])
    };

    // In-plane axes `(a, b)`; `a` runs fastest. Two vertices per cell in both directions.
    let axis = settings.slice_axis.index();
    let (a, b) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let depth = pos_norm * grid.dims[axis].saturating_sub(1) as f32;
    let (na, nb) = (2 * grid.dims[a] - 1, 2 * grid.dims[b] - 1);
    let base = verts.len() as u32;
    let world = |k: usize, f: f32| grid.origin[k] + (f + 0.5) * dx;

    let mut plane = vec![GpuVertex::zeroed(); na * nb];
    plane
        .par_chunks_mut(na)
        .enumerate()
        .with_min_len(8)
        .for_each(|(ib, row)| {
            for (ia, v) in row.iter_mut().enumerate() {
                let mut f = [depth; 3];
                f[a] = ia as f32 * 0.5;
                f[b] = ib as f32 * 0.5;
                let (color, uv) = sample_fluid_color(f[0], f[1], f[2]);
                *v = GpuVertex {
                    pos: std::array::from_fn(|k| world(k, f[k])),
                    normal: sample_plane_vel(f[0], f[1], f[2], axis),
                    color,
                    uv,
                    mode: slice_mode,
                };
            }
        });
    verts.extend_from_slice(&plane);
    indices.reserve((na - 1) * (nb - 1) * 6);
    for ib in 0..nb - 1 {
        for ia in 0..na - 1 {
            let i00 = base + (ib * na + ia) as u32;
            let (i10, i01) = (i00 + 1, i00 + na as u32);
            indices.extend_from_slice(&[i00, i10, i01 + 1, i00, i01 + 1, i01]);
        }
    }

    let corner = |ua: usize, ub: usize| {
        let mut p = [world(axis, depth); 3];
        p[a] = grid.origin[a] + (ua * grid.dims[a]) as f32 * dx;
        p[b] = grid.origin[b] + (ub * grid.dims[b]) as f32 * dx;
        p
    };
    push_polyline(
        lines,
        &[corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1), corner(0, 0)],
        [0.24, 0.88, 0.86, 0.92],
    );
}

/// Renders fine 3D velocity vector arrows sampled smoothly across the active cross-section slice plane.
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

    let stride = (nx.max(ny).max(nz) / 18).clamp(2, 5);
    let max_len = dx * (stride as f32) * 0.90;

    let mut emit_cell = |ix: usize, iy: usize, iz: usize| {
        let idx = grid.idx(ix, iy, iz);
        if grid.cell_type[idx] == CELL_SOLID {
            return;
        }
        let v = Vec3::from_array(fields.velocity[idx]);
        let spd = v.length();
        if spd < v_max * 0.025 {
            return;
        }
        let norm = (spd / v_max).clamp(0.0, 1.0);
        let dir = v / spd;
        let len = max_len * (0.24 + 0.76 * norm.sqrt());
        let p0 = Vec3::from_array(grid.cell_center(ix, iy, iz));
        let rgb = settings.colormap.sample(norm);
        let lift = 0.20 * norm;
        let col = [
            (rgb[0] + (1.0 - rgb[0]) * lift).min(1.0),
            (rgb[1] + (1.0 - rgb[1]) * lift).min(1.0),
            (rgb[2] + (1.0 - rgb[2]) * lift).min(1.0),
            0.48 + 0.52 * norm,
        ];
        push_cone_arrow(verts, indices, lines, p0, dir, len, dx * 0.22, col);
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
            // Subdivide each face into 6×6 quads so PressureSurface gradients render silky-smooth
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
            for tri in indices.iter() {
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
            (vertices.to_vec(), normals, flat_idx)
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

/// Engineering floor grid on "nice" 1/2/5 metric spacing with brighter major lines,
/// extending a little beyond the domain footprint and fading out radially so the scene
/// sits on a soft studio ground instead of a hard-edged lattice.
fn push_floor_grid(lines: &mut Vec<GpuVertex>, min: [f32; 3], max: [f32; 3], dark: bool) {
    let (minor_rgb, major_rgb) = if dark {
        ([0.20, 0.26, 0.35], [0.30, 0.38, 0.50])
    } else {
        ([0.62, 0.67, 0.75], [0.48, 0.54, 0.64])
    };
    let sx = (max[0] - min[0]).max(1e-6);
    let sy = (max[1] - min[1]).max(1e-6);
    let step = nice_step(sx.max(sy) / 12.0);
    if !(step.is_finite() && step > 0.0) {
        return;
    }
    let cx = 0.5 * (min[0] + max[0]);
    let cy = 0.5 * (min[1] + max[1]);
    let ext = 0.5 * sx.max(sy) * 1.45;
    let z = min[2];
    let x0 = ((cx - ext) / step).floor() as i64;
    let x1 = ((cx + ext) / step).ceil() as i64;
    let y0 = ((cy - ext) / step).floor() as i64;
    let y1 = ((cy + ext) / step).ceil() as i64;
    // Guard against pathological domains producing millions of lines
    if (x1 - x0) > 400 || (y1 - y0) > 400 {
        return;
    }
    const SEGS: usize = 10;
    let fade = |x: f32, y: f32| -> f32 {
        let dx = (x - cx) / ext;
        let dy = (y - cy) / ext;
        let r = (dx * dx + dy * dy).sqrt();
        (1.0 - r).clamp(0.0, 1.0).powf(0.8)
    };
    let mut emit = |a: [f32; 2], b: [f32; 2], major: bool| {
        let rgb = if major { major_rgb } else { minor_rgb };
        let base_a = if major { 0.62 } else { 0.36 };
        for k in 0..SEGS {
            let t0 = k as f32 / SEGS as f32;
            let t1 = (k + 1) as f32 / SEGS as f32;
            let p0 = [a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0];
            let p1 = [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1];
            let f0 = fade(p0[0], p0[1]);
            let f1 = fade(p1[0], p1[1]);
            if f0 <= 0.01 && f1 <= 0.01 {
                continue;
            }
            lines.push(GpuVertex {
                pos: [p0[0], p0[1], z],
                normal: [0.0, 0.0, 1.0],
                color: [rgb[0], rgb[1], rgb[2], base_a * f0],
                uv: [0.0, 0.0],
                mode: 1,
            });
            lines.push(GpuVertex {
                pos: [p1[0], p1[1], z],
                normal: [0.0, 0.0, 1.0],
                color: [rgb[0], rgb[1], rgb[2], base_a * f1],
                uv: [0.0, 0.0],
                mode: 1,
            });
        }
    };
    for i in x0..=x1 {
        let x = i as f32 * step;
        emit([x, cy - ext], [x, cy + ext], i.rem_euclid(5) == 0);
    }
    for j in y0..=y1 {
        let y = j as f32 * step;
        emit([cx - ext, y], [cx + ext, y], j.rem_euclid(5) == 0);
    }

    // RGB XYZ axis triad at domain min corner (doubled offset strokes read bolder under MSAA)
    let span = ((max[0] - min[0]).min(max[1] - min[1])) * 0.16;
    let off = span * 0.012;
    for d in [0.0, off] {
        let o = [min[0] + d, min[1] + d, min[2] + d];
        push_line(lines, o, [o[0] + span, o[1], o[2]], [0.96, 0.30, 0.30, 1.0]);
        push_line(lines, o, [o[0], o[1] + span, o[2]], [0.28, 0.88, 0.44, 1.0]);
        push_line(lines, o, [o[0], o[1], o[2] + span], [0.28, 0.64, 0.98, 1.0]);
    }
}

/// Large soft radial contact-shadow quad under the domain (mode 6, shaded in `viewport.wgsl`).
fn push_ground_shadow(
    verts: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    dark: bool,
) {
    let sx = (max[0] - min[0]).max(1e-6);
    let sy = (max[1] - min[1]).max(1e-6);
    let cx = 0.5 * (min[0] + max[0]);
    let cy = 0.5 * (min[1] + max[1]);
    let ext = 0.5 * sx.max(sy) * 1.5;
    // Sit a hair below the floor grid to avoid z-fighting with grid lines
    let z = min[2] - 1e-4 * sx.max(sy);
    let col = if dark {
        [0.0, 0.0, 0.0, 0.38]
    } else {
        [0.22, 0.27, 0.36, 0.20]
    };
    let base = verts.len() as u32;
    for (u, v) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        verts.push(GpuVertex {
            pos: [cx + u * ext, cy + v * ext, z],
            normal: [0.0, 0.0, 1.0],
            color: col,
            uv: [u * (ext / (0.5 * sx)), v * (ext / (0.5 * sy))],
            mode: 6,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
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
            FaceBoundary::VelocityInlet { velocity } => {
                let d = Vec3::from_array(*velocity).normalize_or_zero();
                let d = if d.length_squared() > 0.1 { d } else { inward_n };
                (d, [0.16, 0.86, 0.96, 1.0], true)
            }
            FaceBoundary::VolumeFlowInlet { .. } | FaceBoundary::AblWindInlet { .. } => {
                (inward_n, [0.18, 0.92, 0.78, 1.0], true)
            }
            FaceBoundary::MovingWall { velocity } => {
                let d = Vec3::from_array(*velocity).normalize_or_zero();
                if d.length_squared() < 0.05 {
                    continue;
                }
                (d, [0.76, 0.56, 0.98, 0.95], false)
            }
            FaceBoundary::PressureOutlet { .. } | FaceBoundary::OpenVent => {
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

/// Persistent, growable vertex/index buffers for the per-frame animated particle layer.
/// Re-used across frames via `queue.write_buffer` instead of allocating new GPU buffers.
struct DynamicMeshBuffers {
    generation: u64,
    vb: Option<wgpu::Buffer>,
    vb_cap: u64,
    ib: Option<wgpu::Buffer>,
    ib_cap: u64,
    count: u32,
}

impl DynamicMeshBuffers {
    fn new() -> Self {
        Self {
            generation: 0,
            vb: None,
            vb_cap: 0,
            ib: None,
            ib_cap: 0,
            count: 0,
        }
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        verts: &[GpuVertex],
        indices: &[u32],
        generation: u64,
    ) {
        self.generation = generation;
        self.count = indices.len() as u32;
        if verts.is_empty() || indices.is_empty() {
            self.count = 0;
            return;
        }
        let vb_bytes: &[u8] = bytemuck::cast_slice(verts);
        let ib_bytes: &[u8] = bytemuck::cast_slice(indices);
        let grow = |need: u64| (need.next_power_of_two()).max(64 * 1024);
        if self.vb.is_none() || (vb_bytes.len() as u64) > self.vb_cap {
            self.vb_cap = grow(vb_bytes.len() as u64);
            self.vb = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vp particle vbuf"),
                size: self.vb_cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if self.ib.is_none() || (ib_bytes.len() as u64) > self.ib_cap {
            self.ib_cap = grow(ib_bytes.len() as u64);
            self.ib = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vp particle ibuf"),
                size: self.ib_cap,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let (Some(vb), Some(ib)) = (&self.vb, &self.ib) {
            queue.write_buffer(vb, 0, vb_bytes);
            queue.write_buffer(ib, 0, ib_bytes);
        }
    }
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
    particle_buffers: DynamicMeshBuffers,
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
            particle_buffers: DynamicMeshBuffers::new(),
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
        anim_phase: f32,
    ) {
        self.draw_region(
            device,
            queue,
            color_view,
            (width, height),
            (width, height),
            camera,
            geom,
            DrawOptions {
                dark_bg,
                show_contours,
                anim_phase,
                depth_fog: true,
            },
        );
    }

    /// Renders into the top-left `region` sub-rectangle of a (possibly larger, size-bucketed)
    /// `target` texture. The projection aspect ratio follows the *region*, so callers can keep
    /// a texture allocation across small window resizes without stretching the image.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_region(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        target: (u32, u32),
        region: (u32, u32),
        camera: &OrbitCamera,
        geom: &SceneGeometryBuffers,
        opts: DrawOptions,
    ) {
        let w = target.0.max(1);
        let h = target.1.max(1);
        let rw = region.0.clamp(1, w);
        let rh = region.1.clamp(1, h);
        let aspect = rw as f32 / rh as f32;
        let dark_bg = opts.dark_bg;
        let eye = camera.eye();
        // Rich studio sRGB palette (converted to linear inside viewport.wgsl)
        let (bg_top, bg_bot) = if dark_bg {
            ([0.105, 0.135, 0.190, 1.0], [0.034, 0.046, 0.072, 1.0])
        } else {
            ([0.972, 0.978, 0.988, 1.0], [0.842, 0.870, 0.912, 1.0])
        };
        let fog_start = camera.distance * 0.85;
        let fog_end = camera.distance * 3.2;

        let u_cam = CameraUniform {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            light_dir: [0.52, -0.60, 0.80, opts.anim_phase],
            bg_top,
            bg_bottom: bg_bot,
            viewport_params: [
                rw as f32,
                rh as f32,
                if opts.show_contours { 1.0 } else { 0.0 },
                if dark_bg { 1.0 } else { 0.0 },
            ],
            fog_params: [
                fog_start,
                fog_end.max(fog_start + 1e-4),
                if opts.depth_fog {
                    if dark_bg {
                        0.55
                    } else {
                        0.45
                    }
                } else {
                    0.0
                },
                0.0,
            ],
            flow_params: [
                geom.anim_clock(),
                geom.slice_flow[0],
                geom.slice_flow[1],
                geom.slice_flow[2],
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

        if self.particle_buffers.generation != geom.particle_generation {
            self.particle_buffers.upload(
                device,
                queue,
                &geom.particle_verts,
                &geom.particle_indices,
                geom.particle_generation,
            );
        }

        let (Some(targets), Some(meshes)) =
            (self.cached_targets.as_ref(), self.cached_meshes.as_ref())
        else {
            return;
        };
        let particles = &self.particle_buffers;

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

            if (rw, rh) != (w, h) {
                rpass.set_viewport(0.0, 0.0, rw as f32, rh as f32, 0.0, 1.0);
                rpass.set_scissor_rect(0, 0, rw, rh);
            }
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

            if particles.count > 0 {
                if let (Some(vb), Some(ib)) = (&particles.vb, &particles.ib) {
                    rpass.set_pipeline(&self.alpha_pipeline);
                    rpass.set_vertex_buffer(0, vb.slice(..));
                    rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..particles.count, 0, 0..1);
                }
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
        0.35,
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

#[cfg(test)]
mod tests {
    use super::*;
    use kflow_solver::SimulationEngine;

    fn wind_tunnel_scene() -> (Project, SimulationEngine) {
        let project = kflow_model::preset_by_id("wind_tunnel");
        let mut engine = SimulationEngine::new_cpu(&project);
        engine.step_n(60);
        (project, engine)
    }

    fn head_positions(geom: &SceneGeometryBuffers) -> Vec<[f32; 3]> {
        // Comet heads are the 6-vertex diamonds; their first vertex is the tip.
        geom.particle_verts
            .iter()
            .filter(|v| v.mode == 3 && v.uv == [0.0, 0.0])
            .map(|v| v.pos)
            .collect()
    }

    #[test]
    fn tracers_emitted_within_budget() {
        let (project, engine) = wind_tunnel_scene();
        let settings = ViewportSettings::default();
        let geom = build_scene_geometry(&project, engine.grid(), engine.fields(), &settings, 0.0);
        assert!(geom.has_animated_particles());
        let heads = geom.particle_count;
        assert!(heads > 50, "expected visible tracers, got {heads}");
        // The LOD loop keeps the count near the budget (ceil() per line adds at most one each)
        assert!(heads <= settings.particle_budget + geom.particles.lines.len());
        eprintln!("tracers = {heads}, lines = {}", geom.particles.lines.len());
        assert!(geom.phys_seconds_per_visual > 0.0 && geom.phys_seconds_per_visual.is_finite());
    }

    #[test]
    fn tracers_freeze_without_clock_advance_and_move_slowly_in_slow_motion() {
        let (project, engine) = wind_tunnel_scene();
        let settings = ViewportSettings::default();
        let mut geom =
            build_scene_geometry(&project, engine.grid(), engine.fields(), &settings, 10.0);
        let a = head_positions(&geom);
        geom.update_particles(10.0);
        assert_eq!(a, head_positions(&geom), "no clock advance must not move tracers");

        // A tiny visual step (e.g. 0.05× playback for one 60 Hz frame) moves heads by a small
        // fraction of a grid cell, i.e. slow motion is smooth rather than jumpy.
        geom.update_particles(10.0 + 0.05 / 60.0);
        let b = head_positions(&geom);
        if a.len() == b.len() {
            let max_move = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (Vec3::from_array(*p) - Vec3::from_array(*q)).length())
                .fold(0.0f32, f32::max);
            assert!(max_move < engine.grid().dx, "moved {max_move} m in one slow-motion frame");
        }
    }

    #[test]
    fn rebuild_inherits_tracer_clock() {
        let (project, engine) = wind_tunnel_scene();
        let settings = ViewportSettings::default();
        let mut old = build_scene_geometry(&project, engine.grid(), engine.fields(), &settings, 3.0);
        old.update_particles(3.2);
        let mut new = build_scene_geometry(&project, engine.grid(), engine.fields(), &settings, 3.2);
        new.inherit_animation_state(&old);
        new.update_particles(3.2);
        assert_eq!(head_positions(&old), head_positions(&new));
    }
}

/// The pictures of an engineering report: `(caption, view, camera)`.
///
/// The first one shows the scene as `camera` sees it.
pub fn report_views(
    project: &Project,
    view: &ViewportSettings,
    camera: &OrbitCamera,
    ko: bool,
) -> Vec<(&'static str, ViewportSettings, OrbitCamera)> {
    let mut shots = Vec::with_capacity(4);
    let mut cam_iso = camera.clone();
    cam_iso.fit_bounds(project.domain.min, project.domain.max);
    cam_iso.set_standard_view("iso");

    // 1. 3D Isometric Velocity Streamlines (using user's live camera or clean iso)
    let mut vs1 = view.clone();
    vs1.dark_background = false;
    vs1.show_streamlines = !project.domain.multiphase_vof;
    vs1.show_slice = true;
    shots.push((
            if ko {
                "1. 3D 현재 뷰포트 · 유선 및 유동 분포"
            } else {
                "1. 3D Isometric Streamlines & Flow Distribution"
            },
            vs1.clone(),
            camera.clone(),
    ));

    // 2. Side Section: Temperature CHT (if thermal) or Static Pressure
    let mut vs2 = vs1.clone();
    vs2.slice_axis = SliceAxis::Y;
    vs2.slice_pos = 0.5;
    vs2.show_streamlines = false;
    vs2.show_contours = true;
    if project.domain.thermal_enabled {
        vs2.field = FieldKind::TemperatureC;
        vs2.colormap = ColormapKind::Inferno;
    } else {
        vs2.field = FieldKind::Pressure;
        vs2.colormap = ColormapKind::Coolwarm;
        vs2.part_mode = PartShadeMode::PressureSurface;
    }
    let mut cam_front = cam_iso.clone();
    cam_front.set_standard_view("front");
    shots.push((
            if project.domain.thermal_enabled {
                if ko {
                    "2. 측면 중심 단면 · 온도 및 고체 복합열전달 (°C)"
                } else {
                    "2. Side Center Section — Temperature & CHT (°C)"
                }
            } else if ko {
                "2. 측면 중심 단면 · 정압 분포 및 표면 압력 (Pa)"
            } else {
                "2. Side Center Section — Static & Surface Pressure (Pa)"
            },
            vs2,
            cam_front.clone(),
    ));

    // 3. Top Horizontal Plan Slice (Wake & Circulation)
    let mut vs3 = vs1.clone();
    vs3.slice_axis = SliceAxis::Z;
    vs3.slice_pos = 0.5;
    vs3.field = FieldKind::VelocityMag;
    vs3.colormap = ColormapKind::Turbo;
    vs3.show_vectors = true;
    vs3.show_streamlines = false;
    let mut cam_top = cam_iso.clone();
    cam_top.set_standard_view("top");
    shots.push((
            if ko {
                "3. 상면 수평 단면 · 유속 벡터 및 후류 재순환"
            } else {
                "3. Top Plan Section — Velocity Vectors & Wake"
            },
            vs3,
            cam_top.clone(),
    ));

    // 4. Cross-Flow X Slice (Downstream Wake / Vorticity)
    let mut vs4 = vs1.clone();
    vs4.slice_axis = SliceAxis::X;
    vs4.slice_pos = 0.65;
    vs4.field = FieldKind::Vorticity;
    vs4.colormap = ColormapKind::Viridis;
    vs4.show_contours = true;
    let mut cam_right = cam_iso;
    cam_right.set_standard_view("right");
    shots.push((
            if ko {
                "4. 하류 횡단면 (X=65%) · 와도(Vorticity) 및 이차 유동"
            } else {
                "4. Downstream Cross-Section (X=65%) — Vorticity & Swirl"
            },
            vs4,
            cam_right.clone(),
    ));
    shots
}
