//! Playback speed, slow-motion replay recording and persisted visualization preferences.

use std::path::PathBuf;

use kflow_model::Language;
use kflow_render::ViewportSettings;
use kflow_solver::MacroFields;
use serde::{Deserialize, Serialize};

use crate::ui::UiState;

/// One-click playback speed presets (× of the standard viewing speed).
pub const SPEED_PRESETS: [f32; 6] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
/// Continuous playback speed range offered by the slider.
pub const SPEED_MIN: f32 = 0.02;
pub const SPEED_MAX: f32 = 4.0;
/// Default speed: slow enough to follow individual tracers comfortably.
pub const DEFAULT_SPEED: f32 = 0.5;

/// Clamps a playback speed into the supported range (NaN-safe).
pub fn clamp_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(SPEED_MIN, SPEED_MAX)
    } else {
        DEFAULT_SPEED
    }
}

/// Next preset above (`faster = true`) or below the current speed.
pub fn step_speed(current: f32, faster: bool) -> f32 {
    let cur = clamp_speed(current);
    if faster {
        SPEED_PRESETS
            .iter()
            .copied()
            .find(|&p| p > cur * 1.001)
            .unwrap_or(SPEED_MAX.min(cur * 2.0))
    } else {
        SPEED_PRESETS
            .iter()
            .rev()
            .copied()
            .find(|&p| p < cur * 0.999)
            .unwrap_or(SPEED_MIN.max(cur * 0.5))
    }
}

/// Compact human label such as `0.05×`, `0.5×`, `1×`, `2×`.
pub fn fmt_speed(speed: f32) -> String {
    let s = clamp_speed(speed);
    if (s - s.round()).abs() < 1e-3 {
        format!("{}×", s.round() as i32)
    } else if s < 0.1 {
        format!("{s:.2}×")
    } else {
        let t = format!("{s:.2}");
        format!("{}×", t.trim_end_matches('0').trim_end_matches('.'))
    }
}

/// "1/N of real time" readout for the physical slow-motion factor.
pub fn fmt_realtime(factor: f32, ko: bool) -> String {
    if !(factor.is_finite() && factor > 0.0) {
        return "—".into();
    }
    if factor >= 0.95 {
        if ko {
            format!("실제의 {factor:.1}배")
        } else {
            format!("{factor:.1}× real time")
        }
    } else {
        let n = 1.0 / factor;
        let n_txt = if n >= 100.0 {
            format!("{:.0}", (n / 10.0).round() * 10.0)
        } else {
            format!("{n:.0}")
        };
        if ko {
            format!("실제의 1/{n_txt}")
        } else {
            format!("1/{n_txt} real time")
        }
    }
}

/// A recorded solver field snapshot for slow-motion replay.
pub struct RecordedFrame {
    pub step: u64,
    pub fields: MacroFields,
}

/// Memory-bounded ring of field snapshots covering the whole run.
///
/// When the ring is full every other frame is dropped and the capture interval doubles, so the
/// timeline always spans from the start of the run to now with gradually coarser resolution.
/// Replay between two snapshots is linearly interpolated for smooth slow motion.
pub struct FrameRecorder {
    frames: Vec<RecordedFrame>,
    budget_bytes: usize,
    interval: u64,
    blend: Option<MacroFields>,
    blend_key: Option<(usize, u32)>,
}

impl FrameRecorder {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            frames: Vec::new(),
            budget_bytes: budget_bytes.max(1 << 20),
            interval: 1,
            blend: None,
            blend_key: None,
        }
    }

    pub fn clear(&mut self, base_interval: u64) {
        self.frames.clear();
        self.interval = base_interval.max(1);
        self.blend_key = None;
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Solver steps between consecutive captures.
    pub fn interval(&self) -> u64 {
        self.interval
    }

    pub fn step_at(&self, index: usize) -> Option<u64> {
        self.frames.get(index).map(|f| f.step)
    }

    pub fn last_step(&self) -> Option<u64> {
        self.frames.last().map(|f| f.step)
    }

    fn capacity_for(&self, fields: &MacroFields) -> usize {
        let cells = fields.velocity.len().max(1);
        // Core velocity (3 × f32) + 5 primary scalar fields + any allocated thermal / Welford buffers
        let aux_floats = fields.temperature_c.len()
            + fields.mean_velocity.len() * 3
            + fields.mean_pressure_pa.len()
            + fields.vel_rms.len()
            + fields.vel_m2.len();
        let bytes = (cells * (3 + 5) + aux_floats) * std::mem::size_of::<f32>();
        (self.budget_bytes / bytes.max(1)).clamp(8, 600)
    }

    /// First solver step that is due for the next capture.
    pub fn next_due_step(&self) -> u64 {
        self.frames.last().map_or(0, |f| f.step + self.interval)
    }

    /// Records `fields` when at least `interval` steps passed since the previous capture.
    pub fn maybe_capture(&mut self, step: u64, fields: &MacroFields) -> bool {
        let restarted = self.frames.last().is_some_and(|last| step < last.step);
        if !restarted && step < self.next_due_step() {
            return false;
        }
        self.push(step, fields.clone());
        true
    }

    /// Appends an already copied frame, thinning the timeline when the memory budget is used up.
    pub fn push(&mut self, step: u64, fields: MacroFields) {
        if self.frames.last().is_some_and(|last| step < last.step) {
            // Solver was reset underneath us: start a fresh timeline
            let base = self.interval;
            self.clear(base);
        }
        let cap = self.capacity_for(&fields);
        if self.frames.len() >= cap {
            let mut i = 0usize;
            self.frames.retain(|_| {
                let keep = i.is_multiple_of(2);
                i += 1;
                keep
            });
            self.interval = self.interval.saturating_mul(2);
            self.blend_key = None;
        }
        self.frames.push(RecordedFrame { step, fields });
    }

    /// Solver steps between the frames bracketing replay position `pos`.
    pub fn step_gap_at(&self, pos: f32) -> u64 {
        let i = pos.max(0.0).floor() as usize;
        match (self.frames.get(i), self.frames.get(i + 1)) {
            (Some(a), Some(b)) => b.step.saturating_sub(a.step).max(1),
            _ => self.interval.max(1),
        }
    }

    /// Interpolated step number at replay position `pos`.
    pub fn step_at_pos(&self, pos: f32) -> u64 {
        let i = pos.max(0.0).floor() as usize;
        let f = pos - i as f32;
        match (self.frames.get(i), self.frames.get(i + 1)) {
            (Some(a), Some(b)) => a.step + ((b.step - a.step) as f32 * f).round() as u64,
            (Some(a), None) => a.step,
            _ => 0,
        }
    }

    /// Field snapshot at fractional replay position `pos` (linearly blended between frames).
    pub fn fields_at(&mut self, pos: f32) -> Option<&MacroFields> {
        if self.frames.is_empty() {
            return None;
        }
        let max_i = self.frames.len() - 1;
        let pos = if pos.is_finite() { pos.clamp(0.0, max_i as f32) } else { max_i as f32 };
        let i = (pos.floor() as usize).min(max_i);
        let f = pos - i as f32;
        if i == max_i || f < 1e-3 {
            return Some(&self.frames[i].fields);
        }
        if f > 0.999 {
            return Some(&self.frames[i + 1].fields);
        }
        // Quantise the blend factor so repeated queries for the same position reuse the buffer
        let key = (i, (f * 4096.0) as u32);
        if self.blend_key != Some(key) {
            let a = &self.frames[i].fields;
            let b = &self.frames[i + 1].fields;
            let dst = self.blend.get_or_insert_with(|| a.clone());
            lerp_fields(dst, a, b, f);
            self.blend_key = Some(key);
        }
        self.blend.as_ref()
    }
}

fn lerp_scalar(dst: &mut Vec<f32>, a: &[f32], b: &[f32], f: f32) {
    dst.clear();
    if a.len() == b.len() {
        dst.extend(a.iter().zip(b).map(|(x, y)| x + (y - x) * f));
    } else {
        dst.extend_from_slice(a);
    }
}

fn lerp_vec3(dst: &mut Vec<[f32; 3]>, a: &[[f32; 3]], b: &[[f32; 3]], f: f32) {
    dst.clear();
    if a.len() == b.len() {
        dst.extend(a.iter().zip(b).map(|(x, y)| {
            [
                x[0] + (y[0] - x[0]) * f,
                x[1] + (y[1] - x[1]) * f,
                x[2] + (y[2] - x[2]) * f,
            ]
        }));
    } else {
        dst.extend_from_slice(a);
    }
}

fn lerp_fields(dst: &mut MacroFields, a: &MacroFields, b: &MacroFields, f: f32) {
    dst.dims = a.dims;
    dst.origin = a.origin;
    dst.dx = a.dx;
    lerp_vec3(&mut dst.velocity, &a.velocity, &b.velocity, f);
    lerp_scalar(&mut dst.pressure_pa, &a.pressure_pa, &b.pressure_pa, f);
    lerp_scalar(&mut dst.eddy_viscosity, &a.eddy_viscosity, &b.eddy_viscosity, f);
    lerp_scalar(&mut dst.air_age_s, &a.air_age_s, &b.air_age_s, f);
    lerp_scalar(&mut dst.liquid_alpha, &a.liquid_alpha, &b.liquid_alpha, f);
    lerp_scalar(&mut dst.species_ppm, &a.species_ppm, &b.species_ppm, f);
    lerp_scalar(&mut dst.temperature_c, &a.temperature_c, &b.temperature_c, f);
    lerp_vec3(&mut dst.mean_velocity, &a.mean_velocity, &b.mean_velocity, f);
    lerp_scalar(
        &mut dst.mean_pressure_pa,
        &a.mean_pressure_pa,
        &b.mean_pressure_pa,
        f,
    );
    lerp_scalar(&mut dst.vel_rms, &a.vel_rms, &b.vel_rms, f);
    dst.avg_samples = a.avg_samples
        + ((b.avg_samples as f32 - a.avg_samples as f32) * f).round().max(0.0) as u32;
    for k in 0..3 {
        dst.aero_force_n[k] = a.aero_force_n[k] + (b.aero_force_n[k] - a.aero_force_n[k]) * f;
    }
    dst.sim_time_s = a.sim_time_s + (b.sim_time_s - a.sim_time_s) * f;
}

fn default_speed() -> f32 {
    DEFAULT_SPEED
}

fn default_true() -> bool {
    true
}

/// Persisted visualization & playback preferences (`view_prefs.json` next to the updater prefs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewPrefs {
    #[serde(default = "default_speed")]
    pub playback_speed: f32,
    #[serde(default = "default_true")]
    pub sync_solver_speed: bool,
    #[serde(default)]
    pub particle_density: Option<f32>,
    #[serde(default)]
    pub trail_length: Option<f32>,
    #[serde(default)]
    pub streamline_count: Option<usize>,
    #[serde(default = "default_true")]
    pub slice_flow_texture: bool,
    #[serde(default = "default_true")]
    pub trace_color_by_field: bool,
    #[serde(default)]
    pub lang: Language,
    #[serde(default = "default_true")]
    pub dark: bool,
    #[serde(default = "default_true")]
    pub easy_mode: bool,
}

impl Default for ViewPrefs {
    fn default() -> Self {
        Self {
            playback_speed: DEFAULT_SPEED,
            sync_solver_speed: true,
            particle_density: None,
            trail_length: None,
            streamline_count: None,
            slice_flow_texture: true,
            trace_color_by_field: true,
            lang: Language::default(),
            dark: true,
            easy_mode: true,
        }
    }
}

fn view_prefs_path() -> PathBuf {
    kflow_updater::prefs::prefs_path().with_file_name("view_prefs.json")
}

impl ViewPrefs {
    pub fn load() -> Self {
        std::fs::read_to_string(view_prefs_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let p = view_prefs_path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, json);
        }
    }

    pub fn capture(state: &UiState, view: &ViewportSettings) -> Self {
        Self {
            playback_speed: state.playback_speed,
            sync_solver_speed: state.sync_solver_speed,
            particle_density: Some(view.particle_density),
            trail_length: Some(view.trail_length),
            streamline_count: Some(view.streamline_count),
            slice_flow_texture: view.slice_flow_texture,
            trace_color_by_field: view.trace_color_by_field,
            lang: state.lang,
            dark: state.dark,
            easy_mode: state.easy_mode,
        }
    }

    pub fn apply(&self, state: &mut UiState, view: &mut ViewportSettings) {
        state.playback_speed = clamp_speed(self.playback_speed);
        state.sync_solver_speed = self.sync_solver_speed;
        if let Some(d) = self.particle_density.filter(|d| d.is_finite()) {
            view.particle_density = d.clamp(1.0, 40.0);
        }
        if let Some(t) = self.trail_length.filter(|t| t.is_finite()) {
            view.trail_length = t.clamp(0.02, 0.6);
        }
        if let Some(n) = self.streamline_count {
            view.streamline_count = n.clamp(16, 256);
        }
        view.slice_flow_texture = self.slice_flow_texture;
        view.trace_color_by_field = self.trace_color_by_field;
        state.lang = self.lang;
        state.dark = self.dark;
        view.dark_background = self.dark;
        state.easy_mode = self.easy_mode;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_of_older_versions_still_load() {
        let old: ViewPrefs = serde_json::from_str(r#"{"playback_speed":2.0}"#).unwrap();
        assert_eq!(old.playback_speed, 2.0);
        assert!(old.lang == Language::Ko && old.dark && old.easy_mode);

        let prefs = ViewPrefs { lang: Language::En, dark: false, easy_mode: false, ..old };
        let (mut state, mut view) = (UiState::default(), ViewportSettings::default());
        prefs.apply(&mut state, &mut view);
        assert!(state.lang == Language::En && !state.dark && !state.easy_mode);
        assert!(!view.dark_background);
        assert_eq!(ViewPrefs::capture(&state, &view).lang, Language::En);
    }

    fn fields(n: usize, v: f32) -> MacroFields {
        MacroFields {
            dims: [n, 1, 1],
            origin: [0.0; 3],
            dx: 1.0,
            velocity: vec![[v, 0.0, 0.0]; n],
            pressure_pa: vec![v; n],
            eddy_viscosity: vec![0.0; n],
            air_age_s: vec![0.0; n],
            liquid_alpha: vec![0.0; n],
            species_ppm: vec![0.0; n],
            temperature_c: Vec::new(),
            mean_velocity: Vec::new(),
            mean_pressure_pa: Vec::new(),
            vel_rms: Vec::new(),
            vel_m2: Vec::new(),
            avg_samples: 0,
            aero_force_n: [0.0; 3],
            sim_time_s: v,
        }
    }

    #[test]
    fn speed_presets_step_and_format() {
        assert_eq!(step_speed(0.5, true), 1.0);
        assert_eq!(step_speed(0.5, false), 0.25);
        assert_eq!(step_speed(0.05, false), 0.025);
        assert_eq!(step_speed(2.0, true), 4.0);
        assert_eq!(fmt_speed(0.05), "0.05×");
        assert_eq!(fmt_speed(0.25), "0.25×");
        assert_eq!(fmt_speed(0.5), "0.5×");
        assert_eq!(fmt_speed(1.0), "1×");
        assert_eq!(clamp_speed(f32::NAN), DEFAULT_SPEED);
    }

    #[test]
    fn recorder_decimates_and_interpolates() {
        // Minimum 1 MiB budget → 32 frames of a 1024-cell grid (32 B per cell)
        let mut rec = FrameRecorder::new(0);
        rec.clear(1);
        for step in 0..200u64 {
            rec.maybe_capture(step, &fields(1024, step as f32));
        }
        assert!(rec.len() <= 32, "len {}", rec.len());
        assert!(rec.len() >= 16, "decimation keeps half the frames, len {}", rec.len());
        assert!(rec.interval() > 1);
        assert_eq!(rec.step_at(0), Some(0), "timeline keeps the start of the run");

        let (s0, s1) = (rec.step_at(0).unwrap() as f32, rec.step_at(1).unwrap() as f32);
        let mid = rec.fields_at(0.5).unwrap();
        assert!((mid.velocity[0][0] - 0.5 * (s0 + s1)).abs() < 1e-3);
    }

    #[test]
    fn recorder_restarts_after_solver_reset() {
        let mut rec = FrameRecorder::new(64 << 20);
        rec.clear(2);
        rec.maybe_capture(0, &fields(10, 0.0));
        rec.maybe_capture(4, &fields(10, 1.0));
        assert_eq!(rec.len(), 2);
        rec.maybe_capture(0, &fields(10, 0.0));
        assert_eq!(rec.len(), 1);
    }
}
