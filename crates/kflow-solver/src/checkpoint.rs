//! Compressed `.kflow` Checkpoint Persistence & Instant Restart (Pure Fluid CFD).
//!
//! Embeds full 3D solved fluid fields (`fields.bin` + `checkpoint_meta.json`) inside the standard
//! `.kflow` ZIP container alongside `manifest.json` and `project.json`.

use std::io::{Cursor, Read, Write};
use std::path::Path;

use kflow_model::Project;
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::CompressionMethod;

use crate::{MacroFields, ResidualPoint, SimulationEngine};

/// Single time-series sample of all virtual anemometer/flow probe speeds (`|u|` in m/s).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeHistoryPoint {
    pub step: u64,
    pub sim_time_s: f32,
    /// `(probe_id, speed_m_s)` pairs sampled at this step.
    pub readings: Vec<(u64, f32)>,
}

/// Restored simulation state extracted from a `.kflow` checkpoint archive.
#[derive(Clone, Debug)]
pub struct LoadedCheckpoint {
    pub fields: MacroFields,
    pub step_count: u64,
    pub history: Vec<ResidualPoint>,
    pub probe_history: Vec<ProbeHistoryPoint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CheckpointMeta {
    format_version: u32,
    dims: [usize; 3],
    origin: [f32; 3],
    dx: f32,
    step_count: u64,
    sim_time_s: f32,
    aero_force_n: [f32; 3],
    #[serde(default)]
    history: Vec<ResidualPoint>,
    #[serde(default)]
    probe_history: Vec<ProbeHistoryPoint>,
}

/// Serializes project + full solved 3D fluid simulation state into `.kflow` ZIP bytes.
pub fn save_checkpoint_bytes(
    project: &Project,
    engine: &SimulationEngine,
) -> Result<Vec<u8>, String> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .last_modified_time(zip::DateTime::default());

        let has_checkpoint = engine.step_count() > 0;
        let manifest = serde_json::json!({
            "format": "kflow",
            "version": 2,
            "mode": "fluid_only",
            "has_checkpoint": has_checkpoint,
            "generator": format!("KFlow {}", env!("CARGO_PKG_VERSION")),
        });
        zip.start_file("manifest.json", opts)
            .map_err(|e| e.to_string())?;
        let m_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        zip.write_all(&m_bytes).map_err(|e| e.to_string())?;

        zip.start_file("project.json", opts)
            .map_err(|e| e.to_string())?;
        let p_bytes = serde_json::to_vec_pretty(project).map_err(|e| e.to_string())?;
        zip.write_all(&p_bytes).map_err(|e| e.to_string())?;

        if has_checkpoint {
            let fields = engine.fields();
            let meta = CheckpointMeta {
                format_version: 2,
                dims: fields.dims,
                origin: fields.origin,
                dx: fields.dx,
                step_count: engine.step_count(),
                sim_time_s: fields.sim_time_s,
                aero_force_n: fields.aero_force_n,
                history: engine.history.clone(),
                probe_history: engine.probe_history.clone(),
            };
            zip.start_file("checkpoint_meta.json", opts)
                .map_err(|e| e.to_string())?;
            let meta_bytes = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
            zip.write_all(&meta_bytes).map_err(|e| e.to_string())?;

            // Pack 8 f32 scalars per cell: [ux, uy, uz, p, nut, age, alpha, species]
            let total = fields.dims[0] * fields.dims[1] * fields.dims[2];
            let mut packed = Vec::<f32>::with_capacity(total * 8);
            for i in 0..total {
                let v = fields.velocity[i];
                packed.push(v[0]);
                packed.push(v[1]);
                packed.push(v[2]);
                packed.push(fields.pressure_pa[i]);
                packed.push(fields.eddy_viscosity[i]);
                packed.push(fields.air_age_s[i]);
                packed.push(fields.liquid_alpha[i]);
                packed.push(fields.species_ppm[i]);
            }
            zip.start_file("fields.bin", opts)
                .map_err(|e| e.to_string())?;
            let raw_bytes: &[u8] = bytemuck::cast_slice(&packed);
            zip.write_all(raw_bytes).map_err(|e| e.to_string())?;
        }

        zip.finish().map_err(|e| e.to_string())?;
    }
    Ok(cursor.into_inner())
}

/// Atomically writes a `.kflow` project + checkpoint archive to disk.
pub fn save_checkpoint_file(
    path: &Path,
    project: &Project,
    engine: &SimulationEngine,
) -> Result<(), String> {
    let bytes = save_checkpoint_bytes(project, engine)?;
    let tmp = path.with_extension("kflow.part");
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Loads a `.kflow` archive (or raw JSON) and restores embedded 3D fluid checkpoint fields if matching.
pub fn load_checkpoint_bytes(bytes: &[u8]) -> Result<(Project, Option<LoadedCheckpoint>), String> {
    let project = Project::load_bytes(bytes)?;
    if !bytes.starts_with(b"PK") {
        return Ok((project, None));
    }

    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let meta: CheckpointMeta = match archive.by_name("checkpoint_meta.json") {
        Ok(entry) => {
            if entry.size() > (64 << 20) {
                return Ok((project, None));
            }
            let mut buf = Vec::new();
            entry
                .take(64 << 20)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            match serde_json::from_slice(&buf) {
                Ok(m) => m,
                Err(_) => return Ok((project, None)),
            }
        }
        Err(_) => return Ok((project, None)),
    };

    let (expected_dims, _) = project.domain.resolved_grid();
    if meta.dims != expected_dims {
        return Ok((project, None));
    }

    let total = meta.dims[0] * meta.dims[1] * meta.dims[2];
    let expected_bytes = total * 8 * std::mem::size_of::<f32>();
    let raw_bytes = match archive.by_name("fields.bin") {
        Ok(entry) => {
            if entry.size() as usize != expected_bytes || entry.size() > (512 << 20) {
                return Ok((project, None));
            }
            let mut buf = Vec::with_capacity(expected_bytes);
            entry
                .take(512 << 20)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            buf
        }
        Err(_) => return Ok((project, None)),
    };

    if raw_bytes.len() != expected_bytes {
        return Ok((project, None));
    }

    let mut velocity = Vec::with_capacity(total);
    let mut pressure_pa = Vec::with_capacity(total);
    let mut eddy_viscosity = Vec::with_capacity(total);
    let mut air_age_s = Vec::with_capacity(total);
    let mut liquid_alpha = Vec::with_capacity(total);
    let mut species_ppm = Vec::with_capacity(total);

    for chunk in raw_bytes.chunks_exact(8 * 4) {
        let f = |k: usize| -> f32 {
            let b = [
                chunk[k * 4],
                chunk[k * 4 + 1],
                chunk[k * 4 + 2],
                chunk[k * 4 + 3],
            ];
            f32::from_le_bytes(b)
        };
        velocity.push([f(0), f(1), f(2)]);
        pressure_pa.push(f(3));
        eddy_viscosity.push(f(4));
        air_age_s.push(f(5));
        liquid_alpha.push(f(6));
        species_ppm.push(f(7));
    }

    let mean_velocity = velocity.clone();
    let mean_pressure_pa = pressure_pa.clone();
    let fields = MacroFields {
        dims: meta.dims,
        origin: meta.origin,
        dx: meta.dx,
        velocity,
        pressure_pa,
        eddy_viscosity,
        air_age_s,
        liquid_alpha,
        species_ppm,
        temperature_c: vec![project.domain.ambient_temp_c; total],
        mean_velocity,
        mean_pressure_pa,
        vel_rms: vec![0.0; total],
        vel_m2: vec![0.0; total],
        avg_samples: 0,
        aero_force_n: meta.aero_force_n,
        sim_time_s: meta.sim_time_s,
    };

    Ok((
        project,
        Some(LoadedCheckpoint {
            fields,
            step_count: meta.step_count,
            history: meta.history,
            probe_history: meta.probe_history,
        }),
    ))
}

/// Reads a `.kflow` file from disk, returning the `Project` and optional restored checkpoint.
pub fn load_checkpoint_file(path: &Path) -> Result<(Project, Option<LoadedCheckpoint>), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    load_checkpoint_bytes(&bytes)
}
