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
    /// Samples in `averages.bin`.
    #[serde(default)]
    avg_samples: u32,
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
                avg_samples: fields.avg_samples,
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
            // Solver fields hardly compress, so a higher level would only cost time
            let fast = opts.compression_level(Some(1));
            let mut write_f32s = |name: &str, data: &[f32]| -> Result<(), String> {
                zip.start_file(name, fast).map_err(|e| e.to_string())?;
                zip.write_all(bytemuck::cast_slice(data))
                    .map_err(|e| e.to_string())
            };
            write_f32s("fields.bin", &packed)?;
            if project.domain.thermal_enabled && fields.temperature_c.len() == total {
                write_f32s("temperature.bin", &fields.temperature_c)?;
            }
            if fields.avg_samples > 0
                && fields.mean_velocity.len() == total
                && fields.mean_pressure_pa.len() == total
                && fields.vel_m2.len() == total
            {
                // [mean ux, uy, uz, mean p, m2] per cell
                let averages: Vec<f32> = (0..total)
                    .flat_map(|i| {
                        let [x, y, z] = fields.mean_velocity[i];
                        [x, y, z, fields.mean_pressure_pa[i], fields.vel_m2[i]]
                    })
                    .collect();
                write_f32s("averages.bin", &averages)?;
            }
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
    // Reads an array of exactly `count` numbers
    let mut read_f32s = |name: &str, count: usize| -> Option<Vec<f32>> {
        let mut entry = archive.by_name(name).ok()?;
        if entry.size() != 4 * count as u64 {
            return None;
        }
        let mut data = vec![0.0f32; count];
        entry.read_exact(bytemuck::cast_slice_mut(&mut data)).ok()?;
        Some(data)
    };
    let Some(packed) = read_f32s("fields.bin", total * 8) else {
        return Ok((project, None));
    };
    let temperature_c = read_f32s("temperature.bin", total)
        .unwrap_or_else(|| vec![project.domain.ambient_temp_c; total]);
    let averages = (meta.avg_samples > 0)
        .then(|| read_f32s("averages.bin", total * 5))
        .flatten();

    let column = |k: usize| packed.iter().skip(k).step_by(8).copied().collect::<Vec<f32>>();
    let velocity: Vec<[f32; 3]> = packed.chunks_exact(8).map(|c| [c[0], c[1], c[2]]).collect();
    let pressure_pa = column(3);

    let avg_samples = averages.as_ref().map_or(0, |_| meta.avg_samples);
    let (mean_velocity, mean_pressure_pa, vel_m2) = match &averages {
        Some(a) => (
            a.chunks_exact(5).map(|c| [c[0], c[1], c[2]]).collect(),
            a.iter().skip(3).step_by(5).copied().collect(),
            a.iter().skip(4).step_by(5).copied().collect::<Vec<f32>>(),
        ),
        None => (velocity.clone(), pressure_pa.clone(), vec![0.0; total]),
    };
    let vel_rms = vel_m2
        .iter()
        .map(|m2| (m2.max(0.0) / (3.0 * avg_samples.max(1) as f32)).sqrt())
        .collect();
    let fields = MacroFields {
        dims: meta.dims,
        origin: meta.origin,
        dx: meta.dx,
        velocity,
        pressure_pa,
        eddy_viscosity: column(4),
        air_age_s: column(5),
        liquid_alpha: column(6),
        species_ppm: column(7),
        temperature_c,
        mean_velocity,
        mean_pressure_pa,
        vel_rms,
        vel_m2,
        avg_samples,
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
