//! Repeatable performance + bit-exactness probe for the solver and scene builder.
//!
//! ```text
//! cargo run --release -p kflow-render --example perf_baseline -- [cpu|gpu] [case ...]
//! ```
//! Every row prints wall-clock costs and an FNV-1a hash of the resulting fields, so two builds can
//! be compared for speed *and* for identical physics.

use std::time::Instant;

use kflow_model::{preset_by_id, GridPreset, Project, SolverBackendPref, SolverPrecisionMode};
use kflow_render::{build_scene_geometry, render_headless_png, OrbitCamera, ViewportSettings};
use kflow_solver::{FieldKind, SimulationEngine};

fn fnv(h: &mut u64, bits: u32) {
    for b in bits.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_scalar(v: &[f32]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    v.iter().for_each(|x| fnv(&mut h, x.to_bits()));
    (h ^ (h >> 32)) as u32
}

fn hash_vec3(v: &[[f32; 3]]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    v.iter().flatten().for_each(|x| fnv(&mut h, x.to_bits()));
    (h ^ (h >> 32)) as u32
}

struct Case {
    id: &'static str,
    preset: &'static str,
    grid: GridPreset,
    high: bool,
    steps: usize,
}

const CASES: &[Case] = &[
    Case {
        id: "wind",
        preset: "wind_tunnel",
        grid: GridPreset::Standard,
        high: false,
        steps: 40,
    },
    Case {
        id: "wind27",
        preset: "wind_tunnel",
        grid: GridPreset::Standard,
        high: true,
        steps: 20,
    },
    Case {
        id: "fan",
        preset: "axial_fan_duct",
        grid: GridPreset::Standard,
        high: false,
        steps: 40,
    },
    Case {
        id: "dam",
        preset: "dam_break_tank",
        grid: GridPreset::Standard,
        high: false,
        steps: 30,
    },
    Case {
        id: "room",
        preset: "room_ventilation",
        grid: GridPreset::Standard,
        high: false,
        steps: 30,
    },
    Case {
        id: "urban",
        preset: "urban_wind",
        grid: GridPreset::Standard,
        high: false,
        steps: 30,
    },
    Case {
        id: "windfine",
        preset: "wind_tunnel",
        grid: GridPreset::Fine,
        high: false,
        steps: 10,
    },
];

fn median_ms(n: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..n)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let gpu = args.first().is_some_and(|a| a == "gpu");
    let wanted: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
    println!(
        "{:<9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}  hashes u/p/nut/age/alpha/ppm/T/rms F",
        "case", "cells", "build", "step", "MLUPS", "summary", "scene", "iso"
    );
    for c in CASES
        .iter()
        .filter(|c| wanted.is_empty() || wanted.contains(&c.id))
    {
        let mut p: Project = preset_by_id(c.preset);
        p.domain.grid_preset = c.grid;
        if c.high {
            p.domain.precision_mode = SolverPrecisionMode::HighPrecisionFp32;
        }
        p.domain.backend_pref = if gpu {
            SolverBackendPref::AutoGpu
        } else {
            SolverBackendPref::Cpu
        };
        let t0 = Instant::now();
        let mut e = SimulationEngine::new(&p, None);
        let build = t0.elapsed().as_secs_f64() * 1e3;
        let cells = e.grid().dims.iter().product::<usize>();
        // Same cadence as the interactive app: small batches with a visual sync after each one.
        let batch = 5usize;
        let t0 = Instant::now();
        for _ in 0..c.steps / batch {
            e.step_n_fast(batch, true);
        }
        let step = t0.elapsed().as_secs_f64() * 1e3 / c.steps as f64;
        let summary = median_ms(5, || {
            std::hint::black_box(e.summary(&p));
        });
        let vs = ViewportSettings::default();
        let scene = median_ms(3, || {
            std::hint::black_box(build_scene_geometry(&p, e.grid(), e.fields(), &vs, 0.0));
        });
        let mut iso_vs = ViewportSettings::default();
        iso_vs.show_isosurface = true;
        iso_vs.show_streamlines = false;
        iso_vs.field = FieldKind::QCriterion;
        let iso = median_ms(3, || {
            std::hint::black_box(build_scene_geometry(&p, e.grid(), e.fields(), &iso_vs, 0.0));
        });
        // `KFLOW_PERF_PNG=<dir>` also renders both scenes for a visual before/after comparison.
        if let Ok(dir) = std::env::var("KFLOW_PERF_PNG") {
            let mut cam = OrbitCamera::default();
            cam.fit_bounds(p.domain.min, p.domain.max);
            for (name, vs) in [("scene", &vs), ("iso", &iso_vs)] {
                match render_headless_png(&p, e.grid(), e.fields(), vs, &cam, 1280, 800) {
                    Ok(png) => std::fs::write(format!("{dir}/{}_{name}.png", c.id), png)
                        .expect("KFLOW_PERF_PNG must be a writable directory"),
                    Err(err) => eprintln!("{} {name}: {err}", c.id),
                }
            }
        }
        let f = e.fields();
        println!(
            "{:<9} {:>9} {:>8.1} {:>8.2} {:>8.2} {:>8.2} {:>8.1} {:>8.1}  {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} [{:.6e} {:.6e} {:.6e}] {}",
            c.id, cells, build, step, cells as f64 / step / 1e3, summary, scene, iso,
            hash_vec3(&f.velocity), hash_scalar(&f.pressure_pa), hash_scalar(&f.eddy_viscosity),
            hash_scalar(&f.air_age_s), hash_scalar(&f.liquid_alpha), hash_scalar(&f.species_ppm),
            hash_scalar(&f.temperature_c), hash_scalar(&f.vel_rms),
            f.aero_force_n[0], f.aero_force_n[1], f.aero_force_n[2],
            e.backend_label(),
        );
    }
}
