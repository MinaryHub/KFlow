#![recursion_limit = "256"]
//! Model Context Protocol (MCP) Server & Command Dispatcher for KFlow.
//!
//! Supports:
//! - Live GUI synchronization over `bridge.json` when the KFlow desktop app is open
//! - Seamless standalone headless CFD + GPU/CPU viewport execution when KFlow is not open
//! - Stdio JSON-RPC 2.0 (`kflow-mcp`) and Streamable HTTP (`kflow-mcp --http 127.0.0.1:8095`)

pub mod bridge;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;

use base64::Engine as _;
use bridge::BridgeClient;
use kflow_kreate::{read_kreate_or_cad_file, KreateBridgeClient};
use kflow_model::{
    builtin_fluids, list_presets, preset_by_id, FaceBoundary, FaceId, GridPreset, Language,
    PartRole, PartShape, PartThermalMode, Project, SolverBackendPref, TurbulenceModel,
};
use kflow_render::{
    build_scene_geometry, render_headless_png, OrbitCamera, PartShadeMode, SliceAxis,
    ViewportSettings,
};
use kflow_solver::{
    export_colored_mesh_obj, export_grid_study_csv, export_markdown_report, export_slice_csv,
    export_sweep_csv, export_vtk, load_checkpoint_file, probe_at_point,
    run_grid_independence_study, run_parametric_sweep, save_checkpoint_file, ColormapKind,
    FieldKind, SimulationEngine, SweepParam,
};
use serde_json::{json, Value};

pub const PROTOCOL_VERSION: &str = "2025-06-18";
const KNOWN_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "\
KFlow is an expert-grade 3D Fluid Dynamics (D3Q19 Regularized LBM + Smagorinsky LES) and \
Conjugate Heat Transfer (Patankar Power-Law Harmonic-Interface CHT + Boussinesq Buoyancy) \
simulator integrated with Kreate. \
Workflow: \
1. Call `get_status` or `list_presets` / `load_preset` (or `kreate_import_live` / `open_file` for .kreate, .step, .stl, .glb, .obj) to set up geometry. \
2. Use `configure_domain`, `set_boundary`, `add_box_part`, and `configure_part` to assign fluids (air, water, dielectric fluid), heat dissipation in Watts (W), supply fans, or vents. \
3. Call `run_simulation` (e.g., steps=160) to compute coupled 3D velocity, pressure, temperature, and air-age fields. \
4. Call `get_summary` and `probe_point` to inspect junction temperatures, thermal resistance R_theta [K/W], Nusselt/Reynolds/Rayleigh numbers, pressure drop [Pa], drag/lift Cd/Cl, ACH, and safety verdicts. \
5. Call `set_view` and `capture_viewport` to visually inspect the 3D thermal plume, slice contours, and streamlines as a PNG image, or `kreate_export_streamlines` to send 3D streamlines back into Kreate.";

const PROMPTS: &[(&str, &str, &str, &str)] = &[
    (
        "analyze_kreate_cooling",
        "Import the open 3D model from Kreate and analyze its thermal cooling performance",
        "heat_watts",
        "Import the active 3D scene from Kreate using `kreate_import_live`, assign {} W of heat generation to the main heat source part, run 180 simulation steps, capture a 3D thermal viewport image, and summarize peak temperature, R_theta, and cooling improvement advice.",
    ),
    (
        "optimize_heatsink",
        "Run CPU heatsink cooling simulation and evaluate fan speed sensitivity",
        "target_temp_c",
        "Load the `cpu_heatsink` preset in KFlow, run the simulation, and check if peak CPU die temperature stays below {} °C. Adjust inlet air velocity with `set_boundary` until the target is met with minimal pressure drop, then capture the viewport.",
    ),
    (
        "room_ventilation_audit",
        "Evaluate indoor HVAC thermal comfort, air age, and stagnant dead-zones",
        "supply_temp_c",
        "Load the `room_hvac` preset, configure the ceiling diffuser supply temperature to {} °C, run 180 simulation steps, inspect `get_summary` for ACH and dead-zone percentage, and capture both temperature and air_age slice views.",
    ),
];

/// Stateful KFlow workspace usable headless inside `kflow-mcp` or `kflowc`,
/// and mirrored by the live GUI's bridge handler.
pub struct SimWorkspace {
    pub project: Project,
    pub engine: SimulationEngine,
    pub view: ViewportSettings,
    pub camera: OrbitCamera,
}

impl Default for SimWorkspace {
    fn default() -> Self {
        Self::from_project(Project::default())
    }
}

impl SimWorkspace {
    pub fn from_project(project: Project) -> Self {
        let engine = SimulationEngine::new(&project, None);
        let mut camera = OrbitCamera::default();
        camera.fit_bounds(project.domain.min, project.domain.max);
        Self {
            project,
            engine,
            view: ViewportSettings::default(),
            camera,
        }
    }

    pub fn rebuild_solver(&mut self) {
        self.engine = SimulationEngine::new(&self.project, None);
    }

    pub fn execute(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        execute_on_parts(
            &mut self.project,
            &mut self.engine,
            &mut self.view,
            &mut self.camera,
            method,
            params,
            None,
        )
    }
}

/// Shared execution logic used by BOTH the headless MCP workspace AND the live GUI window!
pub fn execute_on_parts(
    project: &mut Project,
    engine: &mut SimulationEngine,
    view: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    method: &str,
    params: &Value,
    gui_png_capture: Option<&dyn Fn(&Project, &SimulationEngine, &ViewportSettings, &OrbitCamera, u32, u32) -> Result<Vec<u8>, String>>,
) -> Result<Value, String> {
    match method {
        "get_status" => {
            let (dims, dx) = project.domain.resolved_grid();
            Ok(json!({
                "project_name": project.name,
                "category": format!("{:?}", project.category),
                "fluid_id": project.domain.fluid_id,
                "ambient_temp_c": project.domain.ambient_temp_c,
                "altitude_m": project.domain.altitude_m,
                "buoyancy_enabled": project.domain.buoyancy_enabled,
                "radiation_enabled": project.domain.radiation_enabled,
                "radiation_ambient_c": project.domain.radiation_ambient_c,
                "multiphase_vof": project.domain.multiphase_vof,
                "species_enabled": project.domain.species_enabled,
                "transient_thermal": project.domain.transient_thermal,
                "thermal_dt_s": project.domain.thermal_dt_s,
                "auto_stop_converged": project.domain.auto_stop_converged,
                "sim_time_s": engine.fields().sim_time_s,
                "grid_dims": dims,
                "cell_size_mm": dx * 1000.0,
                "backend": engine.backend_label(),
                "steps_completed": engine.step_count(),
                "total_heat_watts": project.total_heat_watts(),
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
                "probes": project.probes,
                "diagnostics": project.diagnose_setup(),
                "parts": project.parts.iter().map(|p| {
                    let (lo, hi) = p.shape.bounds();
                    json!({
                        "id": p.id,
                        "name": p.name,
                        "visible": p.visible,
                        "role": p.role.summary_label(false),
                        "contact_resistance_k_cm2_w": p.contact_resistance_k_cm2_w,
                        "bounds_min": lo,
                        "bounds_max": hi,
                    })
                }).collect::<Vec<_>>(),
            }))
        }
        "list_presets" => Ok(json!({ "presets": list_presets() })),
        "load_preset" => {
            let id = params
                .get("preset_id")
                .and_then(Value::as_str)
                .unwrap_or("cpu_heatsink");
            *project = preset_by_id(id);
            if project.domain.multiphase_vof {
                view.field = FieldKind::LiquidFraction;
                view.colormap = ColormapKind::Turbo;
            } else {
                view.field = FieldKind::Temperature;
                view.colormap = ColormapKind::Thermal;
            }
            camera.fit_bounds(project.domain.min, project.domain.max);
            *engine = SimulationEngine::new(project, None);
            Ok(json!({
                "loaded": project.name,
                "preset_id": id,
                "parts": project.parts.len(),
                "grid_dims": engine.grid().dims,
            }))
        }
        "list_materials" => Ok(json!({
            "fluids": builtin_fluids(),
            "solids": project.all_solids(),
        })),
        "open_file" => {
            let path_str = params
                .get("path")
                .and_then(Value::as_str)
                .ok_or("missing `path`")?;
            let path = Path::new(path_str);
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let mut restored_step: Option<u64> = None;
            if ext == "kflow" || ext == "json" {
                let (proj, ckpt) = load_checkpoint_file(path)?;
                *project = proj;
                camera.fit_bounds(project.domain.min, project.domain.max);
                *engine = SimulationEngine::new(project, None);
                if let Some(c) = ckpt {
                    restored_step = Some(c.step_count);
                    engine.restore_checkpoint(c);
                }
            } else {
                let unit = params.get("unit_scale").and_then(Value::as_f64).map(|v| v as f32);
                let parts = read_kreate_or_cad_file(path, unit, 1)?;
                project.name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Imported Model")
                    .to_string();
                project.parts = parts;
                project.next_part_id = project.parts.len() as u64 + 1;
                project.fit_domain_around_parts(0.6, 1.4, 0.5);
                camera.fit_bounds(project.domain.min, project.domain.max);
                *engine = SimulationEngine::new(project, None);
            }
            Ok(json!({
                "opened": path_str,
                "project_name": project.name,
                "part_count": project.parts.len(),
                "restored_checkpoint_step": restored_step,
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
            }))
        }
        "save_project" => {
            let path_str = params
                .get("path")
                .and_then(Value::as_str)
                .ok_or("missing `path`")?;
            save_checkpoint_file(Path::new(path_str), project, engine)?;
            Ok(json!({ "saved": path_str, "checkpoint_step": engine.step_count() }))
        }
        "kreate_import_live" => {
            let selected_only = params
                .get("selected_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let replace = params
                .get("replace_existing")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let client = KreateBridgeClient::connect()?;
            let start_id = if replace { 1 } else { project.next_part_id };
            let (parts, note) = client.import_live_parts(selected_only, start_id)?;
            if replace {
                project.parts = parts;
            } else {
                project.parts.extend(parts);
            }
            project.next_part_id = project.parts.iter().map(|p| p.id).max().unwrap_or(0) + 1;
            project.fit_domain_around_parts(0.6, 1.4, 0.5);
            camera.fit_bounds(project.domain.min, project.domain.max);
            *engine = SimulationEngine::new(project, None);
            Ok(json!({
                "message": note,
                "part_count": project.parts.len(),
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
            }))
        }
        "kreate_export_streamlines" => {
            let name = params
                .get("object_name")
                .and_then(Value::as_str)
                .unwrap_or("KFlow_Streamlines");
            let geom = build_scene_geometry(project, engine.grid(), engine.fields(), view, 0.0);
            let client = KreateBridgeClient::connect()?;
            let msg = client.send_visual_mesh(&geom.streamline_mesh, name)?;
            Ok(json!({ "message": msg }))
        }
        "configure_domain" => {
            if let Some(f) = params.get("fluid_id").and_then(Value::as_str) {
                project.domain.fluid_id = f.to_string();
            }
            if let Some(t) = params.get("ambient_temp_c").and_then(Value::as_f64) {
                project.domain.ambient_temp_c = t as f32;
            }
            if let Some(alt) = params.get("altitude_m").and_then(Value::as_f64) {
                project.domain.altitude_m = (alt as f32).clamp(0.0, 12000.0);
            }
            if let Some(b) = params.get("buoyancy_enabled").and_then(Value::as_bool) {
                project.domain.buoyancy_enabled = b;
            }
            if let Some(r) = params.get("radiation_enabled").and_then(Value::as_bool) {
                project.domain.radiation_enabled = r;
            }
            if let Some(rt) = params.get("radiation_ambient_c").and_then(Value::as_f64) {
                project.domain.radiation_ambient_c = rt as f32;
            }
            if let Some(vof) = params.get("multiphase_vof").and_then(Value::as_bool) {
                project.domain.multiphase_vof = vof;
            }
            if let Some(sig) = params.get("vof_surface_tension").and_then(Value::as_f64) {
                project.domain.vof_surface_tension = (sig as f32).max(0.0);
            }
            if let Some(sp) = params.get("species_enabled").and_then(Value::as_bool) {
                project.domain.species_enabled = sp;
            }
            if let Some(sa) = params.get("species_ambient_ppm").and_then(Value::as_f64) {
                project.domain.species_ambient_ppm = (sa as f32).max(0.0);
            }
            if let Some(tr) = params.get("transient_thermal").and_then(Value::as_bool) {
                project.domain.transient_thermal = tr;
            }
            if let Some(dt) = params.get("thermal_dt_s").and_then(Value::as_f64) {
                project.domain.thermal_dt_s = (dt as f32).clamp(0.01, 600.0);
            }
            if let Some(asc) = params.get("auto_stop_converged").and_then(Value::as_bool) {
                project.domain.auto_stop_converged = asc;
            }
            if let Some(tol) = params.get("convergence_temp_tol_c").and_then(Value::as_f64) {
                project.domain.convergence_temp_tol_c = (tol as f32).clamp(1e-4, 5.0);
            }
            if let Some(gp) = params.get("grid_preset").and_then(Value::as_str) {
                project.domain.grid_preset = match gp {
                    "fast" => GridPreset::Fast,
                    "fine" => GridPreset::Fine,
                    "ultra" => GridPreset::Ultra,
                    _ => GridPreset::Standard,
                };
            }
            if let Some(tb) = params.get("turbulence").and_then(Value::as_str) {
                project.domain.turbulence = match tb {
                    "laminar" => TurbulenceModel::Laminar,
                    _ => TurbulenceModel::SmagorinskyLes,
                };
            }
            if let Some(bk) = params.get("backend").and_then(Value::as_str) {
                project.domain.backend_pref = match bk {
                    "cpu" => SolverBackendPref::Cpu,
                    _ => SolverBackendPref::AutoGpu,
                };
            }
            if params
                .get("auto_fit_bounds")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                project.fit_domain_around_parts(0.6, 1.4, 0.5);
                camera.fit_bounds(project.domain.min, project.domain.max);
            }
            *engine = SimulationEngine::new(project, None);
            Ok(json!({
                "grid_dims": engine.grid().dims,
                "cell_size_mm": engine.grid().dx * 1000.0,
                "backend": engine.backend_label(),
                "fluid_density_kg_m3": project.domain.fluid().density,
            }))
        }
        "set_boundary" => {
            let face_str = params
                .get("face")
                .and_then(Value::as_str)
                .ok_or("missing `face`")?;
            let face = match face_str {
                "min_x" => FaceId::MinX,
                "max_x" => FaceId::MaxX,
                "min_y" => FaceId::MinY,
                "max_y" => FaceId::MaxY,
                "min_z" => FaceId::MinZ,
                "max_z" => FaceId::MaxZ,
                other => return Err(format!("unknown face `{other}`")),
            };
            let kind = params
                .get("kind")
                .and_then(Value::as_str)
                .ok_or("missing `kind`")?;
            let temp = params
                .get("temperature_c")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(project.domain.ambient_temp_c);
            let bc = match kind {
                "velocity_inlet" => {
                    let v = parse_vec3(params.get("velocity"), [2.0, 0.0, 0.0]);
                    FaceBoundary::VelocityInlet {
                        velocity: v,
                        temperature_c: temp,
                    }
                }
                "pressure_outlet" => FaceBoundary::PressureOutlet {
                    gauge_pa: 0.0,
                    backflow_temp_c: temp,
                },
                "adiabatic_wall" => FaceBoundary::NoSlipAdiabatic,
                "isothermal_wall" => FaceBoundary::NoSlipIsothermal {
                    temperature_c: temp,
                },
                "convection_wall" => FaceBoundary::NoSlipConvection {
                    h_w_m2k: params
                        .get("h_w_m2k")
                        .and_then(Value::as_f64)
                        .unwrap_or(10.0) as f32,
                    ambient_temp_c: temp,
                },
                "heat_flux_wall" => FaceBoundary::NoSlipHeatFlux {
                    flux_w_m2: params
                        .get("flux_w_m2")
                        .and_then(Value::as_f64)
                        .unwrap_or(500.0) as f32,
                },
                "symmetry" => FaceBoundary::FreeSlipSymmetry,
                "natural_vent" => FaceBoundary::NaturalVent {
                    ambient_temp_c: temp,
                },
                other => return Err(format!("unknown boundary kind `{other}`")),
            };
            *project.domain.boundaries.get_mut(face) = bc;
            *engine = SimulationEngine::new(project, None);
            Ok(json!({ "updated_face": face_str, "kind": kind }))
        }
        "add_box_part" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("새 부품");
            let min = parse_vec3(params.get("min"), [-0.01, -0.01, 0.0]);
            let max = parse_vec3(params.get("max"), [0.01, 0.01, 0.02]);
            let mat = params
                .get("material_id")
                .and_then(Value::as_str)
                .unwrap_or("al_6061");
            let role = if let Some(w) = params.get("heat_watts").and_then(Value::as_f64) {
                PartRole::Solid {
                    material_id: mat.into(),
                    thermal: PartThermalMode::HeatPower { watts: w as f32 },
                }
            } else {
                PartRole::Solid {
                    material_id: mat.into(),
                    thermal: PartThermalMode::Conduction,
                }
            };
            let id = project.add_part(name, PartShape::Box { min, max }, role);
            *engine = SimulationEngine::new(project, None);
            Ok(json!({ "part_id": id, "name": name }))
        }
        "configure_part" => {
            let target_id = params.get("part_id").and_then(Value::as_u64);
            let target_name = params.get("name").and_then(Value::as_str);
            let part = project
                .parts
                .iter_mut()
                .find(|p| Some(p.id) == target_id || target_name.is_some_and(|n| p.name.contains(n)))
                .ok_or("part not found by `part_id` or `name`")?;

            if let Some(vis) = params.get("visible").and_then(Value::as_bool) {
                part.visible = vis;
            }
            if let Some(rc) = params
                .get("contact_resistance_k_cm2_w")
                .and_then(Value::as_f64)
            {
                part.contact_resistance_k_cm2_w = (rc as f32).clamp(0.0, 100.0);
            }
            if params.get("translate").is_some() {
                let d = parse_vec3(params.get("translate"), [0.0; 3]);
                part.shape.translate(d);
            }
            if params.get("box_size").is_some() {
                let sz = parse_vec3(params.get("box_size"), [0.02, 0.02, 0.02]);
                part.shape.set_box_size(sz);
            }
            if params
                .get("rotate_z_90")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                part.shape.rotate_z_90();
            }
            let mat_id = params
                .get("material_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    part.role
                        .solid_material()
                        .map(|m| m.id)
                        .unwrap_or_else(|| "al_6061".into())
                });

            if let Some(role_kind) = params.get("role").and_then(Value::as_str) {
                part.role = match role_kind {
                    "heat_power" => PartRole::Solid {
                        material_id: mat_id,
                        thermal: PartThermalMode::HeatPower {
                            watts: params
                                .get("watts")
                                .and_then(Value::as_f64)
                                .unwrap_or(25.0) as f32,
                        },
                    },
                    "fixed_temperature" => PartRole::Solid {
                        material_id: mat_id,
                        thermal: PartThermalMode::FixedTemperature {
                            temperature_c: params
                                .get("temperature_c")
                                .and_then(Value::as_f64)
                                .unwrap_or(50.0) as f32,
                        },
                    },
                    "adiabatic" => PartRole::Solid {
                        material_id: mat_id,
                        thermal: PartThermalMode::Adiabatic,
                    },
                    "supply_fan" => PartRole::SupplyFan {
                        velocity: parse_vec3(params.get("velocity"), [2.0, 0.0, 0.0]),
                        supply_temp_c: params
                            .get("temperature_c")
                            .and_then(Value::as_f64)
                            .unwrap_or(20.0) as f32,
                    },
                    "axial_fan" => PartRole::AxialFan {
                        axis: parse_vec3(params.get("axis"), [1.0, 0.0, 0.0]),
                        max_pressure_pa: params
                            .get("max_pressure_pa")
                            .and_then(Value::as_f64)
                            .unwrap_or(85.0) as f32,
                        max_flow_m3s: params
                            .get("max_flow_m3s")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.035) as f32,
                        rpm: params.get("rpm").and_then(Value::as_f64).unwrap_or(3600.0) as f32,
                        supply_temp_c: params
                            .get("temperature_c")
                            .and_then(Value::as_f64)
                            .map(|v| v as f32),
                    },
                    "exhaust_vent" => PartRole::ExhaustVent { gauge_pa: 0.0 },
                    "porous_filter" => PartRole::PorousFilter {
                        loss_coeff: params
                            .get("loss_coeff")
                            .and_then(Value::as_f64)
                            .unwrap_or(20.0) as f32,
                    },
                    "liquid_region" => PartRole::LiquidRegion {
                        initial_temp_c: params
                            .get("temperature_c")
                            .and_then(Value::as_f64)
                            .unwrap_or(20.0) as f32,
                    },
                    "species_source" => PartRole::SpeciesSource {
                        emission_rate_ppm_m3s: params
                            .get("emission_rate_ppm_m3s")
                            .and_then(Value::as_f64)
                            .unwrap_or(120.0) as f32,
                    },
                    _ => PartRole::Solid {
                        material_id: mat_id,
                        thermal: PartThermalMode::Conduction,
                    },
                };
            }
            let pid = part.id;
            let summary = part.role.summary_label(false);
            let tim = part.contact_resistance_k_cm2_w;
            *engine = SimulationEngine::new(project, None);
            Ok(json!({ "part_id": pid, "role": summary, "contact_resistance_k_cm2_w": tim }))
        }
        "run_simulation" => {
            let steps = params
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(150)
                .clamp(1, 5000) as usize;
            let th_sub = params
                .get("thermal_substeps")
                .and_then(Value::as_u64)
                .unwrap_or(4)
                .clamp(2, 24) as usize;

            let batch = 25usize;
            let mut done = 0usize;
            let mut last = None;
            while done < steps {
                let chunk = (steps - done).min(batch);
                last = Some(engine.step_n(chunk, th_sub));
                engine.record_probes(project);
                done += chunk;
                if project.domain.auto_stop_converged && engine.is_converged(project) {
                    break;
                }
            }
            let sum = engine.summary(project);
            Ok(json!({
                "steps_completed": engine.step_count(),
                "sim_time_s": engine.fields().sim_time_s,
                "converged": sum.converged,
                "last_residual": last,
                "summary": sum,
            }))
        }
        "reset_simulation" => {
            *engine = SimulationEngine::new(project, None);
            Ok(json!({ "reset": true }))
        }
        "get_summary" => Ok(serde_json::to_value(engine.summary(project)).map_err(|e| e.to_string())?),
        "probe_point" => {
            let pos = parse_vec3(params.get("position"), [0.0, 0.0, 0.0]);
            let probe = probe_at_point(pos, engine.grid(), engine.fields());
            Ok(serde_json::to_value(probe).map_err(|e| e.to_string())?)
        }
        "manage_probes" => {
            let action = params
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("read");
            match action {
                "list" => Ok(json!({ "probes": project.probes })),
                "add" => {
                    let name = params
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("TC Sensor");
                    let pos = parse_vec3(params.get("position"), project.domain.center());
                    let id = project.add_probe(name, pos);
                    let probe = probe_at_point(pos, engine.grid(), engine.fields());
                    Ok(json!({ "probe_id": id, "name": name, "position": pos, "reading": probe }))
                }
                "remove" => {
                    let id = params
                        .get("probe_id")
                        .and_then(Value::as_u64)
                        .ok_or("missing `probe_id`")?;
                    let before = project.probes.len();
                    project.probes.retain(|p| p.id != id);
                    Ok(json!({ "removed": before != project.probes.len(), "remaining": project.probes.len() }))
                }
                _ => {
                    let sum = engine.summary(project);
                    Ok(json!({ "probe_readings": sum.probe_readings }))
                }
            }
        }
        "run_parametric_sweep" => {
            let param_str = params
                .get("param")
                .and_then(Value::as_str)
                .unwrap_or("inlet_velocity");
            let param = SweepParam::from_id(param_str)
                .ok_or_else(|| format!("unknown sweep param `{param_str}`"))?;
            let values: Vec<f32> = params
                .get("values")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_f64)
                        .map(|v| v as f32)
                        .collect()
                })
                .unwrap_or_else(|| vec![1.0, 2.5, 4.5]);
            if values.is_empty() {
                return Err("`values` array must not be empty".into());
            }
            let steps = params
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(90)
                .clamp(20, 400) as usize;
            let fast_grid = params
                .get("fast_grid")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let rows = run_parametric_sweep(project, param, &values, steps, fast_grid);
            if let Some(csv_path) = params.get("csv_path").and_then(Value::as_str) {
                let csv = export_sweep_csv(param, &rows);
                std::fs::write(csv_path, csv).map_err(|e| e.to_string())?;
            }
            Ok(json!({
                "param": param.id(),
                "unit": param.unit(),
                "rows": rows,
            }))
        }
        "run_grid_independence" => {
            let steps = params
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(80)
                .clamp(30, 400) as usize;
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let rows = run_grid_independence_study(project, steps, &cancel, |_, _| {});
            if let Some(csv_path) = params.get("csv_path").and_then(Value::as_str) {
                let csv = export_grid_study_csv(&rows);
                std::fs::write(csv_path, csv).map_err(|e| e.to_string())?;
            }
            Ok(json!({ "rows": rows }))
        }
        "set_view" => {
            if let Some(f) = params.get("field").and_then(Value::as_str) {
                view.field = match f {
                    "velocity" => FieldKind::VelocityMag,
                    "pressure" => FieldKind::Pressure,
                    "vorticity" => FieldKind::Vorticity,
                    "q_criterion" => FieldKind::QCriterion,
                    "eddy_viscosity" => FieldKind::TurbulentViscosity,
                    "air_age" => FieldKind::AirAge,
                    "liquid_alpha" => FieldKind::LiquidFraction,
                    "species_ppm" => FieldKind::SpeciesConc,
                    _ => FieldKind::Temperature,
                };
            }
            if let Some(cm) = params.get("colormap").and_then(Value::as_str) {
                view.colormap = match cm {
                    "turbo" => ColormapKind::Turbo,
                    "viridis" => ColormapKind::Viridis,
                    "coolwarm" => ColormapKind::Coolwarm,
                    _ => ColormapKind::Thermal,
                };
            }
            if let Some(ax) = params.get("slice_axis").and_then(Value::as_str) {
                view.slice_axis = match ax {
                    "x" => SliceAxis::X,
                    "z" => SliceAxis::Z,
                    _ => SliceAxis::Y,
                };
            }
            if let Some(sp) = params.get("slice_pos").and_then(Value::as_f64) {
                view.slice_pos = (sp as f32).clamp(0.0, 1.0);
            }
            if let Some(sl) = params.get("show_streamlines").and_then(Value::as_bool) {
                view.show_streamlines = sl;
            }
            if let Some(v) = params.get("show_vectors").and_then(Value::as_bool) {
                view.show_vectors = v;
            }
            if let Some(c) = params.get("show_contours").and_then(Value::as_bool) {
                view.show_contours = c;
            }
            if let Some(h) = params.get("show_hotspot").and_then(Value::as_bool) {
                view.show_hotspot = h;
            }
            if let Some(op) = params.get("slice_opacity").and_then(Value::as_f64) {
                view.slice_opacity = (op as f32).clamp(0.15, 0.98);
            }
            if let Some(iso) = params.get("show_isosurface").and_then(Value::as_bool) {
                view.show_isosurface = iso;
            }
            if let Some(pm) = params.get("part_mode").and_then(Value::as_str) {
                view.part_mode = match pm {
                    "solid" => PartShadeMode::MaterialSolid,
                    "xray" => PartShadeMode::TranslucentXray,
                    _ => PartShadeMode::ThermalSurface,
                };
            }
            if let Some(lock) = params.get("scale_lock").and_then(Value::as_bool) {
                view.scale_lock = lock;
            }
            if let Some(smin) = params.get("scale_min").and_then(Value::as_f64) {
                view.scale_min = smin as f32;
            }
            if let Some(smax) = params.get("scale_max").and_then(Value::as_f64) {
                view.scale_max = smax as f32;
            }
            if let Some(cam) = params.get("camera").and_then(Value::as_str) {
                camera.set_standard_view(cam);
            }
            Ok(json!({ "view": view }))
        }
        "capture_viewport" => {
            let w = params.get("width").and_then(Value::as_u64).unwrap_or(960) as u32;
            let h = params.get("height").and_then(Value::as_u64).unwrap_or(600) as u32;
            let png = if let Some(cb) = gui_png_capture {
                cb(project, engine, view, camera, w, h)?
            } else {
                render_headless_png(project, engine.grid(), engine.fields(), view, camera, w, h)?
            };
            if let Some(out_path) = params.get("save_path").and_then(Value::as_str) {
                std::fs::write(out_path, &png).map_err(|e| e.to_string())?;
            }
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
            Ok(json!({
                "png_base64": b64,
                "width": w,
                "height": h,
                "field": view.field.label(false),
            }))
        }
        "export_results" => {
            let path_str = params
                .get("path")
                .and_then(Value::as_str)
                .ok_or("missing `path`")?;
            let path = Path::new(path_str);
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            match ext.as_str() {
                "vtk" => {
                    let vtk = export_vtk(engine.grid(), engine.fields());
                    std::fs::write(path, vtk).map_err(|e| e.to_string())?;
                }
                "csv" => {
                    let ax = view.slice_axis.index();
                    let idx = ((view.slice_pos * (engine.grid().dims[ax] - 1) as f32).round()
                        as usize)
                        .min(engine.grid().dims[ax] - 1);
                    let csv = export_slice_csv(engine.grid(), engine.fields(), ax, idx);
                    std::fs::write(path, csv).map_err(|e| e.to_string())?;
                }
                "obj" => {
                    let geom = build_scene_geometry(project, engine.grid(), engine.fields(), view, 0.0);
                    let obj = export_colored_mesh_obj(&geom.streamline_mesh, "KFlow_Streamlines");
                    std::fs::write(path, obj).map_err(|e| e.to_string())?;
                }
                "md" => {
                    let sum = engine.summary(project);
                    let md = export_markdown_report(project, &sum, Language::Ko);
                    std::fs::write(path, md).map_err(|e| e.to_string())?;
                }
                _ => return Err("supported export extensions: .vtk, .csv, .obj, .md".into()),
            }
            Ok(json!({ "exported": path_str }))
        }
        other => Err(format!("unknown method `{other}`")),
    }
}

fn parse_vec3(v: Option<&Value>, default: [f32; 3]) -> [f32; 3] {
    let Some(arr) = v.and_then(Value::as_array) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    [
        arr[0].as_f64().unwrap_or(default[0] as f64) as f32,
        arr[1].as_f64().unwrap_or(default[1] as f64) as f32,
        arr[2].as_f64().unwrap_or(default[2] as f64) as f32,
    ]
}

pub fn tools_schema() -> Value {
    json!([
        {
            "name": "get_status",
            "description": "Inspects the active KFlow simulation project: domain bounds, grid dimensions, fluid, multiphysics flags (buoyancy/radiation/VOF/species), total heat Watts, steps completed, compute backend (GPU/CPU), and scene parts.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "list_presets",
            "description": "Lists all 8 built-in multiphysics CFD & CHT presets (CPU heatsink, PCB natural convection, indoor room HVAC + CO2, liquid coldplate, 3D wind tunnel, Rayleigh-Benard, rotating axial fan server, 3D VOF dam break).",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "load_preset",
            "description": "Loads a ready-to-run CFD/multiphysics preset by ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset_id": {
                        "type": "string",
                        "enum": ["cpu_heatsink", "pcb_enclosure", "room_hvac", "liquid_coldplate", "wind_tunnel", "rayleigh_benard", "axial_fan_server", "dam_break_tank"]
                    }
                },
                "required": ["preset_id"]
            }
        },
        {
            "name": "list_materials",
            "description": "Lists working fluids (air, water, glycol, dielectric immersion fluid, mineral oil, helium) and CHT solids with emissivity (aluminum, black-anodized aluminum, copper, silicon die, FR-4 PCB, AlN ceramic, steel, ABS).",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "open_file",
            "description": "Opens a `.kflow` project, `.kreate` native Kreate scene, or CAD/mesh file (`.step`, `.stp`, `.stl`, `.obj`, `.glb`, `.gltf`, `.3mf`, `.ply`, `.fbx`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path to file." },
                    "unit_scale": { "type": "number", "description": "Optional metres-per-unit scale override." }
                },
                "required": ["path"]
            }
        },
        {
            "name": "save_project",
            "description": "Saves the open KFlow setup to a `.kflow` archive.",
            "inputSchema": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        },
        {
            "name": "kreate_import_live",
            "description": "Connects to a running Kreate application via its local bridge.json socket and imports its 3D mesh objects (with exact world transforms) directly into KFlow.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "selected_only": { "type": "boolean", "description": "Import only objects currently selected in Kreate. Default false." },
                    "replace_existing": { "type": "boolean", "description": "Replace existing parts in KFlow. Default true." }
                }
            }
        },
        {
            "name": "kreate_export_streamlines",
            "description": "Generates 3D colored streamline tubes from the current KFlow simulation and sends them directly into the running Kreate viewport.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "object_name": { "type": "string", "description": "Object name in Kreate. Default KFlow_Streamlines." }
                }
            }
        },
        {
            "name": "configure_domain",
            "description": "Updates fluid material, ambient temperature, grid resolution (`fast`/`standard`/`fine`/`ultra`), buoyancy, surface radiation (Stefan-Boltzmann), multiphase VOF free-surface, CO2 species transport, transient thermal inertia (ρ·cp·∂T/∂t), auto-convergence stopping, turbulence model, or GPU/CPU backend.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fluid_id": { "type": "string" },
                    "ambient_temp_c": { "type": "number" },
                    "altitude_m": { "type": "number", "description": "Installation altitude above sea level [m] for ICAO air density derating (0..12000 m)." },
                    "buoyancy_enabled": { "type": "boolean" },
                    "radiation_enabled": { "type": "boolean" },
                    "radiation_ambient_c": { "type": "number" },
                    "multiphase_vof": { "type": "boolean" },
                    "vof_surface_tension": { "type": "number" },
                    "species_enabled": { "type": "boolean" },
                    "species_ambient_ppm": { "type": "number" },
                    "transient_thermal": { "type": "boolean", "description": "Enable Backward-Euler transient thermal inertia (ρ·cp·∂T/∂t)." },
                    "thermal_dt_s": { "type": "number", "description": "Physical time step [s] per solver step when transient_thermal is true." },
                    "auto_stop_converged": { "type": "boolean", "description": "Automatically stop when velocity and temperature residuals converge." },
                    "convergence_temp_tol_c": { "type": "number", "description": "Max temperature delta tolerance [°C/step] for auto-convergence." },
                    "grid_preset": { "type": "string", "enum": ["fast", "standard", "fine", "ultra"] },
                    "turbulence": { "type": "string", "enum": ["les", "laminar"] },
                    "backend": { "type": "string", "enum": ["gpu", "cpu"] },
                    "auto_fit_bounds": { "type": "boolean" }
                }
            }
        },
        {
            "name": "set_boundary",
            "description": "Sets boundary condition on one of the 6 outer domain faces (including Robin external convection `convection_wall` and Neumann heat flux `heat_flux_wall`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "face": { "type": "string", "enum": ["min_x", "max_x", "min_y", "max_y", "min_z", "max_z"] },
                    "kind": { "type": "string", "enum": ["velocity_inlet", "pressure_outlet", "adiabatic_wall", "isothermal_wall", "convection_wall", "heat_flux_wall", "symmetry", "natural_vent"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "temperature_c": { "type": "number" },
                    "h_w_m2k": { "type": "number", "description": "External heat transfer coefficient h [W/(m²·K)] for `convection_wall`." },
                    "flux_w_m2": { "type": "number", "description": "Surface heat flux q'' [W/m²] for `heat_flux_wall`." }
                },
                "required": ["face", "kind"]
            }
        },
        {
            "name": "add_box_part",
            "description": "Adds a 3D box component (chip, heatsink fin, baffle, fan, liquid zone, or CO2 source) to the CFD scene.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "min": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "max": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "material_id": { "type": "string" },
                    "heat_watts": { "type": "number" }
                },
                "required": ["name", "min", "max"]
            }
        },
        {
            "name": "configure_part",
            "description": "Configures thermal/flow role, solid material, TIM contact resistance [K·cm²/W], or 3D position/box size/rotation on a part.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part_id": { "type": "integer" },
                    "name": { "type": "string" },
                    "visible": { "type": "boolean" },
                    "material_id": { "type": "string" },
                    "contact_resistance_k_cm2_w": { "type": "number", "description": "TIM contact resistance [K·cm²/W] across interfaces with neighboring solids (e.g., 0.25 grease, 3.0 pad, 5.0 dry contact)." },
                    "translate": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "Relative translation [dx, dy, dz] in metres." },
                    "box_size": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "New box dimensions [L, W, H] in metres (for box parts)." },
                    "rotate_z_90": { "type": "boolean", "description": "Rotate part 90 degrees counter-clockwise around its vertical Z center." },
                    "role": { "type": "string", "enum": ["conduction", "heat_power", "fixed_temperature", "adiabatic", "supply_fan", "axial_fan", "exhaust_vent", "porous_filter", "liquid_region", "species_source"] },
                    "watts": { "type": "number" },
                    "temperature_c": { "type": "number" },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "axis": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "max_pressure_pa": { "type": "number" },
                    "max_flow_m3s": { "type": "number" },
                    "rpm": { "type": "number" },
                    "loss_coeff": { "type": "number" },
                    "emission_rate_ppm_m3s": { "type": "number" }
                }
            }
        },
        {
            "name": "run_simulation",
            "description": "Advances the 3D coupled Lattice Boltzmann + Multiphysics (CHT/Radiation/AxialFan/VOF/Species/Transient) solver for `steps` iterations and returns residuals & full engineering summary.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": { "type": "integer", "default": 150 },
                    "thermal_substeps": { "type": "integer", "default": 4 }
                }
            }
        },
        {
            "name": "reset_simulation",
            "description": "Resets flow, temperature, VOF, and species fields to initial conditions.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "get_summary",
            "description": "Returns peak/mean temperatures, physical time, convergence status, mass/energy balance errors, radiation watts, axial fan CFM, thermal resistance R_theta, Nu/Re/Ra, ΔP, Cd/Cl, ACH, CO2 ppm, VOF liquid volume, virtual thermocouple probe readings, per-part verdicts, and plain-language advice.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "probe_point",
            "description": "Samples local velocity, speed, gauge pressure, temperature, air age, VOF liquid fraction, and CO2 species ppm at `[x, y, z]` metres.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                },
                "required": ["position"]
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "manage_probes",
            "description": "Lists, adds, removes, or reads pinned 3D virtual thermocouple / monitor probes in the project.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "add", "remove", "read"], "default": "read" },
                    "name": { "type": "string", "description": "Label when adding a probe." },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "probe_id": { "type": "integer", "description": "Probe ID when removing." }
                }
            }
        },
        {
            "name": "run_parametric_sweep",
            "description": "Runs an automated multi-point parametric CFD/thermal trade study across inlet velocity, heat load scale, ambient temperature, or TIM contact resistance, returning a comparison table and optional CSV.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "param": { "type": "string", "enum": ["inlet_velocity", "heat_scale", "ambient_temp_c", "contact_resistance"] },
                    "values": { "type": "array", "items": { "type": "number" }, "minItems": 2 },
                    "steps": { "type": "integer", "default": 90 },
                    "fast_grid": { "type": "boolean", "default": true },
                    "csv_path": { "type": "string", "description": "Optional path to write CSV comparison table." }
                },
                "required": ["param", "values"]
            }
        },
        {
            "name": "run_grid_independence",
            "description": "Runs a 3-level Grid-Independence Study (Fast -> Standard -> Fine) and estimates Roache Grid Convergence Index (GCI %).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": { "type": "integer", "default": 80 },
                    "csv_path": { "type": "string", "description": "Optional path to write CSV table." }
                }
            }
        },
        {
            "name": "set_view",
            "description": "Configures the 3D scientific viewport (field, colormap, manual colorbar scale lock, slice axis/position, streamlines, iso-surface, CAD shading mode, camera angle).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "field": { "type": "string", "enum": ["temperature", "velocity", "pressure", "vorticity", "q_criterion", "eddy_viscosity", "air_age", "liquid_alpha", "species_ppm"] },
                    "colormap": { "type": "string", "enum": ["thermal", "turbo", "viridis", "coolwarm"] },
                    "slice_axis": { "type": "string", "enum": ["x", "y", "z"] },
                    "slice_pos": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "slice_opacity": { "type": "number", "minimum": 0.15, "maximum": 0.98 },
                    "show_contours": { "type": "boolean" },
                    "show_vectors": { "type": "boolean" },
                    "show_hotspot": { "type": "boolean" },
                    "show_streamlines": { "type": "boolean" },
                    "show_isosurface": { "type": "boolean" },
                    "part_mode": { "type": "string", "enum": ["thermal", "solid", "xray"] },
                    "scale_lock": { "type": "boolean" },
                    "scale_min": { "type": "number" },
                    "scale_max": { "type": "number" },
                    "camera": { "type": "string", "enum": ["iso", "front", "right", "top"] }
                }
            }
        },
        {
            "name": "capture_viewport",
            "description": "Renders the 3D scientific viewport as a PNG image (returned directly as an MCP image block).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 960 },
                    "height": { "type": "integer", "default": 600 },
                    "save_path": { "type": "string", "description": "Optional path to also write the PNG on disk." }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "export_results",
            "description": "Exports simulation data to `.vtk` (ParaView), `.csv` (slice table), `.obj` (3D colored streamlines), or `.md` (engineering report).",
            "inputSchema": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        }
    ])
}

pub struct McpRouter {
    standalone_only: bool,
    fallback: SimWorkspace,
}

impl McpRouter {
    pub fn new(standalone_only: bool) -> Self {
        Self {
            standalone_only,
            fallback: SimWorkspace::default(),
        }
    }

    pub fn call_method(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        if !self.standalone_only {
            if let Some(gui_reply) = BridgeClient::try_call_live_gui(method, params) {
                return gui_reply;
            }
        }
        self.fallback.execute(method, params)
    }

    pub fn handle_jsonrpc(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned()?;
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");

        let result: Result<Value, (i64, String)> = match method {
            "initialize" => {
                let asked = message
                    .pointer("/params/protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(PROTOCOL_VERSION);
                let version = if KNOWN_VERSIONS.contains(&asked) {
                    asked
                } else {
                    PROTOCOL_VERSION
                };
                Ok(json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "kflow",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": INSTRUCTIONS,
                }))
            }
            "ping" => Ok(json!({})),
            "prompts/list" => Ok(json!({
                "prompts": PROMPTS.iter().map(|(name, desc, arg, _)| json!({
                    "name": name,
                    "description": desc,
                    "arguments": [{ "name": arg, "required": true }],
                })).collect::<Vec<_>>()
            })),
            "prompts/get" => {
                let name = message
                    .pointer("/params/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                match PROMPTS.iter().find(|p| p.0 == name) {
                    None => Err((-32602, format!("unknown prompt `{name}`"))),
                    Some((_, desc, arg, tmpl)) => {
                        let given = message
                            .pointer(&format!("/params/arguments/{arg}"))
                            .and_then(Value::as_str)
                            .unwrap_or("25");
                        Ok(json!({
                            "description": desc,
                            "messages": [{
                                "role": "user",
                                "content": { "type": "text", "text": tmpl.replace("{}", given) }
                            }]
                        }))
                    }
                }
            }
            "tools/list" => Ok(json!({ "tools": tools_schema() })),
            "tools/call" => {
                let name = message
                    .pointer("/params/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let exists = tools_schema()
                    .as_array()
                    .is_some_and(|a| a.iter().any(|t| t["name"] == name));
                if !exists {
                    Err((-32602, format!("unknown tool `{name}`")))
                } else {
                    let args = message
                        .pointer("/params/arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    match self.call_method(name, &args) {
                        Err(why) => Ok(json!({
                            "content": [{ "type": "text", "text": why }],
                            "isError": true
                        })),
                        Ok(mut val) if name == "capture_viewport" => {
                            let data = val
                                .get("png_base64")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            if let Some(m) = val.as_object_mut() {
                                m.remove("png_base64");
                            }
                            Ok(json!({
                                "content": [
                                    { "type": "image", "data": data, "mimeType": "image/png" },
                                    { "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }
                                ]
                            }))
                        }
                        Ok(val) => Ok(json!({
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                            }]
                        })),
                    }
                }
            }
            other => Err((-32601, format!("method not found: {other}"))),
        };

        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err((code, msg)) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } })
            }
        })
    }
}

pub fn serve_stdio(router: &mut McpRouter) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => router.handle_jsonrpc(&msg),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("parse error: {e}") }
            })),
        };
        if let Some(r) = reply {
            writeln!(stdout, "{r}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Minimal Streamable HTTP MCP server (`POST /mcp` and `GET /health`).
pub fn serve_http(router: &mut McpRouter, bind_addr: &str) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    eprintln!("kflow-mcp Streamable HTTP listening on http://{bind_addr}/mcp");
    for stream in listener.incoming().flatten() {
        let _ = handle_http_conn(stream, router);
    }
    Ok(())
}

fn handle_http_conn(mut stream: TcpStream, router: &mut McpRouter) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    reader.read_line(&mut req_line)?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        reader.read_line(&mut h)?;
        if h == "\r\n" || h == "\n" || h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "GET" && path == "/health" {
        let body = br#"{"status":"ok","service":"kflow-mcp"}"#;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        stream.write_all(body)?;
        return Ok(());
    }

    if method != "POST" {
        let body = b"Method Not Allowed";
        write!(
            stream,
            "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        stream.write_all(body)?;
        return Ok(());
    }

    let mut body = vec![0u8; content_len.min(16 << 20)];
    reader.read_exact(&mut body)?;

    let msg: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    match router.handle_jsonrpc(&msg) {
        Some(reply) => {
            let out = serde_json::to_vec(&reply)?;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                out.len()
            )?;
            stream.write_all(&out)?;
        }
        None => {
            write!(
                stream,
                "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )?;
        }
    }
    Ok(())
}
