#![recursion_limit = "256"]
//! Model Context Protocol (MCP) Server & Command Dispatcher for KFlow (Pure 3D Fluid CFD).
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
    PartRole, PartShape, Project, SolverBackendPref, TurbulenceModel,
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
KFlow is a pure 3D Fluid Dynamics (D3Q19 Regularized LBM + Smagorinsky LES + Rotating Axial Fan P-Q/Swirl + \
3D MULES VOF Free-Surface + Porous Media + Passive Scalar CO2 / Air Age) CFD simulator integrated with Kreate. \
Workflow: \
1. Call `get_status` or `list_presets` / `load_preset` (or `kreate_import_live` / `open_file` for .kreate, .step, .stl, .glb, .obj) to set up geometry. \
2. Use `configure_domain`, `set_boundary`, `add_box_part`, and `configure_part` to assign working fluids (air, water, seawater, glycol, oil, helium), fans, vents, porous filters, VOF liquid volumes, or CO2 sources. \
3. Call `run_simulation` (e.g., steps=160) to compute coupled 3D velocity, gauge pressure, vorticity, air-age, VOF, and CO2 fields. \
4. Call `get_summary` and `probe_point` to inspect peak speed, Reynolds number, pressure drop ΔP [Pa], drag/lift Cd/Cl, axial fan CFM, ACH, CO2 ppm, and VOF liquid volume. \
5. Call `set_view` and `capture_viewport` to visually inspect the 3D flow slice, iso-contours, velocity vectors, and streamlines as a PNG image, or `kreate_export_streamlines` to send 3D streamlines back into Kreate.";

const PROMPTS: &[(&str, &str, &str, &str)] = &[
    (
        "analyze_kreate_airflow",
        "Import the open 3D model from Kreate and analyze its aerodynamic drag and wake flow",
        "inlet_speed_m_s",
        "Import the active 3D scene from Kreate using `kreate_import_live`, set the -X inlet velocity to {} m/s with `set_boundary`, run 180 simulation steps, capture a 3D velocity + vector viewport image, and summarize peak speed, pressure drop ΔP, drag coefficient Cd, and flow improvement advice.",
    ),
    (
        "optimize_duct_fan",
        "Run ducted axial fan simulation and evaluate filter pressure drop sensitivity",
        "loss_coeff",
        "Load the `axial_fan_duct` preset in KFlow, configure the porous intake filter loss coefficient to {}, run 160 steps, inspect operating CFM and ΔP via `get_summary`, and capture the 3D swirl viewport.",
    ),
    (
        "room_ventilation_audit",
        "Evaluate indoor ventilation airflow, CO2 dilution, air age, and stagnant dead-zones",
        "supply_speed_m_s",
        "Load the `room_ventilation` preset, configure the ceiling diffuser supply speed to {} m/s, run 180 simulation steps, inspect `get_summary` for ACH, CO2 ppm, and dead-zone percentage, and capture both velocity and species_ppm slice views.",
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

/// Shared execution logic used by BOTH the headless MCP workspace AND the live GUI window.
pub fn execute_on_parts(
    project: &mut Project,
    engine: &mut SimulationEngine,
    view: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    method: &str,
    params: &Value,
    gui_png_capture: Option<
        &dyn Fn(
            &Project,
            &SimulationEngine,
            &ViewportSettings,
            &OrbitCamera,
            u32,
            u32,
        ) -> Result<Vec<u8>, String>,
    >,
) -> Result<Value, String> {
    match method {
        "get_status" => {
            let (dims, dx) = project.domain.resolved_grid();
            Ok(json!({
                "project_name": project.name,
                "category": format!("{:?}", project.category),
                "fluid_id": project.domain.fluid_id,
                "altitude_m": project.domain.altitude_m,
                "multiphase_vof": project.domain.multiphase_vof,
                "species_enabled": project.domain.species_enabled,
                "auto_stop_converged": project.domain.auto_stop_converged,
                "sim_time_s": engine.fields().sim_time_s,
                "grid_dims": dims,
                "cell_size_mm": dx * 1000.0,
                "backend": engine.backend_label(),
                "steps_completed": engine.step_count(),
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
                .unwrap_or("wind_tunnel");
            *project = preset_by_id(id);
            if project.domain.multiphase_vof {
                view.field = FieldKind::LiquidFraction;
                view.colormap = ColormapKind::Turbo;
            } else if project.domain.species_enabled {
                view.field = FieldKind::SpeciesConc;
                view.colormap = ColormapKind::Viridis;
            } else {
                view.field = FieldKind::VelocityMag;
                view.colormap = ColormapKind::Turbo;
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
                let unit = params
                    .get("unit_scale")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32);
                let parts = read_kreate_or_cad_file(path, unit, 1)?;
                project.name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Imported Model")
                    .to_string();
                project.replace_parts(parts);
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
            if let Some(alt) = params.get("altitude_m").and_then(Value::as_f64) {
                project.domain.altitude_m = (alt as f32).clamp(0.0, 12000.0);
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
            if let Some(asc) = params.get("auto_stop_converged").and_then(Value::as_bool) {
                project.domain.auto_stop_converged = asc;
            }
            if let Some(tol) = params.get("convergence_vel_tol").and_then(Value::as_f64) {
                project.domain.convergence_vel_tol = (tol as f32).clamp(1e-5, 0.2);
            }
            if let Some(gp) = params.get("grid_preset").and_then(Value::as_str) {
                project.domain.grid_preset = match gp {
                    "fast" => GridPreset::Fast,
                    "fine" => GridPreset::Fine,
                    "ultra" => GridPreset::Ultra,
                    "contract" => GridPreset::Contract,
                    _ => GridPreset::Standard,
                };
            }
            if let Some(tb) = params.get("turbulence").and_then(Value::as_str) {
                project.domain.turbulence = match tb.to_ascii_lowercase().as_str() {
                    "laminar" => TurbulenceModel::Laminar,
                    "smagorinsky" | "smagorinsky_les" => TurbulenceModel::SmagorinskyLes,
                    _ => TurbulenceModel::WaleLes,
                };
            }
            if let Some(bk) = params.get("backend").and_then(Value::as_str) {
                project.domain.backend_pref = match bk {
                    "cpu" => SolverBackendPref::Cpu,
                    _ => SolverBackendPref::AutoGpu,
                };
            }
            if let Some(pm) = params.get("precision_mode").and_then(Value::as_str) {
                project.domain.precision_mode = match pm.to_ascii_lowercase().as_str() {
                    "high" | "high_precision" | "fp32" | "d3q27" | "cumulant" => {
                        kflow_model::SolverPrecisionMode::HighPrecisionFp32
                    }
                    _ => kflow_model::SolverPrecisionMode::Balanced,
                };
            }
            if let Some(sc) = params.get("outlet_sponge_cells").and_then(Value::as_u64) {
                project.domain.outlet_sponge_cells = (sc as u8).min(12);
            }
            if let Some(it) = params.get("inlet_turbulence_pct").and_then(Value::as_f64) {
                project.domain.inlet_turbulence_pct = (it as f32).clamp(0.0, 25.0);
            }
            if let Some(rad) = params.get("thermal_radiation_enabled").and_then(Value::as_bool) {
                project.domain.thermal_radiation_enabled = rad;
            }
            if let Some(tdf) = params.get("temp_dependent_fluid").and_then(Value::as_bool) {
                project.domain.temp_dependent_fluid = tdf;
            }
            if let Some(al) = params.get("amr_levels").and_then(Value::as_u64) {
                project.domain.amr_levels = (al as u8).clamp(1, 2);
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
                "precision_mode": format!("{:?}", project.domain.precision_mode),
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
            let bc = match kind {
                "velocity_inlet" => {
                    let v = parse_vec3(params.get("velocity"), [5.0, 0.0, 0.0]);
                    FaceBoundary::VelocityInlet { velocity: v }
                }
                "volume_flow_inlet" => {
                    let rho = project.domain.fluid().density;
                    let (unit, val) = if let Some(cmh) = params.get("cmh").and_then(Value::as_f64) {
                        (kflow_model::FlowRateUnit::Cmh, cmh as f32)
                    } else if let Some(cfm) = params.get("cfm").and_then(Value::as_f64) {
                        (kflow_model::FlowRateUnit::Cfm, cfm as f32)
                    } else if let Some(lpm) = params.get("lpm").and_then(Value::as_f64) {
                        (kflow_model::FlowRateUnit::Lpm, lpm as f32)
                    } else {
                        let m3s = params
                            .get("flow_m3_s")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.05) as f32;
                        (kflow_model::FlowRateUnit::M3s, m3s)
                    };
                    FaceBoundary::VolumeFlowInlet {
                        flow_m3_s: unit.to_m3_s(val, rho),
                        unit,
                    }
                }
                "abl_wind_inlet" => FaceBoundary::AblWindInlet {
                    ref_speed_m_s: params
                        .get("ref_speed_m_s")
                        .and_then(Value::as_f64)
                        .unwrap_or(10.0) as f32,
                    ref_height_m: params
                        .get("ref_height_m")
                        .and_then(Value::as_f64)
                        .unwrap_or(10.0) as f32,
                    terrain: kflow_model::AblTerrain::Urban,
                },
                "moving_wall" => FaceBoundary::MovingWall {
                    velocity: parse_vec3(params.get("velocity"), [5.0, 0.0, 0.0]),
                },
                "pressure_outlet" => FaceBoundary::PressureOutlet {
                    gauge_pa: params
                        .get("gauge_pa")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32,
                },
                "wall" | "no_slip_wall" => FaceBoundary::NoSlipWall,
                "symmetry" => FaceBoundary::FreeSlipSymmetry,
                "open_vent" => FaceBoundary::OpenVent,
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
                .unwrap_or("새 장애물");
            let min = parse_vec3(params.get("min"), [-0.05, -0.05, 0.0]);
            let max = parse_vec3(params.get("max"), [0.05, 0.05, 0.08]);
            let role = PartRole::SolidObstacle {
                color_rgb: [0.64, 0.70, 0.78],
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
            if let Some(eps) = params.get("emissivity").and_then(Value::as_f64) {
                part.emissivity = (eps as f32).clamp(0.0, 1.0);
            }
            if let Some(tim) = params.get("contact_resistance_cm2_kw").and_then(Value::as_f64) {
                part.contact_resistance_cm2_kw = (tim as f32).clamp(0.0, 50.0);
            }
            if let Some(tb) = params.get("thin_baffle").and_then(Value::as_bool) {
                part.thin_baffle = tb;
            }
            if params.get("translate").is_some() {
                let d = parse_vec3(params.get("translate"), [0.0; 3]);
                part.shape.translate(d);
            }
            if params.get("box_size").is_some() {
                let sz = parse_vec3(params.get("box_size"), [0.05, 0.05, 0.05]);
                part.shape.set_box_size(sz);
            }
            if params
                .get("rotate_z_90")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                part.shape.rotate_z_90();
            }

            if let Some(role_kind) = params.get("role").and_then(Value::as_str) {
                let (blo, bhi) = part.shape.bounds();
                let default_center = [
                    0.5 * (blo[0] + bhi[0]),
                    0.5 * (blo[1] + bhi[1]),
                    0.5 * (blo[2] + bhi[2]),
                ];
                part.role = match role_kind {
                    "supply_fan" => PartRole::SupplyFan {
                        velocity: parse_vec3(params.get("velocity"), [2.0, 0.0, 0.0]),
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
                    },
                    "rotating_zone_mrf" | "mrf" => PartRole::RotatingZoneMrf {
                        axis: parse_vec3(params.get("axis"), [1.0, 0.0, 0.0]),
                        center: parse_vec3(params.get("center"), default_center),
                        rpm: params.get("rpm").and_then(Value::as_f64).unwrap_or(3000.0) as f32,
                    },
                    "exhaust_vent" => PartRole::ExhaustVent { gauge_pa: 0.0 },
                    "porous_filter" => PartRole::PorousFilter {
                        loss_coeff: params
                            .get("loss_coeff")
                            .and_then(Value::as_f64)
                            .unwrap_or(300.0) as f32,
                    },
                    "liquid_region" => PartRole::LiquidRegion,
                    "species_source" => PartRole::SpeciesSource {
                        emission_rate_ppm_m3s: params
                            .get("emission_rate_ppm_m3s")
                            .and_then(Value::as_f64)
                            .unwrap_or(10.0) as f32,
                    },
                    _ => PartRole::SolidObstacle {
                        color_rgb: [0.64, 0.70, 0.78],
                    },
                };
            }
            let pid = part.id;
            let summary = part.role.summary_label(false);
            *engine = SimulationEngine::new(project, None);
            Ok(json!({ "part_id": pid, "role": summary }))
        }
        "run_simulation" => {
            let steps = params
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(150)
                .clamp(1, 5000) as usize;

            let batch = 25usize;
            let mut done = 0usize;
            let mut last = None;
            while done < steps {
                let chunk = (steps - done).min(batch);
                last = Some(engine.step_n(chunk));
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
        "get_summary" => {
            Ok(serde_json::to_value(engine.summary(project)).map_err(|e| e.to_string())?)
        }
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
                        .unwrap_or("Flow Sensor");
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
                .unwrap_or_else(|| vec![5.0, 10.0, 15.0]);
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
                    "pressure" => FieldKind::Pressure,
                    "vorticity" => FieldKind::Vorticity,
                    "q_criterion" => FieldKind::QCriterion,
                    "eddy_viscosity" => FieldKind::TurbulentViscosity,
                    "air_age" => FieldKind::AirAge,
                    "liquid_alpha" => FieldKind::LiquidFraction,
                    "species_ppm" => FieldKind::SpeciesConc,
                    _ => FieldKind::VelocityMag,
                };
            }
            if let Some(cm) = params.get("colormap").and_then(Value::as_str) {
                view.colormap = match cm {
                    "viridis" => ColormapKind::Viridis,
                    "coolwarm" => ColormapKind::Coolwarm,
                    "inferno" => ColormapKind::Inferno,
                    _ => ColormapKind::Turbo,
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
            if let Some(h) = params.get("show_peak").and_then(Value::as_bool) {
                view.show_peak = h;
            }
            if let Some(op) = params.get("slice_opacity").and_then(Value::as_f64) {
                view.slice_opacity = (op as f32).clamp(0.15, 0.98);
            }
            if let Some(iso) = params.get("show_isosurface").and_then(Value::as_bool) {
                view.show_isosurface = iso;
            }
            if let Some(pm) = params.get("part_mode").and_then(Value::as_str) {
                view.part_mode = match pm {
                    "pressure" => PartShadeMode::PressureSurface,
                    "xray" => PartShadeMode::TranslucentXray,
                    _ => PartShadeMode::SolidCad,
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
                    let geom =
                        build_scene_geometry(project, engine.grid(), engine.fields(), view, 0.0);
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
            "description": "Inspects the active KFlow pure-fluid CFD project: domain bounds, grid dimensions, working fluid, VOF/species flags, steps completed, compute backend (GPU/CPU), and scene parts.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "list_presets",
            "description": "Lists all 6 built-in pure 3D CFD presets (wind tunnel, ducted axial fan, VOF dam break, indoor ventilation + CO2, internal pipe manifold, urban wind).",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "load_preset",
            "description": "Loads a ready-to-run pure 3D CFD preset by ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset_id": {
                        "type": "string",
                        "enum": ["wind_tunnel", "axial_fan_duct", "dam_break_tank", "room_ventilation", "pipe_manifold", "urban_wind"]
                    }
                },
                "required": ["preset_id"]
            }
        },
        {
            "name": "list_materials",
            "description": "Lists working fluids (air, water, seawater, ethylene glycol, hydraulic oil, helium).",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "open_file",
            "description": "Opens a `.kflow` project/checkpoint, `.kreate` native Kreate scene, or CAD/mesh file (`.step`, `.stp`, `.stl`, `.obj`, `.glb`, `.gltf`, `.3mf`, `.ply`, `.fbx`).",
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
            "description": "Saves the open KFlow fluid setup and 3D checkpoint to a `.kflow` archive.",
            "inputSchema": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        },
        {
            "name": "kreate_import_live",
            "description": "Connects to a running Kreate application via its local bridge.json socket and imports its 3D mesh objects directly into KFlow.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "selected_only": { "type": "boolean" },
                    "replace_existing": { "type": "boolean" }
                }
            }
        },
        {
            "name": "kreate_export_streamlines",
            "description": "Generates 3D colored streamline tubes from the current KFlow simulation and sends them directly into the running Kreate viewport.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "object_name": { "type": "string" }
                }
            }
        },
        {
            "name": "configure_domain",
            "description": "Updates working fluid, altitude density scaling, grid resolution, multiphase VOF free-surface, CO2 species transport, auto-convergence stopping, turbulence model, or GPU/CPU backend.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fluid_id": { "type": "string" },
                    "altitude_m": { "type": "number" },
                    "multiphase_vof": { "type": "boolean" },
                    "vof_surface_tension": { "type": "number" },
                    "species_enabled": { "type": "boolean" },
                    "species_ambient_ppm": { "type": "number" },
                    "auto_stop_converged": { "type": "boolean" },
                    "convergence_vel_tol": { "type": "number" },
                    "grid_preset": { "type": "string", "enum": ["fast", "standard", "fine", "ultra"] },
                    "turbulence": { "type": "string", "enum": ["les", "laminar"] },
                    "backend": { "type": "string", "enum": ["gpu", "cpu"] },
                    "auto_fit_bounds": { "type": "boolean" }
                }
            }
        },
        {
            "name": "set_boundary",
            "description": "Sets fluid boundary condition on one of the 6 outer domain faces.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "face": { "type": "string", "enum": ["min_x", "max_x", "min_y", "max_y", "min_z", "max_z"] },
                    "kind": { "type": "string", "enum": ["velocity_inlet", "pressure_outlet", "no_slip_wall", "symmetry", "open_vent"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "gauge_pa": { "type": "number" }
                },
                "required": ["face", "kind"]
            }
        },
        {
            "name": "add_box_part",
            "description": "Adds a 3D box obstacle or flow-control zone to the CFD scene.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "min": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "max": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                },
                "required": ["name", "min", "max"]
            }
        },
        {
            "name": "configure_part",
            "description": "Configures fluid role (solid obstacle, supply fan, rotating axial fan, exhaust vent, porous filter, VOF liquid region, CO2 source) or 3D position/size/rotation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part_id": { "type": "integer" },
                    "name": { "type": "string" },
                    "visible": { "type": "boolean" },
                    "translate": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "box_size": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "rotate_z_90": { "type": "boolean" },
                    "role": { "type": "string", "enum": ["solid_obstacle", "supply_fan", "axial_fan", "exhaust_vent", "porous_filter", "liquid_region", "species_source"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "axis": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "max_pressure_pa": { "type": "number" },
                    "max_flow_m3s": { "type": "number" },
                    "rpm": { "type": "number" },
                    "loss_coeff": { "type": "number", "description": "Filter resistance K [1/m]: pressure drop = K * thickness * 0.5 * density * speed^2" },
                    "emission_rate_ppm_m3s": { "type": "number" }
                }
            }
        },
        {
            "name": "run_simulation",
            "description": "Advances the 3D Lattice Boltzmann fluid solver for `steps` iterations and returns residuals & full CFD summary.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": { "type": "integer", "default": 150 }
                }
            }
        },
        {
            "name": "reset_simulation",
            "description": "Resets velocity, pressure, VOF, air age, and species fields to initial conditions.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "get_summary",
            "description": "Returns peak/mean speed, static pressure drop ΔP, Reynolds number, Cd/Cl, axial fan CFM, ACH, air age, CO2 ppm, VOF liquid volume, probe readings, and engineering advice.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "probe_point",
            "description": "Samples local velocity, speed, gauge pressure, air age, VOF liquid fraction, and CO2 species ppm at `[x, y, z]` metres.",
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
            "description": "Lists, adds, removes, or reads pinned 3D virtual anemometer / pressure probes in the project.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "add", "remove", "read"], "default": "read" },
                    "name": { "type": "string" },
                    "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "probe_id": { "type": "integer" }
                }
            }
        },
        {
            "name": "run_parametric_sweep",
            "description": "Runs an automated multi-point parametric fluid CFD trade study across inlet_velocity, fan_pressure, porous_resistance, or altitude_m.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "param": { "type": "string", "enum": ["inlet_velocity", "fan_pressure", "porous_resistance", "altitude_m"] },
                    "values": { "type": "array", "items": { "type": "number" }, "minItems": 2 },
                    "steps": { "type": "integer", "default": 90 },
                    "fast_grid": { "type": "boolean", "default": true },
                    "csv_path": { "type": "string" }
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
                    "csv_path": { "type": "string" }
                }
            }
        },
        {
            "name": "set_view",
            "description": "Configures the 3D scientific viewport (field, colormap, slice axis/position/opacity, contours, velocity vectors, streamlines, peak marker, iso-surface, CAD shading mode, camera angle).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "field": { "type": "string", "enum": ["velocity", "pressure", "vorticity", "q_criterion", "eddy_viscosity", "air_age", "liquid_alpha", "species_ppm"] },
                    "colormap": { "type": "string", "enum": ["turbo", "viridis", "coolwarm", "inferno"] },
                    "slice_axis": { "type": "string", "enum": ["x", "y", "z"] },
                    "slice_pos": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "slice_opacity": { "type": "number", "minimum": 0.15, "maximum": 0.98 },
                    "show_contours": { "type": "boolean" },
                    "show_vectors": { "type": "boolean" },
                    "show_peak": { "type": "boolean" },
                    "show_streamlines": { "type": "boolean" },
                    "show_isosurface": { "type": "boolean" },
                    "part_mode": { "type": "string", "enum": ["solid", "pressure", "xray"] },
                    "scale_lock": { "type": "boolean" },
                    "scale_min": { "type": "number" },
                    "scale_max": { "type": "number" },
                    "camera": { "type": "string", "enum": ["iso", "front", "right", "top"] }
                }
            }
        },
        {
            "name": "capture_viewport",
            "description": "Renders the 3D fluid viewport as a PNG image (returned directly as an MCP image block).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 960 },
                    "height": { "type": "integer", "default": 600 },
                    "save_path": { "type": "string" }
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
                            .unwrap_or("10");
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
