#![recursion_limit = "256"]
//! Model Context Protocol (MCP) Server & Command Dispatcher for KFlow (Pure 3D Fluid CFD).
//!
//! Supports:
//! - Live GUI synchronization over `bridge.json` when the KFlow desktop app is open
//! - Seamless standalone headless CFD + GPU/CPU viewport execution when KFlow is not open
//! - Stdio JSON-RPC 2.0 (`kflow-mcp`) and Streamable HTTP (`kflow-mcp --http 127.0.0.1:8095`)

pub mod bridge;
mod exec;

pub use exec::{execute_on_parts, run_report, run_study, Headless, Host, RunRequest, RUN_BATCH};

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use bridge::BridgeClient;
use kflow_model::Project;
use kflow_render::{OrbitCamera, ViewportSettings};
use kflow_solver::{FieldKind, SimulationEngine};
use serde_json::{json, Value};

pub const PROTOCOL_VERSION: &str = "2025-06-18";
const KNOWN_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "\
KFlow is a pure 3D Fluid Dynamics (D3Q19 Regularized LBM + WALE LES + Rotating Axial Fan P-Q/Swirl + \
3D MULES VOF Free-Surface + Porous Media + Passive Scalar CO2 / Air Age) CFD simulator integrated with Kreate. \
Workflow: \
1. Call `get_status` or `list_presets` / `load_preset` (or `kreate_import_live` / `open_file` for .kreate, .step, .stl, .glb, .obj) to set up geometry. \
2. Use `configure_domain`, `set_boundary`, `add_box_part`, and `configure_part` to assign working fluids (air, water, seawater, glycol, oil, helium), fans, vents, porous filters, VOF liquid volumes, or CO2 sources. \
3. Call `run_simulation` with until_converged=true to solve velocity, pressure, vorticity, air age, VOF, temperature, and CO2 until the flow is steady. Values from a run that has not converged describe the start-up, not the design. \
4. Call `get_summary` and `probe_point` to inspect peak speed, Reynolds number, pressure drop ΔP [Pa], drag/lift Cd/Cl, axial fan CFM, ACH, CO2 ppm, and VOF liquid volume. \
5. Call `set_view` and `capture_viewport` to visually inspect the 3D flow slice, iso-contours, velocity vectors, and streamlines as a PNG image, or `kreate_export_streamlines` to send 3D streamlines back into Kreate.";

const PROMPTS: &[(&str, &str, &str, &str)] = &[
    (
        "analyze_kreate_airflow",
        "Import the open 3D model from Kreate and analyze its aerodynamic drag and wake flow",
        "inlet_speed_m_s",
        "Import the active 3D scene from Kreate using `kreate_import_live`, set the -X inlet velocity to {} m/s with `set_boundary`, run the simulation until it has converged, capture a 3D velocity + vector viewport image, and summarize peak speed, pressure drop ΔP, drag coefficient Cd, and flow improvement advice.",
    ),
    (
        "optimize_duct_fan",
        "Run ducted axial fan simulation and evaluate filter pressure drop sensitivity",
        "loss_coeff",
        "Load the `axial_fan_duct` preset in KFlow, configure the porous intake filter loss coefficient to {}, run until converged, inspect operating CFM and ΔP via `get_summary`, and capture the 3D swirl viewport.",
    ),
    (
        "room_ventilation_audit",
        "Evaluate indoor ventilation airflow, CO2 dilution, air age, and stagnant dead-zones",
        "supply_speed_m_s",
        "Load the `room_ventilation` preset, configure the ceiling diffuser supply speed to {} m/s, run until converged, inspect `get_summary` for ACH, CO2 ppm, and dead-zone percentage, and capture both velocity and species_ppm slice views.",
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
            &Headless,
        )
    }
}

pub fn tools_schema() -> Value {
    json!([
        {
            "name": "get_status",
            "description": "Inspects the active KFlow CFD project: domain bounds and boundaries, grid, working fluid, enabled physics, steps completed, convergence, compute backend (GPU/CPU), parts and probes.",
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
            "description": "Lists working fluids (`fluid_id`) and solids for heat conduction (`solid_material_id`).",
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
            "description": "Sets fluid, domain size, grid, physics (free surface, CO2, heat), turbulence model, solver backend and stop criteria. Restarts the simulation unless only stop criteria change.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fluid_id": { "type": "string", "description": "See `list_materials`." },
                    "domain_min": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "domain_max": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "auto_fit_bounds": { "type": "boolean", "description": "Fit the domain around the parts." },
                    "grid_preset": { "type": "string", "enum": ["fast", "standard", "fine", "ultra", "contract"] },
                    "cells_along_x": { "type": "integer", "minimum": 6, "maximum": 360, "description": "Custom grid with cubic cells." },
                    "altitude_m": { "type": "number" },
                    "multiphase_vof": { "type": "boolean" },
                    "vof_surface_tension": { "type": "number" },
                    "species_enabled": { "type": "boolean" },
                    "species_ambient_ppm": { "type": "number" },
                    "thermal_enabled": { "type": "boolean" },
                    "ambient_temp_c": { "type": "number" },
                    "thermal_radiation_enabled": { "type": "boolean" },
                    "temp_dependent_fluid": { "type": "boolean" },
                    "auto_stop_converged": { "type": "boolean" },
                    "convergence_vel_tol": { "type": "number" },
                    "turbulence": { "type": "string", "enum": ["wale", "smagorinsky", "laminar"] },
                    "inlet_turbulence_pct": { "type": "number", "minimum": 0, "maximum": 25 },
                    "precision_mode": { "type": "string", "enum": ["balanced", "high"] },
                    "outlet_sponge_cells": { "type": "integer", "minimum": 0, "maximum": 12 },
                    "amr_levels": { "type": "integer", "minimum": 1, "maximum": 2 },
                    "backend": { "type": "string", "enum": ["gpu", "cpu"] }
                }
            }
        },
        {
            "name": "set_boundary",
            "description": "Sets the boundary condition on one of the 6 outer domain faces.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "face": { "type": "string", "enum": ["min_x", "max_x", "min_y", "max_y", "min_z", "max_z"] },
                    "kind": { "type": "string", "enum": ["velocity_inlet", "volume_flow_inlet", "abl_wind_inlet", "pressure_outlet", "no_slip_wall", "moving_wall", "symmetry", "open_vent"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "velocity_inlet, moving_wall [m/s]" },
                    "gauge_pa": { "type": "number", "description": "pressure_outlet" },
                    "cmh": { "type": "number", "description": "volume_flow_inlet [m³/h]" },
                    "cfm": { "type": "number", "description": "volume_flow_inlet" },
                    "lpm": { "type": "number", "description": "volume_flow_inlet [L/min]" },
                    "flow_m3_s": { "type": "number", "description": "volume_flow_inlet" },
                    "ref_speed_m_s": { "type": "number", "description": "abl_wind_inlet: speed at the reference height" },
                    "ref_height_m": { "type": "number", "description": "abl_wind_inlet" },
                    "terrain": { "type": "string", "enum": ["urban", "suburban", "open_coast"] }
                },
                "required": ["face", "kind"]
            }
        },
        {
            "name": "add_box_part",
            "description": "Adds a box: an obstacle unless `role` says otherwise. Takes the role and heat arguments of `configure_part`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "min": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "max": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "visible": { "type": "boolean" },
                    "thin_baffle": { "type": "boolean" },
                    "role": { "type": "string", "enum": ["solid_obstacle", "supply_fan", "axial_fan", "rotating_zone_mrf", "exhaust_vent", "porous_filter", "liquid_region", "species_source"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "supply_fan [m/s]" },
                    "axis": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "axial_fan, rotating_zone_mrf" },
                    "center": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "rotating_zone_mrf" },
                    "max_pressure_pa": { "type": "number", "description": "axial_fan: pressure at zero flow" },
                    "max_flow_m3s": { "type": "number", "description": "axial_fan: flow at zero pressure" },
                    "rpm": { "type": "number" },
                    "gauge_pa": { "type": "number", "description": "exhaust_vent" },
                    "loss_coeff": { "type": "number", "description": "Filter resistance K [1/m]: pressure drop = K * thickness * 0.5 * density * speed^2" },
                    "emission_rate_ppm_m3s": { "type": "number", "description": "species_source" },
                    "power_watts": { "type": "number", "description": "Heat released in the part (needs thermal_enabled)" },
                    "fixed_temp_c": { "type": "number", "description": "Keep the part at this temperature" },
                    "solid_material_id": { "type": "string", "description": "Heat-conducting material, see `list_materials`" },
                    "max_safe_temp_c": { "type": "number" },
                    "contact_resistance_cm2_kw": { "type": "number" },
                    "emissivity": { "type": "number" }
                },
                "required": ["name", "min", "max"]
            }
        },
        {
            "name": "configure_part",
            "description": "Changes a part: its role (obstacle, fan, rotor zone, vent, filter, liquid, CO2 source), heat, position, size or rotation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part_id": { "type": "integer" },
                    "name": { "type": "string", "description": "Finds the part when `part_id` is not given." },
                    "rename": { "type": "string" },
                    "translate": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "box_size": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "rotate_z_90": { "type": "boolean" },
                    "visible": { "type": "boolean" },
                    "thin_baffle": { "type": "boolean" },
                    "role": { "type": "string", "enum": ["solid_obstacle", "supply_fan", "axial_fan", "rotating_zone_mrf", "exhaust_vent", "porous_filter", "liquid_region", "species_source"] },
                    "velocity": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "supply_fan [m/s]" },
                    "axis": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "axial_fan, rotating_zone_mrf" },
                    "center": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "rotating_zone_mrf" },
                    "max_pressure_pa": { "type": "number", "description": "axial_fan: pressure at zero flow" },
                    "max_flow_m3s": { "type": "number", "description": "axial_fan: flow at zero pressure" },
                    "rpm": { "type": "number" },
                    "gauge_pa": { "type": "number", "description": "exhaust_vent" },
                    "loss_coeff": { "type": "number", "description": "Filter resistance K [1/m]: pressure drop = K * thickness * 0.5 * density * speed^2" },
                    "emission_rate_ppm_m3s": { "type": "number", "description": "species_source" },
                    "power_watts": { "type": "number", "description": "Heat released in the part (needs thermal_enabled)" },
                    "fixed_temp_c": { "type": "number", "description": "Keep the part at this temperature" },
                    "solid_material_id": { "type": "string", "description": "Heat-conducting material, see `list_materials`" },
                    "max_safe_temp_c": { "type": "number" },
                    "contact_resistance_cm2_kw": { "type": "number" },
                    "emissivity": { "type": "number" }
                }
            }
        },
        {
            "name": "remove_part",
            "description": "Removes a part, found by `part_id` or `name`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part_id": { "type": "integer" },
                    "name": { "type": "string" }
                }
            }
        },
        {
            "name": "run_simulation",
            "description": "Advances the solver and returns residuals and the full CFD summary. Use `until_converged` for design values: the flow needs hundreds to thousands of steps to become steady.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": { "type": "integer", "minimum": 1, "maximum": 20000, "description": "Steps to run, or the upper limit with `until_converged` (default 150, or 4000 with `until_converged`)." },
                    "until_converged": { "type": "boolean", "description": "Stop as soon as the flow is steady." }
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
            "description": "Solves the project for several values of one parameter, each until the flow is steady, and compares the results. A row with steady=false was still changing at `max_steps`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "param": { "type": "string", "enum": ["inlet_velocity", "fan_pressure", "porous_resistance", "altitude_m"] },
                    "values": { "type": "array", "items": { "type": "number" }, "minItems": 1 },
                    "max_steps": { "type": "integer", "default": 4000 },
                    "fast_grid": { "type": "boolean", "default": true },
                    "csv_path": { "type": "string" }
                },
                "required": ["param", "values"]
            }
        },
        {
            "name": "run_grid_independence",
            "description": "Solves the project on the Fast, Standard and Fine grids, each until the flow is steady, and estimates the Roache Grid Convergence Index (GCI %).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_steps": { "type": "integer", "default": 4000 },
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
                    "field": { "type": "string", "enum": FieldKind::ALL.map(FieldKind::id) },
                    "colormap": { "type": "string", "enum": ["turbo", "viridis", "coolwarm", "inferno"] },
                    "slice_axis": { "type": "string", "enum": ["x", "y", "z"] },
                    "slice_pos": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "slice_opacity": { "type": "number", "minimum": 0.15, "maximum": 0.98 },
                    "show_slice": { "type": "boolean" },
                    "show_contours": { "type": "boolean" },
                    "show_vectors": { "type": "boolean" },
                    "show_peak": { "type": "boolean" },
                    "show_streamlines": { "type": "boolean" },
                    "show_isosurface": { "type": "boolean" },
                    "part_mode": { "type": "string", "enum": ["solid", "pressure", "xray"] },
                    "scale_lock": { "type": "boolean" },
                    "scale_min": { "type": "number" },
                    "scale_max": { "type": "number" },
                    "camera": { "type": "string", "enum": ["iso", "front", "back", "right", "left", "top", "bottom"] }
                }
            }
        },
        {
            "name": "capture_viewport",
            "description": "Renders the 3D fluid viewport as a PNG image (returned directly as an MCP image block).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "minimum": 64, "maximum": 4096, "default": 960 },
                    "height": { "type": "integer", "minimum": 64, "maximum": 4096, "default": 600 },
                    "save_path": { "type": "string" }
                }
            },
            "annotations": { "readOnlyHint": true }
        },
        {
            "name": "export_results",
            "description": "Exports `.vti` (ParaView, compact), `.vtk` (ParaView, text), `.csv` (current slice), `.obj` (coloured streamlines), `.md` (report) or `.html` (report with pictures).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "language": { "type": "string", "enum": ["ko", "en"], "default": "ko" }
                },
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
            Err(e) => Some(parse_error(&e)),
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

/// Largest request body in bytes.
const MAX_BODY: usize = 16 << 20;

fn reply_http(stream: &mut TcpStream, status: &str, kind: &str, body: &[u8]) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

/// Browsers name the page a request comes from. Only pages of this computer may use the server;
/// otherwise any web site could drive it (DNS rebinding, cross-site requests).
fn is_local_origin(origin: &str) -> bool {
    let host = origin.split_once("://").map_or(origin, |(_, rest)| rest);
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split([':', '/']).next().unwrap_or(""),
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn handle_http_conn(mut stream: TcpStream, router: &mut McpRouter) -> std::io::Result<()> {
    // One connection at a time: a silent client must not block the others for long
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?.take((MAX_BODY + (64 << 10)) as u64));
    let mut req_line = String::new();
    reader.read_line(&mut req_line)?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_len = 0usize;
    let mut foreign = false;
    loop {
        let mut h = String::new();
        reader.read_line(&mut h)?;
        if h == "\r\n" || h == "\n" || h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(usize::MAX);
            } else if k.eq_ignore_ascii_case("origin") {
                foreign = !is_local_origin(v.trim());
            }
        }
    }

    const TEXT: &str = "text/plain; charset=utf-8";
    const JSON: &str = "application/json";
    if foreign {
        return reply_http(&mut stream, "403 Forbidden", TEXT, b"Origin not allowed");
    }
    if method == "GET" && path == "/health" {
        let body = br#"{"status":"ok","service":"kflow-mcp"}"#;
        return reply_http(&mut stream, "200 OK", JSON, body);
    }
    if method != "POST" {
        return reply_http(&mut stream, "405 Method Not Allowed", TEXT, b"Method Not Allowed");
    }
    if content_len > MAX_BODY {
        return reply_http(&mut stream, "413 Content Too Large", TEXT, b"Request too large");
    }

    let mut body = vec![0u8; content_len];
    reader.read_exact(&mut body)?;
    let reply = match serde_json::from_slice::<Value>(&body) {
        Ok(msg) => router.handle_jsonrpc(&msg),
        Err(e) => Some(parse_error(&e)),
    };
    match reply {
        Some(reply) => reply_http(&mut stream, "200 OK", JSON, &serde_json::to_vec(&reply)?),
        None => reply_http(&mut stream, "202 Accepted", TEXT, b""),
    }
}

fn parse_error(why: &serde_json::Error) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": null,
        "error": { "code": -32700, "message": format!("parse error: {why}") }
    })
}

#[cfg(test)]
mod tests {
    use super::is_local_origin;

    #[test]
    fn only_pages_of_this_computer_may_call_the_http_server() {
        for ok in ["http://localhost", "http://localhost:3000", "http://127.0.0.1:8095", "http://[::1]:80"] {
            assert!(is_local_origin(ok), "{ok}");
        }
        for bad in ["https://example.com", "http://localhost.example.com", "http://127.0.0.1.nip.io", "null", ""] {
            assert!(!is_local_origin(bad), "{bad}");
        }
    }
}
