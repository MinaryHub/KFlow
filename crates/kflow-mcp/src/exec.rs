//! The CFD tools behind the MCP server, for the headless workspace and the live window alike.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use base64::Engine as _;
use kflow_kreate::{read_kreate_or_cad_file, KreateBridgeClient};
use kflow_model::{
    builtin_fluids, builtin_solids, find_preset, list_presets, AblTerrain, FaceBoundary, FaceId,
    FlowRateUnit, GridPreset, Language, PartRole, PartShape, PartThermal, Project, ScenePart,
    SolverBackendPref, SolverPrecisionMode, TurbulenceModel,
};
use kflow_render::{
    build_scene_geometry, render_headless_png, report_views, OrbitCamera, PartShadeMode, SliceAxis,
    ViewportSettings,
};
use kflow_solver::{
    encode_png_base64, export_client_html_report, export_colored_mesh_obj, export_grid_study_csv,
    export_markdown_report, export_slice_csv, export_sweep_csv, export_vti_xml, export_vtk,
    load_checkpoint_file, probe_at_point, run_grid_independence_study,
    run_parametric_sweep_with_progress, save_checkpoint_file, ColormapKind, FieldKind,
    SimulationEngine, SweepParam, MAX_CASE_STEPS,
};
use serde_json::{json, Value};

/// Most steps one `run_simulation` call may ask for.
const MAX_RUN_STEPS: u64 = 20_000;
/// Solver steps between two looks at the residual.
pub const RUN_BATCH: usize = 25;

/// What the tools need from the program they run in.
pub trait Host {
    /// Builds a solver at rest for a changed project.
    fn new_engine(&self, project: &Project) -> SimulationEngine {
        SimulationEngine::new(project, None)
    }

    fn render_png(
        &self,
        project: &Project,
        engine: &SimulationEngine,
        view: &ViewportSettings,
        camera: &OrbitCamera,
        size: [u32; 2],
    ) -> Result<Vec<u8>, String> {
        let [w, h] = size;
        render_headless_png(project, engine.grid(), engine.fields(), view, camera, w, h)
    }
}

/// Host without a window.
pub struct Headless;

impl Host for Headless {}

/// Typed access to the arguments of a call. Wrong types and unknown names are errors, so that a
/// caller learns about a mistake instead of getting a result for something else.
struct Args<'a>(&'a Value);

impl<'a> Args<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    fn typed<T>(
        &self,
        key: &str,
        what: &str,
        read: impl Fn(&'a Value) -> Option<T>,
    ) -> Result<Option<T>, String> {
        self.get(key)
            .map(|v| read(v).ok_or_else(|| format!("`{key}` must be {what}, got {v}")))
            .transpose()
    }

    fn text(&self, key: &str) -> Result<Option<&'a str>, String> {
        self.typed(key, "a string", Value::as_str)
    }

    fn flag(&self, key: &str) -> Result<Option<bool>, String> {
        self.typed(key, "true or false", Value::as_bool)
    }

    fn count(&self, key: &str) -> Result<Option<u64>, String> {
        self.typed(key, "a whole number", |v| {
            v.as_u64()
                .or_else(|| v.as_f64().filter(|f| *f >= 0.0 && f.fract() == 0.0).map(|f| f as u64))
        })
    }

    fn number(&self, key: &str) -> Result<Option<f32>, String> {
        self.typed(key, "a number", finite)
    }

    fn vec3(&self, key: &str) -> Result<Option<[f32; 3]>, String> {
        self.typed(key, "a list of three numbers", |v| {
            let a = v.as_array().filter(|a| a.len() == 3)?;
            Some([finite(&a[0])?, finite(&a[1])?, finite(&a[2])?])
        })
    }

    fn choice<T: Clone>(&self, key: &str, options: &[(&str, T)]) -> Result<Option<T>, String> {
        let Some(name) = self.text(key)? else {
            return Ok(None);
        };
        options
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(name.trim()))
            .map(|(_, v)| Some(v.clone()))
            .ok_or_else(|| {
                let ids: Vec<&str> = options.iter().map(|(id, _)| *id).collect();
                format!("unknown {key} `{name}`; use one of: {}", ids.join(", "))
            })
    }
}

fn finite(v: &Value) -> Option<f32> {
    v.as_f64().map(|f| f as f32).filter(|f| f.is_finite())
}

fn required<T>(key: &str, value: Option<T>) -> Result<T, String> {
    value.ok_or_else(|| format!("missing `{key}`"))
}

fn set<T>(target: &mut T, value: Option<T>) {
    if let Some(v) = value {
        *target = v;
    }
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

fn write_file(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Runs one tool. When a call fails, the project and the solver are left as they were.
#[allow(clippy::too_many_arguments)]
pub fn execute_on_parts(
    project: &mut Project,
    engine: &mut SimulationEngine,
    view: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    method: &str,
    params: &Value,
    host: &dyn Host,
) -> Result<Value, String> {
    if let Some(res) = run_study(project, method, params, &AtomicBool::new(false)) {
        return res;
    }
    let args = Args(params);
    let reframe = |camera: &mut OrbitCamera, project: &Project| {
        camera.fit_bounds(project.domain.min, project.domain.max);
    };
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
                "thermal_enabled": project.domain.thermal_enabled,
                "auto_stop_converged": project.domain.auto_stop_converged,
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
                "boundaries": project.domain.boundaries,
                "grid_dims": dims,
                "cell_size_mm": dx * 1000.0,
                "steps_completed": engine.step_count(),
                "sim_time_s": engine.fields().sim_time_s,
                "diagnostics": project.diagnose_setup(),
                "converged": engine.is_converged(project),
                "backend": engine.backend_label(),
                "parts": project.parts.iter().map(part_json).collect::<Vec<_>>(),
                "probes": project.probes,
            }))
        }
        "list_presets" => Ok(json!({ "presets": list_presets() })),
        "load_preset" => {
            let id = required("preset_id", args.text("preset_id")?)?;
            *project = find_preset(id).ok_or_else(|| {
                let ids: Vec<_> = list_presets().iter().map(|p| p.id).collect();
                format!("unknown preset_id `{id}`; use one of: {}", ids.join(", "))
            })?;
            view.field = FieldKind::main_of(project);
            view.colormap = view.field.default_colormap();
            view.scale_lock = false;
            view.show_streamlines = !project.domain.multiphase_vof;
            view.show_particles = view.show_streamlines;
            reframe(camera, project);
            *engine = host.new_engine(project);
            Ok(json!({
                "loaded": project.name,
                "preset_id": id,
                "parts": project.parts.len(),
                "grid_dims": engine.grid().dims,
            }))
        }
        "list_materials" => Ok(json!({ "fluids": builtin_fluids(), "solids": builtin_solids() })),
        "open_file" => {
            let path_str = required("path", args.text("path")?)?;
            let unit = args.number("unit_scale")?;
            let path = Path::new(path_str);
            let mut restored_step: Option<u64> = None;
            if matches!(extension(path).as_str(), "kflow" | "json") {
                let (proj, ckpt) = load_checkpoint_file(path)?;
                *project = proj;
                *engine = host.new_engine(project);
                if let Some(c) = ckpt {
                    restored_step = Some(c.step_count);
                    engine.restore_checkpoint(c);
                }
            } else {
                let parts = read_kreate_or_cad_file(path, unit, 1)?;
                project.name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Imported Model")
                    .to_string();
                project.preset_id = None;
                project.replace_parts(parts);
                project.fit_domain_around_parts(0.6, 1.4, 0.5);
                *engine = host.new_engine(project);
            }
            reframe(camera, project);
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
            let path = required("path", args.text("path")?)?;
            save_checkpoint_file(Path::new(path), project, engine)?;
            Ok(json!({ "saved": path, "checkpoint_step": engine.step_count() }))
        }
        "kreate_import_live" => {
            let selected_only = args.flag("selected_only")?.unwrap_or(false);
            let replace = args.flag("replace_existing")?.unwrap_or(true);
            let client = KreateBridgeClient::connect()?;
            let start_id = if replace { 1 } else { project.next_part_id };
            let (mut parts, note) = client.import_live_parts(selected_only, start_id)?;
            if !replace {
                parts.splice(0..0, project.parts.iter().cloned());
            }
            project.replace_parts(parts);
            project.fit_domain_around_parts(0.6, 1.4, 0.5);
            reframe(camera, project);
            *engine = host.new_engine(project);
            Ok(json!({
                "message": note,
                "part_count": project.parts.len(),
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
            }))
        }
        "kreate_export_streamlines" => {
            let name = args.text("object_name")?.unwrap_or("KFlow_Streamlines");
            let mut lines = view.clone();
            lines.show_streamlines = true;
            let geom = build_scene_geometry(project, engine.grid(), engine.fields(), &lines, 0.0);
            let client = KreateBridgeClient::connect()?;
            let msg = client.send_visual_mesh(&geom.streamline_mesh, name)?;
            Ok(json!({ "message": msg }))
        }
        "configure_domain" => {
            let mut next = project.clone();
            let refit = configure_domain(&mut next, &args)?;
            // Stop criteria apply to the running solution; everything else starts a new one
            let mut physics = next.domain.clone();
            physics.auto_stop_converged = project.domain.auto_stop_converged;
            physics.convergence_vel_tol = project.domain.convergence_vel_tol;
            let restarted = physics != project.domain;
            *project = next;
            if refit {
                reframe(camera, project);
            }
            if restarted {
                *engine = host.new_engine(project);
            }
            Ok(json!({
                "grid_dims": engine.grid().dims,
                "cell_size_mm": engine.grid().dx * 1000.0,
                "backend": engine.backend_label(),
                "precision_mode": format!("{:?}", project.domain.precision_mode),
                "fluid_density_kg_m3": project.domain.fluid().density,
                "domain_min": project.domain.min,
                "domain_max": project.domain.max,
                "simulation_restarted": restarted,
            }))
        }
        "set_boundary" => {
            let faces = [
                ("min_x", FaceId::MinX),
                ("max_x", FaceId::MaxX),
                ("min_y", FaceId::MinY),
                ("max_y", FaceId::MaxY),
                ("min_z", FaceId::MinZ),
                ("max_z", FaceId::MaxZ),
            ];
            let face = required("face", args.choice("face", &faces)?)?;
            let boundary = parse_boundary(project, &args)?;
            *project.domain.boundaries.get_mut(face) = boundary.clone();
            *engine = host.new_engine(project);
            Ok(json!({ "updated_face": params["face"], "boundary": boundary }))
        }
        "add_box_part" => {
            let name = args.text("name")?.unwrap_or("Box");
            let min = required("min", args.vec3("min")?)?;
            let max = required("max", args.vec3("max")?)?;
            if (0..3).any(|k| max[k] <= min[k]) {
                return Err(format!("`max` {max:?} must be larger than `min` {min:?} on every axis"));
            }
            let mut next = project.clone();
            let role = PartRole::SolidObstacle {
                color_rgb: [0.64, 0.70, 0.78],
            };
            let id = next.add_part(name, PartShape::Box { min, max }, role);
            let part = next.parts.last_mut().ok_or("part was not added")?;
            configure_part(part, &args)?;
            let reply = part_json(part);
            *project = next;
            *engine = host.new_engine(project);
            Ok(json!({ "part_id": id, "part": reply }))
        }
        "configure_part" => {
            let index = find_part(project, &args)?;
            let mut part = project.parts[index].clone();
            configure_part(&mut part, &args)?;
            let reply = part_json(&part);
            project.parts[index] = part;
            *engine = host.new_engine(project);
            Ok(json!({ "part_id": reply["id"], "role": reply["role"], "part": reply }))
        }
        "remove_part" => {
            let index = find_part(project, &args)?;
            let part = project.parts.remove(index);
            *engine = host.new_engine(project);
            Ok(json!({ "removed": part.name, "remaining": project.parts.len() }))
        }
        "run_simulation" => {
            let run = RunRequest::parse(project, params)?;
            let mut left = run.steps;
            while left > 0 {
                let batch = left.min(RUN_BATCH);
                engine.step_n(batch);
                engine.record_probes(project);
                left -= batch;
                if run.until_converged && engine.is_converged(project) {
                    break;
                }
            }
            Ok(run_report(project, engine))
        }
        "reset_simulation" => {
            *engine = host.new_engine(project);
            Ok(json!({ "reset": true }))
        }
        "get_summary" => serde_json::to_value(engine.summary(project)).map_err(|e| e.to_string()),
        "probe_point" => {
            let pos = required("position", args.vec3("position")?)?;
            inside_domain(project, pos)?;
            serde_json::to_value(probe_at_point(pos, engine.grid(), engine.fields()))
                .map_err(|e| e.to_string())
        }
        "manage_probes" => match args.text("action")?.unwrap_or("read") {
            "list" => Ok(json!({ "probes": project.probes })),
            "add" => {
                let name = args.text("name")?.unwrap_or("Flow Sensor");
                let pos = args.vec3("position")?.unwrap_or(project.domain.center());
                inside_domain(project, pos)?;
                let id = project.add_probe(name, pos);
                let probe = probe_at_point(pos, engine.grid(), engine.fields());
                Ok(json!({ "probe_id": id, "name": name, "position": pos, "reading": probe }))
            }
            "remove" => {
                let id = required("probe_id", args.count("probe_id")?)?;
                let before = project.probes.len();
                project.probes.retain(|p| p.id != id);
                if before == project.probes.len() {
                    return Err(format!("there is no probe with probe_id {id}"));
                }
                Ok(json!({ "removed": true, "remaining": project.probes.len() }))
            }
            "read" => Ok(json!({ "probe_readings": engine.summary(project).probe_readings })),
            other => Err(format!("unknown action `{other}`; use one of: list, add, remove, read")),
        },
        "set_view" => {
            let mut next = view.clone();
            configure_view(&mut next, &args)?;
            const CAMERAS: [&str; 7] = ["iso", "front", "back", "right", "left", "top", "bottom"];
            if let Some(cam) = args.choice("camera", &CAMERAS.map(|c| (c, c)))? {
                camera.set_standard_view(cam);
            }
            *view = next;
            Ok(json!({ "view": view }))
        }
        "capture_viewport" => {
            let side = |key: &str, default: u64| -> Result<u32, String> {
                match args.count(key)?.unwrap_or(default) {
                    n @ 64..=4096 => Ok(n as u32),
                    n => Err(format!("`{key}` must be between 64 and 4096, got {n}")),
                }
            };
            let size = [side("width", 960)?, side("height", 600)?];
            let png = host.render_png(project, engine, view, camera, size)?;
            if let Some(out) = args.text("save_path")? {
                write_file(Path::new(out), &png)?;
            }
            Ok(json!({
                "png_base64": base64::engine::general_purpose::STANDARD.encode(&png),
                "width": size[0],
                "height": size[1],
                "field": view.field.label(false),
            }))
        }
        "export_results" => {
            let path_str = required("path", args.text("path")?)?;
            let lang = [("ko", Language::Ko), ("en", Language::En)];
            let lang = args.choice("language", &lang)?.unwrap_or(Language::Ko);
            export_results(project, engine, view, camera, Path::new(path_str), lang, host)?;
            Ok(json!({ "exported": path_str }))
        }
        other => Err(format!("unknown method `{other}`")),
    }
}

/// Solves the studies that work on copies of the project and need no solver from the caller.
///
/// Returns `None` when `method` is not such a study.
pub fn run_study(
    project: &Project,
    method: &str,
    params: &Value,
    cancel: &AtomicBool,
) -> Option<Result<Value, String>> {
    let args = Args(params);
    let max_steps = || -> Result<usize, String> {
        let steps = args.count("max_steps")?.or(args.count("steps")?);
        Ok((steps.unwrap_or(MAX_CASE_STEPS as u64)).clamp(20, MAX_RUN_STEPS) as usize)
    };
    let save = |csv: String| match args.text("csv_path")? {
        Some(path) => write_file(Path::new(path), csv),
        None => Ok(()),
    };
    let sweep = || -> Result<Value, String> {
        let param = args.choice("param", &SweepParam::ALL.map(|p| (p.id(), p)))?;
        let param = required("param", param)?;
        let values = required("values", args.get("values").and_then(Value::as_array))?;
        let values: Vec<f32> = values
            .iter()
            .map(|v| finite(v).ok_or_else(|| format!("`values` must hold numbers, got {v}")))
            .collect::<Result<_, _>>()?;
        if values.is_empty() {
            return Err("`values` must not be empty".into());
        }
        let fast_grid = args.flag("fast_grid")?.unwrap_or(true);
        let rows = run_parametric_sweep_with_progress(
            project,
            param,
            &values,
            max_steps()?,
            fast_grid,
            cancel,
            |_, _| {},
        );
        save(export_sweep_csv(param, &rows))?;
        Ok(json!({ "param": param.id(), "unit": param.unit(), "rows": rows }))
    };
    let grid = || -> Result<Value, String> {
        let rows = run_grid_independence_study(project, max_steps()?, cancel, |_, _| {});
        save(export_grid_study_csv(&rows))?;
        Ok(json!({ "rows": rows }))
    };
    match method {
        "run_parametric_sweep" => Some(sweep()),
        "run_grid_independence" => Some(grid()),
        _ => None,
    }
}

/// Arguments of `run_simulation`.
#[derive(Clone, Copy, Debug)]
pub struct RunRequest {
    pub steps: usize,
    /// End as soon as the flow is steady.
    pub until_converged: bool,
}

impl RunRequest {
    pub fn parse(project: &Project, params: &Value) -> Result<Self, String> {
        let args = Args(params);
        let until_converged = args.flag("until_converged")?;
        let default = if until_converged == Some(true) { MAX_CASE_STEPS as u64 } else { 150 };
        Ok(Self {
            steps: args.count("steps")?.unwrap_or(default).clamp(1, MAX_RUN_STEPS) as usize,
            until_converged: until_converged.unwrap_or(project.domain.auto_stop_converged),
        })
    }
}

/// Reply of `run_simulation`.
pub fn run_report(project: &Project, engine: &SimulationEngine) -> Value {
    let summary = engine.summary(project);
    json!({
        "steps_completed": engine.step_count(),
        "sim_time_s": engine.fields().sim_time_s,
        "converged": summary.converged,
        "flow_throughs": summary.flow_throughs,
        "last_residual": engine.history.last(),
        "summary": summary,
    })
}

fn part_json(p: &ScenePart) -> Value {
    let (min, max) = p.shape.bounds();
    json!({
        "id": p.id,
        "name": p.name,
        "role": p.role.summary_label(false),
        "heat": p.thermal.summary_badge(false),
        "visible": p.visible,
        "bounds_min": min,
        "bounds_max": max,
    })
}

fn inside_domain(project: &Project, p: [f32; 3]) -> Result<(), String> {
    let (lo, hi) = (project.domain.min, project.domain.max);
    if (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]) {
        Ok(())
    } else {
        Err(format!("position {p:?} is outside the domain {lo:?} to {hi:?}"))
    }
}

/// Index of the part named by `part_id`, or else by `name` (exact match first, then part of it).
fn find_part(project: &Project, args: &Args) -> Result<usize, String> {
    let known = || {
        let list: Vec<String> =
            project.parts.iter().map(|p| format!("{} = {}", p.id, p.name)).collect();
        format!("parts: {}", list.join("; "))
    };
    if let Some(id) = args.count("part_id")? {
        return project
            .parts
            .iter()
            .position(|p| p.id == id)
            .ok_or_else(|| format!("there is no part with part_id {id}; {}", known()));
    }
    let name = required("part_id` or `name", args.text("name")?)?;
    if let Some(i) = project.parts.iter().position(|p| p.name == name) {
        return Ok(i);
    }
    let mut hits = (0..project.parts.len()).filter(|&i| project.parts[i].name.contains(name));
    match (hits.next(), hits.next()) {
        (Some(i), None) => Ok(i),
        (Some(_), Some(_)) => Err(format!("several parts match `{name}`; {}", known())),
        _ => Err(format!("no part matches `{name}`; {}", known())),
    }
}

/// Returns `true` when the domain bounds changed.
fn configure_domain(project: &mut Project, args: &Args) -> Result<bool, String> {
    let d = &mut project.domain;
    if let Some(id) = args.text("fluid_id")? {
        let fluids = builtin_fluids();
        if !fluids.iter().any(|f| f.id == id) {
            let ids: Vec<_> = fluids.iter().map(|f| f.id.as_str()).collect();
            return Err(format!("unknown fluid_id `{id}`; use one of: {}", ids.join(", ")));
        }
        d.fluid_id = id.to_string();
    }
    set(&mut d.altitude_m, args.number("altitude_m")?.map(|v| v.clamp(0.0, 12000.0)));
    set(&mut d.multiphase_vof, args.flag("multiphase_vof")?);
    set(&mut d.vof_surface_tension, args.number("vof_surface_tension")?.map(|v| v.max(0.0)));
    set(&mut d.species_enabled, args.flag("species_enabled")?);
    set(&mut d.species_ambient_ppm, args.number("species_ambient_ppm")?.map(|v| v.max(0.0)));
    set(&mut d.thermal_enabled, args.flag("thermal_enabled")?);
    set(&mut d.ambient_temp_c, args.number("ambient_temp_c")?.map(|v| v.clamp(-80.0, 1000.0)));
    set(&mut d.thermal_radiation_enabled, args.flag("thermal_radiation_enabled")?);
    set(&mut d.temp_dependent_fluid, args.flag("temp_dependent_fluid")?);
    set(&mut d.auto_stop_converged, args.flag("auto_stop_converged")?);
    let tol = args.number("convergence_vel_tol")?;
    set(&mut d.convergence_vel_tol, tol.map(|v| v.clamp(1e-5, 0.2)));
    set(&mut d.grid_preset, args.choice("grid_preset", &GridPreset::NAMED)?);
    if let Some(cells) = args.count("cells_along_x")? {
        if !(6..=360).contains(&cells) {
            return Err(format!("`cells_along_x` must be between 6 and 360, got {cells}"));
        }
        d.grid_preset = GridPreset::Custom;
        d.custom_cells[0] = cells as usize;
    }
    let models = [
        ("wale", TurbulenceModel::WaleLes),
        ("smagorinsky", TurbulenceModel::SmagorinskyLes),
        ("laminar", TurbulenceModel::Laminar),
        ("les", TurbulenceModel::WaleLes),
        ("wale_les", TurbulenceModel::WaleLes),
        ("smagorinsky_les", TurbulenceModel::SmagorinskyLes),
    ];
    set(&mut d.turbulence, args.choice("turbulence", &models)?);
    let backends = [
        ("gpu", SolverBackendPref::AutoGpu),
        ("cpu", SolverBackendPref::Cpu),
        ("auto", SolverBackendPref::AutoGpu),
    ];
    set(&mut d.backend_pref, args.choice("backend", &backends)?);
    let precision = [
        ("balanced", SolverPrecisionMode::Balanced),
        ("high", SolverPrecisionMode::HighPrecisionFp32),
        ("high_precision", SolverPrecisionMode::HighPrecisionFp32),
        ("fp32", SolverPrecisionMode::HighPrecisionFp32),
        ("d3q27", SolverPrecisionMode::HighPrecisionFp32),
        ("cumulant", SolverPrecisionMode::HighPrecisionFp32),
    ];
    set(&mut d.precision_mode, args.choice("precision_mode", &precision)?);
    set(&mut d.outlet_sponge_cells, args.count("outlet_sponge_cells")?.map(|v| v.min(12) as u8));
    let gusts = args.number("inlet_turbulence_pct")?;
    set(&mut d.inlet_turbulence_pct, gusts.map(|v| v.clamp(0.0, 25.0)));
    set(&mut d.amr_levels, args.count("amr_levels")?.map(|v| v.clamp(1, 2) as u8));

    let (lo, hi) = (args.vec3("domain_min")?, args.vec3("domain_max")?);
    let mut moved = lo.is_some() || hi.is_some();
    set(&mut d.min, lo);
    set(&mut d.max, hi);
    if moved && (0..3).any(|k| d.max[k] - d.min[k] < 1e-4) {
        let (min, max) = (d.min, d.max);
        return Err(format!("the domain {min:?} to {max:?} has no volume"));
    }
    if args.flag("auto_fit_bounds")?.unwrap_or(false) {
        project.fit_domain_around_parts(0.6, 1.4, 0.5);
        moved = true;
    }
    Ok(moved)
}

fn parse_boundary(project: &Project, args: &Args) -> Result<FaceBoundary, String> {
    let velocity = || Ok::<_, String>(args.vec3("velocity")?.unwrap_or([5.0, 0.0, 0.0]));
    Ok(match required("kind", args.text("kind")?)? {
        "velocity_inlet" => FaceBoundary::VelocityInlet { velocity: velocity()? },
        "volume_flow_inlet" => {
            let rho = project.domain.fluid().density;
            let mut given = None;
            for (key, unit) in [
                ("cmh", FlowRateUnit::Cmh),
                ("cfm", FlowRateUnit::Cfm),
                ("lpm", FlowRateUnit::Lpm),
                ("flow_m3_s", FlowRateUnit::M3s),
            ] {
                if let Some(v) = args.number(key)? {
                    given = Some((unit, v));
                }
            }
            let (unit, v) = required("cmh`, `cfm`, `lpm` or `flow_m3_s", given)?;
            FaceBoundary::VolumeFlowInlet {
                flow_m3_s: unit.to_m3_s(v, rho),
                unit,
            }
        }
        "abl_wind_inlet" => {
            let terrains = [
                ("urban", AblTerrain::Urban),
                ("suburban", AblTerrain::Suburban),
                ("open_coast", AblTerrain::OpenCoast),
            ];
            FaceBoundary::AblWindInlet {
                ref_speed_m_s: args.number("ref_speed_m_s")?.unwrap_or(10.0),
                ref_height_m: args.number("ref_height_m")?.unwrap_or(10.0).max(0.01),
                terrain: args.choice("terrain", &terrains)?.unwrap_or_default(),
            }
        }
        "moving_wall" => FaceBoundary::MovingWall { velocity: velocity()? },
        "pressure_outlet" => FaceBoundary::PressureOutlet {
            gauge_pa: args.number("gauge_pa")?.unwrap_or(0.0),
        },
        "wall" | "no_slip_wall" => FaceBoundary::NoSlipWall,
        "symmetry" => FaceBoundary::FreeSlipSymmetry,
        "open_vent" => FaceBoundary::OpenVent,
        other => {
            return Err(format!(
                "unknown kind `{other}`; use one of: velocity_inlet, volume_flow_inlet, \
                 abl_wind_inlet, pressure_outlet, no_slip_wall, moving_wall, symmetry, open_vent"
            ))
        }
    })
}

fn configure_part(part: &mut ScenePart, args: &Args) -> Result<(), String> {
    set(&mut part.name, args.text("rename")?.map(str::to_string));
    set(&mut part.visible, args.flag("visible")?);
    set(&mut part.thin_baffle, args.flag("thin_baffle")?);
    set(&mut part.emissivity, args.number("emissivity")?.map(|v| v.clamp(0.0, 1.0)));
    let contact = args.number("contact_resistance_cm2_kw")?;
    set(&mut part.contact_resistance_cm2_kw, contact.map(|v| v.clamp(0.0, 50.0)));
    if let Some(d) = args.vec3("translate")? {
        part.shape.translate(d);
    }
    if let Some(size) = args.vec3("box_size")? {
        if size.iter().any(|s| *s <= 0.0) {
            return Err(format!("`box_size` must be positive, got {size:?}"));
        }
        part.shape.set_box_size(size);
    }
    if args.flag("rotate_z_90")?.unwrap_or(false) {
        part.shape.rotate_z_90();
    }
    configure_heat(part, args)?;

    let axis = || -> Result<[f32; 3], String> {
        let axis = args.vec3("axis")?.unwrap_or([1.0, 0.0, 0.0]);
        if axis.iter().all(|a| a.abs() < 1e-6) {
            return Err("`axis` must not be zero".into());
        }
        Ok(axis)
    };
    let Some(role) = args.text("role")? else {
        return Ok(());
    };
    let (lo, hi) = part.shape.bounds();
    let center = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    part.role = match role {
        "solid_obstacle" | "solid" => PartRole::SolidObstacle {
            color_rgb: [0.64, 0.70, 0.78],
        },
        "supply_fan" => PartRole::SupplyFan {
            velocity: args.vec3("velocity")?.unwrap_or([2.0, 0.0, 0.0]),
        },
        "axial_fan" => PartRole::AxialFan {
            axis: axis()?,
            max_pressure_pa: args.number("max_pressure_pa")?.unwrap_or(85.0).max(0.0),
            max_flow_m3s: args.number("max_flow_m3s")?.unwrap_or(0.035).max(0.0),
            rpm: args.number("rpm")?.unwrap_or(3600.0),
        },
        "rotating_zone_mrf" | "mrf" => PartRole::RotatingZoneMrf {
            axis: axis()?,
            center: args.vec3("center")?.unwrap_or(center),
            rpm: args.number("rpm")?.unwrap_or(3000.0),
        },
        "exhaust_vent" => PartRole::ExhaustVent {
            gauge_pa: args.number("gauge_pa")?.unwrap_or(0.0),
        },
        "porous_filter" => PartRole::PorousFilter {
            loss_coeff: args.number("loss_coeff")?.unwrap_or(300.0).max(0.0),
        },
        "liquid_region" => PartRole::LiquidRegion,
        "species_source" => PartRole::SpeciesSource {
            emission_rate_ppm_m3s: args.number("emission_rate_ppm_m3s")?.unwrap_or(10.0).max(0.0),
        },
        other => {
            return Err(format!(
                "unknown role `{other}`; use one of: solid_obstacle, supply_fan, axial_fan, \
                 rotating_zone_mrf, exhaust_vent, porous_filter, liquid_region, species_source"
            ))
        }
    };
    Ok(())
}

fn configure_heat(part: &mut ScenePart, args: &Args) -> Result<(), String> {
    let material = args.text("solid_material_id")?;
    if let Some(id) = material {
        let solids = builtin_solids();
        if !solids.iter().any(|s| s.id == id) {
            let ids: Vec<_> = solids.iter().map(|s| s.id.as_str()).collect();
            return Err(format!("unknown solid_material_id `{id}`; use one of: {}", ids.join(", ")));
        }
    }
    let current = match &part.thermal {
        PartThermal::PowerWatts { material_id, .. } | PartThermal::ConductingSolid { material_id } => {
            Some(material_id.clone())
        }
        _ => None,
    };
    let material_id = material.map(str::to_string).or(current).unwrap_or_else(|| "al_6061".into());
    if let Some(watts) = args.number("power_watts")? {
        part.thermal = PartThermal::PowerWatts {
            watts: watts.max(0.0),
            material_id,
            max_safe_temp_c: args.number("max_safe_temp_c")?.unwrap_or(85.0),
        };
    } else if let Some(temp_c) = args.number("fixed_temp_c")? {
        part.thermal = PartThermal::FixedTempC { temp_c };
    } else if material.is_some() {
        match &mut part.thermal {
            PartThermal::PowerWatts { material_id: m, .. } => *m = material_id,
            other => *other = PartThermal::ConductingSolid { material_id },
        }
    }
    Ok(())
}

fn configure_view(view: &mut ViewportSettings, args: &Args) -> Result<(), String> {
    if let Some(field) = args.choice("field", &FieldKind::ALL.map(|f| (f.id(), f)))? {
        view.field = field;
        view.colormap = field.default_colormap();
    }
    let maps = [
        ("turbo", ColormapKind::Turbo),
        ("viridis", ColormapKind::Viridis),
        ("coolwarm", ColormapKind::Coolwarm),
        ("inferno", ColormapKind::Inferno),
    ];
    set(&mut view.colormap, args.choice("colormap", &maps)?);
    let axes = [("x", SliceAxis::X), ("y", SliceAxis::Y), ("z", SliceAxis::Z)];
    set(&mut view.slice_axis, args.choice("slice_axis", &axes)?);
    set(&mut view.slice_pos, args.number("slice_pos")?.map(|v| v.clamp(0.0, 1.0)));
    set(&mut view.slice_opacity, args.number("slice_opacity")?.map(|v| v.clamp(0.15, 0.98)));
    set(&mut view.show_slice, args.flag("show_slice")?);
    set(&mut view.show_streamlines, args.flag("show_streamlines")?);
    set(&mut view.show_vectors, args.flag("show_vectors")?);
    set(&mut view.show_contours, args.flag("show_contours")?);
    set(&mut view.show_peak, args.flag("show_peak")?);
    set(&mut view.show_isosurface, args.flag("show_isosurface")?);
    let modes = [
        ("solid", PartShadeMode::SolidCad),
        ("pressure", PartShadeMode::PressureSurface),
        ("xray", PartShadeMode::TranslucentXray),
    ];
    set(&mut view.part_mode, args.choice("part_mode", &modes)?);
    set(&mut view.scale_lock, args.flag("scale_lock")?);
    set(&mut view.scale_min, args.number("scale_min")?);
    set(&mut view.scale_max, args.number("scale_max")?);
    if view.scale_lock && view.scale_max <= view.scale_min {
        return Err(format!(
            "`scale_max` ({}) must be larger than `scale_min` ({})",
            view.scale_max, view.scale_min
        ));
    }
    Ok(())
}

fn export_results(
    project: &Project,
    engine: &SimulationEngine,
    view: &ViewportSettings,
    camera: &OrbitCamera,
    path: &Path,
    lang: Language,
    host: &dyn Host,
) -> Result<(), String> {
    let (grid, fields) = (engine.grid(), engine.fields());
    match extension(path).as_str() {
        "vtk" => write_file(path, export_vtk(grid, fields)),
        "vti" => {
            let fluid = project.domain.fluid();
            write_file(path, export_vti_xml(grid, fields, fluid.kinematic_viscosity, fluid.density))
        }
        "csv" => {
            let axis = view.slice_axis.index();
            let last = grid.dims[axis] - 1;
            let idx = ((view.slice_pos * last as f32).round() as usize).min(last);
            write_file(path, export_slice_csv(grid, fields, axis, idx))
        }
        "obj" => {
            let mut lines = view.clone();
            lines.show_streamlines = true;
            let geom = build_scene_geometry(project, grid, fields, &lines, 0.0);
            write_file(path, export_colored_mesh_obj(&geom.streamline_mesh, "KFlow_Streamlines"))
        }
        "md" => {
            write_file(path, export_markdown_report(project, &engine.summary(project), lang))
        }
        "html" | "htm" => {
            let shots: Vec<(&str, String)> = report_views(project, view, camera, lang.is_ko())
                .iter()
                .map(|(caption, vs, cam)| {
                    let png = host.render_png(project, engine, vs, cam, [960, 560])?;
                    Ok((*caption, encode_png_base64(&png)))
                })
                .collect::<Result<_, String>>()?;
            let html = export_client_html_report(
                project,
                &engine.summary(project),
                &engine.history,
                &engine.probe_history,
                None,
                &shots,
                lang,
            );
            write_file(path, html)
        }
        other => Err(format!(
            "cannot export `.{other}`; use one of: .vti, .vtk, .csv, .obj, .md, .html"
        )),
    }
}
