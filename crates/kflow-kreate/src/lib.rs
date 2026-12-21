//! Interoperability with **Kreate** (`MinaryHub/Kreate`):
//! 1. Direct file reader for `.kreate` documents and CAD/mesh formats
//!    (`.step`, `.stp`, `.stl`, `.obj`, `.glb`, `.gltf`, `.3mf`, `.ply`, `.fbx`) via `kreate-io`.
//! 2. Live RPC Bridge client (`bridge.json` / `bridges/<pid>.json`) to pull scenes or
//!    selected objects from a running Kreate window and send 3D CFD streamlines/iso-surfaces back.
//! 3. Live Collaborative Session participant (`kreate-collab`, TCP 7878) for real-time
//!    geometry-to-CFD synchronization as parts are edited in Kreate.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use kflow_model::{PartRole, PartShape, PartThermal, ScenePart};
use kflow_solver::{export_colored_mesh_obj, ColoredMesh};
use kreate_collab::client::{Connection, Incoming};
use kreate_collab::wire::Msg;
use kreate_collab::DEFAULT_PORT;
use kreate_io::ir::ImportScene;
use kreate_scene::Document;
use serde_json::{json, Value};

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "kreate", "step", "stp", "stl", "obj", "glb", "gltf", "3mf", "ply", "fbx",
];

/// Converts every mesh object in a `kreate_scene::Document` into KFlow `ScenePart`s in world metres.
pub fn parts_from_document(
    doc: &Document,
    source_label: &str,
    only_names: Option<&[String]>,
    start_id: u64,
) -> Result<Vec<ScenePart>, String> {
    let mut parts = Vec::new();
    let mut next_id = start_id;

    for (id, obj) in doc.objects() {
        if let Some(allowed) = only_names {
            if !allowed.is_empty() && !allowed.iter().any(|n| n == &obj.name) {
                continue;
            }
        }
        let Some(mesh_id) = obj.mesh() else {
            continue;
        };
        let Some(mesh) = doc.mesh(mesh_id) else {
            continue;
        };
        let tri = mesh.triangulate();
        if tri.indices.len() < 3 {
            continue;
        }
        let world = doc.world_transform(id);
        let vertices: Vec<[f32; 3]> = mesh
            .positions()
            .iter()
            .map(|p| {
                let wp = world.transform_point3(p.as_dvec3());
                [wp.x as f32, wp.y as f32, wp.z as f32]
            })
            .collect();
        let indices: Vec<[u32; 3]> = tri
            .indices
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();

        let mut role = infer_role_from_name(&obj.name);
        if let PartRole::RotatingZoneMrf { axis, center, rpm } = &mut role {
            let lo_hi = PartShape::TriMesh {
                vertices: vertices.clone(),
                indices: indices.clone(),
                source_label: String::new(),
            }
            .bounds();
            *center = [
                0.5 * (lo_hi.0[0] + lo_hi.1[0]),
                0.5 * (lo_hi.0[1] + lo_hi.1[1]),
                0.5 * (lo_hi.0[2] + lo_hi.1[2]),
            ];
            let _ = (axis, rpm);
        }
        let thermal = infer_thermal_from_name(&obj.name);
        let lower_name = obj.name.to_ascii_lowercase();
        let thin_baffle = lower_name.contains("baffle")
            || lower_name.contains("vane")
            || lower_name.contains("fin_sheet")
            || obj.name.contains("배플")
            || obj.name.contains("박판");
        parts.push(ScenePart {
            id: next_id,
            name: obj.name.clone(),
            visible: true,
            shape: PartShape::TriMesh {
                vertices,
                indices,
                source_label: source_label.to_string(),
            },
            role,
            thermal,
            fan_curve_pts: Vec::new(),
            porous_inertial_c2: [0.0; 3],
            emissivity: 0.85,
            contact_resistance_cm2_kw: 0.0,
            thin_baffle,
        });
        next_id += 1;
    }

    if parts.is_empty() {
        return Err("문서에 가져올 3D 메시 객체가 없습니다 (No mesh objects found in scene)".into());
    }
    Ok(parts)
}

/// Smart-infers fluid CFD role from Kreate object naming conventions
/// (e.g. `"Axial_Fan"`, `"MRF_Zone"`, `"Supply_Inlet"`, `"Exhaust_Vent"`, `"Porous_Filter"`, `"Water_Tank"`, `"CO2_Source"`),
/// defaulting to an impermeable `SolidObstacle`.
fn infer_role_from_name(name: &str) -> PartRole {
    let lower = name.to_ascii_lowercase();

    if lower.contains("mrf") || lower.contains("rotor_zone") || name.contains("회전영역") {
        return PartRole::RotatingZoneMrf {
            axis: [1.0, 0.0, 0.0],
            center: [0.0, 0.0, 0.0],
            rpm: 3000.0,
        };
    }
    if lower.contains("exhaust") || lower.contains("outlet") || name.contains("배기") {
        return PartRole::ExhaustVent { gauge_pa: 0.0 };
    }
    if lower.contains("axial") || lower.contains("impeller") || lower.contains("rotor") || name.contains("축류팬") {
        return PartRole::AxialFan {
            axis: [1.0, 0.0, 0.0],
            max_pressure_pa: 80.0,
            max_flow_m3s: 0.02,
            rpm: 3000.0,
        };
    }
    if lower.contains("fan") || lower.contains("inlet") || lower.contains("supply") || name.contains("급기") || name.contains("팬") {
        return PartRole::SupplyFan {
            velocity: [2.5, 0.0, 0.0],
        };
    }
    if lower.contains("filter") || lower.contains("porous") || lower.contains("mesh") || name.contains("필터") {
        return PartRole::PorousFilter { loss_coeff: 20.0 };
    }
    if lower.contains("water") || lower.contains("liquid") || name.contains("물") || name.contains("액체") {
        return PartRole::LiquidRegion;
    }
    if lower.contains("co2") || lower.contains("smoke") || lower.contains("species") || name.contains("가스") {
        return PartRole::SpeciesSource {
            emission_rate_ppm_m3s: 5.0,
        };
    }

    PartRole::SolidObstacle {
        color_rgb: [0.64, 0.70, 0.78],
    }
}

/// Smart-infers Conjugate Heat Transfer (CHT) / heat-source properties from CAD part names.
fn infer_thermal_from_name(name: &str) -> PartThermal {
    let lower = name.to_ascii_lowercase();
    if lower.contains("cpu")
        || lower.contains("gpu")
        || lower.contains("chip")
        || lower.contains("heater")
        || name.contains("발열")
        || name.contains("히터")
    {
        return PartThermal::PowerWatts {
            watts: 65.0,
            material_id: "silicon_die".into(),
            max_safe_temp_c: 85.0,
        };
    }
    if lower.contains("battery") || name.contains("배터리") {
        return PartThermal::PowerWatts {
            watts: 30.0,
            material_id: "al_6061".into(),
            max_safe_temp_c: 55.0,
        };
    }
    if lower.contains("copper") || lower.contains("coldplate") || name.contains("구리") {
        return PartThermal::ConductingSolid {
            material_id: "copper".into(),
        };
    }
    if lower.contains("heatsink") || lower.contains("fin") || name.contains("방열판") {
        return PartThermal::ConductingSolid {
            material_id: "al_6061".into(),
        };
    }
    if lower.contains("pcb") || name.contains("기판") {
        return PartThermal::ConductingSolid {
            material_id: "pcb_fr4".into(),
        };
    }
    PartThermal::DefaultRole
}

/// Reads `.kreate` or standard CAD/mesh bytes (`STEP`, `STL`, `OBJ`, `glTF/GLB`, `3MF`, `PLY`, `FBX`) into `ScenePart`s.
pub fn read_kreate_or_cad_bytes(
    filename: &str,
    bytes: &[u8],
    unit_scale_override: Option<f32>,
    start_id: u64,
) -> Result<Vec<ScenePart>, String> {
    let path = Path::new(filename);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("KreateModel");

    if ext == "kreate" {
        let loaded = kreate_io::container::read_slice(bytes).map_err(|e| e.to_string())?;
        return parts_from_document(&loaded.document, filename, None, start_id);
    }

    let text = || String::from_utf8_lossy(bytes).into_owned();
    let mut scene: ImportScene = match ext.as_str() {
        "step" | "stp" => {
            kreate_io::step_read::parse_step(&text(), stem).map_err(|e| e.to_string())?
        }
        "stl" => {
            let mut s = kreate_io::stl::parse_stl(bytes, &Default::default())
                .map_err(|e| e.to_string())?;
            // STL has no unit header; if bounds exceed 5 m, convert mm -> m automatically unless overridden.
            if unit_scale_override.is_none() {
                let mut max_coord = 0.0f32;
                for m in &s.meshes {
                    for p in &m.positions {
                        max_coord = max_coord.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
                    }
                }
                if max_coord > 8.0 {
                    s.source.unit_scale = 0.001;
                }
            }
            s
        }
        "obj" => kreate_io::obj::parse_obj(&text(), Default::default()).map_err(|e| e.to_string())?,
        "glb" | "gltf" => kreate_io::gltf_import::parse_gltf(bytes, &Default::default())
            .map_err(|e| e.to_string())?,
        "3mf" => kreate_io::threemf::parse_3mf(bytes).map_err(|e| e.to_string())?,
        "ply" => kreate_io::ply::parse_ply(bytes, stem).map_err(|e| e.to_string())?,
        "fbx" => kreate_io::parse_fbx(bytes, &|_| None).map_err(|e| e.to_string())?,
        _ => {
            return Err(format!(
                "지원하지 않는 파일 확장자 `.{ext}` (지원: {})",
                SUPPORTED_EXTENSIONS.join(", ")
            ))
        }
    };

    if let Some(scale) = unit_scale_override.filter(|s| s.is_finite() && *s > 0.0) {
        scene.source.unit_scale = scale;
    }

    let mut doc = Document::new();
    let _ = kreate_io::build::build_into(&scene, &mut doc);
    parts_from_document(&doc, filename, None, start_id)
}

pub fn read_kreate_or_cad_file(
    path: &Path,
    unit_scale_override: Option<f32>,
    start_id: u64,
) -> Result<Vec<ScenePart>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.kreate");
    read_kreate_or_cad_bytes(label, &bytes, unit_scale_override, start_id)
}

// ---------------------------------------------------------------------------
// Mode 2: Live Kreate Local Bridge (`bridge.json` / `bridges/<pid>.json`)
// ---------------------------------------------------------------------------

pub struct KreateBridgeClient {
    port: u16,
    token: String,
}

impl KreateBridgeClient {
    /// Locates Kreate's `bridge.json` in `%APPDATA%\Kreate` (Windows) or
    /// `$XDG_CONFIG_HOME/kreate` / `~/.config/kreate` (macOS/Linux).
    pub fn kreate_bridge_dir() -> Option<PathBuf> {
        if cfg!(windows) {
            std::env::var_os("APPDATA").map(|b| Path::new(&b).join("Kreate"))
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(|b| Path::new(&b).join("kreate"))
                .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config/kreate")))
        }
    }

    pub fn connect() -> Result<Self, String> {
        let dir = Self::kreate_bridge_dir()
            .ok_or_else(|| "Kreate 설정 폴더를 찾을 수 없습니다".to_string())?;
        let mut candidates = Vec::new();
        if let Ok(pid) = std::env::var("KREATE_BRIDGE_PID") {
            candidates.push(dir.join("bridges").join(format!("{}.json", pid.trim())));
        }
        candidates.push(dir.join("bridge.json"));
        if let Ok(entries) = std::fs::read_dir(dir.join("bridges")) {
            let mut pids: Vec<(SystemTime, PathBuf)> = entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .map(|e| {
                    let t = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    (t, e.path())
                })
                .collect();
            pids.sort_by_key(|a| std::cmp::Reverse(a.0));
            candidates.extend(pids.into_iter().map(|(_, p)| p));
        }

        for path in candidates {
            if let Ok(client) = Self::from_file(&path) {
                return Ok(client);
            }
        }
        Err(
            "실행 중인 Kreate를 찾을 수 없습니다. 먼저 Kreate를 실행한 뒤 다시 시도해 주세요 (Kreate bridge.json not active)."
                .into(),
        )
    }

    fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let info: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let port = info
            .get("port")
            .and_then(Value::as_u64)
            .ok_or("missing port")? as u16;
        let token = info
            .get("token")
            .and_then(Value::as_str)
            .ok_or("missing token")?
            .to_string();
        // Verify socket is reachable
        let _ = TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(400),
        )
        .map_err(|e| e.to_string())?;
        Ok(Self { port, token })
    }

    pub fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let stream = TcpStream::connect(("127.0.0.1", self.port)).map_err(|e| e.to_string())?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let mut writer = stream.try_clone().map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(stream);

        let req = json!({
            "token": self.token,
            "method": method,
            "params": params,
        });
        writeln!(writer, "{req}").map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;

        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let reply: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(err) = reply.get("error").and_then(Value::as_str) {
            return Err(err.to_string());
        }
        Ok(reply.get("ok").cloned().unwrap_or(Value::Null))
    }

    /// Pulls all mesh objects (or only currently selected objects) from the running Kreate window!
    pub fn import_live_parts(
        &self,
        selected_only: bool,
        start_id: u64,
    ) -> Result<(Vec<ScenePart>, String), String> {
        let mut selected_names = Vec::new();
        if selected_only {
            if let Ok(ctx) = self.call("context", json!({})) {
                if let Some(arr) = ctx.get("selected").and_then(Value::as_array) {
                    for v in arr {
                        if let Some(s) = v.as_str() {
                            selected_names.push(s.to_string());
                        }
                    }
                }
            }
        }

        // Ask Kreate to write a lossless binary `.glb` snapshot to a temp file and parse via `kreate-io`.
        let tmp_glb = std::env::temp_dir().join(format!("kflow_kreate_sync_{}.glb", std::process::id()));
        let path_str = tmp_glb.to_string_lossy().into_owned();
        self.call("export", json!({ "path": path_str }))?;
        let bytes = std::fs::read(&tmp_glb).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&tmp_glb);

        let scene = kreate_io::gltf_import::parse_gltf(&bytes, &Default::default())
            .map_err(|e| e.to_string())?;
        let mut doc = Document::new();
        let _ = kreate_io::build::build_into(&scene, &mut doc);

        let filter = if selected_only && !selected_names.is_empty() {
            Some(selected_names.as_slice())
        } else {
            None
        };
        let parts = parts_from_document(&doc, "Kreate Live Bridge", filter, start_id)?;
        let note = format!(
            "Kreate (port {})에서 {}개 부품 형상을 가져왔습니다",
            self.port,
            parts.len()
        );
        Ok((parts, note))
    }

    /// Sends a 3D CFD visualization mesh (streamline tubes or fluid iso-surfaces) directly into Kreate!
    pub fn send_visual_mesh(&self, mesh: &ColoredMesh, object_name: &str) -> Result<String, String> {
        if mesh.indices.is_empty() {
            return Err("내보낼 유선/등치면 메시가 비어 있습니다. 먼저 해석을 실행하세요.".into());
        }
        let tmp_obj = std::env::temp_dir().join(format!("{object_name}.obj"));
        let obj_text = export_colored_mesh_obj(mesh, object_name);
        std::fs::write(&tmp_obj, obj_text).map_err(|e| e.to_string())?;
        let path_str = tmp_obj.to_string_lossy().into_owned();
        self.call("import", json!({ "path": path_str }))?;
        Ok(format!(
            "Kreate 씬으로 `{object_name}` 메시({} 삼각형)를 전송했습니다",
            mesh.indices.len() / 3
        ))
    }
}

// ---------------------------------------------------------------------------
// Mode 3: Live Kreate Collaborative Session (`kreate-collab`, TCP 7878)
// ---------------------------------------------------------------------------

const ROOM: &str = "main";

#[derive(Clone, Debug)]
pub enum SessionEvent {
    Joined { site: u16, peers: usize },
    WaitingForScene,
    SceneUpdated { part_count: usize, edits: u64 },
    Offline(String),
}

pub struct KreateSessionLink {
    address: String,
    key: String,
    conn: Option<Connection>,
    doc: Document,
    live: bool,
    edits: u64,
    next_try: Instant,
}

impl KreateSessionLink {
    pub fn new(address: &str, key: &str) -> Self {
        let addr = if address.contains(':') {
            address.trim().to_string()
        } else {
            format!("{}:{DEFAULT_PORT}", address.trim())
        };
        Self {
            address: addr,
            key: key.trim().to_string(),
            conn: None,
            doc: Document::new(),
            live: false,
            edits: 0,
            next_try: Instant::now(),
        }
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    pub fn is_live(&self) -> bool {
        self.live
    }

    pub fn edits(&self) -> u64 {
        self.edits
    }

    pub fn extract_parts(&self, start_id: u64) -> Result<Vec<ScenePart>, String> {
        parts_from_document(&self.doc, "Kreate Shared Session", None, start_id)
    }

    pub fn poll(&mut self) -> Vec<SessionEvent> {
        let mut events = Vec::new();
        if self.conn.is_none() && Instant::now() >= self.next_try {
            match Connection::open(&self.address, "KFlow", ROOM, &self.key) {
                Ok(c) => self.conn = Some(c),
                Err(e) => {
                    self.next_try = Instant::now() + Duration::from_secs(2);
                    events.push(SessionEvent::Offline(e.to_string()));
                    return events;
                }
            }
        }

        let arrived = match &self.conn {
            Some(c) => c.poll(),
            None => Vec::new(),
        };

        for item in arrived {
            match item {
                Incoming::Frame(frame) => match frame.msg {
                    Msg::Welcome {
                        site,
                        peers,
                        seeded,
                        ..
                    } => {
                        if !seeded {
                            // Never overwrite an empty session with an empty scene!
                            self.conn = None;
                            self.live = false;
                            self.next_try = Instant::now() + Duration::from_secs(2);
                            events.push(SessionEvent::WaitingForScene);
                            break;
                        }
                        events.push(SessionEvent::Joined {
                            site,
                            peers: peers.len(),
                        });
                    }
                    Msg::Snapshot { .. } => {
                        let mut fresh = Document::new();
                        match kreate_io::sync::apply(&mut fresh, &frame.body) {
                            Ok(_) => {
                                self.doc = fresh;
                                self.live = true;
                                self.edits = 0;
                                let cnt = self.doc.objects().filter(|(_, o)| o.mesh().is_some()).count();
                                events.push(SessionEvent::SceneUpdated {
                                    part_count: cnt,
                                    edits: 0,
                                });
                            }
                            Err(e) => {
                                self.conn = None;
                                self.live = false;
                                self.next_try = Instant::now() + Duration::from_secs(2);
                                events.push(SessionEvent::Offline(e.to_string()));
                                break;
                            }
                        }
                    }
                    Msg::Applied { .. } if self.live => match kreate_io::sync::decode(&frame.body) {
                        Ok((patch, changes)) => {
                            self.doc.apply_patch(&patch, &changes);
                            self.edits += 1;
                            let cnt = self.doc.objects().filter(|(_, o)| o.mesh().is_some()).count();
                            events.push(SessionEvent::SceneUpdated {
                                part_count: cnt,
                                edits: self.edits,
                            });
                        }
                        Err(e) => {
                            self.conn = None;
                            self.live = false;
                            self.next_try = Instant::now() + Duration::from_secs(2);
                            events.push(SessionEvent::Offline(e.to_string()));
                            break;
                        }
                    },
                    Msg::Refused { reason } => {
                        self.conn = None;
                        self.live = false;
                        self.next_try = Instant::now() + Duration::from_secs(3);
                        events.push(SessionEvent::Offline(reason));
                        break;
                    }
                    _ => {}
                },
                Incoming::Closed(reason) => {
                    self.conn = None;
                    self.live = false;
                    self.next_try = Instant::now() + Duration::from_secs(2);
                    events.push(SessionEvent::Offline(reason));
                    break;
                }
            }
        }
        events
    }
}
