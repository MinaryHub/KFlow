use kflow_mcp_core::McpRouter;
use serde_json::json;

#[test]
fn test_mcp_full_cfd_workflow() {
    let mut router = McpRouter::new(true);

    // 1. Initialize handshake
    let init = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-06-18" }
        }))
        .expect("init reply");
    assert_eq!(init["result"]["serverInfo"]["name"], "kflow");

    // 2. Discover tools
    let tools = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .expect("tools reply");
    let list = tools["result"]["tools"].as_array().expect("tools array");
    assert!(list.len() >= 22, "expected >= 22 MCP tools, got {}", list.len());

    // 3. Load room ventilation preset on Fast grid + run 40 steps
    let load = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "load_preset",
                "arguments": { "preset_id": "room_ventilation" }
            }
        }))
        .expect("load reply");
    assert!(load["result"]["isError"].is_null());

    let cfg = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "configure_domain",
                "arguments": { "grid_preset": "fast", "backend": "cpu", "altitude_m": 1500.0 }
            }
        }))
        .expect("cfg reply");
    assert!(cfg["result"]["isError"].is_null());

    let run = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "run_simulation",
                "arguments": { "steps": 40 }
            }
        }))
        .expect("run reply");
    assert!(run["result"]["isError"].is_null());
    let txt = run["result"]["content"][0]["text"].as_str().unwrap();
    let val: serde_json::Value = serde_json::from_str(txt).unwrap();
    assert_eq!(val["steps_completed"], 40);
    assert!(val["summary"]["max_velocity_m_s"].as_f64().unwrap() > 0.1);

    // 4. Probe a room point and manage pinned virtual anemometer probes
    let probe = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "probe_point",
                "arguments": { "position": [1.5, 1.5, 1.2] }
            }
        }))
        .expect("probe reply");
    assert!(probe["result"]["isError"].is_null());

    let add_probe = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "manage_probes",
                "arguments": {
                    "action": "add",
                    "name": "Desk Sensor",
                    "position": [1.8, 1.4, 1.0]
                }
            }
        }))
        .expect("add probe reply");
    assert!(add_probe["result"]["isError"].is_null());

    // 5. Run a quick 2-point fluid parametric sweep via MCP
    let sweep = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "run_parametric_sweep",
                "arguments": {
                    "param": "inlet_velocity",
                    "values": [1.0, 3.0],
                    "steps": 30,
                    "fast_grid": true
                }
            }
        }))
        .expect("sweep reply");
    assert!(sweep["result"]["isError"].is_null());
}

fn call(router: &mut McpRouter, name: &str, arguments: serde_json::Value) -> Result<serde_json::Value, String> {
    let reply = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        }))
        .expect("a request with an id gets a reply");
    let text = reply["result"]["content"][0]["text"].as_str().expect("text").to_string();
    if reply["result"]["isError"] == true {
        Err(text)
    } else {
        Ok(serde_json::from_str(&text).expect("JSON result"))
    }
}

/// A typo must not silently solve something else, nor leave half of a change behind.
#[test]
fn mistakes_are_reported_and_change_nothing() {
    let mut router = McpRouter::new(true);
    call(&mut router, "load_preset", json!({ "preset_id": "wind_tunnel" })).unwrap();
    call(&mut router, "configure_domain", json!({ "grid_preset": "fast", "backend": "cpu" })).unwrap();
    call(&mut router, "run_simulation", json!({ "steps": 20 })).unwrap();
    let before = call(&mut router, "get_status", json!({})).unwrap();

    for (tool, args, hint) in [
        ("load_preset", json!({ "preset_id": "wind_tunel" }), "wind_tunnel"),
        ("configure_domain", json!({ "altitude_m": 900.0, "grid_preset": "finest" }), "ultra"),
        ("configure_domain", json!({ "altitude_m": 900.0, "fluid_id": "lava" }), "water"),
        ("configure_domain", json!({ "altitude_m": "high" }), "number"),
        ("configure_domain", json!({ "domain_min": [1.0, 1.0, 1.0], "domain_max": [1.0, 2.0, 2.0] }), "volume"),
        ("set_boundary", json!({ "face": "left", "kind": "open_vent" }), "min_x"),
        ("set_boundary", json!({ "face": "min_x", "kind": "velocity_inlet", "velocity": [1.0, 2.0] }), "three"),
        ("configure_part", json!({ "part_id": 999, "role": "porous_filter" }), "999"),
        ("configure_part", json!({ "part_id": 1, "translate": [0.1, 0.0, 0.0], "role": "filter" }), "porous_filter"),
        ("add_box_part", json!({ "name": "b", "min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 1.0] }), "larger"),
        ("probe_point", json!({ "position": [99.0, 0.0, 0.0] }), "outside"),
        ("set_view", json!({ "field": "speed" }), "velocity"),
        ("capture_viewport", json!({ "width": 100000 }), "4096"),
        ("run_parametric_sweep", json!({ "param": "inlet_velocity", "values": [1.0, "2"] }), "numbers"),
    ] {
        let why = call(&mut router, tool, args.clone()).expect_err(&format!("{tool} {args}"));
        assert!(why.contains(hint), "{tool} {args}: {why}");
    }
    assert_eq!(call(&mut router, "get_status", json!({})).unwrap(), before);
}

#[test]
fn stop_criteria_keep_the_running_solution() {
    let mut router = McpRouter::new(true);
    call(&mut router, "load_preset", json!({ "preset_id": "wind_tunnel" })).unwrap();
    call(&mut router, "configure_domain", json!({ "cells_along_x": 24, "backend": "cpu" })).unwrap();
    call(&mut router, "run_simulation", json!({ "steps": 20 })).unwrap();
    let set = json!({ "auto_stop_converged": true, "convergence_vel_tol": 0.002 });
    let res = call(&mut router, "configure_domain", set).unwrap();
    assert_eq!(res["simulation_restarted"], false);
    let status = call(&mut router, "get_status", json!({})).unwrap();
    assert_eq!(status["steps_completed"], 20);

    let run = call(&mut router, "run_simulation", json!({ "until_converged": true })).unwrap();
    assert_eq!(run["converged"], true);
    assert!(run["steps_completed"].as_u64().unwrap() < 4000);
}

#[test]
fn heated_part_and_reports_through_mcp() {
    let mut router = McpRouter::new(true);
    call(&mut router, "load_preset", json!({ "preset_id": "wind_tunnel" })).unwrap();
    let set = json!({ "cells_along_x": 24, "backend": "cpu", "thermal_enabled": true, "ambient_temp_c": 20.0 });
    call(&mut router, "configure_domain", set).unwrap();
    let chip = json!({
        "name": "chip", "min": [0.2, -0.1, 0.5], "max": [0.5, 0.1, 0.8],
        "power_watts": 400.0, "solid_material_id": "al_6061"
    });
    let added = call(&mut router, "add_box_part", chip).unwrap();
    assert!(added["part"]["heat"].as_str().unwrap().contains("400"));
    let run = call(&mut router, "run_simulation", json!({ "steps": 60 })).unwrap();
    assert!(run["summary"]["max_temp_c"].as_f64().unwrap() > 20.5);

    let dir = std::env::temp_dir().join(format!("kflow-mcp-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, start) in [("a.vti", "<?xml"), ("a.md", "#"), ("a.csv", "x")] {
        let path = dir.join(file);
        call(&mut router, "export_results", json!({ "path": path, "language": "en" })).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.trim_start().starts_with(start), "{file}: {}", &text[..text.len().min(60)]);
    }
    std::fs::remove_dir_all(&dir).unwrap();

    call(&mut router, "remove_part", json!({ "name": "chip" })).unwrap();
    assert!(call(&mut router, "remove_part", json!({ "name": "chip" })).is_err());
}
