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
    assert!(list.len() >= 18, "expected >= 18 MCP tools, got {}", list.len());

    // 3. Load room HVAC preset on Fast grid + run 50 steps
    let load = router
        .handle_jsonrpc(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "load_preset",
                "arguments": { "preset_id": "room_hvac" }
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
                "arguments": { "grid_preset": "fast", "backend": "cpu" }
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
                "arguments": { "steps": 40, "thermal_substeps": 3 }
            }
        }))
        .expect("run reply");
    assert!(run["result"]["isError"].is_null());
    let txt = run["result"]["content"][0]["text"].as_str().unwrap();
    let val: serde_json::Value = serde_json::from_str(txt).unwrap();
    assert_eq!(val["steps_completed"], 40);
    assert!(val["summary"]["max_temp_c"].as_f64().unwrap() > 18.0);

    // 4. Probe a room point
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
}
