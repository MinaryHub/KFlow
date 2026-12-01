//! `kflow-mcp`: Model Context Protocol server for KFlow (stdio JSON-RPC 2.0 & Streamable HTTP).
//!
//! Connects automatically to a running KFlow GUI window via `bridge.json`, or
//! executes CFD & CHT simulations headlessly in-process when no GUI is open.

use kflow_mcp_core::{serve_http, serve_stdio, McpRouter};

fn main() {
    let mut standalone = false;
    let mut http_addr: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--standalone" => standalone = true,
            "--http" => {
                http_addr = args.next();
                if http_addr.is_none() {
                    eprintln!("error: --http requires <HOST:PORT>");
                    std::process::exit(2);
                }
            }
            "--version" | "-V" => {
                println!("kflow-mcp {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                eprintln!(
                    "kflow-mcp {}\nUsage: kflow-mcp [--standalone] [--http 127.0.0.1:8095]",
                    env!("CARGO_PKG_VERSION")
                );
                return;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let mut router = McpRouter::new(standalone);
    if let Some(addr) = http_addr {
        if let Err(e) = serve_http(&mut router, &addr) {
            eprintln!("kflow-mcp http error: {e}");
            std::process::exit(1);
        }
    } else if let Err(e) = serve_stdio(&mut router) {
        eprintln!("kflow-mcp stdio error: {e}");
        std::process::exit(1);
    }
}
