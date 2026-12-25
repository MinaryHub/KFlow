//! Loopback socket bridge (`bridge.json`) between a running KFlow GUI window and `kflow-mcp`.
//!
//! Mirrors Kreate's security model: binds strictly to `127.0.0.1:0` and writes a
//! 128-bit cryptographic token + port to `bridge.json` in KFlow's user config directory
//! with `0600` owner-only permissions on Unix.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, SystemTime};

use serde_json::{json, Value};

/// How long a caller waits for the window. Solving can take minutes, everything else is quick.
fn answer_timeout(method: &str) -> Duration {
    Duration::from_secs(match method {
        "run_simulation" | "run_parametric_sweep" | "run_grid_independence" => 3600,
        _ => 120,
    })
}

const BAD_TOKEN: &str = "invalid bridge token";

pub struct BridgeRequest {
    pub method: String,
    pub params: Value,
    reply: Sender<Result<Value, String>>,
}

impl BridgeRequest {
    pub fn answer(self, result: Result<Value, String>) {
        let _ = self.reply.send(result);
    }
}

pub struct BridgeServer {
    requests: Receiver<BridgeRequest>,
    info_path: PathBuf,
    pid_path: PathBuf,
    pub port: u16,
}

impl BridgeServer {
    pub fn kflow_config_dir() -> Option<PathBuf> {
        if cfg!(windows) {
            std::env::var_os("APPDATA").map(|b| Path::new(&b).join("KFlow"))
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(|b| Path::new(&b).join("kflow"))
                .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config/kflow")))
        }
    }

    pub fn start(wake: impl Fn() + Send + Sync + 'static) -> std::io::Result<Self> {
        let dir = Self::kflow_config_dir()
            .ok_or_else(|| std::io::Error::other("cannot resolve KFlow config dir"))?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let token = generate_token()?;
        let pid = std::process::id();

        let payload = serde_json::to_vec_pretty(&json!({
            "port": port,
            "token": token,
            "pid": pid,
            "version": env!("CARGO_PKG_VERSION"),
        }))?;

        let info_path = dir.join("bridge.json");
        let pid_path = dir.join("bridges").join(format!("{pid}.json"));
        write_owner_only(&info_path, &payload)?;
        let _ = write_owner_only(&pid_path, &payload);

        let (tx, rx) = mpsc::channel::<BridgeRequest>();
        let wake = std::sync::Arc::new(wake);

        std::thread::Builder::new()
            .name("kflow-bridge".into())
            .spawn(move || {
                for incoming in listener.incoming().flatten() {
                    let tx = tx.clone();
                    let token = token.clone();
                    let wake = wake.clone();
                    std::thread::spawn(move || handle_conn(incoming, &token, tx, &*wake));
                }
            })?;

        Ok(Self {
            requests: rx,
            info_path,
            pid_path,
            port,
        })
    }

    pub fn pending(&self) -> Vec<BridgeRequest> {
        self.requests.try_iter().collect()
    }
}

impl Drop for BridgeServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.pid_path);
        let mine = std::fs::read_to_string(&self.info_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.get("pid").and_then(Value::as_u64))
            .is_none_or(|p| p == u64::from(std::process::id()));
        if mine {
            let _ = std::fs::remove_file(&self.info_path);
        }
    }
}

fn handle_conn(
    stream: TcpStream,
    expected_token: &str,
    tx: Sender<BridgeRequest>,
    wake: &(dyn Fn() + Send + Sync),
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let reader = BufReader::new(stream);

    for line in reader.lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            let _ = writeln!(writer, "{}", json!({"error": "invalid JSON"}));
            let _ = writer.flush();
            continue;
        };
        let tok = msg.get("token").and_then(Value::as_str).unwrap_or("");
        if tok != expected_token {
            let _ = writeln!(writer, "{}", json!({"error": BAD_TOKEN}));
            let _ = writer.flush();
            break;
        }
        let method = msg
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        let timeout = answer_timeout(&method);
        let (rtx, rrx) = mpsc::channel();
        if tx
            .send(BridgeRequest {
                method,
                params,
                reply: rtx,
            })
            .is_err()
        {
            break;
        }
        wake();

        let reply = match rrx.recv_timeout(timeout) {
            Ok(Ok(val)) => json!({ "ok": val }),
            Ok(Err(why)) => json!({ "error": why }),
            Err(RecvTimeoutError::Timeout) => {
                json!({ "error": "KFlow window timed out answering request" })
            }
            Err(RecvTimeoutError::Disconnected) => {
                json!({ "error": "the KFlow window was closed before it could answer" })
            }
        };
        if writeln!(writer, "{reply}")
            .and_then(|_| writer.flush())
            .is_err()
        {
            break;
        }
    }
}

fn generate_token() -> std::io::Result<String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

fn write_owner_only(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let _ = std::fs::remove_file(path);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(contents)?;
    f.flush()
}

pub struct BridgeClient;

impl BridgeClient {
    pub fn try_call_live_gui(method: &str, params: &Value) -> Option<Result<Value, String>> {
        let dir = BridgeServer::kflow_config_dir()?;
        let mut candidates = vec![dir.join("bridge.json")];
        if let Ok(entries) = std::fs::read_dir(dir.join("bridges")) {
            let mut pids: Vec<(SystemTime, PathBuf)> = entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .map(|e| {
                    let m = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    (m, e.path())
                })
                .collect();
            pids.sort_by_key(|a| std::cmp::Reverse(a.0));
            candidates.extend(pids.into_iter().map(|(_, p)| p));
        }

        for path in candidates {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(info) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let Some(port) = info.get("port").and_then(Value::as_u64) else {
                continue;
            };
            let Some(token) = info.get("token").and_then(Value::as_str) else {
                continue;
            };
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port as u16));
            let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250))
            else {
                continue;
            };
            // The window reports its own timeout first
            let _ = stream.set_read_timeout(Some(answer_timeout(method) + Duration::from_secs(5)));
            let req = json!({
                "token": token,
                "method": method,
                "params": params,
            });
            if writeln!(stream, "{req}")
                .and_then(|_| stream.flush())
                .is_err()
            {
                continue;
            }
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => continue,
                Ok(_) => {}
                // The window has the request: running it once more elsewhere would give an answer
                // for another project
                Err(e) => return Some(Err(format!("no answer from the KFlow window: {e}"))),
            }
            let Ok(reply) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(err) = reply.get("error").and_then(Value::as_str) {
                if err == BAD_TOKEN {
                    // Left over from a window that is gone; its port belongs to another one now
                    continue;
                }
                return Some(Err(err.to_string()));
            }
            return Some(Ok(reply.get("ok").cloned().unwrap_or(Value::Null)));
        }
        None
    }
}
