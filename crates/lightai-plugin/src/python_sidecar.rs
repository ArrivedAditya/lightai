//! Python sidecar adapter. Uses the user's own Python/`uv` environment; no
//! interpreter is bundled with LightAI.

use std::collections::VecDeque;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use lightai_config::{BackendConfig, PluginManifest, SidecarSettings};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::{
    GenerateDelta, GenerateRequest, GenerateResponse, HealthStatus, ModelPlugin, PluginError,
};

/// Sidecar-backed plugin for SDKs that only exist in Python.
pub struct PythonSidecarPlugin {
    manifest: PluginManifest,
    settings: SidecarSettings,
    process: Arc<Mutex<Option<SidecarProcess>>>,
    resolved_model: Arc<StdMutex<Option<String>>>,
}

impl PythonSidecarPlugin {
    pub fn new(manifest: PluginManifest, settings: SidecarSettings) -> Self {
        Self {
            manifest,
            settings,
            process: Arc::new(Mutex::new(None)),
            resolved_model: Arc::new(StdMutex::new(None)),
        }
    }

    fn set_resolved_model(&self, model: Option<String>) {
        if let Some(model) = model.filter(|model| !model.trim().is_empty()) {
            if let Ok(mut slot) = self.resolved_model.lock() {
                *slot = Some(model);
            }
        }
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(self.manifest.backend.timeout_seconds.unwrap_or(900))
    }

    async fn ensure_process(&self, slot: &mut Option<SidecarProcess>) -> Result<(), PluginError> {
        if slot.is_none() {
            *slot = Some(SidecarProcess::spawn(&self.manifest.backend, &self.settings).await?);
        }
        let process = slot.as_mut().expect("sidecar process was just created");
        if !process.initialized {
            process.initialize().await?;
        }
        Ok(())
    }
}

#[async_trait]
impl ModelPlugin for PythonSidecarPlugin {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn resolved_model(&self) -> Option<String> {
        self.resolved_model
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
    }

    async fn generate(&self, request: GenerateRequest) -> Result<GenerateResponse, PluginError> {
        let mut stream = self.generate_stream(request).await?;
        let mut content = String::new();
        let mut final_response = None;
        while let Some(item) = stream.next().await {
            match item? {
                GenerateDelta::Text(delta) => content.push_str(&delta),
                GenerateDelta::Done(response) => final_response = Some(response),
            }
        }
        Ok(final_response.unwrap_or_else(|| GenerateResponse::text(content)))
    }

    async fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> Result<BoxStream<'static, Result<GenerateDelta, PluginError>>, PluginError> {
        if request.cancel.is_cancelled() {
            return Err(PluginError::Cancelled);
        }
        let process = self.process.clone();
        let resolved_model = self.resolved_model.clone();
        let settings = self.settings.clone();
        let backend = self.manifest.backend.clone();
        let timeout = self.timeout();
        let cancel = request.cancel.clone();
        let stream = try_stream! {
            let deadline = tokio::time::Instant::now() + timeout;
            let started = Instant::now();
            let mut guard = process.lock().await;
            if guard.is_none() {
                match SidecarProcess::spawn(&backend, &settings).await {
                    Ok(spawned) => *guard = Some(spawned),
                    Err(error) => Err(error)?,
                }
            }
            if !guard.as_ref().expect("sidecar was spawned").initialized {
                let result = {
                    let sidecar = guard.as_mut().expect("sidecar was spawned");
                    tokio::time::timeout_at(deadline, sidecar.initialize())
                        .await
                        .unwrap_or_else(|_| {
                            Err(PluginError::Backend(format!(
                                "python sidecar timed out after {}s",
                                timeout.as_secs()
                            )))
                        })
                };
                if let Err(error) = result {
                    if let Some(mut process) = guard.take() {
                        process.terminate().await;
                    }
                    Err(error)?;
                }
            }

            let request_id = {
                let sidecar = guard.as_mut().expect("sidecar was initialized");
                sidecar.begin_generate(&request).await
            };
            let request_id = match request_id {
                Ok(id) => id,
                Err(error) => {
                    if let Some(mut process) = guard.take() {
                        process.terminate().await;
                    }
                    Err(error)?;
                    unreachable!()
                }
            };

            let mut deltas = String::new();
            loop {
                let result = {
                    let sidecar = guard.as_mut().expect("sidecar was initialized");
                    tokio::select! {
                        _ = cancel.cancelled() => Err(PluginError::Cancelled),
                        outcome = tokio::time::timeout_at(
                            deadline,
                            sidecar.read_response(request_id, None),
                        ) => match outcome {
                            Ok(Ok(value)) => Ok(value),
                            Ok(Err(error)) => Err(error),
                            Err(_) => Err(PluginError::Backend(format!(
                                "python sidecar timed out after {}s",
                                timeout.as_secs()
                            ))),
                        },
                    }
                };
                let response = match result {
                    Ok(response) => response,
                    Err(error) => {
                        if let Some(mut process) = guard.take() {
                            process.terminate().await;
                        }
                        Err(error)?;
                        unreachable!()
                    }
                };
                if let Some(error) = response.get("error") {
                    let error = PluginError::Sidecar(format!("generate failed: {error}"));
                    if let Some(mut process) = guard.take() {
                        process.terminate().await;
                    }
                    Err(error)?;
                    unreachable!()
                }
                if response.get("event").and_then(Value::as_str) == Some("delta") {
                    if let Some(delta) = response.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            deltas.push_str(delta);
                            yield GenerateDelta::Text(delta.to_owned());
                        }
                    }
                    continue;
                }
                if response.get("id").and_then(Value::as_u64) != Some(request_id) {
                    continue;
                }
                let result = response.get("result").cloned().unwrap_or(Value::Null);
                let content = result
                    .get("content")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or(deltas);
                let tokens_in = result
                    .pointer("/usage/tokens_in")
                    .or_else(|| result.pointer("/usage/prompt_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let tokens_out = result
                    .pointer("/usage/tokens_out")
                    .or_else(|| result.pointer("/usage/completion_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or_else(|| content.split_whitespace().count() as u64);
                let label = guard
                    .as_ref()
                    .map(|sidecar| sidecar.label.clone())
                    .unwrap_or_default();
                let mut metadata = result
                    .get("metadata")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if let Some(model) = metadata.get("model").and_then(Value::as_str) {
                    if let Ok(mut slot) = resolved_model.lock() {
                        *slot = Some(model.to_owned());
                    }
                }
                if let Value::Object(map) = &mut metadata {
                    map.entry("backend").or_insert(json!("python_sidecar"));
                    map.insert("command".into(), json!(label));
                }
                yield GenerateDelta::Done(GenerateResponse {
                    content,
                    tokens_in,
                    tokens_out,
                    latency_ms: started.elapsed().as_secs_f64() * 1000.0,
                    metadata,
                });
                break;
            }
        };
        Ok(Box::pin(stream))
    }

    async fn health(&self) -> HealthStatus {
        if !self.manifest.plugin.enabled {
            return HealthStatus::Disabled;
        }
        let mut guard = self.process.lock().await;
        if let Err(error) = self.ensure_process(&mut guard).await {
            if let Some(mut process) = guard.take() {
                process.terminate().await;
            }
            return HealthStatus::Unreachable {
                reason: error.to_string(),
            };
        }
        let result = {
            let process = guard.as_mut().expect("sidecar process was initialized");
            tokio::time::timeout(Duration::from_secs(10), process.health()).await
        };
        match result {
            Ok(Ok(healthy)) => {
                let model = guard
                    .as_ref()
                    .and_then(|process| process.resolved_model.clone());
                self.set_resolved_model(model);
                healthy
            }
            Ok(Err(error)) => {
                if let Some(mut process) = guard.take() {
                    process.terminate().await;
                }
                HealthStatus::Unreachable {
                    reason: error.to_string(),
                }
            }
            Err(_) => {
                if let Some(mut process) = guard.take() {
                    process.terminate().await;
                }
                HealthStatus::Unreachable {
                    reason: "sidecar health check timed out".into(),
                }
            }
        }
    }
}

struct SidecarProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    next_id: u64,
    initialized: bool,
    label: String,
    config: Value,
    resolved_model: Option<String>,
    stderr_tail: Arc<StdMutex<VecDeque<String>>>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
}

impl SidecarProcess {
    async fn spawn(
        backend: &BackendConfig,
        settings: &SidecarSettings,
    ) -> Result<Self, PluginError> {
        let command = resolve_command(backend, settings)?;
        let config = sidecar_config(backend);
        let mut process = Command::new(&command.program);
        process.args(&command.args);
        process.stdin(Stdio::piped());
        process.stdout(Stdio::piped());
        process.stderr(Stdio::piped());
        process.kill_on_drop(true);
        process.env("PYTHONUNBUFFERED", "1");
        if let Some(root) = sidecar_root() {
            let mut paths = vec![root];
            if let Some(existing) = env::var_os("PYTHONPATH") {
                paths.extend(env::split_paths(&existing));
            }
            if let Ok(joined) = env::join_paths(paths) {
                process.env("PYTHONPATH", joined);
            }
        }
        if let Some(project) = command.project.as_ref() {
            process.env("LIGHTAI_PYTHON_PROJECT", project);
        }
        for (key, value) in &backend.env {
            process.env(key, value);
        }
        if let Some(cwd) = command.cwd.as_ref().filter(|path| path.is_dir()) {
            process.current_dir(cwd);
        }

        let mut child = process.spawn().map_err(|error| {
            PluginError::Sidecar(format!(
                "failed to start sidecar '{}': {error}",
                command.label
            ))
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| PluginError::Sidecar("sidecar stdin was not captured".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PluginError::Sidecar("sidecar stdout was not captured".into()))?;
        let stderr_tail = Arc::new(StdMutex::new(VecDeque::with_capacity(12)));
        let stderr_task = child.stderr.take().map(|stderr| {
            let tail = stderr_tail.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "lightai::sidecar", "{line}");
                    if let Ok(mut tail) = tail.lock() {
                        if tail.len() == 12 {
                            tail.pop_front();
                        }
                        tail.push_back(line);
                    }
                }
            })
        });

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout).lines(),
            next_id: 1,
            initialized: false,
            label: command.label,
            config,
            resolved_model: None,
            stderr_tail,
            stderr_task,
        })
    }

    async fn initialize(&mut self) -> Result<(), PluginError> {
        let (id, payload) = self.next_request(
            "initialize",
            json!({"protocol": 1, "config": self.config.clone()}),
        );
        self.write(&payload).await?;
        let response = self.read_response(id, None).await?;
        if let Some(error) = response.get("error") {
            return Err(PluginError::Sidecar(format!("initialize failed: {error}")));
        }
        self.initialized = true;
        Ok(())
    }

    async fn health(&mut self) -> Result<HealthStatus, PluginError> {
        let (id, payload) = self.next_request("health", Value::Null);
        self.write(&payload).await?;
        let response = self.read_response(id, None).await?;
        if let Some(error) = response.get("error") {
            return Ok(HealthStatus::Unreachable {
                reason: error.to_string(),
            });
        }
        if let Some(model) = response.pointer("/result/model").and_then(Value::as_str) {
            if !model.trim().is_empty() {
                self.resolved_model = Some(model.to_owned());
            }
        }
        let status = response
            .pointer("/result/status")
            .and_then(Value::as_str)
            .unwrap_or("healthy");
        Ok(if status == "healthy" {
            HealthStatus::Healthy
        } else {
            HealthStatus::Unreachable {
                reason: response
                    .pointer("/result/detail")
                    .and_then(Value::as_str)
                    .unwrap_or(status)
                    .to_owned(),
            }
        })
    }

    /// Write a `generate` request and return its request id. Callers read the
    /// resulting delta events and final result with [`Self::read_response`].
    async fn begin_generate(&mut self, request: &GenerateRequest) -> Result<u64, PluginError> {
        let messages: Vec<Value> = request
            .messages
            .iter()
            .map(|message| {
                json!({
                    "role": message.role.as_str(),
                    "content": message.content,
                })
            })
            .collect();
        let (id, payload) = self.next_request(
            "generate",
            json!({
                "request_id": request.request_id,
                "messages": messages,
                "params": {
                    "temperature": request.params.temperature,
                    "max_tokens": request.params.max_tokens,
                    "top_p": request.params.top_p,
                    "system_prompt": request.params.system_prompt,
                    "stop": request.params.stop,
                }
            }),
        );
        self.write(&payload).await?;
        Ok(id)
    }

    fn next_request(&mut self, method: &str, params: Value) -> (u64, Value) {
        let id = self.next_id;
        self.next_id += 1;
        let mut payload = json!({"id": id, "method": method});
        if !params.is_null() {
            payload["params"] = params;
        }
        (id, payload)
    }

    async fn write(&mut self, payload: &Value) -> Result<(), PluginError> {
        let mut line =
            serde_json::to_vec(payload).map_err(|error| PluginError::Sidecar(error.to_string()))?;
        line.push(b'\n');
        self.stdin.write_all(&line).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_response(
        &mut self,
        id: u64,
        cancel: Option<&tokio_util::sync::CancellationToken>,
    ) -> Result<Value, PluginError> {
        loop {
            let line = if let Some(cancel) = cancel {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        return Err(PluginError::Cancelled);
                    }
                    line = self.stdout.next_line() => line?,
                }
            } else {
                self.stdout.next_line().await?
            };
            let Some(line) = line else {
                let mut status_note = match self.child.try_wait() {
                    Ok(Some(status)) => format!(" (exit status: {status})"),
                    Ok(None) => String::new(),
                    Err(error) => format!(" (could not read exit status: {error})"),
                };
                if status_note.is_empty() {
                    if let Ok(Ok(status)) =
                        tokio::time::timeout(Duration::from_millis(200), self.child.wait()).await
                    {
                        status_note = format!(" (exit status: {status})");
                    }
                }
                if let Some(task) = self.stderr_task.take() {
                    let _ = tokio::time::timeout(Duration::from_millis(200), task).await;
                }
                let stderr = self
                    .stderr_tail
                    .lock()
                    .map(|tail| {
                        tail.iter()
                            .rev()
                            .take(6)
                            .rev()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(" | ")
                    })
                    .unwrap_or_default();
                let diagnostic = if stderr.is_empty() {
                    String::new()
                } else {
                    format!("; stderr: {stderr}")
                };
                return Err(PluginError::Sidecar(format!(
                    "sidecar '{}' closed stdout{status_note}{diagnostic}",
                    self.label
                )));
            };
            if line.trim().is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(&line)
                .map_err(|error| PluginError::Sidecar(format!("invalid JSON line: {error}")))?;
            if value.get("event").is_some() {
                // Delta events are returned immediately so the caller can accumulate them.
                return Ok(value);
            }
            if value.get("id").and_then(Value::as_u64) == Some(id) {
                return Ok(value);
            }
        }
    }

    async fn terminate(&mut self) {
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
    }
}

/// A resolved sidecar command.
#[derive(Debug, Clone)]
pub struct SidecarCommand {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub project: Option<PathBuf>,
    pub label: String,
}

/// Resolve the user's Python/`uv` environment without bundling an interpreter.
pub fn resolve_command(
    backend: &BackendConfig,
    settings: &SidecarSettings,
) -> Result<SidecarCommand, PluginError> {
    let configured_project = backend
        .project
        .clone()
        .or_else(|| settings.project.clone())
        .or_else(|| env::var_os("LIGHTAI_PYTHON_PROJECT").map(PathBuf::from))
        .map(|path| expand_tilde(&path));
    // `module` is the entry module that speaks the JSON-Lines protocol. The
    // protocol host selects the concrete adapter from the backend config
    // (`kind`, `entrypoint`, or a legacy adapter module path).
    let module = backend
        .module
        .clone()
        .unwrap_or_else(|| "lightai_sidecar".to_owned());
    let extra_args = backend.args.clone();
    let working_dir = backend.cwd.clone().or_else(|| {
        configured_project
            .as_ref()
            .filter(|path| path.is_dir())
            .cloned()
    });

    if let Some(command) = &backend.command {
        if let Some((program, args)) = command.split_first() {
            let mut full_args = args.to_vec();
            full_args.extend(extra_args);
            return Ok(SidecarCommand {
                label: render_command(program, &full_args),
                program: program.clone(),
                args: full_args,
                cwd: working_dir,
                project: configured_project,
            });
        }
    }

    let explicit_python = settings
        .python
        .clone()
        .or_else(|| env::var_os("LIGHTAI_PYTHON").map(PathBuf::from))
        .map(|path| expand_tilde(&path));
    if let Some(python) = explicit_python {
        if !python.is_file() {
            return Err(PluginError::Sidecar(format!(
                "configured Python interpreter '{}' does not exist",
                python.display()
            )));
        }
        let mut args = vec!["-m".to_owned(), module];
        args.extend(extra_args);
        return Ok(SidecarCommand {
            label: render_command(&python.to_string_lossy(), &args),
            program: python.to_string_lossy().into_owned(),
            args,
            cwd: working_dir.clone(),
            project: configured_project,
        });
    }

    if let Some(project) = &configured_project {
        if !project.is_dir() {
            return Err(PluginError::Sidecar(format!(
                "configured Python project '{}' does not exist; update the plugin's project setting or set sidecar.python",
                project.display()
            )));
        }
        let venv_python = project.join(".venv").join("bin").join("python");
        if venv_python.is_file() {
            let mut args = vec!["-m".to_owned(), module];
            args.extend(extra_args);
            return Ok(SidecarCommand {
                label: render_command(&venv_python.to_string_lossy(), &args),
                program: venv_python.to_string_lossy().into_owned(),
                args,
                cwd: working_dir.clone().or_else(|| Some(project.clone())),
                project: Some(project.clone()),
            });
        }
    }

    if let Some(venv) = env::var_os("VIRTUAL_ENV").map(PathBuf::from) {
        let venv_python = venv.join("bin").join("python");
        if venv_python.is_file() {
            let mut args = vec!["-m".to_owned(), module];
            args.extend(extra_args);
            return Ok(SidecarCommand {
                label: render_command(&venv_python.to_string_lossy(), &args),
                program: venv_python.to_string_lossy().into_owned(),
                args,
                cwd: working_dir,
                project: configured_project,
            });
        }
    }

    if let Some(project) = &configured_project {
        if find_in_path(&settings.uv).is_some() {
            let mut args = vec![
                "run".to_owned(),
                "--project".to_owned(),
                project.to_string_lossy().into_owned(),
                "python".to_owned(),
                "-m".to_owned(),
                module,
            ];
            args.extend(extra_args);
            return Ok(SidecarCommand {
                label: render_command(&settings.uv, &args),
                program: settings.uv.clone(),
                args,
                cwd: working_dir.or_else(|| Some(project.clone())),
                project: Some(project.clone()),
            });
        }
    }

    if find_in_path("python3").is_some() {
        let mut args = vec!["-m".to_owned(), module];
        args.extend(extra_args);
        return Ok(SidecarCommand {
            label: render_command("python3", &args),
            program: "python3".to_owned(),
            args,
            cwd: working_dir,
            project: configured_project,
        });
    }

    Err(PluginError::Sidecar(
        "no Python environment found. Set LIGHTAI_PYTHON, configure sidecar.python, \
         or install uv/python3."
            .into(),
    ))
}

fn render_command(program: &str, args: &[String]) -> String {
    if args.is_empty() {
        program.to_owned()
    } else {
        format!("{program} {}", args.join(" "))
    }
}

fn expand_tilde(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

fn find_in_path(program: &str) -> Option<PathBuf> {
    let path = Path::new(program);
    if path.components().count() > 1 {
        return path.is_file().then(|| path.to_path_buf());
    }
    let paths = env::var_os("PATH")?;
    for directory in env::split_paths(&paths) {
        let candidate = directory.join(program);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn sidecar_root() -> Option<PathBuf> {
    if let Some(path) = env::var_os("LIGHTAI_SIDECAR_PATH") {
        let path = PathBuf::from(path);
        if path.is_dir() {
            return Some(path);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("sidecar"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("sidecar"));
    }
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("sidecar"),
    );
    candidates
        .into_iter()
        .find(|candidate| candidate.join("lightai_sidecar").is_dir())
}

fn sidecar_config(backend: &BackendConfig) -> Value {
    json!({
        "kind": backend.kind.as_str(),
        "module": backend.module,
        "entrypoint": backend.entrypoint,
        "base_url": backend.base_url,
        "model": backend.model,
        "api_key": backend.api_key,
        "timeout_seconds": backend.timeout_seconds,
        "cactus_weights": backend.cactus_weights,
        "cactus_mode": backend.cactus_mode,
        "max_new_tokens": backend.max_new_tokens,
        "reasoning_effort": backend.reasoning_effort,
        "thinking": backend.thinking,
        "reasoning_budget": backend.reasoning_budget,
        "paradee_voice": backend.paradee_voice,
        "paradee_speed": backend.paradee_speed,
        "paradee_output_dir": backend.paradee_output_dir,
        "args": backend.args,
        "extra": backend.extra,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightai_config::AdapterKind;

    fn backend() -> BackendConfig {
        BackendConfig {
            kind: AdapterKind::PythonSidecar,
            module: Some("lightai_sidecar".into()),
            ..BackendConfig::mock()
        }
    }

    #[test]
    fn explicit_command_wins() {
        let mut backend = backend();
        backend.command = Some(vec!["custom-python".into(), "-m".into(), "host".into()]);
        let command = resolve_command(&backend, &SidecarSettings::default()).unwrap();
        assert_eq!(command.program, "custom-python");
        assert_eq!(command.args, vec!["-m", "host"]);
    }

    #[test]
    fn explicit_python_wins() {
        let mut backend = backend();
        backend.command = None;
        let python = std::env::current_exe().unwrap();
        let settings = SidecarSettings {
            python: Some(python.clone()),
            ..SidecarSettings::default()
        };
        let command = resolve_command(&backend, &settings).unwrap();
        assert_eq!(command.program, python.to_string_lossy());
        assert_eq!(command.args, vec!["-m", "lightai_sidecar"]);
    }

    #[test]
    fn missing_interpreter_is_reported_before_spawn() {
        let mut backend = backend();
        backend.command = None;
        let settings = SidecarSettings {
            python: Some(PathBuf::from("/definitely/missing/python")),
            ..SidecarSettings::default()
        };
        let error = resolve_command(&backend, &settings)
            .unwrap_err()
            .to_string();
        assert!(error.contains("does not exist"), "{error}");
    }

    #[test]
    fn missing_project_is_reported_before_spawn() {
        let mut backend = backend();
        backend.command = None;
        backend.project = Some(PathBuf::from("/definitely/missing/project"));
        let error = resolve_command(&backend, &SidecarSettings::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("Python project"), "{error}");
    }

    #[test]
    fn prefers_project_venv_python() {
        let root = std::env::temp_dir().join(format!(
            "lightai-sidecar-venv-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let bin = root.join(".venv").join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let python = bin.join("python");
        std::fs::write(&python, b"").unwrap();

        let mut backend = backend();
        backend.command = None;
        backend.project = Some(root.clone());
        let command = resolve_command(&backend, &SidecarSettings::default()).unwrap();
        assert_eq!(command.program, python.to_string_lossy());
        assert_eq!(command.args, vec!["-m", "lightai_sidecar"]);
        assert_eq!(command.project, Some(root.clone()));
        assert_eq!(command.cwd, Some(root.clone()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn reports_stderr_and_exit_status_when_stdout_closes() {
        let mut manifest = PluginManifest::mock("closed_sidecar", "unused");
        manifest.backend.kind = AdapterKind::PythonSidecar;
        manifest.backend.command = Some(vec![
            "sh".into(),
            "-c".into(),
            "printf 'fatal: missing dependency\\n' >&2; exit 7".into(),
        ]);
        let plugin = PythonSidecarPlugin::new(manifest, SidecarSettings::default());
        match plugin.health().await {
            HealthStatus::Unreachable { reason } => {
                assert!(reason.contains("closed stdout"), "{reason}");
                assert!(reason.contains("exit status: 7"), "{reason}");
                assert!(reason.contains("fatal: missing dependency"), "{reason}");
            }
            other => panic!("expected unreachable sidecar, got {other:?}"),
        }
    }
}
