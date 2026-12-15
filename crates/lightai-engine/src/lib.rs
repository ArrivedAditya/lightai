//! The LightAI pipeline: Sense -> Reflex -> Process -> Move over a shared
//! [`Thread`], with single, parallel, sequential, race, and compare ensembles.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use futures_util::StreamExt;
use lightai_config::{
    EnsembleFile, EnsembleMember, GenerationDefaults, GenerationOverrides, PluginManifest,
    ProjectConfig,
};
use lightai_core::{
    CombineMode, MergeStrategy, ProcessMode, PromptMessage, Role, Stage, Thread, TraceAction,
};
use lightai_plugin::{
    GenerateDelta, GenerateRequest, GenerationParams, ModelPlugin, PluginError, PluginRegistry,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

/// A resolved ensemble member paired with its plugin handle.
type ResolvedMember = (EnsembleMember, std::sync::Arc<dyn ModelPlugin>);

/// Errors produced by the engine.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no enabled process plugins are available")]
    NoProcessPlugins,
    #[error("ensemble '{0}' does not exist")]
    UnknownEnsemble(String),
    #[error("ensemble '{0}' has no enabled members")]
    NoMembers(String),
    #[error("plugin '{0}' is not registered")]
    UnknownPlugin(String),
    #[error("all members of ensemble '{ensemble}' failed: {errors}")]
    AllMembersFailed { ensemble: String, errors: String },
    #[error("invalid ensemble '{0}': {1}")]
    InvalidEnsemble(String, String),
    #[error(transparent)]
    Plugin(#[from] PluginError),
}

/// A normalized plugin response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleResponse {
    pub content: String,
    pub module_id: String,
    pub stage: Stage,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub latency_ms: f64,
    pub metadata: Value,
}

/// One member's result in compare/parallel runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemberOutput {
    pub plugin_id: String,
    pub response: Option<ModuleResponse>,
    pub error: Option<String>,
}

/// Result of one full pipeline run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunOutcome {
    pub response: ModuleResponse,
    pub members: Vec<MemberOutput>,
}

/// Overrides supplied by the CLI or GUI for one run.
#[derive(Debug, Clone, Default)]
pub struct RunOverrides {
    pub ensemble: Option<String>,
    pub mode: Option<CombineMode>,
    pub merge: Option<MergeStrategy>,
    pub member_ids: Option<Vec<String>>,
}

/// Streaming lifecycle events.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    RunStarted {
        run_id: String,
        ensemble_id: String,
    },
    MemberStarted {
        run_id: String,
        member_id: String,
        stage: Stage,
    },
    MemberDelta {
        run_id: String,
        member_id: String,
        delta: String,
    },
    MemberCompleted {
        run_id: String,
        member_id: String,
        response: ModuleResponse,
    },
    MemberFailed {
        run_id: String,
        member_id: String,
        error: String,
    },
    Merged {
        run_id: String,
        output: ModuleResponse,
    },
    RunFinished {
        run_id: String,
        response: ModuleResponse,
    },
    RunFailed {
        run_id: String,
        error: String,
    },
}

/// Executes ensembles over a shared Thread.
pub struct Engine {
    pub registry: PluginRegistry,
    pub ensembles: Vec<EnsembleFile>,
    pub default_process_ensemble: Option<String>,
    pub default_process_mode: ProcessMode,
    pub default_processor_id: Option<String>,
    pub name: String,
}

impl Engine {
    pub fn new(registry: PluginRegistry, project: &ProjectConfig) -> Self {
        Self {
            registry,
            ensembles: project.ensembles.clone(),
            default_process_ensemble: project.default_process_ensemble.clone(),
            default_process_mode: project.default_process_mode,
            default_processor_id: project.default_processor_id.clone(),
            name: project.name.clone(),
        }
    }

    pub fn from_project(project: ProjectConfig) -> Result<Self, PluginError> {
        let registry = PluginRegistry::from_manifests(&project.plugins, &project.sidecar)?;
        Ok(Self::new(registry, &project))
    }

    pub fn ensemble(&self, id: &str) -> Option<&EnsembleFile> {
        self.ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.id == id)
    }

    pub fn default_process_ensemble(&self) -> Option<&EnsembleFile> {
        if let Some(id) = &self.default_process_ensemble {
            return self.ensemble(id);
        }
        self.ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.stage == Stage::Process && ensemble.ensemble.enabled)
    }

    pub async fn run(
        &self,
        thread: &mut Thread,
        overrides: RunOverrides,
        events: Option<UnboundedSender<EngineEvent>>,
    ) -> Result<RunOutcome, EngineError> {
        self.run_cancellable(thread, overrides, events, CancellationToken::new())
            .await
    }

    pub async fn run_cancellable(
        &self,
        thread: &mut Thread,
        overrides: RunOverrides,
        events: Option<UnboundedSender<EngineEvent>>,
        cancel: CancellationToken,
    ) -> Result<RunOutcome, EngineError> {
        let run_id = lightai_core::new_id();
        let result = self
            .run_inner(thread, overrides, events.clone(), run_id.clone(), cancel)
            .await;
        match &result {
            Ok(outcome) => emit(
                &events,
                EngineEvent::RunFinished {
                    run_id,
                    response: outcome.response.clone(),
                },
            ),
            Err(error) => emit(
                &events,
                EngineEvent::RunFailed {
                    run_id,
                    error: error.to_string(),
                },
            ),
        }
        result
    }

    async fn run_inner(
        &self,
        thread: &mut Thread,
        overrides: RunOverrides,
        events: Option<UnboundedSender<EngineEvent>>,
        run_id: String,
        cancel: CancellationToken,
    ) -> Result<RunOutcome, EngineError> {
        thread.state.reset_turn();
        let ensemble_hint = overrides
            .ensemble
            .clone()
            .or_else(|| self.default_process_ensemble.clone())
            .unwrap_or_else(|| "implicit".to_owned());
        emit(
            &events,
            EngineEvent::RunStarted {
                run_id: run_id.clone(),
                ensemble_id: ensemble_hint,
            },
        );

        self.run_sense(thread, &run_id, &events, &cancel).await?;
        let reflex = self.run_reflex(thread, &run_id, &events, &cancel).await;

        let (mut response, members) = if let Some(response) = reflex {
            (response, Vec::new())
        } else {
            self.run_process(thread, &overrides, &run_id, &events, &cancel)
                .await?
        };

        if cancel.is_cancelled() {
            return Err(EngineError::Plugin(PluginError::Cancelled));
        }

        response = self
            .run_move(thread, response, &run_id, &events, &cancel)
            .await?;
        thread.add_message(
            Role::Assistant,
            response.content.clone(),
            Some(response.module_id.clone()),
            Some(response.stage),
        );

        Ok(RunOutcome { response, members })
    }

    async fn run_sense(
        &self,
        thread: &mut Thread,
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(), EngineError> {
        let members = self.stage_members(Stage::Sense);
        if members.is_empty() {
            return Ok(());
        }
        let processors = self.registry.by_stage(Stage::Process, true);
        let catalog: Vec<Value> = processors
            .iter()
            .map(|plugin| {
                let manifest = plugin.manifest();
                json!({
                    "id": manifest.plugin.id,
                    "capabilities": manifest.plugin.capabilities,
                    "priority": manifest.plugin.priority,
                })
            })
            .collect();
        let stimulus = thread.latest_user_message().to_owned();
        let prompt = format!(
            "Stimulus: {stimulus}\nAvailable processing modules: {}",
            serde_json::to_string(&catalog).unwrap_or_else(|_| "[]".into())
        );

        for plugin in members {
            let result = call_plugin(
                plugin,
                thread,
                Stage::Sense,
                Some(prompt.clone()),
                None,
                cancel.child_token(),
                events.clone(),
                run_id,
            )
            .await;
            let response = match result {
                Ok(response) => response,
                Err(error) => {
                    tracing::warn!("sense plugin failed: {error}");
                    continue;
                }
            };
            let Some(parsed) = parse_json_dict(&response.content) else {
                thread
                    .state
                    .perceptions
                    .insert(response.module_id.clone(), response.content);
                continue;
            };
            if let Some(perceptions) = parsed.get("perceptions").and_then(Value::as_object) {
                for (key, value) in perceptions {
                    thread
                        .state
                        .perceptions
                        .insert(key.clone(), value_to_text(value));
                }
            }
            if let Some(selected) = parsed.get("selected_processors").and_then(Value::as_array) {
                thread.state.selected_processors = selected
                    .iter()
                    .filter_map(|value| value.as_str().map(ToOwned::to_owned))
                    .collect();
            }
            if let Some(mode) = parsed.get("process_mode").and_then(Value::as_str) {
                thread.state.process_mode = match mode.to_ascii_lowercase().as_str() {
                    "single" => Some(ProcessMode::Single),
                    "parallel" => Some(ProcessMode::Parallel),
                    "sequential" => Some(ProcessMode::Sequential),
                    _ => thread.state.process_mode,
                };
            }
        }
        Ok(())
    }

    async fn run_reflex(
        &self,
        thread: &mut Thread,
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Option<ModuleResponse> {
        let members = self.stage_members(Stage::Reflex);
        for plugin in members {
            let result = call_plugin(
                plugin,
                thread,
                Stage::Reflex,
                None,
                None,
                cancel.child_token(),
                events.clone(),
                run_id,
            )
            .await;
            match result {
                Ok(response) => {
                    if is_reflex_pass(&response.content) {
                        continue;
                    }
                    thread.state.reflex_triggered = Some(response.module_id.clone());
                    thread
                        .state
                        .thoughts
                        .insert(response.module_id.clone(), response.content.clone());
                    return Some(response);
                }
                Err(error) => {
                    tracing::warn!("reflex plugin failed: {error}");
                    continue;
                }
            }
        }
        None
    }

    async fn run_process(
        &self,
        thread: &mut Thread,
        overrides: &RunOverrides,
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let ensemble = self.resolve_process_ensemble(thread, overrides)?;
        let members = self.resolve_members(&ensemble)?;
        if members.is_empty() {
            return Err(EngineError::NoMembers(ensemble.ensemble.id.clone()));
        }

        match ensemble.ensemble.mode {
            CombineMode::Single => {
                self.exec_single(thread, &ensemble, &members, run_id, events, cancel)
                    .await
            }
            CombineMode::Sequential => {
                self.exec_sequential(thread, &ensemble, &members, run_id, events, cancel)
                    .await
            }
            CombineMode::Race => {
                self.exec_race(thread, &ensemble, &members, run_id, events, cancel)
                    .await
            }
            CombineMode::Parallel | CombineMode::Compare => {
                self.exec_parallel(thread, &ensemble, &members, run_id, events, cancel)
                    .await
            }
        }
    }

    fn resolve_process_ensemble(
        &self,
        thread: &Thread,
        overrides: &RunOverrides,
    ) -> Result<EnsembleFile, EngineError> {
        let explicit = overrides.ensemble.is_some();
        let mut ensemble = if let Some(id) = &overrides.ensemble {
            self.ensemble(id)
                .cloned()
                .ok_or_else(|| EngineError::UnknownEnsemble(id.clone()))?
        } else if let Some(ensemble) = self.default_process_ensemble() {
            ensemble.clone()
        } else {
            let members = self
                .registry
                .by_stage(Stage::Process, true)
                .into_iter()
                .map(|plugin| EnsembleMember {
                    plugin_id: plugin.manifest().plugin.id.clone(),
                    enabled: true,
                    weight: 1.0,
                    overrides: GenerationOverrides::default(),
                })
                .collect::<Vec<_>>();
            if members.is_empty() {
                return Err(EngineError::NoProcessPlugins);
            }
            EnsembleFile {
                ensemble: lightai_config::EnsembleMeta {
                    id: "implicit".into(),
                    name: "Implicit Process".into(),
                    stage: Stage::Process,
                    mode: self.default_process_mode.into(),
                    merge: MergeStrategy::Concat,
                    synthesizer: None,
                    judge: None,
                    timeout_seconds: None,
                    max_parallel: None,
                    enabled: true,
                    description: String::new(),
                },
                members,
            }
        };

        if let Some(mode) = overrides.mode {
            ensemble.ensemble.mode = mode;
        } else if !explicit {
            if let Some(mode) = thread.state.process_mode {
                ensemble.ensemble.mode = mode.into();
            }
        }

        if let Some(merge) = overrides.merge {
            ensemble.ensemble.merge = merge;
        }

        if let Some(ids) = &overrides.member_ids {
            ensemble.members = ids
                .iter()
                .map(|id| EnsembleMember {
                    plugin_id: id.clone(),
                    enabled: true,
                    weight: 1.0,
                    overrides: GenerationOverrides::default(),
                })
                .collect();
        } else if !explicit && !thread.state.selected_processors.is_empty() {
            let selected: Vec<String> = thread
                .state
                .selected_processors
                .iter()
                .filter(|id| self.registry.contains(id))
                .cloned()
                .collect();
            if !selected.is_empty() {
                ensemble
                    .members
                    .retain(|member| selected.contains(&member.plugin_id));
                ensemble.members.sort_by_key(|member| {
                    selected
                        .iter()
                        .position(|id| id == &member.plugin_id)
                        .unwrap_or(usize::MAX)
                });
            }
        }

        if ensemble.ensemble.mode == CombineMode::Compare {
            ensemble.ensemble.merge = MergeStrategy::None;
        }
        ensemble.members.retain(|member| member.enabled);
        Ok(ensemble)
    }

    fn resolve_members(&self, ensemble: &EnsembleFile) -> Result<Vec<ResolvedMember>, EngineError> {
        let mut members = Vec::new();
        for member in &ensemble.members {
            if !member.enabled {
                continue;
            }
            let plugin = self
                .registry
                .get(&member.plugin_id)
                .cloned()
                .ok_or_else(|| EngineError::UnknownPlugin(member.plugin_id.clone()))?;
            if !plugin
                .manifest()
                .plugin
                .stages
                .contains(&ensemble.ensemble.stage)
            {
                return Err(EngineError::InvalidEnsemble(
                    ensemble.ensemble.id.clone(),
                    format!(
                        "plugin '{}' does not support stage '{}'",
                        member.plugin_id, ensemble.ensemble.stage
                    ),
                ));
            }
            members.push((member.clone(), plugin));
        }
        Ok(members)
    }

    fn stage_members(&self, stage: Stage) -> Vec<std::sync::Arc<dyn ModelPlugin>> {
        if let Some(ensemble) = self
            .ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.stage == stage && ensemble.ensemble.enabled)
        {
            let ids: Vec<&String> = ensemble
                .members
                .iter()
                .filter(|member| member.enabled)
                .map(|member| &member.plugin_id)
                .collect();
            if !ids.is_empty() {
                return ids
                    .into_iter()
                    .filter_map(|id| self.registry.get(id).cloned())
                    .collect();
            }
        }
        self.registry.by_stage(stage, true)
    }

    async fn exec_single(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        members: &[(EnsembleMember, std::sync::Arc<dyn ModelPlugin>)],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let chosen = self
            .default_processor_id
            .as_ref()
            .and_then(|id| {
                members
                    .iter()
                    .find(|(member, _)| &member.plugin_id == id)
                    .cloned()
            })
            .unwrap_or_else(|| members[0].clone());
        let (member, plugin) = chosen;
        let params = member_params(&plugin.manifest().defaults, &member.overrides);
        let response = call_plugin(
            plugin,
            thread,
            Stage::Process,
            None,
            Some(params),
            cancel.child_token(),
            events.clone(),
            run_id,
        )
        .await?;
        thread
            .state
            .thoughts
            .insert(response.module_id.clone(), response.content.clone());
        let output = MemberOutput {
            plugin_id: response.module_id.clone(),
            response: Some(response.clone()),
            error: None,
        };
        emit(
            events,
            EngineEvent::Merged {
                run_id: run_id.to_owned(),
                output: response.clone(),
            },
        );
        let _ = ensemble;
        Ok((response, vec![output]))
    }

    async fn exec_parallel(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        members: &[(EnsembleMember, std::sync::Arc<dyn ModelPlugin>)],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let mut set = JoinSet::new();
        for (index, (member, plugin)) in members.iter().enumerate() {
            let member = member.clone();
            let plugin = plugin.clone();
            let mut branch = thread.fork();
            let events = events.clone();
            let run_id = run_id.to_owned();
            let cancel = cancel.child_token();
            let timeout = member_timeout(ensemble, plugin.manifest());
            set.spawn(async move {
                let params = member_params(&plugin.manifest().defaults, &member.overrides);
                let result = tokio::time::timeout(
                    timeout,
                    call_plugin(
                        plugin,
                        &mut branch,
                        Stage::Process,
                        None,
                        Some(params),
                        cancel,
                        events,
                        &run_id,
                    ),
                )
                .await;
                let result = match result {
                    Ok(result) => result,
                    Err(_) => Err(PluginError::Backend(format!(
                        "timed out after {}s",
                        timeout.as_secs()
                    ))),
                };
                (index, member.plugin_id.clone(), branch, result)
            });
        }

        let mut results: Vec<(usize, String, Thread, Result<ModuleResponse, PluginError>)> =
            Vec::new();
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok(result) => results.push(result),
                Err(error) => {
                    tracing::warn!("parallel task failed: {error}");
                }
            }
        }
        results.sort_by_key(|(index, _, _, _)| *index);

        let mut succeeded: Vec<(usize, ModuleResponse)> = Vec::new();
        let mut outputs = Vec::new();
        for (index, plugin_id, branch, result) in results {
            thread.merge(&[branch]);
            match result {
                Ok(response) => {
                    thread
                        .state
                        .thoughts
                        .insert(response.module_id.clone(), response.content.clone());
                    succeeded.push((index, response.clone()));
                    outputs.push(MemberOutput {
                        plugin_id,
                        response: Some(response),
                        error: None,
                    });
                }
                Err(error) => {
                    add_error_trace(thread, Stage::Process, &plugin_id, &error);
                    outputs.push(MemberOutput {
                        plugin_id,
                        response: None,
                        error: Some(error.to_string()),
                    });
                }
            }
        }

        if succeeded.is_empty() {
            let errors = outputs
                .iter()
                .filter_map(|output| {
                    output
                        .error
                        .as_ref()
                        .map(|error| format!("{}: {error}", output.plugin_id))
                })
                .collect::<Vec<_>>()
                .join("; ");
            return Err(EngineError::AllMembersFailed {
                ensemble: ensemble.ensemble.id.clone(),
                errors,
            });
        }

        succeeded.sort_by_key(|(index, _)| *index);
        let responses: Vec<ModuleResponse> = succeeded
            .into_iter()
            .map(|(_, response)| response)
            .collect();
        let merged = self
            .merge(thread, ensemble, &responses, run_id, events, cancel)
            .await?;
        emit(
            events,
            EngineEvent::Merged {
                run_id: run_id.to_owned(),
                output: merged.clone(),
            },
        );
        Ok((merged, outputs))
    }

    async fn exec_sequential(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        members: &[(EnsembleMember, std::sync::Arc<dyn ModelPlugin>)],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let stimulus = thread.latest_user_message().to_owned();
        let mut responses = Vec::new();
        let mut outputs = Vec::new();
        for (index, (member, plugin)) in members.iter().enumerate() {
            let prompt = if index == 0 {
                None
            } else {
                let prior = thread
                    .state
                    .thoughts
                    .iter()
                    .map(|(id, text)| format!("[{id}]: {text}"))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Some(format!(
                    "Original request: {stimulus}\n\nPrior processing thoughts:\n{prior}\n\nContinue or refine the solution."
                ))
            };
            let params = member_params(&plugin.manifest().defaults, &member.overrides);
            let response = call_plugin(
                plugin.clone(),
                thread,
                Stage::Process,
                prompt,
                Some(params),
                cancel.child_token(),
                events.clone(),
                run_id,
            )
            .await?;
            thread
                .state
                .thoughts
                .insert(response.module_id.clone(), response.content.clone());
            responses.push(response.clone());
            outputs.push(MemberOutput {
                plugin_id: response.module_id.clone(),
                response: Some(response),
                error: None,
            });
        }
        let last = responses
            .pop()
            .ok_or_else(|| EngineError::NoMembers(ensemble.ensemble.id.clone()))?;
        emit(
            events,
            EngineEvent::Merged {
                run_id: run_id.to_owned(),
                output: last.clone(),
            },
        );
        Ok((last, outputs))
    }

    async fn exec_race(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        members: &[(EnsembleMember, std::sync::Arc<dyn ModelPlugin>)],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let mut set = JoinSet::new();
        for (index, (member, plugin)) in members.iter().enumerate() {
            let member = member.clone();
            let plugin = plugin.clone();
            let branch = thread.fork();
            let events = events.clone();
            let run_id = run_id.to_owned();
            let child_cancel = cancel.child_token();
            let timeout = member_timeout(ensemble, plugin.manifest());
            set.spawn(async move {
                let params = member_params(&plugin.manifest().defaults, &member.overrides);
                let mut branch = branch;
                let result = tokio::time::timeout(
                    timeout,
                    call_plugin(
                        plugin,
                        &mut branch,
                        Stage::Process,
                        None,
                        Some(params),
                        child_cancel,
                        events,
                        &run_id,
                    ),
                )
                .await;
                let result = match result {
                    Ok(result) => result,
                    Err(_) => Err(PluginError::Backend(format!(
                        "timed out after {}s",
                        timeout.as_secs()
                    ))),
                };
                (index, member.plugin_id.clone(), branch, result)
            });
        }

        let mut outputs = Vec::new();
        let mut errors = Vec::new();
        while let Some(joined) = set.join_next().await {
            if cancel.is_cancelled() {
                set.abort_all();
                return Err(EngineError::Plugin(PluginError::Cancelled));
            }
            let (index, plugin_id, branch, result) = match joined {
                Ok(result) => result,
                Err(error) => {
                    errors.push(format!("task failed: {error}"));
                    continue;
                }
            };
            match result {
                Ok(response) if !response.content.trim().is_empty() => {
                    set.abort_all();
                    thread.merge(&[branch]);
                    thread
                        .state
                        .thoughts
                        .insert(response.module_id.clone(), response.content.clone());
                    outputs.push(MemberOutput {
                        plugin_id: plugin_id.clone(),
                        response: Some(response.clone()),
                        error: None,
                    });
                    emit(
                        events,
                        EngineEvent::Merged {
                            run_id: run_id.to_owned(),
                            output: response.clone(),
                        },
                    );
                    let _ = index;
                    return Ok((response, outputs));
                }
                Ok(_) | Err(_) => {
                    let error = match result {
                        Ok(_) => "empty response".to_owned(),
                        Err(error) => error.to_string(),
                    };
                    thread.merge(&[branch]);
                    add_error_trace(thread, Stage::Process, &plugin_id, &error);
                    errors.push(format!("{plugin_id}: {error}"));
                    outputs.push(MemberOutput {
                        plugin_id,
                        response: None,
                        error: Some(error),
                    });
                }
            }
        }

        Err(EngineError::AllMembersFailed {
            ensemble: ensemble.ensemble.id.clone(),
            errors: errors.join("; "),
        })
    }

    async fn merge(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        responses: &[ModuleResponse],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<ModuleResponse, EngineError> {
        let strategy = ensemble.effective_merge();
        match strategy {
            MergeStrategy::Concat | MergeStrategy::None => Ok(concat(responses)),
            MergeStrategy::FirstSuccess => {
                responses
                    .first()
                    .cloned()
                    .ok_or_else(|| EngineError::AllMembersFailed {
                        ensemble: ensemble.ensemble.id.clone(),
                        errors: "no successful members".into(),
                    })
            }
            MergeStrategy::Synthesize => {
                let id = ensemble.ensemble.synthesizer.as_ref().ok_or_else(|| {
                    EngineError::InvalidEnsemble(
                        ensemble.ensemble.id.clone(),
                        "synthesize requires a synthesizer".into(),
                    )
                })?;
                let plugin = self
                    .registry
                    .get(id)
                    .cloned()
                    .ok_or_else(|| EngineError::UnknownPlugin(id.clone()))?;
                let stimulus = thread.latest_user_message().to_owned();
                let candidates = responses
                    .iter()
                    .map(|response| format!("[{}]: {}", response.module_id, response.content))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let prompt = format!(
                    "User stimulus: {stimulus}\n\nCandidate responses:\n{candidates}\n\nSynthesize one final answer that is better than any single candidate."
                );
                let response = call_plugin(
                    plugin,
                    thread,
                    Stage::Move,
                    Some(prompt),
                    None,
                    cancel.child_token(),
                    events.clone(),
                    run_id,
                )
                .await?;
                Ok(ModuleResponse {
                    stage: Stage::Process,
                    metadata: json!({"merge": "synthesize", "synthesizer": id}),
                    ..response
                })
            }
            MergeStrategy::Vote => Ok(vote(responses)),
            MergeStrategy::BestOf => {
                self.best_of(thread, ensemble, responses, run_id, events, cancel)
                    .await
            }
        }
    }

    async fn best_of(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        responses: &[ModuleResponse],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<ModuleResponse, EngineError> {
        let judge = ensemble.ensemble.judge.as_ref().ok_or_else(|| {
            EngineError::InvalidEnsemble(
                ensemble.ensemble.id.clone(),
                "best_of requires a judge".into(),
            )
        })?;
        let plugin = self
            .registry
            .get(judge)
            .cloned()
            .ok_or_else(|| EngineError::UnknownPlugin(judge.clone()))?;
        let stimulus = thread.latest_user_message().to_owned();
        let candidates = responses
            .iter()
            .enumerate()
            .map(|(index, response)| {
                format!("{index}. [{}]: {}", response.module_id, response.content)
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let prompt = format!(
            "User stimulus: {stimulus}\n\nCandidates:\n{candidates}\n\n\
             Score the candidates for correctness, completeness, and clarity. \
             Return ONLY JSON: {{\"winner\": <zero-based index>, \"scores\": [<number>...], \"reason\": \"...\"}}."
        );
        let judge_response = call_plugin(
            plugin,
            thread,
            Stage::Move,
            Some(prompt),
            None,
            cancel.child_token(),
            events.clone(),
            run_id,
        )
        .await?;
        let winner = parse_json_dict(&judge_response.content)
            .and_then(|parsed| parsed.get("winner").and_then(Value::as_u64))
            .map(|index| index as usize)
            .filter(|index| *index < responses.len())
            .unwrap_or(0);
        let mut response = responses[winner].clone();
        response.module_id = format!("best_of:{judge}");
        response.stage = Stage::Process;
        response.metadata = json!({
            "merge": "best_of",
            "judge": judge,
            "winner": winner,
            "judge_response": judge_response.content,
        });
        Ok(response)
    }

    async fn run_move(
        &self,
        thread: &mut Thread,
        fallback: ModuleResponse,
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<ModuleResponse, EngineError> {
        let members = self.stage_members(Stage::Move);
        if members.is_empty() {
            return Ok(fallback);
        }

        let stimulus = thread.latest_user_message().to_owned();
        let mut current = fallback;
        let mut last = current.clone();
        for plugin in members {
            let thoughts = thread
                .state
                .thoughts
                .iter()
                .map(|(id, text)| format!("[{id}]: {text}"))
                .collect::<Vec<_>>()
                .join("\n\n");
            let prompt = format!(
                "User stimulus: {stimulus}\n\nProcessing thoughts:\n{thoughts}\n\nCurrent draft: {}\n\nProduce the final unified response.",
                current.content
            );
            let response = call_plugin(
                plugin,
                thread,
                Stage::Move,
                Some(prompt),
                None,
                cancel.child_token(),
                events.clone(),
                run_id,
            )
            .await?;
            current = response.clone();
            last = response;
        }
        Ok(last)
    }
}

fn member_params(
    defaults: &GenerationDefaults,
    overrides: &GenerationOverrides,
) -> GenerationParams {
    GenerationParams {
        temperature: overrides.temperature.unwrap_or(defaults.temperature),
        max_tokens: overrides.max_tokens.or(defaults.max_tokens),
        top_p: overrides.top_p.or(defaults.top_p),
        system_prompt: overrides
            .system_prompt
            .clone()
            .or_else(|| defaults.system_prompt.clone()),
        stop: if overrides.stop.is_empty() {
            defaults.stop.clone()
        } else {
            overrides.stop.clone()
        },
    }
}

fn params_from_defaults(defaults: &GenerationDefaults) -> GenerationParams {
    GenerationParams {
        temperature: defaults.temperature,
        max_tokens: defaults.max_tokens,
        top_p: defaults.top_p,
        system_prompt: defaults.system_prompt.clone(),
        stop: defaults.stop.clone(),
    }
}

fn member_timeout(ensemble: &EnsembleFile, manifest: &PluginManifest) -> Duration {
    ensemble
        .ensemble
        .timeout_seconds
        .or(manifest.backend.timeout_seconds)
        .map(Duration::from_secs)
        .unwrap_or_else(|| Duration::from_secs(900))
}

fn value_to_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn emit(events: &Option<UnboundedSender<EngineEvent>>, event: EngineEvent) {
    if let Some(sender) = events {
        let _ = sender.send(event);
    }
}

fn add_error_trace<E: ToString>(thread: &mut Thread, stage: Stage, plugin_id: &str, error: &E) {
    let mut details = Map::new();
    details.insert("error".into(), Value::String(error.to_string()));
    thread.add_trace(stage, plugin_id, TraceAction::Error, 0.0, 0, 0, details);
}

#[allow(clippy::too_many_arguments)]
async fn call_plugin(
    plugin: std::sync::Arc<dyn ModelPlugin>,
    thread: &mut Thread,
    stage: Stage,
    prompt_override: Option<String>,
    params_override: Option<GenerationParams>,
    cancel: CancellationToken,
    events: Option<UnboundedSender<EngineEvent>>,
    run_id: &str,
) -> Result<ModuleResponse, PluginError> {
    let manifest = plugin.manifest().clone();
    let plugin_id = manifest.plugin.id.clone();
    let params = params_override.unwrap_or_else(|| params_from_defaults(&manifest.defaults));
    let system_prompt = params.system_prompt.clone();

    let messages: Vec<PromptMessage> = if let Some(prompt) = prompt_override {
        let mut messages = Vec::with_capacity(2);
        if let Some(system) = system_prompt {
            messages.push(PromptMessage {
                role: Role::System,
                content: system,
            });
        }
        messages.push(PromptMessage {
            role: Role::User,
            content: prompt,
        });
        messages
    } else {
        thread.to_prompt_messages(system_prompt.as_deref())
    };

    emit(
        &events,
        EngineEvent::MemberStarted {
            run_id: run_id.to_owned(),
            member_id: plugin_id.clone(),
            stage,
        },
    );

    let request = GenerateRequest {
        messages,
        params,
        request_id: lightai_core::new_id(),
        cancel: cancel.clone(),
    };

    let mut stream = match plugin.generate_stream(request).await {
        Ok(stream) => stream,
        Err(error) => {
            add_error_trace(thread, stage, &plugin_id, &error);
            emit(
                &events,
                EngineEvent::MemberFailed {
                    run_id: run_id.to_owned(),
                    member_id: plugin_id,
                    error: error.to_string(),
                },
            );
            return Err(error);
        }
    };

    let mut accumulated = String::new();
    let mut final_response: Option<lightai_plugin::GenerateResponse> = None;
    loop {
        let next = tokio::select! {
            _ = cancel.cancelled() => {
                let error = PluginError::Cancelled;
                add_error_trace(thread, stage, &plugin_id, &error);
                emit(
                    &events,
                    EngineEvent::MemberFailed {
                        run_id: run_id.to_owned(),
                        member_id: plugin_id,
                        error: error.to_string(),
                    },
                );
                return Err(error);
            }
            next = stream.next() => next,
        };
        match next {
            Some(Ok(GenerateDelta::Text(delta))) => {
                accumulated.push_str(&delta);
                emit(
                    &events,
                    EngineEvent::MemberDelta {
                        run_id: run_id.to_owned(),
                        member_id: plugin_id.clone(),
                        delta,
                    },
                );
            }
            Some(Ok(GenerateDelta::Done(response))) => {
                final_response = Some(response);
                break;
            }
            Some(Err(error)) => {
                add_error_trace(thread, stage, &plugin_id, &error);
                emit(
                    &events,
                    EngineEvent::MemberFailed {
                        run_id: run_id.to_owned(),
                        member_id: plugin_id,
                        error: error.to_string(),
                    },
                );
                return Err(error);
            }
            None => break,
        }
    }

    let response = final_response
        .unwrap_or_else(|| lightai_plugin::GenerateResponse::text(accumulated.clone()));
    let module_response = ModuleResponse {
        content: response.content,
        module_id: plugin_id.clone(),
        stage,
        tokens_in: response.tokens_in,
        tokens_out: response.tokens_out,
        latency_ms: response.latency_ms,
        metadata: response.metadata,
    };
    thread.add_trace(
        stage,
        plugin_id.clone(),
        TraceAction::Run,
        module_response.latency_ms,
        module_response.tokens_in,
        module_response.tokens_out,
        Map::new(),
    );
    emit(
        &events,
        EngineEvent::MemberCompleted {
            run_id: run_id.to_owned(),
            member_id: plugin_id,
            response: module_response.clone(),
        },
    );
    Ok(module_response)
}

fn concat(responses: &[ModuleResponse]) -> ModuleResponse {
    let content = responses
        .iter()
        .map(|response| format!("[{}]: {}", response.module_id, response.content))
        .collect::<Vec<_>>()
        .join("\n\n");
    let module_id = responses
        .iter()
        .map(|response| response.module_id.as_str())
        .collect::<Vec<_>>()
        .join("+");
    ModuleResponse {
        content,
        module_id: if module_id.is_empty() {
            "ensemble".into()
        } else {
            module_id
        },
        stage: Stage::Process,
        tokens_in: responses.iter().map(|response| response.tokens_in).sum(),
        tokens_out: responses.iter().map(|response| response.tokens_out).sum(),
        latency_ms: responses
            .iter()
            .map(|response| response.latency_ms)
            .fold(0.0, f64::max),
        metadata: json!({"merge": "concat"}),
    }
}

fn vote(responses: &[ModuleResponse]) -> ModuleResponse {
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (index, response) in responses.iter().enumerate() {
        let key = normalize_vote(&response.content);
        let entry = counts.entry(key).or_insert((0, index));
        entry.0 += 1;
    }
    let winner = counts
        .values()
        .max_by_key(|(count, index)| (*count, usize::MAX - *index))
        .map(|(_, index)| *index)
        .unwrap_or(0);
    let mut response = responses[winner].clone();
    response.module_id = "vote".into();
    response.stage = Stage::Process;
    response.metadata = json!({"merge": "vote", "winner": winner});
    response
}

fn normalize_vote(text: &str) -> String {
    text.trim()
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_reflex_pass(content: &str) -> bool {
    let stripped = content.trim();
    if stripped.is_empty()
        || matches!(
            stripped.to_ascii_lowercase().as_str(),
            "null" | "none" | "pass" | "escalate"
        )
    {
        return true;
    }
    let Some(parsed) = parse_json_dict(stripped) else {
        return false;
    };
    if parsed.get("escalate").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    for key in ["results", "tool_calls", "function_calls"] {
        if parsed
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|values| values.is_empty())
        {
            return true;
        }
    }
    false
}

fn parse_json_dict(text: &str) -> Option<Map<String, Value>> {
    static FENCE: OnceLock<Regex> = OnceLock::new();
    let fence = FENCE
        .get_or_init(|| Regex::new(r"(?is)^```(?:json)?\s*|\s*```$").expect("valid fence regex"));
    let cleaned = fence.replace_all(text.trim(), "").trim().to_owned();
    if !cleaned.starts_with('{') {
        return None;
    }
    match serde_json::from_str::<Value>(&cleaned) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflex_pass_cases() {
        assert!(is_reflex_pass(""));
        assert!(is_reflex_pass("escalate"));
        assert!(is_reflex_pass(r#"{"escalate": true}"#));
        assert!(is_reflex_pass(r#"{"function_calls": []}"#));
        assert!(!is_reflex_pass(r#"{"function_calls": [{"name":"x"}]}"#));
        assert!(!is_reflex_pass("answer"));
    }

    #[test]
    fn parses_fenced_json() {
        let parsed = parse_json_dict("```json\n{\"a\": 1}\n```").unwrap();
        assert_eq!(parsed["a"], json!(1));
    }

    #[test]
    fn vote_prefers_majority() {
        let responses = vec![
            ModuleResponse {
                content: "yes".into(),
                module_id: "a".into(),
                stage: Stage::Process,
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
            ModuleResponse {
                content: "yes.".into(),
                module_id: "b".into(),
                stage: Stage::Process,
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
            ModuleResponse {
                content: "no".into(),
                module_id: "c".into(),
                stage: Stage::Process,
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
        ];
        assert_eq!(vote(&responses).content, "yes");
    }
}
