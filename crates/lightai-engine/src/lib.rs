//! The LightAI composition engine: run any plugin or plugin combination over a
//! shared [`Thread`], with single, parallel, sequential, race, and compare modes.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

use futures_util::StreamExt;
use lightai_config::{
    EnsembleFile, EnsembleMember, GenerationDefaults, GenerationOverrides, GraphFile, GraphNode,
    PluginManifest, ProjectConfig,
};
use lightai_core::{CombineMode, MergeStrategy, PromptMessage, Role, Thread, TraceAction};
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
    #[error("no enabled plugins are available")]
    NoPlugins,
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
    #[error("invalid graph: {0}")]
    InvalidGraph(String),
    #[error("graph node '{node}' failed: {error}")]
    GraphNodeFailed { node: String, error: String },
    #[error(transparent)]
    Plugin(#[from] PluginError),
}

/// A normalized plugin response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleResponse {
    pub content: String,
    pub module_id: String,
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

/// Result of one full run.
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

/// Executes plugin combinations over a shared Thread.
pub struct Engine {
    pub registry: PluginRegistry,
    pub ensembles: Vec<EnsembleFile>,
    pub graphs: Vec<GraphFile>,
    pub default_ensemble: Option<String>,
    pub default_mode: CombineMode,
    pub default_plugin: Option<String>,
    pub name: String,
}

impl Engine {
    pub fn new(registry: PluginRegistry, project: &ProjectConfig) -> Self {
        Self {
            registry,
            ensembles: project.ensembles.clone(),
            graphs: project.graphs.clone(),
            default_ensemble: project.default_ensemble.clone(),
            default_mode: project.default_mode,
            default_plugin: project.default_plugin.clone(),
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

    pub fn default_ensemble(&self) -> Option<&EnsembleFile> {
        if let Some(id) = &self.default_ensemble {
            return self.ensemble(id);
        }
        self.ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.enabled)
    }

    /// Display names for plugins, preferring a model ID reported by the backend.
    pub fn plugin_display_names(&self) -> BTreeMap<String, String> {
        self.registry.plugin_display_names()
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
        let ensemble = self.resolve_ensemble(thread, &overrides)?;
        let ensemble_hint = ensemble.ensemble.id.clone();
        emit(
            &events,
            EngineEvent::RunStarted {
                run_id: run_id.clone(),
                ensemble_id: ensemble_hint,
            },
        );

        let members = self.resolve_members(&ensemble)?;
        if members.is_empty() {
            return Err(EngineError::NoMembers(ensemble.ensemble.id.clone()));
        }

        let (response, outputs) = match ensemble.ensemble.mode {
            CombineMode::Single => {
                self.exec_single(thread, &ensemble, &members, &run_id, &events, &cancel)
                    .await?
            }
            CombineMode::Sequential => {
                self.exec_sequential(thread, &ensemble, &members, &run_id, &events, &cancel)
                    .await?
            }
            CombineMode::Race => {
                self.exec_race(thread, &ensemble, &members, &run_id, &events, &cancel)
                    .await?
            }
            CombineMode::Parallel | CombineMode::Compare => {
                self.exec_parallel(thread, &ensemble, &members, &run_id, &events, &cancel)
                    .await?
            }
        };

        if cancel.is_cancelled() {
            return Err(EngineError::Plugin(PluginError::Cancelled));
        }

        thread.add_message(
            Role::Assistant,
            response.content.clone(),
            Some(response.module_id.clone()),
        );

        Ok(RunOutcome {
            response,
            members: outputs,
        })
    }

    fn resolve_ensemble(
        &self,
        _thread: &Thread,
        overrides: &RunOverrides,
    ) -> Result<EnsembleFile, EngineError> {
        let explicit = overrides.ensemble.is_some();
        let mut ensemble = if let Some(id) = &overrides.ensemble {
            self.ensemble(id)
                .cloned()
                .ok_or_else(|| EngineError::UnknownEnsemble(id.clone()))?
        } else if let Some(ensemble) = self.default_ensemble() {
            ensemble.clone()
        } else {
            let members = if overrides.member_ids.is_some() {
                Vec::new()
            } else {
                self.registry
                    .enabled()
                    .into_iter()
                    .map(|plugin| EnsembleMember {
                        plugin_id: plugin.manifest().plugin.id.clone(),
                        enabled: true,
                        weight: 1.0,
                        overrides: GenerationOverrides::default(),
                    })
                    .collect::<Vec<_>>()
            };
            if members.is_empty() && overrides.member_ids.is_none() {
                return Err(EngineError::NoPlugins);
            }
            EnsembleFile {
                ensemble: lightai_config::EnsembleMeta {
                    id: "implicit".into(),
                    name: "Implicit".into(),
                    mode: self.default_mode,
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
        } else if let Some(ids) = &overrides.member_ids {
            if !explicit {
                ensemble.ensemble.mode = if ids.len() > 1 {
                    CombineMode::Parallel
                } else {
                    CombineMode::Single
                };
            }
        } else if !explicit && ensemble.ensemble.id == "implicit" {
            ensemble.ensemble.mode = self.default_mode;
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
            if !explicit && overrides.merge.is_none() {
                ensemble.ensemble.merge = match ensemble.ensemble.mode {
                    CombineMode::Single | CombineMode::Compare => MergeStrategy::None,
                    CombineMode::Race => MergeStrategy::FirstSuccess,
                    CombineMode::Parallel | CombineMode::Sequential => MergeStrategy::Concat,
                };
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
            members.push((member.clone(), plugin));
        }
        Ok(members)
    }

    async fn exec_single(
        &self,
        thread: &mut Thread,
        ensemble: &EnsembleFile,
        members: &[ResolvedMember],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let chosen = self
            .default_plugin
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
            None,
            Some(params),
            cancel.child_token(),
            events.clone(),
            run_id,
        )
        .await?;
        thread
            .state
            .outputs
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
        members: &[ResolvedMember],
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
                        .outputs
                        .insert(response.module_id.clone(), response.content.clone());
                    succeeded.push((index, response.clone()));
                    outputs.push(MemberOutput {
                        plugin_id,
                        response: Some(response),
                        error: None,
                    });
                }
                Err(error) => {
                    add_error_trace(thread, &plugin_id, &error);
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
        members: &[ResolvedMember],
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<(ModuleResponse, Vec<MemberOutput>), EngineError> {
        let mut responses = Vec::new();
        let mut outputs = Vec::new();
        let mut previous: Option<String> = None;
        for (member, plugin) in members {
            let prompt = previous.clone();
            let params = member_params(&plugin.manifest().defaults, &member.overrides);
            let response = call_plugin(
                plugin.clone(),
                thread,
                prompt,
                Some(params),
                cancel.child_token(),
                events.clone(),
                run_id,
            )
            .await?;
            thread
                .state
                .outputs
                .insert(response.module_id.clone(), response.content.clone());
            previous = Some(response.content.clone());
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
        members: &[ResolvedMember],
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
                        .outputs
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
                    add_error_trace(thread, &plugin_id, &error);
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

    pub fn graph(&self, id: &str) -> Option<&GraphFile> {
        self.graphs.iter().find(|graph| graph.graph.id == id)
    }

    /// Execute a saved or in-memory node graph over a shared Thread.
    pub async fn run_graph_cancellable(
        &self,
        thread: &mut Thread,
        graph: &GraphFile,
        prompt: impl Into<String>,
        events: Option<UnboundedSender<EngineEvent>>,
        cancel: CancellationToken,
    ) -> Result<RunOutcome, EngineError> {
        let prompt = prompt.into();
        thread.add_message(Role::User, prompt.clone(), None);
        let run_id = lightai_core::new_id();
        emit(
            &events,
            EngineEvent::RunStarted {
                run_id: run_id.clone(),
                ensemble_id: format!("graph:{}", graph.graph.id),
            },
        );
        let result = self
            .run_graph_inner(thread, graph, prompt, &run_id, &events, &cancel)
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

    async fn run_graph_inner(
        &self,
        thread: &mut Thread,
        graph: &GraphFile,
        prompt: String,
        run_id: &str,
        events: &Option<UnboundedSender<EngineEvent>>,
        cancel: &CancellationToken,
    ) -> Result<RunOutcome, EngineError> {
        graph.validate().map_err(EngineError::InvalidGraph)?;
        for plugin_id in graph.plugin_nodes() {
            if self.registry.get(plugin_id).is_none() {
                return Err(EngineError::UnknownPlugin(plugin_id.to_owned()));
            }
        }
        for node in &graph.nodes {
            if let GraphNode::Combine {
                strategy,
                synthesizer,
                judge,
                ..
            } = node
            {
                let (role, helper) = match strategy {
                    MergeStrategy::Synthesize => ("synthesizer", synthesizer.as_deref()),
                    MergeStrategy::BestOf => ("judge", judge.as_deref()),
                    _ => continue,
                };
                let id = helper.ok_or_else(|| {
                    EngineError::InvalidGraph(format!("combine node '{}' has no {role}", node.id()))
                })?;
                if self.registry.get(id).is_none() {
                    return Err(EngineError::UnknownPlugin(id.to_owned()));
                }
            }
        }

        thread.state.reset_turn();
        let order = graph
            .topological_order()
            .map_err(EngineError::InvalidGraph)?;
        let mut depths: BTreeMap<String, usize> = BTreeMap::new();
        for id in &order {
            let depth = graph
                .edges
                .iter()
                .filter(|edge| &edge.to == id)
                .map(|edge| depths.get(&edge.from).copied().unwrap_or(0) + 1)
                .max()
                .unwrap_or(0);
            depths.insert(id.clone(), depth);
        }
        let max_depth = depths.values().copied().max().unwrap_or(0);
        let mut outputs: BTreeMap<String, Result<ModuleResponse, EngineError>> = BTreeMap::new();

        type GraphTask = (
            String,
            Option<String>,
            Option<Thread>,
            Result<ModuleResponse, EngineError>,
        );

        for depth in 0..=max_depth {
            if cancel.is_cancelled() {
                return Err(EngineError::Plugin(PluginError::Cancelled));
            }
            let level: Vec<&GraphNode> = graph
                .nodes
                .iter()
                .filter(|node| depths.get(node.id()).copied().unwrap_or(0) == depth)
                .collect();
            let mut tasks: JoinSet<GraphTask> = JoinSet::new();

            for node in &level {
                match node {
                    GraphNode::Input { id, .. } => {
                        outputs.insert(
                            id.clone(),
                            Ok(ModuleResponse {
                                content: prompt.clone(),
                                module_id: "input".into(),
                                tokens_in: prompt.split_whitespace().count() as u64,
                                tokens_out: 0,
                                latency_ms: 0.0,
                                metadata: json!({"kind": "input"}),
                            }),
                        );
                    }
                    GraphNode::Result { id, .. } => {
                        let incoming = graph.incoming_to(id, lightai_config::graph::INPUT_PORT);
                        let mut responses = Vec::new();
                        let mut errors = Vec::new();
                        for edge in incoming {
                            match outputs.get(&edge.from) {
                                Some(Ok(response)) => responses.push(response.clone()),
                                Some(Err(error)) => errors.push(format!("{}: {error}", edge.from)),
                                None => errors.push(format!("{}: no output", edge.from)),
                            }
                        }
                        let result = if responses.is_empty() {
                            Err(EngineError::GraphNodeFailed {
                                node: id.clone(),
                                error: if errors.is_empty() {
                                    "no input connections".into()
                                } else {
                                    format!("all inputs failed: {}", errors.join("; "))
                                },
                            })
                        } else if responses.len() == 1 {
                            Ok(responses.remove(0))
                        } else {
                            Ok(concat(&responses))
                        };
                        outputs.insert(id.clone(), result);
                    }
                    GraphNode::Plugin { id, plugin_id, .. } => {
                        let prompt_edge = graph
                            .incoming_to(id, lightai_config::graph::PROMPT_PORT)
                            .into_iter()
                            .next();
                        let Some(prompt_edge) = prompt_edge else {
                            outputs.insert(
                                id.clone(),
                                Err(EngineError::InvalidGraph(format!(
                                    "plugin node '{id}' needs a prompt connection"
                                ))),
                            );
                            continue;
                        };
                        let prompt_response = match outputs.get(&prompt_edge.from) {
                            Some(Ok(response)) => response.clone(),
                            Some(Err(error)) => {
                                let message =
                                    format!("prompt source '{}' failed: {error}", prompt_edge.from);
                                add_error_trace(thread, plugin_id, &message);
                                emit(
                                    events,
                                    EngineEvent::MemberFailed {
                                        run_id: run_id.to_owned(),
                                        member_id: plugin_id.clone(),
                                        error: message.clone(),
                                    },
                                );
                                outputs.insert(
                                    id.clone(),
                                    Err(EngineError::GraphNodeFailed {
                                        node: id.clone(),
                                        error: message,
                                    }),
                                );
                                continue;
                            }
                            None => {
                                let message = format!(
                                    "prompt source '{}' produced no output",
                                    prompt_edge.from
                                );
                                outputs.insert(
                                    id.clone(),
                                    Err(EngineError::GraphNodeFailed {
                                        node: id.clone(),
                                        error: message,
                                    }),
                                );
                                continue;
                            }
                        };
                        let context = graph
                            .incoming_to(id, lightai_config::graph::CONTEXT_PORT)
                            .into_iter()
                            .filter_map(|edge| match outputs.get(&edge.from) {
                                Some(Ok(response)) => {
                                    Some(format!("[{}]: {}", edge.from, response.content))
                                }
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        let combined_prompt = if context.is_empty() {
                            prompt_response.content
                        } else {
                            format!(
                                "{}\n\nContext from connected nodes:\n{}",
                                prompt_response.content,
                                context.join("\n\n")
                            )
                        };
                        let plugin = self
                            .registry
                            .get(plugin_id)
                            .cloned()
                            .ok_or_else(|| EngineError::UnknownPlugin(plugin_id.clone()))?;
                        let branch = thread.fork();
                        let events = events.clone();
                        let task_run_id = run_id.to_owned();
                        let cancel = cancel.child_token();
                        let node_id = id.clone();
                        let plugin_label = plugin_id.clone();
                        tasks.spawn(async move {
                            let mut branch = branch;
                            let response = call_plugin(
                                plugin,
                                &mut branch,
                                Some(combined_prompt),
                                None,
                                cancel,
                                events,
                                &task_run_id,
                            )
                            .await
                            .map_err(EngineError::Plugin);
                            (node_id, Some(plugin_label), Some(branch), response)
                        });
                    }
                    GraphNode::Combine {
                        id,
                        strategy,
                        synthesizer,
                        judge,
                        ..
                    } => {
                        let incoming = graph.incoming_to(id, lightai_config::graph::INPUT_PORT);
                        let mut successes: Vec<ModuleResponse> = Vec::new();
                        let mut errors: Vec<String> = Vec::new();
                        for edge in incoming {
                            match outputs.get(&edge.from) {
                                Some(Ok(response)) => {
                                    let mut labelled = response.clone();
                                    labelled.module_id = edge.from.clone();
                                    successes.push(labelled);
                                }
                                Some(Err(error)) => errors.push(format!("{}: {error}", edge.from)),
                                None => errors.push(format!("{}: no output", edge.from)),
                            }
                        }
                        let strategy = *strategy;
                        let helper = match strategy {
                            MergeStrategy::Synthesize => synthesizer
                                .as_deref()
                                .and_then(|id| self.registry.get(id))
                                .cloned(),
                            MergeStrategy::BestOf => judge
                                .as_deref()
                                .and_then(|id| self.registry.get(id))
                                .cloned(),
                            _ => None,
                        };
                        let branch = thread.fork();
                        let events = events.clone();
                        let task_run_id = run_id.to_owned();
                        let cancel = cancel.child_token();
                        let node_id = id.clone();
                        let stimulus = thread.latest_user_message().to_owned();
                        tasks.spawn(async move {
                            let mut branch = branch;
                            let response = async {
                                match strategy {
                                    MergeStrategy::FirstSuccess => {
                                        let selected = successes
                                            .into_iter()
                                            .find(|response| !response.content.trim().is_empty());
                                        selected.ok_or_else(|| EngineError::GraphNodeFailed {
                                            node: node_id.clone(),
                                            error: if errors.is_empty() {
                                                "no successful candidates".into()
                                            } else {
                                                format!(
                                                    "all inputs failed: {}",
                                                    errors.join("; ")
                                                )
                                            },
                                        })
                                    }
                                    _ => {
                                        if successes.is_empty() {
                                            return Err(EngineError::GraphNodeFailed {
                                                node: node_id.clone(),
                                                error: if errors.is_empty() {
                                                    "no input candidates".into()
                                                } else {
                                                    format!(
                                                        "all inputs failed: {}",
                                                        errors.join("; ")
                                                    )
                                                },
                                            });
                                        }
                                        match strategy {
                                            MergeStrategy::Concat | MergeStrategy::None => {
                                                Ok(concat(&successes))
                                            }
                                            MergeStrategy::Vote => Ok(vote(&successes)),
                                            MergeStrategy::Synthesize => {
                                                let plugin = helper.ok_or_else(|| {
                                                    EngineError::InvalidGraph(
                                                        "synthesize requires a synthesizer".into(),
                                                    )
                                                })?;
                                                let candidates = successes
                                                    .iter()
                                                    .map(|response| {
                                                        format!(
                                                            "[{}]: {}",
                                                            response.module_id,
                                                            response.content
                                                        )
                                                    })
                                                    .collect::<Vec<_>>()
                                                    .join("\n\n");
                                                let prompt = format!(
                                                    "User stimulus: {stimulus}\n\nCandidate responses:\n{candidates}\n\nSynthesize one final answer that is better than any single candidate."
                                                );
                                                let mut response = call_plugin(
                                                    plugin,
                                                    &mut branch,
                                                    Some(prompt),
                                                    None,
                                                    cancel.child_token(),
                                                    events.clone(),
                                                    &task_run_id,
                                                )
                                                .await
                                                .map_err(EngineError::Plugin)?;
                                                response.metadata =
                                                    json!({"merge": "synthesize"});
                                                Ok(response)
                                            }
                                            MergeStrategy::BestOf => {
                                                let plugin = helper.ok_or_else(|| {
                                                    EngineError::InvalidGraph(
                                                        "best_of requires a judge".into(),
                                                    )
                                                })?;
                                                let candidate_text = successes
                                                    .iter()
                                                    .enumerate()
                                                    .map(|(index, response)| {
                                                        format!(
                                                            "{index}. [{}]: {}",
                                                            response.module_id,
                                                            response.content
                                                        )
                                                    })
                                                    .collect::<Vec<_>>()
                                                    .join("\n\n");
                                                let prompt = format!(
                                                    "User stimulus: {stimulus}\n\nCandidates:\n{candidate_text}\n\nScore the candidates for correctness, completeness, and clarity. Return ONLY JSON: {{\"winner\": <zero-based index>, \"scores\": [<number>...], \"reason\": \"...\"}}."
                                                );
                                                let judge_response = call_plugin(
                                                    plugin,
                                                    &mut branch,
                                                    Some(prompt),
                                                    None,
                                                    cancel.child_token(),
                                                    events.clone(),
                                                    &task_run_id,
                                                )
                                                .await
                                                .map_err(EngineError::Plugin)?;
                                                let winner = parse_json_dict(&judge_response.content)
                                                    .and_then(|parsed| {
                                                        parsed.get("winner").and_then(Value::as_u64)
                                                    })
                                                    .map(|index| index as usize)
                                                    .filter(|index| *index < successes.len())
                                                    .unwrap_or(0);
                                                let mut response = successes[winner].clone();
                                                response.module_id = "best_of".into();
                                                response.metadata = json!({
                                                    "merge": "best_of",
                                                    "winner": winner,
                                                    "judge_response": judge_response.content,
                                                });
                                                Ok(response)
                                            }
                                            MergeStrategy::FirstSuccess => unreachable!(),
                                        }
                                    }
                                }
                            }
                            .await;
                            (node_id, None, Some(branch), response)
                        });
                    }
                }
            }

            while let Some(joined) = tasks.join_next().await {
                if cancel.is_cancelled() {
                    tasks.abort_all();
                    return Err(EngineError::Plugin(PluginError::Cancelled));
                }
                let (node_id, plugin_id, branch, result) = joined
                    .map_err(|error| EngineError::InvalidGraph(format!("task failed: {error}")))?;
                if let Some(branch) = branch {
                    thread.merge(&[branch]);
                }
                if matches!(&result, Err(EngineError::Plugin(PluginError::Cancelled))) {
                    tasks.abort_all();
                    return Err(EngineError::Plugin(PluginError::Cancelled));
                }
                if let Ok(response) = &result {
                    let key = plugin_id.clone().unwrap_or_else(|| node_id.clone());
                    thread.state.outputs.insert(key, response.content.clone());
                }
                outputs.insert(node_id, result);
            }
        }

        if cancel.is_cancelled() {
            return Err(EngineError::Plugin(PluginError::Cancelled));
        }
        let result_node = graph
            .nodes
            .iter()
            .find_map(|node| match node {
                GraphNode::Result { id, .. } => Some(id),
                _ => None,
            })
            .ok_or_else(|| EngineError::InvalidGraph("graph has no result node".into()))?;
        let final_response = match outputs.remove(result_node) {
            Some(Ok(response)) => response,
            Some(Err(error)) => return Err(error),
            None => return Err(EngineError::InvalidGraph("graph produced no result".into())),
        };
        thread.add_message(
            Role::Assistant,
            final_response.content.clone(),
            Some(final_response.module_id.clone()),
        );
        emit(
            events,
            EngineEvent::Merged {
                run_id: run_id.to_owned(),
                output: final_response.clone(),
            },
        );
        let members = graph
            .nodes
            .iter()
            .filter_map(|node| match node {
                GraphNode::Plugin { id, plugin_id, .. } => {
                    let (response, error) = match outputs.get(id) {
                        Some(Ok(response)) => (Some(response.clone()), None),
                        Some(Err(error)) => (None, Some(error.to_string())),
                        None => (None, Some("node did not run".into())),
                    };
                    Some(MemberOutput {
                        plugin_id: plugin_id.clone(),
                        response,
                        error,
                    })
                }
                _ => None,
            })
            .collect();
        Ok(RunOutcome {
            response: final_response,
            members,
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
                    Some(prompt),
                    None,
                    cancel.child_token(),
                    events.clone(),
                    run_id,
                )
                .await?;
                Ok(ModuleResponse {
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
        response.metadata = json!({
            "merge": "best_of",
            "judge": judge,
            "winner": winner,
            "judge_response": judge_response.content,
        });
        Ok(response)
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

fn emit(events: &Option<UnboundedSender<EngineEvent>>, event: EngineEvent) {
    if let Some(sender) = events {
        let _ = sender.send(event);
    }
}

fn add_error_trace<E: ToString>(thread: &mut Thread, plugin_id: &str, error: &E) {
    let mut details = Map::new();
    details.insert("error".into(), Value::String(error.to_string()));
    thread.add_trace(plugin_id, TraceAction::Error, 0.0, 0, 0, details);
}

async fn call_plugin(
    plugin: std::sync::Arc<dyn ModelPlugin>,
    thread: &mut Thread,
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
            add_error_trace(thread, &plugin_id, &error);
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
                add_error_trace(thread, &plugin_id, &error);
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
                add_error_trace(thread, &plugin_id, &error);
                emit(
                    &events,
                    EngineEvent::MemberFailed {
                        run_id: run_id.to_owned(),
                        member_id: plugin_id.clone(),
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
        tokens_in: response.tokens_in,
        tokens_out: response.tokens_out,
        latency_ms: response.latency_ms,
        metadata: response.metadata,
    };
    thread.add_trace(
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
    let mut metadata = Map::new();
    metadata.insert("merge".into(), Value::String("concat".into()));
    for response in responses {
        if let Value::Object(map) = &response.metadata {
            for (key, value) in map {
                if key == "audio_path" || !metadata.contains_key(key) {
                    metadata.insert(key.clone(), value.clone());
                }
            }
        }
    }
    ModuleResponse {
        content,
        module_id: if module_id.is_empty() {
            "ensemble".into()
        } else {
            module_id
        },
        tokens_in: responses.iter().map(|response| response.tokens_in).sum(),
        tokens_out: responses.iter().map(|response| response.tokens_out).sum(),
        latency_ms: responses
            .iter()
            .map(|response| response.latency_ms)
            .fold(0.0, f64::max),
        metadata: Value::Object(metadata),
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
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use lightai_plugin::{GenerateRequest, GenerateResponse, HealthStatus, ModelPlugin};

    struct ScriptedPlugin {
        manifest: PluginManifest,
        response: Result<String, String>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl ScriptedPlugin {
        fn ok(id: &str, response: &str) -> (Arc<dyn ModelPlugin>, Arc<Mutex<Vec<String>>>) {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let plugin = Arc::new(Self {
                manifest: PluginManifest::mock(id, response),
                response: Ok(response.to_owned()),
                seen: seen.clone(),
            });
            (plugin, seen)
        }

        fn fail(id: &str, error: &str) -> Arc<dyn ModelPlugin> {
            Arc::new(Self {
                manifest: PluginManifest::mock(id, error),
                response: Err(error.to_owned()),
                seen: Arc::new(Mutex::new(Vec::new())),
            })
        }
    }

    #[async_trait]
    impl ModelPlugin for ScriptedPlugin {
        fn manifest(&self) -> &PluginManifest {
            &self.manifest
        }

        async fn generate(
            &self,
            request: GenerateRequest,
        ) -> Result<GenerateResponse, PluginError> {
            if let Some(message) = request.messages.last() {
                self.seen
                    .lock()
                    .expect("seen prompt lock")
                    .push(message.content.clone());
            }
            match &self.response {
                Ok(response) => Ok(GenerateResponse {
                    content: response.clone(),
                    tokens_in: 0,
                    tokens_out: response.split_whitespace().count() as u64,
                    latency_ms: 0.0,
                    metadata: json!({"backend": "scripted"}),
                }),
                Err(error) => Err(PluginError::Backend(error.clone())),
            }
        }

        async fn health(&self) -> HealthStatus {
            HealthStatus::Healthy
        }
    }

    fn test_engine() -> Engine {
        let project = lightai_config::load_project_local(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../lightai.toml"
        ))
        .unwrap();
        Engine::from_project(project).unwrap()
    }

    fn fan_in_graph(strategy: MergeStrategy, plugins: &[&str]) -> (GraphFile, String) {
        let mut graph = GraphFile::new("fan-in", "Fan In");
        let combine = graph.add_combine(strategy, [360.0, 120.0]);
        for (index, plugin) in plugins.iter().enumerate() {
            let node = graph.add_plugin(plugin, [150.0, 30.0 + index as f32 * 100.0]);
            graph
                .connect("input", &node, lightai_config::graph::PROMPT_PORT)
                .unwrap();
            graph
                .connect(&node, &combine, lightai_config::graph::INPUT_PORT)
                .unwrap();
        }
        graph
            .connect(&combine, "result", lightai_config::graph::INPUT_PORT)
            .unwrap();
        (graph, combine)
    }

    #[tokio::test]
    async fn runs_saved_graph_dataflow() {
        let project = lightai_config::load_project_local(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../lightai.toml"
        ))
        .unwrap();
        let engine = Engine::from_project(project).unwrap();
        let mut graph = GraphFile::new("test-graph", "Test Graph");
        let alpha = graph.add_plugin("mock_alpha", [200.0, 100.0]);
        graph
            .connect("input", &alpha, lightai_config::graph::PROMPT_PORT)
            .unwrap();
        graph
            .connect(&alpha, "result", lightai_config::graph::INPUT_PORT)
            .unwrap();
        graph.validate().unwrap();
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert!(outcome.response.content.contains("Alpha"));
        assert_eq!(thread.latest_user_message(), "hello");
    }

    #[tokio::test]
    async fn runs_fan_out_with_combine_node() {
        let project = lightai_config::load_project_local(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../lightai.toml"
        ))
        .unwrap();
        let engine = Engine::from_project(project).unwrap();
        let mut graph = GraphFile::new("fan-out", "Fan Out");
        let alpha = graph.add_plugin("mock_alpha", [160.0, 40.0]);
        let beta = graph.add_plugin("mock_beta", [160.0, 180.0]);
        let combine = graph.add_combine(MergeStrategy::Concat, [400.0, 110.0]);
        for plugin in [&alpha, &beta] {
            graph
                .connect("input", plugin, lightai_config::graph::PROMPT_PORT)
                .unwrap();
            graph
                .connect(plugin, &combine, lightai_config::graph::INPUT_PORT)
                .unwrap();
        }
        graph
            .connect(&combine, "result", lightai_config::graph::INPUT_PORT)
            .unwrap();
        graph.validate().unwrap();
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert!(outcome.response.content.contains("Alpha"));
        assert!(outcome.response.content.contains("Beta"));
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
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
            ModuleResponse {
                content: "yes.".into(),
                module_id: "b".into(),
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
            ModuleResponse {
                content: "no".into(),
                module_id: "c".into(),
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0.0,
                metadata: Value::Null,
            },
        ];
        assert_eq!(vote(&responses).content, "yes");
    }

    #[tokio::test]
    async fn graph_chain_passes_context_and_records_members() {
        let mut engine = test_engine();
        let (alpha, alpha_seen) = ScriptedPlugin::ok("alpha", "draft");
        let (beta, beta_seen) = ScriptedPlugin::ok("beta", "final");
        engine.registry.insert(alpha);
        engine.registry.insert(beta);

        let mut graph = GraphFile::new("chain", "Chain");
        let alpha_node = graph.add_plugin("alpha", [160.0, 100.0]);
        let beta_node = graph.add_plugin("beta", [360.0, 100.0]);
        graph
            .connect("input", &alpha_node, lightai_config::graph::PROMPT_PORT)
            .unwrap();
        graph
            .connect("input", &beta_node, lightai_config::graph::PROMPT_PORT)
            .unwrap();
        graph
            .connect(&alpha_node, &beta_node, lightai_config::graph::CONTEXT_PORT)
            .unwrap();
        graph
            .connect(&beta_node, "result", lightai_config::graph::INPUT_PORT)
            .unwrap();
        graph.validate().unwrap();

        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(outcome.response.content, "final");
        assert_eq!(outcome.response.module_id, "beta");
        assert_eq!(outcome.members.len(), 2);
        assert!(outcome
            .members
            .iter()
            .all(|member| member.response.is_some()));
        assert_eq!(alpha_seen.lock().unwrap().as_slice(), &["hello".to_owned()]);
        let beta_prompt = &beta_seen.lock().unwrap()[0];
        assert!(beta_prompt.contains("hello"), "{beta_prompt}");
        assert!(beta_prompt.contains("Context from connected nodes:"));
        assert!(beta_prompt.contains("[alpha]: draft"), "{beta_prompt}");
        assert_eq!(thread.latest_user_message(), "hello");
        assert_eq!(
            thread.messages.last().unwrap().module_id.as_deref(),
            Some("beta")
        );
        assert!(thread.traces.iter().any(|trace| trace.module_id == "alpha"));
        assert!(thread.traces.iter().any(|trace| trace.module_id == "beta"));
    }

    #[tokio::test]
    async fn graph_first_success_skips_failures_and_empty_outputs() {
        let mut engine = test_engine();
        engine
            .registry
            .insert(ScriptedPlugin::fail("broken", "boom"));
        engine.registry.insert(ScriptedPlugin::ok("empty", "   ").0);
        engine
            .registry
            .insert(ScriptedPlugin::ok("good", "usable").0);
        let (graph, _) = fan_in_graph(MergeStrategy::FirstSuccess, &["broken", "empty", "good"]);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(
                &mut thread,
                &graph,
                "hello",
                Some(tx),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(outcome.response.content, "usable");
        let broken = outcome
            .members
            .iter()
            .find(|member| member.plugin_id == "broken")
            .unwrap();
        assert!(broken.response.is_none());
        assert!(broken.error.as_deref().unwrap().contains("boom"));
        let good = outcome
            .members
            .iter()
            .find(|member| member.plugin_id == "good")
            .unwrap();
        assert_eq!(good.response.as_ref().unwrap().content, "usable");

        let events = std::iter::from_fn(|| rx.try_recv().ok()).collect::<Vec<_>>();
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::MemberFailed { member_id, .. } if member_id == "broken"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::MemberCompleted { member_id, .. } if member_id == "good"
        )));
        assert!(events
            .iter()
            .any(|event| matches!(event, EngineEvent::Merged { .. })));
        assert!(events
            .iter()
            .any(|event| matches!(event, EngineEvent::RunFinished { .. })));
    }

    #[tokio::test]
    async fn graph_concat_combines_successful_branches_only() {
        let mut engine = test_engine();
        engine
            .registry
            .insert(ScriptedPlugin::fail("broken", "boom"));
        engine
            .registry
            .insert(ScriptedPlugin::ok("good", "usable").0);
        let (graph, _) = fan_in_graph(MergeStrategy::Concat, &["broken", "good"]);
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert!(outcome.response.content.contains("[good]: usable"));
        assert!(!outcome.response.content.contains("boom"));
    }

    #[tokio::test]
    async fn graph_result_ignores_failed_direct_inputs() {
        let mut engine = test_engine();
        engine
            .registry
            .insert(ScriptedPlugin::fail("broken", "boom"));
        engine
            .registry
            .insert(ScriptedPlugin::ok("good", "usable").0);
        let mut graph = GraphFile::new("direct-result", "Direct Result");
        for (index, plugin) in ["broken", "good"].iter().enumerate() {
            let node = graph.add_plugin(plugin, [150.0, 30.0 + index as f32 * 100.0]);
            graph
                .connect("input", &node, lightai_config::graph::PROMPT_PORT)
                .unwrap();
            graph
                .connect(&node, "result", lightai_config::graph::INPUT_PORT)
                .unwrap();
        }
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(outcome.response.content, "usable");
    }

    #[tokio::test]
    async fn graph_vote_and_best_of_use_merge_strategies() {
        let mut engine = test_engine();
        engine.registry.insert(ScriptedPlugin::ok("a", "yes").0);
        engine.registry.insert(ScriptedPlugin::ok("b", "yes.").0);
        engine.registry.insert(ScriptedPlugin::ok("c", "no").0);
        let (graph, _) = fan_in_graph(MergeStrategy::Vote, &["a", "b", "c"]);
        let mut thread = Thread::new();
        let voted = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(voted.response.content, "yes");
        assert_eq!(voted.response.metadata["merge"], "vote");

        let (judge, judge_seen) = ScriptedPlugin::ok(
            "judge",
            r#"```json
{"winner": 1, "scores": [2, 9], "reason": "more complete"}
```"#,
        );
        engine.registry.insert(judge);
        engine
            .registry
            .insert(ScriptedPlugin::ok("first", "draft one").0);
        engine
            .registry
            .insert(ScriptedPlugin::ok("second", "draft two").0);
        let (mut graph, combine) = fan_in_graph(MergeStrategy::BestOf, &["first", "second"]);
        if let Some(GraphNode::Combine { judge, .. }) = graph.node_mut(&combine) {
            *judge = Some("judge".into());
        }
        let mut thread = Thread::new();
        let best = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(best.response.content, "draft two");
        assert_eq!(best.response.metadata["merge"], "best_of");
        assert_eq!(best.response.metadata["winner"], 1);
        let judge_prompt = &judge_seen.lock().unwrap()[0];
        assert!(
            judge_prompt.contains("[first]: draft one"),
            "{judge_prompt}"
        );
        assert!(
            judge_prompt.contains("[second]: draft two"),
            "{judge_prompt}"
        );
    }

    #[tokio::test]
    async fn graph_synthesize_runs_synthesizer() {
        let mut engine = test_engine();
        engine.registry.insert(ScriptedPlugin::ok("a", "one").0);
        engine.registry.insert(ScriptedPlugin::ok("b", "two").0);
        let (synth, synth_seen) = ScriptedPlugin::ok("synth", "combined answer");
        engine.registry.insert(synth);
        let (mut graph, combine) = fan_in_graph(MergeStrategy::Synthesize, &["a", "b"]);
        if let Some(GraphNode::Combine { synthesizer, .. }) = graph.node_mut(&combine) {
            *synthesizer = Some("synth".into());
        }
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(outcome.response.content, "combined answer");
        assert_eq!(outcome.response.metadata["merge"], "synthesize");
        let synth_prompt = &synth_seen.lock().unwrap()[0];
        assert!(synth_prompt.contains("[a]: one"), "{synth_prompt}");
        assert!(synth_prompt.contains("[b]: two"), "{synth_prompt}");
    }

    #[tokio::test]
    async fn graph_all_failed_inputs_return_error_and_run_failed_event() {
        let mut engine = test_engine();
        engine
            .registry
            .insert(ScriptedPlugin::fail("broken", "boom"));
        let (graph, _) = fan_in_graph(MergeStrategy::Concat, &["broken"]);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut thread = Thread::new();
        let error = engine
            .run_graph_cancellable(
                &mut thread,
                &graph,
                "hello",
                Some(tx),
                CancellationToken::new(),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("boom"), "{error}");
        assert!(error.contains("all inputs failed"), "{error}");
        let events = std::iter::from_fn(|| rx.try_recv().ok()).collect::<Vec<_>>();
        assert!(events
            .iter()
            .any(|event| matches!(event, EngineEvent::RunFailed { .. })));
    }

    #[tokio::test]
    async fn runs_sample_saved_graphs() {
        let engine = test_engine();
        let fanout = engine.graph("demo-fanout").cloned().unwrap();
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(
                &mut thread,
                &fanout,
                "hello",
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(outcome.response.content.contains("[mock_alpha]:"));
        assert!(outcome.response.content.contains("[mock_beta]:"));

        let chain = engine.graph("demo-chain").cloned().unwrap();
        let mut thread = Thread::new();
        let outcome = engine
            .run_graph_cancellable(&mut thread, &chain, "hello", None, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(outcome.response.module_id, "mock_beta");
        assert!(outcome.response.content.contains("Beta"));
    }

    #[tokio::test]
    async fn graph_cancellation_always_wins() {
        let engine = test_engine();
        let mut graph = GraphFile::new("cancel", "Cancel");
        let node = graph.add_plugin("mock_alpha", [160.0, 100.0]);
        graph
            .connect("input", &node, lightai_config::graph::PROMPT_PORT)
            .unwrap();
        graph
            .connect(&node, "result", lightai_config::graph::INPUT_PORT)
            .unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let mut thread = Thread::new();
        let error = engine
            .run_graph_cancellable(&mut thread, &graph, "hello", None, cancel)
            .await
            .unwrap_err();
        assert!(matches!(error, EngineError::Plugin(PluginError::Cancelled)));
    }
}
