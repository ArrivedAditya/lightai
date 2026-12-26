//! Saved plugin graphs: explicit dataflow wiring between plugin I/O ports.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

use lightai_core::MergeStrategy;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const GRAPH_VERSION: u32 = 1;
pub const INPUT_PORT: &str = "text";
pub const PROMPT_PORT: &str = "prompt";
pub const CONTEXT_PORT: &str = "context";

fn default_version() -> u32 {
    GRAPH_VERSION
}

fn default_position() -> [f32; 2] {
    [40.0, 40.0]
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphMeta {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphNode {
    Input {
        id: String,
        #[serde(default = "default_position")]
        position: [f32; 2],
    },
    Plugin {
        id: String,
        plugin_id: String,
        #[serde(default = "default_position")]
        position: [f32; 2],
    },
    Combine {
        id: String,
        #[serde(default)]
        strategy: MergeStrategy,
        #[serde(default)]
        synthesizer: Option<String>,
        #[serde(default)]
        judge: Option<String>,
        #[serde(default = "default_position")]
        position: [f32; 2],
    },
    Result {
        id: String,
        #[serde(default = "default_position")]
        position: [f32; 2],
    },
}

impl GraphNode {
    pub fn id(&self) -> &str {
        match self {
            GraphNode::Input { id, .. }
            | GraphNode::Plugin { id, .. }
            | GraphNode::Combine { id, .. }
            | GraphNode::Result { id, .. } => id,
        }
    }

    pub fn position(&self) -> [f32; 2] {
        match self {
            GraphNode::Input { position, .. }
            | GraphNode::Plugin { position, .. }
            | GraphNode::Combine { position, .. }
            | GraphNode::Result { position, .. } => *position,
        }
    }

    pub fn position_mut(&mut self) -> &mut [f32; 2] {
        match self {
            GraphNode::Input { position, .. }
            | GraphNode::Plugin { position, .. }
            | GraphNode::Combine { position, .. }
            | GraphNode::Result { position, .. } => position,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphEdge {
    pub from: String,
    #[serde(default = "input_port")]
    pub from_port: String,
    pub to: String,
    #[serde(default = "input_port")]
    pub to_port: String,
}

fn input_port() -> String {
    INPUT_PORT.to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphFile {
    #[serde(default = "default_version")]
    pub version: u32,
    pub graph: GraphMeta,
    #[serde(default)]
    pub nodes: Vec<GraphNode>,
    #[serde(default)]
    pub edges: Vec<GraphEdge>,
    /// Source file this graph was loaded from, if any. Not serialized.
    #[serde(skip)]
    #[schemars(skip)]
    pub source_path: Option<PathBuf>,
}

impl GraphFile {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            version: GRAPH_VERSION,
            graph: GraphMeta {
                id: id.clone(),
                name: name.into(),
                version: GRAPH_VERSION,
                description: String::new(),
            },
            nodes: vec![
                GraphNode::Input {
                    id: "input".into(),
                    position: [50.0, 170.0],
                },
                GraphNode::Result {
                    id: "result".into(),
                    position: [690.0, 170.0],
                },
            ],
            edges: Vec::new(),
            source_path: None,
        }
    }

    pub fn node(&self, id: &str) -> Option<&GraphNode> {
        self.nodes.iter().find(|node| node.id() == id)
    }

    pub fn node_mut(&mut self, id: &str) -> Option<&mut GraphNode> {
        self.nodes.iter_mut().find(|node| node.id() == id)
    }

    pub fn add_plugin(&mut self, plugin_id: &str, position: [f32; 2]) -> String {
        let id = self.unique_node_id(plugin_id);
        self.nodes.push(GraphNode::Plugin {
            id: id.clone(),
            plugin_id: plugin_id.to_owned(),
            position,
        });
        id
    }

    pub fn add_combine(&mut self, strategy: MergeStrategy, position: [f32; 2]) -> String {
        let id = self.unique_node_id("combine");
        self.nodes.push(GraphNode::Combine {
            id: id.clone(),
            strategy,
            synthesizer: None,
            judge: None,
            position,
        });
        id
    }

    pub fn unique_node_id(&self, base: &str) -> String {
        let base = if base.trim().is_empty() { "node" } else { base };
        let mut index = 1usize;
        loop {
            let candidate = if index == 1 {
                base.to_owned()
            } else {
                format!("{base}-{index}")
            };
            if self.node(&candidate).is_none() {
                return candidate;
            }
            index += 1;
        }
    }

    pub fn connect(&mut self, from: &str, to: &str, to_port: &str) -> Result<(), String> {
        let from_node = self
            .node(from)
            .ok_or_else(|| format!("unknown source node '{from}'"))?;
        let to_node = self
            .node(to)
            .ok_or_else(|| format!("unknown target node '{to}'"))?;
        validate_port(from_node, true, INPUT_PORT)?;
        validate_port(to_node, false, to_port)?;
        if from == to {
            return Err("a node cannot connect to itself".into());
        }
        if !matches!(
            to_node,
            GraphNode::Combine { .. } | GraphNode::Result { .. }
        ) && to_port != CONTEXT_PORT
        {
            self.edges
                .retain(|edge| !(edge.to == to && edge.to_port == to_port));
        }
        let edge = GraphEdge {
            from: from.to_owned(),
            from_port: INPUT_PORT.to_owned(),
            to: to.to_owned(),
            to_port: to_port.to_owned(),
        };
        if !self.edges.iter().any(|existing| {
            existing.from == edge.from && existing.to == edge.to && existing.to_port == edge.to_port
        }) {
            self.edges.push(edge);
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.graph.id.trim().is_empty() {
            return Err("graph id cannot be empty".into());
        }
        if self.graph.name.trim().is_empty() {
            return Err("graph name cannot be empty".into());
        }
        if self.graph.version != GRAPH_VERSION || self.version != GRAPH_VERSION {
            return Err(format!(
                "unsupported graph version {} (expected {GRAPH_VERSION})",
                self.version
            ));
        }
        let mut nodes: HashMap<&str, &GraphNode> = HashMap::new();
        let input_count = self
            .nodes
            .iter()
            .filter(|node| matches!(node, GraphNode::Input { .. }))
            .count();
        let result_count = self
            .nodes
            .iter()
            .filter(|node| matches!(node, GraphNode::Result { .. }))
            .count();
        if input_count != 1 {
            return Err("a graph needs exactly one input node".into());
        }
        if result_count != 1 {
            return Err("a graph needs exactly one result node".into());
        }
        for node in &self.nodes {
            if node.id().trim().is_empty() {
                return Err("node id cannot be empty".into());
            }
            if nodes.insert(node.id(), node).is_some() {
                return Err(format!("duplicate node id '{}'", node.id()));
            }
            match node {
                GraphNode::Plugin { plugin_id, .. } => {
                    if plugin_id.trim().is_empty() {
                        return Err(format!("node '{}' has no plugin", node.id()));
                    }
                }
                GraphNode::Combine {
                    strategy,
                    synthesizer,
                    judge,
                    ..
                } => match strategy {
                    MergeStrategy::Synthesize
                        if synthesizer.as_deref().is_none_or(|id| id.trim().is_empty()) =>
                    {
                        return Err(format!(
                            "combine node '{}' uses synthesize but has no synthesizer",
                            node.id()
                        ));
                    }
                    MergeStrategy::BestOf
                        if judge.as_deref().is_none_or(|id| id.trim().is_empty()) =>
                    {
                        return Err(format!(
                            "combine node '{}' uses best_of but has no judge",
                            node.id()
                        ));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        let mut prompt_sources: BTreeMap<&str, usize> = BTreeMap::new();
        let mut seen_edges: HashSet<(&str, &str, &str, &str)> = HashSet::new();
        for edge in &self.edges {
            if !seen_edges.insert((
                edge.from.as_str(),
                edge.from_port.as_str(),
                edge.to.as_str(),
                edge.to_port.as_str(),
            )) {
                return Err(format!(
                    "duplicate edge {}:{} -> {}:{}",
                    edge.from, edge.from_port, edge.to, edge.to_port
                ));
            }
            let from = nodes
                .get(edge.from.as_str())
                .ok_or_else(|| format!("edge references unknown node '{}'", edge.from))?;
            let to = nodes
                .get(edge.to.as_str())
                .ok_or_else(|| format!("edge references unknown node '{}'", edge.to))?;
            if edge.from == edge.to {
                return Err(format!("node '{}' cannot connect to itself", edge.from));
            }
            validate_port(from, true, &edge.from_port)?;
            validate_port(to, false, &edge.to_port)?;
            if edge.to_port == PROMPT_PORT {
                *prompt_sources.entry(edge.to.as_str()).or_default() += 1;
            }
        }
        for node in &self.nodes {
            if let GraphNode::Plugin { id, .. } = node {
                match prompt_sources.get(id.as_str()).copied().unwrap_or(0) {
                    0 => return Err(format!("plugin node '{id}' needs a prompt connection")),
                    1 => {}
                    _ => return Err(format!("plugin node '{id}' has more than one prompt input")),
                }
            }
        }
        self.topological_order()?;
        // Every node must be reachable from the input and able to reach the result.
        let input_id = self
            .nodes
            .iter()
            .find_map(|node| match node {
                GraphNode::Input { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .expect("input count validated");
        let result_id = self
            .nodes
            .iter()
            .find_map(|node| match node {
                GraphNode::Result { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .expect("result count validated");
        let mut forward = HashSet::new();
        let mut stack = vec![input_id];
        while let Some(id) = stack.pop() {
            if !forward.insert(id) {
                continue;
            }
            stack.extend(
                self.edges
                    .iter()
                    .filter(|edge| edge.from == id)
                    .map(|edge| edge.to.as_str()),
            );
        }
        let mut backward = HashSet::new();
        let mut stack = vec![result_id];
        while let Some(id) = stack.pop() {
            if !backward.insert(id) {
                continue;
            }
            stack.extend(
                self.edges
                    .iter()
                    .filter(|edge| edge.to == id)
                    .map(|edge| edge.from.as_str()),
            );
        }
        for node in &self.nodes {
            if !forward.contains(node.id()) || !backward.contains(node.id()) {
                return Err(format!(
                    "node '{}' must be connected between the input and the result",
                    node.id()
                ));
            }
        }
        let mut incoming_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for edge in &self.edges {
            *incoming_counts.entry(edge.to.as_str()).or_default() += 1;
        }
        for node in &self.nodes {
            if let GraphNode::Combine { id, .. } | GraphNode::Result { id, .. } = node {
                if incoming_counts.get(id.as_str()).copied().unwrap_or(0) == 0 {
                    return Err(format!("node '{id}' needs at least one input connection"));
                }
            }
        }
        Ok(())
    }

    pub fn topological_order(&self) -> Result<Vec<String>, String> {
        let mut indegree: HashMap<&str, usize> =
            self.nodes.iter().map(|node| (node.id(), 0)).collect();
        let mut outgoing: HashMap<&str, Vec<&str>> = HashMap::new();
        for edge in &self.edges {
            if let Some(degree) = indegree.get_mut(edge.to.as_str()) {
                *degree += 1;
            }
            outgoing
                .entry(edge.from.as_str())
                .or_default()
                .push(edge.to.as_str());
        }
        let mut ready: BTreeSet<&str> = indegree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(id) = ready.pop_first() {
            order.push(id.to_owned());
            if let Some(targets) = outgoing.get(id) {
                for target in targets {
                    let Some(degree) = indegree.get_mut(target) else {
                        continue;
                    };
                    *degree -= 1;
                    if *degree == 0 {
                        ready.insert(target);
                    }
                }
            }
        }
        if order.len() != self.nodes.len() {
            return Err("graph contains a cycle".into());
        }
        Ok(order)
    }

    pub fn incoming_to<'a>(&'a self, node_id: &str, port: &str) -> Vec<&'a GraphEdge> {
        self.edges
            .iter()
            .filter(|edge| edge.to == node_id && edge.to_port == port)
            .collect()
    }

    /// Remove and return the most recently added edge entering `node_id` at
    /// `port`, preserving its original position for a later restore.
    pub fn detach_latest_incoming(
        &mut self,
        node_id: &str,
        port: &str,
    ) -> Option<(usize, GraphEdge)> {
        let index = self
            .edges
            .iter()
            .rposition(|edge| edge.to == node_id && edge.to_port == port)?;
        Some((index, self.edges.remove(index)))
    }

    /// Reinsert a previously detached edge at its original position.
    pub fn restore_edge(&mut self, index: usize, edge: GraphEdge) {
        let index = index.min(self.edges.len());
        self.edges.insert(index, edge);
    }

    pub fn plugin_nodes(&self) -> BTreeSet<&str> {
        self.nodes
            .iter()
            .filter_map(|node| match node {
                GraphNode::Plugin { plugin_id, .. } => Some(plugin_id.as_str()),
                _ => None,
            })
            .collect()
    }
}

fn validate_port(node: &GraphNode, is_output: bool, port: &str) -> Result<(), String> {
    let valid = match (node, is_output) {
        (GraphNode::Input { .. }, true) => port == INPUT_PORT,
        (GraphNode::Plugin { .. }, true) => port == INPUT_PORT,
        (GraphNode::Plugin { .. }, false) => port == PROMPT_PORT || port == CONTEXT_PORT,
        (GraphNode::Combine { .. }, true) => port == INPUT_PORT,
        (GraphNode::Combine { .. }, false) => port == INPUT_PORT,
        (GraphNode::Result { .. }, false) => port == INPUT_PORT,
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err(format!(
            "node '{}' has no {} port '{}'",
            node.id(),
            if is_output { "output" } else { "input" },
            port
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_chain_and_round_trips() {
        let mut graph = GraphFile::new("chain", "Chain");
        let node = graph.add_plugin("mock_alpha", [220.0, 100.0]);
        graph.connect("input", &node, PROMPT_PORT).unwrap();
        graph.connect(&node, "result", INPUT_PORT).unwrap();
        graph.validate().unwrap();
        let text = toml::to_string_pretty(&graph).unwrap();
        let parsed: GraphFile = toml::from_str(&text).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.edges.len(), 2);
    }

    #[test]
    fn rejects_cycles_and_duplicate_prompt_edges() {
        let mut graph = GraphFile::new("bad", "Bad");
        let a = graph.add_plugin("a", [0.0, 0.0]);
        let b = graph.add_plugin("b", [0.0, 0.0]);
        graph.connect("input", &a, PROMPT_PORT).unwrap();
        graph.connect(&a, &b, PROMPT_PORT).unwrap();
        graph.connect(&b, &a, CONTEXT_PORT).unwrap();
        graph.connect(&b, "result", INPUT_PORT).unwrap();
        assert!(graph.validate().unwrap_err().contains("cycle"));
    }

    #[test]
    fn rejects_disconnected_nodes_and_missing_prompt() {
        let mut graph = GraphFile::new("disconnected", "Disconnected");
        let node = graph.add_plugin("a", [100.0, 100.0]);
        assert!(graph.validate().unwrap_err().contains("prompt"));
        graph.connect("input", &node, PROMPT_PORT).unwrap();
        assert!(graph.validate().unwrap_err().contains("must be connected"));
        graph.connect(&node, "result", INPUT_PORT).unwrap();
        let _ = graph.add_combine(MergeStrategy::Concat, [300.0, 300.0]);
        assert!(graph.validate().unwrap_err().contains("must be connected"));
    }

    #[test]
    fn rejects_duplicate_edges_and_missing_combine_helpers() {
        let mut graph = GraphFile::new("dupes", "Dupes");
        let node = graph.add_plugin("a", [100.0, 100.0]);
        graph.connect("input", &node, PROMPT_PORT).unwrap();
        graph.connect(&node, "result", INPUT_PORT).unwrap();
        graph.validate().unwrap();
        graph.edges.push(graph.edges[0].clone());
        assert!(graph.validate().unwrap_err().contains("duplicate edge"));

        let mut graph = GraphFile::new("helper", "Helper");
        let node = graph.add_plugin("a", [100.0, 100.0]);
        let combine = graph.add_combine(MergeStrategy::BestOf, [300.0, 100.0]);
        graph.connect("input", &node, PROMPT_PORT).unwrap();
        graph.connect(&node, &combine, INPUT_PORT).unwrap();
        graph.connect(&combine, "result", INPUT_PORT).unwrap();
        assert!(graph.validate().unwrap_err().contains("no judge"));
    }

    #[test]
    fn rejects_unknown_ports() {
        let mut graph = GraphFile::new("ports", "Ports");
        let node = graph.add_plugin("a", [100.0, 100.0]);
        assert!(graph.connect(&node, "input", INPUT_PORT).is_err());
        assert!(graph.connect(&node, &node, PROMPT_PORT).is_err());
        graph.connect("input", &node, PROMPT_PORT).unwrap();
        graph.connect(&node, "result", INPUT_PORT).unwrap();
        graph.validate().unwrap();
    }

    #[test]
    fn detaches_latest_incoming_edge_and_restores_original_position() {
        let mut graph = GraphFile::new("detach", "Detach");
        let a = graph.add_plugin("a", [0.0, 0.0]);
        let b = graph.add_plugin("b", [0.0, 120.0]);
        let c = graph.add_plugin("c", [240.0, 0.0]);
        graph.connect("input", &a, PROMPT_PORT).unwrap();
        graph.connect("input", &b, PROMPT_PORT).unwrap();
        graph.connect(&a, &c, CONTEXT_PORT).unwrap();
        graph.connect(&b, &c, CONTEXT_PORT).unwrap();
        let before = graph.edges.clone();
        let (index, edge) = graph.detach_latest_incoming(&c, CONTEXT_PORT).unwrap();
        assert_eq!(edge.from, b);
        assert_eq!(edge.to, c);
        assert_eq!(edge.to_port, CONTEXT_PORT);
        assert_eq!(graph.edges.len(), before.len() - 1);
        assert_eq!(graph.incoming_to(&c, CONTEXT_PORT).len(), 1);
        graph.restore_edge(index, edge);
        assert_eq!(graph.edges, before);
        assert_eq!(graph.edges[index], before[index]);
        assert!(graph.detach_latest_incoming(&c, "missing").is_none());
    }
}
