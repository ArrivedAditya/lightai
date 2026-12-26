//! Pure viewport, geometry, and hit-testing logic for the graph editor.
//!
//! Keeping this separate from GPUI makes graph navigation and port targeting
//! deterministic and unit-testable without a display.

use lightai_config::graph::{CONTEXT_PORT, INPUT_PORT, PROMPT_PORT};
use lightai_config::{GraphFile, GraphNode};

pub const MIN_ZOOM: f32 = 0.25;
pub const MAX_ZOOM: f32 = 2.5;
pub const FIT_MAX_ZOOM: f32 = 1.35;
pub const FRAME_MARGIN: f32 = 36.0;

pub const NODE_W: f32 = 188.0;
pub const NODE_HEADER: f32 = 28.0;
pub const NODE_BODY_TOP: f32 = 6.0;
pub const NODE_ROW_H: f32 = 23.0;
pub const NODE_BODY_BOTTOM: f32 = 8.0;

pub const PORT_HIT_RADIUS_PX: f32 = 14.0;
pub const PORT_SNAP_RADIUS_PX: f32 = 18.0;
pub const CLICK_DRAG_THRESHOLD_PX: f32 = 4.0;
pub const SOCKET_RADIUS_WORLD: f32 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub pan_x: f32,
    pub pan_y: f32,
    pub zoom: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            pan_x: 0.0,
            pan_y: 0.0,
            zoom: 1.0,
        }
    }
}

impl Viewport {
    pub fn world_to_screen(&self, world: [f32; 2]) -> [f32; 2] {
        [
            world[0] * self.zoom + self.pan_x,
            world[1] * self.zoom + self.pan_y,
        ]
    }

    pub fn screen_to_world(&self, screen: [f32; 2]) -> [f32; 2] {
        [
            (screen[0] - self.pan_x) / self.zoom,
            (screen[1] - self.pan_y) / self.zoom,
        ]
    }

    pub fn pan_by(&mut self, dx: f32, dy: f32) {
        self.pan_x += dx;
        self.pan_y += dy;
    }

    /// Multiply the zoom while keeping the world point under the cursor fixed.
    pub fn zoom_by_around(&mut self, cursor: [f32; 2], factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let old_zoom = self.zoom;
        let new_zoom = (old_zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        if (new_zoom - old_zoom).abs() < f32::EPSILON {
            return;
        }
        let world = self.screen_to_world(cursor);
        self.zoom = new_zoom;
        self.pan_x = cursor[0] - world[0] * new_zoom;
        self.pan_y = cursor[1] - world[1] * new_zoom;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortDirection {
    Input,
    Output,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortRef {
    pub node_id: String,
    pub direction: PortDirection,
    pub name: String,
}

impl PortRef {
    pub fn new(
        node_id: impl Into<String>,
        direction: PortDirection,
        name: impl Into<String>,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            direction,
            name: name.into(),
        }
    }

    /// Whether a wire can be dragged between these two sockets.
    pub fn compatible_with(&self, other: &Self) -> bool {
        self.direction != other.direction && self.node_id != other.node_id
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldRect {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
}

pub fn node_row_count(node: &GraphNode) -> usize {
    match node {
        GraphNode::Plugin { .. } => 3,
        GraphNode::Input { .. } | GraphNode::Result { .. } | GraphNode::Combine { .. } => 1,
    }
}

pub fn node_height(node: &GraphNode) -> f32 {
    NODE_HEADER + NODE_BODY_TOP + node_row_count(node) as f32 * NODE_ROW_H + NODE_BODY_BOTTOM
}

pub fn node_world_bounds(node: &GraphNode) -> WorldRect {
    let position = node.position();
    WorldRect {
        min_x: position[0],
        min_y: position[1],
        max_x: position[0] + NODE_W,
        max_y: position[1] + node_height(node),
    }
}

pub fn graph_world_bounds(graph: &GraphFile) -> Option<WorldRect> {
    let mut bounds: Option<WorldRect> = None;
    for node in &graph.nodes {
        let rect = node_world_bounds(node);
        bounds = Some(match bounds {
            None => rect,
            Some(current) => WorldRect {
                min_x: current.min_x.min(rect.min_x),
                min_y: current.min_y.min(rect.min_y),
                max_x: current.max_x.max(rect.max_x),
                max_y: current.max_y.max(rect.max_y),
            },
        });
    }
    bounds
}

pub fn port_row(node: &GraphNode, direction: PortDirection, port: &str) -> Option<usize> {
    match (node, direction) {
        (GraphNode::Input { .. }, PortDirection::Output) if port == INPUT_PORT => Some(0),
        (GraphNode::Result { .. }, PortDirection::Input) if port == INPUT_PORT => Some(0),
        (GraphNode::Combine { .. }, PortDirection::Input) if port == INPUT_PORT => Some(0),
        (GraphNode::Combine { .. }, PortDirection::Output) if port == INPUT_PORT => Some(0),
        (GraphNode::Plugin { .. }, PortDirection::Input) if port == PROMPT_PORT => Some(0),
        (GraphNode::Plugin { .. }, PortDirection::Input) if port == CONTEXT_PORT => Some(1),
        (GraphNode::Plugin { .. }, PortDirection::Output) if port == INPUT_PORT => Some(2),
        _ => None,
    }
}

pub fn ports_for_node(node: &GraphNode) -> Vec<PortRef> {
    match node {
        GraphNode::Input { .. } => vec![PortRef::new(node.id(), PortDirection::Output, INPUT_PORT)],
        GraphNode::Result { .. } => {
            vec![PortRef::new(node.id(), PortDirection::Input, INPUT_PORT)]
        }
        GraphNode::Combine { .. } => vec![
            PortRef::new(node.id(), PortDirection::Input, INPUT_PORT),
            PortRef::new(node.id(), PortDirection::Output, INPUT_PORT),
        ],
        GraphNode::Plugin { .. } => vec![
            PortRef::new(node.id(), PortDirection::Input, PROMPT_PORT),
            PortRef::new(node.id(), PortDirection::Input, CONTEXT_PORT),
            PortRef::new(node.id(), PortDirection::Output, INPUT_PORT),
        ],
    }
}

pub fn port_world_pos(node: &GraphNode, port: &PortRef) -> Option<[f32; 2]> {
    let row = port_row(node, port.direction, &port.name)?;
    let position = node.position();
    let x = match port.direction {
        PortDirection::Input => position[0],
        PortDirection::Output => position[0] + NODE_W,
    };
    let y = position[1] + NODE_HEADER + NODE_BODY_TOP + (row as f32 + 0.5) * NODE_ROW_H;
    Some([x, y])
}

pub fn graph_ports(graph: &GraphFile) -> Vec<(PortRef, [f32; 2])> {
    let mut ports = Vec::new();
    for node in &graph.nodes {
        for port in ports_for_node(node) {
            if let Some(position) = port_world_pos(node, &port) {
                ports.push((port, position));
            }
        }
    }
    ports
}

pub fn port_radius_px(zoom: f32) -> f32 {
    (SOCKET_RADIUS_WORLD * zoom).clamp(4.0, 8.0)
}

pub fn hit_port(
    graph: &GraphFile,
    viewport: &Viewport,
    point: [f32; 2],
    radius_px: f32,
) -> Option<PortRef> {
    let mut best: Option<(f32, PortRef)> = None;
    let max_distance_sq = radius_px * radius_px;
    for (port, world) in graph_ports(graph) {
        let screen = viewport.world_to_screen(world);
        let dx = screen[0] - point[0];
        let dy = screen[1] - point[1];
        let distance_sq = dx * dx + dy * dy;
        if distance_sq <= max_distance_sq
            && best
                .as_ref()
                .is_none_or(|(best_distance, _)| distance_sq < *best_distance)
        {
            best = Some((distance_sq, port));
        }
    }
    best.map(|(_, port)| port)
}

pub fn snap_target(
    graph: &GraphFile,
    viewport: &Viewport,
    origin: &PortRef,
    point: [f32; 2],
    radius_px: f32,
) -> Option<PortRef> {
    let mut best: Option<(f32, PortRef)> = None;
    let max_distance_sq = radius_px * radius_px;
    for (port, world) in graph_ports(graph) {
        if !origin.compatible_with(&port) {
            continue;
        }
        let screen = viewport.world_to_screen(world);
        let dx = screen[0] - point[0];
        let dy = screen[1] - point[1];
        let distance_sq = dx * dx + dy * dy;
        if distance_sq <= max_distance_sq
            && best
                .as_ref()
                .is_none_or(|(best_distance, _)| distance_sq < *best_distance)
        {
            best = Some((distance_sq, port));
        }
    }
    best.map(|(_, port)| port)
}

pub fn hit_node(graph: &GraphFile, viewport: &Viewport, point: [f32; 2]) -> Option<String> {
    for node in graph.nodes.iter().rev() {
        let rect = node_world_bounds(node);
        let top_left = viewport.world_to_screen([rect.min_x, rect.min_y]);
        let width = NODE_W * viewport.zoom;
        let height = (rect.max_y - rect.min_y) * viewport.zoom;
        if point[0] >= top_left[0]
            && point[0] <= top_left[0] + width
            && point[1] >= top_left[1]
            && point[1] <= top_left[1] + height
        {
            return Some(node.id().to_owned());
        }
    }
    None
}

pub fn fit_view_rect(rect: WorldRect, canvas_size: [f32; 2], margin: f32) -> Viewport {
    if canvas_size[0] <= 1.0 || canvas_size[1] <= 1.0 {
        return Viewport::default();
    }
    let width = (rect.max_x - rect.min_x).max(1.0);
    let height = (rect.max_y - rect.min_y).max(1.0);
    let available_width = (canvas_size[0] - 2.0 * margin).max(1.0);
    let available_height = (canvas_size[1] - 2.0 * margin).max(1.0);
    let zoom = (available_width / width)
        .min(available_height / height)
        .clamp(MIN_ZOOM, FIT_MAX_ZOOM);
    let center_x = (rect.min_x + rect.max_x) * 0.5;
    let center_y = (rect.min_y + rect.max_y) * 0.5;
    Viewport {
        pan_x: canvas_size[0] * 0.5 - center_x * zoom,
        pan_y: canvas_size[1] * 0.5 - center_y * zoom,
        zoom,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.01,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_point_close(actual: [f32; 2], expected: [f32; 2]) {
        assert_close(actual[0], expected[0]);
        assert_close(actual[1], expected[1]);
    }

    #[test]
    fn viewport_round_trips_world_and_screen() {
        let viewport = Viewport {
            pan_x: 37.0,
            pan_y: -21.0,
            zoom: 1.4,
        };
        let world = [123.5, -48.25];
        let screen = viewport.world_to_screen(world);
        assert_point_close(viewport.screen_to_world(screen), world);
    }

    #[test]
    fn zoom_keeps_cursor_world_position_fixed() {
        let mut viewport = Viewport {
            pan_x: 12.0,
            pan_y: 24.0,
            zoom: 1.0,
        };
        let cursor = [320.0, 210.0];
        let before = viewport.screen_to_world(cursor);
        viewport.zoom_by_around(cursor, 1.75);
        assert_close(viewport.zoom, 1.75);
        assert_point_close(viewport.screen_to_world(cursor), before);
        viewport.zoom_by_around(cursor, 100.0);
        assert_close(viewport.zoom, MAX_ZOOM);
        viewport.zoom_by_around(cursor, 0.0001);
        assert_close(viewport.zoom, MIN_ZOOM);
    }

    #[test]
    fn fit_centers_and_frames_graph() {
        let graph = GraphFile::new("fit", "Fit");
        let rect = graph_world_bounds(&graph).unwrap();
        let viewport = fit_view_rect(rect, [800.0, 600.0], FRAME_MARGIN);
        assert!(viewport.zoom > 0.0 && viewport.zoom <= FIT_MAX_ZOOM);
        let center_world = [
            (rect.min_x + rect.max_x) * 0.5,
            (rect.min_y + rect.max_y) * 0.5,
        ];
        let center_screen = viewport.world_to_screen(center_world);
        assert_point_close(center_screen, [400.0, 300.0]);
        let top_left = viewport.world_to_screen([rect.min_x, rect.min_y]);
        let bottom_right = viewport.world_to_screen([rect.max_x, rect.max_y]);
        assert!(top_left[0] >= FRAME_MARGIN - 0.01);
        assert!(top_left[1] >= FRAME_MARGIN - 0.01);
        assert!(bottom_right[0] <= 800.0 - FRAME_MARGIN + 0.01);
        assert!(bottom_right[1] <= 600.0 - FRAME_MARGIN + 0.01);
    }

    #[test]
    fn plugin_sockets_have_distinct_rows_and_are_hit_testable() {
        let mut graph = GraphFile::new("ports", "Ports");
        let plugin_id = graph.add_plugin("mock_alpha", [250.0, 150.0]);
        graph.connect("input", &plugin_id, PROMPT_PORT).unwrap();
        graph.connect(&plugin_id, "result", INPUT_PORT).unwrap();
        let viewport = Viewport::default();
        let plugin = graph.node(&plugin_id).unwrap();
        let prompt = PortRef::new(&plugin_id, PortDirection::Input, PROMPT_PORT);
        let context = PortRef::new(&plugin_id, PortDirection::Input, CONTEXT_PORT);
        let output = PortRef::new(&plugin_id, PortDirection::Output, INPUT_PORT);
        let prompt_pos = port_world_pos(plugin, &prompt).unwrap();
        let context_pos = port_world_pos(plugin, &context).unwrap();
        let output_pos = port_world_pos(plugin, &output).unwrap();
        assert_close(context_pos[1] - prompt_pos[1], NODE_ROW_H);
        assert_close(output_pos[1] - context_pos[1], NODE_ROW_H);
        assert!(context_pos[1] - prompt_pos[1] >= NODE_ROW_H);
        assert_close(output_pos[0] - prompt_pos[0], NODE_W);

        assert_eq!(
            hit_port(
                &graph,
                &viewport,
                viewport.world_to_screen(prompt_pos),
                PORT_HIT_RADIUS_PX
            ),
            Some(prompt.clone())
        );
        assert_eq!(
            hit_port(
                &graph,
                &viewport,
                viewport.world_to_screen(context_pos),
                PORT_HIT_RADIUS_PX
            ),
            Some(context.clone())
        );
        assert_eq!(
            hit_node(&graph, &viewport, viewport.world_to_screen([260.0, 160.0])),
            Some(plugin_id.clone())
        );
        assert_eq!(hit_node(&graph, &viewport, [5.0, 5.0]), None);
    }

    #[test]
    fn snapping_only_targets_compatible_sockets() {
        let mut graph = GraphFile::new("snap", "Snap");
        let plugin_id = graph.add_plugin("mock_alpha", [250.0, 150.0]);
        let plugin_b = graph.add_plugin("mock_beta", [480.0, 150.0]);
        graph.connect("input", &plugin_id, PROMPT_PORT).unwrap();
        graph.connect(&plugin_id, &plugin_b, PROMPT_PORT).unwrap();
        graph.connect(&plugin_b, "result", INPUT_PORT).unwrap();
        let viewport = Viewport::default();
        let plugin = graph.node(&plugin_id).unwrap();
        let plugin_b_node = graph.node(&plugin_b).unwrap();
        let output = PortRef::new(&plugin_id, PortDirection::Output, INPUT_PORT);
        let prompt = PortRef::new(&plugin_b, PortDirection::Input, PROMPT_PORT);
        let context = PortRef::new(&plugin_b, PortDirection::Input, CONTEXT_PORT);
        let result_input = PortRef::new("result", PortDirection::Input, INPUT_PORT);
        let prompt_screen =
            viewport.world_to_screen(port_world_pos(plugin_b_node, &prompt).unwrap());
        let context_screen =
            viewport.world_to_screen(port_world_pos(plugin_b_node, &context).unwrap());
        let result_screen = viewport
            .world_to_screen(port_world_pos(graph.node("result").unwrap(), &result_input).unwrap());
        let output_screen = viewport.world_to_screen(port_world_pos(plugin, &output).unwrap());

        assert_eq!(
            snap_target(
                &graph,
                &viewport,
                &output,
                prompt_screen,
                PORT_SNAP_RADIUS_PX
            ),
            Some(prompt)
        );
        assert_eq!(
            snap_target(
                &graph,
                &viewport,
                &output,
                context_screen,
                PORT_SNAP_RADIUS_PX
            ),
            Some(context)
        );
        assert_eq!(
            snap_target(
                &graph,
                &viewport,
                &output,
                result_screen,
                PORT_SNAP_RADIUS_PX
            ),
            Some(result_input)
        );
        assert_eq!(
            snap_target(
                &graph,
                &viewport,
                &output,
                output_screen,
                PORT_SNAP_RADIUS_PX
            ),
            None
        );

        let input_to_output = PortRef::new(&plugin_b, PortDirection::Input, PROMPT_PORT);
        assert_eq!(
            snap_target(
                &graph,
                &viewport,
                &input_to_output,
                output_screen,
                PORT_SNAP_RADIUS_PX
            ),
            Some(output.clone())
        );

        let result_output = PortRef::new("result", PortDirection::Output, INPUT_PORT);
        assert!(!output.compatible_with(&output));
        assert!(!result_output.compatible_with(&PortRef::new(
            &plugin_id,
            PortDirection::Output,
            INPUT_PORT
        )));
    }
}
