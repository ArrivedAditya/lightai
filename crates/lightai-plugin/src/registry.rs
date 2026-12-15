//! Runtime registry of model plugins.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures_util::future::join_all;
use lightai_config::{PluginManifest, SidecarSettings};
use lightai_core::Stage;

use crate::{build_plugin, HealthStatus, ModelPlugin, PluginError};

/// A concurrency-safe registry of plugins keyed by manifest ID.
#[derive(Default)]
pub struct PluginRegistry {
    plugins: BTreeMap<String, Arc<dyn ModelPlugin>>,
    disabled: BTreeSet<String>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_manifests(
        manifests: &[PluginManifest],
        sidecar: &SidecarSettings,
    ) -> Result<Self, PluginError> {
        let mut registry = Self::new();
        for manifest in manifests {
            let id = manifest.plugin.id.clone();
            let plugin = build_plugin(manifest.clone(), sidecar)
                .map_err(|error| PluginError::Backend(format!("plugin '{id}': {error}")))?;
            registry.insert(plugin);
        }
        Ok(registry)
    }

    pub fn insert(&mut self, plugin: Arc<dyn ModelPlugin>) {
        let id = plugin.manifest().plugin.id.clone();
        self.plugins.insert(id, plugin);
    }

    pub fn remove(&mut self, id: &str) -> Option<Arc<dyn ModelPlugin>> {
        self.disabled.remove(id);
        self.plugins.remove(id)
    }

    pub fn get(&self, id: &str) -> Option<&Arc<dyn ModelPlugin>> {
        self.plugins.get(id)
    }

    pub fn contains(&self, id: &str) -> bool {
        self.plugins.contains_key(id)
    }

    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// All plugins sorted by descending priority, then ID.
    pub fn list(&self) -> Vec<Arc<dyn ModelPlugin>> {
        let mut plugins: Vec<_> = self.plugins.values().cloned().collect();
        plugins.sort_by(|a, b| {
            b.manifest()
                .plugin
                .priority
                .cmp(&a.manifest().plugin.priority)
                .then_with(|| a.manifest().plugin.id.cmp(&b.manifest().plugin.id))
        });
        plugins
    }

    /// Plugins that declare a stage. Disabled plugins are excluded by default.
    pub fn by_stage(&self, stage: Stage, enabled_only: bool) -> Vec<Arc<dyn ModelPlugin>> {
        self.list()
            .into_iter()
            .filter(|plugin| plugin.manifest().plugin.stages.contains(&stage))
            .filter(|plugin| {
                !enabled_only
                    || (plugin.manifest().plugin.enabled
                        && !self.disabled.contains(&plugin.manifest().plugin.id))
            })
            .collect()
    }

    pub fn is_enabled(&self, id: &str) -> bool {
        self.plugins
            .get(id)
            .is_some_and(|plugin| plugin.manifest().plugin.enabled && !self.disabled.contains(id))
    }

    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> Result<(), PluginError> {
        if !self.plugins.contains_key(id) {
            return Err(PluginError::Backend(format!(
                "plugin '{id}' is not registered"
            )));
        }
        if enabled {
            self.disabled.remove(id);
        } else {
            self.disabled.insert(id.to_owned());
        }
        Ok(())
    }

    pub fn manifests(&self) -> Vec<PluginManifest> {
        self.list()
            .into_iter()
            .map(|plugin| plugin.manifest().clone())
            .collect()
    }

    /// Run health checks concurrently and map ID to status.
    pub async fn health_check_all(&self) -> BTreeMap<String, HealthStatus> {
        let entries: Vec<_> = self.plugins.iter().collect();
        let checks = entries.iter().map(|(id, plugin)| {
            let id = (*id).clone();
            let plugin = Arc::clone(plugin);
            let enabled = !self.disabled.contains(&id) && plugin.manifest().plugin.enabled;
            async move {
                let status = if enabled {
                    plugin.health().await
                } else {
                    HealthStatus::Disabled
                };
                (id, status)
            }
        });
        join_all(checks).await.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightai_config::PluginManifest;

    #[test]
    fn sorts_and_filters_by_stage() {
        let mut a = PluginManifest::mock("a", "a");
        a.plugin.priority = 1;
        a.plugin.stages = vec![Stage::Process];
        let mut b = PluginManifest::mock("b", "b");
        b.plugin.priority = 10;
        b.plugin.stages = vec![Stage::Move];
        let registry =
            PluginRegistry::from_manifests(&[a, b], &SidecarSettings::default()).expect("registry");
        assert_eq!(registry.list()[0].manifest().plugin.id, "b");
        assert_eq!(registry.by_stage(Stage::Process, true).len(), 1);
        assert_eq!(
            registry.by_stage(Stage::Move, true)[0].manifest().plugin.id,
            "b"
        );
    }

    #[tokio::test]
    async fn reports_disabled_plugins() {
        let manifest = PluginManifest::mock("a", "a");
        let mut registry =
            PluginRegistry::from_manifests(&[manifest], &SidecarSettings::default()).unwrap();
        registry.set_enabled("a", false).unwrap();
        let health = registry.health_check_all().await;
        assert_eq!(health["a"], HealthStatus::Disabled);
        assert!(registry.by_stage(Stage::Process, true).is_empty());
    }
}
