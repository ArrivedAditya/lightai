//! `lightai` command-line interface.

use std::io::Write;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use lightai_core::{CombineMode, Thread};
use lightai_engine::RunOverrides;
use lightai_plugin::resolve_command;
use lightai_runtime::LightAi;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Parser)]
#[command(
    name = "lightai",
    version,
    about = "LightAI: composable model plugins over a shared Thread",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run one stimulus through the pipeline.
    Run(RunArgs),
    /// Start an interactive multi-turn chat.
    Chat(ChatArgs),
    /// Inspect registered plugins.
    Plugins {
        #[command(subcommand)]
        action: PluginsAction,
    },
    /// Inspect ensemble presets.
    Ensembles {
        #[command(subcommand)]
        action: EnsemblesAction,
    },
    /// Convert a legacy Python YAML config into a TOML project tree.
    Migrate {
        /// Legacy YAML file.
        file: PathBuf,
        /// Output directory (defaults to ./migrated).
        #[arg(long, short, default_value = "migrated")]
        out: PathBuf,
    },
    /// Check configuration, plugins, and the Python/uv environment.
    Doctor(ConfigArgs),
    /// Serve the OpenAI-compatible HTTP daemon.
    Serve(ServeArgs),
    /// Launch the GPUI desktop app.
    Gui(GuiArgs),
}

#[derive(Args, Clone)]
struct ConfigArgs {
    /// Path to lightai.toml or a legacy YAML file.
    #[arg(short, long, default_value = "lightai.toml")]
    config: PathBuf,
}

#[derive(Args)]
struct RunArgs {
    /// User stimulus.
    prompt: String,
    #[command(flatten)]
    config: ConfigArgs,
    /// Ensemble preset ID.
    #[arg(long, short)]
    ensemble: Option<String>,
    /// Override the combine mode.
    #[arg(long, short, value_enum)]
    mode: Option<ModeArg>,
    /// Override the merge strategy.
    #[arg(long, value_enum)]
    merge: Option<MergeArg>,
    /// Restrict execution to these plugin IDs (repeatable).
    #[arg(long = "plugin", value_name = "ID")]
    plugins: Vec<String>,
    /// Print the Thread execution trace.
    #[arg(long, short)]
    trace: bool,
}

#[derive(Args)]
struct ChatArgs {
    #[command(flatten)]
    config: ConfigArgs,
    #[arg(long, short)]
    ensemble: Option<String>,
    #[arg(long, short, value_enum)]
    mode: Option<ModeArg>,
    #[arg(long, value_enum)]
    merge: Option<MergeArg>,
    #[arg(long = "plugin", value_name = "ID")]
    plugins: Vec<String>,
    #[arg(long, short)]
    trace: bool,
}

#[derive(Args)]
struct GuiArgs {
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    config: ConfigArgs,
    /// Interface to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port to bind.
    #[arg(long, short, default_value_t = 8000)]
    port: u16,
}

#[derive(Subcommand)]
enum PluginsAction {
    /// List registered plugins.
    List(ConfigArgs),
    /// Run health checks.
    Check(ConfigArgs),
}

#[derive(Subcommand)]
enum EnsemblesAction {
    /// List ensemble presets.
    List(ConfigArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModeArg {
    Single,
    Parallel,
    Sequential,
    Race,
    Compare,
}

impl From<ModeArg> for CombineMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::Single => CombineMode::Single,
            ModeArg::Parallel => CombineMode::Parallel,
            ModeArg::Sequential => CombineMode::Sequential,
            ModeArg::Race => CombineMode::Race,
            ModeArg::Compare => CombineMode::Compare,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MergeArg {
    Concat,
    Synthesize,
    Vote,
    #[value(name = "best_of")]
    BestOf,
    #[value(name = "first_success")]
    FirstSuccess,
    None,
}

impl From<MergeArg> for lightai_core::MergeStrategy {
    fn from(value: MergeArg) -> Self {
        match value {
            MergeArg::Concat => lightai_core::MergeStrategy::Concat,
            MergeArg::Synthesize => lightai_core::MergeStrategy::Synthesize,
            MergeArg::Vote => lightai_core::MergeStrategy::Vote,
            MergeArg::BestOf => lightai_core::MergeStrategy::BestOf,
            MergeArg::FirstSuccess => lightai_core::MergeStrategy::FirstSuccess,
            MergeArg::None => lightai_core::MergeStrategy::None,
        }
    }
}

fn overrides(
    ensemble: Option<String>,
    mode: Option<ModeArg>,
    merge: Option<MergeArg>,
    plugins: Vec<String>,
) -> RunOverrides {
    RunOverrides {
        ensemble,
        mode: mode.map(Into::into),
        merge: merge.map(Into::into),
        member_ids: if plugins.is_empty() {
            None
        } else {
            Some(plugins)
        },
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    if let Err(error) = execute(cli).await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn execute(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Command::Run(args) => run(args).await,
        Command::Chat(args) => chat(args).await,
        Command::Plugins { action } => match action {
            PluginsAction::List(config) => plugins_list(&config.config).await,
            PluginsAction::Check(config) => plugins_check(&config.config).await,
        },
        Command::Ensembles { action } => match action {
            EnsemblesAction::List(config) => ensembles_list(&config.config),
        },
        Command::Migrate { file, out } => migrate(&file, &out),
        Command::Doctor(config) => doctor(&config.config).await,
        Command::Serve(args) => serve(args).await,
        Command::Gui(args) => gui(&args.config.config),
    }
}

async fn run(args: RunArgs) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(&args.config.config)?;
    let (outcome, thread) = ai
        .chat(
            args.prompt,
            None,
            overrides(args.ensemble, args.mode, args.merge, args.plugins),
        )
        .await?;
    println!("{}", outcome.response.content);
    if let Some(audio_path) = outcome
        .response
        .metadata
        .get("audio_path")
        .and_then(serde_json::Value::as_str)
    {
        eprintln!("audio: {audio_path}");
    }
    if args.trace {
        print_traces(&thread, 0);
    }
    Ok(())
}

async fn chat(args: ChatArgs) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(&args.config.config)?;
    let mut thread = ai.create_thread();
    let overrides = overrides(args.ensemble, args.mode, args.merge, args.plugins);
    println!(
        "LightAI ({}) ready. Type 'exit' or 'quit' to stop.\n",
        ai.name()
    );

    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    loop {
        print!("you> ");
        std::io::stdout().flush()?;
        let Some(line) = lines.next_line().await? else {
            break;
        };
        let prompt = line.trim();
        if prompt.eq_ignore_ascii_case("exit") || prompt.eq_ignore_ascii_case("quit") {
            break;
        }
        if prompt.is_empty() {
            continue;
        }
        let start = thread.traces.len();
        let cancel = tokio_util::sync::CancellationToken::new();
        match ai
            .chat_with_events_in_thread(
                &mut thread,
                prompt.to_owned(),
                overrides.clone(),
                None,
                cancel,
            )
            .await
        {
            Ok(outcome) => {
                println!("\nlightai> {}\n", outcome.response.content);
                if let Some(audio_path) = outcome
                    .response
                    .metadata
                    .get("audio_path")
                    .and_then(serde_json::Value::as_str)
                {
                    eprintln!("audio: {audio_path}");
                }
            }
            Err(error) => {
                eprintln!("\nerror: {error}\n");
            }
        }
        if args.trace {
            for event in &thread.traces[start..] {
                println!(
                    "  [{}] {:<18} | {:<5} | {:.1}ms",
                    event.step,
                    event.module_id,
                    format!("{:?}", event.action).to_lowercase(),
                    event.latency_ms
                );
            }
        }
    }
    Ok(())
}

async fn plugins_list(config: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(config)?;
    let health = ai.health().await;
    let names = ai.plugin_display_names();
    let manifests = ai.plugins();
    if manifests.is_empty() {
        println!("(no plugins)");
        return Ok(());
    }
    for manifest in manifests {
        let id = &manifest.plugin.id;
        let status = health
            .get(id)
            .map(ToString::to_string)
            .unwrap_or_else(|| "unknown".into());
        let name = names
            .get(id)
            .cloned()
            .unwrap_or_else(|| manifest.plugin.name.clone());
        println!(
            "  - {:<20} {:<28} | {:<8} | caps={}",
            id,
            name,
            status,
            if manifest.plugin.capabilities.is_empty() {
                "-".to_owned()
            } else {
                manifest.plugin.capabilities.join(",")
            }
        );
    }
    Ok(())
}

async fn plugins_check(config: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(config)?;
    let health = ai.health().await;
    let names = ai.plugin_display_names();
    for manifest in ai.plugins() {
        let id = &manifest.plugin.id;
        let status = health
            .get(id)
            .map(ToString::to_string)
            .unwrap_or_else(|| "unknown".into());
        let name = names
            .get(id)
            .cloned()
            .unwrap_or_else(|| manifest.plugin.name.clone());
        println!("{:<20} {:<10} {}", id, status, name);
    }
    Ok(())
}

fn ensembles_list(config: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(config)?;
    if ai.ensembles().is_empty() {
        println!("(no ensembles)");
        return Ok(());
    }
    for ensemble in ai.ensembles() {
        let members = ensemble.enabled_member_ids().join(", ");
        println!(
            "{:<20} mode={:<10?} merge={:<12?} members=[{}]",
            ensemble.ensemble.id,
            ensemble.ensemble.mode,
            ensemble.effective_merge(),
            members
        );
    }
    Ok(())
}

fn migrate(file: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let report = lightai_config::migrate_legacy(file, out)?;
    println!("wrote {}", report.config.display());
    println!("plugins: {}", report.plugins.len());
    println!("ensembles: {}", report.ensembles.len());
    Ok(())
}

async fn doctor(config: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(config)?;
    println!("LightAI {} ({})", env!("CARGO_PKG_VERSION"), ai.name());
    println!("config: {}", config.display());
    println!("plugins: {}", ai.plugins().len());
    println!("ensembles: {}", ai.ensembles().len());

    let health = ai.health().await;
    let names = ai.plugin_display_names();
    for manifest in ai.plugins() {
        let id = &manifest.plugin.id;
        let status = health
            .get(id)
            .map(ToString::to_string)
            .unwrap_or_else(|| "unknown".into());
        let name = names
            .get(id)
            .cloned()
            .unwrap_or_else(|| manifest.plugin.name.clone());
        println!("  {:<20} {:<10} {}", id, status, name);
        if let Some(effort) = &manifest.backend.reasoning_effort {
            println!("    reasoning_effort: {effort}");
        }
        if lightai_plugin::is_sidecar(&manifest.backend) {
            let settings = ai.project.sidecar.clone();
            match resolve_command(&manifest.backend, &settings) {
                Ok(command) => println!("    sidecar: {}", command.label),
                Err(error) => println!("    sidecar: {error}"),
            }
        }
    }
    Ok(())
}

async fn serve(args: ServeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let ai = LightAi::from_config(&args.config.config)?;
    let shared = std::sync::Arc::new(tokio::sync::RwLock::new(ai));
    println!(
        "lightai daemon listening on http://{}:{}",
        args.host, args.port
    );
    lightai_daemon::serve(shared, &args.host, args.port).await?;
    Ok(())
}

fn gui(config: &Path) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "linux")]
    if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return Err(
            "no graphical display found (DISPLAY/WAYLAND_DISPLAY unset). \
             Use `lightai run` or `lightai chat` in headless environments."
                .into(),
        );
    }
    if !config.exists() {
        return Err(format!("configuration file not found: {}", config.display()).into());
    }
    let binary = std::env::var_os("LIGHTAI_GUI_BIN")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|parent| parent.join("lightai-gui")))
                .filter(|path| path.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("lightai-gui"));
    let status = std::process::Command::new(&binary)
        .arg("--config")
        .arg(config)
        .status()
        .map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "failed to launch {}: {error}. Build it with `cargo build -p lightai-gui` \
                     or set LIGHTAI_GUI_BIN.",
                    binary.display()
                ),
            )
        })?;
    if !status.success() {
        return Err(format!("{} exited with {status}", binary.display()).into());
    }
    Ok(())
}

fn print_traces(thread: &Thread, start: usize) {
    println!("\n--- Thread Trace ---");
    for event in &thread.traces[start..] {
        let mut line = format!(
            "[{}] {:<20} | {:<5} | {:.1}ms",
            event.step,
            event.module_id,
            format!("{:?}", event.action).to_lowercase(),
            event.latency_ms
        );
        if !event.details.is_empty() {
            line.push_str(&format!(" | {:?}", event.details));
        }
        println!("{line}");
    }
}
