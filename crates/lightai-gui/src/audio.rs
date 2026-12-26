//! Native WAV playback for generated voice output.
//!
//! Playback runs on a dedicated thread so opening an audio device or decoding a
//! file never blocks the GPUI event loop. Failures are reported back through the
//! callback; stopping is cooperative and always wins over playback completion.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use rodio::{Decoder, OutputStream, Sink};

#[cfg(test)]
use std::path::PathBuf;

/// Handle for one in-flight WAV playback.
pub struct AudioPlayback {
    stop: Arc<AtomicBool>,
}

impl AudioPlayback {
    /// Start playing `path` on a worker thread. `on_error` is invoked only for
    /// real playback failures, never for an intentional stop.
    pub fn start<F>(path: &Path, on_error: F) -> Result<Self, String>
    where
        F: FnOnce(String) + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let path = path.to_path_buf();
        thread::Builder::new()
            .name("lightai-audio".into())
            .spawn(move || {
                if let Err(error) = play_wav_file(&path, &worker_stop) {
                    if !worker_stop.load(Ordering::SeqCst) {
                        on_error(error);
                    }
                }
            })
            .map_err(|error| format!("failed to start audio playback thread: {error}"))?;
        Ok(Self { stop })
    }

    /// Request that the current playback stop as soon as possible.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

impl Drop for AudioPlayback {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Default for AudioPlayback {
    fn default() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// Blocking WAV playback used by the worker thread and headless tests.
pub fn play_wav_file(path: &Path, stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::SeqCst) {
        return Ok(());
    }
    let file = File::open(path)
        .map_err(|error| format!("failed to open audio file {}: {error}", path.display()))?;
    let decoder = Decoder::new(BufReader::new(file))
        .map_err(|error| format!("failed to decode audio file {}: {error}", path.display()))?;
    if stop.load(Ordering::SeqCst) {
        return Ok(());
    }
    let (_stream, handle) = OutputStream::try_default()
        .map_err(|error| format!("no audio output device for {}: {error}", path.display()))?;
    let sink =
        Sink::try_new(&handle).map_err(|error| format!("failed to start audio output: {error}"))?;
    sink.append(decoder);
    while !sink.empty() {
        if stop.load(Ordering::SeqCst) {
            sink.stop();
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "lightai-audio-{}-{}-{name}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn stopped_playback_does_not_touch_files() {
        let stop = AtomicBool::new(true);
        let path = temp_path("missing.wav");
        assert_eq!(play_wav_file(&path, &stop), Ok(()));
    }

    #[test]
    fn reports_missing_audio_file() {
        let stop = AtomicBool::new(false);
        let path = temp_path("missing.wav");
        let error = play_wav_file(&path, &stop).unwrap_err();
        assert!(error.contains("failed to open audio file"), "{error}");
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[test]
    fn reports_invalid_wav_before_opening_a_device() {
        let stop = AtomicBool::new(false);
        let path = temp_path("invalid.wav");
        std::fs::write(&path, b"not a wav file").unwrap();
        let error = play_wav_file(&path, &stop).unwrap_err();
        assert!(error.contains("failed to decode audio file"), "{error}");
        let _ = std::fs::remove_file(path);
    }
}
