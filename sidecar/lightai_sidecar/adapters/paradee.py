"""Paradee 1.3 TTS adapter for the LightAI Python sidecar.

Paradee (https://github.com/sahilmahendrakar/paradee) is an 8M-parameter
text-to-speech model distilled from Kokoro-82M. It runs locally at 24 kHz and
supports voices such as ``af_heart``, ``bf_isabella``, ``bm_fable``,
``ff_siwis``, and ``em_alex``.

Install in your Python/uv environment:

    pip install git+https://github.com/sahilmahendrakar/paradee soundfile
"""

from __future__ import annotations

import importlib
import inspect
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

Emitter = Callable[[str], None]

PARADEE_REPO = "https://github.com/sahilmahendrakar/paradee"
DEFAULT_VOICE = "af_heart"
DEFAULT_SAMPLE_RATE = 24000


class ParadeeAdapter:
    name = "paradee"

    def __init__(self, config: dict[str, Any]) -> None:
        extra = config.get("extra") or {}
        voice = (
            config.get("paradee_voice")
            or extra.get("paradee_voice")
            or os.environ.get("LIGHTAI_PARADEE_VOICE")
            or DEFAULT_VOICE
        )
        self.voice = str(voice).strip() or DEFAULT_VOICE
        speed = config.get("paradee_speed")
        if speed is None:
            speed = extra.get("paradee_speed")
        self.speed = float(speed) if speed is not None else 1.0
        output_dir = (
            config.get("paradee_output_dir")
            or extra.get("paradee_output_dir")
            or os.environ.get("LIGHTAI_PARADEE_OUTPUT_DIR")
        )
        self.output_dir = (
            Path(str(output_dir)).expanduser()
            if output_dir
            else Path(tempfile.gettempdir()) / "lightai-paradee"
        )
        self._tts: Any = None

    @staticmethod
    def _paradee_module() -> Any:
        try:
            return importlib.import_module("paradee")
        except ImportError as exc:
            raise RuntimeError(
                "paradee is not installed in this Python environment "
                f"(install with `pip install git+{PARADEE_REPO}`)"
            ) from exc

    @staticmethod
    def _soundfile_module() -> Any:
        try:
            return importlib.import_module("soundfile")
        except ImportError as exc:
            raise RuntimeError(
                "soundfile is not installed in this Python environment "
                "(install with `pip install soundfile`)"
            ) from exc

    def _model(self) -> Any:
        if self._tts is None:
            module = self._paradee_module()
            cls = getattr(module, "Paradee", None)
            if cls is None:
                raise RuntimeError(
                    "installed `paradee` package does not expose `Paradee`"
                )
            self._tts = cls()
        return self._tts

    def _sample_rate(self) -> int:
        try:
            module = self._paradee_module()
            return int(getattr(module, "SAMPLE_RATE", DEFAULT_SAMPLE_RATE))
        except Exception:  # noqa: BLE001
            return DEFAULT_SAMPLE_RATE

    def health(self) -> tuple[str, str]:
        try:
            self._paradee_module()
        except Exception as exc:  # noqa: BLE001 - report environment failures
            return "unreachable", str(exc)
        try:
            self._soundfile_module()
        except Exception as exc:  # noqa: BLE001 - report missing writer
            return "degraded", str(exc)
        return "healthy", f"paradee ready voice={self.voice} speed={self.speed}"

    def _synthesize(self, tts: Any, text: str) -> Any:
        kwargs: dict[str, Any] = {"voice": self.voice}
        try:
            signature = inspect.signature(tts.__call__)
            if "speed" in signature.parameters and self.speed != 1.0:
                kwargs["speed"] = self.speed
        except (TypeError, ValueError):
            pass
        return tts(text, **kwargs)

    def generate(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        emit: Emitter,
    ) -> dict[str, Any]:
        text = str(messages[-1].get("content", "")).strip() if messages else ""
        if not text:
            return {
                "content": "",
                "usage": {"tokens_in": 0, "tokens_out": 0},
                "metadata": {
                    "backend": "paradee",
                    "adapter": self.name,
                    "voice": self.voice,
                    "speed": self.speed,
                },
            }

        tts = self._model()
        sf = self._soundfile_module()
        sample_rate = self._sample_rate()

        started = time.perf_counter()
        audio = self._synthesize(tts, text)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.output_dir / f"voice-{uuid.uuid4().hex[:12]}.wav"
        sf.write(str(out_path), audio, sample_rate)
        latency_ms = (time.perf_counter() - started) * 1000

        emit(text)
        return {
            "content": text,
            "usage": {
                "tokens_in": len(text.split()),
                "tokens_out": len(text.split()),
            },
            "metadata": {
                "backend": "paradee",
                "adapter": self.name,
                "voice": self.voice,
                "speed": self.speed,
                "sample_rate": sample_rate,
                "audio_path": str(out_path),
                "latency_ms": round(latency_ms, 2),
            },
        }


if __name__ == "__main__":
    from ..protocol import main

    raise SystemExit(main())
