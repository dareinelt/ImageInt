"""The rendering backends behind ``/v1/images/generations``.

Two engines implement one small interface:

``DiffusersEngine``
    Runs Qwen-Image-2.1 through ``QwenImage21Pipeline`` from diffusers, with the
    text encoder and the tokenizer coming from transformers. This is the CPU
    path the service is built around, and the same code runs on a CUDA device.

``StubEngine``
    Draws a deterministic placeholder. It exists so the HTTP contract, the
    gateway integration and the documentation can be exercised on a machine
    that cannot hold 33 GB of weights; it is never a production backend.

Both are single-flight on purpose: one diffusion pipeline saturates an 8-core
CPU, and the pipeline object is not safe to call from two threads at once.
"""

from __future__ import annotations

import gc
import io
import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .config import TURBO_MODEL, Settings, available_models
from .progress import DownloadProgress

log = logging.getLogger("imageint.image.engine")


class EngineError(RuntimeError):
    """Raised when the engine cannot load or cannot render."""


def _cuda_device_info(settings: Settings) -> dict:
    """Name and total VRAM of the CUDA device, when one is in use."""

    if not settings.cuda_gpu:
        return {}
    try:
        import torch

        props = torch.cuda.get_device_properties(0)
        memory = getattr(props, "total_memory", 0) or 0
        info = {"gpu_name": str(getattr(props, "name", "") or "")}
        if memory:
            info["gpu_memory_gb"] = round(float(memory) / (1024**3), 1)
        return info
    except Exception:  # noqa: BLE001 - informational only
        return {}


@dataclass(frozen=True)
class RenderRequest:
    """One normalised render job."""

    prompt: str
    width: int
    height: int
    steps: int
    true_cfg_scale: float
    negative_prompt: str = ""
    seed: Optional[int] = None

    def as_meta(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "true_cfg_scale": self.true_cfg_scale,
        }


class BaseEngine:
    """Loading state, locking and status reporting shared by both engines."""

    #: Value of the ``engine`` field in every response.
    name = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        #: Currently selected model. Starts at the configured checkpoint and
        #: changes when the admin selects another catalog model.
        self.model = settings.model
        self._load_lock = threading.Lock()
        self._render_lock = threading.Lock()
        # idle -> loading -> ready | error. Read without the lock from the
        # health endpoint; a plain attribute read is atomic enough here.
        self._state = "idle"
        self._error = ""
        self._load_seconds = 0.0
        self._loaded_at = 0.0
        self._thread: Optional[threading.Thread] = None
        self._progress: Optional[DownloadProgress] = self._make_progress()

    def _make_progress(self) -> Optional[DownloadProgress]:
        """The download tracker for this engine, or ``None`` when it downloads nothing."""

        return None

    def _unload(self) -> None:
        """Release model-specific state before loading another checkpoint."""

    # -- lifecycle --------------------------------------------------------- #

    def start(self) -> None:
        """Begin loading in the background so ``/health`` can report progress."""

        if not self.settings.preload:
            log.info("[image] preload disabled, loading on first request")
            return
        self._thread = threading.Thread(
            target=self.ensure_loaded, name="imageint-image-load", daemon=True
        )
        self._thread.start()

    def wait_ready(self, timeout: Optional[float] = None) -> bool:
        """Block until the engine is ready or the timeout expires."""

        if self._thread is None:
            return self._state == "ready"
        self._thread.join(timeout)
        return self._state == "ready"

    def ensure_loaded(self) -> None:
        """Load the weights once, no matter how many callers ask for it."""

        if self._state == "ready":
            return
        with self._load_lock:
            if self._state == "ready":
                return
            self._load_current()

    def _load_current(self) -> None:
        """Run the actual load for ``self.model``; caller holds ``_load_lock``."""

        self._state = "loading"
        self._error = ""
        started = time.monotonic()
        log.info("[image] loading %s on %s", self.model, self.settings.device)
        if self._progress is not None:
            self._progress.start()
        try:
            self._load()
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            if self._progress is not None:
                self._progress.stop()
            self._state = "error"
            self._error = f"{type(exc).__name__}: {exc}"
            log.exception("[image] loading %s failed", self.model)
            return
        if self._progress is not None:
            self._progress.finish()
        self._load_seconds = time.monotonic() - started
        self._loaded_at = time.time()
        self._state = "ready"
        log.info("[image] %s ready after %.1f s", self.model, self._load_seconds)

    def select_model(self, model: str) -> dict:
        """Switch to another catalog model.

        The switch runs in a background thread: the image server only ever
        holds one checkpoint in memory, so a selection unloads the current
        pipeline and loads the new weights. ``/health`` answers 503 with the
        new model id and download progress while that happens.
        """

        model = (model or "").strip()
        if not model:
            raise EngineError("Es wurde kein Modellname übergeben.")
        if model == self.model and self._state in ("ready", "loading"):
            return self.status()

        self.model = model
        self._state = "loading"
        self._error = ""
        snapshot = self.status()
        thread = threading.Thread(
            target=self._switch_to,
            args=(model,),
            name="imageint-image-switch",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return snapshot

    def _switch_to(self, model: str) -> None:
        with self._load_lock:
            if model != self.model:
                # A newer selection superseded this one while it was queued.
                return
            with self._render_lock:
                if model != self.model:
                    return
                self._unload()
                self._progress = self._make_progress()
                self._load_current()

    # -- rendering --------------------------------------------------------- #

    def generate(self, request: RenderRequest) -> tuple[bytes, dict]:
        """Render one picture and return ``(png_bytes, meta)``."""

        if self._state == "loading":
            raise EngineError("Das Bildmodell wird noch geladen.")
        self.ensure_loaded()
        if self._state != "ready":
            raise EngineError(self._error or "Das Bildmodell ist nicht geladen.")
        with self._render_lock:
            return self._render(request)

    def _load(self) -> None:
        raise NotImplementedError

    def _render(self, request: RenderRequest) -> tuple[bytes, dict]:
        raise NotImplementedError

    def close(self) -> None:
        """Release whatever the engine holds. Called on application shutdown."""

        if self._progress is not None:
            self._progress.stop()
        self._state = "idle"
        self._error = ""

    # -- reporting --------------------------------------------------------- #

    def status(self) -> dict:
        status = {
            "engine": self.name,
            "model": self.model,
            "available_models": list(
                available_models(
                    self.settings.model,
                    self.settings.cuda_gpu,
                    self.settings.allow_cpu_turbo,
                )
            ),
            "cuda_gpu": self.settings.cuda_gpu,
            "cpu_offload": self.settings.use_cpu_offload,
            "device": self.settings.device,
            "dtype": self.settings.dtype,
            "quant": self.settings.quant_for(self.model),
            "gpu_utilization": self.settings.gpu_utilization,
            "state": self._state,
            "loaded": self._state == "ready",
            "loading": self._state in ("idle", "loading"),
            "error": self._error,
            "load_seconds": round(self._load_seconds, 1),
            "loaded_at": self._loaded_at,
        }
        status.update(_cuda_device_info(self.settings))
        progress = self._progress.snapshot() if self._progress is not None else {}
        if progress:
            status["progress"] = progress
        return status

    # -- helpers ----------------------------------------------------------- #

    def _pick_seed(self, requested: Optional[int]) -> int:
        if requested is not None:
            return int(requested) % (2**31)
        return random.SystemRandom().randrange(0, 2**31)


class DiffusersEngine(BaseEngine):
    """Qwen-Image-2.1 (or Turbo) through diffusers + transformers."""

    name = "diffusers"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._pipe = None

    def _make_progress(self) -> Optional[DownloadProgress]:
        return DownloadProgress(
            self.model,
            cache_dir=self.settings.cache_dir,
            revision=self.settings.revision,
        )

    def _torch(self):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - container always has it
            raise EngineError(
                "torch ist nicht installiert; dieser Server braucht torch, "
                "diffusers und transformers."
            ) from exc
        return torch

    def _load(self) -> None:
        if self.model == TURBO_MODEL and not self.settings.turbo_available:
            raise EngineError(
                "Qwen-Image-2.1-Turbo wird nur mit erkannter CUDA-GPU bereitgestellt. "
                "Auf diesem Host fehlt eine nutzbare CUDA-GPU "
                "(IMAGEINT_IMAGE_TURBO_ALLOW_CPU=true aktiviert den CPU-Testbetrieb)."
            )
        torch = self._torch()
        try:
            import diffusers
        except ImportError as exc:  # pragma: no cover - container always has it
            raise EngineError("diffusers ist nicht installiert.") from exc

        pipeline_cls = getattr(diffusers, "QwenImage21Pipeline", None)
        if pipeline_cls is None:
            raise EngineError(
                "Diese diffusers-Version kennt QwenImage21Pipeline nicht. "
                "Qwen-Image-2.1 und Qwen-Image-2.1-Turbo brauchen diffusers>=0.42.0."
            )

        if self.settings.cpu_threads:
            torch.set_num_threads(self.settings.cpu_threads)

        if self.settings.device == "cuda":
            self._limit_device_memory(torch)

        dtype = getattr(torch, self.settings.dtype, None)
        if dtype is None:
            raise EngineError(f"Unbekannter dtype: {self.settings.dtype}")

        kwargs: dict = {"torch_dtype": dtype}
        if self.settings.revision:
            kwargs["revision"] = self.settings.revision
        if self.settings.cache_dir:
            kwargs["cache_dir"] = self.settings.cache_dir

        quant_config = self._quantization_config(diffusers)
        if quant_config is not None:
            kwargs["quantization_config"] = quant_config

        self._pipe = pipeline_cls.from_pretrained(self.model, **kwargs)
        if self.settings.device == "cuda" and self.settings.use_cpu_offload:
            # The Turbo profile is dimensioned for 8 GB VRAM. Model CPU
            # offloading keeps only the currently executing component (DiT or
            # text encoder, both Q4) on the GPU and parks the others in system
            # RAM, so the whole pipeline never has to fit into VRAM at once.
            enable_offload = getattr(self._pipe, "enable_model_cpu_offload", None)
            if not callable(enable_offload):
                raise EngineError(
                    "CPU-Offloading ist mit dieser diffusers-Pipeline nicht möglich; "
                    "IMAGEINT_IMAGE_CPU_OFFLOAD=off würde den 8-GB-VRAM-Betrieb verlassen."
                )
            enable_offload()
            log.info("[image] CPU-Offloading automatisch aktiviert (VRAM-Budget 8 GB).")
        else:
            self._pipe.to(self.settings.device)
        # The progress bar writes to stderr and the gateway never reads it.
        self._pipe.set_progress_bar_config(disable=True)

    def _unload(self) -> None:
        # bf16 weights are tens of gigabytes; dropping the reference is the
        # fastest way to hand the memory back before another model is loaded.
        self._pipe = None
        gc.collect()
        if self.settings.device == "cuda":
            try:
                torch = self._torch()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - best effort on the GPU path
                pass

    def close(self) -> None:
        self._unload()
        super().close()

    def _limit_device_memory(self, torch) -> None:
        """Cap the VRAM this process may allocate.

        ``IMAGEINT_IMAGE_GPU_UTILIZATION`` (filled from
        ``IMAGEINT_MODEL_GPU_UTILIZATION`` in the compose files) is the knob for
        a GPU that is shared with another service. It has to be applied before
        the weights are allocated, otherwise it only limits later allocations,
        so it runs first in :meth:`_load`.
        """

        fraction = self.settings.gpu_utilization
        if fraction <= 0:
            return
        if not torch.cuda.is_available():
            log.warning(
                "[image] GPU-Auslastung %.2f konfiguriert, aber CUDA ist nicht "
                "verfügbar; die Grenze bleibt wirkungslos.",
                fraction,
            )
            return
        device = torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        log.info("[image] VRAM-Grenze: %.0f %% von Gerät %d.", fraction * 100, device)

    def _quantization_config(self, diffusers):
        """Translate the model's quantisation into a pipeline quantization config.

        diffusers>=0.42.0 rejects a bare backend config here -- it wants a
        ``PipelineQuantizationConfig`` that maps a component name to a config --
        so ``int8``/``int4`` used to fail the whole load with a ``ValueError``.
        The transformer is a diffusers model and the text encoder is a
        transformers model, and each side has its own ``QuantoConfig`` flavour.

        The Turbo checkpoint is served as Q4 (``int4``) for both the DiT and the
        text encoder; the VAE and scheduler are left in bf16.
        """

        quant = self.settings.quant_for(self.model)
        if quant == "none":
            return None
        try:
            from diffusers.quantizers import PipelineQuantizationConfig
            from diffusers.quantizers.quantization_config import QuantoConfig
            from transformers.utils.quantization_config import (
                QuantoConfig as TransformersQuantoConfig,
            )
        except ImportError as exc:
            raise EngineError(
                f"Quantisierung {quant} braucht diffusers>=0.42.0, transformers "
                "und optimum-quanto (pip install optimum-quanto)."
            ) from exc

        # Only the two components that dominate the footprint are quantised;
        # the VAE is 1.4 GB and int8/int4 weights visibly hurt its output.
        return PipelineQuantizationConfig(
            quant_mapping={
                "transformer": QuantoConfig(weights_dtype=quant),
                "text_encoder": TransformersQuantoConfig(weights=quant),
            }
        )

    def _render(self, request: RenderRequest) -> tuple[bytes, dict]:
        torch = self._torch()
        seed = self._pick_seed(request.seed)
        generator_device = "cuda" if self.settings.device == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)

        kwargs: dict = {
            "prompt": request.prompt,
            "width": request.width,
            "height": request.height,
            "num_inference_steps": request.steps,
            "true_cfg_scale": request.true_cfg_scale,
            "generator": generator,
            "use_kv_cache": self.settings.use_kv_cache,
        }
        # The pipeline ignores a negative prompt while guidance is off, so it is
        # only passed when it can actually change the result.
        negative = (request.negative_prompt or self.settings.negative_prompt).strip()
        if negative and request.true_cfg_scale > 1.0:
            kwargs["negative_prompt"] = negative

        started = time.monotonic()
        # no_grad, not inference_mode: optimum-quanto's QuantizedLinearFunction
        # calls .t() on quantized weights, which raises "Cannot set
        # version_counter for inference tensor" under inference_mode.
        with torch.no_grad():
            result = self._pipe(**kwargs)
        latency_ms = int(round((time.monotonic() - started) * 1000))

        images = getattr(result, "images", None) or []
        if not images:
            raise EngineError("Die Pipeline hat kein Bild zurückgegeben.")

        buffer = io.BytesIO()
        images[0].save(buffer, format="PNG")
        return buffer.getvalue(), {"seed": seed, "latency_ms": latency_ms}


class StubEngine(BaseEngine):
    """Deterministic placeholder renderer for tests and documentation."""

    name = "stub"

    def _load(self) -> None:
        # Imported here so a production container without Pillow still starts.
        try:
            import PIL  # noqa: F401
        except ImportError as exc:  # pragma: no cover - Pillow ships with diffusers
            raise EngineError("Pillow ist nicht installiert.") from exc

    def _render(self, request: RenderRequest) -> tuple[bytes, dict]:
        from PIL import Image, ImageDraw

        seed = self._pick_seed(request.seed)
        rng = random.Random(seed)

        if self.settings.stub_delay:
            time.sleep(self.settings.stub_delay)

        started = time.monotonic()
        top = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        bottom = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        image = Image.new("RGB", (request.width, request.height))
        draw = ImageDraw.Draw(image)

        height = max(1, request.height)
        for y in range(height):
            blend = y / height
            colour = tuple(
                int(top[i] + (bottom[i] - top[i]) * blend) for i in range(3)
            )
            draw.line([(0, y), (request.width, y)], fill=colour)

        # A few blocks so the placeholder is visibly a rendering and not a
        # broken image; the prompt decides the layout.
        for _ in range(12):
            x0 = rng.randrange(request.width)
            y0 = rng.randrange(height)
            size = rng.randrange(40, max(41, request.width // 6))
            draw.rectangle(
                [x0, y0, x0 + size, y0 + size],
                outline=(255, 255, 255),
                width=max(2, request.width // 512),
            )

        label = f"ImageInt stub {request.width}x{request.height} seed {seed}"
        draw.text((16, 16), label, fill=(255, 255, 255))
        draw.text((16, 40), request.prompt[:120], fill=(255, 255, 255))

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        latency_ms = int(round((time.monotonic() - started) * 1000))
        return buffer.getvalue(), {"seed": seed, "latency_ms": latency_ms}


def build_engine(settings: Settings) -> BaseEngine:
    """Instantiate the engine named by ``IMAGEINT_IMAGE_ENGINE``."""

    if settings.engine == "stub":
        return StubEngine(settings)
    return DiffusersEngine(settings)
