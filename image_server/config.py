"""Configuration of the image server.

Like the gateway, the server is configured entirely through the environment, so
one ``.env`` file describes a whole deployment. The names are the same ones the
gateway reports under ``GET /v1/config``; where a value has to be identical on
both sides (``IMAGEINT_IMAGE_MODEL``, ``IMAGEINT_IMAGE_QUANT``) it is read from
the same variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: The base checkpoint. Qwen-Image-2.1 is a unified text-to-image / image-editing
#: model whose visual component is a 7B DiT; the pipeline that drives it is
#: ``QwenImage21Pipeline``.
DEFAULT_MODEL = "Qwen/Qwen-Image-2.1"

#: The accelerated checkpoint: same architecture and pipeline, but it ships an
#: 8-step sampling schedule with the weights. It is served in Q4 (int4) for both
#: the DiT and the text encoder so the variant fits the 32 GB reference host.
TURBO_MODEL = "Qwen/Qwen-Image-2.1-Turbo"

#: Selectable image models. ``quant`` is the model's own default; the base
#: checkpoint follows ``IMAGEINT_IMAGE_QUANT`` while Turbo defaults to Q4.
MODEL_PROFILES: dict[str, dict] = {
    DEFAULT_MODEL: {
        "label": "Qwen-Image-2.1",
        "description": (
            "Das dokumentierte Basismodell mit 40 Denoising-Schritten. "
            "Die Quantisierung folgt IMAGEINT_IMAGE_QUANT."
        ),
        "steps": 40,
        "quant": None,
    },
    TURBO_MODEL: {
        "label": "Qwen-Image-2.1-Turbo",
        "description": (
            "Beschleunigter Checkpoint mit gespeichertem 8-Schritt-Zeitplan. "
            "DiT und Text-Encoder laufen standardmäßig in Q4 (int4); verfügbar "
            "mit erkannter CUDA-GPU (oder ausdrücklichem CPU-Testmodus)."
        ),
        "steps": 8,
        "quant": "int4",
    },
}


def detect_cuda_gpu() -> bool:
    """Whether torch sees a CUDA GPU in this container.

    The CPU build ships torch without CUDA libraries, so this is ``False``
    there even on a machine with a GPU. The CUDA build returns ``True`` once
    the NVIDIA runtime is handed to the container.
    """

    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - no torch/CUDA means no CUDA GPU
        return False


def available_models(
    configured: str = "",
    cuda_gpu: bool = False,
    allow_cpu_turbo: bool = False,
) -> tuple[str, ...]:
    """Ids a deployment may select.

    The base checkpoint is always available. The Turbo checkpoint is only
    offered on a host with a detected CUDA GPU, unless an operator explicitly
    opted into the CPU test mode via ``IMAGEINT_IMAGE_TURBO_ALLOW_CPU``. A
    custom ``configured`` model is appended so an operator's checkpoint stays
    selectable.
    """

    ids = [DEFAULT_MODEL]
    if cuda_gpu or allow_cpu_turbo:
        ids.append(TURBO_MODEL)
    configured = (configured or "").strip()
    if configured and configured not in ids and configured != TURBO_MODEL:
        ids.append(configured)
    return tuple(ids)


def model_profile(model: str) -> dict:
    """Metadata of one model, with safe fallbacks for custom checkpoints."""

    profile = MODEL_PROFILES.get(model)
    if profile:
        return {"id": model, **profile}
    return {
        "id": model,
        "label": model.rsplit("/", 1)[-1] or model,
        "description": "",
        "steps": None,
        "quant": None,
    }

#: Weight formats. bfloat16 is what the Qwen-Image-2.1 model card documents and
#: therefore the default. float32 is the escape hatch for a CPU without bf16
#: support; it doubles the resident size to roughly 66 GB and is not the
#: reference configuration. float16 is accepted because diffusers offers it, but
#: is a poor fit for a CPU denoiser.
DTYPES = ("bfloat16", "float32", "float16")

#: Devices the pipeline can be placed on. ``cpu`` is the requirement of this
#: service, ``cuda`` is the prepared NVIDIA path, ``mps`` exists so the server
#: can be run natively on an Apple Silicon development machine.
DEVICES = ("cpu", "cuda", "mps")

#: Quantisation of the denoiser. ``none`` keeps the dtype above and is the
#: required production setting; ``int8`` and ``int4`` are the small-footprint
#: modes for a test machine, applied through optimum-quanto, which is the
#: quantisation backend that works on a CPU.
QUANTS = ("none", "int8", "int4")

#: CUDA CPU-offloading. ``auto`` keeps the deployment within the 8 GB VRAM
#: baseline by offloading pipeline components to system RAM while they are not
#: executing; ``on``/``off`` force the behaviour.
CPU_OFFLOAD_MODES = ("auto", "on", "off")

#: Rendering backends. ``diffusers`` runs the real checkpoint. ``stub`` renders a
#: deterministic placeholder and exists so the API, the gateway and the
#: documentation can be exercised without a 33 GB download.
ENGINES = ("diffusers", "stub")

#: Largest canvas in pixels. The default is the largest of the seven aspect
#: ratios the model card documents (2400x1792); 16:9 (2752x1536) fits under it.
DEFAULT_MAX_PIXELS = 4300800

#: Upper length of an accepted prompt, in characters. The image server receives
#: the *rewritten* prompt from the Qwen-Image-2.1 prompt enhancer, not the short
#: user brief: the checkpoint's system prompt asks for 400-500 words (roughly
#: 3,000-4,000 characters) and explicitly allows dense frames to run longer.
#: The old 4,000-character guard was sized for the user prompt and rejected the
#: enhancer's own output with "Der Prompt ist länger als 4000 Zeichen.".
#:
#: The text encoder shares a ~9,216-token joint sequence with the image latents
#: (roughly 4,100-4,200 tokens at a 2K canvas), leaving room for about 4,800
#: English tokens -- around 19,500 characters. 16,000 characters stay safely
#: below that while covering even very detailed rewritten prompts.
DEFAULT_MAX_PROMPT_CHARS = 16000

#: Side length every width and height is snapped to. The largest common divisor
#: of the seven aspect ratios the model card documents is 32 (2400 and 1696 are
#: 75 and 53 times 32), so a multiple of 32 is the coarsest grid that leaves
#: every documented canvas untouched. It also covers the 16x16 patch grid of
#: the DiT and the 8x8 one of the VAE.
MULTIPLE = 32

#: Smallest and largest accepted side, in pixels.
MIN_SIDE = 256
MAX_SIDE = 8192


def _text(name: str, default: str = "") -> str:
    return (os.environ.get(name) or "").strip() or default


def _number(name: str, default: int, low: int, high: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return max(low, min(high, value))


def _decimal(name: str, default: float, low: float, high: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


def _flag(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off", "nein")


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = (os.environ.get(name) or "").strip().lower()
    return value if value in allowed else default


def _sizes() -> tuple[tuple[int, int], ...]:
    """The aspect ratios the model card documents, as (width, height) pairs."""

    return (
        (2048, 2048),
        (2400, 1792),
        (1792, 2400),
        (2528, 1696),
        (1696, 2528),
        (2752, 1536),
        (1536, 2752),
    )


DOCUMENTED_SIZES = _sizes()


@dataclass(frozen=True)
class Settings:
    """Everything the server reads from the environment."""

    model: str = DEFAULT_MODEL
    #: Optional commit, tag or branch of the checkpoint repository.
    revision: str = ""
    dtype: str = "bfloat16"
    device: str = "cpu"
    #: Whether a CUDA GPU was detected and the server is placed on it. The
    #: Turbo checkpoint is only offered when this is true, or when an operator
    #: explicitly enables the CPU test mode below.
    cuda_gpu: bool = False
    #: Explicit opt-in for the CPU test mode (``IMAGEINT_IMAGE_TURBO_ALLOW_CPU``).
    #: Defaults to false so production CPU hosts keep Turbo hidden.
    allow_cpu_turbo: bool = False
    quant: str = "none"
    #: Quantisation of the Turbo checkpoint. Q4 (``int4``) is the documented
    #: deployment of that variant and applies to the DiT and the text encoder;
    #: VAE and scheduler stay in bf16.
    turbo_quant: str = "int4"
    #: CUDA CPU-offloading mode: auto | on | off. Auto enables it whenever the
    #: server uses a detected CUDA GPU, because the profile targets 8 GB VRAM.
    cpu_offload: str = "auto"
    engine: str = "diffusers"
    #: Shared secret. When set, every request except ``/health`` must carry it as
    #: ``X-Auth-Token`` or ``Authorization: Bearer``.
    token: str = ""
    host: str = "0.0.0.0"
    port: int = 8000
    #: Load the weights during startup instead of on the first request. Keeping
    #: this true is what makes the gateway's loading contract meaningful: the
    #: process is up, ``/health`` answers 503, and the model becomes available
    #: minutes later without a request ever timing out on a cold cache.
    preload: bool = True
    #: Torch intra-op threads. 0 leaves torch's own default, which is one thread
    #: per core -- the right value on the 8-core reference machine.
    cpu_threads: int = 0
    #: Denoising steps and guidance. The model card documents 40 steps and
    #: sampling *without* guidance, hence the true-CFG default of 1.0.
    steps: int = 40
    true_cfg_scale: float = 1.0
    #: Negative prompt applied when a request carries none. The Qwen-Image-2.1
    #: enhancer only produces a positive prompt, so this is normally empty.
    negative_prompt: str = ""
    #: Largest canvas in pixels; a larger request is rejected rather than
    #: silently scaled, because the gateway already applies its own budget.
    max_pixels: int = DEFAULT_MAX_PIXELS
    #: Prefix KV cache of the DiT. Saves a lot of work on a CPU host and is on by
    #: default in the pipeline as well.
    use_kv_cache: bool = True
    #: Upper length of an accepted prompt, in characters. Covers the long
    #: rewritten prompt of the enhancer, not just the user's brief.
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS
    #: CUDA only: share of the device memory the process may allocate. ``0``
    #: leaves torch's default (all of it). Set through
    #: ``IMAGEINT_IMAGE_GPU_UTILIZATION``, which the compose files fill from
    #: ``IMAGEINT_MODEL_GPU_UTILIZATION``.
    gpu_utilization: float = 0.0
    #: Artificial delay of the stub engine, in seconds, so a slow render can be
    #: demonstrated without a model.
    stub_delay: float = 0.0
    #: Path of the model cache. ``HF_HOME`` is the usual way to set this; the
    #: variable exists so the container can be pointed at a mounted volume.
    cache_dir: str = ""

    @property
    def auth_required(self) -> bool:
        return self.token != ""

    @property
    def torch_dtype(self) -> str:
        """The dtype actually handed to ``from_pretrained``."""

        return self.dtype

    @property
    def turbo_available(self) -> bool:
        return self.cuda_gpu or self.allow_cpu_turbo

    @property
    def use_cpu_offload(self) -> bool:
        """Whether the CUDA pipeline should offload components to system RAM.

        ``auto`` is the default and targets the 8 GB VRAM baseline: on a
        detected CUDA GPU the components are offloaded automatically so DiT,
        text encoder and VAE never have to fit into VRAM at once.
        """

        if self.cpu_offload == "off":
            return False
        if self.device != "cuda":
            return False
        if self.cpu_offload == "on":
            return True
        return self.cuda_gpu

    def quant_for(self, model: str) -> str:
        """Effective quantisation of one model.

        The Turbo checkpoint is served as Q4: its DiT and its text encoder are
        both quantised to ``int4`` regardless of the global bf16/int8 setting.
        """

        if model == TURBO_MODEL:
            return self.turbo_quant
        return self.quant

    def steps_for(self, model: str) -> int:
        """Default denoising steps of one model.

        The configured model keeps the global ``IMAGEINT_IMAGE_STEPS`` override;
        any other catalog model uses the steps its model card documents (8 for
        Turbo, 40 for the base checkpoint).
        """

        if model == TURBO_MODEL:
            return 8
        if model == self.model:
            return self.steps
        profile = MODEL_PROFILES.get(model) or {}
        steps = profile.get("steps")
        return int(steps) if steps else self.steps


def load_settings() -> Settings:
    """Build a :class:`Settings` from the current environment."""

    model = _text("IMAGEINT_IMAGE_MODEL", DEFAULT_MODEL)
    default_steps = int((MODEL_PROFILES.get(model) or {}).get("steps") or 40)
    device = _choice("IMAGEINT_IMAGE_DEVICE", "cpu", DEVICES)
    return Settings(
        model=model,
        revision=_text("IMAGEINT_IMAGE_REVISION", ""),
        dtype=_choice("IMAGEINT_IMAGE_DTYPE", "bfloat16", DTYPES),
        device=device,
        cuda_gpu=device == "cuda" and detect_cuda_gpu(),
        allow_cpu_turbo=_flag("IMAGEINT_IMAGE_TURBO_ALLOW_CPU", False),
        quant=_choice("IMAGEINT_IMAGE_QUANT", "none", QUANTS),
        turbo_quant=_choice("IMAGEINT_IMAGE_TURBO_QUANT", "int4", QUANTS),
        cpu_offload=_choice("IMAGEINT_IMAGE_CPU_OFFLOAD", "auto", CPU_OFFLOAD_MODES),
        engine=_choice("IMAGEINT_IMAGE_ENGINE", "diffusers", ENGINES),
        token=_text("IMAGEINT_IMAGE_TOKEN", ""),
        host=_text("IMAGEINT_IMAGE_HOST", "0.0.0.0"),
        port=_number("IMAGEINT_IMAGE_PORT", 8000, 1, 65535),
        preload=_flag("IMAGEINT_IMAGE_PRELOAD", True),
        cpu_threads=_number("IMAGEINT_IMAGE_CPU_THREADS", 0, 0, 1024),
        steps=_number("IMAGEINT_IMAGE_STEPS", default_steps, 1, 200),
        true_cfg_scale=_decimal("IMAGEINT_IMAGE_TRUE_CFG_SCALE", 1.0, 0.0, 20.0),
        negative_prompt=_text("IMAGEINT_IMAGE_NEGATIVE_PROMPT", ""),
        max_pixels=_number(
            "IMAGEINT_IMAGE_MAX_PIXELS", DEFAULT_MAX_PIXELS, MIN_SIDE * MIN_SIDE, 10**9
        ),
        use_kv_cache=_flag("IMAGEINT_IMAGE_KV_CACHE", True),
        max_prompt_chars=_number(
            "IMAGEINT_IMAGE_MAX_PROMPT_CHARS", DEFAULT_MAX_PROMPT_CHARS, 1, 100000
        ),
        gpu_utilization=_decimal("IMAGEINT_IMAGE_GPU_UTILIZATION", 0.0, 0.0, 1.0),
        stub_delay=_decimal("IMAGEINT_IMAGE_STUB_DELAY", 0.0, 0.0, 3600.0),
        cache_dir=_text("IMAGEINT_IMAGE_CACHE_DIR", ""),
    )


def snap(value: int) -> int:
    """Round a side length to the patch grid the DiT and the VAE expect.

    The grid is 32, which is the largest common divisor of the documented
    aspect ratios -- so every canvas from the model card survives this
    unchanged and only off-grid requests are moved.
    """

    snapped = int(round(value / MULTIPLE)) * MULTIPLE
    return max(MIN_SIDE, min(MAX_SIDE, snapped))
