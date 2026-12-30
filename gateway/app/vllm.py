"""HTTP client for the two model servers.

Both model servers speak the OpenAI wire format, so one module covers them:

``chat_completion``
    ``POST /v1/chat/completions`` on the prompt enhancer. Qwen-Image-2.1's
    enhancer is a fine-tuned Qwen3.5-VL 9B that *thinks* before it answers, and
    on a CPU host that thinking block can take minutes. The request is therefore
    streamed: the read timeout then applies between chunks instead of to the
    whole generation, and a stalled server is still detected.

``generate_image``
    ``POST /v1/images/generations`` on the image server. The picture comes back
    as base64 in ``data[0].b64_json``; the chat-completions shape
    (``choices[0].message.content[0].image_url.url``) is accepted as well, so the
    same client works whichever route the deployed server exposes.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Mapping, Optional

import httpx

from .config import (
    IMAGE_ROUTE_PATHS,
    TURBO_IMAGE_MODEL,
    EnhancerSettings,
    ImageSettings,
    image_model_profile,
)
from .errors import not_configured, upstream_timeout, upstream_unavailable

log = logging.getLogger("imageint.vllm")


def _headers(token: str, *, json_body: bool = False) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if json_body:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
        # vLLM also honours the api-key header used by the other model servers
        # in this project, so both spellings work.
        headers["X-Auth-Token"] = token
    return headers


def _upstream_message(decoded: Any) -> str:
    """Pull the human-readable text out of an upstream error body.

    OpenAI-style errors carry ``error.message``; FastAPI answers validation
    failures (HTTP 422) with ``detail``, which is either a string or a list of
    ``{"loc", "msg"}`` entries. Without the latter a rejected request only ever
    surfaced as the bare status code.
    """

    if not isinstance(decoded, dict):
        return ""
    error = decoded.get("error")
    if isinstance(error, dict):
        message = str(error.get("message") or "")
        if message:
            return message
    elif error:
        return str(error)
    message = str(decoded.get("message") or "")
    if message:
        return message
    return _detail_text(decoded.get("detail"))


def _detail_text(detail: Any) -> str:
    """Flatten a FastAPI ``detail`` value into one line."""

    if isinstance(detail, str):
        return detail.strip()
    if not isinstance(detail, list):
        return ""
    parts: list[str] = []
    for entry in detail:
        if isinstance(entry, Mapping):
            location = ".".join(str(item) for item in entry.get("loc") or ())
            text = str(entry.get("msg") or "")
            parts.append(f"{location}: {text}" if location else text)
        elif isinstance(entry, str):
            parts.append(entry)
    return "; ".join(part for part in parts if part).strip()


#: Numeric ``progress`` fields the model servers may report, with the type they
#: are normalised to before they reach ``/v1/health``.
_PROGRESS_COUNTS = (
    "bytes_downloaded",
    "bytes_total",
    "files_downloaded",
    "files_total",
    "eta_seconds",
)

#: ``progress`` fields that are a rate in bytes per second; they are floats and
#: must survive as such, because the admin UI formats them as MB/s.
_PROGRESS_RATES = ("bytes_per_second",)


def _clean_progress(raw: Any) -> dict:
    """Validate and normalise a ``progress`` object from a model server.

    The model servers merge their engine status into ``/health``, so a download
    in flight appears there as ``progress``. Anything unexpected -- vLLM's plain
    ``{"status": "ok"}``, an empty body, an older server -- yields ``{}`` so the
    caller omits the key and the UI keeps its indeterminate bar.
    """

    if not isinstance(raw, dict) or not raw:
        return {}

    progress: dict[str, Any] = {"known": bool(raw.get("known"))}

    percent = raw.get("percent")
    if isinstance(percent, (int, float)) and not isinstance(percent, bool):
        progress["percent"] = round(min(100.0, max(0.0, float(percent))), 1)

    for key in _PROGRESS_COUNTS:
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            progress[key] = int(value)

    for key in _PROGRESS_RATES:
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            progress[key] = round(max(0.0, float(value)), 1)

    current = raw.get("current_file")
    if isinstance(current, str) and current:
        progress["current_file"] = current

    # Without a percentage or a byte count there is nothing to draw.
    if "percent" not in progress and "bytes_downloaded" not in progress:
        return {}
    return progress


def _health_json(response: httpx.Response) -> dict:
    """The decoded JSON object of a ``/health`` response, or ``{}``."""

    try:
        decoded = response.json()
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _health_progress(response: httpx.Response) -> dict:
    """The ``progress`` object of a ``/health`` response, or ``{}``."""

    return _clean_progress(_health_json(response).get("progress"))


def _health_message(response: httpx.Response) -> str:
    """The ``message`` of a ``/health`` body, or ``""``.

    A model server that failed to load its weights answers 500 and puts the
    reason in ``message``. Without it the operator only ever sees the status
    code and has to dig through the container log.
    """

    decoded = _health_json(response)
    for key in ("message", "detail"):
        value = decoded.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


async def health(url: str, token: str, model: str, *, timeout: float = 10.0) -> dict:
    """Probe one vLLM server through its ``/health`` endpoint.

    vLLM answers ``200`` once the engine is up and ``503`` while it is still
    building the model, which is exactly the distinction the loading contract
    needs. A closed port stays indistinguishable from a slow first start here;
    :mod:`app.health` turns that into the ``starting`` state.

    The body is read as well: ImageInt's own model servers report download
    progress there, which ``/v1/health`` forwards to the admin UI.
    """

    if not url:
        return {
            "ok": False,
            "loading": False,
            "configured": False,
            "message": "Keine Modell-URL konfiguriert.",
            "http": 0,
            "url": "",
            "model": model,
        }

    result = {"configured": True, "url": url, "model": model}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url + "/health", headers=_headers(token))
    except httpx.TimeoutException:
        return {
            **result,
            "ok": False,
            "loading": False,
            "http": 0,
            "message": "Modellserver antwortet nicht (Timeout).",
        }
    except httpx.HTTPError as exc:
        return {
            **result,
            "ok": False,
            "loading": False,
            "http": 0,
            "message": f"Modellserver nicht erreichbar: {exc}",
        }

    body = _health_json(response)
    progress = _clean_progress(body.get("progress"))

    # The image server reports its active model, available catalog and GPU
    # capability in its health body. The static settings model is only the
    # fallback for a server that does not (vLLM, an older image server).
    reported_model = body.get("model")
    if isinstance(reported_model, str) and reported_model.strip():
        result["model"] = reported_model.strip()
    available = body.get("available_models")
    if isinstance(available, list):
        result["available_models"] = [
            item.strip()
            for item in available
            if isinstance(item, str) and item.strip()
        ]
    cuda_gpu = body.get("cuda_gpu")
    if isinstance(cuda_gpu, bool):
        result["cuda_gpu"] = cuda_gpu
    cpu_offload = body.get("cpu_offload")
    if isinstance(cpu_offload, bool):
        result["cpu_offload"] = cpu_offload
    quant = body.get("quant")
    if isinstance(quant, str) and quant.strip():
        result["quant"] = quant.strip()
    gpu_name = body.get("gpu_name")
    if isinstance(gpu_name, str) and gpu_name.strip():
        result["gpu_name"] = gpu_name.strip()
    gpu_memory = body.get("gpu_memory_gb")
    if isinstance(gpu_memory, (int, float)) and not isinstance(gpu_memory, bool):
        result["gpu_memory_gb"] = float(gpu_memory)
    for key in ("device", "dtype", "engine"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()

    if response.status_code == 200:
        payload = {
            **result,
            "ok": True,
            "loading": False,
            "http": 200,
            "message": "Modellserver erreichbar.",
        }
        if progress:
            payload["progress"] = progress
        return payload

    if response.status_code == 503:
        payload = {
            **result,
            "ok": False,
            "loading": True,
            "http": 503,
            "message": "Modellserver lädt das Modell noch (HTTP 503).",
        }
        if progress:
            payload["progress"] = progress
        return payload

    message = f"Modellserver meldet HTTP {response.status_code}."
    detail = _health_message(response)
    if detail:
        message = f"{message} {detail}"
    payload = {
        **result,
        "ok": False,
        "loading": False,
        "http": response.status_code,
        "message": message,
    }
    if progress:
        payload["progress"] = progress
    return payload


async def select_model(
    settings: ImageSettings,
    model: str,
    *,
    timeout: float = 60.0,
) -> dict:
    """Ask the image server to switch to another catalog checkpoint.

    The image server unloads the current pipeline and loads the new weights in
    the background, answering 200 when ready and 202 while loading. The gateway
    only needs to know that the switch was accepted; readiness is reported by
    the regular health probe.
    """

    if not settings.configured:
        raise not_configured("Es ist kein Modellserver für die Bilderzeugung konfiguriert.")

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                settings.url + "/v1/models/select",
                json={"model": model},
                headers=_headers(settings.token, json_body=True),
            )
    except httpx.TimeoutException:
        raise upstream_timeout(
            "image_timeout",
            f"Der Modellwechsel auf {model} hat nach {timeout:.0f} s nicht geantwortet.",
        )
    except httpx.HTTPError as exc:
        raise upstream_unavailable("image_unavailable", f"Bildserver nicht erreichbar: {exc}")

    try:
        decoded = response.json()
    except ValueError:
        decoded = None

    if response.status_code not in (200, 202) or not isinstance(decoded, dict):
        raise upstream_unavailable(
            "image_error",
            _upstream_message(decoded) or f"Modellwechsel fehlgeschlagen (HTTP {response.status_code})",
        )

    return {
        "ok": True,
        "http": response.status_code,
        "model": str(decoded.get("model") or model),
        "state": str(decoded.get("state") or ""),
        "ready": bool(decoded.get("ready")),
        "loading": bool(decoded.get("loading")),
        "message": str(decoded.get("message") or ""),
    }


async def warmup(url: str, token: str, *, timeout: float = 10.0) -> bool:
    """Ask a lazy model server to start loading, and do not wait for it.

    Both model servers implement this route. It matters for exactly one
    deployment each: ``IMAGEINT_IMAGE_PRELOAD=false`` or
    ``IMAGEINT_PE_PRELOAD=false`` leaves the container in ``idle`` answering
    ``503`` until a request arrives, so a gateway that refuses to send one
    before it sees ``200`` would deadlock with it. The gateway calls this as a
    side effect of the readiness probe, which breaks the circle
    without changing what any client sees.

    Best effort by design: a model server that does not implement the route
    (vLLM, an older image server) answers 404, and that is not an error worth
    reporting. Returns whether the request reached the server at all.
    """

    if not url:
        return False

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url + "/v1/warmup", headers=_headers(token))
    except httpx.HTTPError as exc:
        log.debug("Warm-up an %s fehlgeschlagen: %s", url, exc)
        return False

    if response.status_code >= 400:
        log.debug("Warm-up an %s: HTTP %s", url, response.status_code)
    return True


async def chat_completion(
    settings: EnhancerSettings,
    payload: Mapping[str, Any],
    *,
    timeout: Optional[int] = None,
) -> dict:
    """Run one streamed chat completion against the prompt enhancer.

    Returns ``{"ok", "text", "reasoning", "model", "latency_ms", "usage"}`` and
    raises :class:`~app.errors.ImageIntError` on a transport or upstream error.
    """

    if not settings.configured:
        raise not_configured("Es ist kein Modellserver für den Prompt-Enhancer konfiguriert.")

    body = dict(payload)
    body["stream"] = True
    effective_timeout = timeout or settings.timeout

    text: list[str] = []
    reasoning: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = ""
    error_message = ""
    model = str(body.get("model") or settings.model)

    started_at = time.monotonic()
    try:
        # A generous read timeout: on CPU the thinking block alone can run for
        # minutes, and with streaming the timer only covers the gap between two
        # chunks rather than the whole generation.
        async with httpx.AsyncClient(timeout=effective_timeout) as client:
            async with client.stream(
                "POST",
                settings.url + "/v1/chat/completions",
                json=body,
                headers=_headers(settings.token, json_body=True),
            ) as response:
                if response.status_code != 200:
                    raw = await response.aread()
                    raise upstream_unavailable(
                        "enhancer_error",
                        _error_text(raw) or f"Modell-Fehler (HTTP {response.status_code})",
                    )

                async for line in response.aiter_lines():
                    chunk = _sse_data(line)
                    if chunk is None:
                        continue
                    if chunk == "[DONE]":
                        break
                    try:
                        decoded = json.loads(chunk)
                    except ValueError:
                        continue
                    if not isinstance(decoded, dict):
                        continue
                    if isinstance(decoded.get("usage"), dict):
                        usage = decoded["usage"]
                    if decoded.get("model"):
                        model = str(decoded["model"])
                    for choice in decoded.get("choices") or []:
                        if not isinstance(choice, Mapping):
                            continue
                        reason = choice.get("finish_reason")
                        if isinstance(reason, str) and reason:
                            finish_reason = reason
                        delta = choice.get("delta") or choice.get("message") or {}
                        if not isinstance(delta, dict):
                            continue
                        # A failed generation carries its reason in the last
                        # delta; the HTTP status is 200 long before the engine
                        # can fail, so this is the only place it can be seen.
                        error = delta.get("error")
                        if isinstance(error, Mapping):
                            message = error.get("message")
                            if isinstance(message, str) and message:
                                error_message = message
                        # `--reasoning-parser qwen3` splits the thinking block
                        # into its own field; without it the text arrives inline
                        # and enhancer.split_thinking recovers it.
                        for key in ("reasoning_content", "reasoning"):
                            part = delta.get(key)
                            if isinstance(part, str) and part:
                                reasoning.append(part)
                        part = delta.get("content")
                        if isinstance(part, str) and part:
                            text.append(part)
                        elif isinstance(part, list):
                            for piece in part:
                                if isinstance(piece, Mapping) and piece.get("type") == "text":
                                    text.append(str(piece.get("text") or ""))
    except httpx.TimeoutException:
        raise upstream_timeout(
            "enhancer_timeout",
            f"Der Prompt-Enhancer hat nach {effective_timeout} s nicht geantwortet.",
        )
    except httpx.HTTPError as exc:
        raise upstream_unavailable("enhancer_unavailable", f"Prompt-Enhancer nicht erreichbar: {exc}")

    latency_ms = int(round((time.monotonic() - started_at) * 1000))
    return {
        "ok": True,
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "finish_reason": finish_reason,
        "error": error_message,
        "model": model,
        "latency_ms": latency_ms,
        "usage": {
            "prompt": int(usage.get("prompt_tokens") or 0),
            "completion": int(usage.get("completion_tokens") or 0),
            "total": int(usage.get("total_tokens") or 0),
        },
    }


def _error_text(raw: bytes) -> str:
    try:
        decoded = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return ""
    return _upstream_message(decoded)


def _sse_data(line: str) -> Optional[str]:
    """Return the payload of one SSE ``data:`` line, or ``None`` for filler."""

    if not line:
        return None
    if line.startswith("data:"):
        return line[5:].strip()
    # Some deployments answer without the SSE framing when streaming is refused.
    stripped = line.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    return None


def _default_steps(settings: ImageSettings, model: str) -> int:
    """Denoising steps to use when the request does not override them.

    Turbo carries its own 8-step schedule and is always sent with 8; the base
    model keeps ``IMAGEINT_IMAGE_STEPS`` (an explicit operator override wins).
    """

    profile = image_model_profile(model, settings.model)
    profile_steps = int(profile.get("steps") or settings.steps)
    if model == TURBO_IMAGE_MODEL:
        return profile_steps
    if model == settings.model:
        return settings.steps
    return profile_steps


def build_image_payload(
    settings: ImageSettings,
    prompt: str,
    width: int,
    height: int,
    *,
    model: Optional[str] = None,
    negative_prompt: str = "",
    steps: Optional[int] = None,
    seed: Optional[int] = None,
) -> dict:
    """Assemble the image-server request body for the configured route."""

    effective_model = (model or settings.model).strip() or settings.model
    effective_steps = (
        _default_steps(settings, effective_model) if steps is None else int(steps)
    )
    effective_negative = (negative_prompt or settings.negative_prompt).strip()

    if settings.route == "chat":
        # The Omni example drives image generation through the chat route, with
        # the image parameters in `extra_body`.
        extra: dict[str, Any] = {
            "height": int(height),
            "width": int(width),
            "num_inference_steps": effective_steps,
            "true_cfg_scale": settings.true_cfg_scale,
        }
        if effective_negative:
            extra["negative_prompt"] = effective_negative
        if seed is not None:
            extra["seed"] = int(seed)
        return {
            "model": effective_model,
            "messages": [{"role": "user", "content": prompt}],
            "extra_body": extra,
        }

    payload: dict[str, Any] = {
        "model": effective_model,
        "prompt": prompt,
        # The dedicated Images API takes the canvas as `size`; `width`/`height`
        # belong to the chat-completions route and are ignored here.
        "size": f"{width}x{height}",
        "n": 1,
        "num_inference_steps": effective_steps,
        "true_cfg_scale": settings.true_cfg_scale,
    }
    if effective_negative:
        payload["negative_prompt"] = effective_negative
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


async def generate_image(
    settings: ImageSettings,
    payload: Mapping[str, Any],
    *,
    timeout: Optional[int] = None,
) -> dict:
    """Render one image and return it as bytes.

    Returns ``{"ok", "image", "content_type", "width", "height", "model",
    "latency_ms", "seed", "raw_meta"}``.
    """

    if not settings.configured:
        raise not_configured("Es ist kein Modellserver für die Bilderzeugung konfiguriert.")

    effective_timeout = timeout or settings.timeout
    body = dict(payload)
    body["stream"] = False
    path = IMAGE_ROUTE_PATHS.get(settings.route, IMAGE_ROUTE_PATHS["images"])

    started_at = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=effective_timeout) as client:
            response = await client.post(
                settings.url + path,
                json=body,
                headers=_headers(settings.token, json_body=True),
            )
    except httpx.TimeoutException:
        raise upstream_timeout(
            "image_timeout",
            f"Die Bilderzeugung hat nach {effective_timeout} s nicht geantwortet.",
        )
    except httpx.HTTPError as exc:
        raise upstream_unavailable("image_unavailable", f"Bildserver nicht erreichbar: {exc}")

    latency_ms = int(round((time.monotonic() - started_at) * 1000))

    try:
        decoded = response.json()
    except ValueError:
        decoded = None

    if response.status_code != 200 or not isinstance(decoded, dict):
        raise upstream_unavailable(
            "image_error",
            _upstream_message(decoded) or f"Bild-Fehler (HTTP {response.status_code})",
        )

    image, content_type = _extract_image(decoded)
    if image is None:
        raise upstream_unavailable(
            "image_empty",
            "Der Bildserver hat geantwortet, aber kein Bild geliefert.",
        )

    meta = _extract_meta(decoded)
    return {
        "ok": True,
        "image": image,
        "content_type": content_type,
        "width": int(meta.get("width") or 0),
        "height": int(meta.get("height") or 0),
        "model": str(meta.get("model") or payload.get("model") or settings.model),
        "seed": meta.get("seed"),
        "latency_ms": latency_ms,
        "raw_meta": meta,
    }


def _extract_image(decoded: Mapping[str, Any]) -> tuple[Optional[bytes], str]:
    """Find the picture in either response shape and decode it to bytes."""

    for entry in decoded.get("data") or []:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("b64_json"):
            try:
                return base64.b64decode(str(entry["b64_json"])), "image/png"
            except (ValueError, TypeError):
                continue
        url = str(entry.get("url") or "")
        if url.startswith("data:"):
            return _decode_data_uri(url)

    # Chat-completions shape, used by the "chat" compatibility route.
    for choice in decoded.get("choices") or []:
        if not isinstance(choice, Mapping):
            continue
        message = choice.get("message") or {}
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            image_url = part.get("image_url") or {}
            url = str(image_url.get("url") or "") if isinstance(image_url, Mapping) else ""
            if url.startswith("data:"):
                return _decode_data_uri(url)

    return None, ""


def _decode_data_uri(uri: str) -> tuple[Optional[bytes], str]:
    header, _, payload = uri.partition(",")
    if not payload:
        return None, ""
    content_type = "image/png"
    if header.startswith("data:") and ";" in header:
        content_type = header[5:].split(";", 1)[0] or content_type
    try:
        return base64.b64decode(payload), content_type
    except (ValueError, TypeError):
        return None, ""


def _extract_meta(decoded: Mapping[str, Any]) -> dict:
    """Dimensions, model and seed as far as the response reports them."""

    for entry in decoded.get("data") or []:
        if isinstance(entry, Mapping):
            return {
                "width": entry.get("width"),
                "height": entry.get("height"),
                "model": entry.get("model"),
                "seed": entry.get("seed"),
            }
    return {
        "model": decoded.get("model"),
        "seed": decoded.get("seed"),
    }
