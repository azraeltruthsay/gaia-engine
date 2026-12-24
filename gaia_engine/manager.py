"""
GAIA Engine Manager — Zero-GPU subprocess isolation.

Starts as a pure Python HTTP server with ZERO GPU footprint.
No torch, no transformers, no CUDA context.

Model loading spawns a worker subprocess that owns the CUDA context
and runs the real GAIAEngine + EngineHandler on an internal port.

Model unloading kills the subprocess — all GPU memory freed, guaranteed.

Architecture:
    ┌─────────────────────────────────────┐
    │  EngineManager (this file, no CUDA) │
    │  - Public port (8092/7777/8080)     │
    │  - Proxies requests to worker       │
    │  - Spawns/kills worker subprocess   │
    ├─────────────────────────────────────┤
    │  Worker Subprocess (owns CUDA)      │
    │  - GAIAEngine + EngineHandler       │
    │  - Internal port (127.0.0.1:N)      │
    │  - Killed on unload = zero VRAM     │
    └─────────────────────────────────────┘
"""

import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

from socketserver import ThreadingMixIn
from urllib.request import Request, urlopen
from urllib.error import URLError

from gaia_engine import service_guard as _guard

# sy0s: how long a direct /model/swap or /model/unload waits for in-flight
# inference before killing the worker anyway.
DRAIN_TIMEOUT_S = float(os.environ.get("GAIA_DRAIN_TIMEOUT_S", "30"))
# flor: a stream with no token for this long has stalled (2026-12-13: a game
# took the GPU's memory, WSL moved Prime's to system RAM, and one request sat
# 18.5 min before its first token while every other caller queued behind it).
# The first token gets longer: a long prompt on the CPU takes minutes to read.
STREAM_FIRST_TOKEN_STALL_S = float(os.environ.get("GAIA_STREAM_FIRST_TOKEN_STALL_S", "300"))
STREAM_TOKEN_STALL_S = float(os.environ.get("GAIA_STREAM_TOKEN_STALL_S", "120"))

logger = logging.getLogger("GAIA.EngineManager")

def _apply_stop(text: str, stop, include: bool) -> str:
    """Cut `text` at the earliest `stop` string (str or list; OpenAI/vLLM
    semantics, kept only with `include`). For backends that can't stop on
    strings (gaia_cpp). Mirrors core._cut_at_stop — this module stays
    stdlib-only, so it can't import core (torch)."""
    stops = [stop] if isinstance(stop, str) else [s for s in (stop or []) if isinstance(s, str) and s]
    hits = [(text.find(s), s) for s in stops if s and text.find(s) >= 0]
    if not hits:
        return text
    i, s = min(hits)
    return text[:i + (len(s) if include else 0)]


# Requests that should NOT be proxied but handled by the manager directly
_MANAGER_PATHS = {"/model/load", "/model/unload", "/model/swap", "/health", "/status", "/model/info",
                  "/adapter/load", "/adapter/unload", "/adapter/list", "/adapter/set",
                  "/inference/drain", "/inference/resume", "/inference/cancel",
                  "/inference/abort", "/model/migrate"}


def _hide_cuda(environ) -> None:
    """Mask CUDA in `environ` (a mutable mapping), remembering the true prior value.

    Empty string counts as ABSENT: masking twice must never enshrine the
    mask itself as the "original". (GAIA_Project-3tch: repeated CPU/GGUF
    loads across gear cycles saved ORIGINAL_CUDA_VISIBLE_DEVICES="" and
    every later cuda spawn faithfully "restored" blindness — NF4 fell
    back to a bf16 CPU grind.)
    """
    prior = environ.get("CUDA_VISIBLE_DEVICES", "")
    if prior and "ORIGINAL_CUDA_VISIBLE_DEVICES" not in environ:
        environ["ORIGINAL_CUDA_VISIBLE_DEVICES"] = prior
    environ["CUDA_VISIBLE_DEVICES"] = ""


def _expose_cuda(environ) -> None:
    """Undo _hide_cuda in `environ`: restore a real prior value, else unset.

    An empty ORIGINAL_CUDA_VISIBLE_DEVICES is treated as absent — restoring
    "" would be restoring blindness.
    """
    original = environ.get("ORIGINAL_CUDA_VISIBLE_DEVICES", "")
    if original:
        environ["CUDA_VISIBLE_DEVICES"] = original
    else:
        environ.pop("CUDA_VISIBLE_DEVICES", None)


def _find_free_port() -> int:
    """Find an available ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_health(port: int, timeout: int = 180) -> bool:
    """Poll the worker's /health endpoint until the model is actually loaded.

    The worker's HTTP server starts before weights are loaded, so a bare
    200-check returns too early.  We check two response formats:

    - GAIA Engine (Python): ``{"model_loaded": true, ...}``
    - llama-server (GGUF):  ``{"status": "ok"}``

    llama-server doesn't expose a ``model_loaded`` field — it returns
    ``{"status": "ok"}`` only after weights are loaded and slots are
    initialized, so ``status == "ok"`` is sufficient for GGUF workers.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            req = Request(f"http://127.0.0.1:{port}/health")
            with urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode())
                    # GAIA Engine Python worker: explicit model_loaded field
                    if body.get("model_loaded"):
                        return True
                    # llama-server (GGUF): status=ok means ready to serve
                    if body.get("status") == "ok" and "model_loaded" not in body:
                        return True
                    # HTTP server up but model still loading — keep polling
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _cpp_vram_mb(cpp) -> int:
    """GPU memory the gaia_cpp backend allocated, measured at load (frlp).
    The gearbox budgets gears from this; 0 (the old answer) made it count
    Core's GGUF as an outside tenant and refuse the listening gear."""
    try:
        return int(cpp._backend.vram_mb())
    except Exception:
        return 0


def _repetition_penalty(req: dict) -> float:
    """The repetition penalty a request gets, worked out as the torch worker
    does (core.py /v1/chat/completions): an explicit repetition_penalty, else
    1 + 0.1 x frequency_penalty, else 1.1. Applied by gaia_cpp too since frlp,
    so the GGUF path samples like the torch path."""
    rp = req.get("repetition_penalty")
    if rp is not None:
        return float(rp)
    fp = req.get("frequency_penalty", 0.0)
    return 1.0 + max(0.0, float(fp)) * 0.1 if fp else 1.1


class EngineManager:
    """Zero-GPU engine manager with subprocess isolation."""

    def __init__(self, port: int, host: str = "0.0.0.0", max_concurrent: int = 1,
                 event_callback=None):
        self.port = port
        self.host = host
        self.worker_process = None
        self.worker_port = None
        self.model_path = None
        self.device = None
        self.backend = None  # 'engine' or 'gguf'
        # Set once this process has masked its OWN CUDA (_hide_cuda(os.environ)
        # for a CPU GGUF load). torch caches device visibility, so from then on
        # a local torch.cuda.is_available() is False no matter what the GPU is
        # doing -- the local probe can no longer judge a cuda worker (8xr4.13).
        self._own_cuda_masked = False
        self.event_callback = event_callback
        self._lock = threading.Lock()
        self._respawn_lock = threading.Lock()
        # uxfh: one load or swap at a time. Two interleaved swaps let a
        # timed-out one stop the worker the newer one had started. Reentrant:
        # swap_worker calls start_worker under it.
        self._op_lock = threading.RLock()
        # uxfh: what a load in progress is loading ({model_path, device, since}),
        # so /health says "loading" instead of "standby" and the orchestrator
        # doesn't reconcile with a swap of its own mid-load. Read without
        # _lock: an in-process gaia_cpp load holds _lock until it finishes.
        self._loading = None
        self._prompt_format = "house"
        self._last_respawn = 0.0
        # Inference queue: limits concurrent requests to the worker.
        # Additional requests block until a slot opens. Prevents overwhelming
        # the model with rapid-fire Discord messages.
        self._inference_semaphore = threading.Semaphore(max_concurrent)
        # Drain state: graceful inference shutdown for model transitions
        self._draining = False
        self._drain_event = threading.Event()
        self._drain_event.set()  # Not draining initially
        self._active_inference_count = 0
        self._streams: dict = {}  # flor: live streams' progress, by id
        self._stream_ids = 0
        self._worker_stdout_thread = None
        self._worker_stderr_thread = None
        # gaia_cpp in-process backend (set when backend='cpp')
        self._cpp_backend = None
        # Adapter name -> directory, from every /adapter/load whichever backend
        # served it. Clients cache "already loaded" and only send /adapter/set
        # after that, so after a gear shift swaps the backend the new one must
        # be able to load the adapter by name itself.
        self._adapter_paths: dict = {}
        self._adapter_scales: dict = {}   # adapter file -> scale it was loaded at (995m.3)

    def start_worker(self, model_path: str, device: str = "cuda",
                     compile_mode: str = "reduce-overhead",
                     quantize: str = "", prompt_format: str = "house") -> dict:
        """Load a model (see _start_worker), one operation at a time, with
        /health reporting the load while it runs (uxfh)."""
        with self._op_lock:
            self._loading = {"model_path": model_path, "device": device, "since": time.time()}
            try:
                return self._start_worker(model_path, device, compile_mode, quantize, prompt_format)
            finally:
                self._loading = None

    def _start_worker(self, model_path: str, device: str = "cuda",
                      compile_mode: str = "reduce-overhead",
                      quantize: str = "", prompt_format: str = "house") -> dict:
        """Spawn a worker subprocess with the GAIA Engine.

        If model_path ends in .gguf, spawns llama-server instead of the
        Python engine. This provides fast CPU inference for GGUF models
        with the same OpenAI-compatible API.
        """
        self._prompt_format = prompt_format  # kept for respawns (cancel, wedged GPU)
        with self._lock:
            if self.worker_process is not None:
                return {"ok": False, "error": "model already loaded — unload first or use /model/swap"}
            # sy0s: a new worker has nothing in flight. A drain left set (a
            # timeout nobody resumed) would 503 every request after reload.
            if self._draining:
                logger.info("Clearing a stale drain before starting %s", model_path)
            self._draining = False
            self._drain_event.set()

            internal_port = _find_free_port()
            is_gguf = model_path.lower().endswith('.gguf')

            if is_gguf:
                # GGUF: try gaia_cpp in-process backend first (hidden states + speed)
                # Falls back to llama-server subprocess if unavailable.
                from gaia_engine.config import GGUF_CTX_SIZE, GGUF_CTX_SIZE_GPU, GGUF_THREADS, GGUF_THREADS_BATCH, ENGINE_TIER, GGUF_GPU_LAYERS
                # 999 = all layers; Gemma 4 GGUF needs (num_layers - 1) on CUDA
                # to avoid a final-layer CUDA abort — see config.GGUF_GPU_LAYERS.
                n_gpu_layers = GGUF_GPU_LAYERS if device == "cuda" else 0
                ctx_size = GGUF_CTX_SIZE_GPU if (n_gpu_layers > 0 and GGUF_CTX_SIZE_GPU > 0) else GGUF_CTX_SIZE
                threads = GGUF_THREADS
                tier = ENGINE_TIER

                # gaia_cpp runs in this process, and CUDA initialises once per
                # process: masking it here for a CPU load blinded every later GPU
                # load (booted parked, "gear 1" Core ran on the CPU, 2026-11-11).
                # gaia_cpp keeps a CPU load off the GPU itself; the llama-server
                # fallback below still gets a masked env of its own.
                if n_gpu_layers > 0:
                    _expose_cuda(os.environ)

                try:
                    from gaia_engine.cpp import is_available, GaiaCppBackendAdapter
                    if is_available():
                        # A GPU load runs in a child process, so its release
                        # frees the CUDA context too (8xr4.28.7). CPU loads
                        # stay here: they never touch CUDA.
                        from gaia_engine.cpp.process import CppProcessBackend, process_enabled
                        cls = (CppProcessBackend if n_gpu_layers > 0 and process_enabled()
                               else GaiaCppBackendAdapter)
                        cpp = cls(
                            model_path=model_path,
                            n_gpu_layers=n_gpu_layers,
                            n_ctx=ctx_size,
                            n_threads=threads,
                            tier=tier,
                            prompt_format=prompt_format,
                            n_threads_batch=GGUF_THREADS_BATCH,
                        )
                        # gqqd: pick up where this model left off
                        try:
                            restored = cpp.restore_continuity()
                            if restored.get("ok"):
                                logger.info("Continuity restored: %d tokens from %s",
                                            restored["tokens"], restored["path"])
                        except Exception as e:
                            logger.warning("Continuity restore failed: %s", e)
                        self._cpp_backend = cpp
                        self.worker_port = None
                        self.model_path = model_path
                        self.device = device
                        self.backend = 'cpp'
                        logger.info("GGUF loaded via gaia_cpp (%s, gpu_layers=%d): %s",
                                    "child process" if cls is CppProcessBackend else "in-process",
                                    n_gpu_layers, model_path)
                        return {"ok": True, "model": model_path, "backend": "cpp", "model_loaded": True}
                except Exception as e:
                    logger.warning("gaia_cpp unavailable (%s) — falling back to llama-server", e)
                    self._cpp_backend = None

                # Fallback: llama-server subprocess
                cmd = [
                    "llama-server",
                    "--model", model_path,
                    "--host", "127.0.0.1",
                    "--port", str(internal_port),
                    "--n-gpu-layers", str(n_gpu_layers),
                    "--ctx-size", str(ctx_size),
                    "--threads", str(threads),
                    "--chat-template", "chatml",
                ]
                logger.info("GGUF mode: llama-server with %d GPU layers, ctx=%d, threads=%d",
                            n_gpu_layers, ctx_size, threads)
            else:
                # Safetensors/HF: use GAIA Engine Python worker
                cmd = [
                    sys.executable, "-m", "gaia_engine",
                    "--model", model_path,
                    "--port", str(internal_port),
                    "--device", device,
                    "--compile", compile_mode,
                    "--host", "127.0.0.1",
                    "--prompt-format", prompt_format if prompt_format in ("house", "stock") else "house",
                ]

            env = os.environ.copy()
            if device == "cuda":
                _expose_cuda(env)
            else:
                _hide_cuda(env)
                # 7lih: CPU safetensors path never capped BLAS/torch intra-op
                # threading -- a single generation call would spin up threads
                # across every host core (no CORE_CPU_THREADS enforcement
                # existed here at all; the GGUF branch above reads a
                # differently-named GGUF_THREADS instead), starving the
                # container's own uvicorn accept loop badly enough that even
                # /health became unreachable and gaia-doctor SIGKILLed the
                # container mid-inference. CORE_CPU_THREADS is already set
                # in docker-compose (candidate: 8) for exactly this purpose;
                # it was just never wired to anything for this backend.
                cpu_threads = os.environ.get("CORE_CPU_THREADS", "8")
                env["OMP_NUM_THREADS"] = cpu_threads
                env["MKL_NUM_THREADS"] = cpu_threads

            # Pass quantize config via env if needed (avoids CLI arg complexity)
            if quantize:
                env["GAIA_ENGINE_QUANTIZE"] = quantize

            logger.info("Spawning worker: port=%d device=%s model=%s", internal_port, device, model_path)
            self.worker_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            proc = self.worker_process  # uxfh: the worker THIS call owns

            # Stream worker stdout/stderr to our logger
            self._worker_stdout_thread = threading.Thread(
                target=self._stream_output, args=(self.worker_process.stdout, "worker.stdout"),
                daemon=True)
            self._worker_stderr_thread = threading.Thread(
                target=self._stream_output, args=(self.worker_process.stderr, "worker.stderr"),
                daemon=True)
            self._worker_stdout_thread.start()
            self._worker_stderr_thread.start()

        # Wait for health OUTSIDE the lock so we don't block unload
        logger.info("Waiting for worker health on port %d...", internal_port)
        if _wait_for_health(internal_port, timeout=180):
            with self._lock:
                # Check our worker didn't die, or get replaced, while we waited
                if self.worker_process is proc and proc.poll() is None:
                    self.worker_port = internal_port
                    self.model_path = model_path
                    self.device = device
                    self.backend = 'gguf' if is_gguf else 'engine'
                    logger.info("Worker healthy on port %d (backend=%s)", internal_port, self.backend)
                    return {"ok": True, "model": model_path, "worker_port": internal_port, "model_loaded": True}
                else:
                    return {"ok": False, "error": "worker process died during startup"}
        else:
            # Worker failed to start — clean up OUR worker only. uxfh: this
            # used to kill whatever was current, which by then was the worker
            # a newer swap had started.
            logger.error("Worker PID %d failed to become healthy within timeout", proc.pid)
            with self._lock:
                if self.worker_process is proc:
                    self._kill_worker_process()
                    self._cleanup_worker_state()
                    return {"ok": False, "error": "worker failed to start within 180s"}
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            return {"ok": False, "error": "worker failed to start within 180s (superseded)"}

    def stop_worker(self) -> dict:
        """Kill the worker subprocess (or release cpp backend) — frees ALL GPU/RAM.

        Not under _op_lock: an unload may cut into a load (to free the GPU for
        a gear shift). The load owns its worker and sees it was stopped."""
        with self._lock:
            # Handle gaia_cpp in-process backend
            if self._cpp_backend is not None:
                old_model = self.model_path
                logger.info("Releasing gaia_cpp backend for %s", old_model)
                # gqqd: what she was holding survives the release. Not while a
                # generation runs (yj81.1): the save waits for it, and a gear
                # shift waited 79 s on a background audit for a KV that
                # carried no content. A running generation finishes on the
                # released backend; a GPU child's exit ends it.
                try:
                    busy = getattr(self._cpp_backend, "generating", None)
                    if busy is not None and busy():
                        # Stop it rather than let it run on a released model.
                        abort = getattr(self._cpp_backend, "abort", None)
                        if abort is not None and abort():
                            deadline = time.time() + 5.0
                            while busy() and time.time() < deadline:
                                time.sleep(0.05)
                    if busy is not None and busy():
                        logger.info("Continuity not saved: a generation is still running")
                    else:
                        saved = self._cpp_backend.save_continuity()
                        if saved.get("ok"):
                            logger.info("Continuity saved: %d tokens -> %s", saved["tokens"], saved["path"])
                except Exception as e:
                    logger.warning("Continuity save failed: %s", e)
                close = getattr(self._cpp_backend, "close", None)
                if close is not None:  # a GPU child: its exit frees the CUDA context
                    try:
                        close()
                    except Exception as e:
                        logger.warning("gaia_cpp child close failed: %s", e)
                try:
                    del self._cpp_backend
                except Exception:
                    pass
                self._cleanup_worker_state()
                return {"ok": True, "message": "model unloaded (cpp)", "old_model": old_model}

            if self.worker_process is None:
                return {"ok": True, "message": "already unloaded"}

            old_model = self.model_path
            # Log the caller for debugging silent unloads
            import traceback
            caller = "".join(traceback.format_stack()[-4:-1]).strip()
            logger.warning("Worker stop requested for %s — caller:\n%s", old_model, caller)

            # ── Controlled KV prefix save BEFORE kill ──
            # The worker has the KV tensors in memory. Save them to disk
            # now, while inference is stopped, for instant restoration next boot.
            if self.worker_port is not None:
                try:
                    from urllib.request import Request, urlopen
                    req = Request(
                        f"http://127.0.0.1:{self.worker_port}/cache/persist",
                        data=b'{}',
                        headers={"Content-Type": "application/json",
                                 **_guard.auth_headers("POST", "/cache/persist")},
                    )
                    with urlopen(req, timeout=30) as resp:
                        result = json.loads(resp.read())
                        if result.get("ok"):
                            logger.info("KV prefix persisted before unload: %s", result)
                        else:
                            logger.debug("KV prefix persist skipped: %s", result)
                except Exception as e:
                    logger.debug("KV prefix persist before unload failed: %s", e)

            self._kill_worker_process()
            logger.info("Worker killed — model %s unloaded, GPU memory freed", old_model)

            try:
                if self.event_callback:
                    self.event_callback("engine", f"Model unloaded: {old_model}",
                                        source="engine_manager", details={"caller": caller[:200]})
            except Exception:
                pass
            return {"ok": True, "message": "model unloaded", "old_model": old_model}

    def drain(self, timeout_s: float = 30.0) -> dict:
        """Stop accepting new inference, wait for in-flight requests to complete.

        The orchestrator calls this before model unload/swap to ensure no
        request is cut mid-generation. Returns when all active inference
        completes or timeout expires.
        """
        with self._lock:
            if self._draining:
                return {"ok": True, "message": "already draining",
                        "active": self._active_inference_count}
            self._draining = True
            self._drain_event.clear()
            active = self._active_inference_count

        if active == 0:
            self._drain_event.set()
            return {"ok": True, "message": "drained (no active requests)", "active": 0}

        logger.info("Draining: waiting for %d active inference request(s)...", active)
        drained = self._drain_event.wait(timeout=timeout_s)
        with self._lock:
            remaining = self._active_inference_count
        if drained:
            logger.info("Drain complete — all requests finished")
        else:
            logger.warning("Drain timeout after %.0fs — %d request(s) still active",
                           timeout_s, remaining)
        return {"ok": drained,
                "message": "drained" if drained else f"timeout ({remaining} active)",
                "active": remaining}

    def resume(self) -> dict:
        """Resume accepting inference requests after drain."""
        with self._lock:
            was_draining = self._draining
            self._draining = False
            self._drain_event.set()
        if was_draining:
            logger.info("Inference resumed")
        return {"ok": True, "was_draining": was_draining}

    def migrate_device(self, target_device: str) -> dict:
        """Migrate model between GPU and CPU without killing the worker.

        This is the fast path for FOCUSING transitions: instead of
        unloading and reloading (~95s), migrate the NF4 weights
        between CPU RAM and GPU VRAM (~5s).

        Only works with the Python GAIA Engine backend (safetensors).
        GGUF/cpp backends don't support migration.
        """
        if self.backend not in ("engine", None):
            return {"ok": False, "error": f"migration not supported for backend '{self.backend}'"}

        with self._lock:
            if self.worker_process is None or self.worker_port is None:
                return {"ok": False, "error": "no active worker"}
            port = self.worker_port

        # Normalize: worker expects /device/gpu or /device/cpu
        target = "gpu" if target_device in ("gpu", "cuda") else "cpu"

        try:
            endpoint = f"http://127.0.0.1:{port}/device/{target}"
            req = Request(endpoint, method="POST", data=b"",
                          headers={"Content-Type": "application/json",
                                   **_guard.auth_headers("POST", f"/device/{target}")})
            with urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read())

            if result.get("ok"):
                self.device = "cuda" if target == "gpu" else "cpu"
                logger.info("Model migrated to %s in %.1fs (vram=%sMB)",
                            target, result.get("elapsed_s", 0), result.get("vram_mb", 0))
            return result
        except Exception as e:
            logger.warning("Migration to %s failed: %s", target, e)
            return {"ok": False, "error": str(e)}

    def respawn_wedged_worker(self, detail: str = "") -> bool:
        """Restart a worker whose CUDA context is wedged (pqpo, 2026-11-06).

        A device-side assert can't be cleared in-process; until now the
        worker kept answering 500 until someone restarted the container. A
        fresh process gets a fresh context, and the same model is loaded
        again. At most once a minute, in the background."""
        import time as _time
        with self._lock:
            model, device = self.model_path, self.device
        if not model or not self._respawn_lock.acquire(blocking=False):
            return False
        if _time.time() - self._last_respawn < 60:
            self._respawn_lock.release()
            return False
        self._last_respawn = _time.time()
        logger.error("Worker CUDA context wedged (%s): restarting it with %s", detail[:200], model)

        def _run():
            try:
                self._draining = False
                self._drain_event.set()
                self._active_inference_count = 0
                self.stop_worker()
                result = self.start_worker(model, device or "cuda", prompt_format=self._prompt_format)
                logger.info("Wedged worker replaced: %s", {k: result.get(k) for k in ("ok", "error") if k in result})
            except Exception:
                logger.exception("Respawning the wedged worker failed")
            finally:
                self._respawn_lock.release()

        threading.Thread(target=_run, name="respawn-wedged-worker", daemon=True).start()
        return True

    def abort_inference(self, session_id: str = "") -> dict:
        """yj81.1: stop the generations serving `session_id` (every one in
        flight when none is given) without unloading the model (gaia_cpp).
        Each ends with what it has; queued requests fail."""
        backend = self._cpp_backend
        abort = getattr(backend, "abort", None) if backend is not None else None
        if abort is None:
            return {"ok": False, "error": "abort needs the gaia_cpp backend (use /inference/cancel)"}
        try:
            stopped = bool(abort(session_id) if session_id else abort())
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "aborted": stopped,
                "message": "generation aborted" if stopped else "nothing was generating"}

    def cancel_inference(self, respawn: bool = True) -> dict:
        """Cancel active generation by killing and optionally respawning the worker.

        Enables "stop generating" and "answer now" from UI.
        With respawn=True (default), the model is reloaded after kill.
        With respawn=False, the model is fully unloaded.
        """
        with self._lock:
            if self.worker_process is None and self._cpp_backend is None:
                return {"ok": False, "error": "no active worker"}
            model = self.model_path
            device = self.device

        logger.info("Cancelling inference (respawn=%s)", respawn)
        # Drain state cleanup — we're force-killing anyway
        self._draining = False
        self._drain_event.set()
        self._active_inference_count = 0

        self.stop_worker()

        if respawn and model:
            result = self.start_worker(model, device or "cuda", prompt_format=self._prompt_format)
            result["cancelled"] = True
            return result
        return {"ok": True, "cancelled": True, "respawned": False}

    def _begin_drain(self) -> bool:
        """Drain before a direct unload/swap (sy0s). Returns True when this
        call started the drain — and so must resume — False when a caller
        (the orchestrator's drain → unload → load → resume) already holds it."""
        with self._lock:
            if self._draining:
                return False
        self.drain(DRAIN_TIMEOUT_S)
        return True

    def stop_worker_drained(self) -> dict:
        """stop_worker after in-flight inference finishes (bounded wait)."""
        owner = self._begin_drain()
        try:
            return self.stop_worker()
        finally:
            if owner:
                self.resume()

    def swap_worker(self, model_path: str, device: str = "cuda",
                    compile_mode: str = "reduce-overhead",
                    quantize: str = "", prompt_format: str = "house") -> dict:
        """Swap models: drain, kill old worker, spawn new one. The drain stops
        a direct /model/swap from cutting a live generation (sy0s)."""
        with self._op_lock:  # uxfh: a second swap waits for this one
            old_model = self.model_path
            owner = self._begin_drain()
            try:
                self.stop_worker()
                result = self.start_worker(model_path, device, compile_mode, quantize, prompt_format)
            finally:
                if owner:
                    self.resume()
        if result.get("ok"):
            result["old_model"] = old_model
        return result

    def proxy_to_worker(self, method: str, path: str, headers: dict,
                        body: bytes = b"", direct: bool = False) -> tuple:
        """Forward a request to the worker. Returns (status, headers_dict, body_bytes).

        Inference requests (/v1/chat/completions) are serialized through a
        semaphore to prevent overwhelming the model with concurrent requests.
        """
        # gaia_cpp in-process backend: handle directly without HTTP
        with self._lock:
            cpp = self._cpp_backend

        if path == "/adapter/load" and method == "POST" and body:
            self._remember_adapter(body)

        if cpp is not None:
            return self._proxy_cpp(method, path, body, cpp)

        if path == "/adapter/set" and method == "POST" and body and not direct:
            return self._set_adapter_on_worker(headers, body)

        with self._lock:
            port = self.worker_port
            if port is None:
                return (503, {"Content-Type": "application/json"},
                        json.dumps({"error": "no model loaded — engine is in standby"}).encode())

        # Queue inference requests — only one at a time
        is_inference = "/v1/chat/completions" in path
        if is_inference:
            # Reject new inference while draining (clutch engaged)
            if self._draining:
                return (503, {"Content-Type": "application/json"},
                        json.dumps({"error": "engine draining", "retry_after_ms": 500}).encode())
            refusal = self.stall_refusal()
            if refusal:
                return (refusal[0], {"Content-Type": "application/json"}, json.dumps(refusal[1]).encode())
            acquired = self._inference_semaphore.acquire(timeout=120)
            if not acquired:
                return (429, {"Content-Type": "application/json"},
                        json.dumps({"error": "inference queue full — try again shortly"}).encode())
            with self._lock:
                self._active_inference_count += 1
            self._worker_adapter_for(body)

        url = f"http://127.0.0.1:{port}{path}"

        # Retry loop: on proxy failure, verify worker health and retry once
        max_attempts = 2
        last_error = None
        try:
            for attempt in range(max_attempts):
                try:
                    req = Request(url, data=body if body else None, method=method)
                    for k, v in headers.items():
                        if k.lower() not in ("host", "connection", "transfer-encoding",
                                             _guard.AUTH_HEADER.lower()):
                            req.add_header(k, v)
                    # The caller was checked here; the worker gets this
                    # process's own signature (a queued request's would be stale).
                    for k, v in _guard.auth_headers(method, path).items():
                        req.add_header(k, v)

                    with urlopen(req, timeout=300) as resp:
                        resp_body = resp.read()
                        resp_headers = {k: v for k, v in resp.getheaders()}
                        return (resp.status, resp_headers, resp_body)
                except URLError as e:
                    last_error = e
                    # The worker answered 503 GPU-DEAD: a GPU fault (pqpo)
                    # wedged it. Replace it rather than serve errors forever.
                    if getattr(e, "code", None) == 503:
                        try:
                            err_body = e.read() or b""
                        except Exception:
                            err_body = b""
                        if b"GAIA-ENGINE-GPU-DEAD" in err_body:
                            self.respawn_wedged_worker(err_body.decode("utf-8", "replace")[:200])
                            return (503, {"Content-Type": "application/json"}, err_body)
                    # Worker might have crashed
                    if self.worker_process and self.worker_process.poll() is not None:
                        exit_code = self.worker_process.returncode
                        logger.error("Worker process died (exit code %d)", exit_code)
                        with self._lock:
                            self._cleanup_worker_state()
                        return (503, {"Content-Type": "application/json"},
                                json.dumps({"error": "worker process crashed"}).encode())

                    # Worker alive but proxy failed — check health before retry
                    if attempt < max_attempts - 1:
                        logger.warning("Proxy failed (attempt %d/%d): %s — retrying",
                                       attempt + 1, max_attempts, e)
                        if _wait_for_health(port, timeout=10):
                            import time as _time
                            _time.sleep(0.5)
                            continue
                        else:
                            break

                except Exception as e:
                    last_error = e
                    break

            return (502, {"Content-Type": "application/json"},
                    json.dumps({"error": f"worker proxy error: {last_error}"}).encode())
        finally:
            if is_inference:
                self._inference_semaphore.release()
                with self._lock:
                    self._active_inference_count -= 1
                    if self._draining and self._active_inference_count == 0:
                        self._drain_event.set()

    def health_response(self) -> dict:
        """Build health response based on worker state, augmented with a
        CUDA health check (GAIA_Project-t0f2).

        A stale CUDA driver context (host reboot, driver reset) previously
        left every health check reporting "healthy" right up until a real
        inference request crashed -- health checks never exercised CUDA.
        When this manager's tracked `device` is "cuda", actually probe
        torch.cuda.is_available() (via gaia_engine.core.cuda_health_snapshot,
        shared with the inference-path fail-fast guard from GAIA_Project-448j)
        and downgrade `status` to "degraded" if it's dead -- gaia-doctor's
        existing check_health() already treats any status=="degraded" body
        as unhealthy and feeds it into the existing restart pipeline, so no
        gaia-doctor changes are needed for this to take effect.
        """
        data = self._build_health_response()
        if data.get("mode") == "loading":
            return data
        device = data.get("device")
        if device == "cuda" and "cuda_healthy" in data:
            # The worker probed CUDA in the process that actually holds the
            # GPU context -- its verdict outranks anything we can see here.
            if data["cuda_healthy"] is False:
                data["status"] = "degraded"
                if "wedged" in str(data.get("cuda_detail", "")):
                    data["respawning"] = self.respawn_wedged_worker(str(data.get("cuda_detail", "")))
        elif device == "cuda" and self._own_cuda_masked:
            # No worker verdict (llama-server worker, or proxy skipped during
            # active inference) and our own view is masked: unverifiable, not
            # dead. Don't degrade on a probe we know is blind (8xr4.13).
            data["cuda_healthy"] = None
            data["cuda_detail"] = "unverified: manager CUDA masked by an earlier CPU load"
        elif device == "cuda":
            try:
                from gaia_engine.core import cuda_health_snapshot
                cuda_ok, cuda_detail = cuda_health_snapshot(device)
            except Exception as e:
                # Fail open on the check's OWN plumbing (e.g. import error) --
                # only a confirmed-dead GPU should degrade health, not an
                # unrelated problem loading the checker itself.
                cuda_ok, cuda_detail = True, f"cuda_health_snapshot unavailable: {e}"
            data["cuda_healthy"] = cuda_ok
            data["cuda_detail"] = cuda_detail
            if not cuda_ok:
                data["status"] = "degraded"
        return data

    def stream_begin(self) -> int:
        """Track a stream's progress for stall_state(); returns its id."""
        now = time.time()
        with self._lock:
            self._stream_ids += 1
            self._streams[self._stream_ids] = {"since": now, "last": now, "chunks": 0, "warned": False}
            return self._stream_ids

    def stream_progress(self, sid: int) -> None:
        s = self._streams.get(sid)
        if s is not None:
            s["last"] = time.time()
            s["chunks"] += 1

    def stream_write(self, sid: int, wfile, data: bytes) -> None:
        """A token to the caller. While the write blocks (a caller that stopped
        reading: its connection stays open behind a proxy) the stream is out of
        stall_state(): the engine is generating; the caller isn't taking it.
        2026-12-19: three abandoned streams made the engine refuse every new
        request as stalled."""
        s = self._streams.get(sid)
        if s is not None:
            s["last"] = time.time()
            s["chunks"] += 1
            s["writing"] = s["last"]
        try:
            wfile.write(data)
            wfile.flush()
        finally:
            if s is not None:
                s["writing"] = None
                s["last"] = time.time()

    def stream_end(self, sid: int) -> None:
        with self._lock:
            self._streams.pop(sid, None)

    def stall_state(self, now: float = None):
        """The live stream that has waited longest for its next token, or None:
        how long it has run, how long since it sent anything, and whether that
        counts as stalled (no first token in STREAM_FIRST_TOKEN_STALL_S, or no
        next one in STREAM_TOKEN_STALL_S)."""
        now = time.time() if now is None else now
        with self._lock:
            streams = list(getattr(self, "_streams", {}).values())
        live = [x for x in streams if not x.get("writing")]
        for x in streams:
            if x.get("writing") and now - x["writing"] > STREAM_TOKEN_STALL_S and not x.get("warned_reader"):
                x["warned_reader"] = True
                logger.warning("A caller isn't reading its stream: one write has waited %.0fs (not an engine "
                               "stall; the stream ends when its connection does)", now - x["writing"])
        if not live:
            return None
        s = max(live, key=lambda x: now - x["last"])
        quiet = now - s["last"]
        stalled = quiet > (STREAM_TOKEN_STALL_S if s["chunks"] else STREAM_FIRST_TOKEN_STALL_S)
        if stalled and not s["warned"]:
            s["warned"] = True
            logger.warning("Inference stalled: no %s token for %.0fs (stream running %.0fs, %d chunks sent)",
                           "next" if s["chunks"] else "first", quiet, now - s["since"], s["chunks"])
        return {"for_s": round(now - s["since"], 1), "no_token_for_s": round(quiet, 1),
                "chunks": s["chunks"], "stalled": stalled}

    def stall_refusal(self):
        """(status, body) to answer a new inference request with while a stream
        has stalled, so callers fall back now instead of queueing (each waited
        120 s for a 429 on 2026-12-13); None when nothing has stalled."""
        st = self.stall_state()
        if not st or not st["stalled"]:
            return None
        return 503, {"error": f"engine stalled: no token for {st['no_token_for_s']:.0f}s",
                     "error_code": "GAIA-ENGINE-STALLED", "retry_after_ms": 5000}

    def _build_health_response(self) -> dict:
        """Build health response based on worker state.

        Always returns the canonical fields (``model_loaded``, ``mode``,
        ``backend``, ``device``, ``model_path``) regardless of which backend is
        active, so callers (orchestrator, readiness gates) can reason about
        state consistently. llama-server's bare ``{"status":"ok"}`` body is
        normalized rather than passed through.
        """
        loading = self._loading
        if loading is not None:
            # uxfh: a load in progress, not standby. Answered without _lock,
            # which an in-process gaia_cpp load holds until it finishes.
            return {
                "status": "ok",
                "engine": "gaia-managed",
                "managed": True,
                "model_loaded": False,
                "mode": "loading",
                "loading_model": loading["model_path"],
                "loading_device": loading["device"],
                "loading_for_s": round(time.time() - loading["since"], 1),
                "backend": "none",
                "device": loading["device"],
                "model_path": loading["model_path"],
                "draining": self._draining,
                "active_inference": self._active_inference_count,
            }

        # gaia_cpp in-process backend
        with self._lock:
            cpp = self._cpp_backend

        if cpp is not None:
            h = cpp.health()
            h["engine"] = "gaia-managed"  # how clients tell the GAIA engine from vLLM
            h["managed"] = True
            h["model_loaded"] = True
            h["mode"] = "active"
            h["backend"] = self.backend or "cpp"
            h["model_path"] = self.model_path or ""
            h["device"] = self.device or h.get("device", "cpu")
            h["draining"] = self._draining
            h["active_inference"] = self._active_inference_count
            stall = self.stall_state()
            if stall:
                h["stream"] = stall
            return h

        with self._lock:
            worker_alive = (self.worker_process is not None
                            and self.worker_process.poll() is None)
            # Detect dead worker: process object exists but has exited
            if self.worker_process is not None and not worker_alive:
                exit_code = self.worker_process.returncode
                logger.warning("Worker found dead (exit code %s) during health check — cleaning up", exit_code)
                self._cleanup_worker_state()
                worker_alive = False
            model_loaded = worker_alive and self.worker_port is not None
            backend = self.backend
            device = self.device
            model_path = self.model_path
            worker_pid = self.worker_process.pid if worker_alive else None

        if model_loaded:
            # When inference is in flight, skip the proxy. The worker uses a
            # single-threaded HTTPServer (gaia-engine core.py), so /health
            # would queue behind /v1/chat/completions. For long requests
            # (vision inference can run 60s+) this caused doctor health
            # checks to time out at 5s × 4 retries → spurious gaia-core
            # restarts mid-battery. Manager-level state is sufficient for
            # liveness; detailed per-token info isn't worth the head-of-line
            # blocking.
            if self._active_inference_count > 0:
                return {
                    "status": "ok",
                    "engine": "gaia-managed",
                    "backend": backend or "engine",
                    "model_loaded": True,
                    "mode": "active",
                    "managed": True,
                    "device": device or "unknown",
                    "model_path": model_path or "",
                    "worker_pid": worker_pid,
                    "draining": self._draining,
                    "active_inference": self._active_inference_count,
                    "health_source": "manager",
                    **({"stream": stall} if (stall := self.stall_state()) else {}),
                }

            # Forward to worker for detailed health. Inject canonical fields on
            # top of whatever the worker returned so the shape is stable across
            # backends (GAIA Engine Python worker returns ``model_loaded``;
            # llama-server just returns ``{"status":"ok"}``).
            status, _, body = self.proxy_to_worker("GET", "/health", {})
            if status == 200:
                try:
                    data = json.loads(body)
                except Exception:
                    data = {}
                data["status"] = data.get("status", "ok")
                data["managed"] = True
                data["model_loaded"] = True
                data["mode"] = "active"
                data["backend"] = backend or "engine"
                data["device"] = device or data.get("device", "unknown")
                data["model_path"] = model_path or data.get("model_path", "")
                data["worker_pid"] = worker_pid
                data["draining"] = self._draining
                data["active_inference"] = self._active_inference_count
                return data
            elif status in (502, 503) and worker_alive:
                # Worker process alive but proxy broken — stale connection.
                # Report unhealthy rather than pretending all is well.
                logger.warning(
                    "Worker alive (PID %s) but proxy returned %d — connection may be stale. "
                    "Port %s may not be reachable.",
                    worker_pid, status, self.worker_port,
                )
                return {
                    "status": "degraded",
                    "engine": "gaia-managed",
                    "backend": backend or "unknown",
                    "model_loaded": True,
                    "mode": "degraded",
                    "managed": True,
                    "device": device or "unknown",
                    "model_path": model_path or "",
                    "worker_pid": worker_pid,
                    "proxy_status": status,
                    "draining": self._draining,
                    "active_inference": self._active_inference_count,
                }

        return {
            "status": "ok",
            "engine": "gaia-managed",
            "backend": backend or "none",
            "model_loaded": model_loaded,
            "mode": "active" if model_loaded else "standby",
            "managed": True,
            "device": device or "none",
            "model_path": model_path or "",
            "worker_pid": worker_pid,
            "draining": self._draining,
            "active_inference": self._active_inference_count,
        }

    def _worker_json(self, path: str):
        """The worker's JSON answer to GET `path`, or None. While inference is
        in flight the worker's single-threaded server can't answer, so the
        last answer it gave is returned instead (marked source "manager"),
        or None when there is none yet. Without this the orchestrator's /status
        poll, every ~2 s, queued behind each generation: a connect timeout,
        a 10 s health wait and a retry per poll (2026-12-15: ~330 "Proxy
        failed" an hour during a practice run; /health had this skip already)."""
        cache = self.__dict__.setdefault("_worker_view_cache", {})
        busy = getattr(self, "_active_inference_count", 0)
        if busy > 0:
            last = cache.get(path)
            return dict(last, source="manager", active_inference=busy) if last is not None else None
        status, _, body = self.proxy_to_worker("GET", path, {})
        if status != 200:
            return None
        try:
            data = json.loads(body)
        except Exception:
            return None
        if isinstance(data, dict):
            cache[path] = dict(data)
            return data
        return None

    def speed_response(self) -> dict:
        """Recent generations' decode speeds (y9t1), from the worker or, while
        it generates, the last answer it gave: a watcher's poll must not queue
        behind a generation."""
        data = self._worker_json("/stats/speed") if getattr(self, "worker_port", None) else None
        return data if data is not None else {"recent": [], "source": "manager"}

    def status_response(self) -> dict:
        """Build status response.

        llama-server (GGUF) doesn't implement ``/status``; synthesize from
        our own state rather than fall through to a false "standby" answer.
        """
        with self._lock:
            cpp = self._cpp_backend
            worker_alive = (self.worker_process is not None
                            and self.worker_process.poll() is None)
            backend = self.backend
            device = self.device
            model_path = self.model_path
            worker_port = self.worker_port

        if cpp is not None:
            return {
                "mode": "active",
                "model_loaded": True,
                "managed": True,
                "backend": backend or "cpp",
                "device": device or "cpu",
                "model_path": model_path or "",
                # The lifecycle machine reads "model": without it the nano
                # alias (a proxy to this engine) couldn't be de-duplicated and
                # counted as a second GPU holder once vram_mb was real.
                "model": model_path or "",
                "vram_mb": _cpp_vram_mb(cpp),
            }

        if worker_alive and worker_port:
            # GAIA Engine Python worker implements /status; llama-server does
            # not. Try the forward, fall back to synthesized.
            data = self._worker_json("/status")
            if data is not None:
                try:
                    data["managed"] = True
                    data.setdefault("model_loaded", True)
                    data.setdefault("mode", "active")
                    data.setdefault("backend", backend or "engine")
                    data.setdefault("device", device or "unknown")
                    data.setdefault("model_path", model_path or "")
                    return data
                except Exception:
                    pass
            # Forward failed (e.g. llama-server 404) — synthesize.
            return {
                "mode": "active",
                "model_loaded": True,
                "managed": True,
                "backend": backend or "gguf",
                "device": device or "unknown",
                "model_path": model_path or "",
            }

        return {"mode": "standby", "model_loaded": False, "managed": True,
                "backend": backend or "none"}

    def model_info_response(self) -> dict:
        """Build model info response.

        llama-server doesn't implement ``/model/info``; synthesize from
        manager state instead of returning a false ``model_loaded=False``.
        """
        with self._lock:
            cpp = self._cpp_backend
            worker_alive = (self.worker_process is not None
                            and self.worker_process.poll() is None)
            backend = self.backend
            device = self.device
            model_path = self.model_path
            worker_port = self.worker_port

        if cpp is not None:
            return {
                "model_loaded": True,
                "model_path": model_path or "",
                "device": device or "cpu",
                "backend": backend or "cpp",
                "vram_mb": _cpp_vram_mb(cpp),
            }

        if worker_alive and worker_port:
            data = self._worker_json("/model/info")
            if data is not None:
                try:
                    data.setdefault("model_loaded", True)
                    data.setdefault("model_path", model_path or "")
                    data.setdefault("device", device or "unknown")
                    data.setdefault("backend", backend or "engine")
                    return data
                except Exception:
                    pass
            # Forward failed (e.g. llama-server 404) — synthesize from our state
            return {
                "model_loaded": True,
                "model_path": model_path or "",
                "device": device or "unknown",
                "backend": backend or "gguf",
                "vram_mb": 0,
            }

        return {"model_loaded": False, "model_path": "", "device": "none",
                "backend": backend or "none", "vram_mb": 0}

    def _remember_adapter(self, body: bytes):
        try:
            req = json.loads(body)
        except (ValueError, TypeError):
            return
        name, path = req.get("name"), req.get("path") or req.get("adapter_path")
        if name and path:
            self._adapter_paths[name] = path

    def _set_adapter_on_worker(self, headers: dict, body: bytes) -> tuple:
        """/adapter/set on the torch worker, loading the adapter first when the
        worker doesn't have it (it was loaded on the backend before a shift)."""
        status, resp_headers, resp = self.proxy_to_worker("POST", "/adapter/set", headers, body, direct=True)
        try:
            name = json.loads(body).get("name")
            result = json.loads(resp)
        except (ValueError, TypeError):
            return status, resp_headers, resp
        if name and not result.get("ok") and "not loaded" in str(result.get("error", "")) \
                and name in self._adapter_paths:
            logger.info("Adapter '%s' not on this worker; loading it from %s", name, self._adapter_paths[name])
            load = json.dumps({"name": name, "path": self._adapter_paths[name]}).encode()
            self.proxy_to_worker("POST", "/adapter/load", {"Content-Type": "application/json"}, load, direct=True)
            status, resp_headers, resp = self.proxy_to_worker("POST", "/adapter/set", headers, body, direct=True)
        return status, resp_headers, resp

    def _worker_adapter_for(self, body: bytes) -> None:
        """The torch worker (rollback path) serves one request at a time, so a
        request that names an adapter (995m.3) gets it set just before it runs.
        Called with the inference semaphore held."""
        try:
            req = json.loads(body) if body else {}
        except ValueError:
            return
        if isinstance(req, dict) and "adapter" in req:
            try:   # never raises: the caller holds the semaphore
                self._set_adapter_on_worker({"Content-Type": "application/json"},
                                            json.dumps({"name": req["adapter"] or None}).encode())
            except Exception as e:  # noqa: BLE001
                logger.warning("setting adapter %r on the worker failed: %s", req["adapter"], e)

    @staticmethod
    def _cpp_adapter_file(path: str) -> str:
        """An adapter directory's adapter.gguf, or the path itself if it's a file."""
        if path and os.path.isdir(path):
            return os.path.join(path, "adapter.gguf")
        return path or ""

    # ── adapters, per request (995m.3) ────────────────────────────────────
    def _adapter_gate(self, cpp):
        """The adapter gate of this backend; a newly loaded backend gets its own."""
        from gaia_engine.adapter_gate import AdapterGate
        with self._lock:
            if getattr(self, "_gate_cpp", None) is not cpp:
                self._gate_cpp = cpp
                self._gate = AdapterGate(cpp._lora_path or None,
                                         lambda want: self._cpp_switch(cpp, want))
            return self._gate

    def _cpp_switch(self, cpp, gguf) -> None:
        """One active adapter on gaia_cpp: replace, don't stack. None: the base model."""
        if cpp._lora_path:
            cpp.unload_adapter()
        if gguf and not cpp.load_adapter(gguf, self._adapter_scales.get(gguf, 1.0)):
            raise RuntimeError(f"failed to load {gguf}")

    def _request_adapter(self, req_data: dict):
        """What a request asks for: KEEP when it names no adapter (whatever is
        set), None for the base model, else the adapter's GGUF. LookupError for
        a name this engine hasn't loaded."""
        from gaia_engine.adapter_gate import KEEP
        if "adapter" not in req_data:
            return KEEP
        name = req_data["adapter"]
        if not name:
            return None
        gguf = self._cpp_adapter_file(self._adapter_paths.get(name, ""))
        if not gguf or not os.path.isfile(gguf):
            raise LookupError(f"adapter '{name}' has no adapter.gguf known to this engine")
        return gguf

    def _proxy_cpp(self, method: str, path: str, body: bytes, cpp) -> tuple:
        """Handle a request via the gaia_cpp in-process backend (non-streaming)."""
        ct = {"Content-Type": "application/json"}

        if path == "/health":
            h = cpp.health()
            # Clients tell the GAIA engine from vLLM by this field (gaia-core's
            # VLLMRemoteModel); without it they sent vLLM-style adapter calls
            # that gaia_cpp ignores, so Core's CPU gear never got its LoRA.
            h["engine"] = "gaia"
            h["managed"] = True
            h["model_loaded"] = True
            h["mode"] = "active"
            h["backend"] = "cpp"
            h["device"] = "cuda" if h.get("has_gpu") else "cpu"
            h["draining"] = self._draining
            h["active_inference"] = self._active_inference_count
            return (200, ct, json.dumps(h).encode())

        if path in ("/status", "/model/info"):
            h = cpp.health()
            return (200, ct, json.dumps({
                "model_loaded": True,
                "backend": "cpp",
                "device": "cuda" if h.get("has_gpu") else "cpu",
                "vram_mb": h.get("vram_mb", 0),  # measured by gaia_cpp at load (frlp)
                "model": h.get("model", ""),
            }).encode())

        if path == "/v1/completions" and method == "POST" and body:
            # ifzh: raw prompt completions (Neural Handoff replay, VLLMRemote).
            try:
                req_data = json.loads(body)
                with self._adapter_gate(cpp).use(self._request_adapter(req_data)):
                    result = cpp.complete_json(
                        str(req_data.get("prompt", "")),
                        int(req_data.get("max_tokens", 512)),
                        float(req_data.get("temperature", 0.7)),
                        float(req_data.get("top_p", 0.9)),
                        repetition_penalty=_repetition_penalty(req_data),
                    )
                return (200, ct, json.dumps(result).encode())
            except LookupError as e:
                return (404, ct, json.dumps({"error": str(e)}).encode())
            except Exception as e:
                logger.error("cpp completion error: %s", e)
                return (500, ct, json.dumps({"error": str(e)}).encode())

        if path == "/v1/chat/completions" and method == "POST" and body:
            try:
                req_data = json.loads(body)
                messages = req_data.get("messages", [])
                max_tokens = int(req_data.get("max_tokens", 512))
                temperature = float(req_data.get("temperature", 0.7))
                top_p = float(req_data.get("top_p", 0.9))
                # Extract enable_thinking from chat_template_kwargs
                template_kwargs = req_data.get("chat_template_kwargs", {})
                enable_thinking = template_kwargs.get("enable_thinking", True)
                # gqqd: the conversation's own turn is the context a gear
                # shift carries (the client marks it "continuity": true)
                if hasattr(cpp, "continuity_request"):
                    cpp.continuity_request(bool(req_data.get("continuity")))
                try:
                    from gaia_engine.thinking import native_thinking, thinking_budget, thinking_close_text
                    with self._adapter_gate(cpp).use(self._request_adapter(req_data)):
                        result = cpp.generate_json(
                            messages, max_tokens, temperature, top_p,
                            enable_thinking=enable_thinking,
                            repetition_penalty=_repetition_penalty(req_data),
                            session_id=req_data.get("session_id", ""),
                            native_thinking=native_thinking(req_data),
                            thinking_budget=thinking_budget(req_data),
                            thinking_close_text=thinking_close_text(req_data),
                        )
                finally:
                    if hasattr(cpp, "continuity_request"):
                        cpp.continuity_request(False)
                # gaia_cpp can't stop on strings; honour `stop` afterwards
                # so callers get the same text as from the torch worker.
                if req_data.get("stop"):
                    try:
                        _msg = result["choices"][0]["message"]
                        _msg["content"] = _apply_stop(
                            _msg.get("content") or "", req_data["stop"],
                            bool(req_data.get("include_stop_str_in_output")))
                    except (KeyError, IndexError, TypeError):
                        logger.debug("cpp result had no message to apply stop to")
                return (200, ct, json.dumps(result).encode())
            except LookupError as e:
                return (404, ct, json.dumps({"error": str(e)}).encode())
            except Exception as e:
                return (500, ct, json.dumps({"error": str(e)}).encode())

        if path == "/hidden/read" and method == "POST" and body:
            # d3px: the last-token hidden state of chosen layers, read-only.
            try:
                req_data = json.loads(body)
                result = cpp.read_hidden(
                    req_data.get("messages", []), req_data.get("layers"),
                    enable_thinking=bool((req_data.get("chat_template_kwargs") or {}).get("enable_thinking", False)))
                return (200, ct, json.dumps(result).encode())
            except ValueError as e:
                return (400, ct, json.dumps({"error": str(e)}).encode())
            except Exception as e:
                logger.error("cpp hidden read error: %s", e)
                return (500, ct, json.dumps({"error": str(e)}).encode())

        # ── LoRA adapter management ──────────────────────────────────────
        # Accepts both formats:
        #   cpp native: {"adapter_path": "/path/to/adapter.gguf", "scale": 1.0}
        #   unified:    {"name": "adapter_name", "path": "/path/to/adapter/dir"}
        #               (auto-finds adapter.gguf in the directory)
        # ── Neural Handoff (gqqd): the context the clutch replays ────────────
        if path == "/cache/export_context" and method in ("GET", "POST"):
            return (200, ct, json.dumps(cpp.export_context()).encode())

        # ── KV cache control (d12t) ─────────────────────────────────────────
        # GET /kv/stats · POST /kv/clear · POST /kv/save {"name"} · POST
        # /kv/load {"name"}. States live under GAIA_CPP_KV_DIR as
        # <name>.kvstate; a bare name (no path) keeps writes in that dir.
        if path.startswith("/kv/"):
            try:
                if path == "/kv/stats":
                    return (200, ct, json.dumps(cpp.kv_stats()).encode())
                if path == "/kv/clear" and method == "POST":
                    return (200, ct, json.dumps({"ok": cpp.clear_kv()}).encode())
                if path in ("/kv/save", "/kv/load") and method == "POST":
                    name = str((json.loads(body) if body else {}).get("name", "baseline"))
                    if not name or "/" in name or name.startswith(".") or ".." in name:
                        return (400, ct, json.dumps({"ok": False, "error": "name must be a bare file name"}).encode())
                    kv_dir = os.environ.get("GAIA_CPP_KV_DIR", "/shared/kv_states")
                    fpath = os.path.join(kv_dir, f"{name}.kvstate")
                    n = cpp.save_kv(fpath) if path == "/kv/save" else cpp.load_kv(fpath)
                    return (200, ct, json.dumps({"ok": n > 0, "tokens": n, "path": fpath}).encode())
                return (404, ct, json.dumps({"error": f"unknown KV endpoint {method} {path}"}).encode())
            except Exception as e:
                logger.warning("KV endpoint %s failed: %s", path, e)
                return (500, ct, json.dumps({"ok": False, "error": str(e)}).encode())

        if path == "/adapter/load" and method == "POST" and body:
            try:
                import os as _os
                req_data = json.loads(body)
                adapter_path = req_data.get("adapter_path", "")
                scale = float(req_data.get("scale", 1.0))

                # Unified format: resolve directory → adapter.gguf
                if not adapter_path:
                    dir_path = req_data.get("path", "")
                    if dir_path and _os.path.isdir(dir_path):
                        gguf_path = _os.path.join(dir_path, "adapter.gguf")
                        if _os.path.isfile(gguf_path):
                            adapter_path = gguf_path
                            logger.info("Resolved adapter dir → %s", adapter_path)
                        else:
                            return (400, ct, json.dumps({
                                "ok": False,
                                "error": f"No adapter.gguf found in {dir_path}. "
                                         f"Convert safetensors adapter to GGUF first."
                            }).encode())

                if not adapter_path:
                    return (400, ct, json.dumps({"ok": False, "error": "adapter_path or path required"}).encode())

                name = req_data.get("name", _os.path.basename(_os.path.dirname(adapter_path)))
                # Load registers it; /adapter/set or a request naming it
                # switches (995m.3), as on the torch worker. It used to switch
                # here too, so a client loading an adapter for its own request
                # left it on for everyone's requests that name none.
                ok = _os.path.isfile(adapter_path)
                if ok:
                    self._adapter_paths[name] = adapter_path
                    self._adapter_scales[adapter_path] = scale
                return (200, ct, json.dumps({
                    "ok": ok, "adapter": name, "adapter_path": adapter_path,
                    "scale": scale, "vram_mb": 0,
                    "loaded_adapters": [name] if ok else [],
                }).encode())
            except Exception as e:
                return (500, ct, json.dumps({"ok": False, "error": str(e)}).encode())

        if path == "/adapter/unload" and method == "POST":
            self._adapter_gate(cpp).set(None)
            return (200, ct, json.dumps({"ok": True}).encode())

        if path == "/adapter/set" and method == "POST" and body:
            # One active adapter on gaia_cpp: None clears it, a name loads that
            # adapter's GGUF in place of the current one. (This used to answer
            # ok without doing either, so base-model requests kept whatever
            # LoRA had been loaded, and named ones never got theirs.)
            # Through the gate (995m.3): waits for requests on the old one, and
            # only changes what requests that name no adapter get.
            name = json.loads(body).get("name")
            try:
                want = self._request_adapter({"adapter": name})
            except LookupError as e:
                return (404, ct, json.dumps({"ok": False, "error": str(e)}).encode())
            try:
                self._adapter_gate(cpp).set(want)
            except RuntimeError as e:
                return (500, ct, json.dumps({"ok": False, "error": str(e)}).encode())
            if not name:
                return (200, ct, json.dumps({"ok": True, "active": None}).encode())
            return (200, ct, json.dumps({"ok": True, "active": name, "loaded": [name]}).encode())

        if path == "/adapter/status" and method in ("GET", "POST"):
            # As the torch worker's: the active adapter by name (995m.2).
            # Practice checks it after every answer; on gaia_cpp it was a 404.
            active = cpp._lora_path or None
            name = next((n for n, d in self._adapter_paths.items()
                         if active and self._cpp_adapter_file(d) == active), None)
            return (200, ct, json.dumps({
                "active": name or (os.path.basename(os.path.dirname(active)) if active else None),
                "loaded": [name] if name else [],
                "base_model": getattr(cpp, "model_path", ""),
            }).encode())

        if path == "/adapter/list" and (method == "GET" or method == "POST"):
            h = cpp.health()
            return (200, ct, json.dumps({
                "active_count": h.get("lora_active", 0),
                "active_path": h.get("lora_path"),
            }).encode())

        return (404, ct, json.dumps({"error": f"cpp backend: path not found: {path}"}).encode())

    def _kill_worker_process(self):
        """Kill the worker process. Must be called with lock held or from locked context."""
        if self.worker_process is None:
            return

        pid = self.worker_process.pid
        logger.info("Terminating worker PID %d", pid)

        try:
            self.worker_process.terminate()
        except OSError:
            pass

        try:
            self.worker_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("Worker PID %d did not exit after SIGTERM, sending SIGKILL", pid)
            try:
                self.worker_process.kill()
            except OSError:
                pass
            try:
                self.worker_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                logger.error("Worker PID %d did not die after SIGKILL", pid)

        self._cleanup_worker_state()

    def _cleanup_worker_state(self):
        """Reset worker state variables."""
        self.worker_process = None
        self.worker_port = None
        self.model_path = None
        self.device = None
        self.backend = None
        self._cpp_backend = None
        self.__dict__.pop("_worker_view_cache", None)   # a new worker answers for itself

    @staticmethod
    def _stream_output(pipe, label):
        """Stream subprocess output to logger."""
        try:
            for line in iter(pipe.readline, b""):
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.info("[%s] %s", label, text)
        except Exception:
            pass
        finally:
            pipe.close()


class ManagedEngineHandler(BaseHTTPRequestHandler):
    """HTTP handler for the managed engine. Routes to manager or proxies to worker."""

    manager: EngineManager = None  # Set by serve_managed()

    def log_message(self, fmt, *args):
        if "/health" not in str(args):
            logger.debug(fmt, *args)

    def _json(self, data, status=200):
        try:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            # Client disconnected before response was sent.
            # This is normal (timeout, cancelled request) — NOT a backend error.
            # Do NOT propagate — it would kill the handler thread and
            # BaseHTTPServer would log it as "Exception during processing".
            logger.debug("Client disconnected before response (BrokenPipe) — ignoring")

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n) if n else b""

    def _body_json(self) -> dict:
        raw = self._read_body()
        return json.loads(raw) if raw else {}

    def _peer(self) -> str:
        return str((getattr(self, "client_address", None) or ("?",))[0])

    def _allowed(self, method: str) -> bool:
        """The request is signed, or the route is public, or ENGINE_AUTH_MODE
        is log (see service_guard). Answers 401 itself when not."""
        ok, _reason = _guard.check_request(method, self.path, getattr(self, "headers", None) or {},
                                            self._peer())
        if not ok:
            self._json({"error": "service authentication required"}, 401)
        return ok

    def _path_ok(self, kind: str, path) -> bool:
        """`path` is under `kind`'s roots, or ENGINE_PATH_MODE is log.
        Answers 403 itself when not."""
        ok, msg = _guard.check_path(kind, str(path or ""), getattr(self, "path", ""), self._peer())
        if not ok:
            self._json({"ok": False, "error": msg}, 403)
        return ok

    def do_GET(self):
        if not self._allowed("GET"):
            return
        if self.path == "/health":
            self._json(self.manager.health_response())
        elif self.path == "/status":
            self._json(self.manager.status_response())
        elif self.path == "/model/info":
            self._json(self.manager.model_info_response())
        elif self.path == "/stats/speed":
            self._json(self.manager.speed_response())
        else:
            # Proxy all other GETs to worker
            headers = {k: v for k, v in self.headers.items()}
            status, resp_headers, body = self.manager.proxy_to_worker(
                "GET", self.path, headers)
            self._send_proxy_response(status, resp_headers, body)

    def do_POST(self):
        raw_body = self._read_body()
        if not self._allowed("POST"):
            return

        if self.path == "/model/load":
            b = json.loads(raw_body) if raw_body else {}
            model_path = b.get("model") or b.get("model_path", "")
            if not model_path:
                self._json({"ok": False, "error": "model path required"}, 400)
                return
            if not self._path_ok("model", model_path):
                return
            device = b.get("device", "cuda")
            compile_mode = b.get("compile_mode", "reduce-overhead")
            quantize = b.get("quantize", "")
            result = self.manager.start_worker(model_path, device, compile_mode, quantize,
                                               b.get("prompt_format", "house"))
            status = 200 if result.get("ok") else 500
            if "already loaded" in result.get("error", ""):
                status = 409
            self._json(result, status)

        elif self.path == "/model/unload":
            self._json(self.manager.stop_worker_drained())

        elif self.path == "/model/swap":
            b = json.loads(raw_body) if raw_body else {}
            model_path = b.get("model") or b.get("model_path", "")
            if not model_path:
                self._json({"ok": False, "error": "model path required"}, 400)
                return
            if not self._path_ok("model", model_path):
                return
            device = b.get("device", "cuda")
            compile_mode = b.get("compile_mode", "reduce-overhead")
            quantize = b.get("quantize", "")
            result = self.manager.swap_worker(model_path, device, compile_mode, quantize,
                                              b.get("prompt_format", "house"))
            status = 200 if result.get("ok") else 500
            self._json(result, status)

        elif self.path == "/inference/drain":
            b = json.loads(raw_body) if raw_body else {}
            timeout_s = float(b.get("timeout_s", 30))
            self._json(self.manager.drain(timeout_s))

        elif self.path == "/inference/resume":
            self._json(self.manager.resume())

        elif self.path == "/inference/abort":
            b = json.loads(raw_body) if raw_body else {}
            self._json(self.manager.abort_inference(str(b.get("session_id") or "")))

        elif self.path == "/inference/cancel":
            # Cancel active generation — kill worker and respawn
            # Enables "stop generating" and "answer now" from UI
            b = json.loads(raw_body) if raw_body else {}
            respawn = b.get("respawn", True)
            result = self.manager.cancel_inference(respawn=respawn)
            self._json(result)

        elif self.path == "/model/migrate":
            # Migrate model between GPU and CPU without killing the worker
            # Fast path: ~5s instead of ~95s for FOCUSING transitions
            b = json.loads(raw_body) if raw_body else {}
            device = b.get("device", "cpu")
            result = self.manager.migrate_device(device)
            self._json(result)

        else:
            if self.path == "/adapter/load" and raw_body:
                try:
                    b = json.loads(raw_body)
                except ValueError:
                    b = {}
                if isinstance(b, dict) and (b.get("adapter_path") or b.get("path")):
                    if not self._path_ok("adapter", b.get("adapter_path") or b.get("path")):
                        return
            # Check if this is a streaming inference request
            is_stream = False
            if self.path in ("/v1/chat/completions", "/v1/completions") and raw_body:
                try:
                    is_stream = json.loads(raw_body).get("stream", False)
                except Exception:
                    pass

            if is_stream:
                self._proxy_stream(raw_body)
            else:
                headers = {k: v for k, v in self.headers.items()}
                status, resp_headers, body = self.manager.proxy_to_worker(
                    "POST", self.path, headers, raw_body)
                self._send_proxy_response(status, resp_headers, body)

    def _proxy_stream(self, body: bytes):
        """Stream SSE response from worker to client, token by token."""
        import http.client

        # gaia_cpp in-process streaming path
        with self.manager._lock:
            cpp = self.manager._cpp_backend

        if cpp is not None:
            self._proxy_stream_cpp(body, cpp)
            return

        with self.manager._lock:
            port = self.manager.worker_port
        if port is None:
            self._json({"error": "no model loaded"}, 503)
            return

        # Reject new inference while draining (clutch engaged)
        if self.manager._draining:
            self._json({"error": "engine draining", "retry_after_ms": 500}, 503)
            return

        refusal = self.manager.stall_refusal()
        if refusal:
            self._json(refusal[1], refusal[0])
            return

        # Acquire inference semaphore
        acquired = self.manager._inference_semaphore.acquire(timeout=120)
        if not acquired:
            self._json({"error": "inference queue full"}, 429)
            return
        with self.manager._lock:
            self.manager._active_inference_count += 1
        self.manager._worker_adapter_for(body)

        sid, conn = self.manager.stream_begin(), None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
            # The route the client asked for (chat or raw completions).
            conn.request("POST", self.path, body=body,
                         headers={"Content-Type": "application/json",
                                  **_guard.auth_headers("POST", self.path)})
            resp = conn.getresponse()

            # Forward headers to client
            self.send_response(resp.status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            # Stream chunks as they arrive
            while True:
                line = resp.readline()
                if not line:
                    break
                self.manager.stream_write(sid, self.wfile, line)
        except Exception as e:
            logger.warning("Stream proxy error: %s", e)
            try:
                self.wfile.write(f"data: {{\"error\": \"{e}\"}}\n\n".encode())
                self.wfile.flush()
            except Exception:
                pass
        finally:
            # Close the worker's side now, so a worker still generating for a
            # caller that's gone fails its next write and stops.
            if conn is not None:
                conn.close()
            self.manager.stream_end(sid)
            self.manager._inference_semaphore.release()
            with self.manager._lock:
                self.manager._active_inference_count -= 1
                if self.manager._draining and self.manager._active_inference_count == 0:
                    self.manager._drain_event.set()

    def _proxy_stream_cpp(self, body: bytes, cpp):
        """Stream SSE directly from gaia_cpp in-process backend.

        Uses generate_stream_sse() in direct (write_fn) mode — no daemon thread.
        Runs on the HTTP handler thread (which has valid GIL state) so pybind11's
        py::gil_scoped_release works without crashing on Python 3.11.
        """
        # Reject new inference while draining (clutch engaged)
        if self.manager._draining:
            self._json({"error": "engine draining", "retry_after_ms": 500}, 503)
            return

        refusal = self.manager.stall_refusal()
        if refusal:
            self._json(refusal[1], refusal[0])
            return

        # 995m.3: a gaia_cpp backend with slots streams that many at once
        # (its scheduler decodes them together); otherwise one at a time.
        gate = getattr(cpp, "stream_gate", None) or self.manager._inference_semaphore
        acquired = gate.acquire(timeout=120)
        if not acquired:
            self._json({"error": "inference queue full"}, 429)
            return
        # The adapter it names (995m.3), before the stream starts: waiting for
        # requests on another adapter isn't a stalled stream.
        adapter = contextlib.ExitStack()
        try:
            req_data = json.loads(body) if body else {}
            adapter.enter_context(self.manager._adapter_gate(cpp).use(self.manager._request_adapter(req_data)))
        except (LookupError, ValueError, RuntimeError) as e:
            gate.release()
            self._json({"error": str(e)}, 404 if isinstance(e, LookupError) else
                       400 if isinstance(e, ValueError) else 500)
            return
        if self.manager._draining:   # a gear shift began while it waited
            adapter.close()
            gate.release()
            self._json({"error": "engine draining", "retry_after_ms": 500}, 503)
            return
        with self.manager._lock:
            self.manager._active_inference_count += 1

        sid = self.manager.stream_begin()
        try:
            messages = req_data.get("messages", [])
            max_tokens = int(req_data.get("max_tokens", 512))
            temperature = float(req_data.get("temperature", 0.7))
            top_p = float(req_data.get("top_p", 0.9))
            session_id = req_data.get("session_id", "")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def write_fn(data: bytes) -> None:
                self.manager.stream_write(sid, self.wfile, data)

            if self.path == "/v1/completions":  # ifzh: raw prompt, completion chunks
                cpp.complete_to_writer(
                    str(req_data.get("prompt", "")), max_tokens, temperature, top_p,
                    write_fn=write_fn, repetition_penalty=_repetition_penalty(req_data),
                )
            else:
                if hasattr(cpp, "continuity_request"):   # gqqd
                    cpp.continuity_request(bool(req_data.get("continuity")))
                try:
                    from gaia_engine.thinking import native_thinking, thinking_budget, thinking_close_text
                    cpp.stream_to_writer(
                        messages, max_tokens, temperature, top_p, session_id,
                        write_fn=write_fn,
                        repetition_penalty=_repetition_penalty(req_data),
                        enable_thinking=(req_data.get("chat_template_kwargs") or {}).get("enable_thinking", True),
                        native_thinking=native_thinking(req_data),
                        thinking_budget=thinking_budget(req_data),
                        thinking_close_text=thinking_close_text(req_data),
                    )
                finally:
                    if hasattr(cpp, "continuity_request"):
                        cpp.continuity_request(False)

        except Exception as e:
            logger.warning("cpp stream error: %s", e)
            try:
                self.wfile.write(
                    f"data: {{\"error\": \"{e}\"}}\n\n".encode()
                )
                self.wfile.flush()
            except Exception:
                pass
        finally:
            self.manager.stream_end(sid)
            adapter.close()
            gate.release()
            with self.manager._lock:
                self.manager._active_inference_count -= 1
                if self.manager._draining and self.manager._active_inference_count == 0:
                    self.manager._drain_event.set()

    def _send_proxy_response(self, status: int, headers: dict, body: bytes):
        """Send a proxied response back to the client."""
        self.send_response(status)
        for k, v in headers.items():
            if k.lower() not in ("transfer-encoding", "connection"):
                self.send_header(k, v)
        if "Content-Length" not in headers:
            self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The client hung up first (a health probe or a caller that timed
            # out). Nothing to deliver to; not an engine error, and the full
            # traceback it logged read like one (GAIA ml4a).
            logger.info("Client disconnected before the response to %s %s was sent",
                        self.command, self.path)


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Threaded HTTP server so long-running requests (model load/unload)
    don't block health probes and other concurrent requests.

    daemon_threads=False: handler threads must NOT be daemon threads.
    pybind11's py::gil_scoped_release calls PyEval_SaveThread() which
    requires a non-NULL Python thread state. On Python 3.11, daemon
    threads can have a NULL thread state, causing a fatal crash.
    Using non-daemon threads keeps the thread state valid throughout.
    """
    daemon_threads = False


def serve_managed(port: int = 8092, host: str = "0.0.0.0"):
    """Start the managed engine server — zero GPU, subprocess isolation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    manager = EngineManager(port, host)

    # Ensure clean shutdown on SIGTERM
    def _shutdown(signum, frame):
        logger.info("Received signal %d, shutting down...", signum)
        manager.stop_worker()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    # Create handler class with manager reference
    handler_class = type("Handler", (ManagedEngineHandler,), {"manager": manager})

    server = _ThreadingHTTPServer((host, port), handler_class)
    logger.info("GAIA Engine Manager (zero-GPU standby, threaded) on %s:%d", host, port)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop_worker()
        server.server_close()
