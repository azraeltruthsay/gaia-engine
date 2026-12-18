"""gaia_cpp in a child process: a GPU load whose release frees the whole GPU.

Why (GAIA_Project 8xr4.28.7): a process that has used CUDA keeps its CUDA
context (~260-320 MB) until it exits. The manager runs gaia_cpp in-process, so
after Core's GPU model was released (deep sleep, or gear 2 with Core moved to
the CPU) the manager still held that memory. A GPU load now lives in a child
process, and closing the backend ends the child, so the context goes with it.
CPU loads stay in-process: since 5388c16 they never create a context.

``CppProcessBackend`` offers the parts of ``GaiaCppBackendAdapter`` the manager
uses. Each call opens its own connection to the child, which serves every
connection on its own thread: a /health poll is never queued behind a
generation, as it wasn't in-process. Streaming calls relay each SSE chunk to
the caller's ``write_fn`` as it is produced. ``continuity_request`` is
per-thread state in the adapter, so the proxy keeps it per calling thread and
sends it with each generation, and the child sets it on the thread serving it.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import secrets
import tempfile
import threading
import time
import traceback
from multiprocessing.connection import Client, Listener
from typing import Any

logger = logging.getLogger("GAIA.Engine.CppProcess")

LOAD_TIMEOUT_S = float(os.environ.get("GAIA_CPP_PROCESS_LOAD_TIMEOUT", "600"))
STOP_TIMEOUT_S = 15.0

# Methods that take a write_fn and stream chunks back.
_STREAMING = {"stream_to_writer", "complete_to_writer"}
# Generations whose prompt may be the conversation's own turn (gqqd).
_CONTINUITY = {"stream_to_writer", "generate_json"}


def process_enabled() -> bool:
    """GAIA_CPP_GPU_PROCESS=0 keeps GPU loads in-process (the old way)."""
    return os.environ.get("GAIA_CPP_GPU_PROCESS", "1").strip().lower() not in ("0", "false", "no", "off")


# ── child ────────────────────────────────────────────────────────────────────

_DEFAULT_FACTORY = "gaia_engine.cpp.backend:GaiaCppBackendAdapter"


def _child_main(address: str, authkey: bytes, factory: str, kwargs: dict, ready_conn) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        import importlib
        mod, cls = factory.split(":", 1)
        adapter = getattr(importlib.import_module(mod), cls)(**kwargs)
        listener = Listener(address, family="AF_UNIX", authkey=authkey)
    except BaseException:  # noqa: BLE001 - report any build failure to the parent
        ready_conn.send(("error", traceback.format_exc()))
        return
    ready_conn.send(("ready", os.getpid()))
    ready_conn.close()

    def serve(conn) -> None:
        try:
            msg = conn.recv()
            if msg is None:  # shutdown: the exit is what frees the CUDA context
                conn.send(("ok", None))
                conn.close()
                os._exit(0)  # skip interpreter teardown
            kind, name, args, kw, continuity = msg
            try:
                if kind == "getattr":
                    result = _child_getattr(adapter, name)
                elif name in _STREAMING:
                    def write_fn(data: bytes) -> None:
                        conn.send(("chunk", data))
                    result = _with_continuity(adapter, continuity, name,
                                              lambda: getattr(adapter, name)(*args, write_fn=write_fn, **kw))
                else:
                    result = _with_continuity(adapter, continuity, name,
                                              lambda: getattr(adapter, name)(*args, **kw))
                conn.send(("ok", result))
            except BaseException as e:  # noqa: BLE001 - every call error goes back to the caller
                conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        except (EOFError, OSError, BrokenPipeError):
            pass  # caller went away
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # The parent's death closes nothing we listen on, so watch for it.
    parent = os.getppid()

    def watch_parent() -> None:
        while True:
            time.sleep(5)
            if os.getppid() != parent:
                logger.warning("manager gone; gaia_cpp child exiting")
                os._exit(0)

    threading.Thread(target=watch_parent, daemon=True).start()
    while True:
        try:
            conn = listener.accept()
        except (OSError, EOFError):  # a client that failed the handshake
            continue
        threading.Thread(target=serve, args=(conn,), daemon=True).start()


def _child_getattr(adapter, name: str):
    if name == "vram_mb":
        return int(adapter._backend.vram_mb())
    if name not in ("_lora_path", "model_path", "tier", "capture_layers", "prompt_format", "slots"):
        raise AttributeError(name)
    return getattr(adapter, name)


def _with_continuity(adapter, continuity: bool | None, name: str, fn):
    if continuity is None or name not in _CONTINUITY:
        return fn()
    adapter.continuity_request(continuity)
    try:
        return fn()
    finally:
        adapter.continuity_request(False)


# ── parent ───────────────────────────────────────────────────────────────────

class _BackendShim:
    """``cpp._backend.vram_mb()`` as the manager reads it (frlp)."""

    def __init__(self, owner: CppProcessBackend) -> None:
        self._owner = owner

    def vram_mb(self) -> int:
        return self._owner._vram_mb


class CppProcessBackend:
    """A GaiaCppBackendAdapter living in a child process."""

    def __init__(self, _factory: str = _DEFAULT_FACTORY, **kwargs: Any) -> None:
        self._kwargs = kwargs
        self.model_path = kwargs.get("model_path")
        self.tier = kwargs.get("tier")
        self._authkey = secrets.token_bytes(32)
        self._dir = tempfile.mkdtemp(prefix="gaia_cpp_")
        self._address = os.path.join(self._dir, "sock")
        self._local = threading.local()
        self._closed = False

        ctx = mp.get_context("spawn")  # never fork the manager's threads
        ready, child_end = ctx.Pipe(duplex=False)
        self._proc = ctx.Process(target=_child_main, name="gaia-cpp-gpu",
                                 args=(self._address, self._authkey, _factory, kwargs, child_end), daemon=True)
        self._proc.start()
        child_end.close()
        try:
            if not ready.poll(LOAD_TIMEOUT_S):
                raise RuntimeError(f"gaia_cpp child did not load within {LOAD_TIMEOUT_S:.0f}s")
            try:
                status, payload = ready.recv()
            except EOFError:
                self._proc.join(5)
                raise RuntimeError(f"gaia_cpp child died while loading (exit {self._proc.exitcode})")
            if status != "ready":
                raise RuntimeError(f"gaia_cpp child failed to load:\n{payload}")
        except BaseException:
            self._kill()
            raise
        finally:
            ready.close()
        self._vram_mb = int(self._getattr("vram_mb"))
        # 995m.3: the child decodes this many requests together; the manager's
        # streaming route lets that many in (each call is its own connection).
        try:
            self.slots = max(1, int(self._getattr("slots")))
        except Exception:  # a child adapter from before slots
            self.slots = 1
        self.stream_gate = threading.BoundedSemaphore(self.slots) if self.slots > 1 else None
        self._backend = _BackendShim(self)
        logger.info("gaia_cpp loaded in child pid %s (%d MB GPU): %s",
                    self._proc.pid, self._vram_mb, self.model_path)

    # ── plumbing ──
    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def alive(self) -> bool:
        return not self._closed and self._proc is not None and self._proc.is_alive()

    def _connect(self):
        if not self.alive:
            raise RuntimeError("gaia_cpp child is not running")
        try:
            return Client(self._address, family="AF_UNIX", authkey=self._authkey)
        except (OSError, EOFError) as e:
            raise RuntimeError(f"gaia_cpp child unreachable: {e}") from e

    def _request(self, kind: str, name: str, args=(), kw=None, write_fn=None):
        continuity = getattr(self._local, "continuity", None) if name in _CONTINUITY else None
        conn = self._connect()
        try:
            conn.send((kind, name, tuple(args), dict(kw or {}), continuity))
            write_error: BaseException | None = None
            while True:
                try:
                    status, payload = conn.recv()
                except (EOFError, OSError) as e:
                    raise RuntimeError(f"gaia_cpp child died during {name}") from e
                if status == "chunk":
                    if write_fn is not None and write_error is None:
                        try:
                            write_fn(payload)
                        except BaseException as e:  # noqa: BLE001 - client went away: drain, then raise
                            write_error = e
                    continue
                if status == "ok":
                    if write_error is not None:
                        raise write_error
                    return payload
                raise RuntimeError(f"gaia_cpp.{name} failed in child: {payload}")
        finally:
            conn.close()

    def _call(self, name: str, *args, **kw):
        return self._request("call", name, args, kw)

    def _getattr(self, name: str):
        return self._request("getattr", name)

    # ── the adapter's surface, as the manager uses it ──
    @property
    def _lora_path(self) -> str | None:
        return self._getattr("_lora_path")

    def continuity_request(self, on: bool) -> None:
        self._local.continuity = bool(on)

    def stream_to_writer(self, *args, write_fn=None, **kw) -> None:
        return self._request("call", "stream_to_writer", args, kw, write_fn=write_fn)

    def complete_to_writer(self, *args, write_fn=None, **kw) -> None:
        return self._request("call", "complete_to_writer", args, kw, write_fn=write_fn)

    def __getattr__(self, name: str):
        # Plain calls: health, mtp_stats, kv_stats, clear_kv, save_kv, load_kv,
        # export_context, save_continuity, restore_continuity, generate_json,
        # read_hidden, complete_json, load_adapter, unload_adapter.
        if name.startswith("__") or name in ("_kwargs", "_proc", "_local", "_closed",
                                             "_address", "_authkey", "_dir", "_vram_mb", "_backend"):
            raise AttributeError(name)
        return lambda *a, **k: self._call(name, *a, **k)

    def close(self) -> None:
        """End the child; its exit releases all of its GPU memory, context included."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None and proc.is_alive():
            try:
                c = Client(self._address, family="AF_UNIX", authkey=self._authkey)
                c.send(None)
                c.recv()
                c.close()
            except (OSError, EOFError):
                pass
            proc.join(STOP_TIMEOUT_S)
        self._kill()
        logger.info("gaia_cpp child stopped: %s", self.model_path)

    def _kill(self) -> None:
        proc = self._proc
        if proc is not None and proc.is_alive():
            logger.warning("gaia_cpp child pid %s did not stop; killing", proc.pid)
            proc.kill()
            proc.join(5)
        try:
            if os.path.exists(self._address):
                os.unlink(self._address)
            os.rmdir(self._dir)
        except OSError:
            pass
