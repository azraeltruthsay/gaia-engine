"""While the worker generates, /status and /model/info are answered from the
last answer it gave, not queued behind the generation."""
import json

from gaia_engine.manager import EngineManager


class _Alive:
    pid = 1

    def poll(self):
        return None


def _mgr():
    m = EngineManager.__new__(EngineManager)
    import threading
    m._lock = threading.Lock()
    m._cpp_backend = None
    m.worker_process = _Alive()
    m.worker_port = 9999
    m.backend, m.device, m.model_path = "engine", "cuda", "/models/prime-nf4"
    m._active_inference_count = 0
    m.asked = []

    def proxy(method, path, headers):
        m.asked.append(path)
        return 200, {}, json.dumps({"vram_mb": 4600, "model": "/models/prime-nf4", "path": path}).encode()
    m.proxy_to_worker = proxy
    return m


def test_idle_status_asks_the_worker_and_keeps_its_answer():
    m = _mgr()
    data = m.status_response()
    assert data["vram_mb"] == 4600 and data["managed"] is True and m.asked == ["/status"]


def test_busy_status_comes_from_the_last_answer_without_asking():
    m = _mgr()
    m.status_response()
    m.model_info_response()
    m._active_inference_count = 1
    data = m.status_response()
    info = m.model_info_response()
    assert m.asked == ["/status", "/model/info"]       # nothing more reached the worker
    assert data["vram_mb"] == 4600 and data["source"] == "manager" and data["active_inference"] == 1
    assert info["path"] == "/model/info" and info["source"] == "manager"


def test_busy_with_no_answer_yet_is_synthesized_not_queued():
    m = _mgr()
    m._active_inference_count = 2
    data = m.status_response()
    assert m.asked == [] and data["model_loaded"] is True and data["device"] == "cuda"


def test_a_new_worker_never_inherits_the_old_answer():
    m = _mgr()
    m.status_response()
    m._cleanup_worker_state()
    assert "_worker_view_cache" not in m.__dict__
