"""Stand-in for GaiaCppBackendAdapter, run in the child by test_cpp_process."""
import os
import threading
import time


class _Backend:
    def vram_mb(self):
        return 4321


class FakeAdapter:
    def __init__(self, model_path, n_gpu_layers=0, fail=False, **kw):
        if fail:
            raise RuntimeError("cannot load " + model_path)
        self.model_path = model_path
        self._backend = _Backend()
        self._lora_path = None
        self._ctx = threading.local()

    def health(self):
        return {"status": "ok", "pid": os.getpid()}

    def continuity_request(self, on):
        self._ctx.continuity = bool(on)

    def generate_json(self, messages, max_tokens=8, **kw):
        return {"text": messages[-1]["content"], "continuity": getattr(self._ctx, "continuity", False)}

    def stream_to_writer(self, messages, max_tokens=3, temperature=0.7, top_p=0.9,
                         session_id="", write_fn=None, repetition_penalty=1.0, **kw):
        for i in range(max_tokens):
            write_fn(f"data: {i} {getattr(self._ctx, 'continuity', False)}\n\n".encode())
        write_fn(b"data: [DONE]\n\n")

    def complete_to_writer(self, prompt, max_tokens=2, temperature=0.7, top_p=0.9,
                           write_fn=None, repetition_penalty=1.0):
        write_fn(prompt.encode())

    def slow(self, seconds):
        time.sleep(seconds)
        return "done"

    def load_adapter(self, path, scale=1.0):
        self._lora_path = path
        return True

    def boom(self):
        raise ValueError("bad")

    def crash(self):
        os._exit(7)
