"""SAE atlas fidelity and the top-k round trip (hglq)."""
import json

import pytest

torch = pytest.importorskip("torch")

from gaia_engine.sae_trainer import SAETrainer  # noqa: E402


def test_fidelity_and_topk_round_trip(tmp_path):
    torch.manual_seed(0)
    t = SAETrainer(model=None, tokenizer=None, device="cpu")
    # activations with low-rank structure, so an SAE can rebuild them
    basis = torch.randn(16, 64)
    mk = lambda n: [torch.randn(n, 16).relu() @ basis]
    t.activations = {3: mk(2000)}
    t.train_sae(layers=[3], num_features=128, lr=1e-3, epochs=30, batch_size=256, top_k=8)
    d = str(tmp_path); t.save_atlas(d)
    u = SAETrainer(model=None, tokenizer=None, device="cpu"); u.load_atlas(d)
    assert u.saes[3].k == 8, u.saes[3].k
    u.activations = {3: mk(500)}
    same = u.fidelity()["layers"][3]
    u.activations = {3: [torch.randn(500, 64) * 3 + 2]}
    other = u.fidelity()["layers"][3]
    assert same["fve"] > 0.5 and other["fve"] < same["fve"] and other["drift"] > same["drift"]
    assert same["l0"] <= 8
    # old atlas: no k in the layer file, k named in analysis.json
    ck = torch.load(f"{d}/layer_3.pt"); ck.pop("k"); torch.save(ck, f"{d}/layer_3.pt")
    json.dump({"training_results": {"3": {"top_k": 8}}}, open(f"{d}/analysis.json", "w"))
    v = SAETrainer(model=None, tokenizer=None, device="cpu"); v.load_atlas(d); assert v.saes[3].k == 8


class _Tok:
    """Characters as tokens: enough to check which positions are kept."""
    def encode(self, text, return_tensors=None):
        ids = [ord(c) for c in text]
        return torch.tensor([ids]) if return_tensors == "pt" else ids


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids, output_hidden_states=True):
        h = ids.float().unsqueeze(-1).repeat(1, 1, 4)
        return type("Out", (), {"hidden_states": (h, h)})()


def test_shared_system_prefix_kept_once(monkeypatch):
    import gaia_engine.core as core

    class Fmt:
        def __init__(self, tok): pass
        def format_system(self, s): return f"<S>{s}</S>"
        def format_message(self, role, m): return f"<U>{m}</U>"
        def assistant_prefix(self, enable_thinking=True): return "<A>"
    monkeypatch.setattr(core, "ChatFormatter", Fmt)
    t = SAETrainer(_Model(), _Tok(), device="cpu")
    sysp = "You are GAIA."
    n_prefix = len(f"<S>{sysp}</S>\n")
    stats = t.record_activations(["one", "two", "three"], layers=[1], system_prompt=sysp)
    lens = [a.shape[0] for a in t.activations[1]]
    full = [len(f"<S>{sysp}</S>\n<U>{p}</U>\n<A>") for p in ("one", "two", "three")]
    assert lens == [full[0], full[1] - n_prefix, full[2] - n_prefix]
    assert stats["shared_prefix_tokens_skipped"] == 2 * n_prefix
    t.record_activations(["one", "two"], layers=[1], system_prompt=sysp, shared_prefix_once=False)
    assert [a.shape[0] for a in t.activations[1]] == full[:2]


def test_token_cap_samples_the_same_positions_at_every_layer(monkeypatch):
    import gaia_engine.core as core

    class Fmt:
        def __init__(self, tok): pass
        def format_system(self, s): return f"<S>{s}</S>"
        def format_message(self, role, m): return f"<U>{m}</U>"
        def assistant_prefix(self, enable_thinking=True): return "<A>"
    monkeypatch.setattr(core, "ChatFormatter", Fmt)
    t = SAETrainer(_Model(), _Tok(), device="cpu")
    long_text = "abcdefghijklmnopqrstuvwxyz" * 4
    t.record_activations([long_text, long_text], layers=[0, 1], system_prompt="S", max_tokens_per_prompt=10)
    assert [a.shape[0] for a in t.activations[1]] == [10, 10]
    assert torch.equal(t.activations[0][1], t.activations[1][1])   # same positions at each layer
    short = SAETrainer(_Model(), _Tok(), device="cpu")
    short.record_activations(["ab"], layers=[1], system_prompt="S", max_tokens_per_prompt=500)
    assert short.activations[1][0].shape[0] == len("<S>S</S>\n<U>ab</U>\n<A>")


def test_massive_tokens_left_out_and_set_aside_the_same_way(tmp_path):
    torch.manual_seed(1)
    basis = torch.randn(16, 64)
    acts = torch.randn(3000, 16).relu() @ basis
    acts[::100] *= 200                                  # 30 massive-activation tokens
    t = SAETrainer(model=None, tokenizer=None, device="cpu")
    t.activations = {2: [acts]}
    t.train_sae(layers=[2], num_features=128, lr=1e-3, epochs=20, batch_size=256, top_k=8, outlier_ratio=10)
    t.save_atlas(str(tmp_path))
    u = SAETrainer(model=None, tokenizer=None, device="cpu")
    u.load_atlas(str(tmp_path))
    assert u.saes[2]._norm_cut is not None
    u.activations = {2: [acts]}
    r = u.fidelity()["layers"][2]
    assert r["massive_set_aside"] == 30 and r["fve"] > 0.5


def test_a_reply_is_recorded_as_her_turn(monkeypatch):
    import gaia_engine.core as core
    seen = []

    class Fmt:
        def __init__(self, tok): pass
        def format_system(self, s): return f"<S>{s}</S>"
        def format_message(self, role, m): return f"<{role}>{m}</{role}>"
        def assistant_prefix(self, enable_thinking=True): return "<A>"
    monkeypatch.setattr(core, "ChatFormatter", Fmt)

    class Tok(_Tok):
        def encode(self, text, return_tensors=None):
            seen.append(text)
            return super().encode(text, return_tensors)
    t = SAETrainer(_Model(), Tok(), device="cpu")
    t.record_activations([{"user": "hi", "reply": "hello"}], layers=[1], system_prompt="S")
    assert seen[-1] == "<S>S</S>\n<user>hi</user>\n<assistant>hello</assistant>"
