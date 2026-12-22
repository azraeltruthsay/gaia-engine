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
