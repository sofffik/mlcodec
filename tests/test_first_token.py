"""Check the serving helpers independently of the benchmark's references."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from mlcodec_first_token import prefill, FirstTokenGraph
from mlcodec_versions import VersionStore


class ToyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(8, 8, dtype=torch.float16)
        with torch.no_grad():
            self.table.weight.copy_(torch.eye(8))

    def forward(self, input_ids, *, use_cache, logits_to_keep=0):
        assert use_cache
        return SimpleNamespace(logits=self.table(input_ids)[:, -logits_to_keep:],
                               past_key_values=input_ids.clone())


def test_fresh_prefill_returns_one_position_and_preserves_context():
    model = ToyLM().eval()
    ids = torch.tensor([[1, 4, 3, 5]])
    normal = model(ids, use_cache=True)
    fast = prefill(model, ids)
    assert fast.logits.shape == (1, 1, 8)
    assert torch.equal(fast.logits, normal.logits[:, -1:])
    assert torch.equal(fast.past_key_values, ids)
    with pytest.raises(ValueError, match="fresh KV"):
        prefill(model, ids, past_key_values=fast.past_key_values)
    with pytest.raises(ValueError, match="CUDA"):
        FirstTokenGraph(model, ids)


def test_llama_prefill_matches_full_prompt():
    hf = pytest.importorskip("transformers")
    cfg = hf.LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = hf.AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.tensor([[1, 3, 6, 7]])
    output = prefill(model, ids)
    assert output.past_key_values.get_seq_length() == ids.shape[1]
    full = model(input_ids=ids, use_cache=True)
    torch.testing.assert_close(output.logits[:, -1], full.logits[:, -1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replays_updated_weights_and_prompt():
    model = ToyLM().eval().cuda()
    store = VersionStore(model)
    w = model.table.weight.detach().cpu()
    for name, offset in (("a", 1), ("b", 2)):
        store.add(name, {"table.weight": w.roll(offset, 1)})
    store.add_pair("a", "b")
    store.prepare_pair("a", "b")
    ids = torch.tensor([[0, 2]], device="cuda")
    graph = FirstTokenGraph(model, ids)
    first = graph(ids)
    store.use("b")
    assert graph(ids).item() == 4
    assert graph(ids + 1).item() == 5
    store.use("a")
    assert graph(ids + 1).item() == 4
    assert first.item() == 3
    with pytest.raises(ValueError, match="shape"):
        graph(ids[:, :1])
