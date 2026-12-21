"""A prepared serving replica owns its weights, active pair and device cache."""
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from mlcodec_versions import VersionError, VersionStore


class TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.eye(16, dtype=torch.float16))
        self.alias = self.embedding
        self.head = nn.Linear(16, 16, bias=False)
        self.head.weight = self.embedding.weight
        self.shift = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(16))
        self.register_buffer("offset", torch.arange(16).float(), persistent=False)
        self.offset_alias = self.offset

    def forward(self, ids):
        return self.head(self.alias(ids)).float() + self.shift.float() + self.bias + self.offset_alias


def host_store(limit=None):
    store = VersionStore(TiedModel().eval(), cache_bytes=limit)
    for i in (1, 2, 3):
        w = torch.eye(16, dtype=torch.float16)
        w[0, 0] += i
        shift = torch.zeros(16, dtype=torch.bfloat16)
        shift[1] = i
        store.add(i, {"embedding.weight": w, "shift": shift, "bias": torch.full((16,), float(i))},
                  verify=False)
    return store


@torch.no_grad()
def check(store, name):
    assert store.current == name
    i = name or 0
    expected = torch.arange(16).float() + i
    expected[0] += (i + 1) ** 2
    expected[1] += i
    assert torch.equal(store.model(torch.tensor([0], device=store.device))[0].cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("limit", [None, 48])
def test_copy_prepared_pair_preserves_aliases_and_independent_switching(device, limit):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    host = host_store(limit)
    host.add_pair(1, 2)
    host.prepare_pair(2, 1)
    original = host.cache_info()
    with torch.inference_mode():
        replica = host.copy_to(device)
    model = replica.model
    assert model is not host.model and not model.training
    assert model.alias is model.embedding
    assert model.head.weight is model.embedding.weight
    assert model.offset is model.offset_alias and "offset" not in model.state_dict()
    assert not model.head.weight.requires_grad and model.shift.requires_grad
    assert replica.device == replica.flat.device and replica.device.type == device
    for p in (model.head.weight, model.shift):
        assert p.untyped_storage().data_ptr() == replica.flat.data_ptr()
    for p, source in zip([*model.parameters(), *model.buffers()],
                         [*host.model.parameters(), *host.model.buffers()]):
        assert p.device == replica.device
        assert p.device != source.device or p.data_ptr() != source.data_ptr()
    for key in ("resident_pairs", "resident_versions", "resident_bytes", "packed_bytes", "limit_bytes"):
        assert replica.cache_info()[key] == original[key]
    check(replica, 2)
    replica.use(1, verify=True)
    check(replica, 1)
    assert replica.cache_info()["resident_pairs"] == [(1, 2)]
    replica.remove_pair(1, 2)
    for name in (3, None):
        replica.use(name, verify=True)
        check(replica, name)
    assert host.cache_info() == original
    check(host, 2)
    host.use(1, verify=True)
    check(host, 1)
    check(replica, None)


def test_copied_lru_keeps_recency_and_evicts_only_from_replica():
    # Each version is 34 mask bytes, one int32 offset and two int16 literals.
    host = host_store(limit=2 * 42)
    for name in (3, None, 1, None):
        host.use(name)
    before = host.cache_info()
    replica = host.copy_to("cpu")
    replica.use(2, verify=True)
    check(replica, 2)
    assert set(replica.cache_info()["resident_versions"]) == {1, 2}
    assert replica.cache_info()["resident_bytes"] == 84
    assert host.cache_info() == before
    check(host, None)


def test_failed_pair_switch_rolls_back_to_original_base_on_replica_only():
    host = host_store(limit=48)
    host.add_pair(1, 2)
    host.prepare_pair(1, 2)
    replica = host.copy_to("cpu")
    replica.versions[2]["check"] = (-1, -1)
    with pytest.raises(VersionError, match="checksum mismatch"):
        replica.use(2, verify=True)
    check(replica, None)
    assert not replica.cache_info()["resident_pairs"]
    check(host, 1)
    host.use(2, verify=True)
    check(host, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_copy_peak_excludes_a_second_flat_and_cold_streams():
    model = nn.Module()
    model.w = nn.Parameter(torch.ones(1 << 22, dtype=torch.float16))
    host = VersionStore(model)
    # The two ordinary deltas are each as large as the whole model.
    w = torch.zeros_like(model.w)
    host.add("a", {"w": w}, verify=False)
    w[0] = 1
    host.add("b", {"w": w}, verify=False)
    pair = host.add_pair("a", "b")
    host.prepare_pair("b", "a")
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    replica = host.copy_to("cuda")
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak <= model.w.nbytes + pair["bytes"] + 2**20  # allocator rounding
    assert replica.cache_info()["resident_bytes"] == pair["bytes"]
    assert torch.equal(replica.model.w.cpu(), w)
