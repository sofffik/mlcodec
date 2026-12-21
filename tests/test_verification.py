"""Active weights, recovery, CPU checksums and nested native decoding."""
import numpy as np
import pytest
import torch

import mlcodec_versions as v
from mlcodec_batching import VersionBatcher
from mlcodec_serving import prepare_serving


def store():
    model = torch.nn.Module()
    model.values = torch.nn.Parameter(torch.ones(8193, dtype=torch.bfloat16))
    model.extra = torch.nn.Parameter(torch.tensor([-0.], dtype=torch.float32))
    s = v.VersionStore(model.eval())
    for k in (1, 2):
        w = model.values.detach().clone()
        w.view(torch.int16)[k::11] += k
        s.add(k, {"values": w, "extra": torch.tensor([k + 0., 7., 8.])[::3]})
    s.add_pair(1, 2)
    return s


@pytest.mark.parametrize("name", [None, 1, 2])
@pytest.mark.parametrize("which", ["flat", "extra", "rebound"])
def test_reselecting_active_weights_verifies_and_blocks_bad_state(name, which, tmp_path):
    s = store()
    s.use(name)
    if which == "flat":
        s.flat[0] += 1
    elif which == "rebound":
        s.model.values.data = s.model.values.detach().clone()
    else:
        s.model.extra.data.fill_(0.)  # signed zero differs from the base
    with pytest.raises(v.VersionError, match="checksum mismatch"):
        s.use(name, verify=True)
    batcher = VersionBatcher(s, lambda *_: pytest.fail("ran on damaged weights"))
    for run in (lambda: s.use(name), lambda: s.use(None, verify=True),
                lambda: s.copy_to("cpu"), lambda: s.save(tmp_path / "bad.mlcv"),
                lambda: s.add(3, {}), lambda: batcher.run([(name, 0)])):
        with pytest.raises(v.VersionError, match="invalid model state"):
            run()


def test_bad_recovery_does_not_certify_a_damaged_base():
    s = store()
    s.use(1)
    s.flat[4] += 5
    with pytest.raises(v.VersionError, match="reload"):
        s.use(None, verify=True)
    with pytest.raises(v.VersionError, match="invalid model state"):
        s.use(None, verify=True)


def test_failed_partial_kernel_cannot_be_served(monkeypatch):
    s = store()
    def partial(flat, old, new):
        flat[0] = 0
        raise RuntimeError("interrupted")
    monkeypatch.setattr(v, "_switch", partial)
    with pytest.raises(RuntimeError, match="interrupted"):
        s.use(1)
    with pytest.raises(v.VersionError, match="invalid model state"):
        s.use(None)


def test_recoverable_failure_rechecks_base_and_remains_usable():
    s = store()
    s.use(1)
    s.versions[2]["check"] = (-1, -1)
    with pytest.raises(v.VersionError, match="checksum mismatch"):
        s.use(2, verify=True)
    assert s.current is None
    s.use(None, verify=True)
    assert torch.signbit(s.model.extra).all()
    s.use(1, verify=True)


def test_replica_checks_extra_parameters():
    s = store()
    policy = prepare_serving(s, [1,2,1], extra_model_bytes=18_000)
    name = policy.summary()["replicas"][0]
    policy.use(name, verify=True)
    policy.model.extra.data.add_(1)
    with pytest.raises(v.VersionError, match="checksum"):
        policy.use(name, verify=True)


def test_same_bits_stride_zero_empty_scalar_and_nan(monkeypatch):
    monkeypatch.setattr(v, "CH", 3)
    for x in [torch.tensor(float("nan")), torch.empty(0), torch.full((2, 5), float("nan")).T,
              torch.arange(4.)[::9], torch.ones(1).expand(5)]:
        assert v._same_bits(x, x.contiguous())
    assert not v._same_bits(torch.tensor(0.), torch.tensor(-0.))
    assert not v._same_bits(torch.ones(1), torch.ones(1, dtype=torch.int32))


@pytest.mark.parametrize("offset", [0, 250, 251, 2**36 + 17])
def test_column_reduction_matches_independent_sums(offset):
    rng = np.random.default_rng(317)
    for n in [0, 1, 3, 250, 251, 252, 502, 1024, 8191, 2**20 + 11]:
        x = rng.integers(0, 65536, size=n, dtype=np.uint16)
        weights = (np.arange(n, dtype=np.uint64) + offset) % 251 + 1
        assert v._checksum_np(x, offset) == (int(x.sum()), int((x * weights).sum()))
        if not offset:
            assert v._checksum_dev(torch.from_numpy(x.view(np.int16))) == v._checksum_np(x, 0)


@pytest.mark.parametrize("ladder", [(1,2,4,8), (2,8), (4,8)])
def test_nested_update_handles_empty_middle_and_ragged_block(ladder, monkeypatch):
    if not hasattr(v._native, "apply_delta"):
        pytest.skip("native extension required")
    monkeypatch.setattr(v, "CH", v.BLK)
    rng = np.random.default_rng(17)
    n = 3 * v.BLK + 77
    delta = rng.integers(-129, 130, size=n, dtype=np.int16)
    delta[v.BLK:2*v.BLK] = 0
    delta[::4096] = -32768
    levels = []
    tail = delta
    for width in ladder:
        count = np.count_nonzero(v._far(tail, width))
        codes, offs, rest = v._pack_level(tail, width, int(count))
        levels.append((width, tail.size, codes, offs))
        tail = rest
    rec = dict(levels=levels, top=tail)
    start = rng.integers(0, 65536, size=n, dtype=np.uint16)
    raw = start.copy()
    flat = torch.from_numpy(raw.view(np.int16))
    monkeypatch.setattr(v, "_host_chunks", lambda *_: pytest.fail("full decode"))
    v._switch_cpu(flat, None, rec)
    np.testing.assert_array_equal(raw, v._ordn(v._ordn(start) + delta.view(np.uint16)))
    v._switch_cpu(flat, rec, None)
    np.testing.assert_array_equal(raw, start)


def test_cpu_fp32_only_update_skips_main_buffer(monkeypatch):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.ones(8192, dtype=torch.float16))
    model.bias = torch.nn.Parameter(torch.ones(1))
    s = v.VersionStore(model)
    s.add("same", {}, verify=False)
    s.add("other", {"bias": torch.tensor([3.])}, verify=False)
    monkeypatch.setattr(v, "_host_chunks", lambda *_: pytest.fail("redundant weight decode"))
    monkeypatch.setattr(v, "_native", None)
    for key, bias in [("same", 1), ("other", 3), (None, 1)]:
        s.use(key, verify=True)
        assert s.model.bias.item() == bias
