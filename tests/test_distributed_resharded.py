"""CPU distributed validation: python tests/test_distributed_resharded.py.

Two gloo ranks write reshardable model/optimizer state from a DDP model; one
rank restores it into a plain model. This cannot validate CUDA/NCCL or FSDP
full-state dicts (broken for CPU in this local torch build), but it does
exercise real collectives, rank-0 gating and canonical FQN mapping.
"""
import os
import socket
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

from mlcodec import hooks


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _init(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["USE_LIBUV"] = "0"  # this local torch build has no libuv TCPStore
    torch.set_num_threads(1)
    torch.manual_seed(123)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def _close():
    dist.barrier()
    dist.destroy_process_group()


def _make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(6, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))


def _train(model, optimizer):
    x = torch.randn(4, 6)
    y = torch.randn(4, 4)
    optimizer.zero_grad()
    (model(x) - y).square().mean().backward()
    optimizer.step()


def _expected():
    """The same plain model/optimizer trained with the same seed and data."""
    torch.manual_seed(123)
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    _train(model, optimizer)
    options = StateDictOptions(full_state_dict=True, cpu_offload=False)
    return get_state_dict(model, optimizer, options=options)


def _norm(value):
    if isinstance(value, (list, tuple)):
        return tuple(_norm(v) for v in value)
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def _assert_state(got, want, label):
    assert set(got[0]) == set(want[0]), (label, "model keys")
    for name in want[0]:
        assert torch.equal(got[0][name], want[0][name]), (label, name)
    assert set(got[1]["state"]) == set(want[1]["state"]), (label, "optimizer keys")
    for name, state in want[1]["state"].items():
        for key, value in state.items():
            other = got[1]["state"][name][key]
            assert torch.is_tensor(other) == torch.is_tensor(value), (label, name, key)
            assert torch.equal(other, value), (label, name, key)
    assert _norm(got[1]["param_groups"]) == _norm(want[1]["param_groups"]), label


def _write(rank, world_size, port, directory):
    _init(rank, world_size, port)
    model = DDP(_make_model())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    _train(model, optimizer)

    result = hooks.save_resharded_state(
        model, optimizer, os.path.join(directory, "resharded.fdls"), threads=1)
    assert (result[0] > 0 and result[1] > 0) if rank == 0 else result == (0, 0), result
    _close()


def _read_plain(rank, world_size, port, directory):
    _init(rank, world_size, port)
    want = _expected()
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    hooks.load_resharded_state(
        model, optimizer, os.path.join(directory, "resharded.fdls"))
    options = StateDictOptions(full_state_dict=True, cpu_offload=False)
    _assert_state(
        get_state_dict(model, optimizer, options=options), want, "resharded read")
    _close()


def _read_plain_broadcast(rank, world_size, port, directory):
    _init(rank, world_size, port)
    want = _expected()
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    hooks.load_resharded_state(
        model, optimizer, os.path.join(directory, "resharded.fdls"),
        broadcast_from_rank0=True)
    options = StateDictOptions(full_state_dict=True, cpu_offload=False)
    _assert_state(
        get_state_dict(model, optimizer, options=options), want, "broadcast read")
    _close()


def run():
    if not dist.is_gloo_available():
        print("gloo unavailable; distributed tests skipped")
        return
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_write, args=(2, _free_port(), d), nprocs=2, join=True)
        path = os.path.join(d, "resharded.fdls")
        assert os.path.getsize(path) > 0

        # 2 writers -> 1 reader: gathered state lands in a plain model.
        mp.spawn(_read_plain, args=(1, _free_port(), d), nprocs=1, join=True)
        # Every rank reads, then DCP broadcasts from rank 0 to plain models.
        mp.spawn(_read_plain_broadcast, args=(2, _free_port(), d), nprocs=2, join=True)
    print("distributed resharded-state tests passed (CPU gloo)")


if __name__ == "__main__":
    run()
