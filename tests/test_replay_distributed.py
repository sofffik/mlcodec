"""Run identical recovery scenarios on two actual PyTorch DDP processes."""
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlcodec.replay import TrainingState
from mlcodec.replay.distributed import DistributedReplay, DistributedReplayError

try:
    import torch
    import torch.distributed as dist
except ImportError:
    dist = None


def _register_test_group():
    """Synchronous two-peer CPU test transport for hosts without Gloo network access."""
    class FileGroup(dist.ProcessGroup):
        def __init__(self, store, rank, size, timeout):
            super().__init__(rank, size)
            self.store = store
            self.store.set_timeout(timeout)
            self.counter = 0

        def getBackendName(self):
            return "testfile"

        def exchange(self, tensor):
            self.counter += 1
            prefix = "collective%d/" % self.counter
            self.store.set(prefix + str(self.rank()), tensor.detach().contiguous().numpy().tobytes())
            return [torch.frombuffer(bytearray(self.store.get(prefix + str(i))),
                                     dtype=tensor.dtype).reshape_as(tensor) for i in range(self.size())]

        @staticmethod
        def done(tensors):
            future = torch.futures.Future()
            future.set_result(tensors)
            return torch._C._distributed_c10d._create_work_from_future(future)

        def allgather(self, outputs, inputs, opts=None):
            for out, src in zip(outputs[0], self.exchange(inputs[0])):
                out.copy_(src)
            return self.done(outputs[0])

        def broadcast(self, tensors, opts):
            for tensor in tensors:
                tensor.copy_(self.exchange(tensor)[opts.rootRank])
            return self.done(tensors)

        def allreduce(self, tensors, opts):
            for tensor in tensors:
                tensor.copy_(torch.stack(self.exchange(tensor)).sum(0))
            return self.done(tensors)

    dist.Backend.register_backend("testfile", FileGroup, devices=["cpu"])


def _scenario(root, rank):
    def build():
        torch.manual_seed(834 + rank)
        model = torch.nn.parallel.DistributedDataParallel(
            torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Dropout(0.2)))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        return model, opt

    def backward():
        opt.zero_grad(set_to_none=True)
        x = torch.randn(7, 3) + rank
        model(x).square().mean().backward()

    def resume(branch="main"):
        return DistributedReplay.resume(root, opt, model.named_parameters(),
                                        training=TrainingState(model), branch=branch, threads=1)

    def reject(writer):
        with unittest.TestCase().assertRaises(DistributedReplayError):
            writer.record()
        with unittest.TestCase().assertRaisesRegex(DistributedReplayError, "resume"):
            writer.record()

    model, opt = build()
    history = DistributedReplay.create(root, opt, model.named_parameters(),
                                       training=TrainingState(model), threads=1)
    for step in (1, 2):
        backward()
        assert history.record(metrics={"rank": rank}) == step
    rng = torch.get_rng_state()
    model, opt = build()
    history = resume()
    assert (history.step, history.name) == (2, "main")
    assert history.local.metrics() == {"rank": rank}
    assert torch.equal(torch.get_rng_state(), rng)

    # Fail one disk after backward. The other rank may already have committed.
    backward()
    fail = patch.object(history.local._store, "append", side_effect=OSError("disk full"))
    with (fail if rank else nullcontext()):
        reject(history)
    assert history.step == 2 and history.local.head == (2 if rank else 3)
    history = resume()
    assert history.name.startswith("ddp-recovery-")
    assert history.recovery.requested_step == 3 and history.step == 2
    assert torch.equal(torch.get_rng_state(), rng)
    backward()
    history.record()
    if not rank:
        assert history.local.diff(3, 3, other_branch="main")["changed"] == 0

    # Both histories decode, but only one worker changed the learning rate.
    branch = history.name
    backward()
    if rank:
        opt.param_groups[0]["lr"] = 0.02
    reject(history)
    assert history.local.head == 4 and history.step == 3
    history = resume(branch)
    assert history.step == 3 and history.name != branch
    assert opt.param_groups[0]["lr"] == 0.01
    backward()
    assert history.record() == 4
    assert all(row["valid"] for row in history.local.verify())

    # Damage one rank's file. Preserve all source tips.
    if rank:
        history.local._store._path(history.local._cursor[1], False).unlink()
    source = history.name
    history = resume(source)
    assert history.step == 3 and history.name != source
    assert history.local.branches()[source] == 4

    # Incompatible startup metadata on one worker must reject the whole job.
    if rank:
        with history.local._store.transaction(write=True) as db:
            db.execute("UPDATE distributed_replay SET world_size=3")
    with unittest.TestCase().assertRaisesRegex(DistributedReplayError, "verify failed on ranks"):
        resume(source)

    # Reject mismatched initial weights without accepting any common state.
    if rank:
        with torch.no_grad():
            next(model.parameters()).add_(1)
    split = root.parent / "mismatch"
    with unittest.TestCase().assertRaisesRegex(DistributedReplayError, "disagree"):
        DistributedReplay.create(split, opt, model.named_parameters())
    with unittest.TestCase().assertRaisesRegex(DistributedReplayError, "no common verified"):
        DistributedReplay.resume(split, opt, model.named_parameters())


def _worker(root, rank, backend):
    torch.set_num_threads(1)
    if backend == "testfile":
        _register_test_group()
    try:
        dist.init_process_group(backend, init_method=(root / "init").as_uri(), rank=rank,
                                world_size=2, timeout=timedelta(seconds=15))
    except RuntimeError as exc:
        if backend == "gloo" and "Operation not permitted" in str(exc):
            sys.exit(77)
        raise
    try:
        _scenario(root / "run", rank)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist and dist.is_available(), "requires torch.distributed")
class TestDistributed(unittest.TestCase):
    def test_requires_initialized_group(self):
        if not dist.is_initialized():
            with self.assertRaisesRegex(RuntimeError, "initialize"):
                DistributedReplay.create(".", None)

    def _launch(self, backend):
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            if backend == "gloo" and sys.platform.startswith("linux"):
                env["GLOO_SOCKET_IFNAME"] = "lo"
            workers = []
            try:
                deadline = monotonic() + 80
                for rank in range(2):
                    workers.append(subprocess.Popen(
                        [sys.executable, str(Path(__file__).resolve()), "--worker", root, str(rank), backend],
                        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
                logs = [p.communicate(timeout=max(1, deadline - monotonic()))[0] for p in workers]
            finally:
                for p in workers:
                    if p.poll() is None:
                        p.kill()
                        p.communicate()
            if all(p.returncode == 77 for p in workers):
                self.skipTest("Gloo cannot access local network interfaces on this host")
            self.assertEqual([p.returncode for p in workers], [0, 0], "\n".join(logs))

    def test_file_store_ddp(self):
        if not hasattr(torch._C._distributed_c10d, "_create_work_from_future"):
            self.skipTest("test-only process group requires Torch future support")
        self._launch("testfile")

    def test_gloo_ddp(self):
        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        self._launch("gloo")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        unittest.main()
