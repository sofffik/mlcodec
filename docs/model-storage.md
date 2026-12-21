# Model weights and training checkpoints

Choose a reference that the reader will still have when it is time to restore.

| Data | What to save | What to keep |
|---|---|---|
| One Safetensors file | A standalone archive | The archive and original file digest |
| Many fine-tunes of one base | One delta per fine-tune | The exact base, deltas and digests |
| Training states saved in order | A full checkpoint, then a chain of deltas | The full checkpoint and each intervening delta |
| Multiple GGUF variants | A [GGUF repository archive](gguf.md) | The archive and any external references listed in it |

## Check a Safetensors file before committing to storage

Install in a fresh environment with `python -m pip install mlcodec`. The 0.2.12 source distribution compiles native code. See the [installation guide](../GUIDE.md) and [commercial terms](../COMMERCIAL.md).

Run these commands from a directory containing your files. `check` performs a temporary round trip and compares the SHA-256 digests of both complete files. Allow disk space for the compressed file and a restored copy.

```bash
mlcodec check fine.safetensors
mlcodec check fine.safetensors -b base.safetensors
mlcodec check fine.safetensors -b base.safetensors --compact
```

Choose the first command for a standalone test. The second and third measure what each extra version costs if you already store the base. Compare both encoded size and restore throughput. Use the [benchmark guide](../benchmarks/README.md) to count total storage.

## Save and restore a fine-tune

Use fresh output names. Omit `-b base.safetensors` from **both** commands for a standalone file.

```bash
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt
mlcodec decompress fine.fdlt -b base.safetensors -o restored.safetensors
python -c "import filecmp, sys; sys.exit(0 if filecmp.cmp('fine.safetensors', 'restored.safetensors', shallow=False) else 1)"
```

The comparison exits with status 0 if all bytes match. Keep the original file digest alongside the archive. The [verified file example](../examples/safetensors_exact.py) also covers the Safetensors header. Identify the base by content digest and revision so a later update cannot silently change which file you select.

## Resume PyTorch training

Install `python -m pip install "mlcodec[torch]"` in your training environment. The following fragment assumes an existing model, optimizer and training function. Each call captures the state immediately after an update.

```python
import mlcodec
from mlcodec.torch_ckpt import TorchCheckpointWriter

with TorchCheckpointWriter() as writer:
    for step in (1, 2):
        train_step()
        writer.save(f"step-{step}.fdlt", {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
        })

first = mlcodec.torch_load("step-1.fdlt", map_location="cpu")
second = mlcodec.torch_load("step-2.fdlt", prev=first, map_location="cpu")
model.load_state_dict(second["model"])
optimizer.load_state_dict(second["optimizer"])
```

For a reproducible training restart, also record any scheduler, scaler, random generator and data-loader state your job requires. Save periodic independent checkpoints by starting a fresh writer. Test recovery from a clean directory before applying retention rules. Removing a required predecessor breaks subsequent restores.

If RAM is tight, pass `ref_dir` pointing to local scratch storage. The writer deletes its scratch reference when closed. Keep the saved checkpoint files separately. See the [API](API.md) for memory trade-offs and [experiments](experiments.md) for replay of individual optimizer steps.
