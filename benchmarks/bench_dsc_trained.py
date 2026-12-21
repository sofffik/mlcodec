"""Train a tiny next-byte predictor and time scoring successive versions of code.

The predictor learns from separate files. It scores the probability of the
actual byte given the preceding 16 bytes. A code review bot could use these
scores to flag surprising edits. This benchmark does not detect bugs.
"""
import argparse
import csv
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.dsc_attention import equal_prefix, history_pairs, matching_runs  # noqa: E402

WINDOW = 16
TRAIN = ("src_c/fdlr.c", "src_c/replay.c", "mlcodec/ints.py", "mlcodec/rules.py",
         "mlcodec/st.py", "mlcodec/hooks.py", "mlcodec/integrations.py", "mlcodec/replay.py")


def initialise(rng, dim=24):
    """Learn query, key, value and residual embeddings, position biases and a readout."""
    return [rng.normal(0, 0.2, (256, dim)) for _ in range(4)] + [
        np.zeros((256, WINDOW)), rng.normal(0, 0.1, (dim, 256)), np.zeros(256)]


def softmax(logits):
    exps = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def forward(params, x):
    q, k, v, residual, relative, out, bias = params
    last = x[:, -1]
    scores = np.einsum("bd,btd->bt", q[last], k[x]) / np.sqrt(q.shape[1])
    weights = softmax(scores + relative[last])
    hidden = np.tanh(residual[last] + np.einsum("bt,btd->bd", weights, v[x]))
    return softmax(hidden @ out + bias), hidden, weights


def gradients(params, x, target):
    q, k, v, _, _, out, _ = params
    last = x[:, -1]
    delta, h, w = forward(params, x)
    delta[np.arange(len(x)), target] -= 1
    delta /= len(x)
    dh = (delta @ out.T) * (1 - h * h)
    dw = np.einsum("bd,btd->bt", dh, v[x])
    ds = w * (dw - (w * dw).sum(axis=1, keepdims=True))
    scaled = ds / np.sqrt(q.shape[1])
    dq, dk, dv, dr, db = [np.zeros_like(p) for p in params[:5]]
    np.add.at(dq, last, np.einsum("bt,btd->bd", scaled, k[x]))
    np.add.at(dk, x, scaled[:, :, None] * q[last, None, :])
    np.add.at(dv, x, w[:, :, None] * dh[:, None, :])
    np.add.at(dr, last, dh)
    np.add.at(db, last, ds)
    return dq, dk, dv, dr, db, h.T @ delta, delta.sum(axis=0)


def train(steps=1200):
    """Adam with fixed settings. No examples from the six evaluation paths."""
    rng = np.random.default_rng(42)
    params = initialise(rng)
    corpus = [np.frombuffer((ROOT / path).read_bytes(), np.uint8) for path in TRAIN]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for step in range(1, steps + 1):
        data = corpus[rng.integers(len(corpus))]
        rows = rng.integers(WINDOW, len(data), size=256)
        x = data[rows[:, None] + np.arange(-WINDOW, 0)]
        for i, g in enumerate(gradients(params, x, data[rows])):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= 0.01 * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params


def bigram_predictions():
    """Predict the most frequent successor of the preceding byte in the training files."""
    counts = np.zeros((256, 256), dtype=np.int64)
    for path in TRAIN:
        data = np.frombuffer((ROOT / path).read_bytes(), np.uint8)
        np.add.at(counts, (data[:-1], data[1:]), 1)
    return counts.argmax(axis=1)


def score(params, data, previous=None, method="full"):
    """Return predicted bytes and negative log probabilities from position WINDOW."""
    if len(data) <= WINDOW:
        raise ValueError("need at least 17 bytes")
    x = np.frombuffer(data, np.uint8)
    result = np.empty((len(x) - WINDOW, 2))
    if method == "full":
        rows = np.arange(WINDOW, len(x))
    else:
        original, cache = previous
        prefix = equal_prefix(np.frombuffer(original, np.uint8), x)
        kept = max(prefix - WINDOW, 0)
        result[:kept] = cache[:kept]
        if method == "prefix":
            rows = np.arange(kept + WINDOW, len(x))
        elif method == "local":
            needed = np.ones(len(result), dtype=bool)
            needed[:kept] = False
            # Reusing a loss requires matching both its context and the target byte.
            for start, end, offset in matching_runs(original, data, prefix, WINDOW + 1):
                stop = end - WINDOW
                result[start:stop] = cache[start + offset:stop + offset]
                needed[start:stop] = False
            rows = np.flatnonzero(needed) + WINDOW
        else:
            raise ValueError("unknown method")
    for start in range(0, len(rows), 2048):
        r = rows[start:start + 2048]
        contexts = x[r[:, None] + np.arange(-WINDOW, 0)]
        probs = forward(params, contexts)[0]
        result[r - WINDOW, 0] = probs.argmax(axis=1)
        result[r - WINDOW, 1] = -np.log(probs[np.arange(len(r)), x[r]])
    return result


def benchmark(pairs, output):
    start = perf_counter()
    params = train()
    print(f"Trained {sum(p.size for p in params)} parameters in {perf_counter()-start:.2f} s", file=sys.stderr)
    baseline = bigram_predictions()
    writer = csv.writer(output, lineterminator="\n")
    methods = ("full", "prefix", "local")
    writer.writerow(["path", "revision", "targets", "correct", "sum_nll", "old_s"] +
                    [f"{m}_{i+1}_s" for m in methods for i in range(3)])
    totals = dict.fromkeys(methods, 0.0)
    targets = correct = wins = baseline_correct = 0
    nll = old_time = 0.0
    for index, (path, revision, old, new) in enumerate(pairs):
        start = perf_counter()
        previous = old, score(params, old)
        old_s = perf_counter() - start
        old_time += old_s
        if index == 0:
            for method in methods:
                score(params, new, previous, method)
        times = {method: [] for method in methods}
        for i in range(3):
            outputs = {}
            order = methods if index % 2 == 0 else methods[::-1]
            offset = (index + i) % 3
            for method in order[offset:] + order[:offset]:
                start = perf_counter()
                outputs[method] = score(params, new, previous, method)
                times[method].append(perf_counter() - start)
            ref = outputs["full"]
            for method in ("prefix", "local"):
                np.testing.assert_array_equal(outputs[method][:, 0], ref[:, 0])
                np.testing.assert_allclose(outputs[method][:, 1], ref[:, 1], rtol=0, atol=1e-12, equal_nan=False)
        data = np.frombuffer(new, np.uint8)
        hits = int(np.sum(ref[:, 0] == data[WINDOW:]))
        baseline_correct += int(np.sum(baseline[data[WINDOW - 1:-1]] == data[WINDOW:]))
        loss = ref[:, 1].sum()
        targets += len(ref)
        correct += hits
        nll += loss
        for method in methods:
            totals[method] += median(times[method])
        wins += median(times["local"]) < median(times["prefix"])
        writer.writerow([path, revision, len(ref), hits, loss, old_s] +
                        [s for method in methods for s in times[method]])
        output.flush()
    if not targets:
        raise ValueError("no revision pairs to evaluate")
    print(f"Accuracy: model {correct/targets:.2%}, bigram {baseline_correct/targets:.2%}.", file=sys.stderr)
    print(f"{correct}/{targets} correct, {nll/targets:.4f} nats/byte. Original passes {old_time:.3f} s.",
          file=sys.stderr)
    print("Sum of median edit times over three runs per pair", file=sys.stderr)
    for name, seconds in totals.items():
        print(f"{name}: {seconds * 1000:.3f} ms", file=sys.stderr)
    print(f"Local faster than prefix in {wins}/{index + 1} pairs.", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", metavar="REPO", help="full mlcodec clone with dev history")
    source.add_argument("--files", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.files:
        try:
            before, after = (p.read_bytes() for p in args.files)
        except OSError as exc:
            parser.error(str(exc))
        if min(len(before), len(after)) <= WINDOW:
            parser.error("both files need at least 17 bytes")
        benchmark([("local", "edited", before, after)], sys.stdout)
    else:
        benchmark(history_pairs(args.history), sys.stdout)
