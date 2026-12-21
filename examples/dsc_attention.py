"""Reuse attention when someone edits a file.

A code editor may analyse the same file after every keystroke. With local
attention, a line far enough past the edit sees the same nearby text again.
This example finds unchanged passages once and copies their results even if
an insertion moved them. Appending text uses the old prefix directly. If most
text changed, searching can cost more than simply running the model again.

This is a tiny byte-level model with fixed weights, no positional embeddings
and no dropout. Matching text alone is unsafe in a general language model.
"""
import argparse
import os
import subprocess

import numpy as np


def attention_rows(qkv, rows, window):
    """Single-head attention in small batches to bound temporary storage."""
    q, k, v = np.split(qkv, 3, axis=1)
    result = np.empty((len(rows), q.shape[1]), dtype=q.dtype)
    offsets = np.arange(1 - min(window, len(q)), 1)
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        indices = batch[:, None] + offsets
        # Mask padding to the left of the first token before softmax.
        scores = np.einsum("ij,ikj->ik", q[batch], k[indices]) / np.sqrt(q.shape[1])
        scores[indices < 0] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        result[start:start + len(batch)] = np.einsum("ik,ikj->ij", weights, v[indices])
    return result


def matching_rows(original, edited, span):
    """Map each new context to any equal old context. Missing rows get -1."""
    # Dict keys are exact byte strings. Hash collisions cannot certify a match.
    old = {original[max(0, i + 1 - span):i + 1]: i for i in range(len(original))}
    return np.fromiter(
        (old.get(edited[max(0, i + 1 - span):i + 1], -1) for i in range(len(edited))),
        dtype=np.intp, count=len(edited),
    )


def full_pass(tokens, embeddings, projections, window):
    """Keep one output per layer for the next edit."""
    x = embeddings[np.frombuffer(tokens, dtype=np.uint8)]
    rows = np.arange(len(tokens))
    layers = []
    for projection in projections:
        x = attention_rows(x @ projection, rows, window)
        layers.append(x)
    return layers


def equal_prefix(a, b):
    """Length of the common prefix of two byte arrays, including reversed views."""
    n = min(len(a), len(b))
    if not n:
        return 0
    different = a[:n] != b[:n]
    first = int(different.argmax())
    return first if different[first] else n


def matching_runs(original, edited, prefix, window):
    """Find disjoint exact matches once. Skipping a match only causes extra work."""
    if prefix == min(len(original), len(edited)):
        return []
    old = np.frombuffer(original, dtype=np.uint8)
    new = np.frombuffer(edited, dtype=np.uint8)
    # Bound the number of substring searches even for an unrelated file.
    stride = max(1, (len(new) - prefix + 255) // 256)
    runs = []
    end = prefix
    for i in range(prefix, len(new) - window + 1, stride):
        if i < end:
            continue
        j = original.find(edited[i:i + window])
        if j < 0:
            continue
        left = equal_prefix(old[:j][::-1], new[end:i][::-1])
        right = equal_prefix(old[j + window:], new[i + window:])
        end = i + window + right
        runs.append((i - left, end, j - i))
    return runs


def reuse(original, edited, embeddings, projections, window, *, cached=None, method="local"):
    """Yield states and counts. Only pass states cached for this original, model and window."""
    if not original or not edited or window < 1:
        raise ValueError("expected nonempty byte strings and a positive window")
    if method not in ("prefix", "dictionary", "local"):
        raise ValueError("unknown reuse method")
    if cached is None:
        cached = full_pass(original, embeddings, projections, window)
    new_bytes = np.frombuffer(edited, dtype=np.uint8)
    prefix = equal_prefix(np.frombuffer(original, dtype=np.uint8), new_bytes)
    runs = matching_runs(original, edited, prefix, window) if method == "local" else []
    new = embeddings[new_bytes]
    for layer, projection in enumerate(projections, start=1):
        old = cached[layer - 1]
        updated = np.empty((len(edited), old.shape[1]), dtype=old.dtype)
        reach = layer * (window - 1)
        if method == "dictionary":
            # Exhaustive reference for measuring the cost of indexing every window.
            match = matching_rows(original, edited, 1 + reach)
            found = match >= 0
            updated[found] = old[match[found]]
            missing = np.flatnonzero(~found)
        else:
            updated[:prefix] = old[:prefix]
            if runs:
                needed = np.ones(len(new), dtype=bool)
                needed[:prefix] = False
                for begin, end, offset in runs:
                    # Every byte this output can see must lie inside the match.
                    start = begin + reach
                    if start < end:
                        updated[start:end] = old[start + offset:end + offset]
                        needed[start:end] = False
                missing = np.flatnonzero(needed)
            else:
                missing = np.arange(prefix, len(new))
        if missing.size:
            # Restrict projection to the region needed by the outstanding rows.
            start = max(0, int(missing[0]) + 1 - window)
            stop = int(missing[-1]) + 1
            updated[missing] = attention_rows(new[start:stop] @ projection, missing - start, window)
        new = updated
        yield new, len(missing)


def compare(original, edited, embeddings, projections, window, method="local"):
    """Check every layer against a full pass with exactly the same mask."""
    reference = embeddings[np.frombuffer(edited, dtype=np.uint8)]
    counts = []
    error = 0.0
    layers = reuse(original, edited, embeddings, projections, window, method=method)
    for layer, (updated, count) in enumerate(layers):
        reference = attention_rows(reference @ projections[layer], np.arange(len(edited)), window)
        np.testing.assert_allclose(updated, reference, rtol=0, atol=1e-12, equal_nan=False)
        error = max(error, np.max(np.abs(updated - reference)))
        counts.append(count)
    return counts, error


def history_pairs(repo, ref="346609e14ac74c65f6ff780ab3d4e36922646d69"):
    """Read adjacent revisions of each of the six files in dsc_versions.log."""
    paths = ("src_c/fdl4.c", "mlcodec/gguf_repo.py", "mlcodec/torch_ckpt.py",
             "mlcodec/__init__.py", "src_c/ggufq.c", "src_c/fdli.c")

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])

    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("the history comparison requires a full clone")
    for path in paths:
        commits = git("log", "--reverse", "--format=%H", ref, "--", path).decode().split()
        previous = None
        for commit in commits:
            current = git("show", f"{commit}:{path}")
            if previous is not None:
                yield path, commit, previous, current
            previous = current


def compare_history(pairs, embeddings, projections):
    depth = len(projections)
    count = resized = full = prefix = reused = 0
    worst = 0.0
    for _, _, old, new in pairs:
        counts, error = compare(old, new, embeddings, projections, window=64)
        count += 1
        resized += len(old) != len(new)
        full += len(new) * depth
        prefix += (len(new) - len(os.path.commonprefix([old, new]))) * depth
        reused += sum(counts)
        worst = max(worst, error)
    print(f"{count} revision pairs, {resized} changed length. Max absolute error {worst:.3g}.")
    print(f"Output rows: full {full}, prefix reuse {prefix}, window reuse {reused}.")


def model():
    """The fixed byte embeddings and four projection matrices for both scripts."""
    rng = np.random.default_rng(42)
    dim, depth = 16, 4
    return rng.standard_normal((256, dim)), rng.standard_normal((depth, dim, 3 * dim)) / np.sqrt(dim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", metavar="REPO", help="path to a full mlcodec clone with dev history")
    args = parser.parse_args()
    embeddings, projections = model()
    depth = len(projections)
    if args.history:
        compare_history(history_pairs(args.history), embeddings, projections)
        return

    original = bytes(range(64))
    edited = original[:16] + b"X" + original[17:]
    prefix = len(os.path.commonprefix([original, edited]))
    print(f"Full recomputation: {len(edited) * depth} rows. Prefix reuse: {(len(edited) - prefix) * depth} rows.")
    for window in (4, len(edited)):
        counts, error = compare(original, edited, embeddings, projections, window)
        print(f"Window {window}: {counts} = {sum(counts)} rows. Max absolute error {error:.3g}.")


if __name__ == "__main__":
    main()
