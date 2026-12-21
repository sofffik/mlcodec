"""Check causal attention reuse across byte sequences, including insertions.

Each byte is one token. The model has fixed weights and no positional
embeddings or dropout. Counts refer to output rows in the edited version.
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


def reuse(original, edited, embeddings, projections, window):
    """Run the original alongside the edit, yielding updated states and row counts."""
    if not original or not edited or window < 1:
        raise ValueError("expected nonempty byte strings and a positive window")
    old = embeddings[np.frombuffer(original, dtype=np.uint8)]
    new = embeddings[np.frombuffer(edited, dtype=np.uint8)]
    for layer, projection in enumerate(projections, start=1):
        # Each layer extends the receptive field by window - 1 tokens.
        # Equal fields give equal outputs even if an edit shifted the row.
        match = matching_rows(original, edited, 1 + layer * (window - 1))
        missing = np.flatnonzero(match < 0)
        old = attention_rows(old @ projection, np.arange(len(old)), window)
        updated = np.empty((len(edited), old.shape[1]), dtype=old.dtype)
        found = match >= 0
        updated[found] = old[match[found]]
        if missing.size:
            # The example still projects the entire input to supply keys and values.
            updated[missing] = attention_rows(new @ projection, missing, window)
        new = updated
        yield new, len(missing)


def compare(original, edited, embeddings, projections, window):
    """Check every layer against a full pass with exactly the same mask."""
    reference = embeddings[np.frombuffer(edited, dtype=np.uint8)]
    counts = []
    error = 0.0
    layers = reuse(original, edited, embeddings, projections, window)
    for layer, (updated, count) in enumerate(layers):
        reference = attention_rows(reference @ projections[layer], np.arange(len(edited)), window)
        np.testing.assert_allclose(updated, reference, rtol=0, atol=1e-12)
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
                yield previous, current
            previous = current


def compare_history(pairs, embeddings, projections):
    depth = len(projections)
    count = resized = full = prefix = reused = 0
    worst = 0.0
    for old, new in pairs:
        counts, error = compare(old, new, embeddings, projections, window=64)
        count += 1
        resized += len(old) != len(new)
        full += len(new) * depth
        prefix += (len(new) - len(os.path.commonprefix([old, new]))) * depth
        reused += sum(counts)
        worst = max(worst, error)
    print(f"{count} revision pairs, {resized} changed length. Max absolute error {worst:.3g}.")
    print(f"Output rows: full {full}, prefix reuse {prefix}, window reuse {reused}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", metavar="REPO", help="path to a full mlcodec clone with dev history")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    dim, depth = 16, 4
    embeddings = rng.standard_normal((256, dim))
    projections = rng.standard_normal((depth, dim, 3 * dim)) / np.sqrt(dim)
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
