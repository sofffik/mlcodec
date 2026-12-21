"""Compare the DSC example against dense masked attention at every layer."""
import unittest

import numpy as np

from examples.dsc_attention import full_pass, matching_runs, reuse


def dense_attention(x, projection, window):
    q, k, v = np.split(x @ projection, 3, axis=1)
    scores = q @ k.T / np.sqrt(q.shape[1])
    i, j = np.indices(scores.shape)
    scores[(j > i) | (i - j >= window)] = -np.inf
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v


class TestAttentionReuse(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.embeddings = rng.standard_normal((256, 8))
        self.projections = rng.standard_normal((4, 8, 24)) / np.sqrt(8)
        self.original = bytes(range(64))

    def check_edit(self, edited, window, expected_counts):
        reference = self.embeddings[list(edited)]
        counts = []
        layers = reuse(self.original, edited, self.embeddings, self.projections, window)
        for layer, (actual, count) in enumerate(layers):
            reference = dense_attention(reference, self.projections[layer], window)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
            counts.append(count)
        self.assertEqual(counts, expected_counts)

    def test_local_and_global(self):
        edited = self.original[:16] + b"X" + self.original[17:]
        self.check_edit(edited, 4, [4, 7, 10, 13])
        self.check_edit(edited, 64, [48] * 4)

    def test_shifted_suffix(self):
        self.check_edit(self.original[:16] + b"XX" + self.original[16:], 4, [5, 8, 11, 14])
        self.check_edit(self.original[:16] + self.original[18:], 4, [3, 6, 9, 12])
        self.check_edit(self.original[2:], 4, [3, 6, 9, 12])

    def test_multiple_edits_merge_overlapping_windows(self):
        edited = bytearray(self.original)
        for i in (0, 5, 63):
            edited[i] = 255
        self.check_edit(bytes(edited), 4, [9, 13, 16, 19])

    def test_boundaries(self):
        self.check_edit(self.original, 4, [0] * 4)
        self.check_edit(self.original[:-1] + b"X", 4, [1] * 4)
        self.check_edit(b"X" + self.original, 1, [1] * 4)
        self.check_edit(b"X" + self.original, 65, [65] * 4)

    def test_repeated_contexts_across_batches(self):
        self.check_edit(b"X" * 513 + self.original * 2, 4, [519, 525, 531, 537])

    def test_append_skips_matching_even_when_text_repeats(self):
        self.assertEqual(matching_runs(self.original, self.original * 9, 64, 4), [])
        self.check_edit(self.original * 9, 4, [512] * 4)

    def test_changed_line_endings_are_distinct_tokens(self):
        self.original = b"abc\ndef\n" * 8
        edited = self.original.replace(b"\n", b"\r\n")
        self.check_edit(edited, 8, [len(edited) - 3] * 4)

    def test_cached_prefix_and_window_results(self):
        cached = full_pass(self.original, self.embeddings, self.projections, 4)
        for edited, prefix in [(self.original, 64), (self.original + b"XY", 64),
                               (self.original[:30], 30), (b"XYZ", 0),
                               (self.original[:20] + b"X" + self.original[20:], 20)]:
            expected = full_pass(edited, self.embeddings, self.projections, 4)
            for method in ("prefix", "dictionary", "local"):
                layers = list(reuse(self.original, edited, self.embeddings, self.projections,
                                    4, cached=cached, method=method))
                self.assertEqual(len(layers), len(expected))
                for (actual, count), reference in zip(layers, expected):
                    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
                    if method == "prefix":
                        self.assertEqual(count, len(edited) - prefix)

    def test_incompatible_inputs(self):
        with self.assertRaises(ValueError):
            list(reuse(self.original, b"", self.embeddings, self.projections, 4))
        with self.assertRaises(ValueError):
            list(reuse(self.original, self.original, self.embeddings, self.projections, 0))
