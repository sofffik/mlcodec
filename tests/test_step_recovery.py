"""Small deterministic controls for the SAO and robotics examples."""
import numpy as np
import pytest

from mlcodec import rules


@pytest.mark.parametrize("kind", ["large-index", "offset", "robot"])
def test_infer_step_and_restore_bits(kind):
    rng = np.random.default_rng(1729)
    if kind == "large-index":
        # Many unsampled levels. Several positions are more than 80M steps out.
        scale = np.pi / 43200000
        ticks = rng.integers(0, 86400000, size=32768)
        x = (ticks * scale).astype("float64")
        x[::37] = np.nextafter(x[::37], np.inf)
    elif kind == "offset":
        scale = 1.0 / 1024
        ticks = rng.integers(0, 8000, size=16384)
        x = (273.15015 + ticks * scale).astype("float32")
    else:
        scale = 2 * np.pi / 4096
        ticks = rng.integers(-700, 701, size=8192)
        x = ticks.astype("float32") * np.float32(scale)

    info = rules.detect(x)
    assert info is not None
    assert np.isclose(info["step"], scale, rtol=1e-6, atol=0)
    # The origin is arbitrary. The differences between ticks must agree.
    assert np.array_equal(np.diff(info["n"].astype("int64")), np.diff(ticks))
    for forms in [("rule",), ("ranks",), ()]:
        blob = rules.encode(x, threads=1, forms=forms)
        decoded = rules.decode(blob, threads=1)
        assert (decoded.dtype, decoded.shape) == (x.dtype, x.shape)
        assert decoded.tobytes() == x.tobytes()
