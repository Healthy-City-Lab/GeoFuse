"""Effective bandwidth with entities that share a location (tracker G61).

Building-based home locations put several entities at the same point, so a
row's own location often holds more than a loess window's worth of rows at
distance 0. Pinned here:

- a zero-width loess window (every neighbour at the evaluation distance)
  returns the mean of its weights, with no overflow, NaN or warning;
- windows of positive width are solved exactly as before (bit-identical);
- ``effective_bandwidth`` on a basis whose rows share locations gives finite
  ``k̂`` from both rules;
- a failure inside the diagnostic is recorded (``k = None`` plus ``error``)
  instead of raised, so a run keeps its estimates.
"""

import os
import sys
import unittest
import warnings
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from geofuse import spatial_basis as sb
from geofuse import spatial_scale_selection as ss


def _old_loess(x, y, at, span):
    """The pre-G61 code path for windows of positive width."""
    n = len(x)
    q = min(n, max(4, int(np.ceil(span * n))))
    dist = np.abs(x[None, :] - at[:, None])
    idx = np.argpartition(dist, q - 1, axis=1)[:, :q]
    d = np.take_along_axis(dist, idx, axis=1)
    h = d.max(axis=1, keepdims=True)
    w = (1 - (d / h) ** 3) ** 3
    t = x[idx] - at[:, None]
    A = np.stack([np.ones_like(t), t, t * t], axis=2)
    Aw = A * w[..., None]
    N = np.swapaxes(Aw, 1, 2) @ A
    r = np.swapaxes(Aw, 1, 2) @ y[idx][..., None]
    sc = h[:, 0]
    S = np.stack([np.ones_like(sc), 1 / sc, 1 / sc**2], axis=1)
    Ns = N * S[:, :, None] * S[:, None, :]
    rs = r[..., 0] * S
    return np.linalg.solve(Ns, rs[..., None])[..., 0][:, 0]


def _tied_cluster(seed=0, n=400, shared=60):
    """One cluster where ``shared`` rows sit on one building."""
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2)) * 8_000
    xy[:shared] = xy[0]
    return xy


class TestZeroWidthWindow(unittest.TestCase):
    def test_tied_window_is_the_mean_of_its_weights(self):
        rng = np.random.default_rng(1)
        x = np.r_[np.zeros(30), rng.random(70) * 1000]
        y = rng.normal(size=100)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = ss._loess(x, y, np.array([0.0]), 0.1)
        # The 10 nearest rows all sit at distance 0: their tricube weights are
        # 1 and the local polynomial collapses to a constant.
        q = 10
        idx = np.argpartition(np.abs(x), q - 1)[:q]
        self.assertTrue(np.isfinite(got).all())
        self.assertAlmostEqual(float(got[0]), float(y[idx].mean()), places=12)

    def test_positive_width_windows_are_unchanged(self):
        rng = np.random.default_rng(2)
        x = np.sort(rng.random(300) * 5000)
        y = np.sin(x / 700) + rng.normal(scale=0.1, size=300)
        at = np.linspace(10, 4990, 50)
        np.testing.assert_array_equal(
            ss._loess(x, y, at, 0.1), _old_loess(x, y, at, 0.1)
        )

    def test_mixed_grid_solves_each_window(self):
        rng = np.random.default_rng(3)
        x = np.r_[np.zeros(40), rng.random(160) * 2000]
        y = rng.normal(size=200)
        at = np.linspace(0.0, 2000.0, 40)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = ss._loess(x, y, at, 0.1)
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_allclose(
            got[1:], _old_loess(x, y, at[1:], 0.1), rtol=0, atol=1e-10
        )


class TestBandwidthWithSharedLocations(unittest.TestCase):
    def test_k_hat_is_finite(self):
        xy = _tied_cluster()
        basis = sb.build_block_basis(xy, eps=20_000, scale_m=2_000)
        cols = ss._columns(basis)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            k = ss.effective_bandwidth(
                xy,
                ss.basis_labels(basis, len(xy)),
                ss.projection_weights(cols),
                seed=0,
            )
        self.assertIsNotNone(k["k_ks"])
        self.assertIsNotNone(k["k_rk"])
        self.assertTrue(np.isfinite(k["k_ks"]) and k["k_ks"] > 0)
        self.assertNotIn("error", k)

    def test_a_failure_is_recorded_not_raised(self):
        xy = _tied_cluster(seed=4)
        labels = np.zeros(len(xy), dtype=int)
        weights = ss.projection_weights(xy / 1000.0)
        with mock.patch.object(
            ss, "_loess", side_effect=np.linalg.LinAlgError("SVD did not converge")
        ):
            with self.assertLogs("geofuse.spatial_scale_selection", "WARNING"):
                k = ss.effective_bandwidth(xy, labels, weights, seed=0)
        self.assertIsNone(k["k_ks"])
        self.assertIsNone(k["k_rk"])
        self.assertIn("SVD did not converge", k["error"])
        self.assertEqual(k["clusters"], 1)


if __name__ == "__main__":
    unittest.main()
