"""Data-driven CGI: sweep the grid for a shortlist, then fit it all jointly.

Two stages, in this order:

1. :func:`sweep` — exhaustive, cross-validated grid over ``(radius, statistic)``
   per channel and over the functional form. Channel weights are **not**
   searched: for the linear form the simplex-constrained optimum has a closed
   form, found by active-set enumeration. Once covariates are projected out,
   every candidate exposure column already sits in the pre-aggregation cache,
   so a candidate is scored from small slices of a precomputed Gram matrix and
   the n-row data is never touched again.

2. :func:`fit` — NUTS over the whole ``(channel, radius, statistic)`` grid at
   once. The spatial scale is a peaked kernel whose location and width are
   sampled, the aggregator is a Dirichlet blend over the statistics, and the
   channel weights sit on a simplex alongside them. Nothing about the scale or
   the aggregator is chosen before the sampler runs, so uncertainty about them
   widens the interval on the effect instead of vanishing into a pick.

Every association is scored and fitted on **magnitude**. The toolbox is used on
outcomes that rise with greenery and on outcomes that fall with it, so no stage
declares a direction; the sign lives in ``beta``, which the posterior estimates
freely, and the simplex weights stay non-negative so an index always reads as
"more exposure, larger index".

The synergy form adds to the channels the geometric mean of every channel pair
and of the triple (:func:`geofuse.cgi_formulas.synergy_terms`). Those terms are
defined on each cell's raw channel values, so they are built from a
:class:`SynergyDesign` — the raw cell values and the exposure rows that average
them — and then residualised and standardised like every other column. Each
form is then the same closed-form simplex fit over its own columns, so the
linear form is the synergy form with its interaction weights at 0.

:func:`repeated_discovery` runs the sweep over independent train/test shuffles,
because one split cannot show that a discovery generalises.

The sweep still reads the outcome to rank a shortlist and to choose the form.
Three guards, all exercised here: the sweep sees the train pool only, the
headline effect comes from rows it never saw, and :func:`null_calibration`
permutes the outcome and refits the joint model, so the scale and the
aggregator are priced into the reported false-positive rate.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import re
import tempfile
import time
import weakref
from dataclasses import dataclass, field

import numpy as np

from geofuse import JobCancelled

from . import parallel
from .cgi_formulas import synergy_combos, synergy_terms

logger = logging.getLogger(__name__)

FORMS: tuple[str, ...] = ("linear", "synergy")

# Form choice runs on inner splits of the rows it is given, on a seed stream
# offset from the outer splits so the two never share a partition.
_FORM_INNER_SPLITS = 5
_FORM_SEED_OFFSET = 10_000

# Largest split R-hat a posterior is reported as converged at.
RHAT_CONVERGED = 1.05


# ────────────────────────────────────────────────────────────────────
# Data preparation
# ────────────────────────────────────────────────────────────────────


def col_basis(Z: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis for the column space of ``Z``, safe at any rank.

    Reduced QR returns one column per input column even when ``Z`` is rank-
    deficient, and the surplus columns are arbitrary directions outside its
    span. The SVD keeps only directions whose singular value exceeds ``tol``
    times the largest, so an all-zero column, a duplicated intercept or a full
    dummy set beside an intercept adds nothing to the projection.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    if Z.size == 0:
        return np.zeros((len(Z), 0))
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    if not s.size or s[0] <= 0:
        return U[:, :0]
    return U[:, s > tol * s[0]]


def covariate_basis(covariates: np.ndarray | None, n: int) -> tuple[np.ndarray, int]:
    """Basis for the covariate design plus an intercept, and its rank deficit.

    The intercept is added only when the covariates do not already span it, so
    the returned deficit counts redundancy in the caller's design and nothing
    else.
    """
    ones = np.ones((n, 1))
    cov = None if covariates is None else np.asarray(covariates, dtype=np.float64)
    if cov is None or cov.size == 0:
        return col_basis(ones), 0
    cov = cov.reshape(n, -1)
    q = col_basis(cov)
    deficit = cov.shape[1] - q.shape[1]
    resid = ones - q @ (q.T @ ones)
    if float(np.linalg.norm(resid)) > 1e-8 * math.sqrt(n):
        q = np.column_stack([q, resid / np.linalg.norm(resid)])
    return q, deficit


def prep(
    X: np.ndarray,
    y: np.ndarray,
    covariates: np.ndarray | None,
    *,
    channel_index=None,
    return_info: bool = False,
    weights: np.ndarray | None = None,
):
    """Frisch-Waugh: project the covariates out of **both** sides, then z-score.

    Residualising only the outcome leaves the exposure correlated with the
    covariates, and the index coefficient is then not the partial association.
    The projection basis comes from :func:`covariate_basis`, so it always holds
    an intercept and a rank-deficient design removes only its real span.

    ``X`` is ``(n, channel, radius, stat)``; the return has the same shape but
    may have **fewer rows**: standardising is not NaN-tolerant, so an entity
    with a coverage gap in any measured column is dropped. Street-view coverage
    has exactly this shape — an address with no panorama inside the smaller
    radii.

    Two kinds of missing are distinguished, because they call for opposite
    treatment:

    - a cell that is NaN for **every** entity is a ``(radius, stat)`` this
      channel was never measured at, so the *column* is left out of the scan
      and stays NaN; ``radius_idx`` already keeps it out of the candidates;
    - a cell that is NaN for **some** entities is a coverage gap, so those
      *entities* are dropped, and every candidate is then compared on one
      identical set of rows — which is what makes a single Gram matrix a valid
      basis for ranking them.

    ``channel_index`` limits the scan to the channels the index will actually
    use, so a channel that is cached but unused cannot drop rows for a study
    that never reads it.

    With ``return_info`` a third value is returned: ``covariate_rank`` (the
    basis size, intercept included), ``dropped_directions`` (redundant columns
    in the covariate design), ``residual_df`` (rows kept minus the rank),
    ``column_sd``, shaped ``X.shape[1:]`` — the SD each residualised column was
    divided by, which undoes the z-scoring when weights are read on the raw
    scale — and ``kept``, the boolean mask of input rows that survived.

    ``weights`` makes the fit weighted least squares: the rows are scaled by
    ``√w`` (``w`` normalised to mean 1 on the kept rows; a missing or
    non-positive weight drops the row), the basis is ``√w · [1, covariates]``,
    and each side is divided by its root mean square, its weighted residual
    SD. Every Gram matrix, sweep and likelihood built on the result is then
    the weighted one.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cov = None
    if covariates is not None and np.size(covariates):
        cov = np.asarray(covariates, dtype=np.float64).reshape(len(y), -1)

    scan = X if channel_index is None else X[:, list(channel_index)]
    scan = scan.reshape(len(X), -1)
    measured = ~np.isnan(scan).all(0)
    keep = np.isfinite(y)
    if cov is not None:
        keep &= np.isfinite(cov).all(1)
    if measured.any():
        keep &= np.isfinite(scan[:, measured]).all(1)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        keep &= np.isfinite(w) & (w > 0)
    if not keep.all():
        X, y = X[keep], y[keep]
        cov = None if cov is None else cov[keep]

    if weights is not None:
        return _weighted_prep(X, y, cov, w[keep], keep, return_info)
    q, deficit = covariate_basis(cov, len(y))
    if deficit:
        logger.warning(
            "Covariate design is rank-deficient: %d redundant direction(s) "
            "dropped from the residualisation (rank %d, residual df %d).",
            deficit,
            q.shape[1],
            len(y) - q.shape[1],
        )

    def rz(a):
        return a - q @ (q.T @ a)

    yr = rz(y)
    yr = (yr - yr.mean()) / (yr.std() + 1e-12)
    flat = rz(X.reshape(len(X), -1))
    sd = flat.std(0)
    flat = (flat - flat.mean(0)) / (sd + 1e-12)
    if not return_info:
        return yr, flat.reshape(X.shape)
    info = {
        "covariate_rank": int(q.shape[1]),
        "dropped_directions": int(deficit),
        "residual_df": int(len(y) - q.shape[1]),
        "column_sd": sd.reshape(X.shape[1:]),
        "kept": keep,
    }
    return yr, flat.reshape(X.shape), info


def _weighted_prep(X, y, cov, w, keep, return_info):
    """:func:`prep` on rows scaled by the square root of their weight."""
    sw = np.sqrt(w / w.mean())
    ones = np.ones((len(y), 1))
    design = ones if cov is None else np.column_stack([ones, cov])
    q = col_basis(sw[:, None] * design)
    deficit = design.shape[1] - q.shape[1]

    def rz(a):
        return a - q @ (q.T @ a)

    yr = rz(sw * y)
    yr = yr / (np.sqrt(np.mean(yr * yr)) + 1e-12)
    flat = rz(sw[:, None] * X.reshape(len(X), -1))
    sd = np.sqrt(np.mean(flat * flat, axis=0))
    flat = flat / (sd + 1e-12)
    if not return_info:
        return yr, flat.reshape(X.shape)
    info = {
        "covariate_rank": int(q.shape[1]),
        "dropped_directions": int(deficit),
        "residual_df": int(len(y) - q.shape[1]),
        "column_sd": sd.reshape(X.shape[1:]),
        "kept": keep,
        "weighted": True,
    }
    return yr, flat.reshape(X.shape), info


def _raise_if_cancelled(cancel_check) -> None:
    """Abandon the phase if the job's cancel flag is up.

    Every loop long enough to be worth parallelising is long enough to outlast
    a user's patience, so each one answers the flag itself rather than leaving
    it to the boundaries between phases.
    """
    if cancel_check is not None and cancel_check():
        raise JobCancelled("Index search cancelled by user.")


def _indexed(position: int, fn, task):
    """``fn(task)`` tagged with its position, so a pool may return out of order."""
    return position, fn(task)


def _map(fn, tasks, n_workers: int, cancel_check=None, progress=None):
    """``fn`` over ``tasks``, in a process pool unless one worker was asked for.

    A single worker runs in-process. Spawning costs more than it saves at that
    width, and it keeps the parallel loops usable in an interpreter where spawn
    is unavailable, which is what a caller passing ``workers=1`` usually wants.

    Wider than that, the pool comes from :mod:`geofuse.parallel`, whose workers
    are created with the BLAS thread limits already in their environment. That
    holds each worker to ~0.11 GB of reserved commit instead of the ~3.0 GB
    numpy and OpenBLAS take when left to size themselves for the whole host, and
    it is the figure :func:`parallel.process_worker_count` budgets against: a
    pool built any other way overdraws the host by more than an order of
    magnitude, and small allocations then fail machine-wide.

    ``progress(done, total)`` is called after every finished task.
    """
    tasks = list(tasks)
    n_workers = min(n_workers, len(tasks))
    if n_workers <= 1:
        out = []
        for t in tasks:
            _raise_if_cancelled(cancel_check)
            out.append(fn(t))
            if progress is not None:
                progress(len(out), len(tasks))
        return out
    out: list = [None] * len(tasks)
    done = [0]

    def collect(result):
        position, value = result
        out[position] = value
        done[0] += 1
        if progress is not None:
            progress(done[0], len(tasks))

    finished = parallel.map_batches(
        _indexed,
        [(i, fn, t) for i, t in enumerate(tasks)],
        workers=n_workers,
        on_result=collect,
        cancel_check=cancel_check,
    )
    if not finished:
        raise JobCancelled("Index search cancelled by user.")
    return out


def _holdout(n: int, seed: int, frac: float, groups=None) -> np.ndarray:
    """Held-out row mask for one inner split.

    Without ``groups`` each row is held out with probability ``frac``. With
    ``groups`` (one label per row: a panel's entity, or a spatial block) whole
    groups are held out together, so no entity's waves and no block's
    neighbours sit on both sides of the split. Both sides are kept non-empty.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        return rng.random(n) < frac
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(codes.max()) + 1
    while True:
        held = rng.random(n_groups) < frac
        if n_groups < 2 or 0 < held.sum() < n_groups:
            return held[codes]


def _tstat(e: np.ndarray, y: np.ndarray) -> float:
    e = (e - e.mean()) / (e.std() + 1e-12)
    r = float(np.clip(np.corrcoef(e, y)[0, 1], -0.999999, 0.999999))
    return abs(r) * math.sqrt(max(len(y) - 2, 1)) / math.sqrt(1.0 - r * r)


# ────────────────────────────────────────────────────────────────────
# Closed-form simplex weights
# ────────────────────────────────────────────────────────────────────


def simplex_fit(gram: np.ndarray, xty: np.ndarray):
    """Non-negative weights summing to one that maximise |association|, exactly.

    Enumerates the active sets — interior, every face, every vertex — and
    solves each with a Lagrange multiplier. With two or three channels that is
    at most seven tiny solves, so there is no iterative solver and no tolerance
    to tune. Returns ``(kept_indices, weights)`` or ``None``.

    The quantity maximised is the **magnitude** of the standardised association,
    so a protective exposure and a harmful one of equal strength score the same.
    A signed objective would instead walk away from a protective channel and
    hand the weight to whichever channel happened to correlate upward, which on
    greenery data is usually the one carrying no signal at all. Magnitude is a
    max over two signed problems — one in ``xty`` and one in ``-xty`` — because
    ``max |f| = max(max f, max -f)``, and each is the same Lagrange solve.

    The weights stay non-negative in both branches, so the index always reads as
    "more exposure is a larger index"; the direction of the *effect* lives in
    the sign of beta, which the posterior estimates freely.
    """
    k = len(xty)
    best, best_v = None, -np.inf
    for signed in (xty, -xty):
        for mask in range(1, 1 << k):
            idx = [i for i in range(k) if mask >> i & 1]
            g, c = gram[np.ix_(idx, idx)], signed[idx]
            try:
                gi = np.linalg.inv(g)
            except np.linalg.LinAlgError:
                continue
            one = np.ones(len(idx))
            denom = float(one @ gi @ one)
            if abs(denom) < 1e-15:
                continue
            w = gi @ (c - ((one @ gi @ c - 1.0) / denom) * one)
            if np.any(w < -1e-9):
                continue
            quad = float(w @ g @ w)
            if quad <= 1e-15:
                continue
            v = abs(float(w @ xty[idx])) / math.sqrt(quad)
            if v > best_v:
                best_v, best = v, (np.asarray(idx), np.clip(w, 0.0, None))
    return best


def _inverses(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of every matrix in a stack, and which ones exist.

    One LAPACK call for the stack; a stack holding a singular matrix (whose
    candidate :func:`simplex_fit` skips) is redone one matrix at a time.
    """
    try:
        return np.linalg.inv(g), np.ones(len(g), dtype=bool)
    except np.linalg.LinAlgError:
        out = np.zeros_like(g)
        ok = np.ones(len(g), dtype=bool)
        for i, m in enumerate(g):
            try:
                out[i] = np.linalg.inv(m)
            except np.linalg.LinAlgError:
                ok[i] = False
        return out, ok


def simplex_fit_batch(gram: np.ndarray, xty: np.ndarray, combos) -> tuple:
    """:func:`simplex_fit` for every candidate column set at once.

    ``combos`` is ``(C, k)`` column indices into ``gram`` / ``xty``. Every
    active set of one size has the same closed form, so each is solved for all
    candidates in one batched call, in :func:`simplex_fit`'s order (sign, then
    active set) and with its strict ``>`` rule, so a candidate keeps the
    solution the loop would give it up to floating point. Returns
    ``(found, weights)``: ``(C,)`` booleans and ``(C, k)`` weights in the
    candidate's own column order, zero where the active set dropped a column.
    """
    combos = np.asarray(combos, dtype=np.int64)
    n_c, k = combos.shape
    G = gram[combos[:, :, None], combos[:, None, :]]
    c_all = xty[combos]
    masks = []
    for mask in range(1, 1 << k):
        idx = [i for i in range(k) if mask >> i & 1]
        g = np.ascontiguousarray(G[:, idx][:, :, idx])
        gi, ok = _inverses(g)
        masks.append((idx, g, gi, ok))
    best_v = np.full(n_c, -np.inf)
    weights = np.zeros((n_c, k))
    for sign in (1.0, -1.0):
        for idx, g, gi, ok in masks:
            c = sign * c_all[:, idx]
            one = np.ones(len(idx))
            ogi = one @ gi
            denom = ogi @ one
            good = ok & (np.abs(denom) >= 1e-15)
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = (np.einsum("cs,cs->c", ogi, c) - 1.0) / denom
            w = np.einsum("cst,ct->cs", gi, c - lam[:, None] * one)
            good &= ~np.any(w < -1e-9, axis=1)
            quad = np.einsum("cs,cst,ct->c", w, g, w)
            good &= quad > 1e-15
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.abs(np.einsum("cs,cs->c", w, c_all[:, idx])) / np.sqrt(quad)
            better = good & (v > best_v)
            best_v = np.where(better, v, best_v)
            if better.any():
                rows = np.flatnonzero(better)
                weights[rows] = 0.0
                weights[np.ix_(rows, idx)] = np.clip(w[rows], 0.0, None)
    return np.isfinite(best_v), weights


def _train_t(w, cg, cy, syy, n):
    """Training |t| of each candidate's index from centred cross-products.

    The correlation of ``Z w`` with ``y`` is ``wᵀ C_zy / √(wᵀ C_zz w · C_yy)``
    with ``C`` the centred cross-products of the training rows, so the index
    is never formed row by row. Clipped and scaled as :func:`_tstat`; ``nan``
    where the index is constant.
    """
    num = np.einsum("ck,ck->c", w, cy)
    den = np.einsum("ck,ckl,cl->c", w, cg, w) * syy
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(num / np.sqrt(den), -0.999999, 0.999999)
    return np.abs(r) * math.sqrt(max(n - 2, 1)) / np.sqrt(1.0 - r * r)


def _centred(ztr: np.ndarray, y: np.ndarray):
    """Centred Gram, centred cross-products with ``y`` and ``y``'s sum of
    squares, of the training rows."""
    zc = ztr - ztr.mean(axis=0)
    yc = y - y.mean()
    return zc.T @ zc, zc.T @ yc, float(yc @ yc)


def _best_combo(ztr, y, combos):
    """The candidate with the largest training |t| (first on ties), or ``None``.

    The batched form of the loops in :func:`_discovery_shuffle` and
    :func:`_gain_split`: every candidate's simplex fit by
    :func:`simplex_fit_batch`, its training |t| by :func:`_train_t`.
    """
    combos = np.asarray(combos, dtype=np.int64)
    if not len(combos):
        return None
    g, c = ztr.T @ ztr, ztr.T @ y
    found, w = simplex_fit_batch(g, c, combos)
    cg, cy, syy = _centred(ztr, y)
    v = _train_t(w, cg[combos[:, :, None], combos[:, None, :]], cy[combos], syy, len(y))
    v = np.where(found & np.isfinite(v), v, -np.inf)
    best = int(np.argmax(v))
    return None if not np.isfinite(v[best]) else tuple(int(i) for i in combos[best])


# ────────────────────────────────────────────────────────────────────
# Synergy form
# ────────────────────────────────────────────────────────────────────


@dataclass
class SynergyDesign:
    """The raw cell values the synergy form's terms are built from.

    The geometric-mean interactions are defined on each cell's raw channel
    values, so they cannot be formed from the residualised, standardised
    tensor the rest of the index works on. ``path`` holds a float32 memmap of
    the raw values, one row per stored ``(channel, radius, stat)`` column and
    one column per cell (``shape`` is ``(n_cells, channel, radius, stat)``);
    ``channels`` names the tensor channel each stored channel is. Exposure row
    ``k`` adds cell ``row_cell[k]`` with weight ``row_weight[k]`` to tensor row
    ``row_entity[k]``. ``basis`` is the covariate basis the tensor and the
    outcome were residualised on.

    Only the path travels to worker processes, so the cells are never copied
    per task; the file is removed with the design that built it.
    """

    path: str
    shape: tuple
    channels: tuple
    row_cell: np.ndarray
    row_entity: np.ndarray
    row_weight: np.ndarray
    basis: np.ndarray

    @classmethod
    def build(cls, cells, covariates=None, rows=None, channels=None) -> SynergyDesign:
        """From ``(n_cells, channel, radius, stat)`` raw values.

        ``rows`` is ``(row_cell, row_entity, row_weight)``; without it each
        cell is one tensor row, in order. ``channels`` are the tensor channels
        stored, all of them by default.
        """
        cells = np.asarray(cells)
        n_cells = len(cells)
        if rows is None:
            idx = np.arange(n_cells)
            rows = (idx, idx, np.ones(n_cells))
        row_cell, row_entity, row_weight = (np.asarray(r) for r in rows)
        n = int(row_entity.max()) + 1 if row_entity.size else 0
        q, _ = covariate_basis(covariates, n)
        fd, path = tempfile.mkstemp(suffix=".geofuse-synergy")
        os.close(fd)
        mm = np.memmap(
            path, dtype=np.float32, mode="w+", shape=(cells[0].size, n_cells)
        )
        mm[:] = cells.reshape(n_cells, -1).T
        mm.flush()
        del mm
        design = cls(
            path,
            tuple(cells.shape),
            tuple(range(cells.shape[1])) if channels is None else tuple(channels),
            row_cell.astype(np.int64),
            row_entity.astype(np.int64),
            row_weight.astype(np.float64),
            q,
        )
        weakref.finalize(design, _unlink, design.path)
        return design

    def _cols(self) -> np.ndarray:
        n_cells = self.shape[0]
        n_cols = int(np.prod(self.shape[1:]))
        return np.memmap(self.path, dtype=np.float32, mode="r", shape=(n_cols, n_cells))

    def _stored(self, column: int) -> int:
        """A flat tensor column's row in the stored values."""
        block = self.shape[2] * self.shape[3]
        channel, rest = divmod(int(column), block)
        return self.channels.index(channel) * block + rest

    def grid(self, channel_index) -> np.ndarray:
        """``(n_cells, channel, radius, stat)`` raw values of the given channels."""
        _, nc, nr, ns = self.shape
        stored = [self.channels.index(c) for c in channel_index]
        g = self._cols().reshape(nc, nr, ns, -1)[stored]
        return np.ascontiguousarray(np.moveaxis(g, -1, 0))

    def collapse(self, t) -> np.ndarray:
        """Exposure-weighted mean of a per-cell value for every tensor row."""
        v = np.asarray(t, dtype=np.float64)[self.row_cell]
        ok = np.isfinite(v)
        n = self.basis.shape[0]
        e, w = self.row_entity[ok], self.row_weight[ok]
        den = np.bincount(e, weights=w, minlength=n)
        num = np.bincount(e, weights=w * v[ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    def columns(self, columns) -> tuple[np.ndarray, np.ndarray]:
        """Term columns at one flat tensor column per channel, and their SDs.

        Each term is formed per cell, averaged over the exposure rows,
        residualised on the covariates and standardised; the SDs are those of
        the residualised raw terms, which carry a weight back to the raw scale.
        """
        cols = self._cols()
        vals = [np.asarray(cols[self._stored(c)]) for c in columns]
        T = np.column_stack([self.collapse(t) for t in synergy_terms(vals)])
        T = T - self.basis @ (self.basis.T @ T)
        sd = T.std(0)
        return (T - T.mean(0)) / (sd + 1e-12), sd


def interaction_columns(raw, k, a, collapse, basis, xp=np):
    """The synergy form's interaction columns for a radius and aggregator blend.

    ``raw`` is ``(n_cells, channel, radius, stat)``, ``k`` the per-channel rung
    weights and ``a`` the per-channel statistic weights. Each channel is blended
    per cell, the geometric-mean terms formed per cell and averaged by
    ``collapse``, then residualised on ``basis`` and standardised. ``xp`` is
    ``numpy`` or ``jax.numpy``.
    """
    x = xp.einsum("mcrs,cr,cs->mc", raw, k, a)
    nc = x.shape[1]
    terms = synergy_terms([x[:, i] for i in range(nc)], xp)[nc:]
    T = xp.stack([collapse(t) for t in terms], axis=1)
    T = T - basis @ (basis.T @ T)
    return (T - T.mean(0)) / xp.maximum(T.std(0), 1e-9)


# ────────────────────────────────────────────────────────────────────
# Stage 1 — the sweep
# ────────────────────────────────────────────────────────────────────


def candidate_columns(channels, radius_idx, n_radii, n_stats, stat_idx=None):
    """Flat column index per channel for the (radius, stat) pairs in scope.

    ``radius_idx`` is per-channel, so NDVI and GVI can search different ladders.
    """
    stat_idx = range(n_stats) if stat_idx is None else stat_idx
    return [
        [(c * n_radii + r) * n_stats + s for r in radius_idx[ci] for s in stat_idx]
        for ci, c in enumerate(channels)
    ]


# Candidates solved per batch in a sweep split.
_SWEEP_SLAB = 50_000


def _sweep_split(task):
    """One inner split of the linear grid. Runs in its own process.

    Takes a memmap path rather than the array: shipping the exposure block
    through the pipe for every task exhausts Windows pipe handles once this is
    called a few dozen times.
    """
    path, shape, combos, y, seed, frac, groups = task
    z = np.memmap(path, dtype=np.float64, mode="r", shape=shape)
    te = _holdout(len(y), seed, frac, groups)
    tr = ~te
    ztr, zte = np.asarray(z[tr]), np.asarray(z[te])
    g_tr, c_tr = ztr.T @ ztr, ztr.T @ y[tr]
    g_te, c_te = zte.T @ zte, zte.T @ y[te]
    yn = float(np.linalg.norm(y[te]))
    n_te = int(te.sum())
    combos = np.asarray(combos, dtype=np.int64)
    out = np.zeros(len(combos))
    # Candidates in slabs: the stacked k x k blocks of every active set stay
    # small however large the grid.
    for s in range(0, len(combos), _SWEEP_SLAB):
        cb = combos[s : s + _SWEEP_SLAB]
        found, w = simplex_fit_batch(g_tr, c_tr, cb)
        quad = np.einsum("ck,ckl,cl->c", w, g_te[cb[:, :, None], cb[:, None, :]], w)
        den = np.sqrt(np.maximum(quad, 1e-15))
        r = np.clip(
            np.einsum("ck,ck->c", w, c_te[cb]) / den / max(yn, 1e-12),
            -0.999999,
            0.999999,
        )
        t = np.abs(r) * math.sqrt(max(n_te - 2, 1)) / np.sqrt(1.0 - r * r)
        out[s : s + _SWEEP_SLAB] = np.where(found, t, 0.0)
    return out


@dataclass
class SweepResult:
    channels: tuple[str, ...]
    columns: tuple[int, ...]  # chosen flat column per channel
    picked: tuple[tuple[int, str], ...]  # (radius_m, stat) per channel
    form: str
    score: float  # chosen form at the pick, fresh splits
    surface: np.ndarray = field(repr=False)  # (splits, combos)
    combos: list = field(repr=False)
    one_se_columns: tuple[int, ...] = ()
    winner_counts: dict = field(default_factory=dict, repr=False)
    boundary_hit: tuple[str, ...] = ()
    form_scores: dict = field(default_factory=dict)
    selection_score: float = float("nan")  # grid max on the selection splits


def _decode(columns, n_radii, n_stats, radii, stats):
    out = []
    for col in columns:
        r, s = divmod(col % (n_radii * n_stats), n_stats)
        out.append((int(radii[r]), stats[s]))
    return tuple(out)


def sweep(
    X,
    radii,
    stats,
    y,
    *,
    channels,
    channel_index,
    radius_idx=None,
    forms=FORMS,
    splits=40,
    frac=0.25,
    seed=0,
    workers=None,
    objective=None,
    rescore_top=50,
    cancel_check=None,
    groups=None,
    design=None,
):
    """Exhaustive grid over (radius, stat) per channel, then over the form.

    The linear grid is solved in closed form and swept exhaustively. The
    synergy form re-scores the linear grid's ``rescore_top`` best candidates
    with its own terms on the same splits and keeps its best; every requested
    form is then scored at its own pick on a fresh set of splits and the best
    one is kept. ``score`` is the chosen form's fresh-split score,
    ``selection_score`` the maximum its columns were picked on. The synergy
    form needs ``design`` (:class:`SynergyDesign`) and is skipped without it.

    ``objective`` makes the job's own metric decide the winner. The Gram sweep
    ranks every candidate by a correlation t, which is what makes an exhaustive
    grid affordable, but that is not every objective the toolbox offers. When an
    objective is given, the top ``rescore_top`` candidates are re-scored with it
    on the same splits and the best of those wins: the cheap ranking stays a
    filter, and the requested metric makes the decision.

    ``groups`` (one label per row) makes every inner split hold out whole
    groups (see :func:`_holdout`); ``None`` splits rows.
    """
    n_radii, n_stats = X.shape[2], X.shape[3]
    if radius_idx is None:
        radius_idx = [list(range(n_radii))] * len(channels)
    cols = candidate_columns(channel_index, radius_idx, n_radii, n_stats)
    combos = list(itertools.product(*cols))
    flat = np.ascontiguousarray(X.reshape(len(X), -1))

    fd, path = tempfile.mkstemp(suffix=".geofuse-sweep")
    os.close(fd)
    try:
        mm = np.memmap(path, dtype=np.float64, mode="w+", shape=flat.shape)
        mm[:] = flat
        mm.flush()
        del mm
        tasks = [
            (path, flat.shape, combos, y, seed + s, frac, groups) for s in range(splits)
        ]
        n_workers = workers or parallel.process_worker_count(len(tasks))
        surface = np.array(_map(_sweep_split, tasks, n_workers, cancel_check))
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    mean, se = surface.mean(0), surface.std(0) / math.sqrt(max(splits, 1))
    objective_surface, shortlist = None, None
    if objective is not None and len(combos) > 1:
        shortlist = np.argsort(-mean)[: max(1, int(rescore_top))]
        objective_surface = _rescore(
            flat,
            y,
            combos,
            shortlist,
            objective,
            splits=splits,
            frac=frac,
            seed=seed,
            cancel_check=cancel_check,
            groups=groups,
        )
        # Candidates outside the shortlist keep -inf so they cannot win, and the
        # one-SE rule below reads the same surface the winner came from.
        obj_mean = np.full(len(combos), -np.inf)
        obj_mean[shortlist] = objective_surface.mean(0)
        obj_se = np.zeros(len(combos))
        obj_se[shortlist] = objective_surface.std(0) / math.sqrt(max(splits, 1))
        mean, se = obj_mean, obj_se
    best = int(np.argmax(mean))

    # One-standard-error rule: of the candidates within one SE of the best, the
    # one with the smallest total radius. Every candidate holds one column per
    # channel, so no channel set is traded for another. A diagnostic only; the
    # run uses the pick above.
    eligible = np.flatnonzero(mean >= mean[best] - se[best])
    totals = np.array(
        [
            sum(r for r, _ in _decode(combos[k], n_radii, n_stats, radii, stats))
            for k in eligible
        ]
    )
    one_se = tuple(combos[int(eligible[int(np.argmin(totals))])])

    counts: dict = {}
    winner_surface = surface if objective_surface is None else objective_surface
    winner_cols = (
        list(range(len(combos))) if shortlist is None else [int(c) for c in shortlist]
    )
    for k in winner_surface.argmax(1):
        combo = tuple(combos[winner_cols[int(k)]])
        counts[combo] = counts.get(combo, 0) + 1

    # Synergy picks its own columns from the linear grid's shortlist on the
    # same selection splits: an interaction can favour other cells than the
    # main terms alone.
    candidates = eligible_forms(forms, len(channels), design is not None)
    pick = dict.fromkeys(candidates, combos[best])
    selection = {f: float(mean[best]) for f in candidates}
    if "synergy" in candidates:
        short = np.argsort(-mean)[: max(1, int(rescore_top))]
        syn = [
            _score_form_at(
                design.columns(combos[int(k)])[0],
                y,
                splits=splits,
                frac=frac,
                seed=seed,
                workers=1,
                objective=objective,
                cancel_check=cancel_check,
                groups=groups,
            )
            for k in short
        ]
        pick["synergy"] = combos[int(short[int(np.argmax(syn))])]
        selection["synergy"] = float(max(syn))

    # Form selection at each form's pick, every form scored on fresh splits.
    # A pick's own score is a maximum over candidates on the selection
    # splits, so it cannot be compared with a form scored once.
    form_scores = {}
    for form in candidates:
        form_scores[form] = _score_form_at(
            form_columns((form,), flat, pick[form], design)[form],
            y,
            splits=splits,
            frac=frac,
            seed=seed + _FORM_SEED_OFFSET,
            workers=workers,
            objective=objective,
            cancel_check=cancel_check,
            groups=groups,
        )
    chosen_form = candidates[0]
    for form in candidates[1:]:
        if form_scores[form] > form_scores[chosen_form]:
            chosen_form = form
    picked = _decode(pick[chosen_form], n_radii, n_stats, radii, stats)
    edge = {int(radii[0]), int(radii[-1])}
    boundary = tuple(c for (r, _), c in zip(picked, channels, strict=True) if r in edge)

    return SweepResult(
        channels=tuple(channels),
        columns=tuple(pick[chosen_form]),
        picked=picked,
        form=chosen_form,
        score=form_scores[chosen_form],
        surface=surface,
        combos=combos,
        one_se_columns=one_se,
        winner_counts=counts,
        boundary_hit=boundary,
        form_scores=form_scores,
        selection_score=selection[chosen_form],
    )


def _rescore(
    flat,
    y,
    combos,
    shortlist,
    objective,
    *,
    splits,
    frac,
    seed,
    cancel_check=None,
    groups=None,
):
    """Score a shortlist of candidates with the job's objective, same splits.

    Weights still come from the closed-form simplex fit on the training rows;
    only the ranking changes. Runs in-process because a shortlist is small and
    the objective is a caller-owned closure, which does not pickle reliably.
    """
    out = np.zeros((splits, len(shortlist)))
    for si in range(splits):
        _raise_if_cancelled(cancel_check)
        te = _holdout(len(y), seed + si, frac, groups)
        tr = ~te
        ztr = flat[tr]
        g_tr, c_tr = ztr.T @ ztr, ztr.T @ y[tr]
        for k, ci in enumerate(shortlist):
            i = np.asarray(combos[int(ci)])
            fit = simplex_fit(g_tr[np.ix_(i, i)], c_tr[i])
            if fit is None:
                continue
            sub, w = fit
            e = flat[:, i[sub]] @ w
            out[si, k] = objective(e[te], y[te])
    return out


def _form_split_objective(E, y, seed, frac, objective, groups=None):
    te = _holdout(len(y), seed, frac, groups)
    tr = ~te
    fit = simplex_fit(E[tr].T @ E[tr], E[tr].T @ y[tr])
    if fit is None:
        return 0.0
    sub, w = fit
    return float(objective(E[te][:, sub] @ w, y[te]))


def _form_split(task):
    E, y, seed, frac, groups = task
    te = _holdout(len(y), seed, frac, groups)
    tr = ~te
    fit = simplex_fit(E[tr].T @ E[tr], E[tr].T @ y[tr])
    if fit is None:
        return 0.0
    sub, w = fit
    return _tstat(E[te][:, sub] @ w, y[te])


def _score_form_at(
    E,
    y,
    *,
    splits,
    frac,
    seed,
    workers=None,
    objective=None,
    cancel_check=None,
    groups=None,
):
    """Mean held-out score of the simplex fit over one form's columns ``E``."""
    if objective is not None:
        scores = []
        for s in range(splits):
            _raise_if_cancelled(cancel_check)
            scores.append(
                _form_split_objective(E, y, seed + s, frac, objective, groups)
            )
        return float(np.mean(scores))
    tasks = [(E, y, seed + s, frac, groups) for s in range(splits)]
    n_workers = workers or parallel.process_worker_count(len(tasks))
    return float(np.mean(_map(_form_split, tasks, n_workers, cancel_check)))


def eligible_forms(forms, n_channels: int, has_terms: bool = True) -> tuple[str, ...]:
    """The requested forms that apply, in request order.

    Synergy needs at least two channels to have an interaction, and the raw
    cell values its terms are built from (``has_terms``); otherwise the study
    is linear.
    """
    out = tuple(f for f in forms if f == "linear" or (n_channels > 1 and has_terms))
    return out or ("linear",)


def form_columns(forms, flat, combo, design=None) -> dict:
    """Each form's columns at one candidate: the tensor's, plus synergy's terms."""
    out = {"linear": np.asarray(flat[:, list(combo)])}
    if "synergy" in forms:
        out["synergy"] = design.columns(combo)[0]
    return {f: out[f] for f in forms}


def choose_form(E, y, *, seed, splits=_FORM_INNER_SPLITS, frac=0.25, groups=None):
    """The form with the best mean held-out |t| on inner splits of ``y``.

    ``E`` maps each candidate form to its columns (:func:`form_columns`), in
    preference order. Callers pass training rows only, so an outer held-out
    row never votes on the form it is then used to score. Training |t| on its
    own cannot decide: synergy has more parameters and wins in-sample. Ties go
    to the earlier form. Returns ``(form, {form: inner score})``.
    """
    forms = tuple(E)
    if len(forms) == 1:
        return forms[0], {}
    scores = {
        f: _score_form_at(
            E[f], y, splits=splits, frac=frac, seed=seed, workers=1, groups=groups
        )
        for f in forms
    }
    best = forms[0]
    for f in forms[1:]:
        if scores[f] > scores[best]:
            best = f
    return best, scores


def build_index(E_train, y_train):
    """Fit a form's columns on training rows; return ``(apply_fn, params)``.

    ``weights`` carries one entry per column, zero where the simplex fit's
    active set dropped one, so position *i* always means column *i*. A vector
    holding only the surviving columns would change length with the fit, and
    weights from different fits could then neither be compared nor averaged.
    """
    k = E_train.shape[1]
    fit = simplex_fit(E_train.T @ E_train, E_train.T @ y_train)
    if fit is None:
        sub, w = np.arange(k), np.full(k, 1.0 / k)
    else:
        sub, w = fit
    dense = np.zeros(k)
    dense[sub] = w
    # Index over the kept columns only, so a dropped column's missing values
    # never reach the arithmetic (``0 * nan`` is ``nan``).
    return (lambda M: M[:, sub] @ w), {"weights": dense, "kept": sub}


# ────────────────────────────────────────────────────────────────────
# Stage 2 — the joint posterior
# ────────────────────────────────────────────────────────────────────


def _dirichlet_prior_ci(k: int, q=(0.025, 0.975)) -> tuple[float, float]:
    """Central interval of one component of a symmetric ``Dirichlet(1, …, 1)``.

    Each marginal is ``Beta(1, k-1)``, whose quantile function is closed form,
    so the prior interval costs nothing to state alongside the posterior one.
    """
    if k <= 1:
        return (1.0, 1.0)
    return tuple(float(1.0 - (1.0 - p) ** (1.0 / (k - 1))) for p in q)


def _dirichlet_prior_cis(alpha, q=(0.025, 0.975)) -> list[tuple[float, float]]:
    """Central interval of each component of ``Dirichlet(alpha)``: component
    i is ``Beta(alpha_i, sum(alpha) - alpha_i)``. All-ones concentrations take
    the closed form of :func:`_dirichlet_prior_ci`."""
    from scipy.stats import beta

    a = np.asarray(alpha, dtype=np.float64)
    if len(a) <= 1 or np.all(a == 1.0):
        return [_dirichlet_prior_ci(len(a), q)] * len(a)
    return [
        tuple(float(v) for v in beta.ppf(q, ai, a.sum() - ai)) for ai in a
    ]


def _shared(cis):
    """The one interval every component has, or ``None`` when they differ."""
    cis = [tuple(c) for c in cis]
    return list(cis[0]) if cis and all(c == cis[0] for c in cis) else None


#: How the radius kernel's prior is tied to the ladder. ``rungs`` takes the
#: location prior from the listed rungs (mean and SD of their log radii) and
#: weighs every rung alike, so a ladder that is dense at its top pulls the
#: prior and the kernel's mass there. ``range`` takes the prior from the range
#: the rungs span (log-uniform moments) and weighs each rung by the log
#: distance it covers, so neither depends on how densely the range was sampled.
RADIUS_PRIORS = ("rungs", "range")


def _radius_prior(radii, mode: str = "rungs") -> tuple[float, float]:
    """Centre and spread, in log-metres, of the kernel's location prior.

    Taken from the ladder itself, so a study that searched 50-500 m and one
    that searched 250-5000 m each get a prior covering their own range rather
    than a constant carried over from whichever was written down first.
    ``rungs`` uses the mean and SD of the log rungs; ``range`` the moments of a
    log-uniform over the positive rungs' range, ``((a + b) / 2, (b - a) / √12)``.
    """
    r = np.asarray(radii, dtype=np.float64)
    if mode == "range":
        lr = np.log(r[r > 0])
        lo, hi = float(lr.min()), float(lr.max())
        return (lo + hi) / 2.0, max((hi - lo) / math.sqrt(12.0), 1e-3)
    lr = np.log(r)
    return float(lr.mean()), float(max(lr.std(), 1e-3))


def log_widths(radii, mask=None) -> np.ndarray:
    """Log-distance each rung covers, per channel: trapezoid weights in log r.

    ``mask`` is ``(channel, rung)``, the rungs each channel searched; widths
    are taken over a channel's own rungs only, masked rungs get 0. The end
    rungs cover half a gap, interior ones half of each neighbouring gap. A
    radius-0 (point) rung has no log position and gets the smallest positive
    width; a channel with a single rung gets width 1.
    """
    r = np.asarray(radii, dtype=np.float64)
    mask = (
        np.ones((1, len(r)), dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)
    )
    out = np.zeros(mask.shape, dtype=np.float64)
    for c in range(mask.shape[0]):
        idx = np.flatnonzero(mask[c])
        pos = idx[r[idx] > 0]
        pos = pos[np.argsort(r[pos])]
        if len(pos) >= 2:
            gaps = np.diff(np.log(r[pos]))
            w = np.empty(len(pos))
            w[0], w[-1] = gaps[0] / 2.0, gaps[-1] / 2.0
            w[1:-1] = (gaps[:-1] + gaps[1:]) / 2.0
            out[c, pos] = w
        elif len(pos) == 1:
            out[c, pos] = 1.0
        zero = idx[r[idx] <= 0]
        if len(zero):
            positive = out[c, pos][out[c, pos] > 0]
            out[c, zero] = positive.min() if positive.size else 1.0
    return out


def _width_ratio(post_lo, post_hi, prior_lo, prior_hi) -> float:
    """Posterior interval width as a share of the prior's.

    Near 1.0 the data moved nothing: the parameter is unidentified and the
    "estimate" is the prior speaking back. This is the check that separates a
    reportable scale from a number the model was always going to return.
    """
    prior_w = float(prior_hi) - float(prior_lo)
    if not np.isfinite(prior_w) or prior_w <= 0:
        return float("nan")
    return float((float(post_hi) - float(post_lo)) / prior_w)


# ────────────────────────────────────────────────────────────────────
# Distance decay implied by a nested-disc kernel
# ────────────────────────────────────────────────────────────────────


def raw_rung_weights(radius_w, rung_sd=None) -> np.ndarray:
    """Rung weights on the raw exposure scale, ``k'_r ∝ k_r / σ_r``.

    :func:`prep` divides every column by its SD before the kernel sees it, so a
    kernel weight ``k_r`` on the standardised column is ``k_r / σ_r`` on the
    raw one. ``rung_sd`` is ``(channel, rung)``; ``None`` keeps the standardised
    scale. A rung with no weight stays at zero even where its SD is undefined.
    """
    k = np.asarray(radius_w, dtype=np.float64)
    if rung_sd is None:
        return k
    sd = np.asarray(rung_sd, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(k > 0, k / sd, 0.0)
    k = np.where(np.isfinite(k), k, 0.0)
    tot = k.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.where(tot > 0, k / tot, np.nan)


def _rung_areas(radii, areas, n_channels) -> np.ndarray:
    r = np.asarray(radii, dtype=np.float64)
    if areas is None:
        return np.broadcast_to(r**2, (n_channels, len(r))).astype(np.float64)
    return np.broadcast_to(
        np.asarray(areas, dtype=np.float64), (n_channels, len(r))
    ).astype(np.float64)


def distance_quantiles(k, radii, *, areas=None, q=(0.5, 0.9)) -> dict:
    """Distances holding share ``q`` of the implied radial weight.

    Each rung is a statistic over the **whole disc** out to ``r``, so a blend
    of disc means is one radial weight function ``w(d) = Σ_{r ≥ d} k_r / A_r``,
    and the share of it within distance ``D`` is
    ``W(D) = Σ_r k_r · min(A_D, A_r) / A_r``. ``w`` never increases with ``d``,
    whatever the kernel's shape over the rungs, so these quantiles — not the
    kernel's peak — are the distances of influence.

    ``k`` is ``(..., channel, rung)`` with each row summing to one; ``radii``
    ascending. ``areas`` is the per-rung area measure, ``r²`` by default
    (uniform density: exact for rasters up to pixel discretisation); a pixel
    or point count per rung can be passed instead, with ``A_D`` interpolated
    linearly in ``D²`` between rungs. A rung of radius 0 is a point mass at the
    entity. Solved piecewise-analytically between rungs, vectorised over the
    leading axes. Returns ``{q: distances}`` shaped like ``k`` without its last
    axis.
    """
    k = np.asarray(k, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    a = _rung_areas(r, areas, k.shape[-2])
    safe = np.where(a > 0, a, np.inf)

    cum = np.cumsum(k, axis=-1)
    per_area = k / safe
    tail_incl = np.cumsum(per_area[..., ::-1], axis=-1)[..., ::-1]
    tail_excl = tail_incl - per_area
    W = cum + a * tail_excl  # share inside each rung

    r_prev = np.concatenate([[0.0], r[:-1]])
    a_prev = np.concatenate([np.zeros((a.shape[0], 1)), a[:, :-1]], axis=1)
    out = {}
    for share in q:
        j = np.argmax(W >= share - 1e-12, axis=-1)[..., None]
        before = np.take_along_axis(cum - k, j, -1)[..., 0]
        slope = np.take_along_axis(tail_incl, j, -1)[..., 0]
        aj = np.take_along_axis(np.broadcast_to(a, k.shape), j, -1)[..., 0]
        ap = np.take_along_axis(np.broadcast_to(a_prev, k.shape), j, -1)[..., 0]
        rj, rp = r[j[..., 0]], r_prev[j[..., 0]]
        with np.errstate(divide="ignore", invalid="ignore"):
            a_star = np.where(slope > 0, (share - before) / slope, aj)
            frac = np.where(aj > ap, (a_star - ap) / (aj - ap), 1.0)
        d2 = rp**2 + np.clip(frac, 0.0, 1.0) * (rj**2 - rp**2)
        d = np.sqrt(np.maximum(d2, 0.0))
        out[share] = np.where(np.isfinite(k).all(-1), d, np.nan)
    return out


def implied_weight_curve(k, radii, *, areas=None, points=60):
    """``w(d)`` on a distance grid, normalised to 1 at the entity.

    Rungs of radius 0 are a point mass and have no density to draw, so they are
    left out of the curve. Returns ``(distances, curve)`` with ``curve`` shaped
    ``(..., channel, points)``.
    """
    k = np.asarray(k, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    a = _rung_areas(r, areas, k.shape[-2])
    grid = np.linspace(0.0, float(r.max()), points)
    density = np.where(a > 0, k / np.where(a > 0, a, 1.0), 0.0)
    reach = (r[None, :] >= grid[:, None]).astype(np.float64)  # (points, rung)
    w = np.einsum("...cr,pr->...cp", density, reach)
    with np.errstate(invalid="ignore", divide="ignore"):
        return grid, w / w[..., :1]


@dataclass
class IndexPosterior:
    weights: np.ndarray  # (draws, nC [+ interactions])
    beta: np.ndarray  # (draws,)
    channels: tuple[str, ...]
    picked: tuple
    form: str
    rhat_max: float
    ess_min: float
    divergences: int
    # Sampler effort over the draws: leapfrog steps per draw (mean, max), the
    # share of draws that hit NUTS's tree-depth cap, the adapted step size.
    sampler: dict | None = None
    sigma: np.ndarray | None = None  # (draws,)
    radius_weights: np.ndarray | None = None  # (draws, nC, nR)
    peak_radius: np.ndarray | None = None  # (draws, nC), metres
    kernel_width: np.ndarray | None = None  # (draws, nC), log-metres
    aggregator_weights: np.ndarray | None = None  # (draws, nC, nStats)
    radii: tuple = ()
    stats: tuple = ()
    radius_kernel: str = "fixed"
    radius_prior: str = "rungs"
    rung_sd: np.ndarray | None = None  # (nC, nR), SD prep divided by
    rung_area: np.ndarray | None = None  # (nC, nR), None means r²
    # The fit's adapted sampler (warm_start_from), for refits to start from.
    warm_start: dict | None = None
    # The priors the fit used (resolve_priors); None means the defaults.
    priors: dict | None = None

    def weight_labels(self) -> list[str]:
        """One label per weight, so the interactions are not read as channels.

        The synergy form carries a weight per channel *and* per interaction; a
        reader given only the channel names would attribute an interaction's
        weight to whichever channel happened to sit at that index.
        """
        labels = list(self.channels)
        if self.weights.shape[1] > len(self.channels):
            labels += [
                " x ".join(self.channels[i] for i in combo)
                for combo in synergy_combos(len(self.channels))
            ]
        return labels

    def partial_r2(self) -> np.ndarray:
        """Share of the residualised outcome variance the index explains.

        The outcome is standardised in :func:`prep`, so ``beta`` and ``sigma``
        are on the same scale and the ratio is the partial R² directly. In this
        literature values near 0.001 are the published effect size rather than
        a defect of the fit.
        """
        if self.sigma is None:
            return np.full(len(self.beta), np.nan)
        b2 = self.beta**2
        return b2 / (b2 + self.sigma**2)

    def informative_aggregators(self) -> list[list[str]]:
        """Per channel, the statistics the data actually had an opinion about.

        A component is informative when its credible interval excludes the
        prior mean ``1/K`` — in either direction, since "certainly not p90" is
        as much of a finding as "mostly p10".

        Interval *width* is the wrong test here, unlike for the radius. The
        prior marginal is ``Beta(1, K-1)``, which piles its mass near zero, so
        a posterior that correctly concentrates on one statistic near 0.5 comes
        out wider than the prior and reads as unidentified exactly when it is
        most informative.
        """
        if self.aggregator_weights is None:
            return []
        uniform = 1.0 / self.aggregator_weights.shape[2]
        lo, hi = np.percentile(self.aggregator_weights, [2.5, 97.5], axis=0)
        return [
            [
                str(self.stats[i])
                for i in range(len(self.stats))
                if lo[c, i] > uniform or hi[c, i] < uniform
            ]
            for c in range(len(self.channels))
        ]

    def projected_pick(self) -> tuple:
        """The single ``(radius, stat)`` per channel closest to the posterior.

        The blend is the estimate; this is its projection onto the one cell per
        channel the composite/apply path can carry, since that path takes one
        radius and one statistic rather than a distribution over them. It is
        named a projection so it is not read back as the model.

        Where the blend is flat the argmax is a coin flip between statistics the
        data could not tell apart — on collinear aggregators it lands on ``p10``
        or ``p90`` depending only on the seed. That is a pick manufactured out
        of noise, and it would be shipped downstream as though it were a
        finding, so a channel with no informative component falls back to the
        mean: the conventional default, and a stable one.
        """
        if self.radius_weights is None or self.aggregator_weights is None:
            return tuple(self.picked)
        rw = self.radius_weights.mean(0)
        aw = self.aggregator_weights.mean(0)
        informative = self.informative_aggregators()
        default = "mean" if "mean" in self.stats else None
        out = []
        for c in range(len(self.channels)):
            if informative[c] or default is None:
                stat = str(self.stats[int(np.argmax(aw[c]))])
            else:
                stat = default
            out.append((int(self.radii[int(np.argmax(rw[c]))]), stat))
        return tuple(out)

    def distance_decay(self) -> dict:
        """R50 / R90 per channel, per draw, summarised; plus the implied curve.

        Computed from the normalised rung weights, so it holds for every radius
        kernel. On the raw exposure scale when ``rung_sd`` is known. Exact for
        the mean statistic; for a blend that includes percentiles it treats each
        statistic as if it were the mean, and says so in ``distance_basis``.
        """
        if self.radius_weights is None or not self.radii:
            return {}
        k = raw_rung_weights(self.radius_weights, self.rung_sd)
        dq = distance_quantiles(k, self.radii, areas=self.rung_area)
        out = {}
        with np.errstate(invalid="ignore"):
            for name, share in (("r50", 0.5), ("r90", 0.9)):
                d = dq[share]
                lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
                out[f"{name}_mean"] = np.nanmean(d, axis=0).tolist()
                out[f"{name}_ci_low"] = np.atleast_1d(lo).tolist()
                out[f"{name}_ci_high"] = np.atleast_1d(hi).tolist()
            grid, curve = implied_weight_curve(k, self.radii, areas=self.rung_area)
            out["implied_weight_curve"] = {
                "distance_m": grid.tolist(),
                "weight": np.nanmean(curve, axis=0).tolist(),
            }
        out["distance_scale"] = "raw" if self.rung_sd is not None else "standardised"
        out["distance_basis"] = (
            "exact (mean statistic)"
            if tuple(self.stats) == ("mean",)
            else "mean-equivalent (approximate)"
        )
        out["distance_area"] = "r^2" if self.rung_area is None else "observed"
        return out

    def resolved_priors(self) -> dict:
        """The priors the fit used: :attr:`priors`, else the defaults."""
        if self.priors is not None:
            return self.priors
        return resolve_priors(
            None,
            n_channels=len(self.channels),
            n_terms=self.weights.shape[1] - len(self.channels),
            radii=self.radii or None,
            radius_prior=self.radius_prior,
            n_stats=len(self.stats) or 1,
        )

    def summary(self) -> dict:
        priors = self.resolved_priors()
        lo, hi = np.percentile(self.beta, [2.5, 97.5])
        w_lo, w_hi = np.percentile(self.weights, [2.5, 97.5], axis=0)
        w_priors = _dirichlet_prior_cis(priors["weight_concentration"])
        pr2 = self.partial_r2()
        out = {
            "channels": list(self.channels),
            "weight_labels": self.weight_labels(),
            "picked": [list(p) for p in self.picked],
            "form": self.form,
            "weight_mean": self.weights.mean(0).tolist(),
            "weight_ci_low": np.atleast_1d(w_lo).tolist(),
            "weight_ci_high": np.atleast_1d(w_hi).tolist(),
            "weight_prior_ci": _shared(w_priors),
            "weight_prior_cis": [list(c) for c in w_priors],
            "weight_width_ratio": [
                _width_ratio(a, b, *p)
                for a, b, p in zip(
                    np.atleast_1d(w_lo), np.atleast_1d(w_hi), w_priors, strict=True
                )
            ],
            "beta_mean": float(self.beta.mean()),
            "beta_ci_low": float(lo),
            "beta_ci_high": float(hi),
            "p_direction": float(max((self.beta > 0).mean(), (self.beta < 0).mean())),
            "partial_r2_mean": float(np.nanmean(pr2)),
            "partial_r2_ci_low": float(np.nanpercentile(pr2, 2.5)),
            "partial_r2_ci_high": float(np.nanpercentile(pr2, 97.5)),
            "rhat_max": self.rhat_max,
            "ess_min": self.ess_min,
            "divergences": self.divergences,
            "sampler": self.sampler,
            "converged": bool(
                np.isfinite(self.rhat_max) and self.rhat_max <= RHAT_CONVERGED
            ),
            "radius_kernel": self.radius_kernel,
            "radius_prior": self.radius_prior,
            "priors": priors_record(priors),
        }

        if self.radius_weights is not None:
            out["radii"] = [int(r) for r in self.radii]
            out["radius_profile"] = self.radius_weights.mean(0).tolist()
            out["projected_pick"] = [list(p) for p in self.projected_pick()]
            out.update(self.distance_decay())
        if self.peak_radius is not None:
            p_priors = [
                (float(np.exp(c - 1.96 * s)), float(np.exp(c + 1.96 * s)))
                for c, s in zip(priors["mu_center"], priors["mu_scale"], strict=True)
            ]
            p_lo, p_hi = np.percentile(self.peak_radius, [2.5, 97.5], axis=0)
            out["peak_radius_mean"] = self.peak_radius.mean(0).tolist()
            out["peak_radius_ci_low"] = np.atleast_1d(p_lo).tolist()
            out["peak_radius_ci_high"] = np.atleast_1d(p_hi).tolist()
            out["peak_radius_prior_ci"] = _shared(p_priors)
            out["peak_radius_prior_cis"] = [list(p) for p in p_priors]
            out["peak_radius_width_ratio"] = [
                _width_ratio(a, b, *p)
                for a, b, p in zip(
                    np.atleast_1d(p_lo), np.atleast_1d(p_hi), p_priors, strict=True
                )
            ]
        if self.kernel_width is not None:
            out["kernel_width_mean"] = self.kernel_width.mean(0).tolist()
        if self.aggregator_weights is not None:
            a_lo, a_hi = np.percentile(self.aggregator_weights, [2.5, 97.5], axis=0)
            a_priors = [
                _dirichlet_prior_cis(row) for row in priors["aggregator_concentration"]
            ]
            out["stats"] = list(self.stats)
            out["aggregator_mean"] = self.aggregator_weights.mean(0).tolist()
            out["aggregator_ci_low"] = a_lo.tolist()
            out["aggregator_ci_high"] = a_hi.tolist()
            out["aggregator_prior_ci"] = _shared([c for row in a_priors for c in row])
            out["aggregator_prior_cis"] = [[list(c) for c in row] for row in a_priors]
            out["aggregator_uniform"] = 1.0 / self.aggregator_weights.shape[2]
            out["aggregator_informative"] = self.informative_aggregators()
            out["aggregator_width_ratio"] = [
                [
                    _width_ratio(a, b, *p)
                    for a, b, p in zip(lo_c, hi_c, p_c, strict=True)
                ]
                for lo_c, hi_c, p_c in zip(a_lo, a_hi, a_priors, strict=True)
            ]
        return out


_DEVICE_FLAG = re.compile(r"--xla_force_host_platform_device_count=(\d+)")


def reserve_host_devices(n: int) -> None:
    """Ask XLA for at least ``n`` CPU devices, one per parallel chain.

    XLA reads the count once, when JAX first starts its backend in a process;
    a later request has no effect. :func:`fit` asks before its first JAX
    operation, and a job process can ask at start-up for the chains it will
    run. A count already requested is never lowered.
    """
    import numpyro

    asked = _DEVICE_FLAG.search(os.environ.get("XLA_FLAGS", ""))
    if asked is None or int(asked.group(1)) < int(n):
        numpyro.set_host_device_count(int(n))


# How ``fit`` evaluates the likelihood: ``auto`` uses the exposure columns'
# cross-products wherever that is exact (the linear form without a per-entity
# intercept), ``rows`` always sums over the rows.
LIKELIHOODS = ("auto", "rows")
# Warm-up of a null refit that starts from the main fit's adapted sampler. A
# permuted outcome leaves the radius kernel without signal, so the refit still
# re-adapts its mass matrix; it saves the cold start's long search for a step
# size and a typical set.
NULL_WARMUP_WARM = 150

#: Warm-up of a synergy posterior started from a linear pre-fit
#: (:func:`synergy_warm_start`): the kernel, aggregator and effect start where
#: the linear fit left them, but the interaction weights and the step size
#: still have to adapt.
SYNERGY_WARMUP_WARM = 250

#: Share of the synergy weights given to the interaction terms at the start of
#: a warm-started synergy fit; the main terms keep the rest in the linear
#: fit's proportions.
SYNERGY_START_SHARE = 0.05


def _masked_grid(E, radius_mask=None) -> np.ndarray:
    """``E`` as ``fit`` reads it: a whole grid's off-ladder cells set to zero."""
    E = np.asarray(E, dtype=np.float64)
    if E.ndim != 4:
        return E
    nc, nr = E.shape[1], E.shape[2]
    mask = (
        np.ones((nc, nr), dtype=bool)
        if radius_mask is None
        else np.asarray(radius_mask, dtype=bool)
    )
    return np.where(mask[None, :, :, None], np.nan_to_num(E), 0.0)


def linear_cross_products(E, y, radius_mask=None) -> dict:
    """What the linear form's likelihood needs from the data, computed once.

    Every channel contraction is a weighted sum of exposure columns, and the
    Gaussian likelihood of the standardised index depends on the rows only
    through the columns' centred cross-products ``S`` and their centred
    products with the outcome ``cy``, plus ``y'y``. These replace the ``n`` rows
    exactly, so a gradient costs the same at any ``n``. ``Xc`` (the centred
    columns) is kept for callers that score permuted outcomes; :func:`fit`
    never reads it.
    """
    E = _masked_grid(E, radius_mask)
    n = E.shape[0]
    Xc = E.reshape(n, -1)
    Xc = Xc - Xc.mean(axis=0)
    y = np.asarray(y, dtype=np.float64)
    return {
        "shape": tuple(E.shape),
        "S": Xc.T @ Xc,
        "cy": Xc.T @ y,
        "yy": float(y @ y),
        "Xc": Xc,
    }


def warm_start_from(mcmc, *, warmup: int = NULL_WARMUP_WARM) -> dict:
    """The adapted sampler of a fitted :func:`fit`, to start a refit from.

    The step size (median over chains), the diagonal inverse mass matrix
    (averaged over chains) and the posterior mean of every sampled site; a
    refit given this to ``warm_start`` starts there and re-adapts over a short
    ``warmup`` instead of a full one.
    """
    adapt = mcmc.last_state.adapt_state
    step = np.asarray(adapt.step_size, dtype=np.float64).reshape(-1)
    chained = step.size > 1
    imm = {
        key: np.asarray(value, dtype=np.float64)
        for key, value in adapt.inverse_mass_matrix.items()
    }
    if chained:
        imm = {key: value.mean(axis=0) for key, value in imm.items()}
    sites = {name for key in imm for name in key}
    init = {
        name: np.asarray(value, dtype=np.float64).mean(axis=0)
        for name, value in mcmc.get_samples().items()
        if name in sites
    }
    return {
        "step_size": float(np.median(step)),
        "inverse_mass_matrix": imm,
        "init": init,
        "warmup": int(warmup),
        "adapt_mass_matrix": True,
    }


def linear_prefit(grid, y, *, chains, seed, draws=200, warmup=300, **grid_kwargs):
    """A short linear fit of the grid, to start a synergy posterior from.

    The linear form's posterior runs from the columns' cross-products, so this
    costs seconds where a cold synergy warm-up costs minutes. ``grid_kwargs``
    are :func:`grid_posterior`'s; the synergy design is not used.
    """
    kw = {
        k: v for k, v in grid_kwargs.items() if k not in ("design", "design_channels")
    }
    return fit(
        grid,
        y,
        form="linear",
        draws=draws,
        warmup=warmup,
        chains=chains,
        seed=seed,
        **kw,
    )


def synergy_warm_start(
    linear_mcmc,
    n_terms: int,
    *,
    warmup: int = SYNERGY_WARMUP_WARM,
    share: float = SYNERGY_START_SHARE,
) -> dict:
    """A synergy fit's starting point from a fitted linear fit of the same grid.

    The sites both models share (kernel, aggregator, effect, residual scale)
    start at the linear posterior mean with its adapted inverse mass. The
    weights start at the linear weights scaled by ``1 − share``, the
    interaction terms sharing ``share`` equally, with every weight's mass at
    the linear weights' median entry. The mass matrix and the step size
    re-adapt over ``warmup`` iterations, so only the starting point changes,
    not the target.
    """
    base = warm_start_from(linear_mcmc, warmup=warmup)
    ((key, diag),) = base["inverse_mass_matrix"].items()
    step = np.asarray(linear_mcmc.last_state.adapt_state.step_size).reshape(-1)
    chained = step.size > 1
    sizes = {
        name: int(np.prod(np.shape(value)[1:] if chained else np.shape(value)))
        for name, value in linear_mcmc.last_state.z.items()
    }
    parts, pos = {}, 0
    for name in key:
        parts[name] = diag[pos : pos + sizes[name]]
        pos += sizes[name]
    w = np.asarray(base["init"]["w"], dtype=np.float64)
    parts["w"] = np.full(len(w) + n_terms - 1, float(np.median(parts["w"])))
    init = dict(base["init"])
    init["w"] = np.concatenate([w * (1.0 - share), np.full(n_terms, share / n_terms)])
    return {
        **base,
        "inverse_mass_matrix": {key: np.concatenate([parts[name] for name in key])},
        "init": init,
    }


def panel_entities(entities, *, warn: bool = True):
    """``entities`` when some entity holds several rows, else ``None``.

    On singleton groups the row variance and the per-entity variance enter the
    likelihood only through their sum, so a random intercept is not identified
    and the sampler stalls along that ridge.
    """
    if entities is None:
        return None
    _, counts = np.unique(np.asarray(entities), return_counts=True)
    if counts.size and counts.max() > 1:
        return entities
    if warn:
        logger.warning(
            "Every entity holds one row, so the per-entity intercept is left out."
        )
    return None


#: Prior settings :func:`fit` takes in ``priors``; a key left out keeps the
#: default below. Per-channel keys take a number for every channel or one per
#: channel (NaN keeps that channel's default); the rest take one number.
#:
#: - ``mu_center``, ``mu_scale``: the radius kernel's location, Normal in
#:   log-metres; default from the ladder (:func:`_radius_prior`).
#: - ``kw_loc``, ``kw_scale``: its width, LogNormal; default
#:   ``(log(mu_scale default), 0.75)``.
#: - ``radius_concentration``: the Dirichlet radius kernel's concentration;
#:   default 1 per rung, or the log-width shares under ``radius_prior="range"``.
#: - ``aggregator_concentration``: the aggregator blend's Dirichlet, per
#:   channel, the same for every statistic; default 1.
#: - ``weight_concentration``: the channel weights' Dirichlet, per channel;
#:   ``interaction_concentration`` for every synergy term; default 1.
#: - ``beta_scale`` (Normal), ``sigma_scale`` (HalfNormal) and
#:   ``sigma_u_scale`` (HalfNormal, a panel's entity intercept): defaults
#:   1, 2 and 1.
PRIOR_KEYS = (
    "mu_center",
    "mu_scale",
    "kw_loc",
    "kw_scale",
    "radius_concentration",
    "aggregator_concentration",
    "weight_concentration",
    "interaction_concentration",
    "beta_scale",
    "sigma_scale",
    "sigma_u_scale",
)
#: The :data:`PRIOR_KEYS` set per channel.
CHANNEL_PRIOR_KEYS = (
    "mu_center",
    "mu_scale",
    "kw_loc",
    "kw_scale",
    "aggregator_concentration",
    "weight_concentration",
)


def check_priors(priors) -> dict:
    """``priors`` with every value a float or a list of floats, or
    :class:`ValueError` naming the key: unknown keys, a list on a scalar key,
    and values that must be positive (all but the log-scale locations
    ``mu_center`` and ``kw_loc``) are refused."""
    out = {}
    for key, value in (priors or {}).items():
        if key not in PRIOR_KEYS:
            raise ValueError(f"Unknown prior {key!r}; expected one of {PRIOR_KEYS}.")
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim > 1 or (arr.ndim == 1 and key not in CHANNEL_PRIOR_KEYS):
            raise ValueError(f"Prior {key!r} takes one number per channel or one.")
        given = arr[np.isfinite(arr)]
        if key not in ("mu_center", "kw_loc") and (given <= 0).any():
            raise ValueError(f"Prior {key!r} must be above 0.")
        out[key] = arr.tolist() if arr.ndim else float(arr)
    return out


def priors_for_channels(priors, channels) -> dict | None:
    """``priors`` whose per-channel keys may name channels, as :func:`fit`
    takes them.

    A per-channel key given as a table (``{"ndvi": 6.2}``) becomes a list over
    ``channels``, NaN (the default) for a channel the table leaves out; names
    of other channels are ignored, so one table serves the composite and each
    single-channel study. Numbers and lists pass through. ``None`` or an empty
    table gives ``None``.
    """
    if not priors:
        return None
    out = {}
    for key, value in priors.items():
        if isinstance(value, dict):
            if key not in CHANNEL_PRIOR_KEYS:
                raise ValueError(f"Prior {key!r} takes one number, not a table.")
            value = [float(value.get(c, np.nan)) for c in channels]
        out[key] = value
    return check_priors(out)


def resolve_priors(
    priors=None,
    *,
    n_channels: int,
    n_terms: int = 0,
    radii=None,
    radius_prior: str = "rungs",
    radius_mask=None,
    n_stats: int = 1,
) -> dict:
    """Every prior :func:`fit` uses, as arrays of its shapes.

    Starts from the defaults (which depend on the ladder ``radii`` and
    ``radius_prior``) and overrides them with ``priors`` (:func:`check_priors`);
    a NaN entry of a per-channel list keeps that channel's default. Radius keys
    are left out without ``radii``.
    """
    given = check_priors(priors)
    nc = int(n_channels)

    def channel(key, default):
        value = np.broadcast_to(np.asarray(default, dtype=np.float64), (nc,)).copy()
        if key in given:
            arr = np.asarray(given[key], dtype=np.float64)
            if arr.ndim and len(arr) != nc:
                raise ValueError(
                    f"Prior {key!r} has {len(arr)} values for {nc} channels."
                )
            arr = np.broadcast_to(arr, (nc,))
            value = np.where(np.isfinite(arr), arr, value)
        return value

    def scalar(key, default):
        return float(given.get(key, default))

    out = {}
    if radii is not None:
        nr = len(radii)
        center, spread = _radius_prior(radii, radius_prior)
        out["mu_center"] = channel("mu_center", center)
        out["mu_scale"] = channel("mu_scale", spread)
        out["kw_loc"] = channel("kw_loc", math.log(spread))
        out["kw_scale"] = channel("kw_scale", 0.75)
        if "radius_concentration" in given:
            conc = np.full((nc, nr), scalar("radius_concentration", 1.0))
        elif radius_prior == "range":
            mask = (
                np.ones((nc, nr), dtype=bool)
                if radius_mask is None
                else np.asarray(radius_mask, dtype=bool)
            )
            widths = log_widths(radii, mask)
            n_rungs = np.maximum(mask.sum(axis=1, keepdims=True), 1)
            totals = widths.sum(axis=1, keepdims=True)
            totals = np.where(totals > 0, totals, 1.0)
            conc = np.where(mask & (widths > 0), n_rungs * widths / totals, 1.0)
        else:
            conc = np.ones((nc, nr))
        out["radius_concentration"] = conc
    out["aggregator_concentration"] = np.repeat(
        channel("aggregator_concentration", 1.0)[:, None], int(n_stats), axis=1
    )
    out["weight_concentration"] = np.concatenate(
        [
            channel("weight_concentration", 1.0),
            np.full(int(n_terms), scalar("interaction_concentration", 1.0)),
        ]
    )
    out["beta_scale"] = scalar("beta_scale", 1.0)
    out["sigma_scale"] = scalar("sigma_scale", 2.0)
    out["sigma_u_scale"] = scalar("sigma_u_scale", 1.0)
    return out


def priors_record(resolved: dict) -> dict:
    """A :func:`resolve_priors` result as plain lists and floats (JSON)."""
    return {
        k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else float(v))
        for k, v in resolved.items()
    }


def fit(
    E,
    y,
    *,
    form="linear",
    radii=None,
    stats=None,
    radius_mask=None,
    radius_kernel="lognormal",
    aggregator="dirichlet",
    draws=800,
    warmup=800,
    chains=4,
    seed=42,
    radius_prior="rungs",
    entities=None,
    design=None,
    design_channels=None,
    likelihood="auto",
    cross_products=None,
    warm_start=None,
    priors=None,
):
    """NUTS over every unknown the index has: scale, aggregation, weights, form.

    ``E`` is either ``(n, channel)`` — one already-chosen column per channel,
    which fixes the scale and the aggregator outside the model — or
    ``(n, channel, radius, stat)``, the whole grid, in which case the radius
    profile and the aggregator blend are sampled alongside the weights and
    their uncertainty flows into the interval on the effect.

    **The radius kernel is peaked, not decaying.** ``lognormal`` places the
    kernel in *log* radius with a sampled location and width, so the profile
    may rise and then fall — the shape held-out radius sweeps on this data
    actually show. That does not give up monotone decay: decay is the special
    case where the location sits at or below the smallest rung, so the peaked
    family contains the decaying one rather than replacing it. ``dirichlet``
    assumes no shape at all and pays for it in identification; ``fixed``
    spreads mass evenly over whatever rungs are unmasked.

    ``radius_prior`` (:data:`RADIUS_PRIORS`) ties the kernel to the ladder.
    Under ``range`` the location prior covers the range the rungs span, and
    each rung's weight is multiplied by the log distance it covers
    (:func:`log_widths`): the lognormal kernel then integrates over log r, the
    Dirichlet's concentration is proportional to those widths (summing to the
    number of rungs), and ``fixed`` is uniform in log r. A linear ladder and a
    log-spaced one over the same range then carry the same prior.

    Each channel's contracted exposure is standardised before the weighted sum.
    Without that step a channel whose rungs disagree gets a lower-variance
    blend and therefore less influence at the same weight, which both breaks
    the reading of a weight as a share and ties the kernel width to the weight.

    ``entities`` (one label per row of a panel) adds a random intercept per
    entity, integrated out in closed form: each entity's rows share the
    exchangeable covariance ``sigma² I + sigma_u² 11ᵀ``. Without it the waves of
    one person count as independent evidence and the interval on ``beta`` is
    too narrow. Labels that are all distinct are ignored with a warning
    (:func:`panel_entities`).

    The synergy form needs the whole grid and ``design``
    (:class:`SynergyDesign`) with ``design_channels``, the tensor channels of
    ``E``: its interactions are formed per cell from the raw channel values
    blended by the same kernel and aggregator (:func:`interaction_columns`).

    ``likelihood="auto"`` evaluates the linear form without a per-entity
    intercept from the columns' cross-products (:func:`linear_cross_products`,
    or ``cross_products`` when given, in which case ``E`` and ``y`` may be
    ``None``): the identical log-likelihood at a cost independent of ``n``.
    ``"rows"`` sums over the rows, as synergy and panels always do.
    ``warm_start`` (:func:`warm_start_from`) starts the sampler from another
    fit's adapted step size, mass matrix and posterior mean, re-adapting over
    the warm start's shorter ``warmup``.

    ``priors`` overrides the model's priors (:data:`PRIOR_KEYS`,
    :func:`resolve_priors`); ``None`` keeps every default.
    """
    # Before the first JAX operation below, which fixes the device count.
    reserve_host_devices(chains)
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, init_to_value

    if likelihood not in LIKELIHOODS:
        raise ValueError(f"likelihood must be one of {LIKELIHOODS}.")
    codes = counts = None
    entities = panel_entities(entities)
    if entities is not None:
        _, ent = np.unique(np.asarray(entities), return_inverse=True)
        n_groups = int(ent.max()) + 1
        codes = jnp.asarray(ent)
        counts = jnp.asarray(np.bincount(ent, minlength=n_groups).astype(np.float64))

    if E is None:
        if cross_products is None:
            raise ValueError("fit needs E, or cross_products in its place.")
        shape = tuple(cross_products["shape"])
    else:
        E = np.asarray(E, dtype=np.float64)
        shape = E.shape
    joint = len(shape) == 4
    nc = shape[1]
    nterm = len(synergy_combos(nc)) if form == "synergy" else 0
    if nterm and (not joint or design is None):
        raise ValueError("The synergy form needs the whole grid and a SynergyDesign.")
    sufficient = likelihood == "auto" and not nterm and codes is None
    if cross_products is not None and not sufficient:
        raise ValueError("cross_products serve the linear form without entities.")

    if joint:
        nr, ns = shape[2], shape[3]
        if radii is None or len(radii) != nr:
            raise ValueError("A (n, channel, radius, stat) grid needs `radii`.")
        mask = (
            np.ones((nc, nr), dtype=bool)
            if radius_mask is None
            else np.asarray(radius_mask, dtype=bool)
        )
        # Off-ladder cells are NaN in the tensor. Zeroing them is only safe
        # because the mask below also zeroes their kernel weight, so they enter
        # neither the contraction nor its normaliser.
        if E is not None:
            E = _masked_grid(E, mask)
        if nr == 1:
            radius_kernel = "fixed"
        if radius_prior not in RADIUS_PRIORS:
            raise ValueError(f"radius_prior must be one of {RADIUS_PRIORS}.")
        center, spread = _radius_prior(radii, radius_prior)
        log_r = jnp.asarray(np.log(np.asarray(radii, dtype=np.float64)))
        maskj = jnp.asarray(mask.astype(np.float64))
        if radius_prior == "range":
            widths = log_widths(radii, mask)
            log_width = jnp.asarray(np.log(np.where(widths > 0, widths, 1.0)))
    P = resolve_priors(
        priors,
        n_channels=nc,
        n_terms=nterm,
        radii=radii if joint else None,
        radius_prior=radius_prior,
        radius_mask=mask if joint else None,
        n_stats=shape[3] if joint else 1,
    )
    given = check_priors(priors)

    def prior(key, default):
        # A default keeps the expression the model has always used, so a fit
        # without ``priors`` draws exactly what it drew before they existed.
        return jnp.asarray(P[key]) if key in given else default

    weight_conc = (
        jnp.asarray(P["weight_concentration"])
        if {"weight_concentration", "interaction_concentration"} & set(given)
        else jnp.ones(nc + nterm)
    )
    if nterm:
        raw = design.grid(design_channels)
        raw = jnp.asarray(np.where(mask[None, :, :, None], np.nan_to_num(raw), 0.0))
        cell_j = jnp.asarray(design.row_cell)
        ent_j = jnp.asarray(design.row_entity)
        w_j = jnp.asarray(design.row_weight)
        den_j = jnp.asarray(
            np.bincount(design.row_entity, weights=design.row_weight, minlength=len(E))
        )
        basis_j = jnp.asarray(design.basis)

        def collapse_j(t):
            num = jax.ops.segment_sum(t[cell_j] * w_j, ent_j, num_segments=len(E))
            return num / den_j

    if sufficient:
        cp = cross_products or linear_cross_products(E, y)
        n_rows = float(shape[0])
        q = nr * ns if joint else 1
        S_j = jnp.asarray(np.asarray(cp["S"]).reshape(nc, q, nc, q))
        cy_j = jnp.asarray(np.asarray(cp["cy"]).reshape(nc, q))
        yy = float(cp["yy"])

    def kernel():
        # The kernel is built in log space and normalised by subtracting its own
        # maximum. A location far from the ladder — which the sampler visits
        # freely whenever a channel carries no signal — otherwise drives every
        # rung to underflow, and the row of weights becomes all zeros instead of
        # a distribution, silently dropping the channel from those draws.
        if radius_kernel == "lognormal":
            mu = numpyro.sample(
                "mu",
                dist.Normal(prior("mu_center", center), prior("mu_scale", spread))
                .expand([nc])
                .to_event(1),
            )
            sd = numpyro.sample(
                "kw",
                dist.LogNormal(
                    prior("kw_loc", math.log(spread)), prior("kw_scale", 0.75)
                )
                .expand([nc])
                .to_event(1),
            )
            logk = -0.5 * ((log_r[None, :] - mu[:, None]) / sd[:, None]) ** 2
            if radius_prior == "range":
                logk = logk + log_width
        elif radius_kernel == "dirichlet":
            if "radius_concentration" in given or radius_prior == "range":
                kr_prior = dist.Dirichlet(jnp.asarray(P["radius_concentration"]))
            else:
                kr_prior = dist.Dirichlet(jnp.ones(nr)).expand([nc])
            kr = numpyro.sample("kr", kr_prior.to_event(1))
            logk = jnp.log(kr + 1e-30)
        elif radius_prior == "range":
            logk = log_width * jnp.ones((nc, nr))
        else:
            logk = jnp.zeros((nc, nr))
        logk = jnp.where(maskj > 0, logk, -1e30)
        logk = logk - jnp.max(logk, axis=-1, keepdims=True)
        k = jnp.exp(logk)
        k = numpyro.deterministic("radius_w", k / jnp.sum(k, axis=-1, keepdims=True))
        if aggregator == "dirichlet":
            a_prior = (
                dist.Dirichlet(jnp.asarray(P["aggregator_concentration"]))
                if "aggregator_concentration" in given
                else dist.Dirichlet(jnp.ones(ns)).expand([nc])
            )
            a = numpyro.sample("a", a_prior.to_event(1))
        else:
            a = jnp.ones((nc, ns)) / ns
        return k, a

    def contract(Ej):
        k, a = kernel()
        v = jnp.einsum("ncrs,cr,cs->nc", Ej, k, a)
        return (v - v.mean(0)) / jnp.maximum(v.std(0), 1e-9), k, a

    def model_sufficient(_E, _y):
        # The row model below, term for term, from the cross-products: each
        # channel's contraction is u_c'x with u_c = k_c ⊗ a_c, so its variance
        # and covariances are u'Su / n and its product with y is u'cy.
        if joint:
            k, a = kernel()
            u = (k[:, :, None] * a[:, None, :]).reshape(nc, q)
            M = jnp.einsum("cq,cqdr,dr->cd", u, S_j, u)
            cyv = jnp.einsum("cq,cq->c", u, cy_j)
            sd = jnp.maximum(jnp.sqrt(jnp.maximum(jnp.diag(M), 0.0) / n_rows), 1e-9)
            M = M / (sd[:, None] * sd[None, :])
            cyv = cyv / sd
        else:
            M, cyv = S_j[:, 0, :, 0], cy_j[:, 0]
        w = numpyro.sample("w", dist.Dirichlet(weight_conc))
        see_raw = jnp.maximum(w @ M @ w, 0.0)
        sd_e = jnp.maximum(jnp.sqrt(see_raw / n_rows), 1e-9)
        see = see_raw / sd_e**2  # sum of e² of the standardised index
        sye = (w @ cyv) / sd_e  # sum of y·e
        beta = numpyro.sample("beta", dist.Normal(0.0, P["beta_scale"]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(P["sigma_scale"]))
        # sum of (y - beta e)², written so float32 keeps its precision.
        fit_part = sye**2 / jnp.maximum(see, 1e-12)
        rss = (yy - fit_part) + see * (beta - sye / jnp.maximum(see, 1e-12)) ** 2
        numpyro.factor(
            "obs",
            -n_rows * jnp.log(sigma)
            - 0.5 * n_rows * math.log(2.0 * math.pi)
            - rss / (2.0 * sigma**2),
        )

    def model(Ej, yj):
        v, k, a = contract(Ej) if joint else (Ej, None, None)
        w = numpyro.sample("w", dist.Dirichlet(weight_conc))
        e = v @ w[:nc]
        if nterm:
            T = interaction_columns(raw, k, a, collapse_j, basis_j, jnp)
            e = e + T @ w[nc:]
        e = (e - e.mean()) / jnp.maximum(e.std(), 1e-9)
        beta = numpyro.sample("beta", dist.Normal(0.0, P["beta_scale"]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(P["sigma_scale"]))
        if codes is None:
            numpyro.sample("obs", dist.Normal(beta * e, sigma), obs=yj)
            return
        # Marginal log-likelihood of an exchangeable block of size m, from the
        # block's residual sum and sum of squares.
        sigma_u = numpyro.sample("sigma_u", dist.HalfNormal(P["sigma_u_scale"]))
        r = yj - beta * e
        s1 = jax.ops.segment_sum(r, codes, num_segments=n_groups)
        s2 = jax.ops.segment_sum(r * r, codes, num_segments=n_groups)
        ve, vu = sigma**2, sigma_u**2
        denom = ve + counts * vu
        quad = (s2 - vu / denom * s1**2) / ve
        numpyro.factor(
            "obs",
            -0.5
            * jnp.sum(
                counts * math.log(2.0 * math.pi)
                + (counts - 1.0) * jnp.log(ve)
                + jnp.log(denom)
                + quad
            ),
        )

    # One CPU device per chain runs the chains in parallel. A process that
    # started JAX with fewer devices runs them one after another instead.
    devices = jax.local_device_count()
    if chains > 1 and devices < chains:
        logger.info(
            "%d CPU device(s) for %d chains: the chains run one after another.",
            devices,
            chains,
        )
    # A channel with no signal leaves its kernel location flat under the prior,
    # and the sampler has to traverse that ridge without stepping off it, so the
    # joint model runs at a shorter step than the fixed-column one.
    nuts_kw: dict = {"target_accept_prob": 0.95 if joint else 0.9}
    if warm_start:
        nuts_kw.update(
            step_size=float(warm_start["step_size"]),
            inverse_mass_matrix=warm_start["inverse_mass_matrix"],
            adapt_mass_matrix=bool(warm_start.get("adapt_mass_matrix", False)),
            init_strategy=init_to_value(values=warm_start["init"]),
        )
        warmup = int(warm_start.get("warmup", NULL_WARMUP_WARM))
    mcmc = MCMC(
        NUTS(model_sufficient if sufficient else model, **nuts_kw),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method="parallel" if devices >= chains else "sequential",
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        None if sufficient else jnp.asarray(E),
        None if sufficient else jnp.asarray(y),
        extra_fields=("diverging", "num_steps"),
    )
    return mcmc


#: NUTS's default tree depth: a draw that took ``2**depth - 1`` leapfrog
#: steps stopped at the cap rather than at a U-turn.
MAX_TREE_DEPTH = 10


def sampler_effort(mcmc) -> dict:
    """How hard a fitted :func:`fit` worked per draw: ``leapfrog_mean`` and
    ``leapfrog_max`` (gradient evaluations per draw), ``depth_cap_share``
    (draws that hit the tree-depth cap) and ``step_size`` (median over
    chains)."""
    steps = np.asarray(mcmc.get_extra_fields()["num_steps"], dtype=np.float64)
    step = np.asarray(mcmc.last_state.adapt_state.step_size, dtype=np.float64)
    return {
        "leapfrog_mean": float(steps.mean()),
        "leapfrog_max": int(steps.max()),
        "depth_cap_share": float((steps >= 2**MAX_TREE_DEPTH - 1).mean()),
        "step_size": float(np.median(step)),
    }


def posterior_from(
    mcmc,
    *,
    channels,
    picked,
    form,
    radii=(),
    stats=(),
    radius_kernel="fixed",
    rung_sd=None,
    rung_area=None,
    radius_prior="rungs",
    priors=None,
) -> IndexPosterior:
    """Posterior summaries from a fitted :func:`fit`.

    ``rung_sd`` (channel, rung) puts the distance-decay summaries on the raw
    exposure scale; ``rung_area`` replaces the ``r²`` area measure with an
    observed pixel or point count per rung. ``priors`` are the fit's
    (:func:`resolve_priors`); the prior intervals are read from them.
    """
    import arviz as az

    idata = az.from_numpyro(mcmc)
    s = mcmc.get_samples()
    # A parameter with no posterior variance has no convergence to diagnose:
    # a one-channel study's weight vector is the constant ``[1.0]``, so its
    # R-hat is 0/0. Left in, that one NaN propagates through the max and the
    # sampler-health gate stops firing without ever saying so.
    names = [
        v
        for v in ("w", "beta", "mu", "kw", "kr", "a")
        if v in idata.posterior
        and float(np.nanvar(np.asarray(idata.posterior[v]))) > 1e-24
    ]

    def _finite(values) -> np.ndarray:
        a = np.asarray(values, dtype=np.float64).ravel()
        return a[np.isfinite(a)]

    with np.errstate(invalid="ignore", divide="ignore"):
        rhats = np.concatenate(
            [_finite(az.rhat(idata, var_names=[n])[n]) for n in names] or [np.array([])]
        )
        esss = np.concatenate(
            [_finite(az.ess(idata, var_names=[n])[n]) for n in names] or [np.array([])]
        )
    rhat = float(rhats.max()) if rhats.size else float("nan")
    ess = float(esss.min()) if esss.size else float("nan")
    post = IndexPosterior(
        weights=np.asarray(s["w"]),
        beta=np.asarray(s["beta"]),
        channels=tuple(channels),
        picked=tuple(picked),
        form=form,
        rhat_max=rhat,
        ess_min=ess,
        divergences=int(np.sum(mcmc.get_extra_fields()["diverging"])),
        sampler=sampler_effort(mcmc),
        # The residual SD a partial R² divides by includes the entity intercept.
        sigma=(
            np.sqrt(np.asarray(s["sigma"]) ** 2 + np.asarray(s["sigma_u"]) ** 2)
            if "sigma_u" in s
            else np.asarray(s["sigma"]) if "sigma" in s else None
        ),
        radius_weights=np.asarray(s["radius_w"]) if "radius_w" in s else None,
        peak_radius=np.exp(np.asarray(s["mu"])) if "mu" in s else None,
        kernel_width=np.asarray(s["kw"]) if "kw" in s else None,
        aggregator_weights=np.asarray(s["a"]) if "a" in s else None,
        radii=tuple(int(r) for r in radii),
        stats=tuple(stats),
        radius_kernel=radius_kernel,
        radius_prior=radius_prior,
        rung_sd=None if rung_sd is None else np.asarray(rung_sd, dtype=np.float64),
        rung_area=(
            None if rung_area is None else np.asarray(rung_area, dtype=np.float64)
        ),
        priors=priors,
    )
    # The grid is in the model, so the cell the composite is built from is the
    # posterior's own projection rather than a pick made before it ran.
    if post.radius_weights is not None and post.aggregator_weights is not None:
        post.picked = post.projected_pick()
    return post


def rung_sd_from(column_sd, channel_index, stats) -> np.ndarray:
    """Per-channel, per-rung SD of the mean-statistic column, from ``prep``.

    The distance-decay summaries read the kernel on the raw exposure scale
    through these. Without a ``mean`` column, the SDs are averaged over stats.
    """
    sd = np.asarray(column_sd, dtype=np.float64)[list(channel_index)]
    if "mean" in stats:
        return sd[:, :, list(stats).index("mean")]
    with np.errstate(invalid="ignore"):
        return np.nanmean(sd, axis=-1)


def grid_posterior(
    Xr,
    yr,
    *,
    channels,
    channel_index,
    radii,
    stats,
    radius_idx,
    form,
    picked,
    radius_kernel="lognormal",
    aggregator="dirichlet",
    draws=800,
    warmup=800,
    chains=4,
    seed=42,
    column_sd=None,
    radius_prior="rungs",
    entities=None,
    design=None,
    warm_start=None,
    priors=None,
):
    """The joint model over the whole grid of the index channels, summarised.

    ``radius_idx`` lists each channel's own rungs; every other rung is masked
    out of its kernel. Returns ``(posterior, grid, grid_kwargs)`` so a caller
    can refit the same model, e.g. for :func:`null_calibration`. ``entities``
    (a panel's entity per row) adds the per-entity intercept of :func:`fit`,
    and ``design`` the synergy form's terms; both travel in ``grid_kwargs``.
    ``warm_start`` (:func:`warm_start_from`, :func:`synergy_warm_start`)
    starts the sampler from another fit; the posterior's own adapted sampler
    is returned as ``posterior.warm_start`` for the next fit. ``priors``
    (:data:`PRIOR_KEYS`) travel in ``grid_kwargs`` too, so every refit uses
    them; the posterior records them resolved.
    """
    grid = np.asarray(Xr)[:, list(channel_index), :, :]
    radius_mask = np.zeros((len(channels), len(radii)), dtype=bool)
    for ci, allowed in enumerate(radius_idx):
        radius_mask[ci, list(allowed)] = True
    grid_kwargs = {
        "radii": radii,
        "stats": stats,
        "radius_mask": radius_mask,
        "radius_kernel": radius_kernel,
        "aggregator": aggregator,
        "radius_prior": radius_prior,
        "entities": entities,
        "design": design,
        "design_channels": tuple(channel_index),
        "priors": priors,
    }
    mcmc = fit(
        grid,
        yr,
        form=form,
        draws=draws,
        warmup=warmup,
        chains=chains,
        seed=seed,
        warm_start=warm_start,
        **grid_kwargs,
    )
    post = posterior_from(
        mcmc,
        channels=channels,
        picked=picked,
        form=form,
        radii=radii,
        stats=stats,
        radius_kernel=radius_kernel,
        radius_prior=radius_prior,
        rung_sd=(
            None if column_sd is None else rung_sd_from(column_sd, channel_index, stats)
        ),
        priors=resolve_priors(
            priors,
            n_channels=len(channels),
            n_terms=len(synergy_combos(len(channels))) if form == "synergy" else 0,
            radii=radii,
            radius_prior=radius_prior,
            radius_mask=radius_mask,
            n_stats=len(stats),
        ),
    )
    post.warm_start = warm_start_from(mcmc)
    return post, grid, grid_kwargs


# ────────────────────────────────────────────────────────────────────
# Reproducibility and honesty loops
# ────────────────────────────────────────────────────────────────────


def _discovery_shuffle(task):
    """Sweep on train, fit the winning form, score on the held-out rows."""
    Zpath, shape, y, cols_per_channel, forms, seed, frac, groups, design = task
    z = np.memmap(Zpath, dtype=np.float64, mode="r", shape=shape)
    te = _holdout(len(y), seed, frac, groups)
    tr = ~te
    combos = list(itertools.product(*cols_per_channel))
    ztr = np.asarray(z[tr])
    best = _best_combo(ztr, y[tr], combos)
    if best is None:
        return None

    E = form_columns(forms, z, best, design)
    out = {"columns": tuple(best)}
    for form in forms:
        apply_fn, params = build_index(E[form][tr], y[tr])
        out[form] = {
            "train_t": _tstat(apply_fn(E[form][tr]), y[tr]),
            "test_t": _tstat(apply_fn(E[form][te]), y[te]),
            "weights": np.asarray(params["weights"]).tolist(),
        }
    out["form"], out["form_inner"] = choose_form(
        {f: e[tr] for f, e in E.items()},
        y[tr],
        seed=seed + _FORM_SEED_OFFSET,
        groups=None if groups is None else np.asarray(groups)[tr],
    )
    return out


def repeated_discovery(
    X,
    radii,
    stats,
    y,
    *,
    channels,
    channel_index,
    radius_idx=None,
    forms=FORMS,
    reps=5,
    shuffles=12,
    frac=0.25,
    seed=0,
    workers=None,
    cancel_check=None,
    groups=None,
    design=None,
):
    """Independent repeats of sweep -> fit -> score.

    Each replicate gets its own seed stream, so agreement across replicates is
    reproducibility rather than one long correlated run. ``groups`` holds out
    whole groups in every split and ``design`` enables the synergy form, as in
    :func:`sweep`.
    """
    n_radii, n_stats = X.shape[2], X.shape[3]
    if radius_idx is None:
        radius_idx = [list(range(n_radii))] * len(channels)
    forms = eligible_forms(forms, len(channels), design is not None)
    cols = candidate_columns(channel_index, radius_idx, n_radii, n_stats)
    flat = np.ascontiguousarray(X.reshape(len(X), -1))

    fd, path = tempfile.mkstemp(suffix=".geofuse-disc")
    os.close(fd)
    try:
        mm = np.memmap(path, dtype=np.float64, mode="w+", shape=flat.shape)
        mm[:] = flat
        mm.flush()
        del mm
        tasks = [
            (
                path,
                flat.shape,
                y,
                cols,
                tuple(forms),
                10_000 * (rep + 1) + b,
                frac,
                groups,
                design,
            )
            for rep in range(reps)
            for b in range(shuffles)
        ]
        n_workers = workers or parallel.process_worker_count(len(tasks))
        res = [
            r
            for r in _map(_discovery_shuffle, tasks, n_workers, cancel_check)
            if r is not None
        ]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    picks: dict = {}
    for r in res:
        key = (_decode(r["columns"], n_radii, n_stats, radii, stats), r["form"])
        picks[key] = picks.get(key, 0) + 1
    per_form = {
        f: {
            "train_t": float(np.mean([r[f]["train_t"] for r in res])),
            "test_t": float(np.mean([r[f]["test_t"] for r in res])),
            "weights_mean": np.mean([r[f]["weights"] for r in res], axis=0).tolist(),
            "weights_sd": np.std([r[f]["weights"] for r in res], axis=0).tolist(),
        }
        for f in forms
    }
    for f in per_form:
        per_form[f]["shrinkage"] = per_form[f]["train_t"] - per_form[f]["test_t"]
    return {
        "n_results": len(res),
        "reps": reps,
        "shuffles": shuffles,
        "pick_counts": {
            str(k): v for k, v in sorted(picks.items(), key=lambda kv: -kv[1])
        },
        "distinct_picks": len(picks),
        "per_form": per_form,
        "form_counts": {f: sum(r["form"] == f for r in res) for f in forms},
        "chosen_test_t": (
            float(np.mean([r[r["form"]]["test_t"] for r in res]))
            if res
            else float("nan")
        ),
    }


def _gain_split(task):
    """One split: every standalone and the composite, same held-out rows."""
    path, shape, y, cols, per_channel_cols, forms, seed, frac, groups, design = task
    z = np.memmap(path, dtype=np.float64, mode="r", shape=shape)
    te = _holdout(len(y), seed, frac, groups)
    tr = ~te
    out = {}

    # One gather of the training rows, reused by every candidate below. The
    # memmap is disk-backed, so re-slicing it per candidate would re-read the
    # whole training block hundreds of thousands of times.
    ztr = np.asarray(z[tr])

    train_t = {}
    cg, cy, syy = _centred(ztr, y[tr])
    for ci, single in enumerate(per_channel_cols):
        # Each column's training |t| from the centred cross-products; the
        # winner's is recomputed from its rows, which the channel pick reads.
        single = np.asarray(single, dtype=np.int64)
        v = _train_t(
            np.ones((len(single), 1)),
            cg[single, single][:, None, None],
            cy[single][:, None],
            syy,
            int(tr.sum()),
        )
        best = int(single[int(np.argmax(np.where(np.isfinite(v), v, -np.inf)))])
        e = np.asarray(z[:, best])
        out[f"ch{ci}"] = _tstat(e[te], y[te])
        train_t[f"ch{ci}"] = _tstat(ztr[:, best], y[tr])

    combos = list(itertools.product(*cols))
    best = _best_combo(ztr, y[tr], combos)
    E = form_columns(forms, z, best, design)
    scores = {}
    for form in forms:
        apply_fn, _ = build_index(E[form][tr], y[tr])
        scores[form] = _tstat(apply_fn(E[form][te]), y[te])
    # The form is chosen on the training rows; the held-out score of every
    # form stays as a diagnostic, and their maximum is labelled optimistic.
    form, _ = choose_form(
        {f: e[tr] for f, e in E.items()},
        y[tr],
        seed=seed + _FORM_SEED_OFFSET,
        groups=None if groups is None else np.asarray(groups)[tr],
    )
    out["cgi"] = scores[form]
    out["cgi_form"] = form
    out["cgi_by_form"] = scores
    out["cgi_max_over_forms_optimistic"] = max(scores.values())

    # Best standalone chosen on TRAIN. Choosing it on the held-out scores
    # selects on the test rows and inflates the comparator.
    pick = max(train_t, key=lambda k: train_t[k])
    out["best_single"] = out[pick]
    out["picked_channel"] = pick
    out["gain"] = out["cgi"] - out["best_single"]
    out["gain_first"] = out["cgi"] - out["ch0"]
    return out


def holdout_gain(
    X,
    y,
    *,
    channels,
    channel_index,
    radius_idx=None,
    forms=FORMS,
    splits=20,
    frac=0.25,
    seed=0,
    workers=None,
    cancel_check=None,
    groups=None,
    design=None,
):
    """Composite vs each standalone on the same held-out rows, split by split.

    Both sides make their choices on training rows: the standalone channel and
    the composite's form alike. ``gain_p`` is the one-sided Nadeau–Bengio
    corrected resampled t-test of a positive mean gain: the per-split gains
    share most of their training rows, so their variance is inflated by
    ``1/S + n_test/n_train`` before the t on ``S − 1`` degrees of freedom.
    It is ``None`` when fewer than two splits give a gain, or all give the same
    one. ``groups`` holds out whole groups in every split and ``design``
    enables the synergy form, as in :func:`sweep`.
    """
    from scipy import stats as _stats

    n_radii, n_stats = X.shape[2], X.shape[3]
    if radius_idx is None:
        radius_idx = [list(range(n_radii))] * len(channels)
    forms = eligible_forms(forms, len(channels), design is not None)
    cols = candidate_columns(channel_index, radius_idx, n_radii, n_stats)
    flat = np.ascontiguousarray(X.reshape(len(X), -1))

    fd, path = tempfile.mkstemp(suffix=".geofuse-gain")
    os.close(fd)
    try:
        mm = np.memmap(path, dtype=np.float64, mode="w+", shape=flat.shape)
        mm[:] = flat
        mm.flush()
        del mm
        base = [
            (
                path,
                flat.shape,
                y,
                cols,
                cols,
                tuple(forms),
                seed + s,
                frac,
                groups,
                design,
            )
            for s in range(splits)
        ]
        n_workers = workers or parallel.process_worker_count(len(base))
        obs = _map(_gain_split, base, n_workers, cancel_check)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    g = np.array([r["gain"] for r in obs], dtype=np.float64)
    finite = g[np.isfinite(g)]
    observed = float(finite.mean()) if finite.size else float("nan")
    gain_t = gain_p = None
    if finite.size >= 2:
        corrected = (1.0 / finite.size + frac / (1.0 - frac)) * finite.var(ddof=1)
        if corrected > 0:
            gain_t = observed / math.sqrt(float(corrected))
            gain_p = float(_stats.t.sf(gain_t, finite.size - 1))
    out = {
        "cgi": float(np.mean([r["cgi"] for r in obs])),
        "best_single": float(np.mean([r["best_single"] for r in obs])),
        "gain": observed,
        "gain_t": gain_t,
        "gain_p": gain_p,
        "gain_won": int((g > 0).sum()),
        "splits": splits,
        "cgi_max_over_forms_optimistic": float(
            np.mean([r["cgi_max_over_forms_optimistic"] for r in obs])
        ),
        "cgi_by_form": {
            f: float(np.mean([r["cgi_by_form"][f] for r in obs])) for f in forms
        },
        "form_counts": {f: sum(r["cgi_form"] == f for r in obs) for f in forms},
    }
    for ci, name in enumerate(channels):
        out[f"standalone_{name}"] = float(np.mean([r[f"ch{ci}"] for r in obs]))
    return out


def _permuted(y, seed: int, entities=None, waves=None) -> np.ndarray:
    """``y`` permuted for one null refit.

    Without ``entities`` the rows are permuted freely. With them (a panel's
    entity per row, and optionally its wave) whole entity histories are swapped
    between entities with the same pattern of waves, so a permuted outcome keeps
    its within-entity correlation and its wave structure, and only its link to
    the exposure is broken.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    if entities is None:
        return rng.permutation(y)
    _, ent = np.unique(np.asarray(entities), return_inverse=True)
    wave = (
        np.zeros(len(y), dtype=np.int64)
        if waves is None
        else np.unique(np.asarray(waves), return_inverse=True)[1]
    )
    order = np.lexsort((wave, ent))
    starts = np.flatnonzero(np.r_[True, np.diff(ent[order]) != 0])
    blocks = np.split(order, starts[1:])
    by_pattern: dict = {}
    for b, rows in enumerate(blocks):
        by_pattern.setdefault(tuple(wave[rows]), []).append(b)
    out = y.copy()
    for members in by_pattern.values():
        for dst, src in zip(members, rng.permutation(members), strict=True):
            out[blocks[dst]] = y[blocks[src]]
    return out


def _null_fit(task):
    """One permuted refit. Reads the exposure from a memmap, not from the pipe.

    The joint model is handed the whole grid, which is orders of magnitude
    larger than a column per channel; sending a copy to each of n workers is
    what exhausts the pipe rather than the fitting. With a form choice attached,
    the form is re-chosen on the permuted outcome before the refit; a warm
    start is used only when that form is the main fit's, whose sampler it is.
    """
    path, shape, y, form, seed, kwargs, choice, panel = task
    E = np.asarray(np.memmap(path, dtype=np.float64, mode="r", shape=shape))
    groups, entities, waves = panel
    yp = _permuted(y, seed, entities, waves)
    if choice is not None:
        Ef = {
            f: np.asarray(np.memmap(p, dtype=np.float64, mode="r", shape=sh))
            for f, p, sh in choice
        }
        chosen, _ = choose_form(Ef, yp, seed=seed + _FORM_SEED_OFFSET, groups=groups)
        if chosen != form:
            kwargs = {k: v for k, v in kwargs.items() if k != "warm_start"}
        form = chosen
    m = fit(E, yp, form=form, draws=300, warmup=300, chains=2, seed=seed, **kwargs)
    b = np.asarray(m.get_samples()["beta"])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return int(lo > 0 or hi < 0), form


def _null_fit_linear(task):
    """One permuted refit of the linear form from its cross-products.

    The permuted outcome changes only ``X'y`` (and nothing in ``y'y``), which
    the caller computes; the cross-product matrix is read from a memmap, so the
    exposure tensor never reaches the worker.
    """
    path, p, shape, cy, yy, form, seed, kwargs = task
    S = np.asarray(np.memmap(path, dtype=np.float64, mode="r", shape=(p, p)))
    cross = {"shape": shape, "S": S, "cy": cy, "yy": yy}
    m = fit(
        None,
        None,
        form=form,
        draws=300,
        warmup=300,
        chains=2,
        seed=seed,
        cross_products=cross,
        **kwargs,
    )
    b = np.asarray(m.get_samples()["beta"])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return int(lo > 0 or hi < 0), form


# Below this many permuted refits the false-positive rate is too imprecise to
# support a calibration claim: 0 of 16 is compatible with a true rate of 20.6 %.
NULL_RUNS_FOR_CLAIM = 100
# Documented setting for a final, reported run.
NULL_RUNS_PUBLICATION = 200


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for ``k`` successes in ``n`` trials."""
    from scipy.stats import beta

    if n <= 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    lo = 0.0 if k <= 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _write_memmap(arr: np.ndarray, suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    mm = np.memmap(path, dtype=np.float64, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm
    return path


def null_calibration(
    E,
    y,
    *,
    form="linear",
    n=16,
    workers=None,
    cancel_check=None,
    reselect_form=False,
    form_E=None,
    groups=None,
    entities=None,
    waves=None,
    warm_start=None,
    **fit_kwargs,
):
    """How often the beta interval excludes zero on a permuted outcome (~5 %).

    ``E`` and ``fit_kwargs`` are handed to :func:`fit` unchanged, so passing the
    full grid re-estimates the radius profile and the aggregator blend on every
    permuted refit. What that prices in is exactly what the model contains: with
    the grid inside, the scale and the aggregator are integrated over rather
    than selected, and this rate covers them.

    ``reselect_form`` extends that to the functional form: each permuted
    outcome re-runs :func:`choose_form` on ``form_E`` — each candidate form's
    columns at the sweep's pick (:func:`form_columns`) — before the refit. What
    the rate still cannot cover is the channel list and the covariate set, so a
    clean rate is not a licence to read the interval as though those had been
    pre-specified.

    The rate carries an exact (Clopper-Pearson) 95 % interval. Fewer than
    :data:`NULL_RUNS_FOR_CLAIM` runs is flagged ``imprecise``; use
    :data:`NULL_RUNS_PUBLICATION` for a final run.

    On a panel, ``entities`` (and ``waves``) make each permutation swap whole
    entity histories (:func:`_permuted`); ``groups`` holds out whole groups in
    the form re-choice, as in :func:`sweep`.

    One fit per process: numpyro recompiles per call, so a serial loop pays the
    JAX compile n times over.

    The linear form without a per-entity intercept and without form re-choice
    refits from the columns' cross-products (:func:`linear_cross_products`),
    computed once: each task carries only its permuted ``X'y``. ``warm_start``
    (the main fit's :func:`warm_start_from`) starts every refit from the main
    fit's adapted sampler with a short warm-up. A progress line is logged
    about every tenth of the refits.
    """
    E = np.ascontiguousarray(np.asarray(E, dtype=np.float64))
    if reselect_form and not form_E:
        raise ValueError("reselect_form needs form_E, each form's columns.")
    entities = panel_entities(entities, warn=False)
    sufficient = (
        form == "linear"
        and not reselect_form
        and entities is None
        and fit_kwargs.get("likelihood", "auto") == "auto"
    )
    started = time.perf_counter()
    every = max(1, n // 10)

    def progress(done: int, total: int) -> None:
        if done % every and done != total:
            return
        elapsed = time.perf_counter() - started
        logger.info(
            "Null calibration: %d / %d refits (%.0f s, ~%.0f s left).",
            done,
            total,
            elapsed,
            elapsed / done * (total - done),
        )

    paths = []
    try:
        n_workers = workers or min(n, parallel.process_worker_count(n))
        if sufficient:
            cross = linear_cross_products(E, y, fit_kwargs.get("radius_mask"))
            paths.append(_write_memmap(cross["S"], ".geofuse-null-cross"))
            kwargs = {
                k: v
                for k, v in fit_kwargs.items()
                if k not in ("design", "design_channels")
            }
            kwargs.update(entities=None, warm_start=warm_start)
            p = cross["S"].shape[0]
            tasks = []
            for i in range(n):
                yp = _permuted(y, 3_000 + i)
                tasks.append(
                    (
                        paths[0],
                        p,
                        cross["shape"],
                        cross["Xc"].T @ yp,
                        float(yp @ yp),
                        form,
                        3_000 + i,
                        kwargs,
                    )
                )
            del cross
            results = _map(_null_fit_linear, tasks, n_workers, cancel_check, progress)
        else:
            paths.append(_write_memmap(E, ".geofuse-null"))
            choice = None
            if reselect_form:
                choice = []
                for f, cols in form_E.items():
                    Ef = np.ascontiguousarray(np.asarray(cols, dtype=np.float64))
                    paths.append(_write_memmap(Ef, ".geofuse-null-form"))
                    choice.append((f, paths[-1], Ef.shape))
            panel = (groups, entities, waves)
            kwargs = dict(fit_kwargs, entities=entities, warm_start=warm_start)
            tasks = [
                (paths[0], E.shape, y, form, 3_000 + i, kwargs, choice, panel)
                for i in range(n)
            ]
            results = _map(_null_fit, tasks, n_workers, cancel_check, progress)
    finally:
        for path in paths:
            try:
                os.unlink(path)
            except OSError:
                pass

    k = int(sum(hit for hit, _ in results))
    lo, hi = clopper_pearson(k, n)
    out = {
        "runs": n,
        "excluded_zero": k,
        "rate": float(k) / max(n, 1),
        "rate_ci_low": lo,
        "rate_ci_high": hi,
        "imprecise": n < NULL_RUNS_FOR_CLAIM,
        "reselect_form": bool(reselect_form),
        "likelihood": "cross_products" if sufficient else "rows",
        "warm_start": (
            {
                "warmup": int(warm_start.get("warmup", NULL_WARMUP_WARM)),
                "step_size": float(warm_start["step_size"]),
                "adapt_mass_matrix": bool(warm_start.get("adapt_mass_matrix")),
            }
            if warm_start
            else None
        ),
        "elapsed_s": float(time.perf_counter() - started),
    }
    if reselect_form:
        out["form_counts"] = {f: sum(fm == f for _, fm in results) for f in form_E}
    if out["imprecise"]:
        out["note"] = (
            f"{n} runs: rate too imprecise to support a calibration claim "
            f"(exact 95% CI {lo:.1%} to {hi:.1%}); use "
            f"{NULL_RUNS_PUBLICATION} for a final run."
        )
        logger.warning("Null calibration: %s", out["note"])
    return out


def _selfcheck():
    """Planted signal on synthetic columns: the sweep must find the right one."""
    rng = np.random.default_rng(0)
    n, n_radii, n_stats = 1500, 4, 3
    X = rng.normal(size=(n, 2, n_radii, n_stats))
    truth = X[:, 1, 2, 1]
    y = 0.6 * truth + rng.normal(size=n)
    yr, Xr = prep(X, y, None)
    res = sweep(
        Xr,
        np.array([200.0, 400.0, 600.0, 800.0]),
        ["mean", "p50", "p90"],
        yr,
        channels=("a", "b"),
        channel_index=(0, 1),
        splits=6,
        workers=2,
    )
    assert res.picked[1] == (600, "p50"), res.picked

    Z = Xr.reshape(n, -1)[:, list(res.columns)]
    kept, w = simplex_fit(Z.T @ Z, Z.T @ yr)
    assert abs(w.sum() - 1.0) < 1e-9, w
    assert np.all(w >= 0.0), w
    # The planted channel must carry the weight, not the noise channel.
    assert 1 in kept, kept
    print(
        "selfcheck ok:",
        res.picked,
        res.form,
        round(res.score, 2),
        "weights",
        np.round(w, 3),
    )


if __name__ == "__main__":
    _selfcheck()
