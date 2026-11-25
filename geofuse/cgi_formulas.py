"""Composite Greenery Index (CGI) formula registry.

Single source of truth for how a discovered parameter set becomes a numeric
greenery value at each sample. The fusion engine's objective, test
evaluation, ``apply_fusion``, and composite-raster generation all route
through :func:`compute_cgi` so the four call sites can never drift apart.

Formulas
--------

``weighted_average`` / ``weighted_average_gvi``
    A weighted average of the raw channel values. The posterior estimates the
    weights on standardised channels (its influence shares); the discovery
    divides each by the channel's covariate-adjusted SD, so the average of the
    raw values is the fitted index up to a shift and a positive scale. Weights
    are recorded as shares of 100; the formula renormalizes by their total.

``synergy_gm`` / ``synergy_gm_gvi``
    Main terms plus the geometric mean of every channel pair and of the
    triple, on the raw channel values::

        CGI = w_N · NDVI + w_V · Veg + w_T · Ter
            + w_NV · √(NDVI⁺ · Veg) + w_NT · √(NDVI⁺ · Ter) + w_TV · √(Ter · Veg)
            + w_NVT · ∛(NDVI⁺ · Veg · Ter)

    with ``x⁺ = max(x, 0)`` inside the interactions only, so a negative NDVI
    (water, bare surfaces) adds no synergy but still enters its main term.
    Every term is on its channels' own physical scale, so a cell's value does
    not depend on the study it was fitted in. Seven weights recorded as shares
    of 100; with the interaction weights at 0 it is the weighted average.

The ``_gvi`` variants take the channels ``ndvi`` and ``gvi``; the others
``ndvi``, ``veg`` and ``terrain``. The discovery engine solves the
simplex-constrained weights in closed form and reports posterior means, which
arrive here as shares of 100.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# ────────────────────────────────────────────────────────────────────
# Public formula names
# ────────────────────────────────────────────────────────────────────

WEIGHTED_AVERAGE = "weighted_average"
SYNERGY_GM = "synergy_gm"
WEIGHTED_AVERAGE_GVI = "weighted_average_gvi"
SYNERGY_GM_GVI = "synergy_gm_gvi"
GVI = "gvi"

ALL_CHANNELS: tuple[str, ...] = ("veg", "terrain", "ndvi")
_GVI_CHANNELS: tuple[str, ...] = ("ndvi", "gvi")

#: Mapping from canonical channel name to its 1-D values array for one batch
#: of samples: the aggregated channel values.
ComponentDict = dict[str, np.ndarray]


@dataclass(frozen=True)
class CGIFormula:
    """Static descriptor for one CGI formula.

    The ``*_keys`` tuples let the UI and reporting code introspect a formula's
    parameter shape without hard-coding any names.
    """

    name: str
    main_weight_keys: tuple[str, ...]
    interaction_weight_keys: tuple[str, ...]
    compute: Callable[[dict, ComponentDict], np.ndarray]
    channel_active: Callable[[dict], dict[str, bool]]

    @property
    def weight_keys(self) -> tuple[str, ...]:
        return self.main_weight_keys + self.interaction_weight_keys


# ────────────────────────────────────────────────────────────────────
# Weighted average
# ────────────────────────────────────────────────────────────────────


def _weighted(chans: tuple[str, ...], keys: tuple[str, ...], *, onto_zero: bool):
    """A weighted average of ``chans`` with weights ``keys``.

    The weights and the terms are added left to right in the order of
    ``chans`` (not with ``sum``, whose compensated float summation rounds
    differently); with ``onto_zero`` the terms are added onto an array of
    zeros, else onto the first term. The two differ only in the sign of a sum
    of negative zeros.
    """

    def compute(params: dict, components: ComponentDict) -> np.ndarray:
        raw = [np.asarray(components[c]) for c in chans]
        dt = np.result_type(*[a.dtype for a in raw], np.float32)
        arrs = [np.asarray(a, dtype=dt) for a in raw]
        w = [float(params.get(k, 0)) for k in keys]
        total = w[0]
        for wi in w[1:]:
            total += wi
        if total <= 0:
            return np.full_like(arrs[0], np.nan, dtype=dt)
        first = dt.type(w[0] / total) * arrs[0]
        out = np.zeros_like(arrs[0], dtype=dt) + first if onto_zero else first
        for wi, a in zip(w[1:], arrs[1:], strict=True):
            out = out + dt.type(wi / total) * a
        return out

    def active(params: dict) -> dict[str, bool]:
        return {
            c: float(params.get(k, 0)) > 0 for c, k in zip(chans, keys, strict=True)
        }

    return compute, active


# ────────────────────────────────────────────────────────────────────
# Geometric-mean synergy
# ────────────────────────────────────────────────────────────────────


def synergy_combos(n: int) -> list[tuple[int, ...]]:
    """Channel index sets of the interaction terms: every pair, then the triple."""
    return [c for k in range(2, n + 1) for c in itertools.combinations(range(n), k)]


def synergy_terms(values, xp=np) -> list:
    """Term columns of the geometric-mean synergy form, in weight-key order.

    The channels themselves, then the geometric mean of each
    :func:`synergy_combos` set with every channel clipped at 0. ``xp`` is the
    array module (``numpy`` or ``jax.numpy``).
    """
    pos = [xp.maximum(v, 0) for v in values]
    out = list(values)
    for combo in synergy_combos(len(values)):
        prod = pos[combo[0]]
        for i in combo[1:]:
            prod = prod * pos[i]
        # The root's slope is infinite at 0; the inner ``where`` keeps a
        # gradient taken through it finite.
        safe = xp.where(prod > 0, prod, 1.0)
        out.append(xp.where(prod > 0, safe ** (1.0 / len(combo)), 0.0))
    return out


def _geomean_synergy(chans: tuple[str, ...], keys: tuple[str, ...]):
    combos = synergy_combos(len(chans))
    involves = [{i} for i in range(len(chans))] + [set(c) for c in combos]

    def compute(params: dict, components: ComponentDict) -> np.ndarray:
        raw = [np.asarray(components[c]) for c in chans]
        dt = np.result_type(*[a.dtype for a in raw], np.float32)
        terms = synergy_terms([a.astype(dt, copy=False) for a in raw])
        w = [float(params.get(k, 0)) for k in keys]
        total = sum(w)
        if total <= 0:
            return np.full_like(terms[0], np.nan, dtype=dt)
        out = np.zeros_like(terms[0], dtype=dt)
        for wi, t in zip(w, terms, strict=True):
            if wi:
                out = out + dt.type(wi / total) * t
        return out

    def active(params: dict) -> dict[str, bool]:
        return {
            c: any(
                float(params.get(k, 0)) > 0
                for k, s in zip(keys, involves, strict=True)
                if i in s
            )
            for i, c in enumerate(chans)
        }

    return compute, active


# ────────────────────────────────────────────────────────────────────
# Registry + public API
# ────────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, CGIFormula] = {}
# Per formula: channel → the main weight key that carries it alone, in the
# order :func:`formula_channels` reports the channels.
_CHANNEL_MAIN_KEY: dict[str, dict[str, str]] = {}


def _register(name, chans, main, inter, compute, active) -> None:
    _REGISTRY[name] = CGIFormula(
        name=name,
        main_weight_keys=main,
        interaction_weight_keys=inter,
        compute=compute,
        channel_active=active,
    )
    _CHANNEL_MAIN_KEY[name] = dict(zip(chans, main, strict=True))


_SYN_MAIN_KEYS = ("w_ndvi", "w_veg", "w_ter")
_SYN_INTER_KEYS = ("w_ndvi_veg", "w_ndvi_ter", "w_ter_veg", "w_ndvi_veg_ter")
_GVI_MAIN_KEYS = tuple(f"w_{c}" for c in _GVI_CHANNELS)
_GVI_WEIGHT_KEYS = tuple(f"{c}_weight" for c in _GVI_CHANNELS)

_register(
    WEIGHTED_AVERAGE,
    ("ndvi", "veg", "terrain"),
    ("ndvi_weight", "veg_weight", "terrain_weight"),
    (),
    *_weighted(
        ALL_CHANNELS, ("veg_weight", "terrain_weight", "ndvi_weight"), onto_zero=False
    ),
)
_register(
    WEIGHTED_AVERAGE_GVI,
    _GVI_CHANNELS,
    _GVI_WEIGHT_KEYS,
    (),
    *_weighted(_GVI_CHANNELS, _GVI_WEIGHT_KEYS, onto_zero=True),
)
_register(
    SYNERGY_GM,
    ("ndvi", "veg", "terrain"),
    _SYN_MAIN_KEYS,
    _SYN_INTER_KEYS,
    *_geomean_synergy(("ndvi", "veg", "terrain"), _SYN_MAIN_KEYS + _SYN_INTER_KEYS),
)
_register(
    SYNERGY_GM_GVI,
    _GVI_CHANNELS,
    _GVI_MAIN_KEYS,
    ("w_ndvi_gvi",),
    *_geomean_synergy(_GVI_CHANNELS, _GVI_MAIN_KEYS + ("w_ndvi_gvi",)),
)


def available_formulas() -> list[str]:
    """Stable-ordered list of registered formula names."""
    return sorted(_REGISTRY)


def get_formula(name: str) -> CGIFormula:
    """Return the formula descriptor for ``name`` or raise ``ValueError``."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown CGI formula '{name}'. Expected one of {available_formulas()}."
        ) from exc


def compute_cgi(formula: str, params: dict, components: ComponentDict) -> np.ndarray:
    """Evaluate ``formula`` at ``components`` with the recorded ``params``.

    ``components`` maps each of the formula's channels to equally-shaped 1-D
    float arrays; the formula renormalizes the weights by their total.
    """
    return get_formula(formula).compute(params, components)


def channel_active(formula: str, params: dict) -> dict[str, bool]:
    """Which channels contribute under ``formula`` for the given ``params``."""
    return get_formula(formula).channel_active(params)


def formula_channels(name: str) -> tuple[str, ...]:
    """Channels a formula consumes, in registry order."""
    return tuple(_CHANNEL_MAIN_KEY[name])


# The registry names a channel set x functional form product. The channel set
# is a job input; the form is picked from held-out data, so the run has to be
# able to move between the two names that share its channels.
_FORM_VARIANTS: dict[tuple[str, ...], dict[str, str]] = {
    ("ndvi", "veg", "terrain"): {"linear": WEIGHTED_AVERAGE, "synergy": SYNERGY_GM},
    _GVI_CHANNELS: {"linear": WEIGHTED_AVERAGE_GVI, "synergy": SYNERGY_GM_GVI},
}


def formula_for(channels: tuple[str, ...], form: str) -> str:
    """Registry name for a channel set and a functional form.

    Falls back to the linear variant for an unknown form, and raises for an
    unknown channel set — a silent wrong-channel formula would report weights
    against the wrong modalities.
    """
    variants = _FORM_VARIANTS[tuple(channels)]
    return variants.get(form, variants["linear"])
