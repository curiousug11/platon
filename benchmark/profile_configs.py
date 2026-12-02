"""Time PLATON forward models under different wavelength setups.

For each configuration, report the number of wavelength points the model
computes, the median wall time per spectrum, and how that time splits between
host-side input preparation (NumPy) and the JIT-compiled JAX core.

Usage:
    JAX_PLATFORMS=cpu python3 profile_configs.py [--n 20]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import platon
import platon.transit_depth_calculator as tdc
from platon import _forward_model as fm
from platon.transit_depth_calculator import TransitDepthCalculator

from benchmark_transmission import draw_params, run_one

# Wrap the two stages of compute_depths so each can be timed separately
_STAGE = {"prep": 0.0, "core": 0.0}
_orig_prep, _orig_core = tdc.prepare_forward_inputs, fm.transit_depths_core


def _timed_prep(*a, **k):
    t = time.perf_counter()
    r = _orig_prep(*a, **k)
    _STAGE["prep"] += time.perf_counter() - t
    return r


def _timed_core(*a, **k):
    t = time.perf_counter()
    r = jax.block_until_ready(_orig_core(*a, **k))
    _STAGE["core"] += time.perf_counter() - t
    return r


tdc.prepare_forward_inputs = _timed_prep
fm.transit_depths_core = _timed_core


def log_bins(lo_um, hi_um, R):
    edges = np.exp(np.arange(np.log(lo_um), np.log(hi_um), 1 / R)) * 1e-6
    return np.column_stack([edges[:-1], edges[1:]])


def linear_bins(lo_um, hi_um, n):
    edges = np.linspace(lo_um, hi_um, n + 1) * 1e-6
    return np.column_stack([edges[:-1], edges[1:]])


CONFIGS = [
    # name, downsample, bins
    ("Full grid 0.2-30 um, unbinned", 1, None),
    ("NIRSpec PRISM-like 0.6-5.3 um, R=100 bins", 1, log_bins(0.6, 5.3, 100)),
    ("NIRCam-like 2.45-5.0 um, R=100 bins", 1, log_bins(2.45, 5.0, 100)),
    ("WFC3 G141-like 1.12-1.65 um, 20 bins", 1, linear_bins(1.12, 1.65, 20)),
    ("Full grid, downsample=10", 10, None),
    ("NIRSpec PRISM-like, downsample=10", 10, log_bins(0.6, 5.3, 100)),
    ("WFC3 G141-like, downsample=10", 10, linear_bins(1.12, 1.65, 20)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    print(f"PLATON {platon.__version__} | JAX {jax.__version__} | "
          f"{jax.devices()}", flush=True)

    calcs, rows = {}, []
    for name, downsample, bins in CONFIGS:
        if downsample not in calcs:
            calcs[downsample] = TransitDepthCalculator(downsample=downsample)
        calc = calcs[downsample]
        calc.change_wavelength_bins(bins)
        n_lambda = calc.atm.N_lambda

        rng = np.random.default_rng(args.seed)
        run_one(calc, draw_params(rng))          # warm-up / JIT compile
        times, prep, core = [], [], []
        for _ in range(args.n):
            p = draw_params(rng)
            _STAGE.update(prep=0.0, core=0.0)
            t = time.perf_counter()
            run_one(calc, p)
            times.append(time.perf_counter() - t)
            prep.append(_STAGE["prep"])
            core.append(_STAGE["core"])
        row = {
            "config": name, "downsample": downsample,
            "n_bins": 0 if bins is None else len(bins),
            "n_lambda": int(n_lambda),
            "median_ms": round(1e3 * float(np.median(times)), 1),
            "prep_ms": round(1e3 * float(np.median(prep)), 1),
            "core_ms": round(1e3 * float(np.median(core)), 1),
        }
        rows.append(row)
        print(f"{name:45s} N_lambda={n_lambda:6d}  total {row['median_ms']:7.1f} ms"
              f"  (prep {row['prep_ms']:6.1f}, JAX core {row['core_ms']:6.1f})",
              flush=True)

    out = Path(__file__).parent / "results" / "config_profile.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
