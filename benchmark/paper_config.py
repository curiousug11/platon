"""Time the forward model under the setup described for the PLATON 7 paper's
benchmark (arXiv:2611.26680, "State of the field"): a free-chemistry
transmission retrieval covering 0.8-5.3 um at PLATON's native R~20k.

The paper does not give the bin layout, gas list, layer count or T/P profile,
so these are assumptions: R=100 bins over 0.8-5.3 um, isothermal profile,
H2O/CH4/CO/CO2/NH3/H2S/SO2 as free trace gases with He and H2 filling the
rest. The calculator is built the same way CombinedRetriever builds it
(default opacities, wavelength bins set to the data). Cost depends almost
entirely on the number of wavelength points inside the bins, not on the bin
count or gas list.

Usage:
    JAX_PLATFORMS=cpu python3 paper_config.py [--n 30]
    JAX_PLATFORMS=cpu taskset -c 0 python3 paper_config.py   # one core
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import jax
from platon.constants import R_sun, M_jup, R_jup
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator

from profile_configs import _STAGE, log_bins

TRACE_GASES = ["H2O", "CH4", "CO", "CO2", "NH3", "H2S", "SO2"]


def free_chem_call(calc, rng):
    log_vmrs = rng.uniform(-8, -2, len(TRACE_GASES))
    vmrs = list(10 ** log_vmrs) + [0.15]                    # + He
    vmrs.append(1 - sum(vmrs))                               # H2 filler
    return calc.compute_depths(
        Profile.isothermal(rng.uniform(300, 700)),
        0.23 * R_sun, 0.17 * M_jup, 0.86 * R_jup,
        logZ=None, CO_ratio=None, gases=TRACE_GASES + ["He", "H2"], vmrs=vmrs,
        cloudtop_pressure=10 ** rng.uniform(1, 5))


def eq_chem_call(calc, rng):
    return calc.compute_depths(
        Profile.isothermal(rng.uniform(300, 700)),
        0.23 * R_sun, 0.17 * M_jup, 0.86 * R_jup,
        logZ=rng.uniform(-1, 2), CO_ratio=rng.uniform(0.2, 1.2),
        cloudtop_pressure=10 ** rng.uniform(1, 5))


def time_calls(fn, calc, n, seed):
    rng = np.random.default_rng(seed)
    fn(calc, rng)                                   # warm-up / JIT compile
    total, core = [], []
    for _ in range(n):
        _STAGE.update(prep=0.0, core=0.0)
        t = time.perf_counter()
        _, depths, _ = fn(calc, rng)
        total.append(time.perf_counter() - t)
        core.append(_STAGE["core"])
        assert np.all(np.isfinite(depths))
    return 1e3 * float(np.median(total)), 1e3 * float(np.median(core))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    n_cores = len(os.sched_getaffinity(0))

    calc = TransitDepthCalculator()
    calc.change_wavelength_bins(log_bins(0.8, 5.3, 100))
    n_lambda = calc.atm.N_lambda

    rows = []
    for name, fn in [("free chemistry", free_chem_call),
                     ("equilibrium chemistry", eq_chem_call)]:
        total, core = time_calls(fn, calc, args.n, args.seed)
        rows.append({"chemistry": name, "cores": n_cores,
                     "n_lambda": int(n_lambda), "n_bins": 189,
                     "median_ms": round(total, 1), "core_ms": round(core, 1),
                     "us_per_point": round(1e3 * total / n_lambda, 2)})
        print(f"cores={n_cores}  0.8-5.3 um ({n_lambda} pts)  {name:22s} "
              f"median {total:6.1f} ms  (JAX core {core:6.1f})", flush=True)

    out = Path(__file__).parent / "results" / "paper_config.json"
    prev = json.loads(out.read_text()) if out.exists() else []
    prev = [r for r in prev if r["cores"] != n_cores] + rows
    out.write_text(json.dumps(sorted(prev, key=lambda r: (r["cores"], r["chemistry"])),
                              indent=2))


if __name__ == "__main__":
    main()
