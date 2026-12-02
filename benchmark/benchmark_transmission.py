"""Generate 100 PLATON transmission spectra and benchmark the wall time.

Timing is split into one-time costs (import, calculator construction, first
call with JIT compilation) and the steady-state cost per spectrum, which is
what matters for retrievals and grids.

Usage:
    JAX_PLATFORMS=cpu python3 benchmark_transmission.py [--n 100] [--seed 42]
"""
import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

T_IMPORT_START = time.perf_counter()
import numpy as np
import jax
import platon
from platon.constants import R_sun, M_jup, R_jup
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator
from platon.errors import AtmosphereError
T_IMPORT = time.perf_counter() - T_IMPORT_START

# Parameter ranges for the random draws (all inside PLATON's grids:
# T 100-4000 K, logZ -2..3, C/O 0.001..2, P 1e-4..1e8 Pa)
RANGES = {
    "T_eq":        (600.0, 2500.0),   # K, isothermal
    "logZ":        (-1.0, 2.0),       # log10 metallicity (solar units)
    "CO_ratio":    (0.2, 1.2),
    "R_star":      (0.6, 1.4),        # R_sun
    "M_planet":    (0.3, 3.0),        # M_jup
    "R_planet":    (0.9, 1.6),        # R_jup
    "log_P_cloud": (2.0, 5.0),        # log10 Pa, used for half the draws
}


def draw_params(rng):
    p = {k: float(rng.uniform(*v)) for k, v in RANGES.items()}
    log_P_cloud = p.pop("log_P_cloud")
    p["cloudtop_pressure"] = 10 ** log_P_cloud if rng.random() < 0.5 else np.inf
    return p


def run_one(calc, p):
    return calc.compute_depths(
        Profile.isothermal(p["T_eq"]),
        p["R_star"] * R_sun, p["M_planet"] * M_jup, p["R_planet"] * R_jup,
        logZ=p["logZ"], CO_ratio=p["CO_ratio"],
        cloudtop_pressure=p["cloudtop_pressure"])


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from saved results in --out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        d = np.load(out / "spectra.npz")
        summary = json.loads((out / "summary.json").read_text())
        make_plot(d["wavelengths_m"], d["depths"], d["T_eq"], d["times_s"],
                  summary, out / "benchmark.png")
        return
    rng = np.random.default_rng(args.seed)

    print(f"PLATON {platon.__version__} | JAX {jax.__version__} | "
          f"devices {jax.devices()} | {os.cpu_count()} CPUs", flush=True)
    print(f"import: {T_IMPORT:.2f} s", flush=True)

    t = time.perf_counter()
    calc = TransitDepthCalculator()
    t_construct = time.perf_counter() - t
    print(f"construct TransitDepthCalculator: {t_construct:.1f} s", flush=True)

    # Warm-up call (not counted): triggers JIT compilation of the forward model
    t = time.perf_counter()
    wavelengths, _, _ = run_one(calc, {
        "T_eq": 1200.0, "logZ": 0.0, "CO_ratio": 0.53, "R_star": 1.0,
        "M_planet": 1.0, "R_planet": 1.2, "cloudtop_pressure": np.inf})
    t_first = time.perf_counter() - t
    print(f"first call (JIT compile + run): {t_first:.2f} s", flush=True)

    params, times, spectra = [], [], []
    n_rejected = 0
    while len(spectra) < args.n:
        p = draw_params(rng)
        t = time.perf_counter()
        try:
            _, depths, _ = run_one(calc, p)
        except AtmosphereError:
            n_rejected += 1   # e.g. unbound atmosphere; redraw
            continue
        dt = time.perf_counter() - t
        params.append(p)
        times.append(dt)
        spectra.append(depths.astype(np.float32))
        if len(spectra) % 10 == 0:
            print(f"  {len(spectra):4d}/{args.n}  last {dt*1e3:7.1f} ms  "
                  f"median so far {np.median(times)*1e3:7.1f} ms", flush=True)

    times = np.array(times)
    spectra = np.array(spectra)
    assert np.all(np.isfinite(spectra)) and np.all(spectra > 0)

    summary = {
        "platon_version": platon.__version__,
        "jax_version": jax.__version__,
        "python": sys.version.split()[0],
        "device": str(jax.devices()[0]),
        "cpu": cpu_model(),
        "n_cpus": os.cpu_count(),
        "n_spectra": int(len(spectra)),
        "n_rejected_draws": n_rejected,
        "n_wavelengths": int(len(wavelengths)),
        "wavelength_range_um": [float(wavelengths.min() * 1e6),
                                float(wavelengths.max() * 1e6)],
        "seed": args.seed,
        "one_time_s": {
            "import": round(T_IMPORT, 3),
            "construct_calculator": round(t_construct, 3),
            "first_call_incl_jit": round(t_first, 3),
            "jit_overhead_est": round(t_first - float(np.median(times)), 3),
        },
        "per_spectrum_ms": {
            "mean": round(float(times.mean() * 1e3), 2),
            "median": round(float(np.median(times) * 1e3), 2),
            "std": round(float(times.std() * 1e3), 2),
            "min": round(float(times.min() * 1e3), 2),
            "p95": round(float(np.percentile(times, 95) * 1e3), 2),
            "max": round(float(times.max() * 1e3), 2),
        },
        "total_loop_s": round(float(times.sum()), 3),
        "throughput_spectra_per_s": round(float(len(times) / times.sum()), 2),
        "peak_rss_gb": round(peak_rss_gb(), 2),
    }

    np.savez_compressed(
        out / "spectra.npz", wavelengths_m=wavelengths.astype(np.float64),
        depths=spectra, times_s=times,
        **{k: np.array([p[k] for p in params]) for k in params[0]})
    with open(out / "params_and_times.csv", "w") as f:
        keys = list(params[0])
        f.write(",".join(["index"] + keys + ["time_ms"]) + "\n")
        for i, (p, dt) in enumerate(zip(params, times)):
            f.write(",".join([str(i)] + [f"{p[k]:.6g}" for k in keys]
                             + [f"{dt*1e3:.3f}"]) + "\n")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    make_plot(wavelengths, spectra, np.array([p["T_eq"] for p in params]),
              times, summary, out / "benchmark.png")


def bin_spectrum(wl, depths, R=100):
    edges = np.exp(np.arange(np.log(wl.min()), np.log(wl.max()), 1 / R))
    idx = np.digitize(wl, edges)
    sums = np.array([np.bincount(idx, weights=d, minlength=len(edges) + 1)
                     for d in np.atleast_2d(depths)])
    counts = np.bincount(idx, minlength=len(edges) + 1)
    ok = counts > 0
    centers = np.bincount(idx, weights=wl, minlength=len(edges) + 1)[ok] / counts[ok]
    return centers, sums[:, ok] / counts[ok]


def make_plot(wl, spectra, T_eq, times, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    BLUE = "#257de0"
    ramp = LinearSegmentedColormap.from_list("seq_blue", [
        "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"])
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 8.2), gridspec_kw={"height_ratios": [1.6, 1]})

    centers, binned = bin_spectrum(wl, spectra, R=100)
    norm = Normalize(T_eq.min(), T_eq.max())
    for i in np.argsort(T_eq):
        ax1.plot(centers * 1e6, binned[i] * 100, color=ramp(norm(T_eq[i])),
                 lw=0.9, alpha=0.75)
    ax1.set_xscale("log")
    ax1.set_xticks([0.3, 0.5, 1, 2, 3, 5, 10, 20, 30])
    ax1.set_xticklabels(["0.3", "0.5", "1", "2", "3", "5", "10", "20", "30"])
    ax1.set_xlim(centers.min() * 1e6, centers.max() * 1e6)
    ax1.set_xlabel("Wavelength (µm)")
    ax1.set_ylabel("Transit depth (%)")
    ax1.grid(True, color=GRID, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.set_title(f"{len(spectra)} random transmission spectra "
                  f"(binned to R = 100 for display)", loc="left",
                  fontsize=12, color=INK)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), ax=ax1,
                      pad=0.015, fraction=0.04)
    cb.set_label("Isothermal temperature (K)", color=INK2)
    cb.outline.set_edgecolor(AXIS)

    ms = times * 1e3
    med = np.median(ms)
    ax2.plot(np.arange(1, len(ms) + 1), ms, "o", color=BLUE, ms=4.5,
             mec="white", mew=0.8)
    ax2.axhline(med, color=INK2, lw=1, ls="--")
    ax2.text(len(ms) + 1, med, f"  median {med:.0f} ms", va="center",
             ha="left", color=INK, fontsize=10)
    ax2.set_xlim(0, len(ms) + 1)
    ax2.set_ylim(0, ms.max() * 1.15)
    ax2.set_xlabel("Spectrum number")
    ax2.set_ylabel("Wall time per spectrum (ms)")
    ax2.grid(True, axis="y", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    one = summary["one_time_s"]
    ax2.set_title("Time per spectrum after warm-up", loc="left",
                  fontsize=12, color=INK)
    fig.text(0.01, 0.005,
             f"PLATON {summary['platon_version']} · JAX {summary['jax_version']} "
             f"on {summary['n_cpus']}-core CPU ({summary['cpu']}) · "
             f"{summary['n_wavelengths']:,} native wavelengths.\nOne-time costs: "
             f"calculator setup {one['construct_calculator']:.0f} s, "
             f"first call incl. JIT {one['first_call_incl_jit']:.1f} s.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"plot saved to {path}")


if __name__ == "__main__":
    main()
