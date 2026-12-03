# PLATON transmission-spectrum benchmark

`benchmark_transmission.py` computes 100 transmission spectra with randomly
drawn parameters and times each one. One-time costs (import, calculator setup,
first call with JIT compilation) are reported separately from the steady-state
time per spectrum.

```bash
JAX_PLATFORMS=cpu python3 benchmark_transmission.py --n 100 --seed 42
python3 benchmark_transmission.py --plot-only   # redraw figure from results/
```

## Setup

- PLATON 7.0, JAX 0.12.1, Python 3.13, CPU only (no GPU)
- 4-core Intel Xeon @ 2.10 GHz, 15 GB RAM
- Native resolution: 100,213 wavelengths, 0.2–30 µm (no binning)
- Isothermal profiles; parameters drawn uniformly (seed 42):

| Parameter | Range |
|---|---|
| Temperature | 600–2500 K |
| log Z (solar units) | −1 to 2 |
| C/O | 0.2–1.2 |
| Stellar radius | 0.6–1.4 R☉ |
| Planet mass | 0.3–3.0 M_J |
| Planet radius (at 1 bar) | 0.9–1.6 R_J |
| Cloud-top pressure | 10²–10⁵ Pa for half the draws, cloud-free otherwise (53 clear / 47 cloudy) |

## Results

| Per spectrum (steady state) | ms |
|---|---|
| Median | 662 |
| Mean ± std | 668 ± 50 |
| Min / p95 / max | 577 / 748 / 886 |

- 100 spectra in 66.8 s, so **1.5 spectra/s**
- No draws rejected (none hit an unbound atmosphere)
- Peak memory: 9.4 GB RSS

| One-time cost | s |
|---|---|
| `import platon` | 0.9 |
| `TransitDepthCalculator()`, data in OS page cache | 8.1 |
| `TransitDepthCalculator()`, cold disk (first run after install) | ~198 |
| First `compute_depths` call (JIT compile + run) | 4.9 |

Changing continuous parameters (T, log Z, C/O, cloud-top pressure, radii,
masses) does not trigger recompilation. Changing the static configuration, such
as switching to a non-isothermal profile or enabling Mie scattering, does
trigger a one-off recompile of a few seconds.

![benchmark](results/benchmark.png)

## Cost vs. wavelength setup (`profile_configs.py`)

The full 0.2–30 µm unbinned grid is PLATON's most expensive setup.
`change_wavelength_bins()` restricts the calculation to wavelengths inside the
bins, and `downsample` thins the opacity grid. Median of 20 random spectra
each, same machine:

| Configuration | Wavelength points | ms / spectrum |
|---|---:|---:|
| Full grid 0.2–30 µm, unbinned (benchmark above) | 100,213 | 677 |
| NIRSpec PRISM-like 0.6–5.3 µm, R = 100 bins | 43,400 | 299 |
| NIRCam-like 2.45–5.0 µm, R = 100 bins | 14,200 | 94 |
| WFC3 G141-like 1.12–1.65 µm, 20 bins | 7,749 | 59 |
| Full grid, `downsample=10` | 10,022 | 66 |
| NIRSpec PRISM-like, `downsample=10` | 4,340 | 32 |
| WFC3 G141-like, `downsample=10` | 775 | 6 |

- Cost is almost linear in the number of wavelength points, at about 7 µs per
  point on this CPU. Host-side input preparation takes about 0.2 ms; the rest
  is the JIT-compiled JAX core.
- Core scaling (NIRCam-like setup): 173 ms on 1 core, 90 ms on 2, 94 ms on 4.
  On this VM, going past 2 cores gives no further speedup.
- At about 7 µs per point, 14 ms per forward model on this CPU would mean
  roughly 2,000 wavelength points.

## Comparison with the PLATON 7 paper (`paper_config.py`)

The paper ([arXiv:2611.26680](https://arxiv.org/html/2611.26680v1), "State of
the field") reports 14 ms per forward model on CPU and 0.35 ms on GPU. Its
setup:

- **What is timed:** "total wall clock time divided by the total number of
  forward models, after discarding the initialization and 5000 forward models'
  worth of burn-in". This is retrieval throughput and includes sampler
  overhead, so the forward model alone takes at most 14 ms.
- **Retrieval:** a free retrieval on TOI 6894b, 0.8–5.3 µm at R = 20k.
- **Hardware:** AMD Ryzen 9 7950X3D, 45 GB RAM, RTX 5090. The CPU run used
  "10 cores (the maximum that the memory allows for)".
- **Not stated:** the number of layers (only "identical across all codes"),
  the bin layout, the gas list and the T/P profile.

`paper_config.py` builds the calculator the way `CombinedRetriever` does
(default opacities, bins over the data range): R = 100 bins over 0.8–5.3 µm,
which gives 37,800 native points, 100 layers and an isothermal profile.
Median of 30 calls:

| Cores on this VM | Free chemistry (ms) | Equilibrium chemistry (ms) |
|---|---:|---:|
| 1 | 435 | 454 |
| 2 | 232 | 237 |
| 4 | 239 | 239 |

What accounts for the gap from 677 ms to the paper's 14 ms:

1. **Wavelength range (about 2.8×):** 0.8–5.3 µm has 37,800 points instead
   of 100,213, which brings this VM to about 235 ms.
2. **Chemistry (none):** free and equilibrium chemistry cost the same. The
   retriever loads all 14 default opacities either way, and unused species
   are masked at run time, not skipped.
3. **Layers (none, probably):** PLATON's default is 100 layers. Halving to 50
   halves the time (130 ms), but the paper doesn't say it used fewer than 100.
4. **Hardware (the remaining 17× or more, not reproducible here):** on this
   4-vCPU VM the JAX forward model keeps only about 1.8 cores busy (CPU
   time ÷ wall time) even with 4 available. Matrix-multiply tests show all 4
   vCPUs are real cores, so the limit is in how XLA parallelises this
   workload. Reaching 14 ms or less needs a machine at least 17× faster than
   this VM on this workload, which can't be checked here.

The GPU figure (0.35 ms) can't be checked here either, since this VM has no
GPU. To compare directly, run `JAX_PLATFORMS=cpu python3 paper_config.py` on
the target CPU, or `python3 paper_config.py` on a CUDA machine.

## Outputs (`results/`)

- `summary.json`: all timings and environment info
- `params_and_times.csv`: parameters and wall time for each spectrum
- `benchmark.png`: the spectra (binned to R = 100 for display) and timings
- `spectra.npz`: full-resolution depths (100 × 100,213, float32), wavelengths,
  timings and parameters. It is 27 MB, so it is git-ignored; regenerate it
  with the command above.
