<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/sweep-icon-dark.svg">
    <img src="docs/assets/logo/sweep-icon-light.svg" alt="SWEEP" width="180">
  </picture>
</p>

<h1 align="center">SWEEP</h1>

<p align="center">
  <a href="https://sweepx.deepwave.group/solver/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-blue?logo=readthedocs&logoColor=white"></a>
  <a href="https://pypi.org/project/sweepx/"><img alt="PyPI" src="https://img.shields.io/pypi/v/sweepx?logo=pypi&logoColor=white"></a>
  <a href="https://pypi.org/project/sweepx/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/sweepx?logo=python&logoColor=white"></a>
  <a href="https://opensource.org/licenses/MIT"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://doi.org/10.5281/zenodo.24745403"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24745403.svg"></a>
</p>

<p align="center">English | <a href="README.zh-CN.md">中文</a></p>

**Seismic Wave Equation Exploration Platform** — a differentiable framework for seismic wave-equation modeling, migration, and full-waveform inversion. One API, 20+ equations (acoustic / elastic / VTI / TTI / DAS), PyTorch and JAX backends, eager and compiled CUDA paths.

📖 **Documentation**: <https://sweepx.deepwave.group/solver/>

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your driver, see below
pip install sweepx
```

Install a torch built for your driver first: PyPI's default torch is CUDA 13 and needs
driver >= 580, so on an older driver (or a V100) use `cu126` as above. The
[install selector](https://sweepx.deepwave.group/solver/getting-started/installation/)
gives the exact command for your GPU and driver, and for macOS and Windows.

The wheel ships prebuilt CUDA cores, so the compiled backend (`impl='c'`) works right
after install with any PyTorch version: no nvcc, no compiler, no build step. It needs
an NVIDIA GPU and driver; the core for your torch's CUDA version is picked
automatically (CUDA 12: V100 and newer; CUDA 13: T4 and newer, driver >= 580). The
eager PyTorch and JAX backends are pure Python.

**From source**: a clone has no prebuilt core, so the CUDA core is compiled locally
once (with an nvcc matching your torch's CUDA version) and cached:

```bash
pip install .
python -m sweep.build   # optional: compile it now instead of on the first impl='c' call
```

<sub>`sweepx` (Python >= 3.10) installs the solver together with the sweepx toolkit (task
runner, agent, losses, I/O, networks, optimizers); you `import sweep`. `pip install sweep-solver`
installs the solver alone (Python >= 3.9).
GPU coverage, custom cores and developer builds are covered in
[Building the CUDA core](https://sweepx.deepwave.group/solver/dev/building/).</sub>

## Hello SWEEP

Write a wave equation as a PDE, run it, and get the gradient of every model parameter from autograd. Here a damped acoustic wave, with the gradients of its velocity and its damping:

```python
import numpy as np
import torch
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker
from sweep.symbolic import PDE, Eq, Field, Model, laplace

# 1. Write the PDE: a damped acoustic wave, p_tt + eta p_t = vp^2 lap(p)
vp, eta = Model("vp", unit="m/s"), Model("eta", unit="1/s")
p = Field("p", source=True, receiver=True)
DampedAcoustic = PDE([Eq(p.dt2 + eta * p.dt, vp**2 * laplace(p))],
                     name="DampedAcoustic").build(ndim=2)

# 2. Run it like any shipped equation
shape, dh, dt, nt = (96, 128), 10.0, 0.002, 800
device = "cuda" if torch.cuda.is_available() else "cpu"
solver = PropTorch(DampedAcoustic(spatial_order=8, device=device), shape=shape,
                   dh=dh, dt=dt, nt=nt, dev=device, impl="eager")

wavelet = ricker(np.arange(nt) * dt - 0.14, f=10.0).astype(np.float32)
sources = np.array([[shape[1] // 4, shape[0] // 2]])
receivers = np.array([[[3 * shape[1] // 4, shape[0] // 2]]])

vp_true = torch.full(shape, 1500.0, device=device)
vp_true[shape[0] // 2:] = 2500.0
eta_true = torch.full(shape, 2.0, device=device)
with torch.no_grad():
    obs = solver(wavelet, sources, receivers, models=[vp_true, eta_true])

# 3. Gradients for every model parameter come from autograd
vp_t = torch.full(shape, 1500.0, device=device, requires_grad=True)
eta_t = torch.zeros(shape, device=device, requires_grad=True)
pred = solver(wavelet, sources, receivers, models=[vp_t, eta_t])
(0.5 * (pred - obs).pow(2).sum()).backward()
print("vp grad:", tuple(vp_t.grad.shape), "eta grad:", tuple(eta_t.grad.shape))
```

The generated class runs through the same propagator as the shipped equations (`impl="eager"`, CPU, CUDA or MPS); the [Symbolic PDEs guide](https://sweepx.deepwave.group/solver/user-guide/symbolic/) covers first-order systems, coupled fields and model derivatives. For the shipped equations, with the compiled CUDA path, put `Acoustic`, `Elastic`, `AcousticVTI`, `ElasticTTI`, ... (from `sweep.equations`) where `DampedAcoustic` is.

## Notebooks & examples

- **Hello SWEEP** — forward / backward / 5-line FWI loop: [`docs/notebooks/00_hello_fwi.ipynb`](docs/notebooks/00_hello_fwi.ipynb)
- **From scratch** — an acoustic simulator and FWI written step by step in plain PyTorch, adjoint included: [`docs/notebooks/from-scratch/`](docs/notebooks/from-scratch/)
- **One notebook per FD equation** (wavefields, source and receiver types, shot gathers): [`docs/notebooks/fd-equations/`](docs/notebooks/fd-equations/)
- **FWI on Marmousi** (acoustic / elastic / multiscale): [`docs/notebooks/fwi/`](docs/notebooks/fwi/)
- **Wavefield topics and imaging** (solver settings, topography, free surfaces, off-grid positions; RTM, LSRTM, ADCIG): [`wavefields/`](docs/notebooks/wavefields/), [`imaging/`](docs/notebooks/imaging/); every examples section has its own folder under [`docs/notebooks/`](docs/notebooks/)
- **Memory**: boundary saving on GPU / host / disk, low-precision rings and lossless nvCOMP compression (`BoundarySaving(compress="bitcomp")`): [`docs/notebooks/07_*`](docs/notebooks/hpc/07_memory_strategies.ipynb), [`19_*`](docs/notebooks/hpc/19_fwi_boundary_dtype.ipynb), [`35_*`](docs/notebooks/hpc/35_boundary_ring_compression.ipynb)
- **AI coding assistants**: `sweep skill install` installs the [Agent Skill](https://sweepx.deepwave.group/solver/user-guide/agent-skills/) ([`skills/sweep-solver/`](skills/sweep-solver/)) so Claude Code or Codex write `sweep` code with the real API; `sweep skill zip` makes the zip for Claude.ai
- **Production scripts** (multi-GPU shot parallelism and domain decomposition, topography demos): under [`examples/`](examples/)

## Citing

If you use SWEEP, please cite the paper:

```bibtex
@misc{wang2026sweep,
  title  = {{SWEEP} ({S}eismic {W}ave {E}quation {E}xploration {P}latform):
            A Unified Solver Framework for Differentiable Wave Physics},
  author = {Wang, Shaowen and Alkhalifah, Tariq},
  year   = {2026},
  eprint = {2604.14189},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2604.14189},
}
```

To cite the software, use its Zenodo DOI. [10.5281/zenodo.24745403](https://doi.org/10.5281/zenodo.24745403) always resolves to the latest version; each release also has its own DOI, listed on the Zenodo page (0.3.7: [10.5281/zenodo.24745404](https://doi.org/10.5281/zenodo.24745404)). GitHub's "Cite this repository" button gives the same entries from [`CITATION.cff`](CITATION.cff).

```bibtex
@software{wang2026sweep_software,
  title     = {{SWEEP} (sweep-solver): {S}eismic {W}ave {E}quation {E}xploration {P}latform},
  author    = {Wang, Shaowen and Alkhalifah, Tariq},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24745403},
  url       = {https://doi.org/10.5281/zenodo.24745403},
}
```

## License

MIT — see [LICENSE](LICENSE).
