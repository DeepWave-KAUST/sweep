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

<p align="center"><a href="README.md">English</a> | 中文</p>

**Seismic Wave Equation Exploration Platform** —— 一个可微分的地震波方程正演、偏移与全波形反演框架。一套 API,20+ 种波动方程(声波 / 弹性 / VTI / TTI / DAS),支持 PyTorch 与 JAX 后端,eager 与编译 CUDA 两条实现路径。

📖 **文档**: <https://sweepx.deepwave.group/solver/>

## 安装

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # 按驱动选,见下
pip install sweepx
```

先装和驱动匹配的 torch:PyPI 默认的 torch 是 CUDA 13 版,要求驱动 >= 580;驱动更旧(或用 V100)就按上面装 `cu126`。[安装选择器](https://sweepx.deepwave.group/solver/getting-started/installation/)会按你的 GPU 和驱动给出具体命令,macOS 和 Windows 也在里面选。

wheel 自带预编译的 CUDA core,装完就能用编译版后端(`impl='c'`),任意 PyTorch 版本都行:不需要 nvcc、不需要编译器,也没有编译步骤。只需要 NVIDIA GPU 和驱动;按你 torch 的 CUDA 版本自动选 core(CUDA 12:V100 及更新的卡;CUDA 13:T4 及更新的卡,驱动 >= 580)。eager(PyTorch)和 JAX 后端是纯 Python。

**从源码安装**:克隆里没有预编 core,CUDA core 会在本地编一次(需要和 torch CUDA 版本匹配的 nvcc)并缓存:

```bash
pip install .
python -m sweep.build   # 可选:现在就编,而不是等第一次调用 impl='c'
```

<sub>`sweepx`(Python >= 3.10)会连同 sweepx 工具包(任务运行器、agent、损失函数、I/O、网络、优化器)一起装上求解器;导入用 `import sweep`。只装求解器用 `pip install sweep-solver`(Python >= 3.9)。GPU 覆盖范围、自定义 core、开发者构建等细节见[Building the CUDA core](https://sweepx.deepwave.group/solver/dev/building/)。</sub>

## Hello SWEEP

把波动方程按 PDE 写出来就能直接正演，每个模型参数的梯度都由 autograd 给出。下面写一个带阻尼的声波方程，同时对速度和阻尼求梯度:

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

生成的方程类和内置方程走同一个传播器(`impl="eager"`,CPU、CUDA、MPS 都能跑);一阶方程组、多场耦合、模型导数等写法见 [Symbolic PDEs 指南](https://sweepx.deepwave.group/solver/user-guide/symbolic/)。要用内置方程和编译的 CUDA 路径，把 `DampedAcoustic` 换成 `sweep.equations` 里的 `Acoustic`、`Elastic`、`AcousticVTI`、`ElasticTTI`…… 即可。

## Notebooks 与示例

- **Hello SWEEP** —— forward / backward / 5 行 FWI 循环: [`docs/notebooks/00_hello_fwi.ipynb`](docs/notebooks/00_hello_fwi.ipynb)
- **从零开始** —— 用纯 PyTorch 一步步写出声波正演和 FWI,包括手写伴随: [`docs/notebooks/from-scratch/`](docs/notebooks/from-scratch/)
- **每个 FD 方程一个 notebook**(波场、震源和检波器类型、炮记录): [`docs/notebooks/fd-equations/`](docs/notebooks/fd-equations/)
- **Marmousi 上的 FWI**(声波 / 弹性 / 多尺度): [`docs/notebooks/fwi/`](docs/notebooks/fwi/)
- **波场专题和成像**(求解器参数、地形、自由表面、离格点位置;RTM、LSRTM、角道集): [`wavefields/`](docs/notebooks/wavefields/)、[`imaging/`](docs/notebooks/imaging/);示例的每一组在 [`docs/notebooks/`](docs/notebooks/) 下各有一个目录
- **显存**: 边界存 GPU / 主机 / 磁盘、低精度边界、nvCOMP 无损压缩(`BoundarySaving(compress="bitcomp")`): [`docs/notebooks/07_*`](docs/notebooks/hpc/07_memory_strategies.ipynb)、[`19_*`](docs/notebooks/hpc/19_fwi_boundary_dtype.ipynb)、[`35_*`](docs/notebooks/hpc/35_boundary_ring_compression.ipynb)
- **AI 编程助手**: `sweep skill install` 安装 [Agent Skill](https://sweepx.deepwave.group/solver/user-guide/agent-skills/)([`skills/sweep-solver/`](skills/sweep-solver/)),让 Claude Code 或 Codex 按真实 API 写 `sweep` 代码;`sweep skill zip` 生成给 Claude.ai 上传的 zip
- **生产脚本**(多 GPU 炮并行和区域分解、地形演示): 在 [`examples/`](examples/) 目录下

## 引用

如果你使用了 SWEEP，请引用论文：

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

引用软件本身请用 Zenodo DOI：[10.5281/zenodo.24745403](https://doi.org/10.5281/zenodo.24745403) 始终指向最新版本；每个版本也有自己的 DOI，见 Zenodo 页面（0.3.7：[10.5281/zenodo.24745404](https://doi.org/10.5281/zenodo.24745404)）。GitHub 仓库页的 "Cite this repository" 按钮会从 [`CITATION.cff`](CITATION.cff) 给出同样的条目。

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

## 许可证

MIT —— 见 [LICENSE](LICENSE)。
