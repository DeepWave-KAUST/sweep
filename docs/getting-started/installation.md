# Installation

## From PyPI (recommended)

sweep works with any PyTorch version, but **the PyTorch build has to match your NVIDIA
driver**. A plain `pip install sweepx` pulls PyPI's default torch, which on Linux is
built for CUDA 13 and needs driver >= 580. With an older driver torch cannot start
CUDA (`UserWarning: ... The NVIDIA driver on your system is too old`) and
`impl='c'` reports no visible GPU. Install the matching torch first, then sweep:

!!! tip "On a Mac?"
    Pick **macOS** in the selector. [macOS (Apple silicon)](#macos-apple-silicon) covers
    what runs there and what does not.

<div class="sweep-install" id="sweep-install">
  <div class="sweep-install__row" data-key="os">
    <div class="sweep-install__label">Your OS</div>
    <div class="sweep-install__opts">
      <button data-v="linux">Linux</button>
      <button data-v="mac">macOS (Apple silicon)</button>
    </div>
  </div>
  <div class="sweep-install__row" data-key="pkg">
    <div class="sweep-install__label">Package</div>
    <div class="sweep-install__opts">
      <button data-v="sweepx">sweepx (solver + agent)</button>
      <button data-v="sweep-solver">sweep-solver (solver only)</button>
    </div>
  </div>
  <div class="sweep-install__row" data-key="tool">
    <div class="sweep-install__label">Installer</div>
    <div class="sweep-install__opts">
      <button data-v="pip">pip</button>
      <button data-v="uv">uv</button>
    </div>
  </div>
  <div class="sweep-install__row" data-key="gpu">
    <div class="sweep-install__label">Your GPU</div>
    <div class="sweep-install__opts">
      <button data-v="volta" data-os="linux">V100</button>
      <button data-v="std" data-os="linux">T4 · A100 · H100 · RTX 20–40</button>
      <button data-v="bw" data-os="linux">B200 · RTX 50 (Blackwell)</button>
      <button data-v="none" data-os="linux">No NVIDIA GPU</button>
      <button data-v="apple" data-os="mac">Apple silicon (M1–M4)</button>
    </div>
  </div>
  <div class="sweep-install__row" data-key="cuda">
    <div class="sweep-install__label">Compute Platform</div>
    <div class="sweep-install__opts">
      <button data-v="auto" data-os="linux" data-only-tool="uv">Auto</button>
      <button data-v="cu121" data-os="linux">CUDA 12.1</button>
      <button data-v="cu124" data-os="linux">CUDA 12.4</button>
      <button data-v="cu126" data-os="linux">CUDA 12.6</button>
      <button data-v="cu128" data-os="linux">CUDA 12.8</button>
      <button data-v="cu129" data-os="linux">CUDA 12.9</button>
      <button data-v="cu130" data-os="linux">CUDA 13.0</button>
      <button data-v="cu132" data-os="linux">CUDA 13.2</button>
      <button data-v="cpu" data-os="linux">CPU</button>
      <button data-v="mps" data-os="mac">MPS · CPU</button>
    </div>
  </div>
  <div class="sweep-install__row sweep-install__row--cmd">
    <div class="sweep-install__label">Run this Command</div>
    <div class="sweep-install__cmdbox">
      <pre class="sweep-install__cmd"><code id="sweep-install-cmd"></code></pre>
    </div>
  </div>
  <div class="sweep-install__note" id="sweep-install-note"></div>
</div>

<style>
.sweep-install { margin: 1.2em 0 1.6em; font-size: .78rem; }
.sweep-install__row { display: flex; gap: .4em; margin-bottom: .4em; }
.sweep-install__label { flex: 0 0 9.5em; padding: .55em .7em; border-left: 3px solid var(--md-default-fg-color--lightest); color: var(--md-default-fg-color--light); display: flex; align-items: center; }
.sweep-install__opts { flex: 1; display: flex; gap: .4em; flex-wrap: wrap; }
.sweep-install__opts button { flex: 1 1 auto; padding: .55em .7em; border: 0; border-radius: 2px; cursor: pointer; font: inherit; background: var(--md-code-bg-color); color: var(--md-default-fg-color); }
.sweep-install__opts button:hover { outline: 1px solid var(--md-accent-fg-color); }
.sweep-install__opts button.is-on { background: var(--md-accent-fg-color); color: var(--md-accent-bg-color); }
.sweep-install__opts button:disabled { opacity: .35; cursor: not-allowed; outline: 0; }
.sweep-install__opts button[hidden] { display: none; }
.sweep-install__row--cmd .sweep-install__label { border-left-color: var(--md-default-fg-color); }
.sweep-install__cmdbox { flex: 1; position: relative; min-width: 0; }
.md-typeset .sweep-install__cmd { margin: 0; }
.sweep-install__cmd code { white-space: pre-wrap; overflow-wrap: anywhere; }
.sweep-install__note { padding: .3em .7em 0 calc(9.5em + .4em + 3px); color: var(--md-default-fg-color--light); line-height: 1.55; }
@media (max-width: 44em) {
  .sweep-install__row { flex-direction: column; }
  .sweep-install__label { flex: none; }
  .sweep-install__note { padding-left: .7em; }
}
</style>

<script>
(function () {
  var root = document.getElementById("sweep-install");
  if (!root) return;
  var isMac = /mac/i.test((navigator.userAgentData && navigator.userAgentData.platform) ||
                          navigator.platform || "");
  var state = { os: "linux", pkg: "sweepx", tool: "pip", gpu: "std", cuda: "cu126" };
  var linuxPick = { gpu: "std", cuda: "cu126" };  // restored when switching back from macOS
  // Which compute platforms a card can use (torch.cuda.get_arch_list()):
  // cu121, cu124 and cu126 carry sm_70; cu128 (torch 2.11, what pip picks there),
  // cu129 and cu13x do not (nor does sweep's cu13 core). cu121, cu124 and cu126
  // carry no Blackwell kernels.
  var allowed = {
    volta: ["cu126", "cu121", "cu124"],  // first = default
    std:   ["auto", "cu126", "cu121", "cu124", "cu128", "cu129", "cu130", "cu132"],
    bw:    ["auto", "cu130", "cu132", "cu128", "cu129"],  // first = default
    none:  ["cpu"],
    apple: ["mps"]
  };
  var notes = {
    cu121: "Driver >= 525. This index stops at <strong>torch 2.5</strong>; pip picks 2.5.1. " +
           "sweep loads its prebuilt <code>cu12</code> core &mdash; nothing compiles. " +
           "PropTorch's <code>impl='eager'</code> runs uncompiled on it (it compiles from torch 2.6); " +
           "cu124 and cu126 bring 2.6 or later for the same driver, V100 kernels included.",
    cu124: "Driver >= 525. This index stops at <strong>torch 2.6</strong>; pip picks 2.6.0. " +
           "sweep loads its prebuilt <code>cu12</code> core &mdash; nothing compiles.",
    cu126: "Driver >= 525 (<code>nvidia-smi</code> shows <em>CUDA Version: 12.x</em> or newer). " +
           "sweep loads its prebuilt <code>cu12</code> core &mdash; nothing compiles.",
    cu128: "Driver >= 525 (>= 570 on Blackwell). This index stops at <strong>torch 2.11</strong>, " +
           "which has no V100 kernels. sweep loads its prebuilt <code>cu12</code> core &mdash; nothing compiles.",
    cu129: "Driver >= 525 (>= 570 on Blackwell). This index stops at <strong>torch 2.13</strong>, " +
           "and has no V100 kernels. sweep loads its prebuilt <code>cu12</code> core &mdash; nothing compiles.",
    cu130: "Driver >= 580 (<code>nvidia-smi</code> shows <em>CUDA Version: 13.0</em> or newer). " +
           "sweep loads its prebuilt <code>cu13</code> core &mdash; nothing compiles.",
    cu132: "Driver >= 580 (<code>nvidia-smi</code> shows <em>CUDA Version: 13.x</em>). " +
           "sweep loads its prebuilt <code>cu13</code> core (built with CUDA 13.0; tested with torch cu130).",
    auto:  "uv reads your driver and picks the matching torch build; sweep then loads the " +
           "<code>cu12</code> or <code>cu13</code> core to match. Needs a recent uv (<code>pip install -U uv</code>).",
    cpu:   "The Linux wheel carries a prebuilt host CPU core (from 0.3.7), so <code>impl='c'</code> " +
           "runs compiled on the CPU too &mdash; nothing compiles. <code>impl='eager'</code> (pure PyTorch) " +
           "and the JAX backend work as well. See <a href=\"../../user-guide/backends/\">Backends</a>.",
    mps:   "PyPI's torch for macOS already includes MPS. sweep runs on the eager backend " +
           "(<code>impl='eager'</code>) on the Apple GPU or the CPU; <code>impl='c'</code> needs CUDA. " +
           "PyPI has no macOS wheel, so pip builds sweep from the source distribution " +
           "(about a minute, no compiler needed). MPS has no float64: see " +
           "<a href=\"#macos-apple-silicon\">macOS (Apple silicon)</a>."
  };
  function pick(key, v) {
    if (key === "os" && v !== state.os) {
      if (v === "mac") {
        linuxPick = { gpu: state.gpu, cuda: state.cuda };
        state.gpu = "apple"; state.cuda = "mps";
      } else {
        state.gpu = linuxPick.gpu; state.cuda = linuxPick.cuda;
      }
    }
    state[key] = v;
    if (state.tool !== "uv" && state.cuda === "auto") state.cuda = "cu126";
    var ok = allowed[state.gpu].filter(function (c) { return c !== "auto" || state.tool === "uv"; });
    if (ok.indexOf(state.cuda) < 0) state.cuda = ok[0];
    render();
  }
  function command() {
    var p = state.pkg, c = state.cuda;
    if (state.os === "mac") {
      return state.tool === "uv" ? "uv pip install torch " + p
                                 : "pip install torch\npip install " + p;
    }
    if (state.tool === "uv") {
      return "uv pip install " + p + " --torch-backend=" + c;
    }
    return "pip install torch --index-url https://download.pytorch.org/whl/" + c + "\n" +
           "pip install " + p;
  }
  function render() {
    var ok = allowed[state.gpu];
    root.querySelectorAll(".sweep-install__row[data-key]").forEach(function (row) {
      var key = row.getAttribute("data-key");
      row.querySelectorAll("button").forEach(function (b) {
        var v = b.getAttribute("data-v");
        var os = b.getAttribute("data-os");
        b.classList.toggle("is-on", state[key] === v);
        b.hidden = (os && os !== state.os) ||
                   (b.getAttribute("data-only-tool") === "uv" && state.tool !== "uv");
        if (key === "cuda") b.disabled = ok.indexOf(v) < 0;
      });
    });
    document.getElementById("sweep-install-cmd").textContent = command();
    document.getElementById("sweep-install-note").innerHTML = notes[state.cuda];
  }
  root.addEventListener("click", function (e) {
    var b = e.target.closest("button");
    if (!b || b.disabled) return;
    var row = b.closest(".sweep-install__row[data-key]");
    if (row) pick(row.getAttribute("data-key"), b.getAttribute("data-v"));
  });
  if (isMac) pick("os", "mac"); else render();
})();
</script>

- **Which CUDA?** `nvidia-smi` shows the newest *CUDA Version* your driver supports;
  pick that or lower. Combinations your GPU cannot run are greyed out.
- **Older CUDA 12 builds come with an older torch** (cu121: 2.5, cu124: 2.6, cu128:
  2.11, cu129: 2.13). sweep runs on all of them; PropTorch's `impl='eager'`
  compiles its step from torch 2.6 and runs it uncompiled (several times slower)
  on cu121's 2.5. CUDA 11 supports `impl='eager'` only.
- **Wrong torch already installed?** Reinstall just torch with the command above plus
  `--force-reinstall`; sweep stays as is.

!!! note
    `sweepx` (Python >= 3.10) installs the solver together with the sweepx toolkit
    (task runner, agent, losses, I/O, networks, optimizers); `pip install sweep-solver`
    installs the solver alone (Python >= 3.9). Either way you `import sweep`: the bare
    name `sweep` is taken on PyPI.

## Driver older than R525

The CUDA 12 builds of torch need driver R525 or newer. On an older driver (R470 reports
CUDA 11.4) a **data-centre GPU** (A100, V100, H100 and the like) can still run them
through NVIDIA's CUDA forward compatibility: the `cuda-compat` package carries a newer
`libcuda`, and putting it first on `LD_LIBRARY_PATH` makes torch load it in place of the
driver's own. It needs no root and leaves the installed driver alone. GeForce and other
consumer cards do not support it; there, update the driver, or install a CUDA 11 torch
and use `impl='eager'` (see the notes above).

```bash
conda create -n sweep-compat -c conda-forge python=3.12 cuda-compat=12.8.1
conda activate sweep-compat
export LD_LIBRARY_PATH=$CONDA_PREFIX/cuda-compat:$LD_LIBRARY_PATH   # before the system libcuda
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install sweepx
python -c "import torch; print(torch.cuda.is_available())"          # True
```

Put the `export` line in the job script or the environment's activation script, so every
run has it. Without it torch prints `The NVIDIA driver on your system is too old` and sees
no GPU.

- **Use a compat release your driver accepts.** Checked on R470 with an A100: 12.1, 12.4,
  12.6 and 12.8.1 work, 12.9.1 is refused (`CUDA error 803`), and a CUDA 13 torch does
  not run this way at all. Match the torch to the compat release: `cu128` for 12.8,
  `cu126` for 12.6.
- **sweep's CUDA 12 core runs unchanged** under compat (checked on R470 A100s with
  sweep's `impl='c'` tests and a four-GPU domain-decomposed inversion).
- **Check that torch really sees the GPU** before a long run: a test suite or a script
  that falls back to the CPU finishes without error and looks fine.

## macOS (Apple silicon)

sweep runs on a Mac on the eager backend (`impl='eager'`), on the Apple GPU (MPS) or
the CPU. A Mac has no NVIDIA GPU, so `impl='c'` is unavailable: there is no CUDA core,
and the CPU host core needs OpenMP and the GNU linker, which Apple's toolchain does
not have. A script that asks for `impl='c'` runs eager instead.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch      # the macOS wheel already includes MPS
pip install sweepx     # or: pip install sweep-solver
```

PyPI has a prebuilt wheel only for Linux x86-64, so on a Mac pip builds sweep from the
source distribution. That takes about a minute and needs no compiler.

Pick the device in this order:

```python
dev = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")
```

- **MPS has no float64.** Keep models, wavelets and records in float32. For float64
  post-processing, move to the CPU first and then cast: `x.cpu().double()`, not
  `x.double().cpu()`.
- **sweep 0.3.6 and earlier fail on MPS** with `RuntimeError: Undefined type Double`
  when an equation is built. Use `device="cpu"` there, or install from source.
- **Not available on a Mac**, because these come from `impl='c'` or need several NVIDIA
  GPUs: illumination (`solver.source_illumination`), space-lag ADCIGs, the split RWI
  gradient, domain decomposition, multi-GPU runs and nvCOMP compression. The notebooks
  that need them (07, 12, 22, 25, 26, 32, 33, 35, and 54, whose memory tables read
  CUDA's peak memory) stop at the top with a message; 08 runs and shows its RTM image
  without the illumination compensation.
- **Memory is shared.** The CPU and the GPU draw on the same RAM, so a large 3-D model
  or a full-storage adjoint can exhaust a laptop. Prefer `BoundarySaving()` or `Ckpt()`
  and smaller shot batches. `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6` (with
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5`) makes MPS raise an out-of-memory error instead
  of pushing macOS into swap.
- **Notebooks sized for a large NVIDIA GPU.** 27, 34, 48 and 56 ran a 36 GB Mac out of
  memory, so off CUDA they stop at the top below 64 GB of memory; set
  `SWEEP_NB_TRY_ANYWAY=1` to try them anyway. 13, 19, 31, 44, 45 and 60 run, but each
  takes more than 25 minutes on an M3 Max. Measured on an M3 Max (36 GB), 42 of the
  62 notebooks run to the end on MPS.

## From source

Install torch first, as above, then:

```bash
git clone https://github.com/DeepWave-KAUST/sweep
cd sweep
pip install .
python -m sweep.build   # optional: build the CUDA core now, not on the first impl='c' call
```

A clone carries no prebuilt core: the CUDA core is compiled once for your card
(2–5 min, needs an nvcc of your torch's CUDA major) and cached.

## Verification

Run a small forward model:

```python
import numpy as np, torch, sweep
from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker

dev = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")
solver = PropTorch(Acoustic(device=dev), shape=(64, 64), dh=10.0, dt=1e-3, dev=dev)
wavelet = ricker(np.arange(500) * 1e-3 - 0.1, f=15.0).astype(np.float32)
gather = solver(wavelet, np.array([[32, 4]]), np.array([[[ix, 4] for ix in range(64)]]),
                models=[torch.full((64, 64), 2000.0, device=dev)])

print("sweep", sweep.__version__, "| torch", torch.__version__)
print("device:", dev, "| backend:", solver.impl)
print("gather:", tuple(gather.shape), "| finite:", bool(torch.isfinite(gather).all()))
```

On a GPU the output should look like:

```
sweep 0.3.1 | torch 2.13.0+cu129
device: cuda | backend: c
gather: (1, 500, 64, 1) | finite: True
```

On a Mac, expect `device: mps | backend: eager`.

`backend: c` on `device: cuda` means the compiled CUDA backend is working. If you see `device: cpu` on
a GPU machine, torch cannot use your GPU: reinstall it with the selector above. If you
see `device: cuda | backend: eager`, run `python -c "import sweep; sweep.precompile()"`:
its error says why `impl='c'` is unavailable. On Linux without a GPU, expect `device: cpu | backend: c`:
the wheel's host CPU core (from 0.3.7) runs the compiled backend on the CPU. With
g++ older than 10, `torch.compile` cannot build the CPU step: sweep warns and runs it uncompiled
(slower, same result). On macOS, `torch.compile` builds the CPU step with Apple clang.

How the core is picked, when nvcc is needed, building without a GPU and developer
builds: [Building the CUDA core](../dev/building.md).
