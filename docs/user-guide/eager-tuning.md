# Tuning the eager step

This page covers the `EagerOptions` settings that change the speed and memory
of the `impl="eager"` time step on a GPU: Inductor's compile options, the
number of time steps per compiled call, and the layout of the C-PML memory
fields. The defaults suit most runs; read it when you tune the eager backend,
or when you need to know why two settings differ at float32 round-off. None of
it applies to `impl="c"`.

## Inductor options of the eager step {#inductor-options}

On a GPU, `impl="eager"` compiles the time step of a 2-D grid with two options
of Inductor, `torch.compile`'s compiler, that shorten the time the host spends
on each compiled call. That time sets the pace when the GPU has little to do
per step, as it has on a 2-D grid:

- `cpp_wrapper`: the host code of a compiled call (allocating its outputs,
  launching its kernels) is generated as C++ instead of Python. The kernels
  are the same, and so are the records and gradients, bit for bit, where the
  kernels launch with the same configurations (see below).
- `combo_kernels`: independent small kernels of one compiled graph (the source
  injection, the receivers, the C-PML strips, the boundary ring) run as one
  launch. The records stay the same bit for bit; the gradients differ at the
  level of float32 round-off, as a few sums are taken in another order.

Inductor picks the configuration a kernel launches with (how many grid points a
thread computes, among others) by timing the candidates the first time it runs
the kernel, and keeps the pick in its cache. A compile with `cpp_wrapper` and
one without pick apart, as do two runs on separate caches, and the pick can
move the results by float32 round-off (up to 7e-7 of the peak of a 2-D elastic
record after 48 steps). In a `compile_mode` other than `"max-autotune"` and
`"max-autotune-no-cudagraphs"` (which time the candidates regardless),
`torch._inductor.config.triton.autotune_pointwise = False` makes every kernel
launch with one configuration, the same in every compile.

`EagerOptions(compile_cpp_wrapper=..., compile_combo_kernels=...)` sets them:

| Value | Effect |
| --- | --- |
| `None` (default) | Turns both on when Inductor compiles the step of a 2-D grid on a CUDA device with torch 2.9 or newer (the version they were measured on), and `cpp_wrapper` only where torch finds the CUDA toolkit (see below). A 3-D step keeps the GPU busy, the options gained nothing there (see below), and it compiles as it did before, as does any step elsewhere. |
| `False` | Turns an option off: `compile_combo_kernels=False` gives the gradients of a compile without it bit for bit. |
| `True` | Turns it on, also where the default does not (3-D, an older torch, no toolkit found, `cpp_wrapper` on a CPU). |

- The default depends on the dimension, the device, the backend, the mode, the
  torch version and the toolkit, never on the size of the grid or the number of
  shots.
- A value that cannot take effect raises `ValueError`:
    - either option with `use_compile=False` or a `compile_backend` other than
      Inductor,
    - `compile_cpp_wrapper=True` with a mode that replays CUDA graphs,
    - `compile_combo_kernels=True` on a CPU.
- Below torch 2.6, where the step runs uncompiled (it compiles from 2.6), a
  value that passes these checks is accepted and does nothing, as
  `steps_per_call` is.
- On a CUDA device the `compile_mode`s that replay CUDA graphs
  (`"reduce-overhead"`, `"max-autotune"`) raise `ValueError` themselves: a
  replay writes over the outputs of the replay before, which the time loop
  still holds (the records of the earlier calls, the fields a call passes on),
  and every rollout failed reading them back. `"max-autotune-no-cudagraphs"`
  keeps the autotuning.

??? note "Details: the toolchain of the C++ wrapper, and what happens when a compile fails"
    Inductor builds a C++ wrapper with a C++ compiler
    (`torch._inductor.config.cpp.cxx`, seeded from `$CXX` when torch is imported)
    against the CUDA toolkit that `torch.utils.cpp_extension.CUDA_HOME` names:
    `$CUDA_HOME` or `$CUDA_PATH`, else the `nvcc` on the `PATH`, else
    `/usr/local/cuda`. On a cluster that provides CUDA as a module, load it (or set
    `CUDA_HOME`) before Python starts. Conda's CUDA packages keep the headers and
    libraries under `$CONDA_PREFIX/targets/x86_64-linux`: point `CUDA_HOME` there
    (g++ 9 then builds the wrapper too). Where the wrapper does not build, the
    step compiles without it and warns once, and the later compiles of the process
    leave it out from the start. A step that does not compile with
    `combo_kernels` compiles without it, and only a step that does not compile at
    all runs uncompiled, which is several times slower. The fallback catches what
    fails in the compiled call itself. A backward graph is compiled when autograd
    first runs it, outside that call, and fails there; the forward graph of the
    same step is compiled first, with the same options and the same toolchain.

??? note "Measured: time per step with and without the options"
    **Measured.** RTX 6000 Ada, torch 2.9.1, a 10 Hz Ricker wavelet,
    `spatial_order=4`, float32, `memory=BoundarySaving()`, random models of
    1000 × 1000 cells with a C-PML of 40 cells outside them and `nt` = 1000 (one
    shot, or 8 shots with `cpml_strips=True`), or of 160³ cells with a C-PML of 20
    cells and `nt` = 300 (one shot). Each entry is the range over two processes,
    in ms per time step: forward + backward (gradients of all models of the sum
    of the squared records) / forward without gradients.

    | ms per step | both off | both on (the 2-D default) | faster |
    | --- | --- | --- | --- |
    | 2-D acoustic, 1 shot | 1.72–1.86 / 0.45–0.53 | 1.62–1.63 / 0.42–0.49 | 1.10 / 1.09 times |
    | 2-D elastic, 1 shot | 3.01–3.50 / 0.77–0.78 | 2.66–2.71 / 0.72 | 1.21 / 1.08 times |
    | 2-D acoustic, 8 shots | 2.30–2.31 / 0.57 | 1.88–1.96 / 0.50–0.57 | 1.20 / 1.06 times |
    | 2-D elastic, 8 shots | 5.87 / 1.15 | 5.61–5.64 / 0.92–0.93 | 1.04 / 1.24 times |
    | 3-D acoustic, 1 shot | 3.60 / 0.75 | 3.60–3.61 / 0.75 | 1.00 / 1.00 times |
    | 3-D elastic, 1 shot | 15.49–15.51 / 3.15–3.16 | 15.67 / 3.14–3.15 | 0.99 / 1.00 times |

    Most of it is `cpp_wrapper`'s: alone, it made a gradient step of one shot 1.13
    (acoustic) and 1.21 (elastic) times faster, and `combo_kernels` alone 1.02 and
    1.03 times. The records were the same bit for bit and the gradients the same or
    within 2e-8 relative; the gap is that of two compiles that picked the
    configurations of their kernels apart (see above). The first compile of the
    step took about 10 s longer (17 s instead of 7 s for the acoustic forward,
    25 s instead of 17 s for its gradient), and the peak GPU memory of a gradient
    call grew by at most 5 %. In 3-D (both options asked for: the default leaves
    them off there) they gained nothing: the gradient of the elastic step was 1 %
    slower, all of it `combo_kernels`' (alone 1.5 % slower; `cpp_wrapper` alone the
    same), and the first compile took about 10 s longer.

## Several time steps per compiled call {#steps-per-call}

`impl="eager"` compiles its time step with `torch.compile`, and on a GPU every
call of the compiled step costs the host 0.2–0.5 ms (Dynamo's guard checks, the
autograd wrappers and the kernel launches), whatever the grid size. On a 2-D
grid of 1000 × 1000 cells this is longer than the step takes on the GPU, which
then waits for the host between steps. `EagerOptions(steps_per_call=k)`
compiles `k` time steps into one call, together with their source injection
and receiver sampling, so that this cost is paid once every `k` steps:

```python
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

solver = PropTorch(..., impl="eager",
                   eager_options=EagerOptions(steps_per_call=4))
```

What the default does, and when to set it yourself:

- `steps_per_call=None` (the default) takes 4 for a rollout that autograd
  records on a 2-D grid on a GPU, and 1 otherwise. An explicit value applies
  with and without gradients.
- Forward modelling on 2-D grids of about 1000² cells or fewer: set
  `steps_per_call=4` (1.7–2.0 times faster at 1000²; slower at 2000²).
- A gradient of one shot on a 2-D grid of about 1000² cells:
  `steps_per_call=8` was 1.25 (acoustic) and 1.08 (elastic) times faster than
  4. The default stays at 4.
- 3-D grids and CPUs: leave it at 1; a 3-D step was slower with `k > 1`.
- `steps_per_call=1` reproduces results computed one step per call, keeps the
  memory of one step per call and halves the first compile.

Limits:

- `return_wavefield=True` keeps one step per call.
- `use_compile=False` runs the steps one at a time; an explicit
  `steps_per_call` above 1 raises `ValueError`.
- `PropSEM` raises `NotImplementedError` for an explicit `steps_per_call`.
- With `k > 1` the records and gradients differ from those with `k = 1` at the
  level of float32 round-off.
- Peak memory and the time of the first compile grow with `k`.

The reasons and the measurements are in the blocks below.

??? note "Details: why forward modelling keeps one step per call"
    The default, `steps_per_call=None`, takes 4 for a rollout that autograd
    records (grad mode on, and a model or the wavelet requiring grad) on a 2-D grid
    on a GPU, and 1 otherwise. An explicit value applies with and without
    gradients. Forward modelling keeps one step per call by default because,
    without gradients, Inductor fuses the steps of a call into one another: rather
    than write out the fields of each step, the C-PML memory fields first, it
    stores the spatial derivatives they are computed from and recomputes the
    fields where the next step reads them. On a 2000 × 2000 acoustic grid this
    doubles the GPU time of a step (from 0.14 to 0.32 ms on an A100), more than
    the call saves on the host; on a 1000 × 1000 grid the fields stay in the L2
    cache, and the forward step with `k = 4` is still 1.7–2.0 times faster than
    with `k = 1`. With gradients, the fields of every step are saved for the
    backward pass and therefore written out, and the GPU time of a step stays about
    that of `k = 1`. A 3-D step keeps the GPU busy on its own and was slower
    with `k > 1`, with and without gradients; on a CPU the arithmetic outweighs the
    host cost.

??? note "Details: receiver sampling at `k = 1`"
    At `k = 1` the receivers are sampled inside the call as well, except in a
    rollout with gradients on the [C-PML strips](#cpml-strips) (the 3-D default):
    there the step is compiled alone and the receivers are sampled after the call,
    outside the graph. With the sampling inside, the backward graph also scatters
    the receivers' gradient into the field, and on the strips Inductor then splits
    the step's backward into more full-grid kernels: a 160³ acoustic gradient took
    2.95 ms per step instead of 2.62 on an RTX 6000 Ada, and 8 shots of a 1000²
    acoustic gradient with `cpml_strips=True` 1.8 ms instead of 1.6. On the full
    grid both ran alike, and without gradients the sampling inside the call is the
    faster one (0.15 instead of 0.21 ms per step for one shot of a 1000² forward).

??? note "Details: how the calls are laid out"
    Calls start at steps that are multiples of `k`. The first steps of a rollout,
    up to the first multiple of `k` after the fields' `requires_grad` flags have
    settled, and the last `nt % k` steps run one at a time, uncompiled, so no graph
    is compiled for a remainder and a new `nt` does not recompile. Under
    `Ckpt(chunks=c)` the chunk length is rounded up to a multiple of `k`: no call
    crosses a checkpoint, and the backward pass recomputes each chunk with the same
    calls as the forward pass. Two cases keep one step per call:

    - `return_wavefield=True`, since each snapshot is the state after its step.
    - `use_compile=False`, which runs the steps one at a time; an explicit
      `steps_per_call` above 1 raises `ValueError`.

    Under boundary saving (`memory=BoundarySaving(...)`) the backward pass
    reconstructs the inputs of a call's `k` steps backwards in time and
    differentiates the `k` steps in one compiled call, each step at its own
    reconstructed input, so the gradient is that of one step per call up to
    float32 round-off. The forward pass of a call runs as one compiled graph when
    the C-PML memory fields are kept on the absorbing strips (`cpml_strips`) or a
    field has at most 2.5 million cells, and as one compiled call per step
    otherwise: without gradients Inductor fuses the steps of a graph into one
    another, and with the C-PML fields on the full grid it splits four acoustic
    steps into six full-grid kernels. Peak memory grows with `k`, since the
    backward pass holds the `k` reconstructed states and the saved intermediate
    values of `k` steps: on a 1000 × 1000 acoustic grid with 8 shots it rose from
    1.5 GB at `k = 1` to 2.5 GB at `k = 4`, and was 1.3 GB at `k = 4` with
    `cpml_strips=True`. `steps_per_call=1` keeps the memory of one step per call.

    `PropSEM` compiles one step per call and raises `NotImplementedError` for an
    explicit `steps_per_call`.

??? note "Accuracy, compile time and memory"
    **Accuracy.** With `k > 1` the records and gradients differ from those with
    `k = 1` at the level of float32 round-off: in the runs below, the relative
    maximum difference was 3e-7 to 9e-7 for the records and 1e-7 to 2e-6 for the
    gradients, the order of the difference between the compiled and the
    uncompiled step. It comes from the steps that run uncompiled and from the order
    in which Inductor fuses and accumulates the operations within a call, and it is
    the same from run to run. In a CPU test in which the uncompiled steps use the
    same operations as the compiled ones (`aot_eager` backend), the records for any
    `k` equal those for `k = 1` bit for bit. `steps_per_call=1` reproduces results
    computed one step per call.

    **Compile time and memory.** A call of more steps takes longer to compile: with
    a cold Inductor cache, a 2-D gradient rollout compiled in 11–19 s with `k = 4`
    against 5–7 s with `k = 1` (1–2 s with a warm cache). With `k = 4` the peak GPU
    memory of a forward + backward call grew by 2–12 % in 2-D and 11–13 % in 3-D
    under checkpointing, and by 0.3–2 % under `Full()`; the memory held between the
    forward and the backward pass did not change under checkpointing.

??? note "Measured: time per step for `k = 1` and `k = 4`"
    **Measured.** One shot of a 10 Hz Ricker wavelet, `spatial_order=4`, float32,
    random models of 1000², 2000² and 160³ cells with a C-PML of 40 (2-D) or 20
    (3-D) cells outside them, `nt` = 1000, 600 and 300, and eager's default
    `Ckpt()` (chunks of 100 steps). Each entry is the median of four processes, in
    ms per time step, forward / forward + backward (gradients of all models of the
    sum of the squared records). The defaults are the `k = 1` forward times and, in
    2-D, the `k = 4` forward + backward times.

    | ms per step | A100, `k = 1` | A100, `k = 4` | RTX 6000 Ada, `k = 1` | RTX 6000 Ada, `k = 4` |
    | --- | --- | --- | --- | --- |
    | 2-D acoustic, 1000² | 0.221 / 1.343 | 0.109 / 0.437 | 0.228 / 1.227 | 0.124 / 0.464 |
    | 2-D acoustic, 2000² | 0.193 / 1.242 | 0.319 / 0.889 | 0.263 / 1.569 | 0.542 / 1.463 |
    | 2-D elastic, 1000² | 0.287 / 1.583 | 0.165 / 0.898 | 0.336 / 1.808 | 0.173 / 0.820 |
    | 2-D elastic, 2000² | 0.411 / 2.161 | 0.489 / 2.092 | 0.752 / 3.763 | 0.841 / 3.568 |
    | 3-D acoustic, 160³ | 0.548 / 2.359 | 0.732 / 2.445 | 0.686 / 3.294 | 1.053 / 3.778 |
    | 3-D elastic, 160³ | 1.494 / 7.521 | 2.045 / 8.320 | 2.797 / 13.833 | 3.379 / 14.769 |

    With `k = 4` a 2-D forward + backward step was 1.8–3.1 times faster at 1000²
    and 1.03–1.4 times faster at 2000²; a 2-D forward step was 1.7–2.0 times faster
    at 1000² and 1.1–2.1 times slower at 2000²; a 3-D step was 4–15 % slower with
    gradients and 1.2–1.5 times slower without. `k = 8` was faster than `k = 4` for
    the 2-D gradients at 1000² except the elastic one on the RTX 6000 Ada
    (acoustic: 3.6–3.8 times faster than `k = 1`), not at 2000² or in 3-D, and its
    first compile took about twice as long as with `k = 4` (20–34 s in 2-D). An
    explicit `steps_per_call=4` is therefore worth setting for forward modelling on
    2-D grids of about 1000² cells or fewer; `steps_per_call=1` halves the first
    compile, which matters for a run of a few rollouts.

??? note "One shot in 2-D: `k = 8`"
    **One shot in 2-D: `k = 8`.** A gradient of one shot on a 2-D grid of about
    1000² cells still waits for the host at `k = 4`, and `steps_per_call=8` halves
    the number of calls. With the [Inductor options](#inductor-options) the step
    compiles with on a GPU, a gradient step on an RTX 6000 Ada (1000² cells,
    `nt` = 1000, `memory=BoundarySaving()`) took 0.243 ms instead of 0.494 ms for
    the acoustic equation and 0.643 ms instead of 0.894 ms for the elastic one,
    2.0 and 1.39 times faster than `k = 4` without those options; `k = 8` alone was
    1.25 and 1.08 times faster. The records and gradients differ from those with
    `k = 4` at the level of float32 round-off (at most 4.5e-7 relative), the first
    compile takes about 30 % longer (63 s instead of 47 s for the acoustic
    gradient), and the peak GPU memory of a gradient call grows by 20–25 %. Set it
    yourself: the default stays at 4, because `k = 8` has not been measured with
    several shots per call, where the GPU rather than the host sets the pace.

## C-PML memory fields on the absorbing strips {#cpml-strips}

The C-PML memory fields are zero away from the absorbing layers. With
`EagerOptions(cpml_strips=True)` the eager propagator keeps each of them as its
two strips along its axis and updates only those: the step no longer reads and
writes the memory fields over the whole grid, but it launches more kernels. The
default, `cpml_strips=None`, takes the strips on a 3-D grid and the full grid
on a 2-D grid and with `topography=`; `True` or `False` sets the layout
(`True` with `topography=` raises). The records and gradients of the two
layouts agree to float32 round-off (uncompiled, bit for bit).

On a 2-D grid, from the measurements below:

- Gradients: the strips were slower or even for calls of up to about 2.4
  million cells per field (the number of shots times the cells of the padded
  grid) and faster from about 3.5 million.
- A forward without gradients: the strips were faster only at about 9 million
  cells on the RTX 6000 Ada, and not yet at 8 × 1000² on the A100.
- The strips lower the peak memory of a gradient (2.2 to 1.3 GB for 8 acoustic
  shots on 1000² under boundary saving).

??? note "Measured: the full grid against the strips on a 2-D grid"
    On a 2-D grid, whether the strips pay depends on how many cells one call
    computes per field: the number of shots times the cells of the padded grid. A
    call of a few shots is launch-bound, the GPU waiting for the host between
    kernels, and the extra kernels make it slower; once the fields of a call no
    longer fit in the GPU's L2 cache, the full-grid memory traffic sets the pace and
    the strips win. Gradients on an RTX 6000 Ada (96 MB L2), compiled,
    `memory=BoundarySaving()`, a C-PML of 40 cells, `spatial_order=4`, one run per
    case, ms per time step with the full grid / the strips:

    | Shots × grid | Cells per field | Acoustic | Elastic |
    | --- | --- | --- | --- |
    | 1 × 1000² | 1.2 M | 0.55 / 0.79 | 0.97 / 1.69 |
    | 2 × 1000² | 2.4 M | 0.59 / 0.77 | 1.58 / 1.54 |
    | 3 × 1000² | 3.5 M | 1.05 / 0.80 | 2.54 / 2.09 |
    | 4 × 1000² | 4.7 M | 1.36 / 0.76 | 3.39 / 2.63 |
    | 8 × 1000² | 9.4 M | 2.72 / 1.33 | 6.77 / 4.89 |
    | 1 × 2000² | 4.3 M | 1.27 / 0.76 | — |

    Calls of the same number of cells on 400², 1000² and 2000² grids gave the same
    ratio, and an A100 (40 MB L2) crossed over at about the same size (acoustic,
    2 × 1000²: 0.62 / 0.84 ms, 3 × 1000²: 0.86 / 0.73 ms). A forward without
    gradients, one compiled call per step, is launch-bound longer: the strips made
    it faster on the RTX 6000 Ada only at about 9 million cells (acoustic,
    4 × 1000²: 0.26 / 0.33 ms, 8 × 1000²: 0.51 / 0.33 ms), and on the A100 not yet
    at 8 × 1000² (0.29 / 0.33 ms). The strips also lower the peak memory of a
    gradient: 2.2 to 1.3 GB for 8 acoustic shots on 1000² under boundary saving,
    5.5 to 4.8 GB for 8 elastic ones.
