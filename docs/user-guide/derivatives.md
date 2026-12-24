# Derivative products

This page describes how to compute Hessian-vector, Gauss-Newton-vector and
Jacobian-vector products with a propagator, and which `impl` and memory
strategy each route runs with. It is for users of Newton-type optimisation or
resolution analysis; first-order FWI with `loss.backward()` does not need it.
The functions are documented in the [API reference](../api/autodiff.md).

## One call per product

`sweep.autodiff` wraps the routes on this page in one call each, `jacobian_vector_product`,
`gauss_newton_vector_product` and `hessian_vector_product`, for any twice-differentiable
loss of the record. `route="auto"` (the default) takes forward mode where the propagator
carries a tangent and a central difference of two gradients (or forwards) everywhere else,
so the same call runs with `impl="c"`, boundary saving and `ModelParallel`:

```python
from sweep.autodiff import hessian_vector_product

loss = lambda d: 0.5 * ((d - d_obs) ** 2).sum()
(hv,) = hessian_vector_product(prop, wavelet, sources, receivers, [vp], [h], loss)
```

- A `None` direction holds a model fixed: it is not perturbed, no gradient is
  taken of it (`impl="c"` `ElasticBorn` and the qP Born pair refuse a
  background model that requires one, as `AcousticBorn` does under
  checkpointing) and its entry of the result is `None`.
- Directions are cast to their model's dtype and device.
- The difference step changes no model by more than `rel_step` (default 1e-2)
  of its peak, an all-zero model (LSRTM's zero reflectivity) counting as 1;
  under `ModelParallel` every rank takes the step of the whole model.
- `"auto"` takes forward mode, which is exact, where the propagator carries a
  tangent (the uncompiled step with `Full()`), and differences everywhere else,
  also on the uncompiled step with `Ckpt()`, where `route="double_backward"` is
  exact too.

One H h on a 100 x 200 grid with 1000 steps (4 shots, V100, `Acoustic`):

| Route | Time | Peak memory | Off the exact product |
| --- | --- | --- | --- |
| double backward, uncompiled eager, `Full()` | 7.3 s | 5.3 GiB | (reference) |
| reverse over forward, uncompiled eager, `Full()` (`"auto"`) | 27 s | 3.3 GiB | 2.8e-6 |
| difference, uncompiled eager, `Full()` | 5.4 s | 0.7 GiB | 1.6e-3 |
| difference, eager defaults: compiled step, `Ckpt()` (`"auto"`) | 0.95 s | 127 MiB | 2.1e-3 |
| difference, `impl="c"`, boundary saving (`"auto"`) | 0.13 s | 7 MiB | 1.3e-3 |

The
[Hessian-vector products notebook](../notebooks/sensitivity/46_hessian_vector_product.ipynb)
compares the routes, shows how to choose `rel_step`, and assembles the full Hessian and the
Gauss-Newton matrix of a small model with `hessian_vector_products`.

## Second derivatives (Hessian-vector products)

- A Hessian-vector product by double backward (`torch.autograd.grad(...,
  create_graph=True)`, then a second `grad`) needs the first backward on the
  autograd tape. Only the uncompiled eager step has that: `impl="eager"` with
  `memory=Full()` or `Ckpt()` and `EagerOptions(use_compile=False)`, with
  `torch.backends.cudnn.allow_tf32 = False` on Ampere and later GPUs.
- The tape holds every step of the forward and of the first backward, so this
  route is for small models.
- `impl="c"`, `BoundarySaving()`, the compiled eager step, `ModelParallel` and
  registered gradient-mode imaging conditions raise a `RuntimeError` under
  `create_graph=True`.
- The qP equations (`AcousticVTI`, `AcousticTTI` and their Born pair) refuse a
  second derivative in every `s_gradient` mode; the block below gives the
  reasons.

??? note "Details: why the qP equations refuse a second derivative"
    The qP equations (`AcousticVTI`, `AcousticTTI` and their Born pair) refuse a
    second derivative in every `s_gradient` mode, because it is off the tape
    (`'adjoint'`, which refuses `create_graph=True`), NaN in float32 (`'exact'`) or
    not a Hessian (`'frozen'`); `'exact'` and `'frozen'` keep their
    `create_graph=True` gradient for a derivative with respect to the residual, as
    a Gauss-Newton solver takes it (J h by a double vjp for `'exact'`, the
    linearisation with S_n held fixed for `'frozen'`). A difference of their
    gradients is no substitute: S_n depends on the direction of a field's own
    gradient, which turns abruptly where that gradient nearly vanishes, so where
    epsilon differs from delta the record and the gradient are not smooth functions
    of the model, and central differences converge only at steps of about 1e-5 of
    the model or below, where float32 round-off dominates.

At production size, compute the product from first derivatives, which run with every
`impl` and memory strategy:

| Product | How | Cost |
| --- | --- | --- |
| $\mathbf H\mathbf h$, to $O(\varepsilon^2)$ | `(g(m + eps*h) - g(m - eps*h)) / (2*eps)` | two gradients |
| $\mathbf J^{\mathsf T}\mathbf J\mathbf h$ (Gauss-Newton), exact | Born record of `h` (e.g. `AcousticBorn`, `mp = 2*h/vp`) as `grad_outputs` of a gradient | one Born forward, one gradient |
| $\mathbf H\mathbf h$, exact | gradient of $\langle \mathbf d(\mathbf m), \mathbf s\rangle + \langle \mathbf J(\mathbf m)\mathbf h, \mathbf r\rangle$ with $\mathbf s = \mathbf J\mathbf h$ and the residual $\mathbf r$ held fixed; `J(m) h` is the Born record with `mp = 2*h/m` computed from the model tensor | one Born forward, one forward, their gradients |

The last route is the second-order adjoint method written as first derivatives: it needs the
Born equation to return the gradient of its background model (`AcousticBorn` with
`impl="c"` in `Full()` or `BoundarySaving()`, or any eager Born equation), and it runs with
the compiled eager step as well.

## Jacobian-vector products (forward mode)

Forward-mode AD carries a direction `h` through the uncompiled eager step with
`memory=Full()`: pass the models as dual tensors, and the tangent of the record is
$\mathbf J\mathbf h$, the Born record of `h`, for any eager equation and without a Born
equation:

```python
import torch.autograd.forward_ad as fwAD

with torch.no_grad(), fwAD.dual_level():
    record = prop(wavelet, sources, receivers, models=[fwAD.make_dual(vp, h)])
    d, jh = fwAD.unpack_dual(record)          # the record and J h
```

- It keeps no autograd tape, so its memory is about twice that of the forward;
  the uncompiled dual step took 11 to 17 times as long as a plain forward on a
  V100.
- With the models also requiring grad (drop `torch.no_grad()`), the gradient of
  $\langle \mathbf d, \mathbf s\rangle + \langle \mathbf J(\mathbf m)\mathbf h,
  \mathbf r\rangle$ with $\mathbf s = \mathbf J\mathbf h$ held fixed in the
  first term and the residual $\mathbf r$ in the second is the exact $\mathbf
  H\mathbf h$ from first derivatives.
- The compiled step, `Ckpt()`, `BoundarySaving()`, `impl="c"`, `ModelParallel`,
  `PropSEM`, registered gradient-mode imaging conditions, `AcousticVTI` and
  `AcousticTTI` in their `'adjoint'` and `'frozen'` modes and their Born pair
  in every mode refuse a dual tensor with a `RuntimeError` (the compiled steps
  used to return a tangent of zero; the `'frozen'` tangent would be the
  linearisation with S_n held fixed; the Born pair's scattered field takes S_n
  from its own gradient, so at mp = 0 a tangent would propagate it
  elliptically).
- `AcousticVTI` and `AcousticTTI` carry J h with `s_gradient='exact'`.
- `ViscoAcoustic`'s Q tangent holds the fractional exponent fixed, as its
  gradient does.

??? note "Details: the outermost ring of cells, and the qP equations"
    On a direction that touches the outermost ring (a gradient does), a difference is about
    1e-2 off double backward whatever the step (below). The qP equations refuse the curvature
    products and differences (their `curvature_refusal()` and `difference_refusal()`): where
    epsilon differs from delta their record and gradient are not smooth functions of the model,
    and the `'exact'` gradient, the Gauss-Newton product's J^T, moves by tens of percent between
    float32 and float64. J h of `AcousticVTI` and `AcousticTTI` along a smooth direction still
    holds by forward mode with `s_gradient='exact'` (float32 within 0.5% of float64); the Born
    pair refuses a tangent (above), and for LSRTM its record with mp = h is the Born operator
    applied to h, the mp gradient its adjoint.

    Forward mode, like a difference of gradients, differentiates the gradient the propagator
    returns. On the outermost ring of model cells that gradient is the cropped one (the model is
    edge-replicated into the PML, `EdgePadding`, and its backward crops), so for a direction on
    that ring forward mode and differences give a product that is not symmetric, while double
    backward gives the symmetric one; keep directions off that ring when the routes are
    compared or when a solver needs a symmetric operator.

## Many directions at once

`hessian_vector_products` takes K directions stacked on a
leading axis, `(K, *model.shape)` per model, and returns the K products stacked the same
way -- what K calls of `hessian_vector_product` return. Where the equation takes a model per
shot (`supports_batched_models`: every finite-difference equation but `ViscoElastic` and the
Born equations other than `ElasticBorn`) and the models are shared, `batch` directions (all K by default) run as copies of
the survey in one call, each copy with its own models: one forward and one double backward
for the lot (one dual forward for `route="forward"`, one gradient of 2 x `batch` copies for
`"difference"`, with every impl). A copy holds what one survey holds, so `batch` bounds the
memory. Elsewhere the directions run one after another.

```python
from sweep.autodiff import hessian_vector_products

eye = torch.eye(vp.numel(), device=vp.device).reshape(-1, *vp.shape)   # every unit direction
(H,) = hessian_vector_products(prop, wavelet, sources, receivers, [vp], [eye], loss,
                               route="double_backward", batch=150)
H = H.reshape(vp.numel(), vp.numel())                                    # the full Hessian
```

??? note "Measured: all 600 columns of a small Hessian"
    All 600 columns of the Hessian of a 20 x 30 model (one shot, 400 steps, free surface, V100,
    `Acoustic`):

    | Route | Per column | 600 columns | Peak memory |
    | --- | --- | --- | --- |
    | `hessian_vector_product`, double backward, one call per column | 2.9 s | 29 min | 42 MiB |
    | `torch.autograd.grad(..., is_grads_batched=True)` on the double backward | 0.58 s | 5.8 min | 110 MiB |
    | `hessian_vector_products`, double backward, `batch=150` | 20 ms | 12 s | 6.0 GiB |
    | the same inside `slice_stencils()`, `batch=150` | 32 ms | 19 s | 1.6 GiB |
    | the same inside `slice_stencils()`, `batch=300` | 16 ms | 9.8 s | 3.1 GiB |
    | `hessian_vector_products`, reverse over forward, `batch=150` | 70 ms | 42 s | 3.8 GiB |
    | `hessian_vector_products`, difference, `impl="c"`, `batch=300` | 0.9 ms | 0.55 s | 78 MiB |

    PyTorch's own batching of directions, `torch.autograd.grad(..., is_grads_batched=True)` and
    `torch.autograd.functional.hessian(..., vectorize=True)`, does not batch the eager step: its
    legacy vmap has no batching rule for the convolutions' derivatives (nor for `copy_`,
    `zeros_like`, `index_select`), so it loops per direction inside them. The double backward
    builds its graph with the convolutions, whose backward keeps the kernel alone, so a second
    derivative is one more convolution. Inside `sweep.operators.torch.slice_stencils()` the
    uncompiled step runs its stencils as the shifted slices `torch.compile` runs: the same
    products (5e-7 apart), a graph three to four times smaller and 1.4 to 1.7 times the time at
    the same `batch`, so the batch can grow three to four times where memory is the limit (the
    `batch=300` row). Nothing switches to it by itself, and the slices carry no forward-mode
    tangent.
