"""The case library of the gradient consistency matrix.

``backend_gradient_matrix.py`` (eager against the compiled CUDA backend, every
memory mode) imports ``Case``/``CASES``/``run_case``/``make_solver`` and the
comparison helpers from here.  The grids
are small on purpose.  Gradient checks report max absolute error, relative L2
error and cosine similarity, because small gradients can have tiny pointwise
errors even when their direction is wrong.

``Case`` carries the source and receiver loading as axes (``source_type``,
``receiver_type``).  They are not decoration: with the elastic defaults alone
(explosive stress source, velocity receivers) whole families of defect are
unreachable -- see the comments on ``Case.source_type`` and on the
``*_src_*`` / ``*_rec_*`` entries in ``CASES``.

This file used to be a runnable C/CPU-vs-C/CUDA mode check as well; that went
with the compiled CPU engine.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sweep.equations import (  # noqa: E402
    Acoustic,
    Acoustic1st,
    Acoustic1st3D,
    AcousticVTI1st,
    AcousticVTI1st3D,
    ElasticTTI2nd,
    ElasticTTISG,
    ElasticTTISG3D,
    Acoustic3D,
    AcousticBorn,
    AcousticBorn3D,
    AcousticVRZ,
    AcousticVRZ3D,
    DASMu,
    DASMu3D,
    DASZhao,
    DASZhao3D,
    Elastic,
)
from sweep.equations.elastic3d import Elastic as Elastic3D  # noqa: E402
from sweep.propagator.options import CUDAOptions, CkptOptions, MemoryOptions  # noqa: E402
from sweep.propagator.torch import PropTorch  # noqa: E402


@dataclass(frozen=True)
class Case:
    name: str
    equation_cls: type
    shape: tuple[int, ...]
    pml_type: str
    receiver_type: list[str] | None = None
    # How the shot is loaded.  ``None`` = the equation's default
    # (``['sxx','szz']`` for Elastic — an explosive stress source), which is
    # what every case used to get, silently and without a way to change it.
    #
    # It matters far more than a knob-for-completeness: the compiled elastic
    # backward treats the two families differently.  A body-force source
    # (``['vz']``, ``['vx']``) is injected raw into the velocity field, so the
    # stored difference v(it) - v(it+1) that the rho imaging correlates carries
    # the injected amplitude and needs a source-cell correction; a stress source
    # does not go near that term.  Whole classes of defect therefore live only
    # on one side of this axis and are unreachable from the other.
    source_type: list[str] | None = None


@dataclass(frozen=True)
class TensorMetrics:
    max_abs: float
    rel_l2: float
    cosine: float
    reference_norm: float
    candidate_norm: float


@dataclass(frozen=True)
class RunConfig:
    spatial_order: int = 2
    abcn: int = 2
    nt: int = 8
    dt: float = 0.001
    freq: float = 12.0
    delay: float = 0.004
    ckpt_chunks: int = 3
    ckpt_count: int = 2
    transfer_interval: int = 2
    receiver_stride2d: int = 6
    receiver_stride3d: int = 8
    shape2d: tuple[int, int] = (14, 16)
    shape3d: tuple[int, int, int] = (8, 8, 8)


DEFAULT_CONFIG = RunConfig()
CUDA_SUITE_CONFIG = RunConfig(
    spatial_order=4,
    abcn=30,
    nt=120,
    dt=0.0015,
    freq=10.0,
    delay=0.06,
    ckpt_chunks=24,
    ckpt_count=4,
    transfer_interval=4,
    receiver_stride2d=6,
    receiver_stride3d=8,
    shape2d=(48, 56),
    shape3d=(24, 20, 24),
)


CASES = (
    Case("acoustic2d", Acoustic, (14, 16), "cpmlr"),
    Case("acoustic3d", Acoustic3D, (8, 8, 8), "cpmlr"),
    Case("acoustic_born2d", AcousticBorn, (14, 16), "cpmlr"),
    Case("acoustic_born3d", AcousticBorn3D, (8, 8, 8), "cpmlr"),
    Case("acoustic_vrz2d", AcousticVRZ, (14, 16), "cpmlr"),
    Case("acoustic_vrz3d", AcousticVRZ3D, (8, 8, 8), "cpmlr"),
    Case("elastic2d", Elastic, (14, 16), "cpmls"),
    Case("elastic3d", Elastic3D, (8, 8, 8), "cpmls"),
    Case("das2d", DASZhao, (14, 16), "cpmls", ["exx_t", "ezz_t", "das35_t"]),
    Case("das3d", DASZhao3D, (8, 8, 8), "cpmls", ["exx_t", "eyy_t", "ezz_t", "das35_t"]),
    Case("das_mu2d", DASMu, (14, 16), "cpmls", ["exx", "ezz", "exz"]),
    Case("das_mu3d", DASMu3D, (8, 8, 8), "cpmls", ["exx", "eyy", "ezz", "exy", "exz", "eyz"]),
    # Anisotropic elastic.  These were missing when PR#62 revived the matrix,
    # which is why elastic_tti_sg3d kept a negated stress-receiver adjoint and
    # a missing receiver-cell rho correction until 9ee4def.
    #
    # Run these with --scale cuda-suite.  The 'tiny' profile (order 2, abcn 2,
    # nt=8) cannot resolve the TTI rho gradient: it is the smallest of the eight
    # by three orders of magnitude, so eight order-2 steps leave it at the fp32
    # cancellation floor (rel_l2 8e-4..1.6e-3 at cos 1.000000, against the 5e-4
    # default rtol) and the rho cells report FAIL on noise.  At cuda-suite every
    # TTI cell passes.  Same at tiny for the upstream elastic_tti_sg2d, so this
    # is the scale, not the equations.
    Case("elastic_tti_sg2d", ElasticTTISG, (14, 16), "cpmls"),
    Case("elastic_tti_sg3d", ElasticTTISG3D, (8, 8, 8), "cpmls"),
    Case("elastic_tti_2nd2d", ElasticTTI2nd, (14, 16), "cpmls", ["ux", "uz"], ["uz"]),
    # Pseudo-acoustic VTI, first order.  The bit-exactness gate covers these,
    # but the gate only compares C against C -- it cannot see a defect the full
    # and boundary-saving paths share, which is exactly the shape of the
    # operator-adjoint bug these two carried until 2026-08-17 (the material
    # coefficient was multiplied OUTSIDE the derivative, so a homogeneous model
    # hid it completely).  The eager leg is the only reference that can.
    # Run with --scale cuda-suite: like the TTI cases, the tiny profile leaves
    # the smallest gradient at the fp32 cancellation floor.
    Case("acoustic_vti_1st_2d", AcousticVTI1st, (14, 16), "cpmls", ["sH", "sV"], ["sV"]),
    Case("acoustic_vti_1st_3d", AcousticVTI1st3D, (8, 8, 8), "cpmls", ["sH", "sV"], ["sV"]),
    # Variable-density first-order acoustic (p, vx, vz).  Like the VTI pair,
    # run with --scale cuda-suite: the rho gradient needs a resolved wavefield.
    Case("acoustic1st2d", Acoustic1st, (14, 16), "cpmls"),
    Case("acoustic1st3d", Acoustic1st3D, (8, 8, 8), "cpmls"),
    # ---- source / receiver loading axes -------------------------------------
    # Every case above rides on the equation defaults, which for Elastic means
    # an explosive stress source recorded on velocities.  These add the corners
    # that default can never reach.  They are deliberately a short list rather
    # than a cross product: one case per mechanism.
    #
    #   *_src_vz / *_src_vx  body-force loading, the only family whose injection
    #                        lands in the term the rho gradient is built from
    #   *_src_sxz            shear-stress loading (off-diagonal, exercises the
    #                        mu path with no normal-stress component)
    #   *_rec_stress         a stress receiver: the adjoint residual is injected
    #                        into an adjoint STRESS field, which the compiled
    #                        elastic adjoint stores with the opposite sign of
    #                        the true adjoint
    #   *_rec_mixed          velocity and stress receivers together, so a
    #                        per-field sign error cannot hide behind a global one
    Case("elastic2d_src_vz", Elastic, (14, 16), "cpmls", None, ["vz"]),
    Case("elastic2d_src_vx", Elastic, (14, 16), "cpmls", None, ["vx"]),
    Case("elastic2d_src_sxz", Elastic, (14, 16), "cpmls", None, ["sxz"]),
    Case("elastic2d_rec_stress", Elastic, (14, 16), "cpmls", ["sxx", "szz"], None),
    Case("elastic2d_rec_mixed", Elastic, (14, 16), "cpmls", ["vz", "sxx"], ["vz"]),
    Case("elastic3d_src_vz", Elastic3D, (8, 8, 8), "cpmls", None, ["vz"]),
    Case("elastic3d_rec_stress", Elastic3D, (8, 8, 8), "cpmls", ["sxx", "syy", "szz"], None),
    Case("elastic_tti_sg2d_rec_stress", ElasticTTISG, (14, 16), "cpmls", ["sxx", "szz"], None),
    Case("elastic_tti_sg2d_rec_sxz", ElasticTTISG, (14, 16), "cpmls", ["vz", "sxz"], ["vz"]),
    Case("elastic_tti_sg2d_src_vz", ElasticTTISG, (14, 16), "cpmls", None, ["vz"]),
    Case("elastic_tti_sg3d_rec_stress", ElasticTTISG3D, (8, 8, 8), "cpmls",
         ["sxx", "syy", "szz"], None),
    Case("elastic_tti_sg3d_src_vz", ElasticTTISG3D, (8, 8, 8), "cpmls", None, ["vz"]),
    Case("das_mu2d_src_vz", DASMu, (14, 16), "cpmls", ["exx", "ezz", "exz"], ["vz"]),
)

# Gradients impl='c' is KNOWN not to produce, keyed by (case-name prefix, grad
# name).  These are reported as MISSING rather than FAIL so the matrix keeps a
# usable signal — but they are counted, printed, and cross-checked: if the
# gradient ever shows up, the run FAILS with "prune the stale entry", so an
# entry cannot outlive the gap it documents.
#
# Every one of these would be a real hole, not a tolerance question: the
# candidate returning exactly 0.0 while eager returns a finite gradient.  The
# source-wavelet gradients the compiled backwards never compute (elastic, DAS,
# first-order VTI: no wavelet slot in grads_out) used to sit here, silently None;
# impl='c' now refuses them, so they are KNOWN_REFUSED_GRADIENTS below.
KNOWN_MISSING_GRADIENTS = {}

# Gradients impl='c' REFUSES: the equation's ``c_refuse_grads`` (or, for a
# wavelet without a grads_out slot, the compiled forward itself) raises
# NotImplementedError before anything runs when one of them requires grad.  The
# matrix never asks the compiled backend for them (``run_case(refuse=...)``
# creates those tensors without requires_grad) and reports them as declared
# gaps, like the entries above.  Keep this table in step with the refusals.
KNOWN_REFUSED_GRADIENTS = {
    ("elastic", "wavelet"): "impl='c' elastic refuses the source-wavelet gradient",
    ("das", "wavelet"): "impl='c' DAS refuses the source-wavelet gradient",
    ("das_mu", "wavelet"): "impl='c' DAS-mu refuses the source-wavelet gradient",
    # The MODEL gradients (vp, epsilon, delta, rho) do match eager -- it is only
    # the source-wavelet slot that the compiled backward never fills.
    ("acoustic_vti_1st", "wavelet"): "impl='c' VTI-1st refuses the source-wavelet gradient",
    ("acoustic1st", "wavelet"): "impl='c' Acoustic1st refuses the source-wavelet gradient",
    ("acoustic_vrz", "wavelet"): "impl='c' VRZ refuses the source-wavelet gradient",
    ("acoustic_born", "wavelet"): "impl='c' LSRTM refuses the source-wavelet gradient",
    # the RWI tomographic vp gradient (terms II+III+IV, Wu & Alkhalifah 2015)
    # comes from the full and boundary-saving backwards only.  (reason, modes):
    # those modes only.
    ("acoustic_born", "vp"): ("impl='c' LSRTM refuses the RWI vp gradient in the checkpoint modes",
                               ("ckpt_chunk", "ckpt_recursive")),
}


def _declared(table, case_name: str, grad_name: str, mode: str | None) -> str | None:
    if (mode or "").partition("/")[2].startswith("eager"):
        return None                      # the gaps are the compiled backward's
    best = None
    for (prefix, name), entry in table.items():
        reason, modes = (entry, None) if isinstance(entry, str) else entry
        if name != grad_name or not case_name.startswith(prefix):
            continue
        if modes is not None and (mode or "").split("/", 1)[0] not in modes:
            continue
        if best is None or len(prefix) > best[0]:
            best = (len(prefix), reason)
    return None if best is None else best[1]


def refused_gradient(case_name: str, grad_name: str, mode: str | None = None) -> str | None:
    """The KNOWN_REFUSED_GRADIENTS reason for this gradient, or None."""
    return _declared(KNOWN_REFUSED_GRADIENTS, case_name, grad_name, mode)


def known_missing_gradient(case_name: str, grad_name: str, mode: str | None = None) -> str | None:
    """Longest matching prefix wins, so ``acoustic_born3d`` can declare a gap
    that ``acoustic_born`` does not.  A ``(reason, modes)`` entry declares the
    gap in those modes only (``mode`` may carry a ``/<backend>`` suffix).
    Refused gradients count as declared gaps too."""
    return (_declared(KNOWN_MISSING_GRADIENTS, case_name, grad_name, mode)
            or refused_gradient(case_name, grad_name, mode))


MODES = ("full", "bs", "ckpt_chunk", "ckpt_recursive")
CUDA_MODE_REFERENCE_ONLY = {
    ("acoustic_vrz2d", "bs"),
    ("acoustic_vrz3d", "bs"),
    ("elastic2d", "bs"),
    ("elastic3d", "bs"),
    # Same mechanism as the elastic entries -- the bs rho gradient differs
    # from full at the source/receiver CELLS (stress-source / stress-receiver
    # bookkeeping against a reconstructed rather than stored wavefield), not
    # in reconstruction quality. These four surfaced when the wavelet
    # bookkeeping misfire stopped masking per-cell first-error reporting.
    ("das_mu2d", "bs"),
    ("das_mu3d", "bs"),
    ("elastic2d_src_sxz", "bs"),
    ("elastic2d_rec_stress", "bs"),
    ("elastic3d_rec_stress", "bs"),
}


def config_for_scale(scale: str) -> RunConfig:
    if scale == "tiny":
        return DEFAULT_CONFIG
    if scale == "cuda-suite":
        return CUDA_SUITE_CONFIG
    raise ValueError(f"Unknown scale {scale!r}")


def scaled_cases(config: RunConfig, selected: tuple[Case, ...] = CASES) -> tuple[Case, ...]:
    out: list[Case] = []
    for case in selected:
        shape = config.shape2d if len(case.shape) == 2 else config.shape3d
        out.append(dataclasses.replace(case, shape=shape))
    return tuple(out)


def ricker(nt: int, dt: float, fm: float = 12.0, delay: float = 0.004) -> np.ndarray:
    """Shape ``(nt,)`` — mode A1 of the source/receiver IO contract (one shared
    wavelet, one point source per shot).

    This used to return ``(1, 1, nt)``, which ``PropBase._normalize_io`` reads
    as source-encoding mode (mode B) and rejects outright; that is what had this
    harness raising ``ValueError: wavelet must have shape (nt,) or (nsrc, nt)``
    on every single case.  The ``(1, 1, ndim)`` sources it was paired with were
    the other half of the problem: still accepted, but silently routing a suite
    meant to exercise the ordinary single-shot path through the encoded one.
    """
    t = np.arange(nt, dtype=np.float32) * dt - delay
    arg = np.pi * fm * t
    return ((1.0 - 2.0 * arg**2) * np.exp(-arg**2)).astype(np.float32)


def geometry(shape: tuple[int, ...], config: RunConfig = DEFAULT_CONFIG) -> tuple[np.ndarray, np.ndarray]:
    """Mode A1 geometry: sources ``(nshots, ndim)``, receivers ``(nshots, nrec,
    ndim)``.  ``sources`` used to be ``(1, 1, ndim)`` — accepted, but that is
    the source-encoding shape, so the suite was exercising the encoded path
    rather than the ordinary single-shot one it documents."""
    radius = max(1, config.spatial_order // 2)
    source_z = max(1, min(shape[0] - 1, shape[0] // 4))
    receiver_z = max(1, min(shape[0] - 1, radius))
    margin = max(2, radius)
    if len(shape) == 2:
        nz, nx = shape
        source = np.array([[nx // 2, source_z]], dtype=np.int32)
        rec_x = np.arange(margin, max(margin + 1, nx - margin), config.receiver_stride2d, dtype=np.int32)
        if rec_x.size == 0:
            rec_x = np.array([nx // 2], dtype=np.int32)
        rec_z = np.full(rec_x.size, receiver_z, dtype=np.int32)
        receivers = np.stack([np.clip(rec_x, 0, nx - 1), rec_z], axis=-1)[None, ...]
        return source, receivers

    nz, ny, nx = shape
    source = np.array([[nx // 2, ny // 2, source_z]], dtype=np.int32)
    rec_x = np.arange(margin, max(margin + 1, nx - margin), config.receiver_stride3d, dtype=np.int32)
    rec_y = np.arange(margin, max(margin + 1, ny - margin), config.receiver_stride3d, dtype=np.int32)
    if rec_x.size == 0:
        rec_x = np.array([nx // 2], dtype=np.int32)
    if rec_y.size == 0:
        rec_y = np.array([ny // 2], dtype=np.int32)
    grid_y, grid_x = np.meshgrid(np.clip(rec_y, 0, ny - 1), np.clip(rec_x, 0, nx - 1), indexing="ij")
    rec_z = np.full(grid_x.size, receiver_z, dtype=np.int32)
    receivers = np.stack([grid_x.reshape(-1), grid_y.reshape(-1), rec_z], axis=-1)[None, ...]
    return source, receivers


def model_arrays(model_names: list[str], shape: tuple[int, ...]) -> list[np.ndarray]:
    grid = np.linspace(0.0, 1.0, num=int(np.prod(shape)), dtype=np.float32).reshape(shape)
    arrays: list[np.ndarray] = []
    for name in model_names:
        if name == "vp":
            arrays.append(2200.0 + 60.0 * grid)
        elif name == "vs":
            arrays.append(1200.0 + 30.0 * grid)
        elif name == "rho":
            arrays.append(2100.0 + 20.0 * grid)
        elif name == "mp":
            arrays.append(0.03 + 0.01 * grid)
        elif name == "z":
            arrays.append(4.6e6 + 1.0e4 * grid)
        # Anisotropic (TTI) parameters.  Non-uniform on purpose: a constant
        # Thomsen/angle field degenerates several of these gradients and hides
        # defects (see reference_canonical_gradient_test_model).  Nonzero
        # theta/phi also keep the Bond rotation off its VTI fallback branch.
        elif name == "vp0":
            arrays.append(2200.0 + 60.0 * grid)
        elif name == "vs0":
            arrays.append(1200.0 + 30.0 * grid)
        elif name == "vh":
            arrays.append(2400.0 + 60.0 * grid)
        elif name == "epsilon":
            arrays.append(0.08 + 0.04 * grid)
        elif name == "delta":
            arrays.append(0.03 + 0.02 * grid)
        elif name == "eta":
            arrays.append(0.04 + 0.02 * grid)
        elif name == "gamma":
            arrays.append(0.05 + 0.02 * grid)
        elif name == "theta":
            arrays.append(0.25 + 0.10 * grid)
        elif name == "phi":
            arrays.append(0.15 + 0.08 * grid)
        else:
            raise KeyError(f"No synthetic model recipe for {name!r}.")
    return [array.astype(np.float32, copy=False) for array in arrays]


def make_equation(case: Case, device: torch.device | None = None, config: RunConfig = DEFAULT_CONFIG) -> object:
    return case.equation_cls(spatial_order=config.spatial_order, device=device or torch.device("cpu"), backend="torch")


def make_solver(case: Case, mode: str, device: torch.device | None = None, config: RunConfig = DEFAULT_CONFIG) -> PropTorch:
    device = device or torch.device("cuda")      # impl="c": the CUDA core; a CPU device runs the host core
    equation = make_equation(case, device, config)
    common = dict(
        shape=case.shape,
        abcn=config.abcn,
        dh=10.0,
        dt=config.dt,
        dev=device,
        pml_type=case.pml_type,
        nt=config.nt,
        B=1,
        receiver_type=case.receiver_type,
        source_type=case.source_type,
    )
    if mode == "full":
        return PropTorch(
            equation,
            backend="torch",
            impl="c",
            use_ckpt=False,
            boundary_saving_config={"enabled": False},
            **common,
        )
    if mode == "bs":
        bs = {"enabled": True, "storage": "cpu", "transfer_interval": config.transfer_interval}
        if device.type != "cuda":
            # The CUDA matrix stages the ring through host RAM; on the host core
            # the ring already lives on the compute device ('gpu' means on-device).
            bs = {"enabled": True, "storage": "gpu"}
        return PropTorch(
            equation,
            backend="torch",
            impl="c",
            use_ckpt=False,
            boundary_saving_config=bs,
            **common,
        )
    if mode == "ckpt_chunk":
        cuda_options = CUDAOptions(
            memory=MemoryOptions(strategy="ckpt", ckpt=CkptOptions(mode="chunk", chunks=config.ckpt_chunks))
        )
        return PropTorch(equation, backend="torch", impl="c", cuda_options=cuda_options, **common)
    if mode == "ckpt_recursive":
        cuda_options = CUDAOptions(
            memory=MemoryOptions(strategy="ckpt", ckpt=CkptOptions(mode="recursive", count=config.ckpt_count))
        )
        return PropTorch(equation, backend="torch", impl="c", cuda_options=cuda_options, **common)
    raise ValueError(mode)


def run_case(
    solver: PropTorch,
    case: Case,
    device: torch.device | None = None,
    config: RunConfig = DEFAULT_CONFIG,
    refuse: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``refuse``: names ("wavelet" or a model) created without requires_grad --
    the gradients the solver refuses (KNOWN_REFUSED_GRADIENTS); they come back
    as zeros."""
    device = device or torch.device("cpu")
    wavelet = torch.tensor(
        ricker(nt=config.nt, dt=config.dt, fm=config.freq, delay=config.delay),
        dtype=torch.float32,
        device=device,
        requires_grad="wavelet" not in refuse,
    )
    sources, receivers = geometry(case.shape, config)
    model_names = make_equation(case, device, config).models
    models = [
        torch.tensor(array, dtype=torch.float32, device=device, requires_grad=name not in refuse)
        for name, array in zip(model_names, model_arrays(model_names, case.shape))
    ]

    record = solver(wavelet, sources, receivers, models=models)
    loss = record.pow(2).mean()
    loss.backward()

    def grad_or_zero(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.grad is None:
            return torch.zeros_like(tensor, device="cpu")
        return tensor.grad.detach().cpu().clone()

    grads = {"wavelet": grad_or_zero(wavelet)}
    grads.update({name: grad_or_zero(tensor) for name, tensor in zip(model_names, models)})
    return record.detach().cpu().clone(), grads


def tensor_metrics(candidate: torch.Tensor, reference: torch.Tensor, *, eps: float) -> TensorMetrics:
    candidate_flat = candidate.detach().to(dtype=torch.float64).reshape(-1)
    reference_flat = reference.detach().to(dtype=torch.float64).reshape(-1)
    diff = candidate_flat - reference_flat
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    reference_norm = float(torch.linalg.vector_norm(reference_flat).item())
    candidate_norm = float(torch.linalg.vector_norm(candidate_flat).item())
    rel_l2 = float(torch.linalg.vector_norm(diff).item() / max(reference_norm, eps))
    if reference_norm <= eps or candidate_norm <= eps:
        cosine = float("nan")
    else:
        cosine = float(torch.dot(candidate_flat, reference_flat).item() / (candidate_norm * reference_norm))
        cosine = max(-1.0, min(1.0, cosine))
    return TensorMetrics(
        max_abs=max_abs,
        rel_l2=rel_l2,
        cosine=cosine,
        reference_norm=reference_norm,
        candidate_norm=candidate_norm,
    )


def format_metrics(metrics: TensorMetrics) -> str:
    cosine = "nan" if np.isnan(metrics.cosine) else f"{metrics.cosine:.8f}"
    return (
        f"max_abs={metrics.max_abs:.3e} "
        f"rel_l2={metrics.rel_l2:.3e} "
        f"cos={cosine}"
    )


def assert_gradient_cosine(
    case_name: str,
    mode: str,
    name: str,
    metrics: TensorMetrics,
    *,
    threshold: float,
    eps: float,
) -> None:
    reference_zero = metrics.reference_norm <= eps
    candidate_zero = metrics.candidate_norm <= eps
    if reference_zero and candidate_zero:
        return
    if reference_zero != candidate_zero:
        raise AssertionError(
            f"{case_name}/{mode} {name} gradient norm mismatch: "
            f"reference_norm={metrics.reference_norm:.3e}, "
            f"candidate_norm={metrics.candidate_norm:.3e}, "
            f"{format_metrics(metrics)}"
        )
    if metrics.cosine < threshold:
        raise AssertionError(
            f"{case_name}/{mode} {name} gradient cosine below threshold: "
            f"{format_metrics(metrics)} threshold={threshold:.8f}"
        )


def effective_atol(reference: torch.Tensor, atol: float, atol_scale: float) -> float:
    """Absolute tolerance measured in units of the reference's own peak.

    A fixed ``atol`` cannot serve this case list: the compared tensors span
    ~1e-9 to ~1e9 (a stress receiver moves the record scale by six orders of
    magnitude on its own).  And it fails in the dangerous direction — the old
    ``atol=1e-5`` floor was LARGER than an entire elastic rho gradient (peak
    ~1e-6), so every element passed unconditionally and the comparison was
    vacuous.  That is why adding the source_type axis alone did not turn the
    body-force rho defects red; the axis was reaching the right configuration
    and the tolerance was throwing the answer away.

    Scale it to the reference peak, and keep the fixed value only as the
    degenerate fallback for an all-zero reference.
    """
    if atol_scale <= 0:
        return atol
    peak = float(reference.detach().abs().max()) if reference.numel() else 0.0
    return atol_scale * peak if peak > 0.0 else atol


def assert_result_consistent(
    case_name: str,
    mode: str,
    reference: tuple[torch.Tensor, dict[str, torch.Tensor]],
    candidate: tuple[torch.Tensor, dict[str, torch.Tensor]],
    *,
    reference_label: str,
    rtol: float,
    atol: float,
    cosine_threshold: float,
    cosine_eps: float,
) -> list[str]:
    reference_record, reference_grads = reference
    candidate_record, candidate_grads = candidate
    torch.testing.assert_close(
        candidate_record,
        reference_record,
        rtol=rtol,
        atol=atol,
        msg=lambda msg: f"{case_name}/{mode} record differs from {reference_label}\n{msg}",
    )
    summaries: list[str] = []
    for name, reference_grad in reference_grads.items():
        candidate_grad = candidate_grads[name]
        metrics = tensor_metrics(candidate_grad, reference_grad, eps=cosine_eps)
        torch.testing.assert_close(
            candidate_grad,
            reference_grad,
            rtol=rtol,
            atol=atol,
            msg=lambda msg, name=name, metrics=metrics: (
                f"{case_name}/{mode} {name} gradient differs from {reference_label}\n"
                f"{format_metrics(metrics)}\n{msg}"
            ),
        )
        assert_gradient_cosine(
            case_name,
            mode,
            name,
            metrics,
            threshold=cosine_threshold,
            eps=cosine_eps,
        )
        summaries.append(f"{name}: {format_metrics(metrics)}")
    return summaries


def compare_result_to_reference(
    case_name: str,
    mode: str,
    reference: tuple[torch.Tensor, dict[str, torch.Tensor]],
    candidate: tuple[torch.Tensor, dict[str, torch.Tensor]],
    *,
    reference_label: str,
    rtol: float,
    atol: float,
    cosine_threshold: float,
    cosine_eps: float,
    strict: bool,
    atol_scale: float = 2e-4,
    record_atol_scale: float = 1e-3,
) -> tuple[bool, list[str], list[str], list[str]]:
    """Returns ``(ok, summaries, errors, missing)``.

    ``missing`` lists gradients this backend is DECLARED not to produce (see
    ``KNOWN_MISSING_GRADIENTS``).  They are kept out of ``errors`` so the matrix
    still has a usable pass/fail signal, and reported separately so they stay
    visible — a silently-zero gradient is the failure mode that hid the elastic
    source-wavelet gap for the whole life of the feature.
    """
    reference_record, reference_grads = reference
    candidate_record, candidate_grads = candidate
    summaries: list[str] = []
    errors: list[str] = []

    record_metrics = tensor_metrics(candidate_record, reference_record, eps=cosine_eps)
    try:
        torch.testing.assert_close(
            candidate_record,
            reference_record,
            rtol=rtol,
            atol=effective_atol(reference_record, atol, record_atol_scale),
            msg=lambda msg: f"{case_name}/{mode} record differs from {reference_label}\n{msg}",
        )
    except AssertionError as exc:
        errors.append(str(exc).splitlines()[0])
    summaries.append(f"record: {format_metrics(record_metrics)}")

    missing: list[str] = []
    for name, reference_grad in reference_grads.items():
        candidate_grad = candidate_grads[name]
        metrics = tensor_metrics(candidate_grad, reference_grad, eps=cosine_eps)
        gap = known_missing_gradient(case_name, name, mode)
        if gap is not None:
            # Declared missing on this backend. Report it in its own category so
            # the matrix keeps a usable pass/fail signal — but never drop it, and
            # flag the entry as stale the moment the gradient shows up, so the
            # list cannot quietly outlive the gap it documents.
            # The entry is stale only if the candidate actually RETURNS the
            # gradient. Against an eager reference the gap shows up as
            # zero-vs-nonzero; against a same-backend reference (the within
            # scope) BOTH sides lack it and the comparison is vacuous -- that
            # is consistent with the declaration, not evidence against it.
            absent = metrics.candidate_norm <= cosine_eps
            if absent:
                vac = ("" if metrics.reference_norm > cosine_eps
                       else " [vacuous here: the reference lacks it too]")
                missing.append(f"{case_name}/{mode} {name}: {gap}{vac}")
                summaries.append(f"{name}: MISSING ({gap})")
                continue
            errors.append(
                f"{case_name}/{mode} {name}: KNOWN_MISSING_GRADIENTS claims this "
                f"gradient is absent ({gap}) but the candidate returned one "
                f"({format_metrics(metrics)}) — prune the stale entry"
            )
            continue
        try:
            torch.testing.assert_close(
                candidate_grad,
                reference_grad,
                rtol=rtol,
                atol=effective_atol(reference_grad, atol, atol_scale),
                msg=lambda msg, name=name, metrics=metrics: (
                    f"{case_name}/{mode} {name} gradient differs from {reference_label}\n"
                    f"{format_metrics(metrics)}\n{msg}"
                ),
            )
            assert_gradient_cosine(
                case_name,
                mode,
                name,
                metrics,
                threshold=cosine_threshold,
                eps=cosine_eps,
            )
        except AssertionError as exc:
            errors.append(str(exc).splitlines()[0])
        summaries.append(f"{name}: {format_metrics(metrics)}")

    if errors and strict:
        raise AssertionError("\n".join(errors))
    return not errors, summaries, errors, missing
