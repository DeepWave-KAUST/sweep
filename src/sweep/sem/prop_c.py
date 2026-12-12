"""CUDA (``impl='c'``) propagator for sweep.sem — acoustic-potential (Phase 0/1).

Mirrors the FD ``impl='c'`` split: a compiled propagator that reuses ALL of the eager
:class:`SEMPropagator`'s host-side setup (mesh build, source/receiver Lagrange stamps,
source patterns, PML guard) and overrides only the time loop, dispatching it to the
``sweep._C.sem2d_acoustic_*`` device kernels over Python-allocated buffers (the project's
hard rule: every wavefield/output buffer is allocated here, not in the ``.cu``).

Autograd: the eager ``build()`` runs OUTSIDE the autograd Function (with vp_e/rho_e
requiring grad), so ``eq._inv_M`` / ``eq._inv_rho`` carry the model graph. The Function
takes those (cast to cuda-fp32) + the wavelet as differentiable inputs and returns their
gradients from the adjoint kernel; PyTorch then chains inv_M/inv_rho through ``build()``
back to vp_e/rho_e. fp32 only; single backward (no double-backward). CPML/elastic/3D are
later phases — this fails fast on anything it does not cover.
"""

from __future__ import annotations

import functools

import torch

from .propagator import SEMPropagator, receiver_gather
from .equations.acoustic_elastic2d import AcousticElasticSEM2D
from .equations.acoustic_potential2d import AcousticPotentialSEM2D
from .equations.acoustic3d import AcousticSEM3D
from .equations.acoustic3d_deformed import AcousticSEM3DDeformed
from .equations.elastic3d import ElasticSEM3D
from .equations.elastic3d_deformed import ElasticSEM3DDeformed
from .equations.elastic_sh2d import ElasticSHSEM2DDeformed
from .equations.elastic_vs3d import ElasticVSSEM3D
from .equations.elastic_vs3d_deformed import ElasticVSSEM3DDeformed
from .equations.elastic_tti_vs3d import (_CIJ, _VTI, ElasticTTISEM3D,
                                         ElasticTTISEM3DDeformed, ElasticVTISEM3D,
                                         ElasticVTISEM3DDeformed)
from .equations.visco_elastic_vs3d import ViscoElasticVSSEM3D, ViscoElasticVSSEM3DDeformed
from .equations.visco_elastic_vs_deformed import (ViscoElasticVSSEM2DDeformed,
                                                 gsls_weights)
from .equations.elastic_vs_deformed import ElasticVSSEM2DDeformed
from .equations.elastic_vti_vs_deformed import (ElasticTTISEM2DDeformed,
                                                ElasticVTISEM2DDeformed)
from .drivers.vs2d import _SEMElasticVS2DC
from .drivers.biot2d import _SEMBiot2DC
from .drivers.biot3d import _SEMBiot3DC
from .equations.biot_vs3d_deformed import BiotVSSEM3DDeformed
from .equations.biot_vs_deformed import BiotAnisoPermSEM2DDeformed, BiotVSSEM2DDeformed
from .equations.visco_biot_vs_deformed import ViscoBiotVSSEM2DDeformed
from .equations.elastic2d_deformed import ElasticSEM2DDeformed
from .cdrive import (AC_CPML_FIELDS, EL_CPML_FIELDS, EL_CPML_TRIPLES,
                     METRIC_NAMES, apply_recorded, source_csr, src_wavelets)
from .drivers.acoustic2d import _SEMAcousticCpmlC
from .drivers.elastic2d import _SEMElasticCpmlC
from .drivers.fluid_solid import _SEMFluidSolidC
from .drivers.bare import (_SEMAcousticC, _SEMElasticC, _SEMAcoustic3DC,
                           _SEMElastic3DC, _SEMElasticVS3DC, _SEMElasticVS3DAnisoC,
                           _SEMViscoElasticVS3DC, _VS3D_CPML)
# The autograd Functions live in sweep.sem.drivers (one module per equation
# family, filled through sweep.sem.cdrive); they are re-exported here for
# the callers and tests that import them from prop_c. The bar for moving one
# was the previous tree's input structs, field for field, plus the gate.


def sem_c_available() -> bool:
    """True when the compiled ``sweep._C`` binding with the SEM entry points is usable.

    The SEM kernels run on CUDA only, so a box without a CUDA device answers
    False before touching ``sweep._C``: that namespace also serves the host
    (CPU) core, which carries the SEM entries as stubs (and loading it could
    mean building it)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        import sweep._C as _C
        return hasattr(_C, "sem2d_acoustic_forward")
    except Exception:
        return False


# The classes the 2-D acoustic-potential kernels run: the potential form and the
# SH form, which is that equation built with vp = vs and the density
# 1 / (rho vs^2) -- the same operators, C-PML and boundary hooks on other
# numbers (sweep.sem.equations.elastic_sh2d). The dispatch, the shot batch,
# the per-shot models, boundary saving and the graphed gradient take both;
# any other subclass of the potential form is refused there.
_POTENTIAL_2D = (AcousticPotentialSEM2D, ElasticSHSEM2DDeformed)


def sem_c_shot_batchable(eq) -> bool:
    """Equations whose impl='c' kernels take the shot-batch axis (B > 1).

    Today: the three 2-D C-PML paths -- acoustic-potential (the FWI
    workhorse, and the SH form on its kernels), the coupled fluid-solid (the
    OBN workhorse -- ~15-20 launches per step made its per-shot loop the most
    launch-bound of all) and the standalone elastic. The other paths keep the
    per-shot loop, which is correct, just unamortised. The exact classes
    only, as in the dispatch: the kernels are checked against these, not
    against their subclasses (the visco-acoustic potential, the visco-elastic
    class).
    """
    return (type(eq) in (*_POTENTIAL_2D, AcousticElasticSEM2D, ElasticSEM2DDeformed)
            and getattr(eq, "cpml", None) is not None)


def sem_c_model_batchable(eq) -> bool:
    """Shot-batchable equations that ALSO take per-shot materials (Bm == B).

    The fluid-solid batch shares one model by design (its Function has no Bm),
    so it is shot-batchable but not model-batchable -- per-shot models there
    fall back to the per-shot loop.
    """
    return (type(eq) in _POTENTIAL_2D
            and getattr(eq, "cpml", None) is not None)


def _fs_batch_consts(props, memory, store=None, store_elem=None):
    """Batched fluid-solid consts: shared geometry/receivers from ``props[0]``,
    the three source patterns stacked ``(B, ng)``, ``B``, the three
    boundary-saving flags of :func:`_bs_flags` and the band keys set. Shared
    by :func:`sem_c_forward_shot_batch` and the CUDA-graph runner so the two
    batched entry points cannot drift. ``B == 1`` (a single prop) keeps the
    historical single-shot layout up to a leading length-1 pattern axis, which
    the C driver reads identically. ``store`` / ``store_elem`` are the node
    and the (already resolved) element ring dtypes, as for ``_bs_flags``; the
    graph runner takes no store dtype and leaves both None, i.e. fp32 rings."""
    p0 = props[0]
    c = _stack_patterns(p0._fluid_solid_consts(), props,
                        ("pat_chi", "pat_x", "pat_z"))
    c["B"] = len(props)
    c.update(_bs_flags(memory, store, store_elem))
    if p0.eq.cpml is not None:             # see _forward_fluid_solid
        c.update(p0._fluid_solid_bands())
    return c


def sem_c_forward_shot_batch(props, wavelet, materials=None, memory=None,
                             bs_store_dtype=None, bs_store_dtype_elem=None):
    """Run B same-receiver shots of the acoustic C-PML path in ONE batched
    CUDA call. ``props`` are the per-shot :class:`SEMCudaPropagator`\\ s (they
    contribute only their source patterns; geometry, receivers and the C-PML
    profile come from ``props[0]`` and must be shared -- the caller guarantees
    identical receiver rows). ``wavelet`` is ``(nt,)`` shared or ``(B, nt)``
    per-shot. ``materials`` overrides the (inv_rho, inv_M, kappa) triple with
    per-shot stacks ``(B, ...)`` -- the Bm == B case; ``None`` reads the
    single shared model off the equation (Bm == 1, the degenerate
    "same model, different sources" batch). ``memory='boundary'`` runs the
    backward on the batched C-PML band ring -- (nt, B, nband) histories
    instead of the (nt, B, ng) save-all fields, which is what makes LARGE
    batches affordable in fwd+bwd. Returns ``(B, n_rec, nt)``.
    ``bs_store_dtype`` / ``bs_store_dtype_elem`` store the batched rings as
    the per-shot ``forward`` stores each shot's (the int8 scale is per field,
    step and shot), and ``bs_store_dtype_elem`` is refused on the paths that
    ring nodes only, as there.

    The coupled fluid-solid and standalone elastic C-PML paths batch too
    (same conditions), except the model is ALWAYS shared (``materials`` must
    be None -- one model serves every shot of the FWI inner loop) and the
    return is ``(B, n_rec, nt, ncomp)`` with the components selected and
    ordered by ``props[0].receiver_type`` (fs: chi/u_x/u_z; elastic:
    u_x/u_z), exactly like the per-shot ``forward``.
    """
    p0 = props[0]
    eq = p0.eq
    if not sem_c_shot_batchable(eq):
        raise NotImplementedError(
            f"{type(eq).__name__} has no shot-batched impl='c' kernel (only "
            "AcousticPotentialSEM2D, ElasticSHSEM2DDeformed, AcousticElasticSEM2D and "
            "ElasticSEM2DDeformed with a C-PML do); use impl='eager'.")
    _refuse_node_ring_elem_store(eq, bs_store_dtype_elem)
    B = len(props)
    t = lambda x: x.to("cuda", torch.float32)
    wav = wavelet.to("cuda", torch.float32)
    store_elem = (bs_store_dtype if bs_store_dtype_elem is None
                  else bs_store_dtype_elem)
    flags = lambda: _bs_flags(memory, bs_store_dtype, store_elem)
    if isinstance(eq, ElasticSEM2DDeformed):
        if materials is not None:
            raise NotImplementedError(
                "per-shot materials are not wired for the elastic batch "
                "(its kernels always share one model across the batch)")
        c = _stack_patterns(p0._elastic_cpml_consts(), props, ("pat_x", "pat_z"))
        c.update(B=B, illum=p0.illumination, **flags())
        comps = apply_recorded(
            _SEMElasticCpmlC, t(eq._lam), t(eq._mu), t(eq._lam2mu), t(eq._inv_M),
            t(eq._w_rho_J), wav, c)
        return _select_components(p0, comps)
    if isinstance(eq, AcousticElasticSEM2D):
        if materials is not None:
            raise NotImplementedError(
                "per-shot materials are not wired for the fluid-solid batch "
                "(the coupled path always shares one model across the batch)")
        c = dict(_fs_batch_consts(props, memory, bs_store_dtype, store_elem),
                 illum=p0.illumination)
        ac, el = eq.ac, eq.el
        comps = apply_recorded(
            _SEMFluidSolidC, t(ac._inv_rho), t(ac._inv_M), t(ac.kappa_node),
            t(el._lam), t(el._mu), t(el._lam2mu), t(el._inv_M),
            t(el._w_rho_J), wav, c)
        return _select_components(p0, comps)
    c = _stack_patterns(p0._cpml_consts(), props, ("src_pattern",))
    c.update(B=B, illum=p0.illumination, **flags())
    if materials is None:
        c["Bm"] = 1
        inv_rho, inv_M, kappa = t(eq._inv_rho), t(eq._inv_M), t(eq.kappa_node)
    else:
        c["Bm"] = B
        inv_rho, inv_M, kappa = (t(x) for x in materials)
    return apply_recorded(_SEMAcousticCpmlC, inv_rho, inv_M, kappa, wav, c)


def _select_components(prop, comps):
    """``(B, n_rec, nt, ncomp)`` in ``receiver_type`` order -- the batched
    twin of :meth:`SEMCudaPropagator._assemble` (no (nt, nrec) transpose)."""
    recv = [sp.name for sp in prop.eq.field_specs if sp.supports_receiver]
    at = {nm: i for i, nm in enumerate(recv)}
    rtype = prop.receiver_type or recv
    return torch.stack([comps[at[nm]] for nm in rtype], -1)


def _f32(t):
    """To CUDA fp32, contiguous -- the cast every consts builder used to
    define as a local lambda (12 identical copies; i64 had 9)."""
    return t.to(device="cuda", dtype=torch.float32).contiguous()


def _i64(t):
    return t.to(device="cuda", dtype=torch.int64).contiguous()


def _memo_consts(fn):
    """Cache a constants dict on the propagator instance (returns a shallow copy
    so callers may freely add keys).

    These constants are pure geometry / acquisition -- ibool, the metric terms,
    the flattened C-PML profile, the source patterns and receiver gathers. They
    do NOT depend on the model tensors, which reach the autograd Function as
    separate arguments. Rebuilding them on every forward call was pure waste,
    and worse: the C-PML band indices go through ``torch.nonzero``, which has to
    report its output size to the host. That HOST SYNC on every call also makes
    the C++ time loop impossible to capture in a CUDA graph
    (cudaErrorStreamCaptureInvalidated).
    """
    key = "_memo_" + fn.__name__

    @functools.wraps(fn)
    def wrap(self):
        # a wavelet per source zeroes the source patterns (_ConstsBase.pattern):
        # that dict is kept apart from the shared-wavelet one
        k = key + ("_table" if getattr(self, "_c_src_table", None) is not None else "")
        c = getattr(self, k, None)
        if c is None:
            c = fn(self)
            setattr(self, k, c)
        return dict(c)

    return wrap


# Boundary-saving ring storage precision. The ring is O(nt * nband) and is the
# dominant BS allocation, so this is the main memory lever after rim mode.
# int8 additionally needs a (n_fields, nt) fp32 amax table, which the C side
# fills on save and reads on restore.
_BAND_KIND = {None: 0, torch.float32: 0, "fp32": 0,
              torch.bfloat16: 1, "bf16": 1,
              torch.int8: 2, "int8": 2}
_BAND_DTYPE = {0: torch.float32, 1: torch.bfloat16, 2: torch.int8}


def _has_element_rings(eq):
    """Do this equation's boundary rings carry ELEMENT histories?

    Only the elastic and coupled paths do; the acoustic ones ring nodes
    only, so a separate element store dtype would be a silent no-op there
    and is refused instead.
    """
    from .equations import AcousticElasticSEM2D, ElasticSEM2DDeformed
    return type(eq) in (ElasticSEM2DDeformed, AcousticElasticSEM2D)


def _refuse_node_ring_elem_store(eq, bs_store_dtype_elem):
    """Refuse ``bs_store_dtype_elem`` on an equation whose rings hold nodes
    only (:func:`_has_element_rings`). The single shot and the shot batch
    both call it before anything runs; the acoustic drivers read the node
    ring dtype alone, so the knob would otherwise do nothing."""
    if bs_store_dtype_elem is not None and not _has_element_rings(eq):
        raise ValueError(
            "bs_store_dtype_elem only applies to rings with ELEMENT "
            "histories (the elastic and coupled fluid-solid paths); "
            f"{type(eq).__name__} has node rings only")


def _band_store(store):
    """``store_dtype`` -> ``(kind, torch dtype)``."""
    if store not in _BAND_KIND:
        raise ValueError(
            f"bs_store_dtype must be None/float32/bfloat16/int8; got {store!r}")
    k = _BAND_KIND[store]
    return k, _BAND_DTYPE[k]


# Storage of the 3-D acoustic C-PML memory fields: True keeps psi_d / zeta_d /
# a_d*psi_d (and the backward's zeroed reads) on their axis's index SLAB --
# see sweep/sem/slab.py -- False on every node, the way the drivers did
# before. A module switch rather than a user knob: it exists so a test can
# build both layouts in one process. The drivers fall back to the full
# layout by themselves wherever a save-all state tape is taken (the tape
# copies full arrays).
_PSI_SLAB = True

# The 3-D save-all backward: True saves w_sum^n each forward step and reads
# it back (no forward state is rebuilt: no a*psi, no assembly, no zeta, and
# no g9 exchange under DD; the seven u/psi/zeta tapes are not taken at all),
# False keeps the seven tapes and recomputes w_sum^k as before. Same
# test-facing role as the two switches above.
_WSUM_TAPE = True

# The 2-D acoustic save-all backward, the same trade one dimension down: True
# saves w_sum^n each forward step and reads row k back, so the reverse step
# rebuilds nothing (no assembly, no zeta, no g6 exchange under DD) and the
# forward takes two tapes (chi + w_sum) instead of five. The chi tape STAYS
# either way -- 2-D images inv_rho from chi^k, which 3-D does not, which is
# also why this is its own switch: the two paths have different residues and
# roll back independently.
_WSUM_TAPE_2D = True

# The 3-D acoustic C-PML families (flat and topography) have ONE driver: the
# strip driver in sweep.sem.dd, run with a single strip by PropSEM.forward
# (prop_base._forward_c_dd3d) and by SEMCudaPropagator.forward
# (_forward_acoustic3d_cpml below). The fused single-domain Function that
# used to live here duplicated its allocation, tape, ring, slab and rotation
# logic and was slower and heavier (it built the global equation); it is gone.


def _band_alloc(kind, n_fields, nt, nband, dev, B=1):
    """``(make_one_history, scale_table)`` for a BS ring of ``n_fields``.

    ``B > 1`` sizes the ring for a shot batch: histories ``(nt, B, nband)``
    and the int8 scale table ``(n_fields, nt, B)`` -- one quantisation scale
    per (field, step, SHOT), so one shot's amplitude cannot set another's
    quantisation step. ``B == 1`` keeps the historical shapes exactly.
    """
    dt = _BAND_DTYPE[kind]
    # mk(nb) sizes ONE field's ring (nb defaults to the band)
    def mk(nb=nband):
        shape = (nt, B, nb) if B > 1 else (nt, nb)
        return torch.zeros(*shape, dtype=dt, device=dev)
    scs = (n_fields, nt, B) if B > 1 else (n_fields, nt)
    sc = (torch.zeros(*scs, dtype=torch.float32, device=dev)
          if kind == 2 else torch.empty(0, dtype=torch.float32, device=dev))
    return mk, sc


def _band_edge(c, kind, nt, dev, B=1):
    """``(band_edge_idx, band_edge)`` for a node ring stored as ``kind``: the
    order the ring is stored in when it keeps its nodes on the model exact,
    ``c["band_edge_idx"]`` (:func:`_ring_model_first`), and their copy next
    to a bf16 / int8 ring, ``band_edge`` ``(nt[, B], c["band_edge_n"])``
    fp32 (see :func:`~sweep.sem.boundary_saving.ring_exact_positions`),
    which the ring's kernels save and load with it. Two empty tensors for an
    fp32 ring or a ring with no node on the model."""
    from . import boundary_saving as bsm        # the module switch, read per call
    idx, n = c.get("band_edge_idx"), int(c.get("band_edge_n", 0))
    if kind == 0 or not bsm._EXACT_EDGE or idx is None or not n:
        return (torch.empty(0, dtype=torch.int64, device=dev),
                torch.empty(0, dtype=torch.float32, device=dev))
    shape = (nt, B, n) if B > 1 else (nt, n)
    return idx, torch.zeros(*shape, dtype=torch.float32, device=dev)


def _ring_model_first(band_idx, model):
    """``(band_edge_idx, n_edge)`` for the node ring ``band_idx`` and the
    ``(n_global,)`` bool model mask ``model``: the order the ring is stored
    in when it keeps the exact copy -- its ``n_edge`` entries on the model
    first, then the rest, each part in band_idx's order -- and their count,
    the nodes :func:`_band_edge` keeps exact. The ring's kernels tell the
    copied entries apart by position; band_idx keeps its own order for every
    other kernel. Empty for a ring with none. torch.nonzero is a host sync:
    memoised consts only."""
    on = model.to(band_idx.device)[band_idx]
    first = torch.nonzero(on).reshape(-1)
    n = int(first.numel())
    if not n:
        return torch.zeros(0, dtype=torch.int64, device=band_idx.device), 0
    rest = torch.nonzero(~on).reshape(-1)
    return band_idx[torch.cat((first, rest))].contiguous(), n


_I32_MAX = 2 ** 31 - 1


def _ibool_i32(mesh, dev):
    """``mesh.ibool`` as int32 for the C kernels, with the range checked.

    The element-local connectivity is read once per element-node by every
    element kernel, so at int64 it is ~10% of the dominant kernel's memory
    traffic -- and that traffic is what limits the backend once the step's
    resident set passes L2. int32 halves it.

    The int32 ceiling this introduces is NOT new: the kernels already index the
    (E, ngll, ...) arrays with ``const int off = e * m + tid``, and E*m counts
    duplicated nodes, so it exceeds n_global (measured 1.56x in 2-D, 1.84x in
    3-D) and therefore overflows FIRST. What was missing is that neither limit
    was checked -- on a large-memory machine the existing int offset would wrap
    silently and produce a wrong gradient with no error. Hence the guard, which
    is worth having independently of the dtype.

    Head-room today: at ~244 B per node of step state, a 48 GB card holds about
    2.0e8 nodes, i.e. E*m ~ 3.1e8 = 14% of int32.
    """
    n_global = int(mesh.n_global)
    n_local = int(mesh.ibool.numel())          # E * ngll^d, the int-addressed one
    if n_global > _I32_MAX or n_local > _I32_MAX:
        raise ValueError(
            f"mesh too large for the 32-bit indexing in the SEM C kernels: "
            f"n_global={n_global:,}, E*ngll^d={n_local:,}, int32 "
            f"max={_I32_MAX:,}. The kernels address the element-local arrays "
            f"with an int offset, so this limit holds whatever dtype ibool has.")
    return mesh.ibool.to(device=dev, dtype=torch.int32).contiguous()


def _elem_thread_slice(t, name, m):
    """The ``m`` quadrature weights the 3-D flat kernels actually read.

    ``sem3d_acoustic_cpml_grads`` / ``_grads_T`` index these arrays with the
    THREAD id rather than the element-node offset, because on the axis-aligned
    Hex8 mesh every element's slice is identical (the Jacobian is a scalar and
    Gx/Gy/Gz are ``(2/d)^2 |J|``). So of an ``(E, m)`` array the kernels read
    ``m`` values and never look at the other ``(E-1)*m`` -- measured **30.8 B
    per global node** across the four of them, 35% of the 3-D consts,
    allocated and never read. Passing the slice hands them the same floats.

    That every element's slice really is identical is a property of the mesh
    builder, not of the kernels, so it is CHECKED here rather than assumed: a
    non-uniform Hex8 would otherwise silently get element 0's weights, which
    is what the kernels have always done. The comparison runs against an
    ``expand`` VIEW, so the check itself allocates nothing.
    """
    v = t.reshape(-1)
    if v.numel() % m:
        raise ValueError(
            f"{name} has {v.numel()} entries, not a multiple of ngll^3 = {m}")
    rows = v.reshape(-1, m)
    head = v[:m]
    if rows.shape[0] > 1 and not torch.equal(rows, head.expand(rows.shape[0], m)):
        raise ValueError(
            f"{name} varies between elements; the 3-D acoustic C-PML kernels "
            "read it per thread and assume every element's slice is identical. "
            "A deformed mesh must take the *_deformed kernels instead.")
    return head.contiguous()


# Which forward method runs an equation, with and without a C-PML, looked up
# by the equation's EXACT class (_C_ROW). Many classes subclass a row -- the
# deformed twins their flat ones, the SH and visco classes the potential and
# elastic ones -- and a subclass's physics is not its parent's in general:
# isinstance sent the ones without a row of their own through their parent's
# kernels without a word (the 2-D visco-acoustic and visco-elastic records
# lost their attenuation). So a class runs on impl='c' only through its own
# row. ``None`` means the pair does not exist yet and the lookup raises. The
# SH form's row is its parent's pair: it is that equation on other numbers
# (_POTENTIAL_2D).
_C_ROUTES = (
    #  equation                with C-PML                      bare
    (AcousticPotentialSEM2D, "_forward_acoustic_cpml",   "_forward_acoustic"),
    (ElasticSHSEM2DDeformed, "_forward_acoustic_cpml",   "_forward_acoustic"),
    (ElasticSEM2DDeformed,   "_forward_elastic_cpml",    "_forward_elastic"),
    (AcousticElasticSEM2D,   "_forward_fluid_solid",     "_forward_fluid_solid"),
    (BiotVSSEM3DDeformed,    "_forward_biot3d",          "_forward_biot3d"),
    (ViscoBiotVSSEM2DDeformed, "_forward_biot2d",        "_forward_biot2d"),
    (BiotAnisoPermSEM2DDeformed, "_forward_biot2d",      "_forward_biot2d"),
    (BiotVSSEM2DDeformed,    "_forward_biot2d",          "_forward_biot2d"),
    (ElasticTTISEM2DDeformed, "_forward_elastic_vs2d",   "_forward_elastic_vs2d"),
    (ElasticVTISEM2DDeformed, "_forward_elastic_vs2d",   "_forward_elastic_vs2d"),
    (ViscoElasticVSSEM2DDeformed, "_forward_elastic_vs2d", "_forward_elastic_vs2d"),
    (ElasticVSSEM2DDeformed, "_forward_elastic_vs2d",    "_forward_elastic_vs2d"),
    (ElasticVTISEM3DDeformed, "_forward_elastic_vs3d",   "_forward_elastic_vs3d"),
    (ElasticTTISEM3DDeformed, "_forward_elastic_vs3d",   "_forward_elastic_vs3d"),
    (ElasticVTISEM3D,        "_forward_elastic_vs3d",    "_forward_elastic_vs3d"),
    (ElasticTTISEM3D,        "_forward_elastic_vs3d",    "_forward_elastic_vs3d"),
    (ViscoElasticVSSEM3DDeformed, "_forward_elastic_vs3d", "_forward_elastic_vs3d"),
    (ViscoElasticVSSEM3D,    "_forward_elastic_vs3d",    "_forward_elastic_vs3d"),
    (ElasticVSSEM3DDeformed, "_forward_elastic_vs3d",    "_forward_elastic_vs3d"),
    (ElasticVSSEM3D,         "_forward_elastic_vs3d",    "_forward_elastic_vs3d"),
    (ElasticSEM3DDeformed,   "_forward_elastic3d_deformed",
                             "_forward_elastic3d_deformed"),
    (ElasticSEM3D,           None,                       "_forward_elastic3d"),
    (AcousticSEM3DDeformed,  "_forward_acoustic3d_cpml",
                             "_forward_acoustic3d_deformed"),
    (AcousticSEM3D,          "_forward_acoustic3d_cpml", "_forward_acoustic3d"),
)
# the forward methods whose loops take a wavelet per source (the src_* table of
# sem2d/sem_types.h and sem3d/sem3d_types.h); the rest (Biot, the 2-D
# velocity-stress forms) take one shared (nt,) wavelet on impl='c'
_SRC_TABLE_ROUTES = ("_forward_acoustic", "_forward_acoustic_cpml", "_forward_elastic",
                     "_forward_elastic_cpml", "_forward_fluid_solid",
                     "_forward_acoustic3d", "_forward_acoustic3d_deformed",
                     "_forward_acoustic3d_cpml", "_forward_elastic3d",
                     "_forward_elastic3d_deformed", "_forward_elastic_vs3d")
# the forward methods whose drivers accumulate the illumination
# (sweep.sem.illumination); the rest refuse PropSEM.compute_illumination
_ILLUM_ROUTES = ("_forward_acoustic_cpml", "_forward_elastic_cpml", "_forward_fluid_solid")

# Equations the CUDA dispatch handles: the table's own keys. PropSEM reads
# THIS to decide whether impl='c' is available. It used to be a second
# hand-written tuple that a test kept in step by regex-scraping the dispatch
# for `isinstance(eq, X)`; there is only one list now, so drift is not a thing
# that can happen rather than a thing that is checked.
C_SUPPORTED = tuple(kind for kind, _, _ in _C_ROUTES)
_C_ROW = {kind: (with_cpml, bare) for kind, with_cpml, bare in _C_ROUTES}


def c_route(equation, cpml: bool):
    """The forward method ``equation`` (a class) takes with / without a C-PML,
    or None when that pair has no kernel or the class has no row of its own
    (a subclass of a row is not run on its parent's kernels)."""
    row = _C_ROW.get(equation)
    if row is None:
        return None
    return row[0] if cpml else row[1]


def _no_c_kernel(equation) -> str:
    """The refusal for a class without a row: names the parent whose kernels
    an isinstance dispatch would have run."""
    parent = next((k for k, _, _ in _C_ROUTES if issubclass(equation, k)), None)
    via = (f" It subclasses {parent.__name__}, but only the exact classes in "
           f"sweep.sem.prop_c.C_SUPPORTED run on impl='c'." if parent is not None else "")
    return f"{equation.__name__} has no impl='c' kernel.{via} Use impl='eager'."


# --------------------------------------------------------------------------- #
# consts: what every family's dict starts from, and the shared gathers
# --------------------------------------------------------------------------- #
# What the C structs read of the two 2-D C-PML profiles, by name. The elastic
# triples flatten to ``<nm>_<j>``; every entry is (E, ngll, ngll) or node
# shaped and is cast whole. The names live in cdrive so the strip builders in
# dd.py and the drivers' fill lists read the same tuple.


def _acoustic_profile(cp, cast=_f32):
    """The six node-shaped acoustic C-PML coefficients, ``cast`` each."""
    return {nm: cast(getattr(cp, nm)) for nm in AC_CPML_FIELDS}


def _element_cpml(eq):
    """``cpml_form="element"`` (AcousticPotentialSEM2D.step_cpml): ``elem_row``
    (E,) int32, each element's row in the band-element memories or -1, and
    ``elem_ab`` (4, nbe, ngll^2) f32, a_x, b_x, a_z, b_z at those rows' GLL
    points. Nothing on the nodal form: the kernels take that branch when
    ``elem_row`` is empty."""
    if getattr(eq, "cpml_form", "nodal") != "element":
        return {}
    dev = torch.device("cuda")
    band = eq.band_elements.to(dev)
    row = torch.full((eq.mesh.n_elements,), -1, dtype=torch.int32, device=dev)
    row[band] = torch.arange(band.numel(), dtype=torch.int32, device=dev)
    m = eq.mesh.ngll * eq.mesh.ngll           # an empty band (no absorbing side) too
    return {"elem_row": row, "elem_ab": _f32(eq._band_ab.reshape(4, band.numel(), m))}


def _elastic_profile(cp, cast=_f32):
    """The flattened ElasticCPMLProfile: ten fields plus six triples as
    ``<nm>_0..2`` (28 keys). One copy of the loop that _elastic_cpml_consts
    and _fluid_solid_consts each carried verbatim."""
    c = {nm: cast(getattr(cp, nm)) for nm in EL_CPML_FIELDS}
    for nm in EL_CPML_TRIPLES:
        triple = getattr(cp, nm)
        for j in range(3):
            c[f"{nm}_{j}"] = cast(triple[j])
    return c


def _dirichlet_idx(geo, dev):
    """``dirichlet_idx`` as int64 on cuda, with the empty fallback the
    kernels need as a real (0,) tensor rather than a None."""
    return (_i64(geo.dirichlet_idx) if geo.dirichlet_idx.numel()
            else torch.zeros(0, dtype=torch.int64, device=dev))


def _bs_flags(memory, store, store_elem):
    """The three boundary-saving flags every ring-capable C driver reads.
    ``store_elem`` is the already-resolved element-ring dtype (callers decide
    whether None means "follow ``store``")."""
    return {"bs": memory == "boundary",
            "bs_kind": _band_store(store)[0],
            "bs_kind_e": _band_store(store_elem)[0]}


def _stack_patterns(c, props, names):
    """A copy of ``c`` whose per-shot pattern keys are ``(B, ng)`` stacks, one
    row per prop. ``B == 1`` keeps a leading length-1 axis, which the C
    drivers read identically to the single-shot layout."""
    c = dict(c)
    ng = c["n_global"]
    dev = props[0].eq.mesh.ibool.device
    pats = [p._build_source_patterns(ng, dev, torch.float32) for p in props]
    for j, nm in enumerate(names):
        c[nm] = torch.stack([_f32(pl[j]) for pl in pats]).contiguous()
    return c


# The structural test runs on the CONTROL NODES and demands EXACTLY zero drift.
# A separable map stores literally the same float down a column, so the drift is
# 0.0 bitwise -- measured on the real propagator meshes at nex 8, 16, 32 and 48,
# spans 1280 to 7680 m. Any tolerance here would be relative to the span, so the
# same real curvature slips under it on a big enough domain (a 0.6 m bend over
# 9 km is 7e-8 of span); exactly-zero has no such scale. A mesh that is columnar
# in intent but carries ULP noise in x simply keeps the full 3x3 path, which is
# the safe direction. inv_J cannot serve at all: its structural zeros are fp32
# round-off from inverting the Jacobian and grow with the domain (2e-6 of the
# matrix at nex=8, 2.5e-5 at nex=48), so a fixed threshold on THEM switches the
# shortcut off silently on a big enough mesh instead.
_NOISE_FACTOR = 100.0     # how far above this mesh's own metric round-off a
                          # "constant" may drift before it counts as graded


def _columnar_metric(mesh, I):
    """The columnar shortcut of ``I = inv_J``, or ``{}`` when the mesh has none.

    ``build_topography_hex27`` maps x(xi), y(eta), z(xi, eta, gamma): the x and
    y control positions each depend on one index alone -- literally the same
    float down a column -- so J is lower triangular, inv_J has four
    identically-zero components (ixy, ixz, iex, iez) and two mesh-wide
    constants (ixx, iey), and
    the deformed kernels can read four (E, m) streams instead of ten -- 1.25x
    of them, measured.

    Derived here and never taken on a caller's word: a mesh built from general
    control nodes fails and keeps the full 3x3 path, which is always correct.
    Replacing the fp32 round-off of a structural zero with the exact zero is a
    small accuracy gain, so the two paths are NOT bitwise.
    """
    c = mesh.control_xyz                        # (E, 3, 3, 3, 3), axes zeta/eta/xi
    if float(c[..., :2].abs().max()) == 0.0:    # a degenerate mesh: say nothing
        return {}
    drift = lambda t, dims: max(float((t.amax(dim=d) - t.amin(dim=d)).abs().max())
                                for d in dims)
    # x must not move along eta or gamma, nor y along xi or gamma -- at all
    if max(drift(c[..., 0], (1, 2)), drift(c[..., 1], (1, 3))) != 0.0:
        return {}
    # The two survivors travel as scalars, so they must be constant across the
    # WHOLE mesh -- a columnar map with graded x spacing is not. For a mesh that
    # passed the test above, inv_J's four zeros are pure round-off, so they
    # measure this mesh's own metric noise and calibrate what "constant" means
    # here; a real grading sits orders above it.
    Ixx, Ixy, Ixz, Iex, Iey, Iez = I[:6]
    scale = max(float(t.abs().max()) for t in I)
    eps = float(torch.finfo(Ixx.dtype).eps)
    noise = max(max(float(t.abs().max()) for t in (Ixy, Ixz, Iex, Iez)) / scale, eps)
    for t in (Ixx, Iey):
        own = float(t.abs().max())
        if own == 0.0 or float(t.max() - t.min()) > _NOISE_FACTOR * noise * own:
            return {}
    return {"columnar": 1, "col_ixx": float(Ixx.mean()),
            "col_iey": float(Iey.mean())}


def metric_consts(eq, reshape):
    """The nine inv_J streams under the names the deformed kernels read, plus
    the columnar shortcut when the mesh has one.

    Both construction sites go through here -- :meth:`_Base.metric3d` for the
    bare deformed entries and :func:`sweep.sem.dd._geom_ac3d` for the C-PML
    ones -- because a site that builds the streams and forgets the shortcut
    loses it in silence: the struct field defaults to the (correct, slower)
    full 3x3 path, so nothing crashes and nothing is wrong. That is exactly
    what happened when only one of the two was taught about it.
    """
    return {**{nm: reshape(v) for nm, v in zip(METRIC_NAMES, eq._I)},
            **_columnar_metric(eq.mesh, eq._I)}



# Every element kernel launches one block per element with one thread per
# element-node, so the element node count IS the block size and CUDA's 1024
# limit is a bound on the order. Without this the launch returns
# cudaErrorInvalidConfiguration, and since the C entries check
# cudaGetLastError only after the whole nt loop (e.g. sem3d/forward.cu:101),
# the user sees a bare "invalid configuration argument" attributed to nothing,
# nt steps after the cause. Measured: n_order=9 runs (m=1000), n_order=10 does
# not (m=1331).
_MAX_BLOCK = 1024


def check_block_size(n_order, ndim):
    """Refuse an order whose element does not fit in one CUDA block.

    Takes the order and the dimension rather than a mesh: this runs at
    construction, and ``PropSEM.mesh`` is lazy on purpose.
    """
    ngll = n_order + 1
    m = ngll ** ndim
    if m > _MAX_BLOCK:
        top = int(round(_MAX_BLOCK ** (1.0 / ndim))) - 1
        raise ValueError(
            f"n_order={n_order} gives {ngll}^{ndim} = {m} nodes per element, "
            f"and impl='c' launches one THREAD per element node, so it cannot "
            f"exceed CUDA's {_MAX_BLOCK} threads per block. Use n_order <= "
            f"{top} in {ndim}-D, or impl='eager'.")


class _ConstsBase:
    """The family-agnostic part of a consts dict, for ONE builder call.

    Everything here is geometry or acquisition. The blocks are built lazily
    on first use, so a builder pays only for what it spreads; a memoised
    builder keeps its dict through ``_memo_consts`` exactly as before, an
    unmemoised one hands fresh tensors per forward exactly as before. The
    object is a local of the builder and holds no reference to the
    propagator, so a propagator is still freed by refcount.
    """

    __slots__ = ("eq", "mesh", "dev", "ng", "E", "m", "tail",
                 "_prop", "_ibool", "_pats", "_pat", "_rec")

    def __init__(self, prop):
        eq = prop.eq
        mesh = eq.mesh
        self.eq, self.mesh = eq, mesh
        self.dev = torch.device("cuda")
        self.ng, self.E = mesh.n_global, mesh.n_elements
        # (E, ngll, ngll) in 2-D, (E, ngll, ngll, ngll) in 3-D: the receiver
        # stamp width and the flat element size follow the connectivity rank
        self.m = mesh.ngll ** (mesh.ibool.dim() - 1)
        self.tail = {"dt": float(prop.dt), "nt": prop.nt, "ngll": mesh.ngll,
                     "n_elements": self.E, "n_global": self.ng,
                     "n_rec": len(prop.receivers)}
        self._prop = prop            # read by the lazy blocks below only
        self._ibool = self._pats = self._rec = None
        self._pat = {}

    # -- every family --------------------------------------------------- #
    @property
    def ibool(self):
        if self._ibool is None:
            self._ibool = _ibool_i32(self.mesh, self.dev)
        return self._ibool

    def ibool_flat(self):
        """The 3-D kernels take ``(E, m)``; a view of the contiguous int32."""
        return self.ibool.reshape(self.E, self.m)

    def D(self, geo):
        return _f32(geo._D)

    def pattern(self, k):
        """Source field ``k`` on cuda fp32 (the patterns are assembled once on
        the MESH device, which may be the host, and cast per field on demand:
        the families read 1, 2 or 3 of them)."""
        t = self._pat.get(k)
        if t is None and getattr(self._prop, "_c_src_table", None) is not None:
            # a wavelet per source: the zeroed buffer the loops write every
            # step's pattern to (sem2d/src_refresh.h); the sum is never read
            t = self._pat[k] = torch.zeros(self.ng, device=self.dev, dtype=torch.float32)
        if t is None:
            if self._pats is None:
                self._pats = self._prop._build_source_patterns(
                    self.ng, self.mesh.ibool.device, torch.float32)
            t = self._pat[k] = _f32(self._pats[k])
        return t

    def rec(self):
        if self._rec is None:
            _, rec_G, rec_W = self._prop._recv_gather(self.m)
            self._rec = {"rec_G": rec_G, "rec_W": rec_W}
        return self._rec

    # -- 2-D families --------------------------------------------------- #
    def geom2d(self, geo):
        """D, w_J, the 1-D GLL weights and the four inverse-Jacobian terms of
        the element geometry ``geo`` (the equation, or the coupled
        equation's acoustic half, which owns the shared mesh geometry)."""
        return {"D": self.D(geo), "wJ": _f32(geo._w_J), "w1d": _f32(self.mesh.w_ref),
                "ixx": _f32(geo._ixx), "ixz": _f32(geo._ixz),
                "iex": _f32(geo._iex), "iez": _f32(geo._iez)}

    def dirichlet(self, geo):
        return _dirichlet_idx(geo, self.dev)

    # -- 3-D families --------------------------------------------------- #
    def flat3(self, t):
        """An (E, ...) per-element-node array as ``(E, m)`` cuda fp32."""
        return _f32(t.reshape(self.E, self.m))

    def ex3(self, t):
        """Like ``flat3`` but an ``(ngll, ngll, ngll)`` array shared by every
        element (the axis-aligned Hex8 quadrature) is broadcast first."""
        E, m = self.E, self.m
        return _f32(t.expand(E, -1, -1, -1).reshape(E, m) if t.dim() == 3
                    else t.reshape(E, m))

    def metric3d(self, E, m):
        """The flattened w_J + 3x3 inverse Jacobian (E, m) of a Hex27 mesh, in
        the ``eq._I`` order the deformed kernels index by, plus the columnar
        shortcut when the mesh has one (see :func:`_columnar_metric`)."""
        r = lambda t: _f32(t.reshape(E, m))
        return {"wJ": r(self.eq._w_J), **metric_consts(self.eq, r)}

    def elastic3d_geom(self):
        """The bare Hex8 elastic quadrature: w3 and |J| per element-node plus
        the six ``4/(d_a d_b)`` stiffness scalings."""
        eq, mesh, E, m = self.eq, self.mesh, self.E, self.m
        ngll = mesh.ngll
        jac = mesh.jacobian_det
        if not torch.is_tensor(jac):                  # uniform axis-aligned |J|
            jac = torch.full((1, 1, 1, 1), float(jac), dtype=torch.float32)
        jac_e = (jac if jac.dim() == 4 and jac.shape[0] == E else
                 jac.expand(E, ngll, ngll, ngll))
        return {"w3": _f32(eq._w3.expand(E, -1, -1, -1).reshape(E, m)),
                "jac": _f32(jac_e.reshape(E, m)),
                "Gxx": float(4.0 / mesh.dx_e ** 2),
                "Gyy": float(4.0 / mesh.dy_e ** 2),
                "Gzz": float(4.0 / mesh.dz_e ** 2),
                "Gxy": float(4.0 / (mesh.dx_e * mesh.dy_e)),
                "Gxz": float(4.0 / (mesh.dx_e * mesh.dz_e)),
                "Gyz": float(4.0 / (mesh.dy_e * mesh.dz_e))}

    def nodal(self, *ts):
        """``(len(ts), n_global)``: element-layout ``(E, m)`` arrays read at one
        element copy of each node (the lowest flat index) -- for coefficients that
        depend on the node only."""
        idx = self.ibool_flat().reshape(-1).long()
        n = idx.numel()
        first = torch.full((int(idx.max()) + 1,), n, dtype=torch.long, device=idx.device)
        first = first.scatter_reduce(0, idx, torch.arange(n, device=idx.device), reduce="amin")
        return torch.stack([t.reshape(-1)[first] for t in ts]).contiguous()

    def vs3d_geom(self):
        """The velocity-stress Hex8 quadrature: the three half-cell weight
        arrays and the ``1/(2h)`` scalars."""
        eq = self.eq
        return {"wHx": self.ex3(eq._wHx), "wHy": self.ex3(eq._wHy),
                "wHz": self.ex3(eq._wHz),
                "ihx": float(eq._inv_half_dx), "ihy": float(eq._inv_half_dy),
                "ihz": float(eq._inv_half_dz)}



# The impl='c' forward paths that consume memory='boundary' (see
# _SEMCudaPropagator._assert_memory_supported); the 2-D ones only with their C-PML.
_BS_ANY_CPML = (AcousticSEM3D, AcousticSEM3DDeformed)
_BS_NEEDS_CPML = (*_POTENTIAL_2D, ElasticSEM2DDeformed, AcousticElasticSEM2D)


# The forward methods whose drivers checkpoint in chunks (sweep.sem.drivers.vs_chunks),
# and PropSEM's default chunk for them on impl='c': near the memory optimum
# sqrt(2 nt) steps for nt from 500 to 8000 (within 1.25x of it), as the save-all
# histories per step are about half the state.
_CKPT_ROUTES = ("_forward_elastic_vs3d", "_forward_elastic_vs2d", "_forward_biot2d",
                "_forward_biot3d")
C_CHECKPOINT_CHUNK = 64


# The 2-D Biot kernels hold each node's flux copies in a fixed array
# (BIOT2D_KMAX, sem2d/biot2d_kernels.cuh): the four elements around a node of
# a structured quad mesh. A doubling brick's corners are in six.
BIOT2D_MAX_COPIES = 4
_BIOT2D = (BiotVSSEM2DDeformed, BiotAnisoPermSEM2DDeformed, ViscoBiotVSSEM2DDeformed)


# The 3-D classes whose kernels are checked against eager on doubled Hex27 meshes
# (test_sem_doubling3d); the rest fall back to eager there. The acoustic class only
# without a C-PML: with one, its impl='c' route is the DD strip driver, which cuts the
# mesh into columns of elements. The 3-D Biot kernels group each node's flux copies
# by their count, four groups (1, 2, 4, 8, a structured mesh); a doubled mesh has
# seven (a node is in up to twelve elements).
_DOUBLING_3D = (ElasticVSSEM3DDeformed, ElasticVTISEM3DDeformed, ElasticTTISEM3DDeformed,
                ViscoElasticVSSEM3DDeformed, ElasticSEM3DDeformed, AcousticSEM3DDeformed)


def c_doubling_supported(equation, has_cpml: bool = True) -> bool:
    """Do the CUDA kernels run ``equation`` (a class) on a mesh with doubling bricks,
    with or without a C-PML?"""
    from .fields import mesh_kind
    if mesh_kind(equation) == "hex27":
        if issubclass(equation, AcousticSEM3DDeformed) and has_cpml:
            return False
        return equation in _DOUBLING_3D
    return not issubclass(equation, _BIOT2D)


def c_doubling_refusal(equation) -> str:
    """Why impl='c' does not run ``equation`` on doubling layers."""
    from .fields import mesh_kind
    if mesh_kind(equation) == "hex27":
        if issubclass(equation, AcousticSEM3DDeformed):
            why = ("with a C-PML its kernels run on the DD strip driver, which cuts the "
                   "mesh into columns of elements, and a doubled mesh has none (without "
                   "one, abcn=0, they run)")
        elif issubclass(equation, BiotVSSEM3DDeformed):
            why = ("the 3-D Biot kernels take a node's flux copies in four groups by "
                   "their count (1, 2, 4, 8, a structured mesh), and on a doubled mesh a "
                   "node is in up to twelve elements")
        else:
            why = "its impl='c' route is not checked on 3-D doubling layers yet"
    else:
        why = (f"a brick's corners are in six elements, the 2-D Biot kernels take "
               f"{BIOT2D_MAX_COPIES}")
    return (f"impl='c' has no kernels for {equation.__name__} on doubling layers: {why}. "
            f"Use impl='eager', or impl=None, which runs it there.")


def c_checkpoint_supported(equation) -> bool:
    """Do the CUDA kernels run ``memory=Ckpt(chunks=...)`` for ``equation`` (a class)?"""
    return any(c_route(equation, cp) in _CKPT_ROUTES for cp in (False, True))


def c_boundary_saving_supported(equation, has_cpml) -> bool:
    """Do the CUDA kernels run boundary saving for ``equation`` (a class)?
    The exact classes only, as in the dispatch."""
    return (equation in _BS_ANY_CPML
            or (equation in _BS_NEEDS_CPML and has_cpml))

class SEMCudaPropagator(SEMPropagator):
    """``impl='c'`` propagator (acoustic-potential + elastic; forward + adjoint)."""

    # the call's sweep.sem.illumination.Illumination, set by PropSEM; None = off
    illumination = None

    def _recv_gather(self, m):
        """``(nrec, rec_G, rec_W)`` with the zero-receiver fallback.

        This exact block existed 8 times (verified byte-identical up to the
        2-D/3-D ``m``); the gather itself is pure geometry shared by every
        consts builder.
        """
        mesh = self.eq.mesh
        nrec = len(self.receivers)
        if nrec > 0:
            G, W = receiver_gather(mesh, self.receivers)
            rec_G, rec_W = _i64(G), _f32(W)
        else:
            rec_G = torch.zeros((0, m), dtype=torch.int64, device="cuda")
            rec_W = torch.zeros((0, m), dtype=torch.float32, device="cuda")
        return nrec, rec_G, rec_W

    def _base(self):
        """The family-agnostic consts pieces for ONE builder call."""
        return _ConstsBase(self)

    # -- 2-D acoustic-potential ----------------------------------------- #
    @_memo_consts
    def _consts(self):
        """Bare acoustic-potential: geometry + dirichlet + one source field."""
        b, eq = self._base(), self.eq
        return {
            "ibool": b.ibool, **b.geom2d(eq),
            "mask_e": _f32(eq._mask_e.reshape(-1)),
            "dirichlet_idx": b.dirichlet(eq),
            "src_pattern": b.pattern(0),
            **b.rec(), **b.tail,
        }

    def forward(self, source_wavelet: torch.Tensor, memory=None,
                bs_store_dtype=None, bs_store_dtype_elem=None, ckpt_chunk=None,
                **kwargs):
        """Seismogram ``(nt, nrec, ncomp)`` -- the same contract as the eager
        :meth:`SEMPropagator.forward`. The private ``_forward_*`` dispatch
        targets below return one tensor per receiver-capable field, in
        ``field_specs`` order; ``receiver_type`` then selects and orders the
        output components."""
        for k in ("record_field_every", "snapshot_times"):
            if kwargs.get(k) is not None:
                raise NotImplementedError(
                    f"{k}: the CUDA kernels run the whole time loop in one "
                    f"call and keep no intermediate state; use the eager "
                    f"SEMPropagator for snapshots.")
        return self._assemble(self._forward_components(
            source_wavelet, memory=memory, bs_store_dtype=bs_store_dtype,
            bs_store_dtype_elem=bs_store_dtype_elem, ckpt_chunk=ckpt_chunk))

    def _assemble(self, comps):
        recv = [sp.name for sp in self.eq.field_specs if sp.supports_receiver]
        at = {nm: i for i, nm in enumerate(recv)}
        rtype = self.receiver_type or recv
        return torch.stack([comps[at[nm]] for nm in rtype], -1).transpose(0, 1)

    # Which impl='c' forward paths actually consume ``memory='boundary'``.
    # Derived from which methods wire c["bs"]: _forward_acoustic_cpml,
    # _forward_elastic_cpml, _forward_acoustic3d{,_cpml} and
    # _forward_acoustic3d_deformed{,_cpml} -- six of the twelve. The others run
    # the full tape regardless, and asking for boundary saving on them used to
    # be silently ignored, so a caller believed they were saving memory and
    # reconstructing the wavefield when they were not.
    #
    # Note the 2-D pair is CPML-ONLY: the bare AcousticPotentialSEM2D path is
    # inlined in _forward_components and never sets the flag.
    _BS_ANY_CPML = _BS_ANY_CPML
    _BS_NEEDS_CPML = _BS_NEEDS_CPML

    def _assert_memory_supported(self, memory):
        if memory != "boundary":
            return
        eq = self.eq
        has_cpml = getattr(eq, "cpml", None) is not None
        if c_boundary_saving_supported(type(eq), has_cpml):
            return
        why = ("without a C-PML (the bare path never wires the flag)"
               if type(eq) in self._BS_NEEDS_CPML else "at all")
        raise NotImplementedError(
            f"memory='boundary' is not implemented for {type(eq).__name__} on "
            f"impl='c' {why}. It used to be accepted and ignored, which looked "
            f"like it worked. Use impl='eager' (it saves the boundary for every "
            f"equation but the dissipative ones) or memory=None.")

    def _forward_acoustic(self, wav):
        """Bare 2-D acoustic potential: no C-PML, so no memory fields."""
        eq, dev = self.eq, torch.device("cuda")
        seis = apply_recorded(
                              _SEMAcousticC, eq._inv_M.to(device=dev, dtype=torch.float32),
                              eq._inv_rho.to(device=dev, dtype=torch.float32),
                              wav, self._with_source_table(self._consts()))
        return (seis,)

    def _check_forward(self, source_wavelet, memory, bs_store_dtype,
                       bs_store_dtype_elem):
        """Record the run's memory knobs on ``self`` (the forward methods read
        them through ``_stamp_bs``) and refuse what this backend cannot do.
        Returns the wavelet as cuda fp32."""
        self._assert_memory_supported(memory)
        self._c_memory = memory
        self._c_bs_store = bs_store_dtype
        # element rings may be stored coarser than the node rings: see
        # "Ring precision" in docs/user-guide/sem-memory.md (measurements in
        # sem-validation.md) for why that is the useful split. None -> follow
        # bs_store_dtype.
        self._c_bs_store_elem = (bs_store_dtype if bs_store_dtype_elem is None
                                 else bs_store_dtype_elem)
        _refuse_node_ring_elem_store(self.eq, bs_store_dtype_elem)
        self._c_src_table = None
        nsrc = len(self.sources)
        per_source = (source_wavelet.dim() == 2
                      and tuple(source_wavelet.shape) == (nsrc, self.nt))
        if not per_source and (source_wavelet.dim() != 1
                               or source_wavelet.shape[0] != self.nt):
            raise ValueError(f"needs a shared (nt={self.nt},) wavelet or one per "
                             f"source ({nsrc}, {self.nt}); got "
                             f"{tuple(source_wavelet.shape)}")
        if not torch.cuda.is_available():
            raise RuntimeError("SEM impl='c' requires CUDA.")
        if per_source:
            self._c_src_table = self._source_table(source_wavelet)
            # the loops rewrite the patterns with each step's superposition
            # and read them against a ones wavelet (sem_types.h)
            return torch.ones(self.nt, device=torch.device("cuda"),
                              dtype=torch.float32)
        return source_wavelet.to(device=torch.device("cuda"), dtype=torch.float32)

    def _source_table(self, wavelet):
        """The per-source table of ``sem_types.h`` (``src_dst`` ... ``src_wav``)
        for a ``(nsrc, nt)`` wavelet: every non-zero stamp weight of every
        source and source field (the same stamps as the eager path's
        :meth:`_build_per_source_patterns`, which the shared pattern sums),
        grouped by the node it loads, in source order within a node."""
        route = self._route_name()
        if route not in _SRC_TABLE_ROUTES:
            raise NotImplementedError(
                f"a wavelet per source ({tuple(wavelet.shape)}) on impl='c' runs "
                f"on the 2-D acoustic-potential (and SH), elastic and fluid-solid "
                f"kernels and the 3-D acoustic, elastic and velocity-stress ones; "
                f"{type(self.eq).__name__} takes one shared (nt,) wavelet there. "
                f"Use impl='eager'.")
        if wavelet.requires_grad:
            raise NotImplementedError(
                "impl='c' does not return the gradient of a wavelet per source "
                "(the model gradients it does); detach the wavelet or use "
                "impl='eager'.")
        cache = self._src_cache
        key = self._source_fingerprint() if cache is not None else None
        ent = cache.get("table") if cache is not None else None
        if ent is None or ent[0] != key:
            ent = (key, self._source_index_table())
            if cache is not None:
                cache["table"] = ent                  # the latest sources only
        return {**ent[1], **src_wavelets(wavelet)}

    def _source_index_table(self):
        """The wavelet-free part of :meth:`_source_table`, on cuda."""
        G, Ws = self._build_per_source_patterns(torch.device("cpu"), torch.float32)
        P, m = G.shape
        nf, ng = len(Ws), self.eq.mesh.n_global
        node = G.reshape(-1).repeat(nf)
        field = torch.arange(nf).repeat_interleave(P * m)
        k = torch.arange(P).repeat_interleave(m).repeat(nf)
        w = torch.cat([W.reshape(-1) for W in Ws])
        return source_csr(field * ng + node, w, k, torch.device("cuda"))

    def _route_name(self):
        """The forward method this propagator's equation runs (``_C_ROUTES``)."""
        row = _C_ROW.get(type(self.eq))
        if row is None:
            return None
        return row[0] if getattr(self.eq, "cpml", None) is not None else row[1]

    def _with_source_table(self, c):
        """``c`` itself on a shared wavelet. With a wavelet per source: a copy
        with the table. Its source patterns are already buffers of their own
        that the loops rewrite every step (:meth:`_ConstsBase.pattern`)."""
        t = getattr(self, "_c_src_table", None)
        return c if t is None else {**c, **t}

    def _forward_components(self, source_wavelet: torch.Tensor, memory=None,
                            bs_store_dtype=None, bs_store_dtype_elem=None,
                            ckpt_chunk=None, **kwargs):
        """One shot through the family's forward method -- the (C-PML, bare)
        pair of the ``_C_ROUTES`` row of the equation's EXACT class. A class
        without a row of its own is refused before anything runs, even when it
        subclasses a row: its physics is not its parent's in general (the
        visco classes would lose their attenuation there)."""
        row = _C_ROW.get(type(self.eq))
        if row is None:
            raise NotImplementedError(_no_c_kernel(type(self.eq)))
        wav = self._check_forward(source_wavelet, memory, bs_store_dtype,
                                  bs_store_dtype_elem)
        cpml = getattr(self.eq, "cpml", None)
        name = row[0] if cpml is not None else row[1]
        if name is None:
            raise NotImplementedError(
                f"{type(self.eq).__name__} "
                f"{'with' if cpml is not None else 'without'} a C-PML "
                f"has no impl='c' kernel; use impl='eager'.")
        if ckpt_chunk is not None and name not in _CKPT_ROUTES:
            raise NotImplementedError(
                f"ckpt_chunk: {type(self.eq).__name__} keeps the whole history "
                "on impl='c' (only the velocity-stress classes checkpoint).")
        # the chunk the velocity-stress drivers checkpoint in (None: save-all)
        self._c_ckpt = None if ckpt_chunk is None else int(ckpt_chunk)
        if self.illumination is not None and name not in _ILLUM_ROUTES:
            raise NotImplementedError(
                f"compute_illumination is not wired on impl='c' for "
                f"{type(self.eq).__name__} "
                f"{'with' if cpml is not None else 'without'} a C-PML; "
                "use impl='eager'.")
        return getattr(self, name)(wav)

    @_memo_consts
    def _cpml_consts(self):
        """Acoustic-potential C-PML: the bare consts + the geometric inverse
        mass, the node profile and the boundary-saving band index (the chi
        ring's: the C-PML memories are not ringed)."""
        b, eq = self._base(), self.eq
        cp = eq.cpml
        from .boundary_saving import cpml_node_masks, model_nodes
        # torch.nonzero -> host sync; memoised so a graph capture never sees it
        band_idx = _i64(cpml_node_masks(eq)[1])
        band_edge_idx, band_edge_n = _ring_model_first(band_idx, model_nodes(eq))
        return {
            "band_idx": band_idx,
            "band_edge_idx": band_edge_idx,
            "band_edge_n": band_edge_n,
            "ibool": b.ibool, **b.geom2d(eq),
            "mask_e": _f32(eq._mask_e.reshape(-1)),
            "inv_Mg": _f32(eq._inv_M_geo),
            **_acoustic_profile(cp),
            "src_pattern": b.pattern(0),
            **b.rec(),
            "dirichlet_idx": b.dirichlet(eq),
            **_element_cpml(eq),
            **b.tail,
        }

    def _stamp_bs(self, c):
        """Stamp the three boundary-saving flags onto a consts dict.

        Seven forward paths need them and six carried a verbatim copy of this
        block; the seventh -- fluid-solid -- set only ``bs`` and dropped both
        precision flags, so `_SEMFluidSolidC.forward`'s
        ``int(c.get("bs_kind", 0))`` silently fell back to fp32 rings and
        ``bs_store_dtype`` delivered none of its documented 2x/4x on the one
        path where the ELEMENT rings dominate. Measured, by injecting the
        dropped flag: fluid-solid boundary-saved peak 432.8 MB -> 243.9 (bf16)
        / 151.6 (int8), i.e. the rings are ~87% of that peak.

        ``_c_bs_store_elem`` is already resolved at the entry point (it is
        ``bs_store_dtype`` when the caller left the element knob unset), so
        the getattr defaults here only cover a call that precedes it.
        """
        store = getattr(self, "_c_bs_store", None)
        c.update(_bs_flags(getattr(self, "_c_memory", None), store,
                           getattr(self, "_c_bs_store_elem", store)))
        return c

    def _forward_acoustic_cpml(self, wav):
        """Acoustic-potential C-PML forward + adjoint (P3a/P3b) via autograd
        Function. ``memory='boundary'`` switches the save-all histories to the
        CPML-band ring (exact reconstruction; gradient identical)."""
        eq = self.eq
        c = dict(self._stamp_bs(self._cpml_consts()), illum=self.illumination)
        c = self._with_source_table(c)
        inv_rho = eq._inv_rho.to("cuda", torch.float32)
        inv_M = eq._inv_M.to("cuda", torch.float32)
        kappa = eq.kappa_node.to("cuda", torch.float32)
        seis = apply_recorded(_SEMAcousticCpmlC, inv_rho, inv_M, kappa, wav, c)
        return (seis,)

    # -- 2-D elastic ----------------------------------------------------- #
    @_memo_consts
    def _elastic_consts(self):
        """Bare elastic: geometry + the two displacement source fields."""
        b, eq = self._base(), self.eq
        return {
            "ibool": b.ibool, **b.geom2d(eq),
            "mask_e": _f32(eq._mask_e.reshape(-1)),
            "pat_x": b.pattern(0), "pat_z": b.pattern(1),
            **b.rec(), **b.tail,
        }

    def _forward_elastic(self, wav):
        eq = self.eq
        c = self._with_source_table(self._elastic_consts())
        lam = eq._lam.to("cuda", torch.float32)
        mu = eq._mu.to("cuda", torch.float32)
        lam2mu = eq._lam2mu.to("cuda", torch.float32)
        inv_M = eq._inv_M.to("cuda", torch.float32)
        seis_x, seis_z = apply_recorded(_SEMElasticC, lam, mu, lam2mu, inv_M, wav, c)
        return (seis_x, seis_z)

    @_memo_consts
    def _elastic_cpml_consts(self):
        """Elastic consts + the flattened ElasticCPMLProfile (P3e), the
        rigid-wall pin and the boundary-saving bands. Extends the memoised
        ``_elastic_consts`` copy, so the two caches share their tensors."""
        eq = self.eq
        cp = eq.cpml
        dev = torch.device("cuda")
        outer_edge_idx = _i64(cp.outer_edge_idx)
        # the same rigid-wall nodes as a 0/1 mask, so the backward can apply the
        # pin inside a fused per-node kernel instead of a separate scatter launch
        pin = torch.ones(eq.mesh.n_global, dtype=torch.float32, device=dev)
        if outer_edge_idx.numel():
            pin[outer_edge_idx] = 0.0
        from .boundary_saving import (cpml_band_element_mask, cpml_ring_elements,
                                      cpml_node_masks)
        return {
            **self._elastic_consts(),
            **_elastic_profile(cp),
            "outer_edge_idx": outer_edge_idx, "pin_mask": pin,
            "band_node_idx": _i64(cpml_node_masks(eq)[1]),   # host sync: memoised
            # the element ring: the band, or under 'rim' its first layer
            "band_elem_idx": _i64(cpml_ring_elements(eq)),
            # (E,) int32: does this element touch the C-PML band? The element
            # kernels launch one block per element, so an interior block can
            # take a fast path with no divergence at all -- outside the band
            # every C-PML coefficient is exactly 0 (and the stretch exactly 1),
            # measured, so the terms it skips are exact zeros.
            "elem_band": cpml_band_element_mask(eq).to(dev, torch.int32),
        }

    def _forward_elastic_cpml(self, wav):
        eq = self.eq
        c = dict(self._stamp_bs(self._elastic_cpml_consts()), illum=self.illumination)
        c = self._with_source_table(c)
        lam = eq._lam.to("cuda", torch.float32)
        mu = eq._mu.to("cuda", torch.float32)
        lam2mu = eq._lam2mu.to("cuda", torch.float32)
        inv_M = eq._inv_M.to("cuda", torch.float32)
        w_rho_J = eq._w_rho_J.to("cuda", torch.float32)
        seis_x, seis_z = apply_recorded(
            _SEMElasticCpmlC, lam, mu, lam2mu, inv_M, w_rho_J, wav, c)
        return (seis_x, seis_z)

    # -- 3-D acoustic ---------------------------------------------------- #
    @_memo_consts
    def _acoustic3d_consts(self):
        """3-D constants: flat ibool/rec (m = ngll^3), no metric tensors."""
        b, eq = self._base(), self.eq
        return {
            "ibool": b.ibool_flat(), "D": b.D(eq),
            "dirichlet_idx": b.dirichlet(eq),
            "src_pattern": b.pattern(0),
            **b.rec(), **b.tail,
        }

    def _forward_acoustic3d(self, wav):
        """Flat Hex8 without a C-PML: the c²-free axis weights are geometry
        (consts); c² enters per node."""
        eq = self.eq
        c = self._stamp_bs(self._acoustic3d_consts())
        c = self._with_source_table(c)
        E, m = c["n_elements"], c["ngll"] ** 3
        f32 = lambda x: x.to("cuda", torch.float32).reshape(E, m).contiguous()
        c.update(w_jx=f32(eq._w_jx_noc2), w_jy=f32(eq._w_jy_noc2),
                 w_jz=f32(eq._w_jz_noc2))
        return (self._acoustic3d_bare(c, wav),)

    def _forward_acoustic3d_deformed(self, wav):
        """Hex27 topography without a C-PML: w_J + the 3x3 inv_J."""
        c = self._stamp_bs(self._acoustic3d_consts())
        c = self._with_source_table(c)
        c.update(self._base().metric3d(c["n_elements"], c["ngll"] ** 3),
                 deformed=1)
        return (self._acoustic3d_bare(c, wav),)

    def _acoustic3d_bare(self, c, wav):
        eq = self.eq
        return apply_recorded(
            _SEMAcoustic3DC, eq.vp_squared_node.to("cuda", torch.float32),
            eq._inv_M.to("cuda", torch.float32), wav, c)

    def _forward_acoustic3d_cpml(self, wav):
        """Both 3-D acoustic C-PML families (flat and topography) run on the
        strip driver of :mod:`sweep.sem.dd` with one strip -- the same route
        :class:`PropSEM` takes. The source is this propagator's summed pattern
        (kinds and payloads applied), the receivers its point stamps."""
        from .dd import SEMModelParallel, _Stamps
        eq = self.eq
        dd = getattr(self, "_dd1", None)
        if dd is None:
            dd = self._dd1 = SEMModelParallel.for_equation(eq, self.dt, self.nt)
        rec = _Stamps.of(self.receivers, torch.device("cuda"))
        t = getattr(self, "_c_src_table", None)
        # a wavelet per source: ``dd`` makes the zeroed pattern its loop
        # rewrites from the table every step, against the ones ``wav``
        pats = () if t is not None else (_f32(self._build_source_patterns(
            eq.mesh.n_global, eq.mesh.ibool.device, torch.float32)[0]),)
        out = dd.run(eq, wav, pats, rec, memory=self._c_memory,
                     bs_store_dtype=self._c_bs_store,
                     source_table=t)                           # (nt, nrec)
        return (out.transpose(0, 1).contiguous(),)

    # -- 3-D elastic ----------------------------------------------------- #
    def _elastic3d_consts(self):
        """Bare Hex8 elastic: w3 / |J| / G** drive the stiffness. Not memoised
        (it never was)."""
        b, eq = self._base(), self.eq
        return {
            "ibool": b.ibool_flat(), "D": b.D(eq),
            **b.elastic3d_geom(),
            "pat_x": b.pattern(0), "pat_y": b.pattern(1), "pat_z": b.pattern(2),
            **b.rec(), **b.tail,
        }

    def _elastic3d_deformed_consts(self):
        """Hex27 topography elastic (ElasticSEM3DDeformed): the full per-node
        metric drives the deformed stiffness/imaging; w3 / jac / G** are
        placeholders the deformed kernels never read (w3 and jac alias wJ)."""
        b, eq = self._base(), self.eq
        metric = b.metric3d(b.E, b.m)
        return {
            "ibool": b.ibool_flat(), "D": b.D(eq),
            "w3": metric["wJ"], "jac": metric["wJ"],
            "pat_x": b.pattern(0), "pat_y": b.pattern(1), "pat_z": b.pattern(2),
            **b.rec(),
            "Gxx": 0.0, "Gyy": 0.0, "Gzz": 0.0, "Gxy": 0.0, "Gxz": 0.0, "Gyz": 0.0,
            "deformed": 1, **metric,
            **b.tail,
        }

    def _forward_elastic3d(self, wav):
        return self._run_elastic3d(self._elastic3d_consts(), wav)

    def _forward_elastic3d_deformed(self, wav):
        return self._run_elastic3d(self._elastic3d_deformed_consts(), wav)

    def _run_elastic3d(self, c, wav):
        eq = self.eq
        c = self._with_source_table(c)
        E, m = c["n_elements"], c["ngll"] ** 3
        t = lambda x: x.to("cuda", torch.float32).reshape(E, m)
        sx, sy, sz = apply_recorded(
            _SEMElastic3DC, t(eq._lam), t(eq._mu), t(eq._lam2mu),
            eq._inv_M.to("cuda", torch.float32), wav, c)
        return (sx, sy, sz)

    def _elastic_vs3d_consts(self):
        """Velocity-stress elastic, with the per-axis C-PML coefficients
        (broadcast to (E, m) like the quadrature) when the equation has one;
        ``has_cpml`` tells the driver whether to fill or hand empties. On a
        Hex27 mesh (ElasticVSSEM3DDeformed) the full per-node metric drives the
        *_deformed kernels and wH* / ih* are placeholders they never read."""
        b, eq = self._base(), self.eq
        if isinstance(eq, ElasticVSSEM3DDeformed):
            E, m = b.E, b.m
            wJ = _f32(eq._w_jac.reshape(E, m))
            J = eq._inv_J                       # (..., a, j) = d xi_a / d x_j
            geom = {"wHx": wJ, "wHy": wJ, "wHz": wJ,
                    "ihx": 1.0, "ihy": 1.0, "ihz": 1.0, "deformed": 1, "wJ": wJ,
                    **{nm: _f32(J[..., k // 3, k % 3].reshape(E, m))
                       for k, nm in enumerate(METRIC_NAMES)}}
        else:
            geom = b.vs3d_geom()
        c = {
            "ibool": b.ibool_flat(), "D": b.D(eq),
            **geom,
            "pat_x": b.pattern(0), "pat_y": b.pattern(1), "pat_z": b.pattern(2),
            **b.rec(),
            "has_cpml": eq.cpml is not None,
            **b.tail,
        }
        if eq.cpml is not None:     # the driver's own fill list, so they cannot drift
            c.update({nm: b.ex3(getattr(eq.cpml, nm)) for nm in _VS3D_CPML})
            # per node too: the divergence memories are nodal
            c["a_n"] = b.nodal(*(c[nm] for nm in _VS3D_CPML))
        return c

    def _forward_elastic_vs3d(self, wav):
        """The isotropic Lame set, for the VTI / TTI classes their nine / 21
        Voigt stiffnesses (``aniso`` in the kernels), for the visco-elastic
        classes the unrelaxed Lame set plus the GSLS memories (``nsls``) --
        flat or Hex27 alike."""
        eq = self.eq
        c = self._with_source_table(self._elastic_vs3d_consts())
        c["ckpt"] = getattr(self, "_c_ckpt", None)
        E, m = c["n_elements"], c["ngll"] ** 3
        t = lambda x: x.to("cuda", torch.float32).reshape(E, m)
        inv_M = eq._inv_M.to("cuda", torch.float32)
        if isinstance(eq, ElasticTTISEM3D):
            names = _VTI if isinstance(eq, ElasticVTISEM3D) else _CIJ
            cij = torch.stack([t(getattr(eq, a)) for a in names])
            return tuple(apply_recorded(_SEMElasticVS3DAnisoC, cij, inv_M, wav, c))
        if isinstance(eq, ViscoElasticVSSEM3D):
            a_l, c_l = gsls_weights(eq._tau_sigma, self.dt)
            c["gsls_w"] = torch.tensor(list(a_l) + list(c_l), dtype=torch.float32,
                                       device="cuda")
            ptau = torch.stack([t(x) for x in eq._p_tau])
            mtau = torch.stack([t(x) for x in eq._m_tau])
            return tuple(apply_recorded(
                _SEMViscoElasticVS3DC, t(eq._lam), t(eq._mu), t(eq._lam2mu),
                ptau, mtau, inv_M, wav, c))
        sx, sy, sz = apply_recorded(
            _SEMElasticVS3DC, t(eq._lam), t(eq._mu), t(eq._lam2mu), inv_M, wav, c)
        return (sx, sy, sz)

    # -- 2-D velocity-stress -------------------------------------------- #
    def _elastic_vs2d_consts(self):
        """The 2-D velocity-stress family on Quad9: the per-node metric, and with
        a C-PML its per-axis coefficients element-local and per node (the
        divergence memories are nodal). The strong free surface
        (``free_top=True``, which PropSEM never sets) has no kernel."""
        b, eq = self._base(), self.eq
        if getattr(eq, "free_top", False):
            raise NotImplementedError(
                f"{type(eq).__name__}(free_top=True): the strong free-surface "
                "projection has no impl='c' kernel; use impl='eager', or the natural "
                "free surface (free_top=False, PropSEM's).")
        E, m = b.E, b.m
        f = lambda t: _f32(t.reshape(E, m))
        c = {
            "ibool": b.ibool_flat(), "D": b.D(eq), "wJ": f(eq._w_J),
            "ixx": f(eq._ixx), "ixz": f(eq._ixz), "iex": f(eq._iex), "iez": f(eq._iez),
            "pat_x": b.pattern(0), "pat_z": b.pattern(1),
            **b.rec(),
            "has_cpml": eq.cpml is not None,
            **b.tail,
        }
        if eq.cpml is not None:
            names = ("a_x", "b_x", "a_z", "b_z")
            c.update({nm: f(getattr(eq.cpml, nm)) for nm in names})
            c["a_n"] = b.nodal(*(c[nm] for nm in names))
        return c

    def _forward_elastic_vs2d(self, wav):
        """ElasticVSSEM2DDeformed: the Lame set; the VTI / TTI classes: their four
        / six stiffnesses; the visco-elastic class: the unrelaxed Lame set and the
        GSLS memories."""
        eq = self.eq
        c = self._elastic_vs2d_consts()
        c["ckpt"] = getattr(self, "_c_ckpt", None)
        E, m = c["n_elements"], c["ngll"] ** 2
        t = lambda x: x.to("cuda", torch.float32).reshape(E, m)
        inv_M = eq._inv_M.to("cuda", torch.float32)
        if isinstance(eq, ElasticVTISEM2DDeformed):       # VTI, TTI
            c["mode"] = "aniso"
            mats = (torch.stack([t(getattr(eq, a)) for a in type(eq).bs_model_attrs]),)
        elif isinstance(eq, ViscoElasticVSSEM2DDeformed):
            a_l, c_l = gsls_weights(eq._tau_sigma, self.dt)
            c["mode"] = "visco"
            c["gsls_w"] = torch.tensor(list(a_l) + list(c_l), dtype=torch.float32,
                                       device="cuda")
            mats = (t(eq._lam), t(eq._mu), t(eq._lam2mu),
                    torch.stack([t(x) for x in eq._p_tau]),
                    torch.stack([t(x) for x in eq._m_tau]))
        else:
            c["mode"] = "iso"
            mats = (t(eq._lam), t(eq._mu), t(eq._lam2mu))
        sx, sz = apply_recorded(_SEMElasticVS2DC, inv_M, wav, c, *mats)
        return (sx, sz)

    # -- 2-D Biot -------------------------------------------------------- #
    def _biot2d_consts(self):
        """BiotVSSEM2DDeformed / BiotAnisoPermSEM2DDeformed / ViscoBiotVSSEM2DDeformed:
        the Quad9 metric, the media (the flux mask, the open-pore pin), the flux
        copies' slots, the fluid-solid interface, both receiver gathers (nodal
        fields and element fields), the five source fields, the C-PML, the GSLS
        frame's weights and the step's flags."""
        import math
        from .propagator import receiver_gather
        b, eq = self._base(), self.eq
        if type(eq) not in (BiotVSSEM2DDeformed, BiotAnisoPermSEM2DDeformed,
                            ViscoBiotVSSEM2DDeformed):
            raise NotImplementedError(
                f"{type(eq).__name__} has no impl='c' kernel (the 2-D Biot kernels serve "
                "BiotVSSEM2DDeformed, BiotAnisoPermSEM2DDeformed and "
                "ViscoBiotVSSEM2DDeformed); use impl='eager'.")
        if eq.source_mode not in ("load", "velocity"):
            raise ValueError(f"source_mode must be 'load' or 'velocity', got {eq.source_mode!r}")
        E, m, ng, dev = b.E, b.m, b.ng, torch.device("cuda")
        f = lambda t: _f32(t.reshape(E, m))
        kmax = int(eq._kmax)
        if kmax > BIOT2D_MAX_COPIES:
            raise NotImplementedError(
                f"a node of this mesh is in {kmax} elements (a doubling brick); the 2-D Biot "
                f"CUDA kernels take at most {BIOT2D_MAX_COPIES}, as on a structured mesh. "
                "Use impl='eager'.")
        slot_elem = torch.full((ng * kmax,), -1, dtype=torch.int32, device=dev)
        slot_elem[eq._slot_idx.to(dev)] = torch.arange(E * m, dtype=torch.int32, device=dev)
        pin = torch.ones(ng, dtype=torch.float32, device=dev)
        if eq.dirichlet_idx.numel():
            pin[eq.dirichlet_idx.to(dev)] = 0.0
        ifc = eq.ifc
        e64, e32 = (torch.zeros(0, dtype=t, device=dev) for t in (torch.int64, torch.float32))
        if ifc.n_face:
            ifc_c = {"ifc_idx": _i64(ifc.node_idx.reshape(-1)), "ifc_w": _f32(ifc.weight.reshape(-1)),
                     "ifc_nx": _f32(ifc.nx.reshape(-1)), "ifc_nz": _f32(ifc.nz.reshape(-1))}
        else:
            ifc_c = {"ifc_idx": e64, "ifc_w": e32, "ifc_nx": e32, "ifc_nz": e32}
        if len(self.receivers):
            G, _ = receiver_gather(eq.mesh, self.receivers, layout="element")
            rec_Ge = _i64(G)
        else:
            rec_Ge = torch.zeros((0, m), dtype=torch.int64, device=dev)
        tau_e, tau_s = eq._tau
        decay = math.exp(-float(self.dt) / tau_s)
        c = {
            "ibool": b.ibool_flat(), "D": b.D(eq), "wJ": f(eq._w_J),
            "ixx": f(eq._ixx), "ixz": f(eq._ixz), "iex": f(eq._iex), "iez": f(eq._iez),
            "qmask": _f32(eq._qmask.reshape(-1)), "pin_n": pin, "slot_elem": slot_elem,
            "dirichlet_idx": _i64(eq.dirichlet_idx), **ifc_c,
            "pat_vx": b.pattern(0), "pat_vz": b.pattern(1), "pat_p": b.pattern(2),
            "pat_qx": b.pattern(3), "pat_qz": b.pattern(4),
            **b.rec(), "rec_Ge": rec_Ge,
            "has_cpml": eq.cpml is not None, "kmax": kmax,
            "tensor_drag": int(eq.tensor_drag),
            "velocity_mode": int(eq.source_mode == "velocity"),
            "viscous": int(eq.viscous_q is not None),
            "decay": decay, "gain": (1.0 - decay) * (tau_e / tau_s - 1.0),
            **b.tail,
        }
        if eq.cpml is not None:
            names = ("a_x", "b_x", "a_z", "b_z")
            c.update({nm: f(getattr(eq.cpml, nm)) for nm in names})
            c["a_n"] = b.nodal(*(c[nm] for nm in names))
        if isinstance(eq, ViscoBiotVSSEM2DDeformed):
            a_l, c_l = gsls_weights(eq._tau_sigma, self.dt)
            c["nsls"] = int(eq.n_sls)
            c["gsls_w"] = torch.tensor(list(a_l) + list(c_l), dtype=torch.float32, device=dev)
        return c

    def _forward_biot2d(self, wav):
        """The eight receiver fields of the 2-D Biot run, in field_specs order."""
        eq = self.eq
        c = self._biot2d_consts()
        c["ckpt"] = getattr(self, "_c_ckpt", None)
        E, m = c["n_elements"], c["ngll"] ** 2
        t = lambda x: x.to("cuda", torch.float32).reshape(E, m)
        n = lambda x: x.to("cuda", torch.float32).contiguous()
        drag_E, drag_P = eq.drag_operators(float(self.dt))
        if c.get("nsls"):
            gsls = (torch.stack([t(x) for x in eq._p_tau]),
                    torch.stack([t(x) for x in eq._m_tau]))
        else:
            empty = torch.zeros(0, dtype=torch.float32, device="cuda")
            gsls = (empty, empty.clone())
        leaves = (n(eq._inv_M), n(eq._inv_Mp), n(eq._inv_M1), n(eq._inv_Mm),
                  t(eq._lam_d), t(eq.mu_e), t(eq._alpha), n(eq._wr), n(eq._share),
                  n(drag_E), n(drag_P), t(eq.b_e[0]), t(eq.b_e[1]), t(eq.b_e[2])) + gsls
        return tuple(apply_recorded(_SEMBiot2DC, c, wav, *leaves).unbind(0))

    # -- 3-D Biot -------------------------------------------------------- #
    def _biot3d_consts(self):
        """BiotVSSEM3DDeformed: the Hex27 metric, the media, the flux copies' perm
        order and groups (the eager class's _flux_blocks), the fluid-solid faces,
        both receiver gathers, the seven source fields, the C-PML and the flags."""
        import math
        b, eq = self._base(), self.eq
        if type(eq) is not BiotVSSEM3DDeformed:
            raise NotImplementedError(
                f"{type(eq).__name__} has no impl='c' kernel; use impl='eager'.")
        if eq.source_mode not in ("load", "velocity"):
            raise ValueError(f"source_mode must be 'load' or 'velocity', got {eq.source_mode!r}")
        E, m, ng, dev = b.E, b.m, b.ng, torch.device("cuda")
        f = lambda t: _f32(t.reshape(E, m))
        if len(eq._blocks) > 4:
            raise NotImplementedError(
                f"{len(eq._blocks)} groups of flux copies; the 3-D Biot kernels take four "
                "(1, 2, 4, 8 copies, a structured Hex27 mesh)")
        groups = {}
        for g, blk in enumerate(eq._blocks):
            groups[f"g{g}_k"], groups[f"g{g}_n"] = int(blk.k), int(blk.nodes.numel())
        for g in range(len(eq._blocks), 4):
            groups[f"g{g}_k"], groups[f"g{g}_n"] = 0, 0
        pin = torch.ones(ng, dtype=torch.float32, device=dev)
        if eq.dirichlet_idx.numel():
            pin[eq.dirichlet_idx.to(dev)] = 0.0
        ifc = eq.ifc
        e64, e32 = (torch.zeros(0, dtype=t, device=dev) for t in (torch.int64, torch.float32))
        if ifc.n_face:
            ifc_c = {"ifc_idx": _i64(ifc.node_idx.reshape(-1)), "ifc_w": _f32(ifc.weight.reshape(-1)),
                     "ifc_nx": _f32(ifc.nx.reshape(-1)), "ifc_ny": _f32(ifc.ny.reshape(-1)),
                     "ifc_nz": _f32(ifc.nz.reshape(-1))}
        else:
            ifc_c = {"ifc_idx": e64, "ifc_w": e32, "ifc_nx": e32, "ifc_ny": e32, "ifc_nz": e32}
        if len(self.receivers):
            G, _ = receiver_gather(eq.mesh, self.receivers, layout="element")
            rec_Ge = _i64(G)
        else:
            rec_Ge = torch.zeros((0, m), dtype=torch.int64, device=dev)
        J = eq._inv_J
        tau_e, tau_s = eq._tau
        decay = math.exp(-float(self.dt) / tau_s)
        c = {
            "ibool": b.ibool_flat(), "D": b.D(eq), "wJ": f(eq._w_J),
            **{nm: f(J[..., k // 3, k % 3]) for k, nm in enumerate(METRIC_NAMES)},
            "qmask": _f32(eq._qmask.reshape(-1)), "pin_n": pin,
            "perm": eq._perm.to(device=dev, dtype=torch.int32).contiguous(),
            "node_order": torch.cat([blk.nodes for blk in eq._blocks]).to(
                device=dev, dtype=torch.int32).contiguous(),
            "dirichlet_idx": _i64(eq.dirichlet_idx), **ifc_c,
            **{nm: b.pattern(k) for k, nm in enumerate(
                ("pat_vx", "pat_vy", "pat_vz", "pat_p", "pat_qx", "pat_qy", "pat_qz"))},
            **b.rec(), "rec_Ge": rec_Ge,
            "has_cpml": eq.cpml is not None,
            "velocity_mode": int(eq.source_mode == "velocity"),
            "viscous": int(eq.viscous_q is not None),
            "decay": decay, "gain": (1.0 - decay) * (tau_e / tau_s - 1.0),
            **groups, **b.tail,
        }
        if eq.cpml is not None:
            names = ("a_x", "b_x", "a_y", "b_y", "a_z", "b_z")
            c.update({nm: f(getattr(eq.cpml, nm)) for nm in names})
            c["a_n"] = b.nodal(*(c[nm] for nm in names))
        return c

    def _forward_biot3d(self, wav):
        """The thirteen receiver fields of the 3-D Biot run, in field_specs order."""
        eq = self.eq
        c = self._biot3d_consts()
        c["ckpt"] = getattr(self, "_c_ckpt", None)
        E, m = c["n_elements"], c["ngll"] ** 3
        t = lambda x: x.to("cuda", torch.float32).reshape(E, m)
        n = lambda x: x.to("cuda", torch.float32).contiguous()
        drag_E, drag_P = eq.drag_operators(float(self.dt))
        flat = lambda xs: n(torch.cat([x.reshape(-1) for x in xs]))
        leaves = (n(eq._inv_M), n(eq._inv_Mp), n(eq._inv_M1), n(eq._inv_Mm),
                  t(eq._lam_d), t(eq.mu_e), t(eq._alpha), t(eq.b_e),
                  flat([blk.wr for blk in eq._blocks]), flat([blk.share for blk in eq._blocks]),
                  flat(drag_E), flat(drag_P))
        return tuple(apply_recorded(_SEMBiot3DC, c, wav, *leaves).unbind(0))

    # -- 2-D coupled fluid-solid ----------------------------------------- #
    def _fluid_solid_consts(self):
        """Shared geometry (from the acoustic sub-equation, which owns the
        shared mesh geometry) + both domains' masks + interface quadrature +
        (when present) both C-PML profiles, cast to cuda-fp32 (P4). Not
        memoised (it never was): the dict is fresh per call; the band indices
        live in ``_fluid_solid_bands``."""
        b, eq = self._base(), self.eq
        ac, el, ifc = eq.ac, eq.el, eq.ifc
        c = {
            "ibool": b.ibool, **b.geom2d(ac),
            "ac_mask_e": _f32(ac._mask_e.reshape(-1)),
            "el_mask_e": _f32(el._mask_e.reshape(-1)),
            "dirichlet_idx": b.dirichlet(ac),
            "ifc_idx": _i64(ifc.node_idx.reshape(-1)),
            "ifc_w": _f32(ifc.weight.reshape(-1)),
            "ifc_nx": _f32(ifc.nx.reshape(-1)),
            "ifc_nz": _f32(ifc.nz.reshape(-1)),
            "pat_chi": b.pattern(0), "pat_x": b.pattern(1),   # chi, u_x, u_z
            "pat_z": b.pattern(2),
            **b.rec(),
            "has_cpml": eq.cpml is not None,
            **b.tail,
        }
        if eq.cpml is not None:
            cp_ac, cp_el = eq.cpml
            c.update({
                "ac_inv_Mg": _f32(ac._inv_M_geo),
                **_acoustic_profile(cp_ac),
                **_elastic_profile(cp_el),
                "outer_edge_idx": _i64(cp_el.outer_edge_idx),
            })
            if eq.ifc_cpml is not None:   # the band points' stretching of both loads
                c.update({"ifc_pml_g": _i64(eq.ifc_cpml.pt_g),
                          "ifc_pml_cf": _f32(eq.ifc_cpml.table())})
        return c

    @_memo_consts
    def _fluid_solid_bands(self):
        """Both domains' C-PML bands for boundary saving.

        ``cpml_node_masks`` cannot serve here: the fluid-solid ``eq.cpml`` is
        the (ac_profile, el_profile) TUPLE, so its getattr probing comes back
        empty -- which is exactly why the EAGER coupled BS runs ring-less
        (zero-memory reverse + anchors) and is validated only on the bare box.
        The C path saves real rings instead: acoustic band from the node
        profile's b/db coefficients, elastic band from ``node_in_pml``, each
        widened by its one-element rim -- or, under ``bs_band_mode='rim'``,
        each band's first element layer, for both domains' node rings.

        The solid's ELEMENT ring follows the node ring: the whole band, or
        under ``'rim'`` the band's first element layer, the elements all of
        whose nodes the solid's node ring holds (``ring_held_elements``, as
        ``cpml_ring_elements`` on the elastic path). The memories enter the
        model gradient through the force on those elements' nodes, and the
        adjoint never reads them; a deeper element holds no model node.
        ``elem_band`` (the kernels' fast-path flag) stays the whole band.
        """
        eq, mesh = self.eq, self.eq.mesh
        mode = getattr(eq, "bs_band_mode", "full")
        if mode not in ("full", "rim"):
            raise ValueError(
                f"bs_band_mode must be 'full' or 'rim', got {mode!r}")
        cp_ac, cp_el = eq.cpml
        ngm = mesh.n_global
        elem_nodes = mesh.ibool.reshape(mesh.n_elements, -1)

        def band(coefs, strict_coefs):
            from .boundary_saving import (band_from_active, model_node_mask,
                                          profile_node_mask)
            active = profile_node_mask(coefs, mesh.ibool, ngm)
            model = model_node_mask(strict_coefs, mesh.ibool, ngm)
            b, has = band_from_active(active, elem_nodes, mode, model)
            return (torch.nonzero(b).reshape(-1),
                    torch.nonzero(has).reshape(-1), has, model)

        ac_nodes, _, _, ac_model = band(
            [cp_ac.b_x, cp_ac.b_z, cp_ac.dbx_dx, cp_ac.dbz_dz],
            [cp_ac.b_x, cp_ac.b_z])
        el_nodes, el_elems, el_has, _ = band([cp_el.node_in_pml],
                                             [cp_el.node_in_pml])
        if mode == "rim":
            from .boundary_saving import ring_held_elements
            el_elems = ring_held_elements(el_elems, el_nodes, elem_nodes, ngm)
        # the fluid ring's order with its nodes on the model first
        # (prop_c._band_edge)
        ac_ring = _i64(ac_nodes)
        ac_order, ac_n = _ring_model_first(ac_ring, ac_model)
        return {
            "band_idx": ac_ring,
            "band_edge_idx": ac_order,
            "band_edge_n": ac_n,
            "band_node_idx": _i64(el_nodes),
            "band_elem_idx": _i64(el_elems),
            # the shared elastic element kernels' interior fast-path flag: the
            # coupled path launches the SAME two kernels as the elastic one and
            # its solid domain has the same band geometry, so it takes the same
            # fast path with no new argument to make
            "elem_band": el_has.to(torch.device("cuda"), torch.int32),
            "ckpt_every": int(getattr(type(eq), "bs_frame_checkpoint_every", 50)),
        }

    def _forward_fluid_solid(self, wav):
        eq = self.eq
        c = dict(self._stamp_bs(self._fluid_solid_consts()), illum=self.illumination)
        # The band indices are geometry of the ABSORBING LAYER, so the
        # condition is "is there one", not "is this boundary saving" -- the
        # elastic path already builds them that way (_elastic_cpml_consts is
        # reached only with a C-PML, and builds them unconditionally there).
        # They cost one memoised host sync and only the ring layout reads them
        # today, but an element flag or a band-only history added later would
        # read `band_elem_idx` in tape mode and find the empty tensor this
        # used to leave there. Empty means "no band", so the layer would
        # silently stop absorbing: no error, no NaN, just reflections.
        # The bare box has no cpml and no band, which is not the same thing.
        # Pinned by test_the_band_indices_are_built_in_both_memory_modes.
        if eq.cpml is not None:
            c.update(self._fluid_solid_bands())
        c = self._with_source_table(c)
        ac, el = eq.ac, eq.el
        t = lambda x: x.to("cuda", torch.float32)
        seis_chi, seis_x, seis_z = apply_recorded(
            _SEMFluidSolidC, t(ac._inv_rho), t(ac._inv_M), t(ac.kappa_node),
            t(el._lam), t(el._mu), t(el._lam2mu), t(el._inv_M), t(el._w_rho_J),
            wav, c)
        return (seis_chi, seis_x, seis_z)
