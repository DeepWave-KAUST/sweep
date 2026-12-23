"""A SPECFEM2D case (:class:`~sweep.sem.io.specfem.SpecfemCase`) on sweep's SEM.

:func:`to_sweep` gives the mesh (the case's own elements and control nodes, Q2; 4-node
elements get straight edges), the models on its GLL nodes, the absorbing layer's element
flags, and the case as ONE sweep propagator call, as SPECFEM2D runs every source in one
simulation: :meth:`SpecfemSweep.propagator` (:meth:`~sweep.sem.PropSEM.from_mesh`, a
``source_type`` per source), :attr:`~SpecfemSweep.wavelet`, :attr:`~SpecfemSweep.sources`
and :attr:`~SpecfemSweep.receivers`::

    d = run.propagator()(run.wavelet, run.sources, run.receivers, models=run.models)

A SPECFEM2D source is one sweep source per field it loads (a force at an angle two, ``u_x``
and ``u_z``; a moment tensor one per stress component), at its point, each driven by its
share of what SPECFEM2D loads. :meth:`SpecfemSweep.seismograms` runs the call and returns
SPECFEM2D's records (``BXX``, ``BXZ``, ``BXY``, ``PRE``) on SPECFEM2D's time axis;
:meth:`SpecfemSweep.specfem_seismograms` reads the ones SPECFEM2D wrote, to compare.

The equation follows the case: ``AcousticElasticSEM2D`` (P-SV, fluids and solids),
``ElasticSHSEM2DDeformed`` (``P_SV = .false.``: models ``vs``, ``rho``) or
``ViscoElasticSEM2DDeformed`` (``ATTENUATION_VISCOELASTIC``: models ``vp``, ``vs``, ``rho``,
``Qkappa``, ``Qmu``, a Q of 9999 on both read as none; its options from the case's
:class:`~sweep.sem.io.specfem.SpecfemAttenuation`). SH waves and attenuation are read in
models without fluid elements.

The conventions are those checked against SPECFEM2D on boxes (to round-off):

* coordinates: ``x = x_specfem - xmin``, ``z = zmax - z_specfem`` (``z`` down), the extremes
  over the mesh's nodes;
* a point force at angle ``a``: SPECFEM2D loads ``(sin a, -cos a) stf`` (``z`` up), sweep's
  ``u_x`` / ``u_z`` force sources ``(sin a, cos a) stf``; for SH it loads ``stf`` on ``u_y``
  whatever ``a``, ``BXY`` is ``+u_y``;
* attenuation: SPECFEM2D's reference frequency is the first source's ``f0`` unless its time
  function is 4 or 5 (then ``ATTENUATION_f0_REFERENCE``); its velocities are unrelaxed, or the
  real-modulus ones at that frequency with ``READ_VELOCITIES_AT_f0``; ``USE_SOLVOPT`` is the
  nonlinear fit;
* a moment tensor ``M`` (``+M : grad phi``): sweep's stress sources ``-M`` (``M_xz`` with its
  sign changed, z pointing down), whose wavelet is the moment rate, the backward difference
  of ``stf / dt``;
* a source in a fluid: SPECFEM2D adds ``h stf / kappa`` to the potential's load, sweep's
  ``chi`` source ``h stf / kappa`` (``pressure_wavelet=False``: the wavelet is the load, not
  the pressure source PropSEM's potential forms take by default);
* the displacement form's displacement and velocity and the potential's pressure at sweep's
  step ``n`` are SPECFEM2D's at its step ``n + 1``; ``BXZ`` is ``-v_z``;
* the models at the GLL nodes: a material's values, a tomographic material's file bilinearly
  interpolated with the coordinates held at its grid's edge (SPECFEM2D's ``interpolate``), or
  the ``MODEL = gll`` files.

One convention is sweep's own: a source is stamped with the exact inverse Jacobian of the
element's map at the source point, where SPECFEM2D interpolates its values at the GLL nodes
(``compute_arrays_source.f90``). On distorted elements the two differ by a few parts in 1e7.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..cpml.specfem import PMLElements
from ..mesh.conforming import FACES, conforming_quad9
from ..propagator import lagrange_basis_at
from .specfem import SpecfemCase, SpecfemUnsupported

# SPECFEM2D's edge code -> index into FACES (1 bottom, 2 right, 3 top, 4 left)
_EDGE_TO_FACE = {1: FACES.index("bottom"), 2: FACES.index("right"), 3: FACES.index("top"),
                 4: FACES.index("left")}
# the (eta, xi) control-node layout from SPECFEM2D's 9 nodes (0-based): eta 0 is the top row
_Q9 = ((3, 6, 2), (7, 8, 5), (0, 4, 1))


@dataclass
class SpecfemStations:
    """The stations as SPECFEM2D locates them (``locate_receivers.F90``): the element and the
    local coordinates ``(xi, eta)`` (``eta = -gamma``: sweep's ``eta`` runs down), and the
    mesh nodes their elements' records are assembled from."""
    elem: np.ndarray                  # (nrec,)
    xi: np.ndarray                    # (nrec,)
    eta: np.ndarray                   # (nrec,)
    nodes: np.ndarray                 # (nnode,) global node numbers recorded
    slot: np.ndarray                  # (nrec, ngll, ngll) index of each element node in nodes


@dataclass
class SpecfemSweep:
    """A SPECFEM2D case set up for :meth:`~sweep.sem.PropSEM.from_mesh` (see the module)."""
    case: SpecfemCase
    mesh: object
    equation: type
    models: list
    model_names: list
    fluid: torch.Tensor
    pml: PMLElements | None
    free_surface: tuple
    origin: tuple                     # (xmin, zmax) of SPECFEM2D's coordinates
    receivers: torch.Tensor           # (1, nrec, 2) mesh metres, float64
    # the case's sweep sources (_sources): a SPECFEM2D source is one per field it loads
    sources: torch.Tensor | None = None      # (1, nsrc, 2) mesh metres, float64
    source_type: list = field(default_factory=list)       # per source, e.g. [["u_x"], ["chi"]]
    wavelet: torch.Tensor | None = None      # (nsrc, NSTEP) float64, what each loads
    source_index: list = field(default_factory=list)      # SPECFEM2D's source of each, 0-based
    receiver_type: list = field(default_factory=list)     # the fields recorded at the nodes
    record_names: list = field(default_factory=list)
    stations: SpecfemStations | None = None
    equation_options: dict = field(default_factory=dict)   # the equation's build options

    def __repr__(self):
        npml = 0 if self.pml is None else int((self.pml.region > 0).sum())
        return (f"SpecfemSweep({self.equation.__name__} on {self.mesh.n_elements} elements, "
                f"{int(self.fluid.sum())} fluid, {npml} C-PML; models {self.model_names}; "
                f"{len(self.source_type)} sweep source(s) from {len(self.case.sources)} "
                f"SPECFEM2D source(s), one run; "
                f"records {self.record_names}; "
                f"free surface {list(self.free_surface)})")

    def to_mesh_frame(self, x, z):
        return np.asarray(x) - self.origin[0], self.origin[1] - np.asarray(z)

    def propagator(self, **kw):
        """The :meth:`~sweep.sem.PropSEM.from_mesh` propagator of the case: its mesh, absorbing
        layer, free surface and time step, a :attr:`source_type` per source, recording
        :attr:`receiver_type`; ``kw`` are its options (``impl``, ``dtype``, ``device``,
        ``memory`` ...). Its models are :attr:`model_names`, at the GLL nodes. Called as
        any sweep propagator, ``(wavelet, sources, receivers, models=...)``, on
        :attr:`wavelet` and :attr:`sources` it runs the case: ``(1, NSTEP, nrec, nfield)``,
        sweep's fields (``z`` down, ``chi`` in a fluid) on sweep's steps (SPECFEM2D's step
        ``n + 1`` is sweep's ``n``)."""
        from ..prop_base import PropSEM
        f0 = max(s.f0 for s in self.case.sources)
        opts = {**self.equation_options, **(kw.pop("equation_options", None) or {})}
        return PropSEM.from_mesh(self.equation, self.mesh, dt=self.case.dt,
                                 free_surface=self.free_surface, pml=self.pml,
                                 f_dominant=f0, source_type=self.source_type,
                                 receiver_type=self.receiver_type,
                                 pressure_wavelet=False if self._potential else None,
                                 equation_options=opts or None, **kw)

    @property
    def _potential(self):
        return bool(getattr(self.equation, "propsem_pressure_wavelet", False))

    def node_records(self, models=None, **kw):
        """``(NSTEP, nnode, nfield)``: the case's run at the nodes of the stations'
        elements, which :meth:`seismograms` reads SPECFEM2D's records from."""
        mesh = self.mesh
        nd = torch.as_tensor(self.stations.nodes, device=mesh.x_global.device)
        rec = torch.stack([mesh.x_global[nd], mesh.z_global[nd]], 1).cpu().double()
        dtype = kw.get("dtype", torch.float32)
        dev = kw.get("device", kw.get("dev", "cpu"))
        models = self.models if models is None else models
        track = torch.is_grad_enabled() and any(m.requires_grad for m in models)
        models = [m.to(device=dev, dtype=dtype) for m in models]
        with torch.set_grad_enabled(track):
            d = self.propagator(**kw)(self.wavelet.to(dtype=dtype), self.sources, rec[None],
                                      models=models, pml_guard="off")
        return d[0]

    def seismograms(self, models=None, **kw):
        """SPECFEM2D's records as sweep computes them, to compare with SPECFEM2D's own
        (:meth:`specfem_seismograms`; :meth:`propagator` gives sweep's fields):
        ``(times, {name: (NSTEP, nrec)})`` on SPECFEM2D's
        time axis (its step ``n + 1`` for sweep's ``n``). As SPECFEM2D
        does, each is the element's nodal field interpolated at the station (extrapolated
        when SPECFEM2D's locator leaves it a little outside): the displacement
        (``BXX_d``, ``BXZ_d``, SH's ``BXY_d``) and velocity (``BXX``, ``BXZ``, ``BXY``;
        ``z`` up), in a fluid
        ``grad(chi) / rho`` with the nodes' inverse Jacobian and density; the pressure
        ``PRE``, ``-chi_tt`` in a fluid and ``-(sxx + syy + szz) / 3`` in a solid (plane
        strain). ``models`` default to the case's; ``kw`` go to :meth:`propagator`.

        The velocity and a fluid's pressure are central differences in time of sweep's
        steps; at the last time, one step past SPECFEM2D's last record, a second-order
        backward difference stands in for them.

        The times are a NumPy array, the records float64 tensors on the CPU. When a model
        requires grad, the records keep the graph to it, so a misfit on them
        differentiates through the runs and the reading at the stations."""
        dt = self.case.dt
        F = self.node_records(models, **kw).cpu().double()  # (nt, nnode, nfield)
        models = self.models if models is None else models
        mats = [m.cpu().double() for m in models]
        st = self.stations
        mesh = self.mesh
        nodes = mesh.xi.cpu().double()
        D = mesh.deriv.cpu().double()
        inv_j = mesh.inv_J.cpu().double()
        names = list(self.receiver_type)
        fluid = self.fluid.cpu().numpy()
        out = {n: [] for n in self.record_names}
        for r in range(len(st.elem)):
            e = int(st.elem[r])
            w = torch.outer(lagrange_basis_at(nodes, float(st.eta[r])),
                            lagrange_basis_at(nodes, float(st.xi[r])))        # (eta, xi)
            loc = F[:, torch.as_tensor(st.slot[r], dtype=torch.long)]         # (nt, a, b, f)
            interp = lambda g: torch.einsum("tab,ab->t", g, w)

            def grad(g):                       # nodal d/dx, d/dz of g (nt, a, b)
                gxi = torch.einsum("bk,tak->tab", D, g)
                geta = torch.einsum("ak,tkb->tab", D, g)
                j = inv_j[e]
                return (gxi * j[..., 0, 0] + geta * j[..., 1, 0],
                        gxi * j[..., 0, 1] + geta * j[..., 1, 1])

            if "u_y" in names:                  # SH: the displacement along y
                uy = interp(loc[..., names.index("u_y")])
                for n in self.record_names:
                    out[n].append(uy if n == "BXY_d" else _d1(uy, dt))
                continue
            if fluid[e]:
                chi = loc[..., names.index("chi")]
                rho = mats[-1][e]
                gx, gz = grad(chi)
                ux, uz = interp(gx / rho), interp(gz / rho)
                p = -_d2(interp(chi), dt)
            else:
                ux = interp(loc[..., names.index("u_x")])
                uz = interp(loc[..., names.index("u_z")])
                p = None
                if "PRE" in out:
                    vp, vs, rho = mats[0][e], mats[1][e], mats[2][e]
                    mu = rho * vs * vs
                    lam = rho * vp * vp - 2.0 * mu
                    dxx, _ = grad(loc[..., names.index("u_x")])
                    _, dzz = grad(loc[..., names.index("u_z")])
                    p = interp(-(lam + 2.0 * mu / 3.0) * (dxx + dzz))
            for n in self.record_names:
                if n == "PRE":
                    out[n].append(p)
                elif n == "BXX_d":
                    out[n].append(ux)
                elif n == "BXZ_d":
                    out[n].append(-uz)                          # z down -> SPECFEM2D's up
                elif n == "BXX":
                    out[n].append(_d1(ux, dt))
                else:
                    out[n].append(-_d1(uz, dt))
        traces = {n: torch.stack(v, -1) for n, v in out.items()}
        return self.case.times() + dt, traces

    def specfem_seismograms(self):
        """The records SPECFEM2D wrote when it ran the case, on the samples of
        :meth:`seismograms` (:meth:`SpecfemCase.specfem_seismograms
        <sweep.sem.io.specfem.SpecfemCase.specfem_seismograms>`); a Stacey case read with
        ``stacey="cpml"`` gives SPECFEM2D's run with its Stacey edges."""
        return self.case.specfem_seismograms()


def _d1(x, dt):
    """The central first difference, zero before the first sample; at the last, which needs
    the sample after it, the second-order backward difference."""
    _need_samples(x)
    pad = torch.cat([torch.zeros_like(x[:1]), x])
    last = (3.0 * x[-1:] - 4.0 * x[-2:-1] + x[-3:-2]) / (2.0 * dt)
    return torch.cat([(pad[2:] - pad[:-2]) / (2.0 * dt), last])


def _d2(x, dt):
    """The central second difference, zero before the first sample; at the last, which needs
    the sample after it, the second-order backward difference."""
    _need_samples(x)
    pad = torch.cat([torch.zeros_like(x[:1]), x])
    last = (2.0 * x[-1:] - 5.0 * x[-2:-1] + 4.0 * x[-3:-2] - x[-4:-3]) / (dt * dt)
    return torch.cat([(pad[2:] - 2.0 * x[:-1] + pad[:-2]) / (dt * dt), last])


def _need_samples(x):
    if x.shape[0] < 4:
        raise ValueError(f"a record of {x.shape[0]} samples: the velocity and the fluid's "
                         f"pressure need NSTEP >= 4")


def _reach(ctrl, start, point, steps=5, limit=1.01):
    """Newton's iteration for the local coordinates of ``point`` ``(2,)`` in each of the
    elements ``ctrl`` ``(n, 3, 3, 2)`` from ``start`` ``(n, 2)`` (``eta, xi``), held to
    ``[-limit, limit]`` after every step: ``(local (n, 2), distance left (n,))``."""
    from ..basis.quad9 import q2_basis_at, q2_basis_deriv_at
    s = start.clone()
    at = lambda a, b: torch.einsum("ni,nj,nijk->nk", a, b, ctrl)
    for _ in range(steps):
        he, hx = q2_basis_at(s[:, 0]), q2_basis_at(s[:, 1])
        jac = torch.stack([at(q2_basis_deriv_at(s[:, 0]), hx),
                           at(he, q2_basis_deriv_at(s[:, 1]))], -1)      # d(x, z)/d(eta, xi)
        s = (s + torch.linalg.solve(jac, point - at(he, hx))).clamp(-limit, limit)
    return s, torch.linalg.vector_norm(point - at(q2_basis_at(s[:, 0]), q2_basis_at(s[:, 1])),
                                       dim=1)


def locate_stations(mesh, points) -> SpecfemStations:
    """The element and local coordinates each station is read at: SPECFEM2D's, but for a tie.
    The candidates are the element of the GLL node nearest the station (the first in
    SPECFEM2D's order of elements, then rows from the bottom) and, in order, the elements
    sharing a corner with it; the one :func:`_reach` brings nearest is taken. The search starts
    at that node, in a neighbour one node before the middle of each axis.

    Within 1 % of an element's side the neighbour reaches the station too, to rounding.
    SPECFEM2D then takes whichever is nearer in the last digits, which can be the neighbour,
    read a little outside itself. Here it is the element the station lies in, the first of them
    for a station on the side: the records do not hang on rounding."""
    ib = mesh.ibool.cpu().numpy()
    ng = ib.shape[1]
    xz = torch.stack([mesh.x_global, mesh.z_global], 1).cpu().double().numpy()
    gll = mesh.xi.cpu().double()
    ctrl = mesh.control_xy.cpu().double()
    upward = ib[:, ::-1]                                  # SPECFEM2D's rows run up
    corners = ib[:, [0, 0, -1, -1], [0, -1, 0, -1]]
    elem, local = [], []
    for pt in np.asarray(points, dtype=np.float64):
        e0, j0, i0 = np.unravel_index(np.argmin(((xz[upward] - pt) ** 2).sum(-1)), upward.shape)
        near = np.flatnonzero(np.isin(corners, corners[e0]).any(1))
        cand = np.concatenate([[e0], near[near != e0]])
        start = torch.full((len(cand), 2), float(gll[ng // 2 - 1]), dtype=torch.float64)
        start[0] = torch.stack([gll[j0], gll[i0]])
        start[:, 0] *= -1.0                               # sweep's eta runs down
        s, left = _reach(ctrl[torch.as_tensor(cand)], start, torch.as_tensor(pt))
        s, left = s.numpy(), left.numpy()
        size = np.ptp(ctrl[e0].numpy().reshape(-1, 2), axis=0).max()
        tied = np.flatnonzero(left <= left.min() + 1e-9 * size)
        outside = np.maximum(np.abs(s[tied]).max(1) - 1.0, 1e-9)       # 0 on a side, to rounding
        k = tied[np.argmin(outside)]
        elem.append(int(cand[k]))
        local.append(s[k])
    elem, local = np.array(elem), np.array(local).reshape(-1, 2)
    nodes, inv = np.unique(ib[elem].reshape(-1), return_inverse=True)
    return SpecfemStations(elem=elem, xi=local[:, 1], eta=local[:, 0], nodes=nodes,
                           slot=inv.reshape(len(elem), ng, ng))


def _control_points(case: SpecfemCase):
    """``(E, 3, 3, 2)`` Q2 control nodes in the mesh frame and ``(E, 4)`` corner vertex
    numbers (top-left, top-right, bottom-left, bottom-right)."""
    m = case.mesh
    nodes = m.nodes
    x0, z1 = float(nodes[:, 0].min()), float(nodes[:, 1].max())
    xy = np.stack([nodes[:, 0] - x0, z1 - nodes[:, 1]], 1)
    el = m.elements
    if el.shape[1] == 9:
        cp = xy[el[:, np.array(_Q9)]]                                   # (E, 3, 3, 2)
    else:
        c = xy[el]                                                       # (E, 4, 2) BL BR TR TL
        bl, br, tr, tl = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        cp = np.stack([np.stack([tl, (tl + tr) / 2, tr], 1),
                       np.stack([(tl + bl) / 2, (bl + br + tr + tl) / 4, (tr + br) / 2], 1),
                       np.stack([bl, (bl + br) / 2, br], 1)], 1)
    corners = el[:, [3, 2, 0, 1]]
    return cp, corners, (x0, z1)


def _faces(edges):
    if not len(edges):
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.as_tensor([[int(e), _EDGE_TO_FACE[int(k)]] for e, k in edges],
                           dtype=torch.long)


def read_tomography(path):
    """SPECFEM2D's tomography file (``read_tomo_file``): ``(x, z, vp, vs, rho)``, the grid's
    ``x`` ``(NX,)`` and ``z`` ``(NZ,)`` (z up) and the models ``(NZ, NX)``. Comment (``#``)
    and blank lines are skipped; four header lines (origin and end, spacing, ``NX NZ``, the
    ranges) precede ``NX * NZ`` records ``x z vp vs rho [Qp Qs]``, ``x`` fastest. The Q columns
    are read and dropped: they act only with attenuation, which the reader refuses."""
    rows = [ln.split() for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    num = lambda t: float(t.lower().replace("d", "e"))
    nx, nz = (int(num(t)) for t in rows[2][:2])
    if nx < 2 or nz < 2:
        raise ValueError(f"{path}: a tomography grid of {nx} x {nz} points (at least 2 x 2)")
    rec = rows[4:4 + nx * nz]
    if len(rec) != nx * nz or {len(r) for r in rec} - {5, 7}:
        raise ValueError(f"{path}: {nx} x {nz} records of 5 or 7 numbers expected")
    data = np.array([[num(t) for t in r[:5]] for r in rec])
    x, z = data[:nx, 0], data[::nx, 1]
    if not (np.all(np.diff(x) > 0) and np.all(np.diff(z) > 0)):
        raise ValueError(f"{path}: the grid's x and z must increase (x fastest)")
    grid = lambda k: data[:, k].reshape(nz, nx)
    return x, z, grid(2), grid(3), grid(4)


def _clamped_bilinear(xg, zg, f, x, z):
    """SPECFEM2D's ``interpolate`` (define_external_model_from_tomo_file.f90): bilinear on
    the grid, the coordinates clamped to it (constant beyond its edges)."""
    x = np.clip(x, xg[0], xg[-1])
    z = np.clip(z, zg[0], zg[-1])
    i = np.clip(np.searchsorted(xg, x, side="right") - 1, 0, len(xg) - 2)
    j = np.clip(np.searchsorted(zg, z, side="right") - 1, 0, len(zg) - 2)
    tx = (x - xg[i]) / (xg[i + 1] - xg[i])
    tz = (z - zg[j]) / (zg[j + 1] - zg[j])
    return ((1 - tx) * (1 - tz) * f[j, i] + tx * (1 - tz) * f[j, i + 1]
            + (1 - tx) * tz * f[j + 1, i] + tx * tz * f[j + 1, i + 1])


def _tomo_models(case, mesh, origin, dtype, device):
    """``MODEL = tomo``: the tomographic material's elements (``kind`` -1) take the
    tomography file at their GLL nodes, interpolated as SPECFEM2D does; the others their
    material."""
    x, z, vp_t, vs_t, rho_t = read_tomography(case.tomography_file)
    mats = [case.materials[int(k)] for k in case.mesh.material]
    E, ng = mesh.n_elements, mesh.ngll
    tomo = np.array([q.kind == -1 for q in mats])
    out = []
    xe = mesh.x_e.detach().cpu().double().numpy() + origin[0]       # SPECFEM2D's x
    ze = origin[1] - mesh.z_e.detach().cpu().double().numpy()       # and z (up)
    for attr, grid in (("vp", vp_t), ("vs", vs_t), ("rho", rho_t)):
        v = np.broadcast_to(np.array([getattr(q, attr) for q in mats])[:, None, None],
                            (E, ng, ng)).copy()
        v[tomo] = _clamped_bilinear(x, z, grid, xe[tomo], ze[tomo])
        out.append(torch.as_tensor(v, dtype=dtype, device=device))
    # the material line's domain (A > 0 a solid) must hold at every node, as SPECFEM2D checks
    solid = next(q for q in mats if q.kind == -1).vs > 0
    vs_t = out[1].cpu().numpy()[tomo]
    if (solid and (vs_t <= 0).any()) or (not solid and (vs_t != 0).any()):
        raise ValueError(f"{case.tomography_file}: the tomographic material is declared "
                         f"{'solid (A > 0)' if solid else 'fluid (A = 0)'} but the file gives "
                         f"{'vs <= 0' if solid else 'vs > 0'} in its elements (SPECFEM2D stops)")
    return out


def _read_gll_bin(path, nspec, ngll):
    """One ``proc000000_*.bin``: a Fortran record of ``(NGLLX, NGLLZ, nspec)`` reals (single
    or double precision, from the record length), as ``(nspec, eta, xi)`` with ``eta`` from
    the top (SPECFEM2D's ``j`` runs up)."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    count = ngll * ngll * nspec
    if n == 4 * count:
        vals = np.frombuffer(raw[4:4 + n], dtype=np.float32)
    elif n == 8 * count:
        vals = np.frombuffer(raw[4:4 + n], dtype=np.float64)
    else:
        raise ValueError(f"{path}: a record of {n} bytes is not {count} reals")
    a = vals.astype(np.float64).reshape(nspec, ngll, ngll)         # (ispec, j, i)
    return a[:, ::-1, :].copy()


def _edge_extended(a, parent, pad_dir):
    """``a`` ``(E_case, eta, xi)`` on the case's elements (``eta`` from the top) on every
    element of a mesh grown outside them: each takes its ``parent``'s values, those of the
    parent's face toward it held constant across it (its corner node's in a corner), as
    sweep's grid SEM extends the model into its layer."""
    out = a[torch.as_tensor(parent, device=a.device)]
    d = torch.as_tensor(pad_dir, device=a.device).view(-1, 2, 1, 1)
    out = torch.where(d[:, 0] == -1, out[:, :, :1].expand_as(out), out)
    out = torch.where(d[:, 0] == 1, out[:, :, -1:].expand_as(out), out)
    out = torch.where(d[:, 1] == -1, out[:, -1:, :].expand_as(out), out)    # below: its bottom
    out = torch.where(d[:, 1] == 1, out[:, :1, :].expand_as(out), out)
    return out.contiguous()


def _quality_factors(mats):
    """Every element's ``(Qkappa, Qmu)`` from its material: SPECFEM2D's "no attenuation",
    both at 9999, is ``inf`` (none), and one at 9999 the other not is a weak attenuation of
    Q 9999, as SPECFEM2D fits it (``prepare_attenuation.f90``)."""
    none = lambda q: q.q_kappa > 9998.999 and q.q_mu > 9998.999
    return ([math.inf if none(q) else q.q_kappa for q in mats],
            [math.inf if none(q) else q.q_mu for q in mats])


def to_sweep(case: SpecfemCase, *, n_order: int = 4, dtype=torch.float64,
             device="cpu") -> SpecfemSweep:
    """``case`` on sweep's SEM (see the module). ``n_order`` is SPECFEM2D's ``NGLLX - 1``
    (4 by default, as SPECFEM2D's)."""
    cp, corners, origin = _control_points(case)
    m = case.mesh
    faces = {"free": _faces(m.free_edges), "absorbing": _faces(m.absorbing_edges)}
    mesh = conforming_quad9(torch.as_tensor(cp), torch.as_tensor(corners), n_order=n_order,
                            upright=False, face_sets=faces, dtype=dtype, device=device)
    E, ng = mesh.n_elements, mesh.ngll
    # models on the GLL nodes
    extra = []                                         # the Q models of an attenuating case
    if case.model == "default":
        mats = [case.materials[int(k)] for k in m.material]
        val = lambda vals: torch.as_tensor(vals, dtype=dtype,
                                           device=device).view(E, 1, 1).expand(E, ng, ng)
        vp, vs, rho = (val([getattr(q, a) for q in mats]).contiguous()
                       for a in ("vp", "vs", "rho"))
        if case.attenuation is not None:
            extra = [val(q).contiguous() for q in _quality_factors(mats)]
    elif case.model == "gll":
        if n_order != 4:
            raise SpecfemUnsupported("MODEL = gll gives the model on SPECFEM2D's NGLLX = 5 "
                                     "nodes: n_order must be 4")
        n_case = E if m.parent is None else int((m.pad_dir == 0).all(1).sum())
        vp, vs, rho = (torch.as_tensor(_read_gll_bin(case.gll_files[k], n_case, ng),
                                       dtype=dtype, device=device)
                       for k in ("vp", "vs", "rho"))
    else:                                              # tomo
        vp, vs, rho = _tomo_models(case, mesh, origin, dtype, device)
    if m.parent is not None:
        if case.model != "gll":                        # the case's elements, in its order
            own = np.flatnonzero((m.pad_dir == 0).all(1))
            own = torch.as_tensor(own[np.argsort(m.parent[own])], device=device)
            vp, vs, rho = vp[own], vs[own], rho[own]
            extra = [q[own] for q in extra]
        vp, vs, rho, *extra = (_edge_extended(v, m.parent, m.pad_dir)
                               for v in (vp, vs, rho, *extra))
    zero = (vs.flatten(1) == 0)
    if bool((zero.any(1) & ~zero.all(1)).any()):
        raise ValueError("an element mixes vs == 0 and vs > 0 nodes")
    fluid = zero.all(1)
    from ..equations.acoustic_elastic2d import AcousticElasticSEM2D
    from ..equations.acoustic_potential2d import AcousticPotentialSEM2D
    from ..equations.elastic2d_deformed import ElasticSEM2DDeformed
    from ..equations.elastic_sh2d import ElasticSHSEM2DDeformed
    from ..equations.visco_elastic2d_deformed import ViscoElasticSEM2DDeformed
    options = {}
    if (not case.p_sv or case.attenuation is not None) and bool(fluid.any()):
        what = "SH waves" if not case.p_sv else "ATTENUATION_VISCOELASTIC"
        raise SpecfemUnsupported(f"{what} in a model with fluid elements: only a solid one")
    if not case.p_sv:
        eq, models, names = ElasticSHSEM2DDeformed, [vs, rho], ["vs", "rho"]
    elif case.attenuation is not None:
        eq, models = ViscoElasticSEM2DDeformed, [vp, vs, rho, *extra]
        names = ["vp", "vs", "rho", "Qkappa", "Qmu"]
        options = case.attenuation.equation_options()
    elif bool(fluid.all()):
        eq, models, names = AcousticPotentialSEM2D, [vp, rho], ["vp", "rho"]
    elif not bool(fluid.any()):
        eq, models, names = ElasticSEM2DDeformed, [vp, vs, rho], ["vp", "vs", "rho"]
    else:
        eq, models, names = AcousticElasticSEM2D, [vp, vs, rho], ["vp", "vs", "rho"]
    pml = None
    if case.pml:
        region = torch.as_tensor(m.pml_region)
        layer = region.to(vp.device) > 0
        if case.attenuation is not None:
            # pml_compute: SPECFEM2D runs the elastic C-PML in an element where either Q is
            # 9999, the attenuating one only where both are below
            qk, qm = (q.flatten(1)[layer] > 9998.999 for q in extra)
            if bool((qk != qm).any()):
                raise SpecfemUnsupported(
                    "a C-PML element with one of Qkappa, Qmu = 9999 and not the other: "
                    "SPECFEM2D runs the elastic C-PML there, sweep the attenuating one")
        pml = PMLElements(region=region, outer_faces=faces["absorbing"],
                          damping_factor_acoustic=case.damping_factor_acoustic,
                          damping_factor_elastic=case.damping_factor_elastic,
                          # SPECFEM2D designs the damping for vp, which an SH model lacks
                          vp_max_solid=(float(vp.flatten(1)[layer].max()) if not case.p_sv
                                        else None))
    to_frame = lambda x, z: (x - origin[0], origin[1] - z)
    rec = np.array([to_frame(r.x, r.z) for r in case.stations], dtype=np.float64)
    out = SpecfemSweep(case=case, mesh=mesh, equation=eq, models=models, model_names=names,
                       fluid=fluid, pml=pml, free_surface=("free",), origin=origin,
                       receivers=torch.as_tensor(rec.reshape(1, -1, 2), dtype=torch.float64),
                       equation_options=options)
    _receivers(out)
    _sources(out)
    return out


def _receivers(run: SpecfemSweep):
    """The records of the case's ``seismotype`` (1 the displacement, 2 the velocity, 4 the
    pressure) and the fields recorded at the nodes they are assembled from."""
    run.record_names = list(run.case.record_files())
    run.receiver_type = {"AcousticPotentialSEM2D": ["chi"],
                         "ElasticSEM2DDeformed": ["u_x", "u_z"],
                         "ViscoElasticSEM2DDeformed": ["u_x", "u_z"],
                         "ElasticSHSEM2DDeformed": ["u_y"],
                         "AcousticElasticSEM2D": ["chi", "u_x", "u_z"]}[run.equation.__name__]
    run.stations = locate_stations(run.mesh, run.receivers[0].numpy())


def _sources(run: SpecfemSweep):
    """The case's sweep sources, all in one run as in SPECFEM2D's: every SPECFEM2D source
    is one per field it loads, at its point, each driven by what SPECFEM2D loads -- a
    force's ``stf`` times its components into ``u_x`` / ``u_z``, a moment tensor's rate
    ``diff(stf) / dt`` times ``-M`` into the stress names, a fluid source's ``stf / kappa``
    into ``chi`` (the propagator takes the wavelet as that load, ``pressure_wavelet=False``)."""
    case, dt = run.case, run.case.dt
    types, wavelets, index, points = [], [], [], []

    def add(i, source_type, wavelet, xz):
        types.append(source_type)
        wavelets.append(torch.as_tensor(wavelet, dtype=torch.float64))
        index.append(i)
        points.append(xz)

    for i, s in enumerate(case.sources):
        stf = case.source_time_function(i)
        xz = run.to_mesh_frame(s.x, s.z)
        e = _locate(run, xz)
        if bool(run.fluid[e]):
            if s.source_type != 1:
                raise SpecfemUnsupported(f"source {i + 1}: a moment tensor in a fluid element")
            vp, rho = run.models[0][e], run.models[-1][e]
            kappa = (rho * vp * vp).double()
            if float(kappa.max() - kappa.min()) > 1e-12 * float(kappa.max()):
                raise SpecfemUnsupported(
                    f"source {i + 1}: kappa varies over its element; SPECFEM2D divides each "
                    f"node's load by its own kappa, which one wavelet cannot")
            add(i, ["chi"], stf / float(kappa.mean()), xz)
        elif s.source_type == 1 and not run.case.p_sv:
            # SH: the force along y, whatever the angle (setup_sources_receivers.F90)
            add(i, ["u_y"], stf, xz)
        elif s.source_type == 1:
            # SPECFEM2D's (+sin a, -cos a) with z up (setup_sources_receivers.F90)
            a = np.deg2rad(s.angle)
            for name, c in (("u_x", float(np.sin(a))), ("u_z", float(np.cos(a)))):
                if c != 0.0:
                    add(i, [name], c * stf, xz)
        elif run.equation.__name__ == "AcousticElasticSEM2D":
            raise SpecfemUnsupported(f"source {i + 1}: a moment tensor in the solid of a "
                                     f"fluid-solid model (its stress source is not wired)")
        else:
            rate = np.diff(stf, prepend=0.0) / dt
            # z points down in sweep: M_xz changes sign, the diagonal does not
            for name, mval in (("sxx", s.mxx), ("szz", s.mzz), ("sxz", -s.mxz)):
                if mval != 0.0:
                    add(i, [name], -mval * rate, xz)
    run.source_type, run.source_index = types, index
    run.wavelet = torch.stack(wavelets)
    run.sources = torch.as_tensor(np.array(points, dtype=np.float64).reshape(1, -1, 2))


def _locate(run: SpecfemSweep, xz) -> int:
    """The element sweep's locator puts the point ``xz`` (mesh metres) in."""
    from ..propagator import locate_points
    return int(locate_points(run.mesh, [tuple(float(v) for v in xz)])[0][0])
