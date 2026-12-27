"""PREM (Dziewonski & Anderson 1981), isotropic, as SPECFEM3D_GLOBE's
``model_prem_iso`` evaluates it: the 3 km ocean replaced by the upper crust,
optionally one crust (``one_crust``: the lower crust takes the upper crust's
values), SI units.

Each layer is ``(r_bottom, r_top]`` in metres with polynomials in ``x = r / R``
for density (g/cm³), vp and vs (km/s). On a mesh, evaluate an element with its
own layer (:func:`layer_of_elements`), not by radius: a node on a discontinuity
belongs to the elements on both sides with different values.
"""

from __future__ import annotations

import numpy as np
import torch

from .constants import (EARTH_R, R80, R220, R400, R600, R670, R771, RCMB, RICB,
                        R_MIDDLE_CRUST, R_MOHO, R_TOP_DDOUBLEPRIME)

_DM = (7.9565, -6.4761, 5.5283, -3.0807)            # density, CMB to 670 km
_LID = ((2.6910, 0.6924), (4.1875, 3.9382), (2.1519, 2.3481))

#: (name, r_bottom, r_top, rho, vp, vs, Qmu, Qkappa); polynomial coefficients in x
LAYERS = [
    ("inner_core", 0.0, RICB, (13.0885, 0.0, -8.8381), (11.2622, 0.0, -6.3640),
     (3.6678, 0.0, -4.4475), 84.6, 1327.7),
    ("outer_core", RICB, RCMB, (12.5815, -1.2638, -3.6426, -5.5281),
     (11.0487, -4.0362, 4.8023, -13.5732), (0.0,), 0.0, 57827.0),
    ("d_double_prime", RCMB, R_TOP_DDOUBLEPRIME, _DM, (15.3891, -5.3181, 5.5242, -2.5514),
     (6.9254, 1.4672, -2.0834, 0.9783), 312.0, 57827.0),
    ("lower_mantle", R_TOP_DDOUBLEPRIME, R771, _DM, (24.9520, -40.4673, 51.4832, -26.6419),
     (11.1671, -13.7818, 17.4575, -9.2777), 312.0, 57827.0),
    ("lower_mantle_top", R771, R670, _DM, (29.2766, -23.6027, 5.5242, -2.5514),
     (22.3459, -17.2473, -2.0834, 0.9783), 312.0, 57827.0),
    ("transition_670_600", R670, R600, (5.3197, -1.4836), (19.0957, -9.8672),
     (9.9839, -4.9324), 143.0, 57827.0),
    ("transition_600_400", R600, R400, (11.2494, -8.0298), (39.7027, -32.6166),
     (22.3512, -18.5856), 143.0, 57827.0),
    ("upper_mantle_400_220", R400, R220, (7.1089, -3.8045), (20.3926, -12.2569),
     (8.9496, -4.4597), 143.0, 57827.0),
    ("lvz_220_80", R220, R80, *_LID, 80.0, 57827.0),
    ("lid_80_moho", R80, R_MOHO, *_LID, 600.0, 57827.0),
    ("lower_crust", R_MOHO, R_MIDDLE_CRUST, (2.9,), (6.8,), (3.9,), 600.0, 57827.0),
    ("upper_crust", R_MIDDLE_CRUST, np.inf, (2.6,), (5.8,), (3.2,), 600.0, 57827.0),
]
LAYER_INDEX = {name: i for i, (name, *_) in enumerate(LAYERS)}
OUTER_CORE = LAYER_INDEX["outer_core"]


def _poly(c, x):
    out = np.zeros_like(x)
    for k, a in enumerate(c):
        out = out + a * x ** k
    return out


def _dpoly(c, x):
    out = np.zeros_like(x)
    for k, a in enumerate(c[1:], start=1):
        out = out + k * a * x ** (k - 1)
    return out


def layer_of_radius(r):
    """PREM layer index of radius ``r`` (m), SPECFEM's ``(r_bottom, r_top]`` rule."""
    r = np.asarray(r, dtype=np.float64)
    tops = np.array([L[2] for L in LAYERS])
    return np.minimum(np.searchsorted(tops, r, side="left"), len(LAYERS) - 1)


def prem_iso(r, layer=None, *, one_crust: bool = False):
    """``dict(rho, vp, vs, drho_dr, Qmu, Qkappa)`` of isotropic PREM at radius ``r`` (m),
    SI (kg/m³, m/s, kg/m⁴). ``layer`` (same shape) picks each point's layer;
    by default it is the layer the radius falls in."""
    r = np.asarray(r, dtype=np.float64)
    layer = layer_of_radius(r) if layer is None else np.asarray(layer)
    x = r / EARTH_R
    out = {k: np.zeros_like(r) for k in ("rho", "vp", "vs", "drho_dr", "Qmu", "Qkappa")}
    for i, (name, _, _, rho, vp, vs, qmu, qk) in enumerate(LAYERS):
        sel = layer == i
        if not sel.any():
            continue
        if one_crust and name == "lower_crust":
            rho, vp, vs = LAYERS[-1][3:6]
        xs = x[sel]
        out["rho"][sel] = 1000.0 * _poly(rho, xs)
        out["drho_dr"][sel] = 1000.0 * _dpoly(rho, xs) / EARTH_R
        out["vp"][sel] = 1000.0 * _poly(vp, xs)
        out["vs"][sel] = 1000.0 * _poly(vs, xs)
        out["Qmu"][sel] = qmu
        out["Qkappa"][sel] = qk
    return out


def _layers_and_radii(mesh, one_crust: bool = False):
    """``(layer (E,), r (E, n, n, n))``: each element's PREM layer and its nodes' radii
    where 1-D models are read -- a stretched mesh's spherical ones (``r_ref``), as
    SPECFEM evaluates its models before adding topography and ellipticity. Refuses a
    mesh whose elements cross a discontinuity of the PREM evaluated (``one_crust``: the
    crust is one layer) -- but for the faces a Moho stretching moved (``r_ref`` is the
    radius after it; the crust's and the 80 km faces), where SPECFEM keeps each node's
    radius inside its element's layer, as here."""
    if "r_ref" in mesh.labels and "prem_layer" in mesh.labels:
        layer, r = np.asarray(mesh.labels["prem_layer"]), np.asarray(mesh.labels["r_ref"])
        if mesh.n_order % 2 == 0:     # the anchors' radii before the stretching
            a = [0, mesh.n_order // 2, mesh.n_order]
            ra = r[:, a][:, :, a][:, :, :, a].reshape(len(r), -1)
            shape = mesh.labels.get("earth_shape")
            _refuse_crossings(layer, ra, one_crust=one_crust, tol=1.0,
                              moho_stretched=(getattr(shape, "moho", None) is not None
                                              or not mesh.labels.get("honors_moho", True)))
        return layer, r
    r = torch.sqrt(mesh.x_e ** 2 + mesh.y_e ** 2 + mesh.z_e ** 2).detach().cpu().double().numpy()
    return layer_of_elements(mesh, one_crust=one_crust), r


#: the layers whose bottom is a discontinuity in rho, vp or vs; 600, 771 km, the D''
#: top and 80 km are continuous in isotropic PREM
_FIRST_ORDER = ("inner_core", "outer_core", "d_double_prime", "transition_670_600",
                "upper_mantle_400_220", "lvz_220_80", "lower_crust", "upper_crust")


def _crossings(layer, r, one_crust: bool, tol: float, moho_stretched: bool = False):
    """``(E,)`` bool: the elements (``layer (E,)``, their anchors' radii ``r (E, k)``)
    reaching more than ``tol`` metres past a discontinuity of their layer; with
    ``one_crust`` the crust is one layer, the Moho to the surface (the lower crust takes
    the upper crust's values, so 15 km deep is no discontinuity). ``moho_stretched``: the
    crust layers' faces and the 80 km face are where a Moho stretching put them, unchecked."""
    tops = np.array([L[2] for L in LAYERS])
    bots = np.array([L[1] for L in LAYERS])
    lc, uc = LAYER_INDEX["lower_crust"], LAYER_INDEX["upper_crust"]
    if one_crust:
        tops[lc], bots[uc] = tops[uc], bots[lc]
    over_top = r.max(1) - tops[layer] > tol
    over_bot = bots[layer] - r.min(1) > tol
    if moho_stretched:
        crust = np.isin(layer, [lc, uc])
        over_top &= ~crust & (layer != LAYER_INDEX["lvz_220_80"])
        over_bot &= ~crust
    return (over_top | over_bot) & np.isin(layer, [LAYER_INDEX[n] for n in _FIRST_ORDER])


def _refuse_crossings(layer, r, *, one_crust: bool, tol: float, moho_stretched: bool = False):
    """Refuse a mesh with :func:`_crossings`."""
    bad = _crossings(layer, r, one_crust, tol, moho_stretched)
    if bad.any():
        e = int(np.flatnonzero(bad)[0])
        hint = ("; its crust is one layer -- evaluate PREM with one_crust=True"
                if not one_crust and not _crossings(layer, r, True, tol).any() else "")
        raise ValueError(f"element {e} (anchor radii {r[e].min():.0f}-{r[e].max():.0f} m) "
                         f"crosses a PREM discontinuity: the mesh does not honour it{hint}")


def layer_of_elements(mesh, *, tol: float = 1.0, one_crust: bool = False):
    """``(E,)`` PREM layer of each element of a spherical mesh, from its 27 anchor
    nodes (the Q2 control points, which lie on the spheres even where the GLL
    nodes between them stray by the geometry error): the layer of their mean
    radius. Refuses an element whose anchors reach more than ``tol`` metres past a
    discontinuity of its layer -- a mesh that does not honour it. ``one_crust``: PREM
    with one crust (SPECFEM's ``ONE_CRUST``), whose 15 km depth is no discontinuity, so
    a crust element may span both crust layers (a one-layer crust from the Moho up, as
    SPECFEM meshes such models, takes the layer of its anchors' mean radius). On a mesh
    that does not honour PREM's Moho (``labels['honors_moho']`` false: SPECFEM's
    fictitious crust faces) the crust's and the 80 km faces are not checked."""
    A = mesh.control_xyz if mesh.n_order % 2 == 0 else torch.stack(
        [mesh.x_e, mesh.y_e, mesh.z_e], -1)
    r = torch.linalg.vector_norm(A, dim=-1).flatten(1).detach().cpu().double().numpy()
    layer = layer_of_radius(r.mean(1))
    _refuse_crossings(layer, r, one_crust=one_crust, tol=tol,
                      moho_stretched=not mesh.labels.get("honors_moho", True))
    return layer


def prem_on_mesh(mesh, *, one_crust: bool = False):
    """``dict(rho, kappa, mu, qmu, layer)`` of isotropic PREM at every GLL node
    ``(E, n, n, n)`` (``mu``, ``kappa`` at 1 Hz, ``qmu`` 0 in the fluid), each element
    in its own layer, its radius kept inside the layer as SPECFEM keeps it. A mesh with a
    one-layer crust needs ``one_crust``."""
    layer, r = _layers_and_radii(mesh, one_crust)
    lay = np.broadcast_to(layer[:, None, None, None], r.shape)
    # SPECFEM evaluates a node of a layer inside that layer (get_model.F90 pushes the
    # radius to [rmin * 1.000001, rmax * 0.999999]): a face node a curved element
    # puts past its discontinuity still takes its own layer's value there
    bot = np.array([L[1] for L in LAYERS])[lay]
    top = np.minimum(np.array([L[2] for L in LAYERS]), EARTH_R)[lay]
    r = np.clip(r, bot * 1.000001, top * 0.999999)
    p = prem_iso(r, lay, one_crust=one_crust)
    mu = p["rho"] * p["vs"] ** 2
    kappa = p["rho"] * p["vp"] ** 2 - 4.0 / 3.0 * mu
    t = lambda a: torch.as_tensor(a, dtype=mesh.x_e.dtype, device=mesh.x_e.device)
    return {"rho": t(p["rho"]), "kappa": t(kappa), "mu": t(mu), "qmu": t(p["Qmu"]),
            "layer": layer}


#: transversely isotropic PREM between 220 km and the Moho (both layers): vpv, vph,
#: vsv, vsh (km/s) and eta, polynomials in x = r / R (SPECFEM's model_prem_aniso)
_TI = {"vpv": (0.8317, 7.2180), "vph": (3.5908, 4.6172), "vsv": (5.8582, -1.4678),
       "vsh": (-1.0839, 5.7176), "eta": (3.3687, -2.4778)}
TI_LAYERS = (LAYER_INDEX["lvz_220_80"], LAYER_INDEX["lid_80_moho"])


def prem_ti(r, layer=None, *, one_crust: bool = False):
    """Transversely isotropic PREM: ``dict(rho, vpv, vph, vsv, vsh, eta, Qmu, Qkappa)``
    (SI) at radius ``r`` (m); isotropic (``vph = vpv``, ``vsh = vsv``, ``eta = 1``)
    outside 220 km to the Moho, where it is :func:`prem_iso`."""
    r = np.asarray(r, dtype=np.float64)
    layer = layer_of_radius(r) if layer is None else np.asarray(layer)
    p = prem_iso(r, layer, one_crust=one_crust)
    out = {"rho": p["rho"], "vpv": p["vp"].copy(), "vph": p["vp"].copy(),
           "vsv": p["vs"].copy(), "vsh": p["vs"].copy(), "eta": np.ones_like(r),
           "Qmu": p["Qmu"], "Qkappa": p["Qkappa"]}
    sel = np.isin(layer, TI_LAYERS)
    if sel.any():
        x = r[sel] / EARTH_R
        for k, c in _TI.items():
            out[k][sel] = _poly(c, x) * (1.0 if k == "eta" else 1000.0)
    return out


def prem_ti_on_mesh(mesh, *, one_crust: bool = False):
    """Transversely isotropic PREM on every GLL node, as :func:`prem_on_mesh`:
    ``dict(rho, kappa, mu, kappah, muh, eta, qmu, layer, tiso)`` with ``kappa``, ``mu``
    the vertical moduli (``ρ(vpv² − 4/3 vsv²)``, ``ρ vsv²``), ``kappah``, ``muh`` the
    horizontal ones, ``eta``, and ``tiso`` ``(E,)`` the elements of the two TI layers
    (220 km to the Moho) -- pass ``transverse=`` those to :meth:`GlobeSEM3D.build`.
    A mesh with a one-layer crust needs ``one_crust``."""
    layer, r = _layers_and_radii(mesh, one_crust)
    lay = np.broadcast_to(layer[:, None, None, None], r.shape)
    bot = np.array([L[1] for L in LAYERS])[lay]
    top = np.minimum(np.array([L[2] for L in LAYERS]), EARTH_R)[lay]
    r = np.clip(r, bot * 1.000001, top * 0.999999)
    p = prem_ti(r, lay, one_crust=one_crust)
    rho = p["rho"]
    out = {"rho": rho, "kappa": rho * (p["vpv"] * p["vpv"] - 4.0 / 3.0 * p["vsv"] * p["vsv"]),
           "mu": rho * p["vsv"] * p["vsv"],
           "kappah": rho * (p["vph"] * p["vph"] - 4.0 / 3.0 * p["vsh"] * p["vsh"]),
           "muh": rho * p["vsh"] * p["vsh"], "eta": p["eta"], "qmu": p["Qmu"]}
    t = lambda a: torch.as_tensor(a, dtype=mesh.x_e.dtype, device=mesh.x_e.device)
    out = {k: t(v) for k, v in out.items()}
    out["layer"] = layer
    out["tiso"] = np.isin(layer, TI_LAYERS)
    return out

