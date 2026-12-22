"""Every field an FD equation declares ``supports_source`` excites a wave.

A source in a field that the step only accumulates and never reads back (the
integrated strains of DASMu) used to be accepted and to record zeros at every
other cell.  Here each declared source field of each registered FD class is
driven alone, eager on the CPU, and something must arrive one or two cells away.
"""
import numpy as np
import pytest
import torch

from sweep.equations import equation_classes
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

from conftest import ricker

NT, DT, DH = 8, 1.0e-3, 10.0
SHAPE = {2: (12, 14), 3: (8, 8, 8)}
VALUES = {"vp": 2200.0, "v": 2200.0, "vp0": 2200.0, "vs": 1200.0, "vs0": 1200.0, "rho": 2100.0, "z": 4.6e6,
          "Q": 60.0, "Qp": 60.0, "Qs": 40.0}
SOURCES = {name: [f.name for f in cls.FIELD_SPECS if f.supports_source]
           for name, cls in equation_classes(method="fd").items()}


def _models(names, shape):
    depth = torch.linspace(0.0, 1.0, shape[0]).view(-1, *[1] * (len(shape) - 1)).expand(*shape)
    return [(VALUES[n] * (1 + 0.1 * depth) if n in VALUES else 0.02 + 0.05 * depth).contiguous() for n in names]


@pytest.mark.parametrize("name", [n for n, fields in SOURCES.items() if fields])
def test_every_declared_source_field_excites_a_wave(name):
    cls = equation_classes(method="fd")[name]
    receivers = [f.name for f in cls.FIELD_SPECS if f.supports_receiver and not f.internal]
    silent = []
    for field in SOURCES[name]:
        eq = cls(spatial_order=2, device="cpu", backend="torch")
        shape = SHAPE[eq.ndim]
        prop = PropTorch(eq, shape=shape, dh=DH, dt=DT, nt=NT, abcn=2, dev="cpu", impl="eager",
                         source_type=[field], receiver_type=receivers,
                         eager_options=EagerOptions(use_compile=False))
        at = [n // 2 for n in reversed(shape)]                          # (x, [y,] z)
        around = [[c + (i == axis) for i, c in enumerate(at)] for axis in range(eq.ndim)]
        around.append([c + 1 for c in at])
        with torch.no_grad():
            d = prop(torch.tensor(ricker(NT, DT, 25.0, 0.004)), np.array([at]), np.array([around]),
                     models=_models(list(eq.models), shape))
        assert torch.isfinite(d).all()
        if not float(d.abs().max()) > 0:
            silent.append(field)
    assert not silent, f"{name}: a source in {silent} reaches no other cell"
