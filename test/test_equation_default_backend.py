"""Every FD equation class builds on PyTorch by default.

``Acoustic1st`` used to default to ``backend='jax'``, alone among the classes:
``Acoustic1st(device=...)`` raised ``ModuleNotFoundError: No module named
'jax'`` wherever jax is not installed.
"""
import inspect

import pytest
import torch

import sweep.equations as E

CLASSES = sorted(set(E.equation_classes(method="fd").values()), key=lambda c: c.__name__)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_default_backend_is_torch(cls):
    backend = inspect.signature(cls.__init__).parameters.get("backend")
    assert backend is not None and backend.default == "torch"
    eq = cls(device=torch.device("cpu"))        # must not need jax
    assert eq.backend == "torch"
