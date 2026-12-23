"""The grid-edge halo wall of the eager first-order steps.

The compiled kernels never step the outermost ``so // 2`` cells of the grid, so
every field stays zero there.  A first-order class with
``FirstOrderEquation.HALO_WALL_IN_STEP`` passes its ``halo_keep`` mask
(``WaveEquation._halo_keep_for``) to its step, which zeroes the velocities
outside it after the velocity half step and the stresses after the stress half
step: the cells inside then see what the compiled kernels see.

The wall is a product with the boolean mask, not ``torch.where``: the values
and the gradient are the same, and uncompiled it costs about a third of the
time forward and a tenth backward (one kernel each way instead of a select and
a scatter of the gradient).
"""


def halo_wall(keep, *fields):
    """``fields`` with every cell outside ``keep`` zeroed (a tuple; unchanged
    when ``keep`` is None, as on the JAX backend)."""
    if keep is None:
        return fields
    return tuple(f * keep for f in fields)
