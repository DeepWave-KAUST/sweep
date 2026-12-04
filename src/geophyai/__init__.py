import sys
import warnings

import sweep

warnings.warn(
    "the 'geophyai' package name is deprecated; import 'sweep' instead "
    "(same modules, e.g. 'from sweep.propagator import PropTorch'). "
    "The old name still works.",
    DeprecationWarning, stacklevel=2,
)

sys.modules['geophyai'] = sweep
