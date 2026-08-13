"""RPD manipulation tasks for IsaacLab.

Imports all task sub-modules so that gymnasium environments are registered
when this package is imported.
"""

from .pick_cube import *  # noqa: F401, F403
from .push_cube import *  # noqa: F401, F403
from .pull_cube import *  # noqa: F401, F403
from .stack_cube import *  # noqa: F401, F403
from .lift_cube_simple import *  # noqa: F401, F403
