"""HyperCap: MILP-based expansion planning for multi-carrier
energy grids.
"""
from importlib.metadata import PackageNotFoundError, version

from .run import run_full_job

try:
    __version__ = version("hypercap")
except PackageNotFoundError:  # package is not installed
    __version__ = "0.0.0"

__all__ = ["run_full_job", "__version__"]
