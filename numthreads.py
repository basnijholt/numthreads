"""Set thread counts for OpenBLAS, MKL, OpenMP, NumExpr, Accelerate, and Numba."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import platform
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

    import pytest

__all__ = [
    "THREAD_CONTROL_ENV_VARS",
    "__version__",
    "main",
    "num_threads",
    "omp_get_max_threads",
    "omp_get_num_threads",
    "omp_num_threads",
    "omp_set_num_threads",
    "print_current_thread_counts",
    "pytest_addoption",
    "pytest_configure",
    "pytest_load_initial_conftests",
    "set",
    "set_num_threads",
]

__version__ = "0.7.0"

THREAD_CONTROL_ENV_VARS = [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
]


def set_num_threads(n: int = 1, *, overwrite: bool = True) -> None:
    """Set the number of threads via environment variables.

    - ``"OPENBLAS_NUM_THREADS"`` for OpenBLAS
    - ``"MKL_NUM_THREADS"`` for MKL (Intel Math Kernel Library)
    - ``"OMP_NUM_THREADS"`` for OMP (OpenMP)
    - ``"NUMEXPR_NUM_THREADS"`` for NumExpr
    - ``"VECLIB_MAXIMUM_THREADS"`` for Accelerate (macOS)
    - ``"NUMBA_NUM_THREADS"`` for Numba

    Set these variables before importing the relevant libraries, such as NumPy.
    For OpenMP, use ``omp_set_num_threads`` after import.

    Parameters
    ----------
    n
        Number of threads to set.
    overwrite
        If true, overwrite the existing value.

    """
    for var in THREAD_CONTROL_ENV_VARS:
        if overwrite or var not in os.environ:
            os.environ[var] = str(n)


set = set_num_threads  # noqa: A001


@contextlib.contextmanager
def num_threads(n: int = 1, *, overwrite: bool = True) -> Generator[None, None, None]:
    """Context manager to set and then restore thread number settings."""
    original_settings = {var: os.environ.get(var) for var in THREAD_CONTROL_ENV_VARS}

    set_num_threads(n, overwrite=overwrite)

    try:
        yield
    finally:
        for var, value in original_settings.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


def _load_omp_library() -> ctypes.CDLL:
    """Loads the OpenMP library based on the operating system."""
    system = platform.system()

    if system == "Darwin":
        lib_name = "libomp.dylib"
    elif system == "Linux":
        lib_name = "libgomp.so.1"
    elif system == "Windows":
        lib_name = "libiomp5md.dll"
    else:
        msg = f"Unsupported operating system: {system}"
        raise NotImplementedError(msg)

    try:
        return ctypes.CDLL(lib_name)
    except OSError as e:
        msg = f"Error loading {lib_name}. Make sure OpenMP is installed."
        raise OSError(msg) from e


def omp_set_num_threads(num_threads: int, *, overwrite: bool = True) -> None:
    """Set the thread limit for future OpenMP parallel regions.

    This overrides ``OMP_NUM_THREADS`` even after the runtime is loaded.

    Parameters
    ----------
    num_threads
        Number of threads to set.
    overwrite
        If true, overwrite the existing value.

    """
    if overwrite:
        omp_lib = _load_omp_library()
        omp_lib.omp_set_num_threads.argtypes = [ctypes.c_int]
        omp_lib.omp_set_num_threads.restype = None
        omp_lib.omp_set_num_threads(num_threads)


def omp_get_max_threads() -> int:
    """Return the configured upper bound for the next OpenMP parallel region.

    This value is controlled by ``omp_set_num_threads`` or ``OMP_NUM_THREADS``.
    """
    omp_lib = _load_omp_library()
    omp_lib.omp_get_max_threads.restype = ctypes.c_int
    return int(omp_lib.omp_get_max_threads())


def omp_get_num_threads() -> int:
    """Return the current OpenMP region's thread count (1 outside a region).

    Use ``omp_get_max_threads`` for the configured limit instead.
    """
    omp_lib = _load_omp_library()
    omp_lib.omp_get_num_threads.restype = ctypes.c_int
    return int(omp_lib.omp_get_num_threads())


@contextlib.contextmanager
def omp_num_threads(
    num_threads: int,
    *,
    overwrite: bool = True,
) -> Generator[None, None, None]:
    """Temporarily set and then restore the OpenMP thread limit.

    With ``overwrite=False``, leave OpenMP untouched.
    """
    if not overwrite:
        yield
        return

    original_num_threads = omp_get_max_threads()
    omp_set_num_threads(num_threads)

    try:
        yield
    finally:
        omp_set_num_threads(original_num_threads)


def print_current_thread_counts() -> None:
    """Prints the current values of the thread control environment variables."""
    for var in THREAD_CONTROL_ENV_VARS:
        value = os.environ.get(var, "Not set")
        print(f"{var}: {value}")


def main() -> None:
    """Command-line interface."""
    description = (
        "Set thread counts for OpenBLAS, MKL, OMP, NumExpr, Accelerate, and Numba."
        " Usage: Run `numthreads <number>` to print the export commands."
        " On Unix-like systems (Linux, macOS, WSL), use `eval $(numthreads <number>)`"
        " in your shell to apply these settings."
        " On Windows, in PowerShell, use `Invoke-Expression $(numthreads <number>)`."
    )
    parser = argparse.ArgumentParser(prog="numthreads", description=description)
    parser.add_argument(
        "n",
        help="Number of threads to set or use 'get' to display current settings.",
    )
    args = parser.parse_args(args=None if sys.argv[1:] else ["--help"])

    if args.n == "get":
        print_current_thread_counts()
        return

    invalid_n = "n must be a positive integer or 'get'"
    try:
        n = int(args.n)
    except ValueError:
        parser.error(invalid_n)
    if n < 1:
        parser.error(invalid_n)

    prefix = "$env:" if platform.system() == "Windows" else "export "
    print(" ; ".join(f"{prefix}{var}='{n}'" for var in THREAD_CONTROL_ENV_VARS))


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the --numthreads option to the pytest command line."""
    parser.addoption(
        "--numthreads",
        action="store",
        default=None,
        type=int,
        help=(
            "Number of threads to set for OpenBLAS, MKL, OMP, NumExpr, "
            "Accelerate, and Numba"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Set the number of threads based on the --numthreads option."""
    # Fallback when a conftest loads the plugin via pytest_plugins.
    numthreads = config.getoption("--numthreads")
    if numthreads is not None:
        set_num_threads(numthreads)


def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    """Set thread counts before pytest imports the initial conftest files."""
    numthreads = early_config.known_args_namespace.numthreads
    if numthreads is not None:
        set_num_threads(numthreads)


if __name__ == "__main__":
    main()
