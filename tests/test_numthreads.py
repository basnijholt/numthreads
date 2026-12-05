"""Tests for numthreads."""

from __future__ import annotations

import ctypes
import os
import platform
import runpy
import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest

import numthreads
from numthreads import THREAD_CONTROL_ENV_VARS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@pytest.fixture(autouse=True)
def _clean_thread_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in THREAD_CONTROL_ENV_VARS:
        # Record the original state even if the variable was already absent.
        monkeypatch.setenv(var, "1")
        monkeypatch.delenv(var)


def _thread_settings() -> list[str | None]:
    return [os.environ.get(var) for var in THREAD_CONTROL_ENV_VARS]


@pytest.mark.parametrize(
    "setter", [numthreads.set_num_threads, numthreads.set], ids=["function", "alias"]
)
@pytest.mark.parametrize("overwrite", [True, False])
def test_set_num_threads(setter: Callable[..., None], *, overwrite: bool) -> None:
    setter(2, overwrite=overwrite)
    assert _thread_settings() == ["2"] * len(THREAD_CONTROL_ENV_VARS)

    setter(4, overwrite=overwrite)
    assert _thread_settings() == ["4" if overwrite else "2"] * len(
        THREAD_CONTROL_ENV_VARS,
    )


@pytest.mark.parametrize("overwrite", [True, False])
def test_num_threads(monkeypatch: pytest.MonkeyPatch, *, overwrite: bool) -> None:
    monkeypatch.setenv(THREAD_CONTROL_ENV_VARS[0], "7")
    original = _thread_settings()

    with numthreads.num_threads(2, overwrite=overwrite):
        assert _thread_settings() == [
            "2" if overwrite or value is None else value for value in original
        ]

    assert _thread_settings() == original


def test_num_threads_restores_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(THREAD_CONTROL_ENV_VARS[0], "7")
    original = _thread_settings()
    msg = "boom"
    with pytest.raises(RuntimeError, match=msg), numthreads.num_threads(2):
        raise RuntimeError(msg)
    assert _thread_settings() == original


@pytest.fixture
def _real_openmp() -> Iterator[None]:
    try:
        numthreads._load_omp_library()
    except OSError as exc:
        if platform.system() == "Linux":
            raise
        pytest.skip(str(exc))

    original = numthreads.omp_get_max_threads()
    try:
        yield
    finally:
        numthreads.omp_set_num_threads(original)


@pytest.mark.usefixtures("_real_openmp")
def test_real_openmp() -> None:
    numthreads.omp_set_num_threads(4)
    assert numthreads.omp_get_max_threads() == 4
    assert numthreads.omp_get_num_threads() == 1

    numthreads.omp_set_num_threads(2, overwrite=False)
    assert numthreads.omp_get_max_threads() == 4

    with numthreads.omp_num_threads(2):
        assert numthreads.omp_get_max_threads() == 2
    assert numthreads.omp_get_max_threads() == 4

    with numthreads.omp_num_threads(2, overwrite=False):
        assert numthreads.omp_get_max_threads() == 4
    assert numthreads.omp_get_max_threads() == 4

    msg = "boom"
    with pytest.raises(RuntimeError, match=msg), numthreads.omp_num_threads(2):
        raise RuntimeError(msg)
    assert numthreads.omp_get_max_threads() == 4


@pytest.mark.parametrize(
    ("system", "lib_name"),
    [
        ("Linux", "libgomp.so.1"),
        ("Darwin", "libomp.dylib"),
        ("Windows", "libiomp5md.dll"),
    ],
)
def test_load_omp_library(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    lib_name: str,
) -> None:
    cdll = Mock()
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert numthreads._load_omp_library() is cdll.return_value
    cdll.assert_called_once_with(lib_name)


def test_load_omp_library_unsupported_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "FreeBSD")
    with pytest.raises(
        NotImplementedError, match="Unsupported operating system: FreeBSD"
    ):
        numthreads._load_omp_library()


def test_load_omp_library_missing_library(monkeypatch: pytest.MonkeyPatch) -> None:
    error = OSError("missing library")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(ctypes, "CDLL", Mock(side_effect=error))
    with pytest.raises(OSError, match=r"Error loading libgomp\.so\.1") as exc:
        numthreads._load_omp_library()
    assert exc.value.__cause__ is error


def test_omp_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Mock()
    library.omp_get_num_threads.return_value = 1
    library.omp_get_max_threads.return_value = 4
    load_library = Mock(return_value=library)
    monkeypatch.setattr(numthreads, "_load_omp_library", load_library)

    numthreads.omp_set_num_threads(2, overwrite=False)
    with numthreads.omp_num_threads(2, overwrite=False):
        pass
    load_library.assert_not_called()

    assert numthreads.omp_get_num_threads() == 1
    assert library.omp_get_num_threads.restype is ctypes.c_int
    assert numthreads.omp_get_max_threads() == 4
    assert library.omp_get_max_threads.restype is ctypes.c_int

    msg = "boom"
    with pytest.raises(RuntimeError, match=msg), numthreads.omp_num_threads(2):
        raise RuntimeError(msg)
    assert library.omp_set_num_threads.argtypes == [ctypes.c_int]
    assert library.omp_set_num_threads.restype is None
    assert library.omp_set_num_threads.call_args_list == [call(2), call(4)]


def test_print_current_thread_counts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, *rest = THREAD_CONTROL_ENV_VARS
    monkeypatch.setenv(first, "4")
    numthreads.print_current_thread_counts()
    assert capsys.readouterr().out.splitlines() == [
        f"{first}: 4",
        *(f"{var}: Not set" for var in rest),
    ]


@pytest.mark.parametrize(
    ("system", "prefix"), [("Linux", "export "), ("Windows", "$env:")]
)
def test_cli_set(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    system: str,
    prefix: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["numthreads", "4"])
    monkeypatch.setattr(platform, "system", lambda: system)
    numthreads.main()
    assert capsys.readouterr().out.strip().split(" ; ") == [
        f"{prefix}{var}='4'" for var in THREAD_CONTROL_ENV_VARS
    ]


def test_cli_get(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["numthreads", "get"])
    runpy.run_path(numthreads.__file__, run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        f"{var}: Not set" for var in THREAD_CONTROL_ENV_VARS
    ]


def test_cli_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["numthreads"])
    with pytest.raises(SystemExit) as exc:
        numthreads.main()
    assert exc.value.code == 0
    assert "usage: numthreads" in capsys.readouterr().out


@pytest.mark.parametrize("arg", ["invalid", "0", "-2"])
def test_cli_rejects_invalid_counts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arg: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["numthreads", arg])
    with pytest.raises(SystemExit) as exc:
        numthreads.main()
    assert exc.value.code == 2
    assert "n must be a positive integer or 'get'" in capsys.readouterr().err


def test_pytest_addoption() -> None:
    parser = Mock(spec=pytest.Parser)
    numthreads.pytest_addoption(parser)
    parser.addoption.assert_called_once()
    args, kwargs = parser.addoption.call_args
    assert args == ("--numthreads",)
    assert kwargs["action"] == "store"
    assert kwargs["type"] is int
    assert kwargs["default"] is None
    assert "Numba" in kwargs["help"]


@pytest.mark.parametrize(("option", "expected"), [(None, None), (2, "2")])
def test_pytest_configure(option: int | None, expected: str | None) -> None:
    config = Mock(spec=pytest.Config)
    config.getoption.return_value = option
    numthreads.pytest_configure(config)
    config.getoption.assert_called_once_with("--numthreads")
    assert _thread_settings() == [expected] * len(THREAD_CONTROL_ENV_VARS)
