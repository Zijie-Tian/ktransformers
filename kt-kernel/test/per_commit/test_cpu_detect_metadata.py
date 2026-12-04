# SPDX-License-Identifier: Apache-2.0

import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

CPU_DETECT_PATH = Path(__file__).resolve().parents[2] / "python" / "_cpu_detect.py"
SPEC = importlib.util.spec_from_file_location(
    "kt_cpu_detect_metadata_under_test",
    CPU_DETECT_PATH,
)
assert SPEC is not None and SPEC.loader is not None
cpu_detect = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cpu_detect
SPEC.loader.exec_module(cpu_detect)


def test_initialize_reports_loaded_extension_variant(monkeypatch):
    extension = SimpleNamespace(__cpu_variant__="avx512_bf16")
    monkeypatch.setattr(cpu_detect, "detect_cpu_features", lambda: "amx")
    monkeypatch.setattr(cpu_detect, "load_extension", lambda _variant: extension)

    loaded, variant = cpu_detect.initialize()

    assert loaded is extension
    assert variant == "avx512_bf16"


def test_initialize_rejects_extension_newer_than_host(monkeypatch):
    extension = SimpleNamespace(__cpu_variant__="amx")
    monkeypatch.setattr(cpu_detect, "detect_cpu_features", lambda: "avx512_bf16")
    monkeypatch.setattr(cpu_detect, "load_extension", lambda _variant: extension)

    try:
        cpu_detect.initialize()
    except RuntimeError as error:
        assert "requires a newer CPU ISA" in str(error)
    else:
        raise AssertionError("AMX extension must be rejected on an AVX512-BF16 host")


@pytest.mark.parametrize("machine", ["aarch64", "arm64"])
def test_native_arm_variant(monkeypatch, machine):
    monkeypatch.setattr(cpu_detect.platform, "machine", lambda: machine)
    monkeypatch.delenv("KT_KERNEL_CPU_VARIANT", raising=False)
    monkeypatch.setattr(cpu_detect, "load_extension", lambda variant: SimpleNamespace(__cpu_variant__=variant))
    assert cpu_detect.initialize()[1] == "aarch64"


def test_arm_rejects_x86_override(monkeypatch):
    monkeypatch.setattr(cpu_detect.platform, "machine", lambda: "aarch64")
    monkeypatch.setenv("KT_KERNEL_CPU_VARIANT", "avx2")
    with pytest.raises(RuntimeError, match="x86 kernel"):
        cpu_detect.detect_cpu_features()


@pytest.mark.parametrize("detected,loaded", [("aarch64", "avx2"), ("avx512_bf16", "aarch64")])
def test_rejects_other_architecture(detected, loaded):
    with pytest.raises(RuntimeError, match="architecture mismatch"):
        cpu_detect._validate_loaded_variant(detected, loaded)


def test_arm_search_ignores_extensions_for_other_abis(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu_detect, "__file__", str(tmp_path / "_cpu_detect.py"))
    (tmp_path / "kt_kernel_ext.cpython-38-other-abi.so").touch()
    (tmp_path / "_kt_kernel_ext_avx2.so").touch()
    with pytest.raises(ImportError, match="No native AArch64"):
        cpu_detect.load_extension("aarch64")

    native = tmp_path / ("kt_kernel_ext" + importlib.machinery.EXTENSION_SUFFIXES[0])
    native.touch()
    with pytest.raises(ImportError) as error:
        cpu_detect.load_extension("aarch64")
    # The dynamic loader identifies the empty native file that was selected.
    assert str(native) in str(error.value)
