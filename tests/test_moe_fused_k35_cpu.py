"""CPU checks for the K3.5 routed experts of the fused MoE half-layer; these are not GPU validation."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUANT = ROOT / "exllamav3/exllamav3_ext/quant"
CPP = ROOT / "tests/moe_fused/k35_check.cpp"
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


def build_and_run(headers, output):
    if not CXX:
        pytest.skip("no C++ compiler (set CXX)")
    sanitize = [] if sys.platform == "win32" else ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    subprocess.run([CXX, "-std=c++17", "-O1", *sanitize, "-I", str(headers), str(CPP), "-o", str(output)],
                   check=True, capture_output=True, text=True)
    return subprocess.run([str(output)], capture_output=True, text=True,
                          env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})


def test_k35_windows_and_bounds(tmp_path):
    result = build_and_run(QUANT, tmp_path / "check.exe")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "K3.5 CHECK OK" in result.stdout


@pytest.mark.parametrize("old,new", [
    ("(g8 & 1) ? 0 : 16", "(g8 & 1) ? 16 : 0"),
    ("(x >> 6) & 0xffffu", "(x >> 5) & 0xffffu"),
    ("(7 * g8) >> 1", "(7 * g8 + 1) >> 1"),
])
def test_k35_oracle_rejects_broken_indexing(tmp_path, old, new):
    source = (QUANT / "exl3_moe_fused_idx.h").read_text(encoding="utf-8")
    assert source.count(old) == 1
    (tmp_path / "exl3_moe_fused_idx.h").write_text(source.replace(old, new), encoding="utf-8")
    result = build_and_run(tmp_path, tmp_path / "mutant.exe")
    assert result.returncode != 0, "corrupted extraction escaped the check"


@pytest.fixture
def policy():
    # The pure policy helpers, without importing torch or the HIP extension.
    tree = ast.parse((ROOT / "exllamav3/modules/moe_fused.py").read_text(encoding="utf-8"))
    wanted = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("_bits_code", "_fractional_k_reason"))
              or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "K35")]
    assert len(wanted) == 3
    namespace = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "policy", "exec"), namespace)

    def experts(k, count):
        return SimpleNamespace(**{key: [SimpleNamespace(inner=SimpleNamespace(K=k)) for _ in range(count)]
                                  for key in ("gates", "ups", "downs")})

    def model(routed, shared):
        m = experts(routed, 3)
        m.shared_experts = experts(shared, 1)
        return m

    return SimpleNamespace(**namespace), model


def test_bits_code(policy):
    ns, _ = policy
    assert ns._bits_code(3.5) == ns.K35 == 35
    assert ns._bits_code(3) == 3
    assert ns._bits_code(2.5) is None


def test_k35_routed_experts_are_accepted(policy):
    ns, model = policy
    assert ns._fractional_k_reason(model(3.5, 7)) is None
    assert ns._fractional_k_reason(model(3, 7)) is None


@pytest.mark.parametrize("routed,shared", [(2.5, 7), (3, 3.5), (3.5, 3.5)])
def test_other_fractional_widths_fall_back(policy, routed, shared):
    ns, model = policy
    assert "fractional K" in ns._fractional_k_reason(model(routed, shared))


def test_one_expert_of_another_width_falls_back(policy):
    ns, model = policy
    m = model(3.5, 7)
    m.ups[2].inner.K = 3
    assert "fractional K" in ns._fractional_k_reason(m)
