"""Phase 4 (v18) — src/nox.py 단위 검사: 집합 감사, LHV, 15 % O2 보정."""

import cantera as ct
import numpy as np
import pytest

from src import nox


@pytest.fixture(scope="module")
def gas():
    return ct.Solution("gri30.yaml")


def test_sets_audit(gas):
    d = nox.describe_sets(gas)
    assert len(d["zeldovich"]) == 3
    assert len(d["prompt"]) >= 1
    assert len(d["idx_141"]) == 1                      # [141] 이 존재하고
    assert d["idx_141"][0] not in d["n_chemistry"]     # N 화학이 아니다
    eqs = gas.reaction_equations()
    for j in d["prompt"]:
        assert "N2" in eqs[j]


def test_lhv_values(gas):
    # 문헌 대략값 (298 K, H2O 기체): CH4 ≈ 50.0, CO ≈ 10.1, H2 ≈ 120 MJ/kg.
    # 메커니즘 자신의 열역학이므로 ±1 % 로만 본다.
    assert nox.lhv_mass(gas, "CH4") == pytest.approx(50.0e6, rel=0.01)
    assert nox.lhv_mass(gas, "CO") == pytest.approx(10.1e6, rel=0.01)
    assert nox.lhv_mass(gas, "H2") == pytest.approx(120.0e6, rel=0.01)


def test_ppm_correction(gas):
    names = gas.species_names
    X = np.zeros(gas.n_species)
    # 건조 기준 O2 15 % → 보정계수 1
    X[names.index("H2O")] = 0.2
    X[names.index("O2")] = 0.15 * 0.8
    X[names.index("NO")] = 100e-6 * 0.8
    X[names.index("N2")] = 1 - X.sum()
    assert nox.ppm_15o2_dry(X, names) == pytest.approx(100.0, rel=1e-12)


def test_efficiency_complete_and_none(gas):
    g = ct.Solution("gri30.yaml")
    g.set_equivalence_ratio(0.6, "CH4", "O2:1, N2:3.76"); Yin = np.array(g.Y)
    e = nox.efficiency(gas, Yin, Yin)                 # 전혀 안 탐
    assert e["eta_CO"] == pytest.approx(0.0, abs=1e-15)
    g.TP = 300, ct.one_atm; g.equilibrate("HP")
    e = nox.efficiency(gas, np.array(g.Y), Yin)
    # φ=0.6 HP 평형 (1666 K): 해리 CO/H2 가 작아 η ≈ 0.9999.
    # 주의: φ=1.0 평형에서는 해리 때문에 η_H2 = 0.955 다 (v18 결정 4 의 전제 문제 — 파일럿 보고).
    assert e["eta_H2"] > 0.999


def test_eta_star_limits(gas):
    """v18.1 η*: 안 탄 냉분기 ≈ 0, 출구가 그 온도의 평형이면 = 1."""
    for phi in (0.6, 1.0, 1.4):
        g = ct.Solution("gri30.yaml"); g.TP = 300, ct.one_atm
        g.set_equivalence_ratio(phi, "CH4", "O2:1, N2:3.76"); Yin = np.array(g.Y)
        if phi <= 1.0:
            e = nox.efficiency(gas, Yin, Yin, T_out=300.0)
            assert abs(e["eta_star_H2"]) < 1e-6
        g.equilibrate("HP")
        e = nox.efficiency(gas, np.array(g.Y), Yin, T_out=g.T)
        assert e["eta_star_H2"] == pytest.approx(1.0, abs=1e-6)
