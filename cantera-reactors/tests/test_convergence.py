"""수렴 관련 앵커 — A9-1, A9-2, A10.

전부 Phase 3 대상이다. 개정 v2 §8-1의 지시대로 **인터페이스와 테스트 스텁만**
만들어 두고 구현은 Phase 3에서 한다. 스텁은 skip으로 표시되며, 무엇을 어떤
숫자로 판정할지가 이미 코드에 박혀 있다 (규율 ③: 코드를 짜기 전에 앵커를 박는다).
"""

from __future__ import annotations

import pytest

from src import pfr


# --------------------------------------------------------------------------
# 스텁이 정말 스텁인지 — 이 테스트는 지금 실행된다
# --------------------------------------------------------------------------
def test_pfr_stubs_raise_not_implemented():
    """Phase 3 구현 전에 실수로 호출되면 조용히 틀린 값을 주지 않고 즉시 터진다."""
    import cantera as ct
    gas = ct.Solution("gri30.yaml")
    with pytest.raises(NotImplementedError):
        pfr.integrate_pfr_z(gas, mdot=1e-3, area=1e-4, z_end=0.1)
    with pytest.raises(NotImplementedError):
        pfr.axial_map_from_batch(None, None, 1e-3, 1e-4)
    with pytest.raises(NotImplementedError):
        pfr.n_cstr_series(gas, mdot=1e-3, area=1e-4, z_end=0.1, n=100)


# --------------------------------------------------------------------------
# A9-1 — 궤적 일치 (순수 ODE 문제)
# --------------------------------------------------------------------------
@pytest.mark.skip(reason="Phase 3에서 구현 (v2 §7.2, §8-1). 현재는 인터페이스 스텁")
def test_A9_1_pfr_trajectory_matches_batch():
    """z 도메인 PFR(scipy Radau)의 **조성-체류시간** 궤적이 정압 배치
    반응기(Cantera CVODES)와 상대오차 < 1e-6로 일치할 것.

    이것은 시간 도메인 적분기와 공간 도메인 적분기의 교차검증이다.
    v1의 A9(정압 배치를 두 번 돌려 비교)는 항등식이라 폐기됐다.

    판정: 공통 체류시간 격자에서 T와 주요종 질량분율의 상대오차 < 1e-6.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A9-2 — 축 좌표 매핑 (별개의 구적 정확도 문제)
# --------------------------------------------------------------------------
@pytest.mark.skip(reason="Phase 3에서 구현 (v2 §7.2, §8-1). 현재는 인터페이스 스텁")
def test_A9_2_axial_mapping_quadrature():
    """z(t) = ∫ u dt 매핑의 상대오차 < 1e-4.

    A9-1과 **반드시 분리해서** 판정한다. 궤적 ODE가 맞아도 구적이 틀릴 수
    있고 그 반대도 가능하므로, 하나로 묶으면 어느 쪽이 틀렸는지 알 수 없다.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A10 — N-CSTR 수렴차수
# --------------------------------------------------------------------------
@pytest.mark.skip(reason="Phase 3에서 구현 (v2 §7.2, §8-1). 현재는 인터페이스 스텁")
def test_A10_ncstr_convergence_order():
    """N=100→200→400→800에서 출구온도 오차비 e(2N)/e(N) ∈ [0.40, 0.60].

    **기준 해는 A9-1의 z 도메인 해로 한다** (v2 §7.2). 시간 도메인 배치 해를
    기준으로 삼으면 두 오차가 섞인다.

    "N을 키우니 값이 안 변하더라"는 수렴 증거가 아니다. 잘못 구현된 직렬
    CSTR도 어떤 틀린 값으로 수렴할 수 있다. 차수가 이론값 1차와 맞아야 한다.
    """
    raise NotImplementedError
