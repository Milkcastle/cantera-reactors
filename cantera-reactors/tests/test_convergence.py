"""수렴 관련 앵커 — A9-1a/1b/1c, A9-2, A9-3, A10.

전부 Phase 3 대상이다. 개정 v3 §8의 지시대로 **이름과 docstring만 갱신**하고
구현하지 않는다. 스텁은 skip으로 표시되며, 무엇을 어떤 숫자로 판정할지가 이미
코드에 박혀 있다 (규율 ③: 코드를 짜기 전에 앵커를 박는다).

--------------------------------------------------------------------------
v3 §7.2 — 기존 A9-1 철회
--------------------------------------------------------------------------
v2 §7.2의 A9-1("조성-체류시간 궤적이 점별 상대오차 < 1e-6")은 **철회**됐다.
지시서 오류였다. 이유:

    점화를 포함하는 궤적에서 점별 비교는 적분기 일치도가 아니라 **조건수**를
    측정한다. 점화 전후로 조성은 시간에 지수적으로 민감하므로, 두 적분기의
    τ_ign이 상대오차 1e-9만 달라도 τ_ign 근방의 **같은 시각**에서 Y는 O(1)만큼
    다르다. 즉 적분기가 완벽해도 실패할 수 있는 기준이었다.

대체: **진행 변수(progress variable) c 로 재매개변수화**한다.

    c = (Y_CH4,0 - Y_CH4) / (Y_CH4,0 - Y_CH4,eq)

두 해를 시간이 아니라 c로 매개변수화하고
c ∈ {0.01, 0.02, 0.05, 0.1, 0.2, ..., 0.9, 0.95, 0.99} 에서 비교한다.
점화 시각의 미세한 차이가 상쇄되고 **궤적의 모양**만 남는다 (flamelet 관행).

c 매칭 보간은 고차(CubicSpline 또는 PCHIP)로 하고, **보간 오차가 판정값을
지배하지 않음을 별도로 확인**한다 (출력점 밀도 2배에서 판정값 불변).

기준 완화가 아니라 **비교 대상을 잘못 지정한 것을 고치는 것**이므로,
naive 점별 오차(A9-1c)는 게이트 없이 **반드시 보고**한다 (규율 ④).
"""

from __future__ import annotations

import pytest

from src import pfr

# 진행 변수 c의 비교 지점 (v3 §2)
C_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
          0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

PHASE3 = "Phase 3에서 구현 (v3 §7.2, §8). 현재는 인터페이스 스텁"


# --------------------------------------------------------------------------
# Phase 3 구현 후 (v17): 스텁 검사를 RHS 단위 검사로 교체
# --------------------------------------------------------------------------
def test_z_rhs_matches_cvodes_time_derivative():
    """u·dy/dz (z 도메인 손유도 RHS) == Cantera 정압 반응기의 dy/dt.

    단위 검사일 뿐 A9 가 아니다 — A9 는 **적분된 궤적**을 비교한다.
    1600 K 유입 상태와, 그 상태를 0.5 ms 진행시킨 반응 중 상태 두 곳에서 본다.
    """
    import cantera as ct
    import numpy as np
    from src.mech import make_gas
    g = make_gas(1600.0, ct.one_atm, 1.0)
    for t_adv in (1e-7, 5e-4):
        r = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
        net = ct.ReactorNet([r]); net.rtol = 1e-10; net.atol = 1e-18
        net.advance(t_adv)     # get_derivative 는 적분 시작 후에만 유효 (t=0 은 nan)
        ph = r.phase
        T, Y = ph.T, np.array(ph.Y)
        d_all = np.array(net.get_derivative(1))
        names = [net.component_name(i) for i in range(net.n_vars)]
        iT = [i for i, n in enumerate(names) if n.endswith("temperature")][0]
        iY = [names.index(f"{net.reactors[0].name}: {sp}") if f"{net.reactors[0].name}: {sp}" in names
              else [i for i, n in enumerate(names) if n.endswith(": " + sp)][0]
              for sp in ph.species_names]
        d = np.concatenate(([np.nan, d_all[iT]], d_all[iY]))
        rhs = pfr._ZRHS(ct.Solution("gri30.yaml"), ph.P, 1.0)
        y = np.concatenate(([T], Y, [0.0]))
        f = rhs(0.0, y)
        u = 1.0 / f[-1]
        assert abs(u * f[0] - d[1]) <= 1e-8 * abs(d[1]) + 1e-6
        # get_derivative(1) 은 CVODES 의 보간 다항식 도함수(dky)라 정확한 RHS 가
        # 아니다 — 적분기 정확도 수준으로만 일치한다 (실측: 작은 성분에서 상대
        # 1.2e-4, 절대 1.6e-10). 그래서 **척도 기준**으로 판정한다. 부호·인자
        # 오류는 O(1) 이므로 이 문턱에서도 구별력이 있다.
        scale = np.max(np.abs(d[2:]))
        err = np.max(np.abs(u * f[1:-1] - d[2:])) / scale
        print(f"  t={t_adv:.0e}: dT rel {abs(u*f[0]-d[1])/abs(d[1]):.2e}, "
              f"dY max/scale {err:.2e} (scale {scale:.3e} 1/s)")
        assert err < 1e-6


# --------------------------------------------------------------------------
# A9-1a — 진행변수 c 매칭 비교                                    [gate]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A9_1a_progress_variable_match():
    """z 도메인 PFR(scipy Radau)과 정압 배치(Cantera CVODES)를 진행변수 c로
    매개변수화해 비교한다.

    gate:
      - T 상대오차 < 1e-5
      - Y_i > 1e-6 인 종의 상대오차 < 1e-4

    c 매칭은 CubicSpline/PCHIP으로 하고, 출력점 밀도 2배에서 판정값이
    변하지 않음을 함께 확인한다 (보간 오차가 판정을 지배하면 안 된다).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A9-1b — 오차의 수렴성                                           [gate]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A9_1b_error_converges_with_tolerance():
    """양쪽 rtol을 1e-10 → 1e-12로 조였을 때 A9-1a의 오차가 **5배 이상 감소**.

    **이것이 A9의 핵심이다.** 정식화 버그는 tolerance를 조여도 줄지 않고,
    이산화 오차는 줄어든다. 오차의 절대 크기보다 **오차가 수렴하는가**가
    진짜 판정이다 (A10의 수렴차수 논리와 같다).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A9-1c — naive 점별 비교                            [diagnostic, 게이트 아님]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A9_1c_naive_pointwise_diagnostic():
    """시간축 점별 최대 상대오차와 **그 발생 위치**를 보고한다.

    diagnostic: 진행을 막지 않는다. 그러나 규율 ④에 따라 **반드시 보고**한다.
    이 값이 크게 나오는 것 자체가 v3 §2의 조건수 논증을 뒷받침하는 데이터다.
    최대 오차가 점화 전선 근방에서 발생하는지 위치를 함께 남긴다.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A9-2 — 축 좌표 매핑 (별개의 구적 정확도 문제)                    [gate]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A9_2_axial_mapping_quadrature():
    """z(t) = ∫ u dt 매핑의 상대오차 < 1e-4.

    A9-1과 **반드시 분리해서** 판정한다. 궤적 ODE가 맞아도 구적이 틀릴 수
    있고 그 반대도 가능하므로, 하나로 묶으면 어느 쪽이 틀렸는지 알 수 없다.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A9-3 — 두 정식화의 점화 지연 일치                                [gate]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A9_3_ignition_delay_agreement():
    """z 도메인 해와 시간 도메인 해의 τ_ign 상대오차 < 1e-4.

    τ_ign은 스칼라라 조건수 문제가 없다. A9-1a(궤적 모양)와 A9-3(사건 시각)을
    나눠 보면, 불일치가 모양에서 오는지 시각에서 오는지 구분된다.
    τ는 Phase 1과 같은 해석적 dT/dt 기준(τ₁)을 쓴다 (v3 §5-1).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# A10 — N-CSTR 수렴차수                                            [gate]
# --------------------------------------------------------------------------
@pytest.mark.skip(reason=PHASE3)
def test_A10_ncstr_convergence_order():
    """N=100→200→400→800에서 출구온도 오차비 e(2N)/e(N) ∈ [0.40, 0.60].

    **기준 해는 A9-1a의 z 도메인 해로 한다** (v2 §7.2). 시간 도메인 배치 해를
    기준으로 삼으면 두 오차가 섞인다.

    "N을 키우니 값이 안 변하더라"는 수렴 증거가 아니다. 잘못 구현된 직렬
    CSTR도 어떤 틀린 값으로 수렴할 수 있다. 차수가 이론값 1차와 맞아야 한다.
    """
    raise NotImplementedError
