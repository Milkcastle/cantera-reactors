"""Phase 2 CSTR 구현 검증 (지시서 v8 §3.1–3.3, §6).

여기서 고정하는 것은 **구현이 옳다는 근거**다. 물리 결과(τ_ext, S-curve)는
`run_phase2.py` 의 산출물이고, 이 파일은 그 산출물이 서 있는 바닥을 검사한다.
"""

from __future__ import annotations

import cantera as ct
import numpy as np
import pytest

from src.cstr import (PRESSURE_COEFF, STATUS_EXT, STATUS_LIT, build_cstr,
                      cstr_rhs, solve_cstr)
from src.mech import ONE_ATM, make_gas

T_IN = 300.0
PHI = 1.0


# --------------------------------------------------------------------------
# 해석적 RHS — 적분기 자신의 도함수와 교차검증
# --------------------------------------------------------------------------
# 규율 §5-1 은 파생량을 출력격자 유한차분으로 계산하는 것을 금지한다. 따라서
# `cstr_rhs()` 는 손으로 유도한 보존식이다 (src/cstr.py 상단). 그 유도가 맞는지
# 확인하는 방법은 **유한차분이 아니라** `ReactorNet.get_derivative(1)` — 적분기가
# 자기 상태벡터에 대해 들고 있는 도함수 — 와 대조하는 것이다. 두 경로가
# 대수적으로 독립이므로(하나는 내 손유도, 하나는 Cantera 내부 구현) 일치는
# 의미가 있다.
def test_cstr_rhs_matches_integrator_derivative():
    tau = 1e-3
    b = build_cstr(T_IN, ONE_ATM, PHI, tau)
    r, net, mfc = b["reactor"], b["net"], b["mfc"]

    worst_T = worst_Y = 0.0
    print("\n[RHS] 해석적 손유도 vs ReactorNet.get_derivative(1)")
    for t in (1e-6, 1e-5, 1e-4, 1e-3):
        net.advance(t)
        dT, dY = cstr_rhs(r, float(mfc.mass_flow_rate), b["Y_in"], b["h_in"])
        d = np.asarray(net.get_derivative(1))
        names = [net.component_name(i) for i in range(net.n_vars)]
        iT = [i for i, n in enumerate(names) if n.endswith("temperature")][0]
        rel_T = abs(dT - d[iT]) / max(abs(d[iT]), 1e-30)
        rels = []
        for sp in ("OH", "CH4", "CO", "H2O"):
            i = [k for k, n in enumerate(names) if n.endswith(sp)][0]
            k = r.phase.species_index(sp)
            rels.append(abs(dY[k] - d[i]) / max(abs(d[i]), 1e-30))
        worst_T = max(worst_T, rel_T)
        worst_Y = max(worst_Y, max(rels))
        print(f"      t={t:.1e}  dT/dt rel={rel_T:.3e}  "
              f"max dY/dt rel={max(rels):.3e}")
    print(f"      최악: dT/dt {worst_T:.3e}, dY/dt {worst_Y:.3e}")
    assert worst_T < 1e-5, f"dT/dt 상대차 {worst_T:.3e}"
    assert worst_Y < 1e-4, f"dY/dt 상대차 {worst_Y:.3e}"


# --------------------------------------------------------------------------
# v8 §6-1 — 질량 기준 τ 가 표류하지 않는가
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tau", [1.0, 1e-2, 1e-3])
def test_mass_based_tau_is_exact(tau):
    """`mass_flow_rate` 를 상수로 두면 실효 τ 가 표류한다. 갱신형이므로 정확해야."""
    s = solve_cstr(T_IN, ONE_ATM, PHI, tau, eps=1e-6, H=100.0)
    rel = abs(s.tau_actual - tau) / tau
    print(f"\n[τ] 지정 {tau:.3e} s, 실측 m/mdot {s.tau_actual:.6e} s, "
          f"상대차 {rel:.3e}")
    assert rel < 1e-12, f"τ 상대차 {rel:.3e}"


# --------------------------------------------------------------------------
# v8 §6-2 — PressureController 가 정상상태에서 목표압을 유지하는가
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tau", [1.0, 1e-2, 1e-3])
def test_pressure_control_holds_at_steady_state(tau):
    s = solve_cstr(T_IN, ONE_ATM, PHI, tau, eps=1e-6, H=100.0)
    assert s.status == STATUS_LIT, f"status={s.status}"
    rel = abs(s.P_ss - ONE_ATM) / ONE_ATM
    print(f"\n[P] τ={tau:.1e} s: 목표 {ONE_ATM:.2f} Pa, 실측 {s.P_ss:.2f} Pa, "
          f"상대차 {rel:.3e}  (K_v={PRESSURE_COEFF:g})")
    assert rel < 1e-8, f"dP/P = {rel:.3e}"


# --------------------------------------------------------------------------
# v8 §6-3 — 질량 기준 τ 와 부피 기준 τ 는 다르다 (혼동 방지)
# --------------------------------------------------------------------------
def test_mass_and_volume_based_tau_differ_materially():
    """둘을 혼동하면 τ 가 7배 틀린다. 그 사실 자체를 테스트로 고정한다."""
    tau = 1e-3
    b = build_cstr(T_IN, ONE_ATM, PHI, tau)
    b["net"].initialize()          # FlowDevice 는 net 초기화 전에 유량을 못 준다
    mdot = float(b["mfc"].mass_flow_rate)
    tau_vol = b["reactor"].volume / (mdot / b["inlet_gas"].density)
    ratio = tau_vol / tau
    print(f"\n[τ 정의] 질량기준 {tau:.3e} s vs 부피기준 {tau_vol:.3e} s "
          f"-> {ratio:.3f}배")
    assert ratio > 3.0, "두 정의가 실질적으로 달라야 한다 (밀도 변화 때문)"


# --------------------------------------------------------------------------
# P2-G2 예비 — τ = 1 s 에서 평형 온도에 근접하는가
# --------------------------------------------------------------------------
def test_G2_large_tau_approaches_equilibrium():
    s = solve_cstr(T_IN, ONE_ATM, PHI, 1.0, eps=1e-6, H=100.0)
    g = make_gas(T_IN, ONE_ATM, PHI)
    g.equilibrate("HP")
    d = abs(s.T_ss - g.T)
    print(f"\n[P2-G2] τ=1 s: T_ss={s.T_ss:.3f} K, equilibrate('HP')={g.T:.3f} K, "
          f"|ΔT|={d:.3f} K (기준 10 K)")
    assert s.status == STATUS_LIT
    assert d < 10.0, f"|ΔT| = {d:.3f} K"


# --------------------------------------------------------------------------
# 이진 판정이 실제로 두 쪽 다 나오는가 (게이트가 아니라 배관 검사)
# --------------------------------------------------------------------------
def test_status_classification_covers_both_sides():
    lit = solve_cstr(T_IN, ONE_ATM, PHI, 1e-3, eps=1e-6, H=100.0)
    ext = solve_cstr(T_IN, ONE_ATM, PHI, 1e-5, eps=1e-6, H=100.0)
    print(f"\n[분류] τ=1e-3 -> {lit.status} (T_ss={lit.T_ss:.1f} K), "
          f"τ=1e-5 -> {ext.status} (T_ss={ext.T_ss:.1f} K)")
    assert lit.status == STATUS_LIT
    assert ext.status == STATUS_EXT


# --------------------------------------------------------------------------
# 건전성 — 원소 보존(A4)과 질량분율 합(A5) 이 CSTR 에서도 성립
# --------------------------------------------------------------------------
def test_cstr_conservation_A4_A5():
    """원소 보존은 **혼합 형태**로 검사한다 (표준 규칙 §5-5, v9 §1).

    `elem_err_max`는 상대오차가 아니라 **여유비** |ΔZ| / (atol + rtol·Z0)다.
    1.0 미만이면 통과. 순수 상대오차를 쓰면 혼합물에 없는 원소(Ar, Z0~1e-34)에서
    절대 편차 1e-34가 상대오차 83.5로 보고된다 — 그것이 v9 §1의 개정 이유다.
    """
    s = solve_cstr(T_IN, ONE_ATM, PHI, 1e-3, eps=1e-6, H=100.0)
    print(f"\n[A4/A5] 원소 여유비 최대 {s.elem_err_max:.3e} (기준 1.0), "
          f"절대 편차 최대 {s.elem_abs_dev_max:.3e}, atol={s.elem_atol_used:.0e}, "
          f"|ΣY−1| 최대 {s.sumY_dev_max:.3e} (기준 1e-8)")
    print(f"        검사 제외 원소: {s.elem_excluded or '없음'}")
    assert s.elem_err_max < 1.0, f"여유비 {s.elem_err_max:.3e}"
    assert s.sumY_dev_max < 1e-8


# --------------------------------------------------------------------------
# v8 §1 — nox_converged 는 '정상상태 수렴'이지 '평형 근접'이 아니다
# --------------------------------------------------------------------------
def test_nox_convergence_and_equilibrium_proximity_are_different():
    """작은 τ 에서 NO 는 정상상태에 도달해도 평형에는 한참 못 미친다.

    이 둘을 뒤섞으면 Phase 4 의 물리(NO 는 kinetically limited)를 놓친다.
    """
    s = solve_cstr(T_IN, ONE_ATM, PHI, 1e-3, eps=1e-6, H=100.0)
    print(f"\n[NOx] τ=1e-3: R_nox={s.R_nox:.3e}, nox_converged={s.nox_converged}, "
          f"X_NO/X_NO_eq={s.X_NO_over_eq:.4e}")
    assert np.isfinite(s.X_NO_over_eq)
    # 정상상태 수렴 여부와 평형 근접도가 같은 값이 아님을 명시적으로 고정
    assert not (s.nox_converged and abs(s.X_NO_over_eq - 1.0) < 1e-3), \
        "정상상태 수렴을 평형 근접으로 읽으면 안 된다"


# --------------------------------------------------------------------------
# Phase 3 후속 ③ — 소염 규칙 적용 조건 (ΔT_pot > EXT_POT_FACTOR · EXT_DT)
# --------------------------------------------------------------------------
def test_extinction_rule_active_for_fresh_inlet_only():
    """신선 유입(300 K)에서는 규칙이 켜지고, 거의 다 탄 유입에서는 꺼진다.

    꺼진 경우 붕괴 조기 종료 없이 지평 끝까지 적분해 R < eps 로 수렴해야 한다
    (Phase 3 D3 1단에서 실측된 오작동의 회귀 검사).
    """
    import cantera as ct
    import numpy as np
    from src import cstr as C
    from src.mech import make_gas

    g = make_gas(1600.0, ct.one_atm, 1.0)
    r = ct.IdealGasConstPressureReactor(g, energy="on", clone=True)
    net = ct.ReactorNet([r]); net.rtol = 1e-10; net.atol = 1e-18
    net.advance(6.0e-4)                       # 점화 이후, 대부분 탄 상태
    T_up, Y_up = float(r.phase.T), np.array(r.phase.Y)

    s = C.solve_cstr(T_up, ct.one_atm, 1.0, 5.0e-5, init_TPY=None,
                     inlet_TPY=(T_up, ct.one_atm, Y_up))
    assert s.dT_pot < C.EXT_POT_FACTOR * C.EXT_DT
    assert not s.ext_rule_active
    assert s.status in (C.STATUS_LIT, C.STATUS_COLD)
    assert s.R_final < 1e-4

    s0 = C.solve_cstr(300.0, ct.one_atm, 1.0, 1e-3)
    assert s0.ext_rule_active and s0.dT_pot > 1000.0
