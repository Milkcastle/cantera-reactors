"""물리적 검증 앵커 (지시서 §2).

Phase 0 범위: A1-A6.
A7-A11은 해당 Phase에서 이 파일에 추가한다.

각 앵커는 독립 테스트 함수이며, 판정에 쓰인 **실제 숫자**를 항상 출력한다
(`pytest -s`로 확인 가능). 실패 시 assert 메시지에도 측정값을 남긴다.
"""

from __future__ import annotations

import cantera as ct
import numpy as np
import pytest

from src.batch import STATUS_IGNITED, ignition_delay, integrate_batch
from src.mech import (DEFAULT_MECH, ONE_ATM, PHASE0_ATOL, PHASE0_RTOL,
                      Y_MIN_TOL, Y_SUM_TOL, make_gas)
from src.settings import ADOPTED_ATOL, ADOPTED_MAX_STEPS, ADOPTED_RTOL

# 공통 앵커 조건: 화학양론 CH4-공기, 298.15 K, 1 atm
T0_STD = 298.15
P0_STD = ONE_ATM
PHI_STD = 1.0

# A6/A4/A5 적분 조건: 298 K에서는 10 s 안에 점화하지 않으므로 1600 K에서 출발
T0_HOT = 1600.0


# --------------------------------------------------------------------------
# A1 — 메커니즘 로드
# --------------------------------------------------------------------------
def test_A1_mechanism_inventory():
    gas = ct.Solution(DEFAULT_MECH)
    print(f"\n[A1] n_species={gas.n_species} n_reactions={gas.n_reactions} "
          f"n_elements={gas.n_elements} elements={gas.element_names}")
    assert gas.n_species == 53, f"n_species = {gas.n_species}, expected 53"
    assert gas.n_reactions == 325, f"n_reactions = {gas.n_reactions}, expected 325"
    assert gas.n_elements == 5, f"n_elements = {gas.n_elements}, expected 5"


# --------------------------------------------------------------------------
# A2 — 단열화염온도 (정압, HP)
# --------------------------------------------------------------------------
def test_A2_adiabatic_flame_temperature_HP():
    gas = make_gas(T0_STD, P0_STD, PHI_STD)
    h0 = gas.enthalpy_mass
    gas.equilibrate("HP")
    T_ad = gas.T
    print(f"\n[A2] T_ad(HP) = {T_ad:.1f} K  (기준 2180-2270 K), "
          f"P = {gas.P/ONE_ATM:.4f} atm, "
          f"dh/|h0| = {abs(gas.enthalpy_mass-h0)/max(abs(h0),1.0):.2e}")
    assert abs(gas.P - P0_STD) / P0_STD < 1e-9, "HP 평형인데 압력이 변했다"
    assert 2180.0 <= T_ad <= 2270.0, f"T_ad(HP) = {T_ad:.2f} K, expected 2180-2270 K"


# --------------------------------------------------------------------------
# A3 — 단열화염온도 (정적, UV)
# --------------------------------------------------------------------------
def test_A3_adiabatic_flame_temperature_UV():
    gas = make_gas(T0_STD, P0_STD, PHI_STD)
    v0 = gas.volume_mass
    gas.equilibrate("UV")
    T_ad = gas.T
    P_atm = gas.P / ONE_ATM
    print(f"\n[A3] T_ad(UV) = {T_ad:.1f} K (기준 2550-2650 K), "
          f"P_final = {P_atm:.3f} atm (기준 8-10 atm), "
          f"dv/v0 = {abs(gas.volume_mass-v0)/v0:.2e}")
    assert abs(gas.volume_mass - v0) / v0 < 1e-9, "UV 평형인데 비체적이 변했다"
    assert 2550.0 <= T_ad <= 2650.0, f"T_ad(UV) = {T_ad:.2f} K, expected 2550-2650 K"
    assert 8.0 <= P_atm <= 10.0, f"P_final = {P_atm:.3f} atm, expected 8-10 atm"


# --------------------------------------------------------------------------
# A4/A5/A6 공통 적분 (한 번만 돌리고 재사용)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def batch_10s():
    """1600 K, 1 atm, phi=1, 정압 단열, 10 s 적분."""
    gas = make_gas(T0_HOT, P0_STD, PHI_STD)
    return integrate_batch(gas, t_end=10.0, constant="P",
                           rtol=PHASE0_RTOL, atol=PHASE0_ATOL, n_out=400)


@pytest.fixture(scope="module")
def equil_HP_ref():
    """같은 초기 상태의 equilibrate('HP') 기준해."""
    gas = make_gas(T0_HOT, P0_STD, PHI_STD)
    gas.equilibrate("HP")
    return gas


# --------------------------------------------------------------------------
# A4 — 원소 보존
# --------------------------------------------------------------------------
def test_A4_element_conservation(batch_10s):
    errs = batch_10s.element_rel_error()
    print("\n[A4] 원소별 원자 몰수 상대오차 (기준 < 1e-10):")
    for el, e in errs.items():
        print(f"     {el:>3s}: n0={batch_10s.element_moles_start[el]:.10e} "
              f"n1={batch_10s.element_moles_end[el]:.10e}  rel_err={e:.3e}")
    for el in ("C", "H", "O", "N"):
        assert errs[el] < 1e-10, f"element {el}: rel_err = {errs[el]:.3e} >= 1e-10"


# --------------------------------------------------------------------------
# A5 — 질량분율 합
# --------------------------------------------------------------------------
def test_A5_mass_fraction_sum(batch_10s):
    max_err = float(np.max(batch_10s.Y_sum_err))
    min_Y = float(np.min(batch_10s.Y_min))
    print(f"\n[A5] max|sum(Y)-1| = {max_err:.3e} (기준 < {Y_SUM_TOL:.0e}), "
          f"min(Y) over all steps = {min_Y:.3e} (기준 >= {Y_MIN_TOL:.0e}), "
          f"n_output_steps = {len(batch_10s.t)}")
    assert max_err < Y_SUM_TOL, f"max|sum(Y)-1| = {max_err:.3e}"
    assert min_Y >= Y_MIN_TOL, f"min(Y) = {min_Y:.3e}"


# --------------------------------------------------------------------------
# A6 — 평형 수렴
# --------------------------------------------------------------------------
def test_A6_equilibrium_convergence_temperature(batch_10s, equil_HP_ref):
    T_batch = float(batch_10s.T[-1])
    T_eq = equil_HP_ref.T
    dT = abs(T_batch - T_eq)
    print(f"\n[A6-T] T_batch(10 s) = {T_batch:.4f} K, "
          f"T_equilibrate(HP) = {T_eq:.4f} K, |dT| = {dT:.4f} K (기준 < 2 K)")
    assert dT < 2.0, f"|dT| = {dT:.4f} K >= 2 K"


def test_A6_equilibrium_convergence_species(batch_10s, equil_HP_ref):
    """A6 종 판정 — 개정 v2 §7.1.

    v1의 두 문구는 모두 폐기됐다. §2의 'X>1e-3인 종만'은 문턱을 못 넘긴 종을
    기준에서 빼는 형태라 규율 ④와 모양이 같고, §3의 '주요 8종'은 X_eq=3.1e-15인
    CH4에 상대오차 1%를 요구한 오류였다.

    v2 판정식 — ODE tolerance와 같은 혼합 기준을 **53종 전체**에 적용:

        |X_kin - X_eq| < atol_X + rtol_X * X_eq      (atol_X=1e-12, rtol_X=1e-2)

    검사 대상이 10종에서 53종으로 넓어진다. 느슨해진 것이 아니라 옳아진 것이다.
    """
    ATOL_X, RTOL_X = 1e-12, 1e-2
    names = batch_10s.species_names
    X_b = batch_10s.X[-1, :]
    X_e = equil_HP_ref.X

    fails, worst_margin, worst_nm = [], 0.0, None
    for i in range(len(names)):
        diff = abs(X_b[i] - X_e[i])
        tol = ATOL_X + RTOL_X * X_e[i]
        margin = diff / tol                  # < 1 이면 통과
        if margin > worst_margin:
            worst_margin, worst_nm = margin, names[i]
        if diff >= tol:
            fails.append((names[i], diff, tol))

    print(f"\n[A6-X] 판정식 |X_kin - X_eq| < {ATOL_X:.0e} + {RTOL_X:.0e}*X_eq, "
          f"대상 {len(names)}종 (전체)")
    print(f"[A6-X] 가장 빠듯한 종: {worst_nm}, diff/tol = {worst_margin:.3e} "
          f"(1.0 미만이면 통과)")
    # 절대차 상위 8종은 통과 여부와 무관하게 항상 출력한다 (숨기지 않는다)
    order = sorted(range(len(names)), key=lambda i: -abs(X_b[i] - X_e[i]))[:8]
    print("[A6-X] 절대차 상위 8종:")
    for i in order:
        diff = abs(X_b[i] - X_e[i])
        tol = ATOL_X + RTOL_X * X_e[i]
        rel = diff / X_e[i] if X_e[i] > 0 else float("nan")
        print(f"     {names[i]:>6s}: kin={X_b[i]:.6e} eq={X_e[i]:.6e} "
              f"abs={diff:.3e} tol={tol:.3e} rel={rel:.3e} "
              f"{'PASS' if diff < tol else 'FAIL'}")

    assert not fails, (
        "A6 v2 판정식 위반: "
        + ", ".join(f"{nm} |Δ|={d:.3e} >= tol={t:.3e}" for nm, d, t in fails)
    )


# v1 §3의 '주요 8종 상대오차 < 1%' 테스트는 개정 v2 §7.1에 따라 삭제했다.
# 삭제 근거: CH4는 **반응물** 기준 주요종이지 **평형 조성** 기준 주요종이 아니다
# (X_eq = 3.14e-15). 위 test_A6_equilibrium_convergence_species의 혼합 기준이
# 53종 전체를 검사하므로 CH4도 여전히 판정 대상이다 — 빠진 종은 없다.


# --------------------------------------------------------------------------
# A7 — 점화 지연 스케일 (자릿수 앵커)
# --------------------------------------------------------------------------
def test_A7_ignition_delay_scale():
    """화학양론 CH4-공기, 1 atm, 1600 K, **정적 단열** → 3e-5 s < τ_ign < 3e-3 s."""
    r = ignition_delay(1600.0, ONE_ATM, 1.0, constant="V",
                       rtol=ADOPTED_RTOL, atol=ADOPTED_ATOL,
                       max_steps=ADOPTED_MAX_STEPS)
    print(f"\n[A7] status={r.status}  τ1={r.tau1:.4e} s  τ2={r.tau2:.4e} s  "
          f"τ3={r.tau3:.4e} s  ratio={r.tau_ratio:.4f}")
    print(f"[A7] ΔT_max={r.dT_max:.1f} K, max dT/dt={r.max_dTdt:.3e} K/s, "
          f"steps={r.n_steps}, τ1 국소 스텝폭/τ1={r.tau1_local_dt_over_tau:.2e}")
    assert r.status == STATUS_IGNITED, f"status = {r.status}: {r.message}"
    assert 3e-5 < r.tau1 < 3e-3, f"τ1 = {r.tau1:.4e} s, expected 3e-5..3e-3 s"


# --------------------------------------------------------------------------
# A7-def′ — τ1 ↔ τ3 일치 (v4 §1, §8.2)
# --------------------------------------------------------------------------
# v1의 A7-def(세 정의 factor 2)는 **게이트에서 철회**됐다. τ2(OH 최대)는
# τ1·τ3과 다른 물리량 — 라디칼 풀 완화 — 을 재기 때문이다. 서로 다른 것을 재는
# 두 양이 얼마나 가까운지를 진행 게이트로 삼는 것은 처음부터 잘못이었다.
#
# 규율 ⑥(반증 가능성 게이트)에 따른 A7-def′의 자격 심사:
#
#   (i) 실패 모드 — 이름이 있는 구체적 시나리오:
#       · τ1의 포물선 정밀화가 평탄하거나 이중 피크인 dT/dt에서 엉뚱한
#         꼭짓점을 잡는다
#       · τ3의 준위 교차 선형보간이 잘못된 구간을 집는다 (T가 비단조일 때)
#       · 적분기 내부 스텝이 점화 전선을 과소해상해 두 추출이 서로 다른
#         스텝으로 밀린다
#       · 물리: 유도기와 열방출 시간이 분리되지 않으면(T0 -> 단열화염온도)
#         400 K 상승 시점과 최대 기울기 시점이 실제로 벌어진다
#   (ii) 대수적 독립성 — τ1은 에너지식 RHS(도함수 정보)의 최댓값 위치,
#       τ3은 온도 궤적(상태 정보)의 준위 교차다. 한쪽이 다른 쪽의 정의나
#       선형결합으로 유도되지 않는다.
#   (iii) 구별력 — "τ 추출 구현이 옳다" vs "정밀화/보간/해상도 중 하나가
#       깨졌다"를 구별한다. 나아가 "유도기 ≫ 연소기" vs "둘이 병합됨"도
#       구별한다. 둘 다 이름 붙은 가설이다.
#
# 문턱 0.25는 **사전 등록된 잠정값**이다. 위반 시 문턱을 조정하지 않고
# §0-⑤ 재조사를 먼저 한다 (v4 §1).
A7DEF_PRIME_TOL = 0.25

A7DEF_PRIME_CASES = [
    (1000.0, 1.0, 1.0), (1000.0, 1.0, 0.5), (1600.0, 1.0, 1.0),
    (1600.0, 40.0, 1.5), (2200.0, 1.0, 0.5), (2200.0, 1.0, 1.5),
    (2200.0, 40.0, 1.5),
]


@pytest.mark.parametrize("T,P_atm,phi", A7DEF_PRIME_CASES)
def test_A7def_prime_tau3_matches_tau1(T, P_atm, phi):
    """게이트: |τ3/τ1 − 1| < 0.25 (status==ignited 이고 tau3_defined인 경우)."""
    r = ignition_delay(T, P_atm * ONE_ATM, phi, constant="V",
                       rtol=ADOPTED_RTOL, atol=ADOPTED_ATOL,
                       max_steps=ADOPTED_MAX_STEPS)
    assert r.status == STATUS_IGNITED, f"status = {r.status}: {r.message}"
    if not r.tau3_defined:
        pytest.skip(f"τ3 미정의 (ΔT_total = {r.dT_total:.1f} K < 400 K)")
    dev = abs(r.tau3 / r.tau1 - 1.0)
    print(f"\n[A7-def'] T={T:.0f} K P={P_atm:.0f} atm φ={phi}: "
          f"τ1={r.tau1:.6e} τ3={r.tau3:.6e} |τ3/τ1−1|={dev:.5f} "
          f"(기준 < {A7DEF_PRIME_TOL})")
    print(f"[A7-diag] τ2/τ1={r.tau2/r.tau1:.4f}  overshoot={r.oh_overshoot:.4f}  "
          f"tau_window_ratio={r.tau_window_ratio:.4f}  "
          f"τ_r={r.tau_r:.4e} (R²={r.tau_r_r2:.5f})  "
          f"τ_r/τ1={r.tau_r_over_tau1:.3f}")
    assert dev < A7DEF_PRIME_TOL, (
        f"|τ3/τ1 − 1| = {dev:.5f} >= {A7DEF_PRIME_TOL} "
        f"(τ1={r.tau1:.6e}, τ3={r.tau3:.6e}). "
        "문턱을 조정하지 말고 §0-⑤ 재조사를 먼저 하라."
    )


def test_ignition_status_guards_no_ignition():
    """미점화 케이스가 **숫자처럼 생긴 쓰레기**를 반환하지 않는지 (v2 §4, §7.3).

    800 K에서 t_max를 일부러 짧게 잡으면 점화하지 않는다. 이때
    naive `argmax(dT/dt)`는 예외 없이 노이즈 최댓값 인덱스를 반환한다.
    status 게이트가 그것을 막아야 한다.
    """
    r = ignition_delay(800.0, ONE_ATM, 1.0, constant="V",
                       t_max=1e-3, max_retries=1,
                       rtol=ADOPTED_RTOL, atol=ADOPTED_ATOL,
                       max_steps=ADOPTED_MAX_STEPS)
    print(f"\n[미점화] status={r.status}, ΔT_max={r.dT_max:.4f} K, "
          f"max dT/dt={r.max_dTdt:.3e} K/s, "
          f"argmax index={r.argmax_dTdt_index}/{r.n_points - 1}")
    print(f"[미점화] cond (i)={r.cond_i} (ii)={r.cond_ii} (iii)={r.cond_iii}")
    assert r.status != STATUS_IGNITED
    assert np.isnan(r.tau1) and np.isnan(r.tau2) and np.isnan(r.tau3), \
        "미점화인데 τ가 NaN이 아니다 — 쓰레기 값이 새어나간다"


# --------------------------------------------------------------------------
# A8 — 점화 지연 Arrhenius 선형성
# --------------------------------------------------------------------------
R_CAL = 1.98720425864083  # cal/(mol K)


@pytest.fixture(scope="module")
def arrhenius_1400_2000():
    """1400–2000 K, 1 atm, φ=1, 정적 단열에서 τ1을 7점 계산."""
    Ts = np.linspace(1400.0, 2000.0, 7)
    out = []
    for T in Ts:
        r = ignition_delay(float(T), ONE_ATM, 1.0, constant="V",
                           rtol=ADOPTED_RTOL, atol=ADOPTED_ATOL,
                           max_steps=ADOPTED_MAX_STEPS)
        out.append(r)
    return out


def test_A8_arrhenius_linearity_and_activation_energy(arrhenius_1400_2000):
    rs = arrhenius_1400_2000
    # v2 §7.3-4: 회귀에는 status == 'ignited'만 투입한다
    used = [r for r in rs if r.status == STATUS_IGNITED]
    excluded = [r for r in rs if r.status != STATUS_IGNITED]
    print(f"\n[A8] 계산 {len(rs)}점 중 회귀 투입 {len(used)}점, "
          f"제외 {len(excluded)}점")
    for r in excluded:
        print(f"     제외: T={r.T0:.0f} K status={r.status}")
    assert len(used) >= 5, f"회귀 가능한 점이 {len(used)}개뿐"

    invT = np.array([1.0 / r.T0 for r in used])
    lntau = np.array([np.log(r.tau1) for r in used])
    slope, intercept = np.polyfit(invT, lntau, 1)
    pred = slope * invT + intercept
    ss_res = float(np.sum((lntau - pred) ** 2))
    ss_tot = float(np.sum((lntau - lntau.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    Ea_kcal = slope * R_CAL / 1000.0   # slope = Ea/R [K]

    print(f"[A8] slope = Ea/R = {slope:.1f} K, R² = {r2:.6f} (기준 > 0.99), "
          f"Ea = {Ea_kcal:.2f} kcal/mol (기준 40–55)")
    for r in used:
        print(f"     T={r.T0:7.1f} K  1000/T={1000/r.T0:.4f}  "
              f"τ1={r.tau1:.5e} s  ln τ1={np.log(r.tau1):.4f}")

    assert r2 > 0.99, f"R² = {r2:.6f} <= 0.99"
    assert 40.0 <= Ea_kcal <= 55.0, f"Ea = {Ea_kcal:.2f} kcal/mol, expected 40–55"


def test_A6_root_cause_irreversible_reactions():
    """A6 CH4 편차의 근본 원인 규명 — 회귀 방지용으로 고정한다.

    논리: Cantera는 가역 반응의 역방향 속도상수를 열역학 평형상수에서
    계산한다. 따라서 모든 반응이 가역이면 상세균형에 의해 kinetic 시스템의
    유일한 정상상태는 열역학 평형이다. GRI-Mech 3.0에는 비가역 반응이
    16개 있고, 전부 C1-C3 탄화수소 경로에 있다. 이들을 끄면 53종 **전부**가
    평형과 1e-10 이내로 일치해야 한다.
    """
    gas = ct.Solution(DEFAULT_MECH)
    n_irrev = sum(1 for i in range(gas.n_reactions)
                  if not gas.reaction(i).reversible)
    print(f"\n[A6-RC] GRI-Mech 3.0 비가역 반응 수 = {n_irrev} / {gas.n_reactions}")
    assert n_irrev == 16, f"비가역 반응 {n_irrev}개, expected 16"

    ref = make_gas(T0_HOT, P0_STD, PHI_STD)
    ref.equilibrate("HP")
    X_e = ref.X

    g = make_gas(T0_HOT, P0_STD, PHI_STD)
    for i in range(g.n_reactions):
        if not g.reaction(i).reversible:
            g.set_multiplier(0.0, i)

    res = integrate_batch(g, t_end=10.0, constant="P",
                          rtol=1e-12, atol=1e-20, n_out=100)
    X_b = res.X[-1, :]

    worst = max(((abs(X_b[i] - X_e[i]) / X_e[i]), ref.species_name(i))
                for i in range(ref.n_species) if X_e[i] > 0)
    dT = abs(res.T[-1] - ref.T)
    print(f"[A6-RC] 비가역 16개 OFF: |dT| = {dT:.3e} K, "
          f"53종 최대 상대오차 = {worst[0]:.3e} ({worst[1]})")
    print("[A6-RC] 비교 — 비가역 ON일 때 최대 상대오차는 7.5e-1 (CH3CHO)")

    assert dT < 1e-6, f"|dT| = {dT:.3e} K"
    assert worst[0] < 1e-10, (
        f"비가역 반응을 껐는데도 {worst[1]}가 {worst[0]:.3e} 어긋난다 — "
        "비가역 반응 외의 원인이 있다는 뜻"
    )


# --------------------------------------------------------------------------
# 보조 검증: 상태 설정이 T, P를 오염시키지 않는가 (지시서 Phase 0 작업 2)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("T,P_atm,phi", [
    (298.15, 1.0, 0.5), (1000.0, 1.0, 1.0), (1600.0, 40.0, 1.5),
    (2200.0, 0.1, 0.7), (300.0, 20.0, 1.3),
])
def test_state_setting_no_leak(T, P_atm, phi):
    P = P_atm * ONE_ATM
    gas = make_gas(T, P, phi)
    assert abs(gas.T - T) < 1e-6
    assert abs(gas.P - P) / P < 1e-9
    # 당량비가 실제로 설정되었는지 역산으로 확인
    phi_back = gas.equivalence_ratio("CH4", "O2:1, N2:3.76")
    assert abs(phi_back - phi) / phi < 1e-9, f"phi_back = {phi_back}, want {phi}"
