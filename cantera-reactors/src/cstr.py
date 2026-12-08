"""CSTR — 정상상태, S-curve, 소염 (Phase 2, 지시서 v8).

--------------------------------------------------------------------------
설계 요지
--------------------------------------------------------------------------
* 반응기: `ct.IdealGasReactor` (부피 고정) + `MassFlowController` (입구)
  + `PressureController` (출구). 단열, 벽 없음.
* **체류시간은 질량 기준** τ = m_reactor / ṁ 로 정의한다. 밀도가 6배 이상
  변하므로 부피 기준 V/Q_in 과 크게 다르다 (v8 §6-3).
* `mfc.mass_flow_rate` 는 상수가 아니라 **매 시점 reactor.mass/τ 로 갱신**한다.
  상수로 두면 실효 τ 가 표류한다 (v8 §6-1).
* 정상상태 잔차는 **해석적 RHS** 에서만 얻는다 (규율 §5-1). 출력격자
  유한차분 금지. 아래 `cstr_rhs()` 가 손으로 유도한 보존식이다.
* **T 기반 정상상태 판정 금지** (v8 §6-15). 회분식에서 T 가 T_eq 를 비단조로
  넘는 것이 실측됐고(v6 §7.2), T 가 조성보다 먼저 수렴할 수 있다.

--------------------------------------------------------------------------
해석적 RHS 유도 (정적 부피 V, 단열, 벽 없음)
--------------------------------------------------------------------------
질량      : dm/dt = ṁ_in − ṁ_out
종        : d(m Y_k)/dt = ṁ_in Y_k,in − ṁ_out Y_k + V ω̇_k W_k
            => m dY_k/dt = ṁ_in (Y_k,in − Y_k) + V ω̇_k W_k
에너지    : dU/dt = ṁ_in h_in − ṁ_out h   (U = m u, 정적, 단열, 일 없음)
            u = u(T, Y), du = c_v dT + Σ_k u_k dY_k  (u_k = 질량기준 부분 내부에너지)
            정리하면
            m c_v dT/dt = ṁ_in (h_in − Σ_k u_k Y_k,in) − ṁ_out (pV/m)
                          − V Σ_k ū_k ω̇_k

마지막 식은 Cantera 문서의 IdealGasReactor 에너지식과 항별로 일치한다.
`tests/test_cstr.py` 가 이 RHS 를 `ReactorNet.get_derivative(1)` 과 대조한다
(유한차분이 아니라 적분기 자신의 도함수와의 교차검증이다).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cantera as ct
import numpy as np

from . import settings
from .mech import DEFAULT_FUEL, DEFAULT_OXIDIZER, DEFAULT_MECH, ONE_ATM, make_gas

# 상태 분류 (v8 §3.3). 이진 판정이다 — 온도 문턱으로 소염 위치를 잡지 않는다.
STATUS_LIT = "lit"
STATUS_EXT = "extinguished"          # 뜨거웠다가 붕괴
STATUS_COLD = "cold_steady"          # 뜨거운 적 없이 수렴한 냉분기
STATUS_MARGINAL = "marginal"         # R<eps 이나 성장 중 (한계 안정 의심)
STATUS_OSC = "oscillatory"           # 진동 정상상태 (Hopf)
STATUS_INDET = "indeterminate"
STATUS_FAIL = "integrator_failure"

# 성장 검사 (v10 §2-(a)). 원문은 순수 비율 `R(H) < 1.5*R(H/2)` 였으나,
# **표준 규칙 §5-5(혼합 형태)를 적용해 절대 바닥을 더한다**:
#
#     converged <=> R(H) < eps  AND  R(H) < GROWTH_TOL*R(H/2) + GROWTH_ATOL_FRAC*eps
#
# 이유(실측): T_in=300 K, tau=1 s 에서 R_mid=2.29e-10, R_end=4.85e-7 로
# **성장비 2115.6** 이 나와 marginal 로 오분류됐다. 두 값 모두 eps=1e-4 의
# 1/200 아래 — 적분기 잡음 바닥이다. 순수 비율은 분모가 임의로 작아질 수 있어
# 무의미한 값을 낸다. Ar 원소 검사(v9 §1)와 **같은 패턴이 세 번째**다.
#
# 바닥값: R 이 eps 의 1/100 아래로 내려가면 지평 안의 표류가 무시할 수준이므로
# 성장 여부를 물을 필요가 없다.
# 성장 검사는 **회귀 기울기**로 한다 (v11 §7.2 반영의 최종 형태).
#
#   ln R 을 t in [0.5, 1.0]*t_end 에서 선형회귀해 기울기 g 를 얻고,
#   후반부 전체에 걸친 예상 성장 exp(g * t_end/2) < GROWTH_TOL 을 요구한다.
#
# 왜 비율도 혼합 형태도 아닌 회귀인가 — 실패한 세 시도의 기록:
#   1) v10 원문 `R(H) < 1.5*R(H/2)` — 순수 비율. 분모가 잡음 바닥의 우연한
#      저점이면 성장비가 2115.6 까지 뛴다 (실측, tau=1 s).
#   2) `+ 0.01*eps` 혼합 형태 — atol 을 **하류 문턱에서 유도**한 것이라
#      v11 §7.2 가 금지한다. 실제로 eps=1e-6 에서 바닥(1e-8)이 R 의 잡음
#      바닥(5e-7)보다 두 자리 아래여서 다시 오작동했다.
#   3) `+ 3*sigma_MAD(끝 창)` — MAD 는 **산포**를 재는데 후기 R 은 매끄럽게
#      표류해 MAD ~ 0 이 된다. atol 이 붕괴해 (1)의 순수 비율로 되돌아갔고,
#      tau_ext 가 7.89e-05 -> 5.07e-03 으로 **64배 틀렸다** (실측).
#   4) 후반부 ln R 회귀 기울기 — 척도 불변이지만 exp(g*t_end/2) 로 증폭되어
#      평탄역의 미세 표류에도 터진다. tau_ext 가 1.34e-01 로 틀렸다 (실측).
#
# **채택 (5)**: 창 중앙값 비 + **측정된 평탄역 수준**을 atol 로.
#
#     growth_ok  <=>  R_endw < GROWTH_TOL * R_mid + R_plateau
#     R_mid  = median R over t in [0.4, 0.6]*t_end
#     R_endw = median R over t in [0.9, 1.0]*t_end
#     R_plateau = median R over t in [0.5, 1.0]*t_end        <- 측정된 바닥 수준
#
# 실측 근거 (수렴한 lit 케이스의 후반부 R):
#   tau=1e+00 : min 3.62e-12, 중앙 2.42e-07, max 9.70e-07 (max/min = 2.7e5)
#               창 중앙값 비 1.000
#   tau=1e-01 : 창 중앙값 비 **1.999**  <- 문턱 1.5 를 넘어 marginal 오분류
#   tau=1e-03 : 창 중앙값 비 1.1e-05
# 즉 **창 중앙값 비는 안정적이지만 평탄역에서 2배까지 흔들린다.** 산포
# (max/min 2.7e5)를 감안하면 비 하나로는 부족하고, 평탄역 수준을 절대 바닥으로
# 더해야 한다. R_plateau 는 R 자신에서 측정한 양이지 eps 에서 유도한 것이 아니다
# (v11 §7.2 준수).
#
# GROWTH_ATOL_K = 3 의 근거: 수렴한 케이스에서 **창 중앙값끼리도 최대 2.0배**
# 변동함이 실측됐고(tau=1e-1), R_endw/R_plateau 도 1.33배까지 벌어졌다
# (tau=4.72e-3, 실측). 3배면 그 변동을 덮으면서, 진짜 성장(자릿수 규모)은
# 여전히 잡는다.
GROWTH_TOL = 1.5
GROWTH_ATOL_K = 3.0

# **성장 검사는 게이트에서 뗀다 — diagnostic 으로 강등한다** (규율 ⑦(c)).
#
# 다섯 가지 형태를 시도했고 전부 실패했다:
#   (1) 순수 비율 1.5*R(H/2)            -> 성장비 2115.6 오분류
#   (2) + 0.01*eps (하류 문턱 유도)      -> v11 §7.2 금지, eps=1e-6 에서 오작동
#   (3) + 3*sigma_MAD(끝 창)            -> MAD~0, tau_ext 7.89e-5 -> 5.07e-3 (64배)
#   (4) 후반부 ln R 회귀 기울기          -> exp 증폭, tau_ext -> 1.34e-1 (1700배)
#   (5) + 3*R_plateau(측정 바닥)         -> tau_ext -> 2.60e-4 (3.3배)
#
# 근본 원인: 수렴한 상태에서 R 의 후반부 평탄역이 **max/min = 2.7e5** 로 퍼져
# 있고(실측), 그 위의 어떤 통계도 2배 규모로 흔들린다(창 중앙값 비 실측 1.999).
# eps=1e-4 수준에서 "느린 성장"과 "평탄역 요동"을 구별할 해상도가 없다.
#
# **그리고 이 검사에는 남은 소비처가 없다.** v10 §2 가 도입한 이유는
# "tau_ign 이 MIN_SPAN 에 의존하는 숫자가 되는 것"을 막기 위함이었는데,
# v11 §6 이 점화 검출을 **T_ss 불연속 도약**으로 바꿔 그 필요를 없앴다.
# 하강 스윕(tau_ext)에는 MIN_SPAN 으로 충분하며, 성장 검사는 거짓 marginal 만
# 만들어 tau_ext 를 3.3~1700배 오염시킨다.
#
# 따라서 R_mid / R_endw / R_growth_ratio / R_noise 는 **계속 계산해 CSV 에
# 기록**하되 lit 판정에는 쓰지 않는다. 규율 ⑥-(v)(하류 정합성)와 ⑦(c)
# (도구 한계를 정밀도 상한으로 명시하고 더 짜내지 않는다)의 적용이다.
# **이것은 v10 §5.1 로부터의 이탈이므로 REPORT 에 근거와 함께 명시한다.**
GROWTH_CHECK_IS_GATE = False

EXT_DT = 100.0          # T < T_in + 100 K 이면 붕괴로 본다

# 소염(붕괴) 규칙의 적용 조건 — Phase 3 후속 ③ (v17 최종 보고 §5).
#
# "extinguished" 는 **연소 분기에서 비반응 분기로 떨어졌다**는 뜻이다.
# 비반응 분기는 T ≈ T_in, 연소 분기는 최대 T_in + ΔT_pot 에 있다. 여기서
#     ΔT_pot = T_ad,HP(유입) − T_in      (유입 자신의 HP 평형까지의 온도 여유)
# T_in + EXT_DT 문턱이 두 분기를 가르려면 그 간격 ΔT_pot 이 EXT_DT 보다
# 충분히 커야 한다. EXT_POT_FACTOR = 2 는 "문턱이 간격의 아래쪽 절반에 있을
# 것"을 요구한다.
#
# 실측된 오작동 (Phase 3 D3, N=100 평형 IC 체인 1단): 유입이 이미 2619.716 K
# 로 대부분 탄 혼합물 (ΔT_pot ≈ 150 K). 평형 IC (≈2770 K) 에서 내려가다
# 2719.579 K < T_in + 100 = 2719.716 K 에서 '붕괴'로 조기 종료됐다. 같은 유입을
# 유입 IC 로 풀면 2677.440 K 에 정상 수렴한다 — 비반응 분기로의 붕괴가 아니라
# 그냥 이완이었다.
#
# ΔT_pot ≤ 2·EXT_DT 이면 온도로 분기를 가를 수 없으므로 붕괴 조기 종료를 끄고
# 잔차 R 기준만으로 분류한다 (끈 사실은 CSTRState.ext_rule_active 에 기록).
# Phase 2 의 모든 유입은 신선 혼합물 (ΔT_pot ≥ 약 1.1e3 K) 이므로 이 조건에
# 걸리지 않는다 — run_phase3_followup.py ext 가 전수 확인한다.
EXT_POT_FACTOR = 2.0

# 원소 보존 검사 — **표준 규칙 §5-5 혼합 형태** (개정 v9 §1)
#
#     |Δ Z_e| < ELEM_ATOL + ELEM_RTOL · Z_e,0
#
# 순수 상대오차를 쓰면 안 되는 이유(실측): 산화제가 'O2:1, N2:3.76' 이라 Ar 은
# 혼합물에 없는데, continuation 으로 넘어온 Y 에 Ar 이 1e-34 수준 잡음으로 남고
# **그 값을 분모로 쓴** 상대오차가 5.47, 83.5 가 됐다 (절대 편차 6.31e-34).
# 이 가짜 위반이 체인 재시작을 계속 유발해 하강 스윕이 기어갔다.
#   진단 기록: 최악 편차 5.4651e+00, 원소 Ar: -6.31e-34 vs 초기 1.41e-34
# 같은 패턴이 v4 §7.1(A6 판정식)에서 한 번 나왔으므로 v9 에서 규칙으로 고정됐다.
#
# 혼합물에 아예 없는 원소는 검사 대상에서 빼되, **뺐다는 사실과 이유를 기록**한다
# (조용히 건너뛰지 않는다 — CSTRState.elem_excluded).
ELEM_PRESENT_FLOOR = 1e-12
DEFAULT_H = 100.0       # 적분 지평 = H · τ

# 수렴을 인정하기 전에 **최소한 이만큼의 체류시간**을 적분한다.
# 파일럿에서 잡은 문제: 잔차 R = |dT/dt|·τ/T 는 τ 에 비례하므로, 작은 τ 의
# 냉분기에서는 **초기조건 자체가 이미 R < ε** 이다. 그러면 적분을 한 스텝도
# 하지 않고 "수렴"으로 판정한다.
#   실측 (T_in=1000 K, cold IC, ε=1e-4): τ=1e-4 → R=7.2e-9, τ=3 s → R=9.4e-5
#   (아슬아슬하게 통과), τ=10 s → R=4.3e-4 (통과 못 하고 적분해서 점화 검출)
# 즉 τ=3 s 의 "수렴"은 t=0 의 값일 뿐 정상상태에 도달한 증거가 아니다.
# CSTR 은 정상상태를 세우는 데 몇 체류시간이 필요하므로 그만큼은 적분한다.
MIN_SPAN_TAU = 5.0
# PressureController 계수 K_v [kg/s/Pa].  ṁ_out = ṁ_primary + K_v (P1 − P2)
# 채택 근거 (v8 §6-2 "정상상태에서 P가 목표압과 일치하는지 매 케이스 검증"):
# K_v 를 1e-3 → 1e2 로 5자리 바꿔가며 측정하니 dP/P 가 정확히 1/K_v 로 스케일했고
# (τ=1e-4 소염 전이의 최악점에서 2.06e-2 → 2.05e-7), **T_ss 는 6자리까지 불변**
# 이었다 (τ=1e-3에서 1993.55 K). 즉 정상해는 K_v 에 무관하다.
# K_v=1e2 에서는 강성 때문에 비용이 9배로 뛴다. K_v=10 이 최악 전이에서도
# dP/P < 2.1e-6 이면서 비용 증가가 없다.
PRESSURE_COEFF = 10.0

# C/H/O 주 게이트 대상: N 을 포함하지 않는 종 (v8 §3.2)
def cho_indices(gas: ct.Solution) -> np.ndarray:
    return np.array([k for k in range(gas.n_species)
                     if gas.species(k).composition.get("N", 0) == 0], dtype=int)


def n_indices(gas: ct.Solution) -> np.ndarray:
    return np.array([k for k in range(gas.n_species)
                     if gas.species(k).composition.get("N", 0) > 0], dtype=int)


@dataclass
class CSTRState:
    """한 (τ, 조건)에서의 CSTR 결과."""
    status: str
    T_in: float
    P: float
    phi: float
    tau: float
    branch: str = ""
    T_ss: float = float("nan")
    P_ss: float = float("nan")
    R_final: float = float("nan")          # 무차원 잔차 (T + C/H/O), R(H)
    R_mid: float = float("nan")            # R(H/2) — 성장 검사용
    R_growth_ratio: float = float("nan")   # median R(끝) / median R(중간)
    R_noise: float = float("nan")          # 후반부 R 평탄역 수준 (측정된 절대 바닥)
    lambda_slow: float = float("nan")      # 후기 지수 감쇠율 (P2-G4")
    lambda_fit_r2: float = float("nan")
    lambda_fit_window: str = ""
    osc_period: float = float("nan")
    osc_amplitude: float = float("nan")
    R_species_max_name: str = ""
    R_nox: float = float("nan")            # N 함유 종의 잔차 (별도 기록)
    nox_converged: bool = False
    X_NO_over_eq: float = float("nan")
    H_used: float = float("nan")
    t_to_steady_over_tau: float = float("nan")
    tau_actual: float = float("nan")       # m/ṁ 실측 (지정 τ와 일치해야 함)
    n_steps: int = 0
    wall_time_s: float = float("nan")
    elem_err_max: float = float("nan")       # 혼합 형태 여유비 max(|ΔZ|/(atol+rtol·Z0))
    elem_abs_dev_max: float = float("nan")   # 절대 편차 max|ΔZ|
    elem_atol_used: float = float("nan")
    elem_excluded: str = ""                  # 혼합물에 없어 제외한 원소 (기록)
    ever_hot: bool = False                   # T 가 한 번이라도 T_in+100 을 넘었나
    dT_pot: float = float("nan")             # T_ad,HP(유입) − T_in [K]
    ext_rule_active: bool = True             # 붕괴 조기 종료 규칙 적용 여부
    sumY_dev_max: float = float("nan")
    X: np.ndarray | None = None
    Y: np.ndarray | None = None
    species_names: list[str] = field(default_factory=list)
    message: str = ""

    def x(self, name: str) -> float:
        return float(self.X[self.species_names.index(name)])


def _inlet_gas(T_in: float, P: float, phi: float, fuel: str, oxidizer: str,
               mech: str) -> ct.Solution:
    return make_gas(T_in, P, phi, fuel=fuel, oxidizer=oxidizer, mech=mech)


def cstr_rhs(reactor: ct.Reactor, mdot_in: float, Y_in: np.ndarray,
             h_in: float) -> tuple[float, np.ndarray]:
    """손으로 유도한 해석적 RHS. 반환 (dT/dt [K/s], dY/dt [1/s]).

    유한차분을 쓰지 않는다 (규율 §5-1). 파일 상단 유도 참조.
    정상상태에서는 ṁ_out = ṁ_in 이지만, 과도상태에서도 맞도록
    실제 ṁ_out (PressureController 값) 을 쓴다.
    """
    ph = reactor.phase
    m = reactor.mass
    V = reactor.volume
    W = ph.molecular_weights
    w = ph.net_production_rates                    # kmol/m^3/s
    ubar = ph.partial_molar_int_energies           # J/kmol
    u_mass = ubar / W                              # J/kg (종별 질량기준)

    mdot_out = sum(float(o.mass_flow_rate) for o in reactor.outlets)

    dY = (mdot_in * (Y_in - ph.Y) + V * w * W) / m
    dT = (mdot_in * (h_in - float(np.dot(u_mass, Y_in)))
          - mdot_out * (ph.P * V / m)
          - V * float(np.dot(ubar, w))) / (m * ph.cv_mass)
    return float(dT), dY


def build_cstr(T_in: float, P: float, phi: float, tau: float,
               init_TPY: tuple[float, float, np.ndarray] | None = None,
               volume: float = 1e-3,
               fuel: str = DEFAULT_FUEL, oxidizer: str = DEFAULT_OXIDIZER,
               mech: str = DEFAULT_MECH,
               inlet_TPY: tuple[float, float, np.ndarray] | None = None):
    """CSTR 을 구성한다. init_TPY 가 없으면 입구 혼합물의 HP 평형에서 시작.

    inlet_TPY (Phase 3, v17 §3.2): 주어지면 유입 상태를 (T, P, Y) 로 직접
    지정한다 — N단 직렬에서 k단의 유입은 (k−1)단의 유출이다. None 이면
    Phase 2 와 동일하게 (T_in, P, phi) 의 신선 혼합물. 이때 T_in 인자는
    무시되지 않도록 호출자가 inlet_TPY[0] 과 같게 넘겨야 한다 (solve_cstr 가 확인).
    """
    if inlet_TPY is None:
        inlet_gas = _inlet_gas(T_in, P, phi, fuel, oxidizer, mech)
    else:
        inlet_gas = ct.Solution(mech)
        inlet_gas.TPY = inlet_TPY
    Y_in = np.array(inlet_gas.Y)
    h_in = float(inlet_gas.enthalpy_mass)

    gas = ct.Solution(mech)
    if init_TPY is None:
        g0 = ct.Solution(mech)
        g0.TPY = inlet_gas.T, inlet_gas.P, inlet_gas.Y
        g0.equilibrate("HP")
        gas.TPY = g0.T, P, g0.Y
    else:
        T0, P0, Y0 = init_TPY
        gas.TPY = T0, P0, Y0        # 매 스텝 전체 재설정 (§6-9 상태 누수 방지)

    reactor = ct.IdealGasReactor(gas, energy="on", clone=True)
    reactor.volume = volume

    upstream = ct.Reservoir(inlet_gas)
    exhaust = ct.Reservoir(ct.Solution(mech))
    exhaust.thermo.TPY = gas.T, P, gas.Y

    mfc = ct.MassFlowController(upstream, reactor)
    # **질량 기준 τ**: ṁ = m_reactor / τ 를 매 시점 갱신 (v8 §6-1).
    mfc.mass_flow_rate = lambda t: reactor.mass / tau
    pc = ct.PressureController(reactor, exhaust, primary=mfc)
    pc.pressure_coeff = PRESSURE_COEFF

    net = ct.ReactorNet([reactor])
    net.rtol = settings.ADOPTED_RTOL
    net.atol = settings.ADOPTED_ATOL
    net.max_steps = settings.ADOPTED_MAX_STEPS
    return {"gas": gas, "reactor": reactor, "net": net, "mfc": mfc, "pc": pc,
            "upstream": upstream, "exhaust": exhaust,
            "Y_in": Y_in, "h_in": h_in, "T_in": T_in, "P": P, "tau": tau,
            "inlet_gas": inlet_gas}


def _detect_oscillation(t: np.ndarray, T: np.ndarray, T_ref: float,
                        tail_frac: float = 0.30, min_extrema: int = 3,
                        amp_frac: float = 1e-3) -> tuple[bool, float, float]:
    """진동 정상상태 검출 (v10 §4).

    CSTR 은 Hopf 분기로 진동해를 가질 수 있다. 진동해는 R 이 0 으로 가지 않으면서
    발산도 하지 않으므로 현재 분류에서는 indeterminate 로 떨어지고, 그것이
    τ_ext 브래키팅을 오염시킬 수 있다. 단열 CSTR 에서 흔하지는 않지만 값싸다.

    판정: 적분 후반 `tail_frac` 구간에서 T(t) 의 국소 극값이 `min_extrema` 개
    이상이고 진폭이 T_ref 의 `amp_frac` 초과.  반환 (진동?, 주기, 진폭).
    """
    if t.size < 20:
        return False, float("nan"), float("nan")
    k = int(len(t) * (1.0 - tail_frac))
    tt, TT = t[k:], T[k:]
    if tt.size < 10:
        return False, float("nan"), float("nan")
    d = np.diff(TT)
    sign_change = np.nonzero(np.diff(np.sign(d)) != 0)[0]
    n_ext = int(sign_change.size)
    amp = float(TT.max() - TT.min())
    if n_ext >= min_extrema and amp > amp_frac * T_ref:
        # 극값 간격 x2 를 주기로 본다
        if sign_change.size >= 2:
            period = 2.0 * float(np.mean(np.diff(tt[sign_change + 1])))
        else:
            period = float("nan")
        return True, period, amp
    return False, float("nan"), amp


def _fit_lambda_slow(t: np.ndarray, R: np.ndarray, decades: float = 1.0
                     ) -> tuple[float, float, str]:
    """자연 과도의 **후기 지수 감쇠**에서 느린 고유값을 뽑는다 (v10 §3, P2-G4″).

    후기에는 초기 변위와 무관하게 가장 느린 모드가 지배한다:  R(t) ~ A·exp(λ t).
    `ln R` vs `t` 를 감쇠의 마지막 `decades` 자릿수 구간에서 선형회귀한다.

    **왜 섭동이 아니라 자연 과도인가** (v10 §3): 접선분기점 정규형이
    dx/dt = μ − x² 이므로 선형 영역 폭이 √μ ∝ √(τ−τ_ext) 로 좁아진다. 고정
    비율 섭동은 τ_ext 근방에서 반드시 선형 영역을 벗어난다. 반면 **후기 감쇠율은
    선형화의 성질**이지 초기 변위의 성질이 아니므로 진폭이 작아져도 변하지 않는다.

    반환 (lambda_slow, r2, window_note). 감쇠 폭이 부족하면 NaN 과 사유.
    """
    m = np.isfinite(R) & (R > 0)
    if m.sum() < 20:
        return float("nan"), float("nan"), "points<20"
    tt, RR = t[m], R[m]
    k0 = int(np.argmax(RR))            # 최대 이후만 (감쇠 구간)
    tt, RR = tt[k0:], RR[k0:]
    if tt.size < 20:
        return float("nan"), float("nan"), "decay_points<20"
    # 적분기 잡음 바닥 위로만 회귀한다. R 은 지수적으로 감쇠하다 잡음 바닥에서
    # 평평해지므로, 바닥 구간을 넣으면 회귀가 무의미해진다 (실측 R² ~ 0.001).
    # 바닥 추정 = 후반 10% 의 중앙값.
    n = tt.size
    floor = float(np.median(RR[int(n * 0.9):])) if n >= 20 else float(RR.min())
    floor = max(floor, RR.min())
    usable = RR > 10.0 * floor         # 바닥의 10배 위만 사용
    if int(usable.sum()) < 15:
        return float("nan"), float("nan"), f"above_floor_points={int(usable.sum())}<15"
    tt, RR = tt[usable], RR[usable]
    span = np.log10(RR.max() / RR.min())
    if span < decades:
        return float("nan"), float("nan"), f"usable_span={span:.2f}dec<{decades}"
    lo = RR.min() * 10 ** decades      # 사용 구간의 마지막 한 자릿수
    sel = RR <= lo
    if int(sel.sum()) < 10:
        return float("nan"), float("nan"), "window_points<10"
    x, y = tt[sel], np.log(RR[sel])
    s, c = np.polyfit(x, y, 1)
    pred = s * x + c
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return float(s), float(r2), f"last {decades:.1f} decade, n={int(sel.sum())}"


def solve_cstr(T_in: float, P: float, phi: float, tau: float,
               init_TPY: tuple[float, float, np.ndarray] | None = None,
               eps: float = 1e-4, H: float = DEFAULT_H,
               branch: str = "", volume: float = 1e-3,
               fuel: str = DEFAULT_FUEL, oxidizer: str = DEFAULT_OXIDIZER,
               mech: str = DEFAULT_MECH,
               multipliers: dict[int, float] | None = None,
               inlet_TPY: tuple[float, float, np.ndarray] | None = None
               ) -> CSTRState:
    """CSTR 을 지평 H·τ 까지 적분하고 정상상태 여부를 **이진 판정**한다.

    inlet_TPY (Phase 3): 유입 상태를 직접 지정. 주어지면 T_in 은 반드시
    inlet_TPY[0] 과 같아야 한다 (EXT_DT 판정의 기준 온도이므로 — assert).

    분류 (v10 §5.1):

    | 조건                                                    | status            |
    |---------------------------------------------------------|-------------------|
    | 적분기 실패                                              | integrator_failure|
    | 한 번 뜨거웠다가 T < T_in + 100 K 로 붕괴                | extinguished      |
    | R(H) < eps AND R(H) < 1.5·R(H/2) AND T 높음              | lit               |
    | R(H) < eps AND R(H) < 1.5·R(H/2) AND T 낮음              | cold_steady       |
    | R(H) < eps 이나 R 이 성장 중 (한계 안정 의심)            | marginal          |
    | 후반 구간에 진동                                          | oscillatory       |
    | 지평 안에 어느 쪽도 아님                                  | indeterminate     |

    **성장 검사가 왜 필요한가** (v10 §2): 잔차 R 은 변화율의 크기만 재고 그
    변화가 수렴 중인지 발산 중인지는 재지 않는다. 점화 접선분기점 근방에서
    차가운 분기는 한계 안정이라 λ → 0⁻ 이므로 **R 은 작은데 계는 천천히 점화
    쪽으로 이동 중**일 수 있다. MIN_SPAN 만으로는 부족하다 — 접선분기점에
    가까울수록 이동이 임의로 느려지므로 어떤 고정 MIN_SPAN 도 충분하지 않고,
    τ_ign 이 MIN_SPAN 에 의존하는 숫자가 된다.

    `indeterminate` 와 `marginal` 은 제외하지 않고 기록한다. 접선분기 근방의
    임계 감속은 버그가 아니라 물리다 (v8 §6-5).
    """
    t0 = time.perf_counter()
    if inlet_TPY is not None:
        assert abs(float(inlet_TPY[0]) - T_in) < 1e-9, "T_in != inlet_TPY[0]"
    b = build_cstr(T_in, P, phi, tau, init_TPY, volume, fuel, oxidizer, mech,
                   inlet_TPY=inlet_TPY)
    reactor, net = b["reactor"], b["net"]
    if multipliers:
        for j, lam in multipliers.items():
            reactor.kinetics.set_multiplier(float(lam), int(j))
    Y_in, h_in = b["Y_in"], b["h_in"]

    ph = reactor.phase
    icho, inx = cho_indices(ph), n_indices(ph)
    names = list(ph.species_names)
    i_no = names.index("NO")

    # 혼합물에 실제로 존재하는 원소만 추적한다 (표준 규칙 §5-5, ELEM_PRESENT_FLOOR)
    _z0 = {e: float(ph.elemental_mass_fraction(e)) for e in ph.element_names}
    el0 = {e: v for e, v in _z0.items() if v > ELEM_PRESENT_FLOOR}
    excluded = {e: v for e, v in _z0.items() if v <= ELEM_PRESENT_FLOOR}
    res_excluded = "; ".join(f"{e}(Z0={v:.2e})" for e, v in excluded.items())

    t_end = H * tau
    res = CSTRState(status=STATUS_INDET, T_in=T_in, P=P, phi=phi, tau=tau,
                    branch=branch, H_used=H, species_names=names)

    # 소염 규칙 적용 조건 (EXT_POT_FACTOR 주석 참조)
    _gp = ct.Solution(mech)
    _ig0 = b["inlet_gas"]
    _gp.TPY = _ig0.T, _ig0.P, _ig0.Y
    _gp.equilibrate("HP")
    dT_pot = float(_gp.T - T_in)
    ext_active = bool(dT_pot > EXT_POT_FACTOR * EXT_DT)
    res.dT_pot = dT_pot
    res.ext_rule_active = ext_active
    if not ext_active:
        res.message += (f" | 소염 규칙 비활성: ΔT_pot={dT_pot:.1f} K ≤ "
                        f"{EXT_POT_FACTOR:g}·EXT_DT")

    n_steps = 0
    ever_hot = bool(ph.T >= T_in + EXT_DT)
    elem_err = 0.0
    elem_abs = 0.0
    sumY_dev = 0.0
    hist_t, hist_T, hist_R = [], [], []
    collapsed = False

    def _resid():
        dT, dY = cstr_rhs(reactor, float(b["mfc"].mass_flow_rate), Y_in, h_in)
        r_T = abs(dT) * tau / reactor.phase.T
        r_c = np.abs(dY[icho]) * tau
        return float(max(r_T, np.max(r_c))), r_T, r_c, dY

    while net.time < t_end:
        if n_steps >= settings.ADOPTED_MAX_STEPS:
            res.status = STATUS_FAIL
            res.message = (f"max_steps={settings.ADOPTED_MAX_STEPS} 도달 "
                           f"@ t={net.time:.4e} (t_end={t_end:.4e})")
            break
        try:
            net.step()
        except ct.CanteraError as e:
            res.status = STATUS_FAIL
            res.message = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}"
            break
        n_steps += 1
        ph = reactor.phase

        sumY_dev = max(sumY_dev, abs(float(np.sum(ph.Y)) - 1.0))
        for e, v0 in el0.items():
            d = abs(float(ph.elemental_mass_fraction(e)) - v0)
            elem_abs = max(elem_abs, d)
            elem_err = max(elem_err, d / (settings.ELEM_ATOL
                                          + settings.ELEM_RTOL * v0))

        if ph.T >= T_in + EXT_DT:
            ever_hot = True

        R_now, _, _, _ = _resid()
        hist_t.append(net.time); hist_T.append(float(ph.T)); hist_R.append(R_now)

        # 붕괴는 확정적 결과이므로 조기 종료한다 (뜨거웠던 적이 있을 때만)
        if ext_active and ever_hot and ph.T < T_in + EXT_DT:
            collapsed = True
            break

    ph = reactor.phase
    t_arr = np.array(hist_t); T_arr = np.array(hist_T); R_arr = np.array(hist_R)

    # --- 최종 잔차·진단 ------------------------------------------------------
    try:
        R_end, r_T, r_cho, dY = _resid()
        k = int(icho[int(np.argmax(r_cho))])
        res.R_species_max_name = ("T" if r_T >= np.max(r_cho) else names[k])
        res.R_nox = float(np.max(np.abs(dY[inx]) * tau)) if inx.size else 0.0
        res.nox_converged = bool(res.R_nox < eps)
    except Exception as e:                                    # noqa: BLE001
        R_end = float("nan")
        res.message += f" | RHS 평가 실패: {type(e).__name__}"

    # 성장 검사용 잔차 (v10 §2-(a)). **창 중앙값**을 쓴다 — 단일 시점 값을 쓰면
    # 잡음 바닥에서 우연히 낮은 점이 분모가 되어 성장비가 폭발한다.
    #   실측(eps=1e-6, tau=1 s): 단일 시점 R_mid=2.29e-10, R_end=4.85e-7 ->
    #   성장비 2116 으로 marginal 오분류. 둘 다 적분기 잡음이다.
    # 중앙값 창: 중간 = t in [0.4, 0.6]*t_end, 끝 = t in [0.9, 1.0]*t_end.
    R_mid = R_endw = R_noise = float("nan")
    growth = float("nan")          # 후반부 전체에 걸친 예상 성장 exp(g*t_end/2)
    if t_arr.size >= 10:
        te_ = t_arr[-1]
        m_mid = (t_arr >= 0.4 * te_) & (t_arr <= 0.6 * te_)
        m_end = t_arr >= 0.9 * te_
        if m_mid.any():
            R_mid = float(np.median(R_arr[m_mid]))
        if m_end.any():
            R_endw = float(np.median(R_arr[m_end]))
            R_noise = 1.4826 * float(np.median(np.abs(R_arr[m_end] - R_endw)))
        # 평탄역 수준 (측정된 절대 바닥). eps 에서 유도하지 않는다.
        m_h = t_arr >= 0.5 * te_
        if m_h.any():
            R_noise = float(np.median(R_arr[m_h]))
        if np.isfinite(R_mid) and R_mid > 0 and np.isfinite(R_endw):
            growth = R_endw / R_mid

    # 진동 검출 (v10 §4)
    osc, per, amp = _detect_oscillation(t_arr, T_arr, float(ph.T))

    # --- 분류 ---------------------------------------------------------------
    if res.status == STATUS_FAIL:
        pass
    elif collapsed:
        res.status = STATUS_EXT
    else:
        hot = bool(ph.T >= T_in + EXT_DT)
        long_enough = net.time >= MIN_SPAN_TAU * tau
        # 혼합 형태 성장 검사 (위 GROWTH_ATOL_FRAC 참조)
        atol_g = GROWTH_ATOL_K * R_noise if np.isfinite(R_noise) else 0.0
        growth_ok = (not GROWTH_CHECK_IS_GATE
                     or not np.isfinite(growth)
                     or R_endw < GROWTH_TOL * R_mid + atol_g)
        converged = (np.isfinite(R_end) and R_end < eps and long_enough
                     and growth_ok)
        if converged:
            res.status = STATUS_LIT if hot else STATUS_COLD
        elif osc:
            res.status = STATUS_OSC
        elif np.isfinite(R_end) and R_end < eps and long_enough:
            res.status = STATUS_MARGINAL
            res.message += (f" | R<eps 이나 median R(끝)={R_endw:.3e} >= "
                            f"{GROWTH_TOL}*median R(중간)={GROWTH_TOL*R_mid:.3e}"
                            f" + {GROWTH_ATOL_K}*R_plateau={atol_g:.3e} (한계 안정 의심)")
        else:
            res.status = STATUS_INDET

    # --- 느린 고유값 (P2-G4″) ------------------------------------------------
    lam, r2, win = _fit_lambda_slow(t_arr, R_arr)
    res.lambda_slow, res.lambda_fit_r2, res.lambda_fit_window = lam, r2, win

    res.R_final = R_end
    res.R_mid = R_mid
    res.R_growth_ratio = growth
    res.R_noise = R_noise
    res.T_ss = float(ph.T)
    res.P_ss = float(ph.P)
    res.X = np.array(ph.X)
    res.Y = np.array(ph.Y)
    res.n_steps = n_steps
    res.t_to_steady_over_tau = float(net.time / tau)
    res.tau_actual = float(reactor.mass / float(b["mfc"].mass_flow_rate))
    res.elem_err_max = elem_err
    res.elem_abs_dev_max = elem_abs
    res.elem_atol_used = settings.ELEM_ATOL
    res.elem_excluded = res_excluded
    res.ever_hot = ever_hot
    res.sumY_dev_max = sumY_dev
    res.osc_period = per
    res.osc_amplitude = amp
    res.wall_time_s = time.perf_counter() - t0

    # 평형 근접도는 **정상상태 수렴과 다른 것**이다 (v8 §1). 별도 열로 기록.
    eqg = ct.Solution(mech)
    _ig = b["inlet_gas"]
    eqg.TPY = _ig.T, _ig.P, _ig.Y
    eqg.equilibrate("HP")
    x_no_eq = float(eqg.X[i_no])
    res.X_NO_over_eq = float(ph.X[i_no] / x_no_eq) if x_no_eq > 0 else float("nan")
    return res


# ==========================================================================
# 소염점 탐색 — τ 로 브래키팅 (v8 §3.3)
# ==========================================================================
# 접선분기점 근방에서 dT/dτ → ∞ 이므로 온도 문턱으로 소염을 잡으면 위치가
# 불안정하다 (v3 §6-1). 판정은 **이진**으로 하고 τ 를 이분법으로 좁힌다.

@dataclass
class SweepResult:
    states: list[CSTRState] = field(default_factory=list)
    bracket_lit: float = float("nan")     # 가장 작은 lit τ
    bracket_non: float = float("nan")     # 가장 큰 non-lit τ
    chain_restarts: int = 0
    message: str = ""


def down_sweep(T_in: float, P: float, phi: float, eps: float,
               H: float = DEFAULT_H, tau_start: float = 1.0,
               ratio: float = 0.8, tau_min: float = 1e-7,
               elem_tol: float = 1.0, sumy_tol: float = 1e-8,
               verbose: bool = False, **kw) -> SweepResult:
    """점화 상태에서 τ 를 줄여가는 continuation. 첫 non-lit 에서 멈춘다.

    체인 오염 방지 (v3 §6-2, v8 §3.4): 매 스텝 원소 보존(혼합 형태 여유비
    `elem_tol=1.0` = 문턱 자체)과 |ΣY−1| 을 확인하고,
    위반하면 체인을 끊고 **직전 known-good 에서 절반 스텝으로 재시작**한다.
    실패를 넘겨받지 않는다.
    """
    out = SweepResult()
    last_good = None          # (T, P, Y) — 직전 known-good lit 상태
    last_good_tau = float("nan")
    tau = tau_start
    r = ratio
    while tau > tau_min:
        s = solve_cstr(T_in, P, phi, tau, init_TPY=last_good, eps=eps, H=H,
                       branch="down", **kw)
        # 체인 건전성
        bad = (s.elem_err_max > elem_tol) or (s.sumY_dev_max > sumy_tol)
        if bad and last_good is not None and r > 0.98:
            s.message += " | 체인 건전성 위반, 재시작 불가(스텝 이미 최소)"
        elif bad and last_good is not None:
            out.chain_restarts += 1
            r = 1.0 - (1.0 - r) / 2.0          # 스텝 절반
            tau = last_good_tau * r
            if verbose:
                print(f"      [체인 재시작] elem={s.elem_err_max:.2e} "
                      f"sumY={s.sumY_dev_max:.2e} -> ratio {r:.4f}")
            continue
        out.states.append(s)
        if verbose:
            print(f"    τ={tau:.4e}  {s.status:>14s}  T_ss={s.T_ss:8.2f} K  "
                  f"R={s.R_final:.2e}  t/τ={s.t_to_steady_over_tau:7.2f}  "
                  f"{s.wall_time_s:.2f} s")
        if s.status == STATUS_LIT:
            last_good = (s.T_ss, s.P_ss, s.Y)
            last_good_tau = tau
            out.bracket_lit = tau
            tau *= r
        else:
            out.bracket_non = tau
            break
    if np.isnan(out.bracket_non):
        out.message = f"τ_min={tau_min:.1e} 까지 소염 없음"
    return out


@dataclass
class ExtinctionResult:
    tau_ext: float = float("nan")
    tau_lit: float = float("nan")         # 브래킷 상단 (lit)
    tau_non: float = float("nan")         # 브래킷 하단 (non-lit)
    rel_width: float = float("nan")
    n_bisect: int = 0
    eps: float = float("nan")
    H: float = float("nan")
    n_indeterminate: int = 0
    indet_lo: float = float("nan")        # indeterminate 띠 하단
    indet_hi: float = float("nan")        # indeterminate 띠 상단
    states: list[CSTRState] = field(default_factory=list)
    sweep: SweepResult | None = None
    wall_time_s: float = float("nan")


def find_tau_ext(T_in: float, P: float, phi: float, eps: float,
                 H: float = DEFAULT_H, tol_rel: float = 0.005,
                 max_bisect: int = 40, tau_start: float = 1.0,
                 verbose: bool = False, **kw) -> ExtinctionResult:
    """하강 스윕으로 브래킷을 잡고 log τ 에서 이분법으로 τ_ext 를 좁힌다.

    `indeterminate` 는 non-lit 쪽으로 분류해 브래킷을 좁히되, **그 띠의 범위를
    따로 기록**한다 (P2-G4가 이 폭의 H 의존성을 판정한다).
    """
    t0 = time.perf_counter()
    sw = down_sweep(T_in, P, phi, eps, H, tau_start=tau_start,
                    verbose=verbose, **kw)
    res = ExtinctionResult(eps=eps, H=H, sweep=sw, states=list(sw.states))
    if np.isnan(sw.bracket_non) or np.isnan(sw.bracket_lit):
        return res

    lo, hi = sw.bracket_non, sw.bracket_lit      # lo: non-lit, hi: lit
    # continuation 초기조건: 브래킷 상단(가장 작은 lit)의 상태
    lit_state = [s for s in sw.states if s.status == STATUS_LIT][-1]
    init = (lit_state.T_ss, lit_state.P_ss, lit_state.Y)
    indet = []
    n = 0
    while (hi - lo) / hi > tol_rel and n < max_bisect:
        mid = float(np.sqrt(lo * hi))            # log 중앙
        s = solve_cstr(T_in, P, phi, mid, init_TPY=init, eps=eps, H=H,
                       branch="bisect", **kw)
        res.states.append(s)
        n += 1
        if verbose:
            print(f"    [이분] τ={mid:.6e}  {s.status:>14s}  "
                  f"T_ss={s.T_ss:8.2f}  R={s.R_final:.2e}")
        if s.status == STATUS_INDET:
            indet.append(mid)
        if s.status == STATUS_LIT:
            hi = mid
            init = (s.T_ss, s.P_ss, s.Y)
        else:
            lo = mid
    res.tau_lit, res.tau_non = hi, lo
    res.tau_ext = float(np.sqrt(lo * hi))
    res.rel_width = (hi - lo) / hi
    res.n_bisect = n
    res.n_indeterminate = len(indet)
    if indet:
        res.indet_lo, res.indet_hi = float(min(indet)), float(max(indet))
    res.wall_time_s = time.perf_counter() - t0
    return res
