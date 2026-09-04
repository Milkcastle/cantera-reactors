"""0D 배치 반응기와 점화 지연.

설계 원칙:
  - `ct.Reactor`가 아니라 `ct.IdealGasReactor` / `ct.IdealGasConstPressureReactor`
    를 쓴다 (지시서 Phase 1-1). 온도를 직접 상태변수로 적분해 조건수가 낫다.
  - 정적('V') / 정압('P')을 **명시적 인자**로 받는다. UV/HP 혼동 방지
    (지시서 §4-1).
  - 매 호출 새 `ReactorNet` (지시서 §4 함정 9).
  - `advance()`가 요청 시간에 실제로 도달했는지 매번 확인 (§4 함정 10).
  - 매 출력 시점에 질량분율 건전성 검사 (§4 함정 8).
  - `clone=True`로 반응기가 Solution의 **독립 사본**을 갖게 한다. 호출자가
    넘긴 `gas` 객체는 적분 중에도 변하지 않으므로 상태 누수가 원천 차단된다
    (§4 함정 11). Cantera 3.2 이후의 기본 동작이기도 하다.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import cantera as ct
import numpy as np

from .mech import (PHASE0_ATOL, PHASE0_RTOL, check_state_sanity, element_moles,
                   make_gas)


class AdvanceFailure(RuntimeError):
    """advance()가 요청한 시간에 도달하지 못했는데 예외를 던지지 않은 경우."""


@dataclass
class BatchResult:
    """배치 적분 결과. 모든 배열은 SI 단위."""
    t: np.ndarray            # [s]
    T: np.ndarray            # [K]
    P: np.ndarray            # [Pa]
    X: np.ndarray            # [n_time, n_species] 몰분율
    Y_sum_err: np.ndarray    # |sum(Y) - 1| 각 시점
    Y_min: np.ndarray        # min(Y) 각 시점
    mass: float              # [kg] 반응기 질량 (닫힌계 — 불변)
    species_names: list[str]
    constant: str            # 'P' or 'V'
    rtol: float
    atol: float
    element_moles_start: dict = field(default_factory=dict)
    element_moles_end: dict = field(default_factory=dict)

    def x(self, name: str) -> np.ndarray:
        return self.X[:, self.species_names.index(name)]

    def element_rel_error(self) -> dict[str, float]:
        """원소별 원자 몰수 상대오차 (앵커 A4)."""
        out = {}
        for el, n0 in self.element_moles_start.items():
            n1 = self.element_moles_end[el]
            out[el] = abs(n1 - n0) / n0 if n0 > 0 else abs(n1 - n0)
        return out


def integrate_batch(
    gas: ct.Solution,
    t_end: float,
    constant: str = "P",
    rtol: float = PHASE0_RTOL,
    atol: float = PHASE0_ATOL,
    n_out: int = 400,
    log_time: bool = True,
    t_start_log: float = 1e-9,
) -> BatchResult:
    """단열 배치 반응기를 t_end까지 적분한다.

    Parameters
    ----------
    gas : 초기 상태가 설정된 Solution. **이 객체는 반응기에 소유되어 상태가 바뀐다.**
    constant : 'P' = 정압 단열 (HP에 대응), 'V' = 정적 단열 (UV에 대응).
    log_time : 출력 시점을 로그 등간격으로 (연소는 자릿수로 변한다 — §4 함정 14).
    """
    if constant not in ("P", "V"):
        raise ValueError(f"constant must be 'P' or 'V', got {constant!r}")

    check_state_sanity(gas, where="integrate_batch:init")

    if constant == "P":
        reactor = ct.IdealGasConstPressureReactor(gas, energy="on", clone=True)
    else:
        reactor = ct.IdealGasReactor(gas, energy="on", clone=True)

    net = ct.ReactorNet([reactor])           # 매 호출 새 net (§4 함정 9)
    net.rtol = rtol
    net.atol = atol

    mass = reactor.mass                      # 닫힌계: 불변
    el0 = element_moles(reactor.phase, mass)

    if log_time:
        times = np.concatenate(([0.0], np.logspace(np.log10(t_start_log),
                                                   np.log10(t_end), n_out)))
    else:
        times = np.linspace(0.0, t_end, n_out + 1)

    nt = len(times)
    ns = gas.n_species
    T = np.empty(nt); P = np.empty(nt); X = np.empty((nt, ns))
    ysum = np.empty(nt); ymin = np.empty(nt)

    for i, tt in enumerate(times):
        if tt > 0.0:
            t_reached = net.advance(tt)
            # §4 함정 10: advance()가 조용히 못 간 경우를 잡는다.
            if abs(t_reached - tt) > 1e-10 * max(1.0, abs(tt)):
                raise AdvanceFailure(
                    f"advance({tt:.6e}) returned t={t_reached:.6e} "
                    f"(diff {abs(t_reached-tt):.3e} s)"
                )
        th = reactor.phase
        check_state_sanity(th, where=f"integrate_batch:t={tt:.3e}")
        T[i] = th.T
        P[i] = th.P
        X[i, :] = th.X
        Yv = th.Y
        ysum[i] = abs(float(np.sum(Yv)) - 1.0)
        ymin[i] = float(np.min(Yv))

    el1 = element_moles(reactor.phase, mass)

    # 정압/정적 조건이 실제로 지켜졌는지 확인 (UV/HP 혼동 방지)
    if constant == "P":
        dP = np.max(np.abs(P - P[0])) / P[0]
        if dP > 1e-6:
            raise RuntimeError(f"constant='P'인데 압력이 {dP:.3e} 상대변화했다")

    return BatchResult(
        t=times, T=T, P=P, X=X, Y_sum_err=ysum, Y_min=ymin,
        mass=mass, species_names=list(gas.species_names),
        constant=constant, rtol=rtol, atol=atol,
        element_moles_start=el0, element_moles_end=el1,
    )


# ==========================================================================
# 점화 지연 (지시서 v1 §3 Phase 1 + 개정 v2 §7.3)
# ==========================================================================
# v2 §7.3의 핵심 경고: 저온 끝(1000 K)에서 점화하지 않는 케이스가 반드시 나온다.
# 그때 argmax(dT/dt)는 예외를 던지지 않고 **노이즈의 최댓값 인덱스를 조용히
# 반환**한다. 선행 kij 프로젝트의 np.argmin/NaN 사건과 같은 구조다.
# 따라서 이 모듈의 점화 함수는 tau만 반환하지 않고 status를 필수로 반환한다.

STATUS_IGNITED = "ignited"
STATUS_NO_IGNITION = "no_ignition"
STATUS_INTEGRATOR_FAILURE = "integrator_failure"

# ignited 판정 3조건 (v2 §7.3-2). 셋을 **동시에** 만족해야 한다.
DT_IGN = 400.0        # (i)  ΔT > 400 K 도달
DTDT_MIN = 1.0e5      # (ii) max(dT/dt) > 1e5 K/s
# (iii) 최대점 인덱스가 첫/끝 출력점이 아님 — 아래 코드에서 검사

DEFAULT_MAX_STEPS = 200_000
# GRI-Mech 3.0 NASA 다항식의 상한 분포:
#   3000 K: CH3O 1종 / 3500 K: 27종(주요종 전부) / 4000 K: 2종 / 5000 K: 10종 / 6000 K: 13종
# Cantera의 ChemEquil 경고는 최소값(3000 K, CH3O)을 기준으로 나오지만,
# 연소 후 가스에서 X_CH3O ~ 1e-15~1e-12 이라 평형 조성에 영향이 없다.
# 실질 한계는 주요종의 3500 K다.
THERMO_TMAX_MAJOR = 3500.0
# [s] 초기 적분 상한. 미점화 시 10배씩 최대 3회 재시도 (최대 1e4 s).
# 10 s로 잡은 근거: 1000 K, 1 atm, φ=1의 τ가 1.07 s라 1 s로 두면 저온 케이스가
# 매번 재시도로 두 번 적분된다. 미점화 혼합물은 스텝이 거의 안 들어가므로
# (800 K 시험에서 0.1 s까지 26스텝) 상한을 키우는 쪽이 순비용이 낮다.
DEFAULT_T_MAX = 10.0


@dataclass
class IgnitionResult:
    """점화 지연 계산 결과.

    **status를 확인하지 않고 tau를 쓰면 안 된다.** 미점화 케이스의 tau는
    NaN이며, A8 Arrhenius 회귀에는 status == 'ignited'만 투입한다 (v2 §7.3-4).
    """
    status: str
    T0: float
    P0: float
    phi: float
    constant: str
    # 세 정의 (v1 §3 Phase 1-2)
    tau1: float = float("nan")   # max(dT/dt) 시점 [s]
    tau2: float = float("nan")   # OH 몰분율 최대 시점 [s]
    tau3: float = float("nan")   # T = T0 + 400 K 도달 시점 [s]
    tau_ratio: float = float("nan")   # max/min of (tau1, tau2, tau3)
    # 판정 3조건의 실제 값
    dT_max: float = float("nan")
    max_dTdt: float = float("nan")
    argmax_dTdt_index: int = -1
    n_points: int = 0
    cond_i: bool = False
    cond_ii: bool = False
    cond_iii: bool = False
    # 적분 정보
    rtol: float = float("nan")
    atol: float = float("nan")
    max_steps: int = 0
    n_steps: int = 0
    t_end_used: float = float("nan")   # 마지막 시도의 t_max
    t_reached: float = float("nan")    # 실제로 적분이 도달한 시각
    n_retries: int = 0
    wall_time_s: float = float("nan")
    # 최종 상태
    T_final: float = float("nan")
    P_final: float = float("nan")
    X_final: np.ndarray | None = None
    species_names: list[str] = field(default_factory=list)
    # 건전성 (스텝 단위 — 출력점 샘플링이 아니다)
    max_Ysum_err: float = float("nan")
    min_Y: float = float("nan")
    # OH 평탄역 진단 (v3 §7.4 스키마)
    X_OH_peak: float = float("nan")
    X_OH_eq: float = float("nan")
    oh_overshoot: float = float("nan")     # peak / equilibrium
    oh_window_99: float = float("nan")     # X_OH >= 0.99*peak 인 시간 창 폭 [s]
    oh_window_closed: bool = False         # 창이 적분 구간 안에서 닫혔는가
    tau_window_ratio: float = float("nan")  # oh_window_99 / tau1
    tau_def_flag: bool = False             # tau_window_ratio > 2
    # 열역학 외삽 감시 (§0-⑤ / §4 방어 로직)
    T_eq_K: float = float("nan")
    thermo_extrap_flag: bool = False       # T_eq > 3500 K (주요 27종의 Tmax)
    # v4 §8.3 추가 열
    tau3_defined: bool = False             # ΔT_total >= 400 K 여야 τ3가 정의된다
    dT_total: float = float("nan")         # T_final - T0 [K]
    tau_r: float = float("nan")            # OH 완화 시간상수 [s] (깨끗한 척도)
    tau_r_over_tau1: float = float("nan")
    tau_r_r2: float = float("nan")         # 지수 감쇠 회귀의 R²
    tau_r_status: str = ""                 # ok / no_overshoot / insufficient_decay
    # τ1 해상도 진단
    tau1_raw: float = float("nan")       # 격자점 그대로
    tau1_local_dt_over_tau: float = float("nan")  # 국소 스텝폭 / tau1
    message: str = ""

    def as_row(self) -> dict:
        """CSV 한 행으로."""
        return {
            "T0_K": self.T0, "P0_atm": self.P0 / ct.one_atm, "phi": self.phi,
            "constant": self.constant, "status": self.status,
            "tau1_s": self.tau1, "tau2_s": self.tau2, "tau3_s": self.tau3,
            "tau_ratio_max_over_min": self.tau_ratio,
            "dT_max_K": self.dT_max, "max_dTdt_K_per_s": self.max_dTdt,
            "cond_i_dT400": self.cond_i, "cond_ii_dTdt": self.cond_ii,
            "cond_iii_interior": self.cond_iii,
            "argmax_index": self.argmax_dTdt_index, "n_points": self.n_points,
            "rtol": self.rtol, "atol": self.atol, "max_steps": self.max_steps,
            "n_steps": self.n_steps, "t_end_used_s": self.t_end_used,
            "t_reached_s": self.t_reached,
            "X_OH_peak": self.X_OH_peak, "X_OH_eq": self.X_OH_eq,
            "oh_overshoot": self.oh_overshoot,
            "oh_window_99": self.oh_window_99,
            "oh_window_closed": self.oh_window_closed,
            "tau_window_ratio": self.tau_window_ratio,
            "tau_def_flag": self.tau_def_flag,
            "T_eq_K": self.T_eq_K,
            "thermo_extrap_flag": self.thermo_extrap_flag,
            "tau3_defined": self.tau3_defined,
            "dT_total": self.dT_total,
            "tau_r": self.tau_r,
            "tau_r_over_tau1": self.tau_r_over_tau1,
            "tau_r_r2": self.tau_r_r2,
            "tau_r_status": self.tau_r_status,
            "tau3_over_tau1_minus_1": (abs(self.tau3 / self.tau1 - 1.0)
                                       if self.tau1 > 0 else float("nan")),
            "tau2_over_tau1": (self.tau2 / self.tau1
                               if self.tau1 > 0 else float("nan")),
            "n_retries": self.n_retries, "wall_time_s": self.wall_time_s,
            "T_final_K": self.T_final, "P_final_atm": self.P_final / ct.one_atm,
            "max_Ysum_err": self.max_Ysum_err, "min_Y": self.min_Y,
            "tau1_raw_s": self.tau1_raw,
            "tau1_local_dt_over_tau": self.tau1_local_dt_over_tau,
            "message": self.message,
        }


def _analytic_dTdt(gas: ct.Solution, constant: str) -> float:
    """에너지식에서 dT/dt를 **해석적으로** 계산한다 [K/s].

    유한차분을 쓰지 않는 이유: tau1을 유효숫자 3자리로 보고해야 하는데,
    유한차분은 격자 간격에 정확도가 직접 묶인다. 아래 식은 적분 격자와
    무관하게 정확하다.

        정적(V):  rho * c_v * dT/dt = -sum_i  u_bar_i * omega_dot_i
        정압(P):  rho * c_p * dT/dt = -sum_i  h_bar_i * omega_dot_i

    u_bar_i, h_bar_i : 부분몰 내부에너지/엔탈피 [J/kmol]
    omega_dot_i      : 순생성속도 [kmol/m^3/s]
    -> 분자 [J/(m^3 s)], 분모 [J/(m^3 K)] 이므로 결과는 [K/s]. 단위 일관.

    부수 효과: 이 식은 Phase 3 PFR의 dT/dz 식과 같은 에너지식이다.
    """
    w = gas.net_production_rates                       # kmol/m^3/s
    if constant == "V":
        e_bar = gas.partial_molar_int_energies         # J/kmol
        denom = gas.density * gas.cv_mass              # J/(m^3 K)
    else:
        e_bar = gas.partial_molar_enthalpies           # J/kmol
        denom = gas.density * gas.cp_mass              # J/(m^3 K)
    return float(-np.dot(e_bar, w) / denom)


def _parabolic_peak(x: np.ndarray, y: np.ndarray, i: int) -> float:
    """격자점 i 부근에서 y의 최대 위치를 2차 보간으로 정밀화한다.

    격자가 등간격이 아니므로 polyfit(deg=2)로 푼다. 볼록(위로) 이 아니거나
    꼭짓점이 [x_{i-1}, x_{i+1}] 밖으로 나가면 격자점을 그대로 돌려준다.
    """
    if i <= 0 or i >= len(x) - 1:
        return float(x[i])
    xs, ys = x[i - 1:i + 2], y[i - 1:i + 2]
    x0 = xs[1]
    try:
        a, b, _ = np.polyfit(xs - x0, ys, 2)
    except (np.linalg.LinAlgError, ValueError):
        return float(x[i])
    if a >= 0:                       # 위로 볼록이 아니면 최댓값이 아님
        return float(x[i])
    xv = x0 - b / (2 * a)
    if not (xs[0] <= xv <= xs[2]):
        return float(x[i])
    return float(xv)


def _level_window(t: np.ndarray, y: np.ndarray, level: float) -> float:
    """y >= level 인 시간 창의 폭. 양쪽 교차점을 **선형보간**으로 잡는다.

    격자점을 그대로 빼면(t[hi] - t[lo]) 창 폭이 국소 스텝폭만큼 양자화된다.
    v3 §5-1의 규칙(파생량을 격자에서 유한차분하지 않는다)을 따른다.

    주의 — 이 지표에는 원리적 한계가 있다. y가 최댓값 뒤에 평형값으로
    수렴하는 경우, `level`이 평형값보다 낮으면 창이 영원히 닫히지 않는다.
    즉 이 지표가 의미를 가지려면 `level > y_eq`, 곧
    `frac > y_eq / y_peak = 1 / overshoot` 이어야 한다.
    실제로 2200 K, φ=1.5, 1 atm에서 overshoot = 1.052 이므로
    1/overshoot = 0.9506 이고, frac=0.95로 재면 W가 52초로 발산한다.
    **따라서 이 창 폭은 라디칼 완화 시간척도의 깨끗한 대리량이 아니다** —
    완화 속도와 오버슛 진폭을 함께 잰다. 깨끗한 척도는 `oh_relaxation_time()`.
    """
    idx = np.nonzero(y >= level)[0]
    if idx.size == 0:
        return float("nan")
    lo, hi = int(idx[0]), int(idx[-1])
    if lo > 0 and y[lo] != y[lo - 1]:
        f = (level - y[lo - 1]) / (y[lo] - y[lo - 1])
        t_lo = t[lo - 1] + f * (t[lo] - t[lo - 1])
    else:
        t_lo = t[lo]
    if hi < len(t) - 1 and y[hi] != y[hi + 1]:
        f = (y[hi] - level) / (y[hi] - y[hi + 1])
        t_hi = t[hi] + f * (t[hi + 1] - t[hi])
    else:
        t_hi = t[hi]
    return float(t_hi - t_lo)


def _first_crossing(t: np.ndarray, T: np.ndarray, level: float) -> float:
    """T가 level을 처음 넘는 시각을 선형보간으로. 못 넘으면 NaN."""
    idx = np.nonzero(T >= level)[0]
    if idx.size == 0:
        return float("nan")
    j = int(idx[0])
    if j == 0:
        return float(t[0])
    T0_, T1_ = T[j - 1], T[j]
    if T1_ == T0_:
        return float(t[j])
    f = (level - T0_) / (T1_ - T0_)
    return float(t[j - 1] + f * (t[j] - t[j - 1]))


RELAX_BAND = (0.2, 0.8)   # τ_r 회귀에 쓰는 정규화 진폭 구간
RELAX_STOP = 0.15         # 진폭이 이만큼 줄면 적분을 멈춘다 (BAND 하한보다 아래)


def _fit_relaxation(t: np.ndarray, oh: np.ndarray, x_eq: float
                    ) -> tuple[float, float, str]:
    """피크 이후 (X_OH - X_OH_eq)의 지수 감쇠 시간상수 τ_r 를 회귀로 구한다.

    왜 99% 창 폭(W)이 아니라 이 양인가 — v3 §7.1-1 재조사에서 확인된 것:
    W는 문턱 준위가 평형값보다 낮으면 아예 닫히지 않는다(frac > 1/overshoot
    일 때만 정의). 즉 W는 **완화 속도와 오버슛 진폭을 혼합 측정**한다.
    τ_r은 문턱과 무관하므로 "무엇이 완화를 지배하는가"를 판정할 수 있다.

    반환: (tau_r, r2, status)
    """
    k = int(np.argmax(oh))
    pk = float(oh[k])
    amp = pk - x_eq
    if amp <= 0:
        return float("nan"), float("nan"), "no_overshoot"
    tail_t, tail_y = t[k:], oh[k:]
    norm = (tail_y - x_eq) / amp
    m = (norm >= RELAX_BAND[0]) & (norm <= RELAX_BAND[1]) & (norm > 0)
    if int(m.sum()) < 5:
        return float("nan"), float("nan"), "insufficient_decay"
    s, c = np.polyfit(tail_t[m], np.log(norm[m]), 1)
    if s >= 0:
        return float("nan"), float("nan"), "insufficient_decay"
    ly = np.log(norm[m])
    pred = s * tail_t[m] + c
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = (1.0 - float(np.sum((ly - pred) ** 2)) / ss_tot) if ss_tot > 0 else float("nan")
    return float(-1.0 / s), r2, "ok"


def _run_once(T: float, P: float, phi: float, constant: str, t_max: float,
              rtol: float, atol: float, max_steps: int,
              fuel: str, oxidizer: str, mech: str,
              stop_factor: float, x_oh_eq: float,
              multipliers: dict[int, float] | None = None) -> tuple[dict, str]:
    """t_max까지 한 번 적분하고 진단량을 모은다.

    `net.advance(고정 격자)`가 아니라 `net.step()`으로 **적분기 내부 스텝마다**
    기록한다. 이유가 두 가지다:
      1. CVODES는 점화 순간에 스텝을 자동으로 촘촘하게 잡는다. 필요한 곳에
         정확히 해상도가 생기므로 tau1을 고정 격자보다 훨씬 잘 잡는다.
      2. 질량분율 건전성 검사가 **출력점 샘플링이 아니라 스텝 단위**가 된다
         (v2 §6 첫 지적).
    """
    gas = make_gas(T, P, phi, fuel=fuel, oxidizer=oxidizer, mech=mech)
    if multipliers:
        # 속도상수만 스케일한다. Cantera는 역속도를 k_f/K_c 로 계산하므로
        # **정·역이 함께 스케일되어 평형은 불변**이다 (v5 §2.3).
        # 즉 이 섭동은 순수하게 kinetics만 건드린다 — 열역학은 그대로다.
        for j, lam in multipliers.items():
            gas.set_multiplier(float(lam), int(j))
    if constant == "V":
        reactor = ct.IdealGasReactor(gas, energy="on", clone=True)
    else:
        reactor = ct.IdealGasConstPressureReactor(gas, energy="on", clone=True)
    net = ct.ReactorNet([reactor])
    net.rtol, net.atol = rtol, atol

    ph = reactor.phase
    i_oh = ph.species_index("OH")

    ts, Ts, Ps, dTs, ohs = [0.0], [ph.T], [ph.P], [_analytic_dTdt(ph, constant)], [ph.X[i_oh]]
    ysum_err, ymin = [abs(float(np.sum(ph.Y)) - 1.0)], [float(np.min(ph.Y))]

    t_marker = float("nan")     # ΔT = 400 K 도달 시각 (조기 종료 기준점)
    n_steps = 0
    err_msg = ""
    # OH 평탄역이 닫혔는지 추적한다. stop_factor*t_marker만으로 멈추면
    # 고온(2200 K)에서 OH 99% 창이 잘려 창 폭이 과소평가된다 — 실제로
    # 2200 K/φ=1.5의 창 폭(6.1e-5 s)은 5*t_marker(7.3e-5 s)에 육박한다.
    oh_max, oh_argmax = ohs[0], 0
    oh_window_closed = False
    relax_decayed = False
    while True:
        if n_steps >= max_steps:
            err_msg = (f"max_steps={max_steps} 도달 (t={net.time:.6e} s / "
                       f"t_max={t_max:.6e} s)")
            break
        try:
            net.step()
        except ct.CanteraError as e:
            err_msg = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}"
            break
        n_steps += 1
        ph = reactor.phase
        ts.append(net.time); Ts.append(ph.T); Ps.append(ph.P)
        dTs.append(_analytic_dTdt(ph, constant)); ohs.append(ph.X[i_oh])
        Yv = ph.Y
        ysum_err.append(abs(float(np.sum(Yv)) - 1.0)); ymin.append(float(np.min(Yv)))

        oh_now = ohs[-1]
        if oh_now > oh_max:
            oh_max, oh_argmax = oh_now, len(ohs) - 1
        elif len(ohs) - 1 > oh_argmax and oh_now < 0.99 * oh_max:
            oh_window_closed = True
        # τ_r 회귀는 정규화 진폭 [0.2, 0.8] 구간을 쓴다. 그 아래까지
        # 내려가야 회귀 구간이 확보된다 (v4 §8.3).
        if not relax_decayed and len(ohs) - 1 > oh_argmax:
            amp0 = oh_max - x_oh_eq
            if amp0 <= 0 or (oh_now - x_oh_eq) < RELAX_STOP * amp0:
                relax_decayed = True

        if np.isnan(t_marker) and ph.T >= T + DT_IGN:
            t_marker = net.time
        # 조기 종료: 점화가 확인되고, 피크를 충분히 지나쳤으며,
        # OH 99% 평탄역이 닫혔고, 완화 진폭이 회귀 구간 아래로 내려간 뒤 멈춘다.
        # (마지막 점이 argmax가 되는 것을 막기 위해 여유를 둔다 — 조건 (iii))
        if (not np.isnan(t_marker) and net.time >= stop_factor * t_marker
                and oh_window_closed and relax_decayed):
            break
        if net.time >= t_max:
            break

    return ({
        "t": np.array(ts), "T": np.array(Ts), "P": np.array(Ps),
        "dTdt": np.array(dTs), "X_OH": np.array(ohs),
        "ysum_err": np.array(ysum_err), "ymin": np.array(ymin),
        "n_steps": n_steps, "t_reached": ts[-1],
        "oh_window_closed": oh_window_closed,
        "relax_decayed": relax_decayed,
        "X_final": np.array(reactor.phase.X),
        "species_names": list(reactor.phase.species_names),
    }, err_msg)


def ignition_delay(
    T: float,
    P: float,
    phi: float,
    constant: str = "V",
    rtol: float = 1e-10,
    atol: float = 1e-18,
    max_steps: int = DEFAULT_MAX_STEPS,
    t_max: float = DEFAULT_T_MAX,
    max_retries: int = 3,
    fuel: str = "CH4",
    oxidizer: str = "O2:1, N2:3.76",
    mech: str = "gri30.yaml",
    stop_factor: float = 5.0,
    multipliers: dict[int, float] | None = None,
    x_oh_eq_override: float | None = None,
) -> IgnitionResult:
    """점화 지연을 세 정의로 동시에 계산한다.

    v2 §7.3 방어 로직:
      - status를 필수 반환 (`ignited` / `no_ignition` / `integrator_failure`)
      - ignited는 3조건 **동시** 충족: (i) ΔT>400 K, (ii) max dT/dt > 1e5 K/s,
        (iii) argmax 인덱스가 첫/끝 점이 아님
      - 미점화 시 t_max를 10배로 늘려 최대 3회 재시도 후 no_ignition 확정
    """
    if constant not in ("P", "V"):
        raise ValueError(f"constant must be 'P' or 'V', got {constant!r}")

    t0 = time.perf_counter()
    res = IgnitionResult(status=STATUS_NO_IGNITION, T0=T, P0=P, phi=phi,
                         constant=constant, rtol=rtol, atol=atol,
                         max_steps=max_steps)

    # 평형 기준해를 먼저 구한다. X_OH_eq 는 적분 종료 조건(완화 진폭)에도
    # 쓰이므로 루프 밖에서 한 번만 계산한다.
    eq = make_gas(T, P, phi, fuel=fuel, oxidizer=oxidizer, mech=mech)
    with warnings.catch_warnings():
        # Cantera는 T > 3000 K에서 UserWarning을 낸다. 그 3000 K는
        # **CH3O 단 1종**의 NASA 다항식 상한이고, 연소 후 가스에서
        # X_CH3O ~ 1e-15~1e-12 이라 평형 조성에 영향이 없다.
        # 주요 27종(H2,H,O,O2,OH,H2O,CO,CO2,CH4,...)의 상한은 3500 K다.
        # 따라서 경고를 삼키되, **3500 K 초과는 플래그로 남긴다.**
        warnings.simplefilter("ignore", UserWarning)
        eq.equilibrate("UV" if constant == "V" else "HP")
    res.T_eq_K = float(eq.T)
    res.thermo_extrap_flag = bool(eq.T > THERMO_TMAX_MAJOR)
    res.X_OH_eq = float(eq.X[eq.species_index("OH")])

    # `equilibrate` 는 **열역학적 완전 평형**이다. 반응 경로를 막으면
    # (multiplier = 0) kinetic 계의 점근값은 그 평형이 아니라 **구속평형**이
    # 되므로, X_OH(t) 는 X_OH_eq 로 수렴하지 않는다. 그 상태에서 τ_r 을
    # (X_OH − X_OH_eq) 의 지수 감쇠로 정의하면 회귀가 성립하지 않는다.
    # 그런 경우 호출자가 실측 점근값을 넘긴다.
    if x_oh_eq_override is not None:
        res.X_OH_eq = float(x_oh_eq_override)

    t_try = t_max
    for attempt in range(max_retries + 1):
        d, err = _run_once(T, P, phi, constant, t_try, rtol, atol, max_steps,
                           fuel, oxidizer, mech, stop_factor, res.X_OH_eq,
                           multipliers)
        res.n_retries = attempt
        res.t_end_used = t_try
        res.n_steps = d["n_steps"]
        res.t_reached = float(d["t_reached"])
        res.n_points = len(d["t"])
        res.T_final = float(d["T"][-1]); res.P_final = float(d["P"][-1])
        res.X_final = d["X_final"]; res.species_names = d["species_names"]
        res.max_Ysum_err = float(np.max(d["ysum_err"]))
        res.min_Y = float(np.min(d["ymin"]))
        res.dT_max = float(np.max(d["T"]) - T)
        res.max_dTdt = float(np.max(d["dTdt"]))

        if err:
            res.status = STATUS_INTEGRATOR_FAILURE
            res.message = err
            res.wall_time_s = time.perf_counter() - t0
            return res

        # --- ignited 판정 3조건 (v2 §7.3-2) -------------------------------
        i_max = int(np.argmax(d["dTdt"]))
        res.argmax_dTdt_index = i_max
        res.cond_i = bool(res.dT_max > DT_IGN)
        res.cond_ii = bool(res.max_dTdt > DTDT_MIN)
        res.cond_iii = bool(0 < i_max < len(d["dTdt"]) - 1)

        if res.cond_i and res.cond_ii and res.cond_iii:
            t_arr = d["t"]
            res.tau1_raw = float(t_arr[i_max])
            res.tau1 = _parabolic_peak(t_arr, d["dTdt"], i_max)
            if res.tau1 > 0:
                res.tau1_local_dt_over_tau = float(
                    (t_arr[i_max + 1] - t_arr[i_max - 1]) / res.tau1)
            j_oh = int(np.argmax(d["X_OH"]))
            res.tau2 = _parabolic_peak(t_arr, d["X_OH"], j_oh)
            res.tau3 = _first_crossing(t_arr, d["T"], T + DT_IGN)

            # --- OH 평탄역 진단 (v3 §4, §7.4) -----------------------------
            oh = d["X_OH"]
            pk = float(np.max(oh))
            res.X_OH_peak = pk
            # 교차점을 선형보간으로 잡는다. 격자점을 그대로 빼면 v3 §5-1
            # ("파생량을 출력격자에서 유한차분하지 마라")을 어기는 셈이다.
            # 실측 영향은 0.2~1.2% 수준이지만 규칙은 규칙이다.
            res.oh_window_99 = _level_window(t_arr, oh, 0.99 * pk)
            res.oh_window_closed = bool(d["oh_window_closed"])
            if res.X_OH_eq > 0:
                res.oh_overshoot = pk / res.X_OH_eq
            if res.tau1 > 0:
                res.tau_window_ratio = res.oh_window_99 / res.tau1
                res.tau_def_flag = bool(res.tau_window_ratio > 2.0)

            # --- τ_r: 오염되지 않은 완화 시간척도 (v4 §8.3) ---------------
            res.tau_r, res.tau_r_r2, res.tau_r_status = _fit_relaxation(
                t_arr, oh, res.X_OH_eq)
            if res.tau1 > 0 and np.isfinite(res.tau_r):
                res.tau_r_over_tau1 = res.tau_r / res.tau1

            # --- τ3 정의 가능 여부 (v4 §1: 게이트에서 제외하되 건수 보고) ---
            res.dT_total = float(res.T_final - T)
            res.tau3_defined = bool(res.cond_i and np.isfinite(res.tau3))
            taus = [x for x in (res.tau1, res.tau2, res.tau3)
                    if np.isfinite(x) and x > 0]
            res.tau_ratio = max(taus) / min(taus) if len(taus) == 3 else float("nan")
            res.status = STATUS_IGNITED
            if j_oh in (0, len(d["X_OH"]) - 1):
                res.message = (f"주의: OH 최대점이 경계 인덱스({j_oh}/"
                               f"{len(d['X_OH'])-1})다. tau2 신뢰 불가")
            res.wall_time_s = time.perf_counter() - t0
            return res

        # --- 미점화 → t_max 10배로 재시도 (v2 §7.3-3) ----------------------
        if attempt < max_retries:
            t_try *= 10.0

    res.status = STATUS_NO_IGNITION
    res.dT_total = float(res.T_final - T)
    res.message = (
        f"t_max={t_try:.3e} s까지 미점화 (재시도 {max_retries}회). "
        f"조건 (i) ΔT>{DT_IGN:.0f}K: {res.cond_i} (실제 ΔT={res.dT_max:.2f} K), "
        f"(ii) max dT/dt>{DTDT_MIN:.0e}: {res.cond_ii} "
        f"(실제 {res.max_dTdt:.3e} K/s), "
        f"(iii) argmax 내부점: {res.cond_iii} "
        f"(index {res.argmax_dTdt_index}/{res.n_points - 1})"
    )
    res.wall_time_s = time.perf_counter() - t0
    return res
