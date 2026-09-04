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
STATUS_EXT = "extinguished"
STATUS_INDET = "indeterminate"
STATUS_FAIL = "integrator_failure"

EXT_DT = 100.0          # T < T_in + 100 K 이면 붕괴로 본다

# 원소 보존 검사에서 **혼합물에 없는 원소를 제외**하는 문턱.
# 근거: 산화제가 'O2:1, N2:3.76' 이라 Ar 은 혼합물에 없다. 그런데 continuation
# 으로 넘어온 Y 에는 Ar 이 1e-34 수준의 수치 잡음으로 남고, 그 값을 분모로 쓴
# 상대오차가 5.47, 83.5 같은 값이 된다 (절대 편차는 6e-34). 이 가짜 위반이
# 체인 재시작을 계속 유발해 하강 스윕이 기어갔다. 실측 진단 기록:
#   최악 편차 5.4651e+00, 원소 Ar: -6.31e-34 vs 초기 1.41e-34
# 존재하는 원소(C,H,O,N)의 질량분율은 1e-2 규모이므로 1e-12 문턱이 안전하다.
ELEM_PRESENT_FLOOR = 1e-12
DEFAULT_H = 100.0       # 적분 지평 = H · τ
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
    R_final: float = float("nan")          # 무차원 잔차 (T + C/H/O)
    R_species_max_name: str = ""
    R_nox: float = float("nan")            # N 함유 종의 잔차 (별도 기록)
    nox_converged: bool = False
    X_NO_over_eq: float = float("nan")
    H_used: float = float("nan")
    t_to_steady_over_tau: float = float("nan")
    tau_actual: float = float("nan")       # m/ṁ 실측 (지정 τ와 일치해야 함)
    n_steps: int = 0
    wall_time_s: float = float("nan")
    elem_err_max: float = float("nan")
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
               mech: str = DEFAULT_MECH):
    """CSTR 을 구성한다. init_TPY 가 없으면 입구 혼합물의 HP 평형에서 시작."""
    inlet_gas = _inlet_gas(T_in, P, phi, fuel, oxidizer, mech)
    Y_in = np.array(inlet_gas.Y)
    h_in = float(inlet_gas.enthalpy_mass)

    gas = ct.Solution(mech)
    if init_TPY is None:
        g0 = _inlet_gas(T_in, P, phi, fuel, oxidizer, mech)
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


def solve_cstr(T_in: float, P: float, phi: float, tau: float,
               init_TPY: tuple[float, float, np.ndarray] | None = None,
               eps: float = 1e-6, H: float = DEFAULT_H,
               branch: str = "", volume: float = 1e-3,
               fuel: str = DEFAULT_FUEL, oxidizer: str = DEFAULT_OXIDIZER,
               mech: str = DEFAULT_MECH,
               multipliers: dict[int, float] | None = None) -> CSTRState:
    """CSTR 을 적분해 정상상태 여부를 **이진 판정**한다 (v8 §3.3).

    | 결과                                | 판정            |
    |-------------------------------------|-----------------|
    | T < T_in + 100 K 로 붕괴            | extinguished    |
    | T 높게 유지 + R < eps               | lit             |
    | 지평 H·τ 안에 어느 쪽도 아님        | indeterminate   |

    `indeterminate` 는 제외하지 않고 기록한다. 접선분기 근방의 임계 감속은
    버그가 아니라 물리다 (v8 §6-5).
    """
    t0 = time.perf_counter()
    b = build_cstr(T_in, P, phi, tau, init_TPY, volume, fuel, oxidizer, mech)
    reactor, net = b["reactor"], b["net"]
    if multipliers:
        for j, lam in multipliers.items():
            reactor.kinetics.set_multiplier(float(lam), int(j))
    Y_in, h_in = b["Y_in"], b["h_in"]

    ph = reactor.phase
    icho, inx = cho_indices(ph), n_indices(ph)
    names = list(ph.species_names)
    i_no = names.index("NO")

    # 혼합물에 실제로 존재하는 원소만 추적한다 (위 ELEM_PRESENT_FLOOR 참조)
    el0 = {e: v for e in ph.element_names
           if (v := float(ph.elemental_mass_fraction(e))) > ELEM_PRESENT_FLOOR}
    t_end = H * tau
    res = CSTRState(status=STATUS_INDET, T_in=T_in, P=P, phi=phi, tau=tau,
                    branch=branch, H_used=H, species_names=names)

    n_steps = 0
    elem_err = 0.0
    sumY_dev = 0.0
    t_steady = float("nan")
    R = float("nan")
    while net.time < t_end:
        if n_steps >= settings.ADOPTED_MAX_STEPS:
            res.status = STATUS_FAIL
            res.message = f"max_steps={settings.ADOPTED_MAX_STEPS} 도달 @ t={net.time:.4e}"
            break
        try:
            net.step()
        except ct.CanteraError as e:
            res.status = STATUS_FAIL
            res.message = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}"
            break
        n_steps += 1
        ph = reactor.phase

        # 건전성 (v8 §6, A4/A5) — 매 스텝
        sumY_dev = max(sumY_dev, abs(float(np.sum(ph.Y)) - 1.0))
        for e, v0 in el0.items():
            elem_err = max(elem_err,
                           abs(float(ph.elemental_mass_fraction(e)) - v0) / v0)

        # 소염 판정 (이진)
        if ph.T < T_in + EXT_DT:
            res.status = STATUS_EXT
            t_steady = net.time
            break

        # 해석적 RHS 잔차 (§3.2) — T 기반 판정을 쓰지 않는다
        dT, dY = cstr_rhs(reactor, float(b["mfc"].mass_flow_rate), Y_in, h_in)
        r_T = abs(dT) * tau / ph.T
        r_cho = np.abs(dY[icho]) * tau
        R = max(r_T, float(np.max(r_cho)))
        if R < eps:
            res.status = STATUS_LIT
            t_steady = net.time
            break

    ph = reactor.phase
    if res.status == STATUS_INDET and np.isnan(t_steady):
        t_steady = net.time
    # 최종 잔차·진단
    try:
        dT, dY = cstr_rhs(reactor, float(b["mfc"].mass_flow_rate), Y_in, h_in)
        r_T = abs(dT) * tau / ph.T
        r_cho = np.abs(dY[icho]) * tau
        k = int(icho[int(np.argmax(r_cho))])
        R = max(r_T, float(np.max(r_cho)))
        res.R_species_max_name = ("T" if r_T >= np.max(r_cho) else names[k])
        res.R_nox = float(np.max(np.abs(dY[inx]) * tau)) if inx.size else 0.0
        res.nox_converged = bool(res.R_nox < eps)
    except Exception as e:                                    # noqa: BLE001
        res.message += f" | RHS 평가 실패: {type(e).__name__}"

    res.R_final = R
    res.T_ss = float(ph.T)
    res.P_ss = float(ph.P)
    res.X = np.array(ph.X)
    res.Y = np.array(ph.Y)
    res.n_steps = n_steps
    res.t_to_steady_over_tau = float(t_steady / tau)
    res.tau_actual = float(reactor.mass / float(b["mfc"].mass_flow_rate))
    res.elem_err_max = elem_err
    res.sumY_dev_max = sumY_dev
    res.wall_time_s = time.perf_counter() - t0

    # 평형 근접도는 **정상상태 수렴과 다른 것**이다 (v8 §1). 별도 열로 기록.
    eqg = _inlet_gas(T_in, P, phi, fuel, oxidizer, mech)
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
               elem_tol: float = 1e-10, sumy_tol: float = 1e-8,
               verbose: bool = False, **kw) -> SweepResult:
    """점화 상태에서 τ 를 줄여가는 continuation. 첫 non-lit 에서 멈춘다.

    체인 오염 방지 (v3 §6-2, v8 §3.4): 매 스텝 원소 보존과 |ΣY−1| 을 확인하고,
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
