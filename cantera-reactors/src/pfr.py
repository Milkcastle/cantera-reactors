"""PFR — 두 가지 독립 정식화 (Phase 3, 지시서 v17).

개정 v2 §7.2 / v4 §7.2 / v17 §3.1:
    `IdealGasConstPressureReactor`를 시간 적분해 z = ∫u dt 로 매핑하는 것은
    **금지**한다. 정압 배치 반응기와 같은 객체이므로 A9가 항등식이 된다.

따라서 방법 (a)는 **z를 독립변수로 하는 ODE**를 직접 세운다
(정압 · 정단면적 · 단열 · 축방향 확산 없음):

    dY_i/dz = ω̇_i M_i / G                       [1/m]
    dT/dz   = −(1/(G c_p)) Σ_i h̄_i ω̇_i           [K/m]
    dt/dz   = 1/u = ρ/G                           [s/m]
    G = ρ u = ṁ/A = const                         [kg/(m² s)]
    ρ = P M̄ /(R T)

단위: ω̇ [kmol/(m³ s)], M [kg/kmol], h̄ [J/kmol], c_p [J/(kg K)], G [kg/(m² s)].
    ω̇ M / G       -> (kg/(m³ s)) / (kg/(m² s)) = 1/m                ✓
    h̄ ω̇ /(G c_p)  -> (J/(m³ s)) / (J/(m² s K))  = K/m                ✓
    ρ/G           -> (kg/m³)/(kg/(m² s))       = s/m                ✓

적분은 `scipy.integrate.solve_ivp(method='Radau')`. **Cantera는 ω̇, h̄, c_p, ρ
공급자로만 쓴다.** 매 RHS 호출에서 상태를 **전부** 재설정한다 (§4 함정 11).

상태 설정은 `set_unnormalized_mass_fractions` 로 한다. `TPY` 세터는 Y 를
정규화하고 음수를 0 으로 자르므로 RHS 가 적분기가 보는 상태와 다른 상태에서
평가되어 Jacobian 이 매끄럽지 않게 된다 (Cantera 의 반응기도 내부적으로
비정규화 세터를 쓴다).

방법 (b) N단 CSTR 직렬은 `n_cstr_series` — Phase 2 의 `solve_cstr` 를 단마다
호출하며, **각 단의 초기조건은 그 단의 유입 상태**로 한다 (v17 §3.2, 아래 주석).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field

import cantera as ct
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from . import cstr as C


# ==========================================================================
# 방법 (a) — z 도메인 독립 정식화
# ==========================================================================
@dataclass
class PFRResult:
    """PFR 해. 모든 배열은 SI 단위이며 첫 축 길이가 같다 (적분기 내부 스텝)."""
    z: np.ndarray                 # 축방향 좌표 [m]
    t: np.ndarray                 # 체류시간 [s]  (dt/dz = 1/u 공적분)
    T: np.ndarray                 # [K]
    Y: np.ndarray                 # [n_z, n_species] 질량분율
    u: np.ndarray                 # 축방향 속도 [m/s]
    rho: np.ndarray               # 밀도 [kg/m^3]
    G_check: np.ndarray           # ρu 재계산값 [kg/(m^2 s)] — 매 출력점 보존 확인
    dTdt: np.ndarray              # 해석적 dT/dt = u dT/dz [K/s]
    P: float = float("nan")       # [Pa]
    G: float = float("nan")       # [kg/(m^2 s)]
    species_names: list[str] = field(default_factory=list)
    rtol: float = float("nan")
    atol_T: float = float("nan")
    atol_Y: float = float("nan")
    atol_t: float = float("nan")
    nfev: int = 0
    njev: int = 0
    nlu: int = 0
    n_steps: int = 0
    wall_time_s: float = float("nan")
    status: int = -99
    message: str = ""
    z_event: float = float("nan")  # t(z) = t_target 이벤트 위치 (L 결정용)
    sol: object = None             # 조밀 출력 (OdeSolution)

    def y_of(self, name: str) -> np.ndarray:
        return self.Y[:, self.species_names.index(name)]


class _ZRHS:
    """z 도메인 RHS. 상태 y = [T, Y_0..Y_{n-1}, t]."""

    def __init__(self, gas: ct.Solution, P: float, G: float):
        self.gas = gas
        self.P = P
        self.G = G
        self.W = np.array(gas.molecular_weights)
        self.ns = gas.n_species
        self.nfev = 0

    def set_state(self, T: float, Y: np.ndarray) -> ct.Solution:
        g = self.gas
        g.set_unnormalized_mass_fractions(Y)
        g.TP = T, self.P
        return g

    def __call__(self, z: float, y: np.ndarray) -> np.ndarray:
        self.nfev += 1
        T = y[0]
        Y = y[1:1 + self.ns]
        g = self.set_state(T, Y)
        wdot = g.net_production_rates              # kmol/m^3/s
        hbar = g.partial_molar_enthalpies          # J/kmol
        cp = g.cp_mass                             # J/kg/K
        rho = g.density                            # kg/m^3
        out = np.empty_like(y)
        out[1:1 + self.ns] = wdot * self.W / self.G
        out[0] = -float(np.dot(hbar, wdot)) / (self.G * cp)
        out[-1] = rho / self.G
        return out

    def dTdt(self, T: float, Y: np.ndarray) -> float:
        """해석적 dT/dt = u dT/dz = −Σh̄ω̇/(ρ c_p) [K/s]."""
        g = self.set_state(T, Y)
        return float(-np.dot(g.partial_molar_enthalpies, g.net_production_rates)
                     / (g.density * g.cp_mass))


def integrate_pfr_z(
    T_in: float,
    P: float,
    Y_in: np.ndarray,
    G: float,
    z_end: float,
    rtol: float = 1e-10,
    atol_T: float = 1e-6,
    atol_Y: float = 1e-18,
    atol_t: float = 1e-15,
    t_target: float | None = None,
    mech: str = "gri30.yaml",
    dense: bool = True,
    max_step: float = np.inf,
    multipliers: dict[int, float] | None = None,
) -> PFRResult:
    """축 좌표 z를 독립변수로 하는 정압 PFR을 scipy Radau로 적분한다.

    `atol` 은 **배열**로 준다 (v17 §3.1, §5 함정 4): T ~ 1e3 K, Y ~ 1e-15.
    t_target 이 주어지면 t(z) = t_target 에서 멈추는 종료 이벤트를 건다
    (L 결정용 사전 실행, v17 §3.4).
    """
    gas = ct.Solution(mech)
    gas.TPY = T_in, P, Y_in
    if multipliers:                       # Phase 4: 경로 차단 (src/nox.py)
        for j, lam in multipliers.items():
            gas.set_multiplier(float(lam), int(j))
    ns = gas.n_species
    rhs = _ZRHS(gas, P, G)

    y0 = np.concatenate(([T_in], np.array(gas.Y), [0.0]))
    atol = np.concatenate(([atol_T], np.full(ns, atol_Y), [atol_t]))

    events = None
    if t_target is not None:
        def ev(z, y):
            return y[-1] - t_target
        ev.terminal = True
        ev.direction = 1
        events = [ev]

    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, z_end), y0, method="Radau", rtol=rtol,
                    atol=atol, dense_output=dense, events=events,
                    max_step=max_step)
    wall = time.perf_counter() - t0

    z = sol.t
    Yarr = sol.y[1:1 + ns, :].T
    Tarr = sol.y[0, :]
    tarr = sol.y[-1, :]
    rho = np.empty(z.size); dTdt = np.empty(z.size)
    for k in range(z.size):
        g = rhs.set_state(Tarr[k], Yarr[k])
        rho[k] = g.density
        dTdt[k] = rhs.dTdt(Tarr[k], Yarr[k])
    u = G / rho
    z_ev = float("nan")
    if events is not None and sol.t_events[0].size:
        z_ev = float(sol.t_events[0][0])

    return PFRResult(
        z=z, t=tarr, T=Tarr, Y=Yarr, u=u, rho=rho, G_check=rho * u,
        dTdt=dTdt, P=P, G=G, species_names=list(gas.species_names),
        rtol=rtol, atol_T=atol_T, atol_Y=atol_Y, atol_t=atol_t,
        nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu),
        n_steps=int(z.size - 1), wall_time_s=wall, status=int(sol.status),
        message=str(sol.message), z_event=z_ev, sol=sol if dense else None,
    )


# ==========================================================================
# 기준해 — 정압 배치 (Cantera CVODES), 내부 스텝 단위 기록
# ==========================================================================
@dataclass
class BatchTrace:
    t: np.ndarray        # [s]
    T: np.ndarray        # [K]
    Y: np.ndarray        # [n_t, n_species]
    rho: np.ndarray      # [kg/m^3]
    P: np.ndarray        # [Pa]
    dTdt: np.ndarray     # 해석적 [K/s]
    species_names: list[str]
    rtol: float
    atol: float
    n_steps: int
    wall_time_s: float


def batch_trace(T_in: float, P: float, Y_in: np.ndarray, t_end: float,
                rtol: float = 1e-10, atol: float = 1e-18,
                max_steps: int = 200_000, mech: str = "gri30.yaml",
                ) -> BatchTrace:
    """정압 단열 배치를 `net.step()` 으로 진행하며 **내부 스텝마다** 기록한다
    (§5-3 정신: 출력 격자가 아니라 적분기가 실제로 밟은 점)."""
    gas = ct.Solution(mech)
    gas.TPY = T_in, P, Y_in
    r = ct.IdealGasConstPressureReactor(gas, energy="on", clone=True)
    net = ct.ReactorNet([r])
    net.rtol = rtol
    net.atol = atol
    net.max_steps = max_steps
    ts, Ts, Ys, rhos, Ps, dTs = [], [], [], [], [], []

    def rec():
        ph = r.phase
        ts.append(net.time); Ts.append(ph.T); Ys.append(np.array(ph.Y))
        rhos.append(ph.density); Ps.append(ph.P)
        dTs.append(float(-np.dot(ph.partial_molar_enthalpies,
                                 ph.net_production_rates)
                         / (ph.density * ph.cp_mass)))

    t0 = time.perf_counter()
    rec()
    n = 0
    while net.time < t_end:
        net.step()
        n += 1
        rec()
        if n > max_steps:
            raise RuntimeError(f"batch_trace: max_steps 초과 @ t={net.time:.3e}")
    wall = time.perf_counter() - t0
    return BatchTrace(t=np.array(ts), T=np.array(Ts), Y=np.array(Ys),
                      rho=np.array(rhos), P=np.array(Ps), dTdt=np.array(dTs),
                      species_names=list(gas.species_names), rtol=rtol,
                      atol=atol, n_steps=n, wall_time_s=wall)


def axial_map_from_batch(t: np.ndarray, rho: np.ndarray, G: float
                         ) -> np.ndarray:
    """정압 배치 궤적을 z(t) = ∫ u dt 로 축 좌표에 매핑한다 (u = G/ρ) [m].

    A9-2 (P3-G3) 가 판정하는 대상이 바로 이 구적이다. u(t) 를 PCHIP 으로
    보간하고 그 원시함수를 쓴다 (내부 스텝 점들 위의 3차 구적).
    """
    u = G / np.asarray(rho)
    pch = PchipInterpolator(np.asarray(t), u)
    return pch.antiderivative()(np.asarray(t)) - pch.antiderivative()(t[0])


# ==========================================================================
# 방법 (b) — N단 CSTR 직렬
# ==========================================================================
@dataclass
class NCSTRResult:
    N: int
    tau_total: float
    stage_status: list[str]
    stage_T: np.ndarray              # 각 단 출구 T [K]
    stage_Y: np.ndarray              # [N, ns]
    stage_R: np.ndarray              # 각 단 최종 잔차 R(H)
    stage_wall: np.ndarray           # [s]
    stage_steps: np.ndarray
    stage_elem_err: np.ndarray       # 혼합 형태 여유비 (단 내부)
    stage_sumY: np.ndarray
    n_unconverged: int
    broken_at: int                   # 체인을 끊은 단 인덱스 (없으면 -1)
    ign_stage: int                   # ΔT 최대 단 (0-기반)
    first_hot_stage: int             # 출구 T >= T_in + 400 K 인 첫 단
    wall_time_s: float
    ic: str
    message: str = ""
    species_names: list[str] = field(default_factory=list)


# 수렴으로 인정하는 상태: Phase 2 분류에서 R<ε 로 수렴한 것.
# 직렬 체인에서 하류 단의 유입은 이미 뜨거우므로 EXT_DT 기준으로는
# "cold_steady" 로 표시된다 — 이는 '단 안에서 추가 점화가 없었다'는 뜻일 뿐
# 미수렴이 아니다. 라벨은 그대로 기록한다.
CONVERGED_STATUSES = (C.STATUS_LIT, C.STATUS_COLD)


def n_cstr_series(T_in: float, P: float, phi: float, tau_total: float, N: int,
                  ic: str = "inlet", eps: float = 1e-4, H: float = C.DEFAULT_H,
                  progress: bool = False, stop_on_fail: bool = True,
                  ) -> NCSTRResult:
    """N단 CSTR 직렬. 각 단의 체류시간 τ_total/N (질량 기준, Phase 2 정의).

    **결정적 사양 (v17 §3.2) — 각 단의 초기조건은 그 단의 유입 상태로 한다.**
    이유: Phase 2 에서 보였듯 CSTR 은 같은 조건에서 정상해가 여러 개일 수 있다
    (S-curve 의 점화/소염 분기). 각 단을 평형(HP)에서 출발시키면 점화 분기로
    조기에 뛰어올라 PFR 과 다른 답이 된다. 유입 상태에서 출발하면 **유입에
    연속적으로 이어지는 분기**를 얻고, 그것이 PFR 근사로서 물리적으로 옳다
    (PFR 의 미소 구간은 유입 상태에서 조금만 진행한다).
    ic="equilibrium" 은 대조 실험(P3-D3) 용이다.

    미수렴 단이 나오면 **체인을 끊고 보고한다** — 넘겨받지 않는다 (v3 §6-2).
    """
    assert ic in ("inlet", "equilibrium")
    tau_s = tau_total / N
    g0 = C.make_gas(T_in, P, phi)
    ns = g0.n_species
    T_up, Y_up = float(g0.T), np.array(g0.Y)

    st, Ts, Ys, Rs, ws, nst, ee, sy = [], [], [], [], [], [], [], []
    broken = -1
    t0 = time.perf_counter()
    msg = ""
    for k in range(N):
        init = (T_up, P, Y_up) if ic == "inlet" else None
        s = C.solve_cstr(T_up, P, phi, tau_s, init_TPY=init, eps=eps, H=H,
                         branch=f"stage{k}", inlet_TPY=(T_up, P, Y_up))
        st.append(s.status); Ts.append(s.T_ss); Ys.append(s.Y)
        Rs.append(s.R_final); ws.append(s.wall_time_s); nst.append(s.n_steps)
        ee.append(s.elem_err_max); sy.append(s.sumY_dev_max)
        if progress and (k % max(1, N // 10) == 0 or k == N - 1):
            print(f"    N={N} stage {k+1}/{N}: {s.status} T={s.T_ss:.3f} K "
                  f"R={s.R_final:.2e} wall={s.wall_time_s:.2f}s", flush=True)
        if s.status not in CONVERGED_STATUSES:
            msg = f"stage {k} status={s.status}: {s.message}"
            if stop_on_fail:
                broken = k
                break
        T_up, Y_up = float(s.T_ss), np.array(s.Y)
        # 메모리: 단마다 Solution/Reactor/ReactorNet 이 순환참조(mfc 의 lambda 가
        # reactor 를 붙잡는다)로 남아 실측 9.5 MB/단씩 쌓였다. N=3200 체인과 병렬
        # 작업이 "bad allocation" 으로 죽은 원인. gc.collect() 로 1.6 MB/단까지 준다
        # (후속 보고 참조). 수치에는 영향이 없다.
        gc.collect()
    wall = time.perf_counter() - t0

    Ts = np.array(Ts)
    Tprev = np.concatenate(([T_in], Ts[:-1]))
    dT = Ts - Tprev
    hot = np.nonzero(Ts >= T_in + 400.0)[0]
    return NCSTRResult(
        N=N, tau_total=tau_total, stage_status=st, stage_T=Ts,
        stage_Y=np.array(Ys), stage_R=np.array(Rs), stage_wall=np.array(ws),
        stage_steps=np.array(nst), stage_elem_err=np.array(ee),
        stage_sumY=np.array(sy),
        n_unconverged=int(sum(1 for x in st if x not in CONVERGED_STATUSES)),
        broken_at=broken, ign_stage=int(np.argmax(dT)) if dT.size else -1,
        first_hot_stage=int(hot[0]) if hot.size else -1,
        wall_time_s=wall, ic=ic, message=msg,
        species_names=list(g0.species_names),
    )
