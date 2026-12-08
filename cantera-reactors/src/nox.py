"""NOx 경로 분리, 연소 효율, 배출 보정 (Phase 4, 지시서 v18).

집합은 **자료 모델에서** 정의한다 (표준 규칙 §5-6). 반응식 문자열을 하드코딩하지
않는다. 찾은 인덱스와 반응식은 `describe_sets()` 가 사람이 볼 수 있게 출력한다.

    N 화학      : 어떤 N 함유 종의 순 화학량론계수 (생성 − 소비) 가 0 이 아닌 반응.
                  N₂ 가 양변에 같은 수로 나오는 반응 (예: [141] CH2(S)+N2 ⇌ CH2+N2,
                  N₂ 는 충돌 상대) 은 N 을 옮기지 않으므로 N 화학이 아니다.
    Zeldovich   : 반응물/생성물 종 집합이
                    {N, NO} ↔ {N2, O},  {N, O2} ↔ {NO, O},  {N, OH} ↔ {H, NO}
                  인 세 반응 (방향 무관).
    prompt 개시 : 반응물에 N₂ 와 C 함유 종이 함께 있고, 생성물에 C 와 N 을 함께
                  가진 종이 있는 반응 (CH + N2 → HCN + N 등, Fenimore 개시).

    모드 Full       : 차단 없음
    모드 Thermal    : N 화학 − Zeldovich 를 전부 차단
    모드 NoPrompt   : prompt 개시만 차단

`set_multiplier(0, j)` 는 정·역반응을 모두 끈다 (v18 §4-7).
"""

from __future__ import annotations

import cantera as ct
import numpy as np

T_REF = 298.15          # K, LHV 기준 온도
P_REF = ct.one_atm      # Pa


# --------------------------------------------------------------------------
# 반응 집합
# --------------------------------------------------------------------------
def _has(gas: ct.Solution, sp: str, el: str) -> bool:
    return gas.species(sp).composition.get(el, 0) > 0


def n_chemistry(gas: ct.Solution) -> list[int]:
    out = []
    for j, r in enumerate(gas.reactions()):
        net: dict[str, float] = {}
        for sp, nu in r.reactants.items():
            net[sp] = net.get(sp, 0.0) - nu
        for sp, nu in r.products.items():
            net[sp] = net.get(sp, 0.0) + nu
        if any(abs(v) > 0 and _has(gas, sp, "N") for sp, v in net.items()):
            out.append(j)
    return out


ZELDOVICH_SETS = [({"N", "NO"}, {"N2", "O"}),
                  ({"N", "O2"}, {"NO", "O"}),
                  ({"N", "OH"}, {"H", "NO"})]


def zeldovich(gas: ct.Solution) -> list[int]:
    out = []
    for j, r in enumerate(gas.reactions()):
        a, b = set(r.reactants), set(r.products)
        for x, y in ZELDOVICH_SETS:
            if (a == x and b == y) or (a == y and b == x):
                out.append(j)
    if len(out) != 3:
        raise RuntimeError(f"Zeldovich 반응을 정확히 3개 찾지 못했다: {out}")
    return out


def prompt_initiation(gas: ct.Solution) -> list[int]:
    out = []
    for j, r in enumerate(gas.reactions()):
        reac = set(r.reactants)
        if "N2" not in reac:
            continue
        if not any(_has(gas, s, "C") for s in reac if s != "N2"):
            continue
        if any(_has(gas, s, "C") and _has(gas, s, "N") for s in r.products):
            out.append(j)
    return out


MODES = ("Full", "Thermal", "NoPrompt")


def blocked(gas: ct.Solution, mode: str) -> list[int]:
    if mode == "Full":
        return []
    if mode == "Thermal":
        z = set(zeldovich(gas))
        return [j for j in n_chemistry(gas) if j not in z]
    if mode == "NoPrompt":
        return prompt_initiation(gas)
    raise ValueError(mode)


def multipliers(gas: ct.Solution, mode: str) -> dict[int, float]:
    return {j: 0.0 for j in blocked(gas, mode)}


def describe_sets(gas: ct.Solution) -> dict:
    """집합 감사 (P4-G5). 크기·반응식 목록과 assert 결과를 돌려준다."""
    eqs = gas.reaction_equations()
    nR = gas.n_reactions
    nc = n_chemistry(gas)
    z = zeldovich(gas)
    pr = prompt_initiation(gas)
    th = blocked(gas, "Thermal")
    i141 = [j for j, e in enumerate(eqs) if e.replace(" ", "") == "CH2(S)+N2<=>CH2+N2"]
    # 여집합 assert
    assert len(nc) + (nR - len(nc)) == nR
    assert len(th) + len(z) == len(nc), "Thermal 차단 + Zeldovich ≠ N 화학"
    assert set(z) <= set(nc) and set(pr) <= set(nc)
    assert not (set(i141) & (set(th) | set(pr))), "[141] 이 차단 집합에 들어갔다"
    return {
        "n_reactions": nR, "n_chemistry": nc, "zeldovich": z, "prompt": pr,
        "thermal_blocked": th, "idx_141": i141,
        "eq": {j: eqs[j] for j in sorted(set(nc) | set(i141))},
    }


# --------------------------------------------------------------------------
# 연소 효율
# --------------------------------------------------------------------------
def lhv_mass(gas: ct.Solution, sp: str) -> float:
    """종 sp 의 저위발열량 [J/kg], 298.15 K, 생성물 CO2 + H2O(g) (N 은 N2).

    LHV = −Δh_c / M = [h_sp + ν_O2 h_O2 − ν_CO2 h_CO2 − ν_H2O h_H2O] / M_sp
    h 는 Cantera 표준 몰엔탈피 [J/kmol] (같은 메커니즘의 열역학 — 실측표 아님).
    """
    comp = gas.species(sp).composition
    c, h, o = comp.get("C", 0), comp.get("H", 0), comp.get("O", 0)
    nu_co2, nu_h2o = c, h / 2.0
    nu_o2 = nu_co2 + nu_h2o / 2.0 - o / 2.0
    g = ct.Solution("gri30.yaml")
    g.TP = T_REF, P_REF
    hm = dict(zip(g.species_names, g.standard_enthalpies_RT * ct.gas_constant * T_REF))
    dh = hm[sp] + nu_o2 * hm["O2"] - nu_co2 * hm["CO2"] - nu_h2o * hm["H2O"]
    return float(dh / g.molecular_weights[g.species_index(sp)])


_LHV_CACHE: dict[str, float] = {}


def _lhv(gas, sp):
    if sp not in _LHV_CACHE:
        _LHV_CACHE[sp] = lhv_mass(gas, sp)
    return _LHV_CACHE[sp]


def efficiency(gas: ct.Solution, Y_out: np.ndarray, Y_in: np.ndarray,
               T_out: float | None = None, P: float = P_REF) -> dict:
    """η = 1 − Σ_k Y_k,out LHV_k / (Y_CH4,in LHV_CH4)  (질량유량 보존 → 질량분율로 충분).

    η_CO: k ∈ {CH4, CO} (원 로드맵 정의), η_H2: k ∈ {CH4, CO, H2} (v18 결정 2).
    """
    n = gas.species_names
    f = Y_in[n.index("CH4")] * _lhv(gas, "CH4")
    u_ch4 = Y_out[n.index("CH4")] * _lhv(gas, "CH4")
    u_co = Y_out[n.index("CO")] * _lhv(gas, "CO")
    u_h2 = Y_out[n.index("H2")] * _lhv(gas, "H2")
    out = {"eta_CO": 1 - (u_ch4 + u_co) / f, "eta_H2": 1 - (u_ch4 + u_co + u_h2) / f,
           "loss_CH4": u_ch4 / f, "loss_CO": u_co / f, "loss_H2": u_h2 / f}
    if T_out is not None:
        # v18.1 §10.1 — 평형 초과분 η*. 출구와 같은 T, P, 원소 조성의 TP 평형.
        g = ct.Solution("gri30.yaml")
        g.TPY = T_out, P, Y_out
        g.equilibrate("TP")
        Ye = np.array(g.Y)
        e_ch4 = Ye[n.index("CH4")] * _lhv(gas, "CH4")
        e_co = Ye[n.index("CO")] * _lhv(gas, "CO")
        e_h2 = Ye[n.index("H2")] * _lhv(gas, "H2")
        out["eta_star_H2"] = 1 - ((u_ch4 + u_co + u_h2) - (e_ch4 + e_co + e_h2)) / f
        out["eta_star_CO"] = 1 - ((u_ch4 + u_co) - (e_ch4 + e_co)) / f
        out["loss_eq_H2"] = (e_ch4 + e_co + e_h2) / f
    return out


# --------------------------------------------------------------------------
# 배출 보정
# --------------------------------------------------------------------------
O2_REF_PCT = 15.0
O2_AIR_PCT = 20.9   # 업계 관행 상수. 이 프로젝트의 근사 공기는 21.0 % (v18 §2.3)


def dry(X: np.ndarray, names: list[str]) -> np.ndarray:
    """X_i,dry = X_i / (1 − X_H2O)."""
    return X / (1.0 - X[names.index("H2O")])


def ppm_15o2_dry(X: np.ndarray, names: list[str], sp: str = "NO") -> float:
    """NO_corr [ppm] = X_dry · 1e6 · (20.9 − 15) / (20.9 − 100·X_O2,dry).

    건조 기준이다 — 습윤 몰분율에 바로 쓰지 않는다 (v18 §4-9).
    농후 (X_O2,dry → 0) 에서 계수는 5.9/20.9 ≈ 0.282 로 유한하다.
    """
    Xd = dry(X, names)
    o2 = 100.0 * Xd[names.index("O2")]
    return float(Xd[names.index(sp)] * 1e6 * (O2_AIR_PCT - O2_REF_PCT) / (O2_AIR_PCT - o2))


# --------------------------------------------------------------------------
# NO 생성 개시 속도 (P4-G1, G2 — v18 결정 5)
# --------------------------------------------------------------------------
def nitrogen_free_state(gas: ct.Solution) -> np.ndarray:
    """N₂ 를 뺀 N 함유 종을 0 으로 두고 재규격화한 질량분율."""
    Y = np.array(gas.Y)
    for k, sp in enumerate(gas.species_names):
        if sp != "N2" and _has(gas, sp, "N"):
            Y[k] = 0.0
    return Y / Y.sum()


def omega_no(gas: ct.Solution, T: float, P: float, Y: np.ndarray) -> float:
    """해석적 ω̇_NO [kmol/(m³ s)] — 상태를 전부 재설정한 뒤 (§4 함정 11)."""
    gas.TPY = T, P, Y
    return float(gas.net_production_rates[gas.species_index("NO")])
