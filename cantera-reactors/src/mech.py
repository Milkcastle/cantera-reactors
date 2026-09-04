"""메커니즘 로드와 상태 설정 헬퍼.

설계 원칙 (지시서 §3 Phase 0 / §4 함정 11):
  - `make_gas()`는 **매 호출마다 새 `Solution` 객체를 만든다.** 스윕 루프에서
    같은 객체를 재사용하며 일부 속성만 바꾸는 것이 상태 누수의 주 원인이다.
  - 조성 설정(`set_equivalence_ratio`)이 T, P를 바꾸지 않았는지 **매번 검증**한다.
    Cantera는 T, P를 유지하도록 되어 있으나, 지시서 §4-2의 경고대로 이를
    가정하지 않고 측정해서 확인한다. 어긋나면 조용히 고치지 않고 예외를 던진다.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cantera as ct
import numpy as np

# --------------------------------------------------------------------------
# 상수 (모두 SI. 압력은 Pa 기저, 온도는 K 기저 — 지시서 §0-⑤ 점검 목록)
# --------------------------------------------------------------------------
DEFAULT_MECH = "gri30.yaml"
DEFAULT_FUEL = "CH4"
DEFAULT_OXIDIZER = "O2:1, N2:3.76"  # 근사 공기. Ar 미포함 (지시서 §4-3)

ONE_ATM = ct.one_atm  # 101325.0 Pa

# 상태 검증 허용치 (지시서 Phase 0 작업 2, §4 함정 8)
T_ABS_TOL = 1e-6  # K
P_REL_TOL = 1e-9  # -
Y_SUM_TOL = 1e-8  # |sum(Y) - 1|
Y_MIN_TOL = -1e-12  # min(Y) 하한

# Phase 0에서 사용하는 적분 tolerance.
# Phase 1의 tolerance 수렴 연구에서 최종값을 확정한 뒤 전 Phase에 일관 적용한다.
PHASE0_RTOL = 1e-10
PHASE0_ATOL = 1e-18


class StateLeakError(RuntimeError):
    """조성 설정이 T 또는 P를 오염시켰을 때."""


class StateSanityError(RuntimeError):
    """질량분율 합 또는 음수 질량분율 위반."""


# --------------------------------------------------------------------------
# 메커니즘 파일 추적 (재현성 — 지시서 §4 함정 16)
# --------------------------------------------------------------------------
def mech_file(mech: str = DEFAULT_MECH) -> Path:
    """Cantera 데이터 디렉터리 안의 메커니즘 파일 실제 경로."""
    p = Path(ct.__file__).parent / "data" / mech
    if not p.is_file():
        raise FileNotFoundError(f"mechanism file not found: {p}")
    return p


def mech_sha256(mech: str = DEFAULT_MECH) -> str:
    return hashlib.sha256(mech_file(mech).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# 상태 설정
# --------------------------------------------------------------------------
def make_gas(
    T: float,
    P: float,
    phi: float,
    fuel: str = DEFAULT_FUEL,
    oxidizer: str = DEFAULT_OXIDIZER,
    mech: str = DEFAULT_MECH,
) -> ct.Solution:
    """T [K], P [Pa], 당량비 phi로 설정된 **새** Solution 객체를 반환한다.

    반환 직전에 다음을 확인한다:
      - |T_actual - T| < 1e-6 K
      - |P_actual - P| / P < 1e-9
      - sum(Y) = 1, min(Y) >= -1e-12
    """
    if P <= 0:
        raise ValueError(f"P must be in Pa and positive, got {P!r} "
                         "(atm/bar를 그대로 넘기지 않았는지 확인)")
    if T <= 0:
        raise ValueError(f"T must be in K and positive, got {T!r}")
    if phi <= 0:
        raise ValueError(f"phi must be positive, got {phi!r}")

    gas = ct.Solution(mech)
    gas.TP = T, P

    # 조성 설정 전후로 T, P가 유지되는지 **측정**한다 (가정하지 않는다).
    gas.set_equivalence_ratio(phi, fuel, oxidizer, basis="mole")
    dT = abs(gas.T - T)
    dP_rel = abs(gas.P - P) / P
    if dT > T_ABS_TOL or dP_rel > P_REL_TOL:
        raise StateLeakError(
            f"set_equivalence_ratio가 상태를 오염시켰다: "
            f"dT={dT:.3e} K (허용 {T_ABS_TOL:.0e}), "
            f"dP/P={dP_rel:.3e} (허용 {P_REL_TOL:.0e}). "
            f"요청 T={T} K, P={P} Pa, phi={phi}"
        )

    assert abs(gas.T - T) < T_ABS_TOL and abs(gas.P - P) / P < P_REL_TOL
    check_state_sanity(gas, where=f"make_gas(T={T}, P={P}, phi={phi})")
    return gas


def reset_state(gas: ct.Solution, T: float, P: float, X) -> ct.Solution:
    """기존 객체를 재사용해야 할 때 **전부** 재설정 (지시서 §4 함정 11)."""
    gas.TPX = T, P, X
    assert abs(gas.T - T) < T_ABS_TOL and abs(gas.P - P) / P < P_REL_TOL
    check_state_sanity(gas, where="reset_state")
    return gas


# --------------------------------------------------------------------------
# 건전성 검사
# --------------------------------------------------------------------------
def check_state_sanity(gas: ct.Solution, where: str = "") -> None:
    """질량분율 합과 음수 질량분율 검사 (지시서 §4 함정 8).

    위반 시 예외를 던진다 — 조용히 클리핑하지 않는다.
    """
    Y = gas.Y
    s = float(np.sum(Y))
    ymin = float(np.min(Y))
    if abs(s - 1.0) > Y_SUM_TOL:
        raise StateSanityError(f"[{where}] |sum(Y)-1| = {abs(s-1.0):.3e} > {Y_SUM_TOL:.0e}")
    if ymin < Y_MIN_TOL:
        i = int(np.argmin(Y))
        raise StateSanityError(
            f"[{where}] min(Y) = {ymin:.3e} < {Y_MIN_TOL:.0e} "
            f"(species '{gas.species_name(i)}')"
        )


def element_moles(gas: ct.Solution, mass: float) -> dict[str, float]:
    """질량 `mass` [kg]의 혼합물에 들어있는 각 원소의 원자 몰수 [kmol].

    원소별 질량분율 x 총질량 / 원자량. 몰분율이 아니라 **질량**을 기저로
    삼는 이유: 닫힌 반응기에서 총 몰수는 변하지만 총 질량은 불변이다.
    """
    out = {}
    for el in gas.element_names:
        w = gas.atomic_weight(el)  # kg/kmol
        out[el] = gas.elemental_mass_fraction(el) * mass / w
    return out


def air_composition_note() -> str:
    return (f"oxidizer='{DEFAULT_OXIDIZER}' (Ar 미포함 근사 공기; "
            "실제 공기와 T_ad가 수 K 다름 — 지시서 §4-3)")
