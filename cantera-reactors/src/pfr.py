"""PFR — 두 가지 독립 정식화.

개정 v2 §7.2가 지적한 v1의 오류:
    v1 Phase 3의 (a)는 "`IdealGasConstPressureReactor`를 시간 적분하고
    z = ∫u dt로 매핑"이었다. **정압 배치 반응기가 바로 그것이다.**
    즉 v1의 A9는 같은 객체를 두 번 돌려 비교하는 **항등식**이었고,
    통과해도 아무것도 검증하지 못한다.

따라서 (a)를 **z를 독립변수로 하는 ODE**로 독립 정식화한다:

    dY_i/dz = ω̇_i M_i / (ρ u)
    dT/dz   = -(1/(ρ u c_p)) Σ_i h_i ω̇_i M_i
    ρ u A   = ṁ   (일정)

적분은 `scipy.integrate.solve_ivp(method='Radau')`가 하고, **Cantera는
ω̇, h, c_p 공급자로만 쓴다.** 이러면 A9가
    시간 도메인(Cantera CVODES) vs 공간 도메인(scipy Radau)
의 교차검증이 되어 진짜 앵커가 된다.

판정 기준도 둘로 분리한다 (v2 §7.2). 궤적 일치는 순수 ODE 문제이고,
z(t) = ∫u dt 매핑은 별개의 구적 정확도 문제이므로 묶으면 어느 쪽이 틀렸는지
알 수 없다:

    A9-1  조성-체류시간 궤적이 배치 반응기와 상대오차 < 1e-6
    A9-2  z(t) = ∫ u dt 매핑 상대오차 < 1e-4

A10의 기준 해도 이 z 도메인 해로 한다.

------------------------------------------------------------------------
상태: **인터페이스 스텁.** 구현은 Phase 3 (v2 §8-1의 지시).
------------------------------------------------------------------------
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cantera as ct
import numpy as np


@dataclass
class PFRResult:
    """PFR 해. 모든 배열은 SI 단위이며 길이가 같다."""
    z: np.ndarray                 # 축방향 좌표 [m]
    t: np.ndarray                 # 체류시간 [s]  (dt/dz = 1/u)
    T: np.ndarray                 # [K]
    P: np.ndarray                 # [Pa]
    Y: np.ndarray                 # [n_z, n_species] 질량분율
    u: np.ndarray                 # 축방향 속도 [m/s]
    rho: np.ndarray               # 밀도 [kg/m^3]
    species_names: list[str] = field(default_factory=list)
    method: str = ""
    rtol: float = float("nan")
    atol: float = float("nan")
    n_rhs_evals: int = 0
    mdot: float = float("nan")    # [kg/s]
    area: float = float("nan")    # [m^2]

    def x(self, name: str) -> np.ndarray:
        """몰분율이 필요하면 Y에서 변환 — 구현 시 채운다."""
        raise NotImplementedError("Phase 3에서 구현")


def integrate_pfr_z(
    gas: ct.Solution,
    mdot: float,
    area: float,
    z_end: float,
    rtol: float = 1e-10,
    atol: float = 1e-18,
    method: str = "Radau",
    n_out: int = 500,
) -> PFRResult:
    """축 좌표 z를 독립변수로 하는 정압 PFR을 scipy로 적분한다.

    상태벡터: y = [T, Y_0, ..., Y_{n-1}],  독립변수: z [m]

    매 RHS 호출에서 `gas.TPY = T, P, Y`로 상태를 **전부** 재설정한 뒤
    (§4 함정 11) `gas.net_production_rates`, `gas.partial_molar_enthalpies`,
    `gas.cp_mass`, `gas.density`를 받아온다.

        u   = mdot / (rho * area)
        dYi/dz = ω̇_i * M_i / (rho * u)
        dT/dz  = -(1 / (rho * u * cp)) * Σ_i h̄_i ω̇_i

    체류시간은 같은 시스템에 dt/dz = 1/u를 추가해 함께 적분한다
    (사후 구적보다 정확하고, A9-2의 매핑 오차를 분리해 측정할 수 있다).

    Parameters
    ----------
    gas : 입구 상태가 설정된 Solution. 이 함수는 사본을 만들어 쓴다.
    mdot : 질량유량 [kg/s]
    area : 단면적 [m^2]
    z_end : 반응기 길이 [m]

    Raises
    ------
    NotImplementedError
        Phase 3에서 구현. 현재는 인터페이스 스텁 (v2 §8-1).
    """
    raise NotImplementedError(
        "integrate_pfr_z는 Phase 3에서 구현한다 (개정 v2 §7.2, §8-1). "
        "IdealGasConstPressureReactor 시간적분으로 대체하는 것은 금지 — "
        "그러면 A9가 항등식이 되어 아무것도 검증하지 못한다."
    )


def axial_map_from_batch(
    t: np.ndarray,
    rho: np.ndarray,
    mdot: float,
    area: float,
) -> np.ndarray:
    """정압 배치 궤적을 z(t) = ∫ u dt 로 축 좌표에 매핑한다 (u = ṁ/(ρA)).

    A9-2가 판정하는 대상이 바로 이 구적이다. A9-1(궤적 ODE 일치)과 분리해
    측정하기 위해 별도 함수로 둔다.

    Raises
    ------
    NotImplementedError
        Phase 3에서 구현.
    """
    raise NotImplementedError("axial_map_from_batch는 Phase 3에서 구현한다.")


def n_cstr_series(
    gas: ct.Solution,
    mdot: float,
    area: float,
    z_end: float,
    n: int,
) -> PFRResult:
    """N개 CSTR 직렬 (Phase 3 방법 (b)). A10의 수렴차수 측정 대상.

    Raises
    ------
    NotImplementedError
        Phase 3에서 구현.
    """
    raise NotImplementedError("n_cstr_series는 Phase 3에서 구현한다.")
