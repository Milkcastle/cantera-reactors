"""율속 반응 식별 — 대수감도 (개정 v5 §2.3, §7.1).

--------------------------------------------------------------------------
왜 이 도구인가
--------------------------------------------------------------------------
v4 §2의 지수 대조 `b_r = Σ f_j n_j` 는 폐기됐다. 두 이유:

  1. 그 식은 "τ_r⁻¹이 개별 반응 회전율의 선형결합"이라는 **검사되지 않은
     전제** 위에 서 있었고, 측정된 `OH 대각 Jacobian / τ_r 실측 = 1e-4` 가
     그 전제를 4자리로 반증했다.
  2. 두 후보(이분자 b=1, 부분평형 삼체 b=1.5)의 예측이 실측 구간
     [0.832, 1.421] 안에 **둘 다** 들어간다. 열적 항이 오차의 30–40%를
     먹으므로 지수 대조에는 판별 해상도가 없다 (규율 ⑥-iii 위반).

대신 **원인을 직접 흔든다**:

    S_j = ∂ ln τ_r / ∂ ln k_j

`gas.set_multiplier(λ, j)` 는 반응 j의 속도상수만 λ배 한다. Cantera는 역속도를
`k_f / K_c` 로 계산하므로 **정·역이 함께 스케일되어 평형은 불변**이다. 즉 이
섭동은 순수하게 kinetics만 건드린다.

**엄밀한 합 규칙**: 모든 반응의 k를 동시에 λ배 하면 모든 속도가 λ배이므로
τ_r → τ_r/λ, 따라서

    Σ_j S_j = −1   (정확히)

이것이 자기검증이다. 합이 −1에서 벗어나면 감도 계산이 틀렸거나 τ_r이 잘
정의되지 않은 것이다.

**판별력**: 부분평형에 있는 반응은 정의상 감도가 0에 가깝다 — 빠르게
재평형되므로 τ_r을 바꾸지 못한다. 삼체 재결합이 율속이면 삼체·falloff 그룹의
`Σ S_j ≈ −1`, 이분자가 율속이면 정반대다. **두 가설이 정반대 예측을 낸다.**

--------------------------------------------------------------------------
규율 ⑥ (반증 가능성 게이트) 자격 심사 — 실행 전 기록 (v5 §7.1, §7.4)
--------------------------------------------------------------------------
 (i)   실패 모드: 어떤 반응도 |S_j| > 0.1 이 아님 (율속 반응이 없다는 뜻이므로
       τ_r 정의 자체가 의심스러움) / Σ_j S_j ≠ −1 (감도 계산 오류) /
       대조군 반응이 유의한 감도를 보임 (수치 잡음이 신호를 덮음) /
       섭동 크기에 S_j가 흔들림 (선형 응답 영역 밖)
 (ii)  대수적 독립성: k 섭동은 **입력**, τ_r 측정은 **출력**이다. 어느 쪽도
       상대의 정의·선형결합·재배열이 아니다. turnover 순위와도 독립이다
       (turnover는 한 상태의 반응속도, S_j는 궤적 응답).
 (iii) 구별력: 삼체 율속 → 삼체·falloff 그룹 Σ S ≈ −1, 이분자 그룹 ≈ 0.
       이분자 율속 → 정반대. 두 명명된 가설이 정반대 예측을 낸다.
 (iv)  명시적 전제: **τ_r 이 단일 시간척도로 잘 정의될 것.**
       위반 탐지법 = 지수회귀 R² < 0.95 이면 그 조건을 제외하고 사유를 기록한다
       (v5 §4: τ_r 은 R² > 0.95 인 조건에서만 쓴다).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cantera as ct
import numpy as np

from .batch import STATUS_IGNITED, ignition_delay
from . import settings

TAU_R_R2_MIN = 0.95      # v5 §4: 이 아래면 τ_r 을 쓰지 않는다
CONTROL_TOL = 0.05       # S3 게이트
SUM_RULE_TOL = 0.05      # S1 게이트
STEP_CONV_TOL = 0.10     # S4 게이트


@dataclass
class SensitivityPoint:
    """한 조건에서의 감도 결과."""
    T0: float
    P_atm: float
    phi: float
    constant: str
    tau_r0: float = float("nan")
    tau_r0_r2: float = float("nan")
    S: dict[int, float] = field(default_factory=dict)      # 반응 인덱스 -> S_j
    equations: dict[int, str] = field(default_factory=dict)
    types: dict[int, str] = field(default_factory=dict)
    S_global: float = float("nan")   # 전 반응 동시 스케일 (= Σ_j S_j 여야 함)
    delta: float = float("nan")
    note: str = ""


def measure_tau_r(T: float, P: float, phi: float, constant: str = "V",
                  multipliers: dict[int, float] | None = None,
                  x_oh_eq: float | None = None
                  ) -> tuple[float, float, str]:
    """τ_r 과 지수회귀 R² 를 잰다. 전제(iv) 위반은 status로 신고한다.

    `x_oh_eq`: 반응 경로를 막아 kinetic 점근값이 열역학 평형과 다를 때
    (예: N 화학 전면 차단) 실측 점근값을 넘긴다. 넘기지 않으면
    `equilibrate` 값을 쓴다.
    """
    S = settings
    r = ignition_delay(T, P, phi, constant=constant,
                       rtol=S.ADOPTED_RTOL, atol=S.ADOPTED_ATOL,
                       max_steps=S.ADOPTED_MAX_STEPS, multipliers=multipliers,
                       x_oh_eq_override=x_oh_eq)
    if r.status != STATUS_IGNITED:
        return float("nan"), float("nan"), f"not_ignited:{r.status}"
    if r.tau_r_status != "ok" or not np.isfinite(r.tau_r):
        return float("nan"), float("nan"), f"tau_r:{r.tau_r_status}"
    if r.tau_r_r2 < TAU_R_R2_MIN:
        # 전제 (iv) 위반. 값은 돌려주되 사유를 붙인다 — 조용히 쓰지 않는다.
        return r.tau_r, r.tau_r_r2, f"low_r2:{r.tau_r_r2:.4f}"
    return r.tau_r, r.tau_r_r2, "ok"


def _merge(base: dict[int, float] | None, extra: dict[int, float]
           ) -> dict[int, float]:
    """기저 multiplier 위에 섭동을 **곱해서** 얹는다.

    기저가 Zeldovich ×1e-3 이고 섭동이 반응 j ×1.1 이면, j가 Zeldovich에
    속할 때 최종 배율은 1e-3 × 1.1 이어야 한다. 덮어쓰면 기저가 사라진다.
    """
    out = dict(base or {})
    for j, lam in extra.items():
        out[j] = out.get(j, 1.0) * lam
    return out


def logsens(T: float, P: float, phi: float, j: int, delta: float,
            constant: str = "V", base: dict[int, float] | None = None,
            x_oh_eq: float | None = None) -> tuple[float, str]:
    """중심차분 S_j = [ln τ_r((1+δ)k) − ln τ_r((1−δ)k)] / [ln(1+δ) − ln(1−δ)].

    `base`가 주어지면 그 상태를 기저로 삼아 그 위에서 감도를 잰다
    (v6 §3의 결정 실험: Zeldovich 억제 기저에서 재스캔).
    `x_oh_eq`: 구속평형 점근값 (경로 차단 기저에서 필요).
    """
    hi, _, s1 = measure_tau_r(T, P, phi, constant,
                              _merge(base, {j: 1.0 + delta}), x_oh_eq)
    lo, _, s2 = measure_tau_r(T, P, phi, constant,
                              _merge(base, {j: 1.0 - delta}), x_oh_eq)
    if not (np.isfinite(hi) and np.isfinite(lo)):
        return float("nan"), f"{s1}|{s2}"
    S = (np.log(hi) - np.log(lo)) / (np.log(1 + delta) - np.log(1 - delta))
    bad = [s for s in (s1, s2) if s != "ok"]
    return float(S), ("ok" if not bad else "|".join(bad))


def global_scaling_check(T: float, P: float, phi: float, delta: float,
                         n_reactions: int, constant: str = "V",
                         base: dict[int, float] | None = None,
                         x_oh_eq: float | None = None
                         ) -> tuple[float, str]:
    """전 반응 동시 스케일. 이론상 d ln τ_r / d ln λ = Σ_j S_j = −1.

    기저가 있어도 성립한다 — 기저 위에서 **모든** 속도를 λ배 하면 여전히
    모든 속도가 λ배이므로 τ_r → τ_r/λ 이다.
    """
    up = _merge(base, {j: 1.0 + delta for j in range(n_reactions)})
    dn = _merge(base, {j: 1.0 - delta for j in range(n_reactions)})
    hi, _, s1 = measure_tau_r(T, P, phi, constant, up, x_oh_eq)
    lo, _, s2 = measure_tau_r(T, P, phi, constant, dn, x_oh_eq)
    if not (np.isfinite(hi) and np.isfinite(lo)):
        return float("nan"), f"{s1}|{s2}"
    S = (np.log(hi) - np.log(lo)) / (np.log(1 + delta) - np.log(1 - delta))
    return float(S), "ok"


# --------------------------------------------------------------------------
# 대상 반응 선정 (v5 §7.1)
# --------------------------------------------------------------------------
RADICAL_SET = ("H", "O", "OH", "H2O")


def select_reactions(gas: ct.Solution, turnover_top: list[int],
                     n_control: int = 3) -> dict[str, list[int]]:
    """(a) turnover 상위, (b) H/O/OH/H2O 관여 삼체·falloff 전부, (c) 대조군."""
    three_body = []
    for j in range(gas.n_reactions):
        t = gas.reaction(j).reaction_type
        if "three-body" not in t and "falloff" not in t:
            continue
        sp = set(gas.reaction(j).reactants) | set(gas.reaction(j).products)
        if sp & set(RADICAL_SET):
            three_body.append(j)

    chosen = set(turnover_top) | set(three_body)
    # 대조군: 라디칼 풀과 무관해 보이는 반응 — C2/C3 또는 N 계열의 미미한 경로
    control = []
    for j in range(gas.n_reactions):
        if j in chosen:
            continue
        sp = set(gas.reaction(j).reactants) | set(gas.reaction(j).products)
        if sp & set(RADICAL_SET):
            continue
        control.append(j)
        if len(control) >= n_control:
            break
    return {"turnover_top": list(turnover_top), "three_body_falloff": three_body,
            "control": control}
