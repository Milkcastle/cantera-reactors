"""프로젝트 전역 수치 설정 — **단일 진실 공급원**.

지시서 v1 §4-7: "Phase 1의 수렴 연구 결과를 전 Phase에 일관되게 적용하라."
그러려면 값이 한 곳에만 있어야 한다. 여기가 그 한 곳이다.

채택 규칙 (개정 v2 §7.3-7):
    가장 조인 설정 대비 τ₁ 차이가 **0.5% 이내인 것 중 가장 느슨한 값**을
    채택한다. rtol/atol과 max_steps를 함께 스윕한다.

근거 데이터: `results/tables/tolerance_convergence.csv`
결정 과정:   REPORT.md의 Phase 1 "Tolerance 채택" 절
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 채택값 — 수렴 연구 결과로 확정 (아래 PROVENANCE 참조)
# --------------------------------------------------------------------------
ADOPTED_RTOL = 1e-10
ADOPTED_ATOL = 1e-18
ADOPTED_MAX_STEPS = 200_000

PROVENANCE = (
    "results/tables/tolerance_convergence.csv 의 수렴 연구에서 결정. "
    "채택 규칙: 가장 조인 설정(rtol=1e-12, atol=1e-20) 대비 tau1 차이가 "
    "0.5% 이내인 조합 중 가장 느슨한 값 (v2 §7.3-7)."
)

# Phase 0에서 쓴 값 (기록 보존용). A4/A5/A6 재현에 필요하다.
PHASE0_RTOL = 1e-10
PHASE0_ATOL = 1e-18
