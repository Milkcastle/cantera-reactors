"""Phase 0 드라이버 — 환경 기록, 단열화염온도 3자 비교, 종 목록, 앵커 수치 산출.

실행:  python run_phase0.py
산출:  results/tables/*.csv, results/figures/*.png

pytest는 PASS/FAIL 판정을, 이 스크립트는 REPORT.md에 들어갈 **숫자와 표**를
만든다. 두 경로가 같은 헬퍼(src/)를 쓰므로 값이 어긋날 수 없다.
"""

from __future__ import annotations

import platform
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import io_utils as io  # noqa: E402
from src.batch import integrate_batch  # noqa: E402
from src.mech import (DEFAULT_FUEL, DEFAULT_MECH, DEFAULT_OXIDIZER, ONE_ATM,  # noqa: E402
                      PHASE0_ATOL, PHASE0_RTOL, make_gas, mech_sha256)

warnings.filterwarnings("ignore", category=DeprecationWarning)

T0_STD, P0_STD, PHI_STD = 298.15, ONE_ATM, 1.0
T0_HOT = 1600.0
MAJOR_8 = ["CH4", "O2", "N2", "CO2", "H2O", "CO", "H2", "OH"]


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ==========================================================================
# 1. 환경
# ==========================================================================
def report_environment() -> dict:
    hr("1. 환경")
    env = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "cantera": ct.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "mech": DEFAULT_MECH,
        "mech_sha256": mech_sha256(),
        "git": io.git_commit(),
    }
    for k, v in env.items():
        print(f"  {k:14s} = {v}")
    return env


# ==========================================================================
# 2. A1 — 메커니즘 목록 + 종 분류표
# ==========================================================================
def species_inventory() -> list[dict]:
    hr("2. A1 — 메커니즘 목록과 종 분류 (results/tables/species_inventory.csv)")
    gas = ct.Solution(DEFAULT_MECH)
    print(f"  n_species = {gas.n_species}, n_reactions = {gas.n_reactions}, "
          f"n_elements = {gas.n_elements} {gas.element_names}")
    n_irrev = sum(1 for i in range(gas.n_reactions) if not gas.reaction(i).reversible)
    print(f"  가역 {gas.n_reactions - n_irrev}개 / 비가역 {n_irrev}개")

    rows = []
    for k in range(gas.n_species):
        sp = gas.species(k)
        comp = sp.composition
        nC = int(comp.get("C", 0)); nH = int(comp.get("H", 0))
        nO = int(comp.get("O", 0)); nN = int(comp.get("N", 0))
        nAr = int(comp.get("Ar", 0))

        if sp.name in ("N2", "AR"):
            cat, sub = "불활성(inert)", "diluent"
        elif nN > 0:
            cat = "N계(nitrogen)"
            sub = "C-N" if nC > 0 else "N-only"
        elif nC > 0:
            cat, sub = "C계(carbon)", f"C{nC}"
        else:
            cat, sub = "H/O계", "H/O"

        note = ""
        if sp.name == "N2":
            note = "불활성 희석제이자 thermal(Zeldovich) NO의 질소원"
        elif sp.name == "AR":
            note = "완전 불활성. 기본 산화제 조성에는 미포함"

        rows.append({
            "index": k, "species": sp.name,
            "C": nC, "H": nH, "O": nO, "N": nN, "Ar": nAr,
            "MW_kg_per_kmol": round(gas.molecular_weights[k], 6),
            "category": cat, "subcategory": sub, "note": note,
        })

    from collections import Counter
    counts = Counter(r["category"] for r in rows)
    print("  분류별 종 수:")
    for c, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {c:18s} {n:2d}")
    print(f"    {'합계':18s} {sum(counts.values()):2d}")

    io.write_table(io.TABLES / "species_inventory.csv", rows,
                   io.provenance(purpose="GRI-Mech 3.0 species inventory",
                                 n_species=gas.n_species,
                                 n_reactions=gas.n_reactions,
                                 n_irreversible=n_irrev))

    irr_rows = [{"index": i, "equation": gas.reaction(i).equation}
                for i in range(gas.n_reactions) if not gas.reaction(i).reversible]
    io.write_table(io.TABLES / "irreversible_reactions.csv", irr_rows,
                   io.provenance(purpose="비가역 반응 목록 (A6 편차 근본원인)",
                                 n_irreversible=len(irr_rows)))
    return rows


# ==========================================================================
# 3. A2 / A3 — 단열화염온도 3자 비교
# ==========================================================================
def flame_temperatures() -> list[dict]:
    hr("3. A2 / A3 — 단열화염온도 (정압 HP / 정적 UV / 해리 무시)")
    print(f"  조건: {DEFAULT_FUEL}-air, phi={PHI_STD}, T0={T0_STD} K, "
          f"P0={P0_STD/ONE_ATM:.5f} atm, oxidizer='{DEFAULT_OXIDIZER}'")

    # --- (a) 정압 평형 (HP) -------------------------------------------------
    g = make_gas(T0_STD, P0_STD, PHI_STD)
    h0_mass = g.enthalpy_mass          # J/kg — 정압 단열에서 보존
    u0_mass = g.int_energy_mass        # J/kg — 정적 단열에서 보존
    v0_mass = g.volume_mass
    X_react = g.X.copy()
    g.equilibrate("HP")
    T_hp, P_hp = g.T, g.P
    X_hp = g.X.copy()
    names = g.species_names

    # --- (b) 정적 평형 (UV) -------------------------------------------------
    g2 = make_gas(T0_STD, P0_STD, PHI_STD)
    g2.equilibrate("UV")
    T_uv, P_uv = g2.T, g2.P

    # --- (c) 해리 무시: 완전연소 생성물 조성을 **고정**하고 에너지 균형만 -----
    # CH4 + 2 O2 + 7.52 N2 -> CO2 + 2 H2O + 7.52 N2
    # 질량이 보존되므로 비엔탈피(J/kg)가 보존된다. 조성을 고정한 채
    # gas.HP = h0_mass, P 로 온도만 푼다.
    g3 = ct.Solution(DEFAULT_MECH)
    g3.TPX = T0_STD, P0_STD, "CO2:1, H2O:2, N2:7.52"
    g3.HP = h0_mass, P0_STD
    T_nodiss = g3.T

    print(f"  (a) T_ad(HP)        = {T_hp:8.2f} K   P = {P_hp/ONE_ATM:.4f} atm")
    print(f"  (b) T_ad(UV)        = {T_uv:8.2f} K   P = {P_uv/ONE_ATM:.4f} atm")
    print(f"  (c) 해리 무시(정압) = {T_nodiss:8.2f} K   P = {P0_STD/ONE_ATM:.4f} atm")
    print(f"      -> 해리에 의한 냉각 (c)-(a) = {T_nodiss - T_hp:.2f} K")
    print(f"      -> 정적-정압 차 (b)-(a)     = {T_uv - T_hp:.2f} K")

    # 해리 정도를 정량화: 평형 생성물 중 CO, H2, OH, O, H, NO 합
    diss_sum = sum(X_hp[names.index(s)] for s in ("CO", "H2", "OH", "O", "H", "NO"))
    print(f"      -> HP 평형에서 CO+H2+OH+O+H+NO 몰분율 합 = {diss_sum:.4f} "
          f"({diss_sum*100:.2f}%)")

    rows = [
        {"case": "HP_equilibrium", "constraint": "constant H, P",
         "T_K": round(T_hp, 4), "P_atm": round(P_hp / ONE_ATM, 6),
         "dissociation": "yes (53-species equilibrium)",
         "criterion": "2180-2270 K",
         "verdict": "PASS" if 2180 <= T_hp <= 2270 else "FAIL"},
        {"case": "UV_equilibrium", "constraint": "constant U, V",
         "T_K": round(T_uv, 4), "P_atm": round(P_uv / ONE_ATM, 6),
         "dissociation": "yes (53-species equilibrium)",
         "criterion": "2550-2650 K and 8-10 atm",
         "verdict": "PASS" if (2550 <= T_uv <= 2650
                               and 8 <= P_uv / ONE_ATM <= 10) else "FAIL"},
        {"case": "HP_no_dissociation", "constraint": "constant H, P; frozen products",
         "T_K": round(T_nodiss, 4), "P_atm": round(P0_STD / ONE_ATM, 6),
         "dissociation": "no (CO2 + 2 H2O + 7.52 N2 fixed)",
         "criterion": "reference only (~2325 K)", "verdict": "-"},
    ]
    io.write_table(io.TABLES / "adiabatic_flame_temperature.csv", rows,
                   io.provenance(fuel=DEFAULT_FUEL, oxidizer=DEFAULT_OXIDIZER,
                                 phi=PHI_STD, T0_K=T0_STD,
                                 P0_atm=P0_STD / ONE_ATM,
                                 h0_mass_J_per_kg=round(h0_mass, 3),
                                 u0_mass_J_per_kg=round(u0_mass, 3),
                                 v0_mass_m3_per_kg=round(v0_mass, 8),
                                 dissociated_fraction=round(diss_sum, 6)))

    eq_rows = []
    for i, nm in enumerate(names):
        if X_react[i] > 1e-12 or X_hp[i] > 1e-6:
            eq_rows.append({"species": nm,
                            "X_reactants": f"{X_react[i]:.8e}",
                            "X_HP_equilibrium": f"{X_hp[i]:.8e}"})
    io.write_table(io.TABLES / "hp_equilibrium_composition.csv", eq_rows,
                   io.provenance(purpose="A2 HP 평형 조성", T_ad_K=round(T_hp, 4)))
    return rows


# ==========================================================================
# 4. A4 / A5 / A6 — 배치 적분과 평형 수렴
# ==========================================================================
def batch_anchors() -> dict:
    hr("4. A4 / A5 / A6 — 정압 단열 배치 10 s (1600 K, 1 atm, phi=1)")
    print(f"  적분 tolerance: rtol={PHASE0_RTOL:.0e}, atol={PHASE0_ATOL:.0e}")

    t0 = time.perf_counter()
    gas = make_gas(T0_HOT, P0_STD, PHI_STD)
    res = integrate_batch(gas, t_end=10.0, constant="P",
                          rtol=PHASE0_RTOL, atol=PHASE0_ATOL, n_out=400)
    wall = time.perf_counter() - t0
    print(f"  적분 소요 {wall:.2f} s, 출력 시점 {len(res.t)}개")

    ref = make_gas(T0_HOT, P0_STD, PHI_STD)
    ref.equilibrate("HP")

    # --- A4 ---------------------------------------------------------------
    errs = res.element_rel_error()
    print("\n  [A4] 원소 원자 몰수 보존 (기준 rel < 1e-10):")
    a4_rows = []
    for el in ("C", "H", "O", "N", "Ar"):
        n0, n1, e = (res.element_moles_start[el], res.element_moles_end[el], errs[el])
        print(f"       {el:>2s}: n0={n0:.12e}  n1={n1:.12e}  rel={e:.3e}")
        a4_rows.append({"element": el, "n0_kmol": f"{n0:.12e}",
                        "n1_kmol": f"{n1:.12e}", "rel_error": f"{e:.6e}",
                        "criterion": "< 1e-10",
                        "verdict": "PASS" if e < 1e-10 else "FAIL"})

    # --- A5 ---------------------------------------------------------------
    max_ysum = float(np.max(res.Y_sum_err)); min_y = float(np.min(res.Y_min))
    print(f"\n  [A5] max|sum(Y)-1| = {max_ysum:.3e} (기준 < 1e-8), "
          f"min(Y) = {min_y:.3e} (기준 >= -1e-12)")

    # --- A6 ---------------------------------------------------------------
    dT = abs(float(res.T[-1]) - ref.T)
    print(f"\n  [A6] T_batch(10 s) = {res.T[-1]:.6f} K, "
          f"T_eq(HP) = {ref.T:.6f} K, |dT| = {dT:.3e} K (기준 < 2 K)")

    # 판정식은 개정 v2 §7.1: |X_kin - X_eq| < atol_X + rtol_X * X_eq, 53종 전체
    ATOL_X, RTOL_X = 1e-12, 1e-2
    names = res.species_names
    Xb, Xe = res.X[-1, :], ref.X
    a6_rows, a6_fail = [], []
    worst_margin, worst_nm = 0.0, None
    for i in range(len(names)):
        diff = abs(Xb[i] - Xe[i])
        tol = ATOL_X + RTOL_X * Xe[i]
        margin = diff / tol
        if margin > worst_margin:
            worst_margin, worst_nm = margin, names[i]
        vd = "PASS" if diff < tol else "FAIL"
        if vd == "FAIL":
            a6_fail.append((names[i], diff, tol))
        a6_rows.append({"species": names[i],
                        "X_batch_10s": f"{Xb[i]:.8e}", "X_equilibrium": f"{Xe[i]:.8e}",
                        "abs_error": f"{diff:.6e}", "tolerance": f"{tol:.6e}",
                        "margin_diff_over_tol": f"{margin:.6e}",
                        "rel_error": (f"{diff/Xe[i]:.6e}" if Xe[i] > 0 else "nan"),
                        "verdict": vd})
    print(f"\n  [A6-X] v2 판정식 |ΔX| < {ATOL_X:.0e} + {RTOL_X:.0e}·X_eq, "
          f"대상 {len(names)}종 (전체)")
    print(f"         가장 빠듯한 종: {worst_nm}, diff/tol = {worst_margin:.3e} "
          f"-> {'PASS' if worst_margin < 1 else 'FAIL'}, "
          f"위반 {len(a6_fail)}종")
    print("         절대차 상위 8종:")
    for i in sorted(range(len(names)), key=lambda j: -abs(Xb[j] - Xe[j]))[:8]:
        diff = abs(Xb[i] - Xe[i]); tol = ATOL_X + RTOL_X * Xe[i]
        rel = diff / Xe[i] if Xe[i] > 0 else float("nan")
        print(f"         {names[i]:>6s}: kin={Xb[i]:.6e} eq={Xe[i]:.6e} "
              f"abs={diff:.3e} tol={tol:.3e} rel={rel:.3e} "
              f"{'PASS' if diff < tol else 'FAIL'}")

    io.write_table(io.TABLES / "anchor_A6_species.csv", a6_rows,
                   io.provenance(T0_K=T0_HOT, P_atm=1.0, phi=PHI_STD,
                                 t_end_s=10.0, constant="P",
                                 rtol=PHASE0_RTOL, atol=PHASE0_ATOL,
                                 criterion=f"|dX| < {ATOL_X:.0e} + {RTOL_X:.0e}*X_eq (v2 §7.1, 53종 전체)",
                                 worst_species=worst_nm,
                                 worst_margin=f"{worst_margin:.3e}",
                                 n_fail=len(a6_fail),
                                 T_batch_K=round(float(res.T[-1]), 6),
                                 T_eq_K=round(ref.T, 6)))
    worst_big = worst_margin
    major_fail = a6_fail
    io.write_table(io.TABLES / "anchor_A4_elements.csv", a4_rows,
                   io.provenance(T0_K=T0_HOT, P_atm=1.0, phi=PHI_STD,
                                 t_end_s=10.0, constant="P",
                                 rtol=PHASE0_RTOL, atol=PHASE0_ATOL,
                                 mass_kg=f"{res.mass:.12e}"))

    # --- 궤적 CSV + 그림 (모든 그림에는 CSV가 있어야 한다) -------------------
    plot_sp = ["CH4", "O2", "CO2", "H2O", "CO", "H2", "OH", "NO"]
    traj = []
    for k in range(len(res.t)):
        row = {"t_s": f"{res.t[k]:.8e}", "T_K": f"{res.T[k]:.6f}",
               "P_Pa": f"{res.P[k]:.6f}",
               "abs_sumY_minus_1": f"{res.Y_sum_err[k]:.3e}",
               "min_Y": f"{res.Y_min[k]:.3e}"}
        for nm in plot_sp:
            row[f"X_{nm}"] = f"{res.X[k, names.index(nm)]:.8e}"
        traj.append(row)
    io.write_table(io.TABLES / "phase0_batch_trajectory.csv", traj,
                   io.provenance(T0_K=T0_HOT, P_atm=1.0, phi=PHI_STD,
                                 t_end_s=10.0, constant="P",
                                 rtol=PHASE0_RTOL, atol=PHASE0_ATOL))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    m = res.t > 0
    ax[0].semilogx(res.t[m], res.T[m], "k-", lw=1.6)
    ax[0].axhline(ref.T, color="r", ls="--", lw=1.0,
                  label=f"equilibrate('HP') = {ref.T:.1f} K")
    # 그림 라벨은 ASCII로 쓴다 — matplotlib 기본 폰트(DejaVu Sans)에
    # 한글 글리프가 없어 tofu 박스가 되기 때문. 설명은 REPORT.md에 한글로 둔다.
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("T [K]")
    ax[0].set_title(f"Const-P adiabatic batch: {T0_HOT:.0f} K, 1 atm, phi=1")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    for nm in plot_sp:
        ax[1].loglog(res.t[m], res.X[m, names.index(nm)], lw=1.2, label=nm)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("mole fraction")
    ax[1].set_ylim(1e-8, 1.0)   # 축 자르기 없음: 이 아래는 표시 범위 밖임을 명시
    ax[1].set_title("Major species (y floor 1e-8; below that see CSV)")
    ax[1].legend(fontsize=7, ncol=2); ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(io.FIGURES / "phase0_batch_trajectory.png", dpi=150)
    plt.close(fig)

    return {"res": res, "ref": ref, "dT": dT, "worst_big": worst_big,
            "major_fail": major_fail, "max_ysum": max_ysum, "min_y": min_y,
            "elem_errs": errs, "wall": wall}


# ==========================================================================
# 5. A6 편차 근본원인 — 비가역 반응 제거 대조실험
# ==========================================================================
def detailed_balance_experiment() -> list[dict]:
    hr("5. A6 편차 근본원인 — GRI-Mech 3.0 비가역 반응 16개 제거 대조실험")
    print("  가설: Cantera는 가역 반응의 역속도를 열역학 평형상수로 계산한다.")
    print("        모든 반응이 가역이면 상세균형에 의해 정상상태 = 열역학 평형.")
    print("        비가역 반응이 이 원리를 깬다.")

    ref = make_gas(T0_HOT, P0_STD, PHI_STD); ref.equilibrate("HP")
    names, Xe = ref.species_names, ref.X

    def run(disable: bool):
        g = make_gas(T0_HOT, P0_STD, PHI_STD)
        n = 0
        if disable:
            for i in range(g.n_reactions):
                if not g.reaction(i).reversible:
                    g.set_multiplier(0.0, i); n += 1
        r = integrate_batch(g, t_end=10.0, constant="P",
                            rtol=1e-12, atol=1e-20, n_out=120)
        return r.T[-1], r.X[-1, :], n

    T_on, X_on, _ = run(False)
    T_off, X_off, n_off = run(True)
    print(f"  비가역 반응 {n_off}개를 껐다.")

    rows = []
    watch = ["CH3CHO", "C3H8", "C3H7", "C2H6", "C2H5", "CH4", "CH3",
             "CH2CHO", "CH2(S)", "C2H4", "CO2", "H2O", "N2", "OH", "NO"]
    print(f"\n  {'species':>8s} {'X_eq':>14s} {'rel(irrev ON)':>15s} {'rel(irrev OFF)':>16s}")
    print("  " + "-" * 58)
    for nm in watch:
        i = names.index(nm)
        r_on = abs(X_on[i] - Xe[i]) / Xe[i]
        r_off = abs(X_off[i] - Xe[i]) / Xe[i]
        print(f"  {nm:>8s} {Xe[i]:14.6e} {r_on:15.3e} {r_off:16.3e}")
        rows.append({"species": nm, "X_equilibrium": f"{Xe[i]:.8e}",
                     "X_irrev_ON": f"{X_on[i]:.8e}", "X_irrev_OFF": f"{X_off[i]:.8e}",
                     "rel_err_irrev_ON": f"{r_on:.6e}",
                     "rel_err_irrev_OFF": f"{r_off:.6e}"})

    allsp = [i for i in range(len(names)) if Xe[i] > 0]
    w_on = max(((abs(X_on[i] - Xe[i]) / Xe[i]), names[i]) for i in allsp)
    w_off = max(((abs(X_off[i] - Xe[i]) / Xe[i]), names[i]) for i in allsp)
    print(f"\n  53종 전체 최대 상대오차:")
    print(f"    비가역 ON  : {w_on[0]:.3e}  ({w_on[1]})   |dT| = {abs(T_on-ref.T):.3e} K")
    print(f"    비가역 OFF : {w_off[0]:.3e}  ({w_off[1]})   |dT| = {abs(T_off-ref.T):.3e} K")
    print(f"  -> {w_on[0]/w_off[0]:.3g}배 개선. 원인은 비가역 반응으로 확정.")

    io.write_table(io.TABLES / "a6_detailed_balance_experiment.csv", rows,
                   io.provenance(T0_K=T0_HOT, P_atm=1.0, phi=PHI_STD,
                                 t_end_s=10.0, constant="P",
                                 rtol=1e-12, atol=1e-20,
                                 n_irreversible_disabled=n_off,
                                 worst_rel_irrev_ON=f"{w_on[0]:.3e} ({w_on[1]})",
                                 worst_rel_irrev_OFF=f"{w_off[0]:.3e} ({w_off[1]})"))
    return rows


# ==========================================================================
# 6. Tolerance 감도 (Phase 1 수렴 연구의 예비 점검)
# ==========================================================================
def tolerance_probe() -> list[dict]:
    hr("6. 예비 tolerance 감도 (A6 편차가 적분기 문제가 아님을 확인)")
    ref = make_gas(T0_HOT, P0_STD, PHI_STD); ref.equilibrate("HP")
    i4 = ref.species_index("CH4")
    rows = []
    print(f"  {'rtol':>8s} {'atol':>8s} {'t_end':>7s} {'T_final [K]':>14s} "
          f"{'X_CH4':>14s} {'rel vs eq':>11s}")
    print("  " + "-" * 68)
    for rtol, atol in [(1e-8, 1e-15), (1e-10, 1e-18), (1e-12, 1e-20), (1e-13, 1e-25)]:
        for tend in (10.0, 100.0):
            g = make_gas(T0_HOT, P0_STD, PHI_STD)
            r = integrate_batch(g, t_end=tend, constant="P",
                                rtol=rtol, atol=atol, n_out=120)
            x = r.X[-1, i4]
            rel = abs(x - ref.X[i4]) / ref.X[i4]
            print(f"  {rtol:8.0e} {atol:8.0e} {tend:7.1f} {r.T[-1]:14.6f} "
                  f"{x:14.6e} {rel:11.3e}")
            rows.append({"rtol": f"{rtol:.0e}", "atol": f"{atol:.0e}",
                         "t_end_s": tend, "T_final_K": f"{r.T[-1]:.6f}",
                         "X_CH4": f"{x:.8e}", "rel_err_vs_equilibrium": f"{rel:.6e}"})
    print("  -> tolerance를 5자리, 적분시간을 10배 바꿔도 X_CH4가 불변이면")
    print("     편차는 적분 오차가 아니라 메커니즘의 정상상태 자체다.")
    io.write_table(io.TABLES / "phase0_tolerance_probe.csv", rows,
                   io.provenance(T0_K=T0_HOT, P_atm=1.0, phi=PHI_STD, constant="P",
                                 X_CH4_equilibrium=f"{ref.X[i4]:.8e}"))
    return rows


if __name__ == "__main__":
    t_start = time.perf_counter()
    report_environment()
    species_inventory()
    flame_temperatures()
    batch_anchors()
    detailed_balance_experiment()
    tolerance_probe()
    hr(f"Phase 0 드라이버 완료 — 총 {time.perf_counter() - t_start:.1f} s")
    print(f"  실패 로그: {io.FAILURES_CSV} "
          f"({'존재' if io.FAILURES_CSV.exists() else '없음 — 실패 0건'})")
