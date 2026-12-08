"""Phase 4 후속 분석 (PHASE4_REPORT §5 미해결 3건). 판정·문턱은 바꾸지 않는다 — diagnostic 전용.

    python run_phase4_followup.py eta     # (1) 농후 η* > 100 % 원인
    python run_phase4_followup.py third   # (2) 희박 φ 0.5 제3 경로 NO 분해
    python run_phase4_followup.py reburn  # (3) 농후 PFR NO 감소 반응
"""

from __future__ import annotations

import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cantera as ct
import numpy as np

from src import cstr as C
from src import io_utils as io
from src import nox
from src import pfr
from src import settings
from src.mech import make_gas

warnings.filterwarnings("ignore")

P = ct.one_atm
T_IN = 300.0
G = 1.0


def meta(**kw):
    m = io.provenance(T_in=f"{T_IN} K", P=f"{P} Pa", rtol=settings.ADOPTED_RTOL,
                      atol=settings.ADOPTED_ATOL, eps=settings.ADOPTED_EPS,
                      H=settings.ADOPTED_H, brief="v18.1 후속 (diagnostic)")
    m.update(kw)
    return m


def fmt(rows):
    return [{k: (f"{v:.6e}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


def solve(phi, tau, mult=None):
    s = C.solve_cstr(T_IN, P, phi, tau, init_TPY=None, eps=settings.ADOPTED_EPS,
                     H=settings.ADOPTED_H, multipliers=mult or None)
    return s


# --------------------------------------------------------------------------
# (1) η* > 100 %
# --------------------------------------------------------------------------
SP_L = ("CH4", "CO", "H2")


def eta_point(job):
    warnings.filterwarnings("ignore")
    phi, tau = job
    gas = ct.Solution("gri30.yaml")
    s = solve(phi, tau)
    gin = make_gas(T_IN, P, phi)
    Yin = np.array(gin.Y)
    n = gas.species_names
    lhv = {k: nox._lhv(gas, k) for k in SP_L}
    f = Yin[n.index("CH4")] * lhv["CH4"]
    gas.TPY = s.T_ss, P, s.Y
    Xo = np.array(gas.X); h_out = gas.enthalpy_mass
    # TP 평형 (η* 정의의 기준)
    g = ct.Solution("gri30.yaml"); g.TPY = s.T_ss, P, s.Y; g.equilibrate("TP")
    Ye, Xe, h_eqTP = np.array(g.Y), np.array(g.X), g.enthalpy_mass
    # HP 평형 (같은 엔탈피 — 단열 기준)
    g2 = ct.Solution("gri30.yaml"); g2.TPY = s.T_ss, P, s.Y; g2.equilibrate("HP")
    Yh, Xh, T_hp = np.array(g2.Y), np.array(g2.X), g2.T
    r = {"phi": phi, "tau_s": tau, "status": s.status, "T_out_K": s.T_ss, "T_HPeq_K": T_hp}
    for k in SP_L:
        i = n.index(k)
        r[f"dL_{k}_over_Lin"] = (s.Y[i] - Ye[i]) * lhv[k] / f    # 출구 − TP평형
    r["dL_tot_over_Lin"] = sum(r[f"dL_{k}_over_Lin"] for k in SP_L)
    r["eta_star_H2"] = 1 - r["dL_tot_over_Lin"]
    r["eta_star_HP"] = 1 - sum((s.Y[n.index(k)] - Yh[n.index(k)]) * lhv[k] for k in SP_L) / f
    def q(X):
        return X[n.index("CO2")] * X[n.index("H2")] / (X[n.index("CO")] * X[n.index("H2O")])
    r["Q_WGS_out"] = q(Xo); r["K_WGS_TP"] = q(Xe); r["Q_over_K"] = q(Xo) / q(Xe)
    for k in ("CO", "H2", "CO2", "H2O", "CH4", "C2H2", "O2"):
        r[f"X_{k}_out"] = float(Xo[n.index(k)]); r[f"X_{k}_eqTP"] = float(Xe[n.index(k)])
    # 출구 상태의 엔탈피와 같은 T 의 TP 평형 엔탈피 차 [J/kg]: <0 이면 평형이 더 발열 완료 상태
    r["h_eqTP_minus_h_out_J_per_kg"] = h_eqTP - h_out
    r["L_in_J_per_kg"] = f
    return r


def run_eta():
    jobs = [(phi, tau) for phi in (1.0, 1.1, 1.2, 1.3, 1.4) for tau in (1e-3, 1e-2, 1e-1)]
    with Pool(min(12, len(jobs))) as pool:
        rows = pool.map(eta_point, jobs)
    io.write_table(io.TABLES / "phase4fu_eta_star.csv", fmt(rows),
                   meta(purpose="FU-1 η*>100% 진단: 출구 − TP평형 연소열 분해, WGS Q/K, HP 평형 대안"))
    for r in rows:
        print(f"φ {r['phi']:.1f} τ {r['tau_s']:.0e}  T {r['T_out_K']:.1f}  η* {100*r['eta_star_H2']:.3f}%"
              f"  dCH4 {100*r['dL_CH4_over_Lin']:+.3f} dCO {100*r['dL_CO_over_Lin']:+.3f}"
              f" dH2 {100*r['dL_H2_over_Lin']:+.3f}  Q/K {r['Q_over_K']:.3f}"
              f"  η*_HP {100*r['eta_star_HP']:.3f}%  T_HP {r['T_HPeq_K']:.1f}"
              f"  C2H2 {r['X_C2H2_out']:.2e}", flush=True)
    # 그림
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for tau, mk in zip((1e-3, 1e-2, 1e-1), "os^"):
        rr = [r for r in rows if r["tau_s"] == tau]
        ph = [r["phi"] for r in rr]
        ax[0].plot(ph, [100 * r["eta_star_H2"] for r in rr], mk + "-", label=f"η* (TP), τ={tau*1e3:g} ms")
        ax[0].plot(ph, [100 * r["eta_star_HP"] for r in rr], mk + "--", label=f"η* (HP), τ={tau*1e3:g} ms")
        ax[1].plot(ph, [r["Q_over_K"] for r in rr], mk + "-", label=f"τ={tau*1e3:g} ms")
    ax[0].axhline(100, c="k", lw=0.6); ax[0].set_xlabel("φ"); ax[0].set_ylabel("η* [%]")
    ax[0].legend(fontsize=7)
    ax[1].axhline(1, c="k", lw=0.6); ax[1].set_xlabel("φ"); ax[1].set_ylabel("Q_WGS / K_WGS(T_out) [-]")
    ax[1].set_yscale("log"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(io.FIGURES / "phase4fu_eta_star.png", dpi=150)


# --------------------------------------------------------------------------
# (2) 희박 제3 경로
# --------------------------------------------------------------------------
def species_set(gas, sp):
    """sp 의 순 화학량론계수가 0 이 아닌 반응 (자료 모델에서)."""
    out = []
    for j, r in enumerate(gas.reactions()):
        nu = r.products.get(sp, 0) - r.reactants.get(sp, 0)
        if nu != 0:
            out.append(j)
    return out


def n2_fixation_groups(gas):
    """N2 를 순소비하는 반응을 경로로 분류 (N2 순계수 ≠ 0 인 반응)."""
    z = set(nox.zeldovich(gas)); pr = set(nox.prompt_initiation(gas))
    n2o = set(species_set(gas, "N2O")); nnh = set(species_set(gas, "NNH"))
    groups = {}
    for j in species_set(gas, "N2"):
        if j in z: g = "Zeldovich"
        elif j in pr: g = "prompt"
        elif j in n2o: g = "N2O"
        elif j in nnh: g = "NNH"
        else: g = "other"
        groups[j] = g
    return groups


def third_point(job):
    warnings.filterwarnings("ignore")
    phi, tau, mode = job
    gas = ct.Solution("gri30.yaml")
    n2o = species_set(gas, "N2O"); nnh = species_set(gas, "NNH")
    if mode == "NoN2O": mult = {j: 0.0 for j in n2o}
    elif mode == "NoNNH": mult = {j: 0.0 for j in nnh}
    elif mode == "NoN2O_NoNNH": mult = {j: 0.0 for j in set(n2o) | set(nnh)}
    else: mult = nox.multipliers(gas, mode)
    s = solve(phi, tau, mult)
    gas.TPY = s.T_ss, P, s.Y
    for j, lam in mult.items():
        gas.set_multiplier(lam, j)
    n = gas.species_names
    row = {"phi": phi, "tau_s": tau, "mode": mode, "status": s.status, "T_ss_K": s.T_ss,
           "X_NO": float(gas.X[n.index("NO")]), "X_N2O": float(gas.X[n.index("N2O")]),
           "X_NNH": float(gas.X[n.index("NNH")]),
           "NO_ppm_15O2dry": nox.ppm_15o2_dry(np.array(gas.X), n, "NO")}
    rop = []
    if mode == "Full":
        # 정상상태 N2 고정 속도 (경로별) [kmol N2/(m3 s)]: −ν_N2 · q_j
        q = gas.net_rates_of_progress; eqs = gas.reaction_equations()
        groups = n2_fixation_groups(gas)
        tot = {}
        for j, g in groups.items():
            r = gas.reaction(j)
            nu = r.products.get("N2", 0) - r.reactants.get("N2", 0)
            fix = -nu * q[j]
            tot[g] = tot.get(g, 0.0) + fix
            rop.append({"phi": phi, "tau_s": tau, "j": j, "equation": eqs[j], "group": g,
                        "N2_fixation_kmol_m3_s": float(fix)})
        totfix = sum(tot.values())
        for g in ("Zeldovich", "prompt", "N2O", "NNH", "other"):
            row[f"fix_{g}_frac"] = tot.get(g, 0.0) / totfix if totfix else float("nan")
        row["fix_total_kmol_m3_s"] = totfix
        # NO 순생성 반응 상위
        nuNO = gas.product_stoich_coeffs[n.index("NO")] - gas.reactant_stoich_coeffs[n.index("NO")]
        w = nuNO * q
        for j in np.argsort(-np.abs(w))[:12]:
            rop.append({"phi": phi, "tau_s": tau, "j": int(j), "equation": eqs[j], "group": "NO_rop",
                        "N2_fixation_kmol_m3_s": float(w[j])})
    return row, rop


def run_third():
    modes = ["Full", "Thermal", "NoPrompt", "NoN2O", "NoNNH", "NoN2O_NoNNH"]
    jobs = [(phi, tau, m) for phi in (0.5, 0.7, 1.0) for tau in (1e-2, 1e-1) for m in modes]
    with Pool(12) as pool:
        out = pool.map(third_point, jobs)
    rows = [o[0] for o in out]; rop = [x for o in out for x in o[1]]
    full = {(r["phi"], r["tau_s"]): r for r in rows if r["mode"] == "Full"}
    for r in rows:
        f = full[(r["phi"], r["tau_s"])]
        r["NO_frac_of_Full"] = r["X_NO"] / f["X_NO"]
        r["dT_vs_Full_K"] = r["T_ss_K"] - f["T_ss_K"]
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    io.write_table(io.TABLES / "phase4fu_third_pathway.csv", fmt(rows),
                   meta(purpose="FU-2 희박 제3 경로: 경로 차단 블록 + 정상상태 N2 고정 분해"),
                   fieldnames=keys)
    io.write_table(io.TABLES / "phase4fu_third_rop.csv", fmt(rop),
                   meta(purpose="FU-2 반응별 N2 고정 속도와 NO 순생성 상위 12 (Full, 정상상태)"))
    for r in rows:
        extra = ""
        if r["mode"] == "Full":
            extra = "  fix: " + " ".join(f"{g} {100*r[f'fix_{g}_frac']:.1f}%" for g in
                                         ("Zeldovich", "prompt", "N2O", "NNH", "other"))
        print(f"φ {r['phi']:.1f} τ {r['tau_s']:.0e} {r['mode']:12s} T {r['T_ss_K']:.2f} "
              f"NO/Full {r['NO_frac_of_Full']:.3f} dT {r['dT_vs_Full_K']:+.2f}{extra}", flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    labs = [f"φ{p:g}\nτ{t*1e3:g}ms" for (p, t) in full]
    gs = ("Zeldovich", "prompt", "N2O", "NNH", "other")
    bottom = np.zeros(len(full))
    for g in gs:
        v = np.array([100 * full[k][f"fix_{g}_frac"] for k in full])
        ax.bar(labs, v, bottom=bottom, label=g); bottom += v
    ax.set_ylabel("steady-state N2 fixation share [%]"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(io.FIGURES / "phase4fu_third_pathway.png", dpi=150)


# --------------------------------------------------------------------------
# (3) 농후 PFR NO 감소
# --------------------------------------------------------------------------
def reburn_point(phi):
    warnings.filterwarnings("ignore")
    s = solve(phi, 1e-3)
    zr = pfr.integrate_pfr_z(s.T_ss, P, s.Y, G, 5.0, rtol=settings.ADOPTED_RTOL,
                             atol_T=1e-4, atol_Y=1e-18, t_target=0.1 * 1.0001, dense=True)
    gas = ct.Solution("gri30.yaml"); n = gas.species_names; iNO = n.index("NO")
    nuNO = gas.product_stoich_coeffs[iNO] - gas.reactant_stoich_coeffs[iNO]
    eqs = gas.reaction_equations()
    # 균일 4000 점 + 적분기 내부 스텝과 그 중점 (초기 급변 해상, FU-3 v2)
    zmid = 0.5 * (zr.z[1:] + zr.z[:-1])
    zz = np.unique(np.concatenate([np.linspace(zr.z[0], zr.z[-1], 4000), zr.z, zmid]))
    ys = zr.sol.sol(zz); t = ys[-1]
    # dY_NO/dt = W_NO ω_NO / ρ  → 반응별 기여 ΔY_NO,j = ∫ W_NO ν q_j / ρ dt
    contrib = np.zeros((len(zz), gas.n_reactions)); YNO = np.zeros(len(zz))
    for i in range(len(zz)):
        gas.TPY = ys[0, i], P, ys[1:-1, i]
        contrib[i] = nuNO * gas.net_rates_of_progress * gas.molecular_weights[iNO] / gas.density
        YNO[i] = gas.Y[iNO]
    rows = []
    for (ta, tb) in ((0.0, 1e-2), (1e-2, 1e-1), (0.0, 1e-1)):
        m = (t >= ta) & (t <= tb)
        I = np.trapezoid(contrib[m], t[m], axis=0)
        dY = YNO[m][-1] - YNO[m][0]
        for j in np.argsort(-np.abs(I))[:15]:
            rows.append({"phi": phi, "t_a_s": ta, "t_b_s": tb, "j": int(j), "equation": eqs[j],
                         "dY_NO_j": float(I[j]), "frac_of_net_dY_NO": float(I[j] / dY),
                         "net_dY_NO": float(dY), "sum_all_j": float(I.sum())})
    # 시간 이력 (N 종)
    hist = []
    for i in range(0, len(zz), max(1, len(zz) // 100)):
        gas.TPY = ys[0, i], P, ys[1:-1, i]
        hist.append({"phi": phi, "t_s": float(t[i]), "T_K": float(ys[0, i]),
                     **{f"X_{k}": float(gas.X[n.index(k)]) for k in
                        ("NO", "HCN", "NH3", "NH", "NH2", "N2O", "HNCO", "CN", "CH", "CH2", "CH3", "HCCO", "H2", "CO")}})
    return rows, hist


def run_reburn():
    phis = [1.0, 1.2, 1.3]
    with Pool(3) as pool:
        out = pool.map(reburn_point, phis)
    rows = [x for o in out for x in o[0]]; hist = [x for o in out for x in o[1]]
    io.write_table(io.TABLES / "phase4fu_reburn_rop.csv", fmt(rows),
                   meta(purpose="FU-3 CSTR(1 ms)→PFR: 구간별 반응별 NO 질량분율 기여 ∫W ν q/ρ dt, 상위 15"))
    io.write_table(io.TABLES / "phase4fu_reburn_history.csv", fmt(hist),
                   meta(purpose="FU-3 CSTR(1 ms)→PFR N 종 이력 (Full)"))
    for r in rows:
        if r["frac_of_net_dY_NO"] is not None and abs(r["dY_NO_j"]) > 0.05 * abs(r["net_dY_NO"]):
            print(f"φ {r['phi']:.1f} [{r['t_a_s']:.0e},{r['t_b_s']:.0e}] net {r['net_dY_NO']:+.3e} "
                  f"(Σ {r['sum_all_j']:+.3e})  [{r['j']}] {r['equation']:32s} {r['dY_NO_j']:+.3e}", flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for a, phi in zip(ax, phis):
        h = [x for x in hist if x["phi"] == phi]
        tt = np.array([x["t_s"] for x in h]) * 1e3
        for k in ("NO", "HCN", "NH3", "NH2", "HNCO", "N2O"):
            a.semilogy(tt, [max(x[f"X_{k}"], 1e-12) for x in h], label=k)
        a.set_title(f"φ = {phi:g}"); a.set_xlabel("PFR t [ms]"); a.set_ylim(1e-10, 1e-3)
    ax[0].set_ylabel("X [-]"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(io.FIGURES / "phase4fu_reburn.png", dpi=150)




# --------------------------------------------------------------------------
# (4) τ_ext(φ) — Phase 2 방법 그대로 (find_tau_ext, ε = ADOPTED_EPS, tol_rel 0.005)
# --------------------------------------------------------------------------
def text_point(phi):
    warnings.filterwarnings("ignore")
    r = C.find_tau_ext(T_IN, P, phi, settings.ADOPTED_EPS, H=settings.ADOPTED_H, tol_rel=0.005)
    return {"phi": phi, "tau_ext_s": r.tau_ext, "tau_lit_s": r.tau_lit, "tau_non_s": r.tau_non,
            "rel_width": r.rel_width, "n_bisect": r.n_bisect, "n_indeterminate": r.n_indeterminate,
            "wall_s": r.wall_time_s}


def run_text():
    phis = [0.5, 0.6, 0.7, 1.0]
    with Pool(4) as pool:
        rows = pool.map(text_point, phis)
    io.write_table(io.TABLES / "phase4fu_tau_ext.csv", fmt(rows),
                   meta(purpose="FU-4 τ_ext(φ), T_in 300 K, find_tau_ext tol_rel 0.005"))
    for r in rows:
        print(f"φ {r['phi']:.1f}  τ_ext {r['tau_ext_s']:.4e} s  [{r['tau_non_s']:.4e}, {r['tau_lit_s']:.4e}]"
              f"  indet {r['n_indeterminate']}  {r['wall_s']:.0f} s", flush=True)


# --------------------------------------------------------------------------
# (5) HNO 의 행방 — 농후 PFR (φ 1.2, 1.3), [10, 100] ms 구간 HNO 소비/생성 반응 적분
# --------------------------------------------------------------------------
def hno_point(phi):
    warnings.filterwarnings("ignore")
    s = solve(phi, 1e-3)
    zr = pfr.integrate_pfr_z(s.T_ss, P, s.Y, G, 5.0, rtol=settings.ADOPTED_RTOL,
                             atol_T=1e-4, atol_Y=1e-18, t_target=0.1 * 1.0001, dense=True)
    gas = ct.Solution("gri30.yaml"); n = gas.species_names; eqs = gas.reaction_equations()
    zmid = 0.5 * (zr.z[1:] + zr.z[:-1])
    zz = np.unique(np.concatenate([np.linspace(zr.z[0], zr.z[-1], 4000), zr.z, zmid]))
    ys = zr.sol.sol(zz); t = ys[-1]
    # 몰 기준 [kmol/kg]: d(Y_k/W_k)/dt = ν_kj q_j / ρ
    sp = ("HNO", "NO", "NH", "N", "NH2", "NH3", "N2O")
    nu = {k: gas.product_stoich_coeffs[n.index(k)] - gas.reactant_stoich_coeffs[n.index(k)] for k in sp}
    C_ = {k: np.zeros((len(zz), gas.n_reactions)) for k in sp}
    for i in range(len(zz)):
        gas.TPY = ys[0, i], P, ys[1:-1, i]
        q = gas.net_rates_of_progress / gas.density
        for k in sp:
            C_[k][i] = nu[k] * q
    rows = []
    for (ta, tb) in ((0.0, 1e-2), (1e-2, 1e-1)):
        m = (t >= ta) & (t <= tb)
        for k in sp:
            I = np.trapezoid(C_[k][m], t[m], axis=0)
            gross_out = -I[I < 0].sum()
            for j in np.argsort(-np.abs(I))[:8]:
                rows.append({"phi": phi, "t_a_s": ta, "t_b_s": tb, "species": k, "j": int(j),
                             "equation": eqs[j], "dn_kmol_per_kg": float(I[j]),
                             "frac_of_gross_consumption": float(I[j] / gross_out) if gross_out else float("nan")})
    return rows


def run_hno():
    with Pool(2) as pool:
        out = pool.map(hno_point, [1.2, 1.3])
    rows = [x for o in out for x in o]
    io.write_table(io.TABLES / "phase4fu_hno_fate.csv", fmt(rows),
                   meta(purpose="FU-5 CSTR(1 ms)→PFR 구간별 N 종 반응별 몰 수지 [kmol/kg], 상위 8"))
    for r in rows:
        if r["species"] in ("HNO", "NH", "N", "NH2") and r["t_a_s"] == 1e-2:
            print(f"φ {r['phi']:.1f} {r['species']:4s} [{r['j']}] {r['equation']:30s} {r['dn_kmol_per_kg']:+.3e}"
                  f"  ({100*r['frac_of_gross_consumption']:+.1f}% of gross out)", flush=True)

if __name__ == "__main__":
    {"eta": run_eta, "third": run_third, "reburn": run_reburn, "text": run_text, "hno": run_hno}[sys.argv[1]]()
