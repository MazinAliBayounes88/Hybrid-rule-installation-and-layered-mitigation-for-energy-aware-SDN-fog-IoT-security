"""The Sobol' / Morris code is checked on functions whose indices are KNOWN, before it is trusted on the simulator."""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("P2_CODE") or (lambda h, p: os.path.join(p, "code") if os.path.isdir(os.path.join(p, "code")) else p)(os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd
import p2_post as POST
from scipy.stats import qmc

bad = 0
def check(name, ok, info=""):
    global bad
    print(("PASS " if ok else "FAIL ") + name + ("  " + info if info else ""))
    bad += (not ok)

# ---- Ishigami: f = sin x1 + 7 sin^2 x2 + 0.1 x3^4 sin x1, x ~ U(-pi, pi).  Analytic: S1 = [0.3139, 0.4424, 0], ST = [0.5576, 0.4424, 0.2437]
def ishigami(x):
    return np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])
N, d = 4096, 3
U = qmc.Sobol(d=2 * d, scramble=True, seed=1).random_base2(12)
A, B = U[:, :d] * 2 * np.pi - np.pi, U[:, d:] * 2 * np.pi - np.pi
fA, fB = ishigami(A), ishigami(B)
AB = np.empty((N, d))
for i in range(d):
    X_ = A.copy(); X_[:, i] = B[:, i]; AB[:, i] = ishigami(X_)
r = POST.sobol_indices(fA, fB, AB, boot=200, seed=0)
s1_true, st_true = np.array([0.3139, 0.4424, 0.0]), np.array([0.5576, 0.4424, 0.2437])
check("Ishigami first-order indices", np.allclose(r["S1"], s1_true, atol=0.03), str(np.round(r["S1"], 3)))
check("Ishigami total-order indices", np.allclose(r["ST"], st_true, atol=0.03), str(np.round(r["ST"], 3)))
check("true values inside the bootstrap CIs (slack 0.03)", bool(np.all((r["ST_lo"] - 0.03 <= st_true) & (st_true <= r["ST_hi"] + 0.03))))

# ---- the whole path through make_design / sens_analyze with a SYNTHETIC response of known structure
des = POST.make_design("B", 32, 6, seed=3)
prm = [p[0] for p in POST.sens_params("B")]
def resp(row):                                          # log10 R = -0.4 + 0.5*u_uniform_f - 0.1*u_guard_k  (no other parameter matters)
    return -0.4 + 0.5 * row["u_uniform_f"] - 0.1 * row["u_guard_k"]
recs = []
for rec in des.to_dict("records"):
    y = resp(rec)
    for s in ("normal", "ddos_botnet"):
        recs.append(dict(pt=rec["pt"], scenario=s, system="S2", edsp=10 ** (y / 2 + 1.0)))
        recs.append(dict(pt=rec["pt"], scenario=s, system="S1", edsp=10 ** (1.0 - y / 2)))
df = pd.DataFrame(recs)
res = POST.sens_analyze(df, des, "B", boot=100, seed=0)
sob = res["sobol"].set_index("param")
check("synthetic response: uniform_f carries most of the variance", sob["ST"].idxmax() == "uniform_f", f"ST uniform_f={sob.loc['uniform_f','ST']:.2f} guard_k={sob.loc['guard_k','ST']:.2f}")
check("synthetic response: an irrelevant parameter has ST ~ 0", abs(sob.loc["margin", "ST"]) < 0.05, f"margin ST={sob.loc['margin','ST']:.3f}")
mo = res["morris"].set_index("param")
check("Morris ranks uniform_f first", mo["mu_star"].idxmax() == "uniform_f", str(mo["mu_star"].round(3).sort_values(ascending=False).head(3).to_dict()))
sal = des[des.block.isin(["A", "B", "AB"])]
expected = float(np.mean([resp(r_) < 0 for r_ in sal.to_dict("records")]))
got = float(res["prob"].set_index("scenario").loc["normal", "P_S2_better"])
check("P(S2 better) equals the share of Saltelli points with y < 0", abs(got - expected) < 1e-12, f"{got:.4f} vs {expected:.4f}")
check("the CI of P contains the estimate", bool(((res["prob"]["ci_lo"] <= res["prob"]["P_S2_better"] + 1e-9) & (res["prob"]["P_S2_better"] <= res["prob"]["ci_hi"] + 1e-9)).all()))
print("ALL SOBOL TESTS PASSED" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
