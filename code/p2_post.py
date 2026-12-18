"""
p2_post.py (v5) -- POST-HOC controls, stronger baselines, global sensitivity, effect sizes with bootstrap CIs, LaTeX tables.

WHY THIS FILE EXISTS
  The FULL run of E1-E14 was read by its author BEFORE anything below was designed.  Everything here is therefore POST-HOC / EXPLORATORY with respect to
  that run, and is labelled so everywhere (file names, report, plan file).  What can still be kept honest is the PROCEDURE: P2_POSTHOC_PLAN_<MODE>.md is
  written ONCE, before E15-E18 run, and fixes the systems, the parameter ranges, the seeds, the decision rules and the SHA-256 of this file; the verdicts
  are then produced mechanically (posthoc_verdicts).  E1-E14, their CSVs, their fingerprints and the registered hypotheses are NOT touched.

WHAT IS HERE
  E15  controls  : S2b (analytic orchestrator with margin 0 / 0.05 = a TUNED non-ML policy), S4b (oracle mitigation + the PPO/LSTM orchestration of S3 = the
                   real upper bound for S3) and the 2 x 2 x 2 {reactive,hybrid} x {uniform,layered} x {guard off/on} matrix with the Paper-1 ML stack.
                   S1 and S3 are cells of that matrix and are read from E4a (same seeds, same configs), so nothing is computed twice.
  E16  baselines : STRONGER baselines implemented in the engine: a per-source rate limiter (mitigation="ratelimit") and a standing per-class token bucket
                   (tb_k), each in reactive and hybrid mode, with the same non-ML control plane as S2.
  E17  sensitivity (architecture twin): S1n (= S1 with the non-ML control plane, so NOTHING is trained and every constant can be varied) vs S2 over ALL
                   assumed constants at once (Saltelli/Sobol' + Morris designs).  P(S2 beats S1n) over the assumed ranges, Sobol' indices of the log ratio.
  E18  sensitivity (ML systems): S1 (PPO + LSTM + XGBoost, trained ONCE at the nominal constants) vs S2 over the constants that do not move the ML's inputs
                   (defence strengths, attack size, control-plane latencies).  Constants the learned components were trained against (polling, sampling,
                   fleet power) are NOT varied there: it would measure the retraining gap, not the architecture.
  effects : effect sizes (Hedges g_z, ratio of means, probability of superiority) and BOOTSTRAP CIs of every contrast; p-values are kept but marked descriptive.
  LaTeX   : booktabs tables of the above.

HONESTY NOTES
  * Seeds of a simulator are not a sample of a population: a bootstrap CI over seeds measures Monte-Carlo noise of THIS model, not model error.  That is why
    E17/E18 exist: they put a distribution on the assumed constants.  The ranges in SENS_PARAMS are the author's judgement, not data.
  * "S2 beats S1" is about S1 as RECONSTRUCTED here (uniform drop, XGBoost, PPO, LSTM), not about Paper 1's testbed.
"""
import os
import json
import math
import time
import hashlib
import itertools
import platform
import warnings
import numpy as np
import pandas as pd

import p2_exp as X
from p2_core import SCENARIOS_ALL, C_NODE, N_NODES, P_IDLE, P_MAX, P_SLEEP

SDN = X.SDN
LOG = print

# ====================================================================================================== E15: controls
CONTROLS = {
    "S2b_margin0": dict(SDN, margin=0.0),                       # analytic orchestrator without head-room: the tuned non-ML policy the ML claim has to beat
    "S2b_margin05": dict(SDN, margin=0.05),
    "S4b_oracle_ml": dict(mode="hybrid", mitigation="oracle", detector="none", node_policy="ppo", forecaster="lstm", guard_k=0.0),    # S4 with S3's PPO/LSTM
}


def _mx(mode, mit, g):
    return dict(mode=mode, mitigation=mit, detector="xgb", node_policy="ppo", forecaster="lstm", guard_k=g)


MX_ALL = {(m, t, g): _mx(m, t, g) for m in ("reactive", "hybrid") for t in ("uniform", "layered") for g in (0.0, 2.0)}
# S1 (reactive, uniform, no guard) and S3 (hybrid, layered, guard 2) ARE cells of the matrix with identical configs; they are read from E4a.
MX_FROM_E4A = {("reactive", "uniform", 0.0): "S1_paper1_like", ("hybrid", "layered", 2.0): "S3_sdn_ml"}


def mx_name(m, t, g):
    return f"MX_{m}_{t}_g{int(g)}"


MATRIX = {mx_name(*k): v for k, v in MX_ALL.items() if k not in MX_FROM_E4A}


def cells_E15(P):
    return [X.mk("E15", dict(system=k, scenario=s), dict(v, scenario=s)) for s in SCENARIOS_ALL for k, v in {**CONTROLS, **MATRIX}.items()]


# ====================================================================================================== E16: stronger baselines
BASE_CP = dict(detector="rule", node_policy="analytic", forecaster="ewma", guard_k=0.0)


def baseline_systems():
    out = {}
    for mode in ("reactive", "hybrid"):
        for m in (1.0, 4.0):
            out[f"B_{mode}_rl{m:g}"] = dict(BASE_CP, mode=mode, mitigation="ratelimit", rl_mult=m)
        for k in (1.5, 3.0):
            out[f"B_{mode}_tb{k:g}"] = dict(BASE_CP, mode=mode, mitigation="none", detector="none", tb_k=k)
        out[f"B_{mode}_rl4_tb3"] = dict(BASE_CP, mode=mode, mitigation="ratelimit", rl_mult=4.0, tb_k=3.0)
    return out


BASELINES = baseline_systems()


def cells_E16(P):
    return [X.mk("E16", dict(system=k, scenario=s), dict(v, scenario=s)) for s in SCENARIOS_ALL for k, v in BASELINES.items()]


# ====================================================================================================== E17 / E18: global sensitivity
# (name, low, high, scale).  ASSUMED RANGES = the author's judgement of "plausible but unknown" (about x/÷ 3 to 6 around the notebook's default).
SENS_PARAMS = [
    ("t_install", 0.005, 0.2, "log"), ("rtt", 0.0005, 0.01, "log"), ("t_wake", 0.5, 10.0, "log"),
    ("mu_c", 2000.0, 12000.0, "log"), ("pin_cap", 1000.0, 10000.0, "log"), ("buf_c", 750.0, 6000.0, "log"),
    ("sample_rate", 0.01, 0.2, "log"), ("punt_meter", 600.0, 9600.0, "log"), ("K", 4000.0, 64000.0, "log"),
    ("tau_idle", 2.5, 20.0, "log"), ("poll", 0.5, 10.0, "log"), ("mod_rate", 500.0, 8000.0, "log"),
    ("uniform_f", 0.3, 0.9, "lin"), ("meter_k", 1.1, 3.0, "lin"), ("guard_k", 1.2, 4.0, "lin"), ("margin", 0.0, 0.5, "lin"),
    ("atk_mult", 0.25, 1.5, "log"), ("n_bots", 10.0, 200.0, "log"), ("flash_mult", 1.2, 4.0, "lin"),
    ("cap_mult", 0.6, 1.6, "log"), ("p_idle", 2.5, 10.0, "log"), ("pmax_ratio", 1.5, 6.0, "log"), ("p_sleep", 0.1, 1.5, "log"),
]
NOMINAL = dict(t_install=0.02, rtt=0.002, t_wake=2.0, mu_c=6000.0, pin_cap=4000.0, buf_c=3000.0, sample_rate=0.05, punt_meter=2400.0, K=16000.0, tau_idle=10.0,
               poll=2.0, mod_rate=2000.0, uniform_f=0.7, meter_k=1.5, guard_k=2.0, margin=0.15, atk_mult=1.0, n_bots=50.0, flash_mult=2.0,
               cap_mult=1.0, p_idle=P_IDLE, pmax_ratio=P_MAX / P_IDLE, p_sleep=P_SLEEP)
# constants the learned components never see change (E18).  Everything the ML was TRAINED against is held at its nominal value there.
ML_SAFE = ("uniform_f", "meter_k", "guard_k", "margin", "atk_mult", "n_bots", "flash_mult", "t_install", "mod_rate")
SENS_PRESETS = dict(TEST=dict(N=2, r=1, n_scn=3), QUICK=dict(N=16, r=4, n_scn=8), FULL=dict(N=64, r=10, n_scn=8))
SENS_SCN_TEST = ("normal", "ddos_botnet", "unauth_bruteforce")
SENS_SYS = dict(
    A=dict(S1n=dict(mode="reactive", mitigation="uniform", detector="rule", node_policy="analytic", forecaster="ewma", guard_k=0.0), S2=dict(SDN)),
    B=dict(S1=dict(X.SYSTEMS["S1_paper1_like"]), S2=dict(SDN)),
)
INAPPLICABLE = dict(S1n=("guard_k", "meter_k"), S1=("guard_k", "meter_k", "margin"), S2=("uniform_f",))     # a constant a system does not use is simply ignored
SENS_KEEP = ["edsp", "energy_J", "delay_ms", "goodput", "attack_pass", "ctrl_cpu_p95", "det_delay_s", "ttm_s"]


def sens_params(des):
    return [p for p in SENS_PARAMS if des == "A" or p[0] in ML_SAFE]


def _to_value(u, lo, hi, scale):
    return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))) if scale == "log" else float(lo + u * (hi - lo))


def make_design(des, N, r, seed):
    """Saltelli (A, B, AB_i) rows from a scrambled Sobol' sequence + Morris-style trajectories (4 levels, step 2/3).  Returns a DataFrame; theta columns are
    named after SENS_PARAMS.  'row' is the index j shared by A_j, B_j, AB_i_j (they get the SAME simulation seed: common random numbers)."""
    from scipy.stats import qmc
    prm = sens_params(des)
    d = len(prm)
    sob = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    U = sob.random_base2(int(round(math.log2(N)))) if N > 0 and (N & (N - 1)) == 0 else sob.random(N)
    A, B = U[:, :d], U[:, d:]
    rows = []
    for j in range(N):
        rows.append(("A", j, -1, A[j]))
        rows.append(("B", j, -1, B[j]))
        for i in range(d):
            x = A[j].copy()
            x[i] = B[j, i]
            rows.append(("AB", j, i, x))
    rng = np.random.default_rng(seed + 1)
    levels = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    delta = 2 / 3
    for t in range(r):
        x = rng.choice(levels, size=d)
        rows.append(("MO", t, -1, x.copy()))
        for step, i in enumerate(rng.permutation(d)):
            if x[i] + delta <= 1 + 1e-9 and (rng.random() < 0.5 or x[i] - delta < -1e-9):
                x[i] += delta
            else:
                x[i] -= delta
            rows.append(("MO", t, int(i), x.copy()))
    recs = []
    for pt, (blk, row, var, u) in enumerate(rows):
        rec = dict(pt=pt, block=blk, row=row, var=var)
        for (nm, lo, hi, sc), uu in zip(prm, u):
            rec["u_" + nm] = float(uu)
            rec[nm] = _to_value(float(np.clip(uu, 0, 1)), lo, hi, sc)
        recs.append(rec)
    return pd.DataFrame(recs)


def _design_path(P, des):
    return os.path.join(P["res"], "csv", f"E{17 if des == 'A' else 18}_design.csv")


def get_design(P, des):
    """The design is created ONCE and stored on Drive; a resume always re-reads that file (never re-creates it), so the points cannot change between sessions
    (a new scipy version could otherwise produce another scrambled sequence)."""
    path = _design_path(P, des)
    if os.path.exists(path):
        return pd.read_csv(path)
    cfg = dict(SENS_PRESETS.get(P["mode"], SENS_PRESETS["QUICK"]))
    cfg["N"], cfg["r"] = int(P.get("sens_N", cfg["N"])), int(P.get("sens_r", cfg["r"]))      # optional notebook override, honoured only BEFORE the design file exists
    D = make_design(des, cfg["N"], cfg["r"], seed=20261214 + (0 if des == "A" else 1))
    seeds = list(P["seeds"])
    D["seed"] = [seeds[(int(r_) if b in ("A", "B", "AB") else cfg["N"] + int(r_)) % len(seeds)] for b, r_ in zip(D["block"], D["row"])]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    D.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return D


def design_hash(P, des):
    return hashlib.sha1(open(_design_path(P, des), "rb").read()).hexdigest()[:12] if os.path.exists(_design_path(P, des)) else "none"


def sens_scenarios(P):
    return SENS_SCN_TEST if P["mode"] == "TEST" else tuple(SCENARIOS_ALL)


def theta_cfg(theta, scn, system):
    """Config of one (design point, scenario, system)."""
    skip = INAPPLICABLE.get(system, ())
    cfg = {}
    for k in ("t_install", "rtt", "t_wake", "mu_c", "pin_cap", "buf_c", "sample_rate", "punt_meter", "tau_idle", "poll", "mod_rate", "uniform_f", "meter_k",
              "guard_k", "margin", "n_bots", "flash_mult"):
        if k in theta and k not in skip:
            cfg[k] = float(theta[k])
    if "K" in theta:
        cfg["K"] = int(round(theta["K"]))
    if "n_bots" in theta:
        cfg["n_bots"] = int(round(theta["n_bots"]))
    if "atk_mult" in theta:
        cfg["atk_intensity"] = float(X.STRONG.get(scn, 1.0) * theta["atk_mult"])
    if any(k in theta for k in ("cap_mult", "p_idle", "pmax_ratio", "p_sleep")):
        pi = float(theta.get("p_idle", P_IDLE))
        node = dict(C=C_NODE * float(theta.get("cap_mult", 1.0)), P_sleep=float(theta.get("p_sleep", P_SLEEP)), P_idle=pi, P_max=pi * float(theta.get("pmax_ratio", P_MAX / P_IDLE)))
        cfg["fleet"] = [dict(node) for _ in range(N_NODES)]
    return cfg


def cells_sens(P, des):
    D = get_design(P, des)
    exp = "E17" if des == "A" else "E18"
    names = [p[0] for p in sens_params(des)]
    out = []
    for rec in D.to_dict("records"):
        theta = {k: rec[k] for k in names}
        for s in sens_scenarios(P):
            for sysname, base in SENS_SYS[des].items():
                cfg = dict(base, scenario=s, **theta_cfg(theta, s, sysname))
                c = X.mk(exp, dict(pt=int(rec["pt"]), block=rec["block"], row=int(rec["row"]), var=int(rec["var"]), scenario=s, system=sysname), cfg)
                c["seeds"] = [int(rec["seed"])]
                out.append(c)
    return out


def cells_E17(P):
    return cells_sens(P, "A")


def cells_E18(P):
    return cells_sens(P, "B")


# ====================================================================================================== registration into the runner
def _fp_design(P, des):
    """Fingerprint part of a sensitivity experiment = hash of its stored design.  The design file is created HERE if it does not exist yet, because run_checked
    computes the fingerprint before the cells (a first run would otherwise fingerprint 'no design' and every later resume would raise 'inputs changed')."""
    get_design(P, des)
    return dict(design=design_hash(P, des))


def register():
    X.EXPERIMENTS.update(E15=cells_E15, E16=cells_E16, E17=cells_E17, E18=cells_E18)
    X.POSTHOC.update(["E15", "E16", "E17", "E18"])
    X.FP_EXTRA["E17"] = lambda P: _fp_design(P, "A")
    X.FP_EXTRA["E18"] = lambda P: _fp_design(P, "B")
    X.EXP_OPTS["E17"] = dict(chunk=1500, keep=SENS_KEEP)
    X.EXP_OPTS["E18"] = dict(chunk=1500, keep=SENS_KEEP)


register()


def sens_cost(P):
    """Rough episode counts so the notebook can print the cost before running."""
    n = {}
    for des in ("A", "B"):
        D = get_design(P, des)
        n["E17" if des == "A" else "E18"] = len(D) * len(sens_scenarios(P)) * len(SENS_SYS[des])
    n["E15"] = len(cells_E15(P)) * len(P["seeds"])
    n["E16"] = len(cells_E16(P)) * len(P["seeds"])
    return n


# ====================================================================================================== sensitivity statistics
def sobol_indices(fA, fB, fAB, boot=500, seed=0):
    """fA, fB: (N,)   fAB: (N, d).  First order S1 (Saltelli 2010), total order ST (Jansen 1999).  CIs: bootstrap over the N ROWS (A_j, B_j, AB_i_j move together)."""
    fA, fB, fAB = np.asarray(fA, float), np.asarray(fB, float), np.asarray(fAB, float)
    N, d = fAB.shape

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[ix]
        V = np.var(np.concatenate([a, b]), ddof=1)
        if not np.isfinite(V) or V <= 1e-300:
            return np.full(d, np.nan), np.full(d, np.nan)
        s1 = np.mean(b[:, None] * (ab - a[:, None]), axis=0) / V
        st = 0.5 * np.mean((a[:, None] - ab) ** 2, axis=0) / V
        return s1, st

    s1, st = est(np.arange(N))
    rng = np.random.default_rng(seed)
    S1b, STb = [], []
    for _ in range(boot):
        a, b = est(rng.integers(0, N, N))
        S1b.append(a)
        STb.append(b)
    S1b, STb = np.array(S1b), np.array(STb)
    return dict(S1=s1, ST=st, S1_lo=np.nanpercentile(S1b, 2.5, axis=0), S1_hi=np.nanpercentile(S1b, 97.5, axis=0),
                ST_lo=np.nanpercentile(STb, 2.5, axis=0), ST_hi=np.nanpercentile(STb, 97.5, axis=0))


def _wide(df, design, des):
    """One row per design point: EDSP of S2 and of the comparator for every scenario, ratio R = S2 / comparator."""
    comp = "S1n" if des == "A" else "S1"
    scn = sorted(df["scenario"].unique())
    pv = df.pivot_table(index=["pt", "scenario"], columns="system", values="edsp", aggfunc="mean").reset_index()
    pv = pv.dropna(subset=["S2", comp])
    pv["R"] = pv["S2"] / pv[comp]
    wide = pv.pivot(index="pt", columns="scenario", values="R")
    wide = wide[[s for s in scn if s in wide.columns]]
    return wide, comp


def sens_analyze(df, design, des, boot=500, seed=0):
    """Returns dict(prob, sobol, morris, points). Y = mean over scenarios of log10(R) (negative = S2 better than the comparator)."""
    wide, comp = _wide(df, design, des)
    prm = [p[0] for p in sens_params(des)]
    d = len(prm)
    D = design.set_index("pt")
    wide = wide.loc[wide.index.intersection(D.index)]
    Y = np.log10(wide.clip(lower=1e-12)).mean(axis=1)
    allok = (wide < 1.0).all(axis=1)
    sal = D.loc[wide.index]
    sal_blk = sal["block"].isin(["A", "B", "AB"])
    # ---- probability that S2 beats the comparator, over the Saltelli points; CI by bootstrapping ROWS (blocks of dependent points)
    rows = sal.loc[sal_blk, "row"].astype(int)
    rng = np.random.default_rng(seed)
    uniq = np.unique(rows)
    prob = []
    for s in list(wide.columns) + ["ALL scenarios"]:
        ind = (allok if s == "ALL scenarios" else (wide[s] < 1.0)).loc[sal.index[sal_blk]].astype(float)
        byrow = ind.groupby(rows.values).agg(["sum", "count"])
        p = float(ind.mean())
        bs = []
        for _ in range(boot):
            pick = rng.choice(uniq, len(uniq))
            sm = byrow.loc[pick, "sum"].sum()
            ct = byrow.loc[pick, "count"].sum()
            bs.append(sm / ct)
        prob.append(dict(scenario=s, n_points=int(ind.size), P_S2_better=p, ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                         median_R=float(np.median(wide[s])) if s in wide else float(np.median(10 ** Y)), worst_R=float(wide[s].max()) if s in wide else float(wide.max().max())))
    prob = pd.DataFrame(prob)
    # ---- Sobol'
    sob = pd.DataFrame()
    Ys = Y.loc[sal.index[sal_blk]]
    A = Ys[sal.loc[Ys.index, "block"] == "A"]
    B = Ys[sal.loc[Ys.index, "block"] == "B"]
    ra = sal.loc[A.index, "row"].astype(int).values
    rb = sal.loc[B.index, "row"].astype(int).values
    common = sorted(set(ra) & set(rb))
    if len(common) >= 4:
        fA = pd.Series(A.values, index=ra).loc[common].values
        fB = pd.Series(B.values, index=rb).loc[common].values
        ABm = np.full((len(common), d), np.nan)
        ab = Ys[sal.loc[Ys.index, "block"] == "AB"]
        for idx, v in ab.items():
            j = int(sal.loc[idx, "row"])
            i = int(sal.loc[idx, "var"])
            if j in common:
                ABm[common.index(j), i] = v
        keep = ~np.isnan(ABm).any(axis=1)
        if keep.sum() >= 4:
            si = sobol_indices(fA[keep], fB[keep], ABm[keep], boot=boot, seed=seed)
            sob = pd.DataFrame(dict(param=prm, **{k: v for k, v in si.items()}))
            sob["n_rows"] = int(keep.sum())
    # ---- Morris
    mo = pd.DataFrame()
    mp = D[D["block"] == "MO"]
    if len(mp):
        ee = {i: [] for i in range(d)}
        for t, g in mp.groupby("row"):
            pts = sorted(g.index.tolist())
            for a, b in zip(pts[:-1], pts[1:]):
                i = int(D.loc[b, "var"])
                if a in Y.index and b in Y.index:
                    du = D.loc[b, "u_" + prm[i]] - D.loc[a, "u_" + prm[i]]
                    if abs(du) > 1e-9:
                        ee[i].append((Y.loc[b] - Y.loc[a]) / du)
        mo = pd.DataFrame([dict(param=prm[i], mu=float(np.mean(v)) if v else np.nan, mu_star=float(np.mean(np.abs(v))) if v else np.nan,
                                sigma=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan, n=len(v)) for i, v in ee.items()])
    pts = wide.copy()
    pts["Y_mean_log10R"] = Y
    pts["all_scenarios_better"] = allok
    pts = pts.join(D[["block", "row", "var"]])
    return dict(prob=prob, sobol=sob, morris=mo, points=pts.reset_index(), comparator=comp)


# ====================================================================================================== effect sizes + bootstrap CIs
MIN_N = 3          # fewer paired seeds than this: no interval is reported (TEST mode has 2 seeds; the test suite lowers it to exercise the code)


def effect_paired(x, y, boot=2000, seed=0):
    """x (treatment) and y (reference) are paired by seed.  Negative diff = x is smaller.  Percentile bootstrap over seeds."""
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < MIN_N:
        return dict(n=n)
    d = x - y
    sd = d.std(ddof=1)
    dz = d.mean() / sd if sd > 1e-12 else (0.0 if abs(d.mean()) < 1e-12 else np.sign(d.mean()) * np.inf)
    gz = dz * (1 - 3 / (4 * (n - 1) - 1)) if np.isfinite(dz) else dz            # Hedges' small-sample correction
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (boot, n))
    bd = (x[idx] - y[idx]).mean(axis=1)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        my = y[idx].mean(axis=1)
        br = x[idx].mean(axis=1) / np.where(np.abs(my) > 1e-300, my, np.nan)
        lr = np.log10(np.maximum(x, 1e-300) / np.maximum(y, 1e-300))
        blr = lr[idx].mean(axis=1)
        _rl = float(np.nanpercentile(br, 2.5)) if np.isfinite(br).any() else np.nan
        _rh = float(np.nanpercentile(br, 97.5)) if np.isfinite(br).any() else np.nan
    try:
        pw = float(stats.wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except Exception:                                                              # noqa: BLE001
        pw = np.nan
    return dict(n=n, mean_x=float(x.mean()), mean_y=float(y.mean()), diff=float(d.mean()), diff_lo=float(np.percentile(bd, 2.5)), diff_hi=float(np.percentile(bd, 97.5)),
                ratio=float(x.mean() / y.mean()) if y.mean() != 0 else np.nan, ratio_lo=_rl, ratio_hi=_rh,
                gm_ratio=float(10 ** lr.mean()), gm_lo=float(10 ** np.percentile(blr, 2.5)), gm_hi=float(10 ** np.percentile(blr, 97.5)),
                g_z=float(gz), p_superiority=float(((x < y).sum() + 0.5 * (x == y).sum()) / n), p_wilcoxon_descriptive=pw)


def _col(df, sel, metric):
    """Seed-indexed vector of `metric` for rows matching sel (a dict col -> value)."""
    m = np.ones(len(df), bool)
    for k, v in sel.items():
        m &= (df[k] == v).to_numpy()
    return df[m].groupby("seed")[metric].mean()


def contrast(dfa, sela, dfb, selb, metric, boot=2000, seed=0):
    a, b = _col(dfa, sela, metric), _col(dfb, selb, metric)
    idx = a.index.intersection(b.index)
    return effect_paired(a.loc[idx].to_numpy(), b.loc[idx].to_numpy(), boot=boot, seed=seed)


def _sys_df(out, sys_name):
    """Where a named system lives: E4a (S0..S4), E15 (controls / matrix), E16 (baselines)."""
    for exp in ("E4a", "E15", "E16"):
        d = X._load(out, exp)
        if d is not None and (d["system"] == sys_name).any():
            return d
    return None


def effects_table(out, P, boot=2000):
    """All headline contrasts with effect sizes and bootstrap CIs.  Convention: x = FIRST system, y = SECOND (reference); ratio < 1 means the first is smaller."""
    scns = [s for s in SCENARIOS_ALL]
    spec = [
        ("C1 headline", "S2_sdn_nonml", "S1_paper1_like", ("edsp", "energy_J", "goodput", "attack_pass")),
        ("C2 ML gain (original)", "S3_sdn_ml", "S2_sdn_nonml", ("edsp", "energy_J")),
        ("C3 ML gain vs tuned analytic m=0", "S3_sdn_ml", "S2b_margin0", ("edsp", "energy_J")),
        ("C3b ML gain vs tuned analytic m=0.05", "S3_sdn_ml", "S2b_margin05", ("edsp", "energy_J")),
        ("C4 S4 as bound of S3", "S3_sdn_ml", "S4_oracle_bound", ("edsp",)),
        ("C4b true bound S4b of S3", "S3_sdn_ml", "S4b_oracle_ml", ("edsp",)),
        ("C4c S4b vs S4 (same mitigation, other orchestration)", "S4b_oracle_ml", "S4_oracle_bound", ("edsp", "energy_J")),
    ]
    for b in BASELINES:
        spec.append((f"C5 S2 vs baseline {b}", "S2_sdn_nonml", b, ("edsp", "goodput", "attack_pass")))
    rows = []
    for cid, a, b, metrics in spec:
        da, db = _sys_df(out, a), _sys_df(out, b)
        if da is None or db is None:
            continue
        for s in scns:
            for m in metrics:
                if m not in da or m not in db:
                    continue
                e = contrast(da, dict(system=a, scenario=s), db, dict(system=b, scenario=s), m, boot=boot)
                if e.get("n", 0) >= MIN_N:
                    rows.append(dict(contrast=cid, first=a, second=b, scenario=s, metric=m, **e))
    return pd.DataFrame(rows)


def best_baseline(out, P, boot=2000):
    """Per scenario: the baseline with the LOWEST mean EDSP among E16's systems and E2's {uniform, meter, acl, layered} (same non-ML control plane; the choice is made on
    the SAME seeds that are then used to compare -> OPTIMISTIC for the baseline, i.e. conservative for the claim), compared with S2."""
    e4, e16, e2 = X._load(out, "E4a"), X._load(out, "E16"), X._load(out, "E2")
    if e4 is None:
        return pd.DataFrame()
    rows = []
    for s in SCENARIOS_ALL:
        cand = {}
        if e16 is not None:
            for b in BASELINES:
                g = e16[(e16.system == b) & (e16.scenario == s)]
                if len(g):
                    cand[b] = g.groupby("seed")["edsp"].mean()
        if e2 is not None:
            for mode in ("reactive", "hybrid"):
                for mit in ("uniform", "meter", "acl", "layered"):
                    g = e2[(e2["mode"] == mode) & (e2.scenario == s) & (e2.mitigation == mit)]
                    if len(g):
                        cand[f"E2_{mode}_{mit}"] = g.groupby("seed")["edsp"].mean()
        if not cand:
            continue
        best = min(cand, key=lambda k: float(cand[k].mean()))
        a = e4[(e4.system == "S2_sdn_nonml") & (e4.scenario == s)].groupby("seed")["edsp"].mean()
        idx = a.index.intersection(cand[best].index)
        e = effect_paired(a.loc[idx].to_numpy(), cand[best].loc[idx].to_numpy(), boot=boot)
        if e.get("n", 0) < MIN_N:
            continue
        rows.append(dict(scenario=s, best_baseline=best, n_candidates=len(cand), mean_edsp_S2=e.get("mean_x"), mean_edsp_best_baseline=e.get("mean_y"), **{k: v for k, v in e.items() if k not in ("mean_x", "mean_y")}))
    return pd.DataFrame(rows)


def factorial_effects(out, P, boot=2000):
    """2 x 2 x 2 {mode} x {mitigation} x {guard} with the ML stack, on log10 EDSP, per scenario: main effects and the mode x mitigation interaction as paired
    seed-level contrasts (bootstrap CIs).  S1 and S3 come from E4a."""
    e4, e15 = X._load(out, "E4a"), X._load(out, "E15")
    if e4 is None or e15 is None:
        return pd.DataFrame()
    rows = []
    for s in SCENARIOS_ALL:
        cell = {}
        for (m, t, g), cfg in MX_ALL.items():
            if (m, t, g) in MX_FROM_E4A:
                d, nm = e4, MX_FROM_E4A[(m, t, g)]
            else:
                d, nm = e15, mx_name(m, t, g)
            v = d[(d.system == nm) & (d.scenario == s)].groupby("seed")["edsp"].mean()
            cell[(m, t, g)] = np.log10(np.maximum(v, 1e-12))
        if any(len(v) == 0 for v in cell.values()):
            continue
        idx = list(cell.values())[0].index
        for v in cell.values():
            idx = idx.intersection(v.index)
        L = {k: v.loc[idx].to_numpy() for k, v in cell.items()}

        def mean_of(sel):
            ks = [k for k in L if sel(k)]
            return np.mean([L[k] for k in ks], axis=0)

        eff = {
            "mode (hybrid - reactive)": mean_of(lambda k: k[0] == "hybrid") - mean_of(lambda k: k[0] == "reactive"),
            "mitigation (layered - uniform)": mean_of(lambda k: k[1] == "layered") - mean_of(lambda k: k[1] == "uniform"),
            "guard (on - off)": mean_of(lambda k: k[2] == 2.0) - mean_of(lambda k: k[2] == 0.0),
            "mode x mitigation interaction": (mean_of(lambda k: k[0] == "hybrid" and k[1] == "layered") - mean_of(lambda k: k[0] == "hybrid" and k[1] == "uniform"))
                                              - (mean_of(lambda k: k[0] == "reactive" and k[1] == "layered") - mean_of(lambda k: k[0] == "reactive" and k[1] == "uniform")),
        }
        for nm, v in eff.items():
            e = effect_paired(v, np.zeros_like(v), boot=boot)
            rows.append(dict(scenario=s, effect=nm, n=e.get("n"), mean_log10_edsp=e.get("diff"), lo=e.get("diff_lo"), hi=e.get("diff_hi"),
                             factor_on_edsp=10 ** e["diff"] if "diff" in e else np.nan, g_z=e.get("g_z")))
    return pd.DataFrame(rows)


# ====================================================================================================== decision rules (single source of truth: the plan file prints them, the code applies them)
RULES = dict(
    n_scen_majority=6,        # "in at least 6 of the 8 scenarios"
    prob_robust=0.95,         # a scenario is robust if P(S2 better) >= 0.95 ...
    prob_robust_lo=0.90,      # ... and the lower end of its bootstrap CI >= 0.90
    prob_fragile=0.75,        # any scenario below this = FRAGILE
)
POST_HYPOTHESES = [
    ("PH1", "The ML orchestration gain of S3 survives against a TUNED non-ML policy (S2b, analytic margin 0): geometric-mean EDSP ratio S3/S2b, 95% bootstrap CI below 1 in >= 6 of 8 scenarios."),
    ("PH2", "S4 (oracle mitigation + analytic orchestration) is NOT an upper bound of S3 (S3 significantly better than S4 in >= 1 scenario), while S4b (oracle + PPO/LSTM) is (S3 significantly better than S4b in 0 scenarios)."),
    ("PH3a", "Hybrid rule installation lowers EDSP in the 2x2x2 ML-stack matrix (main effect CI below 0 in >= 6 of 8 scenarios)."),
    ("PH3b", "Layered mitigation lowers EDSP in the matrix (main effect CI below 0 in >= 6 of 8 scenarios)."),
    ("PH3c", "The standing guard meter lowers EDSP in the matrix (main effect CI below 0 in >= 6 of 8 scenarios)."),
    ("PH4", "S2 beats the strengthened baselines: against the BEST (lowest mean EDSP, chosen on the same seeds = optimistic for the baseline) of the E16 + E2 baselines, "
            "S2/best has its CI below 1 in >= 6 of 8 scenarios."),
    ("PH5A", "Architecture twin (S2 vs S1n, every assumed constant varied jointly): P(S2 EDSP < S1n EDSP) >= 0.95 with CI lower end >= 0.90 in every scenario (FRAGILE if any scenario < 0.75)."),
    ("PH5B", "ML systems (S2 vs S1 as trained at nominal constants, ML-safe constants varied): same rule as PH5A."),
]


def _count(df, cond):
    return int(cond(df).sum()) if len(df) else 0


def posthoc_verdicts(out, P, boot=2000, eff=None, best=None, fac=None, sensA=None, sensB=None):
    """Mechanical verdicts of PH1-PH5B. Returns a DataFrame (id, statement, evidence, verdict)."""
    k = RULES["n_scen_majority"]
    rows = []
    eff = effects_table(out, P, boot) if eff is None else eff

    def sub(cid, metric):
        return eff[(eff.contrast == cid) & (eff.metric == metric)] if len(eff) else eff

    # PH1
    d = sub("C3 ML gain vs tuned analytic m=0", "edsp")
    if len(d):
        nb, nw = _count(d, lambda x: x.gm_hi < 1), _count(d, lambda x: x.gm_lo > 1)
        v = "ML GAIN SURVIVES" if nb >= k else ("ML GAIN DOES NOT SURVIVE" if nb <= len(d) - k else "MIXED")
        ev = f"S3 better in {nb}/{len(d)} scenarios, worse in {nw}/{len(d)}; median GM ratio {d.gm_ratio.median():.3f}"
    else:
        v, ev = "NOT RUN (E15 missing)", ""
    rows.append(("PH1", ev, v))
    # PH2
    d4, d4b = sub("C4 S4 as bound of S3", "edsp"), sub("C4b true bound S4b of S3", "edsp")
    if len(d4) and len(d4b):
        a, b = _count(d4, lambda x: x.gm_hi < 1), _count(d4b, lambda x: x.gm_hi < 1)
        if a >= 1 and b == 0:
            v = "S4 WAS NOT A BOUND; S4b IS"
        elif a >= 1 and b >= 1:
            v = "NEITHER S4 NOR S4b IS A BOUND OF S3"
        elif a == 0 and b == 0:
            v = "S4 IS A BOUND (S3 never beats it); S4b too"
        else:
            v = "S4 IS A BOUND BUT S4b IS NOT (unexpected)"
        ev = f"S3 significantly better than S4 in {a}/{len(d4)} scenarios, than S4b in {b}/{len(d4b)}"
    else:
        v, ev = "NOT RUN (E15 missing)", ""
    rows.append(("PH2", ev, v))
    # PH3
    fac = factorial_effects(out, P, boot) if fac is None else fac
    for hid, nm in (("PH3a", "mode (hybrid - reactive)"), ("PH3b", "mitigation (layered - uniform)"), ("PH3c", "guard (on - off)")):
        f = fac[fac.effect == nm] if len(fac) else fac
        if len(f):
            nb, nh = _count(f, lambda x: x.hi < 0), _count(f, lambda x: x.lo > 0)
            v = "SUPPORTED" if nb >= k else ("OPPOSITE" if nh >= k else "NOT SUPPORTED (mixed / no clear effect)")
            ev = f"CI below 0 in {nb}/{len(f)}, above 0 in {nh}/{len(f)}; median factor on EDSP {f.factor_on_edsp.median():.3f}"
        else:
            v, ev = "NOT RUN (E15 missing)", ""
        rows.append((hid, ev, v))
    # PH4
    best = best_baseline(out, P, boot) if best is None else best
    if len(best):
        nb, nw = _count(best, lambda x: x.gm_hi < 1), _count(best, lambda x: x.gm_lo > 1)
        v = "SUPPORTED" if nb >= k else "NOT SUPPORTED (S2 loses to, or cannot be separated from, a strengthened baseline)"
        ev = f"S2 better than the best baseline in {nb}/{len(best)} scenarios, worse in {nw}/{len(best)}; baselines that win at least once: " + (", ".join(sorted(set(best[best.gm_lo > 1].best_baseline))) or "none")
    else:
        v, ev = "NOT RUN (E16 missing)", ""
    rows.append(("PH4", ev, v))
    # PH5
    for hid, res, nm in (("PH5A", sensA, "A"), ("PH5B", sensB, "B")):
        if res is None:
            des = get_design(P, nm) if os.path.exists(_design_path(P, nm)) else None
            dfp = X._load(out, "E17" if nm == "A" else "E18")
            res = sens_analyze(dfp, des, nm, boot=min(boot, 500)) if (dfp is not None and des is not None and len(dfp)) else None
        if res is None:
            rows.append((hid, "", f"NOT RUN (E{17 if nm == 'A' else 18} missing)"))
            continue
        pr = res["prob"][res["prob"].scenario != "ALL scenarios"]
        ok = ((pr.P_S2_better >= RULES["prob_robust"]) & (pr.ci_lo >= RULES["prob_robust_lo"])).all()
        frag = (pr.P_S2_better < RULES["prob_fragile"]).any()
        v = "ROBUST" if ok else ("FRAGILE" if frag else "MOSTLY ROBUST (some scenarios below the 0.95 bar)")
        al = res["prob"][res["prob"].scenario == "ALL scenarios"]
        ev = f"min P over scenarios {pr.P_S2_better.min():.3f} (CI lo {pr.ci_lo.min():.3f}); P(all scenarios) {float(al.P_S2_better.iloc[0]):.3f}; comparator {res['comparator']}"
        rows.append((hid, ev, v))
    txt = dict(POST_HYPOTHESES)
    return pd.DataFrame([dict(id=i, statement=txt.get(i, ""), evidence=e, verdict=v) for i, e, v in rows])


# ====================================================================================================== LaTeX
def tex(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def num(x, sig=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e4 or a < 1e-3:
        m, e = f"{x:.{sig - 1}e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{x:.{sig}g}"


def ci(lo, hi, sig=3):
    return f"[{num(lo, sig)}, {num(hi, sig)}]"


def latex_table(rows, header, caption, label, align=None, note=None):
    align = align or "l" + "r" * (len(header) - 1)
    L = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", r"\toprule",
         " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        L.append(" & ".join(r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if note:
        L += [r"\par\vspace{3pt}", f"\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    L.append(r"\end{table}")
    return "\n".join(L) + "\n"


SCN_SHORT = {"normal": "normal", "flash_crowd": "flash crowd", "ddos_spoofed": "DDoS spoofed", "ddos_botnet": "DDoS botnet", "ddos_pulsing": "DDoS pulsing",
             "ddos_randport": "DDoS rand-port", "unauth_bruteforce": "brute force", "unauth_scan": "scan"}
POSTHOC_NOTE = ("Post-hoc analysis: designed after the pre-registered FULL run had been read (see P2\\_POSTHOC\\_PLAN). Intervals are percentile bootstrap over the simulation seeds "
                "and quantify Monte-Carlo noise of this model, not model error; ratio $<1$ means the first system is smaller (better for EDSP).")


def make_latex(out, P, eff, best, fac, sensA, sensB, verd):
    ldir = os.path.join(out, "latex")
    os.makedirs(ldir, exist_ok=True)
    files = {}

    def put(name, text):
        p = os.path.join(ldir, name)
        open(p, "w", encoding="utf-8").write(text)
        files[name] = p

    def ratio_rows(cid, metric="edsp"):
        d = eff[(eff.contrast == cid) & (eff.metric == metric)] if len(eff) else eff
        return [[tex(SCN_SHORT.get(r.scenario, r.scenario)), num(r.mean_x), num(r.mean_y), num(r.gm_ratio), ci(r.gm_lo, r.gm_hi), num(r.g_z), num(r.p_superiority, 2)] for r in d.itertuples()]

    hdr = ["Scenario", "mean first", "mean second", "GM ratio", "95\\% CI", "$g_z$", "P(first$<$second)"]
    for name, cid, cap, lab in (
            ("table_headline.tex", "C1 headline", "EDSP of S2 (SDN-native, non-ML) versus S1 (Paper-1-like reconstruction), per scenario.", "tab:headline"),
            ("table_ml_gain.tex", "C3 ML gain vs tuned analytic m=0", "ML stack S3 versus a tuned non-ML orchestrator (S2b, margin 0).", "tab:mlgain"),
            ("table_bound.tex", "C4b true bound S4b of S3", "S3 versus the oracle with S3's own orchestration (S4b), the actual upper bound of S3.", "tab:bound")):
        rr = ratio_rows(cid)
        if rr:
            put(name, latex_table(rr, hdr, cap, lab, align="lrrrcrr", note=POSTHOC_NOTE if cid != "C1 headline" else None))
    if len(best):
        rr = [[tex(SCN_SHORT.get(r.scenario, r.scenario)), tex(r.best_baseline), num(r.mean_edsp_S2), num(r.mean_edsp_best_baseline), num(r.gm_ratio), ci(r.gm_lo, r.gm_hi), num(r.p_superiority, 2)] for r in best.itertuples()]
        put("table_baselines.tex", latex_table(rr, ["Scenario", "best baseline", "EDSP S2", "EDSP baseline", "GM ratio", "95\\% CI", "P(S2$<$base)"],
                                              "S2 versus the strongest of the strengthened baselines in each scenario (chosen on the same seeds: optimistic for the baseline).", "tab:baselines", align="llrrrcr", note=POSTHOC_NOTE))
    if len(fac):
        rr = [[tex(SCN_SHORT.get(r.scenario, r.scenario)), tex(r.effect), num(r.mean_log10_edsp), ci(r.lo, r.hi), num(r.factor_on_edsp)] for r in fac.itertuples()]
        put("table_factorial.tex", latex_table(rr, ["Scenario", "effect", "$\\Delta\\log_{10}$EDSP", "95\\% CI", "factor on EDSP"], "Main effects in the $2\\times2\\times2$ ML-stack matrix.", "tab:factorial", align="llrcr", note=POSTHOC_NOTE))
    for nm, res, lab in (("A", sensA, "tab:sensA"), ("B", sensB, "tab:sensB")):
        if res is not None and len(res["prob"]):
            pr = res["prob"]
            rr = [[tex(SCN_SHORT.get(r.scenario, r.scenario)), num(r.P_S2_better, 3), ci(r.ci_lo, r.ci_hi), num(r.median_R), num(r.worst_R)] for r in pr.itertuples()]
            put(f"table_sens{nm}.tex", latex_table(rr, ["Scenario", "$P(\\mathrm{S2}<\\mathrm{" + res["comparator"] + "})$", "95\\% CI", "median ratio", "worst ratio"],
                                                   f"Global sensitivity ({'every assumed constant varied jointly' if nm == 'A' else 'constants the learned components do not see'}): probability that S2 has the lower EDSP, S2/{tex(res['comparator'])}.",
                                                   lab, align="lcccc", note="Probabilities are over the assumed ranges of the constants (author's judgement, not data); CI = bootstrap over Saltelli rows."))
        if res is not None and len(res["sobol"]):
            sb = res["sobol"].sort_values("ST", ascending=False).head(8)
            rr = [[tex(r.param), num(r.S1, 2), ci(r.S1_lo, r.S1_hi, 2), num(r.ST, 2), ci(r.ST_lo, r.ST_hi, 2)] for r in sb.itertuples()]
            put(f"table_sobol{nm}.tex", latex_table(rr, ["constant", "$S_1$", "95\\% CI", "$S_T$", "95\\% CI"], f"Sobol' indices of the mean log ratio (design {nm}); eight largest total-order indices.", f"tab:sobol{nm}", align="lrcrc"))
    if len(verd):
        rr = [[tex(r.id), tex(r.statement[:110] + ("..." if len(r.statement) > 110 else "")), tex(r.verdict)] for r in verd.itertuples()]
        put("table_posthoc_verdicts.tex", latex_table(rr, ["id", "statement (abridged)", "verdict"], "Mechanical verdicts of the post-hoc programme.", "tab:posthoc", align="llp{4.2cm}"))
    put("all_tables.tex", "% needs \\usepackage{booktabs}\n" + "".join(f"\\input{{{n[:-4]}}}\n" for n in files))
    return files


# ====================================================================================================== figures
def make_post_figures(out, P, eff, best, sensA, sensB, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    fd = os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    ok = X.OKABE
    # ---- F1: S2 relative to each system, per scenario (ratio of means, bootstrap CI)
    e4 = X._load(out, "E4a")
    if e4 is not None:
        sys_order = [("S0_static_reactive", "S0 static reactive"), ("S1_paper1_like", "S1 Paper-1-like"), ("S3_sdn_ml", "S3 SDN + ML"), ("S4_oracle_bound", "S4 oracle (mitigation only)")]
        extra = [("S2b_margin0", "S2b analytic m=0"), ("S4b_oracle_ml", "S4b oracle + PPO/LSTM")]
        rows = []
        for a, lab in sys_order + extra:
            da = _sys_df(out, a)
            if da is None:
                continue
            for s in SCENARIOS_ALL:
                e = contrast(da, dict(system=a, scenario=s), e4, dict(system="S2_sdn_nonml", scenario=s), "edsp", boot=1000)
                if e.get("n", 0) >= MIN_N:
                    rows.append((lab, s, e["ratio"], e["ratio_lo"], e["ratio_hi"]))
        if rows:
            D = pd.DataFrame(rows, columns=["system", "scenario", "r", "lo", "hi"])
            labs = list(dict.fromkeys(D.system))
            fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharey=True)
            for ax, s in zip(axes.ravel(), SCENARIOS_ALL):
                g = D[D.scenario == s].set_index("system")
                for i, lab in enumerate(labs):
                    if lab in g.index:
                        r = g.loc[lab]
                        ax.errorbar(r.r, i, xerr=[[max(r.r - r.lo, 0)], [max(r.hi - r.r, 0)]], fmt="o", color=ok[i % len(ok)], capsize=2)
                ax.axvline(1.0, color="k", lw=0.8, ls="--")
                ax.set_xscale("log")
                ax.set_yticks(range(len(labs)))
                ax.set_yticklabels(labs, fontsize=8)
                ax.set_title(SCN_SHORT.get(s, s), fontsize=9)
                ax.invert_yaxis()
            fig.suptitle("EDSP of each system relative to S2 (ratio of means, 95% bootstrap CI over seeds; >1 = S2 is better)  -- controls are POST-HOC", fontsize=10)
            fig.supxlabel("EDSP(system) / EDSP(S2)   (log scale)")
            fig.tight_layout()
            p = os.path.join(fd, "POST_F1_controls.png")
            fig.savefig(p, dpi=130)
            plt.close(fig)
            figs.append(p)
    # ---- F2: sensitivity
    pan = [(n, r) for n, r in (("A", sensA), ("B", sensB)) if r is not None and len(r["prob"])]
    if pan:
        fig, axes = plt.subplots(len(pan), 2, figsize=(11.5, 3.9 * len(pan)), squeeze=False)
        for row, (nm, r) in enumerate(pan):
            pr = r["prob"]
            ax = axes[row, 0]
            y = np.arange(len(pr))
            ax.errorbar(pr.P_S2_better, y, xerr=[(pr.P_S2_better - pr.ci_lo).clip(lower=0), (pr.ci_hi - pr.P_S2_better).clip(lower=0)], fmt="o", color=ok[0], capsize=2)
            ax.axvline(RULES["prob_robust"], color="k", ls="--", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels([SCN_SHORT.get(s, s) for s in pr.scenario], fontsize=8)
            ax.set_xlim(min(0.5, float(pr.ci_lo.min()) - 0.02), 1.01)
            ax.invert_yaxis()
            ax.set_xlabel(f"P(S2 EDSP < {r['comparator']} EDSP)")
            ax.set_title(f"design {nm}: {'all assumed constants' if nm == 'A' else 'ML-safe constants only'}", fontsize=9)
            ax = axes[row, 1]
            if len(r["sobol"]):
                sb = r["sobol"].sort_values("ST", ascending=True).tail(10)
                ax.barh(sb.param, sb.ST, color=ok[1], label="total order $S_T$")
                ax.barh(sb.param, sb.S1.clip(lower=0), color=ok[0], label="first order $S_1$")
                ax.legend(fontsize=8, loc="lower right")
                ax.set_xlabel("Sobol' index (mean log10 ratio)")
                ax.set_title(f"design {nm}: which constant matters", fontsize=9)
            elif len(r["morris"]):
                mo = r["morris"].sort_values("mu_star", ascending=True).tail(10)
                ax.barh(mo.param, mo.mu_star, color=ok[2])
                ax.set_xlabel("Morris mu*")
                ax.set_title(f"design {nm}: Morris screening (few rows)", fontsize=9)
            else:
                ax.axis("off")
        fig.suptitle("Global sensitivity to the ASSUMED constants (ranges = author's judgement) -- POST-HOC", fontsize=10)
        fig.tight_layout()
        p = os.path.join(fd, "POST_F2_sensitivity.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        figs.append(p)
    return figs


# ====================================================================================================== the stage called by the notebook
def analyze_posthoc(out, P, boot=None, log=print):
    boot = boot or {"TEST": 200, "QUICK": 1000}.get(P["mode"], 2000)
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    eff = effects_table(out, P, boot)
    best = best_baseline(out, P, boot)
    fac = factorial_effects(out, P, boot)
    sens = {}
    for des in ("A", "B"):
        dfp = X._load(out, "E17" if des == "A" else "E18")
        if dfp is not None and len(dfp) and os.path.exists(_design_path(P, des)):
            sens[des] = sens_analyze(dfp, get_design(P, des), des, boot=min(boot, 500))
    verd = posthoc_verdicts(out, P, boot, eff=eff, best=best, fac=fac, sensA=sens.get("A"), sensB=sens.get("B"))
    for nm, t in (("POST_effects", eff), ("POST_best_baseline", best), ("POST_factorial", fac), ("POST_VERDICTS", verd)):
        if len(t):
            t.to_csv(os.path.join(tdir, nm + ".csv"), index=False)
    for des, r in sens.items():
        for k_ in ("prob", "sobol", "morris", "points"):
            if len(r[k_]):
                r[k_].to_csv(os.path.join(tdir, f"POST_sens{des}_{k_}.csv"), index=False)
    files = make_latex(out, P, eff, best, fac, sens.get("A"), sens.get("B"), verd)
    figs = make_post_figures(out, P, eff, best, sens.get("A"), sens.get("B"), log=log)
    log(f"[post-hoc] effects: {len(eff)} rows | baselines {len(best)} | factorial {len(fac)} | sensitivity designs {sorted(sens)} | LaTeX files {len(files)} | figures {len(figs)}")
    return dict(eff=eff, best=best, fac=fac, sens=sens, verdicts=verd, latex=files, figures=figs)


# ====================================================================================================== the plan file (written ONCE, before E15-E18 run) and the stage runner
def _sha_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "missing"


def plan_text(P, mode, prereg_sha, existing):
    here = os.path.dirname(os.path.abspath(__file__))
    L = []
    A = L.append
    A(f"PAPER 2 -- POST-HOC ANALYSIS PLAN (v5)    mode={mode}")
    A("=" * 100)
    A("STATUS: POST-HOC / EXPLORATORY.  The pre-registered programme (E1-E14, hypotheses H1-H15 in P2_PREREG_v2_<MODE>.md) was run and READ before anything in this")
    A("file was designed.  Nothing below is pre-registered in the strict sense.  What this file does is fix, BEFORE E15-E18 produce a single row: the systems, the parameter")
    A("ranges, the seeds, the decision rules and the exact code (SHA-256).  The verdicts are then produced by code (posthoc_verdicts) and cannot be adjusted by hand.")
    A("Whatever the verdicts are -- including 'ML GAIN DOES NOT SURVIVE' or 'NOT SUPPORTED' -- they are reported as they come out.")
    A("")
    A("Why these analyses (what a sceptical reviewer would ask of the FULL results):")
    A("  PH1/PH2  Is the ML gain real, or only the gain over an analytic policy left with a 15 % safety margin?  Is S4 really an upper bound of S3 (it keeps the analytic orchestration)?")
    A("  PH3      Which component of the SDN-native design (mode, mitigation, guard) carries the gain, in the same ML stack?")
    A("  PH4      Is S2 better than a per-source rate limiter / a token bucket, or only better than uniform dropping?")
    A("  PH5      Does 'S2 beats S1' depend on the ASSUMED constants (install latency, capacities, power numbers ...)?  A grid of x0.1/x10 on one constant at a time cannot say; "
      "a joint distribution over plausible ranges can.")
    A("")
    A("STATE OF THE DISK WHEN THIS PLAN WAS WRITTEN")
    for k in sorted(existing):
        A(f"  {k}: {existing[k]}")
    if any(k.startswith(("E15", "E16", "E17", "E18")) and "rows" in existing[k] for k in existing):
        A("  WARNING: a result file of E15-E18 already existed when this plan was written; those analyses are NOT planned-before-data, report them as exploratory.")
    else:
        A("  No E15-E18 result file existed (checked on disk): the plan precedes these results.  E1-E14 results DID exist (listed above).")
    A("")
    A("CODE FIXED BY THIS PLAN (SHA-256)")
    for fn in ("p2_post.py", "p2_engine.py", "p2_exp.py"):
        A(f"  {fn}: {_sha_file(os.path.join(here, fn))}")
    A(f"  main pre-registration file: {prereg_sha}")
    A("")
    A(f"SEEDS: {list(P['seeds'])}   T = {P['T']} s   (the same seeds as E1-E14; E17/E18 use ONE seed per design row, common across the two systems compared)")
    A("")
    A("E15  CONTROLS (same 8 scenarios, all seeds)")
    for k, v in {**CONTROLS, **MATRIX}.items():
        A(f"  {k}: {json.dumps(v, sort_keys=True)}")
    A("  S1 and S3 are cells of the 2 x 2 x 2 matrix {reactive,hybrid} x {uniform,layered} x {guard 0, 2} (ML stack XGBoost + PPO + LSTM); they are READ from E4a, not recomputed.")
    A("")
    A("E16  STRONGER BASELINES (non-ML control plane of S2: rule detector, analytic orchestration, EWMA)")
    for k, v in BASELINES.items():
        A(f"  {k}: {json.dumps(v, sort_keys=True)}")
    A("  ratelimit = per-source limiter at rl_mult x the per-device share of the live-flow load (blind to spoofed sources by construction); tb_k = standing per-class token bucket "
      "at tb_k x the live-service rate with 1 s depth.  Both are implemented in p2_engine.py; with the options off, the engine reproduces the old results bit-for-bit (tests/test_regression.py).")
    A("")
    cfgp = dict(SENS_PRESETS.get(P["mode"], SENS_PRESETS["QUICK"]))
    cfgp["N"], cfgp["r"] = int(P.get("sens_N", cfgp["N"])), int(P.get("sens_r", cfgp["r"]))
    A(f"E17 / E18  GLOBAL SENSITIVITY   design: Saltelli (A, B, AB_i; N={cfgp['N']}) from a scrambled Sobol' sequence + Morris trajectories (r={cfgp['r']}, 4 levels), scenarios: "
      f"{', '.join(sens_scenarios(P))}")
    A("  E17 'architecture twin': S1n (reactive, uniform drop, rule detector, analytic orchestration, EWMA, no guard) vs S2, ALL constants below varied jointly.")
    A("  E18 'ML systems': S1 (XGBoost + PPO + LSTM trained ONCE at the nominal constants) vs S2, only the constants marked ML-safe are varied; everything the learned components were "
      "trained against is held at nominal (otherwise the experiment would measure the retraining gap, not the architecture).")
    A("  Y = mean over scenarios of log10(EDSP_S2 / EDSP_comparator);  P(S2 better) = share of design points with ratio < 1 (per scenario, and in ALL scenarios at once), "
      "CI = bootstrap over Saltelli rows.")
    A("  THE RANGES BELOW ARE THE AUTHOR'S JUDGEMENT ('plausible but unknown'), NOT DATA.  A different reader may choose other ranges; the conclusion is conditional on these.")
    A("  name | low | high | scale | nominal | ML-safe (varied in E18)")
    for n, lo, hi, sc in SENS_PARAMS:
        A(f"  {n} | {lo:g} | {hi:g} | {sc} | {NOMINAL[n]:g} | {'yes' if n in ML_SAFE else 'no'}")
    A("")
    A("DECISION RULES (applied by posthoc_verdicts; seed-level paired contrasts, percentile bootstrap 95 % CIs; the Wilcoxon p-values in the tables are descriptive only)")
    A(f"  'majority of scenarios' = at least {RULES['n_scen_majority']} of 8.   Robust scenario: P(S2 better) >= {RULES['prob_robust']} and the lower CI end >= {RULES['prob_robust_lo']}.   "
      f"FRAGILE: any scenario with P < {RULES['prob_fragile']}.")
    for i, t in POST_HYPOTHESES:
        A(f"  {i}: {t}")
    A("")
    A("WHAT THIS PLAN CANNOT DO")
    A("  * Seeds of a simulator are not a sample of a population.  A bootstrap CI over seeds quantifies the Monte-Carlo noise of THIS model, not the distance to a real testbed.")
    A("  * 'S1' is a RECONSTRUCTION of the Paper-1 pipeline (uniform dropping, XGBoost, PPO, LSTM) inside this simulator, not Paper 1's testbed.")
    A("  * The Mininet / Open vSwitch validation (p2_mininet.py) is a separate, qualitative check of the control-plane mechanisms; it does not validate absolute numbers.")
    A("  * No hypothesis, rule, range, seed or threshold above may be changed after E15-E18 have produced rows; if something must change, write a NEW dated plan and say so.")
    return "\n".join(L) + "\n"


def write_posthoc_plan(P, root, mode, log=print):
    """Written once.  Returns (path, sha256)."""
    path = os.path.join(root, f"P2_POSTHOC_PLAN_{mode}.md")
    if os.path.exists(path):
        txt = open(path, encoding="utf-8").read()
        log(f"[post-hoc plan] exists: {path}  (not rewritten)")
    else:
        import datetime
        out = P["res"]
        ex = {}
        for k in ["E1", "E2", "E2b", "E3", "E4a", "E4b", "E5_cross_dataset", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14_habco", "E15", "E16", "E17", "E18"]:
            p = os.path.join(out, "csv", k + ".csv")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    nrow = max(sum(1 for _ in f) - 1, 0)
                ex[k + ".csv"] = f"present, rows={nrow}, modified {datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M:%S')}"
        for k in ("E17_design.csv", "E18_design.csv"):
            if os.path.exists(os.path.join(out, "csv", k)):
                ex[k] = "present (design file, no results)"
        mpath = os.path.join(root, f"P2_PREREG_v2_{mode}.md")
        psha = _sha_file(mpath)
        txt = plan_text(P, mode, psha, ex)
        txt = f"written {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n" + txt
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        log(f"[post-hoc plan] written: {path}")
    h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    log(f"[post-hoc plan] SHA-256 = {h}")
    return path, h


def run_posthoc(P, led, root, n_jobs=None, log=print, which=("E15", "E16", "E17", "E18")):
    """Plan (once) -> cost -> E15..E18 (resumable per cell and seed) -> analysis + LaTeX + figures.  Never touches E1-E14."""
    register()
    ppath, ph = write_posthoc_plan(P, root, P["mode"], log=log)
    led.mark(f"post/plan/{P['mode']}", ok=True, sha256=ph)
    n = sens_cost(P)
    log("[post-hoc] episodes: " + ", ".join(f"{k}={v}" for k, v in n.items()) + f"  (total {sum(n.values())}); ~0.1-0.25 s each per CPU; resumable.")
    for k in which:
        X.run_checked(k, P, led, n_jobs=n_jobs, log=log)
    R = analyze_posthoc(P["res"], P, log=log)
    return R
