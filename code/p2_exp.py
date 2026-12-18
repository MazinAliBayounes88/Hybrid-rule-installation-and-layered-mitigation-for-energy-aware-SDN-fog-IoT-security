"""
p2_exp.py (v4) -- experiments E1..E13, data stage E14, statistics, figures and the results collector for Paper 2.

    E1   rule-installation mode (reactive / proactive / hybrid) x scenario          (now incl. unauthorised-access scenarios)
    E2   mitigation primitive x attack kind x mode
    E2b  standing guard meter
    E3   control-plane limits: polling interval, network scale, flow-table size x eviction policy
    E4a  system comparison S0..S4        E4b  2^3 ML ablation + Shapley
    E5   REAL-DATA study (p2_data2): per-family statistics, cross-dataset / leave-family-out detector transfer, calibration, own ant/bee FS baseline
    E6   sensitivity of the S1-vs-S2 conclusion to assumed parameters
    E7   hardware heterogeneity (efficient / legacy / big-little fleets, load-balancing rules, activation order)  + prefix-vs-2^N validation
    E8   data size / data type + encryption overhead (assumed presets AND host-measured crypto x architecture penalty)
    E9   security energy accounting: E_def vs E_att, per-event energy, reaction energy, detectors none/rule/xgb/trust/emulated
    E10  real-data -> joules bridge: detector operating points MEASURED on real datasets (within vs cross) driving the simulator
    E11  adaptive reconfiguration of polling / sampling vs fixed settings
    E12  Azure Functions trace as the benign workload (robustness of the system ranking)
    E13  identity (ARP / host-binding) spoofing as a standalone attack
    E14  the two papers the thesis is compared with, run on REAL data: HABCO (ABC mapping + ACO feature selection, p2_habco) and the CL-MLSP detection idea
         (k-means behavioural clustering, p2_clmlsp); CL-MLSP's multi-layer AES cost is E8 sweep 'layers'. E14 is a data stage (stage_papers), not a simulator experiment.

Every experiment writes ONE csv (one row = one episode) to <results>/csv and is resume-safe: re-running skips finished (cell, seed) pairs.
Statistics: paired over seeds; paired t, Wilcoxon, Cohen's dz, Holm within each hypothesis family; verdicts are mechanical (see PREREG).
"""
import glob
import itertools
import json
import os
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from p2_core import (SCENARIOS, SCENARIOS_UNAUTH, SCENARIOS_ALL, DEFAULT_CLASSES, DEFAULT_ATTACK, UNAUTH_DEFAULTS, N_NODES, FLEET_PRESETS, Fleet,
                     CRYPTO_PRESETS, SPOOF_DEFAULTS)
from p2_engine import run_episode
import p2_ml as ML
import p2_energy as EN
import p2_data2 as DATA2
import p2_habco as HAB
import p2_clmlsp as CLM
import p2_bench as BENCH
import p2_fetch as F
from p2_ckpt import Ledger, json_save, json_load

# ====================================================================================== presets
# QUICK seeds 1..5 are PILOT seeds (design decisions were taken after looking at them). FULL uses fresh seeds 101..130 that were never looked at.
# ML training seeds are >= 10 000 (see p2_ml.gen_windows: rng_seed*100003+i).
PRESETS = dict(
    TEST=dict(name="TEST", seeds=[1, 2], T=60.0, n_win_train=10, n_win_test=6, n_series=20, lstm_epochs=1, ppo_steps=2048, ppo_seeds=1, boot=20, cross_n=4000,
              e14=dict(n_rows=1200, classifiers=("NB", "KNN", "NBTree"), seeds=[1], n_wides=1, ks=(4,), kdd_rows=6000)),
    QUICK=dict(name="QUICK", seeds=list(range(1, 6)), T=240.0, n_win_train=60, n_win_test=30, n_series=300, lstm_epochs=8, ppo_steps=30_000, ppo_seeds=1,
               boot=200, cross_n=20_000, e14=dict(n_rows=3000, classifiers=HAB.PAPER_CLASSIFIERS, seeds=[1, 2, 3], n_wides=2, ks=(4,), kdd_rows=None)),
    FULL=dict(name="FULL", seeds=list(range(101, 131)), T=240.0, n_win_train=400, n_win_test=150, n_series=1500, lstm_epochs=20, ppo_steps=100_000,
              ppo_seeds=3, boot=2000, cross_n=60_000,
              e14=dict(n_rows=6000, classifiers=HAB.PAPER_CLASSIFIERS, seeds=list(range(101, 111)), n_wides=2, ks=(2, 4, 8), kdd_rows=None)),
)

# ====================================================================================== system definitions
SDN = dict(mode="hybrid", mitigation="layered", detector="rule", node_policy="analytic", forecaster="ewma", guard_k=2.0)
SYSTEMS = {
    "S0_static_reactive": dict(mode="reactive", mitigation="none", detector="none", node_policy="static", forecaster="reactive"),
    "S1_paper1_like": dict(mode="reactive", mitigation="uniform", detector="xgb", node_policy="ppo", forecaster="lstm"),
    "S2a_sdn_noguard": dict(SDN, guard_k=0.0),
    "S2_sdn_nonml": dict(SDN),
    "S3_sdn_ml": dict(mode="hybrid", mitigation="layered", detector="xgb", node_policy="ppo", forecaster="lstm", guard_k=2.0),
    "S4_oracle_bound": dict(mode="hybrid", mitigation="oracle", detector="none", node_policy="analytic", forecaster="ewma", guard_k=0.0),
}
METRICS = ["energy_J", "delay_ms", "edp", "edsp", "goodput", "attack_pass", "loss_ctrl", "loss_mit", "loss_over", "overload_frac",
           "mean_active_nodes", "ctrl_cpu_mean", "ctrl_cpu_p95", "pin_peak_per_s", "pin_drop_frac", "ctrl_msgs_per_s", "ctrl_kbps",
           "tcam_peak", "tcam_mean", "evicted", "tcam_fail", "setup_ms", "det_delay_s", "ttm_s", "tp", "fp", "tn", "fn"]

ATT_DOS = ("ddos_spoofed", "ddos_botnet", "ddos_pulsing", "ddos_randport")
ATTACKS = ATT_DOS + SCENARIOS_UNAUTH
KIND_OF_SCN = dict(ddos_spoofed="spoofed", ddos_botnet="botnet", ddos_pulsing="botnet", ddos_randport="randport", unauth_bruteforce="bruteforce",
                   unauth_scan="scan")
GROUP_OF_SCN = dict({s: "dos+spoofing" for s in ATT_DOS}, **{s: "unauthorized" for s in SCENARIOS_UNAUTH})
# intensity 1.0 = floods at the fleet capacity, but unauthorised-access generators are 4 % of capacity at 1.0 -> their 'strong' level is 3.0
STRONG = dict({s: 1.0 for s in ATT_DOS}, **{s: 3.0 for s in SCENARIOS_UNAUTH})
STEALTH = dict({s: 0.15 for s in ATT_DOS}, **{s: 1.0 for s in SCENARIOS_UNAUTH})


def mk(exp, labels, cfg):
    cid = exp + "|" + "|".join(f"{k}={v}" for k, v in labels.items())
    return dict(exp=exp, cell_id=cid, labels=dict(labels), cfg=dict(cfg))


def _dedup(cells):
    seen = {}
    for c in cells:
        seen.setdefault(c["cell_id"], c)
    return list(seen.values())


# ====================================================================================== cell definitions
def cells_E1(P):
    return [mk("E1", dict(scenario=s, mode=m), dict(SDN, scenario=s, mode=m)) for s in SCENARIOS_ALL for m in ("reactive", "proactive", "hybrid")]


def cells_E2(P):
    out = []
    for m in ("reactive", "hybrid"):
        for s in ("flash_crowd",) + ATTACKS:
            for mit in ("none", "uniform", "meter", "acl", "layered", "oracle"):
                out.append(mk("E2", dict(mode=m, scenario=s, mitigation=mit),
                              dict(SDN, mode=m, scenario=s, mitigation=mit, guard_k=0.0, detector="none" if mit == "oracle" else "rule")))
    return out


def cells_E2b(P):
    """Standing guard meter: guard_k x learned class rate, installed before any detection. 0 = off."""
    return [mk("E2b", dict(mode=m, scenario=s, guard_k=g), dict(SDN, mode=m, scenario=s, guard_k=g))
            for m in ("reactive", "hybrid") for s in SCENARIOS_ALL for g in (0.0, 1.5, 2.0, 3.0)]


def cells_E3(P):
    out = []
    for s in ("normal", "ddos_botnet"):
        for m in ("reactive", "hybrid"):
            for poll in (0.5, 1.0, 2.0, 5.0, 10.0):
                out.append(mk("E3", dict(sweep="poll", scenario=s, mode=m, poll=poll), dict(SDN, scenario=s, mode=m, poll=poll)))
    for s in ("normal", "ddos_spoofed"):
        for m in ("reactive", "hybrid"):
            for sc in (50, 100, 200, 400, 800, 1600):
                out.append(mk("E3", dict(sweep="scale", scenario=s, mode=m, scale=sc), dict(SDN, scenario=s, mode=m, scale=sc)))
    for K in (1000, 4000, 16000, 64000):
        for ev in ("lru", "random", "none"):
            out.append(mk("E3", dict(sweep="table", scenario="ddos_spoofed", mode="reactive", K=K, evict=ev),
                          dict(SDN, scenario="ddos_spoofed", mode="reactive", K=K, evict=ev)))
    return out


def cells_E4a(P):
    return [mk("E4a", dict(system=k, scenario=s), dict(v, scenario=s)) for s in SCENARIOS_ALL for k, v in SYSTEMS.items()]


FACT_LEVELS = dict(detector=("rule", "xgb"), forecaster=("ewma", "lstm"), orchestrator=("analytic", "ppo"))


def fact_id(d, f, o):
    return f"{d}+{f}+{o}"


def cells_E4b(P):
    """2^3 factorial. Attack scenarios run at two intensities: 1.0 (strong) and 0.15 (stealthy) -- a strong attack is trivially detected by a
    threshold rule, so only the stealthy level can show whether the learned detector adds anything."""
    out = []
    for s in SCENARIOS_ALL:
        boost = 3.0 if s in SCENARIOS_UNAUTH else 1.0          # 'intensity' is a LEVEL (1.0 strong, 0.15 stealthy); unauthorised-access generators are 3x weaker per unit
        for inten in ((1.0, 0.15) if s.startswith(("ddos", "unauth")) else (1.0,)):
            for d, f, o in itertools.product(*FACT_LEVELS.values()):
                out.append(mk("E4b", dict(config=fact_id(d, f, o), scenario=s, intensity=inten),
                              dict(SDN, scenario=s, detector=d, forecaster=f, node_policy=o, atk_intensity=inten * boost)))
            for ref, pol in (("ref_static", "static"), ("ref_threshold", "threshold")):
                out.append(mk("E4b", dict(config=ref, scenario=s, intensity=inten), dict(SDN, scenario=s, node_policy=pol, atk_intensity=inten * boost)))
    return out


SENS = dict(t_install=(0.005, 0.02, 0.05, 0.1, 0.2), t_wake=(0.5, 2.0, 5.0, 10.0), mu_c=(2000.0, 6000.0, 12000.0),
            pin_cap=(1000.0, 4000.0, 10000.0), sample_rate=(0.01, 0.05, 0.2), base_gate_flag=(0.0, 1.0))


def cells_E6(P):
    out = []
    for s in ("normal", "ddos_botnet"):
        for sysn in ("S1_paper1_like", "S2_sdn_nonml"):
            for par, vals in SENS.items():
                for v in vals:
                    out.append(mk("E6", dict(system=sysn, scenario=s, param=par, value=v), dict(SYSTEMS[sysn], scenario=s, **{par: v})))
    return out


# ---- E7: hardware heterogeneity (non-ML policies only: the PPO agent was trained for identical nodes)
def cells_E7(P):
    out = []
    for fl in FLEET_PRESETS:
        for lb in ("proportional", "equal", "fill"):
            for s in ("normal", "flash_crowd", "ddos_botnet", "unauth_bruteforce"):
                out.append(mk("E7", dict(fleet=fl, lb=lb, order="efficiency", scenario=s),
                              dict(SDN, scenario=s, fleet=fl, lb=lb, fleet_order="efficiency")))
    for fl in ("mixed_3eff_2leg", "mixed_2eff_3leg", "big_little"):
        for order in ("efficiency", "worst", "none"):
            for s in ("normal", "flash_crowd"):
                out.append(mk("E7", dict(fleet=fl, lb="proportional", order=order, scenario=s),
                              dict(SDN, scenario=s, fleet=fl, lb="proportional", fleet_order=order)))
    return _dedup(out)


# ---- E8: data size / data type / encryption
def class_presets(base):
    """Traffic-mix presets built on the (calibrated or assumed) class table. The shares and sizes of 'telemetry' and 'video' are ASSUMED presets."""
    import copy
    tel, vid = copy.deepcopy(base), copy.deepcopy(base)
    for k, v in dict(mqtt=0.55, coap=0.40, http=0.05).items():
        tel[k]["share"] = v
    for k, v in dict(mqtt=0.05, coap=0.05, http=0.90).items():
        vid[k]["share"] = v
    vid["http"].update(pkt_bytes=1300.0, r=120.0, dur_med=20.0, source="assumed video preset")
    tel["mqtt"]["pkt_bytes"] = min(tel["mqtt"]["pkt_bytes"], 150.0)
    return {"calibrated_mix": base, "telemetry": tel, "video": vid}


def crypto_levels(P):
    """name -> crypto cfg. Assumed presets always; measured-on-host x architecture penalty when the micro-benchmark ran."""
    lv = {k: k for k in ("none", "chacha20poly1305", "aes128gcm_hw", "aes128gcm_sw")}
    b = P.get("_bench")
    if b:
        B = BENCH
        for pen in (2.0, 8.0, 30.0):
            lv[f"meas_aes128gcm_x{int(pen)}"] = B.crypto_presets(b, pen)["aes128gcm"]
    return lv


LAYERS = (1, 2, 3, 5)


def cells_E8(P):
    out = []
    cp = class_presets(P["_classes"])
    lv = crypto_levels(P)
    for cname, cls in cp.items():
        for lname, cr in lv.items():
            for g in (0.0, 0.3, 0.6):
                out.append(mk("E8", dict(sweep="size_crypto", mix=cname, crypto=lname, gamma=g, scenario="normal"),
                              dict(SDN, scenario="normal", classes=cls, crypto=cr, gamma_bytes=g, mode="hybrid")))
    auth = {"assumed_cheap": 1.5e5}
    b = P.get("_bench")
    if b:
        B = BENCH
        auth["measured_pbkdf2_x8"] = B.auth_cycles(b, 8.0)
    for aname, ac in auth.items():
        for lname in ("none", "aes128gcm_hw", "aes128gcm_sw"):
            for inten in (1.0, 3.0):
                out.append(mk("E8", dict(sweep="bruteforce_auth", mix="calibrated_mix", crypto=lname, auth=aname, gamma=0.3, scenario="unauth_bruteforce",
                                         intensity=inten),
                              dict(SDN, scenario="unauth_bruteforce", crypto=lv[lname], gamma_bytes=0.3, auth_cycles=ac, atk_intensity=inten, mode="hybrid")))
    # CL-MLSP's multi-layer AES, modelled ONLY as a cost: L stacked AES passes = cycles per byte AND handshake cycles multiplied by L (ASSUMED; the paper gives no cost model).
    for lname in ("aes128gcm_hw", "aes128gcm_sw"):
        base = CRYPTO_PRESETS[lname]
        for L in LAYERS:
            out.append(mk("E8", dict(sweep="layers", mix="calibrated_mix", crypto=lname, layers=L, gamma=0.3, scenario="normal"),
                          dict(SDN, scenario="normal", classes=cp["calibrated_mix"], crypto=dict(cpb=base["cpb"] * L, hs=base["hs"] * L), gamma_bytes=0.3, mode="hybrid")))
    return out


# ---- E9: security energy accounting
def _emu_cfg(op):
    return dict(detector="emulated", emu_tpr={k: float(v) for k, v in op["tpr"].items() if not k.endswith("_from")}, emu_fpr=float(op["fpr"]))


def cells_E9(P):
    out = []
    emu = P.get("_emu") or {}
    dets = ["none", "rule", "xgb", "trust"] + [k for k in ("within", "cross") if k in emu]
    for m in ("reactive", "hybrid"):
        for s in ATTACKS:
            for lvl, inten in (("strong", STRONG[s]), ("stealthy", STEALTH[s])):
                for d in dets:
                    cfg = dict(SDN, scenario=s, mode=m, guard_k=0.0, atk_intensity=inten, mitigation="none" if d == "none" else "layered")
                    if d in ("within", "cross"):
                        cfg.update(_emu_cfg(emu[d]))
                    else:
                        cfg["detector"] = d
                    out.append(mk("E9", dict(mode=m, scenario=s, group=GROUP_OF_SCN[s], level=lvl, intensity=inten,
                                             detector=("emu_" + d) if d in ("within", "cross") else d), cfg))
    return out


# ---- E10: operating points measured on real data drive the simulator
def cells_E10(P):
    out = []
    emu = P.get("_emu") or {}
    conds = [("none", dict(detector="none", mitigation="none")), ("ideal", dict(detector="emulated", emu_tpr=dict(default=1.0), emu_fpr=0.0)),
             ("xgb_sim_trained", dict(detector="xgb"))]
    for ds, d in sorted((emu.get("by_train") or {}).items()):
        for st in ("within", "cross"):
            if st in d:
                conds.append((f"{ds}:{st}", _emu_cfg(d[st])))
    for s in ATTACKS:
        for name, extra in conds:
            cfg = dict(SDN, scenario=s, mode="hybrid", guard_k=0.0, atk_intensity=STRONG[s])
            cfg.update(extra)
            tpr = (extra.get("emu_tpr") or {})
            op_tpr = float(tpr.get(KIND_OF_SCN[s], tpr.get("default", np.nan))) if tpr else np.nan
            out.append(mk("E10", dict(scenario=s, condition=name, op_tpr=round(op_tpr, 4) if np.isfinite(op_tpr) else "na",
                                      op_fpr=round(float(extra.get("emu_fpr", np.nan)), 4) if "emu_fpr" in extra else "na"), cfg))
    return out


# ---- E11: adaptive reconfiguration
def cells_E11(P):
    out = []
    for m in ("reactive", "hybrid"):
        for s in SCENARIOS_ALL:
            for poll in (0.5, 2.0, 5.0):
                out.append(mk("E11", dict(mode=m, scenario=s, reconf="static", poll=poll), dict(SDN, mode=m, scenario=s, poll=poll, reconf="static")))
            out.append(mk("E11", dict(mode=m, scenario=s, reconf="adaptive", poll=2.0), dict(SDN, mode=m, scenario=s, poll=2.0, reconf="adaptive")))
    return out


# ---- E12: Azure Functions workload
def cells_E12(P):
    az = (P.get("_azure") or {}).get("profiles") or {}
    wl = {"synthetic": None}
    for k in ("all", "http", "timer", "queue"):
        if k in az:
            wl[f"azure_{k}"] = az[k]
        if len(wl) >= 4:
            break
    out = []
    for w, arr in wl.items():
        for s in ("normal", "flash_crowd", "ddos_botnet", "unauth_bruteforce"):
            for sysn in ("S0_static_reactive", "S1_paper1_like", "S2_sdn_nonml", "S3_sdn_ml"):
                out.append(mk("E12", dict(workload=w, scenario=s, system=sysn), dict(SYSTEMS[sysn], scenario=s, workload=arr)))
    return out


E13_LEVELS = dict(stealth=0.25, nominal=1.0, strong=3.0)          # x spoof_pps_frac x FLEET_CAP of forged frames per second
E13_POISON_MAX = (0.3, 0.6, 0.9)
E13_TTL = (10.0, 30.0, 90.0)


def cells_E13(P):
    """v3: identity (ARP / host-binding) spoofing as a STANDALONE attack, unseen by the learned detectors (they are trained on the 8 scenarios of E1).
    part 'mit'     : rule-installation mode x mitigation primitive x attack level
    part 'system'  : S0..S4 of E4a under the same attack
    part 'detector': the three learned/sequential detectors on the unseen threat, three levels
    part 'sens'    : the assumed poisoning constants (poison_max x binding ttl) -- is 'layered beats none' robust to them?"""
    sp0 = dict(P.get("_spoof") or SPOOF_DEFAULTS)
    scn = "spoof_identity"
    out = []
    for m in ("reactive", "hybrid", "proactive"):
        for mit in ("none", "uniform", "meter", "acl", "layered", "oracle"):
            for lv, k in E13_LEVELS.items():
                out.append(mk("E13", dict(part="mit", mode=m, mitigation=mit, level=lv),
                              dict(SDN, scenario=scn, mode=m, mitigation=mit, guard_k=0.0, detector="none" if mit == "oracle" else "rule", atk_intensity=k)))
    for k, v in SYSTEMS.items():
        out.append(mk("E13", dict(part="system", system=k, level="nominal"), dict(v, scenario=scn)))
    for det in ("rule", "xgb", "trust"):
        for lv, k in E13_LEVELS.items():
            out.append(mk("E13", dict(part="detector", detector=det, level=lv), dict(SDN, scenario=scn, detector=det, atk_intensity=k)))
    for pm in E13_POISON_MAX:
        for ttl in E13_TTL:
            for mit in ("none", "layered"):
                out.append(mk("E13", dict(part="sens", mitigation=mit, poison_max=pm, ttl_s=ttl),
                              dict(SDN, scenario=scn, mitigation=mit, guard_k=0.0, spoof=dict(sp0, poison_max=pm, ttl_s=ttl))))
    return _dedup(out)


EXPERIMENTS = dict(E1=cells_E1, E2=cells_E2, E2b=cells_E2b, E3=cells_E3, E4a=cells_E4a, E4b=cells_E4b, E6=cells_E6,
                   E7=cells_E7, E8=cells_E8, E9=cells_E9, E10=cells_E10, E11=cells_E11, E12=cells_E12, E13=cells_E13)
# v5: post-hoc experiments (E15-E18, defined in p2_post.py) register themselves here.  They are listed in the report but never count towards OVERALL: COMPLETE
# of the pre-registered programme, and the fingerprints / CSVs of E1-E14 are untouched by them.
POSTHOC = set()
FP_EXTRA = {}          # name -> callable(P) -> JSON-able extra inputs of the experiment (e.g. the hash of a sensitivity design)
EXP_OPTS = {}          # name -> dict(chunk=..., keep=[columns]) passed to run_experiment
NEEDS_REAL = {"E9": "emulated cells need measured operating points (E5)", "E10": "needs measured operating points (E5)", "E12": "Azure rows need the trace"}


def needs_ml(cfg):
    n = set()
    det = cfg.get("detector", "rule")
    if det in ("rule", "xgb", "trust"):
        n.add(det)
    pol = cfg.get("node_policy", "analytic")
    if cfg.get("forecaster") == "lstm" and pol in ("analytic", "ppo"):
        n.add("lstm")
    if pol == "ppo":
        n.add("ppo_lstm" if cfg.get("forecaster") == "lstm" else "ppo_reactive")
    return n


# ====================================================================================== parallel runner
_W = {}


def load_ml_dir(ml_dir):
    """Merge every part file (det.pt, lstm.pt, ppo_reactive.pt, ppo_lstm.pt) in <ml_dir>."""
    ml = {}
    if ml_dir and os.path.isdir(ml_dir):
        for f in sorted(glob.glob(os.path.join(ml_dir, "*.pt"))):
            try:
                ml.update(ML.load_ml(f))
            except Exception as e:                                                  # noqa: BLE001
                print(f"[ML] cannot read {os.path.basename(f)}: {type(e).__name__}: {str(e)[:100]}")
    return ml


def _init_worker(ml_dir):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:                                                              # noqa: BLE001
        pass
    _W["ml"] = load_ml_dir(ml_dir)


def _work(job):
    cid, seed, cfg = job
    r = run_episode(cfg, seed, _W.get("ml", {}))
    r.pop("windows", None)
    return cid, seed, r


def _atomic_csv(df, path):
    tmp = f"{path}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_experiment(name, cells, P, out, ml_dir, n_jobs=None, log=print, chunk=150, keep=None):
    """Run all (cell, seed) pairs not yet present in <out>/csv/<name>.csv. The csv is rewritten atomically every `chunk` episodes, so an
    interruption loses at most `chunk` episodes. Returns the full DataFrame.
    v5: a cell may carry its own "seeds" list (used by the global-sensitivity designs, which need ONE seed per design point); `keep` limits the stored columns.
    Cells without "seeds" behave exactly as before."""
    os.makedirs(os.path.join(out, "csv"), exist_ok=True)
    path = os.path.join(out, "csv", f"{name}.csv")
    try:
        old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    except Exception:                                                              # noqa: BLE001  (a torn file can't exist thanks to os.replace, but be safe)
        old = pd.DataFrame()
    done = set(zip(old["cell_id"], old["seed"])) if len(old) else set()
    lab = {c["cell_id"]: c["labels"] for c in cells}
    ml_have = set(load_ml_dir(ml_dir).keys())
    for c in cells:
        miss = needs_ml(c["cfg"]) - ml_have
        if miss:
            raise RuntimeError(f"{name}: cell {c['cell_id']} needs ML components {sorted(miss)} that are not in {ml_dir}")
    base = {"classes": P["_classes"], "attack": P["_attack"], "unauth": P.get("_unauth", UNAUTH_DEFAULTS), "spoof": P.get("_spoof") or dict(SPOOF_DEFAULTS), "T": P["T"]}
    todo = [(c["cell_id"], s, dict(base, **c["cfg"])) for c in cells for s in c.get("seeds", P["seeds"]) if (c["cell_id"], s) not in done]
    total = sum(len(c.get("seeds", P["seeds"])) for c in cells)
    if not todo:
        log(f"[{name}] complete ({total} rows) -- nothing to run")
        return old
    log(f"[{name}] {len(todo)} episodes to run ({total - len(todo)} already done)")
    t0 = time.time()
    n_jobs = n_jobs or max(1, min(os.cpu_count() or 1, 4))
    rows = []

    def flush():
        df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
        _atomic_csv(df, path)
        return df

    def add(res):
        cid, seed, r = res
        rows.append(dict(exp=name, cell_id=cid, **lab[cid], seed=seed, **{k: r[k] for k in r if keep is None or k in keep}))

    def serial(items):
        _init_worker(ml_dir)
        for i, j in enumerate(items):
            add(_work(j))
            if (i + 1) % chunk == 0:
                flush()
                log(f"[{name}] {i + 1}/{len(todo)}  ({time.time() - t0:.0f}s)")

    if n_jobs > 1 and len(todo) > 50:
        try:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(ml_dir,)) as ex:
                for i, res in enumerate(ex.map(_work, iter(todo), chunksize=8)):
                    add(res)
                    if (i + 1) % chunk == 0:
                        flush()
                        log(f"[{name}] {i + 1}/{len(todo)}  ({time.time() - t0:.0f}s)")
        except Exception as e:                                                     # noqa: BLE001
            log(f"[{name}] parallel run failed ({type(e).__name__}: {str(e)[:120]}); finishing serially")
            finished = {(r["cell_id"], r["seed"]) for r in rows}
            serial([j for j in todo if (j[0], j[1]) not in finished])
    else:
        serial(todo)
    df = flush()
    log(f"[{name}] finished {len(rows)} episodes in {time.time() - t0:.0f}s -> {path}")
    return df


def expected_rows(P):
    return {k: sum(len(c.get("seeds", P["seeds"])) for c in f(P)) for k, f in EXPERIMENTS.items()}


# ====================================================================================== statistics
def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _paired_stats(x, y):
    from scipy import stats
    d = x - y
    n = len(d)
    if n < 2:
        return dict(n=n, diff=float(np.mean(d)) if n else np.nan, ci_lo=np.nan, ci_hi=np.nan, p_t=np.nan, p_w=np.nan, dz=np.nan)
    sd = float(np.std(d, ddof=1))
    m = float(np.mean(d))
    if sd < 1e-12:
        p_t = 1.0 if abs(m) < 1e-12 else 0.0
        dz = 0.0 if abs(m) < 1e-12 else np.inf * np.sign(m)
        lo = hi = m
    else:
        t = m / (sd / np.sqrt(n))
        p_t = float(2 * stats.t.sf(abs(t), n - 1))
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        lo, hi, dz = m - h, m + h, m / sd
    try:
        p_w = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except Exception:                                                              # noqa: BLE001
        p_w = np.nan
    return dict(n=n, diff=m, ci_lo=lo, ci_hi=hi, p_t=p_t, p_w=p_w, dz=dz)


def paired_by(df, factor, a, b, metric, by=(), log=False):
    """Paired comparison (level a minus level b of `factor`) within each group of `by`, paired by seed.
    log=True compares log10(metric); the 'ratio' column is then the geometric-mean ratio a/b."""
    rows = []
    groups = df.groupby(list(by)) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        A = g[g[factor] == a].groupby("seed")[metric].mean()
        B = g[g[factor] == b].groupby("seed")[metric].mean()
        idx = A.index.intersection(B.index)
        x, y = A.loc[idx].to_numpy(float), B.loc[idx].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if log:
            x, y = np.log10(np.maximum(x, 1e-12)), np.log10(np.maximum(y, 1e-12))
        st = _paired_stats(x, y)
        r = dict(zip(by, key))
        r.update(metric=metric, a=a, b=b, mean_a=float(np.mean(x)) if len(x) else np.nan, mean_b=float(np.mean(y)) if len(y) else np.nan, **st)
        if log:
            r["ratio_a_over_b"] = float(10 ** st["diff"]) if np.isfinite(st["diff"]) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_t"].to_numpy())
        out["p_holm_w"] = holm(out["p_w"].to_numpy())
    return out


def summarize(df, by, metrics):
    from scipy import stats
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n_seeds"] = g["seed"].nunique()
        for m in metrics:
            if m not in g:
                continue
            v = g[m].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                r[m + "_mean"] = np.nan
                r[m + "_ci95"] = np.nan
                continue
            r[m + "_mean"] = float(v.mean())
            r[m + "_ci95"] = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def shapley(values, players=("detector", "forecaster", "orchestrator")):
    """values: dict frozenset(players that are ML) -> scalar value (higher = better). Returns {player: phi}."""
    n = len(players)
    from math import factorial
    phi = {}
    for p in players:
        tot = 0.0
        others = [q for q in players if q != p]
        for r in range(n):
            for S in itertools.combinations(others, r):
                S = frozenset(S)
                w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
                tot += w * (values[S | {p}] - values[S])
        phi[p] = tot
    return phi


def shapley_table(df4b, boot=500, seed=0):
    """Shapley values of the three ML components on -log10(EDSP) (positive = the ML component helps).
    Groups: every (scenario, intensity) cell, plus ALL@1.0 (strong attacks + benign scenarios) and ALL@0.15 (stealthy attacks only)."""
    rng = np.random.default_rng(seed)
    rows = []
    d = df4b[df4b["config"].str.contains(r"\+")].copy()
    groups = [(f"{scn}@{inten}", d[(d["scenario"] == scn) & (d["intensity"] == inten)]) for scn in SCENARIOS_ALL for inten in (1.0, 0.15)]
    groups += [("ALL@1.0", d[d["intensity"] == 1.0]), ("ALL@0.15", d[d["intensity"] == 0.15])]
    for label, g in groups:
        if len(g) == 0:
            continue
        seeds = sorted(g["seed"].unique())
        if len(seeds) < 2:
            continue
        mat = {}
        for dd, ff, oo in itertools.product(*FACT_LEVELS.values()):
            S = frozenset(p for p, on in zip(FACT_LEVELS, (dd == "xgb", ff == "lstm", oo == "ppo")) if on)
            gg = g[g["config"] == fact_id(dd, ff, oo)]
            piv = gg.groupby("seed")["edsp"].apply(lambda s_: float(np.mean(np.log10(np.maximum(s_, 1e-12)))))
            mat[S] = piv.reindex(seeds).to_numpy(float)
        if any(np.isnan(v).any() for v in mat.values()):
            continue
        base = {S: -v for S, v in mat.items()}                                       # value = -log10 EDSP
        point = shapley({S: float(v.mean()) for S, v in base.items()})
        bs = {p: [] for p in point}
        for _ in range(boot):
            ix = rng.integers(0, len(seeds), len(seeds))
            ph = shapley({S: float(v[ix].mean()) for S, v in base.items()})
            for p in ph:
                bs[p].append(ph[p])
        for p in point:
            lo, hi = np.percentile(bs[p], [2.5, 97.5])
            rows.append(dict(scenario=label, component=p, shapley_dlog10_edsp=point[p], ci_lo=float(lo), ci_hi=float(hi),
                             factor_x=float(10 ** (-point[p]))))
    return pd.DataFrame(rows)


# ====================================================================================== ML training stage (staged: every part is saved to Drive as soon as it exists)
def train_ml(P, out, log=print, base_cfg=None):
    """Rule / XGBoost / Trust detectors (det.pt), LSTM forecaster (lstm.pt), PPO agents (ppo_*.pt). Each part is skipped when its file exists.
    Training data come from the simulator itself (seeds >= 10 000); detectors see all 8 scenarios incl. unauthorised access."""
    mldir = os.path.join(out, "ml")
    tdir = os.path.join(out, "tables")
    os.makedirs(mldir, exist_ok=True)
    os.makedirs(tdir, exist_ok=True)
    base_cfg = base_cfg or {}
    t0 = time.time()
    p_det, p_lstm = os.path.join(mldir, "det.pt"), os.path.join(mldir, "lstm.pt")
    if not os.path.exists(p_det):
        log("[ML] generating detector training / held-out windows (8 scenarios) ...")
        X, y, meta = ML.gen_windows(P["n_win_train"], rng_seed=1, T=P["T"], base_cfg=base_cfg, scenarios=SCENARIOS_ALL)
        Xh, yh, mh = ML.gen_windows(P["n_win_test"], rng_seed=2, T=P["T"], base_cfg=base_cfg, scenarios=SCENARIOS_ALL)
        ep, eph = np.array([m[3] for m in meta]), np.array([m[3] for m in mh])
        rule, xgbd = ML.RuleDetector().fit(X, y), ML.XGBDetector().fit(X, y)
        trust = ML.TrustDetector().fit(X, y, ep)
        scn, modes = np.array([m[2] for m in mh]), np.array([m[0] for m in mh])
        held = []
        for nm, det in (("rule", rule), ("xgb", xgbd), ("trust", trust)):
            f = (lambda sel, det=det: ML.sequential_metrics(det, Xh[sel], yh[sel], eph[sel])) if nm == "trust" else (lambda sel, det=det: ML.detector_metrics(det, Xh[sel], yh[sel]))
            held.append(dict(component=f"detector:{nm}", group="ALL", **f(np.ones(len(yh), bool))))
            for m in ("reactive", "hybrid", "proactive"):
                sel = modes == m
                if sel.sum():
                    held.append(dict(component=f"detector:{nm}", group=f"mode={m}", **f(sel)))
            for s in SCENARIOS_ALL:
                sel = scn == s
                if sel.sum():
                    held.append(dict(component=f"detector:{nm}", group=f"scenario={s}", **f(sel)))
        ML.save_ml(dict(rule=rule, xgb=xgbd, trust=trust), p_det)
        pd.DataFrame(held).to_csv(os.path.join(tdir, "ML_heldout_detectors.csv"), index=False)
        a = {h["component"]: h["f1"] for h in held if h["group"] == "ALL"}
        log(f"[ML] detectors saved ({time.time() - t0:.0f}s): held-out F1 " + ", ".join(f"{k.split(':')[1]}={v:.3f}" for k, v in a.items()))
    else:
        log("[ML] detectors: found det.pt (skip)")
    if not os.path.exists(p_lstm):
        rng = np.random.default_rng(0)
        series = [ML.gen_load_series(rng)[0] for _ in range(P["n_series"])]
        lstm = ML.LSTMForecaster().fit(series, epochs=P["lstm_epochs"])
        fe = ML.forecast_eval(lstm, n_series=100 if P["name"] == "FULL" else 40)
        ML.save_ml(dict(lstm=lstm), p_lstm)
        pd.DataFrame([dict(component=f"forecaster:{k}", group="held-out series", mape_pct=v) for k, v in fe.items()]).to_csv(
            os.path.join(tdir, "ML_heldout_forecaster.csv"), index=False)
        log(f"[ML] forecaster saved ({time.time() - t0:.0f}s): MAPE% {({k: round(v, 2) for k, v in fe.items()})}")
    else:
        log("[ML] forecaster: found lstm.pt (skip)")
    lstm = ML.load_ml(p_lstm)["lstm"]
    for key, fc in (("ppo_reactive", None), ("ppo_lstm", lstm)):
        pp = os.path.join(mldir, key + ".pt")
        if os.path.exists(pp):
            log(f"[ML] {key}: found (skip)")
            continue
        best, best_v = None, -1e9
        for s in range(P["ppo_seeds"]):
            ag = ML.train_ppo(fc, timesteps=P["ppo_steps"], seed=1 + s)
            v = ML.eval_scaler_in_env(lambda o, ag=ag: ag.predict(o), n_episodes=60 if P["name"] != "TEST" else 6, seed=999, forecaster=fc)
            log(f"[ML] {key} seed {s + 1}: validation reward {v:.4f}  ({time.time() - t0:.0f}s)")
            if v > best_v:
                best, best_v = ag, v
        ML.save_ml({key: best}, pp)
        rows = {"ppo": lambda o: best.predict(o), "analytic(m=0.15)": ML.analytic_policy(0.15), "analytic(m=0)": ML.analytic_policy(0.0), "static n=5": lambda o: 5}
        n_ev = 100 if P["name"] != "TEST" else 6
        pd.DataFrame([dict(component=f"orchestrator:{key}", group=nm, env_reward=ML.eval_scaler_in_env(fn, n_ev, seed=4242, forecaster=fc))
                      for nm, fn in rows.items()]).to_csv(os.path.join(tdir, f"ML_heldout_{key}.csv"), index=False)
    parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(tdir, "ML_heldout_*.csv"))) if not f.endswith("ML_heldout.csv")]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(os.path.join(tdir, "ML_heldout.csv"), index=False)
    log(f"[ML] all parts present ({time.time() - t0:.0f}s)")
    return mldir


# ====================================================================================== E5: calibration of the simulator from the real-data tables
def sanity_calibration(cls, atk, un):
    """A calibrated generator is accepted only if the simulator stays healthy on it (normal traffic served, attacks give finite metrics)."""
    try:
        r = run_episode(dict(scenario="normal", classes=cls, attack=atk, unauth=un, T=120.0, mitigation="none", detector="none", node_policy="analytic"), 1, {})
        if not (np.isfinite(r["delay_ms"]) and r["goodput"] > 0.95):
            return False, f"normal-traffic goodput {r['goodput']:.3f}, delay {r['delay_ms']:.2f} ms"
        for scn in ("ddos_botnet", "unauth_bruteforce", "unauth_scan"):
            r2 = run_episode(dict(scenario=scn, classes=cls, attack=atk, unauth=un, T=120.0, mitigation="none", detector="none"), 1, {})
            if not np.isfinite(r2["edsp"]):
                return False, f"non-finite EDSP under {scn}"
        return True, ""
    except Exception as e:                                                         # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def calibration_stage(P, out, tables, stats, pk_prof, flowlike, log=print):
    """Returns dict(classes, attack, unauth, source, report). Parameters without a usable dataset keep source='assumed'."""
    import copy
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    res = dict(classes=copy.deepcopy(DEFAULT_CLASSES), attack=copy.deepcopy(DEFAULT_ATTACK), unauth=copy.deepcopy(UNAUTH_DEFAULTS),
               spoof=copy.deepcopy(SPOOF_DEFAULTS), source="none (assumed parameters)", report=None)
    if tables or pk_prof:
        cls, atk, un, rep = DATA2.calibrate(tables, stats, pk_prof, DEFAULT_CLASSES, DEFAULT_ATTACK, UNAUTH_DEFAULTS, flowlike)
        rep.to_csv(os.path.join(out, "tables", "E5_calibration.csv"), index=False)
        res["report"] = rep
        src = "real: " + ",".join(list(tables) + [k + "(packet profile)" for k in (pk_prof or {})])
        # graded acceptance: every level must keep the simulator healthy (sanity episode), otherwise the next, more conservative level is tried.
        # (real exporters split sessions, so calibrated flow DURATIONS are biased low; a huge new-flow rate can saturate a reactive controller even on
        #  normal traffic -- that would make every comparison trivially bad, so durations are the first thing to fall back on)
        keep_dur = copy.deepcopy(cls)
        for k in keep_dur:
            keep_dur[k]["dur_med"], keep_dur[k]["dur_sig"] = DEFAULT_CLASSES[k]["dur_med"], DEFAULT_CLASSES[k]["dur_sig"]
        levels = [("L1 full calibration (class rates, sizes, DURATIONS, attack parameters)", cls, atk, un),
                  ("L2 class rates / sizes + attack parameters, ASSUMED durations", keep_dur, atk, un),
                  ("L3 attack parameters only (benign classes ASSUMED)", copy.deepcopy(DEFAULT_CLASSES), atk, un)]
        tried = []
        for name, c_, a_, u_ in levels:
            ok, why = sanity_calibration(c_, a_, u_)
            tried.append(f"{name}: {'accepted' if ok else 'REJECTED (' + why + ')'}")
            log("[calib] " + tried[-1])
            if ok:
                res.update(classes=c_, attack=a_, unauth=u_)
                res["source"] = src + "  | accepted level: " + name
                break
        else:
            res["source"] = src + "  | ALL calibration levels rejected by the sanity episode -> assumed parameters used"
        res["levels_tried"] = tried
        try:                                                      # v3: identity-spoofing generator (accepted classes / attack / unauth); a failure keeps the assumed values
            sp, srep = DATA2.calibrate_spoof(stats, flowlike, SPOOF_DEFAULTS)
            r = run_episode(dict(scenario="spoof_identity", classes=res["classes"], attack=res["attack"], unauth=res["unauth"], spoof=sp, T=120.0,
                                 mitigation="none", detector="none"), 1, {})
            if np.isfinite(r["edsp"]) and r["goodput"] > 0.5:
                res["spoof"] = sp
                rep = pd.concat([rep, srep], ignore_index=True)
                rep.to_csv(os.path.join(out, "tables", "E5_calibration.csv"), index=False)
                res["report"] = rep
        except Exception as e:                                                     # noqa: BLE001
            log(f"[calib] spoof generator: assumed values kept ({type(e).__name__}: {str(e)[:100]})")
        pd.DataFrame({"level_attempt": tried}).to_csv(os.path.join(out, "tables", "E5_calibration_levels.csv"), index=False)
        log("[calib] report:\n" + rep.to_string(index=False))
    else:
        log("[calib] no real table available -> ASSUMED parameters (every number below that depends on them is labelled so)")
    json.dump(dict(classes=res["classes"], attack=res["attack"], unauth=res["unauth"], spoof=res["spoof"], source=res["source"]),
              open(os.path.join(out, "calibration.json"), "w"), indent=1, default=float)
    return res


# ====================================================================================== E7: is activating a PREFIX of the efficiency-ordered nodes optimal?
def prefix_validation(loads=None):
    """Compare the prefix activation rule with the brute-force optimum over all 2^N subsets (proportional split) for every fleet preset."""
    loads = np.linspace(2e3, 1.0e5, 25) if loads is None else loads
    rows = []
    for fl, nodes in FLEET_PRESETS.items():
        f = Fleet(nodes, order="efficiency", lb="proportional")
        for L in loads:
            if L >= 0.95 * f.cap_total:
                continue
            n = f.best_n(L)
            v_pref = f.edp_interval(n, L)
            sub, v_opt = f.best_subset(L)
            rows.append(dict(fleet=fl, load_pps=float(L), n_prefix=n, n_opt=len(sub), edp_prefix=v_pref, edp_opt=v_opt, ratio=v_pref / max(v_opt, 1e-12)))
    return pd.DataFrame(rows)




# ====================================================================================== pre-registration (hypotheses, written BEFORE the FULL run)
PREREG = [
    # id, family, statement, metric, expected direction, test
    ("H1a", "E1", "Hybrid mode has lower controller CPU p95 than reactive mode under a spoofed flood", "ctrl_cpu_p95", -1, "paired t over seeds, Holm x2"),
    ("H1b", "E1", "Hybrid mode has higher benign goodput than reactive mode under a spoofed flood", "goodput", +1, "paired t over seeds, Holm x2"),
    ("H1c", "E1u", "Hybrid mode has lower controller CPU p95 than reactive mode under a port scan (unauthorised access)", "ctrl_cpu_p95", -1, "paired t, Holm x2"),
    ("H1d", "E1u", "Hybrid mode lets less brute-force traffic through than proactive mode", "attack_pass", -1, "paired t, Holm x2"),
    ("H2", "E2", "Layered mitigation has lower log10 EDSP than uniform drop (hybrid; spoofed, botnet, pulsing)", "edsp", -1, "paired t on log10, Holm x3"),
    ("H2b", "E2b", "A standing guard meter (2x) lowers log10 EDSP (hybrid; spoofed, botnet, pulsing)", "edsp", -1, "paired t on log10, Holm x3"),
    ("H3a", "E4a", "S2 (SDN-native, no ML) has lower log10 EDSP than S1 (Paper-1-like), per scenario (8)", "edsp", -1, "paired t on log10, Holm x8"),
    ("H3b", "E4a", "S3 (SDN + ML) vs S2: is there a detectable ML gain on log10 EDSP, per scenario (8)", "edsp", 0, "paired t, Holm x8; two-sided"),
    ("H4", "E4b", "Shapley effect of each ML component on -log10 EDSP (ALL@1.0 and ALL@0.15)", "edsp", 0, "bootstrap CI excludes 0"),
    ("H5", "E6", "The S2 < S1 conclusion survives the swept assumed parameters", "edsp", -1, ">= 90 % of sensitivity cells significantly better"),
    ("H7a", "E7", "On mixed fleets, capacity-proportional load balancing needs less energy per delivered bit than equal split (normal traffic)", "E_per_bit_nJ", -1, "paired t on log10, Holm x3"),
    ("H7b", "E7", "On mixed fleets, efficiency-first node activation needs less energy per bit than worst-first activation (normal traffic)", "E_per_bit_nJ", -1, "paired t on log10, Holm x3"),
    ("H7c", "E7", "Prefix (efficiency-ordered) activation is within 1 % of the brute-force 2^N optimum EDP at >= 95 % of the load points", "ratio", 0, "descriptive threshold"),
    ("H8a", "E8", "Crypto energy ordering on the calibrated mix (gamma 0.3): software AES > ChaCha20 > hardware AES", "E_fog_dyn_cry", +1, "paired t, Holm x2"),
    ("H8b", "E8", "With software AES the RELATIVE crypto overhead (E_crypto / E_rest) is larger for video than for telemetry traffic", "crypto_overhead", +1, "paired t"),
    ("H9a", "E9", "A detector lowers the attack-attributable energy E_att relative to no detector (hybrid, strong attacks), per scenario x detector (rule, xgb, trust)", "E_att_J", -1, "paired t, Holm x18"),
    ("H9b", "E9", "The defence overhead share E_def / E_total stays below 10 % for every detector", "def_share", -1, "upper 95 % CI < 0.10"),
    ("H10", "E10", "A detector run at an operating point measured on ANOTHER dataset (cross) yields higher log10 EDSP than at its own dataset's point (within)", "log10_edsp", +1, "paired t, Holm over datasets"),
    ("H11a", "E11", "Adaptive polling detects attacks sooner than fixed 2 s polling", "det_delay_s", -1, "paired t, Holm x4"),
    ("H11b", "E11", "Adaptive polling costs less controller CPU than fixed 0.5 s polling", "ctrl_cpu_mean", -1, "paired t, Holm x4"),
    ("H12", "E12", "The S2 < S1 EDSP conclusion also holds under the Azure Functions workloads", "edsp", -1, ">= 90 % of workload x scenario cells significantly better"),
    ("H13", "E5", "A flow detector calibrated on dataset A has a HIGHER false-positive rate on dataset B than on A (>= 75 % of ordered pairs)", "fpr", +1, "descriptive threshold on pairs"),
    # ---- v3: identity (ARP / host-binding) spoofing as a standalone attack (E13). All poisoning constants are ASSUMED; H14d tests robustness to them.
    ("H14a", "E13", "Under identity spoofing (hybrid, nominal level) layered mitigation (per-port ACL) lowers the share of benign packets lost to forged bindings relative to no mitigation", "loss_poison", -1, "paired t, Holm x4 (H14a,b,c,f)"),
    ("H14b", "E13", "Under identity spoofing (layered mitigation, nominal level) the hybrid mode has lower controller CPU p95 than the reactive mode", "ctrl_cpu_p95", -1, "paired t, Holm x4 (H14a,b,c,f)"),
    ("H14c", "E13", "Under identity spoofing (layered mitigation, nominal level) the proactive mode loses MORE benign packets to forged bindings than the hybrid mode (it has no per-source visibility)", "loss_poison", +1, "paired t, Holm x4 (H14a,b,c,f)"),
    ("H14d", "E13", "H14a survives the swept assumed poisoning constants (poison_max x binding ttl, 9 cells)", "loss_poison", -1, ">= 90 % of sensitivity cells significantly better"),
    ("H14e", "E13", "The learned / sequential detectors, trained WITHOUT identity spoofing, still detect it (per-detector median window TPR >= 0.5, nominal level)", "tpr", 0, "descriptive threshold: all three detectors"),
    ("H14f", "E13", "S2 (SDN-native, no ML) has lower log10 EDSP than S1 (Paper-1-like) under identity spoofing", "edsp", -1, "paired t on log10, Holm x4 (H14a,b,c,f)"),
    # ---- v4: the two papers the thesis is compared with, RE-IMPLEMENTED FROM THEIR TEXT (p2_habco, p2_clmlsp) and run on real data (E14). Every algorithm parameter the papers
    #      leave out is ASSUMED (E14_habco_config.json); no value is tuned after seeing results. Unit of replication = seed; F1 is first averaged over the classifier analogues.
    ("H15a", "E14", "HABCO (ABC mapping -> ACO feature selection) has higher test F1 than ACO alone on the original features, equal evaluation budget (KDD CUP 99)", "f1", +1, "paired t over seeds, Holm x4 (H15a-d)"),
    ("H15b", "E14", "HABCO has higher test F1 than ABC alone (mapping only, no feature subset search), equal budget (KDD CUP 99)", "f1", +1, "paired t over seeds, Holm x4 (H15a-d)"),
    ("H15c", "E14", "HABCO has higher test F1 than a generic GA wrapper, equal budget (KDD CUP 99)", "f1", +1, "paired t over seeds, Holm x4 (H15a-d)"),
    ("H15d", "E14", "HABCO has higher test F1 than using all original features (KDD CUP 99)", "f1", +1, "paired t over seeds, Holm x4 (H15a-d)"),
    ("H15e", "E14", "HABCO has the best mean test F1 of {all, MI top-k, GA, ACO-only, ABC-only, HABCO} in at least 6 of 7 classifier analogues (KDD CUP 99)", "f1", 0, "descriptive threshold: >= 6/7 of the classifiers run"),
    ("H15f", "E14", "Fewer than half of the features HABCO selects can be computed from OpenFlow-observable counters alone (median over datasets x seeds x classifiers)", "obs_share", -1, "descriptive threshold: median < 0.5"),
    ("H15g", "E14", "The CL-MLSP-style k-means detector (benign clusters, k=4, threshold fixed on its own dataset at FPR 2 %) keeps TPR >= 0.5 on at least 50 % of the ordered CROSS-dataset pairs", "tpr", 0, "descriptive threshold on pairs"),
    ("H15h", "E14", "The same detector has a HIGHER false-positive rate on another dataset than on its own in at least 75 % of the ordered pairs", "fpr", +1, "descriptive threshold on pairs"),
]
PREREG_NOTE = ("Seeds: QUICK 1..5 are PILOT seeds (the engine/detector designs were looked at on them); FULL uses seeds 101..130 that were never run before this file was written. "
               "No hypothesis, metric, direction or threshold may be changed after the FULL run starts; a deviation must be reported as such. "
               "H3b, H4 are two-sided / descriptive by design. Verdicts are produced mechanically by analyze().")


def prereg_text(mode, P):
    lines = ["PAPER 2 -- PRE-REGISTRATION OF HYPOTHESES (v2)", f"written for mode={mode}, seeds={P['seeds'][0]}..{P['seeds'][-1]} (n={len(P['seeds'])}), T={P['T']} s", "",
             PREREG_NOTE, "", "id | experiment | statement | metric | expected direction | test"]
    for i, fam, s, m, d, t in PREREG:
        lines.append(f"{i} | {fam} | {s} | {m} | {'lower' if d < 0 else 'higher' if d > 0 else 'two-sided'} | {t}")
    lines += ["", "Common rules: paired over seeds; paired t is the primary test, Wilcoxon is reported; alpha = 0.05 after Holm within the family; "
              "'SUPPORTED' needs p_holm < 0.05 AND the predicted sign; a significant opposite sign is reported as OPPOSITE; otherwise INCONCLUSIVE."]
    return "\n".join(lines)


# ====================================================================================== analysis: tables + hypotheses
def _load(out, name):
    p = os.path.join(out, "csv", f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _load_en(out, name, P):
    d = _load(out, name)
    if d is None or "T_s" not in d.columns:
        return d
    return EN.recost(d, P.get("_energy") or EN.make_params())


def verdict(row, direction):
    """direction: -1 expects diff<0, +1 expects diff>0. Uses Holm-adjusted paired-t p; Wilcoxon reported next to it."""
    if not np.isfinite(row["p_holm"]):
        return "n/a"
    if row["p_holm"] < 0.05:
        return "SUPPORTED" if np.sign(row["diff"]) == direction else "OPPOSITE (significant, other direction)"
    return "INCONCLUSIVE (not significant)"


def _hrow(hid, text, r, direction, p_holm=None):
    r = dict(r)
    if p_holm is not None:
        r["p_holm"] = p_holm
    return dict(id=hid, hypothesis=text, diff=r["diff"], ci=f"[{r['ci_lo']:.3g},{r['ci_hi']:.3g}]", dz=r["dz"], p_t=r["p_t"], p_w=r["p_w"],
                p_holm=r["p_holm"], verdict=verdict(r, direction))


def _family(frames):
    """Concatenate paired_by outputs and re-apply Holm across the whole family."""
    t = pd.concat(frames, ignore_index=True)
    if len(t):
        t["p_holm"] = holm(t["p_t"].to_numpy())
        t["p_holm_w"] = holm(t["p_w"].to_numpy())
    return t


KEY = ["goodput", "attack_pass", "delay_ms", "energy_J", "edsp", "ctrl_cpu_p95", "tcam_peak", "setup_ms", "ctrl_msgs_per_s", "det_delay_s", "ttm_s"]
ENC = ["E_total_J", "E_def_J", "E_att_J", "def_share", "att_share", "E_sec_per_event_J", "E_att_reaction_J", "E_per_bit_nJ", "E_per_pkt_mJ"]


def analyze(out, P, log=print):
    """Write summary tables + paired tests; return (hypothesis table, text blocks)."""
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    H, txt = [], {}
    nseeds = len(P["seeds"])
    e1, e2, e2b, e3, e4a, e4b, e6 = (_load(out, k) for k in ("E1", "E2", "E2b", "E3", "E4a", "E4b", "E6"))
    key_metrics = KEY
    if e1 is not None:
        summarize(e1, ["scenario", "mode"], key_metrics).to_csv(os.path.join(tdir, "E1_summary.csv"), index=False)
        rows = []
        for other in ("reactive", "proactive"):
            for m, lg in (("ctrl_cpu_p95", False), ("goodput", False), ("edsp", True), ("setup_ms", False), ("tcam_peak", False), ("attack_pass", False)):
                t = paired_by(e1, "mode", "hybrid", other, m, by=["scenario"], log=lg)
                t.insert(0, "family", f"hybrid_vs_{other}")
                rows.append(t)
        pd.concat(rows).to_csv(os.path.join(tdir, "E1_paired.csv"), index=False)
        a = paired_by(e1[e1.scenario == "ddos_spoofed"], "mode", "hybrid", "reactive", "ctrl_cpu_p95", by=["scenario"])
        b = paired_by(e1[e1.scenario == "ddos_spoofed"], "mode", "hybrid", "reactive", "goodput", by=["scenario"])
        t = _family([a, b])
        H.append(_hrow("H1a", "H1a hybrid < reactive controller CPU p95 (ddos_spoofed)", t.iloc[0], -1))
        H.append(_hrow("H1b", "H1b hybrid > reactive goodput (ddos_spoofed)", t.iloc[1], +1))
        c = paired_by(e1[e1.scenario == "unauth_scan"], "mode", "hybrid", "reactive", "ctrl_cpu_p95", by=["scenario"])
        d = paired_by(e1[e1.scenario == "unauth_bruteforce"], "mode", "hybrid", "proactive", "attack_pass", by=["scenario"])
        t = _family([c, d])
        H.append(_hrow("H1c", "H1c hybrid < reactive controller CPU p95 (unauth_scan)", t.iloc[0], -1))
        H.append(_hrow("H1d", "H1d hybrid < proactive attack traffic passed (unauth_bruteforce)", t.iloc[1], -1))
    if e2 is not None:
        summarize(e2, ["mode", "scenario", "mitigation"], key_metrics).to_csv(os.path.join(tdir, "E2_summary.csv"), index=False)
        rows = []
        for md in ("hybrid", "reactive"):
            for other in ("uniform", "meter", "acl"):
                for m, lg in (("edsp", True), ("goodput", False), ("attack_pass", False)):
                    t = paired_by(e2[e2["mode"] == md], "mitigation", "layered", other, m, by=["scenario"], log=lg)
                    t.insert(0, "family", f"{md}:layered_vs_{other}")
                    rows.append(t)
        pd.concat(rows).to_csv(os.path.join(tdir, "E2_paired.csv"), index=False)
        sub = e2[(e2["mode"] == "hybrid") & e2.scenario.isin(["ddos_spoofed", "ddos_botnet", "ddos_pulsing"])]
        t = paired_by(sub, "mitigation", "layered", "uniform", "edsp", by=["scenario"], log=True)
        for _, r in t.iterrows():
            H.append(_hrow("H2", f"H2 layered < uniform drop on log10 EDSP, hybrid, {r['scenario']} (ratio {r['ratio_a_over_b']:.3g})", r, -1))
    if e2b is not None:
        summarize(e2b, ["mode", "scenario", "guard_k"], key_metrics + ["overload_frac", "loss_mit"]).to_csv(os.path.join(tdir, "E2b_summary.csv"), index=False)
        rows = []
        for md in ("hybrid", "reactive"):
            for g in (1.5, 2.0, 3.0):
                for m, lg in (("edsp", True), ("goodput", False), ("delay_ms", False), ("attack_pass", False)):
                    t = paired_by(e2b[e2b["mode"] == md], "guard_k", g, 0.0, m, by=["scenario"], log=lg)
                    t.insert(0, "family", f"{md}:guard{g}_vs_off")
                    rows.append(t)
        pd.concat(rows).to_csv(os.path.join(tdir, "E2b_paired.csv"), index=False)
        sub = e2b[(e2b["mode"] == "hybrid") & e2b.scenario.isin(["ddos_spoofed", "ddos_botnet", "ddos_pulsing"])]
        t = paired_by(sub, "guard_k", 2.0, 0.0, "edsp", by=["scenario"], log=True)
        for _, r in t.iterrows():
            H.append(_hrow("H2b", f"H2b standing guard meter (2x) < no guard on log10 EDSP, hybrid, {r['scenario']} (ratio {r['ratio_a_over_b']:.3g})", r, -1))
        fc = paired_by(e2b[(e2b["mode"] == "hybrid") & (e2b.scenario == "flash_crowd")], "guard_k", 2.0, 0.0, "goodput", by=["scenario"])
        if len(fc):
            r = fc.iloc[0]
            txt["E2b_guard_cost_on_flash_crowd_goodput(2x minus off)"] = f"diff={r['diff']:.4f}  CI=[{r['ci_lo']:.4f},{r['ci_hi']:.4f}]  p_t={r['p_t']:.3g}"
    if e3 is not None:
        for sw, by in (("poll", ["scenario", "mode", "poll"]), ("scale", ["scenario", "mode", "scale"]), ("table", ["K", "evict"])):
            g = e3[e3["sweep"] == sw]
            if len(g):
                summarize(g, by, key_metrics + ["pin_drop_frac", "loss_ctrl", "evicted"]).to_csv(os.path.join(tdir, f"E3_{sw}_summary.csv"), index=False)
    if e4a is not None:
        summarize(e4a, ["scenario", "system"], key_metrics + ["loss_mit", "loss_over"]).to_csv(os.path.join(tdir, "E4a_summary.csv"), index=False)
        rows = []
        for a_, b_ in (("S2_sdn_nonml", "S1_paper1_like"), ("S3_sdn_ml", "S2_sdn_nonml"), ("S2_sdn_nonml", "S0_static_reactive"),
                       ("S2_sdn_nonml", "S2a_sdn_noguard"), ("S2a_sdn_noguard", "S1_paper1_like"), ("S4_oracle_bound", "S3_sdn_ml")):
            for m, lg in (("edsp", True), ("goodput", False), ("attack_pass", False), ("energy_J", False), ("delay_ms", False)):
                t = paired_by(e4a, "system", a_, b_, m, by=["scenario"], log=lg)
                t.insert(0, "family", f"{a_}_vs_{b_}")
                rows.append(t)
        pd.concat(rows).to_csv(os.path.join(tdir, "E4a_paired.csv"), index=False)
        t = paired_by(e4a, "system", "S2_sdn_nonml", "S1_paper1_like", "edsp", by=["scenario"], log=True)
        for _, r in t.iterrows():
            H.append(_hrow("H3a", f"H3a S2 (SDN-native, no ML) < S1 (Paper-1-like) on log10 EDSP, {r['scenario']} (ratio {r['ratio_a_over_b']:.3g})", r, -1))
        t = paired_by(e4a, "system", "S3_sdn_ml", "S2_sdn_nonml", "edsp", by=["scenario"], log=True)
        for _, r in t.iterrows():
            v = "ML ADDS A DETECTABLE GAIN" if (r["p_holm"] < 0.05 and r["diff"] < 0) else ("ML IS DETECTABLY WORSE" if (r["p_holm"] < 0.05 and r["diff"] > 0) else "no detectable ML gain")
            row = _hrow("H3b", f"H3b S3 (SDN+ML) vs S2 (SDN, no ML) on log10 EDSP, {r['scenario']} (ratio {r['ratio_a_over_b']:.3g})", r, -1)
            row["verdict"] = v
            H.append(row)
        piv = e4a.groupby(["scenario", "system"])["edsp"].apply(lambda s: float(np.mean(np.log10(np.maximum(s, 1e-12))))).unstack()
        if {"S0_static_reactive", "S2_sdn_nonml", "S3_sdn_ml"} <= set(piv.columns):
            sh = (piv["S0_static_reactive"] - piv["S2_sdn_nonml"]) / (piv["S0_static_reactive"] - piv["S3_sdn_ml"]).replace(0, np.nan)
            txt["E4a_share_of_total_improvement_by_SDN_nonML"] = sh.round(3).to_string()
            piv.round(3).to_csv(os.path.join(tdir, "E4a_log10_edsp_by_system.csv"))
    if e4b is not None:
        summarize(e4b, ["scenario", "intensity", "config"], key_metrics).to_csv(os.path.join(tdir, "E4b_summary.csv"), index=False)
        sh = shapley_table(e4b, boot=P["boot"])
        sh.to_csv(os.path.join(tdir, "E4b_shapley.csv"), index=False)
        if len(sh):
            txt["E4b_shapley_ALL"] = sh[sh.scenario.str.startswith("ALL")].round(4).to_string(index=False)
            for _, r in sh[sh.scenario.str.startswith("ALL")].iterrows():
                sig = (r["ci_lo"] > 0) or (r["ci_hi"] < 0)
                v = ("helps (CI excludes 0)" if r["shapley_dlog10_edsp"] > 0 else "hurts (CI excludes 0)") if sig else "no detectable effect (CI includes 0)"
                H.append(dict(id="H4", hypothesis=f"H4 Shapley effect of ML {r['component']} on EDSP ({r['scenario']}, x{r['factor_x']:.3g})", diff=r["shapley_dlog10_edsp"],
                              ci=f"[{r['ci_lo']:.3g},{r['ci_hi']:.3g}]", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan, verdict=v))
        rows = []
        for fac, (lo, hi) in {"detector": ("rule", "xgb"), "forecaster": ("ewma", "lstm"), "orchestrator": ("analytic", "ppo")}.items():
            idx = list(FACT_LEVELS).index(fac)
            d = e4b[e4b.config.str.contains(r"\+")].copy()
            d["lvl"] = d.config.str.split("+").str[idx]
            d = d.groupby(["scenario", "intensity", "seed", "lvl"], as_index=False)[["edsp", "goodput", "energy_J", "delay_ms", "attack_pass"]].mean()
            t = paired_by(d, "lvl", hi, lo, "edsp", by=["scenario", "intensity"], log=True)
            t.insert(0, "factor", fac)
            rows.append(t)
        if rows:
            pd.concat(rows).to_csv(os.path.join(tdir, "E4b_main_effects.csv"), index=False)
    if e6 is not None:
        summarize(e6, ["system", "scenario", "param", "value"], ["edsp", "goodput", "delay_ms", "attack_pass"]).to_csv(os.path.join(tdir, "E6_summary.csv"), index=False)
        rows = []
        for (scn, par, val), g in e6.groupby(["scenario", "param", "value"]):
            t = paired_by(g, "system", "S2_sdn_nonml", "S1_paper1_like", "edsp", by=["scenario"], log=True)
            t["param"], t["value"] = par, val
            rows.append(t)
        t6 = pd.concat(rows, ignore_index=True)
        t6["p_holm"] = holm(t6["p_t"].to_numpy())
        t6.to_csv(os.path.join(tdir, "E6_S2_vs_S1.csv"), index=False)
        better = ((t6["diff"] < 0) & (t6["p_holm"] < 0.05)).mean()
        worse = ((t6["diff"] > 0) & (t6["p_holm"] < 0.05)).mean()
        H.append(dict(id="H5", hypothesis=f"H5 conclusion 'S2 < S1 on EDSP' robust to assumed parameters ({len(t6)} sensitivity cells)", diff=float(better),
                      ci=f"S2 sig. better in {better:.0%}, sig. worse in {worse:.0%}", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                      verdict="ROBUST" if better >= 0.9 else ("PARTLY ROBUST" if better >= 0.5 else "NOT ROBUST")))
    for fn in (_an_E7, _an_E8, _an_E9, _an_E10, _an_E11, _an_E12, _an_E13, _an_E5, _an_E14):
        try:
            fn(out, P, H, txt, tdir)
        except Exception as e:                                                     # noqa: BLE001
            import traceback
            traceback.print_exc()
            txt[f"ERROR in {fn.__name__}"] = f"{type(e).__name__}: {e}"
    Ht = pd.DataFrame(H)
    if len(Ht):
        Ht.to_csv(os.path.join(tdir, "HYPOTHESES.csv"), index=False)
    if nseeds < 10:
        txt["WARNING"] = f"only {nseeds} seeds: Wilcoxon cannot reach p<0.05 with n<6 and all tests are under-powered; use QUICK/TEST to check the pipeline, not to conclude."
    return Ht, txt


def _an_E7(out, P, H, txt, tdir):
    d = _load_en(out, "E7", P)
    if d is None:
        return
    summarize(d, ["fleet", "lb", "order", "scenario"], KEY + ENC + ["mean_active_nodes"]).to_csv(os.path.join(tdir, "E7_summary.csv"), index=False)
    mixed = ["mixed_3eff_2leg", "mixed_2eff_3leg", "big_little"]
    sub = d[d.fleet.isin(mixed) & (d.scenario == "normal") & (d.order == "efficiency")]
    t = paired_by(sub, "lb", "proportional", "equal", "E_per_bit_nJ", by=["fleet"], log=True)
    for _, r in t.iterrows():
        H.append(_hrow("H7a", f"H7a proportional < equal split on log10 energy/bit, {r['fleet']} (ratio {r['ratio_a_over_b']:.3g})", r, -1))
    sub = d[d.fleet.isin(mixed) & (d.scenario == "normal") & (d.lb == "proportional")]
    t = paired_by(sub, "order", "efficiency", "worst", "E_per_bit_nJ", by=["fleet"], log=True)
    t.to_csv(os.path.join(tdir, "E7_order_paired.csv"), index=False)
    for _, r in t.iterrows():
        H.append(_hrow("H7b", f"H7b efficiency-first < worst-first activation on log10 energy/bit, {r['fleet']} (ratio {r['ratio_a_over_b']:.3g})", r, -1))
    pv = prefix_validation()
    pv.to_csv(os.path.join(tdir, "E7_prefix_vs_2N.csv"), index=False)
    share = float((pv.ratio <= 1.01).mean())
    per = pv.groupby("fleet").ratio.apply(lambda s_: float((s_ <= 1.01).mean()))
    txt["E7_prefix_within_1pct_of_2^N_optimum_by_fleet"] = per.round(3).to_string()
    H.append(dict(id="H7c", hypothesis=f"H7c efficiency-ordered prefix activation within 1 % of the 2^N optimum ({len(pv)} fleet x load points; worst ratio {pv.ratio.max():.3f})", diff=share,
                  ci=f"{share:.1%} of points within 1 %; by fleet: " + "; ".join(f"{k} {v:.0%}" for k, v in per.items()), dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                  verdict="VALID" if share >= 0.95 else "NOT VALID"))


def _an_E8(out, P, H, txt, tdir):
    d = _load_en(out, "E8", P)
    if d is None:
        return
    d["crypto_overhead"] = d["E_fog_dyn_cry"] / (d["E_total_J"] - d["E_fog_dyn_cry"]).clip(lower=1e-9)
    d["crypto_share_of_fog_dyn"] = d["E_fog_dyn_cry"] / (d["E_fog_dyn_ben"] + d["E_fog_dyn_cry"] + d["E_fog_dyn_atk"]).clip(lower=1e-9)
    # one summary per sweep: groupby drops rows whose key is NaN, and each sweep has its own extra key columns (auth / intensity, layers)
    parts = []
    for sw, g in d.groupby("sweep"):
        by = ["sweep", "mix", "crypto", "gamma", "scenario"] + {"bruteforce_auth": ["auth", "intensity"], "layers": ["layers"]}.get(sw, [])
        parts.append(summarize(g, by, KEY + ENC + ["crypto_overhead", "crypto_share_of_fog_dyn", "E_fog_dyn_cry"]))
    pd.concat(parts, ignore_index=True).to_csv(os.path.join(tdir, "E8_summary.csv"), index=False)
    ly = d[d.sweep == "layers"] if "layers" in d.columns else d.iloc[0:0]
    if len(ly):
        # descriptive (linear by construction, so no hypothesis): crypto energy and its share vs the number of stacked AES layers
        t = summarize(ly, ["crypto", "layers"], ["E_fog_dyn_cry", "crypto_overhead", "E_per_bit_nJ", "delay_ms", "edsp"])
        for cr, g in t.groupby("crypto"):
            base = float(g.loc[g.layers == g.layers.min(), "E_fog_dyn_cry_mean"].iloc[0])
            t.loc[g.index, "crypto_energy_x_vs_1_layer"] = g["E_fog_dyn_cry_mean"] / max(base, 1e-12)
        t.to_csv(os.path.join(tdir, "E8_multilayer_AES.csv"), index=False)
        txt["E8 multi-layer AES (CL-MLSP cost model: L stacked AES passes; ASSUMED linear)"] = t[["crypto", "layers", "crypto_energy_x_vs_1_layer", "crypto_overhead_mean", "delay_ms_mean"]].round(4).to_string(index=False)
    sc = d[d.sweep == "size_crypto"]
    sub = sc[(sc.mix == "calibrated_mix") & (sc.gamma == 0.3)]
    t = _family([paired_by(sub, "crypto", "aes128gcm_sw", "chacha20poly1305", "E_fog_dyn_cry"), paired_by(sub, "crypto", "chacha20poly1305", "aes128gcm_hw", "E_fog_dyn_cry")])
    for (_, r), nm in zip(t.iterrows(), ("sw AES > ChaCha20", "ChaCha20 > hw AES")):
        H.append(_hrow("H8a", f"H8a crypto energy {nm}", r, +1))
    sub = sc[(sc.crypto == "aes128gcm_sw") & (sc.gamma == 0.3)]
    t = paired_by(sub, "mix", "video", "telemetry", "crypto_overhead")
    if len(t):
        H.append(_hrow("H8b", "H8b relative crypto overhead (software AES): video > telemetry", t.iloc[0], +1))
    # data-size effect on energy per bit (descriptive): ratio vs gamma=0
    piv = sc[sc.crypto == "none"].groupby(["mix", "gamma"])["E_per_bit_nJ"].mean().unstack()
    txt["E8_energy_per_bit_nJ_by_mix_and_gamma(no crypto)"] = piv.round(2).to_string()


def _an_E9(out, P, H, txt, tdir):
    d = _load_en(out, "E9", P)
    if d is None:
        return
    summarize(d, ["mode", "scenario", "level", "detector"], KEY + ENC + ["E_ctrl_poll_J", "E_det_J", "E_def_J"]).to_csv(os.path.join(tdir, "E9_summary.csv"), index=False)
    sub = d[(d["mode"] == "hybrid") & (d.level == "strong")]
    EN.breakdown(sub, ["scenario", "detector"]).to_csv(os.path.join(tdir, "E9_breakdown_hybrid_strong.csv"))
    fams = []
    for scn in ATTACKS:
        for det in ("rule", "xgb", "trust"):
            t = paired_by(sub[sub.scenario == scn], "detector", det, "none", "E_att_J", by=["scenario"])
            t.insert(1, "det", det)
            fams.append(t)
    t = _family(fams)
    t.to_csv(os.path.join(tdir, "E9_Eatt_detector_vs_none.csv"), index=False)
    for _, r in t.iterrows():
        H.append(_hrow("H9a", f"H9a E_att with {r['det']} < no detector, {r['scenario']} (hybrid, strong)", r, -1))
    # H9b: defence overhead share
    from scipy import stats as sps
    ok_all, parts = True, []
    for det in sorted(set(sub.detector) - {"none"}):
        v = sub[sub.detector == det].groupby("seed")["def_share"].mean().to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) < 2:
            continue
        hi = float(v.mean() + sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
        parts.append(f"{det}: mean {v.mean():.3f}, upper CI {hi:.3f}")
        ok_all &= hi < 0.10
    if parts:
        H.append(dict(id="H9b", hypothesis="H9b defence overhead share E_def/E_total < 10 % (hybrid, strong attacks, all detectors)", diff=np.nan, ci="; ".join(parts), dz=np.nan,
                      p_t=np.nan, p_w=np.nan, p_holm=np.nan, verdict="SUPPORTED" if ok_all else "NOT SUPPORTED"))
    # per-event numbers (descriptive) and the energy-model sensitivity: does any H9a verdict flip when ONE per-operation cost changes x0.1 / x10 ?
    base_ok = set((t.loc[(t.p_holm < 0.05) & (t["diff"] < 0)]).apply(lambda r: (r["scenario"], r["det"]), axis=1))
    rows = []
    for nm in [k for k in EN.BASE]:
        for f in (0.1, 10.0):
            dd = EN.recost(_load(out, "E9"), EN.make_params(scale={nm: f}, bench=P.get("_bench")))
            sb = dd[(dd["mode"] == "hybrid") & (dd.level == "strong")]
            fm = []
            for scn in ATTACKS:
                for det in ("rule", "xgb", "trust"):
                    tt = paired_by(sb[sb.scenario == scn], "detector", det, "none", "E_att_J", by=["scenario"])
                    tt.insert(1, "det", det)
                    fm.append(tt)
            tt = _family(fm)
            ok = set((tt.loc[(tt.p_holm < 0.05) & (tt["diff"] < 0)]).apply(lambda r: (r["scenario"], r["det"]), axis=1))
            rows.append(dict(param=nm, factor=f, n_supported=len(ok), n_flipped_vs_base=len(base_ok ^ ok)))
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(tdir, "E9_energy_model_sensitivity.csv"), index=False)
    txt["E9_H9a_sensitivity_to_per-operation_energy_costs"] = (f"baseline: {len(base_ok)} of {len(ATTACKS) * 3} detector x scenario cells supported; "
                                                              f"max flips over {len(sens)} one-at-a-time runs (x0.1 / x10): {int(sens.n_flipped_vs_base.max()) if len(sens) else 0}")


def _an_E10(out, P, H, txt, tdir):
    d = _load_en(out, "E10", P)
    if d is None:
        return
    d["log10_edsp"] = np.log10(np.maximum(d["edsp"], 1e-12))
    summarize(d, ["scenario", "condition", "op_tpr", "op_fpr"], KEY + ENC).to_csv(os.path.join(tdir, "E10_summary.csv"), index=False)
    dss = sorted({c.split(":")[0] for c in d.condition if ":" in c})
    fams = []
    for ds in dss:
        if f"{ds}:within" in set(d.condition) and f"{ds}:cross" in set(d.condition):
            t = paired_by(d, "condition", f"{ds}:cross", f"{ds}:within", "log10_edsp")
            t.insert(0, "train", ds)
            fams.append(t)
    if fams:
        t = _family(fams)
        t.to_csv(os.path.join(tdir, "E10_cross_vs_within.csv"), index=False)
        for _, r in t.iterrows():
            H.append(_hrow("H10", f"H10 detector at {r['train']}'s operating point applied across datasets vs within (log10 EDSP, mean over 6 attacks)", r, +1))
    piv = d.groupby("condition")[["log10_edsp", "E_att_J", "goodput", "attack_pass"]].mean()
    txt["E10_mean_by_condition"] = piv.round(4).to_string()


def _an_E11(out, P, H, txt, tdir):
    d = _load_en(out, "E11", P)
    if d is None:
        return
    summarize(d, ["mode", "scenario", "reconf", "poll"], KEY + ["ctrl_cpu_mean", "polls_done", "E_ctrl_poll_J", "E_total_J"]).to_csv(os.path.join(tdir, "E11_summary.csv"), index=False)
    fa, fb = [], []
    for md in ("reactive", "hybrid"):
        sub = d[(d["mode"] == md) & d.scenario.isin(ATTACKS)].copy()
        sub["cfg"] = np.where(sub.reconf == "adaptive", "adaptive", "static" + sub.poll.astype(str))
        t = paired_by(sub, "cfg", "adaptive", "static2.0", "det_delay_s", by=["mode"])
        fa.append(t)
        sub2 = d[(d["mode"] == md)].copy()
        sub2["cfg"] = np.where(sub2.reconf == "adaptive", "adaptive", "static" + sub2.poll.astype(str))
        fb.append(paired_by(sub2, "cfg", "adaptive", "static0.5", "ctrl_cpu_mean", by=["mode"]))
    t = _family(fa + fb)
    for i, (_, r) in enumerate(t.iterrows()):
        hid = "H11a" if i < len(fa) else "H11b"
        txt_ = "adaptive detects sooner than fixed 2 s polling (det_delay_s)" if hid == "H11a" else "adaptive costs less controller CPU than fixed 0.5 s polling (ctrl_cpu_mean)"
        H.append(_hrow(hid, f"{hid} {txt_}, mode={r['mode']}", r, -1))


def _an_E12(out, P, H, txt, tdir):
    d = _load_en(out, "E12", P)
    if d is None:
        return
    summarize(d, ["workload", "scenario", "system"], KEY + ENC).to_csv(os.path.join(tdir, "E12_summary.csv"), index=False)
    rows = []
    for (w, s), g in d.groupby(["workload", "scenario"]):
        t = paired_by(g, "system", "S2_sdn_nonml", "S1_paper1_like", "edsp", by=["scenario"], log=True)
        t["workload"] = w
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t["p_holm"] = holm(t["p_t"].to_numpy())
    t.to_csv(os.path.join(tdir, "E12_S2_vs_S1.csv"), index=False)
    az = t[t.workload != "synthetic"]
    if len(az):
        better = float(((az["diff"] < 0) & (az["p_holm"] < 0.05)).mean())
        worse = float(((az["diff"] > 0) & (az["p_holm"] < 0.05)).mean())
        syn = t[t.workload == "synthetic"]
        agree = float(np.mean([(np.sign(a) == np.sign(b)) for a, b in zip(az.groupby("scenario")["diff"].mean().reindex(syn.scenario).to_numpy(), syn["diff"].to_numpy())]))
        H.append(dict(id="H12", hypothesis=f"H12 S2 < S1 on EDSP under Azure workloads ({len(az)} cells; sign agrees with the synthetic workload in {agree:.0%} of scenarios)",
                      diff=better, ci=f"S2 sig. better in {better:.0%}, sig. worse in {worse:.0%}", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                      verdict="ROBUST" if better >= 0.9 else ("PARTLY ROBUST" if better >= 0.5 else "NOT ROBUST")))


def _an_E13(out, P, H, txt, tdir):
    d = _load(out, "E13")
    if d is None:
        return
    met = KEY + ["loss_poison", "poison_peak", "loss_mit", "loss_ctrl", "tp", "fn", "fp", "tn", "attack_pass"]
    m = d[d.part == "mit"]
    summarize(m, ["mode", "mitigation", "level"], met).to_csv(os.path.join(tdir, "E13_mitigation_summary.csv"), index=False)
    sy = d[d.part == "system"]
    if len(sy):
        summarize(sy, ["system"], met).to_csv(os.path.join(tdir, "E13_system_summary.csv"), index=False)
    de = d[d.part == "detector"].copy()
    if len(de):
        de["tpr"] = de["tp"] / np.maximum(de["tp"] + de["fn"], 1)
        summarize(de, ["detector", "level"], ["tpr", "det_delay_s", "ttm_s", "loss_poison", "edsp", "fp"]).to_csv(os.path.join(tdir, "E13_detector_summary.csv"), index=False)
    nom = m[m.level == "nominal"]
    a = paired_by(nom[nom["mode"] == "hybrid"], "mitigation", "layered", "none", "loss_poison", by=["level"])
    b = paired_by(nom[nom.mitigation == "layered"], "mode", "hybrid", "reactive", "ctrl_cpu_p95", by=["level"])
    c = paired_by(nom[nom.mitigation == "layered"], "mode", "proactive", "hybrid", "loss_poison", by=["level"])
    f = paired_by(sy, "system", "S2_sdn_nonml", "S1_paper1_like", "edsp", by=["level"], log=True) if len(sy) else pd.DataFrame()
    parts = [(hid, x, txtd, dr) for hid, x, txtd, dr in (
        ("H14a", a, "H14a layered < none on benign packets lost to forged bindings (hybrid, nominal)", -1),
        ("H14b", b, "H14b hybrid < reactive controller CPU p95 under identity spoofing (layered, nominal)", -1),
        ("H14c", c, "H14c proactive > hybrid on benign packets lost to forged bindings (layered, nominal)", +1),
        ("H14f", f, "H14f S2 < S1 on log10 EDSP under identity spoofing", -1)) if len(x)]
    if parts:
        t = _family([x for _, x, _, _ in parts])
        t.to_csv(os.path.join(tdir, "E13_paired.csv"), index=False)
        for k, (hid, _, txtd, dr) in enumerate(parts):
            H.append(_hrow(hid, txtd, t.iloc[k], dr))
    se = d[d.part == "sens"]
    if len(se):
        rows = []
        for (pm, ttl), g in se.groupby(["poison_max", "ttl_s"]):
            rows.append(paired_by(g, "mitigation", "layered", "none", "loss_poison", by=["poison_max", "ttl_s"]))
        t6 = pd.concat(rows, ignore_index=True)
        t6["p_holm"] = holm(t6["p_t"].to_numpy())
        t6.to_csv(os.path.join(tdir, "E13_sensitivity.csv"), index=False)
        better = float(((t6["diff"] < 0) & (t6["p_holm"] < 0.05)).mean())
        worse = float(((t6["diff"] > 0) & (t6["p_holm"] < 0.05)).mean())
        H.append(dict(id="H14d", hypothesis=f"H14d layered < none on forged-binding loss, robust to the assumed poisoning constants ({len(t6)} cells)", diff=better,
                      ci=f"layered sig. better in {better:.0%}, sig. worse in {worse:.0%}", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                      verdict="ROBUST" if better >= 0.9 else ("PARTLY ROBUST" if better >= 0.5 else "NOT ROBUST")))
    if len(de):
        nm = de[de.level == "nominal"].groupby(["detector", "seed"])["tpr"].mean().groupby("detector").median()
        lo, hi = float(nm.min()), float(nm.max())
        H.append(dict(id="H14e", hypothesis="H14e detectors trained WITHOUT identity spoofing still detect it: median window TPR " + ", ".join(f"{k}={v:.2f}" for k, v in nm.items()),
                      diff=lo, ci=f"min {lo:.2f} / max {hi:.2f}", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                      verdict="GENERALISES" if lo >= 0.5 else ("PARTLY (not all detectors)" if hi >= 0.5 else "DOES NOT GENERALISE")))
        txt["E13 detector transfer to the unseen threat"] = "median window TPR at the nominal level: " + ", ".join(f"{k}={v:.2f}" for k, v in nm.items())


def _an_E5(out, P, H, txt, tdir):
    p = os.path.join(out, "csv", "E5_cross_dataset.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    d = d[d.model == "xgboost"]
    w = d[d.setting == "within"].set_index("train")["fpr"]
    c = d[d.setting == "cross"].copy()
    if not len(c):
        return
    c["fpr_within"] = c.train.map(w)
    c["up"] = c["fpr"] > c["fpr_within"]
    share = float(c["up"].mean())
    synth = bool(d.get("synthetic_demo", pd.Series([False])).any())
    H.append(dict(id="H13", hypothesis=f"H13 cross-dataset FPR at the within-dataset threshold exceeds the within FPR ({len(c)} ordered pairs)" + ("  [SYNTHETIC DEMO DATA]" if synth else ""),
                  diff=share, ci=f"{share:.0%} of pairs", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                  verdict=("NOT TESTED (synthetic demo data)" if synth else ("SUPPORTED" if (share >= 0.75 and len(c) >= 4) else "NOT SUPPORTED"))))


def _an_E14(out, P, H, txt, tdir):
    """H15a-h. KDD CUP 99 is the paper's dataset, so H15a-e use it alone; the notebook's own datasets are reported descriptively (E14_habco_summary.csv)."""
    cdir = os.path.join(out, "csv")
    p = os.path.join(cdir, "E14_habco.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        synth = bool(d.get("synthetic_demo", pd.Series([False])).any())
        tag_ = "  [SYNTHETIC DEMO DATA]" if synth else ""
        summarize(d, ["dataset", "classifier", "method"], ["accuracy", "precision", "recall", "f1", "n_selected", "n_space", "n_original", "obs_share", "evals", "seconds"]).to_csv(
            os.path.join(tdir, "E14_habco_summary.csv"), index=False)
        k = d[d.dataset.str.startswith("kdd99")]
        if len(k) and (k.method == "habco").any():
            ref = ["aco_only", "abc_only", "ga", "all"]
            fam = _family([paired_by(k, "method", "habco", b, "f1") for b in ref])
            fam.to_csv(os.path.join(tdir, "E14_habco_paired.csv"), index=False)
            names = dict(aco_only="ACO alone on the original features", abc_only="ABC alone (mapping, no subset search)", ga="a generic GA wrapper", all="all original features")
            for i, (hid, b) in enumerate(zip(("H15a", "H15b", "H15c", "H15d"), ref)):
                row = fam.iloc[i]
                h = _hrow(hid, f"{hid} HABCO > {names[b]} on test F1, equal evaluation budget (KDD CUP 99; {int(row['n'])} seeds, mean over {k.classifier.nunique()} classifier analogues){tag_}", row, +1)
                if synth:
                    h["verdict"] = "NOT TESTED (synthetic demo data)"
                H.append(h)
            cls = k[k.method.isin(("habco",) + E14_BASELINES)].groupby(["classifier", "method"]).f1.mean().unstack()
            best = (cls["habco"] >= cls.drop(columns="habco").max(axis=1) - 1e-12)
            share = float(best.mean())
            cls.round(4).to_csv(os.path.join(tdir, "E14_f1_by_classifier_kdd99.csv"))
            H.append(dict(id="H15e", hypothesis=f"H15e HABCO has the best mean test F1 in {int(best.sum())} of {len(best)} classifier analogues (KDD CUP 99; best in: {', '.join(best[best].index) or 'none'}){tag_}",
                          diff=share, ci=f"{share:.0%} of classifiers", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                          verdict="NOT TESTED (synthetic demo data)" if synth else ("SUPPORTED" if share >= 6 / 7 - 1e-9 else "NOT SUPPORTED")))
            acc = k[k.method.isin(("habco", "all"))].groupby(["classifier", "method"]).accuracy.mean().unstack() * 100
            rows = []
            for c_ in acc.index:
                rows.append(dict(classifier=c_, our_analogue=HAB.ANALOGUE_OF.get(c_, "?"), our_habco_accuracy_pct=float(acc.loc[c_, "habco"]), our_all_features_accuracy_pct=float(acc.loc[c_, "all"]),
                                 paper_habco_accuracy_pct=HAB.PAPER_TABLE3["HABCO"][HAB.PAPER_CLASSIFIERS.index(c_)],
                                 caveat="NOT a replication check: other KDD subset / split / sampling, Weka replaced by analogues, ASSUMED HABCO parameters, our accuracy is on a class-balanced sample"))
            pd.DataFrame(rows).to_csv(os.path.join(tdir, "E14_habco_vs_paper_table3.csv"), index=False)
            txt["E14 HABCO vs the paper's Table 3 (descriptive only; see the caveat column in the CSV)"] = pd.DataFrame(rows).drop(columns=["our_analogue", "caveat"]).round(2).to_string(index=False)
            txt["E14 test F1 by classifier analogue, KDD CUP 99"] = cls.round(3).to_string()
        else:
            txt["E14 HABCO on KDD CUP 99"] = "NOT AVAILABLE: KDD CUP 99 was not fetched / not run -> H15a-e NOT TESTED. The notebook's own datasets are in E14_habco_summary.csv."
        hb = d[d.method == "habco"]
        if len(hb) and hb.obs_share.notna().any():
            med = float(hb.obs_share.median())
            ref_ = {m_: float(g.obs_share.median()) for m_, g in d.groupby("method") if g.obs_share.notna().any()}
            H.append(dict(id="H15f", hypothesis=f"H15f median share of HABCO-selected features computable from OpenFlow-observable counters alone = {med:.2f} (all datasets; for reference: " +
                          ", ".join(f"{m_} {v:.2f}" for m_, v in ref_.items() if m_ in ("all", "mi_topk", "ga", "aco_only", "habco")) + f"){tag_}",
                          diff=med, ci=f"median {med:.2f}", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                          verdict="NOT TESTED (synthetic demo data)" if synth else ("CONFIRMED" if med < 0.5 else "NOT CONFIRMED")))
    cp = os.path.join(cdir, "E14_cluster.csv")
    if os.path.exists(cp):
        c = pd.read_csv(cp)
        synth = bool(c.get("synthetic_demo", pd.Series([False])).any())
        tag_ = "  [SYNTHETIC DEMO DATA]" if synth else ""
        summarize(c, ["train", "test", "setting", "model"], ["f1", "tpr", "fpr", "auc"]).to_csv(os.path.join(tdir, "E14_cluster_summary.csv"), index=False)
        m = c[c.model == f"kmeans-benign-k{CLM.PRIMARY_K}"]
        mm = m.groupby(["train", "test", "setting"], as_index=False)[["tpr", "fpr", "f1", "auc"]].mean()
        cross, within = mm[mm.setting == "cross"].copy(), mm[mm.setting == "within"].set_index("train")["fpr"]
        if len(cross):
            cross["fpr_within"] = cross.train.map(within)
            s_tpr, s_fpr = float((cross.tpr >= 0.5).mean()), float((cross.fpr > cross.fpr_within).mean())
            ok = len(cross) >= 4
            H.append(dict(id="H15g", hypothesis=f"H15g CL-MLSP-style k-means detector: cross-dataset TPR >= 0.5 on {s_tpr:.0%} of {len(cross)} ordered pairs (median cross TPR {cross.tpr.median():.2f}){tag_}",
                          diff=s_tpr, ci=f"{s_tpr:.0%} of pairs", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                          verdict="NOT TESTED (synthetic demo data)" if synth else ("SUPPORTED" if (s_tpr >= 0.5 and ok) else ("NOT SUPPORTED" if ok else "INSUFFICIENT PAIRS (< 4)"))))
            H.append(dict(id="H15h", hypothesis=f"H15h CL-MLSP-style k-means detector: FPR on another dataset exceeds its FPR on its own in {s_fpr:.0%} of {len(cross)} ordered pairs (median cross FPR {cross.fpr.median():.3f}, within {within.median():.3f}){tag_}",
                          diff=s_fpr, ci=f"{s_fpr:.0%} of pairs", dz=np.nan, p_t=np.nan, p_w=np.nan, p_holm=np.nan,
                          verdict="NOT TESTED (synthetic demo data)" if synth else ("SUPPORTED" if (s_fpr >= 0.75 and ok) else ("NOT SUPPORTED" if ok else "INSUFFICIENT PAIRS (< 4)"))))
        xp = os.path.join(cdir, "E5_cross_dataset.csv")
        if os.path.exists(xp):
            x = pd.read_csv(xp)
            x = x[x.model == "xgboost"][["train", "test", "setting", "f1", "tpr", "fpr"]].rename(columns=dict(f1="xgb_f1", tpr="xgb_tpr", fpr="xgb_fpr"))
            cmp_ = mm.rename(columns=dict(f1="kmeans_f1", tpr="kmeans_tpr", fpr="kmeans_fpr")).merge(x, on=["train", "test", "setting"], how="left")
            cmp_.to_csv(os.path.join(tdir, "E14_cluster_vs_xgboost.csv"), index=False)
            txt["E14 CL-MLSP-style k-means detector vs the E5 XGBoost detector (same protocol; k-means mean over seeds, XGBoost one run)"] = cmp_.round(3).to_string(index=False)



# ====================================================================================== figures
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#7F7F7F", "#000000"]


DET_COLOR = {"none": "#7F7F7F", "rule": "#0072B2", "xgb": "#E69F00", "trust": "#009E73", "emu_within": "#CC79A7", "emu_cross": "#D55E00"}


def _short(s):
    return str(s).replace("ddos_", "").replace("unauth_", "u:")


def make_figures(out, P, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 160})
    made = []

    def save(fig, name):
        p = os.path.join(fdir, name)
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        made.append(p)

    def S(name, by, metrics, en=False):
        df = _load_en(out, name, P) if en else _load(out, name)
        return None if df is None else summarize(df, by, metrics)

    def safe(fn):
        try:
            fn()
        except Exception as e:                                                    # noqa: BLE001
            import traceback
            traceback.print_exc()
            log(f"[figures] {fn.__name__} failed: {type(e).__name__}: {str(e)[:150]}")

    # ---- E1
    def f_e1():
        s = S("E1", ["scenario", "mode"], ["ctrl_cpu_p95", "tcam_peak", "setup_ms", "goodput", "attack_pass", "edsp"])
        if s is None:
            return
        fig, ax = plt.subplots(2, 3, figsize=(13, 6.2))
        titles = dict(ctrl_cpu_p95="controller CPU p95 (fraction of 1 core)", tcam_peak="flow-table occupancy (peak, fraction of K)", setup_ms="mean flow-setup latency (ms)",
                      goodput="benign goodput", attack_pass="attack traffic passed", edsp="EDSP (log scale)")
        for a, m in zip(ax.ravel(), titles):
            for i, md in enumerate(("reactive", "proactive", "hybrid")):
                g = s[s["mode"] == md].set_index("scenario").reindex(SCENARIOS_ALL)
                a.bar(np.arange(len(SCENARIOS_ALL)) + (i - 1) * 0.27, g[m + "_mean"], 0.27, yerr=g[m + "_ci95"], color=OKABE[i], label=md, capsize=1.5, lw=0)
            a.set_xticks(range(len(SCENARIOS_ALL)))
            a.set_xticklabels([_short(x) for x in SCENARIOS_ALL], rotation=35, ha="right")
            a.set_title(titles[m])
            if m in ("edsp", "tcam_peak"):
                a.set_yscale("log")
        ax[0, 0].set_ylim(-0.05, 1.45)
        ax[0, 0].legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
        fig.suptitle("E1  rule-installation mode (mean, 95% CI over seeds); u: = unauthorised access")
        fig.tight_layout()
        save(fig, "E1_modes.png")

    def f_e2():
        s = S("E2", ["mode", "scenario", "mitigation"], ["attack_pass", "goodput", "ttm_s"])
        if s is None:
            return
        mits = ["none", "uniform", "meter", "acl", "layered", "oracle"]
        scns = ["flash_crowd"] + list(ATTACKS)
        fig, ax = plt.subplots(2, 2, figsize=(12, 6.8))
        for r, md in enumerate(("hybrid", "reactive")):
            for c, (m, cm) in enumerate((("attack_pass", "viridis_r"), ("goodput", "viridis"))):
                g = s[s["mode"] == md].pivot(index="mitigation", columns="scenario", values=m + "_mean").reindex(index=mits, columns=scns)
                ax[r, c].imshow(g.to_numpy(float), cmap=cm, vmin=0, vmax=1, aspect="auto")
                ax[r, c].set_xticks(range(len(scns)))
                ax[r, c].set_xticklabels([_short(x) for x in scns], rotation=30, ha="right")
                ax[r, c].set_yticks(range(len(mits)))
                ax[r, c].set_yticklabels(mits)
                for i in range(len(mits)):
                    for j in range(len(scns)):
                        v = g.to_numpy(float)[i, j]
                        if np.isfinite(v):
                            ax[r, c].text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if (v < .5) == (cm == "viridis") else "black", fontsize=7)
                ax[r, c].set_title(f"{md}: {m}")
        fig.suptitle("E2  mitigation primitive x attack kind")
        fig.tight_layout()
        save(fig, "E2_mitigation.png")

    def f_e2b():
        s = S("E2b", ["mode", "scenario", "guard_k"], ["edsp", "goodput", "delay_ms"])
        if s is None:
            return
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
        for a, m, tt in zip(ax, ("edsp", "goodput", "delay_ms"), ("EDSP (log)", "benign goodput", "mean delay (ms, log)")):
            for i, scn in enumerate(SCENARIOS_ALL):
                g = s[(s["mode"] == "hybrid") & (s.scenario == scn)].sort_values("guard_k")
                a.errorbar(g["guard_k"], g[m + "_mean"], g[m + "_ci95"], marker="o", color=OKABE[i % 8], ls="-" if i < 8 else "--", label=_short(scn), capsize=2)
            a.set_xlabel("guard_k  (0 = no standing meter)")
            a.set_title(tt)
            if m != "goodput":
                a.set_yscale("log")
        ax[0].legend(frameon=False, fontsize=7)
        fig.suptitle("E2b  standing guard meter (hybrid mode)")
        fig.tight_layout()
        save(fig, "E2b_guard.png")

    def f_e3():
        df3 = _load(out, "E3")
        if df3 is None:
            return
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        g = summarize(df3[(df3.sweep == "poll") & (df3.scenario == "ddos_botnet")], ["mode", "poll"], ["det_delay_s", "ctrl_cpu_p95"])
        for i, md in enumerate(("reactive", "hybrid")):
            h = g[g["mode"] == md].sort_values("poll")
            ax[0].errorbar(h["poll"], h["det_delay_s_mean"], h["det_delay_s_ci95"], color=OKABE[i], marker="o", label=md, capsize=2)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("polling interval (s)")
        ax[0].set_ylabel("detection delay (s)")
        ax[0].set_title("a) polling interval vs detection delay")
        ax[0].legend(frameon=False)
        g = summarize(df3[(df3.sweep == "scale") & (df3.scenario == "ddos_spoofed")], ["mode", "scale"], ["goodput", "ctrl_cpu_p95"])
        for i, md in enumerate(("reactive", "hybrid")):
            h = g[g["mode"] == md].sort_values("scale")
            ax[1].errorbar(h["scale"], h["goodput_mean"], h["goodput_ci95"], color=OKABE[i], marker="o", label=md, capsize=2)
        ax[1].set_xscale("log")
        ax[1].set_xlabel("endpoints (network scale)")
        ax[1].set_ylabel("benign goodput")
        ax[1].set_title("b) scalability under spoofed flood")
        g = summarize(df3[df3.sweep == "table"], ["K", "evict"], ["goodput"])
        for i, ev in enumerate(("lru", "random", "none")):
            h = g[g["evict"] == ev].sort_values("K")
            ax[2].errorbar(h["K"], h["goodput_mean"], h["goodput_ci95"], color=OKABE[i], marker="o", label=ev, capsize=2)
        ax[2].set_xscale("log")
        ax[2].set_xlabel("flow-table capacity K")
        ax[2].set_ylabel("benign goodput")
        ax[2].set_title("c) table size x eviction (reactive, spoofed)")
        ax[2].legend(frameon=False, title="eviction")
        fig.suptitle("E3  control-plane limits")
        fig.tight_layout()
        save(fig, "E3_limits.png")

    def f_e4():
        s = S("E4a", ["scenario", "system"], ["edsp"])
        if s is None:
            return
        systems = list(SYSTEMS)
        fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
        w = 0.8 / len(systems)
        for i, sy in enumerate(systems):
            g = s[s.system == sy].set_index("scenario").reindex(SCENARIOS_ALL)
            ax[0].bar(np.arange(len(SCENARIOS_ALL)) + (i - (len(systems) - 1) / 2) * w, g["edsp_mean"], w, yerr=g["edsp_ci95"], color=OKABE[i], label=sy, lw=0, capsize=1)
        ax[0].set_yscale("log")
        ax[0].set_xticks(range(len(SCENARIOS_ALL)))
        ax[0].set_xticklabels([_short(x) for x in SCENARIOS_ALL], rotation=35, ha="right")
        ax[0].set_ylabel("EDSP (lower is better, log)")
        ax[0].set_title("a) system comparison")
        ax[0].legend(frameon=False, fontsize=7)
        shp = os.path.join(out, "tables", "E4b_shapley.csv")
        sh = pd.read_csv(shp) if os.path.exists(shp) else None
        if sh is not None and len(sh):
            for j, (lab, nm) in enumerate((("ALL@1.0", "strong attacks"), ("ALL@0.15", "stealthy attacks"))):
                g = sh[sh.scenario == lab].set_index("component").reindex(["detector", "forecaster", "orchestrator"])
                if g["shapley_dlog10_edsp"].isna().all():
                    continue
                y = np.arange(3) + (j - 0.5) * 0.35
                ax[1].barh(y, g["shapley_dlog10_edsp"], 0.33, xerr=[g["shapley_dlog10_edsp"] - g["ci_lo"], g["ci_hi"] - g["shapley_dlog10_edsp"]], color=OKABE[j], capsize=3, label=nm)
            ax[1].set_yticks(range(3))
            ax[1].set_yticklabels(["detector\nXGBoost vs rule", "forecaster\nLSTM vs EWMA", "orchestrator\nPPO vs analytic"])
            ax[1].axvline(0, color="k", lw=0.8)
            ax[1].legend(frameon=False)
            ax[1].set_xlabel("Shapley effect on -log10(EDSP)  (>0: ML component helps)")
            ax[1].set_title("b) ML ablation (95% bootstrap CI)")
        fig.tight_layout()
        save(fig, "E4_systems_and_ablation.png")

    def f_e5():
        p5 = os.path.join(out, "csv", "E5_cross_dataset.csv")
        if not os.path.exists(p5):
            return
        d = pd.read_csv(p5)
        names = sorted(set(d.train) | set(d.test))
        pf = os.path.join(out, "csv", "E5_perfamily.csv")
        lf = os.path.join(out, "csv", "E5_lofo.csv")
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        for a, (md, col) in zip(ax[0], (("xgboost", "f1"), ("xgboost", "fpr"))):
            M = d[d.model == md].pivot_table(index="train", columns="test", values=col).reindex(index=names, columns=names)
            vmax = 1 if col == "f1" else max(0.1, float(np.nanmax(M.to_numpy(float))))
            a.imshow(M.to_numpy(float), vmin=0, vmax=vmax, cmap="viridis" if col == "f1" else "magma_r")
            a.set_xticks(range(len(names)))
            a.set_xticklabels(names, rotation=25, ha="right")
            a.set_yticks(range(len(names)))
            a.set_yticklabels(names)
            a.set_xlabel("test set")
            a.set_ylabel("train set (threshold set here at 2 % FPR)")
            a.set_title(f"{md}: {'F1' if col == 'f1' else 'false-positive rate at the train-set threshold'}")
            for i in range(len(names)):
                for j in range(len(names)):
                    v = M.to_numpy(float)[i, j]
                    if np.isfinite(v):
                        a.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if (v < .6) == (col == "f1") else "black", fontsize=8)
        if os.path.exists(pf):
            q = pd.read_csv(pf)
            q = q[(q.kind == "TPR")]
            rows_ = [(st_, fm_, float(np.average(x.rate, weights=x.n))) for (st_, fm_), x in q.groupby(["setting", "family"])]
            g = pd.DataFrame(rows_, columns=["setting", "family", "v"]).pivot(index="family", columns="setting", values="v") if rows_ else None
            if g is not None and len(g):
                cols_ = [c for c in ("within", "cross") if c in g.columns]
                g[cols_].plot.barh(ax=ax[1, 0], color=[{"within": OKABE[0], "cross": OKABE[1]}[c] for c in cols_], width=0.75)
                ax[1, 0].set_xlim(0, 1.3)
                ax[1, 0].set_xlabel("recall at the 2 %-FPR threshold of the training dataset")
                ax[1, 0].set_ylabel("")
                ax[1, 0].set_title("per attack family: within vs cross-dataset")
                ax[1, 0].legend(frameon=False, loc="lower right")
        if os.path.exists(lf):
            l = pd.read_csv(lf)
            if len(l):
                g = l.groupby("held_out")[["recall_unseen", "recall_seen"]].mean()
                g.plot.barh(ax=ax[1, 1], color=[OKABE[3], OKABE[2]], width=0.75)
                ax[1, 1].set_xlim(0, 1.3)
                ax[1, 1].set_ylabel("")
                ax[1, 1].set_xlabel("recall")
                ax[1, 1].set_title("leave-one-family-out: unseen vs seen families")
                ax[1, 1].legend(frameon=False, loc="lower right")
        title = "E5  real-data flow detector study (OpenFlow-observable features only)"
        if "synthetic_demo" in d.columns and d["synthetic_demo"].any():
            title += "  (SYNTHETIC DEMO -- no real data)"
        fig.suptitle(title)
        fig.tight_layout()
        save(fig, "E5_real_data.png")

    def f_e5b():
        pf = os.path.join(out, "tables", "E5_family_stats.csv")
        fs = os.path.join(out, "tables", "E5_fs_study.csv")
        if not (os.path.exists(pf) or os.path.exists(fs)):
            return
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        if os.path.exists(pf):
            q = pd.read_csv(pf)
            q = q[q.pkts_nunique > 3]
            for i, col in enumerate(("pkts_med", "pkt_bytes_med")):
                g = q.pivot_table(index="family", columns="dataset", values=col)
                g.plot.bar(ax=ax[i], width=0.8, color=OKABE[:g.shape[1]])
                ax[i].set_yscale("log")
                ax[i].set_title("median packets per flow" if col == "pkts_med" else "median bytes per packet")
                ax[i].legend(frameon=False, fontsize=7)
        if os.path.exists(fs):
            f = pd.read_csv(fs)
            for k, (m, g) in enumerate(f.groupby("method")):
                ax[2].scatter(g.n_features, g.macro_f1, s=45, color=OKABE[k % 8], label=m)
            ax[2].set_xscale("log")
            ax[2].set_xlabel("# features used")
            ax[2].set_ylabel("macro-F1 (hold-out)")
            ax[2].set_title("feature selection: own ant/bee wrapper (NOT HABCO; see E14)")
            ax[2].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        save(fig, "E5_families_and_FS.png")

    # ---- E6
    def f_e6():
        p6 = os.path.join(out, "tables", "E6_S2_vs_S1.csv")
        if not os.path.exists(p6):
            return
        t = pd.read_csv(p6)
        pars = list(SENS)
        fig, ax = plt.subplots(1, len(pars), figsize=(3 * len(pars), 3.3), sharey=True)
        for a, par in zip(ax, pars):
            for i, scn in enumerate(("normal", "ddos_botnet")):
                g = t[(t.param == par) & (t.scenario == scn)].sort_values("value")
                a.plot(g["value"], g["ratio_a_over_b"], marker="o", color=OKABE[i], label=scn)
            a.axhline(1, color="k", lw=0.8)
            a.set_yscale("log")
            if (t[t.param == par]["value"] > 0).all():
                a.set_xscale("log")
            a.set_title(par)
        ax[0].set_ylabel("EDSP ratio S2 / S1  (<1: SDN-native better)")
        ax[0].legend(frameon=False)
        fig.suptitle("E6  sensitivity to assumed parameters")
        fig.tight_layout()
        save(fig, "E6_sensitivity.png")

    # ---- E7
    def f_e7():
        s = S("E7", ["fleet", "lb", "order", "scenario"], ["E_per_bit_nJ", "delay_ms", "goodput", "mean_active_nodes", "edp"], en=True)
        if s is None:
            return
        fl = list(FLEET_PRESETS)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for a, m, ttl in zip(ax[:2], ("E_per_bit_nJ", "delay_ms"), ("energy per delivered bit (nJ)", "mean delay (ms)")):
            for i, lb in enumerate(("proportional", "equal", "fill")):
                g = s[(s.lb == lb) & (s.order == "efficiency") & (s.scenario == "normal")].set_index("fleet").reindex(fl)
                a.bar(np.arange(len(fl)) + (i - 1) * 0.27, g[m + "_mean"], 0.27, yerr=g[m + "_ci95"], color=OKABE[i], label=lb, lw=0, capsize=1.5)
            a.set_xticks(range(len(fl)))
            a.set_xticklabels(fl, rotation=30, ha="right")
            a.set_title(ttl + " (normal traffic)")
            if m == "delay_ms":
                a.set_yscale("log")
        ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.3)
        ax[0].legend(frameon=False, title="load balancing", ncol=3, loc="upper left", fontsize=7)
        mixed = ["mixed_3eff_2leg", "mixed_2eff_3leg", "big_little"]
        for i, od in enumerate(("efficiency", "worst", "none")):
            g = s[(s.lb == "proportional") & (s.order == od) & (s.scenario == "normal")].set_index("fleet").reindex(mixed)
            ax[2].bar(np.arange(3) + (i - 1) * 0.27, g["E_per_bit_nJ_mean"], 0.27, yerr=g["E_per_bit_nJ_ci95"], color=OKABE[i + 3], label=od, lw=0, capsize=1.5)
        ax[2].set_xticks(range(3))
        ax[2].set_xticklabels(mixed, rotation=20, ha="right")
        ax[2].set_title("node activation order (energy per bit)")
        ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.3)
        ax[2].legend(frameon=False, title="order", ncol=3, loc="upper left", fontsize=7)
        fig.suptitle("E7  hardware heterogeneity (archetypes are ASSUMED; see ASSUMPTIONS)")
        fig.tight_layout()
        save(fig, "E7_hardware.png")

    # ---- E8
    def f_e8():
        d = _load_en(out, "E8", P)
        if d is None:
            return
        d["crypto_overhead"] = d["E_fog_dyn_cry"] / (d["E_total_J"] - d["E_fog_dyn_cry"]).clip(lower=1e-9)
        sc = d[d.sweep == "size_crypto"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        s = summarize(sc[sc.gamma == 0.3], ["mix", "crypto"], ["crypto_overhead", "E_per_bit_nJ"])
        lv = [c for c in sc.crypto.unique()]
        mixes = list(sc.mix.unique())
        for i, mx in enumerate(mixes):
            g = s[s.mix == mx].set_index("crypto").reindex(lv)
            ax[0].bar(np.arange(len(lv)) + (i - 1) * 0.27, g["crypto_overhead_mean"] * 100, 0.27, yerr=g["crypto_overhead_ci95"] * 100, color=OKABE[i], label=mx, lw=0, capsize=1.5)
        ax[0].set_xticks(range(len(lv)))
        ax[0].set_xticklabels(lv, rotation=35, ha="right")
        ax[0].set_ylabel("crypto energy / rest (%)")
        ax[0].set_title("encryption overhead (gamma 0.3)")
        ax[0].set_yscale("symlog", linthresh=0.1)
        ax[0].set_ylim(top=ax[0].get_ylim()[1] * 30)
        ax[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
        s2 = summarize(sc[sc.crypto == "none"], ["mix", "gamma"], ["E_per_bit_nJ", "goodput"])
        for i, mx in enumerate(mixes):
            g = s2[s2.mix == mx].sort_values("gamma")
            ax[1].errorbar(g["gamma"], g["E_per_bit_nJ_mean"], g["E_per_bit_nJ_ci95"], marker="o", color=OKABE[i], label=mx, capsize=2)
        ax[1].set_xlabel("gamma: byte-proportional share of the service demand")
        ax[1].set_ylabel("energy per delivered bit (nJ)")
        ax[1].set_title("data size / type vs energy per bit (no crypto)")
        ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.2)
        ax[1].legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
        bf = d[d.sweep == "bruteforce_auth"]
        if len(bf):
            s3 = summarize(bf[bf.intensity == bf.intensity.max()], ["auth", "crypto"], ["E_att_J", "attack_pass"])
            labs = sorted(set(s3.auth))
            for i, a_ in enumerate(labs):
                g = s3[s3.auth == a_].set_index("crypto").reindex(["none", "aes128gcm_hw", "aes128gcm_sw"])
                ax[2].bar(np.arange(3) + (i - 0.5) * 0.35, g["E_att_J_mean"], 0.35, yerr=g["E_att_J_ci95"], color=OKABE[i + 3], label=a_, lw=0, capsize=1.5)
            ax[2].set_xticks(range(3))
            ax[2].set_xticklabels(["none", "aes128gcm_hw", "aes128gcm_sw"], rotation=20, ha="right")
            ax[2].set_ylabel("attack-attributable energy E_att (J)")
            ax[2].set_title("brute force: cost of verifying guesses")
            ax[2].set_ylim(ax[2].get_ylim()[0], ax[2].get_ylim()[1] * 1.45)
            ax[2].legend(frameon=False, fontsize=7, title="login-check cost", loc="upper left")
        fig.suptitle("E8  data size / type and encryption overhead")
        fig.tight_layout()
        save(fig, "E8_size_crypto.png")

    def f_e8L():
        t = os.path.join(out, "tables", "E8_multilayer_AES.csv")
        if not os.path.exists(t):
            return
        d = pd.read_csv(t)
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
        for i, (cr, g) in enumerate(d.groupby("crypto")):
            ax[0].errorbar(g.layers, g.crypto_overhead_mean * 100, g.crypto_overhead_ci95 * 100, marker="o", color=OKABE[i], label=cr, capsize=2)
            ax[1].plot(g.layers, g.crypto_energy_x_vs_1_layer, marker="o", color=OKABE[i], label=cr)
        ax[0].set_xlabel("stacked AES layers L (CL-MLSP uses a primary + a secondary key)")
        ax[0].set_ylabel("crypto energy / rest (%)")
        ax[0].legend(frameon=False, fontsize=7)
        ax[1].set_xlabel("stacked AES layers L")
        for a_ in ax:
            a_.set_xticks(sorted(d.layers.unique()))
        ax[1].set_ylabel("crypto energy relative to 1 layer")
        fig.suptitle("E8  cost of multi-layer AES (L passes; cycles per byte and handshake x L -- ASSUMED cost model, linear by construction)", fontsize=9)
        fig.tight_layout()
        save(fig, "E8_multilayer_AES.png")

    # ---- E9
    def f_e9():
        d = _load_en(out, "E9", P)
        if d is None:
            return
        sub = d[(d["mode"] == "hybrid") & (d.level == "strong")]
        dets = [x for x in ("none", "rule", "xgb", "trust", "emu_within", "emu_cross") if x in set(sub.detector)]
        br = EN.breakdown(sub, ["scenario", "detector"])
        keep = ["fog crypto (benign)", "fog serving attack", "ctrl packet-in attack", "ctrl polling", "ctrl mitigation", "switch flow-mod (security)", "switch TCAM", "detector"]
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.0), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
        xs, labs = [], []
        bottom = {}
        for j, scn in enumerate(ATTACKS):
            for k, det in enumerate(dets):
                if (scn, det) not in br.index:
                    continue
                x = j * (len(dets) + 1) + k
                xs.append(x)
                labs.append(det)
                b = 0.0
                for q, name in enumerate(keep):
                    v = float(br.loc[(scn, det), name]) if name in br.columns else 0.0
                    ax[0].bar(x, v, 0.85, bottom=b, color=OKABE[q % 8], label=name if (j == 0 and k == 0) else None, lw=0)
                    b += v
        ax[0].set_xticks(xs)
        ax[0].set_xticklabels(labs, rotation=90, fontsize=6)
        for j, scn in enumerate(ATTACKS):
            ax[0].text(j * (len(dets) + 1) + (len(dets) - 1) / 2, -0.30, _short(scn), ha="center", fontsize=8, transform=ax[0].get_xaxis_transform())
        ax[0].set_ylabel("security-attributable energy per episode (J)")
        ax[0].set_title("a) where the security joules go (hybrid, strong attacks)")
        ax[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
        s = summarize(sub, ["scenario", "detector"], ["E_def_J", "E_att_J", "E_sec_per_event_J", "E_att_reaction_J"])
        for i, det in enumerate(dets):
            g = s[s.detector == det]
            ax[1].scatter(g["E_def_J_mean"], g["E_att_J_mean"], s=40, color=DET_COLOR.get(det, "k"), label=det)
        ax[1].set_xscale("symlog", linthresh=1e-2)
        ax[1].set_yscale("symlog", linthresh=1e-2)
        ax[1].set_xlabel("E_def: cost of defending (J)")
        ax[1].set_ylabel("E_att: cost of being attacked (J)")
        ax[1].set_title("b) defence vs attack energy")
        ax[1].legend(frameon=False, fontsize=7)
        g = s[s.detector != "none"].pivot_table(index="scenario", columns="detector", values="E_sec_per_event_J_mean").reindex(ATTACKS)
        g = g[[c for c in dets if c in g.columns]]
        g.plot.bar(ax=ax[2], width=0.8, color=[DET_COLOR.get(c, "k") for c in g.columns])
        ax[2].set_xticklabels([_short(x) for x in ATTACKS], rotation=35, ha="right")
        ax[2].set_ylabel("security energy per mitigation event (J)")
        ax[2].set_title("c) energy per security event")
        ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.25)
        ax[2].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
        fig.suptitle("E9  security-aware energy accounting (per-operation costs ASSUMED / host-measured; sweeps in tables/E9_energy_model_sensitivity.csv)")
        fig.tight_layout()
        save(fig, "E9_security_energy.png")

    # ---- E10
    def f_e10():
        d = _load_en(out, "E10", P)
        if d is None:
            return
        d["log10_edsp"] = np.log10(np.maximum(d["edsp"], 1e-12))
        s = summarize(d, ["condition"], ["log10_edsp", "E_att_J", "goodput", "attack_pass"]).sort_values("log10_edsp_mean")
        fig, ax = plt.subplots(1, 2, figsize=(13, max(4, 0.32 * len(s) + 1.5)))
        y = np.arange(len(s))
        ax[0].barh(y, s["log10_edsp_mean"], xerr=s["log10_edsp_ci95"], color=[OKABE[1] if ":cross" in c else OKABE[0] if ":within" in c else OKABE[6] for c in s.condition], lw=0, capsize=2)
        ax[0].set_yticks(y)
        ax[0].set_yticklabels(s.condition, fontsize=7)
        ax[0].set_xlabel("mean log10 EDSP over the 6 attack scenarios (lower is better)")
        ax[0].set_title("a) detector operating point -> energy-delay-security product")
        ax[1].barh(y + 0.19, s["attack_pass_mean"], 0.36, xerr=s["attack_pass_ci95"], color=OKABE[3], lw=0, capsize=2, label="attack traffic passed")
        ax[1].barh(y - 0.19, 1 - s["goodput_mean"], 0.36, xerr=s["goodput_ci95"], color=OKABE[2], lw=0, capsize=2, label="benign traffic lost (1 - goodput)")
        ax[1].set_yticks(y)
        ax[1].set_yticklabels([])
        ax[1].set_xlabel("fraction")
        ax[1].set_title("b) what the operating point costs in traffic terms")
        ax[1].legend(frameon=False, fontsize=7, loc="lower right")
        fig.suptitle("E10  real-data operating points (blue: within dataset, orange: cross dataset) driving the simulator")
        fig.tight_layout()
        save(fig, "E10_real_to_joules.png")

    # ---- E11
    def f_e11():
        d = _load_en(out, "E11", P)
        if d is None:
            return
        d = d.copy()
        d["cfg"] = np.where(d.reconf == "adaptive", "adaptive", "static " + d.poll.astype(str) + " s")
        att = d[d.scenario.isin(ATTACKS)]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for j, md in enumerate(("reactive", "hybrid")):
            s = summarize(att[att["mode"] == md], ["cfg"], ["det_delay_s", "ctrl_cpu_mean", "E_ctrl_poll_J"])
            s2 = summarize(d[d["mode"] == md], ["cfg"], ["ctrl_cpu_mean"])
            for i, c in enumerate(s.cfg):
                x = float(s2.set_index("cfg").loc[c, "ctrl_cpu_mean_mean"])
                yv = float(s.set_index("cfg").loc[c, "det_delay_s_mean"])
                e = float(s.set_index("cfg").loc[c, "det_delay_s_ci95"])
                ax[j].errorbar(x, yv, yerr=e, marker="*" if c == "adaptive" else "o", ms=13 if c == "adaptive" else 8, color=OKABE[3] if c == "adaptive" else OKABE[0], capsize=3)
                ax[j].annotate(c, (x, yv), textcoords="offset points", xytext=(6, 4), fontsize=8)
            ax[j].set_xlabel("mean controller CPU (fraction of 1 core)")
            ax[j].set_ylabel("detection delay (s, mean over 6 attacks)")
            ax[j].set_title(f"{md} mode")
        fig.suptitle("E11  adaptive reconfiguration vs fixed polling (lower-left is better)")
        fig.tight_layout()
        save(fig, "E11_adaptive.png")

    # ---- E12
    def f_e12():
        t = os.path.join(out, "tables", "E12_S2_vs_S1.csv")
        if not os.path.exists(t):
            return
        d = pd.read_csv(t)
        ws = list(d.workload.unique())
        scs = list(d.scenario.unique())
        fig, ax = plt.subplots(figsize=(8.5, 4))
        w = 0.8 / len(ws)
        for i, wl in enumerate(ws):
            g = d[d.workload == wl].set_index("scenario").reindex(scs)
            ax.bar(np.arange(len(scs)) + (i - (len(ws) - 1) / 2) * w, g["ratio_a_over_b"], w, color=OKABE[i], label=wl, lw=0)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(scs)))
        ax.set_xticklabels([_short(s) for s in scs])
        ax.set_ylabel("EDSP ratio S2 / S1 (<1: SDN-native better)")
        ax.set_title("E12  does the S2-vs-S1 ranking survive a real workload?")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save(fig, "E12_azure_workload.png")

    def f_e13():
        t = os.path.join(out, "tables", "E13_mitigation_summary.csv")
        if not os.path.exists(t):
            return
        d = pd.read_csv(t)
        d = d[d.level == "nominal"]
        mits = ["none", "uniform", "meter", "acl", "layered", "oracle"]
        modes = ["reactive", "hybrid", "proactive"]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
        for a, (mt, ttl) in zip(ax, (("loss_poison_mean", "benign packets lost to forged bindings (share of offered)"), ("goodput_mean", "benign goodput"),
                                     ("ctrl_cpu_p95_mean", "controller CPU p95 (fraction of 1 core)"))):
            w = 0.8 / len(modes)
            for i, md in enumerate(modes):
                g = d[d["mode"] == md].set_index("mitigation").reindex(mits)
                a.bar(np.arange(len(mits)) + (i - 1) * w, g[mt], w, color=OKABE[i], label=md, lw=0)
            a.set_xticks(range(len(mits)))
            a.set_xticklabels(mits, rotation=30, ha="right")
            a.set_title(ttl, fontsize=9)
        ax[0].legend(frameon=False, fontsize=8)
        fig.suptitle("E13  identity (ARP / host-binding) spoofing, nominal level: only per-port blocking removes the cause", fontsize=10)
        fig.tight_layout()
        save(fig, "E13_identity_spoofing.png")

    # ---- E14
    def f_e14():
        ph, pc = os.path.join(out, "csv", "E14_habco.csv"), os.path.join(out, "csv", "E14_cluster.csv")
        if not (os.path.exists(ph) or os.path.exists(pc)):
            return
        fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
        synth = False
        if os.path.exists(ph):
            d = pd.read_csv(ph)
            synth = bool(d.get("synthetic_demo", pd.Series([False])).any())
            k = d[d.dataset.str.startswith("kdd99")]
            if not len(k):
                k = d[d.dataset == d.dataset.iloc[0]]
            meths = [m_ for m_ in ("all", "mi_topk", "random_k", "ga", "aco_only", "abc_only", "habco", "habco_wide") if m_ in set(k.method)]
            cls = [c_ for c_ in HAB.PAPER_CLASSIFIERS if c_ in set(k.classifier)]
            w = 0.8 / max(len(meths), 1)
            for i, m_ in enumerate(meths):
                g = k[k.method == m_].groupby(["classifier", "seed"]).f1.mean().groupby("classifier").mean().reindex(cls)
                ax[0].bar(np.arange(len(cls)) + (i - len(meths) / 2 + 0.5) * w, g.values, w, label=m_, color=OKABE[i % 8], lw=0)
            ax[0].set_xticks(range(len(cls)))
            ax[0].set_xticklabels(cls, rotation=30, ha="right")
            ax[0].set_ylabel("test F1 (mean over seeds)")
            ax[0].set_title(f"HABCO vs ablations / baselines, equal budget ({k.dataset.iloc[0]})", fontsize=9)
            ax[0].set_ylim(0, 1.22)
            ax[0].legend(frameon=False, fontsize=6.5, ncol=4, loc="upper center")
            g = d.groupby("method").agg(n=("n_selected", "median"), tot=("n_space", "median"), obs=("obs_share", "median")).reindex(meths)
            ax[1].scatter(g.n, g.obs, s=70, c=[OKABE[i % 8] for i in range(len(g))])
            for m_, r in g.iterrows():
                ax[1].annotate(m_, (r.n, r.obs), fontsize=7, xytext=(4, 3), textcoords="offset points")
            ax[1].axhline(0.5, color="#7F7F7F", lw=0.8, ls=":")
            ax[1].set_xlabel("# selected features (median)")
            ax[1].set_ylabel("share computable from OpenFlow counters")
            ax[1].set_title("what each selector keeps (all datasets)", fontsize=9)
        if os.path.exists(pc):
            c = pd.read_csv(pc)
            m = c[c.model == f"kmeans-benign-k{CLM.PRIMARY_K}"].groupby(["train", "test", "setting"], as_index=False)[["tpr", "fpr"]].mean()
            xp = os.path.join(out, "csv", "E5_cross_dataset.csv")
            xs = None
            if os.path.exists(xp):
                x = pd.read_csv(xp)
                xs = x[x.model == "xgboost"]
            for st, mk_ in (("within", "o"), ("cross", "^")):
                g = m[m.setting == st]
                ax[2].scatter(g.fpr, g.tpr, marker=mk_, s=55, color=OKABE[0], label=f"k-means (CL-MLSP idea), {st}")
                if xs is not None:
                    q = xs[xs.setting == st]
                    ax[2].scatter(q.fpr, q.tpr, marker=mk_, s=55, color=OKABE[3], label=f"XGBoost (E5), {st}")
            ax[2].axvline(0.02, color="#7F7F7F", lw=0.8, ls=":")
            ax[2].set_xlabel("false-positive rate")
            ax[2].set_ylabel("true-positive rate")
            ax[2].set_title("threshold fixed on own dataset (FPR 2 %): within vs cross", fontsize=9)
            ax[2].legend(frameon=False, fontsize=6.5)
        fig.suptitle("E14  the two papers on real data: HABCO re-implemented from its text, and the CL-MLSP clustering idea" + ("   (SYNTHETIC DEMO -- no real data)" if synth else ""), fontsize=10)
        fig.tight_layout()
        save(fig, "E14_papers.png")

    for fn in (f_e1, f_e2, f_e2b, f_e3, f_e4, f_e5, f_e5b, f_e6, f_e7, f_e8, f_e9, f_e10, f_e11, f_e12, f_e13, f_e14, f_e8L):
        safe(fn)
    log(f"[figures] {len(made)} figures -> {fdir}")
    return made


# ====================================================================================== stages: P, bench, real-data studies, calibration, Azure, pre-registration
def make_P(root, mode, data_mode=None, synthetic=False):
    """P = simulation preset + Drive paths. Results go to <root>/results/<MODE>_data-<tag> so QUICK and FULL never overwrite each other."""
    data_mode = data_mode or mode
    P = dict(PRESETS[mode])
    paths = DATA2.paths(root, data_mode)
    P.update(paths)
    P["mode"], P["data_mode"], P["synthetic"] = mode, data_mode, bool(synthetic)
    P["res"] = os.path.join(root, "results", f"{mode}_data-{paths['tag']}")
    for sub in ("csv", "tables", "figures", "ml", "report"):
        os.makedirs(os.path.join(P["res"], sub), exist_ok=True)
    P["_classes"], P["_attack"], P["_unauth"] = DEFAULT_CLASSES, DEFAULT_ATTACK, UNAUTH_DEFAULTS
    P["_spoof"] = dict(SPOOF_DEFAULTS)
    P["_emu"], P["_azure"], P["_bench"], P["_energy"] = {}, None, None, None
    P["_calib_source"] = "none yet (assumed parameters)"
    P["_stages"], P["_data"] = set(), None
    P["_auto_fetch"], P["kh_slugs"] = True, {}          # set by the notebook: AUTO_FETCH and the Kaggle slugs (kagglehub.dataset_download)
    return P


def stage_bench(P, led, log=print):
    """Host micro-benchmark (crypto ns/byte, handshake, login check, detector inference). Saved on Drive; RAPL is not available on Colab."""
    path = os.path.join(P["data"], "bench.json")
    if os.path.exists(path):
        P["_bench"] = json_load(path)
        log("[bench] loaded from Drive (skip)")
    else:
        res = BENCH.run_all(quick=(P["name"] == "TEST"), log=log)
        BENCH.save(res, path)
        led.mark("bench/host", ok=True, note=res["host"].get("model", "?"))
        P["_bench"] = res
    P["_energy"] = EN.make_params(bench=P["_bench"])
    P["_stages"].add("bench")
    return P["_bench"]


def _sig(tables):
    return "|".join(f"{d}:{len(t)}" for d, t in sorted(tables.items()))


def stage_studies(P, led, log=print):
    """E5 real-data studies. Every result is cached on Drive together with a signature of the input tables (re-computed only if the data changed)."""
    out, mode = P["res"], P["data_mode"]
    cdir, tdir = os.path.join(out, "csv"), os.path.join(out, "tables")
    tables, wides, metas = DATA2.load_tables(P, mode)
    data = dict(tables=tables, wides=wides, metas=metas)
    pk_prof, pk_tab = DATA2.packet_profiles(metas)
    stats = DATA2.family_stats(tables, metas)
    gate = DATA2.schema_gate(tables, stats, expected=[d for d in DATA2.F.REGISTRY if d != "azure_functions"], metas=metas)
    stats.to_csv(os.path.join(tdir, "E5_family_stats.csv"), index=False)
    gate.to_csv(os.path.join(tdir, "E5_schema_gate.csv"), index=False)
    pk_tab.to_csv(os.path.join(tdir, "E5_packet_family_stats.csv"), index=False)
    usable = set(gate[gate.usable].dataset) if len(gate) else set()
    flowlike = dict(zip(gate.dataset, gate.rows_are_flows)) if len(gate) else {}
    use_flow = {d for d in usable if flowlike.get(d, True)}
    sig = _sig(tables) + f"#{P['data_mode']}#{P['cross_n']}"
    syn = bool(P.get("synthetic"))
    data.update(stats=stats, gate=gate, pk_prof=pk_prof, flowlike=flowlike, usable=usable, use_flow=use_flow)
    log("[data] schema gate:\n" + (gate.to_string(index=False) if len(gate) else "  (no dataset ingested yet)"))
    f_cross, f_pf = os.path.join(cdir, "E5_cross_dataset.csv"), os.path.join(cdir, "E5_perfamily.csv")
    f_lofo, f_fs = os.path.join(cdir, "E5_lofo.csv"), os.path.join(tdir, "E5_fs_study.csv")
    key = f"E5/{P['tag']}/studies"
    e = led.get(key)
    cached = bool(e and e.get("ok") and e.get("sig") == sig and all(os.path.exists(f) for f in (f_cross, f_pf, f_lofo)))
    if cached:
        log("[E5] studies cached on Drive (skip)")
        cross, perfam, lofo = (pd.read_csv(f, float_precision="round_trip") for f in (f_cross, f_pf, f_lofo))
    elif len(use_flow) >= 1:
        t0 = time.time()
        cross, perfam = DATA2.flow_study(tables, n_train=P["cross_n"], usable=use_flow)
        lofo = DATA2.lofo_study(tables, n_train=P["cross_n"], usable=use_flow)
        for df_, f in ((cross, f_cross), (perfam, f_pf), (lofo, f_lofo)):
            df_["synthetic_demo"] = syn
            df_.to_csv(f, index=False)
        led.mark(key, ok=True, sig=sig, seconds=round(time.time() - t0, 1))
        log(f"[E5] flow / leave-one-family-out studies done in {time.time() - t0:.0f}s")
    else:
        cross = perfam = lofo = pd.DataFrame()
        log("[E5] no usable flow-level dataset -> cross-dataset study NOT run (assumed parameters will be used)")
    key = f"E5/{P['tag']}/fs"
    e = led.get(key)
    if e and e.get("ok") and e.get("sig") == sig and os.path.exists(f_fs):
        log("[E5] feature-selection study cached (skip)")
    elif wides:
        t0 = time.time()
        fs, sel = DATA2.fs_study(wides, n_rows=2500 if P["name"] == "TEST" else 6000)
        if len(fs):
            fs["synthetic_demo"] = syn
            fs.to_csv(f_fs, index=False)
            json_save(sel, os.path.join(tdir, "E5_fs_selected.json"))
        led.mark(key, ok=True, sig=sig, seconds=round(time.time() - t0, 1))
        log(f"[E5] ant/bee-wrapper feature-selection baseline done in {time.time() - t0:.0f}s (the published HABCO is run in E14)")
    emu = DATA2.emu_roc(perfam) if len(perfam) else {}
    if emu:
        emu["by_train"] = DATA2.emu_roc_by_train(perfam)
    P["_emu"] = emu
    data.update(cross=cross, perfam=perfam, lofo=lofo)
    P["_data"] = data
    P["_stages"].add("studies")
    return data


def stage_calibrate(P, data, log=print):
    cal = calibration_stage(P, P["res"], {d: data["tables"][d] for d in data["use_flow"]} if data.get("tables") else {}, data.get("stats", pd.DataFrame()),
                            data.get("pk_prof"), data.get("flowlike", {}), log=log)
    P["_classes"], P["_attack"], P["_unauth"] = cal["classes"], cal["attack"], cal["unauth"]
    P["_spoof"] = cal.get("spoof") or dict(SPOOF_DEFAULTS)
    P["_calib_source"] = ("SYNTHETIC DEMO DATA -- " if P.get("synthetic") else "") + cal["source"]
    P["_stages"].add("calib")
    return cal


# ====================================================================================== E14: the two papers (HABCO, the CL-MLSP detection idea) on REAL data
E14_KDD_OBSERVABLE = ("duration", "protocol_type", "service", "src_bytes", "dst_bytes")      # ASSUMED: what an OpenFlow switch can export for a flow (counters, ip proto, port)
E14_BASELINES = ("all", "mi_topk", "ga", "aco_only", "abc_only")


def _csv_atomic(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _e14_datasets(P, data, log):
    """[dict(name, df (0/1 `attack` + features), nominal, obs, real)]: KDD CUP 99 (the paper's dataset) first, then the notebook's own wide tables."""
    pre, syn = P["e14"], bool(P.get("synthetic"))
    out, kdd, kname = [], None, "kdd99"
    if syn:
        kdd, kname = HAB.synth_kdd(pre["kdd_rows"] or 6000, 0), "kdd99_SYNTHETIC_STANDIN"
    elif P.get("_auto_fetch", True):
        try:
            kdd = HAB.load_kdd99(os.path.join(P["data"], "kdd99"), log=log)
        except Exception as e:                                                       # noqa: BLE001
            log(f"[E14] KDD CUP 99 NOT available ({type(e).__name__}: {str(e)[:160]}). H15a-e will be NOT TESTED; the study runs on the notebook's own datasets only.")
    else:
        log("[E14] automatic downloads are off -> KDD CUP 99 not fetched (H15a-e NOT TESTED).")
    if kdd is not None:
        out.append(dict(name=kname, df=kdd.drop(columns=[c for c in ("attack_type",) if c in kdd.columns]), nominal=list(HAB.KDD_NOMINAL), obs=lambda n: n in E14_KDD_OBSERVABLE, real=not syn))
    for ds, w in list((data.get("wides") or {}).items())[:pre["n_wides"]]:
        if "family" not in w.columns:
            continue
        w = w.dropna(axis=1, thresh=int(0.9 * len(w))).fillna(0)
        y = (w["family"] != "benign").astype(int)
        if y.nunique() < 2 or min(int(y.sum()), int((1 - y).sum())) < 200:
            log(f"[E14] {ds}: fewer than 200 rows in a class -> skipped for HABCO")
            continue
        feats = w.drop(columns=[c for c in ("family", "attack") if c in w.columns]).assign(attack=y.to_numpy())
        out.append(dict(name=ds, df=feats, nominal=[], obs=DATA2._is_observable, real=not syn))
    return out


def stage_papers(P, led, log=print):
    """E14 = the two papers the thesis is compared with, run on real data. Resumable: one (dataset, seed) unit = one part file + one ledger key.
    HABCO (p2_habco, from the paper's text) vs ablations / baselines under an equal evaluation budget, 7 classifier analogues of the paper's Table 2;
    CL-MLSP's detection idea (p2_clmlsp, k-means behavioural clustering) under the E5 cross-dataset protocol. A unit that fails is logged and skipped (non-fatal)."""
    out, mode, tag = P["res"], P["mode"], P["tag"]
    pre, syn = P["e14"], bool(P.get("synthetic"))
    cdir, tdir = os.path.join(out, "csv"), os.path.join(out, "tables")
    pdir = os.path.join(cdir, "E14_parts")
    for d in (cdir, tdir, pdir):
        os.makedirs(d, exist_ok=True)
    data = P.get("_data") or {}
    cfg = HAB.HabcoConfig.for_mode(P["name"])
    comp, per = HAB.paper_table3_check()
    comp.to_csv(os.path.join(tdir, "E14_paper_table3_vs_its_claims.csv"), index=False)
    per.to_csv(os.path.join(tdir, "E14_paper_table3_by_classifier.csv"), index=False)
    pd.DataFrame(HAB.PAPER_TABLE3, index=HAB.PAPER_CLASSIFIERS).T.rename_axis("method").reset_index().to_csv(os.path.join(tdir, "E14_paper_table3_as_printed.csv"), index=False)
    json_save(dict(habco_config=cfg.to_dict(), config_digest=cfg.digest(), classifiers=list(pre["classifiers"]), classifier_analogue_of={k: HAB.ANALOGUE_OF[k] for k in pre["classifiers"]},
                   seeds=list(pre["seeds"]), n_rows=pre["n_rows"], cluster_ks=list(pre["ks"]), kdd_openflow_observable_assumed=list(E14_KDD_OBSERVABLE),
                   note="every field of habco_config is ASSUMED unless the module docstring of p2_habco says the paper specifies it"), os.path.join(tdir, "E14_habco_config.json"))
    t0 = time.time()
    datasets = _e14_datasets(P, data, log)
    units = n_done = n_fail = 0
    for ds in datasets:
        sig_base = f"{cfg.digest()}|{ds['name']}|{len(ds['df'])}|{pre['n_rows']}|{','.join(pre['classifiers'])}"
        for seed in pre["seeds"]:
            units += 1
            key, part = f"E14/{mode}/{tag}/habco/{ds['name']}/{seed}", os.path.join(pdir, f"habco_{ds['name']}_{seed}.csv")
            e = led.get(key)
            if e and e.get("ok") and e.get("sig") == sig_base and os.path.exists(part):
                continue
            t1 = time.time()
            try:
                r = HAB.run_study(ds["df"], "attack", ds["name"], seed, classifiers=tuple(pre["classifiers"]), cfg=cfg, n_rows=pre["n_rows"], nominal=ds["nominal"], observable=ds["obs"])
                r["real_data"], r["synthetic_demo"] = bool(ds["real"]), syn
                _csv_atomic(r, part)
                led.mark(key, ok=True, sig=sig_base, seconds=round(time.time() - t1, 1))
                n_done += 1
                log(f"[E14] HABCO {ds['name']} seed {seed}: {len(r)} rows in {time.time() - t1:.0f}s")
            except Exception as ex:                                                  # noqa: BLE001
                n_fail += 1
                led.mark(key, ok=False, error=f"{type(ex).__name__}: {str(ex)[:200]}")
                log(f"[E14] HABCO {ds['name']} seed {seed} FAILED: {type(ex).__name__}: {str(ex)[:200]}")
    parts = sorted(glob.glob(os.path.join(pdir, "habco_*.csv")))
    cur = {os.path.basename(f) for ds in datasets for f in [f"habco_{ds['name']}_{s}.csv" for s in pre["seeds"]]}
    parts = [f for f in parts if os.path.basename(f) in cur]
    if parts:
        _csv_atomic(pd.concat([pd.read_csv(f, float_precision="round_trip") for f in parts], ignore_index=True), os.path.join(cdir, "E14_habco.csv"))
    tables, use_flow = data.get("tables") or {}, set(data.get("use_flow") or ())
    cl_units = 0
    if len(use_flow) >= 2:
        sig_c = f"{_sig(tables)}#{P['cross_n']}#{tuple(pre['ks'])}#{sorted(use_flow)}"
        for seed in pre["seeds"]:
            key, part = f"E14/{mode}/{tag}/cluster/{seed}", os.path.join(pdir, f"cluster_{seed}.csv")
            e = led.get(key)
            if e and e.get("ok") and e.get("sig") == sig_c and os.path.exists(part):
                cl_units += 1
                continue
            t1 = time.time()
            try:
                r = CLM.cluster_study(tables, usable=use_flow, n_train=P["cross_n"], seed=seed, ks=tuple(pre["ks"]))
                r["synthetic_demo"] = syn
                _csv_atomic(r, part)
                led.mark(key, ok=True, sig=sig_c, seconds=round(time.time() - t1, 1))
                cl_units += 1
                log(f"[E14] cluster detector seed {seed}: {len(r)} rows in {time.time() - t1:.0f}s")
            except Exception as ex:                                                  # noqa: BLE001
                n_fail += 1
                led.mark(key, ok=False, error=f"{type(ex).__name__}: {str(ex)[:200]}")
                log(f"[E14] cluster detector seed {seed} FAILED: {type(ex).__name__}: {str(ex)[:200]}")
        cparts = [os.path.join(pdir, f"cluster_{s}.csv") for s in pre["seeds"] if os.path.exists(os.path.join(pdir, f"cluster_{s}.csv"))]
        if cparts:
            _csv_atomic(pd.concat([pd.read_csv(f, float_precision="round_trip") for f in cparts], ignore_index=True), os.path.join(cdir, "E14_cluster.csv"))
    else:
        log("[E14] fewer than 2 usable flow-level datasets -> the cluster-detector study is NOT run")
    log(f"[E14] done: HABCO units {units} ({n_done} computed now, rest cached), cluster units {cl_units}, failed {n_fail}; {time.time() - t0:.0f}s")
    P["_stages"].add("papers")
    return dict(habco_units=units, computed=n_done, failed=n_fail, cluster_units=cl_units, datasets=[d["name"] for d in datasets])



def synth_azure(path, seed=0, n_func=400):
    """A tiny tar.xz with the documented layout of the Azure Functions 2019 day-1 file (TEST mode / unit tests ONLY; not the real trace)."""
    import io
    import tarfile
    rng = np.random.default_rng(seed)
    mins = np.arange(1, 1441)
    base = 1 + 0.6 * np.sin(2 * np.pi * mins / 1440.0) + 0.3 * np.sin(2 * np.pi * mins / 180.0)
    rows = []
    for i in range(n_func):
        trig = ["http", "timer", "queue", "event"][i % 4]
        lam = rng.lognormal(0, 1.5) * (np.ones(1440) if trig == "timer" else base)
        burst = (rng.random(1440) < 0.01) * rng.exponential(20, 1440)
        rows.append([f"o{i}", f"a{i}", f"f{i}", trig] + list(rng.poisson(np.maximum(lam + burst, 0))))
    df = pd.DataFrame(rows, columns=["HashOwner", "HashApp", "HashFunction", "Trigger"] + [str(m) for m in mins])
    buf = io.BytesIO(df.to_csv(index=False).encode())
    with tarfile.open(path, "w:xz") as tf:
        ti = tarfile.TarInfo("invocations_per_function_md.anon.d01.csv")
        ti.size = len(buf.getvalue())
        tf.addfile(ti, buf)
    return path


def stage_azure(P, led, log=print, local_tar=None):
    """Azure Functions 2019 trace -> per-trigger minute profiles (normalised to mean 1). Cached on Drive. Failure is non-fatal: E12 then has only the synthetic workload."""
    try:
        res = DATA2.azure_profiles(P, led, local_tar=local_tar, auto=P.get("_auto_fetch", True))
        P["_azure"] = res
        log("[azure] profiles: " + ", ".join(f"{k}(cv={v['cv']:.2f}, peak/mean={v['peak_to_mean']:.1f})" for k, v in res["stats"].items()))
    except Exception as e:                                                         # noqa: BLE001
        P["_azure"] = None
        log(f"[azure] NOT available ({type(e).__name__}: {str(e)[:160]}); E12 will use the synthetic workload only. Put the archive in raw_manual/azure_functions/ to retry.")
    P["_stages"].add("azure")
    return P["_azure"]


def ensure_state(P, led, local_azure_tar=None, log=print):
    """After a disconnect the kernel is empty: re-create P's derived state from what is cached on Drive (every stage is idempotent and cached)."""
    st = P["_stages"]
    if "bench" not in st:
        stage_bench(P, led, log=log)
    if "studies" not in st:
        stage_studies(P, led, log=log)
    if "calib" not in st:
        stage_calibrate(P, P["_data"], log=log)
    if "azure" not in st:
        stage_azure(P, led, log=log, local_tar=local_azure_tar)
    return P


def inputs_fingerprint(P, name):
    """Hash of everything an experiment's rows depend on besides the code. If it changes between a first run and a resume, the old rows are NOT comparable."""
    import hashlib
    parts = dict(seeds=P["seeds"], T=P["T"], classes=P["_classes"], attack=P["_attack"], unauth=P["_unauth"])
    if name in ("E9", "E10"):
        parts["emu"] = P["_emu"]
    if name == "E8":
        b = P.get("_bench") or {}
        parts["bench"] = [b.get("crypto_fit"), b.get("handshake")]
    if name == "E12":
        parts["azure"] = (P.get("_azure") or {}).get("stats")
    if name == "E13":
        parts["spoof"] = P.get("_spoof") or dict(SPOOF_DEFAULTS)
    if name in FP_EXTRA:
        parts["extra"] = FP_EXTRA[name](P)
    def rnd(o):                                   # float noise (CSV round trips, platform) must not change the fingerprint
        if isinstance(o, float):
            return round(o, 6)
        if isinstance(o, dict):
            return {str(k): rnd(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return rnd(o.item())
        return o
    return hashlib.sha1(json.dumps(rnd(parts), sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_checked(name, P, led, n_jobs=None, log=print):
    """run_experiment + (a) an input fingerprint guard so a resume can never silently mix rows made under different inputs, (b) a ledger entry."""
    out = P["res"]
    fp = inputs_fingerprint(P, name)
    key = f"fp/{P['mode']}/{P['tag']}/{name}"
    old = led.get(key)
    path = os.path.join(out, "csv", f"{name}.csv")
    if old and old.get("fp") != fp and os.path.exists(path):
        raise RuntimeError(f"{name}: the inputs changed since the first run of this experiment (calibration / operating points / bench / seeds / T). "
                           f"Rows already on Drive were made under other inputs and would be mixed with new rows. Either restore the old inputs or call "
                           f"X.reset_experiment(P, led, '{name}') to delete the old rows and recompute.")
    if not old or old.get("fp") != fp:
        led.mark(key, ok=True, fp=fp)
    cells = EXPERIMENTS[name](P)
    df = run_experiment(name, cells, P, out, os.path.join(out, "ml"), n_jobs=n_jobs, log=log, **EXP_OPTS.get(name, {}))
    led.mark(f"exp/{P['mode']}/{name}", ok=True, rows=int(len(df)), expected=int(sum(len(c.get("seeds", P["seeds"])) for c in cells)))
    return df


def reset_experiment(P, led, name):
    p = os.path.join(P["res"], "csv", f"{name}.csv")
    if os.path.exists(p):
        os.remove(p)
    led.forget(f"fp/{P['mode']}/{P['tag']}/{name}")
    led.forget(f"exp/{P['mode']}/{name}")


def write_prereg(P, root, mode, log=print):
    """Write the pre-registration ONCE to Drive; print its SHA-256. An existing file is never overwritten (that would defeat the purpose)."""
    import hashlib
    path = os.path.join(root, f"P2_PREREG_v2_{mode}.md")
    if os.path.exists(path):
        txt = open(path, encoding="utf-8").read()
        log(f"[prereg] exists: {path}  (not rewritten)")
    else:
        txt = prereg_text(mode, P)
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        log(f"[prereg] written: {path}")
    h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    log(f"[prereg] SHA-256 = {h}")
    if "H15a" not in txt:
        # An older registration file (written by notebook v3 or earlier) does not contain the E14 hypotheses. It is NOT rewritten; instead a separate,
        # dated addendum is written ONCE. Honest status: the H15 rows are registered only as of the addendum's time, and the addendum says whether any
        # E14 result already existed at that moment.
        import datetime
        apath = os.path.join(root, f"P2_PREREG_v2_{mode}_ADDENDUM_H15.md")
        if os.path.exists(apath):
            atxt = open(apath, encoding="utf-8").read()
            log(f"[prereg] addendum exists: {apath}  (not rewritten)")
        else:
            e14 = os.path.join(P["res"], "csv", "E14_habco.csv") if P.get("res") else ""
            seen = bool(e14) and os.path.exists(e14)
            al = ["PAPER 2 -- ADDENDUM TO THE PRE-REGISTRATION: E14 / H15a-h (HABCO and CL-MLSP comparison)",
                  f"written {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} for mode={mode}; the main file {os.path.basename(path)} (SHA-256 {h}) was NOT changed and does not contain these rows.",
                  ("WARNING: an E14 result file already existed when this addendum was written, so H15 are NOT pre-registered; report them as exploratory / added after the data."
                   if seen else
                   "No E14 result file existed when this addendum was written (checked on disk), so H15 are registered after the main file but before any E14 result."),
                  "", "id | experiment | statement | metric | expected direction | test"]
            for i, fam, s_, m, d, t in PREREG:
                if i.startswith("H15"):
                    al.append(f"{i} | {fam} | {s_} | {m} | {'lower' if d < 0 else 'higher' if d > 0 else 'two-sided'} | {t}")
            al += ["", "Same common rules as the main file. No hypothesis, metric, direction or threshold may be changed after the E14 results exist."]
            atxt = "\n".join(al)
            with open(apath, "w", encoding="utf-8") as f:
                f.write(atxt)
            log(f"[prereg] ADDENDUM written: {apath}")
        ah = hashlib.sha256(atxt.encode("utf-8")).hexdigest()
        log(f"[prereg] ADDENDUM SHA-256 = {ah}")
        log("[prereg] NOTE: the main registration predates E14; H15a-h are covered only by the addendum above (see its first lines for the honest status).")
    return path, h


# ====================================================================================== thesis-requirement map (printed in the notebook and in the report)
COVERAGE = [
    # requirement, where it is covered, honest status
    ("Reactive / proactive / hybrid rule installation", "E1, E2, E2b (H1a-d, H2, H2b)", "simulated, fluid model"),
    ("Flow-table and controller cost", "E1 (TCAM peak, controller CPU p95, setup latency), E3 (K x eviction, polling, scale)", "simulated; per-entry / per-packet costs are ASSUMED, swept in E6"),
    ("Attack types: DoS / DDoS, spoofing, UNAUTHORISED ACCESS (brute force, scan)", "E1-E4, E9, E10 (6 attack scenarios; unauthorised-access generators calibrated from the datasets when they are present)", "new in v2"),
    ("Spoofing as a STANDALONE attack (identity / ARP / host-binding spoofing, not only spoofed-source DDoS)", "E13 (scenario spoof_identity: forged frames punted to the controller + poisoned host bindings that misdirect a share of the victim class's traffic; modes x mitigation primitives x 3 levels, S0-S4, 3 detectors that never saw this threat, sensitivity to the poisoning constants; H14a-f)",
     "simulated; frame size / packets per frame / attacker ports from dataset 'spoofing' (spoof, MITM, ARP) rows when a flow-level dataset has them; the POISONING dynamics (poison_max, ttl, fix time) are ASSUMED and swept; MITM relaying / eavesdropping (confidentiality) is not modelled"),
    ("Cross-dataset evaluation", "E5 + E10: >= 3 real datasets when downloaded (InSDN, CIC-IoT-2023, Edge-IIoTset, MQTT-IoT-IDS2020, CICIDS2017, optionally TON_IoT)", "needs the real downloads; untested here against the real files"),
    ("ML vs non-ML", "E4a (S2 vs S3), E4b (2^3 ablation + Shapley), E9 (rule / XGBoost / trust-based)", "simulated, in-distribution training + real-data transfer in E5"),
    ("Energy per bit", "E7, E8, every energy-recosted experiment (E_per_bit_nJ)", "simulated; energy model is ASSUMED + host-measured parts"),
    ("Hardware heterogeneity", "E7: homogeneous efficient / legacy, mixed, big-little fleets x load-balancing x activation order + prefix-vs-2^N optimality check", "archetypes are ASSUMED, not product measurements"),
    ("Data size / data type", "E8: telemetry / calibrated mix / video presets x byte-proportional share gamma", "presets ASSUMED; MQTT / HTTP packet sizes from Edge-IIoTset if present"),
    ("Encryption overhead", "E8: none / ChaCha20 / AES-hw / AES-sw (work-unit model) and host-measured AES x architecture penalty {2, 8, 30}", "host measurement real; penalty ASSUMED"),
    ("Reaction time", "det_delay_s, ttm_s (E1, E3, E9, E11) and reaction-window energy E_att_reaction", "simulated"),
    ("Energy per security event", "E9: E_sec_per_event_J = security-operation joules / mitigation event; E_def vs E_att decomposition", "simulated; per-operation costs swept x0.1 / x10"),
    ("Comparison with HABCO (Sangaiah et al., Cluster Computing 2023)", "E14 (p2_habco): the paper's method RE-IMPLEMENTED FROM ITS TEXT (ABC searches a numeric-feature mapping matrix, half of the best maps + random maps are handed to ACO, which selects "
     "features on a state graph with skip edges) on KDD CUP 99 and on the notebook's own datasets; 7 classifier analogues of the paper's Table 2; ablations ABC-only / ACO-only / GA / MI / all features under an EQUAL evaluation budget; "
     "H15a-f. The paper's own Table 3 is stored and cross-checked (it contradicts the paper's claimed gains and HABCO is best in only 3 of 7 columns)",
     "PARTLY: faithful to the TEXT, not to the authors' code (none was available to us). Every parameter the paper omits (SN, ants, alpha, beta, rho, Q, iterations, D, split, KDD subset) is ASSUMED; the 7 Weka classifiers are replaced by analogues; "
     "the paper's accuracy numbers are shown for reference only and are NOT reproduced or claimed. Needs the KDD CUP 99 download on Colab (not tested here against the real file)"),
    ("Comparison with CL-MLSP (Microprocess. Microsyst. 2022)", "NUMERICAL comparison is impossible (AODV wireless sensor network in NS-2, no code / threshold / TPR / FPR, text and figures disagree). What IS tested: (i) its detection idea -- "
     "k-means behavioural clustering with 'abnormal member of its cluster = attacker' -- on real flow datasets under the E5 cross-dataset protocol (E14, H15g-h, next to the XGBoost detector); "
     "(ii) the cost of its multi-layer AES as L stacked AES passes (E8 sweep 'layers')",
     "PARTLY: the idea and the cost are applied; the protocol (AODV routing, mobility, battery model, packet-ID memory, cluster-head election) is NOT. The mapping energy / mobility / Hello distance -> flow features is ASSUMED"),
    ("Measurement methodology", "p2_bench micro-benchmark (RAPL if present, else CPU time x assumed W), operation-count accounting (p2_energy), seeds, paired tests, Holm, pre-registration with SHA-256", "RAPL is unavailable on Colab"),
    ("Dynamic reconfiguration", "E11 adaptive polling vs fixed; node orchestrator analytic vs PPO (E4b); rule-installation mode (E1)", "simulated"),
    ("Workload realism", "E12 Azure Functions 2019 trace as the benign load", "needs the trace download; untested against the real archive"),
    ("Unified framework (Collector / Energy Control / Security / Reconfiguration)", "component map printed in the notebook: modules p2_engine / p2_energy / p2_ml / p2_bench", "software architecture, not a deployed system"),
]

FRAMEWORK_MAP = [
    ("Collector", "operation counters in p2_engine (packet-ins, polls, flow-mods, TCAM entry-seconds, bytes) + p2_energy.recost + p2_bench host measurements"),
    ("Energy Control", "fog-node orchestration: Fleet (efficiency-ordered activation, load-balancing rules), forecaster (EWMA / LSTM), node policy (analytic / PPO / static)"),
    ("Security", "detectors (rule, XGBoost, trust-based sequential, emulated-from-real-data), layered mitigation (meter + ACL + guard meter), crypto / authentication cost model"),
    ("Reconfiguration", "rule-installation mode (reactive / proactive / hybrid), adaptive polling interval, flow-table size and eviction policy"),
    ("SDN controller + load balancer", "the SimPy control plane with packet-in channel, controller CPU model and the Fleet load balancer"),
]

CLMLSP_TABLE = [
    ("What it is", "CL-MLSP: clustering-based multi-layer-AES secure, energy-aware AODV routing for mobile wireless sensor networks (NS-2.35, 100 nodes)", "SDN-Fog framework (this work): flow-table, controller and fog-node energy under attack"),
    ("Layer", "network-layer routing protocol", "control plane + fog compute + data plane"),
    ("Threat", "routing attacks (sinkhole / replay); an attacker is a node with abnormal energy for its cluster", "DoS / DDoS, spoofing (source, identity), unauthorised access (scan, brute force)"),
    ("Reproducible numerically here?", "NO: no code, no detection threshold, no TPR / FPR; text and figures disagree (energy J vs W, 1110-2260 nodes vs 100 in Table 1, drop 83 / 91 / 6 % vs 2-18 % in Fig. 9)", "-"),
    ("What IS applied", "(1) the detection idea: k-means clustering of behaviour, flag the abnormal member of a cluster;  (2) the cost of multi-layer AES", "E14 (H15g-h, E14_cluster_vs_xgboost.csv);  E8 sweep 'layers' (E8_multilayer_AES.csv)"),
    ("What is NOT applied", "AODV routing, mobility, radio / battery model, cluster-head election, packet-ID memory, the paper's 'security performance %' (undefined)", "no WSN / NS-2 stage exists in this notebook"),
    ("Assumed mapping", "energy / mobility / Hello distance", "duration, packets, bytes, packet rate, packet size of a flow (the only features all datasets share)"),
    ("Qualitative comparison point", "security mechanism cost per event and detection delay", "E9 (E_def, E_sec_per_event, det_delay_s)"),
]

ASSUMPTIONS = """\
ASSUMPTIONS AND LIMITATIONS (read before quoting any number)
 1. The network is a *fluid / flow-level* simulator with a SimPy control plane, not packet-level emulation (no Mininet / OVS in this notebook).
    Absolute values (ms, W, J) depend on assumed constants; conclusions are about the relative behaviour of SDN mechanisms.
 2. Flow-setup latency, controller CPU cost per entry / packet-in, packet-in channel cap, switch-controller RTT and node wake-up time are ASSUMED;
    E6 sweeps them. If a conclusion flips inside the swept range it is not robust.
 3. Fog-node archetypes (efficient / legacy / big-little) are ASSUMED (capacity and power numbers are round archetypes, not product measurements).
    The hardware conclusions (E7) are about the SHAPE of the trade-off, not about a particular board. No power numbers for Raspberry Pi / Jetson were verified.
 4. ENERGY MODEL. Energy is computed by counting operations and re-costing them (p2_energy). Per-operation costs (controller power, switch forwarding energy,
    TCAM power, flow-mod energy, detector energy) are ASSUMED unless replaced by the host micro-benchmark; the E9 table
    'E9_energy_model_sensitivity.csv' shows whether the E9 verdicts flip when any single cost is changed by x0.1 or x10. RAPL is not available on Colab,
    so measured energy there = CPU time x an assumed incremental power.
 5. CRYPTO. The work-unit model (cycles per byte, handshake cycles) uses ASSUMED presets (none / ChaCha20 / AES-hw / AES-sw). The host-measured AES cost is
    multiplied by an ASSUMED architecture penalty (2 / 8 / 30) to represent a fog node; the penalty is not measured. The ASSUMED per-flow handshake cost
    (1.2e6 cycles, the same for every cipher preset) dominates the overhead of short IoT flows, so the three cipher presets look alike in E8 panel a;
    the host-measured levels (meas_aes128gcm_x2 / x8 / x30) show how strongly the overhead depends on that assumed cost and penalty.
 6. Detectors, LSTM and PPO are trained on data generated by this simulator (in-distribution). E5 tests detector transfer on OpenFlow-observable flow
    features of REAL datasets and E10 feeds the measured operating points (TPR / FPR, within vs cross dataset) back into the simulator. This links
    accuracy to joules but is not an end-to-end validation.
 7. Real-data caveats: dataset schemas were NOT verified against the real files in the development sandbox (it cannot reach the dataset hosts); the
    harmonisation maps documented column names with a schema gate (tables/E5_schema_gate.csv) that reports what it could and could not use. Edge-IIoTset is
    packet-level and is used only for packet-size statistics and the feature-selection study. CIC-IoT-2023 rows are windows of packets, not flows, and are
    excluded from per-flow calibration. Exported flow records split long sessions at the exporter timeout, so calibrated durations are biased low.
 8. The mapping from dataset families to simulator attack kinds (KIND_FROM_FAMILY) is an ASSUMED mapping, listed in the code.
 9. HABCO (E14, p2_habco.py) is implemented from the TEXT of Sangaiah et al. (2023): ABC over an M x D mapping matrix of the numeric features (Eq. 1-3), hand-over of the best half
    of the maps plus random maps to ACO, ACO on a state graph with skip edges (Eq. 4-7, 11). Eq. 8-10 (an image-edge formulation) are not implemented. The paper does NOT give the
    population / ant counts, abandonment limit, number of cycles, alpha, beta, rho, Q, the heuristic information, D, the train / test split, the KDD CUP 99 subset or the classifier
    hyper-parameters: all are ASSUMED (E14_habco_config.json) and are not tuned after looking at results. The seven Weka classifiers of its Table 2 are replaced by analogues
    (JRip by a depth-4 tree read as rules, CVR by regression trees, NBTree simplified); accuracy numbers are therefore not comparable with the paper's Table 3, which also
    contradicts its own claimed gains (E14_paper_table3_vs_its_claims.csv). The comparison is made under an EQUAL evaluation budget (number of classifier fits).
    CL-MLSP is an AODV / WSN protocol that cannot be re-run here: only its k-means detection idea (E14) and the cost of multi-layer AES (E8 'layers') are applied.
    The mapping energy / mobility / Hello distance -> flow features, k = 4 and the 'L stacked AES = L x cycles and handshake' cost model are ASSUMED.
10. Trust-based detector: a sequential evidence-accumulation detector written for this study; it is not a published system.
11. Azure Functions 2019 trace: used as the shape of the benign arrival process (minute-level, per trigger, normalised to mean 1), not as network traffic.
12. EDSP = EDP x (1 + attack_pass) / goodput is a composite defined in this work; its components are reported separately. E_att and E_def are
    attribution models (which operation caused the joules), not meter readings. E_att_reaction can be negative (a reactive controller can throttle a flood
    implicitly), which is why E_att is the primary metric.
13. Fog-node delay uses Paper 1's convention (a packet served in an overloaded tick gets DELAY_OVERLOAD_S = 1 s); delay is therefore very sensitive to
    the detection window. This constant is not swept.
14. DESIGN ITERATION (disclosed): QUICK seeds 1-5 are PILOT seeds; several design decisions (standing guard meter, per-class handshake fraction, the
    stealthy-intensity levels, the unauthorised-access intensity scaling) were taken after looking at them. FULL uses fresh seeds 101..130 and a
    pre-registration file (P2_PREREG_v2_*.md) written before the FULL run, whose SHA-256 is printed.
15. S1 ('Paper-1-like') is a reconstruction of Paper 1 on the closest SDN configuration (reactive installation, uniform drop, XGBoost + LSTM + PPO), not a
    re-run of Paper 1. PPO is trained for homogeneous nodes only, so E7 uses non-ML orchestration.
16. Packet-level behaviour (queueing inside switches, TCP dynamics, OVS lookup cost) is not modelled; a Mininet / OVS stage would test it.
    IDENTITY SPOOFING (E13): modelled as (i) forged ARP / host-location frames that are table-miss frames punted to the controller from n_src attacker PORTS and
    (ii) a poisoned share pz of the victim class's benign packets that is black-holed (pz relaxes toward poison_max with tau_rise_s, and decays with ttl_s, or with
    fix_s once the attacker ports are blocked). Frame size / packets per frame / ports are taken from dataset spoofing rows when available; poison_max, tau_rise_s, ttl_s,
    fix_s are ASSUMED (H14d sweeps poison_max x ttl_s). Hosts' ARP caches are assumed poisoned whatever the rule-installation mode; only per-port blocking (acl / layered /
    oracle) removes the cause. Relaying (MITM eavesdropping) and DNS spoofing are NOT modelled -- only the availability damage is measured.
17. With few seeds (QUICK = 5) tests are under-powered; only FULL (30 seeds) results should be used for claims. TEST mode runs on SYNTHETIC stand-in data and
    checks that the pipeline works; it produces no scientific result.
18. DATA SOURCES: the datasets are fetched with `kagglehub.dataset_download(<slug>)` from Kaggle mirrors whose slugs were supplied by the user. A mirror is
    not necessarily the publisher's original release (it may be a re-export, a subset or a derived version -- e.g. a 'provenance' variant of MQTT-IoT-IDS2020).
    The file layouts and column names of these mirrors were NOT inspected before the first real run; the harmonisation maps documented column names, the
    schema gate (tables/E5_schema_gate.csv) and the per-file mapping reports in data/meta/ show what was and was not understood. Cite the ORIGINAL dataset
    papers, state which mirror and which files were used, and check any dataset that the gate marks as unusable before drawing conclusions from it.
19. E14 uses KDD CUP 99 fetched through scikit-learn (10 % file, exact duplicates removed, binary attack / normal): its age, duplicates and artificial class balance are well-known
    weaknesses, so accuracy on it says little about modern SDN / IoT traffic. Which KDD columns an OpenFlow switch could export (duration, protocol, service, src / dst bytes) is ASSUMED
    (E14_KDD_OBSERVABLE); a mapped HABCO feature counts as observable only if every input it weights (|w| >= 0.1) is.
"""


# ====================================================================================== collector
def collect(out, P, mode, led=None, log=print):
    """Pre-flight checks + REPORT.txt + zip of everything needed for the paper (models and raw data excluded)."""
    import importlib
    import importlib.util
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rep = [f"PAPER 2 RESULTS REPORT   mode={mode}   data={P.get('data_mode')}   seeds={len(P['seeds'])}   T={P['T']}s   created={stamp}", "=" * 96]
    incomplete = []
    rep.append("\n1. COMPLETENESS (rows = cells x seeds)")
    post_lines = []
    for k, n in expected_rows(P).items():
        df = _load(out, k)
        got = 0 if df is None else len(df)
        if k in POSTHOC:
            post_lines.append(f"   {k:4s} expected {n:6d}  found {got:6d}  " + ("OK" if got == n else ("NOT RUN" if got == 0 else "INCOMPLETE")))
            continue
        if got != n:
            incomplete.append(k)
        rep.append(f"   {k:4s} expected {n:6d}  found {got:6d}  {'OK' if got == n else 'INCOMPLETE'}")
    if post_lines:
        rep.append("   -- post-hoc experiments (designed AFTER the FULL results of E1-E14 were seen; see P2_POSTHOC_PLAN_<MODE>.md; not part of OVERALL) --")
        rep += post_lines
    for f in ("E5_cross_dataset", "E5_perfamily", "E5_lofo", "E14_habco", "E14_cluster"):
        rep.append(f"   {f}.csv: {'present' if os.path.exists(os.path.join(out, 'csv', f + '.csv')) else 'MISSING (no usable real dataset)'}")
    nanc = []
    for k in ("E1", "E9"):
        d = _load(out, k)
        if d is not None:
            bad = d[[m for m in METRICS if m in d]].isna().mean()
            nanc += [f"{k}.{m}:{v:.0%}" for m, v in bad.items() if v > 0 and m not in ("det_delay_s", "ttm_s")]
    rep.append("   NaN in metrics (excluding det_delay_s / ttm_s, NaN when nothing is detected): " + (", ".join(nanc) or "none"))
    rep.append("\n2. DATA SOURCE")
    rep.append("   calibration: " + str(P.get("_calib_source")))
    t5 = os.path.join(out, "tables", "E5_calibration.csv")
    if os.path.exists(t5):
        rep.append("   parameters taken from data:\n" + pd.read_csv(t5).to_string(index=False))
    g5 = os.path.join(out, "tables", "E5_schema_gate.csv")
    if os.path.exists(g5):
        rep.append("   schema gate:\n" + pd.read_csv(g5).to_string(index=False))
    if P.get("synthetic"):
        rep.append("   !! the data are SYNTHETIC STAND-INS (mode TEST): NO real-data result exists in this report.")
    az = P.get("_azure")
    rep.append("   Azure trace: " + ("loaded (" + ", ".join(az["stats"]) + ")" if az else "NOT available (E12 uses the synthetic workload only)"))
    b = P.get("_bench")
    if b:
        rep.append(f"   host micro-benchmark: {b['host'].get('model', '?')}  RAPL={'yes' if b['host'].get('rapl') else 'no'}")
    if led is not None:
        st = led.status_table()
        bad = st[st.ok == False] if len(st) else st                                 # noqa: E712
        rep.append(f"   ledger: {len(st)} entries, {len(bad)} failed" + ("" if not len(bad) else "\n" + bad.to_string(index=False)))
    rep.append("\n3. LEARNED COMPONENTS (held-out)")
    mh = os.path.join(out, "tables", "ML_heldout.csv")
    if os.path.exists(mh):
        rep.append(pd.read_csv(mh).round(4).to_string(index=False))
    rep.append("\n4. HYPOTHESES (paired over seeds; Holm within family; verdicts are mechanical)")
    hp = os.path.join(out, "tables", "HYPOTHESES.csv")
    if os.path.exists(hp):
        for _, r in pd.read_csv(hp).iterrows():
            rep.append(f"   [{r['verdict']}] {r['hypothesis']}  diff={r['diff']:.4g} CI={r['ci']} p_holm={r['p_holm']}")
    rep.append("\n5. KEY TABLES")
    for nm in ("E4a_log10_edsp_by_system", "E4b_shapley", "E7_order_paired", "E9_energy_model_sensitivity", "E10_cross_vs_within", "E5_fs_study", "E13_paired", "E13_detector_summary", "E14_habco_paired", "E14_f1_by_classifier_kdd99", "E14_habco_vs_paper_table3", "E14_paper_table3_vs_its_claims", "E14_cluster_vs_xgboost", "E8_multilayer_AES"):
        p = os.path.join(out, "tables", nm + ".csv")
        if os.path.exists(p):
            rep.append(f"--- {nm}\n" + pd.read_csv(p).round(4).to_string(index=False))
    posts = [nm for nm in ("POST_VERDICTS", "POST_best_baseline", "POST_factorial", "POST_sensA_prob", "POST_sensB_prob", "POST_sensA_sobol", "POST_sensB_sobol")
             if os.path.exists(os.path.join(out, "tables", nm + ".csv"))]
    if posts:
        rep.append("\n5b. POST-HOC PROGRAMME (E15-E18; designed after the FULL E1-E14 results had been read -- see P2_POSTHOC_PLAN_<MODE>.md; verdicts are mechanical)")
        for nm in posts:
            d_ = pd.read_csv(os.path.join(out, "tables", nm + ".csv"))
            if nm == "POST_VERDICTS":
                d_ = d_.drop(columns=["statement"], errors="ignore")
            rep.append(f"--- {nm}\n" + d_.round(4).to_string(index=False))
    rep.append("\n6. THESIS-REQUIREMENT COVERAGE")
    for r_, w, s in COVERAGE:
        rep.append(f"   - {r_}\n       where: {w}\n       status: {s}")
    rep.append("\n7. FRAMEWORK COMPONENTS")
    for a, b_ in FRAMEWORK_MAP:
        rep.append(f"   {a:30s} {b_}")
    rep.append("\n" + ASSUMPTIONS)
    ver = {m: getattr(importlib.import_module(m), "__version__", "?") for m in ("numpy", "pandas", "scipy", "simpy", "xgboost", "torch", "stable_baselines3", "sklearn")
           if importlib.util.find_spec(m)}
    rep.append("\n8. ENVIRONMENT  python " + platform.python_version() + "  " + json.dumps(ver))
    rep.insert(2, "OVERALL: " + (("INCOMPLETE -- missing / short: " + ", ".join(incomplete)) if incomplete else "COMPLETE"))
    rdir = os.path.join(out, "report")
    os.makedirs(rdir, exist_ok=True)
    rp = os.path.join(rdir, "REPORT.txt")
    open(rp, "w", encoding="utf-8").write("\n".join(rep))
    base = os.path.dirname(os.path.abspath(out))
    zp = os.path.join(base, f"P2_{mode}_results_{stamp}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(out, "**", "*"), recursive=True):
            if os.path.isfile(f) and not f.endswith(".pt"):
                z.write(f, os.path.relpath(f, base))
        rootdir = os.path.dirname(base)                                          # registration / plan files live next to results/, not inside it
        for f in sorted(glob.glob(os.path.join(rootdir, f"P2_PREREG_v2_{mode}*.md")) + glob.glob(os.path.join(rootdir, f"P2_POSTHOC_PLAN_{mode}.md"))):
            z.write(f, os.path.join("docs", os.path.basename(f)))
    log("\n".join(rep[:30]))
    log(f"\n[collector] report: {rp}\n[collector] zip   : {zp}  ({os.path.getsize(zp) / 1e6:.1f} MB)  (trained models .pt and raw data excluded)")
    return zp, rp


# ====================================================================================== one call for tests / scripts (the notebook calls the same stages cell by cell)
def run_all(P, led, which=None, local_azure_tar=None, n_jobs=None, log=print):
    out = P["res"]
    stage_bench(P, led, log=log)
    data = stage_studies(P, led, log=log)
    stage_calibrate(P, data, log=log)
    stage_azure(P, led, log=log, local_tar=local_azure_tar)
    stage_papers(P, led, log=log)
    base_cfg = dict(classes=P["_classes"], attack=P["_attack"], unauth=P["_unauth"])
    train_ml(P, out, log=log, base_cfg=base_cfg)
    ml_dir = os.path.join(out, "ml")
    for k in (which or [k for k in EXPERIMENTS if k not in POSTHOC]):      # POSTHOC (E15-E18) run only from their own notebook section, after the plan file is written
        run_checked(k, P, led, n_jobs=n_jobs, log=log)
    Ht, txt = analyze(out, P, log=log)
    make_figures(out, P, log=log)
    zp, rp = collect(out, P, P["mode"], led=led, log=log)
    return data, Ht, txt, zp
