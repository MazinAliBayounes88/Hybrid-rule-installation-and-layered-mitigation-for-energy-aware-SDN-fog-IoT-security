"""v5 engine options (per-source rate limiter, standing token bucket): invariants that must hold, plus a check that the defaults are untouched.
tests/test_regression.py proves the defaults reproduce the v1 numbers bit-for-bit; this file proves the NEW options behave as defined."""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("P2_CODE") or (lambda h, p: os.path.join(p, "code") if os.path.isdir(os.path.join(p, "code")) else p)(os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from p2_engine import run_episode
import p2_core as C

class R:                                        # same hand-set rule detector as the regression test
    def predict(self, v):
        v = np.asarray(v, float)
        with np.errstate(invalid="ignore"):
            return bool((v[0] > 2.2) or ((v[4] > 3.0) and (v[5] > 0.3)) or (v[6] > 10.0))
ML = dict(rule=R())
K = ["energy_J", "delay_ms", "edp", "edsp", "goodput", "attack_pass", "loss_ctrl", "loss_mit", "loss_over", "mean_active_nodes", "ctrl_cpu_p95", "tcam_peak"]
BASE = dict(T=120.0, mode="hybrid", detector="rule", node_policy="analytic", forecaster="ewma", guard_k=0.0)

def same(a, b, keys=K, tol=0.0):
    return all((a[k] == b[k]) or (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(b[k])) or abs(a[k] - b[k]) <= tol * max(1.0, abs(a[k])) for k in keys)

bad = 0
def check(name, ok, info=""):
    global bad
    print(("PASS " if ok else "FAIL ") + name + (("  " + info) if info else ""))
    bad += (not ok)

for scn in ("ddos_botnet", "unauth_bruteforce"):
    for mode in ("reactive", "hybrid"):
        cfg = dict(BASE, scenario=scn, mode=mode)
        acl = run_episode(dict(cfg, mitigation="acl"), 7, ML)
        rl0 = run_episode(dict(cfg, mitigation="ratelimit", rl_mult=0.0), 7, ML)
        check(f"ratelimit(rl_mult=0) == ACL bit-for-bit [{scn}, {mode}]", same(acl, rl0), f"edsp {acl['edsp']:.6f} vs {rl0['edsp']:.6f}")
        non = run_episode(dict(cfg, mitigation="none", detector="none"), 7, ML)
        rlh = run_episode(dict(cfg, mitigation="ratelimit", rl_mult=1e9), 7, ML)
        # hybrid: the data plane is identical (listed sources are not dropped).  reactive: the limiter's per-source entries sit in the same flow table as the per-flow
        # entries (like ACL entries), so a few more evictions are REAL behaviour, not a bug -> small tolerance there.
        tol = 1e-9 if mode == "hybrid" else 5e-3
        check(f"ratelimit(rl_mult=1e9) lets every attack packet through like 'none' [{scn}, {mode}]",
              abs(rlh["attack_pass"] - non["attack_pass"]) <= tol and abs(rlh["goodput"] - non["goodput"]) <= tol,
              f"attack_pass {rlh['attack_pass']:.4f} vs {non['attack_pass']:.4f}")
        mid = run_episode(dict(cfg, mitigation="ratelimit", rl_mult=2.0), 7, ML)
        check(f"ratelimit passes between ACL and none [{scn}, {mode}]", acl["attack_pass"] - 1e-9 <= mid["attack_pass"] <= non["attack_pass"] + 1e-9,
              f"acl {acl['attack_pass']:.4f} <= rl {mid['attack_pass']:.4f} <= none {non['attack_pass']:.4f}")

# spoofed floods: sources cannot be listed, so a per-source limiter does nothing
cfg = dict(BASE, scenario="ddos_spoofed", mode="reactive")
a = run_episode(dict(cfg, mitigation="ratelimit"), 3, ML); b = run_episode(dict(cfg, mitigation="none", detector="none"), 3, ML)
check("ratelimit is blind to spoofed sources (attack_pass equals 'none')", abs(a["attack_pass"] - b["attack_pass"]) < 1e-9, f"{a['attack_pass']:.4f} vs {b['attack_pass']:.4f}")

# standing token bucket
for scn in ("normal", "flash_crowd", "ddos_spoofed", "ddos_botnet"):
    cfg = dict(BASE, scenario=scn, mitigation="none", detector="none")
    off = run_episode(dict(cfg), 5, ML)
    huge = run_episode(dict(cfg, tb_k=1e9), 5, ML)
    check(f"tb_k=1e9 changes nothing in the data plane [{scn}]", same(off, huge, keys=["goodput", "attack_pass", "delay_ms", "edsp", "energy_J"]), f"edsp {off['edsp']:.5f} vs {huge['edsp']:.5f}")
cfg = dict(BASE, scenario="ddos_spoofed", mitigation="none", detector="none")
off = run_episode(cfg, 5, ML); tb = run_episode(dict(cfg, tb_k=1.5), 5, ML)
check("tb_k=1.5 cuts a spoofed flood", tb["attack_pass"] < 0.6 * off["attack_pass"], f"attack_pass {off['attack_pass']:.3f} -> {tb['attack_pass']:.3f}")
cfg = dict(BASE, scenario="flash_crowd", mitigation="none", detector="none")
off = run_episode(cfg, 5, ML); tb = run_episode(dict(cfg, tb_k=1.2), 5, ML)
check("a tight token bucket costs benign goodput in a flash crowd (collateral is modelled)", tb["goodput"] < off["goodput"] - 0.01, f"goodput {off['goodput']:.3f} -> {tb['goodput']:.3f}")
# burst depth matters: a deeper bucket lets a short burst through
cfg = dict(BASE, scenario="ddos_pulsing", mitigation="none", detector="none", tb_k=1.5)
shallow = run_episode(dict(cfg, tb_burst_s=0.25), 5, ML); deep = run_episode(dict(cfg, tb_burst_s=8.0), 5, ML)
check("deeper bucket never admits fewer attack packets than a shallow one", deep["attack_pass"] >= shallow["attack_pass"] - 1e-12, f"{shallow['attack_pass']:.4f} <= {deep['attack_pass']:.4f}")
# determinism
x = run_episode(dict(BASE, scenario="ddos_botnet", mitigation="ratelimit", tb_k=2.0), 11, ML); y = run_episode(dict(BASE, scenario="ddos_botnet", mitigation="ratelimit", tb_k=2.0), 11, ML)
check("same seed -> identical result", same(x, y))
print("ALL BASELINE TESTS PASSED" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
