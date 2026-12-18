"""The simulation engine must reproduce the REFERENCE numbers (tests/golden_engine.json, made with the first engine version) on THIS machine.
Run:  python tests/test_golden.py      (needs p2_core.py and p2_engine.py importable: run from the folder that holds them, or set P2_CODE)."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("P2_CODE") or (lambda h, p: os.path.join(p, "code") if os.path.isdir(os.path.join(p, "code")) else p)(os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import p2_engine as E

class R:
    def predict(self, v):
        v = np.asarray(v, float)
        with np.errstate(invalid="ignore"):
            return bool((v[0] > 2.2) or ((v[4] > 3.0) and (v[5] > 0.3)) or (v[6] > 10.0))

gold = json.load(open(os.path.join(HERE, "golden_engine.json")))
ml = dict(rule=R())
t0 = time.time()
n = bad = 0
for g in gold:
    r = E.run_episode(dict(g["cfg"]), g["seed"], ml)
    for k, x in g["res"].items():
        y = r[k]
        n += 1
        ok = (x is None and isinstance(y, float) and np.isnan(y)) or (x is not None and abs(float(y) - x) <= 1e-6 * max(1.0, abs(x)))
        if not ok:
            bad += 1
            if bad < 10:
                print("MISMATCH", g["cfg"]["scenario"], g["cfg"]["mode"], g["cfg"]["mitigation"], g["seed"], k, x, y)
print(f"golden: compared {n} numbers over {len(gold)} episodes in {time.time() - t0:.0f}s: {bad} mismatches")
sys.exit(1 if bad else 0)
