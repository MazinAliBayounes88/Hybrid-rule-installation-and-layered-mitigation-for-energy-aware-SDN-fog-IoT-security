"""Runs the shipped checks:  python tests/run_tests.py     (exit code 0 = all passed).  Needs numpy, pandas, scipy, simpy; p2_post needs matplotlib only for figures."""
import os, sys, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
bad = []
for t in ("test_golden.py", "test_baselines.py", "test_sobol.py"):
    p = os.path.join(HERE, t)
    if not os.path.exists(p):
        print("skip (not shipped):", t); continue
    t0 = time.time()
    r = subprocess.run([sys.executable, p], capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {t:22s} {time.time() - t0:5.0f}s  {tail}")
    if r.returncode:
        bad.append(t); print(r.stdout[-1500:], r.stderr[-1500:])
print("ALL TESTS PASSED" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(1 if bad else 0)
