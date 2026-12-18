"""Re-analyse from the shipped CSVs (no simulation) and compare with the shipped tables.   python code/reanalyze.py [--verify]"""
import os, sys, json, glob, shutil, hashlib, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify():
    bad = n = 0
    for line in open(os.path.join(PKG, "MANIFEST.sha256"), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        h, rel = line.split("  ", 1)
        p = os.path.join(PKG, rel)
        n += 1
        if not os.path.exists(p) or sha(p) != h:
            bad += 1
            print("MISMATCH or MISSING:", rel)
    print(f"verified {n} files: {bad} problems")
    return bad == 0


def main():
    if "--verify" in sys.argv:
        sys.exit(0 if verify() else 1)
    cfg = json.load(open(os.path.join(PKG, "config.json")))
    mode, res = cfg["mode"], cfg["res_name"]
    import numpy as np
    import pandas as pd
    import p2_exp as X
    import p2_energy as EN
    tmp = tempfile.mkdtemp(prefix="p2_reanalysis_")
    shutil.copytree(os.path.join(PKG, "results", res), os.path.join(tmp, "results", res))
    P = X.make_P(tmp, mode, data_mode=cfg.get("data_mode", mode))
    bp = os.path.join(PKG, "state", "bench.json")
    bench = json.load(open(bp)) if os.path.exists(bp) else None
    P["_bench"] = bench
    P["_energy"] = EN.make_params(bench=bench)
    print(f"[reanalyze] mode={mode}  seeds={len(P['seeds'])}  bench={'shipped' if bench else 'NOT shipped (defaults)'}  scratch={tmp}")
    X.analyze(P["res"], P)
    post = any(os.path.exists(os.path.join(P["res"], "csv", f"E{k}.csv")) for k in (15, 16, 17, 18))
    if post:
        import p2_post as PO
        PO.analyze_posthoc(P["res"], P)
    # compare tables
    n = nd = 0
    for f in sorted(glob.glob(os.path.join(PKG, "results", res, "tables", "*.csv"))):
        g = os.path.join(P["res"], "tables", os.path.basename(f))
        if not os.path.exists(g):
            print("  not regenerated:", os.path.basename(f)); continue
        a, b = pd.read_csv(f), pd.read_csv(g)
        n += 1
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            nd += 1; print("  SHAPE/COLUMNS DIFFER:", os.path.basename(f), a.shape, b.shape); continue
        diff = False
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                ok = np.isclose(x, y, rtol=1e-7, atol=1e-9, equal_nan=True).all()
            else:
                ok = bool(((a[c] == b[c]) | (a[c].isna() & b[c].isna())).all())
            if not ok:
                diff = True; print(f"  DIFFERS: {os.path.basename(f)} column {c}")
        nd += int(diff)
    print(f"[reanalyze] {n} tables compared, {nd} differ ->", "IDENTICAL" if nd == 0 else "DIFFERENCES LISTED ABOVE")
    if nd:
        print("[reanalyze] NOTE: all 69 tables matched bit-for-bit with numpy 2.4.6 / pandas 2.2.3 / scipy 1.16.3 (see requirements-reproduce.txt).\n"
              "            With much newer numpy / pandas, only the p-values of the descriptive Wilcoxon tests (columns p_w, p_holm_w, p_wilcoxon_descriptive, all around 1e-6)\n"
              "            were seen to move; verdict columns were identical. Check which columns differ before worrying; see README section 12.")
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if nd == 0 else 1)


if __name__ == "__main__":
    main()
