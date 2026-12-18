"""
p2_repro.py (v5) -- reproducibility package.

Builds ONE zip that a reviewer or a colleague can unpack and check:
    code/          the exact modules that produced the numbers (+ reanalyze.py)
    tests/         golden-number test of the engine, baseline invariants, Sobol'/Saltelli check (when the notebook wrote them)
    results/       CSVs, tables, LaTeX, figures, report of this mode
    docs/          registration, addendum, post-hoc plan, data links
    state/         the host micro-benchmark (bench.json) and calibration.json that the energy model and the generators used
    provenance/    what was ingested from which dataset mirror (mapping reports), Kaggle slugs
    environment.json, requirements.txt, config.json, MANIFEST.sha256, README.md, CITATION.cff, .zenodo.json, LICENSE_CHOICE.md, Makefile

WHAT IS AND IS NOT REPRODUCIBLE FROM IT (written into README.md as well)
  level 1  verify    : every file hash in MANIFEST.sha256 matches                                         -> bit-exact, any machine
  level 2  re-analyse: `python code/reanalyze.py` recomputes the summary tables / hypothesis verdicts / post-hoc tables from the shipped CSVs and compares them
                       with the shipped ones                                                              -> numerically identical (tested on the FULL results: 0 verdict changes)
  level 3  re-simulate: re-running the experiments needs (a) the same code, (b) the trained models (excluded: .pt files, retrained from seeds but torch/CPU dependent) and
                       (c) the raw datasets (excluded: licences; fetched with kagglehub from the mirrors listed in provenance/).  The simulator itself is deterministic per
                       (cell, seed); tests/test_golden.py checks that on the machine at hand.
  NOT shipped: raw datasets, model weights, any credential.   NO DOI is created here: that is a human step (see README.md).
"""
import os
import sys
import json
import time
import glob
import shutil
import hashlib
import zipfile
import platform
import datetime
import importlib
import importlib.util

CODE_FILES = ["p2_core.py", "p2_energy.py", "p2_bench.py", "p2_ckpt.py", "p2_fetch.py", "p2_data2.py", "p2_ml.py", "p2_engine.py", "p2_habco.py", "p2_clmlsp.py",
              "p2_exp.py", "p2_post.py", "p2_repro.py", "p2_osken_app.py", "p2_mininet.py"]
SHIPPED_TESTS = ["run_tests.py", "test_golden.py", "test_baselines.py", "test_sobol.py", "golden_engine.json"]
PKGS = ["numpy", "pandas", "scipy", "simpy", "xgboost", "torch", "stable_baselines3", "sklearn", "matplotlib", "kagglehub", "pyarrow", "os_ken", "mininet"]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _versions():
    out = {}
    for m in PKGS:
        try:
            if importlib.util.find_spec(m) is None:
                continue
            mod = importlib.import_module(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:                                                                    # noqa: BLE001
            out[m] = "import failed"
    return out


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items() if not str(k).startswith("_data")}
    if isinstance(o, (list, tuple, set)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (int, float, str, bool)) or o is None:
        return o
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except Exception:                                                                        # noqa: BLE001
        pass
    return str(o)


README = """# Paper 2 -- reproducibility package ({mode})

Created {stamp} by `p2_repro.py` (notebook v5).  Title, authors, licence and DOI are NOT filled in: they are the authors' decisions (see "Before you publish this").

## What is inside
| folder / file | content |
|---|---|
| `code/` | the simulator, estimators and notebook modules that produced the numbers; `reanalyze.py` |
| `tests/` | `run_tests.py` -> golden-number test of the engine (108 episodes, 3132 numbers), invariants of the new baselines, Sobol'/Saltelli check on a known function |
| `results/{res}/` | `csv/` raw per-(cell, seed) results, `tables/`, `latex/` (booktabs tables), `figures/`, `report/REPORT.txt` |
| `docs/` | registration file(s) with their SHA-256, the post-hoc plan, data links |
| `state/` | `bench.json` (host micro-benchmark behind the energy model) and `calibration.json` (parameters taken from real datasets) |
| `provenance/` | per-dataset mapping reports and the Kaggle mirror slugs that were used |
| `MANIFEST.sha256` | SHA-256 of every file in this package (`python code/reanalyze.py --verify`) |
| `environment.json`, `requirements.txt` | Python / OS / package versions of the machine that built this package |

## Three levels of reproduction
1. **Verify** (seconds, any machine): `python code/reanalyze.py --verify` recomputes every hash in `MANIFEST.sha256`.
2. **Re-analyse** (minutes, no GPU, no datasets): `python code/reanalyze.py` re-computes the summary tables, the {nhyp} hypothesis verdicts and the post-hoc tables from the shipped CSVs into a scratch folder and compares them with the shipped tables.  It prints `IDENTICAL` or lists every difference.
3. **Re-simulate** (hours): needs the same code, the trained models (not shipped: `.pt` files; they are retrained from fixed seeds but PyTorch results can differ across CPUs / versions) and the raw datasets (not shipped: licences; fetched by `kagglehub` from the mirrors in `provenance/`).  The simulator itself is deterministic per (cell, seed): `python tests/run_tests.py` checks that on your machine.

## Honest scope
* The numbers come from a **simulator** (hybrid fluid / discrete-event model of an SDN-fog network) with a **host micro-benchmark** for crypto/detector costs and **datasets** for traffic parameters.  Many constants (install latency, table sizes, power numbers ...) are assumed and swept; the post-hoc sensitivity analysis (E17/E18) puts a distribution on them, but the ranges are the authors' judgement.
* Intervals computed over simulation seeds measure the Monte-Carlo noise of the model, not the distance to a real network.
* Experiments E15-E18 and the effect-size tables are **post-hoc** (designed after the registered E1-E14 had been read); `docs/P2_POSTHOC_PLAN_{mode}.md` fixes their design before they ran.
* `S1` is a reconstruction of the Paper-1 pipeline inside the simulator, not Paper 1's testbed.
* Mininet / Open vSwitch validation (if present under `validation/`) is a qualitative check of the control-plane mechanisms in a Linux network-namespace emulation, with a userspace datapath; it does not reproduce the simulator's absolute numbers.

## Before you publish this (human steps -- nothing here was done for you)
1. Fill in `CITATION.cff` and `.zenodo.json` (title, authors with ORCID, affiliations, funding).
2. Choose licences (`LICENSE_CHOICE.md` lists the usual choices; none is applied).
3. Check the dataset licences: this package contains per-dataset *mapping reports* and aggregated parameters, **not** the datasets.  If any CSV in `results/` contains rows derived from a dataset whose licence forbids redistribution, remove them first.
4. Create the Zenodo (or OSF / Figshare) record yourself: upload this zip (or a GitHub release of the unpacked folder), reserve the DOI, put the DOI in the paper's data/code-availability statement and in `CITATION.cff`.  A DOI cannot be created by this software.
5. Re-run `python code/reanalyze.py --verify` after any edit.
"""

CITATION = """cff-version: 1.2.0
message: "If you use this package, please cite it using the metadata below."
title: "FILL IN: title of the software / data package for Paper 2"
version: "v5-{mode}"
date-released: "{date}"
authors:
  - family-names: "FILL IN"
    given-names: "FILL IN"
    orcid: "https://orcid.org/0000-0000-0000-0000"
    affiliation: "FILL IN"
# doi: "10.5281/zenodo.XXXXXXX"      # add after the Zenodo record exists
# license: "FILL IN (e.g. MIT for code, CC-BY-4.0 for data)"
repository-code: "FILL IN (GitHub URL, optional)"
abstract: "Code, registration files, per-seed simulation results and analysis scripts for the SDN-fog energy-delay-security study (Paper 2)."
keywords: [SDN, fog computing, energy, DDoS, OpenFlow, simulation]
"""

LICENSE_CHOICE = """LICENCE -- NOT CHOSEN (this is your decision)

Common choices for a research package:
  code     : MIT or Apache-2.0 (Apache-2.0 adds a patent grant)           -> put the full text in LICENSE-CODE
  results  : CC BY 4.0 (tables, figures, per-seed CSVs of simulation output) -> LICENSE-DATA
Check before choosing:
  * Datasets mirrored on Kaggle carry their own licences; this package ships mapping reports and aggregated parameters, not the datasets.
  * Your institution / funder may require a specific licence or a specific repository.
No licence file means "all rights reserved" by default in most jurisdictions.
"""

MAKEFILE = """# make verify | make reanalyze | make test
PY ?= python3
verify:
\t$(PY) code/reanalyze.py --verify
reanalyze:
\t$(PY) code/reanalyze.py
test:
\t$(PY) tests/run_tests.py
"""

REANALYZE = r'''"""Re-analyse from the shipped CSVs (no simulation) and compare with the shipped tables.   python code/reanalyze.py [--verify]"""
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
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if nd == 0 else 1)


if __name__ == "__main__":
    main()
'''


def build_package(root, P, mode, led=None, code_dir=None, tests_dir=None, extra_dirs=None, log=print):
    """Returns the path of the zip.  Nothing is fabricated: files that do not exist are simply not included (and listed under `missing` in config.json)."""
    code_dir = code_dir or os.path.dirname(os.path.abspath(__file__))
    res = P["res"]
    res_name = os.path.basename(res)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    pkg_name = f"P2_repro_{mode}"
    base = os.path.join(root, "repro_build")
    pkg = os.path.join(base, pkg_name)
    shutil.rmtree(pkg, ignore_errors=True)
    os.makedirs(pkg, exist_ok=True)
    missing = []

    def cp(src, dst_rel):
        if os.path.exists(src):
            dst = os.path.join(pkg, dst_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            return True
        missing.append(dst_rel)
        return False

    # code
    for f in CODE_FILES:
        cp(os.path.join(code_dir, f), os.path.join("code", f))
    with open(os.path.join(pkg, "code", "reanalyze.py"), "w", encoding="utf-8") as f:
        f.write(REANALYZE)
    # tests
    tdir = tests_dir or os.path.join(root, "tests")
    if os.path.isdir(tdir):
        for nm in SHIPPED_TESTS:
            cp(os.path.join(tdir, nm), os.path.join("tests", nm))
    else:
        missing.append("tests/ (not found next to the notebook)")
    # results (no .pt models, no scratch parts)
    n_res = 0
    for f in glob.glob(os.path.join(res, "**", "*"), recursive=True):
        if os.path.isfile(f) and not f.endswith((".pt", ".tmp")) and "_parts" not in f:
            rel = os.path.relpath(f, res)
            dst = os.path.join(pkg, "results", res_name, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
            n_res += 1
    # docs
    for pat in (f"P2_PREREG_v2_{mode}*.md", f"P2_POSTHOC_PLAN_{mode}.md", "DATA_LINKS.md"):
        for f in glob.glob(os.path.join(root, pat)):
            cp(f, os.path.join("docs", os.path.basename(f)))
    # state
    for src, dst in ((os.path.join(P.get("data", ""), "bench.json"), "state/bench.json"), (os.path.join(res, "calibration.json"), "state/calibration.json")):
        if src and os.path.exists(src) and not os.path.exists(os.path.join(pkg, dst)):
            cp(src, dst)
    # provenance
    meta = P.get("meta")
    if meta and os.path.isdir(meta):
        for f in glob.glob(os.path.join(meta, "**", "*"), recursive=True):
            if os.path.isfile(f) and os.path.getsize(f) < 5_000_000 and f.endswith((".json", ".csv", ".txt", ".md")):
                cp(f, os.path.join("provenance", os.path.relpath(f, meta)))
    os.makedirs(os.path.join(pkg, "provenance"), exist_ok=True)
    with open(os.path.join(pkg, "provenance", "kaggle_slugs.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(P.get("kh_slugs", {})), f, indent=2)
    # extra dirs (e.g. Mininet validation outputs)
    for name, d in (extra_dirs or {}).items():
        if d and os.path.isdir(d):
            for f in glob.glob(os.path.join(d, "**", "*"), recursive=True):
                if os.path.isfile(f) and os.path.getsize(f) < 20_000_000:
                    cp(f, os.path.join(name, os.path.relpath(f, d)))
    # environment
    env = dict(python=platform.python_version(), implementation=platform.python_implementation(), platform=platform.platform(), machine=platform.machine(),
               processor=platform.processor(), cpu_count=os.cpu_count(), packages=_versions(), created=stamp)
    with open(os.path.join(pkg, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    with open(os.path.join(pkg, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write("# versions on the machine that built this package (informational; older / newer usually work, results of ML training may differ)\n")
        for k, v in env["packages"].items():
            if v not in ("?", "import failed"):
                f.write(f"{ {'sklearn': 'scikit-learn', 'os_ken': 'os-ken'}.get(k, k)}=={v}\n")
    # config
    cfg = dict(mode=mode, data_mode=P.get("data_mode"), res_name=res_name, tag=P.get("tag"), seeds=list(P["seeds"]), T=P["T"], synthetic=bool(P.get("synthetic")),
               calibration_source=P.get("_calib_source"), classes=_json_safe(P.get("_classes")), attack=_json_safe(P.get("_attack")), unauth=_json_safe(P.get("_unauth")),
               spoof=_json_safe(P.get("_spoof")), missing=missing, ledger_entries=(len(led.d) if led is not None else None), created=stamp)
    with open(os.path.join(pkg, "config.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(cfg), f, indent=2)
    # texts
    nh = 0
    hp = os.path.join(res, "tables", "HYPOTHESES.csv")
    if os.path.exists(hp):
        with open(hp, encoding="utf-8") as f:
            nh = max(sum(1 for _ in f) - 1, 0)
    with open(os.path.join(pkg, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(mode=mode, stamp=stamp, res=res_name, nhyp=nh or "all"))
    with open(os.path.join(pkg, "CITATION.cff"), "w", encoding="utf-8") as f:
        f.write(CITATION.format(mode=mode, date=datetime.date.today().isoformat()))
    with open(os.path.join(pkg, ".zenodo.json"), "w", encoding="utf-8") as f:
        json.dump(dict(title="FILL IN", upload_type="software", description="Code, registration files, per-seed simulation results and analysis scripts (Paper 2).",
                       creators=[dict(name="FILL IN, Name", affiliation="FILL IN", orcid="0000-0000-0000-0000")], license="FILL IN", keywords=["SDN", "fog computing", "energy", "DDoS"],
                       version=f"v5-{mode}", access_right="open"), f, indent=2)
    with open(os.path.join(pkg, "LICENSE_CHOICE.md"), "w", encoding="utf-8") as f:
        f.write(LICENSE_CHOICE)
    with open(os.path.join(pkg, "Makefile"), "w", encoding="utf-8") as f:
        f.write(MAKEFILE)
    # manifest (last: it covers everything above except itself)
    lines = ["# SHA-256  path   (python code/reanalyze.py --verify)"]
    for f in sorted(glob.glob(os.path.join(pkg, "**", "*"), recursive=True) + glob.glob(os.path.join(pkg, ".zenodo.json"))):
        if os.path.isfile(f) and os.path.basename(f) != "MANIFEST.sha256":
            lines.append(f"{sha256_file(f)}  {os.path.relpath(f, pkg).replace(os.sep, '/')}")
    with open(os.path.join(pkg, "MANIFEST.sha256"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    zp = os.path.join(root, f"{pkg_name}_{stamp}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(pkg, "**", "*"), recursive=True) + glob.glob(os.path.join(pkg, ".zenodo.json"))):
            if os.path.isfile(f):
                z.write(f, os.path.join(pkg_name, os.path.relpath(f, pkg)))
    shutil.rmtree(pkg, ignore_errors=True)
    log(f"[repro] package: {zp}  ({os.path.getsize(zp) / 1e6:.1f} MB); results files {n_res}; not found: {missing or 'nothing'}")
    log("[repro] NOT done (human steps): title/authors/licence in CITATION.cff / .zenodo.json / LICENSE_CHOICE.md, Zenodo record and DOI.")
    return zp


def verify_zip(zp, log=print):
    """Unpacks into a scratch folder, recomputes every hash in MANIFEST.sha256.  Returns (n_files, n_bad)."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="p2_verify_")
    with zipfile.ZipFile(zp) as z:
        z.extractall(tmp)
    top = os.path.join(tmp, os.listdir(tmp)[0])
    bad = n = 0
    for line in open(os.path.join(top, "MANIFEST.sha256"), encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        h, rel = line.split("  ", 1)
        n += 1
        p = os.path.join(top, rel)
        if not os.path.exists(p) or sha256_file(p) != h:
            bad += 1
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"[repro] verify: {n} files, {bad} mismatches")
    return n, bad
