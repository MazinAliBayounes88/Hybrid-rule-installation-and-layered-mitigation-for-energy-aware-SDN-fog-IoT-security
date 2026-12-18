#!/usr/bin/env python3
"""
make_figures.py -- every figure of the Paper-2 manuscript, drawn from the shipped result files.

Inputs (override with environment variables):
    P2_RESULTS  folder that holds  tables/  (the FULL-mode summary CSVs)  and  csv/  (the raw per-seed CSVs)
    P2_MININET  folder of the Mininet result package (mininet_runs.csv, mininet_summary.csv, mininet_vs_simulator.csv, runs/)
    P2_FIGS     output folder (PNG, 300 dpi)
No number is typed in by hand except the design constants that are printed in the schematics (seeds, counts);
everything plotted is read from the CSV files.
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
RES = os.environ.get("P2_RESULTS", os.path.join(HERE, "..", "results", "FULL_data-full"))
MN = os.environ.get("P2_MININET", os.path.join(HERE, "..", "results", "mininet"))
OUT = os.environ.get("P2_FIGS", os.path.join(HERE, "figures"))
TAB = os.path.join(RES, "tables")
CSV = os.path.join(RES, "csv")
os.makedirs(OUT, exist_ok=True)

FW = 6.5            # text width of the Elsevier CAS single-column class (inches)
DPI = 300

# ----------------------------------------------------------------------------- style
def style():
    if "apply_figure_style" in globals() and callable(globals()["apply_figure_style"]):
        apply_figure_style(sizes=(9, 8, 7), frame="open")
    else:
        mpl.rcParams.update({
            "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
            "axes.titleweight": "regular", "axes.titlelocation": "left", "legend.frameon": False,
            "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
            "savefig.bbox": "tight", "savefig.dpi": 400, "axes.linewidth": 0.8,
        })
    mpl.rcParams["savefig.dpi"] = DPI
    mpl.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
    mpl.rcParams["mathtext.fontset"] = "dejavusans"
    mpl.rcParams["axes.unicode_minus"] = True

# ----------------------------------------------------------------------------- vocabulary (one colour per entity, used everywhere)
SC = ["normal", "flash_crowd", "ddos_spoofed", "ddos_botnet", "ddos_pulsing", "ddos_randport", "unauth_bruteforce", "unauth_scan"]
SCL = {"normal": "Normal", "flash_crowd": "Flash crowd", "ddos_spoofed": "DDoS, spoofed", "ddos_botnet": "DDoS, botnet",
       "ddos_pulsing": "DDoS, pulsing", "ddos_randport": "DDoS, random port", "unauth_bruteforce": "Brute force",
       "unauth_scan": "Port scan", "ALL": "All scenarios"}
SYS = ["S0_static_reactive", "S1_paper1_like", "S2_sdn_nonml", "S2a_sdn_noguard", "S3_sdn_ml", "S4_oracle_bound", "S4b_oracle_ml"]
SYSL = {"S0_static_reactive": "S0 static reactive", "S1_paper1_like": "S1 earlier pipeline", "S2_sdn_nonml": "S2 SDN-native, no ML",
        "S2a_sdn_noguard": "S2a no guard", "S3_sdn_ml": "S3 SDN-native + ML", "S4_oracle_bound": "S4 oracle (not a bound)",
        "S4b_oracle_ml": "S4b oracle + ML (bound)"}
SYSC = {"S0_static_reactive": "#6E6E6E", "S1_paper1_like": "#E69F00", "S2_sdn_nonml": "#0072B2", "S2a_sdn_noguard": "#56B4E9",
        "S3_sdn_ml": "#009E73", "S4_oracle_bound": "#CC79A7", "S4b_oracle_ml": "#222222"}
SYSM = {"S0_static_reactive": "s", "S1_paper1_like": "o", "S2_sdn_nonml": "D", "S2a_sdn_noguard": "v",
        "S3_sdn_ml": "^", "S4_oracle_bound": "P", "S4b_oracle_ml": "X"}
MODEC = {"reactive": "#E69F00", "hybrid": "#0072B2", "proactive": "#8C8C8C"}
MODEM = {"reactive": "o", "hybrid": "D", "proactive": "s"}
MITC = {"none": "#8C8C8C", "uniform": "#CC79A7", "acl": "#E69F00", "meter": "#56B4E9", "layered": "#009E73",
        "layered+guard": "#0072B2", "oracle": "#222222"}
MITM = {"none": "o", "uniform": "s", "acl": "v", "meter": "<", "layered": "^", "layered+guard": "D", "oracle": "X"}
ATTACK = "#D55E00"      # reserved: attack traffic / alarm
GREY = "#6B6B6B"
LIGHT = "#D9D9D9"


def read(name, folder=None):
    return pd.read_csv(os.path.join(folder or TAB, name))


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name, check=True, final_w=FW):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    try:
        from PIL import Image
        w_in = Image.open(path).size[0] / DPI
        meta_p = os.path.join(OUT, "figs_meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        meta[name] = round(w_in, 2)
        json.dump(meta, open(meta_p, "w"), indent=1, sort_keys=True)
    except Exception:
        pass
    if check and "render_check" in globals():
        try:
            found = render_check(fig, final_width_in=final_w, min_pt=7)
            bad = {k: v for k, v in found.items() if v}
            print(f"[{name}] layout check:", bad if bad else "nothing found")
        except Exception as e:  # pragma: no cover
            print(f"[{name}] render_check failed: {e}")
    plt.close(fig)
    return path


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#444444", fs=7.5, bold=False, lw=0.9, ha="center", va="center", round_=0.8,
        color="#111111", ls="-", alpha=1.0, zorder=3):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={round_}", fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(p)
    if text:
        tx = x + (w / 2 if ha == "center" else 1.2)
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight="bold" if bold else "normal", color=color, zorder=zorder + 1,
                linespacing=1.15)
    return p


def arrow(ax, p, q, color="#444444", lw=1.0, style="-|>", ms=7, ls="-", rad=0.0, zorder=2):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=zorder,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def ylabels_scen(ax, rows=SC, fs=7.5):
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SCL[s] for s in rows], fontsize=fs)
    ax.set_ylim(len(rows) - 0.4, -0.6)


def logfmt(ax, axis="x"):
    from matplotlib.ticker import FuncFormatter, LogLocator
    def f(v, _):
        if v <= 0:
            return ""
        e = int(np.floor(np.log10(v)))
        m = v / 10 ** e
        if abs(m - 1) < 1e-9:
            return f"$10^{{{e}}}$" if e not in (0, 1, 2, 3, 4) else {0: "1", 1: "10", 2: "100", 3: "1k", 4: "10k"}[e]
        return ""
    ax_ = ax.xaxis if axis == "x" else ax.yaxis
    ax_.set_major_formatter(FuncFormatter(f))
    ax_.set_major_locator(LogLocator(base=10, numticks=8))


# ============================================================================= Fig 1: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(FW, 4.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    # ---- IoT tier
    box(ax, 1, 12, 19, 33, "", fc="#F4F4F4", ec="#BBBBBB", lw=0.6, zorder=0)
    ax.text(10.5, 41.6, "IoT / edge tier", ha="center", fontsize=8, fontweight="bold")
    for lab, yy in [("device 1", 36), ("device 2", 31), ("device 3", 26)]:
        ax.add_patch(Circle((5.2, yy), 1.5, fc="#FFFFFF", ec="#222222", lw=1))
        ax.text(8.6, yy, lab, fontsize=7, va="center")
        arrow(ax, (18, yy), (24, yy), color="#222222", lw=0.9)
    ax.add_patch(Circle((5.2, 20), 1.5, fc=ATTACK, ec=ATTACK))
    ax.text(8.6, 20, "attacker", fontsize=7, va="center", color=ATTACK, fontweight="bold")
    arrow(ax, (18, 20), (24, 20), color=ATTACK, lw=1.5)
    ax.add_patch(Circle((5.2, 15), 1.5, fc="#FFFFFF", ec="#222222", lw=1, ls="--"))
    ax.text(8.6, 15, "flash crowd", fontsize=7, va="center")
    arrow(ax, (19.2, 15), (24, 15), color="#222222", lw=0.9, ls="--")
    # ---- switch
    box(ax, 24, 12, 19, 33, "", fc="#EAF2F8", ec="#0072B2", lw=1.2)
    ax.text(33.5, 42.6, "OpenFlow switch", ha="center", fontsize=7.8, fontweight="bold", color="#0072B2")
    ax.text(33.5, 39.8, "data plane", ha="center", fontsize=6.6, color=GREY)
    box(ax, 26, 30.5, 15, 6, "flow table\n(TCAM)", fs=6.8)
    box(ax, 26, 23.2, 15, 6, "meter table\n(guard)", fs=6.8)
    box(ax, 26, 15.4, 15, 6.2, "source ACL\n(layer 2)", fs=6.8)
    # ---- mitigation
    box(ax, 47, 17, 28, 23, "", fc="#EAF6F0", ec="#009E73", lw=1.1)
    ax.text(61, 37.2, "Layered mitigation + guard", ha="center", fontsize=7.6, fontweight="bold", color="#006B4D")
    for k, t in enumerate(["L1  guard meter (k = 2)", "L2  ACL on known sources", "L3  class rate limit, rest"]):
        ax.text(49, 32.2 - 4.6 * k, t, fontsize=6.9, va="center")
    ax.text(61, 19.4, "benign traffic keeps its path", ha="center", fontsize=6.6, color=GREY, style="italic")
    # ---- controller
    box(ax, 21, 48, 58, 13, "", fc="#FFF7E6", ec="#E69F00", lw=1.2)
    ax.text(50, 58.7, "SDN controller (control plane)", ha="center", fontsize=7.8, fontweight="bold", color="#8A5A00")
    for t, x0 in [("Detector\nrule | XGBoost", 22.6), ("Forecaster\nEWMA | LSTM", 36.6), ("Orchestrator\nanalytic | PPO", 50.6), ("Rule installer\nreactive | hybrid", 64.6)]:
        box(ax, x0, 49.4, 13.2, 6.8, t, fs=6.3, fc="#FFFFFF", ec="#B07800")
    # ---- fog tier
    box(ax, 80, 5, 19, 40, "", fc="#F4F4F4", ec="#BBBBBB", lw=0.6, zorder=0)
    ax.text(89.5, 41.6, "Fog tier", ha="center", fontsize=8, fontweight="bold")
    for k, (lab, e) in enumerate([("node 1, efficient", 0.55), ("node 2", 0.8), ("node 3, legacy", 1.0), ("node 4", 0.8)]):
        yy = 38.4 - 6.0 * k
        box(ax, 82, yy - 4.2, 15, 4.8, "", fc="#FFFFFF", ec="#444444", lw=0.8)
        ax.text(83, yy - 1.0, lab, fontsize=6.6, va="center")
        ax.add_patch(Rectangle((83, yy - 3.6), 13 * e, 0.8, fc="#009E73", ec="none"))
    ax.text(89.5, 12.2, "power per node:", ha="center", fontsize=6.6, color=GREY)
    ax.text(89.5, 9.2, "idle + dynamic", ha="center", fontsize=6.6, color=GREY)
    ax.text(89.5, 6.4, "+ AES-layer cost", ha="center", fontsize=6.6, color=GREY)
    # ---- metric
    box(ax, 24, 1, 52, 8.6, "", fc="#FFFFFF", ec="#444444", lw=0.8, ls="--")
    ax.text(50, 6.5, r"EDSP $=\ E_{\rm fog}\ \times\ D\ \times\ (1+a_{\rm pass})\ /\ G$", ha="center", fontsize=8.5)
    ax.text(50, 3.0, "energy x delay x leak penalty / goodput (lower is better)", ha="center", fontsize=6.6, color=GREY)
    # ---- arrows
    arrow(ax, (43, 14), (80, 14), color="#222222", lw=1.3)
    ax.text(61, 11.6, "traffic to the active fog nodes", ha="center", fontsize=6.6, color="#222222")
    arrow(ax, (28, 45), (28, 48), color="#E69F00", lw=1.2)
    ax.text(27.3, 46.6, "packet-in, stats", ha="right", va="center", fontsize=6.6, color="#8A5A00")
    arrow(ax, (38, 48), (38, 45), color="#E69F00", lw=1.2)
    ax.text(38.9, 46.6, "flow-mod, meter-mod", ha="left", va="center", fontsize=6.6, color="#8A5A00")
    arrow(ax, (61, 48), (61, 40), color="#009E73", lw=1.2)
    arrow(ax, (79, 55), (89.5, 45), color="#E69F00", lw=1.2, rad=-0.18)
    ax.text(92, 51, "node activation", ha="center", fontsize=6.6, color="#8A5A00")
    save(fig, "F01_architecture.png")

# ============================================================================= Fig 2: study design
def fig_design():
    fig, ax = plt.subplots(figsize=(FW, 3.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    cols = [("1  Pre-registered", "E1 to E14", "#0072B2",
             ["14 experiments, 8 scenarios", "30 seeds each, T = 240 s", "hypotheses H1 to H15 fixed first",
              "registration file hash-locked", "SHA-256 f9aaa308..."]),
            ("2  Post-hoc", "E15 to E18", "#E69F00",
             ["ML gain vs tuned baselines", "2x2x2 factorial of the stack", "strengthened baselines (PH4)",
              "global sensitivity (PH5):", "Saltelli + Morris screening"]),
            ("3  Emulation", "Mininet, M1 to M9", "#009E73",
             ["userspace OVS switch path", "OS-Ken OpenFlow 1.3 controller", "96 runs: 4 scenarios x 2 modes",
              "x 4 mitigations x 3 repetitions", "9 predicates fixed in advance"])]
    xs = [1, 35, 69]
    for (t, sub, c, lines), x0 in zip(cols, xs):
        box(ax, x0, 5, 30, 34, "", fc="#FFFFFF", ec=c, lw=1.4)
        box(ax, x0, 31, 30, 8, "", fc=c, ec=c, lw=1.4)
        ax.text(x0 + 15, 36.2, t, ha="center", color="white", fontsize=9, fontweight="bold")
        ax.text(x0 + 15, 32.9, sub, ha="center", color="white", fontsize=7.5)
        for k, l in enumerate(lines):
            ax.text(x0 + 15, 26.6 - 4.6 * k, l, ha="center", fontsize=7.2)
    arrow(ax, (31.3, 22), (34.7, 22), color="#444444", lw=1.5)
    arrow(ax, (65.3, 22), (68.7, 22), color="#444444", lw=1.5)
    ax.text(50, 43.2, "Evidence is graded by when and how it was produced", ha="center", fontsize=9)
    ax.text(16, 2.2, "confirmatory", ha="center", fontsize=7.5, color="#0072B2", fontweight="bold")
    ax.text(50, 2.2, "exploratory, plan locked first", ha="center", fontsize=7.5, color="#8A5A00", fontweight="bold")
    ax.text(84, 2.2, "qualitative direction check", ha="center", fontsize=7.5, color="#006B4D", fontweight="bold")
    save(fig, "F02_study_design.png")

# ============================================================================= Fig 3: rule-installation modes (E1)
def fig_modes():
    e = read("E1_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FW, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
    mets = [("ctrl_cpu_p95_mean", "Controller CPU, p95\n(fraction of capacity;\nlower is better)"),
            ("attack_pass_mean", "Attack traffic reaching\nthe server (fraction;\nlower is better)"),
            ("goodput_mean", "Benign goodput\n(fraction;\nhigher is better)")]
    off = {"reactive": -0.22, "hybrid": 0.0, "proactive": 0.22}
    for k, (ax, (m, lab)) in enumerate(zip(axes, mets)):
        for mode in ["reactive", "hybrid", "proactive"]:
            d = e[e["mode"] == mode].set_index("scenario").reindex(SC)
            ax.scatter(d[m].values, np.arange(len(SC)) + off[mode], s=24, color=MODEC[mode], marker=MODEM[mode],
                       edgecolor="white", linewidth=0.4, label=mode.capitalize(), zorder=3)
        ax.set_xlabel(lab)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
        for r in range(len(SC)):
            ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
        letter(ax, "abc"[k], dx=0.0, dy=1.01)
    ylabels_scen(axes[0])
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(0.55, -0.02))
    fig.subplots_adjust(bottom=0.32)
    save(fig, "F03_install_modes.png")

# ============================================================================= Fig 4: mitigation + guard (E2, E2b)
def fig_mitigation():
    e2 = read("E2_summary.csv"); e2b = read("E2b_summary.csv")
    rows = [s for s in SC if s in set(e2["scenario"])]
    fig, axes = plt.subplots(1, 2, figsize=(FW, 3.5), sharey=True, gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.07})
    ax = axes[0]
    h = e2[e2["mode"] == "hybrid"]
    mits = ["none", "uniform", "acl", "meter", "layered", "oracle"]
    names = {"none": "no mitigation", "uniform": "uniform drop", "acl": "source ACL", "meter": "rate meter", "layered": "layered", "oracle": "oracle"}
    offs = np.linspace(-0.3, 0.3, len(mits))
    for mi, o in zip(mits, offs):
        d = h[h["mitigation"] == mi].set_index("scenario").reindex(rows)
        ax.scatter(d["edsp_mean"].values, np.arange(len(rows)) + o, s=22, color=MITC[mi], marker=MITM[mi], edgecolor="white",
                   linewidth=0.4, label=names[mi], zorder=3)
    ax.set_xscale("log"); logfmt(ax)
    ax.set_xlabel("EDSP, hybrid installation\n(log scale; lower is better)")
    for r in range(len(rows)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([SCL[s] for s in rows], fontsize=7.5); ax.set_ylim(len(rows) - 0.4, -0.6)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=6, fontsize=7.5, handletextpad=0.2, columnspacing=0.9, bbox_to_anchor=(0.5, 1.0))
    letter(ax, "a", dx=0.0, dy=1.01)
    ax = axes[1]
    g = e2b[e2b["mode"] == "hybrid"]
    for i, s in enumerate(rows):
        d = g[g["scenario"] == s].set_index("guard_k")
        off_v = d.loc[0.0, "edsp_mean"] if 0.0 in d.index else np.nan
        on_v = d.loc[2.0, "edsp_mean"] if 2.0 in d.index else np.nan
        ax.plot([on_v, off_v], [i, i], color="#BBBBBB", lw=1.4, zorder=2)
        ax.scatter([off_v], [i], s=30, facecolor="white", edgecolor=MITC["layered"], linewidth=1.3, zorder=3, marker="o")
        ax.scatter([on_v], [i], s=30, color=MITC["layered+guard"], zorder=3, marker="D", edgecolor="white", linewidth=0.4)
    ax.set_xscale("log"); logfmt(ax)
    ax.set_xlabel("EDSP, layered mitigation\n(log scale; lower is better)")
    for r in range(len(rows)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ax.tick_params(labelleft=False)
    leg = [Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=MITC["layered"], markeredgewidth=1.3, ms=5.5, label="guard off"),
           Line2D([], [], marker="D", color="w", markerfacecolor=MITC["layered+guard"], ms=5.5, label="guard on, k = 2")]
    ax.legend(handles=leg, loc="lower right", fontsize=7.2, handletextpad=0.2, labelspacing=0.3)
    letter(ax, "b", dx=0.0, dy=1.01)
    fig.subplots_adjust(top=0.9)
    save(fig, "F04_mitigation_guard.png")

# ============================================================================= Fig 5: system comparison (E4a)
def fig_systems():
    e = read("E4a_summary.csv")
    fig, ax = plt.subplots(figsize=(FW, 3.7))
    syss = ["S0_static_reactive", "S1_paper1_like", "S2a_sdn_noguard", "S2_sdn_nonml", "S3_sdn_ml", "S4_oracle_bound"]
    offs = np.linspace(-0.32, 0.32, len(syss))
    for s, o in zip(syss, offs):
        d = e[e["system"] == s].set_index("scenario").reindex(SC)
        y = np.arange(len(SC)) + o
        lo = np.clip(d["edsp_mean"] - d["edsp_ci95"], 1e-3, None); hi = d["edsp_mean"] + d["edsp_ci95"]
        ax.hlines(y, lo, hi, color=SYSC[s], lw=1.0, zorder=2)
        ax.scatter(d["edsp_mean"].values, y, s=26 if s != "S2_sdn_nonml" else 34, color=SYSC[s], marker=SYSM[s], edgecolor="white",
                   linewidth=0.4, label=SYSL[s], zorder=4 if s == "S2_sdn_nonml" else 3)
    ax.set_xscale("log"); logfmt(ax)
    ax.set_xlabel("EDSP, mean over 30 seeds with 95% interval (log scale; lower is better)")
    for r in range(len(SC)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ylabels_scen(ax, fs=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=3, fontsize=7.5, handletextpad=0.2, columnspacing=0.9)
    ax.set_xlim(2.8, None)
    save(fig, "F05_system_comparison.png")


# ============================================================================= Fig 6: ML decomposition and bound
def fig_ml():
    ef = read("POST_effects.csv")
    ef = ef[ef["metric"] == "edsp"]
    sh = read("E4b_shapley.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FW, 3.5), sharey=True, gridspec_kw={"width_ratios": [1.15, 0.8, 1.15], "wspace": 0.08})
    # (a) ML gain
    ax = axes[0]
    cons = [("C2 ML gain (original)", "S3 / S2 (analytic margin 0.15)", "#009E73", "o"),
            ("C3b ML gain vs tuned analytic m=0.05", "S3 / S2b (margin 0.05)", "#56B4E9", "s"),
            ("C3 ML gain vs tuned analytic m=0", "S3 / S2b (margin 0)", "#0072B2", "D")]
    offs = [-0.25, 0.0, 0.25]
    for (c, lab, col, mk), o in zip(cons, offs):
        d = ef[ef["contrast"] == c].set_index("scenario").reindex(SC)
        y = np.arange(len(SC)) + o
        ax.hlines(y, d["gm_lo"], d["gm_hi"], color=col, lw=1.2, zorder=2)
        ax.scatter(d["gm_ratio"], y, s=20, color=col, marker=mk, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    ax.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("EDSP ratio, S3 / comparator")
    ax.set_xlim(0.83, 1.07)
    ylabels_scen(ax, fs=7.5)
    for r in range(len(SC)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.27), fontsize=7, handletextpad=0.2, labelspacing=0.25)
    ax.annotate("< 1: ML helps", xy=(0.02, -0.2), xycoords="axes fraction", fontsize=7, color=GREY)
    letter(ax, "a", dx=-0.62)
    # (b) Shapley heat (EDSP factor) by component
    ax = axes[1]
    comps = ["orchestrator", "forecaster", "detector"]
    M = np.full((len(SC), len(comps)), np.nan)
    for i, s in enumerate(SC):
        for j, c in enumerate(comps):
            d = sh[(sh["scenario"] == f"{s}@1.0") & (sh["component"] == c)]
            if len(d):
                M[i, j] = d["factor_x"].values[0]
    cm = LinearSegmentedColormap.from_list("bo", ["#2166AC", "#F7F7F7", "#B35806"])
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.85, vmax=1.15)
    ax.imshow(M, cmap=cm, norm=norm, aspect="auto")
    for i in range(len(SC)):
        for j in range(len(comps)):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.8, color="#111111")
    ax.set_xticks(range(len(comps))); ax.set_xticklabels(["orchest-\nrator", "fore-\ncaster", "detec-\ntor"], fontsize=7)
    ax.xaxis.set_ticks_position("bottom")
    ax.set_xlabel("Shapley factor on EDSP")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    letter(ax, "b", dx=-0.06)
    # (c) bound
    ax = axes[2]
    d4 = ef[ef["contrast"] == "C4 S4 as bound of S3"].set_index("scenario").reindex(SC)
    d4b = ef[ef["contrast"] == "C4b true bound S4b of S3"].set_index("scenario").reindex(SC)
    y = np.arange(len(SC))
    for d, o, col, mk, lab in [(d4, -0.15, SYSC["S4_oracle_bound"], "P", "S3 / S4 (oracle, fixed orchestration)"),
                               (d4b, 0.15, SYSC["S4b_oracle_ml"], "X", "S3 / S4b (oracle + PPO/LSTM)")]:
        ax.hlines(y + o, d["gm_lo"], d["gm_hi"], color=col, lw=1.2, zorder=2)
        ax.scatter(d["gm_ratio"], y + o, s=24, color=col, marker=mk, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    ax.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0.8, 1.45)
    ax.set_xlabel("EDSP ratio, S3 / oracle")
    for r in range(len(SC)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.27), fontsize=7, handletextpad=0.2, labelspacing=0.25)
    ax.annotate("> 1: bound holds", xy=(0.3, -0.2), xycoords="axes fraction", fontsize=7, color=GREY)
    letter(ax, "c", dx=-0.06)
    save(fig, "F06_ml_decomposition.png")


# ============================================================================= Fig 7: factorial heat
def fig_factorial():
    f = read("POST_factorial.csv")
    effs = ["mode (hybrid - reactive)", "mitigation (layered - uniform)", "guard (on - off)", "mode x mitigation interaction"]
    lab = ["hybrid vs\nreactive", "layered vs\nuniform", "guard\non vs off", "mode x\nmitigation"]
    M = np.full((len(SC), 4), np.nan); L = np.full((len(SC), 4), np.nan); H = np.full((len(SC), 4), np.nan)
    for i, s in enumerate(SC):
        for j, e in enumerate(effs):
            d = f[(f["scenario"] == s) & (f["effect"] == e)]
            if len(d):
                M[i, j] = d["factor_on_edsp"].values[0]
                L[i, j] = 10 ** d["lo"].values[0]; H[i, j] = 10 ** d["hi"].values[0]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    cm = LinearSegmentedColormap.from_list("bo", ["#2166AC", "#F7F7F7", "#B35806"])
    LM = np.log10(M)
    ax.imshow(LM, cmap=cm, norm=TwoSlopeNorm(vcenter=0, vmin=-0.55, vmax=0.55), aspect="auto")
    for i in range(len(SC)):
        for j in range(4):
            v = M[i, j]
            if np.isfinite(v):
                t = "1" if abs(v - 1) < 5e-4 else f"{v:.2f}"
                ax.text(j, i, t, ha="center", va="center", fontsize=7.5, color="#FFFFFF" if abs(LM[i, j]) > 0.33 else "#111111")
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7.5)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(len(SC))); ax.set_yticklabels([SCL[s] for s in SC], fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.0, -0.09, "multiplicative factor on EDSP (blue < 1 = lower EDSP, better)", transform=ax.transAxes, fontsize=7.2, color=GREY)
    save(fig, "F07_factorial.png", final_w=4.6)


# ============================================================================= Fig 8: strengthened baselines (PH4)
def fig_baselines():
    ef = read("POST_effects.csv"); ef = ef[(ef["metric"] == "edsp") & (ef["contrast"].str.startswith("C5"))]
    bb = read("POST_best_baseline.csv").set_index("scenario").reindex(SC)
    names = sorted(ef["second"].unique())
    short = {n: n.replace("B_", "").replace("_tb", ", tb").replace("_rl", ", rl").replace("hybrid", "hyb.").replace("reactive", "react.") for n in names}
    fig, axes = plt.subplots(1, 2, figsize=(FW, 3.7), gridspec_kw={"width_ratios": [1, 1.9], "wspace": 0.16}, sharey=True)
    ax = axes[0]
    y = np.arange(len(SC))
    ax.hlines(y, bb["gm_lo"], bb["gm_hi"], color=SYSC["S2_sdn_nonml"], lw=1.4, zorder=2)
    ax.scatter(bb["gm_ratio"], y, s=30, color=SYSC["S2_sdn_nonml"], marker="D", edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(1.0, color="#222222", lw=0.8, ls="--")
    ax.set_xlim(0.6, 1.08)
    ax.set_xlabel("EDSP ratio, S2 / best baseline\n(< 1: S2 better)")
    for r in range(len(SC)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ylabels_scen(ax, fs=7.5)
    letter(ax, "a", dx=0.0, dy=1.01)
    ax = axes[1]
    M = np.full((len(SC), len(names)), np.nan)
    for j, n in enumerate(names):
        d = ef[ef["second"] == n].set_index("scenario").reindex(SC)
        M[:, j] = d["gm_ratio"].values
    cm = LinearSegmentedColormap.from_list("bo", ["#2166AC", "#F7F7F7", "#B35806"])
    ax.imshow(np.log10(np.clip(M, 1e-2, None)), cmap=cm, norm=TwoSlopeNorm(vcenter=0, vmin=-0.6, vmax=0.6), aspect="auto")
    for i in range(len(SC)):
        for j in range(len(names)):
            v = M[i, j]
            if np.isfinite(v):
                t = "<0.01" if v < 0.005 else f"{v:.2f}"
                ax.text(j, i, t, ha="center", va="center", fontsize=7, color="#FFFFFF" if abs(np.log10(max(v, 1e-2))) > 0.38 else "#111111")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([short[n] for n in names], rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("S2 / each strengthened baseline (EDSP ratio)\nbaseline = rule installation + rate limit (rl) or token bucket (tb)", fontsize=7.5)
    letter(ax, "b", dx=0.0, dy=1.01)
    save(fig, "F08_baselines.png")

# ============================================================================= Fig 9: sensitivity
PLAIN = {"t_install": "rule install time", "uniform_f": "uniform drop fraction", "mu_c": "controller service rate",
         "cap_mult": "fog capacity multiplier", "pin_cap": "packet-in capacity", "poll": "stats polling period",
         "flash_mult": "flash-crowd multiplier", "atk_mult": "attack-rate multiplier", "margin": "orchestration margin",
         "guard_k": "guard threshold", "p_idle": "idle power", "mod_rate": "flow-mod rate", "meter_k": "meter threshold",
         "rtt": "link round-trip time", "t_wake": "node wake-up time", "buf_c": "controller buffer", "n_bots": "number of bots",
         "pmax_ratio": "peak/idle power ratio", "p_sleep": "sleep power", "sample_rate": "sampling rate", "punt_meter": "punt meter rate",
         "tau_idle": "idle time-out"}


def fig_sensitivity():
    pa = read("POST_sensA_prob.csv"); pb = read("POST_sensB_prob.csv")
    ma = read("POST_sensA_morris.csv"); mb = read("POST_sensB_morris.csv")
    fig = plt.figure(figsize=(FW, 4.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 1], wspace=0.9, hspace=0.75)
    ax = fig.add_subplot(gs[:, 0])
    rows = [s for s in SC if s in set(pa["scenario"])]
    y = np.arange(len(rows))
    for d, o, c, lab, mk in [(pa, -0.18, "#0072B2", "A: no-ML reactive twin", "o"),
                              (pb, 0.18, "#E69F00", "B: trained S1", "s")]:
        d = d.set_index("scenario").reindex(rows)
        ax.hlines(y + o, d["median_R"], d["worst_R"], color=c, lw=1.2, zorder=2)
        ax.scatter(d["median_R"], y + o, s=22, color=c, marker=mk, edgecolor="white", linewidth=0.4, zorder=3, label=lab)
        ax.scatter(d["worst_R"], y + o, s=22, facecolor="white", edgecolor=c, marker=mk, linewidth=1.0, zorder=3)
    ax.axvline(1.0, color="#222222", lw=0.8, ls="--")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("R = EDSP(S2) / EDSP(S1)  (< 1: S2 better)\nfilled: median, open: worst case")
    ax.set_yticks(y); ax.set_yticklabels([SCL[s] for s in rows], fontsize=7.5); ax.set_ylim(len(rows) - 0.4, -0.6)
    for r in range(len(rows)):
        ax.axhline(r, color="#F2F2F2", lw=0.5, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), fontsize=7.2, handletextpad=0.2, labelspacing=0.3)
    letter(ax, "a", dx=-0.02, dy=1.16)
    for k, (d, col, ttl) in enumerate([(ma, "#0072B2", "Design A (23 constants)"), (mb, "#E69F00", "Design B (9 ML-safe constants)")]):
        ax = fig.add_subplot(gs[k, 1])
        t = d.sort_values("mu_star", ascending=False).head(6)
        ax.barh(np.arange(len(t)), t["mu_star"], color=col, height=0.62)
        ax.set_yticks(np.arange(len(t))); ax.set_yticklabels([PLAIN.get(p, p) for p in t["param"]], fontsize=7)
        ax.set_ylim(len(t) - 0.4, -0.6)
        ax.set_xlabel("Morris $\\mu^*$ (effect on log$_{10}$ R)")
        ax.set_title(ttl, fontsize=8, loc="left")
        letter(ax, "bc"[k], dx=-0.62, dy=1.12)
    save(fig, "F09_sensitivity.png")

# ============================================================================= Fig 10: cross-dataset
def fig_crossdataset():
    e5 = read("E5_cross_dataset.csv", CSV)
    x = e5[e5["model"] == "xgboost"]
    ds = ["insdn", "cicids2017", "ton_iot"]
    dl = {"insdn": "InSDN", "cicids2017": "CICIDS2017", "ton_iot": "TON_IoT"}
    M = np.full((3, 3), np.nan)
    for i, a in enumerate(ds):
        for j, b in enumerate(ds):
            d = x[(x["train"] == a) & (x["test"] == b)]
            if len(d):
                M[i, j] = d["f1"].values[0]
    e10 = read("E10_summary.csv"); cv = read("E10_cross_vs_within.csv")
    sc = ["ddos_botnet", "ddos_pulsing", "ddos_randport", "ddos_spoofed", "unauth_bruteforce", "unauth_scan"]
    fig, axes = plt.subplots(1, 2, figsize=(FW, 3.3), gridspec_kw={"width_ratios": [0.9, 1.0], "wspace": 0.75})
    ax = axes[0]
    cm = LinearSegmentedColormap.from_list("w", ["#F7F7F7", "#0072B2"])
    ax.imshow(M, cmap=cm, vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(3):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8, color="#FFFFFF" if M[i, j] > 0.6 else "#111111",
                        fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3)); ax.set_xticklabels([dl[d] for d in ds], rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([dl[d] for d in ds], fontsize=7.5)
    ax.set_xlabel("test dataset"); ax.set_ylabel("train dataset")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("XGBoost F1 (diagonal: same dataset)", fontsize=8, loc="left")
    letter(ax, "a", dx=-0.45, dy=1.08)
    # (b) change of the fog metric when the detector comes from another dataset
    ax = axes[1]
    D = np.full((len(sc) + 1, 3), np.nan)
    for j, dn in enumerate(ds):
        for i, s in enumerate(sc):
            a = e10[(e10["condition"] == f"{dn}:cross") & (e10["scenario"] == s)]["edsp_mean"]
            b = e10[(e10["condition"] == f"{dn}:within") & (e10["scenario"] == s)]["edsp_mean"]
            if len(a) and len(b):
                D[i, j] = np.log10(a.values[0] / b.values[0])
        r = cv[cv["train"] == dn]
        if len(r):
            D[len(sc), j] = r["diff"].values[0]
    cm2 = LinearSegmentedColormap.from_list("bo", ["#2166AC", "#F7F7F7", "#B35806"])
    ax.imshow(D, cmap=cm2, norm=TwoSlopeNorm(vcenter=0, vmin=-1.2, vmax=1.2), aspect="auto")
    for i in range(D.shape[0]):
        for j in range(3):
            v = D[i, j]
            if np.isfinite(v):
                t = "0" if abs(v) < 0.005 else f"{v:+.2f}"
                ax.text(j, i, t, ha="center", va="center", fontsize=7.5, fontweight="bold" if i == len(sc) else "normal",
                        color="#FFFFFF" if abs(v) > 0.8 else "#111111")
    ax.axhline(len(sc) - 0.5, color="#222222", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([dl[d] for d in ds], rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(sc) + 1)); ax.set_yticklabels([SCL[s] for s in sc] + ["all, paired (E10)"], fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("detector trained on")
    ax.set_title("change in log$_{10}$ EDSP when the detector\nis transferred (blue: better, orange: worse)", fontsize=8, loc="left")
    letter(ax, "b", dx=-0.62, dy=1.12)
    save(fig, "F10_cross_dataset.png")

# ============================================================================= Fig 11: hardware, crypto, identity spoofing
def fig_hw_crypto():
    e8 = read("E8_multilayer_AES.csv"); e13 = read("E13_system_summary.csv"); e7 = read("E7_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FW, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.85})
    ax = axes[0]
    cs = list(e8["crypto"].unique())
    pal = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
    nm = {"aes128gcm_hw": "AES-128-GCM, hardware", "aes128gcm_sw": "AES-128-GCM, software"}
    for c, col in zip(cs, pal):
        d = e8[e8["crypto"] == c].sort_values("layers")
        ax.plot(d["layers"], d["crypto_overhead_mean"] * 100, "-o", color=col, ms=3.5, lw=1.4)
        ax.plot([], [], "-o", color=col, ms=3.5, lw=1.4, label=nm.get(c, c))
    ax.set_xlabel("encryption layers L"); ax.set_ylabel("crypto energy overhead\n(% of fog energy)")
    ax.set_xticks([1, 2, 3, 5])
    ax.set_ylim(1.0, 12.5)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.3, labelspacing=0.3)
    ax.set_title("Encryption cost", fontsize=8, loc="left")
    letter(ax, "a", dx=-0.3, dy=1.12)
    ax = axes[1]
    order = ["S0_static_reactive", "S1_paper1_like", "S2_sdn_nonml", "S3_sdn_ml"]
    d = e13.set_index("system").reindex([o for o in order if o in set(e13["system"])])
    y = np.arange(len(d))
    ax.scatter(d["goodput_mean"], y, s=28, color=[SYSC[s] for s in d.index], marker="o", edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(d["attack_pass_mean"], y, s=28, color=ATTACK, marker="x", lw=1.4, zorder=3)
    for i in range(len(d)):
        ax.axhline(i, color="#F2F2F2", lw=0.5, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels(["S0", "S1", "S2", "S3"][: len(d)], fontsize=8); ax.set_ylim(len(d) - 0.5, -0.5)
    ax.set_xlim(-0.05, 1.08); ax.set_xlabel("fraction of traffic")
    lg = [Line2D([], [], marker="o", color="w", markerfacecolor=GREY, ms=5.5, label="benign goodput (colour = system)"),
          Line2D([], [], marker="x", color=ATTACK, lw=0, markeredgewidth=1.4, ms=5.5, label="spoofed attack passing")]
    fig.legend(handles=lg, loc="lower center", ncol=2, fontsize=7.5, handletextpad=0.2, columnspacing=1.6, bbox_to_anchor=(0.5, -0.03))
    ax.set_title("Identity spoofing", fontsize=8, loc="left")
    letter(ax, "b", dx=-0.3, dy=1.12)
    ax = axes[2]
    ee = e7[(e7["scenario"] == "ddos_botnet") & (e7["lb"] == "proportional") & (e7["order"] == "efficiency")]
    if not len(ee):
        ee = e7[(e7["scenario"] == "ddos_botnet")]
    ee = ee.sort_values("edsp_mean")
    y = np.arange(len(ee))
    ax.hlines(y, ee["edsp_mean"] - ee["edsp_ci95"], ee["edsp_mean"] + ee["edsp_ci95"], color="#0072B2", lw=1.2)
    ax.scatter(ee["edsp_mean"], y, s=24, color="#0072B2", zorder=3, edgecolor="white", lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels(ee["fleet"].str.replace("_", " "), fontsize=7); ax.set_ylim(len(ee) - 0.5, -0.5)
    ax.set_xlabel("EDSP, DDoS botnet\n(lower is better)")
    ax.set_title("Fog hardware mix", fontsize=8, loc="left")
    letter(ax, "c", dx=-0.62, dy=1.12)
    fig.subplots_adjust(bottom=0.25)
    save(fig, "F11_hardware_crypto_spoofing.png")

# ============================================================================= Mininet figures
MNMIT = ["none", "uniform", "layered", "layered+guard"]
MNSC = ["normal", "flash_crowd", "ddos_spoofed", "ddos_botnet"]
MNL = {"normal": "Normal", "flash_crowd": "Flash crowd", "ddos_spoofed": "DDoS, spoofed", "ddos_botnet": "DDoS, botnet"}


def fig_mininet_setup():
    fig = plt.figure(figsize=(FW, 3.6))
    ax = fig.add_axes([0.0, 0.34, 1.0, 0.66]); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
    for i, (lab, yy, c) in enumerate([("h1 client", 30, "#222222"), ("h2 client", 22, "#222222"), ("h3 client", 14, "#222222"),
                                      ("a1 attacker", 5.5, ATTACK)]):
        box(ax, 2, yy - 2.6, 14, 5.2, lab, fs=7.5, ec=c, color=c, bold=(i == 3))
        arrow(ax, (16, yy), (33, 17.5 + (yy - 17.5) * 0.25), color=c, lw=1.0, style="-")
    box(ax, 33, 9, 16, 17, "", fc="#EAF2F8", ec="#0072B2", lw=1.3)
    ax.text(41, 23.2, "s1", ha="center", fontsize=9, fontweight="bold", color="#0072B2")
    ax.text(41, 19.6, "OVS, userspace\nOpenFlow 1.3", ha="center", fontsize=7.2, linespacing=1.15)
    ax.text(41, 13.4, "table 0: classify\ntable 1: meter / ACL\ntable 2: forward", ha="center", va="center", fontsize=7.2, linespacing=1.2, color=GREY)
    box(ax, 66, 13, 14, 9, "server\nh4", fs=7.5)
    arrow(ax, (49, 17.5), (66, 17.5), color="#222222", lw=1.2, style="-")
    box(ax, 30, 28.5, 22, 7, "OS-Ken controller (OF 1.3)", fs=7.2, fc="#FFF7E6", ec="#E69F00")
    arrow(ax, (41, 26), (41, 28.5), color="#E69F00", lw=1.2, style="<|-|>")
    ax.text(42.2, 27.2, "packet-in / flow-mod", fontsize=7, color="#8A5A00", va="center")
    box(ax, 82, 3, 17.5, 31, "", fc="#FFFFFF", ec="#BBBBBB", lw=0.8, ls="--", zorder=1)
    ax.text(90.7, 31.6, "Factors", ha="center", fontsize=7.8, fontweight="bold")
    yy = 28.4
    for t in ["mode", "reactive", "hybrid", "", "mitigation", "none", "uniform drop", "layered", "layered + guard", "", "scenario", "normal, flash crowd", "spoofed, botnet"]:
        if t in ("mode", "mitigation", "scenario"):
            ax.text(83, yy, t, fontsize=7, fontweight="bold", color=GREY)
        elif t:
            ax.text(84, yy, t, fontsize=7)
        yy -= 1.95
    ax2 = fig.add_axes([0.07, 0.07, 0.86, 0.17]); ax2.set_xlim(0, 22); ax2.set_ylim(0, 1); ax2.set_yticks([])
    for s in ["left", "right", "top"]:
        ax2.spines[s].set_visible(False)
    ax2.add_patch(Rectangle((0, 0.2), 8, 0.6, fc="#E8F1F8", ec="#0072B2", lw=0.8))
    ax2.add_patch(Rectangle((8, 0.2), 4, 0.6, fc="#FBE9DD", ec=ATTACK, lw=0.8))
    ax2.add_patch(Rectangle((12, 0.2), 10, 0.6, fc="#E3F3EC", ec="#009E73", lw=0.8))
    ax2.text(4, 0.5, "pre: benign only (baseline)", ha="center", va="center", fontsize=7.2)
    ax2.text(10, 0.5, "early", ha="center", va="center", fontsize=7.2)
    ax2.text(17, 0.5, "late: scored window (t $\\geq$ 12 s)", ha="center", va="center", fontsize=7.2)
    ax2.axvline(8, color=ATTACK, lw=1.4)
    ax2.text(8.15, 0.98, "attack starts, 4000 pkt/s", color=ATTACK, fontsize=7, ha="left", va="bottom")
    ax2.set_xticks([0, 4, 8, 12, 16, 20, 22]); ax2.set_xlabel("time since start of run (s)")
    fig.text(0.0, 0.97, "a", fontsize=10, fontweight="bold", va="top")
    fig.text(0.0, 0.285, "b", fontsize=10, fontweight="bold")
    save(fig, "F12_mininet_setup.png")


def _mn_runs():
    r = pd.read_csv(os.path.join(MN, "mininet_runs.csv"))
    return r[r["error"].isna() | (r["error"] == "")]


def fig_mininet_results():
    r = _mn_runs()
    fig, axes = plt.subplots(1, 3, figsize=(FW, 3.8), sharey=True, gridspec_kw={"wspace": 0.1})
    rows = [(s, m) for s in MNSC for m in ["reactive", "hybrid"]]
    mets = [("late_ben_delivery", "Benign sessions served\n(late window, fraction)", (-0.05, 1.05), False),
            ("late_atk_pass", "Attack packets reaching\nthe server (fraction)", (-0.05, 1.05), True),
            ("late_pin_rate", "Packet-in rate at the\ncontroller (per s, log)", (30, 1e4), False)]
    offs = {mi: o for mi, o in zip(MNMIT, np.linspace(-0.3, 0.3, 4))}
    for k, (ax, (m, lab, lim, atk)) in enumerate(zip(axes, mets)):
        for mi in MNMIT:
            ys, xs, ym, xm = [], [], [], []
            for i, (s, md) in enumerate(rows):
                d = r[(r["scenario"] == s) & (r["mode"] == md) & (r["mitigation"] == mi)][m].dropna()
                for v in d:
                    ys.append(i + offs[mi]); xs.append(v)
                if len(d):
                    ym.append(i + offs[mi]); xm.append(d.mean())
            ax.scatter(xs, ys, s=7, color=MITC[mi], alpha=0.45, linewidth=0, zorder=2)
            ax.scatter(xm, ym, s=26, color=MITC[mi], marker=MITM[mi], edgecolor="white", linewidth=0.4, zorder=3, label=mi)
        if m == "late_pin_rate":
            ax.set_xscale("log"); logfmt(ax)
        ax.set_xlim(*lim)
        ax.set_xlabel(lab)
        for i in range(len(rows)):
            ax.axhline(i, color="#F2F2F2", lw=0.5, zorder=0)
        for b in (1.5, 3.5, 5.5):
            ax.axhline(b, color="#CCCCCC", lw=0.7)
        letter(ax, "abc"[k], dx=0.0, dy=1.01)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{MNL[s]}, {md}" for s, md in rows], fontsize=7)
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    # attack-free scenarios: no attack packets
    for i, (s, md) in enumerate(rows):
        if s in ("normal", "flash_crowd"):
            axes[1].text(0.5, i, "no attack traffic", ha="center", va="center", fontsize=7, color=GREY, style="italic")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.55, -0.01))
    fig.subplots_adjust(bottom=0.27)
    save(fig, "F13_mininet_results.png")


def _ticks(scn, mode, mit):
    out = []
    mit_dir = mit.replace("+", "_")
    for d in sorted(glob.glob(os.path.join(MN, "runs", f"{scn}__{mode}__{mit_dir}__r*"))):
        try:
            t0 = json.load(open(os.path.join(d, "result.json")))["t0"]
        except Exception:
            continue
        rows = []
        for line in open(os.path.join(d, "ctrl_stats.jsonl")):
            j = json.loads(line)
            if "tick" in j:
                t = j["tick"]
                rows.append({"t": t["t"] - t0, "pin": t["pin_tot"], "table": t["table_active"], "cpu": t["cpu_frac"],
                             "mit": len(t.get("mitigated", []))})
        out.append(pd.DataFrame(rows))
    return out


def fig_mininet_timeseries():
    combos = [("reactive", "none"), ("reactive", "layered+guard"), ("hybrid", "none"), ("hybrid", "layered+guard")]
    ls = {"reactive": "-", "hybrid": "-"}
    fig, axes = plt.subplots(2, 2, figsize=(FW, 4.3), sharex=True, gridspec_kw={"hspace": 0.18, "wspace": 0.28})
    for col, scn in enumerate(["ddos_botnet", "ddos_spoofed"]):
        for row, (key, lab) in enumerate([("pin", "Packet-in rate (per s, log)"), ("table", "Flow-table entries (log)")]):
            ax = axes[row, col]
            for md, mi in combos:
                runs = _ticks(scn, md, mi)
                if not runs:
                    continue
                grid = np.arange(0, 22.5, 1.0)
                A = np.vstack([np.interp(grid, d["t"].values, d[key].values) for d in runs])
                mean = A.mean(0)
                c = MODEC[md]
                style_ = "-" if mi == "none" else "--"
                ax.plot(grid, np.clip(mean, 0.5, None), style_, color=c, lw=1.5 if mi != "none" else 1.3, label=f"{md}, {mi}")
                ax.fill_between(grid, np.clip(A.min(0), 0.5, None), np.clip(A.max(0), 0.5, None), color=c, alpha=0.12, lw=0)
            ax.set_yscale("log")
            ax.axvline(8, color=ATTACK, lw=1.2)
            ax.axvspan(12, 22, color="#EDF6F1", zorder=0)
            if row == 0:
                ax.set_title(MNL[scn], fontsize=8.5, loc="left")
            if col == 0:
                ax.set_ylabel(lab)
            if row == 1:
                ax.set_xlabel("time since start (s)")
            ax.set_xlim(0, 22)
            letter(ax, "abcd"[row * 2 + col], dx=-0.2 if col else -0.2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, handlelength=2.2, bbox_to_anchor=(0.5, 1.03), columnspacing=1.2)
    axes[0, 0].text(8.3, 20, "attack\nstarts", color=ATTACK, fontsize=7, va="bottom")
    save(fig, "F14_mininet_timeseries.png")


def fig_mininet_predicates():
    mv = pd.read_csv(os.path.join(MN, "mininet_vs_simulator.csv"))
    r = _mn_runs()
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.3), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.55})
    ax = axes[0]
    # ratios for the numeric predicates
    def m(s, md, mi, col):
        d = r[(r["scenario"] == s) & (r["mode"] == md) & (r["mitigation"] == mi)][col]
        return float(d.mean())
    items = [("M1", "packet-in rate: react. / hybrid", m("ddos_spoofed", "reactive", "none", "late_pin_rate") / m("ddos_spoofed", "hybrid", "none", "late_pin_rate"), 5, True),
             ("M2", "table entries: react. / hybrid", m("ddos_spoofed", "reactive", "none", "table_peak") / m("ddos_spoofed", "hybrid", "none", "table_peak"), 5, True),
             ("M3", "first-packet p95: react. / hybrid", None, None, True),
             ("M6", "botnet leak: layered / none", m("ddos_botnet", "hybrid", "layered", "late_atk_pass") / m("ddos_botnet", "hybrid", "none", "late_atk_pass"), 0.7, False),
             ("M7", "spoofed leak: layered / none", m("ddos_spoofed", "hybrid", "layered", "late_atk_pass") / m("ddos_spoofed", "hybrid", "none", "late_atk_pass"), 0.7, False),
             ("M8", "benign kept: uniform / layered", m("ddos_spoofed", "hybrid", "uniform", "late_ben_delivery") / m("ddos_spoofed", "hybrid", "layered", "late_ben_delivery"), 1.0, False),
             ("M9", "crowd kept: layered / none", m("flash_crowd", "hybrid", "layered", "late_ben_delivery") / m("flash_crowd", "hybrid", "none", "late_ben_delivery"), 1.0, False)]
    # M3 from the shipped comparison string (910 vs 0.876 ms)
    m3 = mv[mv["id"] == "M3"]["mininet"].values[0]
    a, b = [float(t) for t in m3.replace("ms", "").split("vs")]
    items[2] = ("M3", items[2][1], a / b, 1.0, True)
    y = np.arange(len(items))
    for i, (pid, lab, val, thr, up) in enumerate(items):
        ax.scatter([val], [i], s=34, color="#0072B2", zorder=3, marker="D", edgecolor="white", lw=0.4)
        ax.plot([thr, thr], [i - 0.32, i + 0.32], color=ATTACK, lw=1.8, zorder=2)
    ax.set_xscale("log"); logfmt(ax)
    ax.set_yticks(y); ax.set_yticklabels([f"{p}  {l}" for p, l, *_ in items], fontsize=7.5); ax.set_ylim(len(items) - 0.4, -0.6)
    for rr in range(len(items)):
        ax.axhline(rr, color="#F2F2F2", lw=0.5, zorder=0)
    ax.set_xlabel("measured ratio (blue diamond)\nvs predicate threshold (orange bar)")
    ax.set_xlim(0.02, 3e3)
    letter(ax, "a", dx=-0.9)
    # (b) disagreements: detection time
    ax = axes[1]
    det = r[r["scenario"].isin(["ddos_botnet", "ddos_spoofed"]) & r["t_detect_s"].notna()].copy()
    det["t_after"] = det["t_detect_s"]
    cats = [("reactive", "none"), ("reactive", "layered+guard"), ("hybrid", "none"), ("hybrid", "layered+guard")]
    for i, (md, mi) in enumerate(cats):
        d = det[(det["mode"] == md) & (det["mitigation"] == mi)]["t_after"]
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(1).uniform(-0.12, 0.12, len(d)), s=8, color=MODEC[md], alpha=0.5, lw=0)
        if len(d):
            ax.scatter([d.mean()], [i], s=34, color=MODEC[md], marker=MODEM[md], edgecolor="white", lw=0.4, zorder=3)
    sim = read("E1_summary.csv")
    sr = sim[(sim["mode"] == "reactive") & sim["scenario"].isin(["ddos_botnet", "ddos_spoofed"])]["det_delay_s_mean"].mean()
    sh_ = sim[(sim["mode"] == "hybrid") & sim["scenario"].isin(["ddos_botnet", "ddos_spoofed"])]["det_delay_s_mean"].mean()
    ax.scatter([sr, sh_], [0.5 - 0.5, 2.5 - 0.5], s=0)  # keep limits sane
    ax.axvline(sr, color=MODEC["reactive"], lw=1.0, ls=":"); ax.axvline(sh_, color=MODEC["hybrid"], lw=1.0, ls=":")
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{md}\n{mi}" for md, mi in cats], fontsize=7); ax.set_ylim(3.5, -0.5)
    ax.set_xlabel("detection delay after the attack starts (s)")
    ax.text(0.0, 1.03, "dotted lines: simulator, same scenarios", transform=ax.transAxes, fontsize=7, color=GREY, ha="left")
    letter(ax, "b", dx=-0.36)
    save(fig, "F15_mininet_predicates.png")


ALL = [("F01", fig_architecture), ("F02", fig_design), ("F03", fig_modes), ("F04", fig_mitigation), ("F05", fig_systems),
       ("F06", fig_ml), ("F07", fig_factorial), ("F08", fig_baselines), ("F09", fig_sensitivity), ("F10", fig_crossdataset),
       ("F11", fig_hw_crypto), ("F12", fig_mininet_setup), ("F13", fig_mininet_results), ("F14", fig_mininet_timeseries),
       ("F15", fig_mininet_predicates)]


def main(only=None):
    style()
    for key, fn in ALL:
        if only and key not in only:
            continue
        try:
            fn()
            print("ok ", key)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("FAIL", key, repr(e))


if __name__ == "__main__" and globals().get("RUN_MAIN", True):
    main(sys.argv[1:] or None)
