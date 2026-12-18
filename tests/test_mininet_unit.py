"""Unit test of the pure-Python parts of p2_mininet.py (no Mininet, no OVS, no root): the core run set covers every predicate, predicates evaluate mechanically,
M3's 'nothing answered = infinite delay' rule, summarize / figure on crafted numbers.  The numbers below are CRAFTED, they are not results."""
import os, sys, math, tempfile
sys.path.insert(0, os.environ.get('P2_CODE') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'code'))
import pandas as pd
import p2_mininet as M


def make(over=None):
    rows = []
    for s, m, g in M.CORE:
        r = dict(scenario=s, mode=m, mitigation=g, rep=0, error="", late_pin_rate=148.0 if m == "hybrid" else 4000.0 if s.startswith("ddos") else 120.0,
                 table_peak=9.0 if m == "hybrid" else 12000.0 if s.startswith("ddos") else 400.0, late_rtt1_p95_ms=0.8 if m == "hybrid" else 900.0, late_setup_fail=0.0,
                 late_ben_delivery=1.0, late_atk_pass=1.0 if s.startswith("ddos") else float("nan"), detected=False, acl_sources=0, t_detect_s=float("nan"),
                 detected_before_attack=False)
        if s != "normal":
            r["detected"] = True
        if g in ("layered", "uniform") and s.startswith("ddos"):
            r["late_atk_pass"] = 0.04 if g == "layered" else 0.3
            r["late_ben_delivery"] = 0.65 if g == "layered" else 0.44
        if g == "layered" and s == "ddos_botnet":
            r["acl_sources"] = 40
        if g == "layered" and s == "flash_crowd":
            r["late_ben_delivery"] = 0.46
        rows.append(r)
    d = pd.DataFrame(rows)
    for k, f in (over or {}).items():
        d = f(d)
    return d


def holds(d):
    S = M.summarize(d)
    C = M.compare_with_sim(S, None)
    return dict(zip(C.id, C.holds)), C


def main():
    assert len(M.CORE) == 11 and len(set(M.CORE)) == 11
    h, C = holds(make())
    assert h == {f"M{i}": "YES" for i in range(1, 10)}, h              # every predicate is evaluable from the core runs alone
    # directions can flip
    h, _ = holds(make(dict(a=lambda d: d.assign(late_pin_rate=d.late_pin_rate.where(~((d.scenario == "ddos_spoofed") & (d["mode"] == "reactive") & (d.mitigation == "none")), 100.0)))))
    assert h["M1"] == "NO", h
    h, _ = holds(make(dict(a=lambda d: d.assign(detected=d.detected.where(d.scenario != "normal", True)))))
    assert h["M4"] == "NO", h
    h, _ = holds(make(dict(a=lambda d: d.assign(acl_sources=0))))
    assert h["M5"] == "NO", h
    # M3: no benign first packet answered at all = infinite delay (YES), but NaN with answered sessions = not evaluable
    nanrtt = lambda d, sf: d.assign(late_rtt1_p95_ms=d.late_rtt1_p95_ms.where(~((d.scenario == "ddos_spoofed") & (d["mode"] == "reactive") & (d.mitigation == "none")), float("nan")),
                                    late_setup_fail=d.late_setup_fail.where(~((d.scenario == "ddos_spoofed") & (d["mode"] == "reactive") & (d.mitigation == "none")), sf))
    h, _ = holds(make(dict(a=lambda d: nanrtt(d, 1.0))))
    assert h["M3"] == "YES", h
    h, _ = holds(make(dict(a=lambda d: nanrtt(d, 0.2))))
    assert h["M3"] == "n/a", h
    # a missing run makes its predicates n/a, never YES
    d = make()
    d = d[~((d.scenario == "flash_crowd") & (d.mitigation == "layered"))]
    h, _ = holds(d)
    assert h["M9"] == "n/a", h
    out = tempfile.mkdtemp()
    M.figure(M.summarize(make()), os.path.join(out, "f.png"))
    assert os.path.getsize(os.path.join(out, "f.png")) > 5000
    print("ALL MININET UNIT TESTS PASSED (crafted numbers; the Mininet runs themselves need Linux + root)")


if __name__ == "__main__":
    main()
