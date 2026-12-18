"""
p2_energy.py -- security-aware energy accounting for the SDN-Fog framework (thesis objectives 1, 2 and 4)

WHAT THIS IS
  The simulator (p2_engine) counts OPERATIONS (packet-ins, polls, flow-mods, TCAM entry-seconds, detector calls, crypto work ...)
  and integrates the fog-node power itself. This module turns the counts into joules AFTER the run ("re-costing"), so the cost of every
  operation is a parameter that can be swept WITHOUT re-simulating, and so that every joule is attributed to a mechanism:

      fog compute   : static (idle/sleep)  |  dynamic: benign service | crypto on benign traffic | serving ATTACK traffic
      controller    : static  |  packet-ins of benign flows | packet-ins caused by the attack | statistics polling | mitigation flow-mods
      switch        : static  |  forwarding (per packet, per bit) | TCAM (benign / attack entries / ACL entries) | flow-mods (setup / security)
      detector      : per decision window + per inspected flow

  Two quantities the thesis asks for ("security-aware energy benchmark"):
      E_def  = cost of DEFENDING   = crypto compute + polling + mitigation flow-mods + ACL TCAM + detector     (what security costs you)
      E_att  = cost of BEING ATTACKED = fog dynamic energy spent on attack packets + attack packet-ins + attack TCAM entries + attack forwarding
  and the per-event versions  E_def / mitigation event, E_att excess during the reaction window (attack start -> first mitigation).

HONESTY: the per-operation costs below are ASSUMED unless the micro-benchmark stage (p2_bench) replaced them; each parameter carries
a `source` tag and `sweep()` shows which conclusions survive a x0.1 / x10 change of any single cost.
"""
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ parameters
# value, source ('assumed' | 'measured:<what>')   -- every number here is a MODEL INPUT, not a measurement of a specific product.
BASE = dict(
    ctrl_idle_W=(6.0, "assumed: small edge gateway running the controller"),
    ctrl_busy_W=(15.0, "assumed: same gateway at one fully used core"),
    sw_idle_W=(15.0, "assumed: small OpenFlow switch, static power"),
    e_pkt_J=(2.0e-7, "assumed: forwarding energy per packet (dynamic part)"),
    e_bit_J=(2.0e-10, "assumed: forwarding energy per bit (dynamic part)"),
    tcam_W_per_entry=(1.0e-4, "assumed: TCAM power per installed entry"),
    e_flowmod_sw_J=(2.0e-4, "assumed: switch-side energy per flow-mod (OVS-like CPU path)"),
    e_det_window_J=(dict(none=0.0, rule=3.0e-5, trust=3.0e-5, xgb=3.0e-3, emulated=3.0e-3), "assumed; replaced by p2_bench if run"),
    e_det_flow_J=(dict(none=0.0, rule=1.0e-6, trust=1.0e-6, xgb=5.0e-5, emulated=5.0e-5), "assumed; replaced by p2_bench if run"),
)


def make_params(overrides=None, scale=None, bench=None):
    """Return a flat dict of values. scale: {name: factor} multiplies a parameter (for sweeps); bench: p2_bench result (replaces detector costs)."""
    p = {k: (dict(v[0]) if isinstance(v[0], dict) else v[0]) for k, v in BASE.items()}
    src = {k: v[1] for k, v in BASE.items()}
    if bench:
        busy = p["ctrl_busy_W"] - p["ctrl_idle_W"]
        for name in ("rule", "xgb"):
            if name in bench.get("det_window_s", {}):
                p["e_det_window_J"][name] = bench["det_window_s"][name] * busy
                p["e_det_flow_J"][name] = bench["det_flow_s"].get(name, bench["det_window_s"][name]) * busy
        p["e_det_window_J"]["trust"], p["e_det_flow_J"]["trust"] = p["e_det_window_J"].get("rule", 0), p["e_det_flow_J"].get("rule", 0)
        p["e_det_window_J"]["emulated"], p["e_det_flow_J"]["emulated"] = p["e_det_window_J"].get("xgb", 0), p["e_det_flow_J"].get("xgb", 0)
        src["e_det_window_J"] = src["e_det_flow_J"] = "measured on the host CPU time x incremental controller power"
    for k, v in (overrides or {}).items():
        p[k] = v
    for k, f in (scale or {}).items():
        if isinstance(p[k], dict):
            p[k] = {a: b * f for a, b in p[k].items()}
        else:
            p[k] = p[k] * f
    p["_source"] = src
    return p


def _det_cost(series, table):
    return series.map(lambda d: table.get(d, 0.0)).astype(float)


# ------------------------------------------------------------------------------------------------ re-costing
def recost(df, prm=None):
    """Add energy columns (J) to a copy of `df` (one row per episode, v2 engine output)."""
    prm = prm or make_params()
    d = df.copy()
    T = d["T_s"].astype(float)
    dyn_ctrl = prm["ctrl_busy_W"] - prm["ctrl_idle_W"]
    # --- fog
    d["E_fog_J"] = d["energy_J"]
    # --- controller
    d["E_ctrl_static_J"] = prm["ctrl_idle_W"] * T
    d["E_ctrl_pin_ben_J"] = d["cpu_pin_ben_s"] * dyn_ctrl
    d["E_ctrl_pin_atk_J"] = d["cpu_pin_atk_s"] * dyn_ctrl
    d["E_ctrl_poll_J"] = d["cpu_poll_s"] * dyn_ctrl
    d["E_ctrl_mit_J"] = d["fm_sec"] * dyn_ctrl / d["mu_c"]               # one mod ~ one packet-in worth of controller work (1/mu_c s)
    # --- switch
    d["E_sw_static_J"] = prm["sw_idle_W"] * T
    d["E_sw_fwd_J"] = prm["e_pkt_J"] * d["sw_pkts"] + prm["e_bit_J"] * d["sw_bits"]
    d["E_sw_fwd_atk_J"] = prm["e_pkt_J"] * d["atk_pkts_off"] + prm["e_bit_J"] * d["atk_bits_off"]
    d["E_sw_tcam_J"] = prm["tcam_W_per_entry"] * d["entry_s"]
    d["E_sw_tcam_atk_J"] = prm["tcam_W_per_entry"] * d["entry_s_atk"]
    d["E_sw_tcam_acl_J"] = prm["tcam_W_per_entry"] * d["entry_s_acl"]
    d["E_sw_fm_inst_J"] = prm["e_flowmod_sw_J"] * d["fm_inst"]
    d["E_sw_fm_sec_J"] = prm["e_flowmod_sw_J"] * d["fm_sec"]
    # --- detector
    d["E_det_J"] = _det_cost(d["det_name"], prm["e_det_window_J"]) * d["det_calls"] + _det_cost(d["det_name"], prm["e_det_flow_J"]) * d["vis_flows"]
    # --- totals and the two security quantities
    d["E_total_J"] = (d["E_fog_J"] + d["E_ctrl_static_J"] + d["E_ctrl_pin_ben_J"] + d["E_ctrl_pin_atk_J"] + d["E_ctrl_poll_J"] + d["E_ctrl_mit_J"]
                      + d["E_sw_static_J"] + d["E_sw_fwd_J"] + d["E_sw_tcam_J"] + d["E_sw_fm_inst_J"] + d["E_sw_fm_sec_J"] + d["E_det_J"])
    d["E_def_J"] = (d["E_fog_dyn_cry"] + d["E_ctrl_poll_J"] + d["E_ctrl_mit_J"] + d["E_sw_fm_sec_J"] + d["E_sw_tcam_acl_J"] + d["E_det_J"])
    d["E_att_J"] = d["E_fog_dyn_atk"] + d["E_ctrl_pin_atk_J"] + d["E_sw_tcam_atk_J"] + d["E_sw_fwd_atk_J"]
    d["E_sec_ops_J"] = d["E_ctrl_poll_J"] + d["E_ctrl_mit_J"] + d["E_sw_fm_sec_J"] + d["E_sw_tcam_acl_J"] + d["E_det_J"]          # without crypto
    d["def_share"] = d["E_def_J"] / d["E_total_J"]
    d["att_share"] = d["E_att_J"] / d["E_total_J"]
    d["sec_overhead_ratio"] = d["E_def_J"] / (d["E_total_J"] - d["E_def_J"] - d["E_att_J"]).clip(lower=1e-9)
    ev = d["mit_starts"].astype(float)
    d["E_sec_per_event_J"] = np.where(ev > 0, d["E_sec_ops_J"] / np.maximum(ev, 1), np.nan)
    d["E_att_reaction_J"] = d["E_react_excess"]                                    # fog energy above the pre-attack level between attack start and first mitigation
    # --- per bit / per packet (benign traffic delivered)
    bits = d["ben_bits"].replace(0, np.nan)
    d["E_per_bit_J"] = d["E_total_J"] / bits
    d["E_fog_per_bit_J"] = d["E_fog_J"] / bits
    d["E_per_bit_nJ"] = d["E_per_bit_J"] * 1e9
    d["E_per_pkt_mJ"] = d["E_total_J"] / d["ben_pkts_srv"].replace(0, np.nan) * 1e3
    d["EDP_total"] = d["E_total_J"] * d["delay_ms"] * 1e-3
    return d


ENERGY_COLS = ["E_total_J", "E_fog_J", "E_ctrl_static_J", "E_ctrl_pin_ben_J", "E_ctrl_pin_atk_J", "E_ctrl_poll_J", "E_ctrl_mit_J", "E_sw_static_J", "E_sw_fwd_J",
               "E_sw_tcam_J", "E_sw_fm_inst_J", "E_sw_fm_sec_J", "E_det_J", "E_def_J", "E_att_J", "def_share", "att_share", "E_sec_per_event_J",
               "E_att_reaction_J", "E_per_bit_nJ", "E_per_pkt_mJ"]

DECOMP = [  # (bucket, column) for stacked breakdowns; fog buckets come straight from the engine
    ("fog static", "E_fog_static"), ("fog benign service", "E_fog_dyn_ben"), ("fog crypto (benign)", "E_fog_dyn_cry"), ("fog serving attack", "E_fog_dyn_atk"),
    ("ctrl static", "E_ctrl_static_J"), ("ctrl packet-in benign", "E_ctrl_pin_ben_J"), ("ctrl packet-in attack", "E_ctrl_pin_atk_J"),
    ("ctrl polling", "E_ctrl_poll_J"), ("ctrl mitigation", "E_ctrl_mit_J"),
    ("switch static", "E_sw_static_J"), ("switch forwarding", "E_sw_fwd_J"), ("switch TCAM", "E_sw_tcam_J"),
    ("switch flow-mod (setup)", "E_sw_fm_inst_J"), ("switch flow-mod (security)", "E_sw_fm_sec_J"), ("detector", "E_det_J"),
]


def sweep(df, group, metrics=("E_total_J", "E_def_J", "E_att_J", "def_share", "E_per_bit_nJ"), factors=(0.1, 1.0, 10.0), params=None):
    """One-at-a-time sensitivity: scale each per-operation cost by `factors`, return the mean of `metrics` per (group, parameter, factor)."""
    names = [k for k in BASE if k != "e_det_flow_J"] + ["e_det_flow_J"]
    rows = []
    for nm in names:
        for f in factors:
            r = recost(df, make_params(scale={nm: f}, **(params or {})))
            g = r.groupby(list(group))[list(metrics)].mean().reset_index()
            g.insert(len(group), "param", nm)
            g.insert(len(group) + 1, "factor", f)
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def breakdown(df, by):
    """Mean joules per bucket (stacked-bar table) for the groups in `by`."""
    cols = [c for _, c in DECOMP]
    g = df.groupby(list(by))[cols].mean()
    g.columns = [n for n, _ in DECOMP]
    return g
