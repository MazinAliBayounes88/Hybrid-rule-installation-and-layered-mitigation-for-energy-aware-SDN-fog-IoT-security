"""
p2_core.py -- shared constants, fog-node energy/delay model, benign/attack traffic model
(Paper 2: SDN-native orchestration of energy, delay and security in IoT-Fog networks)

What lives here
  * fog-node model (same constants as Paper 1: C = 20k pps/node, N = 5, 0.5/5/15 W, 1 s overload delay)
  * a *flow-level* traffic model: three protocol classes (MQTT / CoAP / HTTP) with flow arrivals,
    flow durations and per-flow packet rates, plus attack generators that differ in what an SDN
    switch can observe (spoofed sources vs. a fixed botnet vs. random destination ports)
  * the EDP-optimal node-count planner (brute force over n = 1..N)
All parameters that are *assumptions* (not calibrated from a dataset) are marked in DEFAULT_CLASSES.

v2 additions (all default to the v1 behaviour, so v1 results are reproduced exactly when the new options are left at their defaults)
  * Fleet          : heterogeneous fog hardware (per-node capacity and power), efficiency-ordered activation, three load-balancing rules
  * work weights   : packet-size dependent service demand (gamma_bytes) and a crypto cost model (per byte + per new flow)
  * new attacks    : unauthorised access = credential brute force (few sources, many short login-like flows) and scanning (few sources, ~1 packet per flow)
  * workload       : optional trace-driven benign load multiplier (e.g. the Azure Functions trace) instead of the synthetic one
"""
import math
import numpy as np
from scipy.special import erf

# ---------------------------------------------------------------- fog layer (Paper 1 constants)
N_NODES = 5
C_NODE = 20_000.0                  # packets/s one fog node can serve
FLEET_CAP = N_NODES * C_NODE
P_SLEEP, P_IDLE, P_MAX = 0.5, 5.0, 15.0     # W
DELAY_OVERLOAD_S = 1.0             # delay assigned to packets served by an overloaded node set
PPS_PER_DEVICE = 112.0             # mean offered pps per endpoint (Paper 1 calibration); an endpoint = IoT gateway
DT = 0.25                          # data-plane tick (s)
PATH_DELAY_S = 5.5e-4               # device -> ingress -> core -> fog propagation + serialisation (see topology())

CLASSES = ("mqtt", "coap", "http")
ATTACK_KINDS = ("none", "spoofed", "botnet", "randport", "bruteforce", "scan", "idspoof")
SCENARIOS = ("normal", "flash_crowd", "ddos_spoofed", "ddos_botnet", "ddos_pulsing", "ddos_randport")          # v1 set (unchanged)
SCENARIOS_UNAUTH = ("unauth_bruteforce", "unauth_scan")                                                       # v2: unauthorised access
SCENARIOS_ALL = SCENARIOS + SCENARIOS_UNAUTH
# v3: identity (ARP / host-binding) spoofing as a STANDALONE attack. Deliberately NOT part of SCENARIOS_ALL: the learned detectors are trained on SCENARIOS_ALL only,
# so this threat is UNSEEN by them (a generalisation test), and E1-E12 are unchanged.
SCENARIOS_IDSPOOF = ("spoof_identity",)
# Threat taxonomy of the thesis proposal (spoofing / DoS / unauthorised access) -> scenarios
THREATS = dict(spoofing=("ddos_spoofed",), dos=("ddos_botnet", "ddos_pulsing", "ddos_randport"), unauthorized=SCENARIOS_UNAUTH)
KINDS_LISTABLE = ("botnet", "bruteforce", "scan", "idspoof")        # a small set of real source addresses: visible in packet-ins, can be ACL-blocked
KINDS_UNKNOWN = ("randport", "scan", "idspoof")                     # destination unknown to the proactive rules: table-miss / punted, never reaches a node
KINDS_SPOOF = ("spoofed", "randport")                    # sources cannot be listed

# share = fraction of an endpoint's pps; r = packets/s inside one flow; dur_* = lognormal flow duration (s)
# These are ASSUMPTIONS unless overridden by dataset calibration (p2_data.calibrate_from_datasets).
DEFAULT_CLASSES = {
    "mqtt": dict(share=0.40, r=10.0, dur_med=300.0, dur_sig=0.8, pkt_bytes=120.0, dport=1883, source="assumed"),
    "coap": dict(share=0.20, r=20.0, dur_med=0.40,  dur_sig=0.5, pkt_bytes=80.0,  dport=5683, source="assumed"),
    "http": dict(share=0.40, r=50.0, dur_med=1.50,  dur_sig=0.8, pkt_bytes=600.0, dport=80,   source="assumed"),
}
DEFAULT_ATTACK = dict(botnet_pkts_per_flow=5.0, attack_pkt_bytes=60.0, n_bots=50, source="assumed")
# v2: unauthorised-access generators. ASSUMED unless replaced by dataset calibration (p2_data2.calibrate_attacks).
#   bruteforce: n_src sources each opening many short login-like flows (ppf packets/flow); offered pps = intensity * pps_frac * FLEET_CAP
#   scan      : n_src sources probing random ports (about one packet per flow); the probes never reach a service
UNAUTH_DEFAULTS = dict(bf_ppf=8.0, bf_src=3, bf_pps_frac=0.04, bf_pkt_bytes=90.0, scan_ppf=1.2, scan_src=2, scan_pps_frac=0.04,
                       scan_pkt_bytes=60.0, source="assumed")
# v3: identity spoofing (forged ARP / gratuitous-ARP / host-location frames that claim a victim endpoint's address from n_src real attacker PORTS).
#   - the forged frames are table-miss frames punted to the controller (control-plane load, like a scan) and never reach a fog node;
#   - while forged bindings are accepted, a fraction pz of the benign packets addressed to the victim class is MISDIRECTED (black-holed): pz rises with time
#     constant tau_rise_s toward poison_max, and decays after the attack with ttl_s (natural binding ageing) or, once the controller has blocked the
#     attacker ports (ACL), with fix_s (the controller re-asserts the correct binding);
#   - only per-port blocking (ACL / layered / oracle) removes the cause; meters and uniform drops do not.
# ALL of these numbers are ASSUMED unless replaced by dataset calibration (spoof_ppf, spoof_pkt_bytes, spoof_src); E13 sweeps poison_max, ttl_s and fix_s.
SPOOF_DEFAULTS = dict(spoof_ppf=1.0, spoof_src=2, spoof_pps_frac=0.04, spoof_pkt_bytes=60.0, poison_max=0.6, tau_rise_s=3.0, ttl_s=30.0, fix_s=2.0, source="assumed")
BENIGN_SINGLE_PKT_FRAC = 0.03      # share of benign flows that consist of a single packet


def topology(n_access=4, n_fog=N_NODES):
    """Small NetworkX topology (device -> access switch -> core -> gateway switch -> fog nodes).
    Returns (graph, mean one-way path delay in s). Used only for the propagation term of the delay."""
    import networkx as nx
    g = nx.Graph()
    g.add_edge("core", "gw", lat=1.5e-4, bw=10e9)
    for a in range(n_access):
        g.add_edge(f"acc{a}", "core", lat=1.5e-4, bw=10e9)
        g.add_edge(f"dev{a}", f"acc{a}", lat=1.5e-4, bw=1e9)
    for f in range(n_fog):
        g.add_edge("gw", f"fog{f}", lat=1.0e-4, bw=10e9)
    lens = []
    for a in range(n_access):
        for f in range(n_fog):
            p = nx.shortest_path(g, f"dev{a}", f"fog{f}", weight="lat")
            lens.append(sum(g[u][v]["lat"] for u, v in zip(p[:-1], p[1:])))
    return g, float(np.mean(lens))


# ---------------------------------------------------------------- fog node energy / delay
def node_energy_power(n_active, n_waking, util):
    """Instantaneous fleet power (W): active nodes linear in utilisation, waking nodes idle, rest asleep."""
    n_sleep = N_NODES - n_active - n_waking
    return n_active * (P_IDLE + (P_MAX - P_IDLE) * util) + n_waking * P_IDLE + n_sleep * P_SLEEP


def node_delay(lam_per_node):
    """M/M/1 sojourn time; overloaded nodes get the fixed penalty (as in Paper 1)."""
    if lam_per_node >= 0.999 * C_NODE:
        return DELAY_OVERLOAD_S
    return 1.0 / (C_NODE - lam_per_node)


def edp_interval(n, load_pps, tau=1.0):
    """E*D of an interval for n always-on nodes under load_pps (planner objective)."""
    n = max(1, min(N_NODES, int(n)))
    util = min(1.0, load_pps / (n * C_NODE))
    e = tau * node_energy_power(n, 0, util)
    d = node_delay(load_pps / n)
    return e * d


def best_n(load_pps):
    """Brute-force EDP-optimal node count (the exact solution of the optimisation Paper 1 solved in closed form)."""
    if load_pps >= N_NODES * C_NODE * 0.999:
        return N_NODES
    vals = [edp_interval(n, load_pps) for n in range(1, N_NODES + 1)]
    return int(np.argmin(vals)) + 1


# ---------------------------------------------------------------- v2: heterogeneous fleet
# Archetypes are ANCHORED on the Paper-1 node ("ref": 20k pps, 0.5/5/15 W) and are ASSUMPTIONS, not measurements of a product.
# "efficient" = newer node (40 % less power at the same speed); "legacy" = older node (60 % of the speed, ~1.5-2x the power).
NODE_TYPES = dict(
    ref=dict(C=C_NODE, P_sleep=P_SLEEP, P_idle=P_IDLE, P_max=P_MAX),
    efficient=dict(C=C_NODE, P_sleep=0.3, P_idle=3.0, P_max=9.0),
    legacy=dict(C=12_000.0, P_sleep=1.0, P_idle=8.0, P_max=22.0),
    big=dict(C=40_000.0, P_sleep=1.0, P_idle=10.0, P_max=30.0),
    small=dict(C=10_000.0, P_sleep=0.3, P_idle=2.5, P_max=7.0),
)
FLEET_PRESETS = {
    "homog_ref": ["ref"] * 5,
    "homog_efficient": ["efficient"] * 5,
    "homog_legacy": ["legacy"] * 5,
    "mixed_3eff_2leg": ["efficient"] * 3 + ["legacy"] * 2,
    "mixed_2eff_3leg": ["efficient"] * 2 + ["legacy"] * 3,
    "big_little": ["big"] * 2 + ["small"] * 3,
}


class Fleet:
    """Fog nodes with individual capacity / power. Active nodes are always a PREFIX of the activation order (default: most
    energy-efficient first, key = P_max / C, i.e. joules per packet at full load); `lb` decides how the offered work is split over
    the active nodes:  proportional (split ~ capacity: equal utilisation, this is Paper 1's rule for identical nodes),
    equal (same pps to every node: slow nodes saturate first) or fill (consolidate on the most efficient nodes up to rho_cap).
    For N identical nodes and lb = proportional this reduces EXACTLY to the v1 closed forms (node_energy_power / node_delay)."""

    def __init__(self, nodes=None, order="efficiency", lb="proportional", rho_cap=0.85):
        if nodes is None:
            nodes = ["ref"] * N_NODES
        nodes = [dict(NODE_TYPES[n]) if isinstance(n, str) else dict(n) for n in nodes]
        key = dict(efficiency=lambda d: d["P_max"] / d["C"], idle=lambda d: d["P_idle"] / d["C"], capacity=lambda d: -d["C"],
                   worst=lambda d: -d["P_max"] / d["C"], none=lambda d: 0.0)[order]
        nodes = sorted(nodes, key=key)                      # stable: ties keep the given order
        self.nodes, self.lb, self.rho_cap = nodes, lb, rho_cap
        self.N = len(nodes)
        self.C = np.array([d["C"] for d in nodes], float)
        self.Ps = np.array([d["P_sleep"] for d in nodes], float)
        self.Pi = np.array([d["P_idle"] for d in nodes], float)
        self.Pm = np.array([d["P_max"] for d in nodes], float)
        self.cumC = np.concatenate([[0.0], np.cumsum(self.C)])
        self.cumPi = np.concatenate([[0.0], np.cumsum(self.Pi)])
        self.cumPm = np.concatenate([[0.0], np.cumsum(self.Pm)])
        self.sumPs_tail = np.concatenate([np.cumsum(self.Ps[::-1])[::-1], [0.0]])      # sum of P_sleep over nodes j..N-1
        self.cap_total = float(self.cumC[-1])
        self.homog = bool(np.allclose(self.C, self.C[0]) and np.allclose(self.Pi, self.Pi[0]) and np.allclose(self.Pm, self.Pm[0]))

    # --- load split over the first n active nodes (offered work in pps) ---
    def alloc(self, n, L):
        C = self.C[:n]
        if self.lb == "proportional":
            return L * C / C.sum()
        if self.lb == "equal":
            return np.full(n, L / n)
        # fill: consolidate on the most efficient nodes up to rho_cap * C, spill the rest proportionally
        lam = np.zeros(n)
        rem = L
        for i in range(n):
            t = min(rem, self.rho_cap * C[i])
            lam[i] = t
            rem -= t
        if rem > 1e-9:
            lam += rem * C / C.sum()
        return lam

    def serve(self, n, n_wk, L):
        """One tick at offered work L (pps) with n active and n_wk waking nodes.
        Returns (served_pps, static_W, dynamic_W, mean_delay_s, overloaded, util_mean)."""
        n = int(max(1, min(self.N, n)))
        n_wk = int(max(0, min(self.N - n, n_wk)))
        static = self.cumPi[n] + (self.cumPi[n + n_wk] - self.cumPi[n]) + self.sumPs_tail[n + n_wk]
        if self.lb == "proportional":
            capn = self.cumC[n]
            srv = min(L, capn)
            util = srv / capn if capn > 0 else 0.0
            dyn = (self.cumPm[n] - self.cumPi[n]) * util
            over = L >= 0.999 * capn
            delay = DELAY_OVERLOAD_S if over else (n / (capn - srv))
            return srv, static, dyn, delay, bool(over), util
        lam = self.alloc(n, L)
        C = self.C[:n]
        srv_i = np.minimum(lam, C)
        over_i = lam >= 0.999 * C
        util_i = srv_i / C
        dyn = float(((self.Pm[:n] - self.Pi[:n]) * util_i).sum())
        d_i = np.where(over_i, DELAY_OVERLOAD_S, 1.0 / np.maximum(C - lam, 1e-9))
        srv = float(srv_i.sum())
        delay = float((srv_i * d_i).sum() / srv) if srv > 0 else 0.0
        return srv, float(static), dyn, delay, bool(over_i.any()), float(srv / C.sum())

    def edp_interval(self, n, L, tau=1.0):
        srv, st, dy, d, over, _ = self.serve(n, 0, L)
        return tau * (st + dy) * d

    def best_n(self, L):
        if L >= self.cap_total * 0.999:
            return self.N
        vals = [self.edp_interval(n, L) for n in range(1, self.N + 1)]
        return int(np.argmin(vals)) + 1

    def best_subset(self, L):
        """Brute force over ALL 2^N non-empty subsets (proportional split): validates the prefix-activation shortcut."""
        import itertools
        best, bs = None, None
        for r in range(1, self.N + 1):
            for sub in itertools.combinations(range(self.N), r):
                C = self.C[list(sub)]
                capn = C.sum()
                srv = min(L, capn)
                util = srv / capn
                p = self.Pi[list(sub)].sum() + (self.Pm[list(sub)] - self.Pi[list(sub)]).sum() * util + self.Ps.sum() - self.Ps[list(sub)].sum()
                over = L >= 0.999 * capn
                d = DELAY_OVERLOAD_S if over else r / (capn - srv)
                v = p * d
                if best is None or v < best - 1e-15:
                    best, bs = v, sub
        return bs, best


# ---------------------------------------------------------------- v2: service demand (packet size, crypto)
# The default fog capacity C_NODE is "packets/s at the reference packet size B_REF". Work units per packet:
#     w = (1 - gamma) + gamma * bytes / B_REF            (gamma = byte-proportional share of the service demand; 0 = size-independent, v1)
#       + crypto_cpb * bytes / CYC_PER_PKT               (symmetric crypto on every packet that reaches a node)
# and every NEW flow that reaches a node costs   hs_cycles / CYC_PER_PKT   extra work units (key exchange / login verification).
B_REF = 304.0                      # mean benign packet size of DEFAULT_CLASSES weighted by packet share (0.4*120 + 0.2*80 + 0.4*600)
CYC_PER_PKT = 75_000.0             # CPU cycles that one reference packet costs a node: 1.5 GHz / 20 kpps. ASSUMED node class.
CRYPTO_PRESETS = {                 # cycles per byte, cycles per new flow. ASSUMED defaults; the notebook replaces them by Colab micro-benchmarks x slowdown
    "none": dict(cpb=0.0, hs=0.0),
    "chacha20poly1305": dict(cpb=5.0, hs=1.2e6),
    "aes128gcm_hw": dict(cpb=1.5, hs=1.2e6),
    "aes128gcm_sw": dict(cpb=20.0, hs=1.2e6),
}


def crypto_params(c):
    """cfg['crypto'] is a preset name or a dict(cpb, hs)."""
    if isinstance(c, dict):
        return float(c.get("cpb", 0.0)), float(c.get("hs", 0.0))
    p = CRYPTO_PRESETS[c]
    return p["cpb"], p["hs"]


# ---------------------------------------------------------------- lognormal helpers
def lognorm_cdf(x, med, sig):
    x = np.maximum(np.asarray(x, float), 1e-12)
    return 0.5 * (1.0 + erf(np.log(x / med) / (sig * math.sqrt(2.0))))


def lognorm_mean(med, sig):
    return med * math.exp(sig * sig / 2.0)


class ClassModel:
    """Per-class derived quantities for D endpoints, tick dt and ring horizon H ticks.

    * lam      : flow arrivals / s (whole population) that keep the offered pps at share*PPS_PER_DEVICE*D
    * live_ss  : steady-state number of concurrent flows (Little's law)
    * pmf      : P(flow lives b ticks), b = 1..H   (b = round(duration/dt), at least 1)
    * p_perm   : P(duration longer than the ring horizon) -> flow never ends inside the episode
    * res_pmf  : equilibrium residual-life pmf used to initialise the live flows at t = 0
    """

    def __init__(self, name, p, D, dt, H):
        self.name = name
        self.r = float(p["r"])
        self.bytes = float(p["pkt_bytes"])
        self.dport = int(p["dport"])
        mean_dur = lognorm_mean(p["dur_med"], p["dur_sig"])
        self.mean_dur = mean_dur
        self.live_ss = p["share"] * PPS_PER_DEVICE * D / self.r
        self.lam = self.live_ss / mean_dur
        edges = (np.arange(0, H + 1) + 0.5) * dt
        edges[0] = 0.0
        cdf = lognorm_cdf(edges, p["dur_med"], p["dur_sig"])
        cdf[0] = 0.0
        self.pmf = np.diff(cdf)                      # b = 1..H
        self.p_perm = float(max(0.0, 1.0 - cdf[-1]))
        t = (np.arange(1, H + 1) - 0.5) * dt
        surv = 1.0 - lognorm_cdf(t, p["dur_med"], p["dur_sig"])
        res = surv * dt / mean_dur
        if res.sum() > 1.0:                       # discretisation can overshoot slightly
            res = res / res.sum()
        self.res_pmf = res
        self.res_perm = float(max(0.0, 1.0 - res.sum()))
        self.pmf2 = np.concatenate([self.pmf, self.pmf])
        self.res2 = np.concatenate([self.res_pmf, self.res_pmf])


# ---------------------------------------------------------------- v2: scalar anomaly score of one telemetry vector (adaptive monitoring, trust detector)
def anomaly_score(vec, k=1.0):
    """0..1 score from OpenFlow-observable telemetry: [pps_ratio, cls_max_ratio, bpp_ratio, occ, nf_ratio, sp_frac, topsrc, entropy, pin_ratio]."""
    def pos(x, scale):
        return 0.0 if not np.isfinite(x) else max(x, 0.0) / scale
    a = max(pos(vec[0] - 1.0, 2.0), pos(vec[1] - 1.0, 2.0), pos(vec[4] - 1.0, 4.0), pos(vec[6] / 10.0 - 0.3, 1.0))
    return float(min(1.0, k * a))


# ---------------------------------------------------------------- scenario profile
def make_profile(scn, T, dt, rng, atk_intensity=1.0, n_bots=50, flash_mult=2.0, bot_ppf=5.0, unauth=None, workload=None, spoof=None):
    """Time series that drive one episode: benign arrival multiplier m(t) and offered attack pps.
    unauth  : dict overriding UNAUTH_DEFAULTS (brute-force / scan generator).
    workload: optional 1-D array (mean ~1) of a real load trace, resampled onto the episode; replaces the synthetic sinusoid + AR(1)."""
    n = int(round(T / dt))
    t = np.arange(n) * dt
    # benign temporal structure: slow sinusoid + AR(1) noise (needed so a forecaster has something to learn)
    ar = np.zeros(n)
    eps = rng.normal(0, 0.04, n)
    for i in range(1, n):
        ar[i] = 0.9 * ar[i - 1] + eps[i]
    m = 1.0 + 0.10 * np.sin(2 * np.pi * t / max(T, 1.0) + rng.uniform(0, 2 * np.pi)) + ar
    m = np.clip(m, 0.5, 1.6)
    if workload is not None:
        w = np.asarray(workload, float)
        w = w / max(w.mean(), 1e-9)
        # random window of the trace, stretched onto the episode (a trace minute is compressed into a few seconds)
        span = max(8, min(len(w), int(rng.integers(max(8, len(w) // 4), len(w) + 1))))
        s0 = int(rng.integers(0, len(w) - span + 1))
        seg = w[s0:s0 + span]
        m = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg) * (1.0 + 0.5 * ar)
        m = np.clip(m, 0.3, 2.5)
    atk_pps = np.zeros(n)
    kind, tgt = "none", None
    a0 = a1 = None
    n_src = int(n_bots)
    ppf = None
    if scn == "flash_crowd":
        f0 = rng.uniform(0.25, 0.45) * T
        m = m * np.where((t >= f0) & (t < f0 + 0.20 * T), flash_mult, 1.0)
    elif scn.startswith("ddos"):
        a0 = rng.uniform(0.25, 0.40) * T
        a1 = min(a0 + 0.5 * T, T - 10.0)
        on = (t >= a0) & (t < a1)
        if scn == "ddos_pulsing":
            on = on & (((t - a0) % 20.0) < 8.0)
        atk_pps = on * (atk_intensity * FLEET_CAP)
        kind = {"ddos_spoofed": "spoofed", "ddos_botnet": "botnet", "ddos_pulsing": "botnet", "ddos_randport": "randport"}[scn]
        tgt = None if kind == "randport" else rng.choice(["mqtt", "http"])
    elif scn.startswith("unauth"):
        u = dict(UNAUTH_DEFAULTS)
        u.update(unauth or {})
        a0 = rng.uniform(0.25, 0.40) * T
        a1 = min(a0 + 0.5 * T, T - 10.0)
        on = (t >= a0) & (t < a1)
        if scn == "unauth_bruteforce":
            kind, tgt = "bruteforce", rng.choice(["mqtt", "http"])
            atk_pps = on * (atk_intensity * u["bf_pps_frac"] * FLEET_CAP)
            n_src, ppf = int(u["bf_src"]), float(u["bf_ppf"])
        elif scn == "unauth_scan":
            kind, tgt = "scan", None
            atk_pps = on * (atk_intensity * u["scan_pps_frac"] * FLEET_CAP)
            n_src, ppf = int(u["scan_src"]), float(u["scan_ppf"])
        else:
            raise ValueError(scn)
    elif scn == "spoof_identity":
        u = dict(SPOOF_DEFAULTS)
        u.update(spoof or {})
        a0 = rng.uniform(0.25, 0.40) * T
        a1 = min(a0 + 0.5 * T, T - 10.0)
        on = (t >= a0) & (t < a1)
        kind, tgt = "idspoof", rng.choice(["mqtt", "http"])                 # the victim endpoint class (broker / gateway) whose identity is forged
        atk_pps = on * (atk_intensity * u["spoof_pps_frac"] * FLEET_CAP)
        n_src, ppf = int(u["spoof_src"]), float(u["spoof_ppf"])
    if ppf is None:
        ppf = {"spoofed": 1.0, "randport": 1.0, "botnet": float(bot_ppf), "none": 1.0}[kind]
    return dict(m=m, atk_pps=atk_pps, kind=kind, target=tgt, a0=a0, a1=a1, n_bots=int(n_bots), n_src=int(n_src),
                atk_ppf=float(ppf), scn=scn)
