"""
p2_engine.py -- hybrid fluid / discrete-event SDN-Fog simulator (Paper 2)

Design (why it is "SDN-native")
  * DATA PLANE   : fluid model advanced in ticks of dt seconds. State = flow populations per protocol class,
                   an OpenFlow-style flow table (capacity K, idle timeout, LRU/random eviction), a switch->controller
                   packet-in channel with a rate cap, meters, ACL entries and a group table that spreads admitted
                   traffic over the active fog nodes.
  * CONTROL PLANE: SimPy processes. A controller polls flow statistics every `poll` seconds; the poll costs controller
                   CPU (proportional to the number of table entries) and control messages; the reply, the detector,
                   the mitigation logic and the node-scaling policy then run, and every decision is *actuated* after the
                   flow-mod / meter-mod / wake-up latency, so staleness and actuation delay are first-class effects.
  * Three rule-installation modes:
        reactive  : table-miss -> packet-in -> controller installs one exact-match entry per flow
        proactive : wildcard rules per service class + group-select; no packet-in for known classes; default = drop
        hybrid    : proactive wildcards for known classes, sampled packet-in for visibility, metered table-miss for the rest
  * Mitigation primitives: uniform drop (Paper 1), class meter, source ACL, layered (meter + ACL), oracle (upper bound).
  * v5 stronger baselines (off by default): per-source rate limiter (mitigation='ratelimit') and a standing per-class token bucket with burst (tb_k > 0).

v2 (all new options default to the v1 behaviour; with defaults the v1 numbers are reproduced exactly -- tests/test_regression.py):
  * heterogeneous fog fleet (p2_core.Fleet) with efficiency-ordered activation and three load-balancing rules
  * work units: packet-size dependent service demand (gamma_bytes), crypto per byte and per new flow, brute-force verification cost
  * unauthorised-access attacks (bruteforce, scan) and the matching ACL / telemetry paths
  * adaptive reconfiguration of the polling interval and the packet-in sampling rate (reconf = "adaptive")
  * detector = rule | xgb | trust (stateful reputation score) | emulated (flow-level TPR/FPR measured on a real dataset, window vote)
  * operation counters (packet-ins, flow-mods, TCAM entry-seconds, CPU-seconds, detector calls, ...) for the post-hoc energy model p2_energy.py

Everything the controller "knows" is derived from quantities an OpenFlow controller can really read
(flow/table/port/meter counters); ground truth (attack vs benign) is used only for metrics and for the oracle bound.
"""
import math
import numpy as np
import simpy

from p2_core import (N_NODES, C_NODE, FLEET_CAP, P_IDLE, P_MAX, P_SLEEP, DELAY_OVERLOAD_S, DT, PATH_DELAY_S,
                     CLASSES, DEFAULT_CLASSES, DEFAULT_ATTACK, BENIGN_SINGLE_PKT_FRAC, ClassModel, make_profile,
                     node_energy_power, node_delay, best_n, Fleet, FLEET_PRESETS, UNAUTH_DEFAULTS, SPOOF_DEFAULTS, KINDS_LISTABLE, KINDS_UNKNOWN,
                     B_REF, CYC_PER_PKT, crypto_params, anomaly_score)

FEATS = ["pps_ratio", "cls_max_ratio", "bpp_ratio", "occ", "nf_ratio", "sp_frac", "topsrc", "entropy", "pin_ratio"]

DEFAULTS = dict(
    scale=200, scenario="normal", T=240.0, dt=DT,
    mode="hybrid", K=16000, evict="lru", tau_idle=10.0,
    poll=2.0, mu_c=6000.0, pin_cap=4000.0, buf_c=3000.0, nu=2e-5, entries_per_reply=50,
    t_install=0.02, rtt=0.002, mod_rate=2000.0, t_wake=2.0,
    sample_rate=0.05, punt_meter=2400.0,
    mitigation="layered", uniform_f=0.7, meter_k=1.5, release_polls=2,
    base_gate_flag=0.0,               # 0: baseline skips windows where the attack is truly on (mild oracle); 1: skips only flagged windows
    guard_k=0.0,                      # standing "guard" meter per class = guard_k x learned class rate (0 = off); see _update_guard
    detector="rule", node_policy="analytic", forecaster="reactive", margin=0.15,
    atk_intensity=1.0, flash_mult=2.0, n_bots=50,
    classes=DEFAULT_CLASSES, attack=DEFAULT_ATTACK,
    collect_windows=False, warmup_polls=2,
    # ---- v2 options (defaults = v1 behaviour)
    fleet=None, lb="proportional", fleet_order="efficiency",          # hardware: preset name / list of node types / None = 5 identical nodes
    gamma_bytes=0.0, b_ref=B_REF, crypto="none", cyc_per_pkt=CYC_PER_PKT, auth_cycles=1.5e5,
    unauth=UNAUTH_DEFAULTS, workload=None, spoof=None,          # spoof: identity-spoofing generator (None = SPOOF_DEFAULTS); only read by scenario spoof_identity
    reconf="static", poll_min=0.5, poll_max=5.0, s_min=0.01, s_max=0.30,
    emu_tpr=None, emu_fpr=0.02, emu_theta=0.15, emu_min_flows=5, hs_frac=None,
    # ---- v5 options: STRONGER BASELINES (defaults = off, so every earlier number is reproduced exactly; tests/test_regression.py, tests/test_baselines.py)
    #   mitigation="ratelimit": per-SOURCE rate limiter. Same visibility as the ACL (only sources that appear in the (sampled) packet-ins can get a meter, same install
    #       delay and the same flow-mod / TCAM cost), but a listed source is limited to rl_mult x the benign per-endpoint packet rate instead of being dropped:
    #       pass fraction q = min(1, rl_mult * p_dev / source_rate).  rl_mult = 0 reproduces the ACL exactly.  It cannot enumerate spoofed / random sources.
    #   tb_k > 0: STANDING per-class token bucket installed at t = 0 with NO detector and NO learning: rate = tb_k x the provisioned (nominal) class packet rate,
    #       depth = tb_burst_s seconds of that rate.  Unlike guard_k (learned baseline, no burst) it uses the operator's static provisioning figure.
    rl_mult=2.0, tb_k=0.0, tb_burst_s=1.0,
)
# fraction of NEW flows of a class that need a fresh key exchange (the rest reuse a session / resume). ASSUMED; swept in E8.
HS_FRAC_DEFAULT = dict(mqtt=1.0, coap=0.05, http=0.5)
N_BASE_RULES = 8        # 3 class wildcards + default + group + meters/housekeeping


class Episode:
    """One simulated run. Usage: Episode(cfg, seed, ml).run() -> dict of metrics."""

    # ------------------------------------------------------------------ construction
    def __init__(self, cfg, seed, ml=None):
        c = dict(DEFAULTS)
        c.update(cfg)
        self.c, self.ml, self.seed = c, (ml or {}), seed
        self.rng = np.random.default_rng(seed)
        self.dt = dt = float(c["dt"])
        self.n = int(round(c["T"] / dt))
        self.H = H = self.n + 2
        self.HI = max(2, int(round(c["tau_idle"] / dt)))
        self.D = D = int(c["scale"])
        self.cm = [ClassModel(k, c["classes"][k], D, dt, H) for k in CLASSES]
        self.prof = make_profile(c["scenario"], c["T"], dt, self.rng, c["atk_intensity"], c["n_bots"],
                                 c["flash_mult"], c["attack"]["botnet_pkts_per_flow"], unauth=c["unauth"], workload=c["workload"], spoof=c["spoof"])
        self.kind = self.prof["kind"]
        self.tgt = None if self.prof["target"] is None else CLASSES.index(self.prof["target"])
        self.victim, self.pz, self.pz_peak, self.sp = None, 0.0, 0.0, None
        if self.kind == "idspoof":                                          # forged frames are not traffic of the victim class: only the binding is attacked
            self.victim, self.tgt = self.tgt, None
            self.sp = dict(SPOOF_DEFAULTS)
            self.sp.update(c["spoof"] or {})
        self.B = int(self.prof["n_src"])                                  # number of distinct (listable) attack sources
        self.atk_bytes = float(c["attack"]["attack_pkt_bytes"])
        if self.kind == "bruteforce":
            self.atk_bytes = float(c["unauth"]["bf_pkt_bytes"])
        elif self.kind == "scan":
            self.atk_bytes = float(c["unauth"]["scan_pkt_bytes"])
        elif self.kind == "idspoof":
            self.atk_bytes = float(self.sp["spoof_pkt_bytes"])
        # --- v2: fleet, work units
        fl = c["fleet"]
        if fl is None:
            self.fleet = Fleet(None, order=c["fleet_order"], lb=c["lb"])
        elif isinstance(fl, Fleet):
            self.fleet = fl
        else:
            self.fleet = Fleet(FLEET_PRESETS[fl] if isinstance(fl, str) else fl, order=c["fleet_order"], lb=c["lb"])
        self.N = self.fleet.N
        self.cap_ref = FLEET_CAP if self.fleet.homog and self.N == N_NODES and abs(self.fleet.C[0] - C_NODE) < 1e-9 else self.fleet.cap_total
        cpb, hs = crypto_params(c["crypto"])
        cyc, gam = float(c["cyc_per_pkt"]), float(c["gamma_bytes"])
        bytes_k = np.array([cm.bytes for cm in self.cm])
        self.w0 = (1.0 - gam) + gam * bytes_k / c["b_ref"]                 # base work per benign packet, per class
        self.wc = cpb * bytes_k / cyc                                      # crypto work per benign packet, per class
        self.wa0 = (1.0 - gam) + gam * self.atk_bytes / c["b_ref"]
        self.wac = cpb * self.atk_bytes / cyc
        self.hs_w = hs / cyc                                               # work per NEW flow that reaches a node (key exchange)
        hf = c["hs_frac"] or HS_FRAC_DEFAULT
        self.hs_frac = np.array([float(hf.get(k, 1.0)) for k in CLASSES])
        self.fw_a = ((self.hs_w + float(c["auth_cycles"]) / cyc) if self.kind == "bruteforce" else 0.0)   # work per attack flow
        self.poll_cur = float(c["poll"])
        self.s_cur = float(c["sample_rate"])
        self.a_ema = 0.0
        self._vis_counts = (0, 0)
        self._det = None
        mode = c["mode"]
        self.perflow = mode == "reactive"
        self.lam_dev = sum(cm.lam for cm in self.cm) / D          # benign flows/s per endpoint (baseline)

        # --- flow-state (rows 0..2 = benign classes, row 3 = attack)
        self.live = np.zeros((3, H))
        self.n_live = np.zeros(3)
        self.pend = np.zeros(3)
        self.idle = np.zeros((4, self.HI))
        self.n_idle = np.zeros(4)
        self.head = 0
        self.ihead = 0
        for k, cm in enumerate(self.cm):
            self.live[k] = cm.live_ss * cm.res_pmf          # bucket b-1 finishes after b ticks (head = 0)
            self.n_live[k] = cm.live_ss
            if self.perflow:
                self.idle[k, :] = cm.lam * dt               # entries of recently finished flows
        self.n_perm = np.array([cm.live_ss * cm.res_perm for cm in self.cm])
        self.n_idle = self.idle.sum(axis=1)
        self.n_acl = 0.0

        # --- control-plane / mitigation state
        self.Q = 0.0                      # packet-in backlog at the controller
        self.cpu_debt = 0.0               # seconds of controller CPU owed to statistics processing
        self.f_uni = 0.0
        self.acl_cov = 0.0
        self.meter = np.full(3, np.inf)   # pps cap per class (inf = no meter), installed on detection
        self.guard = np.full(3, np.inf)   # standing meter installed *before* any detection (guard_k > 0)
        # v5 baselines (inert unless mitigation == "ratelimit" or tb_k > 0)
        self.p_dev = float(sum(cm.live_ss * cm.r for cm in self.cm)) / max(D, 1)          # benign packets/s of one endpoint at steady state
        self.tb_rate = np.array([cm.live_ss * cm.r for cm in self.cm], float) * float(c["tb_k"])     # provisioned class rate x tb_k (packets/s)
        self.tb_tok = None
        self.mit_active = False
        self.hold = 0
        self.flagged = False
        self.first_flag_t = None
        self.first_mit_t = None
        self.n_active = self.N
        self.batches = []
        self.base = None
        self.base_n = 0
        self.hist = []                    # measured (post-mitigation) load per poll / FLEET_CAP
        self.nodes_target = self.N
        self.windows = []
        self._pend_prev = np.zeros(3)
        self._reset_window()

        # --- accumulators
        z = np.zeros
        self.acc = dict(E=0.0, dsum=0.0, setup_sum=0.0, setup_n=0.0, ben_off=0.0, ben_srv=0.0, loss_ctrl=0.0,
                        loss_mit=0.0, loss_over=0.0, atk_off=0.0, atk_srv=0.0, over_ticks=0, active_sum=0.0,
                        msgs=0.0, bytes=0.0, evicted=0.0, tcam_fail=0.0, pin_drop=0.0, pin_total=0.0,
                        # v2 operation / energy-attribution counters
                        E_static=0.0, E_dyn_ben=0.0, E_dyn_cry=0.0, E_dyn_atk=0.0, ben_bits=0.0, pin_a=0.0, pin_b=0.0,
                        cpu_poll_s=0.0, fm_inst=0.0, fm_sec=0.0, sw_pkts=0.0, sw_bits=0.0, entry_s=0.0, entry_s_atk=0.0,
                        entry_s_acl=0.0, atk_bits=0.0, vis_flows=0.0, det_calls=0, mit_starts=0, flag_windows=0, polls_done=0, work_srv=0.0, work_cry=0.0, loss_poison=0.0)
        self.ts_E = z(self.n)
        self.ts_cpu = z(self.n)
        self.ts_occ = z(self.n)
        self.ts_pin = z(self.n)
        self.conf = dict(tp=0, fp=0, tn=0, fn=0)
        self.now = 0.0

    # ------------------------------------------------------------------ helpers
    def _reset_window(self):
        self.W = dict(ben_pkts=np.zeros(3), ben_bytes=0.0, atk_pkts=0.0, atk_bytes=0.0, nb=np.zeros(3),
                      natk=0.0, natk_vis=0.0, nb_vis=0.0, pin_served=0.0, node_srv=0.0, ticks=0, atk_on=False,
                      cls_atk=np.zeros(3), vis_sum=0.0)

    def _n_waking(self):
        return sum(b["k"] for b in self.batches if not b["cancel"])

    def entries_total(self):
        base = N_BASE_RULES + self.n_acl
        if not self.perflow:
            return base
        return base + float((self.n_live - self.pend).sum() + self.n_idle.sum())

    # ------------------------------------------------------------------ flow table maintenance
    def _evict(self, need):
        pol = self.c["evict"]
        taken = 0.0
        live_with = np.maximum(self.n_live - self.pend, 0.0)
        if pol == "lru":
            tot_idle = float(self.n_idle.sum())
            take = min(need, tot_idle)
            if tot_idle > 0 and take > 0:
                f = 1.0 - take / tot_idle
                self.idle *= f
                self.n_idle *= f
                taken += take
            rest = need - take
            if rest > 0:
                tl = float(live_with.sum())
                t2 = min(rest, tl)
                if tl > 0 and t2 > 0:
                    self.pend += live_with * (t2 / tl)
                    taken += t2
        else:  # random: proportional to all entries
            tot_idle = float(self.n_idle.sum())
            pool = tot_idle + float(live_with.sum())
            take = min(need, pool)
            if pool > 0 and take > 0:
                f = take / pool
                self.idle *= (1.0 - f)
                self.n_idle *= (1.0 - f)
                self.pend += live_with * f
                taken += take
        self.acc["evicted"] += taken

    # ------------------------------------------------------------------ one data-plane tick
    def _tick(self, i):
        c, dt, rng, prof = self.c, self.dt, self.rng, self.prof
        H, HI, acc = self.H, self.HI, self.acc
        self.now = i * dt
        m = prof["m"][i]

        # 1) benign flow arrivals -> live-flow rings
        lam = np.array([cm.lam for cm in self.cm]) * m
        nb = rng.poisson(lam * dt).astype(float)
        for k, cm in enumerate(self.cm):
            if nb[k] > 0:
                vec = cm.pmf2[H - self.head: 2 * H - self.head]
                self.live[k] += nb[k] * vec
                self.n_perm[k] += nb[k] * cm.p_perm
        self.n_live += nb
        if self.perflow:
            self.pend += nb
        pk_b = self.n_live * np.array([cm.r for cm in self.cm]) * dt            # benign packets offered this tick
        by_b = float((pk_b * np.array([cm.bytes for cm in self.cm])).sum())

        # 2) attack arrivals
        ppf = prof["atk_ppf"]
        atk_flows = float(rng.poisson(prof["atk_pps"][i] * dt / ppf)) if prof["atk_pps"][i] > 0 else 0.0
        atk_pk = atk_flows * ppf
        atk_on = prof["atk_pps"][i] > 0

        # 3) mitigation pass-through before the table-miss
        oracle = c["mitigation"] == "oracle"
        acl_eff = self.acl_cov if self.kind in KINDS_LISTABLE else 0.0
        qrl = 0.0                                                       # share of a LISTED source's packets that a per-source rate limiter lets through (0 = ACL drop)
        if c["mitigation"] == "ratelimit" and acl_eff > 0.0:
            src_pps = prof["atk_pps"][i] / max(self.B, 1)
            qrl = min(1.0, c["rl_mult"] * self.p_dev / src_pps) if src_pps > 0 else 1.0
        a_pass_pre = 0.0 if oracle else (1.0 - acl_eff * (1.0 - qrl)) * (1.0 - self.f_uni)
        b_pass_pre = 1.0 - self.f_uni

        # 4) packet-in demand (what reaches the controller)
        mode = c["mode"]
        retry = np.minimum(1.0, np.array([cm.r for cm in self.cm]) * dt)
        if mode == "reactive":
            dem_b = (nb + self.pend_prev_for_retry() * retry) * b_pass_pre
            dem_a = atk_flows * a_pass_pre
            cap_sw = c["pin_cap"] * dt
        elif mode == "hybrid":
            s = self.s_cur
            dem_b = s * nb * b_pass_pre
            known_atk = atk_flows * a_pass_pre if self.kind not in KINDS_UNKNOWN else 0.0
            unknown_atk = atk_flows * a_pass_pre if self.kind in KINDS_UNKNOWN else 0.0
            dem_a = s * known_atk + unknown_atk
            cap_sw = min(c["pin_cap"], c["punt_meter"]) * dt
        else:  # proactive: no packet-in at all (table-miss = drop)
            dem_b = np.zeros(3)
            dem_a = 0.0
            cap_sw = c["pin_cap"] * dt
        tot_dem = float(dem_b.sum() + dem_a)
        phi_sw = min(1.0, cap_sw / tot_dem) if tot_dem > 0 else 1.0
        A = tot_dem * phi_sw
        acc["pin_total"] += A
        acc["pin_drop"] += tot_dem - A

        # 5) controller service (finite rate, finite buffer, CPU stolen by statistics polling)
        debt = min(self.cpu_debt, dt)
        self.cpu_debt -= debt
        acc["cpu_poll_s"] += debt
        cap_c = c["mu_c"] * (dt - debt)
        tin = self.Q + A
        served = min(tin, cap_c)
        rem = tin - served
        Qn = min(rem, c["buf_c"])
        psi = served / tin if tin > 0 else 1.0
        pin_a_t = dem_a * phi_sw * psi
        acc["pin_a"] += pin_a_t
        acc["pin_b"] += max(served - pin_a_t, 0.0)
        wait = (self.Q + 0.5 * A) / c["mu_c"]
        self.Q = Qn
        cpu_util = (served / (c["mu_c"] * dt)) + debt / dt
        self.ts_cpu[i] = min(1.0, cpu_util)

        inst_b = np.zeros(3)
        inst_a = 0.0
        if mode == "reactive":
            inst_b = dem_b * phi_sw * psi
            inst_a = dem_a * phi_sw * psi
            want = float(inst_b.sum() + inst_a)
            free = max(0.0, c["K"] - self.entries_total())
            if want > free:
                need = want - free
                if c["evict"] == "none":
                    sc = free / want if want > 0 else 0.0
                    inst_b *= sc
                    inst_a *= sc
                    acc["tcam_fail"] += need
                else:
                    self._evict(need)
            # installed benign flows are no longer pending; attack entries sit idle until the timeout
            self.pend = np.maximum(self.pend - inst_b, 0.0)
            if inst_a > 0:
                self.idle[3, (self.ihead + HI - 1) % HI] += inst_a
                self.n_idle[3] += inst_a
            n_inst = float(inst_b.sum() + inst_a)
            acc["msgs"] += 2.0 * n_inst
            acc["bytes"] += n_inst * 250.0
            acc["fm_inst"] += n_inst
        acc["msgs"] += served
        acc["bytes"] += served * 150.0
        # setup latency paid by the first packet of each installed benign flow
        if mode == "reactive":
            lat = wait + c["rtt"] + c["t_install"]
            acc["setup_sum"] += float(inst_b.sum()) * lat
            acc["setup_n"] += float(inst_b.sum())
        # visible quantities for telemetry
        W = self.W
        W["pin_served"] += served
        vis = phi_sw * psi

        # 6) delivery of benign / attack packets to the group table
        with np.errstate(divide="ignore", invalid="ignore"):
            pf = np.where(self.n_live > 0, self.pend / self.n_live, 0.0) if self.perflow else np.zeros(3)
        ben1 = pk_b * (1.0 - pf)
        ben1p = ben1                                                    # packets that survive forged host bindings (identical object for every other attack kind)
        if self.kind == "idspoof":
            self._poison_step(bool(atk_on))
            if self.pz > 0.0:
                ben1p = ben1.copy()
                ben1p[self.victim] *= (1.0 - self.pz)
        ben2 = ben1p * b_pass_pre
        if mode == "reactive":
            atk_reach = inst_a * ppf
        elif self.kind in KINDS_UNKNOWN:
            atk_reach = 0.0                                             # table-miss: default drop / controller drop
        else:
            atk_reach = atk_pk * a_pass_pre
        # class meter (token bucket): benign and attack of the same class share the allowance
        ben3 = ben2.copy()
        atk3 = atk_reach
        meter_eff = np.minimum(self.meter, self.guard)
        for k in range(3):
            if np.isfinite(meter_eff[k]):
                off = ben2[k] + (atk_reach if k == self.tgt else 0.0)
                if off > 0:
                    adm = min(1.0, meter_eff[k] * dt / off)
                    ben3[k] = ben2[k] * adm
                    if k == self.tgt:
                        atk3 = atk_reach * adm
        if c["tb_k"] > 0.0:                                             # v5: standing token bucket per class (rate = tb_k x provisioned rate, depth = tb_burst_s of it)
            if self.tb_tok is None:
                self.tb_tok = self.tb_rate * c["tb_burst_s"]
                acc["fm_sec"] += 3
            for k in range(3):
                depth = self.tb_rate[k] * c["tb_burst_s"]
                tok = min(self.tb_tok[k] + self.tb_rate[k] * dt, depth)
                off = ben3[k] + (atk3 if k == self.tgt else 0.0)
                if off > 0:
                    adm = min(1.0, tok / off)
                    ben3[k] = ben3[k] * adm
                    if k == self.tgt:
                        atk3 = atk3 * adm
                    tok -= off * adm
                self.tb_tok[k] = tok
        # 7) fog nodes: offered WORK (packets x service weight + new-flow crypto/auth work) served by the fleet (p2_core.Fleet)
        n_act = self.n_active
        n_wk = self._n_waking()
        hs_b = 0.0
        if self.hs_w > 0:
            frac_b = np.where(pk_b > 0, ben3 / np.maximum(pk_b, 1e-12), 0.0)
            hs_b = float((nb * frac_b * self.hs_frac).sum()) * self.hs_w
        Wb0 = float((ben3 * self.w0).sum())
        Wbc_pk = float((ben3 * self.wc).sum())
        Wbc = Wbc_pk + hs_b
        Wa0 = atk3 * self.wa0
        Wac = atk3 * self.wac + (atk3 / ppf) * self.fw_a
        tot_w = Wb0 + Wbc + Wa0 + Wac
        tot_adm = float(ben3.sum() + atk3)
        srv_w, st_W, dy_W, nd, over, util = self.fleet.serve(n_act, n_wk, tot_w / dt)
        sf = min(1.0, srv_w * dt / tot_w) if tot_w > 0 else 1.0
        ben_srv = ben3 * sf
        atk_srv = atk3 * sf
        bsum3 = float(ben3.sum())
        wbar = ((Wb0 + Wbc_pk) / bsum3) if bsum3 > 0 else 1.0              # mean work per benign packet (1.0 in v1)
        nd_eff = DELAY_OVERLOAD_S if over else nd * wbar
        acc["E"] += dt * (st_W + dy_W)
        acc["E_static"] += dt * st_W
        if tot_w > 0:
            acc["E_dyn_ben"] += dt * dy_W * Wb0 / tot_w
            acc["E_dyn_cry"] += dt * dy_W * Wbc / tot_w
            acc["E_dyn_atk"] += dt * dy_W * (Wa0 + Wac) / tot_w
            acc["work_cry"] += (Wbc + Wac) * sf
        acc["work_srv"] += srv_w * dt
        self.ts_E[i] = dt * (st_W + dy_W)
        bs = float(ben_srv.sum())
        acc["ben_bits"] += float((ben_srv * np.array([cm.bytes for cm in self.cm])).sum()) * 8.0
        acc["dsum"] += bs * (nd_eff + PATH_DELAY_S)
        acc["ben_off"] += float(pk_b.sum())
        acc["ben_srv"] += bs
        acc["loss_ctrl"] += float((pk_b - ben1).sum())
        acc["loss_mit"] += float((ben1p - ben3).sum())
        acc["loss_poison"] += float((ben1 - ben1p).sum())
        acc["loss_over"] += float((ben3 - ben_srv).sum())
        acc["atk_off"] += atk_pk
        acc["atk_srv"] += float(atk_srv)
        acc["over_ticks"] += int(over)
        acc["active_sum"] += n_act
        acc["sw_pkts"] += float(pk_b.sum()) + atk_pk
        acc["sw_bits"] += (by_b + atk_pk * self.atk_bytes) * 8.0
        acc["atk_bits"] += atk_pk * self.atk_bytes * 8.0
        ent_now = self.entries_total()
        acc["entry_s"] += ent_now * dt
        acc["entry_s_atk"] += float(self.n_idle[3]) * dt
        acc["entry_s_acl"] += float(self.n_acl) * dt
        occ = ent_now / c["K"]
        self.ts_occ[i] = occ
        self.ts_pin[i] = tot_dem / dt

        # 8) telemetry window accumulators (offered, i.e. pre-mitigation counters)
        W["ben_pkts"] += pk_b
        W["ben_bytes"] += by_b
        W["atk_pkts"] += atk_pk
        W["atk_bytes"] += atk_pk * self.atk_bytes
        W["nb"] += nb
        W["natk"] += atk_flows
        W["natk_vis"] += atk_flows * (vis if mode != "proactive" else 0.0)
        W["nb_vis"] += nb.sum() * (vis if mode != "proactive" else 0.0)
        W["node_srv"] += tot_w * sf
        W["ticks"] += 1
        W["atk_on"] = W["atk_on"] or bool(atk_on)
        if self.tgt is not None:
            W["cls_atk"][self.tgt] += atk_pk
        W["vis_sum"] += vis

        # 9) flow completion, idle-timeout expiry, ring advance
        fin = self.live[:, self.head].copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            fe = np.where(self.n_live > 0, np.maximum(self.n_live - self.pend, 0.0) / self.n_live, 0.0)
        if self.perflow:
            add = fin * fe
            self.idle[:3, (self.ihead + HI - 1) % HI] += add
            self.n_idle[:3] += add
            self.pend = np.maximum(self.pend - fin * (1.0 - fe), 0.0)
        self.n_live = np.maximum(self.n_live - fin, 0.0)
        self.live[:, self.head] = 0.0
        self.head = (self.head + 1) % H
        ex = self.idle[:, self.ihead].copy()
        self.n_idle = np.maximum(self.n_idle - ex, 0.0)
        self.idle[:, self.ihead] = 0.0
        self.ihead = (self.ihead + 1) % HI
        self._pend_prev = self.pend.copy()

    def pend_prev_for_retry(self):
        return self._pend_prev

    def _poison_step(self, atk_on):
        """Identity spoofing: first-order relaxation of the poisoned share pz of the victim class's traffic (see p2_core.SPOOF_DEFAULTS).
        Protection = share of attacker PORTS blocked (acl_cov) for acl/layered, everything for the oracle; meters / uniform drops give none."""
        sp, mit = self.sp, self.c["mitigation"]
        prot = 1.0 if mit == "oracle" else (self.acl_cov if mit in ("acl", "layered") else 0.0)
        target = sp["poison_max"] * (1.0 - prot) if atk_on else 0.0
        tau = sp["tau_rise_s"] if target > self.pz else (sp["fix_s"] if prot > 0.0 else sp["ttl_s"])
        self.pz += (target - self.pz) * (1.0 - math.exp(-self.dt / max(tau, 1e-6)))
        self.pz_peak = max(self.pz_peak, self.pz)

    # ------------------------------------------------------------------ telemetry
    def _telemetry(self):
        c, W, rng = self.c, self.W, self.rng
        dtw = max(W["ticks"] * self.dt, 1e-9)
        ben, atk = W["ben_pkts"], W["atk_pkts"]
        tot_pk = ben.sum() + atk
        tot_pps = tot_pk / dtw
        cls_pps = ben / dtw
        if self.tgt is not None:
            cls_pps = cls_pps + W["cls_atk"] / dtw
        bpp = (W["ben_bytes"] + W["atk_bytes"]) / max(tot_pk, 1.0)
        nf_all = (W["nb"].sum() + W["natk"]) / dtw
        occ = self.entries_total() / c["K"]
        pin_ratio = W["pin_served"] / dtw / c["mu_c"]
        mode = c["mode"]
        raw = dict(tot_pps=tot_pps, cls=cls_pps, bpp=bpp, nf=nf_all)
        if self.base is None:
            self.base = dict(tot_pps=tot_pps, cls=cls_pps.copy(), bpp=bpp, nf=max(nf_all, 1e-9))
        b = self.base
        jit = lambda: float(np.exp(rng.normal(0, 0.03)))
        pps_ratio = tot_pps / max(b["tot_pps"], 1e-9) * jit()
        cls_max = float(np.max(cls_pps / np.maximum(b["cls"], 1e-9))) * jit()
        bpp_ratio = bpp / max(b["bpp"], 1e-9)
        nf_ratio = sp = topsrc = ent = float("nan")
        if mode in ("reactive", "hybrid"):
            s = 1.0 if mode == "reactive" else self.s_cur
            sa = 1.0 if (mode == "reactive" or self.kind in KINDS_UNKNOWN) else s    # unknown traffic is punted unsampled
            vis = max(W["vis_sum"] / max(W["ticks"], 1), 1e-9)
            n_b_vis_exp = W["nb"].sum() * vis * s
            n_a_vis_exp = W["natk"] * vis * sa
            nbv = rng.poisson(n_b_vis_exp) if n_b_vis_exp < 1e9 else n_b_vis_exp
            nav = rng.poisson(n_a_vis_exp) if n_a_vis_exp < 1e9 else n_a_vis_exp
            nvis = nbv + nav
            self._vis_counts = (int(nbv), int(nav))
            self.acc["vis_flows"] += float(nvis)
            if nvis >= 3:
                nf_est = (nbv / (s * vis) + nav / (sa * vis)) / dtw
                nf_ratio = nf_est / max(b["nf"], 1e-9) * jit()
                atk_single = nav if self.prof["atk_ppf"] <= 1.0 else (0.8 * nav if self.kind == "scan" else 0.0)
                single_exp = (BENIGN_SINGLE_PKT_FRAC * nbv + atk_single)
                p1 = min(1.0, single_exp / nvis)
                sp = rng.binomial(int(nvis), p1) / nvis if nvis < 2e9 else p1
                # source concentration: benign endpoints vs bots vs spoofed (unique) sources
                ben_dev = nbv / max(self.D, 1) / (s * vis) / dtw
                ben_top = ben_dev * (1.0 + 2.5 / math.sqrt(max(nbv / max(self.D, 1), 1.0)))
                if self.kind in KINDS_LISTABLE and nav > 0:
                    bot_rate = nav / max(self.B, 1) / (sa * vis) / dtw
                else:
                    bot_rate = 0.0
                top = max(ben_top, bot_rate)
                topsrc = top / max(self.lam_dev, 1e-9)
                w_b = nbv / nvis
                w_bot = nav / nvis if self.kind in KINDS_LISTABLE else 0.0
                w_sp = nav / nvis if self.kind in ("spoofed", "randport") else 0.0
                n_sp = max(nav, 1.0) if w_sp > 0 else 1.0
                h = 0.0
                if w_b > 0:
                    h += w_b * (math.log(self.D) - math.log(w_b))
                if w_bot > 0:
                    h += w_bot * (math.log(self.B) - math.log(w_bot))
                if w_sp > 0:
                    h += w_sp * (math.log(n_sp) - math.log(w_sp))
                ent = h / math.log(self.D + (self.B if w_bot > 0 else 0) + (n_sp if w_sp > 0 else 0) + 1.0)
        else:
            self._vis_counts = (0, 0)
        vec = np.array([pps_ratio, cls_max, bpp_ratio, occ, nf_ratio, sp, topsrc, ent, pin_ratio], float)
        return vec, raw

    # ------------------------------------------------------------------ control loop (SimPy)
    def _later(self, delay, fn, *a):
        def proc():
            yield self.env.timeout(max(delay, 0.0))
            fn(*a)
        self.env.process(proc())

    def _poll_start(self):
        c = self.c
        ent = self.entries_total()
        self.cpu_debt += c["nu"] * ent + 5e-4
        n_rep = math.ceil(ent / c["entries_per_reply"])
        self.acc["msgs"] += 1 + n_rep
        self.acc["bytes"] += 100 + 100.0 * ent

    def _decide(self):
        c, W = self.c, self.W
        if W["ticks"] == 0:
            return
        dtw = W["ticks"] * self.dt
        vec, raw = self._telemetry()
        truth = bool(W["atk_on"])
        npoll = len(self.hist)
        # --- detector
        flag = False
        if npoll >= c["warmup_polls"] and c["detector"] != "none":
            flag = self._detect(vec)
        if flag:
            self.acc["flag_windows"] += 1
        if npoll >= c["warmup_polls"]:
            self.conf["tp" if (flag and truth) else "fp" if flag else "fn" if truth else "tn"] += 1
        if c["collect_windows"]:
            self.windows.append((vec.copy(), int(truth), c["mode"], self.kind, c["scenario"]))
        self.flagged = flag
        if flag and self.first_flag_t is None and truth:
            self.first_flag_t = self.now
        # --- baselines learn only from unflagged windows (base_gate_flag=0 additionally skips truly-attacked windows)
        if not (flag or (truth and not c["base_gate_flag"])):
            a = 0.3
            b = self.base
            b["tot_pps"] = (1 - a) * b["tot_pps"] + a * raw["tot_pps"]
            b["cls"] = (1 - a) * b["cls"] + a * raw["cls"]
            b["bpp"] = (1 - a) * b["bpp"] + a * raw["bpp"]
            b["nf"] = (1 - a) * b["nf"] + a * max(raw["nf"], 1e-9)
        # --- standing guard meters (follow the learned baseline; never ratchet up during a flagged window)
        self._update_guard(npoll)
        # --- mitigation
        self._mitigation_step(flag, vec, dtw, raw)
        # --- node scaling
        lam_meas = W["node_srv"] / dtw
        self.hist.append(lam_meas / self.cap_ref)
        n_t = self._node_policy(lam_meas, flag)
        self.nodes_target = n_t
        self._later(c["t_install"] + c["rtt"], self._apply_nodes, n_t)
        self.acc["msgs"] += 1
        self.acc["polls_done"] += 1
        if c["reconf"] == "adaptive":
            self._adapt(vec, flag)
        self._reset_window()

    # ------------------------------------------------------------------ detectors (v2: trust, emulated)
    def _detect(self, vec):
        c = self.c
        name = c["detector"]
        self.acc["det_calls"] += 1
        if name == "emulated":
            nb_v, na_v = self._vis_counts
            n = nb_v + na_v
            if n < c["emu_min_flows"]:
                return False
            tpr_d = c["emu_tpr"] or {}
            tpr = float(tpr_d.get(self.kind, tpr_d.get("default", 0.8)))
            k = int(self.rng.binomial(na_v, tpr) + self.rng.binomial(nb_v, c["emu_fpr"]))
            return (k / n) > c["emu_theta"]
        det = self.ml.get(name)
        if det is None:
            return False
        if hasattr(det, "fresh"):                      # stateful detector (trust): one private copy per episode
            if self._det is None:
                self._det = det.fresh()
            det = self._det
        return bool(det.predict(vec))

    def _adapt(self, vec, flag):
        """Adaptive reconfiguration of monitoring: poll faster and sample more when the telemetry looks anomalous, slower / less when quiet,
        and back off whenever the controller CPU is the bottleneck. Uses only quantities the controller can read."""
        c = self.c
        a = anomaly_score(vec)
        a = 1.0 if flag else a
        self.a_ema = 0.6 * self.a_ema + 0.4 * a
        a_eff = max(a, 0.6 * self.a_ema)
        poll_t = c["poll_max"] - (c["poll_max"] - c["poll_min"]) * a_eff
        s_t = c["s_min"] + (c["s_max"] - c["s_min"]) * a_eff
        i1 = int(self.now / self.dt)
        i0 = max(0, i1 - int(self.poll_cur / self.dt))
        cpu_recent = float(self.ts_cpu[i0:i1 + 1].mean()) if i1 >= i0 else 0.0
        if cpu_recent > 0.85:                          # controller saturated: lengthen the poll, thin the sampling
            poll_t = min(c["poll_max"], poll_t * 1.5)
            s_t = max(c["s_min"], s_t * 0.5)
        self.poll_cur = float(np.clip(0.5 * self.poll_cur + 0.5 * poll_t, c["poll_min"], c["poll_max"]))
        self.s_cur = float(np.clip(0.5 * self.s_cur + 0.5 * s_t, c["s_min"], c["s_max"]))

    def _update_guard(self, npoll):
        """Standing per-class meter = guard_k x EWMA class rate (baseline learned from unflagged windows only).
        Closes the detection window: a flood is clipped at guard_k x normal from the first packet, at the price of
        collateral when benign traffic of that class legitimately exceeds guard_k x its baseline (flash crowd)."""
        c = self.c
        gk = c["guard_k"]
        if gk <= 0 or self.base is None or npoll < c["warmup_polls"] or c["mitigation"] == "oracle":
            return
        rates = self.base["cls"] * gk
        cur = self.guard
        changed = bool(np.any(~np.isfinite(cur)) or np.any(np.abs(rates - cur) > 0.10 * np.maximum(cur, 1e-9)))
        if changed:
            self._later(c["t_install"] + c["rtt"], self._set_guard, rates.copy())
            self.acc["msgs"] += 3

    def _set_guard(self, rates):
        self.guard = np.asarray(rates, float).copy()
        self.acc["fm_sec"] += 3

    def _mitigation_step(self, flag, vec, dtw, raw):
        c = self.c
        mit = c["mitigation"]
        if mit in ("none", "oracle"):
            return
        if flag:
            self.hold = 0
        else:
            self.hold += 1
        active = flag or (self.mit_active and self.hold < c["release_polls"])
        if active and not self.mit_active:
            self.mit_active = True
            self.acc["mit_starts"] += 1
            self._on_mit_start(vec, dtw, raw)
        elif active and self.mit_active and mit == "layered" and self.acl_cov >= 0.9 and np.isfinite(self.meter).any():
            self.meter = np.full(3, np.inf)                 # ACL alone is enough: drop the meters (collateral-free)
            self.acc["msgs"] += 1
        elif (not active) and self.mit_active:
            self.mit_active = False
            self._later(c["t_install"] + c["rtt"], self._clear_mit)
        elif active and self.mit_active and mit in ("acl", "layered", "ratelimit") and self.acl_cov < 0.9:
            self._plan_acl(vec, dtw)                        # keep trying while sources are still unseen

    def _on_mit_start(self, vec, dtw, raw):
        c = self.c
        mit = c["mitigation"]
        lat = c["t_install"] + c["rtt"]
        if mit == "uniform":
            self._later(lat, self._set_uniform, c["uniform_f"])
            self.acc["msgs"] += 1
        if mit in ("meter", "layered"):
            base_cls = self.base["cls"]
            surge = raw["cls"] / np.maximum(base_cls, 1e-9) > 1.4          # classes whose counters jumped
            rates = np.where(surge, base_cls * c["meter_k"], np.inf)
            if surge.any():
                self._later(lat, self._set_meter, rates)
                self.acc["msgs"] += int(surge.sum())
        if mit in ("acl", "layered", "ratelimit"):
            self._plan_acl(vec, dtw)

    def _plan_acl(self, vec, dtw):
        c = self.c
        if self.kind not in KINDS_LISTABLE:
            return                                           # spoofed / random sources cannot be listed
        W = self.W
        mode = c["mode"]
        if mode == "proactive":
            return                                           # no per-source visibility
        s = 1.0 if (mode == "reactive" or self.kind in KINDS_UNKNOWN) else self.s_cur
        flows_per_bot = W["natk_vis"] * s / max(self.B, 1)
        v = 1.0 - math.exp(-flows_per_bot)                  # P(a bot appears in the (sampled) packet-ins)
        if v * self.B < 1 or v <= self.acl_cov + 1e-6:
            return
        n_mod = v * self.B
        delay = c["t_install"] + c["rtt"] + n_mod / c["mod_rate"]
        self.acc["msgs"] += n_mod
        self._later(delay, self._set_acl, v, n_mod)

    def _set_uniform(self, f):
        self.f_uni = f
        self.acc["fm_sec"] += 1
        self._mark_mit()

    def _set_meter(self, rates):
        self.meter = np.asarray(rates, float).copy()
        self.acc["fm_sec"] += int(np.isfinite(self.meter).sum())
        self._mark_mit()

    def _set_acl(self, v, n_mod):
        self.acc["fm_sec"] += max(float(n_mod) - self.n_acl, 0.0)
        self.acl_cov = max(self.acl_cov, v)
        self.n_acl = max(self.n_acl, n_mod)
        self._mark_mit()

    def _clear_mit(self):
        self.acc["fm_sec"] += 1 + self.n_acl
        self.f_uni = 0.0
        self.meter = np.full(3, np.inf)
        self.acc["msgs"] += 1 + self.n_acl
        self.acl_cov = 0.0
        self.n_acl = 0.0

    def _mark_mit(self):
        if self.first_mit_t is None and self.prof["a0"] is not None and self.now >= self.prof["a0"]:
            self.first_mit_t = self.now

    # ------------------------------------------------------------------ node policies
    def _node_policy(self, lam_meas, flag):
        c = self.c
        pol = c["node_policy"]
        n_on = self.n_active + self._n_waking()
        if pol == "static":
            return self.N
        if pol == "threshold":
            u = lam_meas / max(float(self.fleet.cumC[min(max(n_on, 1), self.N)]), 1.0)
            if u > 0.70:
                return min(self.N, n_on + 1)
            if u < 0.30:
                return max(1, n_on - 1)
            return n_on
        # forecast of next-poll load
        last = self.hist[-1]
        if c["forecaster"] == "lstm" and self.ml.get("lstm") is not None:
            pred = float(self.ml["lstm"].predict(self.hist))
        elif c["forecaster"] == "ewma":
            h = self.hist
            e = h[0]
            for v in h[1:]:
                e = 0.5 * e + 0.5 * v
            pred = e
        else:
            pred = last
        if pol == "analytic":
            L = max(pred, 0.0) * self.cap_ref * (1.0 + c["margin"])
            return best_n(L) if self.fleet.homog and self.cap_ref == FLEET_CAP else self.fleet.best_n(L)
        if pol == "ppo":
            ag = self.ml.get("ppo_" + ("lstm" if c["forecaster"] == "lstm" else "reactive"))
            prev = self.hist[-2] if len(self.hist) > 1 else last
            obs = np.array([pred, prev, n_on / self.N, self._n_waking() / self.N, 1.0 if flag else 0.0], np.float32)
            return int(ag.predict(obs))
        raise ValueError(pol)

    def _apply_nodes(self, target):
        target = int(max(1, min(self.N, target)))
        on = self.n_active + self._n_waking()
        if target > on:
            b = {"k": target - on, "cancel": False}
            self.batches.append(b)
            self.env.process(self._wake(b))
            self.acc["msgs"] += b["k"]
        elif target < on:
            d = on - target
            for b in reversed(self.batches):
                if d <= 0:
                    break
                if not b["cancel"]:
                    t = min(b["k"], d)
                    b["k"] -= t
                    d -= t
                    if b["k"] == 0:
                        b["cancel"] = True
            self.n_active = max(1, self.n_active - d)
            self.acc["msgs"] += (on - target)
        self.batches = [b for b in self.batches if not b["cancel"]]

    def _wake(self, b):
        yield self.env.timeout(self.c["t_wake"])
        if (not b["cancel"]) and b["k"] > 0:
            self.n_active = min(self.N, self.n_active + b["k"])
        b["cancel"] = True
        b["k"] = 0

    # ------------------------------------------------------------------ run
    def _ticker(self):
        for i in range(self.n):
            self._tick(i)
            yield self.env.timeout(self.dt)

    def _loop(self):
        c = self.c
        yield self.env.timeout(c["poll"] + 1e-6)
        while True:
            self._poll_start()
            yield self.env.timeout(c["rtt"] + 0.001)
            self._decide()
            yield self.env.timeout(max(self.poll_cur - c["rtt"] - 0.001, 1e-3))

    def run(self):
        self.env = simpy.Environment()
        self.env.process(self._ticker())
        self.env.process(self._loop())
        self.env.run(until=self.c["T"] - 1e-6)
        return self._finalize()

    def _finalize(self):
        c, a = self.c, self.acc
        T = self.n * self.dt
        bs = a["ben_srv"]
        delay = (a["dsum"] + a["setup_sum"]) / bs if bs > 0 else DELAY_OVERLOAD_S
        E = a["E"]
        good = bs / a["ben_off"] if a["ben_off"] > 0 else 1.0
        apass = a["atk_srv"] / a["atk_off"] if a["atk_off"] > 0 else 0.0
        edp = E * delay
        edsp = edp * (1.0 + apass) / max(good, 1e-6)
        cpu = self.ts_cpu
        n_poll = sum(self.conf.values())
        a0 = self.prof["a0"]
        out = dict(
            energy_J=E, delay_ms=delay * 1e3, edp=edp, edsp=edsp, goodput=good, attack_pass=apass,
            loss_ctrl=a["loss_ctrl"] / max(a["ben_off"], 1), loss_mit=a["loss_mit"] / max(a["ben_off"], 1),
            loss_over=a["loss_over"] / max(a["ben_off"], 1), overload_frac=a["over_ticks"] / self.n,
            mean_active_nodes=a["active_sum"] / self.n,
            ctrl_cpu_mean=float(cpu.mean()), ctrl_cpu_p95=float(np.percentile(cpu, 95)),
            pin_peak_per_s=float(self.ts_pin.max()), pin_drop_frac=a["pin_drop"] / max(a["pin_drop"] + a["pin_total"], 1),
            ctrl_msgs_per_s=a["msgs"] / T, ctrl_kbps=a["bytes"] * 8 / 1e3 / T,
            tcam_peak=float(self.ts_occ.max()), tcam_mean=float(self.ts_occ.mean()),
            evicted=a["evicted"], tcam_fail=a["tcam_fail"],
            setup_ms=(a["setup_sum"] / a["setup_n"] * 1e3) if a["setup_n"] > 0 else 0.0,
            pend_frac_mean=float(self.pend.sum() / max(self.n_live.sum(), 1)),
            det_delay_s=(self.first_flag_t - a0) if (self.first_flag_t is not None and a0 is not None) else float("nan"),
            ttm_s=(0.0 if (c["mitigation"] == "oracle" and a0 is not None) else
                   (self.first_mit_t - a0) if (self.first_mit_t is not None and a0 is not None) else float("nan")),
            tp=self.conf["tp"], fp=self.conf["fp"], tn=self.conf["tn"], fn=self.conf["fn"], n_polls=n_poll,
        )
        # ---- v2: operation counters and energy attribution (consumed by p2_energy.recost)
        tt = np.arange(self.n) * self.dt
        E_react = E_win = E_pre_rate = float("nan")
        if a0 is not None:
            a1 = self.prof["a1"]
            t_end = self.first_mit_t if self.first_mit_t is not None else a1
            t_end = max(t_end, a0)
            E_react = float(self.ts_E[(tt >= a0) & (tt < t_end)].sum())
            E_win = float(self.ts_E[(tt >= a0) & (tt < a1)].sum())
            pre = self.ts_E[tt < a0]
            E_pre_rate = float(pre.mean() / self.dt) if len(pre) else float("nan")      # W before the attack
            react_s, win_s = float(t_end - a0), float(a1 - a0)
            E_react_x = E_react - E_pre_rate * react_s if np.isfinite(E_pre_rate) else float("nan")      # excess over the pre-attack power
            E_win_x = E_win - E_pre_rate * win_s if np.isfinite(E_pre_rate) else float("nan")
        else:
            react_s = win_s = E_react_x = E_win_x = float("nan")
        out.update(
            T_s=T, det_name=str(c["detector"]), ben_bits=a["ben_bits"], ben_pkts_srv=bs,
            E_fog_static=a["E_static"], E_fog_dyn_ben=a["E_dyn_ben"], E_fog_dyn_cry=a["E_dyn_cry"], E_fog_dyn_atk=a["E_dyn_atk"],
            pin_ben=a["pin_b"], pin_atk=a["pin_a"], cpu_poll_s=a["cpu_poll_s"], cpu_pin_ben_s=a["pin_b"] / c["mu_c"], cpu_pin_atk_s=a["pin_a"] / c["mu_c"],
            vis_flows=a["vis_flows"], atk_pkts_off=a["atk_off"], atk_bits_off=a["atk_bits"], mu_c=c["mu_c"], react_s=react_s, E_react_excess=E_react_x, E_attwin_excess=E_win_x,
            fm_inst=a["fm_inst"], fm_sec=a["fm_sec"], sw_pkts=a["sw_pkts"], sw_bits=a["sw_bits"], entry_s=a["entry_s"],
            entry_s_atk=a["entry_s_atk"], entry_s_acl=a["entry_s_acl"], det_calls=a["det_calls"], mit_starts=a["mit_starts"],
            flag_windows=a["flag_windows"], polls_done=a["polls_done"], work_srv=a["work_srv"], work_cry=a["work_cry"],
            E_react_fog=E_react, E_attwin_fog=E_win, P_pre_W=E_pre_rate, poll_end=self.poll_cur, sample_end=self.s_cur,
            atk_kind=self.kind, n_src=self.B, loss_poison=a["loss_poison"] / max(a["ben_off"], 1), poison_peak=float(self.pz_peak),
        )
        if c["collect_windows"]:
            out["windows"] = self.windows
        return out


def run_episode(cfg, seed, ml=None):
    return Episode(cfg, seed, ml).run()
