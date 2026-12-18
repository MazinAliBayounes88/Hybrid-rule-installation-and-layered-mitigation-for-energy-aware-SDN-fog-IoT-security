"""
p2_osken_app.py (v5) -- OS-Ken (maintained Ryu fork) OpenFlow 1.3 controller that implements, on a REAL Open vSwitch, the control-plane mechanisms the Paper-2
simulator models:

  rule installation   reactive : table-miss -> packet-in -> one exact-match entry per flow (idle timeout), packet-out of the first packet; both directions
                      hybrid   : proactive class wildcards (ip dst + udp dst) in table 0 -> output to the server, then goto table 1 where a METER (sample_pps)
                                 lets at most `sample_pps` mirrored copies per second reach the controller (a rate-limited sample, plain OpenFlow 1.3, no groups);
                                 table-miss through a METER (punt_meter) to the controller, unknown classes are not forwarded
  detector            rule: per-class packet rate (OFPAggregateStats of the class match, polled every `poll` s) and per-class packet-in rate, against a baseline learned
                      in `warmup_polls` polls; `votes` consecutive polls above threshold = attack (the same "window vote" idea as the simulator's rule detector)
  mitigation          none | uniform (drop a uniform_f share of the class, chosen by the low 4 bits of the UDP source port: a source-blind, non-selective drop) |
                      layered (source ACL for sources NOT seen during the warm-up, only when those new sources are concentrated, + class METER at meter_k x baseline) ;
                      optional standing guard METER (guard_k x baseline, installed at the end of the warm-up)
  telemetry           one JSON line per second: packet-ins (total / per class), controller CPU fraction (process time), handler busy time, table occupancy,
                      per-class pps, detector / mitigation events with wall-clock times.

It is launched by p2_mininet.py as a separate process:   python3 p2_osken_app.py <config.json>
Configuration (JSON): see DEFAULT_CFG.  Everything the controller uses comes from OpenFlow messages; the ground truth (attack / benign) is never given to it.

What this is NOT: the simulator's fog-node scaling, energy and capacity-limit (TCAM size K) models are not reproduced here (OVS tables are software tables); this
app validates the CONTROL-PLANE mechanisms (packet-in load, table growth, setup latency, ACL / meter behaviour, detection-to-mitigation delay).
The hybrid mirror is a RATE-LIMITED sample (first `sample_pps` mirrored packets per second), not the simulator's probabilistic sample_rate: OVS's userspace datapath did not honour
select-group weights (the dp_hash is constant per host) and lost the output of buckets that also had a controller action, so groups were not used.
"""
import os
import sys
import json
import time
import collections

DEFAULT_CFG = dict(
    mode="hybrid", mitigation="none", ofport=6653, stats_path="osken_stats.jsonl", ready_path="osken_ready", t0_path="",
    srv_ip="10.0.0.10", ports={"10.0.0.1": 1, "10.0.0.2": 2, "10.0.0.3": 3, "10.0.0.4": 4, "10.0.0.10": 5},
    classes=[5683, 9000], idle_timeout=3, poll=1.0, warmup_polls=5, votes=2,
    sample_pps=100, sample_burst=20, punt_meter=500, uniform_f=0.7, meter_k=1.5, guard_k=0.0, det_k=3.0, pin_k=3.0, min_pps=100.0, min_pin=40.0,
    acl_share=0.8, acl_max=200, acl_min_frac=0.01, acl_min_n=2, acl_win=3,
)

try:
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
    from os_ken.ofproto import ofproto_v1_3
    from os_ken.lib.packet import packet, ipv4, udp
    from os_ken.lib import hub
    HAVE_OSKEN = True
except Exception as _e:                                                                      # noqa: BLE001
    HAVE_OSKEN = False
    _IMPORT_ERR = repr(_e)

CFG = dict(DEFAULT_CFG)
if os.environ.get("P2_OSKEN_CFG") and os.path.exists(os.environ["P2_OSKEN_CFG"]):
    CFG.update(json.load(open(os.environ["P2_OSKEN_CFG"])))

# object ids on the switch
MID_PUNT, MID_SAMP, MID_GUARD, MID_MIT = 1, 5, 10, 20      # meter ids: punt, sample mirror + i, guard + i, mitigation + i
PRIO_CLASS, PRIO_GUARD, PRIO_MIT, PRIO_UNI, PRIO_ACL = 10, 150, 200, 250, 300
MIRROR_TABLE = 1


if HAVE_OSKEN:
    class P2App(app_manager.OSKenApp):
        OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.c = CFG
            self.dp = None
            self.t0 = time.time()
            self.n_req = collections.Counter()               # request-direction class packets punted to the controller (first packets in reactive mode)
            self.n_pin = collections.Counter()               # packet-ins since the last tick, key = "tot" or class port
            self.src_cnt = collections.defaultdict(collections.Counter)    # class -> src ip -> count in the current window
            self.busy = 0.0                                  # seconds spent inside the packet-in handler since the last tick
            self.agg = {}                                    # class -> (t, packets, flows) latest aggregate-stats reply
            self.agg_prev = {}
            self.pending = {}
            self.table_active = 0
            self.base_pps, self.base_pin = {}, {}
            self.hist = collections.defaultdict(list)
            self.vote = collections.Counter()
            self.mitigated = {}
            self.evlog = []
            self.t_run = None                                # wall-clock start of the traffic (written by p2_mininet.py)
            self.known_src = set()                           # sources seen during the warm-up (learned from sampled packet-ins, no ground truth)
            self.src_win = collections.defaultdict(lambda: collections.deque(maxlen=int(CFG.get('acl_win', 3))))   # class -> last windows of source counters
            self.polls = 0
            self.cpu_prev = time.process_time()
            self.tick_prev = time.time()
            self.fout = open(self.c["stats_path"], "w")

        # ------------------------------------------------------------------ helpers
        def _ev(self, what, **kw):
            e = dict(t=round(time.time(), 3), what=what, **kw)
            self.evlog.append(e)
            self.fout.write(json.dumps(dict(event=e)) + "\n")
            self.fout.flush()

        def _flow(self, prio, match, actions=None, inst=None, idle=0, cookie=0):
            dp = self.dp
            ofp, par = dp.ofproto, dp.ofproto_parser
            if inst is None:
                inst = [par.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions or [])]
            dp.send_msg(par.OFPFlowMod(datapath=dp, priority=prio, match=match, instructions=inst, idle_timeout=idle, cookie=cookie, command=ofp.OFPFC_ADD))

        def _cls_match(self, port):
            return self.dp.ofproto_parser.OFPMatch(eth_type=0x0800, ip_proto=17, ipv4_dst=self.c["srv_ip"], udp_dst=int(port))

        def _meter(self, mid, rate, burst=None, modify=False):
            dp = self.dp
            ofp, par = dp.ofproto, dp.ofproto_parser
            rate = max(int(rate), 1)
            burst = int(burst or max(rate // 2, 10))
            dp.send_msg(par.OFPMeterMod(datapath=dp, command=ofp.OFPMC_MODIFY if modify else ofp.OFPMC_ADD, flags=ofp.OFPMF_PKTPS | ofp.OFPMF_BURST, meter_id=mid,
                                        bands=[par.OFPMeterBandDrop(rate=rate, burst_size=burst)]))

        def _fwd_inst(self, srv_port, meter_id=None):
            """instructions of a class rule: [meter] -> output to the server -> goto table 1 (class counter; in hybrid also the metered mirror)"""
            ofp, par = self.dp.ofproto, self.dp.ofproto_parser
            inst = []
            if meter_id is not None:
                inst.append(par.OFPInstructionMeter(meter_id, ofp.OFPIT_METER))
            inst.append(par.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [par.OFPActionOutput(srv_port)]))
            inst.append(par.OFPInstructionGotoTable(MIRROR_TABLE))        # table 1 = per-class packet counter (both modes) + the rate-limited mirror (hybrid)
            return inst

        def _out(self, port, maxlen=None):
            par = self.dp.ofproto_parser
            return par.OFPActionOutput(port, maxlen if maxlen is not None else 0)

        # ------------------------------------------------------------------ switch up: install the base pipeline
        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
        def on_features(self, ev):
            self.dp = ev.msg.datapath
            dp = self.dp
            ofp, par = dp.ofproto, dp.ofproto_parser
            c = self.c
            srv_port = c["ports"][c["srv_ip"]]
            if c["mode"] == "reactive":
                self._flow(0, par.OFPMatch(), [par.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])
                for cp in c["classes"]:                                    # pure counters (no actions): the class packet rate that the exact-match entries (which expire) cannot give
                    dp.send_msg(par.OFPFlowMod(datapath=dp, table_id=MIRROR_TABLE, priority=PRIO_CLASS, match=self._cls_match(cp), command=ofp.OFPFC_ADD, instructions=[]))
            else:
                self._meter(MID_PUNT, c["punt_meter"])
                self._flow(0, par.OFPMatch(), inst=[par.OFPInstructionMeter(MID_PUNT, ofp.OFPIT_METER),
                                                    par.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [par.OFPActionOutput(ofp.OFPP_CONTROLLER, 128)])])
                for i, cp in enumerate(c["classes"]):
                    self._meter(MID_SAMP + i, c["sample_pps"], c["sample_burst"])
                    self._flow(PRIO_CLASS, self._cls_match(cp), inst=self._fwd_inst(srv_port))
                    dp.send_msg(par.OFPFlowMod(datapath=dp, table_id=MIRROR_TABLE, priority=PRIO_CLASS, match=self._cls_match(cp), command=ofp.OFPFC_ADD,
                                               instructions=[par.OFPInstructionMeter(MID_SAMP + i, ofp.OFPIT_METER),
                                                             par.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [par.OFPActionOutput(ofp.OFPP_CONTROLLER, 128)])]))
                for ip, p in c["ports"].items():                              # return paths (proactive): replies of the services to their clients
                    if ip != c["srv_ip"]:
                        self._flow(PRIO_CLASS, par.OFPMatch(eth_type=0x0800, ipv4_dst=ip), [par.OFPActionOutput(p)])
            hub.spawn(self._poller)
            self._ev("switch_ready", mode=c["mode"], mitigation=c["mitigation"])
            open(c["ready_path"], "w").write(str(time.time()))

        # ------------------------------------------------------------------ packet-in
        @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
        def on_pin(self, ev):
            t1 = time.perf_counter()
            msg = ev.msg
            dp = msg.datapath
            ofp, par = dp.ofproto, dp.ofproto_parser
            c = self.c
            pkt = packet.Packet(msg.data)
            ip4 = pkt.get_protocol(ipv4.ipv4)
            u = pkt.get_protocol(udp.udp)
            self.n_pin["tot"] += 1
            if ip4 is None or u is None:
                self.busy += time.perf_counter() - t1
                return
            cls = u.dst_port if u.dst_port in c["classes"] else (u.src_port if u.src_port in c["classes"] else 0)
            self.n_pin[cls] += 1
            if ip4.dst == c["srv_ip"] and u.dst_port in c["classes"]:
                self.src_cnt[u.dst_port][ip4.src] += 1
                self.n_req[u.dst_port] += 1
                if self.polls <= c["warmup_polls"]:
                    self.known_src.add(ip4.src)                                 # allow-list learned from the sample during the warm-up
            if c["mode"] == "reactive":
                out = c["ports"].get(ip4.dst)
                if out is not None:
                    in_port = msg.match["in_port"]
                    m = par.OFPMatch(in_port=in_port, eth_type=0x0800, ip_proto=17, ipv4_src=ip4.src, ipv4_dst=ip4.dst, udp_src=u.src_port, udp_dst=u.dst_port)
                    if ip4.dst == c["srv_ip"] and u.dst_port in c["classes"]:
                        self._flow(PRIO_CLASS, m, inst=self._fwd_inst(out), idle=c["idle_timeout"])
                    else:
                        self._flow(PRIO_CLASS, m, [par.OFPActionOutput(out)], idle=c["idle_timeout"])
                    dp.send_msg(par.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER, in_port=in_port, actions=[par.OFPActionOutput(out)], data=msg.data))
            # hybrid: a sampled mirror (reason ACTION) was already forwarded by its bucket; a table-miss packet (unknown class) is dropped by design
            self.busy += time.perf_counter() - t1

        @set_ev_cls(ofp_event.EventOFPAggregateStatsReply, MAIN_DISPATCHER)
        def on_agg(self, ev):
            cls = self.pending.pop(ev.msg.xid, None)
            if cls is not None:
                b = ev.msg.body
                self.agg[cls] = (time.time(), b.packet_count, b.flow_count)

        @set_ev_cls(ofp_event.EventOFPTableStatsReply, MAIN_DISPATCHER)
        def on_tab(self, ev):
            self.table_active = sum(t.active_count for t in ev.msg.body)

        # ------------------------------------------------------------------ mitigation
        def _mitigate(self, ci, cp, why):
            c = self.c
            dp = self.dp
            ofp, par = dp.ofproto, dp.ofproto_parser
            srv_port = c["ports"][c["srv_ip"]]
            mit = c["mitigation"]
            self.mitigated[cp] = mit
            if mit == "none":
                self._ev("detected_no_action", cls=cp, why=why)
                return
            if mit == "uniform":
                # non-selective drop of a uniform_f share of the class: 16 cells of the low 4 bits of the UDP source port, round(16 f) of them are dropped
                f = float(c["uniform_f"])
                n_drop = int(round(16 * f))
                self._flow(PRIO_MIT, self._cls_match(cp), inst=self._fwd_inst(srv_port))
                for v in range(n_drop):
                    m = par.OFPMatch(eth_type=0x0800, ip_proto=17, ipv4_dst=c["srv_ip"], udp_dst=int(cp), udp_src=(v, 0x000F))
                    self._flow(PRIO_UNI, m, [])
                self._ev("mitigation_uniform", cls=cp, f=n_drop / 16.0, why=why)
                return
            if mit == "layered":
                cnt = collections.Counter()
                for w in self.src_win[cp]:
                    cnt.update(w)
                new = {s_: n for s_, n in cnt.items() if s_ not in self.known_src}
                tot_new = sum(new.values())
                acl = []
                if tot_new > 0:
                    top = [(s_, n) for s_, n in sorted(new.items(), key=lambda kv: -kv[1])[:int(c["acl_max"])] if n >= max(float(c["acl_min_n"]), c["acl_min_frac"] * tot_new)]
                    share = sum(n for _, n in top) / tot_new
                    if top and share >= c["acl_share"]:
                        acl = [s_ for s_, _ in top]
                for s_ in acl:
                    self._flow(PRIO_ACL, par.OFPMatch(eth_type=0x0800, ip_proto=17, ipv4_src=s_, ipv4_dst=c["srv_ip"], udp_dst=int(cp)), [])
                base = max(self.base_pps.get(cp, 0.0), c["min_pps"])
                self._meter(MID_MIT + ci, c["meter_k"] * base)
                self._flow(PRIO_MIT, self._cls_match(cp), inst=self._fwd_inst(srv_port, MID_MIT + ci))
                self._ev("mitigation_layered", cls=cp, acl_sources=len(acl), meter_pps=round(c["meter_k"] * base, 1), distinct_new_sources=len(new), sampled_new=tot_new,
                         known_sources=len(self.known_src), why=why)

        def _install_guard(self):
            c = self.c
            if c["guard_k"] <= 0:
                return
            ofp, par = self.dp.ofproto, self.dp.ofproto_parser
            srv_port = c["ports"][c["srv_ip"]]
            for ci, cp in enumerate(c["classes"]):
                base = max(self.base_pps.get(cp, 0.0), c["min_pps"])
                self._meter(MID_GUARD + ci, c["guard_k"] * base)
                self._flow(PRIO_GUARD, self._cls_match(cp), inst=self._fwd_inst(srv_port, MID_GUARD + ci))
            self._ev("guard_installed", guard_k=c["guard_k"], base={str(k): round(v, 1) for k, v in self.base_pps.items()})

        # ------------------------------------------------------------------ polling, detector, telemetry
        def _poller(self):
            c = self.c
            hub.sleep(0.5)
            while True:
                dpx = self.dp
                par = dpx.ofproto_parser
                ofp = dpx.ofproto
                for cp in c["classes"]:                  # table 1 only (the counter / mirror table): counting in both tables would count a packet twice
                    m = par.OFPMatch(eth_type=0x0800, ip_proto=17, ipv4_dst=c["srv_ip"], udp_dst=int(cp))
                    req = par.OFPAggregateStatsRequest(dpx, 0, MIRROR_TABLE, ofp.OFPP_ANY, ofp.OFPG_ANY, 0, 0, m)
                    dpx.send_msg(req)
                    self.pending[req.xid] = cp
                dpx.send_msg(par.OFPTableStatsRequest(dpx, 0))
                hub.sleep(0.15)                          # replies of THIS poll are used by this poll (no one-poll measurement lag)
                t_now = time.time()
                dt = max(t_now - self.tick_prev, 1e-3)
                self.tick_prev = t_now
                cpu = time.process_time()
                cpu_frac = (cpu - self.cpu_prev) / dt
                self.cpu_prev = cpu
                pin_tot = self.n_pin["tot"] / dt
                pin_cls = {cp: self.n_pin[cp] / dt for cp in c["classes"]}
                busy_frac = self.busy / dt
                self.n_pin.clear()
                req_prev = dict(self.n_req)
                self.n_req.clear()
                self.busy = 0.0
                for cp in c["classes"]:
                    self.src_win[cp].append(self.src_cnt[cp])
                self.src_cnt = collections.defaultdict(collections.Counter)
                pps = {}
                for cp in c["classes"]:
                    cur, prev = self.agg.get(cp), self.agg_prev.get(cp)
                    if cur and prev and cur[0] > prev[0]:
                        pps[cp] = max(cur[1] - prev[1], 0) / (cur[0] - prev[0])
                        if c["mode"] == "reactive":
                            pps[cp] += req_prev.get(cp, 0) / dt              # + the first packets of flows, which were punted and never reached table 1
                    if cur:
                        self.agg_prev[cp] = cur
                pin_est = dict(pin_cls)             # hybrid: saturates at sample_pps by construction (the point of a rate-limited mirror); reactive: the new-flow rate itself
                if self.t_run is None and c.get("t0_path") and os.path.exists(c["t0_path"]):
                    try:
                        self.t_run = float(open(c["t0_path"]).read())
                    except ValueError:
                        pass
                started = (self.t_run is None and not c.get("t0_path")) or (self.t_run is not None and t_now >= self.t_run)    # warm-up and detector count only from the traffic start
                if started:
                    self.polls += 1
                if not started:
                    pass
                elif self.polls <= c["warmup_polls"]:
                    for cp in c["classes"]:
                        self.hist[("pps", cp)].append(pps.get(cp, 0.0))
                        self.hist[("pin", cp)].append(pin_est[cp])
                    if self.polls == c["warmup_polls"]:
                        for cp in c["classes"]:
                            h = self.hist[("pps", cp)][1:] or [0.0]            # drop the first poll (no delta yet)
                            self.base_pps[cp] = sum(h) / len(h)
                            hp = self.hist[("pin", cp)][1:] or [0.0]
                            self.base_pin[cp] = sum(hp) / len(hp)
                        self._ev("baseline", pps={str(k): round(v, 1) for k, v in self.base_pps.items()}, pin={str(k): round(v, 1) for k, v in self.base_pin.items()})
                        self._install_guard()
                else:
                    for ci, cp in enumerate(c["classes"]):
                        if cp in self.mitigated:
                            continue
                        hot_pps = pps.get(cp, 0.0) > c["det_k"] * max(self.base_pps.get(cp, 0.0), c["min_pps"])
                        hot_pin = pin_est[cp] > c["pin_k"] * max(self.base_pin.get(cp, 0.0), c["min_pin"])
                        self.vote[cp] = self.vote[cp] + 1 if (hot_pps or hot_pin) else 0
                        if self.vote[cp] >= c["votes"]:
                            self._mitigate(ci, cp, why=dict(pps=round(pps.get(cp, 0.0), 1), pin_est=round(pin_est[cp], 1)))
                row = dict(t=round(t_now, 3), pin_tot=round(pin_tot, 1), pin_cls={str(k): round(v, 1) for k, v in pin_cls.items()}, pps={str(k): round(v, 1) for k, v in pps.items()},
                           cpu_frac=round(cpu_frac, 4), busy_frac=round(busy_frac, 4), table_active=self.table_active, mitigated=sorted(self.mitigated))
                self.fout.write(json.dumps(dict(tick=row)) + "\n")
                self.fout.flush()
                hub.sleep(max(c["poll"] - 0.15, 0.05))


def main():
    if not HAVE_OSKEN:
        sys.stderr.write("os-ken is not importable: " + _IMPORT_ERR + "\n")
        sys.exit(3)
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("P2_OSKEN_CFG")
    if not cfgp:
        sys.stderr.write("usage: python3 p2_osken_app.py config.json\n")
        sys.exit(2)
    os.environ["P2_OSKEN_CFG"] = cfgp
    CFG.update(json.load(open(cfgp)))
    from os_ken import cfg as oscfg
    from os_ken.base.app_manager import AppManager
    import os_ken.controller.controller            # noqa: F401  (registers the ofp_* options)
    oscfg.CONF(args=["--ofp-tcp-listen-port", str(CFG["ofport"]), "--ofp-listen-host", "127.0.0.1"], project="os_ken", default_config_files=[])
    AppManager.run_apps(["p2_osken_app"])


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
