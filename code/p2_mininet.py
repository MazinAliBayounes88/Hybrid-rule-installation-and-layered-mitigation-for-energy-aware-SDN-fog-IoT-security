"""
p2_mininet.py (v5) -- Mininet + Open vSwitch + OS-Ken validation of the control-plane mechanisms of the Paper-2 simulator.

WHAT IT CHECKS (qualitatively -- directions and orders of magnitude, NOT absolute numbers)
  Real OVS switch (userspace datapath: no kernel module needed), real OpenFlow 1.3 messages, a real Python controller (p2_osken_app.py, OS-Ken), real UDP traffic from
  Python processes inside Mininet host namespaces:
     benign clients  : sessions of 4 UDP packets to a service on the fog server (echo), Poisson session starts  -> first-packet RTT, delivery ratio
     attacker        : raw-socket UDP flood with SPOOFED sources (every packet a new 5-tuple) or from a fixed pool of 50 'bots'
     flash crowd     : benign session rate x4 (no attack) -> collateral damage of a mitigation
  modes: reactive (per-flow entries via packet-in) | hybrid (class wildcards in table 0 + a metered, i.e. RATE-LIMITED, mirror to the controller in table 1 + metered table-miss)
  mitigations: none | uniform (source-blind drop of 11/16 of the class, by the low bits of the UDP source port) | layered (source ACL for new, concentrated sources + class meter) | layered+guard (standing meter)
  departures from the simulator (deliberate, see p2_osken_app.py): rate-limited instead of probabilistic mirror; warm-up allow-list for the ACL; uniform drop is hashed on the source port, not random per packet
  measured: controller packet-in rate and CPU, table occupancy, benign first-packet RTT and delivery, attack packets that reach the server, detection delay.

WHAT IT DOES NOT CHECK: energy, fog-node scaling, TCAM capacity limits, the simulator's absolute rates.  The topology is ONE switch and ONE server: the sensible claim is
"the mechanism behaves in the direction the simulator assumes", not "the simulator is validated".  Scale is small on purpose (a software switch and a Python controller
saturate at ~10^3 packet-ins/s, which is exactly the regime that makes the reactive-vs-hybrid contrast visible).

USAGE (Linux, root)        python3 p2_mininet.py preflight
                           python3 p2_mininet.py run --out OUT [--quick] [--reps 2] [--scenarios normal,ddos_spoofed] ...
                           python3 p2_mininet.py analyze --out OUT [--sim RESULTS_DIR]
  Colab: it is Linux and root; whether network namespaces + Open vSwitch work there is checked by `preflight` (they did in the author's test environment, which is NOT Colab).
  No Linux at all: GitHub Codespaces (needs `--privileged`-like capabilities, may fail), WSL2 on Windows 11 (works with Ubuntu + `sudo apt install mininet openvswitch-switch`), or a VM.
"""
import os
import sys
import json
import time
import math
import heapq
import random
import socket
import struct
import select
import signal
import shutil
import argparse
import subprocess
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "p2_osken_app.py")
SRV_IP = "10.0.0.10"
BENIGN = {1: "10.0.0.1", 2: "10.0.0.2", 3: "10.0.0.3"}
ATT_IP = "10.0.0.4"
PORTS = {BENIGN[1]: 1, BENIGN[2]: 2, BENIGN[3]: 3, ATT_IP: 4, SRV_IP: 5}
CLASSES = [5683, 9000]
SCENARIOS = ("normal", "flash_crowd", "ddos_spoofed", "ddos_botnet")
MODES = ("reactive", "hybrid")
MITS = ("none", "uniform", "layered", "layered+guard")
# the 11 runs the nine predicates M1-M9 need (plus nothing else): ~5.5 minutes.  "full" = every scenario x mode x mitigation.
CORE = [("normal", "reactive", "none"), ("normal", "hybrid", "none"), ("normal", "hybrid", "layered"),
        ("ddos_spoofed", "reactive", "none"), ("ddos_spoofed", "hybrid", "none"), ("ddos_spoofed", "hybrid", "uniform"), ("ddos_spoofed", "hybrid", "layered"),
        ("ddos_botnet", "hybrid", "none"), ("ddos_botnet", "hybrid", "layered"),
        ("flash_crowd", "hybrid", "none"), ("flash_crowd", "hybrid", "layered")]

INSTALL_HELP = """\
Ubuntu / Debian / Colab (root):
  apt-get update && apt-get install -y mininet openvswitch-switch iproute2 net-tools ethtool
  pip install os-ken
  service openvswitch-switch start      (or: /usr/share/openvswitch/scripts/ovs-ctl start)
Mininet is run with the SYSTEM python3 (apt's python3-mininet); in a virtualenv/conda python it may not be importable -> use /usr/bin/python3.
Windows: use WSL2 (Ubuntu) and the same commands.  macOS: use a Linux VM (UTM / Multipass / Docker Desktop VM with --privileged)."""


# ====================================================================================================== preflight
def _sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:                                                                   # noqa: BLE001
        return 99, repr(e)


def ensure_ovs():
    rc, out = _sh("ovs-vsctl --timeout=3 show")
    if rc == 0:
        return True, "already running"
    for cmd in ("service openvswitch-switch start", "/usr/share/openvswitch/scripts/ovs-ctl start", "ovs-ctl start"):
        _sh(cmd, timeout=40)
        time.sleep(1.0)
        rc, out = _sh("ovs-vsctl --timeout=3 show")
        if rc == 0:
            return True, f"started with `{cmd}`"
    return False, out


def preflight(verbose=True):
    """Returns (ok, report-dict).  Never raises."""
    rep = {}
    rep["root"] = (os.geteuid() == 0) if hasattr(os, "geteuid") else False
    rep["python"] = sys.version.split()[0] + " at " + sys.executable
    rc, out = _sh("unshare -n true && echo ok")
    rep["network_namespaces"] = (rc == 0, out[-120:])
    rc, out = _sh("ip link add p2veth0 type veth peer name p2veth1 && ip link del p2veth0 && echo ok")
    rep["veth"] = (rc == 0, out[-120:])
    rc, out = _sh("which mnexec")
    rep["mnexec"] = (rc == 0, out)
    rc, out = _sh("which ethtool")
    rep["ethtool"] = (rc == 0, out or "missing: apt-get install -y ethtool (needed: the userspace datapath breaks offloaded UDP checksums)")
    ok, out = ensure_ovs()
    rep["open_vswitch"] = (ok, out[-200:])
    rc, out = _sh("ovs-vsctl --version | head -1")
    rep["ovs_version"] = out
    rc, out = _sh("ovs-vsctl --timeout=3 get bridge nonexistent datapath_type 2>&1 | head -1")
    for m in ("mininet", "os_ken"):
        try:
            try:
                __import__(m)
            except ImportError:
                for extra in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
                    if os.path.isdir(extra) and extra not in sys.path:
                        sys.path.append(extra)
                __import__(m)
            rep[m] = (True, getattr(sys.modules[m], "__version__", "?"))
        except Exception as e:                                                               # noqa: BLE001
            rep[m] = (False, repr(e))
    good = bool(rep["root"]) and all(v[0] for k, v in rep.items() if isinstance(v, tuple))
    if verbose:
        for k, v in rep.items():
            print(f"  {k:20s} {v}")
        print("PREFLIGHT:", "OK" if good else "NOT OK")
        if not good:
            print(INSTALL_HELP)
            if not rep["root"]:
                print("  -> run as root (sudo / Colab).")
            if not rep["network_namespaces"][0] or not rep["veth"][0]:
                print("  -> this machine does not allow network namespaces / veth (typical for some containers and some Colab runtimes): use WSL2, a VM, or a Codespace.")
    return good, rep


# ====================================================================================================== traffic roles (run INSIDE the Mininet hosts)
def _pkt(src, dst, sport, dport, payload):
    ulen = 8 + len(payload)
    udp = struct.pack("!HHHH", sport, dport, ulen, 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + ulen, 0, 0, 64, 17, 0, socket.inet_aton(src), socket.inet_aton(dst))
    return ip + udp


def role_server(a):
    socks = {}
    for p in a.classes:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        s.bind(("0.0.0.0", p))
        s.setblocking(False)
        socks[s.fileno()] = s
    ben, atk = collections.Counter(), collections.Counter()
    end = a.t0 + a.T + 1.0
    while time.time() < end:
        r, _, _ = select.select(list(socks), [], [], 0.2)
        for fd in r:
            s = socks[fd]
            for _ in range(512):
                try:
                    data, addr = s.recvfrom(2048)
                except (BlockingIOError, InterruptedError):
                    break
                b = int(time.time() - a.t0)
                if data[:3] == b"BEN":
                    ben[b] += 1
                    try:
                        s.sendto(data, addr)
                    except OSError:
                        pass
                else:
                    atk[b] += 1
    json.dump(dict(ben_rx=ben, atk_rx=atk), open(a.out, "w"))


def role_client(a):
    rnd = random.Random(a.seed)
    end = a.t0 + a.T
    ev = []                                                                                  # (time, kind, sid, seq)
    socks, sess, recs = {}, {}, []
    sid = 0
    t = a.t0 + 0.2

    def rate(tt):
        return a.rate * (a.mult if (a.mult != 1.0 and tt - a.t0 >= a.t_attack) else 1.0)

    heapq.heappush(ev, (t, "start", 0, 0))
    while True:
        now = time.time()
        if now > end + 1.5:
            break
        wait = 0.01
        if ev:
            wait = max(0.0, min(0.05, ev[0][0] - now))
        r, _, _ = select.select(list(socks), [], [], wait) if socks else ([], [], [])
        if not socks and wait:
            time.sleep(wait)
        for s in r:
            try:
                data, _ = s.recvfrom(2048)
            except (BlockingIOError, OSError):
                continue
            if data[:3] == b"BEN":
                _, sd, sq, ts = struct.unpack("!3sIHd", data[:17])
                rec = sess.get(sd)
                if rec is not None and rec["rtt"][sq] is None:
                    rec["rtt"][sq] = (time.time() - ts) * 1000.0
        now = time.time()
        while ev and ev[0][0] <= now:
            tt, kind, sd, sq = heapq.heappop(ev)
            if kind == "start":
                if tt < end:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.bind(("0.0.0.0", 0))
                    s.setblocking(False)
                    cport = CLASSES[0] if rnd.random() < 0.8 else CLASSES[1]
                    sid += 1
                    socks[s] = sid
                    sess[sid] = dict(sock=s, t=tt - a.t0, port=cport, rtt=[None] * a.npk)
                    for q in range(a.npk):
                        heapq.heappush(ev, (tt + q * a.gap, "send", sid, q))
                    heapq.heappush(ev, (tt + a.npk * a.gap + 1.0, "close", sid, 0))
                    heapq.heappush(ev, (tt + rnd.expovariate(rate(tt)), "start", 0, 0))
            elif kind == "send":
                rec = sess[sd]
                try:
                    rec["sock"].sendto(struct.pack("!3sIHd", b"BEN", sd, sq, time.time()) + b"x" * 8, (SRV_IP, rec["port"]))
                except OSError:
                    pass
            elif kind == "close":
                rec = sess.pop(sd)
                socks.pop(rec["sock"], None)
                rec["sock"].close()
                recs.append((round(rec["t"], 3), rec["port"], rec["rtt"]))
    json.dump(dict(sessions=recs), open(a.out, "w"))


def role_attacker(a):
    rnd = random.Random(a.seed)
    s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_RAW)
    pool = [f"10.2.0.{i}" for i in range(1, a.n_bots + 1)]
    payload = b"ATK" + b"\x00" * 21
    start, end = a.t0 + a.t_attack, a.t0 + a.T
    while time.time() < start:
        time.sleep(0.005)
    sent = collections.Counter()
    slice_s, carry = 0.01, 0.0
    nxt = time.time()
    while True:
        now = time.time()
        if now >= end:
            break
        carry += a.rate * slice_s
        n = int(carry)
        carry -= n
        b = int(now - a.t0)
        for _ in range(n):
            if a.kind == "spoofed":
                src = f"10.1.{rnd.randrange(256)}.{rnd.randrange(1, 255)}"
            else:
                src = pool[rnd.randrange(len(pool))]
            try:
                s.sendto(_pkt(src, SRV_IP, rnd.randrange(1024, 65535), CLASSES[0], payload), (SRV_IP, 0))
                sent[b] += 1
            except OSError:
                pass
        nxt += slice_s
        d = nxt - time.time()
        if d > 0:
            time.sleep(d)
        elif d < -0.2:
            nxt = time.time()
    json.dump(dict(sent=sent), open(a.out, "w"))


# ====================================================================================================== one run
def _wait_port(port, timeout=15.0):
    t = time.time()
    while time.time() - t < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def run_one(scn, mode, mit, rep, outdir, T=22.0, t_attack=8.0, atk_pps=4000, rate=20.0, flash_mult=4.0, ofport=6653, ctrl_over=None, log=print):
    """Builds the network, runs the controller + traffic for T seconds, returns the raw measurements of this run (dict)."""
    for extra in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):           # Debian's python3-mininet, seen from a non-system interpreter
        if os.path.isdir(extra) and extra not in sys.path:
            sys.path.append(extra)
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController
    from mininet.log import setLogLevel
    setLogLevel("error")
    name = f"{scn}__{mode}__{mit.replace('+', '_')}__r{rep}"
    rd = os.path.join(outdir, "runs", name)
    shutil.rmtree(rd, ignore_errors=True)
    os.makedirs(rd, exist_ok=True)
    guard = 2.0 if mit.endswith("+guard") else 0.0
    cfg = dict(mode=mode, mitigation=mit.split("+")[0], ofport=ofport, stats_path=os.path.join(rd, "ctrl_stats.jsonl"), ready_path=os.path.join(rd, "ctrl_ready"), t0_path=os.path.join(rd, "ctrl_t0"), srv_ip=SRV_IP,
               ports=PORTS, classes=CLASSES, guard_k=guard)
    cfg.update(ctrl_over or {})
    cfgp = os.path.join(rd, "ctrl_cfg.json")
    json.dump(cfg, open(cfgp, "w"))
    ok, why = ensure_ovs()
    if not ok:
        raise RuntimeError("Open vSwitch is not running: " + why)
    clog = open(os.path.join(rd, "ctrl.log"), "w")
    ctrl = subprocess.Popen([sys.executable, APP, cfgp], stdout=clog, stderr=subprocess.STDOUT, cwd=HERE)
    net = None
    procs = []
    res = dict(scenario=scn, mode=mode, mitigation=mit, rep=rep, T=T, t_attack=t_attack, atk_pps=atk_pps if scn.startswith("ddos") else 0, error="")
    try:
        if not _wait_port(ofport):
            raise RuntimeError("controller did not start: " + open(os.path.join(rd, "ctrl.log")).read()[-500:])
        net = Mininet(switch=OVSSwitch, controller=None, autoSetMacs=True, waitConnected=False)
        s1 = net.addSwitch("s1", protocols="OpenFlow13", datapath="user")
        hosts = {}
        for ip, p in PORTS.items():
            nm = "srv" if ip == SRV_IP else ("att" if ip == ATT_IP else f"hb{p}")
            hosts[nm] = net.addHost(nm, ip=ip + "/24")
            net.addLink(hosts[nm], s1, port2=p)
        net.addController(RemoteController("c0", ip="127.0.0.1", port=ofport))
        net.start()
        # the userspace datapath does not complete partial (offloaded) UDP checksums: without this the hosts drop every benign datagram as a checksum error
        for h in hosts.values():
            h.cmd(f"ethtool -K {h.name}-eth0 tx off rx off tso off gso off gro off")
        for ip, p in PORTS.items():
            s1.cmd(f"ethtool -K s1-eth{p} tx off rx off tso off gso off gro off")
        t = time.time()
        while time.time() - t < 20 and not os.path.exists(cfg["ready_path"]):
            time.sleep(0.2)
        if not os.path.exists(cfg["ready_path"]):
            raise RuntimeError("switch did not connect to the controller")
        for h in hosts.values():
            for h2 in hosts.values():
                if h2 is not h:
                    h.setARP(h2.IP(), h2.MAC())
        t0 = time.time() + 2.0
        open(cfg["t0_path"], "w").write(repr(t0))
        py = sys.executable
        common = ["--t0", str(t0), "--T", str(T)]

        def spawn(host, role, extra, tag):
            out = os.path.join(rd, f"{tag}.json")
            lg = open(os.path.join(rd, f"{tag}.log"), "w")
            p = host.popen([py, os.path.abspath(__file__), "--role", role, "--out", out] + common + extra, stdout=lg, stderr=subprocess.STDOUT)
            procs.append((p, lg, out, tag))

        spawn(hosts["srv"], "server", [], "server")
        time.sleep(0.5)
        mult = flash_mult if scn == "flash_crowd" else 1.0
        for i in (1, 2, 3):
            spawn(hosts[f"hb{i}"], "client", ["--seed", str(1000 * rep + i), "--rate", str(rate), "--mult", str(mult), "--t-attack", str(t_attack)], f"client{i}")
        if scn.startswith("ddos"):
            spawn(hosts["att"], "attacker", ["--seed", str(77 + rep), "--rate", str(atk_pps), "--kind", "spoofed" if scn == "ddos_spoofed" else "botnet", "--t-attack", str(t_attack)], "attacker")
        deadline = t0 + T + 4.0
        while time.time() < deadline:
            time.sleep(0.25)
        for p, lg, out, tag in procs:
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
            lg.close()
        # table counters of the whole switch at the end
        res["ovs_tables"] = s1.cmd("ovs-ofctl -O OpenFlow13 dump-tables s1 | head -4").strip()[:300]
        res["t0"] = t0
    except Exception as e:                                                                   # noqa: BLE001
        res["error"] = repr(e)
        log(f"[mininet] {name}: ERROR {e!r}")
    finally:
        for p, lg, out, tag in procs:
            if p.poll() is None:
                p.kill()
        try:
            if net is not None:
                net.stop()
        except Exception:                                                                    # noqa: BLE001
            pass
        ctrl.terminate()
        try:
            ctrl.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ctrl.kill()
        clog.close()
        _sh("ovs-vsctl --if-exists del-br s1", timeout=10)
    if not res["error"]:
        res.update(measure(rd, res))
    json.dump({k: v for k, v in res.items() if k != "ovs_tables"} | {"ovs_tables": res.get("ovs_tables", "")}, open(os.path.join(rd, "result.json"), "w"), default=str)
    return res


def _pctl(x, q):
    x = sorted(v for v in x if v is not None and not math.isnan(v))
    if not x:
        return float("nan")
    k = (len(x) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return x[f] + (x[c] - x[f]) * (k - f)


def measure(rd, res):
    """Turns the raw files of one run into the metrics (windows relative to the attack start)."""
    t0, T, ta = res["t0"], res["T"], res["t_attack"]
    W = dict(pre=(max(ta - 4.0, 1.0), ta), early=(ta, ta + 4.0), late=(ta + 4.0, T))
    out = {}
    sess = []
    for i in (1, 2, 3):
        p = os.path.join(rd, f"client{i}.json")
        if os.path.exists(p):
            sess += json.load(open(p))["sessions"]
    srv = json.load(open(os.path.join(rd, "server.json"))) if os.path.exists(os.path.join(rd, "server.json")) else dict(atk_rx={}, ben_rx={})
    att = json.load(open(os.path.join(rd, "attacker.json"))) if os.path.exists(os.path.join(rd, "attacker.json")) else dict(sent={})
    ticks, events = [], []
    sp = os.path.join(rd, "ctrl_stats.jsonl")
    if os.path.exists(sp):
        for line in open(sp):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "tick" in d:
                ticks.append(d["tick"])
            elif "event" in d:
                events.append(d["event"])
    for w, (a, b) in W.items():
        ss = [s for s in sess if a <= s[0] < b]
        first = [s[2][0] for s in ss if s[2][0] is not None]
        npk = sum(len(s[2]) for s in ss)
        got = sum(1 for s in ss for r in s[2] if r is not None)
        out[f"{w}_sessions"] = len(ss)
        out[f"{w}_rtt1_p50_ms"] = _pctl(first, 0.5)
        out[f"{w}_rtt1_p95_ms"] = _pctl(first, 0.95)
        out[f"{w}_setup_fail"] = 1.0 - len(first) / len(ss) if ss else float("nan")
        out[f"{w}_ben_delivery"] = got / npk if npk else float("nan")
        sent = sum(v for k, v in att["sent"].items() if a <= float(k) < b)
        rx = sum(v for k, v in srv["atk_rx"].items() if a <= float(k) < b)
        out[f"{w}_atk_sent"] = sent
        out[f"{w}_atk_pass"] = rx / sent if sent else float("nan")
        tk = [x for x in ticks if a <= x["t"] - t0 < b]
        out[f"{w}_pin_rate"] = sum(x["pin_tot"] for x in tk) / len(tk) if tk else float("nan")
        cf = [x["cpu_frac"] for x in tk]
        out[f"{w}_ctrl_cpu_mean"] = sum(cf) / len(cf) if cf else float("nan")
        out[f"{w}_ctrl_cpu_p95"] = _pctl(cf, 0.95)
        out[f"{w}_ctrl_busy"] = sum(x["busy_frac"] for x in tk) / len(tk) if tk else float("nan")
        out[f"{w}_table_active"] = max((x["table_active"] for x in tk), default=float("nan"))
    out["table_peak"] = max((x["table_active"] for x in ticks), default=float("nan"))
    det = [e for e in events if e["what"] in ("mitigation_uniform", "mitigation_layered", "detected_no_action")]
    out["detected"] = bool(det)
    out["t_detect_s"] = (min(e["t"] for e in det) - (t0 + ta)) if det else float("nan")
    out["detected_before_attack"] = bool(det) and min(e["t"] for e in det) < t0 + ta
    lay = [e for e in events if e["what"] == "mitigation_layered"]
    out["acl_sources"] = lay[0]["acl_sources"] if lay else 0
    out["n_ticks"] = len(ticks)
    return out


# ====================================================================================================== matrix, summary, comparison with the simulator
def run_matrix(outdir, scenarios=SCENARIOS, modes=MODES, mits=MITS, reps=1, T=22.0, t_attack=8.0, atk_pps=4000, log=print, resume=True, ctrl_over=None, combos=None):
    import pandas as pd
    os.makedirs(outdir, exist_ok=True)
    csvp = os.path.join(outdir, "mininet_runs.csv")
    df = pd.read_csv(csvp) if (resume and os.path.exists(csvp)) else pd.DataFrame()
    done = set(zip(df.scenario, df["mode"], df.mitigation, df.rep)) if len(df) else set()
    grid = list(combos) if combos else [(s, m, g) for s in scenarios for m in modes for g in mits]
    todo = [(s, m, g, r) for r in range(reps) for (s, m, g) in grid if (s, m, g, r) not in done]
    log(f"[mininet] {len(todo)} runs to do ({len(done)} already on disk), about {T + 8:.0f} s each")
    for i, (s, m, g, r) in enumerate(todo, 1):
        t = time.time()
        res = run_one(s, m, g, r, outdir, T=T, t_attack=t_attack, atk_pps=atk_pps, log=log, ctrl_over=ctrl_over, ofport=6653)
        row = {k: v for k, v in res.items() if k != "ovs_tables"}
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        tmp = csvp + ".tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, csvp)
        log(f"[mininet] {i}/{len(todo)} {s}/{m}/{g}/r{r}  late: pin={row.get('late_pin_rate', float('nan')):.0f}/s rtt95={row.get('late_rtt1_p95_ms', float('nan')):.1f}ms "
            f"ben={row.get('late_ben_delivery', float('nan')):.2f} atk_pass={row.get('late_atk_pass', float('nan')):.2f} detect={row.get('t_detect_s', float('nan')):.1f}s "
            f"{'ERR ' + row['error'] if row.get('error') else ''} ({time.time() - t:.0f}s)")
    return df


def summarize(df):
    import pandas as pd
    d = df[df.error.fillna("") == ""]
    cols = [c for c in d.columns if c.startswith(("pre_", "early_", "late_")) or c in ("table_peak", "t_detect_s", "acl_sources", "detected", "detected_before_attack")]
    g = d.groupby(["scenario", "mode", "mitigation"])[cols].mean(numeric_only=True)
    g["n_runs"] = d.groupby(["scenario", "mode", "mitigation"]).size()
    return g.reset_index()


def predicates(S):
    """Directional claims of the simulator, stated BEFORE the Mininet runs were looked at.  Each: (id, text, function(S) -> (value-string, bool or None))."""
    def get(s, m, g, c):
        x = S[(S.scenario == s) & (S["mode"] == m) & (S.mitigation == g)]
        return float(x[c].iloc[0]) if len(x) and c in x else float("nan")

    P = []

    def ratio_gt(c, s, a, b, g, k):
        va, vb = get(s, a, g, c), get(s, b, g, c)
        return (f"{va:.3g} vs {vb:.3g}", (va > k * vb) if not (math.isnan(va) or math.isnan(vb)) else None)

    P.append(("M1", "ddos_spoofed, no mitigation: packet-in rate reactive > 5 x hybrid (sim H1a: hybrid cuts controller load)", lambda S: ratio_gt("late_pin_rate", "ddos_spoofed", "reactive", "hybrid", "none", 5.0)))
    P.append(("M2", "ddos_spoofed, no mitigation: switch table occupancy reactive > 5 x hybrid (sim: tcam_peak)", lambda S: ratio_gt("table_peak", "ddos_spoofed", "reactive", "hybrid", "none", 5.0)))
    def rtt_gt():
        def f(S):
            def v(m):
                r = get("ddos_spoofed", m, "none", "late_rtt1_p95_ms")
                sf = get("ddos_spoofed", m, "none", "late_setup_fail")
                return float("inf") if (math.isnan(r) and sf == sf and sf >= 0.99) else r          # no first packet answered at all = delay beyond the observation window
            a, b = v("reactive"), v("hybrid")
            return (f"{a:.3g} vs {b:.3g}", (a > b) if not (math.isnan(a) or math.isnan(b)) else None)
        return f
    P.append(("M3", "ddos_spoofed, no mitigation: benign first-packet RTT p95 reactive > hybrid (sim: setup_ms); 'no first packet answered' counts as an infinite delay (rule added after the first quick run, where this happened)", rtt_gt()))
    P.append(("M4", "normal: no detector firing before / without an attack, any mode (sim: no false alarm in normal)",
              lambda S: (str(sorted(set(S[S.scenario == "normal"].detected.astype(float)))), bool((S[S.scenario == "normal"].detected.astype(float) == 0).all()) if len(S[S.scenario == "normal"]) else None)))

    def acl_blind():
        return lambda S: (f"acl_sources spoofed={get('ddos_spoofed', 'hybrid', 'layered', 'acl_sources'):.0f} botnet={get('ddos_botnet', 'hybrid', 'layered', 'acl_sources'):.0f}",
                          (get("ddos_spoofed", "hybrid", "layered", "acl_sources") == 0 and get("ddos_botnet", "hybrid", "layered", "acl_sources") > 0)
                          if not math.isnan(get("ddos_botnet", "hybrid", "layered", "acl_sources")) else None)
    P.append(("M5", "layered: the source ACL finds the concentrated botnet sources but NOT spoofed random sources (sim: ACL blind to spoofing)", acl_blind()))

    def lower(c, s, m, a, b, k=1.0):
        va, vb = get(s, m, a, c), get(s, m, b, c)
        return (f"{va:.3g} vs {vb:.3g}", (va < k * vb) if not (math.isnan(va) or math.isnan(vb)) else None)
    P.append(("M6", "ddos_botnet, hybrid: layered lets through < 70 % of the attack packets that no mitigation lets through (sim E2: layered works on identifiable sources)", lambda S: lower("late_atk_pass", "ddos_botnet", "hybrid", "layered", "none", 0.7)))
    P.append(("M7", "ddos_spoofed, hybrid: layered (meter) lets through < 70 % of the attack of 'none'", lambda S: lower("late_atk_pass", "ddos_spoofed", "hybrid", "layered", "none", 0.7)))
    P.append(("M8", "ddos_spoofed, hybrid: uniform drop hurts benign delivery more than layered (collateral; sim: uniform is Paper 1's blunt tool)", lambda S: lower("late_ben_delivery", "ddos_spoofed", "hybrid", "uniform", "layered", 1.0)))
    P.append(("M9", "flash_crowd, hybrid: a mitigation costs benign delivery (layered < none) -- the price of a detector that cannot tell a crowd from a flood", lambda S: lower("late_ben_delivery", "flash_crowd", "hybrid", "layered", "none", 1.0)))
    return P


def compare_with_sim(S, sim_dir=None):
    """Mechanical predicate table.  `sim_dir` (results folder of the notebook) adds the simulator's own numbers for the same contrasts when E1 / E2 exist."""
    import pandas as pd
    rows = []
    sim = {}
    if sim_dir and os.path.exists(os.path.join(sim_dir, "csv", "E1.csv")):
        e1 = pd.read_csv(os.path.join(sim_dir, "csv", "E1.csv"))
        for s in ("ddos_spoofed", "ddos_botnet", "normal"):
            for c in ("ctrl_cpu_p95", "setup_ms", "tcam_peak", "pin_peak_per_s", "goodput", "attack_pass"):
                if c in e1:
                    a = e1[(e1.scenario == s) & (e1["mode"] == "reactive")][c].mean()
                    b = e1[(e1.scenario == s) & (e1["mode"] == "hybrid")][c].mean()
                    sim[(s, c)] = (a, b)
    simtxt = {"M1": ("ddos_spoofed", "pin_peak_per_s"), "M2": ("ddos_spoofed", "tcam_peak"), "M3": ("ddos_spoofed", "setup_ms")}
    for pid, text, fn in predicates(S):
        v, ok = fn(S)
        st = ""
        if pid in simtxt and simtxt[pid] in sim:
            a, b = sim[simtxt[pid]]
            st = f"simulator E1 {simtxt[pid][1]}: reactive {a:.3g} vs hybrid {b:.3g}  ({'same direction' if a > b else 'OPPOSITE direction'})"
        rows.append(dict(id=pid, claim=text, mininet=v, holds=("YES" if ok else ("NO" if ok is not None else "n/a")), simulator_same_contrast=st))
    return pd.DataFrame(rows)


def figure(S, path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    metrics = [("late_pin_rate", "controller packet-in rate (/s)", True), ("late_rtt1_p95_ms", "benign first-packet RTT p95 (ms)", True), ("late_ben_delivery", "benign packets answered", False),
               ("late_atk_pass", "attack packets reaching the server", False)]
    scns = [s for s in SCENARIOS if s in set(S.scenario)]
    fig, axes = plt.subplots(len(metrics), len(scns), figsize=(3.4 * len(scns), 2.5 * len(metrics)), squeeze=False)
    combos = [(m, g) for m in MODES for g in MITS if ((S["mode"] == m) & (S.mitigation == g)).any()]
    for r, (c, lab, lg) in enumerate(metrics):
        for k, s in enumerate(scns):
            ax = axes[r, k]
            vals = []
            for i, (m, g) in enumerate(combos):
                x = S[(S.scenario == s) & (S["mode"] == m) & (S.mitigation == g)]
                v = float(x[c].iloc[0]) if len(x) else np.nan
                vals.append(v)
                ax.bar(i, v, color=ok[MITS.index(g) % len(ok)], hatch="//" if m == "reactive" else None, edgecolor="k", linewidth=0.5)
            if not np.isfinite(vals).any():          # e.g. attack packets in a scenario WITHOUT attack traffic: undefined, not zero
                ax.set_yticks([])
                ax.text(0.5, 0.5, "n/a: no attack traffic\nin this scenario", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            ax.set_xticks(range(len(combos)))
            ax.set_xticklabels([f"{m[:3]}\n{g.replace('layered', 'lay').replace('+guard', '+g')}" for m, g in combos], fontsize=6)
            if lg:
                ax.set_yscale("log")
            if k == 0:
                ax.set_ylabel(lab, fontsize=7)
            if r == 0:
                ax.set_title(s, fontsize=9)
    fig.suptitle("Mininet + OVS + OS-Ken (hatched = reactive, plain = hybrid; colour = mitigation). Late window = from 4 s after the attack starts. Qualitative validation only.", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ====================================================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="")
    ap.add_argument("--role", default="")
    ap.add_argument("--out", default="mininet_out")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--T", type=float, default=22.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--t-attack", dest="t_attack", type=float, default=8.0)
    ap.add_argument("--kind", default="spoofed")
    ap.add_argument("--n-bots", dest="n_bots", type=int, default=50)
    ap.add_argument("--npk", type=int, default=4)
    ap.add_argument("--gap", type=float, default=0.02)
    ap.add_argument("--classes", type=int, nargs="*", default=CLASSES)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--mits", default=",".join(MITS))
    ap.add_argument("--atk-pps", dest="atk_pps", type=float, default=4000)
    ap.add_argument("--sim", default="")
    a = ap.parse_args(argv)
    if a.role:
        {"server": role_server, "client": role_client, "attacker": role_attacker}[a.role](a)
        return 0
    if a.cmd == "preflight":
        ok, _ = preflight()
        return 0 if ok else 1
    if a.cmd == "run":
        ok, _ = preflight(verbose=False)
        if not ok:
            preflight()
            return 1
        scn, mo, mi = a.scenarios.split(","), a.modes.split(","), a.mits.split(",")
        run_matrix(a.out, scn, mo, mi, reps=a.reps, T=a.T, atk_pps=a.atk_pps, combos=CORE if a.quick else None)
        a.cmd = "analyze"
    if a.cmd == "analyze":
        import pandas as pd
        df = pd.read_csv(os.path.join(a.out, "mininet_runs.csv"))
        S = summarize(df)
        S.to_csv(os.path.join(a.out, "mininet_summary.csv"), index=False)
        C = compare_with_sim(S, a.sim or None)
        C.to_csv(os.path.join(a.out, "mininet_vs_simulator.csv"), index=False)
        print(C.to_string(index=False))
        figure(S, os.path.join(a.out, "MN_F1_mininet.png"))
        print(f"runs: {len(df)}  errors: {int((df.error.fillna('') != '').sum())}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
