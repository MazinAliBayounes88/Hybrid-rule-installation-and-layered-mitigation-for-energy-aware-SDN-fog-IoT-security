"""
p2_bench.py -- measurement methodology: micro-benchmarks of the operations the SDN-Fog framework performs (thesis objective 2).

WHAT IS MEASURED (on the machine that runs this notebook -- a Colab VM, NOT on a fog node):
  * symmetric crypto : AES-128-GCM, AES-256-GCM, ChaCha20-Poly1305  -> time = a + b * bytes  (b = ns per byte, a = fixed ns per call)
  * key exchange     : X25519 ECDH + HKDF + ECDSA-P256 sign / verify (one handshake of a TLS-1.3-like exchange), PBKDF2 login check
  * detectors        : rule (thresholds), XGBoost (per decision window and per inspected flow), trust-score update
  * OpenFlow message : packing one OFPT_FLOW_MOD (header + match + instruction) in Python  (message construction only; NOT switch/TCAM time)
ENERGY: if Intel RAPL is readable (/sys/class/powercap/intel-rapl*/energy_uj) the package energy of every benchmark loop is measured
(idle baseline subtracted). Colab normally does NOT expose RAPL; then energy = CPU time x `p_inc_W` (an ASSUMED incremental power per busy core),
and every row says which of the two it is (`j_source`).
HOW IT IS USED: the numbers become model inputs of the simulator:  cycles/byte and cycles/handshake (x an `arch_penalty` that maps the
host CPU to the fog node class) in p2_core.CRYPTO_PRESETS, and per-decision detector costs in p2_energy.make_params. The translation host -> fog node is
an assumption (swept in E8); the host measurements themselves are real.
"""
import glob
import json
import os
import platform
import struct
import time

import numpy as np


# ------------------------------------------------------------------------------------------------ host info / RAPL
def cpu_info():
    model, mhz = platform.processor() or platform.machine(), None
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name") and model in ("", platform.machine()):
                model = line.split(":", 1)[1].strip()
            if line.lower().startswith("cpu mhz") and mhz is None:
                mhz = float(line.split(":", 1)[1])
    except Exception:                                                                  # noqa: BLE001
        pass
    return dict(model=model, mhz=mhz or 2000.0, ghz=(mhz or 2000.0) / 1000.0, cores=os.cpu_count(), python=platform.python_version(),
                machine=platform.machine(), system=platform.platform())


def rapl_domains():
    out = []
    for p in sorted(glob.glob("/sys/class/powercap/intel-rapl*/energy_uj")):
        try:
            with open(p) as f:
                float(f.read())
            nm = open(os.path.join(os.path.dirname(p), "name")).read().strip()
            out.append((nm, p))
        except Exception:                                                              # noqa: BLE001
            continue
    return out


def _rapl_read(doms):
    tot = 0.0
    for nm, p in doms:
        if nm.startswith("package"):
            try:
                tot += float(open(p).read())
            except Exception:                                                          # noqa: BLE001
                return None
    return tot * 1e-6


class Meter:
    """time_per_op(fn, n) -> (seconds/op, joules/op or None)."""

    def __init__(self, p_inc_W=5.0):
        self.doms = rapl_domains()
        self.p_inc_W = p_inc_W
        self.rapl = len(self.doms) > 0
        self.idle_W = None
        if self.rapl:
            e0 = _rapl_read(self.doms)
            time.sleep(0.5)
            e1 = _rapl_read(self.doms)
            self.idle_W = (e1 - e0) / 0.5 if e0 is not None and e1 is not None else None

    def per_op(self, fn, n, repeats=5, warm=3):
        for _ in range(warm):
            fn()
        best, best_j = np.inf, None
        for _ in range(repeats):
            e0 = _rapl_read(self.doms) if self.rapl else None
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            dt = time.perf_counter() - t0
            e1 = _rapl_read(self.doms) if self.rapl else None
            if dt < best:
                best = dt
                if e0 is not None and e1 is not None and self.idle_W is not None:
                    best_j = max((e1 - e0) - self.idle_W * dt, 0.0) / n
        t = best / n
        if best_j is None:
            return t, t * self.p_inc_W, "assumed: cpu time x p_inc_W"
        return t, best_j, "measured: RAPL package energy minus idle baseline"


# ------------------------------------------------------------------------------------------------ individual benchmarks
def bench_crypto(meter, sizes=(64, 256, 1024, 4096, 16384), n_scale=1.0):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
    rows, fits = [], {}
    ciphers = dict(aes128gcm=lambda: AESGCM(os.urandom(16)), aes256gcm=lambda: AESGCM(os.urandom(32)), chacha20poly1305=lambda: ChaCha20Poly1305(os.urandom(32)))
    for name, mk in ciphers.items():
        c = mk()
        nonce = os.urandom(12)
        xs, ts = [], []
        for sz in sizes:
            data = os.urandom(sz)
            n = max(200, int(2_000_000 / max(sz, 64) * n_scale))
            t, j, js = meter.per_op(lambda: c.encrypt(nonce, data, None), n)
            rows.append(dict(op=f"{name} encrypt {sz} B", name=name, size=sz, time_s=t, energy_J=j, j_source=js))
            xs.append(sz)
            ts.append(t)
        b, a = np.polyfit(xs, ts, 1)                                 # t = a + b * size
        fits[name] = dict(ns_per_byte=float(b * 1e9), ns_fixed=float(max(a, 0) * 1e9))
    return rows, fits


def bench_handshake(meter, n_scale=1.0):
    from cryptography.hazmat.primitives.asymmetric import ec, x25519
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    import hashlib
    rows = {}
    a, b = x25519.X25519PrivateKey.generate(), x25519.X25519PrivateKey.generate()
    bp = b.public_key()
    t_x, j_x, js = meter.per_op(lambda: a.exchange(bp), int(300 * n_scale) + 20)
    t_gen, _, _ = meter.per_op(lambda: x25519.X25519PrivateKey.generate(), int(300 * n_scale) + 20)
    secret = a.exchange(bp)
    t_k, j_k, _ = meter.per_op(lambda: HKDF(hashes.SHA256(), 32, None, b"p2").derive(secret), int(300 * n_scale) + 20)
    key = ec.generate_private_key(ec.SECP256R1())
    msg = os.urandom(64)
    sig = key.sign(msg, ec.ECDSA(hashes.SHA256()))
    pub = key.public_key()
    t_s, j_s, _ = meter.per_op(lambda: key.sign(msg, ec.ECDSA(hashes.SHA256())), int(200 * n_scale) + 20)
    t_v, j_v, _ = meter.per_op(lambda: pub.verify(sig, msg, ec.ECDSA(hashes.SHA256())), int(200 * n_scale) + 20)
    salt = os.urandom(16)
    t_p, j_p, _ = meter.per_op(lambda: hashlib.pbkdf2_hmac("sha256", b"password", salt, 10_000), int(20 * n_scale) + 3, repeats=3)
    rows["x25519_exchange_s"], rows["x25519_keygen_s"], rows["hkdf_s"] = t_x, t_gen, t_k
    rows["ecdsa_sign_s"], rows["ecdsa_verify_s"], rows["pbkdf2_10k_s"] = t_s, t_v, t_p
    # server side of one TLS-1.3-like full handshake: keygen + exchange + HKDF x2 + sign (certificate) -- verify is the client's job
    rows["server_handshake_s"] = t_gen + t_x + 2 * t_k + t_s
    rows["login_check_s"] = t_p
    return rows


def bench_detectors(meter, ml=None):
    out_w, out_f = {}, {}
    rng = np.random.default_rng(0)
    v = np.abs(rng.normal(1, 0.2, 9))
    if ml and "rule" in ml:
        t, _, _ = meter.per_op(lambda: ml["rule"].predict(v), 4000)
        out_w["rule"] = t
        X = np.abs(rng.normal(1, 0.3, (5000, 9)))
        t, _, _ = meter.per_op(lambda: ml["rule"].predict_batch(X), 100)
        out_f["rule"] = t / len(X)
    if ml and "xgb" in ml:
        t, _, _ = meter.per_op(lambda: ml["xgb"].predict(v), 300)
        out_w["xgb"] = t
        X = np.abs(rng.normal(1, 0.3, (20000, 9))).astype(np.float32)
        b = ml["xgb"].booster
        t, _, _ = meter.per_op(lambda: b.inplace_predict(X), 5, repeats=3)
        out_f["xgb"] = t / len(X)
    return out_w, out_f


def bench_openflow(meter):
    # ofp_flow_mod (OF 1.3): header 8 + cookie 8 + cookie_mask 8 + table 1 + cmd 1 + idle 2 + hard 2 + prio 2 + buffer 4 + out_port 4 + out_group 4 + flags 2 + pad 2
    # + match (OXM: in_port, eth_type, ipv4_src, ipv4_dst, tcp_dst) + one apply-actions instruction with one output action
    def pack():
        hdr = struct.pack("!BBHI", 4, 14, 56, 1)
        body = struct.pack("!QQBBHHHIIIHH", 0, 0, 0, 0, 10, 0, 100, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0)
        match = struct.pack("!HH", 1, 4 + 8 + 8 + 8 + 8 + 6) + struct.pack("!IBBI", 0x80000004, 0, 0, 3) + struct.pack("!IBBH", 0x80000a02, 0, 0, 0x0800)
        match += struct.pack("!IBBI", 0x80001804, 0, 0, 0x0A000001) + struct.pack("!IBBI", 0x80001a04, 0, 0, 0x0A000002) + struct.pack("!IBBH", 0x80001c02, 0, 0, 1883)
        ins = struct.pack("!HHI", 4, 24, 0) + struct.pack("!HHIHI", 0, 16, 2, 0xFFFF, 0)
        return hdr + body + match + ins
    t, j, js = meter.per_op(pack, 20000)
    return dict(pack_flow_mod_s=t, size_bytes=len(pack()))


# ------------------------------------------------------------------------------------------------ driver + conversions
def run_all(ml=None, p_inc_W=5.0, quick=False, log=print):
    ns = 0.15 if quick else 1.0
    meter = Meter(p_inc_W)
    info = cpu_info()
    info.update(rapl=meter.rapl, rapl_idle_W=meter.idle_W, p_inc_W=p_inc_W)
    log(f"[bench] host: {info['model']}  {info['ghz']:.2f} GHz  cores={info['cores']}  RAPL={'yes' if meter.rapl else 'no (energy = cpu time x p_inc_W, ASSUMED)'}")
    crypto_rows, crypto_fit = bench_crypto(meter, n_scale=ns)
    hs = bench_handshake(meter, n_scale=ns)
    det_w, det_f = bench_detectors(meter, ml)
    of = bench_openflow(meter)
    res = dict(host=info, crypto_fit=crypto_fit, handshake=hs, det_window_s=det_w, det_flow_s=det_f, openflow=of, crypto_rows=crypto_rows,
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    for k, v in crypto_fit.items():
        log(f"[bench] {k:18s} {v['ns_per_byte']:.3f} ns/byte  (+{v['ns_fixed']:.0f} ns fixed)  = {v['ns_per_byte'] * info['ghz']:.2f} cycles/byte at {info['ghz']:.2f} GHz")
    log(f"[bench] server handshake {hs['server_handshake_s'] * 1e6:.0f} us   login check (PBKDF2-10k) {hs['login_check_s'] * 1e3:.2f} ms   flow_mod pack {of['pack_flow_mod_s'] * 1e6:.1f} us")
    if det_w:
        log(f"[bench] detector per window: " + ", ".join(f"{k}={v * 1e6:.1f} us" for k, v in det_w.items()) + "   per flow: " + ", ".join(f"{k}={v * 1e6:.2f} us" for k, v in det_f.items()))
    return res


def crypto_presets(b, arch_penalty=2.0):
    """Host measurements -> cycles per byte / cycles per new flow for the simulator. arch_penalty = (cycles on the fog node) / (cycles on this host): ASSUMED."""
    ghz = b["host"]["ghz"]
    hs_cycles = b["handshake"]["server_handshake_s"] * ghz * 1e9 * arch_penalty
    f = b["crypto_fit"]
    pre = {"none": dict(cpb=0.0, hs=0.0)}
    for name, key in (("aes128gcm", "aes128gcm"), ("aes256gcm", "aes256gcm"), ("chacha20poly1305", "chacha20poly1305")):
        pre[name] = dict(cpb=f[key]["ns_per_byte"] * ghz * arch_penalty, hs=hs_cycles)
    return pre


def auth_cycles(b, arch_penalty=2.0):
    return b["handshake"]["login_check_s"] * b["host"]["ghz"] * 1e9 * arch_penalty


def save(res, path):
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)
