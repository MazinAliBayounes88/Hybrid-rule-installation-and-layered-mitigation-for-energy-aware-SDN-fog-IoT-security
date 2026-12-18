"""
p2_data2.py -- real-data layer of the Paper-2 notebook (v2).

  fetch -> harmonise (per file, streamed, resumable) -> per-family statistics -> flow-level detector study (within / cross-dataset /
  leave-one-family-out) -> measured TPR/FPR table for the emulated detector (E10) -> calibration of the simulator's benign and attack generators
  -> ant/bee wrapper feature selection under an OpenFlow-observability constraint (own baseline design, NOT HABCO: the paper's HABCO is p2_habco.py / E14)
  -> Azure Functions trace -> workload profiles (E12)

HONESTY NOTES
  * The column schemas of the real files could not be inspected from the build sandbox. Columns are matched fuzzily (normalised-name candidate lists) and
    every file gets a mapping report. A file that cannot be mapped is skipped and reported, never guessed.
  * The family normaliser works on the dataset's own label strings (regex rules, listed below); unknown labels become family "other" and are counted.
  * Harmonised features are only what an OpenFlow switch can export without payload inspection: duration, packets, bytes, pps, mean packet size.
  * Everything is tested here on synthetic files with the same column names the real files are documented to have; real files are untested.
"""
import copy
import gc
import io
import json
import os
import re
import tarfile
import time
import zipfile

import numpy as np
import pandas as pd

import p2_fetch as F
from p2_ckpt import df_save, df_load, df_exists, json_save, json_load

FAMILIES = ("benign", "ddos", "dos", "scan", "bruteforce", "web", "botnet", "spoofing", "other")
THREAT_OF = dict(ddos="dos", dos="dos", botnet="dos", spoofing="spoofing", scan="unauthorized", bruteforce="unauthorized", web="unauthorized",
                 other="unauthorized", benign="benign")
HARM = ["duration", "pkts", "bytes", "pps", "pkt_size"]
OPENFLOW_OBSERVABLE_TOKENS = ("duration", "packet", "pkt", "byte", "length_total", "tot_", "rate", "pps", "flow_bytes", "flow_packets")

# ------------------------------------------------------------------------------------------------ label -> family
_FAM_RULES = [
    ("benign", r"^(benign|benign_traffic|benigntraffic|normal|normal_traffic|background|legit\w*|0|false|no_attack|none|nan|clean)$"),
    ("spoofing", r"spoof|mitm|man_in_the_middle|arp_poison|impersonat|arp_cache"),
    ("bruteforce", r"brute|patator|sparta|(^|_)bfa($|_)|password|dictionary|credential|(^|_)login"),
    ("scan", r"scan|probe|recon|sweep|fingerprint|discover|nmap|enumerat|sniff"),
    ("ddos", r"ddos|distributed"),
    ("botnet", r"botnet|(^|_)bot($|_)|mirai|ares|gafgyt|zeus|(^|_)c2($|_)|greeth|greip|udpplain"),
    ("dos", r"(^|_)dos|slowloris|slowhttp|hulk|goldeneye|flood|slowread|rudy"),
    ("web", r"web|sql|xss|inject|upload|csrf|hijack|(^|_)lfi|(^|_)rfi"),
]
_FAM_RE = [(f, re.compile(r, re.I)) for f, r in _FAM_RULES]


def norm(s):
    return re.sub(r"[^0-9a-z]+", "_", str(s).strip().lower()).strip("_")


def to_family(label):
    s = norm(label)
    for fam, rx in _FAM_RE:
        if rx.search(s):
            return fam
    return "other"


def family_from_name(fname):
    """File-name fallback (e.g. 'Normal_data.csv', 'scan_sU.csv', 'mqtt_bruteforce.csv'). None when the name says nothing."""
    s = norm(os.path.splitext(fname)[0])
    if re.search(r"normal|benign|legit|background", s):
        return "benign"
    for fam, rx in _FAM_RE[1:]:
        if rx.search(s):
            return fam
    return None


# ------------------------------------------------------------------------------------------------ column candidates (normalised names)
CAND = dict(
    duration=["flow_duration", "duration", "dur", "flow_dur", "bi_flow_duration", "bidirectional_duration_ms"],
    fwd_pkts=["total_fwd_packets", "total_fwd_packet", "tot_fwd_pkts", "fwd_pkts", "fwd_packets", "num_fwd_pkts", "src2dst_packets", "src_pkts", "bidirectional_packets"],
    bwd_pkts=["total_backward_packets", "total_bwd_packets", "total_bwd_packet", "tot_bwd_pkts", "bwd_pkts", "bwd_packets", "dst2src_packets", "dst_pkts"],
    pkts=["number", "num_pkts", "pkts", "packets", "total_packets", "tot_pkts", "packet_count", "pkt_count", "bi_flow_pkts"],
    fwd_bytes=["total_length_of_fwd_packets", "total_length_of_fwd_packet", "totlen_fwd_pkts", "fwd_bytes", "src2dst_bytes", "src_ip_bytes", "src_bytes"],
    bwd_bytes=["total_length_of_bwd_packets", "total_length_of_bwd_packet", "totlen_bwd_pkts", "bwd_bytes", "dst2src_bytes", "dst_ip_bytes", "dst_bytes"],
    bytes=["tot_sum", "num_bytes", "bytes", "total_bytes", "byte_count", "bidirectional_bytes"],
    pps=["flow_packets_s", "flow_packets_sec", "flow_pkts_s", "rate", "pps", "packets_s", "pkts_s"],
    pkt_size=["average_packet_size", "avg_packet_size", "avg", "mean_pkt_size", "pkt_size_mean", "packet_length_mean", "mean_pkt_len", "pkt_len_mean"],
    label=["label", "attack_type", "attack_cat", "type", "attack", "class", "traffic_type", "attack_label", "is_attack", "target"],
    dport=["destination_port", "dst_port", "dport", "dstport", "tcp_dstport", "dest_port"],
    src=["src_ip", "source_ip", "ip_src", "ip_src_host", "srcip", "src_addr", "source", "src"],
    proto=["protocol", "proto", "protocol_type"],
    http=["http"],
)
PACKET_MARKERS = ("frame_time", "tcp_len", "mqtt_msgtype", "ip_src_host")

# ------------------------------------------------------------------------------------------------ run modes
MODE_CAPS = {
    "TEST":   dict(tag="test",   cap_family_file=3_000,   cap_wide=500,   max_files=3,  chunk=50_000,  max_rows_file=100_000, ds_family_cap=20_000, wide_ds_cap=1_500),
    "QUICK":  dict(tag="sample", cap_family_file=20_000,  cap_wide=3_000, max_files=6,  chunk=200_000, max_rows_file=1_500_000, ds_family_cap=60_000, wide_ds_cap=4_000),
    "FULL":   dict(tag="full",   cap_family_file=250_000, cap_wide=8_000, max_files=60, chunk=300_000, max_rows_file=20_000_000, ds_family_cap=300_000, wide_ds_cap=8_000),
}


def cap_per_family(df, cap, seed=0, col="family"):
    """At most `cap` rows per family (uniform), independent of the pandas groupby.apply behaviour change."""
    parts = [g.sample(min(len(g), cap), random_state=seed) if len(g) > cap else g for _, g in df.groupby(col, sort=False)]
    return pd.concat(parts, ignore_index=True) if parts else df


def _pick(ncols, cands):
    for c in cands:
        if c in ncols:
            return ncols[c]
    return None


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col is not None else None


def _is_text(series):
    """True for text columns under every pandas version (object in pandas 2, the new `str` dtype in pandas 3, category, string)."""
    return not (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series))


def _choose_label_col(ncols, df):
    found = [ncols[c] for c in CAND["label"] if c in ncols]
    if not found:
        return None
    for c in found:                                          # prefer a textual label over a 0/1 one
        if _is_text(df[c]):
            return c
    return found[0]


def _hash_ip(s):
    return pd.util.hash_array(s.astype(str).to_numpy()).astype(np.int64)


# ------------------------------------------------------------------------------------------------ one chunk
def harmonise_chunk(df, hint, state):
    """df: raw chunk. state: dict reused across chunks of one file (column mapping, unit). Returns (flows DataFrame|None, wide DataFrame|None)."""
    if "map" not in state:
        ncols = {norm(c): c for c in df.columns}
        m = {k: _pick(ncols, v) for k, v in CAND.items()}
        m["label"] = _choose_label_col(ncols, df)
        state["map"] = m
        state["ncols"] = ncols
        state["packet"] = any(p in ncols for p in PACKET_MARKERS) and m["duration"] is None
        state["columns"] = [str(c) for c in df.columns][:100]
    m, ncols = state["map"], state["ncols"]
    if state["packet"]:
        return None, None
    dur = _num(df, m["duration"])
    if dur is None:
        state["skip"] = "no duration column"
        return None, None
    if "unit" not in state:
        u = hint.get("dur_unit", "auto")
        if u == "auto":
            p99 = float(np.nanpercentile(dur.dropna().to_numpy(), 99)) if dur.notna().any() else 0.0
            u = "us" if p99 > 36_000 else "s"
        state["unit"] = u
    if state["unit"] == "us":
        dur = dur / 1e6
    elif state["unit"] == "ms":
        dur = dur / 1e3
    if m["pkts"] is not None:
        pk = _num(df, m["pkts"])
    elif m["fwd_pkts"] is not None:
        pk = _num(df, m["fwd_pkts"]) + (_num(df, m["bwd_pkts"]) if m["bwd_pkts"] is not None and m["bwd_pkts"] != m["fwd_pkts"] else 0)
    else:
        state["skip"] = "no packet-count column"
        return None, None
    if m["bytes"] is not None:
        by = _num(df, m["bytes"])
    elif m["fwd_bytes"] is not None:
        by = _num(df, m["fwd_bytes"]) + (_num(df, m["bwd_bytes"]) if m["bwd_bytes"] is not None else 0)
    elif m["pkt_size"] is not None:
        by = _num(df, m["pkt_size"]) * pk
    else:
        state["skip"] = "no byte-count / packet-size column"
        return None, None
    with np.errstate(divide="ignore", invalid="ignore"):
        pps = _num(df, m["pps"]) if m["pps"] is not None else pk / dur.replace(0, np.nan)
        psz = _num(df, m["pkt_size"]) if m["pkt_size"] is not None else by / pk.replace(0, np.nan)
    # label -> family
    fam_file = hint.get("file_family")
    if m["label"] is not None:
        raw = df[m["label"]]
        if not _is_text(raw):
            fam = pd.Series(np.where(pd.to_numeric(raw, errors="coerce").fillna(0).to_numpy() != 0, "other", "benign"), index=df.index)
            raw_s = raw.astype(str)
        else:
            raw_s = raw.astype(str)
            uniq = raw_s.unique()
            mp = {u: to_family(u) for u in uniq}
            fam = raw_s.map(mp)
        if fam_file not in (None, "benign"):                  # generic "attack" rows in a file whose name says which attack it is
            fam = fam.where(fam != "other", fam_file)
    elif fam_file is not None:
        fam = pd.Series(fam_file, index=df.index)
        raw_s = pd.Series(fam_file, index=df.index)
    else:
        state["skip"] = "no label column and the file name says nothing"
        return None, None
    h = pd.DataFrame(dict(duration=dur.to_numpy(float), pkts=pk.to_numpy(float), bytes=by.to_numpy(float), pps=pps.to_numpy(float),
                          pkt_size=psz.to_numpy(float), family=fam.to_numpy(), raw_label=raw_s.to_numpy()))
    if m["dport"] is not None:
        h["dport"] = _num(df, m["dport"]).to_numpy(float)
    if m["src"] is not None:
        h["src"] = _hash_ip(df[m["src"]])
    if m["proto"] is not None:
        h["proto"] = _num(df, m["proto"]).to_numpy(float)
    if m["http"] is not None:
        h["http"] = _num(df, m["http"]).to_numpy(float)
    ok = np.isfinite(h[HARM].to_numpy(float)).all(axis=1) & (h.pkts.to_numpy() > 0) & (h.duration.to_numpy() >= 0)
    keep = np.flatnonzero(ok)
    h = h.iloc[keep].reset_index(drop=True)
    w = None
    num = df.iloc[keep].select_dtypes(include=[np.number])
    if num.shape[1] >= 8:                                     # wide numeric table (for the feature-selection study)
        w = num.astype(np.float32).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
        w.columns = [norm(c) for c in w.columns]
        w = w.loc[:, ~w.columns.duplicated()]
        w["family"] = h["family"].to_numpy()
    return h, w


class _Reservoir:
    """Uniform per-family sample without replacement over a stream of chunks (random-key trimming)."""

    def __init__(self, cap, rng):
        self.cap, self.rng, self.parts, self.size = cap, rng, {}, {}

    def add(self, df, famcol="family"):
        if df is None or len(df) == 0:
            return
        df = df.copy()
        df["_u"] = self.rng.random(len(df))
        for f, g in df.groupby(famcol, sort=False):
            self.parts.setdefault(f, []).append(g)
            self.size[f] = self.size.get(f, 0) + len(g)
            if self.size[f] > 3 * self.cap:
                self._trim(f)

    def _trim(self, f):
        g = pd.concat(self.parts[f], ignore_index=True)
        if len(g) > self.cap:
            g = g.nsmallest(self.cap, "_u")
        self.parts[f] = [g]
        self.size[f] = len(g)

    def result(self):
        out = []
        for f in list(self.parts):
            self._trim(f)
            out.append(self.parts[f][0])
        if not out:
            return None
        return pd.concat(out, ignore_index=True).drop(columns="_u")


# ------------------------------------------------------------------------------------------------ one file
def _read_chunks(path, chunksize):
    """Chunked reader for .csv / .csv.gz (pandas) and .parquet (pyarrow record batches)."""
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=chunksize):
            yield b.to_pandas()
        return
    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False, encoding_errors="replace", on_bad_lines="skip")


def harmonise_file(path, ds, hint, caps, out_flow, out_wide, out_meta, seed=0, log=print):
    """Stream one CSV, write `<out_flow>.parquet|csv.gz`, `<out_wide>...`, `<out_meta>.json`. Returns meta dict (also written)."""
    rng = np.random.default_rng(seed)
    hint = dict(hint)
    hint["file_family"] = family_from_name(os.path.basename(path))
    state = {}
    res_f, res_w = _Reservoir(caps["cap_family_file"], rng), _Reservoir(caps["cap_wide"], rng)
    counts, srcs, rows_read, t0 = {}, {}, 0, time.time()
    pk_stats = {}
    for ch in _read_chunks(path, caps["chunk"]):
        rows_read += len(ch)
        h, w = harmonise_chunk(ch, hint, state)
        if state.get("packet"):
            _packet_chunk(ch, state, pk_stats)
        elif h is not None:
            for f, n in h.family.value_counts().items():
                counts[f] = counts.get(f, 0) + int(n)
            if "src" in h.columns:
                for f, g in h.groupby("family", sort=False):
                    s = srcs.setdefault(f, set())
                    if len(s) < 2_000_000:
                        s.update(g["src"].unique().tolist())
            res_f.add(h)
            if w is not None:
                res_w.add(w)
        if "skip" in state or rows_read >= caps["max_rows_file"]:
            break
    meta = dict(dataset=ds, file=os.path.basename(path), rows_read=int(rows_read), seconds=round(time.time() - t0, 1), columns=state.get("columns", []),
                mapping={k: v for k, v in state.get("map", {}).items() if v is not None}, unit=state.get("unit"), label_hint=hint["file_family"])
    if state.get("packet"):
        meta.update(kind="packet", packet_stats=_packet_finish(pk_stats))
        json_save(meta, out_meta + ".json")
        return meta
    if "skip" in state or not counts:
        meta.update(kind="skipped", reason=state.get("skip", "no usable rows"))
        json_save(meta, out_meta + ".json")
        return meta
    flows = res_f.result()
    df_save(flows, out_flow)
    wide = res_w.result()
    if wide is not None and len(wide) > 0:
        df_save(wide, out_wide)
    meta.update(kind="flow", family_counts=counts, family_unique_src={f: len(s) for f, s in srcs.items()},
                family_kept={f: int(n) for f, n in flows.family.value_counts().items()}, n_kept=int(len(flows)))
    json_save(meta, out_meta + ".json")
    del flows, wide
    gc.collect()
    return meta


def _packet_chunk(ch, state, st):
    ncols = state["ncols"]
    lab_a = next((ncols[c] for c in ("attack_type", "attack_label", "label") if c in ncols), None)
    if lab_a is None or "tcp_len" not in ncols:
        return
    raw = ch[lab_a]
    fam = raw.map({u: to_family(u) for u in raw.astype(str).unique()}) if _is_text(raw) else \
        pd.Series(np.where(pd.to_numeric(raw, errors="coerce").fillna(0) != 0, "other", "benign"), index=ch.index)
    tl = pd.to_numeric(ch[ncols["tcp_len"]], errors="coerce")
    mq = ch[ncols["mqtt_msgtype"]].notna() if "mqtt_msgtype" in ncols else pd.Series(False, index=ch.index)
    ht = next((ch[ncols[c]].notna() for c in ("http_request_method", "http_request_full_uri") if c in ncols), pd.Series(False, index=ch.index))
    for f in fam.unique():
        s = (fam == f).to_numpy()
        d = st.setdefault(f, dict(n=0, sum=0.0, sample=[], mq=0, ht=0, mq_len=[], ht_len=[]))
        d["n"] += int(s.sum())
        d["sum"] += float(tl[s].sum(skipna=True))
        d["mq"] += int((mq & s).sum())
        d["ht"] += int((ht & s).sum())
        if len(d["sample"]) < 20_000:
            d["sample"].extend(tl[s].dropna().iloc[:5_000].tolist())
        if f == "benign":
            if len(d["mq_len"]) < 20_000:
                d["mq_len"].extend(tl[s & mq.to_numpy()].dropna().iloc[:5_000].tolist())
            if len(d["ht_len"]) < 20_000:
                d["ht_len"].extend(tl[s & ht.to_numpy()].dropna().iloc[:5_000].tolist())


def _packet_finish(st):
    out = {}
    for f, d in st.items():
        smp = np.asarray(d["sample"], float)
        out[f] = dict(n=d["n"], tcp_len_mean=d["sum"] / max(d["n"], 1), tcp_len_median=float(np.median(smp)) if len(smp) else None,
                      mqtt_share=d["mq"] / max(d["n"], 1), http_share=d["ht"] / max(d["n"], 1),
                      mqtt_payload_median=float(np.median(d["mq_len"])) if len(d["mq_len"]) > 50 else None,
                      http_payload_median=float(np.median(d["ht_len"])) if len(d["ht_len"]) > 50 else None)
    return out


# ------------------------------------------------------------------------------------------------ paths
def paths(root, mode):
    tag = MODE_CAPS[mode]["tag"]
    P = dict(root=root, code=os.path.join(root, "code"), manual=os.path.join(root, "raw_manual"), data=os.path.join(root, "data"),
             harm=os.path.join(root, "data", "harm", tag), wide=os.path.join(root, "data", "wide", tag), meta=os.path.join(root, "data", "meta", tag),
             azure=os.path.join(root, "data", "azure"), res=os.path.join(root, "results", MODE_CAPS[mode]["tag"]), fig=os.path.join(root, "figures"),
             raw="/content/raw" if os.path.isdir("/content") else os.path.join(root, "_raw_tmp"), tag=tag)
    for k in ("manual", "harm", "wide", "meta", "azure", "res", "fig", "raw"):
        os.makedirs(P[k], exist_ok=True)
    return P


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


# ------------------------------------------------------------------------------------------------ fetch + ingest one dataset
def _list_remote(ds, cfg, P, caps, led, rng):
    """HTTP-crawl tier (original publisher's server). Returns list of dict(name, kind, url) plus a status string."""
    items, status = [], "ok"
    if cfg.get("base_urls"):
        for b in cfg["base_urls"]:
            try:
                found = F.crawl(b, cfg["want"], cfg.get("avoid", ()), depth=cfg.get("depth", 3), log=led.log)
            except Exception as e:                                                   # noqa: BLE001
                led.log(f"[crawl] {b}: {type(e).__name__}: {str(e)[:100]}")
                found = []
            if found:
                items = [dict(name=n, kind="http", url=u) for u, n in found]
                break
        if not items:
            status = "crawl_found_nothing"
    else:
        status = "no_http_source"
    return items, status


def _process_csv(ds, local, led, P, caps, hint, delete_after, seed, stem=None):
    """Harmonise one CSV. Returns the meta dict (kind in flow|packet|skipped) or None when it crashed (retried next run).
    `stem` (optional) is the unique ledger / output name; default = the file name without extension."""
    stem = _safe(stem or os.path.splitext(os.path.basename(local))[0])
    key = f"harm/{P['tag']}/{ds}/{stem}"
    out_f = os.path.join(P["harm"], ds, stem)
    out_w = os.path.join(P["wide"], ds, stem)
    out_m = os.path.join(P["meta"], ds, stem)
    for d in (out_f, out_w, out_m):
        os.makedirs(os.path.dirname(d), exist_ok=True)
    try:
        meta = harmonise_file(local, ds, hint, caps, out_f, out_w, out_m, seed=seed, log=led.log)
    except Exception as e:                                                           # noqa: BLE001
        led.mark(key, ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
        led.log(f"[data] {ds}/{stem}: FAILED {type(e).__name__}: {str(e)[:150]}")
        return None
    led.mark(key, ok=True, kind=meta.get("kind"), note=meta.get("reason", ""), rows=meta.get("rows_read"), kept=meta.get("n_kept"))
    led.log(f"[data] {ds}/{stem}: {meta.get('kind')} rows_read={meta.get('rows_read')} kept={meta.get('n_kept')} {meta.get('reason', '')}")
    if delete_after:
        try:
            os.remove(local)
        except OSError:
            pass
    return meta


def _stem(name):
    s = os.path.splitext(os.path.basename(name))[0]
    return s[:-4] if s.endswith(".csv") else s


def _ingest_kagglehub(ds, slug, led, P, caps, hint, seed, keep_raw, seen, count, key_of, notes):
    """Tier 2: `path = kagglehub.dataset_download(slug)`; harmonise the chosen table files one by one. Returns True when the bundle is fully processed.
    Resume: a finished bundle is stored in the ledger (`kh/<tag>/<ds>`) with the list of member files; the (large) download is then not repeated."""
    bkey = f"kh/{P['tag']}/{ds}"
    be = led.get(bkey)
    if be and be.get("ok"):
        for st in be.get("members", []):
            count(led.get(key_of(st)))
        led.log(f"[data] {ds}: kagglehub bundle already harmonised ({len(be.get('members', []))} files) -- skip")
        return True
    try:
        root = F.kagglehub_download(slug, log=led.log)
    except Exception as e:                                                           # noqa: BLE001
        msg = f"{type(e).__name__}: {str(e)[:160]}"
        notes.append(f"kagglehub_failed:{msg}")
        led.log(f"[data] {ds}: kagglehub download of '{slug}' FAILED ({msg}). Fallbacks: files in raw_manual/{ds}/, then the publisher's server.")
        return False
    F.unpack_tree(root, log=led.log)
    files = [f for f in F.table_files(root, exts=(".csv", ".csv.gz", ".parquet"))]
    if not files:
        listing = [os.path.relpath(os.path.join(r, f), root) for r, _, fs in os.walk(root) for f in fs][:25]
        notes.append("kagglehub_bundle_has_no_table_files")
        led.log(f"[data] {ds}: the bundle {root} contains no .csv/.csv.gz/.parquet. First files: {listing}")
        return False
    chosen = F.select_files(ds, files, caps["max_files"])
    led.log(f"[data] {ds}: bundle has {len(files)} table file(s); harmonising {len(chosen)}: " + ", ".join(os.path.basename(f) for f in chosen[:8]) + (" ..." if len(chosen) > 8 else ""))
    members, all_done = [], True
    for f in chosen:
        st = _safe(os.path.splitext(os.path.relpath(f, root))[0].replace(os.sep, "__"))
        st = st[:-4] if st.endswith(".csv") else st
        members.append(st)
        if seen(st):
            count(led.get(key_of(st)))
            continue
        meta = _process_csv(ds, f, led, P, caps, hint, delete_after=False, seed=seed, stem=st)
        if meta:
            count(meta)
        else:
            all_done = False
    if all_done:
        led.mark(bkey, ok=True, members=members, slug=slug, n_table_files=len(files))
        if not keep_raw:
            F.remove_bundle(root, log=led.log)
    return all_done


def ingest(ds, led, P, mode, keep_raw=False, seed=0, auto=True):
    """Fetch the dataset (manual folder -> kagglehub -> publisher's server), harmonise file by file, return a status dict.
    Resumes at file granularity: a file whose ledger key is done is neither downloaded nor read again; a finished kagglehub bundle is not downloaded again.
    auto=False: use only the manual drop folder (no network). The slug can be overridden with P['kh_slugs'][ds] ("" switches the kagglehub tier off for that dataset)."""
    cfg, caps = F.REGISTRY[ds], MODE_CAPS[mode]
    hint = dict(dur_unit={"insdn": "us", "cicids2017": "us"}.get(ds, "auto"))
    rng = np.random.default_rng(seed)
    key_of = lambda stem: f"harm/{P['tag']}/{ds}/{_safe(stem)}"                       # noqa: E731
    good = {"flow", "packet"}
    n_ok, notes = 0, []

    def seen(stem):
        # a file that was SKIPPED (columns not understood) is not "done": after a mapping fix the next run must read it again (it is cheap: one chunk)
        e = led.get(key_of(stem))
        return bool(e and e.get("ok") and e.get("kind") in good)

    def count(meta_or_kind):
        nonlocal n_ok
        k = meta_or_kind.get("kind") if isinstance(meta_or_kind, dict) else meta_or_kind
        if k in good:
            n_ok += 1

    # tier 1) the manual folder always counts (it is also the fallback when an automatic source fails)
    mdir = os.path.join(P["manual"], ds)
    os.makedirs(mdir, exist_ok=True)
    F.unpack_all(mdir, log=led.log)
    mfiles = F.table_files(mdir)
    for f in mfiles:
        st = _stem(f)
        if seen(st):
            count(led.get(key_of(st)))
            continue
        meta = _process_csv(ds, f, led, P, caps, hint, delete_after=False, seed=seed)
        if meta:
            count(meta)
    if not auto:
        if not mfiles:
            notes.append("auto_fetch_disabled_and_no_manual_files")
        return dict(dataset=ds, files_ok=n_ok, status="ok" if n_ok > 0 else (";".join(notes) or "no_files"))

    # tier 2) kagglehub bundle (only when the manual folder gave nothing usable)
    slugs = P.get("kh_slugs") or {}
    slug = slugs[ds] if ds in slugs else cfg.get("kagglehub")       # an explicit "" in P['kh_slugs'] switches the tier off for that dataset
    if n_ok == 0 and slug:
        _ingest_kagglehub(ds, slug, led, P, caps, hint, seed, keep_raw, seen, count, key_of, notes)
    elif n_ok == 0 and not slug:
        notes.append("no_kagglehub_slug")

    # tier 3) the publisher's server (HTTP crawl) -- only when nothing could be read so far
    if n_ok == 0 and cfg.get("base_urls"):
        items, status = _list_remote(ds, cfg, P, caps, led, rng)
        notes.append(status)
        csvs = [i for i in items if i["name"].lower().endswith((".csv", ".csv.gz"))]
        zips = [i for i in items if i["name"].lower().endswith(".zip")]
        if len(csvs) > caps["max_files"] and not zips:
            keep = sorted(rng.permutation(len(csvs))[:caps["max_files"]])          # fixed seed -> the same files after a restart
            csvs = [csvs[i] for i in keep]
        rawd = os.path.join(P["raw"], ds)
        os.makedirs(rawd, exist_ok=True)
        for it in csvs:
            st = _stem(it["name"])
            if seen(st):
                count(led.get(key_of(st)))
                continue
            try:
                local = os.path.join(rawd, os.path.basename(it["name"]))
                F.http_get(it["url"], local, log=led.log)
            except Exception as e:                                                   # noqa: BLE001
                led.log(f"[data] {ds}: download of {it['name']} failed: {type(e).__name__}: {str(e)[:120]}")
                notes.append(f"download_failed:{it['name']}")
                continue
            meta = _process_csv(ds, local, led, P, caps, hint, delete_after=not keep_raw, seed=seed)
            if meta:
                count(meta)
        for it in zips[:2]:
            zkey = f"zip/{P['tag']}/{ds}/{_safe(it['name'])}"
            ze = led.get(zkey)
            if ze and ze.get("ok"):                                                   # whole archive already harmonised: do not download it again
                for st in ze.get("members", []):
                    count(led.get(key_of(st)))
                continue
            local = os.path.join(rawd, os.path.basename(it["name"]))
            try:
                if not (os.path.exists(local) and zipfile.is_zipfile(local)):
                    F.http_get(it["url"], local, log=led.log)
            except Exception as e:                                                   # noqa: BLE001
                notes.append(f"download_failed:{it['name']}")
                led.log(f"[data] {ds}: download of {it['name']} failed: {type(e).__name__}: {str(e)[:120]}")
                continue
            all_done, members = True, []
            with zipfile.ZipFile(local) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".csv") and not os.path.basename(n).startswith(".")]
                for n in names:
                    st = _stem(n)
                    members.append(st)
                    if seen(st):
                        count(led.get(key_of(st)))
                        continue
                    tgt = z.extract(n, os.path.join(rawd, "unz"))
                    meta = _process_csv(ds, tgt, led, P, caps, hint, delete_after=not keep_raw, seed=seed)
                    if meta:
                        count(meta)
                    else:
                        all_done = False
            if all_done:
                led.mark(zkey, ok=True, members=members)
                if not keep_raw:
                    try:
                        os.remove(local)
                    except OSError:
                        pass
    status = "ok" if n_ok > 0 else (";".join(notes) or "no_files")
    return dict(dataset=ds, files_ok=n_ok, status=status)


# ------------------------------------------------------------------------------------------------ load harmonised tables
def load_tables(P, mode, datasets=None):
    """Concatenate the per-file harmonised parts of every dataset (flows, wide numeric tables, meta JSON of all files incl. packet-level ones)."""
    caps = MODE_CAPS[mode]
    tables, wides, metas = {}, {}, {}
    for ds in datasets or list(F.REGISTRY):
        md = os.path.join(P["meta"], ds)
        if os.path.isdir(md):
            metas[ds] = [json_load(os.path.join(md, f)) for f in sorted(os.listdir(md)) if f.endswith(".json")]
        d = os.path.join(P["harm"], ds)
        if not os.path.isdir(d):
            continue
        stems = sorted({re.sub(r"\.(parquet|csv\.gz)$", "", f) for f in os.listdir(d)})
        parts = [df_load(os.path.join(d, s)) for s in stems]
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            continue
        t = pd.concat(parts, ignore_index=True)
        t["label"] = (t["family"] != "benign").astype(int)
        tables[ds] = cap_per_family(t, caps["ds_family_cap"])
        wd = os.path.join(P["wide"], ds)
        if os.path.isdir(wd):
            wstems = sorted({re.sub(r"\.(parquet|csv\.gz)$", "", f) for f in os.listdir(wd)})
            wparts = [df_load(os.path.join(wd, s)) for s in wstems]
            wparts = [p for p in wparts if p is not None and len(p)]
            if wparts:
                cols = set.intersection(*[set(p.columns) for p in wparts])
                w = pd.concat([p[sorted(cols)] for p in wparts], ignore_index=True)
                wides[ds] = cap_per_family(w, caps["wide_ds_cap"])
    return tables, wides, metas


def packet_profiles(metas):
    """Edge-IIoTset (packet-level) -> payload sizes of benign MQTT / HTTP packets and per-family packet-size table."""
    prof, rows = {}, []
    for ds, ms in metas.items():
        for m in ms:
            if m and m.get("kind") == "packet":
                for fam, d in m["packet_stats"].items():
                    rows.append(dict(dataset=ds, family=fam, **d))
                    if fam == "benign":
                        for k in ("mqtt_payload_median", "http_payload_median"):
                            if d.get(k) is not None:
                                prof.setdefault(ds, {})[k] = d[k]
    return prof, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ per-family statistics
def family_stats(tables, metas):
    rows = []
    for ds, t in tables.items():
        cnt, uni = {}, {}
        for m in metas.get(ds, []):
            if m and m.get("kind") == "flow":
                for f, n in m["family_counts"].items():
                    cnt[f] = cnt.get(f, 0) + n
                for f, n in m.get("family_unique_src", {}).items():
                    uni[f] = max(uni.get(f, 0), n)
        for fam, g in t.groupby("family"):
            rows.append(dict(dataset=ds, family=fam, threat=THREAT_OF.get(fam, "?"), n_seen=cnt.get(fam, len(g)), n_sample=len(g),
                             pkts_med=g.pkts.median(), pkts_p90=g.pkts.quantile(0.9), pkt_bytes_med=float((g.bytes / g.pkts).median()),
                             dur_med_s=g.duration.median(), pps_med=g.pps.median(), single_pkt_share=float((g.pkts <= 1).mean()),
                             pkts_nunique=int(g.pkts.nunique()), unique_src=uni.get(fam), flows_per_src=(cnt.get(fam, len(g)) / uni[fam]) if uni.get(fam) else np.nan))
    return pd.DataFrame(rows)


# datasets whose published feature rows are aggregates over a fixed window of packets, not per-flow records (CIC-IoT-2023: features per 10-packet window;
# its 'Number' column is the mean packet count of the window, which is why a distinct-value heuristic mistakes it for flow packet counts)
WINDOW_DATASETS = {"cic_iot2023"}


def _meta_summary(ms, limit=4):
    """One line about what the harmonisation saw in each file of a dataset that produced no flow table (kind + reason)."""
    parts = []
    for m in (ms or [])[:limit]:
        if not m:
            continue
        parts.append(f"{m.get('file', m.get('name', '?'))}: {m.get('kind', '?')}" + (f" ({str(m.get('reason', ''))[:90]})" if m.get("reason") else ""))
    more = max(len(ms or []) - limit, 0)
    return "; ".join(parts) + (f"; +{more} more files" if more else "")


def schema_gate(tables, stats, expected=None, metas=None):
    """Per-dataset verdict: usable (has benign + >= 1 attack family with enough flows), plus which attack families are present.
    A dataset that was asked for (`expected`, or has meta files) but produced NO flow table is listed as unusable with the reason, never silently dropped."""
    rows = []
    for ds, t in tables.items():
        c = t.family.value_counts()
        fams = [f for f in c.index if f != "benign" and c[f] >= 200]
        ok = c.get("benign", 0) >= 200 and len(fams) >= 1
        flowlike = bool((stats[stats.dataset == ds].pkts_nunique > 3).mean() > 0.5) if len(stats) else True
        note = "" if ok else "needs benign>=200 and >=1 attack family>=200"
        if ds in WINDOW_DATASETS:                      # the heuristic above is fooled by averaged window counts (5.5, 9.5, 13.5 ...): decide by documentation
            flowlike = False
            note = (note + "; " if note else "") + "rows are windows of ~10 packets, not flows -> excluded from per-flow calibration and the flow cross-dataset study"
        rows.append(dict(dataset=ds, usable=ok, benign=int(c.get("benign", 0)), attack_families=",".join(fams), n_other=int(c.get("other", 0)),
                         rows_are_flows=flowlike, note=note))
    for ds in list(expected or []) + [d for d in (metas or {}) if d not in (expected or [])]:
        if ds in tables:
            continue
        ms = (metas or {}).get(ds) or []
        kinds = {m.get("kind") for m in ms if m}
        if kinds == {"packet"}:
            note = "packet-level only: used for packet-size statistics, not as a flow table (" + _meta_summary(ms, 2) + ")"
        elif ms:
            note = "NO FLOW TABLE could be built; " + _meta_summary(ms)
        else:
            note = "NO FILES WERE READ (not downloaded / not uploaded / every file crashed: look for '[data] " + ds + "' lines and ledger failures)"
        rows.append(dict(dataset=ds, usable=False, benign=0, attack_families="", n_other=0, rows_are_flows=False, note=note))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ flow-level detector study
def _feat(h):
    return np.log1p(np.clip(h[HARM].to_numpy(float), 0, None))


def _bal(h, n, rng):
    a, b = h[h.label == 1], h[h.label == 0]
    k = min(len(a), len(b), n // 2)
    if k < 100:
        return None
    return pd.concat([a.sample(k, random_state=int(rng.integers(1e9))), b.sample(k, random_state=int(rng.integers(1e9)))])


def _fit_xgb(X, y, seed=0):
    import xgboost as xgb
    clf = xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1, subsample=0.9, n_jobs=2, eval_metric="logloss", random_state=seed)
    clf.fit(X, y)
    return clf


def _best_rule(X, y):
    best = (-1, None, None)
    for j in range(X.shape[1]):
        for q in np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, 37))):
            for sgn in (1, -1):
                pr = (sgn * X[:, j] > sgn * q)
                tp = (pr & (y == 1)).sum()
                fp = (pr & (y == 0)).sum()
                fn = (~pr & (y == 1)).sum()
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best[0]:
                    best = (f1, j, (q, sgn))
    return best


def _metrics(y, pred, score):
    from sklearn.metrics import roc_auc_score
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    try:
        auc = float(roc_auc_score(y, score))
    except Exception:                                                                # noqa: BLE001
        auc = float("nan")
    return dict(f1=2 * tp / max(2 * tp + fp + fn, 1), tpr=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), auc=auc)


def flow_study(tables, n_train=50_000, fpr_target=0.02, seed=0, usable=None):
    """Train on A, test on A (hold-out) and on every B != A. The operating threshold is set ON A: score quantile giving `fpr_target` on A's benign
    calibration split, then applied unchanged to B (this is what a deployed detector would do; the FPR shift is part of the result).
    Returns (cross DataFrame, per-family DataFrame)."""
    rng = np.random.default_rng(seed)
    names = [n for n in tables if (usable is None or n in usable)]
    cross, perfam = [], []
    for a in names:
        ta = tables[a]
        idx = rng.permutation(len(ta))
        c1, c2 = int(0.5 * len(ta)), int(0.7 * len(ta))
        tr_all, cal_all, ho = ta.iloc[idx[:c1]], ta.iloc[idx[c1:c2]], ta.iloc[idx[c2:]]          # train / threshold-calibration / hold-out
        tr = _bal(tr_all, n_train, rng)
        if tr is None:
            continue
        Xtr, ytr = _feat(tr), tr.label.to_numpy()
        clf = _fit_xgb(Xtr, ytr, seed)
        calib = cal_all[cal_all.label == 0]
        theta = float(np.quantile(clf.predict_proba(_feat(calib.sample(min(len(calib), 20_000), random_state=seed)))[:, 1], 1 - fpr_target)) if len(calib) > 100 else 0.5
        theta = min(max(theta, 1e-4), 0.999)
        rule = _best_rule(Xtr, ytr)
        _, j, (q, sgn) = rule
        for b in names:
            te_all = ho if b == a else tables[b]
            te = _bal(te_all, 40_000, rng)
            if te is None:
                continue
            Xte, yte = _feat(te), te.label.to_numpy()
            p = clf.predict_proba(Xte)[:, 1]
            r_sc = sgn * Xte[:, j]
            for nm, pred, sc in (("xgboost", p > theta, p), ("1-feature rule", r_sc > sgn * q, r_sc)):
                cross.append(dict(train=a, test=b, setting="within" if a == b else "cross", model=nm, n_test=len(yte), **_metrics(yte, pred, sc)))
            allte = te_all.sample(min(len(te_all), 200_000), random_state=seed)
            pp = clf.predict_proba(_feat(allte))[:, 1] > theta
            for fam, g in allte.assign(_p=pp).groupby("family"):
                perfam.append(dict(train=a, test=b, setting="within" if a == b else "cross", family=fam, threat=THREAT_OF.get(fam, "?"), n=len(g),
                                   rate=float(g._p.mean()), kind="FPR" if fam == "benign" else "TPR"))
    return pd.DataFrame(cross), pd.DataFrame(perfam)


def lofo_study(tables, n_train=40_000, fpr_target=0.02, seed=0, min_n=300, usable=None):
    """Leave-one-family-out: train without family F, test recall on F (a proxy for an unseen attack type); threshold set on held-out benign."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds, t in tables.items():
        if usable is not None and ds not in usable:
            continue
        fams = [f for f, n in t.family.value_counts().items() if f != "benign" and n >= min_n]
        if len(fams) < 2:
            continue
        for f in fams:
            tr = t[t.family != f]
            ben = tr[tr.label == 0]
            if len(ben) < 400:
                continue
            idx = rng.permutation(len(ben))
            cal, trb = ben.iloc[idx[:len(ben) // 3]], ben.iloc[idx[len(ben) // 3:]]
            trn = _bal(pd.concat([tr[tr.label == 1], trb]), n_train, rng)
            if trn is None:
                continue
            clf = _fit_xgb(_feat(trn), trn.label.to_numpy(), seed)
            theta = float(np.quantile(clf.predict_proba(_feat(cal.sample(min(len(cal), 20_000), random_state=seed)))[:, 1], 1 - fpr_target))
            theta = min(max(theta, 1e-4), 0.999)
            te = t[t.family == f]
            pr_u = clf.predict_proba(_feat(te))[:, 1] > theta
            seen = t[t.family.isin(set(tr.family) - {"benign"}) & (t.family != f)]
            rows.append(dict(dataset=ds, held_out=f, threat=THREAT_OF.get(f, "?"), n=len(te), recall_unseen=float(pr_u.mean()),
                             recall_seen=float((clf.predict_proba(_feat(seen.sample(min(len(seen), 20_000), random_state=seed)))[:, 1] > theta).mean()) if len(seen) else np.nan))
    return pd.DataFrame(rows)


KIND_FROM_FAMILY = dict(botnet=("botnet", "dos", "ddos"), spoofed=("spoofing", "ddos"), randport=("ddos", "dos"), bruteforce=("bruteforce",), scan=("scan",),
                        idspoof=("spoofing",))           # v3: identity (ARP / MITM) spoofing <- the dataset families named spoof / mitm / arp (no DDoS fallback: it is not a flood)


def emu_roc(perfam, fpr_fallback=0.02):
    """Measured operating points for the emulated detector, per attack KIND of the simulator.
    within: train A -> test A hold-out; cross: train A -> test B (A != B). A kind maps to the dataset families listed in KIND_FROM_FAMILY (an ASSUMED
    mapping: the simulator's 'spoofed' flood is represented by spoofing rows when a dataset has them, else by DDoS rows)."""
    out = {}
    if perfam is None or not len(perfam):
        return out
    for setting in ("within", "cross"):
        d = perfam[perfam.setting == setting]
        if not len(d):
            continue
        tpr = {}
        for kind, fams in KIND_FROM_FAMILY.items():
            for fam in fams:
                s = d[(d.family == fam) & (d.kind == "TPR")]
                if len(s):
                    tpr[kind] = float(np.average(s.rate, weights=s.n))
                    tpr[kind + "_from"] = fam
                    break
        atk = d[d.kind == "TPR"]
        tpr["default"] = float(np.average(atk.rate, weights=atk.n)) if len(atk) else 0.8
        ben = d[d.kind == "FPR"]
        out[setting] = dict(tpr=tpr, fpr=float(np.average(ben.rate, weights=ben.n)) if len(ben) else fpr_fallback)
    return out


def emu_roc_by_train(perfam, fpr_fallback=0.02):
    """Per training dataset A: operating point when tested on A itself ('within') and pooled over every other dataset ('cross')."""
    out = {}
    if perfam is None or not len(perfam):
        return out
    for a in sorted(perfam.train.unique()):
        out[a] = {}
        for setting in ("within", "cross"):
            d = perfam[(perfam.train == a) & (perfam.setting == setting)]
            if not len(d):
                continue
            sub = emu_roc(d.assign(train=a))
            if setting in sub:
                out[a][setting] = sub[setting]
    return out


# ------------------------------------------------------------------------------------------------ calibration of the simulator
def _fit_class(h, share, dport, name, kind, report):
    b = h[(h.label == 0) & (h.duration > 0)]
    if len(b) < 200:
        report.append((name, "-", "not enough benign flows", f"{kind} (skipped)"))
        return None
    dur_med = float(np.clip(b.duration.median(), 0.05, 3600))
    dur_sig = float(np.clip(np.log(b.duration).std(), 0.2, 1.5))
    mean_pk = float(b.pkts.mean())
    mean_dur = dur_med * np.exp(dur_sig ** 2 / 2)
    r = float(np.clip(mean_pk / max(mean_dur, 1e-3), 2.0, 100.0))
    psz = float(np.clip((b.bytes / b.pkts).median(), 40, 1400))
    for p, v in (("dur_med", dur_med), ("dur_sig", dur_sig), ("r", r), ("pkt_bytes", psz)):
        report.append((name, p, round(v, 4), kind))
    return dict(share=share, r=r, dur_med=dur_med, dur_sig=dur_sig, pkt_bytes=psz, dport=dport, source=kind)


def calibrate(tables, stats, pk_prof, default_classes, default_attack, default_unauth, flowlike):
    """Replace assumed generator parameters by dataset medians where a usable dataset exists. Everything not replaced keeps source='assumed'."""
    classes, attack, unauth = copy.deepcopy(default_classes), copy.deepcopy(default_attack), copy.deepcopy(default_unauth)
    rep = []
    if "mqtt_iot" in tables and flowlike.get("mqtt_iot", False):
        c = _fit_class(tables["mqtt_iot"], classes["mqtt"]["share"], 1883, "mqtt", "mqtt_iot", rep)
        if c:
            classes["mqtt"] = c
    for ds in ("cicids2017", "insdn", "cic_iot2023"):
        if ds in tables and flowlike.get(ds, False) and "dport" in tables[ds].columns:
            t = tables[ds]
            sel = t[t.dport.isin([80, 8080, 443])]
            if len(sel) > 200:
                c = _fit_class(sel, classes["http"]["share"], 80, "http", ds, rep)
                if c:
                    classes["http"] = c
                    break
    for ds, pp in (pk_prof or {}).items():
        for cls, key in (("mqtt", "mqtt_payload_median"), ("http", "http_payload_median")):
            if pp.get(key) is not None:
                classes[cls]["pkt_bytes"] = float(np.clip(pp[key] + 66.0, 60, 1500))
                classes[cls]["source"] = str(classes[cls]["source"]) + f"+{ds}_size"
                rep.append((cls, "pkt_bytes", round(classes[cls]["pkt_bytes"], 1), f"{ds} packet profile (+66 B headers)"))
    st = stats[stats.dataset.map(lambda d: flowlike.get(d, False))] if len(stats) else pd.DataFrame(
        columns=["dataset", "family", "n_sample", "pkts_med", "pkt_bytes_med", "unique_src"])

    def med(fams, col, lo, hi):
        s = st[st.family.isin(fams)]
        s = s[s.n_sample >= 200]
        if not len(s):
            return None, None
        return float(np.clip(np.average(s[col], weights=s.n_sample), lo, hi)), ",".join(sorted(s.dataset.unique()))

    for param, fams, col, lo, hi, tgt, key in (
            ("botnet_pkts_per_flow", ("botnet", "ddos", "dos"), "pkts_med", 1.0, 50.0, attack, "botnet_pkts_per_flow"),
            ("attack_pkt_bytes", ("botnet", "ddos", "dos"), "pkt_bytes_med", 40, 400, attack, "attack_pkt_bytes"),
            ("bf_ppf", ("bruteforce",), "pkts_med", 2.0, 60.0, unauth, "bf_ppf"),
            ("bf_pkt_bytes", ("bruteforce",), "pkt_bytes_med", 40, 400, unauth, "bf_pkt_bytes"),
            ("scan_ppf", ("scan",), "pkts_med", 1.0, 10.0, unauth, "scan_ppf"),
            ("scan_pkt_bytes", ("scan",), "pkt_bytes_med", 40, 200, unauth, "scan_pkt_bytes")):
        v, src = med(fams, col, lo, hi)
        if v is not None:
            tgt[key] = v
            rep.append((param, "median", round(v, 2), src))
    s = st[(st.family == "bruteforce") & st.unique_src.notna() & (st.n_sample >= 200)]
    if len(s):
        unauth["bf_src"] = int(np.clip(round(float(s.unique_src.median())), 1, 20))
        rep.append(("bf_src", "unique sources", unauth["bf_src"], ",".join(sorted(s.dataset.unique()))))
    s = st[(st.family == "scan") & st.unique_src.notna() & (st.n_sample >= 200)]
    if len(s):
        unauth["scan_src"] = int(np.clip(round(float(s.unique_src.median())), 1, 20))
        rep.append(("scan_src", "unique sources", unauth["scan_src"], ",".join(sorted(s.dataset.unique()))))
    changed = [k for k in ("bf_ppf", "bf_pkt_bytes", "scan_ppf", "scan_pkt_bytes", "bf_src", "scan_src") if unauth[k] != default_unauth[k]]
    unauth["source"] = "datasets" if changed else "assumed"
    unauth["calibrated"] = changed
    if attack["botnet_pkts_per_flow"] != default_attack["botnet_pkts_per_flow"] or attack["attack_pkt_bytes"] != default_attack["attack_pkt_bytes"]:
        attack["source"] = "datasets"
    for k in ("mqtt", "coap", "http"):
        if classes[k]["source"] == "assumed":
            rep.append((k, "ALL", "assumed (no dataset available for this class)", "assumed"))
    return classes, attack, unauth, pd.DataFrame(rep, columns=["parameter", "stat", "value", "source"])


def calibrate_spoof(stats, flowlike, default_spoof):
    """v3: replace the ASSUMED identity-spoofing generator parameters (packets per forged 'flow', frame size, number of attacker sources) by medians over the
    dataset rows whose family is 'spoofing' (spoof / mitm / arp / impersonation labels) in flow-level datasets. The poisoning dynamics (poison_max, tau_rise_s, ttl_s,
    fix_s) CANNOT be measured from flow records and stay ASSUMED (E13 sweeps them). Returns (spoof dict, report DataFrame)."""
    sp, rep = copy.deepcopy(default_spoof), []
    cols = ["dataset", "family", "n_sample", "pkts_med", "pkt_bytes_med", "unique_src"]
    st = stats[stats.dataset.map(lambda d: flowlike.get(d, False))] if (stats is not None and len(stats)) else pd.DataFrame(columns=cols)
    s = st[(st.family == "spoofing") & (st.n_sample >= 200)] if len(st) else st
    changed = []
    if len(s):
        srcs = ",".join(sorted(s.dataset.unique()))
        for key, col, lo, hi in (("spoof_ppf", "pkts_med", 1.0, 10.0), ("spoof_pkt_bytes", "pkt_bytes_med", 40.0, 200.0)):
            d = s[s[col].notna()]
            if len(d):
                sp[key] = float(np.clip(np.average(d[col], weights=d.n_sample), lo, hi))
                rep.append((key, "median", round(sp[key], 2), srcs))
                changed.append(key)
        d = s[s.unique_src.notna()]
        if len(d):
            sp["spoof_src"] = int(np.clip(round(float(d.unique_src.median())), 1, 20))
            rep.append(("spoof_src", "unique sources", sp["spoof_src"], srcs))
            changed.append("spoof_src")
    sp["source"] = "datasets" if changed else "assumed"
    sp["calibrated"] = changed
    if not changed:
        rep.append(("spoof (identity spoofing)", "ALL", "assumed (no flow-level dataset with a spoofing / MITM family)", "assumed"))
    return sp, pd.DataFrame(rep, columns=["parameter", "stat", "value", "source"])


# ------------------------------------------------------------------------------------------------ ant/bee wrapper FS (own baseline design; NOT the published HABCO, see p2_habco.py)
def _is_observable(col):
    c = col.lower()
    if any(t in c for t in ("iat", "std", "variance", "var", "flag", "win", "active", "idle", "subflow", "bulk", "header", "ttl", "init", "cwr", "ece")):
        return False
    return any(t in c for t in OPENFLOW_OBSERVABLE_TOKENS)


class AntBeeWrapper:
    """An ant + bee wrapper feature selector of OUR OWN design (kept from the first notebook versions as a baseline). It is NOT HABCO: it has no mapping matrix, no
    two-phase ABC -> ACO hand-over and no state graph. The published HABCO (Sangaiah et al. 2023) is implemented from its text in p2_habco.py and run in E14.
    Ants build subsets from pheromone + a mutual-information heuristic; employed/onlooker/scout bees refine the best subsets by flipping features;
    fitness = held-out macro-F1 of a small random forest minus lam * |S| / |F|."""

    def __init__(self, n_ants=8, n_bees=6, iters=6, lam=0.02, rho=0.3, seed=0, rf_trees=20):
        self.n_ants, self.n_bees, self.iters, self.lam, self.rho, self.rf_trees = n_ants, n_bees, iters, lam, rho, rf_trees
        self.rng = np.random.default_rng(seed)

    def _fit_eval(self, Xtr, ytr, Xva, yva, mask):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score
        if mask.sum() == 0:
            return 0.0
        clf = RandomForestClassifier(self.rf_trees, max_depth=8, n_jobs=2, random_state=0)
        clf.fit(Xtr[:, mask], ytr)
        return float(f1_score(yva, clf.predict(Xva[:, mask]), average="macro")) - self.lam * mask.sum() / len(mask)

    def select(self, X, y, names):
        from sklearn.feature_selection import mutual_info_classif
        from sklearn.model_selection import train_test_split
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.35, random_state=0, stratify=y)
        nf = X.shape[1]
        mi = mutual_info_classif(Xtr, ytr, random_state=0)
        eta = (mi + 1e-6) / (mi.max() + 1e-6)
        tau = np.ones(nf)
        best_m, best_f = None, -1
        hist = []
        cache = {}

        def fit(mask):
            k = mask.tobytes()
            if k not in cache:
                cache[k] = self._fit_eval(Xtr, ytr, Xva, yva, mask)
            return cache[k]
        for it in range(self.iters):
            sols = []
            for _ in range(self.n_ants):                                                 # ants: probabilistic construction
                p = (tau ** 1.0) * (eta ** 1.5)
                p = p / p.sum() * max(3, nf // 4)
                mask = self.rng.random(nf) < np.clip(p, 0.02, 0.95)
                if not mask.any():
                    mask[self.rng.integers(nf)] = True
                sols.append(mask)
            fits = [fit(m) for m in sols]
            for _ in range(self.n_bees):                                                 # bees: local search around the colony's best
                base = sols[int(np.argmax(fits))] if self.rng.random() < 0.7 else sols[self.rng.integers(len(sols))]
                nb = base.copy()
                for j in self.rng.choice(nf, size=max(1, nf // 12), replace=False):
                    nb[j] = ~nb[j]
                if not nb.any():
                    nb[self.rng.integers(nf)] = True
                sols.append(nb)
                fits.append(fit(nb))
            i = int(np.argmax(fits))
            if fits[i] > best_f:
                best_f, best_m = fits[i], sols[i].copy()
            tau = (1 - self.rho) * tau + self.rho * (best_m.astype(float) + 0.05)         # pheromone update toward the best subset
            hist.append(best_f)
        return best_m, best_f, hist


def fs_study(wides, seed=0, max_ds=4, n_rows=6_000):
    """Compare: all features | ant/bee wrapper (own design, not HABCO) | mutual-information top-k | the 5 OpenFlow-observable harmonised features' wide counterparts
    (observable columns only) | random subset of equal size. Reports macro-F1 on a hold-out, #features, observable share and inference µs/flow."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    rows, sel_rows = [], []
    for ds, w in list(wides.items())[:max_ds]:
        w = w.dropna(axis=1, thresh=int(0.9 * len(w))).fillna(0)
        if "family" not in w.columns or w.family.nunique() < 2:
            continue
        w = cap_per_family(w, n_rows // max(w.family.nunique(), 1), seed)
        feats = [c for c in w.columns if c != "family" and w[c].nunique() > 1]
        if len(feats) < 8:
            continue
        X, y = w[feats].to_numpy(np.float32), w.family.to_numpy()
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
        hb = AntBeeWrapper(seed=seed)
        t0 = time.time()
        m, fit, hist = hb.select(Xa, ya, feats)
        t_fs = time.time() - t0
        mi = mutual_info_classif(Xa, ya, random_state=seed)
        k = int(m.sum())
        rng = np.random.default_rng(seed)
        obs = np.array([_is_observable(c) for c in feats])
        cands = {"all features": np.ones(len(feats), bool), "ant/bee wrapper (own design)": m,
                 f"MI top-{k}": np.isin(np.arange(len(feats)), np.argsort(-mi)[:k]),
                 "OpenFlow-observable only": obs if obs.sum() >= 2 else np.ones(len(feats), bool),
                 f"random {k}": np.isin(np.arange(len(feats)), rng.choice(len(feats), k, replace=False))}
        for nm, mask in cands.items():
            clf = RandomForestClassifier(60, max_depth=12, n_jobs=2, random_state=seed).fit(Xa[:, mask], ya)
            t1 = time.perf_counter()
            pr = clf.predict(Xb[:, mask])
            us = (time.perf_counter() - t1) / len(Xb) * 1e6
            rows.append(dict(dataset=ds, method=nm, n_features=int(mask.sum()), of_total=len(feats), macro_f1=float(f1_score(yb, pr, average="macro")),
                             observable_share=float(obs[mask].mean()), infer_us_per_flow=us, fs_seconds=t_fs if nm.startswith("ant/bee") else 0.0))
        sel_rows.append(dict(dataset=ds, selected=[f for f, s in zip(feats, m) if s], observable_share=float(obs[m].mean())))
    return pd.DataFrame(rows), sel_rows


# ------------------------------------------------------------------------------------------------ Azure Functions trace
AZURE_URL = F.REGISTRY["azure_functions"]["direct"][0]


def _azure_sniff(path):
    """True when `path` is a CSV that looks like the Azure Functions per-minute invocation table (HashFunction + >= 1000 minute columns)."""
    try:
        cols = list(pd.read_csv(path, nrows=0).columns)
    except Exception:                                                                # noqa: BLE001
        return False
    return "HashFunction" in cols and sum(str(c).isdigit() for c in cols) >= 1000


def _azure_from_tar(tar_path, day):
    mode = "r:xz" if tar_path.lower().endswith((".xz", ".txz")) else "r:*"
    with tarfile.open(tar_path, mode) as tf:
        for m in tf:
            if m.isfile() and f"invocations_per_function_md.anon.{day}" in m.name:
                return pd.read_csv(tf.extractfile(m))
    raise RuntimeError(f"day file '{day}' not found in {os.path.basename(tar_path)}")


def _azure_pick_csv(root, day):
    """Best invocation CSV below `root` (prefers the file of `day`); None when no CSV has the documented layout."""
    cands = [f for f in F.table_files(root, exts=(".csv", ".csv.gz")) if _azure_sniff(f)]
    if not cands:
        return None
    pref = [f for f in cands if re.search(rf"{day}\b|{day}\.", os.path.basename(f).lower())]
    return sorted(pref or cands)[0]


def azure_profiles(P, led, raw_dir=None, url=AZURE_URL, day="d01", local_tar=None, auto=True):
    """Azure Functions 2019 invocation counts -> minute-level load profiles (all functions and per trigger), normalised to mean 1.
    Source tiers: (0) `local_tar` (tests) -> (1) files in raw_manual/azure_functions/ (csv, zip, tar.xz) -> (2) kagglehub mirror (only a CSV with the
    documented layout is used; a mirror that holds something else, e.g. VM traces, is reported and ignored) -> (3) direct GitHub-release download.
    The result is cached on Drive, so later runs never touch the network."""
    out_path = os.path.join(P["azure"], "azure_profiles.json")
    if os.path.exists(out_path):
        return json_load(out_path)
    raw = raw_dir or P["raw"]
    df, source, notes = None, None, []
    if local_tar:
        df, source = _azure_from_tar(local_tar, day), os.path.basename(local_tar)
    if df is None:                                                                   # (1) manual folder
        mdir = os.path.join(P["manual"], "azure_functions")
        os.makedirs(mdir, exist_ok=True)
        F.unpack_tree(mdir, log=led.log)
        f = _azure_pick_csv(mdir, day)
        if f:
            df, source = pd.read_csv(f), "manual:" + os.path.basename(f)
        else:
            for t in sorted(os.listdir(mdir)):
                if t.lower().endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
                    try:
                        df, source = _azure_from_tar(os.path.join(mdir, t), day), "manual:" + t
                        break
                    except Exception as e:                                           # noqa: BLE001
                        notes.append(f"manual_tar_failed:{e}")
    slugs = P.get("kh_slugs") or {}
    slug = slugs["azure_functions"] if "azure_functions" in slugs else F.REGISTRY["azure_functions"].get("kagglehub")
    if df is None and auto and slug:                                                 # (2) kagglehub
        try:
            root = F.kagglehub_download(slug, log=led.log)
            F.unpack_tree(root, log=led.log)
            f = _azure_pick_csv(root, day)
            if f:
                df, source = pd.read_csv(f), f"kagglehub:{slug}/{os.path.relpath(f, root)}"
            else:
                tars = [os.path.join(r, x) for r, _, fs in os.walk(root) for x in fs if x.lower().endswith((".tar.xz", ".tar.gz", ".tgz"))]
                for t in tars:
                    try:
                        df, source = _azure_from_tar(t, day), f"kagglehub:{slug}/{os.path.basename(t)}"
                        break
                    except Exception as e:                                           # noqa: BLE001
                        notes.append(f"kagglehub_tar_failed:{e}")
                if df is None:
                    listing = [os.path.relpath(os.path.join(r, x), root) for r, _, fs in os.walk(root) for x in fs][:20]
                    notes.append("kagglehub_bundle_has_no_invocation_table")
                    led.log(f"[azure] the Kaggle mirror '{slug}' has no per-minute invocation CSV (HashFunction + minute columns). First files: {listing}")
            if df is not None:
                F.remove_bundle(root, log=led.log)
        except Exception as e:                                                       # noqa: BLE001
            notes.append(f"kagglehub_failed:{type(e).__name__}:{str(e)[:120]}")
            led.log(f"[azure] kagglehub download failed: {type(e).__name__}: {str(e)[:160]}")
    if df is None and auto:                                                          # (3) direct GitHub release
        tar_path = os.path.join(raw, "azurefunctions2019.tar.xz")
        F.http_get(url, tar_path, log=led.log)
        df, source = _azure_from_tar(tar_path, day), url
    if df is None:
        raise RuntimeError("no Azure invocation table found (" + "; ".join(notes or ["auto fetch disabled and raw_manual/azure_functions/ is empty"]) + ")")
    mins = [c for c in df.columns if str(c).isdigit()]
    series = {"all": df[mins].sum(axis=0).to_numpy(float)}
    if "Trigger" in df.columns:
        for trig, g in df.groupby("Trigger"):
            if g[mins].to_numpy().sum() > 1000:
                series[str(trig)] = g[mins].sum(axis=0).to_numpy(float)
    prof, stats = {}, {}
    for k, v in series.items():
        if v.mean() > 0:
            w = v / v.mean()
            prof[k] = [float(x) for x in w]
            stats[k] = dict(cv=float(w.std()), peak_to_mean=float(w.max()), minutes=len(w), invocations=float(v.sum()))
    res = dict(profiles=prof, stats=stats, source=source, day=day)
    json_save(res, out_path)
    return res


# ------------------------------------------------------------------------------------------------ synthetic stand-ins (tests + TEST mode ONLY)
def synth_files(out_dir, seed=0, n=2500):
    """Write small CSVs that mimic the documented column names of InSDN / CIC-IoT-2023 / MQTT-IoT-IDS2020 / Edge-IIoTset. NOT real data:
    used to test the pipeline end to end and by MODE=TEST. Returns {dataset: [files]}."""
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    made = {}

    def cic(n, kind):
        dur = rng.lognormal(*{"benign": (-1, 1.6), "ddos": (-7, 1.0), "dos": (-3, 1.5), "scan": (-9, 0.6), "bruteforce": (-2, 0.8)}[kind], n) * 1e6
        npk = {"benign": rng.poisson(14, n) + 1, "ddos": rng.poisson(3, n) + 1, "dos": rng.poisson(9, n) + 1, "scan": 1 + (rng.random(n) < 0.15),
               "bruteforce": rng.poisson(9, n) + 4}[kind]
        sz = {"benign": 420, "ddos": 70, "dos": 150, "scan": 58, "bruteforce": 95}[kind]
        d = pd.DataFrame({"Src IP": [f"10.0.{rng.integers(0, 3)}.{rng.integers(1, 250)}" if kind == "benign" else f"192.168.1.{1 + (i % 3)}" for i in range(n)],
                          "Dst Port": rng.choice([80, 443, 22, 1883, 8080], n), "Protocol": rng.choice([6, 17], n), "Flow Duration": dur.astype(np.int64),
                          "Total Fwd Packet": npk, "Total Bwd Packets": (npk * rng.random(n)).astype(int),
                          "Total Length of Fwd Packet": (npk * sz * rng.uniform(0.6, 1.4, n)).astype(int), "Total Length of Bwd Packet": (npk * sz * rng.random(n)).astype(int),
                          "Flow Bytes/s": rng.lognormal(8, 2, n), "Flow Packets/s": rng.lognormal(3, 2, n), "Average Packet Size": sz * rng.uniform(0.7, 1.3, n)})
        for j in range(30):
            d[f"Feat {j}"] = rng.normal(size=n) * (1 + (kind != "benign") * (j % 5 == 0))
        return d

    ins = {"Normal_data.csv": [("benign", "Normal")], "OVS.csv": [("ddos", "DDoS"), ("dos", "DoS"), ("scan", "Probe"), ("bruteforce", "BFA"), ("benign", "Normal")],
           "metasploitable-2.csv": [("ddos", "DDoS"), ("scan", "Probe"), ("bruteforce", "BFA")]}
    made["insdn"] = []
    for fn, parts in ins.items():
        dfs = []
        for kind, lab in parts:
            d = cic(n, kind)
            d["Label"] = lab
            dfs.append(d)
        pd.concat(dfs).sample(frac=1, random_state=seed).to_csv(os.path.join(out_dir, "insdn_" + fn), index=False)
        made["insdn"].append(os.path.join(out_dir, "insdn_" + fn))
    # MQTT-like per-scenario files without a label column (label from the file name)
    made["mqtt_iot"] = []
    for fn, kind in (("normal.csv", "benign"), ("sparta.csv", "bruteforce"), ("scan_A.csv", "scan"), ("mqtt_bruteforce.csv", "bruteforce")):
        d = cic(n, kind).drop(columns=["Label"], errors="ignore")
        d.columns = [c.replace(" ", "_").lower() for c in d.columns]
        d = d.rename(columns={"total_fwd_packet": "num_pkts", "flow_duration": "bi_flow_duration"})
        d["bi_flow_duration"] = d["bi_flow_duration"] / 1e6
        d["total_length_of_fwd_packet"] = d["total_length_of_fwd_packet"] + d["total_length_of_bwd_packet"]
        p = os.path.join(out_dir, "mqtt_" + fn)
        d.to_csv(p, index=False)
        made["mqtt_iot"].append(p)
    # CIC-IoT-2023-like (window rows: 'number' constant 10 -> flagged as non-flow rows)
    made["cic_iot2023"] = []
    labs = [("BenignTraffic", "benign"), ("DDoS-ICMP_Flood", "ddos"), ("DoS-TCP_Flood", "dos"), ("Recon-PortScan", "scan"), ("DictionaryBruteForce", "bruteforce"),
            ("Mirai-greeth_flood", "ddos"), ("MITM-ArpSpoofing", "scan"), ("SqlInjection", "scan")]
    dfs = []
    for lab, kind in labs:
        d = cic(n // 2, kind)
        e = pd.DataFrame({"flow_duration": d["Flow Duration"] / 1e6, "Rate": d["Flow Packets/s"], "Number": 10, "Tot sum": d["Total Length of Fwd Packet"],
                          "AVG": d["Average Packet Size"], "Protocol Type": d["Protocol"], "Label": lab})
        for j in range(12):
            e[f"x{j}"] = rng.normal(size=len(e))
        dfs.append(e)
    p = os.path.join(out_dir, "ciciot_Merged01.csv")
    pd.concat(dfs).sample(frac=1, random_state=seed).to_csv(p, index=False)
    made["cic_iot2023"].append(p)
    # Edge-IIoT-like packets
    k = n * 3
    lab = rng.choice(["Normal", "DDoS_UDP", "Port_Scanning", "Password", "MITM", "XSS"], k, p=[0.5, 0.15, 0.1, 0.1, 0.05, 0.1])
    e = pd.DataFrame({"frame.time": "2021 10:00:00", "ip.src_host": "192.168.0.1", "tcp.len": np.where(lab == "Normal", rng.poisson(40, k), rng.poisson(6, k)),
                      "mqtt.msgtype": np.where((lab == "Normal") & (rng.random(k) < 0.5), 3.0, np.nan),
                      "http.request.method": np.where((lab == "Normal") & (rng.random(k) < 0.4), "GET", None),
                      "Attack_label": (lab != "Normal").astype(int), "Attack_type": lab})
    p = os.path.join(out_dir, "ML-EdgeIIoT-dataset.csv")
    e.to_csv(p, index=False)
    made["edge_iiotset"] = [p]
    return made
