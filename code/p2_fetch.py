"""
p2_fetch.py -- dataset registry, link sheet and RESUMABLE downloaders (file-level resume, HTTP range resume, manual drop-in folder).

Design rules
  * Access tiers, tried in this order for every dataset:
      1. files you dropped into the manual folder  ROOT/raw_manual/<dataset>/   (always used; zips are unpacked)
      2. kagglehub:  `path = kagglehub.dataset_download("<owner>/<dataset>")`  -- the Kaggle slugs below were supplied by the user; no key, token or
         Colab Secret is read, written or printed by this code (public datasets download anonymously; if Kaggle asks for a login, authenticate in your
         own Colab session with kagglehub's own flow, or use tier 1)
      3. HTTP crawl of the original publisher's server (resumable with Range requests) -- only where a server index is known
  * Every dataset is processed file by file, so after an interruption only the unfinished file is repeated; a finished kagglehub bundle is recorded in
    the ledger and is not downloaded again.
  * `crawl()` discovers file links from an HTML directory index instead of hard-coding file names that could not be verified from here.
HONESTY: the entries below carry a `verified` field = what was actually read on the official pages while this notebook was written (2026-12).
The HTTP directory structure of the CIC / UCD servers was NOT reachable from the build sandbox, so crawling is untested against the live servers.
"""
import html
import os
import re
import shutil
import tarfile
import time
import zipfile
from urllib.parse import urljoin, urlparse

import numpy as np

REGISTRY = {
    "insdn": dict(
        title="InSDN -- SDN intrusion dataset (Mininet + ONOS + OVS, Kali / Metasploitable 2 attackers)",
        role="PRIMARY (real SDN traffic): DoS, DDoS, Probe(scan), brute-force (BFA), web attack, botnet, exploitation",
        landing=["http://aseados.ucd.ie/datasets/SDN/  (redirects to aseados.ucd-cs.ie)", "http://iotseclab.ucd.ie/datasets/SDN/",
                 "https://aseados.ucd-cs.ie/datasets/SDN/README.txt", "https://data.mendeley.com/datasets/44g6h78b2m/2  (DOI 10.17632/44g6h78b2m.2, CC BY 4.0)",
                 "paper: DOI 10.1109/ACCESS.2020.3022633 (IEEE Access 2020, Elsayed, Le-Khac, Jurcut)"],
        files="Normal_data.csv (68,424 flows), OVS.csv (136,743), metasploitable-2.csv (138,772); 343,939 flows in total, >80 CICFlowMeter features",
        size="CSV: small (hundreds of MB at most; exact size not stated on the pages).  PCAP: 3.58 GB benign + 669 MB + 1.21 GB (not needed here)",
        access="auto-crawl of the UCD web server; if that fails -> manual (Mendeley / UCD page)",
        base_urls=["http://aseados.ucd.ie/datasets/SDN/", "https://aseados.ucd-cs.ie/datasets/SDN/", "http://iotseclab.ucd.ie/datasets/SDN/"],
        want=[r"normal_data\.csv$", r"ovs\.csv$", r"metasploitable-?2\.csv$"], depth=3,
        verified="README + file names + record counts + attack lists read on aseados.ucd-cs.ie; Mendeley page lists NO files; direct file URLs NOT verified",
    ),
    "cic_iot2023": dict(
        title="CIC-IoT-2023 (105 IoT devices, 33 attacks in 7 classes)",
        role="IoT: DDoS, DoS, Recon (scan), Web, Brute force, Spoofing, Mirai",
        landing=["https://www.unb.ca/cic/datasets/iotdataset-2023.html", "http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/  (the page's 'Download the dataset' link)",
                 "derived CSVs: https://data.mendeley.com/datasets/x36s52ybfw/1", "Hugging Face mirror: bencorn/CIC-IoT-2023 (not verified)"],
        files="folders PCAP / CSV / Example / Supplementary material (read on the page); CSV file names not verified",
        size="not stated on the page (the full set is multi-GB; use sample mode)",
        access="auto-crawl of cicresearch.ca; if that fails -> manual",
        base_urls=["http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/"], want=[r"\.csv(\.gz)?$"], depth=4, avoid=[r"pcap", r"example", r"supplement"],
        verified="landing page + attack classes read; file index NOT reachable from the build sandbox",
    ),
    "edge_iiotset": dict(
        title="Edge-IIoTset (IoT/IIoT testbed, 14 attacks in 5 categories)",
        role="packet-level IIoT: DDoS (HTTP/ICMP/SYN/UDP), scanning, password attack, MITM, injection, malware -> packet-size profile + attack-family packet statistics",
        landing=["https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications  (DOI 10.21227/mbc1-1h68)",
                 "https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot"],
        files="Edge-IIoTset dataset.zip; ML-EdgeIIoT-dataset.csv / DNN-EdgeIIoT-dataset.csv (61 features, label columns Attack_label / Attack_type)",
        size="1.48 GB archive (IEEE DataPort page)", access="Kaggle API (slug below) or IEEE DataPort login (manual)",
        kaggle="mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot",
        verified="IEEE DataPort page read (DOI, size, attacks, Kaggle link). CAVEAT: an arXiv paper reports a serialisation artefact in this dataset -> packet-level use only",
    ),
    "mqtt_iot": dict(
        title="MQTT-IoT-IDS2020 (MQTT broker + sensors; scans and brute force)",
        role="UNAUTHORISED ACCESS: aggressive scan (scan_A), UDP scan (scan_sU), SSH brute force (sparta), MQTT brute force + normal",
        landing=["https://ieee-dataport.org/open-access/mqtt-iot-ids2020-mqtt-internet-things-intrusion-detection-dataset  (DOI 10.21227/bhxy-ep04, CC BY 4.0)",
                 "paper: https://arxiv.org/abs/2006.15340"],
        files="biflow_features.zip (14.56 MB), uniflow_features.zip (16.08 MB), packet_features.zip (261.27 MB), pcap_files.zip (1.35 GB)",
        size="download biflow_features.zip + uniflow_features.zip (30 MB total) -- enough for this notebook",
        access="MANUAL: free IEEE DataPort account, then download the zip(s) in the browser and drop them into the Drive folder `raw_manual/mqtt_iot/`",
        manual=True,
        verified="IEEE DataPort page read (file names, sizes, scenarios, licence)",
    ),
    "cicids2017": dict(
        title="CIC-IDS2017 (5 days, enterprise network)",
        role="brute force (FTP-Patator, SSH-Patator), PortScan, DoS, DDoS, botnet, web attacks",
        landing=["https://www.unb.ca/cic/datasets/ids-2017.html", "http://cicresearch.ca/CICDataset/CIC-IDS-2017/  (download page)"],
        files="MachineLearningCSV.zip, GeneratedLabelledFlows.zip, PCAPs (Mon 11 GB, Tue 11, Wed 13, Thu 7.8, Fri 8.3 GB)",
        size="CSV zips: not stated on the page; PCAPs are NOT needed",
        access="auto-crawl of cicresearch.ca (CSV zips only); if that fails -> manual",
        base_urls=["http://cicresearch.ca/CICDataset/CIC-IDS-2017/"], want=[r"machinelearningcsv\.zip$", r"\.csv$"], depth=3, avoid=[r"pcap"],
        verified="landing page read (attacks, day sizes); file index NOT reachable from the build sandbox",
        optional=True,
    ),
    "ton_iot": dict(
        title="TON_IoT (UNSW Canberra; IoT/IIoT telemetry + network)",
        role="OPTIONAL: network dataset with DoS / DDoS / scanning / password / injection / ransomware",
        landing=["https://research.unsw.edu.au/projects/toniot-datasets",
                 "folder (OneDrive/SharePoint, as linked on that page): https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW"],
        files="folders Raw datasets / Processed datasets / Train_Test_datasets (use the folder Train_Test_datasets, then Train_Test_Network_dataset)",
        size="not stated", access="MANUAL (SharePoint): free for academic use; cite the papers listed on the page", manual=True, optional=True,
        verified="page read: links and licence terms; file/column names NOT stated there",
    ),
    "azure_functions": dict(
        title="Azure Functions invocation trace 2019 (14 days, per-function per-minute counts)",
        role="REAL WORKLOAD SHAPE for the benign load (replaces the synthetic sinusoid+AR(1) in E12)",
        landing=["https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md  (CC-BY)"],
        files="invocations_per_function_md.anon.d01.csv .. d14.csv (columns HashOwner, HashApp, HashFunction, Trigger, then minute 1..1440)",
        size="archive size not stated on the page (day 1 is enough)",
        access="direct GitHub release download",
        direct=["https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"],
        verified="exact URL, file names and schema read on the GitHub page",
    ),
}


# Kaggle mirrors supplied by the user (2026-12-12). NOT verified from the build sandbox (no Kaggle access there): file layout, column names and whether
# a mirror is the original data or a derived version are unknown until the first real download -- the schema gate reports what it finds.
KAGGLEHUB_SLUGS = {
    "insdn": "badcodebuilder/insdn-dataset",
    "cic_iot2023": "madhavmalhotra/unb-cic-iot-dataset",
    "edge_iiotset": "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot",
    "mqtt_iot": "slemanalyemeny/mqtt-iot-ids2020-provenance",
    "cicids2017": "chethuhn/network-intrusion-dataset",
    "ton_iot": "arnobbhowmik/ton-iot-network-dataset",
    "azure_functions": "theodoram/azure-2019-public-dataset",
}
# which files of a downloaded bundle to use first (regexes on the lower-cased name without separators); None = every table file
PREFER = {
    "edge_iiotset": [r"mledgeiiot", r"dnnedgeiiot"],      # the two 'selected' ML tables; the raw per-attack captures are huge and packet-level
    "mqtt_iot": [r"biflow"],                              # bidirectional flow features (the packet / uniflow variants are not needed)
    "ton_iot": [r"traintestnetwork", r"network"],
}
MAX_PICK = {"edge_iiotset": 2, "mqtt_iot": 8, "ton_iot": 3}
# files that must always be in the selection (the benign class lives in ONE file there; without it the dataset cannot be calibrated)
ANCHOR = {"mqtt_iot": r"normal|benign"}
for _k, _v in KAGGLEHUB_SLUGS.items():
    REGISTRY[_k]["kagglehub"] = _v
    REGISTRY[_k].pop("manual", None)
    REGISTRY[_k].pop("kaggle", None)
    REGISTRY[_k]["landing"] = [u for u in REGISTRY[_k]["landing"] if "kaggle.com/datasets/" not in u] + [f"Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/{_v}"]
REGISTRY["mqtt_iot"]["access"] = ("MANUAL upload (the notebook has an upload cell): the Kaggle slug supplied earlier was observed to contain ONLY a provenance .json (no traffic), "
                                  "so use the official release: free IEEE DataPort account -> biflow_features.zip (+ uniflow_features.zip) -> `raw_manual/mqtt_iot/`")
REGISTRY["ton_iot"]["access"] = "kagglehub mirror first; fallback: SharePoint folder (free for academic use) -> drop the CSV into `raw_manual/ton_iot/`"
REGISTRY["edge_iiotset"]["access"] = "kagglehub (the slug owner's name matches the dataset's lead author; not verified); fallback: IEEE DataPort login (manual)"
REGISTRY["insdn"]["access"] = "kagglehub mirror first; fallback: automatic crawl of the UCD web server; then manual (Mendeley / UCD page)"
REGISTRY["cic_iot2023"]["access"] = "kagglehub mirror first; fallback: automatic crawl of cicresearch.ca; then manual"
REGISTRY["cicids2017"]["access"] = "kagglehub mirror first; fallback: automatic crawl of cicresearch.ca (CSV zips only); then manual"
REGISTRY["azure_functions"]["access"] = "kagglehub mirror first (only the invocation-count CSV is used); fallback: direct GitHub release download"


def link_sheet():
    out = []
    for k, d in REGISTRY.items():
        out.append(f"## {d['title']}   [{k}]{'  (optional)' if d.get('optional') else ''}")
        out.append(f"- role      : {d['role']}")
        for l in d["landing"]:
            out.append(f"- link      : {l}")
        for l in d.get("direct", []):
            out.append(f"- DIRECT    : {l}")
        if d.get("kagglehub"):
            out.append(f"- kagglehub : import kagglehub; path = kagglehub.dataset_download(\"{d['kagglehub']}\")   (slug supplied by the user; not verified from the build sandbox)")
        out.append(f"- files     : {d['files']}")
        out.append(f"- size      : {d['size']}")
        out.append(f"- access    : {d['access']}")
        out.append(f"- verified  : {d['verified']}")
        out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ http
def _session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (research-notebook; resumable downloader)"
    return s


def http_get(url, dest, resume=True, timeout=60, chunk=1 << 20, retries=4, log=print):
    """Stream `url` to `dest` (atomic rename at the end; `dest + '.part'` is resumed with an HTTP Range request). Returns size in bytes."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return os.path.getsize(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    s = _session()
    last = None
    for attempt in range(retries):
        try:
            have = os.path.getsize(part) if (resume and os.path.exists(part)) else 0
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with s.get(url, stream=True, headers=hdr, timeout=timeout, allow_redirects=True) as r:
                if r.status_code == 416:                                       # already complete
                    os.replace(part, dest)
                    return os.path.getsize(dest)
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for b in r.iter_content(chunk):
                        if b:
                            f.write(b)
            os.replace(part, dest)
            return os.path.getsize(dest)
        except Exception as e:                                                  # noqa: BLE001
            last = e
            log(f"[fetch] {os.path.basename(dest)} attempt {attempt + 1}/{retries} failed: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


_HREF = re.compile(r'href\s*=\s*["\']([^"\'#]+)["\']', re.I)


def crawl(base, want, avoid=(), depth=3, log=print, timeout=30, max_pages=300):
    """Breadth-first crawl of an HTML directory index below `base`. Returns [(url, name)] of links whose path matches a `want` regex."""
    s = _session()
    host = urlparse(base).netloc.split(":")[0]
    seen, todo, found = set(), [(base, 0)], []
    wants = [re.compile(w, re.I) for w in want]
    avoids = [re.compile(a, re.I) for a in avoid]
    pages = 0
    while todo and pages < max_pages:
        url, d = todo.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            r = s.get(url, timeout=timeout)
            r.raise_for_status()
        except Exception as e:                                                  # noqa: BLE001
            log(f"[crawl] {url}: {type(e).__name__}: {str(e)[:100]}")
            continue
        pages += 1
        for h in _HREF.findall(r.text):
            u = urljoin(r.url, html.unescape(h))
            pu = urlparse(u)
            if pu.netloc.split(":")[0] != host or any(a.search(pu.path) for a in avoids):
                continue
            if pu.path.startswith(urlparse(base).path.rsplit("/", 1)[0]) is False:
                continue
            if any(w.search(pu.path) for w in wants):
                found.append((u, os.path.basename(pu.path)))
            elif u.endswith("/") and d + 1 <= depth and u not in seen and len(u) > len(r.url):
                todo.append((u, d + 1))
    uniq = {}
    for u, n in found:
        uniq.setdefault(u, n)
    return [(u, n) for u, n in uniq.items()]


# ------------------------------------------------------------------------------------------------ kagglehub
def kagglehub_download(slug, log=print):
    """`path = kagglehub.dataset_download(slug)` -- the whole dataset bundle, cached by kagglehub (set KAGGLEHUB_CACHE before the first call to choose
    where; the notebook puts it on the local Colab disk). No credentials are read or written here. Returns the local directory."""
    import kagglehub
    log(f"[kagglehub] downloading {slug} ... (the bundle can be several GB; progress is shown by kagglehub)")
    path = kagglehub.dataset_download(slug)
    log(f"[kagglehub] {slug} -> {path}")
    return path


def remove_bundle(path, log=print):
    """Free the local disk after a bundle was harmonised. SAFE by construction: only a folder that is kagglehub's own cache entry
    (<cache>/datasets/<owner>/<name>/versions/<n>, where <cache> is $KAGGLEHUB_CACHE or ~/.cache/kagglehub) is removed -- never a folder
    of yours, Drive, or a read-only /kaggle/input mount. The whole entry datasets/<owner>/<name> is removed so that kagglehub cannot believe a
    deleted version is still cached; the ledger (on Drive) remembers that the bundle is done."""
    cache = os.path.realpath(os.environ.get("KAGGLEHUB_CACHE") or os.path.expanduser("~/.cache/kagglehub"))
    real = os.path.realpath(path).replace("\\", "/")
    m = re.match(r"^(.*?/datasets/[^/]+/[^/]+)/versions/\d+(/.*)?$", real)
    if not m or not (m.group(1) + "/").startswith(cache.replace("\\", "/") + "/"):
        log(f"[kagglehub] local copy left in place (not inside the kagglehub cache {cache}): {path}")
        return
    try:
        shutil.rmtree(m.group(1), ignore_errors=True)
        log(f"[kagglehub] removed local copy {m.group(1)}")
    except Exception as e:                                                      # noqa: BLE001
        log(f"[kagglehub] could not remove {m.group(1)}: {e}")


def _safe_untar(tf, dest):
    """Extract regular files only, refusing any member whose path would leave `dest` (works on every Python version)."""
    os.makedirs(dest, exist_ok=True)
    base = os.path.realpath(dest)
    for m in tf:
        tgt = os.path.realpath(os.path.join(dest, m.name))
        if not m.isfile() or not (tgt == base or tgt.startswith(base + os.sep)):
            continue
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        with tf.extractfile(m) as src, open(tgt, "wb") as out:
            shutil.copyfileobj(src, out)


def unpack_tree(root, log=print, rounds=2):
    """Unpack every .zip / .tar.gz / .tgz below `root` next to itself (nested archives up to `rounds` levels). Existing targets are not unpacked twice."""
    for _ in range(rounds):
        n = 0
        for r, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(r, f)
                low = f.lower()
                try:
                    if low.endswith(".zip") and not os.path.isdir(p[:-4] + "_unzipped"):
                        with zipfile.ZipFile(p) as zz:
                            zz.extractall(p[:-4] + "_unzipped")
                        n += 1
                    elif low.endswith((".tar.gz", ".tgz")) and not os.path.isdir(p + "_untarred"):
                        with tarfile.open(p) as tf:
                            _safe_untar(tf, p + "_untarred")
                        n += 1
                except Exception as e:                                          # noqa: BLE001
                    log(f"[fetch] could not unpack {f}: {type(e).__name__}: {str(e)[:100]}")
        if not n:
            break


def select_files(ds, files, max_files):
    """Choose which table files of a bundle to harmonise: preferred groups first (PREFER), then at most `max_files` EVENLY SPACED over the sorted list
    (deterministic, and spread over the whole sequence -- consecutive parts of a capture tend to hold different attacks)."""
    files = sorted(files)
    for rx in PREFER.get(ds, []):
        hit = [f for f in files if re.search(rx, re.sub(r"[^0-9a-z]+", "", os.path.basename(f).lower()))]
        if hit:
            files = hit[:MAX_PICK.get(ds, 99)]
            break
    if len(files) > max_files:
        idx = sorted({int(round(i)) for i in np.linspace(0, len(files) - 1, max_files)})
        pick = [files[i] for i in idx]
        rx = ANCHOR.get(ds)
        if rx:
            anchors = [f for f in files if re.search(rx, os.path.basename(f).lower())]
            if anchors and not any(a in pick for a in anchors):
                pick = pick[:-1] + anchors[:1] if len(pick) > 1 else anchors[:1]       # the benign file replaces the last evenly spaced pick
        files = sorted(pick)
    return files


# ------------------------------------------------------------------------------------------------ manual drop-in
def unpack_all(folder, log=print):
    """Unzip every .zip in `folder` (non-recursive into nested zips beyond one level) next to itself."""
    for z in [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".zip")]:
        tgt = z[:-4] + "_unzipped"
        if not os.path.isdir(tgt):
            with zipfile.ZipFile(z) as zz:
                zz.extractall(tgt)
            log(f"[fetch] unpacked {os.path.basename(z)}")


def table_files(folder, exts=(".csv", ".csv.gz", ".parquet")):
    out = []
    for r, _, fs in os.walk(folder):
        for f in fs:
            if f.lower().endswith(exts) and not f.startswith("._"):
                out.append(os.path.join(r, f))
    return sorted(out)


def free_gb(path="/content"):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:                                                           # noqa: BLE001
        return float("nan")
