---
title: "Paper 2 (SDN-Fog) — Dataset links and direct-load calls"
subtitle: "What the notebook loads, with which call, and what was actually verified"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
linkcolor: blue
urlcolor: blue
header-includes:
  - \usepackage{xurl}
  - \usepackage{enumitem}
  - \setlist{nosep}
---

## At a glance

Every dataset except MQTT-IoT-IDS2020 is called directly with `kagglehub` (no API key, no Colab Secret, no login); MQTT-IoT-IDS2020 is uploaded once by you in cell 1b of the notebook:

```python
import kagglehub
path = kagglehub.dataset_download("<owner>/<dataset>")   # one call per dataset
```

| Dataset | Used for | Direct call (Kaggle mirror, slug given by you) |
|---|---|---|
| InSDN | real SDN attacks (DoS, DDoS, probe, brute force, web, botnet) | `badcodebuilder/insdn-dataset` |
| CIC-IoT-2023 | IoT: DDoS, DoS, recon, web, brute force, spoofing, Mirai | `madhavmalhotra/unb-cic-iot-dataset` |
| Edge-IIoTset | packet-level IIoT attacks, packet-size profile | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` |
| MQTT-IoT-IDS2020 | unauthorised access: scans, SSH / MQTT brute force | **manual upload** of `biflow_features.zip` (IEEE DataPort, DOI 10.21227/bhxy-ep04); the Kaggle slug supplied earlier holds only a provenance `.json` (seen in a real run) |
| CIC-IDS2017 | optional extra enterprise network data | `chethuhn/network-intrusion-dataset` |
| TON_IoT | optional extra IoT/IIoT network data | `arnobbhowmik/ton-iot-network-dataset` |
| Azure Functions 2019 | real workload shape for the benign load (E12) | `theodoram/azure-2019-public-dataset` |

**Order of use (per dataset).** (1) Files you put in `<ROOT>/raw_manual/<dataset>/` on Drive are always used (zip files are unpacked). (2) If that folder gave nothing:
the `kagglehub` call above. (3) If that also fails: an HTTP crawl of the publisher's server (InSDN, CIC-IoT-2023, CIC-IDS2017 only). Whatever fails is reported in
the log and the other datasets continue.

**Where the bytes go.** `kagglehub` caches each bundle on the local Colab disk (`/content/kagglehub_cache`), never on Drive. After a bundle is harmonised the notebook deletes
that cache entry (only that kagglehub entry, nothing else) and keeps the small harmonised tables on Drive, so a disconnect never makes you download a finished bundle again.
In TEST / QUICK / FULL the notebook reads at most 3 / 6 / 60 table files per bundle (evenly spaced; the benign file of MQTT is always kept).

**Honest status.** The Kaggle slugs are the ones you supplied. They were NOT opened from the build sandbox (no access to kaggle.com there), so these things are
unverified until your first real run: that the call works without login for each slug, the real bundle sizes and file layouts, whether each mirror is the
publisher's original or a subset / derived copy (the Azure slug may hold VM traces instead of function invocations; the MQTT slug was already seen to hold no traffic data), and the
real column names. The notebook tells you what it cannot map and never guesses: read the per-file `[data]` lines and the schema-gate table after the first ingest.
Cite the original publications and DOIs below, not the mirrors.

\newpage

## The two papers the thesis is compared with, and the dataset of one of them (experiment E14)

| Item | What it is | Source / call |
|---|---|---|
| **HABCO** | A. K. Sangaiah, A. Javadpour, F. Ja'fari, P. Pinto, W. Zhang, S. Balasubramanian, *A hybrid heuristics artificial intelligence feature selection for intrusion detection classifiers in cloud of things*, Cluster Computing 26, 599-612 (2023) | DOI 10.1007/s10586-022-03629-9. Implemented from the paper's text in `p2_habco.py` (no code of the authors was available to us). |
| **CL-MLSP** | *CL-MLSP: a clustering-based, multi-layer secured, energy-aware routing protocol*, Microprocessors and Microsystems 90 (2022) 104504 | DOI 10.1016/j.micpro.2022.104504. NOT reproducible (AODV wireless sensor network in NS-2, no code, no detection threshold); only its k-means detection idea (`p2_clmlsp.py`) and the cost of multi-layer AES (E8, sweep `layers`) are applied. |
| **KDD CUP 99** | the dataset of the HABCO paper (10 % file, duplicates removed in the notebook) | `from sklearn.datasets import fetch_kddcup99; fetch_kddcup99(percent10=True, data_home=<ROOT>/data/kdd99, as_frame=True)` (scikit-learn downloads it from its own mirror; original archive: <https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html>). **Not downloaded or opened from the build sandbox**: the loader was tested only against a faked `fetch_kddcup99`. |

KDD CUP 99 is old and heavily duplicated; accuracy on it says little about modern SDN / IoT traffic. It is used only because HABCO's paper used it.

\newpage

## Details per dataset


### InSDN -- SDN intrusion dataset (Mininet + ONOS + OVS, Kali / Metasploitable 2 attackers)   [insdn]
- **role**: PRIMARY (real SDN traffic): DoS, DDoS, Probe(scan), brute-force (BFA), web attack, botnet, exploitation
- **link**: http://aseados.ucd.ie/datasets/SDN/  (redirects to aseados.ucd-cs.ie)
- **link**: http://iotseclab.ucd.ie/datasets/SDN/
- **link**: https://aseados.ucd-cs.ie/datasets/SDN/README.txt
- **link**: https://data.mendeley.com/datasets/44g6h78b2m/2  (DOI 10.17632/44g6h78b2m.2, CC BY 4.0)
- **link**: paper: DOI 10.1109/ACCESS.2020.3022633 (IEEE Access 2020, Elsayed, Le-Khac, Jurcut)
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/badcodebuilder/insdn-dataset
- **kagglehub**: `badcodebuilder/insdn-dataset`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: Normal_data.csv (68,424 flows), OVS.csv (136,743), metasploitable-2.csv (138,772); 343,939 flows in total, >80 CICFlowMeter features
- **size**: CSV: small (hundreds of MB at most; exact size not stated on the pages).  PCAP: 3.58 GB benign + 669 MB + 1.21 GB (not needed here)
- **access**: kagglehub mirror first; fallback: automatic crawl of the UCD web server; then manual (Mendeley / UCD page)
- **verified**: README + file names + record counts + attack lists read on aseados.ucd-cs.ie; Mendeley page lists NO files; direct file URLs NOT verified

### CIC-IoT-2023 (105 IoT devices, 33 attacks in 7 classes)   [cic_iot2023]
- **role**: IoT: DDoS, DoS, Recon (scan), Web, Brute force, Spoofing, Mirai
- **link**: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- **link**: http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/  (the page's 'Download the dataset' link)
- **link**: derived CSVs: https://data.mendeley.com/datasets/x36s52ybfw/1
- **link**: Hugging Face mirror: bencorn/CIC-IoT-2023 (not verified)
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/madhavmalhotra/unb-cic-iot-dataset
- **kagglehub**: `madhavmalhotra/unb-cic-iot-dataset`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: folders PCAP / CSV / Example / Supplementary material (read on the page); CSV file names not verified
- **size**: not stated on the page (the full set is multi-GB; use sample mode)
- **access**: kagglehub mirror first; fallback: automatic crawl of cicresearch.ca; then manual
- **verified**: landing page + attack classes read; file index NOT reachable from the build sandbox

### Edge-IIoTset (IoT/IIoT testbed, 14 attacks in 5 categories)   [edge_iiotset]
- **role**: packet-level IIoT: DDoS (HTTP/ICMP/SYN/UDP), scanning, password attack, MITM, injection, malware -> packet-size profile + attack-family packet statistics
- **link**: https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications  (DOI 10.21227/mbc1-1h68)
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- **kagglehub**: `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: Edge-IIoTset dataset.zip; ML-EdgeIIoT-dataset.csv / DNN-EdgeIIoT-dataset.csv (61 features, label columns Attack_label / Attack_type)
- **size**: 1.48 GB archive (IEEE DataPort page)
- **access**: kagglehub (the slug owner's name matches the dataset's lead author; not verified); fallback: IEEE DataPort login (manual)
- **verified**: IEEE DataPort page read (DOI, size, attacks, Kaggle link). CAVEAT: an arXiv paper reports a serialisation artefact in this dataset -> packet-level use only

### MQTT-IoT-IDS2020 (MQTT broker + sensors; scans and brute force)   [mqtt_iot]
- **role**: UNAUTHORISED ACCESS: aggressive scan (scan_A), UDP scan (scan_sU), SSH brute force (sparta), MQTT brute force + normal
- **link**: https://ieee-dataport.org/open-access/mqtt-iot-ids2020-mqtt-internet-things-intrusion-detection-dataset  (DOI 10.21227/bhxy-ep04, CC BY 4.0)
- **link**: paper: https://arxiv.org/abs/2006.15340
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/slemanalyemeny/mqtt-iot-ids2020-provenance
- **kagglehub**: NOT USED for this dataset: the slug supplied earlier holds only `mqtt_iot_ids2020_provenance.json` (seen in a real run). Upload `biflow_features.zip` from IEEE DataPort in notebook cell 1b (or put it in `raw_manual/mqtt_iot/`).
- **files**: biflow_features.zip (14.56 MB), uniflow_features.zip (16.08 MB), packet_features.zip (261.27 MB), pcap_files.zip (1.35 GB)
- **size**: download biflow_features.zip + uniflow_features.zip (30 MB total) -- enough for this notebook
- **access**: MANUAL upload (the notebook has an upload cell): the Kaggle slug supplied earlier was observed to contain ONLY a provenance .json (no traffic), so use the official release: free IEEE DataPort account -> biflow_features.zip (+ uniflow_features.zip) -> `raw_manual/mqtt_iot/`
- **verified**: IEEE DataPort page read (file names, sizes, scenarios, licence)

### CIC-IDS2017 (5 days, enterprise network)   [cicids2017]  (optional)
- **role**: brute force (FTP-Patator, SSH-Patator), PortScan, DoS, DDoS, botnet, web attacks
- **link**: https://www.unb.ca/cic/datasets/ids-2017.html
- **link**: http://cicresearch.ca/CICDataset/CIC-IDS-2017/  (download page)
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
- **kagglehub**: `chethuhn/network-intrusion-dataset`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: MachineLearningCSV.zip, GeneratedLabelledFlows.zip, PCAPs (Mon 11 GB, Tue 11, Wed 13, Thu 7.8, Fri 8.3 GB)
- **size**: CSV zips: not stated on the page; PCAPs are NOT needed
- **access**: kagglehub mirror first; fallback: automatic crawl of cicresearch.ca (CSV zips only); then manual
- **verified**: landing page read (attacks, day sizes); file index NOT reachable from the build sandbox

### TON_IoT (UNSW Canberra; IoT/IIoT telemetry + network)   [ton_iot]  (optional)
- **role**: OPTIONAL: network dataset with DoS / DDoS / scanning / password / injection / ransomware
- **link**: https://research.unsw.edu.au/projects/toniot-datasets
- **link**: folder (OneDrive/SharePoint, as linked on that page): https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset
- **kagglehub**: `arnobbhowmik/ton-iot-network-dataset`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: folders Raw datasets / Processed datasets / Train_Test_datasets (use the folder Train_Test_datasets, then Train_Test_Network_dataset)
- **size**: not stated
- **access**: kagglehub mirror first; fallback: SharePoint folder (free for academic use) -> drop the CSV into `raw_manual/ton_iot/`
- **verified**: page read: links and licence terms; file/column names NOT stated there

### Azure Functions invocation trace 2019 (14 days, per-function per-minute counts)   [azure_functions]
- **role**: REAL WORKLOAD SHAPE for the benign load (replaces the synthetic sinusoid+AR(1) in E12)
- **link**: https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md  (CC-BY)
- **link**: Kaggle mirror (user-supplied): https://www.kaggle.com/datasets/theodoram/azure-2019-public-dataset
- **DIRECT**: https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
- **kagglehub**: `theodoram/azure-2019-public-dataset`  (call: `dataset_download(slug)`; slug supplied by you, not verified from the build sandbox)
- **files**: invocations_per_function_md.anon.d01.csv .. d14.csv (columns HashOwner, HashApp, HashFunction, Trigger, then minute 1..1440)
- **size**: archive size not stated on the page (day 1 is enough)
- **access**: kagglehub mirror first (only the invocation-count CSV is used); fallback: direct GitHub release download
- **verified**: exact URL, file names and schema read on the GitHub page


## Status after the FULL run (added when this repository was packaged)

The "Honest status" paragraph above was written before the FULL run. What the shipped FULL run actually used is tabulated in the repository README (section "Data") and in `results/FULL_data-full/tables/E5_schema_gate.csv`: CICIDS2017, InSDN and TON_IoT gave flow tables; Edge-IIoTset was used for the packet-size profile only; CIC-IoT-2023 rows are windows, not flows, and were excluded from per-flow calibration; no flow table could be built from MQTT-IoT-IDS2020 (files lack a duration column); the Azure trace was loaded for E12. No dataset is redistributed in this repository.
