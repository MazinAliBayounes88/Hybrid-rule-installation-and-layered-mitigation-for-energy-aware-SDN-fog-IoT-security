# Hybrid rule installation and layered mitigation for energy-aware SDN-fog IoT security

**Simulator, pre-registered experiments, analysis scripts and a Mininet / Open vSwitch / OS-Ken validation.**

Author: Mazen [Family name] · ORCID [0009-0001-9478-3901](https://orcid.org/0009-0001-9478-3901) · [Affiliation]
Paper: *Hybrid rule installation and layered mitigation for energy-aware SDN-fog IoT security: a pre-registered simulation study with Mininet validation* (submitted to Internet of Things, Elsevier — status: preprint, not yet reviewed).

> **Read this first.** Everything here is a **simulation study plus one small emulation**. Energy is **modelled** (linear power model with assumed constants), not measured on hardware, and every number is conditional on the assumptions listed under [Limitations](#limitations-read-before-quoting-a-number). The repository releases the code and *all* results, including the ones that went against the hypotheses.

---

## 1. What this is, in one paragraph

An SDN-controlled fog-IoT network can be pushed over by a flood in two ways: the *controller* drowns in `packet-in` messages and flow-table churn, and the *fog nodes* burn energy serving attack traffic. We study an SDN-native control plane with **hybrid rule installation** (class rules installed in advance + a rate-limited mirror of unmatched traffic to the controller), **layered mitigation** (class meters, source access-control lists, a standing guard meter) and optional **learned components** (XGBoost detector, LSTM forecaster, PPO orchestrator). A single figure of merit, **EDSP = fog energy × mean delay × (1 + leaked attack share) / benign goodput** (J·s, lower is better), is evaluated in a hybrid fluid / discrete-event simulator calibrated on public datasets over eight traffic scenarios, then the control-plane mechanisms are checked in **Mininet** with real Open vSwitch and an OS-Ken controller against nine predicates that were written down before the runs.

![Architecture](paper/figures/F01_architecture.png)

## 2. Main findings (what the data say, including the awkward parts)

| Finding | Evidence in this repository |
|---|---|
| **Without any ML**, the design (S2) lowers EDSP by a factor of **2.3 to 10.7** relative to a reconstruction of the earlier reactive, learning-based pipeline (S1), in all eight scenarios | `results/FULL_data-full/tables/E4a_summary.csv`, `E4a_paired.csv` |
| The sign of that result survives **2,304 joint draws** of the assumed constants (design A: 1,600 draws, worst ratio 0.982 against a non-ML reactive twin; design B: 704 draws, worst ratio 0.662 against the trained S1). In design A the worst case is only 1.8 % better — the *size* of the advantage depends on assumed constants, the *sign* does not | `tables/POST_sensA_prob.csv`, `POST_sensB_prob.csv`, `POST_sensA_sobol.csv`, `POST_sensB_sobol.csv`, `POST_sensA_morris.csv`, `POST_sensB_morris.csv`; paper Table 8 |
| **The learned components add little once the baseline is tuned**: median 1.4 % over an analytic policy with margin 0 (6.6 % vs margin 0.05, 12.5 % vs margin 0.15); in a flash crowd the ML is 3.7 % *worse* than that margin-0 policy | `tables/POST_effects.csv`, `POST_factorial.csv`, `latex/table_ml_gain.tex` |
| The earlier protocol's "oracle" (S4) is **not an upper bound**: the learned system S3 beats it in the normal scenario (EDSP 4.13 vs 4.72). The right bound is S4b (oracle detector + learned orchestrator) | `E4a_summary.csv` |
| **A per-class token bucket matches the design in most scenarios.** Against the best of 18 stricter baselines S2 wins only under botnet (ratio 0.690) and pulsing floods (0.807) and ties in six of eight scenarios | `tables/POST_best_baseline.csv`, `latex/table_baselines.tex`; paper Fig. 8 |
| The **standing guard matters**: without it (S2a) EDSP is about 6.8× (spoofed), 6.0× (botnet) and 34× (pulsing) higher | headline table below |
| **Pre-registered tests: 85.** 66 supported the prediction, 7 were significantly *opposite*, 8 inconclusive, 4 not supported / not valid. All are reported | `results/FULL_data-full/report/REPORT.txt`, `tables/HYPOTHESES.csv`, `tables/POST_VERDICTS.csv`, `docs/P2_PREREG_v2_FULL.md` |
| **Mininet: 96 runs, 0 errors, all 9 predicates hold** (M1–M9) — and Mininet **disagrees with the simulator in 5 respects** (hybrid detection ≈1 s slower; hybrid source ACL incomplete for a botnet; …). So the simulator is optimistic about hybrid mode | `results/mininet/` |

### Headline table — mean EDSP (J·s, lower is better), 30 seeds

| Scenario | S0 | S1 | S2 | S2a | S3 | S4 | S4b | S2 / S1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 14.3 | 10.9 | 4.72 | 4.72 | 4.13 | 4.72 | 4.13 | 0.43 |
| Flash crowd | 17.8 | 15.7 | 5.12 | 5.12 | 5.00 | 5.12 | 5.00 | 0.33 |
| DDoS, spoofed | 18.4 | 19.7 | 6.88 | 46.6 | 5.89 | 4.72 | 4.13 | 0.35 |
| DDoS, botnet | 31.0 | 51.0 | 4.78 | 28.8 | 4.18 | 4.72 | 4.13 | 0.09 |
| DDoS, pulsing | 22.9 | 23.7 | 4.92 | 169 | 4.31 | 4.72 | 4.13 | 0.21 |
| DDoS, random port | 18.4 | 19.7 | 4.72 | 4.72 | 4.13 | 4.72 | 4.13 | 0.24 |
| Brute force | 33.1 | 20.1 | 4.77 | 4.77 | 4.18 | 4.72 | 4.13 | 0.24 |
| Port scan | 42.8 | 21.4 | 4.72 | 4.72 | 4.13 | 4.72 | 4.13 | 0.22 |

![System comparison](paper/figures/F05_system_comparison.png)

![Mininet results](paper/figures/F13_mininet_results.png)

## 3. Repository layout

```
.
├── README.md                  this file
├── config.json                mode / result-folder name / seeds read by code/reanalyze.py
├── requirements.txt           core vs optional dependencies (minimum versions)
├── requirements-reproduce.txt exact numerical-stack versions that reproduce every table bit-for-bit
├── Makefile                   make help | verify | reanalyze | test | tables | figures | mininet-analyze
├── MANIFEST.sha256            SHA-256 of every shipped file (check with `make verify`)
├── CITATION.cff               citation metadata (fill the TODO lines)
├── LICENSE_CHOICE.md          licence is NOT chosen yet — read this, then add LICENSE
├── code/                      the whole implementation (~10 k lines of Python)
│   ├── p2_core.py             constants, traffic classes, flow table, energy model
│   ├── p2_engine.py           hybrid fluid / discrete-event simulator (SimPy)
│   ├── p2_ml.py               XGBoost detector, LSTM forecaster, PPO orchestrator
│   ├── p2_energy.py, p2_bench.py   energy model parameters and host micro-benchmark
│   ├── p2_data2.py, p2_fetch.py    dataset adapters (kagglehub) and harmonised flow features
│   ├── p2_exp.py              experiments E1–E14 and their statistics
│   ├── p2_post.py             post-hoc programme E15–E18 and its statistics
│   ├── p2_habco.py, p2_clmlsp.py   re-implementations used in E14
│   ├── p2_ckpt.py, p2_repro.py     checkpointing, reproducibility package helpers
│   ├── p2_osken_app.py        OS-Ken (Ryu fork) OpenFlow controller used in Mininet
│   ├── p2_mininet.py          Mininet experiment, predicates M1–M9, analysis
│   └── reanalyze.py           re-run the statistics from shipped CSVs and compare
├── tests/                     golden-engine test (3,132 numbers), baseline, Sobol, Mininet unit test
├── notebooks/
│   └── SDN_Fog_Paper2_v5_FULL.ipynb   the notebook that produced the FULL results (Colab-style, 109 cells)
├── docs/
│   ├── P2_PREREG_v2_FULL.md           pre-registration written before the FULL run
│   ├── P2_POSTHOC_PLAN_FULL.md        post-hoc plan for E15–E18 written before those rows existed
│   └── DATA_LINKS.md                  where the public datasets come from (no data is redistributed)
├── results/
│   ├── FULL_data-full/        calibration.json, csv/ (per-seed raw rows), tables/, latex/, figures/, report/REPORT.txt
│   └── mininet/               mininet_runs.csv, mininet_summary.csv, mininet_vs_simulator.csv, runs/ (per-run logs)
└── paper/
    ├── make_tables.py, make_figures.py   rebuild the paper's tables / figures from results/
    ├── tables/                .tex tables used in the paper
    └── figures/               F01–F15 PNG
```

Size: about 71 MB (the largest single file is 6.8 MB). Model weights, datasets and credentials are **not** in the repository.

## 4. Quick start (no GPU, no dataset download, about a minute)

```bash
git clone (link)
cd sdn-fog-hybrid-security
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-reproduce.txt      # exact versions that reproduce every table bit-for-bit (see section 12)
# or, with whatever versions you have:  pip install numpy pandas scipy simpy matplotlib pyarrow

make verify         # every shipped file against MANIFEST.sha256
make reanalyze      # re-derive the statistics from the per-seed CSVs; compares 69 tables with the shipped ones
make test           # golden engine test (3,132 numbers / 108 episodes), baseline tests, Sobol tests
make mininet-unit   # unit test of the Mininet code (no root, no Mininet needed)
make tables         # rebuild paper/tables/*.tex
make figures        # rebuild paper/figures/F*.png   (see note on fonts below)
make mininet-analyze  # re-analyse results/mininet/runs and compare with the simulator
```

Without `make`, run the same commands directly, e.g. `python3 code/reanalyze.py`. Measured wall times on a 2-vCPU Linux machine: `reanalyze` 20-22 s, `test` 8 s, `tables` 0.6 s, `figures` 5.5 s, `mininet-analyze` 2.4 s, `mininet-unit` 2.2 s.

## 5. Three levels of reproduction

| Level | What you do | What you need | Status |
|---|---|---|---|
| **1. Check the numbers** | `make verify && make reanalyze` | Python + numpy/pandas/scipy | **Tested** (see §12) |
| **2. Re-run the simulator and the tests** | `make test`; or call `p2_exp.make_P(...)`, `p2_exp.run_all(...)`, `p2_post.run_posthoc(...)` | adds `simpy`; for S3/S4b also `scikit-learn`, `xgboost`, `torch`, `stable-baselines3` | Golden/baseline/Sobol tests **tested**; a full re-simulation outside the original notebook run was **not** repeated |
| **3. Re-run everything from the public data** | open `notebooks/SDN_Fog_Paper2_v5_FULL.ipynb`, run top to bottom (cell 2, Drive mount, is run by you) | Colab-like runtime, internet for `kagglehub`, patience | This is how the shipped FULL results were produced (by the author, 30 seeds, seeds 101–130). Not re-run for this release. |

Notes for level 3: the notebook writes the code modules with `%%writefile` (14 of 15 are byte-identical to `code/`; cell 23 `p2_mininet.py` was updated to the shipped version — see §8); results land in a `FULL_data-full` folder; datasets are fetched with `kagglehub` (no API key; see `docs/DATA_LINKS.md`). Learned models are **retrained** in the run, so S3 / S4b rows can differ slightly from the shipped ones on another machine; the non-ML systems (S0, S1's rule parts, S2, S2a, S4) are deterministic given the seed.

## 6. Method in brief

**Systems compared**

| ID | Description | CSV label |
|---|---|---|
| S0 | reactive installation, no mitigation, static fleet | `S0_static_reactive` |
| S1 | **reconstruction** of the earlier pipeline (reactive controller + learned detector/orchestration) | `S1_paper1_like` (label kept from the code; "Paper 1" in code comments means this earlier pipeline) |
| S2 | hybrid installation + layered mitigation + guard (factor 2) + rule-based detector + EWMA forecaster + analytic margin 0.15 — **no ML** | `S2_sdn_nonml` |
| S2a | S2 without the standing guard | `S2a_sdn_noguard` |
| S2b | S2 with margin 0 / 0.05 (controls) | — |
| S3 | S2 + XGBoost detector + LSTM forecaster + PPO orchestrator | `S3_sdn_ml` |
| S4 | oracle detector + analytic orchestration (**not** a bound) | `S4_oracle_bound` |
| S4b | oracle detector + learned orchestration (the real bound) | `S4b_oracle_ml` |

**Scenarios (8):** normal, flash crowd, DDoS spoofed, DDoS botnet, DDoS pulsing, DDoS random port, brute force, port scan.

**Key constants** (assumed unless calibrated; all listed in `code/p2_core.py` and `calibration.json`): 5 fog nodes × 20,000 pkt/s; sleep / idle / max power 0.5 / 5 / 15 W (linear in load); wake-up 2 s; 200 endpoints × 112 pkt/s; classes mqtt / coap / http; flow table K = 16,000 entries (LRU, idle timeout 10 s); controller 6,000 `packet-in`/s service rate; table-miss meter 2,400/s; guard factor 2; margin 0.15; T = 240 s, Δt = 0.25 s. Traffic-class and attack parameters were calibrated from CICIDS2017, InSDN, TON_IoT and the Edge-IIoTset packet-size profile (see §10).

**Statistics:** 30 seeds (101–130) per cell; paired tests with Holm correction; bootstrap confidence intervals; verdicts are assigned **mechanically** from pre-declared rules (supported / opposite / inconclusive / not supported); Morris and Sobol analysis for the sensitivity designs.

## 7. Experiments

| ID | What is varied | Status | Rows |
|---|---|---|---:|
| E1 | rule-installation mode (reactive, proactive, hybrid) | pre-registered | 720 |
| E2, E2b | mitigation (none, ACL, uniform, layered, oracle) and standing guard | pre-registered | 4,440 |
| E3 | scale, polling period, flow-table size | pre-registered | 1,680 |
| E4a | six end-to-end systems S0–S4 | pre-registered | 1,440 |
| E4b | Shapley decomposition of the ML components | pre-registered | 4,200 |
| E5 | cross-dataset detector transfer (F1 matrix) | pre-registered | 18 pair rows |
| E6 | one-at-a-time sensitivity grid | pre-registered | 2,400 |
| E7 | load balancing and node activation on mixed fleets | pre-registered | 2,520 |
| E8 | multi-layer encryption cost | pre-registered | 2,490 |
| E9 | energy attributable to attacks and to defence | pre-registered | 4,320 |
| E10 | detector operating point transferred across datasets | pre-registered | 1,620 |
| E11 | adaptive versus fixed polling | pre-registered | 1,920 |
| E12 | Azure Functions workload | pre-registered | 1,920 |
| E13 | identity spoofing (forged host bindings) | pre-registered | 2,610 |
| E14 | HABCO and CL-MLSP re-implementations | pre-registered | 2,310 |
| E15 | controls: tuned non-ML policy, oracle with ML, 2×2×2 matrix | **post-hoc** | 2,160 |
| E16 | stronger baselines: per-source rate limit, token bucket | **post-hoc** | 2,400 |
| E17 | global sensitivity, design A (23 constants) | **post-hoc** | 29,440 |
| E18 | global sensitivity, design B (9 ML-safe constants) | **post-hoc** | 12,864 |
| Mininet | control-plane validation (4 scenarios × 2 modes × 4 mitigations × 3 repetitions) | qualitative; predicates fixed first | 96 |

Pre-registered E1–E14 (excluding E5): **34,590** rows; post-hoc E15–E18: **46,864** rows. E15–E18 were designed *after* the E1–E14 results had been read; their decision rules and code hash were fixed before any E15–E18 row existed (`docs/P2_POSTHOC_PLAN_FULL.md`). Treat them as exploratory and the paper does.

Raw per-seed rows are in `results/FULL_data-full/csv/E*.csv`; summaries and paired tests in `results/FULL_data-full/tables/`; the plain-text verdict report in `results/FULL_data-full/report/REPORT.txt`.

## 8. Mininet / Open vSwitch / OS-Ken validation

**Who ran it, where.** The author's hosted notebook runtime refused to create virtual Ethernet pairs (`veth: RTNETLINK answers: Operation not permitted`) and the author has no Linux machine, so the 96 runs were executed **by the AI assistant in its own Linux sandbox VM** (Firecracker microVM, 2 vCPU, Ubuntu 24.04 userland, Linux 6.18, Python 3.13, Mininet 2.3.0, Open vSwitch 3.3.9 **userspace datapath**, os-ken 5.0.0), 2026-12-15, about 30 s per run. **They have not yet been re-run on the author's own machine** — please do that (WSL2 or a Linux VM) before relying on absolute numbers; directions should agree.

**Topology:** one switch, one server (no capacity model), three benign clients, about 4,000 attack packets/s, 22 s per run, attack from t = 8 s, "late" window from t = 12 s.

**Predicates, fixed before the runs** (all nine hold in the pooled table *and* in each of the three repetitions separately):

| ID | Predicate (spoofed/botnet/flash-crowd as stated) | Measured |
|---|---|---|
| M1 | packet-in rate at the controller, spoofed flood, no mitigation: reactive > 5× hybrid | 4,030 vs 150 per s |
| M2 | switch table entries, spoofed flood, no mitigation: reactive > 5× hybrid | 12,100 vs 9 |
| M3 | benign first-packet delay p95, spoofed flood: reactive > hybrid ("no first packet answered" counts as infinite delay — rule added after the first quick run) | 910 ms vs 0.876 ms |
| M4 | no detector firing in the normal scenario, either mode | 0 detections |
| M5 | source ACL finds botnet sources, is blind to spoofed sources | 38 of 50 botnet sources; 0 spoofed |
| M6 | botnet, hybrid: layered lets through < 70 % of the unmitigated attack | 0.038 vs 1.00 |
| M7 | spoofed, hybrid: layered meter lets through < 70 % of the unmitigated attack | 0.037 vs 1.00 |
| M8 | spoofed, hybrid: uniform drop serves fewer benign sessions than layered | 0.454 vs 0.711 |
| M9 | flash crowd, hybrid: any mitigation costs benign service | 0.475 vs 1.00 |

**Where Mininet does *not* agree with the simulator** (reported in the paper): (1) hybrid detection 2.61 s vs reactive ≈1.6 s (hybrid sees a rate-limited sample); (2) hybrid + layered finds 30–43 of 50 botnet sources vs all 50 in reactive; (3) the standing guard shows no measurable benefit in the hybrid cells; (4) reactive with no mitigation collapses with very high variance; (5) in normal traffic hybrid has a slightly higher packet-in rate (149 vs 119 per s). **What it does not show:** energy, fog-node scaling, TCAM limits, absolute numbers, anything beyond one switch. It is a qualitative check of mechanisms, not a validation of the simulator.

**Re-run on your machine (Linux, root):**

```bash
sudo apt install mininet openvswitch-switch iproute2 iperf3 iputils-ping net-tools hping3 netcat-openbsd socat ethtool
pip install os-ken
sudo service openvswitch-switch start      # `preflight` also tries this and /usr/share/openvswitch/scripts/ovs-ctl start
sudo python3 code/p2_mininet.py preflight                       # checks veth, OVS, os-ken
sudo python3 code/p2_mininet.py run --out my_mininet --sim results/FULL_data-full --reps 3     # 96 runs, about 45 min (it took 45 min in the VM)
python3 code/p2_mininet.py analyze --out my_mininet --sim results/FULL_data-full
```

`--quick` runs a reduced set. (The per-run `ctrl_cfg.json` files under `results/mininet/runs/` contain the file-system paths of the sandbox where the runs were executed; they are run artefacts and have no effect on the analysis.) Do **not** overwrite `results/mininet/`; write to a new folder and compare. Documented departures from the simulator: the hybrid mirror is an OpenFlow *meter* (a rate-limited sample), not a probabilistic one, because SELECT groups did not work on the userspace datapath; the ACL blocks only sources not seen during warm-up and only when concentrated.

**One deliberate difference from the notebook:** after the runs, the figure function in `p2_mininet.py` was changed (plot-only) so that a panel whose values are all undefined shows "n/a: no attack traffic" instead of an empty box. The experiment, the predicates and the CSV files are unchanged. Code hash at run time `65e7abc4…768c5`; shipped `e1621bd7…b2b7` (full values in §9). The shipped notebook's cell 23 was updated to the shipped version.

## 9. Integrity: pre-registration and hashes

| File | SHA-256 |
|---|---|
| `docs/P2_PREREG_v2_FULL.md` (written before the FULL run, never edited) | `f9aaa3080829be6d8ed16188faec627770e4f8f1b5bad6f5cb4d0ac4f9c9c270` |
| `docs/P2_POSTHOC_PLAN_FULL.md` (written before E15–E18) | `969c8300a579d9af47c46b42701c8303d67ce6724c5b0de892ad84ee270011a0` |
| `code/p2_engine.py` | `d4600dca03e6205cea3f5c14b66747093cd9693deee8b10142431fe014a55fbf` |
| `code/p2_exp.py` | `eb67fb5bf117ce51509a30d1a2b78374af9bfbbb00e953f557bd19d2c7306189` |
| `code/p2_post.py` | `3b76b5e85f53ac222fb411b3265e443eee085b19e87b3ffac0ca2052a00a8182` |
| `code/p2_osken_app.py` | `781e70354a0d8d5f86c01ce81c4ad3c77d5616081dc813707e9a747c0b61b61c` |
| `code/p2_mininet.py` — at run time | `65e7abc4f77d35017954a2468eb94b332096cd8196a88cdeedd6149332c768c5` |
| `code/p2_mininet.py` — shipped (plot-only revision) | `e1621bd75f2a844ca10e617f32eed0413bcd855a6ac0f1dfb93d48f2afe3b234` |

`MANIFEST.sha256` lists every other file. Verify with `make verify`. A hash proves the file is unchanged since packaging; it does not prove that the pre-registration was written before the run — that rests on the dates in the notebook ledger and the author's account.

## 10. Data

No dataset is redistributed here. The simulator was calibrated from public data fetched with `kagglehub` (see `docs/DATA_LINKS.md`; cite the original publications, not the mirrors):

| Dataset | Role in the shipped FULL run |
|---|---|
| CICIDS2017 | flow table used for traffic-class calibration and attack parameters, cross-dataset study |
| InSDN | flow table (SDN-specific attacks): calibration, cross-dataset study |
| TON_IoT | flow table: calibration (incl. spoofing), cross-dataset study |
| Edge-IIoTset | **packet-level only**: used for the packet-size profile, not as a flow table |
| CIC-IoT-2023 | ingested, but rows are ~10-packet windows, not flows → excluded from per-flow calibration and the flow cross-dataset study |
| MQTT-IoT-IDS2020 | uploaded, **but no flow table could be built** (files lack a duration column) → not used; unauthorised-access parameters came from InSDN / TON_IoT |
| Azure Functions 2019 | benign workload shape for E12 |
| KDD CUP 99 | only for the HABCO re-implementation (E14), because that paper used it |

The `coap` class and the MQTT rate/duration are **assumed** (`calibration.json`, field `source`). `docs/DATA_LINKS.md` was written before the FULL run; its "Honest status" paragraph (slugs not opened from the build sandbox) is superseded by the table above.

## 11. Limitations (read before quoting a number)

1. **Energy is modelled, not measured.** Linear power model with assumed constants (5 / 15 W etc.); RAPL was unavailable on the run host. The post-hoc energy model changes 3 of 15 supported verdicts when the controller's power is varied by a factor of ten. Do not quote absolute joules.
2. **The cost of reactive rule installation is assumed**, and it is the dominant constant behind the size of the S2-over-S1 advantage (Morris / Sobol analysis in the paper).
3. **S1 is a reconstruction**: an earlier pipeline re-implemented inside this simulator, not that pipeline's original code.
4. **Simulator and emulation share an author**; independence between them is limited to code. The emulation has one switch, no capacity model for the server and was run by the AI assistant in a VM, not yet on the author's machine.
5. **Mininet disagrees with the simulator in five respects** (§8); the simulator is optimistic about hybrid mode.
6. E15–E18 are **post-hoc**. The ML result (§2) comes from them and should be read as exploratory.
7. The simulator generates rate-visible attacks only; a learned detector is not tested on attacks invisible in rate features.
8. Seeds are 101–130 (n = 30); pilot seeds 1–5 were used for development only and are not in the results.

## 12. Verification status — what was actually run

| Check | Where / by whom | Result |
|---|---|---|
| FULL simulation (E1–E18, 30 seeds) | author's hosted notebook runtime (Intel Xeon 2.2 GHz, RAPL unavailable; Python 3.13, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, simpy 4.1.2, xgboost 3.4.1, torch 2.14.1+cpu, stable-baselines3 2.9.2, scikit-learn 1.6.1) | produced the shipped CSVs |
| Mininet run (96 runs) | AI assistant's sandbox VM (§8) | 0 errors, M1–M9 hold |
| `reanalyze.py` on a clean virtual environment with the **run-host versions** (`requirements-reproduce.txt`: numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, Python 3.13) | packaging sandbox | **69 tables compared, 0 differ** |
| `reanalyze.py` with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 | same | **69 compared, 0 differ** |
| `reanalyze.py` with the newest versions pip gave on 2026-12-16 (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1) | same | **69 compared, 4 differ — only Wilcoxon p-value columns** (`p_w`, `p_holm_w` in `E1_paired`, `E4a_paired`; `p_w` in `HYPOTHESES`; `p_wilcoxon_descriptive` in `POST_effects`): 2–14 rows per column, p-values around 1e-6 (largest absolute change 1.9e-6; in two rows the p-value dropped from 1.7e-6 to 1.9e-9, the exact-test value, which suggests a different method branch). The `verdict` column is identical. Cause not isolated beyond the numpy / pandas version change. |
| `tests/run_tests.py` (golden 3,132 numbers / baselines / Sobol) | same | all PASS (8 s) |
| `tests/test_mininet_unit.py` | same | PASS |
| `p2_mininet.py analyze` on the shipped runs | same | regenerated `mininet_summary.csv` and `mininet_vs_simulator.csv` **byte-identical** in every environment tried; the PNG was byte-identical in one environment and differed in pixels (rendering / fonts) in another — same data, same layout |
| `paper/make_tables.py` | same | all 12 `.tex` tables identical to the shipped ones |
| `paper/make_figures.py` | same | runs; all 15 figures rebuilt. Several PNGs are not byte-identical to the shipped ones because the shipped ones were drawn with a house style that is not part of this repository (fonts / line weights differ slightly, data and layout are the same) |
| `make verify` on a fresh copy of the final folder, just before zipping | same | all files match `MANIFEST.sha256`, 0 problems |
| **Not tested** | — | re-simulation from scratch on another machine; Windows / macOS; Python ≠ 3.13; the GitHub Actions workflow (written, never run on GitHub); Mininet on the author's machine |

## 13. Citing this work

Please cite the paper (once published) and this repository; see `CITATION.cff`. Replace the placeholders `[Family name]`, `[Affiliation]` and `(link)` before publishing.

```bibtex
@misc{sdnfog_code_2026,
  author = {Mazen [Family name]},
  title  = {Hybrid rule installation and layered mitigation for energy-aware SDN-fog IoT security: code and results},
  year   = {2026},
  note   = {ORCID 0009-0001-9478-3901},
  url    = {(link)}
}
```

**Licence:** not chosen yet — see `LICENSE_CHOICE.md`.

**AI assistance.** The code, analysis scripts, notebook, this README and the Mininet runs were produced with the assistance of Claude (Anthropic) working from the author's specifications; the author's instructions fixed the questions, the pre-registration and the reporting rules (negative results are reported as found). [Author: confirm what you reviewed, and add the model/version, before publishing.]

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `make verify` reports `MISMATCH` | a file was edited or line endings were converted (Windows `autocrlf`); re-clone or `git config core.autocrlf false` |
| `ModuleNotFoundError: xgboost / torch / sklearn` | only needed to *re-simulate* S3 / S4b (level 2–3); `verify`, `reanalyze`, tables and Mininet analysis do not need them |
| `reanalyze` says `bench=NOT shipped (defaults)` | expected: the host micro-benchmark file is not shipped; the 69 tables still match |
| `reanalyze` reports a few `DIFFERS: ... p_w` lines | you probably have much newer numpy / pandas than the run host; install `requirements-reproduce.txt` in a fresh virtual environment and compare again (§12) |
| `veth: RTNETLINK answers: Operation not permitted` | your runtime forbids network namespaces (Colab does); use WSL2, a Linux VM or a machine with root |
| `ovs-vsctl: database connection failed` | start Open vSwitch: `sudo service openvswitch-switch start` |
| `make figures` looks slightly different from the PNGs in `paper/figures/` | style/fonts, see §12; numbers are identical |

---
*Generated with the repository's own scripts; numbers in §2 are read from the CSVs shipped under `results/`.*
