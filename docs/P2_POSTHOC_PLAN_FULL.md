written 2026-12-14 22:31:26
PAPER 2 -- POST-HOC ANALYSIS PLAN (v5)    mode=FULL
====================================================================================================
STATUS: POST-HOC / EXPLORATORY.  The pre-registered programme (E1-E14, hypotheses H1-H15 in P2_PREREG_v2_<MODE>.md) was run and READ before anything in this
file was designed.  Nothing below is pre-registered in the strict sense.  What this file does is fix, BEFORE E15-E18 produce a single row: the systems, the parameter
ranges, the seeds, the decision rules and the exact code (SHA-256).  The verdicts are then produced by code (posthoc_verdicts) and cannot be adjusted by hand.
Whatever the verdicts are -- including 'ML GAIN DOES NOT SURVIVE' or 'NOT SUPPORTED' -- they are reported as they come out.

Why these analyses (what a sceptical reviewer would ask of the FULL results):
  PH1/PH2  Is the ML gain real, or only the gain over an analytic policy left with a 15 % safety margin?  Is S4 really an upper bound of S3 (it keeps the analytic orchestration)?
  PH3      Which component of the SDN-native design (mode, mitigation, guard) carries the gain, in the same ML stack?
  PH4      Is S2 better than a per-source rate limiter / a token bucket, or only better than uniform dropping?
  PH5      Does 'S2 beats S1' depend on the ASSUMED constants (install latency, capacities, power numbers ...)?  A grid of x0.1/x10 on one constant at a time cannot say; a joint distribution over plausible ranges can.

STATE OF THE DISK WHEN THIS PLAN WAS WRITTEN
  E1.csv: present, rows=720, modified 2026-12-13 13:57:57
  E10.csv: present, rows=1620, modified 2026-12-13 15:55:13
  E11.csv: present, rows=1920, modified 2026-12-13 16:04:55
  E12.csv: present, rows=1920, modified 2026-12-13 16:15:05
  E13.csv: present, rows=2610, modified 2026-12-13 16:26:16
  E14_habco.csv: present, rows=1680, modified 2026-12-14 22:30:34
  E2.csv: present, rows=2520, modified 2026-12-13 14:09:04
  E2b.csv: present, rows=1920, modified 2026-12-13 14:18:04
  E3.csv: present, rows=1680, modified 2026-12-13 14:26:21
  E4a.csv: present, rows=1440, modified 2026-12-13 14:33:34
  E4b.csv: present, rows=4200, modified 2026-12-13 14:53:48
  E5_cross_dataset.csv: present, rows=18, modified 2026-12-13 13:33:49
  E6.csv: present, rows=2400, modified 2026-12-13 15:06:34
  E7.csv: present, rows=2520, modified 2026-12-13 15:18:25
  E8.csv: present, rows=2490, modified 2026-12-13 15:28:59
  E9.csv: present, rows=4320, modified 2026-12-13 15:48:33
  No E15-E18 result file existed (checked on disk): the plan precedes these results.  E1-E14 results DID exist (listed above).

CODE FIXED BY THIS PLAN (SHA-256)
  p2_post.py: 3b76b5e85f53ac222fb411b3265e443eee085b19e87b3ffac0ca2052a00a8182
  p2_engine.py: d4600dca03e6205cea3f5c14b66747093cd9693deee8b10142431fe014a55fbf
  p2_exp.py: eb67fb5bf117ce51509a30d1a2b78374af9bfbbb00e953f557bd19d2c7306189
  main pre-registration file: f9aaa3080829be6d8ed16188faec627770e4f8f1b5bad6f5cb4d0ac4f9c9c270

SEEDS: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130]   T = 240.0 s   (the same seeds as E1-E14; E17/E18 use ONE seed per design row, common across the two systems compared)

E15  CONTROLS (same 8 scenarios, all seeds)
  S2b_margin0: {"detector": "rule", "forecaster": "ewma", "guard_k": 2.0, "margin": 0.0, "mitigation": "layered", "mode": "hybrid", "node_policy": "analytic"}
  S2b_margin05: {"detector": "rule", "forecaster": "ewma", "guard_k": 2.0, "margin": 0.05, "mitigation": "layered", "mode": "hybrid", "node_policy": "analytic"}
  S4b_oracle_ml: {"detector": "none", "forecaster": "lstm", "guard_k": 0.0, "mitigation": "oracle", "mode": "hybrid", "node_policy": "ppo"}
  MX_reactive_uniform_g2: {"detector": "xgb", "forecaster": "lstm", "guard_k": 2.0, "mitigation": "uniform", "mode": "reactive", "node_policy": "ppo"}
  MX_reactive_layered_g0: {"detector": "xgb", "forecaster": "lstm", "guard_k": 0.0, "mitigation": "layered", "mode": "reactive", "node_policy": "ppo"}
  MX_reactive_layered_g2: {"detector": "xgb", "forecaster": "lstm", "guard_k": 2.0, "mitigation": "layered", "mode": "reactive", "node_policy": "ppo"}
  MX_hybrid_uniform_g0: {"detector": "xgb", "forecaster": "lstm", "guard_k": 0.0, "mitigation": "uniform", "mode": "hybrid", "node_policy": "ppo"}
  MX_hybrid_uniform_g2: {"detector": "xgb", "forecaster": "lstm", "guard_k": 2.0, "mitigation": "uniform", "mode": "hybrid", "node_policy": "ppo"}
  MX_hybrid_layered_g0: {"detector": "xgb", "forecaster": "lstm", "guard_k": 0.0, "mitigation": "layered", "mode": "hybrid", "node_policy": "ppo"}
  S1 and S3 are cells of the 2 x 2 x 2 matrix {reactive,hybrid} x {uniform,layered} x {guard 0, 2} (ML stack XGBoost + PPO + LSTM); they are READ from E4a, not recomputed.

E16  STRONGER BASELINES (non-ML control plane of S2: rule detector, analytic orchestration, EWMA)
  B_reactive_rl1: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "reactive", "node_policy": "analytic", "rl_mult": 1.0}
  B_reactive_rl4: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "reactive", "node_policy": "analytic", "rl_mult": 4.0}
  B_reactive_tb1.5: {"detector": "none", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "none", "mode": "reactive", "node_policy": "analytic", "tb_k": 1.5}
  B_reactive_tb3: {"detector": "none", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "none", "mode": "reactive", "node_policy": "analytic", "tb_k": 3.0}
  B_reactive_rl4_tb3: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "reactive", "node_policy": "analytic", "rl_mult": 4.0, "tb_k": 3.0}
  B_hybrid_rl1: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "hybrid", "node_policy": "analytic", "rl_mult": 1.0}
  B_hybrid_rl4: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "hybrid", "node_policy": "analytic", "rl_mult": 4.0}
  B_hybrid_tb1.5: {"detector": "none", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "none", "mode": "hybrid", "node_policy": "analytic", "tb_k": 1.5}
  B_hybrid_tb3: {"detector": "none", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "none", "mode": "hybrid", "node_policy": "analytic", "tb_k": 3.0}
  B_hybrid_rl4_tb3: {"detector": "rule", "forecaster": "ewma", "guard_k": 0.0, "mitigation": "ratelimit", "mode": "hybrid", "node_policy": "analytic", "rl_mult": 4.0, "tb_k": 3.0}
  ratelimit = per-source limiter at rl_mult x the per-device share of the live-flow load (blind to spoofed sources by construction); tb_k = standing per-class token bucket at tb_k x the live-service rate with 1 s depth.  Both are implemented in p2_engine.py; with the options off, the engine reproduces the old results bit-for-bit (tests/test_regression.py).

E17 / E18  GLOBAL SENSITIVITY   design: Saltelli (A, B, AB_i; N=64) from a scrambled Sobol' sequence + Morris trajectories (r=10, 4 levels), scenarios: normal, flash_crowd, ddos_spoofed, ddos_botnet, ddos_pulsing, ddos_randport, unauth_bruteforce, unauth_scan
  E17 'architecture twin': S1n (reactive, uniform drop, rule detector, analytic orchestration, EWMA, no guard) vs S2, ALL constants below varied jointly.
  E18 'ML systems': S1 (XGBoost + PPO + LSTM trained ONCE at the nominal constants) vs S2, only the constants marked ML-safe are varied; everything the learned components were trained against is held at nominal (otherwise the experiment would measure the retraining gap, not the architecture).
  Y = mean over scenarios of log10(EDSP_S2 / EDSP_comparator);  P(S2 better) = share of design points with ratio < 1 (per scenario, and in ALL scenarios at once), CI = bootstrap over Saltelli rows.
  THE RANGES BELOW ARE THE AUTHOR'S JUDGEMENT ('plausible but unknown'), NOT DATA.  A different reader may choose other ranges; the conclusion is conditional on these.
  name | low | high | scale | nominal | ML-safe (varied in E18)
  t_install | 0.005 | 0.2 | log | 0.02 | yes
  rtt | 0.0005 | 0.01 | log | 0.002 | no
  t_wake | 0.5 | 10 | log | 2 | no
  mu_c | 2000 | 12000 | log | 6000 | no
  pin_cap | 1000 | 10000 | log | 4000 | no
  buf_c | 750 | 6000 | log | 3000 | no
  sample_rate | 0.01 | 0.2 | log | 0.05 | no
  punt_meter | 600 | 9600 | log | 2400 | no
  K | 4000 | 64000 | log | 16000 | no
  tau_idle | 2.5 | 20 | log | 10 | no
  poll | 0.5 | 10 | log | 2 | no
  mod_rate | 500 | 8000 | log | 2000 | yes
  uniform_f | 0.3 | 0.9 | lin | 0.7 | yes
  meter_k | 1.1 | 3 | lin | 1.5 | yes
  guard_k | 1.2 | 4 | lin | 2 | yes
  margin | 0 | 0.5 | lin | 0.15 | yes
  atk_mult | 0.25 | 1.5 | log | 1 | yes
  n_bots | 10 | 200 | log | 50 | yes
  flash_mult | 1.2 | 4 | lin | 2 | yes
  cap_mult | 0.6 | 1.6 | log | 1 | no
  p_idle | 2.5 | 10 | log | 5 | no
  pmax_ratio | 1.5 | 6 | log | 3 | no
  p_sleep | 0.1 | 1.5 | log | 0.5 | no

DECISION RULES (applied by posthoc_verdicts; seed-level paired contrasts, percentile bootstrap 95 % CIs; the Wilcoxon p-values in the tables are descriptive only)
  'majority of scenarios' = at least 6 of 8.   Robust scenario: P(S2 better) >= 0.95 and the lower CI end >= 0.9.   FRAGILE: any scenario with P < 0.75.
  PH1: The ML orchestration gain of S3 survives against a TUNED non-ML policy (S2b, analytic margin 0): geometric-mean EDSP ratio S3/S2b, 95% bootstrap CI below 1 in >= 6 of 8 scenarios.
  PH2: S4 (oracle mitigation + analytic orchestration) is NOT an upper bound of S3 (S3 significantly better than S4 in >= 1 scenario), while S4b (oracle + PPO/LSTM) is (S3 significantly better than S4b in 0 scenarios).
  PH3a: Hybrid rule installation lowers EDSP in the 2x2x2 ML-stack matrix (main effect CI below 0 in >= 6 of 8 scenarios).
  PH3b: Layered mitigation lowers EDSP in the matrix (main effect CI below 0 in >= 6 of 8 scenarios).
  PH3c: The standing guard meter lowers EDSP in the matrix (main effect CI below 0 in >= 6 of 8 scenarios).
  PH4: S2 beats the strengthened baselines: against the BEST (lowest mean EDSP, chosen on the same seeds = optimistic for the baseline) of the E16 + E2 baselines, S2/best has its CI below 1 in >= 6 of 8 scenarios.
  PH5A: Architecture twin (S2 vs S1n, every assumed constant varied jointly): P(S2 EDSP < S1n EDSP) >= 0.95 with CI lower end >= 0.90 in every scenario (FRAGILE if any scenario < 0.75).
  PH5B: ML systems (S2 vs S1 as trained at nominal constants, ML-safe constants varied): same rule as PH5A.

WHAT THIS PLAN CANNOT DO
  * Seeds of a simulator are not a sample of a population.  A bootstrap CI over seeds quantifies the Monte-Carlo noise of THIS model, not the distance to a real testbed.
  * 'S1' is a RECONSTRUCTION of the Paper-1 pipeline (uniform dropping, XGBoost, PPO, LSTM) inside this simulator, not Paper 1's testbed.
  * The Mininet / Open vSwitch validation (p2_mininet.py) is a separate, qualitative check of the control-plane mechanisms; it does not validate absolute numbers.
  * No hypothesis, rule, range, seed or threshold above may be changed after E15-E18 have produced rows; if something must change, write a NEW dated plan and say so.
