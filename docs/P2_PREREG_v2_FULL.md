PAPER 2 -- PRE-REGISTRATION OF HYPOTHESES (v2)
written for mode=FULL, seeds=101..130 (n=30), T=240.0 s

Seeds: QUICK 1..5 are PILOT seeds (the engine/detector designs were looked at on them); FULL uses seeds 101..130 that were never run before this file was written. No hypothesis, metric, direction or threshold may be changed after the FULL run starts; a deviation must be reported as such. H3b, H4 are two-sided / descriptive by design. Verdicts are produced mechanically by analyze().

id | experiment | statement | metric | expected direction | test
H1a | E1 | Hybrid mode has lower controller CPU p95 than reactive mode under a spoofed flood | ctrl_cpu_p95 | lower | paired t over seeds, Holm x2
H1b | E1 | Hybrid mode has higher benign goodput than reactive mode under a spoofed flood | goodput | higher | paired t over seeds, Holm x2
H1c | E1u | Hybrid mode has lower controller CPU p95 than reactive mode under a port scan (unauthorised access) | ctrl_cpu_p95 | lower | paired t, Holm x2
H1d | E1u | Hybrid mode lets less brute-force traffic through than proactive mode | attack_pass | lower | paired t, Holm x2
H2 | E2 | Layered mitigation has lower log10 EDSP than uniform drop (hybrid; spoofed, botnet, pulsing) | edsp | lower | paired t on log10, Holm x3
H2b | E2b | A standing guard meter (2x) lowers log10 EDSP (hybrid; spoofed, botnet, pulsing) | edsp | lower | paired t on log10, Holm x3
H3a | E4a | S2 (SDN-native, no ML) has lower log10 EDSP than S1 (Paper-1-like), per scenario (8) | edsp | lower | paired t on log10, Holm x8
H3b | E4a | S3 (SDN + ML) vs S2: is there a detectable ML gain on log10 EDSP, per scenario (8) | edsp | two-sided | paired t, Holm x8; two-sided
H4 | E4b | Shapley effect of each ML component on -log10 EDSP (ALL@1.0 and ALL@0.15) | edsp | two-sided | bootstrap CI excludes 0
H5 | E6 | The S2 < S1 conclusion survives the swept assumed parameters | edsp | lower | >= 90 % of sensitivity cells significantly better
H7a | E7 | On mixed fleets, capacity-proportional load balancing needs less energy per delivered bit than equal split (normal traffic) | E_per_bit_nJ | lower | paired t on log10, Holm x3
H7b | E7 | On mixed fleets, efficiency-first node activation needs less energy per bit than worst-first activation (normal traffic) | E_per_bit_nJ | lower | paired t on log10, Holm x3
H7c | E7 | Prefix (efficiency-ordered) activation is within 1 % of the brute-force 2^N optimum EDP at >= 95 % of the load points | ratio | two-sided | descriptive threshold
H8a | E8 | Crypto energy ordering on the calibrated mix (gamma 0.3): software AES > ChaCha20 > hardware AES | E_fog_dyn_cry | higher | paired t, Holm x2
H8b | E8 | With software AES the RELATIVE crypto overhead (E_crypto / E_rest) is larger for video than for telemetry traffic | crypto_overhead | higher | paired t
H9a | E9 | A detector lowers the attack-attributable energy E_att relative to no detector (hybrid, strong attacks), per scenario x detector (rule, xgb, trust) | E_att_J | lower | paired t, Holm x18
H9b | E9 | The defence overhead share E_def / E_total stays below 10 % for every detector | def_share | lower | upper 95 % CI < 0.10
H10 | E10 | A detector run at an operating point measured on ANOTHER dataset (cross) yields higher log10 EDSP than at its own dataset's point (within) | log10_edsp | higher | paired t, Holm over datasets
H11a | E11 | Adaptive polling detects attacks sooner than fixed 2 s polling | det_delay_s | lower | paired t, Holm x4
H11b | E11 | Adaptive polling costs less controller CPU than fixed 0.5 s polling | ctrl_cpu_mean | lower | paired t, Holm x4
H12 | E12 | The S2 < S1 EDSP conclusion also holds under the Azure Functions workloads | edsp | lower | >= 90 % of workload x scenario cells significantly better
H13 | E5 | A flow detector calibrated on dataset A has a HIGHER false-positive rate on dataset B than on A (>= 75 % of ordered pairs) | fpr | higher | descriptive threshold on pairs
H14a | E13 | Under identity spoofing (hybrid, nominal level) layered mitigation (per-port ACL) lowers the share of benign packets lost to forged bindings relative to no mitigation | loss_poison | lower | paired t, Holm x4 (H14a,b,c,f)
H14b | E13 | Under identity spoofing (layered mitigation, nominal level) the hybrid mode has lower controller CPU p95 than the reactive mode | ctrl_cpu_p95 | lower | paired t, Holm x4 (H14a,b,c,f)
H14c | E13 | Under identity spoofing (layered mitigation, nominal level) the proactive mode loses MORE benign packets to forged bindings than the hybrid mode (it has no per-source visibility) | loss_poison | higher | paired t, Holm x4 (H14a,b,c,f)
H14d | E13 | H14a survives the swept assumed poisoning constants (poison_max x binding ttl, 9 cells) | loss_poison | lower | >= 90 % of sensitivity cells significantly better
H14e | E13 | The learned / sequential detectors, trained WITHOUT identity spoofing, still detect it (per-detector median window TPR >= 0.5, nominal level) | tpr | two-sided | descriptive threshold: all three detectors
H14f | E13 | S2 (SDN-native, no ML) has lower log10 EDSP than S1 (Paper-1-like) under identity spoofing | edsp | lower | paired t on log10, Holm x4 (H14a,b,c,f)
H15a | E14 | HABCO (ABC mapping -> ACO feature selection) has higher test F1 than ACO alone on the original features, equal evaluation budget (KDD CUP 99) | f1 | higher | paired t over seeds, Holm x4 (H15a-d)
H15b | E14 | HABCO has higher test F1 than ABC alone (mapping only, no feature subset search), equal budget (KDD CUP 99) | f1 | higher | paired t over seeds, Holm x4 (H15a-d)
H15c | E14 | HABCO has higher test F1 than a generic GA wrapper, equal budget (KDD CUP 99) | f1 | higher | paired t over seeds, Holm x4 (H15a-d)
H15d | E14 | HABCO has higher test F1 than using all original features (KDD CUP 99) | f1 | higher | paired t over seeds, Holm x4 (H15a-d)
H15e | E14 | HABCO has the best mean test F1 of {all, MI top-k, GA, ACO-only, ABC-only, HABCO} in at least 6 of 7 classifier analogues (KDD CUP 99) | f1 | two-sided | descriptive threshold: >= 6/7 of the classifiers run
H15f | E14 | Fewer than half of the features HABCO selects can be computed from OpenFlow-observable counters alone (median over datasets x seeds x classifiers) | obs_share | lower | descriptive threshold: median < 0.5
H15g | E14 | The CL-MLSP-style k-means detector (benign clusters, k=4, threshold fixed on its own dataset at FPR 2 %) keeps TPR >= 0.5 on at least 50 % of the ordered CROSS-dataset pairs | tpr | two-sided | descriptive threshold on pairs
H15h | E14 | The same detector has a HIGHER false-positive rate on another dataset than on its own in at least 75 % of the ordered pairs | fpr | higher | descriptive threshold on pairs

Common rules: paired over seeds; paired t is the primary test, Wilcoxon is reported; alpha = 0.05 after Holm within the family; 'SUPPORTED' needs p_holm < 0.05 AND the predicted sign; a significant opposite sign is reported as OPPOSITE; otherwise INCONCLUSIVE.