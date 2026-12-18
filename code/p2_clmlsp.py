"""p2_clmlsp.py -- the TESTABLE part of CL-MLSP, from the text of

    "CL-MLSP: A clustering-based, multi-layer secured, energy-aware routing protocol" (Microprocessors and Microsystems 90 (2022) 104504, doi:10.1016/j.micpro.2022.104504).

WHAT CL-MLSP IS: an AODV-based routing protocol for a mobile wireless sensor network, evaluated in NS-2.35 (100 nodes, 250 m range, 100 J, CBR traffic, random waypoint 0-30 m/s).
Nodes are clustered (k-means variants, Eq. 1-7) on energy, mobility and Hello-message distance; a cluster head is elected by a priority function; a node whose energy is
ABNORMAL for its cluster is treated as an attacker; packet-ID memory stops replays; traffic is protected by multi-layer AES (primary and secondary keys).

WHAT CAN AND CANNOT BE REPRODUCED (this is the honest boundary of the notebook)
  * NOT reproducible: the paper gives no detection threshold, no TPR / FPR, no code, undefined "security performance %", and its text disagrees with its own figures
    (energy in J in the text but W on the axes, 'nodes 1110-2260' against 100 nodes in Table 1, drop rates 83 / 91 / 6 % against 2-18 % in Fig. 9, 5 metrics announced, 4 numbers given).
    A numerical comparison with its tables is therefore impossible, and none is made.
  * NOT in this notebook: an AODV wireless sensor network (mobility, battery in a radio model, NS-2). The notebook is an SDN-Fog simulator; the sources of CL-MLSP do not exist for it.
  * TESTED here: the DETECTION IDEA -- unsupervised k-means clustering of node/flow behaviour, an abnormal member of a cluster is flagged. Applied to real SDN/IoT flow tables
    with the SAME protocol as the notebook's E5 xgboost study (train on A, threshold set on A's benign calibration split for FPR = 2 %, test within A and on every other dataset B).
    The mapping 'energy / mobility / Hello distance' -> 'duration, packets, bytes, packet rate, packet size' is ASSUMED: the paper's features do not exist in flow tables.
  * TESTED elsewhere (E8, sweep 'layers'): the COST of multi-layer AES, as L repeated AES passes (cycles per byte and handshake cycles multiplied by L). Linear by construction.

Models: 'kmeans-benign'  clusters benign flows only; score = distance to the nearest centroid divided by that cluster's radius (the analogue of 'abnormal energy for its cluster').
        'kmeans-mixture' clusters unlabelled benign + attack flows; a cluster is an attack cluster if most of its TRAINING flows are attacks (it uses labels, but only to name clusters).
        'iforest-benign' Isolation Forest on benign flows: a generic unsupervised reference that is not part of CL-MLSP.
k is not given in the paper: ASSUMED 4 (primary), with k in {2, 8} as a sensitivity check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import p2_data2 as D

PRIMARY_K = 4


class ClusterDetector:
    """Unsupervised-ish behavioural clustering detector (see module docstring). fit(X, y) with y used only by 'mixture' (to name clusters) and never by 'benign'."""

    def __init__(self, mode="benign", k=PRIMARY_K, seed=0):
        self.mode, self.k, self.seed = mode, int(k), int(seed)

    def fit(self, X, y):
        from sklearn.cluster import KMeans
        X = np.asarray(X, float)
        benign = X[y == 0]
        base = benign if self.mode in ("benign", "iforest") else X
        self.mu, self.sd = base.mean(0), base.std(0) + 1e-9
        Z = (base - self.mu) / self.sd
        if self.mode == "iforest":
            from sklearn.ensemble import IsolationForest
            self.m = IsolationForest(n_estimators=100, random_state=self.seed, n_jobs=1).fit(Z)
            return self
        k = int(max(1, min(self.k, len(Z) // 20)))
        self.km = KMeans(k, n_init=3, random_state=self.seed).fit(Z)
        d = self._dist(Z)
        lab = d.argmin(1)
        dn = d.min(1)
        self.radius = np.array([max(float(np.median(dn[lab == c])) if (lab == c).any() else 1.0, 1e-6) for c in range(k)])
        if self.mode == "mixture":
            ybase = y
            self.attack_cluster = np.array([float((ybase[lab == c] == 1).mean()) > 0.5 if (lab == c).any() else False for c in range(k)])
            if not self.attack_cluster.any() or self.attack_cluster.all():                 # degenerate: fall back to the benign-distance score
                self.attack_cluster = None
        return self

    def _dist(self, Z):
        C = self.km.cluster_centers_
        d2 = (Z ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2.0 * Z @ C.T
        return np.sqrt(np.maximum(d2, 0.0))

    def score(self, X):
        """Larger = more abnormal / attack-like."""
        Z = (np.asarray(X, float) - self.mu) / self.sd
        if self.mode == "iforest":
            return -self.m.score_samples(Z)
        d = self._dist(Z)
        if self.mode == "mixture" and self.attack_cluster is not None:
            return d[:, ~self.attack_cluster].min(1) / self.radius[~self.attack_cluster].mean() - d[:, self.attack_cluster].min(1) / self.radius[self.attack_cluster].mean()
        lab = d.argmin(1)
        return d.min(1) / self.radius[lab]

    def threshold(self, benign_X, fpr_target):
        return float(np.quantile(self.score(benign_X), 1.0 - fpr_target))


def model_specs(ks=(PRIMARY_K,)):
    """[(name, mode, k)] -- names carry k so that the CSV is self-describing."""
    out = []
    for k in ks:
        out += [(f"kmeans-benign-k{k}", "benign", k), (f"kmeans-mixture-k{k}", "mixture", k)]
    out.append(("iforest-benign", "iforest", 0))
    return out


def cluster_study(tables, usable=None, n_train=20_000, fpr_target=0.02, seed=0, ks=(PRIMARY_K,)):
    """Same protocol as p2_data2.flow_study (so the numbers sit next to the E5 xgboost rows): train on dataset A, threshold = benign-calibration quantile of A giving `fpr_target`,
    test on A's hold-out ('within') and on all of B != A ('cross'). One row per (train, test, model). Returns a DataFrame."""
    rng = np.random.default_rng(seed)
    names = [n for n in tables if (usable is None or n in usable)]
    specs = model_specs(ks)
    rows = []
    for a in names:
        ta = tables[a]
        idx = rng.permutation(len(ta))
        c1, c2 = int(0.5 * len(ta)), int(0.7 * len(ta))
        tr_all, cal_all, ho = ta.iloc[idx[:c1]], ta.iloc[idx[c1:c2]], ta.iloc[idx[c2:]]
        tr = D._bal(tr_all, n_train, rng)
        calib = cal_all[cal_all.label == 0]
        if tr is None or len(calib) < 100:
            continue
        Xtr, ytr = D._feat(tr), tr.label.to_numpy()
        Xcal = D._feat(calib.sample(min(len(calib), 20_000), random_state=seed))
        fitted = {}
        for nm, mode, k in specs:
            det = ClusterDetector(mode, k, seed).fit(Xtr, ytr)
            fitted[nm] = (det, det.threshold(Xcal, fpr_target), mode, k)
        for b in names:
            te_all = ho if b == a else tables[b]
            te = D._bal(te_all, 40_000, rng)
            if te is None:
                continue
            Xte, yte = D._feat(te), te.label.to_numpy()
            for nm, (det, theta, mode, k) in fitted.items():
                sc = det.score(Xte)
                rows.append(dict(train=a, test=b, setting="within" if a == b else "cross", model=nm, family_of_model=mode, k=k, n_test=len(yte), seed=int(seed),
                                 **D._metrics(yte, sc > theta, sc)))
    return pd.DataFrame(rows)
