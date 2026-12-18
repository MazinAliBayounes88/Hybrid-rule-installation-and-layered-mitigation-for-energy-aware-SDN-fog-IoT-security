"""p2_habco.py -- HABCO (Hybrid Ant-Bee Colony Optimisation feature selection), implemented from the TEXT of

    A. K. Sangaiah, A. Javadpour, F. Ja'fari, P. Pinto, W. Zhang, S. Balasubramanian,
    "A hybrid heuristics artificial intelligence feature selection for intrusion detection classifiers in cloud of things",
    Cluster Computing 26, 599-612 (2023), doi:10.1007/s10586-022-03629-9.

This module is a REIMPLEMENTATION from the paper's description. No code or data of the authors was available, so it is NOT guaranteed to be identical to theirs.

WHAT THE PAPER SPECIFIES (and what is implemented here)
  * Problem (Sec. 3.1): features are split into NUMERIC and NON-NUMERIC (string) ones; a record is mapped to a smaller space.
  * Phase 1, ABC (Sec. 3.2 Eq. 1-3, Sec. 3.3): a candidate is a mapping matrix M x D (M numeric features, D <= M, entries in [-1, 1]) flattened row by row;
    the numeric features are multiplied by it. Employed bees: v_ij = x_ij + phi_ij (x_ij - x_kj), phi in [-1, 1], greedy selection; fitness transform
    1/(1+f) (Eq. 2); onlooker bees choose a source by roulette on fit_i / sum(fit) (Eq. 3); scouts replace an abandoned source by x_i = l + rand (u - l) (Eq. 1).
    The fitness of a candidate is the F1 of a classifier trained on part of the training data and measured on another part (Sec. 4.2).
  * Hand-over (Fig. 3A and the text of Sec. 3.3): the best half of the ABC population plus some random maps are the primary population of the second phase;
    every map is one independent ant set.
  * Phase 2, ACO (Eq. 4-7, 11, Fig. 5): the feature set F = (D mapped numeric features) + (all non-numeric features) is searched on a state graph. A state is the set of
    labels on the path from the root; there are ordinary edges (include the next feature) and dashed edges that jump over a feature (leave it out), so that no feature
    is excluded for good. Pheromone starts at 1; the cost of a solution is based on the accuracy / F1 of the selected features; evaporation (1-rho) and deposit
    Q / L_k (Eq. 11).

WHAT THE PAPER DOES NOT SPECIFY (ASSUMED here; every one is a field of HabcoConfig, is written next to the results and the sensitive ones are varied)
  population / ant counts, abandonment limit, number of cycles / iterations, alpha, beta, rho, Q, the heuristic information eta, D, the share of the budget of each phase,
  the numeric pre-processing, the encoding of string features, the train / validation / test split, the KDD CUP 99 subset (10 % file, duplicates, sample size),
  the hyper-parameters of the seven classifiers and the exact meaning of the 'dashed' edges.  eta = 1 (uniform) is used because the paper defines none.

NOT IMPLEMENTED
  * Eq. 8-10 (a 'Vc(I_ij)' variance over an image-like matrix) read like an ant-colony image-edge formulation; the paper does not say how they apply to features.
  * The seven classifiers of Table 2 are WEKA classifiers. The analogues below keep the role and the main mechanism, NOT the exact Weka code:
      NB      GaussianNB                         RBFN   k-means centres per class + Gaussian basis + logistic regression
      KNN     k = 3 on standardised features     CVR    one regression tree per class (Weka uses M5P model trees)
      HyperP  HyperPipes (exact: per-class min/max boxes, most attributes inside wins)
      NBTree  shallow tree with Naive-Bayes leaves (no Weka utility-based split search)
      JRip    a depth-limited tree read as a rule set  (NOT the RIPPER sequential-covering algorithm)
  * The competitor methods of Table 3 (BHSVM, IDSML, DLIDS, HCRNNIDS, SVMTHIDS, ANNIDS, GAPSAIDS) are not re-implemented. A generic GA wrapper stands in for the
    GA-based family; ABC-only and ACO-only (the two halves of HABCO) test the paper's central claim that the HYBRID helps.

The numbers the paper prints (Table 3) are kept in PAPER_TABLE3 as printed, together with a check of its own claims, so that nothing is compared silently.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd

PAPER_CLASSIFIERS = ("NB", "RBFN", "KNN", "CVR", "HyperP", "NBTree", "JRip")

# ------------------------------------------------------------------------------------------------ the paper's own numbers (Table 3, p. 609, as printed)
PAPER_TABLE3 = {
    "HABCO":    [90.0193, 90.1905, 90.4468, 90.6535, 90.2761, 90.4864, 90.7348],
    "BHSVM":    [89.2897, 89.2193, 90.3414, 90.2765, 89.3050, 89.9119, 89.3531],
    "IDSML":    [89.9341, 89.4597, 89.1215, 90.7327, 90.9252, 89.2215, 90.1939],
    "DLIDS":    [85.1322, 88.0665, 86.0591, 86.0481, 87.0004, 85.2345, 86.2484],
    "HCRNNIDS": [90.1351, 89.8734, 90.8431, 90.0797, 90.0847, 90.2863, 90.2418],
    "SVMTHIDS": [88.0046, 88.0918, 89.7762, 89.9145, 89.5203, 88.6017, 88.0867],
    "ANNIDS":   [83.6013, 80.3762, 82.6544, 80.6765, 81.0081, 81.8673, 80.5077],
    "GAPSAIDS": [89.0602, 89.0063, 89.2365, 89.0273, 89.2451, 89.2587, 89.1389],
}
# improvements quoted in the paper's conclusion (p. 609), in the order BHSVM, IDSML, DLIDS, HCRNNIDS, SVMTHIDS, ANNIDS, GAPSAIDS
PAPER_CLAIMED_GAIN_PCT = {"BHSVM": 3.4, "IDSML": 4.1, "DLIDS": 3.4, "HCRNNIDS": 4.63, "SVMTHIDS": 3.16, "ANNIDS": 4.14, "GAPSAIDS": 2.87}


def paper_table3_check():
    """Recompute, from Table 3 as printed, the gain of HABCO over each competitor and in how many classifier columns HABCO is the best.
    Returns (per-competitor DataFrame, per-classifier DataFrame)."""
    df = pd.DataFrame(PAPER_TABLE3, index=PAPER_CLASSIFIERS).T
    rows = []
    for m in df.index[1:]:
        d = df.loc["HABCO"] - df.loc[m]
        rows.append(dict(competitor=m, mean_gain_points=float(d.mean()), mean_gain_relative_pct=float((d / df.loc[m]).mean() * 100), columns_habco_wins=int((d > 0).sum()),
                         gain_claimed_in_conclusion_pct=PAPER_CLAIMED_GAIN_PCT[m]))
    per_clf = []
    for c in PAPER_CLASSIFIERS:
        s = df[c].sort_values(ascending=False)
        per_clf.append(dict(classifier=c, best_method=s.index[0], best_acc=float(s.iloc[0]), habco_acc=float(df.loc["HABCO", c]), habco_rank=int(list(s.index).index("HABCO") + 1),
                            margin_best_vs_second=float(s.iloc[0] - s.iloc[1])))
    return pd.DataFrame(rows), pd.DataFrame(per_clf)


# ------------------------------------------------------------------------------------------------ configuration (every ASSUMED value is here)
@dataclasses.dataclass
class HabcoConfig:
    budget: int = 300           # classifier fits per search method (equal for HABCO and every search baseline)                         ASSUMED
    d_frac: float = 0.5         # D = max(2, round(d_frac * M)) mapped features (paper: D <= M, value not given)                       ASSUMED
    sn: int = 6                 # ABC food sources                                                                                      ASSUMED
    limit: int = 4              # ABC abandonment limit (trials)                                                                        ASSUMED
    dims_per_move: int = 1      # Eq. 1 changes ONE dimension j per move (paper); 'habco_wide' uses 10 % of the dimensions
    n_random_maps: int = 1      # random maps added to the best half of the ABC population (Fig. 3A)                                  ASSUMED
    top_frac: float = 0.5       # 'half of the best answers' (Fig. 3A)
    n_ants: int = 6             # ants per iteration and ant set                                                                         ASSUMED
    alpha: float = 1.0          # Eq. 4/6/7 exponent of the pheromone                                                                    ASSUMED
    rho: float = 0.3            # evaporation (Eq. 5/11)                                                                                  ASSUMED
    q: float = 1.0              # deposit constant Q                                                                                      ASSUMED
    cost_floor: float = 0.02    # L_k = max(1 - F1, cost_floor) so one perfect ant cannot deposit an unbounded amount                    ASSUMED
    abc_share: float = 0.4      # share of the budget spent in the ABC phase                                                              ASSUMED
    fit_rows: int = 1500        # rows used to train the classifier inside the wrapper                                                   ASSUMED
    val_rows: int = 800         # rows used to measure its F1 inside the wrapper                                                         ASSUMED
    final_fit_rows: int = 4000  # rows used to train the final classifier on the training part                                          ASSUMED
    ga_pop: int = 12            # generic GA wrapper baseline: population                                                                ASSUMED

    @staticmethod
    def for_mode(mode):
        if mode == "TEST":
            return HabcoConfig(budget=36, sn=4, limit=3, n_ants=4, fit_rows=500, val_rows=300, final_fit_rows=800, ga_pop=6)
        if mode == "QUICK":
            return HabcoConfig(budget=120, fit_rows=1000, val_rows=600, final_fit_rows=2500, ga_pop=8)
        return HabcoConfig()

    def to_dict(self):
        return dataclasses.asdict(self)

    def digest(self):
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:10]


def _seed_of(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------------------------------ the seven classifier analogues (Table 2 of the paper)
class _Base:
    def __init__(self, seed=0):
        self.seed = int(seed)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self._const = self.classes_[0] if len(self.classes_) == 1 else None
        if self._const is None:
            self._fit(np.asarray(X, np.float32), y)
        return self

    def predict(self, X):
        if self._const is not None:
            return np.full(len(X), self._const)
        return self._predict(np.asarray(X, np.float32))


class NB(_Base):
    def _fit(self, X, y):
        from sklearn.naive_bayes import GaussianNB
        self.m = GaussianNB(var_smoothing=1e-6).fit(X, y)

    def _predict(self, X):
        return self.m.predict(X)


class KNN3(_Base):
    def _fit(self, X, y):
        from sklearn.neighbors import KNeighborsClassifier
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.m = KNeighborsClassifier(3).fit((X - self.mu) / self.sd, y)

    def _predict(self, X):
        return self.m.predict((X - self.mu) / self.sd)


class RBFN(_Base):
    """k-means centres (k per class), Gaussian basis functions with one shared width, normalised, logistic regression on top."""
    k_per_class = 2

    def _fit(self, X, y):
        from sklearn.cluster import KMeans
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        C = []
        for c in self.classes_:
            Zc = Z[y == c]
            k = int(min(self.k_per_class, len(Zc)))
            C.append(KMeans(k, n_init=1, max_iter=25, random_state=self.seed).fit(Zc).cluster_centers_)
        self.C = np.vstack(C).astype(np.float32)
        if len(self.C) > 1:
            d = np.sqrt(np.maximum(((self.C[:, None, :] - self.C[None, :, :]) ** 2).sum(-1), 0))
            np.fill_diagonal(d, np.inf)
            self.sig = float(max(np.mean(d.min(1)), 1e-3))
        else:
            self.sig = 1.0
        self.lr = LogisticRegression(max_iter=200, C=10.0).fit(self._H(Z), y)

    def _H(self, Z):
        d2 = (Z ** 2).sum(1)[:, None] + (self.C ** 2).sum(1)[None, :] - 2.0 * Z @ self.C.T
        H = np.exp(-np.maximum(d2, 0) / (2.0 * self.sig ** 2))
        return H / (H.sum(1, keepdims=True) + 1e-12)

    def _predict(self, X):
        return self.lr.predict(self._H((X - self.mu) / self.sd))


class CVR(_Base):
    """Classification via regression: one regression tree per class on the 0/1 indicator; the class with the largest output wins (Weka uses M5P trees)."""

    def _fit(self, X, y):
        from sklearn.tree import DecisionTreeRegressor
        self.ms = [DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=self.seed).fit(X, (y == c).astype(np.float32)) for c in self.classes_]

    def _predict(self, X):
        return self.classes_[np.column_stack([m.predict(X) for m in self.ms]).argmax(1)]


class HyperP(_Base):
    """HyperPipes: per class and attribute the [min, max] seen in training; the class whose pipe contains the most attribute values wins."""

    def _fit(self, X, y):
        self.lo = np.stack([X[y == c].min(0) for c in self.classes_])
        self.hi = np.stack([X[y == c].max(0) for c in self.classes_])

    def _predict(self, X):
        cnt = np.stack([((X >= self.lo[i] - 1e-9) & (X <= self.hi[i] + 1e-9)).sum(1) for i in range(len(self.classes_))], axis=1)
        return self.classes_[cnt.argmax(1)]


class NBTree(_Base):
    """A shallow decision tree whose leaves hold Naive-Bayes models (the idea of NBTree; no utility-based split search)."""

    def _fit(self, X, y):
        from sklearn.naive_bayes import GaussianNB
        from sklearn.tree import DecisionTreeClassifier
        n = len(y)
        self.t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, n // 40), random_state=self.seed).fit(X, y)
        leaf = self.t.apply(X)
        self.leaf = {}
        for l in np.unique(leaf):
            idx = leaf == l
            u = np.unique(y[idx])
            self.leaf[int(l)] = u[0] if len(u) == 1 else GaussianNB(var_smoothing=1e-6).fit(X[idx], y[idx])

    def _predict(self, X):
        leaf = self.t.apply(X)
        out = np.empty(len(X), dtype=self.classes_.dtype)
        for l in np.unique(leaf):
            idx = leaf == l
            m = self.leaf.get(int(l), self.classes_[0])
            out[idx] = m.predict(X[idx]) if hasattr(m, "predict") else m
        return out


class JRipAnalog(_Base):
    """A depth-limited decision tree read as a rule set (each leaf is one rule). This is NOT RIPPER / JRip."""

    def _fit(self, X, y):
        from sklearn.tree import DecisionTreeClassifier
        self.t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=self.seed).fit(X, y)

    def _predict(self, X):
        return self.t.predict(X)


CLASSIFIERS = {"NB": NB, "RBFN": RBFN, "KNN": KNN3, "CVR": CVR, "HyperP": HyperP, "NBTree": NBTree, "JRip": JRipAnalog}
ANALOGUE_OF = {"NB": "Weka NaiveBayes", "RBFN": "Weka RBFNetwork", "KNN": "Weka IBk (k=3)", "CVR": "Weka ClassificationViaRegression (M5P trees replaced by regression trees)",
               "HyperP": "Weka HyperPipes (same mechanism)", "NBTree": "Weka NBTree (simplified)", "JRip": "Weka JRip (NOT RIPPER: a depth-4 tree read as rules)"}


def make_clf(name, seed=0):
    return CLASSIFIERS[name](seed)


# ------------------------------------------------------------------------------------------------ data preparation
def split_columns(df, skip=()):
    """(numeric columns, nominal columns). Constant columns are dropped; nominal = object / category columns with 2..200 levels."""
    num, nom = [], []
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        if s.nunique(dropna=True) < 2:
            continue
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            num.append(c)
        elif s.nunique(dropna=True) <= 200:
            nom.append(c)
    return num, nom


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _onehot(codes, n_levels):
    oh = np.zeros((len(codes), max(int(n_levels), 1)), np.float32)
    ok = codes >= 0
    oh[np.where(ok)[0], codes[ok]] = 1.0
    return oh


class Prep:
    """Train-fitted pre-processing (ASSUMED, the paper gives none): signed log1p then z-score of the numeric block; string features -> level codes (-1 = unseen level)."""

    def __init__(self, num_cols, nom_cols):
        self.num_cols, self.nom_cols = list(num_cols), list(nom_cols)

    def _raw(self, df):
        X = df[self.num_cols].to_numpy(np.float64) if self.num_cols else np.zeros((len(df), 0))
        return _slog(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))

    def fit(self, df):
        X = self._raw(df)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.levels = [{v: i for i, v in enumerate(pd.unique(df[c].astype(str)))} for c in self.nom_cols]
        return self

    def space(self, df, y):
        Xn = ((self._raw(df) - self.mu) / self.sd).astype(np.float32)
        codes = np.column_stack([df[c].astype(str).map(lv).fillna(-1).to_numpy(np.int64) for c, lv in zip(self.nom_cols, self.levels)]) if self.nom_cols else np.zeros((len(df), 0), np.int64)
        return Space(Xn, codes, np.asarray(y), self.num_cols, self.nom_cols, [len(lv) for lv in self.levels])


class Space:
    """A block of rows in the original feature space: z-scored numeric block Xn (n x M) and string features as one-hot blocks (one per string feature)."""

    def __init__(self, Xn, codes, y, num_names, nom_names, n_levels, oh=None):
        self.Xn, self.codes, self.y = Xn, codes, y
        self.num_names, self.nom_names, self.n_levels = list(num_names), list(nom_names), list(n_levels)
        self.M, self.P = Xn.shape[1], codes.shape[1]
        self.oh = oh if oh is not None else [_onehot(codes[:, j], n_levels[j]) for j in range(self.P)]

    def take(self, idx):
        return Space(self.Xn[idx], self.codes[idx], self.y[idx], self.num_names, self.nom_names, self.n_levels, [o[idx] for o in self.oh])

    def design(self, T, mask):
        """Design matrix of a selection: mapped numeric columns (identity when T is None) chosen by mask[:D], plus the one-hot blocks of the chosen string features."""
        Z = self.Xn if T is None else self.Xn @ T
        D = Z.shape[1]
        cols = [Z[:, mask[:D]]] + [self.oh[j] for j in range(self.P) if mask[D + j]]
        return np.hstack(cols) if any(c.shape[1] for c in cols) else np.zeros((len(self.y), 0), np.float32)


def _f1(y, p, binary):
    if binary:
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y != 1)).sum())
        fn = int(((p != 1) & (y == 1)).sum())
        return 2.0 * tp / max(2 * tp + fp + fn, 1)
    f = []
    for c in np.unique(y):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f.append(2.0 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def _prf(y, p, binary):
    """accuracy, precision, recall, F1 (positive class 1 when binary, macro otherwise)."""
    acc = float((y == p).mean())
    cls = [1] if binary else list(np.unique(y))
    pr, rc, fs = [], [], []
    for c in cls:
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr.append(tp / max(tp + fp, 1))
        rc.append(tp / max(tp + fn, 1))
        fs.append(2.0 * tp / max(2 * tp + fp + fn, 1))
    return acc, float(np.mean(pr)), float(np.mean(rc)), float(np.mean(fs))


# ------------------------------------------------------------------------------------------------ the wrapper: every search method evaluates candidates through this
class MapView:
    """One mapping (T = M x D matrix, or None = identity) applied to the wrapper's fit / validation rows."""

    def __init__(self, ev, T, tid):
        self.T, self.tid = T, tid
        self.Zf = ev.Xn_fit if T is None else ev.Xn_fit @ T
        self.Zv = ev.Xn_val if T is None else ev.Xn_val @ T
        self.D = self.Zf.shape[1]

    @property
    def nf(self):
        return self.D + self.P

    P = 0


class Evaluator:
    """Trains the chosen classifier on the fit rows and returns the F1 on the validation rows. Every non-cached call is one 'evaluation' of the budget."""

    def __init__(self, sp, clf_name, seed, fit_idx, val_idx):
        self.sp, self.clf_name, self.seed = sp, clf_name, int(seed)
        f, v = sp.take(fit_idx), sp.take(val_idx)
        self.Xn_fit, self.Xn_val, self.oh_fit, self.oh_val = f.Xn, v.Xn, f.oh, v.oh
        self.y_fit, self.y_val = f.y, v.y
        self.P, self.M = sp.P, sp.M
        self.binary = len(np.unique(sp.y)) == 2
        self.n_evals = 0
        self.cache = {}

    def view(self, T, tid):
        mv = MapView(self, T, tid)
        mv.P = self.P
        return mv

    def _score(self, A, B):
        if A.shape[1] == 0:
            return 0.0
        self.n_evals += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make_clf(self.clf_name, self.seed).fit(A, self.y_fit)
            p = m.predict(B)
        return _f1(self.y_val, p, self.binary)

    def eval_map(self, T):
        """Phase-1 fitness: F1 using ONLY the mapped numeric features (the paper's first phase maps the numeric part)."""
        return self._score(self.Xn_fit @ T, self.Xn_val @ T)

    def eval_mask(self, mv, mask):
        key = (mv.tid, mask.tobytes())
        if key in self.cache:
            return self.cache[key]
        D = mv.D
        A = np.hstack([mv.Zf[:, mask[:D]]] + [self.oh_fit[j] for j in range(self.P) if mask[D + j]])
        B = np.hstack([mv.Zv[:, mask[:D]]] + [self.oh_val[j] for j in range(self.P) if mask[D + j]])
        f = self._score(A, B)
        self.cache[key] = f
        return f


@dataclasses.dataclass
class Selection:
    kind: str
    T: object                 # M x D mapping or None (identity)
    mask: np.ndarray          # bool over (D + P) features
    val_f1: float = float("nan")
    evals: int = 0
    seconds: float = 0.0
    history: list = dataclasses.field(default_factory=list)
    note: str = ""

    @property
    def n_selected(self):
        return int(self.mask.sum())

    def n_space(self, sp):
        return (sp.M if self.T is None else self.T.shape[1]) + sp.P

    def describe(self, sp, observable=None, thr=0.1):
        """(text, share of selected features that an OpenFlow switch could export). A mapped feature is observable only if every input it weights (|w| >= thr) is."""
        obs_fn = observable or (lambda name: False)
        D = sp.M if self.T is None else self.T.shape[1]
        names, flags = [], []
        for d in np.where(self.mask[:D])[0]:
            if self.T is None:
                names.append(sp.num_names[d])
                flags.append(bool(obs_fn(sp.num_names[d])))
            else:
                w = self.T[:, d]
                top = np.argsort(-np.abs(w))[:3]
                names.append(f"map{d}[" + ",".join(f"{sp.num_names[i]}:{w[i]:+.2f}" for i in top) + "]")
                flags.append(bool(all(obs_fn(sp.num_names[i]) for i in np.where(np.abs(w) >= thr)[0])))
        for j in range(sp.P):
            if self.mask[D + j]:
                names.append(sp.nom_names[j])
                flags.append(bool(obs_fn(sp.nom_names[j])))
        return "; ".join(names)[:600], (float(np.mean(flags)) if flags else float("nan"))


# ------------------------------------------------------------------------------------------------ phase 1: artificial bee colony on the mapping matrix
def abc_search(ev, M, D, cfg, rng, max_evals):
    """Returns (population SN x (M*D), cost = 1 - F1 per source, history of the best cost). Eq. 1-3 of the paper."""
    dim, SN = M * D, cfg.sn
    stop = ev.n_evals + max_evals
    pop = rng.uniform(-1.0, 1.0, (SN, dim)).astype(np.float32)                              # x_mi = l_i + rand(0,1) (u_i - l_i), l = -1, u = 1
    cost = np.empty(SN)
    for i in range(SN):
        cost[i] = 1.0 - ev.eval_map(pop[i].reshape(M, D))
    trial = np.zeros(SN, int)
    memo = [float(cost.min()), pop[int(np.argmin(cost))].copy()]                            # ABC memorises the best solution found so far (Karaboga 2005)
    hist = [memo[0]]
    nmove = max(1, min(int(cfg.dims_per_move), dim))

    def neighbour(i):
        k = int(rng.integers(SN - 1))
        k += k >= i
        js = rng.choice(dim, size=nmove, replace=False)
        v = pop[i].copy()
        v[js] = np.clip(pop[i, js] + rng.uniform(-1.0, 1.0, nmove) * (pop[i, js] - pop[k, js]), -1.0, 1.0)      # v_ij = x_ij + phi_ij (x_ij - x_kj)
        return v

    def try_move(i):
        v = neighbour(i)
        c = 1.0 - ev.eval_map(v.reshape(M, D))
        if c < cost[i]:                                                                       # greedy selection
            pop[i], cost[i], trial[i] = v, c, 0
            if c < memo[0]:
                memo[0], memo[1] = float(c), v.copy()
        else:
            trial[i] += 1

    while ev.n_evals < stop:
        for i in range(SN):                                                                   # employed bees
            if ev.n_evals >= stop:
                break
            try_move(i)
        fit = 1.0 / (1.0 + cost)                                                              # Eq. 2 (cost >= 0)
        p = fit / fit.sum()                                                                   # Eq. 3
        for _ in range(SN):                                                                   # onlooker bees
            if ev.n_evals >= stop:
                break
            try_move(int(rng.choice(SN, p=p)))
        w = int(np.argmax(trial))
        if trial[w] > cfg.limit and ev.n_evals < stop:                                        # scout bee
            pop[w] = rng.uniform(-1.0, 1.0, dim)
            cost[w] = 1.0 - ev.eval_map(pop[w].reshape(M, D))
            trial[w] = 0
            if cost[w] < memo[0]:
                memo[0], memo[1] = float(cost[w]), pop[w].copy()
        hist.append(memo[0])
    if cost.min() > memo[0] + 1e-12:                                                       # the memorised best was abandoned by a scout: put it back
        w = int(np.argmax(cost))
        pop[w], cost[w] = memo[1], memo[0]
    return pop, cost, hist


# ------------------------------------------------------------------------------------------------ phase 2: ant colony on the feature state graph
def aco_search(ev, mv, cfg, rng, max_evals, tag=""):
    """One ant set on the features of one map. Each ant walks over all features once; at each step it picks the next feature j among the unvisited ones and either
    INCLUDES it (ordinary edge) or JUMPS over it (dashed edge, the feature is left out). tau[i, j, a] is the pheromone of the edge from node i (the root is the last row).
    Returns (best mask, best F1, history of the best F1)."""
    nf = mv.D + ev.P
    tau = np.ones((nf + 1, nf, 2))
    stop = ev.n_evals + max_evals
    best_m, best_f, hist = np.ones(nf, bool), -1.0, []
    calls, cap = 0, 40 * max(max_evals, 1)
    while ev.n_evals < stop and calls < cap:
        walks = []
        for _ in range(cfg.n_ants):
            if ev.n_evals >= stop or calls >= cap:
                break
            unv = np.ones(nf, bool)
            cur, edges, mask = nf, [], np.zeros(nf, bool)
            while unv.any():
                cand = np.where(unv)[0]
                w = (tau[cur][cand, :] ** cfg.alpha).ravel()                                  # eta = 1: the paper defines no heuristic information
                k = int(rng.choice(len(w), p=w / w.sum()))
                j, a = int(cand[k // 2]), k % 2
                edges.append((cur, j, a))
                unv[j] = False
                cur = j
                if a == 0:
                    mask[j] = True
            f = ev.eval_mask(mv, mask)
            calls += 1
            walks.append((edges, f))
            if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and mask.sum() < best_m.sum()):
                best_m, best_f = mask.copy(), f
        tau *= (1.0 - cfg.rho)                                                                # evaporation, Eq. 5 / 11
        for edges, f in walks:
            dep = cfg.q / max(1.0 - f, cfg.cost_floor)                                        # Q / L_k with L_k = cost of the solution
            for (i, j, a) in edges:
                tau[i, j, a] += dep
        hist.append(best_f)
    if best_f < 0:
        best_f = ev.eval_mask(mv, best_m)
    return best_m, best_f, hist


def habco_select(ev, cfg, rng, wide=False):
    """The full hybrid: ABC over the mapping, hand the best half (+ random maps) to ACO, keep the best subset found over all ant sets."""
    t0, e0 = time.time(), ev.n_evals
    M = ev.M
    D = max(2, int(round(cfg.d_frac * M))) if M >= 2 else 1
    D = min(D, M)
    c1 = dataclasses.replace(cfg, dims_per_move=max(2, (M * D) // 10)) if wide else cfg
    n_abc = int(round(cfg.abc_share * cfg.budget))
    pop, cost, hist_abc = abc_search(ev, M, D, c1, rng, n_abc)
    order = np.argsort(cost)
    n_top = max(1, int(round(cfg.top_frac * cfg.sn)))
    maps = [pop[i].reshape(M, D) for i in order[:n_top]] + [rng.uniform(-1, 1, (M, D)).astype(np.float32) for _ in range(cfg.n_random_maps)]
    left = max(cfg.budget - (ev.n_evals - e0), len(maps))
    per = max(1, left // len(maps))
    best = (-1.0, None, None)
    hist = list(hist_abc)
    for s, T in enumerate(maps):
        mv = ev.view(T, f"habco{s}")
        m, f, h = aco_search(ev, mv, cfg, rng, per, tag=f"set{s}")
        hist += h
        if f > best[0] + 1e-12 or (abs(f - best[0]) <= 1e-12 and m.sum() < best[2].sum()):
            best = (f, T, m)
    f, T, m = best
    return Selection("habco_wide" if wide else "habco", T, m, val_f1=f, evals=ev.n_evals - e0, seconds=time.time() - t0, history=hist,
                     note=f"D={D} maps={len(maps)} abc_best_cost={float(cost.min()):.4f}")


# ------------------------------------------------------------------------------------------------ ablations and baselines (same wrapper, same budget)
def aco_only_select(ev, cfg, rng):
    t0, e0 = time.time(), ev.n_evals
    mv = ev.view(None, "id")
    m, f, h = aco_search(ev, mv, cfg, rng, cfg.budget)
    return Selection("aco_only", None, m, val_f1=f, evals=ev.n_evals - e0, seconds=time.time() - t0, history=h, note="ACO on the original features, no mapping")


def abc_only_select(ev, cfg, rng):
    """ABC finds the mapping; no subset search: every mapped feature and every string feature is kept."""
    t0, e0 = time.time(), ev.n_evals
    M = ev.M
    D = min(M, max(2, int(round(cfg.d_frac * M))))
    pop, cost, h = abc_search(ev, M, D, cfg, rng, cfg.budget)
    T = pop[int(np.argmin(cost))].reshape(M, D)
    mv = ev.view(T, "abc")
    m = np.ones(D + ev.P, bool)
    return Selection("abc_only", T, m, val_f1=ev.eval_mask(mv, m), evals=ev.n_evals - e0, seconds=time.time() - t0, history=h, note=f"D={D}")


def ga_select(ev, cfg, rng):
    """Generic binary GA wrapper on the original features (tournament 2, uniform crossover 0.9, mutation 1/nf, 1 elite). A stand-in for the GA family (e.g. GAPSAIDS)."""
    t0, e0 = time.time(), ev.n_evals
    mv = ev.view(None, "id")
    nf = ev.M + ev.P
    stop = ev.n_evals + cfg.budget
    pop = [rng.random(nf) < 0.5 for _ in range(cfg.ga_pop)]
    fit = [ev.eval_mask(mv, m) for m in pop]
    hist, calls, cap = [max(fit)], 0, 40 * cfg.budget
    while ev.n_evals < stop and calls < cap:
        new = [pop[int(np.argmax(fit))].copy()]
        while len(new) < cfg.ga_pop:
            a = max(rng.choice(len(pop), 2, replace=False), key=lambda i: fit[i])
            b = max(rng.choice(len(pop), 2, replace=False), key=lambda i: fit[i])
            child = np.where(rng.random(nf) < 0.5, pop[a], pop[b]) if rng.random() < 0.9 else pop[a].copy()
            child = np.where(rng.random(nf) < 1.0 / nf, ~child, child)
            new.append(child)
        pop = new
        fit = []
        for m in pop:
            calls += 1
            fit.append(ev.eval_mask(mv, m) if ev.n_evals < stop else -1.0)
        hist.append(max(fit))
    i = int(np.argmax(fit))
    return Selection("ga", None, pop[i], val_f1=fit[i], evals=ev.n_evals - e0, seconds=time.time() - t0, history=hist, note="generic GA wrapper")


def all_select(ev, cfg, rng):
    mv = ev.view(None, "id")
    m = np.ones(ev.M + ev.P, bool)
    e0 = ev.n_evals
    return Selection("all", None, m, val_f1=ev.eval_mask(mv, m), evals=ev.n_evals - e0, note="all original features")


def mi_topk_select(ev, cfg, rng, k, seed=0):
    from sklearn.feature_selection import mutual_info_classif
    t0 = time.time()
    n = min(len(ev.y_fit), 3000)
    X = np.hstack([ev.Xn_fit[:n]] + [np.argmax(o[:n], axis=1)[:, None].astype(np.float32) for o in ev.oh_fit])
    disc = np.array([False] * ev.M + [True] * ev.P)
    mi = mutual_info_classif(X, ev.y_fit[:n], discrete_features=disc, random_state=seed)
    m = np.zeros(ev.M + ev.P, bool)
    m[np.argsort(-mi)[:k]] = True
    e0 = ev.n_evals
    return Selection("mi_topk", None, m, val_f1=ev.eval_mask(ev.view(None, "id"), m), evals=ev.n_evals - e0, seconds=time.time() - t0, note=f"top-{k} by mutual information")


def random_k_select(ev, cfg, rng, k):
    m = np.zeros(ev.M + ev.P, bool)
    m[rng.choice(len(m), size=min(k, len(m)), replace=False)] = True
    e0 = ev.n_evals
    return Selection("random_k", None, m, val_f1=ev.eval_mask(ev.view(None, "id"), m), evals=ev.n_evals - e0, note=f"random {k}")


STUDY_METHODS = ("all", "mi_topk", "random_k", "ga", "aco_only", "abc_only", "habco", "habco_wide")


# ------------------------------------------------------------------------------------------------ one study unit (dataset, seed): every classifier x every method
def _sample(df, label, n_rows, rng, min_class=30):
    vc = df[label].value_counts()
    keep = [c for c, n in vc.items() if n >= min_class]
    d = df[df[label].isin(keep)]
    per = max(n_rows // max(len(keep), 1), min_class)
    parts = [g.sample(min(len(g), per), random_state=int(rng.integers(1e9))) for _, g in d.groupby(label)]
    return pd.concat(parts).sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def _stratified_split(y, frac, rng):
    te = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = rng.permutation(idx)
        te[idx[:max(1, int(round(frac * len(idx))))]] = True
    return np.where(~te)[0], np.where(te)[0]


def run_study(df, label, name, seed, classifiers=PAPER_CLASSIFIERS, methods=STUDY_METHODS, cfg=None, n_rows=6000, test_frac=0.4, nominal=None, numeric=None,
              observable=None, log=None):
    """One dataset x one seed. `df` holds the feature columns and `label` (binary 0/1 with 1 = attack, or a family name). Returns one row per classifier x method
    with the TEST-set accuracy / precision / recall / F1 of a classifier trained on the training part with the selected features (the test rows were never used by a search)."""
    cfg = cfg or HabcoConfig()
    rng = np.random.default_rng(_seed_of(name, seed, "split"))
    d = _sample(df, label, n_rows, rng)
    y_raw = d[label].to_numpy()
    uniq = sorted(pd.unique(y_raw), key=str)
    y = np.array([uniq.index(v) for v in y_raw]) if not set(map(str, uniq)) <= {"0", "1"} else y_raw.astype(int)
    if len(uniq) == 2 and not set(map(str, uniq)) <= {"0", "1"}:
        y = (np.array([uniq.index(v) for v in y_raw]) == 1).astype(int)
    binary = len(np.unique(y)) == 2
    num, nom = split_columns(d.drop(columns=[label]))
    if numeric is not None:
        num = [c for c in num if c in set(numeric)]
    if nominal is not None:
        nom = [c for c in nom if c in set(nominal)]
        num = [c for c in num if c not in set(nom)]
    tr_i, te_i = _stratified_split(y, test_frac, rng)
    prep = Prep(num, nom).fit(d.iloc[tr_i])
    sp_tr, sp_te = prep.space(d.iloc[tr_i], y[tr_i]), prep.space(d.iloc[te_i], y[te_i])
    rows = []
    fv_i, vv_i = _stratified_split(sp_tr.y, 0.3, np.random.default_rng(_seed_of(name, seed, "val")))
    fv_i, vv_i = fv_i[:cfg.fit_rows], vv_i[:cfg.val_rows]
    for clf in classifiers:
        ev = Evaluator(sp_tr, clf, seed, fv_i, vv_i)
        sels = {}
        need = set(methods)
        order = ["habco"] + [m for m in methods if m != "habco"]
        for m in order:
            if m not in need and not (m == "habco" and ({"mi_topk", "random_k"} & need)):
                continue
            r = np.random.default_rng(_seed_of(name, seed, clf, m))
            ev.cache = {}                                                                    # every method pays for its own evaluations
            if m == "habco":
                sels[m] = habco_select(ev, cfg, r)
            elif m == "habco_wide":
                sels[m] = habco_select(ev, cfg, r, wide=True)
            elif m == "aco_only":
                sels[m] = aco_only_select(ev, cfg, r)
            elif m == "abc_only":
                sels[m] = abc_only_select(ev, cfg, r)
            elif m == "ga":
                sels[m] = ga_select(ev, cfg, r)
            elif m == "all":
                sels[m] = all_select(ev, cfg, r)
            elif m == "mi_topk":
                sels[m] = mi_topk_select(ev, cfg, r, sels["habco"].n_selected, seed)
            elif m == "random_k":
                sels[m] = random_k_select(ev, cfg, r, sels["habco"].n_selected)
        rf = np.random.default_rng(_seed_of(name, seed, clf, "final"))
        fi = rf.permutation(len(sp_tr.y))[:cfg.final_fit_rows]
        sp_fit = sp_tr.take(fi)
        for m in methods:
            s = sels[m]
            A, B = sp_fit.design(s.T, s.mask), sp_te.design(s.T, s.mask)
            if A.shape[1] == 0:
                acc = pr = rc = f1 = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = make_clf(clf, seed).fit(A, sp_fit.y).predict(B)
                acc, pr, rc, f1 = _prf(sp_te.y, p, binary)
            desc, obs = s.describe(sp_tr, observable)
            rows.append(dict(dataset=name, seed=int(seed), classifier=clf, method=m, n_selected=s.n_selected, n_space=s.n_space(sp_tr), n_original=sp_tr.M + sp_tr.P,
                             accuracy=acc, precision=pr, recall=rc, f1=f1, val_f1=s.val_f1, evals=s.evals, seconds=round(s.seconds, 3), obs_share=obs,
                             n_train=len(sp_tr.y), n_test=len(sp_te.y), n_classes=len(np.unique(y)), selected=desc, cfg=cfg.digest()))
        if log:
            log(f"[habco] {name} seed={seed} {clf}: " + " ".join(f"{m}={rows[-len(methods) + i]['accuracy']:.3f}" for i, m in enumerate(methods)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ data: KDD CUP 99 (the paper's dataset) and a synthetic stand-in
KDD_NOMINAL = ("protocol_type", "service", "flag")


def load_kdd99(data_home, percent10=True, log=print):
    """KDD CUP 99 through scikit-learn (downloads the 10 % file once into data_home). Returns a de-duplicated frame with a 0/1 `attack` column and `attack_type`.
    The paper does not say which subset, split or de-duplication it used; these choices are ASSUMED."""
    from sklearn.datasets import fetch_kddcup99
    b = fetch_kddcup99(percent10=percent10, data_home=data_home, download_if_missing=True, as_frame=True)
    df = b.frame.copy() if getattr(b, "frame", None) is not None else pd.DataFrame(b.data, columns=list(b.feature_names)).assign(labels=b.target)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode("latin-1") if isinstance(v, (bytes, bytearray)) else v)
    lab = [c for c in df.columns if str(c).lower() in ("labels", "label", "target")][0]
    typ = df[lab].astype(str).str.strip().str.rstrip(".").str.lower()
    nom = [c for c in KDD_NOMINAL if c in df.columns]
    for c in df.columns:
        if c != lab and c not in nom:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop(columns=[lab])
    df["attack_type"] = typ.values
    df["attack"] = (typ.values != "normal").astype(int)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log(f"[habco] KDD CUP 99 ({'10 %' if percent10 else 'full'} file): {n0} rows, {len(df)} after removing exact duplicates, attack share {df.attack.mean():.2f}")
    return df


def synth_kdd(n=3000, seed=0, m=20):
    """KDD-like synthetic stand-in (TEST mode and unit tests ONLY): m heavy-tailed numeric features (some informative, one informative only as a linear combination),
    3 string features, binary `attack`. Not real data, produces no scientific result."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    base = rng.lognormal(0, 1, (n, m))
    X = base.copy()
    for j in range(4):
        X[:, j] *= np.where(y == 1, 1.9, 1.0)
    X[:, 4] = base[:, 4] + 0.8 * np.where(y == 1, 1, -1) * base[:, 5]
    X[:, 5] = base[:, 5]
    cols = {f"f{j}": X[:, j] for j in range(m)}
    proto = np.where(y == 1, rng.choice(["tcp", "udp", "icmp"], n, p=[0.5, 0.3, 0.2]), rng.choice(["tcp", "udp", "icmp"], n, p=[0.8, 0.15, 0.05]))
    serv = np.where(y == 1, rng.choice([f"s{k}" for k in range(12)], n), rng.choice([f"s{k}" for k in range(12)], n, p=np.r_[[0.3, 0.3, 0.2], np.full(9, 0.2 / 9)]))
    flag = rng.choice(["SF", "S0", "REJ", "RSTO"], n)
    df = pd.DataFrame(cols)
    df["protocol_type"], df["service"], df["flag"] = proto, serv, flag
    df["attack"] = y
    return df
