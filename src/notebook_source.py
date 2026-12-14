# %% [markdown]
# # DLC Assignment 1: ransomware detection from storage-access behaviour (RanSAP)
# **Team:** Alisher Menbay (CS-2404) *(add the second member if working in a pair)*
#
# **Dataset.** The course brief names CIC-IDS2017. Following the instructor's permission to use the diploma topic, this work uses **RanSAP** (Hirano et al., 2022, https://github.com/manabu-hirano/RanSAP, CC BY-ND 4.0). All other requirements are kept.
# A "flow" here is a **1-second window** of one run; a "session" is one **run**.
#
# **Generative AI disclosure:** code and draft explanations were produced with an AI assistant (Claude, Anthropic). *Student: describe here what you checked and changed yourself.*
#
# Feature extraction is in `src/extract.py` (all 1,495 runs). Regenerate with:
# `FEAT_DIR=data/runs python src/extract.py src/ransap_files.txt`, then concatenate the `.pkl` files into `data/windows.csv.gz`.
# %%
import os, time, random, copy, platform, joblib, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, precision_recall_curve)
torch.set_num_threads(1)
os.makedirs("cache", exist_ok=True); os.makedirs("figs", exist_ok=True)
print(platform.python_version(), "torch", torch.__version__, "sklearn", sklearn.__version__, "| CPU cores:", os.cpu_count())

def cached(name, fn):
    """Fit once and reuse. Delete cache/ to retrain (timings are those of the original fit)."""
    p = f"cache/{name}.joblib"
    if os.path.exists(p): return joblib.load(p)
    out = fn(); joblib.dump(out, p, compress=3); return out
# %% [markdown]
# ## Part A. Data engineering and split audit
# %%
df = pd.read_csv("data/windows.csv.gz")
audit = pd.read_csv("data/raw_audit.csv")
BENIGN = ["AESCrypt", "Excel", "Firefox", "SDelete", "Zip"]
df["y"] = (~df.family.isin(BENIGN)).astype(int)
print("shape:", df.shape, "| runs:", df.run_id.nunique())
print("raw read records:", f"{audit.n_read.sum():,}", "| raw write records:", f"{audit.n_write.sum():,}")
print("raw NaN:", audit.read_nan.sum() + audit.write_nan.sum(), "| raw Inf:", audit.read_inf.sum() + audit.write_inf.sum(),
      "| exact duplicate raw rows:", audit.read_dup_rows.sum() + audit.write_dup_rows.sum(),
      "| byte-identical files:", audit.write_md5.duplicated().sum() + audit.read_md5.duplicated().sum())
cnt = df.groupby(["y", "family"]).agg(windows=("y", "size"), runs=("run_id", "nunique"))
print(cnt); print("ransomware share of windows: %.3f" % df.y.mean())
# %%
CANDIDATES = ["write_ops", "read_ops", "write_bytes_per_s", "read_bytes_per_s", "write_size_mean", "read_write_ratio",
              "entropy_mean", "entropy_max", "entropy_std", "high_entropy_share", "entropy2_mean", "lba_std",
              "lba_seq_share", "overwrite_share", "lba_mean", "window_idx", "t_unix", "run_start"]
X = df[CANDIDATES]
qa = pd.DataFrame({"NaN": X.isna().sum(), "+Inf": np.isposinf(X).sum(), "-Inf": np.isneginf(X).sum(),
                   "unique": X.nunique(), "mode_share": [X[c].value_counts(normalize=True).iloc[0] for c in X]})
print(qa.round(3))
print("constant columns:", list(qa.index[qa.unique <= 1]), "| near-constant (mode >= 99%):", list(qa.index[qa.mode_share >= .99]))
# %% [markdown]
# ### Split
# Main experiment uses the `original` part. Inside every (disk, scenario folder) group the runs are ordered by start time:
# the first 70% go to Train, the next 15% to Validation, the last 15% to Test. Whole runs only, no shuffling of rows.
# The `extra` part (Windows Server 2008 R2, BitLocker, REvil variants) is never used for fitting or tuning: it is the shift set.
# %%
orig = df[df.part == "original"]
runs = orig.groupby("run_id").agg(disk=("disk", "first"), folder=("folder", "first"), start=("run_start", "first"))
assign = {}
for _, g in runs.sort_values("start").groupby(["disk", "folder"]):
    n = len(g); a, b = int(round(.70 * n)), int(round(.85 * n))
    for i, r in enumerate(g.index): assign[r] = "train" if i < a else "val" if i < b else "test"
df["split"] = df.run_id.map(assign).fillna("shift")
ids = {s: set(df[df.split == s].run_id) for s in ["train", "val", "test", "shift"]}
for a in ids:
    for b in ids:
        if a < b: assert not (ids[a] & ids[b]), (a, b)
print("run-key overlap between any two splits: 0 (asserted)")
chk = df[df.part == "original"].groupby(["disk", "folder", "split"]).run_start.agg(["min", "max"]).unstack()
assert ((chk["max"]["train"] < chk["min"]["val"]) & (chk["max"]["val"] < chk["min"]["test"])).all()
print("inside every group: all train runs precede val runs, which precede test runs (asserted)")
print(df.groupby("split").agg(runs=("run_id", "nunique"), windows=("y", "size"), ransomware_share=("y", "mean")).round(3))
print((pd.crosstab(df.family, df.split, normalize="columns") * 100).round(2)[["train", "val", "test", "shift"]])
# %% [markdown]
# ### Leakage audit
# Single-feature ROC AUC on **Train only** (0.5 = no information). A column that describes *when* or *where* a run was recorded,
# not *what the process did*, must be dropped even if it predicts well.
# %%
tr_ = df[df.split == "train"]
auc = pd.Series({c: roc_auc_score(tr_.y, tr_[c].replace(np.inf, 1e12).fillna(-1)) for c in CANDIDATES})
print(pd.DataFrame({"auc": auc, "strength": (auc - .5).abs() + .5}).sort_values("strength", ascending=False).round(3))
corr = tr_[CANDIDATES].replace(np.inf, np.nan).corr().abs()
print("pairs with |r| > 0.995:", [(a, b, round(corr.loc[a, b], 4)) for i, a in enumerate(corr) for b in corr.columns[i+1:] if corr.loc[a, b] > .995])
# %%
DROPPED = {"run_id / part / disk / folder / family": "identifiers; folder and family encode the label",
           "t_unix, run_start": "timestamps (also used for ordering the split)",
           "window_idx": "position in the run = run duration and capture script, not behaviour",
           "lba_mean": "absolute disk address = layout of the test machine (similar to an IP address)",
           "entropy2_mean": "second entropy estimator, not used by the dataset authors; overlaps entropy_mean",
           "write_bytes_per_s, read_bytes_per_s": "almost a copy of write_ops/read_ops because nearly all blocks are 4 KiB",
           "write_size_mean": "near-constant (4 KiB)"}
FEATURES = ["write_ops", "read_ops", "read_write_ratio", "entropy_mean", "entropy_max", "entropy_std",
            "high_entropy_share", "lba_std", "lba_seq_share", "overwrite_share"]
for k, v in DROPPED.items(): print(f"DROP {k}: {v}")
print("KEEP", len(FEATURES), ":", FEATURES)
# %% [markdown]
# **Why `overwrite_share` is kept.** It only looks at reads that happened *before* the write in the same run, so it can be computed online.
# It does grow more informative as a run gets longer, which is a limitation to mention at the defence.
#
# ### Duplicates and preprocessing
# Exact duplicates (all 10 features + label) are removed from **Train only**. Val and Test keep their natural distribution.
# Heavy-tailed columns get `log1p` (no fitted parameters). Median imputer and StandardScaler are fitted on Train only.
# %%
dup_all = df.duplicated(FEATURES + ["y"]).sum()
print("duplicate feature rows in the window table:", dup_all)
print("per split:", {s: int(g.duplicated(FEATURES + ["y"]).sum()) for s, g in df.groupby("split")})
tr = df[df.split == "train"].drop_duplicates(FEATURES + ["y"])
va, te, sh = (df[df.split == s] for s in ["val", "test", "shift"])
key = lambda d: pd.util.hash_pandas_object(d[FEATURES], index=False)
seen = set(key(tr)); te_seen = key(te).isin(seen).to_numpy()
print("train after de-duplication:", len(tr), "| test rows whose features also occur in train:", int(te_seen.sum()), f"({te_seen.mean():.1%})")

def raw_matrix(d):
    M = d[FEATURES].replace([np.inf, -np.inf], np.nan).copy()
    for c in ["write_ops", "read_ops", "read_write_ratio", "lba_std"]: M[c] = np.log1p(M[c])
    return M.to_numpy(float)

def fit_prep(train):
    imp = SimpleImputer(strategy="median").fit(raw_matrix(train))
    sc = StandardScaler().fit(imp.transform(raw_matrix(train)))
    return lambda d: sc.transform(imp.transform(raw_matrix(d))).astype(np.float32)

prep = fit_prep(tr)
Xtr, Xva, Xte, Xsh = map(prep, [tr, va, te, sh])
ytr, yva, yte, ysh = (d.y.to_numpy() for d in [tr, va, te, sh])
# %% [markdown]
# ## Metrics and operating threshold (same rule for every model)
# Ransomware is the positive class but is also the **majority**, so PR-AUC for it starts near the prevalence and looks high.
# PR-AUC for the minority **benign** class is therefore reported too and used for tuning and early stopping.
# Threshold: highest Validation recall with Validation FPR ≤ 5%; then it is locked.
# %%
def benign_ap(y, p): return average_precision_score(1 - y, 1 - p)

def pick_threshold(y, p, max_fpr=.05):
    neg = np.sort(p[y == 0]); k = int(np.floor(max_fpr * len(neg)))
    return float(np.nextafter(neg[len(neg) - k - 1], np.inf))   # flag if p >= threshold

def metrics(y, p, t):
    yh = (p >= t).astype(int)
    has_b = bool((y == 0).any())
    return {"PR-AUC (ransom)": average_precision_score(y, p), "PR-AUC (benign)": benign_ap(y, p) if has_b else np.nan,
            "Precision": precision_score(y, yh, zero_division=0), "Recall": recall_score(y, yh),
            "Macro F1": f1_score(y, yh, average="macro"), "Weighted F1": f1_score(y, yh, average="weighted"),
            "FPR": float(yh[y == 0].mean()) if has_b else np.nan}

def proba(m, X): return m.predict_proba(X)[:, 1]
# %% [markdown]
# ## Part B. Classical baselines
# %%
def tune(name, make, grid):
    def run():
        rows, best = [], None
        for g in grid:
            m = make(**g); t = time.perf_counter(); m.fit(Xtr, ytr); dt = time.perf_counter() - t
            s = benign_ap(yva, proba(m, Xva)); rows.append({**{k: str(v) for k, v in g.items()}, "val_benign_AP": s, "train_s": dt})
            if best is None or s > best[0]: best = (s, m, g, dt)
        return pd.DataFrame(rows), best[1], best[2], best[3]
    table, model, params, secs = cached("tune_" + name, run)
    print(name); print(table.round(4).to_string(index=False)); print("best:", params)
    return model, params, secs

make_lr = lambda **g: LogisticRegression(class_weight="balanced", max_iter=2000, **g)
make_rf = lambda seed=42, **g: RandomForestClassifier(n_estimators=100, max_samples=0.5, class_weight="balanced", random_state=seed, n_jobs=1, **g)
make_hgb = lambda seed=42, **g: HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, max_iter=200, early_stopping=False, **g)
lr_m, lr_p, lr_s = tune("LogReg", make_lr, [{"C": c} for c in [.01, .1, 1, 10]])
# %%
rf_m, rf_p, rf_s = tune("RandomForest", make_rf, [{"max_depth": d, "min_samples_leaf": l} for d in [12, 20] for l in [5, 50]])
# %%
hg_m, hg_p, hg_s = tune("HistGB", make_hgb, [{"learning_rate": r, "min_samples_leaf": l} for r in [.03, .1] for l in [50, 500]])
# %% [markdown]
# ## Part C. PyTorch MLP
# Input projection, two **residual blocks** (BatchNorm → GELU → Dropout), one output logit.
# Residual connections let each block learn a correction on top of the previous representation, which keeps training stable.
# Loss: `BCEWithLogitsLoss(pos_weight = n_benign / n_ransomware)` (below 1, so benign errors weigh more) or focal loss.
# Optimiser AdamW with cosine annealing; early stopping on Validation benign PR-AUC with best-checkpoint restoration.
# %%
class Block(nn.Module):
    def __init__(self, w, p):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm1d(w), nn.GELU(), nn.Dropout(p), nn.Linear(w, w))
    def forward(self, x): return x + self.f(x)

class MLP(nn.Module):
    def __init__(self, d, w=64, p=.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, w), Block(w, p), Block(w, p), nn.BatchNorm1d(w), nn.GELU(), nn.Linear(w, 1))
    def forward(self, x): return self.net(x).squeeze(1)

def predict(model, X):
    model.eval()
    with torch.no_grad(): return torch.sigmoid(model(torch.from_numpy(X))).numpy().astype(float)

def train_mlp(Xtr, ytr, Xva, yva, seed=42, lr=1e-3, wd=1e-4, loss="weighted_bce", epochs=40, patience=6, bs=1024):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = MLP(Xtr.shape[1]); Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    pw = torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()))
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss == "weighted_bce": crit = bce
    else:  # focal loss, gamma = 2, same class weight
        def crit(z, y):
            raw = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
            w = torch.where(y == 1, pw, torch.ones_like(y))
            return (w * (1 - torch.exp(-raw)) ** 2 * raw).mean()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist, best, wait, t0 = [], (-1, None, 0), 0, time.perf_counter()
    for ep in range(epochs):
        model.train(); total = 0
        for idx in torch.randperm(len(yt)).split(bs):
            if len(idx) < 2: continue
            opt.zero_grad(); l = crit(model(Xt[idx]), yt[idx]); l.backward(); opt.step(); total += l.item() * len(idx)
        sch.step()
        p = predict(model, Xva)
        with torch.no_grad(): vl = crit(torch.logit(torch.from_numpy(p).clamp(1e-7, 1 - 1e-7)).float(), torch.from_numpy(yva.astype(np.float32))).item()
        s = benign_ap(yva, p); hist.append((total / len(yt), vl, s))
        if s > best[0]: best, wait = (s, copy.deepcopy(model.state_dict()), ep + 1), 0
        else: wait += 1
        if wait >= patience: break
    model.load_state_dict(best[1])
    return model, np.array(hist), best[0], best[2], time.perf_counter() - t0
# %%
rows = []
for lr in [3e-3, 1e-3, 3e-4]:
    for wd in [1e-4, 1e-2]:
        r = cached(f"mlp_grid_{lr}_{wd}", lambda: train_mlp(Xtr, ytr, Xva, yva, lr=lr, wd=wd))
        rows.append(dict(lr=lr, wd=wd, loss="weighted_bce", val_benign_AP=r[2], best_epoch=r[3], train_s=r[4]))
grid = pd.DataFrame(rows); b = grid.loc[grid.val_benign_AP.idxmax()]
r = cached("mlp_focal", lambda: train_mlp(Xtr, ytr, Xva, yva, lr=b.lr, wd=b.wd, loss="focal"))
grid.loc[len(grid)] = [b.lr, b.wd, "focal", r[2], r[3], r[4]]
print(grid.round(4).to_string(index=False))
best = grid.loc[grid.val_benign_AP.idxmax()]; CFG = dict(lr=float(best.lr), wd=float(best.wd), loss=best.loss); print("chosen:", CFG)
# %%
SEEDS = [42, 1024, 2026]
mlps = {s: cached(f"mlp_seed_{s}", lambda: train_mlp(Xtr, ytr, Xva, yva, seed=s, **CFG)) for s in SEEDS}
n_params = sum(p.numel() for p in mlps[42][0].parameters() if p.requires_grad); print("trainable parameters:", n_params)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for s in SEEDS:
    h = mlps[s][1]; ax[1].plot(h[:, 2], label=f"seed {s}")
ax[0].plot(mlps[42][1][:, 0], label="train loss"); ax[0].plot(mlps[42][1][:, 1], label="val loss")
ax[0].set_title("Loss (seed 42)"); ax[1].set_title("Validation PR-AUC (benign)")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig("figs/learning_curves.png", dpi=130); plt.show()
# %% [markdown]
# ### Threshold selection on Validation
# %%
pv = predict(mlps[42][0], Xva); ts = np.quantile(pv, np.linspace(0, .999, 300))
sweep = pd.DataFrame([{"t": t, "Recall": (pv[yva == 1] >= t).mean(), "FPR": (pv[yva == 0] >= t).mean(),
                       "Precision": precision_score(yva, pv >= t, zero_division=0)} for t in ts])
t42 = pick_threshold(yva, pv)
ax = sweep.plot(x="t", figsize=(7, 3.5)); ax.axvline(t42, ls="--", c="k"); ax.set_title("Validation sweep, MLP seed 42")
plt.savefig("figs/threshold_sweep.png", dpi=130, bbox_inches="tight"); plt.show(); print("locked threshold:", round(t42, 4))
# %% [markdown]
# ## Part D. Multi-seed benchmark
# %%
def latency(fn, X):
    ts = []
    for _ in range(5):
        t = time.perf_counter(); fn(X); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) / len(X) * 1000 * 1000   # ms per 1,000 windows

zoo = {("LogReg", 42): (lambda X, m=lr_m: proba(m, X), lr_s)}
for s in SEEDS:
    for name, mk, p in [("RandomForest", make_rf, rf_p), ("HistGB", make_hgb, hg_p)]:
        def fit(mk=mk, p=p, s=s):
            m = mk(seed=s, **p); t = time.perf_counter(); m.fit(Xtr, ytr); return m, time.perf_counter() - t
        m, secs = cached(f"{name}_seed_{s}", fit); zoo[(name, s)] = (lambda X, m=m: proba(m, X), secs)
    zoo[("MLP", s)] = (lambda X, m=mlps[s][0]: predict(m, X), mlps[s][4])
thr, rows, sets = {}, [], {"test": (Xte, yte), "shift": (Xsh, ysh)}
for (name, s), (fn, secs) in zoo.items():
    thr[(name, s)] = pick_threshold(yva, fn(Xva))
    for split, (X, y) in sets.items():
        rows.append({"model": name, "seed": s, "set": split, **metrics(y, fn(X), thr[(name, s)]),
                     "train_s": secs, "ms_per_1000": latency(fn, X)})
res = pd.DataFrame(rows); res.to_csv("figs/results_all_runs.csv", index=False)
def summary(split):
    g = res[res.set == split].drop(columns=["seed", "set"]).groupby("model", sort=False)
    m, sd = g.mean(), g.std().fillna(0)
    return pd.DataFrame({c: [f"{m.loc[i, c]:.4f} ± {sd.loc[i, c]:.4f}" for i in m.index] for c in m}, index=m.index).T
print("TEST (mean ± std)"); print(summary("test").to_string())
print("test ransomware prevalence:", yte.mean().round(3), "| MLP parameters:", n_params)
# %%
print("Test metrics without rows whose feature vector also occurs in Train (seed 42)")
print(pd.DataFrame({n: metrics(yte[~te_seen], fn(Xte)[~te_seen], thr[(n, s)]) for (n, s), (fn, _) in zoo.items() if s == 42}).round(4))
# %% [markdown]
# ## Regime-shift stress test
# **Shift 1, environment:** the `extra` part (other OS, BitLocker, REvil variants). Same models, same thresholds.
# %%
print(summary("shift").to_string())
parts = []
for (n, s), (fn, _) in zoo.items():
    if s != 42: continue
    p = fn(Xsh)
    for disk in sh.disk.unique():
        m = (sh.disk == disk).to_numpy(); r = metrics(ysh[m], p[m], thr[(n, s)])
        has_b = bool((ysh[m] == 0).any())
        parts.append({"disk": disk, "model": n, "benign windows": int((ysh[m] == 0).sum()), "Recall": r["Recall"],
                      "FPR": r["FPR"] if has_b else np.nan, "PR-AUC (benign)": r["PR-AUC (benign)"] if has_b else np.nan})
print(pd.DataFrame(parts).sort_values(["disk", "model"]).round(3).to_string(index=False))
# %% [markdown]
# **Shift 2, unseen families:** Cerber, TeslaCrypt and AESCrypt are removed from Train and Validation, all models are refitted
# (preprocessing too), and they are evaluated on the Test and shift runs of those three families.
# %%
HELD = ["Cerber", "TeslaCrypt", "AESCrypt"]
tr2, va2 = tr[~tr.family.isin(HELD)], va[~va.family.isin(HELD)]
un = df[df.split.isin(["test", "shift"]) & df.family.isin(HELD)]
prep2 = fit_prep(tr2); A, B, C = prep2(tr2), prep2(va2), prep2(un); ya, yb = tr2.y.to_numpy(), va2.y.to_numpy()
def unseen():
    out = {}
    for n, mk, p in [("LogReg", make_lr, lr_p), ("RandomForest", make_rf, rf_p), ("HistGB", make_hgb, hg_p)]:
        m = mk(**p).fit(A, ya); out[n] = (proba(m, B), proba(m, C))
    m = train_mlp(A, ya, B, yb, **CFG)[0]; out["MLP"] = (predict(m, B), predict(m, C))
    return out
rows = []
for n, (pb, pc) in cached("unseen", unseen).items():
    t = pick_threshold(yb, pb); f = un.family.to_numpy(); flag = pc >= t
    rows.append({"model": n, **{f"flagged {k}": flag[f == k].mean() for k in HELD}, "PR-AUC (benign)": benign_ap(un.y.to_numpy(), pc)})
print(pd.DataFrame(rows).set_index("model").T.round(3))
print("For Cerber/TeslaCrypt 'flagged' is recall; for AESCrypt (benign) it is the false positive rate.")
# %% [markdown]
# ## Error analysis
# %%
P = {n: zoo[(n, 42)][0](Xte) for n in ["LogReg", "RandomForest", "HistGB", "MLP"]}
H = {n: (P[n] >= thr[(n, 42)]).astype(int) for n in P}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
for a, n in zip(ax, P):
    cm = confusion_matrix(yte, H[n]); a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black" if cm[i, j] / cm[i].sum() < .6 else "white")
    a.set_title(n); a.set_xticks([0, 1], ["benign", "ransom"]); a.set_yticks([0, 1], ["benign", "ransom"]); a.set_xlabel("predicted")
ax[0].set_ylabel("true"); plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=130); plt.show()
t = te.reset_index(drop=True)
print("Share of Test windows flagged, by family")
print(pd.DataFrame({n: pd.Series(H[n]).groupby(t.family).mean() for n in H}).round(3))
# %%
med = tr.replace(np.inf, np.nan).groupby("y")[FEATURES].median()
def show(title, mask, order, pick="median"):
    i = np.flatnonzero(mask)
    print(f"\n=== {title}: {len(i)} windows ===")
    if not len(i): return
    i = i[np.argsort(order[i])]
    i = i[-1] if pick == "max" else i[len(i) // 2]     # "median": a typical case, not the most extreme one
    print(t.loc[i, ["run_id", "window_idx"]].to_string())
    print(pd.DataFrame({"this window": t.loc[i, FEATURES].astype(float), "benign median": med.loc[0], "ransom median": med.loc[1]}).round(3))
    print("scores:", {n: round(float(P[n][i]), 3) for n in P}, "| thresholds:", {n: round(thr[(n, 42)], 3) for n in P})
y = t.y.to_numpy()
show("Case 1: ransomware missed as benign (MLP)", (y == 1) & (H["MLP"] == 0), P["MLP"])
volume = (t.write_ops + t.read_ops).to_numpy()
fp = (y == 0) & (H["MLP"] == 1)
show("Case 2: benign window flagged by MLP (the highest-volume one)", fp, volume, pick="max")
q = float((tr.write_ops + tr.read_ops).quantile(.9))
print("benign false positives:", int(fp.sum()), "| of them above the train 90th volume percentile:", int((fp & (volume > q)).sum()))
show("Case 3: MLP and RandomForest disagree", H["MLP"] != H["RandomForest"], P["MLP"] - P["RandomForest"])
# %% [markdown]
# ### What kind of windows are missed?
# %%
kind = np.select([t.write_ops == 0, t.write_ops < 100], ["no writes", "1-99 writes"], "100+ writes")
for n in H:
    g = pd.DataFrame({"kind": kind, "y": y, "flag": H[n]})
    print(n); print(g.groupby(["y", "kind"]).flag.agg(windows="size", flagged="mean").round(3))
print("Test rows also present in Train, share with no writes:", round(float((t.write_ops[te_seen] == 0).mean()), 3))
# %% [markdown]
# ## Discussion
# **Test set.** Tree ensembles are slightly ahead: benign PR-AUC is 0.918 (HistGB) and 0.912 (RF) against 0.902 (MLP), and at about the same FPR their recall is 0.91 against 0.88 for the MLP.
# The MLP is the cheapest of the three non-linear models at inference (under 1 ms against about 5 ms per 1,000 windows) but the slowest to train.
# Logistic Regression fails (benign PR-AUC 0.41). A likely reason is that the classes are not linearly separable: "ransomware" covers several different patterns.
# The threshold was set for 5% FPR on Validation, but Test FPR is 5.4-6.5%, so a Validation budget is not a guarantee.
# HistGB shows zero seed variance because this configuration has no random component.
#
# **Case 1, missed ransomware.** About 84% of MLP misses are windows with fewer than 100 writes. In windows without writes all write features are missing and imputed,
# so there is almost nothing to decide on. The label comes from the whole run, so a quiet second of a ransomware run is still labelled ransomware (**label noise**).
# With 100+ writes MLP recall is 0.976.
#
# **Case 2, benign false positive.** The brief suggests high-volume bursts, but no MLP false positive lies above the 90th volume percentile of Train.
# The largest one is an Excel window with heavy reading, some read-then-overwrite activity (0.31) and near-maximum entropy in at least one block
# (Office files are compressed containers, which is a plausible cause). This puts it on the ransomware side of the boundary for MLP and RF.
#
# **Case 3, MLP and RF disagree.** A window at the start of a REvil run: 13 writes, no high-entropy blocks, no overwrites. Encryption has probably not started.
# The trees score it above their threshold (correct by label), the MLP below. The trees carve small axis-aligned regions such as "few writes and low sequential share",
# while the MLP has a smoother boundary.
#
# **Class imbalance.** Benign is only 14% of windows and comes from just five programs, so every FPR here rests on limited variety.
#
# **Regime shift.** On the environment shift, RF keeps the best benign PR-AUC (0.74, MLP 0.72, HistGB 0.69), but at the locked threshold the FPR rises to
# 0.17 (MLP), 0.24 (RF) and 0.34 (HistGB). BitLocker is the hardest condition. Logistic Regression keeps a low FPR only because it misses about 40% of ransomware.
# The shift set is also 46% REvil (Sodinokibi) windows, and one of its disk configurations has no benign runs, so its numbers are not directly comparable with Test.
# On unseen families the MLP degrades most gracefully on the benign side (AESCrypt flagged 21% against 41-49% for the trees), with slightly lower recall on Cerber.
#
# ## Limitations
# Five benign programs; labels per run, not per window; laboratory traces; `overwrite_share` depends on how long the run has been observed;
# chronological order is enforced inside each scenario group, not globally.
#
# ## References
# Hirano M., Hodota R., Kobayashi R. RanSAP: An open dataset of ransomware storage access patterns. *FSI: Digital Investigation* 40 (2022) 301314.
