# %% [markdown]
# ## Analysis
# Everything below is computed from the cached predictions and psychophysics results, so it takes minutes and can be re-run freely.
#
# **Statistical plan (pre-specified)**
# - Per-run point estimates are reported as mean ± SD over seeds.
# - Seed-ensemble (logit-averaged) estimates get 95% bootstrap CIs.
# - AUC comparisons use DeLong's test with Holm correction; architecture rankings use Friedman + Nemenyi critical-difference diagrams.
# - Every operating threshold is fixed on the *source* validation set, as it would be at deployment.
# - Psychophysical thresholds come from isotonic psychometric functions, with background-bootstrap CIs.
# - Population effects are tested with a two-way ANOVA (training population × background population, adjusted for architecture).
# - Convergent validity is assessed with Spearman and partial Spearman correlations across the model zoo.
#
# **Hypotheses**
# - H1: architecture rankings change between in-domain and external evaluation.
# - H2: contrast–detail slopes are positive, as predicted for anatomical-noise-limited observers.
# - H3: detectability depends on the background population.
# - H4: blind spots and extra-pulmonary responses differ across architectures.
# - H5: psychophysical sensitivity predicts external AUC.
# - H6: Grad-CAM localisation of ground-truth lesions is imperfect and depends on architecture.

# %%
#@title 21 · Statistical helpers
sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

def youden_thr(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p); t = thr[int(np.argmax(tpr - fpr))]
    return float(t) if np.isfinite(t) else 0.5

def sens_thr(y, p, target=0.95):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p); t = thr[int(np.argmax(tpr >= target))]
    return float(t) if np.isfinite(t) else float(np.max(p))

def bin_metrics(y, p, t):
    y = np.asarray(y).astype(int); yh = (np.asarray(p) >= t).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    sens, spec = tp / max(1, tp + fn), tn / max(1, tn + fp)
    den = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return dict(sens=sens, spec=spec, acc=(tp + tn) / max(1, len(y)), f1=2 * tp / max(1, 2 * tp + fp + fn),
                mcc=(tp * tn - fp * fn) / den, bacc=(sens + spec) / 2)

def ece_score(y, p, bins=15):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e

def fit_temperature(z, y):
    from scipy.optimize import minimize_scalar
    def nll(lt):
        p = np.clip(sig(z / np.exp(lt)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))

def _midrank(x):
    J = np.argsort(x, kind="mergesort"); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T
    return out

def delong(p1, p2, y):
    """Fast DeLong test (Sun & Xu, 2014) for two correlated AUCs on the same cases."""
    y = np.asarray(y).astype(bool); preds = np.vstack([p1, p2]); m, n = y.sum(), (~y).sum()
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan
    X, Y = preds[:, y], preds[:, ~y]
    tx = np.array([_midrank(r) for r in X]); ty = np.array([_midrank(r) for r in Y])
    tz = np.array([_midrank(r) for r in np.hstack([X, Y])])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 1.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    return aucs[0], aucs[1], float(2 * stats.norm.sf(abs(z)))

def holm(pvals):
    p = np.asarray(pvals, float); adj = np.full(len(p), np.nan); ok = np.isfinite(p)
    q = p[ok]; order = np.argsort(q); res = np.empty(len(q)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(q) - r) * q[i]); res[i] = min(1.0, run)
    adj[ok] = res
    return adj

def spearman_ci(x, y, n_boot=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan, len(x)
    rho, p = stats.spearmanr(x, y)[:2]
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(stats.spearmanr(x[i], y[i])[0])
    return rho, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), p, len(x)

def partial_spearman(x, y, z):
    d = pd.DataFrame(dict(x=x, y=y, z=z)).dropna()
    if len(d) < 5:
        return np.nan, np.nan
    r = d.rank(); A = np.c_[np.ones(len(r)), r.z.values]
    ex = r.x.values - A @ np.linalg.lstsq(A, r.x.values, rcond=None)[0]
    ey = r.y.values - A @ np.linalg.lstsq(A, r.y.values, rcond=None)[0]
    rho = np.corrcoef(ex, ey)[0, 1]; df_ = len(d) - 3
    t = rho * math.sqrt(df_ / max(1e-12, 1 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), df_))

def fmt_p(p):
    return "–" if p is None or not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")

# %%
#@title 22 · Per-run metrics (long format) and seed ensembles
ROLE = {("K", "K_test"): "in-domain", ("K", "R_test"): "external", ("R", "R_test"): "in-domain",
        ("R", "K_test"): "external", ("K", "R_ped"): "site-control", ("R", "R_ped"): "site-control",
        ("K", "V_test"): "third-site", ("R", "V_test"): "third-site"}
TEST_COHORTS = ["K_test", "R_test"] + (["V_test"] if HAVE_V else [])
SITE_NAME = {"K_test": "Kermany (pediatric)", "R_test": "RSNA (adult)", "V_test": "VinDr (adult, third site)"}
IN_C = {"K": "K_test", "R": "R_test"}; EX_C = {"K": "R_test", "R": "K_test"}
THR = {}
rows = []
for (d, a, s) in GRID:
    pr = PRED[(d, a, s)]; vc = f"{d}_val"
    zv, yv = pr[vc], YC[vc]; pv = sig(zv)
    T = fit_temperature(zv, yv); ty = youden_thr(yv, pv); t95 = sens_thr(yv, pv, 0.95)
    THR[(d, a, s)] = dict(T=T, youden=ty, s95=t95)
    for c in ("K_test", "R_test", "R_ped") + (("V_test",) if HAVE_V else ()):
        if c not in pr or len(np.unique(YC[c])) < 2:
            continue
        z, y = pr[c], YC[c]; p = sig(z); pT = sig(z / T)
        bm = bin_metrics(y, p, ty); orc = bin_metrics(y, p, youden_thr(y, p)); b95 = bin_metrics(y, p, t95)
        rows.append(dict(direction=d, arch=a, seed=s, cohort=c, role=ROLE[(d, c)], auc=fast_auc(y, z),
                         ap=average_precision_score(y, p), **bm,
                         oracle_sens=orc["sens"], oracle_spec=orc["spec"], s95_sens=b95["sens"], s95_spec=b95["spec"],
                         ece=ece_score(y, p), ece_ts=ece_score(y, pT), brier=float(np.mean((p - y) ** 2)),
                         brier_ts=float(np.mean((pT - y) ** 2)), T=T, val_auc=fast_auc(yv, zv)))
    if "R_test_nn" in pr and len(pr["R_test_nn"]):
        rn = YC["R_test"] == 0
        rows.append(dict(direction=d, arch=a, seed=s, cohort="R_test_nn", role="confounder",
                         fpr_notnormal=float((sig(pr["R_test_nn"]) >= ty).mean()),
                         fpr_normal=float((sig(pr["R_test"][rn]) >= ty).mean())))
    if "V_test_nn" in pr and len(pr["V_test_nn"]):
        vn = YC["V_test"] == 0
        rows.append(dict(direction=d, arch=a, seed=s, cohort="V_test_nn", role="confounder-third-site",
                         fpr_notnormal=float((sig(pr["V_test_nn"]) >= ty).mean()),
                         fpr_normal=float((sig(pr["V_test"][vn]) >= ty).mean())))
MET = pd.DataFrame(rows)
MET.to_csv(os.path.join(P["tables"], "S_metrics_per_run.csv"), index=False)
ENS = {(d, a): {c: np.mean([PRED[(d, a, s)][c] for s in CFG["SEEDS"]], 0) for c in PRED[(d, a, CFG["SEEDS"][0])]}
       for d in DIRECTIONS for a in ARCHS}

def met(d, a, role, col):
    return MET[(MET.direction == d) & (MET.arch == a) & (MET.role == role)][col].values

# %%
#@title 23 · Tables 5–9: model zoo, discrimination, operating point, calibration, threshold transfer
tab5 = pd.DataFrame([dict(Architecture=ARCH_LABEL[a], Family=ARCH_SPECS[a]["family"], Pretraining=(
    "CheXpert (TorchXRayVision)" if ARCH_SPECS[a]["kind"] == "xrv" else "ImageNet-1k"), **{
    "Params (M)": EFF.loc[a, "params_m"], "GFLOPs": EFF.loc[a, "gflops"], "Size (MB)": EFF.loc[a, "size_mb"],
    "CPU latency (ms, 2 threads)": EFF.loc[a, "cpu_ms_median"],
    "GPU throughput (img/s, T4 AMP)": (EFF.loc[a, "gpu_img_s"] if EFF.loc[a, "gpu_img_s"] is not None and
                                       np.isfinite(EFF.loc[a, "gpu_img_s"] or np.nan) else np.nan)}) for a in ARCHS])
save_table(tab5, "T5_model_zoo_efficiency", "Model zoo and computational cost at 224×224 input (single-channel). "
           "Latency: median of 30 single-image forward passes on 2 CPU threads (edge proxy).")

rows = []
for d in DIRECTIONS:
    best_a = max(ARCHS, key=lambda a: fast_auc(YC[EX_C[d]], ENS[(d, a)][EX_C[d]]))
    pv = [delong(ENS[(d, a)][EX_C[d]], ENS[(d, best_a)][EX_C[d]], YC[EX_C[d]])[2] if a != best_a else np.nan for a in ARCHS]
    pv = holm(pv)
    for a, p_ in zip(ARCHS, pv):
        ein = auc_ci(YC[IN_C[d]], ENS[(d, a)][IN_C[d]]); eex = auc_ci(YC[EX_C[d]], ENS[(d, a)][EX_C[d]])
        din, dex = met(d, a, "in-domain", "auc"), met(d, a, "external", "auc")
        rows.append({"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a],
                     "In-domain AUC (mean ± SD)": fmt_msd(din), "In-domain AUC, ensemble [95% CI]": fmt_ci(*ein),
                     "External AUC (mean ± SD)": fmt_msd(dex), "External AUC, ensemble [95% CI]": fmt_ci(*eex),
                     "ΔAUC (in − ext)": fmt_msd(din - dex) if len(din) == len(dex) else "–",
                     "DeLong p vs best external (Holm)": "best" if a == best_a else fmt_p(p_)})
tab6 = pd.DataFrame(rows)
save_table(tab6, "T6_discrimination", "Discrimination in-domain and across populations on identical held-out test sets. "
           "Ensembles average logits over seeds; DeLong tests compare each model with the best external model (Holm-adjusted).")

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
        for role in ("in-domain", "external"):
            for k, lab in (("sens", "Sens"), ("spec", "Spec"), ("f1", "F1"), ("mcc", "MCC")):
                r[f"{lab} ({role})"] = fmt_msd(met(d, a, role, k), 2)
        rows.append(r)
save_table(pd.DataFrame(rows), "T7_operating_point", "Operating-point metrics at the Youden threshold fixed on the source "
           "validation set (mean ± SD over seeds).")

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
        for role in ("in-domain", "external"):
            r[f"ECE ({role})"] = fmt_msd(met(d, a, role, "ece"))
            r[f"ECE after TS ({role})"] = fmt_msd(met(d, a, role, "ece_ts"))
            r[f"Brier ({role})"] = fmt_msd(met(d, a, role, "brier"))
        rows.append(r)
save_table(pd.DataFrame(rows), "T8_calibration", "Calibration (15-bin ECE, Brier score) before and after temperature "
           "scaling fitted on the source validation set. The Kermany validation split comes from the official training "
           "pool and is almost perfectly separable (validation AUC ≥ 0.997), so temperature scaling fitted on it cannot "
           "correct the miscalibration seen on the official Kermany test set.")

def local_recalibration(z, y, n, reps=20, seed=0):
    rng = np.random.default_rng(seed); out = []
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    for _ in range(reps):
        k1 = max(2, int(round(n * len(pos) / len(y)))); k0 = max(2, n - k1)
        if k1 >= len(pos) or k0 >= len(neg):
            break
        cal = np.r_[rng.choice(pos, k1, replace=False), rng.choice(neg, k0, replace=False)]
        rest = np.setdiff1d(np.arange(len(y)), cal)
        t = youden_thr(y[cal], sig(z[cal])); out.append(bin_metrics(y[rest], sig(z[rest]), t))
    return (np.mean([o["sens"] for o in out]), np.mean([o["spec"] for o in out])) if out else (np.nan, np.nan)

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        z, y = ENS[(d, a)][EX_C[d]], YC[EX_C[d]]
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a],
             "Sens/Spec @ source threshold": f"{np.mean(met(d, a, 'external', 'sens')):.2f} / {np.mean(met(d, a, 'external', 'spec')):.2f}",
             "Sens/Spec @ target-optimal (oracle)": f"{np.mean(met(d, a, 'external', 'oracle_sens')):.2f} / {np.mean(met(d, a, 'external', 'oracle_spec')):.2f}",
             "Sens @ source 95%-sens point": f"{np.mean(met(d, a, 'external', 's95_sens')):.2f}"}
        for n in (50, 100, 200):
            se, sp = local_recalibration(z, y, n)
            r[f"Sens/Spec after local recalibration (n={n})"] = f"{se:.2f} / {sp:.2f}"
        rows.append(r)
save_table(pd.DataFrame(rows), "T9_threshold_transfer", "Threshold transfer across populations and the effect of "
           "re-selecting the threshold on n labelled local images (seed ensemble; 20 random draws per n).")

# %%
#@title 24 · Figures 5–9: training curves, ROC, in-domain vs external, critical-difference diagrams, reliability
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), sharey=True)
for ax, d in zip(axes, DIRECTIONS):
    for a in ARCHS:
        h = pd.DataFrame(RUNS[(RUNS.direction == d) & (RUNS.arch == a) & (RUNS.seed == CFG["SEEDS"][0])].history.iloc[0])
        ax.plot(h.epoch, h.val_auc, color=ARCH_COLOR[a], marker=ARCH_MARK[a], ms=2.5, label=ARCH_LABEL[a])
    ax.set_title(f"Trained on {POP_LABEL[d]}"); ax.set_xlabel("Epoch"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("Validation AUC")
fig.tight_layout(); legend_below(fig, axes, ncol=4)
savefig(fig, "F5_training_curves", "Validation AUC per epoch (seed 0). Early stopping on validation AUC (patience "
        f"{CFG['PATIENCE']}); the best epoch was retained.")

nT = len(TEST_COHORTS)
fig, axes = plt.subplots(2, nT, figsize=(DOUBLE * 0.4 * nT, DOUBLE * 0.8), squeeze=False)
for i, d in enumerate(DIRECTIONS):
    for j, c in enumerate(TEST_COHORTS):
        ax = axes[i, j]
        for a in ARCHS:
            fpr, tpr, _ = roc_curve(YC[c], ENS[(d, a)][c])
            ax.plot(fpr, tpr, color=ARCH_COLOR[a], lw=1.1, label=f"{ARCH_LABEL[a]} ({fast_auc(YC[c], ENS[(d, a)][c]):.3f})")
        ax.plot([0, 1], [0, 1], ":", c="grey"); ax.set_aspect("equal")
        ax.set_title(f"Train {POP_LABEL[d].split()[0].lower()} → {SITE_NAME[c].split(' (')[0]}\n({ROLE[(d, c)]})", fontsize=7.5)
        ax.legend(fontsize=5, loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", title="AUC",
                  title_fontsize=5.5, handlelength=1.2, borderpad=0.3)
        ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
fig.tight_layout()
savefig(fig, "F6_roc_crossed", "ROC curves of seed-ensembled models in the fully crossed design (rows: training population; "
        "columns: test population" + ("; right: VinDr-CXR, a third site never used for training" if HAVE_V else "") + "). Legend: AUC.")

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), sharex=True)
for ax, d in zip(axes, DIRECTIONS):
    order = sorted(ARCHS, key=lambda a: np.mean(met(d, a, "external", "auc")))
    for y_, a in enumerate(order):
        i_, e_ = met(d, a, "in-domain", "auc"), met(d, a, "external", "auc")
        ax.plot([e_.mean(), i_.mean()], [y_, y_], color="#999999", lw=1, zorder=1)
        ax.errorbar(i_.mean(), y_, xerr=i_.std(ddof=1) if len(i_) > 1 else None, fmt="o", color=ARCH_COLOR[a], ms=5, zorder=2)
        ax.errorbar(e_.mean(), y_, xerr=e_.std(ddof=1) if len(e_) > 1 else None, fmt="o", mfc="white", color=ARCH_COLOR[a], ms=5, zorder=2)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([ARCH_LABEL[a] for a in order])
    ax.set_title(f"Trained on {POP_LABEL[d]}"); ax.set_xlabel("AUC")
h_in, = axes[0].plot([], [], "o", c="k", ms=5); h_ex, = axes[0].plot([], [], "o", mfc="white", c="k", ms=5)
fig.tight_layout()
legend_below(fig, handles=[h_in, h_ex], labels=["in-domain test", "external (cross-population) test"], ncol=2)
savefig(fig, "F7_generalization_gap", "In-domain (filled) versus cross-population (open) AUC per architecture "
        "(mean ± SD over seeds), sorted by external AUC.")

def cd_diagram(ax, avg_ranks, names, cd, title, lo=0.25, hi=0.75):
    """Demšar (2006) critical-difference diagram; rank 1 (best) on the right, labels outside the rank scale."""
    k = len(avg_ranks); order = np.argsort(avg_ranks); r = np.asarray(avg_ranks)[order]; nm = [names[i] for i in order]
    X = lambda v: hi - (min(max(v, 1), k) - 1) / (k - 1) * (hi - lo)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.16); ax.axis("off")
    ya = 0.88
    ax.hlines(ya, X(k), X(1), color="k", lw=0.8)
    for t in range(1, k + 1):
        ax.vlines(X(t), ya - 0.025, ya + 0.025, color="k", lw=0.8)
        ax.text(X(t), ya + 0.04, str(t), ha="center", va="bottom", fontsize=6)
    cd_end = min(1 + cd, k)
    ax.hlines(1.06, X(cd_end), X(1), color="k", lw=1.2); ax.vlines([X(1), X(cd_end)], 1.04, 1.08, color="k", lw=0.8)
    ax.text((X(1) + X(cd_end)) / 2, 1.09, f"CD = {cd:.2f}" + (" (exceeds rank range)" if 1 + cd > k else ""),
            ha="center", va="bottom", fontsize=6)
    cliques, last = [], -1
    for i in range(k):
        j = max(j for j in range(i, k) if r[j] - r[i] <= cd)
        if j > i and j > last:
            cliques.append((i, j)); last = j
    for n_, (i, j) in enumerate(cliques):
        yb = ya - 0.07 - 0.045 * n_
        ax.hlines(yb, X(r[j]) - 0.006, X(r[i]) + 0.006, color="#ec4647", lw=2.2)
    top = ya - 0.12 - 0.045 * len(cliques); half = (k + 1) // 2; step = (top - 0.04) / max(1, half - 1)
    for i, (rv, n) in enumerate(zip(r, nm)):
        right = i < half
        y = top - (i if right else k - 1 - i) * step
        xe = hi + 0.012 if right else lo - 0.012
        ax.plot([X(rv), X(rv), xe], [ya, y, y], color="k", lw=0.6)
        ax.text(xe + (0.006 if right else -0.006), y, f"{n} ({rv:.2f})", ha="left" if right else "right",
                va="center", fontsize=6)
    ax.set_title(title, fontsize=8, loc="left")

Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
fried_rows = []
F_ROLES = ["in-domain", "external"] + (["third-site"] if HAVE_V else [])
fig, axes = plt.subplots(len(F_ROLES), 1, figsize=(DOUBLE, 1.95 * len(F_ROLES)))
for ax, role in zip(axes, F_ROLES):
    M = MET[MET.role == role].pivot_table(index=["direction", "seed"], columns="arch", values="auc")[ARCHS]
    ranks = M.rank(axis=1, ascending=False); avg = ranks.mean().values
    N, k = len(M), len(ARCHS); cd = Q_ALPHA[k] * math.sqrt(k * (k + 1) / (6.0 * N))
    try:
        fr = stats.friedmanchisquare(*[M[a].values for a in ARCHS]) if N >= 2 else None
    except ValueError:
        fr = None
    fried_rows.append(dict(Evaluation=role, Blocks=N, **{"Friedman χ²": fr.statistic if fr else np.nan,
                                                         "p": fmt_p(fr.pvalue) if fr else "–", "Nemenyi CD": cd},
                           **{ARCH_LABEL[a]: v for a, v in zip(ARCHS, avg)}))
    cd_diagram(ax, avg, [ARCH_LABEL[a] for a in ARCHS], cd,
               f"{role.capitalize().replace('Third-site', 'Third site (VinDr)')} ranks (N={N} blocks; "
               f"Friedman p={fmt_p(fr.pvalue) if fr else '–'})")
fig.tight_layout()
savefig(fig, "F8_critical_difference", "Critical-difference diagrams (Friedman + Nemenyi, α = 0.05) of AUC ranks across "
        "blocks (training population × seed). Red bars join architectures that are not significantly different. "
        "Comparing panels shows how rankings change between in-domain and external evaluation.")
save_table(pd.DataFrame(fried_rows), "S_friedman_ranks", "Friedman test and average AUC ranks (1 = best).")

fig, axes = plt.subplots(2, 2, figsize=(DOUBLE * 0.8, DOUBLE * 0.8))
s0 = CFG["SEEDS"][0]
for i, d in enumerate(DIRECTIONS):
    for j, c in enumerate(("K_test", "R_test")):
        ax = axes[i, j]
        for a in ARCHS:
            p, y = sig(PRED[(d, a, s0)][c]), YC[c]
            edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
            xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ax.plot(xs, ys, marker=ARCH_MARK[a], ms=2.5, color=ARCH_COLOR[a], lw=1, label=ARCH_LABEL[a])
        ax.plot([0, 1], [0, 1], ":", c="grey"); ax.set_aspect("equal")
        ax.set_title(f"Train {POP_LABEL[d].split()[0].lower()} → test {'pediatric' if c == 'K_test' else 'adult'} ({ROLE[(d, c)]})")
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
fig.tight_layout(); legend_below(fig, axes, ncol=4)
savefig(fig, "F9_reliability", "Reliability diagrams (10 bins, ≥5 cases per bin; seed 0) in the crossed design. "
        "Deviation from the diagonal indicates miscalibration, which worsens across populations.")

# %%
#@title 25 · Subgroups, confounder class and the site-only control (Tables 10–11, Figures 19–20)
rt = meta.loc[EIDX["R_test"]].copy()
rt["age_bin"] = pd.cut(rt.age, [17, 39, 59, 120], labels=["18–39", "40–59", "≥60"])
SUBGROUPS = [("View", "PA", rt.view == "PA"), ("View", "AP", rt.view == "AP"), ("Sex", "Female", rt.sex == "F"),
             ("Sex", "Male", rt.sex == "M")] + [("Age", str(b), rt.age_bin == b) for b in ["18–39", "40–59", "≥60"]]
rows, forest = [], []
for gname, lvl, mask in SUBGROUPS:
    m = mask.values; y = YC["R_test"][m]
    r = {"Subgroup": f"{gname}: {lvl}", "N": int(m.sum()), "Prevalence": float(y.mean()) if m.sum() else np.nan}
    for d in DIRECTIONS:
        aucs = []
        for a in ARCHS:
            v = auc_ci(y, ENS[(d, a)]["R_test"][m], n_boot=300) if len(np.unique(y)) == 2 else (np.nan,) * 3
            aucs.append(v[0]); forest.append(dict(direction=d, arch=a, sub=f"{gname}: {lvl}", auc=v[0], lo=v[1], hi=v[2]))
        aucs = np.array(aucs, float)
        r[f"AUC, {POP_LABEL[d]}-trained ({ROLE[(d, 'R_test')]}) mean [min–max]"] = (
            f"{np.nanmean(aucs):.3f} [{np.nanmin(aucs):.3f}–{np.nanmax(aucs):.3f}]" if np.isfinite(aucs).any() else "–")
    rows.append(r)
save_table(pd.DataFrame(rows), "T10_subgroups", "Subgroup AUC on the adult RSNA test set (seed ensembles; mean and range "
           "across the eight architectures). AP (portable) radiographs are a known acquisition confounder.")
forest = pd.DataFrame(forest)
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), sharey=True)
subs = [f"{g}: {l}" for g, l, _ in SUBGROUPS]
for ax, d in zip(axes, DIRECTIONS):
    for k_, a in enumerate(ARCHS):
        f_ = forest[(forest.direction == d) & (forest.arch == a)].set_index("sub").reindex(subs)
        yv = np.arange(len(subs)) + (k_ - 3.5) * 0.08
        ax.errorbar(f_.auc, yv, xerr=[f_.auc - f_.lo, f_.hi - f_.auc], fmt=ARCH_MARK[a], color=ARCH_COLOR[a], ms=2.5,
                    lw=0.6, label=ARCH_LABEL[a])
    ax.set_yticks(range(len(subs))); ax.set_yticklabels(subs); ax.invert_yaxis(); ax.margins(x=0.08)
    ax.set_title(f"{POP_LABEL[d]}-trained → adult test ({ROLE[(d, 'R_test')]})"); ax.set_xlabel("AUC (95% CI)")
    for yy in np.arange(len(subs) - 1) + 0.5:
        ax.axhline(yy, color="0.85", lw=0.5)
    ax.grid(axis="y", visible=False)
fig.tight_layout(); legend_below(fig, axes, ncol=4)
savefig(fig, "F19_subgroups", "Subgroup AUC (95% bootstrap CI) on the adult test set by view, sex and age for each architecture.")

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        cf = MET[(MET.direction == d) & (MET.arch == a) & (MET.role == "confounder")]
        ped = auc_ci(YC["R_ped"], ENS[(d, a)]["R_ped"], n_boot=500) if "R_ped" in ENS[(d, a)] and len(np.unique(YC["R_ped"])) == 2 else (np.nan,) * 3
        rows.append({"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a],
                     "FPR on adult normals": fmt_msd(cf.fpr_normal.values, 2),
                     "FPR on 'not normal, no opacity'": fmt_msd(cf.fpr_notnormal.values, 2),
                     "AUC Kermany test": f"{fast_auc(YC['K_test'], ENS[(d, a)]['K_test']):.3f}",
                     "AUC RSNA pediatric (<18 y)": fmt_ci(*ped),
                     "AUC RSNA adult": f"{fast_auc(YC['R_test'], ENS[(d, a)]['R_test']):.3f}"})
save_table(pd.DataFrame(rows), f"T11_confounder_and_site_control", "Specificity against non-pneumonia abnormalities "
           "(false-positive rate at the source threshold) and decomposition of the shift: RSNA children share the "
           f"site with RSNA adults and the age group with Kermany (n = {len(EIDX['R_ped'])}).")

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.8, 2.3), sharey=True)
cls_r = np.r_[np.where(YC["R_test"] == 1, 2, 0), np.ones(len(EIDX["R_test_nn"]), int)]
for ax, d in zip(axes, DIRECTIONS):
    data = []
    for k_ in (0, 1, 2):
        vals = [sig(np.r_[ENS[(d, a)]["R_test"], ENS[(d, a)].get("R_test_nn", np.zeros(0))])[cls_r == k_] for a in ARCHS]
        data.append(np.concatenate(vals) if vals else np.zeros(1))
    parts = ax.violinplot([v if len(v) else np.zeros(1) for v in data], showmedians=True, widths=0.8)
    for pc_, col in zip(parts["bodies"], (PALETTE[0], PALETTE[3], PALETTE[1])):
        pc_.set_facecolor(col); pc_.set_alpha(0.5); pc_.set_edgecolor("none")
    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        if key in parts:
            parts[key].set_color("0.25"); parts[key].set_linewidth(0.8)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Normal", "Not normal,\nno opacity", "Opacity"])
    ax.set_title(f"{POP_LABEL[d]}-trained"); ax.set_ylabel("Predicted probability" if d == DIRECTIONS[0] else "")
fig.tight_layout()
savefig(fig, "F20_confounder", "Predicted pneumonia probability on adult RSNA radiographs by reference class, pooled over "
        "architectures (seed ensembles). Non-pneumonia abnormalities attract intermediate scores.")

# Size-stratified Kermany AUC: is discrimination preserved when image width (a strong acquisition shortcut) is held fixed?
kt = meta.loc[EIDX["K_test"]]; yk = np.asarray(YC["K_test"]).astype(int); wk = kt.orig_w.values.astype(float)
WBIN = pd.qcut(wk, 5, labels=False, duplicates="drop")
MIN_BIN = 2 if SMOKE else 10

def strat_auc(y, z, bins, min_n=MIN_BIN):
    """Within-stratum AUC pooled over strata (weights n_pos·n_neg) = probability that a pneumonia image outranks a normal
    image of similar width. Returns (AUC, strata used, fraction of all positive–negative pairs that are comparable)."""
    num = den = 0.0; used = 0
    for b in np.unique(bins):
        m = bins == b; n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if n1 >= min_n and n0 >= min_n:
            num += fast_auc(y[m], z[m]) * n1 * n0; den += n1 * n0; used += 1
    return (num / den if den else np.nan), used, den / max(1, y.sum() * (len(y) - y.sum()))

def strat_auc_ci(y, z, bins, n_boot=300, seed=0):
    est = strat_auc(y, z, bins); rng = np.random.default_rng(seed)
    groups = [np.nonzero(bins == b)[0] for b in np.unique(bins)]; bs = []
    for _ in range(n_boot):
        ib = np.concatenate([rng.choice(g, len(g)) for g in groups])
        bs.append(strat_auc(y[ib], z[ib], bins[ib])[0])
    bs = np.asarray(bs, float)
    return est, (tuple(np.nanpercentile(bs, [2.5, 97.5])) if np.isfinite(bs).any() else (np.nan, np.nan))

sgn = 1.0 if fast_auc(yk, wk) >= 0.5 else -1.0
(sw, nbw, cov), (lw_, hw_) = strat_auc_ci(yk, sgn * wk, WBIN)
rows = [{"Training population": "–", "Model": "Image width alone (reference)", "AUC overall": f"{fast_auc(yk, sgn * wk):.3f}",
         "AUC within width quintiles": fmt_ci(sw, lw_, hw_), "ΔAUC": f"{sw - fast_auc(yk, sgn * wk):+.3f}",
         "ρ(score, width): normals": "–", "ρ(score, width): pneumonia": "–"}]
SIZE_STRAT_NUM = []
for d in DIRECTIONS:
    for a in ARCHS:
        z = ENS[(d, a)]["K_test"]; o = auc_ci(yk, z, n_boot=300)
        (st, _, _), (lo, hi) = strat_auc_ci(yk, z, WBIN)
        nrm = yk == 0
        rho_n = stats.spearmanr(z[nrm], wk[nrm]).correlation if nrm.sum() > 3 else np.nan
        rho_p = stats.spearmanr(z[~nrm], wk[~nrm]).correlation if (~nrm).sum() > 3 else np.nan
        SIZE_STRAT_NUM.append(dict(direction=d, arch=a, auc=o[0], auc_strat=st, rho_normal=rho_n, rho_pneu=rho_p))
        rows.append({"Training population": f"{POP_LABEL[d]} ({ROLE[(d, 'K_test')]})", "Model": ARCH_LABEL[a],
                     "AUC overall": fmt_ci(*o), "AUC within width quintiles": fmt_ci(st, lo, hi), "ΔAUC": f"{st - o[0]:+.3f}",
                     "ρ(score, width): normals": f"{rho_n:.2f}", "ρ(score, width): pneumonia": f"{rho_p:.2f}"})
SIZE_STRAT = pd.DataFrame(rows); SIZE_STRAT_NUM = pd.DataFrame(SIZE_STRAT_NUM)
save_table(SIZE_STRAT, "S_size_stratified_auc", "Kermany test AUC with image width held approximately fixed (seed "
           f"ensembles). Within-quintile AUC: pneumonia vs normal images compared only within the same width quintile "
           f"(strata with ≥ {MIN_BIN} images per class; {nbw} of {len(np.unique(WBIN))} quintiles usable, covering "
           f"{100 * cov:.0f}% of all positive–negative pairs; 95% CI from 300 within-stratum bootstrap replicates). A large "
           "drop from the overall AUC means part of the discrimination is associated with image size. Adult-trained "
           "models never saw Kermany labels and so cannot have learned its size–label association: their drop and "
           "their score–width correlation therefore measure what image size stands for in the images themselves "
           "(e.g. patient age and body size), and serve as the reference for judging the pediatric-trained models. "
           "ρ: Spearman correlation between the model score and the original width within each class.")

# %%
#@title 25b · Third external site, VinDr-CXR (Table 18, Figure 22)
if HAVE_V:
    rows, V_SITE = [], []
    for d in DIRECTIONS:
        best_v = max(ARCHS, key=lambda a: fast_auc(YC["V_test"], ENS[(d, a)]["V_test"]))
        pv = holm([delong(ENS[(d, a)]["V_test"], ENS[(d, best_v)]["V_test"], YC["V_test"])[2] if a != best_v else np.nan
                   for a in ARCHS])
        for a, p_ in zip(ARCHS, pv):
            v = auc_ci(YC["V_test"], ENS[(d, a)]["V_test"]); cf = MET[(MET.direction == d) & (MET.arch == a)
                                                                     & (MET.role == "confounder-third-site")]
            V_SITE.append(dict(direction=d, arch=a, auc_v=v[0], auc_v_lo=v[1], auc_v_hi=v[2],
                               auc_in=fast_auc(YC[IN_C[d]], ENS[(d, a)][IN_C[d]]),
                               auc_ext=fast_auc(YC[EX_C[d]], ENS[(d, a)][EX_C[d]])))
            rows.append({"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a],
                         "AUC VinDr, ensemble [95% CI]": fmt_ci(*v), "AUC VinDr (mean ± SD)": fmt_msd(met(d, a, "third-site", "auc")),
                         "DeLong p vs best on VinDr (Holm)": "best" if a == best_v else fmt_p(p_),
                         "Sens / Spec @ source threshold": f"{np.mean(met(d, a, 'third-site', 'sens')):.2f} / "
                                                           f"{np.mean(met(d, a, 'third-site', 'spec')):.2f}",
                         "FPR on VinDr other abnormalities": fmt_msd(cf.fpr_notnormal.values, 2),
                         "AUC in-domain / cross-population / VinDr": f"{V_SITE[-1]['auc_in']:.3f} / {V_SITE[-1]['auc_ext']:.3f} / {v[0]:.3f}"})
    V_SITE = pd.DataFrame(V_SITE)
    rho_rank = spearman_ci(V_SITE.auc_ext, V_SITE.auc_v)
    save_table(pd.DataFrame(rows), "T18_third_site_vindr", "External validation on a third site never used for training: "
               f"VinDr-CXR (two hospitals in Hanoi, Vietnam; {int(YC['V_test'].sum())} opacity / {int((YC['V_test'] == 0).sum())} "
               f"normal radiographs; {len(EIDX.get('V_test_nn', []))} radiographs with other abnormalities). Opacity = at "
               "least two of three radiologists marked consolidation, infiltration or lung opacity; normal = every reader "
               "reported no finding. Thresholds were fixed on the source validation set. Across the 16 seed ensembles, "
               f"cross-population AUC and VinDr AUC correlate with Spearman ρ = {rho_rank[0]:.2f} "
               f"[{rho_rank[1]:.2f}, {rho_rank[2]:.2f}].")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    for ax, d in zip(axes[:2], DIRECTIONS):
        order = sorted(ARCHS, key=lambda a: fast_auc(YC["V_test"], ENS[(d, a)]["V_test"]))
        for y_, a in enumerate(order):
            vals = [fast_auc(YC[c], ENS[(d, a)][c]) for c in TEST_COHORTS]
            ax.plot([min(vals), max(vals)], [y_, y_], color="0.8", lw=1, zorder=1)
            for c, mk, fc in zip(TEST_COHORTS, ("o", "s", "D"), ("full", "none", "full")):
                ax.plot(fast_auc(YC[c], ENS[(d, a)][c]), y_, mk, ms=4.5, color=ARCH_COLOR[a],
                        mfc=ARCH_COLOR[a] if c == IN_C[d] else ("white" if c == EX_C[d] else "0.25"), zorder=2)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([ARCH_LABEL[a] for a in order], fontsize=6)
        ax.set_title(f"{chr(97 + DIRECTIONS.index(d))}  Trained on {POP_LABEL[d]}", fontsize=7.5, loc="left")
        ax.set_xlabel("AUC (seed ensemble)")
    ax = axes[2]
    cls_v = np.r_[np.where(YC["V_test"] == 1, 2, 0), np.ones(len(EIDX["V_test_nn"]), int)]
    for k_, d in enumerate(DIRECTIONS):
        pv_ = np.concatenate([sig(np.r_[ENS[(d, a)]["V_test"], ENS[(d, a)]["V_test_nn"]]) for a in ARCHS])
        cv_ = np.tile(cls_v, len(ARCHS))
        parts = ax.violinplot([pv_[cv_ == q] for q in (0, 1, 2)], positions=np.arange(3) + (k_ - 0.5) * 0.36,
                              widths=0.32, showmedians=True)
        for b_ in parts["bodies"]:
            b_.set_facecolor(POP_COLOR[d]); b_.set_alpha(0.45); b_.set_edgecolor("none")
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            parts[key].set_color("0.25"); parts[key].set_linewidth(0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Normal", "Other\nabnormality", "Opacity"], fontsize=6.5)
    ax.set_ylabel("Predicted probability"); ax.set_title("c  VinDr score by reference class", fontsize=7.5, loc="left")
    fig.tight_layout()
    legend_below(fig, handles=[plt.Line2D([], [], ls="", marker="o", color="0.3", ms=4.5),
                               plt.Line2D([], [], ls="", marker="s", mfc="white", color="0.3", ms=4.5),
                               plt.Line2D([], [], ls="", marker="D", mfc="0.25", color="0.3", ms=4.5),
                               Patch(color=POP_COLOR["K"], alpha=0.45), Patch(color=POP_COLOR["R"], alpha=0.45)],
                 labels=["in-domain test", "cross-population test", "VinDr third site",
                         f"{POP_LABEL['K']}-trained", f"{POP_LABEL['R']}-trained"], ncol=5)
    savefig(fig, "F22_third_site", "Third external site (VinDr-CXR, Vietnam). (a, b) AUC of every seed-ensembled "
            "architecture on its in-domain test set, the other training population and VinDr, sorted by VinDr AUC. (c) "
            "Predicted probability on VinDr radiographs by reference class, pooled over architectures; other abnormalities "
            "without opacity attract intermediate scores, as on RSNA (Figure 20).")
else:
    print("Third site not available: Table 18 and Figure 22 skipped.")
