"""Revision statistics computed only from the released result tables (no images, no GPU).

Usage:  python part11_revision_stats.py <tables_dir> <out_dir>

Reads S_psi_robustness_per_run.csv, S_psychophysics_per_run.csv, S_psychophysics_pc_long.csv,
S_real_vs_twin_long.csv and S_real_removal_per_run.csv, and writes:
  R1_psi_association_cluster.csv  cluster-aware association of pre-deployment signals with site AUC
  R2_selection_regret.csv         AUC lost when the deployed model is chosen by each signal
  R3_psi_anova_full.csv           full two-way ANOVA table of PSI (with residual df) + architecture-level check
  R4_real_twin_agreement.csv      CCC, Spearman and Bland-Altman agreement of real vs synthetic-twin detection
  R5_psi_common_contrasts.csv     PSI restricted to the contrast set shared by all backgrounds (c <= 0.40)
  R6_psi_seed_reliability.csv     between-seed reliability (ICC) of PSI within architectures
  revision_stats_summary.txt      the numbers quoted in the manuscript
Units: a trained model (run) = architecture x training cohort x seed. The resampling unit for confidence
intervals is the architecture (configuration), so the three seeds of a configuration always move together.
"""
import itertools, math, os, sys
import numpy as np
import pandas as pd
from scipy import stats

TAB, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261210)
B = 10000
LOG = []
def log(s):
    print(s); LOG.append(s)

def _rank(a):
    return stats.rankdata(np.asarray(a, float))

def sp(x, y):
    """Spearman rho (average ranks for ties)."""
    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else np.nan

ROB = pd.read_csv(os.path.join(TAB, "S_psi_robustness_per_run.csv"))
TARGET_NAME = {"auc_v": "VinDr AUC (images disjoint from PSI backgrounds)", "ext_auc": "Cross-cohort AUC (Kermany <-> RSNA, full test set)"}
SIGNALS = {"PSI on target-site normals": ("psi", 1), "In-domain test AUC": ("in_auc", 1),
           "False-positive rate on target-site normals (sign reversed)": ("norm_fpr", -1),
           "Mean score on target-site normals (sign reversed)": ("norm_mean", -1)}

def cluster_boot(g, f, B=B):
    """Percentile CI from resampling whole architectures (all seeds of a drawn architecture enter together)."""
    archs = sorted(g.arch.unique()); g = g.sort_values(["arch", "seed"]).reset_index(drop=True)
    rows_of = [np.flatnonzero(g.arch.values == a) for a in archs]; vals = []
    cols = {c: g[c].values for c in g.columns if g[c].dtype.kind in "fi"}
    for _ in range(B):
        pick = rng.integers(0, len(archs), len(archs))
        idx = np.concatenate([rows_of[i] for i in pick])
        v = f({c: a[idx] for c, a in cols.items()})
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5])

def arch_perm_p(g, xcol, ycol, sign):
    """Exact permutation test that swaps whole architectures (seed order kept): 8! relabellings."""
    archs = sorted(g.arch.unique()); g = g.sort_values(["arch", "seed"])
    X = np.stack([sign * g[g.arch == a][xcol].values for a in archs]); Y = np.stack([g[g.arch == a][ycol].values for a in archs])
    obs = abs(sp(X.ravel(), Y.ravel())); cnt = tot = 0
    for perm in itertools.permutations(range(len(archs))):
        tot += 1; cnt += abs(sp(X[list(perm)].ravel(), Y.ravel())) >= obs - 1e-12
    return cnt / tot

def exact_perm_p_means(x, y):
    obs = abs(sp(x, y)); cnt = tot = 0
    for perm in itertools.permutations(range(len(x))):
        tot += 1; cnt += abs(sp(np.asarray(x)[list(perm)], y)) >= obs - 1e-12
    return cnt / tot

rows, regret_rows = [], []
for tgt, ycol in [("auc_v", "auc_disjoint"), ("ext_auc", "auc")]:   # cross-cohort: only 34 Kermany normals are disjoint
    for d, dname in [("K", "Kermany-trained"), ("R", "RSNA-trained")]:
        g = ROB[(ROB.target == tgt) & (ROB.direction == d)].copy()
        if g[ycol].isna().all():
            ycol_ = "auc"
        else:
            ycol_ = ycol
        res = {}
        for sname, (xcol, sign) in SIGNALS.items():
            rho = sp(sign * g[xcol], g[ycol_])
            lo, hi = cluster_boot(g, lambda gb: sp(sign * gb[xcol], gb[ycol_]))
            p_perm = arch_perm_p(g, xcol, ycol_, sign)
            m = g.groupby("arch")[[xcol, ycol_]].mean()
            rho_arch = sp(sign * m[xcol], m[ycol_]); p_arch = exact_perm_p_means(sign * m[xcol].values, m[ycol_].values)
            dev = g.assign(dx=g[xcol] - g.groupby("arch")[xcol].transform("mean"),
                           dy=g[ycol_] - g.groupby("arch")[ycol_].transform("mean"))
            rho_dev = sp(sign * dev.dx, dev.dy)
            loao = [sp(sign * g[g.arch != a][xcol], g[g.arch != a][ycol_]) for a in sorted(g.arch.unique())]
            res[sname] = (xcol, sign)
            rows.append(dict(target=TARGET_NAME[tgt], training=dname, signal=sname, n_configurations=g.arch.nunique(),
                             n_runs=len(g), rho_runs=rho, ci_cluster_lo=lo, ci_cluster_hi=hi, p_arch_permutation=p_perm,
                             rho_arch_means=rho_arch, p_arch_means_exact=p_arch, rho_seed_deviation=rho_dev,
                             loao_min=min(loao), loao_max=max(loao), n_normals_disjoint=int(g.n_norm_disjoint.min())))
        # PSI minus each competing signal, architecture-cluster bootstrap of the difference in rho
        xs, ss = SIGNALS["PSI on target-site normals"]
        for sname, (xcol, sign) in SIGNALS.items():
            if xcol == "psi":
                continue
            f = lambda gb: sp(gb[xs], gb[ycol_]) - sp(sign * gb[xcol], gb[ycol_])
            lo, hi = cluster_boot(g, f)
            rows.append(dict(target=TARGET_NAME[tgt], training=dname, signal=f"Delta rho: PSI minus {sname}",
                             n_configurations=g.arch.nunique(), n_runs=len(g), rho_runs=f(g), ci_cluster_lo=lo, ci_cluster_hi=hi))
        # selection regret: choose the configuration with the best signal (seed means), and per seed
        m = g.groupby("arch").mean(numeric_only=True)
        best = m[ycol_].max()
        for sname, (xcol, sign) in list(SIGNALS.items()) + [("Random choice (expected)", (None, 0))]:
            if xcol is None:
                reg_m = float((best - m[ycol_]).mean())
                reg_s = float(np.mean([(g[g.seed == s][ycol_].max() - g[g.seed == s][ycol_]).mean() for s in sorted(g.seed.unique())]))
            else:
                reg_m = float(best - m.loc[(sign * m[xcol]).idxmax(), ycol_])
                reg_s = float(np.mean([gs[ycol_].max() - gs.loc[(sign * gs[xcol]).idxmax(), ycol_]
                                       for _, gs in g.groupby("seed")]))
            regret_rows.append(dict(target=TARGET_NAME[tgt], training=dname, signal=sname,
                                    regret_configuration_means=reg_m, regret_single_seed_mean=reg_s,
                                    best_auc=best))
R1 = pd.DataFrame(rows); R1.to_csv(os.path.join(OUT, "R1_psi_association_cluster.csv"), index=False)
R2 = pd.DataFrame(regret_rows); R2.to_csv(os.path.join(OUT, "R2_selection_regret.csv"), index=False)

# ---------------------------------------------------------------- R3: ANOVA in full + architecture-level check
import statsmodels.formula.api as smf
import statsmodels.api as sm
PR = pd.read_csv(os.path.join(TAB, "S_psychophysics_per_run.csv"))
A_ = PR[PR.bg.isin(["K", "R"])].rename(columns={"direction": "train"})
fit = smf.ols("psi ~ C(train) * C(bg) + C(arch)", data=A_).fit()
an = sm.stats.anova_lm(fit, typ=2)
an["partial_eta2"] = an.sum_sq / (an.sum_sq + an.loc["Residual", "sum_sq"])
an.loc["Residual", "partial_eta2"] = np.nan
an["share_of_total_SS"] = an.sum_sq / an.sum_sq.sum()
an["n_observations"] = len(A_)
an.to_csv(os.path.join(OUT, "R3_psi_anova_full.csv"))
mm = A_.groupby(["arch", "train"]).psi.mean().unstack()
w = stats.wilcoxon(mm["R"], mm["K"], alternative="two-sided")
log(f"ANOVA n={len(A_)} (48 models x 2 backgrounds), residual df={int(an.loc['Residual','df'])}; "
    + "; ".join(f"{i}: F={r.F:.1f}, partial eta2={r.partial_eta2:.2f}, share of total SS={r.share_of_total_SS:.2f}"
                for i, r in an.drop('Residual').iterrows()))
log(f"Architecture-level check: RSNA-trained PSI > Kermany-trained PSI in {(mm['R'] > mm['K']).sum()}/8 architectures, "
    f"Wilcoxon p={w.pvalue:.4f}; median paired difference {np.median(mm['R'] - mm['K']):.3f}")

# ---------------------------------------------------------------- R4: real vs twin agreement
RT = pd.read_csv(os.path.join(TAB, "S_real_vs_twin_long.csv"))
def ccc(x, y):
    x, y = np.asarray(x), np.asarray(y); mx, my = x.mean(), y.mean()
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (mx - my) ** 2)
r4 = []
for (d, bg), g in RT[(RT.source == "all") & (RT.k == 1.0)].groupby(["direction", "bg"]):
    diff = g.pc_real - g.pc_twin; sd = diff.std(ddof=1)
    r4.append(dict(training=d, background=bg, n_models=len(g), ccc=ccc(g.pc_real, g.pc_twin),
                   spearman=sp(g.pc_real, g.pc_twin), mean_diff=diff.mean(), loa_lo=diff.mean() - 1.96 * sd,
                   loa_hi=diff.mean() + 1.96 * sd))
g = RT[(RT.source == "all")]
diff = g.pc_real - g.pc_twin; sd = diff.std(ddof=1)
r4.append(dict(training="all", background="all", n_models=len(g), ccc=ccc(g.pc_real, g.pc_twin),
               spearman=sp(g.pc_real, g.pc_twin), mean_diff=diff.mean(), loa_lo=diff.mean() - 1.96 * sd,
               loa_hi=diff.mean() + 1.96 * sd))
for (d, bg), g in RT[(RT.source == "all")].groupby(["direction", "bg"]):    # pooled over 0.5x, 1x, 2x density (as in T19)
    r4.append(dict(training=d, background=bg, densities="0.5,1,2", n_models=len(g), ccc=ccc(g.pc_real, g.pc_twin),
                   spearman=sp(g.pc_real, g.pc_twin), mean_diff=(g.pc_real - g.pc_twin).mean()))
R4 = pd.DataFrame(r4); R4.to_csv(os.path.join(OUT, "R4_real_twin_agreement.csv"), index=False)
log("Real vs twin (per model and background): " + "; ".join(
    f"{r.training}/{r.background}{' pooled densities' if isinstance(r.densities, str) else ' x1'}: CCC {r.ccc:.2f}, "
    f"rho {r.spearman:.2f}, bias {r.mean_diff:+.3f}" + (f" [LoA {r.loa_lo:+.3f}, {r.loa_hi:+.3f}]" if np.isfinite(r.loa_lo) else "")
    for r in R4.assign(densities=R4.get("densities")).itertuples()))

# ---------------------------------------------------------------- R5: PSI on the common contrast set (c <= 0.40)
PL = pd.read_csv(os.path.join(TAB, "S_psychophysics_pc_long.csv"))
log(f"pc_long experiments: {sorted(PL.exp.unique())}")
cd = PL[PL.exp == "cd"]
chk = cd[cd.physical].groupby(["direction", "arch", "seed", "bg"]).pc.apply(lambda s: np.mean(2 * (s - 0.5))).rename("psi_recomputed")
chk = chk.reset_index().merge(PR[["direction", "arch", "seed", "bg", "psi"]], on=["direction", "arch", "seed", "bg"])
log(f"PSI recomputed from pc_long vs released PSI: max abs difference {np.abs(chk.psi_recomputed - chk.psi).max():.2e} "
    f"over {len(chk)} model x background cells")
common = cd[cd.contrast <= 0.40 + 1e-9].groupby(["direction", "arch", "seed", "bg"]).pc.apply(
    lambda s: np.mean(2 * (s - 0.5))).rename("psi_common").reset_index()
log(f"Contrast levels in Omega: " + "; ".join(f"{b}: {sorted(cd[(cd.bg == b) & cd.physical].contrast.unique())}" for b in sorted(cd.bg.unique())))
v = common[common.bg == "V"].merge(ROB[ROB.target == "auc_v"][["direction", "arch", "seed", "psi", "auc_disjoint"]],
                                    on=["direction", "arch", "seed"])
r5 = []
for d, g in v.groupby("direction"):
    r5.append(dict(training=d, rho_psi_full=sp(g.psi, g.auc_disjoint), rho_psi_common=sp(g.psi_common, g.auc_disjoint),
                   rho_full_vs_common=sp(g.psi, g.psi_common)))
R5 = pd.DataFrame(r5); R5.to_csv(os.path.join(OUT, "R5_psi_common_contrasts.csv"), index=False)
log("VinDr PSI on common contrasts (c <= 0.40): " + "; ".join(
    f"{r.training}: rho(AUC) full {r.rho_psi_full:.2f} vs common {r.rho_psi_common:.2f} (full~common rho {r.rho_full_vs_common:.2f})"
    for r in R5.itertuples()))

# ---------------------------------------------------------------- R6: between-seed reliability of PSI
def icc1(g, col):
    k = g.groupby("arch")[col].count().iloc[0]; grand = g[col].mean(); a = g.arch.nunique()
    msb = k * ((g.groupby("arch")[col].mean() - grand) ** 2).sum() / (a - 1)
    msw = ((g[col] - g.groupby("arch")[col].transform("mean")) ** 2).sum() / (a * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)
r6 = []
for (d, bg), g in PR.groupby(["direction", "bg"]):
    r6.append(dict(training=d, background=bg, icc1_psi=icc1(g, "psi"), n_configurations=g.arch.nunique(), seeds=3))
R6 = pd.DataFrame(r6); R6.to_csv(os.path.join(OUT, "R6_psi_seed_reliability.csv"), index=False)
log("ICC(1) of PSI across seeds: " + "; ".join(f"{r.training}-trained/{r.background} bg {r.icc1_psi:.2f}" for r in R6.itertuples()))

# ---------------------------------------------------------------- summary lines
for r in R1.itertuples():
    if r.signal.startswith("Delta"):
        log(f"[{r.target} | {r.training}] {r.signal}: {r.rho_runs:+.2f} [{r.ci_cluster_lo:+.2f}, {r.ci_cluster_hi:+.2f}]")
    else:
        log(f"[{r.target} | {r.training}] {r.signal}: rho {r.rho_runs:.2f} [{r.ci_cluster_lo:.2f}, {r.ci_cluster_hi:.2f}], "
            f"arch-perm p {r.p_arch_permutation:.4f}; arch means rho {r.rho_arch_means:.2f} (exact p {r.p_arch_means_exact:.4f}); "
            f"seed-dev rho {r.rho_seed_deviation:.2f}; LOAO {r.loao_min:.2f}-{r.loao_max:.2f}; normals {r.n_normals_disjoint}")
for r in R2.itertuples():
    log(f"[regret | {r.target} | {r.training}] {r.signal}: configuration {r.regret_configuration_means:.3f}, "
        f"single-seed {r.regret_single_seed_mean:.3f} (best {r.best_auc:.3f})")
open(os.path.join(OUT, "revision_stats_summary.txt"), "w", encoding="utf8").write("\n".join(LOG) + "\n")
