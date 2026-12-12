"""Final-revision checks computed from cached scores (no images, no models, no GPU).

Usage:  python part13_final_checks.py <drive_root> <tables_dir> <out_dir>

<drive_root> is the notebook's Drive folder (psy/, real/, cache/ subfolders); <tables_dir> holds the released tables.
Writes to <out_dir>:
  F1_aspect_ratio.csv          original image aspect ratios by cohort (the pipeline resizes to 256 x 256 without padding)
  F2_psi_background_n.csv      PSI on VinDr normals recomputed from random subsets of n backgrounds (stability, ranking)
  F3_real_twin_clustered.csv   real vs synthetic-twin agreement with radiograph-clustered bootstrap CIs, by noise-floor stratum
  F4_regret_bootstrap.csv      selection regret with configuration-bootstrap intervals
  F5_anova_three_backgrounds.csv  PSI ANOVA with all three background cohorts; mixed model with configuration and run effects
  final_checks_summary.txt     the numbers quoted in the manuscript
"""
import itertools, math, os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

DRIVE, TAB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261211)
LOG = []
def log(s):
    print(s); LOG.append(s)

ARCHS = ["resnet50", "densenet121", "densenet_cxr", "effnet_b0", "mobilenet_v3", "convnext_t", "deit_s", "swin_t"]
DIRS, SEEDS = ["K", "R"], [0, 1, 2]
RUNS = [(d, a, s) for d in DIRS for a in ARCHS for s in SEEDS]
rid = lambda d, a, s: f"{d}_{a}_s{s}"

def sp(x, y):
    rx, ry = stats.rankdata(np.asarray(x, float)), stats.rankdata(np.asarray(y, float))
    rx = rx - rx.mean(); ry = ry - ry.mean(); den = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else np.nan

def win_rates(stim, clean):
    """Per-stimulus share of normal backgrounds scored lower (ties 1/2): the mean over stimuli is the unpaired 2AFC PC."""
    c = np.sort(clean)
    return (np.searchsorted(c, stim, "left") + np.searchsorted(c, stim, "right")) / (2.0 * len(c))

# ------------------------------------------------------------------ F1: original aspect ratio by cohort
meta = pd.read_csv(os.path.join(DRIVE, "cache", "meta.csv"))
vm = pd.read_csv(os.path.join(DRIVE, "cache", "vindr_meta.csv"))
rows = []
for name, d in [("Kermany (all)", meta[meta.dataset == "kermany"]), ("RSNA (all)", meta[meta.dataset == "rsna"]),
                ("VinDr-CXR external", vm)]:
    ar = (d.orig_w / d.orig_h).astype(float).dropna()
    rows.append(dict(cohort=name, n=len(ar), width_median=float(d.orig_w.median()), height_median=float(d.orig_h.median()),
                     aspect_median=float(ar.median()), aspect_q25=float(ar.quantile(.25)), aspect_q75=float(ar.quantile(.75)),
                     aspect_p5=float(ar.quantile(.05)), aspect_p95=float(ar.quantile(.95)),
                     share_square_within_5pct=float(np.mean(np.abs(ar - 1) <= 0.05)),
                     share_distorted_over_20pct=float(np.mean(np.abs(np.log(ar)) > math.log(1.2)))))
F1 = pd.DataFrame(rows); F1.to_csv(os.path.join(OUT, "F1_aspect_ratio.csv"), index=False)
for r in F1.itertuples():
    log(f"Aspect ratio (width/height) {r.cohort}: n={r.n}, median {r.aspect_median:.3f} [IQR {r.aspect_q25:.3f}, "
        f"{r.aspect_q75:.3f}; 5-95% {r.aspect_p5:.3f}-{r.aspect_p95:.3f}], within 5% of square {r.share_square_within_5pct:.2f}, "
        f"distorted by >20% {r.share_distorted_over_20pct:.2f}")

# ------------------------------------------------------------------ F2: PSI vs number of VinDr backgrounds
ROB = pd.read_csv(os.path.join(TAB, "S_psi_robustness_per_run.csv"))
rob_v = ROB[ROB.target == "auc_v"].set_index(["direction", "arch", "seed"])
dv = [f for f in os.listdir(os.path.join(DRIVE, "psy")) if f.startswith("design_V_")][0]
DV = pd.read_csv(os.path.join(DRIVE, "psy", dv))
V_LIMIT = 0.627                                         # airless-lung density of VinDr normals (median heart-equivalent c)
sel = (DV.exp == "cd") & DV.valid & (DV.contrast <= V_LIMIT)
cond = DV.loc[sel, ["size", "contrast", "morph"]].astype(str).agg("|".join, axis=1).values
cond_codes, cond_idx = np.unique(cond, return_inverse=True)
bg_of = DV.loc[sel, "bg"].values.astype(int); n_bg = int(DV.bg.max() + 1)
log(f"VinDr PSI: {len(cond_codes)} focal conditions x {n_bg} backgrounds")
SC = {}
for d, a, s in RUNS:
    z = np.load(os.path.join(DRIVE, "psy", "V_" + rid(d, a, s) + ".npz"))
    SC[(d, a, s)] = (z["V_stim"][sel.values], z["V_clean"])

def psi_subset(stim, clean, keep):
    """PSI from the backgrounds in `keep` (boolean over backgrounds): lesion images and normals both restricted."""
    m = keep[bg_of]
    w = win_rates(stim[m], clean[keep])
    pc = np.bincount(cond_idx[m], weights=w, minlength=len(cond_codes)) / np.maximum(np.bincount(cond_idx[m], minlength=len(cond_codes)), 1)
    return float(np.mean(2 * (pc - 0.5)))

full = {r: psi_subset(*SC[r], np.ones(n_bg, bool)) for r in RUNS}
chk = max(abs(full[(d, a, s)] - rob_v.loc[(d, a, s), "psi"]) for d, a, s in RUNS)
log(f"PSI recomputed from per-stimulus scores matches the released per-run PSI (max |diff| = {chk:.2e})")
auc_v = {r: float(rob_v.loc[r, "auc_disjoint"]) for r in RUNS}

def summarise(psis):
    out = {}
    for d in DIRS:
        rr = [r for r in RUNS if r[0] == d]
        x = np.array([psis[r] for r in rr]); y = np.array([auc_v[r] for r in rr])
        xm = np.array([np.mean([psis[(d, a, s)] for s in SEEDS]) for a in ARCHS])
        ym = np.array([np.mean([auc_v[(d, a, s)] for s in SEEDS]) for a in ARCHS])
        fm = np.array([np.mean([full[(d, a, s)] for s in SEEDS]) for a in ARCHS])
        out[d] = dict(rho_runs=sp(x, y), rho_means=sp(xm, ym), rank_agreement_with_full=sp(xm, fm),
                      regret=float(ym.max() - ym[int(np.argmax(xm))]), top_same=int(np.argmax(xm) == np.argmax(fm)))
    return out

rows = []
ref = summarise(full)
for d in DIRS:
    rows.append(dict(n_backgrounds=n_bg, draw=0, training=d, **ref[d],
                     psi_sd_within_run=0.0))
N_DRAW = 1000
for n in (10, 25, 50, 75):
    for k in range(N_DRAW):
        keep = np.zeros(n_bg, bool); keep[rng.choice(n_bg, n, replace=False)] = True
        ps = {r: psi_subset(*SC[r], keep) for r in RUNS}
        res = summarise(ps)
        for d in DIRS:
            rows.append(dict(n_backgrounds=n, draw=k + 1, training=d, **res[d],
                             psi_abs_dev=float(np.mean([abs(ps[r] - full[r]) for r in RUNS if r[0] == d]))))
F2 = pd.DataFrame(rows); F2.to_csv(os.path.join(OUT, "F2_psi_background_n.csv"), index=False)
for d in DIRS:
    log(f"[{d}-trained] full 100 backgrounds: rho runs {ref[d]['rho_runs']:.2f}, rho means {ref[d]['rho_means']:.2f}, regret {ref[d]['regret']:.3f}")
    for n in (10, 25, 50, 75):
        g = F2[(F2.training == d) & (F2.n_backgrounds == n)]
        q = lambda c: f"{g[c].median():.2f} [{g[c].quantile(.025):.2f}, {g[c].quantile(.975):.2f}]"
        log(f"   n={n}: rho runs {q('rho_runs')}; rank agreement of configuration PSI with n=100 {q('rank_agreement_with_full')}; "
            f"same top configuration {g.top_same.mean():.2f}; regret median {g.regret.median():.3f}, 95th pct {g.regret.quantile(.95):.3f}, "
            f"share zero {np.mean(g.regret == 0):.2f}; mean |PSI_n - PSI_100| {g.psi_abs_dev.median():.3f}")

# ------------------------------------------------------------------ F3: real vs twin, clustered by source radiograph
les = pd.read_csv(os.path.join(DRIVE, "real", [f for f in os.listdir(os.path.join(DRIVE, "real")) if f.startswith("lesions_")][0]))
les = les.sort_values("lesion").reset_index(drop=True)
thr = {s: np.nanpercentile(les[les.source == s].dens_null, 95) for s in ("R", "V")}
les["above_floor"] = [r.dens > thr[r.source] for r in les.itertuples()]
log(f"Real lesions: {len(les)} ({les.source.value_counts().to_dict()}) from "
    f"{les.groupby('source').cache_idx.nunique().to_dict()} radiographs; lesions per radiograph max "
    f"{les.groupby(['source', 'cache_idx']).size().max()}; above the 95th percentile of the noise floor "
    f"{les.groupby('source').above_floor.mean().round(2).to_dict()}")
RT = pd.read_csv(os.path.join(TAB, "S_real_vs_twin_long.csv"))
W = {}                                                  # per-lesion win rates (run, bg, k, kind) -> (600,)
for d, a, s in RUNS:
    z = np.load(os.path.join(DRIVE, "real", rid(d, a, s) + ".npz"))
    for bg in ("K", "R", "V"):
        for k in ("0.5", "1", "2"):
            for kind in ("tp", "tw"):
                W[(d, a, s, bg, k, kind)] = win_rates(z[f"{kind}_{bg}_{k}"], z[f"clean_{bg}"])
# check against the released PC values
x = RT[(RT.source == "all")].copy()
x["pc_chk"] = [W[(r.direction, r.arch, r.seed, r.bg, f"{r.k:g}", "tp")].mean() for r in x.itertuples()]
log(f"Real-opacity PC recomputed per lesion matches the released values (max |diff| = {np.abs(x.pc_chk - x.pc_real).max():.2e})")

def ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))

def agreement(weights):
    """CCC and mean difference of real vs twin PC; weights over the 600 lesions (bootstrap multiplicities or a stratum)."""
    out = {}
    for d in DIRS + ["all"]:
        for bg in ("K", "R", "V", "all"):
            pr, pt = [], []
            for r in RUNS:
                if d != "all" and r[0] != d:
                    continue
                for b_ in (("K", "R", "V") if bg == "all" else (bg,)):
                    for k in ("0.5", "1", "2"):
                        pr.append(np.average(W[(*r, b_, k, "tp")], weights=weights))
                        pt.append(np.average(W[(*r, b_, k, "tw")], weights=weights))
            pr, pt = np.array(pr), np.array(pt)
            out[(d, bg)] = (ccc(pr, pt), float(np.mean(pr - pt)), sp(pr, pt), float(np.std(pr - pt, ddof=1)))
    return out

strata = {"all lesions": np.ones(len(les)), "above noise floor (95th pct)": les.above_floor.values.astype(float),
          "at or below noise floor": (~les.above_floor.values).astype(float)}
clusters = les.source + "_" + les.cache_idx.astype(str); cl_ids = clusters.unique()
cl_rows = [np.flatnonzero(clusters.values == c) for c in cl_ids]
B3 = 400
rows = []
for sname, wv in strata.items():
    est = agreement(wv)
    boots = []
    for _ in range(B3):
        pick = rng.integers(0, len(cl_ids), len(cl_ids))
        mult = np.bincount(np.concatenate([cl_rows[i] for i in pick]), minlength=len(les)).astype(float) * wv
        boots.append(agreement(mult))
    for key, (c_, md, rho, sdd) in est.items():
        bc = np.array([b[key][0] for b in boots]); bm = np.array([b[key][1] for b in boots])
        rows.append(dict(stratum=sname, n_lesions=int(wv.sum()), training=key[0], background=key[1], ccc=c_,
                         ccc_lo=np.percentile(bc, 2.5), ccc_hi=np.percentile(bc, 97.5), mean_diff_real_minus_twin=md,
                         md_lo=np.percentile(bm, 2.5), md_hi=np.percentile(bm, 97.5), spearman=rho,
                         loa_lo=md - 1.96 * sdd, loa_hi=md + 1.96 * sdd))
F3 = pd.DataFrame(rows); F3.to_csv(os.path.join(OUT, "F3_real_twin_clustered.csv"), index=False)
for r in F3[(F3.background == "all") | (F3.training == "all")].itertuples():
    log(f"{r.stratum} (n={r.n_lesions}) train={r.training} bg={r.background}: CCC {r.ccc:.2f} [{r.ccc_lo:.2f}, {r.ccc_hi:.2f}], "
        f"real-twin {r.mean_diff_real_minus_twin:+.3f} [{r.md_lo:+.3f}, {r.md_hi:+.3f}], LoA {r.loa_lo:+.3f} to {r.loa_hi:+.3f}, rho {r.spearman:.2f}")
for r in F3[(F3.stratum == "all lesions") & (F3.training != "all") & (F3.background != "all")].itertuples():
    log(f"  all lesions {r.training}/{r.background}: CCC {r.ccc:.2f} [{r.ccc_lo:.2f}, {r.ccc_hi:.2f}]")

# ------------------------------------------------------------------ F4: regret with configuration-bootstrap intervals
SIG = {"PSI": ("psi", 1), "In-domain AUC": ("in_auc", 1), "FPR on normals (low is good)": ("norm_fpr", -1)}
rows = []
for d in DIRS:
    g = rob_v.reset_index(); g = g[g.direction == d]
    m = g.groupby("arch").mean(numeric_only=True)
    for sname, (col, sign) in list(SIG.items()) + [("Random choice", (None, 0))]:
        def reg(mm):
            if col is None:
                return float((mm.auc_disjoint.max() - mm.auc_disjoint).mean())
            return float(mm.auc_disjoint.max() - mm.auc_disjoint.values[int(np.argmax(sign * mm[col].values))])
        obs = reg(m); bs = []
        for _ in range(10000):
            pick = rng.integers(0, len(m), len(m)); bs.append(reg(m.iloc[pick]))
        bs = np.array(bs)
        rows.append(dict(training=d, signal=sname, regret=obs, boot_median=float(np.median(bs)),
                         boot_p95=float(np.percentile(bs, 95)), boot_lo=float(np.percentile(bs, 2.5)),
                         boot_hi=float(np.percentile(bs, 97.5)), share_zero=float(np.mean(bs == 0))))
F4 = pd.DataFrame(rows); F4.to_csv(os.path.join(OUT, "F4_regret_bootstrap.csv"), index=False)
for r in F4.itertuples():
    log(f"Regret [{r.training}] {r.signal}: {r.regret:.3f}; configuration bootstrap 95% interval {r.boot_lo:.3f} to {r.boot_hi:.3f}, "
        f"zero in {r.share_zero:.2f} of resamples")

# ------------------------------------------------------------------ F5: ANOVA with three background cohorts; mixed model
import statsmodels.formula.api as smf
import statsmodels.api as sm
PR = pd.read_csv(os.path.join(TAB, "S_psychophysics_per_run.csv")).rename(columns={"direction": "train"})
rows = []
for name, sub in [("Kermany + RSNA backgrounds (primary)", PR[PR.bg.isin(["K", "R"])]), ("all three background cohorts", PR)]:
    fit = smf.ols("psi ~ C(train) * C(bg) + C(arch)", data=sub).fit()
    an = sm.stats.anova_lm(fit, typ=2)
    an["partial_eta2"] = an.sum_sq / (an.sum_sq + an.loc["Residual", "sum_sq"]); an["share_SS"] = an.sum_sq / an.sum_sq.sum()
    for eff, r in an.iterrows():
        rows.append(dict(model=f"OLS type II, {name}", n=len(sub), effect=eff, df=r.df, F=r.F, p=r["PR(>F)"],
                         partial_eta2=r.partial_eta2, share_SS=r.share_SS))
    log(f"ANOVA {name}: n={len(sub)}, residual df={int(an.loc['Residual', 'df'])}; " + "; ".join(
        f"{e}: F={r.F:.1f}, share SS {r.share_SS:.2f}" for e, r in an.drop('Residual').iterrows()))
sub = PR[PR.bg.isin(["K", "R"])].copy(); sub["run"] = sub.train + "_" + sub.arch + "_" + sub.seed.astype(str)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mm = smf.mixedlm("psi ~ C(train) * C(bg)", sub, groups="arch", vc_formula={"run": "0 + C(run)"}).fit(reml=True)
for name, val in mm.params.items():
    if name in mm.bse:
        ci = mm.conf_int().loc[name] if name in mm.conf_int().index else (np.nan, np.nan)
        rows.append(dict(model="Mixed model: configuration random intercept, run nested within configuration", n=len(sub),
                         effect=name, estimate=val, se=mm.bse[name], ci_lo=ci[0], ci_hi=ci[1],
                         p=mm.pvalues.get(name, np.nan)))
log("Mixed model (configuration random intercept; run variance component): " + "; ".join(
    f"{k} {v:+.3f} [{mm.conf_int().loc[k][0]:+.3f}, {mm.conf_int().loc[k][1]:+.3f}]" for k, v in mm.fe_params.items()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "F5_anova_three_backgrounds.csv"), index=False)


# ------------------------------------------------------------------ F6: lesion elongation (geometry sensitivity)
# The pipeline resizes every radiograph to a square, so anatomy is compressed along one axis (Kermany images are wider
# than tall, VinDr images taller than wide). Lesions are drawn in the network's input space with a random aspect ratio
# (0.65 to 1.0) and orientation, so the existing design already contains rounder and more elongated lesions. PSI is
# recomputed separately for the more elongated and the rounder half of the stimuli.
LIM = {"K": 0.455, "R": 0.521, "V": 0.627}
rows = []
for pop in ("K", "R", "V"):
    fdes = [f for f in os.listdir(os.path.join(DRIVE, "psy")) if f.startswith(f"design_{pop}_")][0]
    Dd = pd.read_csv(os.path.join(DRIVE, "psy", fdes))
    s_ = (Dd.exp == "cd") & Dd.valid & (Dd.contrast <= LIM[pop])
    asp = Dd.loc[s_, "aspect"].values; med = float(np.median(asp))
    cc = Dd.loc[s_, ["size", "contrast", "morph"]].astype(str).agg("|".join, axis=1).values
    codes, ci_ = np.unique(cc, return_inverse=True)
    for d, a, sd in RUNS:
        z = np.load(os.path.join(DRIVE, "psy", ("V_" if pop == "V" else "") + rid(d, a, sd) + ".npz"))
        wv = win_rates(z[f"{pop}_stim"][s_.values], z[f"{pop}_clean"])
        out = dict(direction=d, arch=a, seed=sd, bg=pop, aspect_median=med)
        for name, m in (("psi_all", np.ones(len(asp), bool)), ("psi_elongated", asp < med), ("psi_round", asp >= med)):
            pc = np.bincount(ci_[m], weights=wv[m], minlength=len(codes)) / np.maximum(np.bincount(ci_[m], minlength=len(codes)), 1)
            out[name] = float(np.mean(2 * (pc - 0.5)))
        rows.append(out)
F6 = pd.DataFrame(rows); F6.to_csv(os.path.join(OUT, "F6_psi_lesion_elongation.csv"), index=False)
for (d, pop), g in F6.groupby(["direction", "bg"]):
    log(f"Elongation [{d}-trained, {pop} backgrounds]: PSI round {g.psi_round.median():.3f} vs elongated {g.psi_elongated.median():.3f} "
        f"(median over runs; aspect split at {g.aspect_median.iloc[0]:.2f}); Spearman round vs elongated over runs {sp(g.psi_round, g.psi_elongated):.2f}")
for d in DIRS:
    g = F6[(F6.direction == d) & (F6.bg == "V")]
    y = [auc_v[(r.direction, r.arch, r.seed)] for r in g.itertuples()]
    log(f"RQ2 [{d}-trained] rho(PSI, VinDr AUC): all {sp(g.psi_all, y):.2f}, round half {sp(g.psi_round, y):.2f}, elongated half {sp(g.psi_elongated, y):.2f}")

# ------------------------------------------------------------------ F7: configuration-level PSI with background-bootstrap CIs
# A configuration's PSI is the mean of its three seed PSIs. Uncertainty from the finite set of normal backgrounds:
# backgrounds are resampled with replacement (every stimulus built on a background moves with it, and the same draw is
# applied to all models so that differences between configurations keep their pairing).
def weighted_psi(stim, clean, bg_stim, bg_clean_w, cidx, ncond):
    order = np.argsort(clean); cs = clean[order]; cw = np.cumsum(bg_clean_w[order]); tot = cw[-1]
    il = np.searchsorted(cs, stim, "left"); ir = np.searchsorted(cs, stim, "right")
    below = np.where(il > 0, cw[np.maximum(il - 1, 0)], 0.0); upto = np.where(ir > 0, cw[np.maximum(ir - 1, 0)], 0.0)
    win = (below + upto) / (2 * tot); ws = bg_clean_w[bg_stim]
    pc = np.bincount(cidx, weights=win * ws, minlength=ncond) / np.maximum(np.bincount(cidx, weights=ws, minlength=ncond), 1e-12)
    return float(np.mean(2 * (pc - 0.5)))
B7 = 200; rows = []
for pop in ("K", "R", "V"):
    fdes = [f for f in os.listdir(os.path.join(DRIVE, "psy")) if f.startswith(f"design_{pop}_")][0]
    Dd = pd.read_csv(os.path.join(DRIVE, "psy", fdes))
    s_ = ((Dd.exp == "cd") & Dd.valid & (Dd.contrast <= LIM[pop])).values
    cc = Dd.loc[s_, ["size", "contrast", "morph"]].astype(str).agg("|".join, axis=1).values
    codes, ci_ = np.unique(cc, return_inverse=True); bgs = Dd.loc[s_, "bg"].values.astype(int); nb = int(Dd.bg.max() + 1)
    sc = {}
    for d, a, sd in RUNS:
        z = np.load(os.path.join(DRIVE, "psy", ("V_" if pop == "V" else "") + rid(d, a, sd) + ".npz"))
        sc[(d, a, sd)] = (z[f"{pop}_stim"][s_], z[f"{pop}_clean"])
    est = {r: weighted_psi(*sc[r], bgs, np.ones(nb), ci_, len(codes)) for r in RUNS}
    boot = {r: [] for r in RUNS}
    for _ in range(B7):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        for r in RUNS:
            boot[r].append(weighted_psi(*sc[r], bgs, w, ci_, len(codes)))
    for d in DIRS:
        for a in ARCHS:
            e = np.mean([est[(d, a, sd)] for sd in SEEDS]); bm = np.mean([boot[(d, a, sd)] for sd in SEEDS], 0)
            rows.append(dict(training=d, arch=a, bg=pop, psi=e, ci_lo=float(np.percentile(bm, 2.5)), ci_hi=float(np.percentile(bm, 97.5)),
                             seed_sd=float(np.std([est[(d, a, sd)] for sd in SEEDS], ddof=1))))
F7 = pd.DataFrame(rows); F7.to_csv(os.path.join(OUT, "F7_psi_configuration_ci.csv"), index=False)
for (d, pop), g in F7.groupby(["training", "bg"]):
    log(f"Configuration PSI [{d}-trained, {pop} bg]: CI half-width median {np.median((g.ci_hi - g.ci_lo) / 2):.3f}, range of PSI {g.psi.min():.3f}-{g.psi.max():.3f}")

open(os.path.join(OUT, "final_checks_summary.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
print("done")
