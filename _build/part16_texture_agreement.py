# part16_texture_agreement.py
# Real-versus-twin agreement for texture-preserving real opacities (sigma = 1.5 px) next to the released smooth
# extraction (sigma = 6 px), both at the measured density (k = 1). Reads only cached scores:
#   <drive>/real/<run>.npz       clean_{K,R,V}, tp_{bg}_1, tw_{bg}_1      (released, sigma = 6)
#   <models>/tex_<run>.npz       tp15_{bg}, tw15_{bg}  (+ tp6_{bg} for the first runs, a rebuild check)
#   <models>/M2_lesions.csv      the same 600 lesions with sigma-specific densities and noise floors
# Usage: python -I part16_texture_agreement.py <drive_root> <models_dir> <out_dir>
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

DRIVE, MOD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
ARCHS = ["resnet50", "densenet121", "densenet_cxr", "effnet_b0", "mobilenet_v3", "convnext_t", "deit_s", "swin_t"]
DIRS, SEEDS, BGS = ["K", "R"], [0, 1, 2], ("K", "R", "V")
RUNS = [(d, a, s) for d in DIRS for a in ARCHS for s in SEEDS]
rid = lambda d, a, s: f"{d}_{a}_s{s}"
rng = np.random.default_rng(2026)
LOG = []
def log(m):
    print(m); LOG.append(m)

def win_rates(stim, clean):
    c = np.sort(clean)
    return (np.searchsorted(c, stim, "left") + np.searchsorted(c, stim, "right")) / (2.0 * len(c))

def ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))

les = pd.read_csv(os.path.join(MOD, "M2_lesions.csv")).sort_values("lesion").reset_index(drop=True)
missing = [rid(*r) for r in RUNS if not os.path.exists(os.path.join(MOD, f"tex_{rid(*r)}.npz"))]
if missing:
    sys.exit(f"missing texture scores for {len(missing)} runs: {missing[:4]} ...")

W = {}
chk = []
for r in RUNS:
    z6 = np.load(os.path.join(DRIVE, "real", rid(*r) + ".npz")); zt = np.load(os.path.join(MOD, f"tex_{rid(*r)}.npz"))
    for bg in BGS:
        cl = z6[f"clean_{bg}"]
        W[(*r, bg, "6", "tp")] = win_rates(z6[f"tp_{bg}_1"], cl); W[(*r, bg, "6", "tw")] = win_rates(z6[f"tw_{bg}_1"], cl)
        W[(*r, bg, "1.5", "tp")] = win_rates(zt[f"tp15_{bg}"], cl); W[(*r, bg, "1.5", "tw")] = win_rates(zt[f"tw15_{bg}"], cl)
        if f"tp6_{bg}" in zt.files:                   # released scores: GPU with autocast (AMP); part14: CPU FP32
            dl = zt[f"tp6_{bg}"] - z6[f"tp_{bg}_1"]
            chk.append((np.median(np.abs(dl)), np.std(cl), abs(win_rates(zt[f"tp6_{bg}"], cl).mean() - win_rates(z6[f"tp_{bg}_1"], cl).mean())))
log(f"Rebuild check (sigma = 6 transplants rebuilt in part14, CPU FP32, vs released cache, GPU mixed precision), {len(chk)} run-background pairs: "
    f"median |logit difference| {max(c[0] for c in chk):.3f} at most (logit SD of normals {min(c[1] for c in chk):.1f} or more); "
    f"max |difference in PC| {max(c[2] for c in chk):.4f}")

def agreement(weights, sg):
    out = {}
    for d in DIRS + ["all"]:
        for bg in BGS + ("all",):
            pr, pt = [], []
            for r in RUNS:
                if d != "all" and r[0] != d:
                    continue
                for b_ in (BGS if bg == "all" else (bg,)):
                    pr.append(np.average(W[(*r, b_, sg, "tp")], weights=weights))
                    pt.append(np.average(W[(*r, b_, sg, "tw")], weights=weights))
            pr, pt = np.array(pr), np.array(pt)
            out[(d, bg)] = (ccc(pr, pt), float(np.mean(pr - pt)), float(spearmanr(pr, pt)[0]), float(np.std(pr - pt, ddof=1)),
                            float(np.mean(pr)), float(np.mean(pt)))
    return out

clusters = les.source + "_" + les.cache_idx.astype(str); cl_ids = clusters.unique()
cl_rows = [np.flatnonzero(clusters.values == c) for c in cl_ids]
B = 400
rows = []
for sg in ("6", "1.5"):
    dn, dnull = les[f"dens_{sg}"], les[f"dens_null_{sg}"]
    thr = {s: np.nanpercentile(dnull[les.source == s], 95) for s in ("R", "V")}
    above = np.array([dn[i] > thr[les.source[i]] for i in range(len(les))])
    strata = {"all lesions": np.ones(len(les)), "above noise floor (95th pct)": above.astype(float),
              "at or below noise floor": (~above).astype(float)}
    for sname, wv in strata.items():
        est = agreement(wv, sg); boots = []
        for _ in range(B):
            pick = rng.integers(0, len(cl_ids), len(cl_ids))
            mult = np.bincount(np.concatenate([cl_rows[i] for i in pick]), minlength=len(les)).astype(float) * wv
            boots.append(agreement(mult, sg))
        for key, (c_, md, rho, sdd, mr, mt) in est.items():
            bc = np.array([b[key][0] for b in boots]); bm = np.array([b[key][1] for b in boots])
            rows.append(dict(sigma_px=float(sg), stratum=sname, n_lesions=int(wv.sum()), training=key[0], background=key[1],
                             pc_real=mr, pc_twin=mt, ccc=c_, ccc_lo=np.percentile(bc, 2.5), ccc_hi=np.percentile(bc, 97.5),
                             mean_diff_real_minus_twin=md, md_lo=np.percentile(bm, 2.5), md_hi=np.percentile(bm, 97.5),
                             spearman=rho, loa_lo=md - 1.96 * sdd, loa_hi=md + 1.96 * sdd))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "M5_texture_agreement.csv"), index=False)
for r in T[(T.training == "all") & (T.background == "all")].itertuples():
    log(f"sigma {r.sigma_px:g} | {r.stratum} (n={r.n_lesions}): PC real {r.pc_real:.3f} twin {r.pc_twin:.3f}; CCC {r.ccc:.2f} "
        f"[{r.ccc_lo:.2f}, {r.ccc_hi:.2f}]; real-twin {r.mean_diff_real_minus_twin:+.3f} [{r.md_lo:+.3f}, {r.md_hi:+.3f}]; "
        f"LoA {r.loa_lo:+.3f} to {r.loa_hi:+.3f}; rho {r.spearman:.2f}")
for r in T[(T.stratum == "all lesions") & (T.training != "all") & (T.background != "all")].itertuples():
    log(f"  sigma {r.sigma_px:g} {r.training}-trained / {r.background} bg: CCC {r.ccc:.2f} [{r.ccc_lo:.2f}, {r.ccc_hi:.2f}], "
        f"real-twin {r.mean_diff_real_minus_twin:+.3f}")
for r in T[(T.stratum == "all lesions") & (T.training != "all") & (T.background == "all")].itertuples():
    log(f"  sigma {r.sigma_px:g} {r.training}-trained, all bg: CCC {r.ccc:.2f} [{r.ccc_lo:.2f}, {r.ccc_hi:.2f}], "
        f"real-twin {r.mean_diff_real_minus_twin:+.3f} [{r.md_lo:+.3f}, {r.md_hi:+.3f}]")
# per run and background: PC of real and twin at k = 1 for both extractions (Figure 5)
pr_rows = [dict(direction=r[0], arch=r[1], seed=r[2], bg=b, sigma_px=float(sg), pc_real=W[(*r, b, sg, "tp")].mean(),
                pc_twin=W[(*r, b, sg, "tw")].mean()) for r in RUNS for b in BGS for sg in ("6", "1.5")]
pd.DataFrame(pr_rows).to_csv(os.path.join(OUT, "M5_texture_per_run.csv"), index=False)
# texture vs smooth extract of the same lesion, real transplant only
d_tex = [np.mean(W[(*r, b, "1.5", "tp")] - W[(*r, b, "6", "tp")]) for r in RUNS for b in BGS]
log(f"PC(texture-preserving) minus PC(smooth) for the same real lesions: median {np.median(d_tex):+.3f}, "
    f"range {np.min(d_tex):+.3f} to {np.max(d_tex):+.3f}")
for d in DIRS:
    dd = [np.mean(W[(*r, b, "1.5", "tp")] - W[(*r, b, "6", "tp")]) for r in RUNS if r[0] == d for b in BGS]
    log(f"  {d}-trained: median {np.median(dd):+.3f}, range {np.min(dd):+.3f} to {np.max(dd):+.3f}")
open(os.path.join(OUT, "texture_agreement_summary.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
