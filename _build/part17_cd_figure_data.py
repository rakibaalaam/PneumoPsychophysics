"""Data for Figure 3: psychometric functions and contrast-detail (C-D) curves of the seed-ensembled observers.

Recomputes them from the cached model scores with the notebook's own code (part9_psy_analysis.py, cell 26: score-level
seed ensemble, unpaired 2AFC PC, separable fit d' = exp(a_D + gamma ln c) at admissible contrasts, 200 background-bootstrap
replicates with seed 2026), checks them against the released Table T12 and S_model_cd_shape.csv, and writes
  F8_ensemble_psychometric.csv  PC of every observer for every size, contrast and morphology
  F8_ensemble_cd_curves.csv     consolidation C-D curve of every observer (point fit and 95% bootstrap interval)
  F8_cho_cd_curves.csv          C-D curve of the location-known channelized Hotelling observer
Usage: python part17_cd_figure_data.py <drive_root> <tables_dir> <out_dir>   (about 10 minutes on a CPU)"""
import math, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import least_squares
from sklearn.isotonic import IsotonicRegression

DRIVE, TAB, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
PSY = os.path.join(DRIVE, "psy")
ARCHS = ["resnet50", "densenet121", "densenet_cxr", "effnet_b0", "mobilenet_v3", "convnext_t", "deit_s", "swin_t"]
DIRS, SEEDS, POPS = ["K", "R"], [0, 1, 2], ["K", "R", "V"]
PSY_SIZES = [0.15, 0.25, 0.35, 0.5, 0.7, 1.0]
PSY_CONTRASTS = [0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.55, 0.75]
PSY_MORPHS = ["consolidation", "interstitial"]
PSY_DPRIME_CRIT, PSY_LOC_SIZE, GLOBAL_SEED, N_BOOT_PSY = 0.5, 0.35, 2026, 200
C_PHYS = {"K": 0.455, "R": 0.521, "V": 0.627}            # median heart-equivalent (airless-lung) contrast, S_contrast_anchors

LOGC = np.log10(np.asarray(PSY_CONTRASTS, float)); LNC = np.log(np.asarray(PSY_CONTRASTS, float))
FOCAL = np.asarray(PSY_SIZES) < 1.0; FOCAL_SZ = np.asarray(PSY_SIZES, float)[FOCAL]; nF = int(FOCAL.sum())
PC_DPRIME = float(stats.norm.cdf(PSY_DPRIME_CRIT / math.sqrt(2)))
D_CRIT = {False: PSY_DPRIME_CRIT, True: math.sqrt(2) * float(stats.norm.ppf(0.75))}
PHYS = {p: np.asarray(PSY_CONTRASTS) <= C_PHYS[p] + 1e-9 for p in POPS}
mid = PSY_SIZES.index(PSY_LOC_SIZE); jc = 0

def pc_vec(S, C):
    Cs = np.sort(C[np.isfinite(C)])
    lo = np.searchsorted(Cs, np.nan_to_num(S, nan=-np.inf), "left"); hi = np.searchsorted(Cs, np.nan_to_num(S, nan=-np.inf), "right")
    v = np.where(np.isfinite(S), (lo + hi) / 2.0 / max(1, len(Cs)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(v, axis=-1)

def threshold_at(pc, crit, mask):
    m = np.isfinite(pc) & mask
    if m.sum() < 2: return np.nan, "na"
    x, y = LOGC[m], pc[m]; yi = IsotonicRegression(increasing=True).fit_transform(x, y)
    if yi.max() < crit: return np.nan, "above"
    if yi[0] >= crit: return x[0], "below"
    k = int(np.argmax(yi >= crit)); x0, x1, y0, y1 = x[k - 1], x[k], yi[k - 1], yi[k]
    return x0 + (crit - y0) * (x1 - x0) / max(1e-9, y1 - y0), "ok"

def dprime_fit(PCm, pop, paired=False, p0=None):
    m = np.isfinite(PCm[FOCAL]) & PHYS[pop][None, :]
    si, ci = np.nonzero(m)
    if len(set(si)) < 2 or len(set(ci)) < 2: return None
    y, lc_ = PCm[FOCAL][m], LNC[ci]
    lo, hi = np.r_[np.full(nF, -15.0), 0.0], np.r_[np.full(nF, 15.0), 8.0]
    f = lambda p: stats.norm.cdf(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)) / math.sqrt(2)) - y
    start = np.r_[np.zeros(nF), 1.0] if p0 is None else np.clip(p0, lo + 1e-3, hi - 1e-3)
    try: p = least_squares(f, start, bounds=(lo, hi)).x
    except Exception: return None
    dmax = float(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)).max())
    return p if (p[-1] >= 0.1 and dmax >= 0.5 * D_CRIT[paired]) else None

cd_curve = lambda p: np.exp((math.log(PSY_DPRIME_CRIT) - p[:-1]) / p[-1])

def branch_slopes(lt, k):
    ls_ = np.log(FOCAL_SZ); ok = np.isfinite(lt); lo_ = np.arange(nF) <= k; hi_ = np.arange(nF) >= k
    b = np.polyfit(ls_[lo_ & ok], lt[lo_ & ok], 1)[0] if (lo_ & ok).sum() >= 2 else np.nan
    a = np.polyfit(ls_[hi_ & ok], lt[hi_ & ok], 1)[0] if (hi_ & ok).sum() >= 2 else np.nan
    return float(b), float(a)

def cd_shape(p):
    if p is None: return np.nan, -1, np.nan, np.nan
    lt = np.log(cd_curve(p)); k = int(np.argmin(lt)); return (float(FOCAL_SZ[k]), k) + branch_slopes(lt, k)

res = {}
for pop in POPS:
    fdes = [f for f in os.listdir(PSY) if f.startswith(f"design_{pop}_")][0]
    D = pd.read_csv(os.path.join(PSY, fdes)); cd = D[D.exp == "cd"]
    near = lambda v, g: np.abs(np.asarray(v, float)[:, None] - np.asarray(g, float)[None]).argmin(1)
    si, ci = near(cd["size"], PSY_SIZES), near(cd.contrast, PSY_CONTRASTS)
    mi = cd.morph.map({m: i for i, m in enumerate(PSY_MORPHS)}).values; bg = cd.bg.values; pos = cd.index.values
    cho = np.load(os.path.join(PSY, [f for f in os.listdir(PSY) if f.startswith(f"cho_{pop}_")][0]))["PC"]
    pc_ = dprime_fit(cho[:, :, jc], pop); res[("CHO", pop)] = dict(PC=cho, cd=np.log(cd_curve(pc_)) if pc_ is not None else None)
    for d in DIRS:
        for a in ARCHS:
            Z = [np.load(os.path.join(PSY, ("V_" if pop == "V" else "") + f"{d}_{a}_s{s}.npz")) for s in SEEDS]
            stim = np.nanmean([z[f"{pop}_stim"] for z in Z], 0); clean = np.mean([z[f"{pop}_clean"] for z in Z], 0)
            T = np.full((len(PSY_SIZES), len(PSY_CONTRASTS), len(PSY_MORPHS), int(bg.max()) + 1), np.nan, np.float32)
            T[si, ci, mi, bg] = stim[pos]
            PC = pc_vec(T, clean); fit = dprime_fit(PC[:, :, jc], pop); shp = cd_shape(fit)
            thr, flag = threshold_at(PC[mid, :, jc], PC_DPRIME, PHYS[pop])
            rng = np.random.default_rng(GLOBAL_SEED); nb = T.shape[-1]; bcd = np.full((N_BOOT_PSY, nF), np.nan)
            for b in range(N_BOOT_PSY):
                ib = rng.integers(0, nb, nb); PCb = pc_vec(T[..., ib], clean[ib])
                pb = dprime_fit(PCb[:, :, jc], pop, False, fit)
                if pb is not None: bcd[b] = np.log(cd_curve(pb))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lo, hi = np.nanpercentile(bcd, 2.5, 0), np.nanpercentile(bcd, 97.5, 0)
            res[(d, a, pop)] = dict(PC=PC, fit=fit, cd=np.log(cd_curve(fit)) if fit is not None else np.full(nF, np.nan),
                                    cd_lo=lo, cd_hi=hi, opt=shp[0], k=shp[1], sb=shp[2], sa=shp[3], thr=thr, flag=flag,
                                    gamma=fit[-1] if fit is not None else np.nan)
        print("done", pop, flush=True)

# ---- compare with the released tables
T12 = pd.read_csv(os.path.join(TAB, "T12_psychophysical_thresholds.csv"))
LAB = dict(zip(ARCHS, ["ResNet-50", "DenseNet-121", "DenseNet-121-CXR", "EfficientNet-B0", "MobileNetV3-L", "ConvNeXt-T", "DeiT-S", "Swin-T"]))
POPL = {"K": "Pediatric (Kermany)", "R": "Adult (RSNA)"}
mism = 0
for d in DIRS:
    for a in ARCHS:
        row = T12[(T12["Training population"] == POPL[d]) & (T12.Architecture == LAB[a])].iloc[0]
        for pop, bn in (("K", "ped. bg"), ("R", "adult bg")):
            r = res[(d, a, pop)]
            mine = f"> {np.asarray(PSY_CONTRASTS)[PHYS[pop]].max():g}" if r["flag"] == "above" else f"{10 ** r['thr']:.3f}"
            rel = str(row[f"Threshold c, d′ = 0.5 ({bn})"]).split(" [")[0]
            opt_rel = str(row[f"Most detectable size ({bn})"]); opt_mine = "n.e." if r["fit"] is None else f"{r['opt']:g}"
            if mine != rel or opt_rel != opt_mine:
                mism += 1; print("T12 MISMATCH", d, a, pop, mine, rel, opt_mine, opt_rel)
print("T12 threshold and optimum mismatches:", mism)
SH = pd.read_csv(os.path.join(TAB, "S_model_cd_shape.csv")); m2 = 0
for r_ in SH.itertuples():
    r = res[(r_.direction, r_.arch, r_.bg)]
    same_est = bool(r_.est) == (r["fit"] is not None)
    ok = same_est and (not r_.est or (abs(r_.opt - r["opt"]) < 1e-9 and (np.isnan(r_.slope_below) and np.isnan(r["sb"]) or abs(r_.slope_below - r["sb"]) < 1e-3)
                                      and (np.isnan(r_.slope_above) and np.isnan(r["sa"]) or abs(r_.slope_above - r["sa"]) < 1e-3)))
    if not ok: m2 += 1; print("SHAPE MISMATCH", r_.direction, r_.arch, r_.bg, r_.est, r_.opt, r_.slope_below, r_.slope_above, "| mine", r["opt"], r["sb"], r["sa"])
print("C-D shape mismatches:", m2, "of", len(SH))
rows = []
for key, r in res.items():
    if key[0] == "CHO": continue
    d, a, pop = key
    for i, sz in enumerate(PSY_SIZES):
        for k, c in enumerate(PSY_CONTRASTS):
            for j, m in enumerate(PSY_MORPHS):
                rows.append(dict(training=d, arch=a, bg=pop, size=sz, contrast=c, morph=m, pc=float(r["PC"][i, k, j]),
                                 admissible=bool(PHYS[pop][k])))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "F8_ensemble_psychometric.csv"), index=False)
rows = []
for key, r in res.items():
    if key[0] == "CHO": continue
    d, a, pop = key
    for i, sz in enumerate(FOCAL_SZ):
        rows.append(dict(training=d, arch=a, bg=pop, size=sz, fitted=r["fit"] is not None, c_thr=float(np.exp(r["cd"][i])),
                         c_lo=float(np.exp(r["cd_lo"][i])), c_hi=float(np.exp(r["cd_hi"][i])), airless_limit=C_PHYS[pop],
                         opt=r["opt"], slope_below=r["sb"], slope_above=r["sa"], gamma=r["gamma"]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "F8_ensemble_cd_curves.csv"), index=False)
pd.DataFrame([dict(bg=pop, size=sz, c_thr=float(np.exp(res[("CHO", pop)]["cd"][i]))) for pop in POPS
              for i, sz in enumerate(FOCAL_SZ)]).to_csv(os.path.join(OUT, "F8_cho_cd_curves.csv"), index=False)
for d in DIRS:
    for pop in POPS:
        n = sum(res[(d, a, pop)]["fit"] is not None for a in ARCHS)
        best = [np.nanmax(res[(d, a, pop)]["PC"][FOCAL][:, PHYS[pop], jc]) for a in ARCHS]
        best35 = [np.nanmax(res[(d, a, pop)]["PC"][mid, PHYS[pop], jc]) for a in ARCHS]
        bestall = [np.nanmax(res[(d, a, pop)]["PC"][FOCAL][:, PHYS[pop], :]) for a in ARCHS]
        print(f"{d}-trained on {pop}: C-D curve fitted for {n}/8; max admissible PC, 0.35-wide consolidation: median {np.median(best35):.3f}; "
              f"any focal size or morphology: max {max(bestall):.3f} (criterion {PC_DPRIME:.3f})")
