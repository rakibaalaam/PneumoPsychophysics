# %%
#@title 26 · Psychometric functions, criterion thresholds and contrast–detail curves (Table 12, Figures 11–12)
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import least_squares
N_BOOT_PSY = {"full": 200, "lite": 100, "smoke": 10}[PROFILE]
LOGC = np.log10(np.asarray(PSY_CONTRASTS, float))
LOGS = np.log10(np.asarray(PSY_SIZES, float))
LNC, LNS = np.log(np.asarray(PSY_CONTRASTS, float)), np.log(np.asarray(PSY_SIZES, float))
FOCAL = np.asarray(PSY_SIZES) < 1.0          # contrast–detail regime; the whole-lung size is analysed as lesion extent (cell 26b)
PC_DPRIME = float(stats.norm.cdf(PSY_DPRIME_CRIT / math.sqrt(2)))      # unpaired 2AFC criterion: d′ = 0.5 ⇔ PC ≈ 0.638
PC_PAIRED = 0.75                                                         # paired (BKE) criterion
D_CRIT = {False: PSY_DPRIME_CRIT, True: math.sqrt(2) * float(stats.norm.ppf(PC_PAIRED))}   # both criteria on the d′ scale
C_PHYS = {pop: float(np.median(HEART_C[pop])) if len(HEART_C[pop]) else 0.5 for pop in BG_POPS}
PHYS = {}
for pop in BG_POPS:
    m_ = np.asarray(PSY_CONTRASTS) <= C_PHYS[pop] + 1e-9                 # no denser than airless lung (heart-equivalent)
    if m_.sum() < 2:
        m_[:2] = True
    PHYS[pop] = m_
C_TOP = {pop: float(np.asarray(PSY_CONTRASTS)[PHYS[pop]].max()) for pop in BG_POPS}   # highest physical tested contrast
print(f"Physical range (no denser than airless lung): pediatric c ≤ {C_PHYS['K']:.3f}, adult c ≤ {C_PHYS['R']:.3f}. "
      f"Criteria: unpaired PC = {PC_DPRIME:.3f} (d′ = {PSY_DPRIME_CRIT}), paired PC = {PC_PAIRED}.")

def pc_vec(S, C):
    """2AFC proportion correct of stimulus scores S (..., n) against clean scores C (m,), ties counted ½."""
    Cs = np.sort(C[np.isfinite(C)])
    lo = np.searchsorted(Cs, np.nan_to_num(S, nan=-np.inf), "left"); hi = np.searchsorted(Cs, np.nan_to_num(S, nan=-np.inf), "right")
    v = np.where(np.isfinite(S), (lo + hi) / 2.0 / max(1, len(Cs)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(v, axis=-1)

def pc_paired(T, C):
    """Background-known-exactly 2AFC: each lesion image against the SAME radiograph without the lesion (ties ½).
    T (..., n_bg) lesion scores indexed by background; C (n_bg,) clean scores. For a deterministic network this is the
    proportion of backgrounds on which adding the lesion raises the score (directional consistency of the response)."""
    dlt = T - C
    v = np.where(np.isfinite(dlt), (dlt > 0) + 0.5 * (dlt == 0), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(v, axis=-1)

def _nearest(vals, grid):
    return np.abs(np.asarray(vals, float)[:, None] - np.asarray(grid, float)[None]).argmin(1)

mid = int(_nearest([PSY_LOC_SIZE], PSY_SIZES)[0]); jc = PSY_MORPHS.index("consolidation")
CDIX = {}
for pop in BG_POPS:
    D = DESIGN[pop]; cd = D[D.exp == "cd"]
    CDIX[pop] = (_nearest(cd["size"], PSY_SIZES), _nearest(cd.contrast, PSY_CONTRASTS),
                 cd.morph.map({m: i for i, m in enumerate(PSY_MORPHS)}).values, cd.bg.values, cd.index.values)

def cd_tensor(stim, pop):
    si, ci, mi, bg, pos = CDIX[pop]
    T = np.full((len(PSY_SIZES), len(PSY_CONTRASTS), len(PSY_MORPHS), int(bg.max()) + 1), np.nan, np.float32)
    T[si, ci, mi, bg] = stim[pos]
    return T

def threshold_at(pc, crit, mask=None):
    """log10 contrast at which the monotone (isotonic) fit of PC first reaches `crit`, using the contrasts in `mask` only.
    Flags: ok / below (reached at the lowest contrast) / above (never reached: right-censored) / na."""
    m = np.isfinite(pc) if mask is None else (np.isfinite(pc) & mask)
    if m.sum() < 2:
        return np.nan, "na"
    x, y = LOGC[m], pc[m]
    yi = IsotonicRegression(increasing=True).fit_transform(x, y)
    if yi.max() < crit:
        return np.nan, "above"
    if yi[0] >= crit:
        return x[0], "below"
    k = int(np.argmax(yi >= crit)); x0, x1, y0, y1 = x[k - 1], x[k], yi[k - 1], yi[k]
    return x0 + (crit - y0) * (x1 - x0) / max(1e-9, y1 - y0), "ok"

FOCAL_SZ = np.asarray(PSY_SIZES, float)[FOCAL]

def dprime_fit(PCm, pop, paired=False, p0=None):
    """Separable detectability model, least squares over focal sizes and physically possible contrasts:
    PC(s, c) = Φ(d′/√2) with d′ = exp(a_s + γ·ln c) — a free sensitivity a_s for every lesion size and one contrast
    exponent γ shared by all sizes. No functional form is imposed on the size dependence (the pilot showed that it is
    not a power law), and because γ is shared the contrast–detail curve has the same shape for every criterion d′.
    Returns (a_1 … a_S, γ), or None when there is no measurable signal."""
    m = np.isfinite(PCm[FOCAL]) & PHYS[pop][None, :]
    si, ci = np.nonzero(m)
    if len(set(si)) < 2 or len(set(ci)) < 2:
        return None
    y, lc_, nS = PCm[FOCAL][m], LNC[ci], int(FOCAL.sum())
    lo, hi = np.r_[np.full(nS, -15.0), 0.0], np.r_[np.full(nS, 15.0), 8.0]
    f = lambda p: stats.norm.cdf(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)) / math.sqrt(2)) - y
    start = np.r_[np.zeros(nS), 1.0] if p0 is None else np.clip(p0, lo + 1e-3, hi - 1e-3)
    try:
        p = least_squares(f, start, bounds=(lo, hi)).x
    except Exception:
        return None
    dmax = float(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)).max())
    return p if (p[-1] >= 0.1 and dmax >= 0.5 * D_CRIT[paired]) else None

def cd_curve(p, d_crit=PSY_DPRIME_CRIT):
    """The fitted contrast–detail curve: contrast at which the observer reaches d′ = d_crit, for each focal size."""
    return np.exp((math.log(d_crit) - p[:-1]) / p[-1])

def branch_slopes(logthr, k):
    """Log–log slopes of a C–D curve below and above its minimum at focal-size index k (NaN if a branch has < 2 sizes).
    Differences of log thresholds do not depend on the criterion, so the slopes are criterion-free."""
    ls_ = np.log(FOCAL_SZ)
    ok = np.isfinite(logthr)
    lo_ = np.arange(len(ls_)) <= k; hi_ = np.arange(len(ls_)) >= k
    below = np.polyfit(ls_[lo_ & ok], logthr[lo_ & ok], 1)[0] if (lo_ & ok).sum() >= 2 else np.nan
    above = np.polyfit(ls_[hi_ & ok], logthr[hi_ & ok], 1)[0] if (hi_ & ok).sum() >= 2 else np.nan
    return float(below), float(above)

def cd_shape(p):
    """(most detectable focal size, index, slope below it, slope above it) of a fitted observer."""
    if p is None:
        return np.nan, -1, np.nan, np.nan
    lt = np.log(cd_curve(p)); k = int(np.argmin(lt))
    return (float(FOCAL_SZ[k]), k) + branch_slopes(lt, k)

def psy_scores(stim, clean, pop, paired=False):
    T = cd_tensor(stim, pop)
    PC = pc_paired(T, clean[:T.shape[-1]]) if paired else pc_vec(T, clean)    # (sizes, contrasts, morphs)
    crit = PC_PAIRED if paired else PC_DPRIME
    thr = np.full((len(PSY_SIZES), len(PSY_MORPHS)), np.nan); flag = np.empty(thr.shape, object)
    for i in range(len(PSY_SIZES)):
        for j in range(len(PSY_MORPHS)):
            thr[i, j], flag[i, j] = threshold_at(PC[i, :, j], crit, PHYS[pop])
    fits = [dprime_fit(PC[:, :, j], pop, paired) for j in range(len(PSY_MORPHS))]
    return PC, thr, flag, fits

def psi_phys(PC, pop):
    """Psychophysical sensitivity index over physically possible contrasts (all sizes and morphologies)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(2 * (PC[:, PHYS[pop]] - 0.5)))

DIF_ROWS = {pop: DESIGN[pop][DESIGN[pop].exp == "dif"] for pop in BG_POPS}
def dif_curve(stim, clean, pop, paired=False):
    """PC of diffuse bilateral opacification at each tested contrast (NaN where the condition was not run)."""
    out = np.full(len(PSY_CONTRASTS), np.nan)
    for c, g in DIF_ROWS[pop].groupby("contrast"):
        k = int(_nearest([c], PSY_CONTRASTS)[0]); idx = g.index.values
        out[k] = pc_paired(stim[idx], clean[g.bg.values]) if paired else pc_vec(stim[idx], clean)
    return out

# per run
PSY_RUN, PSY_LONG = [], []
for (d, a, s) in GRID:
    R_ = PSY[(d, a, s)]
    for pop in BG_POPS:
        stim, clean = R_[f"{pop}_stim"], R_[f"{pop}_clean"]
        PC, thr, flag, fits = psy_scores(stim, clean, pop)
        PCp, thr_p, flag_p, fits_p = psy_scores(stim, clean, pop, paired=True)
        D = DESIGN[pop]; base = dict(direction=d, arch=a, seed=s, bg=pop)
        rec = dict(**base, psi=psi_phys(PC, pop), psi_bke=psi_phys(PCp, pop), psi_fullgrid=float(np.nanmean(2 * (PC - 0.5))),
                   **{f"logcthr_{m}_{sz}": thr[i, j] for i, sz in enumerate(PSY_SIZES) for j, m in enumerate(PSY_MORPHS)},
                   **{f"{k_}_{m}{sfx}": cd_shape(p_)[q_] for sfx, ff in (("", fits), ("_bke", fits_p))
                      for j, (m, p_) in enumerate(zip(PSY_MORPHS, ff))
                      for q_, k_ in ((0, "cd_opt"), (2, "slope_below"), (3, "slope_above"))})
        for (zone, c, m), g in D[D.exp == "loc"].groupby(["zone", "contrast", "morph"]):
            idx = g.index.values; pcz = pc_vec(stim[idx], clean); rec[f"loc_{zone}_{c}_{m}"] = pcz
            PSY_LONG.append(dict(**base, exp="loc", zone=zone, contrast=c, morph=m, size=PSY_LOC_SIZE, pc=pcz,
                                 pcp=pc_paired(stim[idx], clean[g.bg.values])))
        for (c, m), g in D[D.exp == "out"].groupby(["contrast", "morph"]):
            idx = g.index.values; pco = pc_vec(stim[idx], clean); rec[f"out_{c}_{m}"] = pco
            ci_ = int(_nearest([c], PSY_CONTRASTS)[0])
            rec[f"in_{c}_{m}"] = PC[mid, ci_, PSY_MORPHS.index(m)]
            PSY_LONG.append(dict(**base, exp="out", zone="extra-pulmonary", contrast=c, morph=m, size=PSY_LOC_SIZE, pc=pco,
                                 pcp=pc_paired(stim[idx], clean[g.bg.values])))
        dif, difp = dif_curve(stim, clean, pop), dif_curve(stim, clean, pop, paired=True)
        for k, c in enumerate(PSY_CONTRASTS):
            if np.isfinite(dif[k]):
                rec[f"dif_{c}"] = dif[k]
                PSY_LONG.append(dict(**base, exp="dif", zone="bilateral", contrast=c, morph="diffuse", size=1.0,
                                     pc=dif[k], pcp=difp[k]))
        for i, sz in enumerate(PSY_SIZES):
            for k, c in enumerate(PSY_CONTRASTS):
                for j, m in enumerate(PSY_MORPHS):
                    PSY_LONG.append(dict(**base, exp="cd", zone="lung", contrast=c, morph=m, size=sz,
                                         pc=PC[i, k, j], pcp=PCp[i, k, j]))
        PSY_RUN.append(rec)
PSY_RUN = pd.DataFrame(PSY_RUN); PSY_LONG = pd.DataFrame(PSY_LONG)
PSY_LONG["physical"] = PSY_LONG.contrast <= PSY_LONG.bg.map(C_PHYS) + 1e-9
PSY_LONG.to_csv(os.path.join(P["tables"], "S_psychophysics_pc_long.csv"), index=False)
PSY_RUN.to_csv(os.path.join(P["tables"], "S_psychophysics_per_run.csv"), index=False)

def _pct(x, q, method):
    """Order-statistic percentile over bootstrap replicates; +∞ (censored) values are kept, not interpolated."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.percentile(x, q, axis=0, method=method)

def _ci_cols(B):
    """2.5/97.5 percentiles per column ignoring NaN (fit not estimable), and the fraction of estimable replicates."""
    lo = np.array([np.nanpercentile(B[:, j], 2.5) if np.isfinite(B[:, j]).any() else np.nan for j in range(B.shape[1])])
    hi = np.array([np.nanpercentile(B[:, j], 97.5) if np.isfinite(B[:, j]).any() else np.nan for j in range(B.shape[1])])
    return lo, hi, np.isfinite(B).mean(0)

# seed-ensemble observers with background bootstrap
PSY_ENS = {}
nF = int(FOCAL.sum())
with Timer("Psychophysical bootstrap"):
    for d in DIRECTIONS:
        for a in ARCHS:
            for pop in BG_POPS:
                stim = np.nanmean([PSY[(d, a, s)][f"{pop}_stim"] for s in CFG["SEEDS"]], 0)
                clean = np.mean([PSY[(d, a, s)][f"{pop}_clean"] for s in CFG["SEEDS"]], 0)
                PC, thr, flag, fits = psy_scores(stim, clean, pop)
                PCp, thr_p, flag_p, fits_p = psy_scores(stim, clean, pop, paired=True)
                shp = [cd_shape(p) for p in fits]
                T = cd_tensor(stim, pop); nb = T.shape[-1]; nm = len(PSY_MORPHS); rng = np.random.default_rng(GLOBAL_SEED)
                bthr = np.full((N_BOOT_PSY,) + thr.shape, np.inf)                 # not reached → +∞ (right-censored)
                bcd = np.full((N_BOOT_PSY, nm, nF), np.nan)                      # log C–D curve of each replicate
                bsl = np.full((N_BOOT_PSY, nm, 2), np.nan)                       # slopes below / above the optimum
                for b in range(N_BOOT_PSY):
                    ib = rng.integers(0, nb, nb)
                    PCb = pc_vec(T[..., ib], clean[ib])
                    for i in range(len(PSY_SIZES)):
                        for j in range(nm):
                            t_, f_ = threshold_at(PCb[i, :, j], PC_DPRIME, PHYS[pop])
                            bthr[b, i, j] = t_ if np.isfinite(t_) else np.inf
                    for j in range(nm):
                        pb = dprime_fit(PCb[:, :, j], pop, False, fits[j])
                        if pb is not None:
                            bcd[b, j] = np.log(cd_curve(pb))
                            if shp[j][1] >= 0:                                    # branches fixed at the observer's optimum
                                bsl[b, j] = branch_slopes(bcd[b, j], shp[j][1])
                pcm = PC[mid, :, jc]; kpk = int(np.nanargmax(pcm)) if np.isfinite(pcm).any() else 0
                DIF, DIFp = dif_curve(stim, clean, pop), dif_curve(stim, clean, pop, paired=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    cd_lo, cd_hi = np.nanpercentile(bcd, 2.5, 0), np.nanpercentile(bcd, 97.5, 0)
                    sl_lo, sl_hi = np.nanpercentile(bsl, 2.5, 0), np.nanpercentile(bsl, 97.5, 0)
                PSY_ENS[(d, a, pop)] = dict(
                    PC=PC, thr=thr, flag=flag, fit=fits, PCp=PCp, thr_p=thr_p, flag_p=flag_p, fit_p=fits_p,
                    thr_lo=_pct(bthr, 2.5, "lower"), thr_hi=_pct(bthr, 97.5, "higher"),
                    cd=np.array([np.log(cd_curve(p)) if p is not None else np.full(nF, np.nan) for p in fits]),
                    cd_lo=cd_lo, cd_hi=cd_hi, sl_lo=sl_lo, sl_hi=sl_hi, sl_ok=np.isfinite(bcd[..., 0]).mean(0),
                    opt=np.array([x[0] for x in shp]), slope_below=np.array([x[2] for x in shp]),
                    slope_above=np.array([x[3] for x in shp]), gamma=np.array([p[-1] if p is not None else np.nan for p in fits]),
                    peak_c=PSY_CONTRASTS[kpk], peak_pc=float(pcm[kpk]), top_pc=float(pcm[-1]), drop=float(pcm[kpk] - pcm[-1]),
                    DIF=DIF, DIFp=DIFp, thr_dif=threshold_at(DIF, PC_DPRIME, PHYS[pop]))

def fmt_thr(v, f, pop, lo=None, hi=None):
    """Threshold contrast (from log10) with optional bootstrap CI; censored values shown as bounds."""
    if f == "above":
        return f"> {C_TOP[pop]:g}"
    if f == "below":
        return f"≤ {PSY_CONTRASTS[0]:g}"
    if f != "ok" or not np.isfinite(v):
        return "–"
    e = lambda x: f"{10 ** x:.3f}" if np.isfinite(x) else f"> {C_TOP[pop]:g}"
    return f"{10 ** v:.3f}" + ("" if lo is None else f" [{e(lo)}, {e(hi)}]")

def fmt_branch(E, j, side):
    """Slope of one branch of the C–D curve with its bootstrap CI."""
    if E["fit"][j] is None:
        return "n.e."
    k = 0 if side == "below" else 1; v = E[f"slope_{side}"][j]
    if not np.isfinite(v):
        return "–"
    return fmt_ci(v, E["sl_lo"][j, k], E["sl_hi"][j, k], 2) + ("" if E["sl_ok"][j] >= 0.5 else " †")

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
        for pop in ("K", "R"):
            E = PSY_ENS[(d, a, pop)]; bgname = "ped. bg" if pop == "K" else "adult bg"
            r[f"Threshold c, d′ = {PSY_DPRIME_CRIT:g} ({bgname})"] = fmt_thr(E["thr"][mid, jc], E["flag"][mid, jc], pop,
                                                                          E["thr_lo"][mid, jc], E["thr_hi"][mid, jc])
            r[f"Most detectable size ({bgname})"] = "n.e." if E["fit"][jc] is None else f"{E['opt'][jc]:g}"
            r[f"C–D slope, smaller lesions ({bgname})"] = fmt_branch(E, jc, "below")
            r[f"C–D slope, larger lesions ({bgname})"] = fmt_branch(E, jc, "above")
            sub_ = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.bg == pop)]
            r[f"PSI ({bgname})"] = fmt_msd(sub_.psi.values)
        rows.append(r)
tab12 = pd.DataFrame(rows)
save_table(tab12, "T12_psychophysical_thresholds", "Psychophysical performance of each architecture (seed-ensemble "
           f"observer, consolidation). Threshold c: peak attenuation fraction at which the unpaired 2AFC proportion correct "
           f"for a lesion of size {PSY_SIZES[mid]:g} hemithorax widths reaches d′ = {PSY_DPRIME_CRIT:g} (PC = {PC_DPRIME:.3f}), "
           "from an isotonic fit restricted to physically possible densities, i.e. no denser than airless lung "
           f"(heart-equivalent: pediatric c ≤ {C_PHYS['K']:.2f}, adult c ≤ {C_PHYS['R']:.2f}); 95% background-bootstrap CI; "
           "'> x': not reached at any physically possible tested contrast. A lenient criterion is used because most "
           "observers never reach 75% correct in the unpaired task. Contrast–detail (C–D) curve: from the separable model "
           "PC = Φ(d′/√2), d′ = exp(a_s + γ·ln c), with a free sensitivity for each focal size and one contrast exponent, "
           "fitted at physically possible contrasts; its shape does not depend on the criterion. Most detectable size: "
           "focal size with the lowest threshold. C–D slopes: log–log slopes of the curve for sizes up to and from that "
           "size (95% bootstrap CI). For reference, a signal-energy (white-noise) limited observer has slope −1 and an "
           f"anatomical-noise-limited observer (β−2)/2 = {(BETA['K'] - 2) / 2:.2f} (pediatric) or {(BETA['R'] - 2) / 2:.2f} "
           "(adult). n.e.: not estimable (no measurable focal sensitivity); –: the minimum lies at the edge of the focal "
           "range; †: estimable in fewer than half of the bootstrap replicates. PSI: psychophysical sensitivity index, mean "
           "of 2·(PC − 0.5) over all sizes and both morphologies at physically possible contrasts (mean ± SD over seeds). "
           "Paired (background-known-exactly) results are in Table S12b.")

COL_BG = ["Pediatric backgrounds", "Adult backgrounds"]                     # 2-column figures (K, R)
BG_NAME = {"K": "Pediatric backgrounds", "R": "Adult backgrounds (RSNA)", "V": "Adult backgrounds (VinDr)"}
POP_SHORT = {"K": "pediatric", "R": "adult (RSNA)", "V": "adult (VinDr)"}
THEORY_LS = {"K": "--", "R": "-.", "V": (0, (4, 1.2, 1, 1.2, 1, 1.2))}
COL_BG3 = [BG_NAME[p] for p in BG_POPS]                                    # figures with every background population
WIDE = DOUBLE * (0.85 if len(BG_POPS) == 2 else 1.0)
ROW_TR = [f"{POP_LABEL[d].split()[0]}-trained" for d in DIRECTIONS]
c_lo, c_hi = PSY_CONTRASTS[0] * 0.8, PSY_CONTRASTS[-1] * 1.25
def plot_psychometric(key, name, ylab, crit, crit_lab, caption):
    fig, axes = plt.subplots(2, len(BG_POPS), figsize=(WIDE, DOUBLE * 0.7), sharex=True, sharey=True)
    band = heart = None
    for i, d in enumerate(DIRECTIONS):
        for j, pop in enumerate(BG_POPS):
            ax = axes[i, j]
            rl = REAL_LES[REAL_LES.source == pop].c_eq if len(REAL_LES) else pd.Series(dtype=float)
            if len(rl) >= 3:                       # real opacities of the same site (local-background estimate)
                q1, q3 = max(c_lo, rl.quantile(.25)), min(c_hi, rl.quantile(.75))
                if q1 < q3:
                    band = ax.axvspan(q1, q3, color="grey", alpha=0.15, lw=0)
            if c_lo < C_PHYS[pop] < c_hi:
                heart = ax.axvline(C_PHYS[pop], color="0.3", ls="-.", lw=0.8)
            for a in ARCHS:
                pc = PSY_ENS[(d, a, pop)][key][mid, :, jc]
                ax.plot(PSY_CONTRASTS, pc, marker=ARCH_MARK[a], ms=2.5, color=ARCH_COLOR[a], lw=1, label=ARCH_LABEL[a])
            ax.axhline(crit, ls="--", c="grey", lw=0.7); ax.axhline(0.5, ls=":", c="grey", lw=0.7)
            ax.set_xscale("log"); ax.set_xlim(c_lo, c_hi); plain_log(ax, "x", ticks=PSY_CONTRASTS)
            ax.tick_params(axis="x", labelsize=6)
            if i == 1:
                ax.set_xlabel("Peak attenuation fraction c (log scale)")
            if j == 0:
                ax.set_ylabel(ylab)
    grid_headers(axes, COL_BG3, ROW_TR)
    fig.tight_layout()
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    h_.append(plt.Line2D([], [], ls="--", c="grey", lw=0.7)); l_.append(crit_lab)
    if band is not None:
        h_.append(Patch(color="grey", alpha=0.15)); l_.append("real opacities of that site (IQR, local-background estimate)")
    if heart is not None:
        h_.append(plt.Line2D([], [], color="0.3", ls="-.", lw=0.8)); l_.append("airless lung (heart-equivalent): physical limit")
    legend_below(fig, handles=h_, labels=l_, ncol=4)
    savefig(fig, name, caption)

plot_psychometric("PC", "F11_psychometric_functions", "2AFC proportion correct", PC_DPRIME,
                  f"criterion d′ = {PSY_DPRIME_CRIT:g} (PC = {PC_DPRIME:.3f})",
                  f"Psychometric functions for consolidation-type opacities of size {PSY_SIZES[mid]:g} hemithorax widths "
                  "(seed-ensemble observers; unpaired 2AFC, i.e. the lesion image competes with other patients' normal "
                  "radiographs). Rows: training population; columns: population of the normal backgrounds"
                  + (" (VinDr: third site, never used for training)" if "V" in BG_POPS else "") + f". Dashed: d′ = "
                  f"{PSY_DPRIME_CRIT:g} criterion; dotted: chance. Grey band: interquartile range of the equivalent attenuation "
                  "of real radiologist-boxed opacities of the same site, measured with the same Beer–Lambert definition against "
                  "a local background (cell 17b; Kermany has no boxes). Dash-dot: median contrast of an airless lung "
                  "(heart-equivalent density), the upper limit for a real opacity; contrasts to its right are shown to expose "
                  "the non-monotonic (tuned) response.")
plot_psychometric("PCp", "S_F11_psychometric_paired", "Paired (BKE) proportion correct", PC_PAIRED, "criterion PC = 0.75",
                  "As Figure 11, but background-known-exactly: each lesion image is compared with the same radiograph "
                  "without the lesion, i.e. the proportion of patients for whom adding the opacity raises the pneumonia "
                  "score (directional consistency). The horizontal gap to Figure 11 is the masking caused by normal "
                  "variation between patients.")

from matplotlib.lines import Line2D
CHO_FIT = {pop: dprime_fit(CHO_PC[pop][:, :, jc], pop) for pop in BG_POPS}       # anthropomorphic reference observer
CHO_SHAPE = {pop: cd_shape(CHO_FIT[pop]) for pop in BG_POPS}
fig, axes = plt.subplots(2, len(BG_POPS), figsize=(WIDE, DOUBLE * 0.72), sharex=True, sharey=True)
ref_h = {}; yhi = 1.0; drawn_lo = []; any_extrap = False; cho_h = None
for i, d in enumerate(DIRECTIONS):
    for j, pop in enumerate(BG_POPS):
        ax = axes[i, j]; n_ne = 0; mins = []
        if CHO_FIT[pop] is not None:
            yc = cd_curve(CHO_FIT[pop])
            cho_h, = ax.plot(FOCAL_SZ, yc, color="0.15", lw=2.2, alpha=0.35, solid_capstyle="round", zorder=1.5)
            drawn_lo.extend(yc[np.isfinite(yc) & (yc < yhi)])
        ax.axhspan(C_PHYS[pop], yhi, color="0.5", alpha=0.12, lw=0, zorder=0)
        for k_, a in enumerate(ARCHS):
            E = PSY_ENS[(d, a, pop)]
            if E["fit"][jc] is None:
                n_ne += 1
                continue
            y_ = np.exp(E["cd"][jc]); lo_ = np.exp(E["cd_lo"][jc]); hi_ = np.minimum(np.exp(E["cd_hi"][jc]), yhi)
            xj = FOCAL_SZ * np.exp((k_ - (len(ARCHS) - 1) / 2) * 0.012)          # slight horizontal dodge
            ax.errorbar(xj, y_, yerr=[np.nan_to_num(np.clip(y_ - lo_, 0, None)), np.nan_to_num(np.clip(hi_ - y_, 0, None))],
                        marker=ARCH_MARK[a], ms=2.8, color=ARCH_COLOR[a], lw=0.9, elinewidth=0.5, capsize=1.2,
                        label=ARCH_LABEL[a])
            ext = y_ > C_PHYS[pop]          # threshold beyond the fitted (physical) range: extrapolated
            if ext.any():
                any_extrap = True
                ax.plot(xj[ext], y_[ext], ls="none", marker=ARCH_MARK[a], ms=2.8, mfc="white", mec=ARCH_COLOR[a],
                        mew=0.7, zorder=3)
            drawn_lo.extend(lo_[np.isfinite(lo_) & (lo_ < yhi)])
            mins.append((E["opt"][jc], float(np.min(y_))))
        if len(mins) >= len(ARCHS) / 2:     # reference lines only where most observers have a curve
            s0 = float(np.median([m_[0] for m_ in mins])); c0 = float(np.exp(np.median(np.log([m_[1] for m_ in mins]))))
            xl, xr = FOCAL_SZ[FOCAL_SZ <= s0 + 1e-9], FOCAL_SZ[FOCAL_SZ >= s0 - 1e-9]
            xl = np.r_[xl, s0] if xl[-1] < s0 else xl; xr = np.r_[s0, xr] if xr[0] > s0 else xr
            if len(xl) >= 2:
                ref_h["white"], = ax.plot(xl, c0 * (xl / s0) ** -1.0, color="k", ls=":", lw=1.0, zorder=5)
            th = (BETA[pop] - 2) / 2
            if len(xr) >= 2 and np.isfinite(th):
                ref_h[pop], = ax.plot(xr, c0 * (xr / s0) ** th, color="k", ls=THEORY_LS[pop], lw=1.1,
                                      zorder=5)
        ax.set_xscale("log"); ax.set_yscale("log")
        plain_log(ax, "x", ticks=list(FOCAL_SZ)); plain_log(ax, "y")
        if n_ne:
            ax.text(0.03, 0.03, f"{n_ne}/{len(ARCHS)} observers: no measurable focal sensitivity", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=5.5, color="0.35")
        if i == 1:
            ax.set_xlabel("Lesion size (× hemithorax width, log)")
        if j == 0:
            ax.set_ylabel(f"Contrast for d′ = {PSY_DPRIME_CRIT:g} (log)")
axes[0, 0].set_ylim(max(PSY_CONTRASTS[0] * 0.7, 0.8 * min(drawn_lo)) if drawn_lo else PSY_CONTRASTS[0] * 0.7, yhi)
grid_headers(axes, COL_BG3, ROW_TR)
fig.tight_layout()
seen = {}
for ax in axes.ravel():
    for h, l in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(l, h)
h_ = [seen[ARCH_LABEL[a]] for a in ARCHS if ARCH_LABEL[a] in seen]; l_ = [ARCH_LABEL[a] for a in ARCHS if ARCH_LABEL[a] in seen]
if "white" in ref_h:
    h_.append(ref_h["white"]); l_.append("slope −1 (signal-energy limit)")
for pop in BG_POPS:
    if pop in ref_h:
        h_.append(ref_h[pop]); l_.append(f"anatomical noise, {POP_SHORT[pop]} β: slope {(BETA[pop] - 2) / 2:.2f}")
if cho_h is not None:
    h_.append(cho_h); l_.append("channelized Hotelling observer (human-like model, location cued)")
h_.append(Patch(color="0.5", alpha=0.12)); l_.append("denser than airless lung (non-physical)")
if any_extrap:
    h_.append(Line2D([], [], ls="none", marker="o", ms=2.8, mfc="white", mec="0.3", mew=0.7))
    l_.append("open marker: extrapolated threshold")
legend_below(fig, handles=h_, labels=l_, ncol=4)
savefig(fig, "F12_contrast_detail", "Contrast–detail curves (seed-ensemble observers, consolidation, unpaired 2AFC). Rows: "
        "training population; columns: background population. For each focal lesion size, the contrast at which the "
        f"observer reaches d′ = {PSY_DPRIME_CRIT:g}, from the separable model d′ = exp(a_s + γ·ln c) fitted at physically "
        "possible contrasts (95% background-bootstrap CI); the shape of a curve does not depend on the criterion. Open "
        "markers in the shaded region are extrapolations along the fitted psychometric function, not measurements. "
        "Observers without measurable focal sensitivity are not drawn (count in panel). Where at least half of the "
        "observers have a curve, reference lines are anchored at their median minimum: "
        "dotted, slope −1 (signal-energy-limited observer); dashed or dash-dot, slope (β−2)/2 predicted for an "
        "anatomical-noise-limited observer from the measured lung-field β. Shaded: denser than airless lung. Thick grey "
        "line: the same analysis for an anthropomorphic channelized Hotelling observer on the identical stimuli (cell 19c; "
        "location cued, no internal noise, so its vertical position is an upper bound while its shape is comparable).")

# %%
#@title 26b · Lesion extent (focal, whole-lung, diffuse bilateral) and response tuning (Figure 21, Table S12b)
ihw = int(np.argmax(PSY_SIZES))                     # largest size (1.0 = lesion as wide as the hemithorax)
EXT = [("focal", f"focal, size {PSY_SIZES[mid]:g}", "o"), ("whole", f"lobar/whole-lung, size {PSY_SIZES[ihw]:g}", "s")]
if PSY_DIFFUSE and any(len(v) for v in DIF_ROWS.values()):
    EXT.append(("diffuse", "diffuse bilateral", "D"))
EXT_COL = {"focal": PALETTE[0], "whole": PALETTE[1], "diffuse": PALETTE[2]}

def ext_curve(E, cond, paired=False):
    if cond == "diffuse":
        return E["DIFp" if paired else "DIF"]
    return E["PCp" if paired else "PC"][mid if cond == "focal" else ihw, :, jc]

def _nanmax_phys(v, pop):
    v = np.where(PHYS[pop], v, np.nan)
    return float(np.nanmax(v)) if np.isfinite(v).any() else np.nan

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        for pop in ("K", "R"):
            E = PSY_ENS[(d, a, pop)]
            for cond, lab, _ in EXT:
                cu, cp = ext_curve(E, cond), ext_curve(E, cond, True)
                for k, c in enumerate(PSY_CONTRASTS):
                    rows.append(dict(direction=d, arch=a, bg=pop, condition=lab, contrast=c, physical=bool(PHYS[pop][k]),
                                     pc=cu[k], pc_paired=cp[k]))
pd.DataFrame(rows).to_csv(os.path.join(P["tables"], "S_extent_pc_long.csv"), index=False)

fig, axes = plt.subplots(2, 2, figsize=(DOUBLE * 0.85, DOUBLE * 0.7), sharex=True, sharey=True)
for i, d in enumerate(DIRECTIONS):
    for j, pop in enumerate(("K", "R")):
        ax = axes[i, j]
        for cond, lab, mk in EXT:
            M = np.array([ext_curve(PSY_ENS[(d, a, pop)], cond) for a in ARCHS], float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med, lo, hi = np.nanmedian(M, 0), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)
            ax.fill_between(PSY_CONTRASTS, lo, hi, color=EXT_COL[cond], alpha=0.18, lw=0)
            ax.plot(PSY_CONTRASTS, med, marker=mk, ms=2.8, color=EXT_COL[cond], lw=1.1, label=lab)
        ax.axhline(PC_DPRIME, ls="--", c="grey", lw=0.7); ax.axhline(0.5, ls=":", c="grey", lw=0.7)
        if c_lo < C_PHYS[pop] < c_hi:
            ax.axvline(C_PHYS[pop], color="0.3", ls="-.", lw=0.8)
        ax.set_xscale("log"); ax.set_xlim(c_lo, c_hi); plain_log(ax, "x", ticks=PSY_CONTRASTS)
        ax.tick_params(axis="x", labelsize=6)
        if i == 1:
            ax.set_xlabel("Peak attenuation fraction c (log scale)")
        if j == 0:
            ax.set_ylabel("2AFC proportion correct")
grid_headers(axes, COL_BG, ROW_TR)
fig.tight_layout()
h_, l_ = axes[0, 0].get_legend_handles_labels()
h_ += [plt.Line2D([], [], ls="--", c="grey", lw=0.7), plt.Line2D([], [], color="0.3", ls="-.", lw=0.8)]
l_ += [f"criterion d′ = {PSY_DPRIME_CRIT:g}", "airless lung: physical limit"]
legend_below(fig, handles=h_, labels=l_, ncol=3)
savefig(fig, "F21_lesion_extent", "Does a larger or more diffuse opacity help? Unpaired 2AFC proportion correct for a focal "
        f"consolidation (size {PSY_SIZES[mid]:g}), a consolidation as wide as the hemithorax (lobar/whole-lung, size "
        f"{PSY_SIZES[ihw]:g}) and diffuse bilateral opacification (patchy texture over both eroded lung fields). Lines: "
        "median over the eight architectures (seed ensembles); bands: interquartile range across architectures. Rows: training "
        "population; columns: background population. Dashed: detection criterion; dotted: chance; dash-dot: density of "
        "airless lung.")

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
        for pop in ("K", "R"):
            E = PSY_ENS[(d, a, pop)]; bn = "ped. bg" if pop == "K" else "adult bg"
            r[f"Peak c: PC peak → PC at c = {PSY_CONTRASTS[-1]:g} ({bn})"] = f"{E['peak_c']:g}: {E['peak_pc']:.2f} → {E['top_pc']:.2f}"
            r[f"Max PC, physical c: {' / '.join(e[0] for e in EXT)} ({bn})"] = " / ".join(
                f"{_nanmax_phys(ext_curve(E, cond), pop):.2f}" for cond, *_ in EXT)
            r[f"Paired threshold c, PC = 0.75 ({bn})"] = fmt_thr(E["thr_p"][mid, jc], E["flag_p"][mid, jc], pop)
            r[f"PSI paired ({bn})"] = fmt_msd(PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.bg == pop)].psi_bke.values)
        rows.append(r)
save_table(pd.DataFrame(rows), "S_T12b_tuning_extent", "Response tuning and lesion extent (seed-ensemble observers, "
           f"consolidation). Peak c: contrast of maximal unpaired PC at size {PSY_SIZES[mid]:g}, with the PC at the peak and "
           "at the highest tested contrast (a drop indicates a non-monotonic, tuned response to opacity density). Max PC: "
           "best unpaired PC at physically possible contrasts for the focal, whole-lung and diffuse bilateral conditions. "
           f"Paired (background-known-exactly) threshold: contrast at which adding a lesion of size {PSY_SIZES[mid]:g} to the "
           "same radiograph raises the score on 75% of backgrounds; for a deterministic network this measures how "
           "consistently the response moves in the right direction, not detection among patients. PSI paired: as PSI in "
           "Table 12 for the paired task (mean ± SD over seeds).")

# %%
#@title 26c · Replication on a third background population: VinDr-CXR normals (Table S12c)
def boot_mean_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def ccc(x, y):
    """Lin's concordance correlation coefficient."""
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 3:
        return np.nan
    return float(2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))

if "V" in BG_POPS:
    rows = []
    for d in DIRECTIONS:
        for a in ARCHS:
            r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
            for pop in ("R", "V"):
                E = PSY_ENS[(d, a, pop)]; bn = "RSNA bg" if pop == "R" else "VinDr bg"
                r[f"Threshold c ({bn})"] = fmt_thr(E["thr"][mid, jc], E["flag"][mid, jc], pop, E["thr_lo"][mid, jc], E["thr_hi"][mid, jc])
                r[f"Most detectable size ({bn})"] = "n.e." if E["fit"][jc] is None else f"{E['opt'][jc]:g}"
                r[f"C–D slopes, smaller / larger ({bn})"] = f"{fmt_branch(E, jc, 'below')} / {fmt_branch(E, jc, 'above')}"
                r[f"Max PC focal / diffuse ({bn})"] = (f"{_nanmax_phys(E['PC'][mid, :, jc], pop):.2f} / "
                                                     f"{_nanmax_phys(E['DIF'], pop):.2f}")
                r[f"PSI ({bn})"] = fmt_msd(PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.bg == pop)].psi.values)
            rows.append(r)
    W_ = PSY_RUN.pivot_table(index=["direction", "arch", "seed"], columns="bg", values="psi").reset_index()
    REP = {}
    for d in DIRECTIONS:
        w = W_[W_.direction == d]
        REP[d] = dict(rho=spearman_ci(w.R, w.V)[:3], ccc=ccc(w.R, w.V), diff=boot_mean_ci(w.V - w.R))
    rep_txt = "; ".join(f"{POP_LABEL[d]}-trained: Spearman ρ = {REP[d]['rho'][0]:.2f} [{REP[d]['rho'][1]:.2f}, "
                        f"{REP[d]['rho'][2]:.2f}], CCC = {REP[d]['ccc']:.2f}" for d in DIRECTIONS)
    save_table(pd.DataFrame(rows), "S_T12c_third_background_vindr", "Replication of the psychophysics on a third "
               f"background population: {len(BG['V']['idx'])} normal radiographs from VinDr-CXR (Vietnam; every reader "
               "reported no finding), never used for training, with the identical contrast–detail and diffuse design. "
               "Columns as Table 12 and Table S12b, shown next to the RSNA adult backgrounds. Agreement of the per-run "
               f"psychophysical sensitivity index between the two adult background populations: {rep_txt}.")
    print("PSI agreement RSNA vs VinDr backgrounds:", rep_txt)
else:
    print("Third background population not available: Table S12c skipped.")

# %%
#@title 27 · Anatomical blind spots and extra-pulmonary responsiveness (Table 13, Figures 13–14)
LOC_C = max(PSY_LOC_CONTRASTS)
def zone_pc(d, a, pop, c=LOC_C):
    g = PSY_LONG[(PSY_LONG.exp == "loc") & (PSY_LONG.direction == d) & (PSY_LONG.arch == a) & (PSY_LONG.bg == pop)
                 & np.isclose(PSY_LONG.contrast, c)]
    return g.groupby("zone").pc.mean().reindex(ZONES)

fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, DOUBLE * 0.66), layout="constrained")
for i, d in enumerate(DIRECTIONS):
    for j, pop in enumerate(("K", "R")):
        ax = axes[i, j]
        M = np.array([zone_pc(d, a, pop).values for a in ARCHS], float)
        im = ax.imshow(M, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        for (r_, c_), v in np.ndenumerate(M):
            ax.text(c_, r_, "–" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if np.isfinite(v) and v > 0.8 else "black")
        ax.set_xticks(range(len(ZONES))); ax.set_xticklabels([ZONE_ABBR.get(z, z) for z in ZONES], fontsize=6)
        ax.set_yticks(range(len(ARCHS))); ax.set_yticklabels([ARCH_LABEL[a] for a in ARCHS] if j == 0 else [], fontsize=6)
        ax.grid(False); ax.tick_params(length=0)
        if i == 1:
            ax.set_xlabel("Lung zone")
grid_headers(axes, COL_BG, ROW_TR)
fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.45, aspect=35, pad=0.02, label="2AFC proportion correct")
savefig(fig, "F13_blind_spots", f"Anatomical detectability maps: 2AFC proportion correct by lung zone for lesions of size "
        f"{PSY_LOC_SIZE} and contrast c = {LOC_C} (mean of both morphologies; seeds averaged). Rows: training population; "
        "columns: background population. Zones: R/L = patient right/left; U/M/L = upper/middle/lower third; RC = "
        "retrocardiac. Low values mark blind spots.")

C_OUT = max([c for c in PSY_OUT_CONTRASTS if c <= min(C_PHYS["K"], C_PHYS["R"]) + 1e-9] or PSY_OUT_CONTRASTS)   # physical
rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
        for pop in ("K", "R"):
            z = zone_pc(d, a, pop); bgname = "ped" if pop == "K" else "adult"
            lower = np.nanmean([z.get("R-lower"), z.get("L-lower")])
            r[f"Mean zone PC ({bgname})"] = round(float(np.nanmean(z.values)), 3)
            r[f"Retrocardiac − lower-zone PC ({bgname})"] = round(float(z.get("Retrocardiac") - lower), 3)
            sub = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.bg == pop)]
            pin = np.nanmean([sub[f"in_{C_OUT}_{m}"].mean() for m in PSY_MORPHS])
            pout = np.nanmean([sub[f"out_{C_OUT}_{m}"].mean() for m in PSY_MORPHS])
            r[f"PC in-lung / extra-pulmonary, c = {C_OUT:g} ({bgname})"] = f"{pin:.2f} / {pout:.2f}"
        rows.append(r)
save_table(pd.DataFrame(rows), "T13_blind_spots_specificity", "Location-dependent detectability and anatomical "
           "specificity. Extra-pulmonary PC > 0.5 means the model raises its pneumonia score for densities outside the lungs.")

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), sharey=True)
c_out = C_OUT; w = 0.38
for ax, d in zip(axes, DIRECTIONS):
    for k_, a in enumerate(ARCHS):
        sub = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & PSY_RUN.bg.isin(["K", "R"])]
        pin = sub[[f"in_{c_out}_{m}" for m in PSY_MORPHS]].mean(1); pout = sub[[f"out_{c_out}_{m}" for m in PSY_MORPHS]].mean(1)
        ax.bar(k_ - w / 2, pin.mean(), w, color=ARCH_COLOR[a], yerr=pin.std(ddof=1) if len(pin) > 1 else None, capsize=1.5)
        ax.bar(k_ + w / 2, pout.mean(), w, color=ARCH_COLOR[a], alpha=0.35, hatch="////", edgecolor=ARCH_COLOR[a],
               yerr=pout.std(ddof=1) if len(pout) > 1 else None, capsize=1.5)
    ax.axhline(0.5, ls=":", c="grey"); ax.set_xticks(range(len(ARCHS)))
    ax.set_xticklabels([ARCH_LABEL[a] for a in ARCHS], rotation=40, ha="right", fontsize=6)
    ax.set_title(f"{POP_LABEL[d]}-trained"); ax.set_ylim(0.3, 1.0)
axes[0].set_ylabel(f"2AFC proportion correct\n(peak contrast c = {c_out})")
fig.tight_layout()
legend_below(fig, handles=[Patch(facecolor="0.45", edgecolor="0.45"),
                           Patch(facecolor=(0.45, 0.45, 0.45, 0.35), edgecolor="0.45", hatch="////"),
                           plt.Line2D([], [], ls=":", c="grey")],
             labels=["opacity inside the lungs", "same opacity outside the lungs (extra-pulmonary)", "chance (0.5)"], ncol=3)
savefig(fig, "F14_anatomical_specificity", "Anatomical specificity: identical opacities placed inside the lungs (solid) "
        "or in extra-pulmonary soft tissue (hatched); both background populations and morphologies pooled (mean ± SD "
        "over seeds). Values above chance outside the lungs reveal non-anatomical shortcuts.")

# %%
#@title 27b · Do synthetic findings transfer to real opacities? Transplant equivalence and removal counterfactuals (Tables 19–20, Figure 23)
def removal_stats(d, a, s, S_):
    R_ = REAL[(d, a, s)]
    po, pr_, no, nr = (R_[f"rm_{S_}_{k}"] for k in ("pos_orig", "pos_rem", "neg_orig", "neg_rem"))
    y = np.r_[np.ones(len(po)), np.zeros(len(no))]
    auc0, auc1 = fast_auc(y, np.r_[po, no]), fast_auc(y, np.r_[pr_, nr])     # both classes went through the procedure
    out = dict(auc_orig=auc0, auc_removed=auc1, d_auc=auc0 - auc1, share=(auc0 - auc1) / max(auc0 - 0.5, 0.02),
               logit_drop=float(np.mean(po - pr_) - np.mean(no - nr)), frac_down=float(np.mean(po > pr_)))
    I_ = INPR.get((d, a, s), {}) if "INPR" in globals() else {}
    if f"inp_{S_}_pos_inp" in I_:                    # whole-box replacement (density and texture), both classes processed
        pi, ni = I_[f"inp_{S_}_pos_inp"], I_[f"inp_{S_}_neg_inp"]
        auc2 = fast_auc(y, np.r_[pi, ni])
        out.update(auc_box=auc2, share_box=(auc0 - auc2) / max(auc0 - 0.5, 0.02),
                   logit_drop_box=float(np.mean(po - pi) - np.mean(no - ni)))
    return out

SRC_OF = REAL_LES.source.values if len(REAL_LES) else np.array([])
EQ, RMV = [], []
for (d, a, s) in GRID:
    R_ = REAL[(d, a, s)]
    for pop in BG_POPS:
        clean = R_[f"clean_{pop}"]
        for kk in REAL_K:
            tp, tw, ts = R_[f"tp_{pop}_{kk:g}"], R_[f"tw_{pop}_{kk:g}"], R_[f"ts_{pop}_{kk:g}"]
            for src in [None] + REAL_SRC:
                m_ = np.ones(len(tp), bool) if src is None else SRC_OF == src
                if m_.sum() >= 3:
                    cb = clean[TP_B[pop][m_]]
                    EQ.append(dict(direction=d, arch=a, seed=s, bg=pop, k=kk, source=src or "all",
                                   pc_real=float(pc_vec(tp[m_], clean)), pc_twin=float(pc_vec(tw[m_], clean)),
                                   pc_anat=float(pc_vec(ts[m_], clean)),
                                   pc_bke_real=float(np.mean(tp[m_] > cb)), pc_bke_twin=float(np.mean(tw[m_] > cb)),
                                   pc_bke_anat=float(np.mean(ts[m_] > cb)),
                                   pc_real_vs_anat=float(np.mean((tp[m_] > ts[m_]) + 0.5 * (tp[m_] == ts[m_])))))
    for S_ in REAL_SRC:
        if len(R_.get(f"rm_{S_}_pos_orig", [])) >= 3:
            RMV.append(dict(direction=d, arch=a, seed=s, source=S_, **removal_stats(d, a, s, S_)))
EQ, RMV = pd.DataFrame(EQ), pd.DataFrame(RMV)
EQ.to_csv(os.path.join(P["tables"], "S_real_vs_twin_long.csv"), index=False)
RMV.to_csv(os.path.join(P["tables"], "S_real_removal_per_run.csv"), index=False)

if len(EQ):
    E_all = EQ[EQ.source == "all"]
    CCC_ALL = ccc(E_all.pc_real, E_all.pc_twin)
    RHO_ALL = spearman_ci(E_all.pc_real, E_all.pc_twin)
    rows = []
    for d in DIRECTIONS:
        for pop in BG_POPS:
            g = E_all[(E_all.direction == d) & (E_all.bg == pop)]
            r = {"Training population": POP_LABEL[d], "Backgrounds": BG_NAME[pop]}
            for kk in REAL_K:
                gk = g[g.k == kk]
                r[f"PC real / twin / sham, ×{kk:g}"] = (f"{gk.pc_real.median():.2f} / {gk.pc_twin.median():.2f} / "
                                                              f"{gk.pc_anat.median():.2f}")
            g1 = g[g.k == 1.0]
            r["Real opacity > sham map (paired, ×1)"] = f"{g1.pc_real_vs_anat.median():.2f}"
            m_, lo_, hi_ = boot_mean_ci(g.pc_real - g.pc_twin)
            r["Δ PC (real − twin) [95% CI]"] = fmt_ci(m_, lo_, hi_)
            r["CCC (real, twin)"] = f"{ccc(g.pc_real, g.pc_twin):.2f}"
            r["Spearman ρ (real, twin) across models"] = f"{spearman_ci(g.pc_real, g.pc_twin)[0]:.2f}"
            w_ = stats.wilcoxon(g.pc_real, g.pc_twin) if len(g) >= 6 and np.any(g.pc_real != g.pc_twin) else None
            r["Wilcoxon p"] = fmt_p(w_.pvalue) if w_ else "–"
            rows.append(r)
    save_table(pd.DataFrame(rows), "T19_real_vs_synthetic_twin", "Stimulus equivalence: unpaired 2AFC proportion correct "
               f"for real radiologist-boxed opacities (RSNA{' and VinDr' if 'V' in REAL_SRC else ''} test positives; "
               f"n = {len(REAL_LES)} lesions) transplanted into the psychophysics backgrounds at the homologous position "
               "(real: excess density over the median normal anatomy of 20 reference radiographs at the homologous position), "
               "versus (sham) the identical extraction applied to a held-out normal radiograph, and (twin) a synthetic "
               "consolidation inscribed in the same box with the same net integrated density, stacked on the sham map. All three are shown at the measured density (×1) and at half and double density. "
               "Values are medians over the trained models (one value per run). 'Real opacity > sham map': paired "
               "probability that the transplanted real map scores higher than the sham map in the same background. "
               "Δ and its bootstrap CI over runs; CCC: Lin's concordance of real and twin PC across runs and densities. "
               f"Pooled over everything, CCC = {CCC_ALL:.2f} and Spearman ρ = {RHO_ALL[0]:.2f} [{RHO_ALL[1]:.2f}, {RHO_ALL[2]:.2f}]. "
               "Real and twin both above the sham control and ranking the models alike means that the synthetic stimuli "
               "probe the sensitivity that real opacities engage; a positive Δ means the synthetic probe is conservative "
               "(a real opacity is detected at least as well as a smooth consolidation of the same net density).")
if len(RMV):
    rows = []
    for d in DIRECTIONS:
        for a in ARCHS:
            r = {"Training population": POP_LABEL[d], "Architecture": ARCH_LABEL[a]}
            for S_ in REAL_SRC:
                g = RMV[(RMV.direction == d) & (RMV.arch == a) & (RMV.source == S_)]
                has_box = "auc_box" in g and g.auc_box.notna().any()
                r[f"{SRC_NAME[S_]}: AUC original → density removed" + (" → box replaced" if has_box else "")] = (
                    f"{g.auc_orig.mean():.3f} → {g.auc_removed.mean():.3f}" + (f" → {g.auc_box.mean():.3f}" if has_box else ""))
                r[f"{SRC_NAME[S_]}: share lost, density removed"] = fmt_msd(g.share.values, 2)
                if has_box:
                    r[f"{SRC_NAME[S_]}: share lost, box replaced"] = fmt_msd(g.share_box.values, 2)
            rows.append(r)
    _mc = ""
    for S_ in REAL_SRC:
        _g = REAL_LES[REAL_LES.source == S_] if len(REAL_LES) else REAL_LES
        if len(_g) and "dens_after" in _g:
            _pz = _g.dens > 0
            _mc += (f" Manipulation check ({SRC_NAME[S_]}): net box density over normal anatomy, median {_g.dens.median():.3f}"
                    f" (noise floor {_g.dens_null.median():.3f}); after density removal, median "
                    f"{_g.dens_after[_pz].median():.3f} (IQR {_g.dens_after[_pz].quantile(.25):.3f} to "
                    f"{_g.dens_after[_pz].quantile(.75):.3f}) for the {_pz.mean():.0%} of lesions with Δ > 0"
                    + (f"; after box replacement, median {_g.dens_inp.median():.3f} over all lesions" if "dens_inp" in _g else "")
                    + ".")
    save_table(pd.DataFrame(rows), "T20_real_opacity_removal", "Counterfactual removal of the radiologist-boxed opacity "
               "from real positive radiographs (RSNA" + (" and VinDr" if "V" in REAL_SRC else "") + " test positives), with "
               "the identical procedure applied at the homologous box of normal radiographs (sham), so that both classes are "
               "processed. Density removed: the smooth excess density the opacity adds to the median normal anatomy at that "
               "position (20 reference radiographs, cell 17b) is removed by Beer–Lambert inversion, scaled so that the box is "
               "left with exactly the net density of normal anatomy (Δ = 0; never more than the density of airless lung is "
               "removed, and nothing where Δ ≤ 0); the texture inside the box remains. Box replaced: everything inside the box, density and texture, is replaced by the homologous anatomy "
               "of another normal radiograph, blended in seamlessly (Poisson cloning). Share lost: (AUC original − AUC after) "
               "÷ (AUC original − 0.5), the part of the model's above-chance discrimination of these images that depends on "
               "the box content (mean ± SD over seeds). Whatever remains after box replacement comes from outside the "
               "annotated boxes." + _mc)

    # convergent validity: does synthetic focal sensitivity predict reliance on real opacities?
    CONV_REAL = []
    for (d, a, s) in GRID:
        for S_ in REAL_SRC:
            rr = RMV[(RMV.direction == d) & (RMV.arch == a) & (RMV.seed == s) & (RMV.source == S_)]
            pp = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.seed == s) & (PSY_RUN.bg == S_)]
            if len(rr) and len(pp):
                CONV_REAL.append(dict(direction=d, arch=a, seed=s, source=S_, psi=float(pp.psi.iloc[0]),
                                      share=float(rr.share.iloc[0]), logit_drop=float(rr.logit_drop.iloc[0]),
                                      share_box=float(rr.share_box.iloc[0]) if "share_box" in rr else np.nan))
    CONV_REAL = pd.DataFrame(CONV_REAL)

fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))
ax = axes[0]
if len(EQ):
    mk_pop = {"K": "^", "R": "s", "V": "D"}; al_k = {kk: a_ for kk, a_ in zip(REAL_K, (0.35, 0.65, 0.95))}
    for d in DIRECTIONS:
        for pop in BG_POPS:
            for kk in REAL_K:
                g = E_all[(E_all.direction == d) & (E_all.bg == pop) & (E_all.k == kk)]
                ax.scatter(g.pc_twin, g.pc_real, s=9, marker=mk_pop[pop], color=POP_COLOR[d], alpha=al_k[kk], lw=0)
    lim = [min(0.45, E_all[["pc_real", "pc_twin"]].min().min()), 1.0]
    ax.plot(lim, lim, ls="--", c="grey", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("PC, matched synthetic twin"); ax.set_ylabel("PC, transplanted real opacity")
    ax.set_title(f"a  Real vs synthetic (ρ = {RHO_ALL[0]:.2f})", fontsize=7.5, loc="left")
ax = axes[1]
HAS_BOX = len(RMV) > 0 and "auc_box" in RMV and RMV.auc_box.notna().any()
if len(RMV):
    S0 = REAL_SRC[0]
    for k_, d in enumerate(DIRECTIONS):
        for y_, a in enumerate(ARCHS):
            g = RMV[(RMV.direction == d) & (RMV.arch == a) & (RMV.source == S0)]
            yy = y_ + (k_ - 0.5) * 0.3
            xs_ = [g.auc_orig.mean(), g.auc_removed.mean()] + ([g.auc_box.mean()] if HAS_BOX else [])
            ax.plot([min(xs_), max(xs_)], [yy, yy], color=POP_COLOR[d], lw=1.2, alpha=0.7)
            ax.plot(g.auc_orig.mean(), yy, "o", ms=3.5, color=POP_COLOR[d])
            ax.plot(g.auc_removed.mean(), yy, "o", ms=3.5, mfc="white", color=POP_COLOR[d])
            if HAS_BOX:
                ax.plot(g.auc_box.mean(), yy, "x", ms=3.8, mew=1.1, color=POP_COLOR[d])
    ax.axvline(0.5, ls=":", c="grey", lw=0.7)
    ax.set_yticks(range(len(ARCHS))); ax.set_yticklabels([ARCH_LABEL[a] for a in ARCHS], fontsize=6); ax.invert_yaxis()
    ax.set_xlabel(f"AUC on {SRC_NAME[S0]} positives vs normals"); ax.grid(axis="y", visible=False)
    ax.set_title("b  Removing the boxed opacity", fontsize=7.5, loc="left")
ax = axes[2]
# does the purely synthetic sensitivity index predict how well a model detects REAL opacities in the same backgrounds?
PSI_REAL = (E_all[E_all.k == 1.0].merge(PSY_RUN[["direction", "arch", "seed", "bg", "psi"]], on=["direction", "arch", "seed", "bg"])
            if len(EQ) else pd.DataFrame())
if len(PSI_REAL):
    for d in DIRECTIONS:
        for pop in BG_POPS:
            g = PSI_REAL[(PSI_REAL.direction == d) & (PSI_REAL.bg == pop)]
            ax.scatter(g.psi, g.pc_real, s=10, marker=mk_pop[pop], color=POP_COLOR[d], alpha=0.75, lw=0)
    RHO_PSI_REAL = spearman_ci(PSI_REAL.psi, PSI_REAL.pc_real)
    RHO_PSI_REAL_D = {d: spearman_ci(PSI_REAL[PSI_REAL.direction == d].psi, PSI_REAL[PSI_REAL.direction == d].pc_real)
                      for d in DIRECTIONS}
    ax.axhline(0.5, ls=":", c="grey", lw=0.7)
    ax.set_xlabel("PSI, synthetic lesions (same backgrounds)"); ax.set_ylabel("PC, transplanted real opacities (×1)")
    ax.set_title(f"c  Synthetic predicts real (ρ = {RHO_PSI_REAL[0]:.2f})", fontsize=7.5, loc="left")
if len(RMV):                                   # panel b markers: legend inside panel b (empty low-AUC side)
    axes[1].legend(handles=[plt.Line2D([], [], ls="", marker="o", color="0.4", ms=3.5),
                            plt.Line2D([], [], ls="", marker="o", mfc="white", color="0.4", ms=3.5)]
                   + ([plt.Line2D([], [], ls="", marker="x", color="0.4", ms=3.8, mew=1.1)] if HAS_BOX else []),
                   labels=["original", "density removed"] + (["box replaced"] if HAS_BOX else []),
                   loc="lower left", fontsize=6, frameon=False, handletextpad=0.3)
fig.tight_layout()
legend_below(fig, handles=[Patch(color=POP_COLOR[d]) for d in DIRECTIONS]
             + [plt.Line2D([], [], ls="", marker={"K": "^", "R": "s", "V": "D"}[p], color="0.4", ms=4) for p in BG_POPS],
             labels=[f"{POP_LABEL[d]}-trained" for d in DIRECTIONS] + [BG_NAME[p] for p in BG_POPS],
             ncol=len(DIRECTIONS) + len(BG_POPS))
savefig(fig, "F23_real_lesion_validation", "Linking synthetic and real opacities. (a) Unpaired 2AFC proportion correct "
        "for transplanted real opacities versus synthetic twins (a consolidation inscribed in the same box with the same net "
        "integrated density, on the same sham map); one point per trained model, background population (marker) and density "
        f"multiple (opacity ×{', ×'.join(f'{k:g}' for k in REAL_K)}: light to dark); dashed: identity. (b) AUC of each "
        f"architecture on {SRC_NAME[REAL_SRC[0]]} test positives versus normals before (filled) and after (open) "
        "density-matched removal of the boxed excess density" + (", and after replacing everything inside the box with normal "
        "anatomy from another radiograph (cross)" if HAS_BOX else "") + ", with the same procedure applied to normals "
        "(mean over seeds; VinDr in Table 20). "
        "(c) The psychophysical sensitivity index measured with synthetic lesions predicts how well the same model detects "
        "transplanted real opacities in the same backgrounds (one point per trained model and background population; "
        "Spearman ρ pooled" + ("; within training population " + ", ".join(
            f"{POP_LABEL[d].split()[0].lower()} {RHO_PSI_REAL_D[d][0]:.2f}" for d in DIRECTIONS) if len(PSI_REAL) else "")
        + ").")

# Supplementary figure: what the two counterfactuals do to a radiograph
if len(RM) and len(INP):
    S0 = REAL_SRC[0]; P0, N0 = REAL_POS[S0], REAL_NEG[S0]
    pick = sorted({int(k) for k in np.linspace(0, len(P0) - 1, 3)})
    cases = [("pos", k) for k in pick] + [("neg", pick[0])]
    fig, axes = plt.subplots(len(cases), 4, figsize=(DOUBLE, 1.75 * len(cases)), squeeze=False)
    for r_i, (kind, j) in enumerate(cases):
        im0 = RM[S0][f"{kind}_orig"][j].astype(np.float32); im1 = RM[S0][f"{kind}_rem"][j].astype(np.float32)
        im2 = INP[S0][f"{kind}_inp"][j].astype(np.float32)
        ip = int(P0[j]); bx = _box_list224(ip)
        if kind == "neg":
            bx = map_boxes(bx, _anat224(ip, RM[S0]["pos_orig"][j].astype(np.float64)), _anat224(int(N0[j]), im0.astype(np.float64)))
        for c_i, (img, ttl) in enumerate([(im0, "original"), (im1, "density removed"), (im2, "whole box replaced"),
                                          (im0 - im2, "original − box replaced")]):
            ax = axes[r_i, c_i]
            ax.imshow(img, cmap="gray" if c_i < 3 else "RdBu_r", vmin=0 if c_i < 3 else -0.3, vmax=1 if c_i < 3 else 0.3)
            for x, y, w, h in bx:
                ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#ffcc00", lw=0.6))
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if r_i == 0:
                ax.set_title(ttl, fontsize=7)
        axes[r_i, 0].set_ylabel(f"{SRC_NAME[S0]} {'positive' if kind == 'pos' else 'normal (sham)'}", fontsize=6.5)
    fig.tight_layout()
    savefig(fig, "S_F23_counterfactual_examples", "The two real-lesion counterfactuals on test radiographs (yellow: "
            "radiologist boxes; for the normal radiograph, the homologous boxes of the paired positive). Density removed: "
            "the smooth excess density over the median normal anatomy at that position is divided out (Beer–Lambert), "
            "scaled so that the box keeps exactly the net density of normal anatomy; texture inside the box remains. Whole box replaced: everything inside the box is replaced by the homologous "
            "anatomy of another normal radiograph, blended in by Poisson cloning. Right: what the replacement took away "
            "(original − replaced; red: brighter in the original, i.e. denser).")

# %%
#@title 28 · Population effects (ANOVA, Table 14, Figure 15) and convergent validity (Table 15, Figure 16)
import statsmodels.api as sm
import statsmodels.formula.api as smf
A_ = PSY_RUN[PSY_RUN.bg.isin(["K", "R"])].rename(columns={"direction": "train"})     # balanced 2 × 2 design
try:
    fit = smf.ols("psi ~ C(train) * C(bg) + C(arch)", data=A_).fit()
    an = sm.stats.anova_lm(fit, typ=2)
    an["partial η²"] = an["sum_sq"] / (an["sum_sq"] + an.loc["Residual", "sum_sq"])
    an.loc["Residual", "partial η²"] = np.nan
    an = an.reset_index().rename(columns={"index": "Effect", "sum_sq": "SS", "df": "df", "F": "F", "PR(>F)": "p"})
    an["p"] = an["p"].map(fmt_p)
    an["Effect"] = an["Effect"].replace({"C(train)": "Training population", "C(bg)": "Background population",
                                         "C(arch)": "Architecture", "C(train):C(bg)": "Training × background"})
except Exception as e:
    an = pd.DataFrame([dict(Effect="ANOVA not estimable", note=str(e)[:80])])
save_table(an, "T14_population_anova", "Two-way ANOVA (type II) of the psychophysical sensitivity index with training "
           "population, background population, their interaction and architecture as factors (one observation per run × "
           "background population). Because every run contributes two observations, Table S14b repeats the analysis "
           "as a linear mixed model with a random intercept per run.")
try:
    A_["run"] = A_.train + "_" + A_.arch + "_" + A_.seed.astype(str)
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    with warnings.catch_warnings():    # statsmodels flags any variance < 0.01 in absolute units as a possible boundary
        warnings.simplefilter("ignore", ConvergenceWarning)    # MLE; PSI variances are ~1e-4, so judge the ICC instead
        mm = smf.mixedlm("psi ~ C(train) * C(bg) + C(arch)", A_, groups=A_["run"]).fit(reml=True)
    NICE = {"C(train)[T.R]:C(bg)[T.R]": "Training × background (adult × adult)",
            "C(train)[T.R]": "Training population: adult", "C(bg)[T.R]": "Background: adult"}
    def nice(t):
        if t.startswith("C(arch)[T."): return "Architecture: " + ARCH_LABEL.get(t[10:-1], t[10:-1])
        return NICE.get(t, t)
    fe = mm.fe_params.drop("Intercept")
    var_run, var_res = float(mm.cov_re.iloc[0, 0]), float(mm.scale)
    mres = pd.DataFrame({"Term": [nice(t) for t in fe.index], "Estimate": fe.values.round(4),
                         "SE": mm.bse_fe[fe.index].values.round(4), "z": (fe / mm.bse_fe[fe.index]).values.round(2),
                         "p": [fmt_p(v) for v in mm.pvalues[fe.index]]})
    mres = pd.concat([mres, pd.DataFrame([
        {"Term": "Variance: run random intercept", "Estimate": float(f"{var_run:.3g}"), "SE": np.nan, "z": np.nan, "p": ""},
        {"Term": "Variance: residual", "Estimate": float(f"{var_res:.3g}"), "SE": np.nan, "z": np.nan, "p": ""}])],
        ignore_index=True)
    save_table(mres, "S_T14b_mixed_model", "Robustness check for Table 14: linear mixed model of the psychophysical "
               "sensitivity index with training population, background population, their interaction and architecture as "
               f"fixed effects and a random intercept per trained run (REML; {mm.nobs:.0f} observations, "
               f"{A_.run.nunique()} runs). Reference levels: pediatric training, pediatric backgrounds and "
               f"{ARCH_LABEL[sorted(A_.arch.unique())[0]]}. Intraclass correlation of the two observations of a run: "
               f"{var_run / max(var_run + var_res, 1e-12):.2f}; the standard errors therefore account for the pairing that the "
               "ANOVA ignores.")
except Exception as e:
    print("Mixed model not estimable:", str(e)[:120])

fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
for d in DIRECTIONS:
    means, cis = [], []
    for j, pop in enumerate(("K", "R")):
        v = A_[(A_.train == d) & (A_.bg == pop)].psi.values
        means.append(v.mean()); cis.append(1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0)
        ax.scatter(np.full(len(v), j) + (0.06 if d == "R" else -0.06) + np.random.default_rng(j).normal(0, 0.015, len(v)),
                   v, s=5, color=POP_COLOR[d], alpha=0.35)
    ax.errorbar([0, 1], means, yerr=cis, color=POP_COLOR[d], marker="o", capsize=3, label=f"Trained on {POP_LABEL[d]}")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pediatric backgrounds", "Adult backgrounds"]); ax.set_ylabel("Psychophysical sensitivity index")
ax.legend(fontsize=6)
fig.tight_layout()
savefig(fig, "F15_population_interaction", "Training population × background population interaction for psychophysical "
        "sensitivity (mean ± 95% CI over runs; dots: individual runs).")

cam_real_lift = {k: float(np.nanmean(v["real_R_lift"])) if "real_R_lift" in v and np.isfinite(v["real_R_lift"]).any()
                 else np.nan for k, v in CAM.items()}
_rm_share = {(r.direction, r.arch, r.seed): r.share for r in RMV[RMV.source == "R"].itertuples()} if len(RMV) else {}
V = []
for (d, a, s) in GRID:
    pr = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.arch == a) & (PSY_RUN.seed == s)].set_index("bg")
    k_ = CFG["SEEDS"].index(s); av = met(d, a, "third-site", "auc")
    V.append(dict(direction=d, arch=a, seed=s, ext_auc=met(d, a, "external", "auc")[k_],
                  in_auc=met(d, a, "in-domain", "auc")[k_],
                  val_auc=float(RUNS[(RUNS.run == run_id(d, a, s))].best_val_auc.iloc[0]),
                  psi_target=pr.loc["R" if d == "K" else "K", "psi"], psi_source=pr.loc[d, "psi"],
                  psi_v=pr.loc["V", "psi"] if "V" in pr.index else np.nan,
                  auc_v=av[k_] if len(av) > k_ else np.nan,
                  real_share=_rm_share.get((d, a, s), np.nan), cam_lift=cam_real_lift[(d, a, s)]))
V = pd.DataFrame(V)
V.to_csv(os.path.join(P["tables"], "S_convergent_validity_per_run.csv"), index=False)
PRED_COLS = {"ext_auc": [("in_auc", "In-domain test AUC"), ("val_auc", "Source validation AUC"),
                         ("psi_source", "PSI on source-population normals"),
                         ("psi_target", "PSI on target-population normals (normal radiographs only)"),
                         ("real_share", "Reliance on real RSNA opacities (removal, Table 20)"),
                         ("cam_lift", "Grad-CAM energy lift on RSNA boxes")],
             "auc_v": [("in_auc", "In-domain test AUC"), ("ext_auc", "Cross-population AUC (the other training site)"),
                       ("psi_source", "PSI on source-population normals"),
                       ("psi_v", "PSI on VinDr normals (normal radiographs only)"),
                       ("real_share", "Reliance on real RSNA opacities (removal, Table 20)"),
                       ("cam_lift", "Grad-CAM energy lift on RSNA boxes")]}
TARGET_NAME = {"ext_auc": "Cross-population AUC (Kermany ↔ RSNA)", "auc_v": "VinDr third-site AUC"}
TARGETS = ["ext_auc"] + (["auc_v"] if V.auc_v.notna().sum() >= 4 else [])
rows, praw = [], []
for tgt in TARGETS:
    for scope, sub in [("Pooled", V)] + [(f"{POP_LABEL[d]}-trained", V[V.direction == d]) for d in DIRECTIONS]:
        for col, lab in PRED_COLS[tgt]:
            rho, lo, hi, p, n = spearman_ci(sub[col], sub[tgt])
            prho, pp = partial_spearman(sub[col], sub[tgt], sub.in_auc) if col != "in_auc" else (np.nan, np.nan)
            praw.append(p)
            rows.append({"Target": TARGET_NAME[tgt], "Scope": scope, "Predictor": lab, "n runs": n,
                         "Spearman ρ [95% CI]": fmt_ci(rho, lo, hi, 2), "p": fmt_p(p),
                         "Partial ρ | in-domain AUC": "–" if not np.isfinite(prho) else f"{prho:.2f}", "p (partial)": fmt_p(pp)})
T15 = pd.DataFrame(rows); T15["p (Holm, whole table)"] = [fmt_p(v) for v in holm(praw)]
save_table(T15, "T15_convergent_validity", "Which pre-deployment signal anticipates performance at a new "
           "site? Spearman correlations across trained models (bootstrap CIs) and partial correlations controlling for "
           "in-domain AUC, for the cross-population AUC (Kermany ↔ RSNA) and, where available, for the VinDr third site. "
           "PSI on target-population normals needs only normal radiographs from the deployment site (no positive cases); "
           "reliance on real opacities is the share of above-chance RSNA AUC lost when the boxed excess density is digitally "
           "removed. Pooled correlations mix two training populations whose AUC levels differ, so the within-population rows "
           "are the primary evidence. Holm: p adjusted over every correlation in this table. Robustness checks for PSI "
           "(architecture means, within-architecture variation, images disjoint from the psychophysics backgrounds, "
           "control for simple score statistics on the target normals) are in Table S15b.")

# ---- Table S15b: is the PSI → site-AUC association robust? ----
# (i) runs of one architecture share their architecture, so the association is repeated on architecture means (n = 8) and
# on the seed-to-seed deviations within each architecture; (ii) the AUC is recomputed on images disjoint from the
# psychophysics backgrounds; (iii) PSI is compared with, and controlled for, simple statistics of the model's scores on
# the same kind of data PSI needs (target-site normals): mean and SD of the logit and the false-positive rate at the
# source-validation threshold.
def partial_spearman_multi(x, y, Z):
    d = pd.DataFrame(dict(x=x, y=y, **{f"z{k}": z for k, z in enumerate(Z)})).dropna()
    if len(d) < len(Z) + 5:
        return np.nan, np.nan
    r = d.rank(); A = np.c_[np.ones(len(r)), r[[f"z{k}" for k in range(len(Z))]].values]
    ex = r.x.values - A @ np.linalg.lstsq(A, r.x.values, rcond=None)[0]
    ey = r.y.values - A @ np.linalg.lstsq(A, r.y.values, rcond=None)[0]
    rho = np.corrcoef(ex, ey)[0, 1]; df_ = len(d) - 2 - len(Z)
    t = rho * math.sqrt(df_ / max(1e-12, 1 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), df_))

TGT_COH = {("ext_auc", "K"): ("R_test", "R"), ("ext_auc", "R"): ("K_test", "K"),
           ("auc_v", "K"): ("V_test", "V"), ("auc_v", "R"): ("V_test", "V")}
ROB = []
for tgt in TARGETS:
    pcol = "psi_target" if tgt == "ext_auc" else "psi_v"
    for (d, a, s) in GRID:
        c, pop = TGT_COH[(tgt, d)]
        if c not in PRED[(d, a, s)] or pop not in BG:
            continue
        y_, z_ = YC[c], PRED[(d, a, s)][c]
        keep = ~np.isin(EIDX[c], BG[pop]["idx"])                    # images not used as psychophysics backgrounds
        nz = z_[keep & (y_ == 0)]
        ROB.append(dict(target=tgt, direction=d, arch=a, seed=s, psi=float(V[(V.direction == d) & (V.arch == a) & (V.seed == s)][pcol].iloc[0]),
                        auc=float(V[(V.direction == d) & (V.arch == a) & (V.seed == s)][tgt].iloc[0]),
                        auc_disjoint=fast_auc(y_[keep], z_[keep]) if len(np.unique(y_[keep])) == 2 else np.nan,
                        n_norm_disjoint=int(len(nz)), norm_mean=float(nz.mean()), norm_sd=float(nz.std()),
                        norm_fpr=float((sig(nz) >= THR[(d, a, s)]["youden"]).mean()),
                        in_auc=float(V[(V.direction == d) & (V.arch == a) & (V.seed == s)].in_auc.iloc[0])))
ROB = pd.DataFrame(ROB)
ROB.to_csv(os.path.join(P["tables"], "S_psi_robustness_per_run.csv"), index=False)
rows = []
for tgt in TARGETS:
    for d in DIRECTIONS:
        g = ROB[(ROB.target == tgt) & (ROB.direction == d)]
        if len(g) < 5:
            continue
        lab = {"Target": TARGET_NAME[tgt], "Training population": POP_LABEL[d]}
        def add(analysis, n, rho, p, ci=None):
            rows.append({**lab, "Analysis": analysis, "n": n,
                         "ρ": "–" if not np.isfinite(rho) else (fmt_ci(rho, ci[0], ci[1], 2) if ci else f"{rho:.2f}"),
                         "p": fmt_p(p)})
        r_ = spearman_ci(g.psi, g.auc); add("Runs (as in Table 15)", r_[4], r_[0], r_[3], r_[1:3])
        r_ = spearman_ci(g.psi, g.auc_disjoint)
        add(f"AUC on images disjoint from the psychophysics backgrounds (≥ {g.n_norm_disjoint.min()} normals)", r_[4], r_[0], r_[3], r_[1:3])
        ga = g.groupby("arch")[["psi", "auc"]].mean()
        r_ = stats.spearmanr(ga.psi, ga.auc) if len(ga) >= 4 else (np.nan, np.nan)
        add("Architecture means (seeds averaged)", len(ga), r_[0], r_[1])
        if g.groupby("arch").size().min() >= 2:
            dv = g[["psi", "auc"]] - g.groupby("arch")[["psi", "auc"]].transform("mean")
            r_ = stats.spearmanr(dv.psi, dv.auc); add("Within architecture (seed-to-seed deviations)", len(dv), r_[0], r_[1])
        r_ = partial_spearman_multi(g.psi, g.auc, [g.in_auc]); add("Partial | in-domain AUC", len(g), *r_)
        r_ = partial_spearman_multi(g.psi, g.auc, [g.norm_fpr]); add("Partial | false-positive rate on target normals", len(g), *r_)
        r_ = partial_spearman_multi(g.psi, g.auc, [g.in_auc, g.norm_mean, g.norm_sd, g.norm_fpr])
        add("Partial | in-domain AUC + score mean, SD and false-positive rate on target normals", len(g), *r_)
        r_ = spearman_ci(-g.norm_fpr, g.auc)
        add("Comparison predictor: false-positive rate on target normals (sign reversed), instead of PSI", r_[4], r_[0], r_[3], r_[1:3])
save_table(pd.DataFrame(rows), "S_T15b_psi_robustness", "Robustness of the association between PSI measured on "
           "normal radiographs of the target site and the AUC the same model reaches there. Seeds of one architecture are "
           "not independent, so the association is repeated on architecture means and on seed-to-seed deviations within "
           "architectures. The AUC is recomputed without the radiographs used as psychophysics backgrounds. Partial "
           "correlations control for in-domain AUC and for simple statistics of the model's scores on the target normals "
           "(the only data PSI needs): mean and SD of the logit and the false-positive rate at the threshold fixed on the "
           "source validation set. A PSI association that survives these controls is not a by-product of how the model "
           "scores normal radiographs of the new site.")

# ---- Figure 16: rows = target (cross-population, VinDr), columns = in-domain AUC vs PSI on target normals ----
TG = [("ext_auc", "Cross-population AUC", "psi_target", "PSI on target-population normals")]
if "auc_v" in TARGETS:
    TG.append(("auc_v", "VinDr third-site AUC", "psi_v", "PSI on VinDr normals"))
fig, axes = plt.subplots(len(TG), 2, figsize=(DOUBLE, 2.45 * len(TG) + 0.55), squeeze=False)
for r_i, (tgt, tlab, pcol, plab) in enumerate(TG):
    for c_i, (col, lab) in enumerate((("in_auc", "In-domain test AUC"), (pcol, plab))):
        ax = axes[r_i, c_i]
        for a in ARCHS:
            for d, mk in zip(DIRECTIONS, ("o", "s")):
                sub = V[(V.arch == a) & (V.direction == d)]
                ax.scatter(sub[col], sub[tgt], color=ARCH_COLOR[a], marker=mk, s=14, edgecolor="white", lw=0.4,
                           label=ARCH_LABEL[a] if (d == DIRECTIONS[0] and r_i == 0 and c_i == 0) else None)
        for k_, d in enumerate(DIRECTIONS):
            sub = V[V.direction == d]; rho, lo, hi, p, n = spearman_ci(sub[col], sub[tgt])
            txt = (f"{POP_LABEL[d].split()[0]}: ρ = {rho:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(rho)
                   else f"{POP_LABEL[d].split()[0]}: ρ n/a")
            ax.text(0.0 if k_ == 0 else 1.0, 1.02, txt, transform=ax.transAxes, ha="left" if k_ == 0 else "right",
                    va="bottom", fontsize=6, color=POP_COLOR[d])
        ax.set_title(f"{'abcd'[2 * r_i + c_i]}  {tlab} vs {lab if lab[:3].isupper() else lab[0].lower() + lab[1:]}",
                     fontsize=7.5, loc="left", pad=13)
        ax.set_xlabel(lab); ax.set_ylabel(tlab if c_i == 0 else "")
fig.tight_layout()
h_, l_ = axes[0, 0].get_legend_handles_labels()
h_ += [plt.Line2D([], [], ls="", marker="o", color="0.5", ms=4), plt.Line2D([], [], ls="", marker="s", color="0.5", ms=4)]
l_ += [f"{POP_LABEL['K']}-trained", f"{POP_LABEL['R']}-trained"]
legend_below(fig, handles=h_, labels=l_, ncol=5)
savefig(fig, "F16_convergent_validity", "Predicting performance at a new site before deployment. Rows: cross-population "
        "AUC (Kermany ↔ RSNA)" + ("; AUC at the VinDr third site" if len(TG) > 1 else "") + ". Left: in-domain AUC "
        "(conventional). Right: psychophysical sensitivity index measured with synthetic lesions on normal radiographs of "
        "the target site (no positive cases needed). Each point is one trained model; ρ: Spearman correlation within each "
        "training population with 95% bootstrap CI (Table 15; robustness checks in Table S15b). Pooled correlations are "
        "not shown because the two training populations differ in both AUC level and PSI.")

# %%
#@title 29 · Grad-CAM localisation with chance, resolution-ceiling, difference-CAM and causal controls (Table 16, Figures 17, 24) and efficiency frontier (Figure 18)
def _spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y)
    return float(stats.spearmanr(x[m], y[m])[0]) if m.sum() >= 5 and np.std(x[m]) > 0 and np.std(y[m]) > 0 else np.nan

def _nm(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan

def cam_summary(c, pre):
    """Per-run summary of one target set: raw metrics, chance, ceiling, normalised lift and difference-CAM."""
    h = c.get(f"{pre}_hit")
    if h is None or not len(h):
        return None
    ok = np.isfinite(h); ch, ce = c[f"{pre}_chance"], c[f"{pre}_ceil"]
    out = dict(n=len(h), degenerate=100 * (1 - ok.mean()), hit=_nm(h), chance=float(np.mean(ch[ok])) if ok.any() else np.nan,
               lift=_nm(c[f"{pre}_lift"]), ceil=_nm(ce))
    out["hit_ratio"] = out["hit"] / max(out["chance"], 1e-6)
    out["lift_norm"] = (out["lift"] - 1) / max(out["ceil"] - 1, 1e-6)          # 0 = chance, 1 = best possible on this grid
    if f"{pre}_lung_energy" in c:
        out["lung_energy"] = _nm(c[f"{pre}_lung_energy"])
    if f"{pre}_dlift" in c:
        dS, dl = c[f"{pre}_dS"], c[f"{pre}_dlift"]
        lo_, hi_ = np.nanpercentile(dS, [100 / 3, 200 / 3])
        out.update(dlift=_nm(dl), dhit=_nm(c[f"{pre}_dhit"]), dlift_norm=(_nm(dl) - 1) / max(out["ceil"] - 1, 1e-6),
                   dlift_resp=_nm(dl[dS >= hi_]), dlift_nonresp=_nm(dl[dS <= lo_]), rho_dS=_spear(dS, dl),
                   frac_up=float(np.mean(dS > 0)), dS_mean=_nm(dS))
        out["dlift_resp_norm"] = (out["dlift_resp"] - 1) / max(out["ceil"] - 1, 1e-6)
    return out

def cam_causal(d, a, s, S_):
    """Per image: CAM energy fraction in the box vs the score drop when the boxed opacity is removed (same images)."""
    c, r = CAM[(d, a, s)], REAL[(d, a, s)]
    e = c.get(f"real_{S_}_energy")
    if e is None or f"rm_{S_}_pos_orig" not in r:
        return None, None, np.nan
    n = len(e); drop = (r[f"rm_{S_}_pos_orig"][:n] - r[f"rm_{S_}_pos_rem"][:n]).astype(float)
    drop = drop - float(np.mean(r[f"rm_{S_}_neg_orig"] - r[f"rm_{S_}_neg_rem"]))        # beyond the sham removal
    return c[f"real_{S_}_lift"], drop, _spear(e, drop)

CAM_TARGETS = [f"real_{S_}" for S_ in REAL_SRC] + [f"syn_{p}" for p in BG_POPS]
TGT_NAME = {**{f"real_{S_}": f"real {SRC_NAME[S_]} boxes" for S_ in REAL_SRC},
            **{f"syn_{p}": f"synthetic, {POP_SHORT[p]} backgrounds" for p in BG_POPS}}
CAMS = []
for (d, a, s) in GRID:
    c = CAM[(d, a, s)]
    for t in CAM_TARGETS:
        sm_ = cam_summary(c, t)
        if sm_ is not None:
            rho_c = cam_causal(d, a, s, t[5:])[2] if t.startswith("real_") else np.nan
            CAMS.append(dict(direction=d, arch=a, seed=s, target=t, grid=int(c.get("grid", 0)), rho_causal=rho_c, **sm_))
CAMS = pd.DataFrame(CAMS)
CAMS.to_csv(os.path.join(P["tables"], "S_gradcam_per_run.csv"), index=False)
GRID_OF = CAMS.groupby("arch").grid.max().to_dict() if len(CAMS) else {}

def _cs(d, a, t, col, k=2):
    g = CAMS[(CAMS.direction == d) & (CAMS.arch == a) & (CAMS.target == t)]
    return fmt_msd(g[col].values, k) if col in g and len(g) else "–"

rows = []
for d in DIRECTIONS:
    for a in ARCHS:
        r = {"Training population": POP_LABEL[d], "Architecture": f"{ARCH_LABEL[a]} ({GRID_OF.get(a, 0)}×{GRID_OF.get(a, 0)})"}
        g = CAMS[(CAMS.direction == d) & (CAMS.arch == a) & (CAMS.target == "real_R")]
        r["RSNA boxes: hit [chance]"] = f"{g.hit.mean():.2f} [{g.chance.mean():.2f}]" if len(g) else "–"
        r["RSNA boxes: lift [ceiling]"] = f"{g.lift.mean():.2f} [{g.ceil.mean():.2f}]" if len(g) else "–"
        r["RSNA: share of achievable lift"] = _cs(d, a, "real_R", "lift_norm")
        r["RSNA: CAM energy in lungs"] = _cs(d, a, "real_R", "lung_energy")
        r["RSNA: ρ(CAM box energy, removal Δscore)"] = _cs(d, a, "real_R", "rho_causal")
        gs = CAMS[(CAMS.direction == d) & (CAMS.arch == a) & (CAMS.target == "syn_R")]
        r["Synthetic: lift [ceiling]"] = f"{gs.lift.mean():.2f} [{gs.ceil.mean():.2f}]" if len(gs) else "–"
        r["Synthetic Δ-CAM lift: responders / non-responders"] = (f"{gs.dlift_resp.mean():.2f} / {gs.dlift_nonresp.mean():.2f}"
                                                                  if len(gs) else "–")
        r["Degenerate CAM, RSNA (%)"] = _cs(d, a, "real_R", "degenerate", 1)
        rows.append(r)
save_table(pd.DataFrame(rows), "T16_gradcam_localisation", "Grad-CAM localisation with its controls (mean over seeds; "
           "architecture: Grad-CAM grid in parentheses). RSNA boxes: radiologist-annotated adult opacities "
           f"(n = {len(CAM_REAL_IDX.get('R', []))} positives, the same images as the removal counterfactual of Table 20). "
           "Hit: CAM maximum inside the target, with the chance rate of a random point (target area fraction) in brackets. "
           "Lift: CAM energy fraction ÷ area fraction (1 = chance), with the resolution ceiling in brackets: the lift of an "
           "oracle map equal to the target, pooled to the model's CAM grid and upsampled like a CAM, i.e. the best any CAM "
           "of that architecture can achieve. Share of achievable lift: (lift − 1) ÷ (ceiling − 1). Energy in lungs: CAM "
           "energy inside the segmented lung fields. ρ: per-image Spearman correlation between the CAM energy in the box "
           "and how much digitally removing the boxed opacity lowers the score (beyond sham removal), a causal check of the "
           "explanation. Synthetic: supra-threshold consolidations on adult backgrounds with exact support "
           f"(size {CAM_SYN_SIZE}, c = {CAM_SYN_CONTRAST}). Δ-CAM: CAM(lesion image) − CAM(the same radiograph without the "
           "lesion), positive part; responders / non-responders: upper / lower tercile of the score change ΔS caused by "
           "the lesion within each model. Degenerate CAMs (zero everywhere after ReLU) are excluded from hit and lift.")

if len(CAMS):
    agg = (CAMS.groupby(["direction", "target"])[[c_ for c_ in ("n", "degenerate", "hit", "chance", "hit_ratio", "lift", "ceil",
                                                             "lift_norm", "lung_energy", "rho_causal", "dlift", "dlift_norm",
                                                             "dlift_resp", "dlift_nonresp", "rho_dS", "frac_up")
                                                   if c_ in CAMS]].mean().round(3).reset_index())
    agg.insert(0, "Training population", agg.pop("direction").map(POP_LABEL))
    agg.insert(1, "Target", agg.pop("target").map(TGT_NAME))
    save_table(agg, "S_T16b_gradcam_controls", "Grad-CAM controls for every target set, mean over architectures and seeds. "
               "hit_ratio: hit ÷ chance; lift_norm: (lift − 1) ÷ (ceiling − 1); rho_causal: per-image Spearman ρ between CAM "
               "energy in the box and the removal score drop; dlift: difference-CAM lift; rho_dS: per-image Spearman ρ "
               "between the lesion-induced score change and the difference-CAM lift; frac_up: share of lesion images whose "
               "score rose.")

# ---- Figure 17: gallery (real RSNA opacities; one synthetic lesion as CAM and as difference-CAM) ----
s0 = CFG["SEEDS"][0]; d0 = DIRECTIONS[-1]                              # adult-trained models: the ones that respond to opacities
real_idx = CAM_REAL_IDX.get("R", np.array([], int))
syn_rows = CAM_SYN_ROWS["R"].iloc[:1]
syn_imgs = render(syn_rows, BG["R"])[0][:, 0].cpu().numpy() if len(syn_rows) else np.zeros((0, IMG, IMG))
n_real = min(2, len(real_idx)); ncol = n_real + 2 * len(syn_imgs)
if ncol:
    fig, axes = plt.subplots(len(ARCHS), ncol, figsize=(DOUBLE * 0.62, DOUBLE * 1.15))
    axes = np.atleast_2d(axes)
    real_imgs = resize_eval(to_batch(real_idx[:n_real]))[:, 0].cpu().numpy() if n_real else []
    titles = ["real opacity"] * n_real + ["synthetic: CAM", "synthetic: Δ-CAM"] * len(syn_imgs)
    for r_, a in enumerate(ARCHS):
        C_ = CAM[(d0, a, s0)]
        for c_ in range(ncol):
            ax = axes[r_, c_]; ax.axis("off")
            if c_ < n_real:
                ax.imshow(real_imgs[c_], cmap="gray"); cam = C_["real_R_examples"][c_].astype(np.float32)
                for x_, y_, w_, h_ in _box_list224(real_idx[c_]):
                    ax.add_patch(plt.Rectangle((x_, y_), w_, h_, fill=False, ec="white", lw=0.7))
            else:
                k = (c_ - n_real) // 2; dif = (c_ - n_real) % 2 == 1
                ax.imshow(syn_imgs[k], cmap="gray")
                cam = C_["syn_R_dexamples" if dif else "syn_R_examples"][k].astype(np.float32)
                ax.add_patch(plt.Circle((syn_rows.cx.iloc[k], syn_rows.cy.iloc[k]), syn_rows.d_px.iloc[k] / 2, fill=False,
                                        ec="white", lw=0.7))
            ax.imshow(cam / (cam.max() + 1e-8), cmap="inferno", alpha=0.45, vmin=0, vmax=1)
            if not cam.max() > 0:
                ax.text(0.5, 0.04, "CAM ≡ 0", transform=ax.transAxes, ha="center", va="bottom", fontsize=5, color="white")
            if c_ == 0:
                ax.text(-0.08, 0.5, ARCH_LABEL[a], transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=6)
            if r_ == 0:
                ax.set_title(titles[c_], fontsize=6)
    fig.tight_layout()
    savefig(fig, "F17_gradcam_gallery", f"Grad-CAM of {POP_LABEL[d0]}-trained models (seed {s0}) on real adult opacities "
            "(white boxes: radiologist annotation) and on a synthetic consolidation with known support (white circle), shown "
            "as the plain CAM and as the difference-CAM against the same radiograph without the lesion. The plain CAM "
            "mixes evidence from the whole radiograph; the difference-CAM isolates what the lesion adds.")

# ---- Figure 24: why Grad-CAM localisation is weak ----
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axes[0]
MK_T = [("real_R", "o", "full", "RSNA boxes, CAM"), ("syn_R", "s", "full", "synthetic, CAM"),
        ("syn_R", "D", "none", "synthetic, Δ-CAM (responders)")]
for y_, a in enumerate(ARCHS):
    for k_, d in enumerate(DIRECTIONS):
        for q_, (t, mk, fill, _) in enumerate(MK_T):
            g = CAMS[(CAMS.direction == d) & (CAMS.arch == a) & (CAMS.target == t)]
            if not len(g):
                continue
            v = g.dlift_resp_norm.mean() if q_ == 2 else g.lift_norm.mean()
            ax.plot(v, y_ + (k_ - 0.5) * 0.36 + (q_ - 1) * 0.1, mk, ms=3.4, color=POP_COLOR[d],
                    mfc=POP_COLOR[d] if fill == "full" else "white", mew=0.8)
ax.axvline(0, ls=":", c="grey", lw=0.8); ax.axvline(1, ls="--", c="k", lw=0.8)
ax.set_yticks(range(len(ARCHS))); ax.invert_yaxis()
ax.set_yticklabels([f"{ARCH_LABEL[a]} ({GRID_OF.get(a, 0)}²)" for a in ARCHS], fontsize=6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of achievable lift\n(0 = chance, 1 = resolution ceiling)")
ax.set_title("a  Against chance and ceiling", fontsize=7.5, loc="left")

ax = axes[1]; NQ = 5
for d in DIRECTIONS:
    for pop, ls in zip([p for p in ("K", "R") if p in BG_POPS], ("--", "-")):
        Y = []
        for (d_, a, s) in GRID:
            if d_ != d:
                continue
            c = CAM[(d_, a, s)]
            if f"syn_{pop}_dS" not in c:
                continue
            dS, dl = c[f"syn_{pop}_dS"], c[f"syn_{pop}_dlift"]
            q = np.minimum((stats.rankdata(dS) - 1) * NQ // len(dS), NQ - 1).astype(int)
            Y.append([_nm(dl[q == k]) for k in range(NQ)])
        if Y:
            Y = np.array(Y, float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m_, se_ = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(np.isfinite(Y).sum(0).clip(1))
            ax.errorbar(np.arange(1, NQ + 1), m_, yerr=1.96 * se_, color=POP_COLOR[d], ls=ls, marker="o", ms=3, lw=1.1,
                        capsize=1.5)
ax.axhline(1, ls=":", c="grey", lw=0.8)
ax.set_xticks(range(1, NQ + 1)); ax.set_xlabel("Lesion-induced score change ΔS\n(quintile within model)")
ax.set_ylabel("Difference-CAM lift"); ax.set_title("b  Δ-CAM vs model response", fontsize=7.5, loc="left")

ax = axes[2]; rho_all = []
for d in DIRECTIONS:
    Y = []
    for (d_, a, s) in GRID:
        if d_ != d:
            continue
        lift_, drop_, rho_ = cam_causal(d_, a, s, "R")
        if lift_ is None:
            continue
        rho_all.append(rho_); m = np.isfinite(lift_) & np.isfinite(drop_)
        if m.sum() < NQ:
            continue
        q = np.minimum((stats.rankdata(lift_[m]) - 1) * NQ // m.sum(), NQ - 1).astype(int)
        Y.append([float(np.mean(drop_[m][q == k])) for k in range(NQ)])
    if Y:
        Y = np.array(Y, float)
        ax.errorbar(np.arange(1, NQ + 1), Y.mean(0), yerr=1.96 * Y.std(0) / math.sqrt(len(Y)), color=POP_COLOR[d],
                    marker="o", ms=3, lw=1.1, capsize=1.5)
ax.axhline(0, ls=":", c="grey", lw=0.8)
ax.set_xticks(range(1, NQ + 1)); ax.set_xlabel("CAM energy lift on the RSNA box\n(quintile within model)")
ax.set_ylabel("Removal score drop\n(logit, beyond sham)")
rr = np.asarray(rho_all, float)
ax.set_title(f"c  Causal check (median ρ = {np.nanmedian(rr):.2f})" if np.isfinite(rr).any() else "c  Causal check",
             fontsize=7.5, loc="left")
fig.tight_layout()
legend_below(fig, handles=[Patch(color=POP_COLOR[d]) for d in DIRECTIONS]
             + [plt.Line2D([], [], ls="", marker=mk, ms=4, color="0.35", mfc="0.35" if f == "full" else "white")
                for _, mk, f, _ in MK_T]
             + [plt.Line2D([], [], ls="-", c="0.35"), plt.Line2D([], [], ls="--", c="0.35")],
             labels=[f"{POP_LABEL[d]}-trained" for d in DIRECTIONS] + [m[3] for m in MK_T]
             + ["adult backgrounds", "pediatric backgrounds"], ncol=4)
savefig(fig, "F24_gradcam_why_weak", "Why Grad-CAM localisation of pneumonia is weak, and when it is not. (a) Localisation "
        "as a share of what is achievable: 0 is chance and 1 is the resolution ceiling of the architecture's CAM grid "
        "(grid in the label), for real RSNA boxes, synthetic lesions with exact support, and the difference-CAM on the "
        "synthetic lesions for the upper tercile of lesion-induced score change (mean over seeds). (b) Difference-CAM lift "
        "against the lesion-induced score change (quintiles within each model; mean ± 95% CI over models): attribution "
        "concentrates on the lesion only when the model's score actually responds to it. (c) Removal score drop of real "
        "opacities against the CAM energy lift on the same images: where the CAM points to the box, deleting the boxed "
        "opacity lowers the score more, so the CAM is weak but not arbitrary.")

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), sharey=False)
all_pts = []
msize = lambda m: 10 + 3 * m
for ax, (ycol, ylab) in zip(axes, (("ext", "Mean external AUC"), ("psi", "PSI on target-population normals"))):
    pts = []
    for a in ARCHS:
        yv = np.mean([np.mean(met(d, a, "external", "auc")) for d in DIRECTIONS]) if ycol == "ext" else V[V.arch == a].psi_target.mean()
        xv = EFF.loc[a, "cpu_ms_median"]; pts.append((xv, yv, a))
        ax.scatter(xv, yv, s=msize(EFF.loc[a, "params_m"]), color=ARCH_COLOR[a], alpha=0.85, edgecolor="k", lw=0.4,
                   zorder=4 - EFF.loc[a, "params_m"] / 100)               # smaller models drawn on top
    pts.sort(); front, best = [], -np.inf
    for xv, yv, a in pts:
        if yv > best:
            front.append((xv, yv)); best = yv
    ax.plot(*zip(*front), ls="--", c="grey", lw=0.8, zorder=2)
    ax.set_xscale("log"); plain_log(ax, "x"); ax.margins(x=0.18, y=0.22)
    ax.set_xlabel("CPU latency per image (ms, 2 threads, log scale)"); ax.set_ylabel(ylab)
    all_pts.append(pts)
fig.tight_layout()
for ax, pts in zip(axes, all_pts):
    label_points(ax, [p[0] for p in pts], [p[1] for p in pts], [ARCH_LABEL[p[2]] for p in pts],
                 sizes=[msize(EFF.loc[p[2], "params_m"]) for p in pts])
legend_below(fig, handles=[plt.Line2D([], [], ls="", marker="o", ms=math.sqrt(msize(m)), mfc="0.75", mec="k", mew=0.4)
                           for m in (5, 25, 50)]
             + [plt.Line2D([], [], ls="--", c="grey", lw=0.8)],
             labels=["5 M parameters", "25 M", "50 M", "Pareto front"], ncol=4)
savefig(fig, "F18_efficiency_frontier", "Efficiency–robustness frontier. Left: mean external (cross-population) AUC over both "
        "training directions; right: psychophysical sensitivity on target-population normals. Marker area ∝ parameters; "
        "dashed line: Pareto front (lower latency, higher value).")

# %%
#@title 29b · Human reference: published radiologist contrast–detail data and the channelized Hotelling observer (Table 21, Figure 25)
# No reader study was run. Instead, the networks' contrast–detail (C–D) curves are placed next to (i) published human
# C–D measurements in chest radiographs, (ii) a standard anthropomorphic model observer (CHO, cell 19c) run on the very
# same stimuli, and (iii) anatomical-noise theory from the measured lung-field spectrum. Human lesion sizes (mm) are put
# on the hemithorax scale with an assumed adult hemithorax width; this conversion only affects panel c of Figure 25.
HEMI_MM = 130.0          # assumed adult hemithorax width on a PA radiograph (mm); 1 mm ≈ 0.008 hemithorax widths
HUMAN_CD = pd.DataFrame([
    dict(observer="Radiologists, hilar region", source="Ogden et al. 2005, Proc SPIE 5749:263", trans_mm=2.5,
         slope_below=-0.26, slope_above=0.34, background="chest radiographs (4AFC, simulated masses 1–10 mm)", checked=True),
    dict(observer="Radiologists, lung apex", source="Ogden et al. 2005, Proc SPIE 5749:263", trans_mm=3.5,
         slope_below=-0.54, slope_above=0.23, background="chest radiographs (4AFC, simulated masses 1–10 mm)", checked=True),
    dict(observer="Radiologists, sub-diaphragmatic", source="Ogden et al. 2005, Proc SPIE 5749:263", trans_mm=5.5,
         slope_below=-0.53, slope_above=0.40, background="chest radiographs (4AFC, simulated masses 1–10 mm)", checked=True),
    dict(observer="Human observers, mammograms", source="Burgess, Jacobson & Judy 2001, Med Phys 28:419", trans_mm=np.nan,
         slope_below=np.nan, slope_above=0.30, background="mammographic backgrounds (2AFC, lesions > 1 mm)", checked=False),
])
HUMAN_CD["trans_hw"] = HUMAN_CD.trans_mm / HEMI_MM
HUMAN_RANGE = (float(HUMAN_CD[HUMAN_CD.checked].slope_above.min()), float(HUMAN_CD[HUMAN_CD.checked].slope_above.max()))

def _iqr_txt(v, k=2):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return "–"
    return f"{np.median(v):.{k}f} [{np.percentile(v, 25):.{k}f}, {np.percentile(v, 75):.{k}f}]" if len(v) > 1 else f"{v[0]:.{k}f}"

MODEL_CD = []
for d in DIRECTIONS:
    for pop in BG_POPS:
        for a in ARCHS:
            E = PSY_ENS[(d, a, pop)]
            ok = E["fit"][jc] is not None
            k_opt = int(np.argmin(E["cd"][jc])) if ok else -1
            MODEL_CD.append(dict(direction=d, bg=pop, arch=a, est=ok, opt=E["opt"][jc] if ok else np.nan, k_opt=k_opt,
                                 slope_below=E["slope_below"][jc], slope_above=E["slope_above"][jc],
                                 sa_lo=E["sl_lo"][jc, 1], sa_hi=E["sl_hi"][jc, 1]))
MODEL_CD = pd.DataFrame(MODEL_CD)
MODEL_CD["in_human_range"] = MODEL_CD.slope_above.between(*HUMAN_RANGE)        # point estimate inside the human range
MODEL_CD["ci_overlaps_human"] = (MODEL_CD.sa_hi >= HUMAN_RANGE[0]) & (MODEL_CD.sa_lo <= HUMAN_RANGE[1])
MODEL_CD.to_csv(os.path.join(P["tables"], "S_model_cd_shape.csv"), index=False)

rows = []
for r in HUMAN_CD.itertuples():
    rows.append({"Observer": r.observer + ("" if r.checked else " †"), "Stimuli": r.background,
                 "Most detectable size (hemithorax widths)": "–" if not np.isfinite(r.trans_hw) else f"≈ {r.trans_hw:.3f} ({r.trans_mm:g} mm)",
                 "C–D slope, smaller lesions": "–" if not np.isfinite(r.slope_below) else f"{r.slope_below:.2f}",
                 "C–D slope, larger lesions": f"{r.slope_above:.2f}", "Source": r.source})
rows.append({"Observer": "Radiologists, chest nodules †", "Stimuli": "chest radiographs vs quantum noise alone",
             "Most detectable size (hemithorax widths)": "–", "C–D slope, smaller lesions": "–",
             "C–D slope, larger lesions": "anatomical background raises the threshold ≈ 20× over quantum noise",
             "Source": "Samei, Flynn & Eyler 1999, Radiology 213:727"})
for pop in BG_POPS:
    rows.append({"Observer": f"Anatomical-noise theory, {POP_SHORT[pop]} lungs", "Stimuli": f"measured β = {BETA[pop]:.2f}",
                 "Most detectable size (hemithorax widths)": "–", "C–D slope, smaller lesions": "−1 (signal-energy limit)",
                 "C–D slope, larger lesions": f"{(BETA[pop] - 2) / 2:.2f}", "Source": "(β − 2)/2, Burgess et al. 2001"})
for pop in BG_POPS:
    sh = CHO_SHAPE[pop]
    rows.append({"Observer": f"Channelized Hotelling observer, {POP_SHORT[pop]} backgrounds", "Stimuli": "this study (identical stimuli)",
                 "Most detectable size (hemithorax widths)": "n.e." if not np.isfinite(sh[0]) else
                 (f"≤ {sh[0]:g}" if sh[1] == 0 else f"{sh[0]:g}"),
                 "C–D slope, smaller lesions": "–" if not np.isfinite(sh[2]) else f"{sh[2]:.2f}",
                 "C–D slope, larger lesions": "–" if not np.isfinite(sh[3]) else f"{sh[3]:.2f}", "Source": "cell 19c"})
for d in DIRECTIONS:
    for pop in BG_POPS:
        g = MODEL_CD[(MODEL_CD.direction == d) & (MODEL_CD.bg == pop)]; ge = g[g.est]
        rows.append({"Observer": f"Networks, {POP_LABEL[d]}-trained ({len(ge)}/{len(g)} estimable)",
                     "Stimuli": f"this study, {BG_NAME[pop][0].lower() + BG_NAME[pop][1:]}",
                     "Most detectable size (hemithorax widths)": _iqr_txt(ge.opt),
                     "C–D slope, smaller lesions": _iqr_txt(ge.slope_below), "C–D slope, larger lesions": _iqr_txt(ge.slope_above)
                     + (f"; {int(ge.in_human_range.sum())}/{ge.slope_above.notna().sum()} in the human range"
                        if ge.slope_above.notna().any() else ""),
                     "Source": "Table 12, S12c"})
_cho_opt = ", ".join(f"{POP_SHORT[p]} {'≤ ' if CHO_SHAPE[p][1] == 0 else ''}{CHO_SHAPE[p][0]:g}" for p in BG_POPS
                     if np.isfinite(CHO_SHAPE[p][0]))
save_table(pd.DataFrame(rows), "T21_human_reference", "Human reference for the contrast–detail behaviour of the networks, "
           "in place of a reader study. Published human C–D data in chest radiography (simulated masses, forced choice) "
           "show a U-shaped curve: thresholds fall with size up to a few millimetres and then rise again, because the "
           "anatomical background masks larger lesions; the slope of the rising branch is "
           f"{HUMAN_RANGE[0]:.2f}–{HUMAN_RANGE[1]:.2f}. Networks: median [IQR] over the seed-ensembled architectures with "
           f"an estimable curve; 'k/n in the human range': observers whose larger-lesion slope lies within "
           f"{HUMAN_RANGE[0]:.2f}–{HUMAN_RANGE[1]:.2f} (per-observer CIs are wide, so their overlap with the human range is "
           "not used as evidence of agreement). The channelized Hotelling observer sees the identical 224-pixel stimuli and "
           f"is most sensitive at small sizes (optimum {_cho_opt} hemithorax widths), so the networks' large optimum is not "
           f"imposed by the input resolution. Human sizes on the hemithorax scale assume a {HEMI_MM:g} mm adult "
           "hemithorax; the human data concern simulated masses, not opacities, so they constrain the shape of the curve, "
           "not its absolute level. †: values taken from the published abstract (full text not available to the authors at "
           "the time of writing); verify before citing numerically. Kermany-trained networks are largely not estimable "
           "because they show no measurable focal sensitivity (Table 12).")

# ---- Figure 25 ----
_SA = [(d, p, float(MODEL_CD[(MODEL_CD.direction == d) & (MODEL_CD.bg == p) & MODEL_CD.est].slope_above.median()))
       for d in DIRECTIONS for p in BG_POPS]
_SA = [t for t in _SA if np.isfinite(t[2])]
_n_in = sum(HUMAN_RANGE[0] <= t[2] <= HUMAN_RANGE[1] for t in _SA)
F25_SLOPE_TXT = ("" if not _SA else
                 " Above the optimum, the median larger-lesion slope of the networks is " + "; ".join(
                     f"{v:.2f} for {POP_LABEL[d].split()[0]}-trained networks on {POP_SHORT[p]} backgrounds" for d, p, v in _SA)
                 + f" (human range {HUMAN_RANGE[0]:.2f}–{HUMAN_RANGE[1]:.2f}): "
                 + ("human-like masking of larger lesions in every combination." if _n_in == len(_SA) else
                    "human-like masking of larger lesions in none of the combinations." if _n_in == 0 else
                    f"human-like masking of larger lesions in {_n_in} of {len(_SA)} combinations only, so it is not a "
                    "general property of the networks."))
ENTRIES = []         # (label, group, slope_below, slope_above, opt, marker, colour, filled, points_below, points_above, points_opt)
for r in HUMAN_CD.itertuples():
    ENTRIES.append((f"{r.observer}{'' if r.checked else ' †'}", "Published human data", r.slope_below, r.slope_above,
                    r.trans_hw, "*", "k", True, None, None, None))
for pop in BG_POPS:
    th = (BETA[pop] - 2) / 2
    ENTRIES.append((f"Theory, {POP_SHORT[pop]} β", "Anatomical-noise theory", -1.0, th, np.nan, "|", "0.35", True, None, None, None))
for pop in BG_POPS:
    sh = CHO_SHAPE[pop]
    ENTRIES.append((f"CHO, {POP_SHORT[pop]} bg", "Hotelling observer (this study)", sh[2], sh[3], sh[0], "P", "0.2",
                    sh[1] != 0, None, None, None))
for d in DIRECTIONS:
    for pop in BG_POPS:
        g = MODEL_CD[(MODEL_CD.direction == d) & (MODEL_CD.bg == pop) & MODEL_CD.est]
        med = lambda v: float(np.nanmedian(v)) if np.isfinite(np.asarray(v, float)).any() else np.nan
        ENTRIES.append((f"{POP_LABEL[d].split()[0]}-trained, {POP_SHORT[pop]} bg", "Networks (this study)",
                        med(g.slope_below), med(g.slope_above), med(g.opt), "o", POP_COLOR[d], True,
                        g.slope_below.values, g.slope_above.values, g.opt.values))
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.28 * len(ENTRIES) + 1.0), sharey=True)
ys = np.arange(len(ENTRIES))
for ax, k_, xl in zip(axes, (2, 3, 4), ("C–D slope, smaller lesions", "C–D slope, larger lesions",
                                        "Most detectable size\n(hemithorax widths, log)")):
    for y_, e in zip(ys, ENTRIES):
        v, pts = e[k_], e[k_ + 6]
        if pts is not None and np.isfinite(np.asarray(pts, float)).any():
            pv = np.asarray(pts, float); pv = pv[np.isfinite(pv)]
            ax.scatter(pv, np.full(len(pv), y_) + np.random.default_rng(y_).uniform(-0.18, 0.18, len(pv)), s=6,
                       color=e[6], alpha=0.35, lw=0)
            if len(pv) > 1:
                ax.plot(np.percentile(pv, [25, 75]), [y_, y_], color=e[6], lw=2.2, alpha=0.6, solid_capstyle="butt")
        if np.isfinite(v):
            ax.plot(v, y_, e[5], ms=6 if e[5] in "*|" else 4.5, color=e[6], mfc=e[6] if e[7] else "white",
                    mew=1.2 if e[5] == "|" else 0.8, zorder=4)
    if k_ == 3:
        ax.axvspan(*HUMAN_RANGE, color="k", alpha=0.08, lw=0)
    if k_ == 4:
        ax.set_xscale("log"); ax.axvspan(FOCAL_SZ.min(), FOCAL_SZ.max(), color=PALETTE[3], alpha=0.12, lw=0)
        ax.set_xlim(0.012, 1.2); plain_log(ax, "x", ticks=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    else:
        ax.axvline(0, ls=":", c="grey", lw=0.7)
    ax.set_xlabel(xl, fontsize=7); ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys); axes[0].set_yticklabels([e[0] for e in ENTRIES], fontsize=6); axes[0].invert_yaxis()
grp_prev = None
for y_, e in zip(ys, ENTRIES):
    if e[1] != grp_prev and y_ > 0:
        for ax in axes:
            ax.axhline(y_ - 0.5, color="0.75", lw=0.6)
    grp_prev = e[1]
axes[0].set_title("a  Smaller lesions", fontsize=7.5, loc="left"); axes[1].set_title("b  Larger lesions", fontsize=7.5, loc="left")
axes[2].set_title("c  Most detectable size", fontsize=7.5, loc="left")
fig.tight_layout()
legend_below(fig, handles=[plt.Line2D([], [], ls="", marker="*", color="k", ms=6),
                           plt.Line2D([], [], ls="", marker="|", color="0.35", ms=6, mew=1.2),
                           plt.Line2D([], [], ls="", marker="P", color="0.2", ms=4.5)]
             + [plt.Line2D([], [], ls="", marker="o", color=POP_COLOR[d], ms=4.5) for d in DIRECTIONS]
             + [Patch(color="k", alpha=0.08), Patch(color=PALETTE[3], alpha=0.12)],
             labels=["published human data", "anatomical-noise theory", "channelized Hotelling observer"]
             + [f"networks, {POP_LABEL[d]}-trained (median, IQR, architectures)" for d in DIRECTIONS]
             + ["human range, larger lesions", "focal sizes tested here"], ncol=3)
savefig(fig, "F25_human_reference", "Networks against human and model-observer contrast–detail behaviour. (a, b) Log–log "
        "slopes of the C–D curve below and above the most detectable size: published radiologist data in chest "
        "radiographs (stars; Ogden et al. 2005), human observers in mammographic backgrounds (Burgess et al. 2001, †), "
        "anatomical-noise theory from the measured lung-field β (bars; −1 below, (β−2)/2 above), the channelized Hotelling "
        "observer on the identical stimuli (crosses) and the networks (dots: seed-ensembled architectures; large marker: "
        "median; thick line: IQR). Shaded in b: range of the human chest data. (c) Most detectable focal size on the "
        f"hemithorax scale (human sizes converted with an assumed {HEMI_MM:g} mm adult hemithorax); shaded: focal sizes "
        "tested here; open markers: optimum at the smallest tested size (true optimum may be smaller). Humans reach their "
        "best detectability for lesions of a few millimetres and the Hotelling observer, which sees the same 224-pixel "
        "images, at small sizes too, whereas the networks do so only for lesions a large fraction of the hemithorax wide."
        + F25_SLOPE_TXT)
print("Large-lesion slope, humans (chest):", HUMAN_RANGE, "| networks (median by training population):",
      {d: round(float(MODEL_CD[(MODEL_CD.direction == d) & MODEL_CD.est].slope_above.median()), 2) for d in DIRECTIONS})
