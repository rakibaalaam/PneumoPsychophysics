"""Final-revision experiments that need the image cache and the trained models (CPU is enough).

Usage (from the folder that holds _PneumoPsychophysics_JCCE_drive):
    python part14_final_models.py <notebook_as_script.py> <out_dir>

<notebook_as_script.py> is the notebook exported as one script (cells in order). Cells 1-17 and the definitions of
cell 17b are executed (every expensive step is read from the Drive caches), then:
  1. Search (scanning) channelized Hotelling observer: the location-known template of cell 19c is applied at every
     position of the lung field and the maximum response is the decision variable, on the identical stimuli.
  2. Texture-preserving real opacities: cell 17b's extraction repeated with the excess map smoothed at sigma = 1.5 px
     instead of 6 px (sigma = 6 is recomputed as a check against the released lesion table), transplanted at the
     measured density into the same backgrounds next to synthetic twins rebuilt for the new maps, and scored by all
     48 models.
  3. Age and site: AUC of seed ensembles on Kermany test, RSNA pediatric and RSNA adult images, with bootstrap
     intervals for the differences.
  4. Cohort counts (images, positives, patients) for every cohort used.
"""
import os, sys, time, json, math
RUNNER, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
src = open(RUNNER, encoding="utf-8").read().split("\n")

def line_of(prefix):
    return next(i for i, l in enumerate(src) if l.startswith(prefix))

G = {"__name__": "__nb__"}
t0 = time.time()
end17b_defs = line_of("RM, INP, LES_MAPS, SHAM_MAPS, rows = {}, {}, [], [], []")
exec(compile("\n".join(src[:end17b_defs]), "notebook_cells_1_17b", "exec"), G)
c0, c1 = line_of("CHO_FREQ = "), line_of('with Timer("Channelized Hotelling observer")')
exec(compile("\n".join(src[c0:c1]), "notebook_cell_19c_defs", "exec"), G)       # Gabor channels and Hotelling helpers
print(f"[harness] cells 1-17, 17b and 19c definitions executed in {time.time() - t0:.0f} s", flush=True)

np, pd, torch, ndimage, F = G["np"], G["pd"], G["torch"], G["ndimage"], G["F"]
from scipy import stats
from scipy.optimize import least_squares
IMG, BG, DESIGN, render = G["IMG"], G["BG"], G["DESIGN"], G["render"]
PSY_SIZES, PSY_CONTRASTS, PSY_MORPHS = G["PSY_SIZES"], G["PSY_CONTRASTS"], G["PSY_MORPHS"]
fast_auc, GLOBAL_SEED = G["fast_auc"], G["GLOBAL_SEED"]
LOG = []
def log(s):
    print(s, flush=True); LOG.append(s)

# ============================================================== 4. cohort counts
meta, EIDX = G["meta"], G["EIDX"]
rows = []
for c, idx in EIDX.items():
    d = meta.loc[idx]
    rows.append(dict(cohort=c, images=len(d), positives=int((d.label == 1).sum()), negatives=int((d.label == 0).sum()),
                     patients=int(d.pid.nunique()), age_min=float(d.age.min()) if d.age.notna().any() else np.nan,
                     age_max=float(d.age.max()) if d.age.notna().any() else np.nan))
for c in ("K_train", "R_train"):
    if c in G.get("COH", {}):
        d = meta.loc[np.asarray(G["COH"][c], int)]
        rows.append(dict(cohort=c, images=len(d), positives=int((d.label == 1).sum()), negatives=int((d.label == 0).sum()),
                         patients=int(d.pid.nunique())))
CNT = pd.DataFrame(rows); CNT.to_csv(os.path.join(OUT, "M4_cohort_counts.csv"), index=False)
log(CNT.to_string(index=False))
if "V" in BG:
    ov = np.intersect1d(BG["V"]["idx"], EIDX["V_test"])
    log(f"VinDr PSI backgrounds: {len(BG['V']['idx'])}; also in the VinDr evaluation cohort: {len(ov)} "
        f"(excluded from the AUC used for RQ2, which therefore uses {len(EIDX['V_test']) - len(ov)} images)")

# ============================================================== 3. age and site
PRED, YC = G["PRED"], G["YC"]
rng = np.random.default_rng(20261212)
rows = []
for d in ("K", "R"):
    for a in G["ARCHS"]:
        ens = {c: np.mean([PRED[(d, a, s)][c] for s in G["CFG"]["SEEDS"]], 0) for c in ("K_test", "R_ped", "R_test")}
        auc = {c: fast_auc(YC[c], ens[c]) for c in ens}
        boots = {c: [] for c in ens}
        for _ in range(2000):
            for c in ens:
                y, s_ = YC[c], ens[c]
                pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]      # stratified image bootstrap
                boots[c].append(fast_auc(y[i], s_[i]))
        b = {c: np.array(v) for c, v in boots.items()}
        ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
        rows.append(dict(training=d, arch=G["ARCH_SPECS"][a]["label"], auc_kermany_test=auc["K_test"],
                         auc_rsna_ped=auc["R_ped"], auc_rsna_adult=auc["R_test"],
                         diff_ped_minus_adult=auc["R_ped"] - auc["R_test"], diff_ped_minus_adult_ci=ci(b["R_ped"] - b["R_test"]),
                         diff_kermany_minus_rsna_ped=auc["K_test"] - auc["R_ped"],
                         diff_kermany_minus_rsna_ped_ci=ci(b["K_test"] - b["R_ped"])))
AGE = pd.DataFrame(rows); AGE.to_csv(os.path.join(OUT, "M3_age_site.csv"), index=False)
for d, g in AGE.groupby("training"):
    log(f"[{d}-trained] RSNA children minus RSNA adults: {g.diff_ped_minus_adult.min():+.3f} to {g.diff_ped_minus_adult.max():+.3f}; "
        f"CIs exclude 0 in {sum(hi < 0 or lo > 0 for lo, hi in g.diff_ped_minus_adult_ci)}/8; "
        f"Kermany children minus RSNA children: {g.diff_kermany_minus_rsna_ped.min():+.3f} to {g.diff_kermany_minus_rsna_ped.max():+.3f}")

# ============================================================== 1. search CHO
CHO_U, _hotelling_pc, _patches = G["CHO_U"], G["_hotelling_pc"], G["_patches"]
PS = G["CHO_PATCH"]
U = CHO_U.cpu().numpy().astype(np.float64)              # (PS*PS, 40)

def _fft_resp(imgs, tmpl):
    """Template response with the template centred on every pixel (reflect padding as in cell 19c)."""
    pad = PS // 2
    X = F.pad(imgs.unsqueeze(1).double(), (pad, pad, pad, pad), mode="reflect")[:, 0]
    H_, W_ = X.shape[-2:]
    Ft = torch.fft.rfft2(torch.flip(torch.as_tensor(tmpl, dtype=torch.float64), (0, 1)), s=(H_, W_))
    R = torch.fft.irfft2(torch.fft.rfft2(X) * Ft, s=(H_, W_))            # full linear correlation (circular wrap
    return R[:, PS - 1:PS - 1 + IMG, PS - 1:PS - 1 + IMG]                  # only touches the discarded border)

def search_cho(pop):
    D, BGd = DESIGN[pop], BG[pop]; cd = D[(D.exp == "cd") & D.valid]; nb = len(BGd["idx"])
    allowed = np.stack([inf["lung_open"] for inf in BGd["info"]])         # where a lesion centre can be
    PCk = np.full((len(PSY_SIZES), len(PSY_CONTRASTS), len(PSY_MORPHS)), np.nan); PCs = PCk.copy()
    r_ = np.random.default_rng(GLOBAL_SEED)
    for (sz, c, m), g in cd.groupby(["size", "contrast", "morph"]):
        g = g.sort_values("bg")
        stim = torch.cat([render(g.iloc[c0:c0 + 128], BGd)[0][:, 0] for c0 in range(0, len(g), 128)]).cpu()
        other_bg = (g.bg.values + nb // 2) % nb
        other = BGd["img"][torch.as_tensor(other_bg)].cpu()
        vs = (_patches(stim, g.cx.values, g.cy.values) @ CHO_U.cpu()).numpy().astype(np.float64)
        vn = (_patches(other, g.cx.values, g.cy.values) @ CHO_U.cpu()).numpy().astype(np.float64)
        i_ = PSY_SIZES.index(min(PSY_SIZES, key=lambda v: abs(v - sz))); k_ = PSY_CONTRASTS.index(min(PSY_CONTRASTS, key=lambda v: abs(v - c)))
        j_ = PSY_MORPHS.index(m)
        PCk[i_, k_, j_] = _hotelling_pc(vs, vn, r_)                       # location-known (reproduces cell 19c)
        n = len(g); perm = np.random.default_rng(GLOBAL_SEED + 7).permutation(n); folds = [perm[: n // 2], perm[n // 2:]]
        pcs = []
        for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
            S = 0.5 * (np.cov(vs[tr].T) + np.cov(vn[tr].T)); S += 1e-6 * np.trace(S) / len(S) * np.eye(len(S))
            w = np.linalg.solve(S, vs[tr].mean(0) - vn[tr].mean(0))
            tmpl = (U @ w).reshape(PS, PS)
            rs = _fft_resp(stim[te], tmpl).numpy(); rn = _fft_resp(other[te], tmpl).numpy()
            ms = np.array([rs[q][allowed[b]].max() for q, b in enumerate(g.bg.values[te])])
            mn = np.array([rn[q][allowed[b]].max() for q, b in enumerate(other_bg[te])])
            pcs.append(fast_auc(np.r_[np.ones(len(ms)), np.zeros(len(mn))], np.r_[ms, mn]))
        PCs[i_, k_, j_] = float(np.mean(pcs))
    return PCk, PCs

# separable fit identical to cell 26 (dprime_fit / cd_curve / branch_slopes)
FOCAL = np.array([s < 1.0 for s in PSY_SIZES]); FOCAL_SZ = np.array(PSY_SIZES)[FOCAL]; LNC = np.log(PSY_CONTRASTS)
LIMIT = {"K": 0.455, "R": 0.521, "V": 0.627}
def dprime_fit(PCm, pop):
    phys = np.array(PSY_CONTRASTS) <= LIMIT[pop]
    m = np.isfinite(PCm[FOCAL]) & phys[None, :]; si, ci = np.nonzero(m)
    if len(set(si)) < 2 or len(set(ci)) < 2:
        return None
    y, lc_, nS = PCm[FOCAL][m], LNC[ci], int(FOCAL.sum())
    lo, hi = np.r_[np.full(nS, -15.0), 0.0], np.r_[np.full(nS, 15.0), 8.0]
    f = lambda p: stats.norm.cdf(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)) / math.sqrt(2)) - y
    p = least_squares(f, np.r_[np.zeros(nS), 1.0], bounds=(lo, hi)).x
    dmax = float(np.exp(np.clip(p[si] + p[-1] * lc_, -20, 5)).max())
    return p if (p[-1] >= 0.1 and dmax >= 0.25) else None
def cd_shape(p):
    if p is None:
        return np.nan, np.nan, np.nan
    lt = (math.log(0.5) - p[:-1]) / p[-1]; k = int(np.argmin(lt)); ls_ = np.log(FOCAL_SZ); n = len(ls_)
    below = np.polyfit(ls_[:k + 1], lt[:k + 1], 1)[0] if k >= 1 else np.nan
    above = np.polyfit(ls_[k:], lt[k:], 1)[0] if n - k >= 2 else np.nan
    return float(FOCAL_SZ[k]), float(below), float(above)

rows = []
t1 = time.time()
for pop in [p for p in ("K", "R", "V") if p in BG]:
    PCk, PCs = search_cho(pop)
    np.savez_compressed(os.path.join(OUT, f"M1_cho_{pop}.npz"), PC_known=PCk, PC_search=PCs)
    rel = None
    fp_rel = [f for f in os.listdir(G["P"]["psy"]) if f.startswith(f"cho_{pop}_")]
    if fp_rel:
        rel = np.load(os.path.join(G["P"]["psy"], fp_rel[0]))["PC"]
    for name, PC in (("location-known", PCk), ("search", PCs)):
        for j, m in enumerate(PSY_MORPHS):
            opt, below, above = cd_shape(dprime_fit(PC[:, :, j], pop))
            phys = np.array(PSY_CONTRASTS) <= LIMIT[pop]
            rows.append(dict(background=pop, observer=name, morph=m, best_size=opt, slope_below=below, slope_above=above,
                             psi=float(np.nanmean(2 * (PC[:, phys, j] - 0.5))),
                             pc_by_size_at_c027=";".join(f"{v:.3f}" for v in PC[:, PSY_CONTRASTS.index(0.27), j])))
    if rel is not None:
        log(f"Location-known CHO recomputed vs released ({pop}): max |diff PC| = {np.nanmax(np.abs(rel - PCk)):.3f}")
CHO = pd.DataFrame(rows); CHO.to_csv(os.path.join(OUT, "M1_search_cho.csv"), index=False)
log(f"[search CHO] {time.time() - t1:.0f} s\n" + CHO.to_string(index=False))

# ============================================================== 2. texture-preserving real opacities
REAL_SRC, REAL_POS, REAL_NEG = G["REAL_SRC"], G["REAL_POS"], G["REAL_NEG"]
_img224, _anat224, _box_mask, _box_list224, _bbox = G["_img224"], G["_anat224"], G["_box_mask"], G["_box_list224"], G["_bbox"]
excess_map, map_boxes, _crop_to, _nanmed = G["excess_map"], G["map_boxes"], G["_crop_to"], G["_nanmed"]
_side_and_pos, _place, F_FILL, REAL_N_REF = G["_side_and_pos"], G["_place"], G["F_FILL"], G["REAL_N_REF"]

def _ref_at_s(imk, ank, box224, anP, h, w, sig):
    cb = _box_mask(map_boxes([box224], anP, ank)) & ank["body"]
    if cb.sum() < 30:
        return np.nan, None
    Ak, rk = excess_map(imk, cb, ank, sig=sig)
    if rk.sum() < 20:
        return np.nan, None
    return float(Ak[rk].mean()), _crop_to(Ak, rk, cb, h, w)

SIGS = (6.0, 1.5)
MAPS = {s: ([], []) for s in SIGS}; rows = []
t2 = time.time()
for S_ in REAL_SRC:
    P_, N_ = REAL_POS[S_], REAL_NEG[S_]
    imP, imN = _img224(P_), _img224(N_)
    anN = [_anat224(i_, imN[k]) for k, i_ in enumerate(N_)]; nN = len(N_)
    for j, ip in enumerate(P_):
        anP = _anat224(ip, imP[j]); boxm = _box_mask(_box_list224(ip))
        refs = [(j + 1 + q) % nN for q in range(min(REAL_N_REF, max(nN - 2, 0)))]; held = (j + 1 + len(refs)) % nN
        lab, n_c = ndimage.label(boxm)
        for c_ in range(1, n_c + 1):
            comp = lab == c_
            if comp.sum() < 30:
                continue
            x0, y0, w, h = _bbox(comp)
            rec = dict(source=S_, cache_idx=int(ip), w=w, h=h, hemi=anP["hemi"])
            ok = True
            for sg in SIGS:
                A, reg = excess_map(imP[j], comp, anP, sig=sg)
                if reg.sum() < 20:
                    ok = False; break
                e_real = float(A[reg].mean()); Ac = np.where(reg, A, np.nan)[y0:y0 + h, x0:x0 + w]
                R_ = [_ref_at_s(imN[k], anN[k], (x0, y0, w, h), anP, h, w, sg) for k in refs]
                e_ref = float(np.nanmedian([r[0] for r in R_])) if any(np.isfinite(r[0]) for r in R_) else 0.0
                E_map = _nanmed([r[1] for r in R_ if r[1] is not None], (h, w))
                O_real = np.clip(np.nan_to_num(Ac - E_map, nan=0.0), 0, 0.9)
                e_h, Ah = _ref_at_s(imN[held], anN[held], (x0, y0, w, h), anP, h, w, sg) if nN > 2 else (np.nan, None)
                O_sham = np.clip(np.nan_to_num(Ah - E_map, nan=0.0), 0, 0.9) if Ah is not None else np.zeros((h, w))
                rec[f"c_eq_{sg:g}"] = (e_real - e_ref) / F_FILL; rec[f"dens_{sg:g}"] = e_real - e_ref
                rec[f"dens_null_{sg:g}"] = e_h - e_ref
                MAPS[sg][0].append(O_real.astype(np.float32)); MAPS[sg][1].append(O_sham.astype(np.float32))
            if not ok:
                continue
            side, u, v = _side_and_pos(x0 + w / 2, y0 + h / 2, anP)
            rec.update(side=side, u=u, v=v, aspect=min(w, h) / max(w, h), phi=0.0 if w >= h else math.pi / 2,
                       lesion=len(rows))
            rows.append(rec)
LES = pd.DataFrame(rows)
LES = pd.concat([g.sample(min(len(g), G["CFG"]["REAL_N"]), random_state=GLOBAL_SEED) for _, g in LES.groupby("source")]
                ).sort_values("lesion").reset_index(drop=True)
rel_les = pd.read_csv(os.path.join(G["P"]["real"], [f for f in os.listdir(G["P"]["real"]) if f.startswith("lesions_")][0]))
rel_les = rel_les.sort_values("lesion").reset_index(drop=True)
same_ids = bool((rel_les.cache_idx.values == LES.cache_idx.values).all() and (rel_les.w.values == LES.w.values).all())
log(f"[texture] extraction {time.time() - t2:.0f} s; same 600 lesions as the released table: {same_ids}; "
    f"sigma=6 c_eq vs released: max |diff| = {np.abs(rel_les.c_eq.values - LES['c_eq_6'].values).max():.2e}")
for sg in SIGS:
    for S_ in REAL_SRC:
        g = LES[LES.source == S_]
        thr = np.nanpercentile(g[f"dens_null_{sg:g}"], 95)
        log(f"  sigma={sg:g} {S_}: median c_eq {g[f'c_eq_{sg:g}'].median():.3f}, noise-floor median "
            f"{(g[f'dens_null_{sg:g}'] / F_FILL).median():.3f}, share above 95th pct of noise floor {np.mean(g[f'dens_{sg:g}'] > thr):.2f}")
LES.to_csv(os.path.join(OUT, "M2_lesions.csv"), index=False)

def _paste(crop, cx, cy, k):
    z = ndimage.zoom(crop, k, order=1) if abs(k - 1) > 1e-3 else crop
    out = np.zeros((IMG, IMG), np.float32); h, w = z.shape
    y0, x0 = int(round(cy - h / 2)), int(round(cx - w / 2))
    ya, yb, xa, xb = max(0, y0), min(IMG, y0 + h), max(0, x0), min(IMG, x0 + w)
    if yb > ya and xb > xa:
        out[ya:yb, xa:xb] = z[ya - y0:yb - y0, xa - x0:xb - x0]
    return out

REGION_ID = G["REGION_ID"]
def build_transplants(sg):
    les_maps, sham_maps = MAPS[sg]
    TPs = {}
    for pop in [p for p in ("K", "R", "V") if p in BG]:
        BGd = BG[pop]; nb = len(BGd["idx"]); allow = BGd["allow"][:, 0].cpu().numpy()
        tp = np.zeros((len(LES), IMG, IMG), np.float32); tw = np.zeros_like(tp); bsel = np.zeros(len(LES), int); twin_rows, net = [], []
        for j, r in enumerate(LES.itertuples()):
            b = j % nb; inf = BGd["info"][b]; an_t = dict(L=inf["L"], R=inf["R"], lung=inf["lung"], hemi=inf["hemi"])
            cx, cy = _place(r.side, r.u, r.v, an_t); k_s = inf["hemi"] / max(1.0, r.hemi)
            At = _paste(les_maps[r.lesion], cx, cy, k_s) * allow[b]; As = _paste(sham_maps[r.lesion], cx, cy, k_s) * allow[b]
            tp[j], tw[j], bsel[j] = At, As, b
            net.append(max(float(At.sum() - As.sum()), 0.0))
            twin_rows.append(dict(exp="real-twin", bg=b, size=np.nan, contrast=1.0, morph="consolidation", zone="lung",
                                  region_id=REGION_ID["lung"], cx=cx, cy=cy, d_px=max(r.w, r.h) * k_s, phi=r.phi,
                                  aspect=max(r.aspect, 0.2), seed=int(GLOBAL_SEED * 7 + j)))
        TR = pd.DataFrame(twin_rows)
        for c0 in range(0, len(TR), 64):
            Lsh = render(TR.iloc[c0:c0 + 64], BGd)[1].cpu().numpy()
            for q, Lq in enumerate(Lsh):
                j = c0 + q; c_tw = min(net[j] / max(float(Lq.sum()), 1e-6), 0.9)
                tw[j] = 1 - (1 - tw[j]) * (1 - c_tw * Lq)
        TPs[pop] = (tp, tw, bsel)
    return TPs

TP15 = build_transplants(1.5)
TP6 = build_transplants(6.0)
load_best, predict_tensor, run_id = G["load_best"], G["predict_tensor"], G["run_id"]

def score(model, pop, A, bsel):
    I = BG[pop]["img"]; out = []
    for c0 in range(0, len(A), 64):
        At = torch.from_numpy(A[c0:c0 + 64])
        b = torch.as_tensor(bsel[c0:c0 + 64], dtype=torch.long)
        x = (1 - (1 - I[b]) * (1 - At.clamp(max=0.95))).clamp(0, 1).unsqueeze(1)
        out.append(predict_tensor(model, x))
    return np.concatenate(out)

t3 = time.time()
for n_done, (d, a, s) in enumerate(G["GRID"]):
    fp = os.path.join(OUT, f"tex_{run_id(d, a, s)}.npz")
    if os.path.exists(fp):
        continue
    model = load_best(d, a, s); res = {}
    for pop, (tp, tw, bsel) in TP15.items():
        res[f"tp15_{pop}"] = score(model, pop, tp, bsel); res[f"tw15_{pop}"] = score(model, pop, tw, bsel)
    if n_done < 2:                                          # check: sigma = 6 rebuilt here vs the released cache
        for pop, (tp, tw, bsel) in TP6.items():
            res[f"tp6_{pop}"] = score(model, pop, tp, bsel)
    np.savez_compressed(fp, **res)
    del model
    log(f"[texture] {run_id(d, a, s)} scored ({time.time() - t3:.0f} s elapsed)")
open(os.path.join(OUT, "part14_log.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
print("done")
