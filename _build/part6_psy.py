# %% [markdown]
# ## Machine psychophysics: hybrid images and 2AFC contrast–detail analysis
# We follow the radiological observer-performance tradition (hybrid images, 2AFC, contrast–detail diagrams; Burgess et al., 2001) and treat each trained network as an *observer*.
#
# **Stimulus construction**
# - A synthetic opacity is added to a **real normal radiograph** that no model saw in training (pediatric: Kermany test; adult: RSNA test).
# - The opacity follows a Beer–Lambert transmission model: $I' = 1-(1-I)(1-c\,L)$, where $L$ is the lesion profile and $c$ the peak attenuation fraction.
# - Factors varied: size (fraction of hemithorax width), $c$, morphology (homogeneous *consolidation* or reticular *interstitial*) and location (inside the lungs, seven anatomical zones, or outside the lungs as a specificity control).
#
# **Outcome measure**
# - For each condition, the 2AFC proportion correct is $PC = P(s_{\text{lesion}} > s_{\text{clean}})$, i.e., the AUC between lesion-present and lesion-absent scores.
# - The detection threshold $c_{75}$ is the contrast that gives $PC = 0.75$.
#
# **Linking synthetic and real lesions (cells 17b, 19b; analysed in cell 27b)**
# - *Anchor.* Every radiologist-boxed opacity (RSNA, and VinDr when available) is converted to the same contrast definition, and referenced to normal radiographs at the homologous position, because normal anatomy (vessels, ribs, heart border) adds as much local density as the opacity itself. A held-out normal radiograph gives the noise floor.
# - *Transplant equivalence.* The extracted real opacity is moved into the psychophysics backgrounds and compared, model by model, with a synthetic twin (a consolidation inscribed in the same box with the same net density, on the same normal-anatomy map) and with that anatomy map alone.
# - *Density-matched removal.* The smooth excess density of the boxed opacity is digitally removed from the real radiograph, scaled so that the box is left with exactly the net density of normal anatomy at that position (sham removal on normals as control); the AUC lost shows how much of each model's real discrimination depends on the opacity's smooth density.
# - *Whole-box replacement.* Everything inside the radiologist box (density and texture) is replaced by the homologous anatomy of another normal radiograph, blended in seamlessly; normals get the identical replacement. The AUC lost bounds how much of the discrimination comes from inside the annotated box at all.
#
# **Human reference (cell 19c; analysed in cell 29b).** No reader study was run. A channelized Hotelling observer (Gabor channels, a standard anthropomorphic model) is run on the identical stimuli, and the networks' contrast–detail curves are compared with published radiologist contrast–detail data in chest radiographs and with anatomical-noise theory.

# %%
#@title 17 · Backgrounds, anatomy at network resolution, stimulus design (deterministic, saved to Drive)
YY, XX = torch.meshgrid(torch.arange(IMG, device=DEVICE, dtype=torch.float32),
                        torch.arange(IMG, device=DEVICE, dtype=torch.float32), indexing="ij")
REGION_ID = {"lung": 0, "rc": 1, "out": 2}

def masks224(i):
    L, R, H = get_masks(i)
    t = torch.from_numpy(np.stack([L, R, H]).astype(np.float32))[None]
    m = F.interpolate(t, size=IMG, mode="bilinear", align_corners=False)[0].numpy() > 0.5
    return m[0], m[1], m[2]

PSY_COH = {"K": "K_test", "R": "R_test", "V": "V_test"}
BG_POPS = ["K", "R"] + (["V"] if HAVE_V else [])          # V: third background population (reduced design)

def prepare_backgrounds(pop):
    d = meta.loc[EIDX[PSY_COH[pop]]]; d = d[(d.label == 0) & d.qc_ok]
    n_bg = CFG["PSY_N_BG_V"] if pop == "V" else CFG["PSY_N_BG"]
    bg = np.sort(d.sample(min(n_bg, len(d)), random_state=GLOBAL_SEED).index.values)
    imgs = resize_eval(to_batch(bg)).squeeze(1).float()
    info, soft = [], []
    for j, i in enumerate(bg):
        L, R, H = masks224(i)
        lung = L | R
        im = imgs[j].cpu().numpy()
        body = ndimage.binary_fill_holes(ndimage.gaussian_filter(im, 2) > 0.12)
        hemi = float(np.mean([M.any(0).sum() for M in (L, R) if M.any()])) if lung.any() else IMG / 3
        out = body & ~ndimage.binary_dilation(lung, iterations=3) & ~ndimage.binary_dilation(H, iterations=3)
        out[:8] = out[-8:] = False; out[:, :8] = out[:, -8:] = False
        r_out = max(1, int(PSY_LOC_SIZE * hemi / 2))
        out_far = ndimage.binary_erosion(out, iterations=r_out)
        lung_er = ndimage.binary_erosion(lung, iterations=3)
        Hd = ndimage.binary_dilation(H, iterations=3)
        lung_open = lung_er & ~Hd                     # lung not covered by the heart shadow
        zones = zone_masks(L, R, H)
        zones_open = {z: (m & ~Hd) if (z != "Retrocardiac" and (m & ~Hd).sum() >= 20) else m for z, m in zones.items()}
        info.append(dict(L=L, R=R, H=H, lung=lung, zones=zones, zones_open=zones_open,
                         out=out_far if out_far.any() else out, lung_er=lung_er,
                         lung_open=lung_open if lung_open.sum() >= 50 else lung_er, hemi=hemi))
        soft.append(np.stack([ndimage.gaussian_filter(lung.astype(np.float32), 1.5),
                              ndimage.gaussian_filter((lung | H).astype(np.float32), 1.5),
                              ndimage.gaussian_filter(out.astype(np.float32), 1.5)]))
    return dict(pop=pop, idx=bg, img=imgs, info=info, allow=torch.from_numpy(np.stack(soft)).to(DEVICE))

def _pick_center(rng, mask):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.nan, np.nan
    k = rng.integers(len(ys))
    return float(xs[k]), float(ys[k])

def build_design(pop, BGd):
    """Full design for K/R backgrounds; contrast–detail and diffuse conditions only for the third site (V)."""
    fp = os.path.join(P["psy"], f"design_{pop}_{PSY_V_FP if pop == 'V' else PSY_DESIGN_FP}.csv")
    if os.path.exists(fp):
        D = pd.read_csv(fp)
        if D.bg.max() + 1 == len(BGd["idx"]):
            return D
    rows, sid = [], 0
    base = GLOBAL_SEED * 1_000_003 + {"K": 0, "R": 500_000_000, "V": 250_000_000}[pop]
    for b, inf in enumerate(BGd["info"]):
        def add(exp, size, c, morph, zone, region, cand):
            nonlocal sid
            rng = np.random.default_rng(base + sid)
            cx, cy = _pick_center(rng, cand)
            rows.append(dict(sid=sid, exp=exp, bg=b, size=size, contrast=c, morph=morph, zone=zone, region_id=REGION_ID[region],
                             cx=cx, cy=cy, d_px=size * inf["hemi"], phi=float(rng.uniform(0, math.pi)),
                             aspect=float(rng.uniform(0.65, 1.0)), seed=base + sid))
            sid += 1
        for s in PSY_SIZES:
            for c in PSY_CONTRASTS:
                for m in PSY_MORPHS:
                    add("cd", s, c, m, "lung", "lung", inf["lung_open"])
        if PSY_DIFFUSE:
            for c in PSY_CONTRASTS:                   # diffuse bilateral: texture over both lungs, size irrelevant
                add("dif", 1.0, c, "diffuse", "bilateral", "lung", inf["lung_er"])
        for z in (ZONES if pop != "V" else []):
            zm = inf["zones_open"][z]; ze = ndimage.binary_erosion(zm, iterations=2)
            for c in PSY_LOC_CONTRASTS:
                for m in PSY_MORPHS:
                    add("loc", PSY_LOC_SIZE, c, m, z, "rc" if z == "Retrocardiac" else "lung", ze if ze.any() else zm)
        for c in (PSY_OUT_CONTRASTS if pop != "V" else []):
            for m in PSY_MORPHS:
                add("out", PSY_LOC_SIZE, c, m, "extra-pulmonary", "out", inf["out"])
    D = pd.DataFrame(rows); D["valid"] = D.cx.notna()
    D.to_csv(fp, index=False)
    return D

def render(rows, BGd):
    """Render hybrid images for a chunk of design rows. Returns (stimuli (K,1,224,224), lesion profile (K,224,224))."""
    K = len(rows)
    tt = lambda col: torch.as_tensor(rows[col].values.astype(np.float32), device=DEVICE).view(K, 1, 1)
    cx, cy, d, phi, asp, c = (tt(k) for k in ("cx", "cy", "d_px", "phi", "aspect", "contrast"))
    n8, tex = [], []
    for s in rows.seed.values:
        r = np.random.default_rng(int(s) + 17)
        n8.append(r.standard_normal((8, 8))); tex.append(r.standard_normal((56, 56)))
    n8 = torch.as_tensor(np.stack(n8)[:, None], dtype=torch.float32, device=DEVICE)
    tex = torch.as_tensor(np.stack(tex)[:, None], dtype=torch.float32, device=DEVICE)
    dx, dy = XX - cx, YY - cy
    cp, sp = torch.cos(phi), torch.sin(phi)
    u = (dx * cp + dy * sp) / (d / 2)
    v = (-dx * sp + dy * cp) / (asp * d / 2)
    n = F.grid_sample(n8, torch.stack([u / 2.5, v / 2.5], -1), mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    E = torch.exp(-math.log(2.0) * (u ** 2 + v ** 2)) * (1 + 0.35 * n)
    cons = torch.sigmoid((E - 0.5) / 0.08)                                     # homogeneous consolidation
    t = torch.sigmoid(2.5 * F.interpolate(tex, size=IMG, mode="bilinear", align_corners=False)[:, 0])
    inter = torch.sigmoid((E - 0.5) / 0.15) * (0.3 + 0.7 * t)                  # patchy reticular (interstitial) pattern
    is_int = torch.as_tensor((rows.morph == "interstitial").values, device=DEVICE).view(K, 1, 1)
    is_dif = torch.as_tensor((rows.morph == "diffuse").values, device=DEVICE).view(K, 1, 1)
    Lsh = torch.where(is_dif, 0.3 + 0.7 * t, torch.where(is_int, inter, cons))   # diffuse: patchy, both lungs (via mask)
    b = torch.as_tensor(rows.bg.values, device=DEVICE, dtype=torch.long)
    reg = torch.as_tensor(rows.region_id.values, device=DEVICE, dtype=torch.long)
    Lsh = Lsh * BGd["allow"][b, reg]
    I = BGd["img"][b]
    return (1 - (1 - I) * (1 - c * Lsh)).clamp(0, 1).unsqueeze(1), Lsh

BG, DESIGN = {}, {}
for pop in BG_POPS:
    BG[pop] = prepare_backgrounds(pop)
    DESIGN[pop] = build_design(pop, BG[pop])
    print(f"{POP_LABEL[pop]}: {len(BG[pop]['idx'])} backgrounds · {len(DESIGN[pop])} stimuli "
          f"({DESIGN[pop].valid.mean():.3f} valid)")

# Anchors for the contrast axis, all with the same definition as c:  c = 1 − (1 − I_target) / (1 − I_reference)
# (a) Real RSNA opacities. Primary reference = the mirror-image location in the contralateral lung (pixel-paired, both
#     points inside the body, mirrored point inside an annotation-free lung, heart excluded): the radiologist's own
#     "asymmetric opacity" comparison. Secondary = an 8-px ring around the box, which is biased towards 0 because
#     pneumonia usually extends beyond the box.
# (b) Heart-equivalent contrast of each normal background: the density of an airless (fully consolidated) lung,
#     i.e. the physical upper end of the scale.
def _cfrac(It, Ir):
    return 1 - (1 - It) / max(1e-3, 1 - Ir)

REAL_C_PATH = os.path.join(P["psy"], "real_opacity_contrast_v2.csv")
if os.path.exists(REAL_C_PATH):
    real_c = pd.read_csv(REAL_C_PATH)
else:
    rows = []
    d = meta.loc[EIDX["R_test"]]; d = d[(d.label == 1) & d.qc_ok]
    for i in d.index:
        L, R, H = get_masks(i); lung = L | R
        if not (L.any() and R.any()):
            continue
        img = IMGS[i].astype(np.float64) / 255
        Hd = ndimage.binary_dilation(H, iterations=2)
        mid = 0.5 * (np.nonzero(L)[1].mean() + np.nonzero(R)[1].mean())       # body midline between lung centroids
        hemi256 = max(1.0, float(np.mean([M.any(0).sum() for M in (L, R)])))
        bxs = json.loads(meta.loc[i, "boxes256"])
        allbox = np.zeros_like(lung)
        for bx in bxs:
            allbox[int(max(0, bx[1])):int(min(IMG_CACHE, bx[1] + bx[3])), int(max(0, bx[0])):int(min(IMG_CACHE, bx[0] + bx[2]))] = True
        allbox_d = ndimage.binary_dilation(allbox, iterations=4)
        for bx in bxs:
            x0, y0 = int(max(0, bx[0])), int(max(0, bx[1]))
            x1, y1 = int(min(IMG_CACHE, bx[0] + bx[2])), int(min(IMG_CACHE, bx[1] + bx[3]))
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            box = np.zeros_like(lung); box[y0:y1, x0:x1] = True
            ring = ndimage.binary_dilation(box, iterations=8) & ~box
            ring = (ring & lung) if (ring & lung).sum() >= 30 else ring
            ys, xs = np.nonzero(box & ~Hd)
            xm = np.rint(2 * mid - xs).astype(int); ok = (xm >= 0) & (xm < IMG_CACHE)
            ys, xs, xm = ys[ok], xs[ok], xm[ok]
            ok = lung[ys, xm] & ~allbox_d[ys, xm] & ~Hd[ys, xm]
            c_con = _cfrac(img[ys[ok], xs[ok]].mean(), img[ys[ok], xm[ok]].mean()) if ok.sum() >= 30 else np.nan
            rows.append(dict(cache_idx=int(i), c_contra=c_con, n_paired=int(ok.sum()),
                             c_ring=_cfrac(img[box].mean(), img[ring].mean()),
                             size_rel=np.sqrt((x1 - x0) * (y1 - y0)) / hemi256))
    real_c = pd.DataFrame(rows, columns=["cache_idx", "c_contra", "n_paired", "c_ring", "size_rel"])
    real_c.to_csv(REAL_C_PATH, index=False)
real_c["c_eff"] = real_c.c_contra                       # primary anchor used in figures and tables

HEART_C = {}
for pop in BG_POPS:
    v = []
    for j, inf in enumerate(BG[pop]["info"]):
        im = BG[pop]["img"][j].cpu().numpy()
        He, Le = ndimage.binary_erosion(inf["H"], iterations=3), ndimage.binary_erosion(inf["lung"], iterations=3)
        if He.sum() >= 30 and Le.sum() >= 30:
            v.append(_cfrac(float(np.median(im[He])), float(np.median(im[Le]))))
    HEART_C[pop] = np.asarray(v, float)

def _qs(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return f"median {np.median(x):.3f}, IQR [{np.quantile(x, .25):.3f}, {np.quantile(x, .75):.3f}], n = {len(x)}" if len(x) else "n = 0"
print("Real RSNA opacities, contralateral reference (primary):", _qs(real_c.c_contra))
print("Real RSNA opacities, adjacent-ring reference (biased to 0):", _qs(real_c.c_ring))
for pop in BG_POPS:
    print(f"Heart-equivalent contrast (airless lung), {POP_LABEL[pop]} normals:", _qs(HEART_C[pop]))

# %%
#@title 17b · Real opacities: density anchor against normal anatomy, removal counterfactual and transplant stimuli
# Each radiologist-boxed opacity (RSNA and VinDr test positives) is measured with the SAME Beer–Lambert definition as the
# synthetic contrast. A smooth background is interpolated from the patient's own lung outside the box (normalised
# convolution) and the signed excess A(x) = 1 − (1 − I(x)) / (1 − I_bg(x)) is low-pass filtered (σ = REAL_SIG px) inside
# box ∩ lung. Normal anatomy also produces excess at any given position (hilar vessels, ribs, heart border, diaphragm),
# and the pilot showed that this anatomical term is as large as the opacity itself, so every estimate is referenced to
# normal radiographs at the homologous position (same side, same relative position in the lung, box scaled to the
# hemithorax):
# - net density Δ = mean of A over the box − median of the same quantity at the homologous box of REAL_N_REF normal
#   radiographs; noise floor = the identical estimate for a held-out normal radiograph ("sham lesion");
# - peak-equivalent contrast c_eq = Δ ÷ F_FILL, the c of a synthetic consolidation inscribed in the box that adds the
#   same mean density; size = √(w·h) of the box ÷ hemithorax width (boxes are loose, so this is an upper bound);
# - opacity map O = max(A − E, 0), where E is the pixel-wise median excess map of the reference normals resampled to the
#   box: the density the opacity adds to what normal anatomy would show at that position. The same operation on a
#   held-out normal radiograph gives a "sham opacity" map (estimator noise and anatomical variation only);
# - density-matched removal: I_rem = 1 − (1 − I)/(1 − k·O′) deletes the opacity from the real radiograph. O′ is O with a
#   soft edge inside box ∩ lung (no steps at the box or lung border) and capped at the density of airless lung (an opacity
#   cannot add more; denser structures inside a box, e.g. a hemidiaphragm, are not opacity); k is found by bisection so that
#   the net box density left after removal is zero, i.e. exactly the measured Δ is removed (an unscaled map over-removes,
#   because clipping at 0 keeps the positive half of the estimator noise). The identical procedure on the homologous box of
#   a paired normal radiograph (sham removal, removing that radiograph's own positive Δ, if any) is the control;
# - transplant (tp): O is moved to the homologous position of a psychophysics background. Controls: the sham opacity map
#   (ts), and a synthetic consolidation inscribed in the same box with integrated density equal to the real map's net
#   density (∑O − ∑O_sham), stacked on that sham map (tw: synthetic twin with the same estimator noise).
# - whole-box replacement (stronger control): density removal leaves the texture inside the box (margins, air bronchograms,
#   mottling). Here EVERYTHING inside the radiologist box is replaced by normal anatomy: the homologous region of a donor
#   normal radiograph, blended in by Poisson (seamless) cloning so that intensities match at the box border. The identical
#   replacement at the homologous boxes of paired normal radiographs (from another donor) is the control.
REAL_SRC =[s_ for s_ in ("R", "V") if s_ == "R" or HAVE_V]
SRC_NAME = {"R": "RSNA", "V": "VinDr"}
REAL_LES_PATH = os.path.join(P["real"], f"lesions_{REAL_FP}.csv")
REAL_SIG = 6.0          # low-pass scale of the excess map (px at 224): suppresses ribs and vessels, keeps opacities
REAL_N_REF = 20 if not SMOKE else 3      # normal radiographs forming the anatomical reference at each position

def _img224(idx):
    return resize_eval(to_batch(np.atleast_1d(idx))).squeeze(1).float().cpu().numpy().astype(np.float64)

def _anat224(i, im):
    L, R, H = masks224(i)
    body = ndimage.binary_fill_holes(ndimage.gaussian_filter(im, 2) > 0.12)
    hemi = float(np.mean([M.any(0).sum() for M in (L, R) if M.any()])) if (L | R).any() else IMG / 3
    return dict(L=L, R=R, H=H, lung=L | R, body=body, hemi=hemi)

def _box_list224(i):
    s = IMG / IMG_CACHE
    return [(b[0] * s, b[1] * s, b[2] * s, b[3] * s) for b in json.loads(meta.loc[i, "boxes256"]) if b[2] > 1 and b[3] > 1]

def _box_mask(boxes):
    m = np.zeros((IMG, IMG), bool)
    for x, y, w, h in boxes:
        m[int(max(0, y)):int(min(IMG, math.ceil(y + h))), int(max(0, x)):int(min(IMG, math.ceil(x + w)))] = True
    return m

def excess_map(im, box, an, sig=REAL_SIG):
    """Signed equivalent attenuation inside box ∩ lung, against a background interpolated from the lung outside the box.
    Returns (A, region); A is 0 outside the region."""
    keep = ~ndimage.binary_dilation(box, iterations=2)
    W = an["lung"] & keep
    if W.sum() < 300:
        W = an["body"] & keep
    W = W.astype(np.float64)
    s_bg = max(4.0, 0.5 * math.sqrt(max(box.sum(), 1.0)))
    bg = ndimage.gaussian_filter(im * W, s_bg) / np.maximum(ndimage.gaussian_filter(W, s_bg), 1e-3)
    A = 1 - (1 - im) / np.maximum(1 - bg, 1e-3)
    reg = box & ndimage.binary_dilation(an["lung"], iterations=3)
    if reg.sum() < 20:
        reg = box & an["body"]
    R = reg.astype(np.float64)
    A = ndimage.gaussian_filter(A * R, sig) / np.maximum(ndimage.gaussian_filter(R, sig), 1e-3)
    return np.where(reg, A, 0.0), reg

def _box_mean(im, box, an):
    A, reg = excess_map(im, box, an)
    return float(A[reg].mean()) if reg.sum() >= 20 else np.nan

def _side_and_pos(cx, cy, an):
    """Lung side containing (or nearest to) a point, and its position relative to that lung's bounding box."""
    cent = {k: np.argwhere(an[k]).mean(0) for k in ("L", "R") if an[k].any()}
    if not cent:
        return "R", 0.5, 0.5
    side = "L" if an["L"][int(cy), int(cx)] else ("R" if an["R"][int(cy), int(cx)] else
                                                   min(cent, key=lambda k: np.hypot(*(cent[k] - [cy, cx]))))
    ys, xs = np.nonzero(an[side])
    return side, (cx - xs.min()) / max(1, xs.max() - xs.min()), (cy - ys.min()) / max(1, ys.max() - ys.min())

def _place(side, u, v, an):
    """Point at relative position (u, v) of a lung's bounding box; (u, v) is clipped to the box, so an opacity whose
    centroid lies just outside its own (imperfect) lung mask is placed at the nearest edge, never off the image."""
    M = an[side] if an[side].any() else an["lung"]
    ys, xs = np.nonzero(M)
    u, v = min(max(float(u), 0.0), 1.0), min(max(float(v), 0.0), 1.0)
    return xs.min() + u * (xs.max() - xs.min()), ys.min() + v * (ys.max() - ys.min())

def map_boxes(boxes, an_s, an_t):
    """Move boxes to the homologous position of another radiograph (same side, same relative position, scaled)."""
    out, k = [], an_t["hemi"] / max(1.0, an_s["hemi"])
    for x, y, w, h in boxes:
        side, u, v = _side_and_pos(x + w / 2, y + h / 2, an_s)
        cx, cy = _place(side, u, v, an_t)
        out.append((cx - k * w / 2, cy - k * h / 2, k * w, k * h))
    return out

def _bbox(m):
    ys = np.nonzero(m.any(1))[0]; xs = np.nonzero(m.any(0))[0]
    return int(xs[0]), int(ys[0]), int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)

def _fill_factor():
    """Mean of a unit-peak synthetic consolidation profile (as rendered, without texture) over its bounding box. In the
    renderer's normalised coordinates the bounding box is [−1, 1]² for every size and aspect ratio."""
    g = np.linspace(-1, 1, 401)
    E = np.exp(-math.log(2.0) * (g[None, :] ** 2 + g[:, None] ** 2))
    return float((1 / (1 + np.exp(-(E - 0.5) / 0.08))).mean())
F_FILL = _fill_factor()

# ---- 1. sources: positives with boxes and good masks; normals for the anatomical reference and sham removals ----
REAL_POS, REAL_NEG = {}, {}
for S_ in REAL_SRC:
    d_ = meta.loc[EIDX[f"{S_}_test"]]
    pos_ = d_[(d_.label == 1) & d_.qc_ok & (d_.boxes256 != "[]")]
    neg_ = d_[(d_.label == 0) & d_.qc_ok]
    n_ = min(CFG["REAL_N"], len(pos_), len(neg_))
    REAL_POS[S_] = np.sort(pos_.sample(n_, random_state=GLOBAL_SEED + 11).index.values)
    REAL_NEG[S_] = np.sort(neg_.sample(n_, random_state=GLOBAL_SEED + 12).index.values)

# ---- 2. extraction: opacity relative to normal anatomy, noise floor, removal stimuli ----
def _crop_to(A, reg, cb, h, w):
    """Excess map of a reference radiograph inside its (mapped) box, resampled to the real box grid (h, w); NaN outside
    the lung region (normalised interpolation)."""
    sx, sy, sw, sh_ = _bbox(cb)
    a = np.where(reg, A, np.nan)[sy:sy + sh_, sx:sx + sw]; m = np.isfinite(a).astype(np.float64)
    zf = (h / a.shape[0], w / a.shape[1])
    az = ndimage.zoom(np.nan_to_num(a), zf, order=1); mz = ndimage.zoom(m, zf, order=1)
    out = np.full((h, w), np.nan); hh, ww = min(h, az.shape[0]), min(w, az.shape[1])
    out[:hh, :ww] = np.where(mz[:hh, :ww] > 0.5, az[:hh, :ww] / np.maximum(mz[:hh, :ww], 1e-3), np.nan)
    return out

def _ref_at(imk, ank, box224, anP, h, w):
    """Box-mean excess and resampled excess map of a normal radiograph at the homologous position of a box."""
    cb = _box_mask(map_boxes([box224], anP, ank)) & ank["body"]
    if cb.sum() < 30:
        return np.nan, None, None
    Ak, rk = excess_map(imk, cb, ank)
    if rk.sum() < 20:
        return np.nan, None, None
    return float(Ak[rk].mean()), _crop_to(Ak, rk, cb, h, w), (Ak, rk, cb)

def _nanmed(stack, shape):
    if not stack:
        return np.zeros(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        E = np.nanmedian(np.stack(stack), 0)
    return np.where(np.isfinite(E), E, np.nanmedian(E) if np.isfinite(E).any() else 0.0)

from scipy import sparse as _sp
from scipy.sparse.linalg import spsolve as _spsolve
INP_FP = hashlib.md5(json.dumps(["v1-box-replacement", REAL_FP]).encode()).hexdigest()[:10]

def _harmonic(dv, mask):
    """Harmonic function on `mask` whose values on the pixels just outside it equal dv (Neumann at the image edge)."""
    H_, W_ = mask.shape; ys, xs = np.nonzero(mask); n = len(ys)
    if n == 0:
        return np.zeros(mask.shape)
    idx = -np.ones(mask.shape, int); idx[ys, xs] = np.arange(n)
    diag, b, ri, ci = np.zeros(n), np.zeros(n), [], []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < H_) & (xx >= 0) & (xx < W_)
        yy, xx = np.clip(yy, 0, H_ - 1), np.clip(xx, 0, W_ - 1)
        diag += ok
        inm = ok & mask[yy, xx]
        ri.append(np.nonzero(inm)[0]); ci.append(idx[yy[inm], xx[inm]])
        bd = ok & ~mask[yy, xx]
        b[bd] += dv[yy[bd], xx[bd]]
    ri, ci = np.concatenate(ri), np.concatenate(ci)
    A = _sp.csr_matrix((np.r_[diag + 1e-6, -np.ones(len(ri))], (np.r_[np.arange(n), ri], np.r_[np.arange(n), ci])),
                       shape=(n, n))
    out = np.zeros(mask.shape); out[ys, xs] = _spsolve(A, b)
    return out

def _donor_canvas(mask, an_t, im_d, an_d, margin=2):
    """Donor anatomy resampled into each connected box region of the target (plus a margin for the border values)."""
    R = np.full(mask.shape, np.nan); lab, n = ndimage.label(mask)
    for c_ in range(1, n + 1):
        x0, y0, w, h = _bbox(lab == c_)
        x0e, y0e = max(0, x0 - margin), max(0, y0 - margin)
        x1e, y1e = min(IMG, x0 + w + margin), min(IMG, y0 + h + margin)
        we, he = x1e - x0e, y1e - y0e
        (dx, dy, dw, dh), = map_boxes([(x0e, y0e, we, he)], an_t, an_d)
        yy, xx = np.mgrid[0:he, 0:we].astype(np.float64)
        R[y0e:y1e, x0e:x1e] = ndimage.map_coordinates(im_d, [dy + (yy + 0.5) * dh / he - 0.5, dx + (xx + 0.5) * dw / we - 0.5],
                                                      order=1, mode="nearest")
    return R

def replace_boxes(im_t, an_t, mask, im_d, an_d):
    """Everything inside `mask` replaced by the homologous anatomy of a donor radiograph (Poisson / seamless cloning:
    donor anatomy plus the harmonic correction that matches the target's intensities at the region border)."""
    out = im_t.copy()
    if mask.sum() == 0:
        return out
    R = _donor_canvas(mask, an_t, im_d, an_d)
    h_ = _harmonic(np.nan_to_num(im_t - R, nan=0.0), mask)
    out[mask] = np.clip(np.nan_to_num(R, nan=0.0)[mask] + h_[mask], 0, 1)
    return out

REM_FP = hashlib.md5(json.dumps(["v2-density-matched-removal", REAL_FP]).encode()).hexdigest()[:10]
O_CAP = {S_: float(np.nanmedian(HEART_C[S_])) for S_ in REAL_SRC}     # density of airless lung (cell 17a)

def _soft_support(reg, er=2, sig=1.5):
    return ndimage.gaussian_filter(ndimage.binary_erosion(reg, iterations=er).astype(np.float64), sig) * reg

def _remove(im, O):
    return np.clip(1 - (1 - im) / np.maximum(1 - O, 1e-3), 0, 1)

def _box_mean_fn(im0, box, an, sig=REAL_SIG):
    """_box_mean as a function of the image, for images that differ from im0 only inside the box: the background, which
    excess_map interpolates from the lung outside the box, is then unchanged and computed once."""
    keep = ~ndimage.binary_dilation(box, iterations=2)
    W = an["lung"] & keep
    if W.sum() < 300:
        W = an["body"] & keep
    W = W.astype(np.float64); s_bg = max(4.0, 0.5 * math.sqrt(max(box.sum(), 1.0)))
    bg = ndimage.gaussian_filter(im0 * W, s_bg) / np.maximum(ndimage.gaussian_filter(W, s_bg), 1e-3)
    reg = box & ndimage.binary_dilation(an["lung"], iterations=3)
    if reg.sum() < 20:
        reg = box & an["body"]
    if reg.sum() < 20:
        return None
    R = reg.astype(np.float64); nR = np.maximum(ndimage.gaussian_filter(R, sig), 1e-3); den = np.maximum(1 - bg, 1e-3)
    return lambda im: float((ndimage.gaussian_filter((1 - (1 - im) / den) * R, sig) / nR)[reg].mean())

def matched_removal(im, O_tot, O_c, box, an, e_ref, cap, iters=12):
    """Adds k·O_c (capped at airless lung) to the removal map O_tot, with k chosen by bisection so that the net density
    left in the box after removal is zero (that of normal anatomy at this position); nothing is removed if the box shows
    no excess density."""
    if not (O_c > 0).any():
        return O_tot
    ev = _box_mean_fn(_remove(im, O_tot), box, an)
    if ev is None:
        return O_tot
    f = lambda k: ev(_remove(im, np.maximum(O_tot, np.minimum(k * O_c, cap)))) - e_ref
    if not f(0.0) > 0:
        return O_tot
    lo, hi = 0.0, 4.0
    if f(hi) > 0:
        lo = hi
    else:
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return np.maximum(O_tot, np.minimum(lo * O_c, cap))

RM, INP, LES_MAPS, SHAM_MAPS, rows = {}, {}, [], [], []
with Timer("Real-lesion extraction (anatomical reference from normal radiographs)"):
    for S_ in REAL_SRC:
        P_, N_ = REAL_POS[S_], REAL_NEG[S_]
        imP, imN = _img224(P_), _img224(N_)
        anN = [_anat224(i_, imN[k]) for k, i_ in enumerate(N_)]; nN = len(N_)
        rm = {k: np.zeros((len(P_), IMG, IMG), np.float16) for k in ("pos_orig", "pos_rem", "neg_orig", "neg_rem")}
        inp = {k: np.zeros((len(P_), IMG, IMG), np.float16) for k in ("pos_inp", "neg_inp")}
        for j, ip in enumerate(P_):
            anP = _anat224(ip, imP[j]); an0 = anN[j]
            boxm = _box_mask(_box_list224(ip))
            refs = [(j + 1 + q) % nN for q in range(min(REAL_N_REF, max(nN - 2, 0)))]; held = (j + 1 + len(refs)) % nN
            O_pos, O_neg = np.zeros((IMG, IMG)), np.zeros((IMG, IMG))      # removal maps (density-matched removal)
            comps_j = []
            lab, n_c = ndimage.label(boxm)
            for c_ in range(1, n_c + 1):                         # one lesion per connected box component
                comp = lab == c_
                if comp.sum() < 30:
                    continue
                x0, y0, w, h = _bbox(comp)
                A, reg = excess_map(imP[j], comp, anP)
                if reg.sum() < 20:
                    continue
                e_real = float(A[reg].mean()); Ac = np.where(reg, A, np.nan)[y0:y0 + h, x0:x0 + w]
                R_ = [_ref_at(imN[k], anN[k], (x0, y0, w, h), anP, h, w) for k in refs]
                e_ref = float(np.nanmedian([r_[0] for r_ in R_])) if any(np.isfinite(r_[0]) for r_ in R_) else 0.0
                E_map = _nanmed([r_[1] for r_ in R_ if r_[1] is not None], (h, w))       # expected normal anatomy
                O_real = np.clip(np.nan_to_num(Ac - E_map, nan=0.0), 0, 0.9)
                e_h, Ah, _ = _ref_at(imN[held], anN[held], (x0, y0, w, h), anP, h, w) if nN > 2 else (np.nan, None, None)
                O_sham = np.clip(np.nan_to_num(Ah - E_map, nan=0.0), 0, 0.9) if Ah is not None else np.zeros((h, w))
                O_c = np.zeros((IMG, IMG))
                O_c[y0:y0 + h, x0:x0 + w] = np.clip(np.nan_to_num(Ac - E_map, nan=0.0), 0, None) * _soft_support(reg)[y0:y0 + h, x0:x0 + w]
                O_pos = matched_removal(imP[j], O_pos, O_c, comp, anP, e_ref, O_CAP[S_])
                e0, _, full0 = _ref_at(imN[j], an0, (x0, y0, w, h), anP, h, w)         # paired normal: sham removal
                if full0 is not None:
                    A0, r0, cb0 = full0; sx, sy, sw, sh_ = _bbox(cb0)
                    E0 = ndimage.zoom(E_map, (sh_ / h, sw / w), order=1)[:sh_, :sw]
                    blk = np.where(r0, A0, np.nan)[sy:sy + E0.shape[0], sx:sx + E0.shape[1]]; bh, bw = blk.shape
                    O_c = np.zeros((IMG, IMG))
                    O_c[sy:sy + bh, sx:sx + bw] = (np.clip(np.nan_to_num(blk - E0[:bh, :bw], nan=0.0), 0, None)
                                                   * _soft_support(r0)[sy:sy + bh, sx:sx + bw])
                    O_neg = matched_removal(imN[j], O_neg, O_c, cb0, an0, e_ref, O_CAP[S_])
                side, u, v = _side_and_pos(x0 + w / 2, y0 + h / 2, anP)
                rows.append(dict(source=S_, cache_idx=int(ip), lesion=len(LES_MAPS), hemi=anP["hemi"],
                                 e_real=e_real, e_ref=e_ref, dens=e_real - e_ref, dens_null=e_h - e_ref,
                                 c_eq=(e_real - e_ref) / F_FILL, c_eq_sham=(e_h - e_ref) / F_FILL,
                                 w=w, h=h, d_box=math.sqrt(w * h), size_rel=math.sqrt(w * h) / anP["hemi"],
                                 side=side, u=u, v=v, aspect=min(w, h) / max(w, h), phi=0.0 if w >= h else math.pi / 2,
                                 integral=float(O_real.sum()), integral_sham=float(O_sham.sum())))
                LES_MAPS.append(O_real.astype(np.float32)); SHAM_MAPS.append(O_sham.astype(np.float32))
                comps_j.append((len(rows) - 1, comp, e_ref))
            rem = _remove(imP[j], O_pos)
            # whole-box replacement: donors are normals other than the paired normal (positive: the held-out normal)
            dn = (j + 2 + len(refs)) % nN
            inp_p = replace_boxes(imP[j], anP, boxm & anP["body"], imN[held], anN[held])
            inp_n = replace_boxes(imN[j], an0, _box_mask(map_boxes(_box_list224(ip), anP, an0)) & an0["body"],
                                  imN[dn], anN[dn])
            for r_i, comp, e_ref in comps_j:                    # manipulation checks: net density left in the box
                rows[r_i]["dens_after"] = _box_mean(rem, comp, anP) - e_ref
                rows[r_i]["dens_inp"] = _box_mean(inp_p, comp, anP) - e_ref
            rm["pos_orig"][j], rm["pos_rem"][j] = imP[j], rem
            rm["neg_orig"][j], rm["neg_rem"][j] = imN[j], _remove(imN[j], O_neg)
            inp["pos_inp"][j], inp["neg_inp"][j] = inp_p, inp_n
        RM[S_], INP[S_] = rm, inp
REAL_LES = pd.DataFrame(rows)
if len(REAL_LES):                                   # at most REAL_N lesions per source
    REAL_LES = pd.concat([g.sample(min(len(g), CFG["REAL_N"]), random_state=GLOBAL_SEED) for _, g in REAL_LES.groupby("source")]
                         ).sort_values("lesion").reset_index(drop=True)
REAL_LES.to_csv(REAL_LES_PATH, index=False)

# ---- 3. transplants (tp), sham controls (ts) and synthetic twins (tw) in every psychophysics background ----
def _paste(crop, cx, cy, k):
    z = ndimage.zoom(crop, k, order=1) if abs(k - 1) > 1e-3 else crop
    out = np.zeros((IMG, IMG), np.float32); h, w = z.shape
    y0, x0 = int(round(cy - h / 2)), int(round(cx - w / 2))
    ya, yb, xa, xb = max(0, y0), min(IMG, y0 + h), max(0, x0), min(IMG, x0 + w)
    if yb > ya and xb > xa:                       # (a fully out-of-frame crop would make the slices wrap around)
        out[ya:yb, xa:xb] = z[ya - y0:yb - y0, xa - x0:xb - x0]
    return out

TP_A, TS_A, TW_A, TP_B, TP_INFO = {}, {}, {}, {}, []
with Timer("Real-lesion transplants, sham controls and synthetic twins"):
    for pop in BG_POPS:
        BGd = BG[pop]; nb = len(BGd["idx"]); allow = BGd["allow"][:, 0].cpu().numpy()
        tp = np.zeros((len(REAL_LES), IMG, IMG), np.float16); ts = np.zeros_like(tp); tw = np.zeros_like(tp)
        bsel = np.zeros(len(REAL_LES), int); twin_rows, info = [], []
        for j, r in enumerate(REAL_LES.itertuples()):
            b = j % nb; inf = BGd["info"][b]; an_t = dict(L=inf["L"], R=inf["R"], lung=inf["lung"], hemi=inf["hemi"])
            cx, cy = _place(r.side, r.u, r.v, an_t); k_s = inf["hemi"] / max(1.0, r.hemi)
            At = _paste(LES_MAPS[r.lesion], cx, cy, k_s) * allow[b]
            As = _paste(SHAM_MAPS[r.lesion], cx, cy, k_s) * allow[b]
            tp[j], ts[j], bsel[j] = At, As, b
            twin_rows.append(dict(exp="real-twin", bg=b, size=np.nan, contrast=1.0, morph="consolidation", zone="lung",
                                  region_id=REGION_ID["lung"], cx=cx, cy=cy, d_px=max(r.w, r.h) * k_s, phi=r.phi,
                                  aspect=max(r.aspect, 0.2), seed=int(GLOBAL_SEED * 7 + j)))
            info.append(dict(pop=pop, lesion=r.lesion, source=r.source, bg=b, integral_t=float(At.sum()),
                             integral_s=float(As.sum()), net=max(float(At.sum() - As.sum()), 0.0)))
        TR = pd.DataFrame(twin_rows)
        for c0 in range(0, len(TR), 64):
            Lsh = render(TR.iloc[c0:c0 + 64], BGd)[1].cpu().numpy()
            for q, Lq in enumerate(Lsh):
                j = c0 + q; c_tw = min(info[j]["net"] / max(float(Lq.sum()), 1e-6), 0.9)
                tw[j] = 1 - (1 - ts[j].astype(np.float32)) * (1 - c_tw * Lq)          # synthetic opacity on the same anatomy
                info[j]["c_twin"] = c_tw
        TP_A[pop], TS_A[pop], TW_A[pop], TP_B[pop] = tp, ts, tw, bsel
        TP_INFO += info
TP_INFO = pd.DataFrame(TP_INFO)

# ---- 4. contrast anchors ----
anchor_rows = []
for S_ in REAL_SRC:
    g = REAL_LES[REAL_LES.source == S_]
    if not len(g):
        continue
    anchor_rows += [dict(Anchor=f"Real {SRC_NAME[S_]} opacity: peak-equivalent contrast c_eq (primary)", Summary=_qs(g.c_eq)),
                    dict(Anchor="  same estimator for a held-out normal radiograph (noise floor)", Summary=_qs(g.c_eq_sham)),
                    dict(Anchor="  net box-averaged density Δ over normal anatomy", Summary=_qs(g.dens)),
                    dict(Anchor="  net density left after density-matched removal (0 by construction where Δ > 0)",
                         Summary=_qs(g.dens_after)),
                    dict(Anchor="  net density left after whole-box replacement (manipulation check)",
                         Summary=_qs(g.dens_inp) if "dens_inp" in g else "–"),
                    dict(Anchor="  share of lesions with Δ above the 95th percentile of the noise floor",
                         Summary=f"{np.mean(g.dens > np.nanpercentile(g.dens_null, 95)):.2f} (n = {len(g)})"),
                    dict(Anchor="  box size (√(w·h) ÷ hemithorax width, an upper bound)", Summary=_qs(g.size_rel))]
    if len(TP_INFO):
        t_ = TP_INFO[TP_INFO.source == S_]
        anchor_rows.append(dict(Anchor="  peak contrast of the matched synthetic twins", Summary=_qs(t_.c_twin)))
anchor_rows += [dict(Anchor="Real RSNA opacity, contralateral reference (earlier estimate)", Summary=_qs(real_c.c_contra)),
                dict(Anchor="Real RSNA opacity, adjacent ring (biased to 0)", Summary=_qs(real_c.c_ring))]
anchor_rows += [dict(Anchor=f"Heart-equivalent (airless lung), {POP_LABEL[p]} normals", Summary=_qs(HEART_C[p])) for p in BG_POPS]
ANCHORS = pd.DataFrame(anchor_rows)
ANCHORS.to_csv(os.path.join(P["tables"], "S_contrast_anchors.csv"), index=False)
print(f"Fill factor of an inscribed synthetic consolidation: {F_FILL:.3f}")
print(ANCHORS.to_string(index=False))

# %%
#@title 18 · Figure 10 · Stimulus gallery
def demo_rows(pop, b, specs):
    inf = BG[pop]["info"][b]; out = []
    for k, (exp, s, c, m, z) in enumerate(specs):
        rng = np.random.default_rng(99 + k)
        cand = {"cd": inf["lung_open"], "dif": inf["lung_er"], "out": inf["out"]}.get(exp, inf["zones_open"].get(z, inf["lung_er"]))
        cx, cy = _pick_center(rng, cand if cand.any() else inf["lung"])
        out.append(dict(exp=exp, bg=b, size=s, contrast=c, morph=m, zone=z,
                        region_id=REGION_ID["out" if exp == "out" else ("rc" if z == "Retrocardiac" else "lung")],
                        cx=cx if np.isfinite(cx) else IMG / 2, cy=cy if np.isfinite(cy) else IMG / 2,
                        d_px=s * inf["hemi"], phi=0.6, aspect=0.8, seed=1234 + k))
    return pd.DataFrame(out)

g_sizes = [PSY_SIZES[0], PSY_SIZES[len(PSY_SIZES) // 2], PSY_SIZES[-1]]
g_contr = [PSY_CONTRASTS[k] for k in sorted(set(np.rint(np.linspace(0, len(PSY_CONTRASTS) - 1, 5)[1:]).astype(int)))]
n_gal = len(g_contr) + 2 + int(PSY_DIFFUSE)
c_dif = max([c for c in PSY_CONTRASTS if c <= 0.40] or PSY_CONTRASTS[:1])
fig, axes = plt.subplots(4, n_gal, figsize=(DOUBLE * n_gal / 6, DOUBLE * 0.72), squeeze=False)
col_titles = ([f"c = {c:g}\n(size {g_sizes[1]:g})" for c in g_contr] +
              [f"c = {g_contr[-1]:g}\n(size {g_sizes[-1]:g})", f"outside lungs\nc = {g_contr[-1]:g}"] +
              ([f"diffuse bilateral\nc = {c_dif:g}"] if PSY_DIFFUSE else []))
for r_, (pop, morph) in enumerate([("K", "consolidation"), ("K", "interstitial"), ("R", "consolidation"), ("R", "interstitial")]):
    specs = [("cd", g_sizes[1], c, morph, "lung") for c in g_contr] + [("cd", g_sizes[-1], g_contr[-1], morph, "lung"),
                                                                     ("out", PSY_LOC_SIZE, g_contr[-1], morph, "extra-pulmonary")]
    if PSY_DIFFUSE:
        specs.append(("dif", 1.0, c_dif, "diffuse", "bilateral"))
    rows_ = demo_rows(pop, 0, specs[:n_gal])
    stim, Lsh = render(rows_, BG[pop])
    for k in range(n_gal):
        ax = axes[r_, k]; ax.axis("off")
        if k >= len(rows_):
            continue
        ax.imshow(stim[k, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        if r_ == 0:
            ax.set_title(col_titles[k], fontsize=6)
    axes[r_, 0].text(-0.12, 0.5, f"{'Pediatric' if pop == 'K' else 'Adult'}\n{morph}", transform=axes[r_, 0].transAxes,
                     rotation=90, va="center", ha="center", fontsize=6.5)
fig.tight_layout()
savefig(fig, "F10_stimulus_gallery", "Hybrid-image stimuli: synthetic opacities (Beer–Lambert transmission model) inserted "
        "into unseen normal radiographs. Rows: pediatric/adult background × consolidation/interstitial morphology. Columns: "
        "increasing peak attenuation fraction c at a mid size, the largest lesion, the extra-pulmonary specificity control and "
        "diffuse bilateral opacification. Focal lesions are centred in lung not covered by the heart shadow.")

# %%
#@title 19 · Run every trained model as a psychophysical observer (cached per run)
def _cached_fp(fp):
    try:
        z = np.load(fp)
        return str(z["fp"]) if "fp" in z.files else None
    except Exception:
        return None

def run_psychophysics(direction, arch, seed, chunk=256 if AMP else 32):
    fp = os.path.join(P["psy"], run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == PSY_DESIGN_FP:
        return
    model = load_best(direction, arch, seed); res = {"fp": np.array(PSY_DESIGN_FP)}
    for pop in ("K", "R"):
        D, BGd = DESIGN[pop], BG[pop]
        res[f"{pop}_clean"] = predict_tensor(model, BGd["img"].unsqueeze(1))
        out = np.full(len(D), np.nan, np.float32)
        valid = np.nonzero(D.valid.values)[0]
        for c0 in range(0, len(valid), chunk):
            sel = valid[c0:c0 + chunk]
            stim, _ = render(D.iloc[sel], BGd)
            out[sel] = predict_tensor(model, stim)
        res[f"{pop}_stim"] = out
    atomic_npz_save(fp, **res)
    del model
    if AMP:
        torch.cuda.empty_cache()

with Timer("Psychophysics"):
    for i, (d, a, s) in enumerate(GRID):
        run_psychophysics(d, a, s)
PSY = {(d, a, s): dict(np.load(os.path.join(P["psy"], run_id(d, a, s) + ".npz"))) for d, a, s in GRID}

# Third background population (VinDr normals): contrast–detail and diffuse conditions, cached separately
def run_psychophysics_v(direction, arch, seed, chunk=256 if AMP else 32):
    fp = os.path.join(P["psy"], "V_" + run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == PSY_V_FP:
        return
    model = load_best(direction, arch, seed); D, BGd = DESIGN["V"], BG["V"]
    out = np.full(len(D), np.nan, np.float32); valid = np.nonzero(D.valid.values)[0]
    for c0 in range(0, len(valid), chunk):
        sel = valid[c0:c0 + chunk]
        out[sel] = predict_tensor(model, render(D.iloc[sel], BGd)[0])
    atomic_npz_save(fp, fp=np.array(PSY_V_FP), V_clean=predict_tensor(model, BGd["img"].unsqueeze(1)), V_stim=out)
    del model
    if AMP:
        torch.cuda.empty_cache()

if "V" in BG_POPS:
    with Timer("Psychophysics, third background population (VinDr)"):
        for d, a, s in GRID:
            run_psychophysics_v(d, a, s)
    for d, a, s in GRID:
        z = np.load(os.path.join(P["psy"], "V_" + run_id(d, a, s) + ".npz"))
        PSY[(d, a, s)].update(V_clean=z["V_clean"], V_stim=z["V_stim"])

# %%
#@title 19b · Real-lesion counterfactuals for every model: removal and whole-box replacement (with sham controls) and transplant vs synthetic twin
def _predict_np(model, arr, chunk=256 if AMP else 32):
    return np.concatenate([predict_tensor(model, torch.from_numpy(arr[c0:c0 + chunk].astype(np.float32)).to(DEVICE).unsqueeze(1))
                           for c0 in range(0, len(arr), chunk)]) if len(arr) else np.zeros(0, np.float32)

def run_real(direction, arch, seed, chunk=256 if AMP else 32):
    fp = os.path.join(P["real"], run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == REAL_FP:
        return
    model = load_best(direction, arch, seed); res = {"fp": np.array(REAL_FP)}
    for S_ in REAL_SRC:
        for k_ in ("pos_orig", "neg_orig"):                # removal stimuli are scored by run_removal below
            res[f"rm_{S_}_{k_}"] = _predict_np(model, RM[S_][k_], chunk)
    for pop in BG_POPS:
        I = BG[pop]["img"]; res[f"clean_{pop}"] = predict_tensor(model, I.unsqueeze(1))
        for kk in REAL_K:
            for kind, maps in (("tp", TP_A[pop]), ("ts", TS_A[pop]), ("tw", TW_A[pop])):
                out = []
                for c0 in range(0, len(maps), chunk):
                    A = torch.from_numpy(maps[c0:c0 + chunk].astype(np.float32)).to(DEVICE)
                    b = torch.as_tensor(TP_B[pop][c0:c0 + chunk], device=DEVICE, dtype=torch.long)
                    x = (1 - (1 - I[b]) * (1 - (kk * A).clamp(max=0.95))).clamp(0, 1).unsqueeze(1)
                    out.append(predict_tensor(model, x))
                res[f"{kind}_{pop}_{kk:g}"] = np.concatenate(out) if out else np.zeros(0, np.float32)
    atomic_npz_save(fp, **res)
    del model
    if AMP:
        torch.cuda.empty_cache()

with Timer("Real-lesion counterfactuals"):
    for d, a, s in GRID:
        run_real(d, a, s)
REAL = {(d, a, s): dict(np.load(os.path.join(P["real"], run_id(d, a, s) + ".npz"))) for d, a, s in GRID}

# Density-matched removal and whole-box replacement (cell 17b), each cached separately so that revising one does not
# invalidate the transplant results above
def run_removal(direction, arch, seed, chunk=256 if AMP else 32):
    fp = os.path.join(P["real"], "rem_" + run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == REM_FP:
        return
    model = load_best(direction, arch, seed); res = {"fp": np.array(REM_FP)}
    for S_ in REAL_SRC:
        for k_ in ("pos_rem", "neg_rem"):
            res[f"rm_{S_}_{k_}"] = _predict_np(model, RM[S_][k_], chunk)
    atomic_npz_save(fp, **res)
    del model
    if AMP:
        torch.cuda.empty_cache()

with Timer("Density-matched removal"):
    for d, a, s in GRID:
        run_removal(d, a, s)
for d, a, s in GRID:
    with np.load(os.path.join(P["real"], "rem_" + run_id(d, a, s) + ".npz")) as z:
        REAL[(d, a, s)].update({k: z[k] for k in z.files if k != "fp"})

def run_inpaint(direction, arch, seed, chunk=256 if AMP else 32):
    fp = os.path.join(P["real"], "inp_" + run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == INP_FP:
        return
    model = load_best(direction, arch, seed); res = {"fp": np.array(INP_FP)}
    for S_ in REAL_SRC:
        for k_, arr in INP[S_].items():
            res[f"inp_{S_}_{k_}"] = _predict_np(model, arr, chunk)
    atomic_npz_save(fp, **res)
    del model
    if AMP:
        torch.cuda.empty_cache()

with Timer("Whole-box replacement control"):
    for d, a, s in GRID:
        run_inpaint(d, a, s)
INPR = {(d, a, s): dict(np.load(os.path.join(P["real"], "inp_" + run_id(d, a, s) + ".npz"))) for d, a, s in GRID}

# %%
#@title 19c · Anthropomorphic reference observer: channelized Hotelling observer (Gabor channels) on the same stimuli
# A standard model of human detection in anatomical backgrounds (Myers & Barrett 1987; Eckstein et al. 2003): the
# image is seen through 40 spatial-frequency/orientation-tuned Gabor channels centred on the lesion location, and a
# Hotelling template (trained on half of the backgrounds, tested on the other half, then swapped) is applied in the same
# unpaired 2AFC as the networks (lesion image vs another patient's normal radiograph at the same location). No internal
# noise is added, so its thresholds are an upper bound for a location-cued human-like observer; the SHAPE of its
# contrast–detail curve does not depend on that choice (a constant efficiency only shifts the curve vertically).
CHO_FREQ = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8]          # cycles per pixel at 224 px (octave steps)
CHO_PATCH = 128

def gabor_bank(ps=CHO_PATCH):
    y, x = np.mgrid[:ps, :ps] - (ps - 1) / 2.0; ch = []
    for f in CHO_FREQ:
        env = np.exp(-4 * math.log(2) * (x ** 2 + y ** 2) / (1.324 / f) ** 2)      # one-octave bandwidth
        for th in (0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
            xr = x * math.cos(th) + y * math.sin(th)
            for ph in (0.0, math.pi / 2):
                g = env * np.cos(2 * math.pi * f * xr + ph); ch.append(g.ravel() / max(np.linalg.norm(g), 1e-9))
    return torch.as_tensor(np.stack(ch, 1), dtype=torch.float32, device=DEVICE)

CHO_U = gabor_bank()

def _patches(img, cx, cy, ps=CHO_PATCH):
    """img (K,224,224) tensor; centres (K,) → (K, ps·ps) patches around each centre (reflect padding)."""
    pad = ps // 2 + 2
    X = F.pad(img.unsqueeze(1), (pad, pad, pad, pad), mode="reflect")[:, 0]
    x0 = torch.as_tensor(np.rint(cx).astype(int) + pad - ps // 2, device=img.device)
    y0 = torch.as_tensor(np.rint(cy).astype(int) + pad - ps // 2, device=img.device)
    ar = torch.arange(ps, device=img.device)
    rows_ = (y0[:, None] + ar[None]).clamp(0, X.shape[1] - 1); cols_ = (x0[:, None] + ar[None]).clamp(0, X.shape[2] - 1)
    return X[torch.arange(len(img), device=img.device)[:, None, None], rows_[:, :, None], cols_[:, None, :]].reshape(len(img), -1)

def _hotelling_pc(vs, vn, rng):
    """2-fold cross-validated Hotelling 2AFC PC from channel outputs of lesion (vs) and normal (vn) samples."""
    n = len(vs); perm = rng.permutation(n); folds = [perm[: n // 2], perm[n // 2:]]; pcs = []
    for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
        if len(tr) < 4 or len(te) < 2:
            continue
        S = 0.5 * (np.cov(vs[tr].T) + np.cov(vn[tr].T)); S += 1e-6 * np.trace(S) / len(S) * np.eye(len(S))
        w = np.linalg.solve(S, vs[tr].mean(0) - vn[tr].mean(0))
        pcs.append(fast_auc(np.r_[np.ones(len(te)), np.zeros(len(te))], np.r_[vs[te] @ w, vn[te] @ w]))
    return float(np.mean(pcs)) if pcs else np.nan

def run_cho(pop):
    fp = os.path.join(P["psy"], f"cho_{pop}_{PSY_V_FP if pop == 'V' else PSY_DESIGN_FP}.npz")
    if os.path.exists(fp):
        return np.load(fp)["PC"]
    D, BGd = DESIGN[pop], BG[pop]; cd = D[(D.exp == "cd") & D.valid]; nb = len(BGd["idx"])
    PC = np.full((len(PSY_SIZES), len(PSY_CONTRASTS), len(PSY_MORPHS)), np.nan); rng = np.random.default_rng(GLOBAL_SEED)
    for (sz, c, m), g in cd.groupby(["size", "contrast", "morph"]):
        vs, vn = [], []
        for c0 in range(0, len(g), 128):
            gg = g.iloc[c0:c0 + 128]
            stim = render(gg, BGd)[0][:, 0]
            other = BGd["img"][torch.as_tensor((gg.bg.values + nb // 2) % nb, device=DEVICE)]
            vs.append((_patches(stim, gg.cx.values, gg.cy.values) @ CHO_U).cpu().numpy())
            vn.append((_patches(other, gg.cx.values, gg.cy.values) @ CHO_U).cpu().numpy())
        i_, k_, j_ = _nearest([sz], PSY_SIZES)[0], _nearest([c], PSY_CONTRASTS)[0], PSY_MORPHS.index(m)
        PC[i_, k_, j_] = _hotelling_pc(np.concatenate(vs).astype(np.float64), np.concatenate(vn).astype(np.float64), rng)
    np.savez_compressed(fp, PC=PC)
    return PC

def _nearest(vals, grid):
    return np.abs(np.asarray(vals, float)[:, None] - np.asarray(grid, float)[None]).argmin(1)

with Timer("Channelized Hotelling observer"):
    CHO_PC = {pop: run_cho(pop) for pop in BG_POPS}
for pop in BG_POPS:
    print(f"CHO, {POP_LABEL[pop]} backgrounds — PC at size {PSY_LOC_SIZE}, consolidation:",
          np.round(CHO_PC[pop][PSY_SIZES.index(PSY_LOC_SIZE), :, 0], 3))
