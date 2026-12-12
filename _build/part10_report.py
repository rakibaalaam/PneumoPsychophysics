# %%
#@title 30 · Figure 1 · Study design
# Boxes size themselves to their text (text bbox), and arrows are drawn between the measured box edges.
fig, ax = plt.subplots(figsize=(DOUBLE, 4.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
EDGE = "#555555"
def box(x, y, title, body, fc, lw=0.6):
    return ax.text(x, y, f"{title}\n{body}", ha="center", va="center", fontsize=6.1, linespacing=1.4,
                   transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.6", fc=fc, ec=EDGE, lw=lw))
A = box(0.17, 0.86, "Public Kaggle data", "Kermany: pediatric CXR (Guangzhou)\nRSNA: adult CXR with radiologist boxes"
        + ("\nVinDr-CXR: adult, Vietnam (test only)" if HAVE_V else ""), "#dbe9fb")
B = box(0.50, 0.86, "Curation", "leakage audit · patient-level splits\nlung/heart segmentation + QC\nlung-field noise spectrum (β)", "#dbe9fb")
C = box(0.83, 0.86, "Model zoo (identical protocol)",
        f"{len(ARCHS)} architectures × 2 training populations\n× {len(CFG['SEEDS'])} seed{'s' if len(CFG['SEEDS']) > 1 else ''}"
        f" = {len(GRID)} trained models", "#fde3d4")
D = box(0.17, 0.50, "Conventional evaluation", "crossed in-domain / external AUC" + ("\n+ third site (VinDr-CXR)" if HAVE_V else "")
        + "\nDeLong · Friedman–Nemenyi\ncalibration · subgroups", "#e2f5ee")
E = box(0.50, 0.50, "Machine psychophysics", "size × contrast × morphology × zone\n2AFC · d′ thresholds · C–D curves\n"
        "real lesions: transplant, removal, box swap\nhuman ref.: radiologist C–D, CHO", "#fff1cc", lw=1.1)
G = box(0.83, 0.50, "Explainability with ground truth", "Grad-CAM vs radiologist boxes\nand exact synthetic support\n"
        "chance · resolution ceiling\nΔ-CAM · causal removal check", "#efe9fb", lw=1.1)
S = box(0.50, 0.13, "Synthesis and deployment guidance", "Does PSI on target-site normal radiographs predict cross-population" + (" and third-site" if HAVE_V else "")
        + " AUC\nbetter than in-domain AUC? · efficiency frontier (CPU latency, GFLOPs)", "#e2f5ee")
fig.canvas.draw(); inv = ax.transAxes.inverted()
def ext(t):
    (x0, y0), (x1, y1) = inv.transform(t.get_bbox_patch().get_window_extent())
    return x0, y0, x1, y1
def line(x0, y0, x1, y1, head=False):
    if head:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=EDGE, shrinkA=0, shrinkB=1))
    else:
        ax.plot([x0, x1], [y0, y1], color=EDGE, lw=0.7, transform=ax.transAxes, solid_capstyle="butt")
for s_, t_ in ((A, B), (B, C)):
    line(ext(s_)[2], 0.86, ext(t_)[0], 0.86, head=True)
xs3 = (0.17, 0.50, 0.83)
bus1 = (ext(C)[1] + max(ext(t)[3] for t in (D, E, G))) / 2
line(0.83, ext(C)[1], 0.83, bus1); line(0.17, bus1, 0.83, bus1)
for x_, t_ in zip(xs3, (D, E, G)):
    line(x_, bus1, x_, ext(t_)[3], head=True)
bus2 = (min(ext(t)[1] for t in (D, E, G)) + ext(S)[3]) / 2
for x_, t_ in zip(xs3, (D, E, G)):
    line(x_, ext(t_)[1], x_, bus2)
line(0.17, bus2, 0.83, bus2); line(0.50, bus2, 0.50, ext(S)[3], head=True)
savefig(fig, "F1_study_design", "Study design. A standardized, leakage-audited model zoo trained on pediatric or adult "
        "radiographs is evaluated conventionally" + (", including a third external site," if HAVE_V else "") + " and as a set of "
        "psychophysical observers on hybrid images whose validity is checked against real radiologist-boxed opacities "
        "(transplant, density removal and whole-box replacement), human contrast–detail data and a model observer; the "
        "two contributions specific to "
        "this study are outlined in bold.")

# %%
#@title 31 · Reporting checklist (CLAIM 2024 / TRIPOD+AI key items) and results summary
checklist = pd.DataFrame([
    ("Study design & aims stated; hypotheses pre-specified", "Analysis header (H1–H6)"),
    ("Data sources, inclusion/exclusion, population characteristics", "Cells 5, 10 (Table 1)"),
    ("Data partitions at patient level; independence of test sets", "Cell 5; leakage audit cell 7 (Table 2)"),
    ("Reference standard / label definitions and their limitations", "Data section; Table 11 (label-definition confounder)"),
    ("Preprocessing and anatomical segmentation (with QC)", "Cells 6, 8"),
    ("Model architectures, initialisation, training details, hyper-parameters", "Cells 1, 13, 14 (Table 5)"),
    ("Handling of class imbalance", "Cell 14 (class-weighted BCE)"),
    ("Evaluation metrics with uncertainty (CI, multiple seeds)", "Cells 22–23 (Tables 6–9)"),
    ("Statistical comparison of models (DeLong, Friedman/Nemenyi, Holm)", "Cells 23–24 (Table 6, Figure 8)"),
    ("External validation on an independent population", "Crossed design (Tables 6, 9; Figures 6–7)"
     + ("; third site VinDr-CXR (Table 18, Figure 22)" if HAVE_V else "")),
    ("Validity of synthetic stimuli against real lesions", "Tables 19–20, Figure 23; S_contrast_anchors"),
    ("Calibration and operating-point transfer", "Tables 8–9, Figure 9"),
    ("Subgroup / fairness analysis", "Table 10, Figure 19"),
    ("Failure analysis and shortcut assessment", "Tables 3, 11, 13; Figures 3, 14, 20"),
    ("Explainability with quantitative validation", "Tables 16, S16b; Figures 17, 24 (chance, ceiling, Δ-CAM, causal)"),
    ("Comparison with human performance", "Table 21, Figure 25 (published radiologist C–D data; Hotelling observer)"),
    ("Computational cost / deployability", "Table 5, Figure 18"),
    ("Reproducibility: code, seeds, environment manifest, split files", "reproducibility_manifest.json, cache/meta.csv"),
    ("Use of AI assistance disclosed (JCCE policy: Methods section)", "Add a statement to the manuscript Methods"),
], columns=["Reporting item", "Where addressed"])
save_table(checklist, "T17_reporting_checklist", "Mapping of key CLAIM 2024 / TRIPOD+AI reporting items to this study.")

def _best(d, role):
    s = {a: np.mean(met(d, a, role, "auc")) for a in ARCHS}; a = max(s, key=s.get); return ARCH_LABEL[a], s[a], min(s.values())
lines = [f"# Results summary ({PROFILE} profile, generated {datetime.date.today()})", ""]
for d in DIRECTIONS:
    bi, vi, wi = _best(d, "in-domain"); be, ve, we = _best(d, "external")
    gap = np.mean([np.mean(met(d, a, "in-domain", "auc") - met(d, a, "external", "auc")) for a in ARCHS])
    lines.append(f"- **{POP_LABEL[d]}-trained**: in-domain AUC {wi:.3f}–{vi:.3f} (best {bi}); external AUC "
                 f"{we:.3f}–{ve:.3f} (best {be}); mean ΔAUC {gap:.3f}.")
lines.append(f"- Anatomical noise exponent β: pediatric {BETA['K']:.2f}, adult {BETA['R']:.2f} "
             f"(theory C–D slopes {(BETA['K'] - 2) / 2:.2f} / {(BETA['R'] - 2) / 2:.2f}).")
lines.append(f"- Physical contrast limit (airless lung): pediatric c ≤ {C_PHYS['K']:.3f}, adult c ≤ {C_PHYS['R']:.3f}; "
             f"unpaired criterion d′ = {PSY_DPRIME_CRIT:g} (PC = {PC_DPRIME:.3f}), paired criterion PC = {PC_PAIRED}.")
def _med(v):
    """Median and count of the finite values, as text ('–' if none)."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"{np.median(v):.2f} (n = {len(v)})" if len(v) else "– (n = 0)"
for d in DIRECTIONS:
    for pop in ("K", "R"):
        Es = [PSY_ENS[(d, a, pop)] for a in ARCHS]; ok = [E for E in Es if E["fit"][jc] is not None]
        opt_n = pd.Series([E["opt"][jc] for E in ok], dtype=float).value_counts().sort_index()
        opt_sizes = ", ".join(f"{s:g} ({n}/{len(ok)})" for s, n in opt_n.items()) or "–"
        lines.append(f"- C–D curve, {POP_LABEL[d]}-trained on {'pediatric' if pop == 'K' else 'adult'} backgrounds: "
                     f"estimable for {len(ok)}/{len(Es)} observers; most detectable size {opt_sizes}; median slope below "
                     f"{_med([E['slope_below'][jc] for E in ok])}, above {_med([E['slope_above'][jc] for E in ok])} "
                     f"(signal-energy limit −1; anatomical noise {(BETA[pop] - 2) / 2:.2f}; no 'above' slope when the "
                     "optimum is the largest focal size).")
for d in DIRECTIONS:
    for pop in ("K", "R"):
        Es = [PSY_ENS[(d, a, pop)] for a in ARCHS]
        fl = [E["flag"][mid, jc] for E in Es]; flp = [E["flag_p"][mid, jc] for E in Es]
        sub = PSY_RUN[(PSY_RUN.direction == d) & (PSY_RUN.bg == pop)]
        ext = {cond: np.nanmedian([_nanmax_phys(ext_curve(E, cond), pop) for E in Es]) for cond, *_ in EXT}
        lines.append(f"- {POP_LABEL[d]}-trained on {'pediatric' if pop == 'K' else 'adult'} backgrounds: d′ = {PSY_DPRIME_CRIT:g} "
                     f"threshold reached at physical c by {fl.count('ok') + fl.count('below')}/{len(ARCHS)} models (unpaired), "
                     f"paired PC 0.75 by {flp.count('ok') + flp.count('below')}/{len(ARCHS)}; median PSI {sub.psi.median():.3f}, "
                     f"paired {sub.psi_bke.median():.3f}; tuning peak c median {np.median([E['peak_c'] for E in Es]):g}, "
                     f"PC drop to c = {PSY_CONTRASTS[-1]:g} median {np.nanmedian([E['drop'] for E in Es]):.3f}; "
                     "median best physical PC " + ", ".join(f"{k} {v:.2f}" for k, v in ext.items()) + ".")
if "Effect" in an.columns and "partial η²" in an.columns:
    for _, r in an[an.Effect != "Residual"].iterrows():
        lines.append(f"- ANOVA {r.Effect}: F = {r.F:.2f}, p = {r.p}, partial η² = {r['partial η²']:.3f}.")
for col, lab in (("in_auc", "in-domain AUC"), ("psi_target", "PSI on target normals")):
    rho, lo, hi, p, n = spearman_ci(V[col], V.ext_auc)
    lines.append(f"- External AUC vs {lab}: Spearman ρ = {rho:.2f} [{lo:.2f}, {hi:.2f}], p = {fmt_p(p)} (n = {n}).")
for S_ in REAL_SRC:
    g = REAL_LES[REAL_LES.source == S_] if len(REAL_LES) else REAL_LES
    if len(g):
        lines.append(f"- Real {SRC_NAME[S_]} opacities (n = {len(g)}): peak-equivalent contrast {_qs(g.c_eq)} vs noise floor "
                     f"{_qs(g.c_eq_sham)}; net box density Δ {_qs(g.dens)}; above the floor's 95th percentile in "
                     f"{np.mean(g.dens > np.nanpercentile(g.dens_null, 95)):.2f}; box size {_qs(g.size_rel)} hemithorax widths.")
if len(EQ):
    for d in DIRECTIONS:
        g = EQ[(EQ.source == "all") & (EQ.direction == d) & (EQ.k == 1.0)]
        lines.append(f"- Transplants at ×1, {POP_LABEL[d]}-trained: median PC real {g.pc_real.median():.3f}, twin {g.pc_twin.median():.3f}, "
                     f"sham {g.pc_anat.median():.3f}; real > sham (paired) {g.pc_real_vs_anat.median():.3f}.")
if len(EQ):
    for d in DIRECTIONS:
        g = EQ[(EQ.source == "all") & (EQ.direction == d)]
        lines.append(f"- Transplanted real opacity vs synthetic twin, {POP_LABEL[d]}-trained: median PC {g.pc_real.median():.3f} vs "
                     f"{g.pc_twin.median():.3f}; CCC {ccc(g.pc_real, g.pc_twin):.2f}; mean Δ {(g.pc_real - g.pc_twin).mean():+.3f}.")
if len(RMV):
    for d in DIRECTIONS:
        for S_ in REAL_SRC:
            g = RMV[(RMV.direction == d) & (RMV.source == S_)]
            if len(g):
                box_ = "auc_box" in g and g.auc_box.notna().any()
                lines.append(f"- Boxed opacity ({SRC_NAME[S_]}), {POP_LABEL[d]}-trained: AUC {g.auc_orig.median():.3f} → "
                             f"{g.auc_removed.median():.3f} after density-matched removal of its smooth excess density"
                             + (f" → {g.auc_box.median():.3f} after replacing the whole box with normal anatomy" if box_ else "")
                             + f"; median share of above-chance AUC lost {g.share.median():.2f}"
                             + (f" (density) and {g.share_box.median():.2f} (whole box)" if box_ else "") + ".")
    if len(CONV_REAL):
        # PSI on one site's backgrounds vs the share of AUC lost on that site's real lesions, within each training
        # population (pooling the two populations would mix their different PSI and reliance levels)
        for col, what in (("share", "density removal"), ("share_box", "whole-box replacement")):
            parts = []
            for S_ in REAL_SRC:
                for d in DIRECTIONS:
                    g = CONV_REAL[(CONV_REAL.source == S_) & (CONV_REAL.direction == d)].dropna(subset=["psi", col])
                    if len(g) >= 4:
                        r_ = spearman_ci(g.psi, g[col])
                        parts.append(f"{SRC_NAME[S_]}, {POP_LABEL[d]}-trained ρ = {r_[0]:.2f} [{r_[1]:.2f}, {r_[2]:.2f}]")
            if parts:
                lines.append(f"- Synthetic PSI (same site's backgrounds) vs share of AUC lost by {what}, within training "
                             f"population: " + "; ".join(parts) + ".")
if "PSI_REAL" in globals() and len(PSI_REAL):
    lines.append(f"- Synthetic PSI vs PC of transplanted real opacities (same backgrounds, ×1): ρ = {RHO_PSI_REAL[0]:.2f} "
                 f"[{RHO_PSI_REAL[1]:.2f}, {RHO_PSI_REAL[2]:.2f}]; within training population "
                 + ", ".join(f"{POP_LABEL[d]} {RHO_PSI_REAL_D[d][0]:.2f}" for d in DIRECTIONS) + ".")
if HAVE_V and "V_SITE" in globals() and len(V_SITE):
    for d in DIRECTIONS:
        g = V_SITE[V_SITE.direction == d]
        lines.append(f"- VinDr third site, {POP_LABEL[d]}-trained: ensemble AUC {g.auc_v.min():.3f}–{g.auc_v.max():.3f} "
                     f"(in-domain {g.auc_in.min():.3f}–{g.auc_in.max():.3f}; cross-population {g.auc_ext.min():.3f}–{g.auc_ext.max():.3f}).")
    if V.auc_v.notna().sum() >= 4:
        for col, lab in (("in_auc", "in-domain AUC"), ("psi_v", "PSI on VinDr normals")):
            for d in DIRECTIONS:
                sub = V[V.direction == d]; rho, lo, hi, p, n = spearman_ci(sub[col], sub.auc_v)
                lines.append(f"- VinDr AUC vs {lab}, {POP_LABEL[d]}-trained: ρ = {rho:.2f} [{lo:.2f}, {hi:.2f}], p = {fmt_p(p)} (n = {n}).")
if "ROB" in globals() and len(ROB):
    for tgt in TARGETS:
        for d in DIRECTIONS:
            g = ROB[(ROB.target == tgt) & (ROB.direction == d)]
            if len(g) < 9 or g.groupby("arch").size().min() < 2:
                continue
            ga = g.groupby("arch")[["psi", "auc"]].mean()
            dv = g[["psi", "auc"]] - g.groupby("arch")[["psi", "auc"]].transform("mean")
            pr_ = partial_spearman_multi(g.psi, g.auc, [g.in_auc, g.norm_mean, g.norm_sd, g.norm_fpr])
            lines.append(f"- PSI robustness, {TARGET_NAME[tgt]}, {POP_LABEL[d]}-trained: architecture means ρ = "
                         f"{stats.spearmanr(ga.psi, ga.auc)[0]:.2f} (n = {len(ga)}); within architecture ρ = "
                         f"{stats.spearmanr(dv.psi, dv.auc)[0]:.2f}; disjoint images ρ = {stats.spearmanr(g.psi, g.auc_disjoint)[0]:.2f}; "
                         f"partial | in-domain AUC and normal-score statistics ρ = {pr_[0]:.2f} (p = {fmt_p(pr_[1])}).")
if "REP" in globals():
    for d in DIRECTIONS:
        lines.append(f"- PSI on RSNA vs VinDr backgrounds, {POP_LABEL[d]}-trained: ρ = {REP[d]['rho'][0]:.2f}, CCC = {REP[d]['ccc']:.2f}.")
if len(CAMS):
    for d in DIRECTIONS:
        g = CAMS[CAMS.direction == d]; gr, gs = g[g.target == "real_R"], g[g.target == "syn_R"]
        lines.append(f"- Grad-CAM, {POP_LABEL[d]}-trained: RSNA hit {gr.hit.median():.2f} (chance {gr.chance.median():.2f}), lift "
                     f"{gr.lift.median():.2f} of ceiling {gr.ceil.median():.2f} (share {gr.lift_norm.median():.2f}); causal ρ "
                     f"{gr.rho_causal.median():.2f}; synthetic Δ-CAM lift responders {gs.dlift_resp.median():.2f} vs non-responders "
                     f"{gs.dlift_nonresp.median():.2f}.")
def _f2(v):
    """Median of the finite values with 2 decimals, '–' if there are none."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"{np.median(v):.2f}" if len(v) else "–"
for pop in BG_POPS:
    sh = CHO_SHAPE[pop]
    lines.append(f"- Hotelling observer, {POP_SHORT[pop]} backgrounds: most detectable size {sh[0]:g}"
                 f"{' (smallest tested)' if sh[1] == 0 else ''}, slopes {_f2([sh[2]])} / {_f2([sh[3]])}.")
lines.append(f"- Published human chest C–D (Ogden 2005): optimum 2.5–5.5 mm (≈ {2.5 / HEMI_MM:.3f}–{5.5 / HEMI_MM:.3f} hemithorax "
             f"widths), larger-lesion slopes {HUMAN_RANGE[0]:.2f}–{HUMAN_RANGE[1]:.2f}; networks (median of estimable): "
             + "; ".join(f"{POP_LABEL[d]}-trained on {POP_SHORT[p]} backgrounds ({int(g_.est.sum())}/{len(g_)}) optimum "
                         f"{_f2(g_[g_.est].opt)}, slope above {_f2(g_[g_.est].slope_above)}"
                         for d in DIRECTIONS for p in BG_POPS
                         for g_ in [MODEL_CD[(MODEL_CD.direction == d) & (MODEL_CD.bg == p)]] if g_.est.any()) + ".")
lines.append(f"- Real RSNA opacity contrast (earlier estimators), contralateral reference: {_qs(real_c.c_contra)}; adjacent ring: {_qs(real_c.c_ring)}.")
lines += [f"- Heart-equivalent (airless lung) contrast, {POP_LABEL[p]} normals: {_qs(HEART_C[p])}." for p in BG_POPS]
if "SIZE_STRAT_NUM" in globals() and len(SIZE_STRAT_NUM):
    lines.append("- Kermany AUC within image-width quintiles (median over architectures): " + "; ".join(
        f"{POP_LABEL[d]}-trained {g.auc.median():.3f} overall → {g.auc_strat.median():.3f} within width quintiles"
        for d, g in SIZE_STRAT_NUM.groupby("direction")) + f" (image width alone: {sw:.3f} within quintiles).")
lines.append(f"- Shortcut baselines: " + "; ".join(f"{r['Dataset']} / {r['Features (no pixels of the lungs)']}: {r['Test AUC [95% CI]']}"
                                                   for _, r in tab3.iterrows()))
lines += ["", "## Figures", *[f"- **{k}**: {v}" for k, v in sorted(FIG_CAPTIONS.items())],
          "", "## Tables", *[f"- **{k}**: {v}" for k, v in sorted(TAB_CAPTIONS.items())]]
with open(os.path.join(P["outputs"], "RESULTS_SUMMARY.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\n".join(l_ for l_ in lines if not l_.startswith("- **")))
n_fig = len(glob.glob(os.path.join(P["figs"], "*.pdf"))); n_tab = len(glob.glob(os.path.join(P["tables"], "T*.csv")))
log(f"✅ Done. {n_fig} figures and {n_tab} main tables in {P['outputs']}")
