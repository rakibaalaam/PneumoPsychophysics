"""Revised main-text figures, drawn only from released result tables and figures (no images, no GPU).

Usage:  python part12_revision_figures.py <results_dir> <revision_stats_dir> <out_dir> [<final_checks_dir>]
  results_dir         folder holding tables/ and figures/ of the final run (outputs_final_2026-12-09 or results/)
  revision_stats_dir  output folder of part11_revision_stats.py
  final_checks_dir    output folder of part13 (F*.csv) with models/ from part14 and part16 (M*.csv); optional
Writes Fig1_study_design, Fig2_stimuli, Fig3_contrast_detail, Fig4_predeployment, Fig5_real_opacities,
Fig6_observers (PNG at 600 dpi + PDF where vector drawing is possible).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
import matplotlib.ticker
from PIL import Image
from scipy import stats

RES, REV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FIN = sys.argv[4] if len(sys.argv) > 4 else None             # final checks (F*.csv) and models/ (M*.csv)
TAB, FIG = os.path.join(RES, "tables"), os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600, "pdf.fonttype": 42})
W = 6.5                                     # text width of the JCCE template (US Letter, 1-inch margins)
ARCHS = ["resnet50", "densenet121", "densenet_cxr", "effnet_b0", "mobilenet_v3", "convnext_t", "deit_s", "swin_t"]
LAB = dict(zip(ARCHS, ["ResNet-50", "DenseNet-121", "DenseNet-121-CXR", "EfficientNet-B0", "MobileNetV3-L",
                       "ConvNeXt-T", "DeiT-S", "Swin-T"]))
MARK = dict(zip(ARCHS, ["o", "s", "D", "^", "v", "P", "X", "*"]))
ACOL = dict(zip(ARCHS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
TCOL = {"K": "#257de0", "R": "#f47230"}           # training cohort (same blue/orange as the C-D figure)
TNAME = {"K": "Kermany-trained", "R": "RSNA-trained"}
BGM = {"K": "^", "R": "s", "V": "D"}
BGNAME = {"K": "Kermany (pediatric) backgrounds", "R": "RSNA (adult) backgrounds", "V": "VinDr-CXR (adult) backgrounds"}
INK, MUTED = "#222222", "#666666"

def save(fig, name, vector=True):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    if vector:
        fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=7.8, color=INK, pad=4)

def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)

# ------------------------------------------------------------------ Figure 1: study design
def fig1():
    fig = plt.figure(figsize=(W, 4.05)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    def box(x, y, w, h, head, body, fc, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec="#555555", lw=lw))
        ax.text(x + w / 2, y + h - 1.3, head, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=6.4, color=INK, linespacing=1.32)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555", shrinkA=0, shrinkB=0,
                                                           mutation_scale=7))
    blue, peach, green, yellow, lilac, grey = "#e3eefb", "#fde8dc", "#e2f4ec", "#fdf3d6", "#ece7fb", "#f1f1f1"
    box(1, 47, 31, 14, "Kermany (pediatric, Guangzhou)",
        "official train + val pooled (5,232)\npatient-grouped split: train 4,515, val 717\nofficial test 624 (locked; in-domain test)\nlabel: pneumonia vs normal", blue)
    box(34.5, 47, 31, 14, "RSNA challenge (adult, NIH images)",
        "adults 18–91 y; lung opacity vs normal\ntrain 4,515 (subsampled), val 1,402, test 2,803\ncontrols: other abnormality 2,278; under-18 847\nlabel: radiologist opacity boxes", blue)
    box(68, 47, 31, 14, "VinDr-CXR external (adult, Hanoi)",
        "official training partition (not the test set)\nopacity 838 (≥ 2 of 3 readers), normal 3,000\nother abnormality 1,000; 100 normals → PSI\nnever used for training or tuning", blue)
    box(14, 32.6, 72, 10.6, "Model zoo: 48 trained models",
        "8 configurations from 7 architecture families (DenseNet-121 with ImageNet or CheXpert weights)\n"
        "× 2 training cohorts (Kermany, RSNA; 4,515 images each) × 3 seeds\n"
        "one training protocol; single-channel 224 × 224 input", peach)
    for x in (16.5, 50, 83.5):
        arrow(x, 46.6, 50 + (x - 50) * 0.55, 43.6)
    box(1, 12.5, 31, 17.5, "Conventional evaluation",
        "in-domain, cross-cohort and VinDr AUC\n(seed ensembles, bootstrap CIs)\nDeLong, Friedman–Nemenyi tests\noperating points at the source-val\nYouden threshold; FPR on other\nabnormalities; cost (GFLOPs, CPU ms)", green)
    box(34.5, 12.5, 31, 17.5, "Machine psychophysics",
        "normal backgrounds: Kermany 200,\nRSNA 200, VinDr 100 (unseen)\nsynthetic lesions: size × contrast ×\nshape × zone; 2AFC PC, d′, C-D curves, PSI\nreal opacities (600): transplant,\nremoval, box replacement; CHO\n(location known and searching)", yellow, lw=1.3)
    box(68, 12.5, 31, 17.5, "Explanations vs reference annotations",
        "Grad-CAM vs radiologist boxes\nand exact synthetic lesion masks\ncontrols: chance, CAM-grid ceiling,\ndifference maps, causal score drop\nafter density-matched removal", lilac)
    for x in (16.5, 50, 83.5):
        arrow(50 + (x - 50) * 0.55, 32.2, x, 30.4)
    box(13, 0.6, 74, 8.6, "Pre-deployment question (configuration = unit: n = 8 per cohort, 3 seeds nested)",
        "Does PSI from 100 VinDr normals track VinDr AUC on the 3,738 images disjoint from those normals,\n"
        "compared with in-domain AUC and the false-positive rate on the same site's normals?", grey, lw=1.3)
    for x in (16.5, 50, 83.5):
        arrow(x, 12.1, 50 + (x - 50) * 0.5, 9.6)
    save(fig, "Fig1_study_design")

# ------------------------------------------------------------------ Figure 2: stimuli (annotate released gallery)
def fig2():
    im = Image.open(os.path.join(FIG, "F10_stimulus_gallery.png")).convert("RGB")
    X0, Y0, PW, PX, PY = 191, 203, 622, 693, 718           # panel grid of the released gallery (pixels)
    crop = im.crop((X0, Y0, X0 + 6 * PX + PW, Y0 + 3 * PY + PW)); cw, ch = crop.size   # panels only, old labels dropped
    lw_, th_ = 0.085, 0.165                                 # left label strip and top header strip (figure fractions)
    img_w = W * (1 - lw_); img_h = img_w * ch / cw; figh = img_h / (1 - th_)
    fig = plt.figure(figsize=(W, figh))
    ax = fig.add_axes([lw_, 0, 1 - lw_, 1 - th_]); ax.imshow(crop); ax.axis("off"); ax.set_xlim(0, cw); ax.set_ylim(ch, 0)
    heads = ["c = 0.08\nD = 0.5", "c = 0.18\nD = 0.5", "c = 0.40\nD = 0.5", "c = 0.75\nD = 0.5", "c = 0.75\nD = 1.0",
             "outside lungs\nc = 0.75", "diffuse bilateral\nc = 0.40"]
    for j, t in enumerate(heads):
        ax.text(j * PX + PW / 2, -40, t, ha="center", va="bottom", fontsize=6.8, color=INK, clip_on=False)
    rows_ = ["Kermany\n(pediatric)\nconsolidation", "Kermany\n(pediatric)\ninterstitial", "RSNA\n(adult)\nconsolidation",
             "RSNA\n(adult)\ninterstitial"]
    for i, t in enumerate(rows_):
        ax.text(-40, i * PY + PW / 2, t, ha="right", va="center", fontsize=6.8, color=INK, clip_on=False, linespacing=1.15)
    # columns 4-6 use c = 0.75, above the airless-lung limit of every background population: mark them
    xa, xb, yb = 3 * PX + 10, 5 * PX + PW - 10, -330
    ax.plot([xa, xb], [yb, yb], color=MUTED, lw=0.8, clip_on=False)
    for x in (xa, xb):
        ax.plot([x, x], [yb, yb + 60], color=MUTED, lw=0.8, clip_on=False)
    ax.text((xa + xb) / 2, yb - 30, "above the airless-lung limit: shown for visibility only, excluded from PSI",
            ha="center", va="bottom", fontsize=6.6, color=INK, clip_on=False)
    save(fig, "Fig2_stimuli", vector=False)

# ------------------------------------------------------------------ Figure 3: psychometric functions and C-D curves
def fig3():
    """Drawn from the seed-ensembled observers recomputed by part17_cd_figure_data.py (F8_*.csv in final_checks).
    Top: PC against contrast for a 0.35-wide consolidation, all 16 observers. Bottom: C-D curves of the RSNA-trained
    observers (no Kermany-trained observer reached d' = 0.5 at an admissible contrast on Kermany or RSNA backgrounds)."""
    P = pd.read_csv(os.path.join(FIN, "F8_ensemble_psychometric.csv"))
    CD = pd.read_csv(os.path.join(FIN, "F8_ensemble_cd_curves.csv"))
    CHO = pd.read_csv(os.path.join(FIN, "F8_cho_cd_curves.csv"))
    t4 = pd.read_csv(os.path.join(TAB, "T4_anatomical_noise.csv"))
    th = dict(zip("KRV", t4["Predicted C–D slope (β−2)/2"].astype(float)))         # Kermany, RSNA, VinDr rows in that order
    LIM = {"K": 0.455, "R": 0.521, "V": 0.627}                                     # airless-lung limits (S_contrast_anchors)
    PCRIT = float(stats.norm.cdf(0.5 / np.sqrt(2)))
    SZ = np.array([0.15, 0.25, 0.35, 0.5, 0.7]); CS = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.55, 0.75])
    TLS = {"K": (0, (6, 2)), "R": (0, (6, 2, 1, 2)), "V": (0, (5, 1.5, 1, 1.5, 1, 1.5))}
    COLT = {"K": "Kermany backgrounds", "R": "RSNA backgrounds", "V": "VinDr-CXR backgrounds"}
    fig = plt.figure(figsize=(W, 4.83))
    gs = fig.add_gridspec(2, 3, left=0.083, right=0.995, top=0.955, bottom=0.235, hspace=0.42, wspace=0.11)
    ref = {}
    for j, bg in enumerate("KRV"):
        # ---- (a)-(c): proportion correct against contrast, D = 0.35, consolidation
        ax = fig.add_subplot(gs[0, j]); ax.set_xscale("log")
        ax.axvspan(LIM[bg], 0.9, color="0.5", alpha=0.12, lw=0, zorder=0)
        for d in ("K", "R"):
            for a in ARCHS:
                q = P[(P.training == d) & (P.arch == a) & (P.bg == bg) & (P["size"] == 0.35) & (P.morph == "consolidation")]
                q = q.sort_values("contrast")
                if d == "R":
                    ax.plot(q.contrast, q.pc, color=ACOL[a], lw=0.8, marker=MARK[a], ms=2.4, zorder=3)
                else:
                    ax.plot(q.contrast, q.pc, color=ACOL[a], lw=0.75, ls=(0, (2.4, 1.3)), zorder=2)
        ax.axhline(PCRIT, color=INK, lw=0.6, zorder=1); ax.axhline(0.5, color=MUTED, lw=0.5, ls=":", zorder=1)
        ax.text(0.031, PCRIT + 0.008, "d′ = 0.5", fontsize=6.2, color=INK, va="bottom")
        ax.text(0.031, 0.492, "chance", fontsize=6.2, color=MUTED, va="top")
        if j == 0:                                    # line-style key for the training cohort, drawn in the empty corner
            for yy, ls_, lab in ((0.955, "-", "RSNA-trained"), (0.905, (0, (2.4, 1.3)), "Kermany-trained")):
                ax.plot([0.031, 0.045], [yy, yy], color="0.3", lw=0.9, ls=ls_)
                ax.text(0.049, yy, lab, fontsize=6.4, color=INK, va="center")
        ax.set_xlim(0.026, 0.86); ax.set_ylim(0.44, 1.0)
        ax.set_xticks([0.03, 0.08, 0.18, 0.4, 0.75]); ax.set_xticklabels(["0.03", "0.08", "0.18", "0.4", "0.75"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Peak contrast c (log)")
        if j == 0: ax.set_ylabel("Proportion correct (D = 0.35)")
        else: ax.set_yticklabels([])
        grid(ax, "y"); panel(ax, "abc"[j], COLT[bg])
        # ---- (d)-(f): C-D curves of the RSNA-trained observers
        ax = fig.add_subplot(gs[1, j]); ax.set_xscale("log"); ax.set_yscale("log")
        ax.axhspan(LIM[bg], 1.0, color="0.5", alpha=0.12, lw=0, zorder=0)
        ch = CHO[CHO.bg == bg].sort_values("size")
        ax.plot(ch["size"], ch.c_thr, color="0.15", lw=2.2, alpha=0.35, solid_capstyle="round", zorder=1.5)
        mins = []
        for k, a in enumerate(ARCHS):
            q = CD[(CD.training == "R") & (CD.arch == a) & (CD.bg == bg)].sort_values("size")
            if not q.fitted.iloc[0]: continue
            x = q["size"].values * np.exp((k - 3.5) * 0.012); y = q.c_thr.values
            lo = q.c_lo.values; hi = np.minimum(q.c_hi.values, 1.0); top = y > 1.0; yc = np.minimum(y, 1.0)
            ax.plot(x, yc, color=ACOL[a], lw=0.8, zorder=3)
            ok = ~top
            ax.errorbar(x[ok], y[ok], yerr=[np.clip(y[ok] - lo[ok], 0, None), np.clip(hi[ok] - y[ok], 0, None)], fmt="none",
                        ecolor=ACOL[a], elinewidth=0.5, capsize=1.1, zorder=3)
            inside = ok & (y <= LIM[bg]); ext = ok & (y > LIM[bg])
            ax.plot(x[inside], y[inside], ls="none", marker=MARK[a], ms=2.6, color=ACOL[a], zorder=4)
            ax.plot(x[ext], y[ext], ls="none", marker=MARK[a], ms=2.6, mfc="white", mec=ACOL[a], mew=0.7, zorder=4)
            ax.plot(x[top], np.full(top.sum(), 1.0), ls="none", marker="^", ms=3.4, color=ACOL[a], clip_on=False, zorder=5)
            mins.append((q.opt.iloc[0], float(y.min())))
        s0 = float(np.median([m[0] for m in mins])); c0 = float(np.exp(np.median(np.log([m[1] for m in mins]))))
        xl = SZ[SZ <= s0 + 1e-9]; xr = SZ[SZ >= s0 - 1e-9]               # both branches meet at the median optimum
        xl = np.r_[xl, s0] if xl[-1] < s0 else xl; xr = np.r_[s0, xr] if xr[0] > s0 else xr
        if len(xl) >= 2:
            ref["white"], = ax.plot(xl, c0 * (xl / s0) ** -1.0, color="k", ls=":", lw=1.0, zorder=5)
        if len(xr) >= 2:
            ref[bg], = ax.plot(xr, c0 * (xr / s0) ** th[bg], color="k", ls=TLS[bg], lw=1.1, zorder=5)
        ax.set_xlim(0.13, 0.8); ax.set_ylim(0.05, 1.0)
        ax.set_xticks(SZ); ax.set_xticklabels(["0.15", "0.25", "0.35", "0.5", "0.7"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([0.05, 0.1, 0.2, 0.3, 0.5, 1.0]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.3", "0.5", "1"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Lesion size D (hemithorax widths, log)")
        if j == 0: ax.set_ylabel("RSNA-trained: contrast\nfor d′ = 0.5 (log)")
        else: ax.set_yticklabels([])
        grid(ax); ax.set_title(f"({'def'[j]}) {COLT[bg]}", loc="left", fontsize=7.8, color=INK, pad=8)   # clears the triangles at c = 1
    h_ = [Line2D([], [], color=ACOL[a], marker=MARK[a], ms=3.0, lw=0.9) for a in ARCHS]
    l_ = [LAB[a] for a in ARCHS]
    h_ += [Line2D([], [], color="0.15", lw=2.2, alpha=0.35), Line2D([], [], color="k", ls=":", lw=1.0)]
    l_ += ["CHO, location known", "slope −1 (signal-energy limit)"]
    for bg, nm in (("R", "RSNA"), ("V", "VinDr")):
        if bg in ref:
            h_.append(ref[bg]); l_.append(f"slope (β − 2)/2 = {th[bg]:.2f}, {nm} β")
    h_ += [Patch(color="0.5", alpha=0.12), Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec="0.3", mew=0.7),
           Line2D([], [], ls="none", marker="^", ms=3.4, color="0.3")]
    l_ += ["denser than airless lung", "open: extrapolated threshold", "threshold above c = 1"]
    fig.legend(h_, l_, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, handlelength=2.4,
               columnspacing=1.3, fontsize=6.4)
    save(fig, "Fig3_contrast_detail")

# ------------------------------------------------------------------ Figure 4: pre-deployment signals
def fig4():
    rob = pd.read_csv(os.path.join(TAB, "S_psi_robustness_per_run.csv")); rob = rob[rob.target == "auc_v"]
    r1 = pd.read_csv(os.path.join(REV, "R1_psi_association_cluster.csv")); r2 = pd.read_csv(os.path.join(REV, "R2_selection_regret.csv"))
    r1 = r1[r1.target.str.startswith("VinDr")]; r2 = r2[r2.target.str.startswith("VinDr")]
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.86], hspace=0.62, wspace=3.0, left=0.1, right=0.98, top=0.95, bottom=0.17)
    specs = [("psi", "PSI on VinDr normals", "a", "PSI"),
             ("in_auc", "In-domain test AUC", "b", "In-domain AUC"),
             ("norm_fpr", "FPR on VinDr normals", "c", "False-positive rate (FPR)")]
    for j, (col, xl, let, tt) in enumerate(specs):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); grid(ax)
        for d in ["K", "R"]:
            for a in ARCHS:
                g = rob[(rob.direction == d) & (rob.arch == a)]
                ax.scatter(g[col], g.auc_disjoint, marker=MARK[a], s=9 if MARK[a] != "*" else 16, facecolor=TCOL[d],
                           edgecolor="none", alpha=0.35, zorder=2)                       # seeds
                ax.scatter(g[col].mean(), g.auc_disjoint.mean(), marker=MARK[a], s=26 if MARK[a] != "*" else 46,
                           facecolor=TCOL[d], edgecolor="#222222", linewidth=0.5, zorder=3)   # configuration mean
        if col == "norm_fpr":
            o = rob.loc[rob.norm_fpr.idxmax()]
            ax.annotate(f"{LAB[o.arch]}, one seed\n(FPR {o.norm_fpr:.2f}, AUC {o.auc_disjoint:.2f})", (o.norm_fpr, o.auc_disjoint),
                        xytext=(o.norm_fpr - 0.02, o.auc_disjoint + 0.075), ha="right", va="center", fontsize=5.8, color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1, shrinkB=2))
        ax.set_xlabel(xl); panel(ax, let, tt)
        if j == 0:
            ax.set_ylabel("VinDr AUC (images disjoint\nfrom the PSI backgrounds)")
    # (d) forest plot of rho with architecture-cluster bootstrap CI
    ax = fig.add_subplot(gs[1, 0:3]); grid(ax, "x")
    sig = [("PSI on target-site normals", "PSI"), ("In-domain test AUC", "In-domain AUC"),
           ("False-positive rate on target-site normals (sign reversed)", "FPR (sign reversed)")]
    yt, yl = [], []
    for i, (s, short) in enumerate(sig):
        for k, d in enumerate(["K", "R"]):
            row = r1[(r1.signal == s) & (r1.training == TNAME[d])].iloc[0]
            y = i * 3 + (1 - k) * 1.0
            ax.plot([row.ci_cluster_lo, row.ci_cluster_hi], [y, y], color=TCOL[d], lw=1.6, solid_capstyle="butt")
            ax.plot(row.rho_runs, y, "o", color=TCOL[d], ms=4.5, mec="white", mew=0.5, zorder=3)
            ax.text(1.12, y, f"{row.rho_runs:.2f}".replace("-", "−"), va="center", ha="right", fontsize=6.4, color=INK)
        yt.append(i * 3 + 0.5); yl.append(short)
    ax.axvline(0, color=MUTED, lw=0.6, ls=":"); ax.set_xlim(-0.65, 1.15); ax.set_xticks([-0.5, 0, 0.5, 1.0]); ax.set_yticks(yt); ax.set_yticklabels(yl)
    ax.set_ylim(-0.8, 8.0); ax.invert_yaxis(); ax.set_xlabel("Spearman ρ with VinDr AUC (95% CI, configurations resampled)")
    panel(ax, "d", "Association: 8 configurations × 3 seeds")
    # (e) selection regret
    ax = fig.add_subplot(gs[1, 3:6]); grid(ax, "x")
    sigs = sig + [("Random choice (expected)", "Random choice")]
    f4 = pd.read_csv(os.path.join(FIN, "F4_regret_bootstrap.csv")) if FIN else None
    f4name = {"PSI": "PSI", "In-domain AUC": "In-domain AUC", "FPR (sign reversed)": "FPR on normals (low is good)",
              "Random choice": "Random choice"}
    for i, (s, short) in enumerate(sigs):
        for k, d in enumerate(["K", "R"]):
            row = r2[(r2.signal == s) & (r2.training == TNAME[d])].iloc[0]
            y = i * 3 + (1 - k) * 1.0; v = row.regret_configuration_means; hi = v
            ax.barh(y, v, height=0.85, color=TCOL[d], edgecolor="white", lw=0.4)
            if f4 is not None:
                fr = f4[(f4.training == d) & (f4.signal == f4name[short])].iloc[0]
                assert abs(fr.regret - v) < 1e-9, (d, short)
                ax.plot([fr.boot_lo, fr.boot_hi], [y, y], color="#222222", lw=0.8, solid_capstyle="butt", zorder=4)
                for xe in (fr.boot_lo, fr.boot_hi):
                    ax.plot([xe, xe], [y - 0.22, y + 0.22], color="#222222", lw=0.8, zorder=4)
                hi = max(v, fr.boot_hi)
            ax.text(hi + 0.002, y, f"{v:.3f}", va="center", fontsize=6.2, color=INK)
    ax.set_yticks([i * 3 + 0.5 for i in range(len(sigs))]); ax.set_yticklabels([s[1] for s in sigs]); ax.invert_yaxis()
    ax.set_xlim(0, 0.118); ax.set_xlabel("AUC lost vs the best configuration (95% interval)")
    panel(ax, "e", "Regret when choosing 1 of 8 configurations")
    h_ = [Line2D([], [], ls="none", marker=MARK[a], ms=4 if MARK[a] != "*" else 5.5, mfc="#9a9a9a", mec="#222222", mew=0.4) for a in ARCHS]
    l_ = [LAB[a] for a in ARCHS]
    h_ += [Patch(color=TCOL["K"]), Patch(color=TCOL["R"])]; l_ += ["Kermany-trained", "RSNA-trained"]
    h_ += [Line2D([], [], ls="none", marker="o", ms=2.6, mfc="#9a9a9a", mec="none", alpha=0.5)]; l_ += ["(a–c) faint: single seeds"]
    fig.legend(h_, l_, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, handletextpad=0.4, columnspacing=1.2)
    save(fig, "Fig4_predeployment")

# ------------------------------------------------------------------ Figure 5: real opacities
def fig5():
    rt = pd.read_csv(os.path.join(TAB, "S_real_vs_twin_long.csv")); rt = rt[rt.source == "all"]
    rm = pd.read_csv(os.path.join(TAB, "S_real_removal_per_run.csv"))
    pr = pd.read_csv(os.path.join(TAB, "S_psychophysics_per_run.csv"))
    r4 = pd.read_csv(os.path.join(REV, "R4_real_twin_agreement.csv"))
    fig = plt.figure(figsize=(W, 4.62))
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.62, left=0.09, right=0.9, top=0.952, bottom=0.205)
    # (a) agreement
    ax = fig.add_subplot(gs[0, 0]); grid(ax)
    for d in ["K", "R"]:
        for bg in ["K", "R", "V"]:
            g = rt[(rt.direction == d) & (rt.bg == bg)]
            ax.scatter(g.pc_twin, g.pc_real, marker=BGM[bg], s=9, facecolor=TCOL[d], edgecolor="white", linewidth=0.3, alpha=0.85)
    ax.plot([0.45, 0.9], [0.45, 0.9], color=MUTED, lw=0.7, ls="--"); ax.set_xlim(0.47, 0.84); ax.set_ylim(0.47, 0.88)
    allr = r4[(r4.training == "all")].iloc[0]
    ttl = f"Real vs twin (CCC {allr.ccc:.2f}; Spearman ρ {allr.spearman:.2f})"
    if FIN:
        f3 = pd.read_csv(os.path.join(FIN, "F3_real_twin_clustered.csv")); f3 = f3[f3.stratum == "all lesions"]
        pooled = f3[(f3.training == "all") & (f3.background == "all")].iloc[0].ccc
        within = f3[(f3.training != "all") & (f3.background != "all")].ccc
        ttl = f"Real vs twin: CCC {pooled:.2f} pooled, {within.min():.2f}–{within.max():.2f} within"
        tx = os.path.join(FIN, "models", "M5_texture_per_run.csv")
        if os.path.exists(tx):                                    # texture-preserving extraction, measured density
            t15 = pd.read_csv(tx); t15 = t15[t15.sigma_px == 1.5]
            for d in ["K", "R"]:
                for bg in ["K", "R", "V"]:
                    g = t15[(t15.direction == d) & (t15.bg == bg)]
                    ax.scatter(g.pc_twin, g.pc_real, marker=BGM[bg], s=11, facecolor="none", edgecolor="#222222",
                               linewidth=0.45, alpha=0.8, zorder=4)
    ax.set_xlabel("PC, matched synthetic twin"); ax.set_ylabel("PC, transplanted real opacity")
    panel(ax, "a", ttl)
    # (b) Bland-Altman
    ax = fig.add_subplot(gs[0, 1]); grid(ax)
    m_ = (rt.pc_real + rt.pc_twin) / 2; d_ = rt.pc_real - rt.pc_twin
    for d in ["K", "R"]:
        for bg in ["K", "R", "V"]:
            s = (rt.direction == d) & (rt.bg == bg)
            ax.scatter(m_[s], d_[s], marker=BGM[bg], s=9, facecolor=TCOL[d], edgecolor="white", linewidth=0.3, alpha=0.85)
    for v, ls in [(allr.mean_diff, "-"), (allr.loa_lo, "--"), (allr.loa_hi, "--")]:
        ax.axhline(v, color=INK, lw=0.7, ls=ls)
    ax.axhline(0, color=MUTED, lw=0.5, ls=":")
    for v, t in [(allr.mean_diff, f"bias\n{allr.mean_diff:+.3f}"), (allr.loa_hi, f"+1.96 SD\n{allr.loa_hi:+.3f}"),
                 (allr.loa_lo, f"−1.96 SD\n{allr.loa_lo:+.3f}".replace("-", "−"))]:
        ax.text(1.02, v, t, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.0, color=INK, clip_on=False)
    ax.set_xlim(0.47, 0.84); ax.set_ylim(-0.045, 0.085)
    ax.set_xlabel("Mean PC of real and twin"); ax.set_ylabel("PC real − PC twin"); panel(ax, "b", "Bland–Altman agreement")
    # (c) removal on RSNA boxes
    ax = fig.add_subplot(gs[1, 0]); grid(ax, "x")
    g = rm[rm.source == "R"].groupby(["direction", "arch"])[["auc_orig", "auc_removed", "auc_box"]].mean()
    for i, a in enumerate(ARCHS):
        for k, d in enumerate(["K", "R"]):
            o, rmv, bx = g.loc[(d, a)]
            y = i + (k - 0.5) * 0.34
            ax.plot([bx, o], [y, y], color=TCOL[d], lw=1.1, alpha=0.6)
            ax.plot(o, y, "o", color=TCOL[d], ms=3.6, mec="white", mew=0.3)
            ax.plot(rmv, y, "o", mfc="white", mec=TCOL[d], ms=3.6, mew=0.8)
            ax.plot(bx, y, "x", color=TCOL[d], ms=3.8, mew=1.0)
    ax.set_yticks(range(len(ARCHS))); ax.set_yticklabels([LAB[a] for a in ARCHS]); ax.invert_yaxis()
    ax.set_xlim(0.74, 1.0); ax.set_xlabel("AUC, RSNA boxed positives vs normals"); panel(ax, "c", "Editing the annotated box")
    leg = [Line2D([], [], ls="none", marker="o", color="#777777", ms=3.6), Line2D([], [], ls="none", marker="o", mfc="white", mec="#777777", ms=3.6),
           Line2D([], [], ls="none", marker="x", color="#777777", ms=3.8)]

    # (d) PSI vs real PC
    ax = fig.add_subplot(gs[1, 1]); grid(ax)
    x1 = rt[rt.k == 1.0].merge(pr[["direction", "arch", "seed", "bg", "psi"]], on=["direction", "arch", "seed", "bg"])
    for d in ["K", "R"]:
        for bg in ["K", "R", "V"]:
            s = x1[(x1.direction == d) & (x1.bg == bg)]
            ax.scatter(s.psi, s.pc_real, marker=BGM[bg], s=10, facecolor=TCOL[d], edgecolor="white", linewidth=0.3, alpha=0.9)
    rho = stats.spearmanr(x1.psi, x1.pc_real).correlation
    rk = stats.spearmanr(x1[x1.direction == "K"].psi, x1[x1.direction == "K"].pc_real).correlation
    rr = stats.spearmanr(x1[x1.direction == "R"].psi, x1[x1.direction == "R"].pc_real).correlation
    print(f"Fig5d rho all {rho:.2f}, Kermany-trained {rk:.2f}, RSNA-trained {rr:.2f}, n={len(x1)}")
    ax.set_xlabel("PSI, synthetic lesions (same backgrounds)"); ax.set_ylabel("PC, transplanted real opacity (×1)")
    panel(ax, "d", f"PSI vs real-opacity detection (ρ {rho:.2f})")
    h_ = [Patch(color=TCOL["K"]), Patch(color=TCOL["R"])] + [Line2D([], [], ls="none", marker=BGM[b], color="#8a8a8a", ms=4) for b in "KRV"] + leg
    l_ = ["Kermany-trained", "RSNA-trained"] + [BGNAME[b] for b in "KRV"] + ["(c) original", "(c) density-matched removal", "(c) whole-box replacement"]
    if FIN and os.path.exists(os.path.join(FIN, "models", "M5_texture_per_run.csv")):
        h_.append(Line2D([], [], ls="none", marker="s", mfc="none", mec="#222222", ms=4, mew=0.6)); l_.append("(a) open black: texture kept (σ = 1.5 px), ×1")
    fig.legend(h_, l_, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, columnspacing=1.6)
    save(fig, "Fig5_real_opacities")

# ------------------------------------------------------------------ Figure 6: observers
NX = {"slope_below": 0.26, "slope_above": 0.735, "opt": 1.72}

def fig6():
    cd = pd.read_csv(os.path.join(TAB, "S_model_cd_shape.csv"))
    rows = [("Radiologists, chest: hilar", "H", -0.26, 0.34, 0.019), ("Radiologists, chest: lung apex", "H", -0.54, 0.23, 0.027),
            ("Radiologists, chest: sub-diaphragmatic", "H", -0.53, 0.40, 0.042),
            ("Human observers, mammograms", "M", np.nan, 0.30, np.nan),
            ("Theory, Kermany β", "T", -1.0, 0.51, np.nan), ("Theory, RSNA β", "T", -1.0, 0.45, np.nan),
            ("Theory, VinDr β", "T", -1.0, 0.40, np.nan),
            ("CHO location known, Kermany bg", "C", -0.23, 0.37, 0.35), ("CHO location known, RSNA bg", "C", np.nan, 0.59, 0.15),
            ("CHO location known, VinDr bg", "C", np.nan, 0.46, 0.15)]
    if FIN:                                                   # searching CHO (part14), consolidation as for the rows above
        m1 = pd.read_csv(os.path.join(FIN, "models", "M1_search_cho.csv"))
        for b, nm in (("K", "Kermany"), ("R", "RSNA"), ("V", "VinDr")):
            kn = m1[(m1.background == b) & (m1.observer == "location-known") & (m1.morph == "consolidation")].iloc[0]
            ref = [r for r in rows if r[0] == f"CHO location known, {nm} bg"][0]
            assert abs(kn.slope_above - ref[3]) < 0.006 and abs(kn.best_size - ref[4]) < 1e-9, b   # same values as released
            sr = m1[(m1.background == b) & (m1.observer == "search") & (m1.morph == "consolidation")].iloc[0]
            rows.append((f"CHO searching, {nm} bg", "S", sr.slope_below, sr.slope_above, sr.best_size))
    nets = [(d, b) for d in ["K", "R"] for b in ["K", "R", "V"]]
    labels = [r[0] for r in rows] + [f"{TNAME[d]}, {dict(K='Kermany', R='RSNA', V='VinDr')[b]} bg" for d, b in nets]
    n = len(labels)
    fig, axes = plt.subplots(1, 3, figsize=(W, 4.9), sharey=True, gridspec_kw=dict(wspace=0.12, left=0.29, right=0.99, top=0.955, bottom=0.205))
    sty = {"H": dict(marker="*", color="k", ms=6.5), "M": dict(marker="*", mfc="white", mec="k", ms=6.5, color="k"),
           "T": dict(marker="|", color="#444444", ms=7, mew=1.4), "C": dict(marker="P", color="#333333", ms=5),
           "S": dict(marker="X", color="#7a7a7a", ms=5)}
    cols = [("slope_below", 2, "C-D slope, smaller lesions", "a", "Smaller lesions"),
            ("slope_above", 3, "C-D slope, larger lesions", "b", "Larger lesions"),
            ("opt", 4, "Hemithorax widths (log)", "c", "Most detectable size")]
    for ax, (col, ri, xl, let, tt) in zip(axes, cols):
        grid(ax, "x")
        for i, r in enumerate(rows):
            v = r[ri]
            if np.isfinite(v):
                kw = dict(sty[r[1]]); open_ = r[1] in ("C", "S") and col == "opt" and v <= 0.15
                if open_:
                    kw.update(mfc="white", mec=kw["color"])
                ax.plot(v, i, ls="none", **kw)
        for j, (d, b) in enumerate(nets):
            y = len(rows) + j; g = cd[(cd.direction == d) & (cd.bg == b) & cd.est]
            vals = g[col].dropna().values
            if len(vals):
                ax.scatter(vals, y + np.linspace(-0.18, 0.18, len(vals)), s=5, color=TCOL[d], alpha=0.45, lw=0)
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                ax.plot([q1, q3], [y, y], color=TCOL[d], lw=2.2, alpha=0.55, solid_capstyle="butt")
                ax.plot(med, y, "o", color=TCOL[d], ms=4.6, mec="white", mew=0.4)
                # n labels in a fixed column at the right edge of each panel, clear of the data
                ax.text(NX[col], y, f"n = {len(vals)}", ha="right", va="center", fontsize=5.6, color=MUTED)
        for yb in [2.5, 3.5, 6.5, len(rows) - 0.5]:
            ax.axhline(yb, color="#bbbbbb", lw=0.5)
        if col == "slope_above":
            ax.axvspan(0.23, 0.40, color="#e9e9e9", zorder=0, lw=0)
        if col == "opt":
            ax.set_xscale("log"); ax.axvspan(0.15, 1.0, color="#fbf1d9", zorder=0, lw=0)
            ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
            ax.set_xlim(0.013, 1.75)
        if col == "slope_below":
            ax.set_xlim(-1.45, 0.27); ax.axvline(0, color=MUTED, lw=0.5, ls=":")
        if col == "slope_above":
            ax.set_xlim(-0.03, 0.74)
        ax.set_xlabel(xl); panel(ax, let, tt)
    axes[0].set_yticks(range(n)); axes[0].set_yticklabels(labels); axes[0].set_ylim(n - 0.4, -0.6)
    h_ = [Line2D([], [], ls="none", **sty["H"]), Line2D([], [], ls="none", **sty["M"]), Line2D([], [], ls="none", **sty["T"]),
          Line2D([], [], ls="none", **sty["C"]), Line2D([], [], ls="none", **sty["S"]),
          Line2D([], [], ls="none", marker="P", mfc="white", mec="#333333", ms=5),
          Line2D([], [], ls="none", marker="o", color=TCOL["K"], ms=4.6), Line2D([], [], ls="none", marker="o", color=TCOL["R"], ms=4.6),
          Patch(color="#e9e9e9"), Patch(color="#fbf1d9")]
    l_ = ["radiologists, chest radiographs (published)", "observers, mammograms (published; other modality)",
          "theory: signal energy −1 (a), anatomical noise (β − 2)/2 (b)", "CHO, location known (this study)", "CHO, searching the lungs (this study)",
          "CHO optimum at smallest tested size (open)",
          "networks, Kermany-trained (median, IQR)", "networks, RSNA-trained (median, IQR)", "radiologist range, larger lesions",
          "sizes tested here (0.15–1.0)"]
    fig.legend(h_, l_, ncol=3, loc="lower center", bbox_to_anchor=(0.55, 0.0), frameon=False, columnspacing=1.2, fontsize=6.4)
    save(fig, "Fig6_observers")

ONLY = os.environ.get("FIGS_ONLY", "")                  # e.g. FIGS_ONLY=fig3 redraws one figure
for f in (fig1, fig2, fig3, fig4, fig5, fig6):
    if not ONLY or f.__name__ in ONLY.split(","):
        f(); print("done", f.__name__)
