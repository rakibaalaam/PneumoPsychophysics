# %%
#@title 9 · Publication style, figure/table writers
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # validated categorical order
ARCH_COLOR = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(ARCHS)}
ARCH_MARK = {a: m for a, m in zip(ARCHS, ["o", "s", "D", "^", "v", "P", "X", "*"])}
ARCH_LABEL = {a: ARCH_SPECS[a]["label"] for a in ARCHS}
POP_COLOR = {"K": "#257de0", "R": "#f47230", "V": "#6a4ce2"}
SINGLE, DOUBLE = 3.5, 7.2      # inches (journal single / double column)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 4, "figure.dpi": 110, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
})
FIG_CAPTIONS = load_json(os.path.join(P["outputs"], "figure_captions.json"), {})
TAB_CAPTIONS = load_json(os.path.join(P["outputs"], "table_captions.json"), {})

def savefig(fig, name, caption):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(P["figs"], f"{name}.{ext}"), bbox_inches="tight", dpi=600 if ext == "png" else None)
    FIG_CAPTIONS[name] = caption
    save_json(FIG_CAPTIONS, os.path.join(P["outputs"], "figure_captions.json"))
    if IN_COLAB:
        plt.show()
    plt.close(fig)

from matplotlib import patheffects
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatter, LogLocator, MaxNLocator, NullFormatter

def legend_below(fig, axes=None, ncol=4, handles=None, labels=None, y=0.0, **kw):
    """One shared legend under the panels (call after tight_layout) so it never covers data."""
    if handles is None:
        seen = {}
        for ax in np.ravel(axes):
            for h, l in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(l, h)
        labels, handles = list(seen), list(seen.values())
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
                      handlelength=1.8, columnspacing=1.4, **kw)

class _PlainLogFormatter(LogFormatter):
    def _num_to_string(self, x, vmin, vmax):
        return f"{x:g}"

def plain_log(ax, axis="x", ticks=None):
    """Log axis with plain-number tick labels (0.1, 0.25, 50) instead of 2.5×10⁻¹."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    if ticks is not None:
        a.set_major_locator(FixedLocator(ticks)); a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(NullFormatter())
    else:   # matplotlib's own decade/sub-decade logic, plain numbers
        a.set_major_formatter(_PlainLogFormatter(labelOnlyBase=False))
        a.set_minor_formatter(_PlainLogFormatter(labelOnlyBase=False, minor_thresholds=(2, 0.6)))

def grid_headers(axes, col_titles, row_titles, fontsize=8):
    """Column titles on the top row, row titles on the right edge: avoids long per-panel titles colliding."""
    for ax, t in zip(axes[0], col_titles):
        ax.set_title(t, fontsize=fontsize)
    for ax, t in zip(axes[:, -1], row_titles):
        ax.annotate(t, xy=(1.04, 0.5), xycoords="axes fraction", rotation=-90, ha="left", va="center", fontsize=fontsize)

ZONE_ABBR = {"R-upper": "RU", "R-middle": "RM", "R-lower": "RL", "L-upper": "LU", "L-middle": "LM", "L-lower": "LL",
             "Retrocardiac": "RC"}

def label_points(ax, xs, ys, labels, sizes=None, fontsize=5.5):
    """Direct labels that avoid other labels AND other markers and stay inside the axes. Greedy search over 8
    directions on three rings around each marker (rings 2-3 get a thin leader line). sizes: scatter s (points²)."""
    from matplotlib.transforms import Bbox
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer(); k = fig.dpi / 72.0
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    r_pt = [math.sqrt(s) / 2 for s in (sizes if sizes is not None else [16.0] * len(xs))]
    pts = ax.transData.transform(np.c_[xs, ys])
    marks = [Bbox.from_extents(px - r * k, py - r * k, px + r * k, py + r * k) for (px, py), r in zip(pts, r_pt)]
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0)]
    placed = []

    def _overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0); h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return w * h if (w > 0 and h > 0) else 0.0

    for i, (x, y, s) in enumerate(zip(xs, ys, labels)):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        others = [m for j, m in enumerate(marks) if j != i and np.isfinite(pts[j]).all()] + placed
        best = None                                   # (cost, ring, dx, dy, d) of the least-bad candidate
        for ring, extra in enumerate((2.0, 9.0, 16.0, 26.0, 38.0)):
            for dx, dy in dirs:
                d = (r_pt[i] + extra) * (0.75 if dx and dy else 1.0)
                t = ax.annotate(s, (x, y), xytext=(dx * d, dy * d), textcoords="offset points", fontsize=fontsize,
                                ha={1: "left", -1: "right", 0: "center"}[dx], va={1: "bottom", -1: "top", 0: "center"}[dy])
                bb = t.get_window_extent(rend).expanded(1.04, 1.12); t.remove()
                out = (max(0, ax.bbox.x0 - bb.x0) + max(0, bb.x1 - ax.bbox.x1) + max(0, ax.bbox.y0 - bb.y0)
                       + max(0, bb.y1 - ax.bbox.y1)) * bb.height
                cost = sum(_overlap(bb, o) for o in others) + 4 * out + 0.01 * ring
                if best is None or cost < best[0]:
                    best = (cost, ring, dx, dy, d, bb)
            if best[0] < 0.05:                       # a free spot on this ring
                break
        _, ring, dx, dy, d, bb = best
        ax.annotate(s, (x, y), xytext=(dx * d, dy * d), textcoords="offset points", fontsize=fontsize,
                    ha={1: "left", -1: "right", 0: "center"}[dx], va={1: "bottom", -1: "top", 0: "center"}[dy],
                    arrowprops=dict(arrowstyle="-", lw=0.35, color="0.5", shrinkA=0, shrinkB=r_pt[i]) if ring else None)
        placed.append(bb)

def _tex(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$"),
                 ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("β", r"$\beta$"), ("Δ", r"$\Delta$"), ("ρ", r"$\rho$"), ("→", r"$\rightarrow$"),
                 ("∝", r"$\propto$"), ("×", r"$\times$"), ("÷", r"$\div$"), ("·", r"$\cdot$"), ("χ²", r"$\chi^2$"), ("η²", r"$\eta^2$"),
                 ("²", r"$^2$"), ("≈", r"$\approx$"), ("−", "-")]:
        s = s.replace(a, b)
    return s

def df_to_latex(df, caption, label):
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + _tex(caption) + "}", r"\label{" + label + "}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{" + "l" * 1 + "c" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(_tex(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_tex(f"{v:.3f}" if isinstance(v, (float, np.floating)) else v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)

def save_table(df, name, caption):
    df.to_csv(os.path.join(P["tables"], f"{name}.csv"), index=False)
    with open(os.path.join(P["tables"], f"{name}.tex"), "w", encoding="utf-8") as fh:
        fh.write(df_to_latex(df, caption, "tab:" + name))
    TAB_CAPTIONS[name] = caption
    save_json(TAB_CAPTIONS, os.path.join(P["outputs"], "table_captions.json"))
    try:
        from IPython.display import display
        display(df)
    except Exception:
        print(df.to_string())

def fmt_ci(m, lo, hi, d=3):
    if m is None or not np.isfinite(m):
        return "–"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"

def fmt_msd(x, d=3):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) == 0:
        return "–"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"

# %%
#@title 10 · Dataset description (Table 1) and acquisition-shortcut baseline (Table 3)
def cohort_row(c, desc):
    d = meta.loc[[i for i in COH.get(c, []) if i not in EVAL_EXCLUDE]]
    return dict(Cohort=c, Description=desc, N=len(d), Positive=int(d.label.sum()), Negative=int((d.label == 0).sum()),
                Prevalence=float(d.label.mean()) if len(d) else np.nan,
                Age=(f"{d.age.median():.0f} ({d.age.quantile(.25):.0f}–{d.age.quantile(.75):.0f})" if d.age.notna().any()
                     else ("1–5 y*" if c.startswith("K") else "adult (n/a)")),
                Female=(f"{(d.sex == 'F').mean():.2f}" if d.sex.notna().any() else "n/a"),
                AP_view=(f"{(d.view == 'AP').mean():.2f}" if d.view.notna().any() else "n/a"))
tab1 = pd.DataFrame([
    cohort_row("K_train", "Kermany training (patient-level split)"),
    cohort_row("K_val", "Kermany validation (early stopping, threshold, temperature)"),
    cohort_row("K_test", "Kermany official test (pediatric test set)"),
    cohort_row("R_train", "RSNA adult training, size-matched to K_train"),
    cohort_row("R_val", "RSNA adult validation"),
    cohort_row("R_test", "RSNA adult test (Normal vs lung opacity)"),
    cohort_row("R_test_nn", "RSNA adult 'no opacity / not normal' (confounder)"),
    cohort_row("R_ped", "RSNA pediatric (<18 y): site shift without age shift"),
] + ([cohort_row("V_test", "VinDr-CXR adult third site (normal vs opacity, ≥ 2 of 3 readers)"),
      cohort_row("V_test_nn", "VinDr-CXR other abnormality, no opacity (confounder)")] if HAVE_V else []))
save_table(tab1, "T1_datasets", "Cohorts, splits and characteristics. Kermany ages are reported by the source as 1–5 years (*). "
           "Evaluation cohorts exclude near-duplicates of training images."
           + (" VinDr-CXR (two hospitals in Hanoi, Vietnam) is a test-only third site: normals are a random sample of images "
              "that all readers called 'no finding'; age and sex are not distributed with the resized images." if HAVE_V else ""))
save_table(leak_table, "T2_leakage_audit", f"Leakage audit: evaluation images whose high-pass 64×64 thumbnail correlates ≥ {NEAR_DUP_THRESHOLD} "
           "with any training image (excluded from evaluation when EXCLUDE_NEAR_DUPLICATES=True).")

def fast_auc(y, s):
    """Mann–Whitney AUC with mid-ranks for ties (identical to sklearn, ~10× faster)."""
    y = np.asarray(y).astype(bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def auc_ci(y, s, n_boot=None, seed=0):
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    m = fast_auc(y, s)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot or CFG["N_BOOT"]):
        i = rng.integers(0, len(y), len(y))
        v = fast_auc(y[i], s[i])
        if np.isfinite(v):
            bs.append(v)
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def shortcut_baseline():
    rows, curves = [], {}
    sets = {
        "Kermany": (np.concatenate([COH["K_train"], COH["K_val"]]), COH["K_test"],
                    {"image size only (w, h, aspect)": ["orig_w", "orig_h", "aspect"],
                     "size + file size + intensity": ["orig_w", "orig_h", "aspect", "file_kb", "mean_int", "std_int"]}),
        "RSNA adult": (np.concatenate([COH["R_train"], COH["R_val"]]), COH["R_test"],
                       {"view position only (AP/PA)": ["is_ap"],
                        "view + sex + age + intensity": ["is_ap", "is_m", "age", "mean_int", "std_int"]}),
    }
    df = meta.copy()
    df["aspect"] = df.orig_w / df.orig_h; df["is_ap"] = (df.view == "AP").astype(float); df["is_m"] = (df.sex == "M").astype(float)
    for ds, (tr, te, fsets) in sets.items():
        te = np.array([i for i in te if i not in EVAL_EXCLUDE])
        for fname, cols in fsets.items():
            Xtr, ytr = df.loc[tr, cols].fillna(0).values, df.loc[tr, "label"].values
            Xte, yte = df.loc[te, cols].fillna(0).values, df.loc[te, "label"].values
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            cv = StratifiedKFold(5, shuffle=True, random_state=GLOBAL_SEED)
            cv_auc = np.mean([roc_auc_score(ytr[v], clf.fit(Xtr[t], ytr[t]).predict_proba(Xtr[v])[:, 1])
                              for t, v in cv.split(Xtr, ytr)])
            s = clf.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            m, lo, hi = auc_ci(yte, s)
            rows.append({"Dataset": ds, "Features (no pixels of the lungs)": fname, "CV AUC (train pool)": cv_auc,
                         "Test AUC [95% CI]": fmt_ci(m, lo, hi)})
            curves[(ds, fname)] = roc_curve(yte, s)[:2] + (m,)
    return pd.DataFrame(rows), curves

tab3, shortcut_curves = shortcut_baseline()
save_table(tab3, "T3_shortcut_baseline", "Acquisition-shortcut baseline: logistic regression on metadata that carries no "
           "pathology signal. High AUC means a classifier can separate classes without looking at the lungs. A cross-"
           "validated AUC far above the test AUC means the artefact exists in the training pool but not in the test split "
           "(per-feature breakdown in S_shortcut_univariate).")

# Per-feature diagnostics: which acquisition feature separates the classes, and does it behave the same in each split?
_df = meta.copy()
_df["aspect"] = _df.orig_w / _df.orig_h; _df["is_ap"] = (_df.view == "AP").astype(float)
_df["bits_per_px"] = _df.file_kb * 8192 / (_df.orig_w * _df.orig_h).clip(lower=1)
_uni = []
for ds, tr, te, feats in (("Kermany", np.concatenate([COH["K_train"], COH["K_val"]]), COH["K_test"],
                           ["orig_w", "orig_h", "aspect", "file_kb", "bits_per_px", "mean_int", "std_int"]),
                          ("RSNA adult", np.concatenate([COH["R_train"], COH["R_val"]]), COH["R_test"],
                           ["is_ap", "age", "mean_int", "std_int", "bits_per_px"])):
    te = np.array([i for i in te if i not in EVAL_EXCLUDE])
    for f_ in feats:
        if f_ not in _df.columns:
            continue
        row = {"Dataset": ds, "Feature": f_}
        for nm, ix in (("train pool", tr), ("test", te)):
            x, y = _df.loc[ix, f_].values.astype(float), _df.loc[ix, "label"].values
            ok = np.isfinite(x)
            row[f"AUC ({nm})"] = fast_auc(y[ok], x[ok])
            row[f"median neg / pos ({nm})"] = f"{np.median(x[ok & (y == 0)]):.3g} / {np.median(x[ok & (y == 1)]):.3g}"
        _uni.append(row)
pd.DataFrame(_uni).to_csv(os.path.join(P["tables"], "S_shortcut_univariate.csv"), index=False)
print(pd.DataFrame(_uni).round(3).to_string(index=False))

# %%
#@title 11 · Figure 2 (exemplars + anatomy) and Figure 3 (acquisition shortcuts)
def zone_masks(L, R, H):
    """Seven anatomical zones (patient-left lung = image right). Returns dict of boolean masks."""
    z = {}
    for side, M in (("R", R), ("L", L)):
        ys = np.nonzero(M.any(1))[0]
        if len(ys) == 0:
            for t in ("upper", "middle", "lower"):
                z[f"{side}-{t}"] = np.zeros_like(M)
            continue
        y0, y1 = ys.min(), ys.max() + 1; cut = np.linspace(y0, y1, 4).astype(int)
        rows = np.arange(M.shape[0])[:, None]
        for t, (a, b) in zip(("upper", "middle", "lower"), zip(cut[:-1], cut[1:])):
            z[f"{side}-{t}"] = M & (rows >= a) & (rows < b)
    if H.any():
        yy, xx = np.nonzero(H); cy, cx = yy.mean(), xx.mean()
        Y, X = np.mgrid[:H.shape[0], :H.shape[1]]
        z["Retrocardiac"] = H & (X > cx) & (Y > cy)               # patient-left, lower half of the cardiac shadow
    else:
        z["Retrocardiac"] = np.zeros_like(H)
    return z

def overlay(ax, i, title, boxes=True, zones=False):
    ax.imshow(IMGS[i], cmap="gray", vmin=0, vmax=255)
    if int(i) in SEG_POS:
        L, R, H = get_masks(i)
        for M, col in ((L, "#00b894"), (R, "#257de0"), (H, "#f47230")):
            if M.any():
                ax.contour(M, levels=[0.5], colors=[col], linewidths=0.8)
        if zones:
            zm = {k: M for k, M in zone_masks(L, R, H).items() if M.any()}
            pos = {k: np.array([np.nonzero(M)[1].mean(), np.nonzero(M)[0].mean()]) for k, M in zm.items()}
            bw, bh = 0.13 * L.shape[1], 0.10 * L.shape[0]        # two-letter bold label + outline, with margin
            for _ in range(60):                                   # push overlapping label boxes apart along the
                moved = False                                     # axis of smaller overlap
                for a_ in pos:
                    for b_ in pos:
                        if a_ >= b_:
                            continue
                        dx, dy = pos[b_] - pos[a_]
                        ox, oy = bw - abs(dx), bh - abs(dy)
                        if ox > 0 and oy > 0:
                            moved = True
                            if oy <= ox:
                                s = 1.0 if dy >= 0 else -1.0
                                pos[a_][1] -= s * oy / 2; pos[b_][1] += s * oy / 2
                            else:
                                s = 1.0 if dx >= 0 else -1.0
                                pos[a_][0] -= s * ox / 2; pos[b_][0] += s * ox / 2
                if not moved:
                    break
            for k, (xk, yk) in pos.items():
                ax.text(xk, yk, ZONE_ABBR.get(k, k), color="#f2a600", fontsize=5, ha="center", va="center",
                        fontweight="bold", path_effects=[patheffects.withStroke(linewidth=1.2, foreground="black")])
    if boxes:
        for b in json.loads(meta.loc[i, "boxes256"]):
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="#ec4647", lw=0.9))
    ax.set_title(title, fontsize=7); ax.axis("off")

def mask_score(i):
    """Lower = more typical segmentation: balanced, vertically aligned lungs spanning most of the chest, and a heart
    of plausible size between them in the lower half of the lung fields."""
    L, R, H = get_masks(i)
    al, ar, ah = L.sum(), R.sum(), H.sum()
    if min(al, ar, ah) == 0:
        return np.inf
    n = L.shape[0]
    (ly, lx), (ry, rx), (hy, hx) = [np.nonzero(M) for M in (L, R, H)]
    top, bot = min(ly.min(), ry.min()), max(ly.max(), ry.max())
    return (abs(math.log(al / ar)) + abs(math.log(ah / (al + ar) / 0.35))
            + (0.0 if min(lx.mean(), rx.mean()) < hx.mean() < max(lx.mean(), rx.mean()) else 2.0)
            + 2.0 * abs(math.log(max(bot - top, 1) / n / 0.65))                  # lungs span ~65% of the image height
            + 5.0 * (abs(int(ly.min()) - int(ry.min())) + abs(int(ly.max()) - int(ry.max()))) / n
            + (0.0 if hy.mean() > (top + bot) / 2 else 1.0))

def pick(c, cond, k=1, seed=0, n_cand=60):
    """Exemplar(s) with the most typical automatic masks among n_cand random QC-passed images of the class."""
    d = meta.loc[COH[c]]; d = d[cond(d) & d.qc_ok]
    cand = d.sample(min(n_cand, len(d)), random_state=seed).index.tolist()
    return sorted(cand, key=lambda i: mask_score(i) if int(i) in SEG_POS else np.inf)[:k]

ex = (pick("K_test", lambda d: d.cls == "normal") + pick("K_test", lambda d: d.cls == "bacterial") +
      pick("K_test", lambda d: d.cls == "viral") + pick("R_test", lambda d: d.label == 0) +
      pick("R_test", lambda d: d.label == 1, seed=1) + pick("R_test", lambda d: d.label == 1, seed=2))
fig, axes = plt.subplots(1, len(ex), figsize=(DOUBLE, DOUBLE / len(ex) * 1.15))
titles = ["Pediatric normal", "Pediatric bacterial", "Pediatric viral", "Adult normal", "Adult opacity", "Adult opacity"]
for ax, i, t in zip(np.atleast_1d(axes), ex, titles):
    overlay(ax, i, t, zones=(t == "Adult normal" or t == "Pediatric normal"))
savefig(fig, "F2_exemplars_anatomy", "Representative pediatric (Kermany) and adult (RSNA) radiographs with automatic "
        "anatomical masks (green: patient-left lung; blue: right lung; orange: heart), the seven psychophysics zones "
        "(R/L = patient right/left; U/M/L = upper/middle/lower third; RC = retrocardiac) and RSNA radiologist bounding "
        "boxes (red).")

fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3))
k = meta.loc[np.concatenate([COH["K_train"], COH["K_val"], COH["K_test"]])]
for lab, col, name in ((0, PALETTE[0], "Normal"), (1, PALETTE[1], "Pneumonia")):
    d = k[k.label == lab]
    axes[0].scatter(d.orig_w, d.orig_h, s=2, alpha=0.35, color=col, label=name, rasterized=True)
axes[0].set_xlabel("Original width (px)"); axes[0].set_ylabel("Original height (px)"); axes[0].set_title("a  Kermany image size by class")
axes[0].legend(markerscale=4)
r = meta.loc[np.concatenate([COH["R_train"], COH["R_val"], COH["R_test"]])]
ct = pd.crosstab(r.view, r.label, normalize="index")
axes[1].bar(np.arange(len(ct)), ct.get(1, pd.Series(0, index=ct.index)).values, color=PALETTE[1], width=0.5)
axes[1].set_xticks(np.arange(len(ct))); axes[1].set_xticklabels(ct.index); axes[1].set_ylabel("Fraction with opacity")
axes[1].set_title("b  RSNA prevalence by view"); axes[1].set_ylim(0, 1)
for n_, ((ds, fname), (fpr, tpr, m)) in enumerate(shortcut_curves.items()):
    axes[2].plot(fpr, tpr, color=PALETTE[n_ % len(PALETTE)], ls=["-", "--", "-", "--"][n_ % 4],
                 label=f"{ds}: {fname.split('(')[0].strip()} (AUC {m:.2f})")
axes[2].plot([0, 1], [0, 1], ls=":", c="grey"); axes[2].set_xlabel("1 − specificity"); axes[2].set_ylabel("Sensitivity")
axes[2].set_title("c  Metadata-only classifiers")
fig.tight_layout()
legend_below(fig, handles=axes[2].get_legend_handles_labels()[0], labels=axes[2].get_legend_handles_labels()[1], ncol=2)
savefig(fig, "F3_acquisition_shortcuts", "Acquisition shortcuts available without inspecting the lungs. (a) Original image "
        "dimensions separate Kermany classes; (b) AP (portable) view is enriched for opacity in RSNA; (c) ROC of "
        "metadata-only logistic-regression baselines on the held-out test sets (AUC in brackets).")

# %%
#@title 12 · Anatomical noise power spectrum (NPS) of pediatric vs adult lung fields — Figure 4, Table 4
def lung_nps(i, rng, n=8, ps=32):
    L, R, _ = get_masks(i); lung = L | R
    er = ndimage.binary_erosion(lung, structure=np.ones((3, 3)), iterations=ps // 2)
    ys, xs = np.nonzero(er)
    if len(ys) == 0:
        return None
    win = np.outer(np.hanning(ps), np.hanning(ps))
    yy, xx = np.mgrid[:ps, :ps]; A = np.c_[yy.ravel(), xx.ravel(), np.ones(ps * ps)]
    r = np.hypot(*(np.mgrid[:ps, :ps] - ps // 2)).astype(int)
    spec = []
    for j in rng.choice(len(ys), size=min(n, len(ys)), replace=False):
        y, x = ys[j], xs[j]
        p = IMGS[i][y - ps // 2:y + ps // 2, x - ps // 2:x + ps // 2].astype(np.float64) / 255.0
        if p.shape != (ps, ps) or not lung[y - ps // 2:y + ps // 2, x - ps // 2:x + ps // 2].all():
            continue
        p = p - (A @ np.linalg.lstsq(A, p.ravel(), rcond=None)[0]).reshape(ps, ps)   # remove planar trend
        Fp = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2 / (win ** 2).sum()
        spec.append(np.bincount(r.ravel(), Fp.ravel()) / np.bincount(r.ravel()))
    if not spec:
        return None
    return np.mean(spec, 0)[: ps // 2]

def fit_beta(spec, ps=32, lo=2, hi=8):
    f = np.arange(len(spec)) / ps
    sel = slice(lo, hi + 1)
    slope, icpt = np.polyfit(np.log10(f[sel]), np.log10(spec[sel] + 1e-12), 1)
    return -slope, icpt

NPS_PATH = os.path.join(P["cache"], "nps.csv")
if os.path.exists(NPS_PATH):
    nps = pd.read_csv(NPS_PATH)
else:
    rng = np.random.default_rng(GLOBAL_SEED); rows = []
    for pop, c in (("K", "K_test"), ("R", "R_test")):
        d = meta.loc[COH[c]]; d = d[(d.label == 0) & d.qc_ok]
        for i in d.index:
            s = lung_nps(i, rng)
            if s is not None:
                b, a = fit_beta(s)
                rows.append(dict(pop=pop, cache_idx=int(i), beta=b, log_k=a, **{f"P{j}": v for j, v in enumerate(s)}))
    nps = pd.DataFrame(rows, columns=["pop", "cache_idx", "beta", "log_k"] + [f"P{j}" for j in range(16)])
    nps.to_csv(NPS_PATH, index=False)

NPS_V_PATH = os.path.join(P["cache"], "nps_vindr.csv")
if HAVE_V:                                       # third background population, cached separately
    if os.path.exists(NPS_V_PATH):
        nps_v = pd.read_csv(NPS_V_PATH)
    else:
        rng = np.random.default_rng(GLOBAL_SEED + 1); rows = []
        d = meta.loc[COH["V_test"]]; d = d[(d.label == 0) & d.qc_ok]
        for i in d.index[:400]:
            s = lung_nps(i, rng)
            if s is not None:
                b, a = fit_beta(s)
                rows.append(dict(pop="V", cache_idx=int(i), beta=b, log_k=a, **{f"P{j}": v for j, v in enumerate(s)}))
        nps_v = pd.DataFrame(rows, columns=nps.columns); nps_v.to_csv(NPS_V_PATH, index=False)
    nps = pd.concat([nps[nps["pop"] != "V"], nps_v], ignore_index=True)
NPS_POPS = [p for p in ("K", "R", "V") if (nps["pop"] == p).any()]
print({p: int((nps["pop"] == p).sum()) for p in NPS_POPS}, "images with lung-field NPS")
BETA = {p: float(nps[nps["pop"] == p].beta.median()) if (nps["pop"] == p).any() else np.nan for p in ("K", "R", "V")}
u = stats.mannwhitneyu(nps[nps["pop"] == "K"].beta, nps[nps["pop"] == "R"].beta)     if {"K", "R"} <= set(nps["pop"]) else None
tab4 = pd.DataFrame([dict(Population=POP_LABEL[p], Images=int((nps["pop"] == p).sum()),
                          **{"β median [IQR]": f"{nps[nps['pop'] == p].beta.median():.2f} "
                                               f"[{nps[nps['pop'] == p].beta.quantile(.25):.2f}, {nps[nps['pop'] == p].beta.quantile(.75):.2f}]",
                             "Predicted C–D slope (β−2)/2": (BETA[p] - 2) / 2}) for p in NPS_POPS])
tab4["Mann–Whitney p"] = [f"{u.pvalue:.2e} (pediatric vs RSNA adult)" if u else "–"] + [""] * (len(tab4) - 1)
save_table(tab4, "T4_anatomical_noise", "Anatomical noise of normal lung fields. β is the power-law exponent of the "
           "radially averaged noise power spectrum (P(f) ∝ f^-β) of 32×32 lung patches. Anatomical-noise-limited observers are "
           "predicted to have a contrast–detail slope of (β−2)/2 (Burgess et al., 2001).")

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.75, 2.3))
f = np.arange(16) / 32
for p in NPS_POPS:
    S = nps[nps["pop"] == p][[f"P{j}" for j in range(16)]].values
    if len(S):
        med = np.median(S, 0); q1, q3 = np.percentile(S, [25, 75], 0)
        axes[0].loglog(f[1:], med[1:], color=POP_COLOR[p], label=f"{POP_LABEL[p]} β={BETA[p]:.2f}")
        axes[0].fill_between(f[1:], q1[1:], q3[1:], color=POP_COLOR[p], alpha=0.2, lw=0)
axes[0].axvspan(2 / 32, 8 / 32, color="grey", alpha=0.08, label="β fitting range"); axes[0].set_xlabel("Spatial frequency (cycles/pixel)")
axes[0].set_ylabel("NPS (a.u.)"); axes[0].legend(loc="lower left"); axes[0].set_title("a  Lung-field noise power spectra")
plain_log(axes[0], "x", ticks=[0.05, 0.1, 0.2, 0.4])
data = [nps[nps["pop"] == p].beta.values for p in NPS_POPS]
bp = axes[1].boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.2))
for patch, p in zip(bp["boxes"], NPS_POPS):
    patch.set_facecolor(POP_COLOR[p]); patch.set_alpha(0.5)
for k_, p in enumerate(NPS_POPS):
    v = data[k_]
    axes[1].scatter(np.full(len(v), k_ + 1.0) + np.random.default_rng(k_).uniform(-0.12, 0.12, len(v)), v, s=2,
                    color=POP_COLOR[p], alpha=0.35, lw=0, rasterized=True)
axes[1].set_xticks(range(1, len(NPS_POPS) + 1))
axes[1].set_xticklabels([{"K": "Pediatric\n(Kermany)", "R": "Adult\n(RSNA)", "V": "Adult\n(VinDr)"}[p] for p in NPS_POPS])
axes[1].set_ylabel("β")
axes[1].set_title("b  Power-law exponent per image")
fig.tight_layout()
savefig(fig, "F4_anatomical_noise", "Anatomical noise of normal lung fields. (a) Median (IQR band) radially averaged NPS "
        "of lung patches; the grey band marks the fitting range. (b) Per-image power-law exponent β.")
