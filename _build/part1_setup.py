# %% [markdown]
# # Machine Psychophysics of Pneumonia Detectors
# ## Contrast–detail analysis of CNNs and Vision Transformers on pediatric and adult chest X-rays
#
# **Target journal:** Journal of Computational and Cognitive Engineering (JCCE, Bon View Publishing)
#
# **Novelty in one sentence.** Pediatric→adult benchmarks of pneumonia detection already exist (2026). This study adds something they lack: a **psychophysical (2AFC contrast–detail) characterisation** of eight CNN / ViT / lightweight / CXR-pretrained detectors, built from *hybrid images*. Each hybrid image is a real pediatric or adult radiograph with a physically motivated synthetic opacity of known size, contrast, morphology and location. The analysis yields four results:
# 1. Each architecture's detection thresholds and contrast–detail slope, tested against anatomical-noise theory (Burgess et al., 2001).
# 2. Anatomical blind spots, including the retrocardiac zone, and how strongly each model responds to densities outside the lungs.
# 3. Whether detectability depends on the training population or on the background population (a fully crossed 2×2 design).
# 4. Whether psychophysical sensitivity, measured only on *normal* target images, predicts real cross-population AUC.
#
# Three validation layers tie the synthetic stimuli to real disease and to human readers:
# - **Real lesions.** Real RSNA and VinDr opacities are extracted (Beer–Lambert inversion against a local background) and then:
#   - transplanted into the same normal backgrounds, next to synthetic "twins" of matched size, density and position;
#   - digitally removed from the original radiographs, with sham removals as controls.
# - **Third external site.** VinDr-CXR (Vietnam, three radiologists per image) is used for external AUC, specificity against other abnormalities, Grad-CAM against boxes, and psychophysics on a third background population.
# - **Human reference.** Published radiologist contrast–detail results, plus an anthropomorphic channelized Hotelling observer run on the identical hybrid images.
#
# Standard Q1 elements are also included: leakage audit, patient-level splits, external validation in both directions on identical test sets, 3 seeds, bootstrap CIs, DeLong, Friedman/Nemenyi, calibration, threshold transfer, subgroup analysis (view, sex, age), confounder analysis, Grad-CAM with real *and* ground-truth synthetic lesions (with chance, resolution-ceiling and causal controls), edge-efficiency benchmarking, and a reporting checklist.
#
# ---
# ### How to run on free Colab (resumable)
# 1. Select **Runtime ▸ Change runtime type ▸ T4 GPU**.
# 2. Give the notebook your Kaggle credentials in **one** of three ways:
#    - Colab **Secrets** (key icon): `KAGGLE_USERNAME` + `KAGGLE_KEY`, or a new-style `KAGGLE_API_TOKEN`
#    - `kaggle.json` in `MyDrive/`
#    - upload `kaggle.json` when prompted
# 3. **Accept the competition rules** once, on the Kaggle account whose key you use. Without this the download returns HTTP 403:
#    - RSNA: <https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules>
#    - VinBigData (third external dataset, VinDr-CXR): <https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/rules>
#
#    If the VinBigData rules are not accepted, the notebook warns and continues without the third dataset.
# 4. **Runtime ▸ Run all.**
#
# If Colab disconnects, reconnect and run **Run all** again. All state lives in `MyDrive/PneumoPsychophysics_JCCE/`:
# - Downloads, preprocessing and segmentation are sharded and skipped once done.
# - Each training run saves an atomic checkpoint every epoch and **resumes from the last epoch**.
# - Finished runs, predictions, psychophysics and Grad-CAM results are cached per model and skipped.
# - Analysis, figures and tables are rebuilt from the caches in a few minutes.
#
# **Updating from an earlier version of this notebook** needs no manual clean-up. On **Run all** the notebook checks what is on Drive:
# - checkpoints damaged by the fp16 bug of v1 (DenseNet-121-CXR) are retrained;
# - runs trained under a different profile protocol (e.g. `lite` runs when you switch to `full`) are retrained;
# - psychophysics and Grad-CAM caches built with a different stimulus design are recomputed.
#
# Everything still valid is kept.
#
# | Profile | Seeds | Approx. T4 GPU time | Use |
# |---|---|---|---|
# | `full` | 3 | ~7–9 h (spread over 2–3 sessions) | paper-grade results |
# | `lite` | 1 | ~3 h | pilot / first draft |
# | `smoke` | 1 | minutes, synthetic data | checks that the code runs end to end |
#
# Outputs (figures as PDF + 600-dpi PNG, tables as CSV + LaTeX, and `RESULTS_SUMMARY.md`) are written to `MyDrive/PneumoPsychophysics_JCCE/outputs/`.

# %%
#@title 1 · Configuration  (edit, then Runtime ▸ Run all)
import hashlib, json, os
PROFILE = "full"            # "full" | "lite" | "smoke"
PROJECT_NAME = "PneumoPsychophysics_JCCE"
EXCLUDE_NEAR_DUPLICATES = True   # drop evaluation images that are near-duplicates of training images
NEAR_DUP_THRESHOLD = 0.98        # Pearson r between high-pass 64x64 thumbnails (≈1 for copies, low for different patients)
GLOBAL_SEED = 2026
# Third external dataset (VinDr-CXR, Vietnam; needs the VinBigData competition rules accepted on Kaggle).
USE_VINDR = os.environ.get("PNEUMO_SKIP_VINDR") != "1"

PROFILES = {
    "full":  dict(SEEDS=[0, 1, 2], MAX_EPOCHS=20, MIN_EPOCHS=6, PATIENCE=5, BATCH=32, N_BOOT=2000,
                  PSY_N_BG=200, CAM_N=300, V_MAX_NORMAL=3000, V_MAX_NN=1000, PSY_N_BG_V=100, REAL_N=300, SMOKE=False),
    "lite":  dict(SEEDS=[0], MAX_EPOCHS=15, MIN_EPOCHS=5, PATIENCE=4, BATCH=32, N_BOOT=1000,
                  PSY_N_BG=150, CAM_N=200, V_MAX_NORMAL=1500, V_MAX_NN=500, PSY_N_BG_V=60, REAL_N=200, SMOKE=False),
    "smoke": dict(SEEDS=[0], MAX_EPOCHS=2, MIN_EPOCHS=1, PATIENCE=1, BATCH=8, N_BOOT=40,
                  PSY_N_BG=8, CAM_N=6, V_MAX_NORMAL=20, V_MAX_NN=10, PSY_N_BG_V=6, REAL_N=6, SMOKE=True),
}
CFG = dict(PROFILES[PROFILE])
SMOKE = CFG["SMOKE"]

# ---- Model zoo (all ImageNet-pretrained except the CheXpert-pretrained TorchXRayVision DenseNet) ----
# The xrv "chex" weights were trained on CheXpert only, so they never saw RSNA/NIH or Kermany images.
# (The popular "all" weights include RSNA and would contaminate the external test.)
ARCH_SPECS = {
    "resnet50":     dict(label="ResNet-50",        kind="timm", name="resnet50.a1_in1k",                     family="CNN"),
    "densenet121":  dict(label="DenseNet-121",     kind="timm", name="densenet121.tv_in1k",                  family="CNN"),
    "densenet_cxr": dict(label="DenseNet-121-CXR", kind="xrv",  name="densenet121-res224-chex",              family="CNN (CXR-pretrained)"),
    "effnet_b0":    dict(label="EfficientNet-B0",  kind="timm", name="efficientnet_b0.ra_in1k",              family="Lightweight CNN"),
    "mobilenet_v3": dict(label="MobileNetV3-L",    kind="timm", name="mobilenetv3_large_100.ra_in1k",        family="Lightweight CNN"),
    "convnext_t":   dict(label="ConvNeXt-T",       kind="timm", name="convnext_tiny.fb_in1k",                family="Modern CNN"),
    "deit_s":       dict(label="DeiT-S",           kind="timm", name="deit_small_patch16_224.fb_in1k",       family="ViT", cam="vit"),
    "swin_t":       dict(label="Swin-T",           kind="timm", name="swin_tiny_patch4_window7_224.ms_in1k", family="Hierarchical ViT"),
}
ARCHS = list(ARCH_SPECS)
DIRECTIONS = ["K", "R"]   # K = train on pediatric Kermany; R = train on adult RSNA (size-matched)
POP_LABEL = {"K": "Pediatric (Kermany)", "R": "Adult (RSNA)", "V": "Adult (VinDr, Vietnam)"}   # V: test-only third site

# ---- Training protocol (identical for every architecture) ----
IMG_CACHE = 256          # cached resolution
IMG = 224                # network input
LR = 1e-4
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 1
GRAD_CLIP = 1.0
# GPU augmentation (no horizontal flips: laterality matters for the anatomical analyses)
AUG = dict(rot_deg=10.0, scale=(0.90, 1.10), translate=0.05, brightness=0.08, contrast=(0.90, 1.10), gamma=(0.80, 1.25))
# A finished run is reused only if it was trained with exactly this protocol (otherwise it is retrained)
TRAIN_PROTOCOL = dict(MAX_EPOCHS=CFG["MAX_EPOCHS"], MIN_EPOCHS=CFG["MIN_EPOCHS"], PATIENCE=CFG["PATIENCE"], BATCH=CFG["BATCH"],
                      LR=LR, WEIGHT_DECAY=WEIGHT_DECAY, WARMUP_EPOCHS=WARMUP_EPOCHS, GRAD_CLIP=GRAD_CLIP, AUG=AUG, IMG=IMG)

# ---- Psychophysics design ----
# Contrast c is the peak attenuation fraction of the Beer–Lambert transmission model. Cell 17 measures, per image, the
# contrast of an airless (fully consolidated) lung = heart-equivalent density (pilot: ≈0.46 pediatric, ≈0.51 adult).
# Contrasts up to that value are physically possible and form the analysis range; 0.55 and 0.75 are deliberately
# super-physical and only used to show how the response changes beyond the physical range (a "tuning" check).
# Focal lesions are centred in lung that is not covered by the heart; the retrocardiac zone is tested separately.
PSY_SIZES = [0.15, 0.25, 0.35, 0.50, 0.70, 1.00]                          # diameter / hemithorax width (1.0 ≈ whole-lung consolidation)
PSY_CONTRASTS = [0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40, 0.55, 0.75]    # log-spaced, ≈ ×1.5 per step
PSY_MORPHS = ["consolidation", "interstitial"]
PSY_DIFFUSE = True                        # extra condition: diffuse bilateral patchy opacification (viral / atypical pattern)
PSY_LOC_SIZE = 0.35
PSY_LOC_CONTRASTS = [0.27, 0.40]          # physical contrasts near the response peak, where zones can differ
PSY_OUT_CONTRASTS = [0.18, 0.40, 0.75]    # must be on the grid: in-lung PC at the same (size, c) is the comparison
PSY_DPRIME_CRIT = 0.5                     # detection criterion d' = 0.5 (unpaired 2AFC PC ≈ 0.64); see the analysis notes
ZONES = ["R-upper", "R-middle", "R-lower", "L-upper", "L-middle", "L-lower", "Retrocardiac"]
CAM_SYN_SIZE, CAM_SYN_CONTRAST = 0.50, 0.40                                # physical density near the response peak
if SMOKE:
    PSY_SIZES, PSY_CONTRASTS, PSY_LOC_CONTRASTS, PSY_OUT_CONTRASTS = [0.25, 0.35, 1.00], [0.05, 0.27, 0.75], [0.27], [0.75]
    CAM_SYN_SIZE, CAM_SYN_CONTRAST = 0.35, 0.27
assert PSY_LOC_SIZE in PSY_SIZES and CAM_SYN_SIZE in PSY_SIZES and CAM_SYN_CONTRAST in PSY_CONTRASTS
assert all(c in PSY_CONTRASTS for c in PSY_OUT_CONTRASTS)
# Fingerprints: cached results are recomputed automatically when the design or the training protocol changes
PSY_DESIGN_FP = hashlib.md5(json.dumps(["v3-open-lung", PSY_SIZES, PSY_CONTRASTS, PSY_MORPHS, PSY_DIFFUSE, PSY_LOC_SIZE,
                                        PSY_LOC_CONTRASTS, PSY_OUT_CONTRASTS, ZONES, CFG["PSY_N_BG"]]).encode()).hexdigest()[:10]
# Third background population (VinDr normals): contrast–detail and diffuse conditions only (no zones / extra-pulmonary)
PSY_V_FP = hashlib.md5(json.dumps(["v1-vindr", PSY_SIZES, PSY_CONTRASTS, PSY_MORPHS, PSY_DIFFUSE,
                                   CFG["PSY_N_BG_V"]]).encode()).hexdigest()[:10]

# ---- Real-lesion validation (cells 17b, 19b) ----
# Real opacities are extracted from radiologist boxes by inverting the same Beer–Lambert model against a smooth local
# background, then (i) removed from their radiograph (counterfactual, with sham removals in normal lungs as control) and
# (ii) transplanted into the psychophysics backgrounds at density multiples REAL_K, next to a synthetic "twin" of
# matched size, density and position.
REAL_K = [0.5, 1.0, 2.0]
# REAL_FP and CAM_FP (the real-lesion and Grad-CAM cache keys) are set in cell 8b, once it is known whether VinDr loaded.

print(f"PROFILE={PROFILE}  seeds={CFG['SEEDS']}  archs={len(ARCHS)}  directions={DIRECTIONS}")

# %%
#@title 2 · Environment, Google Drive and folders
import os, sys, subprocess, importlib

def _pip(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=False)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    _pip(["timm>=1.0.9", "torchxrayvision>=1.3.0", "pydicom>=2.4", "pylibjpeg", "pylibjpeg-libjpeg", "kaggle", "statsmodels"])

import json, time, math, re, random, shutil, glob, zipfile, hashlib, platform, warnings, datetime, io, textwrap
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import matplotlib
if not IN_COLAB:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import stats, ndimage
from scipy.optimize import curve_fit
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = f"/content/drive/MyDrive/{PROJECT_NAME}"
    LOCAL_ROOT = "/content/work"
else:
    DRIVE_ROOT = os.path.abspath(f"./_{PROJECT_NAME}_drive")
    LOCAL_ROOT = os.path.abspath(f"./_{PROJECT_NAME}_local")
if SMOKE:
    DRIVE_ROOT += "_SMOKE"
    LOCAL_ROOT += "_SMOKE"

P = {k: os.path.join(DRIVE_ROOT, k) for k in
     ["cache", "runs", "preds", "psy", "cam", "real", "eff", "state", "logs", "outputs"]}
P["figs"] = os.path.join(P["outputs"], "figures")
P["tables"] = os.path.join(P["outputs"], "tables")
P["raw"] = os.path.join(LOCAL_ROOT, "raw")
P["tmp"] = os.path.join(LOCAL_ROOT, "tmp")
for v in P.values():
    os.makedirs(v, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if not SMOKE:
        print("⚠️  No GPU detected. Select Runtime ▸ Change runtime type ▸ T4 GPU, or training will take days.")
print("Device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if AMP else "-")
print("Drive root:", DRIVE_ROOT)

# %%
#@title 3 · Utilities: logging, atomic checkpointing, stage markers, seeding
def log(msg):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(P["logs"], "run_log.txt"), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass

def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)           # rename is atomic: a disconnect never leaves a half-written checkpoint

def atomic_np_save(path, arr):
    tmp = path[:-4] + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)

def atomic_npz_save(path, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)

def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)

def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def is_done(stage):
    return os.path.exists(os.path.join(P["state"], f"{stage}.done"))

def mark_done(stage, info=None):
    save_json({"time": time.time(), "info": info}, os.path.join(P["state"], f"{stage}.done"))

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class Timer:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): log(f"{self.name} finished in {(time.time() - self.t) / 60:.1f} min")

def run_id(direction, arch, seed):
    return f"{direction}_{arch}_s{seed}"

seed_everything(GLOBAL_SEED)

# Reproducibility manifest
manifest = dict(
    profile=PROFILE, cfg=CFG, python=sys.version, platform=platform.platform(),
    torch=torch.__version__, timm=timm.__version__, numpy=np.__version__, pandas=pd.__version__,
    cuda=torch.version.cuda if torch.cuda.is_available() else None,
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    archs={k: v["name"] for k, v in ARCH_SPECS.items()}, aug=AUG, lr=LR, weight_decay=WEIGHT_DECAY,
    psy=dict(sizes=PSY_SIZES, contrasts=PSY_CONTRASTS, morphs=PSY_MORPHS, zones=ZONES),
    third_dataset="VinDr-CXR (Kaggle VinBigData)" if USE_VINDR else None, real_lesion_k=REAL_K,
)
save_json(manifest, os.path.join(P["outputs"], "reproducibility_manifest.json"))
log(f"Session started · profile={PROFILE} · device={DEVICE}")
