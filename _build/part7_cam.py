# %% [markdown]
# ## Explainability with ground truth
# Grad-CAM is computed with one implementation for all architectures:
# - CNNs: on the last spatial feature map;
# - Swin: the NHWC map is permuted to NCHW first;
# - DeiT: on the patch tokens of the last block.
#
# It is scored against two targets:
# 1. **radiologist boxes** on real adult opacities (RSNA and the VinDr third site);
# 2. the **exact support of synthetic lesions**, a ground truth that real data cannot provide.
#
# Metrics:
# - pointing-game hit rate;
# - energy fraction inside the target;
# - *energy lift* (energy fraction ÷ area fraction; 1 = chance).
#
# Four controls separate "the explanation method fails" from "the model does not use the lesion":
# 1. **Chance.** The hit rate of a random point equals the target's area fraction.
# 2. **Resolution ceiling.** The lift of an oracle map that is exactly the target, pooled to the network's own CAM grid (e.g. 7×7) and upsampled in the same way. No CAM on that grid can exceed it.
# 3. **Difference-CAM on background-known-exactly pairs.** CAM(lesion image) − CAM(same radiograph without the lesion) isolates the attribution that the lesion itself adds. It is analysed against the model's score change ΔS: localisation is expected only when the model actually responds to the lesion.
# 4. **Causal test on real opacities.** The same images are used in the removal counterfactual (cell 19b), so per image the CAM energy in the box can be compared with how much deleting the boxed opacity lowers the score.

# %%
#@title 20 · Grad-CAM (architecture-agnostic) with chance, resolution-ceiling, difference-CAM and causal controls (cached)
def gradcam(model, x):
    """Returns (CAM upsampled to 224 px, logit, CAM grid size)."""
    model.eval()
    with torch.enable_grad():
        if model.cam_mode == "vit":
            store = {}
            h = model.backbone.blocks[-1].norm1.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
            logit = model(x).squeeze(1); h.remove()
            A = store["a"]; G = torch.autograd.grad(logit.sum(), A)[0]
            npt = int(getattr(model.backbone, "num_prefix_tokens", 1))
            A, G = A[:, npt:], G[:, npt:]
            s = int(round(A.shape[1] ** 0.5))
            A = A.transpose(1, 2).reshape(A.shape[0], -1, s, s); G = G.transpose(1, 2).reshape(G.shape[0], -1, s, s)
        else:
            f = model.forward_features(x)
            logit = model.forward_head(f).squeeze(1)
            G = torch.autograd.grad(logit.sum(), f)[0]; A = f
            if A.ndim == 4 and A.shape[1] != model.nf and A.shape[-1] == model.nf:      # NHWC (Swin)
                A, G = A.permute(0, 3, 1, 2), G.permute(0, 3, 1, 2)
    cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    grid = int(cam.shape[-1])
    cam = F.interpolate(cam, size=IMG, mode="bilinear", align_corners=False)[:, 0]
    return cam.detach().float(), logit.detach().float(), grid

def loc_metrics(cam, region):
    """cam (B,H,W) ≥ 0; region (B,H,W) bool. Returns hit, energy fraction, energy lift.
    A degenerate CAM (all zero after ReLU: no positive evidence anywhere) has undefined localisation and is
    returned as NaN, so it is excluded from means and reported separately as a degenerate rate (not scored as a miss)."""
    B = cam.shape[0]
    raw = cam.reshape(B, -1).sum(1); ok = raw > 1e-8
    am = cam.reshape(B, -1).argmax(1)
    hit = region.reshape(B, -1)[torch.arange(B, device=cam.device), am].float()
    energy = (cam * region).reshape(B, -1).sum(1) / raw.clamp_min(1e-8)
    area = region.reshape(B, -1).float().mean(1).clamp_min(1e-6)
    nan = torch.full_like(energy, float("nan"))
    hit, energy = torch.where(ok, hit, nan), torch.where(ok, energy, nan)
    return hit.cpu().numpy(), energy.cpu().numpy(), (energy / area).cpu().numpy()

def ceiling_lift(region, grid):
    """Lift of the best possible CAM on a grid×grid feature map: the target itself, pooled and upsampled like a CAM."""
    o = F.interpolate(F.adaptive_avg_pool2d(region.float().unsqueeze(1), grid), size=IMG, mode="bilinear",
                      align_corners=False)[:, 0].clamp_min(0)
    return loc_metrics(o, region)[2]

def box_regions(idx):
    box_m, lung_m = [], []
    for i in idx:
        box_m.append(_box_mask(_box_list224(i))); L, R, _ = masks224(i); lung_m.append(L | R)
    return torch.as_tensor(np.stack(box_m), device=DEVICE), torch.as_tensor(np.stack(lung_m), device=DEVICE)

CAM_REAL_IDX = {S_: REAL_POS[S_][:CFG["CAM_N"]] for S_ in REAL_SRC}       # the images of the removal counterfactual
CAM_REAL_REG = {S_: box_regions(v) for S_, v in CAM_REAL_IDX.items() if len(v)}
CAM_SYN_ROWS = {}
for pop in BG_POPS:
    D_ = DESIGN[pop]
    CAM_SYN_ROWS[pop] = D_[(D_.exp == "cd") & D_.valid & np.isclose(D_["size"], CAM_SYN_SIZE)
                           & np.isclose(D_.contrast, CAM_SYN_CONTRAST)]

def run_cam(direction, arch, seed, bs=32 if AMP else 8):
    fp = os.path.join(P["cam"], run_id(direction, arch, seed) + ".npz")
    if os.path.exists(fp) and _cached_fp(fp) == CAM_FP:
        return
    model = load_best(direction, arch, seed); res = {"fp": np.array(CAM_FP)}
    for S_, idx in CAM_REAL_IDX.items():
        out = {k: [] for k in ("hit", "energy", "lift", "lung_energy", "chance", "ceil")}
        for c0 in range(0, len(idx), bs):
            cam, _, grid = gradcam(model, resize_eval(to_batch(idx[c0:c0 + bs])))
            box, lung = CAM_REAL_REG[S_][0][c0:c0 + bs], CAM_REAL_REG[S_][1][c0:c0 + bs]
            h_, e_, l_ = loc_metrics(cam, box)
            for k, v in (("hit", h_), ("energy", e_), ("lift", l_), ("lung_energy", loc_metrics(cam, lung)[1]),
                         ("chance", box.reshape(len(box), -1).float().mean(1).cpu().numpy()), ("ceil", ceiling_lift(box, grid))):
                out[k].append(v)
            if c0 == 0:
                res[f"real_{S_}_examples"] = cam[:4].cpu().numpy().astype(np.float16)
        res.update({f"real_{S_}_{k}": np.concatenate(v) for k, v in out.items() if v})
        res["grid"] = np.array(grid)
    for pop in BG_POPS:
        rows = CAM_SYN_ROWS[pop]; out = {k: [] for k in ("hit", "energy", "lift", "dhit", "dlift", "dS", "chance", "ceil")}
        for c0 in range(0, len(rows), bs):
            rr = rows.iloc[c0:c0 + bs]
            stim, Lsh = render(rr, BG[pop])
            cam, lg, grid = gradcam(model, stim)
            cam0, lg0, _ = gradcam(model, BG[pop]["img"][torch.as_tensor(rr.bg.values, device=DEVICE)].unsqueeze(1))
            sup = Lsh > 0.25
            h_, e_, l_ = loc_metrics(cam, sup); dh_, _, dl_ = loc_metrics((cam - cam0).clamp_min(0), sup)
            for k, v in (("hit", h_), ("energy", e_), ("lift", l_), ("dhit", dh_), ("dlift", dl_), ("dS", (lg - lg0).cpu().numpy()),
                         ("chance", sup.reshape(len(sup), -1).float().mean(1).cpu().numpy()), ("ceil", ceiling_lift(sup, grid))):
                out[k].append(v)
            if c0 == 0:
                res[f"syn_{pop}_examples"] = cam[:4].cpu().numpy().astype(np.float16)
                res[f"syn_{pop}_dexamples"] = (cam - cam0).clamp_min(0)[:4].cpu().numpy().astype(np.float16)
        res.update({f"syn_{pop}_{k}": np.concatenate(v) for k, v in out.items() if v})
    atomic_npz_save(fp, **res)
    del model
    if AMP:
        torch.cuda.empty_cache()

with Timer("Grad-CAM"):
    for d, a, s in GRID:
        run_cam(d, a, s)
CAM = {(d, a, s): dict(np.load(os.path.join(P["cam"], run_id(d, a, s) + ".npz"))) for d, a, s in GRID}
