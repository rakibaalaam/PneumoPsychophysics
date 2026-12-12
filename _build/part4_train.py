# %% [markdown]
# ## Models and training
# Every architecture uses the same protocol:
# - single-channel 224×224 input, ImageNet (or CheXpert) initialisation, single-logit head;
# - class-weighted BCE, AdamW (lr 1e-4, wd 0.01), 1 warm-up epoch then cosine decay;
# - AMP, gradient clipping, early stopping on validation AUC.
#
# The two training populations are **size-matched**, so differences reflect the population and not the amount of data. Checkpoints are written atomically every epoch, and interrupted runs resume exactly where they stopped.

# %%
#@title 13 · Model zoo wrapper (uniform interface for timm and TorchXRayVision backbones)
class PneumoNet(nn.Module):
    def __init__(self, arch, pretrained=True):
        super().__init__()
        spec = ARCH_SPECS[arch]
        self.arch, self.kind, self.cam_mode = arch, spec["kind"], spec.get("cam", "feat")
        if self.kind == "timm":
            self.backbone = timm.create_model(spec["name"], pretrained=pretrained, num_classes=1, in_chans=1)
            self.nf = self.backbone.num_features
        else:
            import torchxrayvision as xrv
            xm = xrv.models.DenseNet(weights=spec["name"] if pretrained else None)
            self.backbone = xm.features
            self.nf = 1024
            self.head = nn.Linear(self.nf, 1)

    def norm(self, x01):
        if self.kind == "xrv":
            return x01 * 2048.0 - 1024.0          # TorchXRayVision convention [-1024, 1024]
        return (x01 - 0.449) / 0.226               # ImageNet statistics averaged over RGB

    def forward_features(self, x01):
        x = self.norm(x01)
        return self.backbone(x) if self.kind == "xrv" else self.backbone.forward_features(x)

    def forward_head(self, f):
        if self.kind == "xrv":
            return self.head(F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1))
        return self.backbone.forward_head(f)

    def forward(self, x01):
        return self.forward_head(self.forward_features(x01))

def to_batch(idx):
    x = torch.from_numpy(IMGS[np.asarray(idx)]).to(DEVICE, non_blocking=True)
    return x.unsqueeze(1).float().div_(255.0)

def resize_eval(x):
    return F.interpolate(x, size=IMG, mode="bilinear", align_corners=False, antialias=True)

def gpu_augment(x, gen):
    """Per-sample random affine + intensity jitter on the GPU (no flips)."""
    B, dev = x.shape[0], x.device
    U = lambda a, b: a + (b - a) * torch.rand(B, device=dev, generator=gen)
    ang = U(-AUG["rot_deg"], AUG["rot_deg"]) * math.pi / 180
    sc = U(*AUG["scale"])
    tx, ty = U(-AUG["translate"], AUG["translate"]) * 2, U(-AUG["translate"], AUG["translate"]) * 2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, IMG, IMG), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = U(-AUG["brightness"], AUG["brightness"]).view(B, 1, 1, 1)
    c = U(*AUG["contrast"]).view(B, 1, 1, 1)
    g = torch.exp(U(math.log(AUG["gamma"][0]), math.log(AUG["gamma"][1]))).view(B, 1, 1, 1)
    m = out.mean((2, 3), keepdim=True)
    return (((out - m) * c + m + b).clamp(1e-4, 1.0)) ** g

@torch.no_grad()
def predict_logits(model, idx, bs=128):
    model.eval(); out = []
    idx = np.asarray(idx)
    for c in range(0, len(idx), bs):
        with torch.autocast(DEVICE.type, enabled=AMP):
            out.append(model(resize_eval(to_batch(idx[c:c + bs]))).float().squeeze(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

@torch.no_grad()
def predict_tensor(model, x, bs=128):
    model.eval(); out = []
    for c in range(0, len(x), bs):
        with torch.autocast(DEVICE.type, enabled=AMP):
            out.append(model(x[c:c + bs]).float().squeeze(1).cpu())
    return torch.cat(out).numpy()

FP16_MAX = 6.0e4
def compact_state_dict(model):
    """Store learnable weights as fp16 to keep Drive small, but keep every buffer (BatchNorm running statistics)
    and any tensor outside the fp16 range in fp32. (The CheXpert DenseNet takes inputs in [-1024, 1024]; its first
    BatchNorm running_var is ~1e7 and would overflow to inf in fp16, silently breaking the saved model.)"""
    params = {n for n, _ in model.named_parameters()}
    out = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu()
        if v.is_floating_point() and k in params and v.numel() and float(v.abs().max()) < FP16_MAX:
            out[k] = v.half()
        else:
            out[k] = v
    return out

def checkpoint_ok(path):
    try:
        sd = torch.load(path, map_location="cpu")
    except Exception:
        return False
    return all(bool(torch.isfinite(v).all()) for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())

def load_best(direction, arch, seed):
    rdir = os.path.join(P["runs"], run_id(direction, arch, seed))
    model = PneumoNet(arch, pretrained=False)
    sd = torch.load(os.path.join(rdir, "best.pt"), map_location="cpu")
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        raise RuntimeError(f"{run_id(direction, arch, seed)}: non-finite tensors in best.pt ({bad[:3]}). Re-run the training cell.")
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    return model.to(DEVICE).eval()

# %%
#@title 14 · Resumable training loop
LABELS = meta.label.values.astype(np.float32)

def train_run(direction, arch, seed):
    rid = run_id(direction, arch, seed)
    rdir = os.path.join(P["runs"], rid); os.makedirs(rdir, exist_ok=True)
    done_p = os.path.join(rdir, "DONE.json")
    if os.path.exists(done_p):
        return load_json(done_p)
    seed_everything(seed * 1000 + ARCHS.index(arch))
    tr, va = COH[f"{direction}_train"], COH[f"{direction}_val"]
    ytr, yva = LABELS[tr], LABELS[va]
    model = PneumoNet(arch, pretrained=not SMOKE).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    B = CFG["BATCH"]; spe = math.ceil(len(tr) / B); total = CFG["MAX_EPOCHS"] * spe; warm = WARMUP_EPOCHS * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    pos_w = torch.tensor([(ytr == 0).sum() / max(1.0, (ytr == 1).sum())], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    st = dict(epoch=0, best_auc=-1.0, best_epoch=-1, bad=0, history=[], train_time=0.0)
    ck = os.path.join(rdir, "last.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=DEVICE, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); st = s["state"]
        log(f"↻ resuming {rid} from epoch {st['epoch']}")
    for ep in range(st["epoch"], CFG["MAX_EPOCHS"]):
        t0 = time.time(); model.train()
        g = torch.Generator(); g.manual_seed(seed * 100003 + ep)
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        gaug = torch.Generator(device=DEVICE); gaug.manual_seed(seed * 7919 + ep)
        run_loss, nb = 0.0, 0
        for b in range(spe):
            bi = perm[b * B:(b + 1) * B]
            if len(bi) < 2:
                continue
            x = gpu_augment(to_batch(bi), gaug)
            y = torch.from_numpy(LABELS[bi]).to(DEVICE)
            with torch.autocast(DEVICE.type, enabled=AMP):
                logit = model(x).squeeze(1)
            loss = crit(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item(); nb += 1
        vl = predict_logits(model, va)
        vauc = roc_auc_score(yva, vl) if len(np.unique(yva)) > 1 else 0.5
        vloss = float(F.binary_cross_entropy_with_logits(torch.tensor(vl), torch.tensor(yva)).item())
        st["train_time"] += time.time() - t0
        st["history"].append(dict(epoch=ep + 1, train_loss=run_loss / max(1, nb), val_loss=vloss, val_auc=vauc,
                                  lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        if vauc > st["best_auc"] + 1e-4:
            st.update(best_auc=vauc, best_epoch=ep + 1, bad=0)
            atomic_torch_save(compact_state_dict(model), os.path.join(rdir, "best.pt"))
        else:
            st["bad"] += 1
        st["epoch"] = ep + 1
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                               scaler=scaler.state_dict(), state=st), ck)
        log(f"{rid} ep{ep + 1:02d} loss {run_loss / max(1, nb):.4f} val_auc {vauc:.4f} best {st['best_auc']:.4f}@{st['best_epoch']} "
            f"({time.time() - t0:.0f}s)")
        if ep + 1 >= CFG["MIN_EPOCHS"] and st["bad"] >= CFG["PATIENCE"]:
            break
    info = dict(run=rid, direction=direction, arch=arch, seed=seed, best_val_auc=st["best_auc"], best_epoch=st["best_epoch"],
                epochs_run=st["epoch"], train_minutes=st["train_time"] / 60, history=st["history"],
                protocol=TRAIN_PROTOCOL, ckpt_format=2)
    save_json(info, done_p)
    if os.path.exists(ck):
        os.remove(ck)                         # keep Drive small: only best.pt is needed downstream
    del model, opt
    if AMP:
        torch.cuda.empty_cache()
    return info

GRID = [(d, a, s) for s in CFG["SEEDS"] for d in DIRECTIONS for a in ARCHS]   # seed-major: a full model zoo exists after seed 0

def invalidate_run(rid, why):
    """Delete a finished run and everything derived from it, so it is retrained and re-evaluated."""
    log(f"⟲ {rid}: {why} → retraining and re-evaluating")
    for f in [os.path.join(P["runs"], rid, n) for n in ("DONE.json", "best.pt", "last.pt")] + \
             [os.path.join(P[k], rid + ".npz") for k in ("preds", "psy", "cam")]:
        if os.path.exists(f):
            os.remove(f)

def protocol_matches(info):
    if "protocol" in info:
        return json.loads(json.dumps(info["protocol"])) == json.loads(json.dumps(TRAIN_PROTOCOL))
    # runs finished before protocols were recorded: infer from the stopping pattern in the history
    n, best = int(info["epochs_run"]), int(info["best_epoch"])
    early = n < CFG["MAX_EPOCHS"] and (n - best == CFG["PATIENCE"] and n >= CFG["MIN_EPOCHS"]
                                       or n == CFG["MIN_EPOCHS"] and n - best >= CFG["PATIENCE"])
    at_max = n == CFG["MAX_EPOCHS"] and n - best <= CFG["PATIENCE"]
    return early or at_max

def validate_finished_runs():
    for d, a, s in GRID:
        rid = run_id(d, a, s); rdir = os.path.join(P["runs"], rid); done_p = os.path.join(rdir, "DONE.json")
        if not os.path.exists(done_p):
            continue
        info = load_json(done_p)
        if not protocol_matches(info):
            invalidate_run(rid, f"trained with a different protocol than PROFILE={PROFILE}")
        elif info.get("ckpt_format") != 2:
            if checkpoint_ok(os.path.join(rdir, "best.pt")):
                info.update(protocol=TRAIN_PROTOCOL, ckpt_format=2); save_json(info, done_p)
            else:
                invalidate_run(rid, "best.pt contains non-finite values (fp16 overflow in an older notebook version)")

validate_finished_runs()
with Timer("Training grid"):
    for i, (d, a, s) in enumerate(GRID):
        if not os.path.exists(os.path.join(P["runs"], run_id(d, a, s), "DONE.json")):
            log(f"=== [{i + 1}/{len(GRID)}] training {run_id(d, a, s)} ===")
        train_run(d, a, s)
RUNS = pd.DataFrame([load_json(os.path.join(P["runs"], run_id(d, a, s), "DONE.json")) for d, a, s in GRID])
print(RUNS[["run", "best_val_auc", "best_epoch", "epochs_run", "train_minutes"]].to_string(index=False))
