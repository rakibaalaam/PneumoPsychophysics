# %%
#@title 15 · Predictions on every cohort (cached per run)
EVAL_COHORTS = ["K_val", "R_val", "K_test", "R_test", "R_test_nn", "R_ped"] + (["V_test", "V_test_nn"] if HAVE_V else [])

def eval_idx(c):
    return np.array([i for i in COH.get(c, []) if i not in EVAL_EXCLUDE], dtype=int)

EIDX = {c: eval_idx(c) for c in EVAL_COHORTS}

def predict_run(direction, arch, seed):
    """Cached per run; cohorts added later (e.g. the third site) are predicted incrementally."""
    fp = os.path.join(P["preds"], run_id(direction, arch, seed) + ".npz")
    have = dict(np.load(fp)) if os.path.exists(fp) else {}
    need = [c for c in EVAL_COHORTS if len(EIDX[c]) and (c not in have or len(have[c]) != len(EIDX[c]))]
    if not need:
        return
    model = load_best(direction, arch, seed)
    have.update({c: predict_logits(model, EIDX[c]) for c in need})
    atomic_npz_save(fp, **have)
    del model

with Timer("Prediction caching"):
    for d, a, s in GRID:
        predict_run(d, a, s)

def load_preds(direction, arch, seed):
    z = np.load(os.path.join(P["preds"], run_id(direction, arch, seed) + ".npz"))
    return {k: z[k] for k in z.files}

PRED = {(d, a, s): load_preds(d, a, s) for d, a, s in GRID}
YC = {c: LABELS[EIDX[c]] for c in EVAL_COHORTS}

# %%
#@title 16 · Edge-efficiency benchmark (parameters, GFLOPs, CPU latency, GPU throughput)
def measure_efficiency(arch):
    fp = os.path.join(P["eff"], f"{arch}.json")
    if os.path.exists(fp) and load_json(fp).get("v") == 2:
        return load_json(fp)
    from torch.utils.flop_counter import FlopCounterMode
    m = PneumoNet(arch, pretrained=False).eval()
    params = sum(p.numel() for p in m.parameters())
    x1 = torch.rand(1, 1, IMG, IMG)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x1)
    gflops = fc.get_total_flops() / 1e9
    nthreads = torch.get_num_threads(); torch.set_num_threads(min(2, os.cpu_count() or 1))   # Colab-class 2-vCPU edge proxy
    with torch.inference_mode():         # shared Colab vCPUs are noisy: long warm-up, many repeats, report median + IQR
        for _ in range(3 if SMOKE else 10):
            m(x1)
        ts = []
        for _ in range(5 if SMOKE else 60):
            t = time.perf_counter(); m(x1); ts.append((time.perf_counter() - t) * 1000)
    torch.set_num_threads(nthreads)
    thr = None
    if AMP:
        mg = m.to(DEVICE); xb = torch.rand(64, 1, IMG, IMG, device=DEVICE)
        with torch.inference_mode(), torch.autocast("cuda"):
            for _ in range(5):
                mg(xb)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(20):
                mg(xb)
            torch.cuda.synchronize(); thr = 64 * 20 / (time.perf_counter() - t)
    res = dict(arch=arch, params_m=params / 1e6, gflops=gflops, cpu_ms_median=float(np.median(ts)),
               cpu_ms_iqr=float(np.subtract(*np.percentile(ts, [75, 25]))), gpu_img_s=thr, size_mb=params * 4 / 1e6,
               cpu_threads=min(2, os.cpu_count() or 1), v=2)
    save_json(res, fp)
    return res

EFF = pd.DataFrame([measure_efficiency(a) for a in ARCHS]).set_index("arch")
print(EFF.round(2))
