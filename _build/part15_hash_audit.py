"""Exact-duplicate audit of the 256 x 256 image cache (complements the high-pass correlation audit of cell 7).

Usage:  python part15_hash_audit.py <drive_root> <out_dir>
MD5 of every cached pixel array. Reports, for each evaluation cohort, how many images are pixel-identical to a
training or validation image, and lists exact-duplicate groups anywhere in the cache by cohort.
(A 64-bit difference hash was also tried and rejected: at 9 x 8 pixels almost every chest radiograph lies within a few
bits of some other radiograph, so it cannot separate copies from different patients.)
"""
import glob, hashlib, os, sys
import numpy as np, pandas as pd
DRIVE, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
meta = pd.read_csv(os.path.join(DRIVE, "cache", "meta.csv"))
vm = pd.read_csv(os.path.join(DRIVE, "cache", "vindr_meta.csv"))
def md5s(prefix):
    return [hashlib.md5(x.tobytes()).hexdigest() for f in sorted(glob.glob(os.path.join(DRIVE, "cache", prefix + "_*.npy")))
            for x in np.load(f)]
df = pd.concat([meta[["uid", "cohort", "pid"]].assign(md5=md5s("img256")),
                vm[["uid", "cohort", "pid"]].assign(md5=md5s("vindr_img256"))], ignore_index=True)
tset = set(df[df.cohort.isin(["K_train", "K_val", "R_train", "R_val"])].md5)
rows = [dict(cohort=c, images=len(g), identical_to_training_or_validation=int(g.md5.isin(tset).sum()))
        for c, g in df[df.cohort.isin(["K_test", "R_test", "R_test_nn", "R_ped", "V_test", "V_test_nn"])].groupby("cohort")]
dup = df[df.duplicated("md5", keep=False)]
groups = dup.groupby("md5").agg(cohorts=("cohort", lambda s: " + ".join(sorted(s.fillna("none")))), patients=("pid", "nunique"))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "H1_hash_audit.csv"), index=False)
groups.cohorts.value_counts().rename("groups").to_csv(os.path.join(OUT, "H1_duplicate_groups.csv"))
print(R.to_string(index=False)); print(groups.cohorts.value_counts().to_string())
