"""Compare two npz files from ref_outputs.py: max abs and max relative difference per model output."""
import sys, json, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
rep = {}
for k in sorted(a.files):
    x, y = a[k], b[k]
    d = float(np.max(np.abs(x - y)))
    rep[k] = {"shape": list(x.shape), "max_abs_diff": d, "max_abs_ref": float(np.max(np.abs(x)))}
print(json.dumps(rep, indent=1))
