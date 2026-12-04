import json, os, time, sys
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
from solver import Solver, embed, GROWTH

def idx_lm(l, m=0):
    return l*l - 1 + (0 if m == 0 else 2*m - 1)

def eval_fast(s, c, N, L):
    u = embed(c, N, L, s.N, s.L)
    s.set_velocity(u)
    inv_d = {key: np.linalg.inv(GROWTH * np.eye(s.N) - d) for key, d in s.diff.items()}
    def inv(v):
        z = np.asarray(v).reshape(2, s.H, s.N)
        out = np.empty_like(z)
        for l in range(1, s.L + 1):
            sl = slice(l*l - 1, (l+1)**2 - 1)
            for k in (0, 1):
                out[k, sl] = z[k, sl] @ inv_d[l, k].T
        return out.ravel()
    op = LinearOperator((s.dim, s.dim), matvec=lambda v: inv(s.induction(v)), dtype=complex)
    seed = np.random.default_rng(19260817).normal(size=s.dim)
    try:
        vals, _ = eigs(op, k=1, which="LR", v0=seed, tol=1e-7, maxiter=30, ncv=14)
        nu = vals[0]
        if nu.real > 0 and abs(nu.imag) < 1e-6:
            return float((1.0 / nu).real)
    except Exception:
        pass
    return 1e9

t0 = time.perf_counter()
s_fast = Solver(8, 12)
print(f"Solver(8, 12) init in {time.perf_counter()-t0:.2f}s", flush=True)

N, L = 2, 2
H = L * (L + 2)
best_rm = 1e9
best_c = None
best_desc = ""

for name, (lt, ls) in [("s2t2", (2, 2)), ("s2t1", (1, 2))]:
    for sgn in (1.0, -1.0):
        for ratio in [0.15, 0.3, 0.6, 1.0]:
            t1 = time.perf_counter()
            c = np.zeros((2, H, N))
            c[0, idx_lm(lt, 0), 0] = 1.0
            c[1, idx_lm(ls, 0), 0] = sgn * ratio
            c /= np.linalg.norm(c)
            rm = eval_fast(s_fast, c.ravel(), N, L)
            dt = time.perf_counter() - t1
            print(f"{name} sgn={sgn:+.0f} ratio={ratio}: Rm={rm:.4f} ({dt:.2f}s)", flush=True)
            if rm < best_rm:
                best_rm = rm
                best_c = c.copy()
                best_desc = f"{name} sgn={sgn:+.0f} ratio={ratio}"

print(f"\nBest coarse baseline: {best_desc} -> Rm={best_rm:.4f}", flush=True)
if best_c is not None and best_rm < 500:
    arr = best_c.reshape(2, H * N)
    sub = {
        "format": "sphere-flow-v1",
        "N": N,
        "L": L,
        "toroidal": arr[0].tolist(),
        "poloidal": arr[1].tolist(),
    }
    out_path = os.path.join(REPO_DIR, "flow.json")
    with open(out_path, "w") as f:
        json.dump(sub, f)
    print(f"Wrote {out_path}", flush=True)