import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
from solver import Solver, embed, GROWTH, V
from axi_solver import AxiSolver

def idx_lm(l, m, kind="c"):
    if m == 0:
        return l * l - 1
    return l * l - 1 + (2 * m - 1 if kind == "c" else 2 * m)

def axi_to_full(x_axi, N_u, L_u):
    H_u = L_u * (L_u + 2)
    c = np.zeros((2, H_u, N_u), dtype=float)
    ct = x_axi[:L_u * N_u].reshape(L_u, N_u)
    cp = x_axi[L_u * N_u:].reshape(L_u, N_u)
    for l in range(1, L_u + 1):
        c[0, idx_lm(l, 0)] = ct[l - 1]
        c[1, idx_lm(l, 0)] = cp[l - 1]
    return c.ravel()

def embed_axi(x_old, old_N, old_L, new_N, new_L):
    ct_old = x_old[:old_L * old_N].reshape(old_L, old_N)
    cp_old = x_old[old_L * old_N:].reshape(old_L, old_N)
    ct_new = np.zeros((new_L, new_N))
    cp_new = np.zeros((new_L, new_N))
    l_m = min(old_L, new_L)
    n_m = min(old_N, new_N)
    ct_new[:l_m, :n_m] = ct_old[:l_m, :n_m]
    cp_new[:l_m, :n_m] = cp_old[:l_m, :n_m]
    x_new = np.concatenate([ct_new.ravel(), cp_new.ravel()])
    return x_new / np.linalg.norm(x_new)

def save_flow_json(c_flat, N_u, L_u, path):
    H_u = L_u * (L_u + 2)
    c = np.asarray(c_flat, dtype=float)
    c = c / np.linalg.norm(c)
    arr = c.reshape(2, H_u * N_u)
    with open(path, "w") as f:
        json.dump({
            "format": "sphere-flow-v1",
            "N": int(N_u),
            "L": int(L_u),
            "toroidal": arr[0].tolist(),
            "poloidal": arr[1].tolist(),
        }, f)

def run_stage1():
    print("=== Stage 1: Fast Axisymmetric m=0 Radial Continuation (AxiSolver 10,14) ===", flush=True)
    axi = AxiSolver(10, 14, N_u_max=8, L_u_max=6)

    # Seed: s2^0 + t2^0 (L=2, N=1)
    ct0 = np.zeros((2, 1)); cp0 = np.zeros((2, 1))
    ct0[1, 0] = 1.0; cp0[1, 0] = 1.0
    x = np.concatenate([ct0.ravel(), cp0.ravel()])
    x /= np.linalg.norm(x)

    best_rm = 1e9
    best_x = x.copy()
    best_NL = (1, 2)

    for (N_u, L_u, maxiter) in [(4, 2, 60), (6, 4, 80), (8, 6, 80)]:
        x = embed_axi(best_x, best_NL[0], best_NL[1], N_u, L_u)
        mask = np.zeros((2, L_u, N_u), dtype=bool)
        for l in range(2, L_u + 1, 2):
            mask[:, l - 1, :] = True
        mask = mask.ravel()
        xv0 = x[mask].copy()

        state = {"b": None, "bl": None, "best_rm": 1e9, "best_x": xv0.copy(), "evals": 0}
        def obj(xv):
            state["evals"] += 1
            xf = np.zeros_like(x); xf[mask] = xv
            try:
                rm, grad, b, bl = axi.eval_rm_and_grad(xf, N_u, L_u, state["b"], state["bl"])
                state["b"], state["bl"] = b, bl
                if rm < state["best_rm"]:
                    state["best_rm"] = rm
                    state["best_x"] = (xv / np.linalg.norm(xv)).copy()
                return np.log(rm), grad[mask] / rm
            except Exception as exc:
                if state["evals"] <= 2:
                    print(f"  Stage 1 eval {state['evals']} err: {exc}", flush=True)
                return np.log(500.0), np.zeros_like(xv)

        t0 = time.perf_counter()
        minimize(obj, xv0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-7})
        dt = time.perf_counter() - t0
        best_rm = state["best_rm"]
        xf = np.zeros_like(x); xf[mask] = state["best_x"]
        best_x = xf / np.linalg.norm(xf)
        best_NL = (N_u, L_u)
        print(f"Stage 1 (N={N_u}, L={L_u}): Rm={best_rm:.6f} in {state['evals']} evals ({dt:.1f}s)", flush=True)

    c_full = axi_to_full(best_x, best_NL[0], best_NL[1])
    save_flow_json(c_full, best_NL[0], best_NL[1], os.path.join(REPO_DIR, "stage1_axi.json"))
    save_flow_json(c_full, best_NL[0], best_NL[1], os.path.join(REPO_DIR, "flow.json"))
    print(f"Saved Stage 1 checkpoint: Rm={best_rm:.6f} (N={best_NL[0]}, L={best_NL[1]})", flush=True)
    return c_full, best_NL[0], best_NL[1], best_rm

def eval_3d_rm_grad(s, inv_d, c_full, N_u, L_u, b_seed=None, bl_seed=None):
    c_full = np.asarray(c_full, dtype=float)
    norm = np.linalg.norm(c_full)
    c_unit = c_full / norm
    u_coef = embed(c_unit, N_u, L_u, s.N, s.L)
    s.set_velocity(u_coef)

    def inv(v):
        z = np.asarray(v).reshape(2, s.H, s.N)
        out = np.empty_like(z)
        for l in range(1, s.L + 1):
            sl = slice(l*l - 1, (l+1)**2 - 1)
            for k in (0, 1):
                out[k, sl] = z[k, sl] @ inv_d[l, k].T
        return out.ravel()

    op = LinearOperator((s.dim, s.dim), matvec=lambda v: inv(s.induction(v)), dtype=complex)
    if b_seed is None:
        b_seed = np.random.default_rng(19260817).normal(size=s.dim)
    vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=1e-8, maxiter=35, ncv=16)
    nu = vals[0]
    if nu.real <= 0 or abs(nu.imag) > 1e-6 or not np.isfinite(nu):
        raise ValueError(f"Non-stationary nu={nu}")
    rm = float((1.0 / nu).real)
    b = vecs[:, 0]
    b /= np.linalg.norm(b)

    dual = LinearOperator((s.dim, s.dim), matvec=lambda v: s.induction_adjoint(inv(v)), dtype=complex)
    lvals, lvecs = eigs(dual, k=1, which="LR", v0=(bl_seed if bl_seed is not None else b), tol=1e-8, maxiter=35, ncv=16)
    left = inv(lvecs[:, 0])
    left /= np.linalg.norm(left)

    overlap = np.vdot(left, b)
    cond = 1.0 / abs(overlap) if abs(overlap) > 0 else 1e9
    if cond > 95.0:
        raise ValueError(f"Ill-conditioned {cond}")

    Mb = s.induction(b)
    denom = np.vdot(left, Mb)
    if abs(denom) < 1e-12:
        raise ValueError("Zero overlap")

    b_grid = s.synth(b)
    w_grid = s.curl_synth(left)
    g = np.cross(b_grid, np.conj(w_grid), axisa=0, axisb=0, axisc=0)

    ag = s.angular
    fy = ag.analyze(g[0])
    fg = ag.analyze(g[1], 1) + ag.analyze(g[2], 2)
    ft = ag.analyze(g[1], 2) - ag.analyze(g[2], 1)

    H_u = L_u * (L_u + 2)
    grad_full = np.zeros((2, H_u, N_u), dtype=complex)
    wr = s.w * s.r**2 / V
    for l in range(1, L_u + 1):
        sl = slice(l*l - 1, (l+1)**2 - 1)
        ll = l * (l + 1)
        ut = s.basis[l, "ut"][:N_u]
        up = s.basis[l, "up"][:N_u]
        grad_full[0, sl] = ft[:, sl].T @ (ut[:, 0] * wr / s.r).T
        grad_full[1, sl] = (
            fy[:, sl].T @ (ll * up[:, 0] * wr / s.r**2).T
            + fg[:, sl].T @ (up[:, 1] * wr / s.r).T
        )

    dRm_dc_unit = -rm * (grad_full.ravel() / denom).real
    dRm_dc = (dRm_dc_unit - np.dot(dRm_dc_unit, c_unit) * c_unit) / norm
    return rm, dRm_dc, b, left, cond

def active_mask_3d(N_u, L_u, m_max=2):
    H_u = L_u * (L_u + 2)
    mask = np.zeros((2, H_u, N_u), dtype=bool)
    for l in range(1, L_u + 1):
        mask[:, idx_lm(l, 0), :] = True
        for m in range(1, min(l, m_max) + 1):
            mask[:, idx_lm(l, m, "c"), :] = True
            mask[:, idx_lm(l, m, "s"), :] = True
    return mask.ravel()

def run_stage2(c_s1, N_s1, L_s1, rm_s1):
    print("\n=== Stage 2: 3D Non-Axisymmetric Helical Continuation ===", flush=True)
    N0, L0 = 6, 4
    H0 = L0 * (L0 + 2)
    c0 = embed(c_s1, N_s1, L_s1, N0, L0).reshape(2, H0, N0)
    c0[1, idx_lm(2, 2, "c"), 0] += 0.02
    c0[0, idx_lm(2, 2, "s"), 0] += 0.02
    c0[1, idx_lm(1, 1, "c"), 0] += 0.01
    c0[0, idx_lm(1, 1, "s"), 0] += 0.01
    c0 /= np.linalg.norm(c0)

    s_coarse = Solver(10, 14)
    inv_coarse = {key: np.linalg.inv(GROWTH * np.eye(s_coarse.N) - d) for key, d in s_coarse.diff.items()}
    mask0 = active_mask_3d(N0, L0, m_max=2)

    best_rm = rm_s1
    best_c = embed(c_s1, N_s1, L_s1, N0, L0)
    best_NL = (N0, L0)

    x = c0.ravel()[mask0].copy()
    state = {"b": None, "bl": None, "best_rm": 1e9, "best_x": x.copy(), "evals": 0}
    def obj(xv):
        state["evals"] += 1
        cf = np.zeros(2 * H0 * N0)
        cf[mask0] = xv
        try:
            rm, grad, b, bl, cond = eval_3d_rm_grad(s_coarse, inv_coarse, cf, N0, L0, state["b"], state["bl"])
            state["b"], state["bl"] = b, bl
            if rm < state["best_rm"]:
                state["best_rm"] = rm
                state["best_x"] = (xv / np.linalg.norm(xv)).copy()
                print(f"  [10,14 eval {state['evals']}] Rm={rm:.6f} cond={cond:.2f}", flush=True)
            return np.log(rm), grad[mask0] / rm
        except Exception as exc:
            print(f"  [10,14 eval {state['evals']}] err: {exc}", flush=True)
            return np.log(500.0), np.zeros_like(xv)

    t0 = time.perf_counter()
    minimize(obj, x, jac=True, method="L-BFGS-B", options={"maxiter": 25, "ftol": 1e-8})
    print(f"Stage 2 (N={N0},L={L0} on 10,14): Rm={state['best_rm']:.6f} in {state['evals']} evals ({time.perf_counter()-t0:.1f}s)", flush=True)
    if state["best_rm"] < best_rm:
        best_rm = state["best_rm"]
        cf = np.zeros(2 * H0 * N0)
        cf[mask0] = state["best_x"]
        best_c = cf
        save_flow_json(best_c, N0, L0, os.path.join(REPO_DIR, "flow.json"))

    # Polish on (12, 18) with (N=8, L=5)
    s_med = Solver(12, 18)
    inv_med = {key: np.linalg.inv(GROWTH * np.eye(s_med.N) - d) for key, d in s_med.diff.items()}
    N_u, L_u = 8, 5
    c_full = embed(best_c, best_NL[0], best_NL[1], N_u, L_u)
    c_full /= np.linalg.norm(c_full)
    mask = active_mask_3d(N_u, L_u, m_max=2)
    x = c_full[mask].copy()
    state = {"b": None, "bl": None, "best_rm": 1e9, "best_x": x.copy(), "evals": 0}
    def obj2(xv):
        state["evals"] += 1
        cf = np.zeros_like(c_full)
        cf[mask] = xv
        try:
            rm, grad, b, bl, cond = eval_3d_rm_grad(s_med, inv_med, cf, N_u, L_u, state["b"], state["bl"])
            state["b"], state["bl"] = b, bl
            if rm < state["best_rm"]:
                state["best_rm"] = rm
                state["best_x"] = (xv / np.linalg.norm(xv)).copy()
                print(f"  [12,18 eval {state['evals']}] Rm={rm:.6f} cond={cond:.2f}", flush=True)
            return np.log(rm), grad[mask] / rm
        except Exception as exc:
            print(f"  [12,18 eval {state['evals']}] err: {exc}", flush=True)
            return np.log(500.0), np.zeros_like(xv)

    t0 = time.perf_counter()
    minimize(obj2, x, jac=True, method="L-BFGS-B", options={"maxiter": 15, "ftol": 1e-8})
    print(f"Stage 2 (N={N_u},L={L_u} on 12,18): Rm={state['best_rm']:.6f} in {state['evals']} evals ({time.perf_counter()-t0:.1f}s)", flush=True)
    if state["best_rm"] < best_rm:
        best_rm = state["best_rm"]
        cf = np.zeros_like(c_full)
        cf[mask] = state["best_x"]
        best_c = cf
        best_NL = (N_u, L_u)
        save_flow_json(best_c, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))

    return best_c, best_NL[0], best_NL[1], best_rm

if __name__ == "__main__":
    c1, N1, L1, rm1 = run_stage1()
    if "--stage1-only" not in sys.argv:
        c2, N2, L2, rm2 = run_stage2(c1, N1, L1, rm1)
        print(f"\nFinal optimized flow: N={N2}, L={L2}, Rm={rm2:.6f}", flush=True)
        save_flow_json(c2, N2, L2, os.path.join(REPO_DIR, "flow.json"))
