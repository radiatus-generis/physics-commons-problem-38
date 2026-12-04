import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
from solver import Solver, embed, GROWTH, V

def idx_lm(l, m, kind="c"):
    if m == 0:
        return l * l - 1
    return l * l - 1 + (2 * m - 1 if kind == "c" else 2 * m)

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

def load_flow_json(path):
    with open(path) as f:
        d = json.load(f)
    N, L = d["N"], d["L"]
    c = np.concatenate([d["toroidal"], d["poloidal"]]).astype(float)
    c /= np.linalg.norm(c)
    return c, N, L

def active_mask_3d(N_u, L_u, m_max=3):
    H_u = L_u * (L_u + 2)
    mask = np.zeros((2, H_u, N_u), dtype=bool)
    for l in range(1, L_u + 1):
        mask[:, idx_lm(l, 0), :] = True
        for m in range(1, min(l, m_max) + 1):
            mask[:, idx_lm(l, m, "c"), :] = True
            mask[:, idx_lm(l, m, "s"), :] = True
    return mask.ravel()

def dipole_velocity_mask(N_u, L_u, m_max=3):
    """Equatorial-reflection invariant dipole-preserving velocity: s(l+m even), t(l+m odd)."""
    H_u = L_u * (L_u + 2)
    mask = np.zeros((2, H_u, N_u), dtype=bool)
    for l in range(1, L_u + 1):
        for m in range(0, min(l, m_max) + 1):
            knds = ["c"] if m == 0 else ["c", "s"]
            for knd in knds:
                ix = idx_lm(l, m, knd)
                if (l + m) % 2 == 1:
                    mask[0, ix, :] = True  # toroidal t(l+m odd)
                else:
                    mask[1, ix, :] = True  # poloidal s(l+m even)
    return mask.ravel()

def dipole_magnetic_mask(s):
    """Invariant dipole magnetic subspace: bt(l+m even), bp(l+m odd)."""
    mask = np.zeros((2, s.H, s.N), dtype=bool)
    for l in range(1, s.L + 1):
        for m in range(0, l + 1):
            knds = ["c"] if m == 0 else ["c", "s"]
            for knd in knds:
                ix = idx_lm(l, m, knd)
                if (l + m) % 2 == 0:
                    mask[0, ix, :] = True
                else:
                    mask[1, ix, :] = True
    return mask.ravel()

def eval_3d_rm_grad(s, inv_d, c_full, N_u, L_u, b_seed=None, bl_seed=None, mag_mask=None, tol=1e-7, maxiter=25, ncv=14):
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

    if mag_mask is None:
        dim = s.dim
        def mv(v): return inv(s.induction(v))
        def dmv(v): return s.induction_adjoint(inv(v))
    else:
        idx_m = np.flatnonzero(mag_mask)
        dim = len(idx_m)
        def mv(v):
            vf = np.zeros(s.dim, dtype=complex); vf[idx_m] = v
            return inv(s.induction(vf))[idx_m]
        def dmv(v):
            vf = np.zeros(s.dim, dtype=complex); vf[idx_m] = v
            return s.induction_adjoint(inv(vf))[idx_m]

    op = LinearOperator((dim, dim), matvec=mv, dtype=complex)
    if b_seed is None or len(b_seed) != dim:
        b_seed = np.random.default_rng(19260817).normal(size=dim)
    vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=tol, maxiter=maxiter, ncv=ncv)
    nu = vals[0]
    if nu.real <= 0 or abs(nu.imag) > 1e-6 or not np.isfinite(nu):
        raise ValueError(f"Non-stationary nu={nu}")
    rm = float((1.0 / nu).real)
    b_sub = vecs[:, 0]
    b_sub /= np.linalg.norm(b_sub)

    dual = LinearOperator((dim, dim), matvec=dmv, dtype=complex)
    lvals, lvecs = eigs(dual, k=1, which="LR", v0=(bl_seed if (bl_seed is not None and len(bl_seed) == dim) else b_sub), tol=tol, maxiter=maxiter, ncv=ncv)
    left_sub = lvecs[:, 0]
    if mag_mask is None:
        left = inv(left_sub)
    else:
        lf = np.zeros(s.dim, dtype=complex); lf[idx_m] = left_sub
        left = inv(lf)
        left_sub = left[idx_m]
    left /= np.linalg.norm(left)
    left_sub /= np.linalg.norm(left_sub)

    if mag_mask is None:
        b = b_sub
    else:
        b = np.zeros(s.dim, dtype=complex); b[idx_m] = b_sub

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
    return rm, dRm_dc, b_sub, left_sub, cond

def run_lbfgs(s, inv_d, c_init, N_u, L_u, mask, maxiter, tag, mag_mask=None, tol=1e-7, eigs_maxiter=25, ncv=14):
    x = c_init[mask].copy()
    state = {"b": None, "bl": None, "best_rm": 1e9, "best_x": x.copy(), "evals": 0}
    def obj(xv):
        state["evals"] += 1
        cf = np.zeros_like(c_init)
        cf[mask] = xv
        try:
            rm, grad, b, bl, cond = eval_3d_rm_grad(s, inv_d, cf, N_u, L_u, state["b"], state["bl"], mag_mask=mag_mask, tol=tol, maxiter=eigs_maxiter, ncv=ncv)
            state["b"], state["bl"] = b, bl
            if rm < state["best_rm"]:
                state["best_rm"] = rm
                state["best_x"] = (xv / np.linalg.norm(xv)).copy()
                print(f"  [{tag} eval {state['evals']}] Rm={rm:.6f} cond={cond:.2f}", flush=True)
            return np.log(rm), grad[mask] / rm
        except Exception as exc:
            if state["evals"] <= 3:
                print(f"  [{tag} eval {state['evals']}] err: {exc}", flush=True)
            return np.log(500.0), np.zeros_like(xv)

    t0 = time.perf_counter()
    minimize(obj, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-9})
    dt = time.perf_counter() - t0
    cf = np.zeros_like(c_init)
    cf[mask] = state["best_x"]
    cf /= np.linalg.norm(cf)
    print(f"Done {tag}: Rm={state['best_rm']:.6f} in {state['evals']} evals ({dt:.1f}s)", flush=True)
    return cf, state["best_rm"]

if __name__ == "__main__":
    c_start, N_s, L_s = load_flow_json(os.path.join(REPO_DIR, "flow.json"))
    N_u, L_u = 8, 6
    H_u = L_u * (L_u + 2)

    s12 = Solver(12, 18)
    inv12 = {key: np.linalg.inv(GROWTH * np.eye(s12.N) - d) for key, d in s12.diff.items()}

    # 1. Continue the 65.23 branch on (12, 18) with (N=8, L=6, m<=3)
    print("=== Phase 1: Continue 65.23 branch on (12, 18) (N=8, L=6, m<=3) ===", flush=True)
    c_p1_init = embed(c_start, N_s, L_s, N_u, L_u)
    mask_full = active_mask_3d(N_u, L_u, m_max=3)
    c_best, rm_best = run_lbfgs(s12, inv12, c_p1_init, N_u, L_u, mask_full, maxiter=55, tag="P1_cont_12x18")
    save_flow_json(c_best, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))

    # 2. Dipole-parity invariant subspace (s(l+m even), t(l+m odd)) with half-size magnetic space
    print("\n=== Phase 2: Dipole-Parity Subspace Multi-Start on (12, 18) ===", flush=True)
    mask_dip_u = dipole_velocity_mask(N_u, L_u, m_max=3)
    mask_dip_b = dipole_magnetic_mask(s12)

    # Seed A: Continued optimum projected onto dipole parity
    c_seedA = np.zeros_like(c_best); c_seedA[mask_dip_u] = c_best[mask_dip_u]
    if np.linalg.norm(c_seedA) > 1e-6:
        c_seedA /= np.linalg.norm(c_seedA)
        cA, rmA = run_lbfgs(s12, inv12, c_seedA, N_u, L_u, mask_dip_u, maxiter=25, tag="P2_SeedA_dip", mag_mask=mask_dip_b)
        if rmA < rm_best:
            rm_best, c_best = rmA, cA
            save_flow_json(c_best, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))

    # Seed B: Helical dipole roll s1^1c + t2^1s + s2^0 + t1^0 (n=1,2)
    cB0 = np.zeros((2, H_u, N_u))
    for n_i, w_n in [(0, 1.0), (1, 0.3)]:
        cB0[1, idx_lm(1, 1, "c"), n_i] = 0.5 * w_n
        cB0[0, idx_lm(2, 1, "s"), n_i] = 0.5 * w_n
        cB0[1, idx_lm(2, 0), n_i] = 0.5 * w_n
        cB0[0, idx_lm(1, 0), n_i] = 0.5 * w_n
    cB0 /= np.linalg.norm(cB0)
    cB, rmB = run_lbfgs(s12, inv12, cB0.ravel(), N_u, L_u, mask_dip_u, maxiter=30, tag="P2_SeedB_dip", mag_mask=mask_dip_b)
    if rmB < rm_best:
        rm_best, c_best = rmB, cB
        save_flow_json(c_best, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))

    # Seed C: Columnar m=2,3 helical rolls s2^2c + t3^2s + s3^3c + t4^3s + s2^0 + t1^0 (n=1,2)
    cC0 = np.zeros((2, H_u, N_u))
    for n_i, w_n in [(0, 1.0), (1, 0.3)]:
        cC0[1, idx_lm(2, 2, "c"), n_i] = 0.4 * w_n
        cC0[0, idx_lm(3, 2, "s"), n_i] = 0.4 * w_n
        cC0[1, idx_lm(3, 3, "c"), n_i] = 0.3 * w_n
        cC0[0, idx_lm(4, 3, "s"), n_i] = 0.3 * w_n
        cC0[1, idx_lm(2, 0), n_i] = 0.5 * w_n
        cC0[0, idx_lm(1, 0), n_i] = 0.5 * w_n
    cC0 /= np.linalg.norm(cC0)
    cC, rmC = run_lbfgs(s12, inv12, cC0.ravel(), N_u, L_u, mask_dip_u, maxiter=30, tag="P2_SeedC_dip", mag_mask=mask_dip_b)
    if rmC < rm_best:
        rm_best, c_best = rmC, cC
        save_flow_json(c_best, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))

    # 3. Polish best overall candidate on (14, 22)
    print(f"\n=== Phase 3: Polish best (Rm={rm_best:.6f}) on (14, 22) ===", flush=True)
    s14 = Solver(14, 22)
    inv14 = {key: np.linalg.inv(GROWTH * np.eye(s14.N) - d) for key, d in s14.diff.items()}
    c_pol, rm_pol = run_lbfgs(s14, inv14, c_best, N_u, L_u, mask_full, maxiter=12, tag="P3_polish_14x22", tol=1e-8, eigs_maxiter=35, ncv=16)
    if rm_pol < rm_best:
        rm_best, c_best = rm_pol, c_pol
    save_flow_json(c_best, N_u, L_u, os.path.join(REPO_DIR, "flow.json"))
    print(f"Final Stage 3 Rm={rm_best:.6f} saved to {os.path.join(REPO_DIR, 'flow.json')}", flush=True)
