import json
import os
import subprocess
import sys
import time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
from solver import Solver, embed, GROWTH

WORK_DIR = REPO_DIR
WORK_FLOW = os.path.join(WORK_DIR, "flow.json")
WORK_CHECK = os.path.join(WORK_DIR, "check_out.json")
BACKUP_DIR = os.path.join(REPO_DIR, "checkpoints")
BACKUP_LIVE = os.path.join(BACKUP_DIR, "flow_best_live.json")
BACKUP_FINAL = os.path.join(BACKUP_DIR, "flow.json")
BACKUP_CHECK = os.path.join(BACKUP_DIR, "check_out.json")
START_FLOW = WORK_FLOW


class ComplexEigenvalueError(Exception):
    def __init__(self, imag_abs, nu):
        self.imag_abs = float(imag_abs)
        self.nu = nu
        super().__init__(f"Complex eigenvalue nu={nu} (|imag|={imag_abs:.3e})")


def idx_lm(l, m, kind="c"):
    if m == 0:
        return l * l - 1
    return l * l - 1 + (2 * m - 1 if kind == "c" else 2 * m)


def save_flow_json(c_flat, N_u, L_u, paths):
    H_u = L_u * (L_u + 2)
    c = np.asarray(c_flat, dtype=float)
    c = c / np.linalg.norm(c)
    arr = c.reshape(2, H_u * N_u)
    payload = {
        "format": "sphere-flow-v1",
        "N": int(N_u),
        "L": int(L_u),
        "toroidal": arr[0].tolist(),
        "poloidal": arr[1].tolist(),
    }
    if isinstance(paths, str):
        paths = [paths]
    for path in paths:
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f)
        os.replace(tmp_path, path)


def load_flow_json(path):
    with open(path) as f:
        d = json.load(f)
    N, L = d["N"], d["L"]
    c = np.concatenate([d["toroidal"], d["poloidal"]]).astype(float)
    c /= np.linalg.norm(c)
    return c, N, L


def active_mask_3d(N_u, L_u, m_max=4):
    H_u = L_u * (L_u + 2)
    mask = np.zeros((2, H_u, N_u), dtype=bool)
    for l in range(1, L_u + 1):
        mask[:, idx_lm(l, 0), :] = True
        for m in range(1, min(l, m_max) + 1):
            mask[:, idx_lm(l, m, "c"), :] = True
            mask[:, idx_lm(l, m, "s"), :] = True
    return mask.ravel()


def eval_3d_rm_only(s, inv_d, c_full, N_u, L_u, b_seed=None, tol=1e-7, maxiter=30, ncv=16):
    c_full = np.asarray(c_full, dtype=float)
    norm = np.linalg.norm(c_full)
    if norm < 1e-12:
        raise ValueError("Zero velocity norm")
    c_unit = c_full / norm
    u_coef = embed(c_unit, N_u, L_u, s.N, s.L)
    s.set_velocity(u_coef)

    def inv(v):
        z = np.asarray(v).reshape(2, s.H, s.N)
        out = np.empty_like(z)
        for l in range(1, s.L + 1):
            sl = slice(l * l - 1, (l + 1) ** 2 - 1)
            for k in (0, 1):
                out[k, sl] = z[k, sl] @ inv_d[l, k].T
        return out.ravel()

    dim = s.dim

    def mv(v):
        return inv(s.induction(v))

    op = LinearOperator((dim, dim), matvec=mv, dtype=complex)
    if b_seed is None or len(b_seed) != dim:
        b_seed = np.random.default_rng(19260817).normal(size=dim)
    vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=tol, maxiter=maxiter, ncv=ncv)
    nu = vals[0]
    if not np.isfinite(nu) or nu.real <= 0:
        raise ValueError(f"Non-positive or non-finite nu={nu}")
    if abs(nu.imag) > 1e-8:
        raise ComplexEigenvalueError(abs(nu.imag), nu)

    rm = float((1.0 / nu).real)
    b = vecs[:, 0]
    b /= np.linalg.norm(b)
    return rm, b


def run_powell(
    s,
    inv_d,
    c_init,
    N_u,
    L_u,
    mask,
    maxfun,
    tag,
    global_best=None,
    xtol=1e-4,
    ftol=1e-4,
    tol=1e-7,
    eigs_maxiter=30,
    ncv=16,
):
    x = c_init[mask].copy()
    state = {
        "b": None,
        "best_rm": 1e9,
        "best_x": (x / np.linalg.norm(x)).copy(),
        "evals": 0,
        "complex_hits": 0,
        "err_hits": 0,
    }

    def obj(xv):
        state["evals"] += 1
        cf = np.zeros_like(c_init)
        cf[mask] = xv
        try:
            rm, b = eval_3d_rm_only(
                s, inv_d, cf, N_u, L_u, state["b"],
                tol=tol, maxiter=eigs_maxiter, ncv=ncv,
            )
            state["b"] = b
            if rm < state["best_rm"]:
                state["best_rm"] = rm
                state["best_x"] = (xv / np.linalg.norm(xv)).copy()
                print(f"  [{tag} eval {state['evals']}] Rm={rm:.6f}", flush=True)
                if global_best is None or rm < global_best["rm"]:
                    c_save = np.zeros_like(c_init)
                    c_save[mask] = state["best_x"]
                    c_save /= np.linalg.norm(c_save)
                    if global_best is not None:
                        global_best["rm"] = rm
                        global_best["c"] = c_save
                    save_flow_json(c_save, N_u, L_u, [WORK_FLOW, BACKUP_LIVE])
            return np.log(rm)
        except ComplexEigenvalueError as exc:
            state["complex_hits"] += 1
            if state["complex_hits"] <= 5 or state["complex_hits"] % 15 == 0:
                print(f"  [{tag} eval {state['evals']}] complex nu={exc.nu:.3e}, backtracking", flush=True)
            return 1e6 + 1e9 * exc.imag_abs
        except Exception as exc:
            state["err_hits"] += 1
            if state["err_hits"] <= 5 or state["err_hits"] % 15 == 0:
                print(f"  [{tag} eval {state['evals']}] err: {exc}", flush=True)
            return 1e6

    t0 = time.perf_counter()
    res = minimize(
        obj,
        x,
        method="Powell",
        options={"maxfev": maxfun, "xtol": xtol, "ftol": ftol},
    )
    dt = time.perf_counter() - t0
    cf = np.zeros_like(c_init)
    cf[mask] = state["best_x"]
    cf /= np.linalg.norm(cf)
    print(
        f"Done {tag}: Rm={state['best_rm']:.6f} in {state['evals']} evals "
        f"(complex={state['complex_hits']}, err={state['err_hits']}, status={res.status}, {dt:.1f}s)",
        flush=True,
    )
    return cf, state["best_rm"]


if __name__ == "__main__":
    c_start, N_s, L_s = load_flow_json(START_FLOW)
    N_u, L_u = 10, 7
    c_init = embed(c_start, N_s, L_s, N_u, L_u)
    mask_full = active_mask_3d(N_u, L_u, m_max=4)

    max_outside = float(np.max(np.abs(c_init[~mask_full])))
    assert max_outside == 0.0, f"Nonzero coefficients outside mask: {max_outside}"
    print(
        f"Loaded {START_FLOW} (N={N_s}, L={L_s}) -> (N={N_u}, L={L_u}, m<=4), "
        f"active DOF={int(mask_full.sum())}/{len(mask_full)}",
        flush=True,
    )

    s12 = Solver(12, 18)
    inv12 = {key: np.linalg.inv(GROWTH * np.eye(s12.N) - d) for key, d in s12.diff.items()}
    global_best = {"rm": 1e9, "c": c_init.copy()}

    print("\n=== Phase 1: Unperturbed Powell descent on (12, 18) (maxfun=350) ===", flush=True)
    run_powell(
        s12, inv12, c_init, N_u, L_u, mask_full, maxfun=350,
        tag="P1_powell_12x18", global_best=global_best, xtol=1e-4, ftol=1e-4,
    )

    print("\n=== Phase 2: Two gentle perturbations (sigma=0.002, maxfun=120 each) on (12, 18) ===", flush=True)
    for idx_p, seed_val in enumerate([20261205, 20261206], start=1):
        rng = np.random.default_rng(seed_val)
        c_pert = global_best["c"].copy()
        c_pert[mask_full] += rng.normal(0.0, 0.002, size=int(mask_full.sum()))
        c_pert /= np.linalg.norm(c_pert)
        run_powell(
            s12, inv12, c_pert, N_u, L_u, mask_full, maxfun=120,
            tag=f"P2_pert{idx_p}_12x18", global_best=global_best, xtol=1e-4, ftol=1e-4,
        )

    rm_low = global_best["rm"]
    c_best_12 = global_best["c"].copy()

    print(f"\n=== Phase 3: High-res Powell polish on (14, 22) (maxfun=60, from Rm_12x18={rm_low:.6f}) ===", flush=True)
    s14 = Solver(14, 22)
    inv14 = {key: np.linalg.inv(GROWTH * np.eye(s14.N) - d) for key, d in s14.diff.items()}
    polish_best = {"rm": 1e9, "c": c_best_12.copy()}
    c_final, rm_high = run_powell(
        s14, inv14, c_best_12, N_u, L_u, mask_full, maxfun=60,
        tag="P3_powell_14x22", global_best=polish_best, xtol=1e-4, ftol=1e-4,
        tol=1e-8, eigs_maxiter=35, ncv=16,
    )

    save_flow_json(c_final, N_u, L_u, [WORK_FLOW, BACKUP_LIVE, BACKUP_FINAL])
    print(f"Final Stage 5 Rm={rm_high:.6f} saved to {WORK_FLOW} and {BACKUP_FINAL}", flush=True)

    print("\n=== Running check.py verification ===", flush=True)
    proc = subprocess.run(
        ["python3", os.path.join(WORK_DIR, "check.py"), WORK_FLOW],
        cwd=WORK_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    with open(WORK_CHECK, "w") as f:
        f.write(proc.stdout)
    with open(BACKUP_CHECK, "w") as f:
        f.write(proc.stdout)
    print(f"check.py output saved to {WORK_CHECK} and {BACKUP_CHECK}:", flush=True)
    print(proc.stdout.strip(), flush=True)
