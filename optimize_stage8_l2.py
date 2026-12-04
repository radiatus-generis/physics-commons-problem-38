#!/usr/bin/env python3
"""Stage 8 L2 multi-branch adjoint L-BFGS-B optimization for spherical-dynamo-onset."""
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = REPO_DIR / "outputs" / "stage8_work"
DEFAULT_CANDIDATES_DIR = REPO_DIR / "outputs" / "stage8_candidates"
DEFAULT_START_FLOW = REPO_DIR / "checkpoints" / "flow_L1_62.11255.json"
DEFAULT_CHECK_SCRIPT = REPO_DIR / "check.py"
DEFAULT_OUT_FLOW = REPO_DIR / "outputs" / "stage8_flow.json"
DEFAULT_OUT_CHECK = REPO_DIR / "outputs" / "stage8_check.json"

sys.path.insert(0, str(REPO_DIR))
from solver import GROWTH, Solver, V, embed  # noqa: E402

WORK_DIR = DEFAULT_WORK_DIR
CANDIDATES_DIR = DEFAULT_CANDIDATES_DIR
START_FLOW = DEFAULT_START_FLOW
CHECK_SCRIPT = DEFAULT_CHECK_SCRIPT
SAVE_RM_THRESHOLD = 62.08


class ComplexEigenvalueError(Exception):
    def __init__(self, imag_abs, nu):
        self.imag_abs = float(imag_abs)
        self.nu = nu
        super().__init__(f"Complex eigenvalue nu={nu} (|imag|={imag_abs:.3e})")


def idx_lm(l, m, kind="c"):
    if m == 0:
        return l * l - 1
    return l * l - 1 + (2 * m - 1 if kind == "c" else 2 * m)


def load_flow_json(path):
    with open(path) as f:
        d = json.load(f)
    N, L = int(d["N"]), int(d["L"])
    c = np.concatenate([d["toroidal"], d["poloidal"]]).astype(float)
    c /= np.linalg.norm(c)
    return c, N, L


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
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in paths:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w") as f:
            json.dump(payload, f)
        os.replace(tmp_path, path)


def build_tail_weights(N_u, L_u):
    """Smooth high-l / high-n penalty weights for spectral tail regularization."""
    H_u = L_u * (L_u + 2)
    w = np.zeros((2, H_u, N_u), dtype=float)
    n_grid = (np.arange(1, N_u + 1, dtype=float) / float(N_u)) ** 4
    for l in range(1, L_u + 1):
        sl = slice(l * l - 1, (l + 1) ** 2 - 1)
        l_term = (float(l) / float(L_u)) ** 4
        w[:, sl, :] = l_term + n_grid[None, None, :]
    return w.ravel()


def eval_rm_and_grad(
    s,
    inv_d,
    c_vel,
    N_u,
    L_u,
    b_seed=None,
    bl_seed=None,
    tol=1e-9,
    maxiter=40,
    ncv=16,
):
    """Evaluate Rm and exact analytical adjoint gradient dRm/dc_vel on Solver s."""
    c_vel = np.asarray(c_vel, dtype=float)
    norm = float(np.linalg.norm(c_vel))
    if norm < 1e-12:
        raise ValueError("Zero velocity norm")
    c_unit = c_vel / norm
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

    op = LinearOperator((s.dim, s.dim), matvec=lambda v: inv(s.induction(v)), dtype=complex)
    if b_seed is None or len(b_seed) != s.dim:
        b_seed = np.random.default_rng(19260817).normal(size=s.dim)
    vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=tol, maxiter=maxiter, ncv=ncv)
    nu = vals[0]
    if not np.isfinite(nu) or nu.real <= 0:
        raise ValueError(f"Non-positive or non-finite nu={nu}")
    if abs(nu.imag) > 1e-7:
        raise ComplexEigenvalueError(abs(nu.imag), nu)

    rm = float((1.0 / nu).real)
    b = vecs[:, 0]
    b /= np.linalg.norm(b)

    dual = LinearOperator((s.dim, s.dim), matvec=lambda v: s.induction_adjoint(inv(v)), dtype=complex)
    v0_left = bl_seed if (bl_seed is not None and len(bl_seed) == s.dim) else b
    lvals, lvecs = eigs(dual, k=1, which="LR", v0=v0_left, tol=tol, maxiter=maxiter, ncv=ncv)
    if not np.isfinite(lvals[0]) or abs(lvals[0] - nu.conjugate()) > 1e-6:
        raise ValueError(f"Adjoint eigenbranch mismatch: lnu={lvals[0]}, nu={nu}")
    left = inv(lvecs[:, 0])
    left /= np.linalg.norm(left)

    mb = s.induction(b)
    denom = float(np.vdot(left, mb).real)
    if abs(denom) < 1e-12:
        raise ValueError(f"Near-zero overlap denom={denom:.3e}")

    b_grid = s.synth(b)
    w_grid = s.curl_synth(left)
    g = np.cross(b_grid, np.conj(w_grid), axisa=0, axisb=0, axisc=0)

    ag = s.angular
    fy = ag.analyze(g[0])
    fg = ag.analyze(g[1], 1) + ag.analyze(g[2], 2)
    ft = ag.analyze(g[1], 2) - ag.analyze(g[2], 1)

    H_u = L_u * (L_u + 2)
    grad_full = np.zeros((2, H_u, N_u), dtype=float)
    wr = s.w * s.r**2 / V
    for l in range(1, min(L_u, s.L) + 1):
        sl = slice(l * l - 1, (l + 1) ** 2 - 1)
        ll = l * (l + 1)
        n_lim = min(N_u, s.N)
        ut = s.basis[l, "ut"][:n_lim]
        up = s.basis[l, "up"][:n_lim]
        grad_full[0, sl, :n_lim] = (ft[:, sl].T @ (ut[:, 0] * wr / s.r).T).real
        grad_full[1, sl, :n_lim] = (
            fy[:, sl].T @ (ll * up[:, 0] * wr / s.r**2).T
            + fg[:, sl].T @ (up[:, 1] * wr / s.r).T
        ).real

    dRm_dc_unit = -rm * grad_full.ravel() / denom
    dRm_dc = (dRm_dc_unit - np.dot(dRm_dc_unit, c_unit) * c_unit) / norm
    return rm, dRm_dc, b, left


def run_adjoint_lbfgs(
    branch_name,
    c_init,
    N_u,
    L_u,
    N_eval,
    L_eval,
    maxiter=80,
    maxfun=250,
    ftol=1e-12,
    gtol=1e-8,
    reg_lambda=0.0,
    save_threshold=SAVE_RM_THRESHOLD,
):
    s = Solver(N_eval, L_eval)
    inv_d = {key: np.linalg.inv(GROWTH * np.eye(s.N) - d) for key, d in s.diff.items()}
    tail_w = build_tail_weights(N_u, L_u) if reg_lambda > 0.0 else None

    c_init = np.asarray(c_init, dtype=float)
    c_init = c_init / np.linalg.norm(c_init)

    state = {
        "b": None,
        "bl": None,
        "best_rm": 1e9,
        "best_c": c_init.copy(),
        "best_path": None,
        "evals": 0,
        "complex_hits": 0,
        "err_hits": 0,
        "last_saved_rm": 1e9,
    }

    live_path = WORK_DIR / f"flow_{branch_name}_best.json"

    def obj_and_grad(xv):
        state["evals"] += 1
        xv = np.asarray(xv, dtype=float)
        norm = float(np.linalg.norm(xv))
        c_unit = xv / norm
        try:
            rm, dRm_dc, b, bl = eval_rm_and_grad(
                s, inv_d, xv, N_u, L_u, state["b"], state["bl"]
            )
            state["b"] = b
            state["bl"] = bl

            val = float(np.log(rm))
            grad = dRm_dc / rm

            if tail_w is not None:
                reg_val = 0.5 * reg_lambda * float(np.dot(tail_w, c_unit**2))
                grad_reg_unit = reg_lambda * tail_w * c_unit
                grad_reg = (grad_reg_unit - np.dot(grad_reg_unit, c_unit) * c_unit) / norm
                val += reg_val
                grad += grad_reg

            if rm < state["best_rm"]:
                state["best_rm"] = rm
                state["best_c"] = c_unit.copy()
                paths = [live_path]
                if rm < save_threshold and (state["last_saved_rm"] - rm >= 1e-4 or state["best_path"] is None):
                    cand_path = CANDIDATES_DIR / f"cand_{branch_name}_Rm{rm:.6f}_N{N_u}_L{L_u}.json"
                    paths.append(cand_path)
                    state["best_path"] = str(cand_path)
                    state["last_saved_rm"] = rm
                save_flow_json(c_unit, N_u, L_u, paths)
                print(
                    f"[{branch_name} eval {state['evals']:3d}] Rm={rm:.6f} "
                    f"|grad|={np.linalg.norm(grad):.2e}",
                    flush=True,
                )
            return val, grad
        except ComplexEigenvalueError as exc:
            state["complex_hits"] += 1
            if state["complex_hits"] <= 5 or state["complex_hits"] % 20 == 0:
                print(f"[{branch_name} eval {state['evals']:3d}] complex nu={exc.nu:.3e}", flush=True)
            return 1e6 + 1e9 * exc.imag_abs, np.zeros_like(xv)
        except Exception as exc:
            state["err_hits"] += 1
            if state["err_hits"] <= 5 or state["err_hits"] % 20 == 0:
                print(f"[{branch_name} eval {state['evals']:3d}] err: {exc}", flush=True)
            return 1e6, np.zeros_like(xv)

    t0 = time.perf_counter()
    res = minimize(
        obj_and_grad,
        c_init.copy(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "maxfun": maxfun, "ftol": ftol, "gtol": gtol},
    )
    dt = time.perf_counter() - t0

    # Ensure final best is saved to candidates if it beat threshold
    if state["best_rm"] < save_threshold:
        final_cand = CANDIDATES_DIR / f"cand_{branch_name}_Rm{state['best_rm']:.6f}_N{N_u}_L{L_u}.json"
        save_flow_json(state["best_c"], N_u, L_u, [live_path, final_cand])
        state["best_path"] = str(final_cand)

    print(
        f"Finished {branch_name}: best_Rm={state['best_rm']:.6f} in {state['evals']} evals "
        f"(complex={state['complex_hits']}, err={state['err_hits']}, status={res.status}, {dt:.1f}s)",
        flush=True,
    )
    return {
        "branch": branch_name,
        "N": N_u,
        "L": L_u,
        "N_eval": N_eval,
        "L_eval": L_eval,
        "best_rm": float(state["best_rm"]),
        "best_path": state["best_path"] or str(live_path),
        "live_path": str(live_path),
        "evals": state["evals"],
        "elapsed": round(dt, 2),
    }


def _branch_worker(kwargs, q):
    res = run_adjoint_lbfgs(**kwargs)
    q.put(res)


def make_branch_b_init(c_start, N_u, L_u, perturb_scale=1e-3, seed=20261204):
    """Flow-reversal dual (-u) with small perturbations in unlocked m > 4 modes."""
    H_u = L_u * (L_u + 2)
    c_neg = -c_start.copy().reshape(2, H_u, N_u)
    rng = np.random.default_rng(seed)
    mask_m_gt_4 = np.zeros((2, H_u, N_u), dtype=bool)
    for l in range(5, L_u + 1):
        for m in range(5, l + 1):
            mask_m_gt_4[:, idx_lm(l, m, "c"), :] = True
            mask_m_gt_4[:, idx_lm(l, m, "s"), :] = True
    noise = rng.normal(scale=perturb_scale, size=c_neg.shape)
    c_neg[mask_m_gt_4] += noise[mask_m_gt_4]
    c_flat = c_neg.ravel()
    return c_flat / np.linalg.norm(c_flat)


def run_check_py(flow_path, check_script=None):
    script = Path(check_script) if check_script is not None else CHECK_SCRIPT
    proc = subprocess.run(
        ["python3", str(script), str(flow_path)],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def main():
    global WORK_DIR, CANDIDATES_DIR, START_FLOW, CHECK_SCRIPT

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print config and exit without running")
    parser.add_argument("--start-flow", type=Path, default=DEFAULT_START_FLOW)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES_DIR)
    parser.add_argument("--check-script", type=Path, default=DEFAULT_CHECK_SCRIPT)
    parser.add_argument("--out-flow", type=Path, default=DEFAULT_OUT_FLOW)
    parser.add_argument("--out-check", type=Path, default=DEFAULT_OUT_CHECK)
    parser.add_argument("--maxiter-ab", type=int, default=80)
    parser.add_argument("--maxiter-c", type=int, default=60)
    parser.add_argument("--nc", type=int, default=16)
    parser.add_argument("--lc", type=int, default=16)
    parser.add_argument("--reg-c", type=float, default=2e-4)
    args = parser.parse_args()

    START_FLOW = args.start_flow
    WORK_DIR = args.work_dir
    CANDIDATES_DIR = args.candidates_dir
    CHECK_SCRIPT = args.check_script

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    args.out_flow.parent.mkdir(parents=True, exist_ok=True)
    args.out_check.parent.mkdir(parents=True, exist_ok=True)

    c_start, N_s, L_s = load_flow_json(START_FLOW)
    print(f"Loaded warm start: {START_FLOW} (N={N_s}, L={L_s})", flush=True)
    print(
        f"Plan:\n"
        f"  Branch A: (N={N_s}, L={L_s}, all m<=L) on Solver(16, 24), maxiter={args.maxiter_ab}\n"
        f"  Branch B: sign-reversed (-u), perturbed (1e-3 in m>4) seed under same pseudo-vacuum BC (N={N_s}, L={L_s}) on Solver(16, 24), maxiter={args.maxiter_ab}\n"
        f"  Branch C: spectral expansion (N={args.nc}, L={args.lc}) on Solver(16, 24), reg={args.reg_c}, maxiter={args.maxiter_c}\n"
        f"  Work dir: {WORK_DIR}\n"
        f"  Auto-save threshold: Rm_eval < {SAVE_RM_THRESHOLD} -> {CANDIDATES_DIR}\n"
        f"  Outputs: flow -> {args.out_flow}, check -> {args.out_check} (via {CHECK_SCRIPT})",
        flush=True,
    )
    if args.dry_run:
        return

    c_b_init = make_branch_b_init(c_start, N_s, L_s, perturb_scale=1e-3)

    q = mp.Queue()
    p_a = mp.Process(
        target=_branch_worker,
        args=(
            dict(
                branch_name="branchA",
                c_init=c_start,
                N_u=N_s,
                L_u=L_s,
                N_eval=16,
                L_eval=24,
                maxiter=args.maxiter_ab,
                maxfun=args.maxiter_ab * 3,
                reg_lambda=0.0,
            ),
            q,
        ),
    )
    p_b = mp.Process(
        target=_branch_worker,
        args=(
            dict(
                branch_name="branchB",
                c_init=c_b_init,
                N_u=N_s,
                L_u=L_s,
                N_eval=16,
                L_eval=24,
                maxiter=args.maxiter_ab,
                maxfun=args.maxiter_ab * 3,
                reg_lambda=0.0,
            ),
            q,
        ),
    )

    print("\n=== Launching Parallel Branch A & Branch B ===", flush=True)
    p_a.start()
    p_b.start()
    res_ab = [q.get(), q.get()]
    p_a.join()
    p_b.join()

    best_ab = min(res_ab, key=lambda r: r["best_rm"])
    print(
        f"\n=== Best of A/B: {best_ab['branch']} with Rm={best_ab['best_rm']:.6f} ({best_ab['live_path']}) ===",
        flush=True,
    )

    c_ab, N_ab, L_ab = load_flow_json(best_ab["live_path"])
    c_c_init = embed(c_ab, N_ab, L_ab, args.nc, args.lc)

    print(
        f"\n=== Launching Branch C: Spectral Expansion (N={args.nc}, L={args.lc}) ===",
        flush=True,
    )
    res_c = run_adjoint_lbfgs(
        branch_name="branchC",
        c_init=c_c_init,
        N_u=args.nc,
        L_u=args.lc,
        N_eval=16,
        L_eval=24,
        maxiter=args.maxiter_c,
        maxfun=args.maxiter_c * 3,
        reg_lambda=args.reg_c,
    )

    all_results = res_ab + [res_c]
    overall_best = min(all_results, key=lambda r: r["best_rm"])
    print(
        f"\n=== Campaign Best: {overall_best['branch']} Rm_eval={overall_best['best_rm']:.6f} "
        f"-> {overall_best['best_path']} ===",
        flush=True,
    )

    print("\n=== Running Official check.py Verification on Best Candidate ===", flush=True)
    shutil.copy2(overall_best["best_path"], args.out_flow)
    check_res = run_check_py(args.out_flow, CHECK_SCRIPT)
    with open(args.out_check, "w") as f:
        json.dump(check_res, f, indent=2)
    print(json.dumps(check_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
