import json
import multiprocessing as mp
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

_W = {}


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


def eval_objective_point(s, inv_d, xv, c_template, mask, N_u, L_u, b_seed, tol, eigs_maxiter, ncv):
    cf = np.zeros_like(c_template)
    cf[mask] = xv
    try:
        rm, b = eval_3d_rm_only(
            s, inv_d, cf, N_u, L_u, b_seed,
            tol=tol, maxiter=eigs_maxiter, ncv=ncv,
        )
        return float(np.log(rm)), rm, b, None, None
    except ComplexEigenvalueError as exc:
        return 1e6 + 1e9 * exc.imag_abs, None, None, "complex", exc.nu
    except Exception as exc:
        return 1e6, None, None, "err", str(exc)


def _init_worker(N_s, L_s, N_u, L_u, mask, eps, tol, eigs_maxiter, ncv, sh_x, sh_b_re, sh_b_im, sh_has_b):
    s = Solver(N_s, L_s)
    inv_d = {key: np.linalg.inv(GROWTH * np.eye(s.N) - d) for key, d in s.diff.items()}
    _W["s"] = s
    _W["inv_d"] = inv_d
    _W["N_u"] = N_u
    _W["L_u"] = L_u
    _W["mask"] = mask
    _W["c_template"] = np.zeros(len(mask), dtype=float)
    _W["eps"] = eps
    _W["tol"] = tol
    _W["eigs_maxiter"] = eigs_maxiter
    _W["ncv"] = ncv
    _W["sh_x"] = sh_x
    _W["sh_b_re"] = sh_b_re
    _W["sh_b_im"] = sh_b_im
    _W["sh_has_b"] = sh_has_b


def _worker_eval_idx(idx):
    xv = np.frombuffer(_W["sh_x"], dtype=np.float64).copy()
    xv[idx] += _W["eps"]
    if _W["sh_has_b"].value:
        b_seed = np.frombuffer(_W["sh_b_re"], dtype=np.float64) + 1j * np.frombuffer(_W["sh_b_im"], dtype=np.float64)
    else:
        b_seed = None
    val, rm, _, err_kind, _ = eval_objective_point(
        _W["s"],
        _W["inv_d"],
        xv,
        _W["c_template"],
        _W["mask"],
        _W["N_u"],
        _W["L_u"],
        b_seed,
        _W["tol"],
        _W["eigs_maxiter"],
        _W["ncv"],
    )
    return val, rm, err_kind


def run_lbfgs_parallel(
    s,
    inv_d,
    c_init,
    N_u,
    L_u,
    mask,
    maxiter=25,
    maxfun=40000,
    eps=1e-6,
    ftol=1e-11,
    gtol=1e-8,
    tag="LBFGS_PAR",
    global_best=None,
    tol=1e-7,
    eigs_maxiter=30,
    ncv=16,
    n_workers=None,
):
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    x = c_init[mask].copy()
    n_dof = len(x)
    c_template = np.zeros_like(c_init)

    state = {
        "b": None,
        "best_rm": 1e9,
        "best_x": (x / np.linalg.norm(x)).copy(),
        "evals": 0,
        "jac_calls": 0,
        "complex_hits": 0,
        "err_hits": 0,
        "last_key": None,
        "last_val": None,
    }

    sh_x = mp.RawArray("d", n_dof)
    sh_b_re = mp.RawArray("d", s.dim)
    sh_b_im = mp.RawArray("d", s.dim)
    sh_has_b = mp.RawValue("i", 0)
    chunksize = max(1, n_dof // (n_workers * 4))

    def record_best(rm, xv_best, source_tag):
        if rm is None or rm >= state["best_rm"]:
            return
        state["best_rm"] = rm
        state["best_x"] = (xv_best / np.linalg.norm(xv_best)).copy()
        print(f"  [{source_tag} eval {state['evals']}] Rm={rm:.6f}", flush=True)
        if global_best is None or rm < global_best["rm"]:
            c_save = np.zeros_like(c_init)
            c_save[mask] = state["best_x"]
            c_save /= np.linalg.norm(c_save)
            if global_best is not None:
                global_best["rm"] = rm
                global_best["c"] = c_save
            save_flow_json(c_save, N_u, L_u, [WORK_FLOW, BACKUP_LIVE])

    def obj(xv):
        xv = np.asarray(xv, dtype=float)
        key = xv.tobytes()
        if state["last_key"] == key and state["last_val"] is not None:
            return state["last_val"]

        state["evals"] += 1
        val, rm, b, err_kind, err_detail = eval_objective_point(
            s, inv_d, xv, c_template, mask, N_u, L_u, state["b"],
            tol, eigs_maxiter, ncv,
        )
        if b is not None:
            state["b"] = b
        if err_kind == "complex":
            state["complex_hits"] += 1
            if state["complex_hits"] <= 5 or state["complex_hits"] % 20 == 0:
                print(f"  [{tag} eval {state['evals']}] complex nu={err_detail:.3e}, backtracking", flush=True)
        elif err_kind == "err":
            state["err_hits"] += 1
            if state["err_hits"] <= 5 or state["err_hits"] % 20 == 0:
                print(f"  [{tag} eval {state['evals']}] err: {err_detail}", flush=True)
        else:
            record_best(rm, xv, tag)

        state["last_key"] = key
        state["last_val"] = val
        return val

    t0 = time.perf_counter()
    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(s.N, s.L, N_u, L_u, mask, eps, tol, eigs_maxiter, ncv, sh_x, sh_b_re, sh_b_im, sh_has_b),
    ) as pool:
        def jac(xv):
            xv = np.asarray(xv, dtype=float)
            f0 = obj(xv)
            state["jac_calls"] += 1
            t_j = time.perf_counter()

            np.copyto(np.frombuffer(sh_x, dtype=np.float64), xv)
            if state["b"] is not None:
                np.copyto(np.frombuffer(sh_b_re, dtype=np.float64), state["b"].real)
                np.copyto(np.frombuffer(sh_b_im, dtype=np.float64), state["b"].imag)
                sh_has_b.value = 1
            else:
                sh_has_b.value = 0

            results = pool.map(_worker_eval_idx, range(n_dof), chunksize=chunksize)
            vals = np.array([r[0] for r in results], dtype=float)
            grad = (vals - f0) / eps

            best_idx = -1
            best_pert_rm = state["best_rm"]
            for i, (_, rm_i, _) in enumerate(results):
                if rm_i is not None and rm_i < best_pert_rm:
                    best_pert_rm = rm_i
                    best_idx = i
            if best_idx >= 0:
                xv_pert = xv.copy()
                xv_pert[best_idx] += eps
                record_best(best_pert_rm, xv_pert, f"{tag}_jac")

            dt_j = time.perf_counter() - t_j
            gnorm = float(np.linalg.norm(grad))
            print(
                f"  [{tag} jac {state['jac_calls']}] |grad|={gnorm:.3e}, "
                f"best_Rm={state['best_rm']:.6f}, dt={dt_j:.1f}s",
                flush=True,
            )
            return grad

        res = minimize(
            obj,
            x,
            method="L-BFGS-B",
            jac=jac,
            options={
                "maxfun": maxfun,
                "maxiter": maxiter,
                "ftol": ftol,
                "gtol": gtol,
            },
        )

    dt = time.perf_counter() - t0
    cf = np.zeros_like(c_init)
    cf[mask] = state["best_x"]
    cf /= np.linalg.norm(cf)
    print(
        f"Done {tag}: Rm={state['best_rm']:.6f} in {state['evals']} evals, {state['jac_calls']} jac calls "
        f"(complex={state['complex_hits']}, err={state['err_hits']}, status={res.status}, {dt:.1f}s)",
        flush=True,
    )
    return cf, state["best_rm"]


if __name__ == "__main__":
    n_cpus = os.cpu_count() or 1
    print(f"Stage 7 Parallel L-BFGS-B starting with nproc={n_cpus}", flush=True)

    c_start, N_s, L_s = load_flow_json(START_FLOW)
    N_u, L_u = 12, 8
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

    print("\n=== Phase 1: Parallel FD L-BFGS-B on (12, 18) (maxiter=25, maxfun=40000, eps=1e-6, ftol=1e-11, gtol=1e-8) ===", flush=True)
    c_p1, rm_low = run_lbfgs_parallel(
        s12, inv12, c_init, N_u, L_u, mask_full,
        maxiter=25, maxfun=40000, eps=1e-6, ftol=1e-11, gtol=1e-8,
        tag="P1_par_12x18", global_best=global_best,
        n_workers=n_cpus,
    )

    print(f"\n=== Phase 2: Parallel FD polish on (14, 22) (maxiter=6, eps=1e-6, from Rm_12x18={rm_low:.6f}) ===", flush=True)
    s14 = Solver(14, 22)
    inv14 = {key: np.linalg.inv(GROWTH * np.eye(s14.N) - d) for key, d in s14.diff.items()}
    polish_best = {"rm": 1e9, "c": c_p1.copy()}
    c_final, rm_high = run_lbfgs_parallel(
        s14, inv14, c_p1, N_u, L_u, mask_full,
        maxiter=6, maxfun=40000, eps=1e-6, ftol=1e-11, gtol=1e-8,
        tag="P2_par_14x22", global_best=polish_best,
        tol=1e-8, eigs_maxiter=35, ncv=16,
        n_workers=n_cpus,
    )

    save_flow_json(c_final, N_u, L_u, [WORK_FLOW, BACKUP_LIVE, BACKUP_FINAL])
    print(f"Final Stage 7 Rm={rm_high:.6f} saved to {WORK_FLOW} and {BACKUP_FINAL}", flush=True)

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
