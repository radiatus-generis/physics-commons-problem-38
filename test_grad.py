import os, sys, time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import Solver, embed, GROWTH, V

def eval_rm_and_grad(s, c_vel, N_u, L_u, b_seed=None, bl_seed=None):
    """Evaluate Rm and exact analytical gradient dRm/dc_vel on Solver s."""
    c_vel = np.asarray(c_vel, dtype=float)
    norm = np.linalg.norm(c_vel)
    c_unit = c_vel / norm
    u_coef = embed(c_unit, N_u, L_u, s.N, s.L)
    s.set_velocity(u_coef)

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
    if b_seed is None:
        b_seed = np.random.default_rng(19260817).normal(size=s.dim)
    vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=1e-9, maxiter=40, ncv=16)
    nu = vals[0]
    if nu.real <= 0 or abs(nu.imag) > 1e-7 or not np.isfinite(nu):
        raise ValueError(f"Non-stationary nu={nu}")
    rm = float((1.0 / nu).real)
    b = vecs[:, 0]
    b /= np.linalg.norm(b)

    dual = LinearOperator((s.dim, s.dim), matvec=lambda v: s.induction_adjoint(inv(v)), dtype=complex)
    lvals, lvecs = eigs(dual, k=1, which="LR", v0=(bl_seed if bl_seed is not None else b), tol=1e-9, maxiter=40, ncv=16)
    left = inv(lvecs[:, 0])
    left /= np.linalg.norm(left)

    Mb = s.induction(b)
    denom = np.vdot(left, Mb).real
    if abs(denom) < 1e-12:
        raise ValueError("Zero overlap")

    # Exact adjoint gradient: g(r) = b(r) x (curl b_L(r))*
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
    for l in range(1, L_u + 1):
        sl = slice(l*l - 1, (l+1)**2 - 1)
        ll = l * (l + 1)
        ut = s.basis[l, "ut"][:N_u]
        up = s.basis[l, "up"][:N_u]
        grad_full[0, sl] = (ft[:, sl].T @ (ut[:, 0] * wr / s.r).T).real
        grad_full[1, sl] = (
            fy[:, sl].T @ (ll * up[:, 0] * wr / s.r**2).T
            + fg[:, sl].T @ (up[:, 1] * wr / s.r).T
        ).real

    dRm_dc_unit = -rm * grad_full.ravel() / denom
    # Project onto tangent space of unit sphere and scale by 1/norm
    dRm_dc = (dRm_dc_unit - np.dot(dRm_dc_unit, c_unit) * c_unit) / norm
    return rm, dRm_dc, b, left

if __name__ == "__main__":
    s = Solver(8, 12)
    N_u, L_u = 2, 2
    H_u = L_u * (L_u + 2)
    c = np.zeros((2, H_u, N_u))
    c[0, 3, 0] = 1.0
    c[1, 3, 0] = 1.0
    c = c.ravel()
    rm0, grad, b0, bl0 = eval_rm_and_grad(s, c, N_u, L_u)
    print(f"Rm0 = {rm0:.8f}")
    eps = 1e-6
    for idx in [3*N_u + 0, 3*N_u + 1, H_u*N_u + 3*N_u + 0, H_u*N_u + 3*N_u + 1]:
        cp = c.copy(); cp[idx] += eps
        cm = c.copy(); cm[idx] -= eps
        rmp, _, _, _ = eval_rm_and_grad(s, cp, N_u, L_u, b0, bl0)
        rmm, _, _, _ = eval_rm_and_grad(s, cm, N_u, L_u, b0, bl0)
        fd = (rmp - rmm) / (2 * eps)
        print(f"idx={idx:2d}: analytic={grad[idx]:+.8f}, fd={fd:+.8f}, err={abs(grad[idx]-fd):.2e}")
EOF