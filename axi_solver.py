import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigs
from numpy.polynomial.legendre import leggauss
from scipy.special import lpmv, gammaln

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import Solver, embed, GROWTH, V, radial

class AxiSolver:
    """Exact m_B=1 induction solver for axisymmetric (m=0) velocity fields."""
    def __init__(self, N_B, L_B, N_u_max=8, L_u_max=4):
        self.N = N_B
        self.L = L_B
        self.dim = 2 * L_B * N_B
        nr = 3 * (N_B + L_B // 2) + 8
        nt = 2 * L_B + 3
        rx, rw = leggauss(nr)
        self.r = (rx + 1) / 2
        self.rw = rw / 2
        self.nr = nr
        tx, tw = leggauss(nt)
        self.tw = tw
        self.nt = nt
        st = np.sqrt(1 - tx * tx)

        # m=0 angular basis for velocity (l = 1..L_u_max)
        ls_u = np.arange(1, L_u_max + 1)
        norm0 = np.sqrt((2 * ls_u + 1) / (4 * np.pi))
        p0 = np.array([lpmv(0, int(l), tx) for l in ls_u]) * norm0[:, None]
        pm0 = np.array([lpmv(0, int(l) - 1, tx) for l in ls_u]) * norm0[:, None]
        dy0 = (ls_u[:, None] * tx * p0 - ls_u[:, None] * pm0) / st
        # Fix norm0 on pm0: lpmv(0, l-1) had norm0(l), which is right since dy0 = l*(x*P_l - P_{l-1})/st * norm(l)
        self.p0 = p0      # (L_u_max, nt)
        self.dy0 = dy0    # (L_u_max, nt)

        # m=1 angular basis for magnetic field (l = 1..L_B)
        ls_b = np.arange(1, L_B + 1)
        norm1 = np.exp(0.5 * (np.log((2 * ls_b + 1) / (4 * np.pi)) + gammaln(ls_b) - gammaln(ls_b + 2)))
        p1 = np.array([lpmv(1, int(l), tx) for l in ls_b])
        pm1 = np.array([lpmv(1, int(l) - 1, tx) if l > 1 else np.zeros_like(tx) for l in ls_b])
        dy1 = (ls_b[:, None] * tx * p1 - (ls_b + 1)[:, None] * pm1) / st
        p1 *= norm1[:, None]
        dy1 *= norm1[:, None]
        q1 = p1 / st
        self.p1 = p1      # (L_B, nt)
        self.dy1 = dy1    # (L_B, nt)
        self.q1 = q1      # (L_B, nt)

        self.basis = {}
        self.inv_d = {}
        for l in range(1, L_B + 1):
            ll = l * (l + 1)
            for kind in ("bt", "bp", "ut", "up"):
                if kind in ("ut", "up") and l > L_u_max:
                    continue
                n_max = N_u_max if kind in ("ut", "up") else N_B
                raw = np.array([radial(n, l, kind, self.r) for n in range(1, n_max + 1)])
                f, fp, df = raw.transpose(1, 0, 2)
                if kind in ("ut", "bp"):
                    norm2 = ll * ((ll * f * f / self.r**2 + fp * fp) @ self.rw) / V
                elif kind == "up":
                    norm2 = ll * ((df * df) @ self.rw) / V
                else:
                    norm2 = ll * ((f * f) @ self.rw) / V
                raw /= np.sqrt(norm2)[:, None, None]
                self.basis[l, kind] = raw
            t = self.basis[l, "bt"]
            s = self.basis[l, "bp"]
            dt = -ll * ((t[:, 1] * self.rw) @ t[:, 1].T + ll * (t[:, 0] * self.rw / self.r**2) @ t[:, 0].T) / V
            dp = -ll * (s[:, 2] * self.rw) @ s[:, 2].T / V
            self.inv_d[l, 0] = np.linalg.inv(GROWTH * np.eye(N_B) - dt)
            self.inv_d[l, 1] = np.linalg.inv(GROWTH * np.eye(N_B) - dp)

        # Precompute stacked radial arrays for vectorized matvec
        self.ll_b = np.arange(1, L_B + 1) * np.arange(2, L_B + 2)
        self.bt0 = np.array([self.basis[l, "bt"][:, 0] for l in range(1, L_B + 1)])  # (L_B, N_B, nr)
        self.bt1 = np.array([self.basis[l, "bt"][:, 1] for l in range(1, L_B + 1)])
        self.bp0 = np.array([self.basis[l, "bp"][:, 0] for l in range(1, L_B + 1)])
        self.bp1 = np.array([self.basis[l, "bp"][:, 1] for l in range(1, L_B + 1)])
        self.bp2 = np.array([self.basis[l, "bp"][:, 2] for l in range(1, L_B + 1)])
        self.inv_dt_arr = np.array([self.inv_d[l, 0] for l in range(1, L_B + 1)])
        self.inv_dp_arr = np.array([self.inv_d[l, 1] for l in range(1, L_B + 1)])
        self.L_u_max = L_u_max
        self.N_u_max = N_u_max
        self.u = None

    def set_velocity_axi(self, c_t, c_p, N_u, L_u):
        # c_t, c_p have shape (L_u, N_u)
        amps = np.zeros((3, self.nr, L_u))
        for l in range(1, L_u + 1):
            ll = l * (l + 1)
            ut = self.basis[l, "ut"][:N_u]
            up = self.basis[l, "up"][:N_u]
            amps[0, :, l - 1] = (c_p[l - 1] @ (ll * up[:, 0] / self.r**2))
            amps[1, :, l - 1] = (c_p[l - 1] @ (up[:, 1] / self.r))
            amps[2, :, l - 1] = (c_t[l - 1] @ (ut[:, 0] / self.r))
        u0 = amps[0] @ self.p0[:L_u]
        u1 = amps[1] @ self.dy0[:L_u]
        u2 = -amps[2] @ self.dy0[:L_u]
        self.u = np.array([u0, u1, u2])  # (3, nr, nt)

    def induction(self, b):
        # b has shape (2, L_B, N_B)
        b = b.reshape(2, self.L, self.N)
        amp0 = np.einsum("ln,lnr->rl", b[1], self.ll_b[:, None, None] * self.bp0 / self.r**2)
        amp1 = np.einsum("ln,lnr->rl", b[1], self.bp1 / self.r)
        amp2 = np.einsum("ln,lnr->rl", b[0], self.bt0 / self.r)
        b0 = amp0 @ self.p1
        b1 = amp1 @ self.dy1 + 1j * (amp2 @ self.q1)
        b2 = 1j * (amp1 @ self.q1) - amp2 @ self.dy1
        u = self.u
        f0 = u[1] * b2 - u[2] * b1
        f1 = u[2] * b0 - u[0] * b2
        f2 = u[0] * b1 - u[1] * b0
        # Project onto m=1 angular harmonics (note 2*pi factor from phi integral)
        w2p = 2 * np.pi * self.tw
        fy = (f0 * w2p) @ self.p1.T
        fg = (f1 * w2p) @ self.dy1.T - 1j * ((f2 * w2p) @ self.q1.T)
        ft = -1j * ((f1 * w2p) @ self.q1.T) - (f2 * w2p) @ self.dy1.T
        wr = self.rw * self.r**2 / V
        out0 = np.einsum("rl,lnr,r->ln", fy, self.ll_b[:, None, None] * self.bt0 / self.r**2, wr) + \
               np.einsum("rl,lnr,r->ln", fg, self.bt1 / self.r, wr)
        out1 = np.einsum("rl,lnr,r->ln", ft, self.bp2 / self.r, wr)
        return np.array([out0, out1]).ravel()

    def induction_adjoint(self, b):
        b = b.reshape(2, self.L, self.N)
        amp0 = np.einsum("ln,lnr->rl", b[0], self.ll_b[:, None, None] * self.bt0 / self.r**2)
        amp1 = np.einsum("ln,lnr->rl", b[0], self.bt1 / self.r)
        amp2 = np.einsum("ln,lnr->rl", b[1], self.bp2 / self.r)
        c0 = amp0 @ self.p1
        c1 = amp1 @ self.dy1 + 1j * (amp2 @ self.q1)
        c2 = 1j * (amp1 @ self.q1) - amp2 @ self.dy1
        u = self.u
        f0 = c1 * u[2] - c2 * u[1]
        f1 = c2 * u[0] - c0 * u[2]
        f2 = c0 * u[1] - c1 * u[0]
        w2p = 2 * np.pi * self.tw
        fy = (f0 * w2p) @ self.p1.T
        fg = (f1 * w2p) @ self.dy1.T - 1j * ((f2 * w2p) @ self.q1.T)
        ft = -1j * ((f1 * w2p) @ self.q1.T) - (f2 * w2p) @ self.dy1.T
        wr = self.rw * self.r**2 / V
        out0 = np.einsum("rl,lnr,r->ln", ft, self.bt0 / self.r, wr)
        out1 = np.einsum("rl,lnr,r->ln", fy, self.ll_b[:, None, None] * self.bp0 / self.r**2, wr) + \
               np.einsum("rl,lnr,r->ln", fg, self.bp1 / self.r, wr)
        return np.array([out0, out1]).ravel()

    def inv(self, v):
        z = v.reshape(2, self.L, self.N)
        out0 = np.einsum("ln,lmn->lm", z[0], self.inv_dt_arr)
        out1 = np.einsum("ln,lmn->lm", z[1], self.inv_dp_arr)
        return np.array([out0, out1]).ravel()

    def eval_rm_and_grad(self, x_flat, N_u, L_u, b_seed=None, bl_seed=None):
        x = np.asarray(x_flat, dtype=float)
        norm = np.linalg.norm(x)
        x_unit = x / norm
        c_t = x_unit[:L_u * N_u].reshape(L_u, N_u)
        c_p = x_unit[L_u * N_u:].reshape(L_u, N_u)
        self.set_velocity_axi(c_t, c_p, N_u, L_u)

        op = LinearOperator((self.dim, self.dim), matvec=lambda v: self.inv(self.induction(v)), dtype=complex)
        if b_seed is None:
            b_seed = np.random.default_rng(19260817).normal(size=self.dim) + 1j * np.random.default_rng(19260818).normal(size=self.dim)
        vals, vecs = eigs(op, k=1, which="LR", v0=b_seed, tol=1e-9, maxiter=50, ncv=18)
        nu = vals[0]
        if nu.real <= 0 or abs(nu.imag) > 1e-7 or not np.isfinite(nu):
            raise ValueError(f"Non-stationary nu={nu}")
        rm = float((1.0 / nu).real)
        b = vecs[:, 0]
        b /= np.linalg.norm(b)

        dual = LinearOperator((self.dim, self.dim), matvec=lambda v: self.induction_adjoint(self.inv(v)), dtype=complex)
        lvals, lvecs = eigs(dual, k=1, which="LR", v0=(bl_seed if bl_seed is not None else b), tol=1e-9, maxiter=50, ncv=18)
        left = self.inv(lvecs[:, 0])
        left /= np.linalg.norm(left)

        Mb = self.induction(b)
        denom = np.vdot(left, Mb)
        if abs(denom) < 1e-12:
            raise ValueError("Zero overlap")

        # Grid fields b(r,theta) and curl(left)(r,theta)
        b3 = b.reshape(2, self.L, self.N)
        amp0 = np.einsum("ln,lnr->rl", b3[1], self.ll_b[:, None, None] * self.bp0 / self.r**2)
        amp1 = np.einsum("ln,lnr->rl", b3[1], self.bp1 / self.r)
        amp2 = np.einsum("ln,lnr->rl", b3[0], self.bt0 / self.r)
        bg0 = amp0 @ self.p1
        bg1 = amp1 @ self.dy1 + 1j * (amp2 @ self.q1)
        bg2 = 1j * (amp1 @ self.q1) - amp2 @ self.dy1

        l3 = left.reshape(2, self.L, self.N)
        lamp0 = np.einsum("ln,lnr->rl", l3[0], self.ll_b[:, None, None] * self.bt0 / self.r**2)
        lamp1 = np.einsum("ln,lnr->rl", l3[0], self.bt1 / self.r)
        lamp2 = np.einsum("ln,lnr->rl", l3[1], self.bp2 / self.r)
        w0 = np.conj(lamp0 @ self.p1)
        w1 = np.conj(lamp1 @ self.dy1 + 1j * (lamp2 @ self.q1))
        w2 = np.conj(1j * (lamp1 @ self.q1) - lamp2 @ self.dy1)

        g0 = bg1 * w2 - bg2 * w1
        g1 = bg2 * w0 - bg0 * w2
        g2 = bg0 * w1 - bg1 * w0

        w2p = 2 * np.pi * self.tw
        fy = (g0 * w2p) @ self.p0[:L_u].T
        fg = (g1 * w2p) @ self.dy0[:L_u].T
        ft = -(g2 * w2p) @ self.dy0[:L_u].T
        wr = self.rw * self.r**2 / V

        gt = np.zeros((L_u, N_u), dtype=complex)
        gp = np.zeros((L_u, N_u), dtype=complex)
        for l in range(1, L_u + 1):
            ll = l * (l + 1)
            ut = self.basis[l, "ut"][:N_u]
            up = self.basis[l, "up"][:N_u]
            gt[l - 1] = (ft[:, l - 1] * wr / self.r) @ ut[:, 0].T
            gp[l - 1] = (fy[:, l - 1] * wr / self.r**2) @ (ll * up[:, 0]).T + (fg[:, l - 1] * wr / self.r) @ up[:, 1].T

        g_unit = -rm * (np.concatenate([gt.ravel(), gp.ravel()]) / denom).real
        grad = (g_unit - np.dot(g_unit, x_unit) * x_unit) / norm
        return rm, grad, b, left

if __name__ == "__main__":
    axi = AxiSolver(10, 14, N_u_max=8, L_u_max=4)
    # Test s2^0 + t2^0 (L_u=2, N_u=1)
    ct = np.zeros((2, 1)); cp = np.zeros((2, 1))
    ct[1, 0] = 1.0; cp[1, 0] = 1.0
    t0 = time.perf_counter()
    rm, grad, b, bl = axi.eval_rm_and_grad(np.concatenate([ct.ravel(), cp.ravel()]), 1, 2)
    print(f"AxiSolver(10, 14) s2t2: Rm = {rm:.8f} in {time.perf_counter()-t0:.3f}s")
    # Quick FD check
    x0 = np.array([0.0, 1.0, 0.0, 1.0])
    rm0, g0, b0, bl0 = axi.eval_rm_and_grad(x0, 1, 2)
    eps = 1e-6
    for i in range(4):
        xp = x0.copy(); xp[i] += eps
        xm = x0.copy(); xm[i] -= eps
        rmp, _, _, _ = axi.eval_rm_and_grad(xp, 1, 2, b0, bl0)
        rmm, _, _, _ = axi.eval_rm_and_grad(xm, 1, 2, b0, bl0)
        fd = (rmp - rmm) / (2 * eps)
        print(f"  i={i}: analytic={g0[i]:+.6f} fd={fd:+.6f} diff={abs(g0[i]-fd):.2e}")