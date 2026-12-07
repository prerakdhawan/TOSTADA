"""
Weights in the objective and gradient of ``Optimization``.

``WeightedOptimization`` is a subclass of ``Optimization``. It reuses the ROI (``build_roi``), the overlap term
(``overlap_and_grad``) and all settings, and adds ``objective_and_grad_weighted``, which follows
``objective_and_grad`` step by step but gives every point a (complex) weight w_j = u_j + i v_j.

Computation (sign exp(+i q.r) as in ``Sk_jax_custom``; c_j = cos(q.r_j), s_j = sin(q.r_j)):

    A = sum_j (u_j c_j - v_j s_j),   B = sum_j (u_j s_j + v_j c_j)     (weighted)
    A0 = sum_j c_j,                   B0 = sum_j s_j                    (unweighted, same c_j, s_j)
    S = (A^2 + B^2) / N,              S0 = (A0^2 + B0^2) / N
    phi = sum_q W (S - T)^2 / sum_q W  [+ g * phi_r]

Gradient with f = 2 W (S - T) / sum W:

    d phi / d r_j = (2/N) sum_q f q (B a_j - A b_j),   a_j = u_j c_j - v_j s_j,  b_j = u_j s_j + v_j c_j
    d phi / d u_j = (2/N) sum_q f (A c_j + B s_j)
    d phi / d v_j = (2/N) sum_q f (B c_j - A s_j)

For w_j = 1, a_j = c_j and b_j = s_j: exactly the value and position gradient of ``objective_and_grad``.

Overlap: the overlap term depends on the positions only, never on the weights.
- real space (default, as ``Optimization``): ``overlap_and_grad`` over the distances r_ij.
- k-space (optional, ``u_roi``): phi_r = sum_q U_q (S0 - 1) with the *unweighted* S0, built from the same
  c_j, s_j as S (no second evaluation of exp(i q.r)).

Normalisation: S = |rho_w|^2 / N as in ``Sk_jax_custom``; with sum w = N, equal weights w = 1 give exactly the
unweighted structure factor.

Sign convention: because ``Sk_jax_custom`` uses exp(+i q.r), S(q) here is the physical S(-q) for complex weights.
For targets without point symmetry this decides which way round the image appears in S.

Optimization: ``optimize_weighted`` optimizes positions and weights with L-BFGS-B (as ``optimize``), the weights
inside box bounds. The normalisation sum w = N is an equality constraint that L-BFGS-B does not know; it is enforced
with an augmented Lagrangian: several L-BFGS-B runs on

    L = phi + sum_k lambda_k c_k + (mu / 2) sum_k c_k^2,

after each run lambda_k <- lambda_k + mu c_k, until max |c_k| < ctol. Bounds hold exactly, the normalisation up to
ctol.
"""
import time
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from tostada.Optimization import Optimization
from tostada.PointDistribution import PointDistribution

__all__ = ["WeightedOptimization", "WeightedResult"]


@dataclass
class WeightedResult:
    """Result of :meth:`WeightedOptimization.optimize_weighted`.

    Attributes
    ----------
    positions : ndarray (N, 2)    all positions, order [free points, masked points]
    weights : ndarray (N,)        weights in the same order (complex)
    start_positions, start_weights : as above, before the optimization
    phi_S_start, phi_S : float    target term sum W (S - T)^2 / sum W, without the overlap term
    constraint : float            max |c_k| of the normalisation at the end (0 without normalisation)
    r_min : float                 smallest pair distance at the end (periodic box)
    n_iter : int                  L-BFGS-B iterations, summed over all outer steps
    n_outer : int                 number of outer steps (Lagrange updates)
    runtime : float               seconds
    history : list of dict        per outer step: phi_S, constraint, mu, iterations, message
    """
    positions: np.ndarray
    weights: np.ndarray
    start_positions: np.ndarray
    start_weights: np.ndarray
    phi_S_start: float
    phi_S: float
    constraint: float
    r_min: float
    n_iter: int
    n_outer: int
    runtime: float
    history: list = field(default_factory=list)

    @property
    def mean_sq(self):
        """<|w|^2> = sum |w|^2 / N: background of S for uncorrelated positions (1 for w = 1).

        Only a characteristic of the weights, not a normalisation (that is sum w = N).
        """
        return float(np.mean(np.abs(self.weights) ** 2))


class WeightedOptimization(Optimization):
    """``Optimization`` with weights in the objective and gradient.

    Parameters as ``Optimization(Distribution, Qmax, Target)``. ``Target`` may contain NaN (vectors that are not
    prescribed, see ``targets.target_grid_from_image``).
    """

    def prepare(self, q_f, D0=0.0, masked_pos=None, verbose=None, **kwargs):
        """Build the ROI (unless already built with these settings) and set the box length and the masked positions.

        Only needed to call ``objective_and_grad_weighted`` directly; ``optimize_weighted`` does this itself.
        kwargs: ``mask_mode``, ``q_f2``, ``g_trend``, ``s_trend``, ``batch_size`` as in ``optimize``.
        """
        if verbose is not None:
            self.verbose = bool(verbose)
        self.ensure_roi(q_f, q_f2=kwargs.get("q_f2"), mode=kwargs.get("mask_mode", "radial"),
                        s_trend=kwargs.get("s_trend", "hard"), D0=D0, g_trend=kwargs.get("g_trend", "linear"),
                        batch_size=kwargs.get("batch_size", 1))
        self._L = jnp.asarray(self.Distribution.BoxSize[:2], dtype=jnp.float64)
        self.masked_pos = (jnp.zeros((0, 2), dtype=jnp.float64) if masked_pos is None
                           else jnp.asarray(masked_pos, dtype=jnp.float64))
        return self

    @staticmethod
    def _trig(pos, KX, KY, precision):
        """cos(q.r_j) and sin(q.r_j) for all points and ROI vectors (N, M).

        precision='float32' as ``objective_and_grad`` (argument reduced to [-pi, pi], trigonometry in float32),
        'float64' for exact gradient checks.
        """
        arg = pos[:, 0:1] * KX[None, :] + pos[:, 1:2] * KY[None, :]
        if precision == "float32":
            arg = (arg - 2 * jnp.pi * jnp.round(arg / (2 * jnp.pi))).astype(jnp.float32)
        return jnp.cos(arg).astype(jnp.float64), jnp.sin(arg).astype(jnp.float64)

    def objective_and_grad_weighted(self, pos, w, masked_pos, KX, KY, T, D0, **kwargs):
        """Objective and analytic gradient with weights, over the ROI vectors only.

        Parameters
        ----------
        pos : (n_free, 2)        free positions
        w : (n_free + n_masked,) weights of all points, order [free points, masked points]; real or complex (w = u + i v)
        masked_pos : (n_masked, 2) fixed positions (their weights may still be free)
        KX, KY, T : ROI vectors and target (as ``self.KX_roi``, ``self.KY_roi``, ``self.T_roi``)
        D0 : float               minimum distance of the real-space overlap term (0: no term)

        kwargs: ``g_weight`` (weight of the overlap term, default 1), ``g_trend``, ``D0g`` as ``objective_and_grad``;
        ``u_roi`` (M,) optional k-space overlap term with the unweighted S0;
        ``precision`` 'float32' (as ``objective_and_grad``) or 'float64'.

        Returns
        -------
        phi : float
        grad_pos : (2 n_free,)   gradient w.r.t. the free positions (x0, y0, x1, y1, ...)
        grad_u, grad_v : (n_free + n_masked,) gradient w.r.t. real and imaginary part of the weights
        """
        precision = kwargs.get("precision", "float32")
        n_free = pos.shape[0]
        N = n_free + masked_pos.shape[0]
        w = jnp.asarray(w)
        u = jnp.real(w).astype(jnp.float64)
        v = jnp.imag(w).astype(jnp.float64)

        # cos/sin once: free points in float32, masked points in float64 (as objective_and_grad)
        c, s = self._trig(pos, KX, KY, precision)
        if masked_pos.shape[0] > 0:
            cm, sm = self._trig(masked_pos, KX, KY, "float64")
            c = jnp.vstack([c, cm])
            s = jnp.vstack([s, sm])

        # weighted sums (for S) and unweighted sums (for S0) from the same c, s
        a = u[:, None] * c - v[:, None] * s
        b = u[:, None] * s + v[:, None] * c
        A = jnp.sum(a, axis=0)
        B = jnp.sum(b, axis=0)
        S = (A**2 + B**2) / N

        # objective and f = d phi / d S
        W, sumW = self.W_roi, self.sumW_roi
        d = S - T
        phi = jnp.sum(W * d**2) / sumW
        f = 2.0 * W * d / sumW

        # gradient w.r.t. the free positions
        h = f[None, :] * (B[None, :] * a[:n_free] - A[None, :] * b[:n_free])
        gx = (2.0 / N) * jnp.sum(h * KX[None, :], axis=1)
        gy = (2.0 / N) * jnp.sum(h * KY[None, :], axis=1)
        grad_pos = jnp.column_stack([gx, gy]).ravel()

        # gradient w.r.t. the weights (all points)
        grad_u = (2.0 / N) * jnp.sum(f[None, :] * (A[None, :] * c + B[None, :] * s), axis=1)
        grad_v = (2.0 / N) * jnp.sum(f[None, :] * (B[None, :] * c - A[None, :] * s), axis=1)

        # unweighted structure factor from the same c, s (for a k-space overlap term and for checks)
        A0 = jnp.sum(c, axis=0)
        B0 = jnp.sum(s, axis=0)
        S0 = (A0**2 + B0**2) / N
        self.last_S, self.last_S0 = S, S0

        gw = kwargs.get("g_weight", 1.0)

        # optional k-space overlap term: S0 only, the weights do not enter
        u_roi = kwargs.get("u_roi")
        if u_roi is not None:
            phi = phi + gw * jnp.sum(u_roi * (S0 - 1.0))
            h0 = u_roi[None, :] * (B0[None, :] * c[:n_free] - A0[None, :] * s[:n_free])
            g0x = (2.0 / N) * jnp.sum(h0 * KX[None, :], axis=1)
            g0y = (2.0 / N) * jnp.sum(h0 * KY[None, :], axis=1)
            grad_pos = grad_pos + gw * jnp.column_stack([g0x, g0y]).ravel()

        # real-space overlap term as objective_and_grad: depends on the positions only
        if (D0 != 0) and (getattr(self, "_Vtab", None) is not None):
            go, gg = self.overlap_and_grad(pos, masked_pos, kwargs.get("D0g", D0),
                                           g_trend=kwargs.get("g_trend", "linear"))
            phi = phi + gw * go
            grad_pos = grad_pos + gw * gg

        return phi, grad_pos, grad_u, grad_v

    # ------------------------------------------------------------------------------------------------
    # Optimization with weights, bounds and normalisation
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _weights_from_params(p, mode, n, f0):
        """Parameters -> real and imaginary part of the weights (u, v).

        mode 'real':    p = u (n),            w = u
        mode 'complex': p = [u (n), v (n)],   w = u + i v
        mode 'phase':   p = [theta (n), (f0)] w = f0 e^{i theta}; f0 is the last parameter if it is free
        """
        if mode == "real":
            return p, np.zeros(n)
        if mode == "complex":
            return p[:n], p[n:2 * n]
        theta = p[:n]
        amp = p[n] if p.size > n else f0
        return amp * np.cos(theta), amp * np.sin(theta)

    @staticmethod
    def _grad_to_params(gu, gv, p, mode, n, f0):
        """Chain rule: gradient w.r.t. (u, v) -> gradient w.r.t. the weight parameters."""
        if mode == "real":
            return gu
        if mode == "complex":
            return np.concatenate([gu, gv])
        theta = p[:n]
        amp = p[n] if p.size > n else f0
        g_theta = amp * (-np.sin(theta) * gu + np.cos(theta) * gv)
        if p.size > n:
            g_amp = np.sum(np.cos(theta) * gu + np.sin(theta) * gv)
            return np.concatenate([g_theta, [g_amp]])
        return g_theta

    @staticmethod
    def _constraints(u, v, norm, mode):
        """Normalisation as constraints c_k = 0 and their derivatives w.r.t. u and v.

        'sum': c = sum w / N - 1 (one constraint for real weights, otherwise real and imaginary part)
        None:  no constraint
        Returns: c (K,), dc_du (K, N), dc_dv (K, N)
        """
        n = u.size
        if norm is None:
            return np.zeros(0), np.zeros((0, n)), np.zeros((0, n))
        if norm != "sum":
            raise ValueError("norm must be 'sum' or None")
        one = np.full(n, 1.0 / n)
        zero = np.zeros(n)
        if mode == "real":
            return np.array([np.mean(u) - 1.0]), one[None, :], zero[None, :]
        c = np.array([np.mean(u) - 1.0, np.mean(v)])
        return c, np.vstack([one, zero]), np.vstack([zero, one])

    def optimize_weighted(self, q_f, weights="real", w0=None, w_bounds=(0.0, 2.0), w_bounds_im=None,
                          norm="sum", move_positions=True, positions=None, masked_pos=None, D0=0.0,
                          g_weight=1.0, f0=1.0, fit_f0=False, f0_bounds=(0.0, None), maxiter=2000, tol=1e-8,
                          ctol=1e-8, mu=10.0, max_outer=20, verbose=None, **kwargs):
        """Optimize positions and weights.

        Parameters
        ----------
        q_f : float                    ROI as in ``optimize`` (builds the ROI unless already built with these settings)
        weights : 'real' | 'complex' | 'phase'
            'real': w real; 'complex': w = u + i v free; 'phase': w_j = f0 e^{i theta_j} (phases only,
            with ``fit_f0=True`` additionally one common amplitude f0).
        w0 : (N,) | None               start weights [free points, masked points]; None: all 1.
                                       For 'phase' only the phase of w0 counts (start f0 = ``f0``).
        w_bounds : (lo, hi)            bounds for Re w ('real', 'complex'); None in a component = open
        w_bounds_im : (lo, hi) | None  bounds for Im w ('complex'); None: (-hi, hi) with hi from w_bounds
        norm : 'sum' | None            sum w = N or no normalisation
        move_positions : bool          False: only the weights change, all positions stay fixed
        positions, masked_pos          free start and masked positions as in ``optimize``
        D0, g_weight                   overlap term as ``optimize`` (only acts if positions are free)
        f0, fit_f0, f0_bounds          amplitude for weights='phase'
        maxiter, tol                   per L-BFGS-B run (as ``optimize``)
        ctol, mu, max_outer            accuracy of the normalisation, initial penalty, at most this many runs
        verbose : bool | None          print ROI and per-run progress; None keeps self.verbose
        kwargs                         to ``prepare`` (mask_mode, q_f2, g_trend, s_trend) and
                                       ``objective_and_grad_weighted`` (precision, u_roi, D0g)

        Returns
        -------
        WeightedResult; also ``self.opt_positions``, ``self.opt_weights``, ``self.results``.
        """
        t0 = time.time()
        if verbose is not None:
            self.verbose = bool(verbose)

        # build the ROI (if needed) and fix the start values
        self.prepare(q_f, D0=D0, **kwargs)
        if move_positions and D0 != 0 and getattr(self, "_Vtab", None) is None:
            raise ValueError("D0 > 0 but the overlap table is missing (build_roi only creates it with D0 > 0)")
        free = np.asarray(self.Distribution.positions)[:, :2] if positions is None else np.asarray(positions)
        free = np.asarray(free, float).reshape(-1, 2)
        masked = np.zeros((0, 2)) if masked_pos is None else np.asarray(masked_pos, float).reshape(-1, 2)
        if not move_positions:                     # fix all points, only the weights are free
            masked = np.vstack([free, masked])
            free = np.zeros((0, 2))
            D0 = 0.0                               # overlap depends on the positions only: constant
        self.masked_pos = jnp.asarray(masked)
        n = free.shape[0] + masked.shape[0]
        w_start = np.ones(n, complex) if w0 is None else np.asarray(w0, complex)
        if w_start.size != n:
            raise ValueError(f"w0 has {w_start.size} entries, expected {n}")
        if weights not in ("real", "complex", "phase"):
            raise ValueError("weights must be 'real', 'complex' or 'phase'")

        # weight parameters and their bounds
        lo, hi = w_bounds
        if weights == "real":
            p0 = w_start.real.copy()
            pb = [(lo, hi)] * n
        elif weights == "complex":
            lo_i, hi_i = w_bounds_im if w_bounds_im is not None else (
                (None if hi is None else -hi), hi)
            p0 = np.concatenate([w_start.real, w_start.imag])
            pb = [(lo, hi)] * n + [(lo_i, hi_i)] * n
        else:
            p0 = np.angle(w_start)
            pb = [(None, None)] * n
            if fit_f0:
                p0 = np.concatenate([p0, [f0]])
                pb = pb + [tuple(f0_bounds)]
        if norm == "sum" and weights != "phase" and lo is not None and hi is not None and not (lo <= 1 <= hi):
            raise ValueError("sum w = N cannot be met with these bounds (lo <= 1 <= hi is required)")

        # positions without bounds as in optimize (periodic box, B20); wrapped into the box at the end
        xb = [(None, None)] * free.size
        n_pos = free.size
        bounds = xb + pb
        lower = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
        upper = np.array([np.inf if b[1] is None else b[1] for b in bounds])
        x = np.concatenate([free.ravel(), np.clip(p0, lower[n_pos:], upper[n_pos:])])

        active = lower < upper                     # lo == hi: parameter fixed, not passed to L-BFGS-B
        if not active.any():
            raise ValueError("all parameters are fixed by the bounds")

        KX, KY, T = self.KX_roi, self.KY_roi, self.T_roi
        okw = {k: kwargs[k] for k in ("precision", "u_roi", "D0g", "g_trend") if k in kwargs}

        def split(x):
            pos = jnp.asarray(x[:n_pos].reshape(-1, 2))
            u, v = self._weights_from_params(x[n_pos:], weights, n, f0)
            return pos, u, v

        def phi_and_grad(x):
            """phi (with overlap) and gradient w.r.t. all parameters."""
            pos, u, v = split(x)
            val, gp, gu, gv = self.objective_and_grad_weighted(pos, u + 1j * v, self.masked_pos, KX, KY, T, D0,
                                                               g_weight=g_weight, **okw)
            gw = self._grad_to_params(np.asarray(gu), np.asarray(gv), x[n_pos:], weights, n, f0)
            return float(val), np.concatenate([np.asarray(gp, float), gw])

        def phi_S_only(x):
            """Target term without overlap, in float64 (for the history and the result)."""
            pos, u, v = split(x)
            return self.phi_S(np.vstack([np.asarray(pos), masked]), u + 1j * v)

        phi_S_start = phi_S_only(x)
        lam = np.zeros(len(self._constraints(np.ones(n), np.zeros(n), norm, weights)[0]))
        history = []
        results = []
        n_iter = 0
        c_old = np.inf

        # outer loop: augmented Lagrangian (exactly one run without normalisation)
        for outer in range(max_outer):

            def lagrangian(x, lam=lam, mu=mu):
                val, g = phi_and_grad(x)
                _, u, v = split(x)
                c, dcu, dcv = self._constraints(u, v, norm, weights)
                if c.size:
                    coef = lam + mu * c                             # d/dc (lam c + mu/2 c^2)
                    val += float(np.sum(lam * c + 0.5 * mu * c**2))
                    g_w = self._grad_to_params(coef @ dcu, coef @ dcv, x[n_pos:], weights, n, f0)
                    g = g.copy()
                    g[n_pos:] += g_w
                return val, g

            # pass only the free parameters (lo < hi) to L-BFGS-B: fixed weights would otherwise enter the
            # curvature estimate (y vectors) through their gradient
            def reduced(z, x_full=x, lagrangian=lagrangian):
                xx = x_full.copy()
                xx[active] = z
                val, g = lagrangian(xx)
                return val, g[active]

            res = minimize(reduced, x[active], jac=True, method="L-BFGS-B",
                           bounds=[b for b, a in zip(bounds, active) if a],
                           options=dict(maxiter=maxiter, ftol=tol, gtol=tol))   # as scipy tol
            x = x.copy()
            x[active] = res.x
            n_iter += int(res.nit)
            results.append(res)
            _, u, v = split(x)
            c = self._constraints(u, v, norm, weights)[0]
            c_max = float(np.abs(c).max()) if c.size else 0.0
            history.append(dict(phi_S=phi_S_only(x), constraint=c_max, mu=mu, nit=int(res.nit),
                                message=str(res.message)))
            self._log(f"run {outer + 1}: phi_S = {history[-1]['phi_S']:.3e}, max|c| = {c_max:.1e}, "
                      f"mu = {mu:.0e}, {res.nit} iterations")
            if c_max < ctol:
                break
            lam = lam + mu * c                                      # update the Lagrange multipliers
            if c_max > 0.25 * c_old:                                # constraint barely better: raise the penalty
                mu = 10.0 * mu
            c_old = c_max

        # result
        pos, u, v = split(x)
        all_pos = np.vstack([np.asarray(self.wrap_positions(pos)), masked])
        start_pos = np.vstack([free, masked]) if move_positions else masked
        w = u + 1j * v
        self.opt_positions = all_pos
        self.opt_weights = w
        self.results = results
        r_min = PointDistribution(all_pos, 0.0, self.Distribution.BoxSize).min_distance()
        return WeightedResult(positions=all_pos, weights=w, start_positions=start_pos, start_weights=w_start,
                              phi_S_start=phi_S_start, phi_S=history[-1]["phi_S"],
                              constraint=history[-1]["constraint"], r_min=r_min,
                              n_iter=n_iter, n_outer=len(history), runtime=time.time() - t0, history=history)
