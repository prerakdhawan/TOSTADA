import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

from scipy.interpolate import interp1d
import numpy as np
from tostada.PhaseDistribution import PhaseDistribution
from tostada.PointDistribution import PointDistribution
import jax
import jax.numpy as jnp
from jax import grad
from jaxopt import LBFGS,ScipyMinimize
from scipy.special import j0
jax.config.update("jax_enable_x64", True)

class Optimization:
    r"""
    Constructs an optimizer class for a reciprocal-space optimization.
    Tunes the positions of the distribution to match a target structure factor in the specified masked region of interest (ROI)
    :math:`q_i < |q| < q_f` while avoiding overlap in real space (:math:`g_2(r) = 0` for :math:`r <` ``D0``).

    The optimizer is L-BFGS-B based using :class:`jaxopt.ScipyMinimize`.
    The objective function :math:`\varphi` is given by

    .. math::

        \varphi = \begin{cases}
        \varphi_S + g_{\text{weight}} \varphi_g, & \text{if D0} > 0 \\
        \varphi_S, & \text{if D0} = 0
        \end{cases}

    where :math:`\varphi_S` is the structure factor matching term,
    :math:`\varphi_g` is the pair-correlation term and :math:`g_{\text{weight}}` is its weight
    (keyword argument ``g_weight`` of :meth:`objective_and_grad`, default ``1``).
    :math:`\varphi_S` is the weighted mean-square error between the computed structure factor :math:`S(\mathbf{k})`
    and the target :math:`T(\mathbf{k})` in the ROI:

    .. math::

        \varphi_S = \frac{\sum_{\mathbf{k}} W_{\mathbf{k}} \left( S(\mathbf{k}) - T(\mathbf{k}) \right)^2}{\sum_{\mathbf{k}} W_{\mathbf{k}}}

    The gradient of :math:`\varphi_S` with respect to the positions :math:`\mathbf{r}_i` is given by

    .. math::

        \frac{\partial \varphi_S}{\partial \mathbf{r}_i}
        = -\frac{2}{N} \sum_{\mathbf{k}} \mathbf{k}\, f_{\mathbf{k}}
        \left( A_{\mathbf{k}} \sin(\mathbf{k}\cdot\mathbf{r}_i) - B_{\mathbf{k}} \cos(\mathbf{k}\cdot\mathbf{r}_i) \right),
        \qquad
        f_{\mathbf{k}} = \frac{2 W_{\mathbf{k}} \left( S_{\mathbf{k}} - T_{\mathbf{k}} \right)}{\sum_{\mathbf{k}'} W_{\mathbf{k}'}}

    with :math:`A_{\mathbf{k}} = \sum_{j} \cos(\mathbf{k}\cdot\mathbf{r}_j)`,
    :math:`B_{\mathbf{k}} = \sum_{j} \sin(\mathbf{k}\cdot\mathbf{r}_j)` (sums over all :math:`N` particles)
    and :math:`S_{\mathbf{k}} = S(\mathbf{k}) = (A_{\mathbf{k}}^2 + B_{\mathbf{k}}^2)/N`.

    The pair-correlation term :math:`\varphi_g` and its gradient are given by

    .. math::

        \varphi_g = \frac{1}{N} \sum_{i \neq j} w(r_{ij}) = \frac{2}{N} \sum_{i < j} w(r_{ij}), \qquad
        \frac{\partial \varphi_g}{\partial \mathbf{r}_i}
        = \frac{2}{N} \sum_{j \neq i} w'(r_{ij}) \, \frac{\mathbf{r}_i - \mathbf{r}_j}{r_{ij}}

    where :math:`N` is the number of particles (including the ``N_masked`` ones, see :meth:`optimize` for details)
    and :math:`r_{ij}` is the distance between particles :math:`i` and :math:`j` (using minimum image convention).
    :math:`w(r)` is the pair weight defined by :meth:`weights_gterm`.
    :meth:`optimize` uses a table :math:`V(r)` instead, which is a band-limited version of :math:`w(r)`.

    The objective function together with its gradient is passed to the optimizer :class:`jaxopt.ScipyMinimize` in :meth:`optimize`.

    Currently only implemented for 2D.
    For optimization of a :class:`~tostada.PhaseDistribution.PhaseDistribution` refer to
    :class:`~tostada.Optimization_phase.Optimization_phase`.

    Parameters
    ----------
    Distribution : :class:`~tostada.PointDistribution.PointDistribution`
        The :class:`~tostada.PointDistribution.PointDistribution` object,
        whose positions are optimized to match the target structure factor.

    Qmax : float, default: 100
        Maximum :math:`q` of the k-grid on which :math:`S(q)` is computed (once, in :meth:`build_roi`).
        It also limits the wave vectors from which the pair weight :math:`V(r)` is built (band limit):
        the higher ``Qmax``, the better :math:`V(r)` resembles :math:`w(r)`, but the slower :meth:`build_roi`.
        Note that ``Qmax`` must be larger than the maximum :math:`q` in the target :math:`T(q)`, i.e., :math:`q_f`.

    Target : ~numpy.ndarray, optional
        Target structure factor of the shape ``(3, n_ky, 2*n_kx - 1)`` to be matched.
        It is on the same grid as :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`, i.e. ``[kx, ky, S(kx,ky)]``.
        If ``Target`` = ``None``: :math:`S(q_i < |q| < q_f) = 0` (Stealthy HuD).
        A 1D target can be interpolated to this grid with :meth:`interpolate_Target1D`.

    Attributes
    ----------
    init_positions : ~numpy.ndarray
        Array of shape ``(N, 2)`` containing the initial positions of the scatterers before optimization.

    D0 : float
        Distance to which the pair correlation function :math:`g_2(r)` is required to be zero.
        Will be initialized to ``Distribution.diameter`` by the constructor.

    q_i : float
        Lower limit of the ROI. Initialized to :math:`q_i = \frac{\pi}{L_x}` where :math:`L_x` = ``Distribution.BoxSize[0]``.

    results : ``OptStep``
        Result of the solver :class:`jaxopt.ScipyMinimize`, with the fields ``params`` and ``state``.
        The value :math:`\varphi` of the objective function at the optimized positions is ``results.state.fun_val``.
        Further attributes are e.g. ``results.state.success`` and the number of function evaluations ``results.state.num_fun_eval``.
        Will be set by :meth:`optimize`.

    opt_positions : ~numpy.ndarray
        Array of shape ``(N, 2)`` containing the optimized positions of the scatterers, bound to the box ``[-L/2, L/2]`` in x and y.
        Will be set by :meth:`optimize`.
    """
    def __init__(self,Distribution,Qmax=100,Target=None):
        self.Distribution = Distribution
        self.init_positions = self.Distribution.positions[:,:-1] #Positions before the optimization. z-coordinate ignore currently
        self.Target = Target
        self.Qmax = Qmax
        self.D0 = self.Distribution.diameter
        self.q_i = 0.5*2*jnp.pi/self.Distribution.BoxSize[0]

    def optimize(self, q_f, maxiter=1000, tol=1e-8, D0=None, positions=None, masked_pos=None, mask_mode = 'radial',**kwargs):
        r"""
        Optimizes the positions of the scatterers to the input ``Target``.
        Constructs a :class:`jaxopt.ScipyMinimize` object with the objective function and its gradient
        (see :class:`Optimization` for details) and runs the optimization.

        The ROI is built with :meth:`build_roi` only at the first call.
        Later calls reuse it, so changes of ``Target``, ``q_f``, ``D0``, ``mask_mode``, ``g_trend``
        and ``s_trend`` have no effect on the ROI
        (and the overlap table) of an existing object. Create a new :class:`Optimization` object instead.

        Parameters
        ----------
        q_f : float
            Maximum :math:`q` value in the ROI :math:`q_i < |q| < q_f`.
            If ``Target`` = ``None``: :math:`S(q_i < |q| < q_f) = 0` (Stealthy HuD).

        maxiter : int, default: 1000
            Maximum number of iterations of the L-BFGS-B optimizer.

        tol : float, default: 1e-8
            Tolerance passed to the L-BFGS-B optimizer as function tolerance ``ftol`` and gradient tolerance ``gtol``.
            The optimization stops if the reduction of :math:`\varphi` in one iteration, divided by :math:`\max(|\varphi|, 1)`,
            is below ``tol`` (for :math:`|\varphi| < 1` this is the absolute reduction),
            or if the largest component of the (projected) gradient is below ``tol``.

        D0 : float, optional
            Distance to which the pair correlation function :math:`g_2(r)` is required to be zero. Currently used for avoiding overlap.
            If ``None``, uses ``self.D0``. If ``D0`` = ``0``, the optimization is unconstrained (no overlap/aggregation constraint).

        positions : ~numpy.ndarray, optional
            Array of shape ``(N, 2)`` containing the positions that need to be optimized (without the ``masked_pos``).
            If ``None``, uses positions from ``self.Distribution``.

        masked_pos : ~numpy.ndarray, default: None
            Array of shape ``(N_masked, 2)`` containing positions that need to be considered for objective function (and gradients)
            but that are fixed during optimization.

        mask_mode : str, default: 'radial'
            Shape of the ROI in the reciprocal space. Currently allowed inputs are ``'radial'`` and ``'rect'``.

        **kwargs : dict, optional
            Additional keyword arguments. Valid arguments are:

            - ``q_f2`` (float, default: ``None``): ``q_f`` along the y direction.

            - ``chunk_size`` (int, default: ``0``): Number of k-points to be evaluated in each chunk. Passed to :meth:`objective_and_grad`. ``0`` means no chunking.

            - ``g_trend`` (str, default: ``'linear'``): Shape of the pair-correlation weights :math:`w(r)`, see :meth:`weights_gterm` for valid inputs.

            - ``g_weight`` (float, default: ``1.0``): Prefactor of the pair-correlation term :math:`\varphi_g` in the objective function.

            - ``D0g`` (float, default: ``D0``): Distance passed as ``D0`` to :meth:`overlap_and_grad` instead of ``D0``. With the table :math:`V(r)` it only sets the softening of the distance for :math:`r \to 0`, the shape of :math:`V(r)` is determined by ``D0`` in :meth:`build_roi`.

            - ``s_trend`` (str, default: ``'hard'``): Shape of the weights :math:`W_{\mathbf{q}}` of the structure factor term :math:`\varphi_S`, see :meth:`weights_sterm` for valid inputs.

        Returns
        -------
        state : ``ScipyMinimizeInfo``
            State of the solver of :class:`jaxopt.ScipyMinimize`.
            The value :math:`\varphi` of the objective function at the optimized positions is ``state.fun_val``.
            Further attributes are e.g. ``state.success`` and the number of function evaluations ``state.num_fun_eval``.
            Will be saved in ``self.results.state``.

        optimized : ~numpy.ndarray
            Array of shape ``(N, 2)`` containing the optimized positions of the scatterers, bound to the box ``[-L/2, L/2]`` in x and y.
            Will be saved in ``self.opt_positions``.
        """
        inputs = self.init_positions.flatten() if positions is None else positions.flatten()
        D0 = self.D0 if D0 is None else D0
        self.current_iter=0
        if not hasattr(self, 'KX_roi'):
            self.build_roi(q_f, q_f2=kwargs.get('q_f2'), mode=mask_mode,s_trend=kwargs.get('s_trend','hard'),
                           D0=D0, g_trend=kwargs.get('g_trend','linear'))
        self.masked_pos = (jnp.zeros((0, 2), dtype=jnp.float64) if masked_pos is None  else jnp.asarray(masked_pos, dtype=jnp.float64))
        self._L = jnp.asarray(self.Distribution.BoxSize[:2], dtype=jnp.float64)
        ub = jnp.c_[jnp.ones(inputs.shape[0]//2)*(self.Distribution.BoxSize[0]/2),
                    jnp.ones(inputs.shape[0]//2)*(self.Distribution.BoxSize[1]/2)].ravel()
        lb =jnp.c_[-jnp.ones(inputs.shape[0]//2)*(self.Distribution.BoxSize[0]/2),
                   -jnp.ones(inputs.shape[0]//2)*(self.Distribution.BoxSize[1]/2)].ravel()
        bounds=jnp.vstack([lb,ub])
        wrapped_objective = lambda inputs: self.objective_with_custom_grad(inputs, D0, **kwargs)
        opt = ScipyMinimize(fun=wrapped_objective,method='L-BFGS-B',value_and_grad=True,maxiter=maxiter,tol=tol,options=dict({'disp':True}) ,jit=False)
        result = opt._run(inputs,bounds=bounds) #for scipyminimize
        optimized = result.params.reshape((-1, 2))
        self.opt_positions = optimized
        self.results = result
        print("Current phi =", result.state)
        return result.state, optimized 

    def objective_with_custom_grad(self,inputs,D0,**kwargs):
        r"""
        Returns the objective function :math:`\varphi`
        and its gradient :math:`\frac{\partial \varphi}{\partial \mathbf{r}_i}` for the optimizer.

        Wrapper around :meth:`objective_and_grad` that is passed to the optimizer in :meth:`optimize`. It uses the ROI
        and the masked positions stored in ``self`` (``self.KX_roi``, ``self.KY_roi``, ``self.T_roi``, ``self.masked_pos``),
        so :meth:`optimize` must have been called before. It also increases the ``self.current_iter`` counter
        (L-BFGS-B can evaluate more than once per iteration, therefore it can be larger than ``maxiter``)
        and prints the current objective and the summed absolute gradient every fifth ``self.current_iter``.

        Parameters
        ----------
        inputs : ~numpy.ndarray
            Positions to be optimized.
            Array of shape ``(N_pos, 2)`` or its flattened form ``(2*N_pos,)`` in the form ``[x_0, y_0, x_1, y_1, ...]``,
            as passed by the optimizer.

        D0 : float
            Distance to which the pair correlation function :math:`g_2(r)` is required to be zero. Currently used for avoiding overlap.
            If ``D0`` = ``0``, the optimization is unconstrained (no overlap/aggregation constraint).

        **kwargs : dict, optional
            Additional keyword arguments passed to :meth:`objective_and_grad`, see its documentation for the valid arguments
            (``chunk_size``, ``g_weight``, ``g_trend`` and ``D0g``).

        Returns
        -------
        value : float
            Objective function :math:`\varphi`.

        grad : jax.Array
            Gradient of :math:`\varphi` with respect to the positions. Array of shape ``(2*N_pos,)`` of the form
            ``[gx_0, gy_0, gx_1, gy_1, ...]``.
        """
        self.current_iter = self.current_iter+1
        pos = jnp.asarray(inputs, dtype=jnp.float64).reshape((-1, 2))
        value,grad = self.objective_and_grad(pos, self.masked_pos, self.KX_roi, self.KY_roi, self.T_roi, D0,**kwargs)
        value = value 
        grad = grad 
        if (np.mod(self.current_iter,5)==0):
            print ('Current iteration : {i}, Objective = {ob} with gradient = {gr}'.format(i=self.current_iter,ob=value,gr=np.sum(np.abs(grad)) ))
        return value, grad

    # TODO (code, weights_gterm): no ``else`` branch, an unknown ``trend`` raises UnboundLocalError. Passt so
    @staticmethod
    def weights_gterm(_cdist,D0,trend='linear'):
        r"""
        Form of the pair-correlation weights :math:`w(r)` used in the overlap term :math:`\varphi_g`.

        Parameters
        ----------
        _cdist : float or jax.Array
            Distance between two particles :math:`r_{ij}` (using minimum image convention).

        D0 : float
            Distance :math:`D_0` to which the pair correlation function :math:`g_2(r)` is required to be zero.
            For ``'linear'`` and ``'linear2'``, :math:`w(r) = 0` for :math:`r \geq D_0`.
            The weights of ``'exp'`` only decay and are never exactly zero (:math:`w(D_0) = e^{-2} \approx 0.14`).

        trend : str, default: 'linear'
            The trend of the weights. Possible inputs are:

            - ``'linear'``: :math:`w(r) = \max\left(0,\, 1-\frac{r}{D_0}\right)`

            - ``'linear2'``: :math:`w(r) = \max\left(0,\, 1-\frac{r}{D_0}\right)^2`

            - ``'exp'``: :math:`w(r) = e^{-2\left(\frac{r}{D_0}\right)^2}`

        Returns
        -------
        weights : float or jax.Array
            The pair-correlation weights :math:`w(r)` at the distances ``_cdist``, same shape as ``_cdist``.
        """
        if (trend=='linear'):
            weights=jnp.maximum(0,1-_cdist/D0)
        elif (trend=='linear2'):
            weights=jnp.maximum(0,1-_cdist/D0)**2
        elif (trend=='exp'):
            weights = jnp.exp(-(_cdist/D0)**2/0.5) 
        return weights

    @staticmethod
    def dweights_gterm(_cdist,D0,trend='linear'):
        r"""
        Derivative :math:`\frac{\partial w(r)}{\partial r}` of the pair-correlation weights :math:`w(r)` from :meth:`weights_gterm`.

        Parameters
        ----------
        _cdist : float or jax.Array
            Distance between two particles :math:`r_{ij}` (using minimum image convention).

        D0 : float
            Distance :math:`D_0` to which the pair correlation function :math:`g_2(r)` is required to be zero.
            For ``'linear'`` and ``'linear2'``, the derivative is 0 for :math:`r \geq D_0`.

        trend : str, default: 'linear'
            The trend of the weights, see :meth:`weights_gterm`. The derivatives are:

            - ``'linear'``: :math:`\frac{\partial w}{\partial r} = -\frac{1}{D_0}` for :math:`r < D_0`, otherwise 0

            - ``'linear2'``: :math:`\frac{\partial w}{\partial r} = -\frac{2}{D_0}\left(1-\frac{r}{D_0}\right)` for :math:`r < D_0`, otherwise 0

            - ``'exp'``: :math:`\frac{\partial w}{\partial r} = -\frac{4r}{D_0^2}\, e^{-2\left(\frac{r}{D_0}\right)^2}`

        Returns
        -------
        dw : float or jax.Array
            The derivative of the pair-correlation weights :math:`\frac{\partial w(r)}{\partial r}` at the distances ``_cdist``,
            same shape as ``_cdist``.
        """
        if (trend=='linear'):
            dw = jnp.where(_cdist < D0, -1.0/D0, 0.0)
        elif (trend=='linear2'):
            dw = jnp.where(_cdist < D0,-2.0*(1.0-_cdist/D0)/D0, 0.0)
        elif (trend=='exp'):
            dw = -4.0*_cdist/D0**2 * jnp.exp(-(_cdist/D0)**2/0.5)
        return dw 
    
    @staticmethod
    def weights_sterm(Sq_term=None,Sq=None,dmean=None,trend='hard'):
        r"""
        Weights :math:`W_{\mathbf{q}}` of the structure-factor term :math:`\varphi_S`.

        Parameters
        ----------
        Sq_term : jax.Array, default: None
            Array of shape ``(n_ky, 2*n_kx - 1)`` for the full grid or ``(M,)`` for the points of the ROI containing the structure factor
            (zero outside the ROI on the full grid). Only used for ``trend='hard'``,
            which is currently not used by :meth:`optimize` (there the weights are set in :meth:`build_roi`).
            For ``trend='soft'`` it can be ``None``.

        Sq : list or jax.Array, optional
            Wave vectors, where ``Sq[0]`` contains :math:`q_x` and ``Sq[1]`` contains :math:`q_y`.
            Either the full grid of shape ``(3, n_ky, 2*n_kx - 1)`` (the third entry is :math:`S`) or the list ``[KX_roi, KY_roi]``
            with two arrays of shape ``(M,)`` (currently used by :meth:`optimize`).
            Required for ``trend='soft'``, not used for ``trend='hard'``.

        dmean : float, optional
            Mean inter-particle distance :math:`d_\mathrm{mean}`. Required for ``trend='soft'``.

        trend : str, default: 'hard'
            Form of the weights. Possible inputs are:

            - ``'hard'``: :math:`W_{\mathbf{q}} = 1` where :math:`S(\mathbf{q}) > 0` (inside the region of interest) and 0 elsewhere.
            - ``'soft'``: :math:`W_{\mathbf{q}} = e^{-(d_\mathrm{mean} |\mathbf{q}| / 2)^2}`, which decreases smoothly with :math:`|\mathbf{q}|`. This does not restrict the weights to the region of interest.

        Returns
        -------
        jax.Array
            Weights :math:`W_{\mathbf{q}}`, with the shape of ``Sq_term`` (``'hard'``) or of ``Sq[0]`` (``'soft'``).
        """
        if (trend=='hard'):
            if (Sq_term is None):
                raise ValueError("Sq_term must be provided for hard trend.")
            
            weights = jnp.where(Sq_term>0,1,0)
        elif (trend=='soft'):
            if (Sq is None) or (dmean is None):
                raise ValueError("Sq and dmean must be provided for soft trend.")

            qdist = jnp.hypot(Sq[0], Sq[1])
            weights = jnp.exp(-(dmean*qdist/2)**2)
        return weights

    def overlap_and_grad(self, pos, masked_pos, D0, g_trend='linear'):
        r"""
        Computes the overlap term :math:`\varphi_g`
        and its gradient :math:`\frac{\partial \varphi_g}{\partial \mathbf{r}_i}` in real space.
        Every pair of particles at distance (using minimum image convention) :math:`r_{ij}` is penalized with a weight :math:`w(r_{ij})`,
        which is large for overlapping pairs :math:`r_{ij} < D_0`.
        For :math:`w(r)` from :meth:`weights_gterm` with ``'linear'`` or ``'linear2'`` it is zero for :math:`r_{ij} \geq D_0`
        (this does not hold for the table :math:`V(r)`, see below).
        The term is the sum of all penalties, normalized by the total number of particles :math:`N = N_{\text{pos}} + N_{\text{masked}}`:

        .. math::

            \varphi_g = \frac{1}{N} \sum_{i \neq j} w(r_{ij}) = \frac{2}{N} \sum_{i<j} w(r_{ij}).

        Pairs of two masked particles are not included, since they do not depend on the optimized positions.

        If :meth:`build_roi` has been called with ``D0 > 0``, this function uses the table ``self._Vtab`` for the weights,
        i.e. :math:`V(r)` instead of :math:`w(r)`, as given above.
        The table :math:`V(r)` is not zero beyond :math:`D_0`, since it is a band-limited version of :math:`w(r)`.
        It is cut at ``self._r_cut`` (see :meth:`build_vtable` for details).
        Only without the table, :math:`w(r)` is evaluated directly and :math:`\varphi_g = \frac{1}{N} \sum_{i<j} w(r_{ij})`,
        i.e. half of the value above.

        Parameters
        ----------
        pos : ~numpy.ndarray
            Array of shape ``(N_pos, 2)`` containing the positions to be optimized.

        masked_pos : ~numpy.ndarray
            Array of shape ``(N_masked, 2)`` containing the positions that remain unchanged in the optimization.

        D0 : float
            Distance :math:`D_0` to which the pair correlation function :math:`g_2(r)` is required to be zero.
            Currently used for avoiding overlap. Has to be larger than ``0``.
            If the table :math:`V(r)` is used, ``D0`` only sets the softening of the distance for :math:`r \to 0`
            (:math:`r \to \sqrt{r^2 + (10^{-3} D_0)^2}`).

        g_trend : str, default: 'linear'
            Shape of the pair-correlation weights :math:`w(r)`, see :meth:`weights_gterm` for valid inputs.
            Only used if no table has been built in :meth:`build_roi`.

        Returns
        -------
        gterm : float
            The pair-correlation term :math:`\varphi_g`.

        grad : jax.Array
            Gradient :math:`\frac{\partial \varphi_g}{\partial \mathbf{r}_i}` with respect to the positions ``pos``
            (not the masked ones). Array of shape ``(2*N_pos,)`` of the form ``[gx_0, gy_0, gx_1, gy_1, ...]``.
        """
        allp = pos if masked_pos.shape[0] == 0 else jnp.vstack([pos, masked_pos])
        N = allp.shape[0]
        dx = pos[:, None, 0] - allp[None, :, 0]
        dy = pos[:, None, 1] - allp[None, :, 1]
        dx = dx - self._L[0]*jnp.round(dx/self._L[0])      # minimum image for PBC 
        dy = dy - self._L[1]*jnp.round(dy/self._L[1])                            
        eps = 1e-3*D0                          # softness for r->0
        r  = jnp.sqrt(dx**2 + dy**2 + eps**2)                  
        if getattr(self, '_Vtab', None) is not None:
            rt, Vt, dVt = self._Vtab
            w  = jnp.interp(r, rt, Vt, right=0.0)
            dw = jnp.interp(r, rt, dVt, right=0.0) 
            fac = 2.0 
        else:
            w  = self.weights_gterm(r, D0, trend=g_trend)
            dw = self.dweights_gterm(r, D0, trend=g_trend)
            fac = 1.0 
        off = 1.0 - jnp.eye(pos.shape[0], N)             # kill i == i pairs 
        w, dw = w*off, dw*off         
        cj = jnp.concatenate([jnp.ones(pos.shape[0]), 2.0*jnp.ones(N-pos.shape[0])])            
        gterm = fac*jnp.sum(w*cj[None, :])/(2.0*N)
        pref  = fac*dw/(r*N)
        gx = jnp.sum(pref*dx, axis=1)
        gy = jnp.sum(pref*dy, axis=1)
        return gterm, jnp.column_stack([gx, gy]).ravel()
    
    def pair_correlation_objective(self,D0,**kwargs):
        Sq = kwargs.get('Sq',self.Sq)
        if getattr(self, '_f_term', None) is None:
            Gr = self.Distribution.pair_corr_Sq_jax(Sq) 
            self.Gr = Gr
            _cdist = jnp.hypot(self.Gr[1],self.Gr[0])
            trend = kwargs.get('g_trend','linear')
            weights = self.weights_gterm(_cdist,D0,trend=trend)
            self._f_term = jnp.abs(jnp.fft.fftshift(jnp.fft.fft2(weights/jnp.sum(weights))))
        f_term = self._f_term
        gterm = 1/(jnp.size(f_term)) * jnp.sum(f_term*(Sq[2]-1))
        return gterm

    def grad_pair_correlation_objective(self,D0,**kwargs):
        f_term = self._f_term if getattr(self, '_f_term', None) is not None else None
        if f_term is None:
            Gr = kwargs.get('Gr',self.Gr)
            _cdist = jnp.hypot(Gr[1],Gr[0])
            trend = kwargs.get('g_trend','linear')
            weights = self.weights_gterm(_cdist,D0,trend=trend)
            f_term = jnp.abs(jnp.fft.fftshift(jnp.fft.fft2(weights/jnp.sum(weights))))
            self._f_term = f_term
        dgterm = 1/(jnp.size(f_term))*jnp.ravel((f_term))
        return dgterm

    def mask_Sq(self,Sq,q_f,q_f2=None,mode='radial'):
        qdist = jnp.hypot(Sq[0], Sq[1])
        if (mode=='radial'):
            masked_S = jnp.where(jnp.logical_or((qdist >= q_f),
                                                (qdist <= self.q_i)), 0, Sq[2])
        elif (mode=='rect'):
            q_f2 = q_f if q_f2 is None else q_f2
            masked_S = jnp.where(jnp.logical_and(jnp.abs(Sq[0])<=q_f,jnp.abs(Sq[1])<=q_f2 ), Sq[2],0 )
            #masked_S[qdist<=self.q_i] = 0
            masked_S = jnp.where(qdist<=self.q_i,0,masked_S)
        return masked_S
    
    def build_roi(self, q_f, q_f2=None, mode='radial', s_trend='hard', **kwargs):
        r"""
        Precompute the flat list of k-vectors inside the ROI.
        Since the ``BoxSize`` and ``q_f`` remain unchanged during the optimization,
        the :math:`k_x, k_y` grid is saved and reused throughout the optimization. If ``D0 > 0``,
        it also builds the table of the real-space pair weights :math:`V(r)` for the overlap term with :meth:`build_vtable`.

        The following attributes are set. All arrays have shape ``(M,)``, where ``M`` is the number of k-vectors inside the ROI:

        - ``self.kroi``: Indices of the ROI k-vectors in the flattened :math:`S(q)` grid. Can be used to map the ROI k-vectors back to the original :math:`S(q)` grid.
        - ``self.KX_roi``, ``self.KY_roi``: The corresponding values of :math:`k_x` and :math:`k_y`.
        - ``self.T_roi``: Target values :math:`T(\mathbf{k})` at these k-vectors. If ``Target`` is ``None``, all zeros.
        - ``self.W_roi``: Weights :math:`W_{\mathbf{k}}` of the structure-factor term (all ones for ``s_trend='hard'``).
        - ``self.sumW_roi``: Sum of the weights (scalar), :math:`\sum_{\mathbf{k}} W_{\mathbf{k}}`.

        Further attributes:

        - ``self.Sq``: Structure factor of the initial positions on the full grid of shape ``(3, n_ky, 2*n_kx - 1)``, in the form ``[kx, ky, S(kx,ky)]`` (see :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`).
        - ``self._Vtab``, ``self._r_cut``: Table ``(r, V, dV/dr)`` of the pair weights :math:`V(r)` and the distance beyond which it is set to zero, see :meth:`build_vtable`. If ``D0`` is ``0`` (or ``None``), ``self._Vtab`` is ``None``.

        Parameters
        ----------
        q_f : float
            Maximum :math:`q` value in the ROI :math:`q_i < |q| < q_f`.
            If ``Target`` = ``None``: :math:`S(q_i < |q| < q_f) = 0` (Stealthy HuD).

        q_f2 : float, optional
            Maximum :math:`q` value along the y direction. If ``None``, uses ``q_f``. Only used if ``mode`` = ``'rect'``.

        mode : str, default: 'radial'
            Shape of the ROI in the reciprocal space. Currently allowed inputs are ``'radial'`` and ``'rect'``.

        s_trend : str, default: 'hard'
            Shape of the structure factor weights :math:`W_{\mathbf{k}}`, see :meth:`weights_sterm`. The ROI itself is always sharp.
            Possible inputs: ``'hard'`` (all weights equal to one) and ``'soft'``
            (:math:`W_{\mathbf{k}} = e^{-(d_\mathrm{mean} |\mathbf{k}|/2)^2}`, i.e. smaller weights for large :math:`|\mathbf{k}|`).

        **kwargs : dict, optional
            Additional keyword arguments:

            - ``batch_size_fac`` (int, default: ``100``): Factor by which to multiply the default batch size. Is passed to :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`, see its documentation for details.

            - ``D0`` (float, default: ``self.D0``): Distance to which the pair correlation function :math:`g_2(r)` is required to be zero. If ``0`` (or ``None``), the overlap constraint is not used.

            - ``g_trend`` (str, default: ``'linear'``): Shape of the pair-correlation weights :math:`w(r)`, from which :math:`V(r)` is built, see :meth:`weights_gterm` for valid inputs.

        Returns
        -------
        idx : jax.Array
            Array of shape ``(M,)`` containing indices into the flattened :math:`S(q)` grid. Will also be saved in ``self.kroi``.
        """
        bsf = kwargs.get('batch_size_fac', 100)
        Sq = self.Distribution.Sk_jax_custom(kmax=self.Qmax,batch_size_fac=bsf)
        self.Sq = Sq # reuse for Gr
        qdist = jnp.hypot(Sq[0], Sq[1])
        if (mode == 'radial'):                  
            keep = jnp.logical_and(qdist < q_f, qdist > self.q_i)
        elif (mode == 'rect'):                                   
            q_f2 = q_f if q_f2 is None else q_f2                 
            keep = jnp.logical_and(                              
                jnp.logical_and(jnp.abs(Sq[0]) <= q_f, jnp.abs(Sq[1]) <= q_f2),
                qdist > self.q_i)             
        keep = jnp.ravel(keep)
        g_trend = kwargs.get('g_trend','linear')
        K = keep.shape[0] 
        D0g = kwargs.get('D0', self.D0)                   
        if (D0g is not None) and (D0g > 0):
            Gr = self.Distribution.pair_corr_Sq_jax(Sq)
            wr = self.weights_gterm(jnp.hypot(Gr[1], Gr[0]), D0g, trend=g_trend)
            u  = jnp.ravel(jnp.abs(jnp.fft.fftshift(jnp.fft.fft2(wr/jnp.sum(wr)))))/K 
            self.build_vtable(u, qdist, D0g)             
        else:
            self._Vtab = None
        idx = jnp.where(keep)[0]
        self.kroi = idx
        self.KX_roi = jnp.ravel(Sq[0])[idx].astype(jnp.float64)
        self.KY_roi = jnp.ravel(Sq[1])[idx].astype(jnp.float64)
        self.T_roi  = (jnp.zeros(idx.shape, dtype=jnp.float64) if self.Target is None else jnp.ravel(self.Target[2])[idx].astype(jnp.float64))
        if (s_trend == 'hard'):
            self.W_roi = jnp.ones(idx.shape, dtype=jnp.float64)
            self.W_roi = jnp.ones(idx.shape, dtype=jnp.float64)
        else:
            self.W_roi = self.weights_sterm(None, Sq=[self.KX_roi, self.KY_roi],
                dmean=self.Distribution.dmean, trend=s_trend).astype(jnp.float64)
        self.sumW_roi = jnp.sum(self.W_roi)
        print("ROI: {m} of {t} k-points".format(m=idx.shape[0], t=K)) 
        return idx 
    
    def build_vtable(self, u, qdist, D0g, nr=4000, nbin=4000):
        r"""
        Builds the table of the real-space pair weight :math:`V(r)` used for the overlap term, see :meth:`overlap_and_grad`.

        The Fourier coefficients ``u`` of the pair weight (computed in :meth:`build_roi`) are transformed to real space:

        .. math::

            V(r) = \sum_{\mathbf{k}} u_{\mathbf{k}} \cos(\mathbf{k}\cdot\mathbf{r})

        The sum depends on the direction of :math:`\mathbf{r}`, since the k-grid is square.
        Since ``u`` (approximately) only depends on :math:`|\mathbf{k}|`, it is replaced by its angular average,
        for which the angular average of the cosine is the Bessel function :math:`J_0(|\mathbf{k}| r)`.
        The ``u`` values are therefore summed in ``nbin`` shells of :math:`|\mathbf{k}|` first.
        With this :math:`V(r)`, the overlap term in reciprocal space is approximately equal to a sum over pairs in real space:

        .. math::

            \sum_{\mathbf{k}} u_{\mathbf{k}} \left( S_{\mathbf{k}} - 1 \right) \approx \frac{1}{N} \sum_{i \neq j} V(r_{ij})

        :math:`V(r)` is set to zero beyond its support (the last ``r`` with a non-negligible value :math:`V(r) > 10^{-8} V(0)`).
        The table ``(r, V, dV/dr)`` is saved in ``self._Vtab`` and the support in ``self._r_cut``.

        Parameters
        ----------
        u : ~numpy.ndarray
            Array of shape ``(K,)`` containing the Fourier coefficients of the pair weight on the full k-grid.
            ``K = n_ky * (2*n_kx - 1)`` is the number of points of the grid (not the number ``M`` of points in the ROI).

        qdist : ~numpy.ndarray
            Array of shape ``(n_ky, 2*n_kx - 1)`` containing the :math:`|\mathbf{k}|` of the full k-grid.
            It is flattened inside the function and therefore has to match ``u``.

        D0g : float
            Distance to which the pair correlation function :math:`g_2(r)` is required to be zero.

        nr : int, default: 4000
            Number of points of the radial grid on which :math:`V(r)` is tabulated, between ``0`` and ``r_max = min(L/2, 8 * D0g)``.

        nbin : int, default: 4000
            Number of shells in :math:`|\mathbf{k}|` into which the coefficients ``u`` are grouped before the Bessel sum.
        """
        kmag = np.asarray(qdist).ravel()
        uu   = np.asarray(u).ravel()
        edges = np.linspace(0.0, kmag.max()*(1+1e-12), nbin+1)
        b = np.clip(np.digitize(kmag, edges)-1, 0, nbin-1)
        Ush = np.bincount(b, weights=uu, minlength=nbin)   # shell sums 
        kc  = 0.5*(edges[:-1] + edges[1:]) 
        r_max = float(min(np.asarray(self.Distribution.BoxSize[0])/2.0,
                          8.0*D0g))
        r = np.linspace(0.0, r_max, nr)
        V = (Ush[None, :]*j0(np.outer(r, kc))).sum(axis=1)
        # trim to the actual support, then force a clean zero at the end 
        sig = np.where(np.abs(V) > 1e-8*abs(V[0]))[0]
        rc  = r[sig[-1]] if sig.size else D0g
        V   = np.where(r <= rc, V, 0.0)
        dV  = np.gradient(V, r)
        self._Vtab  = (jnp.asarray(r), jnp.asarray(V), jnp.asarray(dV))
        self._r_cut = float(rc)
        print("V(r): V(0) = {v:.4e}, support r_cut = {c:.4f} (D0 = {d})".format(v=float(V[0]), c=rc, d=D0g))
        
    def objective_and_grad(self, pos, masked_pos, KX, KY, T,D0,**kwargs):
        r"""
        Computes the objective function :math:`\varphi` and its gradient :math:`\frac{\partial \varphi}{\partial \mathbf{r}_i}`
        with respect to the positions, evaluated on the ROI k-points only (see :meth:`build_roi`).
        The objective consists of the structure-factor term and, if ``D0`` is not zero, the overlap term:

        .. math::

            \varphi = \varphi_S + w_g \, \varphi_g

        with the weight :math:`w_g` = ``g_weight``. This is the function that is minimized in :meth:`optimize`.
        The gradient is calculated analytically and not by automatic differentiation.
        :math:`\varphi_g` and its gradient are computed with :meth:`overlap_and_grad`, see its documentation for details.

        The overlap term is only added if ``D0`` is not zero and the overlap table has been built in :meth:`build_roi`
        (which requires ``D0 > 0``).
        The number of particles :math:`N` in the structure factor :math:`S(\mathbf{k})` includes the masked particles,
        :math:`N = N_{\text{pos}} + N_{\text{masked}}`.

        The weights :math:`W_{\mathbf{k}}` of :math:`\varphi_S` are not arguments, but taken from ``self.W_roi`` and ``self.sumW_roi``
        (see :meth:`build_roi`). Therefore ``KX``, ``KY`` and ``T`` have to be the ROI arrays ``self.KX_roi``, ``self.KY_roi``
        and ``self.T_roi`` (same order and length).
        For the optimized positions, the phases :math:`\mathbf{k} \cdot \mathbf{r}_i` are wrapped to :math:`[-\pi, \pi]`,
        and the sines, cosines and their sums over the particles are evaluated in single precision (``float32``).
        The masked positions are evaluated in double precision.

        Parameters
        ----------
        pos : ~numpy.ndarray
            Array of shape ``(N_pos, 2)`` containing the positions to be optimized.

        masked_pos : ~numpy.ndarray
            Array of shape ``(N_masked, 2)`` containing the positions that remain unchanged in the optimization.

        KX : ~numpy.ndarray
            Array of shape ``(M,)`` containing the kx values for evaluating the objective.

        KY : ~numpy.ndarray
            Array of shape ``(M,)`` containing the ky values for evaluating the objective.

        T : ~numpy.ndarray
            Array of shape ``(M,)`` containing the target values for the structure factor.

        D0 : float
            Distance to which the pair correlation function :math:`g_2(r)` is required to be zero. Currently used for avoiding overlap.
            If ``D0`` = ``0``, the optimization is unconstrained (no overlap/aggregation constraint).

        **kwargs : dict, optional
            Valid keyword arguments are:

            - ``chunk_size`` (int, default: ``0``): Number of k-points to be evaluated in each chunk. ``0`` means no chunking.

            - ``g_weight`` (float, default: ``1.0``): Prefactor of the pair-correlation term :math:`\varphi_g` in the objective function.

            - ``g_trend`` (str, default: ``'linear'``): Passed to :meth:`overlap_and_grad`, but has no effect here, since the overlap term is always evaluated with the table :math:`V(r)`. The shape of the pair-correlation weights :math:`w(r)` is set with ``g_trend`` in :meth:`build_roi`.

            - ``D0g`` (float, default: ``D0``): Distance passed as ``D0`` to :meth:`overlap_and_grad` instead of ``D0``. With the table :math:`V(r)` it only sets the softening of the distance for :math:`r \to 0`.

        Returns
        -------
        phi : float
            Objective function :math:`\varphi = \varphi_S + w_g \, \varphi_g` evaluated at ``pos``.

        grads : jax.Array
            Array of shape ``(2*N_pos,)`` of the form ``[gx_0, gy_0, gx_1, gy_1, ...]`` containing the gradients
            :math:`\frac{\partial \varphi}{\partial \mathbf{r}_i} = \frac{\partial \varphi_S}{\partial \mathbf{r}_i} + w_g \, \frac{\partial \varphi_g}{\partial \mathbf{r}_i}`
            of the objective function with respect to the positions.
        """
        N = pos.shape[0] + masked_pos.shape[0]
        M = KX.shape[0]
        nc = kwargs.get('chunk_size',0) or M
        phi = 0.0
        gx_t = jnp.zeros(pos.shape[0])
        gy_t = jnp.zeros(pos.shape[0])
        for i0 in range(0,M, nc):
            sl = slice(i0, i0 + nc)
            KX_, KY_ = KX[sl],KY[sl]
            arg = pos[:, 0:1]*KX_[None, :] + pos[:, 1:2]*KY_[None, :]
            arg = (arg - 2*jnp.pi * jnp.round(arg/(2*jnp.pi))).astype(jnp.float32)
            costerm = jnp.cos(arg)
            sinterm = jnp.sin(arg)
            A = jnp.sum(costerm, axis=0).astype(jnp.float64)
            B = jnp.sum(sinterm, axis=0).astype(jnp.float64)
            if masked_pos.shape[0] > 0:
                argf = masked_pos[:, 0:1]*KX_[None, :] + masked_pos[:, 1:2]*KY_[None, :]
                A = A + jnp.sum(jnp.cos(argf), axis=0)
                B = B + jnp.sum(jnp.sin(argf), axis=0) 
            S = (A**2 + B**2)/N 
            d = S - T[sl]
            phi = phi + jnp.sum(self.W_roi[sl]*d**2)/self.sumW_roi #!+ jnp.sum(self.U_roi*(S-1.0)) 
            f = 2.0*self.W_roi[sl]*d/self.sumW_roi #!+ self.U_roi 
            fA = (f*A).astype(jnp.float32)
            fB = (f*B).astype(jnp.float32)
            w = sinterm*fA[None, :] - costerm*fB[None, :]
            KX__, KY__ = KX_.astype(w.dtype),KY_.astype(w.dtype)
            gx_t = gx_t + (jnp.sum(w*KX__[None, :], axis=1)).astype(jnp.float64)
            gy_t = gy_t + (jnp.sum(w*KY__[None, :], axis=1)).astype(jnp.float64)
        gx = -(2.0/N)*gx_t
        gy = -(2.0/N)*gy_t
        grads = jnp.column_stack([gx, gy]).ravel()
        if (D0 != 0) and (getattr(self, '_Vtab', None) is not None):
            gw = kwargs.get('g_weight', 1.0) #!None)
            go, gg = self.overlap_and_grad(pos, masked_pos, kwargs.get('D0g',D0), g_trend=kwargs.get('g_trend','linear')) 
            phi = phi + gw*go
            grads = grads + gw*gg
        return phi, grads
    
    def Objective(self,pos, D0, q_f,masked_pos=None,mask_mode='radial',**kwargs):
        """
        Objective function for the optimization. Includes overlap condition and a Target. Currently only implemented for particle-distributions. 

        Parameters
        ----------
        pos : ndarray
            Nx2 array of positions. 
        D0 : float
            Distance to which the pair-correlation is required to be zero. Currently used for avoiding overlap.
        Q : float
            Maximum Q value to be used for S(q) computation. 
            Since pair-correlation is evaluated from S(q), higher the Q, better the resolution for g2(r).
        q_f : float
            Maximum q value in the masked region. If Target=None, S( q_i < q < q_f ) = 0 (Stealthy HuD)
        masked_pos : ndarray, optional
            Positions that need to be considered for objective function (and gradients) but that are fixed during optimization. Default : None
        """
        if pos.ndim == 1:
            pos = pos.reshape((-1, 2))

        total_pos = pos if masked_pos is None else jnp.vstack([pos,masked_pos])
        batch_size_fac = kwargs.get('batch_size',100)
        Sq = self.Distribution.Sk_jax_custom(custom_pos=total_pos, kmax=self.Qmax,batch_size_fac=batch_size_fac)
        self.Sq = Sq
        Sq_masked = self.mask_Sq(Sq,q_f,mode=mask_mode)
        _Target = jnp.zeros_like(Sq_masked) if self.Target is None else self.mask_Sq(self.Target,q_f,mode=mask_mode)
        weights2 = self.weights_sterm(Sq_masked,Sq,dmean=self.Distribution.dmean,trend=kwargs.get('s_trend','hard')) #jnp.where(Sq_masked>0,1,0)
        #_Target = Target[2]*weights2
        sterm = jnp.sum(weights2*(Sq_masked -_Target)**2/jnp.sum(weights2))#  
        gterm = 0 if D0 == 0 else self.pair_correlation_objective(D0=D0,Sq=Sq,**kwargs) 
        phi = sterm + gterm
        return phi

    def custom_grad(self,pos,D0, q_f,masked_pos=None,mask_mode='radial',**kwargs):
        """
        Gradient function for matching reciprocal-space response + avoiding overlap. 
        Since overlap condition uses ifft of S(q), overlap is avoided with periodic boundaries too.
        """
        if pos.ndim == 1:
            pos = pos.reshape((-1, 2))
        total_pos = pos if masked_pos is None else jnp.vstack([pos,masked_pos])
        x = jnp.array(pos[:, 0], dtype=jnp.float32)  # Changed from jnp.cast
        y = jnp.array(pos[:, 1], dtype=jnp.float32)  # Changed from jnp.cast
        xt = jnp.array(total_pos[:, 0], dtype=jnp.float32)  # Changed from jnp.cast
        yt = jnp.array(total_pos[:, 1], dtype=jnp.float32)  # Changed from jnp.cast
        Sq = kwargs.get('Sq',self.Sq)
        Kx=jnp.ravel(Sq[0])
        Ky= jnp.ravel(Sq[1])
        k_shape = Kx.shape[0]
        batch_size = int(k_shape/(140)) #,dtype=jnp.int32) #3D needs smaller batch for GPU-memory limit
        arg_chunk = []
        arg_chunk_t = []
        for i in range(0, k_shape, batch_size):
            KX_chunk = Kx[i:i+batch_size]
            KY_chunk = Ky[i:i+batch_size]
            arg_chunks = jnp.outer(x, KX_chunk) + jnp.outer(y, KY_chunk) 
            arg_chunks_t = jnp.outer(xt, KX_chunk) + jnp.outer(yt, KY_chunk) 
            arg_chunk.append(arg_chunks)
            arg_chunk_t.append(arg_chunks_t)
        argu_t = jnp.hstack(arg_chunk_t)
        argu = jnp.hstack(arg_chunk)#,axis=0)
        term_real = jnp.cos(argu)
        term_imag = jnp.sin(argu)
        term_real_t = jnp.cos(argu_t)
        term_imag_t = jnp.sin(argu_t)
        #term = jnp.exp(1j*(argu)) # do not reshape or transpose! grad_check pass with no gr
        term = term_real + 1j * term_imag
        #term_t = term_real_t - 1j * term_imag_t
        #nk = jnp.sum((term_real_t - 1j * term_imag_t ),axis=0)
        nkreal = jnp.sum(term_real_t,axis=0)
        nkimag = jnp.sum(term_imag_t,axis=0)
        nk = nkreal - 1j*nkimag #jnp.sum(term_real_t,axis=0) - 1j*jnp.sum(term_imag_t,axis=0)

        Sq_masked = self.mask_Sq(Sq,q_f,mode=mask_mode) #!jnp.where(jnp.logical_or((kdist >= q_f),(kdist <= self.q_i)), 0,(Sq[2])) 
        weights1 = self.weights_sterm(Sq_masked,Sq=Sq,dmean=self.Distribution.dmean,trend=kwargs.get('s_trend','hard')) #!jnp.where(Sq_masked>0,1,0)
        _Target = jnp.zeros_like(Sq_masked) if self.Target is None else self.mask_Sq(self.Target,q_f,mode=mask_mode)

        f_term1 = (weights1*((Sq_masked)-_Target) ).flatten()/jnp.sum(weights1) 

        dgterm = 0 if D0==0 else self.grad_pair_correlation_objective(D0=D0,**kwargs)
        fk = 2*f_term1+dgterm
        large_term = np.array(term * nk)
        large_term = large_term * np.array(fk)
        #large_term = jnp.array(large_term)
        #large_term = term*nk*fk 

        gradx = np.sum(large_term*np.ravel((Sq[0])),axis=1) #do not change
        grady = np.sum(large_term*np.ravel((Sq[1])),axis=1) #do not change
        grads = jnp.imag(jnp.column_stack([gradx,grady])) #do not change
        #grads = -(2/self.Distribution.totalparticles)*grads.flatten() 
        grads = -(2/total_pos.shape[0])*grads.flatten() 
        return grads

    def finite_diff_grad(func, pos, D0, q_i, qmax,epsilon=1e-3): #1e-5 is too small.
        grad_approx = jnp.zeros_like(pos)
        for i in range(len(pos)):
            pos_fwd = pos.at[i].add(epsilon)
            pos_bwd = pos.at[i].add(-epsilon)
            f_fwd = func(pos_fwd, D0, q_i, qmax)
            f_bwd = func(pos_bwd, D0, q_i, qmax)
            grad_approx = grad_approx.at[i].set((f_fwd - f_bwd) / (2 * epsilon))
        return grad_approx

    def interpolate_Target1D(self,Sq_target,**kwargs):
        r"""
        Interpolate the 1D target function to a 2D grid. Assumes isotropy in reciprocal space.
        The 2D grid has a resolution of :math:`\frac{2 \pi}{L}`,
        where :math:`L` is the ``BoxSize`` of the :class:`~tostada.PointDistribution.PointDistribution`.
        The grid is the one of :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom` up to ``self.Qmax``,
        i.e. the format required for the ``Target`` of the :class:`Optimization`.

        Parameters
        ----------
        Sq_target : ~numpy.ndarray
            1D target function for the optimization. Array of shape ``(N, 2)`` prepared as ``[q, S_target(q)]``.
            The point :math:`S(0) = 0` is added in front.
            Caution: ``Sq_target`` must reach the corners of the k-grid, otherwise the interpolation fails.
            They lie at about :math:`\sqrt{2}` ``self.Qmax`` and can be slightly beyond it, so leave some margin.

        **kwargs : dict, optional
            Additional keyword arguments:

            - ``batch_size`` (int, default: ``100``): Passed as ``batch_size_fac`` to :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`, see its documentation for details.

        Returns
        -------
        Target : ~numpy.ndarray
            Array of shape ``(3, n_ky, 2*n_kx - 1)`` in the form ``[kx, ky, S_target(kx, ky)]``,
            which can be used as ``Target`` of the :class:`Optimization`.
        """
        Sq_ = np.vstack([np.array([0,0]),Sq_target]) # Added S(0)=0 for full interpolation range
        Sq_int = interp1d(Sq_[:,0],Sq_[:,1])
        batch_size_fac = kwargs.get('batch_size',100)
        Target_grid = self.Distribution.Sk_jax_custom(kmax=self.Qmax,batch_size_fac=batch_size_fac)
        Sq_target_int = Sq_int(jnp.hypot(Target_grid[0],Target_grid[1]))
        return np.asarray([Target_grid[0], Target_grid[1], Sq_target_int])




