import numpy as np
import jax
import jax.numpy as jnp
from tostada.PhaseDistribution import PhaseDistribution
from jaxopt import LBFGS, ScipyBoundedMinimize
jax.config.update("jax_enable_x64", True)  


class Optimization_phase: 
    r"""
    Constructs an optimizer class for a reciprocal-space optimization of a :class:`~tostada.PhaseDistribution.PhaseDistribution`.
    Uses topology-optimization-style L-BFGS-B optimization with a sigmoid for binarization. Use :meth:`optimize` to run the optimization.
    Implemented for 2D and 3D phase distributions.

    Parameters
    ----------
    Distribution : ~tostada.PhaseDistribution.PhaseDistribution
        The phase distribution object whose image will be optimized. Can be 2D or 3D.

    q_f : float, default: None
        Exclusion zone radius. Required if ``weights`` is ``None``. If ``weights`` is given,
        ``q_f`` does not enter the objective and is only used for the diagnostic values ``max_chi_zone`` and ``chi_ratio``.
        A ``ValueError`` is raised if the zone covers 95 % or more of the modes.

    Target : ~numpy.ndarray or callable, default: None
        Target spectral density in pixel units.
        Array of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)`` with :math:`\mathbf{q} = 0` in the center,
        or a callable that takes the array of :math:`|\mathbf{q}|` and returns such an array. If ``None``, the target is zero.

    s_trend : str, default: 'hard'
        Mask type for the weights in reciprocal space, only used if ``weights`` is ``None``.
        With ``'hard'``, :math:`w(q)` is 1 inside the exclusion zone and 0 outside, see :meth:`w_stealthy`.
        With ``'soft'``, it decays as :math:`e^{-(q/q_f)^2}` inside the zone, see :meth:`w_soft`.

    filter_radius : float, default: None
        Width :math:`\sigma` of the Gaussian filter applied to the image, in the length units of ``resolution``.
        If ``None``, no filter is applied. Larger values give larger features in the final structure,
        but it is not a strict minimum feature size. After filtering,
        the contrast is rescaled by a fixed factor determined from the initial image and the values are clipped to ``[0, 1]``.

    weights : ~numpy.ndarray or callable, default: None
        Weights for the reciprocal-space optimization.
        Array of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)`` with :math:`\mathbf{q} = 0` in the center,
        or a callable that takes the array of :math:`|\mathbf{q}|` and returns such an array.
        If ``None``, they are built from ``q_f`` and ``s_trend``.

    Attributes
    ----------
    opt_image : ~numpy.ndarray
        Array of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)``. The final image, set by :meth:`optimize`.

    result : jaxopt.OptStep
        Result of the last L-BFGS-B run, set by :meth:`optimize`.
        ``params`` is an array of shape ``(N,)`` with the pixel variables before filter and projection,
        where ``N`` is the number of pixels.

    history : list of dict
        Set by :meth:`optimize`. One dictionary per stage with the keys ``stage``, ``beta``, ``gamma``, ``current_obj`` (spectral term),
        ``maxiter`` (number of iterations done), ``restarts``, ``M_nd`` (grayness in percent), ``vf``, ``vf_drift``, ``max_chi_zone``
        and ``chi_ratio``.

    init_image : ~numpy.ndarray
        Initial image ``Distribution._image`` of the distribution used for the optimization.
        Array of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)``.

    ndim : int
        Dimension of the distribution, same as ``Distribution.ndim``.

    Q_feature : jax.Array or None
        Gaussian filter kernel :math:`e^{-(|\mathbf{q}| R)^2 / 2}` in Fourier space with :math:`R` = ``filter_radius``.
        Same shape as the image. ``None`` if ``filter_radius`` is ``None``.
    """
    _DEFAULTS = dict(beta_start=1.0, beta_end=500.0, beta_growth=2.0,
                     gamma_min=1e-2, gamma_end=0.05, lam_v=10.0,
                     n_stages=6, maxcor=5, tol_rounds=20, hard_threshold=None)

    @staticmethod
    def w_stealthy(q_f):
        r"""
        Stealthy weights: :math:`w(q) = 1` for :math:`q \leq q_f`, else 0.

        Parameters
        ----------
        q_f : float
            Radius of the exclusion zone.

        Returns
        -------
        callable
            Function of :math:`q = |\mathbf{q}|`, to be passed as ``weights``.
        """
        return lambda q: jnp.where(q <= q_f, 1.0, 0.0)

    @staticmethod
    def w_band(q_f, q_hi, w_hi=0.05):
        r"""
        Band-limited stealthy: suppress below ``q_f`` and (weakly) above ``q_hi``.

        Narrow annulus -> stripes. ``w_hi`` stays small because sharp interfaces need high-q content,
        so strong suppression there fights binarization.

        Parameters
        ----------
        q_f : float
            Suppress below this value.

        q_hi : float
            Weakly suppress above this value.

        w_hi : float, default: 0.05
            Weight above ``q_hi``.

        Returns
        -------
        callable
            Weight function :math:`w(q)`.
        """
        return lambda q: jnp.where(q <= q_f, 1.0, 0.0) + w_hi*jnp.where(q >= q_hi, 1.0, 0.0)

    @staticmethod
    def w_soft(q_f):
        r"""
        Gaussian taper inside the exclusion zone.

        :math:`w(q) = e^{-(q/q_f)^2}` for :math:`q \leq q_f`, else 0.

        Parameters
        ----------
        q_f : float
            Radius of the exclusion zone.

        Returns
        -------
        callable
            Weight function :math:`w(q)`.
        """
        return lambda q: jnp.exp(-((q/q_f)**2)) * jnp.where(q <= q_f, 1.0, 0.0)

    def __init__(self,Distribution,q_f=None,Target=None, s_trend='hard',filter_radius=None, weights=None): 
        self.Distribution = Distribution
        self.init_image = np.asarray(Distribution._image, dtype=np.float64)
        self.Target = Target
        self.q_f = q_f
        self.ndim = Distribution.ndim
        _axes = [Distribution.fftx, Distribution.ffty]
        _fz   = getattr(Distribution, 'fftz', None)
        if _fz is not None:
            _axes.append(_fz)
        self._qgrid = jnp.meshgrid(*[jnp.asarray(a) for a in _axes], indexing='ij') 
        self._qdist = jnp.sqrt(sum(q**2 for q in self._qgrid))
        self._qgrid = None 
        assert self._qdist.shape == self.init_image.shape, \
            "frequency axes do not match image shape — check fftx/ffty/fftz order"
        if weights is None:
            if q_f is None:                           
                raise ValueError("give q_f, or a weights array/callable")
            weights = self.w_soft(q_f) if s_trend == 'soft' else self.w_stealthy(q_f)
        self._weights = jnp.asarray(weights(self._qdist) if callable(weights) 
                                    else weights, dtype=jnp.float64) 
        self._inner_mask = (jnp.where(self._qdist <= q_f, 1.0, 0.0) if q_f is not None  # changed — diagnostics region only
                            else jnp.where(self._weights >= 0.999*self._weights.max(), 1.0, 0.0))
        self.Target = (jnp.zeros_like(self._qdist) if Target is None 
                       else jnp.asarray(Target(self._qdist) if callable(Target) else Target,
                                        dtype=jnp.float64)) 
        self._weight_sum = jnp.sum(self._weights)
        if q_f is not None: 
            _frac = float(jnp.mean(self._qdist <= q_f))                      # new line
            if not (0.0 < _frac < 0.95):              
                raise ValueError(f"exclusion zone covers {_frac:.1%} of modes "
                                 f"(|q|max = {float(self._qdist.max()):.3g}); check units of q_f")  # new line
        self.Q_feature = None
        self._filter_gain = 1.0
        if filter_radius is not None:
            _qu = jnp.fft.ifftshift(self._qdist)
            self.Q_feature = jnp.exp(-(_qu*filter_radius)**2/2)  
            _f  = np.asarray(self._density_filter(jnp.asarray(self.init_image), self.Q_feature))
            self._filter_gain = float(np.std(self.init_image)) / (float(np.std(_f)) + 1e-20)
        self.opt_image = None
        self.result = None
        self._beta_state = [10.0]
        self._call_count = [0]

    @staticmethod
    def _spectraldensity_jax(image):
        """
        JAX-native spectral density. Identical to the version in PhaseDistribution.
        """
        volumefraction = jnp.mean(image)

        xq = jnp.fft.fftshift(jnp.fft.fftn(image - volumefraction))
        xq = jnp.abs(xq) ** 2 / image.size

        return xq

    @staticmethod       
    def _weights_2d(Xq_masked, qx=None, qy=None, q_f=None, trend='hard',zone_mask=None):
        """
        Weighting function over the exclusion zone.
        """
        if trend == 'hard':
            #weights = jnp.where(Xq_masked > 0, 1, 0)
            weights = zone_mask if zone_mask is not None else jnp.where(Xq_masked > 0, 1, 0)
        elif trend == 'soft':
            qdist   = jnp.linalg.norm(jnp.array([qx, qy]), axis=0)
            weights = jnp.exp(-((qdist / q_f) ** 2)) 
            if zone_mask is not None:            
                weights = weights * zone_mask
        return weights

    @staticmethod  
    def tanh_binarize(x, beta=10.0,x0=0.5):
        r"""
        Smooth step function that pushes values towards 0 and 1.

        .. math::

            \rho = \frac{\tanh(\beta x_0) + \tanh(\beta (x - x_0))}{\tanh(\beta x_0) + \tanh(\beta (1 - x_0))}

        Parameters
        ----------
        x : ~numpy.ndarray
            Values in ``[0, 1]``.

        beta : float, default: 10.0
            Steepness of the step.

        x0 : float, default: 0.5
            Position of the step.

        Returns
        -------
        jax.Array
            Projected values in ``[0, 1]``, same shape as ``x``.
        """
        return (jnp.tanh(beta * x0) + jnp.tanh(beta * (x - x0))) / (jnp.tanh(beta * x0) + jnp.tanh(beta * (1.0 - x0)))

    def _compute_phi(self, image, gamma=0.0, lam_v=0.0, target_volume=None):
        """
        Evaluate the spectral density objective.

        Parameters
        ----------
        image : ~jax.Array
            Current phase field. Array of shape ``(Nx, Ny)`` or
            ``(Nx, Ny, Nz)``.

        gamma : float, optional
            Variance in the values. Default is ``0.0``.

        lam_v : float, optional
            Weight for the volume fraction term in the objective. Default is
            ``0.0``.

        target_volume : float, optional
            Target value of the volume fraction (ratio) to be achieved. Default
            is ``None``.

        Returns
        -------
        phi : ~jax.Array
            Scalar value of the objective.
        """
        Xq = self._spectraldensity_jax(image)#, self.Distribution)
        phi = (jnp.sum(self._weights * (Xq-self.Target) ** 2) / (self._weight_sum + 1e-12))  # changed — w(q) carries the support, so no masking; Target is full-grid
        if target_volume is not None:  
            phi = phi / (target_volume * (1.0 - target_volume)) ** 2  
            phi = phi + lam_v * (jnp.mean(image) - target_volume) ** 2 
        phi = phi + gamma * jnp.mean(4.0 * image * (1.0 - image))
        return phi

    @staticmethod
    def _density_filter(image, q0, gain=1.0):
        """Convolve with a radial kernel in Fourier space for minimum length-scale control."""
        f = jnp.real(jnp.fft.ifftn(jnp.fft.fftn(image) * q0))
        if (gain == 1.0):
            return f
        m = jnp.mean(f)
        return jnp.clip(m + (f - m) * gain, 0.0, 1.0)

    def _spec_of(self, I_flat, beta, x0, target_volume=None): 
        img = I_flat.reshape(self.init_image.shape)   
        if self.Q_feature is not None:                
            img = self._density_filter(img, self.Q_feature, self._filter_gain) 
        if beta is not None:                          
            img = self.tanh_binarize(img, beta=beta, x0=x0)
        Xq = self._spectraldensity_jax(img)           
        s = float(jnp.sum(self._weights*(Xq-self.Target)**2)/(self._weight_sum+1e-12))
        return s if target_volume is None else s/(target_volume*(1.0-target_volume))**2 

    def optimize(self, target_volume=0.5, binarize=True, tol=None, effort=1.0, **advanced):  
        r"""
        Optimize the phase distribution image towards a target spectral density.

        The image :math:`\rho` is optimized so that its spectral density :math:`\tilde{\chi}_V(\mathbf{q})`
        matches ``self.Target`` :math:`T(\mathbf{q})` in the exclusion zone :math:`|\mathbf{q}| \leq q_f` (or as defined by ``weights``).

        The objective function :math:`\phi` is defined as

        .. math::

            \phi = {} & \frac{1}{\left[ v (1 - v) \right]^2}
            \underbrace{\frac{\sum_{\mathbf{q}} w(\mathbf{q})
            \left[ \tilde{\chi}_V(\mathbf{q}) - T(\mathbf{q}) \right]^2}
            {\sum_{\mathbf{q}} w(\mathbf{q})}}_{\text{spectral term}} \\
            & + \underbrace{\lambda_v \left( \langle \rho \rangle - v \right)^2}_{\text{volume fraction term}}
            + \underbrace{\gamma_k \langle 4 \rho (1 - \rho) \rangle}_{\text{grayscale penalty}}

        where :math:`v` is ``target_volume``, :math:`w(\mathbf{q})` are the reciprocal-space weights,
        :math:`\lambda_v` is the volume fraction coefficient (``lam_v``)
        and :math:`\gamma_k` is the grayscale coefficient in stage :math:`k`.

        The optimization variables are the pixel values, bounded to :math:`[0, 1]`.
        The image :math:`\rho` is obtained from them by a Gaussian filter (only if ``filter_radius`` was passed to the constructor),
        followed by the projection :meth:`tanh_binarize` (only if ``binarize`` is ``True``).
        The filter removes features smaller than about ``filter_radius``, and the projection pushes the values towards 0 and 1 again.

        The objective function and its gradient are passed to :class:`jaxopt.ScipyBoundedMinimize` (L-BFGS-B).
        The optimization runs in several stages. For every stage :math:`k`, :math:`\gamma_k` and, if ``binarize`` is ``True``,
        the steepness of the projection are increased.

        Parameters
        ----------
        target_volume : float, default: 0.5
            Target volume fraction :math:`v` of phase ``1``.

        binarize : bool, default: True
            If ``True``, a tanh projection with increasing steepness pushes the pixel values towards 0 and 1.

        tol : float, default: None
            Target value of the spectral term in the last stage, including the factor :math:`1 / [v (1 - v)]^2`
            (as ``current_obj`` in ``self.history``). As long as the term is larger, L-BFGS-B is restarted,
            at most ``tol_rounds`` times. If ``None``, there are no restarts.

        effort : float, default: 1.0
            Scales the maximum number of iterations: ``int(200 * effort)`` per stage and ``int(300 * effort)`` in the last stage.

        **advanced : dict, optional
            Additional options for the optimizer:

            - ``beta_start``, ``beta_end``, ``beta_growth`` (float, default: ``1.0``, ``500.0``, ``2.0``): Initial and maximum steepness of the projection, and the factor between stages. The defaults result in 10 stages.

            - ``gamma_min``, ``gamma_end`` (float, default: ``0.01``, ``0.05``): Grayscale coefficient :math:`\gamma_k` in the first and last stage.

            - ``lam_v`` (float, default: ``10.0``): Volume fraction coefficient :math:`\lambda_v`.

            - ``n_stages`` (int, default: ``6``): Number of optimization stages if ``binarize`` is ``False``.

            - ``maxcor`` (int, default: ``5``): Memory size of L-BFGS-B.

            - ``tol_rounds`` (int, default: ``20``): Maximum number of restarts for ``tol``.

            - ``hard_threshold`` (bool, default: ``binarize``): Set the final image to exactly ``0`` or ``1``.

        Returns
        -------
        phase_opt : ~tostada.PhaseDistribution.PhaseDistribution
            Optimized phase distribution with the same ``resolution`` and ``shape`` as the initial image.
            If ``hard_threshold`` is ``True``,
            the ``round(target_volume * N)`` largest pixels (``N`` is the number of pixels) are set to ``1``
            and all other pixels are set to ``0``.

            Furthermore, the following attributes are set:

            - ``self.opt_image``: the optimized image after the final stage.

            - ``self.result``: the result of the last L-BFGS-B run.

            - ``self.history``: list with one dictionary per stage, with the keys ``stage``, ``beta``, ``gamma``, ``current_obj`` (spectral term), ``maxiter`` (number of iterations done), ``restarts``, ``M_nd`` (grayness in percent), ``vf``, ``vf_drift`` (deviation from ``target_volume``), ``max_chi_zone`` (maximum of :math:`\tilde{\chi}_V` in the exclusion zone) and ``chi_ratio`` (``max_chi_zone`` divided by the mean of :math:`\tilde{\chi}_V`).
        """
        if set(advanced) - set(self._DEFAULTS):
            raise TypeError(f"unknown option(s): {sorted(set(advanced)-set(self._DEFAULTS))}") 
        p = dict(self._DEFAULTS); p.update(advanced)         
        beta_start, beta_end = p['beta_start'], p['beta_end'] 
        beta_growth = p['beta_growth']
        gamma_min = p['gamma_min']
        gamma_end = p['gamma_end']
        lam_v = p['lam_v']
        n_stages = p['n_stages']
        early_maxiter = int(200*effort) 
        final_maxiter = int(300*effort)
        hard_threshold = binarize if p['hard_threshold'] is None else p['hard_threshold']  
        self._beta_state = [beta_start]
        self._call_count = [0]
        self._gamma_state = [0.0]
        x0 = self.Distribution.volumefraction
        x0 = float(np.quantile(self.init_image, 1.0 - target_volume))
        if self.Q_feature is not None:
            _if = np.asarray(self._density_filter(jnp.asarray(self.init_image),self.Q_feature,self._filter_gain))
            x0 = float(np.quantile(_if, 1.0 - target_volume))
        I_flat = jnp.array(self.init_image.ravel())
        N      = I_flat.shape[0]
        self.history = []
        if binarize:
            betas = [beta_start]
            while betas[-1] < beta_end:
                betas.append(min(betas[-1] * beta_growth, beta_end))
        else:
            betas = [None] * n_stages
        gammas = list(np.geomspace(gamma_min, gamma_end, len(betas)))

        def callback(xk):
            self._call_count[0] += 1

        @jax.jit
        def _vg(I_flat, beta, gamma):
            def _phi(I_flat):
                image = I_flat.reshape(self.init_image.shape)
                if self.Q_feature is not None:
                    image = self._density_filter(image, self.Q_feature,self._filter_gain)
                if binarize:
                    image = self.tanh_binarize(image, beta=beta, x0=x0)
                return self._compute_phi(image, gamma=gamma, lam_v=lam_v, target_volume=target_volume)
            return jax.value_and_grad(_phi)(I_flat)

        def wrapped(I_flat):
            _b = 0.0 if self._beta_state[0] is None else self._beta_state[0] 
            return _vg(I_flat, jnp.float64(_b), jnp.float64(self._gamma_state[0]))
        

        lb     = jnp.zeros(N)
        ub     = jnp.ones(N)
        bounds = (lb, ub) #jnp.vstack([lb, ub])
        for k, (beta_k, gamma_k) in enumerate(zip(betas, gammas)):
            _last = (k == len(betas) - 1) 
            _mi   = final_maxiter if _last else early_maxiter
            if binarize:
                self._beta_state[0] = beta_k 
            self._gamma_state[0] = gamma_k
            self._call_count[0] = 0 
            opt = ScipyBoundedMinimize(
                fun            = wrapped,
                method         = 'L-BFGS-B',
                value_and_grad = True,
                maxiter        = _mi,
                tol            = None,
                jit            = False,
                options        = {
                    'ftol'  : 0.0,
                    'gtol'  : 0.0, 
                    'maxcor' : p['maxcor']
                },
                callback       = callback,   # called once per iteration by scipy
            )

            self.result  = opt.run(I_flat, bounds=bounds)

            I_flat        = self.result.params
            _rounds = 0
            if _last and tol is not None:                     
                for _r in range(p['tol_rounds']):             
                    if self._spec_of(I_flat, beta_k if binarize else None, x0, target_volume) <= tol: 
                        break                                 
                    self.result = opt.run(I_flat, bounds=bounds)
                    I_flat      = self.result.params          
                    _rounds     = _r + 1                      
            img_k = I_flat.reshape(self.init_image.shape)
            if self.Q_feature is not None: 
                img_k = self._density_filter(img_k, self.Q_feature,self._filter_gain) 
            if binarize:
                img_k = self.tanh_binarize(img_k, beta=beta_k, x0=x0)

            Xq_k  = self._spectraldensity_jax(img_k)
            _spec = float(jnp.sum(self._weights * (Xq_k-self.Target)**2)  
                          / (self._weight_sum + 1e-12)
                          / (target_volume*(1.0-target_volume))**2)
            _chi_in  = float(jnp.max(Xq_k * self._inner_mask)) #!new 
            _chi_avg = float(jnp.mean(Xq_k)) #! new
            self.history.append(dict( current_obj = _spec,
                                     stage=k, beta=beta_k, gamma=gamma_k,
                                     maxiter=self._call_count[0],
                                     max_chi_zone = _chi_in, #! new
                                     chi_ratio=_chi_in/max(_chi_avg,1e-30), #!new
                                     M_nd=float(100.0 * jnp.mean(4.0 * img_k * (1.0 - img_k))),
                                     restarts=_rounds,        
                                     vf=float(jnp.mean(img_k)), vf_drift=float(jnp.mean(img_k)) - target_volume))
            print(self.history[-1])
            if (binarize and not _last and self._call_count[0] == 0
                    and self.history[-1]['M_nd'] < 1e-6):
                print(f"  projection saturated at stage {k}; skipping {len(betas)-k-1} stage(s)")
                break                                         
        final_image = np.array(img_k)
        if hard_threshold:
            _flat = final_image.ravel() 
            _k    = int(round(target_volume * _flat.size))    
            _out  = np.zeros_like(_flat)                      
            if _k > 0:                                        
                _out[np.argsort(_flat, kind='stable')[::-1][:_k]] = 1.0
            final_image = _out.reshape(final_image.shape)     
        self.opt_image       = final_image
        phase_opt = PhaseDistribution(final_image, self.Distribution.resolution)
        return phase_opt