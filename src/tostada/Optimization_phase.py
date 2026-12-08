import numpy as np
import jax
import jax.numpy as jnp
from tostada.PhaseDistribution import PhaseDistribution
from jaxopt import LBFGS, ScipyBoundedMinimize
jax.config.update("jax_enable_x64", True)  


class Optimization_phase: 
    """
    Constructs an optimizer class for a reciprocal-space optimization of PhaseDistributions. 
    Uses Topology-Optimization style LBFGS optimization with sigmoid for binarization.
    Implemented for 2D/3D PhaseDistributions. 
    """
    _DEFAULTS = dict(beta_start=1.0, beta_end=500.0, beta_growth=2.0,
                     gamma_min=1e-2, gamma_end=0.05, lam_v=10.0,
                     n_stages=6, maxcor=5, tol_rounds=20, hard_threshold=None)

    @staticmethod
    def w_stealthy(q_f):
        """w = 1 for |q| <= q_f, else 0."""
        return lambda q: jnp.where(q <= q_f, 1.0, 0.0)

    @staticmethod
    def w_band(q_f, q_hi, w_hi=0.05):
        """Band-limited stealthy: suppress below q_f and (weakly) above q_hi.
        Narrow annulus -> stripes. w_hi stays small because sharp interfaces need
        high-q content, so strong suppression there fights binarization."""
        return lambda q: jnp.where(q <= q_f, 1.0, 0.0) + w_hi*jnp.where(q >= q_hi, 1.0, 0.0)

    @staticmethod
    def w_soft(q_f):
        """Gaussian taper inside the exclusion zone."""
        return lambda q: jnp.exp(-((q/q_f)**2)) * jnp.where(q <= q_f, 1.0, 0.0)

    def __init__(self,Distribution,q_f=None,Target=None, s_trend='hard',filter_radius=None, weights=None): 
        """
        Parameters
        ----------
        Distribution : PhaseDistribution
            The phase distribution object whose image will be optimized. Can be 2D or 3D

        q_f : float
            Exclusion zone radius.

        Target : array or None
            Target spectral density. If None, target is zero.

        s_trend : str
            Mask type for the weights in reciprocal-space. If 'soft', gives a smooth w(q). Default : 'hard' (w(q)=1 or 0 in the ROI) 
        
        filter_radius : float
            Minimum feature size in the optimization. Larger value gives larger features in the final structure

        """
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
        """
        Smooth approximation to a binary step for obtaining binarized features.
        Parameters
        ----------
        x : ndarray
            Dataset to be binarized
        beta : float
            Controls the steepness of the mapping. 
        x0 : float
            Center value.

        """
        return (jnp.tanh(beta * x0) + jnp.tanh(beta * (x - x0))) / (jnp.tanh(beta * x0) + jnp.tanh(beta * (1.0 - x0)))

    def _compute_phi(self, image, gamma=0.0, lam_v=0.0, target_volume=None):
        """
        Evaluate the spectral density objective.

        Parameters
        ----------
        image : (N, M) jnp.ndarray
            Current phase field
        
        gamma : float
            Variance in the values. 
        
        lam_v : float
            Weight for the volume fraction term in the objective
        
        target_volume : float
            Target value of the volume fraction (ratio) to be achieved

        Returns
        -------
        phi : scalar jnp.array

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
        """Convolve with a radial kernel in Fourier space for mininum length-scale control). """ 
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
        '''
        Optimizer (using L-BFGS-B) for the phase distribution image. Optionally binarizes the image using a sigmoid function with annealing.

        Parameters
        ----------
        maxiter : int
            Maximum number of iterations for the optimizer.
        
        binarize : bool
            Whether to binarize the image using a sigmoid function.
        
        beta_start : float
            Initial steepness for the sigmoid binarization.
        
        beta_end : float
            Maximum steepness for the sigmoid binarization (not always reached, depends on convergence).
        
        target_volume : float
            Target volume fraction. Default : 0.5

        Returns
        -------
        phase_opt : PhaseDistribution 

        '''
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