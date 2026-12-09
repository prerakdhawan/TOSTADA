import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import warnings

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
    """
    Constructs an optimizer class for a reciprocal-space optimization. Currently only implemented for PointDistribution and in 2D.
    """
    def __init__(self,Distribution,Qmax=100,Target=None):
        """
        Parameters
        ----------
        Distribution : obj
            The PointDistribution object whose positions need to be tuned.
        
        Qmax : float
            Maximum Q for which Sq needs to be computed.
        
        Target : ndarray, optional
            Target to be matched for optimization. If None, uses simply S(q). If 1D, uniformly interpolates to a 2D grid.
        
        """
        self.Distribution = Distribution
        self.init_positions = self.Distribution.positions[:,:-1] #Positions before the optimization. z-coordinate ignore currently
        self.Target = Target
        self.Qmax = Qmax
        self.D0 = self.Distribution.diameter
        self.q_i = 0.5*2*jnp.pi/self.Distribution.BoxSize[0]   # half the first shell 2 pi / L: only q = 0 is excluded
        self.verbose = True

    def _log(self, msg):
        """Print progress messages only if self.verbose."""
        if self.verbose:
            print(msg)

    def optimize(self, q_f, maxiter=1000, tol=1e-8, D0=None, positions=None, masked_pos=None, mask_mode = 'radial', verbose=None, **kwargs):
        """
        Optimizes the positions of the scatterers to the input Target. 
        
        Parameters
        ----------
        q_f : float
            Maximum q value in the masked region. If Target=None, S( q_i < q < q_f ) = 0 (Stealthy HuD)
        maxiter : int, optional
            Maximum value till which the optimization needs to be run. Default : 1000
        tol : float, optional
            Tolerance for the optimization. Default : 1e-8
        D0 : float, optional
            Distance to which the pair-correlation is required to be zero. Currently used for avoiding overlap. 
            If None, uses the particle diameter of the PointDistribution, so the overlap term is ON unless the diameter is 0.
            Pass D0=0 explicitly for an un-constrained optimization (no overlap/aggregation constraint).
        positions : ndarray, optional
            Specific positions that need to be optimized. If None, uses positions from self.Distribution. If None, uses self.positions
        masked_pos : ndarray, optional
            Positions that need to be considered for objective function (and gradients) but that are fixed during optimization. Default : None
        mask_mode : str, optional
            Shape of the ROI in the reciprocal space: 'radial' (q_i <= |q| < q_f) or 'rect' (|q_x| <= q_f, |q_y| <= q_f2). Default : 'radial'
        verbose : bool, optional
            Print progress (ROI size, every 5th iteration, final state). None keeps the current setting (self.verbose, default True).

        kwargs
        ------
        q_f2 : float, optional
            q_f along the y direction. 
        
        g_trend : str, optional
            Trends for pair-correlation weights. Possible inputs: 'linear' (1-r/D) and 'exp' (exp(-r/D)^2)
        
        s_trend : str, optional
            Trends for structure factor weights. Possible inputs: 'hard' (hard mask for S(q_i<q<q_f)) and 'soft' (soft mask for S(q_i<q<q_f))

        batch_size : int, optional
            batch_size_fac for Sk_jax_custom when the ROI is built. Default : 100

        The ROI is (re)built whenever q_f, q_f2, mask_mode, s_trend, D0, g_trend, Qmax or the Target differ from the last build,
        so repeated calls with new settings are not silently ignored.
        """
        if verbose is not None:
            self.verbose = bool(verbose)
        inputs = self.init_positions.flatten() if positions is None else positions.flatten()
        D0 = self.D0 if D0 is None else D0
        self.current_iter=0
        self.ensure_roi(q_f, q_f2=kwargs.get('q_f2'), mode=mask_mode, s_trend=kwargs.get('s_trend','hard'),
                        D0=D0, g_trend=kwargs.get('g_trend','linear'), batch_size=kwargs.get('batch_size',100))
        self.masked_pos = (jnp.zeros((0, 2), dtype=jnp.float64) if masked_pos is None  else jnp.asarray(masked_pos, dtype=jnp.float64))
        self._L = jnp.asarray(self.Distribution.BoxSize[:2], dtype=jnp.float64)
        # no bounds on the positions: S and the overlap term are periodic, so walls at +-L/2 would only pin
        # points that want to cross the edge (B20); the result is wrapped back into the box below
        wrapped_objective = lambda inputs: self.objective_with_custom_grad(inputs, D0, **kwargs)
        opt = ScipyMinimize(fun=wrapped_objective,method='L-BFGS-B',value_and_grad=True,maxiter=maxiter,tol=tol,jit=False)
        result = opt._run(inputs,bounds=None) #for scipyminimize
        optimized = self.wrap_positions(result.params.reshape((-1, 2)))
        result = result._replace(params=optimized.ravel())
        self.opt_positions = optimized
        self.results = result
        self._log("Current phi = {}".format(result.state))
        return result.state, optimized 

    def wrap_positions(self, positions):
        """Map positions (N, 2) into the periodic box [-L/2, L/2) of self.Distribution."""
        L = jnp.asarray([float(b) for b in self.Distribution.BoxSize[:2]], dtype=jnp.float64)
        return jnp.mod(jnp.asarray(positions, dtype=jnp.float64) + L/2, L) - L/2

    def objective_with_custom_grad(self,inputs,D0,**kwargs):
        """
        Returns the value of the objective function along with its gradient. 
        Gradient is computed using a custom function (only implemented for PointDistribution currently)
        """
        self.current_iter = self.current_iter+1
        pos = jnp.asarray(inputs, dtype=jnp.float64).reshape((-1, 2))
        value,grad = self.objective_and_grad(pos, self.masked_pos, self.KX_roi, self.KY_roi, self.T_roi, D0,**kwargs)
        value = value 
        grad = grad 
        if (np.mod(self.current_iter,5)==0) and self.verbose:
            print ('Current iteration : {i}, Objective = {ob} with gradient = {gr}'.format(i=self.current_iter,ob=value,gr=np.sum(np.abs(grad)) ))
        return value, grad

    @staticmethod
    def weights_gterm(_cdist,D0,trend=['linear','exp']):
        if (trend=='linear'):
            weights=jnp.maximum(0,1-_cdist/D0)
        elif (trend=='linear2'):
            weights=jnp.maximum(0,1-_cdist/D0)**2
        elif (trend=='exp'):
            weights = jnp.exp(-(_cdist/D0)**2/0.5) 
        return weights

    @staticmethod
    def dweights_gterm(_cdist,D0,trend=['linear','exp']):
        """
        dw/dr for weights_gterm. Needed because the pair term is now
        evaluated in real space, where the gradient is analytic.
        """
        if (trend=='linear'):
            dw = jnp.where(_cdist < D0, -1.0/D0, 0.0)
        elif (trend=='linear2'):
            dw = jnp.where(_cdist < D0,-2.0*(1.0-_cdist/D0)/D0, 0.0)
        elif (trend=='exp'):
            dw = -4.0*_cdist/D0**2 * jnp.exp(-(_cdist/D0)**2/0.5)
        return dw 
    
    @staticmethod
    def weights_sterm(Sq_term,Sq=None,dmean=None,trend=['hard','soft']):
        if (trend=='hard'):
            weights = jnp.where(Sq_term>0,1,0)
        elif (trend=='soft'):
            qdist = jnp.hypot(Sq[0], Sq[1])
            weights = jnp.exp(-(dmean*qdist/2)**2)
        return weights

    def overlap_and_grad(self, pos, masked_pos, D0, g_trend='linear'):
        """
        Real-space replacement for pair_correlation_objective defined earlier using IFFT(Sq).
        phi_g = (1/N) * sum_{distinct pairs} w(r_ij),  minimum image.
        Same quantity the FFT route approximated, but evaluated where 
        the overlap actually lives (r < D0), not inside the ROI.      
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
        """
        Zero S outside the ROI. The ROI always contains the first shell |q| = 2 pi / L and excludes only q = 0.
        The cut sits at q_i = pi / L, halfway between them: the k-values of Sk_jax_custom are rounded to 4 decimals,
        so a cut exactly at 2 pi / L would include or drop the first shell depending on L (B8).
        """
        qdist = jnp.hypot(Sq[0], Sq[1])
        q_cut = self.q_i
        if (mode=='radial'):
            masked_S = jnp.where(jnp.logical_or((qdist >= q_f),
                                                (qdist < q_cut)), 0, Sq[2])
        elif (mode=='rect'):
            q_f2 = q_f if q_f2 is None else q_f2
            masked_S = jnp.where(jnp.logical_and(jnp.abs(Sq[0])<=q_f,jnp.abs(Sq[1])<=q_f2 ), Sq[2],0 )
            masked_S = jnp.where(qdist < q_cut,0,masked_S)
        else:
            raise ValueError("mask_mode must be 'radial' or 'rect', got {!r}".format(mode))
        return masked_S

    def _roi_key(self, q_f, q_f2, mode, s_trend, D0, g_trend):
        """Everything the ROI depends on; build_roi stores it, ensure_roi compares against it."""
        f = lambda v: None if v is None else float(v)
        return (f(q_f), f(q_f2), mode, s_trend, f(D0), g_trend, f(self.Qmax), id(self.Target))

    def ensure_roi(self, q_f, q_f2=None, mode='radial', s_trend='hard', D0=None, g_trend='linear', batch_size=100):
        """
        Build the ROI unless it was already built with exactly these settings (and the same Qmax and Target).
        Returns the ROI indices (self.kroi).
        """
        D0 = self.D0 if D0 is None else D0
        if getattr(self, '_roi', None) != self._roi_key(q_f, q_f2, mode, s_trend, D0, g_trend):
            self.build_roi(q_f, q_f2=q_f2, mode=mode, s_trend=s_trend, D0=D0, g_trend=g_trend, batch_size=batch_size)
        return self.kroi
    
    def build_roi(self, q_f, q_f2=None, mode='radial', s_trend='hard', **kwargs):
        """
        Precompute the flat list of k-vectors inside the ROI. 
        Since the BoxSize and q_f remains unchanged during the optimization, the Kx, Ky grid is saved and reused throughout the optimization.
        
        Parameters
        ----------
        q_f : float
            Maximum q value in the masked region. If Target=None, S( q_i < q < q_f ) = 0 (Stealthy HuD)
        
        q_f2 : float, optional
                    q_f along the y direction. 
                
        mode : str, optional
            Shape of the ROI in the reciprocal space: 'radial' (q_i <= |q| < q_f) or 'rect' (|q_x| <= q_f, |q_y| <= q_f2). Default : 'radial'
                
        s_trend : str, optional
            Trends for structure factor weights. Possible inputs: 'hard' (hard mask for S(q_i<q<q_f)) and 'soft' (soft mask for S(q_i<q<q_f))

        kwargs
        ------
        D0 : float, optional
            Overlap distance for the V(r) table. Default : particle diameter. 0 builds no table.
        g_trend : str, optional
            Trend of the overlap weights ('linear', 'linear2', 'exp'). Default : 'linear'
        batch_size : int, optional
            batch_size_fac for Sk_jax_custom. Default : 100

        Notes
        -----
        The k-grid (and the overlap table built from it) is computed WITHOUT the weights of the PointDistribution: the grid only fixes
        which k-vectors exist, and the overlap term depends on the positions only.
        Target values that are NaN mean "not prescribed": these k-vectors are left out of the ROI.
        """
        if mode not in ('radial', 'rect'):
            raise ValueError("mask_mode must be 'radial' or 'rect', got {!r}".format(mode))
        bsf = kwargs.get('batch_size', 100)
        dist = self.Distribution
        if dist.weights is not None:            # grid and overlap table never depend on the weights
            dist = PointDistribution(np.asarray(dist.positions), dist.diameter, dist.BoxSize)
        Sq = dist.Sk_jax_custom(kmax=self.Qmax,batch_size_fac=bsf)
        self.Sq = Sq # reuse for Gr
        qdist = jnp.hypot(Sq[0], Sq[1])
        q_cut = self.q_i                        # first shell |q| = 2 pi / L always in the ROI, only q = 0 out (B8, see mask_Sq)
        if (mode == 'radial'):                  
            keep = jnp.logical_and(qdist < q_f, qdist >= q_cut)
        elif (mode == 'rect'):                                   
            q_f2 = q_f if q_f2 is None else q_f2                 
            keep = jnp.logical_and(                              
                jnp.logical_and(jnp.abs(Sq[0]) <= q_f, jnp.abs(Sq[1]) <= q_f2),
                qdist >= q_cut)             
        keep = jnp.ravel(keep)
        g_trend = kwargs.get('g_trend','linear')
        K = keep.shape[0] 
        D0g = kwargs.get('D0', self.D0)                   
        if (D0g is not None) and (D0g > 0) and (np.pi/self.Qmax > D0g/3):
            warnings.warn("Overlap table grid spacing pi/Qmax = {:.3g} is coarser than D0/3 = {:.3g}: the minimum distance D0 is "
                          "not resolved and will not be enforced. Increase Qmax.".format(float(np.pi/self.Qmax), D0g/3), RuntimeWarning)
        if (D0g is not None) and (D0g > 0):
            Gr = self.Distribution.pair_corr_Sq_jax(Sq)
            wr = self.weights_gterm(jnp.hypot(Gr[1], Gr[0]), D0g, trend=g_trend)
            u  = jnp.ravel(jnp.abs(jnp.fft.fftshift(jnp.fft.fft2(wr/jnp.sum(wr)))))/K 
            self.build_vtable(u, qdist, D0g)             
        else:
            self._Vtab = None
        idx = jnp.where(keep)[0]
        if self.Target is not None:             # NaN target = not prescribed: leave these k-vectors out
            prescribed = ~np.isnan(np.ravel(np.asarray(self.Target[2]))[np.asarray(idx)])
            if not prescribed.any():
                raise ValueError("The target is not set anywhere in the ROI (only NaN).")
            idx = idx[jnp.asarray(prescribed)]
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
        self._roi = self._roi_key(q_f, q_f2, mode, s_trend, D0g, g_trend)
        self._log("ROI: {m} of {t} k-points".format(m=idx.shape[0], t=K))
        return idx 

    # ------------------------------------------------------------------------------------------------
    # Evaluation on the ROI
    # ------------------------------------------------------------------------------------------------

    def S_roi(self, positions=None, weights=None):
        """
        Structure factor S(q) = |sum_j w_j exp(i q.r_j)|^2 / N on the ROI vectors (after build_roi), computed with Sk_jax_custom
        on the same grid the ROI was taken from.

        Parameters
        ----------
        positions : ndarray (N, 2), optional
            All positions (with masked points: [free, masked]). Default : positions of self.Distribution.
        weights : ndarray (N,), optional
            Real or complex weights. Default : all 1.

        Notes
        -----
        Sk_jax_custom uses exp(+i q.r); S(-q) is obtained with np.conj(weights). Computed in float32 (relative error ~1e-5).
        """
        pos = np.asarray(self.Distribution.positions if positions is None else positions)[:, :2]
        dist = PointDistribution(pos, 0.0, self.Distribution.BoxSize, weights=weights)
        grid = dist.Sk_jax_custom(kmax=self.Qmax, batch_size_fac=1)
        return np.ravel(np.asarray(grid[2]))[np.asarray(self.kroi)]

    def phi_S(self, positions=None, weights=None):
        """
        Target part of the objective, sum_q W (S - T)^2 / sum_q W over the ROI, without the overlap term.
        The overlap term is measured relative to a random pattern and can be negative, so only phi_S tells how well the target is met.
        Arguments as in S_roi.
        """
        S = self.S_roi(positions, weights)
        W = np.asarray(self.W_roi)
        return float(np.sum(W*(S - np.asarray(self.T_roi))**2)/np.sum(W))

    def roi_image(self, values):
        """
        Place one value per ROI vector into a 2D image for plotting (NaN outside the ROI).

        Returns
        -------
        image : ndarray (2M+1, 2M+1)
        imshow_kw : dict
            origin and extent, use as ax.imshow(image, **imshow_kw).
        """
        dq = 2*np.pi/float(self.Distribution.BoxSize[0])
        ix = np.rint(np.asarray(self.KX_roi)/dq).astype(int)
        iy = np.rint(np.asarray(self.KY_roi)/dq).astype(int)
        M = int(np.abs(np.concatenate([ix, iy])).max())
        image = np.full((2*M + 1, 2*M + 1), np.nan)
        image[iy + M, ix + M] = np.asarray(values)
        e = (M + 0.5)*dq
        return image, dict(origin="lower", extent=(-e, e, -e, e))
    
    def build_vtable(self, u, qdist, D0g, nr=4000, nbin=4000):
        """
        V(r) = sum_k u_k cos(k.r),
        sum_k u_k (S_k - 1)  ==  (1/N) sum_{i!=j} V(r_ij)
        u is radially symmetric, so the angular sum over each |k| shell is J0(|k| r).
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
        self._log("V(r): V(0) = {v:.4e}, support r_cut = {c:.4f} (D0 = {d})".format(v=float(V[0]), c=rc, d=D0g))
        
    def objective_and_grad(self,pos, masked_pos, KX, KY, T,D0,**kwargs):
        """ 
        Fused objective + analytic gradient over ROI k-points only.
        Identical maths to Objective/custom_grad, real arithmetic only,
        no chunking needed (N x M is small), no host round-trip.

        Parameters
        ----------
        pos : ndarray
            positions to be optimized
        masked_pos : ndarray
            masked positions that remain unchanged in the optimization
        KX : ndarray
            Kx values for evaluating the objective 
        KY : ndarray
            Ky values for evaluating the objective
        T : ndarray
            Target S(q) 
        D0 : float
            Distance for evaluating the overlap condition. If D=0, only evaluates the objective with S(q).

        Returns
        -------
        phi : float
            Objective function
        
        grads : ndarray
            Gradients of the objective function with respect to the positions.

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
        """
        Interpolate the 1D target function to a 2D grid. Assumes isotropy in reciprocal space. The 2D grid has resolution of 2\\pi/ PointDistribution.BoxSize
        
        Parameters
        ----------
        Sq_target : Nx2 array
            1D Target function for the optimization prepared as [q , S_target(q)]. Caution: Sq_target must be pre-computed for Qmax larger than np.sqrt(2) * self.Qmax
        """
        Sq_ = np.vstack([np.array([0,0]),Sq_target]) # Added S(0)=0 for full interpolation range
        Sq_int = interp1d(Sq_[:,0],Sq_[:,1])
        batch_size_fac = kwargs.get('batch_size',100)
        Target_grid = self.Distribution.Sk_jax_custom(kmax=self.Qmax,batch_size_fac=batch_size_fac)
        Sq_target_int = Sq_int(jnp.hypot(Target_grid[0],Target_grid[1]))
        return np.asarray([Target_grid[0], Target_grid[1], Sq_target_int])




