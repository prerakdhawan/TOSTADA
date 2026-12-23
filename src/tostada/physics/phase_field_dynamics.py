import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import os
import sys
from PIL import Image
import glob
import shutil
from time import time
from scipy.stats import norm
from tostada.PhaseDistribution import PhaseDistribution
import importlib.util
def _resolve_tqdm(prefer_widget=True):
    from tqdm import tqdm as std_tqdm
    if not prefer_widget or os.environ.get("TOSTADA_PLAIN_TQDM"):
        return std_tqdm
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is None or shell.__class__.__name__ != "ZMQInteractiveShell":
            return std_tqdm
    except Exception:
        return std_tqdm
    if importlib.util.find_spec("ipywidgets") is None:
        return std_tqdm
    from tqdm.notebook import tqdm as nb_tqdm
    return nb_tqdm
tqdm = _resolve_tqdm() 

try:
    import cupy as cp
    from cupyx.scipy.ndimage import laplace
    import cupyx.scipy.fft as _fftmod 
    cp.asarray([0])
    #print ('GPU detected. Using CUDA.')
    ON_GPU = True
    def asnumpy(x):
        return cp.asnumpy(x)
    
except Exception as e:
    #print (f"GPU not available : {e}")
    import numpy as cp
    from scipy.ndimage import laplace
    import scipy.fft as _fftmod
    ON_GPU = False 
    def asnumpy(x):
        return x
_FFT_WORKERS = os.cpu_count() or 1 
def rfftn(x):
    """Forward real FFT, multithreaded on CPU.""" 
    if ON_GPU: 
        return _fftmod.rfftn(x) 
    return _fftmod.rfftn(x, workers=_FFT_WORKERS) 
 
def irfftn(x, shape): 
    """Inverse real FFT, multithreaded on CPU."""
    if ON_GPU: 
        return _fftmod.irfftn(x, s=shape)
    return _fftmod.irfftn(x, s=shape, workers=_FFT_WORKERS)
 
class PhaseField:
    """
    Time evolve a `tostada.PhaseDistribution` in 2D/3D with GPU acceleration (CuPy) using phase field theory. 
    The phase evolution occurs with thermodynamic, symmetry and other considerations imposed via an appropriate free-energy for a given morphology.
    The `PhaseDistribution` modelled here can be interpretted as a spatially inhomogeneous field that, when optimized via a free-energy minimization protocol, 
    exhibits several spatial localized maximas, each of which can be identified as the average location of atoms/particles. 
    Such a phase evolution has been widely used to study grain boundary dynamics, crystal nucleation, crystal growth, glass formation, crack propagation and etc.      
    
    Parameters
    ----------

    model : str
        The basic free energy term that needs to be minimized. Since the phase evolution hinges on free-energy minimization, perturbative terms 
        can be added so long as the gradients w.r.t phase distribution (or the Chemical Potential) are analytic.
        Current available options are `cahn_hilliard`,`swift_hohenberg`,`ks_damped`,`pfc_hex`,`pfc_bcc`,`pfc_square`,`xpfc`
        
    N : int, optional
        Number of pixels in each dimension. Default: 64.
    p : float, optional
        Volume-fraction control, where solid fraction = 0.5 - p/2. For p = 0.14, solid fraction = 0.43. Default: 0.14
    D : float, optional
        Mobility or diffusion coefficient. Default: 1.0. A larger value implies faster simulation. For convergence, reduce dt appropriately.
    num_iter : int, optional 
        Number of time-stepping iterations. Default: 5000.
    dt : float, optional 
        Time step size. Default: 0.001.
    frame_iter : int, optional 
        Interval for saving, evaluating spectral density and plotting frames Default: 50. 
        For 3D, keep this large as these are expensive evaluations and are only needed in few time steps.
    is_3D : bool, optional
        Is the phase distribution in 3D or 2D. Default: False (ndim=2D)
    resolution : float, optional
        Resolution of each pixel in microns. Default: 0.01 microns
        Enters the dynamics only when scheme='semi_implicit'; see `scheme`.
    seed : int, optional, optional
        Seed for the random initialization. Change for different outcomes.
    initial_state : ndarray, optional
        Initialized state. If None, creates a random one with self.seed
    scheme : {'euler', 'semi_implicit'}, optional
        Time integrator. 
        'semi_implicit' is spectral: wavevectors are built from `resolution`. gamma, q0 and D are in physical units (per micron), 
        and the stiff linear term is treated implicitly, allowing a ~100x larger dt.
        'euler' is the legacy explicit path. Its Laplacian is the 5-point stencil with unit grid spacing,
        so `resolution` does NOT enter the dynamics and every length-carrying parameter is in PIXELS: 
        gamma/resolution**2 and D/resolution**2 reproduce a physical run, and the interface width is sqrt(gamma) pixels, not microns.  
        For the Swift-Hohenberg/PFC family q0 is in rad/pixel and the quench depth enters as r/q0**4, so the two schemes agree only at q0 = 1. 
        Use 'semi_implicit' for quantitative work in physical units.  
        Default: 'euler'.
    """
    def __init__(
        self,
        model=['cahn_hilliard','swift_hohenberg','ks_damped','pfc_hex','pfc_bcc','pfc_square','xpfc'],
        N: int = 64,
        p: float = 0.14,  # p controls volume fraction: 0.5 + p/2 = solid fraction
        D: float = 1,
        num_iter: int = 5000,
        dt: float = 0.001,
        frame_iter: int = 50,
        is_3D = False,
        resolution = 0.01,
        seed = None,#12,
        initial_state=None,
        # removed: dx -- the grid spacing is `resolution` (microns), so every wave number is in 1/micron
        scheme: str = 'euler',         # 'euler' (legacy) or 'semi_implicit' (spectral, ~100x larger dt)
    ) -> None:
        self.model=model,
        self.N = N
        self.p = p  # p = 0.14 gives 43% solid (0.5 - 0.14/2 = 0.43)
        self.D = D
        self.num_iter = num_iter
        self.dt = dt
        self.frame_iter = frame_iter
        self.is_3D = is_3D
        self.ndim = int(3*self.is_3D + 2*np.logical_not(self.is_3D)) #dimensionality (2D or 3D)
        self.resolution = resolution
        self.seed = seed if seed is not None else 12
        self.initial_state = initial_state
        # removed: self.dx
        self.scheme = scheme
        self._is_explicit_model = self.model[0] in ('swift_hohenberg', 'ks_damped') 
        self._q_cache = None 

    #build and cache the reciprocal-space grid ONCE.
    def _spectral_grid(self):
        if self._q_cache is not None:
            return self._q_cache 
        N, res = self.N, self.resolution
        q_full = 2 * np.pi * np.fft.fftfreq(N, d=res)
        q_half = 2 * np.pi * np.fft.rfftfreq(N, d=res)
        axes = [q_full] * (self.ndim - 1) + [q_half]
        grids = np.meshgrid(*axes, indexing='ij')
        q2 = sum(g ** 2 for g in grids)
        self._q_vec = [cp.asarray(g) for g in grids]
        self._q_cache = (cp.asarray(q2), cp.asarray(np.sqrt(q2)))
        return self._q_cache

    @staticmethod
    def mu_Cahn_Hilliard(psi: cp.ndarray, gamma: float, a: float = -1.0, b: float = 1.0): 
        """
        Chemical potential for solve the Cahn-Hilliard (CH) equation. With an unstable random distribution of concentration field c(r) for a particular
        volume fraction as an initial guess, the system evolves in a manner that minimizes the surface energy. 
        Depending on the initial conditions and the volume fraction, different two-phase distributions like nucleation and spinodal decomposition can be obtained.
        Final result is a phase distribution (`tostada.PhaseDistribution` object).

        Parameters
        ----------
        psi : cupy ndarray
            Phase field as a 2D/3D cupy array
        gamma : float
            Controls the spatial width of the transition regions between different phases. 
            In pixels**2: this route uses a unit-spacing Laplacian. See `scheme`.
        a : float, optional
            Parameter controlling the quadratic term in the double-well potential of the local free energy. Default : -1.0
        b : float, optional
            Parameter controlling the 4th order term in the double-well potential of the local free energy. Default : +1.0
        """
        lap_c = laplace(input=psi, mode="wrap")
        mu = b * (psi**3) + a*psi - (1/4)-(gamma * lap_c)
        return -mu
    
    @staticmethod
    def mu_Swift_Hohenberg(psi: cp.ndarray,r: float, q0 : float = 1): 
        """
        Chemical potential for solving Swift-Hohenberg equation. When free energy is chosen for Swift-Hohenberg, the field is evolved using this mu. 
        Please note : since the free-energy for Swift-Hohenberg and for a phase-field crystal (PFC) are identical, the chemical potential for both cases are the same.
        Only difference is that PFC is mass-conserving (mean value of psi remains unchanged over time) and so laplacian of mu is time evolved.

        Parameters
        ----------
        psi : cupy ndarray
            Phase field as a 2D/3D cupy array
        r : float
            Effective Temperature control parameter. Acts similar to E/kT term. Controls order vs disorder.
        q0 : float, optional
            Charateristic spatial frequency. Controls the characteristic length scale of the domain (q0 = 2pi/Dmean).
        """
        lap_c = laplace(psi, mode="wrap")
        lap2_c = laplace(lap_c, mode="wrap")
        mu = psi * (q0**4+r) + 2*q0**2*lap_c + lap2_c + psi**3
        return -mu
    
    @staticmethod
    def mu_PFC_square(psi: cp.ndarray,r: float): 
        """
        Todo : Failed in testing. Recheck the expressions.
        Current expressions only evaluated for q0=1
        """
        lap_c = laplace(psi, mode="wrap")
        lap2_c = laplace(lap_c, mode="wrap") #k4 term
        lap4_c = laplace(lap2_c, mode="wrap")# k8 term
        mu = psi *(4+r) + 13*lap2_c + 7*lap4_c + 12*lap_c + psi**3
        return -mu
    
    @staticmethod
    def mu_PFC_square_spectral(psi, kx, ky, eps, r, q1=1.0, q2=cp.sqrt(2) ):
        """
        Semi-spectral chemical potential for square lattice.
        """
        psi_hat = cp.fft.fftn(psi)
        k2 = kx**2 + ky**2
        L1 = (q1**2 - k2)**2
        L2 = (q2**2 - k2)**2 + r
        linear_hat = ((L1 * L2) + eps) * psi_hat
        mu = cp.fft.ifftn(linear_hat).real + psi**3
        return -mu

    @staticmethod
    def kernel_multimode(q, peaks, eps=-0.15, R=0.05):
        """
        Polynomial multi-mode kernel.
            1 - Chat(k) = prod_j [ (q_j^2 - k^2)^2 + R_j ] + eps      (R_1 = 0)
        Degenerate minima at every q_j. eps < 0 is the quench depth; R > 0
        penalises the higher modes relative to the first, which is what decides square vs triangular.
        """
        R = np.atleast_1d(R).astype(float)
        if R.size == 1:
            R = np.repeat(R, len(peaks))
        q2 = (q / peaks[0]) ** 2 
        L = 1.0
        for i, q0i in enumerate(peaks):
            L = L * (((q0i / peaks[0]) ** 2 - q2) ** 2 + (0.0 if i == 0 else R[i]))
        return 1.0 - (L + eps)
 
    @staticmethod
    def correlation(Cfunc, **params):
        """
        Wrap a direct correlation function C(k) for the `kernel=`.
        The free energy carries -(1/2) n (C * n), so C enters mu with a minus sign: L(k) = 1 - C(k). 
        ! This wrapper applies a negative sign due to the convention of chemical potential, so a kernel is always passed as the physical C(k).
        """
        return lambda q, q_vec: -Cfunc(q, **params)
 
    # linear/nonlinear split needed by the semi-implicit stepper. Returns Lhat(k) with mu_hat = Lhat * n_hat + FFT[nonlinear(n)]
    def _linear_symbol(self, **kw):
        """Fourier symbol of the linear part of mu, per model."""
        q2, q = self._spectral_grid()
        m = self.model[0]
        if m == 'xpfc':
            return 1.0 + 0.0 * q2
        if m in ('swift_hohenberg', 'pfc_hex', 'pfc_bcc'):
            q0 = kw['q0']; r = kw.get('r', -0.25) 
            return r + (1.0 - q2 / q0**2)**2
        if m == 'cahn_hilliard':
            a = kw.get('a', -1.0); gamma = kw.get('gamma', 1.0)
            return a + gamma * q2
        if m == 'pfc_square':
            q1 = kw['q1']; q2_ = kw.get('q2', np.sqrt(2) * q1)  
            return 1.0 - self.kernel_multimode(q, [q1, q2_], kw.get('eps', -0.15), kw.get('R', 0.05))
        raise ValueError(f"no semi-implicit split defined for '{m}'")
 
    def _nonlinear_mu(self, psi, **kw):
        """Real-space nonlinear part of mu, per model."""
        if self.model[0] == 'xpfc':
            return -kw.get('eta', 0.5) * psi**2 + kw.get('chi', 1.0/3.0) * psi**3 
        eta = kw.get('eta', 0.0)
        b = kw.get('chi', kw.get('b',1.0))
        if eta == 0.0 and b == 1.0:
            return psi**3
        else:
            return -eta * psi**2 + b * psi**3
 
    def semi_implicit_step(self, psi_hat, dt, noise_amp=0.0, additional_mufunc=None, additional_func=None,**kw):
        """
        One step of  dn/dt = -D lap(mu) + eta  (conserved).
        Linear stiff part implicit, nonlinearity explicit:
            n_hat^{t+1} = [ n_hat^t - dt*D*k^2*FFT(Nl) + noise ] / [ 1 + dt*D*k^2*Lhat(k) ]
        """
        k2, k = self._spectral_grid()
        #!`swift_hohenberg` and `ks_damped` are NON-conserved in PFC_eqn (rhs = D*mu, no laplacian), everything else is
        #! conserved (rhs = -D*lap(mu)). The mobility factor differs accordingly: k^2 for conserved, 1 for non-conserved.
        mob = 1.0 if self._is_explicit_model else k2
        if getattr(self, '_denom', None) is None:
            Lhat = self._linear_symbol(**kw)
            kernel = kw.get('kernel')
            if kernel is None and self.model[0] == 'xpfc':
                raise ValueError("model='xpfc' needs kernel=..., e.g. ""PhaseField.correlation(func, a=1, b=2, c= ..)")
            if kernel is not None:
                Lhat = Lhat + kernel(k, self._q_vec)
            self._denom = 1.0 + dt * self.D * mob * Lhat
        psi = irfftn(psi_hat, [self.N] * self.ndim)
        nl = self._nonlinear_mu(psi,**kw)
        if (additional_mufunc is not None):
            nl = nl - additional_mufunc[0](psi,*additional_mufunc[1:])
        rhs = psi_hat - dt * self.D * mob * rfftn(nl)
        if additional_func is not None:
            extra = additional_func[0](psi,*additional_func[1:])
            rhs = rhs + dt*rfftn(extra)
        if noise_amp > 0: 
            xi = cp.random.standard_normal(psi.shape, dtype=psi.dtype)
            pref = np.sqrt(2.0 * self.D * noise_amp / (dt * self.resolution ** self.ndim))
            rhs = rhs + dt * k * rfftn(pref * xi)
        out = rhs / self._denom 
        rev = (-cp.arange(self.N)) % self.N 
        for j in ((0, -1) if self.N % 2 == 0 else (0,)):
            P = out[..., j]
            Pm = P[rev] if self.ndim == 2 else P[rev][:, rev]
            out[..., j] = 0.5 * (P + cp.conj(Pm))
        return out

    @staticmethod
    def KS_damped_spectral(psi, kx, ky, nu, kappa, lam, alpha=0.0):
        """
        Computes the RHS of Damped/Undamped Kuramoto-Sivashinsky equation. NOTE : this is not a chemical potential model.
        """
        psi_hat = cp.fft.fftn(psi)

        k2 = kx**2 + ky**2

        # Linear operator
        L_hat = (-alpha + nu * k2 - kappa * k2**2) * psi_hat

        # Gradients (spectral)
        ux = cp.fft.ifftn(1j * kx * psi_hat).real
        uy = cp.fft.ifftn(1j * ky * psi_hat).real

        grad_sq = ux**2 + uy**2
        N_hat = cp.fft.fftn(0.5 * lam * grad_sq)

        rhs_hat = L_hat + N_hat
        return cp.fft.ifftn(rhs_hat).real

    def chemical_potential(self,psi: cp.ndarray,additional_mufunc,*args,**kwargs):
        """
        EFFECTIVE Chemical potential for the system. The term "effective" because not all models have a well-defined free energy functional. 
        Since the time-evolution occurs through free-energy minimization, the effective chemical potential acts as gradients for the optimization (\\mu = dF/d\\psi). 
        Currently, the available models are `cahn_hilliard`,`swift_hohenberg`,`KS_damped`,`pfc_hex`,`pfc_square` and `pfc_bcc`. 
        Perturbations to these models can be passed through custom `additional_mufunc` with its respective keyword arguments.

        Parameters
        ----------
        psi : cupy ndarray
            Phase field as a 2D/3D cupy array

        additional_mufunc : additional function, optional
            Additional perturbative python function to base chemical potential. Arguments and keyword arguments can be passed through args and kwargs. Default : None 

        """
        mu_functions = {
            'cahn_hilliard': self.mu_Cahn_Hilliard,
            'swift_hohenberg': self.mu_Swift_Hohenberg,
            'ks_damped': self.KS_damped_spectral,
            'pfc_hex': self.mu_Swift_Hohenberg,
            'pfc_bcc': self.mu_Swift_Hohenberg,
            'pfc_square': self.mu_PFC_square_spectral,
        }
        if self.model[0] not in mu_functions:
            raise ValueError(f"Unknown option '{self.model[0]}'. Valid options are: {list(mu_functions.keys())}")
        mu = mu_functions[self.model[0]](psi,*args,**kwargs)
        if additional_mufunc is not None:
            mu += additional_mufunc(psi, **kwargs)
        return mu

    def PFC_eqn(self,psi: cp.ndarray, noise_amp : float = 0, 
                noise_std : float = 1.0, additional_func=None, 
                additional_mufunc=None, *args, **kwargs):
        """
        Phase field term (RHS) that gets time evolved. Different chemical potentials yield different morphologies in time. 
        The generalized expression is given as d\\phi/dt = D * laplacian(\\mu) + laplacian(eta) where eta(r) is the Gaussian white noise field with zero mean.
        Perturbations to the chemical potential can be passed using `additional_mufunc` while perturbations to the general expression can be passed through `additional_func`.

        Parameters
        ----------

        psi : cupy ndarray
            Phase field as a 2D/3D cupy array
        
        noise_amp : float
            Amplitude of the noise term
        
        noise_std : float
            Standard deviation of the noise term

        additional_func : list
            List of additional perturbative function and its arguments. The list must be arranged as [function_name, argument1, argument2, ...]. Default : None

        additional_mufunc : python function
            Perturbative python function for the chemical potential. Arguments and keyword arguments can be passed through args and kwargs. Default : None 

        """
        mu = self.chemical_potential(psi=psi,additional_mufunc=additional_mufunc, *args,**kwargs)

        if self._is_explicit_model:
            rhs = self.D * mu
        else:
            rhs = -self.D * laplace(mu, mode="wrap")

        # substrate noise (divergence of random flux)
        if noise_amp > 0:
            eta = noise_amp * cp.random.normal(0,2*noise_std,psi.shape)  
            rhs += laplace(eta, mode="wrap")
        if additional_func is not None:
            rhs += additional_func[0](psi,*additional_func[1:])
        return rhs

    # Initialize random data on a 3D lattice with specified volume fraction
    def initialize_lattice(self):
        """
        Initialization of the field.
        """
        rng = np.random.default_rng(seed=self.seed)
        c = rng.choice([-1, 1], np.ones([self.N]*self.ndim).shape, p=[0.5 + (self.p / 2), 0.5 - (self.p / 2)])
        c_ = (c+1)/2
        print(f"Initial mean value: {cp.mean(c_):.4f}")
        return c

    def initialize_lattice_2(self, noise : float = 0.01):
        """
        Initialization of the field.
        """
        rng = np.random.default_rng(self.seed)
        psi_i = cp.asarray(self.p + rng.uniform(-noise, noise, [self.N]*self.ndim))
        #c = rng.choice([-1, 1], np.ones([self.N]*self.ndim).shape, p=[0.5 + (self.p / 2), 0.5 - (self.p / 2)])
        psi_ = (psi_i - np.min(psi_i))/(np.max(psi_i)-np.min(psi_i))
        print(f"Initial mean value: {cp.mean(psi_):.4f}")
        return psi_i

    def forward_euler(self, x, func, dt, additional_mufunc=None, additional_func=None,*args,**kwargs):
        """
        Forward time updates for the phase field.

        Parameters
        ----------

        x : cupy array

        func : python function
            Function whose output needs to evolve in time. Example: `self.PFC_eqn()`
        
        dt : float
            Time step for each time iteration. Keep this small for stability. 
            NOTE: Different chemical potentials require different dt as the stiffness of the PDE is different for each case.
        
        additional_func : list
            List of additional perturbative function to the `func` and its arguments. The list must be arranged as [function_name, argument1, argument2, ...]. Default : None

        additional_mufunc : python function
            Perturbative python function for the chemical potential. Arguments and keyword arguments can be passed through args and kwargs. Default : None 
        """
        increment = func(x,additional_func=additional_func,additional_mufunc=additional_mufunc,*args,**kwargs) * dt
        return x + increment
    

    # solver function with performance tracking
    def solve(self, additional_mufunc=None, additional_func=None,compute_hyperuniformity=False,target_dmean = None, *args,**kwargs): 
        """
        Time-evolution for the Phase field. Returns a `tostada.PhaseDistribution` object.
        """
        if (self.initial_state is None):
            psi_ = cp.asarray(self.initialize_lattice_2(noise=0.01))
        else:
            psi_ = cp.asarray(self.initial_state)
        t = 0
        
        # Ensure directories exist
        os.makedirs("Phasefield_gifs/tmp", exist_ok=True)
        os.makedirs("Phasefield_data", exist_ok=True)

        # Set up the plotting environment
        _, ax = plt.subplots()
        self.plot_lattice(asnumpy(psi_), ax, t, i=0)
        
        # Track performance
        start_time = time()
        last_time = start_time
        
        # For tracking phase evolution
        times = []
        mean_psi_hist = []
        Feature_size=[]
        Hyp = []
        # Use tqdm for progress tracking
        use_imex = (self.scheme == 'semi_implicit') 
        self._denom = None
        if use_imex:
            psi_hat = rfftn(psi_) 
        noise_amp = kwargs.get('noise_amp', 0.0)
        imex_kw = {k: v for k, v in kwargs.items() if k not in ('noise_amp', 'noise_std', 'filestr')}  
        for i in tqdm(range(1, self.num_iter + 1), desc="Solving Phase field equation"):
            # Time integration step
            #psi_new = self.forward_euler(c, self.CH_eqn, self.dt, *fargs)
            if use_imex:
                psi_hat = self.semi_implicit_step(psi_hat, self.dt, noise_amp=noise_amp, additional_mufunc=additional_mufunc, additional_func=additional_func,**imex_kw)
                psi_ = None
            else:
                psi_new = self.forward_euler(x=psi_,func=self.PFC_eqn,dt=self.dt,additional_func=additional_func,additional_mufunc=additional_mufunc,*args,**kwargs)
                psi_ = psi_new
            t = np.round(t + self.dt, 6)
            # Only plot and save on specified intervals
            if i % self.frame_iter == 0:
                if use_imex:
                    psi_ = irfftn(psi_hat, [self.N]*self.ndim) 
                current_time = time()
                elapsed = current_time - last_time
                last_time = current_time
                tqdm.write(f"Time for {self.frame_iter} iterations: {elapsed:.2f}s ({self.frame_iter/elapsed:.2f} it/s)")

                ax.clear()
                psi_host = asnumpy(psi_)
                lo, hi = psi_host.min(), psi_host.max()
                psi__host = (psi_host - lo) / (hi - lo)
                self.plot_lattice(psi_host, ax, t, i)
                solid_fraction = psi__host.mean()
                mean_psi_hist.append(solid_fraction)
                tqdm.write(f"t={t:.4f}: Solid: {solid_fraction:.3%}")
                X = PhaseDistribution(psi__host,resolution=self.resolution)  
                xq = X.ReciprocalSpace()[1]
                if i > 100 and compute_hyperuniformity: 
                    stats = X.Hyperuniformity_data(fwhm=False)
                    Dmean = X.Dmean_from_q()
                    #print ('FWHM={f}, Hyperuniformity={h}, Dmean={dm}'.format(f=stats[0],h=stats[1],dm=Dmean))
                    tqdm.write('Hyperuniformity={h}, Dmean={dm}'.format(h=stats,dm=Dmean))
                    if target_dmean is not None and Dmean > target_dmean: 
                        break
                    # Calculate and print structure size metric
                # Track evolution
                times.append(t)
                #fwhms.append(stats[0])
                if compute_hyperuniformity and i > 100: 
                    Hyp.append(stats)#[1])
                    Feature_size.append(Dmean)
                else:
                    times.pop()                            
            # Save intermediate results less frequently
            if i % (10 * self.frame_iter) == 0:
                #np.save(f'Phasefield_data/pf_{self.ndim}D_t={i}.npy', asnumpy(psi_))
                X.save(f"Phasefield_data/phasedistribution-{self.ndim}d-D={self.D:.3g}-p={self.p:.3g}_{self.model[0]}_t={i}")

        total_time = time() - start_time
        print(f"Total computation time: {total_time:.2f}s ({self.num_iter/total_time:.2f} it/s)")
        
        # Final evolution plot
        if use_imex:
            psi_ = irfftn(psi_hat, [self.N]*self.ndim)       # materialise the final field from its spectrum
        X_final = PhaseDistribution(asnumpy((psi_ - cp.min(psi_))/(cp.max(psi_)-cp.min(psi_))),resolution=self.resolution)
        self.final_state = X_final
        self.mean_psi_history = asnumpy(cp.asarray(mean_psi_hist))
        if (compute_hyperuniformity==True):
            self.feature_hist = np.asarray(Feature_size)
            self.hyperuniformity_hist = np.asarray(Hyp)
            self.plot_evolution(times,self.hyperuniformity_hist,self.feature_hist)
        filestr = kwargs.get('filestr', '')
        self.animate(filestr=filestr)
        
        return None
    
    # Plot the evolution of phases and structure size
    def plot_evolution(self, times, hyperuniformity_hist, structure_size_hist):
        """Plot the evolution of phase fractions and structure size"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot solid fraction
        ax1.plot(times, hyperuniformity_hist, 'b-')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Hyperuniformity H')
        ax1.set_title('Hyperuniformity history')
        ax1.set_yscale('log')
        ax1.grid(True)
        
        # Plot structure size metric
        ax2.plot(times, structure_size_hist, 'r-')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Structure Size ($2\\pi/k_0$)')
        ax2.set_title('Evolution of Structure Size')
        ax2.grid(True)
        plt.tight_layout()
        plt.savefig('Phasefield_data/evolution_plot.png')
        plt.close(fig)
    

    # Plot multiple views of the 3D data
    def plot_lattice(self, c, ax, t, i) -> None:
        # Plot middle slice in XY plane
        #mid_z = int(c.shape[1]/2)
        if (self.is_3D):
            im = ax.imshow(c[:,c.shape[1]//2,:], cmap='RdBu_r')#, vmin=-1, vmax=1)
        else:
            im = ax.imshow(c, cmap='RdBu_r')#, vmin=-1, vmax=1)
        
        # Add colorbar
        #plt.colorbar()#(im, ax=ax)
        
        #ax.set_title(f"XY Plane (z={mid_z})")
        ax.set_xticks([], [])
        ax.set_yticks([], [])
        ax.annotate(
            f"$t = {t:.3f}$",
            xy=(0.05, 0.95),
            xycoords="axes fraction",
            bbox={
                "color": "white",
                "alpha": 0.8,
                "boxstyle": "Round",
                "edgecolor": None,
            },
            ha="left",
            va="top",
            fontsize=14,
        )
        lo, hi = np.min(c), np.max(c)
        c_ = (c - lo)/(hi - lo)
        # Add solid fraction annotation
        solid_fraction = np.mean(c_)

        ax.annotate(
            f"Solid: {solid_fraction:.1%}",
            xy=(0.05, 0.85),
            xycoords="axes fraction",
            bbox={
                "color": "white",
                "alpha": 0.8,
                "boxstyle": "Round",
                "edgecolor": None,
            },
            ha="left",
            va="top",
            fontsize=14,
        )
        
        plt.savefig(f"Phasefield_gifs/tmp/{i:06d}.png", dpi=100)

    def animate(self,filestr: str = '') -> None:
        """
        Create animation from the images produced from self.solve().
        """
        path_in: str = "Phasefield_gifs/tmp/*.png"
        path_out: str = f"Phasefield_gifs/phase_evolution-{self.ndim}d-D={self.D:.3g}-p={self.p:.3g}_{self.model[0]}{filestr}.gif"
        imgs: list[Image.Image] = []

        # grab all snapshots
        for f in sorted(glob.glob(path_in)):
            img: Image.Image = Image.open(f)
            imgs.append(img.copy())
            img.close()

        # convert snapshots to GIF
        if imgs:
            imgs[0].save(
                fp=path_out,
                format="GIF",
                append_images=imgs[1:],
                save_all=True,
                optimize=True,
                duration=100,  # Longer duration for better viewing of complex structures
                loop=0,
            )
            print(f"Animation saved to {path_out}")

        # delete snapshots
        if os.path.exists("Phasefield_gifs/tmp"):
            shutil.rmtree("Phasefield_gifs/tmp/")