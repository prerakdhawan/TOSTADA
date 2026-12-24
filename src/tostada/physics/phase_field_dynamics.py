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
    Time evolve a :class:`~tostada.PhaseDistribution.PhaseDistribution` in 2D/3D with GPU acceleration (CuPy) using phase field theory.
    The phase evolution occurs with thermodynamic, symmetry
    and other considerations imposed via an appropriate free energy for a given morphology.
    The :class:`~tostada.PhaseDistribution.PhaseDistribution` modeled here can be interpreted as a spatially inhomogeneous field that,
    when optimized via a free-energy minimization protocol, exhibits several spatially localized maxima,
    each of which can be identified as the average location of atoms/particles.
    Such a phase evolution has been widely used to study grain boundary dynamics, crystal nucleation, crystal growth, glass formation,
    crack propagation, etc.

    Parameters
    ----------
    model : str
        The basic free energy term that needs to be minimized. Since the phase evolution hinges on free-energy minimization,
        perturbative terms can be added so long as the gradients w.r.t. phase distribution (or the chemical potential) are analytic.
        Current available options are:

        - ``'cahn_hilliard'``: phase separation, see :meth:`mu_Cahn_Hilliard`.
        - ``'swift_hohenberg'``: stripes or dots, not mass-conserving, see :meth:`mu_Swift_Hohenberg`.
        - ``'pfc_hex'``, ``'pfc_bcc'``: phase-field crystal, mass-conserving, see :meth:`mu_Swift_Hohenberg`.
        - ``'pfc_square'``: two-mode PFC for square lattices (``'euler'`` only in 2D), see :meth:`mu_PFC_square_spectral`.
        - ``'ks_damped'``: damped Kuramoto-Sivashinsky, only ``'euler'`` and 2D, see :meth:`KS_damped_spectral`.
        - ``'xpfc'``: PFC with a custom correlation function, only ``'semi_implicit'``, see :meth:`correlation`.

    N : int, default: 64
        Number of pixels in each dimension.

    p : float, default: 0.14
        Mean value of the initial field created by :meth:`initialize_lattice_2`.
        For :meth:`initialize_lattice`, it controls the volume fraction, where solid fraction = :math:`0.5 - p/2`.

    D : float, default: 1.0
        Mobility or diffusion coefficient. A larger value implies faster simulation. For convergence, reduce ``dt`` appropriately.

    num_iter : int, default: 5000
        Number of time-stepping iterations.

    dt : float, default: 0.001
        Time step size. For ``scheme='euler'``, keep this small for stability, ``'semi_implicit'`` allows larger values.
        Note that different chemical potentials require different ``dt``, as the stiffness of the PDE is different for each case.

    frame_iter : int, default: 50
        Interval for evaluating spectral density and plotting frames, the state is saved every ``10 * frame_iter`` iterations.
        For 3D, keep this large as these are expensive evaluations and are only needed in few time steps.

    is_3D : bool, default: False
        Is the phase distribution in 3D or 2D.

    resolution : float, default: 0.01
        Resolution of each pixel in µm.
        Enters the dynamics only when ``scheme = 'semi_implicit'``, see ``scheme``.

    seed : int, optional
        Seed for :meth:`initialize_lattice` and :meth:`initialize_lattice_2`. If ``None``, defaults to ``12``.

    initial_state : ~numpy.ndarray, optional
        Initialized state of shape ``(N, N)`` or ``(N, N, N)``. If ``None``, :meth:`initialize_lattice_2` creates a random one.

    scheme : str, default: 'euler'
        Time integrator.
        ``'semi_implicit'`` is spectral: wave vectors are built from ``resolution``.
        ``gamma``, ``q0`` and ``D`` are in physical units (per µm), and the stiff linear term is treated implicitly,
        allowing a ~100x larger ``dt``.
        ``'euler'`` is the legacy explicit path. Its Laplacian is the 5-point stencil with unit grid spacing,
        so ``resolution`` does NOT enter the dynamics and every length-carrying parameter is in PIXELS:
        ``gamma/resolution**2`` and ``D/resolution**2`` reproduce a physical run,
        and the interface width is ``sqrt(gamma)`` pixels, not µm.
        For the Swift-Hohenberg/PFC family ``q0`` is in rad/pixel and the quench depth enters as ``r/q0**4``,
        so the two schemes agree only at ``q0 = 1``.
        Use ``'semi_implicit'`` for quantitative work in physical units.

    Attributes
    ----------
    ndim : int
        Dimensionality of the phase field, 2 or 3.

    final_state : ~tostada.PhaseDistribution.PhaseDistribution
        Evolved phase field, normalized to ``[0, 1]``. Set by :meth:`solve`.

    mean_psi_history : ~numpy.ndarray
        Array of shape ``(n,)``. Mean value of the normalized field (solid fraction) at every ``frame_iter`` iterations.
        Set by :meth:`solve`.

    hyperuniformity_hist : ~numpy.ndarray
        Array of shape ``(n,)``. Hyperuniformity index ``H`` over time. Only set if ``compute_hyperuniformity`` is ``True``.

    feature_hist : ~numpy.ndarray
        Array of shape ``(n,)``. Mean feature size ``Dmean`` over time. Only set if ``compute_hyperuniformity`` is ``True``.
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
        r"""
        Chemical potential for solving the Cahn-Hilliard (CH) equation :math:`\frac{\partial \psi}{\partial t} = D \nabla^2 \mu`,
        given by

        .. math::

            \mu = b \psi^3 + a \psi - \frac{1}{4} - \gamma \nabla^2 \psi

        With an unstable random distribution of concentration field :math:`\psi(\mathbf{r})` for a particular volume fraction
        as an initial guess, the system evolves in a manner that minimizes the surface energy.
        Depending on the initial conditions and the volume fraction,
        different two-phase distributions like nucleation and spinodal decomposition can be obtained.

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` for 2D or ``(N, N, N)`` for 3D representing the phase field.

        gamma : float
            Controls the spatial width of the transition regions between different phases.
            In ``pixels**2``: this route uses a unit-spacing Laplacian. See ``scheme``.

        a : float, default: -1.0
            Parameter controlling the quadratic term in the double-well potential of the local free energy.

        b : float, default: 1.0
            Parameter controlling the 4th order term in the double-well potential of the local free energy.

        Returns
        -------
        cupy.ndarray
            Negative chemical potential :math:`-\mu`, same shape as ``psi``.
        """
        lap_c = laplace(input=psi, mode="wrap")
        mu = b * (psi**3) + a*psi - (1/4)-(gamma * lap_c)
        return -mu
    
    @staticmethod
    def mu_Swift_Hohenberg(psi: cp.ndarray,r: float, q0 : float = 1): 
        r"""
        Chemical potential for solving the Swift-Hohenberg (SH) equation :math:`\frac{\partial \psi}{\partial t} = -D \mu`, given by

        .. math::

            \mu = r \psi + (q_0^2 + \nabla^2)^2 \psi + \psi^3

        When free energy is chosen for Swift-Hohenberg, the field is evolved using this :math:`\mu`.
        Since the free energy for Swift-Hohenberg and for a phase-field crystal (PFC) are identical,
        the chemical potential for both cases is the same.
        The only difference is that PFC is mass-conserving (mean value of ``psi`` remains unchanged over time),
        and so the Laplacian of :math:`\mu` is time evolved: :math:`\frac{\partial \psi}{\partial t} = D \nabla^2 \mu`.

        ``'pfc_hex'`` and ``'pfc_bcc'`` both use this potential and are identical.
        The crystal structure results from the dimension ``self.is_3D``, :math:`r` and the mean value ``self.p`` of the field.

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` for 2D or ``(N, N, N)`` for 3D representing the phase field.

        r : float
            Effective temperature control parameter. Acts similar to an :math:`E/kT` term. Controls order vs disorder.

        q0 : float, default: 1.0
            Characteristic wave number. Controls the characteristic length scale of the domain
            (:math:`q_0 = 2\pi / D_\mathrm{mean}`, with :math:`D_\mathrm{mean}` in pixels).

        Returns
        -------
        cupy.ndarray
            Negative chemical potential :math:`-\mu`, same shape as ``psi``.
        """
        lap_c = laplace(psi, mode="wrap")
        lap2_c = laplace(lap_c, mode="wrap")
        mu = psi * (q0**4+r) + 2*q0**2*lap_c + lap2_c + psi**3
        return -mu
    
    @staticmethod
    def mu_PFC_square(psi: cp.ndarray,r: float): 
        """
        Todo : Failed in testing. Recheck the expressions.
        Current expressions only evaluated for q0=1.
        """
        lap_c = laplace(psi, mode="wrap")
        lap2_c = laplace(lap_c, mode="wrap") #k4 term
        lap4_c = laplace(lap2_c, mode="wrap")# k8 term
        mu = psi *(4+r) + 13*lap2_c + 7*lap4_c + 12*lap_c + psi**3
        return -mu
    
    @staticmethod
    def mu_PFC_square_spectral(psi, kx, ky, eps, r, q1=1.0, q2=cp.sqrt(2) ):
        r"""
        Semi-spectral chemical potential for the two-mode PFC equation, which forms square lattices.
        The field evolves with :math:`\frac{\partial \psi}{\partial t} = D \nabla^2 \mu`, where :math:`\mu` is given by

        .. math::

            \mu = \mathcal{F}^{-1} \left[ \left( (q_1^2 - q^2)^2 ((q_2^2 - q^2)^2 + r) + \epsilon \right) \hat{\psi} \right] + \psi^3

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` representing the phase field (2D only).

        kx : cupy.ndarray
            Wave numbers in x-direction, same shape as ``psi``, in FFT order (``2 * pi * fftfreq(N, d)``).

        ky : cupy.ndarray
            Wave numbers in y-direction, same shape as ``psi``, in FFT order.

        eps : float
            Quench depth, acts as effective temperature. Negative values lead to pattern formation.

        r : float
            Penalty for the second wave number ``q2``. For ``0``, both wave numbers are favored equally.

        q1 : float, default: 1.0
            First preferred wave number, in the same units as ``kx`` and ``ky``.

        q2 : float, default: ``np.sqrt(2)``
            Second preferred wave number. Use :math:`\sqrt{2} q_1` for a square lattice, the default does not adapt to ``q1``.

        Returns
        -------
        cupy.ndarray
            Negative chemical potential :math:`-\mu`, same shape as ``psi``.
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
        r"""
        Polynomial multi-mode kernel in Fourier space. Its maxima define the preferred wave numbers of the pattern.

        .. math::

            1 - \hat{C}(q) = \prod_j \left[ (q_j'^2 - q'^2)^2 + R_j \right] + \epsilon,
            \qquad q' = \frac{q}{q_0}, \quad q_j' = \frac{q_j}{q_0}, \quad R_0 = 0

        For :math:`R = 0`, :math:`1 - \hat{C}` has degenerate minima at every :math:`q_j`. :math:`\epsilon < 0` is the quench depth.
        :math:`R > 0` penalizes the higher modes relative to the first, which influences whether squares or triangles form.

        Parameters
        ----------
        q : float or ~numpy.ndarray
            Wave number(s) :math:`q = |\mathbf{q}|` at which to evaluate the kernel.

        peaks : list of float
            Preferred wave numbers :math:`q_j`. The first one is the reference, every other is relative to it.

        eps : float, default: -0.15
            Quench depth (effective temperature). For a pattern-forming system, ``eps`` has to be negative.

        R : float or list of float, default: 0.05
            Penalty for the higher modes relative to the first. A scalar acts on every higher peak, while a list acts individually
            on each peak and has to be of the same length as ``peaks``. The entry for the first peak is ignored.

        Returns
        -------
        float or ~numpy.ndarray
            Kernel :math:`\hat{C}(q)`, same shape as ``q``.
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
        r"""
        Wrap a direct correlation function :math:`C(q)` for the ``kernel=`` argument of :meth:`solve`.

        The free energy carries :math:`-\frac{1}{2} \psi (C * \psi)`, so :math:`C` enters :math:`\mu` with a minus sign:

        .. math::

            L(q) = 1 - C(q)

        This holds for ``model='xpfc'``, for other models :math:`-C(q)` is added to their linear part.
        The kernel is only used with ``scheme='semi_implicit'``.

        This wrapper applies a negative sign due to the convention of chemical potential,
        so a kernel is always passed as the physical :math:`C(q)`.

        Parameters
        ----------
        Cfunc : callable
            Direct correlation function, called as ``Cfunc(q, **params)``, where ``q`` holds the wave numbers :math:`|\mathbf{q}|`.

        **params
            Keyword arguments passed on to ``Cfunc``.

        Returns
        -------
        callable
            Function ``kernel(q)`` that returns ``-Cfunc(q, **params)``.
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
        r"""
        One step of :math:`\partial_t \psi = D \nabla^2 \mu + \eta` (conserved).
        Linear stiff part implicit, nonlinearity explicit:

        .. math::

            \hat{\psi}^{t+1} = \frac{\hat{\psi}^t - \Delta t D q^2 \mathcal{F}[\mathcal{N}(\psi^t)] + \mathrm{noise}}{1 + \Delta t D q^2 \hat{L}(q)}

        where :math:`\hat{L}` is the linear and :math:`\mathcal{N}` the nonlinear part of :math:`\mu`.
        For ``'swift_hohenberg'``, which is not conserved, :math:`q^2` is replaced by :math:`1`.

        Parameters
        ----------
        psi_hat : cupy.ndarray
            Real FFT of the phase field, of shape ``(N, N//2+1)`` in 2D or ``(N, N, N//2+1)`` in 3D.

        dt : float
            Time step for each time iteration. Larger values than with :meth:`forward_euler` are stable,
            but too large values still diverge.
            Note that different chemical potentials require different ``dt``, as the stiffness of the PDE is different for each case.

        noise_amp : float, default: 0.0
            Amplitude of the noise term. No noise is added for ``0``.

        additional_mufunc : list, default: None
            Perturbation arranged as ``[function, argument1, argument2, ...]``. Its output is subtracted from :math:`\mathcal{N}`.

        additional_func : list, default: None
            Perturbation to the general expression, arranged like ``additional_mufunc``. Its output is added to the time derivative.

        **kw
            Parameters of the chosen model:

            - ``'cahn_hilliard'``: ``gamma`` (default ``1.0``), ``a`` (default ``-1.0``), ``b`` (default ``1.0``).
            - ``'swift_hohenberg'``, ``'pfc_hex'``, ``'pfc_bcc'``: ``q0``, ``r`` (default ``-0.25``).
            - ``'pfc_square'``: ``q1``, ``q2`` (default ``sqrt(2) * q1``), ``eps`` (default ``-0.15``), ``R`` (default ``0.05``).
            - ``'xpfc'``: ``kernel`` (see :meth:`correlation`), ``eta`` (default ``0.5``), ``chi`` (default ``1/3``).

            The other models also accept ``kernel``, which is added to :math:`\hat{L}`, as well as ``eta`` (default ``0.0``)
            and ``chi`` (default ``1.0``), with :math:`\mathcal{N}(\psi) = -\eta \psi^2 + \chi \psi^3`.

        Returns
        -------
        cupy.ndarray
            Real FFT of the phase field after one time step, same shape as ``psi_hat``.

        Raises
        ------
        ValueError
            If there is no semi-implicit split for ``model`` (e.g. ``'ks_damped'``), or if ``'xpfc'`` is used without ``kernel``.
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
        r"""
        Computes the right-hand side of the damped Kuramoto-Sivashinsky equation.

        .. math::

            \partial_t \psi = -\alpha \psi - \nu \nabla^2 \psi - \kappa \nabla^4 \psi + \frac{\lambda}{2} |\nabla \psi|^2

        Note that this is not a chemical potential model.

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` representing the phase field (2D only).

        kx : cupy.ndarray
            Wave numbers in x-direction, same shape as ``psi``, in FFT order (``2 * pi * fftfreq(N, d)``).

        ky : cupy.ndarray
            Wave numbers in y-direction, same shape as ``psi``, in FFT order.

        nu : float
            Coefficient for the Laplacian term.

        kappa : float
            Coefficient for the biharmonic term.

        lam : float
            Coefficient for the nonlinear gradient term.

        alpha : float, default: 0.0
            Damping coefficient.

        Returns
        -------
        cupy.ndarray
            Right-hand side of the damped Kuramoto-Sivashinsky equation in real space.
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
        r"""
        Effective chemical potential for the system.
        The term "effective" is used because not all models have a well-defined free energy functional (:meth:`KS_damped_spectral`).
        Since the time-evolution occurs through free-energy minimization,
        the effective chemical potential acts as gradients for the optimization (:math:`\mu = -dF/d\psi`).
        Currently, the available models are ``'cahn_hilliard'``, ``'swift_hohenberg'``, ``'ks_damped'``, ``'pfc_hex'``, ``'pfc_square'``
        and ``'pfc_bcc'``. Perturbations to these models can be passed through a custom ``additional_mufunc``.

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D representing the phase field.

        additional_mufunc : callable or None
            Perturbation to the base chemical potential, called as ``additional_mufunc(psi, **kwargs)``.
            Its result is added to the output.

        *args
            Parameters of the model in the order listed below. Only for direct calls, :meth:`solve` needs keyword arguments.

        **kwargs
            Parameters of the chosen model, also passed to ``additional_mufunc``:

            - ``'cahn_hilliard'``: ``gamma``, ``a`` (default ``-1.0``), ``b`` (default ``1.0``), see :meth:`mu_Cahn_Hilliard`.
            - ``'swift_hohenberg'``, ``'pfc_hex'``, ``'pfc_bcc'``: ``r``, ``q0`` (default ``1``), see :meth:`mu_Swift_Hohenberg`.
            - ``'pfc_square'``: ``kx``, ``ky``, ``eps``, ``r``, ``q1`` (default ``1.0``), ``q2`` (default ``sqrt(2)``), see :meth:`mu_PFC_square_spectral`.
            - ``'ks_damped'``: ``kx``, ``ky``, ``nu``, ``kappa``, ``lam``, ``alpha`` (default ``0.0``), see :meth:`KS_damped_spectral`.

        Returns
        -------
        cupy.ndarray
            Effective chemical potential, same shape as ``psi``. For ``'ks_damped'``,
            this is :math:`\partial_t \psi` without the factor ``D``.

        Raises
        ------
        ValueError
            If ``model`` is none of the available models.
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
        r"""
        Phase field term (RHS) that gets time evolved. Different chemical potentials yield different morphologies in time.
        The generalized expression for the conserved models is given as

        .. math::

            \partial_t \psi = D \nabla^2 \mu + \nabla^2 \eta

        where :math:`\eta(\mathbf{r})` is the Gaussian white noise field with zero mean.
        For ``'swift_hohenberg'``, which is not conserved, :math:`D \nabla^2 \mu` is replaced by :math:`-D \mu`,
        and for ``'ks_damped'`` by ``D`` times the output of :meth:`KS_damped_spectral`.
        Perturbations to the chemical potential can be passed using ``additional_mufunc``,
        while perturbations to the general expression can be passed through ``additional_func``.

        Parameters
        ----------
        psi : cupy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D representing the phase field.

        noise_amp : float, default: 0
            Amplitude of the noise term. No noise is added for ``0``.

        noise_std : float, default: 1.0
            The noise is drawn with standard deviation ``2 * noise_std`` and then multiplied by ``noise_amp``.

        additional_func : list, default: None
            Perturbation arranged as ``[function, argument1, argument2, ...]``. ``function(psi, argument1, ...)`` is added to the RHS.

        additional_mufunc : callable, default: None
            Perturbation to the chemical potential, called as ``additional_mufunc(psi, **kwargs)``, see :meth:`chemical_potential`.

        **kwargs
            Parameters of the chosen model, passed on to :meth:`chemical_potential`, see its documentation for details
            and valid arguments.

        Returns
        -------
        cupy.ndarray
            Time derivative :math:`\partial_t \psi`, same shape as ``psi``.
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
        r"""
        Initialization of the field with a random binary lattice of ``-1`` and ``1``.
        Each pixel is ``1`` with probability :math:`0.5 - p/2`, and ``-1`` with probability :math:`0.5 + p/2`,
        where :math:`p` is ``self.p``. The random generator is seeded with ``self.seed``.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D with values ``-1`` and ``1``.
        """
        rng = np.random.default_rng(seed=self.seed)
        c = rng.choice([-1, 1], np.ones([self.N]*self.ndim).shape, p=[0.5 + (self.p / 2), 0.5 - (self.p / 2)])
        c_ = (c+1)/2
        print(f"Initial mean value: {cp.mean(c_):.4f}")
        return c

    def initialize_lattice_2(self, noise : float = 0.01):
        r"""
        Initialization of the field with uniform noise around ``self.p``.
        Used by :meth:`solve` if ``self.initial_state`` is ``None``. The random generator is seeded with ``self.seed``.

        Parameters
        ----------
        noise : float, default: 0.01
            Amplitude of the noise, drawn uniformly from ``[-noise, noise]``.

        Returns
        -------
        cupy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D with mean value close to ``self.p``.
        """
        rng = np.random.default_rng(self.seed)
        psi_i = cp.asarray(self.p + rng.uniform(-noise, noise, [self.N]*self.ndim))
        #c = rng.choice([-1, 1], np.ones([self.N]*self.ndim).shape, p=[0.5 + (self.p / 2), 0.5 - (self.p / 2)])
        psi_ = (psi_i - np.min(psi_i))/(np.max(psi_i)-np.min(psi_i))
        print(f"Initial mean value: {cp.mean(psi_):.4f}")
        return psi_i

    def forward_euler(self, x, func, dt, additional_mufunc=None, additional_func=None,*args,**kwargs):
        r"""
        Forward time updates for the phase field.

        .. math::

            x^{t+1} = x^t + \Delta t \, \mathrm{func}(x^t)

        Parameters
        ----------
        x : cupy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D representing the phase field.

        func : callable
            Function whose output needs to evolve in time. Example: :meth:`PFC_eqn`.

        dt : float
            Time step for each time iteration. Keep this small for stability.
            Note that different chemical potentials require different ``dt``, as the stiffness of the PDE is different for each case.

        additional_mufunc : callable, default: None
            Perturbation to the chemical potential, passed on to ``func``.

        additional_func : list, default: None
            Perturbation arranged as ``[function, argument1, argument2, ...]``, passed on to ``func``.

        *args, **kwargs
            Passed on to ``func``, e.g. the model parameters for :meth:`PFC_eqn`.

        Returns
        -------
        cupy.ndarray
            Phase field after one time step, same shape as ``x``.
        """
        increment = func(x,additional_func=additional_func,additional_mufunc=additional_mufunc,*args,**kwargs) * dt
        return x + increment
    

    # solver function with performance tracking
    def solve(self, additional_mufunc=None, additional_func=None,compute_hyperuniformity=False,target_dmean = None, *args,**kwargs): 
        r"""
        Time-evolution of ``self.initial_state``
        or the lattice initialized by :meth:`initialize_lattice_2` (if ``self.initial_state`` is ``None``).
        The evolved :class:`~tostada.PhaseDistribution.PhaseDistribution` object is stored in ``self.final_state``.

        Creates a directory ``Phasefield_gifs`` for the GIF and ``Phasefield_data`` for storing the simulation data.

        Then it will run ``self.num_iter`` iterations to evolve the phase field in time, using either
        the semi-implicit scheme (see :meth:`semi_implicit_step`) or the forward Euler scheme (see :meth:`forward_euler`),
        depending on ``self.scheme``.

        Every ``self.frame_iter`` iterations, the current state of the phase field is plotted,
        and every ``10 * self.frame_iter`` iterations it is saved.

        Parameters
        ----------
        additional_mufunc : callable or list, default: None
            Perturbation to the chemical potential. A function for ``'euler'``,
            a list ``[function, argument1, ...]`` for ``'semi_implicit'``.

        additional_func : list, default: None
            Perturbation arranged as ``[function, argument1, argument2, ...]``, passed on to the time-stepping function.

        compute_hyperuniformity : bool, default: False
            If ``True``, tracks :meth:`~tostada.PhaseDistribution.PhaseDistribution.Hyperuniformity_data` and
            ``Dmean`` (:meth:`~tostada.PhaseDistribution.PhaseDistribution.Dmean_from_q`) after 100 iterations.

        target_dmean : float, default: None
            The solver terminates if ``Dmean > target_dmean``. Only used if ``compute_hyperuniformity`` is ``True``.

        **kwargs
            Model parameters. Names and defaults depend on ``self.scheme``.

            For ``'euler'`` (see :meth:`chemical_potential`):

            - ``'cahn_hilliard'``: ``gamma``, ``a`` (default ``-1.0``), ``b`` (default ``1.0``), see :meth:`mu_Cahn_Hilliard`.
            - ``'swift_hohenberg'``, ``'pfc_hex'``, ``'pfc_bcc'``: ``r``, ``q0`` (default ``1``), see :meth:`mu_Swift_Hohenberg`.
            - ``'pfc_square'``: ``kx``, ``ky``, ``eps``, ``r``, ``q1`` (default ``1.0``), ``q2`` (default ``sqrt(2)``), see :meth:`mu_PFC_square_spectral`.
            - ``'ks_damped'``: ``kx``, ``ky``, ``nu``, ``kappa``, ``lam``, ``alpha`` (default ``0.0``), see :meth:`KS_damped_spectral`.

            For ``'semi_implicit'`` (see :meth:`semi_implicit_step`):

            - ``'cahn_hilliard'``: ``gamma`` (default ``1.0``), ``a`` (default ``-1.0``), ``b`` (default ``1.0``).
            - ``'swift_hohenberg'``, ``'pfc_hex'``, ``'pfc_bcc'``: ``q0``, ``r`` (default ``-0.25``).
            - ``'pfc_square'``: ``q1``, ``q2`` (default ``sqrt(2) * q1``), ``eps`` (default ``-0.15``), ``R`` (default ``0.05``), see :meth:`kernel_multimode`.
            - ``'xpfc'``: ``kernel`` (see :meth:`correlation`), ``eta`` (default ``0.5``), ``chi`` (default ``1/3``).

            Additionally:

            - ``noise_amp`` (default ``0``): amplitude of the noise term, its scaling differs between the schemes.
            - ``noise_std`` (default ``1.0``): only for ``'euler'``, see :meth:`PFC_eqn`.
            - ``filestr``: suffix for the GIF name, only for ``'semi_implicit'``, see :meth:`animate`.

        Returns
        -------
        None
            The results are stored in ``self.final_state`` (normalized to ``[0, 1]``) and ``self.mean_psi_history``.
            With ``compute_hyperuniformity``, also in ``self.feature_hist`` and ``self.hyperuniformity_hist``.

        Examples
        --------
        >>> pf = PhaseField(model="cahn_hilliard", N=128, p=0.0, resolution=1.0, scheme="semi_implicit", dt=0.5, num_iter=200)
        >>> pf.solve(gamma=1.0)
        >>> distribution = pf.final_state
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
        """
        Plot the evolution of hyperuniformity and structure size and save it as ``Phasefield_data/evolution_plot.png``.
        Only called by :meth:`solve` if ``compute_hyperuniformity`` is ``True``.

        Parameters
        ----------
        times : list of float
            Simulation times of the recorded values.

        hyperuniformity_hist : ~numpy.ndarray
            Array of shape ``(n,)``. Hyperuniformity index ``H`` at each time in ``times``.

        structure_size_hist : ~numpy.ndarray
            Array of shape ``(n,)``. Mean feature size ``Dmean`` at each time in ``times``.
        """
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
        """
        Draws the current phase field and saves it to ``Phasefield_gifs/tmp/``, which :meth:`solve` creates.

        Parameters
        ----------
        c : ~numpy.ndarray
            Array of shape ``(N, N)`` in 2D or ``(N, N, N)`` in 3D representing the phase field. In 3D, only the middle slice is plotted.

        ax : matplotlib.axes.Axes
            Axes to plot on.

        t : float
            Current simulation time, shown in the plot.

        i : int
            Current iteration, used as file name of the frame.
        """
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
        In :meth:`solve`, the current phase field is saved as a PNG with :meth:`plot_lattice` at the start
        and every ``self.frame_iter`` iterations.
        This will create a GIF from the PNG images saved in ``Phasefield_gifs/tmp/``, and then delete this directory.

        Parameters
        ----------
        filestr : str, default: ''
            Additional string to append to the output GIF filename.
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