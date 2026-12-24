import numpy as np
from scipy.stats import binned_statistic,gaussian_kde,norm
from skimage.morphology import ball,disk,dilation,binary_erosion
from skimage import measure, draw
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,zoom
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import scipy.special as sps
from scipy.signal import find_peaks, medfilt
from scipy.ndimage import label
import warnings

from tostada import PointDistribution

def angular_average(data,dkx):
    """
    1D angular average of any object in real or reciprocal space. Can be used for phase, point and texture distributions.
    Should be of the form ``data[0],data[1],.., = mapping quantities`` (real space or reciprocal space)
    and ``data[-1]=quantity`` to be averaged.

    Parameters
    ----------
    data : ~numpy.ndarray
        Array of shape ``(3, n_1, n_2)`` in 2D or ``(4, n_1, n_2, n_3)`` in 3D. Averaging dataset.

    dkx : float
        Resolution for averaging.

    Returns
    -------
    data_avg : ~numpy.ndarray
        Array of shape ``(n_bins, 2)``. Averaged quantity where ``data_avg[:,0]`` is the mappable
        and ``data_avg[:,1]`` is the angular-averaged quantity.
    """
    nkx=data[0].shape[0] 
    Q = np.linalg.norm(data[:data[-1].ndim],axis=0).flatten() #NxNxN if image is 3D else NxN
    #k1d=np.sqrt(np.square(X0)+np.square(Y0)).flatten()
    S1d=data[-1].flatten()#S0.flatten()
    data_avg=np.zeros((len(Q),2))
    data_avg[:,0]=Q
    data_avg[:,1]=S1d
    k1dbins=np.arange(dkx,(nkx+0.5)*dkx,dkx) #1D bins
    S_ks,S_kk,binindex=binned_statistic(data_avg[:,0],data_avg[:,1],statistic="mean",bins=k1dbins)
    S_kk,S_kktmp,binindextmp=binned_statistic(data_avg[:,0],data_avg[:,0],statistic="mean",bins=k1dbins)
    data_avg=np.zeros((len(k1dbins)-2,2))
    data_avg[:,0]=S_kk[:-1]
    data_avg[:,1]=S_ks[:-1]
    return data_avg
    
def fwhm_and_H(array, hud_class=False, pad=1, roi=20, q_ind_max=None, fwhm=True,
               smooth=False, smooth_window=5, peak_factor=0.5, fit_param=False,
               q_fit_max=None, q_fit_frac=0.45, peak_prominence=0.10, median_window=5):
    r"""
    Full-width at half-maximum (FWHM) :math:`\Delta q` and hyperuniformity index H of a 1D spectral density or structure factor.
    Intended for hyperuniform disordered (HuD) processes. The input is the radially averaged reciprocal-space data,
    typically produced by :func:`~tostada.Statistics.angular_average`.

    The small-``q`` data are fitted to :math:`\tilde{S}(q) = S_0 + A q^\alpha` (analogously :math:`\tilde{\chi}_V`),
    and the hyperuniformity index is the dimensionless ratio :math:`H = S_0 / \tilde{S}(q_\mathrm{peak})`,
    where :math:`S_0` is the fitted residual level at zero wave vector
    and :math:`\tilde{S}(q_\mathrm{peak})` is the height of the first dominant structural peak.
    Smaller H means long-wavelength density fluctuations are more strongly suppressed.

    Because :math:`\tilde{S}` is a power spectrum, :math:`\tilde{S}(0)` cannot be negative.
    The fit leaves :math:`S_0` free in sign so that it converges to a well-defined optimum,
    and the physical constraint is then applied to the result: if the fit returns :math:`S_0 \leq 0`,
    the sample's :math:`\tilde{S}(0)` lies below what this measurement can resolve and H is reported as exactly 0.

    The exponent :math:`\alpha` of the same fit classifies the hyperuniformity: greater than 1 is class I, equal to 1 class II, between 0
    and 1 class III. Because :math:`H` and :math:`\alpha` come from a single fit they are always mutually consistent.
    Anti-hyperuniform samples (:math:`\alpha` below 0) cannot be identified by this model,
    since :math:`q^\alpha` becomes degenerate with :math:`S_0` as :math:`\alpha` approaches 0.

    By default the small-``q`` fit window is chosen automatically as ``q < q_fit_frac * q_peak``, so it scales with the structure itself
    and is independent of the FFT grid.
    This is what keeps H and :math:`\alpha` reliable without per-dataset tuning: the window always covers
    the small-``q`` regime and always stops before the data start climbing toward the peak.

    The FWHM :math:`\Delta q` is the width of the first dominant peak at half its height
    and measures how ordered the structure is: a narrower peak means longer-ranged positional correlations. It carries units of ``q``,
    so when comparing structures with different characteristic length scales,
    use the dimensionless ratio :math:`\Delta q / q_\mathrm{peak}`.

    Parameters
    ----------
    array : ~numpy.ndarray
        Spectral density or structure factor of shape ``(N, 2)``.
        Column 0 is ``q``, column 1 is :math:`\tilde{\chi}_V(q)` or :math:`\tilde{S}(q)`.

    hud_class : bool, default: False
        If ``True``, additionally return ``A`` and ``alpha`` from the small-``q``
        fit alongside H. No extra fitting is performed.

    pad : int, default: 1
        Number of leading q bins to skip, i.e. the points closest to ``q = 0``, where the angular average is least reliable.
        Forced to at least ``1``, since ``q = 0`` cannot enter a power-law fit.

    roi : int, default: 20
        Half-width, in samples, of the window around the peak searched for the half-maximum crossings.

    q_ind_max : int, default: None
        Index of the small-``q`` fit window, so the fit uses ``array[pad:q_ind_max]``. Overrides ``q_fit_frac``.
        An index window is tied to the FFT grid, so the same sample at a different image size gives a different window; prefer the
        default automatic window or ``q_fit_max``.

    fwhm : bool, default: True
        If ``True``, prepend the FWHM to the returned array.

    smooth : bool, default: False
        Apply a moving-average filter to the small-``q`` data before fitting. Affects the fit only, not the peak search or the FWHM.

    smooth_window : int, default: 5
        Width of the moving-average filter in samples.

    peak_factor : float, default: 0.5
        Fraction of the peak height defining the width level. ``0.5`` gives the FWHM; ``1 / e**2`` gives the ``1/e**2`` width.

    fit_param : bool, default: False
        Print the fitted parameters, H and its resolution.

    q_fit_max : float, default: None
        Upper limit of the small-``q`` fit window in physical ``q`` units. Overrides both ``q_ind_max`` and ``q_fit_frac``.

    q_fit_frac : float, default: 0.45
        Automatic fit window, as a fraction of ``q_peak``. Used when neither ``q_fit_max`` nor ``q_ind_max`` is given.
        Values near 0.45 are the sweet spot: wider windows reach into the rise toward the peak and bias ``alpha`` upward,
        narrower ones leave too few points and let noise drive :math:`S_0` negative.

    peak_prominence : float, default: 0.10
        Minimum prominence of the structural peak, as a fraction of the data range, used to locate the first dominant peak.

    median_window : int, default: 5
        Kernel of the median filter applied to a working copy of the data for peak location only.
        Makes the peak search immune to isolated noisy bins at high ``q``,
        which are common in angular averages where few pixels contribute. Must be odd.

    Returns
    -------
    ~numpy.ndarray or float
        The contents depend on ``fwhm`` and ``hud_class``:

        - ``fwhm=True,  hud_class=False``: ``[fwhm, H]``
        - ``fwhm=True,  hud_class=True``: ``[fwhm, H, A, alpha]``
        - ``fwhm=False, hud_class=False``: ``H``, as a float
        - ``fwhm=False, hud_class=True``: ``[H, A, alpha]``

        ``fwhm`` is ``NaN`` only if the peak sample itself does not reach the
        half-maximum level. H is never negative.

    References
    ----------
    .. [1] \S. Torquato, "Hyperuniform states of matter", Physics Reports 745, 1-95 (2018), section 11.1.6.
    .. [2] \S. Torquato, "Structural characterization of many-particle systems on approach to hyperuniform states", Phys. Rev. E 103, 052126 (2021).
    """
    def moving_average(y, w):
        if w <= 1:
            return y.copy()
        kernel = np.ones(w, dtype=float) / float(w)
        ys = np.convolve(y, kernel, mode="same")
        return ys
 
    def hu_model(q, A, S0, alpha):
        return S0 + A * q**alpha
 
    array = array[np.isfinite(array[:, :2]).all(axis=1)]
    pad = max(int(pad), 1)
    if len(array) - pad < 4:
        raise ValueError("Not enough finite points after `pad`.")
 
    prof = medfilt(array[:, 1], kernel_size=median_window)
    seg = prof[pad:]
    span = float(np.max(seg) - np.min(seg))
    cand, _ = find_peaks(seg, prominence=(peak_prominence*span if span > 0 else None))
    peak_ind = (int(cand[0]) + pad) if len(cand) else (int(np.argmax(seg)) + pad)
    q_peak = float(array[peak_ind, 0])
    peak_value = float(array[peak_ind, 1])
 
    # --------------- small-q fit window ---------------------------------
    if q_fit_max is not None:
        hi_fit = int(np.searchsorted(array[:, 0], q_fit_max, side="right"))
    elif q_ind_max is not None:
        hi_fit = int(q_ind_max)
    else:
        hi_fit = int(np.searchsorted(array[:, 0], q_fit_frac*q_peak, side="right"))
    q = array[pad:hi_fit, 0]
    y = array[pad:hi_fit, 1]
    if len(q) < 3:
        raise ValueError(
            "The small-q fit needs at least 3 points (got {k}); the model "
            "X(q) = S0 + A q**alpha has three parameters. Lower `pad`, raise "
            "`q_fit_frac`, or set `q_fit_max` / `q_ind_max` explicitly."
            .format(k=len(q)))
    y_peak = moving_average(y, smooth_window) if smooth else y.copy()
 
    A0 = max(abs(y_peak[-1]) / q[-1]**2, 1e-12)
    popt, pcov = curve_fit(
                        hu_model,
                        q,
                        y_peak,
                        p0=(A0, 0.0, 2.0),
                        bounds=([0.0, -np.inf, 0.1], [np.inf, np.inf, 8.0]),
                        sigma=np.maximum(np.abs(y_peak), 1e-12),
                        absolute_sigma=False,
                        maxfev=200000,
                    )
    with np.errstate(invalid="ignore"):
        perr = np.sqrt(np.diag(pcov))
 
    H = max(popt[1], 0.0) / peak_value
    sigma_H = perr[1] / peak_value
 
    if hud_class is True:
        popt_class = np.array([popt[0], popt[2]])
        HU_data = np.array([H, popt_class[0], popt_class[1]])
    else:
        HU_data = H
    if fit_param is True:
        print('H = {h:.4e} +/- {s:.4e}{n}'.format(
            h=H, s=sigma_H,
            n='   [S0 fitted negative -> X(0) unresolved at this q_min; '
              'H reported as 0]' if popt[1] < 0 else ''))
 
    fwhm_val = np.nan
    if fwhm is True:
        lo = max(pad, peak_ind - int(roi))
        hi = min(len(array), peak_ind + int(roi) + 1)
        window_q = array[lo:hi, 0]
        window_x = array[lo:hi, 1]
        above = window_x >= peak_factor * peak_value
        k = peak_ind - lo
        if above[k]:
            i = k
            while i > 0 and above[i-1]:
                i -= 1
            j = k
            while j < len(above) - 1 and above[j+1]:
                j += 1
            fwhm_val = window_q[j] - window_q[i]
        return np.append(fwhm_val, HU_data)
    else:
        return HU_data

def tau(array, spectrum_type='Sq', pad=0 , dim = 2, q_max=None, pre_factor=1, **kwargs):
    r"""
    Computes the translational order metric :math:`\tau` from an angular-averaged structure factor or spectral density.
    Quantifies translational order in the system.

    For a point distribution, :math:`\tau` measures the mean squared deviation of the pair correlation function :math:`G_2` from the
    ideal gas, :math:`h = G_2 - 1`. By Parseval's theorem it can be computed from the structure factor :math:`\tilde{S}(q)`:

    .. math::

        \tau = \frac{1}{D^{d}} \int h(\mathbf{r})^2\, \mathrm{d}^d r
        = \frac{1}{(2\pi D)^{d}} \int |\tilde{h}(\mathbf{q})|^2\, \mathrm{d}^d q
        = \frac{\Omega_d}{(2\pi D)^d} \int_{q_\mathrm{min}}^{q_\mathrm{max}} \tilde{h}(q)^2\, q^{d-1}\, \mathrm{d}q ,
        \qquad \tilde{h}(q) = \frac{\tilde{S}(q) - w}{\rho}, \quad w = 1 \text{ for unweighted points}

    where :math:`\rho = N/V`, :math:`D = \rho^{-1/d}` is the mean inter-particle distance
    and :math:`\Omega_d` is the surface area of the unit sphere in :math:`d` dimensions (:math:`2\pi` in 2D, :math:`4\pi` in 3D).
    The last step uses the angular average. The integration runs from the first :math:`q` after skipping ``pad`` bins up to ``q_max``
    (exclusive).

    For a two-phase medium, :math:`\tau` is computed from the spectral density :math:`\tilde{\chi}_V(q)` (in µm² in 2D, µm³ in 3D)
    without subtracting a reference:

    .. math::

        \tau = \frac{\Omega_d}{(2 \pi D)^d} \int_{q_\mathrm{min}}^{q_\mathrm{max}} \left( \frac{\tilde{\chi}_V(q)}{\phi (1 - \phi)} \right)^2 q^{d-1}\, \mathrm{d}q

    where :math:`D` is a characteristic length and :math:`\phi` the volume fraction.
    Since :math:`\tilde{\chi}_V(q)` has no baseline like :math:`\tilde{S}(q) = 1`, :math:`\tau` does not vanish for disordered systems
    and is only comparable for the same volume fraction, resolution, ``pad``, ``q_max`` and ``D``.

    Parameters
    ----------
    array : ~numpy.ndarray
        Array of shape ``(n_bins, 2)``. Angular-averaged structure factor or spectral density. Column 0 is the wave number :math:`q`,
        column 1 is :math:`\tilde{S}(q)` or :math:`\tilde{\chi}_V(q)`. Rows containing ``NaN`` are removed first.
        Typically obtained from :func:`angular_average() <tostada.Statistics.angular_average>`.

    spectrum_type : str, default: 'Sq'
        Type of the spectrum in ``array`` (case-insensitive). ``'sq'`` for a structure factor, ``'xq'`` for a spectral density.
        Determines which of the two formulas above is used.

    pad : int, default: 0
        Number of leading bins (rows of ``array``) that are skipped, i.e. the integration starts at ``array[pad, 0]``.
        ``pad=1`` skips the ``q = 0`` bin, where the angular average is least reliable.

    dim : int, default: 2
        Dimension :math:`d` of the original distribution (2 or 3). It sets the factor :math:`q^{d-1}` and :math:`\Omega_d`.
        It is not inferred from ``array``.

    q_max : float, optional
        Upper integration limit in the same units as ``array[:, 0]``. The bin closest to ``q_max`` is used as the end of the slice
        and is **excluded** from the integral. If ``None``, all bins except the last one are used.

    pre_factor : float, default: 1
        Constant factor multiplied onto the result for both spectrum types.

    **kwargs
        Additional keyword arguments:

        - ``rho`` (float): number density :math:`\rho = N/V` in the units of ``q``. **Required** for ``spectrum_type='sq'``, otherwise a ``ValueError`` is raised. Ignored for ``'xq'``.

        - ``weights_term`` (float, default: ``1.0``): baseline that is subtracted from :math:`\tilde{S}(q)`, so :math:`\tilde{h} = (\tilde{S} - w)/\rho` with :math:`w` = ``weights_term``. For unweighted points :math:`w = 1`. For weighted points ``PointDistribution`` passes the mean squared weight :math:`\langle |w_j|^2 \rangle`. Only used for ``'sq'``.

        - ``f_ref`` (float, default: ``1.0``): reference amplitude. The result is divided by ``f_ref**4``. Only used for ``'sq'``.

        - ``D`` (float): characteristic length in µm, e.g. from :meth:`~tostada.PhaseDistribution.PhaseDistribution.Dmean_from_q`. **Required** for ``spectrum_type='xq'``, otherwise a ``ValueError`` is raised. Ignored for ``'sq'``.

        - ``phi`` (float, default: ``None``): volume fraction. :math:`\tilde{\chi}_V(q)` is divided by :math:`\phi (1 - \phi)`. If ``None``, :math:`\tilde{\chi}_V(q)` is not normalized. Only used for ``'xq'``.

    Returns
    -------
    tau : float
        Translational order metric :math:`\tau`.

    References
    ----------
    .. [1] \S. Torquato, "Hyperuniform states of matter", Physics Reports 745, 1-95 (2018), Sec. 8.4.3, Eq. (208). https://arxiv.org/abs/1801.06924
    """
    array = array[(np.isnan(array)==False)[:,0]]
    pad = pad # M pixels away from zeroth peak 
    q_max_int = np.argmin(np.abs(array[:,0] - q_max)) if q_max is not None else -1
    q = array[pad:q_max_int,0]
    X = array[pad:q_max_int,1]
    weights_term = kwargs.get('weights_term', 1.0)
    f_ref = kwargs.get('f_ref', 1.0)
    if spectrum_type.lower() == "sq":
        rho = kwargs.get('rho',None)
        if rho is None:
            raise ValueError("rho must be provided when spectrum='Sq'.")
        h_tilde = (X - weights_term) / rho
        norm_prefactor = 1.0 / ((2.0 * np.pi) ** dim * (1/rho ** (1.0 / dim))**dim *f_ref**4 )
    elif spectrum_type.lower() == "xq":
        D = kwargs.get('D', None)
        if D is None:
            raise ValueError("D (characteristic length) must be provided when spectrum_type=='xq'. "
                "There is no universal choice for a two-phase medium: use "
                "PhaseDistribution.Dmean_from_q() where X(q) has a clear peak, or a known physical feature size otherwise.")
        phi = kwargs.get('phi', None)
        contrast = 1.0 if phi is None else phi * (1.0 - phi) 
        h_tilde = X / contrast 
        norm_prefactor = 1.0 / ((2.0 * np.pi) ** dim * D ** dim) 
    omega_d = 2.0 * np.pi ** (dim / 2.0) / sps.gamma(dim / 2.0)
    integrand = (np.abs(h_tilde) ** 2) * (q ** (dim - 1))
    radial_integral = np.trapezoid(integrand, q)
    q_integral = radial_integral * omega_d
    tau = pre_factor * norm_prefactor * q_integral
    return tau
    
def dmean_from_qpeak(array,factor=2/np.sqrt(3)):
    r"""
    Estimate the mean center-to-center distance ``dmean`` of pores/objects from the characteristic peak in reciprocal space.

    Parameters
    ----------
    array : ~numpy.ndarray
        Array of shape ``(N, 2)``. 1D spectral density. Could be passed from
        :func:`angular_average() <tostada.Statistics.angular_average>` or separately. First column is the wave number q,
        second column is the spectral density value.

    factor : float, default: ``2/np.sqrt(3)``
        Factor by which the :math:`2\pi/q_\mathrm{peak}` (distance between the lattice planes) should be scaled to get ``dmean``.
        If the peak is at :math:`q_\mathrm{peak}`, ``factor=1`` represents a system closer to a square lattice
        and :math:`2/\sqrt{3}` closest to hexagonal lattice.

    Returns
    -------
    dmean : float
        Mean center-to-center distance of objects/pores.
    """
    array = array[(np.isnan(array)==False)[:,0]]
    max_value = np.max(array[:,1])
    index = np.argmax(array[:,1])
    q_peak = array[:,0][index]
    dmean = factor * (2*np.pi/q_peak)
    return float(dmean)

def SphericalContactDistribution(image, resolution, r_max=None, n_r=None,edge_correction=True):
    r"""
    Spherical contact distribution :math:`H_s(r)` of the pore phase of a porous medium. Relevant only for PhaseDistribution.

    For each :math:`r \geq 0`, :math:`H_s(r)` is the probability that the minimum distance
    from a uniformly random point of the pore phase to the solid phase is at most
    :math:`r`. It increases monotonically from 0 to 1, and its derivative
    :math:`\mathrm{d}H_s/\mathrm{d}r` is the pore-size density.

    Computed from a single Euclidean distance transform: :math:`H_s(r)` is the empirical CDF of the pore-to-solid distance.

    Parameters
    ----------
    image : ~numpy.ndarray
        Image data (2D or 3D). The pore phase is ``image == 0``; anything non-zero is solid, so 0/1, boolean and 0/255 images all work.

    resolution : float or sequence of float
        Physical size of a pixel/voxel. Pass a sequence of length ``image.ndim`` for anisotropic voxels; distances are then measured in
        physical units along each axis.

    r_max : float, default: None
        Largest radius evaluated, in the same units as ``resolution``. If ``None``, the largest pore-to-solid distance in the image.

    n_r : int, optional
        Number of radii sampled between 0 and ``r_max``. If ``None``, radii are spaced by one voxel.
        The distance transform is continuous, so :math:`H_s(r)` can be sampled as finely as wanted at no extra cost.

    edge_correction : bool, default: True
        Restrict the sample to pore voxels at least ``r_max`` from the image border (minus sampling).

    Returns
    -------
    scd : ~numpy.ndarray
        Array of shape ``(N, 2)``. First column is the radius :math:`r`, second is :math:`H_s(r)`.
    """
    image = np.asarray(image)
    pore = (image == 0)
    if not pore.any():
        raise ValueError("No pore phase found: `image == 0` selects nothing.")

    samp = np.broadcast_to(np.asarray(resolution, dtype=float), (image.ndim,))
    dist = distance_transform_edt(pore, sampling=samp)

    if r_max is None:
        r_max = float(dist[pore].max())
    step = float(np.min(samp))
    R = (np.arange(0.0, r_max + step, step) if n_r is None else np.linspace(0.0, r_max, int(n_r)))
    sel = pore
    if edge_correction:
        border = np.full(image.shape, np.inf)
        for ax in range(image.ndim):
            n = image.shape[ax]
            b = np.minimum(np.arange(n), n - 1 - np.arange(n)) * samp[ax]
            shape = [1]*image.ndim; shape[ax] = n
            border = np.minimum(border, b.reshape(shape))
        trial = pore & (border >= r_max)
        if trial.sum() < 0.01*pore.sum():
            warnings.warn("edge_correction would discard more than 99% of the pore "
                          "phase at this r_max; falling back to no correction. "
                          "Lower r_max or set edge_correction=False.", RuntimeWarning)
        else:
            sel = trial

    dv = dist[sel]
    if r_max is None:
        R = (np.arange(0.0, dv.max() + step, step) if n_r is None else np.linspace(0.0, dv.max(), int(n_r)))
    H_r_values = np.array([np.mean(dv <= r) for r in R])
    return np.c_[R, H_r_values]

def percolation(image, phase=0, connectivity=1):
    r"""
    Cluster statistics of one phase describing how many clusters, how much of the phase is in the largest one,
    and whether that phase spans the domain along each axis.

    Parameters
    ----------
    image : ~numpy.ndarray
        Two-phase image (2D or 3D).

    phase : int, default: 0
        Value identifying the phase to analyze. ``0`` is the pore phase by convention.

    connectivity : int, default: 1
        ``1`` for face connectivity (4 neighbors in 2D, 6 in 3D), ``2`` for face + corners (8 neighbors in 2D, 26 in 3D).

    Returns
    -------
    dict
        ``n_clusters``, ``largest_fraction`` (of the phase, not of the image) and ``spans``, a list of one bool per axis.
    """
    im = (np.asarray(image) == phase)
    st = np.zeros((3,)*im.ndim, dtype=bool)
    st[tuple([1]*im.ndim)] = True
    for ax in range(im.ndim):
        idx = [1]*im.ndim
        for v in (0, 2):
            idx[ax] = v
            st[tuple(idx)] = True
    lab, n = label(im, structure=(st if connectivity == 1 else np.ones((3,)*im.ndim)))
    if n == 0:
        return dict(n_clusters=0, largest_fraction=0.0, spans=[False]*im.ndim)
    sizes = np.bincount(lab.ravel())[1:]
    spans = []
    for ax in range(im.ndim):
        lo = np.take(lab, 0, axis=ax)
        hi = np.take(lab, -1, axis=ax)
        spans.append(bool(np.intersect1d(np.unique(lo[lo > 0]), np.unique(hi[hi > 0])).size))
    return dict(n_clusters=int(n), largest_fraction=float(sizes.max()/im.sum()), spans=spans)

def euler_density(mask, resolution=1.0, periodic=False):
    r"""
    Euler characteristic per unit area from local 2x2 configurations (Gray's corner count). 2D only. Used in ``Morphology.minkowski``.

    Unlike :math:`\chi_E` itself this is a property of the MATERIAL, not of the window:
    a stripe severed by the image border creates no corner, so there is no truncation bias.

    Parameters
    ----------
    mask : ~numpy.ndarray
        Array of shape ``(Nx, Ny)`` with 0s and 1s.

    resolution : float, default: 1.0
        Resolution in µm.

    periodic : bool, default: False
        If the image is periodic or not.

    Returns
    -------
    euler_density : float
        Euler characteristic per unit area.
    """
    m = np.asarray(mask, dtype=int)
    if m.ndim != 2:
        raise ValueError("euler_density is implemented for 2D only.")
    if periodic:
        a, b = m, np.roll(m, -1, 1)
        c, d = np.roll(m, -1, 0), np.roll(np.roll(m, -1, 0), -1, 1)
    else:
        a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    s = a + b + c + d
    n1 = int((s == 1).sum())
    n3 = int((s == 3).sum())
    nd = int((((a == 1) & (d == 1) & (b == 0) & (c == 0)) |
              ((b == 1) & (c == 1) & (a == 0) & (d == 0))).sum())
    euler_density = ((n1 - n3 + 2*nd)/4.0)/(a.size*resolution**2)
    return euler_density

def euler_characteristic(mask, periodic=False):
    r"""
    Euler characteristic of the cubical complex on pixel/voxel centers (face connectivity). Exact integer, 2D and 3D.
    Used in ``Morphology.minkowski``.

    Parameters
    ----------
    mask : ~numpy.ndarray
        Array of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)`` with 0s and 1s.

    periodic : bool, default: False
        If the image is periodic or not.

    Returns
    -------
    euler_characteristic : int
        Euler characteristic of the mask.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 2:
        if periodic:
            rt, dn = np.roll(m, -1, 0), np.roll(m, -1, 1)
            E = (m & rt).sum() + (m & dn).sum()
            F = (m & rt & dn & np.roll(rt, -1, 1)).sum()
        else:
            E = (m[:-1, :] & m[1:, :]).sum() + (m[:, :-1] & m[:, 1:]).sum()
            F = (m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]).sum()
        return int(m.sum()) - int(E) + int(F)
    if m.ndim == 3:
        if not periodic:
            return int(measure.euler_number(m, connectivity=1))
        R = lambda a, d: np.roll(a, -1, axis=d)
        V = m.sum()
        E = sum((m & R(m, d)).sum() for d in range(3))
        F = sum((m & R(m, d1) & R(m, d2) & R(R(m, d1), d2)).sum()
                for d1, d2 in ((0, 1), (0, 2), (1, 2)))
        C = (m & R(m, 0) & R(m, 1) & R(m, 2) & R(R(m, 0), 1)
            & R(R(m, 0), 2) & R(R(m, 1), 2) & R(R(R(m, 0), 1), 2)).sum()
        return int(V) - int(E) + int(F) - int(C)

def interface_measure(img, level, resolution=1.0, periodic=False):
    r"""
    Measures the interface along the iso-contour ``img == level``.

    Returns its length in 2D (marching squares) or its area in 3D (marching cubes). In 2D, the integrated curvature is returned as well.

    In 2D marching squares interpolates the interface linearly between pixel centers.
    The length is the sum of the segments :math:`P = \sum_k \Delta s_k`.
    The curvature of the interface is defined as :math:`\kappa = \frac{d\theta}{ds}`, where :math:`\theta` is the tangent angle
    and :math:`s` is the arc length.

    Parameters
    ----------
    img : ~numpy.ndarray
        2D or 3D grayscale or binary image, of shape ``(Nx, Ny)`` or ``(Nx, Ny, Nz)``.

    level : float
        Gray value of the interface, e.g. 0.5 for a binary image.

    resolution : float, default: 1.0
        Physical size of one pixel/voxel.

    periodic : bool, default: False
        Whether the image is periodic. Only used in 2D.

    Returns
    -------
    P : float
        Interface length (2D) or area (3D) in units of ``resolution`` (2D) or ``resolution**2`` (3D).
        In 2D, the image border does not count as interface.

    Ik : float
        Integral of :math:`\kappa` over all interface lines,
        :math:`\oint \kappa \, ds = \oint \mathrm{d}\theta \approx \sum_k \Delta \theta_k`.
        By the Gauss-Bonnet theorem this equals :math:`2\pi\chi_E`, where :math:`\chi_E` is the Euler characteristic of the phase
        ``img > level``. It is thus independent of :func:`~tostada.Statistics.euler_characteristic`, which counts pixels.
        Convex boundaries count positive. If ``periodic=False``, the contours are closed along the image border. ``NaN`` in 3D.
    """
    img = np.asarray(img, dtype=float)
    if img.ndim == 3:
        v, f, _, _ = measure.marching_cubes(img, level=level,
                                            spacing=(resolution,)*3)
        return measure.mesh_surface_area(v, f), np.nan
    N = np.array(img.shape[:2])
    if periodic:
        big, off = np.tile(img, (3, 3)), N.astype(float)
    else:
        big = np.pad(img, 1, 'constant', constant_values=img.min())
        off = np.ones(2)
    L = Ik = 0.0
    for c in measure.find_contours(big, level):
        c = c - off
        closed = np.allclose(c[0], c[-1])
        if closed:
            c = c[:-1]
        seg = np.roll(c, -1, axis=0) - c
        ds = np.hypot(seg[:, 0], seg[:, 1])
        t = seg/np.maximum(ds, 1e-30)[:, None]
        tn = np.roll(t, -1, axis=0)
        ang = np.arctan2(t[:, 0]*tn[:, 1] - t[:, 1]*tn[:, 0],
                         t[:, 0]*tn[:, 0] + t[:, 1]*tn[:, 1])
        if closed:
            mid, apos = c + 0.5*seg, np.roll(c, -1, axis=0)
        else:
            ds, mid = ds[:-1], (c + 0.5*seg)[:-1]
            apos = c[1:-1]
            ang = ang[:len(apos)]
        if periodic:
            L += ds[np.all((mid >= 0) & (mid < N), axis=1)].sum()*resolution
            Ik += ang[np.all((apos >= 0) & (apos < N), axis=1)].sum()
        else:
            keep = np.all((mid >= 0) & (mid <= N-1), axis=1)
            L  += ds[keep].sum()*resolution
            Ik += ang.sum()
    return L, -Ik

def rho_analytic(h, param, option='gaussian'):
    """
    Analytic functions for correlation functions. Can be used to generate a Gaussian random field which can then be used for a texture or
    a microstructure.

    Parameters
    ----------
    h : float or ~numpy.ndarray
        Distance where the correlation function is evaluated.

    param : float
        Parameter controlling the shape of the correlation function. Its meaning depends on the chosen option.

    option : str, default: 'gaussian'
        Type of correlation function. Valid options are:

        - ``'gaussian'``: ``exp(-param*h**2)``
        - ``'hyperbolic'``: ``1/(1 + param*h)``
        - ``'sinc'``: ``sin(x)/x`` with ``x = 2*pi*h/param``, i.e. ``param`` is the wavelength
        - ``'exponential'``: ``exp(-param*h)``
        - ``'stable'``: ``exp(-sqrt(param)*h)``
        - ``'spherical'``: ``1 - 1.5*x + 0.5*x**3`` with ``x = param*h``, only meaningful for ``x <= 1``

    Returns
    -------
    float or ~numpy.ndarray
        Value of the correlation function at distance ``h``, same shape as ``h``.
    """
    def gaussian(param,h):
        return np.exp(-param*h**2)
    def hyperbolic(param,h):
        return 1/(1+(param*h))
    def sinc(param,h): #param here is the correlation length
        return np.sinc((2*np.pi/param)*h/np.pi)
    def exponential(param,h):
        return np.exp(-param*h)
    def stable(param,h):
        return np.exp(-h*np.sqrt(param))
    def spherical(param,h):
        return 1 - (3/2)*(param*h) + (1/2)*param**3*h**3
    rho_functions = {
        'gaussian': gaussian,
        'hyperbolic': hyperbolic,
        #TODO: cosine function - was in options
        'sinc': sinc,
        'exponential': exponential,
        'stable': stable,
        'spherical': spherical
    }

    if option not in rho_functions:
        raise ValueError(f"Unknown option '{option}'. Valid options are: {list(rho_functions.keys())}")

    return rho_functions[option](param,h)

def Sq_analytic(q, dmean, param, option='ginibre'):
    r"""
    Analytic functions for structure factor. Can be used to generate a point distribution with prescribed :math:`\tilde{S}(q)` using
    :class:`~tostada.Optimization.Optimization`.

    Parameters
    ----------
    q : float or ~numpy.ndarray
        Wave number where the structure factor is evaluated.

    dmean : float
        Mean inter-particle distance. Is used to make ``q`` dimensionless with ``x = dmean * q``.

    param : float
        Only used for option ``'hermite_gaussian'``, where it scales the amplitude of the first Hermite-Gaussian perturbation.
        Ignored for other options.

    option : str, default: 'ginibre'
        Type of structure factor. Valid options are: ``'ginibre'``, ``'fourier_dual_ocp'``, ``'hermite_gaussian'``, ``'anti_hud'``.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the analytic structure factor at wave number ``q``, same shape as ``q``.
    """
    def ginibre(q,param=None):
        return 1 - np.exp(-(dmean*q)**2/(4*np.pi))
    def fourier_dual_ocp(q,param=None):
        return 1 - np.exp(-dmean * q/(np.pi))
    def hermite_gaussian(q,param=1/15): 
        return 1 + param*np.sqrt(2*np.pi)*(-4*(dmean*q)**4 + 12*(dmean*q)**2 -3)*np.exp(-(dmean*q)**2/2)
    def anti_hud(q,param=None):
        return 1 + 1/(dmean * q)
    Sq_functions = {
        'ginibre': ginibre,
        'fourier_dual_ocp': fourier_dual_ocp,
        'hermite_gaussian': hermite_gaussian,
        'anti_hud' : anti_hud
    }

    if option not in Sq_functions:
        raise ValueError(f"Unknown option '{option}'. Valid options are: {list(Sq_functions.keys())}")

    return Sq_functions[option](q,param)

def RSA_distribution_function(x,mean,std,scale=1):
    """
    Decides the sticking probability of a particle based on the distance-dependent thinning rule of a Random Sequential Adsorption
    process. For ``x < mean``, the probability decays as a Gaussian, while for ``x >= mean``, it is ``scale * 1``.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Gap between the surfaces of a candidate particle and a neighbor,
        i.e. the distance between the particle centers minus the particle diameter. Negative values mean overlap.

    mean : float
        Gap from which the sticking probability is no longer reduced.

    std : float
        Standard deviation controlling the width of the Gaussian decay for ``x < mean``.

    scale : float, default: 1
        Scaling factor for the sticking probability.

    Returns
    -------
    float or ~numpy.ndarray
        Sticking probability of the particle, same shape as ``x``.
    """
    return np.piecewise(x,[x<mean,x>=mean],[lambda x: scale*np.exp(-(x-mean)**2/(2*std**2)),lambda x: scale*1])
        

def MaternIII_distribution_function(x, alpha, beta=None):
    """
    Decides the sticking probability of a particle based on the distance-dependent thinning rule
    of the soft-core Matern type III process.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Argument of the thinning rule, e.g. the overlap ``D - d`` between particles,
        where ``D`` is the hard-core distance (e.g. particle diameter) and ``d`` is the actual distance between a candidate particle
        and an already retained particle.

    alpha : float
        Value of ``x`` up to which the point is always retained. For ``alpha < x < beta`` the sticking probability decreases linearly
        with ``(beta - x) / (beta - alpha)``.

    beta : float, optional
        Value of ``x`` beyond which the point is never retained.
        If ``None``, it is assumed to be equal to ``alpha`` (hard-core process).

    Returns
    -------
    float or ~numpy.ndarray
        Sticking probability of the particle, same shape as ``x``.
    """
    beta = alpha if beta is None else beta
    return np.piecewise(
        x,
        [x < alpha, (x >= alpha) & (x < beta), x >= beta],
        [1,
         lambda x: (beta - x) / (beta - alpha),
         0]
    )

def yukawa_potential_hard(x, eps, R1, R2, kappa, r_c):
    r"""
    Hard-sphere Yukawa potential function (DLVO). Computed as a piecewise function with a hard-core repulsion at contact
    and a Yukawa tail up to a cutoff distance. For ``x <= Dij = R1 + R2``, the potential is considered infinitely repulsive (``1e10``).
    For ``Dij < x <= r_c``, the potential follows the Yukawa form
    :math:`\epsilon \left( \frac{e^{-\kappa (x - Dij)}}{x/Dij} - \frac{e^{-\kappa (r_c - Dij)}}{r_c/Dij} \right)`, and for ``x > r_c``,
    the potential is zero.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Strength of the interaction.

    R1 : float
        Radius of particle 1.

    R2 : float
        Radius of particle 2.

    kappa : float
        Inverse screening length of the interaction. For long-range interactions, ``kappa`` should be small (``1/kappa`` is longer).

    r_c : float
        Critical length beyond which the distances are ignored, i.e. the potential is considered zero beyond this distance.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the hard-sphere Yukawa potential at distance ``x``.
    """
    Dij = R1+R2
    return np.piecewise(
        x,
        [x <= Dij, (x >= Dij) & (x <= r_c), x > r_c],
        [1e10,
         lambda x: eps*(((np.exp(-kappa * (x - Dij)))/(x/Dij)) - ((np.exp(-kappa*(r_c - Dij)))/(r_c/Dij))),
         0])

def harmonic_potential(pos,A,r0=0,axis=2):
    """
    Trapping potential for the particles along the direction of the axis.

    Parameters
    ----------
    pos : float or ~numpy.ndarray
        Position of the particle.

    A : float
        Strength of the trapping potential.

    r0 : float, default: 0
        Position along the axis where the potential is minimum.

    axis : int, default: 2
        Axis along which the potential is applied. ``0`` for x-direction, ``1`` for y-direction and ``2`` for z-direction.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the harmonic potential at the given position.
    """
    coord = pos[axis]
    return 0.5 * A * (coord-r0)**2

def inverse_power_potential(x, eps, sigma, n, r_c):
    """
    Inverse-power-law repulsion, ``eps*(sigma/r)**n``, cut and shifted to zero at ``r_c``.

    A one-parameter family spanning most of the soft-repulsive reference systems
    used in hyperuniformity studies: ``n=1`` is the Coulomb one-component plasma,
    ``n=3`` the dipolar interaction, ``n=6`` the van der Waals repulsion, and large ``n``
    approaches hard spheres.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Strength of the interaction.

    sigma : float
        Length scale of the interaction, typically the particle diameter.

    n : float
        Exponent of the power law. Larger ``n`` is a harder interaction.

    r_c : float
        Critical length beyond which the distances are ignored.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the inverse-power-law potential at distance ``x``, same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    u = eps * np.power(sigma / np.where(x > 0, x, 1e-12), n)
    return np.where(x < r_c, u - eps * (sigma / r_c) ** n, 0.0)
 
def wca_potential(x, eps, sigma):
    """
    Weeks-Chandler-Andersen potential: the Lennard-Jones core cut and shifted at
    its minimum, so the interaction is purely repulsive and continuous. The
    standard reference fluid, i.e. what disorder looks like with no attraction
    and no long-range correlation. The range is fixed at ``2**(1/6)*sigma``.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Strength of the interaction.

    sigma : float
        Length scale of the interaction, typically the particle diameter.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the WCA potential at distance ``x``, same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    r_c = 2.0 ** (1.0 / 6.0) * sigma
    s6 = np.power(sigma / np.where(x > 0, x, 1e-12), 6)
    return np.where(x < r_c, 4.0 * eps * (s6 ** 2 - s6) + eps, 0.0)
 
def hertzian_potential(x, eps, sigma):
    """
    Hertzian contact repulsion, ``eps*(1-r/sigma)**(5/2)`` for overlapping particles
    and zero beyond contact. The finite-energy soft-sphere model of the jamming
    community (foams, emulsions, soft colloids), and the other classic route to
    near-hyperuniform configurations.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Strength of the interaction at full overlap.

    sigma : float
        Contact distance, i.e. the sum of the two particle radii.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the Hertzian potential at distance ``x``, same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    return np.where(x < sigma, eps * np.power(np.clip(1.0 - x / sigma, 0.0, None), 2.5), 0.0)
 
def lennard_jones_potential(x, eps, sigma, r_c):
    """
    Lennard-Jones 12-6 potential, cut and shifted to zero at ``r_c``. The attractive
    tail drives clustering and condensation, giving the non-hyperuniform
    counterpart to the purely repulsive potentials above.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Depth of the potential well.

    sigma : float
        Distance at which the potential crosses zero.

    r_c : float
        Critical length beyond which the distances are ignored.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the Lennard-Jones potential at distance ``x``, same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    s6 = np.power(sigma / np.where(x > 0, x, 1e-12), 6)
    sc = np.power(sigma / r_c, 6)
    return np.where(x < r_c, 4.0 * eps * (s6 ** 2 - s6) - 4.0 * eps * (sc ** 2 - sc), 0.0)
 
def square_well_potential(x, eps, sigma, lam):
    """
    Hard core of diameter ``sigma`` with a square well of depth ``eps`` out to ``lam*sigma``.
    The simplest short-range attraction, and a minimal model of depletion in a
    colloid-polymer mixture, where ``lam-1`` plays the role of the polymer size.
    The discontinuity is harmless in Monte-Carlo, unlike in molecular dynamics.

    Parameters
    ----------
    x : float or ~numpy.ndarray
        Distance of the particle-pair.

    eps : float
        Depth of the well. Positive ``eps`` is an attraction.

    sigma : float
        Hard-core diameter. Pairs closer than this are rejected.

    lam : float
        Width of the well in units of ``sigma``. Must be larger than ``1``.

    Returns
    -------
    float or ~numpy.ndarray
        Value of the square-well potential at distance ``x``, same shape as ``x``; ``1e10`` inside the hard core.
    """
    x = np.asarray(x, dtype=float)
    return np.where(x < sigma, 1e10, np.where(x < lam * sigma, -eps, 0.0))
 
def tabulated_potential(r_table, u_table):
    """
    Turn a numerically known potential into a callable ``u(x)`` of the same shape as
    the analytic potentials above. Linearly interpolates ``(r_table, u_table)`` and
    returns zero beyond the end of the table.

    Use this for a potential that only exists as data: measured from an
    experiment, inverted from a pair correlation function, or obtained by
    transforming a reciprocal-space potential back to real space.

    Parameters
    ----------
    r_table : ~numpy.ndarray
        Monotonically increasing distances, array of shape ``(n,)``.

    u_table : ~numpy.ndarray
        Potential energy at each distance in ``r_table``, array of shape ``(n,)``.

    Returns
    -------
    u : callable
        Function ``u(x)`` evaluating the tabulated potential at distances ``x``.
    """
    r_table = np.asarray(r_table, dtype=float)
    u_table = np.asarray(u_table, dtype=float)
    def u(x):
        return np.interp(np.asarray(x, dtype=float), r_table, u_table,
                         left=u_table[0], right=0.0)
    return u

class Morphology:
    r"""
    Evaluate the morphological properties of the distribution. Discrete objects/voids are detected by first finding contours
    and later approximating each with a closed polygon. Can be used to obtain center-of-mass of each arbitrarily shaped object/void,
    their interfacial length (perimeter) and the shape descriptors capturing the local s-fold symmetries in the system. Note: Currently,
    only implemented/tested for 2D distributions. Future release will also have area and curvature of each object/void.

    Parameters
    ----------
    distribution : :class:`~tostada.PhaseDistribution.PhaseDistribution` or :class:`~tostada.PointDistribution.PointDistribution`
        Distribution for which the morphological parameters are to be evaluated.
        Both :class:`~tostada.PointDistribution.PointDistribution` and :class:`~tostada.PhaseDistribution.PhaseDistribution` can create a
        ``Morphology`` object through a ``compute_morphology()`` method. Will be stored as ``self.distribution``.

    smax : int, default: 6
        Maximum order until which the structure metrics are to be evaluated. For example,
        ``smax=6`` captures the Minkowski structure metrics :math:`\psi_0, \psi_1, ..., \psi_6`. Will be stored as ``self.smax``.

    morphology_type : str, default: 'discrete'
        Type of morphology present in the distribution. Object/pore-like or bicontinuous percolating like. Options are:

        - ``'discrete'``: discrete objects/pores.
        - ``'bicont'``: bicontinuous spinodal/labyrinth like morphologies.

    **kwargs : dict, optional
        Keyword arguments passed to ``get_morphological_parameters`` of the distribution object - depend on the type of distribution
        and the morphology type specified.

        - If ``morphology_type`` is ``'discrete'``, keyword arguments are passed to :meth:`PhaseDistribution.get_morphological_parameters <tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters>` or :meth:`PointDistribution.get_morphological_parameters <tostada.PointDistribution.PointDistribution.get_morphological_parameters>` depending on the type of distribution.

        - If ``morphology_type`` is ``'bicont'``, they're passed to :meth:`PhaseDistribution.get_morphological_parameters_continuous <tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters_continuous>`. If the distribution is a :class:`~tostada.PointDistribution.PointDistribution`, an error will be raised, since the Minkowski functionals are only defined for sets with a volume - so for a two-phase medium.

        See the respective method documentation for valid arguments. Note: If ``morphology_type`` is ``'bicont'``,
        only the attribute ``self.minkowski`` (see the section below) will be set, while all the other attributes will be ``None``.
        If ``morphology_type`` is ``'discrete'``, only ``self.minkowski`` will be ``None``.

    Attributes
    ----------
    minkowski : dict
        Dictionary containing global morphological descriptors of a continuous or bicontinuous two-phase medium,
        computed from the Minkowski functionals of the phase ``I > level`` (``I <= level`` for ``phase_ind=0``) plus non-additive
        descriptors. The dictionary contains entries for the volume fraction, specific interface, Euler characteristic,
        and other morphological descriptors. They are computed using
        :meth:`PhaseDistribution.get_morphological_parameters_continuous
        <tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters_continuous>`,
        see its documentation for all possible entries in the dictionary
        and valid keyword arguments for when constructing a Morphology object.

    positions : ~numpy.ndarray
        Array of shape ``(M, 2)``, where ``M`` is the number of valid cells/polygons (polygons with non-zero area),
        containing the centroids of the detected cells (pores/Voronoi polygons).

    polygons : list of ~numpy.ndarray
        List of ``N`` (also non-valid included) polygons approximating the detected objects/voids.
        Each entry contains a polygon as an array of shape ``(n, 1, 2)``, where ``n`` is the number of vertices of the polygon.

    psi : ~numpy.ndarray
        Array of shape ``(N, smax+1)`` containing Minkowski structure metrics up to the order ``self.smax`` for each polygon.
        The s-th order Minkowski structure metric for one polygon is given by :math:`\psi_s = \sum_{i} L_i e^{\mathrm{i} s \vartheta_i}`,
        where :math:`L_i` is the length of edge :math:`i`, and :math:`\vartheta_i` is the angle its corresponding normal makes with the
        horizontal axis ``x``. ``psi[:,0]`` contains the perimeter :math:`|\psi_0|` of each polygon
        and ``psi[:,s>0]`` will return :math:`\frac{|\psi_s|}{|\psi_0|}` for the order ``s``.

    orientations : ~numpy.ndarray
        Array of shape ``(N, smax+1)`` containing the orientations :math:`\frac{\arg(\psi_s)}{s}` of the detected objects/voids for each
        order up to ``smax``.

    coordination_numbers : ~numpy.ndarray
        Array of shape ``(N,)`` containing the number of vertices (:math:`\approx` number of neighbors) for each polygon.

    properties : list
        List of length ``M`` with ``RegionProperties`` objects (in pixel units), one per region. Properties e.g. area, perimeter,
        eccentricity, orientation, etc. can be accessed as attributes, see :func:`~skimage.measure.regionprops` for further details.

    References
    ----------
    .. [1] Anisotropy analysis by IMT. morphometry.org. https://morphometry.org/theory/anisotropy-analysis-by-imt (02.12.2026)
    """
    def __init__(self, distribution=None,smax=6,morphology_type='discrete',**kwargs):
        self.distribution = distribution
        self.smax=smax
        self.morphology_type = morphology_type
        self.orientations = self.coordination_numbers = self.properties = None
        self.positions = self.polygons = self.psi = None
        self.minkowski = None
        if self.morphology_type == 'discrete':
            self.positions, self.polygons,self.psi, self.orientations, self.coordination_numbers, self.properties = self.morphology(**kwargs)
        else:
            if isinstance(self.distribution, PointDistribution):
                raise ValueError("Continuous morphology is not defined for PointDistribution.")
            self.minkowski = distribution.get_morphological_parameters_continuous(**kwargs)
    def morphology(self,**kwargs):
        polygons,positions,regionprops = self.distribution.get_morphological_parameters(**kwargs)
        psi,orientations,n_coord = self.structure_metrics(polygons)
        return positions, polygons, psi, orientations, n_coord, regionprops
    
    @staticmethod
    def polygon_normals_and_lengths(polygon):
        r"""
        Quantifies the interface (boundary in 1D) of a polygon by evaluating the length of each segment
        and the angle its corresponding normal makes with the horizontal axis.
        This is used in :meth:`structure_metrics <tostada.Statistics.Morphology.structure_metrics>` to decompose the obtained quantity
        into irreducible representation of the rotation group.

        Parameters
        ----------
        polygon : ~numpy.ndarray
            Array of shape ``(n, 2)`` containing the coordinates of the polygon vertices.
            If using a :class:`~tostada.PhaseDistribution.PhaseDistribution`, this can be the shape of detected objects/pores.

        Returns
        -------
        out : ~numpy.ndarray of tuple
            Array of shape ``(n, 2)`` where ``out[:,0]`` contains length :math:`L_i` of each edge
            and ``out[:,1]`` are the outward normal angles :math:`\vartheta_i` in radians.
        """
        coords = polygon
        N = len(coords) #- 1  # last point = first point
        out = []
        for i in range(N):
            i1 = i
            i2 = i+1 if (i<N-1) else 0

            x0, y0 = coords[i1]
            x1, y1 = coords[i2]
            dx = x1 - x0
            dy = y1 - y0
            L = np.hypot(dx, dy)
            if L < 1e-12:
                continue
            # outward normal: if poly is CCW, outward normal is (dy, -dx) / L
            nx =  dy / L
            ny = -dx / L
            phi = np.arctan2(ny, nx)  # angle in [-π, +π]
            if phi < 0:
                phi += 2*np.pi
            out.append((L, phi))
        return np.array(out)

    def _require_discrete(self, name):
        if self.morphology_type != 'discrete':
            raise RuntimeError(
                "{n}() describes individual objects and is undefined for "
                "morphology='continuous': a percolating phase has no separate "
                "objects to assign a centre, an orientation or a coordination "
                "number to. Use .minkowski instead.".format(n=name))
            
    def structure_metrics(self, polygons, complex=False):
        r"""
        Evaluates the normalized Minkowski structure metrics of each polygon (object or void) in the PhaseDistribution.
        The metric :math:`\psi_s` captures the :math:`s`-fold symmetry of a polygon:

        .. math::

            \psi_s = \frac{1}{P} \sum_k l_k \, e^{i s \theta_k}, \qquad P = \sum_k l_k,

        where :math:`l_k` is the length of edge :math:`k` and :math:`\theta_k` the angle of its normal.

        Parameters
        ----------
        polygons : list of ~numpy.ndarray
            List of ``N`` polygons, each of shape ``(n, 2)`` containing the vertex coordinates.

        complex : bool, default: False
            If ``True``, returns the complex :math:`\psi_s` (keeps the orientation phase). If ``False``,
            returns the magnitudes :math:`|\psi_s|`.

        Returns
        -------
        psi : ~numpy.ndarray
            Array of shape ``(N, smax+1)``. Column 0 holds the perimeter :math:`P`, column :math:`s \geq 1` the metric :math:`\psi_s`
            (complex if ``complex=True``).

        thetas : ~numpy.ndarray
            Array of shape ``(N, smax+1)`` with the orientation :math:`\arg(\psi_s)/s` of the :math:`s`-fold symmetry axis,
            i.e. the rotation of the polygon relative to the x-axis, in radians.
            Defined modulo :math:`2\pi/s`; meaningless if :math:`|\psi_s| \approx 0` and for column 0.

        n_coordination : ~numpy.ndarray of int
            Array of shape ``(N,)`` with the number of vertices of each polygon.
        """
        self._require_discrete('structure_metrics')
        s = np.arange(self.smax+1)
        num_poly = len(polygons)
        psi = np.zeros([num_poly,s.shape[0]]) if complex==False else np.zeros([num_poly,s.shape[0]],dtype=np.complex64)
        thetas = np.zeros([num_poly,s.shape[0]])
        n_coordination = np.zeros(num_poly, dtype=int)
        for i in range(num_poly):
            poly = polygons[i].reshape(-1,2)
            den = self.polygon_normals_and_lengths(poly)
            if (len(den)==0):
                continue
            psi_ = np.sum(den[:,0]*np.exp(1j*np.outer(s,den[:,1])),axis=1)
            psi[i,:] = np.abs(psi_)/np.abs(psi_[0]) if complex==False else psi_/np.abs(psi_[0])
            psi[i,0] = np.abs(psi_[0])
            thetas[i,:] = np.nan_to_num(np.angle(psi_)/(s+1e-10))
            n_coordination[i] = len(poly)
        return psi,thetas,n_coordination

    def misorientation_angles(self, k_neighbors=6, target=np.pi/3, is_periodic=False, Lx=None, Ly=None):
        r"""
        Computes the mean relative deviation of angles between neighbors to the target angle for the given
        :class:`~tostada.PointDistribution.PointDistribution` or :class:`~tostada.PhaseDistribution.PhaseDistribution`.
        Can be used to study grain boundaries in the system. For one point :math:`i` and its :math:`k` nearest neighbors,
        the angle between its neighbors is defined by :math:`\Delta_{j} = \varphi_{j+1} - \varphi_{j}`,
        where :math:`\varphi_{j} = \arctan2(y_j - y_i, x_j - x_i)` with (:math:`\varphi_1 < \dots < \varphi_k`)
        and :math:`\varphi_{k+1} := \varphi_1 + 2\pi`. Therefore mean misorientation metric for point :math:`i` is defined as:

        .. math::

            m_i = \frac{1}{k} \sum_{j=1}^{k} \frac{|\Delta_{j} - \vartheta|}{\vartheta}

        where :math:`\vartheta` is the ``target`` angle, and :math:`k` is ``k_neighbors``.

        Parameters
        ----------
        k_neighbors : int, default: 6
            Number of nearest neighbors to consider (must be larger than ``2``).
            The default is the typical coordination number for a hexagonal arrangement.

        target : float, default: ``np.pi/3``
            Target misorientation angle in radians. The default would be the case for a hexagonal arrangement.

        is_periodic : bool, default: False
            If ``True``, periodic boundary conditions are applied and bond vectors are reduced to the nearest periodic image
            (minimum image convention). Positions must lie within ``[0, Lx) x [0, Ly)``.

        Lx, Ly : float, optional
            Box size in the x and y direction. Required if ``is_periodic`` is ``True``.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(N,)`` containing :math:`m_i` for each particle (dimensionless).
        """
        self._require_discrete('misorientation_angles')
        tree = cKDTree(self.positions,boxsize=[Lx,Ly]) if is_periodic else cKDTree(self.positions)
        # FIXED: dists first, then idx
        pairlist = tree.query(self.positions, k=k_neighbors+1)[1]
        misorientation_metric = np.zeros(len(self.positions))
        for i in range(len(self.positions)):
            # Use angular sort of k-nearest (not radius) for consistency
            neigh_idx = pairlist[i, 1:k_neighbors+1]
            if len(neigh_idx) < 3: continue
            vecs = self.positions[neigh_idx] - self.positions[i]
            vecs = vecs - np.max([Lx,Ly]) * np.round(vecs / np.max([Lx,Ly])) if is_periodic else vecs
            angles = np.arctan2(vecs[:,1], vecs[:,0])  # angles with respect to x-axis
            order = np.argsort(angles)
            sorted_angles = angles[order]
            diffs = np.diff(sorted_angles) # 3-point angles
            diffs = np.append(diffs, sorted_angles[0] + 2*np.pi - sorted_angles[-1])
            misorientation_metric[i] = np.mean(np.abs(diffs - target)) / target
        return misorientation_metric

    def get_local_properties(self,option):
        """
        Gives the local properties of each detected region. Essentially a wrapper around :func:`~skimage.measure.regionprops`.

        Parameters
        ----------
        option : str
            Quantity that needs to be evaluated for each detected morphological object. Possible options are:

            - ``'area'``: area of each object
            - ``'euler_number'``: connectivity of the objects
            - ``'orientation'``: orientation of the objects
            - ``'eccentricity'``: anisotropy of the objects
            - ``'perimeter'``: perimeter of the objects

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(M,)`` containing scalar values for each detected object in ``self.properties``.
        """
        self._require_discrete('get_local_properties')
        prop_array = np.array([getattr(p,option) for p in self.properties])
        return prop_array

    def get_morphology_stats(self, ax=None, skipind=1, orientations=False, plot_results=True, coherence=False, **kwargs):
        r"""
        Morphological statistics of the detected shapes. Takes mean and standard deviation of each Minkowski structure metric
        and plots a bar chart for summary. The mean and standard deviation are later accessible as ``self.mean_stats``
        and ``self.std_stats``, respectively.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Matplotlib axes to plot the morphological statistics. If not provided, a new figure and axes are created.

        skipind : int, default: 1
            Number of initial polygons to be skipped (first one or two are generally the simulation domain itself).

        orientations : bool, default: False
            If ``True``, plots the orientation statistics. Note that the mean
            and standard deviation of the orientations will be stored in ``self.mean_stats_orientations``
            and ``self.std_stats_orientations``.

        plot_results : bool, default: True
            If ``True``, plots the morphological statistics.

        coherence : bool, default: False
            Controls how the metrics are averaged over the cells. If ``False``, mean
            and standard deviation of the magnitudes :math:`|\psi_s|` (local, cell-wise order) are computed. If ``True``,
            the complex :math:`\psi_s` are averaged before taking the magnitude, :math:`|\langle \psi_s \rangle|`.
            Cells with different orientations cancel, so the value measures global orientational coherence. No error bars are plotted.

        **kwargs : dict, optional
            Additional keyword arguments passed to :meth:`~matplotlib.axes.Axes.bar`.

        Returns
        -------
        matplotlib.axes.Axes or tuple of ~numpy.ndarray
            The axes containing the bar chart. If ``plot_results`` is ``False``, the tuple ``(mean_stats, std_stats)``,
            both of shape ``(smax+1,)``. Index 0 holds the interfacial length, index :math:`s \geq 1` the metric :math:`\psi_s`.
        """
        self._require_discrete('get_morphology_stats') 
        if (coherence==True):
            psi, _ , _ = self.structure_metrics(self.polygons,complex=True) 
        else:
            psi = self.psi
        self.mean_stats = np.abs(np.mean(psi[skipind:,:],axis=0))
        self.std_stats = np.abs(np.std(psi[skipind:,:],axis=0))
        self.mean_stats_orientations = np.mean(self.orientations[skipind:,:],axis=0)
        self.std_stats_orientations = np.std(self.orientations[skipind:,:],axis=0)
        if plot_results==True:
            if ax is None:
                fig = plt.figure(figsize=(7, 7))
                ax = fig.add_subplot(1,1,1)
            print ('Mean interfacial length = {m}+/-{st}'.format(m=self.mean_stats[0],st=self.std_stats[0]))
            if (orientations==True):
                ax.bar(np.arange(self.smax+1)[1:],self.mean_stats_orientations[1:],width=0.2,yerr=self.std_stats_orientations[1:],**kwargs)
            else:
                yerr = 0 if coherence else self.std_stats[1:] 
                ax.bar(np.arange(self.smax+1)[1:],self.mean_stats[1:],width=0.2,yerr=yerr,**kwargs)
            #ax.set_ylim(0,1)
            ax.set_xlabel('Structure metrics $q_m$',fontsize=14)
            return ax
        else:
            return self.mean_stats,self.std_stats
        
    def draw_polygon(self, resolution, polygon_ind, shape, shift_vec=[0,0]):
            r"""
            Draw a given polygon of ``self.polygons``. Creates a two-phase medium such that ``I(polygon) = 1`` and ``I(~polygon) = 0``.

            Parameters
            ----------
            resolution : float
                Resolution of the output image. Note that
                :math:`\text{shape}_i \geq \frac{\max_k(\mathbf{r}_{k,i} + \mathbf{s})}{\text{resolution}}`,
                where :math:`\mathbf{r}_{k,i}` are the coordinates of the polygon vertices and :math:`\mathbf{s}` is the ``shift_vec``.
                Otherwise, the polygon may not fit within the specified shape.

            polygon_ind : int or list of int
                Index or indices of the polygon(s) to be drawn from ``self.polygons``.

            shape : tuple of int
                Defines the shape of the output image e.g. ``(512, 512)``. Passed to :func:`skimage.draw.polygon`.

            shift_vec : list of int, default: ``[0,0]``
                2D vector by which to shift the polygon coordinates.

            Returns
            -------
            label_img : ~numpy.ndarray of int
                Binary image of shape ``shape`` with the drawn polygon(s). Pixels inside the polygon(s) are ``1``, and outside are ``0``.
            """
            self._require_discrete('draw_polygon')
            label_img = np.zeros(shape, dtype=np.int32)
            if type(polygon_ind) == int:
                polygon = np.asarray(self.polygons[polygon_ind]).squeeze() + shift_vec
                rr, cc = draw.polygon( (polygon[:, 0] )/resolution, (polygon[:, 1] ) /resolution, shape=shape)
                label_img[rr, cc] = 1
            else:
                for i in range(len(polygon_ind)):
                    polygon = np.asarray(self.polygons[polygon_ind[i]]).squeeze() + shift_vec
                    rr, cc = draw.polygon( (polygon[:, 0] )/resolution, (polygon[:, 1] ) /resolution, shape=shape)
                    label_img[rr, cc] = 1
            return label_img