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

def angular_average(data,dkx):
    """
    1D-Angular average of any object in real or reciprocal space. Can be used for Phase,Point,Texture distribution. 
    Should be of the form data[0],data[1],.., = mapping quantites (real space or reciprocal space) and data[-1]=quantity to be averaged

    Parameters
    ----------
    
    data : numpy.Ndarray
        Averaging dataset of the form N x Ndarray
    dkx : float
        Resolution for averaging 
    
    Returns
    -------
    data_avg : 2xN array
        Averaged quantity where 1st column is the mappable and 2nd column is angular averaged quantity. 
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
    # keep every ring, including the last one up to nkx*dkx (B13: it used to be dropped)
    data_avg=np.zeros((len(k1dbins)-1,2))
    data_avg[:,0]=S_kk
    data_avg[:,1]=S_ks
    return data_avg
    
def fwhm_and_H(array, hud_class=False, pad=1, roi=20, q_ind_max=None, fwhm=True,
               smooth=False, smooth_window=5, peak_factor=0.5, fit_param=False,
               q_fit_max=None, q_fit_frac=0.45, peak_prominence=0.10, median_window=5):
    """
    Full-width at half-maximum (FWHM) and hyperuniformity index H of a 1D spectral density or structure factor. Intended for hyperuniform disordered (HuD) processes. 
    The input is the radially averaged reciprocal-space data, typically produced by ``angular_average()``.
 
    The small-``q`` data are fitted to ``X(q) = S0 + A q**alpha``, and the hyperuniformity index is the dimensionless ratio ``H = S0 / X(q_peak)``,
    where ``S0`` is the fitted residual level at zero wavevector and ``X(q_peak)`` is the height of the first dominant structural peak. Smaller H means long-wavelength density fluctuations are more strongly suppressed.
 
    Because ``X`` is a power spectrum, ``X(0)`` cannot be negative. The fit leaves ``S0`` free in sign so that it converges to a well-defined optimum,
    and the physical constraint is then applied to the result: if the fit returns ``S0 <= 0``, the sample's ``X(0)`` lies below what this measurement can resolve and H is reported as exactly 0. 
 
    The exponent ``alpha`` of the same fit classifies the hyperuniformity: greater than 1 is class I, equal to 1 class II, between 0 and 1 class III.
    Because H and ``alpha`` come from a single fit they are always mutually consistent. Anti-hyperuniform samples (``alpha`` below 0) cannot be
    identified by this model, since ``q**alpha`` becomes degenerate with ``S0`` as alpha approaches 0.
 
    By default the small-``q`` fit window is chosen automatically as ``q < q_fit_frac * q_peak``, so it scales with the structure itself and is
    independent of the FFT grid. This is what keeps H and ``alpha`` reliable without per-dataset tuning: the window always covers the small-``q``
    regime and always stops before the data start climbing toward the peak.
 
    The FWHM is the width of the first dominant peak at half its height and measures how ordered the structure is: a narrower peak means longer-ranged
    positional correlations. It carries units of ``q``, so when comparing structures with different characteristic length scales use the dimensionless ratio ``fwhm / q_peak``.
 
    Parameters
    ----------
    array : (N, 2) ndarray
        Spectral density or structure factor. Column 0 is ``q``, column 1 is ``X(q)`` or ``S(q)``.
    hud_class : bool, optional
        If True, additionally return ``A`` and ``alpha`` from the small-``q``
        fit alongside H. No extra fitting is performed. Default is False.
    pad : int, optional
        Number of leading q bins to skip, i.e. the points closest to ``q = 0``, where the angular average is least reliable. Forced to at least 1,
        since ``q = 0`` cannot enter a power-law fit. Default is 1.
    roi : int, optional
        Half-width, in samples, of the window around the peak searched for the half-maximum crossings. Default is 20.
    q_ind_max : int or None, optional
        Index of the small-``q`` fit window, so the fit uses``array[pad:q_ind_max]``. 
        Overrides ``q_fit_frac``. An index window is tied to the FFT grid, so the same sample at a different image size gives a different window; 
        prefer the default automatic window or ``q_fit_max``. Default is None.
    fwhm : bool, optional
        If True, prepend the FWHM to the returned array. Default is True.
    smooth : bool, optional
        Apply a moving-average filter to the small-``q`` data before fitting. Affects the fit only, not the peak search or the FWHM. Default is False.
    smooth_window : int, optional
        Width of the moving-average filter in samples. Default is 5.
    peak_factor : float, optional
        Fraction of the peak height defining the width level. ``0.5`` gives the FWHM; ``1 / e**2`` gives the ``1/e**2`` width. Default is 0.5.
    fit_param : bool, optional
        Print the fitted parameters, H and its resolution. Default is False.
    q_fit_max : float or None, optional
        Upper limit of the small-``q`` fit window in physical ``q`` units. Overrides both ``q_ind_max`` and ``q_fit_frac``. Default is None.
    q_fit_frac : float, optional
        Automatic fit window, as a fraction of ``q_peak``. Used when neither ``q_fit_max`` nor ``q_ind_max`` is given. 
        Values near 0.45 are the sweet spot: wider windows reach into the rise toward the peak and bias ``alpha`` upward, narrower ones leave too few points and let noise drive ``S0`` negative. Default is 0.45.
    peak_prominence : float, optional
        Minimum prominence of the structural peak, as a fraction of the data range, used to locate the first dominant peak. Default is 0.10.
    median_window : int, optional
        Kernel of the median filter applied to a working copy of ``X`` for peak location only. Makes the peak search immune to isolated noisy bins at
        high ``q``, which are common in angular averages where few pixels contribute. Must be odd. Default is 5.
 
    Returns
    -------
    ndarray or float
        The contents depend on ``fwhm`` and ``hud_class``:
 
        - ``fwhm=True,  hud_class=False`` : ``[fwhm, H]``
        - ``fwhm=True,  hud_class=True``  : ``[fwhm, H, A, alpha]``
        - ``fwhm=False, hud_class=False`` : ``H``, as a float
        - ``fwhm=False, hud_class=True``  : ``[H, A, alpha]``
 
        ``fwhm`` is NaN only if the peak sample itself does not reach the
        half-maximum level. H is never negative.

    References
    ----------
    .. [1] S. Torquato, "Hyperuniform states of matter", Physics Reports 745, 1-95 (2018), section 11.1.6.
    .. [2] S. Torquato, "Structural characterization of many-particle systems on approach to hyperuniform states", Phys. Rev. E 103, 052126 (2021).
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

def tau(array, spectrum_type='Sq', pad=0 , dim = 2, q_max=None,pre_factor=1,**kwargs):
    """
    Computes the order metric \tau from an angular-averaged Structure Factor or Spectral Density. Quantifies translational order in the system.

    Parameters
    ----------
    array : 2xN array
        1D spectral density or structure factor. Could be passed from angular_average() or separately. 
    
    spectrum_type : str
        Possible values : 'sq' for structure factor and 'xq' for spectral density

    pad : int
        M pixels to be ignored from q=0. Default : 0
    
    dim : int
        Dimensions of the original distribution

    q_max : float
        Maximum q until which the summation must be carried out. Default : taken from Sq/Xq data

    pre_factor : float
        Normalization for the metric. Default : 1
    
    Returns
    -------
    tau : float
        translational order metric tau 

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
        h_tilde = X
        norm_prefactor = 1.0
    omega_d = 2.0 * np.pi ** (dim / 2.0) / sps.gamma(dim / 2.0)
    integrand = (np.abs(h_tilde) ** 2) * (q ** (dim - 1))
    radial_integral = np.trapezoid(integrand, q)
    q_integral = radial_integral * omega_d
    tau = pre_factor * norm_prefactor * q_integral
    return tau
    
def dmean_from_qpeak(array,factor=np.sqrt(3)/2):
    """
    Estimate mean inter- pore/object distance `dmean` from characteristic peak in the reciprocal space.
    
    
    Parameters
    ----------
    array : 2xN array
        1D spectral density. Could be passed from angular_average() or separately. 

    factor : float
        Factor by which the 2pi/q0 should be scaled to get dmean.
        If the peak is at q0, factor = 1 represents system closer to square lattice and (sqrt(3)/2) closest to hexagonal lattice.

    Returns
    -------
    dmean : float
        Mean center to center distance of objects/pores.
        
    """
    array = array[(np.isnan(array)==False)[:,0]]
    max_value = np.max(array[:,1])
    index = np.where(array[:,1]==max_value)[0]
    q_peak = array[:,0][index]
    dmean = factor * (2*np.pi/q_peak)
    return dmean

def SphericalContactDistribution(image, resolution, r_max=None, n_r=None,edge_correction=True):
    r"""
    Spherical contact distribution :math:`H(r)` of the pore phase of a porous medium. Relevant only for PhaseDistribution.

    For each :math:`r \geq 0`, :math:`H(r)` is the probability that the minimum distance
    from a uniformly random point of the pore phase to the solid phase is at most
    :math:`r`. It increases monotonically from 0 to 1, and its derivative
    :math:`\mathrm{d}H/\mathrm{d}r` is the pore-size density.

    Computed from a single Euclidean distance transform: :math:`H(r)` is the empirical CDF of the pore-to-solid distance. 

    Parameters
    ----------
    image : numpy.ndarray
        Image data (2D or 3D). The pore phase is ``image == 0``; anything non-zero is solid, so 0/1, boolean and 0/255 images all work.

    resolution : float or sequence of float
        Physical size of a pixel/voxel. Pass a sequence of length ``image.ndim`` for anisotropic voxels; distances are then measured in physical units along each axis.

    r_max : float, default: largest pore-to-solid distance in the image
        Largest radius evaluated, in the same units as ``resolution``.

    n_r : int, optional
        Number of radii sampled between 0 and ``r_max``. If None, radii are spaced by one voxel. 
        The distance transform is continuous, so :math:`H(r)` can be sampled as finely as wanted at no extra cost.

    edge_correction : bool, default: ``True``
        Restrict the sample to pore voxels at least ``r_max`` from the image border (minus sampling). 

    Returns
    -------
    r, H(r) : numpy.ndarray
        Array of shape ``(N, 2)``. First column is the radius, second is :math:`H(r)`.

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
    Cluster statistics of one phase describing how many clusters, how much of the phase is in the largest one, and whether that phase spans the domain along each axis.
 
    Parameters
    ----------
    image : ndarray
        Two-phase image (2D or 3D).
    phase : int, default: ``0``
        Value identifying the phase to analyse. 0 is the pore phase by convention.
    connectivity : int, default: ``1``
        1 for face connectivity (4 neighbours in 2D, 6 in 3D), 2 for face + corners (8 neighbours in 2D, 26 in 3D).
 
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
    Euler characteristic per unit area from local 2x2 configurations (Gray's corner count). 2D only. Used in Morphology.minkowski.

    Unlike chi itself this is a property of the MATERIAL, not of the window: 
    a stripe severed by the image border creates no corner, so there is no truncation bias. 

    Parameters
    ----------
    
    mask : ndarray
        Image of 0s and 1s. 
    
    resolution : float
        Resolution in microns
    
    periodic : bool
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
    Euler characteristic of the cubical complex on pixel/voxel centres (face connectivity). Exact integer, 2D and 3D. Used in Morphology.minkowski.

    Parameters
    ----------

    mask : ndarray
        Image of 0s and 1s. 
    
    periodic : bool
        If the image is periodic or not.

    Returns
    -------
    euler_characteristic : float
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
    Total interface: length in 2D (marching squares), area in 3D (marching cubes). Also returns ``int kappa ds`` in 2D (NaN in 3D).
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

def rho_analytic(h,param,option=['gaussian','hyperbolic','cosine','sinc','exponential','stable','spherical']):
    """
    Analytic functions for correlation functions. Can be used to generate a gaussian random field which can then be used for a texture or a microstructure.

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
        'sinc': sinc,
        'exponential': exponential,
        'stable': stable,
        'spherical': spherical
    }

    if option not in rho_functions:
        raise ValueError(f"Unknown option '{option}'. Valid options are: {list(rho_functions.keys())}")

    return rho_functions[option](param,h)

def Sq_analytic(q,dmean,param,option=['ginibre','fourier_dual_ocp','hermite_gaussian','anti_hud']):
    """
    Analytic functions for structure factor. Can be used to generate a point distribution with prescribed S(q) using tostada.Optimization.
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

def RSA_distribution_function(x,mean,var,scale=1):
    """
    Decides the sticking probability of a particle based on distance-dependent thinning rule of Random Sequential Adsorption process.
    """
    return np.piecewise(x,[x<mean,x>=mean],[lambda x: scale*np.exp(-(x-mean)**2/(2*var**2)),lambda x: scale*1])
        

def MaternIII_distribution_function(x, alpha, beta=None):
    """
    Decides the sticking probability of a particle based on distance-dependent thinning rule of soft-core Matern type III process. 
    If beta=None, assumes beta=alpha (hard-core process)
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
    """
    Hard-sphere Yukawa potential function (DLVO). 

    Parameters
    ----------
    x : float or ndarray  
        Distance of the particle-pair. 
    eps : float
        Strength of the interaction.
    R1 : float
        Diameter of particle 1
    R2 : float 
        Diameter of particle 2
    kappa : float
        Inverse screening length of the interaction. For long-range interactions, kappa should be small (1/kappa is longer)
    r_c : float
        Critical length beyond which the distances are ignored
 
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

    pos :  float or ndarray
        Position of the particle
    
    A : float
        Strength of the trapping potential
    
    r0 : float 
        Position along the axis where potential is minimum.

    axis : int
        Axis along which the potential is applied. Axis=0 for x-direction, 1 for y-direction and 2 for z-direction. Default : z-direction.
    
    """
    coord = pos[axis]
    return 0.5 * A * (coord-r0)**2

def inverse_power_potential(x, eps, sigma, n, r_c):
    """
    Inverse-power-law repulsion, eps*(sigma/r)^n, cut and shifted to zero at r_c.
 
    A one-parameter family spanning most of the soft-repulsive reference systems
    used in hyperuniformity studies: n=1 is the Coulomb one-component plasma,
    n=3 the dipolar interaction, n=6 the van der Waals repulsion, and large n
    approaches hard spheres.
 
    Parameters
    ----------
    x : float or ndarray
        Distance of the particle-pair.
    eps : float
        Strength of the interaction.
    sigma : float
        Length scale of the interaction, typically the particle diameter.
    n : float
        Exponent of the power law. Larger n is a harder interaction.
    r_c : float
        Critical length beyond which the distances are ignored.
    """
    x = np.asarray(x, dtype=float)
    u = eps * np.power(sigma / np.where(x > 0, x, 1e-12), n)
    return np.where(x < r_c, u - eps * (sigma / r_c) ** n, 0.0)
 
def wca_potential(x, eps, sigma):
    """
    Weeks-Chandler-Andersen potential: the Lennard-Jones core cut and shifted at
    its minimum, so the interaction is purely repulsive and continuous. The
    standard reference fluid, i.e. what disorder looks like with no attraction
    and no long-range correlation. The range is fixed at 2**(1/6)*sigma.
 
    Parameters
    ----------
    x : float or ndarray
        Distance of the particle-pair.
    eps : float
        Strength of the interaction.
    sigma : float
        Length scale of the interaction, typically the particle diameter.
    """
    x = np.asarray(x, dtype=float)
    r_c = 2.0 ** (1.0 / 6.0) * sigma
    s6 = np.power(sigma / np.where(x > 0, x, 1e-12), 6)
    return np.where(x < r_c, 4.0 * eps * (s6 ** 2 - s6) + eps, 0.0)
 
def hertzian_potential(x, eps, sigma):
    """
    Hertzian contact repulsion, eps*(1-r/sigma)^(5/2) for overlapping particles
    and zero beyond contact. The finite-energy soft-sphere model of the jamming
    community (foams, emulsions, soft colloids), and the other classic route to
    near-hyperuniform configurations.
 
    Parameters
    ----------
    x : float or ndarray
        Distance of the particle-pair.
    eps : float
        Strength of the interaction at full overlap.
    sigma : float
        Contact distance, i.e. the sum of the two particle radii.
    """
    x = np.asarray(x, dtype=float)
    return np.where(x < sigma, eps * np.power(np.clip(1.0 - x / sigma, 0.0, None), 2.5), 0.0)
 
def lennard_jones_potential(x, eps, sigma, r_c):
    """
    Lennard-Jones 12-6 potential, cut and shifted to zero at r_c. The attractive
    tail drives clustering and condensation, giving the non-hyperuniform
    counterpart to the purely repulsive potentials above.
 
    Parameters
    ----------
    x : float or ndarray
        Distance of the particle-pair.
    eps : float
        Depth of the potential well.
    sigma : float
        Distance at which the potential crosses zero.
    r_c : float
        Critical length beyond which the distances are ignored.
    """
    x = np.asarray(x, dtype=float)
    s6 = np.power(sigma / np.where(x > 0, x, 1e-12), 6)
    sc = np.power(sigma / r_c, 6)
    return np.where(x < r_c, 4.0 * eps * (s6 ** 2 - s6) - 4.0 * eps * (sc ** 2 - sc), 0.0)
 
def square_well_potential(x, eps, sigma, lam):
    """
    Hard core of diameter sigma with a square well of depth eps out to lam*sigma.
    The simplest short-range attraction, and a minimal model of depletion in a
    colloid-polymer mixture, where lam-1 plays the role of the polymer size.
    The discontinuity is harmless in Monte-Carlo, unlike in molecular dynamics.
 
    Parameters
    ----------
    x : float or ndarray
        Distance of the particle-pair.
    eps : float
        Depth of the well. Positive eps is an attraction.
    sigma : float
        Hard-core diameter. Pairs closer than this are rejected.
    lam : float
        Width of the well in units of sigma. Must be larger than 1.
    """
    x = np.asarray(x, dtype=float)
    return np.where(x < sigma, 1e10, np.where(x < lam * sigma, -eps, 0.0))
 
def tabulated_potential(r_table, u_table):
    """
    Turn a numerically known potential into a callable u(x) of the same shape as
    the analytic potentials above. Linearly interpolates (r_table, u_table) and
    returns zero beyond the end of the table.
 
    Use this for a potential that only exists as data: measured from an
    experiment, inverted from a pair correlation function, or obtained by
    transforming a reciprocal-space potential back to real space.
 
    Parameters
    ----------
    r_table : ndarray
        Monotonically increasing distances.
    u_table : ndarray
        Potential energy at each distance in r_table.
 
    Returns
    -------
    u : callable
        Function u(x) evaluating the tabulated potential at distances x.
    """
    r_table = np.asarray(r_table, dtype=float)
    u_table = np.asarray(u_table, dtype=float)
    def u(x):
        return np.interp(np.asarray(x, dtype=float), r_table, u_table,
                         left=u_table[0], right=0.0)
    return u

class Morphology:
    """
    Evaluate the morphological properties of the distribution. Discrete objects/voids are detected by first finding contours and later approximating each with a closed polygon.
    Can be used to obtain center-of-mass of each arbitrarily shaped object/void, their interfacial length (perimeter) and the shape descriptors capturing the local s-fold symmetries in the system. 
    ! Currently, only implemented/tested for 2D distributions. Future release will also have area and curvature of each object/void.

    Parameters
    ----------

    distribution : tostada.PhaseDistribution object
        Distribution for which the morphological parameters are to be evaluated. 
        Both `PointDistribution` and `PhaseDistribution` can create a `Morphology` object through a `get_morphological_parameters()` method.

    smax : int
        Maximum order until which the structure metrics are to be evaluated. For example, smax=6 captures q0, q1, ..., q6. 

    morphology_type : str
        Type of morphology present in the distribution. Object/pore-like or bincontinuous percolating like. Options are:
        'discrete' : discrete objects/pores. 
        'bicont' : bicontinuous spinodal/labyrinth like morphologies. 
        Default : 'discrete'
    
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
            self.minkowski = distribution.get_morphological_parameters_continuous(**kwargs)
    def morphology(self,**kwargs):
        polygons,positions,regionprops = self.distribution.get_morphological_parameters(**kwargs)
        psi,orientations,n_coord = self.structure_metrics(polygons)
        return positions, polygons, psi, orientations, n_coord, regionprops
    
    @staticmethod
    def polygon_normals_and_lengths(polygon):
        """
        Quantifies the interface (boundary in 1D) of a polygon by evaluating the length of each segment and the angle its corresponding normal makes with the horizontal axis.
        This is used in `structure_metrics` to decompose the obtained quantity into irreducible representation of the rotation group.

        Parameters
        ----------

        polygon : N x 2 array
            Array of points comprising the input polygon. If using a `PhaseDistribution`, this can be the shape of detected objects/pores.

        Returns
        -------

        out : N x 2 array
            Array where the zeroth column contains length of each edge and first column are the outward normal angles in radians.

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
            
    def structure_metrics(self,polygons,complex=False):
        """
        Evaluates the normalized Minkowski Structure Metrics for each object/void in the PhaseDistribution. 
        Each structure metric q0,q1,...,qs qualitatively captures the s-fold symmetry. For more details, see https://morphometry.org/theory/anisotropy-analysis-by-imt. 

        Returns
        -------

        psi : M x smax array
            Minkowski structure metrics up till the order `smax` for each M polygons. psi[:,0] contains perimeter of each polygon.
        """
        self._require_discrete('structure_metrics')
        s = np.arange(self.smax+1)
        num_poly = len(polygons)
        psi = np.zeros([num_poly,s.shape[0]]) if complex==False else np.zeros([num_poly,s.shape[0]],dtype=np.complex64)
        thetas = np.zeros([num_poly,s.shape[0]])
        n_coordination = np.zeros(num_poly)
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

    def misorientation_angles(self, k_neighbors=6, target=np.pi/3, is_periodic=False,Lx=None,Ly=None):
        """
        Computes the mean angle of displacement for the given PointDistribution or PhaseDistribution. Can be used to study grain-boundaries in the system.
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

    def get_local_properties(self,options=['area','euler_number','orientation','eccentricity','perimeter']):
        """
        Gives the local properties of each detected region. Essentially a wrapper around skimage's regionprop.

        Parameters
        ----------
        options : str
            Quantity that needs to be evaluated for each detected morphological object. Possible options are:
                area : area of each object
                euler number : connectivity of the objects
                eccentricity : anisotropy of the objects
                perimeter : perimeter of the objects

        Returns
        -------
        prop_array : M x 1 array
            Array of M scalar values for each detected object. 
        """
        self._require_discrete('get_local_properties')
        prop_array = np.array([getattr(p,options) for p in self.properties])
        return prop_array

    def get_morphology_stats(self,ax=None,skipind=1,orientations=False,plot_results=True,coherence=False,**kwargs):
        """
        Morphological statistics of the detected shapes. Takes mean and standard deviation of each Minkowski structure metrics and plots a bar chart for summary.
        The mean and standard deviation are later accesible as `.mean_stats` and `.std_stats`, respectively.

        Parameters
        ----------

        skipind : int
            Number of initial polygons to be skipped (first one or two are generally the simulation domain itself)

        orientations : bool
            If True, plots the orientation statistics
        
        coherence : bool
            If True, uses complex psi to compute statistics for coherency. If False, uses abs(psi) and computes simple cell statistics. Default : False

        Returns
        -------

        ax : matplotlib.axes, optional
            Matplotlib axes containing the detected polygons. Can be used to combine several plots. If not provided, creates a new figure.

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
        
    def draw_polygon(self,resolution,polygon_ind, shape, shift_vec=[0,0]):
            """
            Draw a given polygon detected by the self.polygons. Creates a two-phase media such that I(polygon) = 1 and I(~polygon) = 0.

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

def symmetric_bound(KX, KY, T, L, W=None):
    r"""
    Lower bound of the target term phi_S when S(-q) = S(q) holds (no weights or real weights).

    For a pair of prescribed vectors +-q, (S - T(q))^2 + (S - T(-q))^2 is smallest at S = (T(q) + T(-q))/2, so
    phi_S >= phi_min = mean(((T(q) - T(-q))/2)^2), averaged with the ROI weights W. Vectors whose partner -q is not
    prescribed do not contribute (S(-q) is free there). Complex weights can break S(-q) = S(q) and go below this bound.

    Parameters
    ----------
    KX, KY, T : 1D arrays
        ROI vectors and target (e.g. ``opt.KX_roi``, ``opt.KY_roi``, ``opt.T_roi``).
    L : float
        Box length; the vectors lie on the grid 2 pi / L * (n_x, n_y).
    W : 1D array, optional
        ROI weights (``opt.W_roi``). Default : all equal.

    Returns
    -------
    phi_min : float
    T_sym : ndarray
        Symmetrised target (T(q) + T(-q))/2 (T(q) where -q is not prescribed).
    unpaired : int
        Number of vectors without a prescribed partner.
    """
    kx = np.asarray(KX, float)
    ky = np.asarray(KY, float)
    t = np.asarray(T, float)
    w = np.ones_like(t) if W is None else np.asarray(W, float)
    dq = 2*np.pi/L
    ix = np.rint(kx/dq).astype(int)
    iy = np.rint(ky/dq).astype(int)
    index = {(a, b): i for i, (a, b) in enumerate(zip(ix, iy))}
    partner = np.array([index.get((-a, -b), -1) for a, b in zip(ix, iy)])
    t_minus = np.where(partner >= 0, t[partner], t)
    phi_min = float(np.sum(w*((t - t_minus)/2)**2)/np.sum(w))
    return phi_min, (t + t_minus)/2, int(np.sum(partner < 0))


def ring_mean(values, k, edges, mask=None):
    """
    Mean of ``values`` over rings edges[i] < k <= edges[i+1], using only the vectors selected by ``mask``.
    Unlike angular_average (which works on a full grid), this works on any list of vectors, e.g. only the prescribed ones of a ROI.

    Parameters
    ----------
    values, k : 1D arrays
        One value and one |q| per vector.
    edges : 1D array
        Ring edges.
    mask : 1D bool array, optional
        Vectors to include. Default : all.

    Returns
    -------
    ndarray (len(edges) - 1,)
        Ring means; NaN for empty rings.
    """
    values = np.asarray(values)
    k = np.asarray(k)
    mask = np.ones(k.shape, bool) if mask is None else np.asarray(mask, bool)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = mask & (k > lo) & (k <= hi)
        out.append(values[sel].mean() if np.any(sel) else np.nan)
    return np.array(out)
