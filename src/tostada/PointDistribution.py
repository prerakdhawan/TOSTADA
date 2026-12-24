import numpy as np
from tostada.PhaseDistribution import PhaseDistribution
import tostada.Statistics as stats
from tostada.Statistics import Morphology
import jax
import jax.numpy as jnp
import scipy.special as ss
from skimage.morphology import disk,ball,binary_dilation
from scipy.spatial import cKDTree
from skimage.draw import line,polygon
from scipy.spatial import Voronoi
import pickle
from skimage import measure, draw
from matplotlib.path import Path
import warnings

try:
    import cupy as cp
    from cupyx.scipy.ndimage import binary_erosion
    cp.asarray([0])
    GPU_ENABLED = True
    def asnumpy(x):
        return cp.asnumpy(x)
    
except Exception as e:
    GPU_ENABLED = False
    import numpy as cp
    from scipy.ndimage import binary_erosion
    def asnumpy(x):
        return x
    
class PointDistribution:
    """
    Create a point distribution object from given particle/pore positions in 2D/3D.

    Parameters
    ----------
    positions : ~numpy.ndarray
        Array of shape ``(N, 2)`` for 2D or ``(N, 3)`` for 3D, where ``N`` is the number of particles.
        Positions of particles in a 2D or 3D box.

    diameter : float
        Diameter of each particle.

    BoxSize : float or list of float
        Size of the computational domain along each axis as ``[Lx, Ly, Lz]``. For 2D, ``[Lx, Ly]`` is sufficient.
        A float is used for all axes. Whether the instance is 2D or 3D follows from the z-values of ``positions``.

    weights : ~numpy.ndarray, default: None
        Real or complex weight per particle, of shape ``(N,)``. Used for the structure factor and pair correlations.

    Attributes
    ----------
    is_3D : bool
        True if the positions have more than one distinct z-value.

    ndim : int
        Number of dimensions (2 or 3).

    Lx : float
        Extent of the point arrangement along each axis.

    Ly : float
        Extent of the point arrangement along each axis.

    Lz : float
        Extent of the point arrangement along each axis.

    totalparticles : int
        Total number of particles.

    particledensity : float
        Number of particles per area (2D) or volume (3D).

    dmean : float
        Mean inter-particle distance.
    """
    def __init__(self, positions, diameter, BoxSize, weights=None):
        self.positions = positions
        if (self.positions.shape[1]==2):
            self.positions = np.hstack([self.positions,np.zeros(self.positions.shape[0])[:,None]])
        self.diameter = diameter
        self.BoxSize = BoxSize 
        self.is_3D = np.unique(self.positions[:,2]).shape[0]>1
        self.ndim = 2*np.logical_not(self.is_3D) + 3*self.is_3D
        if (np.isscalar(self.BoxSize)==True):
            self.BoxSize = [self.BoxSize,self.BoxSize,self.is_3D*self.BoxSize]
        elif (len(self.BoxSize)==2):
            self.BoxSize = [self.BoxSize[0],self.BoxSize[1],0]
        self.Lx = np.max(self.positions[:,0]) - np.min(self.positions[:,0]) #may not be equal to BoxSize
        self.Ly = np.max(self.positions[:,1]) - np.min(self.positions[:,1]) #may not be equal to BoxSize
        self.Lz = np.max(self.positions[:,2]) - np.min(self.positions[:,2]) #will be zero if is_3D=False
        self.totalparticles = self.positions.shape[0]
        self.particledensity = self.totalparticles / (self.BoxSize[0]*self.BoxSize[1]*self.BoxSize[2]**self.is_3D)  
        self.dmean = 1/np.power(self.particledensity,1/self.ndim) #mean inter-particle distance
        self.weights = weights 

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("weights", None)

    def build_tree(self, is_periodic=True, z_periodicity = False):
        r"""
        Build a k-d tree for nearest-neighbor queries of the given positions in 2D/3D with/without periodic boundaries.

        Parameters
        ----------
        is_periodic : bool, default: True
            Should the tree assume periodic boundaries. Note: Creating a periodic tree does not imply the point distribution will obey
            the periodic condition as it is process-dependent.

        z_periodicity : bool, default: False
            Should the system obey periodic boundaries along z-direction. Note: A 3D object need not necessarily obey this,
            as the system may have a finite thickness along this dimension.

        Returns
        -------
        tree : ~scipy.spatial.cKDTree
            The constructed k-d tree.

        positions : ~numpy.ndarray
            The positions used to build the tree, with shape ``(N, 2)`` for 2D or ``(N, 3)`` for 3D.
        """
        #TODO: is_periodic=True (default) fails. 2D: ValueError (boxsize has 3 entries, data 2 columns). 3D: ValueError for centered positions (negative values).
        positions = self.positions[:,:3] if self.is_3D else self.positions[:,:2]
        if (is_periodic):
            tree = cKDTree(positions, boxsize=[self.BoxSize[0],self.BoxSize[1],self.BoxSize[2]*z_periodicity])
        else:
            tree = cKDTree(positions)
        return tree, positions 

    def save(self, filename):
        """
        Save all the properties of the PointDistribution in a pickled state.

        Parameters
        ----------
        filename : str
            Name of the file to be saved. The extension of the file need not be mentioned.
        """
        with open(filename+'.pkl', 'wb') as f:
            pickle.dump(self,f)
        print ('File saved with filename {f}'.format(f=filename+'.pkl'))

    @staticmethod
    def load(filename):
        """
        Load an instance of the saved PointDistribution created from :meth:`~tostada.PointDistribution.PointDistribution.save`.

        Parameters
        ----------
        filename : str
            Name of the file to be loaded, without the extension ``.pkl``.

        Returns
        -------
        PointDistribution : :class:`~tostada.PointDistribution.PointDistribution`
            The loaded object.
        """
        with open(filename+'.pkl', 'rb') as f:
            A = pickle.load(f)
            print ('File loaded with filename {f}'.format(f=filename+'.pkl'))
        return A 

    def number_variance(self, R_list, n_windows=2000, seed=0, is_periodic=False, origin=None):
        r"""
        Number variance :math:`\sigma^2_N(R)`: the variance of the point count inside a spherical window of radius :math:`R` placed
        randomly.

        In :math:`d` dimensions :math:`\sigma^2_N \sim R^d` for a Poisson pattern and
        :math:`\sim R^{d-1}` for a class I hyperuniform one.

        Parameters
        ----------
        R_list : ~numpy.ndarray
            Window radii, a float or an array of shape ``(n,)``. With ``is_periodic=False`` keep these below about ``L/4``: the region
            available for window centers is ``(L - 2R)**ndim``, so it vanishes as R approaches ``L/2`` and the variance becomes noise.

        n_windows : int, default: 2000
            Windows sampled per radius.

        seed : int, default: 0
            Seed for window placement.

        is_periodic : bool, default: False
            If ``True``, windows are placed anywhere and counted under the minimum-image convention, which uses the whole box at every R
            and allows R up to ``L/2``.

        origin : sequence of float, optional
            Lower corner of the domain, of length ``ndim``. Defaults to the minimum coordinate present,
            so points on ``[-L/2, L/2]`` work without translation.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(len(R_list), 2)``. Column 0 is :math:`R`, column 1 is :math:`\sigma^2_N(R)`.
            Radii too large for the box return ``NaN``.
        """
        rng = np.random.default_rng(seed)
        pos = np.asarray(self.positions, dtype=float)
        keep = pos.max(axis=0) - pos.min(axis=0) > 0 
        if not keep.all():
            warnings.warn("dropping {} constant coordinate column(s); treating the data "
                        "as {}D.".format(int((~keep).sum()), int(keep.sum())), RuntimeWarning)
            pos = pos[:, keep]
        d = pos.shape[1]
        L = np.broadcast_to(np.asarray(self.BoxSize, dtype=float).ravel()[:d], (d,))
        lo = pos.min(axis=0) if origin is None else np.asarray(origin, float) 

        out = []
        for R in np.atleast_1d(R_list):
            if R <= 0 or np.any(2*R > L):
                out.append(np.nan); continue
            if is_periodic:
                c = rng.uniform(lo, lo + L, size=(n_windows, d))
                cnt = []
                for ci in c:
                    dd = np.abs(pos - ci)
                    dd = np.minimum(dd, L - dd)         # minimum image
                    cnt.append(np.count_nonzero(np.sum(dd**2, axis=1) <= R*R))
            else:
                c = rng.uniform(lo + R, lo + L - R, size=(n_windows, d))
                cnt = [np.count_nonzero(np.sum((pos - ci)**2, axis=1) <= R*R) for ci in c]
            out.append(np.var(cnt))
        return np.c_[np.atleast_1d(R_list), out]

    def ReciprocalSpace(self,kmax,dkx=None,**kwargs):
        r"""
        Computes the reciprocal space response of the given weighted/un-weighted point distribution. For details,
        refer to :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`.
        Similar to :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace()` in
        :class:`~tostada.PhaseDistribution.PhaseDistribution`.

        Parameters
        ----------
        kmax : float
            Maximum wave number along each axis for the :math:`\tilde{S}(q)` computation.

        dkx : float, default: ``2*np.pi/self.BoxSize[0]``
            Resolution for averaging, see :func:`~tostada.Statistics.angular_average`.

        **kwargs : dict, optional
            Additional argument passed to :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom()`:

            - ``batch_size_fac`` (int, default: ``100``)

        Returns
        -------
        Sq : jax.Array
            Array of shape ``(3, n_qy, 2*n_qx - 1)`` in 2D or ``(4, n_qy, 2*n_qx - 1, n_qz)`` in 3D,
            see :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`.
            Structure factor (2D or 3D) along with its wave vectors.

        Sq_averaged : ~numpy.ndarray
            Array of shape ``(n_q, 2)``, where ``n_q`` is the number of non-empty radial bins. First column: q,
            second column: angular average of :math:`\tilde{S}(q)`. Angular-average of the structure factor computed in Statistics.py.
        """
        dkx=2*np.pi/self.BoxSize[0] if dkx==None else dkx
        batch_size_fac=kwargs.get('batch_size_fac',100)
        self.Sq = self.Sk_jax_custom(kmax=kmax,batch_size_fac=batch_size_fac)
        self.Sq_averaged = stats.angular_average(self.Sq,dkx)
        self.Sq_averaged = self.Sq_averaged[~np.isnan(self.Sq_averaged).any(axis=1)] #removes nan elements
        return self.Sq,self.Sq_averaged
    
    def RealSpaceCorrelations(self,dr=None,custom_pos=None, r_max=None, custom_bins=None, is_periodic=False):
        r"""
        Computes the real-space correlation function (pair correlation function :math:`G_2(\mathbf{r})`) and its angular average.
        For details, refer to :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        Parameters
        ----------
        dr : float, default: ``np.sqrt(2)*6*self.dmean/100``
            Bin width of the angular average, see :func:`~tostada.Statistics.angular_average`.
            It also sets the bin width of ``G2r``, see :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        custom_pos : ~numpy.ndarray, default: ``self.positions``
            Passed to :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        r_max : float, default: ``6 * self.dmean``
            Passed to :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        custom_bins : ~numpy.ndarray, optional
            Passed to :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        is_periodic : bool, default: False
            Passed to :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`.

        Returns
        -------
        G2r : jax.Array
            Array of shape ``(3, n_bins, n_bins)`` in 2D or ``(4, n_bins, n_bins, n_bins)`` in 3D.
            ``G2r[:-1]`` are the grids of the difference vector components (bin centers) and
            ``G2r[-1]`` is the pair correlation.

        G2r_averaged : ~numpy.ndarray
            Array of shape ``(n_r, 2)``, where ``n_r`` is the number of radial bins.
            First column: distance r, second column: angular average of :math:`G_2`. Empty bins are ``NaN``.
        """
        dr = np.sqrt(2)*6*self.dmean/100 if dr is None else dr
        self.G2r = self.Pair_correlation(dr=dr, custom_pos=custom_pos, r_max=r_max, custom_bins=custom_bins,is_periodic=is_periodic)
        self.G2r_averaged = stats.angular_average(self.G2r,dr)
        return self.G2r,self.G2r_averaged
    
    def Hyperuniformity_data(self,hud_class=False,kmax=80,dkx=None,pad=1,roi=20,fwhm=True,**kwargs):
        r"""
        Spectral width :math:`\Delta q` (FWHM) and hyperuniformity index H of the point distribution.

        Thin wrapper around :func:`~tostada.Statistics.fwhm_and_H`, which holds the full description of the estimator, its model
        and its limitations. This method recomputes the angularly averaged structure factor on every call, prints a summary,
        and returns the raw result.

        The hyperuniformity index is :math:`H = S_0 / \tilde{S}(q_\mathrm{peak})`,
        obtained by fitting :math:`\tilde{S}(q) = S_0 + A q^\alpha` to the small-``q`` data,
        where :math:`\tilde{S}(q_\mathrm{peak})` is the height of the first dominant structural peak. H is dimensionless
        and never negative: ``H = 0`` means the level at zero wave vector lies below what this measurement can resolve,
        **not** that the distribution is perfectly hyperuniform. Pass ``fit_param=True`` to print the resolution ``sigma_H`` alongside
        it, and quote the pair.

        Parameters
        ----------
        hud_class : bool, default: False
            If ``True``, also return the amplitude ``A`` and exponent ``alpha`` of
            the small-``q`` fit. :math:`\alpha` classifies the hyperuniformity:
            greater than 1 is class I, equal to 1 class II, between 0 and 1 class III.

        kmax : float, default: 80
            Largest wave number along each axis included in the reciprocal-space calculation.

        dkx : float, default: None
            Bin width of the angular average. Defaults to the fundamental mode of the simulation box, ``2*pi / BoxSize[0]``,
            which is also the smallest ``q`` any finite sample can report.

        pad : int, default: 1
            Number of leading q bins to skip, i.e. the points closest to
            ``q = 0``. Values below ``1`` are treated as ``1``.

        roi : int, default: 20
            Half-width, in samples, of the window around the structural peak
            searched for the half-maximum crossings.

        fwhm : bool, default: True
            If ``True``, prepend the spectral width to the returned array.

        **kwargs
            Forwarded to :func:`~tostada.Statistics.fwhm_and_H`. Recognized keys and their
            defaults here: ``q_ind_max`` (``None``), ``q_fit_max`` (``None``),
            ``q_fit_frac`` (``0.45``), ``smooth`` (``False``), ``smooth_window`` (``5``),
            ``peak_factor`` (``0.5``), ``fit_param`` (``False``).

            The small-``q`` fit window is chosen automatically as
            ``q < q_fit_frac * q_peak``, so it scales with the structure rather
            than with ``dkx`` and needs no per-dataset tuning. Override it with
            ``q_fit_max`` in physical ``q`` units, or with ``q_ind_max`` by
            index.

        Returns
        -------
        ~numpy.ndarray or float
            - ``fwhm=True,  hud_class=False``: ``[fwhm, H]``
            - ``fwhm=True,  hud_class=True``: ``[fwhm, H, A, alpha]``
            - ``fwhm=False, hud_class=False``: ``H``, as a float
            - ``fwhm=False, hud_class=True``: ``[H, A, alpha]``

        See Also
        --------
        :func:`~tostada.Statistics.fwhm_and_H` : the estimator, with its full documentation.
        ReciprocalSpace : computes and stores ``self.Sq_averaged``.

        Examples
        --------
        >>> fwhm, H = points.Hyperuniformity_data()
        >>> fwhm, H, A, alpha = points.Hyperuniformity_data(hud_class=True, fit_param=True)
        """
        #if not hasattr(self, 'Sq_averaged'):
        q_ind_max = kwargs.get('q_ind_max',None)
        smooth = kwargs.get('smooth',False)
        smooth_window = kwargs.get('smooth_window',5)
        peak_factor = kwargs.get('peak_factor',0.5)
        fit_param = kwargs.get('fit_param',False)
        q_fit_max = kwargs.get('q_fit_max',None)
        q_fit_frac = kwargs.get('q_fit_frac',0.45)
        dkx=2*np.pi/self.BoxSize[0] if dkx==None else dkx
        Sq, _ = self.ReciprocalSpace(kmax,dkx)
        Hdata = stats.fwhm_and_H(self.Sq_averaged,hud_class=hud_class,smooth=smooth,
                                 smooth_window=smooth_window,peak_factor=peak_factor,
                                 pad=pad,roi=roi,fwhm=fwhm,q_ind_max=q_ind_max,fit_param=fit_param, q_fit_max=q_fit_max,q_fit_frac=q_fit_frac)
        if (fwhm==True):
            print ('Spectral Width of the structural peak={p}'.format(p=Hdata[0]))
            print ('Hyperuniformity of the structure = {h}'.format(h=Hdata[1]))
        else:
            print ('Hyperuniformity of the structure = {h}'.format(h=Hdata[0] if hud_class==True else Hdata))
        if (hud_class==True):
            print ('HUD class with alpha={a}'.format(a=Hdata[-1]))
        return Hdata
    
    def translational_order_metric(self,kmax=80,q_threshold=None,dkx=None,pad=0,**kwargs):
        r"""
        Normalized translational order metric for the given point distribution. It quantifies "ordered-ness" in a system
        and vanishes for a Poisson point process. For crystalline, poly-crystalline type processes,
        it diverges in the thermodynamic limit.

        .. math::

            \tau = \frac{\Omega_d}{(2 \pi D)^d}\int^{q_\mathrm{max}} \left( \frac{\tilde{S}(q) - w}{\rho} \right)^2 q^{d-1} dq

        where :math:`\rho` is the particle density, :math:`D = \rho^{-1/d}` is the mean inter-particle distance,
        :math:`\Omega_d` is :math:`2\pi` in 2D and :math:`4\pi` in 3D, and :math:`w` is the mean squared weight (1 without weights).

        Here, :math:`\tau` is computed using the angular-averaged structure factor
        and since the integration is cut off, this metric is dependent on what is the largest :math:`q_{max}` used
        for computing :math:`\tilde{S}(q)` and what is the largest ``q_threshold`` used in numerical integration.

        Parameters
        ----------
        kmax : float, default: 80
            Maximum wave number along each axis for the :math:`\tilde{S}(q)` computation.

        q_threshold : float, default: None
            Largest q used for the summation (exclusive) in :func:`~tostada.Statistics.tau`. If ``None``,
            uses the maximum q in ``self.Sq_averaged``, therefore dependent on ``kmax``.

        dkx : float, default: None
            Bin width of the angular average. If ``None``, ``2*pi / BoxSize[0]`` is used.

        pad : int, default: 0
            ``M`` bins to be ignored from ``q=0``. Passed to :func:`~tostada.Statistics.tau`.

        **kwargs : dict, optional
            Additional argument passed to :func:`~tostada.Statistics.tau`:

            - ``pre_factor`` (float, default: ``1``)

        Returns
        -------
        tau : float
            Translational order metric :math:`\tau`
        """
        pre_factor = kwargs.get('pre_factor',1)
        dkx=2*np.pi/self.BoxSize[0] if dkx==None else dkx
        Sq, _ = self.ReciprocalSpace(kmax,dkx)
        q_threshold = np.nanmax(self.Sq_averaged[:,0]) if q_threshold is None else q_threshold
        #weights = np.ones(self.totalparticles)[:,None] if self.weights is None else np.array(self.weights)[:,None]
        if self.weights is None:  
            weights_re = np.ones((self.totalparticles, 1), dtype=np.float32)  
            weights_im = np.zeros((self.totalparticles, 1), dtype=np.float32)
        else:
            _w  = np.asarray(self.weights) 
            weights_re = np.real(_w).astype(np.float32)[:, None]  
            weights_im = np.imag(_w).astype(np.float32)[:, None] 
        weights_term = float(np.mean(weights_re**2 + weights_im**2))
        #weights_term = np.mean(weights**2)
        tau = stats.tau(self.Sq_averaged,spectrum_type='sq',pad=pad,dim=self.ndim,q_max = q_threshold, pre_factor=pre_factor, rho = self.particledensity,weights_term = weights_term)
        return tau
    
    def Dmean_from_q(self,factor=2/np.sqrt(3),kmax=100):
        r"""
        Calculate mean center-to-center distance of objects from structure factor :math:`\tilde{S}(q)`.
        See :func:`~tostada.Statistics.dmean_from_qpeak` for further details.

        Parameters
        ----------
        factor : float, default: ``2/np.sqrt(3)``
            Factor multiplying :math:`2 \pi / q_\text{peak}` to estimate the mean center-to-center distance.
            Passed to :func:`~tostada.Statistics.dmean_from_qpeak`, see its documentation for further details.

        kmax : float, default: 100
            Maximum wave number along each axis for the :math:`\tilde{S}(q)` computation.
            Is only used if :class:`~tostada.PointDistribution.PointDistribution` does not already have ``Sq_averaged`` computed.

        Returns
        -------
        Dmean : numpy.float32
            Mean center-to-center distance of objects.
        """
        if not hasattr(self, 'Sq_averaged'):
            Sq, _ = self.ReciprocalSpace(kmax=kmax)
        Dmean = stats.dmean_from_qpeak(self.Sq_averaged,factor=factor)
        print ('Mean center-to-center distance = {d}'.format(d=Dmean))
        return np.float32(Dmean)

    def get_morphological_parameters(self,**kwargs):
        r"""
        Compute morphological parameters (size and shape of the individual cells/pores) of the
        point distribution using Voronoi or Delaunay tessellation. Only for 2D.

        Parameters
        ----------
        **kwargs : dict, optional
            Keyword arguments:

            - ``method`` (str, default: ``'voronoi'``): Tessellation method (``'voronoi'`` or ``'delaunay'``).
            - ``pad`` (float, default: ``1``): Padding for the computation.
            - ``resolution`` (float, default: ``self.dmean / 20``): Resolution for the tessellation.
            - ``rad`` (int, default: ``2``): Wall thickness in pixels, see :meth:`Phaseobject_voronoi` and :meth:`Phaseobject_delaunay`.
            - ``level`` (float, default: ``0.05``): Level for contour finding.
            - ``tolerance`` (float, default: ``1``): Tolerance for polygon approximation - the maximum allowed deviation in pixel of the polygon from the original contour.

        Returns
        -------
        selected_polygons : list of ~numpy.ndarray
            Polygons of the cells, for ``'voronoi'`` one per particle.
            List of length ``N``, each polygon is an array of shape ``(n, 1, 2)``.

        positions : ~numpy.ndarray
            Array of shape ``(M, 2)`` containing the centroids of the cells. ``M`` can be smaller than the number of polygons ``N``.

        properties : ~numpy.ndarray
            Array of shape ``(M,)`` with ``RegionProperties`` objects (in pixel units), one per region. Properties e.g. area, perimeter,
            eccentricity, orientation, etc. can be accessed as attributes, see :func:`~skimage.measure.regionprops` for further details.
        """
        pad = kwargs.get('pad',1)
        method = kwargs.get('method','voronoi')
        resolution = kwargs.get('resolution', float(self.dmean)/20)
        if (method=='voronoi'):
            phase = self.Phaseobject_voronoi(resolution,rad=kwargs.get('rad',2),output=False)
        elif (method=='delaunay'):
            phase = self.Phaseobject_delaunay(resolution,rad=kwargs.get('rad',2),output=False)
        pad_int = int(pad/phase.resolution)
        def isin_box(v):
            return np.logical_and(np.greater(v, coords_min ), np.less(v, coords_max ) )

        coords_max = np.array([int(2*self.BoxSize[0]/resolution) + pad_int , int(2*self.BoxSize[1]/resolution) + pad_int ])
        coords_min = np.array([ int(1*self.BoxSize[0]/resolution) - pad_int , int(1*self.BoxSize[1]/resolution)  - pad_int ])
        level = kwargs.get('level',0.05)
        contours = measure.find_contours(phase.tessellate(),level)
        if method=='voronoi': 
            contours = [c[:, ::-1] for c in contours]
        tol = kwargs.get('tolerance',1)
        polygons = []
        for i in range(len(contours)):
            poly = contours[i]
            mask = np.bool_(np.prod(isin_box(poly),axis=1))
            if (np.bool_(np.prod(mask))):
                poly = measure.approximate_polygon(poly,tolerance=tol)[:,None]*resolution
                polygons.append(poly)
        filtered = self.filter_polygons(polygons) if method=='voronoi' else polygons
        label_img = np.zeros(coords_max-coords_min, dtype=np.int32)
        for i, poly in enumerate(filtered, start=1):
            poly = np.asarray(poly).squeeze()
            if poly.shape[0] < 3:
                continue
            rr, cc = draw.polygon( (poly[:, 0] - (self.BoxSize[0]-pad))/resolution, (poly[:, 1] - (self.BoxSize[1]-pad) ) /resolution, shape=label_img.shape)
            label_img[rr, cc] = i
        properties = measure.regionprops(label_img)
        positions = np.array([p.centroid for p in properties])*resolution - (pad + np.array(self.BoxSize)[:self.ndim]/2)
        selected_polygons = [arr - (3/2)*np.array(self.BoxSize)[:self.ndim] for arr in filtered]
        return selected_polygons, positions, np.array(properties)
    
    def filter_polygons(self,polygons):
        r"""
        Assign one cell polygon to each particle.

        For each particle, the polygon containing it is chosen. If several unused polygons
        contain the particle, the one with the closest centroid is taken. If none contains it,
        the unused polygon with the closest centroid is taken. Each polygon is assigned only once.

        Parameters
        ----------
        polygons : list of ~numpy.ndarray
            Cell polygons (contours), each of shape ``(n, 1, 2)``, in the coordinate frame of the
            tessellated box.

        Returns
        -------
        chosen : list of ~numpy.ndarray
            One polygon per particle, in the same order as ``self.positions``.
            List of length ``N``, each polygon is an array of shape ``(n, 1, 2)``.
        """
        def point_in_poly(pt, poly):
            return Path(np.asarray(poly)).contains_point(pt)
        
        points = (self.positions + (3/2)*np.array(self.BoxSize)) [:,:self.ndim]
        N = self.totalparticles
        chosen = [None] * N
        used = set()
        shifted_polys = polygons
        for i, p in enumerate(points):
            found = []
            for j, poly in enumerate(shifted_polys):
                if j in used:
                    continue
                if len(poly) >= 3 and point_in_poly(p, poly[:,0,:]):
                    found.append(j)

            if len(found) == 1:
                j = found[0]
            elif len(found) > 1:
                # pick the polygon with centroid closest to the point
                d2 = []
                for j in found:
                    cen = shifted_polys[j].mean(axis=0)
                    d2.append(np.sum((cen - p)**2))
                j = found[int(np.argmin(d2))]
            else:
                # fallback: nearest polygon centroid
                d2 = []
                valid = []
                for j, poly in enumerate(shifted_polys):
                    if j in used or len(poly) < 3:
                        continue
                    cen = poly.mean(axis=0)
                    valid.append(j)
                    d2.append(np.sum((cen - p)**2))
                j = valid[int(np.argmin(d2))]

            chosen[i] = shifted_polys[j]
            used.add(j)
        return chosen
    
    def compute_morphology(self,smax=6,**kwargs):
        r"""
        Construct a :class:`~tostada.Statistics.Morphology` object containing the shape properties of the objects/voids. Currently,
        yields center-of-mass (comparable to ``self.positions``) of each arbitrarily shaped object/void,
        their interfacial length (perimeter) and the shape descriptors capturing the local s-fold symmetries in the system.
        See :class:`~tostada.Statistics.Morphology` for further details.

        Parameters
        ----------
        smax : int, default: 6
            Maximum order until which the structure metrics are to be evaluated. For example,
            ``smax=6`` captures the Minkowski structure metrics :math:`\psi_0, \psi_1, ..., \psi_6`.

        **kwargs : dict, optional
            Additional keyword arguments to be passed to the :class:`~tostada.Statistics.Morphology` constructor.
            See :meth:`~tostada.PointDistribution.PointDistribution.get_morphological_parameters` for valid keyword arguments.

        Returns
        -------
        Mor : :class:`~tostada.Statistics.Morphology`
            This object contains information about the centers of mass of detected objects,
            their coordinates as well as their normalized Minkowski structure metrics.
            The detected objects can be visualized using :meth:`~tostada.plot_util.Visualize.plot_detected_polygons()`

        """

        Mor = Morphology(self,smax,**kwargs)
        self.morphology = Mor
        print ('Morphology object created')
        return Mor
    
    def tessellate(self, copies=1, cell_size=None, return_dist=False):
        """
        Tessellate M copies of N particles in 2D/3D. Useful for periodic boundaries.
        Similar to :meth:`~tostada.PhaseDistribution.PhaseDistribution.tessellate`.

        Parameters
        ----------
        copies : int, default: 1
            Number of copies on each side along each dimension.

        cell_size : list, default: None
            List of length ``self.ndim`` containing the unit cell sizes for each dimension. If ``None``, uses ``self.BoxSize[0]``,
            ``self.BoxSize[1]``, ``self.BoxSize[2]`` for translations.

        return_dist : bool, default: False
            If ``True``, returns a :class:`~tostada.PointDistribution.PointDistribution` object representing the tessellated
            distribution.

        Returns
        -------
        tessellated : ~numpy.ndarray or :class:`~tostada.PointDistribution.PointDistribution`
            Array of shape ``((2*copies+1)**ndim * N, 3)`` of tessellated positions. If ``return_dist`` is ``True``,
            this will be a :class:`~tostada.PointDistribution.PointDistribution` object instead.
        """
        #TODO: return_dist=True: BoxSize is only correct for copies=1, because tesselate_BoxSize() is called without copies.
        cell_size = cell_size if cell_size is not None else self.BoxSize
        #cell_sizes = np.array(cell_sizes)
        ranges = [np.arange(-copies, copies + 1) for _ in range(self.ndim)]
        grid = np.array(np.meshgrid(*ranges))
        shift_indices = grid.reshape(self.ndim, -1).T  # Each row represents a combination of indices.
        shifts = shift_indices * cell_size[:self.ndim]
        tessellated = self.positions[None, :, :self.ndim] + shifts[:, None, :]  
        tessellated = tessellated.reshape(-1, self.ndim)  
        if (self.ndim==2):
            tessellated = np.column_stack([tessellated,np.zeros(tessellated.shape[0])])
        if (return_dist==True):
            tessellated = PointDistribution(tessellated,diameter=self.diameter,BoxSize=list(self.tesselate_BoxSize()) )
        return tessellated
    
    def tesselate_BoxSize(self,copies=1):
        """
        BoxSize after tessellating M copies of original box.

        Parameters
        ----------
        copies : int, default: 1
            Number of copies on each side along each dimension.

        Returns
        -------
        tessellated_box : ~numpy.ndarray
            Array of shape ``(3,)``.
            New BoxSize after tessellation. NewBoxSize = ``(2*copies + 1) * self.BoxSize``
        """
        return (2*copies + 1) * np.array(self.BoxSize)

    def Hermitiansymmetry(self, data):
        r"""
        Uses Hermitian symmetry for creating full data in 2D/3D.
        Currently only used for the structure factor for :math:`\tilde{S}(-\mathbf{q}) = \tilde{S}(\mathbf{q})`.
        For the mapping vectors (without the symmetry), :math:`q_x` is mirrored with flipped sign,
        :math:`q_y` and :math:`q_z` are repeated.

        Parameters
        ----------
        data : jax.Array
            Array of shape ``(3, n_qy, n_qx)`` in 2D or ``(4, n_qy, n_qx, n_qz)`` in 3D.
            Half-arrays to be extruded with symmetry condition. ``data[0]``, ``data[1]``, ... are mapping vectors
            and ``data[-1]`` is array with Hermitian symmetry.

        Returns
        -------
        Data_full : jax.Array
            Array of shape ``(3, n_qy, 2*n_qx - 1)`` in 2D or ``(4, n_qy, 2*n_qx - 1, n_qz)`` in 3D.
            Full data array after applying Hermitian symmetry.
        """
        Data_full = []
        for i in range(data.shape[0]):
            if self.is_3D == False:
                if i == 0:
                    # KX: extend only along the kx axis and reverse its sign
                    slice_full = jnp.concatenate(
                        (-jnp.flip(data[i][:, 1:], axis=1), data[i]),axis=1) 
                elif i == 1:
                    # KY: preserve the ky ordering on both sides of the grid
                    slice_full = jnp.concatenate((data[i][:, 1:], data[i]),axis=1) 
                else:
                    # S(-kx, ky) = S(kx, -ky)
                    mirror = jnp.flip(data[i][:, 1:],axis=(0, 1)) 
                    slice_full = jnp.concatenate((mirror, data[i]),axis=1)
            else:
                if i == 0:
                    # KX: extend only along the kx axis and reverse its sign
                    slice_full = jnp.concatenate((-jnp.flip(data[i][:, 1:, :], axis=1), data[i]),axis=1) 
                elif i == 1:
                    # KY: preserve the ky ordering
                    slice_full = jnp.concatenate((data[i][:, 1:, :], data[i]),axis=1)
                elif i == 2:
                    # KZ: preserve the kz ordering
                    slice_full = jnp.concatenate((data[i][:, 1:, :], data[i]),axis=1)
                else:
                    # S(-kx, ky, kz) = S(kx, -ky, -kz)
                    mirror = jnp.flip(data[i][:, 1:, :],axis=(0, 1, 2))
                    slice_full = jnp.concatenate((mirror, data[i]),axis=1)
            Data_full.append(slice_full)
        return jnp.asarray(Data_full)

    def Sk_jax_custom(self,kmax,custom_pos=None,dkx=None,dky=None,dkz=None,k_vecs=None,batch_size_fac=30):
        r"""
        Compute the weighted/un-weighted structure factor of the point distribution in 2D or 3D using Hermitian symmetry.
        Also CUDA enabled for 3D point distributions. For optimizations, use gradients of this function.

        Parameters
        ----------
        kmax : float
            Maximum wave number along each axis in the reciprocal space.

        custom_pos : ~numpy.ndarray, default: ``self.positions``
            Particle positions of shape ``(N, 2)`` or ``(N, 3)``.

        dkx : float, default: ``2 * jnp.pi / self.BoxSize[0]``
            Reciprocal space resolution along x-axis.

        dky : float, default: ``2 * jnp.pi / self.BoxSize[1]``
            Reciprocal space resolution along y-axis. Note: will be set to default if ``dkx`` is ``None``.

        dkz : float, default: ``2 * jnp.pi / (self.BoxSize[2]**self.is_3D)``
            Reciprocal space resolution along z-axis. Note: will be set to default if ``dkx`` is ``None``.

        k_vecs : ~numpy.ndarray or jax.Array, optional
            Array of shape ``(2, n_qy, n_qx)`` in 2D or ``(3, n_qy, n_qx, n_qz)`` in 3D.
            Meshgrid of wave vectors :math:`[q_x, q_y, q_z]`. If ``None``, constructs them from ``kmax`` and ``dkx, dky, dkz``.
            Note: Overrules ``kmax``, ``dkx``, ``dky`` and ``dkz``. For real weights, Hermitian symmetry is applied afterwards,
            so ``k_vecs`` should only contain :math:`q_x \geq 0`, starting at :math:`q_x = 0`.

        batch_size_fac : int, default: 30
            How to chunk the ``(qx,qy,qz,x,y,z)`` mesh for the computation. For large ``kmax`` or large spatial domains,
            use a large ``batch_size_fac`` to avoid memory overload.

        Returns
        -------
        Sdata : jax.Array
            Array of shape ``(3, n_qy, 2*n_qx - 1)`` in 2D,
            or ``(4, n_qy, 2*n_qx - 1, n_qz)`` in 3D: :math:`[q_x, q_y, (q_z), \tilde{S}(\mathbf{q})]`.
            Wave vectors :math:`[q_x, q_y, (q_z)]` followed by the structure factor :math:`\tilde{S}(\mathbf{q})`,
            after applying Hermitian symmetry. ``n_qx`` is the number of values with :math:`q_x \geq 0`.
            ``n_qy`` and ``n_qz`` are the numbers of all :math:`q_y` and :math:`q_z` values.
        """
        custom_pos = custom_pos if custom_pos is not None else self.positions
        #weights = jnp.ones(custom_pos.shape[0])[:,None] if self.weights is None else jnp.array(self.weights)[:,None]
        if self.weights is None:                                                  
            weights_re = jnp.ones((custom_pos.shape[0], 1), dtype=jnp.float32)          
            weights_im = jnp.zeros((custom_pos.shape[0], 1), dtype=jnp.float32) 
        else:   
            _w  = jnp.asarray(self.weights)
            weights_re = jnp.real(_w).astype(jnp.float32)[:, None] 
            weights_im = jnp.imag(_w).astype(jnp.float32)[:, None] 
        self._complex_w = bool(jnp.any(jnp.abs(weights_im) > 0))
        #TODO: if one would only pass dkx - dky and dkz will be None - function will fail.
        if dkx is None:
            dkx = 2 * jnp.pi / self.BoxSize[0]
            dky = 2 * jnp.pi / self.BoxSize[1]
            dkz = 2 * jnp.pi / (self.BoxSize[2]**self.is_3D) 
        x = jnp.array(custom_pos[:, 0], dtype=jnp.float32)  # Changed from jnp.cast
        y = jnp.array(custom_pos[:, 1], dtype=jnp.float32)  # Changed from jnp.cast
        #z = jnp.array(custom_pos[:, 2], dtype=jnp.float32)
        z = jnp.array(custom_pos[:, 2], dtype=jnp.float32) if self.is_3D==True else jnp.zeros(x.shape,dtype=jnp.float32)
        nky = int(round(kmax / dky))#,dtype=jnp.int32)
        nkx = int(round(kmax / dkx))#,dtype=jnp.int32)
        nkz = int(round(self.is_3D*kmax / dkz))#,dtype=jnp.int32)

        kx1d = jnp.arange(0, (nkx + 0.5) * dkx, dkx, dtype=jnp.float32)
        if self._complex_w:  
            kx1d_2 = jnp.arange(-nkx * dkx, -dkx + 0.5 * dkx, dkx,  
                                dtype=jnp.float32) 
            kx1d = jnp.concatenate([kx1d_2, kx1d], axis=0)
        #kx1d_2 = np.arange(-nkx * dkx, -dkx + 0.5 * dkx, dkx, dtype=np.float32)
        #kx1d = np.concatenate([kx1d_2, kx1d_1], axis=0)
        ky1d = jnp.arange(0, (nky + 0.5) * dky, dky, dtype=jnp.float32)
        ky1d_2 = jnp.arange(-nky * dky, -dky + 0.5 * dky, dky, dtype=jnp.float32)
        ky1d = jnp.concatenate([ky1d_2, ky1d], axis=0)
        kz1d = jnp.arange(0, (nkz + 0.5) * dkz, dkz, dtype=jnp.float32)
        kz1d_2 = jnp.arange(-nkz * dkz, -dkz + 0.5 * dkz, dkz, dtype=jnp.float32)
        kz1d = jnp.concatenate([kz1d_2, kz1d], axis=0)

        if (self.is_3D==False):
            kx_grid, ky_grid = jnp.meshgrid(jnp.around(kx1d,4), jnp.around(ky1d,4))#, indexing='ij')
            KZ = jnp.zeros(jnp.ravel(kx_grid).shape[0],dtype=jnp.float32)
            data = jnp.asarray([kx_grid,ky_grid])
        else:
            kx_grid, ky_grid, kz_grid = jnp.meshgrid(jnp.around(kx1d,4),jnp.around(ky1d,4),jnp.around(kz1d,4))
            KZ = jnp.ravel(kz_grid)
            data = jnp.asarray([kx_grid,ky_grid,kz_grid])
        
        if (k_vecs is not None):
            data = jnp.asarray(k_vecs,jnp.float32)
            kx_grid,ky_grid,*KZ = jnp.around(data,4) #k_vecs[:,0],k_vecs[:,1],k_vecs[:,2]
            KZ = jnp.ravel(KZ[0]) if KZ else jnp.zeros(jnp.ravel(kx_grid).shape[0],dtype=jnp.float32)

        KX = jnp.ravel(kx_grid)
        KY = jnp.ravel(ky_grid)
        Sk_chunks = []
        batch_size = int(KX.shape[0]/(batch_size_fac*self.ndim))#,dtype=jnp.int32) #3D needs smaller batch for GPU-memory limit
        for i in range(0, KX.shape[0], batch_size):
            KX_chunk = KX[i:i+batch_size]
            KY_chunk = KY[i:i+batch_size]
            KZ_chunk = KZ[i:i+batch_size]
            # Compute arg = x*KX + y*KY + z*KZ
            arg_chunk = jnp.outer(x, KX_chunk) + jnp.outer(y, KY_chunk) + jnp.outer(z, KZ_chunk)
            cosi = jnp.sum(weights_re*jnp.cos(arg_chunk) - weights_im * jnp.sin(arg_chunk), axis=0)
            sinu = jnp.sum(weights_re*jnp.sin(arg_chunk) + weights_im * jnp.cos(arg_chunk), axis=0)
            Sk_chunk = (cosi**2 + sinu**2) / custom_pos.shape[0] #self.totalparticles
            Sk_chunks.append(Sk_chunk)
        Sk_flat = jnp.concatenate(Sk_chunks)
        S = Sk_flat.reshape(data[0].shape)
        Sdata = jnp.concatenate((data, S[None,:,:]), axis=0)
        if not self._complex_w:
            Sdata = self.Hermitiansymmetry(Sdata)
        #print (Sdata.devices())
        return Sdata
    
    def nk_jax_custom(self,kmax,custom_pos=None,dkx=None,dky=None,dkz=None,k_vecs=None):
        r"""
        Compute the collective densities :math:`n(\mathbf{q})` of the point distribution in 2D or 3D using Hermitian symmetry.
        Also CUDA enabled for 3D point distributions. For optimizations, use gradients of this function.

        Parameters
        ----------
        kmax : float
            Maximum wave number along each axis in the reciprocal space.

        custom_pos : ~numpy.ndarray, default: ``self.positions``
            Particle positions of shape ``(N, 3)`` in 2D or 3D space. For 2D the third dimension should be set to zero.

        dkx : float, default: ``2 * jnp.pi / self.BoxSize[0]``
            Reciprocal space resolution along x-axis.

        dky : float, default: ``2 * jnp.pi / self.BoxSize[1]``
            Reciprocal space resolution along y-axis. Note: will be set to default if ``dkx`` is ``None``.

        dkz : float, default: ``2 * jnp.pi / (self.BoxSize[2]**self.is_3D)``
            Reciprocal space resolution along z-axis. Note: will be set to default if ``dkx`` is ``None``.

        k_vecs : ~numpy.ndarray or jax.Array, optional
            Array of shape ``(2, n_qx, n_qy)`` in 2D or ``(3, n_qx, n_qy, n_qz)`` in 3D.
            Meshgrid of wave vectors :math:`[q_x, q_y, q_z]` for the tensor product. If ``None``,
            :math:`q_x, q_y, (q_z)` will be constructed from ``dkx, dky, dkz``. Note: Overrules ``kmax``, ``dkx``, ``dky``, and ``dkz``.

        Returns
        -------
        Ndata : jax.Array
            Array of shape ``(3, n_qx, n_qy)`` in 2D or ``(4, n_qx, n_qy, n_qz)`` in 3D: :math:`[q_x, q_y, (q_z), n(\mathbf{q})]`.
            :math:`n(\mathbf{q})` is the complex collective density, after applying Hermitian symmetry.
        """
        #TODO: Update Docstrings after fixing function
        #TODO: complex conjugation is missing for the mirrored half: n(-k) = conj(n(k)).
        #TODO: mirror the Hermitian symmetry correctly for the k-space array. Currently only the positive half of the k-space is considered.
        custom_pos = custom_pos if custom_pos is not None else self.positions
        #TODO: if one would only pass dkx - dky and dkz will be None - function will fail.
        if dkx is None:
            dkx = 2 * jnp.pi / self.BoxSize[0]
            dky = 2 * jnp.pi / self.BoxSize[1]
            dkz = 2 * jnp.pi / (self.BoxSize[2]**self.is_3D) 
        x = jnp.array(custom_pos[:, 0], dtype=jnp.float32)  # Changed from jnp.cast
        y = jnp.array(custom_pos[:, 1], dtype=jnp.float32)  # Changed from jnp.cast
        z = jnp.array(custom_pos[:, 2], dtype=jnp.float32)

        #TODO: dky, dkx swapped?
        nky = int(round(kmax / dky))
        nkx = int(round(kmax / dkx))
        nkz = int(round(self.is_3D*kmax / dkz))

        kx1d = jnp.arange(0, (nkx + 0.5) * dkx, dkx, dtype=jnp.float32)
        #kx1d_2 = np.arange(-nkx * dkx, -dkx + 0.5 * dkx, dkx, dtype=np.float32)
        #kx1d = np.concatenate([kx1d_2, kx1d_1], axis=0)
        ky1d = jnp.arange(0, (nky + 0.5) * dky, dky, dtype=jnp.float32)
        ky1d_2 = jnp.arange(-nky * dky, -dky + 0.5 * dky, dky, dtype=jnp.float32)
        ky1d = jnp.concatenate([ky1d_2, ky1d], axis=0)
        kz1d = jnp.arange(0, (nkz + 0.5) * dkz, dkz, dtype=jnp.float32)
        kz1d_2 = jnp.arange(-nkz * dkz, -dkz + 0.5 * dkz, dkz, dtype=jnp.float32)
        kz1d = jnp.concatenate([kz1d_2, kz1d], axis=0)

        if (self.is_3D==False):
            kx_grid, ky_grid = jnp.meshgrid(jnp.around(ky1d,4), jnp.around(kx1d,4))#, indexing='ij')
            KZ = jnp.zeros(jnp.ravel(kx_grid).shape[0],dtype=jnp.float32)
            data = jnp.asarray([kx_grid,ky_grid])
        else:
            kx_grid, ky_grid, kz_grid = jnp.meshgrid(jnp.around(ky1d,4),jnp.around(kx1d,4),jnp.around(kz1d,4))
            KZ = jnp.ravel(kz_grid)
            data = jnp.asarray([kx_grid,ky_grid,kz_grid])
        
        if (k_vecs is not None):
            data = jnp.asarray(k_vecs,jnp.float32)
            kx_grid,ky_grid,*KZ = np.around(data,4) #k_vecs[:,0],k_vecs[:,1],k_vecs[:,2]
            KZ = jnp.ravel(KZ[0]) if KZ else jnp.zeros(jnp.ravel(kx_grid).shape[0],dtype=jnp.float32)

        KX = jnp.ravel(kx_grid)
        KY = jnp.ravel(ky_grid)
        nk_chunks = []
        batch_size = int(KX.shape[0]/(10*self.ndim)) #3D needs smaller batch for GPU-memory limit
        for i in range(0, KX.shape[0], batch_size):
            KX_chunk = KX[i:i+batch_size]
            KY_chunk = KY[i:i+batch_size]
            KZ_chunk = KZ[i:i+batch_size]
            # Compute arg = x*KX + y*KY + z*KZ
            arg_chunk = jnp.outer(x, KX_chunk) + jnp.outer(y, KY_chunk) + jnp.outer(z, KZ_chunk)
            #cosi = jnp.sum(jnp.cos(arg_chunk), axis=0)
            #sinu = jnp.sum(jnp.sin(arg_chunk), axis=0)
            nk_chunk = jnp.sum(jnp.exp(-1j*arg_chunk),axis=0)
            #nk_chunk = (cosi**2 + sinu**2) / self.totalparticles
            nk_chunks.append(nk_chunk)
        Nk_flat = jnp.concatenate(nk_chunks)
        Nk = Nk_flat.reshape(data[0].shape)
        Ndata = jnp.concatenate((data, Nk[None,:,:]), axis=0)
        Ndata = self.Hermitiansymmetry(Ndata)
        print (Ndata.devices())
        return Ndata

    def Pair_correlation(self,custom_pos=None, r_max=None, dr=None,custom_bins=None, is_periodic=False):
        r"""
        Pair correlation function :math:`G_2(\mathbf{r})` for the weighted/un-weighted point distribution in 2D/3D.
        Uses an Nd-histogram of all pair difference vectors and is hence non-differentiable. For differentiability,
        either use Kernel-Density-Estimation or the structure factor (FFT) implementation.

        Normalized against the ideal-gas expectation, so an uncorrelated point distribution gives
        :math:`G_2 = 1` at every separation.

        Parameters
        ----------
        custom_pos : ~numpy.ndarray, default: ``self.positions``
            Particle positions of shape ``(N, 2)`` or ``(N, 3)``.

        r_max : float, default: ``6 * self.dmean``
            Side length of the histogram window. With the default bins, difference vectors are evaluated
            from about ``-r_max/2`` to ``r_max/2`` along each axis.

        dr : float, default: ``r_max / 100``
            Width of the default bins. Bins are anchored so that one is centered exactly on
            :math:`\mathbf{r} = 0` for any ``dr``.

        custom_bins : ~numpy.ndarray, optional
            1D array of shape ``(n_bins + 1,)`` with bin edges, used for every axis. If ``None``, edges are generated from ``r_max``
            and ``dr``. Bin volumes are taken from the edges themselves, so non-uniform binning normalizes correctly
            and ``dr`` need not match.

        is_periodic : bool, default: False
            Whether the point distribution lives on a periodic box. Selects the finite-size correction.

            - ``True``: difference vectors are wrapped by the minimum-image convention. Exact for a periodic structure.
            - ``False``: the histogram is divided by the fraction of the box available at each separation, :math:`\prod_d (1 - |r_d| / L_d)`. Cells where that fraction drops below ``1e-3`` are returned as ``NaN`` rather than amplified by a near-zero divisor.

            Applying the wrong one is worse than applying neither, so match it to how the structure was generated.

        Returns
        -------
        G2data : jax.Array
            Array of shape ``(3, n_bins, n_bins)`` in 2D or ``(4, n_bins, n_bins, n_bins)`` in 3D.
            ``G2data[:-1]`` are the grids of the difference vector components (bin centers) and
            ``G2data[-1]`` is :math:`G_2`. ``n_bins`` is the number of bin edges minus one.

        """
        if r_max is None:
            r_max = 6 * self.dmean
        if dr is None:
            dr = r_max / 100  

        custom_pos = custom_pos if custom_pos is not None else self.positions
        npts = custom_pos.shape[0]
        if self.weights is None:                                                  
            pair_weights = None
            mean_sq = 1
            
        else:   
            _w  = jnp.asarray(self.weights)
            pair_weights = jnp.real(jnp.conj(_w[:, None]) * _w[None, :]).reshape(-1) #!Assumes isotropy!
            mean_sq = float(jnp.abs(jnp.mean(_w)) ** 2)
            if mean_sq <= 0:
                mean_sq = 1.0

        # Calculate histogram bin edges for pair distances
        nb = max(int(round(r_max / (2*dr))), 1)
        bins2 = (jnp.arange(-nb,nb+2)-0.5)*dr 

        # Calculate pairwise differences
        delta = custom_pos[:, jnp.newaxis, :] - custom_pos[jnp.newaxis, :, :]
        delta = delta.reshape(-1, custom_pos.shape[1])
        dvec = delta[:,:self.ndim]
        box = jnp.asarray(self.BoxSize[:self.ndim],dtype=float)
        if is_periodic:
            dvec = dvec - box * jnp.round(dvec/box)
        self_pair = jnp.eye(npts,dtype=bool).reshape(-1)
        pair_weights = jnp.where(self_pair,0.0, 1.0 if pair_weights is None else pair_weights)
        _bins = custom_bins if custom_bins is not None else bins2
        #Vol = ((jnp.max(_bins) - jnp.min(_bins))/2)**2
        Data = jnp.histogramdd(dvec, bins=[_bins]*self.ndim, weights=pair_weights)
        axes = [(e[:-1] + e[1:]) / 2 for e in Data[1]]
        # Calculate two-point correlation function grid
        Grid = jnp.array(jnp.meshgrid(*axes,indexing='ij'))
        cell_vol = jnp.diff(Data[1][0])
        for e in Data[1][1:]:
            cell_vol = cell_vol[..., None] * jnp.diff(e)
        denom = self.totalparticles*self.particledensity * cell_vol
        if is_periodic:
            avail = 1.0
        else:
            avail = jnp.prod(jnp.clip(1.0 - jnp.abs(Grid) / box.reshape([-1] + [1] * self.ndim),0.0, None), axis=0)
            avail = jnp.where(avail > 1e-3, avail, jnp.nan)
        G2data = jnp.concatenate((Grid, (Data[0] / denom / avail/mean_sq)[None, ...]), axis=0)
        return G2data

    def pair_corr_Sq_jax(self,Sq=None,kmax=None):
        r"""
        Weighted/Un-weighted pair correlation function in 2D/3D using pre-computed structure factor.
        Since the structure factor is computed using the point distribution,
        this implementation is differentiable but S must be computed for q>>0 for fine real-space resolution.

        Parameters
        ----------
        Sq : jax.Array, optional
            Array of shape ``(3, n_qy, 2*n_qx - 1)`` in 2D or ``(4, n_qy, 2*n_qx - 1, n_qz)`` in 3D,
            as returned by :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`. The q-grid has to be square (cubic), i.e.
            ``n_qy = 2*n_qx - 1`` (``= n_qz``). Structure factor to be used for pair correlation evaluation. If ``None``,
            computes the structure factor using ``self.Sk_jax_custom()``.

        kmax : float, default: None
            Only used if ``Sq`` is ``None``, then it is required and passed to :meth:`Sk_jax_custom`.
            The resolution of the pair correlation is about ``dr = pi / kmax``, so a larger ``kmax`` gives a smaller ``dr``.

        Returns
        -------
        G2data : jax.Array
            Array of the same shape as ``Sq``. Pair correlation in 2D/3D using structure factor.
        """
        if self.weights is None:
            baseline, mean_sq = 1.0, 1.0
        else:
            _w = jnp.asarray(self.weights)
            baseline = float(jnp.mean(jnp.abs(_w)**2))
            mean_sq  = float(jnp.abs(jnp.mean(_w))**2)
            if mean_sq <= 0: 
                mean_sq = 1.0
        if Sq is None:
            Sq = self.Sk_jax_custom(kmax=kmax)
        Sq = jnp.asarray(Sq)
        shape = Sq[-1].shape
        r_axes, cell = [], 1.0
        for d in range(self.ndim):
            nd = shape[d]
            dq = (jnp.max(Sq[d]) - jnp.min(Sq[d])) / (nd - 1)
            dr = 2*jnp.pi/(nd*dq)
            r_axes.append((jnp.arange(nd) - nd//2) * dr)
            cell *= dr
        kmax=jnp.max(Sq[0])
        hr = jnp.real(jnp.fft.fftshift(jnp.fft.ifftn(jnp.fft.ifftshift((Sq[-1] - baseline)/mean_sq))))
        hr = hr / (self.particledensity * cell)
        # Generate x and y spatial grids
        Grid = jnp.array(jnp.meshgrid(*r_axes, indexing='ij'))
        G2data = jnp.concatenate((Grid,(1+hr)[None,...] ), axis=0) 
        return G2data
    
    def compute_principal_ACF(self, G2data=None, width=2, **kwargs):
        r"""
        Cuts of :math:`G_2(\mathbf{r})` along the principal axes, as the point distribution counterpart of
        :meth:`~tostada.PhaseDistribution.PhaseDistribution.compute_principal_ACF`. Unlike the phase version,
        the axis coordinates are read directly from ``G2data`` rather than rebuilt from a pixel index and ``self.resolution``.

        Parameters
        ----------
        G2data : jax.Array, optional
            Pre-computed correlation map of shape ``(ndim + 1, n_bins, ...)``,
            as returned by :meth:`Pair_correlation` or :meth:`pair_corr_Sq_jax`. If ``None``, :meth:`Pair_correlation` is called
            and ``**kwargs`` are forwarded to it.

        width : int, default: 2
            Half-thickness, in bins, of the slab averaged transverse to each cut.

        **kwargs
            Forwarded to :meth:`Pair_correlation` when ``G2data`` is ``None``, e.g. ``r_max``, ``dr``, ``is_periodic``.

        Returns
        -------
        ACFdata : ~numpy.ndarray
            Array of shape ``(ndim, n, 2)``, one cut per principal axis. Column 0 is the distance, column 1 is :math:`G_2`.
        """
        if G2data is None:
            G2data = self.Pair_correlation(**kwargs)
        G2data = np.asarray(G2data)
        G2 = G2data[-1]
        coords, centre = [], []
        for d in range(self.ndim):
            sl = [0]*self.ndim
            sl[d] = slice(None)
            c = G2data[d][tuple(sl)]
            coords.append(c)
            centre.append(int(np.argmin(np.abs(c))))

        out = []
        for d in range(self.ndim):
            sl = []
            for e in range(self.ndim):
                if e == d:
                    sl.append(slice(centre[e], None))
                else:
                    sl.append(slice(max(centre[e]-width, 0), centre[e]+width+1))
            block = G2[tuple(sl)]
            c_d = np.nanmean(block, axis=tuple(i for i in range(self.ndim) if i != d))
            h_d = coords[d][centre[d]:] - coords[d][centre[d]]
            out.append(np.c_[h_d, c_d])
        return np.asarray(out)
    
    def overlap(self,D0,custom_pos=None):
        r"""
        Checks for overlapping particles in 2D/3D.

        Parameters
        ----------
        D0 : float
            Distance threshold for determining overlaps.

        custom_pos : ~numpy.ndarray, default: ``self.positions``
            Array of shape ``(N, 2)`` or ``(N, 3)``. Custom positions of particles.

        Returns
        -------
        obj : float
            Sum of all pair distances :math:`d_{ij}` such that :math:`d_{ij} \leq D0`, each pair counted twice.

        cdist : ~numpy.ndarray
            Array of shape ``(N, N)``. Distance matrix where any distance greater than ``D0`` is ``0``.
        """
        custom_pos = custom_pos if custom_pos is not None else self.positions
        delta = custom_pos[:,np.newaxis,:] - custom_pos[np.newaxis,:,:]
        cdist = np.linalg.norm(delta,axis=2)
        _cdist=np.where(cdist<=D0,cdist,0)
        obj = np.sum(_cdist)
        return obj,_cdist

    def zoom(self,Box,shape='rect'):
        r"""
        Queries all the particles inside a bounding region of a given shape. Currently, only circular/spherical
        and rectangular/cuboidal regions are possible.

        Parameters
        ----------
        Box : list of list of float
            If ``shape == 'rect'``, allowed input is ``[[xmin,xmax], [ymin,ymax], [zmin,zmax]]`` where ``xmin,xmax, ...`` etc.
            are the coordinates of the bounding box. If 2D, providing just ``xy`` is sufficient. If ``shape == 'circ'``,
            allowed input is ``[[x0,y0,z0],[R]]`` where ``[x0,y0,z0]`` are center coordinates
            and ``R`` is the radius of the bounding circle. If 2D, providing ``x0,y0`` for center coordinates is sufficient.

        shape : str, default: 'rect'
            Shape of the bounding region. Possible options: ``'rect'`` or ``'circ'``.

        Returns
        -------
        PointDistribution : :class:`~tostada.PointDistribution.PointDistribution`
            The M particles inside the newBoxSize with the same diameter.
            Their positions are shifted so that the region is centered at the origin, ``weights`` are not carried over.

        """
        #TODO: shape='circ' does not work. Documented format: IndexError (y0 = Box[1][1] instead of Box[0][1]). Format [[x0,y0,z0], R]: TypeError.
        if (shape=='rect'):
            xmin,xmax = Box[0]
            ymin,ymax = Box[1]
            if (self.is_3D==True):
                zmin,zmax = Box[2]
            else:
                zmin,zmax = 0,0
            newBoxSize = [xmax - xmin, ymax - ymin, zmax - zmin]
            mask = np.logical_and(np.logical_and(self.positions[:,0]<xmax,self.positions[:,0]>xmin),
                                np.logical_and(self.positions[:,1]<ymax,self.positions[:,1]>ymin),
                                np.logical_and(self.positions[:,2]<zmax,self.positions[:,2]>zmin) )
            shifts = np.array([newBoxSize[0]/2 - xmax, newBoxSize[1]/2 - ymax, newBoxSize[2]/2 - zmax])
        elif (shape=='circ'):
            x0,y0 = Box[0][0],Box[1][1] 
            if (self.is_3D==True):
                z0 = Box[0][2]
            else:
                z0 = 0
            R = Box[1]
            newBoxSize=[2*R,2*R,self.is_3D*2*R]
            norms=np.linalg.norm(self.positions - np.array([x0,y0,z0]),axis=1)
            mask = np.where(norms<R)
            shifts = - np.array([x0,y0,z0])

        newpositions = self.positions[mask]
        newpositions = newpositions + shifts 
        return PointDistribution(newpositions,diameter=self.diameter,BoxSize=newBoxSize)
    
    def Phaseobject(self,dx,shape=None,diameter=None,mode=None):
        r"""
        Creates a 2D/3D two-phase medium from the point distribution.
        Replaces each point with a pore of the given ``shape`` and ``diameter``.

        Parameters
        ----------
        dx : float
            Desired resolution for the PhaseDistribution (in µm).

        shape : str or ~numpy.ndarray, optional
            Shape of the pores. If ``None``, the pores are spheres in 3D and disks in 2D.
            ``'square'`` and ``'diamond'`` work in both 2D and 3D (cube and octahedron respectively).
            ``'triangle'``, ``'pentagon'`` and ``'hexagon'`` are 2D only.
            A boolean array with ``self.ndim`` dimensions may also be passed and is used directly as the footprint,
            in which case ``diameter`` sets only the boundary padding.

        diameter : float, default: ``self.diameter``
            Diameter of the pores.

        mode : str, default: None
            If ``None``, particles closer to the boundary than their radius plus 5 pixels are not drawn.
            If the point distribution is periodic, the phase distribution can inherit the periodicity by setting ``mode='periodic'``.

        Returns
        -------
        PhaseDistribution : :class:`~tostada.PhaseDistribution.PhaseDistribution`

        """
        res = 1/dx #resolution in pixels / microns
        diameter = self.diameter if diameter is None else diameter
        if (mode=='periodic'):
            rxy_ = PointDistribution(self.tessellate(),diameter=diameter,BoxSize=self.tesselate_BoxSize())
            periodic_mask = 4*diameter
            rxy_ = rxy_.zoom(Box = [
                [-periodic_mask + (-self.BoxSize[0]/2),(self.BoxSize[0]/2)+periodic_mask], 
                [-periodic_mask + (-self.BoxSize[1]/2),(self.BoxSize[1]/2)+periodic_mask], 
                [(-periodic_mask - self.BoxSize[2]/2)*self.is_3D ,(self.BoxSize[2]/2+periodic_mask)*self.is_3D]
                ])
            factor=3
            padding=0
            Box = np.array(rxy_.BoxSize)
            rxy = rxy_.positions
        else:
            rxy = self.positions
            factor=1
            padding = 5 
            Box = factor*np.array(self.BoxSize)
        
        rxy = rxy + (1/2)*Box 
        psi = np.ones(np.int32(res*Box[:self.ndim]  ), dtype=bool)   
        r0 = np.int32(rxy*res)[:,:self.ndim]
        _mask = r0[(r0<psi.shape).all(axis=1)]
        rad = int(diameter*res/2) 
        _mask = r0[np.all(np.logical_and(r0<(np.array(psi.shape)-rad - padding) , (r0>0+padding + rad)) ,axis=1) ] #leave a distance of r+padding from the boundaries.
        psi[tuple(_mask.T)] = 0
        if (np.isscalar(self.diameter)==True):
            _ngon = {'triangle':3, 'pentagon':5, 'hexagon':6}
            if isinstance(shape, np.ndarray):
                single_object = shape.astype(bool)
            elif shape is None:
                if (self.is_3D):
                    single_object = ball(int(rad))
                else:
                    single_object = disk(int(rad))
            elif (shape=='square'):
                single_object = np.ones((2*int(rad)+1,)*self.ndim, dtype=bool)
            elif (shape=='diamond'): 
                og = np.ogrid[tuple(slice(-int(rad), int(rad)+1) for _ in range(self.ndim))]
                single_object = (sum(abs(x) for x in og) <= int(rad))
            elif (shape in _ngon):
                if (self.is_3D):
                    raise ValueError("shape={!r} is only available in 2D.".format(shape))
                theta = np.linspace(0, 2*np.pi, _ngon[shape], endpoint=False)
                poly_x = rad * np.cos(theta)
                poly_y = rad * np.sin(theta)
                single_object = np.zeros((2*rad+1, 2*rad+1), dtype=bool)
                rr, cc = polygon(poly_y + rad, poly_x + rad, single_object.shape)
                single_object[rr, cc] = True
            else: 
                raise ValueError("unknown shape {!r}".format(shape))
        psi = asnumpy(binary_erosion(cp.asarray(psi),cp.asarray(single_object),border_value=1))#mask=cp.asarray(mask)) )
        #psi = (binary_erosion((psi),(single_object))) 
        if(mode=='periodic'):
            if (self.is_3D):
                psi = psi[int(periodic_mask*res):-int(periodic_mask*res),
                        int(periodic_mask*res):-int(periodic_mask*res), 
                        int(periodic_mask*res):-int(periodic_mask*res)
                        ]
            else:
                #psi = psi[int(psi.shape[0]/3):int((2/3)*psi.shape[0])+1,int(psi.shape[1]/3):int((2/3)*psi.shape[1])+1]
                psi = psi[
                        int(periodic_mask*res):-int(periodic_mask*res),
                        int(periodic_mask*res):-int(periodic_mask*res)
                        ]
        return PhaseDistribution(psi,dx)
    
    def Phaseobject_voronoi(self, resolution, rad=1, boundary_mask = None, skip_edges=None, output=True):
        r"""
        Creates a 2D/3D two-phase medium from the point distribution through Voronoi tessellation.
        It finds the finite ridges of the Voronoi cells and dilates them using a given radius to form a porous microstructure.
        In 2D the ridges are the cell edges; in 3D they are the cell faces,
        whose boundary segments form the strut network of an open-cell foam. If the point distribution is periodic,
        the resulting phase distribution will also inherit the periodicity.

        Parameters
        ----------
        resolution : float
            Resolution of each pixel in µm.

        rad : int, default: 1
            Approximate strut thickness in pixels. Struts are written as the set of voxels within a Euclidean distance ``rad/2`` of each
            ridge segment, so the thickness is the same in every direction.

        boundary_mask : int, optional
            Treatment of the boundary with a mask of M pixels on each edge.
            If unspecified, assumes no masking. In such a case, phase is periodic only if underlying point distribution is periodic.

        skip_edges : int, optional
            Number of randomly chosen struts to omit, for introducing defects. Indices refer to the de-duplicated edge list.

        output : bool, default: True
            Whether to print the volume fraction of the generated phase distribution and its resolution.

        Returns
        -------
        PhaseDistribution : :class:`~tostada.PhaseDistribution.PhaseDistribution`

        """
        vor = Voronoi(self.tessellate()[:,:self.ndim])
        padding = int(1.0/resolution)*resolution
        resolution = (padding+self.BoxSize[0]+padding)/((padding+self.BoxSize[0]+padding)//resolution)
        lo = -np.array(self.BoxSize[:self.ndim])/2 - padding
        hi =  np.array(self.BoxSize[:self.ndim])/2 + padding
        inbox = np.all((lo < vor.vertices[:,:self.ndim]) & (vor.vertices[:,:self.ndim] < hi), axis=1)
        valid_edges = []
        for vpair in vor.ridge_vertices:
            if -1 in vpair:
                continue  # Skip infinite ridges
            if len(vpair) == 2:
                segs = [(vpair[0], vpair[1])]
            else:
                segs = [(vpair[k], vpair[(k+1) % len(vpair)]) for k in range(len(vpair))]
            for a, b in segs:
                if inbox[a] and inbox[b]:
                    valid_edges.append((a,b) if a<b else (b,a))
        valid_edges = list(dict.fromkeys(valid_edges))
        rand_edges = set(np.random.randint(0,len(valid_edges),skip_edges).tolist()) if skip_edges is not None else set()

        n = [int((hi[d]-lo[d])/resolution) for d in range(self.ndim)]
        psi = np.zeros(n[::-1], dtype=bool)
        V = ((vor.vertices[:,:self.ndim] - lo)/resolution)[:,::-1]
        r = max(rad/2.0, 0.71)
        r_int = int(np.ceil(r))
        for i,(a, b) in enumerate(valid_edges):
            if (i in rand_edges):
                continue
            p0, p1 = V[a], V[b]
            blo = np.maximum(np.floor(np.minimum(p0,p1)).astype(int) - r_int, 0)
            bhi = np.minimum(np.ceil(np.maximum(p0,p1)).astype(int) + r_int + 1, psi.shape)
            if np.any(bhi <= blo):
                continue
            box = tuple(slice(blo[d], bhi[d]) for d in range(self.ndim))
            g = np.ogrid[box]
            d = p1 - p0
            L2 = float(d @ d)
            if L2 == 0:
                dist2 = sum((g[k] - p0[k])**2 for k in range(self.ndim))
            else:
                t = np.clip(sum((g[k] - p0[k])*d[k] for k in range(self.ndim))/L2, 0.0, 1.0)
                dist2 = sum((g[k] - p0[k] - t*d[k])**2 for k in range(self.ndim))
            psi[box] |= (dist2 <= r*r)

        p = int(padding/resolution)
        clipped_phase = psi[tuple(slice(p,-p) for _ in range(self.ndim))]
        if (boundary_mask is not None):
            print ('Masking boundaries by {b} microns'.format(b=boundary_mask*resolution))
            for ax in range(self.ndim):
                sl = [slice(None)]*self.ndim
                sl[ax] = slice(0,boundary_mask);          clipped_phase[tuple(sl)] = 1
                sl[ax] = slice(-boundary_mask,None);      clipped_phase[tuple(sl)] = 1

        Phase = PhaseDistribution(clipped_phase, resolution=self.BoxSize[0]/clipped_phase.shape[0])
        if (output==True):
            print ('Volume fraction of generated phase = {v} with resolution = {r}'.format(v=Phase.volumefraction,r=Phase.resolution))
        return Phase 

    def Phaseobject_delaunay(self, resolution, rad=1, boundary_mask=None,output=True):
        """
        Creates a 2D Delaunay two-phase medium from the point distribution through Centroidal Tessellation.
        Works with periodic point distributions by tessellating and then cropping to the central box.

        Parameters
        ----------
        resolution : float
            Resolution of each pixel in µm.

        rad : int, default: 1
            Side length of the dilation footprint in pixels (controls wall thickness).

        boundary_mask : int, optional
            Masking of boundary region.

        output : bool, default: True
            Whether to print the volume fraction of the generated phase distribution and its resolution.

        Returns
        -------
        PhaseDistribution : :class:`~tostada.PhaseDistribution.PhaseDistribution`
        """
        # Create Voronoi from tessellated points
        pts = self.tessellate()[:,:2]
        vor = Voronoi(pts)
        padding = int(1.0/resolution)*resolution
        resolution = (padding+self.BoxSize[0]+padding)/((padding+self.BoxSize[0]+padding)//resolution)
        x_min, x_max = - self.BoxSize[0]/2 - padding, self.BoxSize[0]/2 + padding
        y_min, y_max = - self.BoxSize[1]/2 - padding, self.BoxSize[1]/2 + padding
        
        # --- Step 1: Compute centroids of each finite cell ---
        centroids = {}
        for i, region_index in enumerate(vor.point_region):
            region = vor.regions[region_index]
            if -1 in region or len(region) == 0:
                continue  # skip infinite cells
            verts = vor.vertices[region]
            if np.all((verts[:,0] > x_min) & (verts[:,0] < x_max) &
                    (verts[:,1] > y_min) & (verts[:,1] < y_max)):
                centroids[i] = np.mean(verts, axis=0)
        
        # --- Step 2: Connect centroids of neighboring cells ---
        psi = np.zeros([int((x_max-x_min)/resolution),
                        int((y_max-y_min)/resolution)], dtype=bool)
        
        for (p0, p1) in vor.ridge_points:
            if p0 in centroids and p1 in centroids:
                c0, c1 = centroids[p0], centroids[p1]
                c0_pix = np.int64((c0 + np.array([x_max, y_max]))/resolution)
                c1_pix = np.int64((c1 + np.array([x_max, y_max]))/resolution)
                rr, cc = line(c0_pix[0], c0_pix[1], c1_pix[0], c1_pix[1])
                psi[rr, cc] = 1

        # --- Step 3: Dilate walls to desired thickness ---
        psi = binary_dilation(psi, footprint=np.ones([rad, rad]))
        
        # --- Step 4: Clip back to central cell ---
        clipped_phase = psi[int(padding/resolution):-int(padding/resolution),
                            int(padding/resolution):-int(padding/resolution)]
        
        if boundary_mask is not None:
            clipped_phase[:boundary_mask,:] = 1
            clipped_phase[-boundary_mask:,:] = 1
            clipped_phase[:,:boundary_mask] = 1
            clipped_phase[:,-boundary_mask:] = 1
        
        Phase = PhaseDistribution(clipped_phase, resolution=self.BoxSize[0]/clipped_phase.shape[0])
        if (output==True):
            print ('Volume fraction of generated phase = {v} with resolution = {r}'.format(v=Phase.volumefraction,r=Phase.resolution))
        return Phase

    def _voronoi_centroids(self, pts):
        """ 
        Area-weighted centroid of each point's Voronoi cell under periodic
        boundaries. pts : (N,2) inside the box. Used 
        """
        tmp  = PointDistribution(pts.copy(), diameter=self.diameter,BoxSize=self.BoxSize)
        tess = tmp.tessellate(copies=1)[:, :2]
        blocks = tess.reshape(-1, self.totalparticles, 2)
        c = int(np.argmin(np.abs(blocks - pts).sum(axis=(1, 2))))
        vor = Voronoi(tess) 
        cen = pts.copy() 
        for i in range(self.totalparticles): 
            reg = vor.regions[vor.point_region[c*self.totalparticles + i]] 
            if len(reg) < 3 or -1 in reg:  
                continue 
            q = vor.vertices[reg]
            x,  y  = q[:, 0], q[:, 1]  
            x2, y2 = np.roll(x, -1), np.roll(y, -1)
            a = x*y2 - x2*y
            A = a.sum() / 2.0 
            if abs(A) < 1e-14:
                continue 
            cen[i] = [((x + x2)*a).sum() / (6*A),((y + y2)*a).sum() / (6*A)]
        return cen
    
    def lloyd_relaxation(self, points=None, n_iter=10,**kwargs):
        r"""
        Lloyd's algorithm with periodic boundaries. Only works for 2D point distributions.
        Keeps number of points FIXED.

        Parameters
        ----------
        points : ~numpy.ndarray, default: ``self.positions[:,:2]``
            Array of shape ``(N, 2)`` with ``N = self.totalparticles``. Initial point distribution.

        n_iter : int, default: 10
            Number of Lloyd relaxation iterations.

        **kwargs : dict, optional
            Not used.

        Returns
        -------
        pts : ~numpy.ndarray
            Array of shape ``(N, 2)``. Relaxed point distribution after applying Lloyd's algorithm.
        """
        #TODO: Number of points not necessarily fixed
        if points is None:
            pts = self.positions.copy()[:,:2]  
        else:
            pts = np.asarray(points, dtype=float).copy()[:, :2]
        L = np.array(self.BoxSize[:2], dtype=float)
        pts = (pts + L/2) % L - L/2
        for _ in range(n_iter):
            pts = self._voronoi_centroids(pts)
            pts = (pts + L/2) % L - L/2
        return pts

    def relax_points(self,points=None,n_iter=10):
        r"""
        Relax the original point distribution through the Lloyd algorithm,
        see :meth:`~tostada.PointDistribution.PointDistribution.lloyd_relaxation` for further details.

        Parameters
        ----------
        points : ~numpy.ndarray, optional
            Array of shape ``(N, 2)``. Passed to :meth:`~tostada.PointDistribution.PointDistribution.lloyd_relaxation`.

        n_iter : int, default: 10
            Passed to :meth:`~tostada.PointDistribution.PointDistribution.lloyd_relaxation`.

        Returns
        -------
        None
            The relaxed points are stored in ``self.positions``.
        """
        pts = self.lloyd_relaxation(points,n_iter)
        print ('Relaxed point distribution by {n} iterations'.format(n=n_iter))
        self.positions = np.hstack([pts, np.zeros((pts.shape[0], 1))])
        return None

    def Phaseobject_CVT(self, resolution, rad=1, n_lloyd=10, boundary_mask=None, output=True):
        """
        Creates a 2D phase distribution from a Centroidal Voronoi Tessellation (CVT): the points are relaxed with Lloyd's algorithm via
        :meth:`~tostada.PointDistribution.PointDistribution.lloyd_relaxation`
        and the edges of the resulting Voronoi network are drawn as walls (pixel value 1).
        Equivalent to :meth:`Phaseobject_voronoi` on a Lloyd-relaxed point distribution. ``self.positions`` is not modified.

        Parameters
        ----------
        resolution : float
            Target size of one pixel in µm. It is adjusted slightly to fit the box.

        rad : int, default: 1
            Wall thickness in pixels (approximately).

        n_lloyd : int, default: 10
            Number of Lloyd relaxation iterations.

        boundary_mask : int, optional
            Width in pixels of a border along the image edges that is set to ``1``.

        output : bool, default: True
            Whether to print the volume fraction and resolution of the generated phase distribution.

        Returns
        -------
        PhaseDistribution : :class:`~tostada.PhaseDistribution.PhaseDistribution`
            Binary image of the Voronoi network.
        """
        relaxed = PointDistribution(self.lloyd_relaxation(n_iter=n_lloyd),
                                    diameter=self.diameter, BoxSize=self.BoxSize)
        return relaxed.Phaseobject_voronoi(resolution, rad=rad,
                                           boundary_mask=boundary_mask, output=output)

    def SpectralDensity(self):
        r"""
        Spectral density for the point distribution in 2D/3D when treated as disks/spheres.
        Requires :meth:`ReciprocalSpace` to be called first. The form factor is currently that of a 2D disk.

        Returns
        -------
        Xq_j : jax.Array
            Array of shape ``(n_qy, 2*n_qx - 1)`` in 2D or ``(n_qy, 2*n_qx - 1, n_qz)`` in 3D.
            Spectral density for the point distribution, on the same q-grid as
            :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`.
        """
        #TODO: value at k=0: the limit is pi*(diameter/2)^2, the code uses 2*pi*(diameter/2)^2.
        #TODO: normalized with totalparticles, the spectral density usually uses the number density (particledensity). Check with Prerak.
        #TODO: Sq might not be precomputed! Would just crash
        Grid = np.linalg.norm(self.Sq[:-1],axis=0)
        J = 2*np.pi*(self.diameter/2)**2*ss.jv(1,(self.diameter/2)*Grid) /((self.diameter/2)*Grid  )
        J = np.where(Grid==0,2*np.pi*(self.diameter/2)**2,J)
        #TODO: J currently only for 2D disks, not for 3D spheres.
        Xq_j = J**2*self.Sq[-1]*self.totalparticles
        return Xq_j

    def hyperuniformity_chi(self,Q,mode='circle'):
        r"""
        Chi value for a stealthy HuD pattern for a given Q.
        It is the ratio of the number of independent wave vectors with :math:`\tilde{S}(\mathbf{q}) = 0`
        to the number of degrees of freedom :math:`d (N - 1)`. Only for 2D.

        Parameters
        ----------
        Q : float or list of float
            q until which :math:`\tilde{S}(\mathbf{Q}) = 0`.

        mode : str, default: 'circle'
            If ``'circle'``, assumes :math:`\tilde{S}(Q) = 0` in a circle of radius Q. If not ``'circle'``,
            assumes a rectangle of size ``2Q[0] x 2Q[1]``.

        Returns
        -------
        chi : float
            Chi value for the HuD pattern. The normalization factor :math:`q_0` is taken as ``2pi/self.dmean``.
        """
        if (mode!='circle'):
            if (np.isscalar(Q)):
                Qx,Qy = Q,Q
            else:
                Qx,Qy = Q[0],Q[1]
            return (Qx*Qy*self.dmean**2)/(4*np.pi**2)
        else:
            return (self.dmean * Q)**2/(16*np.pi)
        
    def Q_from_chi(self,chi,dmean=None,mode='circle'):
        r"""
        For a given chi, returns the Q_limit until which :math:`\tilde{S}(Q)` should be zero. Only for 2D.

        Parameters
        ----------
        chi : float
            Stealthy hyperuniformity parameter for which ``Q_limit`` is determined.
            0 - 0.54 is a disordered system, greater than that quasi-periodic/periodic.

        dmean : float, default: None
            Mean inter-particle distance for which chi needs to be normalized. If ``None``, ``self.dmean`` is used.

        mode : str, default: 'circle'
            See :meth:`~tostada.PointDistribution.PointDistribution.hyperuniformity_chi` for description.

        Returns
        -------
        Q_limit : float
            Wave number limit up to which :math:`\tilde{S}(Q)` should be zero. If ``mode`` is ``'circle'``, it is the radius
            of the circle. Otherwise it is half the side length of a square of size ``2*Q_limit x 2*Q_limit``.
        """
        Dmean = self.dmean if dmean is None else dmean
        if (mode!='circle'):
            return np.sqrt(chi * 4 * np.pi **2 / Dmean**2 )
        else:
            return np.sqrt(chi*16*np.pi/Dmean**2)

# Move to Hyperuniformity in the future
    def getMk_theory(self,K,L):
        M_square = (((2*K*L)/(2*np.pi))**2 - 1) / 2
        M_circle = np.pi * ((K)/(2*np.pi/L))**2
        return M_circle



