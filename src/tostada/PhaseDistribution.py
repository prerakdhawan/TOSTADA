import autograd.numpy as np
from skimage import filters, measure,draw
from skimage.color import rgb2gray
import tostada.Statistics as stats
from tostada.Statistics import Morphology
import pickle
from scipy import fft as sfft

class PhaseDistribution:
    r"""
    Create a phase distribution for a given image in 2D/3D. The phase distribution is to be between 0 and 1.
    Once a resolution (in µm) is defined, the overall size along each axis is automatically computed along with its spatial Fourier
    frequencies. This class can be used to access various real-space and reciprocal-space properties of the phase distribution.

    Parameters
    ----------
    image : ~numpy.ndarray of float
        Array of shape ``(Nx, Ny)`` in 2D or ``(Nx, Ny, Nz)`` in 3D containing the phase distribution values between 0 and 1.
        Accessible via ``self.image``.

    resolution : float, default: 1
        Spatial resolution in µm - defines the physical size of each pixel/voxel. Accessible via ``self.resolution``.

    Attributes
    ----------
    BoxSize : tuple of int
        Size ``(Nx, Ny)`` of the image along each axis. In 3D, it will be ``(Nx, Ny, Nz)``.

    ndim : int
        Number of dimensions of the image.

    fftx,ffty,fftz : ~numpy.ndarray
        Fourier frequencies along each axis, 1D arrays of length ``Nx``, ``Ny`` (and ``Nz``). In 2D, ``fftz`` is ``None``.

    Lx,Ly,Lz : float
        Physical size of the image along each axis in µm. ``Lz`` is ``None`` if the image is 2D.

    volumefraction : float
        Mean value of the phase distribution.

    ACF : ~numpy.ndarray
        Array of shape ``(ndim + 1, *image.shape)``. ``ACF[0]``, ``ACF[1]`` (and ``ACF[2]`` in 3D) are the distances along image axis 1,
        axis 0 (and axis 2). The last entry ``ACF[-1]`` is the autocovariance :math:`\chi_V(\mathbf{h})` with :math:`\mathbf{h} = 0`
        at the center. Will be set by :meth:`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`,
        see its documentation for details.

    Xq : ~numpy.ndarray
        Array of shape ``(ndim + 1, *image.shape)``. The first ``ndim`` entries correspond to the spatial frequencies along image axis 1,
        axis 0, (and axis 2 if 3D),
        and the last entry corresponds to the spectral density :math:`\tilde{\chi}_V(\mathbf{q})` in physical units (µm² in 2D,
        µm³ in 3D, zero frequency at the center due to ``fftshift``). Will be set by
        :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace`, see its documentation for details.

    Xq_averaged : ~numpy.ndarray
        Array of shape ``(n_bins, 2)`` where ``[:,0]`` is the wave number :math:`|\mathbf{q}|`
        and ``[:,1]`` is the angular-averaged quantity. Will be set by
        :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace`, see its documentation for details.

    morphology : ~tostada.Statistics.Morphology
        Contains information about the centers of mass of detected objects,
        their coordinates as well as their normalized Minkowski structure metrics.
        Will be set by :meth:`~tostada.PhaseDistribution.PhaseDistribution.compute_morphology`, see its documentation for details.
    """
    def __init__(self, image, resolution=1):
        self._image = image
        #self.BoxSize = image.shape
        self._resolution = resolution
        self.ndim = image.ndim
        self._compute_fft_axes()
        #TODO: [Code] cached ACF and Xq_averaged are not reset when image or resolution change! might be confusing
        #self.volumefraction = np.mean(image)
    
    @property
    def volumefraction(self):
        return np.mean(self._image) 

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, new_image):
        self._image = new_image
        self._compute_fft_axes()
    
    @property
    def resolution(self):
        return self._resolution

    @resolution.setter
    def resolution(self, value):
        self._resolution = value
        self._compute_fft_axes()

    @property
    def Lx(self):
        return self.BoxSize[0]*self.resolution #1

    @property
    def Ly(self):
        return self.BoxSize[1]*self.resolution #0
    
    @property
    def Lz(self):
        if self.ndim < 3:
            return None
        return self.BoxSize[2] * self.resolution
    
    @property
    def BoxSize(self):
        return self.image.shape

    #@property
    #def volumefraction(self):
    #    return np.mean(self.image)
    
    def _compute_fft_axes(self):
        r"""
        Compute the centered angular wavenumber axes for the image, :math:`k_m = 2 \pi m / L_m`, where :math:`m` is the frequency index and :math:`L_m` is the physical size along the corresponding axis.

        Sets the attributes ``self.fftx``, ``self.ffty``, and ``self.fftz``.
        """
        #NOTE: will not be displayed in docs, because of _ prefix.
        # Frequencies depend on shape and resolution
        nx, ny = self.image.shape[:2]
        self.fftx = (2 * np.pi / self.Lx) * np.fft.fftshift(np.fft.fftfreq(nx, d=1/nx))
        self.ffty = (2 * np.pi / self.Ly) * np.fft.fftshift(np.fft.fftfreq(ny, d=1/ny))

        if self.ndim == 3:
            nz = self.image.shape[2]
            self.fftz = (2 * np.pi / self.Lz) * np.fft.fftshift(np.fft.fftfreq(nz, d=1/nz))
        else:
            self.fftz = None

    def save(self, filename):
        """
        Save all properties of the PhaseDistribution in a pickled state.
        Similar to :meth:`~tostada.PointDistribution.PointDistribution.save` method in PointDistribution.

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
        Load an instance of the saved PhaseDistribution created from :meth:`~tostada.PhaseDistribution.PhaseDistribution.save`.
        Similar to :meth:`~tostada.PointDistribution.PointDistribution.load` method in PointDistribution.

        Parameters
        ----------
        filename : str
            Name of the file to be loaded (without the ``.pkl`` extension).

        Returns
        -------
        PhaseDistribution
            The loaded PhaseDistribution instance.
        """
        with open(filename+'.pkl', 'rb') as f:
            A = pickle.load(f)
        print ('File loaded with filename {f}'.format(f=filename+'.pkl'))
        return A 
    
    def compute_principal_ACF(self,**kwargs):
        r"""
        Returns the autocovariance along each axis of the image using the results of
        :meth:`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`.

        Parameters
        ----------
        **kwargs : dict, optional
            Only valid argument is ``subtract_mean`` (bool, default: ``True``).
            Passed to :meth:`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`, see its documentation for details.
            Note: only takes effect if ``self.ACF`` has not been computed yet.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(ndim, n, 2)``, where ``n = N - N//2`` and ``N`` is the number of pixels per axis.
            The sub-arrays are ordered by image axis: axis 1, axis 0 in 2D and axis 0, axis 1, axis 2 in 3D.
            The first column of each sub-array is the distance :math:`h_i` from the center in µm (``0, resolution, 2*resolution, ...``),
            the second column is the autocovariance :math:`\chi_V(h_i)`.
        """
        if not hasattr(self, 'ACF'):
            C = self.Autocovariance(**kwargs)
        if self.ndim==3:
            czz = self.ACF[-1][self.BoxSize[0]//2,self.BoxSize[1]//2,self.BoxSize[2]//2 : ]
            cxx = self.ACF[-1][self.BoxSize[0]//2:,self.BoxSize[1]//2,self.BoxSize[2]//2  ]
            cyy = self.ACF[-1][self.BoxSize[0]//2,self.BoxSize[1]//2:,self.BoxSize[2]//2  ]
            hxx=np.arange(cxx.shape[0])*self.resolution
            hyy=np.arange(cyy.shape[0])*self.resolution
            hzz=np.arange(czz.shape[0])*self.resolution
            return np.asarray([np.c_[hxx,cxx],np.c_[hyy,cyy],np.c_[hzz,czz]])
        else:
            cxx = self.ACF[-1][self.BoxSize[0]//2,self.BoxSize[1]//2 : ]
            cyy = self.ACF[-1][self.BoxSize[0]//2:,self.BoxSize[1]//2  ]
            hxx=np.arange(cxx.shape[0])*self.resolution
            hyy=np.arange(cyy.shape[0])*self.resolution
            return np.asarray([np.c_[hxx,cxx],np.c_[hyy,cyy]])
    
    def invert_phases(self):
        """
        Converts pores (``self.image``) to inclusions and vice versa. Works in place
        and only for binary images - will overwrite non-binary image to binary.
        """
        #TODO: [Code] logical_not destroys gray values and returns bool -> self.image = 1 - self.image.
        self.image = np.logical_not(self.image)
        return None
    
    def zoom(self, Box):
        """
        Selects a given region from the phase distribution. Similar to the zoom function in
        :class:`~tostada.PointDistribution.PointDistribution`, but only rectangular (cuboidal in 3D) regions are possible.

        Parameters
        ----------
        Box : list of list of float
            ``[[xmin,xmax], [ymin,ymax]]`` in 2D and ``[[xmin,xmax], [ymin,ymax], [zmin,zmax]]`` in 3D, in µm from the image corner.
            ``x`` runs along image axis 0, ``y`` along axis 1 and ``z`` along axis 2.

        Returns
        -------
        PhaseDistribution
            The selected region as a new phase distribution with the same ``resolution``.
        """
        #TODO: shape? maybe old docs? should I renew them?
        xmin,xmax = Box[0]
        ymin,ymax = Box[1]
        if (self.ndim==3):
            zmin,zmax = Box[2]
            newimage = self.image[int(xmin/self.resolution):int(xmax/self.resolution), 
                                  int(ymin/self.resolution):int(ymax/self.resolution), 
                                  int(zmin/self.resolution):int(zmax/self.resolution)]
        else:
            newimage = self.image[int(xmin/self.resolution):int(xmax/self.resolution), 
                                  int(ymin/self.resolution):int(ymax/self.resolution) ]
        return PhaseDistribution(newimage,resolution=self.resolution)

    def RealSpaceCorrelations(self,**kwargs):
        """
        Computes the autocovariance function. Wrapper for :meth:`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`.
        Counterpart of :meth:`~tostada.PointDistribution.PointDistribution.RealSpaceCorrelations`,
        which computes the pair correlation function instead.

        Parameters
        ----------
        **kwargs
            - ``dr`` (float, default: ``np.sqrt(2)*self.resolution``): Bin width of the angular average.

            - ``subtract_mean`` (bool, default: ``True``): Passed to Autocovariance. Only used if ``self.ACF`` is not computed yet.

        Returns
        -------
        ACF : ~numpy.ndarray
            Array of shape ``(ndim + 1, *image.shape)``, see :meth:`Autocovariance`.

        ACF_averaged : ~numpy.ndarray
            Array of shape ``(n_bins, 2)``. First column: distance r, second column: angular average of the autocovariance.
            Empty bins are ``NaN``.
        """
        dr = kwargs.get('dr',None)
        dr = np.sqrt(2)*self.resolution if dr is None else dr
        subtract_mean = kwargs.get('subtract_mean',True)
        if not hasattr(self, 'ACF'):
            C = self.Autocovariance(subtract_mean=subtract_mean)
        ACF_averaged = stats.angular_average(self.ACF,dr)
        self.ACF_averaged = ACF_averaged
        return self.ACF,self.ACF_averaged
    
    def ReciprocalSpace(self,**kwargs):
        r"""
        Computes the reciprocal space response of the given phase distribution.
        Similar to :meth:`ReciprocalSpace <tostada.PointDistribution.PointDistribution.ReciprocalSpace>` in
        :class:`~tostada.PointDistribution.PointDistribution`. First object is the spectral density (2D or 3D) along with its wave
        vectors computed with :meth:`~tostada.PhaseDistribution.PhaseDistribution.Spectraldensity`.
        Second object is the angular average of the spectral density, computed with :func:`~tostada.Statistics.angular_average`.
        Both objects are also stored in ``self.Xq`` and ``self.Xq_averaged``.

        Parameters
        ----------
        **kwargs
            - ``window`` (str, default: ``None``): Window for treating boundaries. If ``None``, assumes periodic boundaries. If not ``None``, currently implements Tukey window.

            - ``alpha`` (float, default: ``0.1``): Alpha value for the Tukey window. Relevant only when a Tukey window is applied.

            - ``form_factor`` (bool, default: ``True``): Scales spectral density of the image with the form factor of individual pixels (sinc function). If ``False``, simply uses the FFT.

        Returns
        -------
        tuple
            - :class:`~numpy.ndarray`: Array of shape ``(ndim+1, *image.shape)``. The first ``ndim`` entries correspond to the spatial frequencies along image axis 1, axis 0, (and axis 2 if 3D), and the last entry corresponds to the spectral density :math:`\tilde{\chi}_V(\mathbf{q})` in µm² (2D) or µm³ (3D), with zero frequency at the center due to ``fftshift``.

            - :class:`~numpy.ndarray`: Array of shape ``(n_bins, 2)`` where ``[:,0]`` is the wave number :math:`|\mathbf{q}|` and ``[:,1]`` is the angular-averaged quantity.
        """
        window = kwargs.get('window',None)
        form_factor = kwargs.get('form_factor',True)
        alpha = kwargs.get('alpha',0.1)
        self.Xq = self.Spectraldensity(window=window,form_factor=form_factor,alpha=alpha)
        self.Xq_averaged = stats.angular_average(self.Xq,dkx=2*np.pi/self.Lx)
        return self.Xq,self.Xq_averaged

    def get_morphological_parameters(self,**kwargs):
        """
        Computes morphological parameters of the phase distribution, such as the area and perimeter of individual regions.
        Note: Currently only supports 2D images.

        Parameters
        ----------
        **kwargs : dict, optional
            - ``pad`` (float, default: ``0``): Padding around the image boundaries (in µm) increasing the computational domain for periodic boundaries. Is only relevant when ``is_periodic`` is ``True``.

            - ``is_periodic`` (bool, default: ``False``): Whether the image obeys periodic boundaries. Suitable for numerically generated samples with periodic conditions.

            - ``level`` (float, default: ``0.05``): Grayscale value along which the contours are present. Tune this for detecting the objects/pores. Passed to :func:`skimage.measure.find_contours` (marching squares) for computing iso-valued curves.

            - ``tolerance`` (float, default: ``1``): Maximum distance in pixel units from the original points of the polygon (detected from contours) to the approximated polygon. Tune this for detecting polygon shapes.

        Returns
        -------
        selected_polygons : list of ~numpy.ndarray
            Vertices of each detected contour in physical units (µm). Each polygon has shape
            ``(n_i, 1, 2)``; for closed polygons the first vertex is repeated at the end.

        positions : ~numpy.ndarray
            Array of shape ``(M, 2)`` with the centroids of the detected regions in physical units (µm).
            ``M`` can differ from the true number of regions and from ``len(selected_polygons)``.

        properties : list
            List of length ``M`` with ``RegionProperties`` objects (in pixel units), one per region. Properties e.g. area, perimeter,
            eccentricity, orientation, etc. can be accessed as attributes, see :func:`~skimage.measure.regionprops` for further details.
        """
        #TODO: [Code] is_periodic=True raises TypeError (self.Lx[0]; x0, y0 also mix microns and pixels); np.bool fails on NumPy 1.25/1.26 -> bool.
        def isin_box(v):
            return np.logical_and(np.greater(v, coords_min ), np.less(v, coords_max ) )
        pad = kwargs.get('pad',0)
        pad_int = int(pad/self.resolution)
        is_periodic = kwargs.get('is_periodic',False)
        coords_max = np.array([int(2*self.BoxSize[0]+pad_int) , int(2*self.BoxSize[1]+pad_int) ]) if is_periodic else np.array([self.BoxSize[0]-1 , self.BoxSize[1]-1  ])
        coords_min = np.array([int(1*self.BoxSize[0]-pad_int) , int(1*self.BoxSize[1]-pad_int) ]) if is_periodic else np.array([0 , 0 ])
        level = kwargs.get('level',0.05)
        img_ = self.tessellate() if is_periodic else self.image
        contours = measure.find_contours(img_,level)
        tol = kwargs.get('tolerance',1)
        polygons = []
        label_img = np.zeros(coords_max-coords_min,dtype=np.int32)
        x0 = (self.BoxSize[0] - pad_int) if is_periodic else 0
        y0 = (self.BoxSize[1] - pad_int) if is_periodic else 0
        for i in range(len(contours)):
            poly = contours[i]
            mask = np.all(isin_box(poly), axis=1)
            if mask.all():
                poly = measure.approximate_polygon(poly,tolerance=tol)[:,None]*self.resolution
                polygons.append(poly)
        for i,poly in enumerate(polygons,start=1):
            poly = np.asarray(poly).squeeze()
            if poly.shape[0]<3:
                continue
            rr,cc = draw.polygon(np.int32(poly[:,0]/self.resolution - x0), np.int32(poly[:,1]/self.resolution - y0),shape=label_img.shape)
            label_img[rr, cc] = i
        properties = measure.regionprops(label_img)
        positions = np.array([p.centroid for p in properties])*self.resolution
        regionprops = properties
        polygons = [arr - (3/2)*np.array(self.BoxSize)[:self.ndim]*self.resolution for arr in polygons ] if is_periodic else polygons
        return polygons, positions, regionprops

    def get_morphological_parameters_continuous(self, level=None, phase_ind=1, full=False, **kwargs):
        r"""
        Global morphology of a continuous or bicontinuous two-phase medium,
        computed from the Minkowski functionals of the phase ``I > level`` (``I <= level`` for ``phase_ind=0``) plus non-additive
        descriptors. In contrast to :meth:`get_morphological_parameters`, no individual objects are detected. Works in 2D and 3D.
        Sets ``self.mask`` to the binary mask of the analyzed phase.

        Parameters
        ----------
        level : float, optional
            Gray value of the iso-contour (2D, marching squares) or iso-surface (3D, marching cubes) separating the phases.
            If ``None``, the midpoint between the minimum and maximum of the image is used.

        phase_ind : int, default: 1
            Value identifying the phase to analyze. ``0`` is the pore phase by convention.

        full : bool, default: False
            If ``True``, additionally computes all chords, the lineal-path function
            and the spherical contact distribution (computationally expensive).

        **kwargs : dict, optional
            - ``is_periodic`` (bool, default: ``False``): Does the image obey periodic boundaries. Suitable for numerically generated samples with periodic conditions.

        Returns
        -------
        out : dict
            Dictionary containing the computed phase descriptors. Note: :math:`\mathcal{I}^{(i)}(\mathbf{x})` is the indicator function
            of the analyzed phase :math:`i` = ``phase_ind`` (1 inside the phase, 0 otherwise)
            and :math:`M(\mathbf{x}) = |\nabla \mathcal{I}^{(i)}(\mathbf{x})|` is the interface indicator.

            - ``'volume_fraction'`` (float): Volume fraction :math:`\phi_i = \langle \mathcal{I}^{(i)} \rangle` of the analyzed phase.

            - ``'specific_interface'`` (float): Specific interface :math:`s = \langle M \rangle = \frac{P}{A}` which measures the interfacial area per unit volume (length per unit area in 2D). The interfacial area :math:`P` (length in 2D) is computed using :func:`~tostada.Statistics.interface_measure`, see its documentation for details.

            - ``'mean_chord'`` (:class:`~numpy.ndarray`): 1D array of shape ``(ndim,)`` containing the mean chord length :math:`\ell_C^{(i)} = \int_0^\infty z\, p^{(i)}(z)\, dz` of phase :math:`i` along each axis, where :math:`p^{(i)}(z)` is the chord length distribution. Is computed from :func:`~tostada.PhaseDistribution.PhaseDistribution.chord_length`, see its documentation for details.

            - ``'mean_chord_predicted'`` (float): Mean chord length predicted from the volume fraction and specific interface assuming statistical isotropy, :math:`\ell_C^{(i)} = \frac{\pi \phi_i}{s} \; (d=2); \frac{4 \phi_i}{s} \; (d=3)`.

            - ``'chord_anisotropy'`` (float): Measure of the anisotropy of the chord length distribution, defined as the ratio of the maximum to minimum mean chord length along different axes.

            - ``'euler_number'`` (int): Euler characteristic of the analyzed phase, :math:`\chi_E = \beta_0 - \beta_1` (2D) or :math:`\chi_E = \beta_0 - \beta_1 + \beta_2` (3D), where :math:`\beta_0` is the number of clusters, :math:`\beta_1` the number of holes (2D) or tunnels (3D), and :math:`\beta_2` the number of enclosed cavities. Computed exactly from pixel/voxel counts, :math:`\chi_E = V - E + F \; (-\, C)`, using face connectivity. Negative values indicate a network-like (bicontinuous) phase. See :func:`~tostada.Statistics.euler_characteristic` for further details.

            - ``'euler_density'`` (float): Euler characteristic per unit area (2D) or volume (3D), so that samples of different size can be compared. In 2D it is estimated from local 2x2 pixel configurations, which avoids the bias from structures cut by the image border; in 3D it is ``euler_number`` divided by the sample volume.

            - ``'percolation'`` (dict): Holds information about the percolation status of the analyzed phase. Computed using :func:`~tostada.Statistics.percolation`, see its documentation for details.

            ``out`` also contains the input parameters used for the analysis, such as ``'level'``, ``'ndim'``, and ``'is_periodic'``.

            If ``full=True`` is passed as a keyword argument, ``out`` will also include additional descriptors such as

            - ``'chords'`` (list of :class:`~numpy.ndarray`): One 1D array of chord lengths in physical units per axis (the arrays differ in length). See :func:`~tostada.PhaseDistribution.PhaseDistribution.chord_length`.

            - ``'lineal_path'`` (:class:`~numpy.ndarray`): Array of shape ``(N, 2)``, column 0 is the length :math:`r`, column 1 the lineal-path function :math:`L(r)`. See :func:`~tostada.PhaseDistribution.PhaseDistribution.lineal_path`.

            - ``'pore_size_cdf'`` (:class:`~numpy.ndarray`): Array of shape ``(N, 2)``, column 0 is the distance :math:`r`, column 1 the spherical contact distribution :math:`H_s(r)`. See :func:`~tostada.PhaseDistribution.PhaseDistribution.SphericalContactDistribution`.

        References
        ----------
        \S. Torquato, *Random Heterogeneous Materials*, Springer (2002), Secs. (2.1 - 2.5).
        """
        img = np.asarray(self.image, dtype=float)
        if level is None:
            level = 0.5*(np.min(img) + np.max(img))
        is_periodic = kwargs.get('is_periodic', False)
        mask = (img > level) if phase_ind == 1 else (img <= level)
        self.mask = mask
        if mask.all() or not mask.any():
            raise ValueError("level={l} leaves a single phase; no interface exists.".format(l=level))

        res = float(np.min(np.broadcast_to(np.asarray(self.resolution, float),(self.ndim,))))
        A = float(np.prod(np.asarray(self.BoxSize[:self.ndim], float)))*res**self.ndim
        S, Ik = stats.interface_measure(img, level, res, periodic=is_periodic)
        chi = stats.euler_characteristic(mask, periodic=is_periodic)

        out = {'level': float(level), 'ndim': int(self.ndim),
               'is_periodic': bool(is_periodic),
               'volume_fraction': float(mask.mean()),      # M0
               'specific_interface': S/A,                  # M1
               'euler_number': int(chi),                   # M2 (2D) / M3 (3D)
               'euler_density': chi/A if self.ndim==3 else stats.euler_density(mask, res, periodic=is_periodic)}
        binary = PhaseDistribution(mask.astype(np.uint8), resolution=self.resolution)
        out['percolation'] = binary.Percolation(phase_ind)
        c = binary.chord_length(phase_ind=phase_ind)
        mc = np.array([x.mean() if x.size else np.nan for x in c])
        out['mean_chord'] = mc
        out['chord_anisotropy'] = float(np.nanmax(mc)/np.nanmin(mc))
        out['mean_chord_predicted'] = ((np.pi if self.ndim == 2 else 4.0)
                                       * out['volume_fraction']
                                       / out['specific_interface'])
        if full:
            out['chords'] = c
            out['lineal_path'] = binary.lineal_path(phase_ind)
            out['pore_size_cdf'] = binary.SphericalContactDistribution()
        return out
    
    def compute_morphology(self, smax=6, morphology_type='discrete', **kwargs):
        r"""
        Construct a :class:`~tostada.Statistics.Morphology` object containing the shape properties of the detected objects/voids.
        Currently, yields center-of-mass of each arbitrarily shaped object/void, their interfacial length (perimeter)
        and the shape descriptors capturing the local s-fold symmetries in the system.
        See :class:`~tostada.Statistics.Morphology` for further details.
        Note if ``morphology_type`` is ``'discrete'`` the image must be in 2D. For ``'bicont'`` 3D images are also supported.

        Parameters
        ----------
        smax : int, default: 6
            Maximum order until which the structure metrics are to be evaluated.
            For example, ``smax=6`` captures the Minkowski structure metrics :math:`\psi_0, \psi_1, ..., \psi_6`.

        morphology_type : str, default: 'discrete'
            Type of morphology present in the distribution. Object/pore-like or bicontinuous percolating like. Options are:

            - ``'discrete'``: discrete objects/pores.
            - ``'bicont'``: bicontinuous spinodal/labyrinth like morphologies.

        **kwargs : dict, optional
            The keyword arguments are passed to the :class:`~tostada.Statistics.Morphology`. If ``morphology_type`` is ``'bicont'``,
            the keyword arguments are passed to
            :meth:`~tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters_continuous` otherwise they are passed to
            :meth:`~tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters`.
            See the respective function documentation for valid keyword arguments and details.

        Returns
        -------
        Mor : ~tostada.Statistics.Morphology
            This object can be used to evaluate morphological properties of the detected objects/voids.
            See :class:`~tostada.Statistics.Morphology` for details. The detected objects can be visualized using
            :meth:`~tostada.plot_util.Visualize.plot_detected_polygons`
        """
        Mor = Morphology(self,smax,morphology_type=morphology_type, **kwargs)
        self.morphology = Mor
        print ('Morphology object created')
        return Mor
    
    def Spectraldensity(self,form_factor=True,window=None,alpha=0.1):
        r"""
        Computes the spectral density :math:`\tilde{\chi}_V(\mathbf{q})` for the given 2D or 3D phase distribution,
        from the FFT of the mean-subtracted image:

        .. math::

            \tilde{\chi}_V(\mathbf{q}) = \frac{\left| \sum_{\mathbf{r}} w(\mathbf{r})\,
            \left( I(\mathbf{r}) - \phi \right) e^{-i \mathbf{q} \cdot \mathbf{r}} \right|^2}
            {\sum_{\mathbf{r}} w(\mathbf{r})^2} \, \Delta^d \cdot \begin{cases}
                1, & \text{if form\_factor is False} \\
                \prod_\alpha \mathrm{sinc}^2(q_\alpha \Delta / 2\pi), & \text{else}
            \end{cases}

        where :math:`w(\mathbf{r})` is the window function, :math:`\phi` is the volume fraction of the phase and :math:`\Delta` is ``self.resolution``.

        Parameters
        ----------
        form_factor : bool, default: True
            Scales spectral density of the image with the form factor of individual pixels
            :math:`\prod_\alpha \mathrm{sinc}^2(q_\alpha \Delta / 2\pi)`, where :math:`\Delta =` ``self.resolution``
            and :math:`\alpha \in \{x,y\}` for 2D and :math:`\alpha \in \{x,y,z\}` for 3D. If ``False``, simply uses the FFT.

        window : str, default: None
            If ``None``, assumes periodic boundaries. If ``'tukey'``
            (or rather if not ``None`` - currently there are no other window functions implemented) applies a Tukey window function.
            Useful for reducing edge effects in the spectral density calculation, especially useful for hyperuniform systems,
            where :math:`\tilde{\chi}_V(\mathbf{q})` is expected to vanish as :math:`|\mathbf{q}| \to 0`.

        alpha : float, default: 0.1
            Shape parameter of the Tukey window, relevant only when a Tukey window is applied.
            Passed to :func:`scipy.signal.windows.tukey`, see its documentation for details.

        Returns
        -------
        Xqdata : ~numpy.ndarray
            Array of shape ``(ndim+1, *image.shape)``.
            The first ``ndim`` entries correspond to the spatial frequencies along image axis 1, axis 0, (and axis 2 if 3D),
            and the last entry corresponds to the spectral density :math:`\tilde{\chi}_V(\mathbf{q})` in µm² (2D) or µm³ (3D)
            (zero frequency at the center due to ``fftshift``).
        """
        mask = np.ones(self.BoxSize) if window is None else filters.window(('tukey',alpha), self.BoxSize) 
        norm_factor = np.sum(mask) if window is None else np.sum(mask**2)
        xq = sfft.fftshift(sfft.fftn(mask * (self.image - self.volumefraction), workers=-1))
        xq = np.abs(xq)**2 /norm_factor * self.resolution**self.ndim
        if (self.ndim==3):
            [_fftx,_ffty,_fftz] = np.meshgrid(self.ffty,self.fftx,self.fftz)
            data = np.asarray([_fftx,_ffty,_fftz])
        else:
            [_fftx,_ffty] = np.meshgrid(self.ffty,self.fftx)
            data = np.asarray([_fftx,_ffty])
        form_factor = np.prod((np.sinc(data * self.resolution / (2*np.pi)))**2,axis=0) if form_factor else 1.0
        xq = form_factor * xq 
        Xqdata = np.concatenate((data, xq[None,:,:]), axis=0) 
        return Xqdata

    def Autocovariance(self,subtract_mean=True):
        r"""
        Autocovariance of the image and the corresponding real-space distances,
        computed via FFT (Wiener-Khinchin theorem) assuming periodic boundaries:

        .. math::

            \chi_V(\mathbf{h}) = S_2(\mathbf{h}) - \phi_1^2 = \frac{1}{N} \sum_{\mathbf{r}} I(\mathbf{r})\, I(\mathbf{r}+\mathbf{h}) - \phi_1^2

        where :math:`N` is the total number of pixels/voxels in the image, and :math:`\phi_1` is the volume fraction `[1] <#acf-1>`__.
        For a binary 0/1 image :math:`\chi_V(0) = \phi \cdot (1-\phi)`
        and :math:`\chi_V(\mathbf{h}) \to 0` for large :math:`|\mathbf{h}|`.
        For a grayscale image :math:`\chi_V(0)` is the variance of the image / pixel values.
        The result is stored in ``self.ACF``.

        Parameters
        ----------
        subtract_mean : bool, default: True
            If ``True``, the mean is subtracted before the FFT, so that :math:`\chi_V(0) = \phi(1-\phi)`
            and :math:`\chi_V(\mathbf{h}) \to 0` for large :math:`|\mathbf{h}|`. If ``False``, the mean is not subtracted
            and the result is :math:`S_2(\mathbf{h})`, with :math:`S_2(0) = \phi`
            and :math:`S_2(\mathbf{h}) \to \phi^2` for large :math:`|\mathbf{h}|`.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(ndim + 1, *image.shape)``.
            ``ACF[0]``, ``ACF[1]`` (and ``ACF[2]`` in 3D) are the distances along image axis 1, axis 0 (and axis 2).
            The last entry ``ACF[-1]`` is :math:`\chi_V(\mathbf{h})` with :math:`\mathbf{h} = 0` at the center.

        References
        ----------
        .. _acf-1:
        .. [1] \S. Torquato, *Random Heterogeneous Materials: Microstructure and Macroscopic Properties*, Springer, New York, 2002, Sec. 2.2.5.
        """
        im = np.asarray(self.image, dtype=float) - np.mean(self.image) if subtract_mean else np.asarray(self.image, dtype=float)
        F = sfft.rfftn(im,workers=-1)/np.size(self.image)
        power_spectrum = np.abs(F) ** 2
        autocov = sfft.irfftn(power_spectrum,s=self.BoxSize,workers=-1).real*np.size(self.image) 
        autocov = np.fft.fftshift(autocov)     # Center the result
        if (self.ndim==3):
            [X,Y,Z] = np.meshgrid(np.linspace(-self.Ly/2,self.Ly/2,self.BoxSize[1]),np.linspace(-self.Lx/2,self.Lx/2,self.BoxSize[0]),np.linspace(-self.Lz/2,self.Lz/2,self.BoxSize[2]))
            data = np.asarray([X,Y,Z])
        else:
            [X,Y] = np.meshgrid(np.linspace(-self.Ly/2,self.Ly/2,self.BoxSize[1]),np.linspace(-self.Lx/2,self.Lx/2,self.BoxSize[0]))
            data = np.asarray([X,Y])
        ACFdata = np.concatenate((data, autocov[None,:,:]), axis=0)
        self.ACF = ACFdata
        return self.ACF


    def tessellate(self,copies=1):
        """
        Tessellate N copies of the image in all directions for periodicity.
        Similar to :meth:`~tostada.PointDistribution.PointDistribution.tessellate` in
        :class:`~tostada.PointDistribution.PointDistribution`.

        Parameters
        ----------
        copies : int, default: 1
            Number of copies to tessellate in each direction.

        Returns
        -------
        ~numpy.ndarray
            Tessellated image array of shape ``((2*copies+1)*BoxSize[0], (2*copies+1)*BoxSize[1])`` if 2D
            and additionally ``((2*copies+1)*BoxSize[2])`` if 3D. The original image is in the center.
        """
        ranges = [np.arange(-copies, copies + 1) for _ in range(self.ndim)]
        grid = np.array(np.meshgrid(*ranges))
        tessellated = np.kron(np.ones_like(grid[0]),self.image)
        return tessellated
    
    def Hyperuniformity_data(self,hud_class=False, pad=2,roi=20,fwhm=True,**kwargs):
        r"""
        Spectral width :math:`\Delta q` (FWHM) and hyperuniformity index H of the phase distribution.

        Thin wrapper around :func:`~tostada.Statistics.fwhm_and_H`, which holds the full description of the estimator, its model
        and its limitations. This method computes the angularly averaged spectral density first if it is not already available,
        prints a summary, and returns the raw result.

        The hyperuniformity index is :math:`H = \tilde{\chi}_0 / \tilde{\chi}_V(q_\mathrm{peak})`,
        obtained by fitting :math:`\tilde{\chi}_V(q) = \tilde{\chi}_0 + A q^\alpha` to the small-``q`` data,
        where :math:`\tilde{\chi}_V(q_\mathrm{peak})` is the height of the first dominant structural peak. H is dimensionless
        and non-negative: ``H = 0`` means the level at zero wave vector lies below what this measurement can resolve,
        **not** that the structure is perfectly hyperuniform. Pass ``fit_param=True`` to print the resolution ``sigma_H`` alongside it,
        and quote the pair.

        Parameters
        ----------
        hud_class : bool, default: False
            If ``True``, also return the amplitude ``A`` and exponent ``alpha`` of
            the small-``q`` fit. :math:`\alpha` classifies the hyperuniformity:
            greater than 1 is class I, equal to 1 class II, between 0 and 1 class III.

        pad : int, default: 2
            Number of leading q bins to skip, i.e. the points closest to
            ``q = 0`` where the angular average is least reliable.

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
            than with the FFT grid and needs no per-dataset tuning. Override it
            with ``q_fit_max`` in physical ``q`` units, or with ``q_ind_max``
            by index; an index window is tied to the pixel grid and will not be
            comparable between images of different size.

        Returns
        -------
        ~numpy.ndarray or float
            - ``fwhm=True,  hud_class=False``: ``[fwhm, H]``
            - ``fwhm=True,  hud_class=True``: ``[fwhm, H, A, alpha]``
            - ``fwhm=False, hud_class=False``: ``H``, as a float
            - ``fwhm=False, hud_class=True``: ``[H, A, alpha]``

            ``fwhm`` is ``NaN`` if the structural peak does not reach the
            half-maximum level.

        See Also
        --------
        :func:`~tostada.Statistics.fwhm_and_H` : the estimator, with its full documentation.
        ReciprocalSpace : computes and stores ``self.Xq_averaged``.

        Examples
        --------
        >>> fwhm, H = phase.Hyperuniformity_data()
        >>> fwhm, H, A, alpha = phase.Hyperuniformity_data(hud_class=True, fit_param=True)
        """
        if not hasattr(self, 'Xq_averaged'):
            Xq = self.ReciprocalSpace()
        q_ind_max = kwargs.get('q_ind_max',None)
        smooth = kwargs.get('smooth',False)
        smooth_window = kwargs.get('smooth_window',5)
        peak_factor = kwargs.get('peak_factor',0.5)
        fit_param = kwargs.get('fit_param',False)
        q_fit_max = kwargs.get('q_fit_max',None)
        q_fit_frac = kwargs.get('q_fit_frac',0.45)
        Hdata = stats.fwhm_and_H(self.Xq_averaged,hud_class=hud_class,q_ind_max=q_ind_max,
                                smooth=smooth,smooth_window=smooth_window,pad=pad,
                                roi=roi,fwhm=fwhm,peak_factor=peak_factor,fit_param=fit_param,q_fit_max=q_fit_max,q_fit_frac=q_fit_frac)
        if (fwhm==True):
            print ('Spectral Width of the structural peak={p}'.format(p=Hdata[0]))
            print ('Hyperuniformity of the structure = {h}'.format(h=Hdata[1]))
        else:
            print ('Hyperuniformity of the structure = {h}'.format(h=Hdata[0] if hud_class==True else Hdata))
        if (hud_class==True):
            print ('HUD class with alpha={a}'.format(a=Hdata[-1]))
        return Hdata

    def translational_order_metric(self,q_threshold=None,pad=0,D=None,**kwargs):
        r"""
        Translational order metric :math:`\tau` of the phase distribution: the squared spectral density integrated over reciprocal space.

        .. math::

                \tau = \frac{\Omega_d}{(2 \pi D)^d} \int_{q_\mathrm{min}}^{q_\mathrm{max}} \left( \frac{\tilde{\chi}_V(q)}{\phi (1 - \phi)} \right)^2 q^{d-1}\, \mathrm{d}q

        Here, :math:`\tilde{\chi}_V(q)` is the angular-averaged spectral density, :math:`\phi` the volume fraction,
        :math:`d` the dimension and :math:`\Omega_d` the surface of the unit sphere (:math:`2\pi` in 2D, :math:`4\pi` in 3D).
        :math:`\tau` will be computed using :func:`~tostada.Statistics.tau`, see its documentation for details.
        :math:`\tilde{\chi}_V(q)` has no baseline, so :math:`\tau` does not vanish for disordered systems
        and is only comparable for the same ``volumefraction``, ``resolution``, ``pad``, ``q_threshold`` and ``D``.
        Note: ``self.Xq_averaged`` will be computed via :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace` with its
        default parameters if it does not exist.

        Parameters
        ----------
        q_threshold : float, default: None
            Largest :math:`q` (exclusive) of the integration, passed to :func:`~tostada.Statistics.tau`. If ``None``,
            all bins except the last one are used.

        pad : int, default: 0
            Number of leading :math:`q` bins that are skipped, i.e. the points closest to :math:`q = 0`.

        D : float, default: None
            Characteristic length (in µm), required, e.g. from :meth:`Dmean_from_q`. Decides the normalization for tau.

        **kwargs
            - ``pre_factor`` (float, default: ``1.0``): Constant factor multiplied onto the result, passed to :func:`~tostada.Statistics.tau`.

        Returns
        -------
        tau : float
            Translational order metric :math:`\tau`.
        """
        pre_factor = kwargs.get('pre_factor',1.0)
        if not hasattr(self, 'Xq_averaged'):
            Xq = self.ReciprocalSpace()
        q_threshold = np.nanmax(self.Xq_averaged[:,0]) if q_threshold is None else q_threshold
        tau = stats.tau(self.Xq_averaged,spectrum_type='xq',pad=pad,dim=self.ndim,q_max = q_threshold, pre_factor=pre_factor, D=D, phi=self.volumefraction)
        return tau
    
    def Dmean_from_q(self,factor=1,kmax=100):
        r"""
        Calculate mean center-to-center distance of objects from spectral density :math:`\tilde{\chi}_V(q)`.
        Note that if ``self.Xq_averaged`` is not computed, it will be calculated using
        :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace` with its default values.

        Parameters
        ----------
        factor : float, default: 1
            Factor multiplying :math:`2 \pi / q_\text{peak}` to estimate the mean center-to-center distance.
            Passed to :func:`~tostada.Statistics.dmean_from_qpeak`, see its documentation for further details.

        Returns
        -------
        Dmean : numpy.float32
            Mean center-to-center distance of objects.
        """
        if not hasattr(self, 'Xq_averaged'):
            Xq, _ = self.ReciprocalSpace()
        Dmean = stats.dmean_from_qpeak(self.Xq_averaged,factor=factor)
        print ('Mean center-to-center distance = {d}'.format(d=Dmean))
        return np.float32(Dmean)
    
    def SphericalContactDistribution(self, r_max=None, n_r=None, edge_correction=True):
        r"""
        Computes the spherical contact distribution :math:`H_s(r)` for a porous object (2D or 3D). For each :math:`r \geq 0`,
        :math:`H_s(r)` is the probability that the minimum distance from a uniformly random point of the pore phase to the solid phase is
        at most :math:`r`. It increases monotonically from 0 to 1, and its derivative :math:`\mathrm{d}H_s/\mathrm{d}r` is the pore-size
        density. Note that the pore phase is assumed to be represented by ``image == 0``. Non-zero values correspond to the solid phase.
        Use method :meth:`~tostada.PhaseDistribution.PhaseDistribution.invert_phases` to invert the phases if needed.

        Parameters
        ----------
        r_max : float, optional
            Largest radius evaluated, in the same units as ``resolution``. If ``None``,
            it will be set to the maximum distance from a pore voxel to the solid phase.

        n_r : int, optional
            Number of radii sampled between 0 and ``r_max``. If ``None``, radii are spaced by one voxel.
            The distance transform is continuous, so :math:`H_s(r)` can be sampled as finely as wanted at no extra cost.

        edge_correction : bool, default: True
            Restrict the sample to pore voxels at least ``r_max`` from the image border (minus sampling).

        Returns
        -------
        scd : ~numpy.ndarray
            Array of shape ``(N, 2)``. First column is the radius, second is :math:`H_s(r)`.
        """
        scd = stats.SphericalContactDistribution(self.image,self.resolution,r_max=r_max, n_r=n_r,edge_correction=edge_correction)
        return scd

    def Percolation(self, phase_ind=0, connectivity=1):
        r"""
        Cluster statistics of the given phase describing how many clusters and how much of the given phase is in the largest one,
        and whether that phase spans the domain along each axis in 2D/3D.

        Parameters
        ----------
        phase_ind : int, default: 0
            Value identifying the phase to analyze. ``0`` is the pore phase by convention.

        connectivity : int, default: 1
            ``1`` for face connectivity (4 neighbors in 2D, 6 in 3D), ``2`` for face + corners (8 neighbors in 2D, 26 in 3D).

        Returns
        -------
        dict
            ``n_clusters``, ``largest_fraction`` (of the phase, not of the image) and ``spans``, a list of one bool per axis.
        """
        return stats.percolation(self.image, phase=phase_ind,connectivity=connectivity)

    def volume_fraction_variance(self,R_list, phase=1):
        r"""
        Local volume-fraction variance :math:`\sigma^2_V(R)` of a two-phase medium. Similar to its point distribution counterpart.
        Measure the variance of the fraction of ``phase`` inside a spherical window of radius :math:`R`.

        The phase-field counterpart of :meth:`~tostada.PointDistribution.PointDistribution.number_variance`.
        In :math:`d` dimensions :math:`\sigma^2_V \sim R^{-d}` for a non-hyperuniform medium
        and :math:`\sim R^{-(d+1)}` for class I hyperuniform media. Evaluated at every window position by FFT convolution,
        so no sampling noise.

        Parameters
        ----------
        R_list : ~numpy.ndarray
            Window radii, a float or an array of shape ``(n,)``, in the same units as ``self.resolution``.
            Only windows fully inside the image are considered.

        phase : int, default: 1
            Value identifying the ``phase`` whose fraction is measured.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(len(R_list), 2)``. Column 0 is :math:`R`, column 1 is :math:`\sigma^2_V(R)`.

        References
        ----------
        .. [1] \S. Torquato, "Hyperuniform states of matter", Physics Reports 745, 1-95 (2018), Sec. 6.1. https://arxiv.org/abs/1801.06924
        """
        from scipy.signal import fftconvolve
        from skimage.morphology import ball, disk
        im = (np.asarray(self.image) == phase).astype(float)
        res = float(np.min(np.broadcast_to(np.asarray(self.resolution, float), (im.ndim,))))
        out = []
        for R in np.atleast_1d(R_list):
            k = int(round(R/res))
            kern = (ball(k) if im.ndim == 3 else disk(k)).astype(np.float32)   
            loc = fftconvolve(im, kern, mode='valid') / kern.sum()
            out.append(loc.var())
        return np.c_[np.atleast_1d(R_list), out]
    
    def chord_length(self, phase_ind=0, axis=None):
        r"""
        Chord lengths of ``phase`` measured along lines parallel to each axis.
        The mean chord length is tied to the specific surface :math:`s`: :math:`\bar{\ell} = \pi \phi / s` in 2D
        and :math:`4 \phi / s` in 3D, which makes it an independent check on any surface-area estimate.
        Returning per-axis lists also exposes anisotropy, which direction-averaged descriptors cannot.

        Parameters
        ----------
        phase_ind : int, default: 0
            Value identifying the phase to analyze. ``0`` is the pore phase by convention.

        axis : int, optional
            Restrict to one axis. If ``None``, all axes are returned.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(self.ndim, N)`` if ``axis`` is ``None``, containing the chord lengths in physical units along each axis,
            where ``N`` is the number of chords along the specified axis. If ``axis`` is specified, shape is ``(N,)``.
        """
        def _runs(line, val):
            m = np.concatenate(([False], line == val, [False]))
            d = np.diff(m.astype(np.int8))
            return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
        res = np.broadcast_to(np.asarray(self.resolution, float), (self.ndim,))
        axes = range(self.ndim) if axis is None else [axis]
        out = []
        for ax in axes:
            arr = np.moveaxis(self.image, ax, -1).reshape(-1, self.BoxSize[ax])
            out.append(np.concatenate([_runs(row, phase_ind) for row in arr])*res[ax])
        mean_chord = np.array([c.mean() for c in out])
        return out[0] if axis is not None else out
    
    def lineal_path(self, phase_ind, r_max=None):
        r"""
        Lineal-path function :math:`L(r)`: the probability that a line segment of length
        :math:`r`, placed at random, lies entirely inside ``phase``.

        Measures linear connectivity, which two-point statistics miss: two media can share
        an :math:`S_2(r)` and differ completely in whether a phase is connected.

        Parameters
        ----------
        phase_ind : int
            Value identifying the phase to analyze. ``0`` is the pore phase by convention.

        r_max : float, optional
            Largest segment length. Defaults to the longest chord present.

        Returns
        -------
        ~numpy.ndarray
            Array of shape ``(N, 2)``. Column 0 is :math:`r`, column 1 is :math:`L(r)` normalized to :math:`L(0) = 1`.
        """
        res = float(np.min(np.broadcast_to(np.asarray(self.resolution, float), (self.ndim,))))
        cl = self.chord_length(phase_ind=phase_ind)
        allc = np.concatenate(cl)/res
        kmax = int(allc.max()) if r_max is None else int(round(r_max/res))
        ks = np.arange(0, kmax+1)
        num = np.array([np.sum(np.clip(allc - k + 1, 0, None)) for k in ks])
        return np.c_[ks*res, num/num[0]]

    def remove_plane(self):
        """
        Subtracts a linear background from the input phase distribution in 2D/3D.
        Removes large-scale brightness gradients typical in SEM shading, tilt, charging etc.
        Works in place: ``self.image`` is replaced by its residual from the least-squares plane (including the constant offset),
        so the result has zero mean and its values leave ``[0, 1]``. Use it on grayscale data before thresholding,
        not on a binary phase image.
        """
        grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in self.BoxSize], indexing="ij")
        A = np.stack([np.ones(self.image.size)] + [g.ravel() for g in grids], axis=1)
        coef, *_ = np.linalg.lstsq(A, self.image.ravel(), rcond=None)
        self.image = self.image - (A @ coef).reshape(self.BoxSize)
        print ('Removed background')
        return None