import autograd.numpy as np
from skimage import filters, measure,draw
from skimage.color import rgb2gray
import tostada.Statistics as stats
from tostada.Statistics import Morphology
import pickle
from scipy import fft as sfft

class PhaseDistribution:
    """
    Create a phase distribution for a given image in 2D/3D. The phase distribution is assume to be between 0 to 1. 
    Once a resolution (in microns) is defined, the overall size along each axes is automatically computed along with its spatial fourier frequencies.
    This class can be used to access various real-space and reciprocal-space properties of the phase distribution.
    """

    def __init__(self, image,resolution=1):
        self._image = image
        #self.BoxSize = image.shape
        self._resolution = resolution
        self.ndim = image.ndim
        self._compute_fft_axes()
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
    
    def _compute_fft_axes(self):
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
        Save the all the properties of the PhaseDistribution in a pickled state. Similar to `save` method in PointDistribution.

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
        Load an instance of the saved PhaseDistribution created from PointDistribution.save(). Similar to `save` method in PointDistribution.

        Parameters
        ----------
        filename : str
            Name of the file to be loaded. 
        """
        with open(filename+'.pkl', 'rb') as f:
            A = pickle.load(f)
        print ('File loaded with filename {f}'.format(f=filename+'.pkl'))
        return A 
    
    def compute_principal_ACF(self,**kwargs):
        """
        Computes the autocorrelation along x,y,z axes. 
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
        Converts pores to inclusions and vice versa.
        """
        self.image = np.logical_not(self.image)
        return None
    
    def zoom(self,Box):
        """
        Selects a given region from the phase distribution. Similar to the zoom function in `PointDistribution`.
        
        Parameters
        ----------
        
        Box : list of floats
            If shape == 'rect', allowed input is [[xmin,xmax], [ymin,ymax] [zmin,zmax]] where xmin,xmax, ... etc are the coordinates of the bounding box. If 2D, providing just xy is sufficient.  
            If shape == 'circ', allowed input is [[x0,y0,z0],[R]] where [x0,y0,z0] are center coordinates and R is the radius of the bounding circle. If 2D, providing x0,y0 for center coordinates is sufficient.

        Returns
        -------
        PointDistribution object: The M particles inside the newBoxSize with the same diameter.  
        """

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
        Computes the auto-correlation function. Wrapper for Autocovariance(). Identical to RealSpaceCorrelations in `PointDistribution`. 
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
        """
        Computes the reciprocal space response of the given phase distribution. Identical to ReciprocalSpace in PointDistribution. 
        First object is the SpectralDensity (2D or 3D) along with it's reciprocal space vectors.
        Second object is the angular-averaged of the SpectralDensity computed in Statistics.py.
        
        kwargs
        ------
        
        window : str
            Window for treating boundaries. If None, assumes periodic boundaries. If not None, currently implements Tukey window
        
        alpha : float
            Alpha value for the tukey window. Relevant only when a tukey window is applied.
        
        form_factor : bool
            Scales spectral density of the image with the form factor of individual pixels (sinc function). If False, simply uses the FFT. Default : True.

        """
        window = kwargs.get('window',None)
        form_factor = kwargs.get('form_factor',True)
        alpha = kwargs.get('alpha',0.1)
        self.Xq = self.Spectraldensity(window=window,form_factor=form_factor,alpha=alpha)
        self.Xq_averaged = stats.angular_average(self.Xq,dkx=2*np.pi/self.Lx)
        return self.Xq,self.Xq_averaged

    def get_morphological_parameters(self,**kwargs):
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
        Global morphology of a continuous / bicontinuous two-phase medium. Different from get_morphological_parameters where the morphology is constructed from discrete features.
        Returns the complete Minkowski set for the dimension, plus the non-additive descriptors.

        Parameters 
        ------
        level : float
            grayscale value along which the contours are present. Tune this for detecting the objects/pores. Passed to skimage's marching cubes for computing iso-valued curves.
        
        phase_ind : int
            Value identifying the phase to analyse. 0 is the pore phase by convention. Default : 1

        full : bool
            If True, returns lineal path and spherical contact distribution. Default : False (Computationally expensive).

        kwargs
        ------

        is_periodic : bool
            Does the image obey periodic boundaries. Suitable for numerically generated samples with periodic conditions. Default : False.
        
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
    
    def compute_morphology(self,smax=6,morphology_type='discrete',**kwargs):
        """
        Construct a `Morphology` object containing the shape properties of the detected objects/voids. 
        Currently, yields center-of-mass of each arbitrarily shaped object/void, their interfacial length (perimeter) and the shape descriptors capturing the local s-fold symmetries in the system. 
        See tostada.Statistics for further details.

        Parameters
        ----------

        smax : int
            Maximum order until which the structure metrics are to be evaluated. For example, smax=6 captures q0, q1, ..., q6. 

        morphology_type : str
            Type of morphology present in the distribution. Object/pore-like or bincontinuous percolating like. Options are:
            'discrete' : discrete objects/pores. 
            'bicont' : bicontinuous spinodal/labyrinth like morphologies. 
            Default : 'discrete'

        kwargs 
        ------

        pad : float
            Padding around the image boundaries (in microns) where the objects should be excluded. Default : 0.
        
        is_periodic : bool
            Does the image obey periodic boundaries. Suitable for numerically generated samples with periodic conditions. Default : False.

        level : float
            grayscale value along which the contours are present. Tune this for detecting the objects/pores. Passed to skimage's marching cubes for computing iso-valued curves.
        
        tolerance : float
            Maximum distance from original points of the polygon (detected from contours) to approximated polygons. Tune this for detecting polygon shapes. 

        Returns
        -------

        Mor : Morphology object
            This object contains information about the center-of-masses of detected objects, their coordinates as well as their normalized Minkowski structure metrics.
            The detected objects can be visualized using `tostada.Visualize.plot_detected_polygons()`
            
        """
        Mor = Morphology(self,smax,morphology_type=morphology_type, **kwargs)
        self.morphology = Mor
        print ('Morphology object created')
        return Mor
    
    def Spectraldensity(self,form_factor=True,window=None,alpha=0.1):
        """
        Spectral Density X(q) for the given 2D or 3D image along with its spatial frequencies.

        Parameters
        ----------
        
        form_factor : bool
            Scales spectral density of the image with the form factor of individual pixels (sinc function). If False, simply uses the FFT. Default : True.
        
        window : str
            Window for treating boundaries. If None, assumes periodic boundaries. If not None, currently implements Tukey window
        
        alpha : float
            Alpha value for the tukey window. Relevant only when a tukey window is applied.
        
        Returns
        -------
        Xqdata : Ndarray
            Xqdata[0],Xqdata[1] ... are spatial frequencies and Xqdata[-1] is the spectral density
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
        """
        Computes the autocovariance function for the given 2D or 3D image along with real-space distance.
        
        Returns
        -------
        ACFdata (numpy.Ndarray): ACFdata[0],ACFdata[1] ... are distances and ACFdata[-1] is the autocovariance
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
        Tesselate N copies of the image in 2D/3D. For periodicity. Similar to tesselated in PointDistribution.
        
        Returns
        -------
        tesselated (numpy.Ndarray): (2*N+1)Boxsize[0] x (2*N+1)Boxsize[1] array if 2D else (2*N+1)Boxsize[0] x (2*N+1)Boxsize[1] x (2*N+1)Boxsize[2].
        """
        ranges = [np.arange(-copies, copies + 1) for _ in range(self.ndim)]
        grid = np.array(np.meshgrid(*ranges))
        tessellated = np.kron(np.ones_like(grid[0]),self.image)
        return tessellated
    
    def Hyperuniformity_data(self,hud_class=False, pad=2,roi=20,fwhm=True,**kwargs):
        """
        Spectral width (FWHM) and hyperuniformity index H of the phase distribution.

        Thin wrapper around ``Statistics.fwhm_and_H``, which holds the full description of the estimator, its model and its limitations. 
        This method computes the angularly averaged spectral density first if it is not already available, prints a summary, and returns the raw result.

        The hyperuniformity index is ``H = X0 / X(q_peak)``, obtained by fitting ``X(q) = X0 + A q**alpha`` to the small-``q`` data, where
        ``X(q_peak)`` is the height of the first dominant structural peak. H is dimensionless and non-negative: ``H = 0`` means the zero-wavevector
        level lies below what this measurement can resolve, **not** that the structure is perfectly hyperuniform. Pass ``fit_param=True`` to print
        the resolution ``sigma_H`` alongside it, and quote the pair.

        Parameters
        ----------
        hud_class : bool, optional
            If True, also return the amplitude ``A`` and exponent ``alpha`` of
            the small-``q`` fit. ``alpha`` classifies the hyperuniformity:
            greater than 1 is class I, equal to 1 class II, between 0 and 1 class III. Default is False.
        pad : int, optional
            Number of leading q bins to skip, i.e. the points closest to
            ``q = 0`` where the angular average is least reliable. Default is 2.
        roi : int, optional
            Half-width, in samples, of the window around the structural peak
            searched for the half-maximum crossings. Default is 20.
        fwhm : bool, optional
            If True, prepend the spectral width to the returned array.
            Default is True.
        **kwargs
            Forwarded to ``Statistics.fwhm_and_H``. Recognised keys and their
            defaults here: ``q_ind_max`` (None), ``q_fit_max`` (None),
            ``q_fit_frac`` (0.45), ``smooth`` (False), ``smooth_window`` (5),
            ``peak_factor`` (0.5), ``fit_param`` (False).

            The small-``q`` fit window is chosen automatically as
            ``q < q_fit_frac * q_peak``, so it scales with the structure rather
            than with the FFT grid and needs no per-dataset tuning. Override it
            with ``q_fit_max`` in physical ``q`` units, or with ``q_ind_max``
            by index; an index window is tied to the pixel grid and will not be
            comparable between images of different size.

        Returns
        -------
        ndarray or float
            - ``fwhm=True,  hud_class=False`` : ``[fwhm, H]``
            - ``fwhm=True,  hud_class=True``  : ``[fwhm, H, A, alpha]``
            - ``fwhm=False, hud_class=False`` : ``H``, as a float
            - ``fwhm=False, hud_class=True``  : ``[H, A, alpha]``

            ``fwhm`` is NaN if the structural peak does not reach the
            half-maximum level.

        See Also
        --------
        Statistics.fwhm_and_H : the estimator, with its full documentation.
        ReciprocalSpace : computes and stores ``self.Xq_averaged``.

        Examples
        --------
        >>> fwhm, H = phase.Hyperuniformity_data()
        >>> fwhm, H, A, alpha = phase.Hyperuniformity_data(hud_class=True,
        ...                                                fit_param=True)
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
        """
        Un-normalized translational order metric for the given phase distribution. It quantifies "ordered-ness" in a system and vanishes for a poisson point process. For crystalline, poly-crystalline type processes, it diverges in the thermodynamic limit.
        \\tau = (1/(2pi D)^d)\\int^{\\infty}_0 |S(q)|^2 q^{d-1} dq
        Here, tau is computed using the angular-averaged spectral density and since the integration is from q \\in [0,\\infty], this metric is dependent on the largest `q_threshold` used in numerical integration. 

        Parameters
        ----------

        q_threshold : float
            Largest q used for the summation. Default : sqrt(2) * q_max
        
        pad : int
            First M values from X[0,0] that need to be ignored. Default : 0

        D : float
            Characteristic length (in microns). Decides the normalization for tau.
        
        Returns
        -------
        tau : float
            Translational order metric

        """
        pre_factor = kwargs.get('pre_factor',1.0)
        if not hasattr(self, 'Xq_averaged'):
            Xq = self.ReciprocalSpace()
        q_threshold = np.nanmax(self.Xq_averaged[:,0]) if q_threshold is None else q_threshold
        tau = stats.tau(self.Xq_averaged,spectrum_type='xq',pad=pad,dim=self.ndim,q_max = q_threshold, pre_factor=pre_factor, D=D, phi=self.volumefraction)
        return tau
    
    def Dmean_from_q(self,factor=1,kmax=100):
        """
        Calculate mean center-to-center distance of objects from Spectral density X(q).
        """
        if not hasattr(self, 'Xq_averaged'):
            Xq = self.ReciprocalSpace()
        Dmean = stats.dmean_from_qpeak(self.Xq_averaged,factor=factor)
        print ('Mean center-to-center distance = {d}'.format(d=Dmean))
        return np.float32(Dmean)
    
    def SphericalContactDistribution(self,r_max=None, n_r=None,edge_correction=True):
        r"""
        Computes Spherical Contact Distribution H(r) for a porous object (2D or 3D). 
        For each :math:`r \geq 0`, :math:`H(r)` is the probability that the minimum distance
        from a uniformly random point of the pore phase to the solid phase is at most
        :math:`r`. It increases monotonically from 0 to 1, and its derivative
        :math:`\mathrm{d}H/\mathrm{d}r` is the pore-size density.

        Parameters
        ----------
        r_max : float, default: largest pore-to-solid distance in the image
            Largest radius evaluated, in the same units as ``resolution``.

        n_r : int, optional
            Number of radii sampled between 0 and ``r_max``. If None, radii are spaced by one voxel. 
            The distance transform is continuous, so :math:`H(r)` can be sampled as finely as wanted at no extra cost.

        edge_correction : bool, default: ``True``
            Restrict the sample to pore voxels at least ``r_max`` from the image border (minus sampling). 

        Returns
        -------
        scd : numpy.ndarray
            Array of shape ``(N, 2)``. First column is the radius, second is :math:`H(r)`.
        """
        scd = stats.SphericalContactDistribution(self.image,self.resolution,r_max=r_max, n_r=n_r,edge_correction=edge_correction)
        return scd

    def Percolation(self,phase_ind,connectivity=1):
        r"""
        Cluster statistics of the given phase describing how many clusters and how much of the given phase is in the largest one, and whether that phase spans the domain along each axis in 2D/3D.
    
        Parameters
        ----------
        phase_ind : int, default: ``0``
            Value identifying the phase to analyse. 0 is the pore phase by convention.
        connectivity : int, default: ``1``
            1 for face connectivity (4 neighbours in 2D, 6 in 3D), 2 for face + corners (8 neighbours in 2D, 26 in 3D).
    
        Returns
        -------
        dict
            ``n_clusters``, ``largest_fraction`` (of the phase, not of the image) and ``spans``, a list of one bool per axis.
        """
        return stats.percolation(self.image, phase=phase_ind,connectivity=connectivity)

    def volume_fraction_variance(self,R_list, phase=1):
        r"""
        Local volume-fraction variance :math:`\sigma^2_\tau(R)` of a two-phase medium. Similar to its point distribution counterpart.
        Measure the variance of the fraction of `phase` inside a spherical window of radius :math:`R`.
    
        The phase-field counterpart of :func:`number_variance`. In :math:`d` dimensions
        :math:`\sigma^2_\tau \sim R^{-d}` for a non-hyperuniform medium and
        :math:`\sim R^{-(d+1)}` for a hyperuniform one. Evaluated at every window position by FFT convolution, so no sampling noise.
    
        Parameters
        ----------
        R_list : array_like
            Window radii, in the same units as ``resolution``.
        phase : int, default: ``1``
            Value identifying the phase whose fraction is measured.
    
        Returns
        -------
        ndarray of shape ``(len(R_list), 2)``
            Column 0 is :math:`R`, column 1 is :math:`\sigma^2_\tau(R)`.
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
        Chord lengths of `phase` measured along lines parallel to each axis.
        The mean chord length is tied to the specific surface :math:`s`:
        :math:`\bar{\ell} = \pi \phi / s` in 2D and :math:`4 \phi / s` in 3D, which makes it an independent check on any surface-area estimate. 
        Returning per-axis lists also exposes anisotropy, which direction-averaged descriptors cannot.
    
        Parameters
        ----------
        phase_ind : int, default: ``0``
            Value identifying the phase to analyse. 0 is the pore phase by convention.
        axis : int, optional
            Restrict to one axis. If None, all axes are returned.
    
        Returns
        -------
        ndarray
            1D array of chord lengths in physical units along each axes.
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
        :math:`r`, placed at random, lies entirely inside `phase`.
    
        Measures linear connectivity, which two-point statistics miss: two media can share
        an :math:`S_2(r)` and differ completely in whether a phase is connected.
    
        Parameters
        ----------
        phase_ind : int, default: ``0``
            Value identifying the phase to analyse. 0 is the pore phase by convention.
        r_max : float, optional
            Largest segment length. Defaults to the longest chord present.
    
        Returns
        -------
        ndarray of shape ``(N, 2)``
            Column 0 is :math:`r`, column 1 is :math:`L(r)` normalised to :math:`L(0) = 1`.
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
        Subtracts a linear background from the input phase distribution in 2D/3D. Removes large-scale brightness gradients typical in SEM shading, tilt, charging etc.
        """
        grids = np.meshgrid(*[np.linspace(-1, 1, n) for n in self.BoxSize], indexing="ij")
        A = np.stack([np.ones(self.image.size)] + [g.ravel() for g in grids], axis=1)
        coef, *_ = np.linalg.lstsq(A, self.image.ravel(), rcond=None)
        self.image = self.image - (A @ coef).reshape(self.BoxSize)
        print ('Removed background')
        return None