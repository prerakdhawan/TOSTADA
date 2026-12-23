import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import ScalarFormatter
from tostada.PhaseDistribution import PhaseDistribution
from tostada.PointDistribution import PointDistribution
import tostada.Statistics as stats
from tostada.Statistics import Morphology
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
import matplotlib.patches as Patch
import matplotlib.cm as cm
from skimage.measure import marching_cubes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  
from matplotlib.colors import to_rgb   
from mpl_toolkits.axes_grid1 import make_axes_locatable

class Visualize:
    """
    Visualization module for tostada.

    Accepts one :class:`~tostada.PointDistribution.PointDistribution` or :class:`~tostada.PhaseDistribution.PhaseDistribution`,
    or several of them. With several, :meth:`plot_distribution`, :meth:`plot_reciprocal_space`,
    and :meth:`plot_real_space_correlation` compare them on aligned panels if ``ax`` is not given.
    All other methods use the first distribution only.

    Parameters
    ----------
    *distributions : ~tostada.PointDistribution.PointDistribution or ~tostada.PhaseDistribution.PhaseDistribution
        One or more distributions, given as separate arguments or as one list or tuple.

    Attributes
    ----------
    distributions : list
        All given distributions.

    distribution : ~tostada.PointDistribution.PointDistribution or ~tostada.PhaseDistribution.PhaseDistribution
        The first distribution.

    Examples
    --------
    >>> Visualize(phase1)
    >>> Visualize(phase1, phase2)      # comparison
    >>> Visualize([phase1, phase2])    # same, from a list
    """
    def __init__(self, *distributions):
        if (len(distributions) == 1) and isinstance(distributions[0], (list, tuple)):
            distributions = tuple(distributions[0])
        if (len(distributions) == 0):
            raise ValueError('Visualize needs at least one distribution.')
        self.distributions = list(distributions)
        self.distribution  = self.distributions[0]

    def _panel_grid(self, nrows, ncols, panel=(6.5, 5.5),cb_frac=0.05, figsize=None):
        fig = plt.figure(figsize=figsize or (panel[0]*ncols, panel[1]*nrows),layout='constrained')
        gs  = fig.add_gridspec(nrows, 2*ncols, width_ratios=[1.0, cb_frac]*ncols)
        axes  = np.empty((nrows, ncols), dtype=object)
        cbars = np.empty((nrows, ncols), dtype=object)
        for i in range(nrows):
            for j in range(ncols):
                axes[i, j]  = fig.add_subplot(gs[i, 2*j])
                cbars[i, j] = fig.add_subplot(gs[i, 2*j + 1])
                cbars[i, j].set_axis_off()
        return fig, axes, cbars

    @staticmethod
    def _draw_cbar(ax, mappable, cbar_ax=None):
        if cbar_ax is not None:
            cbar_ax.set_axis_on()
            return ax.figure.colorbar(mappable, cax=cbar_ax)
        return ax.figure.colorbar(mappable, ax=ax)

    @staticmethod
    def _harmonise(axes, share_scale=True, share_limits=True, equal_aspect=False):
        """
        Makes a row/column of panels actually comparable:
          share_scale  : one colour normalisation across all heatmaps. Without this,
                         two maps with independent vmin/vmax LOOK comparable and are not.
          share_limits : common x/y ranges, so a feature at the same q sits at the
                         same pixel in every panel.
        Returns the mappables found, for a shared colorbar.
        """
        maps = []
        for a in axes:
            m = (a.images[0] if len(a.images)
                 else (a.collections[0] if len(a.collections) else None))
            if (m is not None) and (m.get_array() is not None):
                maps.append(m)
        if share_scale and (len(maps) > 1):
            lo = min(m.get_clim()[0] for m in maps)
            hi = max(m.get_clim()[1] for m in maps)
            for m in maps:
                m.set_clim(lo, hi)
        if share_limits and (len(axes) > 1):
            xl = (min(a.get_xlim()[0] for a in axes), max(a.get_xlim()[1] for a in axes))
            yl = (min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes))
            for a in axes:
                a.set_xlim(xl); a.set_ylim(yl)
        if equal_aspect:
            for a in axes:
                a.set_aspect('equal')
        return maps
    
    def plot_distribution(self,ax=None,cmap='viridis',facecolor='tab:olive',view3D=False, share_scale=True, **kwargs):
        """
        Plots a :class:`~tostada.PhaseDistribution.PhaseDistribution`
        or a :class:`~tostada.PointDistribution.PointDistribution` (with fixed diameter).
        For 3D phase data, plots only a 2D slice unless ``view3D`` is ``True``.
        For a 3D :class:`~tostada.PointDistribution.PointDistribution`,
        ``view3D=True`` plots the 3D scattering data using matplotlib's 3D tools.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        cmap : str or matplotlib.colors.Colormap, default: 'viridis'
            Colormap for a :class:`~tostada.PhaseDistribution.PhaseDistribution`.

        facecolor : str or tuple, default: 'tab:olive'
            Color of the discrete particles of a :class:`~tostada.PointDistribution.PointDistribution`.

        view3D : bool, default: False
            For 3D points and phases. Creates a 3D visualization of the geometry. Uses marching cubes for phases.

        share_scale : bool, default: True
            With several distributions, force one color normalization across all panels so the colors are actually comparable.

        **kwargs : dict, optional
            Additional plotting options:

            - ``interpolation`` (str, default: ``'nearest'``): Interpolation of the phase image.
            - ``z0`` (float, default: ``Lz//2``): Position of the 2D slice for 3D phase data.
            - ``level``, ``step_size``: Iso-value (default: midpoint of the image values) and mesh stride (default: ``3``) for 3D phases with ``view3D=True``.
            - ``render``, ``color_by``: Rendering mode (default: ``'auto'``) and per-particle values (default: ``None``) for 3D points with ``view3D=True``.

        Returns
        -------
        matplotlib.axes.Axes or ~numpy.ndarray
            The axes of the plot, or an array of axes of shape ``(n,)`` for ``n`` distributions.
        """
        n = len(self.distributions)
        if (n > 1) and (ax is None):
            fig, axes, cbars = self._panel_grid(1, n, panel=(7.0, 7.0)) 
            axes = axes.ravel()
            cbars = cbars.ravel()   
            for d, a,cb in zip(self.distributions, axes,cbars):
                Visualize(d).plot_distribution(ax=a, cmap=cmap, facecolor=facecolor,view3D=view3D, 
                                               colorbar=(not share_scale), cbar_ax=cb,**kwargs)
            maps = self._harmonise(axes, share_scale=share_scale, equal_aspect=True)
            if share_scale and maps:
                cbars[-1].set_axis_on()
                fig.colorbar(maps[0],cax=cbars[-1])
            return axes 
        if ax is None and not view3D:
            fig, _ax, _cb = self._panel_grid(1, 1, panel=(6.0, 6.0))
            ax = _ax[0, 0]
            kwargs.setdefault('cbar_ax', _cb[0, 0]) 
        if isinstance(self.distribution, PointDistribution):
            return self._plot_pointdistribution(ax,facecolor,view3D=view3D,**kwargs)
        elif isinstance(self.distribution, PhaseDistribution):
            return self._plot_phasedistribution(ax,cmap=cmap,view3D=view3D,**kwargs)
        else:
            raise ValueError("Unsupported class type. Please provide an instance of PointDistribution or PhaseDistribution.")
    
    def plot_reciprocal_space(self,ax=None,kmax=60,vmax=None,cmap='cividis',share_scale=True,**kwargs):
        r"""
        Plots reciprocal space data of the distribution and its angular-average.
        If :class:`~tostada.PointDistribution.PointDistribution`, plots the structure factor :math:`\tilde{S}(q)`.
        If :class:`~tostada.PhaseDistribution.PhaseDistribution`, plots the spectral density :math:`\tilde{\chi}_V(q)`.
        If 3D, plots the central 2D slice of :math:`\tilde{\chi}_V(q)` or :math:`\tilde{S}(q)`.

        Parameters
        ----------
        ax : list of matplotlib.axes.Axes, optional
            Two Matplotlib axes, for the 2D map and the angular average. Can be used to combine several plots.
            If not provided, creates a new figure.

        kmax : float, default: 60
            Maximum wave number shown in both plots.
            For a :class:`~tostada.PointDistribution.PointDistribution`, :math:`\tilde{S}(q)` is also computed up to this value,
            unless it has already been computed.

        vmax : float, default: None
            Maximum value of the color scale of the 2D map.

        cmap : str or matplotlib.colors.Colormap, default: 'cividis'
            Colormap for the 2D map.

        share_scale : bool, default: True
            With several distributions, force one color normalization across all panels so the colors are actually comparable.

        **kwargs : dict, optional
            Only used for a :class:`~tostada.PhaseDistribution.PhaseDistribution`,
            passed to :meth:`~tostada.PhaseDistribution.PhaseDistribution.ReciprocalSpace`:

            - ``window`` (str, default: ``None``): Window for treating the boundaries. ``None`` assumes periodic boundaries.
            - ``alpha`` (float, default: ``0.1``): Parameter of the Tukey window.
            - ``form_factor`` (bool, default: ``True``): Scales the spectral density with the form factor of the pixels.

        Returns
        -------
        list or ~numpy.ndarray
            The two axes, or an array of axes of shape ``(n, 2)`` for ``n`` distributions.
        """
        n = len(self.distributions)
        if (n > 1) and (ax is None):
            fig, axes, cbars = self._panel_grid(n, 2, panel=(6.5, 6.0))
            for d, row,cbrow in zip(self.distributions, axes,cbars):
                Visualize(d).plot_reciprocal_space(ax=list(row), kmax=kmax,vmax=vmax, cmap=cmap,cbar_ax=cbrow[0], **kwargs)
            self._harmonise(axes[:, 0], share_scale=share_scale, equal_aspect=True)
            self._harmonise(axes[:, 1], share_scale=False, share_limits=True)
            return axes  
        
        if ax is None:
            #fig, ax = plt.subplots(figsize=(7, 6))
            fig, _ax, _cb = self._panel_grid(1, 2, panel=(6.5, 6.0)) 
            ax1, ax2 = _ax[0, 0], _ax[0, 1]     
            kwargs.setdefault('cbar_ax', _cb[0, 0]) 
        else:
            ax1, ax2 = ax
        if isinstance(self.distribution, PointDistribution):
            #return self._plot_structurefactor(ax,kmax,vmax,cmap)
            return self._plot_structurefactor([ax1,ax2],kmax,vmax,cmap)
        elif isinstance(self.distribution, PhaseDistribution):
            #return self._plot_spectraldensity(ax,kmax,vmax,cmap)
            return self._plot_spectraldensity([ax1,ax2],kmax,vmax,cmap,**kwargs)
        else:
            raise ValueError("Unsupported class type. Please provide an instance of PointDistribution or PhaseDistribution.")
        
    def plot_real_space_correlation(self,ax=None,dr=None,Rmax=None,vmax=2,cmap='cividis',share_scale=True,**kwargs):
        r"""
        Plots real space two-point statistics of the dataset: a 2D map and its angular average.

        If :class:`~tostada.PointDistribution.PointDistribution`, plots the pair correlation function :math:`G_2(\mathbf{r})`,
        normalized such that an uncorrelated point set gives :math:`G_2 = 1`,
        see :meth:`~tostada.PointDistribution.PointDistribution.Pair_correlation`. Only 2D point distributions are supported.

        If :class:`~tostada.PhaseDistribution.PhaseDistribution`, plots the autocovariance
        :math:`\chi_V(\mathbf{r}) = S_2(\mathbf{r}) - \phi^2`, computed via FFT assuming periodic boundaries,
        see :meth:`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`. If 3D, plots the central 2D slice.

        Parameters
        ----------
        ax : list of matplotlib.axes.Axes, optional
            Two Matplotlib axes, for the 2D map and the angular average. Can be used to combine several plots.
            If not provided, creates a new figure.

        dr : float, default: None
            Bin width of the angular average.
            If ``None``, ``np.sqrt(2)*6*dmean/100`` for points and ``np.sqrt(2)*resolution`` for phases.

        Rmax : float, default: None
            Range of the plots. For a :class:`~tostada.PointDistribution.PointDistribution`,
            it is also the side length of the histogram window. If ``None``, ``Lx/4``.

        vmax : float, default: 2
            Maximum value of the color scale of the 2D map.
            The default suits :math:`G_2`; for a :class:`~tostada.PhaseDistribution.PhaseDistribution` pass ``vmax=None``.

        cmap : str or matplotlib.colors.Colormap, default: 'cividis'
            Colormap for the 2D map.

        share_scale : bool, default: True
            With several distributions, force one color normalization across all panels so the colors are actually comparable.

        **kwargs : dict, optional
            Only used for a :class:`~tostada.PointDistribution.PointDistribution`:

            - ``custom_bins`` (:class:`~numpy.ndarray`, default: ``None``): 1D array of bin edges, used for every axis.
            - ``is_periodic`` (bool, default: ``False``): Whether the point set lives on a periodic box.

        Returns
        -------
        list or ~numpy.ndarray
            The two axes, or an array of axes of shape ``(n, 2)`` for ``n`` distributions.
        """
        n = len(self.distributions)  
        if (n > 1) and (ax is None): 
            fig, axes,cbars = self._panel_grid(n, 2, panel=(5, 5))
            for d, row,cbrow in zip(self.distributions, axes,cbars):
                Visualize(d).plot_real_space_correlation(ax=list(row),dr=dr ,Rmax=Rmax,vmax=vmax, cmap=cmap,cbar_ax=cbrow[0], **kwargs)
            self._harmonise(axes[:, 0], share_scale=share_scale, equal_aspect=True)
            self._harmonise(axes[:, 1], share_scale=False, share_limits=True)
            return axes  

        if ax is None:
            #fig, ax = plt.subplots(figsize=(7, 6))
            fig, _ax, _cb = self._panel_grid(1, 2, panel=(6.5, 6.0)) 
            ax1, ax2 = _ax[0, 0], _ax[0, 1]  
            kwargs.setdefault('cbar_ax', _cb[0, 0]) 
        else:
            ax1,ax2 = ax
        if (Rmax is None):
            Rmax = self.distribution.Lx/4
        if isinstance(self.distribution, PointDistribution):
            custom_bins = kwargs.get('custom_bins',None)
            is_periodic = kwargs.get('is_periodic',False)
            #return self._plot_structurefactor(ax,kmax,vmax,cmap)
            return self._plot_g2r([ax1,ax2],dr,Rmax,is_periodic,custom_bins,vmax,cmap)
        elif isinstance(self.distribution, PhaseDistribution):
            #return self._plot_spectraldensity(ax,kmax,vmax,cmap)
            return self._plot_ACF([ax1,ax2],dr,Rmax,vmax,cmap,**kwargs)
        else:
            raise ValueError("Unsupported class type. Please provide an instance of PointDistribution or PhaseDistribution.")

    def _plot_pointdistribution(self,ax,facecolor,**kwargs):
        view3D = kwargs.pop('view3D', False)
        kwargs.pop('cbar_ax', None); kwargs.pop('colorbar', None)
        ndim = getattr(self.distribution, 'ndim', self.distribution.positions.shape[1])
        if view3D:
            if (ndim == 3):
                return self._plot_points_3D(ax, facecolor, **kwargs)
        ax.scatter(self.distribution.positions[:,0], self.distribution.positions[:,1],**kwargs)

        patches = [Circle((xi, yi), radius=self.distribution.diameter/2) for xi, yi in zip(self.distribution.positions[:,0], self.distribution.positions[:,1])]
        collection = PatchCollection(patches,
                                    facecolor=facecolor,
                                    edgecolor='k',
                                    alpha=1)
        ax.add_collection(collection)
        ax.set_title('Point Distribution, mean interparticle distance = {D}'.format(D=self.distribution.dmean))
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)',fontsize=15)
        ax.set_ylabel('Y ($\\mathrm{\\mu}$m)',fontsize=15)
        return ax

    def _plot_phasedistribution(self,ax,cmap,**kwargs):
        "Check for 3D"
        interpolation = kwargs.get('interpolation','nearest')
        cbar_ax = kwargs.pop('cbar_ax', None); colorbar = kwargs.pop('colorbar', True)
        view3D = kwargs.get('view3D', False)
        if view3D:
            if (self.distribution.ndim == 3):
                return self._plot_phase_isosurface(ax, **kwargs)
        if (self.distribution.ndim==2):
            cax = ax.imshow(self.distribution.image.T/np.max(self.distribution.image), origin='lower',
                            extent=[0,self.distribution.Lx,0,self.distribution.Ly],cmap = cmap,interpolation=interpolation)
        else:
            z0 = kwargs.get('z0',self.distribution.Lz//2)
            print ('3D Data. Plotting for z={z0} slice'.format(z0=z0))
            cax = ax.imshow(self.distribution.image[:,:,np.int32(z0/self.distribution.resolution)].T/np.max(self.distribution.image),
                            aspect='auto', origin='lower',
                            extent=[0,self.distribution.Lx,0,self.distribution.Ly], cmap=cmap,interpolation=interpolation)
        if colorbar:
            self._draw_cbar(ax, cax, cbar_ax)
        ax.set_title('Phase Distribution')
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)',fontsize=15)
        ax.set_ylabel('Y ($\\mathrm{\\mu}$m)',fontsize=15)
        return ax
    
    @staticmethod
    def _unit_sphere_quads(n_theta=10, n_phi=20):
        """
        Quadrilateral faces of a unit sphere centred at the origin, as an array of shape (n_theta*n_phi, 4, 3). Built once and reused for every particle.
        """
        theta = np.linspace(0.0, np.pi,       n_theta + 1)
        phi   = np.linspace(0.0, 2.0*np.pi,   n_phi   + 1)
        T, P  = np.meshgrid(theta, phi, indexing='ij')
        pts = np.stack([np.sin(T)*np.cos(P),np.sin(T)*np.sin(P),np.cos(T)], axis=-1)
        quads = np.stack([pts[:-1, :-1], pts[1:, :-1],pts[1:,  1: ], pts[:-1, 1: ]], axis=2)
        return quads.reshape(-1, 4, 3)

    @staticmethod
    def _ensure_axes3d(ax=None, figsize=(8, 8)):
        """
        Returns an Axes3D. Creates one if ax is None; if ax is a plain 2D axes it is replaced in place (same subplot slot) 
        so that combining with other subplots still works. A 3D axes is passed through untouched.
        """
        if ax is None:
            fig = plt.figure(figsize=figsize)
            return fig.add_subplot(1, 1, 1, projection='3d')
        if getattr(ax, 'name', None) == '3d':
            return ax
        fig = ax.figure
        ss  = ax.get_subplotspec() if hasattr(ax, 'get_subplotspec') else None
        pos = ax.get_position()
        fig.delaxes(ax)
        return fig.add_subplot(ss, projection='3d') if ss is not None \
               else fig.add_axes(pos, projection='3d')
    
    def _plot_phase_isosurface(self, ax=None, **kwargs):
        """
        Renders the interface of a 3D PhaseDistribution as a triangulated isosurface obtained by marching cubes. Called from plot_distribution(view3D=True).

        Parameters (all optional, passed through **kwargs)
        ----------
        level : float
            Iso-value of the surface. Default : midpoint between image min and max, i.e. 0.5 for a binary (0/1) phase field.
        step_size : int
            Marching-cubes stride. Larger = coarser mesh, much faster. Default : 3
        color, edgecolor, alpha, shade, lw : matplotlib surface styling
        box_aspect : list of 3 floats
            Default : physical box (Lx, Ly, Lz), so the render is not distorted. Pass [1,1,1] to force a cube.
        """
        save_mesh = kwargs.get('save_mesh',False)
        img = np.asarray(self.distribution.image, dtype=np.float32)
        level     = kwargs.get('level', 0.5*(float(img.min()) + float(img.max())))
        step_size = kwargs.get('step_size', 3)
        res       = self.distribution.resolution
        spacing   = kwargs.get('spacing', (res, res, res))
        # marching_cubes raises a cryptic error on a single-phase volume : catch it early
        if not (img.min() < level < img.max()):
            raise ValueError('No isosurface at level={l} : image range is [{a}, {b}].'.format(
                              l=level, a=img.min(), b=img.max()))
        verts, faces, normals, values = marching_cubes(img, level=level,spacing=spacing,step_size=step_size)
        ax = self._ensure_axes3d(ax, figsize=kwargs.get('figsize', (8, 8)))
        ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2],
                        color     = kwargs.get('color', 'grey'),
                        edgecolor = kwargs.get('edgecolor', 'none'),
                        alpha     = kwargs.get('alpha', 1),
                        shade     = kwargs.get('shade', True),
                        lw        = kwargs.get('lw', 0))

        ax.set_xlim(0, self.distribution.Lx)
        ax.set_ylim(0, self.distribution.Ly)
        ax.set_zlim(0, self.distribution.Lz)
        ax.set_box_aspect(kwargs.get('box_aspect',[self.distribution.Lx, self.distribution.Ly, self.distribution.Lz]))
        ax.set_title('Phase Distribution (isosurface, level={l})'.format(l=np.around(level, 3)))
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)', fontsize=13)
        ax.set_ylabel('Y ($\\mathrm{\\mu}$m)', fontsize=13)
        ax.set_zlabel('Z ($\\mathrm{\\mu}$m)', fontsize=13)
        # stash the mesh : useful later for STL / mesh-based solver export
        if save_mesh:
            print ('mesh available at self.mesh')
            self.mesh = (verts, faces, normals, values) 
        return ax

    def _plot_points_3D(self, ax, facecolor, **kwargs):
        """
        Renders a 3D PointDistribution as true spheres of the physical particle diameter. Called from plot_distribution(view3D=True).

        Parameters (all optional, passed through **kwargs)
        ----------
        render : {'auto','spheres','scatter'}
            'spheres' = true geometry (exact, heavier). 'scatter' = point markers
            (fast, size only approximate). 'auto' falls back to 'scatter' above ~400k faces. Default : 'auto'
        n_theta, n_phi : int
            Sphere tessellation. Default : 10, 20 (= 200 faces per particle).
        color_by : array_like of length N
            Per-particle scalar (e.g. a Minkowski metric) mapped through `cmap`.
        cmap, vmin, vmax : colour mapping for `color_by`
        shade : bool
            Lambertian shading of the spheres. Default : True
        alpha, edgecolor, lw, box_aspect, figsize : styling
        """
        pos = np.asarray(self.distribution.positions, dtype=float)
        if (pos.shape[1] < 3):
            raise ValueError('positions are not 3D : got shape {s}.'.format(s=pos.shape))
        N = pos.shape[0]
        diam  = getattr(self.distribution, 'diameters', None)
        radii = (np.full(N, self.distribution.diameter/2.0) if diam is None
                 else np.asarray(diam, dtype=float).reshape(N)/2.0)

        n_theta = kwargs.get('n_theta', 10)
        n_phi   = kwargs.get('n_phi',   20)
        render  = kwargs.get('render', 'auto')
        if (render == 'auto'):
            render = 'spheres' if (N*n_theta*n_phi <= 400000) else 'scatter'

        # per-particle base colour
        color_by = kwargs.get('color_by', None)
        if color_by is not None:
            cmap  = plt.get_cmap(kwargs.get('cmap', 'turbo'))
            cvals = np.asarray(color_by, dtype=float).reshape(N)
            norm  = plt.Normalize(vmin=kwargs.get('vmin', np.min(cvals)),
                                  vmax=kwargs.get('vmax', np.max(cvals)))
            base_rgb = cmap(norm(cvals))[:, :3]
        else:
            base_rgb = np.tile(np.asarray(to_rgb(facecolor)), (N, 1))

        ax = self._ensure_axes3d(ax, figsize=kwargs.get('figsize', (8, 8)))

        if (render == 'spheres'):
            unit  = self._unit_sphere_quads(n_theta, n_phi)
            M     = unit.shape[0]
            quads = (pos[:, None, None, :] + radii[:, None, None, None]*unit[None, :, :, :])
            quads = quads.reshape(-1, 4, 3)
            if kwargs.get('shade', True):
                light  = np.asarray(kwargs.get('light_dir', (0.3, 0.3, 1.0)), dtype=float)
                light /= np.linalg.norm(light)
                fn     = unit.mean(axis=1)
                fn    /= np.linalg.norm(fn, axis=1, keepdims=True) 
                ambient = kwargs.get('ambient', 0.45)
                shade   = ambient + (1.0 - ambient)*np.clip(fn @ light, 0.0, 1.0)
            else:
                shade = np.ones(M)

            rgb = np.clip((base_rgb[:, None, :]*shade[None, :, None]).reshape(-1, 3), 0.0, 1.0)

            coll = Poly3DCollection(quads, facecolors=rgb,
                                    edgecolor  = kwargs.get('edgecolor', 'none'),
                                    linewidths = kwargs.get('lw', 0),
                                    alpha      = kwargs.get('alpha', None))
            ax.add_collection3d(coll)
        else:
            ax.scatter(pos[:,0], pos[:,1], pos[:,2],
                       s=kwargs.get('s', 20), c=base_rgb,
                       depthshade=kwargs.get('shade', True))

        Lx = getattr(self.distribution, 'Lx', pos[:,0].max())
        Ly = getattr(self.distribution, 'Ly', pos[:,1].max())
        Lz = getattr(self.distribution, 'Lz', pos[:,2].max())
        ax.set_xlim(-self.distribution.BoxSize[0]/2, self.distribution.BoxSize[0]/2)
        ax.set_ylim(-self.distribution.BoxSize[1]/2, self.distribution.BoxSize[1]/2)
        ax.set_zlim(-self.distribution.BoxSize[2]/2, self.distribution.BoxSize[2]/2)
        ax.set_box_aspect(kwargs.get('box_aspect', [Lx, Ly, Lz]))
        ax.set_title('Point Distribution (3D), N = {n}, mean interparticle distance = {D}'.format(
                      n=N, D=np.around(getattr(self.distribution, 'dmean', np.nan), 3)))
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)', fontsize=13)
        ax.set_ylabel('Y ($\\mathrm{\\mu}$m)', fontsize=13)
        ax.set_zlabel('Z ($\\mathrm{\\mu}$m)', fontsize=13)
        return ax
    
    def _plot_spectraldensity(self,ax,kmax,
                              vmax,cmap,**kwargs):
        cbar_ax = kwargs.pop('cbar_ax',None)
        Xq_ = self.distribution.ReciprocalSpace(**kwargs)
        Xq = Xq_[0]
        if (self.distribution.ndim==2):
            cax = ax[0].pcolormesh(Xq[0],Xq[1],Xq[2],vmax=vmax,cmap=cmap)
        else:
            print ('3D data. Plotting for qy=0 slice')
            cax = ax[0].pcolormesh(Xq[0][:,:,int(Xq[2].shape[2]/2)],
                                   Xq[1][:,:,int(Xq[2].shape[2]/2)],
                                   Xq[3][:,:,int(Xq[3].shape[2]/2)],vmax=vmax,cmap=cmap)
            
        self._draw_cbar(ax[0], cax, cbar_ax)
        ax[0].set_title('Reciprocal Space, Spectral density $\\tilde{X}(\\mathbf{q})$')#'Point Distribution, mean interparticle distance = {D}'.format(self.distribution.dmean))
        ax[0].set_xlabel('$q_{x}$ ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=15)
        ax[0].set_ylabel('$q_{y}$ ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=15)
        ax[0].set_xlim(-kmax,kmax)
        ax[0].set_ylim(-kmax,kmax)

        Xq_averaged = Xq_[1]
        ax[1].plot(Xq_averaged[:,0],Xq_averaged[:,1])
        ax[1].set_xlim(0,kmax)
        ax[1].set_xlabel('|q| ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=14)
        ax[1].set_ylabel('$\\tilde{X}(|\\mathbf{q}|)$',fontsize=14)
        return ax
    
    def _plot_structurefactor(self,ax,kmax,
                              vmax,cmap,**kwargs):
        if not hasattr(self.distribution, 'Sq_averaged'):
            Sq = self.distribution.ReciprocalSpace(kmax=kmax)
        #TODO: if there is already a computed Sq, kmax might differ -> therefore plot will be inconsistent with the requested kmax
        
        if (self.distribution.ndim==2):
            cax = ax[0].pcolormesh(self.distribution.Sq[0],self.distribution.Sq[1],self.distribution.Sq[2],vmax=vmax,cmap=cmap)
        else:
            print ('3D data. Plotting for qy=0 slice')
            cax = ax[0].pcolormesh(self.distribution.Sq[0][:,:,self.distribution.Sq[2].shape[2]//2],
                                   self.distribution.Sq[1][:,:,self.distribution.Sq[2].shape[2]//2],
                                   self.distribution.Sq[3][:,:,self.distribution.Sq[3].shape[2]//2],
                                   vmax=vmax,cmap=cmap)

        self._draw_cbar(ax[0],cax,kwargs.get('cbar_ax',None))
        ax[0].set_title('Reciprocal Space, Structure Factor $S(\\mathbf{q})$')
        ax[0].set_xlabel('$q_{x}$ ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=15)
        ax[0].set_ylabel('$q_{y}$ ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=15)
        ax[0].set_xlim(-kmax,kmax)
        ax[0].set_ylim(-kmax,kmax)

        ax[1].plot(self.distribution.Sq_averaged[:,0],self.distribution.Sq_averaged[:,1])
        ax[1].set_xlim(0,kmax)
        ax[1].set_xlabel('|q| ($\\mathrm{\\mu}$m$^{-1}$)',fontsize=14)
        ax[1].set_ylabel('$\\tilde{S}(|\\mathbf{q}|)$',fontsize=14)
        return ax
    
    def _plot_g2r(self,ax, dr, Rmax, is_periodic, custom_bins,vmax,cmap,**kwargs): 
        #if not hasattr(self.distribution, 'Sq_averaged'):
        G2r = self.distribution.RealSpaceCorrelations(dr=dr,r_max=Rmax, custom_bins=custom_bins,is_periodic=is_periodic)
        cax = ax[0].pcolormesh(self.distribution.G2r[0],self.distribution.G2r[1],self.distribution.G2r[2],vmax=vmax,cmap=cmap)
        self._draw_cbar(ax[0], cax, kwargs.get('cbar_ax', None))
        ax[0].set_title('Pair correlation $G_{2}(\\mathbf{r})$')
        ax[0].set_xlabel('$x_{x}$ ($\\mathrm{\\mu}$m)',fontsize=15)
        ax[0].set_ylabel('$y_{x}$ ($\\mathrm{\\mu}$m)',fontsize=15)
        ax[0].set_xlim(-Rmax/2,Rmax/2)
        ax[0].set_ylim(-Rmax/2,Rmax/2)

        ax[1].plot(self.distribution.G2r_averaged[:,0],self.distribution.G2r_averaged[:,1])
        ax[1].set_xlim(0,Rmax)
        ax[1].set_xlabel('|r| ($\\mathrm{\\mu}$m)',fontsize=14)
        ax[1].set_ylabel('$G_{2}(|\\mathbf{r}|)$',fontsize=14)
        return ax
    
    def _plot_ACF(self,ax, dr, Rmax,vmax,cmap,**kwargs):
        cbar_ax = kwargs.pop('cbar_ax',None)
        ACF_ = self.distribution.RealSpaceCorrelations(dr=dr)
        if (self.distribution.ndim==2):
            cax = ax[0].pcolormesh(self.distribution.ACF[0],self.distribution.ACF[1],self.distribution.ACF[2],vmax=vmax,cmap=cmap)
        else:
            print ('3D data. Plotting for ry=0 slice')
            cax = ax[0].pcolormesh(self.distribution.ACF[0][:,:,self.distribution.ACF[2].shape[2]//2],
                                   self.distribution.ACF[1][:,:,self.distribution.ACF[2].shape[2]//2],
                                   self.distribution.ACF[3][:,:,self.distribution.ACF[3].shape[2]//2],
                                   vmax=vmax,cmap=cmap)
        self._draw_cbar(ax[0], cax, cbar_ax)
        ax[0].set_title('ACF $(\\mathbf{r})$')
        ax[0].set_xlabel('$x$ ($\\mathrm{\\mu}$m)',fontsize=15)
        ax[0].set_ylabel('$y$ ($\\mathrm{\\mu}$m)',fontsize=15)
        ax[0].set_xlim(-Rmax,Rmax)
        ax[0].set_ylim(-Rmax,Rmax)
        ax[1].plot(self.distribution.ACF_averaged[:,0],self.distribution.ACF_averaged[:,1])
        ax[1].set_xlim(0,Rmax/np.sqrt(2))
        ax[1].set_xlabel('|r| ($\\mathrm{\\mu}$m)',fontsize=14)
        ax[1].set_ylabel('ACF $(|\\mathbf{r}|)$',fontsize=14)
        return ax#self.fig, self.ax
    
    def plot_principal_ACF(self,ax=None,fontsize=13,**kwargs):
        r"""
        Plots the principal autocorrelation function (ACF) values (along each perpendicular axis)
        of a :class:`~tostada.PointDistribution.PointDistribution` or :class:`~tostada.PhaseDistribution.PhaseDistribution`.
        One curve :math:`C_i` is plotted per axis.

        For details, see
        :meth:`PhaseDistribution.compute_principal_ACF <tostada.PhaseDistribution.PhaseDistribution.compute_principal_ACF>`
        or :meth:`PointDistribution.compute_principal_ACF <tostada.PointDistribution.PointDistribution.compute_principal_ACF>`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        fontsize : int, default: 13
            Font size of the axis labels and the legend.

        **kwargs : dict, optional
            Passed to ``compute_principal_ACF`` of the distribution:

            - ``subtract_mean`` (bool, default: ``True``): Phases only. Only takes effect if the autocovariance has not been computed yet.
            - ``G2data`` (jax.Array, default: ``None``): Points only. Pre-computed correlation map.
            - ``width`` (int, default: ``2``): Points only. Half-thickness, in bins, of the slab averaged transverse to each cut.
            - ``r_max``, ``dr``, ``is_periodic``: Points only, passed to ``Pair_correlation`` if ``G2data`` is ``None``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 6))
        ACF = self.distribution.compute_principal_ACF(**kwargs)
        for i in range(ACF.shape[0]):
            ax.plot(ACF[i][:,0],ACF[i][:,1],label='$C_{i}$'.format(i=i))
        ax.set_xlabel('R ($\\mathrm{\\mu}$m)',fontsize=fontsize)
        ax.set_ylabel('ACF',fontsize=fontsize)
        ax.legend(fontsize=fontsize)
        return ax

    @staticmethod
    def plot_colors(color_array, ax=None,transpose=True,extent=None):
        """
        Plot colors from given R,G,B values. Can be used for plotting:

        - a single R,G,B (essentially color for a single scattering angle).
        - a set of R,G,B values for a set of scattering angles (theta, phi).

        For a color map over angles, the input can be obtained with :meth:`~tostada.color_system.ColourSystem.colorize_spectra`.

        Parameters
        ----------
        color_array : ~numpy.ndarray
            A single color of 3 values, or a 3D array of shape ``(3, N_theta, N_phi)``, where 3 are the RGB channels.

        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        transpose : bool, default: True
            If ``True``, moves the RGB channels from the first to the last axis. Only used for 3D arrays.
            Set to ``False`` for an array of shape ``(N_theta, N_phi, 3)``.

        extent : list of float, default: None
            Axis limits ``[left, right, bottom, top]``, passed to ``imshow``. Only used for 3D arrays.

        Returns
        -------
        ax : matplotlib.axes.Axes
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 7))
        if (np.size(color_array) > 3):
            plot_array = np.transpose(color_array, (1, 2, 0)) if transpose is True else color_array
            ax.imshow(plot_array,extent=extent)
        else:
            ax.imshow([[np.float32(color_array)]])
        return ax

    @staticmethod
    def plot_polar(I_array, wvl_0,wvl_f,ax=None,vmax=None,cmap=None):
        r"""
        Plot polar scattering data :math:`I(\theta,\lambda)`. Can be used for plotting:

        - Angular-averaged structure factor as a function of wavelength and angle.
        - Angular-averaged form factor (single object scattering) as a function of wavelength and angle.
        - Angle-resolved scattering from simulations or experiments.
        - Color (R,G,B) values as a function of wavelength and angle (iridescence).

        Parameters
        ----------
        I_array : ~numpy.ndarray
            2D scattering data of shape ``(N_wvl, N_angle)`` or 3D color data of shape ``(N_wvl, N_angle, 3)``,
            where 3 are the RGB channels.
            The angles are taken to span 0° to 90°.

        wvl_0 : float
            Starting wavelength (in µm).

        wvl_f : float
            Ending wavelength (in µm).

        ax : matplotlib.axes.Axes, optional
            Matplotlib axes with polar projection. If not provided, creates a new figure.

        vmax : float, default: None
            Maximum value for the heatmap.

        cmap : str or matplotlib.colors.Colormap, default: None
            Colormap for the heatmap, not used for color data. If ``None``, matplotlib's default colormap ``'viridis'``.

        Returns
        -------
        ax : matplotlib.axes.Axes
        """
        if ax is None:
            fig,ax=plt.subplots(figsize=(7,7),subplot_kw={'projection': 'polar'})
        _img = ax.imshow(I_array,origin='lower',extent=[0,np.pi/2,wvl_0,wvl_f],vmax=vmax,cmap=cmap)
        fig.colorbar(_img,ax=ax)
        ax.set_xlim(0,np.pi/2)
        ax.set_theta_zero_location('N')  # Set 0° (North) at the top
        ax.set_theta_direction(-1) 
        return ax
    
    def plot_detected_polygons(self,smax=6,ax=None,skipind=2,**kwargs):
        r"""
        Plots the detected polygons from :class:`~tostada.Statistics.Morphology`.
        If not created already, it creates the Morphology object either trivially
        (if a :class:`~tostada.PhaseDistribution.PhaseDistribution`),
        or non-trivially by mapping the points of a :class:`~tostada.PointDistribution.PointDistribution` to a phase distribution.
        Available conversion methods are used for this.

        Parameters
        ----------
        smax : int, default: 6
            Maximum order until which the structure metrics are to be evaluated. For example,
            ``smax=6`` captures the Minkowski structure metrics :math:`\psi_0, \psi_1, ..., \psi_6`.
            Only used if the Morphology object is not created yet.

        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        skipind : int, default: 2
            Number of initial polygons to be skipped. Use ``0`` to plot every object.

        **kwargs : dict, optional
            Passed to ``ax.plot``, e.g. ``color`` or ``linewidth``.
            To set options of ``compute_morphology`` such as ``level``, call it before plotting.

        Returns
        -------
        ax : matplotlib.axes.Axes
            Matplotlib axes containing the detected polygons.
        """
        if not hasattr(self.distribution, 'morphology'):
            mor = self.distribution.compute_morphology(smax=smax,**kwargs)
        else:
            mor = self.distribution.morphology
        #mor = Morphology(self.distribution,smax=smax,**kwargs)
        if ax is None:
            fig = plt.figure(figsize=(7, 7))
            ax = fig.add_subplot(1,1,1)

        num_poly = len(mor.polygons)
        #if kwargs is None:
        #    kwargs = dict(color='red', linewidth=1)

        for i in range(skipind,num_poly):
            poly = np.vstack([mor.polygons[i][:,0],mor.polygons[i][0]])
            ax.plot(poly[:,0],poly[:,1],**kwargs)

        #ax.set_title('Detected objects/voids = {D}'.format(D=self.distribution.dmean))
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)',fontsize=15)
        ax.set_ylabel('Y ($\\mathrm{\\mu}$m)',fontsize=15)
        return ax


    def plot_structure_metric(self, s=6, plot_data = None, smax=6, orientations=False,ax=None, cmap='turbo', edge_kwargs=None, skipind=2,skipindices=[],**kwargs):
        r"""
        Plots the s-th Minkowski structure metric for each detected polygon from :class:`~tostada.Statistics.Morphology`
        of a :class:`~tostada.PointDistribution.PointDistribution` or :class:`~tostada.PhaseDistribution.PhaseDistribution`.
        These can be obtained using :meth:`structure_metrics() <tostada.Statistics.Morphology.structure_metrics>`.

        Parameters
        ----------
        s : int, default: 6
            Order which needs to be plotted for each detected polygon.

        plot_data : ~numpy.ndarray, default: None
            Custom values to be plotted instead of the structure metrics, array of shape ``(N,)`` with one value per polygon
            (including the skipped ones).

        smax : int, default: 6
            Maximum order until which the structure metrics are to be evaluated. For example,
            ``smax=6`` captures the Minkowski structure metrics :math:`\psi_0, \psi_1, ..., \psi_6`.
            Only used if the Morphology object is not created yet.

        orientations : bool, default: False
            If ``True``, plots the orientations :math:`\arg(\psi_s)/s` of the detected objects/voids instead of the structure metrics.
            Set ``vmin=-np.pi/s`` and ``vmax=np.pi/s`` for them.

        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        cmap : str or matplotlib.colors.Colormap, default: 'turbo'
            Name of matplotlib colormap.

        edge_kwargs : dict, default: None
            Style of the polygon edges, passed to :class:`matplotlib.patches.Polygon`.
            If ``None``, ``dict(edgecolor='k', linewidth=0.5)``.

        skipind : int, default: 2
            Number of initial polygons to be skipped. Use ``0`` to plot every object.

        skipindices : list of int, default: ``[]``
            Further polygons to be left out, counted from the first polygon after ``skipind``.

        **kwargs : dict, optional
            Color scale options, also passed to ``compute_morphology`` if the Morphology object is not created yet:

            - ``vmin``, ``vmax`` (float, default: ``0``, ``1``): Limits of the color scale. With ``plot_data``, its minimum and maximum are the defaults.
            - ``n_colors`` (int, default: ``20``): Number of discrete colors.

        Returns
        -------
        ax : matplotlib.axes.Axes
            Matplotlib axes containing the colored polygons.
        """
        if not hasattr(self.distribution, 'morphology'):
            mor = self.distribution.compute_morphology(smax=smax,**kwargs)
        else:
            mor = self.distribution.morphology
        
        #mor = self.distribution.get_morphological_parameters(smax=smax,**kwargs) # Morphology(self.distribution,smax=smax,**kwargs)
        #psi = mor.psi #mor.structure_metrics(smax)
        psi = mor.psi[:,s] if plot_data is None else plot_data
        if ax is None:
            fig = plt.figure(figsize=(9, 9))
            ax = fig.add_subplot(1,1,1)

        if edge_kwargs is None:
            edge_kwargs = dict(edgecolor='k', linewidth=0.5)

        if (orientations==True):
            values = mor.orientations[:,s]
        else:
            values = psi#np.asarray(values)
        vmin = kwargs.get('vmin',0) if plot_data is None else kwargs.get('vmin',np.min(plot_data))
        vmax = kwargs.get('vmax',1) if plot_data is None else kwargs.get('vmax',np.max(plot_data))
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

        colormap = plt.get_cmap(cmap,kwargs.get('n_colors',20))
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
        sm.set_array([])
        for i,(poly_coords, val) in enumerate(zip(mor.polygons[skipind:], values[skipind:])):
            patch = Patch.Polygon(poly_coords.reshape(-1,2), closed=True,
                                facecolor=colormap(norm(val)),
                                **edge_kwargs
                                )
            if (i in skipindices):
                continue
            im = ax.add_patch(patch)

        ax.autoscale()
        ax.set_aspect('equal')
        ax.figure.colorbar(sm,ax=ax)
        ax.set_title('Minkowski structure metric $q_{s}$'.format(s=s),fontsize=14)
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)',fontsize=15)
        ax.set_ylabel('Y ($\\mathrm{\\mathrm{\\mu}}$m)',fontsize=15)
        return ax

    def plot_fields(self,ind=None,ax=None, 
                    cmap='turbo', vmax=None, vmin=None,
                    field=['sigxx','sigxy','sigyy','sigvm','sigp1','sigp2', 'epsxx', 'epsxy','epsyy','u','v'],damage_history=None,**kwargs):
        """
        Plots the stress/strain or displacements derived from
        :class:`tostada.Physics.LatticeParticleMethod <tostada.physics.Lattice_Particle_Method_gpu.LatticeParticleMethod>`.
        Excluded and damaged particles are left blank.
        Needs a ``Visualize`` object created with a ``LatticeParticleMethod`` on which a simulation has been run.

        Parameters
        ----------
        ind : int, default: None
            Time index of the stresses and the damage. Strains and displacements are always those of the current state.
            If the simulation was quasi-static and reached convergence, this would be the last simulated time step.
            If the simulation was dynamic for fracture, this can be used to analyze damage or stresses at a given time.
            If ``None``, ``-1`` (most recent state).

        ax : matplotlib.axes.Axes, optional
            Matplotlib axes. Can be used to combine several plots. If not provided, creates a new figure.

        cmap : str or matplotlib.colors.Colormap, default: 'turbo'
            Name of matplotlib colormap.

        vmax : float, default: None
            Maximum value for the heatmap.

        vmin : float, default: None
            Minimum value for the heatmap.

        field : str
            Field to plot: stress, strain or displacements. Has to be given. Possible options are:

            - ``'sigxx'``: xx component of stress tensor
            - ``'sigxy'``: xy component of stress tensor
            - ``'sigyy'``: yy component of stress tensor
            - ``'sigvm'``: von Mises stress
            - ``'sigp1'``: 1st principal component of stress tensor (1st eigenvalue)
            - ``'sigp2'``: 2nd principal component of stress tensor (2nd eigenvalue)
            - ``'epsxx'``: xx component of strain tensor
            - ``'epsxy'``: xy component of strain tensor
            - ``'epsyy'``: yy component of strain tensor
            - ``'u'``: u displacement
            - ``'v'``: v displacement

        damage_history : optional
            Not used.

        **kwargs : dict, optional
            Additional plotting options:

            - ``interpolation`` (str, default: ``'nearest'``): Passed to ``imshow``.

        Returns
        -------
        ax : matplotlib.axes.Axes
            Matplotlib axes containing the plotted field.
        """
        import cupy as cp
        options = np.array(['sigxx','sigxy','sigyy','sigvm','sigp1','sigp2','epsxx', 'epsxy','epsyy','u','v'])
        field_descriptor = np.array(['Stress tensor : xx-component', 'Stress tensor : xy-component', 'Stress tensor : yy-component',
                                'von Mises stress','Stress tensor : principal 1','Stress tensor : principal 2',
                                'Strain tensor : xx-component','Strain tensor : xy-component','Strain tensor : yy-component',
                                'Displacement : u','Displacement : v'
                                ])
        _i = float(np.where(options==field)[0])
        ind = -1 if ind is None else ind
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 7))
        if ('sig' in field):
            field_data = self.distribution.sigma_history[ind,int(_i),:].copy()  
                    
        elif ('eps' in field):
            Eps = self.distribution.get_strains( )#mode = gradient_mode) 
            field_data = (Eps[int(_i - 6)].T.flatten()).copy() # -6 because the first 6 are the stresses

        elif ( np.logical_or('v' in field, 'u' in field)):
            uv = self.distribution.get_displacements()
            field_data = uv[int(_i - 9)].copy()
        #field_data[self.distribution.exclusions] = np.nan    
        if not hasattr(self.distribution, 'Damage_history'):
            exclusion_roi = self.distribution.exclusions
        else:
            damage_roi = np.where(self.distribution.Damage_history[ind]>0.96)[0]
            exclusion_roi = np.append(self.distribution.init_exclusions,damage_roi)

        field_data_ = field_data.copy()
        field_data_[exclusion_roi]=np.nan
        _fig = ax.imshow(cp.asnumpy(self.distribution.reshape_fields(field_data_)).T,origin='lower',cmap=cmap, interpolation=kwargs.get('interpolation','nearest'),
                  vmax=vmax,vmin=vmin,extent=[0,self.distribution.Lx,0,self.distribution.Ly])
        cbar=ax.figure.colorbar(_fig,ax=ax)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))  # Forces scientific notation for all numbers
        cbar.ax.yaxis.set_major_formatter(formatter)
        ax.set_title('{md}, time={t}s'.format(t=np.around(self.distribution.iter_array[ind]*self.distribution.dt,10), md=field_descriptor[int(_i)]))
        ax.set_xlabel('X ($\\mathrm{\\mu}$m)',fontsize=15)
        ax.set_ylabel('Y ($\\mathrm{\\mathrm{\\mu}}$m)',fontsize=15)
        return ax