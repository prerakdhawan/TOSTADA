from tostada.PointDistribution import PointDistribution
from tostada.PhaseDistribution import PhaseDistribution
from tostada.physics.phase_field_dynamics import PhaseField
from tostada.pointprocess import Pointprocess
import tostada.Statistics as stats
import tostada.util.Utility
import tostada.GaussianRandomFunction as grf
import numpy as np
import scipy as sp
import os
from scipy.stats import binned_statistic,norm,cauchy,halfnorm
import scipy.spatial
from sys import exit

class Phaseprocess:
    r"""
    Create a phase process for a given volume fraction, box size, resolution and characteristic length in 2D/3D.
    It can be used to generate common phase distributions (:class:`~tostada.PhaseDistribution.PhaseDistribution`),
    e.g. from point distributions, Boolean models, Gaussian random fields or phase-field models.

    Parameters
    ----------
    volumefraction : float
        Target volume fraction :math:`\phi \in [0, 1]` of the solid phase, represented by pixel value ``1``.

    BoxSize : float or list
        Size of the computational domain along each axis as ``[Lx, Ly]`` (2D) or ``[Lx, Ly, Lz]`` (3D).
        If ``BoxSize`` is scalar, ``self.BoxSize`` will be set to ``[Lx, Lx]`` (2D) or ``[Lx, Lx, Lx]`` (3D).

    resolution : float
        Resolution of each pixel/voxel in the same unit as ``BoxSize``.
        The pixel count along each axis is therefore given by ``BoxSize/resolution``.

    characteristic_length : float
        Typical length scale :math:`\ell` of the microstructure.
        Meaning depends on the method used to create a :class:`~tostada.PhaseDistribution.PhaseDistribution` object.

    is_3D : bool, default: False
        If ``True``, the microstructure is 3D. Otherwise, it is 2D.
    """
    def __init__(self, volumefraction, BoxSize, resolution, characteristic_length, is_3D=False):    
        self.volumefraction = volumefraction
        self.characteristic_length = characteristic_length
        self.is_3D = is_3D
        self.BoxSize = BoxSize
        self.resolution = resolution
        if (np.asarray(BoxSize).shape == ()):
            self.BoxSize = [BoxSize]*(2*(np.logical_not(self.is_3D))+3*(self.is_3D))

    def GRF_microstructure(self, params, options=['gaussian'], binarize=True):
        """
        Generate a porous medium (:class:`~tostada.PhaseDistribution.PhaseDistribution` object)
        using 2D/3D excursion sets of Gaussian Random Fields (GRF),
        computed with :func:`~tostada.GaussianRandomFunction.generate_grf` (see its documentation for further details).

        Parameters
        ----------
        params : list of float
            Parameters defining the perturbations to the perfect sinc correlation.
            One value for each entry in ``options``, in the same order.

        options : list of str, optional
            Covariance functions for each entry in ``params``, which are multiplied with the sinc correlation.
            See :func:`~tostada.Statistics.rho_analytic` for the valid options. Default: ``['gaussian']``.

        binarize : bool, default: True
            If ``True``, the generated GRF image will be binarized to create a two-phase microstructure.
            The threshold is chosen such that phase ``1`` has the fraction ``self.volumefraction``.
            Otherwise, the returned object holds the continuous GRF (zero mean, unit variance).

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            The generated two-phase or continuous microstructure.
        """
        correlation_length=self.characteristic_length
        image = grf.generate_grf(self.BoxSize,self.resolution,correlation_length,params,is_3D=self.is_3D,options=options)
        if (binarize):
            image = np.where(image>-norm.ppf(self.volumefraction),1,0)
        return PhaseDistribution(image, self.resolution)

    def microstructure_from_pointdistribution(self, type, diameter, ax=None,
                                              is_periodic=False, correlation_length=0, shape=None, is_porous=True, **kwargs):
        r"""
        Generate a two-phase heterogeneous medium from a :class:`~tostada.PointDistribution.PointDistribution` in 2D/3D.
        Replaces the :class:`~tostada.PointDistribution.PointDistribution` with identical objects or pores
        with well-defined statistical properties accessible via :class:`~tostada.PhaseDistribution.PhaseDistribution`.
        The :class:`~tostada.PhaseDistribution.PhaseDistribution` is computed via
        :meth:`PointDistribution.Phaseobject <tostada.PointDistribution.PointDistribution.Phaseobject>`,
        see its documentation for details.

        Parameters
        ----------
        type : str
            Type of the point distribution to be used. Currently available options:

            - ``'perturbed-rect'``: Perturbed rectangular lattice computed with :meth:`~tostada.pointprocess.Pointprocess.rect_lattice`

            - ``'perturbed-hex'``: Perturbed hexagonal lattice computed with :meth:`~tostada.pointprocess.Pointprocess.hex_lattice`

            - ``'rsa'``: Random Sequential Adsorption process, computed with :meth:`~tostada.pointprocess.Pointprocess.RandomSequentialAdsorption`

            - ``'poisson'``: Poissonian process, computed with :meth:`~tostada.pointprocess.Pointprocess.poisson`. Used in Boolean overlapping discs/spheres

        diameter : float
            Diameter of the object/pore, used in the generation of the point distribution in :class:`~tostada.pointprocess.Pointprocess`.

        ax : float, optional
            Mean inter-object or inter-pore distance between objects/pores. If ``None``, uses ``self.characteristic_length``.

        is_periodic : bool, default: False
            Boundary condition for the phase distribution. If ``False``, objects/pores whose center is closer than
            ``diameter/2`` plus 5 pixels to the boundary are discarded. If ``True``, creates periodic boundaries.

        correlation_length : float, default: 0
            Length of the correlated noise, normalized to lattice constant. Only used for ``type`` = ``'perturbed-rect'``.
            Only has an effect if ``noise > 0``.

        shape : str or ~numpy.ndarray, optional
            Shape of the objects/pores. If ``None``, the pores/objects are spheres in 3D and disks in 2D.
            ``'square'`` and ``'diamond'`` work in both 2D and 3D (cube and octahedron respectively).
            ``'triangle'``, ``'pentagon'`` and ``'hexagon'`` are 2D only.
            A 2D (3D if ``self.is_3D``) boolean array may also be passed and is used directly as the footprint,
            in which case ``diameter`` sets only the boundary padding (and minimal distance between points if ``type`` = ``'rsa'``).

        is_porous : bool, default: True
            Whether the distribution is a collection of objects in the phase or a collection of pores. Default is pores.

        **kwargs : dict, optional
            Further options:

            - ``ay`` (float, default: ``None``): Inter-object/inter-pore distance along the y-axis. Only used for ``type`` = ``'perturbed-rect'`` and ``'poisson'`` (where it sets the number of points). If ``None``, ``ay=ax``.

            - ``az`` (float, default: ``None``): Inter-object/inter-pore distance along the z-axis (3D). Only used for ``type`` = ``'perturbed-rect'``, ``'poisson'`` (where it sets the number of points) and ``'perturbed-hex'`` with ``stacking='AAA'``. If ``None``, ``az=ax``.

            - ``noise`` (float, default: ``0``): Uncorrelated noise to each point in 2D/3D. Only used in lattice definitions and hence normalized to lattice constant.

            - ``stacking`` (str, default: ``'ABA'``): Only used for ``type`` = ``'perturbed-hex'``. Defines the stacking sequence for the hexagonal lattice. Valid options are ``'ABA'``, ``'AAA'`` and ``'ABC'``. See :meth:`~tostada.pointprocess.Pointprocess.hex_lattice` for details.

            - ``sdev_histo`` (float, default: ``self.characteristic_length/10``): Standard deviation of the half-Gaussian used in the probability function. Only used for ``type`` = ``'rsa'``.

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            The two-phase heterogeneous medium.

        Notes
        -----
        The phase distribution is generated from a point distribution created by a :class:`~tostada.pointprocess.Pointprocess` instance,
        with parameters such as ``diameter``, ``ax``, ``ay``, ``az``
        and the attributes (from the :class:`~tostada.phaseprocess.Phaseprocess` instance) ``self.BoxSize``
        and ``self.is_3D`` passed to the constructor.

        ``self.volumefraction`` is not used in this method. The resulting volume fraction is instead determined by
        the particle density (set by ``ax``, ``ay`` and ``az``) and by ``diameter``.
        """
        ax = self.characteristic_length if ax is None else ax
        if (ax is None and self.characteristic_length is None):
            raise ValueError("Both interfeature distance and ax cannot be undefined.")
        ay=kwargs.get('ay',None)
        az=kwargs.get('az',None)
        noise = kwargs.get('noise',0.0)
        point_process = Pointprocess(BoxSize=self.BoxSize,diameter=diameter,ax=ax,ay=ay,az=az, is_3D=self.is_3D)
        if (type=='perturbed-rect'):
            point_dist = point_process.rect_lattice(noise=noise,correlation_length=correlation_length)
        elif (type=='perturbed-hex'):
            point_dist = point_process.hex_lattice(noise=noise,stacking=kwargs.get('stacking',"ABA"))
        elif (type=='rsa'):
            point_dist = point_process.RandomSequentialAdsorption(sdev_histo=kwargs.get('sdev_histo',self.characteristic_length/10))
        elif (type=='poisson'):
            point_dist = point_process.poisson()
        mode = 'periodic' if is_periodic else None
        phase = point_dist.Phaseobject(self.resolution,shape=shape,mode = mode) 
        if (is_porous==False):
            phase.invert_phases()
        return phase

    def boolean_spheres(self, diameter, is_periodic=True, is_porous=False):
        """
        Creates Boolean overlapping spheres in 3D,
        computed with :meth:`~tostada.phaseprocess.Phaseprocess.microstructure_from_pointdistribution` with ``type`` = ``'poisson'``.
        Has closed-form statistics for ``is_periodic=True``, useful for validating new descriptors.
        Note that the number of spheres is determined by ``self.characteristic_length`` and not ``self.volumefraction``.

        Parameters
        ----------
        diameter : float
            Diameter of the object/pore.

        is_periodic : bool, default: True
            Boundary condition for the phase distribution. If ``False``, objects/pores whose center is closer than
            ``diameter/2`` plus 5 pixels to the boundary are discarded. If ``True``, creates periodic boundaries.

        is_porous : bool, default: False
            Whether the distribution is a collection of objects (``False``, spheres) or a collection of pores (``True``).

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            Two-phase medium of overlapping spheres.

        Raises
        ------
        ValueError
            If ``is_3D`` is ``False``.
        """
        if self.is_3D == False:
            raise ValueError("Boolean spheres can only be generated in 3D.")

        phase = self.microstructure_from_pointdistribution(type='poisson',diameter=diameter,is_periodic=is_periodic,is_porous=is_porous)
        return phase
    
    def boolean_discs(self,diameter,is_periodic=True,is_porous=False):
        """
        Creates Boolean overlapping discs in 2D,
        computed with :meth:`~tostada.phaseprocess.Phaseprocess.microstructure_from_pointdistribution` with ``type`` = ``'poisson'``.
        Has closed-form statistics for ``is_periodic=True``, useful for validating new descriptors.
        Note that the number of discs is determined by ``self.characteristic_length`` and not ``self.volumefraction``.

        Parameters
        ----------
        diameter : float
            Diameter of the object/pore.

        is_periodic : bool, default: True
            Boundary condition for the phase distribution. If ``False``, objects/pores whose center is closer than
            ``diameter/2`` plus 5 pixels to the boundary are discarded. If ``True``, creates periodic boundaries.

        is_porous : bool, default: False
            Whether the distribution is a collection of objects (``False``, discs) or a collection of pores (``True``).

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            Two-phase medium of overlapping discs.

        Raises
        ------
        ValueError
            If ``is_3D`` is ``True``.
        """
        if self.is_3D == True:
            raise ValueError("Boolean discs can only be generated in 2D.")

        phase = self.microstructure_from_pointdistribution(type='poisson',diameter=diameter,is_periodic=is_periodic,is_porous=is_porous)
        return phase

    def phasefield_microstructure(self, model=['cahn_hilliard','swift_hohenberg','ks_damped','pfc_hex','pfc_bcc','pfc_fcc','pfc_square','pfc_cubic'], 
                                threshold=None, D = None, num_iter = None, dt = None, 
                                frame_iter = None, seed=None, initial_state = None,scheme='semi_implicit',
                                additional_func = None, additional_mufunc = None, compute_hyperuniformity = False,
                                *args, **kwargs):
        """
        Generate a PhaseDistribution object through a phase-field method simulation in :class:`tostada.physics.phase_field_dynamics <tostada.physics.phase_field_dynamics.PhaseField>`. 
        TODO : Not tested. Use :class:`tostada.physics.phase_field_dynamics <tostada.physics.phase_field_dynamics.PhaseField>` if gives an error.

        Parameters
        ----------
        model : str
            The basic free energy term that needs to be minimized. Since the phase evolution hinges on free-energy minimization, perturbative terms
            can be added so long as the gradients w.r.t. phase distribution (or the Chemical Potential) are analytic.
            Current available options are:

            - ``'cahn_hilliard'``

            - ``'swift_hohenberg'``

            - ``'ks_damped'``

            - ``'pfc_hex'``

            - ``'pfc_bcc'``

            - ``'pfc_fcc'``

            - ``'pfc_square'``

            - ``'pfc_cubic'``

        threshold : float, optional
            Threshold value for binarizing the phase field. If ``None``, uses the ``volumefraction`` defined in the definition of :class:`~tostada.phaseprocess.Phaseprocess`. Default: ``None``.

        D : float, optional
            Mobility or diffusion coefficient. Default: ``1.0``. A larger value implies faster simulation. For convergence, reduce ``dt`` appropriately.

        num_iter : int, optional
            Number of time-stepping iterations. Default: ``5000``.

        dt : float, optional
            Time step size for each time iteration. Keep this small for stability. Note that different chemical potentials require different ``dt`` as the stiffness of the PDE is different for each case. Default: ``0.001``.    

        frame_iter : int, optional
            Interval for saving, evaluating spectral density and plotting frames. Default: ``50``.
            For 3D, keep this large as these are expensive evaluations and are only needed in few time steps.

        seed : int, optional
            Seed for the random initialization. Change for different outcomes.

        initial_state : ~numpy.ndarray, optional
            Initialized state. If ``None``, creates a random one with ``self.seed``.

        scheme : str, optional
            Method for solving the PDE. Options: ``'euler'`` and ``'semi_implicit'`` (spectral; much faster). Default: ``'euler'``.

        additional_func : list, optional
            List of additional perturbative function to the ``func`` and its arguments. The list must be arranged as ``[function_name, argument1, argument2, ...]``. Default: ``None``.

        additional_mufunc : callable, optional
            Perturbative python function for the chemical potential. Arguments and keyword arguments can be passed through ``args`` and ``kwargs``. Default: ``None``.

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
        """
        N = int(self.BoxSize[0]/self.resolution)
        frame_iter = num_iter / 10 if frame_iter is None else frame_iter
        threshold = self.volumefraction if threshold is None else threshold
        phase_field = PhaseField(model=model,N = N, p = 1 - 2*self.volumefraction, D = D, num_iter = num_iter, dt=dt, 
                                 scheme=scheme,frame_iter = frame_iter, is_3D = self.is_3D, resolution = self.resolution, seed=seed, initial_state = initial_state)
        phase_field.solve(additional_mufunc=additional_mufunc, additional_func=additional_func,
                        compute_hyperuniformity=compute_hyperuniformity,target_dmean = self.characteristic_length, *args,**kwargs)
        phase = PhaseDistribution(np.where(phase_field.final_state.image>threshold,1,0),phase_field.final_state.resolution)
        return phase
    
    def poisson(self):
        r"""
        Generate a two-phase Poisson medium in 2D/3D for the given ``self.volumefraction`` :math:`\phi`.
        Each pixel/voxel is independently assigned to phase ``1`` with probability :math:`\phi` and to phase ``0`` otherwise.
        Since the pixels are uncorrelated, the medium is non-hyperuniform: the spectral density approaches a constant,
        :math:`\tilde{\chi}_V(k) \to \phi (1 - \phi) \Delta x^d > 0` for :math:`k \to 0`, where :math:`\Delta x` is ``self.resolution``
        and :math:`d` is the dimension.

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            Two-phase Poisson medium.
        """
        rng = np.random.default_rng()
        img = rng.choice([0, 1], size=np.int32(np.array(self.BoxSize)/self.resolution), p=[1-self.volumefraction, self.volumefraction])
        return PhaseDistribution(img,self.resolution)

    def bandpass_microstructure(self, q0=None, dq=None, binarize=False):
        """
        Band-limited random phase field.
        Generates a Gaussian white noise field
        and filters it in reciprocal space to retain only the spectral features within the specified band.

        Parameters
        ----------
        q0 : float, optional
            Radius of the annulus in reciprocal space, i.e. the central wave number of the band.
            Larger values correspond to smaller features in real space. If ``None``, ``2 * np.pi / self.characteristic_length`` is used.

        dq : float, optional
            Standard deviation of the Gaussian envelope in reciprocal space, i.e. the width of the annulus.
            If ``None``, ``0.15 * q0`` is used.

        binarize : bool, default: False
            If ``True``, the generated field is binarized to match the specified ``volumefraction``.
            If ``False``, the field remains continuous.

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            Band-limited random phase field.
        """
        p = 0.5 * (self.volumefraction - 0.5)
        if q0 is None and self.characteristic_length is None:
            raise ValueError("Both q0 and inter-feature distance cannot be undefined.")
        q0 = 2*np.pi/self.characteristic_length if q0 is None else q0
        L = np.array(self.BoxSize)
        shape = np.int32(L/self.resolution)
        if dq is None:
            dq = 0.15 * q0
        qs   = [2*np.pi*np.fft.fftfreq(n, d=Li/n) for n, Li in zip(shape, L)]
        Q    = np.meshgrid(*qs, indexing='ij')
        qr   = np.sqrt(sum(qi**2 for qi in Q))
        env  = np.exp(-((qr - q0)**2) / (2.0*dq**2))
        fld  = np.real(np.fft.ifftn(np.fft.fftn( np.random.normal(p,1,shape) )*env))
        r    = fld.ravel().argsort().argsort() 
        image = norm.ppf((r + 0.5) / fld.size).reshape(shape) 
        if (binarize):
            image = np.where(image>-norm.ppf(self.volumefraction),1,0)
        return PhaseDistribution(image, self.resolution)
    
    LATTICE_MODES = {
            'hexagonal':   (6,  [(1.0, 0.0)]),
            'square':      (4,  [(1.0, 0.0), (np.sqrt(2.0), np.pi / 4)]),
            'decagonal':   (10, [(1.0, 0.0), ((1.0 + np.sqrt(5.0)) / 2.0, 0.0)]),     # tau-shell on the same 10 directions
            'dodecagonal': (12, [(1.0, 0.0), (2.0 * np.cos(np.pi / 12), np.pi / 12)]), # Lifshitz-Petrich ratio, shell rotated 15 deg
        }
    def mode_expansion_microstructure(self, q0=None, symmetry='decagonal', mean=0.0, amp=1.0,
                                      center=None, radius=None, confinement=1.0, width=None,
                                      spread=0.0, phases='aligned', binarize=False, seed=None):
        r"""
        Two-dimensional field built from the plane-wave shells of a crystal or quasicrystal, optionally confined to a circular seed:

        .. math::

            \psi(\mathbf{r}) = \text{mean} + \text{amp} \cdot \left[ e(\mathbf{r}) \, w(\mathbf{r}) - \langle e(\mathbf{r}) \, w(\mathbf{r}) \rangle \right],

        where :math:`\langle \cdot \rangle` denotes the average over the box.
        The envelope :math:`e(\mathbf{r})` confines the waves to a seed with center :math:`\mathbf{r}_0` and radius :math:`R`:

        .. math::

            e(\mathbf{r}) = (1 - \text{confinement}) + \text{confinement} \cdot \frac{1 - \tanh\left((|\mathbf{r} - \mathbf{r}_0| - R) / \text{width}\right)}{2}.

        For ``spread = 0``, :math:`w(\mathbf{r})` is a sum of plane waves

        .. math::

            w(\mathbf{r}) = \sum_{\text{shells } s} \sum_j \cos\left(q_s \, \mathbf{n}_{sj} \cdot (\mathbf{r} - \mathbf{r}_0) + \phi_{sj}\right),

        with wave numbers :math:`q_s`, directions :math:`\mathbf{n}_{sj}` and phases :math:`\phi_{sj}`.
        For ``spread > 0``, :math:`w(\mathbf{r})` is Gaussian white noise filtered around the same wave vectors.

        Can be binarized to get a crystalline / quasicrystalline two-phase medium directly.
        Used for initialization in :class:`~tostada.physics.phase_field_dynamics.PhaseField` to grow quasicrystals.
        Only implemented for 2D systems.

        Parameters
        ----------
        q0 : float, optional
            Wave number of the first shell, in 1/(unit of ``self.BoxSize``). If ``None``,
            uses ``2 * np.pi / self.characteristic_length``.

        symmetry : str, default: 'decagonal'
            Symmetry of the pattern. Sets the directions of the plane waves and the wave numbers of the shells:

            - ``'square'``: 4-fold crystal. Shells at :math:`q_0` and :math:`\sqrt{2}\, q_0`, the second rotated by 45°.

            - ``'hexagonal'``: 6-fold crystal. A single shell at :math:`q_0`.

            - ``'decagonal'``: 10-fold quasicrystal. Shells at :math:`q_0` and :math:`\tau q_0`, where :math:`\tau = (1 + \sqrt{5})/2` is the golden ratio.

            - ``'dodecagonal'``: 12-fold quasicrystal. Shells at :math:`q_0` and :math:`2\cos(\pi/12)\, q_0 \approx 1.93\, q_0`, the second rotated by 15°.

        mean : float, default: 0.0
            Target average of the continuous field before binarization.

        amp : float, default: 1.0
            Amplitude per cosine, i.e. strength (contrast) of the waves.

        center : tuple of float, optional
            Center :math:`\mathbf{r}_0 = (x_0, y_0)` of the circular seed, in the same units as ``self.BoxSize``.
            Coordinates range from ``0`` to ``self.BoxSize``. If ``None``, the box center is used.
            Distances are periodic (minimum image), so a seed near an edge wraps around.

        radius : float, optional
            Radius of the seed, in the same units as ``self.BoxSize``. If ``None``, it is set to ``np.sqrt(2) * self.BoxSize[0]``,
            which covers the entire box as long as :math:`L_y \leq \sqrt{7} L_x`.

        confinement : float, default: 1.0
            ``confinement`` :math:`\in [0, 1]`. Controls how strictly the waves are confined to the seed:

            - ``1``: waves only inside the seed, uniform ``mean`` outside.

            - ``0``: waves everywhere (no seed).

        width : float, optional
            Width of the soft transition at the edge of the seed, in the same units as ``self.BoxSize``.
            Smaller values give a sharper edge.
            If ``None``, it is set to 0.2 wavelengths of the first shell, i.e. :math:`0.2 \cdot 2\pi / q_0`.

        spread : float, default: 0.0
            - ``0``: sharp Bragg peaks, an ordered (quasi)crystal.

            - greater than ``0``: every peak is broadened into a Gaussian blob of this width in q, with random phases. The result keeps the n-fold orientational order but has no translational order (a disordered field with n-fold statistics).

        phases : {'aligned', 'random'}, default: 'aligned'
            Only used for ``spread = 0``. ``'aligned'`` puts a symmetry center at :math:`\mathbf{r}_0`; ``'random'``
            gives a shifted / phason-displaced member of the same structure.

        binarize : bool, default: False
            Threshold at the ``1 - self.volumefraction`` quantile.

        seed : int, optional
            RNG seed for random phases / spread.

        Returns
        -------
        :class:`~tostada.PhaseDistribution.PhaseDistribution`
            The resulting phase distribution with the specified confinement, spread, and seed parameters.

        Raises
        ------
        ValueError
            If both ``q0`` and ``self.characteristic_length`` are ``None``.

        NotImplementedError
            If the method is called for a 3D system.
        """
        if q0 is None and self.characteristic_length is None:
            raise ValueError("Both q0 and inter-feature distance cannot be undefined.")
        q0 = 2*np.pi/self.characteristic_length if q0 is None else q0
        if self.is_3D:
            raise NotImplementedError("mode_expansion_microstructure is 2D only for now")
        n_fold, shells = self.LATTICE_MODES[symmetry]
        L = np.asarray(self.BoxSize[:2], dtype=float)
        shape = np.int32(L / self.resolution)
        X, Y = np.meshgrid(*[np.arange(n) * self.resolution for n in shape], indexing='ij')
        r0 = L / 2 if center is None else np.asarray(center, dtype=float)
        dX = (X - r0[0] + L[0] / 2) % L[0] - L[0] / 2 
        dY = (Y - r0[1] + L[1] / 2) % L[1] - L[1] / 2
        rng = np.random.default_rng(seed)
        kvecs = [(ratio * q0 * np.cos(2 * np.pi * j / n_fold + rot), ratio * q0 * np.sin(2 * np.pi * j / n_fold + rot)) for ratio, rot in shells for j in range(n_fold // 2)] 
        if spread == 0:
            phi = np.zeros(len(kvecs)) if phases == 'aligned' else rng.uniform(0, 2 * np.pi, len(kvecs))
            wave = sum(np.cos(kx * dX + ky * dY + p) for (kx, ky), p in zip(kvecs, phi))
        else:
            QX, QY = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n, d=self.resolution) for n in shape], indexing='ij')
            env = sum(np.exp(-((QX - s * kx) ** 2 + (QY - s * ky) ** 2) / (2 * spread ** 2)) for kx, ky in kvecs for s in (1, -1))
            wave = np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal(shape)) * env))
            wave *= np.sqrt(len(kvecs) / 2) / wave.std() 
        R = np.sqrt(2)*self.BoxSize[0] if radius is None else radius
        w = 0.2 * 2 * np.pi / q0 if width is None else width
        seed_profile = 0.5 * (1 - np.tanh((np.hypot(dX, dY) - R) / w))
        image = amp * ((1 - confinement) + confinement * seed_profile) * wave
        image = image - image.mean() + mean
        if binarize:
            image = np.where(image > np.quantile(image, 1 - self.volumefraction), 1, 0)
        return PhaseDistribution(image, self.resolution)