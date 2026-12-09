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
    """
    TODO: Verify Docstrings
    
    Create a phase definition for a given volume fraction, size, resolution in 2D/3D. 
    This can be used to create common phase distributions :class:`tostada.PhaseDistribution <tostada.PhaseDistribution.PhaseDistribution>` obtained 
    from a point distribution :class:`tostada.PointDistribution <tostada.PointDistribution.PointDistribution>` object or one obtained from Gaussian random fields.

    Parameters
    ----------
    volumefraction : float
        Fraction of the solid phase
    BoxSize : float | list
        Size of the computational domain along each axes as [Lx,Ly,Lz]. If `BoxSize` is scalar `self.BoxSize` will be set to [Lx, Lx, Lx]
    resolution : float
        Resolution of each pixel/voxel (in microns)
    interpore_distance : float
        Mean distance between each empty phase
    is_3d : bool, optional
        If True, Lz = 0 of `self.BoxSize`. by default False
    """
    def __init__(self, volumefraction,BoxSize,resolution,characteristic_length,is_3D=False):    
        self.volumefraction = volumefraction
        self.characteristic_length = characteristic_length
        self.is_3D = is_3D
        self.BoxSize = BoxSize
        self.resolution = resolution
        if (np.asarray(BoxSize).shape == ()):
            self.BoxSize = [BoxSize]*(2*(np.logical_not(self.is_3D))+3*(self.is_3D))

    def GRF_microstructure(self,params,options=['gaussian'],binarize=True):
        """
        Generate a porous media (tostada.PhaseDistribution object) using 2D/3D Excursion sets of Gaussian Random Fields (GRF). 
        Since GRFs are continuous, thresholding is done to get desired volume fraction using standard normal distribution.

        Parameters
        ----------
        params : list of floats
            List of parameters for each `options`.
        options : list of strings
            Options for covariance functions for covariances for each param. See Statistics.py for reference.

        Returns
        -------
        PhaseDistribution object
        """
        correlation_length=self.characteristic_length
        image = grf.generate_grf(self.BoxSize,self.resolution,correlation_length,params,is_3D=self.is_3D,options=options)
        if (binarize):
            image = np.where(image>-norm.ppf(self.volumefraction),1,0)
        return PhaseDistribution(image,self.resolution)

    def microstructure_from_pointdistribution(self, type, diameter, ax=None,
                                              is_periodic=False, correlation_length=0, shape=None, is_porous=True,**kwargs):
        """
        Generate a two-phase heterogeneous media from a pre-defined point-distribution in 2D/3D. 
        Replaces the point-distribution with identical objects or pores with well-defined statistical properties accesible via tostada.PhaseDistribution.
        
        Parameters
        ----------
        type : string
            Type of the point distribution to be used. Currently available options: 
                'perturbed-rect': Perturbed rectangular lattice
                'perturbed-hex' : Perturbed hexagonal lattice
                'rsa' : Random Sequential Adsorption process
                'poisson' : Poissonian process. Used in Boolean overlapping discs/spheres
        
        ax : float
            Mean inter-object or inter-pore distance between objects/pores. If None, uses self.characteristic_length 
        
        diameter : float
            Diameter of the object/pore
                
        is_periodic : Bool : optional
            Boundary condition for the phase distribution. If False, avoids any pores/objects within a distance of 'ax' from the boundary. 
            If True, creates periodic-boundaries.
        
        shape : str or numpy.ndarray, optional
            Shape of the objects/pores. If None, the pores/object are spheres in 3D and disks in 2D.
            'square' and 'diamond' work in both 2D and 3D (cube and octahedron respectively).
            'triangle', 'pentagon' and 'hexagon' are 2D only.
            A boolean array may also be passed and is used directly as the footprint,
            in which case ``diameter`` sets only the boundary padding.
        
        is_porous : bool, optional
            Whether the distribution is collection of objects in the phase or collection of pores. Default : pores
        
        kwargs
        ------

        ay : float : optional
            Only used in lattice definitions. Inter-object/inter-pore distance for periodic distributions. If None, ay=ax (2D). 

        az : float : optional
            Only used in lattice definitions. Inter-object/inter-pore distance for periodic distributions. If None, az=ax (3D) if self.is_3D else None

        noise : float : optional
            Un-correlated noise to each point in 2D/3D. Only used in lattice definitions and hence normalized to lattice constant. Default: 0
        
        sdev : float : optional
            Standard deviation of the histogram used in the RSA process. Default: 0.06 microns.

        correlation_length : float : optional
            Length of the correlated noise. Only used in lattice definitions and hence normalized to lattice constant. Default: 0

        Returns
        -------
        PhaseDistribution object
        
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

    def boolean_spheres(self,diameter,is_periodic=True,is_porous=False):
        """
        Boolean overlapping spheres in 3D: has closed-form statistics, useful for validating new descriptors.
        
        Parameters
        ----------
        diameter : float
            Diameter of the object/pore
        
        is_periodic : Bool : optional
            Boundary condition for the phase distribution. If False, avoids any pores/objects within a distance of 'self.characteristic_length' from the boundary.  If True, creates periodic-boundaries.
        
        is_porous : bool, optional
            Whether the distribution is collection of objects in the phase or collection of pores. Default : spheres (3D)
        
        Returns
        -------

        PhaseDistribution object

        """
        phase = self.microstructure_from_pointdistribution(type='poisson',diameter=diameter,is_periodic=is_periodic,is_porous=is_porous)
        return phase
    
    def boolean_discs(self,diameter,is_periodic=True,is_porous=False):
        """
        Boolean overlapping discs in 2D: has closed-form statistics, useful for validating new descriptors.
        
        Parameters
        ----------
        diameter : float
            Diameter of the object/pore
        
        is_periodic : Bool : optional
            Boundary condition for the phase distribution. If False, avoids any pores/objects within a distance of 'self.characteristic_length' from the boundary.  If True, creates periodic-boundaries.
        
        is_porous : bool, optional
            Whether the distribution is collection of objects in the phase or collection of pores. Default : dics (2D)
        
        Returns
        -------

        PhaseDistribution object

        """
        phase = self.microstructure_from_pointdistribution(type='poisson',diameter=diameter,is_periodic=is_periodic,is_porous=is_porous)
        return phase

    def phasefield_microstructure(self, model=['cahn_hilliard','swift_hohenberg','ks_damped','pfc_hex','pfc_bcc','pfc_fcc','pfc_square','pfc_cubic'], 
                                r = -0.5, q0=1, D = None, dt = None, num_iter = None, 
                                frame_iter = None, seed=None, initial_state = None,
                                additional_func = None, additional_mufunc = None, compute_hyperuniformity = True,
                                *args, **kwargs):
        """
        Generate a PhaseDistribution object through a phase-field method simulation in :class:`tostada.physics.phase_field_dynamics <tostada.physics.phase_field_dynamics.PhaseField>`. 
        TODO : Not tested. Use :class:`tostada.physics.phase_field_dynamics <tostada.physics.phase_field_dynamics.PhaseField>` if gives an error.

        Parameters
        ----------

        model : str
            The basic free energy term that needs to be minimized. Since the phase evolution hinges on free-energy minimization, perturbative terms 
            can be added so long as the gradients w.r.t phase distribution (or the Chemical Potential) are analytic.
            Current available options are `cahn_hilliard`,`swift_hohenberg`,`ks_damped`,`pfc_hex`,`pfc_bcc`,`pfc_fcc`,`pfc_square`,`pfc_cubic`

        D : float, optional
            Mobility or diffusion coefficient. Default: 1.0. A larger value implies faster simulation. For convergence, reduce dt appropriately.

        num_iter : int, optional 
            Number of time-stepping iterations. Default: 5000.
        
        dt : float, optional 
            Time step size. Default: 0.001.
        
        frame_iter : int, optional 
            Interval for saving, evaluating spectral density and plotting frames Default: 50. 
            For 3D, keep this large as these are expensive evaluations and are only needed in few time steps.
        
        seed : int, optional, optional
            Seed for the random initialization. Change for different outcomes.
        
        initial_state : ndarray, optional
            Initialized state. If None, creates a random one with self.seed 

        dt : float
            Time step for each time iteration. Keep this small for stability. 
            NOTE: Different chemical potentials require different dt as the stiffness of the PDE is different for each case.
        
        additional_func : list
            List of additional perturbative function to the `func` and its arguments. The list must be arranged as [function_name, argument1, argument2, ...]. Default : None

        additional_mufunc : python function
            Perturbative python function for the chemical potential. Arguments and keyword arguments can be passed through args and kwargs. Default : None 
        """
        N = int(self.BoxSize[0]/self.resolution)
        phase_field = PhaseField(N = N, p = 1 - 2*self.volumefraction, D = D, num_iter = num_iter, dt=dt, frame_iter = frame_iter, is_3D = self.is_3D, resolution = self.resolution, seed=seed, initial_state = initial_state)
        phase_field.solve(additional_mufunc=additional_mufunc, additional_func=additional_func,
                        compute_hyperuniformity=compute_hyperuniformity,target_dmean = self.characteristic_length, *args,**kwargs)
        return phase_field.final_state

    def poisson(self):
        """
        Generate a two-phase poisson media in 2D/3D for the given volumefraction.

        Returns
        -------

        PhaseDistribution object
        
        """
        rng = np.random.default_rng()
        img = rng.choice([0, 1], size=np.int32(np.array(self.BoxSize)/self.resolution), p=[1-self.volumefraction, self.volumefraction])
        return PhaseDistribution(img,self.resolution)

    def bandpass_microstructure(self, q0=None, dq=None, binarize=False):
        """
        Band-limited random phase field. Generates a gaussian distribution with mean and retains only the spectral features inside the input band.
        
        Parameters
        ----------
        q0 : float
            Central reciprocal-space frequency inside the annulus
        
        dq : float
            Width of the annulus in the reciprocal-space
        
        binarize : bool
            Binarizes the field to the `volumefraction` of the process. Default : False
        
        Returns
        -------
        PhaseDistribution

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
        """
        Two-dimensional field built from the plane-wave shells of a crystal or quasicrystal, optionally confined to a circular seed:
 
            psi(r) = mean + amp * e(r) * sum_shells sum_j cos(q_s e_j . (r - r0) + phi_sj)
            e(r)   = (1 - confinement) + confinement * (1 - tanh((|r - r0| - R) / width)) / 2
 
        Can be binarized to get a crystalline / quasicrystalline two-phase medium directly. Used for initialization in PhaseField to grow quasicrystals.
 
        Parameters
        ----------
        q0 : float
            Wave number of the first shell, in 1/(unit of BoxSize). If None, uses the 2pi / characteristic_length
        symmetry : str
            Key of LATTICE_MODES: 'hexagonal', 'square', 'decagonal', 'dodecagonal'.
        mean, amp : float
            Mean of the field (imposed exactly) and amplitude per cosine.
        center : (float, float), optional
            Seed centre r0, in the same units and 0..BoxSize convention as the PhaseDistribution. 
            Default: box centre. Distances are periodic (minimum image), so a seed near an edge wraps around.
        radius : float, optional
            Seed radius. Default: sqrt(2) * BoxSize
        confinement : float in [0, 1]
            1: waves only inside the seed, uniform `mean` outside.
            0: waves everywhere (no seed).
        width : float, optional
            Width of the seed edge. Default: 0.2 wavelength of the first shell.
        spread : float
            0: sharp Bragg peaks, an ordered (quasi)crystal.
            greater than 0: every peak is broadened into a Gaussian blob of this width in q, with
            random phases. The result keeps the n-fold orientational order but has no
            translational order (a disordered field with n-fold statistics).
        phases : 'aligned' or 'random'
            Only used for spread = 0. 'aligned' puts a symmetry centre at r0; 'random'
            gives a shifted / phason-displaced member of the same structure.
        binarize : bool
            Threshold at the `volumefraction` quantile.
        seed : int, optional
            RNG seed for random phases / spread.
 
        Returns
        -------
        PhaseDistribution
        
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