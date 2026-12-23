from tostada.PointDistribution import PointDistribution
import autograd.numpy as np
import scipy as sp
from tostada.Statistics import RSA_distribution_function,Sq_analytic
from tostada.Optimization import Optimization
import warnings
from scipy.stats import binned_statistic,norm,cauchy,halfnorm

class Pointprocess:
    r"""
    Create a definition of a point process for a given size and point spacing (pitch or mean inter-particle distance) in 2D/3D.
    This can be used to create common point distributions :class:`~tostada.PointDistribution.PointDistribution` like perturbed square
    and hexagonal lattices, Monte-Carlo type processes or Random Sequential Adsorption.

    Parameters
    ----------
    BoxSize : float or list
        If ``BoxSize`` is scalar, it will be expanded to ``[Lx, Lx, Lx]`` in 3D or ``[Lx, Lx, 0]`` in 2D.
        Otherwise, it should be a list of 3 elements ``[Lx, Ly, Lz]`` or ``[Lx, Ly]`` if ``is_3D`` is ``False``.
        If ``is_3D`` is ``False``, ``Lz`` will be ignored. ``self.BoxSize`` will be set to the normalized box size as ``[Lx, Ly, Lz]``.

    diameter : float
        Diameter of each particle.

    ax : float
        Particle distance along the x-axis.

    ay : float, optional
        Particle distance along the y-axis. Defaults to ``ax``.

    az : float, optional
        Particle distance along the z-axis (only used in 3D). Defaults to ``ax``.

    is_3D : bool, default: False
        If ``True``, ``Lz`` is considered for the box size. If ``False``, ``Lz`` will be ignored and set to ``0``.

    Attributes
    ----------
    ndim : int
        Number of dimensions (2 or 3), depending on the value of ``is_3D``.

    particle_density : float
        Particle density in the box given by :math:`\rho = \frac{1}{ax \cdot ay \cdot az}` in 3D,
        or :math:`\rho = \frac{1}{ax \cdot ay}` in 2D.

    estimated_particles : int
        Estimated particles in the box given by :math:`N = \rho \cdot V`, where :math:`V` is the box volume (or area in 2D).
    """
    def __init__(self, BoxSize, diameter, ax, ay=None,az=None,is_3D=False):
        self.ax = ax
        self.ay = ay if ay is not None else ax
        self.az = az if az is not None else ax
        self.is_3D = bool(is_3D)
        self.ndim = 2*np.logical_not(self.is_3D) + 3*self.is_3D
        self.BoxSize = self._normalize_boxsize(BoxSize)
        self.diameter = diameter
        self.particle_density = 1/(self.ax*self.ay*self.az**self.is_3D)
        self.volume = (self.BoxSize[0] * self.BoxSize[1]* (self.BoxSize[2] if self.is_3D else 1.0))
        self.estimated_particles = int(self.particle_density * (self.BoxSize[0]*self.BoxSize[1]*self.BoxSize[2]**self.is_3D) )

    def _normalize_boxsize(self, BoxSize):
        """Return BoxSize as [Lx, Ly, Lz]. Lz is 0.0 in 2D."""
        L = np.atleast_1d(np.asarray(BoxSize, dtype=float)).ravel()
        if L.size == 1:
            return [L[0], L[0], L[0]*self.is_3D]
        if L.size == 2:
            if self.is_3D:
                raise ValueError("BoxSize has 2 entries but is_3D=True. Pass a scalar (cubic box) or [Lx, Ly, Lz].")
            return [L[0], L[1], 0.0]
        if L.size == 3:
            if not self.is_3D and L[2] != 0.0:
                warnings.warn("Lz ignored because is_3D=False.", stacklevel=2)
            return [L[0], L[1], L[2]*self.is_3D]
        raise ValueError(f"BoxSize must have 1, 2 or 3 entries, got {L.size}.") 
    
    def poisson(self, seed=None, is_periodic=True):
        """
        Generate a Poisson-type point distribution in 2D/3D with/without periodic boundaries.
        The points are uncorrelated.

        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility.

        is_periodic : bool, default: True
            Condition for periodic boundaries.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            Generated point distribution object.
        """
        if seed is not None:
            np.random.seed(seed)
        coords = np.random.uniform(-1,1,[self.estimated_particles,len(self.BoxSize)]) # since numbers are uncorrelated, the pts can be generated in 3D regardless
        coords = coords*np.array(self.BoxSize) # if Lz=0, the z will be forced to 0.
        L = np.array(self.BoxSize, dtype=float)
        Lsafe = np.where(L > 0, L, 1.0) 
        if (is_periodic==True):
            pointconfig = PointDistribution(np.mod(coords,Lsafe) - L/2,self.diameter,self.BoxSize)
        else:
            pointconfig = PointDistribution(coords,self.diameter,self.BoxSize) 
        return pointconfig

    def hyperplane_intersection(self, seed=None):
        r"""
        Generates a point distribution from a hyperplane intersection process (HIP). Currently only implemented for 2D.

        Random lines :math:`x\cos\theta + y\sin\theta = \rho` are drawn with :math:`\theta` uniform in :math:`[0, \pi)` and
        :math:`\rho` uniform in :math:`[-R, R]`, where :math:`R` is half the diagonal of the box. The intersections of all line pairs
        that lie inside the box are the points.

        The number of lines, :math:`N = \lfloor 2R\sqrt{\pi n}\rfloor`,
        is chosen such that the mean number density of the points is close to :math:`n` = ``self.particle_density``.
        The number of points itself varies between realizations.

        Such distributions are anti-hyperuniform: the number variance grows like :math:`\sigma_N^2(R) \sim R^{3}` with the window radius
        :math:`R`, i.e. :math:`\tilde{S}(q)` diverges as :math:`q \to 0`. The boundaries are not periodic.

        Parameters
        ----------
        seed : int, optional
            Seed for NumPy's global random generator.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The intersection points (``z = 0``), centered at the origin.

        Raises
        ------
        NotImplementedError
            If ``is_3D`` is ``True``.

        References
        ----------
        \S. Torquato, *Hyperuniform states of matter*, Phys. Rep. 745 (2018), Sec. 5.1.
        """
        if seed is not None:
            np.random.seed(seed)

        if self.is_3D == True:
            raise NotImplementedError("Hyperplane intersection process is currently only implemented for 2D.")

        R = 1/2 * np.sqrt(self.BoxSize[0]**2 + self.BoxSize[1]**2)
        num_lines = int(2 * R * np.sqrt(np.pi * self.particle_density))

        theta = np.random.uniform(0, np.pi, int(num_lines))
        rho = np.random.uniform(-R, R, int(num_lines))

        intersections = []
        for i in range(num_lines):
            for j in range(i + 1, num_lines):
                theta1, theta2 = theta[i], theta[j]
                rho1, rho2 = rho[i], rho[j]
                
                # Check if lines are nearly parallel
                sin_diff = np.sin(theta2 - theta1)
                if abs(sin_diff) < 1e-10:
                    continue  # Skip nearly parallel lines
                
                # Calculate intersection point
                x = (rho1 * np.sin(theta2) - rho2 * np.sin(theta1)) / sin_diff
                y = (rho1 * np.cos(theta2) - rho2 * np.cos(theta1)) / -sin_diff
                
                # Keep points within the box
                if abs(x) <= self.BoxSize[0]/2 and abs(y) <= self.BoxSize[1]/2:
                    intersections.append([x, y])

        points = np.array(intersections) if intersections else np.array([]).reshape(0, 2)
        points = np.c_[points[:,0],points[:,1],np.zeros(points.shape[0])]
        return PointDistribution(points, diameter=self.diameter, BoxSize=self.BoxSize)

    def rect_lattice(self, noise=0, correlation_length=0, is_periodic=True):
        """
        Perturbed rectangular lattice in 2D or 3D.
        Perturbations can either be uniform for each lattice site or correlated by a correlation function.
        Currently the correlation function is a simple Gaussian with correlation length.
        Returns a :class:`~tostada.PointDistribution.PointDistribution` object for further analysis.

        Parameters
        ----------
        noise : float, default: 0
            Uncorrelated perturbations. Normalized to lattice constants.

        correlation_length : float, default: 0
            Correlation length for the perturbations. Normalized to lattice constants.
            Only has an effect if ``noise > 0``.

        is_periodic : bool, default: True
            Condition for periodic boundaries.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            Perturbed rectangular lattice points.
        """
        x = np.arange(self.ax,self.BoxSize[0]+self.ax,step=self.ax)
        y = np.arange(self.ay,self.BoxSize[1]+self.ay,step=self.ay)
        if (self.is_3D==False):
            particle_num = int(len(x)*len(y))
            x,y = np.meshgrid(x,y)
            z = np.zeros(particle_num)
        else:
            z = np.arange(self.az,self.BoxSize[2]+self.az,step=self.az)
            particle_num = int(len(x)*len(y)*len(z))
            x,y,z = np.meshgrid(y,x,z)
        x = x.ravel() 
        y = y.ravel() 
        z = z.ravel()
        dx = np.random.uniform(low=-noise*(self.ax/2),high=noise*(self.ax/2),size=particle_num)
        dy = np.random.uniform(low=-noise*(self.ay/2),high=noise*(self.ay/2),size=particle_num)
        dz = np.random.uniform(low=-noise*(self.az/2),high=noise*(self.az/2),size=particle_num)
        x = x + dx + (-self.BoxSize[0]/2)
        y = y + dy + (-self.BoxSize[1]/2)
        z = z + dz + (-self.BoxSize[2]/2)    
        out_x= np.logical_or((x>self.BoxSize[0]/2) , (x<-self.BoxSize[0]/2)) #indices for outliers on x axis
        out_y= np.logical_or((y>self.BoxSize[1]/2) , (y<-self.BoxSize[1]/2)) # "" for y axis        
        out_z= np.logical_or((z>self.BoxSize[2]/2) , (z<-self.BoxSize[2]/2)) # "" for z axis
        out = out_x+out_y+self.is_3D*out_z
        z = self.is_3D*z 
        coords=np.c_[x,y,z]
        if (correlation_length!=0):
            for i in range(coords.shape[0]):
                for j in range(coords.shape[0]):
                    rij = np.linalg.norm(coords[i] - coords[j])
                    if (i==j):
                        rij = 1e5 #hack to remove i=j from summation
                    coords[i,0] = coords[i,0] + dx[j]*np.exp(-(rij/(2*correlation_length*self.ax+1e-5))**2)
                    coords[i,1] = coords[i,1] + dy[j]*np.exp(-(rij/(2*correlation_length*self.ay+1e-5))**2)
                    coords[i,2] = self.is_3D*(coords[i,2] + dz[j]*np.exp(-(rij/(2*correlation_length*self.az+1e-5))**2))
        if (is_periodic==True):
            pointconfig = PointDistribution(np.mod(coords,self.BoxSize[0]) - np.array(self.BoxSize)/2,self.diameter,self.BoxSize) 

        else:
            pointconfig = PointDistribution(coords[~out],self.diameter,self.BoxSize)
        return pointconfig

    def hex_lattice(self, noise=0, is_periodic=False, stacking="ABA"):
        """
        Perturbed hexagonal lattice in 2D/3D. Currently only uses uncorrelated noise.
        Returns a :class:`~tostada.PointDistribution.PointDistribution` object for further analysis.
        Note that only ``ax`` is used as the lattice constant, ``ay`` is ignored and ``az`` is only used for ``stacking='AAA'``.

        Parameters
        ----------
        noise : float, default: 0
            Uncorrelated perturbations. Normalized to lattice constants.

        is_periodic : bool, default: False
            Condition for periodic boundaries.

        stacking : str, default: 'ABA'
            Controls how the hexagonal lattice is stacked along the z-axis. Will be ignored when ``self.is_3D`` is ``False``.
            Valid options are:

            - ``'ABA'``: hcp (layer spacing fixed by geometry)

            - ``'AAA'``: columnar / hexagonally packed cylinders (layer spacing = ``self.az``)

            - ``'ABC'``: fcc along [111].

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            Perturbed hexagonal lattice points.
        """
        # Calculate number of columns and rows based on domain size and spacing
        #spacing = (2 / np.sqrt(3)) * self.ax
        spacing = (1) * self.ax
        cols = int(np.ceil(self.BoxSize[0] / spacing))
        rows = int(np.ceil(self.BoxSize[1] / (spacing * np.sqrt(3) / 2)))

        x_even = np.arange(0, cols * spacing, spacing)
        x_odd = x_even + spacing / 2
        y = np.arange(0, rows * spacing * np.sqrt(3) / 2, spacing * np.sqrt(3) / 2)

        x_even_grid, y_even_grid = np.meshgrid(x_even, y[::2])
        x_odd_grid, y_odd_grid = np.meshgrid(x_odd, y[1::2])

        x_coords = np.concatenate([x_even_grid.flatten(), x_odd_grid.flatten()])
        y_coords = np.concatenate([y_even_grid.flatten(), y_odd_grid.flatten()])
        if self.is_3D:
            if stacking == "AAA": 
                dz = self.az
                shifts = [(0.0, 0.0)]
            elif stacking == "ABA":
                dz = spacing * np.sqrt(2/3)        # hcp: c/2, set by geometry
                shifts = [(0.0, 0.0),(spacing/2, spacing*np.sqrt(3)/6)]
            elif stacking == "ABC":
                dz = spacing * np.sqrt(2/3)        # fcc viewed along [111]
                shifts = [(0.0, 0.0),(spacing/2, spacing*np.sqrt(3)/6),(0.0, spacing*np.sqrt(3)/3)]
            else:
                raise ValueError(f"stacking must be 'ABA', 'AAA' or 'ABC', got {stacking!r}.")
            layers = max(int(np.ceil(self.BoxSize[2] / dz)), 1)
            xs, ys, zs = [], [], []
            for k in range(layers):
                sx, sy = shifts[k % len(shifts)]
                xs.append(x_coords + sx)
                ys.append(y_coords + sy)
                zs.append(np.full(x_coords.shape, k * dz))
            x_coords = np.concatenate(xs)
            y_coords = np.concatenate(ys)
            z_coords = np.concatenate(zs)
        else:
            z_coords = np.zeros_like(x_coords)
        particle_num = int(len(x_coords))
        jit = np.random.uniform(-noise*spacing/2, noise*spacing/2,size=(particle_num, 3))  
        jit[:, 2] *= self.is_3D
        coords = np.column_stack((x_coords, y_coords, z_coords)) + jit
        box = np.array([self.BoxSize[0], self.BoxSize[1],
                        self.BoxSize[2] if self.is_3D else 1.0])
        if (is_periodic == True):
            coords = np.mod(coords, box)
            pointconfig = PointDistribution(coords - np.array(self.BoxSize)/2,self.diameter, self.BoxSize)
        else:
            keep = (coords[:, 0] < self.BoxSize[0]) & (coords[:, 1] < self.BoxSize[1]) 
            if self.is_3D:
                keep &= (coords[:, 2] < self.BoxSize[2])
            coords = coords[keep]
            pointconfig = PointDistribution(
                coords - np.array(self.BoxSize)/2, self.diameter,[self.BoxSize[0], self.BoxSize[1], self.BoxSize[2]*self.is_3D])
        return pointconfig
    
    def fourier_dual_ocp(self, q_f=None, init_state=None, **kwargs):
        r"""
        Create a Fourier-dual of a one-component plasma point distribution with periodic boundaries,
        such that its structure factor is given by

        .. math::

            \tilde{S}(q) = 1 - e^{-a_x q/\pi},

        where :math:`a_x` = ``self.ax``.
        Since :math:`\tilde{S}(q) \approx a_x q/\pi` for :math:`q \to 0`, the distribution is class II hyperuniform (:math:`\alpha = 1`):
        the number variance grows like :math:`R^{d-1} \ln(R)` `[1] <#ref-1>`__.
        Starting from a random sequential adsorption process, obtained via :meth:`RandomSequentialAdsorption`,
        the positions are optimized with :meth:`reciprocal_space_optimization`,
        until :math:`\tilde{S}(q)` matches the target for :math:`|q| \lt q_f`. Only implemented for 2D distributions.

        Parameters
        ----------
        q_f : float, optional
            Largest wave number up to which :math:`\tilde{S}(q)` is optimized. If not provided, it will be set to :math:`2\pi / a_x`.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Initial configuration for the optimization.
            If not provided, an RSA configuration will be used (``sdev_histo`` = ``0.2*self.ax`` and ``D0`` = ``0.25*self.ax``).

        **kwargs : dict, optional
            Further options passed to :meth:`reciprocal_space_optimization`:

            - ``qmax`` (float, default: :math:`6\pi/D_0`): Largest wave number of the tabulated target, where :math:`D_0` is ``diameter`` (``ax/2`` if ``diameter`` is ``0``).

            - ``tol`` (float, default: ``1e-8``): Tolerance of the optimizer.

            - ``maxiter`` (int, default: ``150``): Maximum number of iterations.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            Optimized point distribution approximating the target structure factor up to :math:`q_f`.

        Raises
        ------
        NotImplementedError
            If the distribution is 3D (``is_3D`` is ``True``).

        References
        ----------
        .. _ref-1:
        .. [1] \S. Torquato, "Hyperuniform states of matter", Physics Reports 745, 1-95 (2018), Sec. 5.1. https://arxiv.org/abs/1801.06924
        .. [2] \H. Wang, S. Torquato, *Designer pair statistics of disordered many-particle systems with novel properties*, J. Chem. Phys. 160, 044911 (2024). https://doi.org/10.1063/5.0189769
        """
        if getattr(self, 'is_3D', False):
            raise NotImplementedError("This method is only implemented for 2D distributions.")
        
        qmin = 2*np.pi/(self.BoxSize[0])
        q_f =  2*np.pi / (self.ax) if q_f is None else q_f 
        D0 = self.diameter if self.diameter != 0 else self.ax/2
        qmax = kwargs.get('qmax', 2*np.pi / (D0/3))
        print ('choosing qmax = {q1} and q_f = {q2}'.format(q1=qmax,q2=q_f)) 
        q = np.linspace(qmin,qmax,2000)
        Sq_1d = Sq_analytic(q,dmean=self.ax,param=None,option='fourier_dual_ocp')
        if (init_state==None):
            print ('Initial state undefined. Choosing random sequential adsorption process.')
            pts = self.RandomSequentialAdsorption(sdev_histo=0.2*self.ax, D0=0.25*self.ax)
        else:
            pts = init_state
        pointdist = self.reciprocal_space_optimization(target = np.c_[q,Sq_1d],Qmax = 0.9*qmax/np.sqrt(2),q_f=q_f,init_state=pts,**kwargs)
        return pointdist        

    def ginibre(self, q_f=None, init_state=None, **kwargs):
        r"""
        Create a Ginibre point distribution with periodic boundaries such that its structure factor is given by

        .. math::

            \tilde{S}(q) = 1 - \exp\left(-\frac{(a_x q)^2}{4\pi}\right)

        Uses :meth:`reciprocal_space_optimization` to optimize the point distribution,
        such that its structure factor matches the one above.
        Such a distribution is class I hyperuniform (:math:`\alpha=2`). Only implemented for 2D distributions.

        Parameters
        ----------
        q_f : float, optional
            Largest wave number up to which :math:`\tilde{S}(q)` is optimized. If not provided, it will be set to :math:`2\pi / a_x`.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Initial configuration for the optimization.
            If not provided, an RSA configuration will be used (``sdev_histo`` = ``0.2*self.ax`` and ``D0`` = ``0.25*self.ax``).

        **kwargs : dict, optional
            Further options passed to :meth:`reciprocal_space_optimization`:

            - ``qmax`` (float, default: :math:`6\pi/D_0`): Largest wave number of the tabulated target, where :math:`D_0` is ``diameter`` (``ax/2`` if ``diameter`` is ``0``).

            - ``tol`` (float, default: ``1e-8``): Tolerance of the optimizer.

            - ``maxiter`` (int, default: ``150``): Maximum number of iterations.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The optimized point distribution.

        Raises
        ------
        NotImplementedError
            If the distribution is 3D (``is_3D`` is ``True``).

        References
        ----------
        [1] \S. Torquato, *Hyperuniform states of matter*, Phys. Rep. 745 (2018), Secs. 5.1, 10.3.
        """
        if getattr(self, 'is_3D', False):
            raise NotImplementedError("This method is only implemented for 2D distributions.")
        
        qmin = 2*np.pi/(self.BoxSize[0])
        q_f =  2*np.pi / (self.ax) if q_f is None else q_f 
        D0 = self.diameter if self.diameter != 0 else self.ax/2
        qmax = kwargs.get('qmax', 2*np.pi / (D0/3))
        print ('choosing qmax = {q1} and q_f = {q2}'.format(q1=qmax,q2=q_f)) 
        q = np.linspace(qmin,qmax,2000)
        Sq_1d = Sq_analytic(q,dmean=self.ax,param=None,option='ginibre')
        if (init_state==None):
            print ('Initial state undefined. Choosing random sequential adsorption process.')
            pts = self.RandomSequentialAdsorption(sdev_histo=0.2*self.ax, D0=0.25*self.ax)
        else:
            pts = init_state
        pointdist = self.reciprocal_space_optimization(target = np.c_[q,Sq_1d],Qmax = 0.9*qmax/np.sqrt(2),q_f=q_f,init_state=pts,**kwargs)
        return pointdist

    def anti_hyperuniform(self,q_f=None,init_state=None,**kwargs):
        r"""
        Create an anti-hyperuniform point distribution with periodic boundaries such that its structure factor is given by

        .. math::

            \tilde{S}(q) = 1 + \frac{1}{a_x q}.

        Since :math:`\tilde{S}(q)` diverges as :math:`q \to 0`, the distribution is anti-hyperuniform (:math:`\alpha = -1`).
        Uses :meth:`reciprocal_space_optimization` to match the structure factor above. Only implemented for 2D distributions.

        Parameters
        ----------
        q_f : float, optional
            Largest wave number up to which :math:`\tilde{S}(q)` is optimized. If not provided, it will be set to :math:`2\pi / a_x`.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Initial configuration for the optimization.
            If not provided, an RSA configuration will be used (``sdev_histo`` = ``0.2*self.ax`` and ``D0`` = ``0.25*self.ax``).

        **kwargs : dict, optional
            Further options passed to :meth:`reciprocal_space_optimization`:

            - ``qmax`` (float, default: :math:`6\pi/D_0`): Largest wave number of the tabulated target, where :math:`D_0` is ``diameter`` (``ax/2`` if ``diameter`` is ``0``).

            - ``tol`` (float, default: ``1e-8``): Tolerance of the optimizer.

            - ``maxiter`` (int, default: ``150``): Maximum number of iterations.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The optimized point distribution.

        Raises
        ------
        NotImplementedError
            If the distribution is 3D (``is_3D`` is ``True``).

        References
        ----------
        [1] \S. Torquato, *Hyperuniform states of matter*, Phys. Rep. 745 (2018), Sec. 5.1.
        """
        if getattr(self, 'is_3D', False):
            raise NotImplementedError("This method is only implemented for 2D distributions.")
        
        qmin = 2*np.pi/(self.BoxSize[0])
        q_f =  2*np.pi / (self.ax) if q_f is None else q_f 
        D0 = self.diameter if self.diameter != 0 else self.ax/2
        qmax = kwargs.get('qmax', 2*np.pi / (D0/3))
        print ('choosing qmax = {q1} and q_f = {q2}'.format(q1=qmax,q2=q_f)) 
        q = np.linspace(qmin,qmax,2000)
        Sq_1d = Sq_analytic(q,dmean=self.ax,param=None,option='anti_hud')
        if (init_state==None):
            print ('Initial state undefined. Choosing random sequential adsorption process.')
            pts = self.RandomSequentialAdsorption(sdev_histo=0.2*self.ax, D0=0.25*self.ax)
        else:
            pts = init_state
        pointdist = self.reciprocal_space_optimization(target = np.c_[q,Sq_1d], Qmax = 0.9*qmax/np.sqrt(2),q_f=q_f,init_state=pts,**kwargs)
        return pointdist

    def hermite_gaussian(self,q_f=None,init_state=None,**kwargs):
        r"""
        Create a Hermite-Gaussian point distribution with periodic boundaries such that its structure factor is given by

        .. math::

            \tilde{S}(q) = 1 - v(q) \, e^{-(a_x q)^2/2},

        with

        .. math::

            v(q) = \lambda \sqrt{2\pi} \left[ 4 (a_x q)^4 - 12 (a_x q)^2 + 3 \right],

        where :math:`\lambda` = ``lam``. Since :math:`\tilde{S}(q) \ge 0` is required for all :math:`q`,
        valid values are approximately :math:`-0.129 \le \lambda \le 0.107`.
        In this range :math:`\tilde{S}(0) > 0`, i.e. the distribution is non-hyperuniform (:math:`\alpha = 0`).
        Only implemented for 2D distributions.

        Parameters
        ----------
        q_f : float, optional
            Largest wave number up to which :math:`\tilde{S}(q)` is optimized. If not provided, it will be set to :math:`2\pi / a_x`.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Initial configuration for the optimization.
            If not provided, an RSA configuration will be used (``sdev_histo`` = ``0.2*self.ax`` and ``D0`` = ``0.25*self.ax``).

        **kwargs : dict, optional
            Further options passed to :meth:`reciprocal_space_optimization`:

            - ``lam`` (float, default: ``1/15``): Amplitude :math:`\lambda` of the Hermite-Gaussian term in :math:`\tilde{S}(q)`.

            - ``qmax`` (float, default: :math:`6\pi/D_0`): Largest wave number of the tabulated target, where :math:`D_0` is ``diameter`` (``ax/2`` if ``diameter`` is ``0``).

            - ``tol`` (float, default: ``1e-8``): Tolerance of the optimizer.

            - ``maxiter`` (int, default: ``150``): Maximum number of iterations.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The optimized point distribution.

        Raises
        ------
        NotImplementedError
            If the distribution is 3D (``is_3D`` is ``True``).

        References
        ----------
        [1] \H. Wang, S. Torquato, *Designer pair statistics of disordered many-particle systems with novel properties*, J. Chem. Phys. 160, 044911 (2024). https://doi.org/10.1063/5.0189769
        """
        if getattr(self, 'is_3D', False):
            raise NotImplementedError("This method is only implemented for 2D distributions.")

        qmin = 2*np.pi/(self.BoxSize[0])
        q_f =  2*np.pi / (self.ax) if q_f is None else q_f 
        D0 = self.diameter if self.diameter != 0 else self.ax/2
        qmax = kwargs.get('qmax', 2*np.pi / (D0/3))
        print ('choosing qmax = {q1} and q_f = {q2}'.format(q1=qmax,q2=q_f)) 
        q = np.linspace(qmin,qmax,2000)
        Sq_1d = Sq_analytic(q,dmean=self.ax,param=kwargs.get('lam',1/15),option='hermite_gaussian')
        if (init_state==None):
            print ('Initial state undefined. Choosing random sequential adsorption process.')
            pts = self.RandomSequentialAdsorption(sdev_histo=0.2*self.ax, D0=0.25*self.ax)
        else:
            pts = init_state
        pointdist = self.reciprocal_space_optimization(target = np.c_[q,Sq_1d], Qmax = 0.9*qmax/np.sqrt(2), q_f=q_f,init_state=pts, **kwargs)
        return pointdist
    
    def reciprocal_space_optimization(self, target, Qmax, q_f=None, init_state=None, **kwargs):
        r"""
        Create a point distribution with periodic boundaries for a prescribed structure factor.
        Shifts positions until :math:`\tilde{S}(q)` matches the target structure factor in the region :math:`\pi / L_x \lt |q| \lt q_f`.
        Currently only implemented in 2D.

        Uses :class:`~tostada.Optimization.Optimization` (L-BFGS-B) to minimize

        .. math::

            \Phi = \frac{\sum_{\mathbf{q}} W(q) \left[ \tilde{S}(\mathbf{q}) - T(\mathbf{q}) \right]^2}{\sum_{\mathbf{q}} W(q)} + \Phi_\mathrm{overlap},
            \qquad \pi / L_x < |\mathbf{q}| < q_f,

        where :math:`\Phi_\mathrm{overlap}` is a short-range repulsion which penalizes overlapping particles.

        Parameters
        ----------
        target : ~numpy.ndarray
            Either an angular-averaged target of shape ``(n, 2)`` with columns :math:`q, \tilde{S}(q)`,
            where :math:`q` has to reach the corners of the q-grid (slightly beyond :math:`\sqrt{2} \cdot Q_\mathrm{max}`),
            or a 2D target of shape ``(3, n_ky, 2*n_kx - 1)`` containing :math:`q_x, q_y, \tilde{S}`,
            given on the grid of :meth:`~tostada.PointDistribution.PointDistribution.Sk_jax_custom` up to ``Qmax``.

        Qmax : float
            Extent of the reciprocal-space grid on which :math:`\tilde{S}(\mathbf{q})` is computed.
            Note: Since pair correlations are evaluated using the structure factor, the larger this value,
            the better the resolution of the pair correlation function (``dr = pi/Qmax``).

        q_f : float, optional
            Largest wave number which is optimized. If not provided, it will be set to :math:`2\pi/a_x`.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Initial point distribution. If ``None``, a random sequential adsorption configuration is generated.
            See :meth:`RandomSequentialAdsorption`.

        **kwargs : dict, optional
            Further options passed to :meth:`~tostada.Optimization.Optimization.optimize`:

            - ``maxiter`` (int, default: ``150``): Maximum number of iterations.

            - ``tol`` (float, default: ``1e-8``): Tolerance for the optimizer.

            - ``s_trend`` (str, default: ``'soft'``): Weights :math:`W(q)`. ``'soft'`` (default) emphasizes small :math:`q` with :math:`e^{-(d_\mathrm{mean} q/2)^2}`, ``'hard'`` weights all :math:`q` equally.

            - ``g_trend`` (str, default: ``'exp'``): Radial shape of the repulsion, ``'exp'`` (default), ``'linear'`` or ``'linear2'``.

            - ``masked_pos`` (:class:`~numpy.ndarray`, default: ``None``): Positions of shape ``(M, 2)`` which are kept fixed - they need to be considered for the objective function (and gradients). They contribute to :math:`\tilde{S}(\mathbf{q})` but are not part of the returned distribution.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The optimized point distribution.
        """
        q_f =  2*np.pi / (self.ax) if q_f is None else q_f 
        D0 = self.diameter if self.diameter != 0 else self.ax/2
        maxiter = kwargs.get('maxiter',150)
        tol = kwargs.get('tol',1e-8)
        masked_pos = kwargs.get('masked_pos',None)
        if (init_state==None):
            print ('Initial state undefined. Choosing random sequential adsorption process.')
            pts = self.RandomSequentialAdsorption(sdev_histo=0.2*self.ax, D0=0.25*self.ax)
        else:
            pts = init_state
        opt = Optimization(pts,Qmax= Qmax ) 
        if (target is not None and target.ndim==2):
            opt.Target = opt.interpolate_Target1D(target)
        else:
            opt.Target = target
        opt_dist = opt.optimize(q_f = q_f,D0=D0,maxiter=maxiter,
                                tol=tol,masked_pos=masked_pos,
                                g_trend=kwargs.get('g_trend','exp'),s_trend=kwargs.get('s_trend','soft'))
        return PointDistribution(opt.opt_positions,diameter=self.diameter,BoxSize=self.BoxSize)

    def RandomSequentialAdsorption(self,sdev_histo=0.06,D0=None,limit=int(1e6),substrate=None):
        r"""
        Random Sequential Adsorption process in 2D/3D. Sequentially deposits particles based on a half-Gaussian probabilistic model,
        until a desired particle density given by ``1/(self.ax**self.ndim)`` is reached.
        The acceptance probability for a new particle follows the rule:

        .. math::

            P = \begin{cases}
            0 & r_\mathrm{min} < D_0 \\
            \prod_{i=1}^{N} p(r_i - D_0) & D_0 \le r_\mathrm{min} \le a_x \\
            1 & r_\mathrm{min} > a_x
            \end{cases}

        where :math:`r_i` is the distance between the new particle and its :math:`i`-th nearest neighbor,
        :math:`r_\mathrm{min} = r_1`, and :math:`N` is up to 6 in 2D and 12 in 3D. The function :math:`p` is a half-Gaussian:

        .. math::

            p(x) = \begin{cases}
            \exp\left(-\frac{(x - \mu)^2}{2 \sigma^2}\right) & x < \mu \\
            1 & x \ge \mu
            \end{cases}

        with :math:`\mu = a_x - D_0` and :math:`\sigma` = ``sdev_histo``.

        Parameters
        ----------
        sdev_histo : float, default: 0.06
            Standard deviation of the half-Gaussian used in the probability function, in the same units as ``self.ax`` (µm).
            The smaller the value, the more likely a new particle will be rejected.

        D0 : float, default: None
            Particle diameter and therefore the minimal allowed distance between particles, in order to avoid overlaps.
            If ``None``, ``self.diameter`` is used.

        limit : int, default: 1e6
            Maximum limit for the iterations.
            Typically, the simulation stops well under this limit,
            but if ``sdev_histo`` is very small compared to the mean inter-particle distance, the simulation will reach near this limit.

        substrate : :class:`~tostada.PhaseDistribution.PhaseDistribution`, optional
            Carry out the deposition on a substrate.
            The substrate must be defined using :class:`~tostada.PhaseDistribution.PhaseDistribution`.
            The particles are forbidden from sticking in porous regions. If ``None``, assumes a flat substrate with no pores/roughness.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The generated point distribution.
        """
        D0 = self.diameter if D0 is None else D0

        def is_forbidden(pos,substrate):
            pos = pos + np.array(self.BoxSize)/2
            pos = np.int32(pos/substrate.resolution)
            is_forbidden_roi = np.prod(np.isin(pos[:2],np.array(np.where(substrate.image==0))))           
            return np.bool_(is_forbidden_roi)
        #SUPPORT FUNCTIONS
        def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█'):
            """
            Call in a loop to create terminal progress bar
            @params:
                iteration   - Required  : current iteration (Int)
                total       - Required  : total iterations (Int)
                prefix      - Optional  : prefix string (Str)
                suffix      - Optional  : suffix string (Str)
                decimals    - Optional  : positive number of decimals in percent complete (Int)
                length      - Optional  : character length of bar (Int)
                fill        - Optional  : bar fill character (Str)
            """
            percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
            filledLength = int(length * iteration // total)
            bar = fill * filledLength + '-' * (length - filledLength)
            print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end = '\r')
            # Print New Line on Complete
            if iteration == total: 
                print()

        areaF = 1/(self.ax)**self.ndim # target particle density
        FF=0
        mean = self.ax - D0
        coords=np.zeros([1,3],dtype=float)   
        printProgressBar(0, limit, prefix = 'Generating Pattern (T='+str(limit)+'):', suffix = '', length = 30)

        i=0
        
        N_estimate = int(np.power(self.BoxSize[0]/self.ax,self.ndim))
        print ('Estimated particles to be deposited={N} with mean inter-particle distance={d}'.format(N=N_estimate,d=self.ax))
        #placed=0
        placedLastRound=True
        posTree=0
        for i in range(limit):
            Particles = PointDistribution(coords,D0,self.BoxSize)
            FF = Particles.particledensity
            #placed=0
            if FF>=areaF:
                break
            printProgressBar(i, limit, prefix = 'Generating Pattern (T='+str(limit)+'):', suffix = 'Current FF='+str("%.3f" % FF)+' of '+str("%.3f" % areaF), length = 30)

            #randomly decide on (x,y)
            x = np.random.uniform(-self.BoxSize[0]/2,self.BoxSize[1]/2)
            y = np.random.uniform(-self.BoxSize[1]/2,self.BoxSize[1]/2)
            z = np.random.uniform(-self.BoxSize[2]/2,self.BoxSize[2]/2)
            newCoord=[x,y,z]
            #adjsph=Particles.adjacent_particles(Lx=self.BoxSize[0],Ly=self.BoxSize[1])
            adjsph = Particles.tessellate()
            #how many neighbors to consider to calculated sticking probability
            nn = (self.ndim-1)*6 
            if len(adjsph)<nn:
                n_neighbors=len(adjsph)
            else:
                n_neighbors=nn

            if placedLastRound or posTree==0:
                placedLastRound=False
                posTree=sp.spatial.cKDTree(adjsph)
                
            #"""
            Result=posTree.query(newCoord,k=1)
            NNdist=Result[0]
            
            forbidden_region = False if substrate is None else is_forbidden(newCoord,substrate)
            if NNdist<D0:
                continue
            #if NNdist>mean+self.diameter:
            if np.logical_and(NNdist > (mean+D0),forbidden_region==False):
                coords=np.vstack((coords,newCoord))
                #placed+=1
                placedLastRound=True
                continue
            #"""
            randn=np.random.rand()

            Result=posTree.query(newCoord,k=n_neighbors)
                    
            NNdists=Result[0]
            probStick=1
            for neighbor in range(n_neighbors):
                probStick*=RSA_distribution_function(NNdists[neighbor]-D0,mean,sdev_histo)

            #if probStick>=randn:
            if np.logical_and(probStick>=randn,forbidden_region==False):
                coords=np.vstack((coords,newCoord))
                #placed+=1
                placedLastRound=True

        pointconfig = PointDistribution(coords,D0,self.BoxSize)
        print("number of experiments:"+str(i))
        return pointconfig

    def metropolis(self,potential,kT,r_cut=None,potential_kwargs=None,init_state=None,
                        external=None,external_kwargs=None,is_periodic=True,z_periodicity=None,
                        ndim=None,seed=None,**kwargs):
        r"""
        Equilibrium point distribution under an arbitrary isotropic pair potential, sampled with
        NVT Metropolis Monte Carlo in 2D/3D.

        Unlike the :meth:`reciprocal-space methods <reciprocal_space_optimization>` above,
        which impose a target :math:`\tilde{S}(q)` at zero temperature, this is a forward model:
        the interaction is prescribed and the structure is whatever that interaction produces at a finite temperature ``kT``.

        Parameters
        ----------
        potential : callable
            Pair potential ``u(r,**potential_kwargs)`` evaluated on an array of pair distances. Any
            callable of this shape works. See :mod:`~tostada.Statistics` for
            :func:`~tostada.Statistics.yukawa_potential_hard`,
            :func:`~tostada.Statistics.inverse_power_potential`,
            :func:`~tostada.Statistics.wca_potential`,
            :func:`~tostada.Statistics.hertzian_potential`,
            :func:`~tostada.Statistics.lennard_jones_potential`,
            :func:`~tostada.Statistics.square_well_potential` and
            :func:`~tostada.Statistics.tabulated_potential`.

        kT : float
            Temperature in units of the energy scale of the potential (:math:`k_B = 1`).

        r_cut : float, optional
            Interaction range. Pairs beyond ``r_cut`` are ignored, so it must be large enough that
            ``u(r_cut)`` is negligible. If ``None``, ``4*ax`` capped at ``0.45*min(Lx,Ly)``.

        potential_kwargs : dict, optional
            Parameters forwarded to ``potential``, e.g. ``dict(eps=5,kappa=0.5,...)``.

        init_state : ~tostada.PointDistribution.PointDistribution, optional
            Starting configuration. If ``None``, a perturbed rectangular lattice is used.
            A lattice is the safe default for a potential with a hard core: Metropolis never accepts a move that creates an overlap,
            so a configuration that starts overlap-free stays overlap-free,
            whereas a :meth:`Poisson process <poisson>` starts with overlaps that can take many sweeps to anneal out.
            For a soft potential (:func:`WCA <tostada.Statistics.wca_potential>`,
            :func:`Hertzian <tostada.Statistics.hertzian_potential>`, Gaussian-like) :meth:`self.poisson() <poisson>` is equally fine.

        external : callable, optional
            External field ``u_ext(pos,**external_kwargs)`` acting on a single particle,
            where ``pos`` is an array of shape ``(3,)``.
            Use :func:`~tostada.Statistics.harmonic_potential` for a trap along one axis.

        external_kwargs : dict, optional
            Parameters forwarded to ``external``,
            e.g. ``dict(A=1,r0=0,axis=2)`` for :func:`~tostada.Statistics.harmonic_potential`.

        is_periodic : bool, default: True
            Periodic boundaries along x and y.

        z_periodicity : bool, default: None
            Periodic boundaries along z. If ``None``, defaults to ``self.is_3D``, so a 3D box is periodic
            in all three directions. Set ``False`` for a confined monolayer held by an external trap.

        ndim : int, optional
            Force 2 or 3. If ``None``, uses ``self.ndim``. Set it to 3 when ``init_state`` is a distribution
            that was built flat and given a z-column afterwards, since
            :class:`~tostada.PointDistribution.PointDistribution` fixes its own ``ndim`` at construction time.

        seed : int, optional
            Random seed for reproducibility.

        **kwargs : dict, optional
            Forwarded to :meth:`MonteCarlo.run() <tostada.monte_carlo.MonteCarlo.run>`. The useful ones:

            - ``n_sweeps`` (int, default: ``2000``): Production sweeps.

            - ``n_equil`` (int, default: ``500``): Equilibration sweeps, the only ones during which the step size is tuned.

            - ``delta`` (float, default: ``1.0``): Trial displacement in units of ``dmean/2``.

            - ``delta_z`` (float, default: ``None``): Separate trial displacement along z, for confined 3D systems.

            - ``stride`` (int, default: ``0``): Store a configuration every ``stride`` production sweeps in ``self.mc.samples``, for ensemble averages of :math:`\tilde{S}(q)` or :math:`G_2(r)`.

            - ``report_every`` (int, default: ``500``): Print energy and acceptance every this many sweeps. ``0`` silences it.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The sampler is kept as :class:`self.mc <tostada.monte_carlo.MonteCarlo>`, so ``self.mc.energies``, ``self.mc.acceptance`` and
            ``self.mc.samples`` remain available after the run.
        """
        from tostada.monte_carlo import MonteCarlo
        if (r_cut is None):
            r_cut = np.minimum(4.0*self.ax, 0.45*np.min(self.BoxSize[:2]))
            print ('r_cut undefined. Choosing r_cut = {r}'.format(r=r_cut))
        if (init_state is None):
            print ('Initial state undefined. Choosing a perturbed rectangular lattice.')
            if seed is not None:
                np.random.seed(seed)
            pts = self.rect_lattice(noise=0.7)
        else:
            pts = init_state
        z_periodicity = self.is_3D if z_periodicity is None else z_periodicity
        self.mc = MonteCarlo(pts,potential,kT=kT,r_cut=r_cut,
                            potential_kwargs=potential_kwargs,
                            external=external,external_kwargs=external_kwargs,
                            is_periodic=is_periodic,z_periodicity=z_periodicity,
                            ndim=self.ndim if ndim is None else ndim,seed=seed)
        n_sweeps = kwargs.pop('n_sweeps',2000)
        n_equil  = kwargs.pop('n_equil',500)
        pointconfig = self.mc.run(n_sweeps=n_sweeps,n_equil=n_equil,**kwargs)
        return pointconfig     