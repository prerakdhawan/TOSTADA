from tostada.PointDistribution import PointDistribution
import autograd.numpy as np
import scipy as sp
from tostada.Statistics import RSA_distribution_function,Sq_analytic
from tostada.Optimization import Optimization
import warnings
from scipy.stats import binned_statistic,norm,cauchy,halfnorm

class Pointprocess:
    """
    TODO: Verify Docstrings

    Create a definition of a point process for a size, point-spacing (pitch or mean interparticle distance) in 2D/3D. 
    This can be used to create common poing distributions (tostada.PointDistribution) like perturbed square
    or hexagonal lattices or Monte-Carlo type processes (Random-Sequential Adsorption or soft- and hard-core Matern type III).

    Parameters
    ----------
    BoxSize : float | list
        Size of the computational domain along each axes as [Lx,Ly,Lz]. If `BoxSize` is scalar `self.BoxSize` will be set to [Lx, Lx, Lx]
    diameter : 
        Diameter of each particle
    ax : float
        Particle distance along x axis
    ay : float, optional
        Particle distance along y axis. Default : ax
    az : float, optional
        Particle distance along z axis. Default : ax
    is_3d : bool, optional
        If True, Lz = 0 of `self.BoxSize`. Default : False

    Attributes
    ----------
    ndim : int
        Number of dimensions (2 or 3).
    particle_density : float
        Particle density in the box
    estimated_particles : int
        Estimated particles in the box given by particle density :math:`\cdot` box volume 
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
    
    def poisson(self,seed=None,is_periodic=True):
        """
        Generate a poisson-type point distribution in 2D/3D with/without periodic boundaries. The points are uncorrelated.

        Parameters
        ----------

        seed : int, optional
            Random seed for reproducibility
        
        is_periodic : bool, optional
            Condition for periodic boundaries. Default : True.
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
        """
        Generate HIP (Hyperplane Intersection Process) point distribution. Such a distribution is anti-hyperuniform (S(q) diverges at q->0). 
        First, random uniform lines are generated inside a box. If an intersection point of a pair of lines lies inside the box, the point is selected for the point distribution. 
        The distribution is always wrapped inside the box and thus obeys periodic boundaries.
        TODO : Currently only implemented for 2D.
        ! Note : Due to nature of the process, the distribution may not have a fixed number of particles and statistical stability is not expected.
        
        Parameters
        -----------

        seed : int, optional
            Random seed for reproducibility
        
        Returns
        --------
        PointDistribution  : PointDistribution 
            
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Generate random lines in the Poisson line process
        # Line representation: rho = x*cos(theta) + y*sin(theta)
        num_lines = int(2 * self.BoxSize[0] * (1/self.ax) * np.pi)
        num_lines = int ((self.BoxSize[0]/self.ax)) # along each axis
        theta = np.random.uniform(0, np.pi, num_lines)
        max_rho = self.BoxSize[0] * np.sqrt(2) / 2  # Half diagonal of the box
        rho = np.random.uniform(-max_rho, max_rho, num_lines)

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
                if 0 <= x <= self.BoxSize[0] and 0 <= y <= self.BoxSize[1]:
                    intersections.append([x, y])
        
        points = np.array(intersections) if intersections else np.array([]).reshape(0, 2)
        points = np.c_[points[:,0],points[:,1],np.zeros(points.shape[0])]
        return PointDistribution(points-np.array(self.BoxSize)/2,diameter=self.diameter,BoxSize=self.BoxSize)

    def rect_lattice(self,noise=0,correlation_length=0,is_periodic=True):
        """
        Pertubed rectangular lattice in 2D or 3D. Perturbations can either be uniform for each lattice site or correlated by a correlation function. 
        Currently correlation function is a simple gaussian with correlation length. Returns a PointDistribution object for further analysis.
        
        Parameters
        ----------
        noise : float
            Un-correlated perturbations. Normalized to lattice constants.

        correlation_length : float 
            Correlation length for the perturbations. Normalized to lattice constants.
        
        is_periodic : bool, optional
            Condition for periodic boundaries. Default : True.
            
        Returns
        -------
        PointDistribution object 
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

    def hex_lattice(self, noise=0,is_periodic=False,stacking="ABA"):
        """
        Pertubed hexagonal lattice in 2D/3D. Currently only uses uncorrelated noise. Returns a PointDistribution object for further analysis.
        
        Parameters
        ----------
        noise : float
            Un-correlated perturbations. Normalized to lattice constants.        
        
        stacking : {"ABA", "AAA", "ABC"}
                    3D only; ignored when self.is_3D is False. 
                    "ABA" : hcp (layer spacing fixed by geometry), 
                    "AAA" : columnar / hexagonally packed cylinders (layer spacing = self.az), 
                    "ABC" : fcc along [111].
        Returns
        -------
        PointDistribution object 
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
    
    def fourier_dual_ocp(self,q_f=None,init_state=None,**kwargs):
        """
        Create a fourier-dual of a one-component plasma point distribution with periodic boundaries such that its structure factor is given by S(q) = 1 - exp(-(aq)/pi). 
        Such a distribution is class II hyperuniform (alpha=1). For reference, refer https://doi.org/10.1063/5.0189769.

        Parameters
        ----------
        **kwargs
            - **qmax** (`float, optional`): Maximum value in the reciprocal space until which the structure factor is computed.
              Note : since pair-correlations are evaluated using structure factor, larger this value, better resolution in pair correlation (dr = 2pi/qmax).
              Default : 2pi / (diameter/2)
            - **tol** (`float, optional`): Tolerance for the optimizer
            - **maxiter** (`int, optional`): Maximum number of iterations for the optimizer

        Returns
        -------
        PointDistribution : PointDistribution

        """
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

    def ginibre(self,q_f=None,init_state=None,**kwargs):
        """
        Create a Ginibre point distribution with periodic boundaries such that its structure factor is given by S(q) = 1 - exp(-(aq)^2/4pi). 
        Such a distribution is class I hyperuniform (alpha=2). For reference, refer https://doi.org/10.1063/5.0189769.

        Parameters
        ----------
        **kwargs
            - **qmax** (`float, optional`): Maximum value in the reciprocal space until which the structure factor is computed.
              Note : since pair-correlations are evaluated using structure factor, larger this value, better resolution in pair correlation (dr = 2pi/qmax).
              Default : 2pi / (diameter/2)
            - **tol** (`float, optional`): Tolerance for the optimizer
            - **maxiter** (`int, optional`): Maximum number of iterations for the optimizer

        Returns
        -------
        PointDistribution : PointDistribution

        """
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
        """
        Create a anti-hyperuniform point distribution such that its structure factor is given by S(q) = 1 + 1/q. 
        Such a distribution is anti-hyperuniform (alpha < 0). 

        Parameters
        ----------
        **kwargs
            - **qmax** (`float, optional`): Maximum value in the reciprocal space until which the structure factor is computed.
              Note : since pair-correlations are evaluated using structure factor, larger this value, better resolution in pair correlation (dr = 2pi/qmax).
              Default : 2pi / (diameter/2)
            - **tol** (`float, optional`): Tolerance for the optimizer
            - **maxiter** (`int, optional`): Maximum number of iterations for the optimizer

        Returns
        -------
        PointDistribution : PointDistribution

        """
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
        """
        Create a hermite gaussian point distribution with periodic boundaries such that its structure factor is given by S(q) = 1 - v(q) * exp(-q^2/2). 
        Such a distribution is non-hyperuniform (alpha = 0). For reference, refer https://doi.org/10.1063/5.0189769.

        Parameters
        ----------
        **kwargs
            - **qmax** (`float, optional`): Maximum value in the reciprocal space until which the structure factor is computed.
              Note : since pair-correlations are evaluated using structure factor, larger this value, better resolution in pair correlation (dr = 2pi/qmax).
              Default : 2pi / (diameter/2)
            - **tol** (`float, optional`): Tolerance for the optimizer
            - **maxiter** (`int, optional`): Maximum number of iterations for the optimizer

        Returns
        -------
        PointDistribution : PointDistribution

        """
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
        pointdist = self.reciprocal_space_optimization(target = np.c_[q,Sq_1d], Qmax = 0.9*qmax/np.sqrt(2),q_f=q_f,init_state=pts,**kwargs)
        return pointdist
    
    def reciprocal_space_optimization(self,target,Qmax,q_f=None,init_state=None,**kwargs):
        """
        Create a point distribution with periodic boundaries for a prescribed structure factor. Uses tostada.Optimization for gradient-based optimization.
        Such a distribution is class I hyperuniform.

        Parameters
        ----------
        target : ndarray
            reciprocal space target. Can be angular-averaged [q, Sq] array or [q_x , q_y, Sq] array.

        Qmax : float
            Maximum value in the reciprocal space until which the structure factor is computed. 
            Note : since pair-correlations are evaluated using structure factor, larger this value, better resolution in pair correlation (dr = 2pi/qmax).
            Default : 2pi / (diameter/2)   

        q_f : float
            Maximum reciprocal space vector until which the structure factor is optimized against a target or simply minimized (S=0). 

        **kwargs
            - **tol** (`float, optional`): Tolerance for the optimizer
            - **maxiter** (`int, optional`): Maximum number of iterations for the optimizer

        Returns
        -------
        PointDistribution : PointDistribution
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
        if (target.ndim==2):
            opt.Target = opt.interpolate_Target1D(target)
        else:
            opt.Target = target
        opt_dist = opt.optimize(q_f = q_f,D0=D0,maxiter=maxiter,
                                tol=tol,masked_pos=masked_pos,
                                g_trend=kwargs.get('g_trend','exp'),s_trend=kwargs.get('s_trend','soft'))
        return PointDistribution(opt.opt_positions,diameter=self.diameter,BoxSize=self.BoxSize)

    def RandomSequentialAdsorption(self,sdev_histo=0.06,D0=None,limit=int(1e6),substrate=None):
        """
        Random Sequential Adsorption process in 2D/3D. Sequentially deposits particles based on a half-gaussian probabilistic model until a desired particle density is reached. 
        Avoids overlapping particles.

        Parameters
        ----------
        sdev_histo : float, optional
            Width of histogram used in the probability function. Smaller the value, more likely a new particle will be rejected. Default : 0.06 microns
        limit : int, optional
            Maximum limit for the iterations. 
            Typically, the simulation stops well under this limit but if sdev_histo is very small compared to mean interparticle distance, the simulation will reach near this limit.
        
        substrate : tostada.PhaseDistribution object, optional
            Carry out the deposition on a substrate. The substrate must be defined using tostada.PhaseDistribution. The particles are forbidden from sticking in porous regions.
            If None, assumes a flat substrate with no pores/roughness.

        Returns
        -------
        PointDistribution : PointDistribution
        """
        D0 = self.diameter if D0 is None else D0

        def is_forbidden(pos,substrate):
            pos = pos + np.array(self.BoxSize)/2
            pos = np.int32(pos/substrate.resolution)
            is_forbidden_roi = np.prod(np.isin(pos[:2],np.array(np.where(substrate.image==0))))           
            return np.bool(is_forbidden_roi)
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
        """
        Equilibrium point distribution under an arbitrary isotropic pair potential, sampled with
        NVT Metropolis Monte-Carlo in 2D/3D.

        Unlike the reciprocal-space methods above, which impose a target S(q) at zero temperature,
        this is a forward model: the interaction is prescribed and the structure is whatever that
        interaction produces at a finite temperature kT.
    
        Parameters
        ----------

        potential : callable
            Pair potential u(r,**potential_kwargs) evaluated on an array of pair distances. Any
            callable of this shape works. See Statistics.py for yukawa_potential_hard,
            inverse_power_potential, wca_potential, hertzian_potential, lennard_jones_potential,
            square_well_potential and tabulated_potential.

        kT : float
            Temperature in units of the energy scale of the potential (kB = 1).

        r_cut : float, optional
            Interaction range. Pairs beyond r_cut are ignored, so it must be large enough that
            u(r_cut) is negligible. If None, 4*ax capped at 0.45*min(Lx,Ly).

        potential_kwargs : dict, optional
            Parameters forwarded to `potential`, e.g. dict(eps=5,kappa=0.5,...).

        init_state : tostada.PointDistribution, optional
            Starting configuration. If None, a perturbed rectangular lattice is used. A lattice is
            the safe default for a potential with a hard core: Metropolis never accepts a move that
            creates an overlap, so a configuration that starts overlap-free stays overlap-free,
            whereas a poisson process starts with overlaps that can take many sweeps to anneal out.
            For a soft potential (wca, hertzian, gaussian-like) self.poisson() is equally fine.

        external : callable, optional
            External field u_ext(pos,**external_kwargs) acting on a single particle. Use
            Statistics.harmonic_potential for a trap along one axis.

        external_kwargs : dict, optional
            Parameters forwarded to `external`.

        is_periodic : bool, optional
            Periodic boundaries along x and y. Default : True

        z_periodicity : bool, optional
            Periodic boundaries along z. If None, defaults to self.is_3D, so a 3D box is periodic
            in all three directions. Set False for a confined monolayer held by an external trap.
            Default : None

        ndim : int, optional
            Force 2 or 3. If None, uses self.ndim. Set it to 3 when init_state is a distribution
            that was built flat and given a z-column afterwards, since PointDistribution fixes its
            own ndim at construction time.

        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------

        tostada.PointDistribution object

        The sampler is kept as self.mc, so self.mc.energies, self.mc.acceptance and
        self.mc.samples remain available after the run.

        kwargs
        ------
        Forwarded to MonteCarlo.run(). The useful ones:

        n_sweeps : int
            Production sweeps. Default : 2000
        n_equil : int
            Equilibration sweeps, the only ones during which the step size is tuned. Default : 500
        delta : float
            Trial displacement in units of dmean/2. Default : 1.0
        delta_z : float
            Separate trial displacement along z, for confined 3D systems.
        stride : int
            Store a configuration every `stride` production sweeps in self.mc.samples, for
            ensemble averages of S(q) or g(r).
        report_every : int
            Print energy and acceptance every this many sweeps. 0 silences it.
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