import tostada.Statistics as stats
#import importlib
#importlib.reload(stats)
import numpy as np
from scipy.stats import norm

def generate_grf(max_dist, dx, correlation_length, param,is_3D=False, options=['gaussian']):
    r"""
    Generate a Gaussian random field :math:`X(\mathbf{r})` in 2D or 3D.

    The goal is to create a field :math:`X(\mathbf{r})` in which neighboring pixels/voxels are correlated,
    as defined by the specified correlation length and covariance options, such that

    .. math::

        \langle X(\mathbf{r}) X(\mathbf{r} + \mathbf{d}) \rangle = \rho(\mathbf{d}).

    This can be achieved by convolving a white noise field :math:`\omega(\mathbf{r}) \sim \mathcal{N}(0, 1)`
    with a filter :math:`g(\mathbf{r} - \mathbf{r}')`. In Fourier space, the convolution becomes a product and

    .. math::

        \hat{\rho}(\mathbf{q}) = \langle |\hat{X}(\mathbf{q})|^2 \rangle
        = |\hat{g}(\mathbf{q})|^2 \cdot \langle |\hat{\omega}(\mathbf{q})|^2 \rangle
        = |\hat{g}(\mathbf{q})|^2.

    Therefore, :math:`X(\mathbf{r})` can be obtained with

    .. math::

        X(\mathbf{r}) = \mathcal{F}^{-1} \left[ \sqrt{\hat{\rho}(\mathbf{q})} \cdot \hat{\omega}(\mathbf{q}) \right].

    The returned field is normalized to zero mean and unit variance:

    .. math::

        X(\mathbf{r}) \leftarrow \frac{X(\mathbf{r}) - \langle X(\mathbf{r}) \rangle}{\sqrt{\langle X(\mathbf{r})^2 \rangle - \langle X(\mathbf{r}) \rangle^2}}.

    Parameters
    ----------
    max_dist : list of float
        Size of the domain along each axis, ``[Lx, Ly]`` in 2D or ``[Lx, Ly, Lz]`` in 3D.

    dx : float
        Size of one pixel/voxel, in the same units as ``max_dist``.

    correlation_length : float
        Controls the spatial correlation of the field. Length parameter of the sinc correlation function.

    param : list of float
        Parameters defining the perturbations to the perfect sinc correlation.
        One value for each entry in ``options``, in the same order.

    is_3D : bool, default: False
        If ``True``, a 3D field is generated, otherwise a 2D field.

    options : list of str, optional
        Covariance functions for each entry in ``param``, which are multiplied with the sinc correlation.
        See :func:`~tostada.Statistics.rho_analytic` for the valid options. Default: ``['gaussian']``.

    Returns
    -------
    ~numpy.ndarray
        Continuous (not binarized) Gaussian random field of dtype ``float``, with shape
        ``(Nx, Ny)`` in 2D or ``(Nx, Ny, Nz)`` in 3D, where ``Ni`` is approximately ``Li / dx``.
    """
    x = np.arange(-max_dist[0]/2,max_dist[0]/2,dx)
    y = np.arange(-max_dist[1]/2,max_dist[1]/2,dx)
    
    if (is_3D==True):
        z = np.arange(-max_dist[2]/2,max_dist[2]/2,dx)
        dd = np.meshgrid(y,x,z)
    else:
        dd = np.meshgrid(y,x)
    dd = np.linalg.norm(dd,axis=0)
    print (dd.shape)
    rho = stats.rho_analytic(dd,correlation_length,option='sinc') #builds rho with a prescribed correlation length
    for opt in enumerate(options):
        rho = rho*stats.rho_analytic(dd,param[opt[0]],opt[1])

    #power_spectrum = np.abs(np.fft.fftn(stats.rho_analytic(dd,params)  ))
    power_spectrum = np.abs(np.fft.fftn(rho))
    # Generate random Gaussian noise in Fourier space
    random_field = ((np.random.normal(size=dd.shape,loc=0,scale=1 ))) #/np.size(power_spectrum)
    # Apply the power spectrum to introduce spatial correlations
    correlated_field = np.real((np.fft.ifftn( (random_field) * (power_spectrum))))
    correlated_field = (correlated_field - (np.mean(correlated_field)*(1)) )/np.std(correlated_field)
    return correlated_field
    