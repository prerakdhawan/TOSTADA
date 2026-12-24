# Metrics for evaluation of long-range and short-range features

```{contents} Table of Contents
:local:
:depth: 4
```

The descriptors of {doc}`disordered_states` — $S(\mathbf{q})$, $G_2(\mathbf{r})$ and
$X_V(\mathbf{q})$ — are fields. The metrics on this page reduce them, or the structure
itself, to numbers that can be compared between samples. Most are standard descriptors of
random heterogeneous media [[1]](#ref-1); the references below give the original definition
of each.

## Angular averaging

Most reciprocal-space metrics are defined on a one-dimensional curve, not on the full
$\mathbf{q}$-map. {py:func}`~tostada.Statistics.angular_average` produces it by binning the
map radially in $\lvert\mathbf{q}\rvert$ and averaging within each bin, which is meaningful
whenever the structure is statistically isotropic.

Two consequences are worth stating. The bins start at $\Delta q$, so the $q = 0$ term is
below the first bin and never enters the averaged curve. And the bin width is the
reciprocal-space resolution, so the smallest accessible $q$ is set by the box size: a small
box cannot resolve the long-wavelength regime that hyperuniformity is defined by.

The same function averages real-space quantities, which is how $G_2(\mathbf{r})$ becomes
$g_2(r)$.

The position $q_0$ of the first dominant peak fixes the characteristic length of the
structure. {py:func}`~tostada.Statistics.dmean_from_qpeak` converts it to a mean
centre-to-centre distance, with a lattice-dependent prefactor applied to $2\pi/q_0$.

## Long-range order

Three metrics ask the same question — how strongly are long-wavelength fluctuations
suppressed — from different directions.

### Hyperuniformity index and FWHM

{py:func}`~tostada.Statistics.fwhm_and_H` fits the small-$q$ part of the averaged curve to

$$
X(q) = S_0 + A\,q^{\alpha}
$$

and reports the dimensionless hyperuniformity index

$$
H = \frac{S_0}{X(q_\mathrm{peak})} ,
$$

the residual level at zero wavevector relative to the height of the first peak. Smaller $H$
means stronger suppression [[2]](#ref-2)[[3]](#ref-3). Since $X$ is a power spectrum it cannot be negative, so a fit
returning $S_0 \leq 0$ is reported as $H = 0$: the sample is hyperuniform beyond what the
measurement resolves.

The exponent $\alpha$ from the same fit classifies the system — $\alpha > 1$ is class I,
$\alpha = 1$ class II, $0 < \alpha < 1$ class III. Anti-hyperuniform samples ($\alpha < 0$)
are outside this model, since $q^{\alpha}$ becomes degenerate with $S_0$.

The FWHM of the first peak measures positional order: a narrower peak means longer-ranged
correlations. It carries units of $q$, so compare structures through the dimensionless ratio
$\mathrm{FWHM}/q_\mathrm{peak}$.

Both are wrapped by `Hyperuniformity_data` on
{py:meth}`PointDistribution <tostada.PointDistribution.PointDistribution.Hyperuniformity_data>`
and
{py:meth}`PhaseDistribution <tostada.PhaseDistribution.PhaseDistribution.Hyperuniformity_data>`.

### Number and volume-fraction variance

The real-space counterpart places a spherical window of radius $R$ at random and measures how
much its contents fluctuate.
{py:meth}`~tostada.PointDistribution.PointDistribution.number_variance` gives
$\sigma_N^2(R)$, the variance of the point count. In $d$ dimensions it grows as $R^{d}$ for a
Poisson pattern and only as $R^{d-1}$ when the structure is hyperuniform — the window
boundary, not its volume, sets the fluctuation [[2]](#ref-2).

{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.volume_fraction_variance` is the
two-phase analogue, $\sigma_V^2(R)$, decaying as $R^{-d}$ for a non-hyperuniform medium and
$R^{-(d+1)}$ for class I. It is evaluated at every window position by FFT convolution, so it
carries no sampling noise [[4]](#ref-4).

```{figure} figures/number_variance.png
:width: 50%
:align: center

$\sigma_N^2(R)$ for hyperuniform, non-hyperuniform and anti-hyperuniform point patterns. The
three regimes separate by their slope, not by their value at any single $R$.
```

### Translational order metric

{py:func}`~tostada.Statistics.tau` condenses the whole curve into one number. For points it
is the mean squared deviation of $g_2$ from the ideal gas, evaluated in reciprocal space by
Parseval's theorem:

$$
\tau = \frac{\Omega_d}{(2\pi D)^d} \int_{q_\mathrm{min}}^{q_\mathrm{max}}
\tilde{h}(q)^2\, q^{d-1}\, \mathrm{d}q ,
\qquad \tilde{h}(q) = \frac{S(q) - 1}{\rho} ,
$$

with $\rho = N/V$, $D = \rho^{-1/d}$ the mean inter-particle distance and $\Omega_d$ the
surface area of the unit sphere. It vanishes for an ideal gas and grows with any
translational order [[5]](#ref-5).

The same construction extends to weighted correlations. Mukherjee and Torquato
[[5]](#ref-5) define a bond-orientational analogue $\tau_O$ from a *weighted* total
correlation function $h_{\mathbf{f}}(\mathbf{r})$, built with local orientational weights.
In TOSTADA the weights carried by a
{py:class}`~tostada.PointDistribution.PointDistribution` enter $S(\mathbf{q})$ directly, so
applying `tau` to a weighted structure factor measures the translational order of the
weighted scatterer field rather than of the positions alone.

For a two-phase medium the same integral is taken over $X_V(q)$ without subtracting a
baseline, so $\tau$ does not vanish for a disordered structure and is only comparable between
samples at equal volume fraction, resolution, `pad` and `q_max`. See
{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.translational_order_metric`.

## Real-space two-phase descriptors

These act directly on the indicator field and capture connectivity, which two-point
statistics cannot: two media can share an identical $S_2(r)$ and differ entirely in whether a
phase percolates.

### Chord length

{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.chord_length` collects the lengths of
uninterrupted runs through one phase along lines parallel to each axis. The mean chord length
is tied to the specific surface $s$,

$$
\bar{\ell} = \frac{\pi \phi}{s} \;\;(2\mathrm{D}), \qquad
\bar{\ell} = \frac{4 \phi}{s} \;\;(3\mathrm{D}),
$$

which makes it an independent check on any surface-area estimate [[6]](#ref-6). Returning the axes
separately also exposes anisotropy that direction-averaged descriptors hide.

### Lineal path function

{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.lineal_path` gives $L(r)$, the
probability that a randomly placed segment of length $r$ lies entirely within one phase,
normalised to $L(0) = 1$. It is a direct measure of linear connectivity [[7]](#ref-7).

### Spherical contact distribution

{py:func}`~tostada.Statistics.SphericalContactDistribution` gives $H(r)$, the probability
that the shortest distance from a random point of the pore phase to the solid phase is at
most $r$. It rises monotonically from 0 to 1, and its derivative $\mathrm{d}H/\mathrm{d}r$ is
the pore-size density. Computed from a single Euclidean distance transform, so $H(r)$ is the
empirical CDF of the pore-to-solid distance [[8]](#ref-8).

```{figure} figures/spherical_contact.png
:width: 50%
:align: center

$H(r)$ for a random sequential adsorption packing of spheres, against the analytic result for
non-overlapping spheres of radius $R$.
```

### Percolation

{py:func}`~tostada.Statistics.percolation` labels the connected clusters of one phase and
reports how many there are, what fraction of the phase lies in the largest, and whether that
cluster spans the domain along each axis. Face connectivity is the default; corner
connectivity is available and generally raises the cluster count [[9]](#ref-9).

## Morphology

The metrics above describe the structure as a whole. These describe its constituent objects —
pores, grains, cells — individually.
{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.get_morphological_parameters` extracts
them as polygons by marching squares, returning vertices and centroids in physical units;
everything below is computed from those.

### Minkowski functionals

The integral-geometric measures of a two-phase medium: volume fraction, interface, and Euler
characteristic. {py:func}`~tostada.Statistics.interface_measure` returns the perimeter in 2D
or the area in 3D along the iso-contour, together with the integrated curvature in 2D.
{py:func}`~tostada.Statistics.euler_characteristic` counts connected components minus
holes [[10]](#ref-10).

{py:func}`~tostada.Statistics.euler_density` gives the Euler characteristic per unit area from
local $2\times2$ configurations. Unlike $\chi$ itself this is a property of the material
rather than of the window: a feature cut by the image border contributes no corner, so there
is no truncation bias.

### Minkowski structure metrics

For each polygon, the normalised metric

$$
\psi_s = \frac{1}{L}\sum_k l_k\, e^{i s \theta_k} , \qquad L = \sum_k l_k ,
$$

measures its $s$-fold symmetry, where $l_k$ is the length of edge $k$ and $\theta_k$ the angle
of its normal. Weighting by edge length rather than counting neighbours is what makes these
robust to the arbitrariness of "who is a neighbour". $\psi_6$ near 1 marks a hexagonal cell,
near 0 an irregular one. Returned complex, the phase additionally gives the cell's
orientation [[11]](#ref-11). The literature also writes these as $q'_l$, which is the label
`plot_structure_metric` uses. See {py:meth}`~tostada.Statistics.Morphology.structure_metrics`.

```{figure} figures/psi6_map.png
:width: 52%
:align: center

$\psi_6$ for each cell of a centroidal Voronoi tessellation. Local hexagonal order and the
regions that lack it are separated cell by cell, not averaged away.
```

### Grain boundaries

Because $\psi_s$ carries an orientation, neighbouring cells can be compared.
{py:meth}`~tostada.Statistics.Morphology.misorientation_angles` measures, for each point and
its $k$ nearest neighbours, the mean relative deviation of the neighbour angles from a target
angle $\vartheta$:

$$
m_i = \frac{1}{k}\sum_{j=1}^{k} \frac{\lvert \Delta_j - \vartheta \rvert}{\vartheta} ,
\qquad \Delta_j = \varphi_{j+1} - \varphi_j ,
$$

with $\varphi_j$ the polar angle of neighbour $j$ about point $i$. With $k = 6$ and
$\vartheta = \pi/3$, $m_i$ is near zero inside a hexagonal grain and rises at its boundaries.

## References

(ref-1)=
**[1]** S. Torquato, *Random Heterogeneous Materials: Microstructure and Macroscopic
Properties*, Springer (2002).

(ref-2)=
**[2]** S. Torquato and F. H. Stillinger, *Local density fluctuations, hyperuniformity, and
order metrics*, Phys. Rev. E **68**, 041113 (2003).
[doi:10.1103/PhysRevE.68.041113](https://doi.org/10.1103/PhysRevE.68.041113)

(ref-3)=
**[3]** S. Torquato, *Hyperuniform states of matter*, Phys. Rep. **745**, 1 (2018).
[doi:10.1016/j.physrep.2018.03.001](https://doi.org/10.1016/j.physrep.2018.03.001)

(ref-4)=
**[4]** C. E. Zachary and S. Torquato, *Hyperuniformity in point patterns and two-phase
random heterogeneous media*, J. Stat. Mech. **2009**, P12015 (2009).
[doi:10.1088/1742-5468/2009/12/P12015](https://doi.org/10.1088/1742-5468/2009/12/P12015)

(ref-5)=
**[5]** A. Mukherjee and S. Torquato, *Quantifying translational and bond-orientational
order metrics in hyperuniform and nonhyperuniform many-particle systems*,
Phys. Rev. E **114**, 044133 (2026).
[arXiv:2609.10359](https://arxiv.org/abs/2609.10359)

(ref-6)=
**[6]** S. Torquato and B. Lu, *Chord-length distribution function for two-phase random
media*, Phys. Rev. E **47**, 2950 (1993).
[doi:10.1103/PhysRevE.47.2950](https://doi.org/10.1103/PhysRevE.47.2950)

(ref-7)=
**[7]** B. Lu and S. Torquato, *Lineal-path function for random heterogeneous materials*,
Phys. Rev. A **45**, 922 (1992).
[doi:10.1103/PhysRevA.45.922](https://doi.org/10.1103/PhysRevA.45.922)

(ref-8)=
**[8]** S. Torquato, B. Lu and J. Rubinstein, *Nearest-neighbor distribution functions in
many-body systems*, Phys. Rev. A **41**, 2059 (1990).
[doi:10.1103/PhysRevA.41.2059](https://doi.org/10.1103/PhysRevA.41.2059)

(ref-9)=
**[9]** D. Stauffer and A. Aharony, *Introduction to Percolation Theory*, 2nd ed.,
Taylor & Francis (1992).

(ref-10)=
**[10]** K. Mecke and C. H. Arns, *Fluids in porous media: a morphometric approach*,
J. Phys.: Condens. Matter **17**, S503 (2005).
[doi:10.1088/0953-8984/17/9/014](https://doi.org/10.1088/0953-8984/17/9/014)

(ref-11)=
**[11]** W. Mickel, S. C. Kapfer, G. E. Schröder-Turk and K. Mecke, *Shortcomings of the
bond orientational order parameters for the analysis of disordered particulate matter*,
J. Chem. Phys. **138**, 044501 (2013).
[doi:10.1063/1.4774084](https://doi.org/10.1063/1.4774084)
