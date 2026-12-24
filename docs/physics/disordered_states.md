# Disordered states

```{contents} Table of Contents
:local:
:depth: 4
```

TOSTADA represents a structure in one of two ways: as a set of **points**, or as a
**phase distribution** — a scalar field sampled on a grid. Each carries its own real- and
reciprocal-space descriptors, defined below. The {doc}`tutorials </tutorials/index>` show
them applied to concrete systems.

## Point Distribution

A {py:class}`~tostada.PointDistribution.PointDistribution` holds $N$ positions
$\mathbf{r}_1,\dots,\mathbf{r}_N$ in a periodic box, each optionally carrying a weight
$w_j$. Weights may be complex, which allows a point to act as a scatterer with both an
amplitude and a phase.

### Structure factor

The structure factor compares the intensity scattered by the whole arrangement to that of
$N$ independent scatterers, so it depends only on how the points are placed:

$$
S(\mathbf{q}) = \frac{1}{N}\left|\sum_{j=1}^{N} w_j\, e^{i\mathbf{q}\cdot\mathbf{r}_j}\right|^{2},
$$

with $w_j = 1$ for an unweighted distribution. In a periodic box of side $L$ only
$\mathbf{q} = 2\pi\mathbf{n}/L$ with integer $\mathbf{n}$ is allowed.

The origin is a special case. Every phase vanishes there, so
$S(\mathbf{0}) = \lvert\sum_j w_j\rvert^{2}/N$, equal to $N$ for an unweighted distribution.
This forward-scattering term counts the points rather than describing their arrangement. It is
kept in the returned array, so it appears as a bright spot at the centre of every computed
map and should be masked when plotting. The angular average discards it — its radial bins
start at $\Delta q$ — so the 1D curves, and every metric built on them, are unaffected.

Limiting cases:

- **Uncorrelated points** (Poisson): random phases, $S(\mathbf{q}) \approx 1$.
- **Crystal:** Bragg peaks at the reciprocal lattice vectors, $S \approx 0$ in between.
- **Hyperuniform:** long-wavelength density fluctuations are suppressed, $S(\mathbf{q}) \to 0$ as $|\mathbf{q}| \to 0$ [[2]](#ref-2).

For real weights $S(-\mathbf{q}) = S(\mathbf{q})$ and only half of reciprocal space is
computed. Complex weights break this symmetry, and the full
$\mathbf{q}$-space is evaluated.

Computed by {py:meth}`~tostada.PointDistribution.PointDistribution.Sk_jax_custom`, which is
differentiable and is the quantity targeted during optimization.

::::{grid} 2

:::{grid-item}
```{figure} figures/lattice_periodic.png
:align: center

Periodic: a square lattice generated with
{py:meth}`~tostada.pointprocess.Pointprocess.rect_lattice`.
```
:::

:::{grid-item}
```{figure} figures/points_ginibre.png
:align: center

Disordered: a Ginibre process from
{py:meth}`~tostada.pointprocess.Pointprocess.ginibre`, hyperuniform but without long-range order.
```
:::

::::

### Two-point correlation function

The real-space counterpart counts pairs separated by $\mathbf{r}$, normalized against the
ideal-gas expectation so that an uncorrelated set gives $G_2 = 1$ everywhere:

$$
G_2(\mathbf{r}) = \frac{1}{N\rho\,\lvert\langle w\rangle\rvert^{2}}
\left\langle \sum_{i \neq j} \operatorname{Re}\!\left(w_i^{*}w_j\right)\,
\delta\!\left(\mathbf{r} - (\mathbf{r}_j - \mathbf{r}_i)\right) \right\rangle ,
$$

where $\rho$ is the number density [[1]](#ref-1). For unweighted points the weight factors
reduce to unity.

{py:meth}`~tostada.PointDistribution.PointDistribution.Pair_correlation` evaluates this
directly from a histogram of pair difference vectors, and is therefore not differentiable.
{py:meth}`~tostada.PointDistribution.PointDistribution.pair_corr_Sq_jax` instead transforms
$S(\mathbf{q})$ and is differentiable, but returns $h(\mathbf{r}) = G_2(\mathbf{r}) - 1$.

## Phase Distribution

A {py:class}`~tostada.PhaseDistribution.PhaseDistribution` holds a field $I(\mathbf{r})$
sampled on a grid. For a two-phase medium $I$ is the indicator function of one phase,
with volume fraction $\phi = \langle I \rangle$.

### Spectral density

The spectral density plays the role of $S(\mathbf{q})$ for continuous media, measuring
fluctuations of the phase indicator rather than of discrete points:

$$
X_V(\mathbf{q}) = \frac{\left|\sum_{\mathbf{r}} u(\mathbf{r})\,
\left[I(\mathbf{r}) - \phi\right] e^{-i\mathbf{q}\cdot\mathbf{r}}\right|^{2}}
{\sum_{\mathbf{r}} u(\mathbf{r})^{2}} ,
$$

where $u(\mathbf{r})$ is an optional window function, applied when the structure is not
periodic. Its real-space counterpart is the autocovariance
$\chi(\mathbf{r}) = \langle [I(\mathbf{r}_0) - \phi][I(\mathbf{r}_0 + \mathbf{r}) - \phi]\rangle$,
of which $X_V$ is the Fourier transform [[1]](#ref-1). Hyperuniformity carries over to
two-phase media through $X_V$ in the same way [[3]](#ref-3).

See {py:meth}`~tostada.PhaseDistribution.PhaseDistribution.Spectraldensity` and
{py:meth}`~tostada.PhaseDistribution.PhaseDistribution.Autocovariance`.

::::{grid} 2

:::{grid-item}
```{figure} figures/phase_pfc_hex.png
:align: center

Locally ordered: a hexatic state from
{py:class}`~tostada.physics.phase_field_dynamics.PhaseField` with ``model='pfc_hex'``,
binarized. Grain boundaries and defects remain.
```
:::

:::{grid-item}
```{figure} figures/phase_pores.png
:align: center

Disordered: pores obtained by mapping a random-sequential-adsorption point set onto a grid
with {py:meth}`~tostada.PointDistribution.PointDistribution.Phaseobject`.
```
:::

::::

## Textures

A texture is the same container holding a *continuous* field $I(x,y)$ rather than a binary
one — a surface height, a refractive index profile. All descriptors above apply unchanged,
since none of them requires $I$ to be two-valued. Any process that leaves the field
unbinarized can produce one. Gaussian random fields from
{py:func}`~tostada.GaussianRandomFunction.generate_grf` are the usual starting point, but the
phase-field dynamics of
{py:meth}`~tostada.phaseprocess.Phaseprocess.phasefield_microstructure` and the mode expansion
of {py:meth}`~tostada.phaseprocess.Phaseprocess.mode_expansion_microstructure` serve equally
well: both take an arbitrary noise variable, so both reach ordered and disordered textures
alike.

```{figure} figures/texture_grf.png
:align: center
:width: 42%

A Gaussian random field with a prescribed correlation length.
```

## References

(ref-1)=
**[1]** S. Torquato, *Random Heterogeneous Materials: Microstructure and Macroscopic
Properties*, Springer (2002).

(ref-2)=
**[2]** S. Torquato and F. H. Stillinger, *Local density fluctuations, hyperuniformity, and
order metrics*, Phys. Rev. E **68**, 041113 (2003).
[doi:10.1103/PhysRevE.68.041113](https://doi.org/10.1103/PhysRevE.68.041113)

(ref-3)=
**[3]** C. E. Zachary and S. Torquato, *Hyperuniformity in point patterns and two-phase
random heterogeneous media*, J. Stat. Mech. **2009**, P12015 (2009).
[doi:10.1088/1742-5468/2009/12/P12015](https://doi.org/10.1088/1742-5468/2009/12/P12015)
