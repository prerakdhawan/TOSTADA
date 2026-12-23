# Generation of distributions

```{contents} Table of Contents
:local:
:depth: 4
```

TOSTADA reaches a structure along four routes, separated by what you prescribe:

| Route | You specify | The structure is |
|---|---|---|
| Dynamics | an equation of motion | the state it evolves into |
| Statistics | a target $S(\mathbf{q})$ or $X_V(\mathbf{q})$ | fitted to that target |
| Interaction | a pair potential and a temperature | sampled from equilibrium |
| Geometry | a construction rule | built directly |

Only the second prescribes the structure's statistics; the other three produce them as an
outcome. Which route to take is usually decided by what is known about the system being
modelled rather than by what the target looks like.

## Prescribed dynamics

A field $\psi(\mathbf{r})$ is released from a noisy initial state and evolved by a partial
differential equation until the microstructure it forms stops changing. The structure is
whatever the equation settles into.
{py:class}`~tostada.physics.phase_field_dynamics.PhaseField` integrates these semi-implicitly
on a spectral grid, which keeps the stiff linear part stable at large time steps.

The conserved Cahn–Hilliard dynamics separates a mixture into two phases by spinodal
decomposition [[1]](#ref-1); Swift–Hohenberg and the phase-field-crystal family instead
select a wavelength, producing stripes, hexagonal or cubic order. Available models are
`cahn_hilliard`, `swift_hohenberg`, `ks_damped` and the `pfc_*` variants. A term of your own
can be added to the chemical potential through `additional_mufunc` without touching the
solver — anisotropy under an applied field, for instance.

```{figure} figures/phasefield_models.jpg
:align: center
:width: 80%

Six morphologies, one solver. Conserved Cahn–Hilliard dynamics coarsens into a bicontinuous
pattern; the wavelength-selecting models settle into stripes, hexagonal, square and
decagonal order. Insets give the elapsed simulation time and the solid fraction — note how
far apart the times are, since each model coarsens on its own scale.
```

## Prescribed statistics

Here the reciprocal-space statistics are the input. A target is written down and the
configuration is moved until it matches — the collective-coordinate method
[[2]](#ref-2).

For points, {py:class}`~tostada.Optimization.Optimization` minimises the deviation of
$S(\mathbf{q})$ from the target over a masked region $\lvert\mathbf{q}\rvert < q_f$,

$$
\Phi = \frac{\sum_{\mathbf{q}} w(\mathbf{q})\,
\left[S(\mathbf{q}) - S_\mathrm{target}(\mathbf{q})\right]^{2}}{\sum_{\mathbf{q}} w(\mathbf{q})}
\; + \; \Phi_\mathrm{overlap} ,
$$

with an additional term penalising pair separations below $D_0$. With no target supplied the
default is $S(\mathbf{q}) = 0$ inside the mask, which is the *stealthy* condition: the
structure does not scatter at all below $q_f$.

{py:class}`~tostada.Optimization_phase.Optimization_phase` does the same for a continuous
field against $X_V(\mathbf{q})$, with extra penalties that drive the field towards two values
and hold the volume fraction, so the optimised result can be binarised into a two-phase
medium. Both are written in JAX and differentiated automatically, so the gradient comes from
the same code that evaluates the objective.

```{figure} figures/stealthy_optimization.png
:align: center
:width: 76%

Stealthy optimization in both representations. Points (**a**, **b**) and a continuous field
(**d**, **e**) start disordered and end with their reciprocal-space intensity suppressed by
orders of magnitude below $q_f$ (**c**, **f**, shaded).
```

## Prescribed interaction

Rather than a target, a pair potential $u(r)$ and a temperature $k_BT$ are specified, and
{py:class}`~tostada.monte_carlo.MonteCarlo` samples equilibrium configurations with the
Metropolis algorithm [[3]](#ref-3): a trial displacement is accepted with probability
$\min[1, e^{-\Delta E/k_BT}]$, so the chain converges to the Boltzmann distribution at fixed
$N$, $V$ and $T$. Potentials are supplied from
{py:mod}`~tostada.Statistics` — Yukawa, Lennard-Jones, WCA, Hertzian, inverse-power,
square-well — or tabulated from data.

This is the forward counterpart of the optimizer: the structure is an output, and the
question is which structures a given interaction can produce — the equilibrium statistical
mechanics route to a random medium [[5]](#ref-5).

```{figure} figures/mc_potentials.png
:align: center
:width: 88%

One box and one density, four interactions. A hard-core Yukawa, a purely repulsive WCA, a
long-ranged inverse-power (one-component plasma) and an attractive square well give
distinctly different arrangements, read off from $S(q)$ below each.
```

## Prescribed geometry

The remaining routes build a structure from a construction rule, with no energy and no
target. They are the cheapest to evaluate and span a wide range of order:

- {py:meth}`~tostada.pointprocess.Pointprocess.rect_lattice` and `hex_lattice` with a noise
  amplitude, for perturbed lattices
- {py:meth}`~tostada.pointprocess.Pointprocess.RandomSequentialAdsorption`, which adds
  non-overlapping particles one at a time until the box is saturated
- {py:meth}`~tostada.pointprocess.Pointprocess.hyperplane_intersection`, the pairwise
  intersections of random lines
- {py:meth}`~tostada.PointDistribution.PointDistribution.lloyd_relaxation`, which repeatedly
  moves each point to the centroid of its Voronoi cell [[4]](#ref-4)

The last two bracket the range. Hyperplane intersections are anti-hyperuniform — points pile
up along the lines, and $\sigma_N^2(R)$ grows as $R^3$ — while Lloyd relaxation drives a
Poisson set towards a centroidal Voronoi tessellation with strongly suppressed long-wavelength
fluctuations.

```{figure} figures/geometric_routes.png
:align: center
:width: 90%

The same number of points in a box: Poisson, after fifteen Lloyd iterations, and from a
hyperplane intersection process.
```

## References

(ref-1)=
**[1]** J. W. Cahn and J. E. Hilliard, *Free energy of a nonuniform system. I. Interfacial
free energy*, J. Chem. Phys. **28**, 258 (1958).
[doi:10.1063/1.1744102](https://doi.org/10.1063/1.1744102)

(ref-2)=
**[2]** O. U. Uche, F. H. Stillinger and S. Torquato, *Constraints on collective density
variables: Two dimensions*, Phys. Rev. E **70**, 046122 (2004).
[doi:10.1103/PhysRevE.70.046122](https://doi.org/10.1103/PhysRevE.70.046122)

(ref-3)=
**[3]** N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller,
*Equation of state calculations by fast computing machines*, J. Chem. Phys. **21**, 1087
(1953). [doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114)

(ref-4)=
**[4]** S. P. Lloyd, *Least squares quantization in PCM*, IEEE Trans. Inf. Theory **28**, 129
(1982). [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)

(ref-5)=
**[5]** S. Torquato, *Random Heterogeneous Materials: Microstructure and Macroscopic
Properties*, Springer (2002).
