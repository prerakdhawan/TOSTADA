# Changelog

## 0.12.0 - 2026-12-26

### Added
- Sphinx documentation in docs.
- CITATIONS and Zenodo DOI.
- setter for meep_medium in materials.
- Added readthedocs.yaml.
- Added documentation URL to project metadata.

### Changed
- README now has concept DOI.

### Fixed 
- batch_size keyword being ignored after the rename to batch_size_fac.

### Deleted
- Stale TODOs. Predates v0.11.0.
- Collective densities from PointDistribution and API. Redundant and unused.

## 0.11.0 - 2026-12-23

### Added
- Scheme and model inputs in phasefield_microstructure
- Module maturity status of the repository in README

### Changed
- Spectral density now normalized with resolution^ndim
- Default computation of hyperuniformity turned off
- Reworked lattice particle method elasticity: spring constants, affine periodic shifts, homogenization normalization and Reuss shear modulus.
- Documented that scheme='euler' integrates in pixel units: resolution does not enter its dynamics, so gamma, D and q0 are per-pixel, and the two schemes coincide only at q0 = 1.

### Fixed
- tau normalization in PhaseDistribution. Uses volume fraction and user-defined characteristic length.
- Corrected default factor in dmean_from_qpeak for triangular arrangements.
- Baseline and weight normalization G2(r) computed from S(q) in `pair_corr_Sq_jax` for weighted particle distributions. 
- Fixed color_system against silent fallbacks and crashes.
- Corrected white-point scaling and intensity normalization in color_systems.
- Target definition in reciprocal_space_optimization for stealthy distributions directly from Pointprocess.
- NaN blow-up in long semi-implicit phase-field runs. Re-symmetrised the Hermitian planes of the half-spectrum in each time step.
- Moved damage-loop, exclusion tracking to GPU and added peak force and strain energy history in LatticeParticleMethod. 

## 0.10.0 - 2026-12-16

### Added
- Demonstration notebook for phase distribution optimization module.
- RealSpaceCorrelations in PhaseDistribution. Identical to its PointDistribution counterpart.

### Changed
- optimize() in optimization_phase takes 4 args while rest go in _DEFAULTS. Generalized weights and targets.
- Stealthy and target S(q) patterns were unconstrained at lowest axis modes $q=2\pi/L$.
- Pointed project URLs and docs to GitHub.
- Replaced `np.bool` with `np.bool_` (numpy 1.24 - 1.26 compatibility)
- Capped adaptive MC step at half the box length.
- Scaled default morphology resolution with mean spacing.
- Plotting autocorrelation function uses RealSpaceCorrelation regardless of the distributions.

### Fixed

- Lloyd algorithm : uses centroids from exact Voronoi cells with periodic boundaries. Rasterised route mis-assigned cells to ~1/3 of points, leaked points out of the box and lost some. CVT fixed point now exact; 80x faster.
- Resolved Meep_geometry lazily in physics/__init__.
- Fixed (y,x) - (x,y) transpose in Voronoi contours.
- Periodic field morphology no longer returns zero objects when resolution != 1.

## 0.9.0 - 2026-12-07

### Added
- `MonteCarlo`: NVT Metropolis sampler in 2D/3D for an arbitrary isotropic pair potential, with optional external fields and per-axis periodicity. The forward counterpart to the reciprocal-space methods: the interaction is prescribed and the structure is the outcome at a finite temperature.
- `Pointprocess.metropolis`: one-call access, returning a `PointDistribution`.
- `inverse_power_potential`, `wca_potential`, `hertzian_potential`, `lennard_jones_potential`, `square_well_potential` and `tabulated_potential` in `Statistics`.
- Minkowski functional metrics in Morphology class for non-discrete 2D/3D spinodal/labyrinth-like morphologies. 

### Fixed
- Aspect ratios of plots with colorbars. Labels for ACF and Sq now printed without overlapping elements with other axes.

## 0.8.0 - 2026-12-05

### Added 
- hex_lattice support for 3D. 
- Boolean model for generating boolean (poisson) overlapping discs/spheres in 2D/3D.
- Chord length and lineal path functions for pore characterization.
- `Visualize` accepts several distributions for side-by-side comparison on aligned axes.
- `share_scale` on `plot_distribution` / `plot_reciprocal_space`: one colour normalisation across panels, so heatmaps are genuinely comparable.

### Changed
- interpore_distance in phaseprocess is now characteristic_length. Spans a wider definition for distributions.
- `Autocovariance` now returns $\chi(r) = S_2(r) - \phi^2$, consistent with `Spectraldensity`. The previous behaviour is available via `subtract_mean=False`. Correlation-length fits and any plotted ACF will shift by $\phi^2$.
- FFTs in PhaseDistribution now run through `scipy.fft` with multithreading `workers=-1`.

### Fixed 
- Pointprocess raised IndexError for list-valued BoxSize; box dimensions are now normalised and validated.
- get_morphological_parameters no longer uses numpy.bool.
- `plot_reciprocal_space` and `plot_real_space_correlation` raised `NameError` when given an explicit `ax`.

## 0.7.0 - 2026-12-03
- Added 3D visualization methods for points and phases in Visualize accesible via view3D.
- Added 3D support to Phaseobject_voronoi.
- Fixed poisson generation for 3D.
- Renamed Phaseobject_trivalent; Now Phaseobject_delaunay
- Phaseobject_CVT now a wrapper around Phaseobject_voronoi. 

## 0.6.5 - 2026-12-01
- Added: 'square', 'diamond', 'triangle' and 'pentagon' pore shapes in Phaseobject, plus support for a user-supplied footprint array.

## 0.6.5 - 2026-12-01
- Added percolation for 2D/3D phase distributions.

## 0.6.4 - 2026-11-30
- Added number variance for point distributions and volume fraction variance for phase distributions.

## 0.6.3 - 2026-11-29
- Fixed SphericalContactDistribution. Gave H(1)=0 always, broke on non-binary images, and crashed in 3D; now exact, ~200x faster, with edge correction.

## 0.6.2 - 2026-11-28
- Added: is_periodic in Pair_correlation, selecting minimum-image or box-fraction correction for finite-size effects.

## 0.6.1 - 2026-11-28
- Fixed Hyperuniformity evaluation: now fitted as S0 + A q^alpha (old H values not comparable); peak finding and FWHM width corrected.

## 0.6.0 - 2026-11-27
- Reworked the phase field solver: semi-implicit time stepping, custom correlation kernels (xpfc) and lengths in microns. Old notebooks need converted constants.

## 0.5.2 - 2026-11-22
- Building the K-grid only once during optimization initialization.

## 0.5.1 - 2026-11-15
- Modified expressions for structure factor, pair correlation and their subsequent metrics for complex weights

## 0.5.0 - 2026-11-15
- Added Phase Optimization module for 2D/3D reciprocal space optimizations.

## 0.4.1 - 2026-10-06
- Added translational order metric for point and phase distributions.

## 0.4.0 - 2026-09-26
- Updated pip installation for GPU vs CPU builds.

## 0.3.3 - 2026-02-13
- Added periodic simulations and homogenization options for mechanical module.

## 0.3.2 - 2026-01-10
- Added Phase field method for realising various morphologies arriving from phase field crystal, Cahn-Hilliard, Kuramoto-Sivashinsky equations and etc.

## 0.3.1 - 2025-12-04
- Added substrate properties as degree of freedom in random-sequential-adsorption process.

## 0.3.0 - 2025-10-04
- Added morphology class for shape characterization of objects/voids.

## 0.2.1 - 2025-10-01
- Fixed resolution-dependent errors of point-to-phase mappings.

## 0.2.0 - 2025-09-30
- Added fracture mechanics in mechanical simulation module.

## 0.1.0 - 2025-08-02
- Initial version