# API Reference

This page is an overview of the relevant classes and functions of TOSTADA. For an easier introduction have a look at {doc}`Getting Started </tutorials/basics/getting_started>`.

Tostada currently defines systems into two categories:

1. [Point distributions](#point-distribution): Systems categorized by spatial distribution of points in space.
2. [Phase distributions](#phase-distribution): Systems categorized by spatial distribution of phases (local regions/volumes) in space.

The core classes for generating distributions are:
1. [Pointprocess](#pointprocess): Generating a point distribution through perturbations of lattices or through Monte-Carlo type probabilistic processes.
2. [Phaseprocess](#phaseprocess): Generating a phase distribution either through gaussian random fields, time-dependent PDEs or by simply mapping of point distributions to phase distribution.

The core classes for studying these distributions are:
1. [Point distributions](#point-distribution): Methods to study statistical properties of point distributions in real-space (point correlations) or reciprocal-space (structure factor).
2. [Phase distributions](#phase-distribution): Methods to study statistical properties of phase distributions in real-space (auto-correlations) or reciprocal-space (spectral density).

```{contents} Table of Contents
:local:
:depth: 4
```

## Generating distributions

### Pointprocess

```{eval-rst}
.. currentmodule:: tostada.pointprocess

.. autoclass:: Pointprocess
```

#### Generate point distributions

```{eval-rst}
    .. currentmodule:: tostada.pointprocess

    .. automethod:: Pointprocess.rect_lattice

    .. automethod:: Pointprocess.hex_lattice

    .. automethod:: Pointprocess.poisson

    .. automethod:: Pointprocess.hyperplane_intersection

    .. automethod:: Pointprocess.fourier_dual_ocp

    .. automethod:: Pointprocess.ginibre

    .. automethod:: Pointprocess.anti_hyperuniform

    .. automethod:: Pointprocess.hermite_gaussian

    .. automethod:: Pointprocess.reciprocal_space_optimization

    .. automethod:: Pointprocess.RandomSequentialAdsorption

    .. automethod:: Pointprocess.metropolis
``` 


### Phaseprocess

```{eval-rst}
.. currentmodule:: tostada.phaseprocess

.. autoclass:: Phaseprocess
```

#### Generate phase distributions

```{eval-rst}
    .. currentmodule:: tostada.phaseprocess

    .. automethod:: Phaseprocess.poisson

    .. automethod:: Phaseprocess.GRF_microstructure

    .. automethod:: Phaseprocess.microstructure_from_pointdistribution

    .. automethod:: Phaseprocess.phasefield_microstructure

    .. automethod:: Phaseprocess.bandpass_microstructure

    .. automethod:: Phaseprocess.mode_expansion_microstructure

    .. automethod:: Phaseprocess.boolean_discs

    .. automethod:: Phaseprocess.boolean_spheres
``` 

### Gaussian random fields

```{eval-rst}
.. currentmodule:: tostada.GaussianRandomFunction

.. autofunction:: generate_grf
```

### Monte Carlo

```{eval-rst}
.. currentmodule:: tostada.monte_carlo

.. autoclass:: MonteCarlo
```

```{eval-rst}
    .. currentmodule:: tostada.monte_carlo

    .. automethod:: MonteCarlo.run

    .. automethod:: MonteCarlo.sweep

    .. automethod:: MonteCarlo.total_energy

    .. automethod:: MonteCarlo.energy_drift

    .. automethod:: MonteCarlo.to_distribution

    .. autofunction:: minimum_image

    .. autofunction:: wrap_coordinates
```

## Analysing distributions

### Point Distribution

```{eval-rst}
.. currentmodule:: tostada.PointDistribution

.. autoclass:: PointDistribution
```

#### Statistics and analysis

```{eval-rst}
    .. currentmodule:: tostada.PointDistribution

    .. automethod:: PointDistribution.Pair_correlation
    .. automethod:: PointDistribution.number_variance
    .. automethod:: PointDistribution.RealSpaceCorrelations
    .. automethod:: PointDistribution.pair_corr_Sq_jax
    .. automethod:: PointDistribution.Hyperuniformity_data
    .. automethod:: PointDistribution.hyperuniformity_chi
    .. automethod:: PointDistribution.Q_from_chi
    .. automethod:: PointDistribution.Dmean_from_q
    .. automethod:: PointDistribution.translational_order_metric
    .. automethod:: PointDistribution.compute_morphology
    .. automethod:: PointDistribution.get_morphological_parameters
    .. automethod:: PointDistribution.filter_polygons
    .. automethod:: PointDistribution.getMk_theory
```

#### Computation

```{eval-rst}
    .. currentmodule:: tostada.PointDistribution

    .. automethod:: PointDistribution.ReciprocalSpace
    .. automethod:: PointDistribution.Sk_jax_custom
    .. automethod:: PointDistribution.nk_jax_custom
    .. automethod:: PointDistribution.SpectralDensity
    .. automethod:: PointDistribution.Hermitiansymmetry
    .. automethod:: PointDistribution.compute_principal_ACF
```

#### Creating PhaseDistribution from PointDistribution

```{eval-rst}
    .. currentmodule:: tostada.PointDistribution

    .. automethod:: PointDistribution.Phaseobject
    .. automethod:: PointDistribution.Phaseobject_voronoi
    .. automethod:: PointDistribution.Phaseobject_delaunay
    .. automethod:: PointDistribution.Phaseobject_CVT
``` 

#### Edit and review point distributions

```{eval-rst}
    .. currentmodule:: tostada.PointDistribution
    
    .. automethod:: PointDistribution.zoom
    .. automethod:: PointDistribution.tessellate
    .. automethod:: PointDistribution.tesselate_BoxSize
    .. automethod:: PointDistribution.lloyd_relaxation
    .. automethod:: PointDistribution.relax_points
    .. automethod:: PointDistribution.overlap
    .. automethod:: PointDistribution.build_tree
    .. automethod:: PointDistribution.save
    .. automethod:: PointDistribution.load
```

### Phase distribution

```{eval-rst}
.. currentmodule:: tostada.PhaseDistribution

.. autoclass:: PhaseDistribution
```

#### Statistics and analysis

```{eval-rst}
    .. currentmodule:: tostada.PhaseDistribution

    .. automethod:: PhaseDistribution.Hyperuniformity_data

    .. automethod:: PhaseDistribution.Dmean_from_q

    .. automethod:: PhaseDistribution.translational_order_metric

    .. automethod:: PhaseDistribution.compute_morphology

    .. automethod:: PhaseDistribution.get_morphological_parameters

    .. automethod:: PhaseDistribution.get_morphological_parameters_continuous

    .. automethod:: PhaseDistribution.SphericalContactDistribution

    .. automethod:: PhaseDistribution.chord_length

    .. automethod:: PhaseDistribution.lineal_path

    .. automethod:: PhaseDistribution.Percolation

    .. automethod:: PhaseDistribution.volume_fraction_variance
```

#### Computation

```{eval-rst}
    .. currentmodule:: tostada.PhaseDistribution

    .. automethod:: PhaseDistribution.ReciprocalSpace

    .. automethod:: PhaseDistribution.Spectraldensity

    .. automethod:: PhaseDistribution.Autocovariance

    .. automethod:: PhaseDistribution.compute_principal_ACF
```

#### Edit and review phase distributions

```{eval-rst}
    .. currentmodule:: tostada.PhaseDistribution

    .. automethod:: PhaseDistribution.zoom

    .. automethod:: PhaseDistribution.tessellate

    .. automethod:: PhaseDistribution.invert_phases

    .. automethod:: PhaseDistribution.remove_plane

    .. automethod:: PhaseDistribution.load

    .. automethod:: PhaseDistribution.save
```

### Statistics

```{eval-rst}
    .. py:module:: tostada.Statistics
```

Standalone functions for correlation functions, hyperuniformity, analytical models and potentials.

#### Correlation and spectral functions

```{eval-rst}
    .. currentmodule:: tostada.Statistics

    .. autofunction:: angular_average

    .. autofunction:: fwhm_and_H

    .. autofunction:: tau

    .. autofunction:: dmean_from_qpeak

    .. autofunction:: SphericalContactDistribution

    .. autofunction:: percolation
```

#### Integral-geometric measures

```{eval-rst}
    .. currentmodule:: tostada.Statistics

    .. autofunction:: interface_measure

    .. autofunction:: euler_characteristic

    .. autofunction:: euler_density
```

#### Analytical models and potentials

```{eval-rst}
    .. currentmodule:: tostada.Statistics

    .. autofunction:: rho_analytic

    .. autofunction:: Sq_analytic

    .. autofunction:: RSA_distribution_function

    .. autofunction:: MaternIII_distribution_function

    .. autofunction:: yukawa_potential_hard

    .. autofunction:: harmonic_potential

    .. autofunction:: inverse_power_potential

    .. autofunction:: wca_potential

    .. autofunction:: hertzian_potential

    .. autofunction:: lennard_jones_potential

    .. autofunction:: square_well_potential

    .. autofunction:: tabulated_potential
```

### Morphology analysis

```{eval-rst}
.. currentmodule:: tostada.Statistics

.. autoclass:: Morphology
```

```{eval-rst}
    .. currentmodule:: tostada.Statistics

    .. automethod:: Morphology.polygon_normals_and_lengths

    .. automethod:: Morphology.structure_metrics

    .. automethod:: Morphology.misorientation_angles

    .. automethod:: Morphology.get_local_properties

    .. automethod:: Morphology.get_morphology_stats

    .. automethod:: Morphology.draw_polygon
```

## Optimization

```{eval-rst}
.. currentmodule:: tostada.Optimization

.. autoclass:: Optimization
```

```{eval-rst}
    .. currentmodule:: tostada.Optimization

    .. automethod:: Optimization.optimize

    .. automethod:: Optimization.Objective

    .. automethod:: Optimization.objective_with_custom_grad

    .. automethod:: Optimization.custom_grad

    .. automethod:: Optimization.pair_correlation_objective

    .. automethod:: Optimization.grad_pair_correlation_objective

    .. automethod:: Optimization.finite_diff_grad

    .. automethod:: Optimization.interpolate_Target1D

    .. automethod:: Optimization.dweights_gterm

    .. automethod:: Optimization.overlap_and_grad

    .. automethod:: Optimization.build_roi

    .. automethod:: Optimization.build_vtable

    .. automethod:: Optimization.objective_and_grad
```

### Optimization_phase

```{eval-rst}
.. currentmodule:: tostada.Optimization_phase

.. autoclass:: Optimization_phase
```

```{eval-rst}
    .. currentmodule:: tostada.Optimization_phase

    .. automethod:: Optimization_phase.optimize

    .. automethod:: Optimization_phase.tanh_binarize

    .. automethod:: Optimization_phase.w_stealthy

    .. automethod:: Optimization_phase.w_band

    .. automethod:: Optimization_phase.w_soft
```

## Physics solvers

### PhaseField

```{eval-rst}
.. currentmodule:: tostada.physics.phase_field_dynamics

.. autoclass:: PhaseField
```

#### Chemical potentials

```{eval-rst}
    .. currentmodule:: tostada.physics.phase_field_dynamics

    .. automethod:: PhaseField.mu_Cahn_Hilliard

    .. automethod:: PhaseField.mu_Swift_Hohenberg

    .. automethod:: PhaseField.mu_PFC_square

    .. automethod:: PhaseField.mu_PFC_square_spectral

    .. automethod:: PhaseField.mu_PFC_fcc

    .. automethod:: PhaseField.KS_damped_spectral

    .. automethod:: PhaseField.chemical_potential

    .. automethod:: PhaseField.PFC_eqn

    .. automethod:: PhaseField.kernel_multimode

    .. automethod:: PhaseField.correlation
```

#### Solving and visualizing

```{eval-rst}
    .. currentmodule:: tostada.physics.phase_field_dynamics

    .. automethod:: PhaseField.initialize_lattice

    .. automethod:: PhaseField.initialize_lattice_2

    .. automethod:: PhaseField.forward_euler

    .. automethod:: PhaseField.semi_implicit_step

    .. automethod:: PhaseField.solve

    .. automethod:: PhaseField.plot_evolution

    .. automethod:: PhaseField.plot_lattice

    .. automethod:: PhaseField.animate
```

### LatticeParticleMethod

```{eval-rst}
.. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

.. autoclass:: LatticeParticleMethod
```

#### Loading, saving and geometry

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: LatticeParticleMethod.prepare_geometry

    .. automethod:: LatticeParticleMethod.get_strain_parameters

    .. automethod:: LatticeParticleMethod.save

    .. automethod:: LatticeParticleMethod.load

    .. automethod:: LatticeParticleMethod.periodize_boundaries

    .. automethod:: LatticeParticleMethod.boundary_condition
```

#### Running simulations

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: LatticeParticleMethod.run_sim

    .. automethod:: LatticeParticleMethod.run_sim_damage

    .. automethod:: LatticeParticleMethod.Homogenize
```

#### Displacements, strains and stresses

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: LatticeParticleMethod.get_dists_exc

    .. automethod:: LatticeParticleMethod.compute_local_properties

    .. automethod:: LatticeParticleMethod.compute_local_properties_damage

    .. automethod:: LatticeParticleMethod.get_displacements

    .. automethod:: LatticeParticleMethod.total_displacements

    .. automethod:: LatticeParticleMethod.get_strains

    .. automethod:: LatticeParticleMethod.get_strains_old

    .. automethod:: LatticeParticleMethod.get_stresses

    .. automethod:: LatticeParticleMethod.reshape_fields

    .. automethod:: LatticeParticleMethod.surf_integration

    .. automethod:: LatticeParticleMethod.EnergyDensity

    .. automethod:: LatticeParticleMethod.strain_energy

    .. automethod:: LatticeParticleMethod.Global_Energies
```

#### Constitutive models and damage

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: LatticeParticleMethod.stress_from_constitutive_relations

    .. automethod:: LatticeParticleMethod.stress_truncated_rankine

    .. automethod:: LatticeParticleMethod.stress_drucker_prager

    .. automethod:: LatticeParticleMethod.stress_ottosen

    .. automethod:: LatticeParticleMethod.damage_evolution

    .. automethod:: LatticeParticleMethod.animate_fields
```

#### homogenization_results

```{eval-rst}
.. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

.. autoclass:: homogenization_results
```

#### Loading and saving results

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: homogenization_results.save

    .. automethod:: homogenization_results.load
```

#### Elastic properties

```{eval-rst}
    .. currentmodule:: tostada.physics.Lattice_Particle_Method_gpu

    .. automethod:: homogenization_results.build_compliance_matrix2D

    .. automethod:: homogenization_results.voigt_reuss_parameters

    .. automethod:: homogenization_results.get_angular_properties

    .. automethod:: homogenization_results.directional_properties
```

## Optics

### MEEP media

```{eval-rst}
.. currentmodule:: tostada.util.materials

.. autoclass:: Material
```

```{eval-rst}
    .. currentmodule:: tostada.util.materials

    .. automethod:: Material.Meep_medium

    .. automethod:: Material.meep_dispersion

    .. automethod:: Material.create_dispersion
```

### Meep Geometry

```{eval-rst}
.. currentmodule:: tostada.physics.meep_geometry

.. autoclass:: Meep_geometry
```

```{eval-rst}
    .. currentmodule:: tostada.physics.meep_geometry

    .. automethod:: Meep_geometry.create_meep_geometry

    .. automethod:: Meep_geometry.meep_geom_from_pointdist

    .. automethod:: Meep_geometry.meep_geom_from_phasedist
```

### Postprocessing MEEP fields

```{eval-rst}
.. currentmodule:: tostada.util.postprocess_meep_fields

.. autoclass:: Postprocess_fields
```


```{eval-rst}
    .. currentmodule:: tostada.util.postprocess_meep_fields

    .. automethod:: Postprocess_fields.create_kparallel

    .. automethod:: Postprocess_fields.get_angles

    .. automethod:: Postprocess_fields.helicity_basis_vectors

    .. automethod:: Postprocess_fields.theta_mask

    .. automethod:: Postprocess_fields.Helicitytransform

    .. automethod:: Postprocess_fields.backscattered_efficiencies

    .. automethod:: Postprocess_fields.transmitted_efficiencies
```

### Saving MEEP fields

```{eval-rst}
.. currentmodule:: tostada.util.postprocess_meep_fields

.. autoclass:: Save_meepfields
```

```{eval-rst}
    .. currentmodule:: tostada.util.postprocess_meep_fields

    .. automethod:: Save_meepfields.create_dataset

    .. automethod:: Save_meepfields.save_fluxes
```

## Visualization and utilities

### Visualize

```{eval-rst}
.. currentmodule:: tostada.plot_util

.. autoclass:: Visualize
```

#### Plotting

```{eval-rst}
    .. currentmodule:: tostada.plot_util

    .. automethod:: Visualize.plot_distribution

    .. automethod:: Visualize.plot_reciprocal_space

    .. automethod:: Visualize.plot_real_space_correlation

    .. automethod:: Visualize.plot_principal_ACF

    .. automethod:: Visualize.plot_colors

    .. automethod:: Visualize.plot_polar

    .. automethod:: Visualize.plot_detected_polygons

    .. automethod:: Visualize.plot_structure_metric

    .. automethod:: Visualize.plot_fields
```

### ColourSystem

```{eval-rst}
.. currentmodule:: tostada.color_system

.. autoclass:: ColourSystem
```

#### Colour conversion

```{eval-rst}
    .. currentmodule:: tostada.color_system

    .. autofunction:: xyz_from_xy

    .. automethod:: ColourSystem.gamma_correct

    .. automethod:: ColourSystem.colorize_spectra

    .. automethod:: ColourSystem.xyz_to_rgb

    .. automethod:: ColourSystem.xyz_to_rgb_with_luminance

    .. automethod:: ColourSystem.rgb_to_hex

    .. automethod:: ColourSystem.spec_to_xyz

    .. automethod:: ColourSystem.spectrum_to_XYZ

    .. automethod:: ColourSystem.XYZ_to_xyz

    .. automethod:: ColourSystem.spec_to_rgb

    .. automethod:: ColourSystem.XYZ_to_RGB
```

### Spectrum

```{eval-rst}
    .. currentmodule:: tostada.util.Utility

    .. autoclass:: Spectrum
```

#### Angular spectra

```{eval-rst}
    .. currentmodule:: tostada.util.Utility

    .. automethod:: Spectrum.interpolate_kspace

    .. automethod:: Spectrum.Angular_spectrum
```

### File input and output

```{eval-rst}
    .. currentmodule:: tostada.util.Utility

    .. autofunction:: read_file

    .. autofunction:: save_distribution

    .. autofunction:: load_distribution
```

### Device information

```{eval-rst}
    .. currentmodule:: tostada

    .. autofunction:: device_info
```

