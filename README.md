<div align="center">
<img src="src/tostada/images/tostada_pic1.png" width="800">
</div>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578100.svg)](https://doi.org/10.5281/zenodo.25578100)
[![docs](https://img.shields.io/readthedocs/tostada)](https://tostada.readthedocs.io)

# TOolkit for Spatially TAilored Disordered Arrangements (TOSTADA)
<!-- indroduction-start -->
_TOolkit for Spatially TAilored Disordered Arrangements (TOSTADA)_ is a GPU-enabled python package for **creating**, **simulating** and **analyzing** spatially disordered distributions with prescribed correlations in 2D/3D.
The key idea behind `tostada` is to translate inverse-design and statistics tools specifically used in the context of disordered media to open-source physics-based solvers in an inter-operable manner.
This repository brings together multiple computational strategies to explore the physics and geometry of complex disordered systems. Whether it is simulating wave propagation through disordered media, characterizing porous microstructure statistics, or using optimization tools to generate materials with tailored correlation functions — this toolkit has you covered.

Full documentation: <https://tostada.readthedocs.io>
<!-- indroduction-end -->

## 🔧 Features

<!-- features-start -->
### 💻 Generation (Inverse Design)
Generate disordered phase or point distributions through four complementary routes:
  - **Prescribed statistics** — reciprocal-space optimization targeting a structure factor $S(q)$ or spectral density $\chi(q)$; Gaussian random fields
  - **Prescribed dynamics** — phase field method with customized potential functions
  - **Prescribed interaction** — NVT Metropolis Monte Carlo with user-defined pair potentials
  - **Prescribed geometry** — point processes, perturbed lattices, Lloyd relaxation and tessellations

### ⚛️ Physics simulation (solver coupling)

- **MEEP Plugins**: Export and simulate wave dynamics in disordered media using MIT's Finite-Difference Time-Domain (FDTD) Maxwell solver, _[MEEP](https://meep.readthedocs.io/)_ with direct plugins for particle-type distributions (for example, distribution of nanodisks) or phase-type distributions (for example, porous microstructures).
- **Lattice Particle Method**: GPU-enabled in-house solver to model mechanical response, homogenization and fracture mechanics in two-phase media for linear regime.
- **Phase field method**: GPU-enabled phase field method for creating different morphologies arriving from phase field crystal, Swift-Hohenberg, Cahn-Hilliard equation etc.

### 📊 Analysis
- **Spatial Statistics Tools**: 
  - Pair correlation functions
  - Structure factor $S(q)$ and spectral density $\chi(q)$
  - Morphological metrics: Minkowski functionals, Euler characteristic, interface measure
  - Percolation analysis
  - Hyperuniformity index
<!-- features-end -->
  
## Installation

### Standard installation
<!-- install-standard-start -->
Until the package is published on PyPI, install straight from GitHub
```bash
pip install "git+https://github.com/prerakdhawan/TOSTADA"
pip install "tostada[gpu] @ git+https://github.com/prerakdhawan/TOSTADA" # NVIDIA GPU (CUDA 12)
```
For a reproducible install pinned to the archived release, append `@v0.12.0` to the URL.

`device_info()` should report a `CudaDevice` on a GPU installation and a `CpuDevice` otherwise. 

That is all you need for inverse design, spatial statistics, phase-field dynamics and the lattice-particle mechanics solver on CPU/GPU.
<!-- install-standard-end -->

### Installation with MEEP (optical simulations)
<!-- install-meep-start -->
If you wish to use `tostada` for optical simulations of disordered media, tostada offers a plugin to MEEP. However, MEEP is a C++ package whose MPI build (for parallelized simulations) is currently distributed through **conda-forge, not PyPI**. If conda isn't already installed, use [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) for a light version. The full installation can then be done through:

```bash
git clone https://github.com/prerakdhawan/TOSTADA

cd TOSTADA

conda env create -f environment.yml        # CPU
# OR
conda env create -f environment_gpu.yml    # NVIDIA GPU

conda activate tost                     # or tostada-gpu
```
<!-- install-meep-end -->

## 📌 Examples

Explore example notebooks and scripts in the `examples/` folder to get started with:

<!-- examples-start -->

- Generating disordered hyperuniform media with different properties

- Computing and visualizing structure factors and pair correlations

- Export tostada geometries to MEEP for simulating wave scattering

- Extracting color information from the optical response of a disordered media

and many more...

<!-- examples-end -->

<!-- ipynb-usage-start -->

If you do not have [Jupyterlab](https://jupyter.org/) already in your environment and wish to run the examples notebooks, install the development version 
```bash
pip install "tostada[dev] @ git+https://github.com/prerakdhawan/TOSTADA" 
```
If you have already downloaded a CPU/GPU build, you can simply update using 
```bash
cd TOSTADA
pip install -e .[dev]
```

<!-- ipynb-usage-end -->

<!-- introduction2-start -->
## Module maturity
| Module | Status |
|---|---|
| `PointDistribution`, `PhaseDistribution`, `Statistics`, `Morphology`, `Pointprocess`, `Phaseprocess`,`GaussianRandomFunction`, `plot_util`, `monte_carlo`, `phase_field_dynamics` | stable |
| `Optimization_phase`, `Optimization`, `util.materials`, `physics.meep_geometry`, `util.Utility`| beta |
| `Lattice_Particle_Method_gpu` (2D only), `color_system`, `util.postprocess_meep_fields` | experimental |

## 🧭 Scope and roadmap

`tostada` is developed in two stages. The **generation and characterization** core — the four routes above together with the spatial-statistics and morphology tools — is the current stable scope. **Solver coupling and multiphysics interoperability** — MEEP export, mesh export to finite-element solvers, material models and structural colour — is under active development and will be documented separately.

## 📚 Citation and Acknowledgements

If you use this toolkit in your research, please cite the archived release:

> Dhawan, P., Mende, E., & Sprafke, A. (2026). *TOSTADA: TOolkit for Spatially
> TAilored Disordered Arrangements*. Zenodo. https://doi.org/10.5281/zenodo.25578100

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578100.svg)](https://doi.org/10.5281/zenodo.25578100)

An accompanying preprint and article is in preparation.

## ☕ Contributing

Pull requests, suggestions, and issue reports are welcome! Feel free to open an issue or contact us directly.

## 📬 Contact

Feel free to reach out to the maintainer:

Prerak Dhawan
prerak.dhawan@physik.uni-halle.de

<!-- introduction2-end -->