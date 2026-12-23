# TOolkit for Spatially TAilored Disordered Arrangement (TOSTADA)


```{include} ../README.md
:start-after: <!-- indroduction-start -->
:end-before: <!-- indroduction-end -->
```

## Key Features

```{include} ../README.md
:start-after: <!-- features-start -->
:end-before: <!-- features-end -->
```

## Examples

Explore [Tutorials](/tutorials/index) to get started with:

```{include} ../README.md
:start-after: <!-- examples-start -->
:end-before: <!-- examples-end -->
```

```{include} ../README.md
:start-after: <!-- introduction2-start -->
:end-before: <!-- introduction2-end -->
```

## Notation

Reciprocal-space quantities are written in **q** throughout this documentation: the structure factor $S(q)$ and the spectral density $\tilde{\chi}_V(q)$.
Some lower-level arguments inherited from earlier versions are named with `k` (`kmax`, `dkx`, `dky`, `dkz`, `k_vecs`) and refer to the same quantity. These will be renamed to `q` in future releases with the old names kept as deprecated aliases.


```{toctree}
:hidden:
:maxdepth: 5

Introduction <self>
installation/index
```

```{toctree}
:hidden:
:maxdepth: 5
:caption: Physics

physics/disordered_states
Metrics <physics/metrics>
Generation of distributions <physics/distribution_from_reciprocal>
Export/Import of distributions <physics/export_import_distributions>
```

```{toctree}
:hidden:
:maxdepth: 5
:caption: Tutorials

tutorials/index
```

```{toctree}
:hidden:
:maxdepth: 5
:caption: API

API Reference <API_reference/index>
```






