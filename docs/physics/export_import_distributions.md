# Export and import of distributions

```{contents} Table of Contents
:local:
:depth: 4
```

A distribution can be written to disk and read back whole, and external image or tabular data
can be brought in to be analysed with the same tools.

## Saving and loading a distribution

{py:class}`~tostada.PointDistribution.PointDistribution` and
{py:class}`~tostada.PhaseDistribution.PhaseDistribution` both carry `save` and `load`. The
object is pickled in full, so everything computed on it — positions or image, box, weights,
and any cached reciprocal- and real-space results — survives the round trip:

```python
points.save('rect_lattice')                               # writes rect_lattice.pkl
points = tost.PointDistribution.load('rect_lattice')      # no extension needed
```

`load` is a static method, so the class need not be instantiated first. The same pair works
for a phase distribution. See
{py:meth}`PointDistribution.save <tostada.PointDistribution.PointDistribution.save>` and
{py:meth}`PhaseDistribution.save <tostada.PhaseDistribution.PhaseDistribution.save>`.

```{note}
Because the entire state is pickled, a distribution with reciprocal- and real-space
quantities already computed can produce a large file — above 200 MB for a 3D dataset. Save
before running the heavy analysis if the file has to stay small.
```

{doc}`Saving Distributions </tutorials/basics/saving_distributions>` works through the round
trip in full.

## Reading external data

Measured images and tabulated data are read with
{py:func}`~tostada.util.Utility.read_file`, which picks a file out of a folder by keyword and
loads it according to its extension — `tiff`, `png`, `jpg`, `npy`, `npz`, `csv`, and `pkl`
files written by the `save` methods above:

```python
from tostada.util.Utility import read_file

image, name = read_file('data/', keyword='sample', N=0)
phase = tost.PhaseDistribution(image, resolution=0.01)
```

Matching files are sorted by the number in their name rather than alphabetically, so `N`
selects the Nth entry of a parametric sweep in the order the parameter runs. The function
returns the array and the name of the file it chose.

Once wrapped in a {py:class}`~tostada.PhaseDistribution.PhaseDistribution`, an experimental
micrograph is analysed with exactly the descriptors of {doc}`metrics` — no separate path for
measured data.
