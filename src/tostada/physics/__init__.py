from .Lattice_Particle_Method_gpu import LatticeParticleMethod
from .phase_field_dynamics import PhaseField
__all__ = [
    "LatticeParticleMethod",
    "Meep_geometry", "PhaseField"
]
def __getattr__(name):
    if name == "Meep_geometry": 
        from . import meep_geometry as Meep_geometry
        return Meep_geometry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")