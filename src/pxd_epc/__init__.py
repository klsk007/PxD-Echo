"""PxD-Echo: Universal Electroatomic Potentials Closing the Electron-Lattice Loop.

Couples O(3)-equivariant valence electron multipoles and reciprocal-space electrostatic
screening back into conservative potential energy, forces, virial stress, and polar dielectric response.
"""

import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

__version__ = "1.0.0"

from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import NativeMultipoleDecoder, ScreenedFlowBridge
from .graph import (
    DifferentiableCrystalGraph,
    build_crystal_graph,
    minimum_image_displacement,
)
from .model import (
    EV_A3_TO_GPA,
    PxDEPCCalculator,
    PxDEPCConfig,
    PxDEPCModel,
    bundled_eden_readout_yaml,
)
from .screening import ScreenedHartreeLayer

__all__ = [
    "__version__",
    "EV_A3_TO_GPA",
    "bundled_eden_readout_yaml",
    "DifferentiableCrystalGraph",
    "build_crystal_graph",
    "minimum_image_displacement",
    "ScreenedHartreeLayer",
    "ScreenedFlowBridge",
    "NativeMultipoleDecoder",
    "EPCFunctionalHead",
    "FermiDOSHead",
    "PxDEPCConfig",
    "PxDEPCModel",
    "PxDEPCCalculator",
]

from . import dielectric
from .dielectric import *  # noqa: F403

__all__ += dielectric.__all__
