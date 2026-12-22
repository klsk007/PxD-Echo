"""PxD-Echo (`pip install pxd-echo`): Universal Electroatomic Potentials (`PxD-Echo-0`)."""
import pxd_epc as _pxd_epc
from pxd_epc import *  # noqa: F401,F403

__version__ = _pxd_epc.__version__
DEFAULT_FOUNDATION_CHECKPOINT = "PxD-Echo-0"

PxDEchoConfig = _pxd_epc.PxDEPCConfig
PxDEchoModel = _pxd_epc.PxDEPCModel
PxDEchoCalculator = _pxd_epc.PxDEPCCalculator
PxDEchoUniModel = _pxd_epc.PxDUniResponseModel

__all__ = list(_pxd_epc.__all__) + [
    "DEFAULT_FOUNDATION_CHECKPOINT",
    "PxDEchoConfig",
    "PxDEchoModel",
    "PxDEchoCalculator",
    "PxDEchoUniModel",
]
