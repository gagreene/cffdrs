"""Historical import path for Lawson interpolation and its mutable tables."""
import sys

from .cffwis.python import diurnal_ffmc_lawson

sys.modules[__name__] = diurnal_ffmc_lawson
