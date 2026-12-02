"""All real model state and constants must be float64 (Fortran ``real(r8)``).

Before this fix ``CanopyStateType`` (elai, esai, htop, frac_veg_nosno), ``SurfaceAlbedoType``
(coszen, albd, albi, albgrd, albgri) and ``clm_varcon.get_jax_constants`` used float32. The LAI
read from the CLM history file every step was rounded to float32 (~6e-8 relative), and each
write raised ``FutureWarning: scatter inputs have incompatible types: cannot safely cast value
from dtype=float64 to dtype=float32`` (seen in every CHATS7 run). Rounding LAI also limits
finite-difference checks of d(flux)/d(LAI) at small steps.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from clm_src_biogeophys import CanopyStateType, SurfaceAlbedoType  # noqa: E402
from clm_src_main import clm_varcon  # noqa: E402

LAI = 1.2345678901234567  # not representable in float32


def test_jax_constants_are_float64_and_exact():
    for name in ("rpi", "tfrz", "sb", "grav", "vkc", "denh2o", "hvap", "cpliq", "spval"):
        c = clm_varcon.get_constant(name, as_jax=True)
        assert c.dtype == jnp.float64, name
        assert float(c) == clm_varcon.get_constant(name), name
    assert clm_varcon.get_constant("ispval", as_jax=True).dtype == jnp.int32


@pytest.mark.parametrize(
    "make",
    [lambda: CanopyStateType.init_allocate(0, 2), lambda: CanopyStateType.create_canopy_state(3)],
)
def test_canopy_state_keeps_lai_exactly(make):
    cs = make()
    for f in cs._fields:
        assert getattr(cs, f).dtype == jnp.float64, f
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no float64 -> float32 scatter warning
        elai = cs.elai_patch.at[1].set(LAI)
    assert float(elai[1]) == LAI


@pytest.mark.parametrize(
    "make",
    [
        lambda: SurfaceAlbedoType.init_surface_albedo_state(2, 2),
        lambda: SurfaceAlbedoType.init_allocate(SimpleNamespace(begp=0, endp=1, begc=0, endc=1)),
    ],
)
def test_surface_albedo_is_float64(make):
    sa = make()
    for f in sa._fields:
        assert getattr(sa, f).dtype == jnp.float64, f
