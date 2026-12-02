"""Canopy water must only use layers 1..ncan (Fortran: ``do ic = 1, ncan(p)``).

``create_mlcanopy`` fills every real array with ``spval`` (1e36), and the model only sets
``dpai_profile`` for layers 1..ncan. ``MLCanopyWaterMod`` used ``dpai > 0`` over all
``nlevmlcan`` layers as the "active layer" mask, so the spval layers above ncan were counted as
leaf layers: they took a share of the intercepted rain, dripped ~1e33 kg m-2 s-1 each, and
``CanopyEvaporation`` multiplied spval three times (h2ocan ~1e109). When it rains,
``qflx_tflrain_canopy`` became ~1.6e35 mm/s (seen at CHATS7, 1-2 May 2007, first rain step).

These tests build a small canopy directly (no tower or CLM files needed): ncan = 6, leaves in
layers 1..4, layers 5..6 above the canopy (dpai = 0), layers 7..nlevmlcan left at spval as
in the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multilayer_canopy.MLCanopyFluxesType import create_mlcanopy  # noqa: E402
from multilayer_canopy.MLCanopyWaterMod import (  # noqa: E402
    CanopyEvaporation,
    CanopyInterception,
    CanopyWettedFraction,
)
from multilayer_canopy.MLclm_varcon import dewmx, interception_fraction  # noqa: E402
from multilayer_canopy.MLclm_varctl import dtime_ml  # noqa: E402

P = 1
NCAN = 6
DPAI = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0])  # layers 1..6
RAIN = 1.0e-3  # kg m-2 s-1 (3.6 mm/h)


def _canopy(rain=RAIN):
    m = create_mlcanopy(1, 1)
    sl = slice(1, NCAN + 1)
    lai = DPAI.sum() * 0.8
    m = m._replace(
        ncan_canopy=m.ncan_canopy.at[P].set(NCAN),
        dpai_profile=m.dpai_profile.at[P, sl].set(DPAI),
        dlai_profile=m.dlai_profile.at[P, sl].set(0.8 * DPAI),
        h2ocan_profile=m.h2ocan_profile.at[P, sl].set(0.0),
        h2ocan_bef_profile=m.h2ocan_bef_profile.at[P, sl].set(0.0),
        fwet_profile=m.fwet_profile.at[P, sl].set(0.0),
        fdry_profile=m.fdry_profile.at[P, sl].set(0.0),
        fracsun_profile=m.fracsun_profile.at[P, sl].set(0.5),
        evleaf_leaf=m.evleaf_leaf.at[P, sl, :].set(1.0e-4),
        trleaf_leaf=m.trleaf_leaf.at[P, sl, :].set(1.0e-3),
        qflx_rain_forcing=m.qflx_rain_forcing.at[P].set(rain),
        qflx_snow_forcing=m.qflx_snow_forcing.at[P].set(0.0),
        lai_canopy=m.lai_canopy.at[P].set(lai),
        sai_canopy=m.sai_canopy.at[P].set(DPAI.sum() - lai),
    )
    return m


def test_throughfall_is_finite_and_conserves_rain():
    m = CanopyInterception(1, (P,), _canopy())
    tfl = float(m.qflx_tflrain_canopy[P])
    assert np.isfinite(tfl)
    assert 0.0 <= tfl <= RAIN
    stored = float(jnp.sum(m.h2ocan_profile[P, 1 : NCAN + 1]))  # started at 0
    np.testing.assert_allclose(tfl + stored / dtime_ml, RAIN, rtol=1e-12)


def test_interception_goes_to_leaf_layers_only():
    m = CanopyInterception(1, (P,), _canopy())
    fpi = interception_fraction * np.tanh(DPAI.sum())
    per_layer = RAIN * fpi * dtime_ml / 4  # 4 layers have leaves
    expect = np.minimum(per_layer, dewmx * DPAI[:4])
    np.testing.assert_allclose(np.asarray(m.h2ocan_profile[P, 1:5]), expect, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(m.h2ocan_profile[P, 5 : NCAN + 1]), 0.0)


def test_evaporation_and_wetted_fraction_stay_finite():
    m = CanopyInterception(1, (P,), _canopy())
    m = CanopyEvaporation(1, (P,), m)
    m = CanopyWettedFraction(1, (P,), m)
    h = np.asarray(m.h2ocan_profile[P, 1 : NCAN + 1])
    assert np.all(np.isfinite(h)) and np.abs(h).max() < 1.0
    f = np.asarray(m.fwet_profile[P, 1 : NCAN + 1])
    assert np.all((f >= 0.0) & (f <= 1.0))


def test_no_rain_gives_no_throughfall():
    m = CanopyInterception(1, (P,), _canopy(rain=0.0))
    assert float(m.qflx_tflrain_canopy[P]) == 0.0
