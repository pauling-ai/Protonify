"""Unit tests for the charge bounds of the enumerated ensemble.

`get_ensemble` used to walk up and down the charge ladder for as long as the
template matched any site, so a polyfunctional molecule came back with states
such as +6, which do not exist in water and which the model never saw in
training. Upstream's enumerator bounds the total charge (`ensemble -u 2 -l -2`)
and so do we now, inclusive.

These tests run the enumeration only: no checkpoint, no torch, no network.
`pka_utils` imports `FreeEnergyPredictor` at module load, hence the stub.
"""

import sys
import types
from importlib.resources import files

import pytest

if "protonify.FreeEnergyPredictor" not in sys.modules:
    stub = types.ModuleType("protonify.FreeEnergyPredictor")
    stub.FreeEnergyPredictor = object
    sys.modules["protonify.FreeEnergyPredictor"] = stub

from protonify.pka_utils import (  # noqa: E402 - must follow the stub
    DEFAULT_LOWER_CHARGE,
    DEFAULT_UPPER_CHARGE,
    get_ensemble,
    read_template,
)

# Ethylenediamine: two basic amines, so the walk upwards keeps going; and a
# carboxylic acid pair for the walk downwards.
POLYBASIC = "NCCN"
POLYACIDIC = "OC(=O)CCC(=O)O"


@pytest.fixture(scope="module")
def smart_template():
    path = str(files("protonify.data").joinpath("smarts_pattern.tsv"))
    return read_template(path)


def charges(ensemble):
    return sorted(ensemble)


def test_the_defaults_match_upstreams_enumerator():
    assert (DEFAULT_UPPER_CHARGE, DEFAULT_LOWER_CHARGE) == (2, -2)


def test_the_ensemble_stays_inside_the_default_bounds(smart_template):
    a2b, b2a = smart_template
    for smiles in (POLYBASIC, POLYACIDIC):
        ensemble = get_ensemble(smiles, a2b, b2a, skip_tautomers=True)
        assert min(charges(ensemble)) >= DEFAULT_LOWER_CHARGE
        assert max(charges(ensemble)) <= DEFAULT_UPPER_CHARGE


def test_tighter_bounds_cut_the_ladder_shorter(smart_template):
    a2b, b2a = smart_template
    wide = get_ensemble(POLYBASIC, a2b, b2a, skip_tautomers=True, upper=2, lower=-2)
    narrow = get_ensemble(POLYBASIC, a2b, b2a, skip_tautomers=True, upper=1, lower=0)
    assert max(charges(wide)) == 2
    assert charges(narrow) == [0, 1]


def test_the_molecules_own_charge_is_always_kept(smart_template):
    a2b, b2a = smart_template
    # Glutamate dianion: its own charge sits outside the bounds asked for.
    ensemble = get_ensemble(
        "[O-]C(=O)CCC(=O)[O-]", a2b, b2a, skip_tautomers=True, upper=0, lower=0
    )
    assert -2 in ensemble


def test_bounds_the_wrong_way_round_are_rejected(smart_template):
    a2b, b2a = smart_template
    with pytest.raises(ValueError, match="below lower charge"):
        get_ensemble(POLYBASIC, a2b, b2a, skip_tautomers=True, upper=-2, lower=2)
