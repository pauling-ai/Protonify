"""Unit tests for get_ensemble's walk over charge states.

These tests exist because both walks used to be `while True` with the `break`
nested inside a membership test, so a charge state that was never reached left
the loop decrementing (or incrementing) `q` forever: no work, no exit, no error.
It looked exactly like a slow model, which is how it survived — the hang needs
no unusual molecule, only a molecule that is missing one side of the ladder:

* ethylamine has NO acidic proton, so `ensemble[q0 - 1]` is never created and
  the deprotonation walk never terminated. It hung for every template and with
  tautomers on or off;
* acetic acid and phenol under the `simple` template have NO site it will
  protonate, so `ensemble[q0 + 1]` is never created and the protonation walk
  never terminated.

Each case therefore asserts TERMINATION, which can only be done out of process:
a hang inside the test process cannot be timed out from within it. The
subprocess also keeps torch out of the picture — `pka_utils` imports
`FreeEnergyPredictor` at module load, and none of this needs the network or the
checkpoint, only RDKit and the template TSVs.
"""

import subprocess
import sys
import textwrap

import pytest

# Imported in the child process, with the predictor module stubbed out so that
# importing pka_utils does not drag in torch.
PROBE = textwrap.dedent(
    '''
    import json, sys, types

    stub = types.ModuleType("protonify.FreeEnergyPredictor")
    stub.FreeEnergyPredictor = object
    sys.modules["protonify.FreeEnergyPredictor"] = stub

    from importlib.resources import files
    from protonify.pka_utils import get_ensemble, read_template

    smiles, template_name = sys.argv[1], sys.argv[2]
    filename = ("simple_smarts_pattern.tsv" if template_name == "simple"
                else "smarts_pattern.tsv")
    template_a2b, template_b2a = read_template(
        str(files("protonify.data").joinpath(filename)))

    ensemble = get_ensemble(smiles, template_a2b, template_b2a,
                            skip_tautomers=True)
    print(json.dumps({str(q): states for q, states in ensemble.items()}))
    '''
)


def ensemble_of(smiles, template_name, timeout=120):
    """get_ensemble in a child process; a hang surfaces as a failed test."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", PROBE, smiles, template_name],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"get_ensemble({smiles!r}, template={template_name!r}) did not "
            f"terminate within {timeout}s"
        )
    assert result.returncode == 0, result.stderr
    import json

    return json.loads(result.stdout.splitlines()[-1])


def test_a_molecule_with_no_acidic_proton_terminates():
    """Ethylamine: nothing to deprotonate, so the acid ladder stops at once."""
    ensemble = ensemble_of("CCN", "smart")
    assert "0" in ensemble
    assert "CCN" in ensemble["0"]


def test_a_molecule_with_no_acidic_proton_still_gets_its_cation():
    """Terminating must not mean giving up: the ammonium is the whole point."""
    ensemble = ensemble_of("CCN", "smart")
    assert "1" in ensemble, sorted(ensemble)


def test_a_molecule_with_no_basic_site_terminates():
    """Acetic acid under `simple`, which finds it no protonation site."""
    ensemble = ensemble_of("CC(=O)O", "simple")
    assert "0" in ensemble
    assert "-1" in ensemble, sorted(ensemble)


def test_phenol_under_the_simple_template_terminates():
    ensemble = ensemble_of("Oc1ccccc1", "simple")
    assert "-1" in ensemble, sorted(ensemble)


def test_a_molecule_with_both_sides_still_walks_both_ladders():
    """Glycine, the case that worked before: zwitterion-capable, so the walk
    has real work to do in both directions and must still stop."""
    ensemble = ensemble_of("NCC(=O)O", "smart")
    assert {"-1", "0", "1"} <= set(ensemble), sorted(ensemble)
