"""Unit tests for how `FreeEnergyPredictor.predict` maps energies to molecules.

`predict` used to zip the WHOLE smiles_list against each batch's predictions,
so with the default batch_size of 32 and a macrostate of more than 32
microstates:

* the second batch's energies overwrote the first 32 molecules' entries, and
* every molecule past the first batch was missing from the returned dict, which
  surfaced as a KeyError on the 33rd microstate in
  `predict_ensemble_free_energy` (seen on SAMPL6 SM18 and SM23 with tautomers
  enabled).

Nothing about the inputs looked wrong, so these tests use a fake model that
returns each molecule's INDEX as its energy: then a mismatch is visible
directly, without a checkpoint, a GPU or any chemistry.
"""

from unittest.mock import patch

import torch

from protonify.FreeEnergyPredictor import FreeEnergyPredictor

BATCH_SIZE = 4


def build_predictor(count):
    """A predictor whose model returns the running index of each molecule."""
    with patch("protonify.FreeEnergyPredictor.UniMolModel"), patch(
        "torch.cuda.is_available", return_value=False
    ):
        predictor = FreeEnergyPredictor("dummy_path", batch_size=BATCH_SIZE)

    served = {"next": 0}

    def fake_model(**net_input):
        size = len(net_input["src_tokens"])
        start = served["next"]
        served["next"] += size
        return torch.tensor([float(i) for i in range(start, start + size)])

    predictor.model.side_effect = fake_model
    predictor.model.batch_collate_fn = lambda samples: (
        {"src_tokens": torch.zeros(len(samples), 1)},
        torch.zeros(len(samples)),
    )
    predictor.preprocess_data = lambda smiles_list: [
        {"src_tokens": [0]} for _ in smiles_list
    ]
    return predictor


def test_every_molecule_gets_its_own_energy_across_batches():
    """Ten molecules over batches of four: index in, index out."""
    smiles_list = [f"C{i}" for i in range(10)]
    predictor = build_predictor(len(smiles_list))

    results = predictor.predict(smiles_list)

    assert len(results) == len(smiles_list)
    assert results == {smiles: float(i) for i, smiles in enumerate(smiles_list)}


def test_a_molecule_past_the_first_batch_is_present():
    """The KeyError case: the 33rd microstate with the real batch_size."""
    smiles_list = [f"C{i}" for i in range(33)]
    predictor = build_predictor(len(smiles_list))
    predictor.batch_size = 32

    results = predictor.predict(smiles_list)

    assert smiles_list[32] in results
    assert results[smiles_list[32]] == 32.0


def test_a_single_batch_is_unaffected():
    smiles_list = [f"C{i}" for i in range(BATCH_SIZE)]
    predictor = build_predictor(len(smiles_list))

    results = predictor.predict(smiles_list)

    assert results == {smiles: float(i) for i, smiles in enumerate(smiles_list)}
