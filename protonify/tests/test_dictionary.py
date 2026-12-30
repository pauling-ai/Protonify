"""Unit tests for the Dictionary class.

The index a symbol gets is not an implementation detail: it selects a row of
the checkpoint's token-embedding matrix. The dictionary file lists the symbols
in the order the model was trained with, so the FILE must decide the indices.

The class used to add `[CLS]`, `[UNK]`, `[PAD]`, `[SEP]` up front, in that
order, which made the file's own four lines duplicates and left every special
token pointing at the wrong row - `[CLS]` at the row trained as padding, and
the classification head reads exactly that token. The elements still lined up
(they all sit after the specials), so the checkpoint loaded with `strict=True`
and nothing looked wrong; the predictions were simply near-constant. Hence
`test_the_production_dictionaries_use_the_trained_indices`, which pins the
mapping the checkpoint was trained with.
"""

from protonify.chem_dicts import DICT, DICT_CHARGE
from protonify.dictionary import Dictionary

# A dictionary file always starts with the four special symbols, in this order.
# Tests that need `unk()` must therefore load one, exactly like production does.
MINIMAL_DICT = """[PAD]
[CLS]
[SEP]
[UNK]
C 10
O 5
N 2
"""


def test_the_production_dictionaries_use_the_trained_indices():
    """The indices the checkpoint's embedding rows were trained with."""
    d = Dictionary.load_from_str(DICT)
    assert (d.pad(), d.bos(), d.eos(), d.unk()) == (0, 1, 2, 3)
    assert d.index("C") == 4
    assert d.index("N") == 5
    assert d.index("O") == 6
    assert d.index("Li") == 29
    assert len(d) == 30

    charges = Dictionary.load_from_str(DICT_CHARGE)
    assert (charges.pad(), charges.bos(), charges.eos(), charges.unk()) == (0, 1, 2, 3)
    assert charges.index("1") == 4
    assert charges.index("0") == 5
    assert charges.index("-1") == 6
    assert len(charges) == 7


def test_the_file_order_decides_the_indices():
    """No symbol is added before the file is read, specials included."""
    assert len(Dictionary()) == 0
    reordered = Dictionary.load_from_str("[UNK]\n[SEP]\n[CLS]\n[PAD]\nC\n")
    assert (reordered.unk(), reordered.eos(), reordered.bos(), reordered.pad()) == (
        0,
        1,
        2,
        3,
    )
    assert reordered.index("C") == 4


def test_dictionary_init_and_basic_methods():
    d = Dictionary.load_from_str(MINIMAL_DICT)
    # Test special symbols
    assert d.bos_word in d.specials
    assert d.pad_word in d.specials
    assert d.eos_word in d.specials
    assert d.unk_word in d.specials
    # Add and retrieve symbol
    idx = d.add_symbol('S')
    assert d.index('S') == idx
    assert d[idx] == 'S'
    assert 'S' in d
    # Test __len__
    assert len(d) > 0
    # Test unknown symbol returns unk index
    unk_idx = d.unk()
    assert d.index('not_in_dict') == unk_idx


def test_add_symbol_overwrite():
    d = Dictionary()
    idx1 = d.add_symbol('O', n=1)
    idx2 = d.add_symbol('O', n=5, overwrite=True)
    assert idx1 == idx2
    assert d.count[idx1] == 5


def test_vec_index():
    d = Dictionary.load_from_str(MINIMAL_DICT)
    d.add_symbol('A')
    d.add_symbol('B')
    arr = ['A', 'B', 'not_in_dict']
    idxs = d.vec_index(arr)
    assert idxs[0] == d.index('A')
    assert idxs[1] == d.index('B')
    assert idxs[2] == d.unk()


def test_load_from_str():
    d = Dictionary.load_from_str(MINIMAL_DICT)
    assert d.index('C') != d.unk()
    assert d.index('O') != d.unk()
    assert d.index('N') != d.unk()
    assert d.count[d.index('C')] == 10
    assert d.count[d.index('O')] == 5
    assert d.count[d.index('N')] == 2


def test_add_from_lines_duplicate():
    s = """
C 1
C 2 #overwrite
"""
    d = Dictionary.load_from_str(s)
    assert d.count[d.index('C')] == 2


def test_load_from_file(tmp_path):
    content = "[PAD]\n[CLS]\n[SEP]\n[UNK]\nH 3\nO 2\n"
    file_path = tmp_path / "dict.txt"
    file_path.write_text(content)
    d = Dictionary.load(str(file_path))
    assert d.index('H') != d.unk()
    assert d.count[d.index('H')] == 3
    assert d.index('O') != d.unk()
    assert d.count[d.index('O')] == 2
    assert (d.pad(), d.bos(), d.eos(), d.unk()) == (0, 1, 2, 3)
