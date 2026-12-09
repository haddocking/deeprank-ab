"""Unit test for deeprank_ab/AtomGraph.py's onehot helper.

`onehot` is an instance method but doesn't touch `self`, and `AtomGraph.__init__`
requires a real PDB path (it calls `os.path.basename(pdb)` unconditionally) --
so it's called unbound here rather than via a constructed instance.
"""

import numpy as np

from deeprank_ab.AtomGraph import AtomGraph


def test_onehot_sets_correct_index():
    result = AtomGraph.onehot(None, idx=2, size=5)
    np.testing.assert_array_equal(result, [0.0, 0.0, 1.0, 0.0, 0.0])


def test_onehot_index_zero():
    result = AtomGraph.onehot(None, idx=0, size=3)
    np.testing.assert_array_equal(result, [1.0, 0.0, 0.0])
