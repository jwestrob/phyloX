from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from khopesh.metrics import rf_distance, all_quartet_agreement, bipartition_splits
from khopesh.tree import PhyloTree


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tree_AB_CD() -> PhyloTree:
    """((A,B),(C,D)) with internal nodes 4 and 5."""
    return PhyloTree(
        num_nodes=6,
        edges=[
            (4, 0, 1.0),
            (4, 1, 1.0),
            (5, 2, 1.0),
            (5, 3, 1.0),
            (4, 5, 1.0),
        ],
        leaf_count=4,
    )


def _make_tree_AC_BD() -> PhyloTree:
    """((A,C),(B,D)) with internal nodes 4 and 5."""
    return PhyloTree(
        num_nodes=6,
        edges=[
            (4, 0, 1.0),
            (4, 2, 1.0),
            (5, 1, 1.0),
            (5, 3, 1.0),
            (4, 5, 1.0),
        ],
        leaf_count=4,
    )


# ---------------------------------------------------------------------------
# Robinson-Foulds distance
# ---------------------------------------------------------------------------

class TestRFDistance:

    def test_identical_trees_rf_zero(self):
        t = _make_tree_AB_CD()
        assert rf_distance(t, t) == 0.0

    def test_different_topologies_rf_positive(self):
        t1 = _make_tree_AB_CD()
        t2 = _make_tree_AC_BD()
        rf = rf_distance(t1, t2)
        assert rf > 0

    def test_normalized_rf_range(self):
        t1 = _make_tree_AB_CD()
        t2 = _make_tree_AC_BD()
        nrf = rf_distance(t1, t2, normalize=True)
        assert 0.0 <= nrf <= 1.0

    def test_known_rf_value(self):
        t1 = _make_tree_AB_CD()
        t2 = _make_tree_AC_BD()
        # Each tree has 1 non-trivial split; they differ, so RF = 2.
        rf = rf_distance(t1, t2)
        assert rf == 2.0

    def test_bipartition_splits_count(self):
        t = _make_tree_AB_CD()
        splits = bipartition_splits(t)
        # 4-leaf binary tree: 1 non-trivial split: {0,1} vs {2,3}
        assert len(splits) == 1


# ---------------------------------------------------------------------------
# Quartet agreement
# ---------------------------------------------------------------------------

class TestQuartetAgreement:

    def test_identical_trees_quartet_one(self):
        t = _make_tree_AB_CD()
        qa = all_quartet_agreement(t, t)
        assert_allclose(qa, 1.0)

    def test_different_trees_quartet_less_than_one(self):
        t1 = _make_tree_AB_CD()
        t2 = _make_tree_AC_BD()
        qa = all_quartet_agreement(t1, t2)
        # With 4 leaves there's only 1 quartet, and the topologies differ
        assert qa < 1.0

    def test_3leaf_sampled_returns_one(self):
        """sampled_quartet_agreement with < 4 leaves returns 1.0 trivially."""
        from khopesh.metrics import sampled_quartet_agreement
        tree = PhyloTree(
            num_nodes=4,
            edges=[(3, 0, 1.0), (3, 1, 1.0), (3, 2, 1.0)],
            leaf_count=3,
        )
        qa = sampled_quartet_agreement(tree, tree)
        assert_allclose(qa, 1.0)
