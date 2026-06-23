from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose

from khopesh.tree import (
    LabeledPhyloTree,
    PhyloTree,
    RootedTree,
    pairwise_leaf_distances,
    parse_labeled_newick,
    read_labeled_newick,
    to_newick,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_5leaf_tree() -> PhyloTree:
    """
    5-leaf binary tree with known topology:

          6
         / \
        5   4
       / \
      7   2
     / \
    0   1       3 hangs off 6

    edges:
      (5, 0, 1.0), (5, 1, 2.0)  -- 7->0, 7->1 via internal 7
    Actually let's use a simpler layout:

    Nodes: 0,1,2,3,4 are leaves; 5,6,7 are internal.
    Edges:
      7-0: 1.0
      7-1: 2.0
      5-7: 0.5
      5-2: 3.0
      6-5: 1.5
      6-3: 4.0
      6-4: 2.5
    """
    edges = [
        (7, 0, 1.0),
        (7, 1, 2.0),
        (5, 7, 0.5),
        (5, 2, 3.0),
        (6, 5, 1.5),
        (6, 3, 4.0),
        (6, 4, 2.5),
    ]
    return PhyloTree(num_nodes=8, edges=edges, leaf_count=5)


# ---------------------------------------------------------------------------
# Construction & validation
# ---------------------------------------------------------------------------

class TestPhyloTreeConstruction:

    def test_valid_construction(self):
        tree = _make_5leaf_tree()
        assert tree.num_nodes == 8
        assert tree.leaf_count == 5
        assert len(tree.edges) == 7

    def test_negative_branch_length_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            PhyloTree(
                num_nodes=3,
                edges=[(0, 2, 1.0), (1, 2, -0.5)],
                leaf_count=2,
            )

    def test_wrong_edge_count_raises(self):
        with pytest.raises(ValueError, match="N-1 edges"):
            PhyloTree(
                num_nodes=3,
                edges=[(0, 2, 1.0)],
                leaf_count=2,
            )

    def test_self_loop_raises(self):
        with pytest.raises(ValueError, match="self-loops"):
            PhyloTree(
                num_nodes=3,
                edges=[(0, 0, 1.0), (1, 2, 1.0)],
                leaf_count=2,
            )

    def test_disconnected_raises(self):
        """5 nodes, 4 edges, but node 4 is isolated (0-1-2-3 connected, 4 alone)."""
        with pytest.raises(ValueError, match="not connected"):
            PhyloTree(
                num_nodes=5,
                edges=[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)],
                leaf_count=3,
            )

    def test_leaf_count_zero_raises(self):
        with pytest.raises(ValueError, match="positive"):
            PhyloTree(num_nodes=1, edges=[], leaf_count=0)


# ---------------------------------------------------------------------------
# Rooting
# ---------------------------------------------------------------------------

class TestRooting:

    def test_rooted_returns_rooted_tree(self):
        tree = _make_5leaf_tree()
        rt = tree.rooted(root=6)
        assert isinstance(rt, RootedTree)
        assert rt.root == 6
        assert rt.num_nodes == 8

    def test_rooted_preorder_starts_at_root(self):
        tree = _make_5leaf_tree()
        rt = tree.rooted(root=6)
        assert rt.preorder[0] == 6

    def test_rooted_postorder_ends_at_root(self):
        tree = _make_5leaf_tree()
        rt = tree.rooted(root=6)
        assert rt.postorder[-1] == 6

    def test_default_root(self):
        tree = _make_5leaf_tree()
        # default_root returns leaf_count (=5) if < num_nodes
        assert tree.default_root() == 5

    def test_root_out_of_range_raises(self):
        tree = _make_5leaf_tree()
        with pytest.raises(ValueError, match="root out of range"):
            tree.rooted(root=99)


# ---------------------------------------------------------------------------
# Newick round-trip
# ---------------------------------------------------------------------------

class TestNewick:

    def test_newick_produces_string_with_semicolon(self):
        tree = _make_5leaf_tree()
        nw = to_newick(tree, root=6)
        assert nw.endswith(";")

    def test_newick_contains_all_labels(self):
        tree = _make_5leaf_tree()
        labels = ["A", "B", "C", "D", "E"]
        nw = to_newick(tree, taxon_labels=labels, root=6)
        for label in labels:
            assert label in nw

    def test_newick_wrong_label_count_raises(self):
        tree = _make_5leaf_tree()
        with pytest.raises(ValueError, match="taxon_labels length"):
            to_newick(tree, taxon_labels=["A", "B"])

    def test_parse_labeled_newick_returns_tree_and_labels(self):
        labeled = parse_labeled_newick("((A:1,'B two':2):3,C:4)root;")
        assert isinstance(labeled, LabeledPhyloTree)
        assert labeled.taxon_labels == ("A", "B two", "C")
        assert labeled.tree.leaf_count == 3
        assert labeled.tree.num_nodes == 5
        assert_allclose(pairwise_leaf_distances(labeled.tree)[0, 1], 3.0)

    def test_parse_labeled_newick_rejects_negative_default_length(self):
        with pytest.raises(ValueError, match="non-negative"):
            parse_labeled_newick("(A,B);", default_branch_length=-1.0)

    def test_read_labeled_newick_from_path(self, tmp_path):
        path = tmp_path / "tree.nwk"
        path.write_text("(A:1,B:2);", encoding="utf-8")
        labeled = read_labeled_newick(path)
        assert labeled.taxon_labels == ("A", "B")
        assert labeled.label_to_leaf_id == {"A": 0, "B": 1}


# ---------------------------------------------------------------------------
# Pairwise leaf distances
# ---------------------------------------------------------------------------

class TestPairwiseLeafDistances:

    def test_5leaf_known_distances(self):
        tree = _make_5leaf_tree()
        D = pairwise_leaf_distances(tree)
        assert D.shape == (5, 5)

        # Diagonal = 0
        assert_allclose(np.diag(D), 0.0)

        # Symmetry
        assert_allclose(D, D.T)

        # d(0,1) = 1.0 + 2.0 = 3.0 (both via node 7)
        assert_allclose(D[0, 1], 3.0)

        # d(0,2) = 1.0 (0->7) + 0.5 (7->5) + 3.0 (5->2) = 4.5
        assert_allclose(D[0, 2], 4.5)

        # d(0,3) = 1.0 (0->7) + 0.5 (7->5) + 1.5 (5->6) + 4.0 (6->3) = 7.0
        assert_allclose(D[0, 3], 7.0)

        # d(0,4) = 1.0 + 0.5 + 1.5 + 2.5 = 5.5
        assert_allclose(D[0, 4], 5.5)

        # d(3,4) = 4.0 + 2.5 = 6.5
        assert_allclose(D[3, 4], 6.5)

    def test_simple_3leaf_star(self):
        # Star tree: internal node 3, leaves 0,1,2
        tree = PhyloTree(
            num_nodes=4,
            edges=[(3, 0, 1.0), (3, 1, 2.0), (3, 2, 3.0)],
            leaf_count=3,
        )
        D = pairwise_leaf_distances(tree)
        assert_allclose(D[0, 1], 3.0)
        assert_allclose(D[0, 2], 4.0)
        assert_allclose(D[1, 2], 5.0)
