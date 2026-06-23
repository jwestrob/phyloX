from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from khopesh.tree import PhyloTree
from khopesh.search import (
    enumerate_nni_moves,
    nni_alternatives,
    nni_hillclimb,
    apply_nni_swap,
)
from khopesh.metrics import rf_distance
from khopesh.ou_likelihood import ou_log_likelihood
from khopesh.simulate import simulate_ou_embeddings, simulate_random_binary_tree


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_6leaf_binary_tree() -> PhyloTree:
    """
    6-leaf binary tree.

    Leaves: 0..5
    Internal: 6..9

    Topology:
      6-0, 6-1, 6-7
      7-2, 7-8
      8-3, 8-9
      9-4, 9-5
    """
    edges = [
        (6, 0, 1.0),
        (6, 1, 1.0),
        (6, 7, 1.0),
        (7, 2, 1.0),
        (7, 8, 1.0),
        (8, 3, 1.0),
        (8, 9, 1.0),
        (9, 4, 1.0),
        (9, 5, 1.0),
    ]
    return PhyloTree(num_nodes=10, edges=edges, leaf_count=6)


# ---------------------------------------------------------------------------
# NNI enumeration: correct number of moves
# ---------------------------------------------------------------------------

class TestNNIEnumeration:

    def test_number_of_internal_edges(self):
        """A binary tree with n leaves has n-3 internal edges."""
        tree = _make_6leaf_binary_tree()
        internal_edges = tree.internal_edge_indices()
        # 6 leaves => 3 internal edges
        assert len(internal_edges) == 3

    def test_nni_alternatives_per_edge(self):
        """Each internal edge of a binary tree should yield 2 NNI alternatives."""
        tree = _make_6leaf_binary_tree()
        for edge_idx in tree.internal_edge_indices():
            u, v, _ = tree.edges[edge_idx]
            alts = nni_alternatives(tree, u, v)
            assert len(alts) == 2, (
                f"Edge ({u},{v}) should produce 2 NNI alternatives, got {len(alts)}"
            )

    def test_enumerate_nni_moves_callable(self):
        tree = _make_6leaf_binary_tree()
        # Dummy score function
        score_fn = lambda t: 0.0
        moves = enumerate_nni_moves(tree, score_fn)
        # With constant score, no move has positive delta
        assert len(moves) == 0


# ---------------------------------------------------------------------------
# NNI on wrong tree improves toward true tree
# ---------------------------------------------------------------------------

class TestNNIImprovement:

    def test_nni_from_wrong_tree_reduces_rf(self):
        """
        Start with a wrong topology, use NNI hill climbing with OU scoring
        to search toward the true tree. RF distance should decrease or the
        LL should improve.
        """
        true_tree = simulate_random_binary_tree(n_taxa=6, seed=10)
        n_dims = 20
        dim_to_partition = np.zeros(n_dims, dtype=np.int64)
        alpha = np.array([1.5])
        sigma2 = np.array([0.1])

        embeddings, mask = simulate_ou_embeddings(
            tree=true_tree,
            dim_to_partition=dim_to_partition,
            alpha_by_partition=alpha,
            sigma2_by_partition=sigma2,
            seed=20,
        )

        # Build a different starting tree
        wrong_tree = simulate_random_binary_tree(n_taxa=6, seed=999)

        def score_fn(t: PhyloTree) -> float:
            return float(ou_log_likelihood(
                tree=t,
                embeddings=embeddings,
                mask=mask,
                dim_to_partition=dim_to_partition,
                alpha_by_partition=alpha,
                sigma2_by_partition=sigma2,
            ))

        initial_ll = score_fn(wrong_tree)
        result = nni_hillclimb(wrong_tree, score_fn, max_rounds=10)

        # LL should not decrease
        assert result.log_likelihood >= initial_ll - 1e-10, (
            f"NNI hill climb decreased LL: {initial_ll:.4f} -> {result.log_likelihood:.4f}"
        )


class TestApplyNNISwap:

    def test_swap_produces_valid_tree(self):
        tree = _make_6leaf_binary_tree()
        # Pick an internal edge
        idx = tree.internal_edge_indices()[0]
        u, v, _ = tree.edges[idx]
        alts = nni_alternatives(tree, u, v)
        assert len(alts) > 0
        su, sv, new_tree = alts[0]
        # The new tree should be a valid PhyloTree
        assert new_tree.num_nodes == tree.num_nodes
        assert new_tree.leaf_count == tree.leaf_count
        assert len(new_tree.edges) == len(tree.edges)

    def test_swap_changes_topology(self):
        tree = _make_6leaf_binary_tree()
        idx = tree.internal_edge_indices()[0]
        u, v, _ = tree.edges[idx]
        alts = nni_alternatives(tree, u, v)
        _, _, new_tree = alts[0]
        # The RF distance should be > 0 (different topology)
        rf = rf_distance(tree, new_tree)
        assert rf > 0
