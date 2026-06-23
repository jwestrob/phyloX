from __future__ import annotations

from khopesh.datasets.common import compare_taxon_labels


def test_compare_taxon_labels_reports_missing_and_extra_deterministically():
    comparison = compare_taxon_labels(
        expected_labels=["zeta", "alpha", "beta"],
        observed_labels=["beta", "gamma", "alpha"],
    )

    assert comparison.matches is False
    assert comparison.shared == ("alpha", "beta")
    assert comparison.missing == ("zeta",)
    assert comparison.extra == ("gamma",)


def test_compare_taxon_labels_reports_duplicates_deterministically():
    comparison = compare_taxon_labels(
        expected_labels=["B", "A", "B", "C", "A"],
        observed_labels=["C", "D", "D"],
    )

    assert comparison.duplicate_expected == ("A", "B")
    assert comparison.duplicate_observed == ("D",)
    assert comparison.matches is False


def test_compare_taxon_labels_matches_for_identical_sets():
    comparison = compare_taxon_labels(
        expected_labels=["B", "A"],
        observed_labels=["A", "B"],
    )

    assert comparison.matches is True
    assert comparison.missing == ()
    assert comparison.extra == ()
