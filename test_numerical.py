
import numpy as np
from rank import rank_svd


def test_exact_rank_one() -> None:
    """Une matrice exactement de rang 1 doit être détectée."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0]
    ])

    assert rank_svd(A) == 1


def test_rank_two() -> None:
    """Une petite perturbation suffisamment grande doit donner le rang 2."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.1]
    ])

    assert rank_svd(A) == 2


def test_small_perturbation() -> None:
    """Une perturbation très faible est ignorée par la tolérance."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0 + 4e-15]
    ])

    # La perturbation existe bien en float64 (4.0 + 1e-16 serait arrondi
    # à 4.0 exactement : la matrice serait alors de rang 1 sans perturbation).
    assert A[1, 1] != 4.0

    assert rank_svd(A) == 1


def test_custom_tolerance() -> None:
    """Une tolérance plus petite permet de détecter une perturbation."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0 + 1e-10]
    ])

    assert rank_svd(A, tol=1e-12) == 2
