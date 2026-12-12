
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
    """Une perturbation très faible peut être ignorée par la tolérance."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0 + 1e-16]
    ])

    assert rank_svd(A) == 1


def test_custom_tolerance() -> None:
    """Une tolérance plus petite permet de détecter une perturbation."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 4.0 + 1e-10]
    ])

    assert rank_svd(A, tol=1e-12) == 2
