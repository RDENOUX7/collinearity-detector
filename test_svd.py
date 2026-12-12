
import numpy as np

from rank import rank_svd


def test_fixed_matrix() -> None:
    """Vérifie le rang SVD sur une matrice de rang 2."""

    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    assert rank_svd(A) == 2
    assert rank_svd(A) == np.linalg.matrix_rank(A)


def test_random_matrices() -> None:
    """Compare le rang SVD à NumPy sur 1 000 matrices aléatoires."""

    rng = np.random.default_rng(42)

    for m in range(1, 11):
        for n in range(1, 11):
            for _ in range(10):
                A = rng.normal(size=(m, n))

                rang_svd = rank_svd(A)
                rang_numpy = np.linalg.matrix_rank(A)

                assert rang_svd == rang_numpy
