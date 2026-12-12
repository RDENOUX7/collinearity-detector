
import numpy as np
from sympy import Matrix  # type: ignore[import-untyped]

from rank import rank_gauss


def test_fixed_matrices() -> None:
    """Compare le rang de Gauss avec celui de SymPy sur des matrices fixes."""

    matrices = [
        np.array([
            [1, 2],
            [2, 4]
        ]),
        np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ]),
        np.array([
            [1, 2, 3],
            [2, 4, 6],
            [3, 6, 9]
        ]),
        np.array([
            [1, 2, 3],
            [0, 1, 4]
        ]),
        np.zeros((3, 4))
    ]

    for A in matrices:
        rang_gauss = rank_gauss(A)
        rang_sympy = Matrix(A.tolist()).rank()

        assert rang_gauss == rang_sympy


def test_random_matrices() -> None:
    """Compare Gauss et SymPy sur 360 matrices aléatoires."""

    rng = np.random.default_rng(42)

    for m in range(1, 7):
        for n in range(1, 7):
            for _ in range(10):
                A = rng.integers(-5, 6, size=(m, n))

                rang_gauss = rank_gauss(A)
                rang_sympy = Matrix(A.tolist()).rank()

                assert rang_gauss == rang_sympy
