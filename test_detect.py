
import numpy as np
import pytest
from numpy.typing import NDArray

from rank import detect_dependencies


def generate_test_data(
    noise: float,
    seed: int = 42
) -> NDArray[np.float64]:
    """Génère trois colonnes dont la troisième dépend des deux premières."""

    rng = np.random.default_rng(seed)

    x1 = rng.normal(0, 1, 1000)
    x2 = rng.normal(0, 1, 1000)
    epsilon = rng.normal(0, noise, 1000)

    x3 = x1 + 2 * x2 + epsilon

    return np.column_stack((x1, x2, x3))


def test_exact_dependency() -> None:
    """Une dépendance exacte doit être détectée."""

    X = generate_test_data(noise=0)

    _, dependency_vectors, _ = detect_dependencies(X)

    assert len(dependency_vectors) == 1

    relation = dependency_vectors[0] / dependency_vectors[0, -1]

    np.testing.assert_allclose(
        relation,
        [-1, -2, 1],
        atol=1e-8
    )


def test_weak_noise_dependency() -> None:
    """Une dépendance avec un bruit très faible doit être détectée."""

    X = generate_test_data(noise=1e-8)

    _, dependency_vectors, _ = detect_dependencies(
        X,
        relative_tol=1e-8
    )

    assert len(dependency_vectors) == 1


def test_strong_noise_no_dependency() -> None:
    """Un bruit plus important doit empêcher la détection."""

    X = generate_test_data(noise=1e-6)

    _, dependency_vectors, _ = detect_dependencies(
        X,
        relative_tol=1e-8
    )

    assert len(dependency_vectors) == 0


def test_invalid_dimension() -> None:
    """Une entrée qui n'est pas une matrice doit être refusée."""

    with pytest.raises(ValueError):
        detect_dependencies([1, 2, 3])


def test_empty_matrix() -> None:
    """Une matrice vide doit être refusée."""

    with pytest.raises(ValueError):
        detect_dependencies(np.empty((0, 3)))
