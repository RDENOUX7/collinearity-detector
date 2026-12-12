
import numpy as np
from numpy.typing import NDArray

from rank import rank_svd


def generate_data(
    n: int = 1000,
    noise_level: float = 0.0,
    seed: int = 42
) -> NDArray[np.float64]:
    """
    Génère trois variables dont la troisième dépend
    linéairement des deux premières, avec un bruit réglable.
    """

    rng = np.random.default_rng(seed)

    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)

    noise = rng.normal(scale=noise_level, size=n)

    x3 = x1 + 2 * x2 + noise

    X = np.column_stack((x1, x2, x3))

    return X


# Différents niveaux de bruit
noise_levels = [
    0,
    1e-12,
    1e-10,
    1e-8,
    1e-6,
    1e-4,
    1e-2,
    1
]


print("Étude de la colinéarité\n")

for noise in noise_levels:

    X = generate_data(noise_level=noise)

    singular_values = np.linalg.svd(X, compute_uv=False)

    rank = rank_svd(X)

    print(f"Bruit : {noise:.0e}")
    print("Valeurs singulières :", singular_values)
    print("Rang numérique :", rank)
    print("-" * 50)