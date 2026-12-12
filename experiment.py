
import numpy as np
from numpy.typing import NDArray

from rank import rank_svd, detect_dependencies


def generate_data(
    n_samples: int,
    noise: float,
    seed: int = 42
) -> NDArray[np.float64]:
    """
    Génère trois variables dont la troisième dépend
    des deux premières, avec un bruit réglable.
    """

    rng = np.random.default_rng(seed)

    x1 = rng.normal(size=n_samples)
    x2 = rng.normal(size=n_samples)

    epsilon = rng.normal(scale=noise, size=n_samples)

    x3 = x1 + 2 * x2 + epsilon

    X = np.column_stack((x1, x2, x3))

    return X

"""
# Différents niveaux de bruit
noise_levels = [0, 1e-12, 1e-8, 1e-4, 1e-2, 1]

for noise in noise_levels:

    X = generate_data(n_samples=1000, noise=noise)

    singular_values = np.linalg.svd(X, compute_uv=False)

    tol = max(X.shape) * np.finfo(float).eps * singular_values[0]

    numerical_rank = rank_svd(X)

    ratio = singular_values[-1] / singular_values[0]

    print("-" * 50)
    print(f"Bruit : {noise:.0e}")
    print("Valeurs singulières :", singular_values)
    print("Rang numérique :", numerical_rank)
    print("Rapport des valeurs singulières :", ratio)
    print("Tolérance numérique :", tol)
"""
# Génération des données sans bruit
X = generate_data(n_samples=1000, noise=0)


# Détection automatique des dépendances
singular_values, dependency_vectors, ratios = detect_dependencies(
    X,
    relative_tol=1e-8
)

print("\nValeurs singulières :")
print(singular_values)

print("\nVecteurs de dépendance détectés :")
print(dependency_vectors)

print("\nRapports des valeurs singulières :")
print(ratios)

# Vérification des relations détectées
for vector in dependency_vectors:
    print("\nRelation entre les colonnes :")
    print(vector)

    print("Résidu maximal :")
    print(np.max(np.abs(X @ vector)))


"""
# Décomposition SVD
U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)

# Dernier vecteur singulier droit
dependency_vector = Vt[-1, :]

print("Valeurs singulières :")
print(singular_values)

print("\nVecteur de dépendance :")
print(dependency_vector)

print("\nVérification de la dépendance :")
print("X @ v =", X @ dependency_vector)

print("\nRang numérique :", rank_svd(X))
"""


# Étude de la détection en fonction du bruit

noise_levels = [0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-2, 1]

print("\nDétection des dépendances selon le bruit :")

for noise in noise_levels:

    # Génération des données
    X = generate_data(
        n_samples=1000,
        noise=noise,
        seed=42
    )

    # Détection des dépendances
    singular_values, dependency_vectors, ratios = detect_dependencies(
        X,
        relative_tol=1e-8
    )

    # Affichage des résultats
    print(f"\nBruit : {noise}")
    print(f"Rapport détecté : {singular_values[-1] / singular_values[0]:.3e}")
    print(f"Nombre de dépendances détectées : {len(dependency_vectors)}")

    # Affichage de la relation si elle existe
    if len(dependency_vectors) > 0:

        vector = dependency_vectors[-1]

        # Normalisation pour obtenir un coefficient égal à 1
        relation = vector / vector[-1]

        print("Relation estimée :")
        print(relation)


import matplotlib.pyplot as plt

# Niveaux de bruit strictement positifs pour l'échelle logarithmique
noise_levels = [1e-12, 1e-10, 1e-8, 1e-7, 1e-6,
                1e-5, 1e-4, 1e-3, 1e-2, 1]

noise_ratios: list[float] = []

# Calcul du rapport pour chaque niveau de bruit
for noise in noise_levels:

    X = generate_data(
        n_samples=1000,
        noise=noise,
        seed=42
    )

    singular_values = np.linalg.svd(
        X,
        compute_uv=False
    )

    ratio = singular_values[-1] / singular_values[0]
    noise_ratios.append(ratio)

# Création du graphique
plt.figure(figsize=(9, 5))

plt.loglog(
    noise_levels,
    noise_ratios,
    marker="o",
    label="Rapport des valeurs singulières"
)

# Seuil de détection
plt.axhline(
    y=1e-8,
    linestyle="--",
    label="Seuil de détection (1e-8)"
)

plt.xlabel("Niveau de bruit")
plt.ylabel("Rapport sigma_min / sigma_max")
plt.title("Détection de la colinéarité en fonction du bruit")

plt.grid(True, which="both")
plt.legend()

plt.tight_layout()
plt.show()
