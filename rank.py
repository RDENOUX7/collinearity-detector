
import numpy as np
from numpy.typing import ArrayLike, NDArray

def rank_gauss(A: ArrayLike, tol: float = 1e-10) -> int:
    """
    Calcule le rang d'une matrice avec l'élimination de Gauss
    et le pivot partiel.

    Parameters
    ----------
    A : array-like
        Matrice dont on veut calculer le rang.
    tol : float
        Seuil relatif : un pivot est considéré nul si sa valeur absolue
        est inférieure ou égale à tol * max|A_ij|. Le seuil suit ainsi
        l'échelle de la matrice : multiplier A par une constante non
        nulle ne change pas le rang calculé.

    Returns
    -------
    int
        Rang de la matrice.
    """

    # Conversion en matrice NumPy
    A = np.array(A, dtype=float, copy=True)

    # Vérification de la dimension
    if A.ndim != 2:
        raise ValueError("La matrice doit être à deux dimensions.")

    m, n = A.shape
    rank = 0

    # Seuil relatif à l'échelle de la matrice
    scale = float(np.max(np.abs(A))) if A.size else 0.0
    threshold = tol * scale

    # Parcours des colonnes
    for col in range(n):

        # Arrêt si toutes les lignes ont un pivot
        if rank == m:
            break

        # Recherche du pivot partiel
        pivot_row = rank + np.argmax(np.abs(A[rank:, col]))

        # Vérification du pivot
        if abs(A[pivot_row, col]) <= threshold:
            continue

        # Échange des lignes
        temp: NDArray[np.float64] = A[rank, :].copy()
        A[rank, :] = A[pivot_row, :]
        A[pivot_row, :] = temp

        # Normalisation de la ligne pivot
        A[rank] = A[rank] / A[rank, col]

        # Élimination des autres lignes
        for row in range(m):
            if row != rank:
                factor = A[row, col]
                A[row] = A[row] - factor * A[rank]

        # Un pivot supplémentaire a été trouvé
        rank += 1

    return rank


def rank_svd(A: ArrayLike, tol: float | None = None) -> int:
    """
    Calcule le rang numérique d'une matrice avec la SVD.

    Parameters
    ----------
    A : array-like
        Matrice étudiée.
    tol : float, optional
        Seuil de tolérance.

    Returns
    -------
    int
        Rang numérique de la matrice.
    """

    A = np.asarray(A, dtype=float)

    if A.ndim != 2:
        raise ValueError("La matrice doit être à deux dimensions.")

    # Calcul des valeurs singulières
    singular_values = np.linalg.svd(A, compute_uv=False)

    if singular_values.size == 0:
        return 0

    # Calcul de la tolérance par défaut
    if tol is None:
        tol = max(A.shape) * np.finfo(float).eps * singular_values[0]

    # Comptage des valeurs singulières significatives
    return int(np.sum(singular_values > tol))


def detect_dependencies(
    X: ArrayLike,
    relative_tol: float = 1e-8
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Détecte les dépendances linéaires exactes ou approximatives
    entre les colonnes d'une matrice.

    relative_tol contrôle le seuil de quasi-dépendance.
    """

    X = np.array(X, dtype=float, copy=True)

    # Vérification de la matrice
    if X.ndim != 2:
        raise ValueError("X doit être une matrice à deux dimensions.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X ne doit pas être vide.")

    if X.shape[0] < X.shape[1]:
        raise ValueError(
            "Cette version nécessite au moins autant de lignes que de colonnes."
        )

    if relative_tol < 0:
        raise ValueError("relative_tol doit être positif ou nul.")

    # Décomposition en valeurs singulières
    U, singular_values, Vt = np.linalg.svd(
        X, full_matrices=False
    )

    # Plus grande valeur singulière
    sigma_max = singular_values[0]

    # Tolérance liée à la précision machine
    machine_tol = (
        max(X.shape)
        * np.finfo(float).eps
        * sigma_max
    )

    # Seuil de détection
    threshold = max(
        machine_tol,
        relative_tol * sigma_max
    )

    # Rapport entre chaque valeur singulière et la plus grande
    if sigma_max == 0:
        ratios = np.zeros_like(singular_values)
    else:
        ratios = singular_values / sigma_max

    # Identification des petites valeurs singulières
    mask = singular_values <= threshold

    # Vecteurs associés aux dépendances détectées
    dependency_vectors = Vt[mask, :]

    return singular_values, dependency_vectors, ratios[mask]


if __name__ == "__main__":

    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    print("Matrice A :")
    print(A)

    print("\nRésultats :")
    print("Rang calculé par notre algorithme :", rank_gauss(A))
    print("Rang calculé par NumPy :", np.linalg.matrix_rank(A))
