
import numpy as np
from hypothesis import given, settings, strategies as st

from rank import rank_gauss, detect_dependencies


@given(
    m=st.integers(min_value=1, max_value=8),
    n=st.integers(min_value=1, max_value=8),
    data=st.data()
)
@settings(max_examples=100)
def test_rank_transpose(m: int, n: int, data: st.DataObject) -> None:
    """Le rang d'une matrice est égal au rang de sa transposée."""

    # Génération d'une matrice entière aléatoire
    values = data.draw(
        st.lists(
            st.integers(min_value=-10, max_value=10),
            min_size=m * n,
            max_size=m * n
        )
    )

    A = np.array(values).reshape(m, n)

    # Calcul des deux rangs
    rank_A = rank_gauss(A)
    rank_AT = rank_gauss(A.T)

    # Vérification de la propriété mathématique
    assert rank_A == rank_AT


@given(
    m=st.integers(min_value=3, max_value=100),
    data=st.data()
)
@settings(max_examples=100)
def test_detect_exact_dependency(m: int, data: st.DataObject) -> None:
    """Le détecteur doit retrouver une dépendance linéaire exacte."""

    # Génération aléatoire des coefficients
    tail1 = data.draw(
        st.lists(
            st.floats(
                min_value=-10,
                max_value=10,
                allow_nan=False,
                allow_infinity=False
            ),
            min_size=m - 2,
            max_size=m - 2
        )
    )

    tail2 = data.draw(
        st.lists(
            st.floats(
                min_value=-10,
                max_value=10,
                allow_nan=False,
                allow_infinity=False
            ),
            min_size=m - 2,
            max_size=m - 2
        )
    )

    # Construction de deux colonnes indépendantes
    x1 = np.array([1.0, 0.0, *tail1])
    x2 = np.array([0.0, 1.0, *tail2])

    # Construction de la troisième colonne dépendante
    x3 = x1 + 2 * x2

    X = np.column_stack((x1, x2, x3))

    # Détection des dépendances
    _, dependency_vectors, _ = detect_dependencies(X)

    assert len(dependency_vectors) == 1

    # Normalisation du vecteur détecté
    relation = dependency_vectors[0] / dependency_vectors[0, -1]

    np.testing.assert_allclose(
        relation,
        [-1, -2, 1],
        atol=1e-8
    )



@given(
    m=st.integers(min_value=1, max_value=6),
    n=st.integers(min_value=1, max_value=6),
    exponent=st.integers(min_value=-12, max_value=12),
    data=st.data()
)
@settings(max_examples=100)
def test_rank_gauss_scale_invariance(
    m: int, n: int, exponent: int, data: st.DataObject
) -> None:
    """Multiplier une matrice par une constante non nulle ne change pas son rang."""

    values = data.draw(
        st.lists(
            st.integers(min_value=-5, max_value=5),
            min_size=m * n,
            max_size=m * n
        )
    )

    A = np.array(values, dtype=float).reshape(m, n)

    assert rank_gauss(10.0**exponent * A) == rank_gauss(A)
