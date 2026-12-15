"""
Expérience : retrouver une relation cachée entre colonnes, puis mesurer
à partir de quel niveau de bruit le détecteur ne la voit plus.

Les données vérifient x3 = x1 + 2 x2 + epsilon, avec epsilon ~ N(0, bruit²).

Le script :
1. retrouve la relation exacte quand le bruit est nul ;
2. mesure le rapport sigma_min / sigma_max pour plusieurs niveaux de bruit ;
3. compare ce rapport à sa prédiction théorique ;
4. cherche par dichotomie le niveau de bruit où la détection bascule ;
5. enregistre la figure dans docs/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Enregistre la figure sans ouvrir de fenêtre.

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from rank import detect_dependencies, rank_svd

N_SAMPLES = 1000
SEED = 42
RELATIVE_TOL = 1e-8
TRUE_RELATION = np.array([-1.0, -2.0, 1.0])

FIGURE_PATH = Path(__file__).resolve().parent / "docs" / "figures" / "detection_bruit.png"


def generate_data(
    n_samples: int,
    noise: float,
    seed: int = SEED,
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

    return np.column_stack((x1, x2, x3))


def singular_ratio(X: NDArray[np.float64]) -> float:
    """Rapport sigma_min / sigma_max."""

    singular_values = np.linalg.svd(X, compute_uv=False)

    return float(singular_values[-1] / singular_values[0])


def predicted_slope(n_samples: int = N_SAMPLES, seed: int = SEED) -> float:
    """
    Pente théorique du rapport sigma_min / sigma_max en fonction du bruit.

    Le long de la direction unitaire v = (-1, -2, 1) / sqrt(6), on a
    X v = epsilon / sqrt(6). Pour un petit bruit, sigma_min vaut donc
    environ ||epsilon|| / sqrt(6) = bruit * ||z|| / sqrt(6), où z est le
    bruit unitaire tiré par le générateur, et sigma_max ne change presque
    pas. Le rapport est donc proportionnel au bruit.
    """

    rng = np.random.default_rng(seed)
    rng.normal(size=n_samples)  # x1
    rng.normal(size=n_samples)  # x2
    z = rng.normal(size=n_samples)  # bruit de variance 1

    sigma_max = np.linalg.svd(
        generate_data(n_samples, 0.0, seed), compute_uv=False
    )[0]

    return float(np.linalg.norm(z) / np.sqrt(6) / sigma_max)


def find_transition(low: float = 1e-10, high: float = 1e-4) -> float:
    """Cherche par dichotomie (en échelle log) le bruit où la détection s'arrête."""

    for _ in range(60):
        middle = float(np.sqrt(low * high))
        _, vectors, _ = detect_dependencies(
            generate_data(N_SAMPLES, middle), relative_tol=RELATIVE_TOL
        )

        if len(vectors) > 0:
            low = middle
        else:
            high = middle

    return low


def show_exact_relation() -> None:
    """Sans bruit : le détecteur doit retrouver (-1, -2, 1)."""

    X = generate_data(N_SAMPLES, noise=0.0)

    singular_values, vectors, ratios = detect_dependencies(
        X, relative_tol=RELATIVE_TOL
    )

    print("1. SANS BRUIT : RETROUVER LA RELATION CACHÉE")
    print(f"   Valeurs singulières : {singular_values}")
    print(f"   Rang numérique      : {rank_svd(X)}")
    print(f"   Dépendances trouvées: {len(vectors)}")

    for vector, ratio in zip(vectors, ratios):
        relation = vector / vector[-1]
        residual = float(np.max(np.abs(X @ vector)))
        print(f"   Relation (x3 = 1)   : {np.round(relation, 12)}")
        print(f"   Attendue            : {TRUE_RELATION}")
        print(f"   Rapport sigma_min/sigma_max : {ratio:.3e}")
        print(f"   Résidu max |X v|    : {residual:.3e}")


def noise_study() -> tuple[list[float], list[float], float, float]:
    """Mesure le rapport et la détection pour plusieurs niveaux de bruit."""

    slope = predicted_slope()
    transition = find_transition()

    print("\n2. QUAND LE BRUIT AUGMENTE")
    print(f"   Seuil relatif : {RELATIVE_TOL:.0e}")
    print(f"   Pente théorique du rapport : {slope:.4f} x bruit")
    print(
        f"   Bascule prédite : bruit = {RELATIVE_TOL / slope:.3e} | "
        f"mesurée : {transition:.3e}\n"
    )

    print(f"   {'Bruit':>8} {'Rapport mesuré':>16} {'Prédiction':>12} {'Détectée':>10}")

    for noise in [0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]:
        X = generate_data(N_SAMPLES, noise)
        _, vectors, _ = detect_dependencies(X, relative_tol=RELATIVE_TOL)

        prediction = f"{slope * noise:.3e}" if noise > 0 else "—"

        print(
            f"   {noise:>8.0e} {singular_ratio(X):>16.3e} {prediction:>12} "
            f"{'oui' if len(vectors) else 'non':>10}"
        )

    noise_levels = [float(x) for x in np.logspace(-12, 0, 25)]
    ratios = [singular_ratio(generate_data(N_SAMPLES, noise)) for noise in noise_levels]

    return noise_levels, ratios, slope, transition


def save_figure(
    noise_levels: list[float],
    ratios: list[float],
    slope: float,
    transition: float,
) -> None:
    """Trace le rapport mesuré, sa prédiction et le seuil de détection."""

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    noise = np.array(noise_levels)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.loglog(noise, ratios, "o", label=r"Mesuré : $\sigma_{\min} / \sigma_{\max}$")
    ax.loglog(noise, slope * noise, "-", alpha=0.7,
              label=rf"Théorie : {slope:.3f} $\times$ bruit")
    ax.axhline(RELATIVE_TOL, linestyle="--", color="gray",
               label=f"Seuil de détection ({RELATIVE_TOL:.0e})")
    ax.axvline(transition, linestyle=":", color="gray")

    ax.annotate(
        f"bascule\nbruit ≈ {transition:.1e}",
        xy=(transition, RELATIVE_TOL),
        xytext=(transition * 30, RELATIVE_TOL / 300),
        arrowprops={"arrowstyle": "->"},
    )
    ax.text(1e-11, 3e-8, "dépendance détectée", fontsize=9)
    ax.text(1e-5, 3e-8, "non détectée", fontsize=9)

    ax.set_xlabel("Écart-type du bruit")
    ax.set_ylabel(r"$\sigma_{\min} / \sigma_{\max}$")
    ax.set_title("Détection de la colinéarité en fonction du bruit")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)

    print(f"\nFigure enregistrée : {FIGURE_PATH}")


def main() -> None:
    show_exact_relation()
    noise_levels, ratios, slope, transition = noise_study()
    save_figure(noise_levels, ratios, slope, transition)


if __name__ == "__main__":
    main()
