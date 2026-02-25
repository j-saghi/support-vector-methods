# SVC.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from cvxopt import matrix, solvers


def run_svc(
        n_sample=50,
        n_feature=2,
        class_sep=0.2,
        random_state=None,
        show_plot=True
):
    """
    Linear SVC solved via Linear Programming (LP)

    Parameters
    ----------
    n_sample : int
    n_feature : int
    class_sep : float
    random_state : int or None
    show_plot : bool
    """

    # -----------------------------
    # Dataset generation
    # -----------------------------
    dataset_x, dataset_y = make_classification(
        n_samples=n_sample,
        n_features=n_feature,
        n_informative=2,
        n_redundant=0,
        n_classes=2,
        n_clusters_per_class=1,
        class_sep=class_sep,
        random_state=random_state
    )

    dataset_y[dataset_y == 0] = -1
    markers = ['s', 'o']

    # -----------------------------
    # LP formulation
    # -----------------------------
    c = np.concatenate([
        np.full((n_sample, 1), 1.0),
        np.full((n_feature, 1), 0.0),
        np.full((1, 1), 0.0)
    ], axis=0)

    A_ub1 = np.concatenate([
        -np.eye(n_sample),
        np.zeros((n_sample, n_feature)),
        np.zeros((n_sample, 1))
    ], axis=1)

    A_ub2 = np.concatenate([
        -np.eye(n_sample),
        -(dataset_y.reshape(-1, 1).repeat(n_feature, axis=1) * dataset_x),
        -dataset_y.reshape(-1, 1)
    ], axis=1)

    A_ub = np.concatenate([A_ub1, A_ub2], axis=0)

    b_ub = np.concatenate([
        np.zeros((n_sample, 1)),
        -np.ones((n_sample, 1))
    ])

    # -----------------------------
    # Solve LP
    # -----------------------------
    G = matrix(A_ub)
    h = matrix(b_ub)
    c = matrix(c)

    solution = solvers.lp(c, G, h)
    res = np.array(solution['x']).flatten()

    xi = res[:n_sample]
    w = res[n_sample:-1]
    b = res[-1]

    print("xi:\n", xi)
    print("w:\n", w)
    print("b:\n", b)

    # -----------------------------
    # Visualization
    # -----------------------------
    # -----------------------------
    # Visualization
    # -----------------------------
    if show_plot:
        fig, ax = plt.subplots(1, 1)
        ax.axis('equal')

        ax.scatter(
            dataset_x[dataset_y == -1, 0],
            dataset_x[dataset_y == -1, 1],
            marker=markers[0],
            s=20 + xi[dataset_y == -1] * 80
        )

        ax.scatter(
            dataset_x[dataset_y == +1, 0],
            dataset_x[dataset_y == +1, 1],
            marker=markers[1],
            s=20 + xi[dataset_y == +1] * 80
        )

        # weight direction
        w_normed = w / np.linalg.norm(w)
        ax.arrow(0, 0, w_normed[0], w_normed[1], width=0.1)

        # -----------------------------
        # Separator line
        # -----------------------------
        x_vals = np.linspace(
            dataset_x[:, 0].min() - 1,
            dataset_x[:, 0].max() + 1,
            200
        )

        if abs(w[1]) > 1e-10:
            y_vals = -(w[0] * x_vals + b) / w[1]
            ax.plot(x_vals, y_vals)
        else:
            # vertical line case
            x_sep = -b / w[0]
            ax.axvline(x=x_sep)

        plt.title("Linear SVC via LP")
        plt.show()

    return {
        "xi": xi,
        "w": w,
        "b": b
    }


if __name__ == "__main__":
    run_svc()

