# SVDD.py

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches
from qpsolvers import solve_qp


def run_svdd(
        n_sample=50,
        random_state=None,
        show_plot=True,
        solver="cvxopt"
):
    """
    Support Vector Data Description (SVDD)
    solved via Quadratic Programming

    Parameters
    ----------
    n_sample : int
    random_state : int or None
    show_plot : bool
    solver : str (qp solver name)
    """

    if random_state is not None:
        np.random.seed(random_state)

    # ---------------------------------
    # Dataset generation
    # ---------------------------------
    dataset_x = np.concatenate([
        np.random.normal([8, 3], [1, 1], [n_sample - 3, 2]),
        np.random.normal([0, 3], [1, 1], [3, 2])
    ])

    # ---------------------------------
    # QP formulation
    # ---------------------------------
    P = 2 * (dataset_x @ dataset_x.T) + 1e-10 * np.eye(n_sample)
    q = -np.array([dataset_x[i].T @ dataset_x[i] for i in range(n_sample)])
    G = -np.eye(n_sample)
    h = np.zeros(n_sample)
    A = np.ones((1, n_sample))
    b = np.array([1.0])

    lam = solve_qp(P, q, G, h, A, b, solver=solver)

    # ---------------------------------
    # Compute center and radius
    # ---------------------------------
    center = lam @ dataset_x
    R = np.max(np.linalg.norm(dataset_x - center, axis=1))

    print("Center:", center)
    print("Radius:", R)

    # ---------------------------------
    # Visualization
    # ---------------------------------
    if show_plot:
        fig, ax = plt.subplots(1, 1)
        ax.axis('equal')

        sz = 20 + (lam - np.min(lam) + 1e-4) / np.max(lam) * 100
        ax.scatter(dataset_x[:, 0], dataset_x[:, 1], s=sz)

        ax.scatter(center[0], center[1],
                   s=300, marker='*', c='black')

        circ = matplotlib.patches.Circle(
            center, R, fill=False
        )
        ax.add_patch(circ)

        deg = 30
        rad = np.deg2rad(deg)

        ax.arrow(
            center[0], center[1],
            R * np.cos(rad),
            R * np.sin(rad),
            width=0.03,
            length_includes_head=True
        )

        plt.text(
            x=center[0] + 0.6 + 0.5 * R * np.cos(rad),
            y=center[1] + 0.6 + 0.5 * R * np.sin(rad),
            s='R',
            size=16
        )

        plt.title("SVDD via QP")
        plt.show()

    return {
        "lambda": lam,
        "center": center,
        "radius": R
    }


if __name__ == "__main__":
    run_svdd()