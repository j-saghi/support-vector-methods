# SVR.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from scipy.optimize import linprog


def run_svr(n_sample=40, eps=0.3, noise=6.0):

    n_feature = 1

    dataset_x, dataset_y = make_regression(
        n_samples=n_sample,
        n_features=n_feature,
        n_informative=n_feature,
        n_targets=1,
        noise=noise,
        random_state=None
    )

    dataset_y = dataset_y / 20

    fig, axs = plt.subplots(1, 2, sharex=True, layout='tight', figsize=(9, 5))
    axs[0].axis('equal')
    axs[1].axis('equal')
    axs[0].scatter(dataset_x[:, 0], dataset_y)

    c = np.concatenate([
        np.repeat(1, repeats=n_sample),
        np.repeat(0, repeats=n_feature),
        np.array([0])
    ])

    A_ub1 = np.eye(n_sample, n_sample+n_feature+1)*(-1)

    A_ub2 = np.concatenate([
        np.eye(n_sample)*(-1),
        dataset_x,
        np.full([n_sample, 1], 1)
    ], axis=1)

    A_ub3 = np.concatenate([
        np.eye(n_sample)*(-1),
        -dataset_x,
        np.full([n_sample, 1], -1)
    ], axis=1)

    A_ub = np.concatenate([A_ub1, A_ub2, A_ub3], axis=0)

    b_ub = np.concatenate([
        np.full(n_sample, 0),
        dataset_y+eps,
        -dataset_y+eps
    ], axis=0)

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub)

    w = res.get('x')[n_sample:]

    axs[1].scatter(dataset_x[:, 0], dataset_y,
                   s=res.get('x')[:n_sample]*160+15)

    x = np.arange(np.min(dataset_x), np.max(dataset_x), 0.1)
    y = np.array([w[0]*i+w[-1] for i in x])
    axs[1].plot(x, y)
    axs[1].fill_between(x, y-eps, y+eps, alpha=0.4)

    plt.show()


if __name__ == "__main__":
    run_svr()