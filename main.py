"""
2D Gaussian distributions, built two ways and checked against SciPy.

1. Full bivariate Gaussian:
       p(x) = exp(-0.5 (x - mu)^T Sigma^-1 (x - mu)) / (2 pi sqrt(det Sigma))
   with Sigma = [[sx^2, rho sx sy], [rho sx sy, sy^2]].
2. Separable Gaussian: when rho = 0 the 2D density is the outer product of two
   1D Gaussians, p(x, y) = p(x) p(y).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal, norm


def myMultiVariateGauss(means=(0, 0), stds=(1, 1), steps=(0.01, 0.01), rho=0.0, size=(10, 10)):
    """
    Evaluate a bivariate Gaussian on a grid centred on the origin.

    :param means: (mu_x, mu_y)
    :param stds: (sigma_x, sigma_y)
    :param steps: grid resolution along x and y
    :param rho: correlation coefficient, must satisfy -1 < rho < 1
                (rho = +-1 makes the covariance singular, so the density is undefined)
    :param size: (width, height) of the grid
    :return X, Y, e: grid coordinates and the density on the grid
    """
    if not -1 < rho < 1:
        raise ValueError("rho must be strictly between -1 and 1")
    mux, muy = means
    sx, sy = stds
    cov = np.array([[sx ** 2, rho * sx * sy],
                    [rho * sx * sy, sy ** 2]])

    xs = np.arange(-size[0] / 2, size[0] / 2 + steps[0], steps[0])
    ys = np.arange(-size[1] / 2, size[1] / 2 + steps[1], steps[1])
    X, Y = np.meshgrid(xs, ys)

    # d has shape (H, W, 2): the vector (x - mu) at every grid point
    d = np.stack([X - mux, Y - muy], axis=-1)
    # Mahalanobis distance d^T Sigma^-1 d at every point, without a Python loop
    mahal = np.einsum('...i,ij,...j->...', d, np.linalg.inv(cov), d)
    const = 1.0 / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
    e = const * np.exp(-0.5 * mahal)
    return X, Y, e


def gauss2Dfrom1D(m, s, lower_upper_limit=(-5, 5), npoints=100):
    """
    Separable 2D Gaussian: outer product of the same 1D Gaussian pdf along x and y.
    """
    xs = np.linspace(lower_upper_limit[0], lower_upper_limit[1], npoints)
    X, Y = np.meshgrid(xs, xs)
    g1 = norm.pdf(xs, loc=m, scale=s)
    return X, Y, np.outer(g1, g1)


def main():
    mux, muy, sx, sy, rho = 1, 2, 2, 5, 0.6

    X, Y, e = myMultiVariateGauss([mux, muy], [sx, sy], [0.05, 0.05], rho, (20, 30))

    # Check 1: our full bivariate Gaussian matches SciPy
    ref = multivariate_normal(mean=[mux, muy],
                              cov=[[sx ** 2, rho * sx * sy], [rho * sx * sy, sy ** 2]])
    assert np.allclose(e, ref.pdf(np.dstack([X, Y])))

    # Check 2: with rho = 0, the full Gaussian equals the separable outer product
    Xs, Ys, g2d = gauss2Dfrom1D(mux, sx, (-5, 5), 101)
    _, _, e0 = myMultiVariateGauss([mux, mux], [sx, sx], [0.1, 0.1], 0.0, (10, 10))
    assert np.allclose(g2d, e0)
    print('Both checks passed.')

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(X, Y, e, cmap='jet')
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Density')
    ax.set_title(f'Bivariate Gaussian, mu=({mux}, {muy}), sigma=({sx}, {sy}), rho={rho}')
    plt.show()


if __name__ == '__main__':
    main()
