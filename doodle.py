"""
Multivariate Gaussian for any number of variables, plotted as a 3D surface for 2 variables.

    p(x) = exp(-0.5 (x - mu)^T Sigma^-1 (x - mu)) / sqrt((2 pi)^n det Sigma)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import style


def createGrid(xrange=(-5, 5), yrange=(-5, 5), res=(0.1, 0.1)):
    xs = np.arange(xrange[0], xrange[1] + res[0], res[0])
    ys = np.arange(yrange[0], yrange[1] + res[1], res[1])
    return np.meshgrid(xs, ys)


def stack2Dto3D(X, Y):
    """Stack two (H, W) grids into one (H, W, 2) array of points."""
    return np.stack([X, Y], axis=-1)


def multiVariateGauss(meus, stds, rho=0.0, stackedPos=None):
    """
    :param meus: list of n means
    :param stds: list of n standard deviations
    :param rho: correlation coefficient used for every pair of variables
                (the covariance must stay positive definite, e.g. -1/(n-1) < rho < 1)
    :param stackedPos: numpy.array (..., n) - points at which to evaluate the density
    :return e: numpy.array (...) - density at every point
    """
    n_vars = len(meus)
    assert len(stds) == n_vars
    assert stackedPos.shape[-1] == n_vars

    stds = np.asarray(stds, dtype=np.float64)
    corr = np.full((n_vars, n_vars), rho)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(stds, stds)       # Sigma_ij = rho_ij * s_i * s_j
    if np.any(np.linalg.eigvalsh(cov) <= 0):
        raise ValueError("Covariance is not positive definite for this rho")

    d = stackedPos - np.asarray(meus)
    mahal = np.einsum('...i,ij,...j->...', d, np.linalg.inv(cov), d)
    const = 1.0 / np.sqrt((2 * np.pi) ** n_vars * np.linalg.det(cov))
    return const * np.exp(-0.5 * mahal)


def plot3D(X, Y, values):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(X, Y, values, cmap='jet')
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Density')
    plt.show()


def main():
    style.use('Solarize_Light2')
    X, Y = createGrid((-5, 5), (-5, 5), (0.05, 0.05))
    z = stack2Dto3D(X, Y)
    e = multiVariateGauss([0, 0], [1, 3], 0.0, z)
    plot3D(X, Y, e)


if __name__ == '__main__':
    main()
