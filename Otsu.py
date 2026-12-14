"""
Otsu thresholding, implemented from first principles.

For every candidate threshold t, the histogram is split into a foreground class
(gray levels 0..t) and a background class (t+1..255). Otsu's optimal threshold is
the one that minimises the weighted within-class variance

    sigma_w^2(t) = theta(t) * sigma_f^2(t) + (1 - theta(t)) * sigma_b^2(t)

which is equivalent to maximising the between-class variance

    sigma_B^2(t) = theta(t) * (mu_f - mu)^2 + (1 - theta(t)) * (mu - mu_b)^2

because sigma_w^2 + sigma_B^2 = total variance, a constant.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt


def calculatePDF(img):
    """
    Calculate the normalized histogram (probability of each gray level) of an 8-bit image.
    :param img: numpy.array - uint8 image, gray (H, W) or color (H, W, 3)
    :return h: numpy.array - shape (256,) for a gray image, (256, 3) for a color image
    """
    if img.ndim == 3:
        h = np.stack([np.bincount(img[:, :, ch].ravel(), minlength=256)
                      for ch in range(img.shape[2])], axis=1).astype(np.float64)
        return h / h.sum(axis=0, keepdims=True)

    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    return h / h.sum()


def calculateUfUbTheta(pdf, t, u):
    """
    Class probability and class means for threshold t.
    :return uf, ub, theta: foreground mean, background mean, foreground probability
    """
    levels = np.arange(t + 1)
    theta = pdf[:t + 1].sum()
    ut = (levels * pdf[:t + 1]).sum()   # first moment of the foreground class
    uf = ut / theta
    ub = (u - ut) / (1 - theta)
    return uf, ub, theta


def calculateSfSb(pdf, t, theta, uf, ub):
    """Variance of the foreground and background classes for threshold t."""
    levels = np.arange(len(pdf))
    Sf = (((levels[:t + 1] - uf) ** 2) * pdf[:t + 1]).sum() / theta
    Sb = (((levels[t + 1:] - ub) ** 2) * pdf[t + 1:]).sum() / (1 - theta)
    return Sf, Sb


def calculateSwSb(u, uf, ub, Sf, Sb, theta):
    """Within-class and between-class variance."""
    Sw = theta * Sf + (1 - theta) * Sb
    SB = theta * (uf - u) ** 2 + (1 - theta) * (u - ub) ** 2
    return Sw, SB


def otsuThresh_toptim_SWs_SBs(img):
    """
    :param img: numpy.array - uint8 gray image
    :return toptim, sws, sbs: optimal threshold, within- and between-class variance for every t
    """
    h = calculatePDF(img)
    u = (np.arange(256) * h).sum()      # global mean, computed from the same pdf
    sws = np.full(256, np.nan)
    sbs = np.full(256, np.nan)

    for t in range(256):
        theta = h[:t + 1].sum()
        # One class is empty: the split is meaningless, so skip it instead of dividing by 0
        if theta <= 0 or theta >= 1:
            continue
        uf, ub, theta = calculateUfUbTheta(h, t, u)
        Sf, Sb = calculateSfSb(h, t, theta, uf, ub)
        sws[t], sbs[t] = calculateSwSb(u, uf, ub, Sf, Sb, theta)

    toptim = int(np.nanargmin(sws))
    return toptim, sws, sbs


def main():
    img = cv2.imread('Chest_CT_IM.png')
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    toptim, sws, sbs = otsuThresh_toptim_SWs_SBs(img)
    bin_img = np.where(img > toptim, 255, 0).astype(np.uint8)

    # Sanity check against OpenCV's implementation
    cv_t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f'Our threshold: {toptim} | OpenCV threshold: {int(cv_t)}')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original image')
    axes[1].imshow(bin_img, cmap='gray')
    axes[1].set_title(f'Otsu binarized (t = {toptim})')
    axes[2].plot(sws, label='Within-class variance', c='r')
    axes[2].plot(sbs, label='Between-class variance')
    axes[2].axvline(toptim, c='y', label='Optimum threshold')
    axes[2].set_xlabel('Threshold t')
    axes[2].legend(loc='best')
    for ax in axes[:2]:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
