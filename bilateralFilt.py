"""
Bilateral filter, implemented from first principles.

Each output pixel is a weighted average of its neighbourhood, where the weight of
neighbour q for centre pixel p is the product of two Gaussians:

    w(p, q) = G_spatial(||p - q||; sigmaS) * G_range(|I(p) - I(q)|; sigmaR)

The spatial term favours nearby pixels (like a normal Gaussian blur). The range term
favours pixels with similar intensity, so pixels across an edge get almost no weight:
noise is smoothed while edges stay sharp.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt


def calculateGauss(sq_dist, sigma):
    """
    Unnormalized Gaussian of a SQUARED distance: exp(-d^2 / (2 sigma^2)).
    The normalizing constant is omitted because it cancels when the weights are
    divided by their sum.
    """
    return np.exp(-0.5 * sq_dist / (sigma * sigma))


def imbilat(img, size, sigmaS, sigmaR):
    """
    :param img: numpy.array - gray image (a color image is converted to gray)
    :param size: (int, int) - odd window size (rows, cols)
    :param sigmaS: float - spatial standard deviation, in pixels
    :param sigmaR: float - range standard deviation, in gray levels
    :return filt_img: numpy.array (float64) - filtered image, same size as img
    """
    wr, wc = size
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dimg = img.astype(np.float64)
    rows, cols = dimg.shape
    hr, hc = wr // 2, wc // 2

    # Reflect-pad so border pixels also get a full window
    padded = np.pad(dimg, ((hr, hr), (hc, hc)), mode='reflect')

    # Instead of looping over every pixel and building its window, loop over the
    # (small) set of window offsets and process the whole image at once for each.
    num = np.zeros_like(dimg)
    den = np.zeros_like(dimg)
    for dr in range(-hr, hr + 1):
        for dc in range(-hc, hc + 1):
            neighbour = padded[hr + dr:hr + dr + rows, hc + dc:hc + dc + cols]
            w = calculateGauss(dr * dr + dc * dc, sigmaS) * \
                calculateGauss((neighbour - dimg) ** 2, sigmaR)
            num += w * neighbour
            den += w

    return num / den


def main():
    im = cv2.imread('brain-MRI.jpg')
    img = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))

    fil = imbilat(img, (9, 9), sigmaS=75, sigmaR=75)
    imfil = cv2.bilateralFilter(src=img, d=9, sigmaColor=75, sigmaSpace=75)
    diff = np.abs(fil - imfil.astype(np.float64))
    print(f'Mean absolute difference vs OpenCV: {diff.mean():.2f} gray levels')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original image')
    axes[1].imshow(np.clip(fil, 0, 255).astype(np.uint8), cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Our bilateral filter')
    axes[2].imshow(imfil, cmap='gray', vmin=0, vmax=255)
    axes[2].set_title('OpenCV bilateralFilter')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
