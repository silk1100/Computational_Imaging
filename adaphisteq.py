"""
Region-based (adaptive) histogram equalization.

1. Region growing: starting from seed pixels, a region absorbs 8-connected neighbours
   whose gray level is within `thresh` of the seed's gray level.
2. Histogram equalization is then applied separately inside each region, using only
   that region's histogram. Contrast is stretched locally, so a dark region is not
   flattened by the statistics of a bright one.

Histogram equalization maps gray level k to 255 * CDF(k), which makes the output
histogram as close to uniform as a discrete mapping allows.
"""
from collections import deque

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


def calculateCDF(pdf):
    """
    Cumulative distribution function of a 1D (256,) or per-channel (256, C) pdf.
    :param pdf: numpy.array - probability density function
    :return cdf: numpy.array - same shape as pdf
    """
    if pdf.ndim not in (1, 2):
        raise ValueError("PDF is passed with unrecognized dimensions")
    return np.cumsum(pdf, axis=0)


def regionGrowing(img, seeds=None, thresh=10, regionMaxSize=-1, regionMinSize=-1):
    """
    Grow one region per seed using breadth-first search over 8-connected neighbours.

    :param img: numpy.array - gray image
    :param seeds: list of (row, col) tuples - starting points
    :param thresh: float - a neighbour joins the region if |I(neighbour) - I(seed)| < thresh
    :param regionMaxSize: int - stop growing a region at this many pixels (<= 0 means no limit)
    :param regionMinSize: int - regions smaller than this are discarded
    :return list_of_regions, seg_img: list of regions (each a list of (r, c)),
                                      and an image where each region has its own gray level
    """
    if seeds is None:
        seeds = [(0, 0)]
    rows, cols = img.shape
    if regionMaxSize <= 0:
        regionMaxSize = rows * cols

    # labels[r, c] = 0 means "not in any region yet". A lookup in this array is O(1),
    # whereas searching through Python lists of points is O(number of points).
    labels = np.zeros((rows, cols), dtype=np.int32)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    list_of_regions = []

    for seed in seeds:
        r, c = seed
        if labels[r, c] != 0:          # seed already swallowed by an earlier region
            continue

        label = len(list_of_regions) + 1
        seed_gray = float(img[r, c])
        region = []
        queue = deque([(r, c)])
        labels[r, c] = label           # mark when queued, so a pixel is queued only once

        while queue and len(region) < regionMaxSize:
            cr, cc = queue.popleft()
            region.append((cr, cc))
            for dr, dc in offsets:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if labels[nr, nc] != 0:
                    continue
                if abs(float(img[nr, nc]) - seed_gray) < thresh:
                    labels[nr, nc] = label
                    queue.append((nr, nc))

        # Pixels queued but never visited (size limit reached) are released
        for qr, qc in queue:
            labels[qr, qc] = 0

        if len(region) >= regionMinSize:
            list_of_regions.append(region)
        else:
            for pr, pc in region:
                labels[pr, pc] = 0

    seg_img = np.zeros_like(img)
    gray_levels = np.linspace(50, 255, max(len(list_of_regions), 1))
    for ind, region in enumerate(list_of_regions):
        rr, cc = zip(*region)
        seg_img[rr, cc] = np.uint8(gray_levels[ind])

    return list_of_regions, seg_img


def imEqualize(img, listofRegions=None):
    """
    Histogram equalization.
    - Without regions: global equalization (per channel for a color image).
    - With regions: each region is equalized using its own histogram only;
      pixels outside every region keep their original value.

    :param img: numpy.array - uint8 image to be equalized
    :param listofRegions: list of regions, each a list of (r, c) points
    :return eqImg: numpy.array - equalized image
    """
    if not listofRegions:
        cdf = calculateCDF(calculatePDF(img))
        lut = np.round(cdf * 255).astype(np.uint8)    # look-up table: old level -> new level
        if img.ndim == 2:
            return lut[img]
        eqImg = np.empty_like(img)
        for ch in range(img.shape[2]):
            eqImg[:, :, ch] = lut[:, ch][img[:, :, ch]]
        return eqImg

    eqImg = np.copy(img)
    for region in listofRegions:
        rr, cc = map(np.array, zip(*region))
        values = img[rr, cc]
        cdf = calculateCDF(calculatePDF(values))
        eqImg[rr, cc] = np.round(cdf[values] * 255).astype(np.uint8)
    return eqImg


def main():
    img = cv2.imread('homeless.PNG')
    grayimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows, cols = grayimg.shape

    list_of_regions, seg_img = regionGrowing(grayimg,
                                             seeds=[(173, 82), (104, 124), (47, 94)],
                                             thresh=30,
                                             regionMinSize=200,
                                             regionMaxSize=int(2 * rows * cols / 3))
    eqimg = imEqualize(grayimg, list_of_regions)
    print(f'{len(list_of_regions)} regions kept, sizes: {[len(r) for r in list_of_regions]}')

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    axes[0].imshow(grayimg, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original image')
    axes[1].imshow(seg_img, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Region growing segmentation')
    axes[2].imshow(eqimg, cmap='gray', vmin=0, vmax=255)
    axes[2].set_title('Region-wise equalized image')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
