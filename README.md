# Computational Imaging from First Principles

Classic image-processing algorithms written **from scratch in NumPy** and checked against
OpenCV and SciPy. The goal is to understand each algorithm well enough to build it myself:
the statistics behind Otsu's threshold, the weighting in a bilateral filter, and the CDF
mapping in histogram equalization, not just calling `cv2.*`.

| Algorithm | Application | Validated against |
|---|---|---|
| [Otsu thresholding](#1-otsu-thresholding) | Lung segmentation in a chest CT | `cv2.threshold(..., THRESH_OTSU)`, same threshold (158) |
| [Region growing + region-wise histogram equalization](#2-region-growing--region-wise-histogram-equalization) | Local contrast enhancement | — |
| [Bilateral filter](#3-bilateral-filter) | Edge-preserving denoising of a brain MRI | `cv2.bilateralFilter`, mean difference 1.6 gray levels |
| [Multivariate Gaussian](#4-multivariate-gaussian) | The building block of the filters above | `scipy.stats.multivariate_normal`, `np.allclose` |

**Tech:** Python · NumPy · OpenCV · SciPy · Matplotlib

---

## 1. Otsu thresholding

[`Otsu.py`](Otsu.py)

![Otsu thresholding on a chest CT](assets/otsu.png)

Otsu's method picks the gray level `t` that best splits an image's histogram into two
classes. For every candidate `t` it computes the class probability `θ(t)`, the class means
`μ_f`, `μ_b` and the class variances, then minimises the **within-class variance**

$$\sigma_w^2(t) = \theta(t)\,\sigma_f^2(t) + (1-\theta(t))\,\sigma_b^2(t)$$

Because within-class plus between-class variance always equals the total variance, this is
the same as maximising the **between-class variance**. The right-hand plot shows both curves
crossing over and the optimum where `σ_w²` is lowest. On the chest CT, the threshold separates
the lung fields from the surrounding tissue. It matches OpenCV's threshold exactly.

## 2. Region growing + region-wise histogram equalization

[`adaphisteq.py`](adaphisteq.py)

![Region growing and region-wise equalization](assets/region_histeq.png)

**Region growing.** From each seed pixel, a breadth-first search absorbs 8-connected
neighbours whose intensity is within a threshold of the seed's. A label array marks visited
pixels in O(1), so the search touches each pixel once. Regions below a minimum size are
discarded.

**Histogram equalization** maps each gray level `k` to `255 · CDF(k)`, which spreads the
intensities towards a uniform histogram. Here it is applied **inside each region separately**,
using only that region's histogram, so each region's contrast is stretched by its own
statistics instead of the whole image's.

## 3. Bilateral filter

[`bilateralFilt.py`](bilateralFilt.py)

![Bilateral filter vs OpenCV](assets/bilateral.png)

A bilateral filter is a weighted average whose weights depend on two things:

$$w(p,q) = \exp\!\Big(-\frac{\lVert p-q\rVert^2}{2\sigma_s^2}\Big)\cdot\exp\!\Big(-\frac{(I_p-I_q)^2}{2\sigma_r^2}\Big)$$

The **spatial** term favours nearby pixels, like a Gaussian blur. The **range** term favours
pixels of similar intensity, so pixels on the other side of an edge contribute almost
nothing. Noise is smoothed while anatomical edges stay sharp.

The implementation is vectorized: it loops over the 81 offsets of a 9×9 window and processes
the whole image at once for each offset, instead of looping over every pixel. Borders are
handled with reflect-padding.

## 4. Multivariate Gaussian

[`main.py`](main.py), [`doodle.py`](doodle.py)

![Bivariate Gaussian surface](assets/gaussian_3d.png)

Evaluates

$$p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^n\det\Sigma}}\exp\!\Big(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\Big)$$

on a grid, with the Mahalanobis term computed for every point in one `np.einsum` call.
`main.py` runs two checks: the density matches SciPy, and with zero correlation the 2D
Gaussian equals the outer product of two 1D Gaussians (separability, the property that
makes Gaussian blurs fast). `doodle.py` generalizes to `n` variables.

---

## Getting started

```bash
git clone https://github.com/silk1100/Computational_Imaging.git
cd Computational_Imaging
pip install -r requirements.txt

python Otsu.py           # Otsu thresholding
python adaphisteq.py     # region growing + region-wise equalization
python bilateralFilt.py  # bilateral filter vs OpenCV
python main.py           # bivariate Gaussian + checks
python doodle.py         # n-variable Gaussian
```

Run the scripts from the repository root: the sample images are loaded by relative path.

## Repository structure

```
├── Otsu.py             # Otsu thresholding
├── adaphisteq.py       # region growing + region-wise histogram equalization
├── bilateralFilt.py    # bilateral filter
├── main.py             # bivariate Gaussian, validated against SciPy
├── doodle.py           # n-variable Gaussian
├── assets/             # figures used in this README
├── *.png / *.jpg       # sample images (chest CT, brain MRI, photographs)
└── requirements.txt
```

## References

- N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," *IEEE Trans. Systems, Man, and Cybernetics*, 1979.
- C. Tomasi and R. Manduchi, "Bilateral Filtering for Gray and Color Images," *ICCV*, 1998.
- R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, Pearson.
