"""
Targets S_t(q) for reciprocal-space optimizations, made from images of the k-plane.

A target is the structure factor S_t(q) that the optimized distribution should reach inside the region of interest
(ROI). ``Optimization`` expects it as a grid ``[KX, KY, S_t]`` on *exactly* the k-grid returned by
``PointDistribution.Sk_jax_custom(kmax=Qmax)``; ``Optimization.build_roi`` reads the target values through the same
grid indices.

Contents
--------
image_intensity          grey value of an image in [0, 1] (transparency laid over white)
image_alpha              opacity (alpha channel) of an image in [0, 1]
target_grid_from_image   image of the k-plane -> target grid for ``Optimization(Target=...)``
target_from_image        image of the k-plane -> target values at arbitrary k-vectors
q_limit                  limit Q = factor * 2 pi / d_mean for the structures of a target
centrosymmetry_error     how far an image is from point symmetry I(q) = I(-q)

Transparency: with ``transparent="white"`` (default) transparent pixels count as white. With
``transparent="unset"`` they are *not prescribed*: the target holds NaN there, and ``build_roi`` leaves these
k-vectors out of the ROI. Only pixels with opacity >= ``alpha_min`` are set; their value comes from the colour
alone: white -> S_max, black -> S_min (default in this mode).

Image convention: the image shows the k-plane. The image centre is q = 0, the left/right edge is
q_x = -q_max/+q_max, the *top* edge is q_y = +q_max (image row 0 = top).
"""
import numpy as np
from scipy.ndimage import map_coordinates

__all__ = ["image_intensity", "image_alpha", "target_grid_from_image", "target_from_image", "q_limit",
           "centrosymmetry_error"]


_LUMA = np.array([0.299, 0.587, 0.114])           # luminance from RGB (ITU-R 601)


def _load(image):
    """Load an image as a float array in [0, 1] (path, file-like or array)."""
    if isinstance(image, np.ndarray):
        img = np.asarray(image, float)
    else:
        import matplotlib.image as mpimg            # only needed here
        img = np.asarray(mpimg.imread(image), float)
    return img / 255.0 if img.max() > 1.0 else img  # 8-bit images (e.g. JPEG) -> [0, 1]


def image_intensity(image, dark_is_high=True):
    """Grey value of an image in [0, 1].

    Parameters
    ----------
    image : str | Path | file-like | ndarray (H, W) or (H, W, 3|4)
        Image file or an already loaded image.
    dark_is_high : bool
        True: dark pixels -> 1 (high S). False: bright pixels -> 1.

    Transparency is laid over white. A black drawing on a transparent background (information only in the
    alpha channel) therefore gives intensity = alpha.
    """
    img = _load(image)
    if img.ndim == 3:
        rgb = img[..., :3]
        if img.shape[2] == 4:                       # alpha channel: colour over white
            alpha = img[..., 3:4]
            rgb = alpha * rgb + (1 - alpha)
        lum = rgb @ _LUMA
    else:
        lum = img
    return 1.0 - lum if dark_is_high else lum


def image_alpha(image):
    """Opacity in [0, 1] (1 = opaque). Images without an alpha channel are opaque everywhere."""
    img = _load(image)
    return img[..., 3] if (img.ndim == 3 and img.shape[2] == 4) else np.ones(img.shape[:2])


def _color_intensity(image, dark_is_high):
    """Grey value from the colour alone, ignoring transparency (for transparent='unset')."""
    img = _load(image)
    lum = img[..., :3] @ _LUMA if img.ndim == 3 else img
    return 1.0 - lum if dark_is_high else lum


def _values(image, qx, qy, q_max, q_max_y, S_min, S_max, dark_is_high, outside, transparent, alpha_min):
    """Target values at (qx, qy); with transparent='unset' NaN where the image is not opaque (also outside it).

    dark_is_high=None picks the default of the mode: 'white' -> dark = S_max, 'unset' -> white = S_max, black = S_min.
    """
    if dark_is_high is None:
        dark_is_high = (transparent == "white")
    if transparent == "white":
        I = _sample_image(image_intensity(image, dark_is_high), qx, qy, q_max, q_max_y, outside)
        return S_min + (S_max - S_min) * I
    if transparent != "unset":
        raise ValueError("transparent must be 'white' or 'unset'")
    I = _sample_image(_color_intensity(image, dark_is_high), qx, qy, q_max, q_max_y, 0.0)
    a = _sample_image(image_alpha(image), qx, qy, q_max, q_max_y, 0.0)   # outside the image: not set
    return np.where(a >= alpha_min, S_min + (S_max - S_min) * I, np.nan)


def _sample_image(intensity, qx, qy, q_max, q_max_y, outside):
    """Read the image bilinearly at the points (qx, qy). Outside the image: ``outside``
    ('nearest' = continue the edge pixels, or a number)."""
    H, W = intensity.shape
    col = (qx + q_max) / (2 * q_max) * W - 0.5           # q_x -> column (pixel centres)
    row = (q_max_y - qy) / (2 * q_max_y) * H - 0.5       # q_y -> row, row 0 = top = +q_y
    if outside == "nearest":
        return map_coordinates(intensity, [row, col], order=1, mode="nearest")
    return map_coordinates(intensity, [row, col], order=1, mode="constant", cval=float(outside))


def target_grid_from_image(image, KX=None, KY=None, q_max=None, q_max_y=None, S_min=0.0, S_max=2.0,
                           dark_is_high=None, outside=0.0, transparent="white", alpha_min=0.5, dist=None, Qmax=None):
    """Target grid S_t(KX, KY) from an image of the k-plane, for ``Optimization(Target=...)``.

    Parameters
    ----------
    image : as in :func:`image_intensity`
    KX, KY : ndarray, optional
        k-grid from ``dist.Sk_jax_custom(kmax=Qmax)``. The same ``Qmax`` must go to
        ``Optimization(..., Qmax=Qmax)``, otherwise the indices do not match.
    dist, Qmax : PointDistribution, float, optional
        Instead of KX, KY: build the grid from ``dist`` and ``Qmax`` (without weights).
    q_max, q_max_y : float
        The image covers [-q_max, q_max] x [-q_max_y, q_max_y] (q_max_y = q_max if None).
    S_min, S_max : float
        Grey value 0 -> S_min, grey value 1 -> S_max.
    dark_is_high : bool | None
        None (default): with transparent='white' dark -> S_max, with 'unset' white -> S_max (black -> S_min).
    outside : float | 'nearest'
        Grey value outside the image (default 0, i.e. S_min); with transparent='unset' outside is not set.
    transparent : 'white' | 'unset'
        'unset': transparent pixels (opacity < alpha_min) are not prescribed (NaN in the target).

    Returns
    -------
    ndarray (3, ...) : ``[KX, KY, S_t]``, usable directly as ``Target``.
    """
    if KX is None or KY is None:
        if dist is None or Qmax is None:
            raise ValueError("give either KX and KY, or dist and Qmax")
        from tostada.PointDistribution import PointDistribution
        plain = PointDistribution(np.asarray(dist.positions), dist.diameter, dist.BoxSize)   # grid without weights
        KX, KY, _ = np.asarray(plain.Sk_jax_custom(kmax=Qmax, batch_size_fac=1))
    if q_max is None:
        raise ValueError("q_max is required")
    q_max_y = q_max if q_max_y is None else q_max_y
    values = _values(image, np.asarray(KX), np.asarray(KY), q_max, q_max_y, S_min, S_max, dark_is_high,
                     outside, transparent, alpha_min)
    return np.stack([KX, KY, values])


def target_from_image(image, kvecs, q_max, q_max_y=None, S_min=0.0, S_max=1.0,
                      dark_is_high=None, outside="nearest", transparent="white", alpha_min=0.5):
    """Target values T(q) at individual k-vectors (M, 2) from an image of the k-plane.

    Same mapping as :func:`target_grid_from_image`, but at a list of k-vectors instead of on a grid.
    """
    q_max_y = q_max if q_max_y is None else q_max_y
    kv = np.asarray(kvecs)
    return _values(image, kv[:, 0], kv[:, 1], q_max, q_max_y, S_min, S_max, dark_is_high, outside,
                   transparent, alpha_min)


def q_limit(dmean, factor=0.7):
    """Limit for the structures of a target: Q = factor * 2 pi / d_mean.

    2 pi / d_mean lies near the first maximum of S(q). Below it S can be shaped freely; above it the minimum
    distance mostly determines the pattern. At density 1, d_mean = 1 and Q = 4.40.
    """
    return factor * 2 * np.pi / float(dmean)


def centrosymmetry_error(intensity):
    """Mean relative deviation from point symmetry: mean|I - I_180deg| / mean(I).

    0 = exactly point-symmetric. Without weights (or with real ones) S(-q) = S(q) always holds; a target with a
    large error is then not reachable. Anti-aliasing gives a few percent.
    """
    I = np.asarray(intensity, float)
    return float(np.abs(I - I[::-1, ::-1]).mean() / I.mean())
