"""Reflectance and burn indices. Masked pixels are NaN."""

import numpy as np


def reflectance(values: np.ndarray, scale: float, offset: float, nodata: float) -> np.ndarray:
    """Surface reflectance. Slightly negative values, an artefact of dark pixels, become 0."""
    out = np.clip(values.astype("float32") * scale + offset, 0, None)
    out[values == nodata] = np.nan
    return out


def nbr(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    total = nir + swir
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, (nir - swir) / total, np.nan)


def dnbr(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Positive where vegetation was lost."""
    return before - after
