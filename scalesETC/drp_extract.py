"""Cube extraction as the SCALES DRP does it, for the ETC's DRP-grid mode (SCALES(..., drp=True)).

Copied from SCALES-DRP scalesdrp/primitives/scales_basic.py (optimal_extract_horne and
solve_weighted_lsq_per_lenslet), trimmed to what the ETC needs, so the ETC does not depend on the
scalesdrp package. Keep them in step with the DRP if its extraction changes.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr


def load_cube_shape(path):
    """cube_shape (nlam, ny, nx) stored in a DRP-format matrix .npz (sb.save_rectmat), or None."""
    with np.load(path) as z:
        return tuple(int(n) for n in z['cube_shape']) if 'cube_shape' in z.files else None


def optimal_extract_horne(R_matrix, data_image, sigma_image):
    """Horne optimal extraction (DRP scales_basic.optimal_extract_horne).

    R_matrix: (N_cube, N_det) profiles, one unit-sum row per cube voxel.
    F_k = sum_i P_ki d_i / s_i^2 / sum_i P_ki^2 / s_i^2;  sigma_F,k = 1 / sqrt(sum_i P_ki^2 / s_i^2).
    Returns (flux_vector, error_vector), NaN for voxels with no usable pixels.
    """
    d = np.asarray(data_image, dtype=np.float64).ravel()
    s = np.asarray(sigma_image, dtype=np.float64).ravel()
    if R_matrix.shape[1] != d.size:
        raise ValueError(f'R_matrix has {R_matrix.shape[1]} detector pixels, data has {d.size}')
    valid = np.isfinite(d) & np.isfinite(s) & (s > 0)
    ivar = np.zeros_like(s)
    ivar[valid] = 1.0 / s[valid] ** 2
    num = np.asarray(R_matrix @ (np.where(valid, d, 0.0) * ivar)).ravel()
    den = np.asarray(R_matrix.multiply(R_matrix) @ ivar).ravel()
    flux = np.full(den.shape, np.nan)
    err = np.full(den.shape, np.nan)
    good = np.isfinite(den) & (den > 0)
    flux[good] = num[good] / den[good]
    err[good] = 1.0 / np.sqrt(den[good])
    return flux, err


def solve_weighted_lsq_per_lenslet(R_matrix, data_vector, variance_vector, A_guess, flux_shape_3d,
                                   fill_value=0.0, tolerance=1e-10, maxiter=100000):
    """Weighted linear least squares, one lenslet at a time (DRP scales_basic.solve_weighted_lsq_per_lenslet).

    R_matrix: (N_det, N_cube) model (the DRP's C2 rectmat), columns x + y*nx + lam*nx*ny.
    variance_vector: total per-pixel variance. A_guess: warm start (e.g. Horne fluxes) or None.
    Returns the best-fit amplitudes (N_cube,).
    """
    nlam, ny, nx = flux_shape_3d
    if R_matrix.shape[1] != nlam * ny * nx:
        raise ValueError(f'R_matrix has {R_matrix.shape[1]} columns, cube shape {flux_shape_3d}')
    d = np.asarray(data_vector, dtype=np.float64).ravel()
    var = np.asarray(variance_vector, dtype=np.float64).ravel()
    good = np.isfinite(d) & np.isfinite(var) & (var > 0)
    w_all = np.zeros_like(var)
    w_all[good] = 1.0 / np.sqrt(var[good])
    R_csc = R_matrix.tocsc()
    guess = None if A_guess is None else np.nan_to_num(np.asarray(A_guess, float)).reshape(flux_shape_3d)
    cube = np.full(flux_shape_3d, fill_value, dtype=np.float64)
    offs = np.arange(nlam) * (nx * ny)
    for yy in range(ny):
        for xx in range(nx):
            cols = xx + yy * nx + offs
            R_cut = R_csc[:, cols]
            rows = np.unique(R_cut.indices)
            rows = rows[good[rows]]
            if len(rows) == 0:
                continue
            try:
                w = w_all[rows]
                x0 = guess[:, yy, xx] if guess is not None else None
                x = lsmr(sp.diags(w) @ R_cut.tocsr()[rows], d[rows] * w, x0=x0,
                         atol=tolerance, btol=tolerance, maxiter=maxiter)[0]
                cube[:, yy, xx] = x
            except Exception:
                pass
    return cube.ravel()
