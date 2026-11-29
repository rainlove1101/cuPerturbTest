"""Conservative tail ordering for scores assembled in different reduction orders."""
from importlib.resources import files
import numpy as np

CUDA_RADIUS = files(__package__).joinpath("score_comparison.h").read_text(encoding="ascii")

def component_errors(a, w, D):
    """Bound absolute rounding error using sums over all eligible cells.

    Each selected subtotal has at most N terms. The projection sums q squared
    coordinates. The safety factor covers both subtotal and final arithmetic.
    Inputs are finite float64, and the public score entry points check denominators.
    """
    genes, cells = a.shape
    q = D.shape[1]
    factor = 32.0 * (cells + q + 8) * np.finfo(np.float64).eps
    numerator = np.empty(genes)
    denominator = np.empty(genes)
    for g in range(genes):
        numerator[g] = factor * np.sum(np.abs(a[g]))
        coord_norms = [np.sum(np.abs(row)) for row in D[g]]
        denominator[g] = factor * (np.sum(np.abs(w[g])) + np.dot(coord_norms, coord_norms))
    return numerator, denominator

def radius(xp, score, den, num_error, den_error):
    lower = den - den_error
    safe = xp.where(lower > 0, lower, 1.0)
    value = num_error / xp.sqrt(safe) + xp.abs(score) * (
        den_error / safe + 8 * np.finfo(np.float64).eps)
    return xp.where(lower > 0, value, xp.inf)

def reference_rows(a, w, D, scores, denominators, gene_index=None):
    num_error, den_error = component_errors(a, w, D)
    if gene_index is not None:
        num_error, den_error = num_error[gene_index], den_error[gene_index]
    obs_radius = radius(np, scores, denominators, num_error, den_error)
    # Rows are the observed score, its radius, and the two draw error bounds.
    return np.stack((scores, obs_radius, num_error, den_error))
