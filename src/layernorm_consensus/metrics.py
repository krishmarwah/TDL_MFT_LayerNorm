"""Finite-depth observables on unit-coordinate tokens, with strict tolerances."""
import numpy as np

LABELS = {0:"principal", 1:"opposite", 2:"unresolved", 3:"nonprincipal agreement",
          4:"exact antipodal fixed", 5:"rank-one fixed (nonantipodal)"}


def terminal_errors(u, principal=None):
    if principal is None:
        principal = np.eye(u.shape[-1])[0]
    plus = np.linalg.norm(u-principal, axis=-1).max(axis=1)
    minus = np.linalg.norm(u+principal, axis=-1).max(axis=1)
    return np.minimum(plus, minus), np.linalg.norm(u.mean(axis=1), axis=-1)


def classify(u, tolerance=1e-5, principal=None, other_agreement=False):
    p, o = terminal_errors(u, principal)
    labels = np.full(len(u), 2, dtype=np.int8)
    if other_agreement:
        labels[np.linalg.norm(u[:,0]-u[:,1], axis=-1) < tolerance] = 3
    labels[o < tolerance] = 1
    labels[p < tolerance] = 0
    return labels


def wilson(k, n):
    """Per-condition two-sided 95% Wilson interval, including zero counts."""
    z = 1.959963984540054
    p = np.asarray(k)/n
    den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half, center+half
