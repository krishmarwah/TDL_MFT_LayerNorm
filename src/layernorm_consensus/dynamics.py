"""State shape is (batch, tokens, features); matrices act on row tokens by A.T."""
import numpy as np

E = np.ones(3, dtype=np.float64) / np.sqrt(3)
P = np.array([1., -1., 0.]) / np.sqrt(2)
Q_AXIS = np.array([1., 1., -2.]) / np.sqrt(6)
Q = np.column_stack((P, Q_AXIS))
BOUNDARY = float(np.rad2deg(np.arccos(1 / np.sqrt(3))))
ETA = 0.1


def state(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite batch x tokens x features, got {x.shape}")
    return x


def normalize(x, epsilon=0., context="normalization"):
    """Last-axis Euclidean normalization with explicit epsilon (no hidden floor)."""
    x = state(x)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    denominator = np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + epsilon)
    if np.any(denominator == 0):
        where = np.argwhere(denominator[..., 0] == 0)[:5].tolist()
        raise ValueError(f"Undefined ideal normalization in {context}; batch/token indices {where}")
    result = x / denominator
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Nonfinite output in {context}")
    return result


def center(x):
    """Subtract each token's feature mean, preserving all axes."""
    x = state(x)
    return x - x.mean(axis=-1, keepdims=True)


def spectrum(degrees, exact_boundary=False):
    """Degrees enter here; exact boundary explicitly returns diag(3,0)."""
    if not np.isfinite(degrees) or not 0 <= degrees <= 90:
        raise ValueError("angle must be finite and in [0,90] degrees")
    if exact_boundary and not np.isclose(degrees, BOUNDARY, rtol=0, atol=1e-12):
        raise ValueError("exact_boundary requires omega_star")
    omega = np.deg2rad(degrees)
    a = np.cos(omega)*Q_AXIS + np.sin(omega)*E
    b = -np.sin(omega)*Q_AXIS + np.cos(omega)*E
    f = 3*np.outer(P,P) + 2*np.outer(a,a) - np.outer(b,b)
    kappa = 0. if exact_boundary else float(3*np.cos(omega)**2 - 1)
    reduced = np.diag([3., kappa])
    if not np.allclose(Q.T @ f @ Q, reduced, rtol=0, atol=3e-15):
        raise AssertionError("Compression disagrees with analytic spectrum")
    return f, reduced


def residual(x, matrix, eta=ETA):
    x = state(x)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (x.shape[-1],)*2 or not np.isfinite(matrix).all():
        raise ValueError("matrix must be finite and match feature dimension")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    return x + eta * (x.mean(axis=1, keepdims=True) @ matrix.T)


def reduced_step(u, matrix, eta=ETA, epsilon=0.):
    return normalize(residual(u, matrix, eta), epsilon, "reduced residual")


def ambient_l2_step(x, matrix, eta=ETA):
    return normalize(residual(x, matrix, eta), context="ambient L2 residual")


def physical_layernorm_step(x, matrix, eta=ETA, epsilon=0.):
    """Physical LayerNorm with population variance (divisor d), gain 1, bias 0."""
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    c = center(residual(x, matrix, eta))
    denom = np.sqrt(np.mean(c*c, axis=-1, keepdims=True) + epsilon)
    if np.any(denom == 0):
        raise ValueError("Undefined ideal physical LayerNorm; zero centered residual")
    result = c / denom
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite physical LayerNorm output")
    return result


def physical(u):
    return np.sqrt(3) * (state(u) @ Q.T)


def chart(alpha, s):
    """Broadcast radian chart coordinates; flatten into batch x 2 x 2."""
    alpha, s = np.broadcast_arrays(alpha, s)
    v = np.stack((np.cos(alpha), np.sin(alpha)), axis=-1)
    w = np.stack((-np.sin(alpha), np.cos(alpha)), axis=-1)
    u1 = v*np.cos(s)[...,None] + w*np.sin(s)[...,None]
    u2 = -v*np.cos(s)[...,None] + w*np.sin(s)[...,None]
    return np.stack((u1,u2), axis=-2).reshape(-1,2,2)


def tangent_derivative(u, w, matrix, eta=ETA):
    """Audit page 2 derivative: projection at f(u), divided by residual radius."""
    z = residual(u, matrix, eta)
    r = np.linalg.norm(z, axis=-1, keepdims=True)
    v = normalize(z)
    dz = residual(w, matrix, eta)
    return (dz - v*np.sum(v*dz, axis=-1, keepdims=True)) / r


def energy(u, matrix):
    mean = state(u).mean(axis=1)
    return .5*np.einsum("bi,ij,bj->b", mean, matrix, mean)


def evolve_pairs(initial, matrices, horizons, eta=ETA):
    """Fast synchronous two-token ideal map. Matrices: (batch,d,d) or (d,d).

    Only requested checkpoints are retained. No trajectory is stopped early.
    Component sums avoid a costly token-axis reduction; tested against reference.
    """
    u = state(initial).copy()
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    if u.shape[1] != 2 or not horizons or min(horizons) < 1:
        raise ValueError("Need two tokens and positive checkpoint layers")
    a = np.asarray(matrices, dtype=np.float64)
    if a.ndim == 2:
        a = np.broadcast_to(a, (len(u),)+a.shape)
    if a.shape != (len(u),u.shape[-1],u.shape[-1]) or not np.isfinite(a).all():
        raise ValueError("Invalid per-pair matrices")
    diagonal = np.all(a == np.eye(u.shape[-1])[None] * np.diagonal(a, axis1=-2, axis2=-1)[:,None,:])
    diag = np.diagonal(a, axis1=-2, axis2=-1)
    checkpoints = {}
    for layer in range(1, max(horizons)+1):
        mean = (u[:,0] + u[:,1])*.5
        field = eta * (mean*diag if diagonal else np.einsum("bij,bj->bi", a, mean))
        z = u + field[:,None,:]
        squared = np.einsum("bnd,bnd->bn", z, z)
        if np.any(squared == 0) or not np.isfinite(squared).all():
            raise FloatingPointError(f"Undefined/nonfinite residual at layer {layer}")
        u = z / np.sqrt(squared)[:,:,None]
        if layer in horizons:
            checkpoints[layer] = u.copy()
    return checkpoints
