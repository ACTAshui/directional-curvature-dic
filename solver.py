"""Small scalar image-registration example for directional curvature regularization."""

import argparse
import json

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse.linalg import spsolve

N = 97


def speckle_pair(seed, width, noise):
    """Synthesize two views of the same continuous speckle pattern."""
    rng = np.random.default_rng(seed)
    # Sample a common oversampled reference, avoiding resampling a camera image.
    scale, pad = 3, 6
    size = scale * (N - 1 + 2 * pad) + 1
    pattern = gaussian_filter(rng.standard_normal((size, size)), 1.05 * scale)
    pattern = 0.5 + 0.14 * (pattern - pattern.mean()) / pattern.std()
    y, x = np.indices((N, N), dtype=float)

    def slip(xp):
        offset = (y - 48) - 0.11 * (xp - 48) - 0.003 * (xp - 48) ** 2
        return 0.32 * np.tanh(offset / width)

    def expose(xp):
        intensity = map_coordinates(pattern, [(y + pad) * scale, (xp + pad) * scale], order=3)
        return intensity + rng.normal(scale=noise, size=x.shape)

    # Invert x_target = x_reference + u(x_reference, y).
    original_x = x.copy()
    for _ in range(10):
        original_x = x - slip(original_x)
    return expose(x), expose(original_x), slip(x)


def differences(n):
    """Centered Hessian on the interior, each matrix maps n*n values to (n-2)^2."""
    pick = sp.eye(n, format="csr")[1:-1]
    first = sp.diags([-0.5, 0.5], [0, 2], shape=(n - 2, n))
    second = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return tuple(sp.kron(a, b, format="csr") for a, b in
                 ((pick, second), (first, first), (second, pick)))


def penalty(hess, pilot=None):
    """Sum q.T @ D @ q over both gradient components at every interior pixel."""
    xx, xy, yy = hess
    n = xx.shape[0]
    if pilot is None:
        return (xx.T @ xx + 2 * (xy.T @ xy) + yy.T @ yy).tocsc()

    def smooth(a):
        return gaussian_filter(a.reshape(pilot.shape[0] - 2, -1), sigma=3).ravel()

    r, s, t = (op @ pilot.ravel() for op in hess)
    # Local average of the two curvature vectors' outer products.
    a = smooth(r*r + s*s)
    b = smooth(s*(r+t))
    c = smooth(s*s + t*t)
    scale = 0.9 / (a + c + 1e-7)
    # The larger-eigenvalue direction of the pilot receives less penalty.
    # Eigenvalues stay in [0.1, 1.9] and sum to 2 at every point.
    dxx = sp.diags(np.ones(n) - scale * (a-c))
    dxy = sp.diags(-2 * scale * b)
    dyy = sp.diags(np.ones(n) + scale * (a-c))
    reg = sp.bmat([[dxx, dxy], [dxy, dyy]], format="csr")
    qx, qy = sp.vstack([xx, xy]), sp.vstack([xy, yy])
    return (qx.T @ reg @ qx + qy.T @ reg @ qy).tocsc()


def register(reference, target, stiffness, initial, max_iter=9):
    """Fit horizontal displacement with damped Gauss-Newton updates."""
    y, x = np.indices(reference.shape, dtype=float)
    # Pixels outside this fixed margin are constrained only by the penalty.
    inner = ((x >= 2) & (x < x.shape[1] - 2)).astype(float)

    def warp(v):
        return map_coordinates(target, [y, x + v.reshape(x.shape)], order=3, mode="nearest")

    def loss(v):
        data = ((warp(v) - reference) * inner).ravel()
        return 0.5 * (data @ data + v @ (stiffness @ v))

    u = initial.ravel().copy()
    for _ in range(max_iter):
        residual = (warp(u) - reference).ravel()
        dx = 0.001
        jac = (inner * (warp(u + dx) - warp(u - dx)) / (2 * dx)).ravel()
        h = stiffness + sp.diags(jac**2 + 1e-8, format="csc")
        step = spsolve(h, -(jac * residual + stiffness @ u), permc_spec="MMD_AT_PLUS_A")
        previous = loss(u)
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = u + factor * step
            if loss(candidate) < previous:
                u = candidate
                break
        else:
            break
        if np.max(np.abs(factor * step)) < 1e-5:
            break
    return u.reshape(x.shape)


def estimate(reference, target, strength):
    hess = differences(reference.shape[0])
    uniform = penalty(hess)
    pilot = register(reference, target, strength * uniform, np.zeros_like(reference))
    # Both final fits start at the same pilot and use the same data and grid.
    plain = register(reference, target, strength * uniform, pilot)
    dc = register(reference, target, strength * penalty(hess, pilot), pilot)
    return plain, dc


def shear(u):
    """Twice E_xy for the planar displacement (u, 0), in percent."""
    uy, ux = np.gradient(u, edge_order=2)
    return 100 * (1 + ux) * uy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=float, default=3.5, help="Transition scale of the tanh profile (px)")
    parser.add_argument("--noise", type=float, default=0.002, help="Standard deviation in grey-level units")
    parser.add_argument("--strength", type=float, default=0.35, help="Common curvature penalty multiplier")
    args = parser.parse_args()
    if not (args.width >= 1 and args.strength > 0 and args.noise >= 0):
        parser.error("Use width >= 1, strength > 0 and noise >= 0.")
    reference, target, truth = speckle_pair(args.seed, args.width, args.noise)
    plain, dc = estimate(reference, target, args.strength)
    outputs = {"Prescribed": truth, "Uniform": plain, "Directional": dc}
    fields = {name: shear(u) for name, u in outputs.items()}
    roi = np.s_[8:-8, 8:-8]
    def rmse(a):
        return float(np.sqrt(np.mean(a[roi]**2)))
    info = {"seed": args.seed, "width_px": args.width, "noise": args.noise, "strength": args.strength}
    for name in ("Uniform", "Directional"):
        info[name] = {"displacement_rmse_px": rmse(outputs[name] - truth),
                      "shear_rmse_pp": rmse(fields[name] - fields["Prescribed"])}
    report = json.dumps(info, indent=2, allow_nan=False)
    print(report)


if __name__ == "__main__":
    main()
