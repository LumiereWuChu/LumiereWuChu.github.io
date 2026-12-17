"""Compute ideal lateral splice loss of two identical weak-guidance step-index fibers.

Python 3, NumPy and SciPy. All geometry and wavelength values below are in micrometres.
Example: python cpo-mode-study.py --step 0.20 --output cpo-mode-prediction.csv
The CSV is a simulation. The dimensions and indices are teaching assumptions.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh
from scipy.signal import correlate


def solve(step, requested_half_width, radius, wavelength, n_core, n_clad):
    """Uniform finite differences; Dirichlet zeros just outside the sampled window."""
    half_nodes = int(np.ceil(requested_half_width / step))
    coord = step * np.arange(-half_nodes, half_nodes + 1)
    size = len(coord)
    x, y = np.meshgrid(coord, coord)
    # Midpoint subcells reduce staircasing of the circular core at its edge.
    fraction = np.zeros_like(x)
    for sx in (-0.375, -0.125, 0.125, 0.375):
        for sy in (-0.375, -0.125, 0.125, 0.375):
            fraction += ((x + step*sx)**2 + (y + step*sy)**2 <= radius**2) / 16
    k0 = 2 * np.pi / wavelength
    n_sq = n_clad**2 + fraction * (n_core**2 - n_clad**2)
    d2 = diags([1, -2, 1], [-1, 0, 1], shape=(size, size), format='csr') / step**2
    op = kron(eye(size), d2) + kron(d2, eye(size)) + diags((k0**2 * n_sq).ravel())
    # The highest eigenvalue corresponds to the nodeless fundamental mode.
    vals, vectors = eigsh(op.tocsc(), k=1, sigma=(k0*n_core)**2,
                          which='LM', v0=np.exp(-(x*x+y*y)/(2*radius**2)).ravel())
    field = vectors[:, 0].reshape(size, size)
    neff = np.sqrt(vals[0]) / k0
    if not n_clad < neff < n_core:
        raise RuntimeError("No guided fundamental mode found. Increase the window or refine the mesh.")
    # Zero-padded autocorrelation of the field, evaluated along the horizontal axis.
    ac = correlate(field, field, mode='full', method='fft')[size-1, size-1:]
    eta = np.clip(np.abs(ac / ac[0])**2, np.finfo(float).tiny, 1)
    loss = -10*np.log10(eta)
    shifts = np.arange(len(loss))*step
    cross = np.flatnonzero(loss >= 1)[0]
    tolerance = np.interp(1, loss[cross-1:cross+1], shifts[cross-1:cross+1])
    return shifts, loss, neff, tolerance


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--step', type=float, default=0.2, help='mesh spacing in um')
    ap.add_argument('--half-width', type=float, default=16, help='simulation half-width in um')
    ap.add_argument('--output', type=Path, default=Path('cpo-mode-prediction.csv'))
    args = ap.parse_args()
    if args.step <= 0 or args.half_width < 8 or args.step > 0.5:
        ap.error('use positive step <= 0.5 um and half-width >= 8 um')
    wavelength, radius, n_core, n_clad = 1.31, 4.1, 1.4485, 1.444
    shifts, losses, neff, tolerance = solve(args.step, args.half_width, radius,
                                            wavelength, n_core, n_clad)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x_um', 'loss_db'])
        for x in np.round(np.arange(-6, 6.01, 0.1), 2):
            loss = np.interp(abs(x), shifts, losses)
            writer.writerow([f'{x:.2f}', f'{abs(loss):.6f}'])
    print(f'step_um={args.step:g} half_width_um={args.half_width:g} '
          f'neff={neff:.7f} one_db_offset_um={tolerance:.4f} rows=121')


if __name__ == '__main__':
    main()
