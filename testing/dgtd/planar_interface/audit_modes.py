"""Trace-shape controls for the planar DGTD scattering calculation.

Calculate all temporal poles only once per angle, for both the original trace
and an L2 projection of a single resolved plane wave. Retain the response
matrices so gains, exchange weights and ablations can be tested offline.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq

from bloch import adj, boundary, strip, trace, unit_cell
from gprMax.dgtd.coupling import _quadrature
from gprMax.dgtd.reference import ReferenceTet
from planar import T, gain, gram, incident, poles, port, reflect, time_config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def single_wave(p, r, k, degree=24):
    """Unit electric plane wave on one fine square, projected on each Pp triangle."""
    _, _, _, J, W, y = unit_cell(p)
    ref = ReferenceTet(p).triangle
    bary, weights = _quadrature(degree)
    # Recover the physical y coordinate of each triangle's three vertices.
    vertices = np.linalg.lstsq(ref.nodes, y.reshape(2, -1).T, rcond=None)[0]
    np.testing.assert_allclose(ref.nodes @ vertices, y.reshape(2, -1).T, atol=2e-14)
    samples = np.exp(1j * (k/r) * (bary @ vertices))
    rhs = (ref.basis(bary).T * weights) @ samples
    f = np.linalg.solve(ref.mass, rhs).T.ravel()
    S = W @ np.kron(f[:, None], np.eye(2))
    assert S.shape == (len(J), 2)
    return S


def solve_case(path, p, r, N, theta, eta):
    w, Om, x, k = incident(N, theta)
    M, alpha, _ = time_config(p, r, .5)
    mu, _ = poles(w + 1j*eta, M)
    # Extra last sample for the continuous-time spatial control, same (x,k).
    frequencies = np.r_[mu, Om + 1j*eta]
    _, _, Tf, J, W, _ = unit_cell(p)
    E = single_wave(p, r, k)
    np.testing.assert_allclose(E, single_wave(p, r, k, 30), atol=5e-14, rtol=0)
    tiles = np.stack([trace(p, r, k, j) for j in range(r)])
    Y = np.zeros((2, M+1, 2, 2), complex)
    L = np.zeros((2, 2, 2), complex)
    norms = np.zeros_like(L)
    for m in range(r):
        q = (k + 2*np.pi*m)/r
        S = np.einsum('j,jab->ab', np.exp(-1j*q*np.arange(r))/r, tiles)
        if m != 0 and np.linalg.norm(S) < 1e-13:
            continue
        B = boundary(strip(p, q), J, frequencies/r)
        if m == 0:
            a = np.sinc(k/(2*np.pi))
            np.testing.assert_allclose(adj(E) @ S, np.diag([a, a*a]), atol=2e-13)
        for i, P in enumerate([S, E] if m == 0 else [S]):
            U = Tf[:len(J)].T @ J @ P
            Y[i] += adj(P) @ B @ P
            L[i] += r * adj(U) @ U
            norms[i] += adj(P) @ P
    np.testing.assert_allclose(norms[0], np.diag([1., (2+np.cos(k))/3]), atol=1e-12)
    np.testing.assert_allclose(norms[1], np.eye(2), atol=5e-11, rtol=0)
    np.testing.assert_allclose(gram(p, r, k), L[0], atol=1e-11)
    assert np.isfinite(Y).all() and np.isfinite(L).all()
    assert np.max(abs(L.imag)) < 1e-10
    max_power = 0.
    for i in [0, 1]:
        for G in [np.eye(2), gain(k, .5)] if i == 0 else [np.eye(2)]:
            D = port(w+1j*eta, M, alpha, k, G @ Y[i,:M] @ G, G @ L[i] @ G)
            R = reflect(Om, x, k, D)
            power = np.sum(abs(R)**2, axis=0)
            assert np.isfinite(R).all() and np.all(power <= 1.000001)
            max_power = max(max_power, power.max())
    np.savez_compressed(path, p=p, r=r, N=N, theta=theta, eta=eta, T=T, M=M, alpha=alpha,
                        k=k, x=x, w=w, Om=Om, Y=Y, L=L.real, norms=norms)
    return {'sha256':digest(path), 'max_power':float(max_power)}


def jobs():
    cases = {}
    for N in (6, 8, 10):
        for angle in range(0, 76, 5):
            cases[f'P3_N{N}_{angle}'] = [3, 4, N, angle, 1e-8]
    for angle in (45, 70):
        cases[f'P4_N6_{angle}'] = [4, 4, 6, angle, 1e-8]
    # A different angle at the same spatial Fourier symbol as N=10 at 70 degrees.
    k = incident(10, 70)[3]
    theta = brentq(lambda t: incident(6, t)[3] - k, 0., 70.)
    cases['P3_N6_same_k'] = [3, 4, 6, theta, 1e-8]
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    root = args.folder
    root.mkdir(parents=True)
    files = [Path(__file__).with_name(f) for f in ('audit_modes.py', 'planar.py', 'bloch.py')]
    files.extend(Path('gprMax/dgtd') / f for f in ('coupling.py', 'reference.py', 'runtime.py'))
    m = dict(status='running', pid=os.getpid(), argv=sys.argv, start=time.time(),
             python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
             revision=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
             sources={str(f.name):digest(f) for f in files}, jobs=jobs(), completed={})

    def save():
        tmp = root / 'progress.tmp'
        tmp.write_text(json.dumps(m, indent=1))
        tmp.replace(root / 'manifest.json')

    save()
    print('pid', m['pid'], 'cases', len(m['jobs']), flush=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fs = {ex.submit(solve_case, root/(name+'.npz'), *spec): name
                  for name, spec in m['jobs'].items()}
            for f in as_completed(fs):
                name = fs[f]
                m['completed'][name] = f.result()
                save()
                print(len(m['completed']), name, round(time.time()-m['start'], 2), flush=True)
        m.update(status='complete', finished=time.time())
    except BaseException as exc:
        m.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
