#!/usr/bin/env python3
"""Select a validated MPI reduced initial condition in run.conf."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from publish_prepared_ic import patch_config


def select(repo, source):
    repo = Path(repo).resolve()
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    report = source.with_suffix('.json')
    metadata = json.loads(report.read_text())
    if metadata.get('status') != 'validated':
        raise ValueError('MPI initial condition is not validated')
    n = metadata['target_grid']
    res = float(metadata['RES'])
    energy = float(metadata['energy_in'])
    nu = float(metadata['nu'])
    expected_res = metadata['reference_res'] * n / metadata['reference_nss']
    if not all(math.isfinite(x) and x > 0 for x in (res, energy, nu)):
        raise ValueError('Invalid physical parameters')
    if not math.isclose(res, expected_res, rel_tol=1e-12):
        raise ValueError('RES does not preserve nominal viscosity')
    expected_nu = ((math.sqrt(2) / 3 * n / res) ** (4 / 3) * float(np.float32(energy)) ** (-1 / 3)) ** -1
    if not math.isclose(nu, expected_nu, rel_tol=2e-6):
        raise ValueError('Viscosity metadata mismatch')
    with h5py.File(source, 'r') as h:
        if set(('v', 'w', 'u_kx0', 'nu')) - set(h):
            raise ValueError('Incomplete reduced file')
        if h['v'].shape != (n, n, n + 2) or h['w'].shape != (n, n, n + 2) or h['u_kx0'].shape != (n, n + 2):
            raise ValueError('Unexpected reduced layout')
        embedded = json.loads(h.attrs['initial_condition_metadata'])
        if embedded.get('status') != 'validated' or embedded.get('target_grid') != n:
            raise ValueError('Embedded validation missing')
        for key in ('RES', 'nu', 'energy_in'):
            if not math.isclose(float(embedded[key]), float(metadata[key]), rel_tol=1e-12):
                raise ValueError(f'Embedded {key} mismatch')
        if not math.isclose(float(np.asarray(h['nu']).reshape(-1)[0]), nu, rel_tol=1e-12):
            raise ValueError('Stored viscosity mismatch')
    config = repo / 'run.conf'
    lock = repo / '.ic-publication.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        old = config.read_text()
        selected = str(source.relative_to(repo)) if source.is_relative_to(repo) else str(source)
        new = patch_config(old, n, res, energy, selected)
        if config.read_text() != old:
            raise RuntimeError('run.conf changed concurrently')
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup = repo / f'run.conf.before_ic_{stamp}'
        with backup.open('x') as f:
            f.write(old)
        fd, temp = tempfile.mkstemp(prefix='run.conf.', dir=repo)
        try:
            with os.fdopen(fd, 'w', newline='\n') as f:
                f.write(new)
            os.replace(temp, config)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    finally:
        lock.unlink()
    print(f'Selected reduced IC: {source}')
    print(f'run.conf: NSS={n}, RES={res:.12g}, energy_in={energy:.12g}, nu={nu:.12g}, restart.from=""')
    print(f'Backup: {backup}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True)
    p.add_argument('--input', required=True)
    a = p.parse_args()
    select(a.repo, a.input)
