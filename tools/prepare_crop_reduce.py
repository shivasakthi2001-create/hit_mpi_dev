#!/usr/bin/env python3
"""Prepare a new zero-step dev conversion directory; never edit production run.conf."""
import argparse
import json
import math
import os
import numpy as np
from pathlib import Path
import h5py


def prepare(ns, nt, res, inputs, output, energy_in=1.0, reference_nss=None, reference_res=None):
    reference=None
    if res == 'auto':
        if reference_nss is None and os.environ.get('HIT_REFERENCE_NSS'): reference_nss=int(os.environ['HIT_REFERENCE_NSS'])
        if reference_res is None and os.environ.get('HIT_REFERENCE_RES'): reference_res=float(os.environ['HIT_REFERENCE_RES'])
        if reference_nss is None or reference_res is None or reference_nss<8 or reference_nss%2 or not math.isfinite(reference_res) or reference_res<=0:
            raise ValueError('auto requires a valid --reference-nss and --reference-res')
        res=reference_res*nt/reference_nss
        reference=dict(NSS=reference_nss,RES=reference_res,energy_in=energy_in)
    else:
        res=float(res)
        if reference_nss is not None or reference_res is not None:
            raise ValueError('Use auto with reference options; numeric RES is explicit target RES')
    if min(ns,nt) < 8 or ns % 2 or nt % 2:
        raise ValueError('Require even NS, NT >= 8')
    if not math.isfinite(res) or res <= 0 or not math.isfinite(energy_in) or energy_in <= 0:
        raise ValueError('RES and energy_in must be finite and positive')
    if not np.isfinite(np.float32(energy_in)) or np.float32(energy_in)<=0:
        raise ValueError('energy_in must be representable in solver float precision')
    re_code=(math.sqrt(2)/3*nt/res)**(4/3)*float(np.float32(energy_in))**(-1/3)
    if not math.isfinite(re_code) or not np.isfinite(np.float32(re_code)) or np.float32(re_code)<=0:
        raise ValueError('Derived code Reynolds parameter is not representable')
    inputs = [Path(p).resolve() for p in inputs]
    if len(inputs) != 3 or len(set(inputs)) != 3: raise ValueError('Provide distinct U/V/W files')
    for path in inputs:
        with h5py.File(path, 'r') as h:
            if 'u' not in h or h['u'].shape != (ns, ns, ns+2) or h['u'].dtype.kind != 'f':
                raise ValueError('Wrong spectral source shape/type: '+str(path))
    out = Path(output).resolve()
    if out.exists(): raise FileExistsError('Use a fresh output directory: '+str(out))
    out.mkdir(parents=True)
    cropped = [out/f'ISO{nt}{c}.cropped.h5' for c in 'UVW']
    q = lambda path: json.dumps(str(path).replace('\\','/'))
    # Build and run with the same file so timing macros/NSS/RES agree.
    config = f"""application: {{
  NSS = {nt}; RES = {res:.17g}; CFL = 0.5;
  time = 0.0; max_steps = 0;
  forcing = false; forcing_method = "negative_damping";
  forcing_kf = 2; energy_in = {energy_in:.17g}; forcing_seed = 1000;
  symmetry = "direct";
  phase_shift: {{ random = false; seed = 1000; }};
  communication: {{ pipeline = false; transfer = "host_staged"; exchange = "sendrecv"; batch_peers = 1; }};
  performance: {{ timing: {{ enabled = false; gpu = false; warmup_steps = 0; }}; nvtx: {{ enabled = false; }}; }};
  output: {{ root = {q(out)}; }};
  tauS = false; stats_every = 0; statfile = "unused_statistics.csv"; path = "./";
  energy_spectrum: {{ enabled = false; }};
  energy_budget: {{ enabled = false; }};
  directional_correlation: {{ enabled = false; }};
  velocity_pdf: {{ enabled = false; }};
  probes: {{ enabled = false; }};
  checkpoints: {{ every = 0; write_final = true; reduced = false; overwrite = true; file = "initialized_full.h5"; directory = "checkpoints"; }};
  snapshots: {{ enabled = false; }};
  restart: {{ from = ""; counter_file = "conversion_counter.out"; }};
  read: {{ U = {q(cropped[0])}; V = {q(cropped[1])}; W = {q(cropped[2])}; }};
  write: {{ reduced = true; file = "initial.projected-reduced.h5"; }};
}};
"""
    (out/'run.conf').write_text(config, encoding='utf-8')
    manifest = dict(reference=reference, nominal_code_reynolds=re_code, nominal_viscosity=1/re_code,
                    operation='downsample' if nt<ns else 'upsample' if nt>ns else 'identity',
                    source_grid=ns, target_grid=nt, RES=res, energy_in=energy_in,
                    inputs=[dict(path=str(p), bytes=p.stat().st_size) for p in inputs],
                    order=['spectral resize','dev zero-step projection and Hermitian repair','reduced write'],
                    symmetry='none; optional separate second job', status='prepared, not validated')
    (out/'preparation.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ns',type=int); p.add_argument('nt',type=int); p.add_argument('res',help='auto or explicit target RES (legacy)')
    p.add_argument('inputs',nargs=3); p.add_argument('--output',required=True)
    p.add_argument('--energy-in',type=float,default=1.0)
    p.add_argument('--reference-nss',type=int);p.add_argument('--reference-res',type=float)
    a=p.parse_args(); print(prepare(a.ns,a.nt,a.res,a.inputs,a.output,a.energy_in,a.reference_nss,a.reference_res))
