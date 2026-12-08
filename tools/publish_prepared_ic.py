#!/usr/bin/env python3
"""Publish validated reduced ICs and select them in the simulation configuration."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import h5py
import numpy as np


def patch_config(text, n, res, energy, filename):
    # Tokenize comments/strings separately: only real libconfig assignments count.
    pattern = r'#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|[A-Za-z_][\w-]*|[^\s]'
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(pattern, text)
              if not m.group().startswith(('#', '//', '/*'))]
    stack, fields = [], {}
    i = 0
    while i < len(tokens):
        value, start, end = tokens[i]
        if value == '}':
            if not stack: raise ValueError('Unbalanced configuration')
            stack.pop()
        elif i+2 < len(tokens) and tokens[i+1][0] in ('=', ':'):
            if tokens[i+2][0] == '{':
                stack.append(value)
                i += 2
            else:
                j = i+2
                while j < len(tokens) and tokens[j][0] != ';': j += 1
                if j == len(tokens): raise ValueError('Missing configuration semicolon')
                key = tuple(stack+[value])
                if key in fields: raise ValueError('Duplicate configuration key: '+'.'.join(key))
                fields[key] = (tokens[i+2][1], tokens[j][1])
                i = j
        i += 1
    updates = {('application','NSS'): str(n), ('application','RES'): format(res,'.17g'),
               ('application','energy_in'): format(energy,'.17g'),
               ('application','read','file'): json.dumps(filename.replace('\\','/')),
               ('application','restart','from'): '""'}
    if stack: raise ValueError('Unbalanced configuration')
    missing = updates.keys()-fields.keys()
    if missing: raise ValueError('Configuration needs explicit keys: '+str(sorted(missing)))
    for key in ('U','V','W'):
        if ('application','read',key) in fields:
            raise ValueError('Remove legacy read.U/V/W before selecting reduced input')
    for start,end,value in sorted([(fields[k][0],fields[k][1],v) for k,v in updates.items()], reverse=True):
        text = text[:start]+value+text[end:]
    return text


def _publish(case, repo, symmetry='none', normalisation='none', update_config=True):
    case, repo = Path(case).resolve(), Path(repo).resolve()
    if symmetry not in ('none','x','y','z','xy','xz','yz','xyz','cubic'): raise ValueError('Invalid symmetry')
    if normalisation not in ('none','common') or (symmetry=='none' and normalisation!='none'):
        raise ValueError('Invalid normalisation')
    manifest_path = case/'published_ic.json'
    if manifest_path.exists(): raise FileExistsError(manifest_path)
    if symmetry == 'none':
        validation = json.loads((case/'validation.json').read_text())
        error = validation['reconstruction_error']['relative_l2']
        if not math.isfinite(error) or error > 1e-6:
            raise ValueError('Reduced reconstruction validation failed')
    source = case/('initial.projected-reduced.h5' if symmetry=='none' else 'initial.symmetric-reduced.h5')
    with h5py.File(source) as h:
        n = h['v'].shape[0]
        if h['v'].shape != (n,n,n+2) or h['w'].shape != (n,n,n+2) or h['u_kx0'].shape != (n,n+2):
            raise ValueError('Unexpected reduced layout')
        nu = float(np.asarray(h['nu']).reshape(-1)[0])
        if not math.isfinite(nu) or nu<=0: raise ValueError('Invalid viscosity')
        if symmetry != 'none':
            metadata = json.loads(h.attrs['initial_condition_metadata'])
            actual = 'cubic' if metadata['symmetry']=='cubic' else ''.join(sorted(metadata['planes']))
            if actual != symmetry or metadata['normalisation'] != normalisation:
                raise ValueError('Symmetry metadata does not match requested filename')
            error = metadata['reconstruction_error']['relative_l2']
            residuals = metadata['reduced_reconstruction']['reflection_residuals']
            if not math.isfinite(error) or error>1e-6 or not residuals or any(
                    not math.isfinite(r['total']) or r['total']>1e-6 for r in residuals.values()):
                raise ValueError('Symmetry validation failed')
    preparation = case/'preparation.json'
    if preparation.exists():
        p = json.loads(preparation.read_text()); energy = p['energy_in']; res = p['RES']
        if p['target_grid'] != n or abs(nu/p['nominal_viscosity']-1)>2e-6:
            raise ValueError('Preparation viscosity/grid mismatch')
    else:
        # Local CPU conversion has explicit nu; retain the simulation input-rate parameter.
        text = (repo/'run.conf').read_text()
        uncommented = re.sub(r'#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/', '', text)
        values = re.findall(r'\benergy_in\s*=\s*([0-9.eE+-]+)\s*;', uncommented)
        if len(values)!=1: raise ValueError('Need one simulation energy_in')
        energy = float(np.float32(values[0]))
        res = math.sqrt(2)/3*n*nu**0.75/energy**0.25
    if not math.isfinite(energy) or energy<=0 or not math.isfinite(res) or res<=0: raise ValueError('Invalid parameters')
    target_dir = repo/'initial-conditions'; target_dir.mkdir(exist_ok=True)
    tag = 'no_symmetry' if symmetry=='none' else 'symmetry_'+symmetry+'_'+normalisation
    safe_case = re.sub(r'[^A-Za-z0-9_.-]', '_', case.name)
    target = target_dir/f'ISO{n}_{tag}_{safe_case}.projected-reduced.h5'
    if target.exists(): raise FileExistsError(target)
    config = repo/'run.conf'
    old = config.read_text()
    new = patch_config(old,n,res,energy,str(target)) if update_config else old
    # Exclusive publication keeps the case-local file for portable MATLAB/audit use.
    # Hard link avoids duplicate storage where supported; copy fallback works across filesystems.
    try:
        os.link(source,target)
    except FileExistsError:
        raise
    except OSError:
        with source.open('rb') as src, target.open('xb') as dst: shutil.copyfileobj(src,dst)
    backup = None
    if update_config:
        if config.read_text()!=old: raise RuntimeError('run.conf changed concurrently; published IC retained, config not edited')
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup = repo/f'run.conf.before_ic_{stamp}'
        with backup.open('x') as f: f.write(old)
        fd, tmp = tempfile.mkstemp(prefix='run.conf.',dir=repo)
        try:
            with os.fdopen(fd,'w',newline='\n') as f: f.write(new)
            os.replace(tmp,config)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    record = dict(reduced_file=str(target),case_directory=str(case),symmetry=symmetry,
                  normalisation=normalisation,NSS=n,RES=res,nu=nu,energy_in=energy,
                  configuration_updated=update_config,configuration_backup=str(backup) if backup else None,
                  note='Fresh IC selected; rebuild for NSS/RES. Simulation duration/forcing/output settings retained.')
    manifest_path.write_text(json.dumps(record,indent=2)+'\n')
    # Sidecar remains beside the usable reduced field if the bulky case is later deleted.
    target.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def publish(case, repo, symmetry='none', normalisation='none', update_config=True):
    # Fail clearly for simultaneous writers rather than silently race run.conf.
    lock = Path(repo)/'.ic-publication.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    try:
        return _publish(case,repo,symmetry,normalisation,update_config)
    finally:
        lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',required=True); p.add_argument('--repo',required=True)
    p.add_argument('--symmetry',default='none'); p.add_argument('--normalisation',default='none')
    p.add_argument('--no-update-config',action='store_true')
    a=p.parse_args()
    print(json.dumps(publish(a.case,a.repo,a.symmetry,a.normalisation,not a.no_update_config),indent=2))
