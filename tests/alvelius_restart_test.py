"""Cluster integration checks. Run inside a two-GPU allocation after N=32 smoke.
python3 tests/alvelius_restart_test.py EXECUTABLE TEMPLATE_CONFIG OUTPUT_DIR
The template must select Alvelius/direct symmetry and have valid initial inputs.
"""
# Run continuous and split trajectories with identical accepted-step rules.
# Each invocation has a fresh output root so continuation cannot overwrite its
# parent; compare checkpoint state and sampled-history continuity separately.
from pathlib import Path
import csv,os,re,subprocess,sys
exe=Path(sys.argv[1]).resolve();template=Path(sys.argv[2]).read_text();root=Path(sys.argv[3]).resolve();root.mkdir(parents=True,exist_ok=True)
# Helper overrides describe a changed experiment without changing its parent.
# reduced/extra are helper capabilities; the scenarios below currently exercise
# full checkpoints and do not test a changed-energy_in/viscosity restart.
def run(name,steps,restart='',extra='',seed=None,io=0,reduced=False,method=None,cutoff=None):
 d=root/name;d.mkdir();s=template
 s=re.sub(r'root\s*=\s*"[^"]*";', 'root = "'+str(d/'result')+'";',s)
 s=re.sub(r'max_steps\s*=\s*\d+;',f'max_steps = {steps};',s)
 s=re.sub(r'stats_every\s*=\s*\d+;','stats_every = 1;',s)
 s=re.sub(r'(energy_budget\s*:\s*\{[^}]*every\s*=)\s*\d+',r'\g<1> 1',s)
 s=re.sub(r'(checkpoints\s*:\s*\{[^}]*every\s*=)\s*\d+',r'\g<1> 3',s)
 s=re.sub(r'from\s*=\s*"[^"]*";','from = "'+restart+'";',s)
 if reduced:s=re.sub(r'(checkpoints\s*:\s*\{[^}]*reduced\s*=)\s*false',r'\g<1> true',s)
 if seed is not None:s=re.sub(r'forcing_seed\s*=\s*[^;]+;',f'forcing_seed = {seed};',s)
 if method is not None:s=re.sub(r'forcing_method\s*=\s*"[^"]*";', 'forcing_method="'+method+'";',s)
 if cutoff is not None:s=re.sub(r'(?m)^(\s*)forcing_kf\s*=\s*[^;\n]+;',lambda m:m.group(1)+'forcing_kf='+str(cutoff)+';',s)
 if extra:s=s.replace('energy_in=1.0;',extra)
 (d/'run.conf').write_text(s)
 env=dict(os.environ,HIT_IO_RANKS=str(io))
 with (d/'solver.log').open('w') as f:
  subprocess.run(['mpirun','--bind-to','none','--oversubscribe','-np',str(2+io),str(exe)],cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 return d/'result'
# Full-format continuation must preserve fields, physical clock, viscosity,
# absolute step and forcing/sample-history metadata under the same layout.
def compare(a,b):
 for key in ['u','v','w','time','nu','n_file','forcing_metadata']:
  subprocess.run(['h5diff','-q',str(a),str(b),key,key],check=True)
# The split checkpoint is after step 3; restarting for three additional steps
# must reproduce the uninterrupted six-step result and concatenated sample rows.
a=run('continuous',6);b=run('split',3);c=run('resumed',3,str(b/'raw/checkpoints/checkpoint.00000003.h5'))
compare(a/'raw/fields/final/velocity.h5',c/'raw/fields/final/velocity.h5')
for name in ['flow.csv','energy_budget.csv']:
 rows=lambda p:list(csv.DictReader((p/'statistics'/name).open()))
 assert rows(a)==rows(b)+rows(c),name
# RANDOM must resolve once for a fresh experiment and reuse that stored key
# on restart. A separate numeric-seed replay supplies an independent reference.
r=run('random-split',3,seed='"RANDOM"');r2=run('random-resumed',3,str(r/'raw/checkpoints/checkpoint.00000003.h5'),seed='"RANDOM"')
# A repeated full six-step run with the resolved numeric seed must match.
text=(r/'statistics/flow.csv.forcing.txt').read_text();seed=re.search(r'resolved_seed=(\d+)',text).group(1)
r3=run('random-reference',6,seed='"'+seed+'"')
# Selector metadata intentionally differs; field state must not.
for key in ['u','v','w']:
 subprocess.run(['h5diff','-q',str(r2/'raw/fields/final/velocity.h5'),str(r3/'raw/fields/final/velocity.h5'),key,key],check=True)
# Admissible seed/cutoff changes are new experiments and must be warned about;
# their trajectories are not expected to equal the unchanged continuation.
changed=run('changed',2,str(b/'raw/checkpoints/checkpoint.00000003.h5'),seed=1001)
assert 'new experiment: forcing_seed changed' in (changed.parent/'solver.log').read_text()
negative=run('negative-original',3,method='negative_damping')
negative_changed=run('negative-cutoff-changed',2,str(negative/'raw/checkpoints/checkpoint.00000003.h5'),method='negative_damping',cutoff=3)
assert 'new experiment: forcing_kf changed 2 -> 3' in (negative_changed.parent/'solver.log').read_text()
# Dedicated I/O ranks receive the metadata snapshot with the captured field.
# Check both one-writer and collective multi-writer paths against the same result.
for writers in [1,2]:
 async_result=run('async-'+str(writers),6,io=writers)
 compare(a/'raw/fields/final/velocity.h5',async_result/'raw/fields/final/velocity.h5')
 compare(a/'raw/checkpoints/checkpoint.00000006.h5',async_result/'raw/checkpoints/checkpoint.00000006.h5')
 print('ALVELIUS_ASYNC_CHECKPOINT_PASSED',writers)
print('ALVELIUS_FULL_RESTART_AND_RANDOM_SEED_PASSED')
