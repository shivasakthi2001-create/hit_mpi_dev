"""First-50-step full checkpoint continuation against the existing continuous run."""
# Uses an already completed 50-step Alvelius reference. Recreate its first
# half and continue the full checkpoint for 25 additional absolute steps.
from pathlib import Path
import csv,os,re,subprocess,sys
exe=Path(sys.argv[1]).resolve();base=Path(sys.argv[2]).read_text();continuous=Path(sys.argv[3]).resolve();root=Path(sys.argv[4]).resolve();root.mkdir(parents=True,exist_ok=True)
# Preserve spectrum/forcing/seed and budget cadence; only output root, run
# length and parent checkpoint change between the two invocations.
def run(name,restart=''):
 d=root/name;d.mkdir();s=re.sub(r'root\s*=\s*"[^"]*";', 'root="'+str(d/'result')+'";',base)
 s=re.sub(r'max_steps\s*=\s*\d+;','max_steps=25;',s)
 s=re.sub(r'from\s*=\s*"[^"]*";','from="'+restart+'";',s)
 (d/'run.conf').write_text(s)
 with (d/'solver.log').open('w') as out:subprocess.run(['mpirun','--bind-to','none','-np','2',str(exe)],cwd=d,env=dict(os.environ,HIT_IO_RANKS='0'),stdout=out,stderr=subprocess.STDOUT,check=True)
 return d/'result'
# Restart consumes the completed step-25 state and restores sampled history;
# no fresh-start symmetry repair or RNG sequence reset should occur.
a=run('split25');b=run('resumed25',str(a/'raw/checkpoints/checkpoint.00000025.h5'))
for key in ['u','v','w','time','nu','n_file','forcing_metadata']:
 subprocess.run(['h5diff','-q',str(continuous/'raw/fields/final/velocity.h5'),str(b/'raw/fields/final/velocity.h5'),key,key],check=True)
# Concatenation checks the interval bridging the restart, not just the final
# field. Trapezoidal totals must keep the preceding saved sample.
for name in ['flow.csv','energy_budget.csv']:
 read=lambda p:list(csv.DictReader((p/'statistics'/name).open()))
 assert read(continuous)==read(a)+read(b),name
print('N512_FULL_25_PLUS_25_RESTART_EXACT')
