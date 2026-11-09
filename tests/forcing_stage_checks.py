"""Small parameter checks used by the staged forcing validation.
Run inside a two-GPU allocation:
python3 tests/forcing_stage_checks.py STAGE N EXE TEMPLATE OUT FIXTURE_EXE
N=32 checks alternate powers, disabled injection and invalid values; N=512
checks a short nondefault-power run after the default first-50-step regression.
"""
from pathlib import Path
import sys,subprocess,os,re,csv,math,json
import numpy as np
stage,n=int(sys.argv[1]),int(sys.argv[2]);exe=Path(sys.argv[3]).resolve();template=Path(sys.argv[4]).read_text();root=Path(sys.argv[5]).resolve();fixture=Path(sys.argv[6]).resolve();root.mkdir(parents=True,exist_ok=True)
report={}
def setting(s,key,value):
 pattern=r'(?m)^([^#\n]*?)\b'+re.escape(key)+r'\s*=\s*[^;\n]+;'
 s,count=re.subn(pattern,lambda m:m.group(1)+key+'='+value+';',s)
 if not count:s=s.replace('forcing_kf = 2;',f'forcing_kf = 2; {key}={value};')
 return s

def run(name,steps=4,energy=None,enabled=True,restart='',io=0,success=True,config_changes=None,sampling=1):
 d=root/name;d.mkdir();s=re.sub(r'root\s*=\s*"[^"]*";',f'root="{d}/result";',template)
 s=setting(s,'max_steps',str(steps));s=setting(s,'stats_every',str(sampling))
 s=re.sub(r'(energy_budget\s*:\s*\{[^}]*every\s*=)\s*\d+',lambda m:m.group(1)+str(sampling),s)
 s=re.sub(r'from\s*=\s*"[^"]*";',f'from="{restart}";',s)
 if energy is not None:s=setting(s,'energy_in',str(energy))
 if not enabled:s=setting(s,'forcing','false')
 for k,v in (config_changes or {}).items():s=setting(s,k,str(v))
 (d/'run.conf').write_text(s)
 with (d/'solver.log').open('w') as out:p=subprocess.run(['mpirun','--bind-to','none','--oversubscribe','-np',str(2+io),str(exe)],cwd=d,env=dict(os.environ,HIT_IO_RANKS=str(io)),stdout=out,stderr=subprocess.STDOUT)
 assert (p.returncode==0)==success,(name,p.returncode)
 return d/'result'

for label,power,enabled in ([('power2',2.,True),('power05',.5,True),('disabled-power2',2.,False)] if n==32 else [('power2',2.,True)]):
 out=run(label,energy=power,enabled=enabled,steps=4 if n==32 else 5)
 budget=list(csv.DictReader((out/'statistics/energy_budget.csv').open()));target=power if enabled else 0.
 error=max(abs(float(r['power_input'])-target) for r in budget);assert error<5e-5,(label,error)
 binary=root/(label+'-nu.bin');subprocess.run(['h5dump','-d','nu','-b','NATIVE','-o',str(binary),str(out/'raw/fields/final/velocity.h5')],stdout=subprocess.DEVNULL,check=True)
 nu=float(np.fromfile(binary,np.float64)[0]);res=float(re.search(r'\bRES\s*=\s*([0-9.]+)',template).group(1))
 re32=np.float32(np.power(np.float32(np.sqrt(np.float32(2))/3*n/res),np.float32(4/3))*np.power(np.float32(power),np.float32(-1/3)))
 assert abs(nu/(1./float(re32))-1)<2e-6,(label,nu,re32)
 report[label]={'max_input_power_error':error,'viscosity':nu}
if n==32:
 for label,value in [('zero',0),('negative',-1),('overflow','1e50'),('underflow','1e-50'),('boolean','true'),('string','"NaN"')]:
  out=run('invalid-'+label,energy=value,success=False)
  assert 'ERROR:' in (out.parent/'solver.log').read_text();report[label]={'rejected':True}

if stage>=3:
 # Unchanged full restart must preserve both the state and the preceding
 # diagnostic sample, including accumulation across the restart boundary.
 count=6 if n==32 else 50;half=count//2;sampling=1 if n==32 else 5
 if n==32:continuous=run('continuous',steps=count,sampling=sampling)
 else:continuous=Path(re.search(r'root\s*=\s*"([^"]+)"',template).group(1))
 first=run('first',steps=half,sampling=sampling);parent=first/f'raw/checkpoints/checkpoint.{half:08d}.h5'
 second=run('resumed',steps=half,restart=str(parent),sampling=sampling)
 def fields(a,b):
  for key in ['u','v','w','time','nu','n_file','forcing_metadata']:subprocess.run(['h5diff','-q',str(a),str(b),key,key],check=True)
 fields(continuous/'raw/fields/final/velocity.h5',second/'raw/fields/final/velocity.h5')
 for filename in ['flow.csv','energy_budget.csv']:
  read=lambda p:list(csv.DictReader((p/'statistics'/filename).open()))
  assert read(continuous)==read(first)+read(second),filename
 subprocess.run(['python3',str(Path(__file__).with_name('symmetry_restart_outputs.py')),str(continuous),str(first),str(second),str(root/'restart-outputs')],check=True)
 report['unchanged-restart']='state, metadata, all scalar/budget histories exact; spectra/probes checked'
 if n==32:
  for io in [1,2]:
   out=run('async-'+str(io),steps=count,io=io,sampling=sampling)
   fields(continuous/'raw/fields/final/velocity.h5',out/'raw/fields/final/velocity.h5')
   report['async-'+str(io)]='exact final state and captured forcing metadata'
  for action in ['missing-seed','array-records','wrong-seed-type','short-budget','bad-version','bad-history-flag','nan-history']:
   bad=root/(action+'.h5');subprocess.run([str(fixture),str(parent),str(bad),action],check=True)
   out=run('invalid-metadata-'+action,steps=1,restart=str(bad),success=False)
   assert 'ERROR: forcing' in (out.parent/'solver.log').read_text(),action
   report[action]={'rejected':True}
  if stage==3:
   for label,changes in [('power',{'energy_in':'2.0'}),('cutoff',{'forcing_kf':'3'})]:
    out=run('changed-rejected-'+label,steps=1,restart=str(parent),config_changes=changes,success=False)
    assert 'checkpoint forcing settings differ' in (out.parent/'solver.log').read_text()
   legacy=root/'legacy.h5';subprocess.run([str(fixture),str(parent),str(legacy),'legacy'],check=True)
   out=run('legacy-restart',steps=1,restart=str(legacy))
   assert 'legacy checkpoint has no forcing metadata' in (out.parent/'solver.log').read_text()


if stage>=4:
 # A changed experiment retains the saved absolute clock/counter while resetting
 # sampled accumulators. Replaying the same parent/settings must be identical.
 for label,changes in [('power',{'energy_in':'2.0'}),('cutoff',{'forcing_kf':'3'})]:
  changed=run('changed-'+label,steps=2,restart=str(parent),config_changes=changes)
  replay=run('replayed-'+label,steps=2,restart=str(parent),config_changes=changes)
  fields(changed/'raw/fields/final/velocity.h5',replay/'raw/fields/final/velocity.h5')
  log=(changed.parent/'solver.log').read_text();assert 'WARNING: new experiment:' in log,label
  stat=list(csv.DictReader((changed/'statistics/flow.csv').open()));budget=list(csv.DictReader((changed/'statistics/energy_budget.csv').open()))
  assert float(stat[0]['accumulated_turnovers'])==0 and int(budget[0]['step'])==half,label
  assert float(budget[0]['cumulative_input'])==0 and float(budget[0]['cumulative_dissipation'])==0,label
  clock=root/(label+'-parent-time.bin');subprocess.run(['h5dump','-d','time','-b','NATIVE','-o',str(clock),str(parent)],stdout=subprocess.DEVNULL,check=True)
  assert float(stat[0]['time'])==float(np.fromfile(clock,np.float64)[0]),label
  report['changed-'+label]='warnings, preserved clock/counter, reset histories, exact replay'
 if n==32:
  # Path failures must leave both the parent's counter and checkpoint intact.
  counter=first/'restart/timeCounter.out';before=counter.read_bytes();checkpoint_before=parent.read_bytes()
  cases=[('counter',{'counter_file':'"'+str(counter)+'"'}),('checkpoint-directory',{'directory':'"'+str(parent.parent)+'"'})]
  alias=root/'checkpoint-alias';alias.symlink_to(parent.parent,target_is_directory=True)
  cases.append(('aliased-checkpoint-directory',{'directory':'"'+str(alias)+'"'}))
  cases.append(('lexical-checkpoint-directory',{'directory':'"'+str(parent.parent/'not-created/..')+'"'}))
  for label,changes in cases:
   changes=dict(changes,energy_in='2.0');out=run('collision-'+label,steps=1,restart=str(parent),config_changes=changes,success=False)
   assert 'new experiment requires' in (out.parent/'solver.log').read_text(),label
   assert counter.read_bytes()==before and parent.read_bytes()==checkpoint_before,label
   report['collision-'+label]={'rejected_without_parent_mutation':True}
  bad=root/'bad-viscosity.h5';subprocess.run([str(fixture),str(parent),str(bad),'bad-viscosity'],check=True)
  run('invalid-viscosity',steps=1,restart=str(bad),energy=2.,success=False)
  report['invalid-viscosity']={'rejected':True}

(root/'parameter-summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('FORCING_STAGE_CHECKS_PASSED',stage,n)
