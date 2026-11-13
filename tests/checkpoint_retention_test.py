"""Validate restart/snapshot cadence, hard-link publication and solver preservation.
Run first with --n 32; only run --n 512 after that smoke suite passes.
Provide compiled on/off/GPU executables, the unchanged baseline executable,
a complete case template and a rank launcher supporting HIT_IO_RANKS=0/1/4.
Ground truth is read only; historical platform differences are reported separately.
"""
from pathlib import Path
import argparse,subprocess,os,re,json,time,csv
import numpy as np
import io
import h5py
p=argparse.ArgumentParser()
for key in ['exe','baseline-exe','template','rank-launch','output']:p.add_argument('--'+key,required=True,type=Path)
for key in ['off-exe','gpu-exe','publication-exe','ground-template','ground-truth']:p.add_argument('--'+key,type=Path)
p.add_argument('--n',required=True,type=int,choices=[32,512]);a=p.parse_args()
root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
report={'N':a.n,'cases':{},'checks':{},'status':'RUNNING'}
steps=12 if a.n==32 else 50
restart_every=2 if a.n==32 else 10
snapshot_every=3 if a.n==32 else 15

def save(): (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
def cmd(args,**kw):return subprocess.run(list(map(str,args)),**kw)
def run(name,method='alvelius',writers=4,count=None,every=None,snapshot=0,overwrite=False,final=True,reduced=False,mode='on',restart='',old=False,template=None,invalid=None,transform=None):
 d=root/name;d.mkdir();s=a.template.read_text() if template is None else template
 count=steps if count is None else count;every=restart_every if every is None else every
 s=re.sub(r'root\s*=\s*"[^"]*";',f'root="{d}/result";',s)
 s=re.sub(r'max_steps\s*=\s*\d+;',f'max_steps={count};',s)
 s=re.sub(r'forcing_method\s*=\s*"[^"]*";',f'forcing_method="{method}";',s)
 s=re.sub(r'from\s*=\s*"[^"]*";',f'from="{restart}";',s)
 s=re.sub(r'snapshots\s*:\s*\{[^}]*\};','',s)
 s=re.sub(r'checkpoints\s*:\s*\{[^}]*\};',f'checkpoints:{{reduced={str(reduced).lower()};every={every};write_final={str(final).lower()};directory="raw/checkpoints";overwrite={str(overwrite).lower()};file="raw/checkpoints/restart.h5";}};',s)
 s=s.replace('tauS = false;',f'tauS = false; snapshots:{{enabled={str(snapshot>0).lower()};every={snapshot};directory="raw/snapshots";}};')
 m=re.search(r'timing\s*:\s*\{[^}]*\}',s);g=re.sub(r'enabled\s*=\s*(true|false);','enabled='+str(mode!='off').lower()+';',m.group());g=re.sub(r'gpu\s*=\s*(true|false);','gpu='+str(mode=='gpu').lower()+';',g);g=re.sub(r'warmup_steps\s*=\s*\d+;','warmup_steps=0;',g);s=s[:m.start()]+g+s[m.end():]
 if transform:s=transform(s)
 if invalid:
  s=invalid(s)
 (d/'run.conf').write_text(s)
 exe=a.baseline_exe if old else a.exe if mode=='on' else a.off_exe if mode=='off' else a.gpu_exe
 print('RUN',name,'writers',writers,flush=True);start=time.monotonic()
 with (d/'solver.log').open('w') as log:
  result=cmd(['mpirun','--bind-to','none','--oversubscribe','-np',4+writers,a.rank_launch,exe],cwd=d,env=dict(os.environ,HIT_IO_RANKS=str(writers)),stdout=log,stderr=subprocess.STDOUT)
 info={'writers':writers,'seconds':time.monotonic()-start,'exit':result.returncode,'steps':count,'restart_every':every,'snapshot_every':snapshot,'overwrite':overwrite,'mode':mode,'reduced':reduced}
 report['cases'][name]=info;save()
 if invalid:
  assert result.returncode!=0,name
  return d/'result'
 assert result.returncode==0,(name,result.returncode)
 assert 'Stopped after' in (d/'solver.log').read_text(),name
 assert not list((d/'result').rglob('*.tmp')),name
 timing=d/'result/performance/timings.csv'
 if timing.exists():info['timers']=list(csv.DictReader(timing.open()));save()
 return d/'result'

def h5same(x,y,keys=None):
 args=['h5diff','-q',x,y]
 if keys:
  for key in keys:
   r=cmd(args+[key,key],capture_output=True,text=True);assert r.returncode==0,(x,y,key,r.stdout,r.stderr)
 else:
  r=cmd(args,capture_output=True,text=True);assert r.returncode==0,(x,y,r.stdout,r.stderr)
def numerical(x,y):
 for f in ['flow.csv','energy_budget.csv']:assert (x/'statistics'/f).read_bytes()==(y/'statistics'/f).read_bytes(),(x,y,f)
 errors={}
 for f in ['energy_spectrum.csv','directional_spectrum.csv','directional_correlation.csv']:
  if not (x/'statistics'/f).exists():continue
  aa=np.genfromtxt(x/'statistics'/f,delimiter=',',names=True,dtype=None,encoding='utf-8');bb=np.genfromtxt(y/'statistics'/f,delimiter=',',names=True,dtype=None,encoding='utf-8');assert aa.shape==bb.shape and aa.dtype.names==bb.dtype.names
  maximum=0.
  for k in aa.dtype.names:
   if aa[k].dtype.kind in 'US':assert np.array_equal(aa[k],bb[k])
   else:
    np.testing.assert_allclose(aa[k],bb[k],rtol=2e-11 if f.startswith('directional') else 1e-12,atol=2e-12 if f.startswith('directional') else 1e-14,equal_nan=True)
    delta=np.abs(aa[k]-bb[k]);maximum=max(maximum,float(np.nanmax(delta)))
  errors[f]=maximum
 h5same(x/'raw/fields/final/velocity.h5',y/'raw/fields/final/velocity.h5');h5same(x/'raw/probes/probes.h5',y/'raw/probes/probes.h5')
 report['checks'][x.parent.name]={'state_scalar_budget_probes':'EXACT','csv_max_errors':errors};save()

def continuation(whole,first,resumed):
 for name in ['flow.csv','energy_budget.csv','energy_spectrum.csv','directional_spectrum.csv','directional_correlation.csv']:
  if not (whole/'statistics'/name).exists():continue
  w=(whole/'statistics'/name).read_text().splitlines()
  f=(first/'statistics'/name).read_text().splitlines()
  r=(resumed/'statistics'/name).read_text().splitlines()
  joined=f+r[1:]
  if name in ['flow.csv','energy_budget.csv']:assert w==joined,name
  else:
   aa=np.genfromtxt(io.StringIO('\n'.join(w)),delimiter=',',names=True,dtype=None,encoding='utf-8')
   bb=np.genfromtxt(io.StringIO('\n'.join(joined)),delimiter=',',names=True,dtype=None,encoding='utf-8')
   assert aa.shape==bb.shape,name
   for k in aa.dtype.names:
    if aa[k].dtype.kind in 'US':assert np.array_equal(aa[k],bb[k])
    else:np.testing.assert_allclose(aa[k],bb[k],rtol=2e-11,atol=2e-12,equal_nan=True)
 with h5py.File(whole/'raw/probes/probes.h5') as w,h5py.File(first/'raw/probes/probes.h5') as f,h5py.File(resumed/'raw/probes/probes.h5') as r:
  for key in ['velocity','time','dt','step','phase_shift']:
   assert np.array_equal(w[key][:],np.concatenate([f[key][:],r[key][:]],axis=0)),key
  assert np.array_equal(w['positions'][:],r['positions'][:])

def checkpoint(result,step,reduced=False,prefix='checkpoint'):
 return result/('raw/snapshots' if prefix=='snapshot' else 'raw/checkpoints')/(f'{prefix}.{step:08d}'+('.reduced' if reduced else '')+'.h5')
def layout(result,reference,every,snap,overwrite,final=True,reduced=False,count=None):
 count=steps if count is None else count
 restart_steps=set(range(every,count+1,every)) if every>0 else set()
 if final:restart_steps.add(count)
 snap_steps=set(range(snap,count+1,snap)) if snap else set()
 expected=[]
 for step in sorted(restart_steps):
  f=result/'raw/checkpoints/restart.h5' if overwrite else checkpoint(result,step,reduced)
  if overwrite and step!=max(restart_steps):continue
  h5same(f,checkpoint(reference,step,reduced));expected.append(f)
 for step in sorted(snap_steps):
  f=checkpoint(result,step,reduced,'snapshot');h5same(f,checkpoint(reference,step,reduced));expected.append(f)
 assert set(result.glob('raw/checkpoints/*.h5'))|set(result.glob('raw/snapshots/*.h5'))==set(expected),result
 if overwrite and restart_steps and max(restart_steps) in snap_steps:
  f=result/'raw/checkpoints/restart.h5';g=checkpoint(result,max(restart_steps),reduced,'snapshot');assert os.path.samefile(f,g) and f.stat().st_nlink==2
 if not overwrite:
  for step in restart_steps&snap_steps:assert os.path.samefile(checkpoint(result,step,reduced),checkpoint(result,step,reduced,'snapshot'))
 info=report['cases'][result.parent.name]
 if info['mode']!='off':
  timer=next(t for t in info['timers'] if t['region']=='checkpoint_capture')
  assert int(timer['calls'])==len(restart_steps|snap_steps),(result,timer,len(restart_steps|snap_steps))
 report['checks'][result.parent.name]['layout']='PASSED; one capture per union of due steps';save()

if a.publication_exe:
 for mode in ['normal','snapshot-collision','temporary-collision']:
  d=root/('publication-'+mode);d.mkdir()
  with (d/'test.log').open('w') as log:r=cmd([a.publication_exe,d,mode],stdout=log,stderr=subprocess.STDOUT)
  assert (r.returncode==0)==(mode=='normal'),mode
  assert (d/'snapshot.00000006.h5').read_text()=='step6'
  if mode=='snapshot-collision':assert (d/'restart.h5').read_text()=='step6'
  if mode=='temporary-collision':assert (d/'restart.h5').read_text()=='step10'
 report['checks']['publication']='PASSED inode lifetime, unpublished-write preservation, collisions'

for method in ['negative_damping','alvelius']:
 cadence=1 if a.n==32 else 5
 baseline=run(method+'-baseline',method=method,every=cadence,snapshot=0,writers=1,old=True)
 control=run(method+'-default',method=method,every=cadence,snapshot=0,writers=1);numerical(control,baseline)
 for f in baseline.glob('raw/checkpoints/*.h5'):h5same(f,control/'raw/checkpoints'/f.name)
 for writers in [0,1,4]:
  x=run(f'{method}-rolling-w{writers}',method=method,writers=writers,snapshot=snapshot_every,overwrite=True)
  numerical(x,baseline);layout(x,baseline,restart_every,snapshot_every,True)
 # Retained numbered restarts and independent snapshots must also share writes.
 x=run(method+'-numbered',method=method,snapshot=snapshot_every);numerical(x,baseline);layout(x,baseline,restart_every,snapshot_every,False)
 x=run(method+'-snapshot-only',method=method,every=0,snapshot=snapshot_every,final=False);numerical(x,baseline);layout(x,baseline,0,snapshot_every,False,False)
 x=run(method+'-final-coincidence',method=method,every=5 if a.n==32 else 15,snapshot=3 if a.n==32 else 10,overwrite=True);numerical(x,baseline);layout(x,baseline,5 if a.n==32 else 15,3 if a.n==32 else 10,True)
 # Reduced storage remains byte-exact against the existing reduced writer;
 # reconstructed warm restarts are compared to that same approximate format.
 reduced_base=run(method+'-reduced-baseline',method=method,every=cadence,reduced=True,old=True,writers=1)
 x=run(method+'-reduced',method=method,every=restart_every,snapshot=snapshot_every,overwrite=True,reduced=True)
 numerical(x,reduced_base);layout(x,reduced_base,restart_every,snapshot_every,True,reduced=True)
 if method=='alvelius':
  for mode in ['off','gpu']:
   x=run('timing-'+mode,mode=mode,snapshot=snapshot_every,overwrite=True);numerical(x,baseline);layout(x,baseline,restart_every,snapshot_every,True)
  # Restart from rolling full and reduced files using fresh output paths.
  split=6 if a.n==32 else 25
  for reduced in [False,True]:
   label='reduced' if reduced else 'full'
   first=run(label+'-split',count=split,every=split,snapshot=split,overwrite=True,reduced=reduced)
   resumed=run(label+'-resumed',count=steps-split,every=0,overwrite=True,restart=str(first/'raw/checkpoints/restart.h5'))
   if not reduced:
    h5same(resumed/'raw/fields/final/velocity.h5',baseline/'raw/fields/final/velocity.h5')
    continuation(baseline,first,resumed)
   else:
    old_first=run('reduced-old-split',count=split,every=split,reduced=True,old=True,writers=1)
    old_resumed=run('reduced-old-resumed',count=steps-split,every=0,old=True,writers=1,restart=str(checkpoint(old_first,split,True)))
    numerical(resumed,old_resumed)
   report['checks'][label+'-restart']='EXACT against continuous full or baseline reduced-format continuation';save()

if a.n==32:
 for label,edit in [
  ('bad-overwrite',lambda s:s.replace('overwrite=true','overwrite="yes"')),
  ('bad-snapshot-every',lambda s:s.replace('enabled=true;every=3;directory="raw/snapshots"','enabled=true;every=0;directory="raw/snapshots"')),
  ('bad-rolling-path',lambda s:s.replace('file="raw/checkpoints/restart.h5"','file="statistics/flow.csv"'))]:
  run(label,count=1,snapshot=3,overwrite=True,invalid=edit)
 # Old snapshots group alias remains compatible, including mixed old groups.
 def legacy(s):
  s=re.sub(r'snapshots\s*:\s*\{[^}]*\};','',s)
  return re.sub(r'checkpoints\s*:\s*\{[^}]*\};','snapshots:{every=1;write_final=true;directory=\"raw/checkpoints\";};',s)
 x=run('legacy-alias',method='negative_damping',every=1,snapshot=0,transform=legacy)
 for f in x.glob('raw/checkpoints/*.h5'):h5same(f,root/'negative_damping-baseline/result/raw/checkpoints'/f.name)
 report['checks']['invalid-configs']='PASSED';save()
else:
 ground=run('ground-truth',method='negative_damping',every=0,writers=4,template=a.ground_template.read_text())
 old=run('ground-truth-baseline',method='negative_damping',every=0,writers=1,template=a.ground_template.read_text(),old=True)
 numerical(ground,old)
 history={}
 for actual,expected in [('flow.csv','statistics_small.dat'),('energy_budget.csv','energy_budget.csv'),('energy_spectrum.csv','energy_spectrum.csv')]:
  aa=np.genfromtxt(ground/'statistics'/actual,delimiter=',',names=True);bb=np.genfromtxt(a.ground_truth/expected,delimiter=',',names=True)[:len(aa)];assert aa.shape==bb.shape
  history[actual]={'exact':bool(np.array_equal(aa,bb)),'within_original_tolerance':all(bool(np.allclose(aa[k],bb[k],rtol=1e-12,atol=1e-14,equal_nan=True)) for k in aa.dtype.names),'max_errors':{k:float(np.nanmax(abs(aa[k]-bb[k]))) for k in aa.dtype.names}}
 report['historical_ground_truth']=history
report['status']='PASSED_STORAGE_CHECKS';save();print(report['status'],flush=True)
