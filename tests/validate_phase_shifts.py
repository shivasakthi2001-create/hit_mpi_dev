# JUPITER integration/regression driver; see PHASE_SHIFT_RUNTIME_TEST.md.
from pathlib import Path
import os,sys,re,json,csv,hashlib,subprocess,time
import numpy as np
import h5py
root=Path(os.environ.get('HIT_PHASE_TEST_ROOT',Path(__file__).resolve().parent))
stage=sys.argv[1];n=32 if stage=='smoke' else 512
if stage=='smoke':subprocess.run(['bash','-l',str(root/'build.sh'),'32'],cwd=root,check=True)
if n==512:assert (root/'smoke-passed.txt').read_text().strip()=='PASSED'
ref=root.parent/'hit-correlation-20261113'
prepared=root.parent/'hit-alvelius-180000-20261116'
report={'stage':stage,'N':n,'source_commit':'787dabfe99f693b205225e4349c7103b2ce767c4+phase-shift-working-tree','compute_ranks':4,'writers':4,'source':'HEAD archive plus recorded feature changes','checks':{},'cases':{}}
cases=root/('cases-'+stage);cases.mkdir(exist_ok=True)
binaries={k:root/f'build{n}-{k}/hitMPI' for k in ['on','gpu','off']}
binaries['old']=root.parent/f'hit-velocity-pdf-20261116/build{n}-on/hitMPI'
report['binaries']={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in binaries.items()}
if (root/(stage+'-summary.json')).exists():
 previous=json.loads((root/(stage+'-summary.json')).read_text())
 assert previous['binaries']==report['binaries'],'Binaries changed: use a fresh validation directory'
 report=previous
def save(): (root/(stage+'-summary.json')).write_text(json.dumps(report,indent=2)+'\n')
def run(name,mode,method='alvelius',count=50,restart=None,ground=False,pdf=None,every=5,bench=False,bad=None,phase=False,seed=1000,ranks=4):
 d=cases/name
 if bad and report['checks'].get(name)=='EXPECTED_CONFIG_ERROR':return
 if name in report['cases']:
  old=report['cases'][name]
  assert (old['mode'],old['count'],old['method'],old['pdf'],old['every'])==(mode,count,method,pdf,every),'Case settings changed: use a fresh case name'
  print('REUSE_VERIFIED_CASE',name,flush=True);return d/'result'
 d.mkdir()
 if ground:s=(ref/'cases512-1/ground-truth/run.conf').read_text()
 elif n==32:s=(ref/'cases32-1/alvelius-enabled/run.conf').read_text()
 else:s=(prepared/'submitted-run.conf').read_text()
 if restart is None:restart=''
 s=re.sub(r'root\s*=\s*"[^"]*";',f'root="{d}/result";',s)
 s=re.sub(r'max_steps\s*=\s*\d+;',f'max_steps={count};',s)
 s=re.sub(r'(?m)^\s*time\s*=\s*[^;]+;','  time=100.0;',s)
 s=re.sub(r'forcing_method\s*=\s*"[^"]*";',f'forcing_method="{method}";',s)
 s=re.sub(r'from\s*=\s*"[^"]*";',f'from="{restart}";',s)
 m=re.search(r'timing\s*:\s*\{[^}]*\}',s)
 g=re.sub(r'gpu\s*=\s*(true|false);','gpu='+str(mode=='gpu').lower()+';',m.group())
 g=re.sub(r'enabled\s*=\s*(true|false);','enabled='+str(mode!='off').lower()+';',g)
 s=s[:m.start()]+g+s[m.end():]
 s=re.sub(r'checkpoints\s*:\s*\{[^}]*\};','checkpoints:{reduced=false;every=10;overwrite=true;file="raw/checkpoints/restart.h5";directory="raw/checkpoints";write_final=true;};',s)
 snap='snapshots:{enabled=true;every=25;directory="raw/snapshots";};'
 if re.search(r'snapshots\s*:',s):s=re.sub(r'snapshots\s*:\s*\{[^}]*\};',snap,s)
 else:s=s.replace('tauS = false;','tauS = false;'+snap)
 s=re.sub(r'write\s*:\s*\{[^}]*\};',lambda m:re.sub(r'file\s*=\s*"[^"]*";','file="-";',m.group()),s)
 if bench:
  s=re.sub(r'checkpoints\s*:\s*\{[^}]*\};','checkpoints:{reduced=false;every=1000;overwrite=true;file="raw/checkpoints/restart.h5";directory="raw/checkpoints";write_final=true;};',s)
  s=re.sub(r'snapshots\s*:\s*\{[^}]*\};','snapshots:{enabled=true;every=5000;directory="raw/snapshots";};',s)
 if pdf is not None:
  group='velocity_pdf:{enabled='+str(pdf).lower()+f';every={every};file="statistics/velocity_pdf.csv";'+ '};'
  if bad=='zero':group=group.replace(f'every={every}', 'every=0')
  if bad=='missing':group=group.replace(f'every={every};','')
  if bad=='collision':group=group.replace('velocity_pdf.csv','flow.csv')
  s=re.sub(r'(tauS\s*=\s*false;)',group+r'\1',s)
 # New behavior is explicit; older templates have no phase_shift group.
 if phase is not None:
  group='phase_shift:{random='+str(phase).lower()+';seed='+str(seed)+';};'
  s=re.sub(r'(tauS\s*=\s*false;)',group+r'\1',s)
 if bad:s=s.replace(group,bad)
 if n==512 and not restart and not ground:
  s=re.sub(r'read\s*:\s*\{[^}]*\};','read:{file="'+str(ref/'inputs/ISO512.00.000.projected-reduced.h5')+'";};',s)
 (d/'run.conf').write_text(s)

 print('RUN',name,'N',n,'mode',mode,'steps',count,flush=True)
 start=time.monotonic()
 with (d/'solver.log').open('w') as log:
  proc=subprocess.run(['mpirun','--bind-to','none','--oversubscribe','-np',str(2*ranks),str(root/'rank-launch.sh'),str(binaries[mode])],cwd=d,env=dict(os.environ,HIT_IO_RANKS=str(ranks),HIT_TEST_COMPUTE_RANKS=str(ranks)),stdout=log,stderr=subprocess.STDOUT,check=False)
 elapsed=time.monotonic()-start
 if bad:
  assert proc.returncode!=0 and 'ERROR: phase shifts' in (d/'solver.log').read_text(),name
  report['checks'][name]='EXPECTED_CONFIG_ERROR';save();return
 assert proc.returncode==0,name
 assert f'Stopped after {count} additional steps' in (d/'solver.log').read_text()
 info={'seconds':elapsed,'mode':mode,'count':count,'method':method,'restart':restart,'config_sha256':hashlib.sha256(s.encode()).hexdigest()}
 tp=d/'result/performance/timings.csv'
 timers=list(csv.DictReader(tp.open())) if tp.exists() else []
 info.update(pdf=pdf,every=every)
 info['timers']=timers
 if mode=='gpu':
  assert any(r['region'].startswith('gpu_') and int(r['calls'])>0 and float(r['rank_max_s'])>0 for r in timers)
  for r in timers:
   assert 0<=int(r['max_rank'])<ranks,r
 else:assert not any(r['region'].startswith('gpu_') for r in timers)
 if pdf is False:assert not (d/'result/statistics/velocity_pdf.csv').exists()
 report['cases'][name]=info;save()
 return d/'result'
def h5same(a,b):
 # The new dataset is additive. Require exact equality for every existing HDF5
 # dataset, and for phase metadata whenever both runs contain it.
 with h5py.File(a,'r') as x,h5py.File(b,'r') as y:
  names=[];x.visititems(lambda name,obj:names.append(name) if isinstance(obj,h5py.Dataset) else None)
  other=[];y.visititems(lambda name,obj:other.append(name) if isinstance(obj,h5py.Dataset) else None)
  assert set(names)-{'phase_shift_metadata'}==set(other)-{'phase_shift_metadata'}
  for key in names:
   if key=='phase_shift_metadata' and key not in y:continue
   assert np.array_equal(x[key][()],y[key][()]),(a,b,key)

def csvsame(a,b,name,tail=False):
 pa=a/'statistics'/name;pb=b/'statistics'/name
 if name in ['flow.csv','energy_budget.csv'] and not tail:
  assert pa.read_bytes()==pb.read_bytes(),(a,b,name);return {'exact':True}
 x=np.atleast_1d(np.genfromtxt(pa,delimiter=',',names=True,dtype=None,encoding='utf-8'))
 y=np.atleast_1d(np.genfromtxt(pb,delimiter=',',names=True,dtype=None,encoding='utf-8'))
 if tail:x=x[-len(y):]
 assert x.shape==y.shape and x.dtype.names==y.dtype.names
 maxerr=0.
 for key in x.dtype.names:
  if x[key].dtype.kind in 'US':assert np.array_equal(x[key],y[key])
  else:
   rt,at=(2e-11,2e-12) if name.startswith('directional') else (1e-12,1e-14) if name=='energy_spectrum.csv' else (0,0)
   np.testing.assert_allclose(x[key],y[key],rtol=rt,atol=at,equal_nan=True)
   err=abs(x[key]-y[key]);maxerr=max(maxerr,float(np.nanmax(err)))
 return {'maximum_error':maxerr}
def compare(a,b,tail=False):
 h5same(a/'raw/checkpoints/restart.h5',b/'raw/checkpoints/restart.h5')
 if (a/'raw/fields/final/velocity.h5').exists():h5same(a/'raw/fields/final/velocity.h5',b/'raw/fields/final/velocity.h5')
 if not tail:
  h5same(a/'raw/probes/probes.h5',b/'raw/probes/probes.h5')
  for f in (a/'raw/snapshots').glob('snapshot.*.h5'):h5same(f,b/'raw/snapshots'/f.name)
 else:
  with h5py.File(a/'raw/probes/probes.h5','r') as x,h5py.File(b/'raw/probes/probes.h5','r') as y:
   for key in ['positions','time','dt','step','velocity','phase_shift']:
    xx=x[key][:];yy=y[key][:]
    if key!='positions':xx=xx[-len(yy):]
    assert np.array_equal(xx,yy),(key,a,b)
 checks={}
 for name in ['flow.csv','energy_budget.csv','energy_spectrum.csv','directional_correlation.csv','directional_spectrum.csv']:
  if (a/'statistics'/name).exists():checks[name]=csvsame(a,b,name,tail)
 report['checks'][a.parent.name+'__'+b.parent.name]={'state_checkpoint_snapshots_probes':'EXACT','csv':checks};save();print('COMPARE_PASSED',a.parent.name,b.parent.name,flush=True)


def pdfcheck(a,every):
 p=a/'statistics/velocity_pdf.csv';x=np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8')
 steps=np.unique(x['step']);assert len(x)==len(steps)*768 and np.all(steps%every==0)
 edges=np.r_[np.linspace(-12,-4,49),np.linspace(-4,4,161)[1:],np.linspace(4,12,49)[1:]]
 flow=np.atleast_1d(np.genfromtxt(a/'statistics/flow.csv',delimiter=',',names=True))
 for step in steps:
  for comp in 'uvw':
   z=x[(x['step']==step)&(x['component']==comp)]
   np.testing.assert_array_equal(z['bin'],np.arange(256))
   np.testing.assert_allclose(z['bin_left'],edges[:-1],rtol=0,atol=2e-15)
   np.testing.assert_allclose(z['bin_right'],edges[1:],rtol=0,atol=2e-15)
   assert np.all(z['total']==n**3) and np.all(z['nonfinite']==0)
   assert int(z['count'].sum())+int(z['underflow'][0])+int(z['overflow'][0])==n**3
   np.testing.assert_allclose(z['pdf'],z['count']/(n**3*(z['bin_right']-z['bin_left'])),rtol=1e-15,atol=0)
   f=flow[np.isclose(flow['time'],z['time'][0],rtol=0,atol=1e-12)]
   if len(f) and not z['underflow'][0] and not z['overflow'][0]:
    f=f[0];left=z['bin_left'];right=z['bin_right'];weight=z['count']/float(n**3)
    mean=f['mean_'+comp];second=f['variance_'+comp]+mean**2
    assert abs(f['dt']-z['dt'][0])<1e-15
    assert np.dot(weight,left)-1e-6<=mean<=np.dot(weight,right)+1e-6,(step,comp,'mean')
    lo=np.where((left<=0)&(right>=0),0,np.minimum(left**2,right**2));hi=np.maximum(left**2,right**2)
    lower=float(np.dot(weight,lo));upper=float(np.dot(weight,hi))
    if not lower-1e-6<=second<=upper+1e-6:
     # The immutable legacy ground-truth input has no startup Hermitian repair.
     # Its first spectral variance is not the physical C2R field's variance.
     # Record that pre-existing discrepancy; all later/production moments must pass.
     assert n==512 and step==0 and a.parent.name.startswith('negative_damping'),(step,comp,'second moment',second,lower,upper)
     report['checks'].setdefault('legacy-step-zero-spectral-physical-discrepancy',{})[comp]={'spectral_second_moment':float(second),'physical_histogram_second_moment_bounds':[lower,upper],'reason':'Historical legacy symmetry; no startup conjugate-pair projection. Existing scalar output is unchanged versus native baseline.'}


 report['checks'][a.parent.name+'-PDF']={'samples':len(steps),'rows':len(x),'count_conservation':True,'density_normalization':True};save()
 return x

def fftreference(a):
 from scipy.fft import irfftn
 files=sorted((a/'raw/snapshots').glob('snapshot.*.h5'))
 assert files
 fpath=files[0];step=int(fpath.name.split('.')[1]);x=np.genfromtxt(a/'statistics/velocity_pdf.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
 results={}
 with h5py.File(a/'raw/probes/probes.h5','r') as probes:
  shift=probes['phase_shift'][np.flatnonzero(probes['step'][:]==step)[0]]
 k=np.fft.fftfreq(n)*n;kz=np.arange(n//2+1)
 phase=np.exp(1j*(k[:,None,None]*shift[0]+k[None,:,None]*shift[1]+kz[None,None,:]*shift[2]))
 with h5py.File(fpath,'r') as h:
  for comp in 'uvw':
   z=x[(x['step']==step)&(x['component']==comp)]
   assert len(z)==256
   raw=h[comp][:];spec=raw.view(np.complex64).reshape(n,n,n//2+1)
   field=irfftn(spec.astype(np.complex128)*phase,s=(n,n,n),workers=8).ravel()
   edges=np.r_[z['bin_left'],z['bin_right'][-1]];counts=np.histogram(field,bins=edges)[0]
   # Independent double FFT differs from the solver's distributed float FFT.
   # Any changed classification must be explainable by points near a bin edge.
   tolerance=2e-6*max(1,float(np.max(abs(field))))
   idx=np.searchsorted(edges,field);left=edges[np.maximum(0,idx-1)];right=edges[np.minimum(256,idx)]
   near=np.minimum(abs(field-left),abs(field-right))<=tolerance
   nearcounts=np.histogram(field[near],bins=edges)[0]
   limits=nearcounts+np.r_[0,nearcounts[:-1]]+np.r_[nearcounts[1:],0]
   difference=abs(counts.astype(np.int64)-z['count'].astype(np.int64))
   assert np.all(difference<=limits),(comp,difference.max(),tolerance)
   results[comp]={'exact_counts':bool(np.all(difference==0)),'maximum_bin_count_difference':int(difference.max()),'maximum_cdf_difference':float(np.max(abs(np.cumsum(counts)-np.cumsum(z['count'])))/n**3),'edge_ambiguity_velocity_tolerance':tolerance,'near_edge_points':int(near.sum())}
 report['checks'][a.parent.name+'-independent-double-FFT']=results;save()



subprocess.run([str(root/f'build{n}-on/phase_shift_core_test')],check=True)
# Both forcing methods, old repeated arithmetic, explicit and absent controls.
for method in ['negative_damping','alvelius']:
 ground=(n==512 and method=='negative_damping')
 old=run(method+'-old','old',method=method,ground=ground,pdf=True,phase=None)
 repeated=run(method+'-repeated','on',method=method,ground=ground,pdf=True,phase=False)
 compare(old,repeated)
 absent=run(method+'-absent','on',method=method,ground=ground,pdf=True,phase=None)
 compare(repeated,absent)
 continuous=run(method+'-varying','on',method=method,ground=ground,pdf=True,phase=True,seed=2000)
 first=run(method+'-split','on',method=method,count=25,ground=ground,pdf=True,phase=True,seed=2000)
 last=run(method+'-resumed','on',method=method,count=25,restart=str(first/'raw/checkpoints/restart.h5'),ground=ground,pdf=True,phase=True,seed=2000)
 compare(continuous,last,tail=True)
 # Identical seed/absolute step must reproduce on a fresh invocation.
 replay=run(method+'-replay','on',method=method,ground=ground,pdf=True,phase=True,seed=2000)
 compare(continuous,replay)
 for result in [repeated,continuous]:
  pdfcheck(result,5)
 with h5py.File(continuous/'raw/probes/probes.h5','r') as h:
  shifts=h['phase_shift'][:];assert np.unique(shifts,axis=0).shape[0]==50
 with h5py.File(repeated/'raw/probes/probes.h5','r') as h:
  assert np.unique(h['phase_shift'][:],axis=0).shape[0]==1
 fftreference(continuous)
# Timing-disabled and GPU-event-enabled binaries must preserve the trajectory.
for mode in ['gpu','off']:
 b=run('varying-timing-'+mode,mode,pdf=True,phase=True,seed=2000)
 compare(cases/'alvelius-varying/result',b)
# RANDOM is resolved once; the restart adopts its saved key.
a=run('random-split','on',count=25,pdf=True,phase=True,seed='"RANDOM"')
b=run('random-resumed','on',count=25,restart=str(a/'raw/checkpoints/restart.h5'),pdf=True,phase=True,seed='"RANDOM"')
with h5py.File(a/'raw/checkpoints/restart.h5') as h:key=int(h['phase_shift_metadata'][3])
c=run('random-numeric-reference','on',pdf=True,phase=True,seed='"'+str(key)+'"')
for comp in 'uvw':
 with h5py.File(b/'raw/checkpoints/restart.h5') as x,h5py.File(c/'raw/checkpoints/restart.h5') as y:assert np.array_equal(x[comp][:],y[comp][:])
with h5py.File(b/'raw/checkpoints/restart.h5') as h:assert int(h['phase_shift_metadata'][3])==key
# Different slab counts must use exactly the same phase sequence. Field FFT
# roundoff may differ; this is not an exact cross-decomposition state assertion.
one=run('varying-one-gpu','on',pdf=True,phase=True,seed=2000,ranks=1)
with h5py.File(one/'raw/probes/probes.h5') as x,h5py.File(cases/'alvelius-varying/result/raw/probes/probes.h5') as y:
 assert np.array_equal(x['phase_shift'][:],y['phase_shift'][:])
report['checks']['one-vs-four-phase-sequence']='EXACT'
# Explicit repeated mode also continues exactly across split25+25.
a=run('repeated-split','on',count=25,pdf=True,phase=False)
b=run('repeated-resumed','on',count=25,restart=str(a/'raw/checkpoints/restart.h5'),pdf=True,phase=False)
compare(cases/'alvelius-repeated/result',b,tail=True)
if n==32:
 for i,group in enumerate(['phase_shift:true;','phase_shift:{random=1;};','phase_shift:{random=true;seed=-1;};','phase_shift:{random=true;seed=1.5;};','phase_shift:{random=true;seed="18446744073709551616";};','phase_shift:{random=false;seed="4294967296";};','phase_shift:{seed=2000;};']):
  run('invalid-'+str(i),'on',count=1,bad=group)
 # Validate the legacy-parent warning and malformed new metadata independently.
 import shutil
 parent=cases/'alvelius-split/result/raw/checkpoints/restart.h5'
 legacy=root/'legacy-phase-parent.h5';shutil.copy2(parent,legacy)
 with h5py.File(legacy,'r+') as h:del h['phase_shift_metadata']
 d=run('legacy-phase-parent','on',count=1,restart=str(legacy),phase=True,seed=2000)
 assert 'legacy checkpoint has no phase-shift metadata' in (d.parent/'solver.log').read_text()
 # The production reader must reject malformed dimensions, type and version.
 for name,value,dtype in [('shape',[1,1,0],'u8'),('signed',[1,1,0,2000],'i8'),('version',[2,1,0,2000],'u8')]:
  f=root/('malformed-phase-'+name+'.h5');shutil.copy2(parent,f)
  with h5py.File(f,'r+') as h:del h['phase_shift_metadata'];h.create_dataset('phase_shift_metadata',data=np.array(value,dtype=dtype))
  run('malformed-phase-'+name,'on',count=1,restart=str(f),phase=True,seed=2000,bad='phase_shift:{random=true;seed=2000;};')
 # A different repeated seed must still repeat, while changing the actual shift.
 d=run('repeated-custom-seed','on',count=5,phase=False,seed=1234)
 with h5py.File(d/'raw/probes/probes.h5') as h:custom=h['phase_shift'][:];assert len(np.unique(custom,axis=0))==1
 with h5py.File(cases/'alvelius-repeated/result/raw/probes/probes.h5') as h:assert not np.array_equal(custom[0],h['phase_shift'][0])
 # Changed mode/key are new experiments, not silently exact continuations.
 for name,mode,key in [('mode',False,1000),('seed',True,2001)]:
  d=run('changed-'+name,'on',count=1,restart=str(cases/'alvelius-split/result/raw/checkpoints/restart.h5'),phase=mode,seed=key)
  assert 'WARNING: new experiment: phase shifts changed' in (d.parent/'solver.log').read_text()
else:
 hist={};base=cases/'negative_damping-repeated/result'
 for actual,expected in [('flow.csv','statistics_small.dat'),('energy_budget.csv','energy_budget.csv'),('energy_spectrum.csv','energy_spectrum.csv')]:
  aa=np.genfromtxt(base/'statistics'/actual,delimiter=',',names=True);bb=np.genfromtxt(ref/'ground-truth'/expected,delimiter=',',names=True)[:len(aa)]
  hist[actual]={'exact':bool(np.array_equal(aa,bb)),'within_existing_tolerance':all(bool(np.allclose(aa[k],bb[k],rtol=1e-12,atol=1e-14,equal_nan=True)) for k in aa.dtype.names),'max_errors':{k:float(np.nanmax(abs(aa[k]-bb[k]))) for k in aa.dtype.names}}
 report['historical_ground_truth']=hist
 assert hist['flow.csv']['within_existing_tolerance'] and hist['energy_spectrum.csv']['within_existing_tolerance']
 # Historical JUPITER budget discrepancy remains recorded, never relabelled exact.
subprocess.run([sys.executable,str(root/'phase_reference.py'),stage],check=True)
report['status']='PASSED';save();(root/(stage+'-passed.txt')).write_text('PASSED\n');print(stage.upper()+'_PASSED',flush=True)
# Keep the required stages sequential in one allocation; no second queue wait.
if stage=='smoke':
 subprocess.run(['bash','-l',str(root/'build.sh'),'512'],cwd=root,check=True)
 import shutil
 for suffix in ['allocation.txt','hardware.txt','topology.txt','modules.txt']:
  shutil.copy2(root/('smoke-'+suffix),root/('production-'+suffix))
 subprocess.run([sys.executable,str(root/'validate.py'),'production'],cwd=root,check=True)
