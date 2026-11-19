# Independent Python integer reference for saved production first-stage shifts.
from pathlib import Path
import numpy as np,h5py,json,sys
root=Path(__file__).resolve().parent;stage=sys.argv[1];n=32 if stage=='smoke' else 512
mask=(1<<32)-1
def philox(counter,seed):
 c=list(counter);a=seed&mask;b=seed>>32
 for _ in range(10):
  p=0xd2511f53*c[0];q=0xcd9e8d57*c[2]
  c=[((q>>32)^c[1]^a)&mask,q&mask,((p>>32)^c[3]^b)&mask,p&mask]
  a=(a+0x9e3779b9)&mask;b=(b+0xbb67ae85)&mask
 return c
assert philox([0,0,0,0],0)==[0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8]
results={}
for d in sorted((root/('cases-'+stage)).iterdir()):
 f=d/'result/raw/checkpoints/restart.h5';probes=d/'result/raw/probes/probes.h5'
 if not(f.exists() and probes.exists()):continue
 with h5py.File(f) as h:
  if 'phase_shift_metadata' not in h:continue
  version,varying,selector,seed=map(int,h['phase_shift_metadata'][:]);assert version==1
 if not varying:continue
 om=np.float32(np.float32(2)*np.float32(np.pi)/np.float32(n))
 with h5py.File(probes) as h:
  steps=h['step'][:];observed=h['phase_shift'][:]
 expected=np.array([[np.float32(om*np.float32((philox([int(s)&mask,int(s)>>32,c,0x50485331],seed)[0]>>8)/16777216.0)) for c in range(3)] for s in steps],dtype=np.float64)
 assert np.array_equal(observed,expected),(d,float(np.max(abs(observed-expected))))
 results[d.name]={'samples':len(steps),'seed':seed,'exact_absolute_step_phase_reference':True}
assert len(results)>=8
# Phase changes also affect physical PDFs: require exact split/replay/timing
# output, independently of the checkpoint/probe equality in the main driver.
def pdf(name):
 return np.atleast_1d(np.genfromtxt(root/('cases-'+stage)/name/'result/statistics/velocity_pdf.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
for method in ['negative_damping','alvelius']:
 full=pdf(method+'-varying')
 assert np.array_equal(np.concatenate([pdf(method+'-split'),pdf(method+'-resumed')]),full)
 assert np.array_equal(pdf(method+'-replay'),full)
 assert np.array_equal(pdf(method+'-old'),pdf(method+'-repeated'))
 assert np.array_equal(pdf(method+'-absent'),pdf(method+'-repeated'))
for mode in ['gpu','off']:assert np.array_equal(pdf('varying-timing-'+mode),pdf('alvelius-varying'))
assert np.array_equal(np.concatenate([pdf('repeated-split'),pdf('repeated-resumed')]),pdf('alvelius-repeated'))
assert np.array_equal(np.concatenate([pdf('random-split'),pdf('random-resumed')]),pdf('random-numeric-reference'))
results['physical_PDF_replay_restart_timing_legacy']='EXACT'
(root/(stage+'-independent-phase-reference.json')).write_text(json.dumps(results,indent=2)+'\n')
print('INDEPENDENT_PHASE_REFERENCE_PASSED',stage,len(results))
