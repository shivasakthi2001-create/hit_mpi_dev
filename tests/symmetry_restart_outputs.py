"""Compare continuous/split statistics, spectra and probe outputs.
Usage: python3 tests/symmetry_restart_outputs.py CONTINUOUS FIRST RESUMED OUT
The existing checkpoint schema does not persist accumulated diagnostic histories;
report those differences while requiring exact instantaneous values and probes.
"""
from pathlib import Path
import csv,json,subprocess,sys,math
import numpy as np
continuous,first,resumed,out=[Path(p).resolve() for p in sys.argv[1:]];out.mkdir(parents=True,exist_ok=True)
def rows(p):return list(csv.DictReader(p.open()))
report={}
for name,instant in [('flow.csv',None),('energy_budget.csv',{'step','time','tke','power_input','dissipation'})]:
 a=rows(continuous/'statistics'/name);b=rows(first/'statistics'/name)+rows(resumed/'statistics'/name);assert len(a)==len(b)
 instant=instant if instant is not None else set(a[0])-{'accumulated_turnovers'}
 for x,y in zip(a,b):
  assert x.keys()==y.keys()
  for key in instant:assert x[key]==y[key],(name,key,x[key],y[key])
 history={};undefined={}
 for key in a[0]:
  if key in instant:continue
  pairs=[(float(x[key]),float(y[key])) for x,y in zip(a,b)]
  history[key]=max([abs(x-y) for x,y in pairs if math.isfinite(x) and math.isfinite(y)] or [0.])
  undefined[key]=sum(math.isfinite(x)!=math.isfinite(y) for x,y in pairs)
 report[name]={'instantaneous':'exact','history_max_abs_finite_difference':history,'history_validity_mismatch_count':undefined}
# Preserve the original sample order; do not interpolate or normalize data.
a=np.genfromtxt(continuous/'statistics/energy_spectrum.csv',delimiter=',',names=True)
b=np.concatenate([np.atleast_1d(np.genfromtxt(p/'statistics/energy_spectrum.csv',delimiter=',',names=True)) for p in [first,resumed]])
assert a.shape==b.shape and a.dtype.names==b.dtype.names
report['spectrum_max_abs_difference']=0.
for key in a.dtype.names:
 report['spectrum_max_abs_difference']=max(report['spectrum_max_abs_difference'],float(np.max(abs(a[key]-b[key]))))
 assert np.allclose(a[key],b[key],rtol=1e-12,atol=1e-14),(key,report['spectrum_max_abs_difference'])
# h5dump emits native bytes so this checker does not require Python h5py on
# compute nodes. Check every stored sample and the unchanged probe positions.
for key,dtype in [('velocity',np.float32),('positions',np.float64),('phase_shift',np.float64),('time',np.float64),('dt',np.float64),('step',np.int64)]:
 arrays=[]
 for label,p in [('continuous',continuous),('first',first),('resumed',resumed)]:
  binary=out/(label+'-'+key+'.bin');subprocess.run(['h5dump','-d',key,'-b','NATIVE','-o',str(binary),str(p/'raw/probes/probes.h5')],stdout=subprocess.DEVNULL,check=True)
  arrays.append(np.fromfile(binary,dtype))
 if key=='positions':assert np.array_equal(arrays[0],arrays[1]) and np.array_equal(arrays[0],arrays[2]),key
 else:assert np.array_equal(arrays[0],np.concatenate(arrays[1:])),key
report['probes']='all datasets exact after concatenating samples'
(out/'restart-output-summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('SYMMETRY_RESTART_OUTPUTS_PASSED')
