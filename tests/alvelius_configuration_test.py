"""Runtime Alvelius config/rest-state checks; run after basic N=32 smoke."""
# Change one runtime control per isolated short run. Valid cases check finite
# outputs and sampled input power; invalid cases must terminate with failure.
# This is a configuration/rest-state smoke test, not stationary-flow validation.
from pathlib import Path
import ctypes as c,csv,json,math,re,subprocess,sys
import numpy as np
exe=Path(sys.argv[1]).resolve();template=Path(sys.argv[2]).read_text();root=Path(sys.argv[3]).resolve();root.mkdir(parents=True,exist_ok=True)
# Create the zero-velocity fixture through the cluster HDF5 C libraries, avoiding
# a Python h5py dependency on the compute node. Its u dataset is reused for U/V/W.
h=c.CDLL('libhdf5.so',mode=c.RTLD_GLOBAL);hl=c.CDLL('libhdf5_hl.so');h.H5open()
h.H5Fcreate.argtypes=[c.c_char_p,c.c_uint,c.c_longlong,c.c_longlong];h.H5Fcreate.restype=c.c_longlong;h.H5Fclose.argtypes=[c.c_longlong]
hl.H5LTmake_dataset_float.argtypes=[c.c_longlong,c.c_char_p,c.c_int,c.POINTER(c.c_ulonglong),c.POINTER(c.c_float)]
n=int(re.search(r'NSS\s*=\s*(\d+)',template).group(1));dims=(c.c_ulonglong*3)(n,n,n+2);zero=np.zeros((n,n,n+2),np.float32)
zero_file=root/'zero.h5';f=h.H5Fcreate(str(zero_file).encode(),2,0,0);assert f>=0
assert hl.H5LTmake_dataset_float(f,b'u',3,dims,zero.ctypes.data_as(c.POINTER(c.c_float)))>=0;assert h.H5Fclose(f)>=0
report={}
# Exercise band, peak, width and shared power individually, then the independent
# enable flag and forcing from rest. The remaining cases are intentionally invalid.
cases=[('band3',{'k_max':'3.0'}),('peak1',{'k_peak':'1.0'}),('width01',{'sigma':'0.1'}),('power2',{'energy_in':'2.0'}),('off',{'forcing':'false'}),('rest',{}),('zero-power',{'energy_in':'0.0'}),('negative-width',{'sigma':'-1.0'}),('bad-peak',{'k_peak':'2.0'}),('bad-method',{'forcing_method':'"wrong"'}),('bad-seed',{'forcing_seed':'-1'}),('legacy-alvelius',{'symmetry':'"legacy"'})]
for name,changes in cases:
 d=root/name;d.mkdir();s=re.sub(r'root\s*=\s*"[^"]*";', 'root="'+str(d/'result')+'";',template)
 s=re.sub(r'max_steps\s*=\s*\d+;','max_steps=4;',s)
 s=re.sub(r'stats_every\s*=\s*\d+;','stats_every=1;',s)
 s=re.sub(r'(energy_budget\s*:\s*\{[^}]*every\s*=)\s*\d+',r'\g<1> 1',s)
 # Match configuration assignments rather than commented examples of a key.
 for key,value in changes.items():
  pattern=r'(?m)^([^#\n]*?)\b'+key+r'\s*=\s*[^;\n]+;'
  s,count=re.subn(pattern,lambda m:m.group(1)+key+'='+value+';',s);assert count,(name,key)
 # At rest Alvelius uses a free phase and the finite viscous timestep bound;
 # normalization must not divide by the initial kinetic energy.
 if name=='rest':s=re.sub(r'read\s*:\s*\{[^}]*\}', 'read:{U="'+str(zero_file)+'";V="'+str(zero_file)+'";W="'+str(zero_file)+'";}',s)
 (d/'run.conf').write_text(s)
 with (d/'solver.log').open('w') as out:r=subprocess.run(['mpirun','--bind-to','none','-np','2',str(exe)],cwd=d,stdout=out,stderr=subprocess.STDOUT)
 # A nonzero process status is required for invalid inputs. Successful cases
 # additionally inspect generated diagnostics rather than trusting exit status.
 invalid=name in ['zero-power','negative-width','bad-peak','bad-method','bad-seed','legacy-alvelius']
 if invalid:assert r.returncode!=0,name;report[name]={'rejected':True};continue
 assert r.returncode==0,name
 rows=list(csv.DictReader((d/'result/statistics/flow.csv').open()));assert len(rows)==4,(name,len(rows))
 for row in rows:
  for key in ['time','tke','mean_dissipation','dt','max_speed']:assert math.isfinite(float(row[key])),(name,key)
 # Check calculated production, not a repeated config target: disabled force
 # must yield zero, and the shared energy_in=2 fixture must yield approximately 2.
 budget=list(csv.DictReader((d/'result/statistics/energy_budget.csv').open()));target=0 if name=='off' else 2 if name=='power2' else 1
 err=max(abs(float(row['power_input'])-target) for row in budget);assert err<5e-5,(name,err)
 report[name]={'max_power_error':err,'completed_steps':4}
print(json.dumps(report,indent=2));(root/'configuration-results.json').write_text(json.dumps(report,indent=2));print('ALVELIUS_CONFIG_AND_REST_PASSED')
