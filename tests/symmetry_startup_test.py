"""N=32 startup/restart and completed-step schedule checks.
Run in a two-GPU allocation with timing enabled:
python3 tests/symmetry_startup_test.py EXE TEMPLATE_CONFIG OUTPUT_DIR
Uses full checkpoints, h5diff, and the loaded HDF5 library via ctypes.
"""
from pathlib import Path
import ctypes as c,ctypes.util,csv,re,shutil,subprocess,sys
exe=Path(sys.argv[1]).resolve();template=Path(sys.argv[2]).read_text();root=Path(sys.argv[3]).resolve();root.mkdir(parents=True,exist_ok=True)
def run(name,steps,restart='',success=True):
 d=root/name;d.mkdir();s=re.sub(r'root\s*=\s*"[^"]*";',f'root="{d}/result";',template)
 s=re.sub(r'max_steps\s*=\s*\d+;',f'max_steps={steps};',s)
 s=re.sub(r'from\s*=\s*"[^"]*";',f'from="{restart}";',s)
 s=re.sub(r'warmup_steps\s*=\s*\d+;','warmup_steps=0;',s)
 (d/'run.conf').write_text(s)
 with (d/'solver.log').open('w') as f:r=subprocess.run(['mpirun','--bind-to','none','-np','2',str(exe)],cwd=d,stdout=f,stderr=subprocess.STDOUT)
 assert (r.returncode==0)==success,(name,r.returncode)
 return d/'result'
# A fresh run performs startup repair before the timer and no redundant repair
# during completed steps 1..6; a full checkpoint must resume without mutation.
a=run('continuous',6);b=run('first',3);checkpoint=b/'raw/checkpoints/checkpoint.00000003.h5';d=run('resumed',3,str(checkpoint))
for key in ['u','v','w','time','nu','n_file']:subprocess.run(['h5diff','-q',str(a/'raw/fields/final/velocity.h5'),str(d/'raw/fields/final/velocity.h5'),key,key],check=True)
for name in ['continuous','first','resumed']:
 timers={r['region']:r for r in csv.DictReader((root/name/'result/performance/timings.csv').open())}
 assert 'symmetry_mpi' not in timers or int(timers['symmetry_mpi']['calls'])==0,name
# Mutate a COPY of a checkpoint counter to exercise the 1000-step boundary
# without a long integration. The saved field itself is unchanged.
h=c.CDLL(ctypes.util.find_library('hdf5'));hid=c.c_longlong
for name in ['H5Fopen','H5Dopen2','H5Dget_space','H5Screate_simple']:getattr(h,name).restype=hid
h.H5Fopen.argtypes=[c.c_char_p,c.c_uint,hid];h.H5Dopen2.argtypes=[hid,c.c_char_p,hid]
h.H5Dget_space.argtypes=[hid];h.H5Screate_simple.argtypes=[c.c_int,c.POINTER(c.c_ulonglong),c.c_void_p]
h.H5Sselect_hyperslab.argtypes=[hid,c.c_int,c.POINTER(c.c_ulonglong),c.c_void_p,c.POINTER(c.c_ulonglong),c.c_void_p]
h.H5Dwrite.argtypes=[hid,hid,hid,hid,hid,c.c_void_p]
for name in ['H5Sclose','H5Dclose','H5Fclose']:getattr(h,name).argtypes=[hid]
h.H5open()
def modify(path,key,value,typevar,start=None):
 f=h.H5Fopen(str(path).encode(),1,0);dataset=h.H5Dopen2(f,key.encode(),0);assert f>=0 and dataset>=0
 file_space=mem_space=0
 if start is not None:
  file_space=h.H5Dget_space(dataset);offset=(c.c_ulonglong*len(start))(*start);count=(c.c_ulonglong*len(start))(*([1]*len(start)))
  assert h.H5Sselect_hyperslab(file_space,0,offset,None,count,None)>=0
  mem_space=h.H5Screate_simple(len(start),count,None)
 assert h.H5Dwrite(dataset,hid.in_dll(h,typevar).value,mem_space,file_space,0,c.byref(value))>=0
 if start is not None:h.H5Sclose(mem_space);h.H5Sclose(file_space)
 h.H5Dclose(dataset);h.H5Fclose(f)
for counter,steps,expected in [(998,1,0),(999,2,1),(1000,1,0)]:
 parent=root/f'counter-{counter}.h5';shutil.copyfile(checkpoint,parent);modify(parent,'n_file',c.c_uint(counter),'H5T_NATIVE_UINT_g')
 out=run(f'boundary-{counter}',steps,str(parent));timers={r['region']:r for r in csv.DictReader((out/'performance/timings.csv').open())}
 assert int(timers.get('symmetry_mpi',{'calls':0})['calls'])==expected,(counter,timers.get('symmetry_mpi'))
# Corrupt one non-self-conjugate coefficient; exact restart must reject the
# checkpoint rather than repair it and silently change the continuation.
bad=root/'invalid.h5';shutil.copyfile(checkpoint,bad);modify(bad,'u',c.c_float(1e10),'H5T_NATIVE_FLOAT_g',(0,1,0))
run('invalid-checkpoint',1,str(bad),success=False)
assert 'checkpoint violates Hermitian symmetry' in (root/'invalid-checkpoint/solver.log').read_text()
print('SYMMETRY_STARTUP_RESTART_SCHEDULE_PASSED')
