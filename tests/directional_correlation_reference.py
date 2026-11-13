"""Independent NumPy/physical-space reference for every exported correlation.
Usage: python directional_correlation_reference.py RESULT N INITIAL_STATE
RESULT must retain full checkpoints at the correlation cadence. INITIAL_STATE
is the projected/repaired zero-step full field. Ground truth is read-only.
"""
from pathlib import Path
import csv,json,sys
import numpy as np

def read_component(path,key,n):
    # Read through HDF5 directly. An external binary dump in node-local /tmp
    # can be truncated by its storage limit for a 514 MiB N=512 component.
    # Validate the actual dataset shape/type before allocating or reading.
    import ctypes as c,ctypes.util
    h=c.CDLL(ctypes.util.find_library('hdf5'))
    hid=c.c_longlong
    signatures={
        'H5Fopen':(hid,[c.c_char_p,c.c_uint,hid]),
        'H5Dopen2':(hid,[hid,c.c_char_p,hid]),
        'H5Dget_space':(hid,[hid]), 'H5Dget_type':(hid,[hid]),
        'H5Sget_simple_extent_ndims':(c.c_int,[hid]),
        'H5Sget_simple_extent_dims':(c.c_int,[hid,c.POINTER(c.c_ulonglong),c.c_void_p]),
        'H5Tget_class':(c.c_int,[hid]),'H5Tget_size':(c.c_size_t,[hid]),
        'H5Dread':(c.c_int,[hid,hid,hid,hid,hid,c.c_void_p]),
    }
    for name,(restype,argtypes) in signatures.items():
        f=getattr(h,name);f.restype=restype;f.argtypes=argtypes
    for name in ['H5Fclose','H5Dclose','H5Sclose','H5Tclose']:
        getattr(h,name).argtypes=[hid]
    assert h.H5open()>=0
    handles=[]
    try:
        f=h.H5Fopen(str(path).encode(),0,0);assert f>=0,path;handles.append(('H5Fclose',f))
        d=h.H5Dopen2(f,key.encode(),0);assert d>=0,(path,key);handles.append(('H5Dclose',d))
        sp=h.H5Dget_space(d);assert sp>=0;handles.append(('H5Sclose',sp))
        assert h.H5Sget_simple_extent_ndims(sp)==3
        dims=(c.c_ulonglong*3)();assert h.H5Sget_simple_extent_dims(sp,dims,None)==3
        shape=(n,n,2*(n//2+1));assert tuple(dims)==shape,(path,key,tuple(dims),shape)
        typ=h.H5Dget_type(d);assert typ>=0;handles.append(('H5Tclose',typ))
        assert h.H5Tget_class(typ)==1 and h.H5Tget_size(typ)==4,(path,key,'expected float32')
        raw=np.empty(shape,np.float32)
        native=hid.in_dll(h,'H5T_NATIVE_FLOAT_g').value
        assert h.H5Dread(d,native,0,0,0,raw.ctypes.data)>=0,(path,key,'HDF5 read failed')
        return raw.view(np.complex64).reshape(n,n,n//2+1)
    finally:
        for name,handle in reversed(handles):assert getattr(h,name)(handle)>=0

def check(result,n,initial):
    result=Path(result)
    with (result/'statistics/directional_spectrum.csv').open() as f: spectra=list(csv.DictReader(f))
    with (result/'statistics/directional_correlation.csv').open() as f: correlations=list(csv.DictReader(f))
    steps=sorted({int(r['step']) for r in spectra})
    assert steps and sorted({int(r['step']) for r in correlations})==steps
    partner=(-np.arange(n))%n
    errors={'power':0.,'covariance':0.,'rho':0.,'direct_physical':0.,'imaginary_covariance':0.}
    for step in steps:
        state=Path(initial) if step==0 else result/'raw/checkpoints'/f'checkpoint.{step:08d}.h5'
        for c,key in enumerate('uvw'):
            s=read_component(state,key,n).astype(np.complex128)
            s[0,0,0]=0 # Central covariance: discard full zero mode, not axis-DC.
            power=np.abs(s/(float(n)**3))**2
            sx=power.sum(axis=(1,2))+power[:,:,1:-1].sum(axis=(1,2))[partner]
            sy=power.sum(axis=(0,2))+power[:,:,1:-1].sum(axis=(0,2))[partner]
            sz=np.zeros(n);sz[:n//2+1]=power.sum(axis=(0,1));sz[n//2+1:]=sz[1:n//2][::-1]
            physical=np.fft.irfftn(s,s=(n,n,n),axes=(0,1,2)) if n<=32 else None
            for a,(axis,expected) in enumerate(zip('xyz',[sx,sy,sz])):
                sr=[r for r in spectra if int(r['step'])==step and r['axis']==axis]
                cr=[r for r in correlations if int(r['step'])==step and r['axis']==axis]
                assert len(sr)==n and len(cr)==n//2+1
                assert [int(r['k_index']) for r in sr]==list(range(n))
                assert [int(r['lag_index']) for r in cr]==list(range(n//2+1))
                actual=np.array([float(r['power_'+key]) for r in sr])
                np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-13)
                errors['power']=max(errors['power'],float(np.max(abs(actual-expected))))
                cov=np.fft.ifft(expected)*n
                # Evolved single-precision spectra may have small residual
                # conjugacy errors. Compare real covariances, report the
                # imaginary residual separately; the analytic fixture is exact.
                errors['imaginary_covariance']=max(errors['imaginary_covariance'],float(np.max(abs(cov.imag))))
                actual=np.array([float(r['R_'+key+key]) for r in cr])
                np.testing.assert_allclose(actual,cov.real[:n//2+1],rtol=2e-11,atol=2e-12)
                errors['covariance']=max(errors['covariance'],float(np.max(abs(actual-cov.real[:n//2+1]))))
                rho=np.array([float(r['rho_'+key+key]) for r in cr])
                want=cov.real[:n//2+1]/cov.real[0] if cov.real[0]>0 else np.full(n//2+1,np.nan)
                np.testing.assert_allclose(rho,want,rtol=2e-11,atol=2e-12,equal_nan=True)
                if cov.real[0]>0:errors['rho']=max(errors['rho'],float(np.max(abs(rho-want))))
                np.testing.assert_allclose([float(r['separation']) for r in cr],2*np.pi*np.arange(n//2+1)/n,atol=1e-14)
                if physical is not None:
                    direct=np.array([np.mean(physical*np.roll(physical,-lag,axis=a)) for lag in range(n//2+1)])
                    np.testing.assert_allclose(actual,direct,rtol=2e-11,atol=2e-12)
                    errors['direct_physical']=max(errors['direct_physical'],float(np.max(abs(actual-direct))))
    return {'steps':steps,'maximum_absolute_errors':errors,'power_rtol':2e-12,'power_atol':2e-13,'correlation_rtol':2e-11,'correlation_atol':2e-12,'physical_reference':n<=32}
if __name__=='__main__':
    report=check(sys.argv[1],int(sys.argv[2]),sys.argv[3]);print(json.dumps(report,indent=2))
