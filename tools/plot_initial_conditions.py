#!/usr/bin/env python3
"""CPU-only initial-field comparison. Spectral inputs; never forward FFT input files.

Uses Matplotlib Agg and SciPy inverse real FFTs. Does not modify inputs/run.conf.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from contextlib import ExitStack

import h5py
import numpy as np
from scipy.fft import irfftn
import matplotlib
matplotlib.use('Agg', force=True)  # Before pyplot: no Qt, DISPLAY or MATLAB.
import matplotlib.pyplot as plt
from spectral_resize import expected_slab, modes

VERSION = '1'
COMPONENTS = 'uvw'


def unpack(raw):
    if raw.dtype.kind != 'f' or not np.isfinite(raw).all():
        raise ValueError('Expected finite packed floating-point spectral data')
    return (raw[..., ::2]+1j*raw[..., 1::2]).astype(np.complex64)


class Field:
    """Read component slabs in C order [kx,ky,kz>=0]; reconstruct reduced U only."""
    def __init__(self, paths, label, reference_n=None):
        self.paths = [Path(p).resolve() for p in paths]
        self.label = label
        self.reference_n = reference_n
        self.reduced = len(paths)==1
        self.nu = None
        with h5py.File(self.paths[0]) as h:
            name = 'v' if self.reduced else 'u'
            self.ns = h[name].shape[0]
        self.n = reference_n or self.ns
        if min(self.n,self.ns)<8 or self.n%2 or self.ns%2: raise ValueError('Even grids >=8 required')
        for path in self.paths:
            with h5py.File(path) as h:
                for name in (('v','w') if self.reduced else ('u',)):
                    if h[name].shape != (self.ns,self.ns,self.ns+2): raise ValueError('Invalid spectral shape: '+str(path))
                if self.reduced:
                    if 'u' in h or h['u_kx0'].shape != (self.ns,self.ns+2): raise ValueError('Invalid reduced schema')
                    for key in ('time','n_file'):
                        if np.any(np.asarray(h[key])!=0): raise ValueError('Initial conditions only: nonzero '+key)
                    self.nu = float(np.asarray(h['nu']).reshape(-1)[0])
                    if not math.isfinite(self.nu) or self.nu<=0: raise ValueError('Invalid viscosity')

    def slab(self, handles, c, x):
        if self.reference_n is not None:
            return unpack(expected_slab(handles[c]['u'],self.ns,self.n,x))
        if not self.reduced: return unpack(handles[c]['u'][x])
        h = handles[0]
        if c: return unpack(h[COMPONENTS[c]][x])
        if x==0: return unpack(h['u_kx0'][:])
        ky=modes(self.n).astype(np.float32)[:,None]
        kz=np.arange(self.n//2+1,dtype=np.float32)[None,:]
        return (-ky*unpack(h['v'][x])-kz*unpack(h['w'][x]))/np.float32(modes(self.n)[x])

    def component(self,c):
        out=np.empty((self.n,self.n,self.n//2+1),np.complex64)
        with ExitStack() as stack:
            handles=[stack.enter_context(h5py.File(p)) for p in self.paths]
            for x in range(self.n): out[x]=self.slab(handles,c,x)
        return out

    def signature(self, bins, length):
        return dict(version=VERSION,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    resize_code=hashlib.sha256(Path(__file__).with_name('spectral_resize.py').read_bytes()).hexdigest(),
                    files=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in self.paths],
                    reference_n=self.reference_n,bins=bins,length=length)


def spectral_component(f, length=2*np.pi):
    n=f.shape[0]; dk=2*np.pi/length; k=modes(n); z=np.arange(n//2+1)
    weights=np.ones(len(z)); weights[1:-1]=2
    shell=np.zeros(math.ceil(np.sqrt(3)*n/2)+1)
    directional=np.zeros((n//2+1,3))
    norm=0.; herm=0.; hp=0.; nyquist=0.; rev=(-np.arange(n))%n
    mean=float(f[0,0,0].real)/n**3
    for x in range(n):
        a=f[x].astype(np.complex128); p=abs(a)**2*weights/n**6
        norm+=p.sum()
        index=np.floor(np.sqrt(k[x]**2+k[:,None]**2+z[None,:]**2)+.5).astype(int)
        shell+=np.bincount(index.ravel(),weights=(.5*p).ravel(),minlength=len(shell))
        q=p.copy()
        if x==0: q[0,0]=0
        directional[abs(k[x]),0]+=q.sum()/(2*dk)
        directional[:,1]+=np.bincount(abs(k),weights=q.sum(axis=1),minlength=n//2+1)/(2*dk)
        directional[:,2]+=q.sum(axis=0)/(2*dk)
        for iz in (0,n//2):
            b=f[(-x)%n,rev,iz].astype(np.complex128).conj()
            herm+=np.sum(abs(a[:,iz]-b)**2); hp+=np.sum(abs(a[:,iz])**2)
        nyquist=max(nyquist,float(abs(a[n//2]).max()),float(abs(a[:,-1]).max()))
        if x==n//2: nyquist=max(nyquist,float(abs(a).max()))
    variance=max(0.,norm-mean**2)
    if not np.allclose(2*directional.sum(axis=0)*dk,variance,rtol=1e-10,atol=1e-12):
        raise ValueError('Directional Parseval failed')
    if math.sqrt(herm/max(hp,1e-300))>1e-5: raise ValueError('Hermitian endpoint mismatch: physical PDF not trustworthy')
    return dict(shell=shell,directional=directional,mean=mean,variance=variance,
                second_moment=norm,hermitian_relative_l2=math.sqrt(herm/max(hp,1e-300)),nyquist=nyquist)


def analyze_component(f, bins, workers, length):
    out=spectral_component(f,length)
    # SciPy preserves float32 and includes 1/N^3; no extra normalization.
    physical=irfftn(f,s=(len(f),)*3,workers=workers)
    n=len(f); lo=float(physical.min()); hi=float(physical.max())
    if lo==hi: lo-=.5;hi+=.5
    edges=np.linspace(lo,hi,bins+1); counts=np.zeros(bins,np.int64)
    total=second=0.
    for slab in physical:
        a=slab.astype(np.float64);total+=a.sum();second+=np.square(a).sum()
        counts+=np.histogram(a,edges)[0]
    mean=total/n**3; second/=n**3
    density=counts/(n**3*np.diff(edges))
    if counts.sum()!=n**3: raise ValueError('Histogram lost samples')
    err=abs(second-out['second_moment'])/max(out['second_moment'],1e-300)
    if err>5e-5: raise ValueError('Physical/spectral energy mismatch')
    out.update(physical_mean=mean,physical_second_moment=second,parseval_error=err,
               pdf_edges=edges,pdf=density,middle=physical[:,:,n//2].copy())
    return out


def vector_checks(field,length):
    n=field.n;k=modes(n)*2*np.pi/length;z=np.arange(n//2+1)*2*np.pi/length
    weights=np.ones(n//2+1);weights[1:-1]=2
    div=den=curl2=0.;cov=np.zeros((3,3));err=np.zeros((3,3));norm=np.zeros(3)
    rev=(-np.arange(n))%n
    with ExitStack() as stack:
        hs=[stack.enter_context(h5py.File(p)) for p in field.paths]
        for x in range(n):
            a=[field.slab(hs,c,x).astype(np.complex128) for c in range(3)]
            b=[field.slab(hs,c,(-x)%n).astype(np.complex128) for c in range(3)]
            kv=[k[x],k[:,None],z[None,:]]; kk=sum(q*q for q in kv)
            div+=np.sum(weights*abs(sum(kv[c]*a[c] for c in range(3)))**2)
            den+=sum(np.sum(weights*kk*abs(q)**2) for q in a)
            curl=[kv[1]*a[2]-kv[2]*a[1],kv[2]*a[0]-kv[0]*a[2],kv[0]*a[1]-kv[1]*a[0]]
            curl2+=sum(np.sum(weights*abs(q)**2) for q in curl)
            for c in range(3):
                norm[c]+=np.sum(weights*abs(a[c])**2)
                for axis,partner in enumerate((b[c],a[c][rev,:],b[c][rev,:].conj())):
                    sign=-1 if c==axis else 1
                    err[c,axis]+=np.sum(weights*abs(a[c]-sign*partner)**2)
                for j in range(3):
                    v=(a[c]*a[j].conj()).real*weights
                    if x==0:v[0,0]=0
                    cov[c,j]+=v.sum()/n**6
    residual=np.sqrt(np.divide(err,4*norm[:,None],out=np.zeros_like(err),where=norm[:,None]>0))
    return dict(relative_divergence=np.sqrt(div/max(den,1e-300)),enstrophy=.5*curl2/n**6,
                covariance=cov,reflection=residual)


def cached_analysis(field, cache, bins, workers, length, refresh=False):
    signature=field.signature(bins,length)
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    result=[]
    for c in range(3):
        path=cache/f'{key}_{c}.npz'
        if path.exists() and not refresh:
            print('CACHE HIT:',field.label,COMPONENTS[c],flush=True)
            with np.load(path,allow_pickle=False) as data: out={k:data[k] for k in data.files}
        else:
            print('READ / ANALYZE:',field.label,COMPONENTS[c],flush=True)
            f=field.component(c);out=analyze_component(f,bins,workers,length);del f
            atomic_npz(path,out)
        result.append(out)
    path=cache/f'{key}_vector.npz'
    if path.exists() and not refresh:
        with np.load(path,allow_pickle=False) as data: vector={k:data[k] for k in data.files}
    else:
        print('VECTOR CHECKS:',field.label,flush=True); vector=vector_checks(field,length);atomic_npz(path,vector)
    return dict(label=field.label,n=field.n,parts=result,vector=vector,signature=signature)


def atomic_npz(path,values):
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.npz')
    try:
        with os.fdopen(fd,'wb') as f:np.savez_compressed(f,**values)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def csv_write(path,header,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)


def rebin(edges,density,new_edges):
    overlap=np.maximum(0,np.minimum(new_edges[1:,None],edges[None,1:])-np.maximum(new_edges[:-1,None],edges[None,:-1]))
    return overlap@density/np.diff(new_edges)


def isotropy(spectra,k):
    # spectra [wavenumber, direction, component], same half-folded convention as MATLAB.
    ratios=np.full((len(k),3,2),np.nan)
    for axis in range(3):
        longitudinal=spectra[:,axis,axis]
        numerator=longitudinal-k*np.gradient(longitudinal,k)
        for j,c in enumerate(i for i in range(3) if i!=axis):
            denominator=2*spectra[:,axis,c];mask=denominator>1e-10*denominator.max()
            mask[[0,-1]]=False;ratios[mask,axis,j]=numerator[mask]/denominator[mask]
    return ratios


def plot_all(cases,out,bins,length,nu):
    dk=2*np.pi/length; images=[]; summary=[];scales=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=14)
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig);images.append(name+'.png')
    def axes():return plt.subplots(figsize=(9,5),layout='constrained')
    def finish(ax):ax.grid(True,alpha=.25);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1))
    energies=[]; qs=[]
    for r,case in enumerate(cases,1):
        p=case['parts']; means=np.array([q['mean'] for q in p]);variance=np.array([q['variance'] for q in p])
        physical=.5*sum(q['physical_second_moment'] for q in p)
        energy=.5*sum(q['second_moment'] for q in p); energies.append([energy,.5*variance.sum()]);qs.append(variance)
        shell=sum(q['shell'] for q in p);k=np.arange(len(shell))*dk
        summary.append([case['label'],*means,*variance,physical,.5*variance.sum(),energy,abs(energy-physical)/max(energy,1e-300)])
        csv_write(out/f'case_{r}_radial.csv',['k','E','shell_energy'],zip(k,shell/dk,shell))
        csv_write(out/f'case_{r}_reflection_residuals.csv',['component','x','y','z'],[(c,*row) for c,row in zip(COMPONENTS,case['vector']['reflection'])])
        csv_write(out/f'case_{r}_reynolds_stress.csv',['component','u','v','w'],[(c,*row) for c,row in zip(COMPONENTS,case['vector']['covariance'])])
        epsilon=2*nu*case['vector']['enstrophy'] if nu else np.nan
        urms=np.sqrt(variance.sum()/3)
        lam=np.sqrt(15*nu*urms**2/epsilon) if nu and epsilon>0 else np.nan
        scales.append([case['label'],nu,epsilon,urms,lam,urms*lam/nu if nu else np.nan])
        e=[q['pdf_edges']-q['physical_mean'] for q in p]
        shared=np.linspace(min(a[0] for a in e),max(a[-1] for a in e),bins+1);centers=.5*(shared[:-1]+shared[1:])
        densities=np.array([rebin(a,q['pdf'],shared) for a,q in zip(e,p)])
        if not np.allclose(densities@np.diff(shared),1,atol=1e-8): raise ValueError('PDF area mismatch')
        csv_write(out/f'case_{r}_fluctuation_pdf.csv',['fluctuation','pdf_u','pdf_v','pdf_w'],zip(centers,*densities))
        fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
        for c,ax in enumerate(axs):
            ax.plot(centers,densities[c],color=f'C{c}');ax.set_title(COMPONENTS[c].upper()+' component')
            ax.set(xlabel=COMPONENTS[c]+' - spatial mean',ylabel='Probability density',xlim=(shared[0],shared[-1]),ylim=(0,1.08*densities.max()))
            ax.grid(True,alpha=.25)
        save(fig,f'case_{r}_U_V_W_PDFs','Whole-domain fluctuation PDFs: '+case['label'])
        spectra=np.stack([q['directional'] for q in p],axis=-1);k=np.arange(len(spectra))*dk;ratios=isotropy(spectra,k)
        for axis in range(3):
            csv_write(out/f'case_{r}_direction_{axis+1}.csv',['k_direction','E_u','E_v','E_w','isotropy_transverse_1','isotropy_transverse_2'],zip(k,*spectra[:,axis,:].T,*ratios[:,axis,:].T))
        for kind in (1,2):
            fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
            for axis,ax in enumerate(axs):
                if kind==1:
                    for c in range(3):ax.loglog(k[1:],np.where(spectra[1:,axis,c]>0,spectra[1:,axis,c],np.nan),label=COMPONENTS[c])
                    ax.set_ylabel('Half-folded variance density')
                else:
                    for j,c in enumerate(i for i in range(3) if i!=axis):ax.semilogx(k[1:],ratios[1:,axis,j],label='Transverse '+COMPONENTS[c])
                    ax.axhline(1,color='k',ls='--');ax.set_ylabel('Isotropy coefficient')
                ax.set_title('xyz'[axis]+' direction');ax.set_xlabel('Directional wavenumber');ax.grid(True,alpha=.25)
                ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
            save(fig,f'case_{r}_directional_{kind}',('Directional spectra: ' if kind==1 else 'Spectral isotropy: ')+case['label'])
    csv_write(out/'component_energy_summary.csv',['case_name','mean_u','mean_v','mean_w','variance_u','variance_v','variance_w','K_total','K_fluctuation','K_spectral','relative_Parseval_error'],summary)
    csv_write(out/'initial_physical_scales.csv',['case_name','nu','epsilon','u_rms_fluctuation','lambda_isotropic_definition','Re_lambda_isotropic_definition'],scales)
    csv_write(out/'spectral_checks.csv',['case_name','relative_divergence','hermitian_endpoint_relative_l2','nyquist_max_abs'],[(a['label'],a['vector']['relative_divergence'],max(p['hermitian_relative_l2'] for p in a['parts']),max(p['nyquist'] for p in a['parts'])) for a in cases])
    qs=np.array(qs);ratio=np.divide(qs,qs.mean(axis=1)[:,None],out=np.full_like(qs,np.nan),where=qs.mean(axis=1)[:,None]>0)
    csv_write(out/'variance_ratios.csv',['case_name','u_ratio','v_ratio','w_ratio'],[(a['label'],*q) for a,q in zip(cases,ratio)])
    for name,values,labels,title in [('component_variances',qs,list(COMPONENTS),'Component fluctuation variances'),('kinetic_energy',np.array(energies),['Total','Mean-subtracted'],'Initial-condition kinetic energy')]:
        fig,ax=axes();width=.8/len(labels);x=np.arange(len(cases))
        for i,label in enumerate(labels):ax.bar(x+(i-(len(labels)-1)/2)*width,values[:,i],width,label=label)
        ax.set_xticks(x,[a['label'] for a in cases],rotation=15,ha='right');finish(ax);save(fig,name,title)
    for kind in (1,2):
        fig,ax=axes()
        for a in cases:
            e=sum(q['shell'] for q in a['parts'])/dk;k=np.arange(len(e))*dk;mask=(k>0)&(e>0)
            if kind==1:ax.loglog(k[mask],e[mask],label=a['label'])
            else:ax.semilogx(k[mask],k[mask]*e[mask],label=a['label'])
        ax.set(xlabel='Wavenumber k',ylabel='E(k)' if kind==1 else 'k E(k)');finish(ax)
        save(fig,f'radial_{kind}','Radial energy spectra' if kind==1 else 'Premultiplied radial energy spectra')
    # Original source/raw crop and common-grid comparisons (legacy MATLAB figures).
    for common in (False,True):
        fig,ax=axes()
        for a in (cases[0],cases[2]):
            e=sum(q['shell'] for q in a['parts'])/dk;k=np.arange(len(e))*dk;mask=e>0
            if common:mask &= np.arange(len(e))<=min(cases[0]['n'],cases[2]['n'])//2-1
            else:mask &= k>0
            ax.plot(k[mask],e[mask],label=a['label'])
        ax.set_yscale('log')
        if not common:ax.set_xscale('log')
        ax.set(xlabel='Wavenumber k',ylabel='E(k)');finish(ax)
        save(fig,'EnergySpectrum_CommonRange' if common else 'EnergySpectrum_Sergio_vs_Cropped','Energy spectrum over common shells' if common else 'Original and cropped energy spectra')
    fig,ax=axes()
    for a in cases[1:3]:
        e=sum(q['shell'] for q in a['parts']);ax.plot(np.arange(len(e))*dk,np.cumsum(e)/max(e.sum(),1e-300),label=a['label'])
    ax.set(xlabel='Wavenumber k',ylabel='Cumulative energy fraction',ylim=(0,1.02));finish(ax);save(fig,'CumulativeEnergy_Common','Cumulative energy on the target grid')
    for c in range(3):
        parts=[a['parts'][c] for a in cases[1:3]]
        edges=np.linspace(min(p['pdf_edges'][0] for p in parts),max(p['pdf_edges'][-1] for p in parts),bins+1)
        fig,ax=axes()
        for a,p in zip(cases[1:3],parts):ax.plot(.5*(edges[1:]+edges[:-1]),rebin(p['pdf_edges'],p['pdf'],edges),label=a['label'])
        ax.set(xlabel=COMPONENTS[c],ylabel='Probability density');finish(ax);save(fig,f'PDF_{COMPONENTS[c]}_Common','Raw velocity PDF: reference versus cropped')
    slices=[np.sqrt(sum(p['middle'].astype(float)**2 for p in a['parts'])) for a in cases[1:3]]
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout='constrained');lo=min(s.min() for s in slices);hi=max(s.max() for s in slices)
    for ax,s,a in zip(axs,slices,cases[1:3]):
        im=ax.imshow(s.T,origin='lower',extent=(0,length,0,length),vmin=lo,vmax=hi);ax.set(title=a['label'],xlabel='x',ylabel='y');fig.colorbar(im,ax=ax)
    save(fig,'VelocityMagnitude_LowPass_vs_Cropped','Middle-plane velocity magnitude')
    return images


def mapping_comparison(reference,crop):
    rows=[]
    with ExitStack() as stack:
        hr=[stack.enter_context(h5py.File(p)) for p in reference.paths]
        hc=[stack.enter_context(h5py.File(p)) for p in crop.paths]
        for c in range(3):
            err=norm=maximum=0.
            for x in range(crop.n):
                a=reference.slab(hr,c,x).astype(np.complex128)/crop.n**3;b=crop.slab(hc,c,x).astype(np.complex128)/crop.n**3
                delta=abs(a-b);err+=np.sum(delta**2);norm+=np.sum(abs(a)**2);maximum=max(maximum,delta.max())
            rows.append([COMPONENTS[c],math.sqrt(err/max(norm,1e-300)),maximum])
    return rows


def run(case_folder, sources=None, bins=100, workers=1, length=2*np.pi, nu=None, refresh=False):
    if bins<2 or workers<1 or not math.isfinite(length) or length<=0:raise ValueError('Invalid analysis options')
    case=Path(case_folder).resolve();report=json.loads((case/'resize_validation.json').read_text())
    if report['status']!='validated':raise ValueError('Resize validation did not pass')
    source_paths=sources or report['inputs']
    crop_paths=[case/re.split(r'[/\\]',p)[-1] for p in report['outputs']]
    if len(source_paths)!=3 or len(crop_paths)!=3:raise ValueError('Need U/V/W triplets')
    nt=report['target_grid']
    fields=[Field(source_paths,'Original'),Field(source_paths,'Resized reference',nt),Field(crop_paths,'Raw resized')]
    for filename,label in [('initial.projected-reduced.h5','Projected reduced'),('initial.symmetric-reduced.h5','Symmetric reduced')]:
        if (case/filename).is_file():fields.append(Field([case/filename],label))
    if fields[0].n!=report['source_grid'] or any(f.n!=nt for f in fields[1:]):raise ValueError('Report/file grid mismatch')
    stored_nu=[f.nu for f in fields if f.nu is not None]
    if stored_nu:
        if not np.allclose(stored_nu,stored_nu[0],rtol=1e-6,atol=0):raise ValueError('Inconsistent saved viscosities')
        if nu is not None and not np.isclose(nu,stored_nu[0],rtol=1e-6,atol=0):raise ValueError('--nu conflicts with reduced input')
        nu=stored_nu[0]
    if nu is not None and (not math.isfinite(nu) or nu<=0):raise ValueError('Invalid viscosity')
    out=case/'initial_condition_analysis_python';out.mkdir(exist_ok=True)
    cache=out/'cache';cache.mkdir(exist_ok=True)
    lock=out/'.running'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        # Remove only the previous success marker, so a failed rerun cannot look complete.
        (out/'analysis_complete.json').unlink(missing_ok=True)
        fig,ax=plt.subplots();ax.plot([0,1],[0,1]);fig.savefig(out/'graphics_smoke.png');plt.close(fig)
        print('AGG GRAPHICS SMOKE TEST PASSED',flush=True)
        cases=[cached_analysis(f,cache,bins,workers,length,refresh) for f in fields]
        rows=mapping_comparison(fields[1],fields[2]);csv_write(out/'retained_modes.csv',['component','relative_l2','max_fourier_series_error'],rows)
        if any(row[1]>5e-5 for row in rows):raise ValueError('Retained-mode comparison failed; inspect retained_modes.csv')
        images=plot_all(cases,out,bins,length,nu)
        result=dict(status='complete',backend=matplotlib.get_backend(),figures=images,case_folder=str(case),
                    inputs=[f.signature(bins,length) for f in fields],bins=bins,workers=workers,domain_length=length,nu=nu,
                    pdf_convention='Spatial mean-subtracted, unit-area density; not RMS standardized. Conservative histogram rebinning.',
                    directional_convention='Half folded variance density: 2 sum(Eii dk) = component variance',
                    note='Initial snapshots only; no simulation or time averaging. Hermitian/divergence diagnostics do not prove isotropy.')
        (out/'analysis_complete.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'SUCCESS: {len(images)} figures in {out}',flush=True)
        return out
    finally:lock.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_folder');parser.add_argument('--sources',nargs=3,metavar=('U','V','W'))
    parser.add_argument('--bins',type=int,default=100);parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--domain-length',type=float,default=2*np.pi);parser.add_argument('--nu',type=float)
    parser.add_argument('--refresh-cache',action='store_true')
    a=parser.parse_args();run(a.case_folder,a.sources,a.bins,a.workers,a.domain_length,a.nu,a.refresh_cache)
