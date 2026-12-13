"""Bounded-tile diagnostics and headless plots for a reduced spectral IC.

Domain is the solver's cubic 2*pi box. Eii is half-folded variance density:
2*sum(Eii)=variance. No FFT or full velocity arrays are required here.
"""
import itertools
import json
from pathlib import Path
import h5py
import numpy as np
from spectral_tiles import ReducedSource,axes_for,mesh


def collect(path,comm,MPI,tile=32):
    if not 1<=tile<=128:raise ValueError('tile must be between 1 and 128')
    with h5py.File(path,'r') as h:
        reader=ReducedSource(h);n=reader.n
        if n<8 or n%2:raise ValueError('Even N>=8 required')
        if float(np.asarray(h['time']).ravel()[0])!=0:raise ValueError('Expected fresh initial conditions')
        nu=float(np.asarray(h['nu']).ravel()[0])
        if not np.isfinite(nu) or nu<=0:raise ValueError('Positive finite viscosity required')
        shell=np.zeros(int(np.ceil(np.sqrt(3)*n/2))+1)
        directional=np.zeros((n//2+1,3,3))
        moments=np.zeros((3,3));mean=np.zeros(3);checks=np.zeros(9);nyquist=0.
        reflection=np.zeros(3)
        jobs=itertools.product(range(0,n,tile),range(0,n,tile),range(0,n//2+1,tile))
        for index,(x,y,z) in enumerate(jobs):
            if index%comm.size!=comm.rank:continue
            box=(x,min(x+tile,n),y,min(y+tile,n),z,min(z+tile,n//2+1))
            axes=axes_for(box,n);k=mesh(axes);f=reader.raw(axes).astype(np.complex128)
            if not np.isfinite(f).all():raise ValueError('Nonfinite reconstructed coefficients')
            weight=np.where((k[2]==0)|(k[2]==n//2),1.,2.)
            power=abs(f)**2*weight/n**6;kk=sum(q*q for q in k)
            bins=np.floor(np.sqrt(kk)+.5).astype(int)
            shell+=np.bincount(bins.ravel(),weights=(.5*power.sum(axis=0)).ravel(),minlength=len(shell))
            if x==y==z==0:mean=f[:,0,0,0].real/n**3
            # Remove only the global mean for fluctuation diagnostics.
            q=f.copy()
            if x==y==z==0:q[:,0,0,0]=0
            for i in range(3):
                for j in range(3):moments[i,j]+=np.sum((q[i]*q[j].conj()).real*weight)/n**6
                p=abs(q[i])**2*weight/n**6
                for axis in range(3):
                    sums=p.sum(axis=tuple(j for j in range(3) if j!=axis))
                    directional[:,axis,i]+=np.bincount(abs(axes[axis]),weights=sums/2,minlength=n//2+1)
            dot=sum(k[c]*f[c] for c in range(3));total=power.sum(axis=0)
            checks[0]+=np.sum(abs(dot)**2*weight)/n**6
            checks[1]+=np.sum(kk*total)
            curl=[k[1]*f[2]-k[2]*f[1],k[2]*f[0]-k[0]*f[2],k[0]*f[1]-k[1]*f[0]]
            checks[2]+=sum(np.sum(abs(c)**2*weight) for c in curl)/n**6
            checks[3]+=total.sum()
            for endpoint in (0,n//2):
                ids=np.flatnonzero(axes[2]==endpoint)
                if len(ids):
                    partner=reader.raw([-axes[0],-axes[1],np.array([endpoint])]).astype(np.complex128)
                    checks[4]+=np.sum(abs(f[:,:,:,ids]-partner.conj())**2)
                    checks[5]+=np.sum(abs(f[:,:,:,ids])**2)
            for axis in range(3):
                ids=np.flatnonzero(abs(axes[axis])==n//2)
                if len(ids):nyquist=max(nyquist,float(abs(np.take(f,ids,axis=axis+1)).max()))
                signs=[1,1,1];signs[axis]=-1
                partner=reader.transformed(axes,(0,1,2),signs).astype(np.complex128)
                reflection[axis]+=np.sum(abs(f-partner)**2*weight)/n**6
        def reduce(v):return comm.allreduce(v,op=MPI.SUM if MPI else None)
        shell=reduce(shell);directional=reduce(directional);moments=reduce(moments);mean=reduce(mean);checks=reduce(checks);reflection=reduce(reflection)
        nyquist=comm.allreduce(nyquist,op=MPI.MAX if MPI else None)
    variance=np.diag(moments);energy=float(shell.sum());fluctuation=float(variance.sum()/2)
    if not np.allclose(2*directional.sum(axis=0),np.broadcast_to(variance,(3,3)),rtol=1e-10,atol=1e-12):raise ValueError('Directional Parseval failed')
    if not np.isclose(energy,.5*(variance.sum()+np.dot(mean,mean)),rtol=1e-10,atol=1e-12):raise ValueError('Radial Parseval failed')
    div=np.sqrt(checks[0]/max(checks[1],1e-300));herm=np.sqrt(checks[4]/max(checks[5],1e-300))
    if div>1e-5 or herm>1e-5:raise ValueError('Reduced field fails divergence/Hermitian check')
    epsilon=float(nu*checks[2]);eta=(nu**3/epsilon)**.25 if epsilon>0 else None
    urms=float(np.sqrt(variance.sum()/3));lam=np.sqrt(15*nu*urms**2/epsilon) if epsilon>0 else None
    length=float(np.pi*np.sum(shell[1:]/np.arange(1,len(shell)))/(2*urms**2)) if urms>0 else None
    report=dict(input=str(Path(path).resolve()),resolution=n,domain_length=2*np.pi,nu=nu,energy=energy,fluctuation_energy=fluctuation,
        means=mean.tolist(),component_variances=variance.tolist(),covariance=moments.tolist(),epsilon=epsilon,eta=eta,u_rms=urms,
        taylor_length_isotropic_definition=lam,Re_lambda_isotropic_definition=urms*lam/nu if lam else None,
        integral_length_isotropic_definition=length,turnover_time=length/urms if urms else None,
        relative_divergence=float(div),hermitian_relative_l2=float(herm),nyquist_max_abs=nyquist,
        coordinate_reflection_residuals=np.sqrt(reflection/max(4*checks[3],1e-300)).tolist(),
        directional_convention='Half-folded variance density; 2 sum(Eii dk)=variance; dk=1',
        note='Single initial snapshot. Isotropic scale formulas do not establish isotropy. No inferred time history.')
    return dict(shell=shell,directional=directional,report=report)


def local_slopes(k,e):
    slope=np.full(len(k),np.nan);quality=slope.copy()
    for i in range(2,len(k)-2):
        x=k[i-2:i+3];y=e[i-2:i+3]
        if np.any(x<=0) or np.any(y<=0):continue
        x=np.log(x);y=np.log(y);fit=np.polyfit(x,y,1);res=y-np.polyval(fit,x);den=np.sum((y-y.mean())**2)
        slope[i]=fit[0];quality[i]=1-np.sum(res**2)/den if den>0 else np.nan
    return slope,quality


def isotropy(spectra,k):
    result=np.full((len(k),3,2),np.nan)
    for axis in range(3):
        longitudinal=spectra[:,axis,axis];num=longitudinal-k*np.gradient(longitudinal,k)
        for j,c in enumerate(i for i in range(3) if i!=axis):
            den=2*spectra[:,axis,c];mask=den>1e-10*den.max();mask[[0,-1]]=False
            result[mask,axis,j]=num[mask]/den[mask]
    return result


def plot(data,out):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    shell=data['shell'];directional=data['directional'];r=data['report']
    k=np.arange(len(shell),dtype=float);kd=np.arange(len(directional),dtype=float)
    ratios=isotropy(directional,kd);slope,quality=local_slopes(k,shell);images=[];skipped=[]
    np.savetxt(out/'radial.csv',np.column_stack((k,shell,k*shell,slope,quality)),delimiter=',',header='k,E,kE,local_slope,local_R2',comments='')
    def save(fig,name,title):
        fig.suptitle(title,fontsize=14);fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig);images.append(name+'.png')
    def line(name,title,x,y,xlabel,ylabel,logx=False,logy=False,reference=None):
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained');mask=np.isfinite(x)&np.isfinite(y)
        if logx:mask &= x>0
        if logy:mask &= y>0
        ax.plot(x[mask],y[mask]);ax.set(xlabel=xlabel,ylabel=ylabel)
        if logx:ax.set_xscale('log')
        if logy:ax.set_yscale('log')
        if reference is not None:ax.axhline(reference,color='k',ls='--')
        ax.grid(True,alpha=.25);save(fig,name,title)
    line('spectrum_k','Radial kinetic-energy spectrum',k,shell,'k','E(k)',True,True)
    line('spectrum_wavelength','Energy spectrum versus wavelength',2*np.pi/k[1:][::-1],shell[1:][::-1],'Wavelength 2 pi / k','E(k), not wavelength density',True,True)
    line('premultiplied','Premultiplied energy spectrum',k,k*shell,'k','k E(k)',True)
    line('cumulative_energy','Cumulative spectral energy',k,np.cumsum(shell)/max(r['energy'],1e-300),'k','Cumulative energy fraction')
    line('local_slope','Five-shell local spectral slope',k,slope,'k','d log E / d log k',True,reference=-5/3)
    line('local_slope_R2','Local spectral-fit quality',k,quality,'k','R squared',True)
    for name,values,labels,title in [('component_variances',r['component_variances'],['u','v','w'],'Whole-domain component fluctuation variances'),('kinetic_energy',[r['energy'],r['fluctuation_energy']],['Total','Fluctuation'],'Initial kinetic energy')]:
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained');ax.bar(labels,values);ax.set_ylabel('Variance' if name=='component_variances' else 'K');save(fig,name,title)
    covariance=np.asarray(r['covariance']);np.savetxt(out/'covariance.csv',covariance,delimiter=',',header='u,v,w',comments='')
    anisotropy=covariance/(2*r['fluctuation_energy'])-np.eye(3)/3 if r['fluctuation_energy']>0 else np.full((3,3),np.nan)
    np.savetxt(out/'anisotropy_tensor.csv',anisotropy,delimiter=',',header='u,v,w',comments='')
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained');im=ax.imshow(np.ma.masked_invalid(anisotropy),cmap='coolwarm');fig.colorbar(im,ax=ax);ax.set_xticks(range(3),list('uvw'));ax.set_yticks(range(3),list('uvw'));save(fig,'anisotropy_tensor','Reynolds-stress anisotropy tensor')
    for axis in range(3):
        np.savetxt(out/('direction_%s.csv'%'xyz'[axis]),np.column_stack((kd,directional[:,axis,:],ratios[:,axis,:])),delimiter=',',header='k,E_u,E_v,E_w,isotropy_transverse_1,isotropy_transverse_2',comments='')
    for kind in ('directional_spectra','isotropy'):
        fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
        for axis,ax in enumerate(axs):
            if kind=='directional_spectra':
                for c in range(3):ax.loglog(kd[1:],np.where(directional[1:,axis,c]>0,directional[1:,axis,c],np.nan),label='uvw'[c])
                ax.set_ylabel('Half-folded Eii')
            else:
                for j,c in enumerate(i for i in range(3) if i!=axis):ax.semilogx(kd[1:],ratios[1:,axis,j],label='Transverse '+'uvw'[c])
                ax.axhline(1,color='k',ls='--');ax.set_ylabel('Isotropy coefficient')
            ax.set_title('xyz'[axis]+' direction');ax.set_xlabel('Directional k');ax.grid(True,alpha=.25);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
        save(fig,kind,'Directional spectra' if kind=='directional_spectra' else 'Scale-dependent isotropy')
    if r['epsilon']>0:
        eps=r['epsilon'];eta=r['eta'];ueta=(r['nu']*eps)**.25
        np.savetxt(out/'normalized_radial.csv',np.column_stack((k*eta,k**(5/3)*shell/eps**(2/3),shell/(eps**(2/3)*eta**(5/3)))),delimiter=',',header='k_eta,compensated_E,dissipation_scaled_E',comments='')
        for axis in range(3):
            e=directional[:,axis,axis]
            np.savetxt(out/('normalized_longitudinal_%s.csv'%'xyz'[axis]),np.column_stack((kd*eta,2*kd**(5/3)*e/eps**(2/3),e/(ueta**2*eta))),delimiter=',',header='k_eta,compensated_Eii,Kolmogorov_scaled_Eii',comments='')
        line('compensated_3D','Compensated radial spectrum',k*eta,k**(5/3)*shell/eps**(2/3),'k eta','k^(5/3) E / epsilon^(2/3)',True)
        line('dissipation_3D','Dissipation-range radial spectrum',k[1:]*eta,shell[1:]/(eps**(2/3)*eta**(5/3)),'k eta','E / (epsilon^(2/3) eta^(5/3))',logy=True)
        for kind in ('compensated_longitudinal','longitudinal_validation'):
            fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
            for axis,ax in enumerate(axs):
                e=directional[:,axis,axis];x=kd*eta;mask=(kd>0)&(e>0)
                if kind=='compensated_longitudinal':
                    y=2*kd**(5/3)*e/eps**(2/3);ax.semilogx(x[mask],y[mask]);ax.set_ylabel('2 k^(5/3) Eii / epsilon^(2/3)')
                else:
                    y=e/(ueta**2*eta);ax.loglog(x[mask],y[mask]);ax.set_ylabel('Eii / (u_eta^2 eta)')
                    inset=ax.inset_axes([.12,.12,.43,.33]);inset.semilogy(x[mask],y[mask]);inset.tick_params(labelsize=7)
                ax.set_title('xyz'[axis]+' longitudinal');ax.set_xlabel('Directional k eta');ax.grid(True,alpha=.25)
            save(fig,kind,'Compensated longitudinal spectra' if kind=='compensated_longitudinal' else 'Kolmogorov-scaled longitudinal spectra (half-folded convention)')
    else:skipped.append('Dissipation-normalized spectra: zero dissipation')
    result=dict(r,images=images,skipped=skipped)
    (out/'spectral_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
