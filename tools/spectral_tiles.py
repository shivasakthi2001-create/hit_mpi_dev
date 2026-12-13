"""Bounded-tile Fourier operations. No FFT, MPI, or volume-sized allocations here."""
import itertools
from contextlib import ExitStack
import h5py
import numpy as np


def runs(indices):
    unique = np.unique(indices)
    for group in np.split(unique, np.flatnonzero(np.diff(unique) != 1)+1):
        if len(group):
            yield int(group[0]), int(group[-1])+1


def cartesian_read(dataset, indices):
    """Read small Cartesian blocks; never read across a wrapped frequency gap."""
    out = np.empty(tuple(map(len, indices)), np.complex64)
    for a,b in runs(indices[0]):
        ix = np.flatnonzero((indices[0]>=a)&(indices[0]<b))
        for c,d in runs(indices[1]):
            iy = np.flatnonzero((indices[1]>=c)&(indices[1]<d))
            for e,f in runs(indices[2]):
                iz = np.flatnonzero((indices[2]>=e)&(indices[2]<f))
                raw = dataset[a:b,c:d,2*e:2*f]
                values = raw[...,::2]+1j*raw[...,1::2]
                out[np.ix_(ix,iy,iz)] = values[np.ix_(indices[0][ix]-a,indices[1][iy]-c,indices[2][iz]-e)]
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite retained source coefficients')
    return out


def signed_indices(start,stop,n):
    k=np.arange(start,stop,dtype=np.int64)
    return np.where(k<n//2,k,k-n)


def active_tiles(ns,nt,tile):
    """Only the potentially nonzero support, including its zero mode."""
    limit=min(ns,nt)//2
    intervals=((0,limit),(nt-limit+1,nt))
    for xa,xb in intervals:
        for ya,yb in intervals:
            for x in range(xa,xb,tile):
                for y in range(ya,yb,tile):
                    for z in range(0,limit,tile):
                        yield (x,min(x+tile,xb),y,min(y+tile,yb),z,min(z+tile,limit))


def axes_for(box,n):
    x,X,y,Y,z,Z=box
    return [signed_indices(x,X,n),signed_indices(y,Y,n),np.arange(z,Z,dtype=np.int64)]


def mesh(axes):
    return [np.asarray(a,dtype=np.float32).reshape(tuple(len(a) if j==i else 1 for j in range(3))) for i,a in enumerate(axes)]


def reconstruct_block(fields,axes):
    k=mesh(axes); out=fields.copy(); mask=k[0]!=0
    out[0]=np.where(mask,(-k[1]*fields[1]-k[2]*fields[2])/np.where(mask,k[0],1),fields[0])
    return out


def norms(fields,axes,n):
    k=mesh(axes); weights=np.where((k[2]==0)|(abs(k[2])==n//2),1.,2.)
    a=fields.astype(np.complex128); power=np.abs(a)**2
    energy=float(np.sum(weights*power))
    dot=sum(q*v for q,v in zip(k,a)); kk=sum(q*q for q in k)
    return np.array([energy,float(np.sum(weights*abs(dot)**2)),float(np.sum(weights*kk*power))])


class Source:
    def __init__(self,paths,ns,nt):
        self.stack=ExitStack(); self.ns=ns; self.nt=nt
        self.ds=[self.stack.enter_context(h5py.File(p,'r'))['u'] for p in paths]
        if any(d.shape!=(ns,ns,ns+2) or d.dtype.kind!='f' for d in self.ds):
            self.close(); raise ValueError('Expected spectral /u datasets [NS,NS,NS+2]')
        self.scale=np.float32((nt/ns)**3)
        if not np.isfinite(self.scale) or self.scale==0: raise ValueError('Invalid coefficient scale')

    def close(self): self.stack.close()

    def raw(self,axes):
        shape=tuple(map(len,axes)); out=np.empty((3,)+shape,np.complex64)
        for negative in (False,True):
            select=np.flatnonzero((axes[2]<0)==negative)
            if not len(select): continue
            sign=-1 if negative else 1
            indices=[(sign*axes[0])%self.ns,(sign*axes[1])%self.ns,abs(axes[2][select])]
            for c,d in enumerate(self.ds):
                values=cartesian_read(d,indices)
                out[c,:,:,select] = (values.conj() if negative else values).transpose(2,0,1)
        return out*self.scale

    def projected(self,axes):
        f=self.raw(axes); k=mesh(axes); kk=sum(q*q for q in k)
        keep=np.floor(np.sqrt(kk)+np.float32(.5))<=np.sqrt(np.float32(2))/np.float32(3)*np.float32(self.nt)
        f*=keep
        dot=sum(q*v for q,v in zip(k,f)); safe=np.where(kk<.5,np.float32(1),kk)
        for c in range(3): f[c]-=dot*k[c]/safe
        f*=kk!=0
        return f

    def base(self,axes):
        f=self.projected(axes)
        ends=np.flatnonzero((axes[2]==0)|(abs(axes[2])==self.nt//2))
        if len(ends):
            partner=self.projected([-axes[0],-axes[1],axes[2][ends]])
            f[:,:,:,ends]=(.5*(f[:,:,:,ends].astype(np.complex128)+partner.conj())).astype(np.complex64)
        # Match the existing pipeline's reduced reconstruction before optional symmetry.
        return reconstruct_block(f,axes)

    def transformed(self,axes,perm,signs):
        source=[None]*3
        for c in range(3): source[perm[c]]=signs[c]*axes[c]
        f=self.base(source)
        return np.stack([signs[c]*f[perm[c]].transpose(perm) for c in range(3)])

    def evaluate(self,axes,symmetry):
        if symmetry=='none': return self.base(axes)
        selected=range(3) if symmetry=='cubic' else ['xyz'.index(c) for c in symmetry]
        flips=list(itertools.product(*[(-1,1) if c in selected else (1,) for c in range(3)]))
        perms=list(itertools.permutations(range(3))) if symmetry=='cubic' else [(0,1,2)]
        total=np.zeros((3,)+tuple(map(len,axes)),np.complex128)
        for perm in perms:
            for signs in flips: total+=self.transformed(axes,perm,signs)
        return (total/(len(flips)*len(perms))).astype(np.complex64)


def pack(a):
    out=np.empty(a.shape[:-1]+(2*a.shape[-1],),np.float32)
    out[...,::2]=a.real; out[...,1::2]=a.imag
    return out

class PlaneDataset:
    def __init__(self,ds): self.ds=ds
    def __getitem__(self,key): return self.ds[key[1],key[2]][None,...]


class ReducedSource:
    """Arbitrary Cartesian spectral tile reader; reconstruct U only in memory."""
    def __init__(self,h):
        self.h=h;self.n=h['v'].shape[0]
        if h['v'].shape!=(self.n,self.n,self.n+2) or h['w'].shape!=h['v'].shape or h['u_kx0'].shape!=(self.n,self.n+2):
            raise ValueError('Invalid reduced schema')
    def raw(self,axes):
        out=np.zeros((3,)+tuple(map(len,axes)),np.complex64)
        for negative in (False,True):
            select=np.flatnonzero((axes[2]<0)==negative)
            if not len(select):continue
            sign=-1 if negative else 1
            indices=[(sign*axes[0])%self.n,(sign*axes[1])%self.n,abs(axes[2][select])]
            for c,key in ((1,'v'),(2,'w')):
                values=cartesian_read(self.h[key],indices)
                out[c,:,:,select]=(values.conj() if negative else values).transpose(2,0,1)
            zero=np.flatnonzero(axes[0]==0)
            if len(zero):
                values=cartesian_read(PlaneDataset(self.h['u_kx0']),[np.array([0]),indices[1],indices[2]])[0]
                for x in zero:out[0,x,:,select]=(values.conj() if negative else values).T
        return reconstruct_block(out,axes)
    def transformed(self,axes,perm,signs):
        source=[None]*3
        for c in range(3):source[perm[c]]=signs[c]*axes[c]
        f=self.raw(source)
        return np.stack([signs[c]*f[perm[c]].transpose(perm) for c in range(3)])
