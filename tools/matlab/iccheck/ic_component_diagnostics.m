function d=ic_component_diagnostics(F,Lx,Ly,Lz)
% Full FFT [kz,ky,kx]. No R2C doubling: all +/- modes are present.
% Directional E is half the folded variance density, matching SST convention.
N=size(F,1); assert(isequal(size(F),[N N N])&&mod(N,2)==0,'Expected even cube.');
m=[0:N/2-1 -N/2:-1]; folded=abs(m)+1;
dk=2*pi./[Lx Ly Lz];
powerX=zeros(N,1); powerY=powerX; powerZ=powerX;
for ix=1:N
    a=abs(double(F(:,:,ix))).^2/double(N)^6;
    if ix==1, a(1,1)=0; end % Remove only the global mean.
    powerX(ix)=sum(a,'all'); powerY=powerY+sum(a,1)'; powerZ=powerZ+sum(a,2);
end
d.mean=real(double(F(1,1,1)))/double(N)^3;
d.variance=sum(powerX);
d.E=zeros(N/2+1,3); d.k=(0:N/2)'*dk;
for axis=1:3
    powers={powerX,powerY,powerZ};
    d.E(:,axis)=accumarray(folded',powers{axis},[N/2+1 1])/(2*dk(axis));
    assert(abs(2*sum(d.E(:,axis))*dk(axis)-d.variance)<1e-10*max(1,d.variance),'Directional Parseval failure.');
end
d.convention='Eii = half folded one-sided fluctuation variance density; 2*sum(Eii*dk)=variance, including endpoint bins';
end
