function [field,F]=ic_expand_half(H)
% MATLAB order [kz,ky,kx]; inverse transform already contains 1/N^3.
N=size(H,2);
assert(mod(N,2)==0 && isequal(size(H),[N/2+1 N N]),'Invalid half spectrum.');
assert(all(isfinite(H),'all'),'Nonfinite spectrum.');
reverse=[1 N:-1:2];
for plane=[1 N/2+1]
    a=double(squeeze(H(plane,:,:)));
    residual=norm(a-conj(a(reverse,reverse)),'fro')/max(norm(a,'fro'),eps);
    assert(residual<1e-5,'Hermitian endpoint residual %g exceeds tolerance.',residual);
end
F=complex(zeros(N,N,N,'like',H)); F(1:N/2+1,:,:)=H;
for iz=N/2+2:N
    F(iz,:,:)=conj(H(N-iz+2,reverse,reverse));
end
field=ifftn(F,'symmetric');
end
