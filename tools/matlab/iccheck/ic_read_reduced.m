function H=ic_read_reduced(file)
% Read dev initial-condition schema. No forward FFT or repair is performed.
info=h5info(file); names={info.Datasets.Name};
assert(all(ismember({'v','w','u_kx0','time','n_file'},names)) && ~ismember('u',names), ...
    'Expected dev projected-reduced schema.');
assert(all(h5read(file,'/time')==0,'all') && all(h5read(file,'/n_file')==0,'all'), ...
    'Initial-condition tool: time and n_file must be zero, not a simulation snapshot.');
V=unpack(h5read(file,'/v')); W=unpack(h5read(file,'/w'));
P=unpack(h5read(file,'/u_kx0')); N=size(V,2);
assert(mod(N,2)==0 && N>=8 && isequal(size(V),[N/2+1 N N]) && ...
    isequal(size(W),size(V)) && isequal(size(P),[N/2+1 N]),'Invalid reduced dimensions.');
U=zeros(size(V),'like',V); U(:,:,1)=P;
k=single([0:N/2-1 -N/2:-1]); kz=single((0:N/2)');
for ix=2:N
    U(:,:,ix)=-(V(:,:,ix).*k + W(:,:,ix).*kz)/k(ix);
end
H={U,V,W};
end
function H=unpack(raw)
assert(isfloat(raw) && mod(size(raw,1),2)==0 && all(isfinite(raw),'all'),'Invalid packed spectrum.');
H=complex(raw(1:2:end,:,:),raw(2:2:end,:,:));
end
