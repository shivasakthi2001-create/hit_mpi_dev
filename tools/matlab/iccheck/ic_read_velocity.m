function [field,F]=ic_read_velocity(filename,dataset,N,format)
% MATLAB array order [z,y,x]. Explicit format prevents confusing complex
% spectral storage with physical values; both have HDF5 dimensions [N+2,N,N].
if strcmp(format,'physical_padded')
    field=h5read(filename,dataset,[1 1 1],[N N N]);
    assert(all(isfinite(field),'all'),'Nonfinite physical input.');
    F=fftn(field);
elseif strcmp(format,'spectral_r2c')
    raw=h5read(filename,dataset);
    assert(isequal(size(raw),[N+2 N N]),'Invalid spectral dimensions.');
    H=complex(raw(1:2:end,:,:),raw(2:2:end,:,:)); clear raw;
    assert(all(isfinite(H),'all'),'Nonfinite Fourier coefficients.');
    [field,F]=ic_expand_half(H);
else
    error('Use explicit physical_padded or spectral_r2c input format.');
end
end
