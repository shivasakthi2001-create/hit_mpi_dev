function ic_write_spectral_checks(cases,labels,output,nu)
% Full target-grid checks; original source retains only low modes, so omit it.
if nargin<4 || isempty(nu), nu=NaN; end
rows=cell(numel(cases)-1,5);
physics=zeros(numel(cases)-1,5);
for r=2:numel(cases)
    f={cases{r}.lowModes.U,cases{r}.lowModes.V,cases{r}.lowModes.W};
    N=size(f{1},1); k=[0:N/2-1 -N/2:-1]; reverse=[1 N:-1:2];
    numerator=0; denominator=0; mismatch=0; power=0; nyquist=0;
    for ix=1:N
        a=cellfun(@(v)double(v(:,:,ix)),f,'UniformOutput',false);
        d=k(ix)*a{1}+k.*a{2}+k'.*a{3};
        numerator=numerator+sum(abs(d).^2,'all');
        kk=k(ix)^2+k.^2+(k').^2;
        for c=1:3
            denominator=denominator+sum(kk.*abs(a{c}).^2,'all');
            partner=conj(double(f{c}(reverse,reverse,reverse(ix))));
            mismatch=mismatch+sum(abs(a{c}-partner).^2,'all');
            power=power+sum(abs(a{c}).^2,'all');
            nyquist=max(nyquist,max(abs(a{c}(N/2+1,:)),[],'all'));
            nyquist=max(nyquist,max(abs(a{c}(:,N/2+1)),[],'all'));
            if ix==N/2+1, nyquist=max(nyquist,max(abs(a{c}),[],'all')); end
        end
    end
    a=cases{r}; means=[a.stats.U.mean a.stats.V.mean a.stats.W.mean];
    K=max(0,power/(2*N^6)-sum(means.^2)/2); urms=sqrt(2*K/3);
    epsilon=2*nu*a.enstrophy;
    lambda=sqrt(15*nu*urms^2/epsilon); relambda=urms*lambda/nu;
    physics(r-1,:)=[nu epsilon urms lambda relambda];
    rows(r-1,:)={labels{r},sqrt(numerator/max(denominator,realmin)), ...
        sqrt(mismatch/max(power,realmin)),nyquist,power/(2*N^6)};
end
T=cell2table(rows,'VariableNames',{'case_name','relative_divergence', ...
    'relative_Hermitian_L2','nyquist_max_abs','spectral_energy'});
writetable(T,fullfile(output,'spectral_checks.csv'));
P=array2table(physics,'VariableNames',{'nu','epsilon','u_rms_fluctuation','lambda_isotropic_definition','Re_lambda_isotropic_definition'});
P=addvars(P,T.case_name,'Before',1,'NewVariableNames','case_name');
writetable(P,fullfile(output,'initial_physical_scales.csv'));
% Taylor scale is a conventional isotropic definition, not proof of isotropy.
end
