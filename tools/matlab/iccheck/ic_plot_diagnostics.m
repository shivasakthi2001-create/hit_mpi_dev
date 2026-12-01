function ic_plot_diagnostics(cases,labels,output,L,makePlots,visible)
% Initial snapshot diagnostics, not time averages or proof of isotropy.
if ~isfolder(output), mkdir(output); end
n=numel(cases); componentNames={'U','V','W'};
Q=zeros(n,3); means=Q; totalK=zeros(n,1); spectralK=totalK; errorK=totalK;
for r=1:n
    a=cases{r}; totalK(r)=a.kineticEnergy; spectralK(r)=sum(a.spectrum.E);
    errorK(r)=abs(spectralK(r)-totalK(r))/max(abs(totalK(r)),eps);
    for c=1:3
        q=a.diagnostics.(componentNames{c}); Q(r,c)=q.variance; means(r,c)=q.mean;
        measured=a.stats.(componentNames{c}).standardDeviation^2;
        assert(abs(measured-q.variance)<5e-5*max(1,measured),'Physical/spectral variance mismatch.');
    end
end
summary=table(string(labels(:)),means(:,1),means(:,2),means(:,3),Q(:,1),Q(:,2),Q(:,3), ...
    totalK,0.5*sum(Q,2),spectralK,errorK,'VariableNames', ...
    {'case_name','mean_u','mean_v','mean_w','variance_u','variance_v','variance_w','K_total','K_fluctuation','K_spectral','relative_Parseval_error'});
writetable(summary,fullfile(output,'component_energy_summary.csv'));
writetable(array2table(Q./mean(Q,2),'VariableNames',{'u_ratio','v_ratio','w_ratio'}),fullfile(output,'variance_ratios.csv'));
% A shared fluctuation grid for all cases and all components. Conservative
% rebinning of existing raw-velocity histograms shifted by their own means.
bins=numel(cases{1}.pdf.U.values);
density=zeros(bins,3,n); edges=zeros(n,bins+1); centers=zeros(n,bins);
for r=1:n
    lo=Inf; hi=-Inf;
    for c=1:3
        p=cases{r}.pdf.(componentNames{c}); e=p.edges-p.mean;
        lo=min(lo,e(1)); hi=max(hi,e(end));
    end
    edges(r,:)=linspace(lo,hi,bins+1);
    centers(r,:)=(edges(r,1:end-1)+edges(r,2:end))/2;
    for c=1:3
        p=cases{r}.pdf.(componentNames{c}); e=p.edges-p.mean;
        overlap=max(0,min(edges(r,2:end)',e(2:end))-max(edges(r,1:end-1)',e(1:end-1)));
        density(:,c,r)=overlap*p.values(:)./diff(edges(r,:))';
        assert(abs(sum(density(:,c,r).*diff(edges(r,:))')-1)<1e-8,'PDF mass failure.');
    end
    writetable(table(centers(r,:)',density(:,1,r),density(:,2,r),density(:,3,r), ...
        'VariableNames',{'fluctuation','pdf_u','pdf_v','pdf_w'}),fullfile(output,sprintf('case_%d_fluctuation_pdf.csv',r)));
end
if makePlots
    f=newfig('Component fluctuation variances',[100 100 1000 600]);
    bar(Q); set(gca,'XTick',1:n,'XTickLabel',labels); ylabel('Spatial fluctuation variance');
    legend({'u','v','w'},'Location','eastoutside'); finish(f,'component_variances');
    f=newfig('Initial-condition kinetic energy',[100 100 1000 600]);
    bar([totalK 0.5*sum(Q,2)]); set(gca,'XTick',1:n,'XTickLabel',labels); ylabel('Kinetic energy');
    legend({'Total','Mean-subtracted'},'Location','eastoutside'); finish(f,'kinetic_energy');
    for kind=1:2
        names={'Radial energy spectra','Premultiplied radial energy spectra'};
        f=newfig(names{kind},[100 100 1000 600]); hold on;
        for r=1:n
            a=cases{r}.spectrum; dk=min(2*pi./L); y=a.E/dk;
            mask=a.k>0 & y>0;
            if kind==1, loglog(a.k(mask),y(mask),'LineWidth',1.5);
            else, semilogx(a.k(mask),a.k(mask).*y(mask),'LineWidth',1.5); end
        end
        set(gca,'XScale','log'); if kind==1, set(gca,'YScale','log'); end
        xlabel('Wavenumber k'); if kind==1, ylabel('E(k)'); else, ylabel('k E(k)'); end
        legend(labels,'Location','eastoutside'); finish(f,sprintf('radial_%d',kind));
    end
    for r=1:n
        f=figure('Color','w','Visible',visible,'Position',[100 100 1500 520], ...
            'Name',['Velocity PDFs: ' labels{r}]);
        tl=tiledlayout(f,1,3,'Padding','loose');
        colors=lines(3);
        for c=1:3
            ax=nexttile(tl); plot(ax,centers(r,:),density(:,c,r),'LineWidth',1.6,'Color',colors(c,:));
            title(ax,sprintf('%s component',componentNames{c}));
            xlabel(ax,sprintf("%s - spatial mean",lower(componentNames{c})));
            ylabel(ax,'Probability density'); grid(ax,'on'); box(ax,'on');
            xlim(ax,edges(r,[1 end])); ylim(ax,[0 1.08*max(density(:,:,r),[],'all')]);
        end
        title(tl,['Whole-domain fluctuation PDFs: ' labels{r}]);
        finish(f,sprintf('case_%d_U_V_W_PDFs',r));
    end
end
for r=1:n
    a=cases{r}; spectra=cat(3,a.diagnostics.U.E,a.diagnostics.V.E,a.diagnostics.W.E);
    k=a.diagnostics.U.k; ratios=nan(size(k,1),3,2);
    for axis=1:3
        transverse=setdiff(1:3,axis); long=spectra(:,axis,axis);
        numerator=long-k(:,axis).*gradient(long,k(:,axis));
        for j=1:2
            denominator=2*spectra(:,axis,transverse(j));
            mask=denominator>1e-10*max(denominator); mask([1 end])=false;
            ratios(mask,axis,j)=numerator(mask)./denominator(mask);
        end
        tab=table(k(:,axis),spectra(:,axis,1),spectra(:,axis,2),spectra(:,axis,3), ...
            ratios(:,axis,1),ratios(:,axis,2),'VariableNames',{'k_direction','E_u','E_v','E_w','isotropy_transverse_1','isotropy_transverse_2'});
        writetable(tab,fullfile(output,sprintf('case_%d_direction_%d.csv',r,axis)));
    end
    if makePlots
        for kind=1:2
            f=figure('Color','w','Visible',visible,'Position',[100 100 1500 500]);
            tl=tiledlayout(f,1,3,'Padding','loose');
            for axis=1:3
                ax=nexttile(tl); trans=setdiff(1:3,axis);
                if kind==1
                    loglog(ax,k(2:end,axis),squeeze(spectra(2:end,axis,:)),'LineWidth',1.4);
                    legend(ax,{'u','v','w'},'Location','southoutside'); ylabel(ax,'E_{ii} (half folded variance density)');
                else
                    semilogx(ax,k(:,axis),squeeze(ratios(:,axis,:)),'LineWidth',1.2); hold(ax,'on');
                    yline(ax,1,'k--','HandleVisibility','off'); ylabel(ax,'Isotropy coefficient');
                    legend(ax,{sprintf('Transverse %s',componentNames{trans(1)}),sprintf('Transverse %s',componentNames{trans(2)})},'Location','southoutside');
                end
                directions='xyz'; title(ax,sprintf('%s direction',directions(axis))); xlabel(ax,'Directional wavenumber'); grid(ax,'on');
            end
            names={'Directional spectra','Spectral isotropy coefficients'};
            title(tl,[names{kind} ': ' labels{r}]); finish(f,sprintf('case_%d_directional_%d',r,kind));
        end
    end
    % Mirror about coordinate=0 with periodic index (-j mod N). Polar-vector
    % component normal to the plane changes sign; tangential ones do not.
    if isfield(a,'u')
        fields={a.u,a.v,a.w}; N=size(a.u,1); mirror=[1 N:-1:2]; residual=zeros(3,3);
        covariance=zeros(3);
        for c=1:3
            field=double(fields{c});
            for axis=1:3
                dim=4-axis; index={':',':',':'}; index{dim}=mirror;
                sign=1; if c==axis, sign=-1; end
                delta=field-sign*field(index{:});
                residual(c,axis)=norm(delta(:))/(2*max(norm(field(:)),eps));
            end
            fluct=field-means(r,c);
            for j=1:3
                other=double(fields{j})-means(r,j); covariance(c,j)=mean(fluct(:).*other(:));
            end
        end
        % Same factor-two normalization as the runtime monitor. Rows=u,v,w; columns=x,y,z.
        writematrix(residual,fullfile(output,sprintf('case_%d_reflection_residuals.csv',r)));
        writematrix(covariance,fullfile(output,sprintf('case_%d_reynolds_stress.csv',r)));
    end
end
save(fullfile(output,'diagnostic_summary.mat'),'summary','Q','means','density','edges','labels');
fprintf('Additional initial-condition diagnostics saved: %s\n',output);
    function f=newfig(heading,position)
        f=figure('Color','w','Visible',visible,'Position',position); axes(f); title(heading); grid on; box on;
    end
    function finish(f,stem)
        exportgraphics(f,fullfile(output,[stem '.png']),'Resolution',200);
        if strcmp(visible,'off'), close(f); end
    end
end
