function Results = Compare_Sergio_and_Cropped_Initial_Conditions_V2_FIXED(options)
% Run without arguments for defaults; optional settings struct for other cases.
clc;
close all;
if nargin==0, error('Use run_iccheck.m to configure the input files first.'); end
%% Compare_Sergio_and_Cropped_Initial_Conditions.m
% =========================================================================
% Compares Sergio interleaved spectral R2C initial conditions against
% explicitly configured target storage. Inverse FFT precedes physical PDFs.
%
% Expected format
% ---------------
% One HDF5 file per velocity component. Every file contains dataset "/u":
%
%   Sergio original:
%       Ux.010.1024-004.h5  -> /u, size 1024 x 1024 x 1026
%       Uy.010.1024-001.h5  -> /u, size 1024 x 1024 x 1026
%       Uz.010.1024-003.h5  -> /u, size 1024 x 1024 x 1026
%
%   Cropped:
%       ISO32U.00.000.h5    -> /u, size 32 x 32 x 34
%       ISO32V.00.000.h5    -> /u, size 32 x 32 x 34
%       ISO32W.00.000.h5    -> /u, size 32 x 32 x 34
%
% Identical dimensions can mean different formats: source entries are real/
% imaginary coefficient pairs, not physical samples. Only physical_padded
% input has two padding entries removed (MATLAB first dimension).
%
% The script computes:
%   - component mean and RMS
%   - total kinetic energy
%   - isotropic shell-integrated energy spectrum
%   - cumulative energy
%   - retained-energy fraction
%   - velocity PDFs
%   - low-mode Fourier-coefficient error
%   - low-mode spectral divergence
%   - cropped-field enstrophy
%   - middle-plane visualization
%   - cropped VTK for ParaView
%   - CSV and MAT summaries
%
% Important memory note
% ---------------------
% A 1024^3 FFT is large. This script processes Sergio's U, V and W one at
% a time and retains only the target low modes. Do not run three 1024^3
% FFTs simultaneously.
% =========================================================================

% Function scope keeps caller variables intact; previous figures are closed above.

%% =========================================================================
% USER SETTINGS
% =========================================================================

% Folder containing Sergio's original 1024^3 initial conditions
sergioFolder = ...
    '';

% Folder containing the cropped initial conditions
croppedFolder = ...
    '';

% Sergio filenames
sergioFiles.U = 'Ux.010.1024-004.h5';
sergioFiles.V = 'Uy.010.1024-001.h5';
sergioFiles.W = 'Uz.010.1024-003.h5';

% Cropped filenames
croppedFiles.U = 'ISO512U.00.000.h5';
croppedFiles.V = 'ISO512V.00.000.h5';
croppedFiles.W = 'ISO512W.00.000.h5';

datasetName = '/u';
% Verified Sergio files store interleaved R2C Fourier coefficients.
% The corrected crop utility writes interleaved spectral coefficients.
sergioInputFormat='spectral_r2c';
croppedInputFormat='spectral_r2c';
% Locally validated x-reflected spectral triplet (optional fourth case).
% Set symmetrizedFolder='' to omit the after-reflection comparison.
symmetrizedFolder = ...
    '';
symmetrizedFiles = struct( ...
    'U','ISO512U_cubic_common.h5', ...
    'V','ISO512V_cubic_common.h5', ...
    'W','ISO512W_cubic_common.h5');
symmetrizedInputFormat='spectral_r2c';
% Dev reduced fields are separate stages, never substituted for the raw crop.
initializedReducedFile=''; symmetricReducedFile=''; viscosity=[];
symmetrizedFolder='';

% Periodic-domain lengths
Lx = 2*pi;
Ly = 2*pi;
Lz = 2*pi;

% PDF resolution
numberOfPDFBins = 100;

% Write the cropped field to VTK.
writeCroppedVTK = false;

% Writing a 1024^3 ASCII VTK is generally not practical.
writeSergioVTK = false;

% Fourier comparison tolerance
fourierRelativeTolerance = 5e-5;

% Output location
outputFolder = fullfile(croppedFolder, ...
    'Validation_Sergio_vs_Cropped_corrected_storage');

% Reusable analysis settings. Source cache is independent of cropped inputs.
useCache=true; forceRecompute=false;
cacheFolder=fullfile(fileparts(mfilename('fullpath')),'ic_analysis_cache');
makePlots=true; figureVisible='on'; enableAdditionalDiagnostics=true;
settingNames={'sergioFolder','croppedFolder','sergioFiles','croppedFiles', ...
    'datasetName','Lx','Ly','Lz','numberOfPDFBins','writeCroppedVTK', ...
    'writeSergioVTK','fourierRelativeTolerance','outputFolder','useCache', ...
    'forceRecompute','cacheFolder','makePlots','figureVisible','enableAdditionalDiagnostics', ...
    'sergioInputFormat','croppedInputFormat','symmetrizedFolder','symmetrizedFiles','symmetrizedInputFormat', ...
    'initializedReducedFile','symmetricReducedFile','viscosity'};
unknown=setdiff(fieldnames(options),settingNames);
assert(isempty(unknown),'Unknown settings: %s',strjoin(unknown,', '));
for settingIndex=1:numel(settingNames)
    key=settingNames{settingIndex};
    if isfield(options,key), eval([key '=options.(key);']); end
end
assert(~isempty(sergioFolder)&&~isempty(croppedFolder),'Configure source and crop folders in run_iccheck.m.');
if ~isfield(options,'outputFolder')
    outputFolder=fullfile(croppedFolder,'Validation_Sergio_vs_Cropped_corrected_storage');
end
assert(Lx>0&&Ly>0&&Lz>0&&max(abs([Lx Ly Lz]-Lx))<1e-12, ...
    'The legacy radial shell comparison requires a cubic periodic domain.');
assert(numberOfPDFBins>=2&&numberOfPDFBins==fix(numberOfPDFBins),'Invalid PDF bin count.');
cache.enabled=useCache; cache.force=forceRecompute; cache.folder=cacheFolder;
cache.dependencies={mfilename('fullpath'),which('ic_component_diagnostics'),which('ic_read_velocity')};
cache.dependencies{1}=[cache.dependencies{1} '.m'];
cache.dependencies{end+1}=which('ic_read_reduced');
cache.dependencies{end+1}=which('ic_expand_half');
oldVisibility=get(groot,'defaultFigureVisible');
restoreVisibility=onCleanup(@()set(groot,'defaultFigureVisible',oldVisibility)); %#ok<NASGU>
set(groot,'defaultFigureVisible',figureVisible);

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

%% =========================================================================
% BUILD AND CHECK FILE PATHS
% =========================================================================

SergioPaths = build_paths(sergioFolder,sergioFiles);
CroppedPaths = build_paths(croppedFolder,croppedFiles);

SergioInfo = inspect_triplet( ...
    SergioPaths,datasetName,'Sergio original');

CroppedInfo = inspect_triplet( ...
    CroppedPaths,datasetName,'Cropped');

Ns = SergioInfo.N;
Nt = CroppedInfo.N;

fprintf('\n============================================================\n');
fprintf('SERGIO ORIGINAL VS CROPPED INITIAL CONDITION\n');
fprintf('============================================================\n');

fprintf('Sergio physical resolution : %d x %d x %d\n',Ns,Ns,Ns);
fprintf('Cropped physical resolution: %d x %d x %d\n',Nt,Nt,Nt);

if min(Ns,Nt)<8, error('Source and target must be at least 8.'); end
if Nt>Ns, fprintf('UPSAMPLING: new high modes must be zero; no new turbulence is invented.\n'); end

if mod(Ns,2) ~= 0 || mod(Nt,2) ~= 0
    error('This script expects even source and target resolutions.');
end

%% =========================================================================
% ANALYZE SERGIO FIELD ONE COMPONENT AT A TIME
% =========================================================================

fprintf('\n============================================================\n');
fprintf('ANALYZING SERGIO ORIGINAL FIELD\n');
fprintf('============================================================\n');

Sergio = analyze_large_case( ...
    SergioPaths,datasetName,Ns,Nt,Lx,Ly,Lz,numberOfPDFBins,cache,sergioInputFormat);

%% =========================================================================
% ANALYZE CROPPED FIELD
% =========================================================================

fprintf('\n============================================================\n');
fprintf('ANALYZING CROPPED FIELD\n');
fprintf('============================================================\n');

Cropped = ic_analysis_cache(cache,'cropped',struct2cell(CroppedPaths), ...
    {datasetName,Nt,Lx,Ly,Lz,numberOfPDFBins,croppedInputFormat}, ...
    @()analyze_cropped_case(CroppedPaths,datasetName,Nt,Lx,Ly,Lz,numberOfPDFBins,croppedInputFormat));

%% =========================================================================
% BUILD THE TARGET-GRID SPECTRAL REFERENCE (TRUNCATION OR ZERO-PADDING)
%
% Compare fields on the same target grid. For a smaller grid filter high modes;
% for a larger grid pad new modes with zero. Do not invent missing small scales.
% MATLAB FFT coefficients scale with N^3, hence the target-grid FFT is
%
%       F_target = F_source * (Nt/Ns)^3.
% =========================================================================

SergioLow = ic_analysis_cache(cache,'lowpass',struct2cell(SergioPaths), ...
    {datasetName,Ns,Nt,Lx,Ly,Lz,numberOfPDFBins,sergioInputFormat}, ...
    @()build_lowpass_reference(Sergio.lowModes,Ns,Nt,Lx,Ly,Lz,numberOfPDFBins));

%% =========================================================================
% RETAINED FOURIER-MODE COMPARISON
%
% MATLAB FFT coefficients scale with N^3. Therefore normalized
% Fourier-series coefficients are compared:
%
%     Sergio FFT / Ns^3
%     Cropped FFT / Nt^3
% =========================================================================

FourierComparison = compare_low_modes( ...
    Sergio.lowModes,Cropped.lowModes,Ns,Nt);

fprintf('\n============================================================\n');
fprintf('RETAINED FOURIER-MODE COMPARISON\n');
fprintf('============================================================\n');

componentNames = {'U','V','W'};

for componentIndex = 1:3

    name = componentNames{componentIndex};

    fprintf('%s component:\n',name);
    fprintf('  relative L2 error = %.12e\n', ...
        FourierComparison.(name).relativeL2);
    fprintf('  maximum abs error = %.12e\n', ...
        FourierComparison.(name).maximumAbsolute);
    fprintf('  maximum rel error = %.12e\n', ...
        FourierComparison.(name).maximumRelative);

end

maximumFourierError = max([ ...
    FourierComparison.U.relativeL2, ...
    FourierComparison.V.relativeL2, ...
    FourierComparison.W.relativeL2]);

if maximumFourierError <= fourierRelativeTolerance
    fprintf('\nPASS: retained normalized Fourier modes agree.\n');
else
    warning(['Retained Fourier-mode error exceeds the selected ', ...
             'tolerance. Check scaling and mode indexing.']);
end

%% =========================================================================
% LOW-MODE DIVERGENCE
% =========================================================================

Sergio.lowModeDivergence = spectral_divergence( ...
    Sergio.lowModes,Ns,Nt,Lx,Ly,Lz);

Cropped.lowModeDivergence = spectral_divergence( ...
    Cropped.lowModes,Nt,Nt,Lx,Ly,Lz);

fprintf('\n============================================================\n');
fprintf('LOW-MODE SPECTRAL DIVERGENCE\n');
fprintf('============================================================\n');

fprintf('Sergio relative divergence = %.12e\n', ...
    Sergio.lowModeDivergence.relative);

fprintf('Cropped relative divergence = %.12e\n', ...
    Cropped.lowModeDivergence.relative);

%% =========================================================================
% ENERGY COMPARISON
% =========================================================================

retainedEnergyFraction = ...
    Cropped.kineticEnergy/Sergio.kineticEnergy;

energyDifferencePercent = ...
    100*(Cropped.kineticEnergy-Sergio.kineticEnergy) ...
    /max(abs(Sergio.kineticEnergy),eps);

fprintf('\n============================================================\n');
fprintf('KINETIC ENERGY\n');
fprintf('============================================================\n');

fprintf('Sergio kinetic energy  = %.12e\n',Sergio.kineticEnergy);
fprintf('Cropped kinetic energy = %.12e\n',Cropped.kineticEnergy);
fprintf('Retained energy ratio  = %.12e\n',retainedEnergyFraction);
fprintf('Energy difference      = %.6f %%\n',energyDifferencePercent);

%% =========================================================================
% ENERGY-SPECTRUM COMPARISON
% =========================================================================

if makePlots
figure('Color','w');

loglog( ...
    Sergio.spectrum.k(2:end), ...
    Sergio.spectrum.E(2:end), ...
    'LineWidth',2);

hold on;

loglog( ...
    Cropped.spectrum.k(2:end), ...
    Cropped.spectrum.E(2:end), ...
    '--','LineWidth',2);

grid on;
box on;

xlabel('$k$','Interpreter','latex');
ylabel('$E(k)$','Interpreter','latex');
title('Isotropic kinetic-energy spectrum','Interpreter','latex');

legend( ...
    sprintf('Sergio %d^3',Ns), ...
    sprintf('Resized %d^3',Nt), ...
    'Location','best');

saveas(gcf,fullfile(outputFolder, ...
    'EnergySpectrum_Sergio_vs_Cropped.png'));

% Common resolvable shell range
maximumCommonMode = floor(min(Ns,Nt)/2)-1;

commonSergioMask = Sergio.spectrum.mode <= maximumCommonMode;
commonCroppedMask = Cropped.spectrum.mode <= maximumCommonMode;

figure('Color','w');

semilogy( ...
    Sergio.spectrum.mode(commonSergioMask), ...
    Sergio.spectrum.E(commonSergioMask), ...
    'LineWidth',2);

hold on;

semilogy( ...
    Cropped.spectrum.mode(commonCroppedMask), ...
    Cropped.spectrum.E(commonCroppedMask), ...
    '--','LineWidth',2);

grid on;
box on;

xlabel('Integer shell mode');
ylabel('$E(k)$','Interpreter','latex');
title('Energy spectrum over common resolved shells', ...
    'Interpreter','latex');

legend('Sergio','Cropped','Location','best');

saveas(gcf,fullfile(outputFolder, ...
    'EnergySpectrum_CommonRange.png'));

% Cumulative spectrum on the same 32^3 resolved range.
% Compare the low-pass Sergio reference directly with the cropped field.
figure('Color','w');

plot( ...
    SergioLow.spectrum.k, ...
    SergioLow.spectrum.cumulativeFraction, ...
    'LineWidth',2);

hold on;

plot( ...
    Cropped.spectrum.k, ...
    Cropped.spectrum.cumulativeFraction, ...
    '--','LineWidth',2);

grid on;
box on;
ylim([0,1.02]);

xlabel('$k$','Interpreter','latex');
ylabel('Cumulative energy fraction');
title('Cumulative energy: Sergio low-pass vs cropped');

legend(sprintf('Sergio low-pass %d^3',Nt),sprintf('Resized %d^3',Nt), ...
    'Location','southeast');

saveas(gcf,fullfile(outputFolder, ...
    sprintf('CumulativeEnergy_Common%d.png',Nt)));

%% =========================================================================
% PDF COMPARISON
%
% Compare Sergio's 32^3 low-pass reference with the cropped 32^3 field.
% This avoids the misleading comparison between a full 1024^3 field and a
% low-pass 32^3 field. Both PDFs use identical bin edges.
% =========================================================================

for componentIndex = 1:3

    name = componentNames{componentIndex};

    referenceField = SergioLow.(lower(name));
    croppedField = Cropped.(lower(name));

    commonMinimum = min([referenceField(:);croppedField(:)]);
    commonMaximum = max([referenceField(:);croppedField(:)]);

    edges = linspace(commonMinimum,commonMaximum,numberOfPDFBins+1);
    centers = 0.5*(edges(1:end-1)+edges(2:end));

    referencePDF = histcounts(double(referenceField(:)),edges, ...
        'Normalization','pdf');

    croppedPDF = histcounts(double(croppedField(:)),edges, ...
        'Normalization','pdf');

    figure('Color','w');

    plot(centers,referencePDF,'LineWidth',2);
    hold on;
    plot(centers,croppedPDF,'--','LineWidth',2);

    grid on;
    box on;

    xlabel(lower(name));
    ylabel('Probability density');
    title(sprintf('%s-velocity PDF: low-pass reference vs cropped', ...
        lower(name)));

    legend(sprintf('Sergio low-pass %d^3',Nt),sprintf('Resized %d^3',Nt), ...
        'Location','best');

    saveas(gcf,fullfile(outputFolder, ...
        sprintf('PDF_%s_Common%d.png',lower(name),Nt)));

end

%% =========================================================================
% SIDE-BY-SIDE MIDDLE-PLANE VISUALIZATION
% =========================================================================

sergioSlice = SergioLow.middleVelocityMagnitude;
croppedSlice = Cropped.middleVelocityMagnitude;

commonColorLimits = [ ...
    min([sergioSlice(:);croppedSlice(:)]), ...
    max([sergioSlice(:);croppedSlice(:)])];

xSergio = (0:Nt-1)*(Lx/Nt);
ySergio = (0:Nt-1)*(Ly/Nt);

xCropped = (0:Nt-1)*(Lx/Nt);
yCropped = (0:Nt-1)*(Ly/Nt);

figure('Color','w');

tiledlayout(1,2, ...
    'Padding','compact', ...
    'TileSpacing','compact');

nexttile;

imagesc(xSergio,ySergio,sergioSlice.');

axis xy;
axis image;
colorbar;
caxis(commonColorLimits);

xlabel('x');
ylabel('y');
title(sprintf('Sergio low-pass %d^3',Nt));

nexttile;

imagesc(xCropped,yCropped,croppedSlice.');

axis xy;
axis image;
colorbar;
caxis(commonColorLimits);

xlabel('x');
ylabel('y');
title(sprintf('Resized %d^3',Nt));

sgtitle('Velocity magnitude: Sergio low-pass reference vs cropped');

saveas(gcf,fullfile(outputFolder, ...
    'VelocityMagnitude_LowPass_vs_Cropped.png'));

%% =========================================================================
% POINTWISE CORRELATION ON THE SAME 32^3 GRID
% =========================================================================

end % legacy figures

Correlation.u = field_correlation(SergioLow.u,Cropped.u);
Correlation.v = field_correlation(SergioLow.v,Cropped.v);
Correlation.w = field_correlation(SergioLow.w,Cropped.w);
Correlation.velocityMagnitude = field_correlation( ...
    SergioLow.velocityMagnitude,Cropped.velocityMagnitude);

fprintf('\n============================================================\n');
fprintf('%d^3 LOW-PASS REFERENCE CORRELATION\n',Nt);
fprintf('============================================================\n');
fprintf('corr(u)   = %.12e\n',Correlation.u);
fprintf('corr(v)   = %.12e\n',Correlation.v);
fprintf('corr(w)   = %.12e\n',Correlation.w);
fprintf('corr(|U|) = %.12e\n',Correlation.velocityMagnitude);

%% =========================================================================
% SUMMARY TABLE
% =========================================================================

Quantity = { ...
    'mean_u'; ...
    'mean_v'; ...
    'mean_w'; ...
    'rms_u'; ...
    'rms_v'; ...
    'rms_w'; ...
    'kinetic_energy'; ...
    'relative_low_mode_divergence'; ...
    'enstrophy'; ...
    'corr_u'; ...
    'corr_v'; ...
    'corr_w'};

SergioValue = [ ...
    SergioLow.stats.U.mean; ...
    SergioLow.stats.V.mean; ...
    SergioLow.stats.W.mean; ...
    SergioLow.stats.U.rms; ...
    SergioLow.stats.V.rms; ...
    SergioLow.stats.W.rms; ...
    SergioLow.kineticEnergy; ...
    Sergio.lowModeDivergence.relative; ...
    SergioLow.enstrophy; ...
    1;1;1];

CroppedValue = [ ...
    Cropped.stats.U.mean; ...
    Cropped.stats.V.mean; ...
    Cropped.stats.W.mean; ...
    Cropped.stats.U.rms; ...
    Cropped.stats.V.rms; ...
    Cropped.stats.W.rms; ...
    Cropped.kineticEnergy; ...
    Cropped.lowModeDivergence.relative; ...
    Cropped.enstrophy; ...
    Correlation.u;Correlation.v;Correlation.w];

RelativeDifferencePercent = ...
    100*(CroppedValue-SergioValue) ...
    ./max(abs(SergioValue),eps);

SummaryTable = table( ...
    Quantity,SergioValue,CroppedValue,RelativeDifferencePercent);

disp(SummaryTable);

writetable(SummaryTable,fullfile(outputFolder, ...
    'InitialConditionComparison.csv'));

%% =========================================================================
% WRITE CROPPED VTK
% =========================================================================

if writeCroppedVTK

    vtkFilename = fullfile(outputFolder, ...
        'Cropped_InitialCondition.vtk');

    write_physical_velocity_vtk( ...
        vtkFilename, ...
        Cropped.u,Cropped.v,Cropped.w, ...
        Cropped.velocityMagnitude, ...
        Lx/Nt,Ly/Nt,Lz/Nt);

    fprintf('\nCropped VTK written:\n%s\n',vtkFilename);

end

if writeSergioVTK
    assert(strcmp(sergioInputFormat,'physical_padded'),'Full-source VTK export currently supports physical input only.');

    warning(['Writing Sergio 1024^3 as ASCII VTK may require a very ', ...
             'large amount of disk space and memory.']);

    SergioFull = read_full_triplet( ...
        SergioPaths,datasetName,Ns);

    vtkFilename = fullfile(outputFolder, ...
        'Sergio_InitialCondition.vtk');

    write_physical_velocity_vtk( ...
        vtkFilename, ...
        SergioFull.u,SergioFull.v,SergioFull.w, ...
        SergioFull.velocityMagnitude, ...
        Lx/Ns,Ly/Ns,Lz/Ns);

end

%% =========================================================================
% SAVE RESULTS
% =========================================================================

save(fullfile(outputFolder, ...
    'InitialConditionValidation.mat'), ...
    'Sergio','SergioLow','Cropped','FourierComparison', ...
    'Correlation','SummaryTable','retainedEnergyFraction', ...
    'energyDifferencePercent','Lx','Ly','Lz', ...
    '-v7.3');

fprintf('\n============================================================\n');
fprintf('VALIDATION COMPLETE\n');
fprintf('============================================================\n');

fprintf('Output folder:\n%s\n',outputFolder);

diagnosticCases={Sergio,SergioLow,Cropped};
diagnosticLabels={sprintf('Original Sergio %d^3',Ns),sprintf('Resized spectral reference %d^3',Nt),sprintf('Resized before initialization %d^3',Nt)};
% Optional dev stages retain their own labels and caches.
reducedInputs={initializedReducedFile,symmetricReducedFile};
reducedLabels={'Dev initialized reduced','After symmetry (reduced)'};
for stage=1:2
    if isempty(reducedInputs{stage}), continue; end
    file=reducedInputs{stage}; info=h5info(file,'/v');
    assert(isequal(info.Dataspace.Size,[Nt+2 Nt Nt]),'Reduced grid must match crop.');
    stagePaths=struct('U',file,'V',file,'W',file);
    extra=ic_analysis_cache(cache,sprintf('dev_reduced_%d',stage),{file}, ...
        {Nt,Lx,Ly,Lz,numberOfPDFBins,'dev_reduced'}, ...
        @()analyze_cropped_case(stagePaths,datasetName,Nt,Lx,Ly,Lz,numberOfPDFBins,'dev_reduced'));
    diagnosticCases{end+1}=extra;
    diagnosticLabels{end+1}=reducedLabels{stage};
end
if ~isempty(symmetrizedFolder)
    SymmetryPaths=build_paths(symmetrizedFolder,symmetrizedFiles);
    SymmetryInfo=inspect_triplet(SymmetryPaths,datasetName,'After symmetry');
    assert(SymmetryInfo.N==Nt,'Before/after symmetry resolutions must match.');
    Symmetrized=ic_analysis_cache(cache,'symmetrized',struct2cell(SymmetryPaths), ...
        {datasetName,Nt,Lx,Ly,Lz,numberOfPDFBins,symmetrizedInputFormat}, ...
        @()analyze_cropped_case(SymmetryPaths,datasetName,Nt,Lx,Ly,Lz,numberOfPDFBins,symmetrizedInputFormat));
    diagnosticCases{end+1}=Symmetrized;
    diagnosticLabels{end+1}=sprintf('Cropped after symmetry %d^3',Nt);
else
    fprintf('No legacy after-symmetry triplet supplied (optional reduced stages are listed separately).\n');
end
if enableAdditionalDiagnostics
    ic_plot_diagnostics(diagnosticCases,diagnosticLabels, ...
        fullfile(outputFolder,'isotropy_diagnostics'),[Lx Ly Lz],makePlots,figureVisible);
end
% Prefer explicit viscosity or the initialized reduced file, never infer it from N.
for file={initializedReducedFile,symmetricReducedFile}
    if isempty(file{1}), continue; end
    value=double(h5read(file{1},'/nu')); value=value(1);
    if isempty(viscosity), viscosity=value; else
        assert(abs(value/viscosity-1)<2e-6,'Reduced cases have inconsistent viscosities.');
    end
end
if ~isempty(viscosity), assert(isscalar(viscosity)&&isfinite(viscosity)&&viscosity>0,'Invalid viscosity'); end
ic_write_spectral_checks(diagnosticCases,diagnosticLabels,outputFolder,viscosity);
Results=struct('Sergio',Sergio,'SergioLow',SergioLow,'Cropped',Cropped, ...
    'FourierComparison',FourierComparison,'outputFolder',outputFolder, ...
    'caseLabels',{diagnosticLabels});
end % main function

%% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

function Result = build_lowpass_reference( ...
    sourceLowModes,Ns,Nt,Lx,Ly,Lz,numberOfPDFBins)

    scale = (double(Nt)/double(Ns))^3;

    Uhat = sourceLowModes.U*scale;
    Vhat = sourceLowModes.V*scale;
    What = sourceLowModes.W*scale;
    Result.lowModes=struct('U',Uhat,'V',Vhat,'W',What);

    Result.diagnostics.U=ic_component_diagnostics(Uhat,Lx,Ly,Lz);
    Result.diagnostics.V=ic_component_diagnostics(Vhat,Lx,Ly,Lz);
    Result.diagnostics.W=ic_component_diagnostics(What,Lx,Ly,Lz);


    Result.u = real(ifftn(Uhat));
    Result.v = real(ifftn(Vhat));
    Result.w = real(ifftn(What));

    Result.velocityMagnitude = sqrt( ...
        Result.u.^2+Result.v.^2+Result.w.^2);

    Result.stats.U = field_statistics(Result.u);
    Result.stats.V = field_statistics(Result.v);
    Result.stats.W = field_statistics(Result.w);

    Result.kineticEnergy = 0.5*(Result.stats.U.rms^2+Result.stats.V.rms^2+Result.stats.W.rms^2);

    Result.pdf.U = calculate_pdf(Result.u,numberOfPDFBins);
    Result.pdf.V = calculate_pdf(Result.v,numberOfPDFBins);
    Result.pdf.W = calculate_pdf(Result.w,numberOfPDFBins);

    Result.spectrum = initialize_spectrum(Nt,Lx,Ly,Lz);
    Result.spectrum.E = ...
        shell_energy(Uhat,Nt,Lx,Ly,Lz)+ ...
        shell_energy(Vhat,Nt,Lx,Ly,Lz)+ ...
        shell_energy(What,Nt,Lx,Ly,Lz);

    Result.spectrum.cumulativeFraction = ...
        cumsum(Result.spectrum.E)/max(sum(Result.spectrum.E),eps);

    [omegaX,omegaY,omegaZ] = vorticity_from_fft( ...
        Uhat,Vhat,What,Lx,Ly,Lz);

    Result.enstrophy = 0.5*mean( ...
        omegaX(:).^2+omegaY(:).^2+omegaZ(:).^2);

    middleIndex = floor(Nt/2)+1;
    Result.middleVelocityMagnitude = squeeze( ...
        Result.velocityMagnitude(middleIndex,:,:));

end

function coefficient = field_correlation(A,B)

    a = double(A(:));
    b = double(B(:));

    a = a-mean(a);
    b = b-mean(b);

    coefficient = sum(a.*b) ...
        /max(sqrt(sum(a.^2)*sum(b.^2)),eps);

end

function paths = build_paths(folder,files)

    paths.U = fullfile(folder,files.U);
    paths.V = fullfile(folder,files.V);
    paths.W = fullfile(folder,files.W);

end

function info = inspect_triplet(paths,datasetName,label)

    names = {'U','V','W'};
    sizes = zeros(3,3);

    for index = 1:3

        name = names{index};

        if ~isfile(paths.(name))
            error('%s file does not exist:\n%s', ...
                label,paths.(name));
        end

        H = h5info(paths.(name),datasetName);
        sizes(index,:) = double(H.Dataspace.Size(:)).';

    end

    if ~isequal(sizes(1,:),sizes(2,:),sizes(3,:))
        error('%s component dimensions do not agree.',label);
    end

    % MATLAB reverses the HDF5 dimension order written by the C code.
    % h5dump reports [N,N,N+2], while h5info/h5read report [N+2,N,N].
    N = sizes(1,2);

    if sizes(1,1) ~= N+2 || sizes(1,3) ~= N
        error(['Expected MATLAB-visible padded size [N+2,N,N]. ', ...
               'Obtained [%s] for %s.'],num2str(sizes(1,:)),label);
    end

    info.N = N;
    info.size = sizes(1,:);

end

function Result = analyze_large_case( ...
    paths,datasetName,N,targetN,Lx,Ly,Lz,numberOfPDFBins,cache,inputFormat)

    names = {'U','V','W'};

    Result.paths = paths;
    Result.N = N;
    Result.stats = struct();
    Result.lowModes = struct();

    Result.spectrum = initialize_spectrum(N,Lx,Ly,Lz);

    componentEnergy = zeros(3,1);

    for componentIndex=1:3
        name=names{componentIndex};
        part=ic_analysis_cache(cache,['source_' name],{paths.(name)}, ...
            {datasetName,N,targetN,Lx,Ly,Lz,numberOfPDFBins,inputFormat}, ...
            @()analyze_source_component(paths.(name),datasetName,N,targetN,Lx,Ly,Lz,numberOfPDFBins,inputFormat));
        Result.stats.(name)=part.stats; Result.pdf.(name)=part.pdf;
        Result.lowModes.(name)=part.lowModes;
        Result.diagnostics.(name)=part.diagnostics;
        Result.spectrum.E=Result.spectrum.E+part.shellEnergy;
        componentEnergy(componentIndex)=part.energy;
    end

    Result.componentEnergy = componentEnergy;
    Result.kineticEnergy = sum(componentEnergy);

    Result.spectrum.cumulativeFraction = ...
        cumsum(Result.spectrum.E) ...
        /max(sum(Result.spectrum.E),eps);

end

function Result = analyze_cropped_case( ...
    paths,datasetName,N,Lx,Ly,Lz,numberOfPDFBins,inputFormat)

    Result.paths = paths;
    Result.N = N;

    if strcmp(inputFormat,'dev_reduced')
        H=ic_read_reduced(paths.U);
        [Result.u,Uhat]=ic_expand_half(H{1}); H{1}=[];
        [Result.v,Vhat]=ic_expand_half(H{2}); H{2}=[];
        [Result.w,What]=ic_expand_half(H{3}); clear H;
    else
    [Result.u,Uhat] = ic_read_velocity(paths.U,datasetName,N,inputFormat);

    [Result.v,Vhat] = ic_read_velocity(paths.V,datasetName,N,inputFormat);

    [Result.w,What] = ic_read_velocity(paths.W,datasetName,N,inputFormat);
    end

    Result.velocityMagnitude = sqrt( ...
        Result.u.^2+Result.v.^2+Result.w.^2);

    Result.stats.U = field_statistics(Result.u);
    Result.stats.V = field_statistics(Result.v);
    Result.stats.W = field_statistics(Result.w);

    Result.kineticEnergy = 0.5*mean( ...
        double(Result.u(:)).^2+ ...
        double(Result.v(:)).^2+ ...
        double(Result.w(:)).^2);

    Result.pdf.U = calculate_pdf( ...
        Result.u,numberOfPDFBins);

    Result.pdf.V = calculate_pdf( ...
        Result.v,numberOfPDFBins);

    Result.pdf.W = calculate_pdf( ...
        Result.w,numberOfPDFBins);



    Result.lowModes.U = Uhat;
    Result.lowModes.V = Vhat;
    Result.lowModes.W = What;

    Result.diagnostics.U=ic_component_diagnostics(Uhat,Lx,Ly,Lz);
    Result.diagnostics.V=ic_component_diagnostics(Vhat,Lx,Ly,Lz);
    Result.diagnostics.W=ic_component_diagnostics(What,Lx,Ly,Lz);


    Result.spectrum = initialize_spectrum(N,Lx,Ly,Lz);

    Result.spectrum.E = ...
        shell_energy(Uhat,N,Lx,Ly,Lz)+ ...
        shell_energy(Vhat,N,Lx,Ly,Lz)+ ...
        shell_energy(What,N,Lx,Ly,Lz);

    Result.spectrum.cumulativeFraction = ...
        cumsum(Result.spectrum.E) ...
        /max(sum(Result.spectrum.E),eps);

    [omegaX,omegaY,omegaZ] = vorticity_from_fft( ...
        Uhat,Vhat,What,Lx,Ly,Lz);

    Result.enstrophy = 0.5*mean( ...
        omegaX(:).^2+omegaY(:).^2+omegaZ(:).^2);

    middleIndex = floor(N/2)+1;

    % MATLAB array order is [z,y,x].
    Result.middleVelocityMagnitude = squeeze( ...
        Result.velocityMagnitude(middleIndex,:,:));

end

function field = read_physical_component( ...
    filename,datasetName,N)

    % MATLAB sees the C-written HDF5 array as [N+2,N,N] = [zpad,y,x].
    % Read only the first N entries of the padded first dimension.
    field = h5read( ...
        filename,datasetName, ...
        [1,1,1],[N,N,N]);

    if ~isequal(size(field),[N,N,N])
        error('Unexpected physical-field size in:\n%s',filename);
    end

end

function plane = read_xy_plane( ...
    filename,datasetName,N,zIndex)

    % MATLAB array order is [z,y,x]; the padded direction is first.
    plane = h5read( ...
        filename,datasetName, ...
        [zIndex,1,1],[1,N,N]);

    plane = squeeze(double(plane));

end

function stats = field_statistics(field)

    values = double(field(:));

    stats.minimum = min(values);
    stats.maximum = max(values);
    stats.mean = mean(values);
    stats.rms = sqrt(mean(values.^2));
    stats.standardDeviation = std(values,1);

end

function pdfResult = calculate_pdf(field,numberOfBins)

    values = double(field(:));

    [counts,edges] = histcounts( ...
        values,numberOfBins, ...
        'Normalization','pdf');

    pdfResult.centers = ...
        0.5*(edges(1:end-1)+edges(2:end));

    pdfResult.values = counts;
    pdfResult.edges = edges;
    pdfResult.mean = mean(values);

end

function spectrum = initialize_spectrum(N,Lx,Ly,Lz)

    fundamental = min([ ...
        2*pi/Lx,2*pi/Ly,2*pi/Lz]);

    maximumMode = ceil(sqrt(3)*(N/2));

    spectrum.mode = (0:maximumMode).';
    spectrum.k = spectrum.mode*fundamental;
    spectrum.E = zeros(maximumMode+1,1);

end

function energy = shell_energy(F,N,Lx,Ly,Lz)

    kx = (2*pi/Lx)*fft_mode_vector(N);
    ky = (2*pi/Ly)*fft_mode_vector(N);
    kz = (2*pi/Lz)*fft_mode_vector(N);

    fundamental = min([ ...
        2*pi/Lx,2*pi/Ly,2*pi/Lz]);

    maximumMode = ceil(sqrt(3)*(N/2));

    energy = zeros(maximumMode+1,1);

    [KZ,KY] = ndgrid(kz,ky);

    normalization = 0.5/double(N)^6;

    for xIndex = 1:N

        shellIndex = round( ...
            sqrt(kx(xIndex)^2+KY.^2+KZ.^2) ...
            /fundamental);

        planeEnergy = ...
            normalization*double(abs(F(:,:,xIndex)).^2);

        planeEnergy = reshape(planeEnergy,N,N);

        energy = energy+accumarray( ...
            shellIndex(:)+1, ...
            planeEnergy(:), ...
            [maximumMode+1,1], ...
            @sum,0);

    end

end

function low = extract_low_modes(sourceHat,Ns,Nt)

    low = complex(zeros(Nt,Nt,Nt,'like',sourceHat));

    targetModes = fft_mode_vector(Nt);

    for ix = 1:Nt

        kx = targetModes(ix);

        if abs(kx) >= min(Ns,Nt)/2
            continue;
        end

        sx = mode_to_index(kx,Ns);

        for iy = 1:Nt

            ky = targetModes(iy);

            if abs(ky) >= min(Ns,Nt)/2
                continue;
            end

            sy = mode_to_index(ky,Ns);

            for iz = 1:Nt

                kz = targetModes(iz);

                if abs(kz) >= min(Ns,Nt)/2
                    continue;
                end

                sz = mode_to_index(kz,Ns);

                low(ix,iy,iz) = sourceHat(sx,sy,sz);

            end
        end
    end

end

function comparison = compare_low_modes( ...
    sergioLow,croppedLow,Ns,Nt)

    names = {'U','V','W'};

    modes = fft_mode_vector(Nt);

    [KX,KY,KZ] = ndgrid(modes,modes,modes);

    retainedMask = true(Nt,Nt,Nt); % Includes forbidden/padded modes, which must be zero.

    for index = 1:3

        name = names{index};

        reference = ...
            double(sergioLow.(name))/double(Ns)^3;

        candidate = ...
            double(croppedLow.(name))/double(Nt)^3;

        difference = candidate-reference;

        referenceMagnitude = ...
            abs(reference(retainedMask));

        errorMagnitude = ...
            abs(difference(retainedMask));

        comparison.(name).relativeL2 = ...
            norm(errorMagnitude(:)) ...
            /max(norm(referenceMagnitude(:)),eps);

        comparison.(name).maximumAbsolute = ...
            max(errorMagnitude(:));

        threshold = ...
            1e-10*max(referenceMagnitude(:));

        valid = referenceMagnitude>threshold;

        comparison.(name).maximumRelative = ...
            max(errorMagnitude(valid) ...
            ./referenceMagnitude(valid));

    end

end

function diagnostic = spectral_divergence( ...
    lowModes,normalizationN,targetN,Lx,Ly,Lz)

    modes = fft_mode_vector(targetN);

    kx = (2*pi/Lx)*modes;
    ky = (2*pi/Ly)*modes;
    kz = (2*pi/Lz)*modes;

    [KZ,KY,KX] = ndgrid(kz,ky,kx);

    U = double(lowModes.U)/double(normalizationN)^3;
    V = double(lowModes.V)/double(normalizationN)^3;
    W = double(lowModes.W)/double(normalizationN)^3;

    divergence = KX.*U+KY.*V+KZ.*W;

    diagnostic.absolute = norm(divergence(:));

    diagnostic.relative = diagnostic.absolute ...
        /max(norm(KX(:).*U(:))+ ...
             norm(KY(:).*V(:))+ ...
             norm(KZ(:).*W(:)),eps);

end

function [omegaX,omegaY,omegaZ] = ...
    vorticity_from_fft(U,V,W,Lx,Ly,Lz)

    N = size(U,1);

    kx = (2*pi/Lx)*fft_mode_vector(N);
    ky = (2*pi/Ly)*fft_mode_vector(N);
    kz = (2*pi/Lz)*fft_mode_vector(N);

    % Spectral arrays are ordered as [kz,ky,kx].
    [KZ,KY,KX] = ndgrid(kz,ky,kx);

    omegaX = real(ifftn( ...
        1i*(KY.*W-KZ.*V)));

    omegaY = real(ifftn( ...
        1i*(KZ.*U-KX.*W)));

    omegaZ = real(ifftn( ...
        1i*(KX.*V-KY.*U)));

end

function modes = fft_mode_vector(N)

    if mod(N,2)==0
        modes = [0:(N/2-1),-N/2:-1];
    else
        modes = [0:((N-1)/2),-((N-1)/2):-1];
    end

end

function index = mode_to_index(mode,N)

    if mode>=0
        index = mode+1;
    else
        index = N+mode+1;
    end

end

function Full = read_full_triplet( ...
    paths,datasetName,N)

    Full.u = read_physical_component( ...
        paths.U,datasetName,N);

    Full.v = read_physical_component( ...
        paths.V,datasetName,N);

    Full.w = read_physical_component( ...
        paths.W,datasetName,N);

    Full.velocityMagnitude = sqrt( ...
        Full.u.^2+Full.v.^2+Full.w.^2);

end

function write_physical_velocity_vtk( ...
    filename,u,v,w,velocityMagnitude,dx,dy,dz)

    % MATLAB physical-array order is [z,y,x].
    [Nz,Ny,Nx] = size(u);

    fileID = fopen(filename,'w');

    if fileID==-1
        error('Could not create VTK file:\n%s',filename);
    end

    cleanupObject = onCleanup(@()fclose(fileID)); %#ok<NASGU>

    fprintf(fileID,'# vtk DataFile Version 3.0\n');
    fprintf(fileID,'HIT physical initial condition\n');
    fprintf(fileID,'ASCII\n');
    fprintf(fileID,'DATASET STRUCTURED_POINTS\n');

    fprintf(fileID,'DIMENSIONS %d %d %d\n',Nx,Ny,Nz);
    fprintf(fileID,'ORIGIN 0 0 0\n');

    fprintf(fileID, ...
        'SPACING %.12e %.12e %.12e\n', ...
        dx,dy,dz);

    fprintf(fileID,'POINT_DATA %d\n',Nx*Ny*Nz);

    write_vtk_scalar(fileID,'u',u);
    write_vtk_scalar(fileID,'v',v);
    write_vtk_scalar(fileID,'w',w);

    write_vtk_scalar( ...
        fileID,'velocity_magnitude', ...
        velocityMagnitude);

    fprintf(fileID,'VECTORS velocity float\n');

    % Convert [z,y,x] to [x,y,z] so x varies fastest in VTK.
    uVTK = permute(u,[3,2,1]);
    vVTK = permute(v,[3,2,1]);
    wVTK = permute(w,[3,2,1]);

    velocityTable = [uVTK(:),vVTK(:),wVTK(:)];

    fprintf(fileID, ...
        '%.8e %.8e %.8e\n', ...
        velocityTable.');

end

function write_vtk_scalar(fileID,fieldName,field)

    fprintf(fileID, ...
        'SCALARS %s float 1\n',fieldName);

    fprintf(fileID,'LOOKUP_TABLE default\n');

    fieldVTK = permute(field,[3,2,1]);
    fprintf(fileID,'%.8e\n',fieldVTK(:));

end

function part=analyze_source_component(path,dataset,N,targetN,Lx,Ly,Lz,bins,inputFormat)
    fprintf('Reading and transforming source component: %s\n',path);
    [field,F]=ic_read_velocity(path,dataset,N,inputFormat);
    if targetN>=N
        assert(~any(F(N/2+1,:,:),'all') && ~any(F(:,N/2+1,:),'all') && ~any(F(:,:,N/2+1),'all'), ...
            'Upsampling/identity requires zero source Nyquist planes.');
    end
    part.stats=field_statistics(field); part.pdf=calculate_pdf(field,bins);
    part.energy=0.5*part.stats.rms^2;
    clear field;
    part.shellEnergy=shell_energy(F,N,Lx,Ly,Lz);
    part.lowModes=extract_low_modes(F,N,targetN);
    part.diagnostics=ic_component_diagnostics(F,Lx,Ly,Lz);
end
