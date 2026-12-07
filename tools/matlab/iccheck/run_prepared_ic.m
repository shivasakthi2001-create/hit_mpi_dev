function Results = run_prepared_ic(caseFolder, sourceFiles)
% Plot one prepared initial-condition case; works on Windows and Linux.
% sourceFiles: optional {U,V,W} full paths when moving a cluster case locally.
root=fileparts(mfilename('fullpath')); addpath(root);
reportPath=fullfile(caseFolder,'resize_validation.json');
assert(isfile(reportPath),'Missing resize_validation.json: %s',reportPath);
r=jsondecode(fileread(reportPath));
assert(strcmp(r.status,'validated'),'Resize report is not validated.');
if nargin<2 || isempty(sourceFiles), sourceFiles=r.inputs; end
sourceFiles=cellstr(string(sourceFiles));
assert(numel(sourceFiles)==3,'Supply exactly three source files in U,V,W order.');
folders=cell(1,3); names=cell(1,3); targets=cell(1,3);
for i=1:3
    assert(isfile(sourceFiles{i}),'Source not found: %s. Pass local U/V/W paths as argument 2.',sourceFiles{i});
    [folders{i},n,e]=fileparts(sourceFiles{i}); names{i}=[n e];
    % Report may contain paths from a different operating system.
    pieces=regexp(r.outputs{i},'[/\\]','split'); targets{i}=pieces{end};
    assert(isfile(fullfile(caseFolder,targets{i})),'Missing target: %s',targets{i});
end
assert(all(strcmp(folders,folders{1})),'Source U/V/W must be in the same folder.');
o=struct(); o.sergioFolder=folders{1};
o.sergioFiles=struct('U',names{1},'V',names{2},'W',names{3});
o.croppedFolder=caseFolder;
o.croppedFiles=struct('U',targets{1},'V',targets{2},'W',targets{3});
o.initializedReducedFile=''; o.symmetricReducedFile='';
p=fullfile(caseFolder,'initial.projected-reduced.h5');
if isfile(p), o.initializedReducedFile=p; end
p=fullfile(caseFolder,'initial.symmetric-reduced.h5');
if isfile(p), o.symmetricReducedFile=p; end
o.viscosity=[]; o.symmetrizedFolder='';
o.Lx=2*pi; o.Ly=2*pi; o.Lz=2*pi;
o.outputFolder=fullfile(caseFolder,'initial_condition_analysis');
o.cacheFolder=fullfile(o.outputFolder,'cache');
o.useCache=true; o.forceRecompute=false;
o.makePlots=true; o.figureVisible='off'; o.enableAdditionalDiagnostics=true;
o.writeCroppedVTK=false; o.writeSergioVTK=false;
Results=Compare_Sergio_and_Cropped_Initial_Conditions_V2_FIXED(o);
fprintf('Initial-condition figures: %s\n',o.outputFolder);
end
