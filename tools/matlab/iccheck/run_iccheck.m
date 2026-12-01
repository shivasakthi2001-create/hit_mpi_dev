% Supports downsampling, identity and upsampling.
% INITIAL CONDITIONS ONLY. Edit these paths, then run this file in MATLAB.
% Outputs are spatial snapshot statistics, not time averages or T_ref.
addpath(fileparts(mfilename('fullpath')));
options=struct();
options.sergioFolder='EDIT_SOURCE_FOLDER';
options.sergioFiles=struct('U','Ux.010.1024-004.h5','V','Uy.010.1024-001.h5','W','Uz.010.1024-003.h5');
options.croppedFolder='EDIT_CROP_OUTPUT_FOLDER';
options.croppedFiles=struct('U','ISO512U.cropped.h5','V','ISO512V.cropped.h5','W','ISO512W.cropped.h5');
% Optional; leave empty to analyse just the original and cropped triplets.
options.initializedReducedFile=''; % full path to initial.projected-reduced.h5
options.symmetricReducedFile='';   % full path to initial.symmetric-reduced.h5
options.viscosity=[]; % auto from reduced /nu; otherwise supply the reference viscosity
options.symmetrizedFolder='';       % optional old-format symmetry triplet
options.Lx=2*pi; options.Ly=2*pi; options.Lz=2*pi;
options.outputFolder=fullfile(options.croppedFolder,'initial_condition_analysis');
options.cacheFolder=fullfile(options.outputFolder,'cache');
options.useCache=true; options.forceRecompute=false;
options.makePlots=true; options.figureVisible='on';
options.enableAdditionalDiagnostics=true;
options.writeCroppedVTK=false; options.writeSergioVTK=false;
Results=Compare_Sergio_and_Cropped_Initial_Conditions_V2_FIXED(options);
