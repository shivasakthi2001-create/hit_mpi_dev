function value=ic_analysis_cache(cfg,role,paths,parameters,compute)
% Cache key: canonical paths, file sizes/mtimes, parameters and analysis code.
% Large HDF5 contents are not hashed. Use forceRecompute for metadata-preserving edits.
if ~cfg.enabled, value=compute(); return; end
if ~isfolder(cfg.folder), mkdir(cfg.folder); end
signature.version=1; signature.role=role; signature.parameters=parameters;
for j=1:numel(paths)
    f=dir(paths{j}); assert(isscalar(f),'Missing/nonunique input: %s',paths{j});
    signature.inputs(j)=struct('path',char(java.io.File(paths{j}).getCanonicalPath()), ...
        'bytes',f.bytes,'modified',f.datenum);
end
for j=1:numel(cfg.dependencies)
    signature.code{j}=fileread(cfg.dependencies{j});
end
signature.cacheCode=fileread([mfilename('fullpath') '.m']);
md=java.security.MessageDigest.getInstance('SHA-256');
md.update(unicode2native(jsonencode(signature),'UTF-8'));
key=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
filename=fullfile(cfg.folder,[role '_' key '.mat']);
if isfile(filename)&&~cfg.force
    try
        stored=load(filename,'signature','value');
        assert(isequaln(stored.signature,signature),'Signature mismatch.');
        value=stored.value; fprintf('CACHE HIT: %s\n',role); return;
    catch err
        warning('IC:CacheRead','Rebuilding unreadable cache %s: %s',role,err.message);
    end
end
% Reuse earlier caches only when inputs/options and numerical code match.
% Ignore standalone display cleanup and full-line comments, not algorithms.
if ~cfg.force
    candidates=dir(fullfile(cfg.folder,[role '_*.mat']));
    legacyFile=[mfilename('fullpath') '.m.before_display_tolerant'];
    legacyCode=''; if isfile(legacyFile), legacyCode=fileread(legacyFile); end
    for candidateIndex=1:numel(candidates)
        candidate=fullfile(candidates(candidateIndex).folder,candidates(candidateIndex).name);
        try
            old=load(candidate,'signature');
            oldSignature=old.signature;
            allowed=strcmp(oldSignature.cacheCode,signature.cacheCode)|| ...
                strcmp(normalize_text(oldSignature.cacheCode),normalize_text(legacyCode)); 
            if allowed && isequaln(computational_signature(oldSignature),computational_signature(signature))
                old=load(candidate,'value'); value=old.value;
                fprintf('CACHE HIT (compatible display-only change): %s\n',role);
                return;
            end
        catch
            % Unreadable/incompatible candidates are never used.
        end
    end
end
fprintf('CACHE MISS: %s\n',role); value=compute();
temporary=[tempname(cfg.folder) '.mat'];
cleanup=onCleanup(@()remove_temp(temporary)); %#ok<NASGU>
save(temporary,'signature','value','-v7.3');
[ok,message]=movefile(temporary,filename,'f'); assert(ok,'%s',message);
fprintf('CACHE SAVED: %s\n',role);
end
function remove_temp(path)
if isfile(path), delete(path); end
end

function s=computational_signature(s)
s=rmfield(s,'cacheCode');
for j=1:numel(s.code)
    lines=splitlines(normalize_text(s.code{j})); 
    trimmed=strtrim(lines);
    displayOnly=ismember(trimmed,["clc;","close all;"]);
    commentOnly=startsWith(trimmed,"%");
    lines=lines(~displayOnly & ~commentOnly & strlength(trimmed)>0);
    s.code{j}=char(join(lines,newline));
end
end

function t=normalize_text(t)
t=erase(string(t),char(65279));
t=replace(t,sprintf('\r\n'),sprintf('\n'));
end
