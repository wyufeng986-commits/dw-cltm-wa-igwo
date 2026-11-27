function ok = compile_cltm_mex(varargin)
%COMPILE_CLTM_MEX  Compile the DW-CLTM Monte-Carlo MEX kernel (MATLAB + C++).
%  Third-paper wrapper around the same OpenMP kernel as paper 2.
%
%   compile_cltm_mex
%   compile_cltm_mex('force', true)    % rebuild even if mexw64 already exists
%   ok = compile_cltm_mex('silent', true)
%
% Tries, in order:
%   1) MATLAB mex with the selected C++ compiler
%   2) MinGW g++ on PATH / MW_MINGW64_LOC / D:\MinGW64 (this machine)
%
% Output is written next to CLTM_propagation.m so addpath(models) finds it.
% The kernel uses OpenMP across MC trials (MATLAB parpool('threads') cannot call MEX).

    p = inputParser;
    addParameter(p, 'force', false, @(x) islogical(x) && isscalar(x));
    addParameter(p, 'silent', false, @(x) islogical(x) && isscalar(x));
    parse(p, varargin{:});
    force = p.Results.force;
    silent = p.Results.silent;

    thisDir = fileparts(mfilename('fullpath'));
    addpath(thisDir);
    src = fullfile(thisDir, 'cltm_mc_mex.cpp');
    mexOut = fullfile(thisDir, ['cltm_mc_mex.' mexext]);
    if ~isfile(src)
        error('compile_cltm_mex:MissingSource', 'Source not found:\n  %s', src);
    end

    if ~force && isfile(mexOut)
        ensure_mingw_on_path();
        if ~silent
            fprintf('CLTM MEX already present: %s\n', mexOut);
        end
        warmup_cltm_mex();
        ok = true;
        return;
    end

    mexErr = '';
    try
        cc = mex.getCompilerConfigurations('C++', 'Selected');
        if ~isempty(cc)
            if ~silent
                fprintf('Compiling CLTM MEX with %s (%s)\n  %s\n', cc.Name, cc.Version, src);
            end
            mex('-R2018a', '-O', src, '-outdir', thisDir);
            if isfile(mexOut)
                if ~silent
                    fprintf('OK: %s\n', mexOut);
                end
                warmup_cltm_mex();
                ok = true;
                return;
            end
        end
    catch ME
        mexErr = ME.message;
        if ~silent
            fprintf('MATLAB mex path skipped: %s\n', mexErr);
        end
    end

    if ~silent
        fprintf('Falling back to MinGW g++ (no mex -setup C++ compiler).\n');
    end
    compile_with_gpp(src, thisDir, mexOut, silent);

    if ~isfile(mexOut)
        error('compile_cltm_mex:Failed', ...
            ['Could not build cltm_mc_mex.\n' ...
             '  mex: %s\n' ...
             '  Install MinGW-w64 or Visual Studio, then: mex -setup C++'], mexErr);
    end
    if ~silent
        fprintf('OK: %s\n', mexOut);
    end
    ok = true;
end

function compile_with_gpp(src, thisDir, mexOut, silent)
    gpp = find_gpp();
    if isempty(gpp)
        error('compile_cltm_mex:NoGpp', ...
            ['g++ not found. Set MW_MINGW64_LOC or add MinGW64\\bin to PATH.\n' ...
             '  Example: setenv(''MW_MINGW64_LOC'', ''D:\\MinGW64\\mingw64'')']);
    end
    if ~silent
        fprintf('g++: %s\n', gpp);
    end
    % libgomp-1.dll lives next to g++.exe; MATLAB must see it on PATH.
    ensure_mingw_on_path();

    work = fullfile(tempdir, 'cltm_mex_build');
    if ~exist(work, 'dir')
        mkdir(work);
    end
    srcCopy = fullfile(work, 'cltm_mc_mex.cpp');
    verCopy = fullfile(work, 'cpp_mexapi_version.cpp');
    copyfile(src, srcCopy, 'f');
    verSrc = fullfile(matlabroot, 'extern', 'version', 'cpp_mexapi_version.cpp');
    if ~isfile(verSrc)
        error('compile_cltm_mex:MissingVersion', 'Not found: %s', verSrc);
    end
    copyfile(verSrc, verCopy, 'f');

    inc = fullfile(matlabroot, 'extern', 'include');
    lib = fullfile(matlabroot, 'extern', 'lib', 'win64', 'mingw64');
    defFile = fullfile(lib, 'exportsmexfileversion.def');
    outTmp = fullfile(work, ['cltm_mc_mex.' mexext]);

    args = { ...
        '-m64', '-O3', '-fwrapv', '-DNDEBUG', ...
        '-DMATLAB_MEX_FILE', '-DTARGET_API_VERSION=800', ...
        '-fexceptions', '-fno-omit-frame-pointer', '-fopenmp', ...
        ['-I' inc], ...
        '-shared', '-static-libgcc', '-static-libstdc++', ...
        '-Wl,--no-undefined', ...
        ['-Wl,' defFile], ...
        srcCopy, verCopy, ...
        ['-L' lib], ...
        '-llibmx', '-llibmex', '-llibmat', '-lgomp', ...
        '-o', outTmp};

    cmd = sprintf('"%s"%s', gpp, sprintf(' "%s"', args{:}));
    if ~silent
        fprintf('%s\n', cmd);
    end
    [status, cmdout] = system(cmd);
    if status ~= 0 || ~isfile(outTmp)
        error('compile_cltm_mex:GppFailed', 'g++ failed (%d):\n%s', status, cmdout);
    end
    copyfile(outTmp, mexOut, 'f');
    warmup_cltm_mex();
end

function warmup_cltm_mex()
    try
        cltm_mc_mex(int32([0; 0]), int32(zeros(0, 1)), zeros(0, 1), 0, 0, uint32(1), 1);
    catch
    end
end

function ensure_mingw_on_path()
    gpp = find_gpp();
    if isempty(gpp)
        return;
    end
    mingwBin = fileparts(gpp);
    p = getenv('PATH');
    if ~contains(p, mingwBin, 'IgnoreCase', true)
        setenv('PATH', [mingwBin, pathsep, p]);
    end
end

function gpp = find_gpp()
    gpp = '';
    loc = strtrim(getenv('MW_MINGW64_LOC'));
    candidates = {};
    if ~isempty(loc)
        candidates{end + 1} = fullfile(loc, 'bin', 'g++.exe'); %#ok<AGROW>
        candidates{end + 1} = fullfile(loc, 'g++.exe'); %#ok<AGROW>
    end
    candidates{end + 1} = 'D:\MinGW64\mingw64\bin\g++.exe';
    candidates{end + 1} = 'C:\MinGW64\mingw64\bin\g++.exe';
    for i = 1:numel(candidates)
        if isfile(candidates{i})
            gpp = candidates{i};
            return;
        end
    end
    [status, out] = system('where g++');
    if status == 0
        lines = strsplit(strtrim(out), {'\r', '\n'});
        lines = lines(~cellfun(@isempty, lines));
        if ~isempty(lines)
            gpp = strtrim(lines{1});
        end
    end
end
