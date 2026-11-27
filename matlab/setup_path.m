function setup_path()
    root = fileparts(mfilename('fullpath'));
    addpath(root);
    addpath(fullfile(root, 'models'));
    addpath(fullfile(root, 'utils'));
    addpath(fullfile(root, 'algorithms'));
    addpath(fullfile(root, 'dataset'));
    if exist('compile_cltm_mex', 'file') == 2
        try
            compile_cltm_mex('silent', true);
        catch ME
            warning('DWIM:MexCompile', 'MEX not built (%s). CSR/parfor fallback is active.', ME.message);
        end
    end
end
