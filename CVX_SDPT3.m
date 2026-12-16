function [w,info,state] = CVX_SDPT3(H,q,state,options)
%CVX_SDPT3  Probe weighting via CVX and SDPT3.
%   [w,info,state] = CVX_SDPT3(H,q)
%   [w,info,state] = CVX_SDPT3(H,q,state,options)
%
%   H = real(B'*B)/M and q = real(B'*rho)/M. The output w is a column.
%   Use [] for a fresh state. A returned state can be reused for another
%   target q with the same H. No previous weights are used.
%   info.certified checks feasibility and the normalized Frank-Wolfe gap.
%
%   Requires an installed and configured CVX distribution with SDPT3.
%   The model is rebuilt at each call, including calls with a saved state.
%   CVX uses high precision with maxit = 20000. options.tolerance (1e-8)
%   controls the independent feasibility and gap check. The output is the
%   unmodified CVX solution. info.status records the CVX status.

if nargin < 3, state = []; end
if nargin < 4, options = []; end
if isempty(state)
    validateattributes(H,{'numeric'},{'real','finite','square','nonempty'},mfilename,'H');
    H = full(double(H));
    K = size(H,1);
    if norm(H-H',inf) > 128*K*eps*max(1,norm(H,inf))
        error('PW:Symmetry','H must be symmetric.');
    end
    settings = struct('tolerance',1e-8);
    state = struct('method',mfilename,'H',H,'scaleH',max(abs(H(:))), ...
        'options',settings);
elseif ~isstruct(state) || ~isscalar(state) || ...
        ~all(isfield(state,{'method','H','scaleH','options'})) || ...
        ~strcmp(state.method,mfilename) || ~isequal(state.H,H)
    error('PW:State','Use [] or a state from this function for the same H.');
end
H = state.H;
K = size(H,1);
validateattributes(q,{'numeric'},{'real','finite','vector','numel',K},mfilename,'q');
q = double(q(:));
o = state.options;
if ~isempty(options)
    if ~isstruct(options) || ~isscalar(options)
        error('PW:Options','options must be a scalar structure.');
    end
    names = fieldnames(options);
    for i = 1:numel(names)
        key = names{i};
        if ~isfield(o,key), error('PW:Options','Unknown option "%s".',key); end
        attrs = {'real','finite','scalar','positive'};
        if ismember(key,{'M','max_iterations'}), attrs{end+1} = 'integer'; end
        validateattributes(options.(key),{'numeric'},attrs,mfilename,key);
        o.(key) = double(options.(key));
    end
end
scale = max([state.scaleH,max(abs(q)),realmin]);

state.options = o;
if exist('cvx_begin','file')~=2
    error('PW:MissingCVX','Configure CVX with SDPT3 using cvx_setup before calling CVX_SDPT3.');
end
% Some installations resolve vec to a class method only. Temporarily
% enable the numeric helper supplied by the active CVX installation.
cvxRoot = fileparts(fileparts(which('cvx_begin')));
vecFolder = fullfile(cvxRoot,'functions','vec_');
vecFile = fullfile(vecFolder,'vec.m');
if isfile(vecFile) && ~strcmpi(which('vec'),vecFile)
    oldPath = path;
    restorePath = onCleanup(@()path(oldPath)); %#ok<NASGU>
    addpath(vecFolder,'-begin');
end
try
    cvx_begin quiet
        cvx_solver SDPT3
        cvx_precision high
        cvx_solver_settings('maxit',20000)
        variable w(K)
        minimize(0.5*quad_form(w,H) - q.'*w)
        subject to
            w >= 0;
            sum(w) == 1;
    cvx_end
catch err
    cvx_clear;
    rethrow(err);
end
iterations = cvx_slvitr;
status = cvx_status;

[passed,feasibility,gap,objective] = certify(H,q,w,o.tolerance,scale,true);
info = struct('solver',mfilename,'status',status,'iterations',iterations, ...
    'certified',passed,'raw_feasibility',feasibility,'normalized_gap',gap, ...
    'raw_objective',objective,'objective_scale',scale,'tolerance',o.tolerance);
info.solver = 'SDPT3';
info.cvx_status = cvx_status;
info.cvx_optval = cvx_optval;
info.cvx_slvtol = cvx_slvtol;
end

function [passed,feasibility,gap,objective] = certify(H,q,w,tol,scale,final)
% Evaluate the gap at the simplex projection. Always return the original w.
passed = false;
feasibility = Inf;
gap = Inf;
objective = NaN;
if any(~isfinite(w)), return; end
feasibility = max(abs(sum(w)-1),max(0,-min(w)));
if feasibility > tol && ~final, return; end
if final, objective = .5*w'*(H*w)-q'*w; end
u = sort(w,'descend');
t = (cumsum(u)-1)./(1:numel(w))';
j = find(u>t,1,'last');
if isempty(j)
    gap = NaN;
    return;
end
z = max(w-t(j),0);
g = H*z-q;
gap = max(0,z'*g-min(g))/scale;
passed = feasibility<=tol && gap<=tol;
end
