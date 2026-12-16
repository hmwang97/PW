function [w,info,state] = MD(H,q,state,options)
%MD  Mirror descent probe weighting (Han et al., 2024).
%   [w,info,state] = MD(H,q)
%   [w,info,state] = MD(H,q,state,options)
%
%   H = real(B'*B)/M and q = real(B'*rho)/M. The output w is a column.
%   Use [] for a fresh state. A returned state can be reused for another
%   target q with the same H. No previous weights are used.
%   info.certified checks feasibility and the normalized Frank-Wolfe gap.
%
%   Options: tolerance (1e-8), max_iterations (20000).
%   The common gradient factor 2*M cancels in the normalized step.
%   The initial iterate is ones(K,1), as in the reference algorithm.
%   Exponentials are shifted by max(v) for numerical stability.

if nargin < 3, state = []; end
if nargin < 4, options = []; end
if isempty(state)
    validateattributes(H,{'numeric'},{'real','finite','square','nonempty'},mfilename,'H');
    H = full(double(H));
    K = size(H,1);
    if norm(H-H',inf) > 128*K*eps*max(1,norm(H,inf))
        error('PW:Symmetry','H must be symmetric.');
    end
    settings = struct('tolerance',1e-8, 'max_iterations',20000);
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
w = ones(K,1);
iterations = 0;
status = 'iteration_limit';
while true
    if certify(H,q,w,o.tolerance,scale,false)
        status = 'optimal';
        break;
    end
    if iterations==o.max_iterations, break; end
    r = H*w-q;
    rnorm = norm(r,inf);
    if ~isfinite(rnorm) || any(~isfinite(r))
        status = 'numerical_failure';
        break;
    elseif rnorm==0
        status = 'undefined_zero_gradient';
        break;
    end
    n = iterations+1;
    v = log(w)-(sqrt(2)/sqrt(n+1))*(r/rnorm);
    vmax = max(v);
    if ~isfinite(vmax)
        status = 'numerical_failure';
        break;
    end
    unnormalized = exp(v-vmax);
    w = unnormalized/sum(unnormalized);
    iterations = n;
    if any(~isfinite(w))
        status = 'numerical_failure';
        break;
    end
end

[passed,feasibility,gap,objective] = certify(H,q,w,o.tolerance,scale,true);
info = struct('solver',mfilename,'status',status,'iterations',iterations, ...
    'certified',passed,'raw_feasibility',feasibility,'normalized_gap',gap, ...
    'raw_objective',objective,'objective_scale',scale,'tolerance',o.tolerance);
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
