function [w,info,state] = DRPW(H,q,state,options)
%DRPW  Douglas-Rachford probe weighting with a closed-form first step.
%   [w,info,state] = DRPW(H,q)
%   [w,info,state] = DRPW(H,q,state,options)
%
%   H = real(B'*B)/M and q = real(B'*rho)/M. The output w is a column.
%   Use [] for a fresh state. A returned state can be reused for another
%   target q with the same H. No previous weights are used.
%   info.certified checks feasibility and the normalized Frank-Wolfe gap.
%
%   Options: tolerance (1e-8), max_iterations (20000), gamma_raw (1e-4),
%   mu (1.9, in (0,2)), and M (32761 sampling pairs for channels_4960).
%   Example: [w,info] = DRPW(H,q,[],struct('mu',1.5,'tolerance',1e-12)).
%   The supplied DRPW implementation uses pinv(M*H) and the update
%   v = v + mu*(u-w). The proximal matrix is built on first use.
%   info.direct_solution is true if no splitting step was required.

if nargin < 3, state = []; end
if nargin < 4, options = []; end
if isempty(state)
    validateattributes(H,{'numeric'},{'real','finite','square','nonempty'},mfilename,'H');
    H = full(double(H));
    K = size(H,1);
    if norm(H-H',inf) > 128*K*eps*max(1,norm(H,inf))
        error('PW:Symmetry','H must be symmetric.');
    end
    settings = struct('tolerance',1e-8, 'max_iterations',20000, ...
        'M',32761,'gamma_raw',1e-4,'mu',1.9);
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

if o.mu >= 2, error('DRPW:Mu','mu must lie in (0,2).'); end
if ~isfield(state,'G') || state.options.M ~= o.M
    % Use the original unnormalized cross products and pinv threshold.
    state.T1 = o.M*H;
    state.e = ones(K,1);
    state.G = pinv(state.T1);
    state.alpha_row = (2*state.e')*state.G;
    state.denominator = (state.e'*state.G)*state.e;
    state.R = [];
end
if state.options.gamma_raw ~= o.gamma_raw, state.R = []; end
state.options = o;
T2 = o.M*q;
alpha = (state.alpha_row*T2-2)/state.denominator;
w = state.G*(T2-0.5*alpha*state.e);
iterations = 0;
direct = ~(min(w)<0);
if direct
    status = 'closed_nonnegative';
    if any(~isfinite(w)), status = 'nonfinite_closed_formula'; end
else
    % Retain the initial simplex projection used in the original code.
    Y = w.';
    X = sort(Y,2,'descend');
    T = (cumsum(X,2)-1)*diag(sparse(1./(1:K)));
    j = sum(X>T,2);
    if j==0 || any(~isfinite(w))
        status = 'nonfinite_initialization';
        w = nan(K,1);
    else
        w = max(Y-T(j),0).';
        v = w;
        if isempty(state.R)
            state.R = inv(2*o.gamma_raw*state.T1 + eye(K));
            state.eR = state.e'*state.R;
            state.prox_denominator = state.eR*state.e;
        end
        R = state.R;
        b = 2*o.gamma_raw*T2;
        status = 'iteration_limit';
        for iterations = 0:o.max_iterations
            if certify(H,q,w,o.tolerance,scale,false)
                status = 'certified';
                break;
            end
            if any(~isfinite(w)) || any(~isfinite(v))
                status = 'nonfinite';
                break;
            end
            if iterations==o.max_iterations, break; end
            reflected = 2*w-v+b;
            u = R*reflected-((state.eR*reflected-1)/state.prox_denominator)*R*state.e;
            v = v+o.mu*(u-w);
            w = v;
            w(w<0) = 0;
        end
    end
end

[passed,feasibility,gap,objective] = certify(H,q,w,o.tolerance,scale,true);
info = struct('solver',mfilename,'status',status,'iterations',iterations, ...
    'certified',passed,'raw_feasibility',feasibility,'normalized_gap',gap, ...
    'raw_objective',objective,'objective_scale',scale,'tolerance',o.tolerance);
info.direct_solution = direct;
info.gamma_raw = o.gamma_raw;
info.mu = o.mu;
info.M = o.M;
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
