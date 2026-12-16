function [w,info,state] = DAU_ALM_60_60(H,q,state,options)
%DAU_ALM_60_60  DAU-ALM probe weighting with (initial penalty, balance ratio) = (60, 60).
%   [w,info,state] = DAU_ALM_60_60(H,q)
%   [w,info,state] = DAU_ALM_60_60(H,q,state,options)
%
%   Minimize 0.5*w'*H*w - q'*w subject to w >= 0 and sum(w) = 1.
%   Supply H = real(B'*B)/M and q = real(B'*rho)/M, with M = size(B,1).
%   The normalized comparison uses these coefficients directly.
%   Pass [] for a fresh state or reuse state for another q with the same H.
%   All primal and dual iterates restart at zero on each call.
%
%   Optional fields of options and their defaults
%       tolerance          1e-8    feasibility and normalized gap
%       max_iterations     20000   outer iterations
%       max_cg_iterations  1000    CG iterations per outer update
%       cg_tolerance       1e-8    absolute CG residual
%
%   w is the unmodified primal iterate. Check info.status and info.certified.
%   info.certified tests feasibility and the normalized Frank-Wolfe gap.
%   X. Li et al., "An efficient probe weighting method for MIMO OTA
%   testing," IEEE VTC-Spring, 2025. Updates follow (8)-(14).

if nargin < 3, state = []; end
if nargin < 4, options = []; end
if isempty(state)
    validateattributes(H,{'numeric'},{'real','finite','square','nonempty'},mfilename,'H');
    H = double(H);
    K = size(H,1);
    if norm(H-H',inf) > 64*K*eps*max(norm(H,inf),realmin)
        error('DAUALM:Symmetry','H must be symmetric.');
    end
    settings = struct('tolerance',1e-8,'max_iterations',20000, ...
        'max_cg_iterations',1000,'cg_tolerance',1e-8);
    state = struct('method',mfilename,'H',H,'scaleH',max(abs(H(:))), ...
        'options',settings);
elseif ~isstruct(state) || ~isscalar(state) || ...
        ~all(isfield(state,{'method','H','scaleH','options'})) || ...
        ~strcmp(state.method,mfilename) || ~isequal(state.H,H)
    error('DAUALM:State','Use [] or a state returned by this function for the same H.');
end
if ~isempty(options)
    state.options = mergeSettings(state.options,options);
end
o = state.options;
o.initial_mu = 60;
o.balance_ratio = 60;
o.penalty_growth = 1.1126;
o.paper_tolerance = 1e-8;
K = size(state.H,1);
validateattributes(q,{'numeric'},{'real','finite','vector','numel',K},mfilename,'q');
q = double(q(:));
G = state.H;
c = q;
w = zeros(K,1); Q = w; J = w; Z1 = w; Z2 = w; mu = o.initial_mu;
scale = max([state.scaleH,max(abs(q)),realmin]);
status = 'iteration_limit'; failure = ''; checks = 0; completed = 0;
cg_counts = zeros(o.max_iterations,1);
cg_limits = 0; native_first = NaN;
last_p = NaN; last_d = NaN; rq = Inf; rj = Inf; cg_residual = NaN;
cg_total = 0;
for iteration = 1:o.max_iterations
    % Solve (G + mu*I)w = b by conjugate gradients.
    mu_used = mu; b = c+(mu/2)*(Q+J)-.5*(Z1+Z2);
    r = b-(G*w+mu*w); s = r; rsold = r'*r;
    cg_steps = 0; cg_ok = false;
    if ~isfinite(rsold) || any(~isfinite(b))
        failure = 'nonfinite_CG_initial_residual';
    elseif rsold==0
        % An exact solution is already available.
        cg_ok = true; cg_residual = 0;
    else
        for cg = 1:o.max_cg_iterations
            As = G*s+mu_used*s; denominator = s'*As;
            if ~isfinite(denominator) || denominator<=0
                failure = 'CG_nonpositive_or_nonfinite_curvature'; break;
            end
            alpha = rsold/denominator;
            candidate = w+alpha*s; residual = r-alpha*As;
            rsnew = residual'*residual;
            if ~isfinite(alpha) || any(~isfinite(candidate)) || ~isfinite(rsnew)
                failure = 'nonfinite_CG_update'; break;
            end
            w = candidate; r = residual; cg_steps = cg;
            cg_residual = sqrt(rsnew);
            if cg_residual<o.cg_tolerance
                cg_ok = true; break;
            end
            s = r+(rsnew/rsold)*s; rsold = rsnew;
        end
    end
    cg_counts(iteration) = cg_steps; cg_total = cg_total+cg_steps;
    if ~isempty(failure), status='numerical_failure'; break; end
    if ~cg_ok, cg_limits=cg_limits+1; end
    % Project onto the unit-sum hyperplane and the nonnegative orthant.
    Q = w+Z1/mu_used-(sum(w)+sum(Z1)/mu_used-1)/K;
    shifted = w+Z2/mu_used; J = .5*(abs(shifted)+shifted);
    rq_vector = w-Q; rj_vector = w-J;
    last_p = rq_vector'*rq_vector+rj_vector'*rj_vector;
    difference = Q-J; last_d = mu_used*(difference'*difference);
    rq = norm(rq_vector,inf); rj = norm(rj_vector,inf);
    if any(~isfinite(Q)) || any(~isfinite(J)) || ~isfinite(last_p) || ~isfinite(last_d)
        failure = 'nonfinite_split_residual'; status = 'numerical_failure'; break;
    end
    % Update the penalty before updating the unscaled multipliers.
    if last_p>o.balance_ratio*last_d
        mu = mu_used*o.penalty_growth;
    elseif last_d>o.balance_ratio*last_p
        mu = mu_used/o.penalty_growth;
    end
    if ~isfinite(mu) || mu<=0
        failure = 'nonfinite_or_zero_penalty'; status = 'numerical_failure'; break;
    end
    Z1 = Z1+mu*rq_vector; Z2 = Z2+mu*rj_vector;
    if any(~isfinite(Z1)) || any(~isfinite(Z2))
        failure = 'nonfinite_multiplier'; status = 'numerical_failure'; break;
    end
    completed = iteration;
    native_met = rq<o.paper_tolerance && rj<o.paper_tolerance;
    if native_met && isnan(native_first), native_first=iteration; end
    % The benchmark uses the same feasibility and gap test for both profiles.
    checks = checks+1;
    passed = certify(G,q,w,o.tolerance,scale,false);
    if passed
        status = 'certified';
        break;
    end
end

% Report the final diagnostics even if the outer budget was exhausted.
[passed,feasibility,gap,objective] = certify(G,q,w,o.tolerance,scale,true);
info = struct('solver','DAU-ALM','profile','AB','status',status, ...
    'failure_reason',failure,'certified',passed,'iterations',iteration, ...
    'completed_iterations',completed,'cg_iterations',cg_total, ...
    'cg_iterations_by_outer',cg_counts(1:iteration),'cg_limit_count',cg_limits, ...
    'cg_residual',cg_residual,'mu_initial',o.initial_mu,'mu_final',mu, ...
    'mu_used_last',mu_used,'balance_ratio',o.balance_ratio, ...
    'penalty_growth',o.penalty_growth,'last_p',last_p,'last_d',last_d, ...
    'consensus_wQ',rq,'consensus_wJ',rj,'paper_first_iteration',native_first, ...
    'certificate_checks',checks+1,'normalized_gap',gap,'raw_feasibility',feasibility, ...
    'raw_objective',objective,'objective_scale',scale,'tolerance',o.tolerance);
end

function settings = mergeSettings(settings,overrides)
if ~isstruct(overrides) || ~isscalar(overrides)
    error('DAUALM:Options','options must be a scalar structure.');
end
names = fieldnames(overrides);
for i = 1:numel(names)
    key = names{i};
    if ~isfield(settings,key)
        error('DAUALM:Options','Unknown option "%s".',key);
    end
    attrs = {'real','finite','scalar','positive'};
    if ismember(key,{'max_iterations','max_cg_iterations'})
        attrs{end+1} = 'integer';
    end
    validateattributes(overrides.(key),{'numeric'},attrs,mfilename,key);
    settings.(key) = double(overrides.(key));
end
end

function [passed,feasibility,gap,objective] = certify(H,q,w,tol,scale,final)
% Only the gap uses the simplex projection. The output remains w.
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
