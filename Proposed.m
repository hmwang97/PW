function [w,info,state] = ProposedCompact(H,q,state,options)
%PROPOSEDCOMPACT Minimize 0.5*w'*H*w - q'*w for w >= 0 and sum(w) = 1.
%   H = real(B'*B)/M and q = real(B'*rho)/M. The weights form a column.
%   [w,info,state] = ProposedCompact(H,q);
%   [w2,info2] = ProposedCompact(H,q2,state);  % same H, independent target
%   options.tolerance = 1e-8, options.max_iterations = 20000 by default.
%   Set fallback to 'none' to disable the projected-gradient refinement.
%   Pass [] as state to change options. Check info.certified before use.

if nargin < 3, state = []; end
if nargin < 4 || isempty(options), options = struct(); end
n = size(H,1);
validateattributes(q,{'numeric'},{'vector','real','finite','numel',n});
q = full(double(q(:)));
if isempty(state)
    state = prepare(H,options);
elseif ~isstruct(state) || ~isfield(state,'compactH') || ~isequal(H,state.compactH)
    error('Use the state prepared for this H, or pass [].')
elseif ~isempty(fieldnames(options)) && ~isequal(settings(n,options),state.opt)
    error('Pass [] as state when changing options.')
end
opt = state.opt;
H = state.compactH;
A = state.A;
b = q/state.h;
scale = max([state.hmax; abs(q); realmin]);
ratio = scale/state.h;
if any(~isfinite(b)) || ~isfinite(ratio)
    error('The relative scale of H and q exceeds the floating-point range.')
end

% 1. Screen the equality-constrained solution.
pred = 0; active = 0; pg = 0;
phase = 'closed_form';
info.certified = false;
eq = [];
if ~isempty(state.P)
    eq = state.offset + state.P*b;
    if all(eq >= 0) && all(isfinite(eq))
        w = eq;
        info = assess(H,q,w,scale,opt.tolerance);
    end
end

% 2. Initialize the feasible weights and candidate support.
if ~info.certified
    if ~isempty(eq) && all(isfinite(eq))
        w = simplex(eq);
        S = w > 0;
    else
        [cost,j] = min(0.5*diag(A)-b);
        w = ones(n,1)/n;
        if state.singular || cost < sum(A,'all')/(2*n*n)-mean(b)
            w(:) = 0;
            w(j) = 1;
        end
        S = true(n,1);
    end
    % Failed full tangent Cholesky: grow the support from probe j directly.
    if ~state.singular
        phase = 'prediction';
        [w,pred,info] = predict(state,b,eq,S,w,q,scale);
    end
end

% 3. Correct the support, then refine only if the accuracy test fails.
if ~info.certified
    phase = 'active_set';
    [w,active] = correct(A,b,w,opt.max_iterations-pred,opt.tolerance*ratio);
    info = assess(H,q,w,scale,opt.tolerance);
end
if ~info.certified && ~strcmp(opt.fallback,'none')
    phase = 'projected_gradient';
    [w,pg] = refine(H,q,w,scale,opt,info.normalized_gap);
    info = assess(H,q,w,scale,opt.tolerance);
end
info.status = 'not_certified';
if info.certified, info.status = 'optimal'; end
info.raw_objective = 0.5*w'*(H*w)-q'*w;
info.phase = phase;
info.direct_solution = strcmp(phase,'closed_form');
info.iterations = pred+active;
info.fallback_iterations = pg;
info.total_iterations = pred+active+pg;
info.fallback_used = strcmp(phase,'projected_gradient');
end

function opt = settings(n,options)
opt = struct('tolerance',1e-8,'max_iterations',20000, ...
    'fallback_max_iterations',max(1000,min(20000,20*n)),'fallback','auto');
if ~isstruct(options) || ~isscalar(options), error('Expected scalar options.'); end
for key = fieldnames(options)'
    name = key{1};
    if ~isfield(opt,name), error('Unknown option: %s',name); end
    opt.(name) = options.(name);
end
validateattributes(opt.tolerance,{'numeric'},{'real','finite','positive','scalar'});
for k = {'max_iterations','fallback_max_iterations'}
    validateattributes(opt.(k{1}),{'numeric'},{'real','finite','positive','integer','scalar'});
end
opt.fallback = validatestring(opt.fallback,{'auto','projected_gradient','none'});
end

function s = prepare(H,options)
validateattributes(H,{'numeric'},{'2d','square','nonempty','real','finite'});
H = full(double(H));
n = size(H,1);
s.opt = settings(n,options);
s.compactH = H;
s.hmax = max(abs(H),[],'all');
s.h = s.hmax;
if s.h == 0, s.h = 1; end
A = H/s.h;
if norm(A-A',inf) > 128*n*eps*max(1,norm(A,inf))
    error('H must be symmetric.')
end
s.A = (A+A')/2;
s.singular = false;
s.P = []; s.offset = [];
if n == 1, s.P = 0; s.offset = 1; return; end

% A rank-one lift in the all-ones direction adds a constant on the simplex.
A = s.A;
for attempt = 1:2
    a = norm(A,inf);
    [R,flag] = chol(A);
    if flag == 0
        T = linsolve(R',eye(n),struct('LT',true));
        G = T'*T;
        if 1/(a*norm(G,inf)) > sqrt(eps) && norm(A*G-eye(n),inf) <= 64*n*eps
            u = sum(G,2);
            offset = u/sum(u);
            P = G-u*offset';
            if sum(u)>0 && all(isfinite(P),'all') && all(isfinite(offset))
                s.offset = offset;
                s.P = (P+P')/2;
                s.A = A;
                return
            end
        end
    end
    if attempt == 2 || a == 0 || norm(sum(A,2),inf) > 64*n*eps*a, break; end
    A = A+a/n;
end

% Test curvature only along directions that preserve the power sum.
C = tangentMatrix(s.A);
[~,flag] = chol(C,'lower');
s.singular = flag ~= 0;
if s.singular
    d = eig(C);
    if min(d) < -64*n*eps*max([realmin;norm(s.A,inf);abs(d)])
        error('H must be positive semidefinite on the unit-sum tangent space.')
    end
end
end

function [best,it,info] = predict(s,b,eq,S,best,q,scale)
n = numel(b);
limit = min(s.opt.max_iterations-1,2+ceil(log2(max(2,n))));
visited = false(n,limit);
bound = s.opt.tolerance*(scale/s.h);
bestCost = best'*(0.5*s.A*best-b);
it = 0;
info.certified = false;
while it < limit && any(S)
    if any(all(visited(:,1:it)==S,1)), break; end
    it = it+1;
    visited(:,it) = S;
    [x,eta] = reduced(s.A,b,s.P,eq,S);
    if isempty(x) || any(~isfinite(x)), break; end
    trial = zeros(n,1);
    trial(S) = x;
    g = s.A*trial-b;
    if isempty(eta), eta = -mean(g(S)); end
    candidate = normalizePower(trial);
    if all(x>=0)
        info = assess(s.compactH,q,candidate,scale,s.opt.tolerance);
        if info.certified, best = candidate; return; end
    end
    cost = candidate'*(0.5*s.A*candidate-b);
    if cost < bestCost, best = candidate; bestCost = cost; end
    % Drop negative entries and admit inactive probes violating stationarity.
    S = (S & (trial>=0)) | (~S & (g+eta < -bound));
end
end

function [x,eta] = reduced(A,b,P,eq,S)
% Use the smaller complement system when its factorization succeeds.
eta = [];
I = ~S;
if ~isempty(P)
    if ~any(I), x = eq; return; end
    if nnz(I) < nnz(S)
        [R,flag] = chol(P(I,I));
        if flag == 0
            x = eq(S)-P(S,I)*backsolve(R,eq(I));
            if all(isfinite(x)), return; end
        end
    end
    [R,flag] = chol(A(S,S));
    if flag == 0
        pair = backsolve(R,[b(S),ones(nnz(S),1)]);
        eta = (sum(pair(:,1))-1)/sum(pair(:,2));
        x = pair(:,1)-eta*pair(:,2);
        return
    end
end
[x,~] = faceMinimum(A,b,find(S));
end

function y = backsolve(R,d)
y = linsolve(R',d,struct('LT',true));
y = linsolve(R,y,struct('UT',true));
end

function [w,it] = correct(A,b,w,limit,tol)
% At a face minimum add the most improving probe. At a boundary drop a probe.
n = numel(w);
tiny = 32*n*eps;
S = w > tiny;
g = A*w-b;
rounding = 256*eps*max([1,norm(A,inf),norm(b,inf)]);
it = 0;
while it < limit && w'*g-min(g) > tol
    it = it+1;
    ids = find(S);
    [x,d] = faceMinimum(A,b,ids);
    if ~isempty(x)
        p = -w;
        p(ids) = x-w(ids);
        step = 1;
    elseif ~isempty(d)
        p = zeros(n,1);
        p(ids) = d;
        step = Inf;
    else
        break
    end
    decreasing = find(S & p < -tiny);
    hit = [];
    if ~isempty(decreasing)
        [t,j] = min(-w(decreasing)./p(decreasing));
        if t < step, step = max(0,t); hit = decreasing(j); end
    end
    if ~isfinite(step), break; end
    trial = normalizePower(w+step*p);
    gt = A*trial-b;
    if 0.5*trial'*(gt-b) > 0.5*w'*(g-b)+rounding, break; end
    if ~isempty(hit)
        trial(hit) = 0;
        trial = normalizePower(trial);
        gt = A*trial-b;
    end
    w = trial; g = gt;
    S = w > tiny;
    if ~isempty(hit), continue; end
    I = find(~S);
    if isempty(I), break; end
    [~,j] = min(g(I));
    S(I(j)) = true;
end
end

function [x,d] = faceMinimum(A,b,J)
% Eliminate the last weight on the face. Use an orthonormal basis if needed.
k = numel(J);
x = []; d = [];
if k == 1, x = 1; return; end
I = J(1:end-1); a = J(end);
v = A(I,a); c = A(a,a);
C = A(I,I)-v-v'+c;
C = (C+C')/2;
[R,flag] = chol(C);
if flag == 0
    rhs = b(I)-b(a)-(v-c);
    y = backsolve(R,rhs);
    err = 256*k*eps*max(realmin,norm(C,inf)*norm(y,inf)+norm(rhs,inf));
    if all(isfinite(y)) && norm(C*y-rhs,inf) <= err
        x = [y;1-sum(y)];
        return
    end
end

F = A(J,J);
[C,v] = tangentMatrix(F);
rhs = b(J)-sum(F,2)/k;
rhs = rhs-2*v*(v'*rhs);
rhs = rhs(1:end-1);
[V,D] = eig(C,'vector');
keep = D > 64*k*eps*max([realmin;norm(F,inf);abs(D)]);
z = V'*rhs;
zeroPart = V(:,~keep)*z(~keep);
if norm(zeroPart) > 128*k*eps*max([realmin,norm(b(J),inf),norm(F,inf)])
    p = [zeroPart;0];
    d = p-2*v*(v'*p);
else
    p = [V(:,keep)*(z(keep)./D(keep));0];
    x = 1/k+p-2*v*(v'*p);
end
end

function [C,v] = tangentMatrix(F)
% A Householder reflection maps the unit-sum normal to the last coordinate.
k = size(F,1);
v = -ones(k,1)/sqrt(k);
v(end) = v(end)+1;
v = v/norm(v);
u = F*v;
C = F-2*v*u'-2*u*v'+4*(v'*u)*(v*v');
C = C(1:k-1,1:k-1);
C = (C+C')/2;
end

function [best,it] = refine(H,q,w,scale,opt,bestGap)
% Restarted accelerated projected gradient, bounded independently.
L = norm(H,inf);
best = w; it = 0;
if L == 0
    [~,j] = max(q);
    best = zeros(size(w)); best(j) = 1;
    return
end
t = 1; y = w;
cost = w'*(0.5*H*w-q);
for it = 1:opt.fallback_max_iterations
    x = simplex(y-(H*y-q)/L);
    next = x'*(0.5*H*x-q);
    if next > cost+64*eps*max(scale,abs(cost))
        y = w; t = 1;
        x = simplex(w-(H*w-q)/L);
        next = x'*(0.5*H*x-q);
    end
    test = assess(H,q,x,scale,opt.tolerance);
    if test.certified, best = x; return; end
    if test.normalized_gap < bestGap, best = x; bestGap = test.normalized_gap; end
    tNext = (1+sqrt(1+4*t*t))/2;
    if (y-x)'*(x-w) > 0
        y = x; t = 1;
    else
        y = x+(t-1)/tNext*(x-w); t = tNext;
    end
    w = x; cost = next;
end
end

function w = normalizePower(w)
w = max(w,0);
s = sum(w);
if s>0, w = w/s; else, w(:) = 1/numel(w); end
end

function z = simplex(w)
u = sort(w,'descend');
t = (cumsum(u)-1)./(1:numel(w))';
j = find(u>t,1,'last');
if isempty(j)
    [~,j] = max(w);
    z = zeros(size(w)); z(j) = 1;
else
    z = max(w-t(j),0);
end
end

function info = assess(H,q,w,scale,tol)
% Check feasibility on the returned weights and optimality on their projection.
r = max([abs(sum(w)-1),0,-min(w)]);
z = simplex(w);
g = H*z-q;
gap = max(0,z'*g-min(g))/scale;
info.certified = all(isfinite([w;g;gap;r])) && max(r,gap)<=tol;
info.raw_feasibility = r;
info.normalized_gap = gap;
end
