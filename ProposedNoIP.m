function [w,info,state] = ProposedNoIP(H,q,state,options)
%PROPOSEDNOIP  Support-set optimization for MIMO OTA probe weighting (V7).
%   w = ProposedNoIP(H,q) minimizes 0.5*w'*H*w - q'*w for w >= 0, sum(w) = 1.
%   Use the real, normalized K-by-K matrix H = real(B'*B)/M and the
%   K-vector q = real(B'*rho)/M. The output w is a K-by-1 power vector.
%
%   [w,info,state] = ProposedNoIP(H,q) also returns solver diagnostics and
%   the setup for this H. For the next target, use ProposedNoIP(H,qNext,state).
%   Each call starts without previous weights or target-specific factors.
%
%   [w,info,state] = ProposedNoIP(H,q,[],options) accepts a scalar struct.
%   options.tolerance defaults to 1e-8 and options.max_iterations to 20000.
%   options.fallback_max_iterations defaults to max(1000,min(20000,20*K)).
%   When the full tangent Cholesky factorization fails, start from
%   the best single probe and skip batch prediction. Final refinement
%   uses only projected gradient ('auto' or 'projected_gradient').
%   Set options.fallback='none' to disable the secondary stages.
%
%   info.certified indicates that info.raw_feasibility and
%   info.normalized_gap both meet the tolerance. info.raw_objective
%   excludes the target-only constant. info.iterations counts primary
%   updates and info.fallback_iterations counts additional refinement.
%   Inspect info.status and info.certified before using the weights.

if nargin < 3, state = []; end
if nargin < 4 || isempty(options), options = struct(); end
if ~isstruct(options) || ~isscalar(options)
    error('Proposed:Options','options must be a scalar struct.');
end
if ~isnumeric(q) || ~isreal(q) || ~isvector(q) || numel(q) ~= size(H,1) || any(~isfinite(q))
    error('Proposed:Input','q must be a finite real vector matching H.');
end
q = double(q(:));
if isempty(state)
    K = size(H,1);
    opts = struct('tolerance',1e-8,'certificate','gap','max_iterations',20000, ...
        'fallback_max_iterations',max(1000,min(20000,20*K)), ...
        'warm_start',false,'fallback','auto');
    names = fieldnames(options);
    for j = 1:numel(names)
        key = names{j};
        if ~ismember(key,{'tolerance','max_iterations','fallback_max_iterations', ...
                'fallback','cache_capacity','cache_bytes'})
            error('Proposed:Options','Unknown option "%s".',key);
        end
        opts.(key) = options.(key);
    end
    state = dg7_prepare(H,opts);
else
    if ~isstruct(state) || ~isscalar(state) || ~isfield(state,'schema') || ...
            ~strcmp(state.schema,'dispatch_simplex_noip_trial_v1') || ~isfield(state,'rawH') || ...
            ~isnumeric(H) || ~isreal(H) || ~isequal(state.rawH,H)
        error('Proposed:State','Use the state from Proposed with the same H, or pass [].');
    end
    names = fieldnames(options);
    for j = 1:numel(names)
        key = names{j};
        if ~isfield(state.opts,key) || ~isequal(state.opts.(key),options.(key))
            error('Proposed:State','Pass [] as state when changing options.');
        end
    end
end

% Only the H-dependent state is reused between independent targets.
[w,info] = dg7_solve(state,q,false);
[c,diagnostic] = checked_metrics(state.rawH,q,w,state.opts.tolerance);
info.certified = c.passed;
info.raw_feasibility = c.raw_feasibility;
info.normalized_gap = c.normalized_gap;
info.raw_objective = c.raw_objective;
info.objective = c.raw_objective;
info.objective_available = isfinite(c.raw_objective);
info.certificate_checks = info.certificate_checks + 1;
if diagnostic.guard_applied, info.error_message = diagnostic.error_message; end
end

function state=dg7_prepare(H,opts)
% Check the scaled Gram matrix and prepare the equality-constrained map.
% Prepare a tangent-space solver if the map fails the numerical checks.
if nargin<2, opts=struct; end
if ~isstruct(opts)||~isscalar(opts), error('AutoSimplex:Options','opts must be scalar.'); end
if ~isnumeric(H)||~isreal(H)||isempty(H)||~ismatrix(H)||size(H,1)~=size(H,2)||any(~isfinite(H),'all')
    error('AutoSimplex:Input','H must be a finite real square matrix.');
end
n=size(H,1);
fixed=struct('tolerance',1e-10,'certificate','kkt','max_iterations',max(100,5*n*n), ...
    'warm_start',true,'fallback','auto','fallback_max_iterations',max(1000,min(20000,20*n)), ...
    'cache_capacity',32,'cache_bytes',64*1024^2,'initial_w',[]);
names=fieldnames(opts);
for j=1:numel(names)
    if ~isfield(fixed,names{j}), error('AutoSimplex:Options','Unknown option: %s.',names{j}); end
    fixed.(names{j})=opts.(names{j});
end
if ~positive_option(fixed.tolerance)||~budget(fixed.max_iterations)|| ...
        ~budget(fixed.fallback_max_iterations)||~budget(fixed.cache_capacity)||~positive_option(fixed.cache_bytes)
    error('AutoSimplex:Options','Invalid accuracy, budget or cache option.');
end
value=fixed.warm_start;
if ~(islogical(value)||isnumeric(value))||~isreal(value)||~isscalar(value)||~isfinite(value)||~any(value==[0 1])
    error('AutoSimplex:Options','Invalid warm_start.');
end
fixed.warm_start=logical(value);
fixed.certificate=choice(fixed.certificate,{'gap','kkt'});
fixed.fallback=choice(fixed.fallback,{'auto','none','projected_gradient'});
if ~isempty(fixed.initial_w)
    value=fixed.initial_w;
    if ~isnumeric(value)||~isreal(value)||numel(value)~=n||any(~isfinite(value),'all')
        error('AutoSimplex:InitialPoint','Invalid initial_w.');
    end
    fixed.initial_w=double(value(:));
end
raw=full(double(H)); hmax=max(abs(raw),[],'all'); hs=hmax;
if hs==0, hs=1; end
H=raw/hs; normH=norm(H,inf);
if norm(H-H',inf)>128*n*eps*max(1,normH)
    error('AutoSimplex:Symmetry','H must be symmetric.');
end
H=(H+H')/2;
P=[]; b=[]; reliable=false; reason='non_spd'; v5=[]; equalityLift=0;
if n==1
    P=0; b=1; reliable=true; reason='';
else
    for attempt=1:2
      [R,flag]=chol(H);
      if flag==0
        % No condition-number factorization is necessary: the computed
        % inverse gives a scale-aware reciprocal-condition estimate, and
        % its ORIGINAL matrix residual is checked before using the map.
        T=linsolve(R',eye(n),struct('LT',true)); G=T'*T;
        normG=norm(G,inf); rcondEstimate=1/(normH*normG);
        inverseResidual=norm(H*G-eye(n),inf);
        if isfinite(rcondEstimate)&&rcondEstimate>sqrt(eps)&& ...
                all(isfinite(G),'all')&&isfinite(inverseResidual)&&inverseResidual<=64*n*eps
            u=sum(G,2); den=sum(u);
            if isfinite(den)&&den>0
                b=u/den; P=G-u*b'; P=(P+P')/2;
                if all(isfinite(P),'all')&&all(isfinite(b))
                    reliable=true; reason='';
                end
            end
        else
            reason='unresolved_spd_inverse';
        end
      end
      if reliable, break; end
      % If the equality normal is a numerical null direction, a rank-one
      % lift adds only a constant on the simplex.
      % Retry even if the first Cholesky succeeded but was unresolved.
      if attempt==1&&normH>0&&norm(sum(H,2),inf)<=64*n*eps*normH
          equalityLift=normH/n; H=H+equalityLift; normH=norm(H,inf);
      else, break; end
    end
end
if ~reliable
    % This also validates convexity on the sum-zero tangent space. Thus a
    % failed SPD fast path never silently accepts a nonconvex input.
    v5=dg7_fast_prepare(raw,fixed);
    P=[]; b=[];
end
template=struct('status','not_solved','iterations',0,'total_iterations',0, ...
    'certificate_checks',0,'normalized_gap',Inf,'gap',Inf,'feasibility',Inf,'kkt',NaN, ...
    'objective',NaN,'objective_available',false,'objective_scale',NaN,'certificate',fixed.certificate, ...
    'requested_tolerance',fixed.tolerance,'roundoff_recommendation',64*n*eps, ...
    'effective_tolerance',fixed.tolerance,'requested_tolerance_satisfied',false, ...
    'direct_solution',false,'direct_attempted',false,'direct_certificate_checked',false, ...
    'direct_rejection','','v5_used',false,'phase','not_solved','initialization','cold', ...
    'warm_start_requested',false,'warm_start_used',false,'fallback_used',false, ...
    'fallback_iterations',0,'fallback_seconds',0,'factorizations',0,'cache_hits',0,'details',[], ...
    'primary_iteration_budget',fixed.max_iterations,'fallback_iteration_budget',fixed.fallback_max_iterations);
state=struct('schema','dispatch_simplex_noip_trial_v1','n',n,'H',H,'rawH',raw,'h_scale',hs,'h_max',hmax, ...
    'normH',normH,'opts',fixed,'P',P,'offset',b,'direct_available',reliable, ...
    'direct_skip_reason',reason,'equality_lift',equalityLift,'v5',v5,'last_w',[],'solves',0, ...
    'faces',{{}},'face_sizes',zeros(1,0),'cache_usage',0, ...
    'want_kkt',strcmp(fixed.certificate,'kkt'),'weight_tolerance',32*n*eps,'info_template',template);
end

function yes=positive_option(value)
yes=isnumeric(value)&&isreal(value)&&isscalar(value)&&isfinite(value)&&value>0;
end

function yes=budget(value)
yes=positive_option(value)&&value>=1&&value==floor(value);
end

function value=choice(value,allowed)
if isstring(value)&&isscalar(value), value=char(value); end
if ~ischar(value)||~isrow(value)||~any(strcmp(value,allowed))
    error('AutoSimplex:Options','Invalid certificate or fallback choice.');
end
end

function [w,info,state]=dg7_solve(state,q,warm_start)
% Test the closed-form candidate and predict a support using the smaller
% of the support and complement systems when both are available.
if ~isstruct(state)||~isscalar(state)||~isfield(state,'schema')||~strcmp(state.schema,'dispatch_simplex_noip_trial_v1')
    error('AutoSimplex:State','Use dg7_prepare.');
end
if nargin<3, warm_start=state.opts.warm_start;
elseif ~islogical(warm_start)||~isscalar(warm_start), error('AutoSimplex:Options','warm_start must be logical.'); end
if ~isnumeric(q)||~isreal(q)||numel(q)~=state.n||any(~isfinite(q),'all')
    error('AutoSimplex:Input','Invalid q.');
end
q=double(q(:)); n=state.n; tol=state.opts.tolerance;
scale=max([state.h_max;abs(q);realmin]); qs=q/state.h_scale;
if any(~isfinite(qs)), error('AutoSimplex:Range','Unrepresentable H/q scale.'); end
info=state.info_template; info.warm_start_requested=warm_start; info.objective_scale=scale;
candidate=[]; w=[];
if state.direct_available
    info.direct_attempted=true; candidate=state.offset+state.P*qs;
    if any(~isfinite(candidate)), info.direct_rejection='nonfinite_candidate';
    elseif min(candidate)<0, info.direct_rejection='negative_candidate';
    elseif abs(sum(candidate)-1)>tol, info.direct_rejection='affine_feasibility';
    else
        [ok,info]=certify_spd(state,q,candidate,scale,info);
        info.direct_certificate_checked=true;
        if ok
            w=candidate; info.direct_solution=true; info.phase='spd_affine_direct';
            info.initialization='certified_equality'; state.last_w=w; state.solves=state.solves+1; return;
        end
        info.direct_rejection='certificate_failed';
    end
else
    info.direct_rejection=state.direct_skip_reason;
end

if state.direct_available&&n>1
    if ~isempty(state.opts.initial_w)
        w=project_spd_candidate(state.opts.initial_w); S=w>state.weight_tolerance;
        info.warm_start_used=true; info.initialization='explicit';
    elseif warm_start&&~isempty(state.last_w)
        w=state.last_w; S=w>state.weight_tolerance;
        info.warm_start_used=true; info.initialization='previous';
    else
        w=project_spd_candidate(candidate); S=w>0;
    end
    if ~any(S), [~,j]=max(w); S(j)=true; end
    % Reserve a primary step for the tangent-space solver.
    limit=min(max(0,state.opts.max_iterations-1),2+ceil(log2(max(2,n))));
    visited=false(n,0);
    for k=1:limit
        if any(all(visited==S,1)), break; end
        visited(:,end+1)=S; %#ok<AGROW>
        ids=find(S);
        [face,state,hit,x,lambda]=get_spd_face(state,ids,qs,candidate);
        info.factorizations=info.factorizations+~hit; info.cache_hits=info.cache_hits+hit;
        info.iterations=info.iterations+1;
        if isempty(x), break; end
        if any(~isfinite(x)), break; end
        trial=zeros(n,1); trial(ids)=x;
        g=state.H*trial-qs;
        if any(~isfinite(g)), break; end
        if isnan(lambda), lambda=-mean(g(ids)); end
        if min(x)>=0
            trial=normalize_spd_candidate(trial);
            [ok,info]=certify_spd(state,q,trial,scale,info);
            w=trial;
            if ok
                info.phase='spd_block_active_set'; info.total_iterations=info.iterations;
                state.last_w=w; state.solves=state.solves+1; return;
            end
        else
            w=normalize_spd_candidate(trial);
        end
        % Reinsert every globally dual-violating coordinate. No support
        % prediction permanently removes any variable from the original QP.
        bound=tol*(scale/state.h_scale);
        next=S; next(ids(x<0))=false; next(~S & g+lambda < -bound)=true;
        if ~any(next)||isequal(next,S), break; end
        S=next;
    end
end

% Prepare the tangent-space solver on demand.
if isempty(state.v5), state.v5=dg7_fast_prepare(state.rawH,state.opts); end
options=state.opts; options.warm_start=warm_start;
options.max_iterations=state.opts.max_iterations-info.iterations;
if options.max_iterations<1, error('AutoSimplex:Budget','Missing reserved budget.'); end
if ~isempty(w)
    options.initial_w=w;
elseif warm_start&&~isempty(state.last_w)
    state.v5.last_w=state.last_w;
end
[w,details,state.v5]=dg7_fast_solve(state.v5,q,options);
info.v5_used=true; info.details=details;
info.iterations=info.iterations+details.iterations;
info.total_iterations=info.iterations+details.fallback_iterations;
info.certificate_checks=info.certificate_checks+details.certificate_checks;
info.fallback_used=details.fallback_used; info.fallback_iterations=details.fallback_iterations;
info.fallback_seconds=details.fallback_seconds; info.phase=['dispatch_then_' details.phase];
info.status=details.status;
if isempty(candidate), info.initialization=details.initialization; info.warm_start_used=details.warm_start_used; end
[ok,info]=certify_spd(state,q,w,scale,info);
if ~ok&&strcmp(info.status,'optimal'), info.status='final_certificate_failed'; end
state.last_w=w; state.solves=state.solves+1;
end

function [face,state,hit,x,lambda]=get_spd_face(state,ids,q,affine)
hit=false; x=[]; lambda=NaN; matching=find(state.face_sizes==numel(ids));
if numel(ids)==state.n
    face=struct('R',1); x=affine; hit=true; return;
end
for i=numel(matching):-1:1
    at=matching(i);
    if isequal(state.faces{at}.ids,ids)
        face=state.faces{at}; hit=true;
        if isempty(face.R), return; end
        if face.kind==2
            a=linsolve(face.R,linsolve(face.R',affine(face.inactive),struct('LT',true)),struct('UT',true));
            x=affine(ids)-face.cross*a;
        else
            y=linsolve(face.R,linsolve(face.R',q(ids),struct('LT',true)),struct('UT',true));
            lambda=(sum(y)-1)/face.den; x=y-lambda*face.u;
        end
        return;
    end
end
kind=1; inactive=[]; cross=[]; u=[]; den=NaN; R=[];
% Use the smaller equivalent system, not a geometry-specific rule.
if state.n-numel(ids)<numel(ids)
    mask=true(state.n,1); mask(ids)=false; inactive=find(mask);
    [R,flag]=chol(state.P(inactive,inactive));
    if flag==0
        kind=2; cross=state.P(ids,inactive);
        a=linsolve(R,linsolve(R',affine(inactive),struct('LT',true)),struct('UT',true));
        x=affine(ids)-cross*a;
    else, R=[]; end
end
if isempty(R)
    inactive=[]; cross=[];
    [R,flag]=chol(state.H(ids,ids));
    if flag==0
        pair=linsolve(R,linsolve(R',[q(ids),ones(numel(ids),1)],struct('LT',true)),struct('UT',true));
        y=pair(:,1); u=pair(:,2); den=sum(u);
        if any(~isfinite(u))||~isfinite(den)||den<=0, R=[]; x=[];
        else, lambda=(sum(y)-1)/den; x=y-lambda*u; end
    else, R=[]; x=[]; end
end
face=struct('ids',ids,'R',R,'u',u,'den',den,'kind',kind,'inactive',inactive,'cross',cross, ...
    'bytes',8*(numel(R)+numel(u)+numel(ids)+numel(inactive)+numel(cross)+1));
if isempty(R), return; end
if state.opts.cache_capacity<=1||face.bytes>state.opts.cache_bytes, return; end
while ~isempty(state.faces)&&(numel(state.faces)>=state.opts.cache_capacity-1|| ...
        state.cache_usage+face.bytes>state.opts.cache_bytes)
    state.cache_usage=state.cache_usage-state.faces{1}.bytes;
    state.faces(1)=[]; state.face_sizes(1)=[];
end
if state.cache_usage+face.bytes<=state.opts.cache_bytes
    state.faces{end+1}=face; state.face_sizes(end+1)=numel(ids);
    state.cache_usage=state.cache_usage+face.bytes;
end
end

function [ok,info]=certify_spd(state,q,w,scale,info)
ok=false; info.certificate_checks=info.certificate_checks+1;
info.requested_tolerance_satisfied=false; info.normalized_gap=Inf;
info.gap=Inf; info.feasibility=Inf; info.kkt=NaN;
if any(~isfinite(w)), return; end
feas=max(abs(sum(w)-1),max(0,-min(w)));
info.feasibility=feas;
if feas>state.opts.tolerance, return; end
z=project_spd_candidate(w); g=state.rawH*z-q;
if any(~isfinite(g)), return; end
rawGap=max(0,z'*g-min(g)); gap=rawGap/scale; kkt=NaN;
if state.want_kkt
    rawG=state.rawH*w-q;
    if any(~isfinite(rawG)), return; end
    lambda=w'*rawG; active=w>state.weight_tolerance;
    stationarity=0;
    if any(active), stationarity=max(abs(rawG(active)-lambda))/scale; end
    kkt=max([gap,feas,max(0,lambda-min(rawG))/scale,stationarity,max(abs(w.*(rawG-lambda)))/scale]);
    ok=isfinite(kkt)&&kkt<=state.opts.tolerance;
else, ok=isfinite(gap)&&gap<=state.opts.tolerance; end
info.normalized_gap=gap; info.gap=rawGap; info.feasibility=feas; info.kkt=kkt;
info.requested_tolerance_satisfied=ok;
if ok, info.status='optimal'; end
end

function w=normalize_spd_candidate(w)
w=max(w,0); total=sum(w);
if ~isfinite(total)||total<=0, w=ones(numel(w),1)/numel(w); else, w=w/total; end
end

function z=project_spd_candidate(w)
u=sort(w,'descend'); threshold=(cumsum(u)-1)./(1:numel(w))';
at=find(u>threshold,1,'last');
if isempty(at), z=ones(numel(w),1)/numel(w); else, z=max(w-threshold(at),0); end
end

function state=dg7_fast_prepare(H,opts)
% Prepare the tangent-space factorization and an optional complement map.
if nargin<2, opts=struct; end
base=prepared_simplex_prepare(H,opts);
base.certificate_H=full(double(H));
face=base.face_cache{1}; face.kind=0; face.R=face.L';
face.normC=norm(face.C,inf); face.anchor_column=[];
face.bytes=face.bytes+8*numel(face.R);
hn=base.H; n=base.n;
defaults=struct('tolerance',1e-10,'certificate','kkt', ...
    'max_iterations',max(100,5*n*n),'warm_start',true,'fallback','auto', ...
    'fallback_max_iterations',max(1000,min(20000,20*n)));
names=fieldnames(opts);
for j=1:numel(names), defaults.(names{j})=opts.(names{j}); end
state=struct('schema','fast_simplex_dg7_v1','base',base,'n',n, ...
    'defaults',defaults,'full_face',face,'faces',{{}},'face_sizes',zeros(1,0),'cache_usage',face.bytes, ...
    'cache_capacity',base.cache_capacity,'cache_bytes',base.cache_bytes, ...
    'row_mean',sum(hn,2)/n,'diagonal',diag(hn), ...
    'uniform_quadratic',sum(hn,'all')/(2*n*n),'normH',base.lipschitz_bound, ...
    'last_w',[],'solves',0,'P',[],'affine_offset',[], ...
    'full_primal',face,'dual_available',false,'dual_skip_reason','singular_tangent', ...
    'dual_residual',NaN,'dual_rcond',0,'dual_min_scale',0);
% A second, exactly equivalent face representation is useful when the
% inactive set is smaller than the free tangent dimension. Only use it if
% the H-only inverse is numerically resolved on the original H scale.
if n==1, state.dual_skip_reason='single_variable'; return; end
if isempty(face.L), return; end
condition=rcond(face.C); state.dual_rcond=condition;
state.dual_min_scale=face.normC*condition;
if condition<=sqrt(eps), state.dual_skip_reason='ill_conditioned_tangent'; return; end
if state.dual_min_scale<=64*n*eps*max(realmin,state.normH)
    state.dual_skip_reason='unresolved_tangent_scale'; return;
end
v=face.v; Z=eye(n,n-1)-2*v*v(1:n-1)';
T=linsolve(face.L,Z',struct('LT',true)); P=T'*T; P=(P+P')/2;
HP=hn*P; projector=eye(n)-ones(n)/n;
residual=max(norm(HP-mean(HP,1)-projector,inf), ...
    norm(P*ones(n,1),inf)/max(1,norm(P,inf)));
state.dual_residual=residual;
if any(~isfinite(P),'all')||~isfinite(residual)||residual>64*n*eps
    state.dual_skip_reason='inverse_residual'; return;
end
state.P=P; state.affine_offset=ones(n,1)/n-P*state.row_mean;
state.dual_available=true; state.dual_skip_reason='';
state.cache_usage=state.cache_usage+8*(numel(P)+n);
% Empty inactive set: the full affine minimum is the same cached map.
state.full_face.kind=2; state.full_face.inactive=[];
state.full_face.cross=[];
end

function [w,info,state]=dg7_fast_solve(state,q,opts)
% Predict a support, then refine feasible weights with active-set steps.
% Pass any unused primary budget to the rank-aware solver if necessary.
if nargin<3, opts=struct; end
if ~isstruct(state)||~isfield(state,'schema')||~strcmp(state.schema,'fast_simplex_dg7_v1')
    error('AutoSimplex:State','Use dg7_fast_prepare to create the state.');
end
if ~isstruct(opts)||~isscalar(opts), error('AutoSimplex:Options','opts must be a scalar struct.'); end
names=fieldnames(state.defaults);
for j=1:numel(names)
    if ~isfield(opts,names{j}), opts.(names{j})=state.defaults.(names{j}); end
end
if ~(isscalar(opts.tolerance)&&isfinite(opts.tolerance)&&opts.tolerance>0) || ...
        ~budget_ok(opts.max_iterations)||~budget_ok(opts.fallback_max_iterations) || ...
        ~any(strcmp(opts.certificate,{'gap','kkt'})) || ...
        ~any(strcmp(opts.fallback,{'auto','none','projected_gradient'})) || ...
        ~(isscalar(opts.warm_start)&&(islogical(opts.warm_start)||isnumeric(opts.warm_start))&& ...
        isfinite(opts.warm_start)&&any(opts.warm_start==[0 1]))
    error('AutoSimplex:Options','Invalid accuracy, budget, certificate, fallback or warm-start option.');
end
n=state.n; qRaw=double(q(:));
if numel(qRaw)~=n||~isreal(qRaw)||any(~isfinite(qRaw))
    error('AutoSimplex:Input','q must be finite, real, and match H.');
end
H=state.base.H; hscale=state.base.h_scale;
scale=max([state.base.h_max;abs(qRaw)]); if scale==0, scale=1; end
ratio=scale/hscale; q=qRaw/hscale;
if ~isfinite(ratio)||any(~isfinite(q))
    error('AutoSimplex:Range','H and q have an unrepresentable relative scale.');
end
tol=opts.tolerance; suggested=max(tol,64*n*eps); weightTol=32*n*eps;
wantKkt=strcmp(opts.certificate,'kkt');
iterations=0; blockIterations=0; faceIterations=0; checks=0;
factorizations=0; cacheHits=0; rankFallbacks=0;
affine=[]; affineEvaluations=0; dualAttempts=0; dualAccepted=0; dualRejected=0;
dualCacheHits=0; primalFallbacks=0;
backstopUsed=false; backstopInfo=[]; backstopSeconds=0;
status='iteration_limit'; primaryStatus=status; phase='fast_block';
warmUsed=false; initialization='cold';
if isfield(opts,'initial_w')&&~isempty(opts.initial_w)
    initial=double(opts.initial_w(:));
    if numel(initial)~=n||~isreal(initial)||any(~isfinite(initial))
        error('AutoSimplex:InitialPoint','initial_w must be a finite real vector matching H.');
    end
    w=project_simplex(initial); warmUsed=true; initialization='explicit';
    g=tangent_gradient(H,q,w);
elseif opts.warm_start&&numel(state.last_w)==n&&all(isfinite(state.last_w))
    w=make_feasible(state.last_w); warmUsed=true; initialization='previous';
    g=tangent_gradient(H,q,w);
else
    [vertexCost,j]=min(.5*state.diagonal-q);
    % A rank-deficient full face can require successive null-space
    % boundary steps. Start from a sparse feasible vertex instead
    % of eliminating almost every coordinate of a dense uniform point.
    % This uses the H-only rank diagnosis, not a geometry label.
    if state.full_primal.rank_fallback || vertexCost<state.uniform_quadratic-mean(q)
        w=zeros(n,1); w(j)=1; g=H(:,j)-q; initialization='single_probe';
    else
        w=ones(n,1)/n; g=state.row_mean-q;
    end
end
[ok,gap]=certify_tangent(w,g,ratio,tol,weightTol,wantKkt); checks=checks+1;
if ok, status='optimal'; end
bestW=w; bestG=g; bestCost=.5*w'*(g-q);
if warmUsed, S=w>weightTol; else, S=true(n,1); end
% Leave at least one primary update for the checked backstop. The policy
% depends only on dimension and the caller's budget, never on a wall label.
if strcmp(opts.fallback,'none'), fastLimit=opts.max_iterations;
else, fastLimit=min(max(0,opts.max_iterations-1),max(20,4*n)); end
blockLimit=min(fastLimit,2+ceil(log2(max(2,n))));
% If the full tangent Cholesky failed, grow the support directly
% from the selected feasible point. Never predict from the full set.
if state.full_primal.rank_fallback, blockLimit=0; end
visited=false(n,0);
if ~ok
    for bi=1:blockLimit
        if any(all(visited==S,1)), break; end
        visited(:,end+1)=S; %#ok<AGROW>
        [face,state,hit]=get_tangent_face(state,find(S));
        cacheHits=cacheHits+hit; factorizations=factorizations+~hit;
        rankFallbacks=rankFallbacks+face.rank_fallback;
        hadAffine=~isempty(affine);
        [x,~,faceStatus,affine,candidateG,rejected]=solve_face(face,q,affine,state);
        if face.kind==2
            dualAttempts=dualAttempts+1; dualCacheHits=dualCacheHits+(hit&&~isempty(face.inactive));
            dualRejected=dualRejected+rejected; dualAccepted=dualAccepted+~rejected;
            primalFallbacks=primalFallbacks+rejected;
            affineEvaluations=affineEvaluations+(~hadAffine&&~isempty(affine));
        end
        iterations=iterations+1; blockIterations=blockIterations+1;
        if ~strcmp(faceStatus,'minimum')||any(~isfinite(x)), break; end
        negative=x < -weightTol;
        if any(negative)
            candidate=zeros(n,1); candidate(face.ids)=x;
            if isempty(candidateG), candidateG=tangent_gradient(H,q,candidate); end
            lambda=mean(candidateG(S));
            % Preserve the best feasible point found during block support
            % identification. Without it a failed block stage could restart
            % at dense uniform weights and remove hundreds of bounds singly.
            feasible=make_feasible(candidate); feasibleG=tangent_gradient(H,q,feasible);
            feasibleCost=.5*feasible'*(feasibleG-q);
            if feasibleCost<bestCost
                bestW=feasible; bestG=feasibleG; bestCost=feasibleCost;
            end
            remove=false(n,1); remove(face.ids(negative))=true;
            enter=~S & candidateG-lambda < -tol*ratio;
            next=(S & ~remove)|enter;
        else
            candidate=zeros(n,1); candidate(face.ids)=max(x,0);
            w=make_feasible(candidate);
            if ~isempty(candidateG)&&all(x>=0)
                % Exact linear identity before floating-point rounding.
                % Never reuse it after clipping a negative component, and
                % independently recompute the original gradient on return.
                g=(candidateG+q)/sum(candidate)-q;
            else, g=tangent_gradient(H,q,w); end
            value=.5*w'*(g-q);
            if value<bestCost, bestW=w; bestG=g; bestCost=value; end
            [ok,gap]=certify_tangent(w,g,ratio,tol,weightTol,wantKkt); checks=checks+1;
            if ok, status='optimal'; break; end
            lambda=w'*g; next=S|(~S & g-lambda < -tol*ratio);
        end
        if ~any(next)||isequal(next,S), break; end
        S=next;
    end
end
if ~strcmp(status,'optimal')
    phase='fast_feasible_active_set'; w=bestW; g=bestG;
    S=w>weightTol; visited=false(n,0);
    if ~any(S), [~,j]=max(w); S(j)=true; end
    while iterations<fastLimit
        if any(all(visited==S,1)), status='support_cycle'; break; end
        if size(visited,2)>=min(256,max(16,2*n)), visited(:,1)=[]; end
        visited(:,end+1)=S; %#ok<AGROW>
        [face,state,hit]=get_tangent_face(state,find(S));
        cacheHits=cacheHits+hit; factorizations=factorizations+~hit;
        rankFallbacks=rankFallbacks+face.rank_fallback;
        hadAffine=~isempty(affine);
        [x,direction,faceStatus,affine,~,rejected]=solve_face(face,q,affine,state);
        if face.kind==2
            dualAttempts=dualAttempts+1; dualCacheHits=dualCacheHits+(hit&&~isempty(face.inactive));
            dualRejected=dualRejected+rejected; dualAccepted=dualAccepted+~rejected;
            primalFallbacks=primalFallbacks+rejected;
            affineEvaluations=affineEvaluations+(~hadAffine&&~isempty(affine));
        end
        iterations=iterations+1; faceIterations=faceIterations+1;
        if strcmp(faceStatus,'minimum')
            if any(~isfinite(x)), status='numerical_stagnation'; break; end
            candidate=zeros(n,1); candidate(face.ids)=x;
            p=candidate-w; step=1;
        elseif strcmp(faceStatus,'null_descent')
            p=zeros(n,1); p(face.ids)=direction; step=Inf;
        else
            status='numerical_stagnation'; break;
        end
        decreasing=find(S & p < -weightTol); hitIndex=[];
        if ~isempty(decreasing)
            [boundary,at]=min(-w(decreasing)./p(decreasing));
            if boundary<step, step=max(0,boundary); hitIndex=decreasing(at); end
        end
        if ~isfinite(step), status='numerical_stagnation'; break; end
        trial=make_feasible(w+step*p); trialG=tangent_gradient(H,q,trial);
        if any(~isfinite(trial))||any(~isfinite(trialG)), status='numerical_stagnation'; break; end
        oldCost=.5*w'*(g-q); newCost=.5*trial'*(trialG-q);
        rounding=256*eps*max([1,abs(oldCost),state.normH,norm(q,inf)]);
        if newCost>oldCost+rounding, status='numerical_stagnation'; break; end
        w=trial; g=trialG;
        if ~isempty(hitIndex)
            w(hitIndex)=0; w=make_feasible(w); g=tangent_gradient(H,q,w);
        end
        [ok,gap]=certify_tangent(w,g,ratio,tol,weightTol,wantKkt); checks=checks+1;
        if ok, status='optimal'; break; end
        S=w>weightTol;
        if ~isempty(hitIndex)||step<1||strcmp(faceStatus,'null_descent'), continue; end
        inactive=find(~S);
        if isempty(inactive), status='numerical_stagnation'; break; end
        [~,at]=min(g(inactive)); S(inactive(at))=true;
    end
end
primaryStatus=status; fastIterations=iterations;
if ~strcmp(status,'optimal')&&~strcmp(opts.fallback,'none')
    backstopUsed=true; clock=tic;
    remaining=opts.max_iterations-iterations;
    assert(remaining>=1,'AutoSimplex:Budget','No reserved primary budget remains.');
    backstopOpts=opts; backstopOpts.max_iterations=remaining;
    backstopOpts.initial_w=w; backstopOpts.warm_start=true;
    [w,backstopInfo]=dg7_prepared_solve(state.base,qRaw,backstopOpts);
    backstopSeconds=toc(clock); status=backstopInfo.status;
    iterations=iterations+backstopInfo.iterations;
    checks=checks+backstopInfo.certificate_checks;
    phase=['fast_backstop_' backstopInfo.phase];
    g=tangent_gradient(H,q,w);
end
% Independently recompute the original gradient, including after algebraic
% reuse for a normalized dual candidate. Only this strict requested gate
% determines successful return; no stale/approximate gradient is trusted.
g=tangent_gradient(H,q,w);
[actualOk,gap,kkt,feas]=certify_tangent(w,g,ratio,tol,weightTol,wantKkt); checks=checks+1;
if actualOk, status='optimal';
elseif (strcmp(opts.certificate,'gap')&&max(gap,feas)<=suggested)|| ...
        (wantKkt&&kkt<=suggested)
    status='accuracy_limited';
elseif strcmp(status,'optimal'), status='final_certificate_failed'; end
state.last_w=w; state.solves=state.solves+1;
backupIts=0; pgIts=0; fallbackName='none';
if backstopUsed
    backupIts=backstopInfo.fallback_iterations;
    pgIts=backstopInfo.projected_gradient_iterations;
    fallbackName=backstopInfo.fallback;
end
info=struct('status',status,'iterations',iterations,'kkt',kkt,'gap',scale*gap, ...
    'normalized_gap',gap,'feasibility',feas,'objective',hscale*.5*w'*(g-q), ...
    'objective_scale',scale,'effective_tolerance',tol,'requested_tolerance',tol, ...
    'requested_tolerance_satisfied',actualOk,'roundoff_recommendation',64*n*eps, ...
    'certificate',opts.certificate,'certificate_checks',checks,'phase',phase, ...
    'positive_weights',nnz(w>weightTol),'warm_start_used',warmUsed, ...
    'initialization',initialization,'primary_status',primaryStatus, ...
    'block_iterations',blockIterations,'face_iterations',faceIterations, ...
    'rank_fallbacks',rankFallbacks,'frank_wolfe_steps',0, ...
    'cache_hits',cacheHits,'factorizations',factorizations, ...
    'dual_available',state.dual_available,'dual_attempts',dualAttempts, ...
    'dual_accepted',dualAccepted,'dual_rejected',dualRejected, ...
    'dual_factor_cache_hits',dualCacheHits,'primal_fallbacks',primalFallbacks, ...
    'affine_evaluations',affineEvaluations, ...
    'cache_faces',1+numel(state.faces),'cache_usage',state.cache_usage, ...
    'fast_iterations',fastIterations,'fast_backstop_used',backstopUsed, ...
    'fallback_used',backupIts>0,'fallback',fallbackName,'fallback_seconds',backstopSeconds, ...
    'fallback_iterations',backupIts,'projected_gradient_iterations',pgIts, ...
    'total_iterations',iterations+backupIts, ...
    'primary_iteration_budget',opts.max_iterations,'fallback_iteration_budget',opts.fallback_max_iterations);
end

function [face,state,hit]=get_tangent_face(state,ids)
if numel(ids)==state.n, face=state.full_face; hit=true; return; end
hit=false; matching=find(state.face_sizes==numel(ids));
for match=numel(matching):-1:1
    ci=matching(match);
    if isequal(state.faces{ci}.ids,ids)
        face=state.faces{ci}; hit=true;
        if ci<numel(state.faces)
            state.faces(ci)=[]; state.faces{end+1}=face;
            state.face_sizes(ci)=[]; state.face_sizes(end+1)=numel(ids);
        end
        return;
    end
end
if state.dual_available&&state.n-numel(ids)<numel(ids)-1
    inactive=true(state.n,1); inactive(ids)=false; inactive=find(inactive);
    B=state.P(inactive,inactive); [R,flag]=chol(B);
    if flag==0
        face=struct('ids',ids,'kind',2,'inactive',inactive, ...
            'cross',state.P(ids,inactive),'C',B,'R',R,'L',R', ...
            'normC',norm(B,inf),'rank_fallback',false,'state','minimum','bytes',0);
        face.bytes=8*(numel(ids)+numel(inactive)+numel(face.cross)+3*numel(B));
    else
        face=fast_simplex_factor(state.base.H,ids);
    end
else
    face=fast_simplex_factor(state.base.H,ids);
end
if state.cache_capacity<=1||face.bytes>state.cache_bytes, return; end
while ~isempty(state.faces)&& (numel(state.faces)>=state.cache_capacity-1|| ...
        state.cache_usage+face.bytes>state.cache_bytes)
    state.cache_usage=state.cache_usage-state.faces{1}.bytes; state.faces(1)=[];
    state.face_sizes(1)=[];
end
if state.cache_usage+face.bytes<=state.cache_bytes
    state.faces{end+1}=face; state.cache_usage=state.cache_usage+face.bytes;
    state.face_sizes(end+1)=numel(ids);
end
end

function [x,direction,status,affine,candidateG,rejected]=solve_face(face,q,affine,state)
candidateG=[]; rejected=false;
if face.kind~=2
    [x,direction,status]=face_solution(face,q); return;
end
if isempty(affine), affine=state.affine_offset+state.P*q; end
direction=[]; status='minimum'; n=state.n; I=face.inactive;
if isempty(I)
    x=affine; residual=0; bound=0;
else
    rhs=affine(I);
    alpha=linsolve(face.L,rhs,struct('LT',true));
    alpha=linsolve(face.R,alpha,struct('UT',true));
    % This is the unforced inactive-coordinate residual; check it BEFORE
    % representing inactive weights as exact zeros in the output vector.
    residual=norm(rhs-face.C*alpha,inf);
    bound=256*numel(I)*eps*max(realmin,face.normC*norm(alpha,inf)+norm(rhs,inf));
    x=affine(face.ids)-face.cross*alpha;
end
if all(isfinite(x))&&isfinite(residual)&&residual<=bound
    candidate=zeros(n,1); candidate(face.ids)=x;
    candidateG=tangent_gradient(state.base.H,q,candidate);
    gradientScale=max([1,state.normH*norm(candidate,inf),norm(q,inf)]);
    planeBound=512*n*eps*max(1,norm(candidate,1));
    gradientBound=512*n*eps*gradientScale;
    freeGradient=candidateG(face.ids);
    if all(isfinite(candidateG))&&abs(sum(x)-1)<=planeBound&& ...
            max(freeGradient)-min(freeGradient)<=gradientBound
        return;
    end
end
% Failure of this numerical representation does not alter the QP: solve
% the SAME face again with the original primal representation.
rejected=true; candidateG=[];
if numel(face.ids)==n, primal=state.full_primal;
else, primal=fast_simplex_factor(state.base.H,face.ids); end
[x,direction,status]=face_solution(primal,q);
end

function [x,direction,status]=face_solution(face,q)
k=numel(face.ids); x=[]; direction=[]; status=face.state;
if k==1, x=1; return; end
if strcmp(status,'nonconvex'), return; end
b=q(face.ids);
if face.kind==1
    d=b(1:end-1)-b(end)-face.anchor_column;
else
    v=face.v; d=b-face.center_product; d=d-2*v*(v'*d); d=d(1:end-1);
end
if ~isempty(face.L)
    y=linsolve(face.L,d,struct('LT',true)); y=linsolve(face.R,y,struct('UT',true));
    bound=256*k*eps*max(realmin,face.normC*norm(y,inf)+norm(d,inf));
    if any(~isfinite(y))||norm(face.C*y-d,inf)>bound, status='numerical_failure'; return; end
else
    c=face.V'*d; positive=face.positive;
    nullPart=face.V(:,~positive)*c(~positive);
    rhsTol=128*k*eps*max([norm(b,inf),face.normF,realmin]);
    if norm(nullPart)>rhsTol
        p=[nullPart;0]; direction=p-2*face.v*(face.v'*p); status='null_descent'; return;
    end
    y=face.V(:,positive)*(c(positive)./face.D(positive));
end
if face.kind==1, x=[y;1-sum(y)];
else, z=[y;0]; x=1/k+z-2*face.v*(face.v'*z); end
end

function g=tangent_gradient(H,q,w)
% Avoid allocating/copying H(:,support) on every gradient evaluation.
g=H*w-q;
end

function [ok,gap,kkt,feas]=certify_tangent(w,g,ratio,tol,weightTol,wantKkt)
if any(~isfinite(w))||any(~isfinite(g))
    ok=false; gap=Inf; kkt=Inf; feas=Inf; return;
end
lambda=w'*g; gap=max(0,(lambda-min(g))/ratio);
feas=max(abs(sum(w)-1),max(0,-min(w)));
kkt=NaN;
if wantKkt||nargout>=3
    active=w>weightTol; stationarity=0;
    if any(active), stationarity=max(abs(g(active)-lambda))/ratio; end
    kkt=max([gap,feas,stationarity,max(abs(w.*(g-lambda)))/ratio]);
end
if wantKkt, ok=kkt<=tol; else, ok=max(gap,feas)<=tol; end
end

function w=make_feasible(w)
w=max(w,0); total=sum(w);
if total==0, w(:)=1/numel(w); else, w=w/total; end
end

function w=project_simplex(v)
u=sort(v,'descend'); shifted=cumsum(u)-1;
rho=find(u-shifted./(1:numel(v))'>0,1,'last');
if isempty(rho), [~,j]=max(v); w=zeros(size(v)); w(j)=1;
else, w=max(v-shifted(rho)/rho,0); w=make_feasible(w); end
end

function yes=budget_ok(value)
yes=isscalar(value)&&isfinite(value)&&value>=1&&value==floor(value);
end

function state = prepared_simplex_prepare(H,opts)
% Factor the full tangent-space problem and initialize the face cache.
if nargin<2, opts=struct; end
if ~isstruct(opts) || ~isscalar(opts), error('AutoSimplex:Options','opts must be a scalar struct.'); end
n=size(H,1);
if n<1 || ~isequal(size(H),[n n]) || ~isreal(H) || any(~isfinite(H),'all')
    error('AutoSimplex:Input','H must be a finite real square matrix.');
end
H=full(double(H)); hmax=max(abs(H),[],'all'); hscale=hmax;
if hscale==0, hscale=1; end
H=H/hscale;
if norm(H-H',inf)>128*n*eps*max(1,norm(H,inf))
    error('AutoSimplex:Symmetry','H must be symmetric.');
end
H=(H+H')/2;
if ~isfield(opts,'cache_capacity'), opts.cache_capacity=32; end
if ~isfield(opts,'cache_bytes'), opts.cache_bytes=64*1024^2; end
if ~(isscalar(opts.cache_capacity)&&isfinite(opts.cache_capacity)&& ...
        opts.cache_capacity>=1&&opts.cache_capacity==floor(opts.cache_capacity)) || ...
        ~(isscalar(opts.cache_bytes)&&isfinite(opts.cache_bytes)&&opts.cache_bytes>0)
    error('AutoSimplex:Options','Use a positive integer cache_capacity and positive cache_bytes.');
end
face=prepared_simplex_factor(H,(1:n)');
if strcmp(face.state,'nonconvex')
    error('AutoSimplex:Convexity','H has significant negative curvature on the sum-zero tangent space.');
end
state=struct('schema','prepared_simplex_v1','n',n,'H',H, ...
    'h_scale',hscale,'h_max',hmax,'defaults',opts,'face_cache',{{face}}, ...
    'cache_capacity',opts.cache_capacity,'cache_bytes',opts.cache_bytes, ...
    'cache_usage',face.bytes,'last_w',[],'solves',0, ...
    'lipschitz_bound',norm(H,inf));
end

function face=fast_simplex_factor(H,ids)
%FAST_SIMPLEX_FACTOR Exact affine-face Hessian with a fixed last-index anchor.
% An anchored basis avoids dense Householder outer products on small faces.
% A singular/nonpositive factor falls back to the orthonormal rank-revealing
% representation. Neither branch adds a ridge or changes the original H.
ids=ids(:); k=numel(ids);
if k<=1
    face=prepared_simplex_factor(H,ids); face.kind=0;
    face.R=[]; face.normC=0; face.anchor_column=[]; return;
end
a=ids(end); I=ids(1:end-1); column=H(I,a); diagonal=H(a,a);
C=H(I,I)-column-column'+diagonal; C=(C+C')/2;
[R,flag]=chol(C);
if flag==0
    face=struct('ids',ids,'kind',1,'C',C,'R',R,'L',R', ...
        'normC',norm(C,inf),'anchor_column',column-diagonal, ...
        'rank_fallback',false,'state','minimum','bytes',0);
    face.bytes=8*(numel(ids)+3*numel(C)+numel(column));
else
    face=prepared_simplex_factor(H,ids); face.kind=0; face.R=face.L';
    face.normC=norm(face.C,inf); face.anchor_column=[];
    face.bytes=face.bytes+8*numel(face.R);
end
end

function face = prepared_simplex_factor(H,ids)
%PREPARED_SIMPLEX_FACTOR H-only factorization on a simplex face.
% No regularization: the outer solver certifies the unchanged H and q.
ids=ids(:); k=numel(ids);
face=struct('ids',ids,'v',[],'center_product',[],'C',[],'L',[], ...
    'V',[],'D',[],'positive',[],'cutoff',0,'normF',0,'rank_fallback',false, ...
    'state','minimum','bytes',8*k);
if k==1, return; end
F=H(ids,ids); face.normF=norm(F,inf);
v=-ones(k,1)/sqrt(k); v(end)=v(end)+1; v=v/norm(v);
Fv=F*v;
C=F-2*v*Fv'-2*Fv*v'+4*(v'*Fv)*(v*v');
C=C(1:k-1,1:k-1); C=(C+C')/2;
face.v=v; face.center_product=sum(F,2)/k; face.C=C;
[L,flag]=chol(C,'lower');
if flag==0
    face.L=L;
else
    face.rank_fallback=true;
    [V,D]=eig(C,'vector');
    cutoff=64*k*eps*max([realmin,face.normF,max(abs(D))]);
    face.V=V; face.D=D; face.positive=D>cutoff; face.cutoff=cutoff;
    if any(D < -cutoff), face.state='nonconvex'; end
end
face.bytes=8*(numel(face.ids)+numel(face.v)+numel(face.center_product)+ ...
    numel(face.C)+numel(face.L)+numel(face.V)+numel(face.D)+numel(face.positive));
end

function [w,info,state] = dg7_prepared_solve(state,q,opts)
% Continue with feasible updates. The last refinement uses projected gradient only.
if nargin<3, opts=struct; end
if ~isstruct(state) || ~isfield(state,'schema') || ~strcmp(state.schema,'prepared_simplex_v1')
    error('AutoSimplex:State','Use the state returned by prepared_simplex_prepare.');
end
if ~isstruct(opts)||~isscalar(opts), error('AutoSimplex:Options','opts must be a scalar struct.'); end
names=fieldnames(state.defaults);
for j=1:numel(names)
    if ~isfield(opts,names{j}), opts.(names{j})=state.defaults.(names{j}); end
end
n=state.n; q=double(q(:));
if numel(q)~=n || ~isreal(q) || any(~isfinite(q))
    error('AutoSimplex:Input','q must be a finite real vector matching H.');
end
if ~isfield(opts,'tolerance'), opts.tolerance=1e-10; end
if ~isfield(opts,'max_iterations'), opts.max_iterations=max(100,5*n*n); end
if ~isfield(opts,'certificate'), opts.certificate='kkt'; end
if ~isfield(opts,'warm_start'), opts.warm_start=true; end
if ~isfield(opts,'fallback'), opts.fallback='auto'; end
if ~isfield(opts,'fallback_max_iterations'), opts.fallback_max_iterations=max(1000,min(20000,20*n)); end
if ~(isscalar(opts.tolerance)&&isfinite(opts.tolerance)&&opts.tolerance>0) || ...
        ~valid_budget(opts.max_iterations) || ~valid_budget(opts.fallback_max_iterations) || ...
        ~any(strcmp(opts.certificate,{'gap','kkt'})) || ...
        ~any(strcmp(opts.fallback,{'auto','projected_gradient','none'})) || ...
        ~(isscalar(opts.warm_start)&&(islogical(opts.warm_start)||isnumeric(opts.warm_start))&& ...
        isfinite(opts.warm_start)&&any(opts.warm_start==[0 1]))
    error('AutoSimplex:Options','Invalid accuracy, certificate, budget, warm_start or fallback option.');
end
H=state.H; qRaw=q; scale=max([state.h_max;abs(q);realmin]);
ratio=scale/state.h_scale; q=q/state.h_scale;
if any(~isfinite(q)) || ~isfinite(ratio)
    error('AutoSimplex:Range','The relative H/q scale exceeds representable floating-point range.');
end
% Fixed H scale enables reuse; target-dependent common scale is for checks.
Hcheck=H/ratio; qcheck=qRaw/scale;
% Requested accuracy is never relaxed by a machine-precision heuristic.
tol=opts.tolerance; roundoffRecommendation=64*n*eps;
weightTol=32*eps*max(1,n);
assert(isfield(state,'certificate_H'),'AP7:State','Use dg7_prepare.');
certificateH=state.certificate_H;
bestCertifiedW=[]; bestCertificate=Inf;
iterations=0; blockIterations=0; faceIterations=0; rankFallbacks=0; fwSteps=0;
factorizations=0; cacheHits=0; certificateChecks=0; fallbackIterations=0;
projectedGradientIterations=0; fallbackSeconds=0;
fallbackUsed=false; fallbackName='none';
primaryStatus='iteration_limit'; status='iteration_limit'; phase='block';
warmUsed=false; initialization='cold'; w=ones(n,1)/n;
if isfield(opts,'initial_w') && ~isempty(opts.initial_w)
    initial=opts.initial_w(:);
    if numel(initial)~=n || ~isreal(initial) || any(~isfinite(initial))
        error('AutoSimplex:InitialPoint','initial_w must be a finite real vector matching H.');
    end
    w=project_simplex(double(initial)); warmUsed=true; initialization='explicit';
elseif opts.warm_start && numel(state.last_w)==n && all(isfinite(state.last_w))
    w=make_feasible(state.last_w); warmUsed=true; initialization='previous';
else
    vertexCost=0.5*diag(H)-q; [~,j]=min(vertexCost);
    if state.face_cache{1}.rank_fallback || vertexCost(j)<objective(H,q,w)
        w=zeros(n,1); w(j)=1; initialization='single_probe';
    end
end
best=w; bestCost=objective(H,q,w);
[res,gap,g,lambda]=check(w);
if accepted(res,gap,w), status='optimal'; primaryStatus=status; finish(); return; end
if warmUsed, S=w>weightTol; else, S=true(n,1); end
visited=false(n,0); visitLimit=min(256,max(16,2*n));
blockLimit=min(opts.max_iterations,2+ceil(log2(max(2,n))));
if state.face_cache{1}.rank_fallback, blockLimit=0; end
for block=1:blockLimit
    if any(all(visited==S,1)), break; end
    remember(S);
    [candidate,direction,faceState]=face_minimum(S); %#ok<ASGLU>
    iterations=iterations+1; blockIterations=blockIterations+1;
    if strcmp(faceState,'nonconvex'), error('AutoSimplex:Convexity','A face has significant negative curvature.'); end
    if ~strcmp(faceState,'minimum') || any(~isfinite(candidate)), break; end
    feasible=make_feasible(candidate); value=objective(H,q,feasible);
    if value<bestCost, best=feasible; bestCost=value; end
    negative=S & candidate < -weightTol;
    if ~any(negative)
        w=feasible; [res,gap,g,lambda]=check(w);
        if accepted(res,gap,w), status='optimal'; primaryStatus=status; finish(); return; end
    else
        g=Hcheck*candidate-qcheck; lambda=mean(g(S));
    end
    enter=~S & (g-lambda < -tol);
    next=(S & ~negative) | enter;
    if ~any(next) || isequal(next,S), break; end
    S=next;
end
phase='feasible_active_set'; w=best; S=w>weightTol;
if ~any(S), [~,j]=max(w); S(j)=true; end
visited=false(n,0);
while iterations<opts.max_iterations
    [res,gap,g,lambda]=check(w);
    if accepted(res,gap,w), status='optimal'; break; end
    repeated=any(all(visited==S,1));
    if repeated
        [w,moved]=frank_wolfe_step(Hcheck,qcheck,w,g,gap);
        fwSteps=fwSteps+1; iterations=iterations+1;
        if ~moved, status='numerical_stagnation'; break; end
        S=w>weightTol; visited=false(n,0);
        if iterations>=opts.max_iterations, break; end
        [res,gap,g,lambda]=check(w);
        if accepted(res,gap,w), status='optimal'; break; end
    end
    remember(S);
    [candidate,direction,faceState]=face_minimum(S);
    iterations=iterations+1; faceIterations=faceIterations+1;
    if strcmp(faceState,'nonconvex'), error('AutoSimplex:Convexity','A face has significant negative curvature.'); end
    if strcmp(faceState,'null_descent'), p=direction; step=Inf;
    elseif strcmp(faceState,'minimum'), p=candidate-w; step=1;
    else, status='numerical_stagnation'; break; end
    decreasing=find(S & p < -weightTol); hit=[];
    if ~isempty(decreasing)
        [boundary,at]=min(-w(decreasing)./p(decreasing));
        if boundary<step, step=max(0,boundary); hit=decreasing(at); end
    end
    if ~isfinite(step), status='numerical_stagnation'; break; end
    oldCost=objective(Hcheck,qcheck,w); trial=make_feasible(w+step*p);
    newCost=objective(Hcheck,qcheck,trial);
    roundoff=256*eps*max([1,abs(oldCost),norm(Hcheck,inf),norm(qcheck,inf)]);
    if newCost>oldCost+roundoff
        [trial,moved]=frank_wolfe_step(Hcheck,qcheck,w,g,gap); fwSteps=fwSteps+1;
        if ~moved, status='numerical_stagnation'; break; end
        w=trial; S=w>weightTol; visited=false(n,0); continue;
    end
    w=trial;
    if ~isempty(hit) || strcmp(faceState,'null_descent') || step<1
        if ~isempty(hit), w(hit)=0; end
        S=S & w>weightTol; w=make_feasible(w);
        if ~any(S), [~,j]=max(w); S(j)=true; end
        continue;
    end
    S=w>weightTol; [res,gap,g,lambda]=check(w);
    if accepted(res,gap,w), status='optimal'; break; end
    inactive=find(~S);
    if isempty(inactive)
        [w,moved]=frank_wolfe_step(Hcheck,qcheck,w,g,gap); fwSteps=fwSteps+1;
        if ~moved, status='numerical_stagnation'; break; end
        S=w>weightTol; visited=false(n,0);
    else
        [~,at]=min(g(inactive)); S(inactive(at))=true;
    end
end
w=make_feasible(w); [res,gap]=check(w);
if accepted(res,gap,w), status='optimal'; end
primaryStatus=status;
if ~strcmp(status,'optimal') && ~strcmp(opts.fallback,'none'), run_fallback(); end
finish();

    function [kkt,dualGap,gradient,multiplier]=check(point)
        certificateChecks=certificateChecks+1;
        [~,dualGap,kkt,rawFeas,gradient,multiplier]=dg7_certificate( ...
            certificateH,qRaw,point,tol,strcmp(opts.certificate,'kkt'),weightTol,scale);
        if strcmp(opts.certificate,'kkt'), metric=kkt; else, metric=dualGap; end
        if isfinite(metric)&&rawFeas<=tol&&metric<bestCertificate
            bestCertifiedW=point; bestCertificate=metric;
        end
    end
    function yes=accepted(kkt,dualGap,point)
        if strcmp(opts.certificate,'kkt'), yes=isfinite(kkt)&&kkt<=tol;
        else, yes=isfinite(dualGap)&&dualGap<=tol && feasibility(point)<=tol; end
        yes=yes&&all(isfinite(point));
    end
    function remember(support)
        if size(visited,2)>=visitLimit, visited(:,1)=[]; end
        visited(:,end+1)=support;
    end
    function [candidate,direction,faceState]=face_minimum(support)
        ids=find(support); k=numel(ids); found=0;
        for ci=1:numel(state.face_cache)
            if isequal(state.face_cache{ci}.ids,ids), found=ci; break; end
        end
        if found
            face=state.face_cache{found}; cacheHits=cacheHits+1;
            if found>1, state.face_cache(found)=[]; state.face_cache{end+1}=face; end
        else
            face=prepared_simplex_factor(H,ids); factorizations=factorizations+1;
            if face.bytes<=state.cache_bytes && state.cache_capacity>1
                while numel(state.face_cache)>=state.cache_capacity || ...
                        (state.cache_usage+face.bytes>state.cache_bytes && numel(state.face_cache)>1)
                    state.cache_usage=state.cache_usage-state.face_cache{2}.bytes;
                    state.face_cache(2)=[];
                end
                if state.cache_usage+face.bytes<=state.cache_bytes
                    state.face_cache{end+1}=face; state.cache_usage=state.cache_usage+face.bytes;
                end
            end
        end
        candidate=zeros(n,1); direction=candidate; faceState=face.state;
        rankFallbacks=rankFallbacks+face.rank_fallback;
        if k==1, candidate(ids)=1; return; end
        if strcmp(faceState,'nonconvex'), return; end
        b=q(ids); d=b-face.center_product; v=face.v;
        d=d-2*v*(v'*d); d=d(1:k-1);
        if ~isempty(face.L)
            y=face.L'\(face.L\d);
            residual=norm(face.C*y-d,inf);
            bound=256*k*eps*max(realmin,norm(face.C,inf)*norm(y,inf)+norm(d,inf));
            if residual>bound || any(~isfinite(y)), faceState='numerical_failure'; return; end
        else
            coefficients=face.V'*d; positive=face.positive;
            nullPart=face.V(:,~positive)*coefficients(~positive);
            rhsTolerance=128*k*eps*max([norm(b,inf),face.normF,realmin]);
            if norm(nullPart)>rhsTolerance
                p=[nullPart;0]; p=p-2*v*(v'*p);
                direction(ids)=p; faceState='null_descent'; return;
            end
            y=face.V(:,positive)*(coefficients(positive)./face.D(positive));
        end
        z=[y;0]; z=z-2*v*(v'*z); candidate(ids)=1/k+z;
    end
    function run_fallback()
        fallbackClock=tic;
        fallbackUsed=true; fallbackName='projected_gradient';
        phase='fallback_projected_gradient';
        projected_gradient_fallback();
        [rr,gg]=check(w);
        if accepted(rr,gg,w), status='optimal'; else, status='fallback_uncertified'; end
        fallbackSeconds=toc(fallbackClock);
    end
    function consider(trial)
        [trialRes,trialGap]=check(trial); [oldRes,oldGap]=check(w);
        trialGood=accepted(trialRes,trialGap,trial);
        if trialGood || (strcmp(opts.certificate,'gap') && trialGap<oldGap) || ...
                (strcmp(opts.certificate,'kkt') && trialRes<oldRes)
            w=trial;
        end
        if trialGood, status='optimal'; end
    end
    function projected_gradient_fallback()
        % H-derived Lipschitz bound, monotone acceleration and restart.
        % A numerical certificate, not iterate change, determines success.
        L=state.lipschitz_bound/ratio;
        if L==0
            [~,ii]=max(qcheck); trial=zeros(n,1); trial(ii)=1; consider(trial); return;
        end
        y=w; t=1; cost=objective(Hcheck,qcheck,w);
        remaining=max(0,opts.fallback_max_iterations-fallbackIterations);
        for fi=1:remaining
            trial=project_simplex(y-(Hcheck*y-qcheck)/L);
            nextCost=objective(Hcheck,qcheck,trial);
            if nextCost>cost+64*eps*max(1,abs(cost))
                y=w; t=1; trial=project_simplex(w-(Hcheck*w-qcheck)/L);
                nextCost=objective(Hcheck,qcheck,trial);
            end
            fallbackIterations=fallbackIterations+1;
            projectedGradientIterations=projectedGradientIterations+1;
            [rr,gg]=check(trial);
            if accepted(rr,gg,trial), w=trial; status='optimal'; return; end
            nextT=(1+sqrt(1+4*t*t))/2;
            nextY=trial+(t-1)/nextT*(trial-w);
            if (y-trial)'*(trial-w)>0, nextT=1; nextY=trial; end
            w=trial; cost=nextCost; y=nextY; t=nextT;
        end
    end
    function finish()
        w=make_feasible(w); [finalKkt,finalGap]=check(w);
        if strcmp(opts.certificate,'kkt'), metric=finalKkt; else, metric=finalGap; end
        if ~isempty(bestCertifiedW)&&bestCertificate<metric
            w=bestCertifiedW; [finalKkt,finalGap]=check(w);
        end
        if accepted(finalKkt,finalGap,w), status='optimal';
        elseif strcmp(status,'optimal'), status='final_certificate_failed'; end
        state.last_w=w; state.solves=state.solves+1;
        info=struct('status',status,'iterations',iterations,'kkt',finalKkt, ...
            'objective',scale*objective(Hcheck,qcheck,w),'gap',scale*finalGap, ...
            'objective_scale',scale,'effective_tolerance',tol,'phase',phase, ...
            'block_iterations',blockIterations,'face_iterations',faceIterations, ...
            'rank_fallbacks',rankFallbacks,'frank_wolfe_steps',fwSteps, ...
            'positive_weights',nnz(w>weightTol),'normalized_gap',finalGap, ...
            'feasibility',feasibility(w),'certificate',opts.certificate, ...
            'certificate_checks',certificateChecks,'factorizations',factorizations, ...
            'cache_hits',cacheHits,'cache_faces',numel(state.face_cache), ...
            'cache_usage',state.cache_usage,'warm_start_used',warmUsed, ...
            'initialization',initialization,'primary_status',primaryStatus, ...
            'fallback_used',fallbackUsed,'fallback',fallbackName, ...
            'fallback_iterations',fallbackIterations,'fallback_seconds',fallbackSeconds, ...
            'projected_gradient_iterations',projectedGradientIterations, ...
            'roundoff_recommendation',roundoffRecommendation, ...
            'total_iterations',iterations+fallbackIterations, ...
            'primary_iteration_budget',opts.max_iterations,'fallback_iteration_budget',opts.fallback_max_iterations);
    end
end

function yes=valid_budget(value)
yes=isscalar(value)&&isfinite(value)&&value>=1&&value==floor(value);
end

function result=feasibility(w)
result=max(abs(sum(w)-1),max(0,-min(w)));
end

function value=objective(H,q,w)
value=0.5*w'*(H*w)-q'*w;
end

function [next,moved]=frank_wolfe_step(H,q,w,g,gap)
[~,j]=min(g); p=-w; p(j)=p(j)+1; curvature=p'*(H*p);
if curvature>0, step=min(1,gap/curvature); else, step=1; end
next=make_feasible(w+step*p);
moved=step>0 && norm(next-w,inf)>8*eps && ...
    objective(H,q,next)<=objective(H,q,w)+64*eps*max(1,norm(q,inf));
end

function [ok,gap,kkt,feas,gradient,multiplier]=dg7_certificate(H,q,w,tolerance,wantKkt,weightTol,scale)
% Original-coefficient certificate. Projection never replaces returned w.
if nargin<7, scale=max([max(abs(H),[],'all'),max(abs(q)),realmin]); end
ok=false; gap=Inf; kkt=Inf; feas=Inf; gradient=nan(size(w)); multiplier=NaN;
if any(~isfinite(w)), return; end
feas=max(abs(sum(w)-1),max(0,-min(w)));
rawGradient=H*w-q;
if any(~isfinite(rawGradient)), return; end
gradient=rawGradient/scale; multiplier=w'*gradient;
u=sort(w,'descend'); threshold=(cumsum(u)-1)./(1:numel(w))';
at=find(u>threshold,1,'last');
if isempty(at), return; end
z=max(w-threshold(at),0);
if isequal(z,w), gz=rawGradient; else, gz=H*z-q; end
if any(~isfinite(gz)), return; end
gap=max(0,z'*gz-min(gz))/scale;
active=w>weightTol; stationarity=0;
if any(active), stationarity=max(abs(gradient(active)-multiplier)); end
kkt=max([gap,feas,max(0,multiplier-min(gradient)),stationarity, ...
    max(abs(w.*(gradient-multiplier)))]);
if wantKkt, ok=isfinite(kkt)&&kkt<=tolerance;
else, ok=isfinite(gap)&&max(gap,feas)<=tolerance; end
end

function [c, diagnostic] = checked_metrics(H, q, w, tolerance)
% Handle an undefined diagnostic projection only for an already infeasible output.
diagnostic = struct('guard_applied', false, 'failure_reason', '', ...
    'error_identifier', '', 'error_message', '');
try
    c = final_metrics(H, q, w, tolerance, [], true);
    return;
catch err
    projectionException = any(endsWith({err.stack.name}, 'project_for_metrics'));
    finiteRealColumn = isnumeric(w) && isreal(w) && ismatrix(w) && ...
        size(w, 2) == 1 && ~isempty(w) && all(isfinite(w));
    if ~projectionException || ~finiteRealColumn
        rethrow(err);
    end
    % This is exactly the frozen certificate's raw-output feasibility
    % expression. It is evaluated on w, never on a replacement projection.
    rawFeasibility = max(abs(sum(w)-1), max(0, -min(w)));
    if ~(isscalar(rawFeasibility) && isscalar(tolerance) && rawFeasibility > tolerance)
        rethrow(err);
    end

    scale = max([max(abs(H), [], 'all'), max(abs(q)), realmin]);
    % Keep the same certificate schema. Unavailable diagnostics are NaN,
    % rather than a fabricated infinite gap. Preserve the raw objective's
    % direct arithmetic result, including any nonfinite result from overflow.
    c = struct('passed', false, 'raw_feasibility', rawFeasibility, ...
        'normalized_gap', NaN, 'certificate_FW_gap', NaN, ...
        'certificate_projection_distance_inf', NaN, ...
        'certificate_projection_distance_l1', NaN, ...
        'raw_objective', .5*w'*(H*w)-q'*w, ...
        'certificate_projected_objective', NaN, 'objective_scale', scale);
    diagnostic.guard_applied = true;
    diagnostic.failure_reason = 'external_certificate_projection_failure';
    diagnostic.error_identifier = err.identifier;
    diagnostic.error_message = sprintf('%s: %s', err.identifier, err.message);
end
end

function c=final_metrics(H,q,w,tolerance,scale,force)
% The original output is never replaced by its certificate projection.
if nargin<5 || isempty(scale), scale=max([max(abs(H),[],'all'),max(abs(q)),realmin]); end
if nargin<6, force=false; end
c=struct('passed',false,'raw_feasibility',Inf,'normalized_gap',Inf, ...
    'certificate_FW_gap',Inf,'certificate_projection_distance_inf',NaN, ...
    'certificate_projection_distance_l1',NaN,'raw_objective',NaN, ...
    'certificate_projected_objective',NaN,'objective_scale',scale);
if any(~isfinite(w)), return; end
c.raw_feasibility=max(abs(sum(w)-1),max(0,-min(w)));
% A failing feasibility check is already a complete negative decision.
% Avoid an unnecessary matrix product until a positive certificate is possible.
if c.raw_feasibility>tolerance && ~force, return; end
z=project_for_metrics(w); Hz=H*z; g=Hz-q;
c.certificate_FW_gap=max(0,z'*g-min(g));
c.normalized_gap=c.certificate_FW_gap/scale;
if force
    c.certificate_projection_distance_inf=norm(z-w,inf);
    c.certificate_projection_distance_l1=norm(z-w,1);
    c.raw_objective=.5*w'*(H*w)-q'*w;
    c.certificate_projected_objective=.5*z'*Hz-q'*z;
end
c.passed=c.raw_feasibility<=tolerance && c.normalized_gap<=tolerance;
end

function z=project_for_metrics(w)
w=w(:); u=sort(w,'descend'); t=(cumsum(u)-1)./(1:numel(w))';
j=find(u>t,1,'last'); z=max(w-t(j),0);
end
