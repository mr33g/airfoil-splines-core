"""Bounded established three-stage solve with explicit failure gates."""
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint, Bounds, nnls
from scipy.linalg import null_space
from ._geometry import inverse_bisection

def independent_inverse(p):
    p.inverse=inverse_bisection
    for cache in p.caches.values():cache.entries.clear()
    p.model.cache=None
    p.pole_second.entries.clear();p.constraint_seconds.entries.clear()
    for cache in p.objective_seconds.values():cache.entries.clear()

def feasible(p,z,lo,hi,limit):
    return bool(np.all(np.isfinite(z)) and np.all(z>=lo-1e-9) and np.all(z<=hi+1e-9)
        and min(p.guards(z))>=-1e-9 and min(p.thickness(z)[0])>=-1e-9
        and max(abs(p.model.evaluate(z)[0][p.keep]))<=limit+1e-7)

def fdjac(fun,q,h=2e-5):
    eye=np.eye(len(q))*h
    return np.column_stack([(fun(q+v)-fun(q-v))/(2*h) for v in eye])

def finish(p,start,scale,options):
    limit=(options.target_ppm-.5)/100
    center=start.copy();obj=p.objective(32)
    m=p.model.m;lo=np.r_[np.log(1e-6),np.tile(np.r_[np.full(m,-12.),np.full(m,-5.)],2)]
    hi=np.r_[np.log(.2),np.tile(np.r_[np.full(m,12.),np.full(m,5.)],2)]
    def z(q):return center+q*scale
    def grad(q):return obj(z(q))[1]*scale
    def residual(q):return p.model.evaluate(z(q))[0][p.keep]
    def rjac(q):return p.model.evaluate(z(q))[1][p.keep]*scale
    def guard(q):return p.guards(z(q))
    def gjac(q):return p.guard_jac(z(q))*scale
    def thick(q):return p.thickness(z(q))[0]
    def tjac(q):return p.thickness(z(q))[1]*scale
    oh=p.objective_hessian(32)
    def fh(q):return scale[:,None]*oh(z(q))*scale[None,:]
    def ch(jac):
        kind={rjac:'residual',gjac:'guard',tjac:'thick'}[jac]
        def calc(q,v):return scale[:,None]*p.constraint_hessian(z(q),v,kind)*scale[None,:]
        return calc
    cs=[NonlinearConstraint(residual,-limit,limit,jac=rjac,hess=ch(rjac)),NonlinearConstraint(guard,0,np.inf,jac=gjac,hess=ch(gjac),keep_feasible=True),NonlinearConstraint(thick,0,np.inf,jac=tjac,hess=ch(tjac),keep_feasible=True)]
    history=[]
    def callback(q,s):
        if s.nit%25==0:
            row=dict(stage='full_hessian',iteration=s.nit,objective=float(s.fun),optimality=float(s.optimality),violation=float(s.constr_violation));history.append(row)
    opt=minimize(lambda q:obj(z(q))[0],np.zeros(p.size),jac=grad,hess=fh,method='trust-constr',bounds=Bounds((lo-center)/scale,(hi-center)/scale,keep_feasible=True),constraints=cs,callback=callback,
        options=dict(maxiter=options.trust_iterations,gtol=1e-7,xtol=1e-10,barrier_tol=1e-8,initial_tr_radius=.2,initial_barrier_parameter=.001,initial_barrier_tolerance=.001))
    stages=[dict(stage='full_hessian',success=bool(opt.success),message=opt.message,iterations=opt.nit,parameters=z(opt.x),history=history)]
    if not feasible(p,z(opt.x),lo,hi,limit):
        return p.curves(z(opt.x)), dict(parameters=z(opt.x),stages=stages,
            status='target_not_reached',local_optimum_checks_pass=False)
    center=z(opt.x).copy()
    def cj(q):
        zz=z(q);r=residual(q);j=rjac(q)
        return np.r_[limit+r,limit-r,guard(q),thick(q),(zz-lo)/scale,(hi-zz)/scale],np.vstack((j,-j,gjac(q),tjac(q),np.eye(p.size),-np.eye(p.size)))
    history=[]
    def sqp_callback(q):
        history.append(dict(iteration=len(history)+1,objective=obj(z(q))[0],min_slack=float(min(cj(q)[0]))))
    # Bounds are represented only by Bounds in this stage, as in the earlier diagnostic.
    opt=minimize(lambda q:obj(z(q))[0],np.zeros(p.size),jac=grad,method='SLSQP',bounds=Bounds((lo-center)/scale,(hi-center)/scale,keep_feasible=True),constraints=[dict(type='ineq',fun=lambda q:cj(q)[0][:-2*p.size],jac=lambda q:cj(q)[1][:-2*p.size])],callback=sqp_callback,options=dict(maxiter=options.sqp_iterations,ftol=1e-12))
    stages.append(dict(stage='SQP',success=bool(opt.success),message=opt.message,iterations=opt.nit,parameters=z(opt.x),history=history))
    if not feasible(p,z(opt.x),lo,hi,limit):
        # SQP does not honor keep_feasible. Retain the validated previous stage.
        safe=stages[0]['parameters']
        return p.curves(safe), dict(parameters=safe,stages=stages,
            status='sqp_rejected',local_optimum_checks_pass=False)
    independent_inverse(p)
    center=z(opt.x).copy();obj=p.objective(128);q=np.zeros(p.size)
    c,a=cj(q);active=np.where(c<1e-5)[0];inactive=np.ones(len(c),bool);inactive[active]=False
    if min(c)<-1e-7 or (len(active) and np.linalg.matrix_rank(a[active])!=len(active)):
        return p.curves(center), dict(parameters=center,stages=stages,
            status='polish_prerequisites_failed',local_optimum_checks_pass=False)
    lam=nnls(a[active].T,grad(q),maxiter=5000)[0] if len(active) else np.empty(0)
    def kkt(q,l):
        c,a=cj(q);return np.r_[grad(q)-a[active].T@l,c[active]]
    history=[];reason='iteration limit'
    for it in range(options.newton_iterations):
        c,a=cj(q);a=a[active];err=kkt(q,lam)
        row=dict(iteration=it,stationarity=float(max(abs(err[:p.size]))),active_residual=float(max(abs(c[active]),default=0)),min_slack=float(min(c)));history.append(row)
        if max(abs(err))<1e-9:reason='KKT residual below 1e-9';break
        h=fdjac(lambda t:grad(t)-cj(t)[1][active].T@lam,q,2e-6);h=(h+h.T)/2
        mat=np.block([[h,-a.T],[a,np.zeros((len(active),len(active)))]])
        try:step=np.linalg.solve(mat,-err)
        except np.linalg.LinAlgError:
            reason='singular KKT system';break
        accepted=False
        for power in range(12):
            alpha=2.**(-power);qq=q+alpha*step[:p.size];ll=lam+alpha*step[p.size:]
            if min(ll,default=0)>=0 and min(cj(qq)[0][inactive])>=-1e-9 and np.linalg.norm(kkt(qq,ll))<np.linalg.norm(err):q=qq;lam=ll;accepted=True;break
        if not accepted:reason='line search stalled or active set needs updating';break
    c,a=cj(q);h=fdjac(lambda t:grad(t)-cj(t)[1][active].T@lam,q,2e-6);null=null_space(a[active]);eigen=np.linalg.eigvalsh(null.T@((h+h.T)/2)@null)
    checks={}
    for order in (128,256,512):
        f,g,_=p.objective(order)(z(q));checks[str(order)]=dict(objective=f,stationarity=float(max(abs(g*scale-a[active].T@lam))))
    certificate=bool(min(c)>=-1e-7 and min(lam,default=0)>=0 and checks['512']['stationarity']<1e-7 and min(eigen,default=0)>0 and (not len(active) or np.linalg.matrix_rank(a[active])==len(active)))
    stages.append(dict(stage='Newton',reason=reason,history=history))
    return p.curves(z(q)),dict(parameters=z(q),stages=stages,active_indices=active,multipliers=lam,min_slack=float(min(c)),reduced_hessian_eigenvalues=eigen,quadrature_checks=checks,local_optimum_checks_pass=certificate,status='converged' if certificate else 'uncertified')
