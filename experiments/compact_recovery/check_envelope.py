"""One fixed-x ordinate correction, to isolate RMS versus maximum-error goals.

Use the fitted eight-pole x coordinates; do not add poles or change continuity.
Compute a linear minimax bound, then (only when the tolerance is feasible) minimize
the sum of squared source residuals within that envelope. No curvature energy.
This is not the second-stage fixed-x converter: x is the first-stage fitted x.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, linprog, minimize
import run as rec


def load(path):
    d=json.loads(path.read_text())
    return tuple(BSpline(d[s]['knots'],np.column_stack((d[s]['px'],d[s]['py'])),d[s]['degree']) for s in ('upper','lower'))


def correct(curves,data,tolerance_ppm=100.):
    n=len(curves[0].c);m=n-3;size=1+2*m
    maps=[];bases=[];fixed=[]
    # Same degree/knots on both sides; exact shared-radius relation is linear
    # in first-handle ordinates once x poles have been fixed.
    ratio=-np.sqrt(curves[1].c[2,0]/curves[0].c[2,0])
    q=np.r_[curves[0].c[1,1],curves[0].c[2:-1,1],curves[1].c[2:-1,1]]
    for side,(c,s) in enumerate(zip(curves,data)):
        mapping=np.zeros((n,size));mapping[1,0]=1 if side==0 else ratio
        mapping[2:-1,1+side*m:1+(side+1)*m]=np.eye(m)
        basis=BSpline(c.t,np.eye(n),c.k)(rec.inverse(c,s[:,0]))
        const=np.zeros(n);const[-1]=c.c[-1,1]
        maps.append(mapping);bases.append(basis);fixed.append(const)
    A=np.vstack([b@mp for b,mp in zip(bases,maps)])
    y=np.concatenate([s[:,1] for s in data]);offset=np.concatenate([b@c for b,c in zip(bases,fixed)])
    tol=tolerance_ppm*1e-6;r=(A@q+offset-y)/tol
    bounds=[((1e-6-q[0])/tol,(.2-q[0])/tol)]+[(None,None)]*(size-1)
    lp=linprog(np.r_[np.zeros(size),1.],A_ub=np.vstack((np.c_[A,-np.ones(len(r))],np.c_[-A,-np.ones(len(r))])),
               b_ub=np.r_[-r,r],bounds=bounds+[(0,None)],method='highs',
               options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not lp.success:raise RuntimeError(lp.message)
    report=dict(fixed_x_minimax_ppm=float(lp.fun*tolerance_ppm),lp_message=lp.message,tolerance_ppm=tolerance_ppm,
                scope='Only ordinates can change; fitted x poles and knots are fixed.')
    if max(abs(r))<=1:
        report['action']='unchanged_already_within_tolerance';return curves,report
    if lp.fun>1+1e-8:
        report['action']='no_fit_within_tolerance_in_this_fixed_x_subspace';return None,report
    x=np.linspace(0,1,501)
    bg=[BSpline(c.t,np.eye(n),c.k)(rec.inverse(c,x)) for c in curves]
    G=bg[0]@maps[0]-bg[1]@maps[1]
    g0=bg[0]@fixed[0]-bg[1]@fixed[1]
    constraints=[LinearConstraint(A,-1-r,1-r),LinearConstraint(G,-(G@q+g0)/tol,np.inf)]
    opt=minimize(lambda z:np.mean((r+A@z)**2),lp.x[:-1],
                 jac=lambda z:2*A.T@(r+A@z)/len(r),method='SLSQP',bounds=bounds,
                 constraints=constraints,options={'ftol':1e-12,'maxiter':300})
    final=q+tol*opt.x
    out=[]
    for c,mp,const in zip(curves,maps,fixed):
        poles=c.c.copy();poles[:,1]=mp@final+const;out.append(BSpline(c.t,poles,c.k))
    report.update(action='ordinate_correction',success=bool(opt.success),message=opt.message,
                  iterations=opt.nit,source_max_ppm=float(np.max(np.abs(r+A@opt.x))*tolerance_ppm),
                  minimum_sampled_thickness=float(np.min(G@final+g0)))
    return tuple(out),report


def main():
    p=argparse.ArgumentParser();p.add_argument('--initial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tolerance-ppm',type=float,default=100.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);summary={}
    original=json.loads((a.initial/'summary.json').read_text())
    for name,r in original.items():
        folder=a.initial/name;arr=np.load(folder/'inputs.npz');data=(arr['upper'],arr['lower'])
        old=load(folder/'prototype_8.bsp');curves,info=correct(old,data,a.tolerance_ppm)
        info['initial_solver_success']=r['prototype_8']['success']
        if curves is not None:
            info.update(rec.diag.diagnostics(curves,data,False));info['nose']=rec.nose_check(curves)
            info['change_from_least_squares']=rec.compare_curves(curves,old)
            info['position_and_solver_pass']=bool(info.get('success',True) and info['initial_solver_success'] and
                info['max_source_vertical_ppm']<=a.tolerance_ppm+1e-6 and info['minimum_sampled_thickness']>=-1e-10)
            rec.diag.save_curves(a.output/(name+'.bsp'),curves,name+' envelope correction')
            if name.startswith('JX'):
                half=load(folder/'half_density_8.bsp');sparse=[]
                for s in data:
                    idx=np.unique(np.r_[0,1,2,np.arange(3,len(s)-1,2),len(s)-1]);sparse.append(s[idx])
                half_corrected,half_info=correct(half,sparse,a.tolerance_ppm)
                if half_corrected is not None:
                    half_info['all_source_metrics']=rec.diag.diagnostics(half_corrected,data,False)
                    half_info['change_from_corrected_full']=rec.compare_curves(half_corrected,curves)
                info['half_density']=half_info
        summary[name]=info
        print(name,json.dumps({k:info.get(k) for k in ['fixed_x_minimax_ppm','action','max_source_vertical_ppm','position_and_solver_pass']}),flush=True)
    rec.diag.save_json(a.output/'summary.json',summary)


if __name__=='__main__':main()
