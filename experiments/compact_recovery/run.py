"""Compact free-x, exact-G2 diagnostic. See README for scope and limitations."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from airfoil_splines_core import BSplineProcessor
from airfoil_splines_core.airfoil_processor import AirfoilProcessor
from airfoil_splines_core.bspline_helper import create_knot_vector

spec=importlib.util.spec_from_file_location('fairing_diagnostics',ROOT/'experiments/tolerance_fairing/run.py')
diag=importlib.util.module_from_spec(spec);spec.loader.exec_module(diag)
DATA=ROOT.parent/'airfoil-splines-tests/data'
SELECTED=[('JX-GP3-30','ModernRC/jxjo-Airfoils/JX-GP/JX-GP3-30.dat'),
          ('JX-GT3-30','ModernRC/jxjo-Airfoils/JX-GT/JX-GT3-30.dat'),
          ('AG36','ModernRC/drela-airfoil-shop/ag36.dat'),
          ('MH32','ModernRC/mh-aerotools/mh32.dat'),
          ('MH17','Short/MH 17.DAT'),
          ('legacy_NACA66','NACA-66-09-210-A.dat')]


def inverse(curve,x):
    lo=np.zeros(len(x));hi=np.ones(len(x))
    for _ in range(48):
        mid=(lo+hi)/2;left=curve(mid)[:,0]<x
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    u=(lo+hi)/2
    u[x==0]=0;u[x==curve(1.)[0]]=1
    return u


class CompactG2:
    def __init__(self,data,n):
        self.data=tuple(np.asarray(s) for s in data);self.n=n;self.m=n-3
        self.knots=create_knot_vector(n,4)
        self.basis=BSpline(self.knots,np.eye(n),4)
        self.a=self.basis(0.,nu=1)[1]
        self.b=self.basis(0.,nu=2)[2]
        self.size=1+4*self.m
        self.cache=None

    def poles(self,z):
        radius=np.exp(z[0]);curves=[]
        for side,sign in enumerate((1,-1)):
            at=1+2*self.m*side
            logits=np.r_[z[at:at+self.m],0.]
            weights=np.exp(logits-np.max(logits.real));weights=weights/np.sum(weights)
            x=np.r_[0.,0.,np.cumsum(weights)]*self.data[side][-1,0]
            # kappa=b*x2/(a*y1)^2, so this is exactly radius=1/|kappa|.
            handle=sign*np.sqrt(self.b*x[2]*radius)/self.a
            y=np.r_[0.,handle,.1*z[at+self.m:at+2*self.m],self.data[side][-1,1]]
            curves.append(np.column_stack((x,y)))
        return np.array(curves)

    def initial(self):
        z=np.zeros(self.size)
        estimates=[]
        for s in self.data:
            near=s[(s[:,0]>1e-6)&(s[:,0]<.005)]
            estimates.extend((near[:4,1]**2/(2*near[:4,0])).tolist())
        radius=np.clip(np.median(estimates) if estimates else .01,1e-5,.1)
        z[0]=np.log(radius)
        g=np.array([self.knots[i+1:i+5].mean() for i in range(self.n)])
        xc=np.linalg.solve(self.basis(g),g*g)
        intervals=np.diff(np.r_[0.,xc[2:]])
        for side in (0,1):
            at=1+2*self.m*side
            z[at:at+self.m]=np.log(intervals[:-1]/intervals[-1])
        cp=self.poles(z)
        for side,s in enumerate(self.data):
            u=np.sqrt(np.clip(s[:,0]/s[-1,0],0,1));mat=self.basis(u)
            target=s[:,1]-mat[:,1]*cp[side,1,1]-mat[:,-1]*s[-1,1]
            at=1+2*self.m*side+self.m
            z[at:at+self.m]=np.linalg.lstsq(mat[:,2:-1],target,rcond=None)[0]/.1
        return z

    def evaluate(self,z):
        if self.cache is not None and np.array_equal(z,self.cache[0]):return self.cache[1:]
        cp=self.poles(z)
        # Differentiate only the explicit pole map with complex step. The
        # implicit correspondence derivative below is analytic, not differenced.
        dcp=np.empty((2,self.n,2,self.size))
        for j in range(self.size):
            q=z.astype(complex);q[j]+=1e-25j
            dcp[:,:,:,j]=self.poles(q).imag/1e-25
        residuals=[];jacobians=[]
        for side,s in enumerate(self.data):
            curve=BSpline(self.knots,cp[side],4);u=inverse(curve,s[:,0])
            mat=self.basis(u);d=curve(u,nu=1)
            slope=np.divide(d[:,1],d[:,0],out=np.zeros(len(u)),where=d[:,0]>1e-15)
            jac=mat@dcp[side,:,1,:]-(mat@dcp[side,:,0,:])*slope[:,None]
            residual=(curve(u)[:,1]-s[:,1])/1e-4
            residuals.append(residual);jacobians.append(jac/1e-4)
        self.cache=(z.copy(),np.concatenate(residuals),np.vstack(jacobians))
        return self.cache[1:]

    def fit(self):
        initial=self.initial()
        lower=np.r_[np.log(1e-6),np.tile(np.r_[np.full(self.m,-12.),np.full(self.m,-5.)],2)]
        upper=np.r_[np.log(.2),np.tile(np.r_[np.full(self.m,12.),np.full(self.m,5.)],2)]
        rng=np.random.default_rng(43);v=rng.normal(size=self.size);v/=np.linalg.norm(v)
        h=1e-5
        fd=(self.evaluate(initial+h*v)[0]-self.evaluate(initial-h*v)[0])/(2*h)
        analytical=self.evaluate(initial)[1]@v
        jac_error=float(np.linalg.norm(fd-analytical)/max(1.,np.linalg.norm(analytical)))
        if jac_error>2e-6:raise AssertionError(('residual Jacobian',jac_error))
        tic=time.perf_counter()
        result=least_squares(lambda z:self.evaluate(z)[0],initial,
                             jac=lambda z:self.evaluate(z)[1],bounds=(lower,upper),
                             x_scale='jac',method='trf',loss='linear',
                             max_nfev=500,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        curves=tuple(BSpline(self.knots,c,4) for c in self.poles(result.x))
        info=dict(success=bool(result.success),status=int(result.status),message=result.message,
                  nfev=result.nfev,seconds=time.perf_counter()-tic,optimality=float(result.optimality),
                  cost=float(result.cost),radius=float(np.exp(result.x[0])),variables=self.size,
                  initial_parameters=initial,final_parameters=result.x,active_bounds=result.active_mask,
                  jacobian_directional_relative_error=jac_error)
        return curves,info


def known_curves():
    k=create_knot_vector(5,4)
    up=np.array([[0,0],[0,.026],[.14,.08],[.55,.045],[1,.00015]])
    low=np.array([[0,0],[0,-.026*np.sqrt(.1/.14)],[.1,-.05],[.62,.003],[1,-.00015]])
    return BSpline(k,up,4),BSpline(k,low,4)


def compare_curves(curves,reference):
    x=(1-np.cos(np.linspace(0,np.pi,8003)))/2
    errors=[];curvature_errors=[]
    for c,r in zip(curves,reference):
        u=diag.invert_x(c,x);v=diag.invert_x(r,x)
        errors.extend(c(u)[:,1]-r(v)[:,1])
        kc=diag.geometric_values(*[c(u,nu=i) for i in (1,2,3)])[0]
        kr=diag.geometric_values(*[r(v,nu=i) for i in (1,2,3)])[0]
        curvature_errors.append(float(np.sqrt(np.mean((kc-kr)**2))))
    return dict(max_vertical_difference_ppm=float(np.max(np.abs(errors))*1e6),
                rms_curvature_difference_by_side=curvature_errors)


def nose_check(curves):
    k=[];ks=[]
    for curve in curves:
        a,b,_=diag.geometric_values(*[curve(np.array([0.]),nu=i) for i in (1,2,3)])
        k.append(float(a[0]));ks.append(float(b[0]))
    return dict(signed_curvature=k,arc_curvature_derivative=ks,
                relative_g2_mismatch=abs(abs(k[0])-abs(k[1]))/max(abs(k[0]),abs(k[1])),
                relative_g3_mismatch=abs(ks[0]-ks[1])/max(1,abs(ks[0]),abs(ks[1])))


def make_plot(folder,data,curves,truth=None,tolerance_ppm=100.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    colors={'current_prepared':'#888888','current_raw':'#b58b42',
            'prototype_5':'#39866d','prototype_8':'#176da0','manual_recipe':'#bb3e75'}
    x=(1-np.cos(np.linspace(0,np.pi,2001)))/2
    for j in (0,1):
        aft=[]
        for label,pair in curves.items():
            c=pair[j];u=diag.invert_x(c,x)
            k=diag.geometric_values(*[c(u,nu=i) for i in (1,2,3)])[0]
            axes[0,j].plot(x,k,label=label,color=colors[label],lw=1)
            axes[1,j].plot(x,k,color=colors[label],lw=1)
            aft.extend(k[x>=.1])
            s=data[j];err=c(diag.invert_x(c,s[:,0]))[:,1]-s[:,1]
            axes[2,j].plot(s[:,0],err*1e6,'.-',color=colors[label],lw=.8,ms=2)
        if truth:
            c=truth[j];u=diag.invert_x(c,x)
            k=diag.geometric_values(*[c(u,nu=i) for i in (1,2,3)])[0]
            for row in (0,1):axes[row,j].plot(x,k,'k--',lw=1,label='known truth')
        axes[0,j].set_xlim(0,.03);axes[0,j].set_title(('Upper' if j==0 else 'Lower')+' nose curvature')
        axes[1,j].set_xlim(.1,1);axes[1,j].set_title('Aft curvature')
        low,high=min(aft),max(aft);margin=max(.02,.05*(high-low));axes[1,j].set_ylim(low-margin,high+margin)
        axes[2,j].set_title('Vertical source residual [ppm]')
        axes[2,j].axhline(tolerance_ppm,color='black',ls=':',lw=.8)
        axes[2,j].axhline(-tolerance_ppm,color='black',ls=':',lw=.8)
        for a in axes[:,j]:a.grid(alpha=.2);a.set_xlabel('x / chord')
    axes[0,0].legend(fontsize=8);fig.suptitle(folder.name+' | compact recovery diagnostic')
    fig.tight_layout();fig.savefig(folder/'diagnostics.png',dpi=150);fig.savefig(folder/'diagnostics.svg');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tolerance-ppm',type=float,default=100.)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=[];cases=[]
    for name,rel in SELECTED:
        path=DATA/rel;raw=path.read_bytes();ap=AirfoilProcessor(logger_func=lambda _:None)
        assert ap.load_text(raw.decode()),str(path)
        obs=ap.error_reference_data();prepared=(ap.upper_data,ap.lower_data)
        cases.append((name,obs,prepared,None))
        manifest.append(dict(name=name,path=path,sha256=hashlib.sha256(raw).hexdigest(),
                             observations_by_side=[len(s) for s in obs],cohort='legacy' if name.startswith('legacy') else 'RC'))
    truth=known_curves();x=(1-np.cos(np.linspace(0,np.pi,81)))/2
    obs=tuple(np.column_stack((x,c(diag.invert_x(c,x))[:,1])) for c in truth)
    cases.insert(0,('known_compact',obs,obs,truth))
    rounded=tuple(np.column_stack((s[:,0],np.round(s[:,1],3))) for s in obs)
    # Preserve the exact requested TE gap and nose; isolate interior quantization.
    for r,s in zip(rounded,obs):r[[0,-1]]=s[[0,-1]]
    cases.append(('rounded_ordinates',rounded,rounded,truth))
    diag.save_json(args.output/'metadata.json',dict(manifest=manifest,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),core_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),tolerance_ppm=args.tolerance_ppm,
        mathematical_checks=diag.mathematical_checks()))
    summary={}
    for name,data,prepared,truth in cases:
        print('Starting '+name,flush=True);folder=args.output/name;folder.mkdir()
        np.savez(folder/'inputs.npz',upper=data[0],lower=data[1],prepared_upper=prepared[0],prepared_lower=prepared[1])
        report={};curves={}
        settings=[('current_prepared',prepared,2,0)]
        if name not in ('known_compact','rounded_ordinates'):settings.append(('current_raw',data,2,0))
        if name=='JX-GP3-30':settings.append(('manual_recipe',prepared,3,.007))
        for label,points,mode,weight in settings:
            proc=BSplineProcessor(degree=4);tangents=[(s[-1]-s[-2])/np.linalg.norm(s[-1]-s[-2]) for s in points]
            tic=time.perf_counter();result=proc.fit_bspline(*points,8,continuity=mode,smoothing_weight=weight,
                upper_te_tangent_vector=tangents[0],lower_te_tangent_vector=tangents[1])
            report[label]=dict(success=bool(result),message=result.message,seconds=time.perf_counter()-tic,
                               degree=4,poles_per_side=8,continuity_setting=mode,smoothing=weight,optimizer=proc.last_optimizer_info)
            if result:curves[label]=(proc.upper_curve,proc.lower_curve)
        for n in (5,8):
            pair,info=CompactG2(data,n).fit();label='prototype_'+str(n);report[label]=info;curves[label]=pair
            if nose_check(pair)['relative_g2_mismatch']>1e-10:raise AssertionError('G2 map')
            print(name,label,'nfev',info['nfev'],'success',info['success'],flush=True)
        for label,pair in curves.items():
            report[label].update(diag.diagnostics(pair,data,False));report[label]['nose']=nose_check(pair)
            report[label]['source_position_pass']=report[label]['max_source_vertical_ppm']<=args.tolerance_ppm+1e-6
            report[label]['tolerance_ppm']=args.tolerance_ppm
            if truth:report[label]['truth']=compare_curves(pair,truth)
            diag.save_curves(folder/(label+'.bsp'),pair,name+' '+label)
        # One independent half-density refit; endpoints and nose neighborhood retained.
        sparse=[]
        for s in data:
            keep=np.unique(np.r_[0,1,2,np.arange(3,len(s)-1,2),len(s)-1]);sparse.append(s[keep])
        pair,info=CompactG2(sparse,8).fit()
        info.update(diag.diagnostics(pair,data,False));info['difference_from_full_fit']=compare_curves(pair,curves['prototype_8'])
        info['retained_observations_by_side']=[len(s) for s in sparse]
        if truth:info['truth']=compare_curves(pair,truth)
        report['half_density_8']=info;diag.save_curves(folder/'half_density_8.bsp',pair,name+' half density')
        plot_curves={label:pair for label,pair in curves.items()
                     if report[label]['success'] and report[label]['minimum_sampled_thickness']>=-1e-10}
        make_plot(folder,data,plot_curves,truth,args.tolerance_ppm)
        diag.save_json(folder/'report.json',report);summary[name]=report;diag.save_json(args.output/'summary.json',summary)
        print(name,json.dumps({k:round(v['max_source_vertical_ppm'],3) for k,v in report.items() if 'max_source_vertical_ppm' in v}),flush=True)
    print('Finished '+str(args.output),flush=True)


if __name__=='__main__':main()
