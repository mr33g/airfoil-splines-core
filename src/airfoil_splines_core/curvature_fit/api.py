"""Public API: one seed recipe, bounded refinement, explicit fallback."""
from dataclasses import dataclass, field
import time
import numpy as np
from scipy.interpolate import BSpline
from ..bspline_processor import BSplineProcessor
from ..bspline_helper import create_knot_vector
from ._geometry import inverse_bisection, nose_check
from ._reference import ReferenceTangentProblem
from ._solver import finish, independent_inverse


@dataclass(frozen=True)
class CurvatureFitOptions:
    seed_poles: int = 8
    seed_smoothing: float = .0007
    target_ppm: float = 100.
    trust_iterations: int = 200
    sqp_iterations: int = 1000
    newton_iterations: int = 12

    def __post_init__(self):
        if not isinstance(self.seed_poles, int) or self.seed_poles < 5:
            raise ValueError('seed_poles must be an integer >= 5')
        if not np.isfinite(self.seed_smoothing) or self.seed_smoothing < 0:
            raise ValueError('seed_smoothing must be finite and nonnegative')
        if not np.isfinite(self.target_ppm) or self.target_ppm <= .5:
            raise ValueError('target_ppm must exceed the 0.5 ppm internal margin')
        for value in (self.trust_iterations,self.sqp_iterations,self.newton_iterations):
            if not isinstance(value,int) or value < 1:
                raise ValueError('iteration limits must be positive integers')


@dataclass
class CurvatureFitResult:
    seed: tuple[BSpline, BSpline]
    candidate: tuple[BSpline, BSpline]
    seed_metrics: dict
    candidate_metrics: dict
    status: str
    position_pass: bool
    geometry_pass: bool
    local_optimum_checks_pass: bool = False
    diagnostics: dict = field(default_factory=dict)
    curvature_acceptance: str = 'requires inspection; not certified'

    @property
    def selected_curves(self):
        """Conservative automatic output; failed/unverified refinement uses seed."""
        if self.status == 'seed_within_target':
            return self.seed
        if self.position_pass and self.geometry_pass and self.local_optimum_checks_pass:
            return self.candidate
        return self.seed


def _data(upper,lower):
    result=[]
    for points in (upper,lower):
        s=np.array(points,dtype=float,copy=True)
        if s.ndim!=2 or s.shape[1]!=2 or len(s)<5 or not np.all(np.isfinite(s)):
            raise ValueError('each side must contain at least five finite (x,y) points')
        if np.any(np.diff(s[:,0])<=0) or not np.allclose(s[0],[0,0],atol=1e-10,rtol=0) or abs(s[-1,0]-1)>1e-10:
            raise ValueError('expected normalized, strictly increasing LE-to-TE x coordinates from 0 to 1')
        if np.count_nonzero(s[:,0]>=.9)<2:
            raise ValueError('at least two points at x >= 0.9 are required for tangent bounds')
        result.append(s)
    return tuple(result)


def metrics(curves,data):
    errors=[];sides=[]
    for c,s in zip(curves,data):
        e=(c(inverse_bisection(c,s[:,0]))[:,1]-s[:,1])*1e6
        errors.extend(e);sides.append(dict(max_ppm=float(max(abs(e))),rms_ppm=float(np.sqrt(np.mean(e*e)))))
    x=np.linspace(0,1,2001)
    thick=curves[0](inverse_bisection(curves[0],x))[:,1]-curves[1](inverse_bisection(curves[1],x))[:,1]
    return dict(max_source_vertical_ppm=float(max(abs(np.array(errors)))),rms_source_vertical_ppm=float(np.sqrt(np.mean(np.square(errors)))),per_side=sides,nose=nose_check(curves),minimum_sampled_thickness=float(min(thick)))


def _reference(reference,data):
    if len(reference)!=2:raise ValueError('reference must contain upper and lower curves')
    curves=tuple(BSpline(c.t.copy(),c.c.copy(),c.k) for c in reference)
    n=len(curves[0].c)
    for c,s in zip(curves,data):
        if c.k!=4 or c.c.shape!=(n,2) or not np.all(np.isfinite(c.c)) or not np.array_equal(c.t,create_knot_vector(n,4)):
            raise ValueError('reference requires paired degree-four curves with the uniform clamped seed basis')
        if not np.allclose(c.c[0],[0,0],atol=1e-10,rtol=0) or abs(c.c[1,0])>1e-10 or not np.allclose(c.c[-1],s[-1],atol=1e-10,rtol=0) or min(np.diff(c.c[1:,0]))<=0:
            raise ValueError('reference must have vertical LE handles, matching endpoints and ordered x poles')
    nose=nose_check(curves)
    if not np.isfinite(nose['relative_g2_mismatch']) or nose['relative_g2_mismatch']>1e-6 or curves[0].c[1,1]<=0 or curves[1].c[1,1]>=0:
        raise ValueError('reference must have a regular G2 nose')
    return curves


def refine_reference(reference,upper,lower,*,options=None):
    """Refine paired normalized G2 curves against original (not repaneled) points.

    Both the seed and diagnostic candidate are retained. Positional success and
    a local numerical certificate do not guarantee acceptable curvature.
    """
    options=options or CurvatureFitOptions();data=_data(upper,lower);reference=_reference(reference,data)
    seed_metrics=metrics(reference,data);p=ReferenceTangentProblem(reference,data)
    if max(np.max(abs(c.c-r.c)) for c,r in zip(p.curves(p.z0),reference))>1e-8:
        raise ValueError('reference cannot be reproduced by the exact G2 parameterization')
    m=p.model.m;lo=np.r_[np.log(1e-6),np.tile(np.r_[np.full(m,-12.),np.full(m,-5.)],2)];hi=np.r_[np.log(.2),np.tile(np.r_[np.full(m,12.),np.full(m,5.)],2)]
    def geometry(z,met):
        return bool(np.all(np.isfinite(z)) and min(p.guards(z))>=-1e-9 and min(p.thickness(z)[0])>=-1e-9 and np.all(z>=lo-1e-9) and np.all(z<=hi+1e-9) and met['minimum_sampled_thickness']>=-1e-10)
    if not geometry(p.z0,seed_metrics):
        return CurvatureFitResult(reference,reference,seed_metrics,seed_metrics,'seed_outside_domain',seed_metrics['max_source_vertical_ppm']<=options.target_ppm,False)
    if seed_metrics['max_source_vertical_ppm']<=options.target_ppm:
        return CurvatureFitResult(reference,reference,seed_metrics,seed_metrics,'seed_within_target',True,True)
    obj=p.objective(32);scale=np.clip(1/np.sqrt(np.maximum(np.diag(obj(p.z0)[2]),1e-6)),.0001,1.)
    tic=time.perf_counter();candidate,info=finish(p,p.z0.copy(),scale,options)
    independent_inverse(p);met=metrics(candidate,data);zz=np.array(info['parameters']);valid=geometry(zz,met)
    info['seconds']=time.perf_counter()-tic
    info['quadrature_checks_independent']={str(k):float(p.objective(k)(zz)[0]) for k in (128,256,512)} if valid else {}
    return CurvatureFitResult(reference,candidate,seed_metrics,met,info['status'],met['max_source_vertical_ppm']<=options.target_ppm,valid,bool(info['local_optimum_checks_pass']),info)


def fit_curvature_preserving(processor,*,options=None):
    """Fit an already-loaded AirfoilProcessor using one fixed seed recipe.

    Uses its prepared points/tangents for the legacy seed and its separate
    error_reference_data() for refinement. No input reload or repaneling here.
    """
    options=options or CurvatureFitOptions()
    data=_data(*processor.error_reference_data())
    fitter=BSplineProcessor(4)
    ok=fitter.fit_bspline(processor.upper_data,processor.lower_data,options.seed_poles,
        continuity=2,smoothing_weight=options.seed_smoothing,
        upper_te_tangent_vector=processor.upper_te_tangent_vector,
        lower_te_tangent_vector=processor.lower_te_tangent_vector)
    if not ok:raise RuntimeError('legacy seed did not converge; no automatic settings fallback')
    return refine_reference((fitter.upper_curve,fitter.lower_curve),*data,options=options)
