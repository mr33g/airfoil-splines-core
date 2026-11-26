"""Bounded first-stage experiment; see README for scope and assumptions."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from scipy.optimize import LinearConstraint, linprog, minimize
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from airfoil_splines_core import BSplineProcessor, export_bspline_to_bsp
from airfoil_splines_core.airfoil_processor import AirfoilProcessor

TOL = 1e-5
DEGREE = 5
BREAKS = np.linspace(-1, 1, 21)
KNOTS = np.r_[np.repeat(-1., DEGREE), BREAKS, np.repeat(1., DEGREE)]
N = len(KNOTS) - DEGREE - 1
BASIS = BSpline(KNOTS, np.eye(N), DEGREE)
TRUTH_Y = Polynomial([0, .156, .04, -.155, -.04])
TRUTH_X = Polynomial([0, 0, 1])


def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.generic): return obj.item()
        if isinstance(obj, Path): return str(obj)
        raise TypeError(type(obj).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False)+'\n', encoding='utf-8')


def quadrature(breaks, order):
    nodes, weights = leggauss(order)
    mid = (breaks[1:] + breaks[:-1])/2
    half = np.diff(breaks)/2
    return (mid[:, None]+half[:, None]*nodes).ravel(), (half[:, None]*weights).ravel()


def geometric_values(d1, d2, d3):
    v2 = np.sum(d1*d1, axis=-1)
    cross = d1[..., 0]*d2[..., 1]-d1[..., 1]*d2[..., 0]
    cross_prime = d1[..., 0]*d3[..., 1]-d1[..., 1]*d3[..., 0]
    dot = np.sum(d1*d2, axis=-1)
    curvature = cross/v2**1.5
    # d kappa/ds, not d kappa/d(parameter).
    curvature_s = cross_prime/v2**2 - 3*cross*dot/v2**3
    return curvature, curvature_s, np.sqrt(v2)


def graph_values(coeff, t, order=0):
    return np.column_stack((TRUTH_X.deriv(order)(t), BASIS(t, nu=order)@coeff))


def truth_values(t, order=0):
    return np.column_stack((TRUTH_X.deriv(order)(t), TRUTH_Y.deriv(order)(t)))


def data_for_case(noise_ppm):
    x = (1-np.cos(np.linspace(0, np.pi, 81)))/2
    u = np.sqrt(x)
    rng = np.random.default_rng(20261117)
    sides = []
    for sign in (1, -1):
        y = TRUTH_Y(sign*u)
        noise = rng.uniform(-1, 1, len(x))*noise_ppm*1e-6
        noise[u < .15] = 0
        noise[[0, -1]] = 0
        sides.append(np.column_stack((x, y+noise)))
    return sides


def parametric_curve(coeff):
    # Exact polynomial reproduction, checked independently before use.
    g = np.array([KNOTS[i+1:i+DEGREE+1].mean() for i in range(N)])
    xc = np.linalg.solve(BASIS(g), g*g)
    return BSpline(KNOTS, np.column_stack((xc, coeff)), DEGREE)


def split_graph(coeff):
    missing = DEGREE+1-np.count_nonzero(KNOTS == 0.)
    curve = parametric_curve(coeff).insert_knot(0., missing)
    # Complete the zero knot to full multiplicity for two exact clamped pieces.
    a = np.flatnonzero(curve.t == 0.)
    split = int(a[0])
    lower_knots = -curve.t[:a[-1]+1][::-1]
    upper_knots = curve.t[a[0]:]
    lower = BSpline(lower_knots, curve.c[:split][::-1], DEGREE)
    upper = BSpline(upper_knots, curve.c[split:], DEGREE)
    u = np.linspace(0, 1, 1001)
    assert np.max(np.abs(upper(u)-parametric_curve(coeff)(u))) < 1e-12
    assert np.max(np.abs(lower(u)-parametric_curve(coeff)(-u))) < 1e-12
    return upper, lower


def fit_experimental(upper, lower):
    t = np.r_[np.sqrt(upper[:, 0]), -np.sqrt(lower[1:, 0])]
    y = np.r_[upper[:, 1], lower[1:, 1]]
    obs = BASIS(t)
    equality = BASIS(np.array([-1., 0., 1.]))
    target = np.array([lower[-1, 1], upper[0, 1], upper[-1, 1]])
    cpart = np.linalg.lstsq(equality, target, rcond=None)[0]
    zmap = null_space(equality)
    reduced = obs@zmap
    c0 = cpart + zmap@np.linalg.lstsq(reduced, y-obs@cpart, rcond=None)[0]
    residual = (obs@c0-y)/TOL
    size = zmap.shape[1]

    # Minimax problem in units of the proposed tolerance, so feasibility is
    # measured directly rather than hidden beneath optimizer objective scales.
    lp = linprog(np.r_[np.zeros(size), 1.],
                 A_ub=np.vstack((np.column_stack((reduced, -np.ones(len(y)))),
                                 np.column_stack((-reduced, -np.ones(len(y)))))),
                 b_ub=np.r_[-residual, residual], bounds=[(None, None)]*size+[(0, None)],
                 method='highs', options={'primal_feasibility_tolerance': 1e-9,
                                         'dual_feasibility_tolerance': 1e-9})
    if not lp.success: raise RuntimeError(lp.message)
    cmin = c0 + TOL*zmap@lp.x[:-1]
    best_error = float(np.max(np.abs(obs@cmin-y)))
    info = dict(minimax_error_ppm=best_error*1e6, lp_status=int(lp.status),
                lp_message=lp.message, observation_count=len(y), ordinate_coefficients=N,
                free_ordinate_variables=size, tolerance_feasible=best_error <= TOL+1e-11)
    candidates = {'least_squares': c0, 'minimax': cmin}
    if not info['tolerance_feasible']:
        info['fairing_status'] = 'not_run_basis_infeasible_at_10ppm'
        return candidates, info

    qt, qw = quadrature(BREAKS, 32)
    mats = [BASIS(qt, nu=i) for i in (1, 2, 3)]
    xders = [TRUTH_X.deriv(i)(qt) for i in (1, 2, 3)]
    def energy_coeff(c):
        derivs = [np.column_stack((xd, mat@c)) for xd, mat in zip(xders, mats)]
        _, ks, speed = geometric_values(*derivs)
        return np.sum(qw*ks*ks*speed)

    scale = float(energy_coeff(c0))
    def fun(z): return energy_coeff(c0+TOL*zmap@z)/scale
    def jac(z):
        result = np.zeros(size)
        for j in range(size):
            v = z.astype(complex); v[j] += 1e-20j
            result[j] = np.imag(fun(v))/1e-20
        return result

    start = np.zeros(size) if np.max(np.abs(residual)) <= 1 else lp.x[:-1]
    # Directional finite-difference check independent of complex-step gradient.
    direction = np.random.default_rng(19).normal(size=size)
    direction /= np.linalg.norm(direction)
    h = 1e-3
    fd = (fun(start+h*direction)-fun(start-h*direction))/(2*h)
    ad = float(jac(start)@direction)
    gradient_error = float(abs(fd-ad)/max(1e-12, abs(fd), abs(ad)))
    if gradient_error > 1e-5: raise AssertionError(('fairness gradient', gradient_error))

    # Thickness guard excludes exactly zero, where thickness is exactly zero.
    guard_u = np.linspace(0, 1, 501)[1:]
    guard = np.vstack((BASIS(guard_u)-BASIS(-guard_u), BASIS([0.], nu=1)))
    guard_min = np.r_[np.zeros(len(guard_u)), 1e-4]
    constraints = [LinearConstraint(reduced, -1-residual, 1-residual),
                   LinearConstraint(guard@zmap, (guard_min-guard@c0)/TOL, np.inf)]
    started = time.perf_counter()
    opt = minimize(fun, start, jac=jac, method='SLSQP', constraints=constraints,
                   options={'maxiter': 600, 'ftol': 1e-12})
    final = c0+TOL*zmap@opt.x
    error = float(np.max(np.abs(obs@final-y)))
    guard_violation = float(max(0., np.max(guard_min-guard@final)))
    independent_t, independent_w = quadrature(BREAKS, 64)
    _, ks, speed = geometric_values(*[graph_values(final, independent_t, i) for i in (1,2,3)])
    checked_energy = float(np.sum(independent_w*ks**2*speed))
    info.update(fairing_success=bool(opt.success), fairing_status=int(opt.status),
                fairing_message=opt.message, fairing_iterations=int(opt.nit),
                fairing_seconds=time.perf_counter()-started,
                fairing_source_error_ppm=error*1e6,
                guard_violation=guard_violation, gradient_relative_error=gradient_error,
                objective_quadrature_relative_difference=abs(checked_energy-float(energy_coeff(final)))/checked_energy,
                positional_and_solver_pass=bool(opt.success and error <= TOL+1e-10 and guard_violation < 1e-10))
    candidates['geometric_fairing'] = final
    return candidates, info


def invert_x(curve, x):
    # Independent bracketed inversion; production's Newton routine is not used.
    x = np.asarray(x)
    if np.min(curve(np.linspace(0, 1, 2001), nu=1)[:, 0]) < -1e-10:
        raise ValueError('Nonmonotone x: no vertical-error pass can be assigned.')
    lo = np.zeros(len(x)); hi = np.ones(len(x))
    for _ in range(55):
        mid = (lo+hi)/2
        left = curve(mid)[:, 0] < x
        lo = np.where(left, mid, lo); hi = np.where(left, hi, mid)
    result = (lo+hi)/2
    # Avoid square-root amplification of polynomial evaluation roundoff at LE.
    result[x == 0.] = 0.
    result[x == 1.] = 1.
    return result


def diagnostics(curves, observations, synthetic):
    residuals = []
    details = []
    truth_errors = []
    for side, curve, points, sign in zip(('upper', 'lower'), curves, observations, (1, -1)):
        par = invert_x(curve, points[:, 0])
        residuals.extend(curve(par)[:, 1]-points[:, 1])
        # Independent dense cosine-x checks, with dense LE resolution.
        x = (1-np.cos(np.linspace(0, np.pi, 8003)))/2
        u = invert_x(curve, x)
        xy = curve(u)
        derivs = [curve(u, nu=i) for i in (1,2,3)]
        k, ks, speed = geometric_values(*derivs)
        breaks = np.unique(curve.t)
        qt, qw = quadrature(breaks, 64)
        kq, ksq, sq = geometric_values(*[curve(qt, nu=i) for i in (1,2,3)])
        energy = float(np.sum(qw*ksq**2*sq))
        mask = x >= .01
        peaks = find_peaks(k[mask], prominence=.02)[0]
        troughs = find_peaks(-k[mask], prominence=.02)[0]
        d = dict(side=side, geometric_fairness_energy=energy,
                 le_radius=1/abs(float(k[0])), min_speed=float(np.min(speed)),
                 curvature_turns_aft_1pct_prominence_002=len(peaks)+len(troughs),
                 max_abs_curvature_aft_1pct=float(np.max(np.abs(k[mask]))))
        if synthetic:
            t = sign*np.sqrt(x)
            tr = [truth_values(t, i) for i in (1,2,3)]
            tk, tks, ts = geometric_values(*tr)
            tk *= sign # sides are both evaluated LE -> TE
            err = xy[:, 1]-TRUTH_Y(t)
            truth_errors.extend(err)
            d.update(max_truth_vertical_ppm=float(np.max(np.abs(err))*1e6),
                     rms_truth_curvature_error=float(np.sqrt(np.mean((k-tk)**2))),
                     max_truth_curvature_error=float(np.max(np.abs(k-tk))),
                     le_radius_error_percent=float((d['le_radius']/(.156**2/2)-1)*100))
        details.append(d)
    errors = np.array(residuals)
    result = dict(max_source_vertical_ppm=float(np.max(np.abs(errors))*1e6),
                  rms_source_vertical_ppm=float(np.sqrt(np.mean(errors**2))*1e6), sides=details)
    x = np.linspace(0, 1, 10001)
    thickness = curves[0](invert_x(curves[0], x))[:,1]-curves[1](invert_x(curves[1], x))[:,1]
    result['minimum_sampled_thickness'] = float(np.min(thickness))
    if synthetic:
        result['max_truth_vertical_ppm'] = float(np.max(np.abs(truth_errors))*1e6)
    return result


def save_curves(path, curves, name):
    proc = SimpleNamespace(upper_control_points=curves[0].c, lower_control_points=curves[1].c,
                           upper_knot_vector=curves[0].t, lower_knot_vector=curves[1].t,
                           degree_upper=curves[0].k, degree_lower=curves[1].k)
    assert export_bspline_to_bsp(proc, name, str(path), logger_func=lambda _: None)


def plot_case(folder, observations, curves_by_name, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'current_raw': '#777777', 'current_prepared': '#bc7020',
              'least_squares': '#1578a5', 'geometric_fairing': '#b13165'}
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for j, (points, sign) in enumerate(zip(observations, (1,-1))):
        x = (1-np.cos(np.linspace(0, np.pi, 3001)))/2
        for name, curves in curves_by_name.items():
            if name == 'minimax': continue  # Feasibility witness, not a fair curve.
            curve = curves[j]; p = invert_x(curve, x)
            y = curve(p)[:,1]
            k, _, _ = geometric_values(*[curve(p,nu=i) for i in (1,2,3)])
            axes[0,j].plot(x, k, label=name, color=colors[name], linewidth=1.1)
            axes[1,j].plot(x, k, color=colors[name], linewidth=1.1)
            e = curve(invert_x(curve,points[:,0]))[:,1]-points[:,1]
            axes[2,j].plot(points[:,0], e*1e6, '.-', color=colors[name], linewidth=.7, markersize=2)
        if synthetic:
            t = sign*np.sqrt(x)
            tk,_,_ = geometric_values(*[truth_values(t,i) for i in (1,2,3)])
            axes[0,j].plot(x, sign*tk, '--', color='black', label='known truth', linewidth=1)
            axes[1,j].plot(x, sign*tk, '--', color='black', linewidth=1)
        axes[0,j].set_xlim(0,.03)
        axes[0,j].set_title(('Upper' if j==0 else 'Lower')+' | nose curvature')
        axes[1,j].set_xlim(.03,1)
        # Limit aft view to the aft data, so LE does not suppress visible ripples.
        vals = []
        for name, curves in curves_by_name.items():
            if name == 'minimax': continue
            c=curves[j]; u=invert_x(c,x[x>=.03])
            vals.extend(geometric_values(*[c(u,nu=i) for i in (1,2,3)])[0])
        low,high=min(vals),max(vals); margin=max(.03,.07*(high-low))
        axes[1,j].set_ylim(low-margin,high+margin)
        axes[1,j].set_title('Aft curvature (x/c >= 0.03)')
        axes[2,j].axhline(10,color='black',linestyle=':',linewidth=1)
        axes[2,j].axhline(-10,color='black',linestyle=':',linewidth=1)
        axes[2,j].set_title('Vertical residual to source observations [ppm]')
        for a in axes[:,j]: a.grid(alpha=.2); a.set_xlabel('x / chord')
    axes[0,0].legend(fontsize=8)
    fig.suptitle(folder.name+' | fixed experiment, no setting search',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(folder/'diagnostics.png',dpi=160)
    fig.savefig(folder/'diagnostics.svg')
    plt.close(fig)


def mathematical_checks():
    t = np.linspace(-.9,.9,121)
    # A circle must have constant signed curvature and zero arc derivative.
    circle = [np.column_stack((-np.sin(t), np.cos(t))),
              np.column_stack((-np.cos(t), -np.sin(t))),
              np.column_stack((np.sin(t), -np.cos(t)))]
    k, ks, _ = geometric_values(*circle)
    assert np.max(np.abs(k-1)) < 1e-12 and np.max(np.abs(ks)) < 1e-12
    # Independently rescale parameter speed; geometric quantities must survive.
    d = [truth_values(t,i) for i in (1,2,3)]
    k1,ks1,_=geometric_values(*d)
    k2,ks2,_=geometric_values(*[a*3**i for i,a in enumerate(d,1)])
    assert np.max(np.abs(k1-k2))<1e-10 and np.max(np.abs(ks1-ks2))<1e-8
    # Use Greville points including ends for a unique polynomial representation.
    g = np.array([KNOTS[i+1:i+DEGREE+1].mean() for i in range(N)])
    c = np.linalg.solve(BASIS(g), TRUTH_Y(g))
    dense=np.linspace(-1,1,5001)
    assert np.max(np.abs(parametric_curve(c)(dense)-truth_values(dense)))<1e-12
    split_graph(c)
    return {'circle_curvature': 'pass', 'parameter_speed_invariance': 'pass',
            'polynomial_reproduction': 'pass', 'exact_bsp_split': 'pass'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--jx',type=Path,default=ROOT.parent/'airfoil-splines-tests/data/ModernRC/jxjo-Airfoils/JX-GT/JX-GT3-30.dat')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    checks=mathematical_checks()
    source=args.jx.read_bytes()
    meta=dict(core_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              numpy=np.__version__,scipy=scipy.__version__,python=sys.version,platform=platform.platform(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              jx_path=args.jx,jx_sha256=hashlib.sha256(source).hexdigest(),
              tolerance=TOL,degree=DEGREE,knots=KNOTS,checks=checks)
    save_json(args.output/'metadata.json',meta)
    ap=AirfoilProcessor(logger_func=lambda _:None)
    assert ap.load_text(source.decode())
    cases=[('analytic_clean',data_for_case(0),True,None),
           ('analytic_noise_6ppm',data_for_case(6),True,None),
           ('analytic_noise_30ppm',data_for_case(30),True,None),
           ('JX-GT3-30',ap.error_reference_data(),False,(ap.upper_data,ap.lower_data))]
    summary={}
    for name, observations, synthetic, prepared in cases:
        print('Starting '+name,flush=True)
        folder=args.output/name; folder.mkdir()
        np.savez(folder/'inputs.npz',upper=observations[0],lower=observations[1],
                 prepared_upper=prepared[0] if prepared is not None else observations[0],
                 prepared_lower=prepared[1] if prepared is not None else observations[1])
        report={}; curves={}
        for label,data in [('current_raw',observations)]+([('current_prepared',prepared)] if prepared is not None else []):
            proc=BSplineProcessor(degree=4)
            tangents=[(s[-1]-s[-2])/np.linalg.norm(s[-1]-s[-2]) for s in data]
            tic=time.perf_counter()
            result=proc.fit_bspline(*data,8,continuity=2,smoothing_weight=0,
                                   upper_te_tangent_vector=tangents[0],lower_te_tangent_vector=tangents[1])
            report[label]=dict(success=bool(result),message=result.message,seconds=time.perf_counter()-tic,
                               optimizer=proc.last_optimizer_info)
            if result: curves[label]=(proc.upper_curve,proc.lower_curve)
            print(name,label,bool(result),flush=True)
        tic=time.perf_counter()
        candidates,info=fit_experimental(*observations)
        report['experiment']=info
        report['experiment']['total_seconds']=time.perf_counter()-tic
        for label,coeff in candidates.items():
            curves[label]=split_graph(coeff)
            save_json(folder/(label+'_global.json'),dict(degree=DEGREE,knots=KNOTS,y_coefficients=coeff))
        for label,pair in curves.items():
            metrics=diagnostics(pair,observations,synthetic)
            report.setdefault(label,{}).update(metrics)
            save_curves(folder/(label+'.bsp'),pair,name+' '+label)
        save_json(folder/'report.json',report)
        plot_case(folder,observations,curves,synthetic)
        summary[name]=report
        save_json(args.output/'summary.json',summary)
        print(name,json.dumps({k:v.get('max_source_vertical_ppm') for k,v in report.items()}),flush=True)
    print('Finished '+str(args.output),flush=True)


if __name__=='__main__': main()
