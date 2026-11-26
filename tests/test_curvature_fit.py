import json
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import BSpline
from airfoil_splines_core.curvature_fit import CurvatureFitOptions, refine_reference, fit_curvature_preserving
from airfoil_splines_core.curvature_fit._reference import ReferenceTangentProblem
from airfoil_splines_core.curvature_fit._geometry import inverse, inverse_bisection
from airfoil_splines_core.curvature_fit import _solver

F=Path(__file__).parent/'fixtures'/'curvature_fit'

def fixture():
    d=json.loads((F/'hq_standard_seed.bsp').read_text())
    curves=tuple(BSpline(d[s]['knots'],np.column_stack((d[s]['px'],d[s]['py'])),d[s]['degree']) for s in ('upper','lower'))
    with np.load(F/'hq_input.npz') as f:arrays={k:f[k].copy() for k in f.files}
    return curves,arrays


class CurvatureFitTests(unittest.TestCase):
    def test_quick_path_is_noop_and_no_global_inverse_change(self):
        curves,d=fixture();x=np.linspace(0,1,81)
        sides=[np.column_stack((x,c(inverse_bisection(c,x))[:,1])) for c in curves]
        result=refine_reference(curves,*sides)
        self.assertEqual(result.status,'seed_within_target')
        self.assertIs(result.selected_curves,result.seed)
        self.assertFalse(result.local_optimum_checks_pass)
        for a,b in zip(curves,result.seed):np.testing.assert_array_equal(a.c,b.c)
        self.assertIs(ReferenceTangentProblem(curves,sides).inverse,inverse)

    def test_hq_guarded_replay_and_fallback(self):
        curves,d=fixture()
        result=refine_reference(curves,d['upper'],d['lower'])
        self.assertEqual(result.status,'target_not_reached')
        self.assertTrue(result.geometry_pass)
        self.assertFalse(result.position_pass)
        self.assertIs(result.selected_curves,result.seed)
        self.assertEqual(len(result.diagnostics['stages']),1)
        self.assertAlmostEqual(result.seed_metrics['max_source_vertical_ppm'],423.39156976,places=5)
        self.assertAlmostEqual(result.candidate_metrics['max_source_vertical_ppm'],374.90637054,delta=.02)
        self.assertLess(result.candidate_metrics['nose']['relative_g2_mismatch'],1e-10)

    def test_single_recipe_and_prepared_original_separation(self):
        curves,d=fixture()
        processor=SimpleNamespace(upper_data=d['prepared_upper'],lower_data=d['prepared_lower'],upper_te_tangent_vector=d['upper_tangent'],lower_te_tangent_vector=d['lower_tangent'],error_reference_data=lambda:(d['upper'],d['lower']))
        result=fit_curvature_preserving(processor,options=CurvatureFitOptions(trust_iterations=1))
        for actual,expected in zip(result.seed,curves):np.testing.assert_allclose(actual.c,expected.c,atol=1e-10,rtol=0)

    def test_derivatives_and_inverse_independently(self):
        curves,d=fixture();p=ReferenceTangentProblem(curves,(d['upper'],d['lower']))
        x=np.r_[0,np.geomspace(1e-12,.1,100),np.linspace(.1,1,100)]
        for c in curves:np.testing.assert_allclose(inverse(c,x),inverse_bisection(c,x),atol=5e-14,rtol=0)
        rng=np.random.default_rng(12);v=rng.normal(size=p.size);v/=np.linalg.norm(v);z=p.z0+v*1e-4;h=1e-6
        objective=p.objective(32)
        fd=(objective(z+h*v)[1]-objective(z-h*v)[1])/(2*h)
        np.testing.assert_allclose(p.objective_hessian(32)(z)@v,fd,rtol=2e-5,atol=2e-5)
        fd=(p.model.evaluate(z+h*v)[0]-p.model.evaluate(z-h*v)[0])/(2*h)
        np.testing.assert_allclose(p.model.evaluate(z)[1]@v,fd,rtol=2e-5,atol=2e-5)

    def test_sqp_invalid_candidate_is_rejected(self):
        curves,d=fixture();p=ReferenceTangentProblem(curves,(d['upper'],d['lower']))
        calls=[]
        def fake(fun,x,**kw):
            calls.append(kw['method']);q=x.copy()
            if kw['method']=='SLSQP':q[0]=100
            return SimpleNamespace(x=q,success=True,message='test',nit=1)
        # A wide explicit positional target isolates geometric rejection.
        with patch.object(_solver,'minimize',side_effect=fake):
            _,info=_solver.finish(p,p.z0,np.ones(p.size),CurvatureFitOptions(target_ppm=1000))
        self.assertEqual(calls,['trust-constr','SLSQP'])
        self.assertEqual(info['status'],'sqp_rejected')
        np.testing.assert_array_equal(info['parameters'],p.z0)

    def test_rank_deficient_polish_is_skipped(self):
        curves,d=fixture();p=ReferenceTangentProblem(curves,(d['upper'],d['lower']))
        def fake(fun,x,**kw):return SimpleNamespace(x=x.copy(),success=True,message='test',nit=1)
        # Two identical active guard rows must not reach a singular KKT solve.
        guards=p.guards;guard_jac=p.guard_jac
        def duplicate(z):
            v=guards(z).copy();v[:2]=0;return v
        def duplicate_jac(z):
            v=guard_jac(z).copy();v[1]=v[0];return v
        with patch.object(_solver,'minimize',side_effect=fake),patch.object(p,'guards',side_effect=duplicate),patch.object(p,'guard_jac',side_effect=duplicate_jac):
            _,info=_solver.finish(p,p.z0,np.ones(p.size),CurvatureFitOptions(target_ppm=1000))
        self.assertEqual(info['status'],'polish_prerequisites_failed')

    def test_feasible_stages_allow_unconstrained_polish(self):
        curves,d=fixture();p=ReferenceTangentProblem(curves,(d['upper'],d['lower']))
        def fake(fun,x,**kw):return SimpleNamespace(x=x.copy(),success=True,message='test',nit=1)
        with patch.object(_solver,'minimize',side_effect=fake):
            _,info=_solver.finish(p,p.z0,np.ones(p.size),CurvatureFitOptions(target_ppm=1000))
        self.assertEqual([s['stage'] for s in info['stages']],['full_hessian','SQP','Newton'])
        self.assertTrue(np.isfinite(info['quadrature_checks']['512']['stationarity']))

    def test_reject_bad_inputs(self):
        curves,d=fixture()
        for option in ({'seed_poles':4},{'seed_smoothing':float('nan')},{'target_ppm':0},{'trust_iterations':0}):
            with self.assertRaises(ValueError):CurvatureFitOptions(**option)
        bad=d['upper'].copy();bad[3,0]=bad[2,0]
        with self.assertRaises(ValueError):refine_reference(curves,bad,d['lower'])


if __name__=='__main__':unittest.main()
