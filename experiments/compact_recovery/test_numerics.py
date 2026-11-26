"""Numerical contracts for the isolated experiment, not production tests."""
import unittest
import numpy as np
from scipy.interpolate import BSpline
import run as rec
from check_envelope import correct


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        self.truth=rec.known_curves()
        x=(1-np.cos(np.linspace(0,np.pi,81)))/2
        self.data=tuple(np.column_stack((x,c(rec.inverse(c,x))[:,1])) for c in self.truth)

    def test_recovery_preserves_known_geometry_and_inflection(self):
        curves,info=rec.CompactG2(self.data,5).fit()
        self.assertTrue(info['success'])
        self.assertLess(rec.compare_curves(curves,self.truth)['max_vertical_difference_ppm'],1e-5)
        self.assertLess(rec.nose_check(curves)['relative_g2_mismatch'],1e-12)
        u=np.linspace(0,1,1001)
        k=rec.diag.geometric_values(*[curves[1](u,nu=i) for i in (1,2,3)])[0]
        self.assertTrue(np.min(k)<0<np.max(k))

    def test_envelope_does_not_spend_unused_tolerance(self):
        curves,info=correct(self.truth,self.data,100.)
        self.assertEqual(info['action'],'unchanged_already_within_tolerance')
        for c,r in zip(curves,self.truth):np.testing.assert_array_equal(c.c,r.c)

    def test_fixed_x_correction_recovers_feasible_curve(self):
        changed=[]
        for c in self.truth:
            cp=c.c.copy();cp[2,1]+=.001
            changed.append(BSpline(c.t,cp,c.k))
        curves,info=correct(changed,self.data,100.)
        self.assertTrue(info['success'],info)
        self.assertLess(info['source_max_ppm'],.01)
        self.assertLess(rec.nose_check(curves)['relative_g2_mismatch'],1e-12)
        for c,r in zip(curves,changed):np.testing.assert_array_equal(c.c[:,0],r.c[:,0])


if __name__=='__main__':unittest.main()
