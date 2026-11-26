"""Two nested-basis checks isolating excessive LE parameter continuity.

For x=t^2, y'(0)>0, at the nose kappa=-2/y'^2 and
d kappa/ds=6*y''/y'^4. Thus C1 in y is enough for G2 at this point,
and C2 in y is enough for G3; demanding C4 in y is unnecessarily restrictive.
Interior continuity away from the LE remains C4 in all three representations.
This is a targeted diagnostic, not a degree/knot-count sweep or a fallback loop.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
import run as exp


def load_bsp(path):
    d=json.loads(path.read_text())
    return tuple(BSpline(d[s]['knots'],np.column_stack((d[s]['px'],d[s]['py'])),d[s]['degree'])
                 for s in ('upper','lower'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--initial',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    data=np.load(args.initial/'JX-GT3-30/inputs.npz')
    observations=(data['upper'],data['lower'])
    summary={}
    original_knots=exp.KNOTS.copy()
    for mode,mult in [('G3_at_LE',3),('G2_at_LE',4)]:
        exp.KNOTS=np.sort(np.r_[original_knots,np.zeros(mult-1)])
        exp.N=len(exp.KNOTS)-exp.DEGREE-1
        exp.BASIS=BSpline(exp.KNOTS,np.eye(exp.N),exp.DEGREE)
        exp.mathematical_checks()
        folder=args.output/mode;folder.mkdir()
        candidates,info=exp.fit_experimental(*observations)
        curves={'current_prepared':load_bsp(args.initial/'JX-GT3-30/current_prepared.bsp')}
        report={'experiment':info}
        for name,coeff in candidates.items():
            curves[name]=exp.split_graph(coeff)
            report[name]=exp.diagnostics(curves[name],observations,False)
            k=[];ks=[]
            for t in [-1e-10,1e-10]:
                a,b,_=exp.geometric_values(*[exp.graph_values(coeff,np.array([t]),i) for i in (1,2,3)])
                k.append(float(a[0]));ks.append(float(b[0]))
            report[name]['nose_limit_checks']={'signed_curvature':k,'arc_curvature_derivative':ks}
            exp.save_curves(folder/(name+'.bsp'),curves[name],'JX-GT3-30 '+mode+' '+name)
            exp.save_json(folder/(name+'_global.json'),dict(degree=exp.DEGREE,knots=exp.KNOTS,y_coefficients=coeff))
        exp.save_json(folder/'report.json',report)
        exp.plot_case(folder,observations,curves,False)
        summary[mode]=report
        print(mode,json.dumps(info),flush=True)
    exp.save_json(args.output/'summary.json',summary)


if __name__=='__main__': main()
