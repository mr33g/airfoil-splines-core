"""Run with python -m airfoil_splines_core.curvature_fit."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import scipy
from ..airfoil_processor import AirfoilProcessor
from .api import CurvatureFitOptions, fit_curvature_preserving


def _json(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def save_curves(path,curves,name):
    payload={'name':name}
    for side,c in zip(('upper','lower'),curves):
        payload[side]=dict(px=c.c[:,0].tolist(),py=c.c[:,1].tolist(),knots=c.t.tolist(),degree=c.k)
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description='Experimental curvature-preserving fit; curvature requires inspection.')
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='new output directory')
    parser.add_argument('--seed-poles',type=int,default=8)
    parser.add_argument('--seed-smoothing',type=float,default=.0007)
    parser.add_argument('--target-ppm',type=float,default=100.)
    args=parser.parse_args(argv)
    options=CurvatureFitOptions(seed_poles=args.seed_poles,seed_smoothing=args.seed_smoothing,target_ppm=args.target_ppm)
    text=args.source.read_text(encoding='utf-8-sig');processor=AirfoilProcessor(logger_func=lambda _:None)
    if not processor.load_text(text):parser.error('could not load source DAT')
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(args.source,args.output/args.source.name)
    original=processor.error_reference_data()
    np.savez(args.output/'input.npz',upper=original[0],lower=original[1],prepared_upper=processor.upper_data,prepared_lower=processor.lower_data,upper_tangent=processor.upper_te_tangent_vector,lower_tangent=processor.lower_te_tangent_vector)
    try:result=fit_curvature_preserving(processor,options=options)
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        (args.output/'failure.json').write_text(json.dumps(dict(error=str(exc),options=asdict(options)),indent=2),encoding='utf-8')
        print(str(exc),file=sys.stderr);return 2
    for folder,curves in (('seed',result.seed),('candidate',result.candidate),('selected',result.selected_curves)):
        destination=args.output/folder;destination.mkdir()
        shutil.copy2(args.source,destination/args.source.name)
        save_curves(destination/(args.source.stem+'.bsp'),curves,args.source.stem)
    report={key:getattr(result,key) for key in ('status','seed_metrics','candidate_metrics','position_pass','geometry_pass','local_optimum_checks_pass','curvature_acceptance','diagnostics')}
    report.update(options=asdict(options),selected='seed' if result.selected_curves is result.seed else 'candidate',source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__))
    (args.output/'report.json').write_text(json.dumps(report,indent=2,default=_json,allow_nan=False)+'\n',encoding='utf-8')
    print(f"{result.status}: seed {result.seed_metrics['max_source_vertical_ppm']:.3f} ppm; candidate {result.candidate_metrics['max_source_vertical_ppm']:.3f} ppm; selected {report['selected']}")
    print(result.curvature_acceptance)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
