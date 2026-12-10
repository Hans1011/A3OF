"""Standalone scientific entry; also called by the multi-agent Extraction stage."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shap_analysis.fit_shap import fit_shap

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['full','refit'],default='full',help='full: grouped model comparison plus full/held-out SHAP; refit: all-data SHAP without a new model comparison')
    p.add_argument('--data',type=Path,default=ROOT/'inputs/observations_192.csv')
    p.add_argument('--oil',type=Path,default=ROOT/'inputs/oil_properties.csv')
    p.add_argument('--images',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--analysis-settings',type=Path)
    p.add_argument('--refit-settings',type=Path,default=ROOT/'config/association_refit.json')
    p.add_argument('--heldout-plan',type=Path)
    p.add_argument('--expected-rows',type=int,default=192)
    a=p.parse_args(argv)
    selection=(a.analysis_settings or ROOT/'config/model_selection.json') if a.mode=='full' else None
    result=fit_shap(a.data,a.output,a.oil,a.images,a.expected_rows,a.heldout_plan,selection,a.refit_settings)
    print(json.dumps({'rows':result['rows'],'mode':a.mode,'shap_method':result['shap_method'],
        'max_additivity_error':result['max_additivity_error'],'heldout_validation':result['heldout_validation'],
        'selected_model':(result.get('analysis_workflow') or {}).get('selected_model'),
        'output':str(a.output.resolve())},ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
