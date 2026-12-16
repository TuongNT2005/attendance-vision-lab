"""Manifest-based open-set evaluation; calibration and test probes stay separate."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from app.vision import FaceEngine, FaceError, enrollment_template, choose_match

def summarize(records,threshold,margin=.05):
    known=[r for r in records if r['expected'] is not None]
    unknown=[r for r in records if r['expected'] is None]
    def prediction(row):return choose_match(row['vector'],row['candidates'],threshold,margin)[0] if row['vector'] is not None else None
    correct=sum(prediction(r)==r['expected'] for r in known)
    false_accept=sum(prediction(r) is not None for r in unknown)
    wrong_identity=sum(prediction(r) not in (None,r['expected']) for r in known)
    false_reject=sum(prediction(r) is None for r in known)
    latencies=[r['latency_ms'] for r in records]
    return {'probes':len(records),'known_probes':len(known),'unknown_probes':len(unknown),'correct_identification_rate':correct/len(known) if known else None,'unknown_false_accept_rate':false_accept/len(unknown) if unknown else None,'known_false_reject_rate':false_reject/len(known) if known else None,'known_wrong_identity_rate':wrong_identity/len(known) if known else None,'quality_rejected':sum(r['vector'] is None for r in records),'p50_latency_ms':float(np.percentile(latencies,50)) if latencies else None,'p95_latency_ms':float(np.percentile(latencies,95)) if latencies else None}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('manifest');parser.add_argument('--output',default='reports/face-evaluation.json');args=parser.parse_args()
    manifest_path=Path(args.manifest);spec=json.loads(manifest_path.read_text(encoding='utf-8'));base=manifest_path.parent
    engine=FaceEngine();candidates=[]
    for person in spec['enrollment']:
        features=[engine.extract((base/file).read_bytes())[0] for file in person['images']]
        candidates.append((person['person_id'],enrollment_template(features)))
    rows=[]
    for probe in spec['probes']:
        t=perf_counter();reason=None
        try:vector,_=engine.extract((base/probe['image']).read_bytes())
        except FaceError as exc:vector=None;reason=str(exc)
        rows.append({'expected':probe.get('person_id'),'split':probe['split'],'vector':vector,'candidates':candidates,'latency_ms':1000*(perf_counter()-t),'rejection_reason':reason})
    calibration=[r for r in rows if r['split']=='calibration'];test=[r for r in rows if r['split']=='test']
    if not calibration or not test:raise ValueError('Manifest needs nonempty calibration and test splits')
    thresholds=[round(float(t),2) for t in np.arange(.3,.81,.05)]
    sweep=[]
    for threshold in thresholds:
        metrics=summarize(calibration,threshold)
        if metrics['known_probes']==0 or metrics['unknown_probes']==0:raise ValueError('Calibration requires known AND unknown identities')
        metrics['threshold']=threshold
        metrics['balanced_score']=(metrics['correct_identification_rate']+1-metrics['unknown_false_accept_rate'])/2
        sweep.append(metrics)
    best=max(sweep,key=lambda x:(x['balanced_score'],-abs(x['threshold']-.5)))
    report={'scope':spec.get('scope','User-provided evaluation; inspect provenance before interpreting metrics'),'model':engine.version,'enrolled_identities':len(candidates),'selected_threshold':best['threshold'],'margin':.05,'threshold_selection':'Calibration split only; ties prefer threshold nearest 0.5','calibration':best,'test':summarize(test,best['threshold']),'quality_rejection_reasons':dict(Counter(r['rejection_reason'] for r in rows if r['rejection_reason'])),'sweep':sweep}
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
