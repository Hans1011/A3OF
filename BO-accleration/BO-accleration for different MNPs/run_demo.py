"""Sequential seeded BO replay using frozen initial points and saved observations.

Self-check: each BO recommendation must match the saved record, otherwise the run
raises immediately. Nothing besides results/trajectory.csv and results/summary.json
is persisted.
"""
from pathlib import Path
import argparse, json, csv, sys
ROOT = Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')

def run(task):
    root = ROOT / task
    c = read(root / 'config.json')
    keys = c['keys']
    sys.path.insert(0, str(root / 'core'))
    import bo_engine as engine
    engine.bind(root)
    initial = read(root / 'initial_points.json')['points']
    data = list(csv.DictReader((root / 'observations.csv').open(encoding='utf-8-sig')))
    rows = []
    for i, raw in enumerate(data, 1):
        actual = {k: (float(raw[k]) if k in ['Rwater', 'ROil', 'Ion', 'reward']
                      else int(raw[k]) if k == 'step' else raw[k])
                  for k in ['step', *keys, 'reward']}
        assert actual['step'] == i
        recommendation = initial[i - 1] if i <= 3 else engine.recommend(rows)
        equal = all(recommendation[k] == actual[k] for k in keys)
        print(task, 'step', i, 'matches:', equal, flush=True)
        if not equal:
            raise RuntimeError('Recommendation differs at step ' + str(i) + '; inputs unchanged')
        rows.append(actual)
    best = -float('inf')
    out = []
    for r in rows:
        best = max(best, r['reward'])
        out.append(dict(r, best_so_far=best))
    resultdir = root / 'results'
    resultdir.mkdir(exist_ok=True)
    with (resultdir / 'trajectory.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    save(resultdir / 'summary.json', {'task': task, 'records': len(rows), 'matched': len(rows),
                                      'BO_steps_refitted': len(rows) - 3, 'LLM_seed': c['llm_seed'],
                                      'BO_seed': c['seed'], 'best_reward': best,
                                      'first_best_step': next(x['step'] for x in rows if x['reward'] == best),
                                      'source_SHAP_measurements': 192})

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=['Antibody', 'Exosome', 'DNA'])
    args = p.parse_args()
    run(args.task)
