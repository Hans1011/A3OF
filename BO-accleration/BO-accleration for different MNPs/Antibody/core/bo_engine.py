"""BO engine: GP surrogate + 192-real grouped-SHAP prior, score = qLogEI + (2/t^2)*log(G).

Simplified replay engine: correctness is enforced by runtime checks that raise on
failure; no hash-chain, dependency-version audit or per-step archives are persisted.
"""
from pathlib import Path
import importlib.util, itertools, json, math, random, socket
from functools import lru_cache

ROOT = None
KEYS = ['SW', 'Rwater', 'ROil', 'Oil', 'SO', 'Ion']
VERSION = 'six_input_real192_groupSHAP_logadd_t_squared_v1'

def bind(folder):
    global ROOT
    ROOT = Path(folder).resolve()

@lru_cache(maxsize=4)
def source_module(folder):
    path = Path(folder) / 'legacy_domain_prior.py'
    spec = importlib.util.spec_from_file_location('prior_' + str(abs(hash(str(path)))), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def config():
    c = load(ROOT / 'config.json')
    if c['algorithm_version'] != VERSION or c['beta'] != 2 or c['seed'] != 1 or c['mc_seed'] != 1 \
            or c['n_initial'] != 3 or c.get('prior_exponent_power') != 2:
        raise RuntimeError('算法设置不一致')
    return c

def physical(row):
    out = []
    for k in KEYS:
        if k in ['Rwater', 'ROil', 'Ion']:
            out.append(float(row[k]))
        elif k == 'SW':
            out.append(str(row['SW']) if float(row['Rwater']) else '__NONE__')
        elif k == 'SO':
            out.append(str(row['SO']) if float(row['ROil']) else '__NONE__')
        else:
            out.append(str(row[k]))
    return tuple(out)

def canonical(row, c):
    r = {k: row[k] for k in KEYS}
    for k in ['Rwater', 'ROil', 'Ion']:
        if k in r:
            r[k] = float(r[k])
    if 'Rwater' in r and r['Rwater'] == 0:
        r['SW'] = c['levels']['SW'][0]
    if 'ROil' in r and r['ROil'] == 0:
        r['SO'] = c['levels']['SO'][0]
    return r

def candidate_pool(c):
    pool = []
    seen = set()
    for vals in itertools.product(*(c['levels'][k] for k in KEYS)):
        r = canonical(dict(zip(KEYS, vals)), c)
        if physical(r) not in seen:
            pool.append(r)
            seen.add(physical(r))
    return pool

def validate_recipe(r, c):
    for k in KEYS:
        if k not in r or isinstance(r[k], bool) or r[k] not in c['levels'][k]:
            raise ValueError('配方超出冻结空间：' + k)
    for k, v in c.get('fixed_conditions', {}).items():
        if k not in r:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if float(r[k]) != float(v):
                raise ValueError('固定条件被修改：' + k)
        elif str(r[k]).lower() not in ['none', '__none__', '无表活', str(v).lower()]:
            raise ValueError('固定条件被修改：' + k)

def validate_rows(rows, c):
    if len(rows) > c['budget']:
        raise ValueError('超过30条实测')
    seen = set()
    for i, r in enumerate(rows, 1):
        if r.get('step') != i:
            raise ValueError('实测步骤不连续')
        validate_recipe(r, c)
        if isinstance(r.get('reward'), bool) or not isinstance(r.get('reward'), (int, float)) \
                or not math.isfinite(r['reward']) or r['reward'] < 0:
            raise ValueError('reward必须为有限非负实测数值')
        if physical(r) in seen:
            raise ValueError('本轮存在重复物理配方；请核对记录')
        seen.add(physical(r))

def joint_prior(X, weights, c, columns):
    import torch
    from corrected_prior_core import prior_values
    token = source_module(str(ROOT))._val_key
    pairs = [(amount, kind) for amount, kind in [('Rwater', 'SW'), ('ROil', 'SO')]
             if amount in c['levels'] and kind in c['categorical']]
    output = torch.empty(X.shape[:-1], dtype=X.dtype, device=X.device)
    for ignored_flags in itertools.product([False, True], repeat=len(pairs)):
        mask = torch.ones(X.shape[:-1], dtype=torch.bool, device=X.device)
        ignored = []
        for flag, (concentration, surfactant) in zip(ignored_flags, pairs):
            zero = X[..., columns.index(concentration)] == 0
            mask = mask & (zero if flag else ~zero)
            if flag:
                ignored.append(surfactant)
        if not mask.any():
            continue
        kept = [i for i, name in enumerate(columns) if not any(name.startswith(k + '_') for k in ignored)]
        lv = {k: v for k, v in c['levels'].items() if k not in ignored}
        cats = [k for k in c['categorical'] if k not in ignored]
        output[mask] = prior_values(X[mask][:, kept], weights, lv, cats, [columns[i] for i in kept], c['tau'], token)
    return output

def rank_candidates(pool, values, rows):
    if len(pool) != len(values) or any(not math.isfinite(float(v)) for v in values):
        raise ValueError('候选评分缺失或非有限')
    tested = {physical(r) for r in rows}
    eligible = [i for i, r in enumerate(pool) if physical(r) not in tested]
    if not eligible:
        raise RuntimeError('全部物理配方已测完')
    # Stable first-in-frozen-order tie rule, with no preferred oil identity.
    return max(eligible, key=lambda i: float(values[i])), eligible

def recommend(rows):
    """Refit BO on the given observations and return the best untried recipe.

    Self-checks raise on any inconsistency; nothing is written to disk.
    """
    c = config()
    import numpy as np, pandas as pd, torch
    legacy = source_module(str(ROOT))
    from corrected_prior_core import combine, iteration, layout
    from bofire.data_models.acquisition_functions.api import qLogEI
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.sampling.normal import SobolQMCNormalSampler
    from bofire.utils.torch_tools import tkwargs
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    def no_network(*a, **kw):
        raise RuntimeError('本程序不调用网络或LLM')
    socket.socket.connect = no_network
    if not 3 <= len(rows) < c['budget']:
        raise ValueError('BO要求已完成3至29条实测')
    validate_rows(rows, c)
    for k in KEYS:
        field = legacy.domain.inputs.get_by_key(k)
        values = list(field.categories) if k in c['categorical'] else list(field.values)
        if values != c['levels'][k]:
            raise RuntimeError('冻结域不一致：' + k)
    from prior192 import build_prior
    weights, audit = build_prior(ROOT, c)
    if audit.get('fallback'):
        raise RuntimeError('先验构建失败，不能静默切换为无先验：' + str(audit['fallback']))
    train = pd.DataFrame([dict(canonical(r, c), reward=r['reward']) for r in rows])[KEYS + ['reward']]
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    dm = legacy.SoboStrategyDM(domain=legacy.domain, acquisition_function=qLogEI(n_mc_samples=512), seed=1)
    strategy = legacy.strategies.map(dm)
    strategy.tell(train)
    if len(strategy.experiments) != len(rows):
        raise RuntimeError('拟合条数不符')
    pool = candidate_pool(c)
    if len(pool) != c['n_physical'] or len({physical(p) for p in pool}) != c['n_physical']:
        raise RuntimeError('物理候选空间数量不符')
    transformed = strategy.domain.inputs.transform(pd.DataFrame(pool)[KEYS], strategy.input_preprocessing_specs)
    columns = list(transformed.columns)
    layout(columns, c['levels'], c['categorical'])
    X = torch.from_numpy(transformed.to_numpy(dtype=float)).to(**tkwargs).unsqueeze(-2)
    objective, constraints, etas = strategy._get_objective_and_constraints()
    if constraints:
        raise RuntimeError('当前实现仅用于原单目标无约束域')
    base_acq = qLogExpectedImprovement(model=strategy.model, best_f=float(train.reward.max()), objective=objective,
                                       sampler=SobolQMCNormalSampler(sample_shape=torch.Size([512]), seed=1))
    t = iteration(len(rows), 3)
    chunks = []
    with torch.no_grad():
        for left in range(0, len(pool), c['score_chunk_size']):
            block = X[left:left + c['score_chunk_size']]
            b = base_acq(block)
            g = joint_prior(block, weights, c, columns).squeeze(-1)
            chunks.append((b, g, combine(b, g, 2, t)))
    base, G, score = [torch.cat([part[i] for part in chunks]) for i in range(3)]
    if not torch.isfinite(base).all() or not torch.isfinite(score).all():
        raise RuntimeError('采集函数结果无效')
    chosen, eligible = rank_candidates(pool, score.cpu().numpy(), rows)
    result = {k: pool[chosen][k] for k in KEYS}
    result.update(step=len(rows) + 1, phase='BO', bo_iteration=t, prior_exponent=2 / (t * t),
                  base_logEI=float(base[chosen]), prior_G=float(G[chosen]),
                  combined_score=float(score[chosen]))
    if physical(result) in {physical(h) for h in rows}:
        raise RuntimeError('重复推荐拦截')
    return result
