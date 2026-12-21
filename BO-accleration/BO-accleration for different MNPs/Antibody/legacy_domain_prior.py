"""Source domain and SHAP weight builder; no legacy acquisition patches or API keys."""
import importlib
import inspect
import dataclasses as _dc
import json
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from pydantic import BaseModel, Field
DEBUG = False
SHAP_SIGN_EPS = 1e-06
MIN_POS_DIMS_TOTAL = 6
SOFT_TAU = 0.05
AUTO_RENAME_COLUMNS = True

def dbg(msg: str):
    if DEBUG:
        print(msg)

def dbg_block(title: str, text: str, chunk: int=1200):
    if not DEBUG:
        return
    text = '' if text is None else str(text)
    print(f'\n========== {title} (len={len(text)}) ==========')
    for i in range(0, len(text), chunk):
        print(text[i:i + chunk])
    print('========== END ==========\n')
import bofire.strategies.api as strategies
from bofire.data_models.strategies.api import SoboStrategy as SoboStrategyDM
from bofire.data_models.features.api import ContinuousOutput, CategoricalInput, DiscreteInput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.domain.api import Domain, Inputs, Outputs
SW = CategoricalInput(key='SW', categories=['ODEA', 'LDEA', 'CDEA'])
Rwater = DiscreteInput(key='Rwater', values=[0, 0.002, 0.1, 0.5])
ROil = DiscreteInput(key='ROil', values=[0, 0.002, 0.1, 0.5])
Oil = CategoricalInput(key='Oil', categories=['PMX-10', 'PMX-20', 'PMX-50', 'PMX-100', 'PMX-200', 'PMX-500', 'PMX-1000', 'PMX-30000', 'PMX-60000', '7500', 'FC-40', 'PFPE', 'Mineral oil', 'PMX-350'])
SO = CategoricalInput(key='SO', categories=['AEO-5', 'Pico-surf', 'Perfluoro', 'TEGO-410'])
Ion = DiscreteInput(key='Ion', values=[0, 0.5, 1, 1.5, 2, 2.5, 3])
inputs = Inputs(features=[SW, Rwater, ROil, Oil, SO, Ion])
objective1 = MaximizeObjective(w=1.0)
reward = ContinuousOutput(key='reward', objective=objective1)
outputs = Outputs(features=[reward])
domain = Domain(inputs=inputs, outputs=outputs)
X_COLS_RAW = ['SW', 'Rwater', 'ROil', 'Oil', 'SO', 'Ion']
Y_COL = 'reward'
CATS_SW = list(SW.categories)
VALS_RWATER = [float(x) for x in Rwater.values]
VALS_ROIL = [float(x) for x in ROil.values]
CATS_OIL = list(Oil.categories)
CATS_SO = list(SO.categories)
VALS_ION = [float(x) for x in Ion.values]
COLUMN_RENAME_MAP = {'surfactant_in_water': 'SW', 'ratio_of_surfactant_in_water': 'Rwater', 'ratio_of_surfactant_in_oil': 'ROil', 'oil_type': 'Oil', 'surfactant_in_oil': 'SO', 'ion_concentration_in_water': 'Ion'}

def _nearest_allowed_numeric(x, allowed: List[float]) -> float:
    try:
        xv = float(x)
    except Exception:
        return float(allowed[0])
    arr = np.asarray(allowed, dtype=float)
    return float(arr[np.argmin(np.abs(arr - xv))])

def clean_candidate_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and snap candidate columns to the allowed discrete sets."""
    out = df.copy()
    if AUTO_RENAME_COLUMNS:
        out = out.rename(columns={k: v for (k, v) in COLUMN_RENAME_MAP.items() if k in out.columns})
    missing = [c for c in X_COLS_RAW if c not in out.columns]
    if missing:
        raise ValueError(f'Missing input columns: {missing}. Existing columns: {list(out.columns)}')
    out['SW'] = out['SW'].astype(str).str.strip()
    out['Oil'] = out['Oil'].astype(str).str.strip()
    out['SO'] = out['SO'].astype(str).str.strip()
    out['Rwater'] = out['Rwater'].apply(lambda z: _nearest_allowed_numeric(z, VALS_RWATER))
    out['ROil'] = out['ROil'].apply(lambda z: _nearest_allowed_numeric(z, VALS_ROIL))
    out['Ion'] = out['Ion'].apply(lambda z: _nearest_allowed_numeric(z, VALS_ION))
    for (col, allowed) in [('SW', CATS_SW), ('Oil', CATS_OIL), ('SO', CATS_SO)]:
        bad = sorted(set(out[col].dropna().astype(str)) - set(allowed))
        if bad:
            raise ValueError(f'Invalid values in {col}: {bad}. Allowed: {allowed}')
    return out

def _val_token(v) -> str:
    try:
        fv = float(v)
        if abs(fv - int(fv)) < 1e-12:
            s = str(int(fv))
        else:
            s = str(fv).rstrip('0').rstrip('.')
    except Exception:
        s = str(v)
    return s.replace('.', 'p').replace('-', 'm')

def _val_key(v) -> str:
    try:
        fv = float(v)
        return str(fv).rstrip('0').rstrip('.')
    except Exception:
        return str(v)

def one_hot_df_raw(df_raw: pd.DataFrame) -> pd.DataFrame:
    df_raw = clean_candidate_df(df_raw)
    parts = []
    sw = pd.get_dummies(df_raw['SW'].astype(str), prefix='SW')
    for c in CATS_SW:
        col = f'SW_{c}'
        if col not in sw.columns:
            sw[col] = 0.0
    parts.append(sw[[f'SW_{c}' for c in CATS_SW]])
    rw = pd.DataFrame(index=df_raw.index)
    for v in VALS_RWATER:
        col = f'Rwater_{_val_token(v)}'
        rw[col] = (df_raw['Rwater'].astype(float) == float(v)).astype(float)
    parts.append(rw)
    ro = pd.DataFrame(index=df_raw.index)
    for v in VALS_ROIL:
        col = f'ROil_{_val_token(v)}'
        ro[col] = (df_raw['ROil'].astype(float) == float(v)).astype(float)
    parts.append(ro)
    oil = pd.get_dummies(df_raw['Oil'].astype(str), prefix='Oil')
    for c in CATS_OIL:
        col = f'Oil_{c}'
        if col not in oil.columns:
            oil[col] = 0.0
    parts.append(oil[[f'Oil_{c}' for c in CATS_OIL]])
    so = pd.get_dummies(df_raw['SO'].astype(str), prefix='SO')
    for c in CATS_SO:
        col = f'SO_{c}'
        if col not in so.columns:
            so[col] = 0.0
    parts.append(so[[f'SO_{c}' for c in CATS_SO]])
    ion = pd.DataFrame(index=df_raw.index)
    for v in VALS_ION:
        col = f'Ion_{_val_token(v)}'
        ion[col] = (df_raw['Ion'].astype(float) == float(v)).astype(float)
    parts.append(ion)
    out = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
    return out.astype(float)

def encode_df_like_shap_json(df_raw: pd.DataFrame, shap_feature_names: List[str]) -> pd.DataFrame:
    """
    Encode using onehot_detail["feature_names_onehot"] in shap_results_water_oil.json.

    Encoding rules
    - Rwater / ROil / Ion remain numeric
    - SW / Oil / SO use one-hot encoding
    - Generate only columns present in the JSON file
    """
    df_raw = clean_candidate_df(df_raw)
    out = pd.DataFrame(index=df_raw.index)
    for name in shap_feature_names:
        if name in ['Rwater', 'ROil', 'Ion']:
            out[name] = pd.to_numeric(df_raw[name], errors='coerce').astype(float)
        elif name.startswith('SW_'):
            val = name.replace('SW_', '')
            out[name] = (df_raw['SW'].astype(str) == val).astype(float)
        elif name.startswith('Oil_'):
            val = name.replace('Oil_', '')
            out[name] = (df_raw['Oil'].astype(str) == val).astype(float)
        elif name.startswith('SO_'):
            val = name.replace('SO_', '')
            out[name] = (df_raw['SO'].astype(str) == val).astype(float)
        else:
            raise ValueError(f'Unknown SHAP feature name: {name}')
    return out[shap_feature_names].astype(float)

def load_shap_payload_json(path: str) -> Dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    oh_names = payload['onehot_detail']['feature_names_onehot']
    phi_dN = np.asarray(payload['onehot_detail']['phi_mean_onehot']['data'], dtype=float)
    X_raw = payload['history']['X']['data']
    y = np.asarray(payload['history']['y']['data'], dtype=float)
    df_raw = pd.DataFrame(X_raw, columns=X_COLS_RAW)
    df_raw = clean_candidate_df(df_raw)
    X_oh_df = encode_df_like_shap_json(df_raw, oh_names)
    X_oh = X_oh_df.values
    if list(X_oh_df.columns) != list(oh_names):
        print('[WARN] Encoded columns are not identical to SHAP feature_names_onehot.')
        print('[WARN] Encoded columns:', list(X_oh_df.columns))
        print('[WARN] SHAP columns:', list(oh_names))
    assert X_oh.shape[1] == phi_dN.shape[0], f'dim mismatch X_oh={X_oh.shape}, phi={phi_dN.shape}, X columns={list(X_oh_df.columns)}, SHAP columns={list(oh_names)}'
    return {'feature_names_onehot': oh_names, 'history_raw_df': df_raw, 'history_onehot': X_oh, 'history_onehot_df': X_oh_df, 'y': y, 'phi_dN': phi_dN, 'payload': payload}

def uniform_discrete_prior() -> Dict[str, Dict[str, float]]:
    variable_values = {'SW': CATS_SW, 'Rwater': VALS_RWATER, 'ROil': VALS_ROIL, 'Oil': CATS_OIL, 'SO': CATS_SO, 'Ion': VALS_ION}
    prior = {}
    for (var, values) in variable_values.items():
        w = np.ones(len(values), dtype=float) / len(values)
        prior[var] = {_val_key(v): float(wj) for (v, wj) in zip(values, w)}
    return prior

def build_prior_from_shap_sign_only_discrete(shap_json_path: str, *, problem: Literal['max', 'min']='max', shap_sign_eps: float=1e-06, min_positive_dims_total: int=6, smooth: float=1e-06) -> Tuple[Dict[str, Dict[str, float]], Dict]:
    """
    Build a fully discrete prior from SHAP signs.

    Rules retained from original template:
      - no topk / topq
      - no argsort ranking
      - no use of y for selecting samples
      - only SHAP positive/negative sign rules
      - eps -> 0 relaxation allowed
      - min_positive_dims relaxation allowed
    """
    if not Path(shap_json_path).exists():
        prior = uniform_discrete_prior()
        debug = {'fallback': 'shap_json_missing_uniform_discrete_prior', 'path': str(shap_json_path), 'M': 0, 'prior_weights': prior}
        return (prior, debug)
    pack = load_shap_payload_json(shap_json_path)
    names = pack['feature_names_onehot']
    phi_dN = np.asarray(pack['phi_dN'], dtype=float)
    df_raw = pack['history_raw_df']
    N = len(df_raw)
    idx = {n: i for (i, n) in enumerate(names)}
    variable_values = {'SW': CATS_SW, 'Rwater': VALS_RWATER, 'ROil': VALS_ROIL, 'Oil': CATS_OIL, 'SO': CATS_SO, 'Ion': VALS_ION}

    def col_name(var: str, val) -> str:
        if var in ['Rwater', 'ROil', 'Ion']:
            return var
        return f'{var}_{val}'
    active_indices = []
    active_values = []
    for i in range(N):
        row = df_raw.iloc[i]
        vals_i = {'SW': str(row['SW']), 'Rwater': float(row['Rwater']), 'ROil': float(row['ROil']), 'Oil': str(row['Oil']), 'SO': str(row['SO']), 'Ion': float(row['Ion'])}
        idx_i = []
        val_i = {}
        for (var, val) in vals_i.items():
            cname = col_name(var, val)
            if cname not in idx:
                raise KeyError(f'Cannot find active one-hot column `{cname}` in SHAP feature names. Check one-hot naming consistency. Available examples: {names[:10]} ...')
            idx_i.append(idx[cname])
            val_i[var] = val
        active_indices.append(idx_i)
        active_values.append(val_i)
    active_phi = np.zeros((N, 6), dtype=float)
    for i in range(N):
        active_phi[i, :] = phi_dN[active_indices[i], i]

    def make_mask(eps: float, min_dims: int) -> np.ndarray:
        if problem == 'max':
            return (active_phi > eps).sum(axis=1) >= int(min_dims)
        return (active_phi < -eps).sum(axis=1) >= int(min_dims)
    tried = []
    mask = make_mask(shap_sign_eps, min_positive_dims_total)
    tried.append(('eps', shap_sign_eps, 'min_dims', min_positive_dims_total, 'M', int(mask.sum())))
    if mask.sum() == 0:
        mask = make_mask(0.0, min_positive_dims_total)
        tried.append(('eps', 0.0, 'min_dims', min_positive_dims_total, 'M', int(mask.sum())))
    if mask.sum() == 0:
        for md in range(min_positive_dims_total - 1, 0, -1):
            mask = make_mask(0.0, md)
            tried.append(('eps', 0.0, 'min_dims', md, 'M', int(mask.sum())))
            if mask.sum() > 0:
                break
    idx_hit = np.where(mask)[0].astype(int)
    M = int(idx_hit.size)
    if M == 0:
        prior = uniform_discrete_prior()
        debug = {'fallback': 'no_sign_hit_uniform_discrete_prior', 'M': 0, 'tried': tried, 'prior_weights': prior}
        return (prior, debug)
    alpha = np.abs(active_phi[idx_hit]).sum(axis=1).astype(float)
    if not np.isfinite(alpha).all() or float(alpha.sum()) <= 1e-12:
        alpha = np.ones_like(alpha, dtype=float)
    alpha = alpha / (alpha.sum() + 1e-12)
    prior_weights = {}
    for (var, values) in variable_values.items():
        score = np.zeros(len(values), dtype=float)
        for (local_k, sample_i) in enumerate(idx_hit):
            val = active_values[sample_i][var]
            for (j, candidate_val) in enumerate(values):
                if var in ['Rwater', 'ROil', 'Ion']:
                    same = np.isclose(float(val), float(candidate_val))
                else:
                    same = str(val) == str(candidate_val)
                if same:
                    score[j] += float(alpha[local_k])
        score = score + smooth
        score = score / (score.sum() + 1e-12)
        prior_weights[var] = {_val_key(v): float(wj) for (v, wj) in zip(values, score)}
    debug = {'M': M, 'tried': tried, 'prior_weights': prior_weights, 'active_phi_hit_mean': active_phi[idx_hit].mean(axis=0).tolist(), 'active_phi_hit_abs_mean': np.abs(active_phi[idx_hit]).mean(axis=0).tolist()}
    return (prior_weights, debug)
