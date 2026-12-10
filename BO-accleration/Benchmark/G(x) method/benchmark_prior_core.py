"""Named-column GMM/category priors and log-space beta/t BO acquisition."""
import math
from typing import Annotated, Literal
import numpy as np
import torch
from pydantic import Field
from bofire.data_models.acquisition_functions.api import qLogEI as BaseLogEIModel
from bofire.data_models.types import IntPowerOfTwo
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

REGISTRY = {}

def combine(log_ei, prior, beta, t):
    if t < 1 or beta < 0 or not math.isfinite(beta):raise ValueError('Invalid beta or BO iteration')
    if prior.shape != log_ei.shape or not torch.isfinite(prior).all() or (prior <= 0).any():
        raise ValueError('Prior shape/value mismatch')
    return log_ei if beta == 0 else log_ei + (beta / t) * prior.log()

def indices(columns, required):
    if len(columns)!=len(set(columns)):raise ValueError('Duplicate transformed columns')
    missing=set(required)-set(columns)
    if missing:raise ValueError('Missing transformed input columns: '+repr(missing))
    return [columns.index(k) for k in required]

def continuous_prior(X, columns, names, mus, ells, weights, bounds=None, peak_scale=False):
    x=X[...,indices(columns,names)]
    if bounds is not None:
        b=x.new_tensor(bounds);width=b[:,1]-b[:,0]
        if (width<=0).any():raise ValueError('Invalid GMM bounds')
        # Chemical GMM centers/widths were fitted in [0,1]; BoFire exposes raw units here.
        x=(x-b[:,0])/(width+1e-12)
    mu=x.new_tensor(mus);ell=x.new_tensor(ells);w=x.new_tensor(weights)
    if mu.ndim!=2 or mu.shape!=ell.shape or mu.shape[1]!=len(names) or len(w)!=len(mu):
        raise ValueError('GMM parameter dimensions differ from named inputs')
    if (ell<=0).any() or (w<0).any() or not torch.isfinite(mu).all() or not torch.isfinite(ell).all() or not torch.isfinite(w).all() or w.sum()<=0:
        raise ValueError('Invalid GMM parameters')
    w=w/(w.sum()+1e-12)
    values=(torch.exp(-0.5*(((x.unsqueeze(-2)-mu)/(ell+1e-12))**2).sum(-1))*w).sum(-1)
    if peak_scale:values=values*len(mu)
    return values.clamp_min(1e-12)

def categorical_prior(X, columns, key, categories, weights, tau=.05):
    if tau<=0 or not math.isfinite(tau):raise ValueError('Invalid categorical softmax temperature')
    cols=[key+'_'+str(v) for v in categories]
    logits=X[...,indices(columns,cols)]/tau
    w=X.new_tensor(weights)
    if w.shape!=(len(categories),) or not torch.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Invalid category weights')
    w=w/(w.sum()+1e-12)
    return ((torch.softmax(logits,-1)*w).sum(-1)*len(categories)).clamp_min(1e-12)

def register_prior(acq_model, *, continuous_names, mus, ells, weights, bounds=None,
                   category_key=None, categories=None, category_weights=None,tau=.05,peak_scale=False):
    REGISTRY[id(acq_model)]=dict(continuous_names=list(continuous_names),mus=mus,ells=ells,weights=weights,
        bounds=bounds,category_key=category_key,categories=categories,category_weights=category_weights,tau=tau,peak_scale=peak_scale)

def prior_values(X, columns, pack):
    value=continuous_prior(X,columns,pack['continuous_names'],pack['mus'],pack['ells'],pack['weights'],pack['bounds'],pack['peak_scale'])
    if pack['category_key'] is not None:
        value=value*categorical_prior(X,columns,pack['category_key'],pack['categories'],pack['category_weights'],pack['tau'])
    return value.clamp_min(1e-12)

class qLogEIWithPiBO(BaseLogEIModel):
    type: Literal['qLogEIWithPiBO']='qLogEIWithPiBO'
    n_mc_samples: IntPowerOfTwo=512
    beta: Annotated[float,Field(ge=0)]=2.
    reduce: Literal['max','mean']='max'

class AlignedLogEI(qLogExpectedImprovement):
    def __init__(self,*args,pi_fn,beta,current_iter,reduce='max',**kwargs):
        super().__init__(*args,**kwargs);self.pi_fn=pi_fn;self.beta=float(beta);self.current_iter=int(current_iter);self.reduce=reduce
    def forward(self,X):
        base=super().forward(X)
        if self.beta==0:return base
        # Continuous benchmark optimization needs the gradient of both EI and the prior.
        prior=self.pi_fn(X).to(base)
        if prior.ndim==base.ndim+1:
            prior=prior.mean(-1) if self.reduce=='mean' else prior.max(-1).values
        return combine(base,prior,self.beta,self.current_iter)

def install_pibo():
    import bofire.data_models.acquisition_functions.api as api
    import bofire.data_models.acquisition_functions.acquisition_function as dm
    from bofire.strategies.predictives.sobo import SoboStrategy
    from bofire.utils.torch_tools import tkwargs
    api.qLogEIWithPiBO=dm.qLogEIWithPiBO=qLogEIWithPiBO
    if getattr(SoboStrategy,'_a3of_named_beta_over_t',False):return qLogEIWithPiBO
    original=SoboStrategy._get_acqfs
    def get_acqfs(self,n):
        af=self.acquisition_function
        if not isinstance(af,qLogEIWithPiBO):return original(self,n)
        pack=REGISTRY.get(id(af))
        if pack is None:raise RuntimeError('No prior registered for this acquisition model')
        if not hasattr(self,'_pibo_n_initial'):raise RuntimeError('Freeze _pibo_n_initial when initializing this BO run')
        t=len(self.experiments)-int(self._pibo_n_initial)+1
        if t<1:raise ValueError('Initial observations are incomplete')
        objective,constraints,etas=self._get_objective_and_constraints()
        if constraints:raise NotImplementedError('These benchmark priors support single unconstrained objectives')
        transformed=self.domain.inputs.transform(self.experiments,self.input_preprocessing_specs)
        columns=list(transformed.columns)
        target=self.domain.outputs.get_keys()[0]
        Y=torch.as_tensor(self.experiments[[target]].to_numpy(dtype=float),**tkwargs)
        # EI always maximizes its objective; MinimizeObjective maps raw y to -y.
        best_f=objective(Y).max()
        acq=AlignedLogEI(model=self.model,best_f=best_f,objective=objective,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([af.n_mc_samples]),seed=int(self.seed)),
            pi_fn=lambda X:prior_values(X,columns,pack),beta=af.beta,current_iter=t,reduce=af.reduce)
        self._pibo_audit={'columns':columns,'continuous_names':pack['continuous_names'],'bo_iteration':t,
            'prior_exponent':float(af.beta)/t,'formula':'qLogEI + (beta/t)*log(G)','seed':int(self.seed),'best_f_objective_space':float(best_f)}
        return [acq]
    SoboStrategy._get_acqfs=get_acqfs;SoboStrategy._a3of_named_beta_over_t=True
    return qLogEIWithPiBO
