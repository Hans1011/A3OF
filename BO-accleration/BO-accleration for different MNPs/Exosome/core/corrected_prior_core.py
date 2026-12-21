"""Shared, name-aligned log-space prior for all three tasks."""
import math
import torch

VERSION = 'named_raw_scaled_logadd_beta_over_actual_bo_iteration_squared_v1'

def iteration(n_observed, n_initial=3):
    if n_observed < n_initial:
        raise ValueError('BO acquisition requires completed initialization')
    return n_observed - n_initial + 1

def layout(columns, levels, categorical):
    columns = list(columns)
    expected = [f'{key}_{v}' for key in categorical for v in levels[key]]
    expected += [key for key in levels if key not in categorical]
    if len(columns) != len(set(columns)) or set(columns) != set(expected):
        raise RuntimeError('Prior columns differ from model input: '+repr(columns))
    return {key: ([columns.index(f'{key}_{v}') for v in values] if key in categorical else columns.index(key)) for key,values in levels.items()}

def prior_values(X, weights, levels, categorical, columns, tau, token):
    indices = layout(columns, levels, categorical)
    if X.shape[-1] != len(columns):
        raise RuntimeError('Prior input dimension mismatch')
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be positive and finite')
    flat = X.reshape(-1, X.shape[-1])
    answer = flat.new_ones(len(flat))
    for key, values in levels.items():
        w = flat.new_tensor([float(weights[key][token(v)]) for v in values])
        if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise RuntimeError('Invalid prior weight: '+key)
        w = w/(w.sum()+1e-12)
        if key in categorical:
            logits = flat[:, indices[key]] / tau
        else:
            lo, hi = float(min(values)), float(max(values))
            raw = flat[:, indices[key]]
            centers = flat.new_tensor(values)
            if hi > lo:
                x = (raw-lo)/(hi-lo)
                centers = (centers-lo)/(hi-lo)
            else:
                x = torch.zeros_like(raw);centers = torch.zeros_like(centers)
            logits = -((x[:,None]-centers[None,:])**2)/(2*tau*tau)
        component = (torch.softmax(logits, dim=-1)*w).sum(dim=-1).clamp_min(1e-12)*len(values)
        answer = answer*component
    answer = answer.clamp_min(1e-12)
    if not torch.isfinite(answer).all():
        raise RuntimeError('Nonfinite prior value')
    return answer.reshape(*X.shape[:-1])

def combine(log_ei, prior, beta, t):
    if t < 1 or not math.isfinite(beta) or beta < 0:
        raise ValueError('Invalid beta or BO iteration')
    if beta == 0:
        return log_ei
    if prior.shape != log_ei.shape or not torch.isfinite(prior).all() or (prior <= 0).any():
        raise RuntimeError('Invalid prior shape or values')
    return log_ei + (beta/(t*t))*prior.log()

def install(ns, levels, categorical, n_observed, beta=2.0, n_initial=3):
    """Override only the prior/acquisition glue, leaving source GP/domain intact."""
    t = iteration(n_observed, n_initial)
    cls = ns['qLogEI_PiBO']
    base_class = ns['logei'].qLogExpectedImprovement
    audit = {'version':VERSION,'beta':beta,'bo_iteration':t,'prior_exponent':beta/(t*t),
             'n_observed':n_observed,'n_initial':n_initial,'forward_calls':0,'pi_calls':0,
             'construction_iterations':[],'columns':None,'layout':None,'prior_range':None,
             'base_range':None,'combined_range':None}
    def forward(self, X):
        base = base_class.forward(self, X)
        audit['forward_calls'] += 1
        if self.current_iter != t or self.beta != beta:
            raise RuntimeError('Runtime prior iteration or strength mismatch')
        if beta == 0:return base
        pi = self._reduce_pi(self.pi_fn(X), base).to(base).clamp_min(1e-12)
        value = combine(base, pi, beta, t)
        if not torch.isfinite(value).all():raise RuntimeError('Nonfinite acquisition score')
        for field,v in [('prior_range',pi),('base_range',base),('combined_range',value)]:
            span=[float(v.detach().min().cpu()),float(v.detach().max().cpu())]
            old=audit[field];audit[field]=span if old is None else [min(old[0],span[0]),max(old[1],span[1])]
        return value
    cls.forward=forward
    old_get=ns['_old_get_acqfs']
    custom_type=ns['qLogEIWithPiBO_API']
    def get_acqfs(self, n):
        if not isinstance(self.acquisition_function, custom_type):return old_get(self,n)
        if len(self.experiments) != n_observed:
            raise RuntimeError('Fit size differs from observed count for this run')
        if float(self.acquisition_function.beta) != beta:
            raise RuntimeError('Acquisition beta differs from shared configuration')
        columns=list(self.domain.inputs.transform(self.experiments[ns['X_COLS_RAW']].iloc[:1],self.input_preprocessing_specs).columns)
        audit['columns']=columns;audit['layout']=layout(columns,levels,categorical)
        pack=ns['GLOBAL_PIBO_REGISTRY'].get(id(self.acquisition_function))
        if pack is None:raise RuntimeError('No registered prior found')
        weights,tau,_obsolete_layout=pack
        def pi_fn(X):
            audit['pi_calls']+=1
            return prior_values(X,weights,levels,categorical,columns,float(tau),ns['_val_key'])
        X_train,X_pending=self.get_acqf_input_tensors()
        objective,constraints,etas=self._get_objective_and_constraints()
        from botorch.sampling.normal import SobolQMCNormalSampler
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([self.acquisition_function.n_mc_samples]))
        audit['construction_iterations'].append(t)
        return [cls(model=self.model,best_f=ns['_best_f_maximize'](self),sampler=sampler,
                    objective=objective,X_pending=X_pending,constraints=constraints,
                    eta=torch.as_tensor(etas,**ns['tkwargs']),pi_fn=pi_fn,beta=beta,
                    current_iter=t,reduce=self.acquisition_function.reduce)]
    ns['SoboStrategy']._get_acqfs=get_acqfs
    return audit
