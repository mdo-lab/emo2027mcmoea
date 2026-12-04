import os
import inspect
import numpy as np
from pymoo.core.problem import Problem
from mcmop.mcwb_pf_tools import load_pf, save_pf, select_by_ref_vector, select_by_max_min_distance

class MOMCProblem(Problem):
    def __init__(self, concepts=None):
        if concepts is None:
            raise ValueError("Problems must be set.")
        
        if type(concepts) is list:
            self._concepts = {f"{str(p.__class__.__name__)}__{i}": {'prob_fn': p} for i,p in enumerate(concepts)}
        elif type(concepts) is dict:
            self._concepts = {k: {'prob_fn': v} for k,v in concepts.items()}
        else:
            raise ValueError("Problems must be defined as a list or dictionary.")
          
        self.base_n_var = max([self[concept]['prob_fn'].n_var for concept in self]) + 1
        self.base_n_constr = max([self[concept]['prob_fn'].n_constr for concept in self])
                
        # update the lower and upper bounds
        for concept in self:
            self[concept]['lb'] = self[concept]['prob_fn'].xl
            self[concept]['ub'] = self[concept]['prob_fn'].xu
            
        super().__init__(n_var=self.base_n_var, n_obj=2, n_constr=self.base_n_constr, lb=0, ub=1)

    def __getitem__(self, key):
        return self._concepts[key]
    
    def __iter__(self):
        return iter(self._concepts)
    
    def __len__(self):
        return len(self._concepts)
    
    def keys(self):
        return self._concepts.keys()
    
    def scale_vars(self, concept, x):
        return (x - self[concept]['lb']) / (self[concept]['ub'] - self[concept]['lb'])
    
    def descale_vars(self, concept, x):
        return x * (self[concept]['ub'] - self[concept]['lb']) + self[concept]['lb']
    
    def _convert_to_concept_x(self, concept, x):
        x_concept = np.nan * np.ones((x.shape[0], self.base_n_var))
        x_concept[:,:self[concept]['prob_fn'].n_var] = x
        x_concept[:,-1] = list(self.keys()).index(concept)
        return x_concept

    def _evaluate_concept(self, concept, x, out, *args, **kwargs):
        converted_x = self._convert_to_concept_x(concept, x)
        self._evaluate(converted_x, out, *args, **kwargs)

    def _evaluate(self, x, out, *args, descale_vars=True, **kwargs):
        out['F'] = np.nan * np.ones((x.shape[0], self.n_obj))
        out['G'] = np.nan * np.ones((x.shape[0], self.n_constr))
        
        for c,concept in enumerate(self):
            concept_ids = np.where(x[:,-1] == c)[0]
            if len(concept_ids) == 0:
                continue
            X_c = x[concept_ids,:self[concept]['prob_fn'].n_var]
            # scale the variables from [0,1] to the concept's bounds
            if descale_vars:
                X_c = self.descale_vars(concept, X_c)
            out_c = {}
            self[concept]['prob_fn']._evaluate(X_c, out_c)
            out['F'][concept_ids] = out_c['F'] 
            out['G'][concept_ids] = out_c['G']
            
    def _calc_pareto_front(self, n_pareto_points=500, return_pareto_set=False):
        class_path = inspect.getfile(self.__class__)
        dir_path = os.path.dirname(class_path)
        pf_file = os.path.join(dir_path, 'pf_files', f"{self.__class__.__name__}.pf")
        F, X = None, None
        if os.path.exists(pf_file):
            F,X = load_pf(pf_file)
        
        save_pareto_file = False
        if F is None or F.shape[0] < n_pareto_points:
            print(f"Matching Pareto front file {pf_file} not found")      
        
        if F.shape[0] > n_pareto_points:
            pf_ids = select_by_ref_vector(F, n_pareto_points)
            if len(pf_ids) < n_pareto_points:
                print(f"Only selected {len(pf_ids)} solutions by reference vector, filling rest by max min distance")
                pf_ids = select_by_max_min_distance(F, n_points=n_pareto_points, preselected=pf_ids)
            F = F[pf_ids]
            X = X[pf_ids]
            sorted_ids = np.argsort(F[:,0])
            F = F[sorted_ids]
            X = X[sorted_ids]
        
        if save_pareto_file:
            save_pf(pf_file, F, X)
        
        if return_pareto_set:
            return F,X
        return F        
        
        