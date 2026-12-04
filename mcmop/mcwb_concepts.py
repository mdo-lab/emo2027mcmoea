import os
import inspect
import numpy as np
import pymoo.gradient.toolbox as anp
from pymoo.core.problem import Problem

from mcmop.mcwb_pf_tools import select_by_ref_vector, select_by_max_min_distance, load_pf

'''
Individual concept definitions for the multi-concept welded beam problem.

See README.md for more information.
'''

class MCWB_Base(Problem):
    # COMMON CONSTANTS (UPDATED SI UNITS)
    P = 30000 # load [N]
    L = 0.5 # length of beam [m]
    E = 200e9  # Youngs modulus [Pa]
    tau_max = 95e6 # maximum shear stress of weld [Pa] 
    sigma_max = 200e6 # maximum normal stress [Pa]
    
    C_w = 209600 # Welding cost factor (labour and consumables) [$/m^3]
    steel_cost = 0.7 # Price of HRC steel in 2024 [$/kg]
    steel_density = 7850 # Steel density [kg/m^3]
    C_b = steel_cost * steel_density # beam material cost factor [$/m^3]

    a_min = 0.005 # Min weld height [m]
    l_min = 0.01 # Min weld length [m]
    l_max = 0.3 # Max weld length [m]
    h_min = 0.01 # Min beam height [m]
    b_min = 0.01 # Min beam width [m]
    
    def __init__(self, n_var=None, xl=None, xu=None, n_constr=None):
        if n_var is not None and xl is not None and xu is not None and n_constr is not None:        
            super().__init__(n_var=n_var, n_obj=2, n_constr=n_constr, vtype=float)
            self.xl = xl
            self.xu = xu

    def _evaluate(self, x, out, *args, **kwargs):
        a = x[:, 0]
        l = x[:, 1]
        h = x[:, 2]
        
        # cost of beam and welding
        A = self.calculate_cross_sectional_area(x)
        weld_cost = (self.C_w) * a **2 * l 
        beam_cost = self.C_b * A * (self.L + l)
        f1 = weld_cost + beam_cost
        
        # deflection of the beam (cantilevered from end of weld with point load at end)
        Ix = self.calculate_moment_of_inertia(x)
        f2 = self.P * (self.L) ** 3 / (3 * self.E * Ix)
        
        # polar moment of inertia for weld group
        J = 2 * (anp.sqrt(2)/2 * a * l * (l ** 2 / 12 + ((a + h) / 2) ** 2))
        
        # effective radius
        R = anp.sqrt((l ** 2 / 4) + ((h + a) / 2) ** 2)
        
        # bending moment at weld
        M = self.P * (self.L + l / 2)

        # primary shear stress on weld due to primary load
        tau_1 = self.P / (anp.sqrt(2) * a * l)
        
        # secondary torsional stress on weld
        tau_2 = M * R / J
        
        # combined shear stress
        cos_theta = l / (2 * R)
        tau = anp.sqrt(tau_1 ** 2 + (2 * tau_1 * tau_2 * cos_theta) + tau_2 ** 2)
        
        # bar bending stress
        sigma_x = self.P * self.L * h / (2 * Ix)
        
        # critical buckling load of a column
        K = 2 # cantilevered beam
        P_c = (anp.pi ** 2 * self.E * Ix) / (K * self.L) ** 2
        
        # shear stress constraint
        g1 = (1 / self.tau_max) * (tau - self.tau_max)
        
        # normal stress constraint
        g2 = (1 / self.sigma_max) * (sigma_x - self.sigma_max)
        
        # buckling constraint
        g3 = (1 / self.P) * (self.P - P_c)
        
        # weld geometry constraint
        g4 = self.calculate_weld_geometric_constraint(x)
        
        geometric_constraints = self.calculate_cross_section_geometric_constraint(x)
        # g5,g6,g7 = self.calculate_cross_section_geometric_constraint(x)

        out["F"] = anp.column_stack([f1, f2])
        out["G"] = anp.column_stack([g1, g2, g3, g4] + geometric_constraints)
                

    def _calc_pareto_front(self, n_pareto_points=500, return_pareto_set=False):
        classfile_path = inspect.getfile(self.__class__)
        dir_path = os.path.dirname(classfile_path)
        
        pf_file = os.path.join(dir_path,'pf_files', f"{self.__class__.__name__}.pf")
        if not os.path.exists(pf_file):
            raise FileNotFoundError(f"Approximated Pareto front file {pf_file} not found.")
        F,X = load_pf(pf_file)
        
        if F.shape[0] > n_pareto_points:
            sparse_ids = select_by_ref_vector(F, n_pareto_points)
            if len(sparse_ids) < n_pareto_points:
                sparse_ids = select_by_max_min_distance(F, n_points=n_pareto_points, preselected=sparse_ids)
            F = F[sparse_ids]
            X = X[sparse_ids]
            sorted_ids = np.argsort(F[:,0])
            F = F[sorted_ids]
            X = X[sorted_ids]
        
        if return_pareto_set:
            return F, X
        return F

    def calculate_moment_of_inertia(self, x):
        raise NotImplementedError("Subclasses should implement this method.")
    
    def calculate_distance_to_centroid(self, x):
        raise NotImplementedError("Subclasses should implement this method.")
    
    def calculate_cross_sectional_area(self, x):
        raise NotImplementedError("Subclasses should implement this method.")

    def calculate_weld_geometric_constraint(self, x):
        raise NotImplementedError("Subclasses should implement this method.")
    
    def calculate_cross_section_geometric_constraint(self, x):
        raise NotImplementedError("Subclasses should implement this method.")


class MCWB_SolidRectangular(MCWB_Base):
    name_ = "SolidRectangular"
    a_max = 0.15 # Max weld height [m] (originally 5 in)
    b_max = 0.15 # Max beam width [m] (originally 5 in)
    h_max = 0.3 # Max beam height [m] (originally 10 in)
    
    def __init__(self, dummy_constraints=False, **kwargs):
        # 4 decision variables: height of weld, length of weld, height of beam, width of beam
        super().__init__(
            n_var=4,
            n_constr=7 if dummy_constraints else 4,
            xl=anp.array([self.a_min, self.l_min, self.h_min, self.b_min]), 
            xu=anp.array([self.a_max, self.l_max, self.h_max, self.b_max])
            )
        self.dummy_constraints = dummy_constraints

    def calculate_moment_of_inertia(self, x):
        h = x[:, 2] # height of beam
        b = x[:, 3] # width of beam
        Ix = (b * h ** 3) / 12
        return Ix

    def calculate_cross_sectional_area(self, x):
        h = x[:, 2]
        b = x[:, 3]
        return h * b
    
    def calculate_weld_geometric_constraint(self, x):
        a = x[:, 0]
        b = x[:, 3]
        delta_a = self.a_max - self.a_min
        
        normalised_violation = (a - b) / delta_a
        
        return normalised_violation
    
    def calculate_cross_section_geometric_constraint(self, x):
        if self.dummy_constraints:
            return [anp.zeros(x.shape[0]),anp.zeros(x.shape[0]),anp.zeros(x.shape[0])]
        else:
            return []


class MCWB_HollowRectangular(MCWB_Base):
    name_ = "HollowRectangular"
    a_max = 0.15 # Max weld height [m] 
    b_max = 0.15 # Max beam width [m] 
    h_max = 0.3 # Max beam height [m] 
    t_min = 0.01 # Min wall thickness [m] 
    t_max = 0.03 # Max wall thickness [m] 
    
    def __init__(self, dummy_constraints=False, **kwargs):
        # 5 decision variables: height of weld, length of weld, outer height of beam, outer width of beam, wall thickness
        super().__init__(
            n_var=5,
            n_constr=7 if dummy_constraints else 6,
            xl=anp.array([self.a_min, self.l_min, self.h_min, self.b_min, self.t_min]), 
            xu=anp.array([self.a_max, self.l_max, self.h_max, self.b_max, self.t_max])
            )
        self.dummy_constraints = dummy_constraints
        
    def calculate_moment_of_inertia(self, x):
        h = x[:, 2] # outer height of beam
        b = x[:, 3] # outer width of beam
        t = x[:, 4] # wall thickness

        h_inner = h - 2 * t # inner height, after removing wall thickness top and bottom
        b_inner = b - 2 * t # inner width, after removing wall thickness both sides

        Ix_outer = (b * h ** 3) / 12 # moment of inertia of outer rectangle
        Ix_inner = (b_inner * h_inner ** 3) / 12 # moment of inertia of inner (hollow) rectangle

        Ix = Ix_outer - Ix_inner

        return Ix

    def calculate_cross_sectional_area(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]

        h_inner = h - 2 * t
        b_inner = b - 2 * t

        return (b * h) - (b_inner * h_inner)

    def calculate_weld_geometric_constraint(self, x):
        a = x[:, 0]
        b = x[:, 3]
        delta_a = self.a_max - self.a_min
        
        normalised_violation = (a - b) / delta_a
        
        return normalised_violation

    def calculate_cross_section_geometric_constraint(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]
        delta_t = self.t_max - self.t_min
        
        normalised_height_constraint = (t - h / 2) / delta_t
        normalised_width_constraint = (t - b / 2) / delta_t
        
        if self.dummy_constraints:
            return [normalised_height_constraint, normalised_width_constraint, anp.zeros(x.shape[0])]
        else:
            return [normalised_height_constraint, normalised_width_constraint]


class MCWB_EquilateralTBeam(MCWB_Base):
    name_ = "EquilateralTBeam"
    h_max = 0.25 # Max beam height [m]
    t_min = 0.005 # Min wall thickness [m]
    t_max = 0.25 # Max wall thickness [m]
    a_max = 0.25 # Max weld height [m]
    
    # T-beam cross section, width the same as height, and oriented with web perpendicular to wall
    def __init__(self, dummy_constraints=False, **kwargs):
        # 4 decision variables: height of weld, length of weld, height/width of beam, thickness of flange/web
        super().__init__(
            n_var=4,
            n_constr=7 if dummy_constraints else 5,
            xl=anp.array([self.a_min, self.l_min, self.h_min, self.t_min]), 
            xu=anp.array([self.a_max, self.l_max, self.h_max, self.t_max]),
            )
        self.dummy_constraints = dummy_constraints
        
    def calculate_moment_of_inertia(self, x):
        h = x[:, 2] # overall height of beam (= flange height, section rotated 90 deg: flange vertical/parallel to wall, web horizontal/perpendicular to wall)
        t = x[:, 3] # thickness of flange/web

        # section is symmetric about the horizontal (x) axis, so each piece's own centroid already lies on the overall centroidal axis -> no parallel-axis term needed
        Ix_1 = t * h ** 3 / 12 # moment of inertia of the flange (t wide, h tall, parallel to wall)
        Ix_2 = (h-t) * t ** 3 / 12 # moment of inertia of the web ((h-t) long, t thick, perpendicular to wall)

        Ix = Ix_1 + Ix_2
                
        return Ix

    def calculate_cross_sectional_area(self, x):
        h = x[:, 2]
        t = x[:, 3]
        
        return t * h + (h-t) * t
    
    def calculate_weld_geometric_constraint(self, x):
        a = x[:, 0]
        t = x[:, 3]
        delta_a = self.a_max - self.a_min
        
        # because beam is oriented with flange parallel to wall, weld must be shorter than flange thickness
        normalised_violation = (a - t) / delta_a
        
        return normalised_violation
    
    def calculate_cross_section_geometric_constraint(self, x):
        h = x[:, 2]
        t = x[:, 3]
        delta_t = self.t_max - self.t_min
        
        normalised_height_constraint = (t - h) / delta_t
        
        if self.dummy_constraints:
            return [normalised_height_constraint, anp.zeros(x.shape[0]), anp.zeros(x.shape[0])]
        else:
            return [normalised_height_constraint]
            

class MCWB_SquareChannel(MCWB_Base):
    name_ = "SquareChannel"
    a_max = 0.15 # Max weld height [m]
    b_max = 0.15 # Max beam width [m]
    h_max = 0.25 # Max beam height [m]
    t_min = 0.0075 # Min wall thickness [m]
    t_max = 0.03 # Max wall thickness [m]
    
    def __init__(self, dummy_constraints=False, **kwargs):
        # 6 decision variables: height of weld, length of weld, height of beam, width of beam, thickness of web, thickness of flange
        super().__init__(
            n_var=6,
            n_constr=7 if dummy_constraints else 6,
            xl=anp.array([self.a_min, self.l_min, self.h_min, self.b_min, self.t_min, self.t_min]), 
            xu=anp.array([self.a_max, self.l_max, self.h_max, self.b_max, self.t_max, self.t_max])
            )
        self.dummy_constraints = dummy_constraints
        
    def calculate_moment_of_inertia(self, x):
        h = x[:, 2] # height of beam
        b = x[:, 3] # width of beam
        t = x[:, 4] # thickness of web
        u = x[:, 5] # thickness of flange

        h_inner = h - 2 * u # inner height, after removing flange thickness top and bottom
        b_inner = b - t # inner width, after removing web thickness (channel open on one side)

        Ix_outer = (b * h ** 3) / 12 # moment of inertia of outer rectangle
        Ix_inner = (b_inner * h_inner ** 3) / 12 # moment of inertia of removed (hollow) rectangle

        Ix = Ix_outer - Ix_inner

        return Ix

    def calculate_cross_sectional_area(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]
        u = x[:, 5]

        h_inner = h - 2 * u
        b_inner = b - t

        return h * b - b_inner * h_inner

    def calculate_weld_geometric_constraint(self, x):
        a = x[:, 0]
        b = x[:, 3]
        delta_a = self.a_max - self.a_min
        
        normalised_violation = (a - b) / delta_a
        
        return normalised_violation

    def calculate_cross_section_geometric_constraint(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]
        u = x[:, 5]
        delta_t = self.t_max - self.t_min
        
        normalised_height_constraint = (u - h / 2) / delta_t
        normalised_width_constraint = (t - b) / delta_t
        
        if self.dummy_constraints:
            return [normalised_height_constraint, normalised_width_constraint, anp.zeros(x.shape[0])]
        else:
            return [normalised_height_constraint, normalised_width_constraint]
        
    
class MCWB_TaperedChannel(MCWB_Base):
    name_ = "TaperedChannel"
    a_max = 0.15 # Max weld height [m]
    b_max = 0.15 # Max beam width [m]
    h_max = 0.2 # Max beam height [m]
    t_min = 0.01 # Min wall thickness [m]
    t_max = 0.03 # Max wall thickness [m]
    max_taper_multiplier = 2 # Multiplier for maximum inner flange thickness
    def __init__(self, **kwargs):
        # 7 decision variables: height of weld, length of weld, height of beam, width of beam, thickness of web, thickness of flange (outer), thickness of flange (inner)
        super().__init__(
            n_var=7,
            n_constr=7,
            xl=anp.array([self.a_min, self.l_min, self.h_min, self.b_min, self.t_min, self.t_min, self.t_min]), 
            xu=anp.array([self.a_max, self.l_max, self.h_max, self.b_max, self.t_max, self.max_taper_multiplier * self.t_max, self.t_max])
            )

    def calculate_moment_of_inertia(self, x):
        h = x[:, 2] # height of beam
        b = x[:, 3] # width of beam
        t = x[:, 4] # thickness of web
        u = x[:, 5] # thickness of flange at outer (tip) edge - thinner
        v = x[:, 6] # thickness of flange at inner (web) edge - thicker

        flange_to_flange_outer = h - 2 * u # gap between flange inner faces at the outer/tip edge
        flange_to_flange_inner = h - 2 * v # gap between flange inner faces at the inner/web edge

        Ix_rectangle = (b * h ** 3) / 12 # moment of inertia of full outer rectangle
        # (X**4 - Y**4)/(X - Y) expanded to X**3 + X**2*Y + X*Y**2 + Y**3: algebraically
        # identical but removes the 0/0 singularity (and near-cancellation noise) at
        # u == v, i.e. flange_to_flange_outer == flange_to_flange_inner (no taper)
        X, Y = flange_to_flange_outer, flange_to_flange_inner
        Ix_taper = (b - t) / 48 * (X ** 3 + X ** 2 * Y + X * Y ** 2 + Y ** 3) # moment of inertia removed due to the tapered flange cutout

        Ix = Ix_rectangle - Ix_taper

        return Ix
    
    def calculate_cross_sectional_area(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]
        u = x[:, 5]
        v = x[:, 6]
        
        b_inner = b - t
        
        A_web = h * t
        A_flange = b_inner * (u + v)
        
        A = A_web + A_flange
        
        return A

    def calculate_weld_geometric_constraint(self, x):
        a = x[:, 0]
        b = x[:, 3]
        delta_a = self.a_max - self.a_min
        
        normalised_violation = (a - b) / delta_a
        
        return normalised_violation

    def calculate_cross_section_geometric_constraint(self, x):
        h = x[:, 2]
        b = x[:, 3]
        t = x[:, 4]
        u = x[:, 5]
        v = x[:, 6]
        delta_t = self.t_max - self.t_min
        delta_v = self.max_taper_multiplier * self.t_max - self.t_min
        
        # only need to worry about inner height constraint because inner height is always greater or equal to outer height
        normalised_height_constraint_inner = (v - h / 2) / delta_v
        normalised_width_constraint = (t - b) / delta_t
        normalised_thickness_constraint = (u - v) / delta_v # outer thickness must be less than inner
        
        return [normalised_height_constraint_inner, normalised_width_constraint, normalised_thickness_constraint]
        

class MCWB_Ragsdell1976(MCWB_SolidRectangular):
    name_ = "Ragsdell1976"
    a_max = 5 # Max weld height [in]
    b_max = 5 # Max beam width [in]
    h_max = 10 # Max beam height [in]
    
    P = 6000 # load [lb]
    L = 14 # length of beam [in]
    E = 30e6  # Youngs modulus [psi]
    tau_max = 13600 # maximum shear stress of weld [psi]
    sigma_max = 30000 # maximum normal stress [psi]
    C_wl = 1 # welding labour cost factor [$/in]
    C_wm = 0.10471 # welding material cost factor [$/in]
    C_w = C_wl + C_wm # total cost of welding [$/in]
    C_b = 0.04811 # beam material cost factor [$/in]

    a_min = 0.125 # Min weld height [in]
    l_min = 0.1 # Min weld length [in]
    l_max = 10 # Max weld length [in]
    h_min = 0.1 # Min beam height [in]
    b_min = 0.1 # Min beam width [in]
    
    def __init__(self, dummy_constraints=False, **kwargs):
        # 4 decision variables: height of weld, length of weld, height of beam, width of beam
        super().__init__(dummy_constraints=dummy_constraints)