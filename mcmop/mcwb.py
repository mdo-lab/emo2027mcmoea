from mcmop.momc_problem import MOMCProblem
from mcmop.mcwb_concepts import MCWB_Base, MCWB_SolidRectangular, MCWB_HollowRectangular, MCWB_EquilateralTBeam, MCWB_SquareChannel, MCWB_TaperedChannel

'''
Class definition for the multi-concept welded beam problem.

See README.md for more information.
'''

class MCWB(MOMCProblem):
    def __init__(self, dummy_constraints=True):
        super().__init__(
            concepts={
                'SolidRectangular': MCWB_SolidRectangular(dummy_constraints=dummy_constraints),
                'HollowRectangular': MCWB_HollowRectangular(dummy_constraints=dummy_constraints),
                'EquilateralTBeam': MCWB_EquilateralTBeam(dummy_constraints=dummy_constraints),
                'SquareChannel': MCWB_SquareChannel(dummy_constraints=dummy_constraints),
                'TaperedChannel': MCWB_TaperedChannel(dummy_constraints=dummy_constraints),
            }
        )