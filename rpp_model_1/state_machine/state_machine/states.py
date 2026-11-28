from __future__ import annotations

import copy
from typing import List, TYPE_CHECKING
from f110_msgs.msg import Wpnt
from state_machine.state_types import StateType
if TYPE_CHECKING:
    from state_machine.state_machine import StateMachine

def DefaultStateLogic(state_machine: StateMachine) -> List[Wpnt]:
    """
    This is a global state that incorporates the other states
    """
    match state_machine.state:
        case StateType.GB_TRACK:
            return GlobalTracking(state_machine)
        case StateType.TRAILING:
            return Trailing(state_machine)
        case StateType.OVERTAKE:
            return Overtaking(state_machine)
        case StateType.FTGONLY:
            return FTGOnly(state_machine)

        case StateType.TRAILING_TO_GBTRACK:
            return Trailing_to_gbtrack(state_machine)

        case _:
            raise NotImplementedError(f"State {state_machine.state} not recognized")

"""
Here we define the behaviour in the different states.
Every function should be fairly concise, and output an array of f110_msgs.Wpnt
"""
def GlobalTracking(state_machine: StateMachine) -> List[Wpnt]:
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    # Warmup protection on starting straight of Lap 0:
    lap = getattr(state_machine, 'lap_count', 0)
    p_cnt = getattr(state_machine, 'perception_count', 0)
    if p_cnt < 8 or (lap <= 0 and state_machine.cur_s < 7.0):
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            w.vx_mps = min(w.vx_mps, 2.2)
            wpts.append(w)
        return wpts
    cur_d_val = getattr(state_machine, 'cur_d', 0.0)
    if (state_machine.cur_s < 4.6 or state_machine.cur_s > 47.0) and cur_d_val > 0.04:
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            w.vx_mps = min(w.vx_mps, 4.5)
            wpts.append(w)
        return wpts
    return [state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

def Trailing_to_gbtrack(state_machine: StateMachine) -> List[Wpnt]:
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    return [state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

def Trailing(state_machine: StateMachine) -> List[Wpnt]:
    # This allows us to trail on the last valid spline if necessary
    if state_machine.last_valid_avoidance_wpnts is not None:
        splini_wpts = state_machine.get_splini_wpts()
        s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
        return [splini_wpts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]
    else:
        s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            w.vx_mps = min(w.vx_mps, 2.0)
            wpts.append(w)
        return wpts

def Overtaking(state_machine: StateMachine) -> List[Wpnt]:
    splini_wpts = state_machine.get_splini_wpts()
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    return [splini_wpts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

def FTGOnly(state_machine: StateMachine) -> List[Wpnt]:
    """No waypoints are generated in this follow the gap only state, all the 
    control inputs are generated in the control node.
    """
    return []