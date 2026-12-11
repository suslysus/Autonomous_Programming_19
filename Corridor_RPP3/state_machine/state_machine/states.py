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
    # Warmup protection during initial perception/localization settling (track-agnostic):
    p_cnt = getattr(state_machine, 'perception_count', 0)
    startup_time = getattr(state_machine, 'startup_time', None)
    elapsed_sec = (
        (state_machine.get_clock().now() - startup_time).nanoseconds * 1e-9
        if startup_time is not None
        else 99.0
    )
    # 인지 메시지가 충분히 쌓이고 시작 후 2초가 지날 때까지 속도를 제한한다.
    if p_cnt < 8 or elapsed_sec < 2.0:
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            # 원본 전역 경로는 그대로 두고 복사한 경로점의 목표 속도만 제한한다.
            w.vx_mps = min(w.vx_mps, 2.2)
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
            # 재사용할 회피 경로가 없으면 전역 경로를 따라 저속으로 추종한다.
            w.vx_mps = min(w.vx_mps, 2.0)
            wpts.append(w)
        return wpts

# 추월·회피 상태에서는 현재 s부터 필요한 개수만큼 회피 경로점을 반환한다.
def Overtaking(state_machine: StateMachine) -> List[Wpnt]:
    splini_wpts = state_machine.get_splini_wpts()
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    return [splini_wpts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

def FTGOnly(state_machine: StateMachine) -> List[Wpnt]:
    """No waypoints are generated in this follow the gap only state, all the 
    control inputs are generated in the control node.
    """
    return []