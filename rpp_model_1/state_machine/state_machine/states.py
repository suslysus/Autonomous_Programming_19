# [파일 역할] 이미 결정된 주행 상태에 맞춰 제어기에 전달할 경로 점 목록을 만든다.
# 상태를 바꿀지는 transitions.py가 판단하며, 이 파일은 사용할 경로와 일부 속도 제한을 선택한다.
# GB_TRACK=기본 경로, TRAILING=추종, OVERTAKE=회피/추월, FTGONLY=빈 공간 추종 전용.
# 경로의 s는 진행 거리(m), vx_mps는 각 점에서의 목표 속도(m/s)다.
from __future__ import annotations

import copy
from typing import List, TYPE_CHECKING
from f110_msgs.msg import Wpnt
from state_machine.state_types import StateType
if TYPE_CHECKING:
    from state_machine.state_machine import StateMachine

# 현재 상태에 맞는 경로 선택 함수를 호출한다.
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
# 현재 s를 경로 인덱스로 바꾼 뒤 n_loc_wpnts개를 잘라낸다. 나머지 연산으로 출발선을 연결한다.
def GlobalTracking(state_machine: StateMachine) -> List[Wpnt]:
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    # Warmup protection on starting straight of Lap 0:
    lap = getattr(state_machine, 'lap_count', 0)
    p_cnt = getattr(state_machine, 'perception_count', 0)
    # 인지 메시지가 8회 미만이거나 첫 랩 시작 7 m 안쪽이면 목표 속도를 2.2 m/s 이하로 둔다.
    # copy.copy로 점을 복사하므로 원래 전역 경로의 속도값을 직접 바꾸지 않는다.
    if p_cnt < 8 or (lap <= 0 and state_machine.cur_s < 7.0):
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            w.vx_mps = min(w.vx_mps, 2.2)
            wpts.append(w)
        return wpts
    cur_d_val = getattr(state_machine, 'cur_d', 0.0)
    # 이 버전의 트랙 구간(s<4.6 또는 s>47)에서 d>0.04이면 4.5 m/s 상한을 적용한다.
    if (state_machine.cur_s < 4.6 or state_machine.cur_s > 47.0) and cur_d_val > 0.04:
        wpts = []
        for i in range(state_machine.params.n_loc_wpnts):
            w = copy.copy(state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts])
            w.vx_mps = min(w.vx_mps, 4.5)
            wpts.append(w)
        return wpts
    return [state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

# 기본 경로 복귀를 확인하는 중간 상태다. 이때의 경로는 전역 경로를 사용한다.
def Trailing_to_gbtrack(state_machine: StateMachine) -> List[Wpnt]:
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    return [state_machine.glb_wpnts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

# 마지막 유효 회피 경로가 있으면 이어 쓰고, 없으면 전역 경로에 2.0 m/s 상한을 적용한다.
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

# 회피 구간을 전역 경로에 합친 경로에서 자차 앞쪽의 점들을 선택한다.
def Overtaking(state_machine: StateMachine) -> List[Wpnt]:
    splini_wpts = state_machine.get_splini_wpts()
    s = int(state_machine.cur_s/state_machine.waypoints_dist + 0.5)
    return [splini_wpts[(s + i)%state_machine.num_glb_wpnts] for i in range(state_machine.params.n_loc_wpnts)]

# FTG 전용 상태에서는 경로를 생성하지 않는다. 상태 전환의 기본 활성화 여부는 본체에서 정한다.
def FTGOnly(state_machine: StateMachine) -> List[Wpnt]:
    """No waypoints are generated in this follow the gap only state, all the 
    control inputs are generated in the control node.
    """
    return []