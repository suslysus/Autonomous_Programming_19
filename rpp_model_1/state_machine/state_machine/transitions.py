# [파일 역할] 현재 상태와 장애물·회피 경로 조건을 보고 다음 주행 상태를 반환한다.
# 대표 흐름: 기본 경로가 막힘 → 유효 회피 경로가 있으면 OVERTAKE, 없으면 TRAILING.
# 복귀는 기본 경로가 비었고 자차가 경로 근처일 때 허용하며, 추종 후 복귀에는 연속 확인을 둔다.
# 실제 경로 점 선택은 states.py, 조건 계산과 주기 실행은 state_machine.py가 담당한다.
from __future__ import annotations

from typing import TYPE_CHECKING

from state_machine.state_types import StateType

if TYPE_CHECKING:
    from state_machine.state_machine import StateMachine


# 단순 시험 모드: 기본 추종 중 저전압이면 LOW_BAT 상태로 바꾼다.
def dummy_transition(state_machine: StateMachine)->str:
    match state_machine.state:
        case StateType.GB_TRACK:
            if state_machine._low_bat:
                return StateType.LOW_BAT
            else:
                return StateType.GB_TRACK
        case StateType.LOW_BAT:
            return StateType.LOW_BAT
        case default:
            return StateType.GB_TRACK
        
        
# 타임트라이얼 모드는 이 함수에서 장애물 회피 상태를 선택하지 않고 기본 추종을 반환한다.
def timetrials_transition(state_machine: StateMachine)->str:
    return StateType.GB_TRACK

# 장애물 대응 모드: 현재 상태별로 전환 조건을 검사할 함수를 고른다.
def head_to_head_transition(state_machine: StateMachine)->str:
    match state_machine.state:
        case StateType.GB_TRACK:
            return SpliniGlobalTrackingTransition(state_machine)
        case StateType.TRAILING:
            return SpliniTrailingTransition(state_machine)

        case StateType.TRAILING_TO_GBTRACK:
            return SpliniTrailingToGbtrackTransition(state_machine)

        case StateType.OVERTAKE:
            return SpliniOvertakingTransition(state_machine)
        case StateType.FTGONLY:
            return SpliniFTGOnlyTransition(state_machine)
        case default:
            raise ValueError(f"Invalid state {state_machine.state}")


# 전방이 비면 기본 추종 유지, 막혔지만 유효 회피 경로가 있으면 회피, 그 외에는 추종한다.
# _check_ofree는 이 첫 버전에서 항상 True인 조건이므로 실제 내용은 본체 함수와 함께 읽는다.
def SpliniGlobalTrackingTransition(state_machine: StateMachine) -> StateType:
    """Transitions for being in `StateType.GB_TRACK`"""
    if state_machine._check_gbfree:
        return StateType.GB_TRACK
    elif (
        state_machine._check_availability_splini_wpts
        and state_machine._check_ofree
    ):
        return StateType.OVERTAKE
    return StateType.TRAILING

# 추종 중에는 정체 시 FTG 조건을 먼저 보고, 경로가 비고 자차도 가까우면 복귀 확인 상태로 간다.
# FTG 분기는 본체의 ftg_disabled=True 설정으로 기본적으로 비활성화되어 있다.
def SpliniTrailingTransition(state_machine: StateMachine) -> StateType:
    """Transitions for being in `StateType.TRAILING`"""
    gb_free = state_machine._check_gbfree

    # If we have been sitting around in TRAILING for a while then FTG
    if state_machine._check_ftg:
        return StateType.FTGONLY

    if gb_free and state_machine._check_close_to_raceline:
        return StateType.TRAILING_TO_GBTRACK
    elif (
        not gb_free
        and state_machine._check_availability_splini_wpts
        and state_machine._check_ofree
    ):
        return StateType.OVERTAKE
    else:
        return StateType.TRAILING

# 기본 경로가 비었다는 조건이 정해진 횟수만큼 연속 확인된 후 GB_TRACK으로 복귀한다.
# 조건이 깨져 다른 상태로 가면 카운터를 0으로 돌려 불안정한 상태 왕복을 줄인다.
def SpliniTrailingToGbtrackTransition(state_machine: StateMachine) -> StateType:
    """Transitions for being in `StateType.TRAILING_TO_GBTRACK`"""
    # GB_TRACK 이외의 다른 상태로 return 할 때에는 trailing_to_gbtrack_count를 0으로 리셋해주기
    gb_free = state_machine._check_gbfree

    if state_machine._check_ftg:
        state_machine.trailing_to_gbtrack_count = 0
        return StateType.FTGONLY

    if gb_free and state_machine._check_close_to_raceline:
        state_machine.trailing_to_gbtrack_count += 1

        # gb_free의 횟수가 threshold를 넘기면 그때는 진짜로 gbtrack으로 전환
        if state_machine.trailing_to_gbtrack_count >= state_machine.trailing_to_gbtrack_counting_threshold:
            state_machine.trailing_to_gbtrack_count = 0
            return StateType.GB_TRACK
        else:
            return StateType.TRAILING_TO_GBTRACK

    elif (
        not gb_free
        and state_machine._check_availability_splini_wpts
        and state_machine._check_ofree
    ):
        state_machine.trailing_to_gbtrack_count = 0
        return StateType.OVERTAKE
    else:
        state_machine.trailing_to_gbtrack_count = 0
        return StateType.TRAILING



# 유효 회피 경로가 남아 있는 동안 OVERTAKE를 유지한다.
# 경로가 끝나면 기본 경로가 비고 자차가 충분히 가까운 경우에만 GB_TRACK으로 돌아간다.
def SpliniOvertakingTransition(state_machine: StateMachine) -> StateType:
    """Transitions for being in `StateType.OVERTAKE`"""
    spline_valid = state_machine._check_availability_splini_wpts
    o_free = state_machine._check_ofree

    # If spline is on an obstacle we trail
    if not o_free:
        return StateType.TRAILING
    # Keep overtaking while the evasion spline is still valid
    if spline_valid:
        return StateType.OVERTAKE
    # Overtake finished: rejoin the raceline only if it is clear AND ego is safely close to raceline
    if state_machine._check_gbfree and state_machine._check_close_to_raceline:
        return StateType.GB_TRACK
    return StateType.TRAILING


# 빈 공간 추종에서 기본 경로로 돌아가려면 경로가 비어 있고 자차가 경로 근처여야 한다.
def SpliniFTGOnlyTransition(state_machine: StateMachine) -> StateType:
    if state_machine._check_close_to_raceline and state_machine._check_gbfree:
        return StateType.GB_TRACK
    return StateType.FTGONLY
        