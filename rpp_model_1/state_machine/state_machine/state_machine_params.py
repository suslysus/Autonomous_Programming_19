# [파일 역할] 상태 머신의 ROS 설정값과 실행 중 설정 변경 처리를 모아 둔 클래스.
# 실제 ROS 파라미터 값은 node.get_parameter에서 읽고, descriptor로 자료형과 허용 범위를 지정한다.
# 아래 YAML은 별도로 읽어 param_dict에 저장하며, 이 파일 자체가 모든 파라미터를 선언하는 구조는 아니다.
from __future__ import annotations
import os
import yaml
from typing import List, TYPE_CHECKING
from rclpy.node import Node
from dataclasses import dataclass
from state_machine.state_types import StateType
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult, Parameter, ParameterType, FloatingPointRange, IntegerRange, ParameterValue
from ament_index_python import get_package_share_directory

if TYPE_CHECKING:
    from state_machine.state_machine import StateMachine

class StateMachineParams:
    def __init__(self, node: StateMachine) -> None:
        self.node = node
        self.package_name = node.get_name()
        
        # get stack_master package path
        stack_master_path = get_package_share_directory('stack_master')
        # get config path of state_machine_params.yaml
        config_path = os.path.join(stack_master_path, 'config', 'state_machine_params.yaml')
        with open(config_path, 'r') as f:
            self.param_dict = yaml.safe_load(f)
            self.param_dict = self.param_dict['state_machine']['ros__parameters']

        # rate_hz: 초당 상태 판단 횟수. 시간 기반 TTL을 루프 횟수로 환산할 때도 사용한다.
        descriptor = ParameterDescriptor(
            description="Rate at which the state machine should run in Hz\n",
            read_only=False,
            type=ParameterType.PARAMETER_INTEGER,
            integer_range=[IntegerRange(from_value=10, to_value=100, step=1)]
        )
        node.set_descriptor("rate_hz", descriptor=descriptor)
        self.rate_hz: int = node.get_parameter("rate_hz").value
        
        descriptor = ParameterDescriptor(
            description=f"Initial state of the state machine\n One can choose between {[str(state) for state in StateType]}\n",
            type=ParameterType.PARAMETER_STRING,
            read_only=False,
        )
        node.set_descriptor("initial_state", descriptor=descriptor)
        self.initial_state: str = node.get_parameter("initial_state").value
        
        descriptor = ParameterDescriptor(
            description="Flag to enable testing on car\nSet to true also when testing on a rosbag\n",
            type=ParameterType.PARAMETER_BOOL,
            read_only=False,
        )
        node.set_descriptor("test_on_car", descriptor=descriptor)
        self.test_on_car: bool = node.get_parameter("test_on_car").value
        
        descriptor = ParameterDescriptor(
            description="Mode of the state machine\nChoose between dummy, time_trials, and head_to_head\n",
            type=ParameterType.PARAMETER_STRING,
            read_only=False,
        )
        node.set_descriptor("mode", descriptor=descriptor)
        self.mode: str = node.get_parameter("mode").value
        
        # n_loc_wpnts: 제어기에 전달할 앞으로의 지역 경로 점 개수다.
        descriptor = ParameterDescriptor(
            description="Number of local waypoints\n",
            type=ParameterType.PARAMETER_INTEGER,
            read_only=False,
            integer_range=[IntegerRange(from_value=40, to_value=200, step=5)]
        )
        node.set_descriptor("n_loc_wpnts", descriptor=descriptor)
        self.n_loc_wpnts: int = node.get_parameter("n_loc_wpnts").value
        
        # 현재 회피 경로 공급 방식은 spliner로 고정되어 있다.
        self.overtake_mode = "spliner"
        """Overtake mode\nOnly spliner is supported at the moment"""
        
        descriptor = ParameterDescriptor(
            description="Voltage threshold for the car, below which the car is considered to be low bat.\n",
            type=ParameterType.PARAMETER_DOUBLE,
            read_only=False,
            floating_point_range=[FloatingPointRange(
                from_value=9.0,
                to_value=15.0,
                step=0.5)])
        node.set_descriptor("volt_threshold", descriptor=descriptor)
        self.volt_threshold: float = node.get_parameter("volt_threshold").value

        # force_state가 켜지면 장애물 판단 대신 지정 상태를 강제로 사용한다.
        descriptor = ParameterDescriptor(
            description="Flag to force the state machine to be in a particular state\n",
            type=ParameterType.PARAMETER_BOOL,
            read_only=False,
        )
        node.set_descriptor("force_state", descriptor=descriptor)
        self.force_state: bool = node.get_parameter("force_state").value
        
        # this is actual a parameter not defined in the yaml (no reason for it)
        self.force_state_choice: str = StateType.GB_TRACK
        """State in which the state machine should be forced to be in, in case the force_state parameter is set to True"""
        descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_STRING,
            description=f"State in which the state machine should be forced to be in, in case the force_state parameter is set to True\n One can choose between {[str(state) for state in StateType]}\n"
        )
        node.declare_parameter("force_state_choice", self.force_state_choice.value, descriptor=descriptor)

        # splini_ttl: 새 회피 경로가 안 와도 마지막 경로를 유지하는 시간(초).
        descriptor = ParameterDescriptor(
            description="Time to live for splini\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.1,
                to_value=5.0,
                step=0.1)])
        node.set_descriptor("splini_ttl", descriptor=descriptor)
        self.splini_ttl: int = node.get_parameter("splini_ttl").value
        
        # gb_ego_width_m: |자차 d|가 이 값보다 작아야 기본 경로에 복귀할 만큼 가깝다고 본다.
        descriptor = ParameterDescriptor(
            description="Distance from gb path for rejoining in meters\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.0,
                to_value=5.0,
                step=0.0)])
        node.set_descriptor("gb_ego_width_m", descriptor=descriptor)
        self.gb_ego_width_m: float = node.get_parameter("gb_ego_width_m").value

        descriptor = ParameterDescriptor(
            description="lateral width within which we consider obstacles to be on the overtaking line in meters\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.0,
                to_value=5.0,
                step=0.0)]
        )
        # lateral_width_gb_m: 기본 경로를 막는 장애물로 볼 횡방향 범위(m)다.
        node.set_descriptor("lateral_width_gb_m", descriptor=descriptor)
        self.lateral_width_gb_m: float = node.get_parameter("lateral_width_gb_m").value
        
        descriptor = ParameterDescriptor(
            description="horizon considered for the global waypoints to check for obstacles in meters\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=3.0,
                to_value=20.0,
                step=0.1)]
            )
        # gb_horizon_m: 기본 경로에서 전방 장애물을 살피는 거리(m)다.
        node.set_descriptor("gb_horizon_m", descriptor=descriptor)
        self.gb_horizon_m: float = node.get_parameter("gb_horizon_m").value
        
        descriptor = ParameterDescriptor(
            description="horizon considered for overtaking in meters\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=3.0,
                to_value=20.0,
                step=0.1)]
        )
        # 회피 관련 전방 거리 설정이다. 실제 사용 여부는 상태 판정 함수도 함께 확인한다.
        node.set_descriptor("overtaking_horizon_m", descriptor=descriptor)
        self.overtaking_horizon_m: float = node.get_parameter("overtaking_horizon_m").value
        
        descriptor = ParameterDescriptor(
            description="lateral width within which we consider opponents to be on the overtaking line in meters\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.0,
                to_value=5.0,
                step=0.01)]
        )
        node.set_descriptor("lateral_width_ot_m", descriptor=descriptor)
        self.lateral_width_ot_m: float = node.get_parameter("lateral_width_ot_m").value
        
        descriptor = ParameterDescriptor(
            description="time we have to wait between switching from overtaking on one side to the other in seconds\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.0,
                to_value=2.0,
                step=0.1)]
        )
        # 좌우 회피 경로를 너무 자주 바꾸지 않도록 전환 후 기다리는 시간(초)이다.
        node.set_descriptor("splini_hyst_timer_sec", descriptor=descriptor)
        self.splini_hyst_timer_sec: float = node.get_parameter("splini_hyst_timer_sec").value
        
        descriptor = ParameterDescriptor(
            description="time we have to stay slower than the ftg_threshold_speed threshold before we activate FTG in seconds\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=1.0,
                to_value=5.0,
                step=0.1)]
        )
        # FTG 관련 설정은 state_machine.py의 ftg_disabled가 해제될 때 판정에 사용된다.
        node.set_descriptor("ftg_timer_sec", descriptor=descriptor)
        self.ftg_timer_sec: float = node.get_parameter("ftg_timer_sec").value
        
        descriptor = ParameterDescriptor(
            description="speed threshold below which we start a timer for activating FTG in m/s\n",
            read_only=False,
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(
                from_value=0.0,
                to_value=5.0,
                step=0.0)]
        )
        node.set_descriptor("ftg_threshold_speed", descriptor=descriptor)
        self.ftg_threshold_speed: float = node.get_parameter("ftg_threshold_speed").value

        # 복귀 조건이 연속으로 유지되어야 하는 횟수다. 순간적인 검출 누락으로 상태가 흔들리는 것을 줄인다.
        # trailing_to_gbtrack_counting_threshold 파라미터 추가
        descriptor = ParameterDescriptor(
            description="Number of consecutive gb_free detections before switching from TRAILING to GB_TRACK\n",
            type=ParameterType.PARAMETER_INTEGER,
            integer_range=[IntegerRange(from_value=0, to_value=500, step=1)],
        )
        node.set_descriptor("Trailing_to_GBtrack_counting_threshold", descriptor=descriptor)
        self.Trailing_to_GBtrack_counting_threshold: int = node.get_parameter("Trailing_to_GBtrack_counting_threshold").value


    # 실행 중 파라미터 변경 시 루프 주기·초기 상태·강제 상태는 별도로 처리한다.
    # 나머지 값은 이 설정 객체의 같은 이름 속성에 저장한다.
    def parameters_callback(self, parameters: List[Parameter]) -> SetParametersResult:
        for param in parameters:
            match param.name:
                case "rate_hz":
                    self.node.main_loop.timer_period_ns = int(1e9 / param.value)
                case "initial_state":
                    self.node.state = StateType(param.value)
                case "force_state_choice":
                    try:
                        self.force_state_choice = StateType(param.value)
                    except ValueError:
                        self.node.get_logger().error(f"Invalid state '{param.value}'")
                        return SetParametersResult(successful=False)
                case _:
                    self.__dict__[param.name] = param.value
            
            self.node.get_logger().info(f"Parameter '{param.name}' was set to {param.value}")

        return SetParametersResult(successful=True)