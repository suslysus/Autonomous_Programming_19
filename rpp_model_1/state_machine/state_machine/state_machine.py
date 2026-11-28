# [파일 역할] 차량 위치·장애물·회피 경로를 받아 현재 주행 상태와 제어기에 줄 경로를 결정한다.
# 입력: 전역 경로, /car_state/frenet/odom, /perception/obstacles, /planner/avoidance/otwpnts.
# 출력: state(주행 상태), local_waypoints(선택된 경로). 조향·가속 명령은 제어기가 계산한다.
# 역할 분리: transitions.py는 다음 상태 선택, states.py는 그 상태에서 사용할 경로 선택,
# state_machine_params.py는 판단 문턱·주기 등 설정을 담당한다.
import os
import rclpy
import numpy as np
from builtin_interfaces.msg import Time
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, Point
from f110_msgs.msg import WpntArray, OTWpntArray, ObstacleArray
from visualization_msgs.msg import Marker, MarkerArray
try:
    from vesc_msgs.msg import VescStateStamped
except:
    pass

from state_machine.transitions import dummy_transition, timetrials_transition, head_to_head_transition
from state_machine.state_types import StateType
from state_machine.states import DefaultStateLogic
from state_machine.state_machine_params import StateMachineParams


# ROS의 초·나노초 표현을 실수 초로 바꿔 회피 경로의 시간 조건을 비교한다.
def time_to_float(time_instant: Time):
    return time_instant.sec + time_instant.nanosec * 1e-9


class StateMachine(Node):

    def __init__(self):
        super().__init__(
            'state_machine',
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True
        )

        # PARAMETER DECLARATION
        self.params = StateMachineParams(self)

        # 이 버전은 FTG(빈 공간 추종)로의 자동 전환을 막는다. FTG 관련 함수가 있어도 기본은 꺼져 있다.
        self.ftg_disabled = True  # TODO: fix with global params?

        # update on parameter changes for rate
        self.add_on_set_parameters_callback(self.params.parameters_callback)

        # SUBSCRIPTIONS
        if self.params.test_on_car:
            self.battery_sub = self.create_subscription(VescStateStamped, "/vesc/sensors/core", self.battery_cb, 10)
        else:
            self.battery_level = self.params.volt_threshold + 1

        # 필요한 메시지가 오기 전에 판단하지 않도록 전역 경로와 차량 위치부터 기다린다.
        self.max_speed = None
        self.create_subscription(WpntArray, "/global_waypoints", self.glb_wpnts_cb, 10)
        while self.max_speed is None:  # equivalent of wait for message
            self.get_logger().info("Waiting for global waypoints message", throttle_duration_sec=0.5)
            rclpy.spin_once(self)

        self.glb_wpnts = None
        self.num_glb_wpnts = 0
        self.track_length = 1
        self.gb_max_idx = 10
        self.create_subscription(WpntArray, "/global_waypoints_scaled", self.glb_wpnts_scaled_cb, 10)
        while self.glb_wpnts is None:  # equivalent of wait for message
            self.get_logger().info("Waiting for scaled global waypoints message", throttle_duration_sec=0.5)
            rclpy.spin_once(self)

        self.cur_s = None
        self.cur_d = None
        self.prev_s = None
        self.lap_count = 0
        self.create_subscription(Odometry, '/car_state/frenet/odom', self.car_state_frenet_cb, 10)  # car frenet coordinates
        while self.cur_s is None:
            self.get_logger().info("Waiting for car state frenet message", throttle_duration_sec=0.5)
            rclpy.spin_once(self)

        if self.params.mode == 'head_to_head':
            self.current_position = None
            self.create_subscription(PoseStamped, '/car_state/pose', self.car_state_cb, 10)
            while self.current_position is None:
                self.get_logger().info("Waiting for car state pose message", throttle_duration_sec=0.5)
                rclpy.spin_once(self)

            self.last_valid_avoidance_wpnts = None
            self.splini_ttl_counter = 0
            self.avoidance_wpnts = None
            self.create_subscription(OTWpntArray, '/planner/avoidance/otwpnts', self.avoidance_cb, 10)

            # head_to_head 모드는 장애물 메시지를 최소 3회 받고 주행 판단을 준비한다.
            self.perception_count = 0
            self.obstacles = []
            self.create_subscription(ObstacleArray, "/perception/obstacles", self.obstacles_cb, 10)
            while self.perception_count < 3:
                self.get_logger().info("Waiting for perception obstacles message", throttle_duration_sec=0.5)
                rclpy.spin_once(self)

            # If an obstacle is detected blocking the raceline at startup, wait for initial avoidance spline
            if not self._check_gbfree:
                self.get_logger().info("Obstacle detected ahead at startup, waiting for initial avoidance spline...")
                wait_ticks = 0
                while (self.avoidance_wpnts is None or len(self.avoidance_wpnts.wpnts) == 0) and wait_ticks < 40:
                    rclpy.spin_once(self)
                    wait_ticks += 1
                if self.avoidance_wpnts is not None and len(self.avoidance_wpnts.wpnts) > 0:
                    self.last_valid_avoidance_wpnts = self.avoidance_wpnts.wpnts.copy()
                    self.get_logger().info("Initial avoidance spline received successfully before start.")

            self.ftg_counter = 0

        # INITIALIZATIONS
        self.waypoints_dist = 0.1
        self.lap_count = 0
        self.prev_s = None
        self.state = StateType(self.params.initial_state)
        self.local_waypoints = WpntArray()
        self.first_visualization = True
        self.x_viz = 0
        self.y_viz = 0

        # mode에 따라 전환 함수를 선택한다. 장애물 회피 상태 전환은 head_to_head에서 사용한다.
        # choose how to transition between states
        if self.params.mode == 'dummy':
            self.state_transition = dummy_transition
        elif self.params.mode == 'timetrials':
            self.state_transition = timetrials_transition
        elif self.params.mode == 'head_to_head':
            self.state_transition = head_to_head_transition
        else:
            raise NotImplementedError(f"Mode {self.params.mode} not recognized")

        # choose what to do in the different states
        self.state_logic = DefaultStateLogic

        # PUBLICATIONS
        self.state_pub = self.create_publisher(String, 'state', 10)
        self.state_marker_pub = self.create_publisher(Marker, 'state_marker', 10)
        self.loc_wpnt_pub = self.create_publisher(WpntArray, 'local_waypoints', 10)
        self.vis_loc_wpnt_pub = self.create_publisher(MarkerArray, 'local_waypoints/markers', 10)

        # Startup time for safe perception warm-up launch
        self.startup_time = self.get_clock().now()

        # main loop
        self.main_loop = self.create_timer(1 / self.params.rate_hz, self.main_loop_callback)

        # 카운터 초기화
        self.trailing_to_gbtrack_count = 0
        self.trailing_to_gbtrack_counting_threshold = self.params.Trailing_to_GBtrack_counting_threshold

    #############
    # CALLBACKS #
    #############
    def battery_cb(self, msg: VescStateStamped):
        self.battery_level = msg.state.voltage_input

    # 속도 조정이 반영된 전역 경로를 저장하고, s를 경로 인덱스로 바꾸는 간격을 구한다.
    def glb_wpnts_scaled_cb(self, data: WpntArray):
        """
        Callback function of velocity interpolator subscriber.
        """
        self.glb_wpnts = data.wpnts[:-1]  # exclude last point (because last point == first point)
        self.num_glb_wpnts = len(self.glb_wpnts)
        self.track_length = data.wpnts[-1].s_m
        # Get spacing between wpnts for rough approximations
        self.wpnt_dist = data.wpnts[1].s_m - data.wpnts[0].s_m
        self.waypoints_dist = self.wpnt_dist
        self.gb_max_idx = len(data.wpnts) - 1

    def glb_wpnts_cb(self, data: WpntArray):
        self.max_speed = max([wpnt.vx_mps for wpnt in data.wpnts])

    # Frenet 좌표에서 x 자리에 s(진행 거리), y 자리에 d(횡방향 편차)가 실려 온다.
    # 여기의 랩 검출은 s가 40 m 초과에서 10 m 미만으로 바뀌는 트랙 기준 조건이다.
    def car_state_frenet_cb(self, msg: Odometry):
        self.cur_s = msg.pose.pose.position.x
        self.cur_d = msg.pose.pose.position.y
        if getattr(self, 'prev_s', None) is not None:
            if self.prev_s > 40.0 and self.cur_s < 10.0:
                self.lap_count = getattr(self, 'lap_count', 0) + 1
        self.prev_s = self.cur_s

    # 비어 있지 않은 회피 경로를 받으면 TTL(초×루프 주기)을 다시 채워 일정 시간 유지한다.
    def avoidance_cb(self, data: OTWpntArray):
        """Subscribes to spliner waypoints"""
        if len(data.wpnts) > 0:
            self.splini_ttl_counter = int(self.params.splini_ttl * self.params.rate_hz)
            self.avoidance_wpnts = data
        else:
            pass

    # 경로 좌우 경계 가까이에 붙은 일부 검출을 제외하고 상태 판단에 쓸 장애물을 보관한다.
    # 아래 0.22/0.21은 m 단위의 이 버전 필터 기준이다.
    def obstacles_cb(self, data):
        self.perception_count += 1
        if len(data.obstacles) != 0 and self.glb_wpnts is not None and self.num_glb_wpnts > 0:
            filtered = []
            for obs in data.obstacles:
                wp_idx = int((obs.s_center / self.waypoints_dist) % self.num_glb_wpnts)
                w_dl = self.glb_wpnts[wp_idx].d_left
                w_dr = self.glb_wpnts[wp_idx].d_right
                if (obs.d_center > 0.22 and (w_dl - obs.d_center) < 0.21) or (
                    obs.d_center < -0.22 and (w_dr + obs.d_center) < 0.21
                ):
                    continue
                filtered.append(obs)
            self.obstacles = filtered
        else:
            self.obstacles = []

    def car_state_cb(self, data: PoseStamped):
        x = data.pose.position.x
        y = data.pose.position.y
        rot = Rotation.from_quat([data.pose.orientation.x, data.pose.orientation.y,
                                  data.pose.orientation.z, data.pose.orientation.w])
        rot_euler = rot.as_euler('xyz', degrees=False)
        theta = rot_euler[2]
        self.current_position = [x, y, theta]

    ### Properties to evaulate state transitions
    @property
    def _low_bat(self) -> bool:
        return self.battery_level < self.params.volt_threshold

    # 경로 중심까지의 횡방향 거리 |d|가 복귀 허용 폭보다 작은지 확인한다.
    @property
    def _check_close_to_raceline(self) -> bool:
        return np.abs(self.cur_d) < self.params.gb_ego_width_m  # [m]

    # 이 버전은 회피 경로의 장애물 검사를 여기서 하지 않고 항상 True를 반환한다.
    # 정적 장애물 우회 경로 생성은 spline_planner가 담당한다는 전제의 구현이다.
    @property
    def _check_ofree(self) -> bool:
        # Static obstacles are planned around by spline_planner; never abort active evasion
        return True

    # 전방 gb_horizon_m 안에서 중심 경로 주변의 장애물이 발견되면 기본 경로가 막혔다고 본다.
    # s 차이에 트랙 길이 나머지를 적용해 출발선 너머의 장애물도 전방 거리로 계산한다.
    @property
    def _check_gbfree(self) -> bool:
        gb_free = True
        horizon = self.params.gb_horizon_m  # Horizon in front of cur_s [m]
        for obs in self.obstacles:
            obs_s = obs.s_center
            gap = (obs_s - self.cur_s) % self.track_length
            if gap < horizon:
                obs_d = obs.d_center
                if abs(obs_d) < self.params.lateral_width_gb_m:
                    gb_free = False
                    break
        return gb_free

    @property
    def _check_enemy_in_front(self) -> bool:
        horizon = self.params.gb_horizon_m  # Horizon in front of cur_s [m]
        for obs in self.obstacles:
            gap = (obs.s_start - self.cur_s) % self.track_length
            if gap < horizon:
                return True
        return False

    # 회피 경로가 있고 최근 좌우 전환 후 대기 시간이 지났는지 확인한다.
    # 사용할 수 있으면 마지막 유효 경로를 저장한다. 접근할 때 상태 저장도 수행하는 property다.
    @property
    def _check_availability_splini_wpts(self) -> bool:
        if self.avoidance_wpnts is None:
            return False
        elif len(self.avoidance_wpnts.wpnts) == 0:
            return False
        elif (
            abs(time_to_float(self.avoidance_wpnts.header.stamp) - time_to_float(self.avoidance_wpnts.last_switch_time))
            < self.params.splini_hyst_timer_sec
        ):
            self.get_logger().debug(
                f"Still too fresh into the switch...{abs(time_to_float(self.avoidance_wpnts.last_switch_time) - time_to_float(self.get_clock().now().to_msg()))}")
            return False
        else:
            self.last_valid_avoidance_wpnts = self.avoidance_wpnts.wpnts.copy()
            return True

    # 저속 추종이 오래 지속될 때 FTG 전환을 판단하는 분기지만, ftg_disabled=True이면 바로 False다.
    @property
    def _check_ftg(self) -> bool:
        threshold = self.params.ftg_timer_sec * self.params.rate_hz
        if self.ftg_disabled:
            return False
        else:
            if self.cur_state == StateType.TRAILING and self.cur_vs < self.params.ftg_threshold_speed:
                self.ftg_counter += 1
                self.get_logger().warn(f"[{self.name}] FTG counter: {self.ftg_counter}/{threshold}")
            else:
                self.ftg_counter = 0
            return self.ftg_counter > threshold

    # 가까운 장애물과 현재 경로의 횡방향 거리를 비교하는 보조 판정이다.
    # 현재 main_loop_callback에는 이 property를 직접 호출해 제동하는 단계가 없다.
    @property
    def _check_emergency_break(self) -> bool:
        emergency_break = False
        if self.obstacles != []:
            horizon = self.emergency_break_horizon
            for obs in self.obstacles:
                dist_to_obj = (obs.s_center - self.cur_s) % self.track_length
                if dist_to_obj < horizon:
                    local_wpnt_idx = np.argmin(
                        np.array([abs(avoid_s.s_m - obs.s_center) for avoid_s in self.local_waypoints.wpnts])
                    )
                    ot_d = self.local_waypoints.wpnts[local_wpnt_idx].d_m
                    ot_obs_dist = ot_d - obs.d_center
                    if abs(ot_obs_dist) < self.params.lateral_width_ot_m:
                        emergency_break = True
                        self.get_logger().info("emergency break")
        else:
            emergency_break = False
        return emergency_break

    ###########
    # HELPERS #
    ###########
    # 전역 경로를 복사한 뒤 회피 구간의 점만 덮어써 전체 길이의 연결된 경로를 만든다.
    # 회피 경로가 없으면 전역 경로를 그대로 사용한다.
    def get_splini_wpts(self) -> WpntArray:
        """Obtain the waypoints by fusing those obtained by spliner with the global ones."""
        splini_glob = self.glb_wpnts.copy()
        if self.last_valid_avoidance_wpnts is not None and len(self.last_valid_avoidance_wpnts) > 0:
            start_idx = int(self.last_valid_avoidance_wpnts[0].s_m / self.waypoints_dist + 0.5)
            for i, wpnt in enumerate(self.last_valid_avoidance_wpnts):
                s_idx = (start_idx + i) % self.num_glb_wpnts
                splini_glob[s_idx] = wpnt
        else:
            self.get_logger().warn(f"No valid avoidance waypoints, passing global waypoints")
        return splini_glob

    ###############
    # PUB HELPERS #
    ###############
    # 선택된 지역 경로를 map 프레임으로 발행하고, 구독자가 있으면 RViz용 점도 만든다.
    def _pub_local_waypoints(self, wpts: WpntArray):
        loc_wpnts = wpts
        loc_wpnts.header.stamp = self.get_clock().now().to_msg()
        loc_wpnts.header.frame_id = "map"

        if len(loc_wpnts.wpnts) == 0:
            self.get_logger().warn("No local waypoints published...")
        else:
            self.loc_wpnt_pub.publish(loc_wpnts)

        if self.vis_loc_wpnt_pub.get_subscription_count() > 0:
            loc_markers = MarkerArray()
            mrk = Marker()
            mrk.header.frame_id = "map"
            mrk.header.stamp = loc_wpnts.header.stamp
            mrk.type = Marker.SPHERE_LIST
            mrk.action = Marker.ADD
            mrk.id = 0
            mrk.scale.x = 0.15
            mrk.scale.y = 0.15
            mrk.scale.z = 0.15
            mrk.color.a = 1.0
            mrk.color.g = 1.0
            mrk.pose.orientation.w = 1.0

            max_spd = self.max_speed if (self.max_speed is not None and self.max_speed > 0.0) else 1.0
            for wpnt in loc_wpnts.wpnts:
                p = Point()
                p.x = float(wpnt.x_m)
                p.y = float(wpnt.y_m)
                p.z = float(wpnt.vx_mps / max_spd)
                mrk.points.append(p)

            loc_markers.markers.append(mrk)
            self.vis_loc_wpnt_pub.publish(loc_markers)

    # 상태를 색으로 표시하는 시각화 함수다. 경로 선택 자체는 state_logic에서 수행한다.
    def visualize_state(self, state: StateType):
        if self.state_marker_pub.get_subscription_count() == 0:
            return
        if self.first_visualization:
            self.first_visualization = False
            x0 = self.glb_wpnts[0].x_m
            y0 = self.glb_wpnts[0].y_m
            x1 = self.glb_wpnts[1].x_m
            y1 = self.glb_wpnts[1].y_m
            xy_norm = (
                -np.array([y1 - y0, x0 - x1]) / np.linalg.norm([y1 - y0, x0 - x1]) * 1.25 * self.glb_wpnts[0].d_left
            )

            self.x_viz = x0 + xy_norm[0]
            self.y_viz = y0 + xy_norm[1]

        mrk = Marker()
        mrk.type = mrk.SPHERE
        mrk.id = int(1)
        mrk.header.frame_id = "map"
        mrk.header.stamp = self.get_clock().now().to_msg()
        mrk.color.a = 1.0
        mrk.color.g = 1.0
        mrk.pose.position.x = float(self.x_viz)
        mrk.pose.position.y = float(self.y_viz)
        mrk.pose.position.z = 0.0
        mrk.pose.orientation.w = 1.0
        mrk.scale.x = 1.0
        mrk.scale.y = 1.0
        mrk.scale.z = 1.0

        if state == StateType.GB_TRACK:
            mrk.color.g = 1.0
        elif state == StateType.OVERTAKE:
            mrk.color.r = 1.0
            mrk.color.g = 1.0
            mrk.color.b = 1.0
        elif state == StateType.TRAILING:
            mrk.color.r = 0.0
            mrk.color.g = 0.0
            mrk.color.b = 1.0
        elif state == StateType.FTGONLY:
            mrk.color.r = 1.0
            mrk.color.g = 0.0
            mrk.color.b = 0.0
        self.state_marker_pub.publish(mrk)

    #############
    # MAIN LOOP #
    #############
    # 핵심 순서: 다음 상태 결정 → 상태 발행 → 상태에 맞는 경로 선택 → 지역 경로 발행.
    def main_loop_callback(self):
        self.get_logger().debug(f"Current state: {self.state}")
        prev_state = self.state
        if self.params.force_state:
            self.state = self.params.force_state_choice
        else:
            self.state = self.state_transition(self)
        if self.state != prev_state:
            self.get_logger().info(f"[STATE] Transition: {prev_state} -> {self.state} (cur_s={self.cur_s:.2f}, cur_d={self.cur_d:.2f})")

        msg = String()
        msg.data = str(self.state)
        self.state_pub.publish(msg)
        self.visualize_state(state=self.state)

        self.local_waypoints.wpnts = self.state_logic(self)
        self._pub_local_waypoints(self.local_waypoints)

        # 새 회피 경로를 못 받은 채 TTL이 끝나면 저장 경로를 지워 오래된 회피를 계속 쓰지 않는다.
        if self.params.mode == "head_to_head" and self.params.overtake_mode == "spliner":
            self.splini_ttl_counter -= 1
            if self.splini_ttl_counter <= 0:
                self.last_valid_avoidance_wpnts = None
                self.avoidance_wpnts = WpntArray()
                self.splini_ttl_counter = -1


# defined as entry point in setup.py:
def main(args=None):
    rclpy.init(args=args)
    state_machine = StateMachine()
    rclpy.spin(state_machine)
    state_machine.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()


