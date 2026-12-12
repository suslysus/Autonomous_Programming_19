# =============================================================================
# [rpp_model_4 리팩토링 - 규칙 기반 플래너 전면 삭제]
# - 기존 rpp_model_1~3의 트랙 구간별 하드코딩 규칙(약 2,300줄: 헤어핀 s좌표 조건문,
#   구간별 벽면 클램핑, 수동 시케인 제어점 생성 등)을 전면 삭제함.
# - 경로·속도 최적화 로직을 순수 기하학·물리 기반의 CorridorOptimizer로 분리하고,
#   본 노드는 장애물 수집/오탐 필터링/가림 메모리/리샘플링/ROS2 퍼블리시만 담당하도록 단순화함.
# =============================================================================
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from f110_msgs.msg import Obstacle, ObstacleArray, OTWpntArray, Wpnt, WpntArray
from frenet_conversion.frenet_converter import FrenetConverter
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor, ParameterType, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile
from scipy.interpolate import PchipInterpolator as Spline
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray

from spline_planner.corridor_optimizer import (
    CorridorOptimizer,
    ObsInfo,
    TrackData,
    build_track_data,
)


class ObstacleSpliner(Node):
    """
    ROS 2 local planner node using Multi-Homotopy Corridor-Constrained
    Trajectory Optimization (CorridorOptimizer).
    """

    def __init__(self):
        super().__init__('spliner_node')

        self.obs = ObstacleArray()
        self.gb_wpnts = None
        self.gb_scaled_wpnts = None
        self.gb_vmax = None
        self.gb_max_idx = None
        self.gb_max_s = None
        self.track_data: Optional[TrackData] = None

        self.cur_s = None
        self.cur_d = None
        self.cur_vs = None
        self.lookahead = 10.5  # [m]

        self.last_switch_time = self.get_clock().now().to_msg()
        self.last_ot_side = ""
        self.prev_obs_sides: List[Tuple[float, str]] = []
        self.obs_memory: List[Tuple[float, ObsInfo]] = []  # (timestamp_sec, ObsInfo)
        self.optimizer = CorridorOptimizer()

        self.declare_parameters(
            namespace='',
            parameters=[
                ('from_bag', False),
                ('measure', False),
            ],
        )
        self.from_bag = self.get_parameter('from_bag').get_parameter_value().bool_value
        self.measuring = self.get_parameter('measure').get_parameter_value().bool_value

        # Subscriptions
        self.create_subscription(
            ObstacleArray, '/perception/obstacles', self.obs_cb, QoSProfile(depth=10)
        )
        self.create_subscription(
            Odometry, '/car_state/frenet/odom', self.state_cb, QoSProfile(depth=10)
        )
        self.create_subscription(
            WpntArray, '/global_waypoints', self.gb_cb, QoSProfile(depth=10)
        )
        self.create_subscription(
            WpntArray, '/global_waypoints_scaled', self.gb_scaled_cb, QoSProfile(depth=10)
        )

        # Publishers
        self.mrks_pub = self.create_publisher(
            MarkerArray, '/planner/avoidance/markers', QoSProfile(depth=10)
        )
        self.evasion_pub = self.create_publisher(
            OTWpntArray, '/planner/avoidance/otwpnts', QoSProfile(depth=10)
        )
        self.closest_obs_pub = self.create_publisher(
            Marker, '/planner/avoidance/considered_OBS', QoSProfile(depth=10)
        )
        self.pub_propagated = self.create_publisher(
            Marker, '/planner/avoidance/propagated_obs', QoSProfile(depth=10)
        )

        # Dynamic parameters (preserved for compatibility with existing launch/config files)
        self.pre_apex_0 = -3.2
        self.pre_apex_1 = -2.2
        self.pre_apex_2 = -1.1
        self.post_apex_0 = 1.4
        self.post_apex_1 = 2.4
        self.post_apex_2 = 3.2
        self.evasion_dist = 0.58
        self.obs_traj_tresh = 1.30
        self.spline_bound_mindist = 0.22
        self.fixed_pred_time = 0.05
        self.kd_obs_pred = 1.0

        pd = ParameterDescriptor(
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(from_value=0.0, to_value=8.0, step=0.001)],
        )
        param_dicts = [
            {'name': 'pre_apex_0', 'default': abs(self.pre_apex_0), 'descriptor': pd},
            {'name': 'pre_apex_1', 'default': abs(self.pre_apex_1), 'descriptor': pd},
            {'name': 'pre_apex_2', 'default': abs(self.pre_apex_2), 'descriptor': pd},
            {'name': 'post_apex_0', 'default': self.post_apex_0, 'descriptor': pd},
            {'name': 'post_apex_1', 'default': self.post_apex_1, 'descriptor': pd},
            {'name': 'post_apex_2', 'default': self.post_apex_2, 'descriptor': pd},
            {'name': 'evasion_dist', 'default': self.evasion_dist, 'descriptor': pd},
            {'name': 'obs_traj_tresh', 'default': self.obs_traj_tresh, 'descriptor': pd},
            {'name': 'spline_bound_mindist', 'default': self.spline_bound_mindist, 'descriptor': pd},
            {'name': 'fixed_pred_time', 'default': self.fixed_pred_time, 'descriptor': pd},
            {'name': 'kd_obs_pred', 'default': self.kd_obs_pred, 'descriptor': pd},
        ]
        for param_dict in param_dicts:
            self.declare_parameter(param_dict['name'], param_dict['default'], param_dict['descriptor'])
        self.add_on_set_parameters_callback(self.dyn_param_cb)

        if self.measuring:
            self.latency_pub = self.create_publisher(
                Float32, '/planner/avoidance/latency', QoSProfile(depth=10)
            )

        self.wait_for_messages()
        self.converter = self.initialize_converter()
        self.track_data = build_track_data(self.gb_wpnts.wpnts, self.gb_scaled_wpnts.wpnts)
        # [Corridor-RPP2 변경 1] 랩 전환(s wrap-around) 감지를 위한 직전 s 좌표 초기화
        self.last_cur_s = self.cur_s
        self._log_tick = 0

        self.create_timer(1.0 / 20.0, self.spliner_loop)

    #################### DYNAMIC PARAMS ####################
    def dyn_param_cb(self, params: List[Parameter]):
        for param in params:
            name = param.name
            if name == 'obs_traj_tresh':
                self.obs_traj_tresh = param.value
            elif name == 'spline_bound_mindist':
                self.spline_bound_mindist = param.value
                self.optimizer.wall_margin = max(0.18, float(param.value))
            elif name == 'fixed_pred_time':
                self.fixed_pred_time = param.value
            elif name == 'kd_obs_pred':
                self.kd_obs_pred = param.value
        return SetParametersResult(successful=True)

    #################### CALLBACKS ####################
    def obs_cb(self, msg: ObstacleArray):
        self.obs = msg

    def state_cb(self, msg: Odometry):
        # [Corridor-RPP2 변경 1] 랩 전환(new_s - last_cur_s < -0.5*max_s) 시 이전 랩의
        # 단기 가림 메모리(obs_memory)와 회피 방향 이력(prev_obs_sides)을 즉시 초기화하여
        # 새 랩에 재배치된 장애물과 이전 랩 잔상/히스테리시스가 충돌하는 현상 방지
        new_s = msg.pose.pose.position.x
        if (
            getattr(self, 'last_cur_s', None) is not None
            and self.track_data is not None
            and (new_s - self.last_cur_s) < -0.5 * self.track_data.max_s
        ):
            # Purge previous-lap occlusion memory & side hysteresis on lap wrap
            self.obs_memory = []
            self.prev_obs_sides = []
        self.last_cur_s = new_s
        self.cur_s = new_s
        self.cur_d = msg.pose.pose.position.y
        self.cur_vs = msg.twist.twist.linear.x

    def gb_cb(self, msg: WpntArray):
        self.gb_wpnts = msg
        if self.gb_vmax is None:
            self.gb_vmax = float(np.max([w.vx_mps for w in msg.wpnts]))
            self.gb_max_idx = msg.wpnts[-1].id
            self.gb_max_s = msg.wpnts[-1].s_m
        if self.gb_scaled_wpnts is not None:
            self.track_data = build_track_data(self.gb_wpnts.wpnts, self.gb_scaled_wpnts.wpnts)

    def gb_scaled_cb(self, msg: WpntArray):
        self.gb_scaled_wpnts = msg
        if self.gb_wpnts is not None:
            self.track_data = build_track_data(self.gb_wpnts.wpnts, self.gb_scaled_wpnts.wpnts)

    #################### HELPERS ####################
    def wait_for_messages(self):
        self.get_logger().info('Carstate Node waiting for Odometry messages...')
        state_print = gb_print = scaled_gb_print = False
        while None in [self.cur_s, self.gb_wpnts, self.gb_scaled_wpnts]:
            rclpy.spin_once(self)
            if self.cur_s is not None and not state_print:
                self.get_logger().info('Received State message.')
                state_print = True
            if self.gb_wpnts is not None and not gb_print:
                self.get_logger().info('Received Global Waypoints message.')
                gb_print = True
            if self.gb_scaled_wpnts is not None and not scaled_gb_print:
                self.get_logger().info('Received Scaled Global Waypoints message.')
                scaled_gb_print = True
        self.get_logger().info('All required messages received. Continuing...')

    def initialize_converter(self):
        wpnts = self.gb_wpnts.wpnts
        return FrenetConverter(
            np.array([w.x_m for w in wpnts]),
            np.array([w.y_m for w in wpnts]),
            np.array([w.psi_rad for w in wpnts]),
        )

    def _signed_s_diff(self, target_s: float, ref_s: float) -> float:
        max_s = self.track_data.max_s
        diff = (target_s - ref_s) % max_s
        if diff > max_s * 0.5:
            diff -= max_s
        return float(diff)

    def _collect_obstacles(self) -> List[ObsInfo]:
        """전방 장애물 수집, LiDAR 벽면 오탐 제거, 단기 가림(occlusion) 메모리 및 위협 판별."""
        track = self.track_data
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        current_obs: List[ObsInfo] = []

        for obs in self.obs.obstacles:
            if abs(obs.d_center) >= self.obs_traj_tresh:
                continue

            # Propagate obstacle slightly if moving
            s_c = (obs.s_center + self.fixed_pred_time * obs.vs) % track.max_s
            s_st = (obs.s_start + self.fixed_pred_time * obs.vs) % track.max_s
            s_en = (obs.s_end + self.fixed_pred_time * obs.vs) % track.max_s
            d_c = float(obs.d_center + self.fixed_pred_time * obs.vd)
            d_l = float(obs.d_left + self.fixed_pred_time * obs.vd)
            d_r = float(obs.d_right + self.fixed_pred_time * obs.vd)

            wp_idx = int((s_c / track.ds) % len(track.s))
            w_dl = float(track.dl[wp_idx])
            w_dr = float(track.dr[wp_idx])

            # LiDAR 벽면 오탐(벽에 너무 가까이 붙은 클러스터) 제거
            if (d_c > 0.22 and (w_dl - d_c) < 0.21) or (d_c < -0.22 and (w_dr + d_c) < 0.21):
                continue

            # [Corridor-RPP2 변경 2] 자차가 레이스라인에서 크게 벗어나(|cur_d| > 0.25m) 복귀 중인 경우
            # 후방 유지 범위를 -0.85m -> -2.20m로 확장해 장애물 통과 직후 급복귀·이탈을 방지
            s_diff = self._signed_s_diff(s_c, self.cur_s)
            min_s_back = -2.20 if (self.cur_d is not None and abs(float(self.cur_d)) > 0.25) else -0.85
            if not (min_s_back <= s_diff <= self.lookahead):
                continue

            # [Corridor-RPP 변경 1] 장애물 최소 반폭(half_d) 하한을 0.20 -> 0.16m로 정밀화:
            # 실제 장애물 크기(0.30m) 대비 과도한 팽창을 줄여 좁은 통로·시케인 통과 여지 확보
            half_d = max(0.16, 0.5 * abs(d_l - d_r), 0.5 * float(obs.size))
            s_span = (s_en - s_st) % track.max_s
            if s_span > track.max_s * 0.5:
                s_span = 0.30
            half_s = float(np.clip(0.5 * s_span, 0.16, 0.45))

            ox = float(track.x[wp_idx] + d_c * track.nx[wp_idx])
            oy = float(track.y[wp_idx] + d_c * track.ny[wp_idx])

            current_obs.append(
                ObsInfo(
                    obs_id=int(obs.id),
                    s_center=float(s_c),
                    s_start=float(s_st),
                    s_end=float(s_en),
                    d_center=d_c,
                    d_left=d_l,
                    d_right=d_r,
                    size=float(obs.size),
                    s_diff=s_diff,
                    x=ox,
                    y=oy,
                    half_s=half_s,
                    half_d=half_d,
                )
            )

        # [Corridor-RPP3 변경] 텔레포트 점프(>2.0m) 발생 시 단기 장애물 메모리(obs_memory)와
        # 이전 회피 방향(prev_obs_sides)을 즉시 초기화하여 이전 위치의 잔존 장애물 유입 차단
        if getattr(self, "_last_mem_s", None) is not None and abs(self._signed_s_diff(self.cur_s, self._last_mem_s)) > 2.0:
            self.obs_memory = []
            self.prev_obs_sides = []
        self._last_mem_s = self.cur_s

        # 단기 가림 메모리(TTL 0.55초): 시케인 1차 장애물 뒤에 가려진 2차 장애물이 순간 사라지는 현상 방지
        merged = list(current_obs)
        new_memory: List[Tuple[float, ObsInfo]] = [(now_sec, o) for o in current_obs]
        for ts, mem_obs in self.obs_memory:
            if (now_sec - ts) > 0.55:
                continue
            s_diff_mem = self._signed_s_diff(mem_obs.s_center, self.cur_s)
            if not (-0.45 <= s_diff_mem <= 8.5):
                continue
            matched = False
            for o in current_obs:
                if abs(self._signed_s_diff(o.s_center, mem_obs.s_center)) < 0.65 and abs(o.d_center - mem_obs.d_center) < 0.45:
                    matched = True
                    break
            if not matched:
                updated_mem = ObsInfo(
                    obs_id=mem_obs.obs_id,
                    s_center=mem_obs.s_center,
                    s_start=mem_obs.s_start,
                    s_end=mem_obs.s_end,
                    d_center=mem_obs.d_center,
                    d_left=mem_obs.d_left,
                    d_right=mem_obs.d_right,
                    size=mem_obs.size,
                    s_diff=s_diff_mem,
                    x=mem_obs.x,
                    y=mem_obs.y,
                    half_s=mem_obs.half_s,
                    half_d=mem_obs.half_d,
                )
                merged.append(updated_mem)
                new_memory.append((ts, updated_mem))
        self.obs_memory = new_memory

        if not merged:
            return []

        merged.sort(key=lambda o: o.s_diff)

        # [Corridor-RPP 변경 2] 레이스라인·자차 차선 위협 판별 횡방향 여유 폭을 ±0.42 -> ±0.56m로 확대:
        # 고속 코너 진입 시 레이스라인 인접 장애물을 더 이르게 감지해 조기 회피 시작
        cur_d_val = float(self.cur_d) if self.cur_d is not None else 0.0
        c_min = min(cur_d_val, 0.0) - 0.56
        c_max = max(cur_d_val, 0.0) + 0.56

        threatens = any(
            (o.d_center + o.half_d >= c_min) and (o.d_center - o.half_d <= c_max) and (o.s_diff >= -0.60)
            for o in merged
        )
        if not threatens:
            # [Corridor-RPP2 변경 3] 복귀 유지 조건을 |cur_d| > 0.20m, 후방 -2.20m로 일관화하여
            # 통과 직후 코리도어 플래너가 부드러운 복귀 궤적을 유지하도록 보강
            if abs(cur_d_val) > 0.20 and any(o.s_diff >= -2.20 for o in merged):
                return [o for o in merged if o.s_diff >= -2.20][:3]
            return []

        # Keep ahead obstacles (and obstacles we're currently passing)
        active = [o for o in merged if o.s_diff >= -0.60]
        return active[:3]

    #################### MAIN LOOP ####################
    def spliner_loop(self):
        """20Hz 메인 플래닝 루프: CorridorOptimizer로 최적 회피 궤적 계산 후 0.1m 간격으로 리샘플링·퍼블리시."""
        t0 = time.perf_counter()
        if self.track_data is None or self.cur_s is None:
            return

        obstacles = self._collect_obstacles()
        wpnts = OTWpntArray()
        mrks = MarkerArray()

        if len(obstacles) == 0:
            self.last_ot_side = ""
            self.prev_obs_sides = []
            wpnts.header.stamp = self.get_clock().now().to_msg()
            wpnts.header.frame_id = "map"
            self.evasion_pub.publish(wpnts)
            self.mrks_pub.publish(mrks)
            return

        # [rpp_model_4 핵심] 기존 규칙 기반 제어점 생성을 대체하여 다중 호모토피 Corridor QP 최적화 실행
        cur_d_val = float(self.cur_d) if self.cur_d is not None else 0.0
        cur_vs_val = float(self.cur_vs) if self.cur_vs is not None else 2.5
        result = self.optimizer.plan(
            track=self.track_data,
            cur_s=float(self.cur_s),
            cur_d=cur_d_val,
            obstacles=obstacles,
            prev_sides=self.prev_obs_sides,
            cur_vs=cur_vs_val,
        )

        if result is None:
            self.last_ot_side = ""
            self.prev_obs_sides = []
            wpnts.header.stamp = self.get_clock().now().to_msg()
            wpnts.header.frame_id = "map"
            self.evasion_pub.publish(wpnts)
            self.mrks_pub.publish(mrks)
            return

        # 이전 프레임 장애물별 회피 방향 저장 (다음 프레임 히스테리시스 일관성 유지용)
        self.prev_obs_sides = [
            (obs.s_center, side) for obs, side in zip(obstacles, result.sides)
        ]

        # RViz 시각화용 최근접 장애물 마커 발행
        if self.closest_obs_pub.get_subscription_count() > 0:
            self.closest_obs_pub.publish(self.xy_to_point(obstacles[0].x, obstacles[0].y, opponent=True))

        # 최적화된 0.25m 격자 궤적을 글로벌 웨이포인트 해상도(ds ~ 0.10m)로 PCHIP 보간 리샘플링
        track = self.track_data
        d_spline = Spline(result.s_unwrapped, result.d)
        v_spline = Spline(result.s_unwrapped, result.v)

        s_out_unw = np.arange(result.s_unwrapped[0], result.s_unwrapped[-1], track.ds)
        d_out = d_spline(s_out_unw)
        v_out = np.clip(v_spline(s_out_unw), 1.3, self.gb_vmax)
        s_out_mod = s_out_unw % track.max_s

        # Convert via FrenetConverter for exact alignment with rest of stack
        resp = self.converter.get_cartesian(s_out_mod, d_out)
        xs = resp[0, :]
        ys = resp[1, :]

        dx = np.gradient(xs)
        dy = np.gradient(ys)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        psi_arr = np.arctan2(dy, dx)
        denom = np.power(dx * dx + dy * dy, 1.5) + 1e-6
        kappa_arr = np.clip((dx * ddy - dy * ddx) / denom, -3.0, 3.0)

        pub_mrks = self.mrks_pub.get_subscription_count() > 0
        n_gb = len(track.s)
        for i in range(len(s_out_mod)):
            gb_i = int((s_out_mod[i] / track.ds) % n_gb)
            rem_l = max(0.05, float(track.dl[gb_i] - d_out[i]))
            rem_r = max(0.05, float(track.dr[gb_i] + d_out[i]))
            vi = float(min(v_out[i], track.vx[gb_i]))
            wpnts.wpnts.append(
                self.xyv_to_wpnts(
                    s=float(s_out_mod[i]),
                    d=float(d_out[i]),
                    x=float(xs[i]),
                    y=float(ys[i]),
                    v=vi,
                    psi=float(psi_arr[i]),
                    kappa=float(kappa_arr[i]),
                    d_left=rem_l,
                    d_right=rem_r,
                    ax=float(track.ax[gb_i]),
                    wpnts=wpnts,
                )
            )
            if pub_mrks:
                mrks.markers.append(self.xyv_to_markers(float(xs[i]), float(ys[i]), vi, mrks))

        chosen_side = "left" if result.sides[0] == "L" else "right"
        wpnts.header.stamp = self.get_clock().now().to_msg()
        wpnts.header.frame_id = "map"
        wpnts.ot_side = chosen_side
        wpnts.ot_line = chosen_side
        wpnts.side_switch = (self.last_ot_side != chosen_side)
        wpnts.last_switch_time = self.last_switch_time
        if self.last_ot_side != chosen_side:
            self.last_switch_time = self.get_clock().now().to_msg()
        self.last_ot_side = chosen_side

        self.evasion_pub.publish(wpnts)
        self.mrks_pub.publish(mrks)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._log_tick += 1
        if self._log_tick % 10 == 0:
            # [Corridor-RPP2 변경 4] 디버깅 가시성 향상: 장애물 개수 대신 실제 (s, d) 좌표 목록을 로그에 출력
            obs_str = ",".join(f"({o.s_center:.1f},{o.d_center:+.2f})" for o in obstacles)
            self.get_logger().info(
                f"[OPT] cur_s={self.cur_s:.2f} d={cur_d_val:.2f} sides={''.join(result.sides)} "
                f"obs=[{obs_str}] clr_obs={result.min_obs_clearance:.2f} "
                f"clr_wall={result.min_wall_clearance:.2f} v=[{float(np.min(v_out)):.2f},{float(np.max(v_out)):.2f}] "
                f"dt={dt_ms:.1f}ms"
            )

        if self.measuring:
            self.latency_pub.publish(Float32(data=float(dt_ms / 1000.0)))

    #################### VISUALIZATION FUNCTIONS ####################
    def xyv_to_markers(self, x: float, y: float, v: float, mrks: MarkerArray) -> Marker:
        mrk = Marker()
        mrk.header.frame_id = "map"
        mrk.header.stamp = self.get_clock().now().to_msg()
        mrk.type = mrk.CYLINDER
        mrk.scale.x = 0.1
        mrk.scale.y = 0.1
        mrk.scale.z = float(v / self.gb_vmax)
        mrk.color.a = 1.0
        mrk.color.b = 0.75
        mrk.color.r = 0.75
        if self.from_bag:
            mrk.color.g = 0.75
        mrk.id = len(mrks.markers)
        mrk.pose.position.x = float(x)
        mrk.pose.position.y = float(y)
        mrk.pose.position.z = v / float(self.gb_vmax / 2.0)
        mrk.pose.orientation.w = 1.0
        return mrk

    def xy_to_point(self, x: float, y: float, opponent: bool = True) -> Marker:
        mrk = Marker()
        mrk.header.frame_id = "map"
        mrk.header.stamp = self.get_clock().now().to_msg()
        mrk.type = mrk.SPHERE
        mrk.scale.x = 0.5
        mrk.scale.y = 0.5
        mrk.scale.z = 0.5
        mrk.color.a = 0.8
        mrk.color.b = 0.65
        mrk.color.r = 1.0 if opponent else 0.0
        mrk.color.g = 0.65
        mrk.pose.position.x = float(x)
        mrk.pose.position.y = float(y)
        mrk.pose.position.z = 0.01
        mrk.pose.orientation.w = 1.0
        return mrk

    def xyv_to_wpnts(
        self,
        s: float,
        d: float,
        x: float,
        y: float,
        v: float,
        psi: float = 0.0,
        kappa: float = 0.0,
        d_left: float = 0.5,
        d_right: float = 0.5,
        ax: float = 0.0,
        wpnts: OTWpntArray = None,
    ) -> Wpnt:
        wpnt = Wpnt()
        wpnt.id = len(wpnts.wpnts) if wpnts is not None else 0
        wpnt.x_m = float(x)
        wpnt.y_m = float(y)
        wpnt.s_m = float(s)
        wpnt.d_m = float(d)
        wpnt.vx_mps = float(v)
        wpnt.psi_rad = float(psi)
        wpnt.kappa_radpm = float(kappa)
        wpnt.d_left = float(d_left)
        wpnt.d_right = float(d_right)
        wpnt.ax_mps2 = float(ax)
        return wpnt


def main(args=None):
    rclpy.init(args=args)
    spline_planner = ObstacleSpliner()
    rclpy.spin(spline_planner)
    spline_planner.destroy_node()
    rclpy.shutdown()
