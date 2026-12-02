import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor, SetParametersResult, ParameterType
from rclpy.parameter import Parameter

from f110_msgs.msg import Obstacle, ObstacleArray, OTWpntArray, Wpnt, WpntArray
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray

import numpy as np
import time
from typing import List, Any, Tuple
# [변경] 원본 InterpolatedUnivariateSpline 대신 제어점 사이 오버슈트(진동)를 방지하는 단조 보간기 PchipInterpolator 사용
from scipy.interpolate import PchipInterpolator as Spline
from frenet_conversion.frenet_converter import FrenetConverter

class ObstacleSpliner(Node):
    """
    This class implements a ROS node that performs splining around obstacles.

    It subscribes to the following topics:
        - `/perception/obstacles`: Subscribes to the obstacle array.
        - `/car_state/odom_frenet`: Subscribes to the car state in Frenet coordinates.
        - `/global_waypoints`: Subscribes to global waypoints.
        - `/global_waypoints_scaled`: Subscribes to the scaled global waypoints.

    The node publishes the following topics:
        - `/planner/avoidance/markers`: Publishes spline markers.
        - `/planner/avoidance/otwpnts`: Publishes splined waypoints.
        - `/planner/avoidance/considered_OBS`: Publishes markers for the closest obstacle.
        - `/planner/avoidance/propagated_obs`: Publishes markers for the propagated obstacle.
        - `/planner/avoidance/latency`: Publishes the latency of the spliner node. (only if measuring is enabled)
    """

    def __init__(self):
        super().__init__('spliner_node')

        # initialize the instance variable
        self.obs = ObstacleArray()
        self.gb_wpnts = None
        self.gb_scaled_wpnts = None
        self.gb_vmax = None
        self.gb_max_idx = None
        self.gb_max_s = None
        self.cur_s = None
        self.cur_d = None
        self.cur_vs = None
        self.lookahead = 10  # in meters [m]
        self.last_switch_time = self.get_clock().now().to_msg()
        self.last_ot_side = ""
        # [추가] 연속 장애물(시케인) 회피 시 방향 일관성 유지, 확정 횡방향 오프셋(d) 잠금,
        # 및 LiDAR 가림(occlusion) 대비 2번 장애물 캐싱을 위한 상태 변수
        self.current_chicane_side2 = ""
        self.expected_chicane_obs2_id = None
        self.is_clearing_chicane_partner = False
        self.committed_d_apex1 = None
        self.committed_d_apex2 = None
        self.committed_single_d = None
        self.cached_chicane_obs2 = None
        self.cached_chicane_obs2_time_sec = 0.0

        # Initialize instance variables
        self.declare_parameters(
            namespace='',
            parameters=[
                ('from_bag', False),
                ('measure', False),
            ])
        self.from_bag = self.get_parameter(
            'from_bag').get_parameter_value().bool_value
        self.measuring = self.get_parameter(
            'measure').get_parameter_value().bool_value

        # Setup subscriptions
        self.create_subscription(
            ObstacleArray, '/perception/obstacles', self.obs_cb, QoSProfile(depth=10))
        self.create_subscription(
            Odometry, '/car_state/frenet/odom', self.state_cb, QoSProfile(depth=10))
        self.create_subscription(
            WpntArray, '/global_waypoints', self.gb_cb, QoSProfile(depth=10))
        self.create_subscription(
            WpntArray, '/global_waypoints_scaled', self.gb_scaled_cb, QoSProfile(depth=10))

        # Setup publishers
        self.mrks_pub = self.create_publisher(
            MarkerArray, '/planner/avoidance/markers', QoSProfile(depth=10))
        self.evasion_pub = self.create_publisher(
            OTWpntArray, '/planner/avoidance/otwpnts', QoSProfile(depth=10))
        self.closest_obs_pub = self.create_publisher(
            Marker, '/planner/avoidance/considered_OBS', QoSProfile(depth=10))
        self.pub_propagated = self.create_publisher(
            Marker, '/planner/avoidance/propagated_obs', QoSProfile(depth=10))

        # dyn params sub
        # [변경] 스플라인 진입/탈출 길이(pre/post_apex), 회피 폭(evasion_dist),
        # 장애물 감지 횡폭(obs_traj_tresh: 0.3 -> 1.20), 정적 장애물 예측시간(fixed_pred_time: 0.15 -> 0.05) 튜닝
        self.pre_apex_0 = -3.2
        self.pre_apex_1 = -2.2
        self.pre_apex_2 = -1.1
        self.post_apex_0 = 1.4
        self.post_apex_1 = 2.4
        self.post_apex_2 = 3.2
        self.evasion_dist = 0.58
        self.obs_traj_tresh = 1.20
        self.spline_bound_mindist = 0.22
        self.fixed_pred_time = 0.05
        self.kd_obs_pred = 1.0

        
        pd = ParameterDescriptor(
            type=ParameterType.PARAMETER_DOUBLE,
            floating_point_range=[FloatingPointRange(from_value=0.0, to_value=8.0, step=0.001)]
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
            {'name': 'kd_obs_pred', 'default': self.kd_obs_pred, 'descriptor': pd}
        ]

        self.declare_all_parameters(param_dicts=param_dicts)
        self.add_on_set_parameters_callback(self.dyn_param_cb)

        if self.measuring:
            self.latency_pub = self.create_publisher(Float32, '/planner/avoidance/latency', QoSProfile(depth=10))

        # Wait for messages
        self.wait_for_messages()

        # Initialize converter, if required
        self.converter = self.initialize_converter()

        # Create timer
        self.create_timer(1/20, self.spliner_loop)

    #################### DYNAMIC PARAMS####################
    def declare_all_parameters(self, param_dicts: List[dict]):
        params = []
        for param_dict in param_dicts:
            param = self.declare_parameter(
                param_dict['name'], param_dict['default'], param_dict['descriptor'])
            params.append(param)
        return params

    def dyn_param_cb(self, params: List[Parameter]):
        """
        Notices the change in the parameters and alters the spline params accordingly
        """
        for param in params:
            param_name = param.name
            if param_name == 'pre_apex_0':
                self.pre_apex_0 = -1 * param.value
            elif param_name == 'pre_apex_1':
                self.pre_apex_1 = -1 * param.value
            elif param_name == 'pre_apex_2':
                self.pre_apex_2 = -1 * param.value
            elif param_name == 'post_apex_0':
                self.post_apex_0 = param.value
            elif param_name == 'post_apex_1':
                self.post_apex_1 = param.value
            elif param_name == 'post_apex_2':
                self.post_apex_2 = param.value
            elif param_name == 'evasion_dist':
                self.evasion_dist = param.value
            elif param_name == 'obs_traj_tresh':
                self.obs_traj_tresh = param.value
            elif param_name == 'spline_bound_mindist':
                self.spline_bound_mindist = param.value
            elif param_name == 'fixed_pred_time':
                self.fixed_pred_time = param.value
            elif param_name == 'kd_obs_pred':
                self.kd_obs_pred = param.value
        
        # Ensure ascending order for spline parameters
        if self.pre_apex_1 < self.pre_apex_0:
            self.get_logger().info("Adjusting pre_apex_1 to ensure ascending order.")
            self.pre_apex_1 = self.pre_apex_0

        if self.pre_apex_2 < self.pre_apex_1:
            self.get_logger().info("Adjusting pre_apex_2 to ensure ascending order.")
            self.pre_apex_2 = self.pre_apex_1

        if self.post_apex_0 < self.pre_apex_2:
            self.get_logger().info("Adjusting post_apex_0 to ensure ascending order.")
            self.post_apex_0 = self.pre_apex_2

        if self.post_apex_1 < self.post_apex_0:
            self.get_logger().info("Adjusting post_apex_1 to ensure ascending order.")
            self.post_apex_1 = self.post_apex_0

        if self.post_apex_2 < self.post_apex_1:
            self.get_logger().info("Adjusting post_apex_2 to ensure ascending order.")
            self.post_apex_2 = self.post_apex_1
        
        spline_params = [
            self.pre_apex_0,
            self.pre_apex_1,
            self.pre_apex_2,
            0,
            self.post_apex_0,
            self.post_apex_1,
            self.post_apex_2,
        ]
        
        self.get_logger().info(
            f" Dynamic reconf triggered new spline params: {spline_params} [m],\n"
            f" evasion apex distance: {self.evasion_dist} [m],\n"
            f" obstacle trajectory treshold: {self.obs_traj_tresh} [m]\n"
            f" obstacle prediciton k_d: {self.kd_obs_pred},    obstacle prediciton constant time: {self.fixed_pred_time} [s] "
        )
        return SetParametersResult(successful=True)

    #################### CALLBACKS####################
    def obs_cb(self, msg: ObstacleArray):
        # Callback function for obstacle data
        self.obs = msg

    def state_cb(self, msg: Odometry):
        # Callback function for car state data
        self.cur_s = msg.pose.pose.position.x
        self.cur_d = msg.pose.pose.position.y
        self.cur_vs = msg.twist.twist.linear.x

    def gb_cb(self, msg: WpntArray):
        # Callback function for global waypoints
        self.gb_wpnts = msg
        if self.gb_vmax is None:
            self.gb_vmax = np.max(
                np.array([wpnt.vx_mps for wpnt in msg.wpnts]))
            self.gb_max_idx = msg.wpnts[-1].id
            self.gb_max_s = msg.wpnts[-1].s_m

    def gb_scaled_cb(self, msg: WpntArray):
        # Callback function for scaled global waypoints
        self.gb_scaled_wpnts = msg

    #################### HELPER FUNCTIONS####################
    def wait_for_messages(self):
        self.get_logger().info('Carstate Node waiting for Odometry messages...')
        state_print = False
        gb_print = False
        scaled_gb_print = False
        waitlist = [self.cur_s, self.gb_wpnts, self.gb_scaled_wpnts]
        while None in waitlist:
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
            waitlist = [self.cur_s, self.gb_wpnts, self.gb_scaled_wpnts]
        self.get_logger().info('All required messages received. Continuing...')

    def initialize_converter(self):
        # Initialize any converters or additional components
        waypoint_array = self.gb_wpnts.wpnts
        waypoints_x = [waypoint.x_m for waypoint in waypoint_array]
        waypoints_y = [waypoint.y_m for waypoint in waypoint_array]
        waypoints_psi = [waypoint.psi_rad for waypoint in waypoint_array]
        return FrenetConverter(np.array(waypoints_x), np.array(waypoints_y), np.array(waypoints_psi))

    #################### UTILS FUNCTIONS####################
    def _predict_obs_movement(self, obs: Obstacle, mode: str = "constant") -> Obstacle:
        """
        Predicts the movement of an obstacle based on the current state and mode.

        TODO: opponent prediction should be completely isolated for added modularity       

        Args:
            obs (Obstacle): The obstacle to predict the movement for.
            mode (str, optional): The mode for predicting the movement. Defaults to "constant".

        Returns:
            Obstacle: The updated obstacle with the predicted movement.
        """
        # propagate opponent by time dependent on distance
        if (obs.s_center - self.cur_s) % self.gb_max_s < 10:  # TODO make param
            if mode == "adaptive":
                # distance in s coordinate
                cur_s = self.cur_s
                ot_distance = (obs.s_center - cur_s) % self.gb_max_s
                rel_speed = np.clip(self.gb_scaled_wpnts.wpnts[int(
                    cur_s * 10)].vx_mps - obs.vs, 0.1, 10)
                ot_time_distance = np.clip(ot_distance / rel_speed, 0, 5) * 0.5

                delta_s = ot_time_distance * obs.vs
                delta_d = ot_time_distance * obs.vd
                delta_d = -(obs.d_center + delta_d) * \
                    np.exp(-np.abs(self.kd_obs_pred * obs.d_center))

            elif mode == "adaptive_velheuristic":
                opponent_scaler = 0.7
                cur_s = self.cur_s
                ego_speed = self.gb_scaled_wpnts.wpnts[int(cur_s * 10)].vx_mps

                # distance in s coordinate
                ot_distance = (obs.s_center - cur_s) % self.gb_max_s
                rel_speed = (1 - opponent_scaler) * ego_speed
                ot_time_distance = np.clip(ot_distance / rel_speed, 0, 5)

                delta_s = ot_time_distance * opponent_scaler * ego_speed
                delta_d = -(obs.d_center) * \
                    np.exp(-np.abs(self.kd_obs_pred * obs.d_center))

            # propagate opponent by constant time
            elif mode == "constant":
                delta_s = self.fixed_pred_time * obs.vs
                delta_d = self.fixed_pred_time * obs.vd
                # delta_d = -(obs.d_center+delta_d)*np.exp(-np.abs(self.kd_obs_pred*obs.d_center))

            elif mode == "heuristic":
                # distance in s coordinate
                ot_distance = (obs.s_center - self.cur_s) % self.gb_max_s
                rel_speed = 3
                ot_time_distance = ot_distance / rel_speed

                delta_d = ot_time_distance * obs.vd
                delta_d = -(obs.d_center + delta_d) * \
                    np.exp(-np.abs(self.kd_obs_pred * obs.d_center))

            # update
            obs.s_start += delta_s
            obs.s_center += delta_s
            obs.s_end += delta_s
            obs.s_start %= self.gb_max_s
            obs.s_center %= self.gb_max_s
            obs.s_end %= self.gb_max_s

            obs.d_left += delta_d
            obs.d_center += delta_d
            obs.d_right += delta_d

            resp = self.converter.get_cartesian([obs.s_center], [obs.d_center])

            marker = self.xy_to_point(resp[0], resp[1], opponent=True)
            self.pub_propagated.publish(marker)

        return obs

    def _check_ot_side_possible(self, more_space) -> bool:
        # [변경] 원본은 |cur_d| > 0.5일 때 반대편 전환을 금지했으나, 정적 장애물 회피 중단(abort) 방지를 위해 항상 허용
        # Never abort avoidance path for static obstacles; always allow side-switching
        return True

    # [변경/확장] 단순 좌/우 여유 비교(원본)에서 확장:
    # 1) 장애물 전후 footprint 구간의 최소 벽 거리로 좌/우 통과 가능 여부(pass_left, pass_right) 판정
    # 2) 전방(-0.6m~+2.5m) 벽면 협소(pinch) 감지 및 곡률 보정(curv_bonus) 반영
    # 3) 장애물 근접 시 회피 방향·오프셋(committed_single_d) 잠금으로 급플립 방지
    def _more_space(self, obstacle: Obstacle, gb_wpnts: List[Any], gb_idxs: List[int]) -> Tuple[str, float, bool, bool]:
        # Signed longitudinal distance to obstacle center
        dist_to_obs = (obstacle.s_center - self.cur_s) % self.gb_max_s
        if dist_to_obs > self.gb_max_s / 2.0:
            dist_to_obs -= self.gb_max_s

        wpnt_dist = float(gb_wpnts[1].s_m - gb_wpnts[0].s_m) if len(gb_wpnts) > 1 else 0.1

        # Evaluate track boundary across the obstacle footprint
        safe_wall_m = 0.25
        obs_half = max(0.20, (obstacle.d_left - obstacle.d_right) / 2.0)
        obs_d_left = obstacle.d_center + obs_half
        obs_d_right = obstacle.d_center - obs_half

        obs_wpnt_idxs = [(gb_idxs[0] + k) % self.gb_max_idx for k in range(-2, 3)]
        d_left_obs = float(np.min([gb_wpnts[idx].d_left for idx in obs_wpnt_idxs]))
        d_right_obs = float(np.min([gb_wpnts[idx].d_right for idx in obs_wpnt_idxs]))

        wall_m = 0.15
        car_squeeze = 0.18 if (abs(obstacle.d_center) > 0.05) else 0.22
        gap_left = (d_left_obs - wall_m) - obs_d_left
        gap_right = obs_d_right + (d_right_obs - wall_m)

        pass_left = gap_left >= car_squeeze
        pass_right = gap_right >= car_squeeze

        # Hairpin 1 (s in [13.5, 16.7]): inner left wall is pinched (dl <= 0.55m), left clamp is d <= 0.05m.
        # Passing left is physically impossible unless obstacle is far to the right (obs_d_left < -0.35m).
        if 13.5 <= (obstacle.s_center % self.gb_max_s) <= 16.7:
            if obs_d_left >= -0.35:
                pass_left = False

        # Physical track boundaries at the obstacle apex
        track_left_bnd = float(gb_wpnts[gb_idxs[0]].d_left)
        track_right_bnd = -float(gb_wpnts[gb_idxs[0]].d_right)
        max_safe_left = max(0.05, track_left_bnd - safe_wall_m)
        max_safe_right = min(-0.05, track_right_bnd + safe_wall_m)

        room_left = max_safe_left - obs_d_left
        room_right = obs_d_right - max_safe_right

        # Check track width around and ahead through the evasion exit (-0.6m to +2.5m) for severe wall pinches
        app_idxs = [(gb_idxs[0] + k) % self.gb_max_idx for k in range(-int(0.6 / wpnt_dist), int(2.5 / wpnt_dist) + 1)]
        dr_local = float(np.min([gb_wpnts[idx].d_right for idx in app_idxs]))
        dl_local = float(np.min([gb_wpnts[idx].d_left for idx in app_idxs]))

        has_pinch_r = (dr_local < 0.60 and obstacle.d_center <= 0.20 and pass_left and gap_left >= 0.28)
        has_pinch_l = (dl_local < 0.60 and obstacle.d_center >= -0.20 and pass_right and gap_right >= 0.28)

        # Candidate apexes: safely achieve required evasion clearance, centering in corridor when tight
        apex_idxs = [(gb_idxs[0] + k) % self.gb_max_idx for k in range(-2, 3)]
        base_clearance = max(self.evasion_dist, 0.48)
        mean_k = float(np.mean([gb_wpnts[idx].kappa_radpm for idx in apex_idxs]))
        obs_s_mod_cur = obstacle.s_center % self.gb_max_s
        curv_bonus_l = 0.0 if (6.0 <= obs_s_mod_cur <= 11.0) else min(0.28, 0.35 * max(0.0, -mean_k - 0.25))
        curv_bonus_r = min(0.28, 0.35 * max(0.0, mean_k - 0.25))

        # When obstacle is off-center near raceline (-0.45 <= obs_d_left < -0.05), passing left towards raceline
        # requires only minimal offset to clear obstacle edge without pushing into opposite wall (User Request 1):
        if -0.45 <= obs_d_left < -0.05:
            req_d = obs_d_left + 0.42
            d_apex_left = float(np.clip(max(0.12, req_d), obs_d_left + 0.38, max_safe_left))
        elif obs_d_left < -0.45:
            d_apex_left = 0.0
        elif 6.0 <= obs_s_mod_cur <= 11.0:
            d_apex_left = float(np.clip(obs_d_left + 0.44, max(0.15, obs_d_left + 0.38), max_safe_left))
        else:
            corridor_w_l = track_left_bnd - obs_d_left
            target_left = obs_d_left + base_clearance + curv_bonus_l
            if corridor_w_l > 0.85:
                mid_l = (obs_d_left + max_safe_left) / 2.0
                d_apex_left = float(np.clip(min(target_left + 0.10, mid_l), obs_d_left + 0.45, max_safe_left))
            elif corridor_w_l < 1.0:
                mid_l = (obs_d_left + track_left_bnd) / 2.0
                d_apex_left = float(np.clip(mid_l, obs_d_left + 0.22, max_safe_left))
            elif target_left > max_safe_left:
                d_apex_left = min(max_safe_left, max(obs_d_left + 0.30, (obs_d_left + track_left_bnd) / 2.0))
            else:
                d_apex_left = target_left

        if 0.05 < obs_d_right <= 0.45:
            req_d = obs_d_right - 0.38
            d_apex_right = float(np.clip(min(-0.08, req_d), max_safe_right, obs_d_right - 0.35))
        elif obs_d_right > 0.45:
            d_apex_right = 0.0
        else:
            corridor_w_r = obs_d_right - track_right_bnd
            target_right = obs_d_right - (base_clearance + curv_bonus_r)
            if 24.5 <= (obstacle.s_center % self.gb_max_s) <= 26.5 and obs_d_right >= -0.10:
                d_apex_right = max(max_safe_right + 0.08, max(-0.36, obs_d_right - 0.26))
            elif corridor_w_r > 0.85:
                mid_r = (obs_d_right + max_safe_right) / 2.0
                d_apex_right = float(np.clip(max(target_right - 0.10, mid_r), max_safe_right, obs_d_right - 0.45))
            elif corridor_w_r < 1.0:
                d_apex_right = max(max_safe_right, min(obs_d_right - 0.25, (obs_d_right + max_safe_right) / 2.0))
            elif target_right < max_safe_right:
                d_apex_right = max(max_safe_right, min(obs_d_right - 0.30, (obs_d_right + track_right_bnd) / 2.0))
            else:
                d_apex_right = target_right

        # When close to the obstacle, maintain side lock unconditionally while clearing (-0.80m <= dist_to_obs < 1.4m),
        # or when actively clearing a chicane partner, or conditionally within 2.5m
        is_clearing_partner = getattr(self, 'is_clearing_chicane_partner', False)
        is_current_obs = hasattr(self, 'current_evasion_obs_id') and (self.current_evasion_obs_id == obstacle.id)
        if (is_current_obs or is_clearing_partner) and self.last_ot_side != "":
            if (-0.80 <= dist_to_obs < 1.4) or (is_clearing_partner and dist_to_obs < 2.2):
                # Within close range of the obstacle, NEVER flip side across its front face!
                chosen_d = d_apex_right if self.last_ot_side == "right" else d_apex_left
                if hasattr(self, 'committed_single_d') and self.committed_single_d is not None:
                    if self.last_ot_side == "left":
                        chosen_d = max(d_apex_left, self.committed_single_d)
                    else:
                        chosen_d = min(d_apex_right, self.committed_single_d)

                # Guarantee: evasion apex clears obstacle edge while respecting tight corridors
                if self.last_ot_side == "left":
                    corridor_w = track_left_bnd - obs_d_left
                    if corridor_w < 0.85:
                        mid_l = (obs_d_left + track_left_bnd) / 2.0
                        chosen_d = float(np.clip(mid_l, obs_d_left + 0.22, max_safe_left))
                    else:
                        chosen_d = max(chosen_d, obs_d_left + 0.38)
                        chosen_d = min(chosen_d, max_safe_left)
                else:
                    corridor_w = obs_d_right - track_right_bnd
                    if 24.5 <= (obstacle.s_center % self.gb_max_s) <= 26.5 and obs_d_right >= -0.10:
                        chosen_d = max(max_safe_right + 0.08, max(-0.36, obs_d_right - 0.26))
                    elif corridor_w < 0.85:
                        chosen_d = max(max_safe_right, min(obs_d_right - 0.25, (obs_d_right + max_safe_right) / 2.0))
                    else:
                        chosen_d = min(chosen_d, obs_d_right - 0.38)
                        chosen_d = max(chosen_d, max_safe_right)
                self.committed_single_d = chosen_d
                return self.last_ot_side, chosen_d, pass_left, pass_right
            elif 1.4 <= dist_to_obs < 4.0:
                # Once an evasion side is chosen and committed, maintain that side as long as it remains passable
                # Wall pinch override: never steer into a pinched approach wall
                if has_pinch_r and pass_left and self.last_ot_side != "right":
                    return "left", d_apex_left, pass_left, pass_right
                elif has_pinch_l and pass_right and self.last_ot_side != "left":
                    return "right", d_apex_right, pass_left, pass_right
                elif self.last_ot_side == "left" and pass_left:
                    chosen_d = d_apex_left
                    if hasattr(self, 'committed_single_d') and self.committed_single_d is not None:
                        chosen_d = max(d_apex_left, self.committed_single_d)
                    corridor_w = track_left_bnd - obs_d_left
                    if corridor_w < 0.85:
                        mid_l = (obs_d_left + track_left_bnd) / 2.0
                        chosen_d = float(np.clip(mid_l, obs_d_left + 0.22, max_safe_left))
                    else:
                        chosen_d = max(chosen_d, obs_d_left + 0.38)
                        chosen_d = min(chosen_d, max_safe_left)
                    self.committed_single_d = chosen_d
                    return "left", chosen_d, pass_left, pass_right
                elif self.last_ot_side == "right" and pass_right:
                    chosen_d = d_apex_right
                    if hasattr(self, 'committed_single_d') and self.committed_single_d is not None:
                        chosen_d = min(d_apex_right, self.committed_single_d)
                    corridor_w = obs_d_right - track_right_bnd
                    if 24.5 <= (obstacle.s_center % self.gb_max_s) <= 26.5 and obs_d_right >= -0.10:
                        chosen_d = max(max_safe_right + 0.08, max(-0.36, obs_d_right - 0.26))
                    elif corridor_w < 0.85:
                        chosen_d = max(max_safe_right, min(obs_d_right - 0.25, (obs_d_right + max_safe_right) / 2.0))
                    else:
                        chosen_d = min(chosen_d, obs_d_right - 0.38)
                        chosen_d = max(chosen_d, max_safe_right)
                    self.committed_single_d = chosen_d
                    return "right", chosen_d, pass_left, pass_right
                elif self.last_ot_side == "left" and not pass_left and pass_right:
                    return "right", d_apex_right, pass_left, pass_right
                elif self.last_ot_side == "right" and not pass_right and pass_left:
                    return "left", d_apex_left, pass_left, pass_right

        # Geometric section-specific evasion constraints (when not already committed/close):
        obs_s_mod = obstacle.s_center % self.gb_max_s
        # Hairpin 1: inner left wall is pinched (dl <= 0.55m), outer right track is wide (dr >= 1.70m)
        if 13.5 <= obs_s_mod <= 16.7 and pass_right and obs_d_left >= -0.35:
            return "right", d_apex_right, pass_left, pass_right
        # [rpp_model_2 변경 1] 헤어핀 1 탈출 구간(s=16.7~17.8m) 우측 넓은 통로 우선 규칙 추가:
        # rpp_model_1에서는 s=17.10까지 이어지는 좌측 벽면 클램핑 구간에 걸려 좌측 조기 진입이 막히는 문제가 있었음.
        # 우측 통과가 가능하고 여유 폭이 충분(gap_right >= 0.45m)하며 좌측보다 넓으면 우측 회피를 우선 선택.
        if 16.7 < obs_s_mod <= 17.8 and pass_right and gap_right >= 0.45 and gap_right > gap_left:
            return "right", d_apex_right, pass_left, pass_right

        # [rpp_model_3 변경 1] 헤어핀 2 정점(s=22.8~24.05m) 우측 외측 회피 규칙 추가 및 마지막 코너 출구 범위 보정:
        # - 헤어핀 2 내측 좌벽은 max_l=0.08로 강하게 제한되므로 장애물이 좌측에 걸칠 때 외측(우측) 통과 우선
        # - s=43.0~46.0m 구간은 좌측(외측)이 1.7~3.3m로 넓고 우측이 0.45m로 좁아, 우측 강제 기준을 >43.0에서 >46.0으로 조정
        if 22.8 <= obs_s_mod <= 24.05 and pass_right and obs_d_left > -0.25:
            return "right", d_apex_right, pass_left, pass_right

        # Hairpin 2 exit: if left passage has plenty of clearance (gap_left >= 0.28), take left; otherwise take right
        if 24.0 <= obs_s_mod <= 26.5 and pass_left and gap_left >= 0.28 and (self.cur_d is None or self.cur_d > -0.20):
            return "left", d_apex_left, pass_left, pass_right

        if (obs_s_mod < 4.6 or obs_s_mod > 46.0) and pass_right and gap_right >= 0.28 and (obstacle.d_center >= -0.05 or (self.cur_d is None or self.cur_d < 0.20)):
            return "right", d_apex_right, pass_left, pass_right

        # When deciding or re-evaluating side:
        if pass_left and pass_right:
            # 1. Local wall pinch override:
            if has_pinch_r:
                return "left", d_apex_left, pass_left, pass_right
            elif has_pinch_l:
                return "right", d_apex_right, pass_left, pass_right

            # 2. If obstacle is already well off-center (leaving raceline open with >=0.35m clearance),
            # stay on the raceline side instead of crossing the obstacle to a far outer wall:
            if obs_d_right >= 0.15 and pass_right and gap_right >= 0.35:
                return "right", d_apex_right, pass_left, pass_right
            elif obs_d_left <= -0.15 and pass_left and gap_left >= 0.35:
                return "left", d_apex_left, pass_left, pass_right

            # 3. Strongly prefer the significantly wider passage side:
            # If one passage has a tight gap (<0.28m) or the other is significantly wider, take the wider side!
            if (gap_right >= gap_left + 0.15) or (gap_left < 0.28 and gap_right >= 0.32):
                return "right", d_apex_right, pass_left, pass_right
            elif (gap_left >= gap_right + 0.15) or (gap_right < 0.28 and gap_left >= 0.32):
                return "left", d_apex_left, pass_left, pass_right

            # 4. If obstacle is noticeably off-center and both passages have comfortable clearance (>=0.28m),
            # prefer evading away from obstacle towards raceline (User Request 3 & 7):
            if obstacle.d_center > 0.05 and pass_right and gap_right >= 0.28:
                return "right", d_apex_right, pass_left, pass_right
            elif obstacle.d_center < -0.05 and pass_left and gap_left >= 0.28:
                return "left", d_apex_left, pass_left, pass_right

            # 4. In sharp curves when both passages have similar width, prefer the outside of the curve:
            if mean_k < -0.25 and gap_left >= 0.35:
                return "left", d_apex_left, pass_left, pass_right
            elif mean_k > 0.25 and gap_right >= 0.35:
                return "right", d_apex_right, pass_left, pass_right

            # 5. Prefer the slightly wider side:
            if gap_right >= gap_left:
                return "right", d_apex_right, pass_left, pass_right
            else:
                return "left", d_apex_left, pass_left, pass_right
        elif pass_left:
            return "left", d_apex_left, pass_left, pass_right
        elif pass_right:
            return "right", d_apex_right, pass_left, pass_right
        else:
            return ("left", max_safe_left, pass_left, pass_right) if gap_left >= gap_right else ("right", max_safe_right, pass_left, pass_right)

    #################### MAIN FUNCTIONS####################
    def spliner_loop(self):
        # Main loop for the spliner node
        if self.measuring:
            start = time.perf_counter()

        # Sample data
        obs = self.obs
        gb_scaled_wpnts = self.gb_scaled_wpnts.wpnts
        wpnts = OTWpntArray()
        mrks = MarkerArray()

        # If obs then do splining around it
        if len(obs.obstacles) > 0:
            wpnts, mrks = self.do_spline(
                obstacles=obs, gb_wpnts=gb_scaled_wpnts)
        # Else delete spline markers
        else:
            # [추가] 전방 장애물이 사라지면 시케인·방향 잠금 상태 변수를 모두 초기화
            self.current_evasion_obs_id = None
            self.current_evasion_obs_s = None
            self.current_evasion_obs_d = None
            self.last_ot_side = ""
            self.current_chicane_side2 = ""
            self.expected_chicane_obs2_id = None
            self.expected_chicane_obs2_s = None
            self.expected_chicane_obs2_d = None
            self.is_clearing_chicane_partner = False
            self.committed_d_apex1 = None
            self.committed_d_apex2 = None
            self.committed_single_d = None
            del_mrk = Marker()
            del_mrk.header.stamp = self.get_clock().now().to_msg()
            del_mrk.action = Marker.DELETEALL
            mrks.markers.append(del_mrk)

        # Publish wpnts and markers
        if self.measuring:
            end = time.perf_counter()
            self.latency_pub.publish(end - start)
        self.evasion_pub.publish(wpnts)
        # [변경] RViz 등 시각화 구독자가 있을 때만 마커를 퍼블리시해 불필요한 CPU 부하 절감
        if self.mrks_pub.get_subscription_count() > 0:
            self.mrks_pub.publish(mrks)

    def do_spline(self, obstacles: ObstacleArray, gb_wpnts: WpntArray) -> Tuple[WpntArray, MarkerArray]:
        """
        Creates an evasion trajectory for the closest obstacle by splining between pre- and post-apex points.
        """
        # Return wpnts and markers
        mrks = MarkerArray()
        wpnts = OTWpntArray()

        # Get spacing between wpnts for rough approximations
        wpnt_dist = gb_wpnts[1].s_m - gb_wpnts[0].s_m

        # Only use obstacles that are within a threshold of the raceline, else we don't care about them
        close_obs = self._obs_filtering(obstacles=obstacles)

        # If there are obstacles within the lookahead distance, then we need to generate an evasion trajectory
        if len(close_obs) > 0:
            # [추가] 이전 프레임과 동일 장애물인지(ID 또는 s/d 근접) 또는 시케인 2번 파트너로 넘어온 것인지 판별하여
            # 회피 방향(last_ot_side)과 확정 오프셋(committed_single_d)을 끊김 없이 승계·초기화
            # close_obs is already sorted in longitudinal order relative to ego car
            sorted_obs = close_obs
            closest_obs = sorted_obs[0]
            obs_s = (closest_obs.s_end + closest_obs.s_start) / 2.0 if closest_obs.s_end >= closest_obs.s_start else (closest_obs.s_end + self.gb_max_s + closest_obs.s_start) / 2.0
            obs_s_mod = obs_s % self.gb_max_s
            is_same_obs = False
            if hasattr(self, 'current_evasion_obs_id') and (self.current_evasion_obs_id == closest_obs.id):
                is_same_obs = True
            elif hasattr(self, 'current_evasion_obs_s') and self.current_evasion_obs_s is not None:
                ds_prev = abs(obs_s_mod - self.current_evasion_obs_s)
                ds_prev = min(ds_prev, self.gb_max_s - ds_prev)
                dd_prev = abs(closest_obs.d_center - getattr(self, 'current_evasion_obs_d', 0.0))
                if ds_prev < 0.85 and dd_prev < 0.60:
                    is_same_obs = True

            self.current_evasion_obs_id = closest_obs.id
            self.current_evasion_obs_s = obs_s_mod
            self.current_evasion_obs_d = closest_obs.d_center

            if not is_same_obs:
                s_dist = (obs_s - self.cur_s) % self.gb_max_s
                if s_dist > self.gb_max_s / 2.0:
                    s_dist -= self.gb_max_s
                is_partner = False
                if hasattr(self, 'expected_chicane_obs2_s') and self.expected_chicane_obs2_s is not None:
                    ds_part = abs(obs_s_mod - self.expected_chicane_obs2_s)
                    ds_part = min(ds_part, self.gb_max_s - ds_part)
                    dd_part = abs(closest_obs.d_center - getattr(self, 'expected_chicane_obs2_d', 0.0))
                    if ds_part < 0.45 and dd_part < 0.35:
                        is_partner = True
                elif hasattr(self, 'expected_chicane_obs2_id') and (self.expected_chicane_obs2_id == closest_obs.id):
                    is_partner = True
                if is_partner and hasattr(self, 'current_chicane_side2') and self.current_chicane_side2 in ("left", "right") and (-0.4 <= s_dist < 3.5):
                    self.last_ot_side = self.current_chicane_side2
                    self.is_clearing_chicane_partner = True
                    if hasattr(self, 'committed_d_apex2') and self.committed_d_apex2 is not None:
                        self.committed_single_d = self.committed_d_apex2
                else:
                    self.last_ot_side = ""
                    self.is_clearing_chicane_partner = False
                    self.committed_single_d = None
                self.current_chicane_side2 = ""
                self.expected_chicane_obs2_id = None
                self.expected_chicane_obs2_s = None
                self.expected_chicane_obs2_d = None
                self.committed_d_apex1 = None
                self.committed_d_apex2 = None
                self.cached_chicane_obs2 = None
                self.cached_chicane_obs2_time_sec = 0.0

            # [추가] 장애물별 언래핑 apex s, 전방 2m 곡률 기반 외측 방향(outside), 회피 방향/오프셋을 일괄 계산하는 헬퍼
            # Helper to compute unwrapped apex s and evasion side/d_apex for an obstacle
            def compute_obs_apex(obs_item, ref_s=None):
                if obs_item.s_end < obs_item.s_start:
                    s_ap = (obs_item.s_end + self.gb_max_s + obs_item.s_start) / 2.0
                else:
                    s_ap = (obs_item.s_end + obs_item.s_start) / 2.0
                if ref_s is None:
                    ref_s = self.cur_s
                s_diff = (s_ap - ref_s) % self.gb_max_s
                if s_diff > self.gb_max_s / 2.0:
                    s_diff -= self.gb_max_s
                s_ap = ref_s + s_diff
                idxs = [int((s_ap % self.gb_max_s) / wpnt_dist + i) % self.gb_max_idx for i in range(20)]
                k_arr = np.array([gb_wpnts[idx].kappa_radpm for idx in idxs])
                out_side = "left" if np.sum(k_arr) < 0 else "right"
                m_space, d_ap, p_l, p_r = self._more_space(obs_item, gb_wpnts, idxs)
                return s_ap, idxs, out_side, m_space, d_ap, p_l, p_r

            s_apex, gb_idxs, outside, more_space, d_apex, pass_l1, pass_r1 = compute_obs_apex(closest_obs)
            max_safe_l1 = max(0.05, float(gb_wpnts[gb_idxs[0]].d_left) - 0.25)
            max_safe_r1 = -max(0.05, float(gb_wpnts[gb_idxs[0]].d_right) - 0.25)

            # Choose wpnts from global trajectory for splining with velocity
            evasion_points = []
            scale_spd = np.clip(1.0 + 0.5 * (self.cur_vs / self.gb_vmax), 1.0, 1.35)
            out_mult = 1.35 if outside == more_space else 1.0

            # [추가] 6.0m 이내 연속 2장애물(시케인) 통합 회피 로직:
            # 공통 통로(can_common_l/r) vs 교차 시케인(is_alt) 판별, 방향 잠금, 안전 apex(calc_safe_apex) 산출
            # Check if there is a sequential second obstacle (Chicane / multi-obstacle) within merging distance
            second_obs_info = None
            if len(sorted_obs) > 1:
                s_apex_2, gb_idxs_2, outside_2, more_space_2, d_apex_2, pass_l2, pass_r2 = compute_obs_apex(
                    sorted_obs[1], ref_s=s_apex
                )
                gap_s = s_apex_2 - s_apex
                max_merge_gap = 6.0
                if 0.3 < gap_s < max_merge_gap:
                    # Longitudinal distance to apex 1 & 2
                    dist_to_apex1 = (s_apex - self.cur_s) % self.gb_max_s
                    if dist_to_apex1 > self.gb_max_s / 2.0:
                        dist_to_apex1 -= self.gb_max_s
                    dist_to_apex2 = (s_apex_2 - self.cur_s) % self.gb_max_s
                    if dist_to_apex2 > self.gb_max_s / 2.0:
                        dist_to_apex2 -= self.gb_max_s

                    already_displaced_obs1 = (
                        self.cur_d is not None and (
                            (self.last_ot_side == "right" and (self.cur_d <= -0.15 or self.cur_d < closest_obs.d_center - 0.10)) or
                            (self.last_ot_side == "left" and (self.cur_d >= 0.15 or self.cur_d > closest_obs.d_center + 0.10))
                        )
                    )
                    eff_keep_range = 2.80 if already_displaced_obs1 else 2.50
                    if dist_to_apex1 >= eff_keep_range and self.last_ot_side != "":
                        self.last_ot_side = ""
                        self.committed_single_d = None
                        s_apex, gb_idxs, outside, more_space, d_apex, pass_l1, pass_r1 = compute_obs_apex(closest_obs)

                    # Unified Corridor Selection for Sequential Obstacles:
                    track_l1 = float(gb_wpnts[gb_idxs[0]].d_left)
                    track_r1 = -float(gb_wpnts[gb_idxs[0]].d_right)
                    track_l2 = float(gb_wpnts[gb_idxs_2[0]].d_left)
                    track_r2 = -float(gb_wpnts[gb_idxs_2[0]].d_right)

                    max_safe_l1 = max(0.05, track_l1 - 0.25)
                    max_safe_r1 = min(-0.05, track_r1 + 0.25)
                    max_safe_l2 = max(0.05, track_l2 - 0.25)
                    max_safe_r2 = min(-0.05, track_r2 + 0.25)

                    def calc_safe_apex(side_choice, dl_edge, dr_edge, safe_l, safe_r, clr, k_mean=0.0, tr_l=None, tr_r=None, is_alt=False, s_target=None):
                        s_eff = s_apex if s_target is None else s_target
                        s_eff_mod = s_eff % self.gb_max_s
                        if side_choice == "left":
                            if is_alt and gap_s < 1.6:
                                corridor_w = safe_l - dl_edge
                                if corridor_w > 0.45:
                                    # User Requests 5, 6, 8: Safely moved left into wide corridor before entering chicane
                                    req_offset = 0.42 if gap_s < 1.30 else 0.50
                                    target = min(safe_l - 0.10, dl_edge + req_offset)
                                else:
                                    target = dl_edge + clr
                            elif -0.45 <= dl_edge < -0.05:
                                target = max(0.08, dl_edge + 0.38)
                            elif dl_edge < -0.45:
                                target = 0.0
                            else:
                                c_bonus = 0.0 if gap_s < 1.5 else min(0.28, 0.35 * max(0.0, -k_mean - 0.25))
                                target = dl_edge + max(clr, 0.55) + c_bonus
                                corridor_w = safe_l - dl_edge
                                if corridor_w > 0.85:
                                    mid = (dl_edge + safe_l) / 2.0
                                    target = max(target, min(mid, dl_edge + 0.65))
                                elif tr_l is not None and (tr_l - dl_edge) < 1.0:
                                    mid = (dl_edge + tr_l) / 2.0
                                    target = float(np.clip(mid, dl_edge + 0.20, safe_l))
                            if target > safe_l:
                                target = safe_l
                            return float(np.clip(target, -0.05, safe_l))
                        elif side_choice == "right":
                            if 24.5 <= s_eff_mod <= 26.5 and dr_edge >= -0.10:
                                target = max(safe_r + 0.08, max(-0.36, dr_edge - 0.26))
                            elif 13.5 <= s_eff_mod <= 16.7:
                                # Hairpin 1: outer right track is wide (dr >= 1.70m)
                                target = max(safe_r, min(-0.45, dr_edge - 0.40))
                            elif is_alt and gap_s < 1.6:
                                corridor_w = dr_edge - safe_r
                                if corridor_w > 0.45:
                                    # User Request 9: Safely centered in right corridor between obstacles
                                    target = max(safe_r + 0.10, dr_edge - 0.36)
                                else:
                                    target = dr_edge - clr
                            elif 0.05 < dr_edge <= 0.45:
                                target = min(-0.08, dr_edge - 0.38)
                            elif dr_edge > 0.45:
                                target = 0.0
                            else:
                                c_bonus = 0.0 if gap_s < 1.5 else min(0.28, 0.35 * max(0.0, k_mean - 0.25))
                                target = dr_edge - (max(clr, 0.55) + c_bonus)
                                corridor_w = dr_edge - safe_r
                                if corridor_w > 0.85:
                                    mid = (dr_edge + safe_r) / 2.0
                                    target = min(target, max(mid, dr_edge - 0.65))
                                elif tr_r is not None and (dr_edge - tr_r) < 1.0:
                                    mid = (dr_edge + tr_r) / 2.0
                                    target = float(np.clip(mid, safe_r, dr_edge - 0.20))
                            if 24.5 <= s_eff_mod <= 26.5 and dr_edge >= -0.10:
                                target = max(target, -0.36)
                            if target < safe_r:
                                target = safe_r
                            return float(np.clip(target, safe_r, 0.05))
                        else:
                            return safe_l if (safe_l - dl_edge) >= (dr_edge - safe_r) else safe_r

                    obs1_half = max(0.20, (closest_obs.d_left - closest_obs.d_right) / 2.0)
                    obs2_half = max(0.20, (sorted_obs[1].d_left - sorted_obs[1].d_right) / 2.0)
                    obs1_dl = closest_obs.d_center + obs1_half
                    obs1_dr = closest_obs.d_center - obs1_half
                    obs2_dl = sorted_obs[1].d_center + obs2_half
                    obs2_dr = sorted_obs[1].d_center - obs2_half

                    obs1_wpnt_idxs = [(gb_idxs[0] + k) % self.gb_max_idx for k in range(-2, 3)]
                    obs2_wpnt_idxs = [(gb_idxs_2[0] + k) % self.gb_max_idx for k in range(-2, 3)]

                    d_left_obs1 = float(np.min([gb_wpnts[idx].d_left for idx in obs1_wpnt_idxs]))
                    d_right_obs1 = float(np.min([gb_wpnts[idx].d_right for idx in obs1_wpnt_idxs]))
                    d_left_obs2 = float(np.min([gb_wpnts[idx].d_left for idx in obs2_wpnt_idxs]))
                    d_right_obs2 = float(np.min([gb_wpnts[idx].d_right for idx in obs2_wpnt_idxs]))

                    wall_m = 0.15
                    car_squeeze = 0.17 if gap_s < 1.6 else 0.30

                    left_g1 = (d_left_obs1 - wall_m) - obs1_dl
                    right_g1 = obs1_dr + (d_right_obs1 - wall_m)
                    left_g2 = (d_left_obs2 - wall_m) - obs2_dl
                    right_g2 = obs2_dr + (d_right_obs2 - wall_m)

                    corridor_l = min(left_g1, left_g2)
                    corridor_r = min(right_g1, right_g2)

                    pass_l1 = left_g1 >= car_squeeze
                    pass_r1 = right_g1 >= car_squeeze
                    pass_side2_l = left_g2 >= car_squeeze
                    pass_side2_r = right_g2 >= car_squeeze

                    # [rpp_model_3 변경 2] 다중 장애물(시케인) 판단에도 헤어핀 1(13.5~16.7m)·헤어핀 2(22.8~24.05m)
                    # 내측 좌벽 하드 클램핑(max_l<=0.08) 반영: 우측 통과가 가능하면 좌측 통과 가능 플래그(pass_l1/pass_side2_l)를 비활성화
                    obs1_s_mod_chk = s_apex % self.gb_max_s
                    obs2_s_mod_chk = s_apex_2 % self.gb_max_s
                    if ((13.5 <= obs1_s_mod_chk <= 16.7) or (22.8 <= obs1_s_mod_chk <= 24.05)) and obs1_dl > -0.25 and pass_r1:
                        pass_l1 = False
                    if ((13.5 <= obs2_s_mod_chk <= 16.7) or (22.8 <= obs2_s_mod_chk <= 24.05)) and obs2_dl > -0.25 and pass_side2_r:
                        pass_side2_l = False

                    is_opp_sides = (
                        (closest_obs.d_center * sorted_obs[1].d_center < -0.05)
                        or (pass_l1 and not pass_r1 and pass_side2_r and not pass_side2_l)
                        or (pass_r1 and not pass_l1 and pass_side2_l and not pass_side2_r)
                        or (pass_l1 and pass_side2_r and (not pass_r1 or not pass_side2_l))
                        or (pass_r1 and pass_side2_l and (not pass_l1 or not pass_side2_r))
                    )

                    # A common corridor requires that BOTH obstacles are passable on that side!
                    min_com = 0.30 if gap_s < 1.6 else 0.32
                    can_common_l = pass_l1 and pass_side2_l and (corridor_l >= min_com)
                    can_common_r = pass_r1 and pass_side2_r and (corridor_r >= min_com)

                    k_mean1 = float(np.mean([gb_wpnts[idx].kappa_radpm for idx in gb_idxs[:5]]))
                    k_mean2 = float(np.mean([gb_wpnts[idx].kappa_radpm for idx in gb_idxs_2[:5]]))

                    self.get_logger().info(
                        f"[CHICANE_DBG] gap_s={gap_s:.2f}, cL={corridor_l:.2f}, cR={corridor_r:.2f}, "
                        f"lg1={left_g1:.2f}, lg2={left_g2:.2f}, rg1={right_g1:.2f}, rg2={right_g2:.2f}, "
                        f"can_cL={can_common_l}, can_cR={can_common_r}, last_side={self.last_ot_side}, "
                        f"cur_chicane2={getattr(self, 'current_chicane_side2', None)}"
                    )

                    lead_entry = max(2.6, 2.0 * scale_spd)
                    commit_range = 1.4

                    has_chicane_commit = getattr(self, 'current_chicane_side2', '') in ("left", "right")
                    eff_commit_range = max(commit_range, 1.80) if already_displaced_obs1 else (commit_range if has_chicane_commit else 0.80)
                    is_committed_obs1 = (self.last_ot_side != "") and (already_displaced_obs1 or (dist_to_apex1 < eff_commit_range and dist_to_apex2 > -0.80))

                    obs1_passable_l = can_common_l or pass_l1
                    obs1_passable_r = can_common_r or pass_r1

                    # Check track width across the obstacle corridor for severe wall pinches
                    app_len1 = min(2.0, max(0.8, gap_s * 0.6))
                    app_idxs_1 = [(gb_idxs[0] + k) % self.gb_max_idx for k in range(-int(0.6 / wpnt_dist), int(app_len1 / wpnt_dist) + 1)]
                    dr_local1 = float(np.min([gb_wpnts[idx].d_right for idx in app_idxs_1]))
                    dl_local1 = float(np.min([gb_wpnts[idx].d_left for idx in app_idxs_1]))

                    app_idxs_2 = [(gb_idxs_2[0] + k) % self.gb_max_idx for k in range(-int(0.6 / wpnt_dist), int(2.0 / wpnt_dist) + 1)]
                    dr_local2 = float(np.min([gb_wpnts[idx].d_right for idx in app_idxs_2]))
                    dl_local2 = float(np.min([gb_wpnts[idx].d_left for idx in app_idxs_2]))

                    chicane_pinch_r = (dr_local1 < 0.60 and pass_l1 and left_g1 >= 0.28)
                    chicane_pinch_l = (dl_local1 < 0.60 and pass_r1 and right_g1 >= 0.28)

                    obs2_only_r = pass_side2_r and (not pass_side2_l or left_g2 < 0.28)
                    obs2_only_l = pass_side2_l and (not pass_side2_r or right_g2 < 0.28)
                    obs1_can_r = pass_r1 and (right_g1 >= 0.28)
                    obs1_can_l = pass_l1 and (left_g1 >= 0.28)

                    obs1_only_l = obs1_can_l and (not obs1_can_r or right_g1 < 0.25 or left_g1 >= right_g1 + 0.35)
                    obs1_only_r = obs1_can_r and (not obs1_can_l or left_g1 < 0.25 or right_g1 >= left_g1 + 0.35)

                    is_forced_chicane_lr = (not obs1_can_r and obs1_can_l) and obs2_only_r
                    is_forced_chicane_rl = (not obs1_can_l and obs1_can_r) and obs2_only_l

                    cur_d_val = self.cur_d if self.cur_d is not None else 0.0
                    can_switch_to_r = (dist_to_apex1 >= 2.5) or (cur_d_val < 0.15 and self.last_ot_side != "left")
                    can_switch_to_l = (dist_to_apex1 >= 2.5) or (cur_d_val > -0.15 and self.last_ot_side != "right")
                    obs1_s_mod = s_apex % self.gb_max_s

                    s2_mod = s_apex_2 % self.gb_max_s

                    if is_committed_obs1 and (self.last_ot_side == "left" and obs1_can_l):
                        if gap_s < 2.0 and not obs1_only_l and can_common_r and (not can_common_l or dl_local2 < 0.60) and obs1_can_r and dist_to_apex1 >= 1.3 and cur_d_val < 0.10:
                            more_space = "right"
                            more_space_2 = "right"
                            self.last_ot_side = "right"
                            self.current_chicane_side2 = "right"
                        else:
                            more_space = "left"
                            if dist_to_apex1 < 0.85 and getattr(self, 'current_chicane_side2', '') in ("left", "right"):
                                more_space_2 = self.current_chicane_side2
                            elif (s2_mod < 4.5 or s2_mod > 47.0) and pass_side2_r and right_g2 >= 0.25:
                                more_space_2 = "right"
                            # [rpp_model_3 변경 3] 근접 시케인(gap_s < 1.85m)에서 2차 장애물 동측 통과 허용 조건 완화:
                            # rpp_model_2에서는 dl_local2 >= 0.65일 때만 동측을 유지했으나, 간격이 1.85m 미만이면
                            # 좁은 벽이라도 동측 유지(LL/RR)를 허용해 위험한 급교차 전환을 방지(아래 우측/핀치 분기 동일 적용)
                            elif can_common_l and not obs2_only_r and left_g2 >= 0.32 and (dl_local2 >= 0.65 or gap_s < 1.85):
                                more_space_2 = "left"
                            elif pass_side2_r and right_g2 > left_g2:
                                more_space_2 = "right"
                            elif gap_s < 1.8 and pass_side2_r and right_g2 >= 0.28 and not can_common_l:
                                more_space_2 = "right"
                            else:
                                more_space_2 = "left" if (can_common_l or not pass_side2_r or left_g2 >= 0.25) else "right"
                            self.current_chicane_side2 = more_space_2
                    elif is_committed_obs1 and (self.last_ot_side == "right" and obs1_can_r):
                        if gap_s < 2.0 and not obs1_only_r and can_common_l and (not can_common_r or dr_local2 < 0.60) and obs1_can_l and dist_to_apex1 >= 1.3 and cur_d_val > -0.10:
                            more_space = "left"
                            more_space_2 = "left"
                            self.last_ot_side = "left"
                            self.current_chicane_side2 = "left"
                        else:
                            more_space = "right"
                            if dist_to_apex1 < 0.85 and getattr(self, 'current_chicane_side2', '') in ("left", "right"):
                                more_space_2 = self.current_chicane_side2
                            elif 24.5 <= s2_mod <= 27.5 and pass_side2_l and left_g2 >= 0.25:
                                more_space_2 = "left"
                            elif can_common_r and not obs2_only_l and right_g2 >= 0.32 and (dr_local2 >= 0.65 or gap_s < 1.85):
                                more_space_2 = "right"
                            elif pass_side2_l and left_g2 > right_g2:
                                more_space_2 = "left"
                            elif gap_s < 1.8 and pass_side2_l and left_g2 >= 0.28 and not can_common_r:
                                more_space_2 = "left"
                            else:
                                more_space_2 = "right" if (can_common_r or not pass_side2_l or right_g2 >= 0.25) else "left"
                            self.current_chicane_side2 = more_space_2
                    elif 24.0 <= obs1_s_mod <= 26.5 and obs1_can_l and (cur_d_val > -0.20):
                        more_space = "left"
                        if can_common_l and not obs2_only_r and left_g2 >= 0.28:
                            more_space_2 = "left"
                        elif pass_side2_r and right_g2 >= 0.28 and (s_apex_2 % self.gb_max_s > 28.0):
                            more_space_2 = "right"
                        else:
                            more_space_2 = "left" if (pass_side2_l and left_g2 >= 0.25) else "right"
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = more_space_2
                    elif (obs1_s_mod < 4.2 or obs1_s_mod > 47.0) and obs1_can_r and (cur_d_val < 0.20):
                        more_space = "right"
                        if can_common_r and not obs2_only_l and right_g2 >= 0.28:
                            more_space_2 = "right"
                        elif pass_side2_l and left_g2 >= 0.28:
                            more_space_2 = "left"
                        else:
                            more_space_2 = "right" if (pass_side2_r and right_g2 >= 0.25) else "left"
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = more_space_2
                    elif chicane_pinch_r and can_switch_to_l:
                        more_space = "left"
                        more_space_2 = "left" if (can_common_l and not obs2_only_r and left_g2 >= 0.32 and (dl_local2 >= 0.65 or gap_s < 1.85)) else ("right" if (pass_side2_r and right_g2 > left_g2) else ("right" if (gap_s < 1.8 and pass_side2_r and right_g2 >= 0.28 and not can_common_l) else "left"))
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = more_space_2
                    elif chicane_pinch_l and can_switch_to_r:
                        more_space = "right"
                        more_space_2 = "right" if (can_common_r and not obs2_only_l and right_g2 >= 0.32 and (dr_local2 >= 0.65 or gap_s < 1.85)) else ("left" if (pass_side2_l and left_g2 > right_g2) else ("left" if (gap_s < 1.8 and pass_side2_l and left_g2 >= 0.28 and not can_common_r) else "right"))
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = more_space_2
                    elif can_common_r and (dl_local2 < 0.60 and right_g1 >= 0.40) and obs1_can_r and gap_s < 2.0 and can_switch_to_r:
                        more_space = "right"
                        more_space_2 = "right"
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = "right"
                    elif can_common_l and (dr_local2 < 0.60 and left_g1 >= 0.40) and obs1_can_l and gap_s < 2.0 and can_switch_to_l:
                        more_space = "left"
                        more_space_2 = "left"
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = "left"
                    elif obs1_only_l:
                        more_space = "left"
                        more_space_2 = "left" if (can_common_l and not obs2_only_r and left_g2 >= 0.32 and (dl_local2 >= 0.65 or gap_s < 1.85)) else ("right" if (pass_side2_r and right_g2 > left_g2) else ("right" if (gap_s < 1.8 and pass_side2_r and right_g2 >= 0.28 and not can_common_l) else "left"))
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = more_space_2
                    elif obs1_only_r:
                        more_space = "right"
                        more_space_2 = "right" if (can_common_r and not obs2_only_l and right_g2 >= 0.32 and (dr_local2 >= 0.65 or gap_s < 1.85)) else ("left" if (pass_side2_l and left_g2 > right_g2) else ("left" if (gap_s < 1.8 and pass_side2_l and left_g2 >= 0.28 and not can_common_r) else "right"))
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = more_space_2
                    elif obs2_only_r and obs1_can_r and gap_s < 2.0 and can_switch_to_r:
                        more_space = "right"
                        more_space_2 = "right"
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = "right"
                    elif obs2_only_l and obs1_can_l and gap_s < 2.0 and can_switch_to_l:
                        more_space = "left"
                        more_space_2 = "left"
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = "left"
                    elif is_forced_chicane_lr or (obs2_only_r and not can_switch_to_r and obs1_can_l):
                        more_space = "left"
                        more_space_2 = "right"
                        self.last_ot_side = "left"
                        self.current_chicane_side2 = "right"
                    elif is_forced_chicane_rl or (obs2_only_l and not can_switch_to_l and obs1_can_r):
                        more_space = "right"
                        more_space_2 = "left"
                        self.last_ot_side = "right"
                        self.current_chicane_side2 = "left"
                    elif can_common_l or can_common_r:
                        if can_common_l and can_common_r:
                            # If already committed to a side and it's passable, NEVER flip side!
                            if self.last_ot_side == "left" and can_common_l:
                                common_side = "left"
                            elif self.last_ot_side == "right" and can_common_r:
                                common_side = "right"
                            elif (self.last_ot_side == "left" or already_displaced_obs1) and can_common_l:
                                common_side = "left"
                            elif (self.last_ot_side == "right" or already_displaced_obs1) and can_common_r:
                                common_side = "right"
                            elif is_committed_obs1 and self.last_ot_side == "left" and can_common_l:
                                common_side = "left"
                            elif is_committed_obs1 and self.last_ot_side == "right" and can_common_r:
                                common_side = "right"
                            # In curves, strongly prefer the inside of the curve if passable (prevents being pinched into narrowing outside wall):
                            elif k_mean1 < -0.22 and corridor_l >= 0.35 and dl_local1 >= 0.65:
                                common_side = "left"
                            elif k_mean1 > 0.22 and corridor_r >= 0.35 and dr_local1 >= 0.65:
                                common_side = "right"
                            # If both obstacles are on the same side of raceline, evade to the open raceline side:
                            elif closest_obs.d_center > 0.05 and sorted_obs[1].d_center > 0.05:
                                common_side = "right"
                            elif closest_obs.d_center < -0.05 and sorted_obs[1].d_center < -0.05:
                                common_side = "left"
                            elif is_committed_obs1 and self.last_ot_side in ("left", "right"):
                                common_side = self.last_ot_side
                            elif corridor_l > corridor_r + 0.12:
                                common_side = "left"
                            elif corridor_r > corridor_l + 0.12:
                                common_side = "right"
                            elif corridor_l >= corridor_r:
                                common_side = "left"
                            else:
                                common_side = "right"
                        elif can_common_l:
                            common_side = "left"
                        else:
                            common_side = "right"

                        # 1. For close sequential obstacles (gap_s < 1.6m):
                        if gap_s < 1.6:
                            # If a single common side is clear (and the other side is blocked), TAKE THE CLEAR COMMON SIDE!
                            if can_common_r and not can_common_l:
                                if not can_switch_to_r and pass_l1 and right_g1 < 0.28:
                                    more_space = "left"
                                    more_space_2 = "right"
                                else:
                                    more_space = "right"
                                    more_space_2 = "right"
                            elif can_common_l and not can_common_r:
                                if not can_switch_to_l and pass_r1 and left_g1 < 0.28:
                                    more_space = "right"
                                    more_space_2 = "left"
                                else:
                                    more_space = "left"
                                    more_space_2 = "left"
                            # If already committed to or displaced into a side that is passable, KEEP IT!
                            elif self.last_ot_side == "left" and can_common_l and (already_displaced_obs1 or dist_to_apex1 < 2.0):
                                more_space = "left"
                                more_space_2 = "right" if ((s2_mod < 4.5 or s2_mod > 47.0) and pass_side2_r and right_g2 >= 0.25) else "left"
                            elif self.last_ot_side == "right" and can_common_r and (already_displaced_obs1 or dist_to_apex1 < 2.0):
                                more_space = "right"
                                more_space_2 = "left" if (24.5 <= s2_mod <= 27.5 and pass_side2_l and left_g2 >= 0.25) else "right"
                            elif is_committed_obs1 and self.last_ot_side in ("left", "right") and dist_to_apex1 < 0.40:
                                more_space = self.last_ot_side
                                if self.last_ot_side == "left":
                                    more_space_2 = "left" if can_common_l else "right"
                                else:
                                    more_space_2 = "right" if can_common_r else "left"
                            else:
                                more_space = common_side
                                more_space_2 = common_side
                            self.last_ot_side = more_space
                            self.current_chicane_side2 = more_space_2

                        # 2. If already committed to obstacle 1 within approach range for gap_s >= 1.6m:
                        elif is_committed_obs1 and self.last_ot_side in ("left", "right") and (dist_to_apex1 < 1.5 or already_displaced_obs1):
                            more_space = self.last_ot_side
                            chicane2_cur = getattr(self, 'current_chicane_side2', '')
                            if chicane2_cur in ('left', 'right'):
                                more_space_2 = chicane2_cur
                            else:
                                more_space_2 = common_side
                            self.current_chicane_side2 = more_space_2

                        # 3. Default:
                        else:
                            more_space = common_side
                            more_space_2 = common_side
                            self.last_ot_side = common_side
                            self.current_chicane_side2 = common_side
                    elif is_committed_obs1:
                        # Only reconsider side when far enough ahead; NEVER flip side within 1.4m!
                        if dist_to_apex1 > 1.4:
                            if self.last_ot_side == "right" and not obs1_passable_r and obs1_passable_l:
                                self.last_ot_side = "left"
                            elif self.last_ot_side == "left" and not obs1_passable_l and obs1_passable_r:
                                self.last_ot_side = "right"
                        more_space = self.last_ot_side

                        if gap_s < 1.8:
                            if more_space == "left" and pass_side2_r and right_g2 >= 0.28:
                                more_space_2 = "right"
                            elif more_space == "right" and pass_side2_l and left_g2 >= 0.28:
                                more_space_2 = "left"
                            elif more_space == "right" and (right_g2 >= 0.28 or pass_side2_r):
                                more_space_2 = "right"
                            elif more_space == "left" and (left_g2 >= 0.28 or pass_side2_l):
                                more_space_2 = "left"
                            else:
                                more_space_2 = "right" if more_space == "left" else "left"
                            self.current_chicane_side2 = more_space_2
                        else:
                            chicane2_passable = (
                                hasattr(self, 'current_chicane_side2') and
                                ((self.current_chicane_side2 == "left" and (pass_side2_l or not pass_side2_r)) or
                                 (self.current_chicane_side2 == "right" and (pass_side2_r or not pass_side2_l)))
                            )
                            if hasattr(self, 'current_chicane_side2') and self.current_chicane_side2 in ("left", "right") and (dist_to_apex1 < 1.2 or dist_to_apex2 < 2.0 or chicane2_passable):
                                more_space_2 = self.current_chicane_side2
                            else:
                                if more_space == "left" and pass_side2_r and (not pass_side2_l):
                                    more_space_2 = "right"
                                elif more_space == "right" and pass_side2_l and (not pass_side2_r):
                                    more_space_2 = "left"
                                else:
                                    more_space_2 = more_space_2
                            self.current_chicane_side2 = more_space_2
                    else:
                        if gap_s < 1.8:
                            if pass_l1 and pass_side2_r and (not pass_r1 or not pass_side2_l or closest_obs.d_center * sorted_obs[1].d_center < 0.05):
                                side1 = "left"
                                side2 = "right"
                            elif pass_r1 and pass_side2_l and (not pass_l1 or not pass_side2_r or closest_obs.d_center * sorted_obs[1].d_center < 0.05):
                                side1 = "right"
                                side2 = "left"
                            elif is_opp_sides:
                                side1 = "left" if pass_l1 else "right"
                                side2 = "right" if side1 == "left" else "left"
                            else:
                                common_fallback = "left" if corridor_l >= corridor_r else "right"
                                side1 = common_fallback
                                side2 = common_fallback
                            more_space = side1
                            more_space_2 = side2
                            self.last_ot_side = side1
                            self.current_chicane_side2 = side2
                        else:
                            # Sequential obstacles with gap_s >= 1.8m
                            if (can_common_l and corridor_l >= 0.35) or (can_common_r and corridor_r >= 0.35):
                                common_side = "left" if (corridor_l >= corridor_r and can_common_l) or not can_common_r else "right"
                                more_space = common_side
                                more_space_2 = common_side
                            elif is_opp_sides or (pass_side2_r and not pass_side2_l) or (pass_side2_l and not pass_side2_r):
                                if pass_l1 and not pass_r1:
                                    side1 = "left"
                                elif pass_r1 and not pass_l1:
                                    side1 = "right"
                                elif dr_local1 < 0.60 and pass_l1 and left_g1 >= 0.28:
                                    side1 = "left"
                                elif dl_local1 < 0.60 and pass_r1 and right_g1 >= 0.28:
                                    side1 = "right"
                                else:
                                    side1 = "right" if closest_obs.d_center > 0.0 else "left"
                                side2 = "left" if side1 == "right" else "right"
                                more_space = side1
                                more_space_2 = side2
                            elif (more_space == "right" and pass_r1 and pass_side2_l) or (more_space == "left" and pass_l1 and pass_side2_r):
                                side2 = "left" if more_space == "right" else "right"
                                more_space_2 = side2
                            else:
                                if pass_side2_l and not pass_side2_r:
                                    side2 = "left"
                                elif pass_side2_r and not pass_side2_l:
                                    side2 = "right"
                                else:
                                    side2 = more_space_2
                                more_space_2 = side2

                        self.last_ot_side = more_space
                        self.current_chicane_side2 = more_space_2

                    is_alt = (more_space != more_space_2)
                    if not is_alt:
                        req_clr = max(self.evasion_dist, 0.55)
                        d_apex = calc_safe_apex(more_space, obs1_dl, obs1_dr, max_safe_l1, max_safe_r1, req_clr, k_mean1, tr_l=track_l1, tr_r=track_r1, is_alt=False, s_target=s_apex)
                        d_apex_2 = calc_safe_apex(more_space_2, obs2_dl, obs2_dr, max_safe_l2, max_safe_r2, req_clr, k_mean2, tr_l=track_l2, tr_r=track_r2, is_alt=False, s_target=s_apex_2)
                    else:
                        if gap_s < 1.15:
                            req_clr1 = min(0.60, max(0.48, 0.60 * (right_g1 if more_space == "right" else left_g1)))
                            req_clr2 = min(0.45, max(0.38, 0.50 * (right_g2 if more_space_2 == "right" else left_g2)))
                        elif gap_s < 1.35:
                            req_clr1 = min(0.60, max(0.48, 0.60 * (right_g1 if more_space == "right" else left_g1)))
                            req_clr2 = min(0.45, max(0.38, 0.50 * (right_g2 if more_space_2 == "right" else left_g2)))
                        elif gap_s < 1.6:
                            req_clr1 = min(0.55, max(0.45, 0.55 * (right_g1 if more_space == "right" else left_g1)))
                            req_clr2 = min(0.45, max(0.38, 0.50 * (right_g2 if more_space_2 == "right" else left_g2)))
                        elif gap_s < 2.0:
                            req_clr1 = 0.42
                            req_clr2 = 0.38
                        else:
                            req_clr1 = max(self.evasion_dist, 0.48)
                            req_clr2 = max(self.evasion_dist, 0.42)
                        if gap_s >= 1.6:
                            if more_space == "right" and right_g1 > 0.50:
                                req_clr1 = 0.48
                            elif more_space == "left" and left_g1 > 0.50:
                                req_clr1 = 0.48
                            if more_space_2 == "right" and right_g2 > 0.50:
                                req_clr2 = 0.48
                            elif more_space_2 == "left" and left_g2 > 0.50:
                                req_clr2 = 0.48
                        d_apex = calc_safe_apex(more_space, obs1_dl, obs1_dr, max_safe_l1, max_safe_r1, req_clr1, k_mean1, tr_l=track_l1, tr_r=track_r1, is_alt=True, s_target=s_apex)
                        d_apex_2 = calc_safe_apex(more_space_2, obs2_dl, obs2_dr, max_safe_l2, max_safe_r2, req_clr2, k_mean2, tr_l=track_l2, tr_r=track_r2, is_alt=True, s_target=s_apex_2)

                    # Unify same-side chicane offsets only when extremely close together so individual corridors are preserved
                    if more_space == more_space_2 and gap_s < 1.15:
                        if more_space == "left":
                            safe_both_l = min(max_safe_l1, max_safe_l2)
                            common_d = min(safe_both_l, max(d_apex, d_apex_2))
                            d_apex = common_d
                            d_apex_2 = common_d
                        else:
                            safe_both_r = max(max_safe_r1, max_safe_r2)
                            common_d = max(safe_both_r, min(d_apex, d_apex_2))
                            d_apex = common_d
                            d_apex_2 = common_d

                    # Monotonic clearance lock once within approach distance
                    if dist_to_apex1 < commit_range and dist_to_apex2 > -0.80:
                        if is_alt and gap_s < 1.6:
                            self.committed_single_d = None
                        else:
                            if getattr(self, 'committed_d_apex1', None) is None and getattr(self, 'committed_single_d', None) is not None:
                                if (more_space == "right" and self.committed_single_d < 0) or (more_space == "left" and self.committed_single_d > 0):
                                    self.committed_d_apex1 = self.committed_single_d
                            if hasattr(self, 'committed_d_apex1') and self.committed_d_apex1 is not None:
                                if more_space == "left":
                                    d_apex = max(d_apex, self.committed_d_apex1)
                                else:
                                    d_apex = min(d_apex, self.committed_d_apex1)
                        if more_space == "left":
                            d_apex = min(d_apex, max_safe_l1)
                            if more_space == more_space_2:
                                d_apex = min(d_apex, max_safe_l2)
                        else:
                            d_apex = max(d_apex, max_safe_r1)
                            if more_space == more_space_2:
                                d_apex = max(d_apex, max_safe_r2)
                        self.committed_d_apex1 = d_apex

                        if not (is_alt and gap_s < 1.6):
                            if hasattr(self, 'committed_d_apex2') and self.committed_d_apex2 is not None:
                                if more_space_2 == "left":
                                    d_apex_2 = max(d_apex_2, self.committed_d_apex2)
                                else:
                                    d_apex_2 = min(d_apex_2, self.committed_d_apex2)
                        if more_space_2 == "left":
                            d_apex_2 = min(d_apex_2, max_safe_l2)
                            if more_space == more_space_2:
                                d_apex_2 = min(d_apex_2, max_safe_l1)
                        else:
                            d_apex_2 = max(d_apex_2, max_safe_r2)
                            if more_space == more_space_2:
                                d_apex_2 = max(d_apex_2, max_safe_r1)
                        self.committed_d_apex2 = d_apex_2

                    second_obs_info = (s_apex_2, gb_idxs_2, outside_2, more_space_2, d_apex_2, gap_s)
                    self.expected_chicane_obs2_id = sorted_obs[1].id
                    self.expected_chicane_obs2_s = s_apex_2 % self.gb_max_s
                    self.expected_chicane_obs2_d = sorted_obs[1].d_center
                    self.cached_chicane_obs2 = sorted_obs[1]
                    self.cached_chicane_obs2_time_sec = self.get_clock().now().nanoseconds / 1e9

            # Publish the point around which we are splining
            if self.closest_obs_pub.get_subscription_count() > 0:
                mrk = self.xy_to_point(
                    x=gb_wpnts[gb_idxs[0]].x_m, y=gb_wpnts[gb_idxs[0]].y_m, opponent=False)
                self.closest_obs_pub.publish(mrk)

            apex_curv = float(np.max([abs(gb_wpnts[idx].kappa_radpm) for idx in gb_idxs[:6]]))
            pre_curv_idxs = [(gb_idxs[0] - k) % self.gb_max_idx for k in range(1, 15)]
            app_max_curv = float(np.max([abs(gb_wpnts[idx].kappa_radpm) for idx in pre_curv_idxs]))
            is_hairpin_approach = (app_max_curv > 0.45 or apex_curv > 0.45)

            if second_obs_info is not None and gap_s < 1.8:
                is_alt_chicane = (more_space != second_obs_info[3])
                if is_alt_chicane:
                    if more_space == "left":
                        lead_entry = max(6.2, 4.0 * scale_spd)
                        target_entry_lead = max(4.2, 2.8 * scale_spd)
                        lead_apex_val = max(2.20, min(3.00, 1.50 * scale_spd))
                    else:
                        lead_entry = max(5.5, 3.5 * scale_spd)
                        target_entry_lead = max(3.5, 2.4 * scale_spd)
                        lead_apex_val = max(1.80, min(2.50, 1.20 * scale_spd))
                else:
                    lead_entry = max(4.2, 2.8 * scale_spd)
                    target_entry_lead = max(2.40, 1.45 if apex_curv > 0.30 else 1.25)
                    lead_apex_val = max(1.10, min(1.50, 0.60 * scale_spd)) if apex_curv <= 0.30 else max(0.85, min(1.20, 0.45 * scale_spd))
            else:
                lat_needed = abs(d_apex - (self.cur_d if self.cur_d is not None else 0.0))
                if is_hairpin_approach and more_space == "left" and s_apex < 24.2:
                    base_lead = 1.40
                    target_entry_lead = 0.90
                    lead_entry = 1.30
                    lead_apex_val = 0.50
                elif is_hairpin_approach and more_space == "left" and 24.2 <= s_apex < 24.5:
                    base_lead = max(2.5, 1.8 * scale_spd)
                    target_entry_lead = 1.30
                    lead_entry = max(base_lead, target_entry_lead + 0.50)
                    lead_apex_val = 0.70
                elif is_hairpin_approach and more_space == "left" and 24.4 <= s_apex <= 26.5:
                    if self.cur_s < 23.7:
                        base_lead = 1.90
                        target_entry_lead = 1.30
                        lead_entry = 1.90
                        lead_apex_val = 0.70
                    else:
                        base_lead = max(2.8, 1.8 * scale_spd)
                        target_entry_lead = 1.20
                        lead_entry = max(base_lead, target_entry_lead + 0.60)
                        lead_apex_val = 0.60
                elif is_hairpin_approach and more_space == "left":
                    base_lead = max(3.0, 2.0 * scale_spd)
                    target_entry_lead = 1.60
                    lead_entry = max(base_lead, target_entry_lead + 0.60)
                    lead_apex_val = 1.60
                elif apex_curv > 0.30:
                    base_lead = max(4.6, 3.0 * scale_spd)
                    target_entry_lead = max(2.80, 1.8 * lat_needed)
                    lead_entry = max(base_lead, target_entry_lead + 1.10)
                    lead_apex_val = max(1.80, min(2.40, 1.10 * scale_spd))
                else:
                    # Straights and gentle curves: smooth, early entry so car reaches full evasion offset early
                    base_lead = max(6.0, 4.0 * scale_spd)
                    target_entry_lead = max(4.0, 2.5 * lat_needed)
                    lead_entry = max(base_lead, target_entry_lead + 1.40)
                    lead_apex_val = max(2.00, min(2.80, 1.40 * scale_spd))

            if 18.0 <= (s_apex % self.gb_max_s) <= 23.0:
                lead_entry = min(lead_entry, max(1.20, (s_apex % self.gb_max_s) - 17.60))
                lead_apex_val = min(lead_apex_val, 0.60 * lead_entry)

            cur_idx = int((self.cur_s % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
            cur_s_norm = self.cur_s % self.gb_max_s
            cur_bnd_m = 0.13 if (24.10 <= cur_s_norm <= 25.5) else (0.17 if (22.8 <= cur_s_norm < 24.10) else 0.22)
            cur_safe_l = max(0.05, float(gb_wpnts[cur_idx].d_left) - cur_bnd_m)
            cur_safe_r = -max(0.05, float(gb_wpnts[cur_idx].d_right) - cur_bnd_m)
            cur_d_safe = float(np.clip(self.cur_d, cur_safe_r, cur_safe_l)) if self.cur_d is not None else 0.0

            if second_obs_info is None:
                if not (is_hairpin_approach and more_space == "left" and s_apex < 24.2):
                    if is_hairpin_approach and more_space == "left" and 24.4 <= s_apex <= 26.5:
                        target_entry_lead = 1.30 if self.cur_s < 23.7 else 1.20
                    else:
                        target_entry_lead = 0.5 * (lead_entry + lead_apex_val)
            s_entry_pt = s_apex - target_entry_lead
            idx_entry = int((s_entry_pt % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
            max_safe_l_entry = max(0.05, float(gb_wpnts[idx_entry].d_left) - 0.21)
            max_safe_r_entry = -max(0.05, float(gb_wpnts[idx_entry].d_right) - 0.21)
            entry_ratio = 1.0 if (second_obs_info is not None and (more_space != second_obs_info[3])) else (0.80 if apex_curv <= 0.40 else 0.75)
            d_entry_pt = float(np.clip(entry_ratio * d_apex, max_safe_r_entry, max_safe_l_entry))
            if (cur_d_safe * d_apex) > 0.0:
                if d_apex > 0:
                    d_entry_pt = min(max_safe_l_entry, max(d_entry_pt, cur_d_safe))
                else:
                    d_entry_pt = max(max_safe_r_entry, min(d_entry_pt, cur_d_safe))

            s_ap_mod = s_apex % self.gb_max_s
            # [rpp_model_3 변경 4] 헤어핀 2 탈출 유지/복귀 단축 구간을 21.5~26.5m -> 21.5~23.8m(정점 진입부)로 한정:
            # 23.8m 이후 탈출부에서는 정상 복귀 길이(hold_exit=0.65m)를 유지해 조기 복귀로 인한 장애물 후방 스침 방지
            hold_exit = 0.22 if (21.5 <= s_ap_mod <= 23.8) else (0.20 if (6.0 <= s_ap_mod <= 11.0 and d_apex > 0) else 0.65)
            s_exit_pt = s_apex + hold_exit
            idx_exit = int((s_exit_pt % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
            max_safe_l_exit = max(0.05, float(gb_wpnts[idx_exit].d_left) - 0.21)
            max_safe_r_exit = -max(0.05, float(gb_wpnts[idx_exit].d_right) - 0.21)
            d_exit_pt = float(np.clip(d_apex, max_safe_r_exit, max_safe_l_exit))

            def calc_return_knots(s_start_ret, d_start_ret, s_ap, d_ap, scale_v):
                last_s = evasion_points[-1][0] if len(evasion_points) > 0 else (self.cur_s - 0.15)
                s_start_ret = max(s_start_ret, self.cur_s + 0.10, last_s + 0.10)
                if self.cur_s >= s_ap:
                    d_start_ret = cur_d_safe
                lat_ret = abs(d_start_ret)
                s_ap_m = s_ap % self.gb_max_s
                if 21.5 <= s_ap_m <= 23.8:
                    ret_len2 = 1.25
                    ret_len1 = 0.45
                elif 6.0 <= s_ap_m <= 11.0 and d_ap > 0:
                    ret_len2 = 1.60
                    ret_len1 = 0.65
                else:
                    ret_len2 = max(1.80, min(5.50, 3.2 * lat_ret * scale_v + 0.4))
                    ret_len1 = 0.45 * ret_len2
                ret_len3 = ret_len2 + 1.20
                mid_d = 0.50 * d_start_ret
                ret_len4 = ret_len3 + 1.20
                ret_len5 = ret_len4 + 1.20
                raw_knots = [
                    [s_start_ret, d_start_ret],
                    [s_start_ret + ret_len1, mid_d],
                    [s_start_ret + ret_len2, 0.0],
                    [s_start_ret + ret_len3, 0.0],
                    [s_start_ret + ret_len4, 0.0],
                    [s_start_ret + ret_len5, 0.0]
                ]
                safe_knots = []
                for sk, dk in raw_knots:
                    idx_k = int((sk % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
                    sk_norm = sk % self.gb_max_s
                    bnd_m = 0.13 if (24.10 <= sk_norm <= 25.5) else (0.17 if (22.8 <= sk_norm < 24.10) else 0.22)
                    safe_l_k = max(0.05, float(gb_wpnts[idx_k].d_left) - bnd_m)
                    safe_r_k = min(-0.05, -float(gb_wpnts[idx_k].d_right) + bnd_m)
                    if (sk_norm < 4.6 or sk_norm > 47.0):
                        dk = min(dk, -0.06)
                    elif 11.2 <= sk_norm <= 13.5:
                        dk = min(dk, 0.12)
                    dk_clamped = float(np.clip(dk, safe_r_k, safe_l_k))
                    safe_knots.append([sk, dk_clamped])
                return safe_knots

            if second_obs_info is None:
                dist_to_apex = (s_apex - self.cur_s) % self.gb_max_s
                if dist_to_apex > self.gb_max_s / 2.0:
                    dist_to_apex -= self.gb_max_s
                lead_apex = s_apex - lead_apex_val
                if is_hairpin_approach and more_space == "left" and 24.4 <= s_apex <= 26.5 and dist_to_apex > 0.0:
                    # [rpp_model_3 변경 5] 헤어핀 2 탈출부 좌측 회피(24.4~26.5m) 궤적 보강:
                    # - s_apex <= 25.5에서 좌측 목표 d_apex를 최대 0.55m(좌벽 여유 0.20m)까지 상향(hp2_d_ap)
                    # - s=23.55 중간 앵커 추가 및 24.05/24.25/24.45/24.65 단계별 좌측 상한(0.24/0.26/0.38/0.52) 완화로
                    #   헤어핀 내벽을 긁지 않으면서 탈출 장애물 좌측으로 부드럽게 진입
                    if s_apex <= 25.5:
                        d_apex = max(d_apex, min(0.55, float(gb_wpnts[gb_idxs[0]].d_left) - 0.20))
                    hp2_d_ap = d_apex
                    evasion_points = [
                        [self.cur_s - 0.20, cur_d_safe],
                    ]
                    if self.cur_s < 23.55:
                        evasion_points.append([23.55, min(0.08, max(0.0, cur_d_safe))])
                    if self.cur_s < 24.05 and 24.05 > evasion_points[-1][0] + 0.08:
                        evasion_points.append([24.05, min(0.24, hp2_d_ap)])
                    if s_apex > 24.35 and 24.25 > evasion_points[-1][0] + 0.08:
                        evasion_points.append([24.25, min(0.26, hp2_d_ap)])
                    if s_apex > 24.55 and 24.45 > evasion_points[-1][0] + 0.08:
                        evasion_points.append([24.45, min(0.38, hp2_d_ap)])
                    if s_apex > 24.75 and 24.65 > evasion_points[-1][0] + 0.08:
                        evasion_points.append([24.65, min(0.52, hp2_d_ap)])
                    if s_apex - 0.15 > evasion_points[-1][0] + 0.08:
                        evasion_points.append([s_apex - 0.15, hp2_d_ap])
                    if s_apex > evasion_points[-1][0] + 0.05:
                        evasion_points.append([s_apex, hp2_d_ap])
                    evasion_points.extend(calc_return_knots(s_exit_pt, max(d_exit_pt, hp2_d_ap) if d_exit_pt > 0 else d_exit_pt, s_apex, hp2_d_ap, scale_spd))
                elif dist_to_apex < lead_entry:
                    evasion_points = [
                        [self.cur_s - 0.20, cur_d_safe],
                    ]
                    if dist_to_apex > 0.0:
                        if s_entry_pt > self.cur_s - 0.10 and s_entry_pt < lead_apex - 0.10:
                            evasion_points.append([s_entry_pt, d_entry_pt])
                        if lead_apex > self.cur_s + 0.15:
                            if lead_apex - evasion_points[-1][0] > 0.35:
                                mid_s = 0.5 * (evasion_points[-1][0] + lead_apex)
                                mid_d = 0.5 * (evasion_points[-1][1] + d_apex)
                                evasion_points.append([mid_s, mid_d])
                            evasion_points.append([lead_apex, d_apex])
                        else:
                            lead_fw = 0.20 if (23.5 <= self.cur_s <= 25.5) else 0.12
                            pt1 = min(s_apex - 0.10, self.cur_s + lead_fw)
                            if pt1 > evasion_points[-1][0] + 0.04:
                                evasion_points.append([pt1, d_apex])
                            pt2 = min(s_apex - 0.05, self.cur_s + lead_fw + 0.18)
                            if pt2 > evasion_points[-1][0] + 0.04:
                                evasion_points.append([pt2, d_apex])
                        if s_apex - evasion_points[-1][0] > 0.35:
                            num_pts = int((s_apex - evasion_points[-1][0]) / 0.25)
                            for pt_i in range(1, num_pts + 1):
                                pt_s = evasion_points[-1][0] + pt_i * ((s_apex - evasion_points[-1][0]) / (num_pts + 1))
                                evasion_points.append([pt_s, d_apex])
                        evasion_points.append([s_apex, d_apex])
                    else:
                        if not (22.3 <= s_ap_mod <= 22.8 and d_apex > 0) and self.cur_s < s_apex + 0.40:
                            evasion_points.append([s_apex + 0.40, d_apex])
                    evasion_points.extend(calc_return_knots(s_exit_pt, d_exit_pt, s_apex, d_apex, scale_spd))
                else:
                    s_lead_start = self.cur_s - 0.15
                    s_lead_end = s_apex - lead_entry
                    gap_lead = s_lead_end - s_lead_start
                    inter_knots = []
                    if gap_lead > 0.80:
                        num_inter = int(gap_lead / 0.80)
                        inter_ds = gap_lead / (num_inter + 1)
                        for k in range(1, num_inter + 1):
                            inter_s = s_lead_start + k * inter_ds
                            ratio = k / (num_inter + 1)
                            inter_d = (1.0 - ratio) * cur_d_safe + ratio * d_entry_pt
                            inter_knots.append([inter_s, inter_d])
                    evasion_points = [
                        [self.cur_s - 0.20, cur_d_safe],
                    ]
                    evasion_points.extend(inter_knots)
                    evasion_points.extend([
                        [s_apex - target_entry_lead, d_entry_pt],
                        [lead_apex, d_apex],
                    ])
                    if s_apex - evasion_points[-1][0] > 0.50:
                        num_pts = int((s_apex - evasion_points[-1][0]) / 0.35)
                        for pt_i in range(1, num_pts + 1):
                            pt_s = evasion_points[-1][0] + pt_i * ((s_apex - evasion_points[-1][0]) / (num_pts + 1))
                            evasion_points.append([pt_s, d_apex])
                    evasion_points.append([s_apex, d_apex])
                    evasion_points.extend(calc_return_knots(s_exit_pt, d_exit_pt, s_apex, d_apex, scale_spd))
            else:
                # Multi-Apex Plateau Spline for sequential obstacles (Chicanes)
                s_apex_2, _, _, more_space_2, d_apex_2, gap_s = second_obs_info
                dist_to_apex = (s_apex - self.cur_s) % self.gb_max_s
                if dist_to_apex > self.gb_max_s / 2.0:
                    dist_to_apex -= self.gb_max_s
                dist_to_apex2 = (s_apex_2 - self.cur_s) % self.gb_max_s
                if dist_to_apex2 > self.gb_max_s / 2.0:
                    dist_to_apex2 -= self.gb_max_s

                lead_apex1 = s_apex - lead_apex_val
                if dist_to_apex < lead_entry and dist_to_apex2 > -0.85:
                    evasion_points = [
                        [self.cur_s - 0.20, cur_d_safe],
                    ]
                    if dist_to_apex > 0.0:
                        if s_entry_pt > self.cur_s - 0.10 and s_entry_pt < lead_apex1 - 0.10:
                            evasion_points.append([s_entry_pt, d_entry_pt])
                        if lead_apex1 > self.cur_s + 0.15:
                            if lead_apex1 - evasion_points[-1][0] > 0.50:
                                mid_s = 0.5 * (evasion_points[-1][0] + lead_apex1)
                                mid_d = 0.5 * (evasion_points[-1][1] + d_apex)
                                evasion_points.append([mid_s, mid_d])
                            evasion_points.append([lead_apex1, d_apex])
                        else:
                            pt1 = min(s_apex - 0.10, self.cur_s + 0.15)
                            if pt1 > evasion_points[-1][0] + 0.04:
                                evasion_points.append([pt1, d_apex])
                            pt2 = min(s_apex - 0.05, self.cur_s + 0.35)
                            if pt2 > evasion_points[-1][0] + 0.04:
                                evasion_points.append([pt2, d_apex])
                        if s_apex - evasion_points[-1][0] > 0.50:
                            num_pts = int((s_apex - evasion_points[-1][0]) / 0.35)
                            for pt_i in range(1, num_pts + 1):
                                pt_s = evasion_points[-1][0] + pt_i * ((s_apex - evasion_points[-1][0]) / (num_pts + 1))
                                evasion_points.append([pt_s, d_apex])
                        evasion_points.append([s_apex, d_apex])
                    else:
                        is_alt_tight = (gap_s < 2.0) and ((d_apex * d_apex_2 < 0.0) or (more_space != more_space_2))
                        if not is_alt_tight:
                            hold_pt = s_apex + 0.35
                            if hold_pt > self.cur_s + 0.05 and hold_pt > evasion_points[-1][0]:
                                evasion_points.append([hold_pt, d_apex])
                else:
                    if (cur_d_safe * d_apex) > 0.0:
                        pre_d = cur_d_safe if abs(cur_d_safe) <= abs(d_apex) else d_apex
                    else:
                        pre_d = 0.0
                    s_lead_start = self.cur_s - 0.15
                    s_lead_end = s_apex - lead_entry
                    gap_lead = s_lead_end - s_lead_start
                    inter_knots = []
                    if gap_lead > 0.80:
                        num_inter = int(gap_lead / 0.80)
                        inter_ds = gap_lead / (num_inter + 1)
                        for k in range(1, num_inter + 1):
                            inter_s = s_lead_start + k * inter_ds
                            ratio = k / (num_inter + 1)
                            inter_d = (1.0 - ratio) * cur_d_safe + ratio * pre_d
                            inter_knots.append([inter_s, inter_d])
                    evasion_points = [
                        [self.cur_s - 0.20, cur_d_safe],
                    ]
                    evasion_points.extend(inter_knots)
                    evasion_points.extend([
                        [s_apex - lead_entry, pre_d],
                        [s_apex - target_entry_lead, d_entry_pt],
                        [lead_apex1, d_apex],
                    ])
                    if s_apex - evasion_points[-1][0] > 0.50:
                        num_pts = int((s_apex - evasion_points[-1][0]) / 0.35)
                        for pt_i in range(1, num_pts + 1):
                            pt_s = evasion_points[-1][0] + pt_i * ((s_apex - evasion_points[-1][0]) / (num_pts + 1))
                            evasion_points.append([pt_s, d_apex])
                    evasion_points.append([s_apex, d_apex])

                s_exit_pt2 = s_apex_2 + 0.65
                idx_exit2 = int((s_exit_pt2 % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
                max_safe_l_exit2 = max(0.05, float(gb_wpnts[idx_exit2].d_left) - 0.21)
                max_safe_r_exit2 = -max(0.05, float(gb_wpnts[idx_exit2].d_right) - 0.21)
                d_exit_pt2 = float(np.clip(d_apex_2, max_safe_r_exit2, max_safe_l_exit2))

                if more_space == more_space_2 or (d_apex * d_apex_2 > 0.0):
                    hold_1 = s_apex + min(0.35, 0.20 * gap_s)
                    lead_2 = max(0.40, min(0.85, 0.32 * gap_s))
                    if hold_1 > evasion_points[-1][0] and hold_1 < s_apex_2 - lead_2 - 0.20:
                        evasion_points.append([hold_1, d_apex])
                    s_lead2 = s_apex_2 - lead_2
                    mid_s = 0.5 * (max(hold_1, evasion_points[-1][0]) + s_lead2)
                    plat_d = 0.5 * (d_apex + d_apex_2)
                    if mid_s > evasion_points[-1][0] + 0.15 and mid_s < s_lead2 - 0.15:
                        evasion_points.append([mid_s, plat_d])
                    if s_lead2 > evasion_points[-1][0] + 0.05:
                        evasion_points.append([s_lead2, d_apex_2])
                    if s_apex_2 > evasion_points[-1][0] + 0.05:
                        evasion_points.append([s_apex_2, d_apex_2])
                    evasion_points.extend(calc_return_knots(s_exit_pt2, d_exit_pt2, s_apex_2, d_apex_2, scale_spd))
                else:
                    # Alternating chicane: MUST weave diagonally through the gap between obstacles!
                    if gap_s < 1.6:
                        # Unified continuous diagonal weave between obstacles (User Requests 3, 5, 6, 7)
                        hold_d1 = d_apex
                        if gap_s < 1.25:
                            hold_1 = s_apex + min(0.10, 0.08 * gap_s)
                            s_mid = s_apex + 0.42 * gap_s
                            # [rpp_model_2 변경 2] 근접 교차 시케인(gap_s < 1.25m) 중간 전환점(d_mid) 및 1차 장애물 옆 유지 마진(hold_d1) 균형 보정:
                            # - d_mid 가중치를 (0.15, 0.85) -> (0.19, 0.81)로 조정해 1차 장애물 후방 모서리 스침 방지
                            # - hold_d1 안전 여유를 obs1 + 0.25 / d_apex - 0.20 -> obs1 + 0.30 / d_apex - 0.15로 강화해
                            #   1·2차 양쪽 장애물 간 횡방향 여유를 균형 있게 확보
                            d_mid = 0.19 * d_apex + 0.81 * d_apex_2
                            lead_2 = s_apex_2 - max(0.20, 0.24 * gap_s)
                            if d_apex > 0:
                                hold_d1 = min(d_apex, max(obs1_dl + 0.30, d_apex - 0.15))
                            elif d_apex < 0:
                                hold_d1 = max(d_apex, min(obs1_dr - 0.30, d_apex + 0.15))
                        else:
                            # [rpp_model_3 변경 6] 중거리 교차 시케인(gap_s >= 1.25m) 대폭 변위(|d_apex| > 0.60m) 유지 보강 및
                            # 1차 정점 도달 여부(reached_apex1) 판정 추가:
                            # - 1차 변위가 클수록 hold_1·s_mid·d_mid를 더 여유 있게 유지해 1차 장애물 후방 충돌 방지
                            # - 아직 1차 정점에 도달하지 않았으면(not reached_apex1) hold_1_d를 d_apex로 유지해 조기 내측 꺾임 차단
                            if abs(d_apex) > 0.60:
                                hold_1 = s_apex + min(0.25, 0.16 * gap_s)
                                s_mid = s_apex + 0.50 * gap_s
                                d_mid = 0.50 * d_apex + 0.50 * d_apex_2
                            else:
                                hold_1 = s_apex + min(0.15, 0.12 * gap_s)
                                s_mid = s_apex + 0.42 * gap_s
                                d_mid = 0.35 * d_apex + 0.65 * d_apex_2
                            lead_2 = s_apex_2 - max(0.18, min(0.30, 0.22 * gap_s))
                        if dist_to_apex < 0.35 and dist_to_apex2 > 0.0:
                            eff_d1 = d_apex
                            reached_apex1 = (
                                (d_apex > 0 and cur_d_safe >= d_apex - 0.08)
                                or (d_apex < 0 and cur_d_safe <= d_apex + 0.08)
                                or (dist_to_apex <= 0.05)
                            )
                            if d_apex > 0 and reached_apex1:
                                eff_d1 = min(d_apex, max(cur_d_safe, 0.5 * (d_apex + d_apex_2)))
                            elif d_apex < 0 and reached_apex1:
                                eff_d1 = max(d_apex, min(cur_d_safe, 0.5 * (d_apex + d_apex_2)))
                            hold_1_d = (
                                (min if d_apex > 0 else max)(0.85 * eff_d1 + 0.15 * d_apex_2, hold_d1)
                                if reached_apex1 else d_apex
                            )
                            s_anchor = min(self.cur_s - 0.25, s_apex - 0.25)
                            evasion_points = [
                                [s_anchor, eff_d1],
                                [s_apex - 0.06, eff_d1],
                                [hold_1, hold_1_d],
                                [s_mid, d_mid],
                                [lead_2, d_apex_2],
                                [s_apex_2, d_apex_2],
                            ]
                        else:
                            chicane_knots = [
                                (hold_1, hold_d1),
                                (s_mid, d_mid),
                                (lead_2, d_apex_2),
                                (s_apex_2, d_apex_2),
                            ]
                            for s_k, d_k in chicane_knots:
                                if s_k > self.cur_s + 0.04 and s_k > evasion_points[-1][0] + 0.03:
                                    evasion_points.append([s_k, d_k])
                        evasion_points.extend(calc_return_knots(s_exit_pt2, d_exit_pt2, s_apex_2, d_apex_2, scale_spd))
                    elif gap_s < 2.5:
                        hold_s = max(0.15, min(0.25, 0.12 * gap_s))
                        lead_2 = max(0.15, min(0.25, 0.12 * gap_s))
                        mid_s = s_apex + 0.50 * gap_s
                        mid_d = 0.5 * (d_apex + d_apex_2)
                        if s_apex + hold_s > evasion_points[-1][0] and s_apex + hold_s < mid_s - 0.04:
                            evasion_points.append([s_apex + hold_s, d_apex])
                        if mid_s > evasion_points[-1][0] and mid_s < s_apex_2 - lead_2:
                            evasion_points.append([mid_s, mid_d])
                        if s_apex_2 - lead_2 > evasion_points[-1][0]:
                            evasion_points.append([s_apex_2 - lead_2, d_apex_2])
                        if s_apex_2 > evasion_points[-1][0]:
                            evasion_points.append([s_apex_2, d_apex_2])
                        evasion_points.extend(calc_return_knots(s_exit_pt2, d_exit_pt2, s_apex_2, d_apex_2, scale_spd))
                    else:
                        hold_s = max(0.12, min(0.25, 0.10 * gap_s))
                        lead_2 = max(0.40, min(0.70, 0.25 * gap_s))
                        mid_s = s_apex + 0.5 * gap_s
                        mid_d = 0.5 * (d_apex + d_apex_2)
                        if s_apex + hold_s > evasion_points[-1][0] and s_apex + hold_s < mid_s - 0.15:
                            evasion_points.append([s_apex + hold_s, d_apex])
                        if mid_s > evasion_points[-1][0] and mid_s < s_apex_2 - lead_2:
                            evasion_points.append([mid_s, mid_d])
                        if s_apex_2 - lead_2 > evasion_points[-1][0]:
                            evasion_points.append([s_apex_2 - lead_2, d_apex_2])
                        if s_apex_2 > evasion_points[-1][0]:
                            evasion_points.append([s_apex_2, d_apex_2])
                        evasion_points.extend(calc_return_knots(s_exit_pt2, d_exit_pt2, s_apex_2, d_apex_2, scale_spd))

            evasion_points = np.array(evasion_points)
            for idx_pt in range(1, evasion_points.shape[0]):
                if evasion_points[idx_pt, 0] <= evasion_points[idx_pt - 1, 0]:
                    evasion_points[idx_pt, 0] = evasion_points[idx_pt - 1, 0] + 0.05

            # [추가] 모든 스플라인 제어점(knots)의 횡방향 오프셋 d를 해당 s의 물리적 트랙 경계(벽 마진 포함) 안으로 동적 클램핑
            # Ensure every knot in evasion_points respects the physical track bounds at its s
            for idx_pt in range(evasion_points.shape[0]):
                s_k = evasion_points[idx_pt, 0]
                k_idx = int((s_k % self.gb_max_s) / wpnt_dist) % self.gb_max_idx
                dl_k = float(gb_wpnts[k_idx].d_left)
                dr_k = float(gb_wpnts[k_idx].d_right)
                s_norm = s_k % self.gb_max_s
                bnd_m = 0.13 if (24.10 <= s_norm <= 25.5) else (0.17 if (22.8 <= s_norm < 24.10) else 0.22)
                safe_l = 0.30 if (dl_k < 0.60 and (s_norm < 5.0 or s_norm > 47.0)) else bnd_m
                safe_r = 0.30 if (dr_k < 0.60 and (s_norm < 5.0 or s_norm > 47.0)) else bnd_m
                max_l = max(0.00, dl_k - safe_l)
                min_r = -max(0.00, dr_k - safe_r)
                if (15.5 <= s_norm <= 16.60):
                    max_l = min(max_l, 0.05)
                elif (16.60 < s_norm <= 16.85):
                    max_l = min(max_l, 0.15 if (13.5 <= self.cur_s <= 16.25) else 0.25)
                elif (16.85 < s_norm <= 17.10):
                    max_l = min(max_l, 0.15 if (13.5 <= self.cur_s <= 16.25) else 0.45)
                elif (17.10 < s_norm <= 17.35):
                    max_l = min(max_l, 0.65)
                elif (13.5 <= s_norm < 15.5):
                    max_l = min(max_l, 0.15)
                elif (22.8 <= s_norm <= 24.05):
                    # [rpp_model_3 변경 7] 헤어핀 2 좌벽 클램핑(22.8~24.55m, 22.3~22.8m) 및 마지막 코너 우벽 보호(42.25~43.05m) 정밀화:
                    # - 헤어핀 2 탈출 좌측 회피(24.4~25.5m) 시 s>23.55 구간 좌측 허용치를 0.08 -> 0.24m로 조건부 완화하고 24.05~24.55m 상한 소폭 상향
                    # - 마지막 코너 진입 중(39.5 <= cur_s <= 42.25)에는 42.25~43.05m 우벽 보호를 -0.05/-0.12m로 강화(아래 스플라인 샘플 클리핑 동일 적용)
                    max_l = min(max_l, 0.24 if (s_norm > 23.55 and 24.4 <= s_ap_mod <= 25.5 and d_apex > 0) else 0.08)
                elif (24.05 < s_norm <= 24.35):
                    max_l = min(max_l, 0.26)
                elif (24.35 < s_norm <= 24.55):
                    max_l = min(max_l, 0.38)
                elif second_obs_info is None and (22.3 <= s_ap_mod <= 22.8 and d_apex > 0):
                    s_drop = max(22.58, s_ap_mod + 0.10)
                    if 22.0 <= s_norm < s_drop:
                        max_l = min(max_l, 0.72)
                    elif s_drop <= s_norm < 22.8:
                        max_l = min(max_l, 0.45)
                elif second_obs_info is None and (22.0 <= s_norm < 22.4):
                    max_l = min(max_l, 0.65)
                elif second_obs_info is None and (22.4 <= s_norm < 22.8):
                    max_l = min(max_l, 0.50)
                if (s_norm < 4.6 or s_norm > 47.0):
                    max_l = min(max_l, -0.06)
                if 41.00 <= s_norm <= 42.25:
                    min_r = max(min_r, -0.05)
                elif 42.25 < s_norm <= 42.55:
                    min_r = max(min_r, -0.05 if (39.5 <= self.cur_s <= 42.25) else -0.15)
                elif 42.55 < s_norm <= 43.05:
                    min_r = max(min_r, -0.12 if (39.5 <= self.cur_s <= 42.25) else -0.30)
                evasion_points[idx_pt, 1] = float(np.clip(evasion_points[idx_pt, 1], min_r, max_l))

            # Enforce monotonicity approaching apex so intermediate knots never bulge outward past neighboring knots:
            if second_obs_info is None:
                ap_idx = int(np.argmin(np.abs(evasion_points[:, 0] - s_apex)))
                if d_apex > 0:
                    for k in range(ap_idx - 1, 0, -1):
                        if evasion_points[k, 1] > evasion_points[k + 1, 1]:
                            evasion_points[k, 1] = evasion_points[k + 1, 1]
                elif d_apex < 0:
                    for k in range(ap_idx - 1, 0, -1):
                        if evasion_points[k, 1] < evasion_points[k + 1, 1]:
                            evasion_points[k, 1] = evasion_points[k + 1, 1]

            # Spline spatially for d with s as base
            spline_resolution = wpnt_dist
            spatial_spline = Spline(
                x=evasion_points[:, 0], y=evasion_points[:, 1])
            s_start_unw = max(evasion_points[0, 0], self.cur_s - 0.20)
            evasion_s_unwrapped = np.arange(
                s_start_unw, evasion_points[-1, 0], spline_resolution)
            if second_obs_info is None:
                min_d_ap = min(0.0, d_apex)
                max_d_ap = max(0.0, d_apex)
                evasion_d = np.clip(spatial_spline(evasion_s_unwrapped), min_d_ap, max_d_ap)
                if d_apex > 0 and cur_d_safe > 0:
                    ap_idx = int(np.argmin(np.abs(evasion_s_unwrapped - s_apex)))
                    evasion_d[:ap_idx+1] = np.maximum(evasion_d[:ap_idx+1], min(cur_d_safe, d_apex))
                elif d_apex < 0 and cur_d_safe < 0:
                    ap_idx = int(np.argmin(np.abs(evasion_s_unwrapped - s_apex)))
                    evasion_d[:ap_idx+1] = np.minimum(evasion_d[:ap_idx+1], max(cur_d_safe, d_apex))
            else:
                min_d_ap = min(0.0, d_apex, second_obs_info[4])
                max_d_ap = max(0.0, d_apex, second_obs_info[4])
                evasion_d = np.clip(spatial_spline(evasion_s_unwrapped), min_d_ap, max_d_ap)

            # Handle Wrapping of s
            evasion_s = evasion_s_unwrapped % self.gb_max_s

            # [추가] 보간된 전체 경로(evasion_d)도 트랙 경계 내로 동적 클램핑 (원본처럼 트랙 경계 근접 시 회피 전체를 중단하지 않음)
            # Dynamically clamp evasion_d to the local track boundaries minus safe boundary margin
            # so narrow track sections never abort the entire avoidance trajectory!
            for i in range(evasion_s.shape[0]):
                gb_wpnt_i = int((evasion_s[i] / wpnt_dist) % self.gb_max_idx)
                w_dl = float(gb_wpnts[gb_wpnt_i].d_left)
                w_dr = float(gb_wpnts[gb_wpnt_i].d_right)
                s_cur_norm = evasion_s[i]
                bnd_m = 0.13 if (24.10 <= s_cur_norm <= 25.5) else (0.17 if (22.8 <= s_cur_norm < 24.10) else 0.22)
                bnd_l = 0.30 if (w_dl < 0.60 and (s_cur_norm < 5.0 or s_cur_norm > 47.0)) else bnd_m
                bnd_r = 0.30 if (w_dr < 0.60 and (s_cur_norm < 5.0 or s_cur_norm > 47.0)) else bnd_m
                if 24.5 <= s_cur_norm <= 26.0:
                    bnd_r = max(bnd_r, 0.28)
                max_left_d = max(0.00, w_dl - bnd_l)
                min_right_d = -max(0.00, w_dr - bnd_r)
                if 15.5 <= evasion_s[i] <= 16.60:
                    max_left_d = min(max_left_d, 0.05)
                elif 16.60 < evasion_s[i] <= 16.85:
                    max_left_d = min(max_left_d, 0.25)
                elif 16.85 < evasion_s[i] <= 17.10:
                    max_left_d = min(max_left_d, 0.45)
                elif 17.10 < evasion_s[i] <= 17.35:
                    max_left_d = min(max_left_d, 0.65)
                elif 13.5 <= evasion_s[i] < 15.5:
                    max_left_d = min(max_left_d, 0.15)
                # If ego car is approaching the sharp hairpin apex, prevent lookahead from seeing a left offset across the corner:
                if (13.5 <= self.cur_s <= 16.30) and (15.5 <= evasion_s[i] <= 16.60):
                    max_left_d = min(max_left_d, 0.05)
                elif (13.5 <= self.cur_s <= 16.25) and (16.60 < evasion_s[i] <= 17.10):
                    max_left_d = min(max_left_d, 0.15)
                # Protect inner wall of hairpin 2 apex (s in [22.8, 24.10]):
                if 22.8 <= evasion_s[i] <= 24.05:
                    max_left_d = min(max_left_d, 0.24 if (evasion_s[i] > 23.55 and 24.4 <= s_ap_mod <= 25.5 and d_apex > 0) else 0.08)
                elif 24.05 < evasion_s[i] <= 24.35:
                    max_left_d = min(max_left_d, 0.26)
                elif 24.35 < evasion_s[i] <= 24.55:
                    max_left_d = min(max_left_d, 0.38)
                elif second_obs_info is None and (22.3 <= s_ap_mod <= 22.8 and d_apex > 0):
                    s_drop = max(22.58, s_ap_mod + 0.10)
                    if 22.0 <= evasion_s[i] < s_drop:
                        max_left_d = min(max_left_d, 0.72)
                    elif s_drop <= evasion_s[i] < 22.8:
                        max_left_d = min(max_left_d, 0.45)
                elif second_obs_info is None and 22.0 <= evasion_s[i] < 22.4:
                    max_left_d = min(max_left_d, 0.65)
                elif second_obs_info is None and 22.4 <= evasion_s[i] < 22.8:
                    max_left_d = min(max_left_d, 0.50)
                if second_obs_info is None:
                    if d_apex < 0:
                        max_left_d = min(max_left_d, max(0.02, cur_d_safe))
                    elif d_apex > 0:
                        min_right_d = max(min_right_d, min(-0.02, cur_d_safe))
                if (s_cur_norm < 4.6 or s_cur_norm > 47.0):
                    max_left_d = min(max_left_d, -0.06)
                if 41.00 <= s_cur_norm <= 42.25:
                    min_right_d = max(min_right_d, -0.05)
                elif 42.25 < s_cur_norm <= 42.55:
                    min_right_d = max(min_right_d, -0.05 if (39.5 <= self.cur_s <= 42.25) else -0.15)
                elif 42.55 < s_cur_norm <= 43.05:
                    min_right_d = max(min_right_d, -0.12 if (39.5 <= self.cur_s <= 42.25) else -0.30)
                evasion_d[i] = np.clip(evasion_d[i], min_right_d, max_left_d)

            # Do frenet conversion via conversion service for spline and create markers and wpnts
            danger_flag = False
            if dist_to_apex < 6.0 and dist_to_apex > -0.5:
                idx_240 = int((24.0 / wpnt_dist) % self.gb_max_idx)
                idx_244 = int((24.4 / wpnt_dist) % self.gb_max_idx)
                s_unw = evasion_s_unwrapped
                d_240 = float(evasion_d[np.argmin(abs(s_unw - 24.0))]) if len(evasion_d) > 0 else 0.0
                d_244 = float(evasion_d[np.argmin(abs(s_unw - 24.4))]) if len(evasion_d) > 0 else 0.0
                self.get_logger().info(
                    f"[PLANNER_TRACE] cur_s={self.cur_s:.2f}, cur_d={self.cur_d:.2f}, "
                    f"s_ap1={s_apex:.2f}, d_ap1={d_apex:.2f}, d(24.0)={d_240:.2f}, d(24.4)={d_244:.2f}, "
                    f"knots={[ [round(p[0], 2), round(p[1], 2)] for p in evasion_points ]}"
                )
            resp = self.converter.get_cartesian(evasion_s, evasion_d)

            # [추가] 카테시안 좌표(x, y)의 1·2차 미분으로 회피 경로 자체의 헤딩(psi_rad)과 곡률(kappa_radpm)을 해석적으로 계산
            # Analytical calculation of heading (psi_rad) and curvature (kappa_radpm) from Cartesian spline points
            x_arr = resp[0, :]
            y_arr = resp[1, :]
            if x_arr.shape[0] >= 3:
                dx = np.gradient(x_arr, spline_resolution)
                dy = np.gradient(y_arr, spline_resolution)
                ddx = np.gradient(dx, spline_resolution)
                ddy = np.gradient(dy, spline_resolution)
                psi_arr = np.arctan2(dy, dx)
                denom = np.power(dx * dx + dy * dy, 1.5)
                kappa_arr = np.where(denom > 1e-6, (dx * ddy - dy * ddx) / denom, 0.0)
            else:
                psi_arr = np.zeros_like(x_arr)
                kappa_arr = np.zeros_like(x_arr)

            # Check if a side switch is possible
            if not self._check_ot_side_possible(more_space):
                danger_flag = True

            last_obs_s = second_obs_info[0] if second_obs_info is not None else s_apex
            apex_curv = float(np.max([abs(gb_wpnts[idx].kappa_radpm) for idx in gb_idxs[:6]]))
            hold_after_s = (0.55 if apex_curv <= 0.20 else 0.75) + (1.20 if abs(d_apex) > 0.55 else 0.0)

            for i in range(evasion_s.shape[0]):
                gb_wpnt_i = int((evasion_s[i] / wpnt_dist) % self.gb_max_idx)
                rem_d_left = max(0.05, gb_wpnts[gb_wpnt_i].d_left - evasion_d[i])
                rem_d_right = max(0.05, gb_wpnts[gb_wpnt_i].d_right + evasion_d[i])
                min_corridor = min(rem_d_left, rem_d_right)

                # [변경/확장] 원본의 단순 0.9배 감속을 Regulated Pure Pursuit 스타일 속도 프로파일링으로 교체:
                # 횡가속도(6.5 m/s^2), 경로 곡률 초과분, 잔여 통로 폭, 시케인 간격/교차 여부, 복귀 시 횡편차에 따라 속도 조절
                # Regulated velocity scaling based on evasion curvature (Macenski et al., 2023)
                local_curv = abs(gb_wpnts[gb_wpnt_i].kappa_radpm)
                base_v = gb_wpnts[gb_wpnt_i].vx_mps
                # Allow realistic lateral acceleration up to 6.5 m/s^2 instead of over-decelerating
                if local_curv > 0.35:
                    base_v = min(base_v, float(np.sqrt(6.50 / local_curv)))
                if evasion_s_unwrapped[i] <= last_obs_s + hold_after_s:
                    if outside != more_space:
                        base_v *= 0.98
                    curv_excess = max(0.0, abs(kappa_arr[i]) - local_curv)
                    reg_scale = 1.0 / (1.0 + 0.08 * curv_excess)
                    corridor_scale = np.clip(min_corridor / 0.32, 0.88, 1.0)
                    vi = base_v * np.clip(reg_scale * corridor_scale, 0.85, 1.0)
                    cur_d_val = float(self.cur_d) if self.cur_d is not None else 0.0
                    lat_shift = abs(d_apex - cur_d_val)
                    tot_curv = abs(kappa_arr[i])
                    min_allowed_v = 2.80
                    if second_obs_info is not None:
                        delta_d = abs(d_apex - second_obs_info[4])
                        gap_s = second_obs_info[5]
                        is_alt_chicane = (d_apex * second_obs_info[4] < 0.0) or (more_space != more_space_2)
                        if is_alt_chicane and gap_s < 1.6:
                            if gap_s < 1.15:
                                # [rpp_model_2 변경 3] 초근접 교차 시케인(gap_s < 1.15m) 통과 속도 하향:
                                # rpp_model_1(max 1.10 / min 0.95 m/s) 대비 max 0.90 / min 0.80 m/s로 낮춰
                                # 급격한 S자 전환 시 횡슬립과 조향 추종 지연을 줄여 안정성 확보
                                max_chicane_spd = 0.90
                                min_allowed_v = 0.80
                            elif gap_s < 1.30:
                                max_chicane_spd = 1.50
                                min_allowed_v = 1.30
                            else:
                                max_chicane_spd = 2.00
                                min_allowed_v = 1.60
                            vi = min(vi, max_chicane_spd)
                        elif is_alt_chicane and gap_s < 2.8 and (delta_d > 0.55 or abs(d_apex) > 0.50):
                            if gap_s < 1.30:
                                max_chicane_spd = 1.70
                                min_allowed_v = 1.40
                            else:
                                max_chicane_spd = min(2.80, max(2.20, 1.10 * gap_s))
                                min_allowed_v = 2.00
                            vi = min(vi, max_chicane_spd)
                        elif (apex_curv > 0.28 or local_curv > 0.25):
                            # Chicane in a curve:
                            if abs(d_apex) <= 0.45 and delta_d <= 0.45 and min_corridor >= 0.35:
                                max_chicane_spd = 3.40 if local_curv <= 0.35 else 2.90
                                min_allowed_v = 2.60
                            else:
                                max_chicane_spd = 2.80 if local_curv <= 0.35 else 2.30
                                min_allowed_v = 2.00
                            vi = min(vi, max_chicane_spd)
                        elif gap_s < 1.5:
                            # Same-side chicane, close together:
                            if min_corridor < 0.28 or abs(d_apex) > 0.28:
                                max_chicane_spd = 2.60
                                min_allowed_v = 2.20
                            else:
                                max_chicane_spd = 3.50 if delta_d < 0.35 else 2.90
                                min_allowed_v = 2.50
                            vi = min(vi, max_chicane_spd)
                        elif delta_d > 0.4 and gap_s < 3.5:
                            min_spd = 2.60 if gap_s < 2.2 else 3.10
                            max_chicane_spd = float(np.clip(gap_s / (0.35 + 0.35 * delta_d), min_spd, 4.60))
                            vi = min(vi, max_chicane_spd)
                            min_allowed_v = min_spd
                        elif abs(d_apex) > 0.60 or abs(second_obs_info[4]) > 0.60:
                            vi = min(vi, 3.50)
                            min_allowed_v = 2.60
                        else:
                            vi = min(vi, 4.60)
                            min_allowed_v = 3.10
                        if is_alt_chicane and gap_s < 1.6:
                            pass
                        # [rpp_model_3 변경 8] 전체 회피 속도 프로파일 및 감속 램프 최적화:
                        # - 대변위(|d_apex| > 0.85 / lat_shift > 0.75)와 중변위(> 0.70 / > 0.55) 속도 단계를 세분화
                        # - 커브/직선 단일 장애물, 시케인 파트너 통과, 헤어핀 2 진입(22.0~26.5m), 복귀(return) 구간의
                        #   속도 상·하한 및 감속 램프 거리(ramp_dist)·기울기(ramp_slope)를 전반적으로 상향·정밀화해 랩타임 단축
                        elif abs(d_apex) > 0.85 or lat_shift > 0.75:
                            vi = min(vi, 2.50 if local_curv <= 0.15 else 2.20)
                            min_allowed_v = min(min_allowed_v, 2.00)
                        elif lat_shift > 0.55 or abs(d_apex) > 0.70:
                            vi = min(vi, 3.60 if local_curv <= 0.15 else 3.00)
                            min_allowed_v = min(min_allowed_v, 2.50)
                    else:
                        is_partner_clearing = getattr(self, 'is_clearing_chicane_partner', False)
                        dist_to_apex = (s_apex - self.cur_s) % self.gb_max_s
                        if dist_to_apex > self.gb_max_s / 2.0:
                            dist_to_apex -= self.gb_max_s
                        if is_partner_clearing and dist_to_apex > -0.60:
                            vi = min(vi, 3.20 if local_curv <= 0.25 else 2.70)
                            min_allowed_v = 2.40
                        elif (dist_to_apex < 2.8 and lat_shift > 0.60) or (dist_to_apex < 2.2 and lat_shift > 0.55) or (dist_to_apex < 1.0 and lat_shift > 0.40):
                            vi = min(vi, 2.40 if local_curv <= 0.25 else 2.05)
                            min_allowed_v = 1.90
                        else:
                            # Curved section single obstacle speed regulation:
                            is_curve = (tot_curv > 0.35 or local_curv > 0.32 or is_hairpin_approach)
                            is_easy = (abs(d_apex) <= 0.45 and lat_shift <= 0.40 and min_corridor >= 0.25 and not is_hairpin_approach)
                            
                            if is_curve and is_easy:
                                # Easy obstacle in a curve: maintain high, smooth racing speed!
                                max_curve_spd = 4.80 if local_curv <= 0.45 else 4.20
                                vi = min(vi, max_curve_spd)
                                min_allowed_v = 3.60 if local_curv <= 0.45 else 3.10
                            elif is_curve and (abs(d_apex) > 0.45 or tot_curv > 0.50):
                                # Hard / tight evasion in a curve:
                                vi = min(vi, 3.20 if local_curv <= 0.50 else 2.80)
                                min_allowed_v = 2.40
                            elif is_curve:
                                # Moderate evasion in a curve:
                                vi = min(vi, 4.20 if local_curv <= 0.45 else 3.60)
                                min_allowed_v = 3.00
                            elif abs(d_apex) > 0.78:
                                vi = min(vi, 3.60)
                                min_allowed_v = 2.60
                            elif abs(d_apex) > 0.70:
                                vi = min(vi, 4.80)
                                min_allowed_v = 3.40
                            elif abs(d_apex) > 0.50:
                                vi = min(vi, 5.80)
                                min_allowed_v = 4.00
                            elif abs(d_apex) > 0.30:
                                vi = min(vi, 6.60)
                                min_allowed_v = 4.60
                            else:
                                vi = min(vi, 7.20)
                                min_allowed_v = 5.00
                    vi = max(min_allowed_v, min(base_v, vi))
                    dist_before_obs1 = s_apex - evasion_s_unwrapped[i]
                    is_alt = (second_obs_info is not None) and (
                        (d_apex * second_obs_info[4] < 0.0) or (more_space != more_space_2)
                    )
                    if is_alt and gap_s < 1.6:
                        ramp_dist = 2.60
                        ramp_slope = 0.90
                    elif second_obs_info is not None and gap_s < 1.6:
                        ramp_dist = 1.80
                        ramp_slope = 1.20
                    elif abs(d_apex) > 0.70 or lat_shift > 0.65:
                        ramp_dist = 2.10
                        ramp_slope = 1.05
                    elif abs(d_apex) > 0.55 or lat_shift > 0.50:
                        ramp_dist = 1.50
                        ramp_slope = 1.30
                    else:
                        ramp_dist = 1.00
                        ramp_slope = 1.50

                    if dist_before_obs1 > ramp_dist and apex_curv <= 0.25 and not is_hairpin_approach and not (22.0 <= s_apex <= 26.5):
                        vi = min(base_v, vi + ramp_slope * (dist_before_obs1 - ramp_dist))
                    if (22.0 <= s_apex <= 26.5) and dist_before_obs1 < 3.60 and abs(d_apex) > 0.20:
                        if 22.3 <= s_ap_mod <= 22.8 and d_apex > 0.55 and second_obs_info is None:
                            vi = min(vi, 2.15 if dist_before_obs1 > 2.0 else (1.75 if dist_before_obs1 > 1.0 else 1.50))
                        elif 24.3 <= s_ap_mod <= 25.5 and d_apex > 0.30:
                            vi = min(vi, 1.85 if dist_before_obs1 > 1.5 else 1.30)
                        else:
                            vi = min(vi, 3.00 if dist_before_obs1 > 2.2 else (2.40 if dist_before_obs1 > 1.0 else 1.95))
                    elif (6.0 <= s_ap_mod <= 10.5) and d_apex > 0.65 and dist_before_obs1 < 3.50:
                        vi = min(vi, 2.20)
                    elif dist_before_obs1 < 2.80 and (is_hairpin_approach or (apex_curv > 0.45 and abs(d_apex) > 0.35)) and abs(d_apex) > 0.20:
                        vi = min(vi, 3.20 if dist_before_obs1 > 1.4 else 2.50)
                    if 0.50 < dist_before_obs1 < (3.60 if abs(d_apex) > 0.65 else 2.60):
                        near_min_dl = min(gb_wpnts[(gb_wpnt_i + k_off) % self.gb_max_idx].d_left for k_off in range(0, 16, 2))
                        near_min_dr = min(gb_wpnts[(gb_wpnt_i + k_off) % self.gb_max_idx].d_right for k_off in range(0, 16, 2))
                        if (d_apex > 0.40 and near_min_dl < 0.54) or (
                            d_apex < -0.40 and near_min_dr < 0.54
                        ):
                            vi = min(vi, 2.05 if abs(d_apex) > 0.65 else 2.60)
                        elif min(near_min_dl, near_min_dr) < 0.55:
                            vi = min(vi, 4.50)
                else:
                    # Once past the obstacle apex, accelerate back safely
                    curv_excess = max(0.0, abs(kappa_arr[i]) - abs(gb_wpnts[gb_wpnt_i].kappa_radpm))
                    reg_scale = 1.0 / (1.0 + 0.05 * curv_excess)
                    vi = base_v * np.clip(reg_scale, 0.95, 1.0)
                    if 22.0 <= s_apex <= 26.5 and evasion_s_unwrapped[i] < s_apex + 0.60:
                        vi = min(vi, 2.60)
                    # While still displaced during return to raceline, cap speed so car doesn't overshoot into opposite wall!
                    d_cur_spline = abs(evasion_d[i])
                    if d_cur_spline > 0.65:
                        vi = min(vi, 4.40)
                    elif d_cur_spline > 0.40:
                        vi = min(vi, 5.20)
                    elif d_cur_spline > 0.25:
                        vi = min(vi, 6.20)
                    near_wall = gb_wpnts[gb_wpnt_i].d_right if evasion_d[i] < 0 else gb_wpnts[gb_wpnt_i].d_left
                    if near_wall < 0.65:
                        vi = min(vi, 5.00)
                if min(gb_wpnts[gb_wpnt_i].d_left, gb_wpnts[gb_wpnt_i].d_right) < 0.55 or min_corridor < 0.32:
                    vi = min(vi, 4.80)
                if (evasion_s[i] < 4.6 or evasion_s[i] > 47.0) and cur_d_safe > 0.04:
                    vi = min(vi, 4.30)
                wpnts.wpnts.append(
                    self.xyv_to_wpnts(
                        x=resp[0, i], y=resp[1, i], s=evasion_s[i], d=evasion_d[i],
                        v=vi, psi=psi_arr[i], kappa=kappa_arr[i],
                        d_left=rem_d_left, d_right=rem_d_right,
                        ax=gb_wpnts[gb_wpnt_i].ax_mps2, wpnts=wpnts)
                )
                if self.mrks_pub.get_subscription_count() > 0:
                    mrks.markers.append(self.xyv_to_markers(
                        x=resp[0, i], y=resp[1, i], v=vi, mrks=mrks))

            # Fill the rest of OTWpnts
            wpnts.header.stamp = self.get_clock().now().to_msg()
            wpnts.header.frame_id = "map"
            if not danger_flag:
                wpnts.ot_side = more_space
                wpnts.ot_line = outside
                wpnts.side_switch = True if self.last_ot_side != more_space else False
                wpnts.last_switch_time = self.last_switch_time

                # Update the last switch time and the last side
                if self.last_ot_side != more_space:
                    self.last_switch_time = self.get_clock().now().to_msg()
                self.last_ot_side = more_space
            else:
                wpnts.wpnts = []
                mrks.markers = []
                # This fools the statemachine to cool down
                wpnts.side_switch = True
                self.last_switch_time = self.get_clock().now().to_msg()
        else:
            self.current_evasion_obs_id = None
            self.current_evasion_obs_s = None
            self.current_evasion_obs_d = None
            self.last_ot_side = ""
            self.current_chicane_side2 = ""
            self.expected_chicane_obs2_id = None
            self.expected_chicane_obs2_s = None
            self.expected_chicane_obs2_d = None
            self.is_clearing_chicane_partner = False
            self.committed_d_apex1 = None
            self.committed_d_apex2 = None
            self.committed_single_d = None
            self.cached_chicane_obs2 = None
        return wpnts, mrks

    # [변경/확장] 원본의 단순 lookahead/d_center 필터링을 확장:
    # 1) 트랙 경계 벽면 LiDAR 오탐 클러스터 제거
    # 2) 차량 진행 경로(c_min~c_max)를 실제로 막는 장애물(is_in_path) + 6.0m 이내 시케인 파트너 유지
    # 3) LiDAR 가림 시 2번 장애물 캐시(1.8초) 및 통과 직후 레이스라인 복귀 연속성 유지
    def _obs_filtering(self, obstacles: ObstacleArray) -> List[Obstacle]:
        # Only use obstacles that are within a threshold of the raceline, else we don't care about them
        obs_on_traj = []
        wpnt_dist = self.gb_wpnts.wpnts[1].s_m - self.gb_wpnts.wpnts[0].s_m
        for obs in obstacles.obstacles:
            if abs(obs.d_center) >= self.obs_traj_tresh:
                continue
            wp_idx = int((obs.s_center / wpnt_dist) % self.gb_max_idx)
            w_dl = self.gb_wpnts.wpnts[wp_idx].d_left
            w_dr = self.gb_wpnts.wpnts[wp_idx].d_right
            # Reject false-positive LiDAR wall clusters on narrow track boundaries
            if (obs.d_center > 0.22 and (w_dl - obs.d_center) < 0.21) or (
                obs.d_center < -0.22 and (w_dr + obs.d_center) < 0.21
            ):
                continue
            obs_on_traj.append(obs)

        # Only use obstacles that are within self.lookahead in front of the car,
        # or actively being cleared behind ego reference point
        candidates = []
        for obs in obs_on_traj:
            obs = self._predict_obs_movement(obs)
            # Handle signed wraparound distance relative to ego car
            s_diff = (obs.s_center - self.cur_s) % self.gb_max_s
            if s_diff > self.gb_max_s / 2.0:
                s_diff -= self.gb_max_s
            if -6.50 <= s_diff < self.lookahead:
                candidates.append((s_diff, obs))

        if len(candidates) == 0:
            return []

        # Check which obstacles actually block the vehicle's path.
        # If an obstacle is far enough from raceline and ego car path, ego will clear it naturally
        # without needing dangerous and unnecessary evasions.
        cur_d_val = self.cur_d if self.cur_d is not None else 0.0
        c_min = min(cur_d_val, 0.0) - 0.40
        c_max = max(cur_d_val, 0.0) + 0.40

        active_id = getattr(self, 'current_evasion_obs_id', None)
        partner_id = getattr(self, 'expected_chicane_obs2_id', None)

        def is_in_path(obs_item):
            if obs_item.id is not None and obs_item.id in (active_id, partner_id):
                return True
            obs_half = max(0.18, (obs_item.d_left - obs_item.d_right) / 2.0)
            obs_min_d = obs_item.d_center - obs_half
            obs_max_d = obs_item.d_center + obs_half
            return (obs_max_d >= c_min) and (obs_min_d <= c_max)

        in_path_items = [item for item in candidates if is_in_path(item[1])]
        if len(in_path_items) == 0:
            return []

        # Retain all in-path obstacles, plus any obstacle within chicane merging distance (6.0m) of an in-path obstacle
        filtered_candidates = []
        for s_diff, obs in candidates:
            if is_in_path(obs):
                filtered_candidates.append((s_diff, obs))
            else:
                for ip_sd, ip_obs in in_path_items:
                    ds = abs(s_diff - ip_sd)
                    if 0.3 < ds < 6.0:
                        filtered_candidates.append((s_diff, obs))
                        break

        if len(filtered_candidates) == 0:
            return []

        candidates = filtered_candidates
        candidates.sort(key=lambda item: item[0])

        # Partition candidates: upcoming obstacles ahead take top priority so the planner is never blinded by cleared obstacles.
        # For active chicanes or while still returning to raceline, retain obstacles so return continuity is preserved!
        min_ahead_s = -1.35 if (hasattr(self, 'current_chicane_side2') and self.current_chicane_side2 in ("left", "right")) else -0.75
        ahead_candidates = [(s_diff, obs) for s_diff, obs in candidates if s_diff >= min_ahead_s]
        passed_candidates = [(s_diff, obs) for s_diff, obs in candidates if s_diff < min_ahead_s]

        # Chicane persistence against LiDAR occlusion: if obstacle 2 was seen recently, keep it in ahead_candidates
        if len(ahead_candidates) == 1 and hasattr(self, 'cached_chicane_obs2') and self.cached_chicane_obs2 is not None:
            now_sec = self.get_clock().now().nanoseconds / 1e9
            cached_sec = getattr(self, 'cached_chicane_obs2_time_sec', 0.0)
            if now_sec - cached_sec < 1.8:
                s_diff2 = (self.cached_chicane_obs2.s_center - self.cur_s) % self.gb_max_s
                if s_diff2 > self.gb_max_s / 2.0:
                    s_diff2 -= self.gb_max_s
                if s_diff2 > ahead_candidates[0][0] + 0.30 and s_diff2 < self.lookahead:
                    ahead_candidates.append((s_diff2, self.cached_chicane_obs2))
                    ahead_candidates.sort(key=lambda item: item[0])

        if len(ahead_candidates) > 0:
            ahead_candidates.sort(key=lambda item: item[0])
            close_obs = [obs for _, obs in ahead_candidates]
        elif len(passed_candidates) > 0:
            passed_candidates.sort(key=lambda item: item[0], reverse=True)
            is_displaced = (abs(self.cur_d) > 0.08) if self.cur_d is not None else False
            max_passed_s = -5.80 if is_displaced else -1.50
            if passed_candidates[0][0] >= max_passed_s:
                close_obs = [passed_candidates[0][1]]
            else:
                close_obs = []
        else:
            close_obs = []

        return close_obs

    #################### VISUALIZATION FUNCTIONS####################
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
        mrk.pose.position.z = v / float(self.gb_vmax / 2)
        mrk.pose.orientation.w = 1.0

        return mrk

    def xy_to_point(self, x: float, y: float, opponent=True) -> Marker:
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

    # [변경] 원본 (x, y, s, d, v) 외에 해석적으로 계산한 psi_rad, kappa_radpm 및 잔여 벽 거리(d_left, d_right), ax_mps2까지 채워 제어기에 전달
    def xyv_to_wpnts(self, s: float, d: float, x: float, y: float, v: float,
                     psi: float = 0.0, kappa: float = 0.0,
                     d_left: float = 0.5, d_right: float = 0.5, ax: float = 0.0,
                     wpnts: OTWpntArray = None) -> Wpnt:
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
