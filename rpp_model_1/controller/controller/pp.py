#!/usr/bin/env python3

import logging
import numpy as np

class PP_Controller:
    """This class implements a Pure Pursuit controller for autonomous driving.
    Input and output topics are managed by the controller manager
    """

    def __init__(self, 
                t_clip_min,
                t_clip_max,
                m_l1,
                q_l1,
                speed_lookahead,
                lat_err_coeff,
                acc_scaler_for_steer,
                dec_scaler_for_steer,
                start_scale_speed,
                end_scale_speed,
                downscale_factor,
                speed_lookahead_for_steer,

                prioritize_dyn,
                trailing_gap,
                trailing_p_gain,
                trailing_i_gain,
                trailing_d_gain,
                blind_trailing_speed,

                loop_rate,
                wheelbase,
                
                logger_info = logging.info,
                logger_warn = logging.warn
            ):
        
        # Parameters from manager
        self.t_clip_min = t_clip_min
        self.t_clip_max = t_clip_max
        self.m_l1 = m_l1
        self.q_l1 = q_l1
        self.speed_lookahead = speed_lookahead
        self.lat_err_coeff = lat_err_coeff
        self.acc_scaler_for_steer = acc_scaler_for_steer
        self.dec_scaler_for_steer = dec_scaler_for_steer
        self.start_scale_speed = start_scale_speed
        self.end_scale_speed = end_scale_speed
        self.downscale_factor = downscale_factor
        self.speed_lookahead_for_steer = speed_lookahead_for_steer

        self.prioritize_dyn = prioritize_dyn
        self.trailing_gap = trailing_gap
        self.trailing_p_gain = trailing_p_gain
        self.trailing_i_gain = trailing_i_gain
        self.trailing_d_gain = trailing_d_gain
        self.blind_trailing_speed = blind_trailing_speed

        self.loop_rate = loop_rate
        self.wheelbase = wheelbase

        # Parameters in the controller
        self.lateral_error_list = [] # list of squared lateral error 
        self.curr_steering_angle = 0
        self.idx_nearest_waypoint = None # index of nearest waypoint to car
        self.track_length = None

        self.gap = None
        self.gap_should = None
        self.gap_error = None
        self.gap_actual = None
        self.v_diff = None
        self.i_gap = 0
        self.trailing_command = 2
        self.speed_command = None
        self.curvature_waypoints = 0
        self.max_curvature = 0.0

        self.d_vs = np.zeros(10)
        self.acceleration_command = 0
                
        self.logger_info = logger_info
        self.logger_warn = logger_warn

    # main loop    
    def main_loop(self, state, position_in_map, waypoint_array_in_map, speed_now, opponent, position_in_map_frenet, acc_now, track_length):
        # Updating parameters from manager
        self.state = state
        self.position_in_map = position_in_map
        self.waypoint_array_in_map = waypoint_array_in_map
        self.speed_now = speed_now
        self.opponent = opponent
        self.position_in_map_frenet = position_in_map_frenet
        self.acc_now = acc_now
        self.track_length = track_length
        ## PREPROCESS ##
        # speed vector
        yaw = self.position_in_map[0, 2]
        v = [np.cos(yaw)*self.speed_now, np.sin(yaw)*self.speed_now] 

        # calculate lateral error and lateral error norm (lateral_error, self.lateral_error_list, self.lat_e_norm)
        lat_e_norm, lateral_error = self.calc_lateral_error_norm()


        L1_point, L1_distance = self.calc_L1_point(lateral_error)
        
        ### LONGITUDINAL CONTROL ###
        self.speed_command = self.calc_speed_command(v, lat_e_norm)
        
        # POSTPROCESS for acceleration/speed decision
        if self.speed_command is not None:
            speed = np.max(self.speed_command, 0)
            acceleration = 0
            jerk = 0
        else:
            speed = 0
            jerk = 0
            acceleration = 0                
            self.logger_warn("[Controller] speed was none")

        ### LATERAL CONTROL ###
        steering_angle = None
        
        # if L1_point.any() is not None: 
        #     steering_angle = self.calc_steering_angle(L1_point, L1_distance, yaw, lat_e_norm, v)
        if (L1_point is not None) and (np.asarray(L1_point).size != 0) and np.all(np.isfinite(L1_point)):
            steering_angle = self.calc_steering_angle(L1_point, L1_distance, yaw, lat_e_norm, v)
        else: 
            raise Exception("L1_point is None")
        
        return speed, acceleration, jerk, steering_angle, L1_point, L1_distance, self.idx_nearest_waypoint
    
    def calc_steering_angle(self, L1_point, L1_distance, yaw, lat_e_norm, v):
        """ 
        The purpose of this function is to calculate the steering angle based on the L1 point, desired lateral acceleration and velocity

        Inputs:
            L1_point: point in frenet coordinates at L1 distance in front of the car
            L1_distance: distance of the L1 point to the car
            yaw: yaw angle of the car
            lat_e_norm: normed lateral error
            v : speed vector

        Returns:
            steering_angle: calculated steering angle

        
        """
        # lookahead for steer (steering delay incorporation by propagating position)
        if self.state == "TRAILING" and (self.opponent is not None):
            speed_la_for_lu = self.speed_now
        else:
            adv_ts_st = self.speed_lookahead_for_steer
            la_position_steer = [self.position_in_map[0, 0] + v[0]*adv_ts_st, self.position_in_map[0, 1] + v[1]*adv_ts_st]
            idx_la_steer = self.nearest_waypoint(la_position_steer, self.waypoint_array_in_map[:, :2])
            speed_la_for_lu = self.waypoint_array_in_map[idx_la_steer, 2]
        speed_for_lu = self.speed_adjust_lat_err(speed_la_for_lu, lat_e_norm)

        L1_vector = np.array([L1_point[0] - self.position_in_map[0, 0], L1_point[1] - self.position_in_map[0, 1]])
        if np.linalg.norm(L1_vector) == 0:
            self.logger_warn("[Controller] norm of L1 vector was 0, eta is set to 0")
            eta = 0
        else:
            eta = np.arcsin(np.dot([-np.sin(yaw), np.cos(yaw)], L1_vector)/np.linalg.norm(L1_vector))

        steering_angle = np.arctan(2*self.wheelbase*np.sin(eta)/L1_distance)

        # modifying steer based on acceleration
        steering_angle = self.acc_scaling(steering_angle)
        # modifying steer based on speed
        steering_angle = self.speed_steer_scaling(steering_angle, speed_for_lu)

        # modifying steer based on velocity
        steering_angle *= np.clip(1 + (self.speed_now/10), 1, 1.25)
        
        # limit change of steering angle
        threshold = 0.4
        if abs(steering_angle - self.curr_steering_angle) > threshold:
            self.logger_info(f"[PP Controller] steering angle clipped")
        steering_angle = np.clip(steering_angle, self.curr_steering_angle - threshold, self.curr_steering_angle + threshold) 
        self.curr_steering_angle = steering_angle
        return steering_angle

    def calc_L1_point(self, lateral_error):
        """
        The purpose of this function is to calculate the L1 point and distance
        
        Inputs:
            lateral_error: frenet d distance from car's position to nearest waypoint
        Returns:
            L1_point: point in frenet coordinates at L1 distance in front of the car
            L1_distance: distance of the L1 point to the car
        """
        
        self.idx_nearest_waypoint = self.nearest_waypoint(self.position_in_map[0, :2], self.waypoint_array_in_map[:, :2]) 
        
        # if all waypoints are equal set self.idx_nearest_waypoint to 0
        if np.isnan(self.idx_nearest_waypoint): 
            self.idx_nearest_waypoint = 0
        
        if len(self.waypoint_array_in_map[self.idx_nearest_waypoint:]) > 2:
            # Near-field preview window (18 waypoints = 1.8m) for responsive curvature regulation
            preview_slice = np.abs(self.waypoint_array_in_map[self.idx_nearest_waypoint:self.idx_nearest_waypoint + 18, 5])
            self.curvature_waypoints = 0.6 * float(np.mean(preview_slice)) + 0.4 * float(np.max(preview_slice))

        # calculate base L1 guidance
        is_overtake = ("OVERTAKE" in str(self.state))
        eff_m_l1 = (self.m_l1 * 0.80) if is_overtake else self.m_l1
        L1_distance = self.q_l1 + self.speed_now * eff_m_l1

        # Curvature-Regulated Adaptive Lookahead (Macenski et al., 2023 & Sukhil et al., 2021)
        k_curv = 0.90 if is_overtake else 0.32
        curv_reg_factor = 1.0 / (1.0 + k_curv * self.curvature_waypoints)
        min_reg = 0.35 if is_overtake else 0.45
        L1_distance *= np.clip(curv_reg_factor, min_reg, 1.0)

        # clip lower bound to avoid ultraswerve when far away from mincurv
        if is_overtake:
            spd_bound = 0.20 + 0.10 * self.speed_now
            lower_bound = float(np.clip(spd_bound, 0.30, 0.45))
        else:
            lat_err_bound = min(1.2, np.sqrt(2.0) * abs(lateral_error))
            lower_bound = max(self.t_clip_min, lat_err_bound)
        L1_distance = np.clip(L1_distance, lower_bound, self.t_clip_max)

        L1_point = self.waypoint_at_distance_before_car(L1_distance, self.waypoint_array_in_map[:,:2], self.idx_nearest_waypoint)
        return L1_point, L1_distance
    
    
    def calc_speed_command(self, v, lat_e_norm):
        """
        The purpose of this function is to isolate the speed calculation from the main control_loop
        
        Inputs:
            v: speed vector
            lat_e_norm: normed lateral error
            curvature_waypoints: -
        Returns:
            speed_command: calculated and adjusted speed, which can be sent to mux
        """

        # lookahead for speed (speed delay incorporation by propagating position)
        adv_ts_sp = self.speed_lookahead
        la_position = [self.position_in_map[0, 0] + v[0]*adv_ts_sp, self.position_in_map[0, 1] + v[1]*adv_ts_sp]
        idx_la_position = self.nearest_waypoint(la_position, self.waypoint_array_in_map[:, :2])
        global_speed = self.waypoint_array_in_map[idx_la_position, 2]
        n_wpnts = len(self.waypoint_array_in_map)
        is_overtake = ("OVERTAKE" in str(self.state))
        if n_wpnts > 10:
            preview_steps = max(15, min(65, int(self.speed_now * 9.5)))
            a_brake = 3.9
            for step_k in range(1, preview_steps + 1):
                wp_idx = (idx_la_position + step_k) % n_wpnts
                v_wp = float(self.waypoint_array_in_map[wp_idx, 2])
                k_wp = abs(float(self.waypoint_array_in_map[wp_idx, 5]))
                k_limit = 3.40 if is_overtake else 2.08
                if k_wp > 0.48:
                    v_wp = min(v_wp, float(np.sqrt(k_limit / k_wp)))
                elif (not is_overtake) and k_wp > 0.32:
                    v_wp = min(v_wp, float(np.sqrt(2.28 / k_wp)))
                if v_wp < global_speed:
                    d_k = step_k * 0.10
                    v_allow = float(np.sqrt(v_wp * v_wp + 2.0 * a_brake * d_k))
                    if v_allow < global_speed:
                        global_speed = v_allow
            k_now = abs(float(self.waypoint_array_in_map[idx_la_position, 5]))
            k_lim_now = 3.40 if is_overtake else 2.08
            if k_now > 0.48:
                global_speed = min(global_speed, float(np.sqrt(k_lim_now / k_now)))
            elif (not is_overtake) and k_now > 0.32:
                global_speed = min(global_speed, float(np.sqrt(2.28 / k_now)))
        if ("TRAILING" in str(self.state)) and ("TRAILING_TO_GBTRACK" not in str(self.state)) and (self.opponent is not None):
            is_static_obs = bool(self.opponent[3]) or (abs(self.opponent[2]) < 0.15)
            if is_static_obs:
                speed_command = global_speed * 0.98
            else:
                speed_command = self.trailing_controller(global_speed)
        else:
            self.trailing_speed = global_speed
            self.i_gap = 0
            speed_command = global_speed

        speed_command = self.speed_adjust_lat_err(speed_command, lat_e_norm)
        speed_command = self.speed_adjust_heading(speed_command)

        return speed_command
    
    def trailing_controller(self, global_speed):
        """
        Adjust the speed of the ego car to trail the opponent at a fixed distance
        Inputs:
            speed_command: velocity of global raceline
            self.opponent: frenet s position and vs velocity of opponent
            self.position_in_map_frenet: frenet s position and vs veloctz of ego car
        Returns:
            trailing_command: reference velocity for trailing
        """

        self.gap = (self.opponent[0] - self.position_in_map_frenet[0])%self.track_length # gap to opponent
        self.gap_actual = self.gap
        self.gap_should = self.trailing_gap
        self.gap_error = self.gap_should - self.gap_actual
        self.v_diff =  self.position_in_map_frenet[2] - self.opponent[2]
        self.i_gap = np.clip(self.i_gap + self.gap_error/self.loop_rate, -10, 10)
    
        p_value = self.gap_error * self.trailing_p_gain
        d_value = self.v_diff * self.trailing_d_gain
        i_value = self.i_gap * self.trailing_i_gain

        
        self.trailing_command = np.clip(self.opponent[2] - p_value - i_value - d_value, 0, global_speed) 
        if not self.opponent[4] and self.gap_actual > self.gap_should:
            self.trailing_command = max(self.blind_trailing_speed, self.trailing_command)

        return self.trailing_command
    

    def distance(self, point1, point2):
        return np.linalg.norm(point2 - point1)

    def acc_scaling(self, steer):
        """
        Steer scaling based on acceleration
        increase steer when accelerating
        decrease steer when decelerating

        Returns:
            steer: scaled steering angle based on acceleration
        """
        if np.mean(self.acc_now) >= 1:
            steer *= self.acc_scaler_for_steer
        elif np.mean(self.acc_now) <= -1:
            steer *= self.dec_scaler_for_steer
        return steer

    def speed_steer_scaling(self, steer, speed):
        """
        Steer scaling based on speed
        decrease steer when driving fast

        Returns:
            steer: scaled steering angle based on speed
        """
        speed_diff = max(0.1,self.end_scale_speed-self.start_scale_speed) # to prevent division by zero
        factor = 1 - np.clip((speed - self.start_scale_speed)/(speed_diff), 0.0, 1.0) * self.downscale_factor
        steer *= factor
        return steer

    def calc_lateral_error_norm(self):
        """
        Calculates lateral error

        Returns:
            lat_e_norm: normalization of the lateral error
            lateral_error: distance from car's position to nearest waypoint
        """
        # Calculate true tracking error to target local waypoints (whether raceline or avoidance spline)
        if self.waypoint_array_in_map is not None and len(self.waypoint_array_in_map) > 0 and self.position_in_map is not None:
            idx = int(self.nearest_waypoint(self.position_in_map[0, :2], self.waypoint_array_in_map[:, :2]))
            track_dist = float(np.linalg.norm(self.position_in_map[0, :2] - self.waypoint_array_in_map[idx, :2]))
            lateral_error = track_dist
        elif self.position_in_map_frenet is not None and len(self.position_in_map_frenet) > 1:
            lateral_error = abs(self.position_in_map_frenet[1])
        else:
            lateral_error = 0.0

        max_lat_e = 0.5
        min_lat_e = 0.
        lat_e_clip = np.clip(lateral_error, a_min=min_lat_e, a_max=max_lat_e)
        lat_e_norm = 0.5 * ((lat_e_clip - min_lat_e) / (max_lat_e - min_lat_e))
        return lat_e_norm, lateral_error

    def speed_adjust_lat_err(self, global_speed, lat_e_norm):
        """
        Reduce speed from the global_speed based on the lateral error 
        and curvature of the track. lat_e_coeff scales the speed reduction:
        lat_e_coeff = 0: no account for lateral error
        lat_e_coaff = 1: maximum accounting

        Returns:
            global_speed: the speed we want to follow
        """
        # Cap lat_e_coeff so normal racing lateral error doesn't cause excessive braking
        lat_e_coeff = min(0.30, self.lat_err_coeff)
        lat_e_norm *= 2 
        curv = np.clip(self.curvature_waypoints/0.28, 0, 1) # 0.28 ca. max curvature mean
        
        scale = (1 - lat_e_coeff + lat_e_coeff*np.exp(-lat_e_norm*curv))

        if "OVERTAKE" in str(self.state):
            # Avoidance trajectory already handles speed profiling; prevent double slowdown
            scale = max(0.92, scale)
        elif self.curvature_waypoints > 0.20:
            # Regulated Pure Pursuit: smoothly slow down on sharp bends to hug apex safely
            scale *= np.clip(1.0 / (1.0 + 2.4 * (self.curvature_waypoints - 0.20)), 0.62, 1.0)

        self.logger_info(f"[PP Controller]: lat_e_norm {lat_e_norm}, curv {curv}, scale {scale}")

        global_speed *= scale
        return global_speed
    
    # def speed_adjust_heading(self, speed_command):
    #     """
    #     Reduce speed from the global_speed based on the heading error.
    #     If the difference between the map heading and the actual heading
    #     is larger than 20 degrees, the speed gets scaled down linearly up to 0.5x
        
    #     Returns:
    #         global_speed: the speed we want to follow
    #     """
    
    #     heading = self.position_in_map[0,2]
    #     map_heading = self.waypoint_array_in_map[self.idx_nearest_waypoint, 6]
    #     if abs(heading - map_heading) > np.pi: # resolves wrapping issues
    #         heading_error = 2*np.pi - abs(heading- map_heading)
    #     else:
    #         heading_error = abs(heading - map_heading)

    #     self.logger_info(f"[PP Controller]: heading error {heading_error*180/np.pi} degrees")

    #     # if heading_error < np.pi/9: # 20 degrees error is okay
    #     if heading_error < np.pi/15: # 12 degrees error is okay
    #         return speed_command
    #     elif heading_error < np.pi/2: 
    #         # scaler = 1 - 0.5* heading_error/(np.pi/2) # scale linearly to 0.5x
    #         scaler = 1 - 0.65* heading_error/(np.pi/2) # scale linearly to 0.5x
    #     else:
    #         scaler = 0.5
    #     # self.logger_info(f"[MAP Controller] heading error decreasing velocity by {scaler}")
    #     return speed_command * scaler

    def speed_adjust_heading(self, speed_command):
        """
        헤딩 오차가 클수록 속도 감속.
        12° 이하는 무시, 90°에서 최소 스케일까지 선형 감속.
        """
        if self.waypoint_array_in_map is None or len(self.waypoint_array_in_map) == 0:
            return speed_command
        if self.position_in_map is None:
            return speed_command

        # 최근접 웨이포인트 인덱스를 내부에서 계산 (순서 의존성 제거)
        idx = int(self.nearest_waypoint(
            self.position_in_map[0, :2],
            self.waypoint_array_in_map[:, :2]
        ))

        heading     = float(self.position_in_map[0, 2])
        map_heading = float(self.waypoint_array_in_map[idx, 6])

        # 래핑된 각도 차이 [-pi, pi]
        dpsi = np.arctan2(np.sin(heading - map_heading), np.cos(heading - map_heading))
        heading_error = abs(dpsi)  # scalar

        # 임계값
        ok_thresh   = np.pi / 15   # ≈ 12 deg
        hard_thresh = np.pi / 2    # 90 deg
        min_scale   = 0.5          # 최소 50%

        if heading_error <= ok_thresh:
            scale = 1.0
        elif heading_error < hard_thresh:
            # 12°~90° 구간에서 1.0 → min_scale 선형 감소
            scale = min_scale + (1.0 - min_scale) * (1.0 - (heading_error - ok_thresh) / (hard_thresh - ok_thresh))
        else:
            scale = min_scale

        self.logger_info(f"[PP Controller] heading error={heading_error*180/np.pi:.1f} deg, speed scale={scale:.2f}")
        return speed_command * scale
        
    def nearest_waypoint(self, position, waypoints):
        """
        Calculates index of nearest waypoint to the car

        Returns:
            index of nearest waypoint to the car
        """        
        position_array = np.array([position]*len(waypoints))
        distances_to_position = np.linalg.norm(abs(position_array - waypoints), axis=1)
        return np.argmin(distances_to_position)

    def waypoint_at_distance_before_car(self, distance, waypoints, idx_waypoint_behind_car):
        """
        Calculates the waypoint at a certain frenet distance in front of the car

        Returns:
            waypoint as numpy array at a ceratin distance in front of the car
        """
        if distance is None:
            distance = self.t_clip_min
        d_distance = distance
        if "OVERTAKE" in str(self.state) and idx_waypoint_behind_car < len(waypoints) - 1:
            pts = waypoints[idx_waypoint_behind_car:]
            seg_dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum_dists = np.cumsum(seg_dists)
            d_index = int(np.searchsorted(cum_dists, d_distance)) + 1
            return np.array(waypoints[min(len(waypoints) - 1, idx_waypoint_behind_car + d_index)])
        waypoints_distance = 0.1
        d_index= int(d_distance/waypoints_distance + 0.5)

        return np.array(waypoints[min(len(waypoints) -1, idx_waypoint_behind_car + d_index)]) 