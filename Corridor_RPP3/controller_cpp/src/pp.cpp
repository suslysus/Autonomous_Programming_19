#include "pp.hpp"
#include <cmath>
#include <limits>
#include <algorithm>

PP_Controller::PP_Controller(
    double t_clip_min_,
    double t_clip_max_,
    double m_l1_,
    double q_l1_,
    double speed_lookahead_,
    double lat_err_coeff_,
    double acc_scaler_for_steer_,
    double dec_scaler_for_steer_,
    double start_scale_speed_,
    double end_scale_speed_,
    double downscale_factor_,
    double speed_lookahead_for_steer_,

    bool   prioritize_dyn_,
    double trailing_gap_,
    double trailing_p_gain_,
    double trailing_i_gain_,
    double trailing_d_gain_,
    double blind_trailing_speed_,
    double trailing_to_gbtrack_speed_scale_,

    double loop_rate_,
    double wheelbase_,

    Logger logger_info_,
    Logger logger_warn_)

  : t_clip_min(t_clip_min_), t_clip_max(t_clip_max_),
    m_l1(m_l1_), q_l1(q_l1_),
    speed_lookahead(speed_lookahead_), lat_err_coeff(lat_err_coeff_),
    acc_scaler_for_steer(acc_scaler_for_steer_), dec_scaler_for_steer(dec_scaler_for_steer_),
    start_scale_speed(start_scale_speed_), end_scale_speed(end_scale_speed_),
    downscale_factor(downscale_factor_), speed_lookahead_for_steer(speed_lookahead_for_steer_),
    prioritize_dyn(prioritize_dyn_),
    trailing_gap(trailing_gap_), trailing_p_gain(trailing_p_gain_),
    trailing_i_gain(trailing_i_gain_), trailing_d_gain(trailing_d_gain_),
    blind_trailing_speed(blind_trailing_speed_),
    trailing_to_gbtrack_speed_scale(trailing_to_gbtrack_speed_scale_),
    loop_rate(loop_rate_), wheelbase(wheelbase_),
    logger_info(logger_info_), logger_warn(logger_warn_) {}

PP_Controller::Output
PP_Controller::main_loop(const std::string& state,
                         const std::optional<Pose3>& position_in_map,
                         const std::vector<WpRow>& waypoint_array_in_map,
                         double speed_now,
                         const std::optional<Opp5>& opponent,
                         const std::optional<Fren4>& position_in_map_frenet,
                         const std::vector<double>& acc_now,
                         double track_length)
{
  // 업데이트
  state_         = state;
  if (position_in_map) pose_ = *position_in_map;
  wp_            = waypoint_array_in_map;
  speed_now_     = speed_now;
  opp_           = opponent;
  frenet_        = position_in_map_frenet;
  acc_now_       = acc_now;
  track_length_  = track_length;

  // PREPROCESS
  const double yaw = pose_[2];
  const Vec2 v{ std::cos(yaw)*speed_now_, std::sin(yaw)*speed_now_ };

  // lateral error (from frenet d)
  auto [lat_e_norm, lateral_error] = calc_lateral_error_norm();
  auto [L1_point, L1_distance] = calc_L1_point(lateral_error);


  // 종방향 속도 목표를 계산한다.
  // 일반 주행에서는 현재 위치보다 조금 앞선 웨이포인트의 제한 속도를 사용한다.
  // 단, 코너 출구가 가까워지는 상황에서는 조건을 만족할 때 출구 쪽 속도를 미리 반영한다.
  // LONGITUDINAL: Asymmetric Corner-Exit Acceleration Preview + Pre-Corner Safety
  // On corner exits (upcoming wp speed > current wp speed), preview 0.22s ahead to eliminate
  // throttle-lag out of apexes without ever raising top speed or delaying corner-entry braking.
  const double adv_ts_sp = speed_lookahead;
  const Vec2 la_pos{ pose_[0] + v[0]*adv_ts_sp, pose_[1] + v[1]*adv_ts_sp };
  const int idx_la = nearest_waypoint(la_pos, wp_);
  double global_speed = (idx_la >= 0) ? wp_[idx_la][2] : 0.0;

  // GB_TRACK 주행 중이고, 가까운 상대 차량이 없으며 차체가 경로를 안정적으로 따라갈 때만
  // 짧은 시간 뒤의 웨이포인트를 확인한다.
  // 미리 보는 위치의 속도 제한이 더 높고 해당 지점의 곡률이 작으면
  // 코너 탈출 구간의 가속 지연을 줄이도록 목표 속도를 높인다.

  if (state_ == "StateType.GB_TRACK" && idx_la >= 0 && !wp_.empty()) {
    bool opp_close = false;
    if (opp_ && frenet_ && (*opp_)[4] > 0.5 && track_length_ > 1.0) {
      const double opp_gap = std::fmod((*opp_)[0] - (*frenet_)[0] + track_length_, track_length_);
      if (opp_gap < 8.0) opp_close = true;
    }
    const double lat_off = frenet_ ? std::abs((*frenet_)[1]) : 0.0;
    const double dpsi = std::abs(std::atan2(
        std::sin(yaw - wp_[idx_la][6]),
        std::cos(yaw - wp_[idx_la][6])));
    if (!opp_close && lat_off < 0.22 && dpsi < 0.18) {
      const double exit_preview_t = 0.18; // [s] corner-exit acceleration preview
      const Vec2 exit_pos{ pose_[0] + v[0]*exit_preview_t, pose_[1] + v[1]*exit_preview_t };
      const int idx_exit = nearest_waypoint(exit_pos, wp_);
      if (idx_exit >= 0 && wp_[idx_exit][2] > global_speed) {
        const double exit_k = std::abs(wp_[idx_exit][5]);
        if (exit_k < 0.30) {
          global_speed = wp_[idx_exit][2];
        }
      }
    }
  }

  // 추종 상태에서는 앞차와의 간격을 고려한 속도를 사용한다.
  // TRAILING_TO_GBTRACK 전환 중에는 전환용 속도 계수를 적용하고,
  // 그 외 상태에서는 전역 경로의 목표 속도를 사용한다.
  if (state_ == "StateType.TRAILING" && opp_ && frenet_) {
    speed_command_ = trailing_controller(global_speed);
  } else if (state_ == "StateType.TRAILING_TO_GBTRACK") {
    speed_command_ = global_speed * trailing_to_gbtrack_speed_scale;
  } else {
    i_gap_ = 0.0;
    speed_command_ = global_speed;
  }

  // 곡률 최신값을 반영해 감속
  speed_command_ = speed_adjust_lat_err(speed_command_, lat_e_norm);
  speed_command_ = speed_adjust_heading(speed_command_);

  // POSTPROCESS ...
  double speed = std::isfinite(speed_command_) ? std::max(speed_command_, 0.0) : 0.0;

  // LATERAL (이미 계산한 L1을 재사용)
  double steering_angle = calc_steering_angle(L1_point, L1_distance, yaw, lat_e_norm, v);

  return {speed, 0.0, 0.0, steering_angle, L1_point, L1_distance, idx_nearest_wp_};
}

// 입력 위치에서 가장 가까운 웨이포인트 인덱스를 찾는다.
// 웨이포인트가 비어 있으면 -1을 반환한다.
int PP_Controller::nearest_waypoint(const Vec2& position, const std::vector<WpRow>& waypoints) const {
  if (waypoints.empty()) return -1;
  int best = 0;
  double best_d2 = std::numeric_limits<double>::infinity();
  for (int i=0;i<(int)waypoints.size();++i) {
    double dx = position[0] - waypoints[i][0];
    double dy = position[1] - waypoints[i][1];
    double d2 = dx*dx + dy*dy;
    if (d2 < best_d2) { best_d2 = d2; best = i; }
  }
  return best;
}

// 차량 위치에서 지정한 거리만큼 앞에 있는 웨이포인트를 선택한다.
// 웨이포인트 간격을 일정하다고 가정해 거리를 인덱스 오프셋으로 변환한다.
PP_Controller::Vec2
PP_Controller::waypoint_at_distance_before_car(double distance,
                                               const std::vector<WpRow>& waypoints,
                                               int idx_waypoint_behind_car) const
{
  if (distance <= 0.0) distance = t_clip_min;
  const double waypoints_distance = 0.1; // 동일 가정
  const int d_index = static_cast<int>(distance/waypoints_distance + 0.5);
  const int idx = std::min((int)waypoints.size()-1, idx_waypoint_behind_car + d_index);
  return Vec2{ waypoints[idx][0], waypoints[idx][1] };
}

std::pair<double,double> PP_Controller::calc_lateral_error_norm() const {
  // frenet d 사용 (tracks lateral offset from racing line; protects wall-hugging overtakes)
  // Frenet 좌표의 횡방향 오차 d를 읽어 절댓값으로 사용한다.
  // 최대 횡오차 범위로 제한한 뒤 속도·조향 보정에 사용할 값으로 변환한다.
  double lateral_error = 0.0;
  if (frenet_) lateral_error = std::abs((*frenet_)[1]); // d
  const double max_lat_e = 0.5, min_lat_e = 0.0;
  const double lat_e_clip = clip(lateral_error, min_lat_e, max_lat_e);
  const double lat_e_norm = 0.5 * ((lat_e_clip - min_lat_e) / (max_lat_e - min_lat_e));
  return {lat_e_norm, lateral_error};
}

double PP_Controller::speed_adjust_lat_err(double global_speed, double lat_e_norm) const {
  const double lat_e_coeff = clip(lat_err_coeff, 0.0, 1.0);
  const double lat_e = lat_e_norm * 2.0;
  // Physics-based lateral-acceleration utilization:
  // Eliminates phantom speed drops on low-G straights/exits while preserving full hairpin/overtake protection.
  // 속도와 경로 곡률로 횡가속도 사용률을 추정한다.
  // 직선·완만한 구간에서 불필요한 감속은 줄이고,
  // 추월 중이거나 곡률이 큰 구간에서는 코너 대응 감속을 유지한다.
  const double ay_util = clip((speed_now_ * speed_now_ * curvature_waypoints_) / 5.50, 0.0, 1.0);
  const bool is_overtake = (state_.find("OVERTAKE") != std::string::npos);
  const double curv = (is_overtake || curvature_waypoints_ > 0.30)
      ? std::max(ay_util, clip(curvature_waypoints_ / 0.65, 0.0, 1.0))
      : ay_util;
  return global_speed * (1.0 - lat_e_coeff + lat_e_coeff * std::exp(-lat_e * curv));
}

// 차량 진행 방향과 최근접 웨이포인트 방향의 차이를 계산해 속도를 보정한다.
// 방향 오차가 커질수록 목표 속도에 낮은 배율을 적용한다.
double PP_Controller::speed_adjust_heading(double speed_command) const {
  if (wp_.empty()) return speed_command;

  // 최근접 웨이포인트 인덱스를 내부에서 계산 (순서 의존성 제거)
  const int idx = nearest_waypoint({pose_[0], pose_[1]}, wp_);
  if (idx < 0 || idx >= static_cast<int>(wp_.size())) return speed_command;

  const double heading     = pose_[2];
  const double map_heading = wp_[idx][6];

  // 래핑된 각도 차이 dpsi ∈ [-pi, pi]
  const double dpsi = std::atan2(std::sin(heading - map_heading), std::cos(heading - map_heading));
  const double heading_error = std::abs(dpsi);

  // 임계값 및 최소 스케일
  const double ok_thresh   = M_PI / 9.0; // ≈ 20 degrees
  const double hard_thresh = M_PI / 2.0;  // 90 degrees
  const double min_scale   = 0.7;         // 최소 70%

  double scale = 1.0;
  if (heading_error <= ok_thresh) {
    scale = 1.0;
  } else if (heading_error < hard_thresh) {
    // 20°~90° 구간에서 1.0 → 0.5 선형 감소
    const double t = (heading_error - ok_thresh) / (hard_thresh - ok_thresh); // ∈ (0,1)
    scale = min_scale + (1.0 - min_scale) * (1.0 - t);
  } else {
    scale = min_scale;
  }

  // 로깅 (deg 표기)
  const double deg = heading_error * 180.0 / M_PI;
  // logger_info(("[PP] heading error=" + std::to_string(deg) + " deg, speed scale=" + std::to_string(scale)).c_str());

  return speed_command * scale;
}

// 현재 가속도 평균을 기준으로 조향값을 보정한다.
// 가속 중에는 가속 조향 계수, 감속 중에는 감속 조향 계수를 적용한다.
double PP_Controller::acc_scaling(double steer) const {
  double mean_acc = 0.0;
  if (!acc_now_.empty()) {
    for (double a : acc_now_) mean_acc += a;
    mean_acc /= (double)acc_now_.size();
  }
  if (mean_acc >= 1.0)      steer *= acc_scaler_for_steer;
  else if (mean_acc <= -1.0)steer *= dec_scaler_for_steer;
  return steer;
}

// 속도 구간에 따라 조향 크기를 보정한다.
// start_scale_speed부터 end_scale_speed까지 설정된 비율만큼 조향을 줄인다.
double PP_Controller::speed_steer_scaling(double steer, double speed) const {
  const double speed_diff = std::max(0.1, end_scale_speed - start_scale_speed);
  const double factor = 1.0 - clip((speed - start_scale_speed)/speed_diff, 0.0, 1.0) * downscale_factor;
  return steer * factor;
}

// 앞차와의 간격 및 상대 속도를 이용해 추종 목표 속도를 계산한다.
// P·I·D 항을 적용하고, 앞차가 보이지 않는 상황에서는 설정된 조건에 따라
// blind_trailing_speed를 사용한다.
double PP_Controller::trailing_controller(double global_speed) {
  // opp_[2]=vs, frenet_[0]=s, [2]=vs
  const double opp_s = (*opp_)[0];
  const double opp_vs= (*opp_)[2];
  const bool opp_visible = ((*opp_)[4] > 0.5);

  const double my_s  = (*frenet_)[0];
  const double my_vs = (*frenet_)[2];

  gap_ = std::fmod(opp_s - my_s + track_length_, track_length_);
  gap_actual_ = gap_;
  gap_should_ = trailing_gap;
  gap_error_  = gap_should_ - gap_actual_;
  v_diff_     = my_vs - opp_vs;
  i_gap_ = clip(i_gap_ + gap_error_/loop_rate, -10.0, 10.0);

  const double p_value = gap_error_ * trailing_p_gain;
  const double d_value = v_diff_    * trailing_d_gain;
  const double i_value = i_gap_     * trailing_i_gain;

  trailing_command_ = clip(opp_vs - p_value - i_value - d_value, 0.0, global_speed);
  if (!opp_visible && gap_actual_ > gap_should_) {
    trailing_command_ = std::max(blind_trailing_speed, trailing_command_);
  }
  return trailing_command_;
}

std::pair<PP_Controller::Vec2,double>
PP_Controller::calc_L1_point(double lateral_error) {
  idx_nearest_wp_ = nearest_waypoint({pose_[0], pose_[1]}, wp_);
  if (idx_nearest_wp_ < 0) idx_nearest_wp_ = 0;

  if ((int)wp_.size() - idx_nearest_wp_ > 2) {
    // 평균 곡률
    double sum=0.0; int cnt=0;
    for (int i=idx_nearest_wp_; i<(int)wp_.size(); ++i) { sum += std::abs(wp_[i][5]); ++cnt; }
    curvature_waypoints_ = (cnt>0) ? (sum/cnt) : 0.0;
  }

  // 주행 상태와 평균 곡률에 따라 L1 거리를 조절한다.
  // 추월 중에는 완만한 회피에서 조향 반응을 조정하고,
  // 급한 코너에서는 L1 거리의 하한을 다르게 적용해 코너 절삭을 줄인다.
  const bool is_overtake = (state_.find("OVERTAKE") != std::string::npos);
  const double eff_m_l1 = is_overtake ? (m_l1 * 0.80) : m_l1;
  double L1_distance = q_l1 + speed_now_ * eff_m_l1;

  // Smooth lookahead on straight/gentle evasion (eliminates wobble),
  // while still tightening L1 on high-curvature chicanes/hairpins so PP doesn't cut corners.
  const double k_curv = is_overtake ? ((curvature_waypoints_ > 0.55) ? 0.85 : 0.45) : 0.35;
  const double curv_reg_factor = 1.0 / (1.0 + k_curv * curvature_waypoints_);
  const double min_reg = is_overtake ? ((curvature_waypoints_ > 0.55) ? 0.38 : 0.55) : 0.45;
  L1_distance *= clip(curv_reg_factor, min_reg, 1.0);

  if (is_overtake) {
    if (curvature_waypoints_ > 0.55) {
      const double spd_bound = 0.20 + 0.08 * speed_now_;
      const double lower_bound = clip(spd_bound, 0.26, 0.45);
      L1_distance = clip(L1_distance, lower_bound, t_clip_max);
    } else {
      const double spd_bound = 0.32 + 0.10 * speed_now_;
      const double lower_bound = std::max(clip(spd_bound, 0.38, 0.65), 1.10 * std::abs(lateral_error));
      L1_distance = clip(L1_distance, lower_bound, t_clip_max);
    }
  } else {
    const double lower_bound = std::max(t_clip_min, std::sqrt(2.0)*std::abs(lateral_error));
    L1_distance = clip(L1_distance, lower_bound, t_clip_max);
  }

  Vec2 L1_point = waypoint_at_distance_before_car(L1_distance, wp_, idx_nearest_wp_);
  return {L1_point, L1_distance};
}

// L1 목표점과 차량 진행 방향의 차이로 기본 조향각을 계산한다.
// 가속도·속도에 따른 보정 후 조향각 변화량을 제한한다.
double PP_Controller::calc_steering_angle(const Vec2& L1_point,
                                          double L1_distance,
                                          double yaw,
                                          double lat_e_norm,
                                          const Vec2& v)
{
  // speed lookahead for steering
  double speed_la_for_lu = 0.0;
  if (state_ == "StateType.TRAILING" && opp_) {
    speed_la_for_lu = speed_now_;
  } else {
    const double adv_ts_st = speed_lookahead_for_steer;
    const Vec2 la_pos{ pose_[0] + v[0]*adv_ts_st, pose_[1] + v[1]*adv_ts_st };
    const int idx = nearest_waypoint(la_pos, wp_);
    speed_la_for_lu = (idx>=0) ? wp_[idx][2] : speed_now_;
  }
  const double speed_for_lu = speed_adjust_lat_err(speed_la_for_lu, lat_e_norm);

  // eta
  const Vec2 L1_vec{ L1_point[0] - pose_[0], L1_point[1] - pose_[1] };
  const double L1_norm = std::hypot(L1_vec[0], L1_vec[1]);
  double eta = 0.0;
  if (L1_norm <= 1e-8) {
    logger_warn("[PP] norm(L1_vector)==0, eta=0");
  } else {
    const double dot = (-std::sin(yaw))*L1_vec[0] + ( std::cos(yaw))*L1_vec[1];
    eta = std::asin( clip(dot / L1_norm, -1.0, 1.0) );
  }

  double steer = std::atan( 2.0 * wheelbase * std::sin(eta) / std::max(1e-6, L1_distance) );

  steer = acc_scaling(steer);
  steer = speed_steer_scaling(steer, speed_for_lu);

  // velocity-based scaling
  steer *= clip(1.0 + (speed_now_ / 10.0), 1.0, 1.25);

  // rate limit
  const double threshold = 0.42;
  if (std::abs(steer - curr_steering_angle_) > threshold) {
    // logger_info("[PP] steering angle clipped");
  }
  steer = clip(steer, curr_steering_angle_ - threshold, curr_steering_angle_ + threshold);
  curr_steering_angle_ = steer;

  return steer;
}
