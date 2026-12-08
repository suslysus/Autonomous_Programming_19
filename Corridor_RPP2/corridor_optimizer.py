# =============================================================================
# [rpp_model_4 신규 도입 - Multi-Homotopy Corridor-Constrained QP Optimizer]
# - 트랙 구간별 하드코딩 규칙을 완전히 대체하는 일반화된 회피 궤적 최적화 엔진.
# - 핵심 파이프라인:
#   1) 트랙 기하학(좌/우 벽 폭 + 곡률 기반 내벽 코너-커팅 버퍼)으로 주행 가능 회랑(Corridor) 구성
#   2) 전방 최대 3개 장애물의 모든 좌/우 통과 조합(2^M <= 8개 호모토피)에 대해 각각 회랑 경계(lb, ub) 생성
#   3) LAPACK 밴드 행렬 기반 고속 Active-Set QP(solveh_banded)로 각 회랑 내 최소 곡률 궤적 d(s) 계산
#   4) 직교 좌표계(x, y) 기준 장애물 거리 + Pure Pursuit 룩어헤드 현(chord) 충돌 여유 검증
#   5) 횡가속도(ay_max)·조향 변화율·협소 회랑·역방향 제동(a_brake) 기반 물리 속도 프로파일 생성 및 최적 후보 선택
# =============================================================================
import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import solveh_banded


@dataclass
class TrackData:
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    kappa: np.ndarray
    dl: np.ndarray
    dr: np.ndarray
    vx: np.ndarray
    ax: np.ndarray
    max_s: float
    ds: float


@dataclass
class ObsInfo:
    obs_id: int
    s_center: float
    s_start: float
    s_end: float
    d_center: float
    d_left: float
    d_right: float
    size: float
    s_diff: float  # signed longitudinal distance from ego cur_s
    x: float
    y: float
    half_s: float
    half_d: float


@dataclass
class CandidateResult:
    sides: Tuple[str, ...]
    s_unwrapped: np.ndarray
    d: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray
    v: np.ndarray
    min_obs_clearance: float
    min_wall_clearance: float
    infeasible_amount: float
    cost: float


def build_track_data(gb_wpnts, gb_scaled_wpnts) -> TrackData:
    """글로벌 웨이포인트(경로 기하학 + 스케일 속도)를 벡터 연산용 TrackData 배열로 변환."""
    n = len(gb_wpnts)
    s = np.array([w.s_m for w in gb_wpnts], dtype=np.float64)
    x = np.array([w.x_m for w in gb_wpnts], dtype=np.float64)
    y = np.array([w.y_m for w in gb_wpnts], dtype=np.float64)
    psi = np.array([w.psi_rad for w in gb_wpnts], dtype=np.float64)
    kappa = np.array([w.kappa_radpm for w in gb_wpnts], dtype=np.float64)
    dl = np.array([w.d_left for w in gb_wpnts], dtype=np.float64)
    dr = np.array([w.d_right for w in gb_wpnts], dtype=np.float64)
    vx = np.array([w.vx_mps for w in gb_scaled_wpnts], dtype=np.float64)
    ax = np.array([w.ax_mps2 for w in gb_scaled_wpnts], dtype=np.float64)
    ds = float(s[1] - s[0]) if n > 1 else 0.1
    max_s = float(s[-1] + ds)
    nx = -np.sin(psi)
    ny = np.cos(psi)
    return TrackData(
        s=s, x=x, y=y, psi=psi, nx=nx, ny=ny,
        kappa=kappa, dl=dl, dr=dr, vx=vx, ax=ax,
        max_s=max_s, ds=ds,
    )


def sample_track(track: TrackData, s_mod: np.ndarray) -> Dict[str, np.ndarray]:
    """순환 트랙 위 임의의 s 좌표 배열에 대해 위치·헤딩(단위벡터 보간)·곡률·벽 폭·속도를 고속 선형 보간."""
    n = len(track.s)
    f_idx = (s_mod / track.ds) % n
    i0 = np.floor(f_idx).astype(np.int64) % n
    i1 = (i0 + 1) % n
    a = f_idx - np.floor(f_idx)

    # Interpolate angle via unit vector to avoid wrap artifacts
    c_psi = (1.0 - a) * np.cos(track.psi[i0]) + a * np.cos(track.psi[i1])
    s_psi = (1.0 - a) * np.sin(track.psi[i0]) + a * np.sin(track.psi[i1])
    psi = np.arctan2(s_psi, c_psi)

    return {
        "x": (1.0 - a) * track.x[i0] + a * track.x[i1],
        "y": (1.0 - a) * track.y[i0] + a * track.y[i1],
        "psi": psi,
        "nx": -np.sin(psi),
        "ny": np.cos(psi),
        "kappa": (1.0 - a) * track.kappa[i0] + a * track.kappa[i1],
        "dl": (1.0 - a) * track.dl[i0] + a * track.dl[i1],
        "dr": (1.0 - a) * track.dr[i0] + a * track.dr[i1],
        "vx": (1.0 - a) * track.vx[i0] + a * track.vx[i1],
        "ax": (1.0 - a) * track.ax[i0] + a * track.ax[i1],
    }


def _rolling_min_forward(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = arr.copy()
    for shift in range(1, window):
        if shift < n:
            out[:-shift] = np.minimum(out[:-shift], arr[shift:])
    return out


class CorridorOptimizer:
    """
    General multi-homotopy corridor-constrained trajectory optimizer.

    Replaces ad-hoc track-section rules with:
      1. Geometric wall + corner-cutting inner-wall margin corridor.
      2. Multi-homotopy (L/R) corridor generation for up to 3 obstacles ahead.
      3. Strictly convex L-BFGS-B smooth trajectory optimization inside each corridor.
      4. Exact Cartesian obstacle + Pure Pursuit lookahead chord clearance verification.
      5. Curvature-limited + clearance-aware backward-braking speed profile.
    """

    def __init__(self):
        self.car_half_width = 0.155
        self.wall_margin = 0.22
        self.wall_margin_hard = 0.175
        # [Corridor-RPP 변경 1] 고속(global_limit 0.68) 안정성 강화를 위한 기본 마진·물리 한계 조정:
        # obs_d_pad(0.36->0.38), obs_d_pad_hard(0.21->0.23), obs_s_pad_pre(0.70->0.95) 상향,
        # ay_max(4.2->3.8), a_brake(2.5->1.95) 보수화로 코너 회피·조기 제동 안정성 확보
        self.obs_d_pad = 0.38
        self.obs_d_pad_hard = 0.23
        # [Corridor-RPP2 변경 1] 전방 진입 패딩(obs_s_pad_pre: 0.95->1.10) 확대 및
        # 후방 탈출 패딩(obs_s_pad_post: 1.05->0.65) 축소로 조기 회피 진입 + 탈출벽 압박 완화
        self.obs_s_pad_pre = 1.10
        self.obs_s_pad_post = 0.65
        self.ay_max = 3.8
        self.a_brake = 1.95
        self.grid_ds = 0.25

    def _compute_track_bounds(
        self, tr: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """트랙 벽면 경계 계산: 전방 0.50m 롤링 최소 벽 폭 + 곡률 기반 내벽 코너-커팅 버퍼(하드코딩 없음)."""
        dl = tr["dl"]
        dr = tr["dr"]
        kappa = tr["kappa"]

        # Lookahead rolling min (~0.50m ahead) so Pure Pursuit doesn't pull into upcoming wall pinches
        dl_fwd = _rolling_min_forward(dl, 3)
        dr_fwd = _rolling_min_forward(dr, 3)
        dl_eff = 0.45 * dl + 0.55 * dl_fwd
        dr_eff = 0.45 * dr + 0.55 * dr_fwd

        # Geometric inner-wall corner-cutting buffer (no hardcoded track s coordinates!)
        # Positive kappa = left turn -> left wall is inside; negative kappa = right turn -> right wall is inside
        inner_pad_l = np.minimum(0.10, 0.11 * np.maximum(0.0, kappa - 0.28))
        inner_pad_r = np.minimum(0.10, 0.11 * np.maximum(0.0, -kappa - 0.28))

        # Also look ahead ~0.50m for upcoming sharp curves
        inner_pad_l = np.maximum(inner_pad_l, 0.6 * _rolling_min_forward(-inner_pad_l, 3) * -1.0)
        inner_pad_r = np.maximum(inner_pad_r, 0.6 * _rolling_min_forward(-inner_pad_r, 3) * -1.0)

        # [Corridor-RPP2 변경 2] 급헤어핀(|kappa| > 0.55) 외벽 스윙 버퍼(outer_pad) 및 협소 벽면 핀치 버퍼(pinch_pad) 추가:
        # - 급커브 진입~탈출(전방 0.75m, 후방 0.50m) 구간에서 전방 외측 범퍼 스윙 및 PP 추종 지연으로 인한 외벽 접촉 방지
        # - 레이스라인~벽 거리가 0.60m 미만인 협소 구간(pinch_pad)에서 추가 벽면 여유 확보
        outer_pad_r = np.minimum(0.14, 0.30 * np.maximum(0.0, kappa - 0.55))
        outer_pad_l = np.minimum(0.14, 0.30 * np.maximum(0.0, -kappa - 0.55))
        outer_pad_r = np.maximum(outer_pad_r, 0.70 * _rolling_min_forward(-outer_pad_r, 3) * -1.0)
        outer_pad_l = np.maximum(outer_pad_l, 0.70 * _rolling_min_forward(-outer_pad_l, 3) * -1.0)
        # Extend outer-wall buffer ~0.50m past hairpin exit where car still swings wide
        if len(outer_pad_r) > 2:
            outer_pad_r_back = np.maximum(
                np.concatenate([[0.0], outer_pad_r[:-1]]),
                np.concatenate([[0.0, 0.0], outer_pad_r[:-2]]),
            )
            outer_pad_l_back = np.maximum(
                np.concatenate([[0.0], outer_pad_l[:-1]]),
                np.concatenate([[0.0, 0.0], outer_pad_l[:-2]]),
            )
            outer_pad_r = np.maximum(outer_pad_r, 0.80 * outer_pad_r_back)
            outer_pad_l = np.maximum(outer_pad_l, 0.80 * outer_pad_l_back)

        # [Corridor-RPP 변경 2] 속도 연동 벽면 버퍼(speed_wall_pad) 추가:
        # 5.0 m/s 이상 고속 직선에서 Pure Pursuit 미세 흔들림 대비 최대 +0.08m 벽면 여유 추가
        speed_wall_pad = np.minimum(0.08, 0.025 * np.maximum(0.0, tr["vx"] - 5.0))
        # Narrow-wall pinch buffer: when wall is tight (<0.60m from raceline), keep nose clear
        pinch_pad_l = np.minimum(0.08, 0.35 * np.maximum(0.0, 0.60 - dl_eff))
        pinch_pad_r = np.minimum(0.08, 0.35 * np.maximum(0.0, 0.60 - dr_eff))

        ub_track = dl_eff - (self.wall_margin + speed_wall_pad) - inner_pad_l - outer_pad_l - pinch_pad_l
        lb_track = -(dr_eff - (self.wall_margin + speed_wall_pad) - inner_pad_r - outer_pad_r - pinch_pad_r)

        ub_hard = dl - self.wall_margin_hard
        lb_hard = -(dr - self.wall_margin_hard)

        # Ensure ub_track >= lb_track everywhere
        mid = 0.5 * (lb_track + ub_track)
        inv = lb_track > ub_track
        lb_track[inv] = mid[inv]
        ub_track[inv] = mid[inv]

        return lb_track, ub_track, lb_hard, ub_hard

    def _solve_corridor_qp(
        self,
        cur_d: float,
        lb: np.ndarray,
        ub: np.ndarray,
        d_ref: np.ndarray,
        w_ref: np.ndarray,
    ) -> np.ndarray:
        """고속 LAPACK 밴드 행렬 Active-Set QP 솔버 (후보당 <0.1ms):
        목적함수 = sum(w_ref*(d - d_ref)^2 + w1*(d')^2 + w2*(d'')^2), 제약조건 = lb <= d <= ub, d[0] = cur_d."""
        n = len(lb)
        d_start = float(np.clip(cur_d, lb[0], ub[0]))

        w1 = 1.4   # lateral slope penalty (d')^2
        w2 = 7.0   # lateral curvature penalty (d'')^2

        diag0 = w_ref.copy()
        diag1 = np.zeros(n - 1, dtype=np.float64)
        diag2 = np.zeros(n - 2, dtype=np.float64)

        diag0[:-1] += w1
        diag0[1:] += w1
        diag1 -= w1

        diag0[:-2] += w2
        diag0[1:-1] += 4.0 * w2
        diag0[2:] += w2
        diag1[:-1] -= 2.0 * w2
        diag1[1:] -= 2.0 * w2
        diag2 += w2

        ab = np.zeros((3, n), dtype=np.float64)
        ab[0, 2:] = diag2
        ab[1, 1:] = diag1
        ab[2, :] = diag0

        big = 1e6
        rhs_base = w_ref * d_ref
        ab[2, 0] += big
        rhs_base[0] += big * d_start

        pinned = np.full(n, np.nan, dtype=np.float64)
        pinned[0] = d_start

        for _ in range(7):
            ab_cur = ab.copy()
            rhs = rhs_base.copy()
            p_mask = ~np.isnan(pinned)
            p_mask[0] = False
            if np.any(p_mask):
                ab_cur[2, p_mask] += big
                rhs[p_mask] += big * pinned[p_mask]
            d = solveh_banded(ab_cur, rhs, lower=False)
            viol_lo = d < lb - 1e-4
            viol_hi = d > ub + 1e-4
            if not np.any(viol_lo) and not np.any(viol_hi):
                return np.clip(d, lb, ub)
            pinned[viol_lo] = lb[viol_lo]
            pinned[viol_hi] = ub[viol_hi]

        return np.clip(d, lb, ub)

    def _evaluate_candidate(
        self,
        sides: Tuple[str, ...],
        s_grid: np.ndarray,
        d: np.ndarray,
        tr: Dict[str, np.ndarray],
        lb_hard: np.ndarray,
        ub_hard: np.ndarray,
        lb_eff: np.ndarray,
        ub_eff: np.ndarray,
        obstacles: List[ObsInfo],
        infeasible_amount: float,
        prev_sides: Optional[List[Tuple[float, str]]] = None,
        max_s: float = 50.0,
        cur_vs: float = 2.5,
        cur_d: float = 0.0,
    ) -> CandidateResult:
        """후보 궤적 평가: (1) 직교 좌표 투영·곡률 계산 (2) 점·PP 룩어헤드 현 충돌 여유 검증
        (3) 물리 기반 속도 프로파일 및 역방향 제동 패스 (4) 주행시간·충돌·여유·곡률·히스테리시스 총비용 산출."""
        # 1. Exact Cartesian projection
        x = tr["x"] + d * tr["nx"]
        y = tr["y"] + d * tr["ny"]

        dx = np.gradient(x)
        dy = np.gradient(y)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)

        seg_dx = np.diff(x)
        seg_dy = np.diff(y)
        ds_xy = np.hypot(seg_dx, seg_dy)
        ds_xy = np.maximum(ds_xy, 1e-3)

        psi = np.arctan2(dy, dx)
        denom = np.power(dx * dx + dy * dy, 1.5) + 1e-6
        kappa = (dx * ddy - dy * ddx) / denom
        kappa = np.clip(kappa, -3.0, 3.0)

        # 2. Exact Cartesian obstacle clearance (points + Pure Pursuit ~0.45m chord midpoints)
        min_obs_clearance = 10.0
        local_obs_clear = np.full(len(s_grid), 10.0, dtype=np.float64)

        chord_shift = 2  # 2 * 0.25m = 0.50m lookahead chord
        if len(x) > chord_shift:
            cx = 0.5 * (x[:-chord_shift] + x[chord_shift:])
            cy = 0.5 * (y[:-chord_shift] + y[chord_shift:])
        else:
            cx, cy = x, y

        for obs in obstacles:
            r_eff = max(0.16, 0.5 * obs.size) + self.car_half_width
            # Distance from trajectory points
            dist_pts = np.hypot(x - obs.x, y - obs.y) - r_eff
            local_obs_clear = np.minimum(local_obs_clear, dist_pts)
            min_pt = float(np.min(dist_pts))

            # Distance from Pure Pursuit lookahead chord midpoints
            dist_chord = np.hypot(cx - obs.x, cy - obs.y) - r_eff
            min_ch = float(np.min(dist_chord))

            min_obs_clearance = min(min_obs_clearance, min_pt, min_ch)

        # Wall clearance relative to hard car boundary
        wall_clear_l = ub_hard - d
        wall_clear_r = d - lb_hard
        min_wall_clearance = float(np.min(np.minimum(wall_clear_l, wall_clear_r)))

        # 3. Physics-based curvature + steering-rate + clearance + backward-braking speed profile
        v_gb = tr["vx"]
        # [Corridor-RPP 변경 3] 회피 구간 vs 복귀 구간(is_return) 속도 프로파일 분리 + 근접 교차 시케인(has_tight_alt) 감속:
        # - 마지막 장애물 통과 후(is_return)에는 ay_profile=5.4, v_steer 완화 및 v_tight/v_obs_near 해제로 빠른 레이스라인 복귀 가속
        # - 근접 반대편 시케인(gap < 1.6m, has_tight_alt) 구간은 1.55 m/s 상한으로 안정적 S자 전환 보장
        last_obs_end = max(
            (s_grid[0] + 0.15 + o.s_diff + o.half_s + 0.75) for o in obstacles
        )
        is_return = s_grid > last_obs_end

        ay_profile = np.where(is_return, 5.4, self.ay_max)
        v_curv = np.sqrt(ay_profile / (np.abs(kappa) + 1e-3))

        # Lateral steering-rate limit: strict while approaching/passing obstacles, relaxed on return
        has_tight_alt = any(
            (obstacles[j + 1].s_diff - obstacles[j].s_diff < 1.6) and (sides[j + 1] != sides[j])
            for j in range(len(obstacles) - 1)
        )
        dd_ds = np.abs(np.gradient(d, self.grid_ds))
        v_steer = np.where(
            is_return,
            2.40 / (dd_ds + 0.12),
            (1.10 if has_tight_alt else 1.35) / (dd_ds + 0.15),
        )

        # Tight corridor & close-obstacle speed moderation (only before/at obstacles, not on return)
        corridor_w = np.maximum(0.0, ub_eff - lb_eff)
        v_tight_base = np.where(
            corridor_w < 0.20,
            np.clip(1.35 + 4.5 * corridor_w, 1.35, 3.8),
            np.clip(2.0 + 7.5 * corridor_w, 1.8, 4.0),
        )
        v_tight = np.where(
            (~is_return) & (corridor_w < 0.25),
            v_tight_base,
            v_gb,
        )
        v_obs_near = np.where(
            (~is_return) & (local_obs_clear < 0.14),
            np.clip(2.0 + 11.0 * np.maximum(0.0, local_obs_clear), 1.7, 3.8),
            v_gb,
        )
        # Large lateral displacement: prevent return overshoot into narrow opposite walls or corners
        # [Corridor-RPP2 변경 3] 복귀 구간 좁은 벽(|d|>0.20, min_wall_w<0.60) 3.2 m/s 감속 계층 추가 및
        # 근접 교차 시케인(has_tight_alt) 속도 상한 1.55 -> 1.45 m/s로 하향하여 좁은 탈출/시케인 안정성 강화
        min_wall_w = np.minimum(tr["dl"], tr["dr"])
        v_disp = np.where(
            is_return,
            np.where(
                (np.abs(d) > 0.20) & (min_wall_w < 0.60),
                3.2,
                np.where(
                    (np.abs(d) > 0.30) & (min_wall_w < 0.65),
                    4.0,
                    np.where(
                        (np.abs(d) > 0.50) & (np.abs(tr["kappa"]) > 0.45),
                        3.4,
                        np.where(np.abs(d) > 0.65, 5.2, v_gb),
                    ),
                ),
            ),
            np.where(
                (np.abs(d) > 0.50) & (np.abs(tr["kappa"]) > 0.60),
                1.75,
                np.where(
                    (np.abs(d) > 0.50) & (np.abs(tr["kappa"]) > 0.35),
                    2.5,
                    np.where(np.abs(d) > 0.65, 4.2, v_gb),
                ),
            ),
        )

        v = np.minimum(v_gb, v_curv)
        v = np.minimum(v, v_steer)
        v = np.minimum(v, v_tight)
        v = np.minimum(v, v_obs_near)
        v = np.minimum(v, v_disp)
        if has_tight_alt:
            for j in range(len(obstacles) - 1):
                if (obstacles[j + 1].s_diff - obstacles[j].s_diff < 1.6) and (sides[j + 1] != sides[j]):
                    s_c0 = s_grid[0] + 0.15 + obstacles[j].s_diff - 1.2
                    s_c1 = s_grid[0] + 0.15 + obstacles[j + 1].s_diff + obstacles[j + 1].half_s + 0.35
                    c_mask = (s_grid >= s_c0) & (s_grid <= s_c1)
                    v[c_mask] = np.minimum(v[c_mask], 1.45)
        v = np.clip(v, 1.35, v_gb)

        # Backward braking pass: physically accurate deceleration before tight maneuvers!
        for k in range(len(v) - 2, -1, -1):
            v_brake = np.sqrt(v[k + 1] * v[k + 1] + 2.0 * self.a_brake * ds_xy[k])
            if v[k] > v_brake:
                v[k] = v_brake

        # 4. Candidate scoring (lower is better)
        v_mid = 0.5 * (v[:-1] + v[1:])
        time_cost = float(np.sum(ds_xy / np.maximum(v_mid, 0.8)))

        # [Corridor-RPP2 변경 4] 충돌·벽면 여유·통로 폭(pass_w)·횡방향 기울기(max_dd_ds) 비용함수 정밀화:
        # - 충돌 페널티를 -0.015m 기준 2단계로 강화하고, 벽면 초근접(<0.06m, <0.025m) 고강도 마진 페널티 추가
        # - pass_w 계산 시 장애물 중심 1점이 아닌 탈출구간(+0.65m) 최소 벽 폭을 반영하고 <0.44m 협소 함정 강력 차단
        # - 다중 장애물(>=2)에서 아커만 기구학상 불가능한 급횡방향 다이브(max_dd_ds > 2.20)에 페널티 부여
        collision_pen = 0.0
        if min_obs_clearance < -0.015:
            collision_pen += 200.0 + 250.0 * (-min_obs_clearance)
        elif min_obs_clearance < 0.0:
            collision_pen += 80.0 + 2000.0 * (-min_obs_clearance)
        if min_wall_clearance < -0.015:
            collision_pen += 180.0 + 220.0 * (-min_wall_clearance)
        elif min_wall_clearance < 0.0:
            collision_pen += 60.0 + 2000.0 * (-min_wall_clearance)
        if infeasible_amount > 0.0:
            collision_pen += 80.0 * infeasible_amount

        margin_pen = (
            35.0 * max(0.0, 0.08 - min_obs_clearance)
            + 10.0 * max(0.0, 0.16 - min_obs_clearance)
            + 50.0 * max(0.0, 0.10 - min_wall_clearance)
            + 250.0 * max(0.0, 0.06 - min_wall_clearance)
            + 600.0 * max(0.0, 0.025 - min_wall_clearance)
        )
        # [Corridor-RPP 변경 4] 기하학적 통로 폭(pass_w) 선호 및 근접 교차 시케인(+14.0) 페널티:
        # 장애물 가장자리~벽면 사이 탈출구간(+0.65m) 포함 최소 통과 폭(pass_w)을 평가해 협소 탈출 함정 회피
        for obs, side in zip(obstacles, sides):
            obs_s = s_grid[0] + 0.15 + obs.s_diff
            span_mask = (s_grid >= obs_s - obs.half_s) & (s_grid <= obs_s + obs.half_s + 0.65)
            if not np.any(span_mask):
                idx_o = int(np.argmin(np.abs(s_grid - obs_s)))
                span_dl = float(tr["dl"][idx_o])
                span_dr = float(tr["dr"][idx_o])
            else:
                span_dl = float(np.min(tr["dl"][span_mask]))
                span_dr = float(np.min(tr["dr"][span_mask]))
            if side == "L":
                pass_w = span_dl - (obs.d_center + obs.half_d)
            else:
                pass_w = span_dr + (obs.d_center - obs.half_d)
            margin_pen += 20.0 * max(0.0, 0.75 - pass_w)
            if pass_w < 0.44:
                collision_pen += 120.0 + 2000.0 * (0.44 - pass_w)

        curv_pen = 0.18 * float(np.max(np.abs(kappa))) + 0.05 * float(np.mean(np.abs(d)))
        if has_tight_alt:
            curv_pen += 14.0
        # Kinematic Ackermann lateral-slope feasibility: reject extreme impossible multi-obstacle
        # dives (e.g. LRR max_dd ~ 2.9) without penalizing normal single-obstacle approach ramps.
        max_dd_ds = float(np.max(dd_ds))
        if len(obstacles) >= 2 and max_dd_ds > 2.20:
            collision_pen += 120.0 * (max_dd_ds - 2.20)

        # [Corridor-RPP2 변경 5] 히스테리시스 최근접 매칭 및 락 거리(1.85m / 0.65s) 강화 + 자차 위치 예외 처리:
        # - prev_sides에서 첫 일치가 아닌 가장 가까운 prev_s(best_ds)를 매칭하여 다중 장애물 오매칭 방지
        # - 초근접(<0.75m) 반전은 +450.0으로 강하게 차단하되, 자차가 이미 해당 side에 0.45m 이상 자리잡고
        #   전방 여유(>=2.0m)가 있으면 히스테리시스 때문에 장애물 앞을 억지로 가로지르지 않도록 예외 허용
        hyst_pen = 0.0
        s_lock = max(1.85, 0.65 * max(float(cur_vs), 1.5))
        if prev_sides:
            for obs, side in zip(obstacles, sides):
                best_prev_side = None
                best_ds = 0.75
                for prev_s, prev_side in prev_sides:
                    ds = abs((obs.s_center - prev_s + 0.5 * max_s) % max_s - 0.5 * max_s)
                    if ds < best_ds:
                        best_ds = ds
                        best_prev_side = prev_side
                if best_prev_side is not None and side != best_prev_side:
                    # Never force ego to cross in front of an obstacle just for hysteresis
                    # when ego is already clearly positioned on `side` (>=0.45m away) with room ahead.
                    already_on_side = (
                        (side == "R" and (obs.d_center - cur_d) >= 0.45)
                        or (side == "L" and (cur_d - obs.d_center) >= 0.45)
                    )
                    if not (already_on_side and obs.s_diff >= 2.0):
                        if obs.s_diff < 0.75:
                            hyst_pen += 450.0
                        elif obs.s_diff < s_lock:
                            hyst_pen += 150.0
                        elif obs.s_diff < s_lock + 1.2:
                            hyst_pen += 25.0
                        elif obs.s_diff < s_lock + 2.8:
                            hyst_pen += 3.0
                        else:
                            hyst_pen += 0.5

        # Kinematic feasibility at immediate start (first 0.50m from ego): prevent sideways
        # teleportation when switching sides or reacting to a newly-unoccluded single obstacle,
        # without ever forcing the planner to abandon an already-committed 2-obstacle chicane!
        init_dd_ds = float(np.max(dd_ds[:min(2, len(dd_ds))]))
        if hyst_pen > 0.0 and init_dd_ds > 1.05:
            collision_pen += 120.0 * (init_dd_ds - 1.05)
        # [Corridor-RPP2 변경 6] 근접 장애물 전면 교차 방지 가드를 항상 평가하도록 승격 및 cur_d 기준 다단계 페널티 적용:
        # - 기존 else 블록에서 분리해 hyst_pen 유무와 무관하게 검사하고, 실제 자차 위치(cur_d)와 거리별 차등 페널티(450/350/120) 부여
        for idx_a, o_a in enumerate(obstacles):
            if o_a.s_diff > -0.15:
                if o_a.s_diff < 1.85 and (idx_a == 0 or obstacles[idx_a - 1].s_diff <= 0.15):
                    already_committed = False
                    if prev_sides:
                        best_p_side = None
                        best_p_ds = 0.75
                        for prev_s, prev_side in prev_sides:
                            ds = abs((o_a.s_center - prev_s + 0.5 * max_s) % max_s - 0.5 * max_s)
                            if ds < best_p_ds:
                                best_p_ds = ds
                                best_p_side = prev_side
                        if best_p_side == sides[idx_a]:
                            already_committed = True
                    if (
                        (cur_d > o_a.d_center + 0.35 and sides[idx_a] == "R")
                        or (cur_d < o_a.d_center - 0.35 and sides[idx_a] == "L")
                    ) and o_a.s_diff < 0.85:
                        collision_pen += 450.0
                    elif not already_committed and (
                        (cur_d > o_a.d_center + 0.25 and sides[idx_a] == "R")
                        or (cur_d < o_a.d_center - 0.25 and sides[idx_a] == "L")
                    ):
                        collision_pen += 450.0 if o_a.s_diff < 1.1 else (350.0 if o_a.s_diff < 1.65 else 120.0)
                if o_a.s_diff > 0.15:
                    break

        total_cost = time_cost + collision_pen + margin_pen + curv_pen + hyst_pen

        return CandidateResult(
            sides=sides,
            s_unwrapped=s_grid,
            d=d,
            x=x,
            y=y,
            psi=psi,
            kappa=kappa,
            v=v,
            min_obs_clearance=min_obs_clearance,
            min_wall_clearance=min_wall_clearance,
            infeasible_amount=infeasible_amount,
            cost=total_cost,
        )

    def plan(
        self,
        track: TrackData,
        cur_s: float,
        cur_d: float,
        obstacles: List[ObsInfo],
        prev_sides: Optional[List[Tuple[float, str]]] = None,
        cur_vs: float = 2.5,
    ) -> Optional[CandidateResult]:
        """다중 호모토피(전방 최대 3개 장애물, 2^M <= 8 조합) 회랑 QP 최적화 메인 진입점:
        각 조합별로 접근 램프·장애물 하드/소프트 제약·외측 커브 PP 보정·협소 회랑 완화를 적용해 최저 비용 궤적 반환."""
        if len(obstacles) == 0:
            return None

        # Consider up to 3 nearest obstacles ahead
        obs_list = obstacles[:3]
        max_obs_s = max(o.s_diff for o in obs_list)
        horizon = float(np.clip(max_obs_s + 4.8, 9.5, 13.5))

        s_start = cur_s - 0.15
        n_pts = int(round(horizon / self.grid_ds)) + 1
        s_grid = s_start + np.arange(n_pts, dtype=np.float64) * self.grid_ds
        s_mod = s_grid % track.max_s

        tr = sample_track(track, s_mod)
        lb_track, ub_track, lb_hard, ub_hard = self._compute_track_bounds(tr)

        best_result: Optional[CandidateResult] = None

        # Evaluate all 2^M homotopy combinations (M <= 3 -> at most 8)
        for sides in itertools.product(("L", "R"), repeat=len(obs_list)):
            lb = lb_track.copy()
            ub = ub_track.copy()
            d_ref = np.zeros(n_pts, dtype=np.float64)
            w_ref = np.full(n_pts, 0.35, dtype=np.float64)
            # Pull cleanly back to raceline ONLY after clearing the last obstacle (not mid-chicane!)
            last_obs_s_end = max((cur_s + o.s_diff + o.half_s + 0.75) for o in obs_list)
            w_ref[s_grid > last_obs_s_end] = 0.55
            tail_n = min(10, n_pts // 4)
            w_ref[-tail_n:] = 1.2

            infeasible_amount = 0.0
            skip_candidate = False
            prev_s_hard_hi = None
            prev_req_bound = None
            prev_side_o = None
            # [Corridor-RPP2 변경 7] 초근접 교차 시케인(gap < 0.85m / < 1.35m) 종방향·횡방향 패딩 적응 축소 및
            # 첫 장애물 대각선 진입 램프(lat_need > 0.35m 시 s_pad_pre 상한 제한) 추가로 협소 시케인·급전환 안정화
            cand_tight_alt = any(
                (obs_list[j + 1].s_diff - obs_list[j].s_diff < 1.6) and (sides[j + 1] != sides[j])
                for j in range(len(obs_list) - 1)
            )

            for idx_o, (obs, side) in enumerate(zip(obs_list, sides)):
                # Unwrap obstacle s relative to cur_s
                obs_s_unw = cur_s + obs.s_diff
                # Keep post-obstacle plateau long enough for Pure Pursuit L1 lookahead (~0.85m),
                # unless another obstacle sits closely behind it (chicane gap < 3.6m).
                s_pad_pre = self.obs_s_pad_pre
                s_pad_post = self.obs_s_pad_post
                hard_pre = 0.26
                hard_post = 0.08
                if idx_o + 1 < len(obs_list):
                    gap_next = obs_list[idx_o + 1].s_diff - obs.s_diff
                    if gap_next < 3.6:
                        s_pad_post = min(s_pad_post, max(0.20, 0.20 * gap_next))
                    if gap_next < 1.8 and sides[idx_o + 1] == side:
                        s_pad_post = min(s_pad_post, 0.15)
                    if gap_next < 0.85 and sides[idx_o + 1] != side:
                        free_s_next = max(0.0, gap_next - obs.half_s - obs_list[idx_o + 1].half_s)
                        s_pad_post = min(s_pad_post, 0.14, 0.20 * free_s_next)
                        hard_post = 0.0
                    elif gap_next < 1.35 and sides[idx_o + 1] != side:
                        s_pad_post = min(s_pad_post, 0.08)
                        hard_post = min(hard_post, 0.04)
                if idx_o > 0:
                    gap_prev = obs.s_diff - obs_list[idx_o - 1].s_diff
                    if gap_prev < 3.6:
                        s_pad_pre = min(s_pad_pre, max(0.20, 0.22 * gap_prev))
                    if gap_prev < 1.6:
                        hard_pre = 0.14
                    if gap_prev < 0.85 and sides[idx_o - 1] != side:
                        free_s_prev = max(0.0, gap_prev - obs.half_s - obs_list[idx_o - 1].half_s)
                        s_pad_pre = min(s_pad_pre, 0.20 * free_s_prev)
                        hard_pre = 0.0
                if idx_o == 0 and obs.s_diff > 0.45:
                    # Never snap s_lo right onto ego's nose when ego is still far on the opposite
                    # lateral side (e.g. just exited a prior opposite-side obstacle); give a smooth
                    # diagonal ramp so Pure Pursuit never dives perpendicularly into a narrow wall.
                    req_est = (obs.d_center + obs.half_d + self.obs_d_pad) if side == "L" else (obs.d_center - obs.half_d - self.obs_d_pad)
                    lat_need = (req_est - cur_d) if side == "L" else (cur_d - req_est)
                    if lat_need > 0.35:
                        max_pre = max(0.25, obs.s_diff - obs.half_s - min(0.85, 0.80 * lat_need))
                        s_pad_pre = min(s_pad_pre, max_pre)
                s_hard_lo = obs_s_unw - obs.half_s - hard_pre
                s_hard_hi = obs_s_unw + obs.half_s + hard_post
                s_lo = obs_s_unw - obs.half_s - s_pad_pre
                s_hi = obs_s_unw + obs.half_s + s_pad_post
                # Gentle approach ramp in the 2.2m before the first obstacle: prevents QP
                # counter-bulge to the wrong side without over-pushing wide before tight chicanes!
                app_mask = (s_grid >= s_lo - 2.2) & (s_grid < s_lo)
                if idx_o == 0 and np.any(app_mask):
                    alpha = np.clip((s_grid[app_mask] - (s_lo - 2.2)) / 2.2, 0.0, 1.0)
                    if side == "L":
                        tgt_d = 0.45 * min(obs.d_center + obs.half_d + self.obs_d_pad, float(np.median(ub[app_mask])))
                        d_ref[app_mask] = (1.0 - alpha) * max(float(cur_d), 0.0) + alpha * max(tgt_d, 0.0)
                        lb[app_mask] = np.maximum(lb[app_mask], min(float(cur_d), 0.0))
                    else:
                        tgt_d = 0.45 * max(obs.d_center - obs.half_d - self.obs_d_pad, float(np.median(lb[app_mask])))
                        d_ref[app_mask] = (1.0 - alpha) * min(float(cur_d), 0.0) + alpha * min(tgt_d, 0.0)
                        ub[app_mask] = np.minimum(ub[app_mask], max(float(cur_d), 0.0))
                    w_ref[app_mask] = 0.12
                else:
                    w_ref[app_mask] = np.minimum(w_ref[app_mask], 0.02)

                hard_mask = (s_grid >= s_hard_lo) & (s_grid <= s_hard_hi)
                soft_mask = (s_grid >= s_lo) & (s_grid <= s_hi) & (~hard_mask)
                if not np.any(hard_mask) and not np.any(soft_mask):
                    continue

                # [Corridor-RPP2 변경 8] 초근접 반대편 시케인(has_close_opp / has_med_opp) 적응형 패딩(eff_d_pad) 및
                # 피크 곡률(k_peak) 기반 외측 커브 보정 + 벽면 여유 클램핑(req_lb_hard / soft_req) 정밀화:
                # - 0.85m/1.35m 이내 반대편 시케인에서는 eff_d_pad를 0.21/0.24m로 줄이고 comfort_bias=0으로 S자 통로 확보
                # - 탈출 구간(s > s_hard_hi)에서는 outer_cut_pad를 해제하고 ub/lb_track에 맞춰 탈출벽 압박 차단
                has_close_opp = (
                    (idx_o + 1 < len(obs_list) and (obs_list[idx_o + 1].s_diff - obs.s_diff) < 0.85 and sides[idx_o + 1] != side)
                    or (idx_o > 0 and (obs.s_diff - obs_list[idx_o - 1].s_diff) < 0.85 and sides[idx_o - 1] != side)
                )
                has_med_opp = (
                    (idx_o + 1 < len(obs_list) and (obs_list[idx_o + 1].s_diff - obs.s_diff) < 1.35 and sides[idx_o + 1] != side)
                    or (idx_o > 0 and (obs.s_diff - obs_list[idx_o - 1].s_diff) < 1.35 and sides[idx_o - 1] != side)
                )
                comfort_bias = 0.0 if (has_close_opp or cand_tight_alt) else 0.14
                eff_d_pad = 0.21 if has_close_opp else (0.24 if has_med_opp else self.obs_d_pad)
                if side == "L":
                    # Symmetric Pure Pursuit corner-cutting buffer: when passing on the OUTSIDE
                    # of a right turn (kappa < -0.30), PP chord cuts right toward the obstacle!
                    # Cap element-wise by available wall room so it never triggers a wall violation.
                    k_mask = hard_mask if np.any(hard_mask) else soft_mask
                    k_peak = float(np.min(tr["kappa"][k_mask])) if np.any(k_mask) else 0.0
                    outer_cut_pad = 0.0 if has_close_opp else min(0.20, 0.25 * max(0.0, -k_peak - 0.30))
                    req_base = obs.d_center + obs.half_d + eff_d_pad
                    req_lb = req_base + outer_cut_pad
                    if np.any(hard_mask):
                        req_lb_hard = np.maximum(req_base, np.minimum(req_lb, ub[hard_mask] - 0.05))
                        lb[hard_mask] = np.maximum(lb[hard_mask], req_lb_hard)
                        comfort = np.minimum(req_lb_hard + comfort_bias, 0.5 * (lb[hard_mask] + ub[hard_mask]))
                        d_ref[hard_mask] = np.maximum(d_ref[hard_mask], comfort)
                        w_ref[hard_mask] = 1.20
                    if np.any(soft_mask):
                        # [Corridor-RPP 변경 6] 탈출벽 클램핑(soft_cap) 및 동측 연속 장애물 브릿지(bridge):
                        # 탈출 구간(s > s_hard_hi)은 outer_cut_pad 해제 + ub_track 준수로 좁아지는 탈출벽 접촉 방지
                        soft_req = np.where(s_grid[soft_mask] > s_hard_hi, req_base, req_lb)
                        soft_cap = np.where(s_grid[soft_mask] > s_hard_hi, ub[soft_mask], ub_hard[soft_mask] - 0.08)
                        req_lb_soft = np.minimum(soft_req, soft_cap)
                        lb[soft_mask] = np.maximum(lb[soft_mask], req_lb_soft)
                        d_ref[soft_mask] = np.maximum(d_ref[soft_mask], req_lb_soft)
                        w_ref[soft_mask] = 0.75
                    if prev_side_o == "L" and prev_s_hard_hi is not None and (s_hard_lo - prev_s_hard_hi) < 1.8:
                        bridge = (s_grid > prev_s_hard_hi) & (s_grid < s_hard_lo)
                        if np.any(bridge):
                            b_req = np.minimum(min(prev_req_bound, req_lb), ub_hard[bridge] - 0.03)
                            lb[bridge] = np.maximum(lb[bridge], b_req)
                            d_ref[bridge] = np.maximum(d_ref[bridge], b_req)
                            w_ref[bridge] = np.maximum(w_ref[bridge], 0.50)
                    prev_s_hard_hi, prev_req_bound, prev_side_o = s_hard_hi, req_lb, "L"
                else:
                    k_mask = hard_mask if np.any(hard_mask) else soft_mask
                    k_peak = float(np.max(tr["kappa"][k_mask])) if np.any(k_mask) else 0.0
                    outer_cut_pad = 0.0 if has_close_opp else min(0.20, 0.25 * max(0.0, k_peak - 0.30))
                    req_base = obs.d_center - obs.half_d - eff_d_pad
                    req_ub = req_base - outer_cut_pad
                    if np.any(hard_mask):
                        req_ub_hard = np.minimum(req_base, np.maximum(req_ub, lb[hard_mask] + 0.05))
                        ub[hard_mask] = np.minimum(ub[hard_mask], req_ub_hard)
                        comfort = np.maximum(req_ub_hard - comfort_bias, 0.5 * (lb[hard_mask] + ub[hard_mask]))
                        d_ref[hard_mask] = np.minimum(d_ref[hard_mask], comfort)
                        w_ref[hard_mask] = 1.20
                    if np.any(soft_mask):
                        soft_req = np.where(s_grid[soft_mask] > s_hard_hi, req_base, req_ub)
                        soft_cap = np.where(s_grid[soft_mask] > s_hard_hi, lb[soft_mask], lb_hard[soft_mask] + 0.08)
                        req_ub_soft = np.maximum(soft_req, soft_cap)
                        ub[soft_mask] = np.minimum(ub[soft_mask], req_ub_soft)
                        d_ref[soft_mask] = np.minimum(d_ref[soft_mask], req_ub_soft)
                        w_ref[soft_mask] = 0.75
                    if prev_side_o == "R" and prev_s_hard_hi is not None and (s_hard_lo - prev_s_hard_hi) < 1.8:
                        bridge = (s_grid > prev_s_hard_hi) & (s_grid < s_hard_lo)
                        if np.any(bridge):
                            b_req = np.maximum(max(prev_req_bound, req_ub), lb_hard[bridge] + 0.03)
                            ub[bridge] = np.minimum(ub[bridge], b_req)
                            d_ref[bridge] = np.minimum(d_ref[bridge], b_req)
                            w_ref[bridge] = np.maximum(w_ref[bridge], 0.50)
                    prev_s_hard_hi, prev_req_bound, prev_side_o = s_hard_hi, req_ub, "R"

            # [Corridor-RPP 변경 7] 2단계 코리도어 완화(Step 1: 벽면 소프트 마진 우선 완화 -> Step 2: 장애물 패딩 완화):
            # 협소 구간에서 장애물 안전 여유를 바로 줄이지 않고, 먼저 벽면 소프트 마진만 하드 마진까지 완화해 안전성 극대화
            inv = lb > ub
            if np.any(inv):
                # Step 1: relax only wall-side soft margins (still at track bound) to hard wall margins
                lb_step1 = np.where(inv & (lb <= lb_track + 1e-6), lb_hard, lb)
                ub_step1 = np.where(inv & (ub >= ub_track - 1e-6), ub_hard, ub)
                inv_still = lb_step1 > ub_step1
                if np.any(inv_still):
                    # Step 2: still squeezed even at hard walls -> relax obstacle pad to obs_d_pad_hard
                    lb_rel = np.maximum(lb_hard, lb_step1 - (self.obs_d_pad - self.obs_d_pad_hard))
                    ub_rel = np.minimum(ub_hard, ub_step1 + (self.obs_d_pad - self.obs_d_pad_hard))
                    lb_use = np.where(inv_still, np.maximum(lb_rel, lb_hard), lb_step1)
                    ub_use = np.where(inv_still, np.minimum(ub_rel, ub_hard), ub_step1)
                else:
                    lb_use = lb_step1
                    ub_use = ub_step1
                inv2 = lb_use > ub_use
                if np.any(inv2):
                    infeasible_amount = float(np.max(lb_use[inv2] - ub_use[inv2]))
                    if infeasible_amount > 0.18 and best_result is not None and best_result.infeasible_amount == 0.0:
                        skip_candidate = True
                    mid = 0.5 * (lb_use[inv2] + ub_use[inv2])
                    lb_use[inv2] = mid
                    ub_use[inv2] = mid
                else:
                    infeasible_amount = 0.0
                lb = lb_use
                ub = ub_use

            if skip_candidate:
                continue

            d_opt = self._solve_corridor_qp(cur_d, lb, ub, d_ref, w_ref)
            cand = self._evaluate_candidate(
                sides=sides,
                s_grid=s_grid,
                d=d_opt,
                tr=tr,
                lb_hard=lb_hard,
                ub_hard=ub_hard,
                lb_eff=lb,
                ub_eff=ub,
                obstacles=obs_list,
                infeasible_amount=infeasible_amount,
                prev_sides=prev_sides,
                max_s=track.max_s,
                cur_vs=cur_vs,
                cur_d=cur_d,
            )
            if best_result is None or cand.cost < best_result.cost:
                best_result = cand

        return best_result
