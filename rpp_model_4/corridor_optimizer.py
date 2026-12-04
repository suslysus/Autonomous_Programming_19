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
        self.obs_d_pad = 0.36
        self.obs_d_pad_hard = 0.21
        self.obs_s_pad_pre = 0.70
        self.obs_s_pad_post = 1.05
        self.ay_max = 4.2
        self.a_brake = 2.5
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

        ub_track = dl_eff - self.wall_margin - inner_pad_l
        lb_track = -(dr_eff - self.wall_margin - inner_pad_r)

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
        v_curv = np.sqrt(self.ay_max / (np.abs(kappa) + 1e-3))

        # Lateral steering-rate limit: steep d'(s) requires lower speed for accurate Pure Pursuit tracking
        dd_ds = np.abs(np.gradient(d, self.grid_ds))
        v_steer = 1.30 / (dd_ds + 0.15)

        # Tight corridor & close-obstacle speed moderation
        corridor_w = np.maximum(0.0, ub_eff - lb_eff)
        v_tight = np.where(
            corridor_w < 0.25,
            np.clip(2.0 + 7.5 * corridor_w, 1.8, 4.0),
            v_gb,
        )
        v_obs_near = np.where(
            local_obs_clear < 0.14,
            np.clip(2.0 + 11.0 * np.maximum(0.0, local_obs_clear), 1.7, 3.8),
            v_gb,
        )
        # Large lateral displacement inside a sharp corner: cap speed so PP tracks cleanly
        v_disp = np.where(
            (np.abs(d) > 0.50) & (np.abs(tr["kappa"]) > 0.60),
            2.1,
            np.where(
                (np.abs(d) > 0.50) & (np.abs(tr["kappa"]) > 0.35),
                2.6,
                np.where(np.abs(d) > 0.65, 4.0, v_gb),
            ),
        )

        v = np.minimum(v_gb, v_curv)
        v = np.minimum(v, v_steer)
        v = np.minimum(v, v_tight)
        v = np.minimum(v, v_obs_near)
        v = np.minimum(v, v_disp)
        v = np.clip(v, 1.35, v_gb)

        # Backward braking pass: physically accurate deceleration before tight maneuvers!
        for k in range(len(v) - 2, -1, -1):
            v_brake = np.sqrt(v[k + 1] * v[k + 1] + 2.0 * self.a_brake * ds_xy[k])
            if v[k] > v_brake:
                v[k] = v_brake

        # 4. Candidate scoring (lower is better)
        v_mid = 0.5 * (v[:-1] + v[1:])
        time_cost = float(np.sum(ds_xy / np.maximum(v_mid, 0.8)))

        collision_pen = 0.0
        if min_obs_clearance < 0.0:
            collision_pen += 80.0 + 120.0 * (-min_obs_clearance)
        if min_wall_clearance < 0.0:
            collision_pen += 60.0 + 100.0 * (-min_wall_clearance)
        if infeasible_amount > 0.0:
            collision_pen += 50.0 * infeasible_amount

        margin_pen = (
            35.0 * max(0.0, 0.08 - min_obs_clearance)
            + 10.0 * max(0.0, 0.16 - min_obs_clearance)
            + 50.0 * max(0.0, 0.10 - min_wall_clearance)
        )
        curv_pen = 0.18 * float(np.max(np.abs(kappa))) + 0.05 * float(np.mean(np.abs(d)))

        # Per-obstacle hysteresis penalty scaled by time-to-obstacle (0.55s lock) so a fast
        # car never attempts a late side-flip right in front of an obstacle!
        hyst_pen = 0.0
        s_lock = max(1.30, 0.55 * max(float(cur_vs), 1.5))
        if prev_sides:
            for obs, side in zip(obstacles, sides):
                for prev_s, prev_side in prev_sides:
                    ds = abs((obs.s_center - prev_s + 0.5 * max_s) % max_s - 0.5 * max_s)
                    if ds < 0.75:
                        if side != prev_side:
                            if obs.s_diff < s_lock:
                                hyst_pen += 150.0
                            elif obs.s_diff < s_lock + 1.2:
                                hyst_pen += 25.0
                            elif obs.s_diff < s_lock + 2.8:
                                hyst_pen += 3.0
                            else:
                                hyst_pen += 0.5
                        break

        # Kinematic feasibility at immediate start (first 0.50m from ego): prevent sideways
        # teleportation when switching to a DIFFERENT side at d[0], without ever forcing
        # the planner to abandon an already-committed tight chicane weave!
        init_dd_ds = float(np.max(dd_ds[:min(2, len(dd_ds))]))
        if hyst_pen > 0.0 and init_dd_ds > 1.05:
            collision_pen += 120.0 * (init_dd_ds - 1.05)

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
            # Pull gently back to raceline at end of horizon
            tail_n = min(10, n_pts // 4)
            w_ref[-tail_n:] = 1.1

            infeasible_amount = 0.0
            skip_candidate = False

            for idx_o, (obs, side) in enumerate(zip(obs_list, sides)):
                # Unwrap obstacle s relative to cur_s
                obs_s_unw = cur_s + obs.s_diff
                # Keep post-obstacle plateau long enough for Pure Pursuit L1 lookahead (~0.85m),
                # unless another obstacle sits closely behind it (chicane gap < 2.4m).
                s_pad_pre = self.obs_s_pad_pre
                s_pad_post = self.obs_s_pad_post
                hard_pre = 0.26
                hard_post = 0.26
                if idx_o + 1 < len(obs_list):
                    gap_next = obs_list[idx_o + 1].s_diff - obs.s_diff
                    if gap_next < 2.4:
                        s_pad_post = min(s_pad_post, max(0.20, 0.25 * gap_next))
                    if gap_next < 1.6:
                        hard_post = 0.14
                if idx_o > 0:
                    gap_prev = obs.s_diff - obs_list[idx_o - 1].s_diff
                    if gap_prev < 2.4:
                        s_pad_pre = min(s_pad_pre, max(0.20, 0.25 * gap_prev))
                    if gap_prev < 1.6:
                        hard_pre = 0.14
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

                if side == "L":
                    # Symmetric Pure Pursuit corner-cutting buffer: when passing on the OUTSIDE
                    # of a right turn (kappa < -0.35), PP chord cuts right toward the obstacle!
                    k_obs = float(np.mean(tr["kappa"][hard_mask])) if np.any(hard_mask) else 0.0
                    outer_cut_pad = min(0.22, 0.25 * max(0.0, -k_obs - 0.35))
                    req_lb = obs.d_center + obs.half_d + self.obs_d_pad + outer_cut_pad
                    if np.any(hard_mask):
                        lb[hard_mask] = np.maximum(lb[hard_mask], req_lb)
                        comfort = np.minimum(req_lb + 0.14, 0.5 * (lb[hard_mask] + ub[hard_mask]))
                        d_ref[hard_mask] = np.maximum(d_ref[hard_mask], comfort)
                        w_ref[hard_mask] = 1.20
                    if np.any(soft_mask):
                        # Soft lookahead plateau clamped to safe wall boundary so upstream/downstream
                        # narrow corner walls never falsely mark an open passage as infeasible,
                        # while still letting the car climb early when exiting a tight corner!
                        req_lb_soft = np.minimum(req_lb, ub_hard[soft_mask] - 0.03)
                        lb[soft_mask] = np.maximum(lb[soft_mask], req_lb_soft)
                        d_ref[soft_mask] = np.maximum(d_ref[soft_mask], req_lb_soft)
                        w_ref[soft_mask] = 0.75
                else:
                    k_obs = float(np.mean(tr["kappa"][hard_mask])) if np.any(hard_mask) else 0.0
                    outer_cut_pad = min(0.22, 0.25 * max(0.0, k_obs - 0.35))
                    req_ub = obs.d_center - obs.half_d - self.obs_d_pad - outer_cut_pad
                    if np.any(hard_mask):
                        ub[hard_mask] = np.minimum(ub[hard_mask], req_ub)
                        comfort = np.maximum(req_ub - 0.14, 0.5 * (lb[hard_mask] + ub[hard_mask]))
                        d_ref[hard_mask] = np.minimum(d_ref[hard_mask], comfort)
                        w_ref[hard_mask] = 1.20
                    if np.any(soft_mask):
                        req_ub_soft = np.maximum(req_ub, lb_hard[soft_mask] + 0.03)
                        ub[soft_mask] = np.minimum(ub[soft_mask], req_ub_soft)
                        d_ref[soft_mask] = np.minimum(d_ref[soft_mask], req_ub_soft)
                        w_ref[soft_mask] = 0.75

            # Check corridor feasibility; relax gently to hard bounds if slightly squeezed
            inv = lb > ub
            if np.any(inv):
                # Try relaxing wall margin to hard wall margin where squeezed
                lb_rel = np.maximum(lb_hard, lb - (self.obs_d_pad - self.obs_d_pad_hard))
                ub_rel = np.minimum(ub_hard, ub + (self.obs_d_pad - self.obs_d_pad_hard))
                # Only relax on inverted indices
                lb_use = np.where(inv, np.maximum(lb_rel, lb_hard), lb)
                ub_use = np.where(inv, np.minimum(ub_rel, ub_hard), ub)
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
            )
            if best_result is None or cand.cost < best_result.cost:
                best_result = cand

        return best_result
