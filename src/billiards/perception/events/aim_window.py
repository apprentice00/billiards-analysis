"""Pre-shot bent-over aiming posture gate and stable aiming window selector."""

from __future__ import annotations

from typing import Any, Optional

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, PoseResult, ScaleResult
from billiards.perception.base import BasePerceptor


def _mean_y(pose: PoseResult, names: tuple[str, ...], min_score: float) -> Optional[float]:
    ys = []
    for name in names:
        kp = pose.get(name, min_score)
        if kp is not None:
            ys.append(kp.y)
    if not ys:
        return None
    return float(sum(ys) / len(ys))


def evaluate_bent_over_posture(
    pose: Optional[PoseResult],
    scale: Optional[ScaleResult],
    min_score: float = 0.20,
    max_torso_leg_ratio: float = 0.48,
    max_torso_thigh_ratio: float = 0.90,
    max_torso_scale_ratio: float = 1.35,
) -> dict[str, Any]:
    """
    Determine whether the player is in a rear-view bent-over billiards aiming posture.
    Uses anatomical vertical foreshortening: when standing upright, shoulder-to-hip vertical
    span is large (~0.55-0.78 of hip-to-ankle); when bent over aiming, it shrinks sharply.
    """
    if pose is None:
        return {"is_aiming": False, "ratio": None, "ratio_type": "no_pose", "reason": "未检测到人体姿态"}

    shoulder_y = _mean_y(pose, ("left_shoulder", "right_shoulder"), min_score)
    hip_y = _mean_y(pose, ("left_hip", "right_hip", "hip"), min_score)
    if shoulder_y is None or hip_y is None:
        # Insufficient upper-body keypoints to reject; fail-open so downstream can handle visibility.
        return {"is_aiming": True, "ratio": None, "ratio_type": "missing_torso", "reason": "肩/胯关键点不足，跳过俯身门控"}

    torso_dy = max(0.0, hip_y - shoulder_y)

    # 1. Preferred invariant: torso vertical span / leg vertical span (hip -> ankle)
    ankle_y = _mean_y(pose, ("left_ankle", "right_ankle"), min_score)
    if ankle_y is not None and (ankle_y - hip_y) > 20.0:
        ratio = torso_dy / (ankle_y - hip_y)
        is_aim = ratio <= max_torso_leg_ratio
        return {
            "is_aiming": is_aim,
            "ratio": round(float(ratio), 4),
            "ratio_type": "torso_to_leg",
            "threshold": max_torso_leg_ratio,
            "reason": "" if is_aim else f"处于站立/起身姿态（躯干腿长比 {ratio:.2f} > {max_torso_leg_ratio:.2f}）",
        }

    # 2. Fallback: torso vertical span / thigh vertical span (hip -> knee)
    knee_y = _mean_y(pose, ("left_knee", "right_knee"), min_score)
    if knee_y is not None and (knee_y - hip_y) > 15.0:
        ratio = torso_dy / (knee_y - hip_y)
        is_aim = ratio <= max_torso_thigh_ratio
        return {
            "is_aiming": is_aim,
            "ratio": round(float(ratio), 4),
            "ratio_type": "torso_to_thigh",
            "threshold": max_torso_thigh_ratio,
            "reason": "" if is_aim else f"处于站立/起身姿态（躯干大腿比 {ratio:.2f} > {max_torso_thigh_ratio:.2f}）",
        }

    # 3. Fallback: torso vertical span / body scale
    if scale is not None and scale.pixels > 10.0:
        ratio = torso_dy / scale.pixels
        is_aim = ratio <= max_torso_scale_ratio
        return {
            "is_aiming": is_aim,
            "ratio": round(float(ratio), 4),
            "ratio_type": "torso_to_scale",
            "threshold": max_torso_scale_ratio,
            "reason": "" if is_aim else f"处于站立/起身姿态（躯干体宽比 {ratio:.2f} > {max_torso_scale_ratio:.2f}）",
        }

    return {"is_aiming": True, "ratio": None, "ratio_type": "unverified", "reason": ""}


def _bridge_short_gaps(flags: list[bool], max_gap: int = 1) -> list[bool]:
    """Bridge isolated short False gaps (e.g. 1-frame pose jitter) inside an aiming run."""
    n = len(flags)
    if n < 3 or max_gap <= 0:
        return list(flags)
    out = list(flags)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            gap_len = j - i
            if i > 0 and j < n and gap_len <= max_gap:
                for k in range(i, j):
                    out[k] = True
            i = j
        else:
            i += 1
    return out


def _find_true_runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Return inclusive (start, end) index pairs for contiguous True segments."""
    runs: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, val in enumerate(flags):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))
    return runs


def _detect_stroke_onset(
    ctx: AnalysisContext,
    seg_start: int,
    seg_end: int,
    fps: float,
    min_score: float = 0.15,
    min_post_drop_ratio: float = 0.22,
    min_surge_ratio: float = 0.30,
) -> Optional[int]:
    """
    Detect the stroke delivery / follow-through onset frame inside a bent-over aiming segment.
    In rear view, when a player finishes aiming and drives the cue forward into follow-through
    (and holds the stance), the cue-side wrist drops sharply downward (y increases) and stays
    lower than the pre-shot aiming baseline, unlike practice strokes which oscillate back up.
    Returns the sampled frame index of stroke onset, or None if not detected.
    """
    seg_len = seg_end - seg_start + 1
    if seg_len < 6:
        return None

    # Resolve cue-hand side within this aiming segment (prefer segment votes over full video)
    votes = {"right": 0, "left": 0}
    for i in range(seg_start, seg_end + 1):
        p = ctx.perceptions[i].pose
        if p is not None and p.handedness in votes:
            votes[p.handedness] += 1
    if votes["left"] > votes["right"]:
        side = "left"
    elif votes["right"] > votes["left"]:
        side = "right"
    else:
        side = ctx.handedness if ctx.handedness in ("right", "left") else "right"

    wrist_name = f"{side}_wrist"
    wys: list[Optional[float]] = []
    scales: list[float] = []
    for i in range(seg_start, seg_end + 1):
        fp = ctx.perceptions[i]
        w_kp = fp.pose.get(wrist_name, min_score) if fp.pose is not None else None
        wys.append(w_kp.y if w_kp is not None else None)
        if fp.scale is not None and fp.scale.pixels > 10.0:
            scales.append(float(fp.scale.pixels))

    if not scales or sum(1 for y in wys if y is not None) < 6:
        return None
    scales_sorted = sorted(scales)
    scale_px = scales_sorted[len(scales_sorted) // 2]

    min_pre_frames = max(3, int(round(0.6 * fps)))
    hold_frames = max(2, int(round(1.0 * fps)))
    surge_back = max(2, int(round(0.4 * fps)))

    best_k: Optional[int] = None
    best_score = 0.0

    for rel in range(min_pre_frames, seg_len - 1):
        if wys[rel] is None:
            continue
        pre_vals = [y for y in wys[:rel] if y is not None]
        post_vals = [y for y in wys[rel : min(seg_len, rel + hold_frames)] if y is not None]
        if len(pre_vals) < 3 or len(post_vals) < 2:
            continue

        pre_vals.sort()
        post_vals.sort()
        pre_med = pre_vals[len(pre_vals) // 2]
        post_med = post_vals[len(post_vals) // 2]
        post_drop = (post_med - pre_med) / scale_px
        if post_drop < min_post_drop_ratio:
            continue

        local_pre = [y for y in wys[max(0, rel - surge_back) : rel] if y is not None]
        local_post = [y for y in wys[rel : min(seg_len, rel + 2)] if y is not None]
        if not local_pre or not local_post:
            continue
        surge = (max(local_post) - min(local_pre)) / scale_px
        if surge < min_surge_ratio:
            continue

        score = post_drop + 0.5 * surge
        if score > best_score:
            best_score = score
            best_k = rel

    if best_k is None:
        return None

    # Step back 1 frame if delivery acceleration had already clearly started there
    if best_k > min_pre_frames and wys[best_k - 1] is not None:
        pre_vals = sorted(y for y in wys[: best_k - 1] if y is not None)
        post_vals = sorted(y for y in wys[best_k : min(seg_len, best_k + hold_frames)] if y is not None)
        if pre_vals and post_vals:
            pre_med = pre_vals[len(pre_vals) // 2]
            post_med = post_vals[len(post_vals) // 2]
            if (post_med - pre_med) > 1.0 and (wys[best_k - 1] - pre_med) > 0.35 * (post_med - pre_med):
                best_k -= 1

    return seg_start + best_k


@register_perceptor("aim_window", "posture_window")
class PostureAimWindowPerceptor(BasePerceptor):
    """
    Selects the pre-shot stable aiming window (T3: after bending down, before stroke/rise).
    - Single frame: acts as a bent-over aiming posture gate.
    - Video sequence: finds the last continuous bent-over aiming segment, trims start/end
      transient margins (or caps at hit_frame - hit_margin_sec if hit_event exists),
      keeps up to max_window_sec right before the shot, and sets ctx.key_frame_idx.
    """

    requires = ("pose", "scale")
    scope = "sequence"
    cacheable = False

    def run_sequence(self, ctx: AnalysisContext) -> None:
        n = len(ctx.frames)
        min_score = float(self.params.get("min_score", 0.20))
        max_torso_leg_ratio = float(self.params.get("max_torso_leg_ratio", 0.48))
        max_torso_thigh_ratio = float(self.params.get("max_torso_thigh_ratio", 0.90))
        max_torso_scale_ratio = float(self.params.get("max_torso_scale_ratio", 1.35))
        trim_start_sec = float(self.params.get("trim_start_sec", 0.30))
        trim_end_sec = float(self.params.get("trim_end_sec", 0.30))
        hit_margin_sec = float(self.params.get("hit_margin_sec", 0.20))
        max_window_sec = float(self.params.get("max_window_sec", 1.50))
        min_segment_sec = float(self.params.get("min_segment_sec", 0.40))
        max_gap_frames = int(self.params.get("max_gap_frames", 1))
        detect_stroke_onset = bool(self.params.get("detect_stroke_onset", True))
        stroke_min_post_drop = float(self.params.get("stroke_min_post_drop", 0.22))
        stroke_min_surge = float(self.params.get("stroke_min_surge", 0.30))

        checks = [
            evaluate_bent_over_posture(
                fp.pose,
                fp.scale,
                min_score=min_score,
                max_torso_leg_ratio=max_torso_leg_ratio,
                max_torso_thigh_ratio=max_torso_thigh_ratio,
                max_torso_scale_ratio=max_torso_scale_ratio,
            )
            for fp in ctx.perceptions
        ]
        raw_flags = [bool(c["is_aiming"]) for c in checks]

        if n <= 1:
            is_aim = raw_flags[0] if raw_flags else False
            ctx.events["aim_window"] = {
                "mode": "single_frame",
                "is_aiming": is_aim,
                "segment_indices": [0] if is_aim else [],
                "window_indices": [0] if is_aim else [],
                "key_frame_idx": 0,
                "torso_ratio": checks[0]["ratio"] if checks else None,
                "torso_ratio_type": checks[0]["ratio_type"] if checks else "",
                "reason": checks[0]["reason"] if checks else "",
            }
            ctx.key_frame_idx = 0
            return

        fps = float(ctx.meta.fps) if ctx.meta.fps and ctx.meta.fps > 0 else 5.0
        bridged = _bridge_short_gaps(raw_flags, max_gap=max_gap_frames)

        # If an upstream hit_event exists, restrict candidate aiming frames to before hit_frame.
        hit_frame = ctx.events.get("hit_frame")
        effective_flags = list(bridged)
        if hit_frame is not None:
            hit_cutoff = max(0, int(hit_frame) - max(1, int(round(hit_margin_sec * fps))))
            for i in range(hit_cutoff + 1, n):
                effective_flags[i] = False

        runs = _find_true_runs(effective_flags)
        if not runs:
            ratios = [c["ratio"] for c in checks if c["ratio"] is not None]
            ctx.events["aim_window"] = {
                "mode": "sequence",
                "is_aiming": False,
                "segment_indices": [],
                "window_indices": [],
                "key_frame_idx": ctx.key_frame_idx,
                "num_aiming_frames": 0,
                "total_sampled_frames": n,
                "fps": round(fps, 3),
                "median_torso_ratio": round(float(sorted(ratios)[len(ratios) // 2]), 4) if ratios else None,
                "reason": "视频中未检测到有效的俯身瞄准阶段",
            }
            return

        min_seg_frames = max(1, int(round(min_segment_sec * fps)))
        valid_runs = [r for r in runs if (r[1] - r[0] + 1) >= min_seg_frames]
        # Choose the last valid continuous aiming segment (the final stance before the shot).
        if valid_runs:
            seg_start, seg_end = valid_runs[-1]
        else:
            # Fallback to the longest run (tie-break by latest).
            seg_start, seg_end = max(runs, key=lambda r: (r[1] - r[0] + 1, r[1]))

        # If no explicit hit_event was given, detect stroke delivery onset inside the bent-over segment
        # so post-shot follow-through / hold (定身) frames are strictly excluded.
        detected_stroke_frame: Optional[int] = None
        pre_shot_seg_end = seg_end
        if hit_frame is None and detect_stroke_onset:
            detected_stroke_frame = _detect_stroke_onset(
                ctx,
                seg_start=seg_start,
                seg_end=seg_end,
                fps=fps,
                min_score=min(0.15, min_score),
                min_post_drop_ratio=stroke_min_post_drop,
                min_surge_ratio=stroke_min_surge,
            )
            if detected_stroke_frame is not None:
                margin_f = max(1, int(round(hit_margin_sec * fps)))
                pre_shot_seg_end = max(seg_start, detected_stroke_frame - margin_f)

        seg_indices = [i for i in range(seg_start, pre_shot_seg_end + 1) if raw_flags[i]]
        if not seg_indices:
            seg_indices = list(range(seg_start, pre_shot_seg_end + 1))

        trim_s = int(round(trim_start_sec * fps))
        trim_e = 0 if (hit_frame is not None or detected_stroke_frame is not None) else int(round(trim_end_sec * fps))

        win_start = seg_start + trim_s
        win_end = pre_shot_seg_end - trim_e
        if win_start > win_end:
            mid = (seg_start + pre_shot_seg_end) // 2
            win_start = max(seg_start, mid - 1)
            win_end = min(pre_shot_seg_end, mid + 1)

        # Keep up to max_window_sec right before the shot (most settled pre-shot stance).
        max_win_frames = max(1, int(round(max_window_sec * fps)))
        if (win_end - win_start + 1) > max_win_frames:
            win_start = win_end - max_win_frames + 1

        win_indices = [i for i in range(win_start, win_end + 1) if raw_flags[i]]
        if not win_indices:
            win_indices = list(range(win_start, win_end + 1))

        key_idx = win_indices[len(win_indices) // 2]
        ctx.key_frame_idx = key_idx

        step = max(1, int(ctx.meta.sample_step or 1))
        src_fps = float(ctx.meta.source_fps or fps)
        win_ratios = [checks[i]["ratio"] for i in win_indices if checks[i]["ratio"] is not None]

        ctx.events["aim_window"] = {
            "mode": "sequence",
            "is_aiming": True,
            "segment_indices": seg_indices,
            "window_indices": win_indices,
            "key_frame_idx": key_idx,
            "segment_time_sec": [round((seg_start * step) / src_fps, 2), round((pre_shot_seg_end * step) / src_fps, 2)],
            "window_time_sec": [round((win_indices[0] * step) / src_fps, 2), round((win_indices[-1] * step) / src_fps, 2)],
            "key_time_sec": round((key_idx * step) / src_fps, 2),
            "stroke_onset_frame": detected_stroke_frame,
            "stroke_onset_sec": round((detected_stroke_frame * step) / src_fps, 2) if detected_stroke_frame is not None else None,
            "num_aiming_frames": sum(1 for f in raw_flags if f),
            "total_sampled_frames": n,
            "fps": round(fps, 3),
            "median_torso_ratio": round(float(sorted(win_ratios)[len(win_ratios) // 2]), 4) if win_ratios else None,
            "reason": "",
        }
