"""Helper functions shared across pose backends: target player selection & handedness."""

from __future__ import annotations

from typing import Sequence

from billiards.core.schema import Keypoint, PoseResult


def infer_handedness_rear(kpts: dict[str, Keypoint], min_score: float = 0.2) -> str:
    """
    Infer cue-hand side ('right' or 'left') in rear bent-over billiards stance.
    The cue-arm elbow is typically noticeably raised (smaller y) and closer to its wrist horizontally.
    """
    le = kpts.get("left_elbow")
    re = kpts.get("right_elbow")
    lw = kpts.get("left_wrist")
    rw = kpts.get("right_wrist")

    score_right = 0.0
    score_left = 0.0

    # 1. Elbow height (smaller y is higher in image)
    re_ok = re is not None and re.is_valid(min_score)
    le_ok = le is not None and le.is_valid(min_score)
    if re_ok and le_ok:
        dy = le.y - re.y  # positive if right elbow is higher
        if abs(dy) > 15:
            if dy > 0:
                score_right += 2.0
            else:
                score_left += 2.0
    elif re_ok:
        score_right += 1.5
    elif le_ok:
        score_left += 1.5

    # 2. Visibility / confidence of rear grip wrist
    rw_ok = rw is not None and rw.is_valid(min_score)
    lw_ok = lw is not None and lw.is_valid(min_score)
    if rw_ok:
        score_right += 1.0 + rw.score
    if lw_ok:
        score_left += 1.0 + lw.score

    # 3. Forearm verticality (cue forearm hangs roughly vertically below elbow)
    if re_ok and rw_ok and (rw.y > re.y):
        dx = abs(rw.x - re.x)
        dy = max(1.0, rw.y - re.y)
        if dx / dy < 0.75:
            score_right += 1.0
    if le_ok and lw_ok and (lw.y > le.y):
        dx = abs(lw.x - le.x)
        dy = max(1.0, lw.y - le.y)
        if dx / dy < 0.75:
            score_left += 1.0

    if score_right > score_left + 0.3:
        return "right"
    if score_left > score_right + 0.3:
        return "left"
    return "unknown"


def select_main_player(candidates: Sequence[PoseResult], img_w: int, img_h: int) -> PoseResult | None:
    """Select the foreground primary player when multiple people appear in frame."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    best = None
    best_rank = -1e9
    img_area = float(max(1, img_w * img_h))
    cx_img = img_w * 0.5

    for cand in candidates:
        if cand.bbox is not None:
            x1, y1, x2, y2 = cand.bbox
        else:
            xs = [kp.x for kp in cand.keypoints.values() if kp.score > 0.1]
            ys = [kp.y for kp in cand.keypoints.values() if kp.score > 0.1]
            if not xs:
                continue
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)

        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
        cx = 0.5 * (x1 + x2)
        center_bonus = 1.0 - min(1.0, abs(cx - cx_img) / max(1.0, cx_img))
        bottom_bonus = min(1.0, y2 / max(1.0, img_h))
        rank = area_ratio * 4.0 + center_bonus * 1.2 + bottom_bonus * 1.5 + cand.score * 0.8
        if rank > best_rank:
            best_rank = rank
            best = cand
    return best
