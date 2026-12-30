"""
后视角台球击球动作传统视觉分析原型脚本
基于 OpenCV 实现 4 大评价维度、9 项定量指标 (M1~M9) 提取与可视化验证。
"""

import os
import glob
import json
import csv
import math
import argparse
import numpy as np
import cv2


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """兼容 Windows 中文路径的图像保存函数"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def detect_elbow_and_back(frame_bgr: np.ndarray):
    """
    提取肘部顶点 (xe, ye) 以及背部上边缘纵坐标 y_back 和躯干参考宽度 W。
    利用深色上衣与浅色墙面/镜面的强对比度，并限定在主人体最大连通域内以屏蔽镜面干扰。
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # 上半身 ROI：y in [12%, 62%], x in [0%, 82%]
    y1, y2 = int(h * 0.12), int(h * 0.62)
    x1, x2 = 0, int(w * 0.82)
    roi_gray = gray[y1:y2, x1:x2]
    roi_sat = hsv[y1:y2, x1:x2, 1]

    # 深色上衣掩码（排除绿色球桌、蓝色标牌等高饱和区域）
    dark_mask = ((roi_gray < 105) & (roi_sat < 110)).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, k_open)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, k_close)

    # 仅保留与画面中段（躯干位置）相连的主人体最大连通域
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    best_label = -1
    best_area = 0
    roi_h, roi_w = dark_mask.shape
    for lbl in range(1, num_labels):
        lx, ly, lw, lh, area = stats[lbl]
        # 主人体连通域必须足够大，且横向跨越画面中段（排除最左蓝色标牌与右侧杂物）
        cx = lx + lw * 0.5
        if area > best_area and area > (roi_h * roi_w * 0.04) and (roi_w * 0.15 < cx < roi_w * 0.85):
            best_area = area
            best_label = lbl

    if best_label == -1:
        return None

    body_mask = (labels == best_label).astype(np.uint8) * 255

    # 1. 肘部顶点：在右侧区域 (x >= 35% of frame width) 找主连通域最高点
    arm_x_start = int(w * 0.35) - x1
    arm_sub = body_mask[:, max(0, arm_x_start):]
    ys, xs = np.where(arm_sub > 0)
    if len(ys) < 50:
        return None
    min_y = int(np.min(ys))
    # 取顶部 25 像素帽的质心，抑制单像素抖动
    cap_mask = ys <= (min_y + 25)
    xe = float(np.mean(xs[cap_mask])) + max(0, arm_x_start) + x1
    ye = float(np.mean(ys[cap_mask])) + y1

    # 2. 背部上边缘 y_back：在肘部左侧 [xe - 260, xe - 100] 区间内取轮廓上缘中位数
    bx1 = max(0, int(xe - 260) - x1)
    bx2 = max(bx1 + 10, int(xe - 100) - x1)
    bx2 = min(roi_w, bx2)
    back_tops = []
    for col in range(bx1, bx2, 4):
        col_ys = np.where(body_mask[:, col] > 0)[0]
        if len(col_ys) > 0:
            back_tops.append(int(col_ys[0]) + y1)
    y_back = float(np.median(back_tops)) if back_tops else float(ye + 180)

    # 3. 躯干水平宽度 W：取主连通域在躯干中段（y_back + 20 ~ y_back + 180）的水平跨度
    ty1 = max(0, int(y_back + 20) - y1)
    ty2 = min(roi_h, int(y_back + 180) - y1)
    torso_slice = body_mask[ty1:ty2, :]
    _, txs = np.where(torso_slice > 0)
    if len(txs) > 50:
        torso_left = float(np.percentile(txs, 2)) + x1
        torso_right = float(np.percentile(txs, 98)) + x1
        torso_w = torso_right - torso_left
    else:
        torso_left = float(stats[best_label][0] + x1)
        torso_right = float(stats[best_label][0] + stats[best_label][2] + x1)
        torso_w = torso_right - torso_left

    return {
        "xe": xe,
        "ye": ye,
        "y_back": y_back,
        "torso_left": torso_left,
        "torso_right": torso_right,
        "torso_w": torso_w,
    }


def build_hand_skin_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """结合 YCrCb 与 HSV 肤色空间提取握杆手部区域"""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, np.array([65, 134, 82]), np.array([245, 176, 130]))
    mask_hsv = cv2.inRange(hsv, np.array([0, 25, 70]), np.array([25, 175, 255]))
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def detect_hand_sequence(frames_bgr: list, elbows: list):
    """
    结合【时序运动能量】与【肤色特征】在肘部下方 ROI 内定位并追踪握杆手/杆尾中心 (xh, yh)。
    静态桌角、木质袋口在时间轴上无变化，会被运动掩码自动剔除。
    """
    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    med_xe = float(np.median([e["xe"] for e in elbows]))
    med_ye = float(np.median([e["ye"] for e in elbows]))

    # 握杆手搜索 ROI：位于肘部正下方（限制高度在 120~360px，避开下方静态袋口）
    rx1 = max(0, int(med_xe - 125))
    rx2 = min(w, int(med_xe + 125))
    ry1 = max(0, int(med_ye + 120))
    ry2 = min(h, int(med_ye + 360))

    # 1. 计算 ROI 内跨帧标准差（运动热力图），彻底屏蔽静态桌边和米黄色袋口皮垫
    sample_idx = np.linspace(0, n - 1, min(n, 50), dtype=int)
    stack = np.stack(
        [cv2.cvtColor(frames_bgr[i][ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY).astype(np.float32) for i in sample_idx],
        axis=0,
    )
    motion_std = np.std(stack, axis=0)
    mot_thr = max(12.0, float(np.percentile(motion_std, 82)))
    motion_mask = (motion_std > mot_thr).astype(np.uint8) * 255
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    motion_mask = cv2.dilate(motion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # 2. 找到初始锚点：所有采样帧中 (肤色 & 强运动区) 重叠最多的位置
    acc_skin = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.float32)
    for i in sample_idx:
        sm = build_hand_skin_mask(frames_bgr[i][ry1:ry2, rx1:rx2])
        acc_skin += ((sm > 0) & (motion_mask > 0)).astype(np.float32)

    acc_blur = cv2.GaussianBlur(acc_skin, (21, 21), 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(acc_blur)
    if max_val > 0.5:
        anchor_x = float(max_loc[0] + rx1)
        anchor_y = float(max_loc[1] + ry1)
    else:
        ms_blur = cv2.GaussianBlur(motion_std, (21, 21), 0)
        _, _, _, max_loc2 = cv2.minMaxLoc(ms_blur)
        anchor_x = float(max_loc2[0] + rx1)
        anchor_y = float(max_loc2[1] + ry1)

    # 3. 逐帧在局部追踪窗口内计算 (肤色 & 运动区) 质心，杜绝飘向下方静态袋口
    hand_pts = []
    cur_x, cur_y = anchor_x, anchor_y
    half_box = 55
    for i in range(n):
        bx1 = max(rx1, int(cur_x - half_box))
        bx2 = min(rx2, int(cur_x + half_box))
        by1 = max(ry1, int(cur_y - half_box))
        by2 = min(ry2, int(cur_y + half_box))
        sub = frames_bgr[i][by1:by2, bx1:bx2]
        sm = build_hand_skin_mask(sub)
        mm = motion_mask[by1 - ry1 : by2 - ry1, bx1 - rx1 : bx2 - rx1]
        valid = cv2.bitwise_and(sm, mm)
        ys, xs = np.where(valid > 0)
        if len(xs) >= 25:
            nx = float(np.mean(xs)) + bx1
            ny = float(np.mean(ys)) + by1
            if abs(nx - anchor_x) < 75 and abs(ny - anchor_y) < 85:
                cur_x = 0.7 * nx + 0.3 * cur_x
                cur_y = 0.7 * ny + 0.3 * cur_y
        hand_pts.append((cur_x, cur_y))

    return hand_pts, (rx1, ry1, rx2, ry2)


def detect_hit_frame(frames_bgr: list, hand_pts: list, fps: float):
    """
    自动定位击球瞬间 t_hit：
    策略：检测绿台呢区域内的帧差突变（白球被击出瞬间产生尖锐能量峰），
    并与握杆手 ROI 内的运动能量峰值交叉校验。
    """
    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    med_hx = int(np.median([p[0] for p in hand_pts]))
    med_hy = int(np.median([p[1] for p in hand_pts]))

    # 绿台呢区域掩码（取前几帧的中值图提取静态台呢范围）
    ref_frame = frames_bgr[min(10, n - 1)]
    hsv_ref = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2HSV)
    felt_mask = cv2.inRange(hsv_ref, np.array([35, 55, 50]), np.array([88, 255, 255]))
    # 仅关注台面上半及中右绿台呢，排除握杆手自身区域
    felt_mask[: int(h * 0.32), :] = 0
    felt_mask[int(h * 0.56) :, :] = 0
    felt_mask[max(0, med_hy - 60) : min(h, med_hy + 60), max(0, med_hx - 60) : min(w, med_hx + 60)] = 0
    felt_mask = cv2.morphologyEx(felt_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    # 握杆手局部框
    hx1, hx2 = max(0, med_hx - 85), min(w, med_hx + 85)
    hy1, hy2 = max(0, med_hy - 85), min(h, med_hy + 85)

    felt_energy = np.zeros(n, dtype=np.float32)
    hand_energy = np.zeros(n, dtype=np.float32)
    prev_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)

    felt_pixels = max(1, int(np.count_nonzero(felt_mask)))
    for i in range(1, n):
        g = cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(g, prev_gray)
        # 绿台呢上白球突然移动产生的像素变化
        felt_diff = diff[felt_mask > 0]
        felt_energy[i] = float(np.mean(felt_diff > 22))
        hand_energy[i] = float(np.mean(diff[hy1:hy2, hx1:hx2]))
        prev_gray = g

    # 平滑手部能量曲线
    kernel = np.ones(5, dtype=np.float32) / 5.0
    hand_smooth = np.convolve(hand_energy, kernel, mode="same")

    # 在中间 25% ~ 92% 帧范围内寻找击球瞬间
    s_idx = int(n * 0.25)
    e_idx = int(n * 0.92)

    # 先找到绿台呢白球运动的主峰，再向前追溯至该主峰起始帧（忽略前期试杆微扰）
    felt_smooth = np.convolve(felt_energy, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    felt_sub = felt_smooth[s_idx:e_idx]
    hit_frame = None
    if np.max(felt_sub) > 0.005:
        peak_i = int(s_idx + np.argmax(felt_sub))
        onset_thr = max(0.003, float(felt_smooth[peak_i]) * 0.25)
        hit_frame = peak_i
        while hit_frame > s_idx and felt_smooth[hit_frame - 1] >= onset_thr:
            hit_frame -= 1
        hit_frame = max(s_idx, hit_frame - 1)

    # 若绿台呢未拍到白球启动，则回退到手部运动能量主峰
    if hit_frame is None:
        hit_frame = int(s_idx + np.argmax(hand_smooth[s_idx:e_idx]))

    return hit_frame, felt_energy, hand_smooth


def detect_support_foot(frames_bgr: list, x0: float, hit_frame: int, fps: float):
    """
    提取支撑脚（右脚）水平中心 xf 与发力期脚部静止度 M7。
    针对浅灰光滑地板，使用【梯度边缘 + 形态学闭运算】同时兼容白色、灰蓝色、黑色运动鞋。
    """
    h, w = frames_bgr[0].shape[:2]
    # 取瞄准期（击球前 0.8s）中值帧降低噪点
    aim_idx = max(5, int(hit_frame - fps * 0.8))
    ref = frames_bgr[aim_idx]

    # 画面底部鞋部着地接触区：y in [84%, 99.5%]，x in [x0 - 250, x0 + 220]
    fy1, fy2 = int(h * 0.84), int(h * 0.995)
    fx1 = max(int(w * 0.30), int(x0 - 250))
    fx2 = min(int(w * 0.92), int(x0 + 220))

    roi_gray = cv2.cvtColor(ref[fy1:fy2, fx1:fx2], cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)

    # 使用强边缘（鞋廓/鞋带/鞋底阴影）+ 极暗区（纯黑鞋体），彻底避免地板光滑反光误检
    edges = cv2.Canny(blur, 35, 110)
    dark_shoe = (blur < 65).astype(np.uint8) * 255
    # 屏蔽顶部 25% 区域内可能延伸下来的深色裤脚（仅保留边缘以勾勒鞋面）
    cut_y = int((fy2 - fy1) * 0.25)
    dark_shoe[:cut_y, :] = 0
    shoe_mask = cv2.bitwise_or(edges, dark_shoe)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    shoe_mask = cv2.morphologyEx(shoe_mask, cv2.MORPH_CLOSE, k_close)
    shoe_mask = cv2.morphologyEx(shoe_mask, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(shoe_mask, connectivity=8)
    best_lbl = -1
    best_score = -1e9
    for lbl in range(1, num_labels):
        lx, ly, lw, lh, area = stats[lbl]
        if area < 1800 or lw < 55 or lh < 35:
            continue
        # 校验真实鞋身必须具有足够边缘密度（过滤地板亮斑/反光）
        comp_edges = int(np.count_nonzero(edges[labels == lbl]))
        if comp_edges < 180:
            continue
        cx_global = centroids[lbl][0] + fx1
        cy_global = centroids[lbl][1] + fy1
        dist_pen = abs(cx_global - x0) * 1.2
        score = comp_edges * 1.5 + area * 0.03 + (cy_global - fy1) * 5.0 - dist_pen
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl != -1:
        lx, ly, lw, lh, _ = stats[best_lbl]
        xf = float(centroids[best_lbl][0] + fx1)
        foot_box = (int(lx + fx1), int(ly + fy1), int(lx + lw + fx1), int(ly + lh + fy1))
    else:
        xf = x0
        foot_box = (int(x0 - 80), int(h * 0.88), int(x0 + 80), int(h * 0.98))

    # M7: 计算发力期 (t_hit +/- 0.5s) 内脚部 ROI 的帧差像素占比
    n = len(frames_bgr)
    win_start = max(1, int(hit_frame - fps * 0.5))
    win_end = min(n - 1, int(hit_frame + fps * 0.5))
    bx1, by1, bx2, by2 = foot_box
    bx1, by1 = max(0, bx1 - 15), max(0, by1 - 15)
    bx2, by2 = min(w, bx2 + 15), min(h, by2 + 15)

    diffs = []
    for i in range(win_start, win_end + 1):
        g1 = cv2.cvtColor(frames_bgr[i - 1][by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames_bgr[i][by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        d = cv2.absdiff(g2, g1)
        diffs.append(float(np.mean(d > 18)))
    m7_foot_motion = float(np.mean(diffs)) if diffs else 0.0

    return xf, foot_box, m7_foot_motion


def compute_torso_stability_and_hold(frames_bgr: list, elbows: list, torso_w: float, hit_frame: int, fps: float):
    """
    计算 M8（发力期躯干光流幅值）和 M9（击球后定身时长 T_hold）。
    """
    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    med_xe = float(np.median([e["xe"] for e in elbows]))
    med_yback = float(np.median([e["y_back"] for e in elbows]))

    # 躯干 ROI（避开右侧击球手臂）
    tx1 = max(0, int(med_xe - torso_w * 0.85))
    tx2 = max(tx1 + 40, int(med_xe - torso_w * 0.22))
    ty1 = max(0, int(med_yback + 20))
    ty2 = min(h, int(med_yback + torso_w * 0.55))

    win_start = max(1, int(hit_frame - fps * 0.5))
    win_end = min(n - 1, int(hit_frame + fps * 0.5))

    flow_mags = []
    for i in range(win_start, win_end + 1):
        g1 = cv2.cvtColor(frames_bgr[i - 1][ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames_bgr[i][ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY)
        # 降采样加速光流计算
        g1s = cv2.resize(g1, (0, 0), fx=0.5, fy=0.5)
        g2s = cv2.resize(g2, (0, 0), fx=0.5, fy=0.5)
        flow = cv2.calcOpticalFlowFarneback(g1s, g2s, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2) * 2.0  # 还原原图尺度像素位移/帧
        flow_mags.append(float(np.mean(mag)))

    m8_torso_flow = float(np.mean(flow_mags)) if flow_mags else 0.0

    # M9: 击球后定身时长（检测背部上边缘 y_back 持续显著上移，即 y 值减小 > 0.04 * W）
    y_backs = np.array([e["y_back"] for e in elbows], dtype=np.float32)
    ref_yback = float(np.median(y_backs[max(0, hit_frame - 10) : min(n, hit_frame + 5)]))
    rise_thresh = max(15.0, torso_w * 0.045)

    rise_frame = None
    consec = 0
    for i in range(hit_frame + 1, n):
        if (ref_yback - y_backs[i]) > rise_thresh:
            consec += 1
            if consec >= 4:
                rise_frame = i - 3
                break
        else:
            consec = 0

    if rise_frame is not None:
        t_hold = (rise_frame - hit_frame) / fps
        hold_censored = False
    else:
        t_hold = (n - 1 - hit_frame) / fps
        hold_censored = True  # 直到视频结束都未起身

    return m8_torso_flow, t_hold, hold_censored, (tx1, ty1, tx2, ty2)


def draw_overlay(frame_bgr, info, idx, hit_frame, fps):
    """在单帧上绘制 4 大评估维度的可视化叠加标注"""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    x0 = int(round(info["x0"]))
    xe, ye = int(round(info["elbows"][idx]["xe"])), int(round(info["elbows"][idx]["ye"]))
    xh, yh = int(round(info["hand_pts"][idx][0])), int(round(info["hand_pts"][idx][1]))
    xf = int(round(info["xf"]))
    fx1, fy1, fx2, fy2 = info["foot_box"]
    tx1, ty1, tx2, ty2 = info["torso_box"]
    y_back = int(round(info["elbows"][idx]["y_back"]))

    # 1. 击球基准线 x0 (亮黄虚线效果)
    for yy in range(0, h, 24):
        cv2.line(vis, (x0, yy), (x0, min(h, yy + 12)), (0, 255, 255), 2)

    # 2. 躯干 ROI (青色) 与 背部上缘线
    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (255, 255, 0), 2)
    cv2.line(vis, (tx1, y_back), (tx2, y_back), (0, 200, 255), 3)

    # 3. 肘部顶点 (红色) 与 握杆手/杆尾 (绿色) 及 小臂连线 (品红)
    cv2.line(vis, (xe, ye), (xh, yh), (255, 0, 255), 4)
    cv2.circle(vis, (xe, ye), 12, (0, 0, 255), -1)
    cv2.circle(vis, (xh, yh), 12, (0, 255, 0), -1)

    # 4. 支撑脚框 (蓝色) 与 支撑脚中心点及偏离线
    cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (255, 128, 0), 3)
    foot_cy = (fy1 + fy2) // 2
    cv2.circle(vis, (xf, foot_cy), 10, (255, 128, 0), -1)
    cv2.line(vis, (x0, foot_cy), (xf, foot_cy), (0, 165, 255), 3)

    # 5. 左上角状态信息条
    cv2.rectangle(vis, (15, 15), (560, 240), (20, 20, 20), -1)
    m = info["metrics"]
    lines = [
        f"{info['video']}  t={idx/fps:.2f}s  (hit={hit_frame/fps:.2f}s)",
        f"M1 ElbowAlign: {m['M1_elbow_align_pct']:.1f}%  M2 ElbowStdX: {m['M2_elbow_stdx_pct']:.2f}%",
        f"M3 ElbowDropY: {m['M3_elbow_dropy_pct']:.2f}%",
        f"M4 ForearmAng: {m['M4_forearm_ang_mean']:.1f} +/- {m['M4_forearm_ang_std']:.1f} deg",
        f"M5 HandSwayX : {m['M5_hand_stdx_pct']:.2f}% (Rng {m['M5_hand_rngx_pct']:.2f}%)",
        f"M6 FootAlign : {m['M6_foot_align_pct']:.1f}%  M7 FootMot: {m['M7_foot_motion']*100:.2f}%",
        f"M8 TorsoFlow : {m['M8_torso_flow_px']:.2f}px  M9 Hold: {m['M9_hold_sec']:.2f}s"
        + ("+" if m["M9_hold_censored"] else ""),
    ]
    for li, txt in enumerate(lines):
        color = (0, 255, 255) if li == 0 else (240, 240, 240)
        cv2.putText(vis, txt, (28, 46 + li * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    return vis


def analyze_video(video_path: str, out_dir: str, save_video: bool = False):
    name = os.path.basename(video_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    n = len(frames)

    # 1. 逐帧提取肘部顶点、背部高度、躯干宽度
    elbows = []
    last_valid = None
    for f in frames:
        res = detect_elbow_and_back(f)
        if res is not None:
            last_valid = res
            elbows.append(res)
        elif last_valid is not None:
            elbows.append(dict(last_valid))
        else:
            h, w = f.shape[:2]
            elbows.append({"xe": w * 0.55, "ye": h * 0.25, "y_back": h * 0.40, "torso_left": w * 0.1, "torso_right": w * 0.6, "torso_w": w * 0.45})

    torso_w = float(np.median([e["torso_w"] for e in elbows]))

    # 2. 提取握杆手/杆尾轨迹
    hand_pts, _ = detect_hand_sequence(frames, elbows)

    # 3. 定位击球瞬间 t_hit
    hit_frame, _, _ = detect_hit_frame(frames, hand_pts, fps)

    # 4. 击球基准线 x0（取瞄准/运杆期：击球前 1.5s 到击球前 0.1s）
    aim_s = max(0, int(hit_frame - fps * 1.5))
    aim_e = max(aim_s + 5, int(hit_frame - fps * 0.1))
    x0 = float(np.median([hand_pts[i][0] for i in range(aim_s, aim_e)]))

    # 发力击球窗口：t_hit +/- 0.5s
    win_s = max(0, int(hit_frame - fps * 0.5))
    win_e = min(n - 1, int(hit_frame + fps * 0.5))

    # 运杆 + 发力窗口：t_hit - 1.5s ~ t_hit + 0.3s
    stroke_s = max(0, int(hit_frame - fps * 1.5))
    stroke_e = min(n - 1, int(hit_frame + fps * 0.3))

    # ---- 评价点 1：大臂稳定性 (M1, M2, M3) ----
    xe_win = np.array([elbows[i]["xe"] for i in range(win_s, win_e + 1)], dtype=np.float32)
    ye_win = np.array([elbows[i]["ye"] for i in range(win_s, win_e + 1)], dtype=np.float32)
    m1_elbow_align = abs(float(np.mean(xe_win)) - x0) / torso_w * 100.0
    m2_elbow_stdx = float(np.std(xe_win)) / torso_w * 100.0
    m3_elbow_dropy = float(np.max(ye_win) - np.min(ye_win)) / torso_w * 100.0

    # ---- 评价点 2：小臂摆动直线性 (M4, M5) ----
    angles = []
    hx_stroke = []
    for i in range(stroke_s, stroke_e + 1):
        dx = hand_pts[i][0] - elbows[i]["xe"]
        dy = max(10.0, hand_pts[i][1] - elbows[i]["ye"])
        ang = math.degrees(math.atan2(abs(dx), dy))
        angles.append(ang)
        hx_stroke.append(hand_pts[i][0])
    m4_ang_mean = float(np.mean(angles))
    m4_ang_std = float(np.std(angles))
    m5_hand_stdx = float(np.std(hx_stroke)) / torso_w * 100.0
    m5_hand_rngx = float(np.max(hx_stroke) - np.min(hx_stroke)) / torso_w * 100.0

    # ---- 评价点 3：支撑脚站位与下盘稳定 (M6, M7) ----
    xf, foot_box, m7_foot_motion = detect_support_foot(frames, x0, hit_frame, fps)
    m6_foot_align = abs(xf - x0) / torso_w * 100.0

    # ---- 评价点 4：躯干稳定性与定身时长 (M8, M9) ----
    m8_torso_flow, m9_hold_sec, m9_censored, torso_box = compute_torso_stability_and_hold(
        frames, elbows, torso_w, hit_frame, fps
    )

    metrics = {
        "video": name,
        "frames": n,
        "hit_time_s": round(hit_frame / fps, 2),
        "torso_w_px": round(torso_w, 1),
        "x0_px": round(x0, 1),
        "M1_elbow_align_pct": round(m1_elbow_align, 2),
        "M2_elbow_stdx_pct": round(m2_elbow_stdx, 2),
        "M3_elbow_dropy_pct": round(m3_elbow_dropy, 2),
        "M4_forearm_ang_mean": round(m4_ang_mean, 2),
        "M4_forearm_ang_std": round(m4_ang_std, 2),
        "M5_hand_stdx_pct": round(m5_hand_stdx, 2),
        "M5_hand_rngx_pct": round(m5_hand_rngx, 2),
        "M6_foot_align_pct": round(m6_foot_align, 2),
        "M7_foot_motion": round(m7_foot_motion, 4),
        "M8_torso_flow_px": round(m8_torso_flow, 2),
        "M9_hold_sec": round(m9_hold_sec, 2),
        "M9_hold_censored": m9_censored,
    }

    info = {
        "video": name,
        "x0": x0,
        "xf": xf,
        "elbows": elbows,
        "hand_pts": hand_pts,
        "foot_box": foot_box,
        "torso_box": torso_box,
        "metrics": metrics,
    }

    # 保存击球瞬间关键帧可视化
    key_vis = draw_overlay(frames[hit_frame], info, hit_frame, hit_frame, fps)
    imwrite_unicode(os.path.join(out_dir, "keyframes", f"{os.path.splitext(name)[0]}_hit.jpg"), key_vis)

    # 可选导出完整标注视频（缩放到 540x960 提升写出速度）
    if save_video:
        vid_dir = os.path.join(out_dir, "videos")
        os.makedirs(vid_dir, exist_ok=True)
        # OpenCV VideoWriter 对中文路径支持不佳，先写到临时英文路径再移动
        tmp_vid = os.path.join(os.environ.get("TEMP", "."), f"tmp_{name}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(tmp_vid, fourcc, fps, (540, 960))
        for i in range(n):
            ov = draw_overlay(frames[i], info, i, hit_frame, fps)
            vw.write(cv2.resize(ov, (540, 960)))
        vw.release()
        dst_vid = os.path.join(vid_dir, f"annotated_{name}")
        if os.path.exists(dst_vid):
            os.remove(dst_vid)
        os.replace(tmp_vid, dst_vid)

    return metrics, key_vis


def main():
    parser = argparse.ArgumentParser(description="后视角台球击球动作传统视觉验证脚本")
    parser.add_argument("--input-dir", default=r"d:\work\台球分析\C后面", help="输入视频目录")
    parser.add_argument("--output-dir", default=r"d:\work\台球分析\output", help="输出结果目录")
    parser.add_argument("--save-video", action="store_true", help="是否同时导出完整标注视频")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, "*.MP4")))
    if not files:
        print("未找到视频文件:", args.input_dir)
        return

    all_metrics = []
    grid_imgs = []
    for f in files:
        m, key_vis = analyze_video(f, args.output_dir, save_video=args.save_video)
        all_metrics.append(m)
        grid_imgs.append(cv2.resize(key_vis, (360, 640)))
        print(
            f"{m['video']}: hit={m['hit_time_s']:.2f}s | "
            f"M1={m['M1_elbow_align_pct']:4.1f}% M2={m['M2_elbow_stdx_pct']:.2f}% M3={m['M3_elbow_dropy_pct']:.2f}% | "
            f"M4={m['M4_forearm_ang_mean']:4.1f}±{m['M4_forearm_ang_std']:.1f}° M5={m['M5_hand_stdx_pct']:.2f}% | "
            f"M6={m['M6_foot_align_pct']:4.1f}% M7={m['M7_foot_motion']*100:.2f}% | "
            f"M8={m['M8_torso_flow_px']:.2f}px M9={m['M9_hold_sec']:.2f}s{'+' if m['M9_hold_censored'] else ''}"
        )

    # 保存 CSV 与 JSON 汇总表
    csv_path = os.path.join(args.output_dir, "metrics_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(all_metrics)

    json_path = os.path.join(args.output_dir, "metrics_summary.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(all_metrics, fp, ensure_ascii=False, indent=2)

    # 拼接 3x3 总览验证图
    if len(grid_imgs) == 9:
        grid = np.vstack([np.hstack(grid_imgs[i : i + 3]) for i in range(0, 9, 3)])
        imwrite_unicode(os.path.join(args.output_dir, "verification_grid.jpg"), grid)

    print("完成！结果保存在:", args.output_dir)


if __name__ == "__main__":
    main()
