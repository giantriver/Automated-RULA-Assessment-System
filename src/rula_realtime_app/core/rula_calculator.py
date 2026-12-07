"""
RULA 計算核心模組
負責角度計算和 RULA 評分
"""

import numpy as np
from .rula_tables import TABLE_A_DATA, TABLE_B_DATA, TABLE_C_DATA
from .utils import safe_angle, check_confidence
from .config import (
    RULA_CONFIG, TOLERANCE_ANGLE, USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE,
    MIN_CONFIDENCE, RULA_TIE_BREAK_SIDE,
)

# MediaPipe Pose 33 點索引（RULA 使用的子集）。舊 rula_score_side 內以區域變數重複
# 宣告；新整側比較流程改用本模組層級常數，作為單一真相來源。
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_EAR, R_EAR = 7, 8
L_HIP, R_HIP = 23, 24


# ── RULA 子項分數規則（單一真相來源）────────────────────────────────────────
# 以下函式集中定義「角度 → RULA 子項分數」的門檻，供 rula_score_side 內部使用，
# 也供離線分析腳本查詢「某角度是否會被系統判成某分數」。修改門檻只需改這裡。
def upper_arm_sub_score(angle: float) -> int:
    """上臂屈伸角 → RULA 子項分數（1~4）。"""
    if angle < 20:
        return 1
    elif angle < 45:
        return 2
    elif angle < 90:
        return 3
    return 4


def lower_arm_sub_score(angle: float) -> int:
    """前臂（肘屈曲）角 → RULA 子項分數（1~2）。"""
    return 1 if 60 <= angle <= 100 else 2


def wrist_sub_score(angle: float) -> int:
    """手腕屈伸角 → RULA 子項分數（1~3）。"""
    if angle <= TOLERANCE_ANGLE:
        return 1
    elif angle <= 15:
        return 2
    return 3


def neck_sub_score(signed_angle: float) -> int:
    """頸屈伸角 → RULA 子項分數（1~4）。

    signed_angle 為帶號角度：負值代表後仰（extension）。後仰超過 5° 視為特殊情況（4）。
    """
    abs_angle = abs(signed_angle)
    if signed_angle < 0 and abs_angle > 5:
        return 4
    elif abs_angle < 10:
        return 1
    elif abs_angle < 20:
        return 2
    return 3


def trunk_sub_score(angle: float) -> int:
    """軀幹屈曲角 → RULA 子項分數（1~4）。"""
    if angle <= TOLERANCE_ANGLE:
        return 1
    elif angle < 20:
        return 2
    elif angle < 60:
        return 3
    return 4


# part 名稱（大小寫不敏感）→ 對應的子項分數函式
_PART_SUB_SCORERS = {
    'upperarm': upper_arm_sub_score,
    'lowerarm': lower_arm_sub_score,
    'wrist':    wrist_sub_score,
    'neck':     neck_sub_score,
    'trunk':    trunk_sub_score,
}


def part_sub_score(part: str, angle: float) -> int:
    """依部位名稱與角度回傳該系統會判定的 RULA 子項分數。

    part 接受 'UpperArm'/'LowerArm'/'Wrist'/'Neck'/'Trunk'（大小寫不敏感）。
    """
    fn = _PART_SUB_SCORERS.get(str(part).replace('_', '').lower())
    if fn is None:
        raise ValueError(f'未知的部位名稱：{part}')
    return fn(float(angle))


def angle_matches_expected_score(part: str, angle, expected_score) -> bool:
    """給定 part、angle、expected_score，回傳該 angle 是否會被系統判成 expected_score。"""
    try:
        return part_sub_score(part, float(angle)) == int(expected_score)
    except (ValueError, TypeError):
        return False


def _joints_reliable(joint_anomaly, indices: list) -> bool:
    """Returns False if any of the required joint indices is marked anomalous."""
    if joint_anomaly is None:
        return True
    for idx in indices:
        if idx < len(joint_anomaly) and not joint_anomaly[idx]:
            return False
    return True

def rula_risk(point_score, wrist, trunk, upper_Shoulder, lower_Limb, neck,
              wrist_twist, legs, muscle_use_a, muscle_use_b, force_load_a, force_load_b):
    """依 RULA A/B/C 三表計算總分"""
    rula = {'score': 'NULL'}
    if wrist!=0 and trunk!=0 and upper_Shoulder!=0 and lower_Limb!=0 and neck!=0 and wrist_twist!=0:
        # Table A（上臂/前臂/手腕）
        col_name = f"{wrist}WT{wrist_twist}"
        if (upper_Shoulder, lower_Limb) in TABLE_A_DATA:
            taval = TABLE_A_DATA[(upper_Shoulder, lower_Limb)][col_name]
            point_score['posture_score_a'] = str(taval)

            taval = taval + muscle_use_a + force_load_a
            point_score['wrist_and_arm_score'] = str(taval)

            # Table B（頸/軀幹/腿）
            col_name = f"{trunk}{legs}"
            if neck in TABLE_B_DATA:
                tbval = TABLE_B_DATA[neck][col_name]
                point_score['posture_score_b'] = str(tbval)

                tbval = tbval + force_load_b + muscle_use_b
                point_score['neck_trunk_leg_score'] = str(tbval)

                # Table C（A×B 合成）
                if taval >= 8: taval = 8
                if tbval >= 7: tbval = 7

                if taval in TABLE_C_DATA and tbval in TABLE_C_DATA[taval]:
                    tcval = TABLE_C_DATA[taval][tbval]
                    rula['score'] = str(tcval)
    return rula, point_score
# import pprint
def rula_score_side(pose, side: str, previous_scores=None, joint_anomaly=None,
                    analysis_mode='3D'):
    """
    計算單側（Left/Right）RULA 分數
    joint_anomaly: list[bool] | None，由 _compute_anomaly_mask 產生；
                   任一必要關節異常時該角度回傳 NULL。
    """
    point_score = {}
    angle_data = {}
    mode = str(analysis_mode or '3D').upper()
    # print(f"[DEBUG] 使用中的 RULA_CONFIG ({side}):")
    # pprint.pprint(RULA_CONFIG)   # 清楚輸出 dict
    # MediaPipe Pose 索引
    L_SHOULDER, R_SHOULDER = 11, 12
    L_ELBOW, R_ELBOW = 13, 14
    L_WRIST, R_WRIST = 15, 16
    L_PINKY, R_PINKY = 17, 18
    L_INDEX, R_INDEX = 19, 20
    L_EAR, R_EAR = 7, 8
    L_HIP, R_HIP = 23, 24

    # 身體中線計算
    SHO_C = np.array([(pose[L_SHOULDER][0] + pose[R_SHOULDER][0])/2,
                      (pose[L_SHOULDER][1] + pose[R_SHOULDER][1])/2,
                      (pose[L_SHOULDER][2] + pose[R_SHOULDER][2])/2])
    HIP_C = np.array([(pose[L_HIP][0] + pose[R_HIP][0])/2,
                      (pose[L_HIP][1] + pose[R_HIP][1])/2,
                      (pose[L_HIP][2] + pose[R_HIP][2])/2])
    v_body = HIP_C - SHO_C

    # 頭部中心計算
    HEAD_C = np.array([(pose[L_EAR][0] + pose[R_EAR][0])/2,
                       (pose[L_EAR][1] + pose[R_EAR][1])/2,
                       (pose[L_EAR][2] + pose[R_EAR][2])/2])

    # 選擇該側的關鍵點
    if side == 'Left':
        SH = np.array([pose[L_SHOULDER][0], pose[L_SHOULDER][1], pose[L_SHOULDER][2]])
        EL = np.array([pose[L_ELBOW][0], pose[L_ELBOW][1], pose[L_ELBOW][2]])
        WR = np.array([pose[L_WRIST][0], pose[L_WRIST][1], pose[L_WRIST][2]])
        INDEX = np.array([pose[L_INDEX][0], pose[L_INDEX][1], pose[L_INDEX][2]])
        PINKY = np.array([pose[L_PINKY][0], pose[L_PINKY][1], pose[L_PINKY][2]])
        arm_indices = [L_SHOULDER, L_ELBOW, L_WRIST, L_INDEX, L_PINKY]
    else:
        SH = np.array([pose[R_SHOULDER][0], pose[R_SHOULDER][1], pose[R_SHOULDER][2]])
        EL = np.array([pose[R_ELBOW][0], pose[R_ELBOW][1], pose[R_ELBOW][2]])
        WR = np.array([pose[R_WRIST][0], pose[R_WRIST][1], pose[R_WRIST][2]])
        INDEX = np.array([pose[R_INDEX][0], pose[R_INDEX][1], pose[R_INDEX][2]])
        PINKY = np.array([pose[R_PINKY][0], pose[R_PINKY][1], pose[R_PINKY][2]])
        arm_indices = [R_SHOULDER, R_ELBOW, R_WRIST, R_INDEX, R_PINKY]

    # 檢查該側手臂關鍵點置信度
    arm_has_confidence = check_confidence(pose, arm_indices)

    # 手掌中心
    if arm_has_confidence:
        HAND_C = (INDEX + PINKY) / 2
    else:
        HAND_C = None

    # A-1: Upper Arm（上臂屈伸角）
    upper_arm_indices = [L_SHOULDER, L_ELBOW] if side == 'Left' else [R_SHOULDER, R_ELBOW]
    if check_confidence(pose, upper_arm_indices + [L_HIP, R_HIP]) and \
            _joints_reliable(joint_anomaly, upper_arm_indices + [L_HIP, R_HIP]):
        v_sh_el = EL - SH
        theta_upper = safe_angle(v_sh_el, v_body)
        angle_data['upper_arm_angle'] = round(theta_upper, 2)

        upper_arm_score = upper_arm_sub_score(theta_upper)
    else:
        angle_data['upper_arm_angle'] = 'NULL'
        if USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE and previous_scores is not None:
            upper_arm_score = previous_scores.get('upper_arm_score', 1) if isinstance(previous_scores, dict) else 1
        else:
            upper_arm_score = 1

    point_score['upper_arm'] = upper_arm_score

    # A-2: Lower Arm（肘屈曲角）
    lower_arm_indices = [L_ELBOW, L_WRIST] if side == 'Left' else [R_ELBOW, R_WRIST]
    if check_confidence(pose, lower_arm_indices + upper_arm_indices) and \
            _joints_reliable(joint_anomaly, lower_arm_indices + upper_arm_indices):
        v_el_wr = WR - EL  # 肘 -> 腕
        v_sh_el = EL - SH  # 肩 -> 肘
        theta_elbow = safe_angle(v_el_wr, v_sh_el)
        angle_data['lower_arm_angle'] = round(theta_elbow, 2)

        lower_arm_score = lower_arm_sub_score(theta_elbow)
    else:
        angle_data['lower_arm_angle'] = 'NULL'
        if USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE and previous_scores is not None:
            lower_arm_score = previous_scores.get('lower_arm_score', 1) if isinstance(previous_scores, dict) else 1
        else:
            lower_arm_score = 1

    point_score['lower_arm'] = lower_arm_score

    # A-3: Wrist Position（手腕屈伸角）- 根據 pipeline.md 方法
    wrist_indices = [L_WRIST, L_INDEX, L_PINKY] if side == 'Left' else [R_WRIST, R_INDEX, R_PINKY]
    if HAND_C is not None and check_confidence(pose, wrist_indices + lower_arm_indices) and \
            _joints_reliable(joint_anomaly, wrist_indices + lower_arm_indices):
        # 步驟1：計算前臂軸向量（肘→腕）
        forearm_vector = WR - EL  # 前臂軸（肘→腕向量）

        # 步驟2：計算手掌軸向量（腕→手心）
        hand_vector = HAND_C - WR  # 手掌軸（腕→手心向量）

        # 步驟3：計算兩軸夾角
        theta_wrist = safe_angle(forearm_vector, hand_vector)
        angle_data['wrist_angle'] = round(theta_wrist, 2)

        # RULA 分數規則（符合 pipeline.md）
        wrist_score = wrist_sub_score(theta_wrist)
    else:
        angle_data['wrist_angle'] = 'NULL'
        if USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE and previous_scores is not None:
            wrist_score = previous_scores.get('wrist_score', 1) if isinstance(previous_scores, dict) else 1
        else:
            wrist_score = 1

    point_score['wrist'] = wrist_score

    # B-1: Neck（頸角）- 矢狀面投影方法
    head_indices = [L_EAR, R_EAR]
    if check_confidence(pose, head_indices + [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]) and \
            _joints_reliable(joint_anomaly, head_indices + [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]):
        # 步驟1：身體向上向量（髖→肩）
        v_u = SHO_C - HIP_C

        # 2D/3D branch: both start from the shoulder-to-head neck vector.
        v_neck = HEAD_C - SHO_C

        if mode == '2D':
            # 2D pixel mode: stay in the image plane. A single 2D frame has no
            # reliable depth axis, so do not infer sagittal forward/backward sign.
            theta_neck = safe_angle(v_neck, v_u)
            signed_neck_angle = theta_neck
            neck_forward = True
        else:
            # 3D mode: use hip left-right axis to build the sagittal plane.
            R_HIP_pos = np.array([pose[R_HIP][0], pose[R_HIP][1], pose[R_HIP][2]])
            L_HIP_pos = np.array([pose[L_HIP][0], pose[L_HIP][1], pose[L_HIP][2]])
            v_hip_lr = R_HIP_pos - L_HIP_pos

            # Body forward vector, normal to the frontal plane.
            v_f = np.cross(v_u, v_hip_lr)

            # Sagittal plane normal, roughly the body left-right direction.
            P_s = np.cross(v_u, v_f)

            # Project neck vector onto the sagittal plane.
            P_s_norm = np.linalg.norm(P_s)
            if P_s_norm > 1e-6:
                P_s_hat = P_s / P_s_norm
                v_neck_proj = v_neck - np.dot(v_neck, P_s_hat) * P_s_hat
            else:
                v_neck_proj = v_neck

            # Neck angle relative to body-up vector.
            theta_neck = safe_angle(v_neck_proj, v_u)

            # Determine forward flexion vs extension.
            v_f_norm = np.linalg.norm(v_f)
            if v_f_norm > 1e-6:
                v_f_hat = v_f / v_f_norm
                neck_forward = np.dot(v_neck_proj, v_f_hat) >= 0
            else:
                neck_forward = True

            # Use a negative angle for extension.
            if not neck_forward:
                signed_neck_angle = -theta_neck
            else:
                signed_neck_angle = theta_neck

        angle_data['neck_angle'] = round(signed_neck_angle, 2)

        # RULA 評分基於帶號角度（負值＝後仰），門檻集中於 neck_sub_score
        neck_score = neck_sub_score(signed_neck_angle)
    else:
        angle_data['neck_angle'] = 'NULL'
        if USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE and previous_scores is not None:
            neck_score = previous_scores.get('neck_score', 1) if isinstance(previous_scores, dict) else 1
        else:
            neck_score = 1

    point_score['neck'] = neck_score

    # B-2: Trunk（軀幹角）
    trunk_indices = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if check_confidence(pose, trunk_indices) and \
            _joints_reliable(joint_anomaly, trunk_indices):
        t = SHO_C - HIP_C  # 軀幹向量（髖→肩，向上）
        VERTICAL_UP = np.array([0, -1, 0])  # 垂直向上參考向量（MediaPipe 坐標系）
        theta_trunk = safe_angle(t, VERTICAL_UP)  # 計算軀幹與垂直方向的夾角
        angle_data['trunk_angle'] = round(theta_trunk, 2)

        trunk_score = trunk_sub_score(theta_trunk)
    else:
        angle_data['trunk_angle'] = 'NULL'
        if USE_PREVIOUS_FRAME_ON_LOW_CONFIDENCE and previous_scores is not None:
            trunk_score = previous_scores.get('trunk_score', 1) if isinstance(previous_scores, dict) else 1
        else:
            trunk_score = 1

    point_score['trunk'] = trunk_score

    # 固定/預設參數（從設定檔取得）
    wrist_twist = RULA_CONFIG['wrist_twist']
    legs = RULA_CONFIG['legs']
    muscle_use_a = RULA_CONFIG['muscle_use_a']
    muscle_use_b = RULA_CONFIG['muscle_use_b']
    force_load_a = RULA_CONFIG['force_load_a']
    force_load_b = RULA_CONFIG['force_load_b']

    point_score['wrist_twist'] = wrist_twist
    point_score['legs'] = legs
    point_score['muscle_use_a'] = muscle_use_a
    point_score['force_load_a'] = force_load_a
    point_score['force_load_b'] = force_load_b
    point_score['muscle_use_b'] = muscle_use_b

    # 儲存各部位分數以供下次低置信度時使用
    point_score['upper_arm_score'] = upper_arm_score
    point_score['lower_arm_score'] = lower_arm_score
    point_score['wrist_score'] = wrist_score
    point_score['neck_score'] = neck_score
    point_score['trunk_score'] = trunk_score

    # 計算最終 RULA 分數
    try:
        rula, _ = rula_risk(
            point_score, wrist_score, trunk_score, upper_arm_score, lower_arm_score, neck_score,
            wrist_twist, legs, muscle_use_a, muscle_use_b, force_load_a, force_load_b
        )
        rula.update(point_score)
        rula.update(angle_data)
    except Exception as e:
        print(f"RULA計算錯誤 ({side}): {e}")
        rula = {'score': '1'}
        rula.update(point_score)
        rula.update(angle_data)

    return rula

def angle_calc(pose, previous_left=None, previous_right=None, joint_anomaly=None,
               analysis_mode='3D'):
    """計算左右側 RULA 分數

    joint_anomaly: list[bool] | None，由 _compute_anomaly_mask 產生；
                   任一必要關節異常時該角度回傳 NULL。
    """
    try:
        if not pose or len(pose) < 33:
            return ({"score": "NULL"}, {"score": "NULL"})

        rula_left  = rula_score_side(pose, 'Left',  previous_left,  joint_anomaly, analysis_mode)
        rula_right = rula_score_side(pose, 'Right', previous_right, joint_anomaly, analysis_mode)

        return (rula_left, rula_right)
    except Exception as e:
        print(f"angle_calc 錯誤: {e}")
        return ({"score": "NULL"}, {"score": "NULL"})


# ═══════════════════════════════════════════════════════════════════════════
# 整側比較（side-level）RULA 流程 —— 離線影片分析使用
#
# 與舊 rula_score_side / angle_calc（realtime 沿用）並存；舊 get_best_rula_score 僅
# 作為 legacy 比較基準（單元測試 oracle）：
#   - 失效部位不再給保守分 1，而是標記 invalid（sub_score=None）。
#   - 一側任一必要部位失效 → 整側 invalid，退出左右比較。
#   - neck / trunk 為共用部位（身體中線），失效會同時令兩側 invalid。
#   - 兩側皆 invalid → 整幀 invalid（rula_score=None），不納入統計。
# 角度→子分數的門檻沿用上方 *_sub_score（單一真相來源）。
# ═══════════════════════════════════════════════════════════════════════════

# 必要部位（含共用的 neck / trunk）
REQUIRED_PARTS = ('upper_arm', 'lower_arm', 'wrist', 'neck', 'trunk')
SIDED_PARTS    = ('upper_arm', 'lower_arm', 'wrist')


def _required_joints(part: str, side):
    """回傳某部位（含側別）計算 RULA 所需的 MediaPipe 關節索引。

    與舊 rula_score_side 的有效性閘門一致（取 confidence + anomaly 兩道閘門的聯集）。
    """
    if part == 'neck':
        return [L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    if part == 'trunk':
        return [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]

    if side == 'Left':
        SH, EL, WR, IDX, PK = L_SHOULDER, L_ELBOW, L_WRIST, L_INDEX, L_PINKY
    else:
        SH, EL, WR, IDX, PK = R_SHOULDER, R_ELBOW, R_WRIST, R_INDEX, R_PINKY

    if part == 'upper_arm':
        return [SH, EL, L_HIP, R_HIP]
    if part == 'lower_arm':
        return [SH, EL, WR]
    if part == 'wrist':
        return [SH, EL, WR, IDX, PK]
    raise ValueError(f'未知部位：{part}')


def _failed_joints(pose, indices, joint_anomaly):
    """回傳 indices 中「置信度不足或被標記異常」的關節索引清單。"""
    failed = []
    for idx in indices:
        conf_ok = idx < len(pose) and pose[idx][3] >= MIN_CONFIDENCE
        anom_ok = (joint_anomaly is None or idx >= len(joint_anomaly)
                   or bool(joint_anomaly[idx]))
        if not (conf_ok and anom_ok):
            failed.append(idx)
    return failed


def _neck_signed_angle(pose, mode, SHO_C, HIP_C):
    """頸部帶號角度（負值＝後仰）。與 rula_score_side 的 2D/3D 邏輯一致。"""
    HEAD_C = np.array([(pose[L_EAR][0] + pose[R_EAR][0]) / 2,
                       (pose[L_EAR][1] + pose[R_EAR][1]) / 2,
                       (pose[L_EAR][2] + pose[R_EAR][2]) / 2])
    v_u = SHO_C - HIP_C
    v_neck = HEAD_C - SHO_C

    if mode == '2D':
        return safe_angle(v_neck, v_u)

    R_HIP_pos = np.array([pose[R_HIP][0], pose[R_HIP][1], pose[R_HIP][2]])
    L_HIP_pos = np.array([pose[L_HIP][0], pose[L_HIP][1], pose[L_HIP][2]])
    v_hip_lr = R_HIP_pos - L_HIP_pos
    v_f = np.cross(v_u, v_hip_lr)
    P_s = np.cross(v_u, v_f)

    P_s_norm = np.linalg.norm(P_s)
    if P_s_norm > 1e-6:
        P_s_hat = P_s / P_s_norm
        v_neck_proj = v_neck - np.dot(v_neck, P_s_hat) * P_s_hat
    else:
        v_neck_proj = v_neck

    theta = safe_angle(v_neck_proj, v_u)
    v_f_norm = np.linalg.norm(v_f)
    neck_forward = (np.dot(v_neck_proj, v_f / v_f_norm) >= 0) if v_f_norm > 1e-6 else True
    return theta if neck_forward else -theta


def _compute_part_angle(pose, part, side, mode):
    """計算單一部位角度（neck 為帶號）。所需關節需先確認有效。"""
    def P(i):
        return np.array([pose[i][0], pose[i][1], pose[i][2]], dtype=float)

    SHO_C = (P(L_SHOULDER) + P(R_SHOULDER)) / 2
    HIP_C = (P(L_HIP) + P(R_HIP)) / 2

    if part == 'neck':
        return _neck_signed_angle(pose, mode, SHO_C, HIP_C)
    if part == 'trunk':
        return safe_angle(SHO_C - HIP_C, np.array([0, -1, 0]))

    if side == 'Left':
        SH, EL, WR, IDX, PK = (P(L_SHOULDER), P(L_ELBOW), P(L_WRIST),
                               P(L_INDEX), P(L_PINKY))
    else:
        SH, EL, WR, IDX, PK = (P(R_SHOULDER), P(R_ELBOW), P(R_WRIST),
                               P(R_INDEX), P(R_PINKY))

    if part == 'upper_arm':
        return safe_angle(EL - SH, HIP_C - SHO_C)
    if part == 'lower_arm':
        return safe_angle(WR - EL, EL - SH)
    if part == 'wrist':
        HAND_C = (IDX + PK) / 2
        return safe_angle(WR - EL, HAND_C - WR)
    raise ValueError(f'未知部位：{part}')


def make_side_part(pose, part, side, joint_anomaly=None, mode='3D'):
    """計算單一 (part, side) 的 SidePart。失效時 angle/sub_score 為 None（不給保守分）。"""
    indices = _required_joints(part, side)
    valid = (check_confidence(pose, indices)
             and _joints_reliable(joint_anomaly, indices))
    if valid:
        angle = round(float(_compute_part_angle(pose, part, side, mode)), 2)
        sub_score = part_sub_score(part, angle)
        return {'valid': True, 'angle': angle, 'sub_score': sub_score,
                'failed_joints': []}
    return {'valid': False, 'angle': None, 'sub_score': None,
            'failed_joints': _failed_joints(pose, indices, joint_anomaly)}


def _rula_tables_eval(upper_arm, lower_arm, wrist, neck, trunk, cfg):
    """回傳 (posture_a, posture_b, score)；任一表查不到時對應值為 None。

    posture_a / posture_b 為 Table A / Table B 的原始值（未加 muscle/force），
    與舊 rula_risk 儲存的 posture_score_a / posture_score_b 定義一致。
    """
    col_a = f"{wrist}WT{cfg['wrist_twist']}"
    row_a = (upper_arm, lower_arm)
    if row_a not in TABLE_A_DATA or col_a not in TABLE_A_DATA[row_a]:
        return None, None, None
    posture_a = TABLE_A_DATA[row_a][col_a]
    taval = posture_a + cfg['muscle_use_a'] + cfg['force_load_a']

    col_b = f"{trunk}{cfg['legs']}"
    if neck not in TABLE_B_DATA or col_b not in TABLE_B_DATA[neck]:
        return posture_a, None, None
    posture_b = TABLE_B_DATA[neck][col_b]
    tbval = posture_b + cfg['muscle_use_b'] + cfg['force_load_b']

    taval = min(taval, 8)
    tbval = min(tbval, 7)
    score = None
    if taval in TABLE_C_DATA and tbval in TABLE_C_DATA[taval]:
        score = int(TABLE_C_DATA[taval][tbval])
    return posture_a, posture_b, score


def rula_risk_single(upper_arm, lower_arm, wrist, neck, trunk, config=None):
    """以已選定的單組子分數計算 Table A/B/C 總分；查不到時回傳 None。"""
    try:
        return _rula_tables_eval(upper_arm, lower_arm, wrist, neck, trunk,
                                 config or RULA_CONFIG)[2]
    except Exception as e:
        print(f"rula_risk_single 錯誤: {e}")
        return None


def compute_side_validity(pose, side, neck_part, trunk_part,
                          joint_anomaly=None, mode='3D'):
    """計算單側（含共用 neck/trunk）有效性與該側 RULA 總分。"""
    parts = {
        'upper_arm': make_side_part(pose, 'upper_arm', side, joint_anomaly, mode),
        'lower_arm': make_side_part(pose, 'lower_arm', side, joint_anomaly, mode),
        'wrist':     make_side_part(pose, 'wrist',     side, joint_anomaly, mode),
        'neck':      neck_part,
        'trunk':     trunk_part,
    }
    invalid_parts = [name for name in REQUIRED_PARTS if not parts[name]['valid']]
    valid = not invalid_parts
    posture_a = posture_b = rula_score = None
    if valid:
        posture_a, posture_b, rula_score = _rula_tables_eval(
            parts['upper_arm']['sub_score'], parts['lower_arm']['sub_score'],
            parts['wrist']['sub_score'], parts['neck']['sub_score'],
            parts['trunk']['sub_score'], RULA_CONFIG,
        )
        if rula_score is None:
            valid = False
            invalid_parts.append('table_lookup')
    return {'side': side, 'valid': valid, 'rula_score': rula_score,
            'posture_a': posture_a, 'posture_b': posture_b,
            'parts': parts, 'invalid_parts': invalid_parts}


def _invalid_reason(left, right):
    """整幀無效時，產生人類可讀的原因字串。"""
    shared = [p for p in ('neck', 'trunk') if not left['parts'][p]['valid']]
    if shared:
        return f"shared part(s) invalid: {', '.join(shared)}"
    return (f"left invalid: {left['invalid_parts']}; "
            f"right invalid: {right['invalid_parts']}")


def select_final_side(left, right):
    """整側比較：只在 valid 側中選較高風險者；平手取 RULA_TIE_BREAK_SIDE。

    回傳被採用的 SideValidity dict；兩側皆 invalid 時回傳 None。
    """
    valids = [s for s in (left, right) if s['valid']]
    if not valids:
        return None
    if len(valids) == 2:
        if left['rula_score'] > right['rula_score']:
            return left
        if right['rula_score'] > left['rula_score']:
            return right
        return left if RULA_TIE_BREAK_SIDE == 'Left' else right
    return valids[0]


def compute_frame_rula(pose, joint_anomaly=None, analysis_mode='3D'):
    """整側比較流程主入口，回傳 FrameValidity dict。

    結構：
        {
          'frame_valid': bool,
          'rula_score':  int | None,
          'chosen_side': 'Left' | 'Right' | None,
          'left':  SideValidity | None,
          'right': SideValidity | None,
          'invalid_reason': str | None,
        }
    """
    mode = str(analysis_mode or '3D').upper()
    if not pose or len(pose) < 33:
        return {'frame_valid': False, 'rula_score': None, 'chosen_side': None,
                'left': None, 'right': None, 'invalid_reason': 'no pose'}

    try:
        neck_part  = make_side_part(pose, 'neck',  None, joint_anomaly, mode)
        trunk_part = make_side_part(pose, 'trunk', None, joint_anomaly, mode)
        left  = compute_side_validity(pose, 'Left',  neck_part, trunk_part,
                                      joint_anomaly, mode)
        right = compute_side_validity(pose, 'Right', neck_part, trunk_part,
                                      joint_anomaly, mode)
    except Exception as e:
        print(f"compute_frame_rula 錯誤: {e}")
        return {'frame_valid': False, 'rula_score': None, 'chosen_side': None,
                'left': None, 'right': None, 'invalid_reason': f'error: {e}'}

    chosen = select_final_side(left, right)
    if chosen is None:
        return {'frame_valid': False, 'rula_score': None, 'chosen_side': None,
                'left': left, 'right': right,
                'invalid_reason': _invalid_reason(left, right)}

    return {'frame_valid': True, 'rula_score': chosen['rula_score'],
            'chosen_side': chosen['side'], 'left': left, 'right': right,
            'invalid_reason': None}
