import numpy as np
import torch

# 四元数旋转函数
def qrot_np(q, v):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q_vec = q[..., 1:]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return v + 2 * (q[..., :1] * uv + uuv)

def qinv_np(q):
    q_conj = q.copy()
    q_conj[..., 1:] *= -1
    return q_conj / np.linalg.norm(q_conj, axis=-1, keepdims=True)

def qmul_np(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return np.stack([w, x, y, z], axis=-1)

def quaternion_to_cont6d_np(quat):
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rot_matrix = np.array([
        [1 - 2*(y**2 + z**2),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x**2 + z**2),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])
    rot_matrix = rot_matrix.reshape(*quat.shape[:-1], 3, 3)
    cont6d = rot_matrix[..., :2, :].reshape(*rot_matrix.shape[:-2], 6)
    return cont6d

def qbetween_np(v1, v2):
    v1_norm = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    v2_norm = v2 / np.linalg.norm(v2, axis=-1, keepdims=True)
    dot = np.sum(v1_norm * v2_norm, axis=-1, keepdims=True)
    cross = np.cross(v1_norm, v2_norm)
    w = np.sqrt(1.0 + dot)  # Assuming unit vectors
    quat = np.concatenate([w, cross], axis=-1)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat

def qfix(quat):
    for i in range(1, quat.shape[0]):
        for j in range(quat.shape[1]):
            if np.dot(quat[i, j], quat[i-1, j]) < 0:
                quat[i, j] = -quat[i, j]
    return quat

# Skeleton 类简化示例
class Skeleton:
    def __init__(self, offsets, kinematic_chain, device):
        self.offsets = offsets
        self.kinematic_chain = kinematic_chain
        self.device = device

    def get_offsets_joints(self, positions):
        return torch.from_numpy(positions)

    def inverse_kinematics_np(self, positions, face_joint_indx, smooth_forward=True):
        return np.ones((positions.shape[0], len(face_joint_indx), 4))

    def forward_kinematics_np(self, quat_params, root_pos):
        return np.ones((quat_params.shape[0], 22, 3))
    
    def set_offset(self, target_offset):
        self.offsets = target_offset

    def forward_kinematics_cont6d(self, cont6d_params, r_pos):
        return np.ones((cont6d_params.shape[0], 22, 3))

def foot_detect(positions, thres):
    feet_l_x = (positions[1:, [19, 20], 0] - positions[:-1, [19, 20], 0]) ** 2
    feet_l_y = (positions[1:, [19, 20], 1] - positions[:-1, [19, 20], 1]) ** 2
    feet_l_z = (positions[1:, [19, 20], 2] - positions[:-1, [19, 20], 2]) ** 2
    feet_l = ((feet_l_x + feet_l_y + feet_l_z) < thres**2).astype(np.float32)

    feet_r_x = (positions[1:, [14, 15], 0] - positions[:-1, [14, 15], 0]) ** 2
    feet_r_y = (positions[1:, [14, 15], 1] - positions[:-1, [14, 15], 1]) ** 2
    feet_r_z = (positions[1:, [14, 15], 2] - positions[:-1, [14, 15], 2]) ** 2
    feet_r = ((feet_r_x + feet_r_y + feet_r_z) < thres**2).astype(np.float32)

    return feet_l, feet_r

def uniform_skeleton(positions, target_offset):
    src_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
    src_offset = src_skel.get_offsets_joints(torch.from_numpy(positions[0]))
    src_offset = src_offset.numpy()
    tgt_offset = target_offset.numpy()

    src_leg_len = np.abs(src_offset[l_idx1]).max() + np.abs(src_offset[l_idx2]).max()
    tgt_leg_len = np.abs(tgt_offset[l_idx1]).max() + np.abs(tgt_offset[l_idx2]).max()

    scale_rt = tgt_leg_len / src_leg_len
    src_root_pos = positions[:, 0]
    tgt_root_pos = src_root_pos * scale_rt

    quat_params = src_skel.inverse_kinematics_np(positions, face_joint_indx)
    src_skel.set_offset(target_offset)
    new_joints = src_skel.forward_kinematics_np(quat_params, tgt_root_pos)
    return new_joints

def positions_to_features(positions, feet_thre, n_raw_offsets, kinematic_chain, face_joint_indx, fid_r, fid_l, l_idx1, l_idx2, tgt_offsets):
    """
    将关节位置数据转换为特征向量。

    参数：
    - positions: np.ndarray, 形状为 (len, 22, 3)，关节位置数据。
    - feet_thre: float，足部接触检测的阈值。
    - n_raw_offsets: torch.Tensor，原始骨骼偏移量。
    - kinematic_chain: list，运动链结构。
    - face_joint_indx: list，面向方向关节的索引。
    - fid_r: list，右足关节索引。
    - fid_l: list，左足关节索引。
    - l_idx1, l_idx2: int，腿部关节索引。
    - tgt_offsets: np.ndarray, 形状为 (22, 3)，目标骨骼偏移量。

    返回：
    - features: np.ndarray, 形状为 (len-1, 263)，提取的特征向量。
    - global_positions: np.ndarray, 原始全局位置。
    - adjusted_positions: np.ndarray, 调整后的关节位置。
    - l_velocity: np.ndarray, 左足的线性速度。
    """
    # 1. 骨骼标准化
    positions = uniform_skeleton(positions, tgt_offsets)

    # 2. 放置在地面上
    floor_height = positions.min(axis=(0, 1))[1]
    positions[:, :, 1] -= floor_height

    # 3. XZ 对齐到原点
    root_pos_init = positions[0, 0]  # (3,)
    root_pose_init_xz = root_pos_init * np.array([1, 0, 1])
    positions = positions - root_pose_init_xz  # Broadcast to (len, 22, 3)

    # 4. 根节点旋转对齐到 Z+ 方向
    r_hip, l_hip, sdr_r, sdr_l = face_joint_indx
    across1 = root_pos_init[r_hip] - root_pos_init[l_hip]
    across2 = root_pos_init[sdr_r] - root_pos_init[sdr_l]
    across = across1 + across2
    across = across / np.linalg.norm(across)

    # 计算初始前向向量
    forward_init = np.cross(np.array([0, 1, 0]), across)
    forward_init /= np.linalg.norm(forward_init)

    # 计算旋转四元数，使前向向量对齐到 Z+ 方向
    target = np.array([0, 0, 1])
    root_quat_init = qbetween_np(forward_init, target)  # (4,)
    root_quat_init = np.tile(root_quat_init, (positions.shape[0], 1))  # (len, 4)

    # 应用旋转到所有关节位置
    positions = qrot_np(root_quat_init, positions)  # (len, 22, 3)

    # 5. 足部接触检测
    feet_l, feet_r = foot_detect(positions, feet_thre)  # (len-1, 1), (len-1, 1)

    # 6. 提取特征
    # a. Quaternion and Cartesian representation
    skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
    quat_params = skel.inverse_kinematics_np(positions, face_joint_indx, smooth_forward=False)  # (len, joints_num, 4)
    quat_params = qfix(quat_params)  # 修复四元数不连续性

    # b. Root Linear Velocity
    velocity = positions[1:, 0] - positions[:-1, 0]  # (len-1, 3)
    velocity = qrot_np(root_quat_init[1:], velocity)  # Apply rotation

    # c. Root Angular Velocity
    r_velocity = qmul_np(root_quat_init[1:], qinv_np(root_quat_init[:-1]))  # (len-1, 4)

    # d. 更新 quat_params 中根节点的旋转参数为角速度
    quat_params[1:, 0] = r_velocity

    # e. Continuous 6D representation
    cont6d_params = quaternion_to_cont6d_np(quat_params)  # (len, joints_num, 6)

    # f. Local pose (relative to root)
    positions_rel = positions.copy()
    positions_rel[:, :, 0] -= positions_rel[:, 0:1, 0]
    positions_rel[:, :, 2] -= positions_rel[:, 0:1, 2]
    positions_rel = qrot_np(root_quat_init[:, np.newaxis, :].repeat(positions_rel.shape[1], axis=1), positions_rel)

    # g. Root height
    root_y = positions[:, 0, 1:2]  # (len, 1)

    # h. Root rotation velocity along y-axis
    r_rot_ang = np.arcsin(r_velocity[:, 2:3])  # (len-1, 1)

    # i. Root linear velocity on xz plane
    l_velocity = velocity[:, [0, 2]]  # (len-1, 2)

    # j. Root data
    root_data = np.concatenate([r_rot_ang, l_velocity, root_y[:-1]], axis=-1)  # (len-1, 4)

    # k. Joint rotation representation
    rot_data = cont6d_params[:, 1:].reshape(len(cont6d_params), -1)  # (len, 120)

    # l. Joint rotation invariant position representation
    ric_data = positions_rel[:, 1:].reshape(len(positions_rel), -1)  # (len, 60)

    # m. Joint velocity representation
    global_positions = positions.copy()
    local_vel = qrot_np(np.repeat(root_quat_init[:-1, np.newaxis, :], global_positions.shape[1], axis=1),
                       global_positions[1:] - global_positions[:-1])  # (len-1, 22, 3)
    local_vel = local_vel.reshape(len(local_vel), -1)  # (len-1, 66)

    # n. 足部接触信息
    feet_l = feet_l.reshape(-1, 1)  # (len-1, 1)
    feet_r = feet_r.reshape(-1, 1)  # (len-1, 1)

    # 7. 组合所有特征
    data = root_data  # (len-1, 4)
    data = np.concatenate([data, ric_data[:-1]], axis=-1)  # (len-1, 64)
    data = np.concatenate([data, rot_data[:-1]], axis=-1)  # (len-1, 184)
    data = np.concatenate([data, local_vel], axis=-1)  # (len-1, 250)
    data = np.concatenate([data, feet_l, feet_r], axis=-1)  # (len-1, 252)

    # 8. 填充缺失的特征维度以达到263维
    # 假设剩余的11维用于其他特征，如根节点的Y轴位置变化等
    # 这里简单地填充零，您可以根据实际需求进行调整
    padding = np.zeros((data.shape[0], 263 - data.shape[1]))
    features = np.concatenate([data, padding], axis=-1)  # (len-1, 263)

    return features, global_positions, positions, l_velocity