import os
from os.path import join as pjoin

import torch
import torch.nn.functional as F

from models.mask_transformer.transformer_wise import MaskTransformer, ResidualTransformer  # changed
from models.vq.model import RVQVAE, LengthEstimator

from options.eval_option import EvalT2MOptions
from utils.get_opt import get_opt

from utils.fixseed import fixseed
from visualization.joints2bvh import Joint2BVHConvertor

from utils.motion_process import recover_from_ric
from utils.plot_script import plot_3d_motion, plot_3d_motion_between

from utils.paramUtil import t2m_kinematic_chain

import numpy as np

from gen_t2m import load_vq_model, load_res_model, load_trans_model

if __name__ == '__main__':
    parser = EvalT2MOptions()
    opt = parser.parse()
    fixseed(opt.seed)

    opt.device = torch.device("cpu" if opt.gpu_id == -1 else "cuda:" + str(opt.gpu_id))
    torch.autograd.set_detect_anomaly(True)

    dim_pose = 251 if opt.dataset_name == 'kit' else 263

    root_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
    model_dir = pjoin(root_dir, 'model')
    result_dir = pjoin('./editing', opt.ext)
    joints_dir = pjoin(result_dir, 'joints')
    animation_dir = pjoin(result_dir, 'animations')
    os.makedirs(joints_dir, exist_ok=True)
    os.makedirs(animation_dir,exist_ok=True)

    model_opt_path = pjoin(root_dir, 'opt.txt')
    model_opt = get_opt(model_opt_path, device=opt.device)

    #######################
    ######Loading RVQ######
    #######################
    vq_opt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'opt.txt')
    vq_opt = get_opt(vq_opt_path, device=opt.device)
    vq_opt.dim_pose = dim_pose
    vq_model, vq_opt = load_vq_model(vq_opt)

    model_opt.num_tokens = vq_opt.nb_code
    model_opt.num_quantizers = vq_opt.num_quantizers
    model_opt.code_dim = vq_opt.code_dim

    #################################
    ######Loading R-Transformer######
    #################################
    res_opt_path = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.res_name, 'opt.txt')
    res_opt = get_opt(res_opt_path, device=opt.device)
    res_model = load_res_model(res_opt, vq_opt, opt)

    assert res_opt.vq_name == model_opt.vq_name

    #################################
    ######Loading M-Transformer######
    #################################
    t2m_transformer = load_trans_model(model_opt, opt, 'latest.tar')

    t2m_transformer.eval()
    vq_model.eval()
    res_model.eval()

    res_model.to(opt.device)
    t2m_transformer.to(opt.device)
    vq_model.to(opt.device)

    ##### ---- Data ---- #####
    max_motion_length = 196
    mean = np.load(pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'meta', 'mean.npy'))
    std = np.load(pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'meta', 'std.npy'))
    def inv_transform(data):
        return data * std + mean
    ### We provided an example source motion (from 'new_joint_vecs') for editing. See './example_data/000612.mp4'###

    # -----------------------------in_between-----------------------------
    data_dir = os.path.join(opt.source_motion_list, 'joints')
    all_motions = []
    len_list = []
    all_prompts = []

    if os.path.exists(data_dir):
        # 自定义排序函数，将目录名转换为整数
        def sort_key(folder_name):
            return int(folder_name)

        for folder_name in sorted(os.listdir(data_dir), key=sort_key):
            folder_path = os.path.join(data_dir, folder_name)
            if os.path.isdir(folder_path):
                for file_name in os.listdir(folder_path):
                    if file_name.endswith("_raw.npy"):
                        file_path = os.path.join(folder_path, file_name)
                        try:
                            data = np.load(file_path)  # (len, 263)
                            len_list.append(data.shape[0])
                            data = (data - mean) / std
                            all_motions.append(data)
                            print(f"Loaded motion data from {file_path} with shape {data.shape}.")
                        except Exception as e:
                            print(f"Error loading file {file_path}: {e}")
                    if file_name.endswith(".txt"):
                        file_path = os.path.join(folder_path, file_name)
                        try:
                            with open(file_path, 'r') as f:
                                lines = f.readlines()
                                for line in lines:
                                    all_prompts.append(line)
                        except Exception as e:
                            print(f"Error loading file {file_path}: {e}")
    else:
        print(f"Directory {data_dir} does not exist.")

    motion_nums = len(all_motions)
    prompt_nums = len(all_prompts)
    assert motion_nums == prompt_nums, "The number of motions and prompts does not match!"

    def calculate_length(left_motion, right_motion):
        def calculate_average_speed(motion_sequence):
            distances = np.linalg.norm(motion_sequence[1:] - motion_sequence[:-1], axis=1)
            average_speed = np.mean(distances)
            return average_speed
        Y1 = left_motion
        Y2 = right_motion
        x1 = left_motion[-1]
        x2 = right_motion[0]

        # Calculate average change rate.
        average_speed_Y1 = calculate_average_speed(Y1)
        average_speed_Y2 = calculate_average_speed(Y2)
        average_speed = (average_speed_Y1 + average_speed_Y2) / 2

        # Calculate Euclidean distance.
        distance_x1_x2 = np.linalg.norm(x1 - x2)

        # Calculate required frames.
        required_frames = int(distance_x1_x2 / average_speed + 1) * 4  # Multiples of 4

        return required_frames
    
    import time
    start_time = time.time()

    combined_motions = []
    combined_prompts = []
    mark = []
    blank_lengths = []
    for i in range(motion_nums - 1):
        motion1 = all_motions[i]  # (196, 263)
        motion2 = all_motions[i + 1]  # (120, 263)
        prompt1 = all_prompts[i]
        prompt2 = all_prompts[i + 1]

        fragment1 = motion1.shape[0]
        fragment2 = motion2.shape[0]

        # Estimated empty token length
        blank_length = calculate_length(motion1, motion2)
        blank_lengths.append(blank_length)
        
        blank_tokens = np.zeros((blank_length, motion1.shape[1]))
        combined_motion = np.concatenate([motion1[-fragment1:], blank_tokens, motion2[:fragment2]], axis=0)
        assert combined_motion.shape[0] == blank_length + fragment1 + fragment2, "Wrong length."
        combined_motions.append(combined_motion)

        blank_start_index = fragment1
        blank_end_index = fragment1 + blank_length
        mark.append([blank_start_index, blank_end_index])
        # combined_prompt = prompt1[:-1] + ", then " + prompt2
        # combined_prompt = "A smooth transition from " +  prompt1[:-1] + " to " + prompt2
        combined_prompt = "Generate a smooth transition frame between two consecutive actions. The scene should depict a person in the middle of shifting from " +  prompt1[:-1] + " to " + prompt2

        combined_prompts.append(combined_prompt)

    print(f'Blank lengths: {blank_lengths}.')

    pred_motions = []
    for k, (caption, joint_data, index) in enumerate(zip(combined_prompts, combined_motions, mark)):
        print(f"Generated motion {k} with prompt: {caption}")
        joint_data = torch.tensor(joint_data).unsqueeze(0).to(opt.device)
        caption = [caption]

        with torch.no_grad():
            token, feature = vq_model.encode(joint_data)

        # Build editing mask
        edit_mask = torch.zeros_like(token[..., 0])
        edit_mask[:, index[0]//4:index[1]//4] = 1
        edit_mask = edit_mask.bool()

        m_length = joint_data.shape[1]
        m_length_list = [m_length]
        token_len = torch.LongTensor(m_length_list) // 4
        token_len = token_len.to(opt.device).long()
        
        # generate motion in_between
        with torch.no_grad():
            mids = t2m_transformer.edit(
                caption, token[..., 0].clone(), token_len,
                timesteps=opt.time_steps,
                cond_scale=opt.cond_scale,
                temperature=opt.temperature,
                topk_filter_thres=opt.topkr,
                gsample=opt.gumbel_sample,
                force_mask=opt.force_mask,
                edit_mask=edit_mask.clone(),
            )
            if opt.use_res_model:
                mids = res_model.generate(mids, caption, token_len, temperature=1, cond_scale=2)
            else:
                mids.unsqueeze_(-1)

            pred_motion = vq_model.forward_decoder(mids)
            pred_motion = pred_motion.detach().cpu().numpy()
            pred_motions.append(pred_motion)
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"执行时间：{elapsed_time}秒")
    
    def linear_interpolation(start, end, num_steps):
        t = np.linspace(0, 1, num_steps)
        return start + t[:, None] * (end - start)

    for i, (pred_motion, index) in enumerate(zip(pred_motions, mark)):
        left = pred_motion[0, :index[0], :]
        mid = pred_motion[0, index[0]:index[1], :]
        right = pred_motion[0, index[1]:, :]
        # # v1:
        # if i == 0:
        #     out_motion = all_motions[i]
        # out_motion = np.concatenate((out_motion, mid), axis=0)
        # out_motion = np.concatenate((out_motion, all_motions[i+1]), axis=0)

        # # v2:
        # if i == 0:
        #     if left.shape[0] < all_motions[i].shape[0]:
        #         left = np.concatenate((all_motions[i][:all_motions[i].shape[0]-left.shape[0],:], left), axis=0)
        #     out_motion = left
        # out_motion = np.concatenate((out_motion, mid), axis=0)
        # if right.shape[0] < all_motions[i+1].shape[0]:
        #     right = np.concatenate((right, all_motions[i+1][right.shape[0]:,:]), axis=0)
        # out_motion = np.concatenate((out_motion, right), axis=0)

        # # v3:
        # if i == 0:
        #     if left.shape[0] < all_motions[i].shape[0]:
        #         left = np.concatenate((all_motions[i][:all_motions[i].shape[0]-left.shape[0],:], left), axis=0)
        #     out_motion = left
        # out_motion = np.concatenate((out_motion, mid), axis=0)
        # if i < len(pred_motions) - 1:
        #     next_left = pred_motions[i + 1][0, :mark[i + 1][0], :]
        #     # smooth
        #     smooth_part = linear_interpolation(right[-10:], next_left[:10], 10)
        #     right = np.concatenate((right[:-10], smooth_part, next_left[10:]), axis=0)
        # if right.shape[0] < all_motions[i+1].shape[0]:
        #     right = np.concatenate((right, all_motions[i+1][right.shape[0]:,:]), axis=0)
        # out_motion = np.concatenate((out_motion, right), axis=0)
        # len_list[i+1] = right.shape[0]

        # v4, keep original length:
        if i == 0:
            out_motion = left
        out_motion = np.concatenate((out_motion, mid), axis=0)
        if i < len(pred_motions) - 1:
            next_left = pred_motions[i + 1][0, :mark[i + 1][0], :]
            assert right.shape[0] == next_left.shape[0], f"Generated motion length is insufficient. {right.shape[0]} and {next_left.shape[0]}."
            # smooth
            smooth_right = linear_interpolation(right, next_left, right.shape[0])
            right = smooth_right
        out_motion = np.concatenate((out_motion, right), axis=0)
        len_list[i+1] = right.shape[0]

    total_len = out_motion.shape[0]
    print(f"Total motion length: {total_len}.")
    out_motion = inv_transform(out_motion)
    
    kinematic_chain = t2m_kinematic_chain
    converter = Joint2BVHConvertor()

    animation_path = pjoin(opt.source_motion_list, 'combine/', 'animations')
    joint_path = pjoin(opt.source_motion_list, 'combine/', 'joints')

    os.makedirs(animation_path, exist_ok=True)
    os.makedirs(joint_path, exist_ok=True)

    print("Calculating coordinate values...")
    joint = recover_from_ric(torch.from_numpy(out_motion).float(), 22).numpy()

    bvh_path = pjoin(animation_path, "combined_motion_len%d_ik.bvh"%(total_len))
    _, ik_joint = converter.convert(joint, filename=bvh_path, iterations=100)

    bvh_path = pjoin(animation_path, "combined_motion_len%d.bvh" % (total_len))
    _, joint = converter.convert(joint, filename=bvh_path, iterations=100, foot_ik=False)

    print("Generate animation...")
    save_path = pjoin(animation_path, "combined_motion_len%d.mp4"%(total_len))
    ik_save_path = pjoin(animation_path, "combined_motion_len%d_ik.mp4"%(total_len))

    plot_3d_motion_between(animation_path, ik_save_path, kinematic_chain, ik_joint, titles=all_prompts, frame_counts=len_list, blank_lengths=blank_lengths, fps=20)
    plot_3d_motion_between(animation_path, save_path, kinematic_chain, joint, titles=all_prompts, frame_counts=len_list, blank_lengths=blank_lengths, fps=20)
    np.save(pjoin(joint_path, "combined_motion_len%d.npy"%(total_len)), joint)
    np.save(pjoin(joint_path, "combined_motion_len%d_ik.npy"%(total_len)), ik_joint)
    print("Done!")

