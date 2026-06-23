from os.path import join as pjoin
import torch
from torch.utils import data
import numpy as np
from tqdm import tqdm
from torch.utils.data._utils.collate import default_collate
import random
import codecs as cs
import os
import pickle

def collate_fn(batch):
    batch.sort(key=lambda x: x[3], reverse=True)
    return default_collate(batch)


class Text2MotionDatasetEval(data.Dataset):
    def __init__(self, opt, mean, std, split_file, w_vectorizer):
        self.opt = opt
        self.w_vectorizer = w_vectorizer
        self.max_length = 20
        self.pointer = 0
        self.max_motion_length = opt.max_motion_length
        min_motion_len = 40 if self.opt.dataset_name == 't2m' else 24

        # ==== 缓存配置 ====
        cache_dir = getattr(opt, "cache_dir", "./cache")
        os.makedirs(cache_dir, exist_ok=True)
        split_tag = os.path.splitext(os.path.basename(split_file))[0]
        cache_path = pjoin(cache_dir, f"t2m_eval_cache_{self.opt.dataset_name}_{split_tag}.pkl")

        # ==== 尝试加载缓存 ====
        if os.path.exists(cache_path):
            print(f"[Text2MotionDatasetEval] ✅ Loading cached dataset from {cache_path}")
            with open(cache_path, "rb") as f:
                saved = pickle.load(f)
            data_dict = saved["data_dict"]
            name_list = saved["name_list"]
            length_list = saved["length_list"]
        else:
            print(f"[Text2MotionDatasetEval] ⚙️ Building dataset (first run, may take a while...)")
            print(f"[Text2MotionDatasetEval] Cache will be saved to: {cache_path}")

            data_dict = {}
            id_list = []
            with cs.open(split_file, 'r') as f:
                for line in f.readlines():
                    id_list.append(line.strip())

            new_name_list = []
            length_list = []

            for name in tqdm(id_list):
                try:
                    motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                    if (len(motion)) < min_motion_len or (len(motion) >= 200):
                        continue
                    text_data = []
                    flag = False
                    with cs.open(pjoin(opt.text_dir, name + '.txt')) as f:
                        for line in f.readlines():
                            text_dict = {}
                            line_split = line.strip().split('#')
                            caption = line_split[0]
                            tokens = line_split[1].split(' ')
                            f_tag = float(line_split[2])
                            to_tag = float(line_split[3])
                            f_tag = 0.0 if np.isnan(f_tag) else f_tag
                            to_tag = 0.0 if np.isnan(to_tag) else to_tag

                            text_dict['caption'] = caption
                            text_dict['tokens'] = tokens
                            if f_tag == 0.0 and to_tag == 0.0:
                                flag = True
                                text_data.append(text_dict)
                            else:
                                try:
                                    n_motion = motion[int(f_tag * 20): int(to_tag * 20)]
                                    if (len(n_motion)) < min_motion_len or (len(n_motion) >= 200):
                                        continue
                                    new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                    while new_name in data_dict:
                                        new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                    data_dict[new_name] = {'motion': n_motion,
                                                           'length': len(n_motion),
                                                           'text': [text_dict]}
                                    new_name_list.append(new_name)
                                    length_list.append(len(n_motion))
                                except Exception as e:
                                    print("[WARN]", e, line_split)
                                    continue
                    if flag:
                        data_dict[name] = {'motion': motion,
                                           'length': len(motion),
                                           'text': text_data}
                        new_name_list.append(name)
                        length_list.append(len(motion))
                except Exception as e:
                    # 某些文件损坏，跳过
                    print(f"[WARN] Skipping {name}: {e}")
                    pass

            # 按长度排序
            if len(new_name_list) > 0:
                name_list, length_list = zip(*sorted(zip(new_name_list, length_list), key=lambda x: x[1]))
            else:
                raise RuntimeError("[Text2MotionDatasetEval] ❌ No valid samples loaded!")

            # === 保存缓存 ===
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump({
                        "data_dict": data_dict,
                        "name_list": name_list,
                        "length_list": length_list,
                    }, f)
                print(f"[Text2MotionDatasetEval] ✅ Cache saved: {cache_path}")
            except Exception as e:
                print(f"[Text2MotionDatasetEval] ❌ Failed to save cache: {e}")

        # === 后续初始化 ===
        self.mean = mean
        self.std = std
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list
        self.reset_max_len(self.max_length)

    def reset_max_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = np.searchsorted(self.length_arr, length)
        print(f"Pointer Pointing at {self.pointer}")
        self.max_length = length

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):
        idx = self.pointer + item
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list = data['motion'], data['length'], data['text']

        # --- 文本处理 ---
        text_data = random.choice(text_list)
        caption, tokens = text_data['caption'], text_data['tokens']

        if len(tokens) < self.opt.max_text_len:
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
            tokens = tokens + ['unk/OTHER'] * (self.opt.max_text_len + 2 - sent_len)
        else:
            tokens = tokens[:self.opt.max_text_len]
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)

        pos_one_hots, word_embeddings = [], []
        for token in tokens:
            word_emb, pos_oh = self.w_vectorizer[token]
            pos_one_hots.append(pos_oh[None, :])
            word_embeddings.append(word_emb[None, :])

        pos_one_hots = np.concatenate(pos_one_hots, axis=0)
        word_embeddings = np.concatenate(word_embeddings, axis=0)

        # --- Motion 处理 ---
        if self.opt.unit_length < 10:
            coin2 = np.random.choice(['single', 'single', 'double'])
        else:
            coin2 = 'single'

        if coin2 == 'double':
            m_length = (m_length // self.opt.unit_length - 1) * self.opt.unit_length
        elif coin2 == 'single':
            m_length = (m_length // self.opt.unit_length) * self.opt.unit_length

        idx = random.randint(0, len(motion) - m_length)
        motion = motion[idx:idx + m_length]

        motion = (motion - self.mean) / self.std

        if m_length < self.max_motion_length:
            motion = np.concatenate([
                motion,
                np.zeros((self.max_motion_length - m_length, motion.shape[1]))
            ], axis=0)

        return word_embeddings, pos_one_hots, caption, sent_len, motion, m_length, '_'.join(tokens)



class MotionDataset(data.Dataset):
    def __init__(self, opt, mean, std, split_file):
        self.opt = opt
        joints_num = opt.joints_num
        min_len = opt.window_size

        # === 设置缓存目录 ===
        cache_dir = getattr(opt, "cache_dir", "./cache")
        os.makedirs(cache_dir, exist_ok=True)
        split_tag = os.path.splitext(os.path.basename(split_file))[0]
        # print(self.opt.dataset_name)
        cache_path = pjoin(cache_dir, f"motion_cache_{self.opt.dataset_name}_{split_tag}.pkl")

        # === 加载缓存或重新构建 ===
        if os.path.exists(cache_path):
            print(f"[MotionDataset] Loading cached dataset from {cache_path}")
            with open(cache_path, "rb") as f:
                saved = pickle.load(f)
            self.data = saved["data"]
            self.lengths = saved["lengths"]
            self.cumsum = saved["cumsum"]
        else:
            print(f"[MotionDataset] Building dataset and caching to {cache_path} (first run, may take a while...)")

            self.data = []
            self.lengths = []

            id_list = []
            with open(split_file, 'r') as f:
                for line in f.readlines():
                    id_list.append(line.strip())

            for name in tqdm(id_list):
                try:
                    motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                    if motion.shape[0] < min_len:
                        continue
                    self.lengths.append(motion.shape[0] - min_len)
                    self.data.append(motion)
                except Exception as e:
                    # 某些样本缺失或损坏，跳过
                    print(f"[MotionDataset] Skip {name}: {e}")
                    pass

            self.cumsum = np.cumsum([0] + self.lengths)

            # === 保存缓存 ===
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "data": self.data,
                    "lengths": self.lengths,
                    "cumsum": self.cumsum,
                }, f)
            print(f"[MotionDataset] Cache saved: {cache_path}")

        # === 标准化参数（保持你原逻辑）===
        if opt.is_train:
            std[0:1] = std[0:1] / opt.feat_bias
            std[1:3] = std[1:3] / opt.feat_bias
            std[3:4] = std[3:4] / opt.feat_bias
            std[4: 4 + (joints_num - 1) * 3] /= 1.0
            std[4 + (joints_num - 1) * 3: 4 + (joints_num - 1) * 9] /= 1.0
            std[4 + (joints_num - 1) * 9: 4 + (joints_num - 1) * 9 + joints_num * 3] /= 1.0
            std[4 + (joints_num - 1) * 9 + joints_num * 3:] /= opt.feat_bias

            assert 4 + (joints_num - 1) * 9 + joints_num * 3 + 4 == mean.shape[-1]
            np.save(pjoin(opt.meta_dir, 'mean.npy'), mean)
            np.save(pjoin(opt.meta_dir, 'std.npy'), std)

        self.mean = mean
        self.std = std
        print(f"[MotionDataset] Total motions: {len(self.data)}, snippets: {self.cumsum[-1]}")

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return self.cumsum[-1]

    def __getitem__(self, item):
        if item != 0:
            motion_id = np.searchsorted(self.cumsum, item) - 1
            idx = item - self.cumsum[motion_id] - 1
        else:
            motion_id = 0
            idx = 0

        motion = self.data[motion_id][idx:idx + self.opt.window_size]
        motion = (motion - self.mean) / self.std

        return motion



class Text2MotionDataset(data.Dataset):
    def __init__(self, opt, mean, std, split_file):
        self.opt = opt
        self.max_length = 20
        self.pointer = 0
        self.max_motion_length = opt.max_motion_length
        min_motion_len = 40 if self.opt.dataset_name == 't2m' else 24

        # 你可以把cache放到opt.cache_dir，或者和split_file同目录
        cache_dir = getattr(opt, "cache_dir", "./cache")
        os.makedirs(cache_dir, exist_ok=True)

        # cache 文件名可以和 split_file 绑定，避免train/val/test串
        split_tag = os.path.splitext(os.path.basename(split_file))[0]
        cache_path = pjoin(cache_dir, f"t2m_cache_{self.opt.dataset_name}_{split_tag}.pkl")

        # —— 关键步骤：要么读缓存，要么现建并存缓存 ——
        data_dict, name_list, length_list = self.build_or_load_cache(
            opt=opt,
            split_file=split_file,
            min_motion_len=min_motion_len,
            cache_path=cache_path
        )

        # 之后跟你原来的一样
        self.mean = mean
        self.std = std
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list

    def build_or_load_cache(self, opt, split_file, min_motion_len, cache_path):
        """
        如果cache存在，直接load
        否则走一遍原始解析流程，然后dump到cache
        """
        if os.path.exists(cache_path):
            print(f"[Text2MotionDataset] Loading cached dataset from {cache_path}")
            with open(cache_path, "rb") as f:
                saved = pickle.load(f)
            return saved["data_dict"], saved["name_list"], saved["length_list"]

        print(f"[Text2MotionDataset] Building dataset and caching to {cache_path} (first run, may take a while...)")

        data_dict = {}
        id_list = []

        # 读取split_file里的样本id
        with cs.open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())

        new_name_list = []
        length_list = []

        for name in tqdm(id_list):
            try:
                motion = np.load(pjoin(opt.motion_dir, name + '.npy'))

                # 过滤掉太短或太长的
                if (len(motion)) < min_motion_len or (len(motion) >= 200):
                    continue

                text_data = []
                flag = False

                with cs.open(pjoin(opt.text_dir, name + '.txt')) as f:
                    for line in f.readlines():
                        text_dict = {}
                        line_split = line.strip().split('#')

                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        f_tag = float(line_split[2])
                        to_tag = float(line_split[3])
                        f_tag = 0.0 if np.isnan(f_tag) else f_tag
                        to_tag = 0.0 if np.isnan(to_tag) else to_tag

                        text_dict['caption'] = caption
                        text_dict['tokens'] = tokens

                        # 两种情况：
                        # 1) 整段动作有效 (flag=True)
                        # 2) 截取子片段 (f_tag/to_tag != 0.0)
                        if f_tag == 0.0 and to_tag == 0.0:
                            flag = True
                            text_data.append(text_dict)
                        else:
                            try:
                                # 子片段
                                n_motion = motion[int(f_tag * 20): int(to_tag * 20)]
                                if (len(n_motion)) < min_motion_len or (len(n_motion) >= 200):
                                    continue

                                # 随机生成一个不重复的新名字
                                new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                while new_name in data_dict:
                                    new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name

                                data_dict[new_name] = {
                                    'motion': n_motion,
                                    'length': len(n_motion),
                                    'text': [text_dict]
                                }
                                new_name_list.append(new_name)
                                length_list.append(len(n_motion))
                            except Exception as e:
                                # 有些行会坏掉，忽略
                                # print("bad line:", line_split, "err:", e)
                                pass

                # 如果整段动作也有合法文本（flag=True），也存进去
                if flag:
                    data_dict[name] = {
                        'motion': motion,
                        'length': len(motion),
                        'text': text_data
                    }
                    new_name_list.append(name)
                    length_list.append(len(motion))

            except Exception as e:
                # 例如某些npy损坏之类的，直接跳过
                # print("load fail:", name, "err:", e)
                pass

        # 不做排序版：与原逻辑一致
        name_list, length_list = new_name_list, length_list

        # 现在把结果写入缓存
        with open(cache_path, "wb") as f:
            pickle.dump(
                {
                    "data_dict": data_dict,
                    "name_list": name_list,
                    "length_list": length_list,
                },
                f
            )

        print(f"[Text2MotionDataset] Cache saved: {cache_path}")

        return data_dict, name_list, length_list

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):
        idx = self.pointer + item
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list = data['motion'], data['length'], data['text']

        # 随机挑一条描述
        text_data = random.choice(text_list)
        caption, tokens = text_data['caption'], text_data['tokens']

        # 随机截断策略 single/double
        if self.opt.unit_length < 10:
            coin2 = np.random.choice(['single', 'single', 'double'])
        else:
            coin2 = 'single'

        if coin2 == 'double':
            m_length = (m_length // self.opt.unit_length - 1) * self.opt.unit_length
        elif coin2 == 'single':
            m_length = (m_length // self.opt.unit_length) * self.opt.unit_length

        idx = random.randint(0, len(motion) - m_length)
        motion = motion[idx:idx + m_length]

        # Z-Norm
        motion = (motion - self.mean) / self.std

        # pad到 max_motion_length
        if m_length < self.max_motion_length:
            motion = np.concatenate(
                [motion,
                 np.zeros((self.max_motion_length - m_length, motion.shape[1]))],
                axis=0
            )

        return caption, motion, m_length

    def reset_min_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = np.searchsorted(self.length_arr, length)
        print("Pointer Pointing at %d" % self.pointer)
