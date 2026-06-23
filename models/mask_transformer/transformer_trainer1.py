import torch
from collections import defaultdict
import torch.optim as optim
# import tensorflow as tf
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict
from utils.utils import *
from os.path import join as pjoin
from utils.eval_t2m_cmx import evaluation_mask_transformer, evaluation_res_transformer
from models.mask_transformer.tools import *

from einops import rearrange, repeat

def def_value():
    return 0.0

def get_lr(global_iter, base_lr, total_iters=60000):
    """
    学习率策略：
    0 ~ 1999    : 线性上升
    2000 ~ 4999 : 保持 base_lr
    >= 5000     : cosine 衰减
    """
    # print(total_iters)
    if global_iter < 2000:
        return base_lr * (global_iter + 1) / 2000
    elif global_iter < 5000:
        return base_lr
    else:
        t = global_iter - 5000
        T = max(1, total_iters - 5000)   # cosine 总长度
        t = min(t, T)                    # clamp，防止越界
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * t / T))


class MaskTransformerTrainer:
    def __init__(self, args, t2m_transformer, vq_model):
        self.opt = args
        self.device = args.device
        self.t2m_transformer = t2m_transformer.to(self.device)
        self.vq_model = vq_model.to(self.device)
        self.vq_model.eval()
        if args.is_train:
            self.logger = SummaryWriter(args.log_dir)

    def forward(self, batch_data):
        conds, motion, m_lens = batch_data
        motion = motion.detach().float().to(self.device)
        m_lens = m_lens.detach().long().to(self.device)
        with torch.no_grad():
            code_idx, _ = self.vq_model.encode(motion)
        m_lens = m_lens // 4
        conds = conds.to(self.device).float() if torch.is_tensor(conds) else conds
        loss, _, acc = self.t2m_transformer(code_idx[..., 0], conds, m_lens)
        return loss, acc

    def update(self, batch_data, global_iter, total_iters):
        loss, acc = self.forward(batch_data)
        self.opt_t2m_transformer.zero_grad()
        loss.backward()
        self.opt_t2m_transformer.step()
        lr = get_lr(global_iter, self.opt.lr, total_iters=total_iters)
        for pg in self.opt_t2m_transformer.param_groups:
            pg['lr'] = lr
        return loss.item(), acc, lr

    def save(self, file_name, epoch, total_it):
        state = {
            't2m_transformer': self.t2m_transformer.state_dict(),
            'opt': self.opt_t2m_transformer.state_dict(),
            'epoch': epoch,
            'total_it': total_it,
        }
        torch.save(state, file_name)

    def resume(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        self.t2m_transformer.load_state_dict(checkpoint['t2m_transformer'], strict=True)
        self.opt_t2m_transformer.load_state_dict(checkpoint['opt'])
        return checkpoint['epoch'], checkpoint['total_it']

    def train(self, train_loader, val_loader, eval_val_loader, eval_wrapper, plot_eval):
        self.t2m_transformer.to(self.device)
        self.vq_model.to(self.device)
        
        self.opt_t2m_transformer = optim.AdamW(
            self.t2m_transformer.parameters(),
            lr=self.opt.lr,
            betas=(0.9, 0.99),
            weight_decay=1e-5
        )

        epoch = 0
        it = 0
        if self.opt.is_continue:
            model_dir = pjoin(self.opt.model_dir, 'latest.tar')  # TODO
            epoch, it = self.resume(model_dir)
            print("Load model epoch:%d iterations:%d"%(epoch, it))

        start_time = time.time()
        total_iters = self.opt.max_epoch * len(train_loader)
        print(f'Total Epochs: {self.opt.max_epoch}, Total Iters: {total_iters}')
        print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(val_loader)))
        logs = defaultdict(def_value, OrderedDict())

        best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_mask_transformer(
            self.opt.save_root, eval_val_loader, self.t2m_transformer, self.vq_model, self.logger, epoch,
            best_fid=100, best_div=100,
            best_top1=0, best_top2=0, best_top3=0,
            best_matching=100, eval_wrapper=eval_wrapper,
            plot_func=plot_eval, save_ckpt=False, save_anim=False
        )
        best_acc = 0.

        total_iters = self.opt.max_epoch * len(train_loader)

        while epoch < self.opt.max_epoch:
            self.t2m_transformer.train()
            self.vq_model.eval()

            for i, batch in enumerate(train_loader):
                it += 1
                loss, acc, lr = self.update(batch, it, total_iters)
                logs['loss'] += loss
                logs['acc'] += acc
                logs['lr'] += lr

                if it % self.opt.log_every == 0:
                    for k, v in logs.items():
                        self.logger.add_scalar(f'Train/{k}', v / self.opt.log_every, it)
                    logs = defaultdict(float)

                if it % self.opt.save_latest == 0:
                    self.save(pjoin(self.opt.model_dir, 'latest.tar'), epoch, it)

            self.save(pjoin(self.opt.model_dir, 'latest.tar'), epoch, it)
            epoch += 1

            self.t2m_transformer.eval()
            val_loss, val_acc = [], []
            with torch.no_grad():
                for batch in val_loader:
                    l, a = self.forward(batch)
                    val_loss.append(l.item())
                    val_acc.append(a)

            val_loss = np.mean(val_loss)
            val_acc = np.mean(val_acc)
            self.logger.add_scalar('Val/loss', val_loss, epoch)
            self.logger.add_scalar('Val/acc', val_acc, epoch)
            print(f"[Epoch {epoch}] Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

            if np.mean(val_acc) > best_acc:
                print(f"Improved accuracy from {best_acc:.02f} to {np.mean(val_acc)}!!!")
                self.save(pjoin(self.opt.model_dir, 'net_best_acc.tar'), epoch, it)
                best_acc = np.mean(val_acc)

            best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_mask_transformer(
                self.opt.save_root, eval_val_loader, self.t2m_transformer, self.vq_model, self.logger, epoch, best_fid=best_fid,
                best_div=best_div, best_top1=best_top1, best_top2=best_top2, best_top3=best_top3,
                best_matching=best_matching, eval_wrapper=eval_wrapper,
                plot_func=plot_eval, save_ckpt=True, save_anim=(epoch%self.opt.eval_every_e==0)
            )

class ResidualTransformerTrainer:
    def __init__(self, args, res_transformer, vq_model, mask_transformer):
        self.opt = args
        self.device = args.device
        self.res_transformer = res_transformer.to(self.device)
        self.vq_model = vq_model.to(self.device)
        self.mask_transformer = mask_transformer.to(self.device)
        self.mask_transformer.eval()
        self.vq_model.eval()
        if args.is_train:
            self.logger = SummaryWriter(args.log_dir)

    # def forward(self, batch_data):
    #     conds, motion, m_lens = batch_data
    #     motion = motion.detach().float().to(self.device)
    #     m_lens = m_lens.detach().long().to(self.device)
    #     with torch.no_grad():
    #         code_idx, _ = self.vq_model.encode(motion)
    #     m_lens = m_lens // 4
    #     conds = conds.to(self.device).float() if torch.is_tensor(conds) else conds
    #     mids = self.mask_transformer.generate(conds, m_lens, timesteps=10, cond_scale=4)
    #     if mids.shape == code_idx[..., 0].shape:
    #         code_idx[..., 0] = mids

    #     ce_loss, _, acc = self.res_transformer(code_idx, conds, m_lens)
    #     return ce_loss, acc
    def forward(self, batch_data, global_iter=None, total_iters=None):
        conds, motion, m_lens = batch_data
        motion = motion.detach().float().to(self.device)
        m_lens = m_lens.detach().long().to(self.device)

        with torch.no_grad():
            code_idx, _ = self.vq_model.encode(motion)   # (B, N_token, Q)

        B, N_token, _ = code_idx.shape

        # token-length: downsample x4, then clamp to actual token length
        m_lens_token = (m_lens // 4).clamp(min=1, max=N_token)

        conds_in = conds.to(self.device).float() if torch.is_tensor(conds) else conds

        with torch.no_grad():
            mids = self.mask_transformer.generate(
                conds_in, m_lens_token,
                timesteps=10, cond_scale=4
            )  # (B, seq_len), pad = -1

        pad_id = self.res_transformer.pad_id

        # align length to N_token
        if mids.shape[1] > N_token:
            mids = mids[:, :N_token]
        elif mids.shape[1] < N_token:
            pad = torch.full((B, N_token - mids.shape[1]), pad_id, device=mids.device, dtype=mids.dtype)
            mids = torch.cat([mids, pad], dim=1)

        # convert -1 pad to pad_id
        mids = torch.where(mids < 0, torch.full_like(mids, pad_id), mids)

        # (可选但推荐) 退火混合：前期用 GT 稳定，后期更多 pred
        if global_iter is not None and total_iters is not None:
            p_pred = min(1.0, global_iter / (0.5 * total_iters))
            use_pred = (torch.rand(B, 1, device=self.device) < p_pred)
            z0 = torch.where(use_pred, mids, code_idx[..., 0])
        else:
            z0 = mids

        code_idx = code_idx.clone()
        code_idx[..., 0] = z0

        ce_loss, _, acc = self.res_transformer(code_idx, conds, m_lens_token)
        return ce_loss, acc



    def update(self, batch_data, global_iter, total_iters):
        loss, acc = self.forward(batch_data)
        self.opt_res_transformer.zero_grad()
        loss.backward()
        self.opt_res_transformer.step()
        lr = get_lr(global_iter, self.opt.lr, total_iters=total_iters)
        for pg in self.opt_res_transformer.param_groups:
            pg['lr'] = lr
        return loss.item(), acc, lr

    def save(self, file_name, ep, total_it):
        res_trans_state_dict = self.res_transformer.state_dict()
        clip_weights = [k for k in res_trans_state_dict if k.startswith('clip_model.')]
        for k in clip_weights:
            del res_trans_state_dict[k]
        state = {
            'res_transformer': res_trans_state_dict,
            'opt': self.opt_res_transformer.state_dict(),
            'ep': ep,
            'total_it': total_it,
        }
        torch.save(state, file_name)

    def resume(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        missing_keys, unexpected_keys = self.res_transformer.load_state_dict(
            checkpoint['res_transformer'], strict=False
        )
        assert len(unexpected_keys) == 0
        assert all(k.startswith('clip_model.') for k in missing_keys)
        self.opt_res_transformer.load_state_dict(checkpoint['opt'])
        return checkpoint['ep'], checkpoint['total_it']

    def train(self, train_loader, val_loader, eval_val_loader, eval_wrapper, plot_eval):
        self.opt_res_transformer = optim.AdamW(
            self.res_transformer.parameters(),
            lr=self.opt.lr,
            betas=(0.9, 0.99),
            weight_decay=1e-5
        )

        epoch = 0
        it = 0
        if self.opt.is_continue:
            ckpt = pjoin(self.opt.model_dir, 'latest.tar')
            epoch, it = self.resume(ckpt)
            print(f"Resume from epoch {epoch}, iter {it}")

        total_iters = self.opt.max_epoch * len(train_loader)
        start_time = time.time()
        logs = defaultdict(float)

        best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_res_transformer(
            self.opt.save_root, eval_val_loader, self.res_transformer, self.vq_model, self.mask_transformer, self.logger, epoch,
            best_fid=100, best_div=100,
            best_top1=0, best_top2=0, best_top3=0,
            best_matching=100, eval_wrapper=eval_wrapper,
            plot_func=plot_eval, save_ckpt=False, save_anim=False
        )

        best_loss = 1e9
        best_acc = 0.0

        while epoch < self.opt.max_epoch:
            self.res_transformer.train()
            self.vq_model.eval()
            self.mask_transformer.eval()

            for i, batch in enumerate(train_loader):
                it += 1
                loss, acc, lr = self.update(batch, it,total_iters)
                logs['loss'] += loss
                logs['acc'] += acc
                logs['lr'] += lr

                if it % self.opt.log_every == 0:
                    mean_loss = OrderedDict()
                    for k, v in logs.items():
                        mean = v / self.opt.log_every
                        self.logger.add_scalar(f'Train/{k}', mean, it)
                        mean_loss[k] = mean
                    logs = defaultdict(float)
                    print_current_loss(start_time, it, total_iters, mean_loss, epoch=epoch, inner_iter=i)

                if it % self.opt.save_latest == 0:
                    self.save(pjoin(self.opt.model_dir, 'latest.tar'), epoch, it)

            epoch += 1
            self.save(pjoin(self.opt.model_dir, 'latest.tar'), epoch, it)

            self.res_transformer.eval()
            self.vq_model.eval()
            self.mask_transformer.eval()
            val_loss, val_acc = [], []

            with torch.no_grad():
                for batch in val_loader:
                    l, a = self.forward(batch)
                    val_loss.append(l.item())
                    val_acc.append(a)

            val_loss = np.mean(val_loss)
            val_acc = np.mean(val_acc)
            self.logger.add_scalar('Val/loss', val_loss, epoch)
            self.logger.add_scalar('Val/acc', val_acc, epoch)
            print(f"[Epoch {epoch}] Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

            if val_loss < best_loss:
                self.save(pjoin(self.opt.model_dir, 'net_best_loss.tar'), epoch, it)
                best_loss = val_loss

            if val_acc > best_acc:
                best_acc = val_acc

            best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_res_transformer(
                self.opt.save_root, eval_val_loader, self.res_transformer, self.vq_model, self.mask_transformer, self.logger, epoch,
                best_fid=best_fid, best_div=best_div,
                best_top1=best_top1, best_top2=best_top2, best_top3=best_top3,
                best_matching=best_matching, eval_wrapper=eval_wrapper,
                plot_func=plot_eval, save_ckpt=True,
                save_anim=(epoch % self.opt.eval_every_e == 0)
            )

