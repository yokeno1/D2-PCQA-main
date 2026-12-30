"""MM-PCQA 源模型训练脚本（baseline 配置）。

默认配置对齐 MM-PCQA baseline：
    epochs=30, batch_size=2, Adam(lr=1e-3, wd=1e-4),
    StepLR(step=8, gamma=0.9), L2RankLoss,
    img_length_read=6, patch_length_read=6, npoint=2048。

MOS 在数据集内统一归一化到 0-1，因此源模型与 SFDA 适配使用同一标尺。
"""

import argparse
import os
import random

import numpy as np
import torch
from scipy import stats
from scipy.optimize import curve_fit
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import (
    EVAL_TRANSFORM,
    TRAIN_TRANSFORM,
    MMDataset,
)
from loss import L2RankLoss
from model.evaluator import MM_PCQAnet

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATAINFO_ROOT = os.path.abspath(os.path.join(
    SCRIPT_DIR, '..', 'baseline', 'csvfiles'))
SERVER_MM_ROOT = '/media/vcg8009/Data/xbx/data/mm_pcqa_data'
DATABASE_DIRS = {
    'SJTU': 'sjtu_data_info',
    'WPC': 'wpc_data_info',
    'WPC2.0': 'wpc2.0_data_info',
}
DATABASE_DATA_DIRS = {
    'SJTU': 'sjtu',
    'WPC': 'wpc',
    'WPC2.0': 'wpc2.0',
}


def set_rand_seed(seed=1998):
    print('Random Seed: ', seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def logistic_func(x, b1, b2, b3, b4):
    return b2 + np.divide(b1 - b2, 1 + np.exp(
        np.negative(np.divide(x - b3, np.abs(b4)))))


def fit_function(y_label, y_output):
    beta = [np.max(y_label), np.min(y_label), np.mean(y_output), 0.5]
    popt, _ = curve_fit(logistic_func, y_output, y_label,
                        p0=beta, maxfev=100000000)
    return logistic_func(y_output, *popt)


def default_data_root(database):
    return os.path.join(SERVER_MM_ROOT, DATABASE_DATA_DIRS[database])


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def evaluate(model, loader, device):
    model.eval()
    labels = np.zeros(len(loader.dataset))
    preds = np.zeros(len(loader.dataset))
    with torch.no_grad():
        for i, data in enumerate(tqdm(loader, desc='Evaluate', ncols=100,
                                      leave=False)):
            img = data['image'].to(device)
            pc = data['point'].to(device).float()
            labels[i] = data['gt_label'].item()
            preds[i] = model(img, pc)[0].item()
    try:
        preds = fit_function(labels, preds)
    except Exception as exc:
        print('[warn] logistic fitting failed ({}); using raw predictions.'
              .format(exc))
    if len(labels) < 2:
        return [0.0, 0.0, 0.0,
                float(np.sqrt(((preds - labels) ** 2).mean()))]
    srcc = stats.spearmanr(preds, labels)[0]
    plcc = stats.pearsonr(preds, labels)[0]
    krcc = stats.kendalltau(preds, labels)[0]
    rmse = float(np.sqrt(((preds - labels) ** 2).mean()))
    return [float(srcc), float(plcc), float(krcc), rmse]


def main(config, i_fold):
    for key, value in vars(config).items():
        print(key, ':', value)
    print('-' * 30)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MM_PCQAnet(pretrained_resnet=config.pretrained)
    model = model.to(device)
    if config.multi_gpu:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)

    info_dir = os.path.join(DATAINFO_ROOT, DATABASE_DIRS[config.database])
    train_csv = os.path.join(info_dir, 'train_{}.csv'.format(i_fold))
    test_dir = os.path.join(DATAINFO_ROOT, DATABASE_DIRS[config.target_database])
    test_csv = os.path.join(test_dir, 'test_{}.csv'.format(i_fold))

    data_root = config.data_root or default_data_root(config.database)
    test_data_root = config.test_data_root or default_data_root(
        config.target_database)

    train_set = MMDataset(
        csv_file=train_csv,
        img_root=os.path.join(data_root, 'img'),
        patch_root=os.path.join(data_root, 'patch'),
        img_length_read=config.img_length_read,
        patch_length_read=config.patch_length_read,
        npoint=config.npoint, train=True, seed=config.seed,
        transform=TRAIN_TRANSFORM, max_samples=config.max_samples)
    test_set = MMDataset(
        csv_file=test_csv,
        img_root=os.path.join(test_data_root, 'img'),
        patch_root=os.path.join(test_data_root, 'patch'),
        img_length_read=config.img_length_read,
        patch_length_read=config.eval_patch_length,
        npoint=config.npoint, train=False, seed=config.seed,
        transform=EVAL_TRANSFORM, max_samples=config.max_samples)

    train_loader = DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, drop_last=True)
    test_loader = DataLoader(
        test_set, batch_size=1, shuffle=False,
        num_workers=config.num_workers)

    if config.loss == 'l2rank':
        criterion = L2RankLoss().to(device)
    else:
        criterion = torch.nn.MSELoss().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr,
        weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.decay_interval,
        gamma=config.decay_ratio)

    os.makedirs(config.save_path, exist_ok=True)
    best = [-1.0, 0.0, 0.0, 0.0]
    for epoch in range(config.epochs):
        model.train()
        total_loss, count = 0.0, 0
        pbar = tqdm(train_loader, desc='Epoch {}'.format(epoch), ncols=100)
        for data in pbar:
            img = data['image'].to(device)
            pc = data['point'].to(device).float()
            mos = data['gt_label'].to(device).float().view(-1)
            score, _ = model(img, pc)
            loss = criterion(score, mos)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * img.size(0)
            count += img.size(0)
            pbar.set_postfix(loss='{:.4f}'.format(loss.item()))
        pbar.close()
        scheduler.step()
        print('Epoch {} averaged training loss: {:.4f}'.format(
            epoch + 1, total_loss / max(count, 1)), flush=True)

        if (epoch + 1) % config.eval_interval == 0 or epoch + 1 == config.epochs:
            metrics = evaluate(model, test_loader, device)
            print('SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, RMSE: {:.4f}'
                  .format(*metrics), flush=True)
            if metrics[0] > best[0]:
                best = metrics
                ckpt = os.path.join(
                    config.save_path,
                    '{}_fold_{}_best.pth'.format(config.database, i_fold))
                torch.save(_unwrap(model).state_dict(), ckpt)
                print('Saving best model to', ckpt)
    return best


def build_argparser():
    parser = argparse.ArgumentParser(description='Train MM-PCQA source model')
    parser.add_argument('--database', type=str, default='WPC')
    parser.add_argument('--target_database', type=str, default='SJTU')
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--test_data_root', type=str, default=None)
    parser.add_argument('--save_path', type=str,
                        default=os.path.join(
                            SCRIPT_DIR, 'trained_ckpt', 'source_model'))
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--multi_gpu', action='store_true', default=False)
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=[0])
    parser.add_argument('--seed', type=int, default=1998)

    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--decay_interval', type=int, default=8)
    parser.add_argument('--decay_ratio', type=float, default=0.9)
    parser.add_argument('--loss', type=str, default='l2rank',
                        choices=['l2rank', 'mse'])
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--no_pretrained', dest='pretrained',
                        action='store_false')

    parser.add_argument('--img_length_read', type=int, default=6)
    parser.add_argument('--patch_length_read', type=int, default=6)
    parser.add_argument('--eval_patch_length', type=int, default=6)
    parser.add_argument('--npoint', type=int, default=2048)
    parser.add_argument('--eval_interval', type=int, default=1)
    parser.add_argument('--k_fold', type=int, default=1)
    return parser


if __name__ == '__main__':
    config = build_argparser().parse_args()
    set_rand_seed(config.seed)
    results = np.empty(shape=[0, 4])
    for i_fold in range(1, config.k_fold + 1):
        best = main(config, i_fold)
        print('The best training result SRCC: {:.4f}, PLCC: {:.4f}, '
              'KRCC: {:.4f}, and RMSE: {:.4f}'.format(*best))
        results = np.concatenate((results, np.array([best])), axis=0)
    print('The mean best result:', np.mean(results, axis=0))
    print('The median best result:', np.median(results, axis=0))
