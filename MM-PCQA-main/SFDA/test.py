"""MM-PCQA 测试脚本：支持 baseline / 源模型 / SFDA 适配后模型。"""

import argparse
import os

import numpy as np
import torch
from scipy import stats
from scipy.optimize import curve_fit
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import EVAL_TRANSFORM, MMDataset
from model.evaluator import MM_PCQAnet, load_legacy_state_dict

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


def default_data_root(database):
    return os.path.join(SERVER_MM_ROOT, DATABASE_DATA_DIRS[database])


def logistic_func(x, b1, b2, b3, b4):
    return b2 + np.divide(b1 - b2, 1 + np.exp(
        np.negative(np.divide(x - b3, np.abs(b4)))))


def fit_function(y_label, y_output):
    beta = [np.max(y_label), np.min(y_label), np.mean(y_output), 0.5]
    popt, _ = curve_fit(logistic_func, y_output, y_label,
                        p0=beta, maxfev=100000000)
    return logistic_func(y_output, *popt)


def load_model(ckpt, device):
    model = MM_PCQAnet(pretrained_resnet=False)
    state = torch.load(ckpt, map_location='cpu')
    if isinstance(state, dict):
        if 'state_dict' in state:
            state = state['state_dict']
        elif 'model' in state:
            state = state['model']
    missing, unexpected = load_legacy_state_dict(model, state)
    if missing:
        print('[warn] missing keys: {} {} ...'.format(
            len(missing), missing[:5]))
    if unexpected:
        print('[warn] unexpected keys: {} {} ...'.format(
            len(unexpected), unexpected[:5]))
    return model.to(device)


def main(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    info_dir = os.path.join(DATAINFO_ROOT, DATABASE_DIRS[config.database])
    test_csv = os.path.join(info_dir, 'test_{}.csv'.format(config.fold))
    data_root = config.data_root or default_data_root(config.database)

    test_set = MMDataset(
        csv_file=test_csv,
        img_root=os.path.join(data_root, 'img'),
        patch_root=os.path.join(data_root, 'patch'),
        img_length_read=config.img_length_read,
        patch_length_read=config.patch_length_read,
        npoint=config.npoint, train=False, seed=config.seed,
        transform=EVAL_TRANSFORM, max_samples=config.max_samples)
    test_loader = DataLoader(
        test_set, batch_size=1, shuffle=False,
        num_workers=config.num_workers)

    model = load_model(config.ckpt, device)
    model.eval()

    labels = np.zeros(len(test_set))
    preds = np.zeros(len(test_set))
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader, desc='Test', ncols=100)):
            img = data['image'].to(device)
            pc = data['point'].to(device).float()
            labels[i] = data['gt_label'].item()
            preds[i] = model(img, pc)[0].item()

    try:
        preds_fit = fit_function(labels, preds)
    except Exception as exc:
        print('[warn] logistic fitting failed ({}); using raw predictions.'
              .format(exc))
        preds_fit = preds
    if len(labels) < 2:
        srcc = plcc = krcc = 0.0
        rmse = float(np.sqrt(((preds_fit - labels) ** 2).mean()))
        print('SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, RMSE: {:.4f}'
              .format(srcc, plcc, krcc, rmse))
        return [srcc, plcc, krcc, rmse]
    srcc = stats.spearmanr(preds_fit, labels)[0]
    plcc = stats.pearsonr(preds_fit, labels)[0]
    krcc = stats.kendalltau(preds_fit, labels)[0]
    rmse = float(np.sqrt(((preds_fit - labels) ** 2).mean()))
    print('SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, RMSE: {:.4f}'
          .format(srcc, plcc, krcc, rmse))
    return [float(srcc), float(plcc), float(krcc), rmse]


def build_argparser():
    parser = argparse.ArgumentParser(description='Test MM-PCQA model')
    parser.add_argument('--database', type=str, default='SJTU')
    parser.add_argument('--fold', type=int, default=1)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--seed', type=int, default=1998)
    parser.add_argument('--img_length_read', type=int, default=6)
    parser.add_argument('--patch_length_read', type=int, default=6)
    parser.add_argument('--npoint', type=int, default=2048)
    return parser


if __name__ == '__main__':
    main(build_argparser().parse_args())
