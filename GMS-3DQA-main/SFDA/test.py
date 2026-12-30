import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import random
import time
from scipy import stats
from scipy.optimize import curve_fit
from model.evaluator import GMS_3DQA
from data.datasets import QMM_Dataset
from tqdm import tqdm
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

torch.cuda.set_per_process_memory_fraction(1.0, 0)


def set_rand_seed(seed=1998):
    print("Random Seed: ", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def logistic_func(X, bayta1, bayta2, bayta3, bayta4):
    logisticPart = 1 + np.exp(np.negative(np.divide(X - bayta3, np.abs(bayta4))))
    yhat = bayta2 + np.divide(bayta1 - bayta2, logisticPart)
    return yhat


def fit_function(y_label, y_output):
    beta = [np.max(y_label), np.min(y_label), np.mean(y_output), 0.5]
    popt, _ = curve_fit(logistic_func, y_output, \
                        y_label, p0=beta, maxfev=100000000)
    y_output_logistic = logistic_func(y_output, *popt)

    return y_output_logistic

def main(config, i_fold):
    config_dict = vars(config)
    for key in config_dict:
        print(key, ':', config_dict[key])

    print('-' * 30)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GMS_3DQA(pretrained=False)
    model.load_state_dict(torch.load(f"GMS-3DQA-main/SFDA/trained_ckpt/source_model/{config.source_database}_fold_1_best.pth"))

    if config.multi_gpu:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)
        model = model.to(device)
    else:
        model = model.to(device)

    # database configuration

    if config.target_database == 'SJTU':
        train_filename_list = 'GMS-3DQA-main/baseline/datainfo/sjtu_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'GMS-3DQA-main/baseline/datainfo/sjtu_data_info/test_' + str(i_fold) + '.csv'
        # test_filename_list = 'GMS-3DQA-main/baseline/datainfo/sjtu_data_info/total.csv'
    elif config.target_database == 'WPC':
        train_filename_list = 'GMS-3DQA-main/baseline/datainfo/wpc_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'GMS-3DQA-main/baseline/datainfo/wpc_data_info/test_' + str(i_fold) + '.csv'
        # test_filename_list = 'GMS-3DQA-main/baseline/datainfo/wpc_data_info/total.csv'
    elif config.target_database == 'WPC2.0':
        train_filename_list = 'GMS-3DQA-main/baseline/datainfo/wpc2.0_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'GMS-3DQA-main/baseline/datainfo/wpc2.0_data_info/test_' + str(i_fold) + '.csv'


    # datainfo = os.path.join('datainfo',config.database,config.database + '_datainfo_' + str(i_fold) + '.csv')
    # datainfo = os.path.join('datainfo', 'train' + '.csv')
    images_dir = config.images_dir
    print('using test datainfo: ' + test_filename_list)

    # dataloader configuration
    testset = QMM_Dataset(csv_file=test_filename_list, data_prefix=images_dir, img_length_read=config.img_length_read)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)


    # do validation
    feature = []

    with torch.no_grad():
        model.eval()
        label = np.zeros([len(testset)])
        y_pred = np.zeros([len(testset)])

        with open('feat.csv', 'w', newline='') as f:
            csv_write = csv.writer(f)

            # tqdm 显示测试进度
            progress_bar = tqdm(
                test_loader,
                total=len(test_loader),
                desc=f"Testing {config.target_database}",
                unit="sample",
                ncols=100
            )

            for i, data in enumerate(progress_bar):
                image = data['image'].to(device)
                label[i] = data['gt_label'].item()
                # print(image.shape)

                score, feat1 = model(image)

                feat1 = feat1.cpu().numpy()
                features_reshaped = feat1.reshape(1, -1)
                feature.append(features_reshaped)

                csv_write.writerow([data['name'], feat1, score.item()])
                y_pred[i] = score.item()

                # 实时显示当前预测分数
                progress_bar.set_postfix(
                    score=f"{score.item():.4f}"
                )

        # 计算评价指标
        y_pred = fit_function(label, y_pred)

        test_PLCC = stats.pearsonr(y_pred, label)[0]
        test_SRCC = stats.spearmanr(y_pred, label)[0]
        test_KRCC = stats.kendalltau(y_pred, label)[0]
        test_RMSE = np.sqrt(((y_pred - label) ** 2).mean())

        # t-SNE 特征可视化
        # feature = np.concatenate(feature)
        # tsne = TSNE(n_components=1, random_state=42)
        # features_tsne = tsne.fit_transform(feature)

        # plt.figure(figsize=(8, 6))
        # plt.scatter(features_tsne[:, 0], y_pred, cmap='viridis')
        # plt.title("t-SNE Visualization")
        # plt.xlabel("Dimension 1")
        # plt.ylabel("Predicted Score")
        # plt.show()

        print(
            'Updated SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, RMSE: {:.4f}'.format(
                test_SRCC, test_PLCC, test_KRCC, test_RMSE
            ),
            flush=True
        )

        best_test = [test_SRCC, test_PLCC, test_KRCC, test_RMSE]

    return best_test


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # input parameters
    parser.add_argument('--source_database', type=str, default='WPC')
    parser.add_argument('--target_database', type=str, default='SJTU')
    parser.add_argument('--model_type', type=str, default='swin')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--images_dir', type=str, default=r'/mnt/f/xbx/data/sjtu/img_6')
    parser.add_argument('--multi_gpu', action='store_true', default=False)
    parser.add_argument('--gpu_ids', type=list, default=0)
    parser.add_argument('--ckpt_path', type=str, default='trained_ckpt')

    parser.add_argument('--loss', type=str, default='l2')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--k_fold', type=int, default=1)
    parser.add_argument('--img_length_read', type=int, default=6)

    config = parser.parse_args()
    set_rand_seed(seed=2023)
    results = np.empty(shape=[0, 4])
    for i_fold in range(1, config.k_fold + 1):
        best_test = main(config, 1)
        print(
            '--------------------------------------------The {}-th Fold-----------------------------------------'.format(
                i_fold))
        print('Training completed.')
        print('The best training result SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, and RMSE: {:.4f}'.format( \
            best_test[0], best_test[1], best_test[2], best_test[3]))
        results = np.concatenate((results, np.array([best_test])), axis=0)
        print('-------------------------------------------------------------------------------------------------------')
        print('-------------------------------------------------------------------------------------------------------')

    print('==============================done==============================================')
    print('The mean best result:', np.mean(results, axis=0))
    print('The median best result:', np.median(results, axis=0))
