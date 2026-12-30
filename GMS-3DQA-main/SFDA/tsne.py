import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import random
import time
from scipy import stats
from scipy.optimize import curve_fit
from loss import L2RankLoss
from model.for_test import GMS_3DQA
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

    if config.model_type == 'swin':
        model = GMS_3DQA(checkpoint=config.load_path)
    else:
        model = GMS_3DQA(pretrained=False)

    if config.multi_gpu:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)
        model = model.to(device)
    else:
        model = model.to(device)

    # database configuration

    if config.database == 'SJTU':
        train_filename_list = 'datainfo/sjtu_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'datainfo/sjtu_data_info/total.csv'
    elif config.database == 'WPC':
        train_filename_list = 'datainfo/wpc_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'datainfo/wpc_data_info/total.csv'
    elif config.database == 'WPC2.0':
        train_filename_list = 'csvfiles/wpc2.0_data_info/train_' + str(i_fold) + '.csv'
        test_filename_list = 'csvfiles/wpc2.0_data_info/test_' + str(i_fold) + '.csv'
    elif config.database == 'SJTU_mesh':
        train_filename_list = r'D:\PCQA\data\sjtu-mesh\train.csv'
        test_filename_list = r'D:\PCQA\data\sjtu-mesh\test.csv'

    # datainfo = os.path.join('datainfo',config.database,config.database + '_datainfo_' + str(i_fold) + '.csv')
    # datainfo = os.path.join('datainfo', 'train' + '.csv')
    images_dir = config.images_dir
    print('using train datainfo: ' + train_filename_list)

    if config.loss == 'l2':
        criterion = L2RankLoss().to(device)
        print('Using l2rank loss')
    else:
        criterion = nn.MSELoss().to(device)

    # dataloader configuration
    # trainset = QMM_Dataset(csv_file=train_filename_list, data_prefix=images_dir, img_length_read=config.img_length_read)
    testset = QMM_Dataset(csv_file=test_filename_list, data_prefix=images_dir, img_length_read=config.img_length_read)
    # train_loader = torch.utils.data.DataLoader(trainset, batch_size=config.train_batch_size, shuffle=True,
    #                                            num_workers=config.num_workers)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=config.num_workers)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=0.0000001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.decay_interval, gamma=config.decay_ratio)

    best_test_criterion = -1  # accuracy
    best_test = []
    # print('Starting training:')
    pbar = tqdm(total=len(test_loader) * config.epochs)
    for epoch in range(config.epochs):


        model.load_state_dict(torch.load(r"D:\PCQA\GMS-3DQA-main\trained_ckpt\SJTU_fold_3_best.pth"))
        start = time.time()
        feature = []
        with torch.no_grad():
            model.eval()
            label = np.zeros([len(testset)])
            y_pred = np.zeros([len(testset)])
            with open('feat.csv', 'w') as f:

                for i, data in enumerate(test_loader):
                    pbar.update()
                    image = data['image'].to(device)
                    label[i] = data['gt_label'].item()
                    feat1, feat, outputs = model(image)
                    # print(feat1.shape)
                    # print(feat.shape)
                    feat1 = feat1.cpu().numpy()
                    features_reshaped = feat1.reshape(1,-1)
                    # print(features_reshaped)
                    feature.append(features_reshaped)

                    #
                    # csv_write = csv.writer(f)
                    # csv_write.writerow([data['name'],feat1,feat,outputs])

                    y_pred[i] = outputs.item()

                y_pred = fit_function(label, y_pred)
                test_PLCC = stats.pearsonr(y_pred, label)[0]
                test_SRCC = stats.spearmanr(y_pred, label)[0]
                test_KRCC = stats.kendalltau(y_pred, label)[0]
                test_RMSE = np.sqrt(((y_pred - label) ** 2).mean())
            end = time.time()
            # 使用 t-SNE 将特征降到 2 维

            tsne = TSNE(n_components=2, random_state=42)

            feature = np.concatenate(feature)
            from sklearn import preprocessing
            features_tsne = tsne.fit_transform(feature)
            scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))
            features_tsne = scaler.fit_transform(features_tsne)
            print(features_tsne.shape)
            # 绘制结果


            # fig.add_subplot(projection='3d')
            # plt.scatter(features_tsne[:, 0], features_tsne[:, 1], c=label)
            shapes = ['o', '^','v', ',','.', '<','>', 's','p']  # 圆形和三角形
            y = label
            min_mos = np.min(y)
            max_mos = np.max(y)
            mos_norm = (y - min_mos) / (max_mos - min_mos)  # 归一化MOS分数到[0, 1]
            colors = plt.cm.viridis(mos_norm)
            plt.figure(figsize=(8, 8))
            for i in range(740):
                # 根据模型标签选择形状
                # if i % 42 == 0:
                #     shape = shapes[i // 42]
                shape = shapes[ 1]
                plt.scatter(features_tsne[i, 0], features_tsne[i, 1],
                            c=colors[i], marker=shape)
            # for i in range(378):
            #                 # 根据模型标签选择形状
            #                 # if i % 42 == 0:
            #                 #     shape = shapes[i // 42]
            #                 shape = shapes[i % 6 ]
            #                 plt.scatter(features_tsne[i, 0], features_tsne[i, 1],
            #                             c=colors[i], marker=shape)

            plt.legend()
            plt.title('t-SNE visualization with different shapes and colors')
            plt.show()


            print('Epoch %d testing time cost: %.4f seconds' % (epoch + 1, end - start))
            if test_SRCC > best_test_criterion:
                print("Update best model using best_test_criterion in epoch {}".format(epoch + 1), flush=True)
                print('Updataed SRCC: {:.4f}, PLCC: {:.4f}, KRCC: {:.4f}, and RMSE: {:.4f}'.format(test_SRCC, test_PLCC,
                                                                                                   test_KRCC,
                                                                                                   test_RMSE),
                      flush=True)
                best_test_criterion = test_SRCC
                best_test = [test_SRCC, test_PLCC, test_KRCC, test_RMSE]


                # print('Saving model...')
                # if not os.path.exists(config.ckpt_path):
                #     os.makedirs(config.ckpt_path)
                # torch.save(model.state_dict(),
                #            os.path.join(config.ckpt_path, config.database + '_fold_' + str(i_fold) + '_best.pth'))
                # print('Saving model to',
                #       os.path.join(config.ckpt_path, config.database + '_fold_' + str(i_fold) + '_best.pth'))
    return best_test


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # input parameters
    parser.add_argument('--database', type=str, default='WPC')
    parser.add_argument('--model_type', type=str, default='swin')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--images_dir', type=str, default=r'D:\PCQA\data\wpc\img_6')
    parser.add_argument('--multi_gpu', action='store_true', default=False)
    parser.add_argument('--gpu_ids', type=list, default=0)
    parser.add_argument('--ckpt_path', type=str, default='trained_ckpt')
    parser.add_argument('--load_path', type=str, default='checkpoint/swin_tiny_patch4_window7_224_22k.pth')

    # training parameters
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--loss', type=str, default='l2')
    parser.add_argument('--decay_ratio', type=float, default=0.9)
    parser.add_argument('--decay_interval', type=float, default=5)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--train_batch_size', type=int, default=4)
    parser.add_argument('--k_fold', type=int, default=1)
    parser.add_argument('--img_length_read', type=int, default=6)

    config = parser.parse_args()
    # set_rand_seed(seed=2023)
    results = np.empty(shape=[0, 4])
    for i_fold in range(1, config.k_fold + 1):
        best_test = main(config, 3)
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
