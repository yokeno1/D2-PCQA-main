"""统一的 3DTA-SFDA 模型入口。"""

import argparse

from .model_3dta import Pct_3DTA, load_legacy_state_dict


def default_model_args(point_num=1024, dropout=0.5):
    return argparse.Namespace(point_num=point_num, dropout=dropout)


__all__ = ['Pct_3DTA', 'load_legacy_state_dict', 'default_model_args']
