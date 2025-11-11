#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import os
from yolox.exp import Exp as MyExp

class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        
        # ===== モデル設定 (YOLOX-S) =====
        self.depth = 0.33
        self.width = 0.50
        
        # ===== クラス設定 =====
        self.num_classes = 13  # VeilMind UI要素13クラス
        
        # ===== 入力設定 =====
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.multiscale_range = 5  # 640±5*32 = [480, 800]
        
        # ===== 学習設定 =====
        self.max_epoch = 100
        self.data_num_workers = 8  # L4 GPU最適化
        self.eval_interval = 5
        self.print_interval = 10
        
        # 学習率
        self.warmup_epochs = 5
        self.warmup_lr = 0.0001
        self.scheduler = "yoloxwarmcos"
        self.basic_lr_per_img = 0.01 / 64.0
        self.min_lr_ratio = 0.05
        
        # Augmentation無効化期間
        self.no_aug_epochs = 15
        
        # 正則化
        self.weight_decay = 5e-4
        self.momentum = 0.9
        
        # ===== Data Augmentation =====
        self.mosaic_prob = 1.0
        self.mixup_prob = 1.0
        self.hsv_prob = 1.0
        self.flip_prob = 0.5
        
        # ===== データセット設定 =====
        self.data_dir = "/content/dataset"
        self.train_ann = "instances_train.json"  # ファイル名のみ（YOLOXが自動的に"annotations/"を追加）
        self.val_ann = "instances_val.json"
        
        # ===== バッチサイズ（L4 GPU最適化） =====
        self.batch_size = 32
        
        # ===== 評価設定 =====
        self.test_conf = 0.01
        self.nmsthre = 0.65
    
    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        """
        データセットを取得する関数
        """
        from yolox.data import COCODataset, TrainTransform
        
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="train/images",
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob
            ),
            cache=cache,
            cache_type=cache_type
        )
    
    def get_eval_dataset(self, **kwargs):
        """
        評価用データセットを取得する関数
        """
        from yolox.data import COCODataset, ValTransform
        
        testdev = kwargs.get("testdev", False)
        legacy = kwargs.get("legacy", False)
        
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else "image_info_test-dev2017.json",
            name="val/images",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy)
        )
