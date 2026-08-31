import os
import sys
import shutil
import warnings
import io
import logging

# ================= 1. 系统环境预设 (必须在 import paddle 前) =================
# 强制标准输出使用 UTF-8，解决 Windows 终端中文乱码
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 屏蔽底层冗余日志与 CUDNN 版本检查警告
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['FLAGS_cudnn_skip_version_check'] = '1'

# 忽略 Python 警告
warnings.filterwarnings('ignore')

# 深度静默：通过 logging 模块直接屏蔽所有名为 'paddle' 的日志
logging.getLogger('paddle').setLevel(logging.ERROR)

import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import defaultdict

# 尝试引入进度条库
try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

import paddle
from ppdet.core.workspace import load_config, merge_config, create
from ppdet.engine import Trainer


# ================= 2. 核心评估类 =================
class ManchuEvaluator:
    def __init__(self, config_path, weights_path, dataset_dir, output_dir='infer_output'):
        self.config_path = config_path
        self.weights_path = weights_path
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir

        # 1. 自动重置输出文件夹
        self._reset_output_dir()

        # 2. 加载配置与模型
        self.cfg = load_config(self.config_path)
        self.cfg.weights = self.weights_path

        # 初始化 Trainer
        self.trainer = Trainer(self.cfg, mode='test')
        self.trainer.load_weights(self.cfg.weights)

        # 3. 动态属性补丁 (防止 PaddleDetection 内部 DataLoader 报错)
        self._apply_trainer_patch()

    def _reset_output_dir(self):
        """清空并重建输出目录"""
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)
        os.makedirs(self.output_dir)

    def _apply_trainer_patch(self):
        """给 Dataset 类挂上补丁以支持动态属性访问"""

        def fallback_getattr(instance, name):
            if 'epoch' in name or 'scheduler' in name:
                return 0
            raise AttributeError(f"'{instance.__class__.__name__}' object has no attribute '{name}'")

        # 针对当前实例的 dataset 类进行动态补丁
        self.trainer.dataset.__class__.__getattr__ = fallback_getattr

    @staticmethod
    def compute_iou(box1, box2):
        """计算 IoU"""
        x1, y1, x2, y2 = box1
        gx1, gy1, gx2, gy2 = box2
        inter_x1, inter_y1 = max(x1, gx1), max(y1, gy1)
        inter_x2, inter_y2 = min(x2, gx2), min(y2, gy2)
        inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        union_area = (x2 - x1) * (y2 - y1) + (gx2 - gx1) * (gy2 - gy1) - inter_area
        return inter_area / union_area if union_area > 0 else 0

    def run_eval(self, val_list='val_list.txt', label_list='labels.txt', conf_thresh=0.5, iou_thresh=0.5):
        # 1. 解析标签
        with open(os.path.join(self.dataset_dir, label_list), 'r', encoding='utf-8') as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
        id_to_name = {idx: name for idx, name in enumerate(labels)}
        name_to_id = {name: idx for idx, name in enumerate(labels)}

        # 2. 解析验证列表与 XML 标注 (GT)
        img_paths, gt_dict = [], defaultdict(list)
        with open(os.path.join(self.dataset_dir, val_list), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2: continue
                img_p = os.path.join(self.dataset_dir, parts[0])
                xml_p = os.path.join(self.dataset_dir, parts[1])
                img_paths.append(img_p)

                root = ET.parse(xml_p).getroot()
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    if name in name_to_id:
                        box = obj.find('bndbox')
                        gt_dict[img_p].append([
                            name_to_id[name],
                            float(box.find('xmin').text), float(box.find('ymin').text),
                            float(box.find('xmax').text), float(box.find('ymax').text)
                        ])

        # 3. 执行推理 (增加进度条)
        self.trainer.dataset.set_images(img_paths)
        self.trainer.model.eval()
        data_loader = create('TestReader')(self.trainer.dataset, 0)

        pred_dict = defaultdict(list)
        img_idx = 0

        print(f">> 开始推理 (共 {len(img_paths)} 张图片):")
        with paddle.no_grad():
            for data in tqdm(data_loader, desc="Inference", unit="batch", leave=False):
                outs = self.trainer.model(data)
                bboxes = outs['bbox'].numpy()
                bbox_nums = outs['bbox_num'].numpy()

                start = 0
                for num in bbox_nums:
                    if img_idx >= len(img_paths): break
                    curr_path = img_paths[img_idx]
                    if num > 0:
                        for box in bboxes[start: start + num]:
                            cid, score, x1, y1, x2, y2 = box
                            if score >= conf_thresh:
                                pred_dict[curr_path].append([int(cid), score, x1, y1, x2, y2])
                    start += num
                    img_idx += 1

        # 4. 指标计算与报告
        self._report(img_paths, gt_dict, pred_dict, id_to_name, iou_thresh, conf_thresh)

    def _report(self, img_paths, gt_dict, pred_dict, id_to_name, iou_thresh, conf_thresh):
        metrics = {cid: {'TP': 0, 'FP': 0, 'FN': 0} for cid in id_to_name.keys()}

        for p in img_paths:
            gts = gt_dict[p]
            preds = sorted(pred_dict.get(p, []), key=lambda x: x[1], reverse=True)
            matched_gt = set()

            for pr in preds:
                pcid, _, px1, py1, px2, py2 = pr
                best_iou, best_idx = 0, -1
                for idx, gt in enumerate(gts):
                    gcid, gx1, gy1, gx2, gy2 = gt
                    if gcid == pcid and idx not in matched_gt:
                        iou = self.compute_iou([px1, py1, px2, py2], [gx1, gy1, gx2, gy2])
                        if iou > best_iou:
                            best_iou, best_idx = iou, idx

                if best_iou >= iou_thresh:
                    metrics[pcid]['TP'] += 1
                    matched_gt.add(best_idx)
                else:
                    metrics[pcid]['FP'] += 1

            for idx, gt in enumerate(gts):
                if idx not in matched_gt:
                    metrics[gt[0]]['FN'] += 1

        # 打印美化后的评估报告
        print("\n" + "=" * 75)
        print(f"{'MANCHU ARCHITECTURE DETECTION REPORT (IoU=' + str(iou_thresh) + ')':^75}")
        print("=" * 75)
        print(f"{'Class Name':<40} | {'Prec.':<8} | {'Rec.':<8} | {'F1':<8}")
        print("-" * 75)

        report_rows = []
        t_tp, t_fp, t_fn = 0, 0, 0
        for cid, name in id_to_name.items():
            tp, fp, fn = metrics[cid]['TP'], metrics[cid]['FP'], metrics[cid]['FN']
            t_tp += tp;
            t_fp += fp;
            t_fn += fn
            p = tp / (tp + fp) if tp + fp > 0 else 0
            r = tp / (tp + fn) if tp + fn > 0 else 0
            f1 = 2 * p * r / (p + r) if p + r > 0 else 0
            report_rows.append((name, p, r, f1))
            print(f"{name:<40} | {p:.4f}   | {r:.4f}   | {f1:.4f}")

        ap = t_tp / (t_tp + t_fp) if t_tp + t_fp > 0 else 0
        ar = t_tp / (t_tp + t_fn) if t_tp + t_fn > 0 else 0
        af1 = 2 * ap * ar / (ap + ar) if ap + ar > 0 else 0
        print("-" * 75)
        print(f"{'OVERALL (Micro Average)':<40} | {ap:.4f}   | {ar:.4f}   | {af1:.4f}")
        print("=" * 75 + "\n")

        self._plot(report_rows, (ap, ar, af1))

    def _plot(self, rows, overall):
        # 设置绘图字体 (Windows 常用黑体)
        try:
            mpl.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'sans-serif']
            mpl.rcParams['axes.unicode_minus'] = False
        except:
            pass

        names = [r[0] for r in rows] + ['Overall']
        ps = [r[1] for r in rows] + [overall[0]]
        rs = [r[2] for r in rows] + [overall[1]]
        f1s = [r[3] for r in rows] + [overall[2]]

        x = np.arange(len(names))
        plt.figure(figsize=(14, 7))
        w = 0.25
        plt.bar(x - w, ps, w, label='Precision', color='#4c72b0')
        plt.bar(x, rs, w, label='Recall', color='#dd8452')
        plt.bar(x + w, f1s, w, label='F1-Score', color='#55a868')

        plt.xticks(x, names, rotation=25, ha='right')
        plt.ylabel('Score')
        plt.title('Manchu Architecture Detection Performance')
        plt.ylim(0, 1.1)
        plt.legend()
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, 'eval_chart.png')
        plt.savefig(save_path, dpi=300)
        print(f">> 评估图表已保存至: {save_path}")


# ================= 3. 执行入口 =================
if __name__ == '__main__':
    # 路径配置
    evaluator = ManchuEvaluator(
        config_path='configs/manchu_faster_rcnn.yml',
        weights_path='output/best_model/best_model.pdparams',
        dataset_dir='dataset/manchu',
        output_dir='infer_output'
    )

    # 启动评估
    evaluator.run_eval(
        val_list='val_list.txt',
        label_list='labels.txt',
        conf_thresh=0.5,
        iou_thresh=0.5
    )