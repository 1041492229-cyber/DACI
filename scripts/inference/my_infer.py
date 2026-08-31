import os
import paddle
from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_version, check_config
import glob


class ManchuInferrer:
    def __init__(self, config_path, weight_path, device='gpu'):
        # 1. 加载配置
        self.cfg = load_config(config_path)
        self.cfg.weights = weight_path

        # 2. 设置设备
        paddle.set_device(device)

        # 3. 环境检查
        check_config(self.cfg)
        check_version()

        # 4. 初始化 Trainer 并加载权重
        self.trainer = Trainer(self.cfg, mode='test')
        self.trainer.load_weights(self.cfg.weights)

    def _get_image_list(self, input_path):
        """解析输入路径，返回图片列表"""
        if os.path.isfile(input_path):
            return [input_path]

        if os.path.isdir(input_path):
            exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPEG', '*.PNG']
            images = []
            for ext in exts:
                images.extend(glob.glob(os.path.join(input_path, ext)))
            return images

        return []

    def infer(self, input_path, output_dir='infer_output', threshold=0.5):
        """
        执行推理
        :param input_path: 图片路径或文件夹路径
        :param output_dir: 保存结果的目录
        :param threshold: 可视化阈值
        """
        images = self._get_image_list(input_path)
        if not images:
            print(f"Error: No images found in {input_path}")
            return

        print(f"Found {len(images)} images. Starting inference...")

        # 调用 PaddleDetection 原生预测接口
        self.trainer.predict(
            images,
            draw_threshold=threshold,
            output_dir=output_dir,
            save_results=True,
            visualize=True
        )
        print(f"Inference finished. Results saved to {output_dir}")


if __name__ == '__main__':
    # 配置参数
    CONFIG = 'configs/manchu_faster_rcnn.yml'
    WEIGHTS = 'output/best_model/model.pdparams'

    # 初始化推理器
    inferrer = ManchuInferrer(CONFIG, WEIGHTS)

    # 场景 1: 推理单个文件
    # inferrer.infer('./dataset/manchu/JPEGImages/Manchu__0000.jpg')

    # 场景 2: 推理整个文件夹
    inferrer.infer('./dataset/manchu/yaozhan_country/')