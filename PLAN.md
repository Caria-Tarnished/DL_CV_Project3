# 车牌识别系统开发计划

### 1. 任务目标与技术选型

- **主要目标**: 基于 `CarDatabase` 数据集，开发一个端到端的车牌识别系统，能够从图片中检测车牌位置（支持倾斜）并识别其文本内容。
- **技术路线**: 采用两阶段方法，兼顾准确率与开发效率。
  1.  **车牌检测**: 使用 **YOLOv8** (Ultralytics) 进行目标检测。优先采用**水平外接矩形**的检测方案，此方案实现简单、速度快。如果精度不理想，再升级为 **OBB (Oriented Bounding Box)** 方案以更精确地贴合倾斜车牌。
  2.  **车牌识别**: 对检测到的车牌区域（由四点坐标定义）进行**透视变换矫正**，然后送入 **CRNN+CTC** 模型进行文字识别。

### 2. 数据集分析与准备

- **原始数据**:
  - `CarDatabase/`: 包含 `train`, `val`, `test` 三个子集。
  - `images/`: JPG 格式的原始图像。
  - `labels/`: TXT 格式的标注文件。
- **标注格式**: 每行代表一个车牌，格式为 `x1 y1 x2 y2 x3 y3 x4 y4 class_id plate_text`。`class_id` 为 `0` 或 `1`，在本项目中统一视为 `plate` 单一类别。
- **数据处理流程**:
  1.  **生成YOLO检测标签**:
      - 编写脚本 `scripts/convert_to_yolo_detect.py`。
      - 读取原始 `labels/*.txt` 文件。
      - 对每个车牌的四点坐标计算其最小水平外接矩形 `(x, y, w, h)`。
      - 将矩形坐标归一化，并转换为 YOLO `class_id xc yc w h` 格式。
      - 将 `class_id` 统一为 `0` (plate)。
      - 将转换后的标签保存到与原图对应的 `labels` 文件夹中（建议备份或输出到新目录）。
  2.  **生成识别模型训练数据**:
      - 编写脚本 `scripts/make_rec_crops.py`。
      - 遍历所有原始标注，使用四点坐标对原图进行透视变换，裁切出矫正后的车牌图像。
      - 将所有裁切出的图像保存到一个新的目录，如 `CarDatabase/rec_crops/`。
      - 生成 `train.txt`, `val.txt`, `test.txt` 列表文件，每行格式为 `image_path\tplate_text`。
  3.  **生成字符字典**:
      - 从所有 `plate_text` 中提取不重复的字符。
      - 创建 `configs/rec/charset.txt`，每行包含一个字符，作为识别模型的字典。

### 3. 项目结构

```
project3/
├── CarDatabase/                  # 原始数据集
├── outputs/                      # 训练结果 (权重, 日志)
│   ├── det/
│   └── rec/
├── configs/                      # 配置文件
│   ├── det/
│   │   └── data_detect.yaml      # YOLOv8 检测数据配置
│   └── rec/
│       ├── charset.txt           # 识别字符集
│       └── rec_config.yaml       # 识别模型与训练配置
├── scripts/                      # 数据处理脚本
│   ├── convert_to_yolo_detect.py # 生成 YOLO 检测标签
│   └── make_rec_crops.py         # 生成识别训练数据及列表
├── src/                          # 核心源代码
│   ├── detection/
│   │   ├── train_det.py          # YOLOv8 训练脚本
│   │   └── infer_det.py          # YOLOv8 推理脚本
│   ├── recognition/
│   │   ├── dataset.py            # 识别数据加载器
│   │   ├── model.py              # CRNN 模型定义
│   │   ├── train_rec.py          # 识别模型训练脚本
│   │   └── infer_rec.py          # 识别模型推理脚本
│   └── infer_e2e.py              # 端到端推理流水线
├── requirements.txt              # Python 依赖
└── PLAN.md                       # 本计划文档
```

### 4. 开发与训练里程碑

- **第一阶段: 环境搭建与数据准备 (Day 1)**
  - [ ] 创建并激活 Python 虚拟环境。
  - [ ] 安装 `requirements.txt` 中所需依赖 (`torch`, `ultralytics`, `opencv-python`, `numpy` 等)。
  - [ ] 实现 `scripts/convert_to_yolo_detect.py` 并生成检测标签。
  - [ ] 实现 `scripts/make_rec_crops.py` 并生成识别数据和字典。
  - [ ] 编写 `configs/det/data_detect.yaml` 配置文件。

- **第二阶段: 模型训练 (Day 2-4)**
  - [ ] **检测模型**:
    - [ ] 实现 `src/detection/train_det.py` 脚本，调用 `ultralytics` 库。
    - [ ] 使用 YOLOv8s 模型在准备好的数据上进行训练 (约 50-100 epochs)。
    - [ ] 评估 mAP@0.5 指标，确保检测器性能达标。
  - [ ] **识别模型**:
    - [ ] 实现 `src/recognition/model.py` (CRNN) 和 `dataset.py`。
    - [ ] 实现 `src/recognition/train_rec.py` 训练脚本。
    - [ ] 在裁切出的车牌数据上进行训练。
    - [ ] 评估字符准确率 (Character Accuracy) 和整牌准确率 (Full Sequence Accuracy)。

- **第三阶段: 端到端推理与部署 (Day 5)**
  - [ ] 实现 `src/infer_e2e.py`，整合检测和识别流程：
    1. 输入图片。
    2. `infer_det.py` 检测车牌，返回四点坐标。
    3. 对坐标进行透视矫正。
    4. `infer_rec.py` 识别矫正后的图像，返回文本。
    5. 可视化结果。
  - [ ] 优化推理速度，可将模型导出为 ONNX 格式。
  - [ ] 完善代码，添加必要的注释和 README 文档。

### 5. 依赖项

- Python 3.8+
- PyTorch (GPU version recommended)
- ultralytics
- OpenCV
- NumPy
- Albumentations (for data augmentation)
- tqdm
- PyYAML
- Rich (for better logging)

<hr>

### 6. 性能优化与迭代计划

当前模型在测试集上表现不佳（正确率约50%），尤其是在中文识别和模糊图像处理方面。为提升系统性能，制定以下优化计划：

#### 6.1. 短期优化 (立即实施)

这些改动主要涉及推理参数和图像预处理，可以快速验证效果。

- **[ ] 解码与推理参数调优**:
  - **启用 Beam Search**: 在端到端推理 (`infer_e2e.py`) 中，默认启用 `--beam-size 10` 参数，替代默认的贪心解码。
  - **强制省份约束**: 默认启用 `--enforce-province` 约束，确保第一个字符为合法的省份简称。
  - **增大裁剪边距**: 在 `infer_e2e.py` 的 `crop_with_padding` 函数中，将 `pad` 参数从 0.08 增加到 0.1-0.15，减少字符边缘被裁切的概率。将此值设为可配置的命令行参数 `--crop-pad`。

- **[ ] 增加图像预处理模块**:
  - **创建新模块**: 新建 `src/recognition/preprocess.py` 文件，用于存放所有图像预处理函数。
  - **实现预处理功能**: 在新模块中实现以下功能:
    - 噪声去除 (Bilateral Filter, NLM)
    - 对比度增强 (CLAHE)
    - 图像锐化 (Unsharp Masking)
    - Gamma 校正
    - 自适应二值化 (Adaptive Thresholding)
  - **集成到推理流程**:
    - 在 `src/recognition/infer_rec.py` 的 `preprocess_image` 函数中调用预处理。
    - 在 `src/infer_e2e.py` 的 `preprocess_for_rec` 函数中调用预处理。
    - 添加命令行参数（如 `--denoise`, `--clahe`, `--sharpen`）以控制预处理流程。

#### 6.2. 中期优化 (需要重新训练)

这些改动涉及数据增强和训练策略，旨在提升模型的泛化能力。

- **[ ] 强化训练数据增强**:
  - **位置**: `src/recognition/dataset.py` 中的 `LPRDataset`。
  - **增强类型**: 引入更接近真实场景的图像退化，例如:
    - 随机高斯模糊和运动模糊
    - JPEG 压缩伪影
    - 高斯噪声
    - 随机的对比度与亮度抖动
    - 微小的仿射变换 (旋转、缩放)
  - **工具**: 推荐使用 `albumentations` 库实现。

- **[ ] 优化训练配置**:
  - **增大输入尺寸**: 尝试将训练和推理的图像尺寸从 `(48, 160)` 增加到 `(64, 192)`，以更好地保留中文字符的细节。
  - **使用清洗后的数据集**: 确保始终使用 `rec_train_clean.txt` 和 `charset_clean.txt` 进行训练，避免无效字符干扰。

- **[ ] 改进解码约束**:
  - **位置**: `src/infer_e2e.py` 中的 `ctc_beam_search_constrained` 函数。
  - **逻辑**: 增强约束逻辑，根据车牌的字符位置应用不同的字符集限制：
    - **第一位**: 必须是省份简称。
    - **第二位**: 必须是 A-Z 字母 (排除 I, O)。
    - **后续位**: 必须是 A-Z 字母或 0-9 数字 (排除 I, O)。

#### 6.3. 长期探索 (架构级改进)

如果以上优化后性能仍不满足要求，考虑以下架构级改进方案。

- **[ ] 引入图像校正模块**:
  - **方案**: 在 CRNN 模型前增加一个 **STN (Spatial Transformer Network)** 或 **TPS (Thin Plate Spline)** 模块。
  - **目的**: 显式地对输入车牌图像进行仿射或透视变换校正，提升模型对旋转和倾斜的鲁棒性。

- **[ ] 探索更先进的识别模型**:
  - **备选架构**: 调研并尝试替换 CRNN+CTC 为更先进的OCR模型，例如 **SAR**, **NRTR**, 或 **ABINet**。这些模型通常在场景文字识别任务上表现更优。

- **[ ] 集成图像复原技术**:
  - **方案**: 对于模糊图像，考虑在预处理阶段集成一个轻量级的图像复原模型，如 **Real-ESRGAN** (超分) 或 **DeblurGAN** (去模糊)。
  - **策略**: 可作为可选的、置信度低时触发的增强步骤，避免对清晰图像造成负面影响。