[简体中文](#简体中文) | [English](#english)

<h1 id="简体中文">端到端车牌识别系统</h1>

本项目实现了一个完整的、分为两个阶段的车牌识别系统。它首先在图像中检测车牌的位置，然后识别检测到的车牌上的字母和数字字符。

## 主要功能

- **第一阶段：车牌检测**：利用高性能的 `YOLOv8` 目标检测模型，精确定位图像中的车牌，包括倾斜的车牌（使用水平外接矩形）。
- **第二阶段：车牌识别**：采用 CRNN（卷积循环神经网络）模型结合 CTC（联结主义时间分类）损失函数，对经过裁剪和透视校正后的车牌图像进行字符序列识别。
- **端到端推理**：提供一个无缝的推理流程，输入一张图片，即可运行检测和识别两个阶段，并输出带有车牌标注的结果图。
- **鲁棒的解码策略**：提供高级解码选项，例如将第一个字符约束为省份简称集合，以提升识别准确率。
- **模块化与可配置**：项目结构清晰，允许对检测和识别模块进行独立的训练与推理，并通过 YAML 文件和命令行参数进行配置。

## 工作流程与实现原理

本系统采用两阶段方法，以平衡准确率与开发效率：

1. **检测阶段 (YOLOv8)**:

   - 在 `CarDatabase` 数据集上训练 `YOLOv8` 模型，以识别车牌所在的矩形区域。
   - 原始数据集标签提供了每个车牌的四个角点坐标，我们将其转换为标准的 YOLO 格式（即归一化后的 `中心点x`, `中心点y`, `宽度`, `高度`）。
   - 此阶段的输出是每个检测到的车牌的边界框坐标。
2. **识别阶段 (CRNN+CTC)**:

   - **数据准备**: 根据原始标签提供的四个角点，对每个车牌区域进行透视变换。这可以校正因拍摄角度引起的倾斜，生成一个水平的、标准的车牌图像。这些经过校正的“裁剪图”被用作识别模型的训练数据。
   - **数据清洗**: 为了提升模型的鲁棒性，项目提供了一套数据清洗流程。这包括生成一个“干净”的字符集（例如，数字、字母和合法的省份简称），并过滤掉所有包含该字符集之外字符的训练样本。
   - **模型结构**: CRNN 模型负责处理车牌图像。
     - **CNN 主干网络**：从图像中提取鲁棒的视觉特征。
     - **RNN 序列建模**：将 CNN 提取的特征图在宽度维度上视为一个序列，输入到双向 LSTM（长短期记忆）网络中，以捕捉字符之间的上下文依赖关系。
     - **分类层**：最后，一个全连接层对序列中的每一个时间步（即特征图的每一个垂直切片）进行分类，预测其属于字符集中的哪一个字符。
   - **CTC 损失函数**: 模型使用 CTC Loss 进行训练。CTC 非常适合处理序列到序列的任务，特别是当输入（图像特征序列）与输出（字符序列）之间的对齐关系不确定时。它使得模型无需字符级的精确位置标注，即可端到端地学习识别整个字符序列。
   - **约束性解码**: 在推理阶段，可以使用带“省份约束”的 CTC Beam Search 解码器。该约束确保第一个被识别的字符是合法的省份简称，从而显著降低首字符的识别错误率。

## 项目结构

```
project3/
├── CarDatabase/                  # 原始及处理后的数据集
│   ├── rec_crops/                # 用于识别的裁剪车牌图
│   ├── test_videos/              # 待识别的视频输入目录
│   ├── train/                    # 训练集图片与标签
│   ├── val/                      # 验证集图片与标签
│   └── test/                     # 测试集图片与标签
├── configs/                      # 配置文件
│   ├── det/
│   │   └── data_detect.yaml      # YOLOv8 检测数据配置
│   └── rec/
│       ├── charset.txt           # 原始字符集
│       └── charset_clean.txt     # 清洗后的字符集
├── outputs/                      # 训练输出（权重、日志等）
│   ├── det/                      # 检测模型输出
│   ├── rec/                      # 识别模型输出
│   ├── e2e/                      # 端到端推理结果
│   └── e2e_video/                # 端到端视频输出目录
├── scripts/                      # 数据处理脚本
│   ├── convert_to_yolo_detect.py # 将原始标签转换为YOLO格式
│   ├── make_rec_crops.py         # 为识别任务生成裁剪图
│   ├── generate_clean_charset.py # 生成清洗后的字符集
│   └── clean_rec_lists.py        # 使用清洗后的字符集过滤样本列表
├── src/                          # 核心源代码
│   ├── detection/
│   │   ├── train_det.py          # YOLOv8 训练脚本
│   │   └── infer_det.py          # YOLOv8 推理脚本
│   ├── recognition/
│   │   ├── dataset.py            # 识别模型数据加载器
│   │   ├── preprocess.py         # 识别图像预处理（去噪/增强/阈值等）
│   │   ├── model.py              # CRNN 模型定义
│   │   ├── train_rec.py          # 识别模型训练脚本
│   │   └── infer_rec.py          # 识别模型推理脚本
│   └── infer_e2e.py              # 端到端推理流程
├── requirements.txt              # Python 依赖
└── README.md                     # 本文档
```

## 环境配置

1. **环境**: 推荐使用 Python 3.8+。建议在虚拟环境中运行。
2. **安装依赖**: 使用 `requirements.txt` 文件安装所有必需的库。

   ```bash
   pip install -r requirements.txt
   ```

## 使用指南

所有命令都应在项目的根目录下执行。

### 步骤 1: 数据准备 (检测与识别)

本步骤为检测和识别模型准备数据。

**1.1. 为识别模型生成裁剪图**
此脚本利用原始的四点坐标标签，生成经过透视校正的车牌裁剪图，用于训练 CRNN 模型，同时会创建一个初始字符集。

**重要提示**: 此脚本必须在**原始**数据集标签上运行，即在运行YOLO格式转换前。

```bash
python scripts/make_rec_crops.py --data-root ./CarDatabase --output-dir ./CarDatabase/rec_crops --config-dir ./configs/rec
```

- **输出**:
  - 裁剪后的车牌图像存放于 `CarDatabase/rec_crops/`。
  - 标签列表文件：`CarDatabase/rec_train.txt`, `rec_val.txt`, `rec_test.txt`。
  - 一个初始字符集：`configs/rec/charset.txt`。

**1.2. 为检测模型转换标签**
此脚本将原始的四点坐标标签转换为 YOLO 检测模型所需的格式。

**警告**: 此脚本会覆盖 `CarDatabase/*/labels/` 目录下的原始标签文件。脚本运行时会有一个确认提示。

```bash
python scripts/convert_to_yolo_detect.py --data-root ./CarDatabase
```

### 步骤 2: 模型训练

**2.1. 训练检测模型**
使用准备好的数据训练 YOLOv8 检测模型。脚本默认针对轻量级硬件（如 i5-1235U + MX570 2GB）做了资源优化，自动选择可用的 GPU，并将 `batch` 调整为 8、`workers` 调整为 2。

```bash
python src/detection/train_det.py --data configs/det/data_detect.yaml --model yolov8n.pt --epochs 80 --project outputs/det --name run1
```

- **提示**: 如需进一步压缩显存或 CPU 负载，可手动设置 `--batch 4`、`--workers 1` 或 `--imgsz 512`；若需强制使用 CPU，可传入 `--device cpu`。

**2.2. (推荐) 清洗识别数据并重训练**
这是训练一个鲁棒识别模型的推荐流程。

- **生成干净字符集**: 创建一个只包含有效车牌字符（数字、字母（不含I/O）和中文省份简称）的文件。
  ```bash
  python scripts/generate_clean_charset.py --output configs/rec/charset_clean.txt
  ```
- **过滤不合法样本**: 此脚本会从你的训练/验证列表中移除包含无效字符的样本。
  ```bash
  python scripts/clean_rec_lists.py --charset configs/rec/charset_clean.txt
  ```
- **使用清洗后的数据进行训练**:
  ```bash
  python -m src.recognition.train_rec --train-list CarDatabase/rec_train_clean.txt --val-list CarDatabase/rec_val_clean.txt --charset configs/rec/charset_clean.txt --epochs 50 --batch 64 --save-dir outputs/rec --name run_clean
  ```
- **可选（建议提升中文细节）**: 使用更大识别分辨率 `(64, 192)` 重训：
  ```bash
  python -m src.recognition.train_rec --train-list CarDatabase/rec_train_clean.txt --val-list CarDatabase/rec_val_clean.txt --charset configs/rec/charset_clean.txt --epochs 50 --batch 64 --height 64 --width 192 --save-dir outputs/rec --name run_clean_64x192
  ```
- **输出**: 训练日志和模型检查点 (`best.pt`, `last.pt`) 将保存在 `outputs/rec/run_clean/` 目录下。

### 步骤 3: 运行推理

你可以对单个模型进行推理，也可以直接运行完整的端到端流程。

**3.1. 仅运行检测推理**

```bash
python src/detection/infer_det.py --weights outputs/det/run1/weights/best.pt --source CarDatabase/val/images --save-dir outputs/det/infer --save-txt
```

**3.2. 仅运行识别推理**
这需要一个包含车牌裁剪图的目录或是一个列出这些图像路径的 `.txt` 文件。

```bash
python -m src.recognition.infer_rec --weights outputs/rec/run_clean/best.pt --source CarDatabase/rec_test.txt --beam-size 10 --denoise bilateral --clahe --sharpen --gamma 1.2
```

**3.3. 运行端到端推理 (推荐)**
这是整合了检测与识别的最终流程。以下示例使用了在清洗数据上训练的鲁棒模型，并启用了高级解码功能。

- **参数说明**:
  - `--rec-weights`: 指向在清洗数据上训练得到的权重 (`run_clean`)。
  - `--font`: 提供一个 TTF/TTC 字体文件的路径，以正确渲染中文字符。
    - Windows: `C:\Windows\Fonts\simhei.ttf` (黑体), `msyh.ttc` (微软雅黑)
    - macOS/Linux: `/System/Library/Fonts/STHeiti Medium.ttc`, `/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc`
  - `--rec-height/--rec-width`: 识别模型输入尺寸，建议 `64/192` 以保留中文细节（需与训练一致）。
  - `--crop-pad`: 识别裁剪时在检测框周围增加的相对边距，默认 `0.12`。
  - 预处理可选项：`--denoise {none,bilateral,nlm}`、`--clahe`、`--sharpen`、`--gamma`、`--adaptive-thresh`。
  - `--beam-size`: 设置解码器的束宽度（默认 10，>1 启用 Beam Search）。
  - `--enforce-province/--no-enforce-province`: 省份简称约束开/关（默认开启）。
  - `--strict-layout`: 位置约束（第1位=省份；第2位=字母（无 I/O）；其后=字母或数字（无 I/O））。
  - `--province-whitelist`: 首字符限定集合（例如 `"京津沪渝川鲁"`）。与 `--enforce-province` 搭配使用以收紧首字候选集。
  - `--left-extra-pad/--right-extra-pad/--top-extra-pad/--bottom-extra-pad`: 在基础 `--crop-pad` 上为四方向增加“额外边距”（非对称裁剪），缓解首字被截断问题。

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/val/images --save-dir outputs/e2e_province --rec-height 64 --rec-width 192 --crop-pad 0.12 --denoise bilateral --clahe --sharpen --gamma 1.2 --beam-size 10 --strict-layout --font "C:\Windows\Fonts\simhei.ttf" --font-size 22
```

**故障排除和调优命令**：

- **仅识别到第一个字符**：尝试增加 `--beam-size` 或使用 `--province-whitelist` 限制首字候选集。
- **首字识别准确率低**：尝试使用 `--left-extra-pad` 和 `--right-extra-pad` 增加裁剪图像的左右边距，或者使用 `--top-extra-pad` 和 `--bottom-extra-pad` 增加上下边距。

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/val/images --save-dir outputs/e2e_province --rec-height 64 --rec-width 192 --crop-pad 0.12 --denoise bilateral --clahe --sharpen --gamma 1.2 --beam-size 20 --strict-layout --font "C:\Windows\Fonts\simhei.ttf" --font-size 22 --province-whitelist "京津沪渝川鲁" --left-extra-pad 0.05 --right-extra-pad 0.05
```

- **视频输入示例**（将导出 MP4 视频到保存目录）：

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source path/to/video.mp4 --save-dir outputs/e2e_video --beam-size 10 --strict-layout --denoise bilateral --clahe --sharpen --gamma 1.2 --font "C:\Windows\Fonts\simhei.ttf"
```

- **输出**: 
  - 图片源：结果图保存在 `outputs/e2e_province/`。
  - 视频源：导出视频 `<源文件名>_e2e.mp4` 保存在 `--save-dir`。

## 效果检验

1. 将待识别视频保存到任意路径（示例：`CarDatabase/test_videos/sample.mp4`）。
2. 确认权重路径有效：
   - 检测权重：`outputs/det/run1/weights/best.pt`
   - 识别权重：`outputs/rec/run_clean/best.pt`
3. 运行以下指令进行视频识别并导出 MP4：

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/test_videos/sample.mp4 --save-dir outputs/e2e_video --beam-size 10 --strict-layout --denoise bilateral --clahe --sharpen --gamma 1.2 --font "C:\\Windows\\Fonts\\simhei.ttf"
```

4. 如果识别模型以 `(64, 192)` 训练，命令中追加：`--rec-height 64 --rec-width 192`。
5. 输出视频路径：`outputs/e2e_video/sample_e2e.mp4`。

## 效果示例

（你可以在此处添加一些示例图片，展示输入图像和最终的标注输出。）

**输入图像**
![Input](placeholder.jpg)

**输出图像**
![Output](placeholder_annotated.jpg)

## 许可协议

本项目基于 MIT 许可协议。详情请参阅 `LICENSE` 文件。

## 贡献

欢迎参与贡献！如果你有任何改进建议，请随时提交 Pull Request 或开启一个 Issue。

---

<h1 id="english">End-to-End License Plate Recognition System</h1>

This project implements a complete, two-stage license plate recognition system. It first detects the location of license plates in an image and then recognizes the alphanumeric characters on the detected plates.

## Key Features

- **Stage 1: License Plate Detection**: Utilizes the high-performance `YOLOv8` object detection model to accurately locate license plates in images, including skewed plates (using horizontal bounding boxes).
- **Stage 2: License Plate Recognition**: Employs a CRNN (Convolutional Recurrent Neural Network) model combined with a CTC (Connectionist Temporal Classification) loss function to recognize character sequences from cropped and perspective-corrected license plate images.
- **End-to-End Inference**: Provides a seamless inference pipeline that takes an image as input, runs both detection and recognition stages, and outputs the result with annotated license plates.
- **Robust Decoding**: Offers advanced decoding options, such as constraining the first character to a set of province abbreviations, to improve accuracy.
- **Modular and Configurable**: The project has a clear structure, allowing for independent training and inference of detection and recognition modules, with configurations managed through YAML files and command-line arguments.

## Workflow and Implementation

The system uses a two-stage approach to balance accuracy and development efficiency:

1. **Detection Stage (YOLOv8)**:

   - A `YOLOv8` model is trained on the `CarDatabase` dataset to identify the rectangular regions containing license plates.
   - The original dataset labels, which provide four corner points for each plate, are converted to the standard YOLO format (normalized `center_x`, `center_y`, `width`, `height`).
   - The output of this stage is the bounding box coordinates for each detected license plate.
2. **Recognition Stage (CRNN+CTC)**:

   - **Data Preparation**: Using the four corner points from the original labels, a perspective transform is applied to each license plate region. This corrects for skew caused by the viewing angle, producing a straightened, standardized plate image. These rectified "crops" serve as the training data for the recognition model.
   - **Data Cleaning**: To improve model robustness, a data cleaning pipeline is provided. This involves generating a "clean" character set (e.g., digits, letters, and valid province abbreviations) and filtering out any training samples that contain characters not in this set.
   - **Model Architecture**: A CRNN model processes the license plate images.
     - **CNN Backbone**: Extracts robust visual features from the image.
     - **RNN for Sequence Modeling**: The feature map from the CNN is treated as a sequence along its width and fed into a bidirectional LSTM (Long Short-Term Memory) network to capture contextual dependencies between characters.
     - **Classification Head**: A final fully connected layer classifies each time step (i.e., each vertical slice of the feature map) into one of the characters in the defined charset.
   - **CTC Loss Function**: The model is trained using CTC Loss. CTC is ideal for sequence-to-sequence tasks where the alignment between the input (image feature sequence) and output (character sequence) is unknown. It allows the model to learn to recognize the entire character sequence end-to-end without requiring precise character-level position annotations.
   - **Constrained Decoding**: During inference, a CTC beam search decoder with an optional "province constraint" can be used. This constraint ensures that the first recognized character is a valid Chinese province abbreviation, significantly reducing errors on the first character.

## Project Structure

```
project3/
├── CarDatabase/                  # Original and processed datasets
│   ├── rec_crops/                # Cropped plate images for recognition
│   ├── test_videos/              # Input videos for recognition
│   ├── train/                    # Training set images and labels
│   ├── val/                      # Validation set images and labels
│   └── test/                     # Test set images and labels
├── configs/                      # Configuration files
│   ├── det/
│   │   └── data_detect.yaml      # YOLOv8 detection data config
│   └── rec/
│       ├── charset.txt           # Original character set
│       └── charset_clean.txt     # Cleaned character set
├── outputs/                      # Training outputs (weights, logs, etc.)
│   ├── det/                      # Detection model outputs
│   ├── rec/                      # Recognition model outputs
│   ├── e2e/                      # End-to-end inference results
│   └── e2e_video/                # End-to-end video outputs
├── scripts/                      # Data processing scripts
│   ├── convert_to_yolo_detect.py # Converts original labels to YOLO format
│   ├── make_rec_crops.py         # Generates cropped images for recognition
│   ├── generate_clean_charset.py # Generates a clean character set
│   └── clean_rec_lists.py        # Filters sample lists using the clean charset
├── src/                          # Core source code
│   ├── detection/
│   │   ├── train_det.py          # YOLOv8 training script
│   │   └── infer_det.py          # YOLOv8 inference script
│   ├── recognition/
│   │   ├── dataset.py            # Recognition model data loader
│   │   ├── preprocess.py         # Recognition image preprocessing
│   │   ├── model.py              # CRNN model definition
│   │   ├── train_rec.py          # Recognition model training script
│   │   └── infer_rec.py          # Recognition model inference script
│   └── infer_e2e.py              # End-to-End inference pipeline
├── requirements.txt              # Python dependencies
└── README.md                     # This README file
```

## Environment Setup

1. **Environment**: Python 3.8+ is recommended. It's best to use a virtual environment.
2. **Install Dependencies**: Install all required libraries using the `requirements.txt` file.

   ```bash
   pip install -r requirements.txt
   ```

## Usage Guide

All commands should be executed from the root directory of the project.

### Step 1: Data Preparation (Detection & Recognition)

This step prepares the data for both the detection and recognition models.

**1.1. Generate Crops for Recognition Model**
This script uses the original 4-point coordinate labels to generate perspective-corrected license plate crops for training the CRNN model. It also creates an initial character set.

**Important**: This script must be run on the **original** dataset labels before they are converted to YOLO format.

```bash
python scripts/make_rec_crops.py --data-root ./CarDatabase --output-dir ./CarDatabase/rec_crops --config-dir ./configs/rec
```

- **Outputs**:
  - Cropped plate images in `CarDatabase/rec_crops/`.
  - Label list files: `CarDatabase/rec_train.txt`, `rec_val.txt`, `rec_test.txt`.
  - An initial character set: `configs/rec/charset.txt`.

**1.2. Convert Labels for Detection Model**
This script converts the original 4-point labels into the format required by the YOLO detection model.

**Warning**: This script will overwrite the original label files in `CarDatabase/*/labels/`. A confirmation prompt will appear before proceeding.

```bash
python scripts/convert_to_yolo_detect.py --data-root ./CarDatabase
```

### Step 2: Training the Models

**2.1. Train Detection Model**
Train the YOLOv8 detection model using the prepared data. The script is optimized for lightweight hardware (e.g., i5-1235U + MX570 2GB), automatically selecting an available GPU and setting `batch` to 8 and `workers` to 2.

```bash
python src/detection/train_det.py --data configs/det/data_detect.yaml --model yolov8n.pt --epochs 80 --project outputs/det --name run1
```

- **Tip**: To further reduce memory usage or CPU load, manually set `--batch 4`, `--workers 1`, or `--imgsz 512`. To force CPU usage, pass `--device cpu`.

**2.2. (Recommended) Clean Recognition Data and Retrain**
This is the recommended workflow for training a robust recognition model.

- **Generate a clean character set**: This creates a file with only valid license plate characters (digits, letters excluding I/O, and Chinese province abbreviations).
  ```bash
  python scripts/generate_clean_charset.py --output configs/rec/charset_clean.txt
  ```
- **Filter out invalid samples**: This script removes samples from your training/validation lists that contain characters not in the clean charset.
  ```bash
  python scripts/clean_rec_lists.py --charset configs/rec/charset_clean.txt
  ```
- **Train with the cleaned data**:
  ```bash
  python -m src.recognition.train_rec --train-list CarDatabase/rec_train_clean.txt --val-list CarDatabase/rec_val_clean.txt --charset configs/rec/charset_clean.txt --epochs 50 --batch 64 --save-dir outputs/rec --name run_clean
  ```
- **Optional (recommended for Chinese details)**: train with larger input size `(64, 192)`:
  ```bash
  python -m src.recognition.train_rec --train-list CarDatabase/rec_train_clean.txt --val-list CarDatabase/rec_val_clean.txt --charset configs/rec/charset_clean.txt --epochs 50 --batch 64 --height 64 --width 192 --save-dir outputs/rec --name run_clean_64x192
  ```
- **Outputs**: Training logs and model checkpoints (`best.pt`, `last.pt`) will be saved in `outputs/rec/<run>/`.

### Step 3: Running Inference

You can run inference on individual models or use the complete end-to-end pipeline.

**3.1. Detection-Only Inference**

```bash
python src/detection/infer_det.py --weights outputs/det/run1/weights/best.pt --source CarDatabase/val/images --save-dir outputs/det/infer --save-txt
```

**3.2. Recognition-Only Inference**
Provide a directory of cropped plate images or a `.txt` list of image paths.

```bash
python -m src.recognition.infer_rec --weights outputs/rec/run_clean/best.pt --source CarDatabase/rec_test.txt --beam-size 10 --denoise bilateral --clahe --sharpen --gamma 1.2
```

**3.3. End-to-End Inference (Recommended)**
This integrates detection and recognition. The example uses the robust model trained on cleaned data and enables advanced decoding options.

- **Key options**:
  - `--rec-weights`: weights from the cleaned training run (`run_clean`).
  - `--font`: path to a TTF/TTC font for Chinese text rendering.
    - Windows: `C:\\Windows\\Fonts\\simhei.ttf`, `msyh.ttc`
    - macOS/Linux: `/System/Library/Fonts/STHeiti Medium.ttc`, `/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc`
  - `--rec-height/--rec-width`: recognizer input size (suggest `64/192`, must match training).
  - `--crop-pad`: relative padding around detected box for recognition crops (default `0.12`).
  - Preprocessing options: `--denoise {none,bilateral,nlm}`, `--clahe`, `--sharpen`, `--gamma`, `--adaptive-thresh`.
  - `--beam-size`: decoder beam width (default 10; >1 enables beam search).
  - `--enforce-province/--no-enforce-province`: province constraint on/off (default on).
  - `--strict-layout`: positional constraints (1st=province; 2nd=letter w/o I/O; rest=letter/digit w/o I/O).

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/val/images --save-dir outputs/e2e_province --rec-height 64 --rec-width 192 --crop-pad 0.12 --denoise bilateral --clahe --sharpen --gamma 1.2 --beam-size 10 --strict-layout --font "C:\\Windows\\Fonts\\simhei.ttf" --font-size 22
```

#### 常见问题与调优（端到端）

- **只识别到首字**（常见原因：识别输入尺寸与训练不一致、裁剪左缘信息不足）
  - 单行命令（图片目录）：
    ```bash
    python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/val/images --save-dir outputs/e2e_fix_onlyfirst --rec-height 64 --rec-width 192 --crop-pad 0.22 --left-extra-pad 0.15 --top-extra-pad 0.05 --bottom-extra-pad 0.05 --beam-size 20 --strict-layout --denoise bilateral --gamma 1.0 --font "C:\\Windows\\Fonts\\simhei.ttf"
    ```
  - 单行命令（视频）：
    ```bash
    python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/test_videos/sample.mp4 --save-dir outputs/e2e_video_fix --rec-height 64 --rec-width 192 --crop-pad 0.22 --left-extra-pad 0.15 --top-extra-pad 0.05 --bottom-extra-pad 0.05 --beam-size 20 --strict-layout --denoise bilateral --gamma 1.0 --font "C:\\Windows\\Fonts\\simhei.ttf"
    ```

- **首字准确率不高（易被识别为“川”）**
  - 统计训练集中省份出现频次并生成白名单（单行）：
    ```bash
    python -c "from pathlib import Path;from collections import Counter;lines=[l for l in Path('CarDatabase/rec_train_clean.txt').read_text(encoding='utf-8').splitlines() if '\t' in l];first=[l.split('\t',1)[1][:1] for l in lines if l.split('\t',1)[1]];c=Counter(first);print(''.join([k for k,_ in c.most_common()]))"
    ```
  - 将上面打印的字符串替换到 `WHITELIST_STR`：
    - 单行命令（图片目录）：
      ```bash
      python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/val/images --save-dir outputs/e2e_province_tuned --rec-height 64 --rec-width 192 --crop-pad 0.22 --left-extra-pad 0.15 --top-extra-pad 0.05 --bottom-extra-pad 0.05 --beam-size 20 --strict-layout --enforce-province --province-whitelist "WHITELIST_STR" --denoise bilateral --gamma 1.0 --font "C:\\Windows\\Fonts\\simhei.ttf"
      ```
    - 单行命令（视频）：
      ```bash
      python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/test_videos/sample.mp4 --save-dir outputs/e2e_video_tuned --rec-height 64 --rec-width 192 --crop-pad 0.22 --left-extra-pad 0.15 --top-extra-pad 0.05 --bottom-extra-pad 0.05 --beam-size 20 --strict-layout --enforce-province --province-whitelist "WHITELIST_STR" --denoise bilateral --gamma 1.0 --font "C:\\Windows\\Fonts\\simhei.ttf"
      ```

- **路径占位符导致找不到输入**
  - 将 `path/to/video.mp4` 替换为实际路径，例如：
    ```bash
    python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/test_videos/car_1.mp4 --save-dir outputs/e2e_video/car_1 --rec-height 64 --rec-width 192 --beam-size 10 --strict-layout --denoise bilateral --gamma 1.0 --font "C:\\Windows\\Fonts\\simhei.ttf"
    ```

- **视频无法保存/终端卡在 Speed 行**
  - 本脚本已采用流式推理并在 MP4 编码失败时自动回退到 AVI（XVID）。若仍未生成视频：
    - 确认 `--save-dir` 可写且磁盘有空间；
    - 尝试使用不同输出目录或以管理员权限运行；
    - 如果仅生成 `.avi` 而非 `.mp4`，属于编码器环境差异，可后续转码为 MP4。

- **Video input example** (exports an MP4 to the save directory):
```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source path/to/video.mp4 --save-dir outputs/e2e_video --beam-size 10 --strict-layout --denoise bilateral --clahe --sharpen --gamma 1.2 --font "C:\\Windows\\Fonts\\simhei.ttf"
```

- **Output**:
  - Image sources: annotated images under `outputs/e2e_province/`.
  - Video sources: exported video `<stem>_e2e.mp4` under `--save-dir`.

## Quick Evaluation

1. Place a test video at any path (e.g., `CarDatabase/test_videos/sample.mp4`).
2. Ensure the weights exist:
   - Detection: `outputs/det/run1/weights/best.pt`
   - Recognition: `outputs/rec/run_clean/best.pt`
3. Run video recognition and export MP4:

```bash
python -m src.infer_e2e --det-weights outputs/det/run1/weights/best.pt --rec-weights outputs/rec/run_clean/best.pt --source CarDatabase/test_videos/sample.mp4 --save-dir outputs/e2e_video --beam-size 10 --strict-layout --denoise bilateral --clahe --sharpen --gamma 1.2 --font "C:\\Windows\\Fonts\\simhei.ttf"
```

4. If your recognizer was trained with `(64, 192)`, append `--rec-height 64 --rec-width 192`.
5. Output video path: `outputs/e2e_video/sample_e2e.mp4`.

## Example Results

(Here you can add some example images showing the input and the final annotated output.)

**Input Image**
![Input](placeholder.jpg)

**Output Image**
![Output](placeholder_annotated.jpg)

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue if you have suggestions for improvements.
