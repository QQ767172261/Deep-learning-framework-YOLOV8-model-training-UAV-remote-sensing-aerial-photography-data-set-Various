深度学习框架YOLOV8模型训练 无人机遥感航拍数据集 各种城市和工业环境，包括港口和码头推理识别检测 汽车、忽略、交通标志、人群、摩托车 船舶、公交车等进行检测
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/577d05a657474dd785605508622b930f.png)


**数据集描述：**

CODrone无人机数据集 遥感航拍数据集

捕获自五个城市的真实无人机飞行，涵盖了各种城市和工业环境，包括港口和码头。
[1]包含了10004张高分辨率图像，按照5-2-3进行划分。
[2]包含定向边界框和水平边界框两种标注类型，包含12种标注类型（具体可以看图片）。
[3]标注格式为YOLO，拿到数据集后可以直接训练。(水平标注额外提供了VOC格式标注)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e3c7732fba8b4f0b94dbcf2eeb489bc3.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/92c86fa7c8c94c839f6e1a24c385e289.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/466cd5908e9d4f83a989d2779d39ec64.png)
使用YOLOv8对CODrone无人机数据集进行训练、推理和评估，我们将按照以下步骤操作。该数据集包括10004张高分辨率图像，并按5:2:3的比例分配为训练集、验证集和测试集。它包含两种类型的边界框标注（定向和水平），以及12种类别的目标。

### 一、环境准备

#### 安装CUDA驱动
GPU的NVIDIA CUDA驱动程序。通过运行`nvidia-smi`命令来检查是否已正确安装。

#### 安装Anaconda并创建虚拟环境
首先，下载并安装[Anaconda](https://www.anaconda.com/products/distribution)。然后创建新的Python虚拟环境：

```bash
conda create -n drone_detection python=3.8
conda activate drone_detection
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2d1b31294a9a4a949d0a7e8097a2d6b4.png)

#### 安装依赖项
在激活的虚拟环境中安装必要的库：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib tqdm
```
CUDA版本调整PyTorch的安装链接。

### 二、数据集组织

确保数据集按如下结构组织（YOLOv8支持YAML格式的数据配置）：

```
drone_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

其中 `data.yaml` 文件应包含如下信息：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b43e71edaaca446b918cc88b97f8c0b1.png)
汽车(car)、忽略(ignored)、交通标志(traffic-sign)、人群（人）(people)、摩托车(motor)、卡车(truck)、公交车(bus)、自行车(bicycle)、船舶(boat)、三轮车(tricycle)、交通信号灯(traffic-light)以及大型船只(ship)和桥梁(bridge)。

```yaml
train: ./drone_dataset/images/train
val: ./drone_dataset/images/val
test: ./drone_dataset/images/test

nc: 12  # 类别数量
names: ['类别1', '类别2', '...', '类别12']  # 替换为具体的类别名称
```

### 三、使用YOLOv8训练模型

#### 加载预训练模型

```python
from ultralytics import YOLO

# 加载官方YOLOv8n预训练模型
model = YOLO('yolov8n.pt')
```

#### 训练模型

编写简单的Python脚本来启动训练过程：

```python
def train_yolo():
    model = YOLO('yolov8n.yaml')  # 使用YOLOv8n配置文件
    results = model.train(
        data='./drone_dataset/data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='drone_train',
        project='runs/detect',
        save=True,
        save_period=10,
        device=0 if torch.cuda.is_available() else None
    )

if __name__ == '__main__':
    train_yolo()
```

确保将 `'./drone_dataset/data.yaml'` 替换为实际路径。你可以根据需要调整`epochs`和`batch`大小。

### 四、推理代码

用于对新的图像进行检测：

```python
from ultralytics import YOLO
import cv2
import os

def detect_image(image_path, output_dir='runs/detect/results'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model = YOLO('runs/detect/drone_train/weights/best.pt')  # 替换为你的最佳权重路径
    results = model.predict(source=image_path, save=True, project=output_dir, name="")

    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
        output_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(output_path, im)

    print(f"检测完成，结果保存在 {output_path}")

if __name__ == '__main__':
    detect_image('path/to/test/image.jpg')
```

### 五、评估代码

使用YOLOv8内置的评估函数直接对验证集进行评估：

```python
from ultralytics import YOLO

def evaluate_yolo():
    model = YOLO('runs/detect/drone_train/weights/best.pt')
    metrics = model.val()  # 自动使用验证集进行评估

    print(f"mAP50: {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")

if __name__ == '__main__':
    evaluate_yolo()
```


