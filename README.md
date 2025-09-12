# Image Tool 图像处理工具

## 简介
本项目为 Python 图像处理工具，支持图像去噪、亮度/对比度调整、颜色滤镜、图像混合、彩色叠加等功能，适用于科研、工业检测等场景。

## 主要功能
- **去噪处理**：支持直接相减和自适应亮度去噪。
- **亮度/对比度调整**：可灵活调整图像亮度和对比度。
- **颜色滤镜**：为图像添加多种颜色滤镜。
- **图像混合**：支持多图像加权混合、屏幕混合等。
- **彩色叠加**：多图像彩色叠加，支持多种配色方案。

## 依赖环境
- Python 3.10
- OpenCV (`cv2`)
- numpy

安装依赖：
```bash
pip install opencv-python numpy
```

## 使用方法

### 1. 初始化
```python
from image_tool import ImageProcessor
processor = ImageProcessor(image_folder="输入图片文件夹", output_folder="输出文件夹")
```

### 2. 图像去噪
```python
processor.subtract_noise(
    original_image_path="原始图像.bmp",
    noise_image_path="噪点图像.bmp",
    output_path="去噪结果.bmp",
    method='direct',      # 或 'adaptive'
    clip_values=True
)
```

### 3. 亮度/对比度调整
```python
processor.adjust_brightness("图像.bmp", brightness_factor=1.2)
processor.adjust_contrast_brightness("图像.bmp", alpha=1.5, beta=20)
```

### 4. 彩色叠加
```python
denosed_images = ["a.bmp", "b.bmp", "c.bmp"]
processor.create_colored_overlay(
    image_paths=denosed_images,
    output_path="overlay.bmp",
    color_scheme='rainbow',
    transparency=0.6,
    individual_outputs=True,
    blend_mode='normal'
)
```

## 运行示例
直接运行 `image_tool.py` 可查看功能演示。



