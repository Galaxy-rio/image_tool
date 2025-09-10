import cv2
import numpy as np
from pathlib import Path
import os


class ImageProcessor:
    """
    图像处理实用工具类
    提供各种图像处理功能，包括去噪、增强等操作
    """

    def __init__(self, image_folder=None, output_folder=None):
        """
        初始化图像处理器

        Args:
            image_folder (str, optional): 图片所在文件夹路径，默认为None（使用绝对路径）
            output_folder (str, optional): 输出文件夹路径，默认为None（使用绝对路径）
        """
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        self.image_folder = image_folder
        self.output_folder = output_folder

        # 创建文件夹（如果指定且不存在）
        if self.image_folder and not os.path.exists(self.image_folder):
            os.makedirs(self.image_folder)
            print(f"已创建图片文件夹: {self.image_folder}")

        if self.output_folder and not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
            print(f"已创建输出文件夹: {self.output_folder}")

    def set_image_folder(self, folder_path):
        """
        设置图片所在文件夹

        Args:
            folder_path (str): 文件夹路径
        """
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            print(f"已创建图片文件夹: {folder_path}")

        self.image_folder = folder_path
        print(f"图片文件夹已设置为: {folder_path}")

    def set_output_folder(self, folder_path):
        """
        设置输出文件夹

        Args:
            folder_path (str): 文件夹路径
        """
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            print(f"已创建输出文件夹: {folder_path}")

        self.output_folder = folder_path
        print(f"输出文件夹已设置为: {folder_path}")

    def _get_full_path(self, filename_or_path, is_output=False):
        """
        根据设置的文件夹获取完整路径

        Args:
            filename_or_path (str): 文件名或完整路径
            is_output (bool): 是否为输出文件

        Returns:
            str: 完整文件路径
        """
        # 如果已经是绝对路径，直接返回
        if os.path.isabs(filename_or_path):
            return filename_or_path

        # 根据是否为输出文件选择相应的文件夹
        if is_output and self.output_folder:
            return os.path.join(self.output_folder, filename_or_path)
        elif not is_output and self.image_folder:
            return os.path.join(self.image_folder, filename_or_path)
        else:
            # 如果没有设置文件夹，使用当前工作目录
            return filename_or_path

    def _validate_image_path(self, image_path):
        """
        验证图像路径是否有效

        Args:
            image_path (str): 图像文件路径

        Returns:
            bool: 路径是否有效
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")

        file_ext = Path(image_path).suffix.lower()
        if file_ext not in self.supported_formats:
            raise ValueError(f"不支持的图像格式: {file_ext}")

        return True

    def _load_image(self, image_path, color_mode=cv2.IMREAD_COLOR):
        """
        加载图像文件

        Args:
            image_path (str): 图像文件路径
            color_mode: OpenCV颜色模式

        Returns:
            numpy.ndarray: 图像数组
        """
        self._validate_image_path(image_path)
        image = cv2.imread(image_path, color_mode)

        if image is None:
            raise ValueError(f"无法读取图像文件: {image_path}")

        return image

    def subtract_noise(self, original_image_path, noise_image_path, output_path,
                      method='absolute', clip_values=True):
        """
        从原始图像中减去噪点图像进行去噪处理

        Args:
            original_image_path (str): 包含噪点的原始图像路径或文件名
            noise_image_path (str): 噪点图像路径或文件名
            output_path (str): 输出结果图像路径或文件名
            method (str): 相减方法 ('absolute' 或 'direct')
                - 'absolute': 使用绝对差值，避免负值
                - 'direct': 直接相减
            clip_values (bool): 是否裁剪值到有效范围[0,255]

        Returns:
            bool: 处理是否成功
        """
        try:
            # 获取完整路径
            original_full_path = self._get_full_path(original_image_path, is_output=False)
            noise_full_path = self._get_full_path(noise_image_path, is_output=False)
            output_full_path = self._get_full_path(output_path, is_output=True)

            print(f"原始图像路径: {original_full_path}")
            print(f"噪点图像路径: {noise_full_path}")
            print(f"输出路径: {output_full_path}")

            # 加载图像
            original_img = self._load_image(original_full_path)
            noise_img = self._load_image(noise_full_path)

            # 检查图像尺寸是否匹配
            if original_img.shape != noise_img.shape:
                # 调整噪点图像尺寸以匹配原始图像
                noise_img = cv2.resize(noise_img,
                                     (original_img.shape[1], original_img.shape[0]))
                print(f"已调整噪点图像尺寸以匹配原始图像: {original_img.shape}")

            # 转换为浮点数进行计算，避免溢出
            original_float = original_img.astype(np.float32)
            noise_float = noise_img.astype(np.float32)

            # 执行相减操作
            if method == 'absolute':
                # 使用绝对差值方法
                result = cv2.absdiff(original_float, noise_float)
            elif method == 'direct':
                # 直接相减
                result = original_float - noise_float
            else:
                raise ValueError("method参数必须是 'absolute' 或 'direct'")

            # 裁剪值到有效范围
            if clip_values:
                result = np.clip(result, 0, 255)

            # 转换回uint8类型
            result = result.astype(np.uint8)

            # 创建输出目录（如果不存在）
            output_dir = os.path.dirname(output_full_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # 保存结果
            success = cv2.imwrite(output_full_path, result)

            if success:
                print(f"处理完成! 结果已保存到: {output_full_path}")
                print(f"原始图像尺寸: {original_img.shape}")
                print(f"噪点图像尺寸: {noise_img.shape}")
                print(f"结果图像尺寸: {result.shape}")
                return True
            else:
                raise ValueError(f"无法保存图像到: {output_full_path}")

        except Exception as e:
            print(f"图像处理失败: {str(e)}")
            return False

    def get_image_info(self, image_path):
        """
        获取图像基本信息

        Args:
            image_path (str): 图像文件路径或文件名

        Returns:
            dict: 图像信息字典
        """
        try:
            # 获取完整路径
            full_path = self._get_full_path(image_path, is_output=False)
            image = self._load_image(full_path)

            info = {
                'path': full_path,
                'shape': image.shape,
                'width': image.shape[1],
                'height': image.shape[0],
                'channels': image.shape[2] if len(image.shape) == 3 else 1,
                'dtype': str(image.dtype),
                'size_bytes': image.nbytes,
                'file_size': os.path.getsize(full_path)
            }

            return info

        except Exception as e:
            print(f"获取图像信息失败: {str(e)}")
            return None


# 使用示例
if __name__ == "__main__":
    # 方式1：初始化时设置文件夹
    processor = ImageProcessor(
        image_folder="C:/Users/galaxyrio/Desktop/meta_test_250910/position",     # 输入图片文件夹
        output_folder="C:/Users/galaxyrio/Desktop/meta_test_250910/position"    # 输出结果文件夹
    )

    # 方式2：后续设置文件夹
    # processor = ImageProcessor()
    # processor.set_image_folder("D:/images/input")
    # processor.set_output_folder("D:/images/output")

    # 现在只需要提供文件名即可，会自动使用设置的文件夹
    original_filename = "1535.bmp"  # 包含噪点的原始图像文件名
    noise_filename = "noise.bmp"           # 噪点图像文件名
    output_filename = "1535denoised_result.bmp"        # 输出结果文件名

    # 执行去噪处理
    success = processor.subtract_noise(
        original_image_path=original_filename,
        noise_image_path=noise_filename,
        output_path=output_filename,
        method='absolute',  # 使用绝对差值方法
        clip_values=True
    )

    if success:
        # 获取并显示图像信息
        info = processor.get_image_info(output_filename)
        if info:
            print("\n结果图像信息:")
            for key, value in info.items():
                print(f"{key}: {value}")

    # 也可以使用完整路径，会忽略设置的文件夹
    # success = processor.subtract_noise(
    #     original_image_path="C:/full/path/to/original.jpg",
    #     noise_image_path="C:/full/path/to/noise.jpg",
    #     output_path="C:/full/path/to/result.jpg"
    # )
