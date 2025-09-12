import cv2
import numpy as np
from pathlib import Path
import os


class ImageProcessor:
    """
    图像处理实用工具类
    提供各种图像处理功能，包括：
    - 去噪
    - 增强
    - 混合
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
                      method='direct', clip_values=True):
        """
        从原始图像中减去噪点图像进行去噪处理

        Args:
            original_image_path (str): 包含噪点的原始图像路径或文件名
            noise_image_path (str): 噪点图像路径或文件名
            output_path (str): 输出结果图像路径或文件名
            method (str): 相减方法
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

            # direct方法
            if method == 'direct':
                # 直接相减，小于0则设为0
                result = original_float - noise_float
                result[result < 0] = 0
            elif method == 'adaptive':
                # 自适应亮度后再相减
                threshold = 50
                # 灰度化噪点图像
                noise_gray = cv2.cvtColor(noise_img, cv2.COLOR_BGR2GRAY)
                mask = noise_gray > threshold
                # 仅对亮度大于阈值的点做自适应
                best_alpha = 1.0
                min_sum = None
                # 在一定范围内搜索最佳亮度系数
                for alpha in np.linspace(0.5, 1.5, 21):
                    adjusted_noise = noise_float * alpha
                    diff = original_float - adjusted_noise
                    diff_masked = diff[mask]
                    sum_abs = np.sum(np.abs(diff_masked))
                    if (min_sum is None) or (sum_abs < min_sum):
                        min_sum = sum_abs
                        best_alpha = alpha
                # 用最佳系数调整噪点图像
                adjusted_noise = noise_float * best_alpha
                result = original_float - adjusted_noise
                result[result < 0] = 0
                print(f"adaptive方法最佳亮度系数: {best_alpha:.3f}")
            else:
                raise ValueError("method参数仅支持 'direct' 或 'adaptive'")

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

    def adjust_brightness(self, image_path, brightness_factor, output_path=None):
        """
        调整图像亮度

        Args:
            image_path (str): 输入图像路径或文件名
            brightness_factor (float): 亮度调整因子
                - > 1.0: 提高亮度 (例如 1.5 表示增加50%亮度)
                - < 1.0: 降低亮度 (例如 0.8 表示降低20%亮度)
                - = 1.0: 保持原始亮度
            output_path (str, optional): 输出路径，如果为None则自动生成

        Returns:
            str or None: 成功时返回输出路径，失败时返回None
        """
        try:
            # 获取完整输入路径
            full_input_path = self._get_full_path(image_path, is_output=False)

            # 加载图像
            image = self._load_image(full_input_path)

            # 转换为浮点数进行亮度调整
            image_float = image.astype(np.float32)

            # 应用亮度调整
            adjusted_image = image_float * brightness_factor

            # 确保值在有效范围内 [0, 255]
            adjusted_image = np.clip(adjusted_image, 0, 255)

            # 转换回uint8类型
            result = adjusted_image.astype(np.uint8)

            # 生成输出路径
            if output_path is None:
                base_name = os.path.splitext(os.path.basename(image_path))[0]
                extension = os.path.splitext(image_path)[1]
                brightness_suffix = f"_bright_{brightness_factor:.1f}"
                output_path = f"{base_name}{brightness_suffix}{extension}"

            output_full_path = self._get_full_path(output_path, is_output=True)

            # 创建输出目录（如果不存在）
            output_dir = os.path.dirname(output_full_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # 保存结果
            success = cv2.imwrite(output_full_path, result)

            if success:
                print(f"亮度调整完成!")
                print(f"输入图像: {full_input_path}")
                print(f"亮度因子: {brightness_factor}")
                print(f"输出图像: {output_full_path}")
                print(f"图像尺寸: {result.shape}")
                return output_full_path
            else:
                print(f"保存图像失败: {output_full_path}")
                return None

        except Exception as e:
            print(f"调整亮度失败: {str(e)}")
            return None

    def adjust_contrast_brightness(self, image_path, alpha=1.0, beta=0, output_path=None):
        """
        同时调整图像的对比度和亮度
        使用公式: new_pixel = alpha * old_pixel + beta

        Args:
            image_path (str): 输入图像路径或文件名
            alpha (float): 对比度控制参数 (通常在0.5-3.0之间)
                - > 1.0: 增加对比度
                - < 1.0: 降低对比度
                - = 1.0: 保持原始对比度
            beta (int): 亮度控制参数 (通常在-100到100之间)
                - > 0: 增加亮度
                - < 0: 降低亮度
                - = 0: 保持原始亮度
            output_path (str, optional): 输出路径，如果为None则自动生成

        Returns:
            str or None: 成功时返回输出路径，失败时返回None
        """
        try:
            # 获取完整输入路径
            full_input_path = self._get_full_path(image_path, is_output=False)

            # 加载图像
            image = self._load_image(full_input_path)

            # 应用对比度和亮度调整
            # 使用OpenCV的convertScaleAbs函数，它会自动处理数值范围
            adjusted_image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

            # 生成输出路径
            if output_path is None:
                base_name = os.path.splitext(os.path.basename(image_path))[0]
                extension = os.path.splitext(image_path)[1]
                adjust_suffix = f"_adj_a{alpha:.1f}_b{beta:+d}"
                output_path = f"{base_name}{adjust_suffix}{extension}"

            output_full_path = self._get_full_path(output_path, is_output=True)

            # 创建输出目录（如果不存在）
            output_dir = os.path.dirname(output_full_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # 保存结果
            success = cv2.imwrite(output_full_path, adjusted_image)

            if success:
                print(f"对比度和亮度调整完成!")
                print(f"输入图像: {full_input_path}")
                print(f"对比度因子(alpha): {alpha}")
                print(f"亮度偏移(beta): {beta}")
                print(f"输出图像: {output_full_path}")
                print(f"图像尺寸: {adjusted_image.shape}")
                return output_full_path
            else:
                print(f"保存图像失败: {output_full_path}")
                return None

        except Exception as e:
            print(f"调整对比度和亮度失败: {str(e)}")
            return None

    def apply_color_filter(self, image_path, color, intensity=1.0, preserve_blacks=True):
        """
        为图像应用颜色滤镜

        Args:
            image_path (str): 图像文件路径或文件名
            color (tuple): RGB颜色值，例如 (255, 0, 0) 表示红色
            intensity (float): 颜色强度，0-1之间，1为完全着色
            preserve_blacks (bool): 是否保持黑色区域不变

        Returns:
            numpy.ndarray: 处理后的图像数组，如果失败返回None
        """
        try:
            full_path = self._get_full_path(image_path, is_output=False)
            image = self._load_image(full_path)

            # 转换为浮点数进行处理
            image_float = image.astype(np.float32)

            if preserve_blacks:
                # 创建掩码，识别非黑色区域（阈值可调整）
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                mask = gray > 10  # 阈值，可以根据需要调整

                # 应用颜色滤镜，只对非黑色区域
                for i in range(3):  # BGR通道
                    channel_color = color[2-i] * intensity  # OpenCV使用BGR顺序
                    # 将白色区域替换为指定颜色
                    image_float[:, :, i] = np.where(mask,
                                                  image_float[:, :, i] / 255.0 * channel_color,
                                                  image_float[:, :, i])
            else:
                # 直接应用颜色滤镜到整个图像
                for i in range(3):
                    channel_color = color[2-i] * intensity
                    image_float[:, :, i] = image_float[:, :, i] / 255.0 * channel_color

            # 确保值在有效范围内
            result = np.clip(image_float, 0, 255).astype(np.uint8)
            return result

        except Exception as e:
            print(f"应用颜色滤镜失败: {str(e)}")
            return None

    def blend_images(self, images, weights=None, blend_mode='normal'):
        """
        混合多个图像

        Args:
            images (list): 图像数组列表
            weights (list, optional): 每个图像的权重（透明度），默认均等
            blend_mode (str): 混合模式 ('normal', 'additive', 'screen')

        Returns:
            numpy.ndarray: 混合后的图像
        """
        if not images:
            raise ValueError("图像列表不能为空")

        if weights is None:
            weights = [1.0 / len(images)] * len(images)
        elif len(weights) != len(images):
            raise ValueError("权重数量必须与图像数量一致")

        # 确保所有图像尺寸一致
        target_shape = images[0].shape
        for i, img in enumerate(images):
            if img.shape != target_shape:
                images[i] = cv2.resize(img, (target_shape[1], target_shape[0]))

        # 初始化结果图像
        result = np.zeros(target_shape, dtype=np.float32)

        if blend_mode == 'normal':
            # 正常混合（加权平均）
            for img, weight in zip(images, weights):
                result += img.astype(np.float32) * weight
        elif blend_mode == 'additive':
            # 叠加混合
            for img, weight in zip(images, weights):
                result += img.astype(np.float32) * weight
        elif blend_mode == 'screen':
            # 屏幕混合模式
            result = np.ones(target_shape, dtype=np.float32) * 255
            for img, weight in zip(images, weights):
                img_norm = img.astype(np.float32) / 255.0
                result_norm = result / 255.0
                result = (1 - (1 - result_norm) * (1 - img_norm * weight)) * 255

        return np.clip(result, 0, 255).astype(np.uint8)

    def get_color_scheme(self, scheme='rainbow', num_colors=None):
        """
        获取预定义的配色方案

        Args:
            scheme (str): 配色方案名称 ('rainbow', 'primary', 'neon', 'pastel')
            num_colors (int, optional): 需要的颜色数量，如果为None则返回所有颜色

        Returns:
            list: RGB颜色列表
        """
        schemes = {
            'rainbow': [
                (255, 0, 0),     # 红
                (255, 127, 0),   # 橙
                (255, 255, 0),   # 黄
                (0, 255, 0),     # 绿
                (0, 255, 255),   # 青
                (0, 0, 255),     # 蓝
                (127, 0, 255),   # 紫
            ],
            'primary': [
                (255, 0, 0),     # 红
                (0, 255, 0),     # 绿
                (0, 0, 255),     # 蓝
                (255, 255, 0),   # 黄
                (255, 0, 255),   # 洋红
                (0, 255, 255),   # 青
            ],
            'neon': [
                (255, 20, 147),  # 深粉红
                (0, 255, 127),   # 春绿
                (255, 69, 0),    # 橙红
                (50, 205, 50),   # 酸橙绿
                (255, 215, 0),   # 金色
                (138, 43, 226),  # 蓝紫色
                (0, 191, 255),   # 深天蓝
            ],
            'pastel': [
                (255, 182, 193), # 浅粉红
                (173, 216, 230), # 浅蓝
                (144, 238, 144), # 浅绿
                (255, 255, 224), # 浅黄
                (221, 160, 221), # 梅红
                (175, 238, 238), # 淡青
            ]
        }

        colors = schemes.get(scheme, schemes['rainbow'])

        if num_colors is not None:
            if num_colors <= len(colors):
                return colors[:num_colors]
            else:
                # 如果需要更多颜色，通过插值生成
                extended_colors = []
                for i in range(num_colors):
                    idx = i * (len(colors) - 1) / (num_colors - 1)
                    idx_floor = int(idx)
                    idx_ceil = min(idx_floor + 1, len(colors) - 1)

                    if idx_floor == idx_ceil:
                        extended_colors.append(colors[idx_floor])
                    else:
                        # 线性插值
                        ratio = idx - idx_floor
                        color1 = np.array(colors[idx_floor])
                        color2 = np.array(colors[idx_ceil])
                        interpolated = color1 + ratio * (color2 - color1)
                        extended_colors.append(tuple(interpolated.astype(int)))

                return extended_colors

        return colors

    def create_colored_overlay(self, image_paths, output_path,
                             color_scheme='rainbow', transparency=0.7,
                             individual_outputs=True, blend_mode='normal'):
        """
        创建彩色叠加图像

        Args:
            image_paths (list): 图像路径列表
            output_path (str): 输出叠加图像的路径
            color_scheme (str): 配色方案名称
            transparency (float): 透明度 (0-1)，值越小越透明
            individual_outputs (bool): 是否同时输出单独的着色图像
            blend_mode (str): 混合模式

        Returns:
            bool: 处理是否成功
        """
        try:
            if not image_paths:
                print("错误: 图像路径列表为空")
                return False

            # 获取配色方案
            colors = self.get_color_scheme(color_scheme, len(image_paths))

            print(f"开始处理 {len(image_paths)} 张图像...")
            print(f"使用配色方案: {color_scheme}")
            print(f"透明度: {transparency}")

            colored_images = []

            # 为每张图像应用不同颜色滤镜
            for i, (image_path, color) in enumerate(zip(image_paths, colors)):
                print(f"处理图像 {i+1}/{len(image_paths)}: {image_path}")
                print(f"  应用颜色: RGB{color}")

                # 应用颜色滤镜
                colored_img = self.apply_color_filter(image_path, color, intensity=1.0)
                if colored_img is None:
                    print(f"  处理失败，跳过图像: {image_path}")
                    continue

                colored_images.append(colored_img)

                # 保存单独的着色图像（如果需要）
                if individual_outputs:
                    base_name = os.path.splitext(os.path.basename(image_path))[0]
                    individual_output = self._get_full_path(
                        f"{base_name}_colored_{color_scheme}_{i}.bmp",
                        is_output=True
                    )
                    cv2.imwrite(individual_output, colored_img)
                    print(f"  已保存着色图像: {individual_output}")

            if not colored_images:
                print("错误: 没有成功处理的图像")
                return False

            # 设置混合权重（考虑透明度）
            weights = [transparency / len(colored_images)] * len(colored_images)

            # 混合图像
            print("混合图像...")
            blended_image = self.blend_images(colored_images, weights, blend_mode)

            # 保存混合结果
            output_full_path = self._get_full_path(output_path, is_output=True)
            success = cv2.imwrite(output_full_path, blended_image)

            if success:
                print(f"混合图像已保存: {output_full_path}")
                print(f"图像尺寸: {blended_image.shape}")
                return True
            else:
                print(f"保存混合图像失败: {output_full_path}")
                return False

        except Exception as e:
            print(f"创建彩色叠加图像失败: {str(e)}")
            return False


# 使用示例
if __name__ == "__main__":
    # 方式1：初始化时设置文件夹
    processor = ImageProcessor(
        image_folder="C:/Users/galaxyrio/Desktop/meta_test_250910/position",     # 输入图片文件夹
        output_folder="C:/Users/galaxyrio/Desktop/meta_test_250910/position"    # 输出结果文件夹
    )

    original_filename = "1535.bmp"  # 包含噪点的原始图像文件名
    noise_filename = "noise.bmp"           # 噪点图像文件名
    output_filename = "1535denoised_result.bmp"        # 输出结果文件名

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

    # 彩色叠加示例
    print("\n" + "="*60)
    print("彩色叠加功能演示")
    print("="*60)

    denoised_images = ["1535_ds.bmp", "1550_ds.bmp", "1650_ds.bmp", "1710_ds.bmp"]

    # 创建彩色叠加图像
    overlay_success = processor.create_colored_overlay(
        image_paths=denoised_images,
        output_path="metalens_overlay_rainbow.bmp",
        color_scheme='rainbow',  # 使用彩虹配色
        transparency=0.6,        # 60%透明度
        individual_outputs=True, # 同时输出单独着色的图像
        blend_mode='normal'      # 正常混合模式
    )

    if overlay_success:
        print("✓ 彩色叠加图像创建成功!")
    else:
        print("✗ 彩色叠加图像创建失败")
