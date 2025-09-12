#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金属透镜图像去噪处理程序
使用图像处理工具类对多个金属透镜图像进行批量去噪处理
"""

import os
from image_tool import ImageProcessor


def process_metalens_images():
    """
    处理金属透镜图像，去除噪声
    """
    # 设置文件路径
    image_folder = "C:/Users/galaxyrio/Desktop/meta_test_250910/position"
    output_folder = image_folder  # 输出到同一文件夹

    # 原始图像文件名列表（不含扩展名）
    original_filenames = ["1535", "1550", "1650", "1710"]
    noise_filename = "noise"
    file_extension = ".bmp"
    output_suffix = "_ds"

    # 创建图像处理器实例
    processor = ImageProcessor(
        image_folder=image_folder,
        output_folder=output_folder
    )

    print("=" * 60)
    print("金属透镜图像去噪处理程序")
    print("=" * 60)
    print(f"输入文件夹: {image_folder}")
    print(f"噪声文件: {noise_filename}{file_extension}")
    print(f"待处理图像: {original_filenames}")
    print(f"输出后缀: {output_suffix}")
    print("=" * 60)

    # 检查噪声文件是否存在
    noise_file_path = os.path.join(image_folder, noise_filename + file_extension)
    if not os.path.exists(noise_file_path):
        print(f"错误: 噪声文件不存在 - {noise_file_path}")
        return False

    successful_count = 0
    failed_count = 0

    # 批量处理每张图像
    for filename in original_filenames:
        print(f"\n处理图像: {filename}")
        print("-" * 40)

        # 构建文件名
        original_file = filename + file_extension
        output_file = filename + output_suffix + file_extension

        # 检查原始文件是否存在
        original_file_path = os.path.join(image_folder, original_file)
        if not os.path.exists(original_file_path):
            print(f"警告: 原始文件不存在 - {original_file}")
            failed_count += 1
            continue

        # 执行去噪处理
        success = processor.subtract_noise(
            original_image_path=original_file,
            noise_image_path=noise_filename + file_extension,
            output_path=output_file,
            method='absolute',  # 使用绝对差值方法
            clip_values=True
        )

        if success:
            successful_count += 1
            print(f"✓ 成功处理: {filename} -> {filename + output_suffix}")

            # 显示处理后图像信息
            info = processor.get_image_info(output_file)
            if info:
                print(f"  输出图像尺寸: {info['width']} x {info['height']}")
                print(f"  文件大小: {info['file_size']} 字节")
        else:
            failed_count += 1
            print(f"✗ 处理失败: {filename}")

    # 输出处理结果统计
    print("\n" + "=" * 60)
    print("处理结果统计:")
    print(f"成功处理: {successful_count} 张图像")
    print(f"处理失败: {failed_count} 张图像")
    print(f"总计图像: {len(original_filenames)} 张")
    print("=" * 60)

    return successful_count == len(original_filenames)


def list_files_in_directory(directory_path):
    """
    列出指定目录中的文件，用于调试

    Args:
        directory_path (str): 目录路径
    """
    print(f"\n目录内容: {directory_path}")
    print("-" * 50)

    if not os.path.exists(directory_path):
        print("目录不存在!")
        return

    try:
        files = os.listdir(directory_path)
        bmp_files = [f for f in files if f.lower().endswith('.bmp')]

        if bmp_files:
            print("找到的BMP文件:")
            for file in sorted(bmp_files):
                file_path = os.path.join(directory_path, file)
                file_size = os.path.getsize(file_path)
                print(f"  {file} ({file_size} 字节)")
        else:
            print("未找到BMP文件")

        print(f"总共找到 {len(files)} 个文件，{len(bmp_files)} 个BMP文件")

    except Exception as e:
        print(f"读取目录失败: {str(e)}")


if __name__ == "__main__":
    try:
        # 可选：列出目录内容进行调试
        image_dir = "C:/Users/galaxyrio/Desktop/meta_test_250910/position"
        print("开始处理前，先检查目录内容...")
        list_files_in_directory(image_dir)

        # 执行主处理功能
        success = process_metalens_images()

        if success:
            print("\n🎉 所有图像处理完成!")
        else:
            print("\n⚠️  部分图像处理失败，请检查错误信息")

    except KeyboardInterrupt:
        print("\n用户中断处理")
    except Exception as e:
        print(f"\n程序执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
