import os
import numpy as np
import tifffile as tiff
from skimage import measure
import cv2
import re
import matplotlib

# 无GUI后端，避免Tk依赖
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =========================
# 用户配置区（按需修改）
# =========================
SCATTER_PATH = r'E:\LC WCA PEIZHUN 1'
FLUOR_PATH = r'E:\LC FLUOR WCA PIZHUN 1'
SCATTER_MASK_PATH = r'E:\LC S Mask.tif'
FLUOR_MASK_PATH = r'E:\LC F Mask.tif'
OUTPUT_PATH = r'E:\LWGA\SIGAL CELL'

IMAGE_FORMAT = "tif"   # tif/png/jpg...
TARGET_SIZE = 256      # 输出单细胞图统一尺寸


def natural_sort_key(s):
    """自然排序key函数"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def get_user_input():
    """无GUI版本输入"""
    scatter_path = SCATTER_PATH
    fluor_path = FLUOR_PATH
    scatter_mask_path = SCATTER_MASK_PATH
    fluor_mask_path = FLUOR_MASK_PATH
    output_path = OUTPUT_PATH
    image_format = IMAGE_FORMAT
    target_size = TARGET_SIZE

    print("检查文件路径...")
    paths = {
        '散射图像': scatter_path,
        '荧光图像': fluor_path,
        '散射mask': scatter_mask_path,
        '荧光mask': fluor_mask_path
    }

    for name, path in paths.items():
        if os.path.exists(path):
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: {path} - 路径不存在!")

    return scatter_path, fluor_path, scatter_mask_path, fluor_mask_path, output_path, image_format, target_size


def extract_cell_with_window(original_image, labeled_mask, cell_id, center, target_size=256):
    """
    用给定中心与固定窗口裁剪细胞；仅保留掩膜内像素，其他置零。
    center: (row, col) 浮点坐标
    """
    h, w = original_image.shape[:2]
    cy, cx = center
    half = target_size / 2.0

    row_start = int(round(cy - half))
    col_start = int(round(cx - half))
    row_end = row_start + target_size
    col_end = col_start + target_size

    out = np.zeros((target_size, target_size), dtype=original_image.dtype)

    # 计算源/目标的重叠区域
    src_r0 = max(0, row_start)
    src_c0 = max(0, col_start)
    src_r1 = min(h, row_end)
    src_c1 = min(w, col_end)

    dst_r0 = src_r0 - row_start
    dst_c0 = src_c0 - col_start
    dst_r1 = dst_r0 + (src_r1 - src_r0)
    dst_c1 = dst_c0 + (src_c1 - src_c0)

    if src_r1 > src_r0 and src_c1 > src_c0:
        sub_img = original_image[src_r0:src_r1, src_c0:src_c1]
        sub_mask = (labeled_mask[src_r0:src_r1, src_c0:src_c1] == cell_id)
        out_slice = out[dst_r0:dst_r1, dst_c0:dst_c1]
        out_slice[sub_mask] = sub_img[sub_mask]

    return out


def load_mask_file(mask_path, mask_name="mask"):
    """加载mask文件，支持多种格式"""
    print(f"\n加载{mask_name}: {mask_path}")

    if not os.path.exists(mask_path):
        print(f"  ✗ 文件不存在: {mask_path}")
        return None

    try:
        if mask_path.lower().endswith(('.tif', '.tiff')):
            mask = tiff.imread(mask_path)
            print(f"  ✓ 使用tifffile加载成功")
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"  ✗ OpenCV无法读取文件")
                return None
            print(f"  ✓ 使用OpenCV加载成功")

        if mask.ndim > 2:
            # 如果是多通道，取第一通道
            mask = mask[..., 0]

        print(f"  mask形状: {mask.shape}")
        print(f"  数据类型: {mask.dtype}")
        print(f"  数值范围: {mask.min()} ~ {mask.max()}")

        return mask

    except Exception as e:
        print(f"  ✗ 加载失败: {str(e)}")
        return None


def process_mask_and_find_cells(mask, mask_name="mask"):
    """
    处理mask并找到所有细胞
    兼容:
    1) 二值mask(0/255或0/1)
    2) 已标号mask(每个细胞不同ID)
    """
    print(f"\n处理{mask_name}...")

    if mask is None:
        print(f"  ✗ {mask_name}为空，跳过处理")
        return {}, None

    unique_values = np.unique(mask)
    print(f"{mask_name}唯一值(前20个): {unique_values[:20]}{' ...' if len(unique_values) > 20 else ''}")

    # 判断是否是二值图
    is_binary = len(unique_values) <= 2

    if is_binary:
        # 二值化
        binary_mask = (mask > 0).astype(np.uint8)
        labeled_mask = measure.label(binary_mask, connectivity=2)
        print("检测为二值mask，已进行连通域标号。")
    else:
        # 已标号mask：直接使用（背景建议为0）
        labeled_mask = mask.astype(np.int32)
        print("检测为已标号mask，直接使用原ID。")

    props = measure.regionprops(labeled_mask)
    print(f"找到 {len(props)} 个连通区域")

    cell_info_dict = {}
    valid_cell_count = 0

    for prop in props:
        cell_id = prop.label
        area = prop.area
        bbox = prop.bbox

        min_area = 100
        max_area = mask.size * 0.05

        if area < min_area:
            print(f"  跳过区域 {cell_id}: 面积过小 {area}")
            continue
        elif area > max_area:
            print(f"  跳过区域 {cell_id}: 面积过大 {area}")
            continue

        cell_info_dict[cell_id] = {
            'bbox': bbox,
            'centroid': prop.centroid,
            'area': area
        }
        valid_cell_count += 1
        print(f"  有效细胞 {cell_id}: 面积 {area}, 位置 {prop.centroid}")

    print(f"{mask_name}有效细胞数量: {valid_cell_count}")
    return cell_info_dict, labeled_mask


def visualize_cell_pairs_simple(fluor_cells, scatter_cells, cell_pairs, fluor_mask, scatter_mask, output_root):
    """简化版可视化 - 只显示已配对细胞并保存图像（修复左右编号不一致问题）"""
    print("\n生成细胞配对可视化图...")

    try:
        plt.close('all')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle(f'细胞配对可视化 - 共{len(cell_pairs)}对细胞', fontsize=16, fontweight='bold')

        ax1.imshow(fluor_mask, cmap='tab20')
        ax1.set_title(f'荧光Mask - 已配对{len(cell_pairs)}个细胞', fontsize=14, fontweight='bold')

        ax2.imshow(scatter_mask, cmap='tab20')
        ax2.set_title(f'散射Mask - 已配对{len(cell_pairs)}个细胞', fontsize=14, fontweight='bold')

        # 关键修复：按“配对顺序”统一编号，左右图使用同一个 pair_num
        for pair_idx, (fluor_id, scatter_id) in enumerate(cell_pairs.items(), 1):
            pair_num = pair_idx

            if fluor_id in fluor_cells:
                y, x = fluor_cells[fluor_id]['centroid']
                ax1.text(
                    x, y, f'{pair_num}', fontsize=10, fontweight='bold',
                    color='white', ha='center', va='center',
                    bbox=dict(boxstyle="circle,pad=0.3", facecolor='red', alpha=0.8)
                )

            if scatter_id in scatter_cells:
                y, x = scatter_cells[scatter_id]['centroid']
                ax2.text(
                    x, y, f'{pair_num}', fontsize=10, fontweight='bold',
                    color='white', ha='center', va='center',
                    bbox=dict(boxstyle="circle,pad=0.3", facecolor='blue', alpha=0.8)
                )

        for ax in [ax1, ax2]:
            ax.set_xlabel('X坐标', fontsize=12)
            ax.set_ylabel('Y坐标', fontsize=12)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = os.path.join(output_root, 'cell_pairing_visualization.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  配对可视化图已保存: {output_path}")

    except Exception as e:
        print(f"生成可视化图像时出错: {str(e)}")
        import traceback
        traceback.print_exc()


def show_cell_ids_dialog(fluor_cells, scatter_cells, cell_pairs):
    """显示细胞ID信息（控制台版）"""
    print("\n显示细胞配对信息...")

    print("\n" + "=" * 50)
    print("细胞配对信息")
    print("=" * 50)

    print(f"\n荧光Mask中的细胞ID: {sorted(fluor_cells.keys())}")
    print(f"散射Mask中的细胞ID: {sorted(scatter_cells.keys())}")

    print(f"\n成功配对 {len(cell_pairs)} 对细胞:")
    print("-" * 40)

    for i, (fluor_id, scatter_id) in enumerate(cell_pairs.items(), 1):
        print(f"配对 {i:2d}: 荧光细胞{fluor_id:3d} ←→ 散射细胞{scatter_id:3d}")

    print("-" * 40)
    print(f"\n统计信息:")
    print(f"- 荧光Mask细胞总数: {len(fluor_cells)}")
    print(f"- 散射Mask细胞总数: {len(scatter_cells)}")
    print(f"- 成功配对数量: {len(cell_pairs)}")
    print(f"- 未配对荧光细胞: {len(fluor_cells) - len(cell_pairs)}")
    print(f"- 未配对散射细胞: {len(scatter_cells) - len(cell_pairs)}")


def find_cell_pairs_by_overlap(fluor_cells, scatter_cells, fluor_mask, scatter_mask):
    """基于最大重叠面积进行细胞配对（1对1）"""
    print("\n基于重叠面积进行细胞配对...")

    matches = {}
    used_scatter_ids = set()

    for fluor_id, fluor_info in fluor_cells.items():
        fluor_bbox = fluor_info['bbox']
        min_row, min_col, max_row, max_col = fluor_bbox

        best_scatter_id = None
        max_overlap = 0

        for scatter_id, scatter_info in scatter_cells.items():
            if scatter_id in used_scatter_ids:
                continue

            scatter_bbox = scatter_info['bbox']
            s_min_row, s_min_col, s_max_row, s_max_col = scatter_bbox

            overlap_min_row = max(min_row, s_min_row)
            overlap_min_col = max(min_col, s_min_col)
            overlap_max_row = min(max_row, s_max_row)
            overlap_max_col = min(max_col, s_max_col)

            if overlap_min_row >= overlap_max_row or overlap_min_col >= overlap_max_col:
                continue

            try:
                fluor_overlap = (fluor_mask[overlap_min_row:overlap_max_row, overlap_min_col:overlap_max_col] == fluor_id)
                scatter_overlap = (scatter_mask[overlap_min_row:overlap_max_row, overlap_min_col:overlap_max_col] == scatter_id)

                overlap_area = np.logical_and(fluor_overlap, scatter_overlap).sum()

                if overlap_area > max_overlap and overlap_area > 0:
                    max_overlap = overlap_area
                    best_scatter_id = scatter_id
            except Exception:
                continue

        if best_scatter_id is not None:
            matches[fluor_id] = best_scatter_id
            used_scatter_ids.add(best_scatter_id)
            print(f"  配对成功: 荧光{fluor_id} → 散射{best_scatter_id}, 重叠面积: {max_overlap}")
        else:
            print(f"  配对失败: 荧光{fluor_id} 未找到匹配的散射细胞")

    print(f"\n成功配对: {len(matches)} 对细胞")
    return matches


def process_single_channel(cell_pairs, image_files, image_dir, labeled_mask, scatter_cells, output_dir, channel_name, target_size):
    """处理单个通道的所有图像（中心窗口由散射质心决定）"""
    print(f"\n开始处理{channel_name}通道...")
    print(f"找到 {len(image_files)} 张{channel_name}图像")

    for frame_idx, image_file in enumerate(image_files):
        image_path_full = os.path.join(image_dir, image_file)
        print(f"\n处理{channel_name}帧 {frame_idx}: {image_file}")

        try:
            if image_path_full.lower().endswith(('.tif', '.tiff')):
                image = tiff.imread(image_path_full)
            else:
                image = cv2.imread(image_path_full, cv2.IMREAD_UNCHANGED)

            if image is None:
                print(f"  跳过: 无法读取图像 {image_path_full}")
                continue

            if image.ndim > 2:
                # 若为多通道，转灰度
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            image_dtype = image.dtype
            print(f"  {channel_name}图像数据类型: {image_dtype}")

            for pair_idx, (fluor_id, scatter_id) in enumerate(cell_pairs.items()):
                if channel_name == "荧光":
                    cell_id = fluor_id
                    center = scatter_cells[scatter_id]['centroid']  # 仍用散射质心作为共享中心
                else:
                    cell_id = scatter_id
                    center = scatter_cells[scatter_id]['centroid']

                cell_img = extract_cell_with_window(
                    image, labeled_mask, cell_id, center, target_size
                )

                cell_dir = os.path.join(output_dir, f'cell_{pair_idx + 1:03d}')
                frame_suffix = f'_frame{frame_idx:04d}'

                if channel_name == "荧光":
                    save_path = os.path.join(cell_dir, 'yingguang', f'fluor{frame_suffix}.tif')
                else:
                    save_path = os.path.join(cell_dir, 'sanshe', f'scatte{frame_suffix}.tif')

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                tiff.imwrite(save_path, cell_img)

            print(f"  完成 {len(cell_pairs)} 个细胞的{channel_name}第{frame_idx}帧提取")

        except Exception as e:
            print(f"处理{channel_name}帧 {frame_idx} 时出错: {str(e)}")
            continue


def main():
    """主函数"""
    print("=== 单细胞时序序列提取程序（保持原始bit深度）===")
    print("说明：保持原始像素尺寸和bit深度，仅用零填充到统一输出尺寸")

    scatter_path, fluor_path, scatter_mask_path, fluor_mask_path, output_path, image_format, target_size = get_user_input()

    print(f"\n输入参数:")
    print(f"散射图像路径: {scatter_path}")
    print(f"荧光图像路径: {fluor_path}")
    print(f"散射mask文件: {scatter_mask_path}")
    print(f"荧光mask文件: {fluor_mask_path}")
    print(f"输出路径: {output_path}")
    print(f"图像格式: {image_format}")
    print(f"输出图像尺寸: {target_size}x{target_size}像素")
    print(f"说明: 保持原始像素尺寸和bit深度，仅用零填充到统一输出尺寸")

    os.makedirs(output_path, exist_ok=True)

    print("\n读取和分析mask文件...")

    scatter_mask = load_mask_file(scatter_mask_path, "散射mask")
    fluor_mask = load_mask_file(fluor_mask_path, "荧光mask")

    if scatter_mask is None or fluor_mask is None:
        print("\n错误: 无法加载mask文件!")
        print("请检查:")
        print("1. 文件路径是否正确")
        print("2. 文件是否损坏")
        print("3. 文件格式是否支持")
        return

    try:
        fluor_cells, fluor_labeled = process_mask_and_find_cells(fluor_mask, "荧光mask")
        scatter_cells, scatter_labeled = process_mask_and_find_cells(scatter_mask, "散射mask")

        if not fluor_cells or not scatter_cells:
            print("\n错误: 其中一个mask没有找到有效细胞!")
            print("可能原因:")
            print("1. mask文件格式不正确")
            print("2. 细胞分割失败")
            print("3. 面积过滤阈值设置不当")
            return

        cell_pairs = find_cell_pairs_by_overlap(fluor_cells, scatter_cells, fluor_labeled, scatter_labeled)

        if not cell_pairs:
            print("\n错误: 没有找到任何配对的细胞!")
            return

        print(f"\n最终配对结果: {len(cell_pairs)} 对细胞")
        show_cell_ids_dialog(fluor_cells, scatter_cells, cell_pairs)

        print("\n开始生成可视化图像...")
        visualize_cell_pairs_simple(fluor_cells, scatter_cells, cell_pairs, fluor_labeled, scatter_labeled, output_path)

        print(f"已找到 {len(cell_pairs)} 对细胞配对，继续处理图像序列...")

    except Exception as e:
        print(f"处理mask文件时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return

    scatter_files = [f for f in os.listdir(scatter_path) if f.lower().endswith(f'.{image_format.lower()}')]
    fluor_files = [f for f in os.listdir(fluor_path) if f.lower().endswith(f'.{image_format.lower()}')]

    scatter_files.sort(key=natural_sort_key)
    fluor_files.sort(key=natural_sort_key)

    print(f"\n找到散射图像: {len(scatter_files)} 帧")
    print(f"找到荧光图像: {len(fluor_files)} 帧")

    total_cells = len(cell_pairs)
    print(f"\n开始为 {total_cells} 个细胞提取时序序列...")
    print(f"输出图像尺寸: {target_size}x{target_size}像素")
    print(f"保持原始bit深度")

    processing_info_file = os.path.join(output_path, 'cell_processing_info.txt')
    with open(processing_info_file, 'w', encoding='utf-8') as f:
        f.write("细胞处理信息（用于黏着斑分析）\n")
        f.write("=" * 50 + "\n")
        f.write(f"输出图像尺寸: {target_size}x{target_size}像素\n")
        f.write("说明: 保持原始像素尺寸和bit深度，仅用零填充到统一输出尺寸\n")
        f.write(f"散射图像帧数: {len(scatter_files)}\n")
        f.write(f"荧光图像帧数: {len(fluor_files)}\n")
        f.write("细胞编号\t荧光细胞ID\t散射细胞ID\t荧光原始尺寸\t散射原始尺寸\n")

    for pair_idx, (fluor_id, scatter_id) in enumerate(cell_pairs.items()):
        cell_dir = os.path.join(output_path, f'cell_{pair_idx + 1:03d}')
        os.makedirs(cell_dir, exist_ok=True)
        os.makedirs(os.path.join(cell_dir, 'sanshe'), exist_ok=True)
        os.makedirs(os.path.join(cell_dir, 'yingguang'), exist_ok=True)

        fluor_bbox_info = fluor_cells[fluor_id]['bbox']
        scatter_bbox_info = scatter_cells[scatter_id]['bbox']
        fluor_size = f"{fluor_bbox_info[2] - fluor_bbox_info[0]}x{fluor_bbox_info[3] - fluor_bbox_info[1]}"
        scatter_size = f"{scatter_bbox_info[2] - scatter_bbox_info[0]}x{scatter_bbox_info[3] - scatter_bbox_info[1]}"

        with open(processing_info_file, 'a', encoding='utf-8') as f:
            f.write(f"{pair_idx + 1}\t{fluor_id}\t{scatter_id}\t{fluor_size}\t{scatter_size}\n")

    process_single_channel(cell_pairs, fluor_files, fluor_path, fluor_labeled,
                           scatter_cells, output_path, "荧光", target_size)

    process_single_channel(cell_pairs, scatter_files, scatter_path, scatter_labeled,
                           scatter_cells, output_path, "散射", target_size)

    print(f"\n=== 处理完成 ===")
    print(f"散射图像处理: {len(scatter_files)} 帧")
    print(f"荧光图像处理: {len(fluor_files)} 帧")
    print(f"成功提取: {len(cell_pairs)} 个细胞的完整时序序列")
    print(f"处理信息已保存: {processing_info_file}")
    print("\n重要说明:")
    print("- 保持原始像素尺寸和bit深度，不进行缩放和bit转换")
    print("- 仅用零填充到统一输出尺寸，便于后续处理")
    print("- 荧光和散射图像分别独立处理，帧数可以不同")
    print("- 原始尺寸信息已保存，可用于黏着斑分析")


if __name__ == "__main__":
    main()