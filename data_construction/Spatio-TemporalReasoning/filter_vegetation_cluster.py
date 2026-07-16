import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
import cv2

# ================== 基本配置 ==================

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_vegetation_cluster_hbb_box_metadata.json'

# 目标 dst 类别（1=vegetation, 2=non-vegetated surface, 3=water）
TARGET_DST_IDS = {1, 2, 3}
AREA_THRESHOLD = 10000   # 最小保留的像素面积


# ================== 工具函数 ==================

def get_mask_parent_paths(path_root):
    """
    遍历前两级文件夹，返回所有包含 .png 图片的二级目录路径。
    """
    mask_parent_paths = []

    # 遍历第一级文件夹
    for level1 in os.listdir(path_root):
        level1_path = os.path.join(path_root, level1)
        if not os.path.isdir(level1_path):
            continue

        # 遍历第二级文件夹
        for level2 in os.listdir(level1_path):
            level2_path = os.path.join(level1_path, level2)
            if not os.path.isdir(level2_path):
                continue

            # 检查第三级是否包含 png 文件
            contains_png = False
            for root, _, files in os.walk(level2_path):
                for f in files:
                    if f.lower().endswith('.png'):
                        contains_png = True
                        break
                if contains_png:
                    break

            if contains_png:
                mask_parent_paths.append(level2_path)

    return mask_parent_paths


def extract_time_stamp(filename):
    """
    参数:
        filename (os.path): /path/to/xxxx_2010_2013.png
    返回:
        start, end (str, str)
    """
    base = os.path.splitext(os.path.basename(filename))[0]  # 去除扩展名
    parts = base.rsplit('_', 2)  # 从右侧最多切 2 次
    if len(parts) < 3:
        return "", ""
    _, t0, t1 = parts
    return str(t0), str(t1)


def _read_mask_as_array(mask_path):
    """
    读取掩码为 numpy 数组（整数类型），兼容 P/L/RGB 等模式。
    """
    img = Image.open(mask_path)
    if img.mode in ("P", "L", "I;16"):
        arr = np.array(img)
    elif img.mode in ("RGB", "RGBA"):
        arr = np.array(img.convert("L"))
    else:
        arr = np.array(img.convert("L"))
    return arr.astype(np.int32)


def find_longest_span_mask(mask_paths):
    """
    输入一个目录内所有 png 路径，返回：
      longest_rec: {"path", "t0", "t1", "span"}
      others:      [同结构，不含 longest_rec]
    """
    records = []
    for p in mask_paths:
        t0, t1 = extract_time_stamp(p)
        if t0 == "" or t1 == "":
            continue
        try:
            t0_i = int(t0)
            t1_i = int(t1)
        except ValueError:
            continue
        span = t1_i - t0_i
        records.append({"path": p, "t0": t0_i, "t1": t1_i, "span": span})

    if not records:
        return None, []

    # 按跨度优先，其次按 t0 升序，t1 降序（保证 2005_2023 这种会被选中）
    records.sort(key=lambda r: (-r["span"], r["t0"], -r["t1"]))
    longest_rec = records[0]
    others = records[1:]
    return longest_rec, others

def normalize_to_999(x, max_v):
    # max_v 是 W-1 或 H-1
    return int(round(999 * x / max_v))

# ================== 聚类 & HBB 提取 ==================

def extract_clusters_from_mask(mask_path,
                               target_dst_ids=TARGET_DST_IDS,
                               box_area_threshold=AREA_THRESHOLD):
    """
    从单张 change semantic mask 里提取 dst_id ∈ target_dst_ids 的 cluster，
    返回形如：
    {
        "mask_name": mask_path,
        "time_0": "2005",
        "time_1": "2023",
        "HBB_Box": [[xmin, ymin, xmax, ymax], ...]
    }
    """
    arr = _read_mask_as_array(mask_path)
    h, w = arr.shape

    # 有效编码: 10~99，排除 0/255 等无意义值
    valid = (arr >= 10) & (arr <= 99)

    # 解码出 src_id 和 dst_id
    src_ids = arr // 10  # 十位：src_id
    dst_ids = arr % 10  # 个位：dst_id

    # 只保留真实发生变化的像素：src_id != dst_id
    changed = valid & (src_ids != dst_ids)

    # 构造二值图：在 dst_id ∈ {4,5} 且 src_id != dst_id 的像素置为 255
    binary = np.zeros_like(arr, dtype=np.uint8)
    mask_target = changed & np.isin(dst_ids, list(target_dst_ids))
    binary[mask_target] = 255

    # 如果没有目标像素，直接返回空
    if binary.max() == 0:
        t0, t1 = extract_time_stamp(mask_path)
        return {
            "mask_name": mask_path,
            "time_0": t0,
            "time_1": t1,
            "HBB_Box": [],
            "clusters": []
        }

    # 可选：形态学闭运算，合并相邻的小块，让 cluster 更连贯
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 8 邻域连通域分析
    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)

    hbb_list = []
    cluster_stats = []
    for lab in range(1, num_labels):  # 0 是背景
        ys, xs = np.where(labels == lab)
        if len(ys) == 0:
            continue

        # cluster_area：真实前景像素数（这个 label 的像素个数）
        cluster_area = int(len(ys))

        # HBB Box 坐标
        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())

        # box_area：HBB Box 覆盖的矩形区域面积
        box_area = int((x_max - x_min + 1) * (y_max - y_min + 1))

        # 用 box_area 过滤小框
        if box_area < box_area_threshold:
            continue

        # fill_ratio：cluster 在 Box 里的占比
        fill_ratio = float(cluster_area / box_area) if box_area > 0 else 0.0

        xmin_n = normalize_to_999(int(x_min), w - 1)
        ymin_n = normalize_to_999(int(y_min), h - 1)
        xmax_n = normalize_to_999(int(x_max), w - 1)
        ymax_n = normalize_to_999(int(y_max), h - 1)

        # 记录到列表中
        bbox = [xmin_n, ymin_n, xmax_n, ymax_n]
        hbb_list.append(bbox)
        cluster_stats.append({
            "bbox": bbox,
            "cluster_area": cluster_area,
            "box_area": box_area,
            "fill_ratio": fill_ratio
        })

    t0, t1 = extract_time_stamp(mask_path)

    return {
        "mask_name": mask_path,
        "time_0": t0,
        "time_1": t1,
        "HBB_Box": hbb_list,
        "clusters": cluster_stats
    }


# ================== 主流程 ==================

def main():
    mask_parent_paths = get_mask_parent_paths(data_path_root)
    print(f"发现包含 png 的二级目录数量: {len(mask_parent_paths)}")

    all_metadata = []

    for parent in tqdm(mask_parent_paths, desc="Processing parent folders"):
        # 收集该 parent 下的所有 png mask
        mask_paths = []
        for root, _, files in os.walk(parent):
            for f in files:
                if f.lower().endswith(".png"):
                    mask_paths.append(os.path.join(root, f))

        if not mask_paths:
            continue

        # 只取时间跨度最长的一张（通常是类似 2005_2023 的总 mask）
        longest_rec, _ = find_longest_span_mask(mask_paths)
        if longest_rec is None:
            continue

        mask_path = longest_rec["path"]
        rec = extract_clusters_from_mask(mask_path)

        # 不管 HBB_Box 是否为空，都可以记录，方便后处理过滤
        all_metadata.append(rec)

    # 写出 JSON
    with open(output_name, "w") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"已保存结果到: {output_name}")
    print(f"共处理总 mask 数量: {len(all_metadata)}")


if __name__ == "__main__":
    main()