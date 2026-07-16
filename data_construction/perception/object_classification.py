import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_object_classification_hbb_box.json'

# ================== 工具函数 ==================

def get_mask_parent_paths(path_root):
    """
    遍历前两级文件夹，返回所有包含 .png 图片的二级目录路径。

    参数:
        path_root (str): 根目录路径，例如 /path/to/DynamicVL/test/cd_sem_masks

    返回:
        list[str]: 所有包含 .png 图片的目录路径列表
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

            # 检查第三级是否包含tif文件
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
        filename (os.path): 根目录路径，例如 /path/to/DynamicVL/test/images/xxxx_2010_2013.png

    返回:
        start, end (str, str)
    """
    base = os.path.splitext(os.path.basename(filename))[0]  # 去除扩展名
    parts = base.rsplit('_', 2)  # 从右侧最多切 2 次
    if len(parts) < 3:
        # 找不到两个下划线段，返回空字符串占位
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
        # RGB 情况通常不是语义掩码，这里仍转灰度保险
        arr = np.array(img.convert("L"))
    else:
        arr = np.array(img.convert("L"))
    return arr.astype(np.int32)

def _build_index_to_name(land_cover_index):
    """
    将 {'vegetation':1, ...} 反转为 {1:'vegetation', ...}
    """
    return {v: k for k, v in land_cover_index.items()}

def _decode_transitions(unique_vals, idx2name):
    """
    从唯一像素值集合里解析变化映射：
       12 -> 1 到 2
    仅保留十位和个位都在 idx2name 中且十位 != 个位 的值。
    返回：{src_name: set([dst_name, ...]), ...}
    """
    change_map = {}
    valid_indices = set(idx2name.keys())

    for v in unique_vals:
        # 忽略明显的无效值（如 0、255 或个位/十位为 0 的情况）
        if v < 11 or v > 99:
            continue
        src = v // 10
        dst = v % 10
        if src == dst:
            continue
        if (src in valid_indices) and (dst in valid_indices):
            src_name = idx2name[src]
            dst_name = idx2name[dst]
            change_map.setdefault(src_name, set()).add(dst_name)
    return change_map

def normalize_to_999(x, max_v):
    """
    像素坐标 -> 0~999 范围
    max_v: 对应维度的最大下标，比如 W-1 / H-1
    """
    if max_v <= 0:
        return 0
    return int(round(999 * x / max_v))

def denorm_from_999(v, max_v):
    """
    反归一化：0~999 -> 像素坐标
    """
    if max_v <= 0:
        return 0
    return int(round(v / 999.0 * max_v))

def area_threshold_for_dst(dst_id):
    """
    根据目标地物类别设置不同面积阈值：
      - vegetation(1), non-vegetated surface(2):  >= 10000
      - water(3), buildings(4), playground(5):  >= 2000
    """
    if dst_id in (land_cover_index['vegetation'],
                  land_cover_index['non-vegetated surface']):
        return 10000
    elif dst_id in (land_cover_index['water'],
                    land_cover_index['buildings'],
                    land_cover_index['playground']):
        return 2000
    else:
        # 不在已知类别里就给一个很大的阈值，相当于全部过滤掉
        return 999999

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

# ================== 主逻辑 ==================

def process_one_mask(mask_path, t0, t1):
    """
    对单个中间时间段的 change mask 做：
      - 按 dst_id 生成二值图
      - 做连通域
      - 面积阈值 + HBB 覆盖率 >= 0.9
      - 返回 target_land_cover 字典（若全空则返回 None）
    """
    arr = _read_mask_as_array(mask_path)
    h, w = arr.shape

    target_land_cover = {name: [] for name in land_cover_list}

    for land_name, dst_id in land_cover_index.items():
        # 根据 dst_id 筛选：个位数 == dst_id
        dst_mask = (arr % 10 == dst_id) & (arr > 0)
        if not dst_mask.any():
            continue

        binary = dst_mask.astype(np.uint8)
        num_labels, label_map = cv2.connectedComponents(binary, connectivity=8)

        area_th = area_threshold_for_dst(dst_id)

        for label_id in range(1, num_labels):
            ys, xs = np.where(label_map == label_id)
            if ys.size == 0:
                continue

            comp_area = ys.size
            if comp_area < area_th:
                continue

            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()

            box_w = x_max - x_min + 1
            box_h = y_max - y_min + 1
            box_area = box_w * box_h
            if box_area <= 0:
                continue

            coverage = comp_area / float(box_area)
            if coverage < 0.85:
                # 该 HBB 内 dst 像素占比不足 90%
                continue

            # 像素坐标 -> 0~999 范围 HBB Box
            x_min_n = normalize_to_999(x_min, w - 1)
            x_max_n = normalize_to_999(x_max, w - 1)
            y_min_n = normalize_to_999(y_min, h - 1)
            y_max_n = normalize_to_999(y_max, h - 1)

            target_land_cover[land_name].append(
                [dst_id, x_min_n, y_min_n, x_max_n, y_max_n]
            )

    # 如果所有类别都为空，则认为这个 mask 没有有效目标
    has_any = any(len(v) > 0 for v in target_land_cover.values())
    if not has_any:
        return None

    return target_land_cover

def main():
    mask_parent_paths = get_mask_parent_paths(data_path_root)
    results = []
    object_count = 0
    object_class_count = {'vegetation': 0, 'non-vegetated surface': 0, 'water': 0, 'buildings': 0, 'playground': 0}
    print(f"Found {len(mask_parent_paths)} mask parent dirs.")

    for parent_dir in tqdm(mask_parent_paths, desc="Processing parent dirs"):
        # 收集该目录下所有 png
        png_paths = []
        for root, _, files in os.walk(parent_dir):
            for f in files:
                if f.lower().endswith('.png'):
                    png_paths.append(os.path.join(root, f))

        if not png_paths:
            continue

        longest, others = find_longest_span_mask(png_paths)
        if longest is None:
            # 没解析出有效时间戳的，就全部跳过
            continue

        # longest 是总 mask（例如 2005_2023），我们只处理 others
        for rec in others:
            mask_path = rec["path"]
            t0 = str(rec["t0"])
            t1 = str(rec["t1"])

            target_land_cover = process_one_mask(mask_path, t0, t1)
            if target_land_cover is None:
                continue

            item = {
                "mask_name": mask_path,
                "time_0": t0,
                "time_1": t1,
                "target_land_cover": target_land_cover
            }
            for src_land_cover, box_list in target_land_cover.items():
                object_count += len(box_list)
                object_class_count[src_land_cover] += len(box_list)
            results.append(item)

    # 保存 json
    with open(output_name, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Done. Saved {len(results)} records to {output_name}")
    print(f"Done. Saved {object_count} objects to {output_name}")
    print(f"Object Land Cover diversity: {object_class_count}")


if __name__ == "__main__":
    main()