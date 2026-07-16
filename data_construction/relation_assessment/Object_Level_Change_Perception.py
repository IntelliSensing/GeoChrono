import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'

def get_mask_parent_paths(path_root):
    """
    遍历前两级文件夹，返回所有包含 .png 图片的二级目录路径。

    参数:
        path_root (str): 根目录路径，例如 /path/to/DynamicVL/test/images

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

# 归一化到 0-999 的函数
def normalize_to_999(x, max_v):
    # max_v 是 W-1 或 H-1
    return int(round(999 * x / max_v))

# 反归一化：0~999 -> 像素坐标
def denorm_from_999(v, max_v):
    return int(round(v / 999.0 * max_v))

def generate_src_consistent_hbbs(mask,
                                 background_ids=(0,),
                                 valid_classes=None,
                                 min_fill_ratio=0.5):
    """
    根据变化编码 mask 自动生成 HBB boxes，满足：
      1) Box 内允许多种 change semantic 值 (如 21, 23, 24)
      2) 所有“变化源地物”（十位）必须是同一个 src_id
         （不允许 12 + 23 这种不同 src 混在一个 box 里）
      3) 填充率约束：有效变化像素数 / box面积 >= min_fill_ratio
      4) 额外面积约束（只对 vegetation 和 non-vegetated surface 生效）：
         - 若 src_id ∈ {1, 2}，要求 box_area >= 10000 像素

    编码约定:
      - mask 像素值 v 满足 v = 10*src + dst
      - src, dst ∈ {1..5} 表示地物类别 ID
      - 其它值（0, 255, <=10, >99 等）视为背景或无效

    参数:
      background_ids: 背景像素值集合
      valid_classes: 允许的地物类别 ID（默认 1..5）
      min_fill_ratio: 填充率阈值，默认 0.5

    返回:
      boxes: list[list]，每项为 [cls_id(src_id), xmin_n, ymin_n, xmax_n, ymax_n]
             其中坐标已经归一化到 0~999
    """
    H, W = mask.shape
    boxes = []

    # 有效源类别集合（默认就是 1..5）
    if valid_classes is None:
        valid_classes = list(land_cover_index.values())

    # 提前算出 src / dst 图像
    src_map = mask // 10
    dst_map = mask % 10

    # 有效变化像素：src、dst 都在 1..5 且不在 background_ids 中
    valid_change_mask = (
        (mask >= 11) & (mask <= 99) &
        np.isin(src_map, valid_classes) &
        np.isin(dst_map, valid_classes) &
        (~np.isin(mask, background_ids))
    )

    for src_id in valid_classes:
        # 1) 构造当前 src 的二值图：所有源为 src_id 的像素集合
        src_bin = (valid_change_mask & (src_map == src_id)).astype(np.uint8)
        if src_bin.sum() == 0:
            continue

        # 2) 连通域标记
        num_labels, labels = cv2.connectedComponents(src_bin)
        if num_labels <= 1:
            continue

        for inst_id in range(1, num_labels):  # 0 是背景
            ys, xs = np.where(labels == inst_id)
            if ys.size == 0:
                continue

            ymin, ymax = ys.min(), ys.max()
            xmin, xmax = xs.min(), xs.max()

            # 3) 在原始 mask 中裁剪该 bbox
            crop = mask[ymin:ymax + 1, xmin:xmax + 1]
            crop_src = crop // 10
            crop_dst = crop % 10

            # 有效变化像素（和上面定义一致）：
            crop_valid = (
                (crop >= 11) & (crop <= 99) &
                np.isin(crop_src, valid_classes) &
                np.isin(crop_dst, valid_classes) &
                (~np.isin(crop, background_ids))
            )

            if not np.any(crop_valid):
                # 框里没有有效变化像素，跳过
                continue

            src_in_crop = np.unique(crop_src[crop_valid])

            # 4) 关键约束：所有有效像素的 src 必须是同一个 src_id
            if src_in_crop.size != 1 or src_in_crop[0] != src_id:
                # 出现了不同源类别（如 12+23），丢弃
                continue

            # 5) 填充率约束 + 面积约束
            box_area = (xmax - xmin + 1) * (ymax - ymin + 1)
            valid_area = int(np.count_nonzero(crop_valid))
            fill_ratio = valid_area / float(box_area)

            # 填充率：所有类别通用
            if fill_ratio < min_fill_ratio:
                continue

            # 面积阈值：只对 vegetation(1) 和 non-vegetated surface(2) 生效
            if src_id in (1, 2) and box_area < 5000:
                continue

            # 6) 通过检查，保存盒子（cls_id 就是 src_id）
            xmin_n = normalize_to_999(int(xmin), W - 1)
            ymin_n = normalize_to_999(int(ymin), H - 1)
            xmax_n = normalize_to_999(int(xmax), W - 1)
            ymax_n = normalize_to_999(int(ymax), H - 1)

            boxes.append([int(src_id), xmin_n, ymin_n, xmax_n, ymax_n])

    return boxes

def get_box_dst_names(mask, box,
                      background_ids=(0,),
                      valid_classes=None,
                      idx2name=None):
    """
    给定原始变化编码 mask 和一个 box:
      box: [cls_id(src_id), xmin_n, ymin_n, xmax_n, ymax_n] (坐标 0~999)
    解析该 box 内:
      - 只看 src == cls_id 的有效变化像素
      - 返回 dst 对应的地物名称列表（去重）

    返回:
      list[str]，比如 ["non-vegetated surface", "water"]
      如果没有有效变化像素，则返回 []
    """
    if valid_classes is None:
        valid_classes = list(land_cover_index.values())
    if idx2name is None:
        idx2name = _build_index_to_name(land_cover_index)

    H, W = mask.shape

    cls_id, xmin_n, ymin_n, xmax_n, ymax_n = box

    xmin = denorm_from_999(xmin_n, W - 1)
    xmax = denorm_from_999(xmax_n, W - 1)
    ymin = denorm_from_999(ymin_n, H - 1)
    ymax = denorm_from_999(ymax_n, H - 1)

    xmin = max(0, min(W - 1, xmin))
    xmax = max(0, min(W - 1, xmax))
    ymin = max(0, min(H - 1, ymin))
    ymax = max(0, min(H - 1, ymax))

    if xmax < xmin or ymax < ymin:
        return []

    crop = mask[ymin:ymax + 1, xmin:xmax + 1]
    crop_src = crop // 10
    crop_dst = crop % 10

    # 有效变化像素：和生成 box 时一致，但额外要求 src == cls_id
    crop_valid = (
        (crop >= 11) & (crop <= 99) &
        np.isin(crop_src, valid_classes) &
        np.isin(crop_dst, valid_classes) &
        (~np.isin(crop, background_ids)) &
        (crop_src == cls_id)
    )

    if not np.any(crop_valid):
        return []

    dst_ids = np.unique(crop_dst[crop_valid])
    dst_names = [idx2name.get(int(d), f"unknown({int(d)})") for d in dst_ids]
    return dst_names

if __name__ == "__main__":
    # 1) 反转一下 index -> 类别名字
    idx2name = _build_index_to_name(land_cover_index)

    # 2) 找到所有包含 png 的二级目录
    mask_parent_paths = get_mask_parent_paths(data_path_root)

    all_records = []
    box_count = 0

    for parent_dir in tqdm(mask_parent_paths, total=len(mask_parent_paths)):
        # 遍历该目录下所有 png 掩码
        for fname in os.listdir(parent_dir):
            if not fname.lower().endswith(".png"):
                continue

            mask_path = os.path.join(parent_dir, fname)

            # 3) 读 mask
            mask_arr = _read_mask_as_array(mask_path)

            # 4) 生成 HBB boxes（新规则：同源类别一致）
            boxes = generate_src_consistent_hbbs(
                mask_arr,
                background_ids=(0,),
                min_fill_ratio=0.8  # 如果你想更“实心”，可以试试 0.6 或 0.7
            )

            box_count += len(boxes)

            # 5) 按语义类别名字组织 box
            # 先给每个 land_cover_list 建一个空列表
            mask_dict = {name: [] for name in land_cover_list}
            land_cover_change = {name: [] for name in land_cover_list}  # 每个 box 的变化情况

            # 按 src 类别分发 box
            for box in boxes:
                cls_id = box[0]  # src_id
                cls_name = idx2name.get(cls_id, None)
                if cls_name is None:
                    continue
                mask_dict[cls_name].append(box)

            # 6) 对每个 src_name 下的每个 box，解析它的 dst_names 列表
            for src_name, box_list in mask_dict.items():
                for box in box_list:
                    dst_names = get_box_dst_names(
                        mask_arr,
                        box,
                        background_ids=(0,),
                        valid_classes=list(land_cover_index.values()),
                        idx2name=idx2name
                    )
                    # 每个 box 对应一个 dst_names（可能是 [] 或 多个）
                    land_cover_change[src_name].append(dst_names)

            # 7) 从文件名解析时间
            t0, t1 = extract_time_stamp(mask_path)

            # 8) 组装当前 mask 的记录
            record = {
                "mask_name": mask_path,
                "time_0": t0,
                "time_1": t1,
                "mask": mask_dict,
                "land_cover_change": land_cover_change
            }

            all_records.append(record)

    # 9) 保存所有结果到一个 json 文件
    save_path = "./object_mask_hbb_boxes_metadata.json"
    with open(save_path, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"Saved {len(all_records)} mask records to {save_path}")
    print(f"Total boxes: {box_count}")