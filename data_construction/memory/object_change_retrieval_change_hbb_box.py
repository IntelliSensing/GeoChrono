import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_object_target_change_timestamp_hbb_box.json'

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
    # max_v 是 W-1 或 H-1
    return int(round(999 * x / max_v))

# 反归一化：0~999 -> 像素坐标
def denorm_from_999(v, max_v):
    return int(round(v / 999.0 * max_v))

def area_threshold_for_src(src_id):
    """
    根据 original land cover 设置不同面积阈值：
      - vegetation(1), non-vegetated surface(2):  >= 10000
      - water(3), buildings(4), playground(5):   >= 1000
    """
    if src_id in (land_cover_index['vegetation'],
                  land_cover_index['non-vegetated surface']):
        return 10000
    elif src_id in (land_cover_index['water'],
                    land_cover_index['buildings'],
                    land_cover_index['playground']):
        return 1000
    else:
        return 999999

def separate_total_change_mask(recs):
    """
    给定一个目录下所有 mask recs，找出“跨度最大的”为总变化 mask，
    返回:
      total_mask_rec, others_sorted
    其中 others_sorted 按 t0, t1 升序排好。
    """
    if not recs:
        return None, []

    # 按 span 降序、t0 升序、t1 降序 排序，认为第一张是总变化
    recs_sorted = sorted(recs, key=lambda r: (-r["span"], r["t0"], -r["t1"]))
    total = recs_sorted[0]
    others = recs_sorted[1:]

    # 其它按时间排序
    others_sorted = sorted(others, key=lambda r: (r["t0"], r["t1"]))
    return total, others_sorted

def compute_hbb_from_indices(ys, xs, H, W, cls_id):
    """
    根据像素索引计算 HBB，返回 [cls_id, xmin_n, ymin_n, xmax_n, ymax_n]。
    """
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()

    xmin_n = normalize_to_999(int(xmin), W - 1)
    ymin_n = normalize_to_999(int(ymin), H - 1)
    xmax_n = normalize_to_999(int(xmax), W - 1)
    ymax_n = normalize_to_999(int(ymax), H - 1)

    return [int(cls_id), xmin_n, ymin_n, xmax_n, ymax_n]

def find_masks_in_dir(parent_dir):
    """
    返回该目录下所有 png 掩码的信息列表：
      [{"path": ..., "t0": int, "t1": int, "span": int}, ...]
    并排除没有合法时间戳的文件。
    """
    recs = []
    for fname in os.listdir(parent_dir):
        if not fname.lower().endswith(".png"):
            continue
        path = os.path.join(parent_dir, fname)
        t0, t1 = extract_time_stamp(path)
        if t0 == "" or t1 == "":
            continue
        try:
            t0_i = int(t0)
            t1_i = int(t1)
        except ValueError:
            continue
        span = t1_i - t0_i
        recs.append({"path": path, "t0": t0_i, "t1": t1_i, "span": span})
    return recs

def area_threshold_for_dst(dst_id):
    """
    根据目标地物类别设置不同面积阈值：
      - vegetation(1), non-vegetated surface(2):  >= 10000
      - water(3), buildings(4), playground(5):  >= 1000
    """
    if dst_id in (land_cover_index['vegetation'],
                  land_cover_index['non-vegetated surface']):
        return 10000
    elif dst_id in (land_cover_index['water'],
                    land_cover_index['buildings'],
                    land_cover_index['playground']):
        return 1000
    else:
        # 不在已知类别里就给一个很大的阈值，相当于全部过滤掉
        return 999999

if __name__ == "__main__":
    idx2name = _build_index_to_name(land_cover_index)
    parent_dirs = get_mask_parent_paths(data_path_root)

    all_records = []

    for parent_dir in tqdm(parent_dirs, total=len(parent_dirs)):
        recs = find_masks_in_dir(parent_dir)
        if not recs:
            continue

        total_rec, others = separate_total_change_mask(recs)
        if total_rec is None or len(others) <= 2:
            # 没有足够的相邻节点
            continue

        # 排除前两张相邻时间节点的 mask，只处理 index >= 2
        # 但向前回溯时仍然可以使用它们
        # 预加载所有 others 的数组
        for r in others:
            r["arr"] = _read_mask_as_array(r["path"])

        H, W = others[0]["arr"].shape

        for i in range(2, len(others)):
            cur_rec = others[i]
            cur_arr = cur_rec["arr"]
            cur_t0, cur_t1 = cur_rec["t0"], cur_rec["t1"]

            unique_vals = np.unique(cur_arr)

            for v in unique_vals:
                if v < 11 or v > 99:
                    continue
                src_id = v // 10
                dst_id = v % 10
                if src_id == dst_id:
                    continue
                if src_id not in land_cover_index.values() or dst_id not in land_cover_index.values():
                    continue

                # 对当前 change code 做连通域
                bin_map = (cur_arr == v).astype(np.uint8)
                if bin_map.sum() < 1000:  # 粗筛：整个 code 区域 <1000 直接跳过
                    continue

                num_labels, labels = cv2.connectedComponents(bin_map)
                if num_labels <= 1:
                    continue

                for inst_id in range(1, num_labels):
                    ys, xs = np.where(labels == inst_id)
                    area = ys.size

                    area_threshold = area_threshold_for_src(src_id)

                    if area < area_threshold:
                        # 连通块级别的面积过滤
                        continue

                    # ==== 向前检查之前的 mask ====
                    blank_count = 0
                    other_found = False
                    other_idx = None  # 记录第一次出现非背景的 mask index
                    last_blank_idx = None  # 最近一次是“全背景”的 index

                    # 从 i-1, i-2,...,0 向前
                    for j in range(i - 1, -1, -1):
                        prev_arr = others[j]["arr"]
                        vals_j = prev_arr[ys, xs]
                        non_bg = (vals_j != 0)
                        if not np.any(non_bg):
                            blank_count += 1
                            last_blank_idx = j  # 记录最近一个“背景”时间片
                            continue
                        else:
                            other_found = True
                            other_idx = j
                            break

                    # 如果前面总共有的空白间隔不够两张，认为变化不够“稳定”，跳过
                    if blank_count < 2:
                        continue

                    # 记录当前连通块的一些公共信息
                    record_base = {
                        "parent_dir": parent_dir,
                        "cur_mask_path": cur_rec["path"],
                        "cur_time_0": int(cur_t0),
                        "cur_time_1": int(cur_t1),
                        "change_code": int(v),
                        "src_id": int(src_id),
                        "dst_id": int(dst_id),
                        "src_name": idx2name.get(src_id, f"src_{src_id}"),
                        "dst_name": idx2name.get(dst_id, f"dst_{dst_id}"),
                        "area_pixels": int(area)
                    }

                    # ========== 情况 A：一直到最早的 change mask 都没有非背景 ==========
                    if not other_found:
                        # 从 M_0 一直到 M_{i-1} 都是背景，且 blank_count>=2
                        # 用 original land cover 的阈值再筛一次
                        src_thresh = area_threshold_for_src(src_id)
                        if area < src_thresh:
                            continue

                        hbb_src = compute_hbb_from_indices(ys, xs, H, W, src_id)
                        earliest_t0 = others[0]["t0"]
                        earliest_t1 = others[0]["t1"]

                        rec_obj = {
                            **record_base,
                            "case": "no_prior_change",
                            "origin_interval": [int(earliest_t0), int(earliest_t1)],
                            "src_hbb": hbb_src,
                            "prior_changes": []   # 无 prior change
                        }
                        all_records.append(rec_obj)
                        continue

                    # ========== 情况 B：找到某一张 previous mask 有非背景 ==========
                    # 此时 other_found == True
                    # 我们回退到“上一张被查询的全背景 mask”，即 last_blank_idx

                    if last_blank_idx is None:
                        # 理论上 blank_count >= 2 时一定有 last_blank_idx，
                        # 这里加一个保护，防止奇怪情况
                        continue

                    appear_t0 = others[last_blank_idx]["t0"]
                    appear_t1 = others[last_blank_idx]["t1"]

                    hbb_src = compute_hbb_from_indices(ys, xs, H, W, src_id)

                    rec_obj = {
                        **record_base,
                        "case": "before_prior_change",
                        "stable_interval": [int(appear_t0), int(appear_t1)],
                        "src_hbb": hbb_src
                    }
                    all_records.append(rec_obj)

    print(f"共生成 {len(all_records)} 条记录。")
    os.makedirs(os.path.dirname(output_name), exist_ok=True)
    with open(output_name, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"结果已保存到: {output_name}")