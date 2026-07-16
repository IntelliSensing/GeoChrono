import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm


land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './speed_substantial_metadata.json'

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

def _collect_all_pngs(root_dir):
    """
    收集某个 parent 目录下所有 png 的完整路径。
    """
    mask_paths = []
    for r, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".png"):
                mask_paths.append(os.path.join(r, f))
    return mask_paths

def _compute_src_pixel_counts_for_dir(others_records, valid_indices):
    """
    对一个目录中除总图以外的所有时间片 png，计算各 src_id 的像素数。
    输入:
        others_records: [{"path", "t0", "t1", "span"}, ...]
        valid_indices: {1,2,3,4,5}
    返回:
        info_dict[path] = {
            "t0": int,
            "t1": int,
            "counts": {idx: pixel_count, ...}
        }
    """
    info_dict = {}

    for rec in others_records:
        p = rec["path"]
        arr = _read_mask_as_array(p)

        # 解析 src / dst
        src_ids = arr // 10
        dst_ids = arr % 10

        # 有效变化：两位数、src != dst、且都在 land_cover_index 中
        valid = (
            (arr >= 11) & (arr <= 99) &
            (src_ids != dst_ids) &
            np.isin(src_ids, list(valid_indices)) &
            np.isin(dst_ids, list(valid_indices))
        )

        counts = {idx: 0 for idx in valid_indices}
        if np.any(valid):
            src_valid = src_ids[valid]
            if src_valid.size > 0:
                max_idx = int(src_valid.max())
                hist = np.bincount(src_valid, minlength=max_idx + 1)
                for idx in valid_indices:
                    if idx <= max_idx:
                        counts[idx] = int(hist[idx])

        info_dict[p] = {
            "t0": rec["t0"],
            "t1": rec["t1"],
            "counts": counts
        }

    return info_dict

def process_one_parent_dir(parent_dir):
    """
    处理一个二级目录:
      1. 找到 total mask (跨度最大的 png)
      2. 对其它时间段的 png 统计各地物作为 src_id 的像素数
      3. 对每个 land_cover：
          - vegetation / non-vegetated surface:
                在 cnt > 10000 的 png 中出现的次数 >= 3
          - water / buildings / playground:
                在 cnt > 3000 的 png 中出现的次数 >= 2
          - 在满足条件的 png 中选像素数最大的一个，记录其时间 [t0, t1]
    """
    # 收集当前目录下所有 png
    all_pngs = _collect_all_pngs(parent_dir)
    if not all_pngs:
        return None

    # 找 total 图和其它时间段图
    longest_rec, others = find_longest_span_mask(all_pngs)
    if longest_rec is None or not others:
        return None

    total_mask_path = longest_rec["path"]
    time_0 = str(longest_rec["t0"])
    time_1 = str(longest_rec["t1"])

    # 统计其它 png 中每个 src_id 的像素数
    idx2name = _build_index_to_name(land_cover_index)
    valid_indices = set(idx2name.keys())
    per_png_info = _compute_src_pixel_counts_for_dir(others, valid_indices)

    # 对每一种地物做筛选
    land_cover_result = {lc: [] for lc in land_cover_list}

    for lc_name in land_cover_list:
        src_idx = land_cover_index[lc_name]

        # ------ 按类别设置不同阈值 ------
        if lc_name in ["vegetation", "non-vegetated surface"]:
            cnt_thresh = 10000   # 像素数阈值
            cand_thresh = 3      # 满足 cnt 阈值的 png 数量
        else:  # water, buildings, playground
            cnt_thresh = 3000
            cand_thresh = 2
        # ------------------------------

        # 找到所有 "src_idx 像素数 > 对应阈值" 的 png
        candidates = []
        for path, info in per_png_info.items():
            cnt = info["counts"].get(src_idx, 0)
            if cnt > cnt_thresh:
                candidates.append((path, info, cnt))

        # 满足条件的 png 数量需要 >= 对应阈值
        if len(candidates) < cand_thresh:
            continue

        # 在这些候选中选 src 像素数最大的那一张
        best_path, best_info, best_cnt = max(candidates, key=lambda x: x[2])
        land_cover_result[lc_name] = [best_info["t0"], best_info["t1"]]

    # 如果所有 land_cover 都是 []，可以选择不写入
    if not any(len(v) > 0 for v in land_cover_result.values()):
        return None

    record = {
        "total_mask_name": total_mask_path,
        "time_0": time_0,
        "time_1": time_1,
        "land_cover": land_cover_result
    }
    return record


def main():
    parent_dirs = get_mask_parent_paths(data_path_root)
    print(f"Found {len(parent_dirs)} parent dirs.")

    results = []
    for i, d in tqdm(enumerate(parent_dirs), total=len(parent_dirs)):
        rec = process_one_parent_dir(d)
        if rec is not None:
            results.append(rec)

    print(f"Valid records: {len(results)}")
    with open(output_name, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to: {output_name}")


if __name__ == "__main__":
    main()