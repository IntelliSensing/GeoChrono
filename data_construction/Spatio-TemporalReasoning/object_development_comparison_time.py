import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import cv2

# ================== 基本配置 ==================

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './object_development_comparison_time_metadata.json'

MIN_OBJ_PIXELS = 2000        # 只分析面积 > 1000 像素的对象
OVERLAP_THRESH = 0.9         # 重合率阈值 90%


# ================== 工具函数 ==================

def get_mask_parent_paths(path_root):
    """
    遍历前两级文件夹，返回所有包含 .png 图片的二级目录路径。
    """
    mask_parent_paths = []

    for level1 in os.listdir(path_root):
        level1_path = os.path.join(path_root, level1)
        if not os.path.isdir(level1_path):
            continue

        for level2 in os.listdir(level1_path):
            level2_path = os.path.join(level1_path, level2)
            if not os.path.isdir(level2_path):
                continue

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
    输入: /path/to/.../xxx_2010_2013.png
    输出: ('2010', '2013')
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    parts = base.rsplit('_', 2)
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


def _build_index_to_name(land_cover_index):
    """
    将 {'vegetation':1, ...} 反转为 {1:'vegetation', ...}
    """
    return {v: k for k, v in land_cover_index.items()}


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


def decode_dst_mask(arr, dst_cls_id, valid_indices):
    """
    从二维数组 arr 中提取“变化到 dst_cls_id”的二值 mask。
    像素值两位数 ab 表示 a -> b，其中 a,b 为 land_cover_index 中的索引。
    过滤掉:
      - 非两位数 (如 0, 255 等)
      - src 或 dst 不在 valid_indices 内
      - src == dst 的情况
    """
    src = arr // 10
    dst = arr % 10

    valid_src = np.isin(src, list(valid_indices))
    valid_dst = np.isin(dst, list(valid_indices))
    valid_change = valid_src & valid_dst & (src != dst)

    dst_mask = valid_change & (dst == dst_cls_id)
    return dst_mask


def find_first_interval_by_overlap(obj_mask, interval_list, overlap_thresh=0.9):
    """
    在 interval_list 中（已按 t1 降序排好），
    对于每个 interval['mask'] 计算:
        overlap = (obj_mask & mask).sum() / obj_mask.sum()
    第一个 overlap >= overlap_thresh 的 interval 返回其 (t0, t1)。
    若都不满足，返回 (None, None)。
    """
    obj_area = obj_mask.sum()
    if obj_area == 0:
        return None, None

    for rec in interval_list:   # 假设已经按 t1 降序
        inter = obj_mask & rec["mask"]
        overlap = inter.sum() / float(obj_area)
        if overlap >= overlap_thresh:
            return rec["t0"], rec["t1"]

    return None, None


# ================== 主流程 ==================

def main():
    mask_parent_paths = get_mask_parent_paths(data_path_root)
    valid_indices = set(land_cover_index.values())

    all_results = []

    for parent in tqdm(mask_parent_paths, desc="Processing mask folders"):
        # 收集该二级目录下所有 png
        mask_paths = []
        for root, _, files in os.walk(parent):
            for f in files:
                if f.lower().endswith('.png'):
                    mask_paths.append(os.path.join(root, f))

        if not mask_paths:
            continue

        # 找到“总的 mask”（时间跨度最长）
        longest_rec, others = find_longest_span_mask(mask_paths)
        if longest_rec is None:
            continue
        if not others:
            # 没有中间时间段，就没法做时间节点分析
            continue

        total_path = longest_rec["path"]
        total_t0, total_t1 = longest_rec["t0"], longest_rec["t1"]

        total_arr = _read_mask_as_array(total_path)
        H, W = total_arr.shape

        # 总 mask 上，提取 dst=4 & dst=5 的区域
        buildings_total_mask = decode_dst_mask(total_arr, land_cover_index['buildings'], valid_indices)
        playground_total_mask = decode_dst_mask(total_arr, land_cover_index['playground'], valid_indices)

        # 预读所有中间时间段 mask，并按 t1 降序排序（从后往前推）
        others_sorted = sorted(others, key=lambda r: r["t1"], reverse=True)

        building_intervals = []
        playground_intervals = []

        for rec in others_sorted:
            arr_i = _read_mask_as_array(rec["path"])
            if arr_i.shape != total_arr.shape:
                # 尺寸不一致就跳过该 interval
                print(f"[WARN] shape mismatch: {rec['path']} vs total {total_path}")
                continue

            b_mask = decode_dst_mask(arr_i, land_cover_index['buildings'], valid_indices)
            p_mask = decode_dst_mask(arr_i, land_cover_index['playground'], valid_indices)

            building_intervals.append({
                "t0": rec["t0"],
                "t1": rec["t1"],
                "mask": b_mask
            })
            playground_intervals.append({
                "t0": rec["t0"],
                "t1": rec["t1"],
                "mask": p_mask
            })

        # 若所有中间 mask 都被尺寸问题过滤掉了，就没法分析
        if not building_intervals and not playground_intervals:
            continue

        result_entry = {
            "mask_name": total_path,
            "time_0": str(total_t0),
            "time_1": str(total_t1),
            "buildings": [],
            "playground": []
        }

        # ---------- 分析 buildings 对象 ----------
        if buildings_total_mask.any() and building_intervals:
            num_labels_b, labels_b = cv2.connectedComponents(buildings_total_mask.astype(np.uint8))

            for label_id in range(1, num_labels_b):
                obj_mask = (labels_b == label_id)
                obj_area = int(obj_mask.sum())
                if obj_area < MIN_OBJ_PIXELS:
                    continue

                # 找该对象的时间区间
                t0_obj, t1_obj = find_first_interval_by_overlap(
                    obj_mask, building_intervals, overlap_thresh=OVERLAP_THRESH
                )
                if t0_obj is None:
                    # 全序列都没找到覆盖率 >= 90% 的，就放弃该对象
                    continue

                ys, xs = np.where(obj_mask)
                hbb = compute_hbb_from_indices(ys, xs, H, W, land_cover_index['buildings'])

                result_entry["buildings"].append({
                    "time_stamp": [int(t0_obj), int(t1_obj)],
                    "HBB_Box": hbb,
                    "mask_area": obj_area
                })

        # ---------- 分析 playground 对象 ----------
        if playground_total_mask.any() and playground_intervals:
            num_labels_p, labels_p = cv2.connectedComponents(playground_total_mask.astype(np.uint8))

            for label_id in range(1, num_labels_p):
                obj_mask = (labels_p == label_id)
                obj_area = int(obj_mask.sum())
                if obj_area < MIN_OBJ_PIXELS:
                    continue

                t0_obj, t1_obj = find_first_interval_by_overlap(
                    obj_mask, playground_intervals, overlap_thresh=OVERLAP_THRESH
                )
                if t0_obj is None:
                    continue

                ys, xs = np.where(obj_mask)
                hbb = compute_hbb_from_indices(ys, xs, H, W, land_cover_index['playground'])

                result_entry["playground"].append({
                    "time_stamp": [int(t0_obj), int(t1_obj)],
                    "HBB_Box": hbb,
                    "mask_area": obj_area
                })

        # 如果该 tile 下至少有一个对象被记录，则加入总结果
        if result_entry["buildings"] or result_entry["playground"]:
            all_results.append(result_entry)

    # 写出结果 JSON
    with open(output_name, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Done. Saved to {output_name}")


if __name__ == "__main__":
    main()