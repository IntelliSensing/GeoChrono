import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_object_target_appear_timestamp_hbb_box.json'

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

def compute_hbbs_and_appear_times(longest_rec, other_recs, idx2name,
                                  coverage_thresh=0.95):
    """
    longest_rec: dict{"path","t0","t1","span"}  对应 2005_2023 这种最长跨度 png
    other_recs:  list[dict]，例如 2005_2012, 2012_2014, ...
    返回:
      target_land_cover: {name: [[cls_id, xmin_n, ymin_n, xmax_n, ymax_n], ...], ...}
      appear_time_stamp: {name: [[t0, t1], ...], ...}   # 只会是中间时间节点，不会出现 longest_rec 的跨度
    """
    main_path = longest_rec["path"]
    main_t0 = longest_rec["t0"]
    main_t1 = longest_rec["t1"]

    mask_arr = _read_mask_as_array(main_path)
    H, W = mask_arr.shape

    target_land_cover = {name: [] for name in land_cover_list}
    appear_time_stamp = {name: [] for name in land_cover_list}

    # 预先把其它时间片的 mask 读进来
    other_masks = []
    for rec in other_recs:
        arr = _read_mask_as_array(rec["path"])
        if arr.shape != mask_arr.shape:
            print(f"[WARN] shape mismatch: {rec['path']} vs {main_path}")
            continue
        other_masks.append({"rec": rec, "arr": arr})

    # 从“时间后往前”排：t1 降序, t0 降序
    other_masks.sort(key=lambda r: (-r["rec"]["t1"], -r["rec"]["t0"]))

    unique_vals = np.unique(mask_arr)
    valid_indices = set(land_cover_index.values())

    for v in unique_vals:
        # 只考虑 11~99 的变化编码
        if v < 11 or v > 99:
            continue
        src_id = v // 10
        dst_id = v % 10
        if src_id == dst_id:
            continue
        if src_id not in valid_indices or dst_id not in valid_indices:
            continue

        # 针对当前 target 类别设置面积阈值
        min_area_pixels = area_threshold_for_dst(dst_id)

        # 当前 change code 的二值图
        bin_map = (mask_arr == v).astype(np.uint8)
        if bin_map.sum() == 0:
            continue

        num_labels, labels = cv2.connectedComponents(bin_map)
        if num_labels <= 1:
            continue

        for inst_id in range(1, num_labels):
            ys, xs = np.where(labels == inst_id)
            area = ys.size
            if area < min_area_pixels:
                continue

            target_cls_id = dst_id
            target_name = idx2name.get(target_cls_id, None)
            if target_name is None:
                continue

            # ===== 从后往前查找“最后形成”的时间片 =====
            appear_t0, appear_t1 = None, None

            for om in other_masks:
                arr_o = om["arr"]
                rec_o = om["rec"]

                vals = arr_o[ys, xs]

                # 只看 11~99 的变化编码
                valid_mask = (vals >= 11) & (vals <= 99)
                if not np.any(valid_mask):
                    continue

                dst_ids = vals % 10
                match = (dst_ids == target_cls_id) & valid_mask
                cov = np.count_nonzero(match) / float(area)

                if cov >= coverage_thresh:
                    appear_t0 = rec_o["t0"]
                    appear_t1 = rec_o["t1"]
                    break

            # ❗ 关键修正：如果所有子区间都不满足 95% 覆盖率，直接丢弃这个 HBB
            if appear_t0 is None or appear_t1 is None:
                # 不再使用 (main_t0, main_t1) = (2005, 2023) 作为回退结果
                continue

            # ===== 计算该连通域的 HBB，归一化到 0~999 =====
            ymin, ymax = ys.min(), ys.max()
            xmin, xmax = xs.min(), xs.max()

            xmin_n = normalize_to_999(int(xmin), W - 1)
            ymin_n = normalize_to_999(int(ymin), H - 1)
            xmax_n = normalize_to_999(int(xmax), W - 1)
            ymax_n = normalize_to_999(int(ymax), H - 1)

            box = [int(target_cls_id), xmin_n, ymin_n, xmax_n, ymax_n]

            target_land_cover[target_name].append(box)
            appear_time_stamp[target_name].append([int(appear_t0), int(appear_t1)])

    return target_land_cover, appear_time_stamp

# ---------------- 主流程 ----------------

if __name__ == "__main__":
    idx2name = _build_index_to_name(land_cover_index)
    parent_dirs = get_mask_parent_paths(data_path_root)

    all_records = []

    for parent_dir in tqdm(parent_dirs, total=len(parent_dirs)):
        # 当前二级目录下所有 png
        png_paths = [
            os.path.join(parent_dir, f)
            for f in os.listdir(parent_dir)
            if f.lower().endswith(".png")
        ]
        if not png_paths:
            continue

        # 找到时间跨度最大的 mask（例如 2005_2023）
        longest_rec, other_recs = find_longest_span_mask(png_paths)
        if longest_rec is None:
            continue

        target_land_cover, appear_time_stamp = compute_hbbs_and_appear_times(
            longest_rec, other_recs, idx2name,
            coverage_thresh=0.95
        )

        # 如果所有类别都是空，就跳过
        if all(len(v) == 0 for v in target_land_cover.values()):
            continue

        record = {
            "mask_name": longest_rec["path"],
            # 这里 time_0, time_1 我按“最长跨度”的时间写。
            # 如果你更想写某个子区间，可以改成别的逻辑。
            "time_0": str(longest_rec["t0"]),
            "time_1": str(longest_rec["t1"]),
            "target_land_cover": target_land_cover,
            "appear_time_stamp": appear_time_stamp
        }
        all_records.append(record)

    print(f"共生成 {len(all_records)} 条记录。")
    os.makedirs(os.path.dirname(output_name), exist_ok=True)
    with open(output_name, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"结果已保存到: {output_name}")