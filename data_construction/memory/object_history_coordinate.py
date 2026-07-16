import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
import rasterio
from rasterio.transform import xy

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_object_history_timestamp_coordinate.json'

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
      - water(3), buildings(4), playground(5):   >= 1000
    """
    if dst_id in (land_cover_index['vegetation'],
                  land_cover_index['non-vegetated surface']):
        return 10000
    elif dst_id in (land_cover_index['water'],
                    land_cover_index['buildings'],
                    land_cover_index['playground']):
        return 1000
    else:
        return 999999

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

def find_inner_point(ys: np.ndarray, xs: np.ndarray):
    """
    在给定连通块像素索引 (ys, xs) 内，使用 distanceTransform 找一个最“内部”的点。
    返回: (row, col)
    """
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()

    h = ymax - ymin + 1
    w = xmax - xmin + 1

    local_mask = np.zeros((h, w), dtype=np.uint8)
    local_ys = ys - ymin
    local_xs = xs - xmin
    local_mask[local_ys, local_xs] = 1

    dist = cv2.distanceTransform(local_mask, distanceType=cv2.DIST_L2, maskSize=5)
    max_idx = np.unravel_index(np.argmax(dist), dist.shape)
    r_local, c_local = int(max_idx[0]), int(max_idx[1])

    row = int(ymin + r_local)
    col = int(xmin + c_local)
    return row, col

def find_image_by_year(mask_path: str, year: int):
    """
    根据 mask 路径和年份，在对应 images 目录中寻找包含该年份的 tif。
    假设：
      cd_sem_masks/.../*.png
    -> images/.../*.tif
    """
    if "/cd_sem_masks/" not in mask_path:
        return None

    img_dir = mask_path.replace("/cd_sem_masks/", "/images/")
    img_dir = os.path.dirname(img_dir)

    if not os.path.isdir(img_dir):
        return None

    year_str = str(year)

    # 优先：文件名里包含年份
    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if not fname.lower().endswith((".tif", ".tiff")):
            continue
        if year_str in fname:
            return fpath

    # 找不到就随便返回一张 tif 兜底
    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if fname.lower().endswith((".tif", ".tiff")):
            return fpath

    return None

def get_image_geo_info(mask_path: str, ref_year: int):
    """
    给定 mask_path 和一个参考年份 ref_year，在 images 目录中找到对应 tif，
    返回:
      {
        "img_path": str,
        "height": H,
        "width": W,
        "transform": Affine,
        "crs": "EPSG:xxx" or "Unknown",
        "coo_1": (x_ul, y_ul),   # 左上角
        "coo_2": (x_lr, y_lr)    # 右下角
      }
    若找不到 tif，返回 None。
    """
    img_path = find_image_by_year(mask_path, ref_year)
    if img_path is None:
        return None

    with rasterio.open(img_path) as src:
        H = src.height
        W = src.width
        transform = src.transform
        crs = src.crs
        crs_str = crs.to_string() if crs is not None else "Unknown"

        x_ul, y_ul = xy(transform, 0, 0, offset="ul")
        x_lr, y_lr = xy(transform, H - 1, W - 1, offset="lr")

    return {
        "img_path": img_path,
        "height": H,
        "width": W,
        "transform": transform,
        "crs": crs_str,
        "coo_1": (float(x_ul), float(y_ul)),
        "coo_2": (float(x_lr), float(y_lr)),
    }


def pixel_to_geo(transform, row, col):
    """
    像素坐标 (row, col) -> 影像 CRS 下的地理坐标 (x, y)，用像素中心。
    """
    x, y = xy(transform, row, col, offset="center")
    return float(x), float(y)



if __name__ == "__main__":
    idx2name = _build_index_to_name(land_cover_index)
    parent_dirs = get_mask_parent_paths(data_path_root)

    all_records = []

    for parent_dir in tqdm(parent_dirs, total=len(parent_dirs)):
        recs = find_masks_in_dir(parent_dir)
        if not recs:
            continue

        # 1) 找时间跨度最大的 mask 作为 total_rec
        total_rec, others = separate_total_change_mask(recs)
        if total_rec is None:
            continue

        if len(others) == 0:
            continue

        # 读取 total mask
        total_arr = _read_mask_as_array(total_rec["path"])
        H, W = total_arr.shape

        # 对应的 Geo 信息（用 total_time_1 对应的 tif）
        geo_info = get_image_geo_info(total_rec["path"], total_rec["t1"])
        if geo_info is None:
            # 找不到 tif，就没法写入坐标
            continue

        transform = geo_info["transform"]
        crs_str = geo_info["crs"]
        coo_1 = geo_info["coo_1"]
        coo_2 = geo_info["coo_2"]

        # 预读所有中间 mask 数组（others）
        for r in others:
            r["arr"] = _read_mask_as_array(r["path"])

        # 2) 在 total mask 上找变化编码 v，并按 dst_id 做连通域 + 面积 + 矩形度筛选
        unique_vals = np.unique(total_arr)

        for v in unique_vals:
            if v < 11 or v > 99:
                continue
            src_total = v // 10
            dst_total = v % 10
            if src_total == dst_total:
                continue
            if src_total not in land_cover_index.values() or dst_total not in land_cover_index.values():
                continue

            bin_map = (total_arr == v).astype(np.uint8)
            if bin_map.sum() == 0:
                continue

            num_labels, labels = cv2.connectedComponents(bin_map)
            if num_labels <= 1:
                continue

            dst_area_thresh = area_threshold_for_dst(dst_total)

            for inst_id in range(1, num_labels):
                ys, xs = np.where(labels == inst_id)
                area = ys.size
                if area < dst_area_thresh:
                    continue

                # 矩形度筛选
                ymin, ymax = ys.min(), ys.max()
                xmin, xmax = xs.min(), xs.max()
                bbox_area = (ymax - ymin + 1) * (xmax - xmin + 1)
                if bbox_area <= 0:
                    continue
                rect_ratio = area / float(bbox_area)
                if rect_ratio < 0.8:
                    continue

                # 找一个最内部的像素点（行列）
                center_row, center_col = find_inner_point(ys, xs)

                # 转为地理坐标
                center_x, center_y = pixel_to_geo(transform, center_row, center_col)

                # 3) 对这块区域，向前在所有中间时间段里追溯 change code 历史
                history = []
                invalid_chain = False

                for mid_rec in others:
                    mid_arr = mid_rec["arr"]
                    t0_mid, t1_mid = mid_rec["t0"], mid_rec["t1"]

                    vals = mid_arr[ys, xs]

                    valid_mask = (vals >= 11) & (vals <= 99)
                    if not np.any(valid_mask):
                        continue

                    vals_valid = vals[valid_mask]

                    unique_v, counts = np.unique(vals_valid, return_counts=True)
                    change_count = {}
                    for vv, c in zip(unique_v, counts):
                        vv = int(vv)
                        if vv < 11 or vv > 99:
                            continue
                        src_v = vv // 10
                        dst_v = vv % 10
                        if src_v not in land_cover_index.values() or dst_v not in land_cover_index.values():
                            continue
                        change_count[vv] = int(c)

                    if not change_count:
                        continue

                    main_code = max(change_count, key=lambda vv: change_count[vv])
                    main_area = change_count[main_code]
                    total_pixels = sum(change_count.values())
                    other_area = total_pixels - main_area

                    if other_area > 0.1 * main_area:
                        invalid_chain = True
                        break

                    src_main = main_code // 10
                    dst_main = main_code % 10
                    ratio = float(main_area) / float(total_pixels) if total_pixels > 0 else 0.0

                    history.append({
                        "time_0": int(t0_mid),
                        "time_1": int(t1_mid),
                        "change_code": int(main_code),
                        "src_id": int(src_main),
                        "dst_id": int(dst_main),
                        "src_name": idx2name.get(src_main, f"src_{src_main}"),
                        "dst_name": idx2name.get(dst_main, f"dst_{dst_main}"),
                        "area_pixels": int(main_area),
                        "ratio": ratio
                    })

                if invalid_chain:
                    continue

                if len(history) < 2:
                    continue

                # 4) 组装记录（现在用 Geo 坐标）
                record = {
                    "parent_dir": parent_dir,
                    "total_mask_path": total_rec["path"],
                    "total_time_0": int(total_rec["t0"]),
                    "total_time_1": int(total_rec["t1"]),
                    "change_code": int(v),
                    "src_id_total": int(src_total),
                    "dst_id_total": int(dst_total),
                    "src_name_total": idx2name.get(src_total, f"src_{src_total}"),
                    "dst_name_total": idx2name.get(dst_total, f"dst_{dst_total}"),
                    "area_pixels": int(area),

                    # 新增：坐标相关信息
                    "crs": crs_str,
                    "coo_1": [coo_1[0], coo_1[1]],
                    "coo_2": [coo_2[0], coo_2[1]],
                    "center_row": int(center_row),
                    "center_col": int(center_col),
                    "center_x": float(center_x),
                    "center_y": float(center_y),

                    "history": history
                }

                all_records.append(record)

    print(f"共生成 {len(all_records)} 条历史记录（带地理坐标）。")
    os.makedirs(os.path.dirname(output_name), exist_ok=True)
    with open(output_name, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"结果已保存到: {output_name}")