import cv2
import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
import rasterio
from rasterio.transform import xy  # 新增

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
output_name = './metadata_object_target_change_timestamp_coordinate.json'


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
    解析 mask 文件名中的时间段:
      /.../XXX_2005_2012.png -> ('2005', '2012')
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


def _decode_transitions(unique_vals, idx2name):
    """
    从唯一像素值集合里解析变化映射：
       12 -> 1 到 2
    """
    change_map = {}
    valid_indices = set(idx2name.keys())

    for v in unique_vals:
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


def denorm_from_999(v, max_v):
    # 反归一化：0~999 -> 像素坐标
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

    recs_sorted = sorted(recs, key=lambda r: (-r["span"], r["t0"], -r["t1"]))
    total = recs_sorted[0]
    others = recs_sorted[1:]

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
        return 999999


def find_image_by_year(mask_path: str, year) -> str | None:
    """
    根据 mask 路径以及年份，到对应 images 目录下寻找包含该年份的 tif。
    假设结构：.../cd_sem_masks/.../*.png -> .../images/.../*.tif
    """
    if "/cd_sem_masks/" not in mask_path:
        return None

    img_dir = mask_path.replace("/cd_sem_masks/", "/images/")
    img_dir = os.path.dirname(img_dir)

    if not os.path.isdir(img_dir):
        return None

    year_str = str(year)

    # 优先: 文件名中包含年份
    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if not fname.lower().endswith((".tif", ".tiff")):
            continue
        if year_str in fname:
            return fpath

    # 兜底：返回第一张 tif
    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if fname.lower().endswith((".tif", ".tiff")):
            return fpath

    return None


def get_image_geo_info(mask_path: str, ref_year: int):
    """
    给定 mask 路径和一个参考年份，在 images 目录中找到对应 tif，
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

        # 左上角像素 (0,0) 的左上角坐标
        x_ul, y_ul = xy(transform, 0, 0, offset="ul")
        # 右下角像素 (H-1,W-1) 的右下角坐标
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


def find_inner_point(ys: np.ndarray, xs: np.ndarray):
    """
    在给定连通块像素索引 (ys, xs) 内，使用 distanceTransform 找一个最“内部”的点。
    返回: (row, col)
    """
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()

    h = ymax - ymin + 1
    w = xmax - xmin + 1

    # 在局部窗口里构建 binary mask
    local_mask = np.zeros((h, w), dtype=np.uint8)
    local_ys = ys - ymin
    local_xs = xs - xmin
    local_mask[local_ys, local_xs] = 1

    # 距离变换
    dist = cv2.distanceTransform(local_mask, distanceType=cv2.DIST_L2, maskSize=5)
    # 找到最大距离的位置
    max_idx = np.unravel_index(np.argmax(dist), dist.shape)
    r_local, c_local = int(max_idx[0]), int(max_idx[1])

    # 映射回全局 row/col
    row = int(ymin + r_local)
    col = int(xmin + c_local)
    return row, col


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
            continue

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
                if bin_map.sum() < 1000:
                    continue

                num_labels, labels = cv2.connectedComponents(bin_map)
                if num_labels <= 1:
                    continue

                for inst_id in range(1, num_labels):
                    ys, xs = np.where(labels == inst_id)
                    area = ys.size

                    area_threshold = area_threshold_for_src(src_id)
                    if area < area_threshold:
                        continue

                    # ==== 向前检查之前的 mask ====
                    blank_count = 0
                    other_found = False
                    other_idx = None
                    last_blank_idx = None

                    for j in range(i - 1, -1, -1):
                        prev_arr = others[j]["arr"]
                        vals_j = prev_arr[ys, xs]
                        non_bg = (vals_j != 0)
                        if not np.any(non_bg):
                            blank_count += 1
                            last_blank_idx = j
                            continue
                        else:
                            other_found = True
                            other_idx = j
                            break

                    if blank_count < 2:
                        continue

                    # 公共信息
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

                    # ==== 计算 HBB + 内部代表点 + Geo 信息 ====
                    hbb_src = compute_hbb_from_indices(ys, xs, H, W, src_id)

                    # 使用当前变化的起始年份 cur_t0 对应的 tif 作为地理参考
                    geo_info = get_image_geo_info(cur_rec["path"], cur_t0)
                    if geo_info is not None:
                        transform = geo_info["transform"]
                        coo_1 = geo_info["coo_1"]
                        coo_2 = geo_info["coo_2"]
                        crs_str = geo_info["crs"]
                        ref_img_path = geo_info["img_path"]

                        # 内部代表点的 row/col
                        center_row, center_col = find_inner_point(ys, xs)
                        # 像素中心坐标 -> 地理坐标
                        x_center, y_center = transform * (center_col + 0.5, center_row + 0.5)

                        record_base.update({
                            "ref_image_path": ref_img_path,
                            "crs": crs_str,
                            "image_coo_1": [coo_1[0], coo_1[1]],
                            "image_coo_2": [coo_2[0], coo_2[1]],
                            "center_row": int(center_row),
                            "center_col": int(center_col),
                            "center_x": float(x_center),
                            "center_y": float(y_center),
                        })
                    else:
                        # 找不到对应 tif，就只保留像素级信息
                        record_base.update({
                            "ref_image_path": None,
                            "crs": None,
                            "image_coo_1": None,
                            "image_coo_2": None,
                            "center_row": None,
                            "center_col": None,
                            "center_x": None,
                            "center_y": None,
                        })

                    # ========== 情况 A：一直到最早的 change mask 都没有非背景 ==========
                    if not other_found:
                        src_thresh = area_threshold_for_src(src_id)
                        if area < src_thresh:
                            continue

                        earliest_t0 = others[0]["t0"]
                        earliest_t1 = others[0]["t1"]

                        rec_obj = {
                            **record_base,
                            "case": "no_prior_change",
                            "origin_interval": [int(earliest_t0), int(earliest_t1)],
                            "src_hbb": hbb_src,
                        }
                        all_records.append(rec_obj)
                        continue

                    # ========== 情况 B：找到某一张 previous mask 有非背景 ==========
                    if last_blank_idx is None:
                        continue

                    appear_t0 = others[last_blank_idx]["t0"]
                    appear_t1 = others[last_blank_idx]["t1"]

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