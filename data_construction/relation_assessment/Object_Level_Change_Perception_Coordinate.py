import os
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
import rasterio
import cv2

# ----------------- 基本配置 -----------------

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'


# ----------------- 工具函数 -----------------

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


def find_image_paths_from_mask(mask_name, time_0, time_1):
    """
    根据 mask_name 定位到原始 images 目录，并返回包含 time_0 和 time_1 的 tif 路径
    mask_name:
      /.../test/cd_sem_masks/Fargo/.../XXX_2005_2012.png
    """
    if "/cd_sem_masks/" not in mask_name:
        return None, None

    img_dir = mask_name.replace("/cd_sem_masks/", "/images/")
    img_dir = os.path.dirname(img_dir)

    img0_path, img1_path = None, None
    if not os.path.isdir(img_dir):
        return None, None

    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if not fname.lower().endswith((".tif", ".tiff")):
            continue
        if time_0 in fname:
            img0_path = fpath
        if time_1 in fname:
            img1_path = fpath

    return img0_path, img1_path


def extract_change_centers(mask,
                           background_ids=(0,),
                           valid_classes=None):
    """
    从 change mask 中提取满足面积条件的"中心像素"，按 src_id 分连通域。
    一个连通域可能包含多种 dst_id（对应多选题的多个正确答案）。

    编码约定:
      v = 10 * src_id + dst_id
      src_id, dst_id ∈ valid_classes

    返回:
      centers: list[dict]，每个 dict 包含:
        {
          "src_id":  int,
          "dst_ids": list[int],   # 该连通域内所有 dst 类别（可能多个）
          "row":     int,
          "col":     int,
          "area":    int,
        }
    """
    if valid_classes is None:
        valid_classes = list(land_cover_index.values())

    valid_class_set = set(valid_classes)

    src_map = mask // 10
    dst_map = mask % 10

    # 有效变化像素：与 HBB Box 版本的 generate_src_consistent_hbbs() 一致
    valid_change_mask = (
        (mask >= 11) & (mask <= 99) &
        np.isin(src_map, valid_classes) &
        np.isin(dst_map, valid_classes) &
        (~np.isin(mask, list(background_ids)))
    )

    centers = []

    for src_id in valid_classes:
        # 构造当前 src 的二值图：所有源为 src_id 的有效变化像素
        src_bin = (valid_change_mask & (src_map == src_id)).astype(np.uint8)
        if src_bin.sum() == 0:
            continue

        num_labels, labels = cv2.connectedComponents(src_bin)
        if num_labels <= 1:
            continue

        for label_id in range(1, num_labels):
            comp_mask = (labels == label_id)
            ys, xs = np.where(comp_mask)
            area = ys.size

            # 分类面积阈值：按 src_id 合并连通域后，提高可观测性要求
            _min_area = {1: 21000, 2: 21000, 3: 2000, 4: 1500, 5: 1500}
            if area < _min_area.get(src_id, 21000):
                continue

            # 提取该连通域内所有 dst 类别
            dst_ids = np.unique(dst_map[comp_mask & valid_change_mask])
            dst_ids = [int(d) for d in dst_ids if int(d) in valid_class_set and int(d) != src_id]
            if not dst_ids:
                continue

            # 中心点：距离变换，取离边界最远的点
            comp_uint8 = comp_mask.astype(np.uint8)
            dist = cv2.distanceTransform(comp_uint8, cv2.DIST_L2, 5)
            max_val = dist.max()

            if max_val <= 0:
                cy = ys.mean()
                cx = xs.mean()
                d2 = (ys - cy) ** 2 + (xs - cx) ** 2
                best_idx = int(d2.argmin())
                row = int(ys[best_idx])
                col = int(xs[best_idx])
            else:
                max_ys, max_xs = np.where(dist == max_val)
                row = int(max_ys[0])
                col = int(max_xs[0])

            # 边缘距离过滤：中心点距图像边界过近说明变化区域可能被裁切
            H, W = mask.shape[:2]
            edge_dist = min(row, col, H - 1 - row, W - 1 - col)
            if edge_dist < 80:
                continue

            centers.append({
                "src_id": int(src_id),
                "dst_ids": dst_ids,
                "row": int(row),
                "col": int(col),
                "area": int(area),
            })

    return centers


def pixel_to_geo(dataset, row, col):
    """
    将像素坐标 (row, col) 转为地理坐标 (x, y)
    注意: x, y 为影像自身 CRS 下的坐标（如果是地理坐标系就是 lon/lat）。
    """
    # 使用像素中心：col + 0.5, row + 0.5
    x, y = dataset.transform * (col + 0.5, row + 0.5)
    return float(x), float(y)


# ----------------- 主流程：生成地理坐标 JSON -----------------

if __name__ == "__main__":

    idx2name = _build_index_to_name(land_cover_index)
    valid_classes = list(land_cover_index.values())

    mask_parent_paths = get_mask_parent_paths(data_path_root)

    all_records = []
    point_count = 0

    for parent_dir in tqdm(mask_parent_paths, total=len(mask_parent_paths)):
        for fname in os.listdir(parent_dir):
            if not fname.lower().endswith(".png"):
                continue

            mask_path = os.path.join(parent_dir, fname)

            # 1) 读 change mask
            mask_arr = _read_mask_as_array(mask_path)

            # 2) 找出所有满足面积条件的中心点（按 change 值连通域）
            centers = extract_change_centers(
                mask_arr,
                background_ids=(0,),
                valid_classes=valid_classes
            )
            if len(centers) == 0:
                # 没有满足要求的变化区域，也可以视情况选择 continue 或记录空结果
                # 这里选择继续记录，只是 mask / land_cover_change 里都是空
                pass

            point_count += len(centers)

            # 3) 根据 mask_name + time 反查对应 tif，用于像素->地理坐标
            t0, t1 = extract_time_stamp(mask_path)
            img0_path, img1_path = find_image_paths_from_mask(mask_path, t0, t1)

            # 如果找不到对应的 tif，就跳过这张 mask
            if img0_path is None:
                print(f"[WARN] Cannot find tif for mask: {mask_path}")
                continue

            # 4) 把每个中心点投影到地理坐标，并按 src land cover 组织
            mask_dict = {name: [] for name in land_cover_list}
            land_cover_change = {name: [] for name in land_cover_list}

            with rasterio.open(img0_path) as src:
                crs_str = src.crs.to_string() if src.crs is not None else None

                for c in centers:
                    src_id = c["src_id"]
                    dst_ids = c["dst_ids"]
                    row = c["row"]
                    col = c["col"]
                    area = c["area"]

                    src_name = idx2name.get(src_id, None)
                    if src_name is None:
                        continue

                    dst_names = []
                    for d in dst_ids:
                        dn = idx2name.get(d, None)
                        if dn is not None:
                            dst_names.append(dn)
                    if not dst_names:
                        continue

                    x, y = pixel_to_geo(src, row, col)

                    mask_dict[src_name].append({
                        "x": x,
                        "y": y,
                        "row": row,
                        "col": col,
                        "area_pixels": area
                    })
                    land_cover_change[src_name].append(dst_names)

            # 5) 组装当前 mask 记录
            record = {
                "mask_name": mask_path,
                "time_0": t0,
                "time_1": t1,
                "crs": crs_str,               # 方便以后知道 x,y 的坐标系
                "image_0": img0_path,
                "image_1": img1_path,
                "mask": mask_dict,            # 每个 land cover 下是若干地理坐标点
                "land_cover_change": land_cover_change  # 对应每个点的目标地物
            }

            all_records.append(record)

    save_path = "./object_mask_points_geo_metadata.json"
    with open(save_path, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"Saved {len(all_records)} mask records to {save_path}")
    print(f"Total points: {point_count}")
