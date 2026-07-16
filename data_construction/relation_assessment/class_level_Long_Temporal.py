import json
import os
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

def process_masks_in_dirs(mask_parent_paths, land_cover_index, output_json_path):
    """
    长时序聚合版（带面积阈值过滤）：
    对每个目录下的一系列 bi-temporal mask：
        - 找出时间跨度最大的那一张（通常是 2005-2023 的总图），记为 total_mask；
        - 跳过 total_mask，不直接用它统计变化；
        - 对该目录下其它时间段的 mask（如 2005-2010、2010-2015...），
          对每个编码 v=10*src+dst 统计在整条序列中的像素总数；
        - 若 (src 或 dst) 涉及 vegetation / non-vegetated surface，则该 (src,dst)
          在整条序列上的像素数必须 > 20000；
          否则（只涉及 water/buildings/playground）阈值为 > 2000；
        - 若某个 src 类别的任意一个 (src,dst) 对不满足其阈值，
          则该 src 对应的所有变化全部删除，不记录在 JSON 中。

    输出 JSON 每个元素形式：
    {
        "mask_name": "XXXX_2005_2023.png",
        "time_0": "2005",
        "time_1": "2023",
        "land_cover_change": {
            "vegetation": ["buildings", "non-vegetated surface", "water"],
            "non-vegetated surface": ["buildings", "vegetation", "water"]
        }
    }
    """
    idx2name = _build_index_to_name(land_cover_index)
    results = []

    # 定义高阈值类 / 低阈值类
    high_thresh_classes = {"vegetation", "non-vegetated surface"}  # 阈值 20000
    low_thresh_classes = {"water", "buildings", "playground"}      # 阈值 2000

    for d in tqdm(mask_parent_paths, total=len(mask_parent_paths)):
        # 1) 收集该目录下所有 png 的路径和时间段
        file_infos = []
        for root, _, files in os.walk(d):
            for fname in files:
                if not fname.lower().endswith(".png"):
                    continue
                mask_path = os.path.join(root, fname)
                t0, t1 = extract_time_stamp(fname)
                # 如果时间解析失败就跳过
                if t0 == "" or t1 == "":
                    continue
                # 这里简单取前四位当作年份（假设是 YYYY 或 YYYYMMDD 格式）
                year0 = int(str(t0)[:4])
                year1 = int(str(t1)[:4])
                file_infos.append({
                    "path": mask_path,
                    "time_0": t0,
                    "time_1": t1,
                    "year0": year0,
                    "year1": year1
                })

        if not file_infos:
            continue

        # 2) 找到“总图”：时间起点最小且终点最大的一张
        min_start = min(fi["year0"] for fi in file_infos)
        max_end = max(fi["year1"] for fi in file_infos)

        total_mask_info = None
        for fi in file_infos:
            if fi["year0"] == min_start and fi["year1"] == max_end:
                total_mask_info = fi
                break

        # 若没找到严格意义上的“总图”，可退而求其次：选跨度最大的那张
        if total_mask_info is None:
            total_mask_info = max(file_infos, key=lambda x: x["year1"] - x["year0"])

        # 3) 聚合其它图中的 (src, dst) 像素总数：code = 10 * src + dst
        #    aggregated_counts[(src_idx, dst_idx)] = sum_pixels_over_sequence
        aggregated_counts = {}

        for fi in file_infos:
            # 跳过总图自身
            if fi is total_mask_info:
                continue

            arr = _read_mask_as_array(fi["path"])
            uniq, counts = np.unique(arr, return_counts=True)

            for v, c in zip(uniq.tolist(), counts.tolist()):
                v = int(v)
                c = int(c)

                # 忽略明显的无效值
                if v < 11 or v > 99:
                    continue

                src = v // 10
                dst = v % 10
                if src == dst:
                    continue
                if src not in idx2name or dst not in idx2name:
                    continue

                aggregated_counts[(src, dst)] = aggregated_counts.get((src, dst), 0) + c

        # 4) 根据 aggregated_counts 做阈值过滤，并按 src_name 聚合 dst_name
        src_to_dsts = {}   # 临时：src_name -> set(dst_name)
        invalid_src = set()  # 有任意一条 (src,dst) 不满足阈值的 src_name

        for (src_idx, dst_idx), total_pixels in aggregated_counts.items():
            src_name = idx2name[src_idx]
            dst_name = idx2name[dst_idx]

            # 决定该 (src,dst) pair 的阈值
            if (src_name in low_thresh_classes) or (dst_name in low_thresh_classes):
                threshold = 2000
            else:
                threshold = 20000

            # 不满足阈值：记为 invalid_src（“一票否决”）
            # 注意按照你的描述使用 “> 阈值” 而不是 “>=”
            if total_pixels <= threshold:
                invalid_src.add(src_name)
                continue

            # 通过阈值的 pair 才暂存下来
            src_to_dsts.setdefault(src_name, set()).add(dst_name)

        # 5) 把 invalid_src 中的 src 整类删掉
        for s in list(src_to_dsts.keys()):
            if s in invalid_src:
                del src_to_dsts[s]

        # 6) set -> 排序后的 list，写入结果
        change_map_lists = {k: sorted(list(v)) for k, v in src_to_dsts.items()}

        meta = {
            "mask_name": total_mask_info["path"],
            "time_0": total_mask_info["time_0"],
            "time_1": total_mask_info["time_1"],
            "land_cover_change": change_map_lists
        }
        results.append(meta)

    # 7) 保存为 JSON
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results

if __name__ == "__main__":
    root = data_path_root  # 你的语义变化掩码根目录
    mask_dirs = get_mask_parent_paths(root)
    print(f"发现 {len(mask_dirs)} 个含掩码的二级目录")

    output_json = "./mask_change_metadata_long_temporal.json"
    metas = process_masks_in_dirs(mask_dirs, land_cover_index, output_json)
    print(f"已生成 {len(metas)} 条记录，保存到：{output_json}")