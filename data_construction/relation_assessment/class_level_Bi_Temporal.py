import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm


prompt_template = {
    "multi-choice": ['What changes has the {land_cover} undergone between {time_0} and {time_1}?',
                     'How has the {land_cover} changed comparing {time_0} and {time_1}?',
                     'What changes can be observed in the {land_cover} between {time_0} and {time_1}?',
                     'Comparing {time_0} vs. {time_1}, what changes can be identified in the {land_cover}?',
                     'What is the two-point delta in the {land_cover} from {time_0} to {time_1} (consider only these two timestamps)?'],
}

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

def _decode_transitions_with_area(code_counts, idx2name):
    """
    根据 code -> 像素个数 的统计结果，解析变化映射并做面积过滤。

    规则：
      - code = 10 * src + dst, src/dst 是 land_cover_index 中的数字编码；
      - 若 (src 或 dst) 属于 {vegetation, non-vegetated surface}，该 code 像素数阈值为 10000；
      - 否则（涉及 water / buildings / playground），阈值为 1000；
      - 一旦某个类别作为 src 或 dst 出现在“不达标”的变化中，
        则该类别相关的所有变化（不论它是 src 还是 dst）全部删掉。
    """
    valid_indices = set(idx2name.keys())

    high_thresh_classes = {"vegetation", "non-vegetated surface"}
    low_thresh_classes = {"water", "buildings", "playground"}  # 只是注释意义，逻辑里用不到这个集合

    # 暂存：src_name -> set(dst_name)
    src_to_dsts = {}
    # 只要某个类在任何一条变化中不达标，就加入这里
    invalid_labels = set()

    for v, count in code_counts.items():
        # 忽略明显无效值
        if v < 11 or v > 99:
            continue

        src = v // 10
        dst = v % 10

        if src == dst:
            continue
        if src not in valid_indices or dst not in valid_indices:
            continue

        src_name = idx2name[src]
        dst_name = idx2name[dst]

        # 决定阈值
        if (src_name in low_thresh_classes) or (dst_name in low_thresh_classes):
            threshold = 1000
        else:
            threshold = 10000

        if count < threshold:
            # 这条变化不显著：src 和 dst 这两个类别都记为“有不达标记录”
            invalid_labels.add(src_name)
            invalid_labels.add(dst_name)
            continue

        # 达标的先暂存下来，稍后再统一根据 invalid_labels 做清理
        src_to_dsts.setdefault(src_name, set()).add(dst_name)

    # 第二遍：根据 invalid_labels 把所有和它相关的边全部删掉
    cleaned_map = {}
    for s, dsts in src_to_dsts.items():
        # 如果 src 本身无效，整类删掉
        if s in invalid_labels:
            continue
        # 同时过滤掉所有无效的 dst
        valid_dsts = {d for d in dsts if d not in invalid_labels}
        if valid_dsts:
            cleaned_map[s] = valid_dsts

    return cleaned_map

def process_masks_in_dirs(mask_parent_paths, land_cover_index, output_json_path):
    """
    遍历 mask_parent_paths 下所有 .png 掩码，统计变化并导出 JSON 列表。
    在原有基础上增加了面积过滤：
      - 若变化涉及 vegetation 或 non-vegetated surface，则该变化 code 的像素数需 ≥ 10000；
      - 否则（涉及 water/buildings/playground），像素数需 ≥ 1000；
      - 若某一 src 类别存在任意一条变化不满足要求，则该 src 的所有变化都不记录。

    JSON 每个元素形如：
    {
        "mask_name": "XXXX_2006_2009.png",
        "time_0": "2006",
        "time_1": "2009",
        "land_cover_change": {
            "vegetation": ["non-vegetated surface"],
            "water": ["buildings", "playground"]
        }
    }
    """
    idx2name = _build_index_to_name(land_cover_index)
    results = []

    for d in tqdm(mask_parent_paths, total=len(mask_parent_paths)):
        for root, _, files in os.walk(d):
            for fname in files:
                if not fname.lower().endswith(".png"):
                    continue
                mask_path = os.path.join(root, fname)

                # 解析时间戳
                time_0, time_1 = extract_time_stamp(fname)

                # 读取掩码并统计每个 code 的像素个数
                arr = _read_mask_as_array(mask_path)
                uniq, counts = np.unique(arr, return_counts=True)
                code_counts = {
                    int(v): int(c) for v, c in zip(uniq.tolist(), counts.tolist())
                }

                # 解析变化映射 + 面积过滤
                change_map_sets = _decode_transitions_with_area(code_counts, idx2name)

                # 将 set 转为有序列表（稳定输出）
                change_map_lists = {k: sorted(list(v)) for k, v in change_map_sets.items()}

                meta = {
                    "mask_name": mask_path,
                    "time_0": time_0,
                    "time_1": time_1,
                    "land_cover_change": change_map_lists
                }
                results.append(meta)

    # 保存为 JSON
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results

if __name__ == "__main__":
    root = data_path_root  # 你的语义变化掩码根目录
    mask_dirs = get_mask_parent_paths(root)
    print(f"发现 {len(mask_dirs)} 个含掩码的二级目录")

    output_json = "./mask_change_metadata_bi_temporal.json"
    metas = process_masks_in_dirs(mask_dirs, land_cover_index, output_json)
    print(f"已生成 {len(metas)} 条记录，保存到：{output_json}")