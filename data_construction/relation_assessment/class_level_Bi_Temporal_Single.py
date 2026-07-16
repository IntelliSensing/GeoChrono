import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm

prompt_template = {
    "single-choice": ['How has the area of {land_cover} changed between {time_0} and {time_1}? Choose from expanded or reduced.',
                      'Classify the change in {land_cover} area between {time_0} and {time_1}, pick expanded or reduced only.',
                      'Determine how the area of {land_cover} changed comparing {time_0} and {time_1}, your answer must be either expanded or reduced.',
                      'How did the area of {land_cover} change comparing {time_0} vs. {time_1}? Select one: expanded or reduced.']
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

def process_masks_in_dirs(mask_parent_paths, land_cover_index, output_json_path):
    """
    遍历 mask_parent_paths 下所有 .png 掩码，统计各类地物在 time_0 和 time_1 的
    像素面积变化情况（expand / reduce），并导出 JSON 列表。

    变化过滤规则：
      - 若 cls_name ∈ {vegetation, non-vegetated surface}，
        只有当 |target_count - orig_count| > 5000 时才记录；
      - 若 cls_name ∈ {water, buildings, playground}，
        只有当 |target_count - orig_count| > 1000 时才记录。

    输出 JSON 每个元素形式：
    {
        "mask_name": "XXXX_2006_2009.png",
        "time_0": "2006",
        "time_1": "2009",
        "land_cover_change": {
            "vegetation": "expand",
            "water": "reduce"
        }
    }
    """
    idx2name = _build_index_to_name(land_cover_index)
    idx_set = set(idx2name.keys())
    results = []

    # 定义两类地物的阈值
    high_thresh_classes = {"vegetation", "non-vegetated surface"}  # 5000
    middle_thresh_classes = {"buildings"}
    low_thresh_classes = {"water", "playground"}      # 1000

    for d in tqdm(mask_parent_paths, total=len(mask_parent_paths)):
        for root, _, files in os.walk(d):
            for fname in files:
                if not fname.lower().endswith(".png"):
                    continue
                mask_path = os.path.join(root, fname)

                # 解析时间戳
                time_0, time_1 = extract_time_stamp(fname)

                # 读取掩码
                arr = _read_mask_as_array(mask_path)

                # 解码出每个像素的 src/dst 类别 index
                src_idx = arr // 10
                dst_idx = arr % 10

                land_cover_change = {}

                # 对每个地物类别计算在 time_0 / time_1 的像素数
                for cls_name, cls_index in land_cover_index.items():
                    if cls_index not in idx_set:
                        continue

                    # time_0: 统计 src == index 的像素数
                    orig_count = int((src_idx == cls_index).sum())
                    # time_1: 统计 dst == index 的像素数
                    target_count = int((dst_idx == cls_index).sum())

                    # 两个时间点都为 0，就说明该类在整个 patch 中不存在，跳过
                    if orig_count == 0 and target_count == 0:
                        continue

                    # 计算变化幅度
                    delta = target_count - orig_count
                    abs_delta = abs(delta)

                    # 根据类别确定阈值
                    if cls_name in high_thresh_classes:
                        threshold = 30000
                    elif cls_name in middle_thresh_classes:
                        threshold = 20000
                    else:  # 水体 / 操场
                        threshold = 1000

                    # 变化幅度不够大就直接跳过，不写入 JSON
                    if abs_delta <= threshold:
                        continue

                    # 幅度达标后，再判断是扩大还是缩小
                    if delta > 0:
                        land_cover_change[cls_name] = "expand"
                    elif delta < 0:
                        land_cover_change[cls_name] = "reduce"
                    # 如果 delta == 0 理论上已经被 abs_delta <= threshold 过滤掉了

                meta = {
                    "mask_name": mask_path,
                    "time_0": time_0,
                    "time_1": time_1,
                    "land_cover_change": land_cover_change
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

    output_json = "./mask_change_metadata_bi_temporal_single.json"
    metas = process_masks_in_dirs(mask_dirs, land_cover_index, output_json)
    print(f"已生成 {len(metas)} 条记录，保存到：{output_json}")