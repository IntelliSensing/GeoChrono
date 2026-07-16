import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image

prompt_template = {
    "geo_point": ['The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nNow answer:\nIn chronological order, what distinct phases of land cover did the {land_cover} grounded by the coordinate {coo_3} in {time_0} go through?',
                'The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner at {coo_2}. In chronological order, what distinct land-cover phases did the {land_cover} grounded at coordinate {coo_3} in {time_0} undergo?',
                'The image is defined under the {crs_system} coordinate reference system, with {coo_1} as the upper-left coordinate and {coo_2} as the lower-right. Provide the chronological sequence of distinct land cover phases for the {land_cover} in {time_0} referred to by the coordinate {coo_3}.',
                'Given that the image uses the {crs_system} coordinate reference system, where {coo_1} marks the upper-left corner and {coo_2} the lower-right. What is the chronological sequence of distinct land cover phases for the object {land_cover} in {time_0} identified by the coordinate {coo_3}?']
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Object_History_Memory_Coordinate.json'

metadata = json.load(open('./metadata_object_history_timestamp_coordinate.json', 'r'))
search_dict = json.load(open(search_path, 'r'))

data_list = []

def search_image_lists(sample_id, search_list):
    """
        根据 data_id（sample_id）在全局的 search_list 中查找对应的
        image_list 和 image_years。

        返回:
            (image_list, image_years)
            若未找到，则返回 ([], [])
        """
    for rec in search_list:
        if rec.get("data_id") == sample_id:
            return rec.get("image_list", []), rec.get("image_years", [])
    return [], []

def denorm_from_999(v, max_v):
    """
    将 0~999 的归一化坐标反归一化为 0~max_v 的像素坐标
    max_v = W-1 或 H-1
    """
    return int(round(v / 999.0 * max_v))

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

def process_coordinate_string(coordinate, precision=6):
    """
    将坐标 [x, y] 或 (x, y) 转化为字符串，便于插入到 prompt 中。

    例如:
        [ -96.1234567, 46.9876543 ]
    ->  "(-96.123457, 46.987654)"
    """
    if not isinstance(coordinate, (list, tuple)) or len(coordinate) != 2:
        raise ValueError("coordinate 应为长度为 2 的 list/tuple，例如 [x, y]")

    x, y = coordinate
    fmt = f"{{:.{precision}f}}"
    return f"({fmt.format(x)}, {fmt.format(y)})"

for sample in tqdm(metadata, total=len(metadata)):
    data_dict = {}
    mask_name = sample['total_mask_path']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['total_time_0'], sample['total_time_1']
    data_dict['image_list'] = image_list
    data_dict['time_stamps'] = time_stamps
    coo1 = process_coordinate_string(sample['coo_1'])
    coo2 = process_coordinate_string(sample['coo_2'])
    coo3 = process_coordinate_string([sample['center_x'], sample['center_y']])
    crs = sample['crs']

    prompts = random.choice(prompt_template['geo_point']).format(
        crs_system=crs, coo_1=coo1, coo_2=coo2, coo_3=coo3,
        land_cover='building' if sample['dst_name_total'] == 'buildings' else sample['dst_name_total'],
        time_0=time_1)
    data_dict['prompts'] = prompts
    data_dict['point'] = [sample['center_row'], sample['center_col']]

    # ==== 构造 ground_truth 的 land cover 序列（按时间顺序） ====
    # history 已按时间升序构造：
    # 第一个节点：使用 src_name（起点）和 dst_name（第一段后状态）
    # 后续节点：使用每段的 dst_name
    ground_truth_list = []

    history = sample['history']

    # 首段：起始 src + 首段 dst
    first_src = history[0]['src_name']
    first_dst = history[0]['dst_name']
    ground_truth_list.append(first_src)
    ground_truth_list.append(first_dst)

    # 中间段：从第二个 history 元素开始，把 dst_name 接上
    for idx in range(1, len(history)):
        ground_truth_list.append(history[idx]['dst_name'])

    # 最终段：加上 total mask 的最终 dst（如果和前一状态不同）
    final_dst = sample['dst_name_total']
    ground_truth_list.append(final_dst)

    # 如果最后两段一样，就去掉重复的最后一个
    if len(ground_truth_list) >= 2 and ground_truth_list[-1] == ground_truth_list[-2]:
        ground_truth_list.pop()

    # 去掉内部连续重复（比如 vegetation, vegetation, water）
    deduped = [ground_truth_list[0]]
    for name in ground_truth_list[1:]:
        if name != deduped[-1]:
            deduped.append(name)
    ground_truth_list = deduped

    # 文本形式的 ground_truth（直接按时间顺序输出）
    ground_truth_str = ', '.join(ground_truth_list) + '.'
    data_dict['ground_truth'] = ground_truth_str

    # ==== 多选 ground truth & options ====
    # 候选 land cover 类型：固定 5 类
    candidates = [land for land in land_cover_list]

    # 每个候选一个 pair：(类别 id, 名称)
    option_pairs = [(land_cover_index[cand], cand) for cand in candidates]

    # 打乱选项顺序
    random.shuffle(option_pairs)

    # options_list：真正展示给模型/人的文本（就是地物名称）
    options_list = [opt_str for (_, opt_str) in option_pairs]
    data_dict['options_list'] = options_list

    # options_str：带 A/B/C/... 的串
    options_str = ', '.join(
        [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options_list)]
    ) + '.'
    data_dict['options_str'] = options_str

    # ==== 严格按照选项顺序映射正确答案 ====
    # ground_truth_list 是时间顺序的地物名称
    # 我们要找到每个地物名称在 options_list 中对应的字母
    gt_letters = []
    for name in ground_truth_list:
        if name not in options_list:
            # 理论上不会发生，除非 land_cover_list 与实际名称不对齐
            continue
        idx_opt = options_list.index(name)  # 选项中的位置
        letter = chr(65 + idx_opt)  # A/B/C/...
        gt_letters.append(letter)

    # ground_truth_option：例如 "B, D, A."
    data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

    # 任务元信息
    data_dict['task'] = 'Memory'
    data_dict['cls_description'] = 'Object-level History Memory with Coordinate'
    data_dict['task_type'] = 'Multiple Choice'  # 多选题（按顺序选择多个类别）

    data_list.append(data_dict)

print('样本数量为 {length} 条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)