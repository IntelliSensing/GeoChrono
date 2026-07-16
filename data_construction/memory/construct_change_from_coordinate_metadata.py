import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image

prompt_template = {
    "geo_point": ['The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nAt which exact timestamp does the object {land_cover} in {time_0} referred to by the coordinate {coo_3} undergo a change to other land cover type?',
                'Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.\nIdentify the interval during which the {land_cover} in {time_0} grounded by the coordinate {coo_3} changed to other land cover.',
                'The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.\nNow answer:\nWhat time range captures the change in land cover type of the object {land_cover} in {time_0} grounded by the coordinate {coo_3}?',
                'The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner. Now respond: During what time interval does the object marked as {land_cover} in {time_0} and grounded by the coordinate {coo_3} undergo a transition to another land-cover class?']
}

land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Object_Change_Memory_Coordinate.json'

metadata = json.load(open('./metadata_object_target_change_timestamp_coordinate.json', 'r'))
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

for sample in tqdm(metadata, total=len(metadata)):
    data_dict = {}
    mask_name = sample['cur_mask_path']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['cur_time_0'], sample['cur_time_1']
    data_dict['image_list'] = image_list
    data_dict['time_stamps'] = time_stamps
    coo1 = process_coordinate_string(sample['image_coo_1'])
    coo2 = process_coordinate_string(sample['image_coo_2'])
    coo3 = process_coordinate_string([sample['center_x'], sample['center_y']])
    prompts = random.choice(prompt_template['geo_point']).format(
        crs_system=sample['crs'], coo_1=coo1, coo_2=coo2, coo_3=coo3,
        land_cover='building' if sample['src_name'] == 'buildings' else sample['src_name'], time_0=sample['stable_interval'][0] if sample['case'] == 'before_prior_change' else sample['origin_interval'][0])
    data_dict['prompts'] = prompts
    data_dict['point'] = [sample['center_row'], sample['center_col']]

    # ==== 多选 ground truth & options ====
    image_years = [time_stamps[index][:4] + '-' + time_stamps[index + 1][:4] for index in range(len(time_stamps) - 1)]
    # 候选 target 类别：所有 land_cover_list 中，除了源 orin_type 本身
    candidates = [year_stamp for year_stamp in image_years]

    # 构造 (类别名, 选项字符串) 对，例如 ("water", "vegetation to water")
    option_pairs = [(year.split('-')[0], year) for year in candidates]

    # 打乱选项顺序
    random.shuffle(option_pairs)

    # options_list：真正展示给模型/人的文本
    options_list = [opt_str for (_, opt_str) in option_pairs]
    data_dict['options_list'] = options_list

    # options_str：带 A/B/C/... 的串
    options_str = ', '.join(
        [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options_list)]
    ) + '.'
    data_dict['options_str'] = options_str

    # ground_truth: 这个 box 对应的真实变化（可能不止一个）
    # 用 "orin_type to dst" 的形式保存
    ground_truth = [f"{str(time_0)}-{str(time_1)}"]
    data_dict['ground_truth'] = ground_truth

    # ground_truth_option: 正确答案对应的字母（可能多个）
    gt_letters = []
    for i, (orin_year, year) in enumerate(option_pairs):
        if orin_year == str(time_0):
            gt_letters.append(chr(65 + i))
    data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

    # 任务元信息
    data_dict['task'] = 'Memory'
    data_dict['cls_description'] = 'Object-level Change Memory with Coordinate'
    data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

    data_list.append(data_dict)

print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)