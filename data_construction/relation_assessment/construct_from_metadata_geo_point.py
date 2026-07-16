import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import xy

prompt_template = {
    "geo_point": ['The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nNow answer:\nWhat land cover changes have occurred at the location {coo_3} (originally {land_cover}) comparing {time_0} and {time_1}? The surrounding area may have undergone different types of transitions. Select ALL that apply.',
                'The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.\nNow answer:\nComparing {time_0} and {time_1}, what land cover transitions occurred at coordinate {coo_3} (originally {land_cover})? Multiple types of changes may have happened in this area. Select ALL applicable transitions.',
                'Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.\nPlease answer:\nWhat types of land cover changes occurred at {coo_3} (originally {land_cover}) between {time_0} and {time_1}? Different parts of this area may have changed to different land cover types. Select ALL that apply.',
                'The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner.\nNow respond:\nFor the location {coo_3} (originally {land_cover}), what land cover transitions took place comparing {time_0} and {time_1}? The area may contain multiple types of changes. Select ALL that apply.',
                "Under the coordinate reference system {crs_system}, the image's upper-left coordinate is {coo_1} and its lower-right coordinate is {coo_2}.\nNow answer the following:\nBetween {time_0} and {time_1}, what land cover changes occurred at {coo_3} (originally {land_cover})? Since this area may cover regions with different changes, select ALL applicable transitions."]
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Temporal_Object_Level_Change_Perception_Geo_Coordinate.json'

metadata = json.load(open('./object_mask_points_geo_metadata.json', 'r'))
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

def get_coo1_coo2(image_0, time_0):
    """
    输入 image_list，从其中找到年份包含 time_0 的 tif 图片，
    利用其地理变换信息，获取左上角和右下角像素的地理坐标。

    返回:
        coo_1, coo_2
        coo_1: (x_ul, y_ul)  左上角
        coo_2: (x_lr, y_lr)  右下角
    """

    # 3) 用 rasterio 解析左上角 / 右下角坐标
    with rasterio.open(image_0) as src:
        h = src.height
        w = src.width
        transform = src.transform

        # 左上角像素 (row=0, col=0) 的左上角坐标
        x_ul, y_ul = xy(transform, 0, 0, offset="ul")

        # 右下角像素 (row=h-1, col=w-1) 的右下角坐标
        x_lr, y_lr = xy(transform, h - 1, w - 1, offset="lr")

    coo_1 = (float(x_ul), float(y_ul))
    coo_2 = (float(x_lr), float(y_lr))
    return coo_1, coo_2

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
    sample_data_list = []
    sample_crs = sample['crs']
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']
    land_cover_change = sample.get('land_cover_change', {})

    for orin_type, point_lists in sample['mask'].items():
        if len(point_lists) < 1:
            continue
        else:
            change_lists = land_cover_change.get(orin_type, [])
            for idx, point in enumerate(point_lists):
                if idx >= len(change_lists):
                    continue

                dst_names = change_lists[idx]  # 当前 box 对应的变化目标类别列表（可能有多个）
                if not dst_names:
                    # 如果这个 box 没有任何变化（空列表），通常可以跳过
                    continue
                if len(dst_names) == 1 and dst_names[0] == orin_type:
                    continue

                data_dict = {}
                data_dict['image_list'] = image_list
                data_dict['time_stamps'] = time_stamps
                image_0 = sample['image_0']
                coordinate_0, coordinate_1 = get_coo1_coo2(image_0, time_0)
                coor_0 = process_coordinate_string(coordinate_0)
                coor_1 = process_coordinate_string(coordinate_1)
                coor_2 = process_coordinate_string([point['x'], point['y']])
                prompts = random.choice(prompt_template['geo_point']).format(crs_system=sample_crs, coo_1=coor_0, coo_2=coor_1, coo_3=coor_2, time_0=time_0, time_1=time_1, land_cover='building' if orin_type == 'buildings' else orin_type)
                data_dict['prompts'] = prompts
                data_dict['point'] = [point['row'], point['col']]

                # ==== 多选 ground truth & options ====

                # 候选 target 类别：所有 land_cover_list 中，除了源 orin_type 本身
                candidates = [cls for cls in land_cover_list if cls != orin_type]

                # 构造 (类别名, 选项字符串) 对，例如 ("water", "vegetation to water")
                option_pairs = [(cls, f"{orin_type} to {cls}") for cls in candidates]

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
                ground_truth = [f"{orin_type} to {dst}" for dst in dst_names]
                data_dict['ground_truth'] = ground_truth

                # ground_truth_option: 正确答案对应的字母（可能多个）
                gt_letters = []
                for i, (cls_name, opt_str) in enumerate(option_pairs):
                    if cls_name in dst_names:
                        gt_letters.append(chr(65 + i))
                data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

                # 任务元信息
                data_dict['task'] = 'Relation_Assessment'
                data_dict['cls_description'] = 'Object-level Change Analysis with Geo Coordinate'
                data_dict['task_type'] = 'Multiple Choice'

                sample_data_list.append(data_dict)

    if len(sample_data_list) < 1:
        continue
    else:
        for data_sample in sample_data_list:
            data_list.append(data_sample)

print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)