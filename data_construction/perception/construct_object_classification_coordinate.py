import os
import json
from tqdm import tqdm
import random

prompt_template = ['The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nClassify the land cover type of the {coo_3}-grounded region in {time_0}.',
                   'The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner at {coo_2}. In {time_0}, what is the land cover type of the region grounded by coordinate {coo_3}?',
                   'The image is defined under the {crs_system} coordinate reference system, with {coo_1} as the upper-left coordinate and {coo_2} as the lower-right. Identify the land-cover type of the region grounded by the coordinate {coo_3} in {time_0}.',
                   'The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nNow Answer:\nWhat land-cover class does the {coo_3}-grounded region belong to at {time_0}?',
                   'Given that the image uses the {crs_system} coordinate reference system, where {coo_1} marks the upper-left corner and {coo_2} the lower-right. Provide the land-cover classification for the area defined by the coordinate {coo_3} at {time_0}.']

metadata = json.load(open('./metadata_object_classification_coordinate.json', 'r'))
output_name = './Object_Classification_Coordinate.json'

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}
search_path = '/path/to/DynamicVL/test/metadata.json'

search_dict = json.load(open(search_path, 'r'))

data_list = []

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

for sample in tqdm(metadata, total=len(metadata)):
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']

    for src_land_cover, point_lists in sample['target_land_cover'].items():
        for point in point_lists:
            data_dict = {}
            data_dict['image_list'] = image_list
            data_dict['time_stamps'] = time_stamps
            crs_str = sample['image_crs']
            coo1 = process_coordinate_string(sample['image_geo_bounds']['top_left'])
            coo2 = process_coordinate_string(sample['image_geo_bounds']['bottom_right'])
            coo3 = process_coordinate_string([point[-4], point[-3]])
            prompts = random.choice(prompt_template).format(
                crs_system=crs_str, coo_1=coo1, coo_2=coo2, coo_3=coo3,
                time_0=time_1)
            data_dict['prompts'] = prompts
            data_dict['point'] = [point[-2], point[-1]]
            # ==== 多选 ground truth & options ====
            candidates = [land_cover for land_cover in land_cover_list]

            # 构造 (类别名, 选项字符串) 对，例如 ("water", "vegetation to water")
            option_pairs = [(index, land_cover) for index, land_cover in enumerate(candidates)]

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
            ground_truth = [src_land_cover]
            data_dict['ground_truth'] = ground_truth

            # ground_truth_option: 正确答案对应的字母（可能多个）
            gt_letters = []
            for i, (index, land_cover) in enumerate(option_pairs):
                if land_cover in ground_truth:
                    gt_letters.append(chr(65 + i))
            data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

            # 任务元信息
            data_dict['task'] = 'Perception'
            data_dict['cls_description'] = 'Object-level Land Cover Classification with Geo Coordinate'
            data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

            data_list.append(data_dict)

print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)