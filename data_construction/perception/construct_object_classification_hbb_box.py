import os
import json
from tqdm import tqdm
import random

prompt_template = ['Classify the land cover type of the <{HBB_Box}>-grounded region in {time_0}.',
                   'In {time_0}, what is the land cover type of the region grounded by <{HBB_Box}>?',
                   'Identify the land-cover type of the region grounded by <{HBB_Box}> in {time_0}.',
                   'What land-cover class does the <{HBB_Box}>-grounded region belong to at {time_0}?',
                   'Provide the land-cover classification for the area defined by <{HBB_Box}> at {time_0}.']

metadata = json.load(open('./metadata_object_classification_hbb_box.json', 'r'))
output_name = './Object_Classification_HBB_Box.json'

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}
search_path = '/path/to/DynamicVL/test/metadata.json'

search_dict = json.load(open(search_path, 'r'))

data_list = []

def denorm_from_999(v, max_v):
    """
    将 0~999 的归一化坐标反归一化为 0~max_v 的像素坐标
    max_v = W-1 或 H-1
    """
    return int(round(v / 999.0 * max_v))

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

    for src_land_cover, box_lists in sample['target_land_cover'].items():
        for box in box_lists:
            data_dict = {}
            data_dict['image_list'] = image_list
            data_dict['time_stamps'] = time_stamps
            prompts = random.choice(prompt_template).format(
                HBB_Box=', '.join([str(box[1]), str(box[2]), str(box[3]), str(box[4])]),
                time_0=time_1)
            data_dict['prompts'] = prompts
            data_dict['HBB_Box'] = [denorm_from_999(box[1], 1023), denorm_from_999(box[2], 1023), denorm_from_999(box[3], 1023), denorm_from_999(box[4], 1023)]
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
            data_dict['cls_description'] = 'Object-level Land Cover Classification with HBB Box'
            data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

            data_list.append(data_dict)

print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)