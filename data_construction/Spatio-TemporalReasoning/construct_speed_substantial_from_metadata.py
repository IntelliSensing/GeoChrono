import json
from tqdm import tqdm
import os
import random

prompt_template = {
    "substantial": ['During which timeframe did the most substantial transformations in {land_cover} occur?',
                    'In which interval did the {land_cover} undergo the sharpest change?',
                    'Identify the time interval during which the {land_cover} exhibited the greatest degree of change.',
                    'What is the timeframe in which the {land_cover} showed the most marked shift?',
                    'Specify the interval over which the {land_cover} experienced the most substantial changes.']
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Change_Speed_Substantial.json'

metadata = json.load(open('./speed_substantial_metadata.json', 'r'))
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

for sample in tqdm(metadata, total=len(metadata)):
    sample_data_list = []
    mask_name = sample['total_mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']

    for orin_type, time_stamp in sample['land_cover'].items():
        if len(time_stamp) == 2:
            data_dict = {}
            data_dict['image_list'] = image_list
            data_dict['time_stamps'] = time_stamps
            prompts = random.choice(prompt_template['substantial']).format(land_cover=orin_type)
            data_dict['prompts'] = prompts

            # ==== 多选 ground truth & options ====
            image_years = [time_stamps[index][:4] + '-' + time_stamps[index + 1][:4] for index in
                           range(len(time_stamps) - 1)]
            # 候选 target 类别：所有 land_cover_list 中，除了源 orin_type 本身
            candidates = [year_stamp for year_stamp in image_years]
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
            ground_truth = [f"{str(time_stamp[0])}-{str(time_stamp[1])}"]
            data_dict['ground_truth'] = ground_truth

            # ground_truth_option: 正确答案对应的字母（可能多个）
            gt_letters = []
            for i, (orin_year, year) in enumerate(option_pairs):
                if orin_year == str(time_stamp[0]):
                    gt_letters.append(chr(65 + i))
            data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

            # 任务元信息
            data_dict['task'] = 'Spatio-Temporal Reasoning'
            data_dict['cls_description'] = 'Change Speed Substantial Reasoning'
            data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

            sample_data_list.append(data_dict)
        else:
            continue

    for data_sample in sample_data_list:
        data_list.append(data_sample)

print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)