import os
import json
import random
from tqdm import tqdm

prompt_template = {
    "multi-choice": ['What changes has the {land_cover} undergone between {time_0} and {time_1}?',
                     'How has the {land_cover} changed comparing {time_0} and {time_1}?',
                     'What changes can be observed in the {land_cover} between {time_0} and {time_1}?',
                     'Comparing {time_0} vs. {time_1}, what changes can be identified in the {land_cover}?',
                     'What is the two-point delta in the {land_cover} from {time_0} to {time_1} (consider only these two timestamps)?'],
    "single-choice": ['How has the area of {land_cover} changed between {time_0} and {time_1}? Choose from expanded or reduced.',
                      'Classify the change in {land_cover} area between {time_0} and {time_1}, pick expanded or reduced only.',
                      'Determine how the area of {land_cover} changed comparing {time_0} and {time_1}, your answer must be either expanded or reduced.',
                      'How did the area of {land_cover} change comparing {time_0} vs. {time_1}? Select one: expanded or reduced.'],
    "long_temporal": ['What changes has the {land_cover} undergone in the period of {time_0} to {time_1}?',
                      'Across the entire time span from {time_0} to {time_1}, what changes did the {land_cover} undergo?',
                      'During the interval spanning {time_0} to {time_1}, what changes did the {land_cover} experience?',
                      'Over the timeframe from {time_0} through {time_1}, what changes are observed in the {land_cover}?',
                      'Within the period {time_0}–{time_1}, what changes has the {land_cover} exhibited?']
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Long_Temporal_Class_Level_Change_Perception.json'

metadata = json.load(open('./mask_change_metadata_long_temporal.json', 'r'))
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
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']
    for orin_type, tar_type in sample['land_cover_change'].items():
        data_dict = {}
        options = land_cover_list.copy()
        random.shuffle(options)
        data_dict['image_list'] = image_list
        data_dict['time_stamps'] = time_stamps
        prompts = random.choice(prompt_template['long_temporal']).format(land_cover=orin_type, time_0=time_0, time_1=time_1)
        data_dict['prompts'] = prompts
        ground_truth = tar_type
        data_dict['ground_truth'] = ground_truth
        options.remove(orin_type)
        options_list = [orin_type + ' to ' + target for target in options]
        data_dict['options_list'] = options_list
        options_str = ', '.join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options_list)]) + '.'
        data_dict['options_str'] = options_str
        ground_truth_option = ', '.join([f"{chr(65+i)}" for i, opt in enumerate(options) if opt in ground_truth]) + '.'
        data_dict['ground_truth_option'] = ground_truth_option
        data_dict['task'] = 'Relation_Assessment'
        data_dict['cls_description'] = 'Long-Temporal Class-level Change Analysis'
        data_dict['task_type'] = 'Multiple Choice'
        sample_data_list.append(data_dict)
    for data_sample in sample_data_list:
        data_list.append(data_sample)


print('样本数量为{length}条！'.format(length=len(data_list)))
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)