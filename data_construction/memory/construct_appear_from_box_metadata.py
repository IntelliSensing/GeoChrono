import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image

prompt_template = {
    "hbb_box": ['During which timeframe did the current continuous presence of {land_cover} in {time_0} grounded by <{HBB_Box}> begin?',
                'In which time window did the current continuous presence of the {land_cover} in {time_0} grounded by <{HBB_Box}> begin?',
                'Within the temporal observations, at what interval did the <{HBB_Box}>-grounded {land_cover} in {time_0} begin its current continuous presence?',
                'Identify the interval during which the <{HBB_Box}>-grounded {land_cover} in {time_0} began its current continuous presence.']
}

land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Object_Appear_Memory_HBB_Box.json'

metadata = json.load(open('./metadata_object_target_appear_timestamp_hbb_box.json', 'r'))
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


for sample in tqdm(metadata, total=len(metadata)):
    sample_data_list = []
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']
    appear_time_stamp = sample.get('appear_time_stamp', {})

    for orin_type, box_lists in sample['target_land_cover'].items():
        if len(box_lists) < 1:
            continue
        else:
            time_stamp_list = appear_time_stamp.get(orin_type, [])
            for idx, box in enumerate(box_lists):
                if idx >= len(time_stamp_list):
                    continue

                time_stamp = time_stamp_list[idx]  # 当前 box 对应的变化目标类别列表（可能有多个）
                time_stamp = [str(time_foot) for time_foot in time_stamp]
                if not time_stamp:
                    # 如果这个 box 没有任何变化（空列表），通常可以跳过
                    continue

                data_dict = {}
                data_dict['image_list'] = image_list
                data_dict['time_stamps'] = time_stamps
                prompts = random.choice(prompt_template['hbb_box']).format(HBB_Box=', '.join([str(box[1]), str(box[2]), str(box[3]), str(box[4])]), land_cover='building' if orin_type == 'buildings' else orin_type, time_0=time_1)
                data_dict['prompts'] = prompts
                data_dict['HBB_Box'] = [denorm_from_999(box[1], 1023), denorm_from_999(box[2], 1023), denorm_from_999(box[3], 1023), denorm_from_999(box[4], 1023)]

                # ==== 多选 ground truth & options ====
                image_years = [time_stamps[index][:4] + '-' + time_stamps[index+1][:4] for index in range(len(time_stamps)-1)]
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
                ground_truth = [f"{time_stamp[0]}-{time_stamp[1]}"]
                data_dict['ground_truth'] = ground_truth

                # ground_truth_option: 正确答案对应的字母（可能多个）
                gt_letters = []
                for i, (orin_year, year) in enumerate(option_pairs):
                    if orin_year == time_stamp[0]:
                        gt_letters.append(chr(65 + i))
                data_dict['ground_truth_option'] = ', '.join(gt_letters) + '.'

                # 任务元信息
                data_dict['task'] = 'Memory'
                data_dict['cls_description'] = 'Object-level Appear Memory with HBB Box'
                data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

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