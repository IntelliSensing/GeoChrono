import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image

prompt_template = {
    "hbb_box": ['What changes have occurred to the land cover within the region <{HBB_BOX}> (originally {land_cover}) comparing {time_0} and {time_1}? Note that different parts of this region may have changed to different land cover types. Select ALL applicable transitions.',
                'Comparing {time_0} and {time_1}, what land cover transitions occurred within the region <{HBB_BOX}> (originally {land_cover})? Different areas within this region may have undergone different changes. Select ALL that apply.',
                'Examine the region <{HBB_BOX}> (originally {land_cover}) between {time_0} and {time_1}. What types of land cover changes occurred within this region? Multiple transitions may have happened in different parts of the region. Select ALL applicable changes.',
                'For the region <{HBB_BOX}> (originally {land_cover}), compare {time_0} and {time_1}: what land cover transitions took place? The region may contain multiple types of changes in different areas. Select ALL that apply.',
                'Between {time_0} and {time_1}, what land cover changes occurred within the region <{HBB_BOX}> (originally {land_cover})? Since this region may cover areas with different changes, select ALL applicable transitions.']
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
output_name = './Temporal_Object_Level_Change_Perception_HBB_Box.json'

metadata = json.load(open('./object_mask_hbb_boxes_metadata.json', 'r'))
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

def analyze_box_transition(mask_path, box, background_ids=(0,)):
    """
    输入:
        mask_path: 掩码文件完整路径 (即 json 里的 mask_name)
        box: [cls_id, xmin_n, ymin_n, xmax_n, ymax_n]  (坐标已归一化到 0~999)
        background_ids: 背景像素值集合, 默认为 (0,)

    返回:
        若成功解析, 返回一个 dict:
        {
            "box_cls_id": int,         # box 中记录的类别 (比如 1=vegetation)
            "dominant_code": int,      # box 内占比最高的非背景像素值 (比如 12)
            "src_id": int,             # 变化前类别ID (1~5)
            "dst_id": int,             # 变化后类别ID (1~5)
            "src_name": str,           # 变化前地物名称
            "dst_name": str            # 变化后地物名称
        }

        若 box 中没有任何非背景像素, 返回 None
    """
    # 读 mask
    mask = _read_mask_as_array(mask_path)
    H, W = mask.shape

    # 反归一化坐标
    cls_id, xmin_n, ymin_n, xmax_n, ymax_n = box

    xmin = denorm_from_999(xmin_n, W - 1)
    xmax = denorm_from_999(xmax_n, W - 1)
    ymin = denorm_from_999(ymin_n, H - 1)
    ymax = denorm_from_999(ymax_n, H - 1)

    # 防止越界与乱序
    xmin = max(0, min(W - 1, xmin))
    xmax = max(0, min(W - 1, xmax))
    ymin = max(0, min(H - 1, ymin))
    ymax = max(0, min(H - 1, ymax))

    if xmax < xmin or ymax < ymin:
        return None

    # 裁剪区域
    crop = mask[ymin:ymax + 1, xmin:xmax + 1]

    # 统计像素值
    vals, counts = np.unique(crop, return_counts=True)

    # 去掉背景
    is_fg = ~np.isin(vals, background_ids)
    vals_fg = vals[is_fg]
    counts_fg = counts[is_fg]

    if vals_fg.size == 0:
        # box 内全是背景
        return None

    # 找到占比最高的非背景像素值
    idx_max = counts_fg.argmax()
    dominant_code = int(vals_fg[idx_max])

    # 解析变化编码: v = 10 * src + dst
    src_id = dominant_code // 10
    dst_id = dominant_code % 10

    # 映射到名称
    idx2name = _build_index_to_name(land_cover_index)
    src_name = idx2name.get(src_id, f"unknown({src_id})")
    dst_name = idx2name.get(dst_id, f"unknown({dst_id})")

    result = {
        "box_cls_id": int(cls_id),
        "dominant_code": dominant_code,
        "src_id": int(src_id),
        "dst_id": int(dst_id),
        "src_name": src_name,
        "dst_name": dst_name
    }
    return result


for sample in tqdm(metadata, total=len(metadata)):
    sample_data_list = []
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']
    land_cover_change = sample.get('land_cover_change', {})

    for orin_type, box_lists in sample['mask'].items():
        if len(box_lists) < 1:
            continue
        else:
            change_lists = land_cover_change.get(orin_type, [])
            for idx, box in enumerate(box_lists):
                if idx >= len(change_lists):
                    continue

                dst_names = change_lists[idx]  # 当前 box 对应的变化目标类别列表（可能有多个）
                if not dst_names:
                    # 如果这个 box 没有任何变化（空列表），通常可以跳过
                    continue

                data_dict = {}
                data_dict['image_list'] = image_list
                data_dict['time_stamps'] = time_stamps
                prompts = random.choice(prompt_template['hbb_box']).format(HBB_BOX=', '.join([str(box[1]), str(box[2]), str(box[3]), str(box[4])]), time_0=time_0,
                                                                                 time_1=time_1, land_cover='building' if orin_type == 'buildings' else orin_type)
                data_dict['prompts'] = prompts
                data_dict['HBB_Box'] = [denorm_from_999(box[1], 1023), denorm_from_999(box[2], 1023), denorm_from_999(box[3], 1023), denorm_from_999(box[4], 1023)]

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
                data_dict['cls_description'] = 'Object-level Change Analysis with HBB Box'
                data_dict['task_type'] = 'Multiple Choice'  # 单选 -> 多选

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