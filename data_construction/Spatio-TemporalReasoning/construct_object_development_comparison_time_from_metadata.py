import json
import random
from tqdm import tqdm

prompt_template = ['Comparing the {land_cover_1} grounded by <{HBB_Box_1}> and the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, which is built earlier?',
                   'Comparing the {land_cover_1} grounded by <{HBB_Box_1}> with the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, identify which was built earlier.',
                   'Which was built earlier: the {land_cover_1} at <{HBB_Box_1}> or the {land_cover_2} at <{HBB_Box_2}> in {time_0}?',
                   'Of the {land_cover_1} grounded by <{HBB_Box_1}> and the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, determine which appeared first in time.',
                   'Between the {land_cover_1} located at <{HBB_Box_1}> and the {land_cover_2} located at <{HBB_Box_2}> in {time_0}, which one was constructed first?']

metadata = json.load(open('./object_development_comparison_time_metadata.json', 'r'))

output_name = './Object_Development_Comparison_HBB_Box.json'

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

    # ===== 1. 收集所有对象（buildings + playground） =====
    objs = []

    for obj in sample.get('buildings', []):
        objs.append({
            "land_cover": "buildings",
            "HBB_Box": obj["HBB_Box"],
            "time_stamp": obj["time_stamp"],  # [start, end]
            "mask_area": obj["mask_area"]
        })

    for obj in sample.get('playground', []):
        objs.append({
            "land_cover": "playground",
            "HBB_Box": obj["HBB_Box"],
            "time_stamp": obj["time_stamp"],
            "mask_area": obj["mask_area"]
        })

    # 至少需要两个对象才能构造对比
    if len(objs) < 2:
        continue

    # ===== 2. 检查 time_stamp 起始年份是否都有差异 =====
    start_years = set(int(o["time_stamp"][0]) for o in objs)
    if len(start_years) < 2:
        # 所有地物的出现时间相同 -> 作废此 sample
        continue

    # ===== 3. 枚举所有 start_year 不同的组合 (i, j), i < j =====
    valid_pairs = []
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            start_i = int(objs[i]["time_stamp"][0])
            start_j = int(objs[j]["time_stamp"][0])
            if start_i != start_j:
                valid_pairs.append((i, j))

    if not valid_pairs:
        # 按理说不会进入（上面已经检查过 len(start_years) >= 2），保险起见
        continue

    # ===== 4. 为每一个有效组合构造一条 QA =====
    for pair_idx, (i, j) in enumerate(valid_pairs):
        oi = objs[i]
        oj = objs[j]

        # 为了不总是固定 A/B 的角色，这里再随机打乱一次顺序
        pair = [oi, oj]
        random.shuffle(pair)
        obj1, obj2 = pair[0], pair[1]

        land_cover_1 = 'building' if obj1["land_cover"] == 'buildings' else obj1["land_cover"]
        land_cover_2 = 'building' if obj2["land_cover"] == 'buildings' else obj2["land_cover"]
        if land_cover_1 == land_cover_2:
            land_cover_1 = land_cover_1 + '#1'
            land_cover_2 = land_cover_2 + '#2'
        HBB_Box_1 = obj1["HBB_Box"]
        HBB_Box_2 = obj2["HBB_Box"]
        time_stamp_1 = obj1["time_stamp"]  # [start1, end1]
        time_stamp_2 = obj2["time_stamp"]

        start1 = int(time_stamp_1[0])
        start2 = int(time_stamp_2[0])

        # 起始时间更早的那个是正确答案
        if start1 < start2:
            correct_idx = 0
        elif start2 < start1:
            correct_idx = 1
        else:
            # 理论上不会发生：因为我们只保留 start_year 不同的 pair
            continue

        # ===== 5. 构造 prompt =====
        hbb_str_1 = ', '.join([str(HBB_Box_1[1]), str(HBB_Box_1[2]), str(HBB_Box_1[3]), str(HBB_Box_1[4])])
        hbb_de_1 = [denorm_from_999(HBB_Box_1[1], 1023), denorm_from_999(HBB_Box_1[2], 1023), denorm_from_999(HBB_Box_1[3], 1023), denorm_from_999(HBB_Box_1[4], 1023)]
        hbb_str_2 = ', '.join([str(HBB_Box_2[1]), str(HBB_Box_2[2]), str(HBB_Box_2[3]), str(HBB_Box_2[4])])
        hbb_de_2 = [denorm_from_999(HBB_Box_2[1], 1023), denorm_from_999(HBB_Box_2[2], 1023),
                    denorm_from_999(HBB_Box_2[3], 1023), denorm_from_999(HBB_Box_2[4], 1023)]

        tmpl = random.choice(prompt_template)
        prompt = tmpl.format(
            land_cover_1=land_cover_1,
            land_cover_2=land_cover_2,
            HBB_Box_1=hbb_str_1,
            HBB_Box_2=hbb_str_2,
            time_0=time_1
        )

        # ===== 6. 选项 A/B =====
        option_A = f"{land_cover_1}"
        option_B = f"{land_cover_2}"

        options_list = [option_A, option_B]
        options_str = f"A. {option_A}, B. {option_B}."

        correct_option_text = options_list[correct_idx]
        correct_letter = 'A' if correct_idx == 0 else 'B'

        # ===== 7. 组装 data_dict，一对组合就是一个样本 =====
        data_dict = {
            "image_list": image_list,
            "time_stamps": time_stamps,
            "time_stamp_1": time_stamp_1,
            "time_stamp_2": time_stamp_2,

            "prompt": prompt,
            "HBB_Box_1": hbb_de_1,
            "HBB_Box_2": hbb_de_2,
            "options_list": options_list,
            "options_str": options_str,

            "ground_truth": [correct_option_text],
            "ground_truth_option": correct_letter + ".",
            "task": 'Spatio-Temporal Reasoning',
            "cls_description": 'Object-level Development Comparison with HBB-Box',
            "task_type": 'Single Choice'
        }

        data_list.append(data_dict)

# ===== 8. 写出结果 =====
with open(output_name, 'w') as f:
    json.dump(data_list, f, indent=2)

print(f"Done. Saved {len(data_list)} QA samples to {output_name}")