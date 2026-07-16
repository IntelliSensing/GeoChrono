import random
import json
from tqdm import tqdm

prompt_template = ['Comparing the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which is built earlier?',
                   'Between the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which one was built earlier?',
                   'Comparing the {land_cover_1} located at <{HBB_Box_1}> in Region#1 in {time_0} with the {land_cover_2} located at <{HBB_Box_2}> in Region#2 in {time_1}, identify which was constructed first.',
                   'Comparing the {land_cover_1} located at <{HBB_Box_1}> in Region#1 in {time_0} with the {land_cover_2} located at <{HBB_Box_2}> in Region#2 in {time_1}, determine which appeared first in time.',
                   'Of the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which one was constructed first?']

metadata = json.load(open('./object_development_comparison_time_metadata.json', 'r'))

output_name = './Cross_View_Object_Development_Comparison_HBB_Box.json'

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}
search_path = '/path/to/DynamicVL/test/metadata.json'

search_dict = json.load(open(search_path, 'r'))

MIN_AREA_BUILDING = 3000
MIN_AREA_PLAYGROUND = 2000   # “要求不变”，这里沿用 2000，你可以按需调整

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

def intervals_overlap(ts1, ts2):
    """
    判断两个时间区间是否重叠。
    ts1, ts2: [start, end]（整数年）
    举例：2008-2012 与 2010-2014 是重叠的。
    使用闭区间逻辑：
        若 max(start1,start2) <= min(end1,end2) 则认为重叠。
    """
    s1, e1 = int(ts1[0]), int(ts1[1])
    s2, e2 = int(ts2[0]), int(ts2[1])
    return max(s1, s2) <= min(e1, e2)

global_objs = []  # 每个元素代表一个 object（跨所有 sample）

for sample_idx, sample in enumerate(tqdm(metadata, desc="Collecting objects")):
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']

    if not image_list:
        # 没有对应影像信息，就先跳过
        continue

    # ---- buildings ----
    for obj_idx, obj in enumerate(sample.get('buildings', [])):
        area = obj["mask_area"]
        if area < MIN_AREA_BUILDING:
            continue

        global_objs.append({
            "sample_idx": sample_idx,
            "obj_local_idx": obj_idx,
            "land_cover": "buildings",
            "HBB_Box": obj["HBB_Box"],
            "time_stamp": obj["time_stamp"],  # [start, end]
            "mask_area": area,
            "sample_time_0": time_0,
            "sample_time_1": time_1,
            "image_list": image_list,
            "time_stamps": time_stamps,
        })

    # ---- playground ----
    for obj_idx, obj in enumerate(sample.get('playground', [])):
        area = obj["mask_area"]
        if area < MIN_AREA_PLAYGROUND:
            continue

        global_objs.append({
            "sample_idx": sample_idx,
            "obj_local_idx": obj_idx,
            "land_cover": "playground",
            "HBB_Box": obj["HBB_Box"],
            "time_stamp": obj["time_stamp"],
            "mask_area": area,
            "sample_time_0": time_0,
            "sample_time_1": time_1,
            "image_list": image_list,
            "time_stamps": time_stamps,
        })

print(f"Total valid objects collected: {len(global_objs)}")

# ================== 跨场景配对 ==================

data_list = []

indices = list(range(len(global_objs)))
random.shuffle(indices)

used = set()  # 已经配对过的对象 index

for idx in tqdm(indices, desc="Pairing objects (cross-scene)"):
    if idx in used:
        continue

    base_obj = global_objs[idx]
    base_ts = base_obj["time_stamp"]
    base_sample_idx = base_obj["sample_idx"]

    # 在其他 sample 中寻找满足：
    #  - 未被使用
    #  - sample_idx 不同（跨场景）
    #  - time_stamp 与 base_ts 不重叠
    candidates = []
    for j in range(len(global_objs)):
        if j == idx or j in used:
            continue
        cand = global_objs[j]
        if cand["sample_idx"] == base_sample_idx:
            continue
        if intervals_overlap(base_ts, cand["time_stamp"]):
            continue
        candidates.append(j)

    if not candidates:
        # 这个 base_obj 没有可配队友，先放着，不标记 used
        continue

    partner_idx = random.choice(candidates)
    partner_obj = global_objs[partner_idx]

    # 一旦配对成功，这两个 object 就不再参与其他配对
    used.add(idx)
    used.add(partner_idx)

    # ===== 生成 QA 一条 =====

    # 为了不总是固定 A/B 角色，这里随机打乱顺序
    pair = [base_obj, partner_obj]
    random.shuffle(pair)
    obj1, obj2 = pair[0], pair[1]

    # land_cover 文本调整：buildings -> building
    lc1 = 'building' if obj1["land_cover"] == 'buildings' else obj1["land_cover"]
    lc2 = 'building' if obj2["land_cover"] == 'buildings' else obj2["land_cover"]
    # 如果同类地物，就加 #1/#2 区分
    if lc1 == lc2:
        lc1 = lc1 + '#1'
        lc2 = lc2 + '#2'

    HBB_Box_1 = obj1["HBB_Box"]
    HBB_Box_1_de = [denorm_from_999(HBB_Box_1[1], 1023), denorm_from_999(HBB_Box_1[2], 1023), denorm_from_999(HBB_Box_1[3], 1023), denorm_from_999(HBB_Box_1[4], 1023)]
    HBB_Box_2 = obj2["HBB_Box"]
    HBB_Box_2_de = [denorm_from_999(HBB_Box_2[1], 1023), denorm_from_999(HBB_Box_2[2], 1023),
                    denorm_from_999(HBB_Box_2[3], 1023), denorm_from_999(HBB_Box_2[4], 1023)]
    ts1 = obj1["time_stamp"]
    ts2 = obj2["time_stamp"]

    start1 = int(ts1[0])
    start2 = int(ts2[0])

    # 谁建得早，谁是正确答案
    if start1 < start2:
        correct_idx = 0
    elif start2 < start1:
        correct_idx = 1
    else:
        # 理论上不会发生，因为 intervals_overlap 为 False，
        # 意味着一个区间完全在另一个之前或之后
        continue

    # HBB_Box 转成字符串（这里沿用你原来的 4 个元素形式）
    hbb_str_1 = ', '.join([str(HBB_Box_1[1]), str(HBB_Box_1[2]),
                           str(HBB_Box_1[3]), str(HBB_Box_1[4])])
    hbb_str_2 = ', '.join([str(HBB_Box_2[1]), str(HBB_Box_2[2]),
                           str(HBB_Box_2[3]), str(HBB_Box_2[4])])

    # 选一个 prompt 模板
    tmpl = random.choice(prompt_template)

    # 这里的 time_0 是一个“参考时间”，
    # 由于是跨场景，这里取两个场景 time_1 的最大值
    # （你可以按需改成 min 或别的规则）
    # time_ref = str(max(int(obj1["sample_time_1"]), int(obj2["sample_time_1"])))

    prompt = tmpl.format(
        land_cover_1=lc1,
        land_cover_2=lc2,
        HBB_Box_1=hbb_str_1,
        HBB_Box_2=hbb_str_2,
        time_0=obj1["sample_time_1"],
        time_1=obj2["sample_time_1"]
    )

    # 选项 A / B：只用地物名（你原来就是这么做的）
    option_A = f"{lc1}"
    option_B = f"{lc2}"

    options_list = [option_A, option_B]
    options_str = f"A. {option_A}, B. {option_B}."

    correct_option_text = options_list[correct_idx]
    correct_letter = 'A' if correct_idx == 0 else 'B'

    # 为了后续用图像，这里把两个场景的 image_list / time_stamps 都保留下来
    data_dict = {
        "image_list_1": obj1["image_list"],
        "time_stamps_1": obj1["time_stamps"],
        "time_stamp_1": ts1,
        "image_list_2": obj2["image_list"],
        "time_stamps_2": obj2["time_stamps"],
        "time_stamp_2": ts2,

        "prompt": prompt,
        "Region_HBB_Box_1": HBB_Box_1_de,
        "Region_HBB_Box_2": HBB_Box_2_de,
        "options_list": options_list,
        "options_str": options_str,

        "ground_truth": [correct_option_text],
        "ground_truth_option": correct_letter + ".",
        "task": "Spatio-Temporal Reasoning",
        "cls_description": "Cross-View Object-level Development Comparison with HBB-Box",
        "task_type": "Single Choice"
    }

    data_list.append(data_dict)

# ================== 写出结果 ==================

with open(output_name, 'w') as f:
    json.dump(data_list, f, indent=2)

print(f"Done. Saved {len(data_list)} cross-scene QA samples to {output_name}")