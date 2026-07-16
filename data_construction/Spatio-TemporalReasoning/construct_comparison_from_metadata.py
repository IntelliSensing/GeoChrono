import json
import math
from tqdm import tqdm
import random
import itertools

metadata = json.load(open('./metadata_region_comparison_hbb_box.json', 'r'))

prompt_template = ['Comparing Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}> and Region4 <{HBB_Box_4}>, which is developed more from {time_0} to {time_1}?',
                   'Among Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}> and Region4 <{HBB_Box_4}>, which is the most developed from {time_0} to {time_1}?',
                   'Between Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, and Region4 <{HBB_Box_4}>, which one shows greater development from {time_0} to {time_1}?',
                   'Considering Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, and Region4 <{HBB_Box_4}>, identify which region is the most developed between {time_0} and {time_1}.',
                   'From {time_0} to {time_1}, which of the regions: Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, or Region4 <{HBB_Box_4}>, demonstrates the most substantial development?']

output_name = './Region_Comparison_HBB_Box.json'

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}
search_path = '/path/to/DynamicVL/test/metadata.json'

search_dict = json.load(open(search_path, 'r'))

data_list = []

def _sanitize_box(b):
    """确保 bbox 为 (x1,y1,x2,y2) 且 x1<x2, y1<y2。"""
    x1, y1, x2, y2 = b
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)

def box_area(b):
    x1, y1, x2, y2 = _sanitize_box(b)
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    return w * h

def is_contained(inner, outer, strict=False):
    """
    判断 inner 是否被 outer 完全包含。
    strict=False: 允许边界相等（完全相同也算包含，用于去重）
    strict=True : 必须严格在内部（边界相等不算）
    """
    ix1, iy1, ix2, iy2 = _sanitize_box(inner)
    ox1, oy1, ox2, oy2 = _sanitize_box(outer)
    if strict:
        return (ix1 > ox1) and (iy1 > oy1) and (ix2 < ox2) and (iy2 < oy2)
    else:
        return (ix1 >= ox1) and (iy1 >= oy1) and (ix2 <= ox2) and (iy2 <= oy2)

def has_any_containment(boxes, strict=False):
    """任意一对存在包含关系则返回 True。"""
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            if is_contained(boxes[i], boxes[j], strict=strict) or is_contained(boxes[j], boxes[i], strict=strict):
                return True
    return False

def area_stats_ok(boxes, area_ratio_thr=4.0, area_cv_thr=0.7, min_area_thr=0):
    """
    面积差异筛选：
    - 最大/最小 <= area_ratio_thr
    - CV = std/mean <= area_cv_thr
    - 可选：最小面积 >= min_area_thr（避免极小框）
    """
    areas = [box_area(b) for b in boxes]
    if any(a <= 0 for a in areas):
        return False
    if min_area_thr > 0 and min(areas) < min_area_thr:
        return False

    a_min, a_max = min(areas), max(areas)
    if a_max / a_min > area_ratio_thr:
        return False

    mean_a = sum(areas) / len(areas)
    var_a = sum((a - mean_a) ** 2 for a in areas) / len(areas)
    std_a = math.sqrt(var_a)
    cv = std_a / mean_a if mean_a > 0 else float("inf")
    if cv > area_cv_thr:
        return False

    return True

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

    veg_info = sample.get('vegetation', {})
    bld_info = sample.get('building', {})

    veg_clusters = veg_info.get('clusters', [])
    bld_clusters = bld_info.get('clusters', [])

    # 只保留 fill_ratio > 0.5 的 vegetation 样本
    veg_candidates = []
    for idx, c in enumerate(veg_clusters):
        if c.get('fill_ratio', 0.0) > 0.5:
            veg_candidates.append((idx, c))

    # building：先保留所有，后面在组合时检查约束
    bld_candidates = [(idx, c) for idx, c in enumerate(bld_clusters)]

    # 如果压根没有 building，就跳过
    if len(bld_candidates) == 0:
        continue

    # 如果这张图的所有 building fill_ratio 都 <= 0.5，也不可能满足“至少有一个 > 0.5”，直接跳过
    if max([c.get('fill_ratio', 0.0) for _, c in bld_candidates]) <= 0.5:
        continue

    # 总候选不足 4 个，也没法凑出 4 个 region
    if len(bld_candidates) + len(veg_candidates) < 4:
        continue

    # 枚举「选 4 个 region」的所有组合：
    # building 至少 1 个；如果 building >= 2，要求最高和第二高之间差 >= 0.2
    for b_count in range(1, min(4, len(bld_candidates)) + 1):
        v_count = 4 - b_count
        if v_count < 0:
            continue
        if v_count > len(veg_candidates):
            continue

        # 从 building/vegetation 各自里面组合选取
        for b_idx_tuple in itertools.combinations(range(len(bld_candidates)), b_count):
            # 当前组合的 building fill_ratio 列表
            b_fill_list = [bld_candidates[i][1]['fill_ratio'] for i in b_idx_tuple]

            # ① 至少有一个 building 的 fill_ratio > 0.5
            if max(b_fill_list) <= 0.5:
                continue

            # ② 如果有两个以上 building，最高和第二高差值必须 >= 0.2
            b_fill_sorted = sorted(b_fill_list, reverse=True)
            if len(b_fill_sorted) >= 2:
                if b_fill_sorted[0] - b_fill_sorted[1] < 0.5:
                    continue

            for v_idx_tuple in itertools.combinations(range(len(veg_candidates)), v_count):
                # 组装 4 个 region 的原始列表（暂不打乱顺序）
                selected_regions = []

                # 先加入 building
                for i in b_idx_tuple:
                    _, c = bld_candidates[i]
                    selected_regions.append({
                        "land_cover": "buildings",
                        "bbox": c["bbox"],
                        "fill_ratio": c["fill_ratio"]
                    })

                # 再加入 vegetation
                for i in v_idx_tuple:
                    _, c = veg_candidates[i]
                    selected_regions.append({
                        "land_cover": "vegetation",
                        "bbox": c["bbox"],
                        "fill_ratio": c["fill_ratio"]
                    })

                # 理论上这里一定是 4 个
                if len(selected_regions) != 4:
                    continue

                # 新增条件 1：四个 HBB Box 不能存在包含关系（包含“相同框”也视作包含）
                boxes_4 = [reg["bbox"] for reg in selected_regions]
                if has_any_containment(boxes_4, strict=False):
                    continue

                # 新增条件 2：四个 HBB Box 面积差异不能太大（建议双指标：ratio + CV）
                # 参数可根据你生成样本的通过率做微调
                if not area_stats_ok(
                        boxes_4,
                        area_ratio_thr=4.0,  # 最大面积/最小面积不超过 4 倍
                        area_cv_thr=0.7,  # 离散系数不超过 0.7
                        min_area_thr=0  # 可先不启用；需要时再设，例如 400
                ):
                    continue

                # 随机打乱顺序，对应 Region1~Region4
                random.shuffle(selected_regions)

                # 找出「正确答案」：fill_ratio 最高的 building 样本
                best_idx = None
                best_fill = -1.0
                for i, reg in enumerate(selected_regions):
                    if reg["land_cover"] != "buildings":
                        continue
                    if reg["fill_ratio"] > best_fill:
                        best_fill = reg["fill_ratio"]
                        best_idx = i

                # 理论上 best_idx 一定存在，因为至少 1 个 building
                if best_idx is None:
                    continue

                # 生成 QA 样本
                data_dict = {}
                data_dict["image_list"] = image_list
                data_dict["time_stamps"] = time_stamps

                # Region1~4 的 bbox 与元信息
                for i, reg in enumerate(selected_regions):
                    k = i + 1
                    data_dict[f"HBB_Box_{k}"] = ', '.join([str(reg["bbox"][0]), str(reg["bbox"][1]), str(reg["bbox"][2]), str(reg["bbox"][3])])
                    data_dict[f"Region{k}_type"] = reg["land_cover"]
                    data_dict[f"Region{k}_fill_ratio"] = reg["fill_ratio"]

                # 随机选一个 prompt 模板
                tpl = random.choice(prompt_template)
                question = tpl.format(
                    HBB_Box_1=data_dict["HBB_Box_1"],
                    HBB_Box_2=data_dict["HBB_Box_2"],
                    HBB_Box_3=data_dict["HBB_Box_3"],
                    HBB_Box_4=data_dict["HBB_Box_4"],
                    time_0=time_0,
                    time_1=time_1
                )
                data_dict["prompts"] = question
                tmp = [[int(point.strip()) for point in data_dict["HBB_Box_1"].split(',')], [int(point.strip()) for point in data_dict["HBB_Box_2"].split(',')], [int(point.strip()) for point in data_dict["HBB_Box_3"].split(',')], [int(point.strip()) for point in data_dict["HBB_Box_4"].split(',')]]
                data_dict['HBB_Box'] = [[denorm_from_999(point, 1023) for point in tmp[0]], [denorm_from_999(point, 1023) for point in tmp[1]], [denorm_from_999(point, 1023) for point in tmp[2]], [denorm_from_999(point, 1023) for point in tmp[3]]]

                # 选项：Region1~Region4
                options_list = [f"Region{i}" for i in range(1, 5)]
                data_dict["options_list"] = options_list

                options_str = ', '.join(
                    [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options_list)]
                ) + '.'
                data_dict["options_str"] = options_str

                # 正确答案：building 中 fill_ratio 最高的那一个 Region
                gt_region_name = f"Region{best_idx + 1}"
                data_dict["ground_truth"] = [gt_region_name]

                gt_letter = chr(65 + best_idx)  # A/B/C/D
                data_dict["ground_truth_option"] = gt_letter + '.'

                # 附加一个方便 debug 的字段：哪个是 building 中最高的
                data_dict["answer_explain"] = {
                    "answer_region": gt_region_name,
                    "answer_fill_ratio": best_fill
                }
                # 任务元信息
                data_dict['task'] = 'Spatio-Temporal Reasoning'
                data_dict['cls_description'] = 'Change Region Comparison'
                data_dict['task_type'] = 'Single Choice'  # 单选 -> 多选

                data_list.append(data_dict)

# 写出最终的 QA json
with open(output_name, "w") as f:
    json.dump(data_list, f, indent=2)

print(f"共生成 {len(data_list)} 条 QA 样本，已保存到 {output_name}")
