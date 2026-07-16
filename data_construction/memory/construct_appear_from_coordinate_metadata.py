import os
import json
import random
from tqdm import tqdm
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import xy

prompt_template = {
    "geo_point": ['The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.\nDuring which timeframe did the current continuous presence of {land_cover} in {time_0} grounded by the coordinate {coo_3} begin?',
                'The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.\nNow answer:\nIn which time window did the current continuous presence of the {land_cover} in {time_0} at coordinate {coo_3} begin?',
                'Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.\nWithin the temporal observations, at what interval did the coordinate {coo_3}-grounded {land_cover} in {time_0} begin its current continuous presence?',
                'The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner. Now respond: Identify the interval during which the coordinate {coo_3}-grounded {land_cover} in {time_0} began its current continuous presence.']
}

land_cover_list = ['vegetation', 'non-vegetated surface', 'water', 'buildings', 'playground']
land_cover_index = {'vegetation': 1, 'non-vegetated surface': 2, 'water': 3, 'buildings': 4, 'playground': 5}

data_path_root = '/path/to/DynamicVL/test/cd_sem_masks'
search_path = '/path/to/DynamicVL/test/metadata.json'
images_root = '/path/to/DynamicVL/test'
output_name = './Object_Appear_Memory_Coordinate.json'

metadata = json.load(open('./metadata_object_target_appear_timestamp_coordinate.json', 'r'))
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

def get_coo1_coo2(image_0, time_0=None):
    """
    给定一张 GeoTIFF 图像路径 image_0，
    利用其地理变换信息，获取左上角和右下角像素的地理坐标和 CRS。

    返回:
        coo_1, coo_2, crs_str
        coo_1: (x_ul, y_ul)  左上角
        coo_2: (x_lr, y_lr)  右下角
        crs_str: 坐标参考系字符串，例如 'EPSG:32614'
    """
    if image_0 is None or (not os.path.exists(image_0)):
        raise FileNotFoundError(f"image_0 不存在: {image_0}")

    with rasterio.open(image_0) as src:
        h = src.height
        w = src.width
        transform = src.transform
        crs = src.crs

        # 左上角像素 (row=0, col=0) 的左上角坐标
        x_ul, y_ul = xy(transform, 0, 0, offset="ul")
        # 右下角像素 (row=h-1, col=w-1) 的右下角坐标
        x_lr, y_lr = xy(transform, h - 1, w - 1, offset="lr")

        crs_str = crs.to_string() if crs is not None else "Unknown"

    coo_1 = (float(x_ul), float(y_ul))
    coo_2 = (float(x_lr), float(y_lr))
    return coo_1, coo_2, crs_str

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

def get_image_from_time(time_foot):
    """
    给出年份（例如 '2012' 或 2012），在当前 sample 对应的 image_list 中
    找到包含该年份的 tif 路径。

    依赖于外部的:
        - image_list: 当前样本所有 tif 路径
        - time_stamps: 与 image_list 对应的时间字符串列表

    返回:
        image_path (str) 或 None
    """
    global image_list, time_stamps, images_root  # 读取外层变量

    if not image_list or not time_stamps:
        return None

    year_str = str(time_foot)

    # 1) 优先：time_stamps 里前4位等于 year_str 的
    target_idx = None
    for i, ts in enumerate(time_stamps):
        if ts[:4] == year_str:
            target_idx = i
            break

    # 2) 如果没找到，就找“年份最近”的那一张兜底
    if target_idx is None:
        try:
            y_target = int(year_str)
            years = []
            for ts in time_stamps:
                try:
                    years.append(int(ts[:4]))
                except ValueError:
                    years.append(None)
            diffs = [
                abs(y - y_target) if y is not None else 10**9
                for y in years
            ]
            target_idx = int(np.argmin(diffs))
        except Exception:
            # 实在算不了，就用第一张
            target_idx = 0

    if 0 <= target_idx < len(image_list):
        return os.path.join(images_root, image_list[target_idx])
    else:
        return None

for sample in tqdm(metadata, total=len(metadata)):
    sample_data_list = []
    mask_name = sample['mask_name']
    image_id = '_'.join([mask_name.split('/')[-3], mask_name.split('/')[-2]])
    image_list, time_stamps = search_image_lists(image_id, search_dict)
    time_0, time_1 = sample['time_0'], sample['time_1']
    image_0 = get_image_from_time(time_0)
    appear_time_stamp = sample.get('appear_time_stamp', {})

    for orin_type, point_lists in sample['target_land_cover'].items():
        if len(point_lists) < 1:
            continue
        else:
            time_stamp_list = appear_time_stamp.get(orin_type, [])
            for idx, point in enumerate(point_lists):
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
                coordinate_0, coordinate_1, sample_crs = get_coo1_coo2(image_0, time_0)
                coor_0 = process_coordinate_string(coordinate_0)
                coor_1 = process_coordinate_string(coordinate_1)
                coor_2 = process_coordinate_string([point['x'], point['y']])
                prompts = random.choice(prompt_template['geo_point']).format(crs_system=sample_crs, land_cover='building' if orin_type == 'buildings' else orin_type, time_0=time_1, coo_1=coor_0, coo_2=coor_1, coo_3=coor_2)
                data_dict['prompts'] = prompts
                data_dict['point'] = [point['row'], point['col']]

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
                data_dict['cls_description'] = 'Object-level Appear Memory with Geo Coordinates'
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