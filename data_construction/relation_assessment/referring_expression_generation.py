from openai import OpenAI
import cv2
import json
import os
import base64
from tqdm import tqdm

# client = OpenAI(
# )

client = OpenAI(
    api_key=os.environ.get("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

SYSTEM_MESSAGE = '''You are an AI visual assistant tasked with analyzing remote sensing images. For each scene, you receive two images: the first is the original remote sensing image, and the second is the same image with added HBB boxes that localizes a specific land-cover object. In addition, you are provided with metadata about the target object in the following format: [{"id": object_id, "Box": [xmin, ymin, xmax, ymax], "class": land_cover_class}, ..., {"id": object_id, "Box": [xmin, ymin, xmax, ymax], "class": land_cover_class}]. Here, **xmin, ymin, xmax, and ymax** are values normalized to the range 0–999, using the top-left corner of the image as the origin.
Your job is to create 1~5 referring sentences for the each grounded object land cover. Each referring sentence should unambiguously refer to one object land cover region. Finally, you need to return in the JSON format: [{"id": object_id, "referring_expression": [sentence_1, sentence_2, sentence_3, ...]}, ..., {"id": object_id, "referring_expression": [sentence_1, sentence_2, sentence_3, ...]}].
Here are further important instructions for referring sentences:
1. Use distinctive features to describe objects. Try to use diverse object attributes such as color, shape, position, size, relative position, land cover class, and relative size. Most object attributes are not directly provided, you may need to identify them from the input image. Do not explain why it is distinctive or distinguishable.
2. Avoid ordinal descriptors and references (first-mentioned, aforementioned, or previously mentioned) to prior mentions. Instead, use distinct features to refer back to previously identified objects.
3. For referring sentences, use natural language to describe objects based on their bounding box data, without directly mentioning the coordinates.
4. Do not use terms like east, west, south, and north to express the direction or orientation of an object.
5. Carefully verify each piece of information before finalizing the referring sentences, make sure each referring sentence alone can distinguish one object without any ambiguity.

For example:
INPUT:
<image 1><image 2>
[{"id": object_id, "Box": [xmin, ymin, xmax, ymax], "class": land_cover_class}, ..., {"id": object_id, "Box": [xmin, ymin, xmax, ymax], "class": land_cover_class}]
OUTPUT:
[{"id": object_id, "referring_expression": [sentence_1, sentence_2, sentence_3, ...]}, ..., {"id": object_id, "referring_expression": [sentence_1, sentence_2, sentence_3, ...]}] 
'''

metadata_json = './object_mask_hbb_boxes_metadata.json'
search_path = '/path/to/DynamicVL/test/metadata.json'
metadata = json.load(open(metadata_json, 'r'))
search_dict = json.load(open(search_path, 'r'))

data_list = []

def denorm_from_999(v, max_v):
    """
    将 0~999 的归一化坐标反归一化为 0~max_v 的像素坐标
    max_v = W-1 或 H-1
    """
    return int(round(v / 999.0 * max_v))

cls_color = (0, 0, 255)     # 红（这里只画框颜色统一即可，如果你想按类别变色可以再扩）

def draw_boxes_on_image(img, boxes):
    """
    img: numpy array, HxWxC
    boxes: list of [cls_id, xmin_n, ymin_n, xmax_n, ymax_n]，坐标是 0~999
    """
    H, W = img.shape[:2]

    for box in boxes:
        cls_id, xmin_n, ymin_n, xmax_n, ymax_n = box

        # 反归一化
        xmin = denorm_from_999(xmin_n, W - 1)
        xmax = denorm_from_999(xmax_n, W - 1)
        ymin = denorm_from_999(ymin_n, H - 1)
        ymax = denorm_from_999(ymax_n, H - 1)

        # 防止越界
        xmin = max(0, min(W - 1, xmin))
        xmax = max(0, min(W - 1, xmax))
        ymin = max(0, min(H - 1, ymin))
        ymax = max(0, min(H - 1, ymax))

        if xmax <= xmin or ymax <= ymin:
            continue

        color = cls_color
        # 画框
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, thickness=2)

    return img

def find_image_paths_from_mask(mask_name, time_0, time_1):
    """
    根据 mask_name 定位到原始 images 目录，并返回包含 time_0 和 time_1 的 tif 路径
    mask_name:
      /.../test/cd_sem_masks/Fargo/.../XXX_2005_2012.png

    返回:
      img0_path, img1_path (可能为 None 如果没找到)
    """
    # 从 cd_sem_masks 替换到 images
    if "/cd_sem_masks/" not in mask_name:
        return None, None

    img_dir = mask_name.replace("/cd_sem_masks/", "/images/")
    img_dir = os.path.dirname(img_dir)  # 去掉文件名，只保留目录

    img0_path, img1_path = None, None
    if not os.path.isdir(img_dir):
        return None, None

    for fname in os.listdir(img_dir):
        fpath = os.path.join(img_dir, fname)
        if not fname.lower().endswith((".tif", ".tiff")):
            continue
        if time_0 in fname:
            img0_path = fpath
        if time_1 in fname:
            img1_path = fpath

    return img0_path, img1_path

def encode_image_to_base64(img_bgr):
    """
    将 OpenCV BGR 图像编码为 PNG 并转为 base64 字符串
    """
    success, buffer = cv2.imencode('.png', img_bgr)
    if not success:
        raise RuntimeError("Failed to encode image to PNG.")
    return base64.b64encode(buffer.tobytes()).decode('utf-8')

output_name = './Referring_Expression_HBB_Box_Qwen.json'
jsonl_path = "./Referring_Expression_HBB_Box_Qwen.jsonl"

os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)

finished_masks = set()

if os.path.exists(jsonl_path):
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                finished_masks.add(obj["mask_name"])
            except:
                continue

for sample in tqdm(metadata, total=len(metadata), desc='Generate Referring Expression:'):
    mask_name = sample['mask_name']

    # 若该 mask 已成功写入 jsonl，则跳过
    if mask_name in finished_masks:
        continue

    time_0, time_1 = sample['time_0'], sample['time_1']

    # 找到 time_0 对应的原始图像（image0）
    img0_path, img1_path = find_image_paths_from_mask(mask_name, time_0, time_1)
    if img0_path is None:
        # 没有找到对应影像，跳过
        continue

    img0 = cv2.imread(img0_path, cv2.IMREAD_COLOR)
    if img0 is None:
        continue

    # 收集当前样本的所有 box，并构造给 GPT 的 metadata 列表
    # objects_metadata: [{"id": 0, "Box": [...], "class": "vegetation"}, ...]
    objects_metadata = []
    all_boxes = []
    obj_id = 0
    for cls_name, box_lists in sample['mask'].items():
        for box in box_lists:
            # box: [cls_id, xmin_n, ymin_n, xmax_n, ymax_n]
            _, xmin_n, ymin_n, xmax_n, ymax_n = box
            objects_metadata.append({
                "id": obj_id,
                "Box": [xmin_n, ymin_n, xmax_n, ymax_n],
                "class": cls_name
            })
            all_boxes.append(box)
            obj_id += 1

    if len(objects_metadata) == 0:
        continue  # 该样本没有任何 box，跳过

    # 画框图像（image0_with_box）
    img0_with_box = img0.copy()
    img0_with_box = draw_boxes_on_image(img0_with_box, all_boxes)

    # 编码两张图为 base64
    img0_b64 = encode_image_to_base64(img0)
    img0_box_b64 = encode_image_to_base64(img0_with_box)

    # 准备发给 GPT-4o 的消息内容
    # 两张图 + 一段纯文本的 JSON metadata
    user_content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img0_b64}"
            }
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img0_box_b64}"
            }
        },
        {
            "type": "text",
            "text": json.dumps(objects_metadata)
        }
    ]

    try:
        response = client.chat.completions.create(
            model="qwen3-vl-plus",
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_content}
            ],
            temperature=0.7
        )

        reply = response.choices[0].message.content
        text = reply.strip()

        # 去掉可能存在的 ```json ``` 包裹
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline + 1:]
            if text.endswith("```"):
                text = text[:-3].strip()

        # 截取 JSON 主体 [ .... ]
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            text = text[start:end + 1]

        try:
            referring_result = json.loads(text)
        except json.JSONDecodeError:
            print(f"JSON parse error for sample {mask_name}, raw reply head: {reply[:200]}...")
            continue

        # # 保存结果：可以按你需要的结构组织
        # data_list.append({
        #     "mask_name": mask_name,
        #     "time_0": time_0,
        #     "time_1": time_1,
        #     "image0_path": img0_path,
        #     "objects_metadata": objects_metadata,
        #     "referring_expression": referring_result
        # })

    except Exception as e:
        print(f"Error processing {mask_name}: {e}")
        continue

    sample_output = {
        "mask_name": mask_name,
        "time_0": time_0,
        "time_1": time_1,
        "image0_path": img0_path,
        "objects_metadata": objects_metadata,
        "referring_expression": referring_result
    }

    # 写入 JSONL
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(sample_output, ensure_ascii=False) + "\n")

    data_list.append(sample_output)

# 最终写出到文件
os.makedirs(os.path.dirname(output_name), exist_ok=True)
all_data = []
with open(jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            obj = json.loads(line)
            all_data.append(obj)
        except:
            continue

with open(output_name, "w", encoding="utf-8") as f:
    json.dump(all_data, f, ensure_ascii=False, indent=2)

print(f"共生成 {len(all_data)} 条场景的 referring expressions，已保存到 {output_name}")