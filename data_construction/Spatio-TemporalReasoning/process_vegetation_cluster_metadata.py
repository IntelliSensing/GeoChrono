import json
import os

output_name = './metadata_region_comparison_hbb_box.json'
building_metadata = json.load(open('./metadata_building_cluster_hbb_box.json', 'r'))
vegetation_metadata = json.load(open('./metadata_vegetation_cluster_hbb_box_metadata.json', 'r'))

data_list = []

# 先把 building 的数据用 mask_name 建一个索引，方便匹配
building_dict = {s['mask_name']: s for s in building_metadata}

for sample in vegetation_metadata:
    if len(sample['HBB_Box']) <= 2:
        continue

    mask_name = sample['mask_name']

    # 如果这个 mask_name 在 building 数据里不存在，就跳过
    if mask_name not in building_dict:
        continue

    building_sample = building_dict[mask_name]

    merged_rec = {
        "mask_name": mask_name,
        # time_0 / time_1 一般是一样的，这里优先用 vegetation 的，没有就用 building 的
        "time_0": sample.get("time_0", building_sample.get("time_0", "")),
        "time_1": sample.get("time_1", building_sample.get("time_1", "")),
        "vegetation": {
            "HBB_Box": sample.get("HBB_Box", []),
            "clusters": sample.get("clusters", [])
        },
        "building": {
            "HBB_Box": building_sample.get("HBB_Box", []),
            "clusters": building_sample.get("clusters", [])
        }
    }

    data_list.append(merged_rec)

# 写出合并后的 json
with open(output_name, "w") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)

print(f"合并完成，共得到 {len(data_list)} 个样本，已保存到 {output_name}")
