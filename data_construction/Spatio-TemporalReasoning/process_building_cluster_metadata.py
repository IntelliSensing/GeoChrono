import json
import os

output_name = './metadata_building_cluster_hbb_box.json'
metadata = json.load(open('./metadata_building_cluster_hbb_box_metadata.json', 'r'))
data_list = []

box_number = []
has_box = 0
for sample in metadata:
    if len(sample['HBB_Box']) > 0:
        has_box += 1
        box_number.append(len(sample['HBB_Box']))

print(f'Has Box sample number: {has_box}')
print(f"Average Box Number: {sum(box_number)/len(box_number)}")

box_number = []
count = 0
for sample in metadata:
    if len(sample['HBB_Box']) > 1:
        count += 1
        box_number.append(len(sample['HBB_Box']))
        data_list.append(sample)

print('================================================')
print(f'Has Box Sample Number: {count}')
print(f"Average Box Number Now: {sum(box_number)/len(box_number)}")
os.makedirs(os.path.dirname(output_name), exist_ok=True)
with open(output_name, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)