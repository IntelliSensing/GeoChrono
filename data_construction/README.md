# Benchmark Construction README

## 1. Overview

This README documents the construction logic behind the released ChronoBench task JSONs, and how they map to the scripts in the following directories:

- `perception/`
- `relation_assessment/`
- `memory/`
- `Spatio-TemporalReasoning/`

This document is organized according to the actual implementation of the current scripts, not just their comments. If a comment and the code disagree, the code's actual behavior is authoritative.

### Naming

The scripts, directories, and task JSONs carry the working names they were built under, which do not
always match the names used in the paper — the `relation_assessment/` directory implements **L1
Temporal Recognition**, and `Change_Speed_Substantial.json` is **CCME** (Class-Level Change Magnitude
Estimation). Every section heading and mapping table below is therefore annotated with the level,
abbreviation, and full sub-task name of the paper; see the
[Task Reference](https://github.com/IntelliSensing/GeoChrono#task-reference) in the repository README
for the complete table. **Nothing has been renamed** — the released files are exactly as originally
published.

| Directory | Level | Competency |
|:---|:---:|:---|
| `perception/` | **L0** | Land Cover Perception |
| `relation_assessment/` | **L1** | Temporal Recognition |
| `memory/` | **L2** | Long-Term Memory |
| `Spatio-TemporalReasoning/` | **L3** | Spatio-Temporal Reasoning |

### Requirements

The construction pipeline needs a few extra dependencies on top of the repository root `requirements.txt`:

```bash
pip install -r requirements.txt   # in this directory
```

Notably, [`rasterio`](https://rasterio.readthedocs.io/) is used to project pixel locations to geographic coordinates against the NAIP GeoTIFFs, and `openai` provides the OpenAI-compatible client used to generate free-form natural-language answers (set the `DASHSCOPE_API_KEY` environment variable before running those scripts).

## 2. Change Semantic Mask Encoding

All tasks are built on top of change semantic masks.

- A pixel value `ab` means: source land cover `a` changed to target land cover `b`.
- For example, `12` means `vegetation -> non-vegetated surface`.

Class indices:

- `vegetation -> 1`
- `non-vegetated surface -> 2`
- `water -> 3`
- `buildings -> 4`
- `playground -> 5`

Uniform decoding:

```text
src_id = value // 10
dst_id = value % 10
```

Only pixel values satisfying all of the following are kept:

- the value is a valid two-digit change code
- `src_id != dst_id`
- both `src_id` and `dst_id` are in `{1,2,3,4,5}`

## 3. Shared Construction Framework

Most scripts share the same outer processing loop:

```text
for each tile directory under cd_sem_masks:
    collect all png masks in this tile
    parse (time_0, time_1) from filename
    find the longest-span mask in this tile
        -> treat it as total mask, e.g. 2005_2023
    treat the remaining masks as intermediate masks
        -> e.g. 2005_2012, 2012_2014, ...
    run task-specific sampling logic
    save metadata json
    convert metadata to final QA json
```

Common helper functions:

```text
extract_time_stamp(mask_path):
    parse the last two underscore-separated fields before .png

find_longest_span_mask(mask_paths):
    span = t1 - t0
    sort by:
        1. larger span first
        2. smaller t0 first
        3. larger t1 first
    return first as total mask
```

The Coordinate and HBB variants of a task usually share the same semantic logic and differ only in how the target is localized:

- HBB tasks: output a bounding box, first normalized to `[0,999]`, and finally de-normalized back to pixel coordinates.
- Coordinate tasks: pick a representative point inside the target, convert it to a geographic coordinate, and also keep the pixel point.

## 4. Task-to-Script Mapping

### 4.1 L0 — Land Cover Perception

| Task JSON | Paper sub-task | Metadata script | Final QA script |
|---|---|---|---|
| `Object_Classification_HBB_Box.json` | **OP** — Object Perception | `perception/object_classification.py` | `perception/construct_object_classification_hbb_box.py` |
| `Object_Classification_Coordinate.json` | **OP** — Object Perception | `perception/object_classification_coordinate.py` | `perception/construct_object_classification_coordinate.py` |

### 4.2 L1 — Temporal Recognition

| Task JSON | Paper sub-task | Metadata script | Final QA script |
|---|---|---|---|
| `Bi_Temporal_Class_Level_Change_Perception.json` | **BCC** — Bi-Temporal Class-Level Change Recognition | `relation_assessment/class_level_Bi_Temporal.py` | `relation_assessment/construct_from_metadata_bi_temporal.py` |
| `Bi_Temporal_Class_Level_Change_Perception_Single.json` | **BCAC** — Bi-Temporal Class-Level Area Change Recognition | `relation_assessment/class_level_Bi_Temporal_Single.py` | `relation_assessment/construct_from_metadata_bi_temporal_single.py` |
| `Long_Temporal_Class_Level_Change_Perception.json` | **LCC** — Long-Temporal Class-Level Change Recognition | `relation_assessment/class_level_Long_Temporal.py` | `relation_assessment/construct_from_metadata_long_temporal.py` |
| `Temporal_Object_Level_Change_Perception_HBB_Box.json` | **BOC** — Bi-Temporal Object-Level Change Recognition | `relation_assessment/Object_Level_Change_Perception.py` | `relation_assessment/construct_from_metadata_object_hbb_box.py` |
| `Temporal_Object_Level_Change_Perception_Geo_Coordinate.json` | **BOC** — Bi-Temporal Object-Level Change Recognition | `relation_assessment/Object_Level_Change_Perception_Coordinate.py` | `relation_assessment/construct_from_metadata_geo_point.py` |

### 4.3 L2 — Long-Term Memory

| Task JSON | Paper sub-task | Metadata script | Final QA script |
|---|---|---|---|
| `Object_Appear_Memory_HBB_Box.json` | **OAM** — Object Appear Memory | `memory/object_change_retrieval_appearance_hbb_box.py` | `memory/construct_appear_from_box_metadata.py` |
| `Object_Appear_Memory_Coordinate.json` | **OAM** — Object Appear Memory | `memory/object_change_retrieval_appearance_point.py` | `memory/construct_appear_from_coordinate_metadata.py` |
| `Object_Change_Memory_HBB_Box.json` | **OCM** — Object Change Memory | `memory/object_change_retrieval_change_hbb_box.py` | `memory/construct_change_from_box_metadata.py` |
| `Object_Change_Memory_Coordinate.json` | **OCM** — Object Change Memory | `memory/object_change_retrieval_change_point.py` | `memory/construct_change_from_coordinate_metadata.py` |
| `Object_History_Memory_HBB_Box.json` | **OHM** — Object History Memory | `memory/object_history_hbb_box.py` | `memory/construct_history_from_box_metadata.py` |
| `Object_History_Memory_Coordinate.json` | **OHM** — Object History Memory | `memory/object_history_coordinate.py` | `memory/construct_history_from_coordinate_metadata.py` |

### 4.4 L3 — Spatio-Temporal Reasoning

| Task JSON | Paper sub-task | Metadata script | Final QA script |
|---|---|---|---|
| `Change_Speed_Substantial.json` | **CCME** — Class-Level Change Magnitude Estimation | `Spatio-TemporalReasoning/speed_sustantial.py` | `Spatio-TemporalReasoning/construct_speed_substantial_from_metadata.py` |
| `Region_Comparison_HBB_Box.json` | **RDC** — Region Development Comparison | `filter_building_cluster.py` + `process_building_cluster_metadata.py` + `filter_vegetation_cluster.py` + `process_vegetation_cluster_metadata.py` | `construct_comparison_from_metadata.py` |
| `Object_Development_Comparison_HBB_Box.json` | **OCO** — Object Construction Ordering | `object_development_comparison_time.py` | `construct_object_development_comparison_time_from_metadata.py` |
| `Object_Development_Comparison_Coordinate.json` | **OCO** — Object Construction Ordering | `object_development_comparison_time_coordinate.py` | `construct_object_development_comparison_time_coordinate_from_metadata.py` |
| `Cross_View_Object_Development_Comparison_HBB_Box.json` | **CSOCO** — Cross-Sequence Object Construction Ordering | reuses `object_development_comparison_time_metadata.json` | `construct_cross_view_object_development_comparison_from_metadata.py` |
| `Cross_View_Object_Development_Comparison_Coordinate.json` | **CSOCO** — Cross-Sequence Object Construction Ordering | reuses `object_development_comparison_time_coordinate_metadata.json` | `construct_cross_view_object_development_comparison_coordinate_from_metadata.py` |

## 5. L0 — Land Cover Perception

*Scripts in `perception/`.*

### 5.1 `Object_Classification_HBB_Box` — OP · Object Perception (HBB Box)

Goal: given a bounding box, identify the land-cover type of that region at time `time_1`.

#### Metadata construction pseudocode

```text
for each tile:
    ignore total mask
    for each intermediate mask:
        for each destination class dst_id:
            binary = pixels where (mask % 10 == dst_id) and mask > 0
            connected components on binary
            for each component:
                area threshold:
                    vegetation / non-vegetated surface >= 10000
                    water / buildings / playground >= 2000
                bbox fill ratio >= 0.85
                save [dst_id, xmin_999, ymin_999, xmax_999, ymax_999]
        group components by destination class name
```

#### Final QA construction pseudocode

```text
for each metadata object:
    recover image_list and time_stamps from metadata.json
    prompt asks the land-cover class at time_1
    options = all 5 land-cover classes, shuffled
    ground truth = destination class of the object
    output HBB_Box in pixel coordinates
```

### 5.2 `Object_Classification_Coordinate` — OP · Object Perception (Geo Coordinate)

Goal: given a geographic coordinate, identify the land-cover type of the corresponding region at time `time_1`.

#### Metadata construction pseudocode

```text
repeat the HBB extraction logic
for each kept component:
    run distanceTransform inside the component
    choose the most interior pixel
    load the image at time_1
    convert the interior pixel to geo coordinate
    save:
        [dst_id, xmin_999, ymin_999, xmax_999, ymax_999, x_geo, y_geo, row, col]
    also save image CRS and image geo bounds
```

#### Final QA construction pseudocode

```text
for each metadata point:
    recover image_list and time_stamps
    prompt includes CRS + image bounds + geo coordinate
    options = all 5 land-cover classes, shuffled
    ground truth = destination class of the point region
    output point = [row, col]
```

## 6. L1 — Temporal Recognition

*Scripts in `relation_assessment/`.*

### 6.1 `Bi_Temporal_Class_Level_Change_Perception` — BCC · Bi-Temporal Class-Level Change Recognition (Image)

Goal: given a land-cover class, ask which transition types it underwent between two time points.

#### Metadata construction pseudocode

```text
for each intermediate mask:
    count pixels of every exact change code src->dst

    for each code:
        threshold =
            10000 if both ends are in {vegetation, non-vegetated surface}
            1000 if either end is in {water, buildings, playground}

        if count < threshold:
            mark both involved labels as invalid
        else:
            temporarily keep edge src -> dst

    delete every kept edge whose src or dst is in invalid_labels
    output land_cover_change[src_name] = sorted list of dst_names
```

#### Final QA construction pseudocode

```text
for each source class in metadata:
    prompt asks what changes this class underwent between time_0 and time_1
    options = all "source to target" transitions except self-transition
    ground truth = all valid destination classes of this source
```

### 6.2 `Bi_Temporal_Class_Level_Change_Perception_Single` — BCAC · Bi-Temporal Class-Level Area Change Recognition (Image)

Goal: given a land-cover class, ask whether its area expanded or reduced between two time points.

#### Metadata construction pseudocode

```text
for each intermediate mask:
    src_idx = mask // 10
    dst_idx = mask % 10

    for each class c:
        orig_count = number of pixels with src_idx == c
        target_count = number of pixels with dst_idx == c
        delta = target_count - orig_count

        threshold =
            30000 for vegetation / non-vegetated surface
            20000 for buildings
            1000 for water / playground

        if abs(delta) <= threshold:
            skip this class
        else if delta > 0:
            land_cover_change[c] = expand
        else:
            land_cover_change[c] = reduce
```

#### Final QA construction pseudocode

```text
for each kept class:
    prompt asks whether the area expanded or reduced
    options = [Expanded, Reduced]
    ground truth = Expanded if delta > 0 else Reduced
```

### 6.3 `Long_Temporal_Class_Level_Change_Perception` — LCC · Long-Temporal Class-Level Change Recognition (Image)

Goal: given a land-cover class, ask which transitions it underwent over the entire long-term period.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    aggregate exact change-code counts over all intermediate masks

    for each aggregated pair src->dst:
        threshold =
            20000 if both ends are in {vegetation, non-vegetated surface}
            2000 if either end is in {water, buildings, playground}

        if total_pixels <= threshold:
            mark src as invalid_src
        else:
            keep edge src -> dst

    delete every invalid source class entirely
    save one record keyed by total time range
```

#### Final QA construction pseudocode

```text
for each source class in long-term metadata:
    prompt asks what changes this class underwent from total time_0 to total time_1
    options = all "source to target" transitions except self-transition
    ground truth = all valid destination classes of this source
```

### 6.4 `Temporal_Object_Level_Change_Perception_HBB_Box` — BOC · Bi-Temporal Object-Level Change Recognition (HBB Box)

Goal: given a bounding box, ask which changes occurred within the original object region inside the box.

#### Metadata construction pseudocode

```text
for each intermediate mask:
    for each source class src_id:
        binary = valid change pixels whose source is src_id
        connected components on binary

        for each component:
            require all valid pixels inside its bbox to share the same source class
            require fill_ratio >= 0.8
            if src_id in {vegetation, non-vegetated surface}:
                require bbox area >= 5000
            keep bbox

    for each kept bbox:
        read valid pixels inside bbox with source == bbox.source_class
        collect all distinct destination classes
        store bbox + destination-class list
```

#### Final QA construction pseudocode

```text
for each bbox region:
    prompt asks what transitions occurred inside this region
    options = all "source to target" transitions except self-transition
    ground truth = all destination classes present in this bbox
```

### 6.5 `Temporal_Object_Level_Change_Perception_Geo_Coordinate` — BOC · Bi-Temporal Object-Level Change Recognition (Geo Coordinate)

Goal: same as above, except the target is specified by a coordinate.

#### Metadata construction pseudocode

```text
for each intermediate mask:
    for each source class src_id:
        connected components on valid pixels whose source is src_id

        for each component:
            area threshold:
                21000 for vegetation / non-vegetated surface
                2000 for water
                1500 for buildings / playground
            collect all distinct destination classes
            choose the most interior pixel by distanceTransform
            require edge distance >= 80 pixels
            project pixel to geo coordinate using the time_0 tif
            store point + destination-class list
```

#### Final QA construction pseudocode

```text
for each point region:
    prompt includes CRS + image bounds + geo coordinate
    options = all "source to target" transitions except self-transition
    ground truth = all destination classes present around this point region
```

## 7. L2 — Long-Term Memory

*Scripts in `memory/`.*

### 7.1 `Object_Appear_Memory_HBB_Box` — OAM · Object Appear Memory (HBB Box)

Goal: given a target box at the current time, ask in which time interval its current continuous presence began.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted from late to early

    in total_mask:
        for each exact change code src->dst:
            connected components over pixels equal to this code
            keep components with destination-class threshold:
                vegetation / non-vegetated surface >= 10000
                water / buildings / playground >= 1000

            for each kept component:
                target_class = dst
                search others backward:
                    if coverage of pixels whose dst == target_class >= 0.95:
                        record this interval as appear_time_stamp
                        break
                if no interval matched:
                    drop this component
                else:
                    save HBB box
```

#### Final QA construction pseudocode

```text
for each kept object:
    prompt asks when the current continuous presence began
    options = all adjacent time intervals in this tile sequence
    ground truth = appear_time_stamp
    output HBB_Box
```

### 7.2 `Object_Appear_Memory_Coordinate` — OAM · Object Appear Memory (Geo Coordinate)

Goal: same as above, except the target is specified by a coordinate.

#### Metadata construction pseudocode

```text
repeat the HBB appearance logic
for each kept component:
    choose the most interior pixel by distanceTransform
    project it to geo coordinate
    save point + row/col + appear_time_stamp
```

#### Final QA construction pseudocode

```text
for each kept point:
    prompt includes CRS + image bounds + geo coordinate
    options = all adjacent time intervals
    ground truth = appear_time_stamp
    output point = [row, col]
```

### 7.3 `Object_Change_Memory_HBB_Box` — OCM · Object Change Memory (HBB Box)

Goal: given the box of an original object at the current time, ask when it changed into a different land cover.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted by time ascending
    require len(others) > 2

    only process others[i] with i >= 2

    for each current interval mask cur_mask:
        for each exact change code src->dst:
            connected components over this code
            area threshold uses source class:
                vegetation / non-vegetated surface >= 10000
                water / buildings / playground >= 1000

            for each kept component:
                scan previous interval masks backward on the same pixels
                count how many previous masks are completely background
                require blank_count >= 2

                if all earlier masks are background:
                    case = no_prior_change
                    origin_interval = earliest interval
                else:
                    case = before_prior_change
                    stable_interval = latest blank interval before earlier non-background activity

                save source HBB box + current interval + case
```

#### Final QA construction pseudocode

```text
for each metadata record:
    prompt asks when this original object changes to another class
    options = all adjacent time intervals in the sequence
    ground truth = [cur_time_0, cur_time_1]
    prompt wording uses:
        stable_interval[0] if case == before_prior_change
        origin_interval[0] if case == no_prior_change
```

### 7.4 `Object_Change_Memory_Coordinate` — OCM · Object Change Memory (Geo Coordinate)

Goal: same as above, except the target is specified by a coordinate.

#### Metadata construction pseudocode

```text
repeat the HBB change-memory logic
for each kept component:
    compute source HBB box
    choose an interior representative pixel
    project it to geo coordinate with the current interval's tif
    save point + source box + current interval + case
```

#### Final QA construction pseudocode

```text
for each metadata point:
    prompt includes CRS + image bounds + geo coordinate
    options = all adjacent time intervals
    ground truth = [cur_time_0, cur_time_1]
    output point = [center_row, center_col]
```

### 7.5 `Object_History_Memory_HBB_Box` — OHM · Object History Memory (HBB Box)

Goal: given a target box, output the ordered land-cover history of that region from the beginning of the sequence to the current time.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted by time ascending

    on total_mask:
        for each exact change code src_total->dst_total:
            connected components over this exact code
            keep components whose destination area passes threshold:
                vegetation / non-vegetated surface >= 10000
                water / buildings / playground >= 1000
            require bbox rectangularity >= 0.8

            for each kept component:
                history = []
                invalid_chain = False

                for each intermediate mask in chronological order:
                    read values on the same pixels as the final component
                    keep only valid change-code pixels
                    count each code in this region
                    choose dominant code
                    if other_area > 0.1 * dominant_area:
                        invalid_chain = True
                        break
                    append dominant src->dst of this interval to history

                if invalid_chain or len(history) < 2:
                    drop sample
                else:
                    save final HBB box + history list
```

#### Final QA construction pseudocode

```text
for each metadata record:
    build ordered class sequence:
        [history[0].src_name,
         history[0].dst_name,
         history[1].dst_name,
         ...,
         final_total_dst_name]
    remove consecutive duplicates
    options = 5 land-cover classes in random order
    ground truth = ordered class sequence
    ground_truth_option = ordered letters following that sequence
```

### 7.6 `Object_History_Memory_Coordinate` — OHM · Object History Memory (Geo Coordinate)

Goal: same as above, except the target is specified by a coordinate.

#### Metadata construction pseudocode

```text
repeat the HBB history logic
for each kept final component:
    choose interior point by distanceTransform
    project to geo coordinate
    save point + history list
```

#### Final QA construction pseudocode

```text
for each metadata point:
    prompt includes CRS + image bounds + geo coordinate
    options = 5 land-cover classes in random order
    ground truth = ordered class sequence
    output point = [center_row, center_col]
```

## 8. L3 — Spatio-Temporal Reasoning

*Scripts in `Spatio-TemporalReasoning/`.*

### 8.1 `Change_Speed_Substantial` — CCME · Class-Level Change Magnitude Estimation (Image)

Goal: ask in which time interval a given land-cover class changed most dramatically.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks

    for each intermediate mask:
        count, for each source class, how many valid change pixels originate from it

    for each class:
        if class is vegetation / non-vegetated surface:
            keep intervals where src-pixel-count > 10000
            require at least 3 such intervals
        else:
            keep intervals where src-pixel-count > 3000
            require at least 2 such intervals

        choose the kept interval with the largest src-pixel-count
        save [t0, t1] for this class
```

#### Final QA construction pseudocode

```text
for each class with a valid best interval:
    prompt asks when this class experienced the most substantial changes
    options = all adjacent time intervals in the tile sequence
    ground truth = the selected interval
```

Note: this task measures the amount of change *flowing out of* the source class, not which target class the change ends up in.

### 8.2 `Region_Comparison_HBB_Box` — RDC · Region Development Comparison (HBB Box)

Goal: given 4 regions, ask which one is the most "developed".

This task is generated in 3 stages.

#### Stage A: extract building/playground-side clusters

```text
run filter_building_cluster.py:
    for each tile total mask:
        keep pixels whose destination class is in {buildings, playground}
        morphological close
        connected components
        keep components whose bbox area >= 10000
        save bbox + fill_ratio

run process_building_cluster_metadata.py:
    keep only samples with more than 1 building/playground bbox
```

#### Stage B: extract vegetation/non-vegetated/water-side clusters

```text
run filter_vegetation_cluster.py:
    for each tile total mask:
        keep pixels whose destination class is in {vegetation, non-vegetated surface, water}
        morphological close
        connected components
        keep components whose bbox area >= 10000
        save bbox + fill_ratio

run process_vegetation_cluster_metadata.py:
    merge vegetation-side metadata with filtered building metadata by mask_name
    keep only tiles where vegetation side has more than 2 boxes
```

#### Stage C: assemble the 4-region QA

```text
for each merged tile:
    vegetation candidates = vegetation-side clusters with fill_ratio > 0.5
    building candidates = all building/playground clusters

    require:
        at least 1 building candidate
        at least one building candidate with fill_ratio > 0.5
        total candidates >= 4

    enumerate combinations of 4 regions:
        choose b_count building regions and 4-b_count vegetation regions
        if >= 2 building regions selected:
            require highest_fill_ratio - second_highest_fill_ratio >= 0.5
        require no bbox containment among the 4 boxes
        require area ratio max/min <= 4.0
        require area coefficient of variation <= 0.7

        randomly shuffle the 4 selected regions into Region1..Region4
        answer = building region with the highest fill_ratio
```

In other words, "development" in the current implementation is operationalized as:

- first mix a set of building/playground-style regions with non-building regions
- then take the building/playground region with the highest fill_ratio as the correct answer

### 8.3 `Object_Development_Comparison_HBB_Box` — OCO · Object Construction Ordering (HBB Box)

Goal: compare two objects within the same tile and ask which was built earlier.

#### Metadata construction pseudocode

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted from late to early

    on total_mask:
        extract destination-to-buildings mask
        extract destination-to-playground mask
        connected components on each mask

        for each object component:
            require area >= 2000
            scan intermediate masks from late to early
            find first interval where overlap(object_mask, interval_dst_mask) >= 0.9
            if found:
                save HBB box + time_stamp + area
            else:
                drop object
```

#### Final QA construction pseudocode

```text
for each tile metadata record:
    collect all building and playground objects
    require at least 2 objects
    require at least 2 distinct start years

    enumerate pairs whose start years differ
    for each pair:
        randomly swap display order
        correct answer = object whose time_stamp[0] is earlier
        output two HBB boxes
```

### 8.4 `Object_Development_Comparison_Coordinate` — OCO · Object Construction Ordering (Geo Coordinate)

Goal: same as above, except the objects are specified by coordinates.

#### Metadata construction pseudocode

```text
repeat the HBB object-development logic
for each kept object:
    choose interior pixel by distanceTransform
    project it to geo coordinate using tif
    save pixel_coord + geo_coord + time_stamp + area
```

#### Final QA construction pseudocode

```text
for each valid pair in the same tile:
    prompt includes CRS + image bounds + two geo coordinates
    correct answer = object whose time_stamp[0] is earlier
    output point_1 and point_2 as pixel coordinates
```

### 8.5 `Cross_View_Object_Development_Comparison_HBB_Box` — CSOCO · Cross-Sequence Object Construction Ordering (HBB Box)

Goal: compare two objects across different tiles and ask which was built earlier.

#### Global object pool construction pseudocode

```text
for each object from object_development_comparison_time_metadata:
    if buildings:
        keep only objects with area >= 3000
    if playground:
        keep only objects with area >= 2000
    push object into global object pool
```

#### Pairing and QA construction pseudocode

```text
shuffle all global object indices
used = empty set

for each base object not in used:
    find partner candidates such that:
        partner is from a different tile
        partner is not used
        partner time interval does not overlap with base interval

    if no candidate exists:
        skip

    choose one random partner
    mark both objects as used
    randomly swap display order
    answer = object whose start year is earlier
    output two image sequences + two HBB boxes
```

### 8.6 `Cross_View_Object_Development_Comparison_Coordinate` — CSOCO · Cross-Sequence Object Construction Ordering (Geo Coordinate)

Goal: same as above, except the objects are specified by coordinates.

#### Global object pool construction pseudocode

```text
for each object from object_development_comparison_time_coordinate_metadata:
    apply the same area filter:
        buildings >= 3000
        playground >= 2000
    save:
        pixel_coord
        geo_coord
        time_stamp
        image_list / time_stamps
        CRS and image corner coordinates
```

#### Pairing and QA construction pseudocode

```text
repeat the same cross-scene pairing logic
for each successful pair:
    randomly swap display order
    answer = object whose start year is earlier
    prompt contains Region#1 and Region#2 coordinate-system descriptions
    output point_1 and point_2 as pixel coordinates
```

## 9. Key Threshold Summary

The thresholds most worth remembering in the current code:

- **L0** (`perception/`) object extraction — OP:
  - `vegetation / non-vegetated surface >= 10000`
  - `water / buildings / playground >= 2000`
  - `bbox fill ratio >= 0.85`
- **L1** (`relation_assessment/`) object HBB fill ratio — BOC: `>= 0.8`
- **L1** object coordinate edge distance — BOC: `>= 80 pixels`
- **L2** (`memory/`) appearance / change / history object extraction — OAM, OCM, OHM:
  - `vegetation / non-vegetated surface >= 10000`
  - `water / buildings / playground >= 1000`
- **L2** appearance coverage — OAM: `>= 0.95`
- **L2** history purity condition — OHM: `other_area <= 0.1 * main_area`
- **L3** object development overlap — OCO: `>= 0.9`
- **L3** cross-sequence filtering — CSOCO:
  - `building >= 3000`
  - `playground >= 2000`

## 10. What This README Pins Down

This README primarily fixes three things:

- whether samples are drawn from the total mask or the intermediate masks
- exactly which object, relation, and temporal attribute each task asks about
- the area, fill-ratio, overlap, disambiguation, and pairing constraints used when keeping or dropping samples

If you later adjust thresholds or sampling rules, we recommend keeping the "metadata script / final QA script" split when updating this document — it is the easiest way to keep the benchmark documentation consistent with the code.
