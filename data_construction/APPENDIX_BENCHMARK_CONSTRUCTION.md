# Appendix: Benchmark Construction Protocol

## A.1 Benchmark Taxonomy and Naming Convention

For the paper presentation, we use a task-centric taxonomy rather than separating samples by grounding format. Specifically, the original `HBB_Box` and `Coordinate` variants are treated as two instantiations of the same task family and are reported under a unified task name.

The four top-level categories are renamed as follows:

- `Perception` -> `Land Cover Perception`
- `Relation Assessment` -> `Temporal Recognition`
- `Memory` -> `Long-Term Memory`
- `Spatio-TemporalReasoning` -> `Spatio-Temporal Reasoning`

The paper-level task names are defined as follows:

| Paper Category | Paper Task Name | Underlying Implementations |
|---|---|---|
| Land Cover Perception | `Object Perception` | `Object_Classification_HBB_Box` + `Object_Classification_Coordinate` |
| Temporal Recognition | `Bi-Temporal Class-Level Change Recognition` | `Bi_Temporal_Class_Level_Change_Perception` |
| Temporal Recognition | `Bi-Temporal Class-Level Change Recognition (Single-Choice)` | `Bi_Temporal_Class_Level_Change_Perception_Single` |
| Temporal Recognition | `Long-Temporal Class-Level Change Recognition` | `Long_Temporal_Class_Level_Change_Perception` |
| Temporal Recognition | `Temporal Object-Level Change Recognition` | `Temporal_Object_Level_Change_Perception_HBB_Box` + `Temporal_Object_Level_Change_Perception_Geo_Coordinate` |
| Long-Term Memory | `Object Appearance Memory` | `Object_Appear_Memory_HBB_Box` + `Object_Appear_Memory_Coordinate` |
| Long-Term Memory | `Object Change Memory` | `Object_Change_Memory_HBB_Box` + `Object_Change_Memory_Coordinate` |
| Long-Term Memory | `Object History Memory` | `Object_History_Memory_HBB_Box` + `Object_History_Memory_Coordinate` |
| Spatio-Temporal Reasoning | `Class-Level Change Magnitude Estimation` | `Change_Speed_Substantial` |
| Spatio-Temporal Reasoning | `Region Development Comparison` | `Region_Comparison_HBB_Box` |
| Spatio-Temporal Reasoning | `Object Construction Ordering` | `Object_Development_Comparison_HBB_Box` + `Object_Development_Comparison_Coordinate` |
| Spatio-Temporal Reasoning | `Cross-Sequence Object Construction Ordering` | `Cross_View_Object_Development_Comparison_HBB_Box` + `Cross_View_Object_Development_Comparison_Coordinate` |

Unless otherwise stated, each object-centric task is instantiated in two grounding modes:

- box grounding: horizontal bounding box (HBB)
- point grounding: geo-coordinate based grounding with its corresponding pixel anchor

## A.2 Change Mask Representation

All benchmark samples are derived from change semantic masks. Each valid pixel value is encoded as a two-digit transition `ab`, where the tens digit denotes the source land-cover class and the units digit denotes the target land-cover class. We use the following class index mapping:

- `vegetation -> 1`
- `non-vegetated surface -> 2`
- `water -> 3`
- `buildings -> 4`
- `playground -> 5`

Thus, a pixel value of `12` denotes the transition `vegetation -> non-vegetated surface`, and a pixel value of `14` denotes `vegetation -> buildings`. During construction, we only retain valid transition pixels satisfying three conditions: (i) the code is a two-digit transition code, (ii) source and target classes are different, and (iii) both classes belong to the predefined five-class taxonomy.

The generic decoding rule is:

```text
src_id = value // 10
dst_id = value % 10
```

## A.3 Shared Construction Pipeline

Most tasks follow the same high-level pipeline. For each geographic tile, we first collect all change masks in the corresponding directory and parse the temporal interval from the file name. The mask with the largest temporal span is treated as the total mask, while the remaining masks are treated as intermediate interval masks.

```text
for each tile directory:
    collect all change masks
    parse (time_0, time_1) from each file name
    identify the longest-span mask as the total mask
    treat the remaining masks as intermediate masks
    apply task-specific sampling rules
    save metadata records
    convert metadata records into final QA samples
```

This design is important because different task families rely on different temporal views:

- total-mask driven tasks sample stable end-state objects or long-term transition patterns
- intermediate-mask driven tasks emphasize local temporal transitions between neighboring timestamps

For object-centric tasks, the HBB and coordinate variants share the same semantic sampling logic and differ only in how the target region is grounded.

## A.4 Land Cover Perception

### A.4.1 Object Perception

`Object Perception` evaluates whether the model can identify the land-cover type of a grounded region at a specific timestamp. In the implementation, the sampled regions are not arbitrary unchanged objects; instead, they are connected change regions whose destination class is known from the change mask. The question is then posed at the target timestamp.

#### Construction protocol

```text
for each tile:
    ignore the total mask
    for each intermediate mask:
        for each destination class dst_id:
            binary = pixels where (mask % 10 == dst_id) and mask > 0
            connected components on binary
            for each component:
                keep component only if:
                    area >= 10000 for vegetation / non-vegetated surface
                    area >= 2000 for water / buildings / playground
                    bbox fill ratio >= 0.85
                save the component as a candidate object
```

For the coordinate-grounded variant, an interior representative point is selected by distance transform and projected to the geographic coordinate system using the image corresponding to the target timestamp.

```text
for each retained component:
    find the most interior pixel by distanceTransform
    load the target-time image
    convert the interior pixel to geo coordinate
    save both pixel anchor and geo coordinate
```

#### QA generation protocol

```text
for each retained object:
    retrieve the image sequence of the tile
    ask for the land-cover class at the target timestamp
    use all 5 land-cover classes as options
    assign the destination class as ground truth
```

## A.5 Temporal Recognition

### A.5.1 Bi-Temporal Class-Level Change Recognition

This task evaluates whether the model can identify all class-level transition types experienced by a given source class between two timestamps.

#### Construction protocol

```text
for each intermediate mask:
    count the pixels of every exact transition code src->dst

    for each transition code:
        threshold =
            10000 if both classes are from {vegetation, non-vegetated surface}
            1000 if either class is in {water, buildings, playground}

        if count < threshold:
            mark both involved classes as invalid
        else:
            temporarily keep edge src -> dst

    delete all retained edges whose source or target class is marked invalid
    store land_cover_change[src_name] = sorted list of dst_names
```

#### QA generation protocol

```text
for each source class in metadata:
    ask what transitions this class underwent between time_0 and time_1
    use all non-self transitions as options
    assign all valid destination classes as ground truth
```

### A.5.2 Bi-Temporal Class-Level Change Recognition (Single-Choice)

This variant focuses on a coarser binary judgment: whether the area of a class expanded or reduced between two timestamps.

#### Construction protocol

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
            skip class c
        else if delta > 0:
            mark c as expanded
        else:
            mark c as reduced
```

#### QA generation protocol

```text
for each retained class:
    ask whether its area expanded or reduced
    options = [Expanded, Reduced]
    assign the corresponding binary trend as ground truth
```

### A.5.3 Long-Temporal Class-Level Change Recognition

This task aggregates transition evidence over the entire temporal sequence instead of a single adjacent interval.

#### Construction protocol

```text
for each tile:
    identify the total mask
    aggregate exact transition-code counts over all intermediate masks

    for each aggregated pair src->dst:
        threshold =
            20000 if both classes are from {vegetation, non-vegetated surface}
            2000 if either class is in {water, buildings, playground}

        if total_pixels <= threshold:
            mark src as invalid
        else:
            keep edge src -> dst

    delete all transitions whose source class is invalid
    save one long-term transition record for the tile
```

#### QA generation protocol

```text
for each source class in long-term metadata:
    ask what transitions this class underwent from the first to the last timestamp
    use all non-self transitions as options
    assign all valid destination classes as ground truth
```

### A.5.4 Temporal Object-Level Change Recognition

This task evaluates whether the model can identify all transition types occurring within a grounded object-level region.

#### HBB-grounded construction protocol

```text
for each intermediate mask:
    for each source class src_id:
        binary = valid transition pixels whose source is src_id
        connected components on binary

        for each component:
            require all valid pixels inside its bbox to share the same source class
            require bbox fill ratio >= 0.8
            if src_id in {vegetation, non-vegetated surface}:
                require bbox area >= 5000
            keep the bbox

    for each retained bbox:
        read valid pixels inside the bbox with source == bbox.source_class
        collect all distinct destination classes
        save bbox + destination-class set
```

#### Coordinate-grounded construction protocol

```text
for each intermediate mask:
    for each source class src_id:
        connected components on valid pixels whose source is src_id

        for each component:
            area threshold =
                21000 for vegetation / non-vegetated surface
                2000 for water
                1500 for buildings / playground
            collect all distinct destination classes
            choose the most interior pixel by distanceTransform
            require the point to be at least 80 pixels away from image border
            project the point to geo coordinate using the source-time image
            save point + destination-class set
```

#### QA generation protocol

```text
for each grounded object region:
    ask what transitions occurred within the region
    use all non-self transitions from the same source class as options
    assign all destination classes present in the region as ground truth
```

## A.6 Long-Term Memory

### A.6.1 Object Appearance Memory

This task asks when the current continuous presence of a target object began.

#### Construction protocol

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted from late to early

    in the total mask:
        for each exact transition code src->dst:
            connected components over this code
            keep component only if:
                area >= 10000 for vegetation / non-vegetated surface
                area >= 1000 for water / buildings / playground

            for each retained component:
                target_class = dst
                search intermediate masks backward
                find the first interval where:
                    coverage of pixels whose dst == target_class >= 0.95
                if found:
                    record that interval as appear_time_stamp
                else:
                    discard the component
```

For the point-grounded version, an interior representative point is further computed and projected to geographic coordinates.

#### QA generation protocol

```text
for each retained object:
    ask when the current continuous presence of this object began
    use all adjacent time intervals in the sequence as options
    assign appear_time_stamp as ground truth
```

### A.6.2 Object Change Memory

This task asks when a previously stable object changes into another land-cover type.

#### Construction protocol

```text
for each tile:
    sort intermediate masks by time
    require at least 3 intermediate intervals

    only process interval masks with enough earlier context

    for each current interval mask:
        for each exact transition code src->dst:
            connected components over this code
            keep component only if:
                area >= 10000 for vegetation / non-vegetated surface
                area >= 1000 for water / buildings / playground

            for each retained component:
                scan previous masks backward on the same pixels
                count how many previous masks are completely background
                require blank_count >= 2

                if all earlier masks are background:
                    case = no_prior_change
                    origin_interval = earliest interval
                else:
                    case = before_prior_change
                    stable_interval = latest blank interval before earlier non-background activity

                save the grounded region together with the current transition interval
```

#### QA generation protocol

```text
for each metadata record:
    ask when the original object changes to another class
    use all adjacent time intervals as options
    assign the current interval [cur_time_0, cur_time_1] as ground truth
```

### A.6.3 Object History Memory

This task asks the model to reconstruct the chronological land-cover history of a grounded region.

#### Construction protocol

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted chronologically

    on the total mask:
        for each exact transition code src_total->dst_total:
            connected components over this exact code
            keep component only if:
                area >= 10000 for vegetation / non-vegetated surface
                area >= 1000 for water / buildings / playground
                bbox rectangularity >= 0.8

            for each retained component:
                history = []
                invalid_chain = False

                for each intermediate mask in chronological order:
                    read values on the same pixels as the final component
                    keep only valid transition-code pixels
                    count transition codes inside the region
                    choose the dominant code
                    if non-dominant area > 0.1 * dominant area:
                        invalid_chain = True
                        break
                    append dominant transition of this interval to history

                if invalid_chain or len(history) < 2:
                    discard the sample
                else:
                    save the grounded region and its transition history
```

#### QA generation protocol

```text
for each retained history chain:
    build ordered class sequence:
        [first_history.src_name,
         first_history.dst_name,
         second_history.dst_name,
         ...,
         final_total_dst_name]
    remove consecutive duplicates
    use the 5 land-cover classes as options
    assign the ordered class sequence as ground truth
```

## A.7 Spatio-Temporal Reasoning

### A.7.1 Class-Level Change Magnitude Estimation

This task asks which temporal interval exhibits the largest change magnitude for a given class.

#### Construction protocol

```text
for each tile:
    identify the total mask and all intermediate masks

    for each intermediate mask:
        count, for each source class, how many valid transition pixels originate from it

    for each class:
        if class is vegetation / non-vegetated surface:
            keep intervals with src-pixel-count > 10000
            require at least 3 such intervals
        else:
            keep intervals with src-pixel-count > 3000
            require at least 2 such intervals

        among retained intervals:
            choose the one with the largest src-pixel-count
            save its [t0, t1] as the most substantial interval
```

#### QA generation protocol

```text
for each class with a valid peak interval:
    ask during which interval the class changed most substantially
    use all adjacent time intervals as options
    assign the selected peak interval as ground truth
```

### A.7.2 Region Development Comparison

This task asks which region is the most developed among four candidate regions. In the current implementation, development is operationalized through region selection and fill-ratio based ranking over destination clusters.

#### Construction protocol

```text
Stage 1: building/playground-side cluster extraction
    on each total mask:
        keep pixels whose destination class is in {buildings, playground}
        apply morphological closing
        run connected components
        keep components whose bbox area >= 10000
        save bbox + fill_ratio

Stage 2: vegetation/non-vegetated/water-side cluster extraction
    on each total mask:
        keep pixels whose destination class is in {vegetation, non-vegetated surface, water}
        apply morphological closing
        run connected components
        keep components whose bbox area >= 10000
        save bbox + fill_ratio

Stage 3: 4-region composition
    for each tile with sufficient candidates:
        vegetation candidates = clusters with fill_ratio > 0.5
        building candidates = all building/playground clusters
        require at least one building candidate
        require at least one building candidate with fill_ratio > 0.5
        require at least four total candidates

        enumerate valid 4-region combinations subject to:
            no bbox containment
            max_area / min_area <= 4.0
            area coefficient of variation <= 0.7
            if >= 2 building candidates are selected:
                highest_fill_ratio - second_highest_fill_ratio >= 0.5

        randomly shuffle the four selected regions into Region1-Region4
        assign the building-side region with the highest fill_ratio as the answer
```

#### QA generation protocol

```text
for each valid 4-region combination:
    ask which region is more developed over the full temporal span
    options = [Region1, Region2, Region3, Region4]
    assign the selected highest-fill-ratio building region as ground truth
```

### A.7.3 Object Construction Ordering

This task asks which of two objects within the same sequence was constructed earlier.

#### Construction protocol

```text
for each tile:
    total_mask = longest-span mask
    others = intermediate masks sorted from late to early

    on the total mask:
        extract destination-to-buildings mask
        extract destination-to-playground mask
        run connected components on each destination mask

        for each object component:
            require area >= 2000
            scan intermediate masks from late to early
            find the first interval where overlap(object_mask, interval_dst_mask) >= 0.9
            if found:
                record [t0, t1] as the object's construction interval
                save object grounding + time_stamp
            else:
                discard object
```

For the coordinate-grounded version, each retained object is grounded by an interior point obtained from distance transform and then projected to geographic coordinates.

#### QA generation protocol

```text
for each tile:
    collect all retained building and playground objects
    require at least 2 objects
    require at least 2 distinct starting years

    enumerate all object pairs with different starting years
    for each pair:
        randomly swap the display order
        assign the object with the earlier start year as ground truth
```

### A.7.4 Cross-Sequence Object Construction Ordering

This task extends the previous setting to cross-sequence comparison, where the two objects come from different tiles.

#### Global object pool construction

```text
for each retained object from Object Construction Ordering metadata:
    if object is building:
        keep only if area >= 3000
    if object is playground:
        keep only if area >= 2000
    add the object to a global object pool
```

#### Pairing and QA generation protocol

```text
shuffle all global object indices
used = empty set

for each base object not in used:
    find partner candidates such that:
        partner is from a different tile
        partner is not used
        partner time interval does not overlap with the base interval

    if no candidate exists:
        skip the base object

    randomly select one partner
    mark both objects as used
    randomly swap display order
    assign the object with the earlier start year as ground truth
```

The HBB and coordinate variants share the same pairing logic and only differ in whether the object is grounded by a box or a point.

## A.8 Key Thresholds in the Current Implementation

For reproducibility, the most influential thresholds in the current implementation are summarized below:

- object perception filtering:
  - `>= 10000` for vegetation / non-vegetated surface
  - `>= 2000` for water / buildings / playground
  - bbox fill ratio `>= 0.85`
- long-term memory object filtering:
  - `>= 10000` for vegetation / non-vegetated surface
  - `>= 1000` for water / buildings / playground
- appearance-memory temporal coverage: `>= 0.95`
- history-memory ambiguity filter: `other_area <= 0.1 * main_area`
- object-level temporal recognition box fill ratio: `>= 0.8`
- coordinate-grounded temporal recognition edge distance: `>= 80` pixels
- object construction overlap threshold: `>= 0.9`
- cross-sequence object filtering:
  - buildings `>= 3000`
  - playground `>= 2000`

## A.9 Summary

The appendix formulation above preserves three aspects of the actual benchmark generation pipeline:

- the temporal source of evidence, i.e., whether a task is driven by the total mask or the intermediate masks
- the semantic unit being queried, i.e., class-level transitions, object-level transitions, temporal memory, or construction ordering
- the filtering constraints that determine whether a candidate sample is retained, including area thresholds, fill-ratio constraints, temporal overlap constraints, and ambiguity removal rules

This paper-oriented naming scheme allows the benchmark to be described at the level of task families, while remaining faithful to the underlying implementation and sampling protocol.
