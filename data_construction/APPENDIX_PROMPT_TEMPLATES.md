# Appendix: Prompt Templates

This appendix summarizes the prompt templates used to instantiate the benchmark questions. The templates are reproduced verbatim from the final benchmark-construction scripts and reorganized here using the paper terminology. For each benchmark instance, one template is sampled from the corresponding template set and then instantiated with image-specific placeholders.

## Placeholder Notation

- `{time_0}`, `{time_1}` denote timestamps or observation times.
- `{land_cover}`, `{land_cover_1}`, and `{land_cover_2}` denote land-cover categories.
- `<{HBB_Box}>`, `<{HBB_BOX}>`, `<{HBB_Box_1}>`, `<{HBB_Box_2}>`, `<{HBB_Box_3}>`, and `<{HBB_Box_4}>` denote horizontal bounding boxes.
- `{crs_system}`, `{crs_system_1}`, and `{crs_system_2}` denote coordinate reference systems.
- `{coo_1}`, `{coo_2}`, `{coo_3}`, `{coo_4}`, `{coo1_1}`, `{coo2_1}`, `{coo1_2}`, and `{coo2_2}` denote geographic coordinates used in the coordinate-grounded variants.

## 1. Land Cover Perception

### 1.1 Object Perception

The paper reports the box-grounded and coordinate-grounded versions under the same task name. Their prompt templates are listed separately below because their grounding expressions differ.

#### Box-Grounded Templates

```text
1. Classify the land cover type of the <{HBB_Box}>-grounded region in {time_0}.

2. In {time_0}, what is the land cover type of the region grounded by <{HBB_Box}>?

3. Identify the land-cover type of the region grounded by <{HBB_Box}> in {time_0}.

4. What land-cover class does the <{HBB_Box}>-grounded region belong to at {time_0}?

5. Provide the land-cover classification for the area defined by <{HBB_Box}> at {time_0}.
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
Classify the land cover type of the {coo_3}-grounded region in {time_0}.

2. The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner at {coo_2}. In {time_0}, what is the land cover type of the region grounded by coordinate {coo_3}?

3. The image is defined under the {crs_system} coordinate reference system, with {coo_1} as the upper-left coordinate and {coo_2} as the lower-right. Identify the land-cover type of the region grounded by the coordinate {coo_3} in {time_0}.

4. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
Now Answer:
What land-cover class does the {coo_3}-grounded region belong to at {time_0}?

5. Given that the image uses the {crs_system} coordinate reference system, where {coo_1} marks the upper-left corner and {coo_2} the lower-right. Provide the land-cover classification for the area defined by the coordinate {coo_3} at {time_0}.
```

## 2. Temporal Recognition

### 2.1 Bi-Temporal Class-Level Change Recognition

This task is instantiated in both multi-choice and single-choice forms.

#### Multi-Choice Templates

```text
1. What changes has the {land_cover} undergone between {time_0} and {time_1}?

2. How has the {land_cover} changed comparing {time_0} and {time_1}?

3. What changes can be observed in the {land_cover} between {time_0} and {time_1}?

4. Comparing {time_0} vs. {time_1}, what changes can be identified in the {land_cover}?

5. What is the two-point delta in the {land_cover} from {time_0} to {time_1} (consider only these two timestamps)?
```

#### Single-Choice Templates

```text
1. How has the area of {land_cover} changed between {time_0} and {time_1}? Choose from expanded or reduced.

2. Classify the change in {land_cover} area between {time_0} and {time_1}, pick expanded or reduced only.

3. Determine how the area of {land_cover} changed comparing {time_0} and {time_1}, your answer must be either expanded or reduced.

4. How did the area of {land_cover} change comparing {time_0} vs. {time_1}? Select one: expanded or reduced.
```

### 2.2 Long-Temporal Class-Level Change Recognition

#### Prompt Templates

```text
1. What changes has the {land_cover} undergone in the period of {time_0} to {time_1}?

2. Across the entire time span from {time_0} to {time_1}, what changes did the {land_cover} undergo?

3. During the interval spanning {time_0} to {time_1}, what changes did the {land_cover} experience?

4. Over the timeframe from {time_0} through {time_1}, what changes are observed in the {land_cover}?

5. Within the period {time_0}–{time_1}, what changes has the {land_cover} exhibited?
```

### 2.3 Temporal Object-Level Change Recognition

The paper merges the box-grounded and coordinate-grounded versions into a single task category.

#### Box-Grounded Templates

```text
1. What changes have occurred to the land cover within the region <{HBB_BOX}> (originally {land_cover}) comparing {time_0} and {time_1}? Note that different parts of this region may have changed to different land cover types. Select ALL applicable transitions.

2. Comparing {time_0} and {time_1}, what land cover transitions occurred within the region <{HBB_BOX}> (originally {land_cover})? Different areas within this region may have undergone different changes. Select ALL that apply.

3. Examine the region <{HBB_BOX}> (originally {land_cover}) between {time_0} and {time_1}. What types of land cover changes occurred within this region? Multiple transitions may have happened in different parts of the region. Select ALL applicable changes.

4. For the region <{HBB_BOX}> (originally {land_cover}), compare {time_0} and {time_1}: what land cover transitions took place? The region may contain multiple types of changes in different areas. Select ALL that apply.

5. Between {time_0} and {time_1}, what land cover changes occurred within the region <{HBB_BOX}> (originally {land_cover})? Since this region may cover areas with different changes, select ALL applicable transitions.
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
Now answer:
What land cover changes have occurred at the location {coo_3} (originally {land_cover}) comparing {time_0} and {time_1}? The surrounding area may have undergone different types of transitions. Select ALL that apply.

2. The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.
Now answer:
Comparing {time_0} and {time_1}, what land cover transitions occurred at coordinate {coo_3} (originally {land_cover})? Multiple types of changes may have happened in this area. Select ALL applicable transitions.

3. Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.
Please answer:
What types of land cover changes occurred at {coo_3} (originally {land_cover}) between {time_0} and {time_1}? Different parts of this area may have changed to different land cover types. Select ALL that apply.

4. The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner.
Now respond:
For the location {coo_3} (originally {land_cover}), what land cover transitions took place comparing {time_0} and {time_1}? The area may contain multiple types of changes. Select ALL that apply.

5. Under the coordinate reference system {crs_system}, the image's upper-left coordinate is {coo_1} and its lower-right coordinate is {coo_2}.
Now answer the following:
Between {time_0} and {time_1}, what land cover changes occurred at {coo_3} (originally {land_cover})? Since this area may cover regions with different changes, select ALL applicable transitions.
```

## 3. Long-Term Memory

### 3.1 Object Appearance Memory

#### Box-Grounded Templates

```text
1. During which timeframe did the current continuous presence of {land_cover} in {time_0} grounded by <{HBB_Box}> begin?

2. In which time window did the current continuous presence of the {land_cover} in {time_0} grounded by <{HBB_Box}> begin?

3. Within the temporal observations, at what interval did the <{HBB_Box}>-grounded {land_cover} in {time_0} begin its current continuous presence?

4. Identify the interval during which the <{HBB_Box}>-grounded {land_cover} in {time_0} began its current continuous presence.
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
During which timeframe did the current continuous presence of {land_cover} in {time_0} grounded by the coordinate {coo_3} begin?

2. The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.
Now answer:
In which time window did the current continuous presence of the {land_cover} in {time_0} at coordinate {coo_3} begin?

3. Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.
Within the temporal observations, at what interval did the coordinate {coo_3}-grounded {land_cover} in {time_0} begin its current continuous presence?

4. The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner. Now respond: Identify the interval during which the coordinate {coo_3}-grounded {land_cover} in {time_0} began its current continuous presence.
```

### 3.2 Object Change Memory

#### Box-Grounded Templates

```text
1. At which exact timestamp does the object {land_cover} in {time_0} referred to by <{HBB_Box}> undergo a change to other land cover type?

2. Identify the interval during which the {land_cover} in {time_0} grounded by <{HBB_Box}> changed to other land cover.

3. What time range captures the change in land cover type of the object {land_cover} in {time_0} grounded by <{HBB_Box}>?

4. During what time interval does the object marked as {land_cover} in {time_0} and grounded by <{HBB_Box}> undergo a transition to another land-cover class?

5. Specify the timeframe in which the object {land_cover} from {time_0}, localized by <{HBB_Box}>, shifts to a different land-cover type.
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
At which exact timestamp does the object {land_cover} in {time_0} referred to by the coordinate {coo_3} undergo a change to other land cover type?

2. Using the coordinate reference system {crs_system}, the image spans from {coo_1} at the upper left to {coo_2} at the lower right.
Identify the interval during which the {land_cover} in {time_0} grounded by the coordinate {coo_3} changed to other land cover.

3. The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner is at {coo_2}.
Now answer:
What time range captures the change in land cover type of the object {land_cover} in {time_0} grounded by the coordinate {coo_3}?

4. The image is defined under the coordinate reference system {crs_system}, with {coo_1} marking the upper-left corner and {coo_2} marking the lower-right corner. Now respond: During what time interval does the object marked as {land_cover} in {time_0} and grounded by the coordinate {coo_3} undergo a transition to another land-cover class?
```

### 3.3 Object History Memory

#### Box-Grounded Templates

```text
1. In chronological order, what distinct phases of land cover did the <{HBB_Box}>-grounded {land_cover} in {time_0} go through?

2. In chronological order, list the distinct land cover phases that the {land_cover} area in {time_0} indicated by <{HBB_Box}> has undergone.

3. Provide the chronological sequence of distinct land cover phases for the {land_cover} in {time_0} referred to by <{HBB_Box}>.

4. What is the chronological sequence of distinct land cover phases for the object {land_cover} in {time_0} identified by <{HBB_Box}>?
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
Now answer:
In chronological order, what distinct phases of land cover did the {land_cover} grounded by the coordinate {coo_3} in {time_0} go through?

2. The coordinate reference system is {crs_system}. The upper-left corner of the image is located at {coo_1}, and the lower-right corner at {coo_2}. In chronological order, what distinct land-cover phases did the {land_cover} grounded at coordinate {coo_3} in {time_0} undergo?

3. The image is defined under the {crs_system} coordinate reference system, with {coo_1} as the upper-left coordinate and {coo_2} as the lower-right. Provide the chronological sequence of distinct land cover phases for the {land_cover} in {time_0} referred to by the coordinate {coo_3}.

4. Given that the image uses the {crs_system} coordinate reference system, where {coo_1} marks the upper-left corner and {coo_2} the lower-right. What is the chronological sequence of distinct land cover phases for the object {land_cover} in {time_0} identified by the coordinate {coo_3}?
```

## 4. Spatio-Temporal Reasoning

### 4.1 Class-Level Change Magnitude Estimation

#### Prompt Templates

```text
1. During which timeframe did the most substantial transformations in {land_cover} occur?

2. In which interval did the {land_cover} undergo the sharpest change?

3. Identify the time interval during which the {land_cover} exhibited the greatest degree of change.

4. What is the timeframe in which the {land_cover} showed the most marked shift?

5. Specify the interval over which the {land_cover} experienced the most substantial changes.
```

### 4.2 Region Development Comparison

#### Prompt Templates

```text
1. Comparing Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}> and Region4 <{HBB_Box_4}>, which is developed more from {time_0} to {time_1}?

2. Among Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}> and Region4 <{HBB_Box_4}>, which is the most developed from {time_0} to {time_1}?

3. Between Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, and Region4 <{HBB_Box_4}>, which one shows greater development from {time_0} to {time_1}?

4. Considering Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, and Region4 <{HBB_Box_4}>, identify which region is the most developed between {time_0} and {time_1}.

5. From {time_0} to {time_1}, which of the regions: Region1 <{HBB_Box_1}>, Region2 <{HBB_Box_2}>, Region3 <{HBB_Box_3}>, or Region4 <{HBB_Box_4}>, demonstrates the most substantial development?
```

### 4.3 Object Construction Ordering

The paper reports the box-grounded and coordinate-grounded versions as one task.

#### Box-Grounded Templates

```text
1. Comparing the {land_cover_1} grounded by <{HBB_Box_1}> and the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, which is built earlier?

2. Comparing the {land_cover_1} grounded by <{HBB_Box_1}> with the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, identify which was built earlier.

3. Which was built earlier: the {land_cover_1} at <{HBB_Box_1}> or the {land_cover_2} at <{HBB_Box_2}> in {time_0}?

4. Of the {land_cover_1} grounded by <{HBB_Box_1}> and the {land_cover_2} grounded by <{HBB_Box_2}> in {time_0}, determine which appeared first in time.

5. Between the {land_cover_1} located at <{HBB_Box_1}> and the {land_cover_2} located at <{HBB_Box_2}> in {time_0}, which one was constructed first?
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}.
Now answer:
Comparing the {land_cover_1} grounded by the coordinate {coo_3} and the {land_cover_2} grounded by {coo_4}, which is built earlier?

2. The coordinate reference system is {crs_system}, with {coo_1} as the upper-left corner and {coo_2} as the lower-right corner.
Now answer: Between the {land_cover_1} located at {coo_3} and the {land_cover_2} located at {coo_4} in {time_0}, which one was built earlier?

3. Given the coordinate reference system {crs_system}, with {coo_1} defining the upper-left boundary and {coo_2} the lower-right, identify which feature was built earlier: the {land_cover_1} grounded at {coo_3} or the {land_cover_2} grounded at {coo_4} in {time_0}.

4. The coordinate reference system is {crs_system}, the coordinate of the upper left corner of the image is {coo_1}, the lower right is {coo_2}. Comparing the {land_cover_1} grounded by {coo_3} with the {land_cover_2} grounded by {coo_4} in {time_0}, identify which was built earlier.

5. Given that the image uses the {crs_system} coordinate reference system, where {coo_1} marks the upper-left corner and {coo_2} the lower-right. Between the {land_cover_1} located at {coo_3} and the {land_cover_2} located at {coo_4} in {time_0}, which one was constructed first?
```

### 4.4 Cross-Sequence Object Construction Ordering

The paper reports the box-grounded and coordinate-grounded versions as one task.

#### Box-Grounded Templates

```text
1. Comparing the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which is built earlier?

2. Between the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which one was built earlier?

3. Comparing the {land_cover_1} located at <{HBB_Box_1}> in Region#1 in {time_0} with the {land_cover_2} located at <{HBB_Box_2}> in Region#2 in {time_1}, identify which was constructed first.

4. Comparing the {land_cover_1} located at <{HBB_Box_1}> in Region#1 in {time_0} with the {land_cover_2} located at <{HBB_Box_2}> in Region#2 in {time_1}, determine which appeared first in time.

5. Of the {land_cover_1} grounded by <{HBB_Box_1}> in Region#1 in {time_0} and the {land_cover_2} grounded by <{HBB_Box_2}> in Region#2 in {time_1}, which one was constructed first?
```

#### Coordinate-Grounded Templates

```text
1. The coordinate reference system, upper left and lower right corner coordinate of Region#1 and Region#2 are respectively:
Region#1: {crs_system_1}, {coo1_1}, {coo2_1}
Region#2: {crs_system_2}, {coo1_2}, {coo2_2}.
Now answer:
Comparing the {land_cover_1} grounded by coordinate {coo_3} in Region#1 in {time_0} and the {land_cover_2} grounded by {coo_4} in Region#2 in {time_1}, which is built earlier?

2. Region#1 uses {crs_system_1} with coordinates spanning from {coo1_1} (upper left) to {coo2_1} (lower right).
Region#2 uses {crs_system_2} with coordinates from {coo1_2} to {coo2_2}.
Now answer:
Between the {land_cover_1} grounded by {coo_3} in Region#1 in {time_0} and the {land_cover_2} grounded by {coo_4} in Region#2 in {time_1}, which one was built earlier?

3. The coordinate reference system, upper left and lower right corner coordinate of Region#1 and Region#2 are respectively:
Region#1: {crs_system_1}, {coo1_1}, {coo2_1}
Region#2: {crs_system_2}, {coo1_2}, {coo2_2}.
 Answer:
Comparing the {land_cover_1} located at {coo_3} in Region#1 in {time_0} with the {land_cover_2} located at {coo_4} in Region#2 in {time_1}, identify which was constructed first.

4. Region#1 uses {crs_system_1} with coordinates spanning from {coo1_1} (upper left) to {coo2_1} (lower right).
Region#2 uses {crs_system_2} with coordinates from {coo1_2} to {coo2_2}.
Comparing the {land_cover_1} located at {coo_3} in Region#1 in {time_0} with the {land_cover_2} located at {coo_4} in Region#2 in {time_1}, determine which appeared first in time.

5. The coordinate reference system, upper left and lower right corner coordinate of Region#1 and Region#2 are respectively:
Region#1: {crs_system_1}, {coo1_1}, {coo2_1}
Region#2: {crs_system_2}, {coo1_2}, {coo2_2}. Of the {land_cover_1} grounded by the coordinate {coo_3} in Region#1 in {time_0} and the {land_cover_2} grounded by the coordinate {coo_4} in Region#2 in {time_1}, which one was constructed first?
```
