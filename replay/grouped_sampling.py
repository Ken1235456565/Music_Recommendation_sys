"""Keep one source family per in-batch negative set."""
from __future__ import annotations
from collections import defaultdict
import random

def grouped_batches(rows,batch_size,seed):
    if batch_size<2:raise ValueError("Contrastive training needs at least two families per batch")
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[row["group_id"]].append(i)
    if len(groups)<2:raise ValueError("Need at least two independent source families")
    rng=random.Random(seed)
    for bucket in groups.values():rng.shuffle(bucket)
    batches=[];dropped=[]
    while groups:
        keys=list(groups);rng.shuffle(keys)
        # Drain largest groups first to avoid a large singleton tail.
        keys.sort(key=lambda k:len(groups[k]),reverse=True)
        chosen=keys[:batch_size]
        if len(chosen)<2:
            dropped.extend(i for key in chosen for i in groups[key]);break
        batch=[groups[key].pop() for key in chosen]
        if len({rows[i]["group_id"] for i in batch})!=len(batch):raise AssertionError("Family collision")
        batches.append(batch)
        groups={key:value for key,value in groups.items() if value}
    used=[i for batch in batches for i in batch]
    return batches,{"source_rows":len(rows),"used_rows":len(used),"dropped_unpairable_rows":dropped,
                    "batches":len(batches),"family_collisions":0,"seed":seed,"batch_family_ids":[[rows[i]["group_id"] for i in batch] for batch in batches]}
