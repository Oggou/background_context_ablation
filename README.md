# How much can the background predict?

A model can classify a crop correctly using the scenery around an object. One way to check is to hide the center and keep only the border. The complementary experiment hides the border and preserves the center.

[views.py](views.py) creates three aligned versions of the same clip. With 224 × 224 frames the default central square spans pixels 24 through 199 on both axes. Both masked views use the same RGB fill, estimated on the fitting data.

```python
import numpy as np
from views import views

clip = np.full((4, 224, 224, 3), 200, dtype=np.uint8)
masked = views(clip, fill_rgb=[100, 100, 100])
print({key: int(x[0, 112, 112, 0]) for key, x in masked.items()})
```

At the center pixel, the full and central views retain 200. The border view contains the fill value of 100.

## What the border alone predicted

On 215 development sources, the border-only view achieved **0.783–0.808 AUROC** across three seeds. The full view reached 0.859–0.883. Masking the center left usable information, which could include background, padding, acquisition artifacts or parts of the object.

The [per-view table](results/views.csv) includes recall and error counts. The [fold results](results/context_summary.json) weight AUROCs by positive-negative pairs within each fold. Raw scores from different fits are never pooled.

Only four proxy groups contained positives. About two thirds of the bootstrap draws produced an undefined weighted AUROC because some folds lost a class. Interpret the point estimates as exploratory. The historical test split was excluded.

### Compare the three views

Install `requirements.txt` and run `python -m unittest -v`. The tests cover complementary masks, tied AUC scores, identical-view predictions and overlapping source groups.

For a trained classifier, encode all three views with the same frozen encoder. Supply tensors of shape `[clips, frames, 512]` to `compare` in matching order, along with binary labels, source groups and partitions named `calibration` and `evaluation`. The [frame head](context.py) scores each frame. The comparison averages frame probabilities and sets **one threshold on full calibration clips** for all three views.

Inspect the change in recall, false positives, AUC and the number of flipped decisions. A center mask is only a geometric proxy for removing an object. Parts of the object may still be visible in the border.
