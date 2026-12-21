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

### Compare the three views

Install `requirements.txt` and run `python -m unittest -v`. The tests cover complementary masks, tied AUC scores, identical-view predictions and overlapping source groups.

For a trained classifier, encode all three views with the same frozen encoder. Supply tensors of shape `[clips, frames, 512]` to `compare` in matching order, along with binary labels, source groups and partitions named `calibration` and `evaluation`. The [frame head](context.py) scores each frame. The comparison averages frame probabilities and sets **one threshold on full calibration clips** for all three views.

Inspect the change in recall, false positives, AUC and the number of flipped decisions. A center mask is only a geometric proxy for removing an object. Parts of the object may still be visible in the border.
