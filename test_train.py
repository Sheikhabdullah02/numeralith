"""Uses made-up photos, so nothing is downloaded or trained."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

import train


class Train(unittest.TestCase):
    def test_photos_stay_with_their_labels(self):
        def png(shade):
            buffer = io.BytesIO()
            Image.new("L", (32, 32), shade).save(buffer, "PNG")
            return {"bytes": buffer.getvalue()}

        with tempfile.TemporaryDirectory() as folder:
            pd.DataFrame({"image": [png(20 * d) for d in range(10)], "label": range(10)}).to_parquet(Path(folder) / "train.parquet")
            with patch.object(train, "URL", folder + "/{}.parquet"):
                images, labels = train.load("train", 6)
        self.assertEqual(images.shape, (6, 32, 32, 3))
        self.assertEqual(images[:, 0, 0, 0].tolist(), (20 * labels).tolist())

    def test_network_matches_the_saved_result(self):
        model = train.small_cnn()
        self.assertEqual(model.count_params(), json.loads(Path("results-cnn.json").read_text())["parameters"])
        answer = model.predict(np.zeros((2, 32, 32, 3), "float32"), verbose=0)
        self.assertEqual(answer.shape, (2, 10))
        np.testing.assert_allclose(answer.sum(1), 1, rtol=1e-5)

    def test_photos_are_never_mirrored(self):
        # Bright on the left only. Turns, zooms and shifts keep it there; a mirror would not.
        tf.keras.utils.set_random_seed(0)
        photos = np.zeros((64, 32, 32, 3), "float32")
        photos[:, :, :8] = 255
        changed = train.augmentation()(photos, training=True).numpy()
        self.assertTrue((changed[:, :, :10].mean((1, 2, 3)) > changed[:, :, 22:].mean((1, 2, 3))).all())


if __name__ == "__main__":
    unittest.main()
