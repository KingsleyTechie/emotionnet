import io

import numpy as np
import pytest
from PIL import Image

from emotionnet.preprocess import IMG_SIZE, batch_inputs, load_image, to_model_input


def test_output_shape_dtype_range(bright_png):
    x = to_model_input(bright_png)
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert x.dtype == np.float32
    assert 0 <= x.min() and x.max() <= 255


def test_channels_are_identical_grayscale():
    img = Image.new("RGB", (50, 50), (255, 0, 0))  # pure red
    x = to_model_input(img)
    assert np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])
    assert x[0, 0, 0] == pytest.approx(76, abs=1)  # ITU-R 601 luma of red


@pytest.mark.parametrize("make", [
    lambda: np.zeros((30, 40, 3), np.uint8),
    lambda: np.zeros((30, 40), np.uint8),
    lambda: np.zeros((30, 40, 1), np.uint8),
    lambda: np.zeros((30, 40, 4), np.uint8),
    lambda: np.zeros((30, 40, 3), np.float64),
])
def test_numpy_inputs(make):
    assert load_image(make()).size == (40, 30)


def test_bytes_and_path_inputs(dark_png):
    data = dark_png.read_bytes()
    assert load_image(data).mode == "RGB"
    assert np.array_equal(to_model_input(data), to_model_input(dark_png))
    assert np.array_equal(to_model_input(io.BytesIO(data).getvalue()), to_model_input(str(dark_png)))


def test_matches_notebook_pipeline(dark_png):
    """Notebook: PIL convert('L') -> resize 224 bilinear -> grayscale_to_rgb -> float32."""
    ref = np.asarray(Image.open(dark_png).convert("L").resize((224, 224), Image.BILINEAR), np.float32)
    assert np.array_equal(to_model_input(dark_png)[..., 0], ref)


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert load_image(buf.getvalue()).size == (20, 40)


def test_batch_inputs(bright_png, dark_png):
    assert batch_inputs([bright_png, dark_png]).shape == (2, IMG_SIZE, IMG_SIZE, 3)
    assert batch_inputs([]).shape == (0, IMG_SIZE, IMG_SIZE, 3)


def test_unsupported_type():
    with pytest.raises(TypeError):
        load_image(123)
