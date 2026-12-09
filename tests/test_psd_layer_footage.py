"""Tests for PSD layer footage extraction."""

from unittest.mock import MagicMock, patch

import pytest
import skia

from mogrt_converter.render import effects as fx


def test_rasterize_psd_layer_extraction(tmp_path):
    """When item_name is 'LayerName/file.psd', the named PSD layer is returned at its own size."""
    from PIL import Image as PILImage

    psd_file = tmp_path / "test.psd"
    psd_file.write_bytes(b"\x00")

    fake_layer = MagicMock()
    fake_layer.name = "MyLayer"
    fake_pil = PILImage.new("RGBA", (40, 30), (255, 0, 0, 255))
    fake_layer.topil.return_value = fake_pil

    fake_psd = MagicMock()
    fake_psd.__iter__ = MagicMock(return_value=iter([fake_layer]))

    with patch("psd_tools.PSDImage.open", return_value=fake_psd):
        img = fx.rasterize_psd(psd_file, "MyLayer/test.psd")

    assert img is not None
    assert img.width() == 40
    assert img.height() == 30


def test_rasterize_psd_full_composite_when_no_layer(tmp_path):
    """When item_name has no layer prefix (just filename), PIL composite is used."""
    from PIL import Image as PILImage

    psd_file = tmp_path / "test.psd"
    fake_pil = PILImage.new("RGBA", (100, 80), (0, 255, 0, 255))
    psd_file.write_bytes(b"\x00")

    with patch("PIL.Image.open", return_value=fake_pil):
        img = fx.rasterize_psd(psd_file, "test.psd")

    assert img is not None
    assert img.width() == 100
    assert img.height() == 80


def test_rasterize_psd_layer_not_found_falls_back(tmp_path):
    """If the named layer is not found, fall back to PIL composite."""
    from PIL import Image as PILImage

    psd_file = tmp_path / "test.psd"
    psd_file.write_bytes(b"\x00")
    fake_psd = MagicMock()
    fake_psd.__iter__ = MagicMock(return_value=iter([]))

    fake_pil = PILImage.new("RGBA", (50, 50), (0, 0, 255, 255))

    with patch("psd_tools.PSDImage.open", return_value=fake_psd):
        with patch("PIL.Image.open", return_value=fake_pil):
            img = fx.rasterize_psd(psd_file, "Missing/test.psd")

    assert img is not None
    assert img.width() == 50


def test_rasterize_psd_no_psd_tools_falls_back(tmp_path):
    """When psd-tools is unavailable, fall back to PIL composite."""
    from PIL import Image as PILImage

    psd_file = tmp_path / "test.psd"
    psd_file.write_bytes(b"\x00")
    fake_pil = PILImage.new("RGBA", (60, 45), (128, 128, 128, 255))

    with patch.dict("sys.modules", {"psd_tools": None}):
        with patch("PIL.Image.open", return_value=fake_pil):
            img = fx.rasterize_psd(psd_file, "SomeLayer/test.psd")

    assert img is not None
    assert img.width() == 60
