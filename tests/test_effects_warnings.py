"""Tests for previously-unhandled blend modes (PIN_LIGHT etc.) and Radial Blur."""

from unittest.mock import MagicMock, patch

import skia

from mogrt_converter.render.compositor import _BLEND
from mogrt_converter.render import effects as fx


def test_pin_light_in_blend_table():
    assert "PIN_LIGHT" in _BLEND
    assert _BLEND["PIN_LIGHT"] != _BLEND["NORMAL"]


def test_linear_light_in_blend_table():
    assert "LINEAR_LIGHT" in _BLEND


def test_vivid_light_in_blend_table():
    assert "VIVID_LIGHT" in _BLEND


def _run_radial_blur(amount, blur_type):
    w, h = 64, 64
    s = skia.Surface.MakeRasterN32Premul(w, h)
    s.getCanvas().clear(skia.Color4f(0.5, 0.5, 0.5, 1).toColor())
    img = s.makeImageSnapshot()

    ctx = MagicMock()
    ctx.res = 1.0
    ctx.t = 0.0
    ctx.bounds = skia.Rect.MakeWH(w, h)

    effect = MagicMock()
    effect.match_name = "ADBE Radial Blur"
    effect.name = "Radial Blur"

    with patch("mogrt_converter.render.effects._params", return_value={"0001": amount, "0003": blur_type}):
        return fx.apply(ctx, effect, img)


def test_radial_blur_zoom_returns_image():
    result = _run_radial_blur(amount=20.0, blur_type=2)
    assert result is not None
    assert result.width() == 64
    assert result.height() == 64


def test_radial_blur_spin_returns_image():
    result = _run_radial_blur(amount=15.0, blur_type=1)
    assert result is not None
    assert result.width() == 64
    assert result.height() == 64


def test_radial_blur_zero_amount_passthrough():
    result = _run_radial_blur(amount=0.0, blur_type=2)
    assert result is not None
    assert result.width() == 64
    assert result.height() == 64
