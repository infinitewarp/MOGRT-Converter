"""Tests for IS_MATTE chain-link track matte handling in the compositor.

An IS_MATTE layer that itself has a track matte (has_track_matte=True) is a
bidirectional chain link. The compositor must skip the DstIn clip for such
layers so that z-ordered rendering handles compositing naturally.

Standalone IS_MATTE panels (has_track_matte=False) must still clip normally.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import skia

from mogrt_converter.render.compositor import Renderer


def _mock_blend(name="NORMAL"):
    b = MagicMock()
    b.name = name
    return b


class AVLayer(SimpleNamespace):
    pass


class TextLayer(SimpleNamespace):
    pass


class ShapeLayer(SimpleNamespace):
    pass


def _make_layer(cls, name, *, is_track_matte=False, has_track_matte=False, matte=None, null_layer=False):
    """Instance of a named layer class that looks enough like an AE layer for _draw_layer tests."""
    layer = cls(
        name=name,
        enabled=True,
        in_point=0.0,
        out_point=10.0,
        start_time=0.0,
        stretch=100.0,
        three_d_layer=False,
        null_layer=null_layer,
        guide_layer=False,
        adjustment_layer=False,
        preserve_transparency=False,
        collapse_transformation=False,
        time_remap_enabled=False,
        blending_mode=_mock_blend("NORMAL"),
        has_track_matte=has_track_matte,
        is_track_matte=is_track_matte,
        track_matte_layer=matte,
        track_matte_type=SimpleNamespace(name="ALPHA"),
        source=None,
        parent=None,
        index=0,
    )
    tr = MagicMock()
    layer.transform = tr
    return layer


def _make_av_layer(name, **kw):
    return _make_layer(AVLayer, name, **kw)


def _renderer_for(mogrt):
    with patch("mogrt_converter.render.compositor.Renderer.__init__", lambda self, m, v=None, s=1.0: None):
        r = Renderer.__new__(Renderer)
    r.mogrt = mogrt
    r.ev = MagicMock()
    r.ev.value.return_value = 100.0  # opacity 100 %
    r.text = MagicMock()
    r._footage = {}
    r._warned = set()
    r._surfaces = []
    r._comp_cache = {}
    r.time_map = None
    r.motion = None
    r.text_align = None
    r._align_ready = False
    r._matrix_scale_hint = 1.0
    return r


def _identity():
    return np.eye(4)


class TestIsMatteChainSkip:
    """The matte clip is skipped when the matte is a chain link (IS_MATTE + has_track_matte)."""

    def _captured_matte_layer(self, layer, matte):
        """Return the effective matte_layer that _draw_layer resolves for the given pair."""
        r = _renderer_for(MagicMock())

        captured = {}

        def fake_draw_with_matte(canvas, comp, l, m, t, scale, cm, op, blend, camera, op_mult):
            captured["matte"] = m

        def fake_draw_layer_body(canvas, l, t, scale, cm, op, blend):
            captured["body"] = l

        r._draw_with_matte = fake_draw_with_matte
        r._draw_layer_body = fake_draw_layer_body
        r._has_effects = MagicMock(return_value=False)
        r._has_masks = MagicMock(return_value=False)
        r.world_matrix = MagicMock(return_value=_identity())
        r._canvas_matrix = MagicMock(return_value=skia.Matrix.I())

        canvas = MagicMock()
        r._draw_layer(canvas, MagicMock(), layer, 1.0, 1.0, _identity(), 1.0, None, False)
        return captured

    def test_chain_link_matte_is_skipped_for_av_layer(self):
        """AVLayer with IS_MATTE chain-link matte: matte is skipped, body is drawn directly."""
        chain_matte = _make_av_layer("ChainMatte", is_track_matte=True, has_track_matte=True)
        layer = _make_av_layer("Content", has_track_matte=True, matte=chain_matte)

        captured = self._captured_matte_layer(layer, chain_matte)

        assert "matte" not in captured, "matte clip should be skipped for chain-link IS_MATTE"
        assert "body" in captured, "layer body should be drawn directly"

    def test_chain_link_matte_is_skipped_for_text_layer(self):
        """TextLayer with IS_MATTE chain-link matte: same skip applies."""
        chain_matte = _make_av_layer("ShapeMatte", is_track_matte=True, has_track_matte=True)
        layer = _make_layer(TextLayer, "TextContent", has_track_matte=True, matte=chain_matte)

        captured = self._captured_matte_layer(layer, chain_matte)

        assert "matte" not in captured

    def test_standalone_is_matte_panel_still_clips(self):
        """Standalone IS_MATTE panel (has_track_matte=False) must still clip its content."""
        standalone_matte = _make_av_layer("Panel", is_track_matte=True, has_track_matte=False)
        layer = _make_av_layer("Content", has_track_matte=True, matte=standalone_matte)

        captured = self._captured_matte_layer(layer, standalone_matte)

        assert "matte" in captured, "standalone IS_MATTE panel must still clip"

    def test_shape_layer_still_skipped_regardless(self):
        """ShapeLayer with IS_MATTE matte: original rule still applies (standalone or chain)."""
        any_matte = _make_av_layer("AnyMatte", is_track_matte=True, has_track_matte=False)
        layer = _make_layer(ShapeLayer, "ShapeContent", has_track_matte=True, matte=any_matte)

        captured = self._captured_matte_layer(layer, any_matte)

        assert "matte" not in captured, "ShapeLayer still skips any IS_MATTE matte"
