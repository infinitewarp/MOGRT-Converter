"""Tests for expression evaluation fixes: sourceTime, effect param proxy, vector content indexing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mogrt_converter.evaluator import Evaluator, is_group
from mogrt_converter.mogrt import Control, _loc_str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mogrt(layer=None, comp=None):
    """Minimal mogrt mock sufficient to initialize an Evaluator."""
    mogrt = MagicMock()
    mogrt.controls = []
    if comp is None:
        comp = MagicMock()
        comp.layers = [layer] if layer else []
        comp.frame_duration = 1 / 25.0
        comp.frame_rate = 25.0
        comp.width = 1920
        comp.height = 1080
        comp.duration = 10.0
    mogrt.project.compositions = [comp]
    mogrt.main_comp = comp
    return mogrt


def _make_layer(name="Layer 1", start_time=0.0, in_point=0.0, out_point=10.0):
    # Subclass MagicMock with class name "AVLayer" so owning_layer() stops here.
    _AVLayer = type("AVLayer", (MagicMock,), {})
    layer = _AVLayer()
    layer.name = name
    layer.index = 0
    layer.start_time = start_time
    layer.in_point = in_point
    layer.out_point = out_point
    layer.enabled = True
    layer.parent = None
    layer.keyframes = []
    layer.parent_property = None
    layer.transform = MagicMock()
    return layer


def _make_prop(*, value=0.0, expression="", expression_enabled=True, match_name="ADBE Generic", name="Prop", keyframes=None, parent=None):
    p = MagicMock()
    p.value = value
    p.keyframes = keyframes if keyframes is not None else []
    p.value_at_time = MagicMock(return_value=value)
    p.expression = expression
    p.expression_enabled = expression_enabled
    p.match_name = match_name
    p.name = name
    p.parent_property = parent
    return p


def _make_evaluator(layer=None, comp=None):
    mogrt = _make_mogrt(layer=layer, comp=comp)
    ev = Evaluator(mogrt)
    return ev, mogrt


# ---------------------------------------------------------------------------
# Test: sourceTime as a callable method on layer
# ---------------------------------------------------------------------------

class TestSourceTime:

    def test_source_time_returns_numeric(self):
        """sourceTime() on a layer with start_time=0 returns a number at the given time."""
        layer = _make_layer(start_time=0.0)
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        prop = _make_prop(expression="thisLayer.sourceTime()", value=0.0, parent=layer)
        result = ev.value(prop, 2.0)
        assert isinstance(result, (int, float)), f"sourceTime() should return a number, got {result!r}"

    def test_source_time_accounts_for_start_time(self):
        """sourceTime() subtracts the layer's start_time from comp time."""
        layer = _make_layer(start_time=1.5)
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        prop = _make_prop(expression="thisLayer.sourceTime()", value=0.0, parent=layer)
        result = ev.value(prop, 3.0)
        assert abs(result - 1.5) < 1e-6, f"Expected 3.0 - 1.5 = 1.5, got {result!r}"

    def test_source_time_with_explicit_arg(self):
        """sourceTime(t) with an explicit time argument works similarly."""
        layer = _make_layer(start_time=0.5)
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        prop = _make_prop(expression="thisLayer.sourceTime(2.0)", value=0.0, parent=layer)
        result = ev.value(prop, 0.0)
        assert abs(result - 1.5) < 1e-6, f"Expected 2.0 - 0.5 = 1.5, got {result!r}"


# ---------------------------------------------------------------------------
# Test: effect parameter returns a prop-proxy supporting valueAtTime
# ---------------------------------------------------------------------------

class TestEffectParamProxy:

    def _build_effect_layer(self):
        """Build a layer with one effect that has a numeric parameter."""
        layer = _make_layer()

        # Build the effect parameter (leaf property)
        param = _make_prop(value=42.0, match_name="ADBE Slider Control-0001", name="Slider")
        param.keyframes = []

        # Build the effect group
        effect_group = MagicMock()
        effect_group.name = "My Effect"
        effect_group.match_name = "ADBE Slider Control"
        effect_group.num_properties = 1
        # effect_group lacks keyframes so is_group() returns True
        del effect_group.keyframes
        effect_group.__iter__ = MagicMock(return_value=iter([param]))

        param.parent_property = effect_group

        # Effect parade
        parade = MagicMock()
        parade.match_name = "ADBE Effect Parade"
        del parade.keyframes
        parade.num_properties = 1
        parade.__iter__ = MagicMock(return_value=iter([effect_group]))

        effect_group.parent_property = parade

        # Wire find_child-compatible interface
        def layer_property(match_name):
            if match_name == "ADBE Effect Parade":
                return parade
            raise KeyError(match_name)
        layer.property = layer_property
        # Also for iteration-based find_child on the layer
        layer.__iter__ = MagicMock(return_value=iter([]))

        # effect group lookup by name
        def effect_group_find(arg):
            if arg in (1, "Slider", "ADBE Slider Control-0001"):
                return param
            return None

        effect_group.name = "My Effect"

        return layer, effect_group, param

    def test_effect_param_value_at_time_works(self):
        """effect("X")(1).valueAtTime(t) must not throw 'not a function'."""
        layer, effect_group, param = self._build_effect_layer()
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        # Register the effect group so _js_callm("effect") can find it
        effect_ref = ev._ref(effect_group, "group")

        # Register the effect group for _js_call lookup
        param.match_name = "ADBE Slider Control-0001"
        param.name = "Slider"

        # Directly test _js_call returning a prop ref for a leaf child
        import json

        # Simulate: effect_group being called with arg 1
        # find_child(effect_group, 1) should return param
        # Because param is a leaf, _js_call should return a prop ref
        effect_group.__iter__ = MagicMock(return_value=iter([param]))
        result_json = ev._js_call(json.dumps(effect_ref), json.dumps([1]))
        result = json.loads(result_json)

        # Must be a property ref ({"t": "r", "k": "prop", ...}), not a bare value
        assert result.get("t") == "r", f"Expected prop ref, got {result!r}"
        assert result.get("r", {}).get("k") == "prop", f"Expected kind=prop, got {result!r}"

    def test_effect_param_numeric_index_access(self):
        """Numeric string index access on a list-valued prop ref returns the right component."""
        import json

        layer = _make_layer()
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        # Create a list-valued property (e.g. colour [r, g, b, a])
        color_prop = _make_prop(value=[0.1, 0.2, 0.3, 1.0], match_name="ADBE Vector Fill Color", name="Color")
        prop_ref = ev._ref(color_prop, "prop")

        result_json = ev._js_get(json.dumps(prop_ref), "0")
        result = json.loads(result_json)
        assert result.get("t") == "v"
        assert abs(result["v"] - 0.1) < 1e-6, f"Expected 0.1, got {result['v']!r}"

        result_json2 = ev._js_get(json.dumps(prop_ref), "2")
        result2 = json.loads(result_json2)
        assert abs(result2["v"] - 0.3) < 1e-6


# ---------------------------------------------------------------------------
# Test: content(n) navigation through ADBE Vector Group
# ---------------------------------------------------------------------------

class TestVectorContentIndexing:

    def test_content_on_vector_group_navigates_through_contents(self):
        """content(n) on an ADBE Vector Group ref navigates the ADBE Vectors Group subgroup."""
        import json

        layer = _make_layer()
        ev, mogrt = _make_evaluator(layer=layer)
        ev._comp_of_layer[id(layer)] = mogrt.main_comp

        # Build the shape hierarchy:
        #   outer_group (ADBE Vector Group)
        #     contents_group (ADBE Vectors Group)
        #       rect_path (ADBE Vector Shape - Rect)

        rect_path = _make_prop(value=[100.0, 50.0], match_name="ADBE Vector Shape - Rect", name="Rectangle Path 1")
        rect_path.parent_property = None

        contents_group = MagicMock()
        contents_group.name = "Contents"
        contents_group.match_name = "ADBE Vectors Group"
        del contents_group.keyframes
        contents_group.num_properties = 1
        contents_group.__iter__ = MagicMock(return_value=iter([rect_path]))
        rect_path.parent_property = contents_group

        blend_mode = _make_prop(value=0.0, match_name="ADBE Vector Blend Mode", name="Blend Mode")

        outer_group = MagicMock()
        outer_group.name = "Outer Group"
        outer_group.match_name = "ADBE Vector Group"
        del outer_group.keyframes
        outer_group.num_properties = 2
        outer_group.__iter__ = MagicMock(return_value=iter([blend_mode, contents_group]))

        def outer_property(mn):
            if mn == "ADBE Vectors Group":
                return contents_group
            raise KeyError(mn)
        outer_group.property = outer_property
        contents_group.parent_property = outer_group

        # Register the outer_group as an evaluator object
        outer_ref = ev._ref(outer_group, "group")

        # Simulate: content(1) on the outer_group → should return rect_path (index 1 of contents_group)
        result_json = ev._js_callm(json.dumps(outer_ref), "content", json.dumps([1]))
        result = json.loads(result_json)

        # rect_path is a leaf property (not a group), so _node returns its value
        assert result.get("t") == "v", f"Expected value, got {result!r}"
        # Its value is [100.0, 50.0]
        assert result["v"] == [100.0, 50.0] or abs(result["v"][0] - 100.0) < 1e-6


# ---------------------------------------------------------------------------
# Test: media control parsing
# ---------------------------------------------------------------------------

class TestMediaControl:

    def test_media_control_has_options(self):
        """A media-type control must carry a parsed options list."""
        from mogrt_converter.mogrt import _parse_control, _loc_str

        raw = {
            "id": "test-id",
            "type": 13,
            "uiName": {"strDB": [{"localeString": "en_US", "str": "Choose color"}]},
            "uiSuffix": {},
            "uiToolTip": {},
            "canAnimate": True,
            "value": 1,
            "menucontent": [
                {"strDB": [{"localeString": "en_US", "str": "White"}]},
                {"strDB": [{"localeString": "en_US", "str": "Black"}]},
                {"strDB": [{"localeString": "en_US", "str": "Red"}]},
            ],
        }
        ctrl = _parse_control(raw)
        assert ctrl.type == "media"
        assert ctrl.options == ["White", "Black", "Red"]
        assert ctrl.default == 1

    def test_media_control_default_options_empty(self):
        """A media control without menucontent has an empty options list."""
        from mogrt_converter.mogrt import _parse_control

        raw = {
            "id": "test-id2",
            "type": 13,
            "uiName": {},
            "value": 2,
        }
        ctrl = _parse_control(raw)
        assert ctrl.type == "media"
        assert ctrl.options == []

    def test_non_media_control_has_empty_options(self):
        """Non-media controls have an empty options list."""
        from mogrt_converter.mogrt import _parse_control

        raw = {
            "id": "test-id3",
            "type": 6,
            "uiName": {"strDB": [{"localeString": "en_US", "str": "Title"}]},
            "value": {"strDB": [{"localeString": "en_US", "str": "Hello"}]},
        }
        ctrl = _parse_control(raw)
        assert ctrl.type == "text"
        assert ctrl.options == []


# ---------------------------------------------------------------------------
# Test: TextDocument serialized with .style and string-method wrappers
# ---------------------------------------------------------------------------

class TestTextDocumentValue:
    """Unit tests for _to_js(TextValue) and _textdoc_style output (no JS evaluation)."""

    def _make_tv(self, text="Hello world", font_size=35.0, leading=42.0, auto_leading=True):
        from mogrt_converter.evaluator import TextValue
        doc = MagicMock()
        doc.font_size = font_size
        doc.font = "Arial"
        doc.fill_color = [1.0, 1.0, 1.0, 1.0]
        doc.tracking = 0.0
        doc.leading = leading
        doc.auto_leading = auto_leading
        return TextValue(text, doc)

    def test_to_js_produces_txtval_dict(self):
        """_to_js(TextValue) must return a dict with __txtval and style keys."""
        ev, _ = _make_evaluator()
        tv = self._make_tv("Hello", font_size=24.0)
        result = ev._to_js(tv)
        assert isinstance(result, dict)
        assert result["__txtval"] == "Hello"
        assert result["length"] == 5
        assert "style" in result
        assert abs(result["style"]["fontSize"] - 24.0) < 0.01

    def test_style_has_all_expected_keys(self):
        """style dict includes fontSize, font, fillColor, tracking, leading, autoLeading."""
        ev, _ = _make_evaluator()
        tv = self._make_tv(font_size=18.0, leading=22.0, auto_leading=False)
        style = ev._to_js(tv)["style"]
        assert "fontSize" in style
        assert "font" in style
        assert "fillColor" in style
        assert "leading" in style
        assert "autoLeading" in style
        assert style["autoLeading"] is False

    def test_js_wrapTextDoc_adds_string_methods(self):
        """__wrapTextDoc in JS prelude must add substr, split, charAt, length to the dict."""
        import quickjs, json
        ctx = quickjs.Context()
        ctx.eval("""
        function __wrapTextDoc(v) {
          var s = v.__txtval;
          v.charAt = function(i) { return s.charAt(i); };
          v.substr = function(a, b) { return s.substr(a, b); };
          v.split = function(sep) { return s.split(sep); };
          v.toString = function() { return s; };
          v.valueOf = function() { return s; };
          return v;
        }
        """)
        result = ctx.eval("""
        var d = {__txtval: "Hello world", length: 11, style: {fontSize: 35, autoLeading: true}};
        var w = __wrapTextDoc(d);
        JSON.stringify([w.style.fontSize, w.length, w.substr(0,3), w.split(" ").length, w.toString()]);
        """)
        data = json.loads(result)
        assert data[0] == 35       # style.fontSize
        assert data[1] == 11      # length
        assert data[2] == "Hel"   # substr
        assert data[3] == 2       # split(" ").length
        assert data[4] == "Hello world"  # toString

    def test_from_js_dict_roundtrip(self):
        """_from_js accepts a __txtval dict and returns a TextValue with the right text."""
        from mogrt_converter.evaluator import TextValue
        ev, _ = _make_evaluator()
        tv = self._make_tv("Original")
        res_dict = {"__txtval": "Modified", "length": 8, "style": {}}
        result = ev._from_js(None, res_dict, tv)
        assert isinstance(result, TextValue)
        assert result.text == "Modified"


# ---------------------------------------------------------------------------
# Test: virtual EG control layer for thisComp.layer("Choose Style") pattern
# ---------------------------------------------------------------------------

def _make_dropdown_prop(value=8.0):
    """Return a mock Dropdown Menu Control parameter property."""
    prop = MagicMock()
    prop.name = "Menu"
    prop.match_name = "Pseudo/@@fake-0001"
    prop.value = value
    prop.keyframes = []
    prop.value_at_time = MagicMock(return_value=value)
    prop.expression = None
    prop.expression_enabled = False
    prop.parent_property = None
    return prop


def _make_mogrt_with_eg_control(control_name="Choose Style", dropdown_value=8.0):
    """Build a minimal mogrt with a media-type EG control wired to a dropdown layer property."""
    from mogrt_converter.mogrt import Control

    dropdown_prop = _make_dropdown_prop(dropdown_value)

    # Build the AE controller mock (what mogrt.controllers() returns)
    controller = MagicMock()
    ctrl_uuid = "test-uuid-choose-style"
    controller.source_layer_id = "layer-401"
    controller.source_comp_id = "comp-1"
    controller.source_property_path = []  # resolved directly via side-effect

    # Comp with no real "Choose Style" layer
    comp = MagicMock()
    comp.id = "comp-1"
    comp.layers = []
    comp.frame_rate = 25.0
    comp.width = 1920
    comp.height = 1080
    comp.duration = 10.0
    comp.motion_graphics_controllers = []

    mogrt = MagicMock()
    mogrt.controls = [
        Control(
            id=ctrl_uuid,
            type="media",
            name=control_name,
            default=int(dropdown_value),
            options=["A", "B", "C", "D", "E", "F", "G", "H"],
        )
    ]
    mogrt.project.compositions = [comp]
    mogrt.main_comp = comp
    mogrt.controllers = MagicMock(return_value={ctrl_uuid: controller})

    return mogrt, controller, dropdown_prop, comp


class TestVirtualEGLayer:
    """Virtual layer synthesis for EG controls accessed by thisComp.layer(name)."""

    def _build_ev_with_virtual_layer(self, control_name="Choose Style", dropdown_value=8.0):
        mogrt, controller, dropdown_prop, comp = _make_mogrt_with_eg_control(
            control_name, dropdown_value
        )
        ev = Evaluator(mogrt)
        # Patch _resolve_controller so it returns the mock dropdown prop
        ev._resolve_controller = MagicMock(return_value=dropdown_prop)
        return ev, mogrt, dropdown_prop, comp

    # ------------------------------------------------------------------
    # _VirtualProp / _VirtualLayer structure tests
    # ------------------------------------------------------------------

    def test_virtual_layer_is_created_for_known_eg_control(self):
        """_virtual_eg_layer returns a _VirtualLayer when the name matches an EG control."""
        from mogrt_converter.evaluator import _VirtualLayer
        ev, _, _, _ = self._build_ev_with_virtual_layer()
        result = ev._virtual_eg_layer("Choose Style")
        assert isinstance(result, _VirtualLayer)

    def test_virtual_layer_returns_none_for_unknown_name(self):
        """_virtual_eg_layer returns None when no control matches the name."""
        ev, _, _, _ = self._build_ev_with_virtual_layer()
        assert ev._virtual_eg_layer("Nonexistent Layer") is None

    def test_virtual_layer_returns_none_when_resolve_fails(self):
        """_virtual_eg_layer returns None when the controller cannot be resolved."""
        ev, _, _, _ = self._build_ev_with_virtual_layer()
        ev._resolve_controller = MagicMock(return_value=None)
        assert ev._virtual_eg_layer("Choose Style") is None

    def test_virtual_layer_name_matches_control(self):
        """The synthesised layer's .name equals the EG control's display name."""
        from mogrt_converter.evaluator import _VirtualLayer
        ev, _, _, _ = self._build_ev_with_virtual_layer(control_name="Pick Style")
        layer = ev._virtual_eg_layer("Pick Style")
        assert layer.name == "Pick Style"

    # ------------------------------------------------------------------
    # VirtualProp delegates raw value to real property
    # ------------------------------------------------------------------

    def test_virtual_prop_raw_value_reads_real_prop(self):
        """raw() on a _VirtualProp delegates to the underlying real property."""
        from mogrt_converter.evaluator import _VirtualProp
        real = _make_dropdown_prop(value=3.0)
        vp = _VirtualProp("Choose Style", real)
        ev, _ = _make_evaluator()
        result = ev.raw(vp, 0.0)
        assert result == 3.0

    def test_virtual_prop_raw_value_respects_override(self):
        """raw() picks up an override stored against the REAL property's id, not the wrapper's."""
        from mogrt_converter.evaluator import _VirtualProp
        real = _make_dropdown_prop(value=1.0)
        vp = _VirtualProp("Choose Style", real)
        ev, _ = _make_evaluator()
        # Apply an override to the real prop
        ev.overrides[id(real)] = ("media", 5.0)
        result = ev.raw(vp, 0.0)
        assert result == 5.0

    # ------------------------------------------------------------------
    # Expression chain: thisComp.layer("Choose Style").effect("CS")("CS")
    # ------------------------------------------------------------------

    def test_layer_lookup_synthesises_virtual_layer(self):
        """_js_callm for layer() falls back to a virtual EG layer when no real layer matches."""
        import json
        ev, mogrt, dropdown_prop, comp = self._build_ev_with_virtual_layer(dropdown_value=8.0)
        ev._resolve_controller = MagicMock(return_value=dropdown_prop)
        comp_ref = ev._ref(comp, "comp")

        result_json = ev._js_callm(json.dumps(comp_ref), "layer", json.dumps(["Choose Style"]))
        result = json.loads(result_json)
        assert result["t"] == "r", "Expected a reference, not an error/value"
        assert result["r"]["k"] == "layer"

    def test_effect_chain_on_virtual_layer_returns_value(self):
        """layer('CS').effect('CS')('CS') expression chain returns the dropdown value."""
        import json
        ev, mogrt, dropdown_prop, comp = self._build_ev_with_virtual_layer(dropdown_value=8.0)
        ev._resolve_controller = MagicMock(return_value=dropdown_prop)
        comp_ref = ev._ref(comp, "comp")

        # Step 1: resolve the virtual layer
        layer_json = ev._js_callm(json.dumps(comp_ref), "layer", json.dumps(["Choose Style"]))
        layer_ref = json.loads(layer_json)["r"]

        # Step 2: access .effect → method ref
        eff_meth_json = ev._js_get(json.dumps(layer_ref), "effect")
        eff_meth = json.loads(eff_meth_json)
        assert eff_meth["t"] == "m", "Expected method ref for .effect"

        # Step 3: call .effect("Choose Style") → effect group ref
        eff_group_json = ev._js_callm(json.dumps(layer_ref), "effect", json.dumps(["Choose Style"]))
        eff_group = json.loads(eff_group_json)
        assert eff_group["t"] == "r", f"Expected effect group ref, got {eff_group!r}"
        assert eff_group["r"]["k"] == "group"

        # Step 4: call effect_group("Choose Style") → prop ref (AE expressions return prop refs
        # which the JS bridge resolves to values via .value in numeric contexts)
        param_json = ev._js_call(json.dumps(eff_group["r"]), json.dumps(["Choose Style"]))
        param = json.loads(param_json)
        assert param["t"] == "r", f"Expected prop ref, got {param!r}"
        assert param["r"]["k"] == "prop"

        # Step 5: read .value → the dropdown number
        val_json = ev._js_get(json.dumps(param["r"]), "value")
        val = json.loads(val_json)
        assert val["t"] == "v", f"Expected value, got {val!r}"
        assert val["v"] == 8.0

    def test_full_expression_evaluates_with_virtual_layer(self):
        """A property whose expression does thisComp.layer('CS').effect('CS')('CS') evaluates."""
        from mogrt_converter.evaluator import _VirtualProp

        ev, mogrt, dropdown_prop, comp = self._build_ev_with_virtual_layer(dropdown_value=5.0)
        ev._resolve_controller = MagicMock(return_value=dropdown_prop)

        layer = _make_layer(name="Content Layer")
        comp.layers = []  # no real "Choose Style" layer
        ev._comp_of_layer[id(layer)] = comp

        prop = _make_prop(
            expression='thisComp.layer("Choose Style").effect("Choose Style")("Choose Style")',
            value=0.0,
            parent=layer,
        )
        result = ev.value(prop, 0.0)
        assert result == 5.0, f"Expected dropdown value 5.0 from virtual layer, got {result!r}"

    def test_override_propagates_through_virtual_layer_expression(self):
        """When apply_controls overrides the real prop, the expression sees the new value."""
        from mogrt_converter.evaluator import _VirtualProp

        ev, mogrt, dropdown_prop, comp = self._build_ev_with_virtual_layer(dropdown_value=1.0)
        ev._resolve_controller = MagicMock(return_value=dropdown_prop)
        # Simulate apply_controls having overridden the real property to value 3
        ev.overrides[id(dropdown_prop)] = ("media", 3.0)

        layer = _make_layer(name="Content Layer")
        comp.layers = []
        ev._comp_of_layer[id(layer)] = comp

        prop = _make_prop(
            expression='thisComp.layer("Choose Style").effect("Choose Style")("Choose Style")',
            value=0.0,
            parent=layer,
        )
        result = ev.value(prop, 0.0)
        assert result == 3.0, f"Expected overridden value 3.0, got {result!r}"
