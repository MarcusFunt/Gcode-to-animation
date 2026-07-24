from __future__ import annotations

import numpy as np
import pytest

from gcode_animation.parser import parse_gcode


def test_inch_linear_coordinates_feed_and_display_units_are_normalized():
    result = parse_gcode("G20\nG90\nM83\nG1 X1 Y2 E0.1 F60")
    np.testing.assert_allclose(result.seg[-1, 1], [25.4, 50.8, 0.0])
    assert result.feed[-1] == pytest.approx(1524.0)
    assert result.extrusion_delta[-1] == pytest.approx(2.54)
    assert result.units == "mm"
    assert result.source_units == "in"
    assert result.is_printing.tolist() == [True]


def test_inch_ij_arc_scales_center_offsets_and_has_no_endpoint_jump():
    result = parse_gcode(
        "G20\nG90\nM83\nG0 X0 Y0\nG2 X1 Y0 I0.5 J0 E0.1 F60"
    )
    arc = result.seg[result.motion_code == 2]
    np.testing.assert_allclose(arc[0, 0], [0.0, 0.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(arc[-1, 1], [25.4, 0.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(arc[:-1, 1], arc[1:, 0], atol=1e-8)
    assert np.abs(arc[:, :, 1]).max() == pytest.approx(12.7, abs=0.05)
    assert result.feed[-1] == pytest.approx(1524.0)
    assert result.is_printing.all()


def test_inch_radius_arc_scales_radius():
    result = parse_gcode("G20\nM83\nG0 X0 Y0\nG3 X1 Y0 R0.5 E0.1")
    arc = result.seg[result.motion_code == 3]
    np.testing.assert_allclose(arc[-1, 1], [25.4, 0.0, 0.0], atol=1e-8)
    assert np.abs(arc[:, :, 1]).max() == pytest.approx(12.7, abs=0.05)


def test_all_principal_arc_planes_are_supported():
    xz = parse_gcode("G21\nG18\nM83\nG0 X0 Z0\nG2 X10 Z0 I5 K0 E1")
    yz = parse_gcode("G21\nG19\nM83\nG0 Y0 Z0\nG3 Y10 Z0 J5 K0 E1")
    np.testing.assert_allclose(xz.seg[-1, 1], [10.0, 0.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(yz.seg[-1, 1], [0.0, 10.0, 0.0], atol=1e-8)
    assert np.ptp(xz.seg[:, :, 2]) > 4.9
    assert np.ptp(yz.seg[:, :, 2]) > 4.9


def test_positive_extrusion_only_is_printing():
    result = parse_gcode(
        "G21\nM82\nG0 X0\nG1 X10 E1\nG1 X20\nG1 X30 E0.5\nG1 X40 E2"
    )
    assert result.is_printing.tolist() == [True, False, False, True]
    assert result.extrusion_delta.tolist() == pytest.approx([1.0, 0.0, -0.5, 1.5])


def test_relative_extrusion_retraction_and_unretraction_without_xyz():
    result = parse_gcode(
        "G21\nM83\nG1 X10 E1\nG1 E-0.8\nG0 X20\nG1 E0.8\nG1 X30 E1"
    )
    assert len(result.seg) == 3
    assert result.is_printing.tolist() == [True, False, True]
    assert result.extrusion_delta.tolist() == pytest.approx([1.0, 0.0, 1.0])


def test_mixed_units_and_extrusion_are_normalized():
    result = parse_gcode("G20\nM83\nG1 X1 E0.1 F10\nG21\nG1 X30 E1 F100")
    assert result.source_units == "mixed"
    assert result.extrusion_delta[0] == pytest.approx(2.54)
    assert result.extrusion_delta[1] == pytest.approx(1.0)
    assert result.feed.tolist() == pytest.approx([254.0, 100.0])


def test_g92_resets_absolute_extruder_without_fake_retraction():
    result = parse_gcode("G21\nM82\nG1 X10 E5\nG92 E0\nG1 X20 E1")
    assert result.extrusion_delta.tolist() == pytest.approx([5.0, 1.0])
    assert result.is_printing.all()


def test_absolute_arc_centres_are_unit_scaled():
    result = parse_gcode(
        "G20\nG90\nG90.1\nM83\nG0 X0 Y0\nG3 X1 Y0 I0.5 J0 E0.1"
    )
    arc = result.seg[result.motion_code == 3]
    np.testing.assert_allclose(arc[-1, 1], [25.4, 0.0, 0.0], atol=1e-8)
    assert np.abs(arc[:, :, 1]).max() == pytest.approx(12.7, abs=0.05)


def test_parenthesized_and_semicolon_comments_are_ignored():
    result = parse_gcode("(setup) G21\nM83\nG1 X10 E1 ; printed line")
    assert len(result.seg) == 1
    assert result.is_printing[0]
