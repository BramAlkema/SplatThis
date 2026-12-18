"""Lossless encoding, explicit approximations and representation limits."""

import base64
import gzip
import json
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from splatthis import (
    FittedScene,
    GaussianSplat,
    RawSplat,
    generate_css_email_message,
    load_population,
    save_svg,
)
from splatthis.browser_capture import read_svg_pixel_size
from splatthis.browser_export import _canvas_payload
from splatthis.cli import main
from splatthis.email_export import GMAIL_CLIP_BYTES
from splatthis.io import generate_svg_content

SOURCE = Path(__file__).parent / "assets/source.png"


def shape(i=0, alpha=0.875):
    return GaussianSplat.from_raw_splat(
        RawSplat(
            x=i + 2.25,
            y=5,
            sx=3,
            sy=1.5,
            theta=0.4,
            r=(i % 64) / 64,
            g=0.3,
            b=0.4,
            a=alpha,
            importance=i / 64,
        )
    )


def test_default_svg_reuses_only_identical_paints():
    shapes = [shape(0), shape(0), shape(1), shape(1, 0.8755)]
    root = ET.fromstring(generate_svg_content(shapes, 24, 16))
    elements = root.findall(".//{*}ellipse")
    assert [s.get("cx") for s in elements] == ["3.25", "3.25", "2.25", "2.25"]
    assert len({el.get("id") for el in elements}) == 4
    fills = [e.get("fill") for e in elements]
    assert fills[0] != fills[1] and fills[2] == fills[3]
    assert len(root.findall(".//{*}radialGradient")) == len(set(fills)) == 3
    assert not root.findall(".//{*}mask")


@pytest.mark.parametrize("compact", [False, True])
def test_svgz_is_reproducible_and_preserves_metadata(tmp_path, compact):
    shapes = [shape(i) for i in range(32)]
    dest = tmp_path / "a.SVGZ"
    save_svg(shapes, 48, 16, dest, embed_population=True, svg_compact=compact)
    data = dest.read_bytes()
    text = gzip.decompress(data).decode()
    assert text == generate_svg_content(
        shapes, 48, 16, embed_population=True, svg_compact=compact
    )
    assert read_svg_pixel_size(dest) == (48, 16)
    assert len(load_population(str(dest))) == 32
    assert "<script" not in text and "<image" not in text
    assert len(ET.fromstring(text).findall(".//{*}ellipse")) == 32
    if compact:
        assert text.count("<mask ") == 1
        assert 'maskUnits="userSpaceOnUse"' in text
        assert text.count('mask="url(') == 32 and "scale(" in text
    else:
        assert "stop:nth-child(8)" in text and "<mask " not in text
    copy = tmp_path / "b.svgz"
    save_svg(shapes, 48, 16, copy, embed_population=True, svg_compact=compact)
    assert data == copy.read_bytes()


def test_compact_cli_fit_and_saved_scene(tmp_path):
    run = tmp_path / "run"
    dest = tmp_path / "fit.svgz"
    assert (
        main(
            [
                str(SOURCE),
                "--svg-compact",
                "--preset",
                "instant",
                "--max-edge",
                "48",
                "--splats",
                "24",
                "--save-json",
                "--artifacts-dir",
                str(run),
                "-o",
                str(dest),
            ]
        )
        == 0
    )
    assert json.loads((run / "run_manifest.json").read_text())["config"]["svg_compact"]
    assert b"<mask " in gzip.decompress(dest.read_bytes())
    folder = tmp_path / "reexport"
    source = str(dest.with_suffix(".json"))
    assert (
        main(
            [
                source,
                "--format",
                "all",
                "--compact",
                "--embed-population",
                "-o",
                str(folder),
            ]
        )
        == 0
    )
    svg = (folder / "artwork.svg").read_bytes()
    assert b"<mask " in svg
    assert "color(srgb-linear" not in (folder / "artwork-css.html").read_text()
    with ZipFile(folder / "artwork.epub") as book:
        assert book.read("EPUB/images/artwork.svg") == svg
    for ext in ["svg", "epub", "pptx"]:
        assert len(load_population(str(folder / f"artwork.{ext}"))) == 24
    assert (
        main(
            [
                source,
                "--format",
                "pptx",
                "--svg-compact",
                "-o",
                str(tmp_path / "bad.pptx"),
            ]
        )
        == 1
    )
    assert main([source, "--format", "css", "-o", str(tmp_path / "bad.svgz")]) == 1
    assert not list(tmp_path.glob("bad.*"))


@pytest.mark.parametrize(
    "x,count,width,index_bytes", [(52, 40, 3, 1), (1892, 300, 4, 2)]
)
def test_canvas_signed_geometry_and_table_boundaries(x, count, width, index_bytes):
    rows = [
        [
            x + i / 10,
            -2.4123,
            5.25,
            0.875,
            -1.839765,
            1,
            128,
            255,
            [[0, i / 512], [1, 0]],
        ]
        for i in range(count)
    ]
    planes = [
        dict(name="back", depth=0, splats=rows[:12]),
        dict(name="front", depth=1, splats=rows[12:]),
    ]
    script = _canvas_payload(planes)
    assert f"const size={width}, indexSize={index_bytes}" in script
    data = base64.b64decode(re.search(r'atob\("([^"]+)"\)', script)[1])
    profiles, layout = json.JSONDecoder().raw_decode(script.split("layout]=", 1)[1])[0]
    assert layout == [["back", 0, 12], ["front", 1, count - 12]]
    assert len(data) == count * (width * 5 + 3 + index_bytes)
    pos = 0
    for row in rows:
        decoded = []
        for i in range(5):
            n = int.from_bytes(data[pos : pos + width], "little", signed=True)
            pos += width
            decoded.append(n / (10**6 if i == 4 else 10**4))
        decoded.extend(data[pos : pos + 3])
        pos += 3
        idx = int.from_bytes(data[pos : pos + index_bytes], "little")
        pos += index_bytes
        assert decoded == row[:8] and profiles[idx] == row[8]


def test_canvas_falls_back_to_numbers_without_wrapping():
    planes = [
        dict(
            name="scene",
            depth=0,
            splats=[[250000, 2, 10, 20, 0, 1, 2, 3, [[0, 0.5], [1, 0]]]] * 100,
        )
    ]
    assert json.loads(_canvas_payload(planes)) == planes


def test_email_guard_and_explicit_350_shapes():
    shapes = [shape(i % 32) for i in range(500)]
    for options, count in [({}, 285), ({"max_splats": 350}, 350)]:
        raw = generate_css_email_message(shapes, 48, 16, **options)
        message = BytesParser(policy=policy.default).parsebytes(raw)
        html = message.get_body(("html",)).get_content()
        assert len(html.encode()) < GMAIL_CLIP_BYTES
        assert html.count("radial-gradient(closest-side,") == count
        assert html.count("rgba(") == 6 * count
        assert (
            "<!--[if mso]>" in html
            and f"{count} Gaussian" in message.get_body(("plain",)).get_content()
        )
    with pytest.raises(ValueError, match="clipping"):
        generate_css_email_message(shapes, 48, 16, max_splats=500)


def test_json_and_deck_retain_shapes(tmp_path):
    scene = FittedScene([shape(i) for i in range(32)], 48, 16, np.zeros(3))
    scene.save(tmp_path / "scene.json")
    src = (tmp_path / "scene.json").read_bytes()
    assert b"\n " not in src and b'": ' not in src
    assert len(FittedScene.load(tmp_path / "scene.json").splats) == 32
    scene.export(tmp_path / "slide.pptx", "pptx", target="eurooffice")
    with ZipFile(tmp_path / "slide.pptx") as z:
        slide = z.read("ppt/slides/slide1.xml")
        assert b">\n  <" not in slide
        assert len(ET.fromstring(slide).findall(".//{*}gradFill")) == 32
