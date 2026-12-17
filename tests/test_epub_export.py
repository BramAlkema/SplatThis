import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest
from PIL import Image

from splatthis.epub_export import save_svg_file_as_epub, write_svg_epub

SIMPLE_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="16" height="12"
 viewBox="0 0 16 12">
  <rect width="16" height="12" fill="#63cdda"/>
</svg>
"""


def _cover_png() -> bytes:
    output = BytesIO()
    Image.new("RGB", (16, 12), "#63cdda").save(output, format="PNG")
    return output.getvalue()


def test_epub_is_fixed_layout_svg_with_optional_hover_probe(tmp_path):
    output = tmp_path / "splat.epub"
    write_svg_epub(
        SIMPLE_SVG,
        16,
        12,
        output,
        cover_png=_cover_png(),
        title="A & B",
        subtitle="Front-page test",
        modified="2026-09-02T00:00:00Z",
        hover_probe=True,
    )

    with ZipFile(output) as archive:
        names = archive.namelist()
        package = archive.read("EPUB/package.opf").decode("utf-8")
        page = archive.read("EPUB/page.xhtml").decode("utf-8")
        cover_page = archive.read("EPUB/cover.xhtml").decode("utf-8")
        cover_png = archive.read("EPUB/images/cover.png")
        css = archive.read("EPUB/styles/page.css").decode("utf-8")

        assert names[0] == "mimetype"
        assert archive.getinfo("mimetype").compress_type == ZIP_STORED
        assert archive.read("mimetype") == b"application/epub+zip"
        assert archive.read("EPUB/images/artwork.svg") == SIMPLE_SVG.encode()

    assert 'property="rendition:layout">pre-paginated' in package
    assert 'id="cover-image"' in package
    assert 'properties="cover-image"' in package
    assert package.index('<itemref idref="cover"/>') < package.index(
        '<itemref idref="page"/>'
    )
    assert 'epub:type="cover"' in cover_page
    assert "A &amp; B" in cover_page
    assert "Front-page test" in cover_page
    assert 'src="images/cover.png"' in cover_page
    with Image.open(BytesIO(cover_png)) as cover:
        assert cover.format == "PNG"
        assert cover.mode == "RGB"
        assert cover.size == (16, 12)
    assert '<meta name="viewport" content="width=16, height=12"/>' in page
    assert 'data-hover-probe="whole-artwork"' in page
    assert "translate3d" in css
    assert "<script" not in page


def test_epub_rejects_external_svg_resources(tmp_path):
    external = """<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1">
<image href="https://example.com/image.png"/></svg>"""

    with pytest.raises(ValueError, match="external reference"):
        write_svg_epub(
            external,
            1,
            1,
            tmp_path / "external.epub",
            cover_png=_cover_png(),
        )


def test_committed_chameleon_builds_and_passes_epubcheck_when_available(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    source = repo / "docs" / "corpus" / "svg" / "chameleon.svg"
    if not source.is_file():
        pytest.skip("the public corpus is not included in source distributions")
    output = tmp_path / "chameleon.epub"
    save_svg_file_as_epub(
        source,
        output,
        cover_image_path=repo / "docs" / "corpus" / "src" / "chameleon.png",
        title="Chameleon",
        subtitle="A SplatThis EPUB test",
        modified="2026-09-02T00:00:00Z",
        hover_probe=True,
    )

    with ZipFile(output) as archive:
        assert archive.read("EPUB/images/artwork.svg") == source.read_bytes()
        with Image.open(BytesIO(archive.read("EPUB/images/cover.png"))) as cover:
            assert cover.format == "PNG"
            assert cover.mode == "RGB"
            assert cover.size == (364, 384)

    checker = shutil.which("epubcheck")
    if checker is not None:
        completed = subprocess.run(
            [checker, str(output)], capture_output=True, text=True, check=False
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
