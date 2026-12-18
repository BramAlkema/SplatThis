"""No-extra-dependency EPUB 3 packaging for SplatThis SVG artwork.

The package structure follows the proven BookCrafter export shape: explicit
metadata, EPUB 3 navigation, an EPUB 2 NCX compatibility document, a linear
spine, and a standards-compliant ZIP container.  The writer itself is an MIT
implementation and does not copy BookCrafter's AGPL-derived EbookLib fork.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from .storage import atomic_output_path, read_svg_bytes

_EPUB_MIMETYPE = b"application/epub+zip"
_MODIFIED_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SVG_NAMESPACE = "http://www.w3.org/2000/svg"


def _publication_time(modified: str | None) -> str:
    if modified is None:
        epoch = os.environ.get("SOURCE_DATE_EPOCH")
        moment = (
            datetime.fromtimestamp(int(epoch), timezone.utc)
            if epoch is not None
            else datetime.now(timezone.utc)
        )
        return moment.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not _MODIFIED_PATTERN.fullmatch(modified):
        raise ValueError(
            "modified must use the EPUB timestamp form YYYY-MM-DDTHH:MM:SSZ"
        )
    return modified


def _validate_svg(svg: bytes) -> ElementTree.Element:
    uppercase = svg.upper()
    if b"<!DOCTYPE" in uppercase or b"<!ENTITY" in uppercase:
        raise ValueError("EPUB artwork may not contain a DTD or entity declaration")
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as error:
        raise ValueError(f"invalid SVG: {error}") from error
    if root.tag != f"{{{_SVG_NAMESPACE}}}svg":
        raise ValueError("EPUB artwork must be an SVG document")
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1].lower() == "script":
            raise ValueError("EPUB artwork must be script-free")
        for attribute, value in element.attrib.items():
            if attribute.rsplit("}", 1)[-1].lower() != "href":
                continue
            if value and not value.startswith(("#", "data:")):
                raise ValueError(f"EPUB artwork has an external reference: {value}")
    return root


def _svg_length(value: str | None) -> float | None:
    if value is None:
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*", value)
    return float(match.group(1)) if match else None


def _svg_size(root: ElementTree.Element) -> tuple[int, int]:
    width = _svg_length(root.get("width"))
    height = _svg_length(root.get("height"))
    if width is None or height is None:
        view_box = root.get("viewBox", "").replace(",", " ").split()
        if len(view_box) == 4:
            width = _svg_length(view_box[2])
            height = _svg_length(view_box[3])
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError("SVG needs positive width/height or a four-number viewBox")
    return max(1, round(width)), max(1, round(height))


def _page_css(hover_probe: bool) -> bytes:
    probe = ""
    if hover_probe:
        probe = """
.stage[data-hover-probe] .artwork {
  transition: transform 220ms ease-out;
  transform-origin: 50% 50%;
}
.stage[data-hover-probe]:hover .artwork,
.stage[data-hover-probe]:active .artwork {
  transform: translate3d(0, -1.2%, 0) scale(1.025);
}
@media (prefers-reduced-motion: reduce) {
  .stage[data-hover-probe] .artwork { transition: none; }
}
"""
    return (
        """html, body {
  height: 100%;
  margin: 0;
  overflow: hidden;
  padding: 0;
  width: 100%;
}
.stage {
  align-items: center;
  display: flex;
  height: 100%;
  justify-content: center;
  overflow: hidden;
  width: 100%;
}
.artwork {
  display: block;
  height: 100%;
  object-fit: contain;
  width: 100%;
}
.cover-stage {
  height: 100%;
  overflow: hidden;
  position: relative;
  width: 100%;
}
.cover-artwork {
  display: block;
  height: 100%;
  object-fit: cover;
  width: 100%;
}
.cover-copy {
  background: rgba(17, 24, 39, 0.78);
  bottom: 0;
  box-sizing: border-box;
  color: #ffffff;
  left: 0;
  padding: 7% 9% 8%;
  position: absolute;
  width: 100%;
}
.cover-title {
  font-family: sans-serif;
  font-size: 8vw;
  line-height: 1.05;
  margin: 0;
}
.cover-subtitle {
  color: #dbeafe;
  font-family: sans-serif;
  font-size: 3.5vw;
  letter-spacing: 0.08em;
  margin: 0.7em 0 0;
}
"""
        + probe
    ).encode("utf-8")


def _documents(
    svg: bytes,
    cover_png: bytes,
    width: int,
    height: int,
    title: str,
    subtitle: str,
    language: str,
    modified: str,
    hover_probe: bool,
) -> dict[str, bytes]:
    safe_title = escape(title)
    safe_subtitle = escape(subtitle)
    safe_language = escape(language, quote=True)
    identity = b"\0".join(
        (svg, cover_png, title.encode("utf-8"), subtitle.encode("utf-8"))
    )
    digest = hashlib.sha256(identity).hexdigest()
    identifier = f"urn:splatthis:sha256:{digest}"
    probe = ' data-hover-probe="whole-artwork"' if hover_probe else ""
    container = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="EPUB/package.opf"
     media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""
    package = f"""<?xml version="1.0" encoding="UTF-8"?>
<package version="3.0" unique-identifier="pub-id"
 xmlns="http://www.idpf.org/2007/opf"
 prefix="rendition: http://www.idpf.org/vocab/rendition/#">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="pub-id">{identifier}</dc:identifier>
    <dc:title>{safe_title}</dc:title>
    <dc:language>{safe_language}</dc:language>
    <meta property="dcterms:modified">{modified}</meta>
    <meta property="rendition:layout">pre-paginated</meta>
    <meta property="rendition:orientation">auto</meta>
    <meta property="rendition:spread">none</meta>
  </metadata>
  <manifest>
    <item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>
    <item id="page" href="page.xhtml" media-type="application/xhtml+xml"/>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml"
     properties="nav"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="css" href="styles/page.css" media-type="text/css"/>
    <item id="cover-image" href="images/cover.png" media-type="image/png"
     properties="cover-image"/>
    <item id="artwork" href="images/artwork.svg" media-type="image/svg+xml"/>
  </manifest>
  <spine toc="ncx" page-progression-direction="ltr">
    <itemref idref="cover"/>
    <itemref idref="page"/>
  </spine>
</package>
"""
    page = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"
 xmlns:epub="http://www.idpf.org/2007/ops" lang="{safe_language}"
 xml:lang="{safe_language}">
<head>
  <title>{safe_title}</title>
  <meta name="viewport" content="width={width}, height={height}"/>
  <link rel="stylesheet" type="text/css" href="styles/page.css"/>
</head>
<body>
  <main class="stage"{probe}>
    <img class="artwork" src="images/artwork.svg" alt="{safe_title}"/>
  </main>
</body>
</html>
"""
    cover_page = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"
 xmlns:epub="http://www.idpf.org/2007/ops" lang="{safe_language}"
 xml:lang="{safe_language}">
<head>
  <title>{safe_title}</title>
  <meta name="viewport" content="width={width}, height={height}"/>
  <link rel="stylesheet" type="text/css" href="styles/page.css"/>
</head>
<body>
  <main class="cover-stage" epub:type="cover">
    <img class="cover-artwork" src="images/cover.png" alt=""/>
    <div class="cover-copy">
      <h1 class="cover-title">{safe_title}</h1>
      <p class="cover-subtitle">{safe_subtitle}</p>
    </div>
  </main>
</body>
</html>
"""
    nav = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"
 xmlns:epub="http://www.idpf.org/2007/ops" lang="{safe_language}"
 xml:lang="{safe_language}">
<head><title>Contents</title></head>
<body><nav epub:type="toc" id="toc"><h1>Contents</h1>
<ol><li><a href="page.xhtml">{safe_title}</a></li></ol>
</nav>
<nav epub:type="landmarks" hidden="hidden"><h2>Landmarks</h2><ol>
<li><a epub:type="cover" href="cover.xhtml">Cover</a></li>
<li><a epub:type="bodymatter" href="page.xhtml">Artwork</a></li>
</ol></nav></body>
</html>
"""
    ncx = f"""<?xml version="1.0" encoding="UTF-8"?>
<ncx version="2005-1" xmlns="http://www.daisy.org/z3986/2005/ncx/">
  <head><meta name="dtb:uid" content="{identifier}"/></head>
  <docTitle><text>{safe_title}</text></docTitle>
  <navMap><navPoint id="page" playOrder="1">
    <navLabel><text>{safe_title}</text></navLabel><content src="page.xhtml"/>
  </navPoint></navMap>
</ncx>
"""
    return {
        "META-INF/container.xml": container.encode("utf-8"),
        "EPUB/package.opf": package.encode("utf-8"),
        "EPUB/nav.xhtml": nav.encode("utf-8"),
        "EPUB/toc.ncx": ncx.encode("utf-8"),
        "EPUB/cover.xhtml": cover_page.encode("utf-8"),
        "EPUB/page.xhtml": page.encode("utf-8"),
        "EPUB/styles/page.css": _page_css(hover_probe),
        "EPUB/images/cover.png": cover_png,
        "EPUB/images/artwork.svg": svg,
    }


def _cover_png(source: bytes, width: int, height: int) -> bytes:
    """Normalize cover artwork to an RGB PNG at the EPUB viewport size."""
    from PIL import Image, ImageOps

    with Image.open(BytesIO(source)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        if image.size != (width, height):
            image = ImageOps.fit(
                image,
                (width, height),
                method=Image.Resampling.LANCZOS,
            )
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _splat_cover_png(
    splats: list[object],
    width: int,
    height: int,
    background_linear_rgb: object | None,
) -> bytes:
    """Render a fitted population once for Apple-compatible cover artwork."""
    import numpy as np
    from PIL import Image

    from .io import linear_to_srgb
    from .preview import render_splats_numpy

    rendered = render_splats_numpy(
        splats,
        width,
        height,
        background_linear_rgb=background_linear_rgb,
    )
    pixels = np.round(linear_to_srgb(rendered) * 255.0).astype(np.uint8)
    output = BytesIO()
    Image.fromarray(pixels, mode="RGB").save(output, format="PNG", optimize=True)
    return output.getvalue()


def _write_entry(
    archive: ZipFile,
    name: str,
    content: bytes,
    compression: int = ZIP_DEFLATED,
) -> None:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = compression
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content, compresslevel=9)


def write_svg_epub(
    svg_content: str | bytes,
    width: int,
    height: int,
    output_path: str | Path,
    *,
    cover_png: bytes,
    title: str | None = None,
    subtitle: str = "A SplatThis EPUB",
    language: str = "en",
    modified: str | None = None,
    hover_probe: bool = False,
) -> Path:
    """Package one script-free, self-contained SVG as a fixed-layout EPUB."""
    if width <= 0 or height <= 0:
        raise ValueError("EPUB dimensions must be positive")
    svg = svg_content.encode("utf-8") if isinstance(svg_content, str) else svg_content
    _validate_svg(svg)
    normalized_cover = _cover_png(cover_png, width, height)
    target = Path(output_path)
    book_title = title or target.stem.replace("_", " ").replace("-", " ").title()
    if not book_title.strip():
        raise ValueError("EPUB title must not be empty")
    publication_time = _publication_time(modified)
    documents = _documents(
        svg,
        normalized_cover,
        width,
        height,
        book_title,
        subtitle,
        language,
        publication_time,
        hover_probe,
    )
    with atomic_output_path(target) as temporary:
        with ZipFile(temporary, "w") as archive:
            _write_entry(archive, "mimetype", _EPUB_MIMETYPE, ZIP_STORED)
            for name, content in documents.items():
                _write_entry(archive, name, content)
    return target


def save_svg_file_as_epub(
    svg_path: str | Path,
    output_path: str | Path,
    *,
    cover_image_path: str | Path,
    **options: object,
) -> Path:
    """Wrap an existing SplatThis SVG in a fixed-layout EPUB package."""
    svg = read_svg_bytes(svg_path)
    root = _validate_svg(svg)
    width, height = _svg_size(root)
    cover = Path(cover_image_path).read_bytes()
    return write_svg_epub(
        svg,
        width,
        height,
        output_path,
        cover_png=cover,
        **options,
    )


def save_epub_with_splats(
    splats: list[object],
    width: int,
    height: int,
    output_path: str | Path,
    *,
    k_sigma: float = 2.5,
    background_linear_rgb: object | None = None,
    embed_population: bool = False,
    svg_compact: bool = False,
    **options: object,
) -> Path:
    """Generate the normal SplatThis SVG and package it directly as EPUB."""
    from .io import generate_svg_content

    svg = generate_svg_content(
        splats,
        width,
        height,
        k_sigma=k_sigma,
        background_linear_rgb=background_linear_rgb,
        embed_population=embed_population,
        svg_compact=svg_compact,
    )
    cover = _splat_cover_png(splats, width, height, background_linear_rgb)
    return write_svg_epub(
        svg,
        width,
        height,
        output_path,
        cover_png=cover,
        **options,
    )
