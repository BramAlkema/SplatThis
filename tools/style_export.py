"""Experimental shared ellipse styles for SVGZ, CSS, EPUB and native slides."""

import argparse
import gzip
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from splatthis import fast, learned

if __package__:
    from . import ellipse_styles, joint_svgz, reuse_svgz
else:
    import ellipse_styles
    import joint_svgz
    import reuse_svgz

# Match only our own scriptless compact CSS export. Position and mask stay on
# the element. The two remaining groups can be shared as individual classes.
ELEMENT = re.compile(
    r'<i class="splat (m\d+)" style="(left:[^;]+;top:[^;]+);'
    r'(--w:[^;]+;--h:[^;]+;--r:[^;]+);(color:#[0-9a-f]{6})"></i>'
)


def factor_css(html):
    """Replace repeats only when class declarations cost fewer raw bytes."""
    rows = ELEMENT.findall(html)
    if (
        not rows
        or len(rows) != html.count('<i class="splat ')
        or html.count("</style>") != 1
    ):
        raise ValueError("Unexpected compact CSS structure")
    rules = {}
    for col, prefix in [(2, "g"), (3, "p")]:
        counts = Counter(r[col] for r in rows)
        for i, (value, n) in enumerate(counts.most_common()):
            key = prefix + str(i)
            if n * (len(value) - len(key)) > len(key) + len(value) + 3:
                rules[value] = key

    def rewrite(m):
        mask, pos, *values = m.groups()
        classes = ["splat", mask]
        inline = [pos]
        for value in values:
            if value in rules:
                classes.append(rules[value])
            else:
                inline.append(value)
        return f'<i class="{" ".join(classes)}" style="{";".join(inline)}"></i>'

    css = "".join(f".{key}{{{value}}}" for value, key in rules.items())
    return ELEMENT.sub(rewrite, html).replace("</style>", css + "</style>")


def linked_svg(svg):
    """Share repeated styles via SVG 2 references, keeping positions in place."""
    # The zero-strength control writes paint first. Normalize the attribute
    # order without changing any coordinates or the order of the elements.
    svg = ellipse_styles.paint_last(svg)
    pattern = re.compile(
        rb'<ellipse rx="1" ry="1" transform="translate\((\S+) ([^)]+)\)([^"]+)" (fill="#[a-f0-9]+" mask="url\(#m\d+\)")/>'
    )
    rows = pattern.findall(svg)
    if not rows or len(rows) != svg.count(b"<ellipse ") or svg.count(b"</defs>") != 1:
        raise ValueError("Unexpected compact SVG structure")
    counts = Counter((geo, paint) for _, _, geo, paint in rows)
    refs = {
        key: str(i).encode() for i, (key, n) in enumerate(counts.most_common()) if n > 1
    }
    defs = b"".join(
        b'<ellipse id="s'
        + name
        + b'" rx="1" ry="1" transform="'
        + geo
        + b'" '
        + paint
        + b"/>"
        for (geo, paint), name in refs.items()
    )

    def change(m):
        x, y, geo, paint = m.groups()
        name = refs.get((geo, paint))
        if not name:
            return m[0]
        return b'<use href="#s' + name + b'" x="' + x + b'" y="' + y + b'"/>'

    return pattern.sub(change, svg).replace(b"</defs>", defs + b"</defs>", 1)


def export_formats(dest, src, rows, svg):
    from splatthis.browser_export import generate_css_splat_html
    from splatthis.epub_export import write_svg_epub
    from splatthis.pptx_export import save_pptx_with_splats

    shapes = fast.on_canvas(joint_svgz.splats(rows), src.grid, src.canvas)
    inline = generate_css_splat_html(
        shapes, *src.canvas, background_linear_rgb=src.background, compact=True
    )
    html = factor_css(inline)
    (dest / "drawing.html").write_text(html, encoding="utf-8")
    for target in ("powerpoint", "eurooffice"):
        save_pptx_with_splats(
            shapes,
            *src.canvas,
            str(dest / f"{target}.pptx"),
            background_linear_rgb=src.background,
            target=target,
        )
    rendered = subprocess.run(
        ["rsvg-convert", "--format=png"],
        input=svg,
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    book = write_svg_epub(
        svg,
        *src.canvas,
        dest / "drawing.epub",
        cover_png=rendered.stdout,
        title="SplatThis",
    )
    with ZipFile(book) as z:
        (page,) = [f for f in z.infolist() if f.filename.endswith(".svg")]
        (cover,) = [f for f in z.infolist() if f.filename.endswith(".png")]
        if z.read(page) != svg:
            raise ValueError("EPUB page mismatch")
    return dict(
        inline_html_bytes=len(inline.encode()),
        inline_html_gzip=len(gzip.compress(inline.encode(), mtime=0)),
        html_gzip=len(gzip.compress(html.encode(), mtime=0)),
        epub_svg_bytes=page.compress_size,
        epub_cover_bytes=cover.compress_size,
    )


def convert(
    path,
    output,
    joint,
    reuse,
    model,
    count,
    limit,
    strength=ellipse_styles.STRENGTH,
    all_formats=False,
    backend="auto",
):
    if output.exists():
        raise ValueError("Choose a new output directory")
    level = joint_svgz.budget(limit, count)
    src = joint_svgz.Source.load(path)
    actual, predict = learned.batched_predictor(backend)
    p, scores, x = joint_svgz.candidates(src, joint, count, level, predict=predict)
    q = reuse_svgz.share(reuse, p, scores, x, predict=predict)
    z = ellipse_styles.assign(model, p, q, x, scores, strength, predict=predict)
    scene = reuse_svgz.compact(src, z)
    if strength:
        ellipse_styles.group_attributes(scene)
    packed, n = scene.fit(scores, limit)
    keep = np.sort(np.argsort(-scores, kind="stable")[:n])
    svg = gzip.decompress(packed)
    info = dict(
        candidates=len(p),
        kept=n,
        limit=limit,
        strength=strength,
        requested_network_backend=backend,
        network_backend=actual,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "exports"
        dest.mkdir()
        (dest / "drawing.svgz").write_bytes(packed)
        (dest / "drawing.svg").write_bytes(svg)
        linked = linked_svg(svg)
        (dest / "linked.svg").write_bytes(linked)
        info.update(
            shared_definitions=linked.count(b'<ellipse id="s'),
            linked_instances=linked.count(b"<use "),
        )
        if all_formats:
            info.update(export_formats(dest, src, z[keep], svg))
        info["bytes"] = {
            file.name: file.stat().st_size for file in sorted(dest.iterdir())
        }
        (dest / "report.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        dest.rename(output)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="New directory"
    )
    for name in ("joint", "reuse", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--splats", type=int, default=640)
    parser.add_argument(
        "--max-bytes", type=int, required=True, help="Ceiling on SVGZ only"
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=ellipse_styles.STRENGTH,
        help="Zero reproduces the previous SVGZ encoder",
    )
    parser.add_argument(
        "--all-formats",
        action="store_true",
        help="Also export CSS, PPTX and EPUB (requires rsvg-convert)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "numpy", "mlx"),
        default="auto",
        help="Batched network inference. Auto uses an available M5 GPU.",
    )
    args = parser.parse_args()
    try:
        info = convert(
            args.source,
            args.output,
            joint_svgz.load_model(args.joint),
            reuse_svgz.load_model(args.reuse),
            ellipse_styles.load_model(args.model),
            args.splats,
            args.max_bytes,
            args.strength,
            args.all_formats,
            args.backend,
        )
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
        parser.error(str(err))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
