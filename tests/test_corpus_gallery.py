"""The corpus study must match its assets and provenance ledgers."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GENERATOR = REPO / "tools" / "build_corpus_gallery.py"


def test_pages_root_opens_the_corpus_study() -> None:
    html = (REPO / "docs" / "index.html").read_text(encoding="utf-8")

    assert 'content="0; url=corpus/"' in html
    assert 'href="corpus/"' in html


def test_original_gallery_matches_assets_and_ledgers() -> None:
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"{result.stdout}{result.stderr}\n"
        "Regenerate with: python tools/build_corpus_gallery.py"
    )


def test_original_gallery_exposes_study_design_and_validity_limits() -> None:
    archived = (REPO / "docs" / "corpus" / "0.3.2.html").read_bytes()
    # Keep the original v0.3.2 study intact when updating the fast gallery.
    assert hashlib.sha256(archived).hexdigest() == (
        "1df7a9fdadb69c4ef66e44a05e38017d7d6a7857acb214879f6b0a02ce5d0598"
    )
    html = archived.decode("utf-8")

    for section in (
        "Abstract",
        "Research question",
        "Experimental design",
        "Results",
        "Limitations and validity",
        "Qualitative artifact appendix",
    ):
        assert section in html
    assert "Median LPIPS" in html
    assert "p90 LPIPS" in html
    assert "confidence intervals or hypothesis tests" in html
    assert "not one synchronized experimental run" in html


def test_fast_gallery_matches_all_exports_and_measurements() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "tools" / "build_fast_gallery.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fast_gallery_offers_all_comparisons_and_links_to_original_study() -> None:
    html = (REPO / "docs" / "corpus" / "index.html").read_text(encoding="utf-8")
    for pair in ("500,2000", "0,500", "0,2000"):
        assert f'data-pair="{pair}"' in html
    assert 'href="0.3.2.html"' in html
    assert 'href="fast/measurements.json"' in html
    assert "NumPy previews" in html
    assert "fit once" in html
