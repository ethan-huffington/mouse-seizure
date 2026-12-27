"""Feature 009: the write-up pages and their generator's pure parts."""

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from mouse_seizure import config, writeup
from mouse_seizure.scoring import false_alarm_events, score_recording

DOCS = config.ROOT / "docs"
needs_pages = pytest.mark.skipif(
    not all((DOCS / f"{n}.html").exists() for n in writeup.PAGES),
    reason="the write-up pages are kept locally, not in the repository",
)


# --- markers -------------------------------------------------------------------------


PAGE = """<p>a</p>
  <!-- block:one -->
  <p class="pending">pending</p>
  <!-- /block:one -->
<p>b</p>
  <!-- block:two -->
old
  <!-- /block:two -->
"""


def test_block_names_in_order() -> None:
    assert writeup.block_names(PAGE) == ["one", "two"]


def test_block_names_unclosed() -> None:
    with pytest.raises(ValueError):
        writeup.block_names("<!-- block:x -->\nx\n")


def test_replace_block_only_touches_its_block() -> None:
    out = writeup.replace_block(PAGE, "two", "  new")
    assert "  new\n  <!-- /block:two -->" in out
    assert out.replace("  new", "old") == PAGE
    assert writeup.replace_block(out, "two", "  new") == out


def test_replace_block_missing() -> None:
    with pytest.raises(KeyError):
        writeup.replace_block(PAGE, "three", "x")


# --- formatting ----------------------------------------------------------------------


def test_fmt() -> None:
    assert writeup.fmt(0.95764, 3) == "0.958"
    assert writeup.fmt(-0.00001, 3) == "0.000"
    assert writeup.fmt(math.nan, 2) == "–"
    assert writeup.fmt(23.938, 1) == "23.9"


def test_p_text() -> None:
    assert writeup.p_text(0.001953) == "p = 0.002"
    assert "inside the noise" in writeup.p_text(0.2422)
    assert "inside the noise" not in writeup.p_text(0.0488)
    assert writeup.p_text(0.0004) == "p &lt; 0.001"


# --- excerpt rules -------------------------------------------------------------------


def test_lower_median_animal() -> None:
    values = {f"test_M{i}": v for i, v in enumerate([5, 1, 9, 3, 7, 2, 8, 4, 6, 10])}
    # sorted: 1 2 3 4 5 ...; position ceil(10/2) = 5 -> value 5 -> test_M0
    assert writeup.lower_median_animal(values) == "test_M0"
    assert writeup.lower_median_animal({"a": 1.0, "b": 1.0, "c": 2.0}) == "b"


def test_test_excerpt_start() -> None:
    ref = np.array([[30.0, 35.0], [130.0, 134.0]])
    fa = np.array([[100.0, 103.0], [150.0, 152.0]])
    # minute 0 has an annotated event but no false alarm; minute 1 (60-120) has a false
    # alarm but no annotation; minute 2 (120-180) has both
    assert writeup.split_excerpt_start(ref, fa, 600.0) == 120.0


def test_test_excerpt_start_none() -> None:
    with pytest.raises(ValueError):
        writeup.split_excerpt_start(np.array([[30.0, 35.0]]), np.empty((0, 2)), 600.0)


def test_formation_excerpt_start() -> None:
    ref = np.array([[10.0, 15.0], [70.0, 75.0], [130.0, 135.0]])

    def prov(a, b):
        return 2 if a >= 60 else 1

    def frozen(a, b):
        return 1

    assert writeup.formation_excerpt_start(ref, prov, frozen, 600.0) == 60.0
    with pytest.raises(ValueError):
        writeup.formation_excerpt_start(ref, frozen, frozen, 600.0)


def test_envelope() -> None:
    x = np.arange(10.0)
    lo, hi = writeup.envelope(x, 5)
    assert lo.tolist() == [0, 2, 4, 6, 8]
    assert hi.tolist() == [1, 3, 5, 7, 9]


# --- false alarms --------------------------------------------------------------------


def test_false_alarm_events_match_score() -> None:
    ref = np.array([[10.0, 14.0], [40.0, 44.0], [80.0, 83.0]])
    pred = np.array([[10.2, 13.0], [25.0, 27.0], [60.0, 61.5], [80.5, 82.0]])
    fa = false_alarm_events(ref, pred, 120.0)
    assert len(fa) == score_recording(ref, pred, 120.0).fp == 2
    assert fa[:, 0].tolist() == [25.0, 60.0]


# --- run IDs -------------------------------------------------------------------------


def test_cited_run_ids() -> None:
    html = (
        "run 26b2f6522e6149a38d6b2949080aee41 and <code>e589f998…</code>, "
        "hash <code>ca2ff05bb54e…</code>, sha "
        "ca2ff05bb54ef2c2c03dd96d6e70975d84e7dca0396a4d051793014c9f5c79e2"
    )
    assert writeup.cited_run_ids(html) == {
        "26b2f6522e6149a38d6b2949080aee41",
        "e589f998",
    }


def test_standalone_svg_inlines_colours() -> None:
    svg = writeup.Svg(100, 50, "a & b")
    svg.text(10, 20, "U-Net", fill="var(--signal)")
    svg.circle(5, 5, 2, "var(--ember)")
    out = writeup.standalone(svg)
    assert out.startswith(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"'
    )
    assert "var(" not in out
    assert writeup.LIGHT["--signal"] in out and writeup.LIGHT["--ember"] in out
    assert 'aria-label="a &amp; b"' in out


# --- page checks ---------------------------------------------------------------------


@needs_pages
@pytest.mark.parametrize("name", writeup.PAGES)
def test_real_pages_pass(name: str) -> None:
    assert writeup.check_page(DOCS / f"{name}.html", config.ROOT) == []


def _copy_docs(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    shutil.copytree(DOCS, root / "docs")
    for extra in ("specs", ".specify"):
        (root / extra).mkdir()
    for path in writeup.linked_repo_files(DOCS, config.ROOT):
        dst = root / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(config.ROOT / path, dst)
    return root


FAULTS = {
    "broken link": ('href="pipeline.html"', 'href="missing.html"'),
    "stylesheet": ('<link rel="stylesheet" href="style.css">', ""),
    "placeholder": (
        "<!-- /block:headline -->",
        '<p class="pending">pending</p>\n<!-- /block:headline -->',
    ),
    "forbidden word": ("</footer>", "<p>one training epoch</p></footer>"),
}


@needs_pages
@pytest.mark.parametrize("fault", FAULTS)
def test_planted_faults_fail(tmp_path: Path, fault: str) -> None:
    root = _copy_docs(tmp_path)
    page = root / "docs" / "index.html"
    old, new = FAULTS[fault]
    html = page.read_text()
    assert old in html
    page.write_text(html.replace(old, new, 1))
    assert writeup.check_page(page, root) != []


@needs_pages
def test_test_split_blocks_hold_no_burden(tmp_path: Path) -> None:
    root = _copy_docs(tmp_path)
    page = root / "docs" / "results.html"
    html = page.read_text()
    page.write_text(
        html.replace(
            "<!-- /block:comparisons-test -->",
            "<td>burden</td>\n<!-- /block:comparisons-test -->",
        )
    )
    assert any("burden" in p for p in writeup.check_page(page, root))
