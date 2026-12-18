"""Tests for check_roster_id_overlap() in tools/report_tools.py.

Needs pandas, openpyxl and rapidfuzz (report_tools imports them).
The check only runs with more than ROSTER_CHECK_MIN_SCANS (10) scans,
so most tests use a class of 12.
"""
import pandas as pd

from markshark.tools.report_tools import check_roster_id_overlap

IDS = [str(1001 + i) for i in range(12)]           # "1001" .. "1012"
LAST = [f"Last{i}" for i in range(12)]
FIRST = [f"First{i}" for i in range(12)]


def _roster(ids, last, first):
    return pd.DataFrame({"StudentID": ids, "LastName": last, "FirstName": first})


def test_good_roster_gives_no_warning():
    assert check_roster_id_overlap(IDS, _roster(IDS, LAST, FIRST)) is None


def test_scrambled_columns_warn_and_name_the_column():
    # Header says ID,last,first but the rows are last,first,ID.
    msg = check_roster_id_overlap(IDS, _roster(LAST, FIRST, IDS))
    assert msg is not None
    assert "0 of 12" in msg
    assert "first name" in msg


def test_small_class_is_not_checked():
    # 10 scans is not "more than 10", so no warning even with a bad roster.
    assert check_roster_id_overlap(IDS[:10], _roster(LAST, FIRST, IDS)) is None


def test_eleven_scans_is_checked():
    assert check_roster_id_overlap(IDS[:11], _roster(LAST, FIRST, IDS)) is not None


def test_non_numeric_ids_are_compared_as_text():
    ids = [f"A{i:03d}x" for i in range(12)]          # "A000x", leading zeros kept
    assert check_roster_id_overlap(ids, _roster(ids, LAST, FIRST)) is None


def test_a_few_misbubbled_ids_do_not_warn():
    ids = [str(i) for i in range(20)]
    roster = _roster(ids[:3], ["x"] * 3, ["y"] * 3)  # 3 of 20 = 15% >= 10%
    assert check_roster_id_overlap(ids, roster) is None


def test_blank_scanned_ids_are_ignored():
    roster = _roster(["1001"], ["Smith"], ["Ann"])
    assert check_roster_id_overlap([""] * 6 + ["nan"] * 6, roster) is None
