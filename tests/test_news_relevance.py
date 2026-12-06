import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from news_relevance import alias_from_name, is_relevant


@pytest.mark.parametrize("name,expected", [
    ("Apple Inc.", "Apple"),
    ("Tesla, Inc.", "Tesla"),
    ("NVIDIA Corporation", "NVIDIA"),
    ("Microsoft Corporation", "Microsoft"),
    ("Advanced Micro Devices, Inc.", "Advanced Micro Devices"),
    (None, None),
    ("Co", None),
])
def test_alias_from_name(name, expected):
    assert alias_from_name(name) == expected


def test_stock_requires_symbol_or_alias():
    assert is_relevant("AAPL", "STOCK", "Apple's new iPhone Duo", "", ["Apple"])
    assert is_relevant("AAPL", "STOCK", "AAPL stock jumps", "")
    assert is_relevant("AAPL", "STOCK", "Why $AAPL is rising", "")
    assert not is_relevant("AAPL", "STOCK", "Why SpaceX Stockholders Won't Like a Tesla Merger", "", ["Apple"])
    assert not is_relevant("AAPL", "STOCK", "Cloudflare CEO tweet nukes Bitcoin", "", ["Apple"])


def test_symbol_must_be_whole_word():
    assert not is_relevant("AMD", "STOCK", "Hamdan opens new store", "")
    assert is_relevant("AMD", "STOCK", "AMD earnings beat", "")


def test_short_symbols_need_dollar_or_alias():
    assert not is_relevant("F", "STOCK", "F-35 deliveries delayed", "", [])
    assert is_relevant("F", "STOCK", "Why $F stock fell", "")
    assert is_relevant("F", "STOCK", "Ford recalls trucks", "", ["Ford Motor"[:4]])


def test_alias_in_summary_counts():
    assert is_relevant("TSLA", "STOCK", "EV maker recalls cars", "Tesla said Tuesday", ["Tesla"])


@pytest.mark.parametrize("atype", ["SECTOR_ETF", "COMMODITY", "LEVERAGED"])
def test_non_stock_types_are_not_filtered(atype):
    assert is_relevant("XLE", atype, "Sector Update: Energy Stocks Decline", "")
