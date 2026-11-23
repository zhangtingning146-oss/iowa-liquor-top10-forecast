from src.config import FORECAST_ORIGIN, SALES_SOURCES, TARGET_CATEGORY


def test_scope_is_frozen() -> None:
    assert TARGET_CATEGORY == "1022200"
    assert FORECAST_ORIGIN == "2026-10-31"
    assert list(SALES_SOURCES) == [2022, 2023, 2024, 2025, 2026]
    assert sum(source.expected_rows for source in SALES_SOURCES.values()) == 12_315_481

