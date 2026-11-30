from datetime import date

import pytest

from earnings_signal.providers.wrds_prices import (convert_wrds_export, detect_format, load_eps_surprises,
                                                   match_surprise, write_prices)
from earnings_signal.providers.local import LocalCSVMarketDataProvider


def test_crsp_current_format_becomes_a_total_return_index(tmp_path):
    export = tmp_path / "crsp.csv"
    export.write_text(
        "PERMNO,DlyCalDt,Ticker,DlyPrc,DlyRet,DlyCumFacPr\n"
        "1,2025-01-02,NVDA,100,0.01,1\n"
        "1,2025-01-03,NVDA,-102,0.02,1\n"        # negative CRSP price = bid/ask midpoint
        "1,2025-01-06,NVDA,26,0.5,4\n"            # day of a 4-for-1 split; the return already accounts for it
        "2,2025-01-02,SPY,500,0.001,1\n"
        "2,2025-01-03,SPY,501,0.002,1\n",
        encoding="utf-8")
    result = convert_wrds_export(export, {"NVDA", "SPY"})
    nvda = [value for ticker, _, value in result["rows"] if ticker == "NVDA"]
    assert result["format"] == "crsp_ciz"
    assert nvda[0] == pytest.approx(100.0)
    assert nvda[1] / nvda[0] - 1 == pytest.approx(0.02) and nvda[2] / nvda[1] - 1 == pytest.approx(0.5)
    assert result["report"]["dates_missing_within_overlap"] == {}
    write_prices(result["rows"], tmp_path / "prices.csv")
    provider = LocalCSVMarketDataProvider(tmp_path / "prices.csv")   # the builders' reader accepts it
    assert provider.row_count == 5


def test_missing_returns_and_ambiguous_tickers_stop_the_conversion(tmp_path):
    gap = tmp_path / "gap.csv"
    gap.write_text("PERMNO,date,TICKER,PRC,RET,CFACPR\n1,20250102,NVDA,100,0.01,1\n"
                   "1,20250103,NVDA,101,C,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing daily return"):
        convert_wrds_export(gap)
    two = tmp_path / "two.csv"
    two.write_text("PERMNO,date,TICKER,PRC,RET,CFACPR\n1,20250102,ABC,10,0.01,1\n"
                   "2,20250103,ABC,11,0.02,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one security"):
        convert_wrds_export(two)


def test_compustat_and_session_gaps_are_reported(tmp_path):
    export = tmp_path / "secd.csv"
    export.write_text("gvkey,iid,datadate,tic,prccd,ajexdi,trfd\n"
                      "1,01,2025-01-02,NVDA,100,1,1.0\n1,01,2025-01-03,NVDA,110,1,1.0\n"
                      "2,01,2025-01-02,SPY,500,1,1.0\n2,01,2025-01-03,SPY,505,1,1.0\n"
                      "2,01,2025-01-06,SPY,510,1,1.0\n1,01,2025-01-07,NVDA,120,1,1.0\n"
                      "2,01,2025-01-07,SPY,511,1,1.0\n", encoding="utf-8")
    result = convert_wrds_export(export)
    assert result["format"] == "compustat_secd"
    assert result["report"]["dates_missing_within_overlap"] == {"NVDA": ["2025-01-06"]}
    with pytest.raises(ValueError, match="unrecognized WRDS export"):
        detect_format(["foo", "bar"])


def test_ibes_surprises_are_matched_to_the_nearest_announcement(tmp_path):
    ibes = tmp_path / "ibes.csv"
    ibes.write_text("TICKER,OFTIC,MEASURE,FISCALP,ANNDATS,ACTUAL,SURPMEAN\n"
                    "NVDA,NVDA,EPS,QTR,2025-11-19,1.30,1.25\n"
                    "NVDA,NVDA,EPS,ANN,2025-11-19,4.00,3.00\n"
                    "NVDA,NVDA,EPS,QTR,2025-08-27,1.05,1.01\n", encoding="utf-8")
    rows = load_eps_surprises(ibes)
    assert len(rows) == 2
    assert match_surprise(rows, "NVDA", date(2025, 11, 19)) == pytest.approx(0.04)
    assert match_surprise(rows, "NVDA", date(2025, 10, 1)) is None
