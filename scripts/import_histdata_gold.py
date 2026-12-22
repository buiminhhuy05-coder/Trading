"""Nhập dữ liệu XAUUSD từ HistData ASCII M1 vào market_data.

ĐỊNH DẠNG NGUỒN (HistData DAT_ASCII_XAUUSD_M1_YYYY.csv):
    YYYYMMDD HHMMSS;open;high;low;close;volume
    Phân tách bằng dấu chấm phẩy, KHÔNG có dòng header, volume luôn bằng 0.

MÚI GIỜ — ĐIỂM QUAN TRỌNG NHẤT:
    HistData ghi timestamp theo EST cố định (UTC-5), KHÔNG áp dụng giờ mùa hè.
    Vì vậy quy đổi sang UTC là cộng đúng 5 giờ quanh năm.

    Nếu diễn giải nhầm thành America/New_York có DST, một nửa năm sẽ lệch 1 giờ.
    Lệch đó không gây lỗi, chỉ âm thầm làm sai mọi phân tích theo phiên và làm
    nến bị gộp sai biên.

DỮ LIỆU SAU KHI NHẬP:
    - Nến M1 được resample lên timeframe đích bằng OHLC chuẩn.
    - Khoảng nghỉ hàng ngày (17:00-18:00 ET) và cuối tuần bị bỏ trống, không
      forward-fill. Không được bịa nến cho lúc thị trường đóng cửa.
    - volume để 0: HistData không cung cấp volume thật cho XAUUSD.

RESEARCH ONLY. Không đụng vào luồng realtime/paper.
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# HistData dùng EST cố định, không DST.
HISTDATA_UTC_OFFSET_HOURS = 5

RESAMPLE_RULE = {"5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}


def read_histdata(paths):
    frames = []
    for path in sorted(paths):
        frame = pd.read_csv(
            path, sep=";", header=None,
            names=["timestamp", "open_price", "high_price",
                   "low_price", "close_price", "volume"],
        )
        frames.append(frame)
        print(f"  đọc {os.path.basename(path)}: {len(frame)} dòng")

    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], format="%Y%m%d %H%M%S")

    # EST cố định -> UTC
    data["timestamp"] = (data["timestamp"]
                         + pd.Timedelta(hours=HISTDATA_UTC_OFFSET_HOURS))
    data["timestamp"] = data["timestamp"].dt.tz_localize("UTC")

    before = len(data)
    data = data.drop_duplicates(subset="timestamp", keep="first")
    data = data.sort_values("timestamp").reset_index(drop=True)
    if before != len(data):
        print(f"  bỏ {before - len(data)} timestamp trùng")

    return data.set_index("timestamp")


def validate(data):
    """Chặn dữ liệu hỏng trước khi ghi vào database."""
    problems = []

    if data[["open_price", "high_price", "low_price", "close_price"]].isna().any().any():
        problems.append("có giá trị NaN")

    high = data["high_price"]
    low = data["low_price"]
    top = data[["open_price", "close_price"]].max(axis=1)
    bottom = data[["open_price", "close_price"]].min(axis=1)
    violations = int(((high < low) | (high < top) | (low > bottom)).sum())
    if violations:
        problems.append(f"{violations} nến vi phạm quan hệ OHLC")

    if (data[["open_price", "high_price", "low_price", "close_price"]] <= 0).any().any():
        problems.append("có giá <= 0")

    if not data.index.is_monotonic_increasing:
        problems.append("timestamp chưa sắp xếp tăng dần")

    return problems


def resample(data, timeframe):
    rule = RESAMPLE_RULE[timeframe]
    bars = data.resample(rule, label="left", closed="left").agg({
        "open_price": "first",
        "high_price": "max",
        "low_price": "min",
        "close_price": "last",
    })
    # Bỏ khoảng thị trường đóng cửa. KHÔNG forward-fill.
    return bars.dropna(subset=["open_price", "close_price"])


def export_bars_csv(out_dir, symbol, timeframe, bars):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{symbol}_{timeframe}.csv")
    out_df = bars.reset_index()
    out_df["open_time"] = (out_df["timestamp"].dt.tz_localize(None) - pd.Timedelta(hours=HISTDATA_UTC_OFFSET_HOURS))
    out_df["volume"] = 0.0
    out_df[["open_time", "open_price", "high_price", "low_price", "close_price", "volume"]].to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="Chuyển đổi dữ liệu XAUUSD từ HistData sang CSV chuẩn")
    parser.add_argument("--path", required=True,
                        help="Thư mục hoặc glob tới file DAT_ASCII_*.csv")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--out-dir", default=os.path.join("data", "processed", "gold"),
                        help="Thư mục xuất CSV sau khi resample")
    parser.add_argument("--timeframes", nargs="+", default=["5m", "15m", "1h", "4h"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Chỉ kiểm tra, không ghi file")
    args = parser.parse_args()

    invalid = set(args.timeframes) - set(RESAMPLE_RULE)
    if invalid:
        raise SystemExit(f"Timeframe không hỗ trợ: {sorted(invalid)}")

    paths = (glob.glob(os.path.join(args.path, "*.csv"))
             if os.path.isdir(args.path) else glob.glob(args.path))
    if not paths:
        raise SystemExit(f"Không tìm thấy file CSV nào tại: {args.path}")

    print("Đọc dữ liệu nguồn:")
    data = read_histdata(paths)
    print(f"  tổng {len(data)} nến M1")
    print(f"  khoảng UTC: {data.index.min()} -> {data.index.max()}")

    problems = validate(data)
    if problems:
        raise SystemExit("DỮ LIỆU HỎNG, dừng lại:\n  - " + "\n  - ".join(problems))
    print("  kiểm tra toàn vẹn: OK")

    if args.dry_run:
        print("\n--dry-run: không ghi file. Số nến sau resample:")
        for timeframe in args.timeframes:
            print(f"  {timeframe}: {len(resample(data, timeframe))}")
        return

    for timeframe in args.timeframes:
        bars = resample(data, timeframe)
        out_path = export_bars_csv(args.out_dir, args.symbol, timeframe, bars)
        print(f"  {timeframe}: {len(bars)} nến -> {out_path}")

    print("\nHOÀN TẤT")


if __name__ == "__main__":
    main()
