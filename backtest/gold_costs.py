"""Cost model cho vàng (XAUUSD) — dựa trên SPREAD tuyệt đối, không theo %.

VÌ SAO PHẢI TÁCH RIÊNG:
    backtest/fees_and_slippage.py là G2 semantics đã khoá cho crypto: phí tính
    theo PHẦN TRĂM giá trị lệnh (Binance thu 0.1% mỗi chiều). Không được sửa
    file đó — mọi kết quả nghiên cứu crypto đều dựa trên nó.

    Vàng ở broker CFD/forex hoàn toàn khác: KHÔNG có phí theo %, chỉ có spread
    tính bằng USD trên mỗi ounce, cộng swap qua đêm. Dùng nhầm mô hình crypto
    cho vàng sẽ thổi phồng chi phí lên khoảng 10-20 lần và cho kết luận sai.

SO SÁNH ĐỘ LỚN (giá vàng ~3000 USD):
    Crypto round-trip:  2 × (0.1% + 0.02%)           = 0.240%
    Vàng round-trip:    (0.30 USD spread) / 3000     = 0.010%
    -> vàng rẻ hơn khoảng 24 lần

CẢNH BÁO:
    Spread thật thay đổi theo phiên (giãn mạnh lúc tin tức và giờ giao thoa) và
    theo broker. Giá trị mặc định ở đây là mức bảo thủ cho tài khoản lẻ. Phải
    thay bằng spread thật của broker bạn trước khi tin kết quả.
"""


class GoldCosts:
    """Chi phí giao dịch vàng tính theo USD tuyệt đối trên mỗi ounce."""

    # Spread điển hình tài khoản lẻ, USD/ounce. Bảo thủ.
    DEFAULT_SPREAD_USD = 0.30

    # Trượt giá thêm ngoài spread, USD/ounce.
    DEFAULT_SLIPPAGE_USD = 0.10

    # Hoa hồng mỗi chiều (tài khoản ECN thu riêng), USD/ounce.
    DEFAULT_COMMISSION_USD = 0.0

    @staticmethod
    def round_trip_cost_usd(spread_usd=None, slippage_usd=None, commission_usd=None):
        """Tổng chi phí một vòng vào-ra, tính bằng USD/ounce.

        Spread trả một lần cho cả vòng (mua ở ask, bán ở bid).
        Slippage và commission tính cho cả hai chiều.
        """
        spread = GoldCosts.DEFAULT_SPREAD_USD if spread_usd is None else spread_usd
        slippage = (GoldCosts.DEFAULT_SLIPPAGE_USD if slippage_usd is None
                    else slippage_usd)
        commission = (GoldCosts.DEFAULT_COMMISSION_USD if commission_usd is None
                      else commission_usd)
        return float(spread) + 2.0 * float(slippage) + 2.0 * float(commission)

    @staticmethod
    def round_trip_cost_fraction(entry_price, **kwargs):
        """Chi phí vòng tròn quy về tỷ lệ trên giá vào lệnh.

        Đây là chỗ khác biệt cốt lõi với crypto: chi phí là hằng số USD, nên
        tỷ lệ phần trăm GIẢM khi giá vàng tăng. Ở giá 2000 chi phí nặng hơn ở
        giá 4000 với cùng một biên độ USD.
        """
        entry_price = float(entry_price)
        if entry_price <= 0:
            raise ValueError("entry_price phải dương")
        return GoldCosts.round_trip_cost_usd(**kwargs) / entry_price

    @staticmethod
    def net_return_for_close_to_close(action, entry_price, exit_price, **kwargs):
        """Net return sau chi phí cho một lệnh vào/ra tại giá close.

        Cùng chữ ký với TradingCosts.net_return_for_close_to_close để script
        nghiên cứu hoán đổi được, nhưng chi phí tính theo spread USD.
        """
        entry_price = float(entry_price)
        exit_price = float(exit_price)
        if entry_price <= 0:
            raise ValueError("entry_price phải dương")

        action = str(action).strip().upper()
        if action not in {"BUY", "SELL"}:
            raise ValueError(f"action phải là BUY hoặc SELL, nhận: {action!r}")

        gross = (exit_price - entry_price) / entry_price
        if action == "SELL":
            gross = -gross

        return gross - GoldCosts.round_trip_cost_fraction(entry_price, **kwargs)

    @staticmethod
    def swap_cost_fraction(entry_price, nights_held, swap_usd_per_night=0.0):
        """Phí swap qua đêm, quy về tỷ lệ.

        Mặc định 0 vì swap thay đổi theo broker, theo chiều lệnh và theo lãi
        suất. Với lệnh giữ nhiều ngày, BỎ QUA swap sẽ làm kết quả tốt hơn thực
        tế — phải điền số thật của broker trước khi kết luận.
        """
        if nights_held <= 0 or swap_usd_per_night == 0.0:
            return 0.0
        return (float(nights_held) * float(swap_usd_per_night)) / float(entry_price)
