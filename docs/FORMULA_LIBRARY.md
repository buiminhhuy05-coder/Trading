# FORMULA LIBRARY — Thư Viện Công Thức Định Lượng XAUUSD

> Tài liệu chuẩn hóa toàn bộ công thức toán học và quy tắc định lượng. Mọi công thức dưới đây đều được cài đặt tập trung tại [`common/quant_formulas.py`](../common/quant_formulas.py).

---

## 1. Chỉ báo Kỹ thuật Nhân quả (Causal Technical Indicators)

### 1.1 True Range (TR) & Wilder ATR(N)
$$
\text{TR}_t = \max\Big(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|\Big)
$$
$$
\text{ATR}_t(N) = \text{EWM}_{\alpha = 1/N}(\text{TR})_t, \quad N = 14
$$

### 1.2 Wilder RSI(N) — Xử lý chuẩn biên chia cho 0
$$
\Delta_t = C_t - C_{t-1}, \quad G_t = \max(\Delta_t, 0), \quad L_t = \max(-\Delta_t, 0)
$$
$$
\bar{G}_t = \text{EWM}_{\alpha=1/N}(G)_t, \quad \bar{L}_t = \text{EWM}_{\alpha=1/N}(L)_t
$$
$$
\text{RSI}_t =
\begin{cases}
50.0 & \text{nếu } \bar{G}_t = 0 \text{ và } \bar{L}_t = 0 \\
100.0 & \text{nếu } \bar{L}_t = 0 \text{ và } \bar{G}_t > 0 \\
0.0 & \text{nếu } \bar{G}_t = 0 \text{ và } \bar{L}_t > 0 \\
100 - \dfrac{100}{1 + \bar{G}_t / \bar{L}_t} & \text{trường hợp còn lại}
\end{cases}
$$
*(Khắc phục lỗi cũ biến `RSI = 100` thành `50` khi chuỗi tăng liên tục có $\bar{L}_t = 0$.)*

### 1.3 EMA(span) & Bollinger Position(20, 2)
$$
\text{EMA}_t(S) = \text{EWM}_{\text{span}=S}(C)_t
$$
$$
\text{BBPos}_t = \text{clip}\!\left(\frac{C_t - \text{SMA}_{20}(C)_t}{2 \cdot \sigma_{20}(C)_t},\; -3,\; 3\right)
$$

### 1.4 Volume Spike Ratio (Chống tự pha loãng baseline)
$$
\overline{V}_{t-1} = \frac{1}{W} \sum_{j=1}^{W} V_{t-j} \quad (\text{dùng } \text{rolling}(W).\text{mean}().\text{shift}(1),\; W=20)
$$
$$
\text{VolRatio}_t = \begin{cases} V_t / \overline{V}_{t-1} & \text{nếu } \overline{V}_{t-1} > 0 \\ 0.0 & \text{nếu } \overline{V}_{t-1} = 0 \end{cases}
$$
*(Dịch `shift(1)` giúp cây nến đột biến $V_t$ không tự kéo mẫu số lên.)*

---

## 2. Hỗ trợ / Kháng cự (No-Lookahead S/R)

### 2.1 Confirmed Swing Pivot (Cửa sổ $\pm k$)
- Đỉnh swing tại $i$ được xác nhận **chỉ khi** đã có đủ $k$ nến đóng phía sau (`confirmed_idx = i + k`):
  $$H_i = \max(H_{i-k \dots i+k}) \;\land\; H_i > \min(H_{i-k \dots i+k})$$
- Đáy swing tại $i$ tương tự với $\min(L_{i-k \dots i+k})$.
- Trọng số suy giảm theo tuổi thời gian:
  $$w_i = w_{\text{tf}} \cdot e^{-\Delta t / \tau}$$
  với $\tau = 24\text{h}$ (M15), $36\text{h}$ (H1 intraday), $20\text{ ngày}$ (Swing).

### 2.2 Daily Pivot Points (Loại bỏ Sunday Stub)
Từ phiên giao dịch đầy đủ gần nhất trước hôm nay $(H_{\text{prev}}, L_{\text{prev}}, C_{\text{prev}})$ (bỏ qua ngày Chủ Nhật mở cửa 1–2 giờ):
$$
\text{PP} = \frac{H_{\text{prev}} + L_{\text{prev}} + C_{\text{prev}}}{3}, \quad
R_1 = 2\text{PP} - L_{\text{prev}}, \quad
S_1 = 2\text{PP} - H_{\text{prev}}
$$
$$
R_2 = \text{PP} + (H_{\text{prev}} - L_{\text{prev}}), \quad
S_2 = \text{PP} - (H_{\text{prev}} - L_{\text{prev}})
$$

### 2.3 Gom cụm & Chấm điểm Vùng Cản
- Độ rộng tối đa của 1 vùng: $W_{\max} = \max(\text{max\_width\_atr} \cdot \text{ATR},\; 1.2\$)$ (chống chaining).
- Điểm tổng hợp vùng:
  $$\text{Score} = \max\!\Big(0.5,\; \sum w + 0.65\cdot\max(0, |\text{sources}| - 1) + 0.08\cdot\min(\text{touches}, 25) - 0.4\cdot\max(0, \text{breaks} - 2)\Big)$$

### 2.4 Đảo vai trò chuẩn (Causal Role Reversal trong `candle_patterns.py`)
- **Hỗ trợ hợp lệ cho BUY tại nến $i$**:
  - Đáy swing / PDL đã xác nhận $\le i$ và $L_{\text{zone}} \le C_i$ (nến đóng cửa trên hoặc bằng hỗ trợ).
  - Hoặc Đỉnh swing / PDH (`flipped_R`) **chỉ hợp lệ khi** $L_{\text{zone}} < C_i$ **và** đã có ít nhất 1 nến đóng cửa xác nhận phá vỡ lên trên ($C_m > L_{\text{zone}} + 0.15\cdot\text{ATR}_i$ với $\text{conf\_idx} \le m < i$).
- **Kháng cự hợp lệ cho SELL tại nến $i$**: Đối xứng hoàn toàn (`flipped_S` yêu cầu $L_{\text{zone}} > C_i$ và đã có nến phá vỡ xuống dưới $L_{\text{zone}} - 0.15\cdot\text{ATR}_i$).

---

## 3. Mẫu nến Đảo chiều (Reversal Candle Patterns)

Đặt $\text{body} = |C - O|$, $\text{rng} = H - L$, $\text{wick}_{\uparrow} = H - \max(O, C)$, $\text{wick}_{\downarrow} = \min(O, C) - L$:
- Kích thước tối thiểu: $\text{rng} \ge 0.75 \cdot \text{ATR}_{14}$.
- **Bullish Pinbar**: $\text{wick}_{\downarrow} \ge 2.0\cdot\text{body} \;\land\; \text{wick}_{\uparrow} \le 0.30\cdot\text{rng}$.
- **Bearish Pinbar**: $\text{wick}_{\uparrow} \ge 2.0\cdot\text{body} \;\land\; \text{wick}_{\downarrow} \le 0.30\cdot\text{rng}$.
- **Bullish Engulfing (chống xung đột Shooting Star)**:
  $$C > O \;\land\; C_{-1} < O_{-1} \;\land\; C \ge O_{-1} \;\land\; O \le C_{-1} \;\land\; \text{body} > 1.05\cdot\text{body}_{-1} \;\land\; \neg\text{BearPin} \;\land\; \text{wick}_{\uparrow} \le 0.45\cdot\text{rng}$$
- **Bearish Engulfing (chống xung đột Hammer)**: Đối xứng với $\neg\text{BullPin} \;\land\; \text{wick}_{\downarrow} \le 0.45\cdot\text{rng}$.

---

## 4. Quản trị Rủi ro & Khối lượng Vàng (`XAUUSD`)

Quy chuẩn hợp đồng CFD Vàng tiêu chuẩn: **$1\text{ lot} = 100\text{ oz}$**, tức giá chạy `\$1/oz` tương ứng `\$100/lot` (hoặc `\$1` cho `0.01 lot`).

### 4.1 Tính Lot Vàng nghiêm ngặt (Làm tròn XUỐNG — Never Round Up)
Cho số dư tài khoản $B$, rủi ro mục tiêu $r$ (mặc định `0.01`), khoảng SL $d_{\text{SL}} > 0$ (USD/oz), giá vào $P$, đòn bẩy tối đa $L_{\max}$ (mặc định `15.0`), bước lot $\Delta_{\text{lot}} = 0.01$:
$$
R_{\text{target}} = B \cdot r
$$
$$
\text{lot}_{\text{risk}} = \frac{R_{\text{target}}}{100 \cdot d_{\text{SL}}}, \qquad
\text{lot}_{\text{lev}} = \frac{B \cdot L_{\max}}{100 \cdot P}
$$
$$
\text{lot}_{\text{raw}} = \min(\text{lot}_{\text{risk}},\; \text{lot}_{\text{lev}},\; \text{lot}_{\max})
$$
$$
\text{lot}_{\text{floored}} = \left\lfloor \frac{\text{lot}_{\text{raw}}}{\Delta_{\text{lot}}} + 10^{-9} \right\rfloor \cdot \Delta_{\text{lot}}
$$
- Nếu $\text{lot}_{\text{floored}} < \text{lot}_{\min}$: hệ thống trả `lot_size = lot_min` để hiển thị rủi ro thực tế, đặt `min_lot_floored = True`, và **đánh dấu `approved = False`** nếu rủi ro thực tế vượt quá $1.05 \cdot r$ hoặc đòn bẩy thực tế vượt quá $L_{\max}$.
- Rủi ro & Đòn bẩy thực tế:
  $$R_{\text{actual}} = 100 \cdot \text{lot} \cdot d_{\text{SL}}, \qquad \text{Lev}_{\text{eff}} = \frac{100 \cdot \text{lot} \cdot P}{B}$$

### 4.2 Khoảng cách SL/TP chuẩn MT5 theo Bid / Ask
Để tránh lỗi `retcode = 10016 (Invalid stops)` kể cả khi spread giãn rộng ($s = \text{Ask} - \text{Bid}$):
- Lệnh **BUY** khớp tại $\text{Ask}$, nhưng MT5 đo khoảng cách SL từ $\text{Bid}$:
  $$d_{\text{SL,eff}} = \max(d_{\text{SL}},\; d_{\text{min\_stop}} + s), \qquad \text{SL} = \text{Ask} - d_{\text{SL,eff}} \le \text{Bid} - d_{\text{min\_stop}}$$
  $$\text{TP} = \text{Ask} + \text{RR} \cdot d_{\text{SL,eff}}$$
- Lệnh **SELL** khớp tại $\text{Bid}$, nhưng MT5 đo khoảng cách SL từ $\text{Ask}$:
  $$d_{\text{SL,eff}} = \max(d_{\text{SL}},\; d_{\text{min\_stop}} + s), \qquad \text{SL} = \text{Bid} + d_{\text{SL,eff}} \ge \text{Ask} + d_{\text{min\_stop}}$$
  $$\text{TP} = \text{Bid} - \text{RR} \cdot d_{\text{SL,eff}}$$

---

## 5. Mô hình Chi phí Vàng & Thước đo Hiệu năng (Backtest Metrics)

### 5.1 Chi phí giao dịch Vàng (USD/oz tuyệt đối)
$$
C_{\text{rt}} = \text{Spread}_{\text{session}} + 2 \cdot \text{Slippage}_{\text{side}} + 2 \cdot \text{Commission}_{\text{side}}
$$
Spread mặc định theo phiên UTC:
- Phiên London / NY (`07:00–20:59 UTC`): `\$0.30/oz`
- Phiên Á (`00:00–06:59 UTC`): `\$0.40/oz`
- Giờ Rollover (`21:00–23:59 UTC`): `\$0.80/oz` (mặc định bị chặn khi bật bộ lọc rollover)
- Slippage mặc định mỗi chiều: `\$0.10/oz` (vòng tròn `\$0.20/oz`).

### 5.2 Net PnL (USD) & R-Multiple
$$
\Delta P = \begin{cases} P_{\text{exit}} - P_{\text{entry}} & (\text{BUY}) \\ P_{\text{entry}} - P_{\text{exit}} & (\text{SELL}) \end{cases}
$$
$$
\text{NetPnL}_{\text{USD}} = (\Delta P - C_{\text{rt}}) \cdot \text{lot} \cdot 100
$$
$$
R_k = \frac{\text{NetPnL}_k}{R_{\text{initial}, k}}
$$

### 5.3 Thước đo Kiểm định Edge (Strategy Evaluation)
Cho tập $N$ lệnh đã đóng với chuỗi $\{R_k\}$ và $\{\text{NetPnL}_k\}$, vốn ban đầu $B_0$:
- **Win Rate**: $\text{WR} = \dfrac{|\{k : \text{NetPnL}_k > 0\}|}{N}$
- **Expectancy (R/lệnh)**: $E[R] = \dfrac{1}{N}\sum_{k=1}^{N} R_k$
- **Khoảng tin cậy 95% của $E[R]$**:
  $$\text{CI}_{95}(R) = E[R] \pm 1.96 \cdot \frac{s_R}{\sqrt{N}}$$
  *(Lợi thế thống kê chỉ đáng tin cậy khi biên dưới $\text{CI}_{95} > 0$ và $N \ge 200$.)*
- **Profit Factor**: $\text{PF} = \dfrac{\sum_{\text{NetPnL}_k > 0} \text{NetPnL}_k}{\left|\sum_{\text{NetPnL}_k < 0} \text{NetPnL}_k\right|}$
- **Max Drawdown (USD & %)**: Với đường cong vốn $E_k = B_0 + \sum_{j=1}^k \text{NetPnL}_j$ và đỉnh tích lũy $M_k = \max_{0 \le j \le k} E_j$:
  $$\text{MaxDD}_{\text{USD}} = \max_k (M_k - E_k), \qquad \text{MaxDD}_{\%} = \max_k \frac{M_k - E_k}{M_k} \times 100\%$$
- **Max Consecutive Losses**: Chuỗi thua liên tiếp dài nhất để kiểm chứng kỷ luật dừng lỗ ngày.

---

## 6. Chiến lược Đã Kiểm Chứng Lợi Thế (Verified Positive OOS Edge)

### 6.1 MTF Trend Pullback (`MTF_TREND_PULLBACK` — Chiến lược Chính)
- **Khung vĩ mô H4** (chỉ đọc tại `open_time + 4h`):
  $$\text{H4\_Up} = (\text{EMA}_{20}^{\text{H4}} > \text{EMA}_{50}^{\text{H4}}), \quad \text{H4\_Dn} = (\text{EMA}_{20}^{\text{H4}} < \text{EMA}_{50}^{\text{H4}})$$
- **Khung cấu trúc H1** (chỉ đọc tại `open_time + 1h`):
  $$\text{H1\_Up} = (\text{EMA}_9^{\text{H1}} > \text{EMA}_{21}^{\text{H1}} > \text{EMA}_{55}^{\text{H1}}) \land (C^{\text{H1}} > \text{EMA}_{55}^{\text{H1}}) \land (\text{EMA}_{21,t}^{\text{H1}} > \text{EMA}_{21,t-3}^{\text{H1}})$$
  *(Điều kiện `H1_Dn` đối xứng hoàn toàn.)*
- **Khung vào lệnh M15** (chỉ giao dịch `07:00–17:59 UTC`, tránh Rollover `21–22h UTC`):
  - **BUY**: $\text{H4\_Up} \land \text{H1\_Up} \land \min(L_{t-1}, L_{t-2}) \le \text{EMA}_{20, t-1}^{\text{M15}} \land L_{t-1} > \text{EMA}_{50, t-1}^{\text{M15}} - 0.3\cdot\text{ATR}_{14}^{\text{H1}} \land C_t > \max(H_{t-6\dots t-1})$
  - **SELL**: Đối xứng hoàn toàn.
- **Quản trị lệnh & Tích hợp ML Volatility (`GOLD_VOLATILITY_ML_V3`)**:
  - **Lọc choppy**: Chỉ nhận tín hiệu khi mô hình dự báo biên độ nến kế tiếp $\widehat{\text{Range}}_{\text{ATR}} \ge 0.80$.
  - **Adaptive SL**:
    $$\text{SL\_dist} = \max\!\Big(1.5 \cdot \text{ATR}_{14}^{\text{H1}},\;\; 2.5 \cdot \widehat{\text{Range}}_{\text{USD}}\Big), \quad \text{TP\_dist} = 2.5 \cdot \text{SL\_dist}, \quad \text{MaxHold} = 72 \text{ nến M15 (18h)}$$

### 6.2 H1 Donchian 20 + H4 Alignment Trailing (`H1_DONCHIAN_TRAIL` — Bổ trợ)
- Phá vỡ $\max(H_{t-20\dots t-1})$ (hoặc $\min(L_{t-20\dots t-1})$) trên H1 ngoài giờ rollover, đồng thuận $\text{EMA}_{20}^{\text{H1}} > \text{EMA}_{50}^{\text{H1}}$ và `H4_Up` (đối xứng cho SELL).
- $\text{SL\_dist} = 2.0 \cdot \text{ATR}_{14}^{\text{H1}}$; hòa vốn tại $+1.2R$; Chandelier Trailing Stop $2.0 \cdot \text{ATR}_{14}^{\text{H1}}$ cập nhật cuối nến sau khi lãi $\ge +1.0R$.

### 6.3 ML Triple-Barrier Ridge 34F + Volatility ML (`ML_SIGNAL` — `GOLD_SIGNAL_ML_V1`)
- **Vector đặc trưng 34 chiều hoàn toàn nhân quả** ($\mathbf{x}_t \in \mathbb{R}^{34}$): 24 đặc trưng vi mô M15 (`FEATURE_COLUMNS`) ghép với 6 đặc trưng H1 (gán `.to_numpy()` tại `open_time + 1h`) và 4 đặc trưng H4 (gán `.to_numpy()` tại `open_time + 4h`). Dùng `.to_numpy()` tuyệt đối tránh lỗi index-alignment của pandas.
- **Nhãn Triple-Barrier (chỉ tính trên tập In-Sample `< 2024-12-28`, purge gap >= 4 ngày)**:
  Vào giá mở cửa `open[i+1]`, $\text{SL}_0 = \max(1.5 \cdot \text{ATR}_{14}^{\text{H1}}, 2.0)$, $\text{TP}_0 = 2.0 \cdot \text{SL}_0$, giữ tối đa 96 nến M15, kiểm tra SL trước khi cùng nến, trừ phí \$0.50/oz -> $r_{\text{buy}, i}, r_{\text{sell}, i}$.
- **Hồi quy Ridge chuẩn hóa ($\alpha = 2000$)**:
  $$\widehat{E}[R_{\text{buy}} \mid \mathbf{x}_t] = \mathbf{w}_b^\top \tilde{\mathbf{x}}_t + b_b, \qquad \widehat{E}[R_{\text{sell}} \mid \mathbf{x}_t] = \mathbf{w}_s^\top \tilde{\mathbf{x}}_t + b_s$$
- **Điều kiện phát tín hiệu (`07:00–17:59 UTC`, ngoài rollover, $\widehat{\text{Range}}_{\text{ATR}} \ge 0.80$)**:
  - **BUY**: $\widehat{E}[R_{\text{buy}}] \ge 0.12 \;\land\; (\widehat{E}[R_{\text{buy}}] - \widehat{E}[R_{\text{sell}}]) \ge 0.05$.
  - **SELL**: $\widehat{E}[R_{\text{sell}}] \ge 0.12 \;\land\; (\widehat{E}[R_{\text{sell}}] - \widehat{E}[R_{\text{buy}}]) \ge 0.05$.
  - **SL thích ứng có trần & Quản trị Trailing**:
    $$\text{SL\_dist} = \min\!\Big(\max\!\big(1.5 \cdot \text{ATR}_{14}^{\text{H1}},\; 2.5 \cdot \widehat{\text{Range}}_{\text{USD}},\; 2.0\big),\;\; \max(2.0 \cdot \text{ATR}_{14}^{\text{H1}}, 2.0)\Big)$$
    $$\text{TP}_{\max} = 3.0 \cdot \text{SL\_dist}, \quad \text{Hòa vốn tại } +1.0R \text{ (+0.20\$)}, \quad \text{Chandelier Trail } 1.8\cdot\text{ATR}_{14}^{\text{H1}} \text{ từ } +1.2R, \quad \text{MaxHold} = 96 \text{ nến M15}$$

