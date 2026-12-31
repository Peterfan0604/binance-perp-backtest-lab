# binance-perp-backtest-lab

Backtesting lab and live executor for systematic strategies on Binance USDⓈ-M perpetual futures. **Code only** — research write-ups, datasets, results, code comments and all credentials are intentionally not included.

幣安 USDⓈ-M 永續合約的策略回測框架與實盤執行程式。**只有程式碼**:研究文件、資料、回測結果與任何金鑰都不在這個 repo 裡。

## 結構 / Layout

| 資料夾 | 內容 |
|---|---|
| `research/` | 回測與驗證框架:訊號與出場引擎、成本與資金費模型、走查(walk-forward)、安慰劑與旋轉對照、多重檢定門檻、各策略的研究程式(`*_lab.py`)與一鍵檢查 `run_all_checks.py` |
| `research/fpr_audit/` | 稽核與獨立驗收用的腳本:偽陽性率校準、故意放錯(mutation)測試、HTTP 層假交易所與故障注入 |
| `bot/` | 實盤執行程式:主迴圈、下單與對帳、風控守門(`pt_guards.py`)、限速與時鐘校正、策略模組與各自的離線測試 |

## 做法重點 / Engineering notes

- **先登記、後看結果**:檢驗條件在跑資料之前寫死並提交,結果不論好壞照登記的規則判定。
- **不自己驗收自己**:每個要上實盤的模組都由沒有參與實作的驗收者重寫引擎比對,並用假交易所做單一故障、多重故障、任意時點當機重啟的測試。
- **測試要抓得到錯**:自我測試以故意放入的錯誤來衡量,抓不到的就補測試。
- **失效時偏安全**:資料不合格就不交易;結果不明的單不重送;部位只憑正面證據改帳。

## 執行 / Running

```
python research/run_all_checks.py          # 研究端全部檢查(需要自行準備行情資料)
python bot/paper_trade/test_soxl_avg.py    # 實盤模組的離線測試(不連網、不下單)
```

程式碼裡的註解與說明文字已全部移除,設定範本與資料檔也沒有附上;部分測試與檢查需要這些未公開的檔案,缺檔時會失敗或略過。實盤模式需要自己的 API 金鑰與風控設定檔。

## 聲明 / Disclaimer

個人研究與工程作品,**不構成投資建議**,不保證任何績效;使用者自行承擔風險。開發過程使用 Claude Code 協作(commit 的 Co-Authored-By 標記如實保留)。
