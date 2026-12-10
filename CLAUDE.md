# voice-notes

本機處理錄音：faster-whisper 轉逐字稿、pyannote 分辨說話者，再和聲紋庫比對標上名字。指令列工具，第一版開發中。規格在 `docs/specs/`。

## 驗證

改完後執行，並用 `verify-project` skill 回報結果：

```
bash scripts/verify.sh
```

## 什麼算完成

- `scripts/verify.sh` 印出 `PASS`。
- 回報時分開講「已驗證」和「未驗證」。
- 驗證碰不到真實模型：轉寫品質、分段準確度、比對門檻要用真實錄音確認，回報時列在「未驗證」。

## 寫程式的規則

- 重的套件（torch、pyannote、faster-whisper）只能在函式裡 import，讓單元測試不載入模型、不需要 GPU。
- 需要模型的部分透過可替換的函式傳入，測試用替身。
- 錄音、逐字稿、聲紋、`.env` 是使用者的私人資料：不 commit、不印進 log，程式不送到任何外部服務；測試只用假資料。
- 例外：使用者在 chat 要求摘要時，Claude 可以讀取使用者指定的逐字稿。不要主動讀錄音內容、聲紋或其他逐字稿。
- 不刪除、不修改 `inbox/` 裡的原始錄音。
- 使用者看到的文字（輸出檔、錯誤訊息）用繁體中文。

## 必須先問使用者

- commit 到主分支、merge 和 push。
- 新增相依套件。
- 刪除錄音、逐字稿或聲紋庫。
- 接任何雲端或付費服務。

## 分工

依改動類型決定，不用等使用者要求：

| 改動 | 做法 |
|---|---|
| 小修正：文案、單一錯誤、只動測試或破壞項目 | 主對話直接做 |
| 新功能、改產品行為（開工前） | 先用 `product-manager` skill 訪談使用者、寫規格到 `docs/specs/`，派 `product-architect` 對照產品藍圖 `docs/product-map.md`、派新的 `plan-reviewer` 審核，使用者確認規格後，派 `system-architect` 寫技術設計到 `docs/design/`、派新的 `architecture-reviewer` 審核，才寫程式。規格的驗收標準就是下一列的完成標準 |
| 新功能、改產品行為，或改到外部 API、計費、資料、遷移、權限、安全 | 開工作分支，可以自己實作或交給 `implementer`。`verify.sh` 通過後，**併入主分支前一定要派新的 `reviewer`**，只給任務目標、完成標準和分支名稱，不給實作說明。高風險問題修完要再派新的 `reviewer`，最多來回 2 次，之後問使用者。審查和修正都結束後，才跑完整的 `check-verify.sh`，通過才併入。它很慢，和審查同時跑，常常會因為要修正而白跑 |
| 2 項以上互不相干的任務 | 用 `/delegate`，`implementer` 用 worktree 平行做 |

- 使用者明確說這次不用審查，才可以略過 `reviewer`，回報時要寫「未經 reviewer 審查」。規劃也一樣：使用者說不用規劃才略過，回報時寫「未經規劃審核」。
- 拿不準算哪一類時，當成需要審查。
- 細節見 `ai-team-template/TEAM.md`。
- 開工時看一下 `.claude/upgrade-candidates.md`：沒標「已回顧」的有 3 筆以上，或最舊的超過 14 天，就用一句話提醒使用者可以跑 `/review-project`。不要自己跑。
