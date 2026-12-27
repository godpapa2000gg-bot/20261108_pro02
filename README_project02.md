# 專案二：客戶與訂單預測

## 啟動

建議使用 Python 3.12 以上，在專案根目錄執行：

```powershell
python -m pip install -r requirements.txt
python -m streamlit run project02.py
```

若使用現有虛擬環境：

```powershell
.venv\Scripts\python.exe -m streamlit run project02.py
```

資料來源為 `data/raw` 下的 customers.csv、orders.csv、order_items.csv、products.csv。保留既有 project01.py，專案二入口為 project02.py，資料與訓練邏輯位於 project02_core.py。

## 三個頁面

1. 資料概覽：資料列數、缺值、每月及各類別營收、客戶分群與整合 CSV 下載。
2. VIP 分類：羅吉斯迴歸、隨機森林；客戶層級分層切分，顯示 Accuracy、Precision、Recall、F1、ROC AUC、混淆矩陣及個別預測。
3. 訂單金額預測：隨機森林、XGBoost；按日期切分，顯示 MAE、RMSE、R²、平均金額基準 MAE、實際與預測散點圖及個別預測。

每種模型需按「訓練模型」才會訓練；結果保存在目前工作階段。可下載測試結果，原始資料更新後按側欄「重新載入資料」。

## 定義與限制

金額為明細數量乘以成交單價及折扣比例，僅以 completed 訂單計算消費統計。主鍵、外鍵與價格欄位在讀取時驗證。前處理器只在訓練資料擬合，處理缺值、數值尺度與未知類別。

資料沒有 VIP 升級歷史，因此分類目標為目前 segment 是否為 vip，不能聲稱預測未來升級；輸出機率未校準。若需真正升級預測，必須提供帶日期的 VIP 狀態歷史，並定義觀察期與未來升級期間。

迴歸不使用當筆商品數量、成交價格、折扣或金額當特徵，以避免洩漏目標。歷史金額僅來自同客戶更早日期的已完成訂單。同日訂單不互相可見。測試採滾動預測，假設更早日期的完成訂單金額於預測時已知；資料未提供完成時間，此為分析假設。這些特徵無法掌握購物籃內容，預測效果可能有限，應對照基準指標評估。
