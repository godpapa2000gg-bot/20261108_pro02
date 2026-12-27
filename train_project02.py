"""離線訓練四個模型並匯出完整前處理 Pipeline：python train_project02.py。"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBRegressor
from project02_core import load_data, classification_data, regression_data, pipeline_for

ROOT = Path(__file__).resolve().parent
TARGET = '是否為VIP（目標變數(y)）'


def export_model(frame, features, target, estimator, filename):
    """連同欄位順序與輸入預設設定儲存，網頁不需要重新訓練。"""
    model = pipeline_for(frame[features], estimator)
    model.fit(frame[features], frame[target])
    inputs = {}
    for feature in features:
        column = frame[feature]
        if pd.api.types.is_numeric_dtype(column):
            inputs[feature] = {'default': float(column.median()) if column.notna().any() else 0.0}
        else:
            inputs[feature] = {'options': sorted(column.dropna().unique().tolist())}
    path = ROOT / 'models' / filename
    joblib.dump({'model': model, 'features': features, 'target': target, 'inputs': inputs}, path, compress=3)
    print(f'已匯出 {path.name}（{len(frame):,} 筆訓練資料）')


def main():
    (ROOT / 'models').mkdir(exist_ok=True)
    processed = ROOT / 'data' / 'processed'
    processed.mkdir(parents=True, exist_ok=True)
    customers, _, _, orders = load_data()
    classification, features = classification_data(customers, orders)
    if classification[TARGET].nunique() != 2:
        raise ValueError('分類訓練資料須同時包含 VIP 與非 VIP')
    # 匯出含明確目標欄位的建模資料；不改動第一頁或原始 CSV。
    classification.to_csv(processed / 'vip_training.csv', index=False, encoding='utf-8-sig')
    export_model(classification, features, TARGET, LogisticRegression(max_iter=2000, class_weight='balanced'), 'vip_logistic.joblib')
    export_model(classification, features, TARGET, RandomForestClassifier(n_estimators=150, min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=-1), 'vip_random_forest.joblib')
    regression, features = regression_data(orders)
    export_model(regression, features, 'order_amount', RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=-1), 'amount_random_forest.joblib')
    export_model(regression, features, 'order_amount', XGBRegressor(n_estimators=150, max_depth=4, learning_rate=.05, objective='reg:squarederror', random_state=42, n_jobs=2), 'amount_xgboost.joblib')


if __name__ == '__main__':
    main()
