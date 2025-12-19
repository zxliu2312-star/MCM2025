import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

# ==========================================
# 1. 数据加载与特征工程
# ==========================================
def load_and_engineer_features():
    """加载所有数据源并构建模型所需的完整特征矩阵."""
    print("Loading data and engineering features...")
    df_medals = pd.read_csv("2025_Problem_C_Data/summerOly_medal_counts.csv")
    df_athletes = pd.read_csv("2025_Problem_C_Data/summerOly_athletes.csv")
    programs_df = pd.read_csv('2025_Problem_C_Data/summerOly_programs.csv', encoding="latin1")
    df_hosts = pd.read_csv("2025_Problem_C_Data/summerOly_hosts.csv")

    # 特征1: 官方总小项数
    total_events_row = programs_df[programs_df['Sport'] == 'Total events'].iloc[0]
    year_cols = [c for c in programs_df.columns if c.replace('*','').isdigit()]
    events_per_year = total_events_row[year_cols].dropna().astype(int)
    df_total_events = pd.DataFrame({
        'Year': [int(c.replace('*','')) for c in events_per_year.index],
        'Total_Events_Year': events_per_year.values
    })

    # --- 动态构建国家全称 -> NOC代码的完整映射 ---
    team_to_noc = df_athletes.groupby('Team')['NOC'].agg(lambda x: x.mode()[0]).to_dict()
    # 手动补充/修正一些关键不匹配项
    team_to_noc['United States'] = 'USA'
    team_to_noc['Great Britain'] = 'GBR'
    team_to_noc['Soviet Union'] = 'URS'
    team_to_noc['Unified Team'] = 'EUN'
    team_to_noc['West Germany'] = 'FRG'
    team_to_noc['East Germany'] = 'GDR'
    team_to_noc['Russia'] = 'RUS'
    team_to_noc['Russian Federation'] = 'RUS'
    
    df_medals['NOC_Code'] = df_medals['NOC'].map(team_to_noc)

    # 特征2 & 3: 运动员数量与项目多样性
    athlete_agg = df_athletes.groupby(['Year', 'NOC']).agg(
        Athlete_Count=('Name', 'nunique'),
        Sport_Diversity=('Sport', 'nunique')
    ).reset_index()

    # 特征4: 主办国
    df_hosts['Host_Country'] = df_hosts['Host'].str.split(',').str[-1].str.strip()
    host_map = {"United Kingdom": "Great Britain", "West Germany": "Germany", "Soviet Union": "Russia"}
    df_hosts['Host_Country'] = df_hosts['Host_Country'].replace(host_map)
    df_medals['Is_Host'] = df_medals.apply(
        lambda row: 1 if row['NOC'] in df_hosts[df_hosts['Year'] == row['Year']]['Host_Country'].values else 0,
        axis=1
    )

    # 合并所有数据
    model_data = pd.merge(df_medals, df_total_events, on='Year', how='left')
    model_data = pd.merge(model_data, athlete_agg, left_on=['Year', 'NOC_Code'], right_on=['Year', 'NOC'], how='left', suffixes=('_x', ''))
    model_data[['Athlete_Count', 'Sport_Diversity']] = model_data[['Athlete_Count', 'Sport_Diversity']].fillna(0)

    # 特征5 & 6: 历史滞后与趋势特征
    model_data = model_data.sort_values(by=["NOC_x", "Year"]).reset_index(drop=True)
    lag_cols_total = []
    for col in ['Total', 'Gold']:
        for p in [1, 2, 3]:
            lag_col_name = f"Lag_{col}_{p}Game"
            model_data[lag_col_name] = model_data.groupby("NOC_x")[col].shift(p).fillna(0)
            if col == 'Total':
                lag_cols_total.append(lag_col_name)

    def calc_trend(row):
        vals = [v for v in row.values if v > 0]
        if len(vals) >= 2:
            return np.polyfit(np.arange(len(vals)), vals, 1)[0]
        return 0.0
    model_data["Medal_Trend"] = model_data[lag_cols_total].apply(calc_trend, axis=1)
    
    print("Feature engineering complete.")
    return model_data

# ==========================================
# 2. 模型训练与评估
# ==========================================
def train_and_evaluate(model_data, feature_cols, target_col):
    """训练XGBoost模型并进行评估."""
    model_data = model_data.dropna(subset=feature_cols + [target_col])

    train_mask = model_data["Year"] < 2012
    X_train, y_train = model_data.loc[train_mask, feature_cols], model_data.loc[train_mask, target_col]
    X_test, y_test = model_data.loc[~train_mask, feature_cols], model_data.loc[~train_mask, target_col]

    print(f"Training {target_col} model with {len(X_train)} samples, testing with {len(X_test)} samples.")

    model = xgb.XGBRegressor(
        objective="count:poisson",
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist",
        n_jobs=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="poisson-nloglik",
        early_stopping_rounds=50,
        verbose=False
    )

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    acc_1 = np.mean(np.abs(y_test.values - y_pred) <= 1)

    print(f"--- {target_col} Prediction Model Evaluation ---")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Accuracy (within ±1 medal): {acc_1:.2%}")

    return model, X_test.assign(**{target_col: y_test, 'Prediction': y_pred})

# ==========================================
# 3. 可视化
# ==========================================
def plot_results(model, features, test_results, target_col):
    """可视化特征重要性和预测结果."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    feature_importance = pd.DataFrame({'feature': features, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    sns.barplot(x='importance', y='feature', data=feature_importance, ax=axes[0], palette='viridis', hue='feature', legend=False, dodge=False)
    axes[0].set_title(f'Feature Importance for {target_col} Model')

    sns.scatterplot(x=target_col, y='Prediction', data=test_results, ax=axes[1], alpha=0.6)
    max_val = max(test_results[target_col].max(), test_results['Prediction'].max()) * 1.05
    axes[1].plot([0, max_val], [0, max_val], 'r--', label='y=x')
    axes[1].set_xlabel(f'Actual {target_col}')
    axes[1].set_ylabel(f'Predicted {target_col}')
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_title('Actual vs. Predicted on Test Set (>=2012)')

    test_results['Error'] = test_results['Prediction'] - test_results[target_col]
    sns.histplot(test_results['Error'], kde=True, ax=axes[2])
    axes[2].axvline(0, color='r', linestyle='--')
    axes[2].set_title('Distribution of Prediction Errors')
    axes[2].set_xlabel('Prediction Error (Predicted - Actual)')

    plt.tight_layout()
    plt.show()

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    model_data = load_and_engineer_features()

    feature_cols = [
        "Is_Host", "Total_Events_Year", "Athlete_Count", "Sport_Diversity",
        "Medal_Trend", "Year", "Lag_Total_1Game", "Lag_Total_2Game", "Lag_Total_3Game",
        "Lag_Gold_1Game", "Lag_Gold_2Game", "Lag_Gold_3Game"
    ]

    total_model, total_test_results = train_and_evaluate(model_data, feature_cols, 'Total')
    plot_results(total_model, feature_cols, total_test_results, 'Total')

    gold_model, gold_test_results = train_and_evaluate(model_data, feature_cols, 'Gold')
    plot_results(gold_model, feature_cols, gold_test_results, 'Gold')
