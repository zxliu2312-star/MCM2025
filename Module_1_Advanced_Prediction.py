import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. 数据加载与特征工程
# ==========================================
def load_and_engineer_features():
    """加载所有相关数据，并构建用于国家层面奖牌预测的特征矩阵."""
    # 加载核心数据
    df_medals = pd.read_csv("2025_Problem_C_Data/summerOly_medal_counts.csv")
    df_hosts = pd.read_csv("2025_Problem_C_Data/summerOly_hosts.csv")
    df_athletes = pd.read_csv("2025_Problem_C_Data/summerOly_athletes.csv")
    programs_df = pd.read_csv('2025_Problem_C_Data/summerOly_programs.csv', encoding="latin1")

    # --- 特征1: 官方总小项数 ---
    total_events_row = programs_df[programs_df['Sport'] == 'Total events'].iloc[0]
    year_cols = [c for c in programs_df.columns if c.replace('*','').isdigit()]
    events_per_year = total_events_row[year_cols].dropna().astype(int)
    df_total_events = pd.DataFrame({
        'Year': [int(c.replace('*','')) for c in events_per_year.index],
        'Total_Events': events_per_year.values
    })

    # --- 特征2: 参赛运动员数量 ---
    athletes_per_year = df_athletes.groupby(['Year', 'NOC'])['Name'].nunique().reset_index()
    athletes_per_year = athletes_per_year.rename(columns={'Name': 'Num_Athletes'})

    # --- 特征3: 主办国标识 ---
    df_hosts['Host_Country'] = df_hosts['Host'].str.split(',').str[-1].str.strip()
    host_map = {
        "United Kingdom": "Great Britain",
        "West Germany": "Germany",
        "Soviet Union": "Russia" # 简化映射
    }
    df_hosts['Host_Country'] = df_hosts['Host_Country'].replace(host_map)
    df_medals['Is_Host'] = df_medals.apply(
        lambda row: 1 if row['NOC'] in df_hosts[df_hosts['Year'] == row['Year']]['Host_Country'].values else 0,
        axis=1
    )

    # --- 合并基础数据 ---
    df = pd.merge(df_medals, df_total_events, on='Year', how='left')
    df = pd.merge(df, athletes_per_year, on=['Year', 'NOC'], how='left')
    df = df[df['Year'] >= 1984].copy().fillna({'Num_Athletes': 0})

    # --- 特征4: 历史表现 (更精细) ---
    df = df.sort_values(by=['NOC', 'Year'])
    # 过去K届的指数衰减平均奖牌数
    K = 5
    for target_col in ['Gold', 'Total']:
        hist_features = []
        for _, group in df.groupby('NOC'):
            decay_weights = np.exp(-np.arange(K))
            hist_strength = group[target_col].shift(1).rolling(window=K, min_periods=1).apply(lambda x: np.dot(x, decay_weights[:len(x)]) / decay_weights[:len(x)].sum(), raw=False)
            hist_features.append(hist_strength)
        df[f'Hist_{target_col}'] = pd.concat(hist_features)

    df = df.dropna(subset=[f'Hist_Gold', f'Hist_Total'])
    return df

# ==========================================
# 2. 模型训练与评估 (XGBoost)
# ==========================================
def train_and_evaluate(df, target_col):
    """使用XGBoost训练模型，并评估其性能."""
    features = ['Is_Host', 'Total_Events', 'Num_Athletes', f'Hist_{target_col}']
    
    # 按时间切分数据集
    train_df = df[df['Year'] < 2016]
    test_df = df[df['Year'] >= 2016]

    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    # 定义XGBoost模型 (泊松损失)
    model = xgb.XGBRegressor(
        objective='count:poisson',
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        early_stopping_rounds=20,
        n_jobs=-1
    )

    # 训练模型
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # 评估
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"--- {target_col} Prediction Model Evaluation ---")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    return model, features, test_df.assign(Prediction=y_pred)

# ==========================================
# 3. 可视化与预测
# ==========================================
def plot_results(model, features, test_results, target_col):
    """可视化特征重要性和预测结果."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # 图1: 特征重要性
    feature_importance = pd.DataFrame({'feature': features, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    sns.barplot(x='importance', y='feature', data=feature_importance, ax=ax1, palette='viridis', hue='feature', legend=False, dodge=False)
    ax1.set_title(f'Feature Importance for {target_col} Model')

    # 图2: 真实值 vs 预测值
    sns.scatterplot(x=test_results[target_col], y=test_results['Prediction'], ax=ax2, alpha=0.6)
    max_val = max(test_results[target_col].max(), test_results['Prediction'].max()) * 1.05
    ax2.plot([0, max_val], [0, max_val], 'r--', label='y=x')
    ax2.set_xlabel(f'Actual {target_col}')
    ax2.set_ylabel(f'Predicted {target_col}')
    ax2.set_title('Actual vs. Predicted on Test Set (>=2016)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 1. 加载并构建特征
    df_features = load_and_engineer_features()

    # 2. 训练和评估金牌模型
    gold_model, gold_features, gold_test_results = train_and_evaluate(df_features, 'Gold')
    plot_results(gold_model, gold_features, gold_test_results, 'Gold')

    # 3. 训练和评估总奖牌模型
    total_model, total_features, total_test_results = train_and_evaluate(df_features, 'Total')
    plot_results(total_model, total_features, total_test_results, 'Total')

    # 4. 示例：预测2028年美国奖牌数
    # 准备2028年特征 (需要对运动员数和总小项数做合理假设)
    last_year_data = df_features[df_features['Year'] == df_features['Year'].max()]
    usa_last = last_year_data[last_year_data['NOC'] == 'United States']
    
    # 假设：运动员数量与最近一届持平，总小项数按趋势增长
    events_model = LinearRegression().fit(df_features[['Year']], df_features['Total_Events'])
    predicted_events_2028 = events_model.predict(np.array([[2028]]))

    features_2028_usa = pd.DataFrame([{
        'Is_Host': 1, # 洛杉矶是主办城市
        'Total_Events': predicted_events_2028[0],
        'Num_Athletes': usa_last['Num_Athletes'].iloc[0] if not usa_last.empty else 400, # 使用最近数据或合理估计
        'Hist_Gold': usa_last['Gold'].iloc[0] if not usa_last.empty else 40, # 简化：用最近一届作为历史
        'Hist_Total': usa_last['Total'].iloc[0] if not usa_last.empty else 110
    }])

    pred_gold_2028 = gold_model.predict(features_2028_usa[gold_features])
    pred_total_2028 = total_model.predict(features_2028_usa[total_features])

    print("\n--- 2028 Prediction for USA ---")
    print(f"Predicted Gold Medals: {pred_gold_2028[0]:.1f}")
    print(f"Predicted Total Medals: {pred_total_2028[0]:.1f}")
