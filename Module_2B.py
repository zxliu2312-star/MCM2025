import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# 设置绘图风格 (MCM 标准)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

# ==========================================
# 1. 数据加载与准备
# ==========================================
def load_and_prepare_data():
    """加载预处理好的数据，并创建熵权计算所需的训练集."""
    df_medals = pd.read_csv("cleaned/unified_medal_counts.csv")
    df_events = pd.read_csv("cleaned/unified_program_events.csv")
    df_full = pd.merge(df_medals, df_events, on=["Year", "Sport"], how="left")
    df_full = df_full[df_full["Year"] >= 1984].copy()
    train_data = df_full[df_full["Year"] < 2012].copy()
    return df_full, train_data

# ==========================================
# 2. 熵权法 (复用自 Module_2A)
# ==========================================
def calculate_entropy_weights(df):
    if df.empty:
        return pd.Series(dtype=float)
    if 'NOC' not in df.columns:
        return pd.Series(dtype=float)
    pivot = df.pivot_table(index='NOC', columns='Sport', values='Medal_Count', aggfunc='sum').fillna(0)
    if pivot.empty or len(pivot) <= 1:
        return pd.Series(dtype=float)
    P = pivot.div(pivot.sum(axis=0), axis=1)
    k = 1 / np.log(len(pivot))
    P_adj = P.replace(0, 0.0001)
    E = -k * (P_adj * np.log(P_adj)).sum(axis=0)
    D = 1 - E
    W = D / D.sum()
    return W.sort_values(ascending=False)

# ==========================================
# 3. 2028 洛杉矶项目结构预测
# ==========================================
def predict_2028_structure(df_full, sport_weights):
    """基于饱和约束和优势动量，预测2028年项目增量分配."""
    print("\n" + "=" * 60)
    print("TASK: CONSTRAINED 2028 PROJECT STRUCTURE PREDICTION")
    print("=" * 60)

    # --- Step 1: 基于历史趋势预测2028年总项目数 ---
    programs_df = pd.read_csv('2025_Problem_C_Data/summerOly_programs.csv', encoding="latin1")
    total_events_row = programs_df[programs_df['Sport'] == 'Total events'].iloc[0]
    year_cols = [c for c in programs_df.columns if c.replace('*','').isdigit()]
    event_counts = total_events_row[year_cols].dropna().astype(int)
    
    yearly_events = pd.DataFrame({
        'Year': [int(c.replace('*','')) for c in event_counts.index],
        'Num_Events': event_counts.values
    }).sort_values('Year')
    
    yearly_events = yearly_events[yearly_events['Year'] >= 1984]

    if yearly_events.empty:
        print("No official total event data found; skipping prediction.")
        return

    # 使用线性回归预测趋势
    X = yearly_events[['Year']]
    y = yearly_events['Num_Events']
    model = LinearRegression()
    model.fit(X, y)
    predicted_2028_events = model.predict(np.array([[2028]]))
    
    last_year_obs = yearly_events['Year'].iloc[-1]
    current_events_last = yearly_events['Num_Events'].iloc[-1]
    
    # 将预测值作为2028年的总数，并计算净增量
    total_events_2028 = int(round(predicted_2028_events[0]))
    net_increase = total_events_2028 - current_events_last

    print(f"Last Observed Events ({last_year_obs}): {current_events_last}")
    print(f"Predicted Total Events for 2028 (Linear Trend): {total_events_2028} (Predicted Net Increase: {net_increase})")

    # --- Step 2: 计算美国 (USA) 的优势捕获率与动量 ---
    usa_data = df_full[df_full['NOC'] == 'USA'].copy()
    usa_data['Capture_Rate'] = usa_data['Medal_Count'] / usa_data['Num_Events'].replace(0, np.nan)
    usa_data = usa_data.dropna(subset=['Capture_Rate'])

    usa_years = sorted(usa_data['Year'].unique())
    if len(usa_years) < 2:
        print("Not enough data for USA to calculate momentum. Skipping allocation.")
        return

    y2, y1 = usa_years[-1], usa_years[-2]
    pivot_rates = usa_data[usa_data['Year'].isin([y1, y2])].pivot_table(
        index='Sport', columns='Year', values='Capture_Rate'
    ).fillna(0)

    pivot_rates['Momentum'] = (pivot_rates.get(y2, 0) - pivot_rates.get(y1, 0)).clip(-0.1, 0.1)
    pivot_rates['Base_Advantage'] = pivot_rates.get(y2, 0)

    # --- Step 3: 分配增量名额 (Strategic Allocation) ---
    strat_score = (pivot_rates['Base_Advantage'] + pivot_rates['Momentum']).clip(lower=0.01) * sport_weights
    strat_score = strat_score.dropna()

    if strat_score.empty or strat_score.sum() == 0:
        print("Cannot calculate strategic scores. Skipping allocation.")
        return

    prediction_df = strat_score.sort_values(ascending=False).to_frame(name='Priority_Score')
    prediction_df['Event_Increase'] = ((prediction_df['Priority_Score'] / prediction_df['Priority_Score'].sum()) * net_increase).round().astype(int)

    # --- Step 4: 可视化 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # 左图：总项目增长趋势
    ax1.plot(yearly_events['Year'], yearly_events['Num_Events'], 'o-', label='Historical Total Events', color='#2c3e50')
    ax1.plot([last_year_obs, 2028], [current_events_last, total_events_2028], 'r--', marker='s', label='Trend-Based Prediction for 2028')
    ax1.set_title('Figure 1: Global Olympic Event Scaling Trend (Official Data)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Total Medal Events')
    ax1.legend()
    ax1.grid(True, alpha=0.4)

    # 右图：2028 战略项目分配
    plot_df = prediction_df[prediction_df['Event_Increase'] > 0]
    if not plot_df.empty:
        sns.barplot(x=plot_df['Event_Increase'], y=plot_df.index, hue=plot_df.index, dodge=False, palette='viridis', ax=ax2, legend=False)
        ax2.set_title('Figure 2: LA2028 Recommended Event Expansion', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Predicted Increase in Number of Events')
        ax2.set_ylabel('Sport')
    else:
        ax2.text(0.5, 0.5, 'No event increase recommended\nbased on current model.', ha='center', va='center')
        ax2.set_title('Figure 2: LA2028 Event Expansion', fontsize=14, fontweight='bold')

plt.tight_layout()
    plt.show()

    print("\nRecommended Expansion Plan for LA28 (Top Strategic Sports):")
    print(prediction_df[prediction_df['Event_Increase'] > 0][['Event_Increase']])


# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    df_full, train_data = load_and_prepare_data()
    sport_weights = calculate_entropy_weights(train_data)
    predict_2028_structure(df_full, sport_weights)
