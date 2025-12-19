import pandas as pd
import numpy as np
import re

# --- 0. 文件路径和加载 ---
FILE_PATH = '2025_Problem_C_Data/'

try:
    medals_df = pd.read_csv(f'{FILE_PATH}summerOly_medal_counts.csv')
    athletes_df = pd.read_csv(f'{FILE_PATH}summerOly_athletes.csv')
    hosts_df = pd.read_csv(f'{FILE_PATH}summerOly_hosts.csv')
    # 使用 latin1 编码解决 programs.csv 中的特殊字符问题
    programs_df = pd.read_csv(f'{FILE_PATH}summerOly_programs.csv', encoding="latin1")
    print("所有原始数据加载成功。")

except FileNotFoundError as e:
    print(f"错误：未能找到文件。请检查文件路径。缺失文件：{e.filename}")
    exit()

# --- 1. 通用清洗函数：去除 \xa0 和多余空格 ---
def clean_char_and_strip(s):
    """去除非间断空格 \xa0 和首尾空格"""
    if isinstance(s, str):
        # 使用正则表达式替换 \xa0 字符，然后去除首尾空格
        return re.sub(r'\s+', ' ', s.replace('\xa0', ' ').strip())
    return s

# --- 2. 处理 Host 数据集 (Hosts) ---
print("--- 2. 清洗 Hosts 数据集 ---")
hosts_df['Year'] = hosts_df['Year'].apply(clean_char_and_strip).astype(int)

# 清洗 Host 列并分离城市和国家
hosts_df['Clean_Host'] = hosts_df['Host'].apply(clean_char_and_strip)
hosts_df = hosts_df[~hosts_df['Clean_Host'].str.contains('Cancelled')].copy()

# 分割城市和国家
hosts_df[['Host_City', 'Host_Country']] = hosts_df['Clean_Host'].str.split(', ', expand=True)

# 处理特殊情况：英国作为 Host 时的国家名是 'United Kingdom'
hosts_df['Host_Country'] = hosts_df['Host_Country'].replace('United Kingdom', 'Great Britain')

# 确保所有 Host Country 都是标准化的名称 (例如 'United States')
HOST_COUNTRY_TO_NOC = {
    'Greece': 'GRE', 'France': 'FRA', 'United States': 'USA', 'Great Britain': 'GBR',
    'Sweden': 'SWE', 'Belgium': 'BEL', 'Netherlands': 'NED', 'Germany': 'GER',
    'Finland': 'FIN', 'Australia': 'AUS', 'Italy': 'ITA', 'Japan': 'JPN',
    'Mexico': 'MEX', 'West Germany': 'FRG', 'Canada': 'CAN', 'Soviet Union': 'URS',
    'South Korea': 'KOR', 'Spain': 'ESP', 'China': 'CHN', 'Brazil': 'BRA'
}

# 从 athletes_df 中提取 Host Country 的 NOC
# 由于 hosts_df 中的 Host_Country 有时不是 NOC，这里需要一个映射关系来确定其 NOC，
# 我们使用 NOC 作为主连接键，因此将 Host Country 映射到 NOC 是必要的。
# 注意：我们使用 FRG (West Germany) 和 URS (Soviet Union) 这种历史 NOC。
hosts_df['Host_NOC'] = hosts_df['Host_Country'].map(HOST_COUNTRY_TO_NOC)
hosts_df = hosts_df[['Year', 'Host_City', 'Host_Country', 'Host_NOC']].reset_index(drop=True)
print(f"Hosts 数据集清洗完成，剩余 {hosts_df.shape[0]} 年奥运会。")

# --- 3. 处理奖牌统计数据集 (Medals) ---
print("--- 3. 清洗 Medals 数据集 ---")
# 清洗 NOC 列的 \xa0 字符
medals_df['NOC'] = medals_df['NOC'].apply(clean_char_and_strip)
medals_df['Year'] = medals_df['Year'].astype(int)
medals_df = medals_df.rename(columns={'NOC': 'Medal_NOC'})
print("Medals 数据集清洗完成。")

# --- 4. 处理项目数据 (Programs) ---
print("--- 4. 清洗 Programs 数据集 ---")
programs_df = programs_df.rename(columns={'Code': 'Discipline_Code'})
programs_df['Sport'] = programs_df['Sport'].apply(clean_char_and_strip)
programs_df['Discipline'] = programs_df['Discipline'].apply(clean_char_and_strip)

# 移除与年份无关的描述性列 (Sourced from Wikipedia, etc.)
programs_df = programs_df.iloc[:, :22] # 根据观察，前22列是数据列

# 将宽格式数据转换为长格式数据 (Year, Num_Events)
programs_long = programs_df.melt(
    id_vars=['Sport', 'Discipline', 'Discipline_Code'],
    var_name='Year',
    value_name='Num_Events'
)

# 清理年份和事件数，处理非数字的事件数（例如 '•'）
programs_long['Year'] = programs_long['Year'].apply(clean_char_and_strip)

# 移除无效年份（如 'Sports Governing Body:' 等描述性行在 melt 后会变成列名）
programs_long = programs_long[programs_long['Year'].str.isnumeric()].copy()

# 将 '•' 标记为 0 事件数（表示演示项目或取消）
programs_long['Num_Events'] = programs_long['Num_Events'].replace(r'[^\d]+', '0', regex=True)

# 确保 Year 和 Num_Events 是整数
programs_long['Year'] = programs_long['Year'].astype(int)
programs_long['Num_Events'] = pd.to_numeric(programs_long['Num_Events'], errors='coerce').fillna(0).astype(int)

# 计算每年的总事件数作为权重因子 (Total_Events_Year)
programs_total_events = programs_long.groupby('Year')['Num_Events'].sum().reset_index().rename(columns={'Num_Events': 'Total_Events_Year'})

programs_long = programs_long.merge(programs_total_events, on='Year', how='left')
programs_long = programs_long[programs_long['Num_Events'] > 0] # 移除事件数为0的行

print(f"Programs 数据集清洗完成，包含 {programs_long['Discipline_Code'].nunique()} 个 Discipline。")

# --- 5. 处理运动员数据 (Athletes) ---
print("--- 5. 清洗 Athletes 数据集 ---")
# 清洗 Team 和 NOC 列
athletes_df['Team'] = athletes_df['Team'].apply(clean_char_and_strip)
athletes_df['NOC'] = athletes_df['NOC'].apply(clean_char_and_strip)

# 清洗 City, Sport, Event 列
athletes_df['City'] = athletes_df['City'].apply(clean_char_and_strip)
athletes_df['Sport'] = athletes_df['Sport'].apply(clean_char_and_strip)
athletes_df['Event'] = athletes_df['Event'].apply(clean_char_and_strip)

# 标准化 Medals 列：将 NaT 或 None 统一为 'No Medal'
athletes_df['Medal'] = athletes_df['Medal'].fillna('No Medal')

# 确保 Year 是整数
athletes_df['Year'] = athletes_df['Year'].astype(int)
print("Athletes 数据集清洗完成。")


# --- 6. 核心连接和表格构建 ---

# 6.1. 构建 综合奥运历史表 (oly_history_full) - 模型一基础
print("--- 6.1. 构建 综合奥运历史表 (oly_history_full) ---")
# 从 Medals 表开始，它包含奖牌总数
oly_history_full = medals_df.copy()

# 1. 连接 Host 信息
oly_history_full = pd.merge(oly_history_full, hosts_df, on='Year', how='left')

# 2. 标记 Is_Host（注意：Medal_NOC 和 Host_NOC 必须匹配）
oly_history_full['Is_Host'] = (oly_history_full['Medal_NOC'] == oly_history_full['Host_NOC']).fillna(False)

# 3. 连接 Total_Events_Year 作为权重因子
oly_history_full = pd.merge(oly_history_full, programs_total_events, on='Year', how='left')

# 重命名为 Standard_NOC，方便后续使用
oly_history_full = oly_history_full.rename(columns={'Medal_NOC': 'Standard_NOC',
                                                    'Total': 'Total_Medals'})
# 选取最终列
oly_history_full = oly_history_full[['Year', 'Standard_NOC', 'Host_City', 'Host_Country', 'Is_Host',
                                     'Gold', 'Silver', 'Bronze', 'Total_Medals', 'Total_Events_Year']]
# 填充缺失值（如 Total_Events_Year 可能有 NaN）
oly_history_full['Total_Events_Year'] = oly_history_full['Total_Events_Year'].fillna(0)
oly_history_full.to_csv('oly_history_full.csv', index=False)
print("-> oly_history_full.csv (模型一/二基础) 创建完成。")


# 6.2. 构建 项目-事件详细表 (oly_program_events) - 模型二项目结构基础
print("--- 6.2. 构建 项目-事件详细表 (oly_program_events) ---")
# Programs_long 已经是我们需要的表
oly_program_events = programs_long.copy()
oly_program_events.to_csv('oly_program_events.csv', index=False)
print("-> oly_program_events.csv (模型二项目结构基础) 创建完成。")


# 6.3. 构建 国家/地区-项目奖牌明细表 (noc_discipline_medals) - 模型二/三基础
print("--- 6.3. 构建 国家/地区-项目奖牌明细表 (noc_discipline_medals) ---")
noc_discipline_medals = athletes_df.copy()

# 增加 Medals 状态编码
# 1 = 奖牌 (Gold/Silver/Bronze)，0 = 无奖牌
noc_discipline_medals['Medal_Count'] = noc_discipline_medals['Medal'].apply(lambda x: 1 if x != 'No Medal' else 0)

# 重命名列
noc_discipline_medals = noc_discipline_medals.rename(columns={'NOC': 'Standard_NOC'})

# 筛选关键列
noc_discipline_medals = noc_discipline_medals[['Year', 'Standard_NOC', 'Sport', 'Event', 'Medal', 'Medal_Count', 'Name', 'Sex', 'City']]

# 对于模型二，我们可能需要汇总每个国家在每个 Sport/Event 上的奖牌数
# 例如：USA 在 'Athletics' 上的总金牌数
noc_discipline_medals_agg = noc_discipline_medals[noc_discipline_medals['Medal_Count'] == 1].groupby(
    ['Year', 'Standard_NOC', 'Sport', 'Event', 'Medal']
).size().reset_index(name='Medal_Quantity')
# 注意：这里 Medal_Quantity 通常是 1，除非是双人或多人项目，
# 但为了保持和 medal_counts 表的一致性（每个奖牌算一次），我们直接使用原始表即可。

noc_discipline_medals.to_csv('noc_discipline_medals.csv', index=False)
print("-> noc_discipline_medals.csv (模型二/三基础) 创建完成。")


# 6.4. 教练效应分析表 (coach_effect_analysis)
# 此表是基于奖牌跃迁分析得出的，现在无法生成。
print("--- 6.4. 教练效应分析表 (coach_effect_analysis) 仅在后续分析中生成 ---")
print("它需要基于 'oly_history_full.csv' 或 'noc_discipline_medals.csv' 进行奖牌跃迁侦测，并结合外部教练数据。")

print("\n🎉 数据清洗和核心表构建完成。")