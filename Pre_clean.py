import pandas as pd

medals_df = pd.read_csv('2025_Problem_C_Data/summerOly_medal_counts.csv')
athletes_df = pd.read_csv('2025_Problem_C_Data/summerOly_athletes.csv')
hosts_df = pd.read_csv('2025_Problem_C_Data/summerOly_hosts.csv')
programs_df = pd.read_csv(
    '2025_Problem_C_Data/summerOly_programs.csv',
    encoding="latin1"
)

print("数据加载成功。")

# 2. 提取并检查 athletes_df 中的 'NOC' 和 'Team' 唯一值

# 2.1 统计 Team 列中出现次数最多的前 100 个国家/地区名称
print("--- 输出 A-1: athletes_df 中 'Team' 列出现次数最多的前 100 个唯一值 ---")
unique_teams = athletes_df['Team'].value_counts().head(100).index.tolist()
print(unique_teams)
print("\n" + "="*50 + "\n")


# 2.2 统计 medals_df 中 'NOC' 列的唯一值
print("--- 输出 A-2: medals_df 中 'NOC' 列的所有唯一值 ---")
unique_nocs_medals = medals_df['NOC'].unique().tolist()
print(unique_nocs_medals)
print("\n" + "="*50 + "\n")


# 2.3 统计 hosts_df 中 'Host' 列的唯一值
print("--- 输出 A-3: hosts_df 中 'Host' 列的唯一值 (用于提取 Host Country) ---")
unique_hosts = hosts_df['Host'].unique().tolist()
print(unique_hosts)

# 2. 提取并检查 athletes_df 中的 'NOC' 和 'Team' 唯一值

# 2.1 统计 Team 列中出现次数最多的前 100 个国家/地区名称
print("--- 输出 A-1: athletes_df 中 'Team' 列出现次数最多的前 100 个唯一值 ---")
unique_teams = athletes_df['Team'].value_counts().head(100).index.tolist()
print(unique_teams)
print("\n" + "="*50 + "\n")


# 2.2 统计 medals_df 中 'NOC' 列的唯一值
print("--- 输出 A-2: medals_df 中 'NOC' 列的所有唯一值 ---")
unique_nocs_medals = medals_df['NOC'].unique().tolist()
print(unique_nocs_medals)
print("\n" + "="*50 + "\n")


# 2.3 统计 hosts_df 中 'Host' 列的唯一值
print("--- 输出 A-3: hosts_df 中 'Host' 列的唯一值 (用于提取 Host Country) ---")
unique_hosts = hosts_df['Host'].unique().tolist()
print(unique_hosts)

# 3. 生成 Team -> NOC 映射表，找出潜在的一对多关系 (输出 B)

# 确保每个 'Team' 名称只对应一个 'NOC' 代码（这是理想情况）
# 提取所有 Team 和 NOC 的配对
team_noc_mapping = athletes_df[['Team', 'NOC']].drop_duplicates().sort_values(by='Team')

# 查找同一个 'Team' 名称是否被分配了多个 'NOC' 代码
# 找出 Team 列有重复值的行
duplicate_teams = team_noc_mapping[team_noc_mapping.duplicated(subset=['Team'], keep=False)]

print("--- 输出 B: 需要您核对的 Team -> NOC 映射表 (如果为空则说明映射一致性好) ---")
if duplicate_teams.empty:
    print("恭喜！在 athletes_df 中，每个 Team 名称似乎都只对应一个 NOC 代码，没有发现明显的 Team 名称不一致问题。")
else:
    print("以下是同一个 Team 名称对应多个 NOC 代码的列表，您需要确认哪一个 NOC 是正确的标准代码：")
    print(duplicate_teams)
print("\n" + "="*50 + "\n")

# 4. 生成用于标准化 Team 列的映射表 (输出 C)

# 提取 Team 名称和最常对应的 NOC 代码
# 找出每个 Team 名称最常见的 NOC 代码作为其标准代码
standard_mapping = athletes_df.groupby('Team')['NOC'].agg(lambda x: x.mode()[0]).reset_index()

# 筛选出 NOC 代码与其 Team 名称明显不同的情况（例如，名称是 "United States"，NOC 是 "USA"）
# 这一步是为了让您关注那些 Team 名称和 NOC 代码看起来不一致的条目，以便您手动核对。
standard_mapping['Team_Start'] = standard_mapping['Team'].str[:3]
potential_mismatches = standard_mapping[standard_mapping['NOC'] != standard_mapping['Team_Start']]

# 我们将输出完整的映射表，方便您统一核对
print("--- 输出 C: 完整的 Team -> 标准 NOC 映射表 (请注意检查 Team 名称和 NOC 代码差异大的条目) ---")
print(standard_mapping[['Team', 'NOC']])