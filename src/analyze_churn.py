# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 设置中文显示（避免中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用于Windows显示中文
plt.rcParams['axes.unicode_minus'] = False   # 解决负号显示问题

# 读取清洗后的数据
df = pd.read_csv('D:/数据分析项目/1/WA_Fn-UseC_-Telco-Customer-Churn_cleaned.csv', encoding='utf-8-sig')

# 确保 Churn 是数值类型
df['Churn'] = df['Churn'].astype(int)

# ==================== 1. 宏观概览：整体流失率 ====================
churn_rate = df['Churn'].mean()
print(f"▶ 整体流失率：{churn_rate:.2%}（即每{round(1/churn_rate) if churn_rate>0 else 'N/A'}个客户约有1个流失）")

# ==================== 2. 用户画像分析 ====================
print("\n▶ 用户画像分析（流失率对比）：")
# 性别
gender_churn = df.groupby('gender')['Churn'].mean()
print(f"  - 男性流失率：{gender_churn['Male']:.2%}，女性流失率：{gender_churn['Female']:.2%}")

# 老年人
senior_churn = df.groupby('SeniorCitizen')['Churn'].mean()
print(f"  - 老年人(1)流失率：{senior_churn[1]:.2%}，非老年人(0)流失率：{senior_churn[0]:.2%}")

# 伴侣
partner_churn = df.groupby('Partner')['Churn'].mean()
print(f"  - 有伴侣流失率：{partner_churn['Yes']:.2%}，无伴侣流失率：{partner_churn['No']:.2%}")

# 家属
dependents_churn = df.groupby('Dependents')['Churn'].mean()
print(f"  - 有家属流失率：{dependents_churn['Yes']:.2%}，无家属流失率：{dependents_churn['No']:.2%}")

# ==================== 3. 核心归因分析 ====================
print("\n▶ 核心归因分析：")

# 3.1 费用敏感度
print("\n  ① 月费与总费用（流失 vs 留存）：")
monthly_mean = df.groupby('Churn')['MonthlyCharges'].mean()
total_mean = df.groupby('Churn')['TotalCharges'].mean()
print(f"     - 月费均值：流失组 ${monthly_mean[1]:.2f}，留存组 ${monthly_mean[0]:.2f}")
print(f"     - 总费均值：流失组 ${total_mean[1]:.2f}，留存组 ${total_mean[0]:.2f}")

# 3.2 合约与在网时长
print("\n  ② 合约类型与流失率：")
contract_churn = df.groupby('Contract')['Churn'].mean()
for ctype, rate in contract_churn.items():
    print(f"     - {ctype}：{rate:.2%}")

print("\n  ③ 在网时长（按月分段）与流失率：")
df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], labels=['0-12月', '13-24月', '25-48月', '49-72月'])
tenure_churn = df.groupby('tenure_group', observed=False)['Churn'].mean()
for seg, rate in tenure_churn.items():
    print(f"     - {seg}：{rate:.2%}")

# 3.3 增值服务捆绑效应
print("\n  ④ 增值服务（OnlineSecurity / TechSupport）与流失率：")
security_churn = df.groupby('OnlineSecurity')['Churn'].mean()
tech_churn = df.groupby('TechSupport')['Churn'].mean()
print(f"     - OnlineSecurity：有 {security_churn.get('Yes', 0):.2%}，无 {security_churn.get('No', 0):.2%}")
print(f"     - TechSupport：有 {tech_churn.get('Yes', 0):.2%}，无 {tech_churn.get('No', 0):.2%}")

# ==================== 4. 支付与账单分析 ====================
print("\n▶ 支付与账单分析：")
payment_churn = df.groupby('PaymentMethod')['Churn'].mean()
print("  各支付方式流失率：")
for method, rate in payment_churn.items():
    print(f"     - {method}：{rate:.2%}")

paperless_churn = df.groupby('PaperlessBilling')['Churn'].mean()
print(f"  无纸化账单 Yes：{paperless_churn['Yes']:.2%}，No：{paperless_churn['No']:.2%}")

# ==================== 5. 高阶分析：流失用户聚类（K-Means） ====================
print("\n▶ 高阶分析：对流失用户进行聚类（K-Means，k=3）")
churned = df[df['Churn'] == 1].copy()
# 选取数值特征：tenure, MonthlyCharges, TotalCharges
features = churned[['tenure', 'MonthlyCharges', 'TotalCharges']]
# 标准化
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
churned['Cluster'] = kmeans.fit_predict(scaled)
# 统计各簇特征均值
cluster_summary = churned.groupby('Cluster')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean()
print("各聚类簇的均值特征：")
print(cluster_summary)

# ==================== 6. 可视化图表绘制（保存为PNG） ====================
print("\n▶ 正在生成可视化图表...")

# 创建图形画布（2行3列）
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('电信客户流失分析关键图表', fontsize=20)

# 图1：流失率 vs 合约类型
sns.barplot(x=contract_churn.index, y=contract_churn.values, ax=axes[0,0], palette='Reds_d')
axes[0,0].set_title('不同合约类型的流失率')
axes[0,0].set_ylabel('流失率')
axes[0,0].set_xlabel('合约类型')

# 图2：流失率 vs 在网时长分组
sns.barplot(x=tenure_churn.index, y=tenure_churn.values, ax=axes[0,1], palette='Blues_d')
axes[0,1].set_title('不同在网时长的流失率')
axes[0,1].set_ylabel('流失率')
axes[0,1].set_xlabel('在网时长')

# 图3：流失率 vs 支付方式
sns.barplot(x=payment_churn.index, y=payment_churn.values, ax=axes[0,2], palette='Greens_d')
axes[0,2].set_title('不同支付方式的流失率')
axes[0,2].set_ylabel('流失率')
axes[0,2].set_xlabel('支付方式')
axes[0,2].tick_params(axis='x', rotation=30)

# 图4：月费箱线图（流失 vs 留存）
sns.boxplot(x='Churn', y='MonthlyCharges', data=df, ax=axes[1,0], palette='Set2')
axes[1,0].set_title('月费分布（0-留存，1-流失）')
axes[1,0].set_xticklabels(['留存', '流失'])

# 图5：总费箱线图（流失 vs 留存）
sns.boxplot(x='Churn', y='TotalCharges', data=df, ax=axes[1,1], palette='Set2')
axes[1,1].set_title('总费分布（0-留存，1-流失）')
axes[1,1].set_xticklabels(['留存', '流失'])

# 图6：增值服务（OnlineSecurity）与流失率
# 先计算 OnlineSecurity 各选项的流失率
os_churn = df.groupby('OnlineSecurity')['Churn'].mean().reset_index()
sns.barplot(x='OnlineSecurity', y='Churn', data=os_churn, ax=axes[1,2], palette='Purples_d')
axes[1,2].set_title('OnlineSecurity 与流失率')
axes[1,2].set_ylabel('流失率')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('D:/数据分析项目/1/churn_analysis_charts.png', dpi=300)
print("图表已保存至：D:/数据分析项目/1/churn_analysis_charts.png")
plt.show()

print("\n✅ 分析完成！")