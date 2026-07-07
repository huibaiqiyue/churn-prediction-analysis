# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.feature_selection import SelectFromModel
import matplotlib.pyplot as plt
import matplotlib

# ================= 核心修复代码 =================
# 1. 强制设置中文字体为黑体 (SimHei)
plt.rcParams['font.sans-serif'] = ['SimHei'] 
# 2. 解决负号 '-' 显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False  
# ==============================================
# 设置随机种子
SEED = 42
np.random.seed(SEED)

# 1. 读取清洗后的数据
df = pd.read_csv('D:/数据分析项目/1/WA_Fn-UseC_-Telco-Customer-Churn_cleaned.csv', encoding='utf-8-sig')
df['Churn'] = df['Churn'].astype(int)

print("数据形状：", df.shape)
print("流失率：{:.2%}".format(df['Churn'].mean()))

# ==================== 2. 特征工程 ====================
# 复制一份，避免修改原数据
data = df.copy()

# 2.1 剔除 customerID（非预测特征）
data.drop('customerID', axis=1, inplace=True)

# 2.2 将二元分类变量映射为 0/1
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
# gender: Female->0, Male->1 (或反过来，不影响)
gender_map = {'Female': 0, 'Male': 1}
for col in binary_cols:
    if col == 'gender':
        data[col] = data[col].map(gender_map)
    else:
        data[col] = data[col].map({'No': 0, 'Yes': 1})

# 2.3 处理多分类变量（One-Hot Encoding）
multi_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
              'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
              'Contract', 'PaymentMethod']

# 但注意：MultipleLines 的 'No phone service' 和 'No' 可视为等效，但One-Hot会自动处理
data = pd.get_dummies(data, columns=multi_cols, drop_first=False)  # drop_first 保留全信息

# 2.4 处理 SeniorCitizen 已经是 0/1，无需处理；tenure, MonthlyCharges, TotalCharges 已经是数值

# 查看特征数量
print("特征总数（含目标）：", data.shape[1])

# ==================== 3. 划分特征和目标 ====================
X = data.drop('Churn', axis=1)
y = data['Churn']

# 划分训练集和测试集（分层抽样，保持流失比例）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)

print(f"训练集大小：{len(X_train)}，测试集大小：{len(X_test)}")
print(f"训练集流失率：{y_train.mean():.2%}，测试集流失率：{y_test.mean():.2%}")

# ==================== 4. 特征标准化（用于逻辑回归） ====================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 保留特征名称（用于后续系数展示）
feature_names = X.columns.tolist()

# ==================== 5. 逻辑回归模型 ====================
print("\n========== 逻辑回归 ==========")
lr = LogisticRegression(random_state=SEED, max_iter=1000, class_weight='balanced')  # 平衡类别权重，提升召回
lr.fit(X_train_scaled, y_train)

# 预测
y_pred_lr = lr.predict(X_test_scaled)
y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]  # 正类概率

# 评估
print("\n分类报告（逻辑回归）：")
print(classification_report(y_test, y_pred_lr, target_names=['留存(0)', '流失(1)']))

# 特别关注召回率
recall_lr = classification_report(y_test, y_pred_lr, output_dict=True)['1']['recall']
print(f"▶ 流失类召回率 (Recall) : {recall_lr:.2%}")

# 特征重要性：逻辑回归系数（绝对值越大越重要）
coef_abs = np.abs(lr.coef_[0])
coef_df = pd.DataFrame({'feature': feature_names, 'coef_abs': coef_abs})
coef_df = coef_df.sort_values('coef_abs', ascending=False)
print("\n逻辑回归 Top 10 重要特征（系数绝对值）：")
print(coef_df.head(10))

# ==================== 6. 决策树模型 ====================
print("\n========== 决策树 ==========")
# 限制深度和最小叶节点以防止过拟合，同时保持可解释性
dt = DecisionTreeClassifier(
    max_depth=5,               # 控制树深度，方便可视化
    min_samples_split=50,
    min_samples_leaf=20,
    class_weight='balanced',   # 提升召回
    random_state=SEED
)
dt.fit(X_train, y_train)  # 决策树不需要标准化

y_pred_dt = dt.predict(X_test)
y_proba_dt = dt.predict_proba(X_test)[:, 1]

print("\n分类报告（决策树）：")
print(classification_report(y_test, y_pred_dt, target_names=['留存(0)', '流失(1)']))

recall_dt = classification_report(y_test, y_pred_dt, output_dict=True)['1']['recall']
print(f"▶ 流失类召回率 (Recall) : {recall_dt:.2%}")

# 特征重要性：决策树的 feature_importances_
importances = dt.feature_importances_
imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
imp_df = imp_df.sort_values('importance', ascending=False)
print("\n决策树 Top 10 重要特征：")
print(imp_df.head(10))

# ==================== 7. 特征重要性可视化对比（优化标签） ====================
# 将特征名缩短（去掉前缀或简化）
def shorten_feature(name):
    # 增强版映射字典，覆盖了所有可能的 One-Hot 特征
    mapping = {
        # --- 基础特征 ---
        'gender': '性别',
        'SeniorCitizen': '老年人',
        'Partner': '有伴侣',
        'Dependents': '有家属',
        'tenure': '在网时长',
        'PhoneService': '有电话服务',
        'PaperlessBilling': '无纸化账单',
        'MonthlyCharges': '月费',
        'TotalCharges': '总费用',
        
        # --- 合约类型 ---
        'Contract_Month-to-month': '按月付费',
        'Contract_One year': '一年合约',
        'Contract_Two year': '两年合约',
        
        # --- 网络服务 ---
        'InternetService_Fiber optic': '光纤',
        'InternetService_DSL': 'DSL',
        'InternetService_No': '无网络服务',
        
        # --- 支付方式 ---
        'PaymentMethod_Electronic check': '电子支票',
        'PaymentMethod_Mailed check': '邮寄支票',
        'PaymentMethod_Bank transfer (automatic)': '银行转账',
        'PaymentMethod_Credit card (automatic)': '信用卡支付',
        
        # --- 增值服务 (Yes/No/No internet service/No phone service) ---
        # 这里使用模糊匹配或穷举，为了简单，我们处理最常见的后缀
        'MultipleLines_Yes': '有多条线路',
        'MultipleLines_No': '无多条线路',
        
        'OnlineSecurity_Yes': '有网络安全',
        'OnlineSecurity_No': '无网络安全',
        
        'OnlineBackup_Yes': '有在线备份',
        'OnlineBackup_No': '无在线备份',
        
        'DeviceProtection_Yes': '有设备保护',
        'DeviceProtection_No': '无设备保护',
        
        'TechSupport_Yes': '有技术支持',
        'TechSupport_No': '无技术支持',
        
        'StreamingTV_Yes': '有流媒体电视',
        'StreamingTV_No': '无流媒体电视',
        
        'StreamingMovies_Yes': '有流媒体电影',
        'StreamingMovies_No': '无流媒体电影',
    }

    # 1. 优先查表
    if name in mapping:
        return mapping[name]
    
    # 2. 兜底处理：如果没在表里，尝试把下划线变空格，并去掉常见的 "No internet service" 后缀
    # 这样能把 "OnlineBackup No internet service" 变成 "OnlineBackup No internet service" -> 还是英文
    # 所以我们需要更智能的兜底
    
    clean_name = name.replace('_', ' ')
    
    # 针对那些 "No internet service" 的特征进行统一汉化
    if "No internet service" in clean_name:
        base_feat = clean_name.replace(" No internet service", "")
        # 简单的翻译映射
        base_map = {
            "OnlineBackup": "在线备份", 
            "OnlineSecurity": "网络安全", 
            "TechSupport": "技术支持", 
            "StreamingTV": "流媒体电视", 
            "StreamingMovies": "流媒体电影",
            "DeviceProtection": "设备保护"
        }
        cn_base = base_map.get(base_feat, base_feat)
        return f"{cn_base} (无网络)"

    if "No phone service" in clean_name:
         base_feat = clean_name.replace(" No phone service", "")
         return f"{base_feat} (无电话)"

    return clean_name

# 获取逻辑回归 top 15
top_lr = coef_df.head(15).copy()
top_lr['short'] = top_lr['feature'].apply(shorten_feature)

# 决策树 top 15
top_dt = imp_df.head(15).copy()
top_dt['short'] = top_dt['feature'].apply(shorten_feature)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))  # 加宽画布

# 逻辑回归
axes[0].barh(top_lr['short'], top_lr['coef_abs'], color='steelblue')
axes[0].set_title('逻辑回归特征重要性 (系数绝对值)', fontsize=14)
axes[0].invert_yaxis()
axes[0].tick_params(labelsize=11)

# 决策树
axes[1].barh(top_dt['short'], top_dt['importance'], color='coral')
axes[1].set_title('决策树特征重要性 (Gini 增益)', fontsize=14)
axes[1].invert_yaxis()
axes[1].tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('D:/数据分析项目/1/feature_importance_clean.png', dpi=300, bbox_inches='tight')
print("特征重要性对比图（优化标签）已保存：D:/数据分析项目/1/feature_importance_clean.png")
plt.show()
# ==================== 8. 决策树可视化 (Matplotlib 防重叠优化版) ====================
print("\n正在绘制优化版决策树...")

# 1. 准备特征名列表（使用你已经写好的 shorten_feature 函数）
tree_feature_names = [shorten_feature(f) for f in feature_names]

# 2. 设置画布：核心是 figsize 要足够大！
# 对于深度为4-5的树，建议宽度至少 30，高度 15-20
plt.figure(figsize=(48, 15)) 

# 3. 绘图参数详解
plot_tree(
    dt, 
    feature_names=tree_feature_names, 
    class_names=['留存', '流失'], 
    filled=True,          # 填充颜色
    rounded=True,         # 圆角矩形
    fontsize=8,          # 字号：根据画布大小调整，太小看不清，太大易重叠
    proportion=False,     # False显示样本绝对数量，True显示比例（推荐False，数字更短）
    impurity=True,        # True显示基尼系数，如果还觉得挤，可以设为False
    max_depth=4           # 限制显示深度，太深了下面肯定重叠
)

# 4. 添加标题并保存
plt.title('Customer Churn Decision Tree (Optimized Layout)', fontsize=24, pad=20)

# 5. 保存高清大图
# bbox_inches='tight' 非常重要，它能自动裁剪掉多余的白边，防止图片被截断
plt.savefig('D:/数据分析项目/1/decision_tree_matplotlib_huge.png', 
            dpi=300, 
            bbox_inches='tight', 
            facecolor='white')

print("✅ 优化版决策树已保存至：D:/数据分析项目/1/decision_tree_matplotlib_huge.png")
plt.show()

# ==================== 9. 混淆矩阵（不变，已是英文） ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_lr, ax=ax1, cmap='Blues',
                                        display_labels=['Not Churn', 'Churn'])
ax1.set_title('Logistic Regression')
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_dt, ax=ax2, cmap='Greens',
                                        display_labels=['Not Churn', 'Churn'])
ax2.set_title('Decision Tree')
plt.tight_layout()
plt.savefig('D:/数据分析项目/1/confusion_matrices_clean.png', dpi=300)
print("混淆矩阵图已保存")
plt.show()
# ==================== 10. 关键结论输出 ====================
print("\n========== 建模关键结论 ==========")
print(f"1. 逻辑回归召回率：{recall_lr:.2%}，决策树召回率：{recall_dt:.2%}")
print("2. 两个模型最重要的特征均指向：合约类型（Contract_Month-to-month）和在网时长（tenure）")
print("3. 决策树根节点分裂特征：", imp_df.iloc[0]['feature'])
print("4. 建议在流失预警业务中，优先关注'按月付费'且'tenure小于12个月'的用户群体。")