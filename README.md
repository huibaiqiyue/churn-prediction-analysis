📊 Telecom Customer Churn Analysis (电信客户流失预测分析)

📝 项目简介
本项目基于真实的电信运营商客户数据，利用 Python 进行全流程的数据分析与挖掘。项目旨在通过探索性数据分析（EDA）识别客户流失的关键特征，并构建机器学习模型（逻辑回归与决策树）来预测客户流失风险，为业务部门制定挽留策略提供数据支持。

🛠️ 技术栈
编程语言: Python 3.13
数据处理: Pandas, NumPy
数据可视化: Matplotlib, Seaborn
机器学习: Scikit-Learn (Logistic Regression, Decision Tree)

📂 项目结构
text
telecom-churn-analysis/
├── assets/             # 📷 存放生成的分析图表与模型可视化结果
├── data/               # 💾 存放原始数据集及清洗后的中间数据
├── docs/               # 📄 存放 CSDN 博客草稿及相关文档
├── src/                # 💻 核心代码脚本
│   ├── clean_churn_data.py      # 数据清洗与预处理
│   ├── analyze_churn.py       # 探索性数据分析与可视化
│   └── model_churn.py     # 模型训练、评估与特征重要性分析
├── requirements.txt    # 📦 项目依赖库列表
└── README.md           # 📘 项目说明文档

🚀 快速开始

环境配置
确保已安装 Python 3.13+，然后安装依赖：
bash
pip install -r requirements.txt

运行流程
请按照以下顺序运行 src 目录下的脚本：

数据清洗 (clean_churn_data.py):
    加载 data/ 中的原始数据。
    处理缺失值、异常值及数据类型转换。
    输出清洗后的数据至 data/WA_Fn-UseC_-Telco-Customer-Churn_cleaned.csv/。

探索性分析 (analyze_churn.py):
    分析不同合约类型、支付方式、月费对流失率的影响。
    生成关键洞察图表，保存至 assets/。

建模与评估 (model_churn.py):
    特征工程与数据集划分。
    训练 逻辑回归 与 决策树 模型。
    输出混淆矩阵、特征重要性排序及决策树可视化图。

📈 核心分析结论

关键流失因素 (Key Findings)
通过对数据的深入挖掘，我们发现以下特征与高流失率强相关：
合约类型: Month-to-month（按月付费）用户的流失率显著高于长期合约用户。
在网时长: 新用户（0-12个月）是流失的高危人群，随着在网时长增加，流失率呈下降趋势。
支付方式: 使用 Electronic check（电子支票）支付的用户流失率最高。

模型表现 (Model Performance)
我们对比了两种经典算法的表现：
逻辑回归 (Logistic Regression): 能够较好地解释特征系数，发现“月费”和“在网时长”是主要影响因子。
决策树 (Decision Tree): 具有极强的可解释性，能够清晰地展示出分类规则（如：TotalCharges <= 19.5 且 Contract == Month-to-month 时极易流失）。
(更多详细图表请查看 assets/ 文件夹)

📄 相关文章
本项目的详细分析过程与代码解读已整理成技术博客：
[CSDN博客链接] (https://blog.csdn.net/m0_73568782/article/details/162642908?fromshare=blogdetail&sharetype=blogdetail&sharerId=162642908&sharerefer=PC&sharesource=m0_73568782&sharefrom=from_link)

📜 许可证
本项目仅供学习与交流使用。