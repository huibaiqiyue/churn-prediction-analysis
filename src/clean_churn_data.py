import pandas as pd
import numpy as np

def clean_churn_data(file_path, output_path=None):
    """
    清洗电信客户流失数据集（WA_Fn-UseC_-Telco-Customer-Churn.csv）
    
    Parameters:
        file_path (str): 原始数据文件路径
        output_path (str, optional): 清洗后数据的保存路径（若提供则保存为CSV）
    
    Returns:
        pd.DataFrame: 清洗后的DataFrame
    """
    # -------------------- 1. 读取数据 --------------------
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    print(f"原始数据形状: {df.shape}")
    
    # -------------------- 2. 去除列名前后空格 --------------------
    df.columns = df.columns.str.strip()
    print("列名已去除前后空格")
    
    # -------------------- 3. 唯一性校验：customerID去重 --------------------
    initial_rows = len(df)
    df = df.drop_duplicates(subset='customerID', keep='first')
    dup_count = initial_rows - len(df)
    if dup_count > 0:
        print(f"发现并删除了 {dup_count} 条重复的 customerID 记录")
    
    # -------------------- 4. 处理隐藏的脏数据：TotalCharges --------------------
    # 4.1 先尝试将 TotalCharges 转为数值，非数值（含空格）转为 NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # 4.2 找出 TotalCharges 为 NaN 的记录（通常是 tenure=0 的新用户）
    nan_total_mask = df['TotalCharges'].isna()
    nan_count = nan_total_mask.sum()
    if nan_count > 0:
        print(f"发现 {nan_count} 条 TotalCharges 为空的记录，这些记录 tenure 均为 0，正在处理...")
        
        # 业务洞察：这些用户的 tenure 应为 0，但为了后续建模（如使用 tenure 作为数值特征），
        # 将 tenure 从 0 改为 1（代表已入网1个月），并将 TotalCharges 填充为 MonthlyCharges
        df.loc[nan_total_mask, 'tenure'] = 1
        df.loc[nan_total_mask, 'TotalCharges'] = df.loc[nan_total_mask, 'MonthlyCharges']
        print(f"已将 {nan_count} 条记录的 tenure 设为 1，TotalCharges 填充为 MonthlyCharges")
    
    # 确保 TotalCharges 为浮点类型
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    
    # -------------------- 5. 目标变量映射：Churn -> 0/1 --------------------
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
        # 检查是否有其他值
        if df['Churn'].isna().any():
            print("警告: Churn 列中存在非 'Yes'/'No' 的值，已转为 NaN，请检查原始数据")
        df['Churn'] = df['Churn'].astype('Int8')  # 使用可空整数类型
        print("Churn 已映射为 0 (No) 和 1 (Yes)")
    
    # -------------------- 6. 完整性校验：检查缺失值 --------------------
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        print("发现缺失值，具体如下：")
        print(missing_counts[missing_counts > 0])
        # 此处可根据业务逻辑决定处理方式，例如：
        # - 若某列缺失极少可删除行，或填充众数/中位数
        # - 这里仅报告，不自动处理，留待后续决策
    else:
        print("恭喜！所有列均无缺失值。")
    
    # -------------------- 7. 合法性校验：数值列检查 --------------------
    # 7.1 tenure 范围：通常 0~72（但我们已经将0改为1，因此最小应为1）
    if (df['tenure'] < 0).any():
        print("警告: tenure 存在负值，请检查")
    if (df['tenure'] > 72).any():  # 常见最大月份
        print("注意: tenure 有超过72的值，请确认业务合理性")
    
    # 7.2 MonthlyCharges 非负
    if (df['MonthlyCharges'] < 0).any():
        print("警告: MonthlyCharges 存在负值，请检查")
    
    # 7.3 TotalCharges 非负
    if (df['TotalCharges'] < 0).any():
        print("警告: TotalCharges 存在负值，请检查")
    
    # -------------------- 8. 输出清洗结果统计 --------------------
    print(f"清洗后数据形状: {df.shape}")
    print("数据类型：")
    print(df.dtypes)
    
    # 保存清洗后的数据（可选）
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"清洗后数据已保存至: {output_path}")
    
    return df


# -------------------- 使用示例 --------------------
if __name__ == "__main__":
    # 使用正斜杠，避免转义烦恼，且Windows/Linux通用
    input_file = 'D:/数据分析项目/1/WA_Fn-UseC_-Telco-Customer-Churn.csv'
    output_file = 'D:/数据分析项目/1/WA_Fn-UseC_-Telco-Customer-Churn_cleaned.csv'
    cleaned_df = clean_churn_data(input_file, output_file)
    
    print("\n清洗后数据预览：")
    print(cleaned_df.head())