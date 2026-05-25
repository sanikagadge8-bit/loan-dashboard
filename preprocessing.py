# utils/preprocessing.py
import pandas as pd
import numpy as np

def transform_input(row_dict, encoders, feature_columns):
    df = pd.DataFrame([row_dict])

    # Feature engineering
    if 'ApplicantIncome' in df.columns and 'CoapplicantIncome' in df.columns:
        df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
        df['ApplicantIncomeLog'] = np.log1p(df['ApplicantIncome'])
    if 'LoanAmount' in df.columns:
        df['LoanAmount_log'] = np.log1p(df['LoanAmount'])

    # Encode categoricals
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str)
            if df[col].iloc[0] not in le.classes_:
                le.classes_ = np.append(le.classes_, df[col].iloc[0])
            df[col] = le.transform(df[col])

    # Ensure all columns exist
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    return df[feature_columns]
