import pandas as pd
import datetime as dt
import os

def load_data(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    data = pd.read_csv(file_path)

    # Ensure correct data types
    data['OrderDate'] = pd.to_datetime(data['OrderDate'], format='%d-%m-%Y', errors='coerce')
    data = data.dropna(subset=['OrderDate'])  # Drop rows with invalid dates

    data['GrandTotal'] = pd.to_numeric(data['GrandTotal'], errors='coerce').fillna(0)
    data['OrderID'] = pd.to_numeric(data['OrderID'], errors='coerce').fillna(0).astype(int)

    return data

def calculate_rfm(data):
    NOW = dt.datetime(2025, 4, 23)
    
    rfmTable = data.groupby('Email').agg({
        'OrderDate': lambda x: (NOW - x.max()).days if not x.isnull().all() else None,
        'OrderID': 'count',
        'GrandTotal': 'sum'
    }).reset_index()

    # Rename columns
    rfmTable.columns = ['Email', 'Recency', 'Frequency', 'Monetary']

    # Convert to numeric and drop any remaining NaN rows
    rfmTable = rfmTable.dropna()
    rfmTable['Recency'] = pd.to_numeric(rfmTable['Recency'], errors='coerce').fillna(0)
    rfmTable['Frequency'] = pd.to_numeric(rfmTable['Frequency'], errors='coerce').fillna(0)
    rfmTable['Monetary'] = pd.to_numeric(rfmTable['Monetary'], errors='coerce').fillna(0)

    # Compute quantiles
    numeric_cols = ['Recency', 'Frequency', 'Monetary']
    rfmTable[numeric_cols] = rfmTable[numeric_cols].apply(pd.to_numeric, errors='coerce')
    quantiles = rfmTable[numeric_cols].quantile(q=[0.25, 0.5, 0.75]).to_dict()

    def RClass(x, p, d):
        if x <= d[p][0.25]:
            return 1
        elif x <= d[p][0.50]:
            return 2
        elif x <= d[p][0.75]:
            return 3
        else:
            return 4

    def FMClass(x, p, d):
        if x <= d[p][0.25]:
            return 4
        elif x <= d[p][0.50]:
            return 3
        elif x <= d[p][0.75]:
            return 2
        else:
            return 1

    rfmTable['R'] = rfmTable['Recency'].apply(RClass, args=('Recency', quantiles))
    rfmTable['F'] = rfmTable['Frequency'].apply(FMClass, args=('Frequency', quantiles))
    rfmTable['M'] = rfmTable['Monetary'].apply(FMClass, args=('Monetary', quantiles))

    rfmTable['RFM_Segment'] = rfmTable['R'].astype(str) + rfmTable['F'].astype(str) + rfmTable['M'].astype(str)
    rfmTable['RFM_Score'] = rfmTable[['R', 'F', 'M']].sum(axis=1)

    # Select top customers
    top_customers = rfmTable[rfmTable['RFM_Score'] >= 9].copy()
    if not top_customers.empty:
        top_customers['Coupon_Code'] = ['COUPON' + str(i).zfill(4) for i in range(1, len(top_customers) + 1)]
    
    return top_customers

def visualize_data(data):
    stats = data.describe()
    top_emails = data.groupby('Email').size().reset_index(name='counts').sort_values(by='counts', ascending=False).head(10)
    return stats, top_emails

