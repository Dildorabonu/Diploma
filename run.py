import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Faylni yuklash
file_path = 'data.xlsx'
df = pd.read_excel(file_path)

months_uzb = ['Yanvar', 'Fevral', 'Mart', 'Aprel', 'May', 'Iyun', 
              'Iyul', 'Avgust', 'Sentyabr', 'Oktyabr', 'Noyabr', 'Dekabr']
name_column = 'Familiya-ism'
year_column = 'Yil'
limit_column = 'Limit'
leftover_column = 'Qolgan' # Ishlatilmay qolgan qism

def predict_with_balance(person_data):
    person_data = person_data.sort_values(by=year_column)
    
    # Oxirgi yilgi limit va qolgan summani aniqlaymiz
    last_year_row = person_data.iloc[-1]
    limit_val = float(last_year_row[limit_column]) if pd.notna(last_year_row[limit_column]) else 0
    leftover_val = float(last_year_row[leftover_column]) if pd.notna(last_year_row[leftover_column]) else 0
    
    # Tarixiy ma'lumotlar (Time Series)
    history = []
    for _, row in person_data.iterrows():
        m_data = pd.to_numeric(row[months_uzb], errors='coerce').fillna(0).values
        history.extend(m_data)
    
    y = np.array(history)
    X = np.arange(len(y)).reshape(-1, 1)
    
    # 1. Bazaviy Trend Modeli
    model = LinearRegression()
    model.fit(X, y)
    
    future_X = np.arange(len(y), len(y) + 12).reshape(-1, 1)
    prediction = model.predict(future_X)
    
    # 2. Mavsumiylikni saqlash
    last_year_actual = y[-12:]
    last_year_trend = model.predict(X[-12:])
    seasonality = last_year_actual - last_year_trend
    
    final_pred = prediction + seasonality
    final_pred = np.maximum(final_pred, 0)
    
    # 3. --- LIMIT BALANS MANTIQI ---
    # Agar foydalanuvchi limitini to'liq ishlatmagan bo'lsa (leftover_val > 0)
    # Ushbu qolgan summani kelgusi yilning pul olinadigan oylariga qo'shish
    active_months_count = np.count_nonzero(last_year_actual > 0)
    
    if leftover_val > 0 and active_months_count > 0:
        # Har bir "faol" oyga qolgan summani teng taqsimlaymiz
        bonus_per_month = leftover_val / active_months_count
        for i in range(12):
            if last_year_actual[i] > 0:
                final_pred[i] += bonus_per_month

    # Faqat tarixda harakat bo'lgan oylarni qoldirish
    for i in range(12):
        if last_year_actual[i] == 0:
            final_pred[i] = 0
            
    return np.round(final_pred).astype(int)

# 2. Asosiy jarayon
max_year = int(df[year_column].max())
prediction_year = max_year + 1
unique_names = df[name_column].dropna().unique()
results = []

for name in unique_names:
    person_df = df[df[name_column] == name]
    try:
        pred_values = predict_with_balance(person_df)
        res = {name_column: name, 'Bashorat_yili': prediction_year}
        for i, m in enumerate(months_uzb):
            res[m] = pred_values[i]
        results.append(res)
    except:
        continue

# 3. Saqlash va Pushga tayyorlash
predict_df = pd.DataFrame(results)
predict_df.to_excel(f'Bashorat_{prediction_year}_balanslangan.xlsx', index=False)
print(f"Balanslangan bashorat tayyor!")