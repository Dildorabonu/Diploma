import joblib
import numpy as np
import pandas as pd

# 1. Saqlangan modellarni yuklash
storage = joblib.load('shaxsiy_modellar.pkl')
months_uzb = ['Yanvar', 'Fevral', 'Mart', 'Aprel', 'May', 'Iyun', 
              'Iyul', 'Avgust', 'Sentyabr', 'Oktyabr', 'Noyabr', 'Dekabr']

def get_prediction(name):
    # (Yuqoridagi get_prediction funksiyasi o'zgarishsiz qoladi)
    data = storage[name]
    model = data["model"]
    last_year_actual = data["last_year_actual"]
    leftover = data["leftover"]
    history_len = data["history_length"]
    
    future_X = np.arange(history_len, history_len + 12).reshape(-1, 1)
    base_pred = model.predict(future_X)
    
    last_trend = model.predict(np.arange(history_len - 12, history_len).reshape(-1, 1))
    seasonality = last_year_actual - last_trend
    
    final_pred = base_pred + seasonality
    final_pred = np.maximum(final_pred, 0)
    
    active_months = np.count_nonzero(last_year_actual > 0)
    if leftover > 0 and active_months > 0:
        bonus = leftover / active_months
        for i in range(12):
            if last_year_actual[i] > 0:
                final_pred[i] += bonus
                
    for i in range(12):
        if last_year_actual[i] == 0:
            final_pred[i] = 0
            
    return np.round(final_pred).astype(int)

# --- HAMMA UCHUN BASHORAT QILISH ---
all_results = []
print("Bashorat hisoblanmoqda...")

for name in storage.keys():
    bashorat = get_prediction(name)
    
    # Natijani lug'at ko'rinishida yig'amiz
    res = {'Familiya-ism': name}
    for i, m in enumerate(months_uzb):
        res[m] = bashorat[i]
    
    res['Jami'] = sum(bashorat)
    all_results.append(res)

# 2. Natijalarni Excelga saqlash
final_df = pd.DataFrame(all_results)
# Jami 0 bo'lmaganlarni (ya'ni bashorati borlarni) ajratib olish
final_df = final_df[final_df['Jami'] > 0]

output_name = "Bashorat_2025_Hammasi.xlsx"
final_df.to_excel(output_name, index=False)

print(f"Tayyor! {len(final_df)} ta shaxs uchun bashorat '{output_name}' fayliga saqlandi.")