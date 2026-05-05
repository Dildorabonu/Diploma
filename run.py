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

def predict_smart_seasonal(person_data):
    person_data = person_data.sort_values(by=year_column)
    
    # Tarixiy ma'lumotlarni yig'ish
    history = []
    for _, row in person_data.iterrows():
        m_data = pd.to_numeric(row[months_uzb], errors='coerce').fillna(0).values
        history.extend(m_data)
    
    y = np.array(history)
    X = np.arange(len(y)).reshape(-1, 1)
    
    # Trendni aniqlash
    model = LinearRegression()
    model.fit(X, y)
    
    # Kelgusi yil uchun bazaviy bashorat
    future_X = np.arange(len(y), len(y) + 12).reshape(-1, 1)
    base_prediction = model.predict(future_X)
    
    # --- AQLLI FILTR (Mavsumiylikni aniq saqlash) ---
    # Har bir oy uchun shaxsning tarixiy odatini tekshiramiz
    final_pred = np.zeros(12)
    
    for i in range(12):
        # Shaxs tarixida shu oyda (masalan, har yilgi Yanvarda) pul olganmi?
        # i, i+12, i+24... indekslarni tekshiramiz
        monthly_history = y[i::12] 
        
        if monthly_history.max() > 0:
            # Agar tarixda shu oyda harakat bo'lgan bo'lsa, trendni hisoblaymiz
            # Oxirgi yilgi qiymat va trend farqini (seasonality) qo'shamiz
            last_val = monthly_history[-1]
            last_trend = model.predict([[len(y) - 12 + i]])[0]
            season_offset = last_val - last_trend
            
            final_pred[i] = base_prediction[i] + season_offset
        else:
            # Agar tarixda bu oyda doim 0 bo'lsa, bashorat ham 0 bo'ladi
            final_pred[i] = 0
            
    # Natijani yaxlitlash (round) va manfiylarni yo'qotish
    return np.round(np.maximum(final_pred, 0)).astype(int)

# 2. Dinamik yilni aniqlash
max_year = int(df[year_column].max())
prediction_year = max_year + 1

print(f"Tahlil qilinmoqda: {max_year} -> {prediction_year}")

# 3. Hisoblash
unique_names = df[name_column].dropna().unique()
results = []

for name in unique_names:
    person_df = df[df[name_column] == name]
    
    try:
        pred_values = predict_smart_seasonal(person_df)
        
        row_res = {
            name_column: name,
            'Tahlil_yillari': f"{int(person_df[year_column].min())}-{max_year}",
            'Bashorat_yili': prediction_year
        }
        
        for i, m in enumerate(months_uzb):
            row_res[m] = pred_values[i] # Endi bu butun son (int)
            
        results.append(row_res)
    except Exception as e:
        continue

# 4. Saqlash
predict_df = pd.DataFrame(results)
output_name = f'Bashorat_{prediction_year}_yaxlit.xlsx'
predict_df.to_excel(output_name, index=False)

print(f"Tayyor! Fayl: {output_name}")