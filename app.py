import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Projenin ana dizininden model ve scaler yükleniyor
try:
    model = joblib.load('final_churn_model.pkl')
    scaler = joblib.load('final_scaler.pkl')
except FileNotFoundError:
    st.error("HATA: Model dosyaları (final_churn_model.pkl veya final_scaler.pkl) bulunamadı. Lütfen 3. Notebook'u çalıştırıp doğru dizine kaydettiğinizden emin olun.")
    st.stop()


# Ön İşleme Fonksiyonu
def preprocess_data(df, scaler):
    # 1. Gender Kodlama (Male: 1, Female: 0)
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
    
    # 2. Geography One-Hot Encoding
    # Eğitim verisindeki tüm sütunların sırasını ve varlığını koruyoruz
    df['Geography_France'] = (df['Geography'] == 'France').astype(int)
    df['Geography_Germany'] = (df['Geography'] == 'Germany').astype(int)
    df['Geography_Spain'] = (df['Geography'] == 'Spain').astype(int)
    df = df.drop('Geography', axis=1)

    # 3. Ölçeklenecek Sütunları Belirleme
    cols_to_scale = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary'
    ]
    
    # 4. Ölçekleme (Scaler nesnesini kullanarak)
    df_scaled = df.copy()
    df_scaled[cols_to_scale] = scaler.transform(df_scaled[cols_to_scale])
    
    return df_scaled

# Streamlit Uygulama Başlığı
st.title("🏦 Müşteri Terk (Churn) Tahmin Uygulaması")
st.markdown("---")

# Müşteri Verisi Giriş Alanları (Sidebar Kullanımı)
with st.sidebar:
    st.header("Müşteri Özelliklerini Girin")
    
    # Sayısal Girişler
    credit_score = st.slider("Kredi Puanı (CreditScore)", 300, 850, 650)
    age = st.slider("Yaş (Age)", 18, 92, 35)
    tenure = st.slider("Bankadaki Süre (Tenure - yıl)", 0, 10, 5)
    balance = st.number_input("Bakiye (Balance)", 0.0, 250000.0, 50000.0)
    estimated_salary = st.number_input("Tahmini Maaş (EstimatedSalary)", 0.0, 200000.0, 75000.0)
    
    # Kategorik Girişler
    gender = st.selectbox("Cinsiyet (Gender)", ["Male", "Female"])
    geography = st.selectbox("Coğrafya (Geography)", ["France", "Germany", "Spain"])
    
    # İkili Girişler
    num_of_products = st.selectbox("Ürün Sayısı (NumOfProducts)", [1, 2, 3, 4])
    has_cr_card = st.selectbox("Kredi Kartı Var mı? (HasCrCard)", [0, 1], format_func=lambda x: "Evet" if x==1 else "Hayır")
    is_active_member = st.selectbox("Aktif Müşteri mi? (IsActiveMember)", [0, 1], format_func=lambda x: "Evet" if x==1 else "Hayır")
    
    # Tahmin Butonu
    predict_button = st.button("Churn Olasılığını Tahmin Et")

st.markdown("### 📋 Girilen Müşteri Verisi")

# Kullanıcının girdiği veriyi bir DataFrame'e dönüştürme
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary],
    'Geography': [geography]
})

# Girilen veriyi ekrana yazdırma
st.dataframe(input_data)
st.markdown("---")

# Tahmin İşlemi
if predict_button:
    # 1. Ön İşleme
    processed_data = preprocess_data(input_data, scaler)
    
    # 2. Tahmin
    # Modelden Churn olasılığını al (1. sınıfın olasılığı)
    churn_probability = model.predict_proba(processed_data)[:, 1][0]
    
    st.header("✨ Tahmin Sonucu")
    
    # Olasılık Çubuğu
    st.metric(
        label="Ayrılma Olasılığı (Churn Risk)", 
        value=f"%{churn_probability * 100:.2f}",
        delta_color="off"
    )

    # Yorumlama
    if churn_probability >= 0.70:
        st.error("🔴 ÇOK YÜKSEK RİSK: Bu müşteri için acil tutma (retention) stratejileri uygulanmalıdır!")
    elif churn_probability >= 0.50:
        st.warning("🟠 YÜKSEK RİSK: Müşterinin durumu izlenmeli ve özel teklif sunulmalıdır.")
    else:
        st.success("🟢 DÜŞÜK RİSK: Müşterinin kalma olasılığı yüksektir, standart takip yeterlidir.")

    st.balloons()