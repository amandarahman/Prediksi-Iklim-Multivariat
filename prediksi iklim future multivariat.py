import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Judul Dashboard
st.title("🌦️ Prediksi Cuaca di Wilayah Indonesia dengan Machine Learning")
st.write("Upload data cuaca harian untuk melatih model dan prediksi cuaca 10–50 tahun ke depan.")

# Upload File
uploaded_file = st.file_uploader("Unggah file Excel (.xlsx)", type=["xlsx"])

if uploaded_file:
    # Baca dan proses data
    df = pd.read_excel(uploaded_file, sheet_name='Data Harian - Table')
    df['Tanggal'] = pd.to_datetime(df['Tanggal'], dayfirst=True)
    df['Tahun'] = df['Tanggal'].dt.year
    df['Bulan'] = df['Tanggal'].dt.month

    # ================================
    # 1. AGREGASI BULANAN (SEMUA VARIABEL)
    # ================================
    possible_vars = ["Tn", "Tx", "Tavg", "Kelembaban", "curah_hujan", "matahari", "FF_X", "DDD_X"]
    available_vars = [v for v in possible_vars if v in df.columns]

    agg_dict = {v: 'mean' for v in available_vars}
    if "curah_hujan" in available_vars:
        agg_dict["curah_hujan"] = "sum"

    cuaca_df = df[['Tahun', 'Bulan'] + available_vars]
    monthly_df = cuaca_df.groupby(['Tahun', 'Bulan']).agg(agg_dict).reset_index()

    st.subheader("📊 Data Bulanan")
    st.dataframe(monthly_df)

    # ================================
    # 2. TRAIN MODEL OTOMATIS UNTUK SEMUA VARIABEL
    # ================================
    X = monthly_df[['Tahun', 'Bulan']]

    models = {}
    metrics = {}

    for var in available_vars:
        y = monthly_df[var]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        models[var] = model
        metrics[var] = {
            "rmse": np.sqrt(mean_squared_error(y_test, pred)),
            "r2": r2_score(y_test, pred)
        }

    # ================================
    # 3. TAMPILKAN EVALUASI MODEL
    # ================================
    st.subheader("📈 Evaluasi Model Machine Learning")
    for var, m in metrics.items():
        st.write(f"**{var}** → RMSE: {m['rmse']:.3f} | R²: {m['r2']:.3f}")

    # ================================
    # 4. PREDIKSI MANUAL (SEMUA VARIABEL)
    # ================================
    st.subheader("🔮 Prediksi Manual (1 Bulan) Semua Variabel")
    tahun_input = st.number_input("Masukkan Tahun Prediksi (contoh: 2035)", min_value=2025, max_value=2100, value=2035)
    bulan_input = st.selectbox("Pilih Bulan", list(range(1, 13)))
    input_data = pd.DataFrame([[tahun_input, bulan_input]], columns=["Tahun", "Bulan"])

    st.write("### Hasil Prediksi:")
    for var in available_vars:
        pred_val = models[var].predict(input_data)[0]
        st.success(f"{var} bulan {bulan_input}/{tahun_input}: **{pred_val:.2f}**")

    # ================================
    # 5. PREDIKSI 2025–2075 UNTUK SEMUA VARIABEL
    # ================================
    st.subheader("📆 Prediksi Otomatis 2025–2075")
    future_years = list(range(2025, 2076))
    future_months = list(range(1, 13))

    future_data = pd.DataFrame(
        [(year, month) for year in future_years for month in future_months],
        columns=['Tahun', 'Bulan']
    )

    for var in available_vars:
        future_data[f"Pred_{var}"] = models[var].predict(future_data[['Tahun', 'Bulan']])

    st.dataframe(future_data.head(12))

    # ================================
    # 6. GABUNG HISTORIS & PREDIKSI
    # ================================
    monthly_df['Sumber'] = 'Data Historis'
    future_data['Sumber'] = 'Prediksi'

    merge_list = []

    for var in available_vars:
        hist = monthly_df[['Tahun', 'Bulan', var, 'Sumber']].rename(columns={var: 'Nilai'})
        hist['Variabel'] = var

        fut = future_data[['Tahun', 'Bulan', f"Pred_{var}", 'Sumber']].rename(columns={f"Pred_{var}": 'Nilai'})
        fut['Variabel'] = var

        merge_list.append(pd.concat([hist, fut]))

    future_data_merged = pd.concat(merge_list)
    future_data_merged['Tanggal'] = pd.to_datetime(
        future_data_merged['Tahun'].astype(str) + "-" +
        future_data_merged['Bulan'].astype(str) + "-01"
    )

    # ================================
    # 7. GRAFIK INTERAKTIF UNTUK SEMUA VARIABEL
    # ================================
    st.subheader("📈 Grafik Tren Semua Variabel (Historis vs Prediksi)")

    selected_var = st.selectbox("Pilih Variabel Cuaca", available_vars)

    fig = px.line(
        future_data_merged[future_data_merged['Variabel'] == selected_var],
        x='Tanggal',
        y='Nilai',
        color='Sumber',
        title=f"Tren {selected_var} Bulanan",
        labels={'Tanggal': 'Waktu', 'Nilai': selected_var}
    )
    st.plotly_chart(fig, use_container_width=True)

    # ================================
    # 8. DOWNLOAD HASIL PREDIKSI
    # ================================
    st.subheader("💾 Simpan Hasil Prediksi")
    csv = future_data.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="📥 Download CSV Prediksi 2025–2075 (Semua Variabel)",
        data=csv,
        file_name='prediksi_cuaca_multi_variabel_2025_2075.csv',
        mime='text/csv'
    )
