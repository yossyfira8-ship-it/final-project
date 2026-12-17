
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================
# 1. KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Dashboard K-Means Mobil Bekas",
    page_icon="🚗",
    layout="wide"
)

# =====================================
# 2. MEMUAT MODEL DAN DATASET
# =====================================

@st.cache_resource
def muat_model():
    model = joblib.load("model/kmeans_model.joblib")
    scaler = joblib.load("model/scaler.joblib")
    return model, scaler


@st.cache_data
def muat_dataset():
    return pd.read_csv("dataset/hasil_clustering_mobil.csv")


kmeans, scaler = muat_model()
df = muat_dataset()

FITUR = ["year", "selling_price", "km_driven"]

# Memastikan kolom tersedia
if not all(kolom in df.columns for kolom in FITUR + ["Cluster", "name"]):
    st.error("Kolom dataset tidak sesuai. Periksa file CSV.")
    st.stop()

# =====================================
# 3. SIDEBAR / MENU
# =====================================

st.sidebar.title("🚗 K-Means Mobil Bekas")
st.sidebar.write("Dashboard Penelitian")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Dataset Mobil",
        "Analisis Clustering",
        "Karakteristik Cluster",
        "Pengelompokan Mobil Baru"
    ]
)

# =====================================
# 4. DASHBOARD UTAMA
# =====================================

if menu == "Dashboard":

    st.title("Dashboard Pengelompokan Mobil Bekas")

    st.write(
        "Implementasi Algoritma K-Means untuk "
        "mengelompokkan kendaraan berdasarkan "
        "tahun produksi, harga jual, dan jarak tempuh."
    )

    st.divider()

    total_data = len(df)
    jumlah_cluster = df["Cluster"].nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Data Mobil", f"{total_data:,}")
    col2.metric("Jumlah Cluster", jumlah_cluster)
    col3.metric(
        "Rata-rata Harga",
        f"{df['selling_price'].mean():,.0f}"
    )

    st.caption(
        "Nilai harga ditampilkan sesuai satuan pada dataset."
    )

    st.subheader("Distribusi Anggota Cluster")

    distribusi = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    distribusi.columns = ["Cluster", "Jumlah Mobil"]

    fig = px.bar(
        distribusi,
        x="Cluster",
        y="Jumlah Mobil",
        color="Cluster",
        title="Jumlah Mobil pada Setiap Cluster",
        text="Jumlah Mobil"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================
# 5. DATASET MOBIL
# =====================================

elif menu == "Dataset Mobil":

    st.title("Dataset Mobil Bekas")

    st.write(
        "Dataset yang telah melalui proses "
        "pembersihan dan pengelompokan."
    )

    st.metric("Jumlah Data", f"{len(df):,}")

    st.dataframe(
        df,
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Hasil Clustering CSV",
        data=csv,
        file_name="hasil_clustering_mobil.csv",
        mime="text/csv"
    )

# =====================================
# 6. ANALISIS CLUSTERING
# =====================================

elif menu == "Analisis Clustering":

    st.title("Analisis Clustering K-Means")

    # ---------------------------------
    # Visualisasi Persebaran Cluster
    # ---------------------------------

    st.subheader("Visualisasi Persebaran Cluster")

    fig = px.scatter(
        df,
        x="year",
        y="selling_price",
        color=df["Cluster"].astype(str),
        hover_data=["name", "km_driven"],
        title="Persebaran Mobil Berdasarkan Tahun dan Harga",
        labels={
            "year": "Tahun Kendaraan",
            "selling_price": "Harga Jual",
            "color": "Cluster"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------
    # Standardisasi Data
    # ---------------------------------

    data_scaled = scaler.transform(df[FITUR])

    # ---------------------------------
    # Elbow Method
    # ---------------------------------

    st.subheader("Elbow Method")

    inertia = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(data_scaled)
        inertia.append(model.inertia_)

    fig_elbow = px.line(
        x=list(range(2, 11)),
        y=inertia,
        markers=True,
        title="Grafik Elbow Method",
        labels={
            "x": "Jumlah Cluster (K)",
            "y": "Inertia"
        }
    )

    st.plotly_chart(fig_elbow, use_container_width=True)

    # ---------------------------------
    # Silhouette Score
    # ---------------------------------

    st.subheader("Evaluasi Silhouette Score")

    silhouette_values = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(data_scaled)

        score = silhouette_score(
            data_scaled,
            labels
        )

        silhouette_values.append({
            "Jumlah Cluster (K)": k,
            "Silhouette Score": score
        })

    hasil_silhouette = pd.DataFrame(silhouette_values)

    st.dataframe(
        hasil_silhouette.round(4),
        use_container_width=True
    )

    fig_silhouette = px.line(
        hasil_silhouette,
        x="Jumlah Cluster (K)",
        y="Silhouette Score",
        markers=True,
        title="Perbandingan Silhouette Score"
    )

    st.plotly_chart(
        fig_silhouette,
        use_container_width=True
    )

    # Menampilkan nilai tertinggi
    hasil_terbaik = hasil_silhouette.loc[
        hasil_silhouette["Silhouette Score"].idxmax()
    ]

    st.metric(
        "Jumlah Cluster Terbaik",
        f"K = {int(hasil_terbaik['Jumlah Cluster (K)'])}"
    )

    st.metric(
        "Silhouette Score Tertinggi",
        f"{hasil_terbaik['Silhouette Score']:.4f}"
    )

    # Evaluasi label cluster dari dataset
    score_dataset = silhouette_score(
        data_scaled,
        df["Cluster"]
    )

    st.write(
        f"Silhouette Score label pada dataset hasil clustering: "
        f"**{score_dataset:.4f}**"
    )

# =====================================
# 7. KARAKTERISTIK CLUSTER
# =====================================

elif menu == "Karakteristik Cluster":

    st.title("Karakteristik Setiap Cluster")

    karakteristik = df.groupby("Cluster").agg(
        jumlah_mobil=("name", "count"),
        rata_rata_tahun=("year", "mean"),
        rata_rata_harga=("selling_price", "mean"),
        rata_rata_jarak=("km_driven", "mean")
    ).round(2)

    st.write(
        "Tabel berikut menunjukkan rata-rata "
        "atribut kendaraan pada setiap cluster."
    )

    st.dataframe(
        karakteristik,
        use_container_width=True
    )

    st.caption(
        "Nilai harga ditampilkan sesuai satuan pada dataset."
    )

    st.subheader("Rata-rata Harga Setiap Cluster")

    fig = px.bar(
        karakteristik.reset_index(),
        x="Cluster",
        y="rata_rata_harga",
        color="Cluster",
        text="rata_rata_harga",
        title="Perbandingan Rata-rata Harga Mobil"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================
# 8. PENGELOMPOKAN MOBIL BARU
# =====================================

elif menu == "Pengelompokan Mobil Baru":

    st.title("Pengelompokan Mobil Baru")

    st.write(
        "Masukkan informasi kendaraan untuk "
        "mengetahui kelompok berdasarkan model K-Means."
    )

    with st.form("form_mobil"):

        year = st.number_input(
            "Tahun Kendaraan",
            min_value=1900,
            max_value=2100,
            value=2018
        )

        selling_price = st.number_input(
            "Harga Jual Kendaraan",
            min_value=1,
            value=500000,
            step=10000
        )

        km_driven = st.number_input(
            "Jarak Tempuh (KM)",
            min_value=0,
            value=50000,
            step=1000
        )

        tombol = st.form_submit_button(
            "Kelompokkan Mobil"
        )

    if tombol:

        data_baru = pd.DataFrame(
            [[year, selling_price, km_driven]],
            columns=FITUR
        )

        data_scaled = scaler.transform(data_baru)

        hasil = int(kmeans.predict(data_scaled)[0]) + 1

        st.success("Pengelompokan berhasil!")

        st.subheader(f"Hasil: Cluster {hasil}")

        st.write("Data kendaraan:")

        st.dataframe(
            data_baru,
            use_container_width=True
        )

        st.info(
            f"Kendaraan termasuk ke dalam Cluster {hasil}."
        )

# =====================================
# 9. FOOTER
# =====================================

st.sidebar.divider()

st.sidebar.caption(
    "Penelitian Pengelompokan Mobil Bekas "
    "Menggunakan Algoritma K-Means"
)
