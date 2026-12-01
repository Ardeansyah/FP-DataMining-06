import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Analisis Pola Asosiasi FP-Growth | Fashion Retail Sales",
    layout="wide"
)

# Palet warna formal untuk seluruh visualisasi
PALETTE_PRIMARY = "#1B365D"
PALETTE_SECONDARY = "#4A777A"
PALETTE_ACCENT = "#B85D19"
COLOR_MAP_PAYMENT = {"Credit Card": "#1B365D", "Cash": "#7A8B99"}


# 2. Fungsi Load, EDA Profiling, & Dual Data Preparation
@st.cache_data
def prepare_all_pipelines(file_source):
    df_raw = pd.read_csv(file_source)

    # Audit Struktur & Kualitas Data Mentah (Bab 3.2)
    audit_df = pd.DataFrame({
        "Atribut": df_raw.columns,
        "Tipe Data": df_raw.dtypes.astype(str).values,
        "Data Terisi (Non-Null)": df_raw.notnull().sum().values,
        "Nilai Kosong (Missing)": df_raw.isnull().sum().values,
        "Persentase Missing (%)": (df_raw.isnull().sum().values / len(df_raw) * 100).round(2),
        "Jumlah Nilai Unik": df_raw.nunique().values
    })

    # Profiling Keranjang Belanja Harian (Customer Reference ID + Date Purchase)
    daily_baskets = df_raw.groupby(["Customer Reference ID", "Date Purchase"])["Item Purchased"].count()
    basket_dist = daily_baskets.value_counts().sort_index().reset_index()
    basket_dist.columns = ["Jumlah Item per Keranjang", "Jumlah Keranjang"]
    basket_dist["Persentase (%)"] = (basket_dist["Jumlah Keranjang"] / len(daily_baskets) * 100).round(2)

    # Track 1: Data Preparation Jurnal Acuan (Rahmawati et al., 2025)
    # Pengelompokan riwayat transaksi per Customer Reference ID (50 pelanggan unik)
    baskets_ref = (
        df_raw.groupby("Customer Reference ID")["Item Purchased"]
        .apply(lambda items: sorted(list(set(items))))
        .tolist()
    )
    te_ref = TransactionEncoder()
    encoded_ref_array = te_ref.fit(baskets_ref).transform(baskets_ref)
    df_encoded_ref = pd.DataFrame(encoded_ref_array, columns=te_ref.columns_)
    avg_items_per_cust = float(np.mean([len(b) for b in baskets_ref]))

    # Track 2: Data Preparation Pendekatan Multi-Dimensi (Usulan)
    # Penghapusan 650 baris missing value pada Purchase Amount (USD) -> 2.750 transaksi valid
    df_clean = df_raw.dropna(subset=["Purchase Amount (USD)"]).copy()

    # Diskretisasi kuantil ke-75 (Low: <= $155.00, High: > $155.00)
    df_clean["Spending Category"] = pd.qcut(
        df_clean["Purchase Amount (USD)"],
        q=[0, 0.75, 1],
        labels=["Low", "High"]
    )

    # Pembentukan transaksi multi-dimensi dengan prefiks atribut
    transactions_multi = [
        [
            f"Product={row['Item Purchased']}",
            f"Spending={row['Spending Category']}",
            f"Payment={row['Payment Method']}"
        ]
        for _, row in df_clean.iterrows()
    ]
    te_multi = TransactionEncoder()
    encoded_multi_array = te_multi.fit(transactions_multi).transform(transactions_multi)
    df_encoded_multi = pd.DataFrame(encoded_multi_array, columns=te_multi.columns_)

    return (
        df_raw, df_clean, audit_df, basket_dist, len(daily_baskets),
        df_encoded_ref, avg_items_per_cust, df_encoded_multi
    )


# 3. Fungsi Ekstraksi FP-Growth
@st.cache_data
def run_fpgrowth_model(df_encoded, min_sup, max_length=3):
    freq_items = fpgrowth(df_encoded, min_support=min_sup, use_colnames=True, max_len=max_length)
    if not freq_items.empty:
        freq_items["length"] = freq_items["itemsets"].apply(len)
        freq_items["jumlah_unit"] = (freq_items["support"] * len(df_encoded)).round().astype(int)
    return freq_items


def format_itemset(fset):
    return ", ".join(sorted(list(fset)))


# --- HEADER APLIKASI ---
st.title("Analisis Pola Asosiasi Multi-Dimensi pada Data Transaksi Fashion Retail")
st.markdown(
    "Implementasi Algoritma **Frequent Pattern Growth (FP-Growth)** untuk Komparasi Pendekatan "
    "*Single-Dimensional* (Rahmawati et al., 2025) dan *Multi-Dimensional Association Rule Mining* "
    "dalam Perancangan Strategi Promosi Kanal Pembayaran."
)
st.divider()

# --- SIDEBAR: KONFIGURASI DATASET & PARAMETER ---
st.sidebar.header("Konfigurasi Sumber Data")
uploaded_file = st.sidebar.file_uploader("Unggah Dataset Mentah CSV (Opsional)", type=["csv"])
data_source = uploaded_file if uploaded_file is not None else "Fashion_Retail_Sales.csv"

try:
    (
        df_raw, df_clean, audit_df, basket_dist, total_daily_baskets,
        df_encoded_ref, avg_items_per_cust, df_encoded_multi
    ) = prepare_all_pipelines(data_source)
except FileNotFoundError:
    st.error("File `Fashion_Retail_Sales.csv` tidak ditemukan pada direktori utama repositori.")
    st.stop()

st.sidebar.divider()
st.sidebar.header("Parameter Track 1: Jurnal Acuan")
st.sidebar.caption("Basis Unit: 50 Pelanggan Unik (Matriks 50 x 50)")
sup_ref = st.sidebar.slider("Minimum Support (Track 1)", 0.45, 0.85, 0.60, 0.05, format="%.2f")
conf_ref = st.sidebar.slider("Minimum Confidence (Track 1)", 0.60, 0.95, 0.80, 0.05, format="%.2f")
lift_ref = st.sidebar.slider("Minimum Lift Ratio (Track 1)", 1.00, 1.50, 1.05, 0.05, format="%.2f")

st.sidebar.divider()
st.sidebar.header("Parameter Track 2: Multi-Dimensi")
st.sidebar.caption("Basis Unit: 2.750 Transaksi Valid (Matriks 2.750 x 54)")
sup_multi = st.sidebar.slider("Minimum Support (Track 2)", 0.0020, 0.0200, 0.0036, 0.0002, format="%.4f")
conf_multi = st.sidebar.slider("Minimum Confidence (Track 2)", 0.20, 0.90, 0.55, 0.05, format="%.2f")
lift_multi = st.sidebar.slider("Minimum Lift Ratio (Track 2)", 1.00, 2.00, 1.10, 0.05, format="%.2f")
focus_payment = st.sidebar.checkbox(
    "Filter Target Promo Pembayaran (Consequent = Payment & Memuat Product)",
    value=True
)

# --- EKSEKUSI MODEL ---
fi_ref = run_fpgrowth_model(df_encoded_ref, sup_ref, max_length=3)
rules_ref = pd.DataFrame()
if not fi_ref.empty:
    r_ref_raw = association_rules(fi_ref, metric="confidence", min_threshold=conf_ref)
    if not r_ref_raw.empty:
        rules_ref = r_ref_raw[r_ref_raw["lift"] >= lift_ref].copy()

fi_multi = run_fpgrowth_model(df_encoded_multi, sup_multi, max_length=3)
rules_multi = pd.DataFrame()
if not fi_multi.empty:
    r_multi_raw = association_rules(fi_multi, metric="confidence", min_threshold=conf_multi)
    if not r_multi_raw.empty:
        rules_multi = r_multi_raw[r_multi_raw["lift"] >= lift_multi].copy()
        if focus_payment:
            rules_multi = rules_multi[
                (rules_multi["consequents"].apply(lambda c: len(c) == 1 and any("Payment=" in i for i in c))) &
                (rules_multi["antecedents"].apply(lambda a: any("Product=" in i for i in a)))
            ].copy()

# --- STRUKTUR NAVIGASI UTAMA (4 TAHAP CRISP-DM) ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Data Understanding & EDA",
    "2. Komparasi Data Preparation",
    "3. Modeling & Evaluasi FP-Growth",
    "4. Sintesis & Implikasi Bisnis"
])

# ==============================================================================
# TAB 1: DATA UNDERSTANDING & EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
with tab1:
    st.subheader("1.1 Audit Struktur dan Kualitas Dataset Mentah")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Catatan Mentah", f"{len(df_raw):,} Baris", f"{df_raw.shape[1]} Atribut")
    m2.metric("Missing Purchase Amount", f"{df_raw['Purchase Amount (USD)'].isnull().sum()} Baris", "19,12% dari total data")
    m3.metric("Missing Review Rating", f"{df_raw['Review Rating'].isnull().sum()} Baris", "Atribut dieliminasi")
    m4.metric("Keragaman Entitas", f"{df_raw['Item Purchased'].nunique()} Produk", f"{df_raw['Customer Reference ID'].nunique()} Pelanggan Unik")
    m5.metric("Duplikasi Data", f"{df_raw.duplicated().sum()} Baris", "Periode: Okt 2022 - Okt 2023")

    col_audit, col_desc = st.columns([1.35, 1])
    with col_audit:
        st.markdown("**Tabel 1. Ringkasan Audit Atribut Dataset Mentah**")
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
    with col_desc:
        st.markdown("**Tabel 2. Statistik Deskriptif Purchase Amount (N = 2.750 Valid)**")
        desc_table = df_clean["Purchase Amount (USD)"].describe().round(2).reset_index()
        desc_table.columns = ["Metrik Statistik", "Nilai (USD)"]
        st.dataframe(desc_table, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("1.2 Analisis Sparsitas Keranjang dan Distribusi Pengeluaran")
    g1, g2 = st.columns(2)
    with g1:
        fig_basket = px.bar(
            basket_dist,
            x="Jumlah Item per Keranjang",
            y="Jumlah Keranjang",
            text=basket_dist.apply(lambda r: f"{int(r['Jumlah Keranjang']):,} ({r['Persentase (%)']:.2f}%)", axis=1),
            title=f"Distribusi Ukuran Keranjang Harian ({total_daily_baskets:,} Keranjang Unik)",
            color_discrete_sequence=[PALETTE_PRIMARY],
            template="plotly_white"
        )
        fig_basket.update_traces(textposition="outside")
        fig_basket.update_layout(
            xaxis=dict(tickmode="linear", dtick=1),
            yaxis=dict(range=[0, basket_dist["Jumlah Keranjang"].max() * 1.18])
        )
        st.plotly_chart(fig_basket, use_container_width=True)
        st.caption(
            "Keterangan: Sebanyak 97,03% (3.203 dari 3.301 keranjang harian) hanya memuat 1 item produk. "
            "Kondisi ini mendasari penetapan setiap baris transaksi valid sebagai satu unit kejadian (event) multi-dimensi."
        )

    with g2:
        med_v = df_clean["Purchase Amount (USD)"].median()
        mean_v = df_clean["Purchase Amount (USD)"].mean()
        q75_v = df_clean["Purchase Amount (USD)"].quantile(0.75)
        fig_hist = px.histogram(
            df_clean,
            x="Purchase Amount (USD)",
            nbins=40,
            title="Distribusi Purchase Amount (USD): Right-Skewed",
            color_discrete_sequence=[PALETTE_SECONDARY],
            template="plotly_white"
        )
        fig_hist.add_vline(x=med_v, line_dash="dash", line_color=PALETTE_ACCENT, annotation_text=f"Median: ${med_v:.0f}")
        fig_hist.add_vline(x=mean_v, line_dash="solid", line_color=PALETTE_PRIMARY, annotation_text=f"Mean: ${mean_v:.1f}", annotation_position="top right")
        fig_hist.add_vline(x=q75_v, line_dash="dot", line_color="#333333", annotation_text=f"Q3: ${q75_v:.0f}", annotation_position="bottom right")
        st.plotly_chart(fig_hist, use_container_width=True)
        st.caption(
            "Keterangan: Nilai ekstrem hingga $4.932,00 menyebabkan distribusi menceng ke kanan (mean $156,71 > median $110,00). "
            "Batas kuartil ke-75 ($155,00) digunakan sebagai ambang diskretisasi kategori pengeluaran Low dan High."
        )

    st.divider()
    st.subheader("1.3 Distribusi Produk Terlaris dan Proporsi Metode Pembayaran")
    g3, g4 = st.columns([1.15, 1])
    with g3:
        top_10 = df_raw["Item Purchased"].value_counts().head(10).reset_index()
        top_10.columns = ["Nama Produk", "Frekuensi"]
        fig_top10 = px.bar(
            top_10.iloc[::-1],
            x="Frekuensi",
            y="Nama Produk",
            orientation="h",
            text="Frekuensi",
            title="10 Produk dengan Frekuensi Pembelian Tertinggi (N = 3.400)",
            color_discrete_sequence=[PALETTE_PRIMARY],
            template="plotly_white"
        )
        fig_top10.update_traces(textposition="outside")
        fig_top10.update_layout(xaxis=dict(range=[0, top_10["Frekuensi"].max() * 1.15]))
        st.plotly_chart(fig_top10, use_container_width=True)

    with g4:
        cross_sp = pd.crosstab(df_clean["Spending Category"], df_clean["Payment Method"]).reset_index()
        cross_melt = cross_sp.melt(id_vars="Spending Category", var_name="Metode Pembayaran", value_name="Jumlah Transaksi")
        fig_sp = px.bar(
            cross_melt,
            x="Spending Category",
            y="Jumlah Transaksi",
            color="Metode Pembayaran",
            barmode="group",
            text="Jumlah Transaksi",
            title="Proporsi Metode Pembayaran per Kategori Pengeluaran (N = 2.750)",
            color_discrete_map=COLOR_MAP_PAYMENT,
            template="plotly_white"
        )
        fig_sp.update_traces(textposition="outside")
        fig_sp.update_layout(yaxis=dict(range=[0, cross_melt["Jumlah Transaksi"].max() * 1.18]))
        st.plotly_chart(fig_sp, use_container_width=True)

# ==============================================================================
# TAB 2: KOMPARASI DATA PREPARATION
# ==============================================================================
with tab2:
    st.subheader("Perbandingan Prosedur Prapemrosesan Data (Dual-Pipeline)")
    st.markdown(
        "Dataset mentah diproses melalui dua jalur transformasi terpisah untuk membandingkan metodologi "
        "penelitian terdahulu dengan pendekatan multi-dimensi yang diusulkan."
    )

    prep_col1, prep_col2 = st.columns(2)

    with prep_col1:
        st.markdown("#### Track 1: Data Preparation Jurnal Acuan (Rahmawati et al., 2025)")
        st.markdown(
            f"""
            1. **Seleksi Atribut:** Mempertahankan `Customer Reference ID` dan `Item Purchased` (seluruh 3.400 baris valid).
            2. **Konstruksi Keranjang:** Mengelompokkan seluruh riwayat pembelian berdasarkan `Customer Reference ID` menjadi 50 keranjang pelanggan.
            3. **Kepadatan Data:** Rata-rata setiap pelanggan membeli **{avg_items_per_cust:.1f} produk unik** dari 50 produk tersedia (kepadatan matriks {(avg_items_per_cust / 50) * 100:.1f}%).
            4. **Transaction Encoding:** Menghasilkan matriks biner berdimensi **50 baris x 50 kolom produk**.
            """
        )
        st.metric("Dimensi Matriks Track 1", f"{df_encoded_ref.shape[0]} x {df_encoded_ref.shape[1]}", "Unit: Customer Reference ID")
        st.markdown("**Pratinjau Matriks Encoding Track 1 (5 Baris x 8 Kolom Pertama):**")
        st.dataframe(df_encoded_ref.iloc[:5, :8], use_container_width=True)

    with prep_col2:
        st.markdown("#### Track 2: Data Preparation Multi-Dimensi (Pendekatan Usulan)")
        st.markdown(
            """
            1. **Pembersihan Data:** Menghapus 650 baris dengan nilai kosong pada `Purchase Amount (USD)` (`dropna`), menghasilkan **2.750 transaksi valid**.
            2. **Diskretisasi Kuantil (Q3):** Membagi nominal belanja pada batas kuartil ke-75 ($155,00) menjadi `Spending=Low` (2.062 transaksi) dan `Spending=High` (688 transaksi).
            3. **Penyematan Prefiks Dimensi:** Menggabungkan atribut `Product=`, `Spending=`, dan `Payment=` pada setiap transaksi individual.
            4. **Transaction Encoding:** Menghasilkan matriks biner berdimensi **2.750 baris x 54 kolom fitur**.
            """
        )
        st.metric("Dimensi Matriks Track 2", f"{df_encoded_multi.shape[0]} x {df_encoded_multi.shape[1]}", "Unit: Transaksi Individual")
        st.markdown("**Pratinjau Matriks Encoding Track 2 (5 Baris Pertama):**")
        preview_cols = [c for c in df_encoded_multi.columns if "Payment=" in c or "Spending=" in c] + list(df_encoded_multi.columns[4:8])
        st.dataframe(df_encoded_multi[preview_cols].head(5), use_container_width=True)

# ==============================================================================
# TAB 3: MODELING & EVALUASI FP-GROWTH
# ==============================================================================
with tab3:
    mode_view = st.radio(
        "Pilih Skenario Pemodelan:",
        [
            "Track 2: Pendekatan Multi-Dimensi (Skenario Promo Kanal Pembayaran)",
            "Track 1: Jurnal Acuan — Rahmawati et al. (2025)"
        ],
        horizontal=True
    )
    st.divider()

    if "Track 2" in mode_view:
        st.subheader("3.1 Hasil Pemodelan Track 2: Multi-Dimensi (Promo Kanal Pembayaran)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Unit Analisis", "2.750 Transaksi", "Matriks 2.750 x 54")
        k2.metric("Frequent Itemsets", f"{len(fi_multi):,}", f"Min Support: {sup_multi:.4f}")
        k3.metric("Aturan Terpilih", f"{len(rules_multi):,}", f"Conf >= {conf_multi:.0%} | Lift >= {lift_multi:.2f}")
        k4.metric("Lift Ratio Tertinggi", f"{rules_multi['lift'].max():.2f}x" if not rules_multi.empty else "0.00x")

        if rules_multi.empty:
            st.warning("Tidak ditemukan aturan yang memenuhi kombinasi parameter saat ini. Sesuaikan nilai ambang batas pada panel kiri.")
        else:
            df_m = rules_multi.copy()
            df_m["Jumlah Transaksi"] = (df_m["support"] * len(df_encoded_multi)).round().astype(int)
            df_m["Kategori Skema Promo"] = df_m["antecedents"].apply(
                lambda a: "Promo Cicilan / High-Spend (3D)" if "Spending=High" in a
                else ("Promo Cashback Reguler (3D)" if "Spending=Low" in a else "Promo Langsung Produk (2D)")
            )
            df_m["Antecedents (X)"] = df_m["antecedents"].apply(format_itemset)
            df_m["Consequents (Y)"] = df_m["consequents"].apply(format_itemset)
            df_m = df_m.sort_values(by=["lift", "confidence"], ascending=False).reset_index(drop=True)

            cols_m = ["Kategori Skema Promo", "Antecedents (X)", "Consequents (Y)", "Jumlah Transaksi", "support", "confidence", "lift"]
            st.dataframe(
                df_m[cols_m].style.format({"support": "{:.4f}", "confidence": "{:.2%}", "lift": "{:.2f}"}),
                use_container_width=True
            )

            csv_m = df_m[cols_m].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Aturan Multi-Dimensi (CSV)",
                data=csv_m,
                file_name="aturan_asosiasi_multidimensi.csv",
                mime="text/csv"
            )

            c_left, c_right = st.columns(2)
            with c_left:
                fig_sc_m = px.scatter(
                    df_m,
                    x="support",
                    y="confidence",
                    size="lift",
                    color="Consequents (Y)",
                    hover_data=["Antecedents (X)", "Jumlah Transaksi", "lift"],
                    title="Sebaran Support vs Confidence (Track 2: Multi-Dimensi)",
                    color_discrete_map=COLOR_MAP_PAYMENT,
                    template="plotly_white"
                )
                st.plotly_chart(fig_sc_m, use_container_width=True)
            with c_right:
                top10_m = df_m.head(10).copy()
                top10_m["Aturan"] = top10_m["Antecedents (X)"] + " -> " + top10_m["Consequents (Y)"]
                fig_bar_m = px.bar(
                    top10_m.iloc[::-1],
                    x="lift",
                    y="Aturan",
                    orientation="h",
                    color="Consequents (Y)",
                    title="10 Aturan Tertinggi Berdasarkan Lift Ratio (Track 2)",
                    color_discrete_map=COLOR_MAP_PAYMENT,
                    template="plotly_white"
                )
                st.plotly_chart(fig_bar_m, use_container_width=True)

    else:
        st.subheader("3.2 Hasil Pemodelan Track 1: Jurnal Acuan (Rahmawati et al., 2025)")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Unit Analisis", "50 Pelanggan", "Matriks 50 x 50")
        r2.metric("Frequent Itemsets", f"{len(fi_ref):,}", f"Min Support: {sup_ref:.2f}")
        r3.metric("Aturan Antar-Produk", f"{len(rules_ref):,}", f"Conf >= {conf_ref:.0%} | Lift >= {lift_ref:.2f}")
        r4.metric("Lift Ratio Tertinggi", f"{rules_ref['lift'].max():.2f}x" if not rules_ref.empty else "0.00x")

        if rules_ref.empty:
            st.warning("Tidak ditemukan aturan antar-produk pada parameter saat ini. Sesuaikan parameter Track 1 pada panel kiri.")
        else:
            df_r = rules_ref.copy()
            df_r["Jumlah Pelanggan"] = (df_r["support"] * len(df_encoded_ref)).round().astype(int)
            df_r["Antecedents (Produk X)"] = df_r["antecedents"].apply(format_itemset)
            df_r["Consequents (Produk Y)"] = df_r["consequents"].apply(format_itemset)
            df_r = df_r.sort_values(by=["lift", "confidence"], ascending=False).reset_index(drop=True)

            cols_r = ["Antecedents (Produk X)", "Consequents (Produk Y)", "Jumlah Pelanggan", "support", "confidence", "lift"]
            st.dataframe(
                df_r[cols_r].style.format({"support": "{:.2%}", "confidence": "{:.2%}", "lift": "{:.2f}"}),
                use_container_width=True
            )

            csv_r = df_r[cols_r].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Aturan Jurnal Acuan (CSV)",
                data=csv_r,
                file_name="aturan_asosiasi_jurnal_acuan.csv",
                mime="text/csv"
            )

            c_left_r, c_right_r = st.columns(2)
            with c_left_r:
                fig_sc_r = px.scatter(
                    df_r,
                    x="support",
                    y="confidence",
                    size="lift",
                    hover_data=["Antecedents (Produk X)", "Consequents (Produk Y)", "Jumlah Pelanggan"],
                    title="Sebaran Support vs Confidence (Track 1: Jurnal Acuan)",
                    color_discrete_sequence=[PALETTE_PRIMARY],
                    template="plotly_white"
                )
                st.plotly_chart(fig_sc_r, use_container_width=True)
            with c_right_r:
                top10_r = df_r.head(10).copy()
                top10_r["Aturan"] = top10_r["Antecedents (Produk X)"] + " -> " + top10_r["Consequents (Produk Y)"]
                fig_bar_r = px.bar(
                    top10_r.iloc[::-1],
                    x="lift",
                    y="Aturan",
                    orientation="h",
                    title="10 Aturan Antar-Produk Tertinggi Berdasarkan Lift Ratio (Track 1)",
                    color_discrete_sequence=[PALETTE_SECONDARY],
                    template="plotly_white"
                )
                st.plotly_chart(fig_bar_r, use_container_width=True)

# ==============================================================================
# TAB 4: SINTESIS PERBANDINGAN & IMPLIKASI BISNIS
# ==============================================================================
with tab4:
    st.subheader("Evaluasi Komparatif Metodologi dan Implikasi Strategis")

    comp_df = pd.DataFrame({
        "Dimensi Evaluasi": [
            "Definisi Unit Keranjang",
            "Jumlah Unit Analisis",
            "Kepadatan Matriks (Density)",
            "Kalibrasi Minimum Support",
            "Cakupan Atribut Transaksi",
            "Keterbatasan Metodologis",
            "Relevansi Keputusan Bisnis"
        ],
        "Track 1: Jurnal Acuan (Rahmawati et al., 2025)": [
            "Agregasi riwayat pembelian per Customer Reference ID",
            "50 keranjang pelanggan (dari 3.400 catatan)",
            f"Sangat padat ({(avg_items_per_cust / 50) * 100:.1f}% terisi per pelanggan)",
            "Tinggi (50% - 85%), karena akumulasi transaksi 1 tahun penuh",
            "Single-dimensional (hanya entitas produk)",
            "Menggabungkan pembelian beda tanggal ke dalam satu keranjang (artificial co-occurrence)",
            "Terbatas pada rekomendasi produk umum berbasis riwayat historis jangka panjang"
        ],
        "Track 2: Pendekatan Multi-Dimensi (Usulan)": [
            "Transaksi individual per kejadian belanja (event-level)",
            "2.750 transaksi valid (setelah pembersihan missing nominal)",
            "Jarang / Sparse (3 fitur aktif dari 54 kolom per transaksi)",
            "Rendah-spesifik (0,36% - 2,65%), menyesuaikan 50 variasi produk",
            "Multi-dimensional (Product=, Spending=Low/High, Payment=Cash/Credit Card)",
            "Tidak memetakan bundling antar-item dalam satu kunjungan karena 97,03% belanja tunggal",
            "Presisi tinggi untuk perancangan promo spesifik kanal pembayaran (cashback dan cicilan kartu kredit)"
        ]
    })
    st.table(comp_df)

    st.markdown("#### Implikasi Manajerial bagi Ritel Fashion")
    st.markdown(
        """
        * **Optimalisasi Program Kartu Kredit pada Segmen High-Spend:** Kombinasi aturan tiga dimensi 
          `{Product=X, Spending=High} -> {Payment=Credit Card}` memberikan dasar kuantitatif untuk menetapkan 
          produk mana yang layak mendapatkan fasilitas cicilan 0% atau *cashback* dengan syarat minimum transaksi.
        * **Efisiensi Subsidi Promosi Reguler:** Aturan dua dimensi `{Product=X} -> {Payment=Y}` memisahkan 
          produk yang secara alami dibeli menggunakan tunai maupun kartu kredit, sehingga insentif kanal pembayaran 
          dapat diarahkan secara selektif tanpa menggerus margin pada produk berfrekuensi rendah.
        """
    )