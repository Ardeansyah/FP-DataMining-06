from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
except ImportError:
    st.error("Library mlxtend belum terpasang. Pastikan requirements.txt sudah diinstal.")
    st.stop()


# ---------------------------------------------------------------------
# Konfigurasi Halaman & Gaya Visual
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Fashion Retail | Association Rule Mining",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 1rem 1.2rem;
        border-radius: 0.6rem;
    }
    .insight-card {
        background-color: #F8FAFC;
        border-left: 4px solid #1E3A8A;
        padding: 1rem 1.2rem;
        border-radius: 0.4rem;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

RAW_S1 = DATA_DIR / "Fashion_Retail_Sales.csv"
RAW_S2 = DATA_DIR / "Fashion_Retail_Sales2.csv"
PREP_S1 = DATA_DIR / "Fashion_Retail_Scenario_1_Preprocessed.csv"
PREP_S2 = DATA_DIR / "Fashion_Retail_Scenario_2_Preprocessed.csv"

@st.cache_data
def read_csv_cached(path_string):
    return pd.read_csv(path_string)


def load_raw(path, fallback=None):
    if path.exists():
        return read_csv_cached(str(path)), path.name
    if fallback is not None and fallback.exists():
        return read_csv_cached(str(fallback)), fallback.name
    return None, None


def load_preprocessed(path, uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if path.exists():
        return read_csv_cached(str(path))
    return None


def itemset_to_text(itemset):
    return " + ".join(sorted(map(str, itemset)))


def format_itemsets(itemsets):
    if itemsets is None or itemsets.empty:
        return pd.DataFrame(columns=["Itemsets", "Support (%)", "Jumlah Item"])
    result = itemsets.copy()
    result["Itemsets"] = result["itemsets"].apply(itemset_to_text)
    result["Support (%)"] = result["support"] * 100
    result["Jumlah Item"] = itemsets["itemsets"].apply(len)
    cols = ["Itemsets", "Jumlah Item", "Support (%)"]
    return result[cols].sort_values(["Jumlah Item", "Support (%)"], ascending=[True, False]).reset_index(drop=True)


def format_rules(rules):
    if rules is None or rules.empty:
        return pd.DataFrame(columns=[
            "Jika (Antecedent)", "Maka (Consequent)", "Support (%)", "Confidence (%)", "Lift Ratio"
        ])
    result = rules.copy()
    result["Jika (Antecedent)"] = result["antecedents"].apply(itemset_to_text)
    result["Maka (Consequent)"] = result["consequents"].apply(itemset_to_text)
    result["Support (%)"] = result["support"] * 100
    result["Confidence (%)"] = result["confidence"] * 100
    result["Lift Ratio"] = result["lift"]
    cols = ["Jika (Antecedent)", "Maka (Consequent)", "Support (%)", "Confidence (%)", "Lift Ratio"]
    return result[cols].sort_values(
        ["Lift Ratio", "Confidence (%)"], ascending=False
    ).reset_index(drop=True)


def render_rules_table(df_rules):
    st.dataframe(
        df_rules,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Jika (Antecedent)": st.column_config.TextColumn("Kondisi Pembelian (Antecedent)", width="large"),
            "Maka (Consequent)": st.column_config.TextColumn("Target Pola (Consequent)", width="medium"),
            "Support (%)": st.column_config.NumberColumn("Support", format="%.2f%%"),
            "Confidence (%)": st.column_config.ProgressColumn(
                "Confidence", format="%.2f%%", min_value=0, max_value=100
            ),
            "Lift Ratio": st.column_config.NumberColumn("Lift Ratio", format="%.2fx"),
        },
    )


def render_itemsets_table(df_itemsets):
    st.dataframe(
        df_itemsets,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Itemsets": st.column_config.TextColumn("Kombinasi Item", width="large"),
            "Jumlah Item": st.column_config.NumberColumn("Panjang Itemset", format="%d"),
            "Support (%)": st.column_config.NumberColumn("Support", format="%.2f%%"),
        },
    )


def display_download(df, filename, label):
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def show_missing_file(path):
    st.warning(
        f"File **{path.name}** belum ditemukan di folder `data/`. "
        "Silakan unggah file hasil Data Preparation melalui tombol di atas."
    )


# ---------------------------------------------------------------------
# Sidebar Navigasi
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📊 FP Data Mining")
    st.caption("Analisis Pola Asosiasi Transaksi Fashion Retail")
    st.divider()

    pages = [
        "Ringkasan Proyek",
        "EDA — Skenario 1",
        "Modeling — Skenario 1",
        "EDA — Skenario 2",
        "Modeling — Skenario 2",
    ]
    page = st.radio("Menu Utama", pages, label_visibility="collapsed")

    st.divider()
    with st.expander("Panduan Singkat Metrik", expanded=False):
        st.markdown(
            """
            - **Support:** Frekuensi kemunculan kombinasi dalam seluruh transaksi.
            - **Confidence:** Peluang terjadinya target (*Consequent*) jika kondisi (*Antecedent*) terpenuhi.
            - **Lift Ratio:** Kekuatan hubungan dibanding kejadian acak (**> 1.00** berarti korelasi positif).
            """
        )


# ---------------------------------------------------------------------
# 1. Ringkasan Proyek (Dashboard)
# ---------------------------------------------------------------------
if page == "Ringkasan Proyek":
    st.title("Analisis Pola Asosiasi — Fashion Retail")
    st.markdown(
        "Dashboard eksplorasi data dan pemodelan *Association Rule Mining* untuk mengidentifikasi "
        "perilaku belanja dan preferensi kanal pembayaran pelanggan."
    )
    st.divider()

    raw1, _ = load_raw(RAW_S1)
    p1 = load_preprocessed(PREP_S1, None)
    p2 = load_preprocessed(PREP_S2, None)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Mentah", f"{len(raw1):,} baris" if raw1 is not None else "N/A")
    c2.metric("Data Bersih (Skenario 1)", f"{len(p1):,} transaksi" if p1 is not None else "Belum tersedia")
    c3.metric("Profil Pelanggan (Skenario 2)", f"{len(p2):,} pelanggan" if p2 is not None else "Belum tersedia")
    c4.metric("Atribut Awal", f"{len(raw1.columns)} kolom" if raw1 is not None else "—")

    st.markdown("### Perbandingan Pendekatan Penelitian")
    col_s1, col_s2 = st.columns(2, gap="large")

    with col_s1:
        with st.container(border=True):
            st.subheader("Skenario 1: Asosiasi Multidimensi")
            st.caption("Fokus Penelitian Utama — FP-Growth")
            st.markdown(
                """
                - **Unit Analisis:** Per kejadian transaksi (*transaction event*).
                - **Dimensi Fitur:** Produk (`Product=`), Pengeluaran (`Spending=`), dan Pembayaran (`Payment=`).
                - **Tujuan:** Menemukan kombinasi produk dan tingkat pengeluaran yang mendorong pemilihan metode pembayaran tertentu.
                """
            )

    with col_s2:
        with st.container(border=True):
            st.subheader("Skenario 2: Komparasi Algoritma")
            st.caption("Studi Pembanding — Apriori vs FP-Growth")
            st.markdown(
                """
                - **Unit Analisis:** Agregasi riwayat pembelian per pelanggan.
                - **Dimensi Fitur:** Single-dimension antar-produk (`Item Purchased`).
                - **Tujuan:** Mengevaluasi kesamaan *frequent itemsets* dan perbandingan kecepatan komputasi antara Apriori dan FP-Growth.
                """
            )


# ---------------------------------------------------------------------
# 2. EDA Skenario 1
# ---------------------------------------------------------------------
elif page == "EDA — Skenario 1":
    st.title("Exploratory Data Analysis — Skenario 1")
    df, source_name = load_raw(RAW_S1)
    if df is None:
        st.error(f"Dataset {RAW_S1.name} tidak ditemukan.")
        st.stop()

    st.caption(f"Sumber dataset: `{source_name}`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Catatan", f"{len(df):,}")
    m2.metric("Jenis Produk", f"{df['Item Purchased'].nunique():,}" if "Item Purchased" in df else "—")
    m3.metric("Pelanggan Unik", f"{df['Customer Reference ID'].nunique():,}" if "Customer Reference ID" in df else "—")
    m4.metric("Metode Bayar", f"{df['Payment Method'].nunique():,}" if "Payment Method" in df else "—")

    tab_vis, tab_stat, tab_qual = st.tabs(["Visualisasi Distribusi", "Statistik Deskriptif", "Kualitas & Kelengkapan Data"])

    with tab_vis:
        col_left, col_right = st.columns([3, 2], gap="large")
        with col_left:
            st.subheader("15 Produk Paling Sering Dibeli")
            if "Item Purchased" in df:
                counts = df["Item Purchased"].value_counts().head(15)
                st.bar_chart(counts, color="#1E3A8A")

        with col_right:
            st.subheader("Proporsi Metode Pembayaran")
            if "Payment Method" in df:
                st.bar_chart(df["Payment Method"].value_counts(), color="#3B82F6")

            st.subheader("Sebaran Nominal Pembelian (USD)")
            if "Purchase Amount (USD)" in df:
                amount = pd.to_numeric(df["Purchase Amount (USD)"], errors="coerce").dropna()
                fig, ax = plt.subplots(figsize=(6, 3.2))
                ax.hist(amount, bins=25, color="#1E3A8A", edgecolor="white")
                ax.set_xlabel("Purchase Amount (USD)")
                ax.set_ylabel("Frekuensi")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                st.pyplot(fig)
                plt.close(fig)

    with tab_stat:
        st.subheader("Ringkasan Statistik Atribut")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    with tab_qual:
        st.subheader("Pemeriksaan Nilai Kosong (Missing Values)")
        missing_df = pd.DataFrame({
            "Atribut": df.columns,
            "Tipe Data": df.dtypes.astype(str).values,
            "Nilai Kosong": df.isna().sum().values,
            "Persentase Kosong (%)": (df.isna().sum().values / len(df) * 100).round(2),
        })
        st.dataframe(missing_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# 3. Modeling Skenario 1
# ---------------------------------------------------------------------
elif page == "Modeling — Skenario 1":
    st.title("Modeling Skenario 1 — FP-Growth Multidimensi")
    st.markdown("Ekstraksi aturan asosiasi untuk mengidentifikasi pola **Produk + Pengeluaran $\\rightarrow$ Metode Pembayaran**.")

    with st.expander("Opsi Unggah Dataset Manual (Opsional)", expanded=False):
        uploaded = st.file_uploader(
            "Unggah file CSV hasil preprocessing Skenario 1 jika ingin mengganti file bawaan",
            type="csv",
            key="upload_s1",
        )

    data = load_preprocessed(PREP_S1, uploaded)
    if data is None:
        show_missing_file(PREP_S1)
        st.stop()

    with st.container(border=True):
        st.subheader("Konfigurasi Parameter Pemodelan")
        p_col1, p_col2, p_col3, p_col4 = st.columns([1, 1, 1, 1])
        with p_col1:
            support = st.number_input(
                "Minimum Support", min_value=0.0001, max_value=1.0,
                value=0.0036, step=0.0005, format="%.4f",
                help="0.0036 setara minimal 10 transaksi dari 2.750 data."
            )
        with p_col2:
            confidence = st.number_input(
                "Minimum Confidence", min_value=0.0, max_value=1.0,
                value=0.55, step=0.05, format="%.2f"
            )
        with p_col3:
            min_lift = st.number_input(
                "Minimum Lift Ratio", min_value=0.0, max_value=20.0,
                value=1.10, step=0.05, format="%.2f"
            )
        with p_col4:
            st.markdown("<br>", unsafe_allow_html=True)
            run_s1 = st.button("Jalankan Analisis", type="primary", use_container_width=True, key="run_s1")

    if run_s1 or "s1_results" in st.session_state:
        if run_s1:
            with st.spinner("Membangun FP-Tree dan mengekstrak aturan asosiasi..."):
                matrix = data.astype(bool)
                start = perf_counter()
                freq = fpgrowth(matrix, min_support=support, use_colnames=True)
                mining_time = perf_counter() - start

                if freq.empty:
                    st.warning("Tidak ditemukan frequent itemsets dengan nilai minimum support tersebut.")
                    st.stop()

                rules = association_rules(freq, metric="confidence", min_threshold=confidence)
                rules_filtered = rules[
                    rules["antecedents"].apply(lambda x: any(str(item).startswith("Product=") for item in x))
                    & rules["consequents"].apply(lambda x: any(str(item).startswith("Payment=") for item in x))
                    & (rules["lift"] > min_lift)
                ]
                st.session_state["s1_results"] = (freq, rules_filtered, mining_time)

        freq, rules, mining_time = st.session_state["s1_results"]
        itemsets_view = format_itemsets(freq)
        rules_view = format_rules(rules)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Transaksi Dianalisis", f"{len(data):,}")
        m2.metric("Frequent Itemsets", f"{len(freq):,}")
        m3.metric("Aturan Terpilih", f"{len(rules):,}")
        m4.metric("Waktu Komputasi", f"{mining_time:.4f} dtk")

        tab_rules, tab_items, tab_preview = st.tabs([
            f"Aturan Asosiasi ({len(rules_view)})",
            f"Frequent Itemsets ({len(itemsets_view)})",
            "Pratinjau Matriks Data",
        ])

        with tab_rules:
            if rules_view.empty:
                st.info("Tidak ada aturan yang memenuhi kriteria filter saat ini. Coba turunkan nilai minimum support atau confidence.")
            else:
                st.subheader("3 Pola Asosiasi Terkuat")
                top_cols = st.columns(min(3, len(rules_view)))
                for idx, col in enumerate(top_cols):
                    row = rules_view.iloc[idx]
                    with col:
                        st.markdown(
                            f"""
                            <div class="insight-card">
                                <strong>Peringkat #{idx + 1}</strong><br>
                                <span>{row['Jika (Antecedent)']}</span><br>
                                <strong>&rarr; {row['Maka (Consequent)']}</strong><br><br>
                                <small>Confidence: <b>{row['Confidence (%)']:.2f}%</b> | Lift: <b>{row['Lift Ratio']:.2f}x</b></small>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.subheader("Daftar Lengkap Aturan Terpilih")
                render_rules_table(rules_view)
                display_download(rules_view, "Skenario_1_Association_Rules.csv", "Unduh Tabel Rules (CSV)")

        with tab_items:
            render_itemsets_table(itemsets_view)
            display_download(itemsets_view, "Skenario_1_Frequent_Itemsets.csv", "Unduh Frequent Itemsets (CSV)")

        with tab_preview:
            st.caption(f"Menampilkan 10 baris pertama dari matriks biner berukuran {len(data):,} x {len(data.columns):,}.")
            st.dataframe(data.head(10), use_container_width=True)


# ---------------------------------------------------------------------
# 4. EDA Skenario 2
# ---------------------------------------------------------------------
elif page == "EDA — Skenario 2":
    st.title("Exploratory Data Analysis — Skenario 2")
    df, source_name = load_raw(RAW_S2, fallback=RAW_S1)
    if df is None:
        st.error("Dataset mentah untuk EDA Skenario 2 tidak ditemukan.")
        st.stop()

    st.caption(f"Sumber dataset: `{source_name}` (Fokus agregasi berbasis pelanggan)")

    a, b, c = st.columns(3)
    a.metric("Total Catatan Pembelian", f"{len(df):,}")
    b.metric("Pelanggan Unik", f"{df['Customer Reference ID'].nunique():,}" if "Customer Reference ID" in df else "—")
    c.metric("Jenis Produk Unik", f"{df['Item Purchased'].nunique():,}" if "Item Purchased" in df else "—")

    tab_cust, tab_prod = st.tabs(["Frekuensi Belanja Pelanggan", "Distribusi Produk"])

    with tab_cust:
        st.subheader("20 Pelanggan dengan Frekuensi Transaksi Tertinggi")
        if {"Customer Reference ID", "Item Purchased"}.issubset(df.columns):
            per_customer = df.groupby("Customer Reference ID")["Item Purchased"].count().sort_values(ascending=False)
            st.bar_chart(per_customer.head(20), color="#1E3A8A")

    with tab_prod:
        st.subheader("20 Produk Terpopuler")
        if "Item Purchased" in df:
            st.bar_chart(df["Item Purchased"].value_counts().head(20), color="#3B82F6")


# ---------------------------------------------------------------------
# 5. Modeling Skenario 2
# ---------------------------------------------------------------------
elif page == "Modeling — Skenario 2":
    st.title("Modeling Skenario 2 — Perbandingan Apriori & FP-Growth")
    st.markdown("Evaluasi kesamaan hasil dan efisiensi waktu komputasi pada matriks transaksi berbasis pelanggan.")

    with st.expander("Opsi Unggah Dataset Manual (Opsional)", expanded=False):
        uploaded = st.file_uploader(
            "Unggah file CSV hasil preprocessing Skenario 2 jika ingin mengganti file bawaan",
            type="csv",
            key="upload_s2",
        )

    data = load_preprocessed(PREP_S2, uploaded)
    if data is None:
        show_missing_file(PREP_S2)
        st.stop()

    with st.container(border=True):
        st.subheader("Konfigurasi Parameter Pembanding")
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            support = st.number_input(
                "Minimum Support", min_value=0.001, max_value=1.0,
                value=0.10, step=0.01, format="%.2f", key="s2_support"
            )
        with c2:
            confidence = st.number_input(
                "Minimum Confidence", min_value=0.0, max_value=1.0,
                value=0.60, step=0.05, format="%.2f", key="s2_confidence"
            )
        with c3:
            st.markdown("<br>", unsafe_allow_html=True)
            run_s2 = st.button("Bandingkan Algoritma", type="primary", use_container_width=True, key="run_s2")

    if run_s2 or "s2_results" in st.session_state:
        if run_s2:
            matrix = data.astype(bool)
            with st.spinner("Menjalankan Apriori dan FP-Growth..."):
                start_a = perf_counter()
                freq_a = apriori(matrix, min_support=support, use_colnames=True)
                time_a = perf_counter() - start_a

                start_f = perf_counter()
                freq_f = fpgrowth(matrix, min_support=support, use_colnames=True)
                time_f = perf_counter() - start_f

                rules_a = association_rules(freq_a, metric="confidence", min_threshold=confidence) if not freq_a.empty else pd.DataFrame()
                rules_f = association_rules(freq_f, metric="confidence", min_threshold=confidence) if not freq_f.empty else pd.DataFrame()
                st.session_state["s2_results"] = (freq_a, time_a, rules_a, freq_f, time_f, rules_f)

        freq_a, time_a, rules_a, freq_f, time_f, rules_f = st.session_state["s2_results"]

        st.divider()
        set_a = {frozenset(x) for x in freq_a["itemsets"]} if not freq_a.empty else set()
        set_f = {frozenset(x) for x in freq_f["itemsets"]} if not freq_f.empty else set()
        common = set_a & set_f

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Waktu Apriori", f"{time_a:.4f} dtk")
        m2.metric("Waktu FP-Growth", f"{time_f:.4f} dtk")
        m3.metric("Itemsets Identik", f"{len(common):,}")
        m4.metric("Rules Terbentuk", f"{len(rules_f):,}")

        comparison = pd.DataFrame({
            "Metrik Evaluasi": [
                "Jumlah Frequent Itemsets",
                "Jumlah Association Rules",
                "Waktu Eksekusi Mining (detik)",
            ],
            "Algoritma Apriori": [f"{len(freq_a):,}", f"{len(rules_a):,}", f"{time_a:.6f}"],
            "Algoritma FP-Growth": [f"{len(freq_f):,}", f"{len(rules_f):,}", f"{time_f:.6f}"],
        })
        st.subheader("Tabel Perbandingan Performa")
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        tab_a, tab_f = st.tabs(["Detail Hasil Apriori", "Detail Hasil FP-Growth"])
        with tab_a:
            st.markdown("#### Association Rules — Apriori")
            rules_a_view = format_rules(rules_a)
            render_rules_table(rules_a_view)
            display_download(rules_a_view, "Skenario_2_Apriori_Rules.csv", "Unduh Rules Apriori")

            st.markdown("#### Frequent Itemsets — Apriori")
            view_a = format_itemsets(freq_a)
            render_itemsets_table(view_a)

        with tab_f:
            st.markdown("#### Association Rules — FP-Growth")
            rules_f_view = format_rules(rules_f)
            render_rules_table(rules_f_view)
            display_download(rules_f_view, "Skenario_2_FPGrowth_Rules.csv", "Unduh Rules FP-Growth")

            st.markdown("#### Frequent Itemsets — FP-Growth")
            view_f = format_itemsets(freq_f)
            render_itemsets_table(view_f)