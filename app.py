from pathlib import Path
import time
import ast

import pandas as pd
import streamlit as st
import plotly.express as px
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="Final Project Data Mining - Kelompok 6",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCENARIO_1_FILE = DATA_DIR / "Data_Transaksi_2.csv"
SCENARIO_2_FILE = DATA_DIR / "Fashion_Retail_Cleaned.csv"

st.title("Final Project Data Mining")
st.caption("Association Rule Mining | Skenario 1: Apriori vs FP-Growth | Skenario 2: Multidimensional FP-Growth")


# ============================================================
# FUNGSI BANTU
# ============================================================
@st.cache_data(show_spinner=False)
def load_scenario_1(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Transaction_ID", "Items"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom Skenario 1 tidak ditemukan: {sorted(missing)}")
    df = df.dropna(subset=["Items"]).copy()
    df["Items_List"] = df["Items"].astype(str).apply(
        lambda value: [item.strip().lower() for item in value.split(",") if item.strip()]
    )
    return df


@st.cache_data(show_spinner=False)
def load_scenario_2(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Item Purchased", "Payment Method", "Spending Category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom Skenario 2 tidak ditemukan: {sorted(missing)}")
    df = df.dropna(subset=list(required)).copy()
    return df


def encode_transactions(transactions):
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(matrix, columns=encoder.columns_)


def make_rules(itemsets: pd.DataFrame, min_confidence: float) -> pd.DataFrame:
    if itemsets.empty or len(itemsets) < 2:
        return pd.DataFrame()
    try:
        return association_rules(
            itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )
    except (ValueError, KeyError):
        return pd.DataFrame()


def display_rules_table(rules: pd.DataFrame, key_prefix: str):
    if rules.empty:
        st.info("Tidak ada association rules yang memenuhi parameter saat ini. Turunkan support atau confidence untuk eksplorasi.")
        return

    view = rules.copy()
    for column in ["antecedents", "consequents"]:
        if column in view.columns:
            view[column] = view[column].apply(lambda x: ", ".join(sorted(map(str, x))))
    preferred = [c for c in ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"] if c in view.columns]
    view = view[preferred].sort_values(["lift", "confidence"], ascending=False)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh association rules (CSV)",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{key_prefix}_association_rules.csv",
        mime="text/csv",
        key=f"download_{key_prefix}",
    )


# ============================================================
# SIDEBAR NAVIGASI
# ============================================================
page = st.sidebar.radio(
    "Navigasi",
    ["Dashboard", "EDA Skenario 1", "Skenario 1 - Apriori vs FP-Growth", "EDA Skenario 2", "Skenario 2 - Multidimensional FP-Growth"],
)

# ============================================================
# LOAD DATA
# ============================================================
try:
    if not SCENARIO_1_FILE.exists() or not SCENARIO_2_FILE.exists():
        st.error("Dataset tidak ditemukan. Pastikan kedua file CSV berada di dalam folder data/ pada repository GitHub.")
        st.stop()
    data1 = load_scenario_1(str(SCENARIO_1_FILE))
    data2 = load_scenario_2(str(SCENARIO_2_FILE))
except Exception as exc:
    st.exception(exc)
    st.stop()


# ============================================================
# HALAMAN DASHBOARD
# ============================================================
if page == "Dashboard":
    st.header("Dashboard Penelitian")
    st.write("Aplikasi ini menyajikan eksplorasi data dan hasil Association Rule Mining dari dua skenario penelitian.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transaksi Skenario 1", f"{len(data1):,}")
    c2.metric("Produk unik Skenario 1", f"{data1['Items_List'].explode().nunique():,}")
    c3.metric("Baris Skenario 2", f"{len(data2):,}")
    c4.metric("Produk unik Skenario 2", f"{data2['Item Purchased'].nunique():,}")

    st.subheader("Ruang Lingkup Analisis")
    left, right = st.columns(2)
    with left:
        st.markdown("**Skenario 1 — Perbandingan algoritma**")
        st.write("Dataset transaksi digunakan untuk membandingkan Apriori dan FP-Growth dengan parameter support dan confidence yang sama.")
        st.write("File: `Data_Transaksi_2.csv`")
    with right:
        st.markdown("**Skenario 2 — FP-Growth multidimensi**")
        st.write("Setiap baris direpresentasikan melalui dimensi produk, metode pembayaran, dan kategori pengeluaran.")
        st.write("File: `Fashion_Retail_Cleaned.csv`")
    st.info("Gunakan navigasi di sisi kiri untuk melihat EDA dan menjalankan pemodelan masing-masing skenario.")


# ============================================================
# EDA SKENARIO 1
# ============================================================
elif page == "EDA Skenario 1":
    st.header("Exploratory Data Analysis — Skenario 1")
    product_counts = data1["Items_List"].explode().value_counts().rename_axis("Produk").reset_index(name="Frekuensi")
    a, b, c = st.columns(3)
    a.metric("Jumlah transaksi", f"{len(data1):,}")
    b.metric("Produk unik", f"{product_counts['Produk'].nunique():,}")
    c.metric("Rata-rata item/transaksi", f"{data1['Items_List'].str.len().mean():.2f}")

    st.subheader("Frekuensi Produk")
    top_n = st.slider("Jumlah produk yang ditampilkan", 5, min(50, len(product_counts)), min(15, len(product_counts)), key="s1_topn")
    fig = px.bar(product_counts.head(top_n).sort_values("Frekuensi"), x="Frekuensi", y="Produk", orientation="h", title=f"Top {top_n} Produk")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Pratinjau Dataset")
    st.dataframe(data1[["Transaction_ID", "Items"]].head(20), use_container_width=True, hide_index=True)


# ============================================================
# MODELING SKENARIO 1
# ============================================================
elif page == "Skenario 1 - Apriori vs FP-Growth":
    st.header("Skenario 1 — Perbandingan Apriori dan FP-Growth")
    st.write("Kedua algoritma dijalankan pada matriks transaksi yang sama dengan nilai minimum support yang sama. Association rules juga dibentuk dengan minimum confidence yang sama.")
    col1, col2 = st.columns(2)
    with col1:
        min_support_1 = st.slider("Minimum support", 0.001, 0.20, 0.02, 0.001, key="s1_support")
    with col2:
        min_conf_1 = st.slider("Minimum confidence", 0.10, 1.00, 0.50, 0.05, key="s1_conf")

    transactions1 = data1["Items_List"].tolist()
    matrix1 = encode_transactions(transactions1)
    st.caption(f"Matriks transaksi hasil encoding: {matrix1.shape[0]:,} transaksi × {matrix1.shape[1]:,} produk")

    if st.button("Jalankan Apriori dan FP-Growth", type="primary", key="run_s1"):
        with st.spinner("Menjalankan kedua algoritma..."):
            start = time.perf_counter()
            apriori_sets = apriori(matrix1, min_support=min_support_1, use_colnames=True)
            apriori_time = time.perf_counter() - start

            start = time.perf_counter()
            fp_sets = fpgrowth(matrix1, min_support=min_support_1, use_colnames=True)
            fp_time = time.perf_counter() - start

            apriori_rules = make_rules(apriori_sets, min_conf_1)
            fp_rules = make_rules(fp_sets, min_conf_1)

        st.session_state["s1_results"] = {
            "apriori_sets": apriori_sets,
            "fp_sets": fp_sets,
            "apriori_rules": apriori_rules,
            "fp_rules": fp_rules,
            "apriori_time": apriori_time,
            "fp_time": fp_time,
            "support": min_support_1,
            "confidence": min_conf_1,
        }

    result = st.session_state.get("s1_results")
    if result:
        st.subheader("Ringkasan Perbandingan")
        summary = pd.DataFrame([
            {"Algoritma": "Apriori", "Frequent Itemsets": len(result["apriori_sets"]), "Association Rules": len(result["apriori_rules"]), "Waktu (detik)": result["apriori_time"]},
            {"Algoritma": "FP-Growth", "Frequent Itemsets": len(result["fp_sets"]), "Association Rules": len(result["fp_rules"]), "Waktu (detik)": result["fp_time"]},
        ])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.download_button("Unduh tabel perbandingan", summary.to_csv(index=False).encode("utf-8-sig"), "Perbandingan_Apriori_FP_Growth.csv", "text/csv")

        tab1, tab2, tab3, tab4 = st.tabs(["Apriori Itemsets", "FP-Growth Itemsets", "Apriori Rules", "FP-Growth Rules"])
        with tab1:
            st.dataframe(result["apriori_sets"].assign(itemsets=result["apriori_sets"]["itemsets"].apply(lambda x: ", ".join(sorted(x)))), use_container_width=True, hide_index=True)
            st.download_button("Unduh Apriori itemsets", result["apriori_sets"].assign(itemsets=result["apriori_sets"]["itemsets"].apply(lambda x: ", ".join(sorted(x)))).to_csv(index=False).encode("utf-8-sig"), "Apriori_Frequent_Itemsets.csv", "text/csv")
        with tab2:
            st.dataframe(result["fp_sets"].assign(itemsets=result["fp_sets"]["itemsets"].apply(lambda x: ", ".join(sorted(x)))), use_container_width=True, hide_index=True)
            st.download_button("Unduh FP-Growth itemsets", result["fp_sets"].assign(itemsets=result["fp_sets"]["itemsets"].apply(lambda x: ", ".join(sorted(x)))).to_csv(index=False).encode("utf-8-sig"), "FP_Growth_Frequent_Itemsets.csv", "text/csv")
        with tab3:
            display_rules_table(result["apriori_rules"], "Apriori")
        with tab4:
            display_rules_table(result["fp_rules"], "FP_Growth")
    else:
        st.warning("Atur parameter, lalu klik tombol Jalankan Apriori dan FP-Growth untuk menghasilkan hasil pemodelan.")


# ============================================================
# EDA SKENARIO 2
# ============================================================
elif page == "EDA Skenario 2":
    st.header("Exploratory Data Analysis — Skenario 2")
    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(data2):,}")
    b.metric("Produk unik", f"{data2['Item Purchased'].nunique():,}")
    c.metric("Metode pembayaran", f"{data2['Payment Method'].nunique():,}")

    left, right = st.columns(2)
    with left:
        product_counts = data2["Item Purchased"].value_counts().rename_axis("Produk").reset_index(name="Frekuensi")
        fig_product = px.bar(product_counts.head(15).sort_values("Frekuensi"), x="Frekuensi", y="Produk", orientation="h", title="15 Produk Paling Sering Dibeli")
        st.plotly_chart(fig_product, use_container_width=True)
    with right:
        payment_counts = data2["Payment Method"].value_counts().rename_axis("Metode Pembayaran").reset_index(name="Frekuensi")
        fig_payment = px.pie(payment_counts, names="Metode Pembayaran", values="Frekuensi", title="Distribusi Metode Pembayaran")
        st.plotly_chart(fig_payment, use_container_width=True)

    spending_counts = data2["Spending Category"].value_counts().rename_axis("Kategori Pengeluaran").reset_index(name="Frekuensi")
    fig_spending = px.bar(spending_counts, x="Kategori Pengeluaran", y="Frekuensi", title="Distribusi Spending Category", text="Frekuensi")
    st.plotly_chart(fig_spending, use_container_width=True)

    st.subheader("Pemeriksaan Missing Values pada Dataset yang Digunakan")
    missing = data2.isna().sum().rename("Missing Values").to_frame()
    st.dataframe(missing, use_container_width=True)
    st.subheader("Pratinjau Dataset")
    st.dataframe(data2.head(20), use_container_width=True, hide_index=True)


# ============================================================
# MODELING SKENARIO 2
# ============================================================
else:
    st.header("Skenario 2 — Multidimensional FP-Growth")
    st.write("Setiap baris data direpresentasikan sebagai satu transaksi yang memuat tiga dimensi: produk, metode pembayaran, dan kategori pengeluaran.")
    st.markdown("**Parameter final penelitian:** minimum support = 0,0036; minimum confidence = 0,55; lift > 1,10.")

    transactions2 = []
    for _, row in data2.iterrows():
        transactions2.append([
            f"Product={str(row['Item Purchased']).strip()}",
            f"Payment={str(row['Payment Method']).strip()}",
            f"Spending={str(row['Spending Category']).strip()}",
        ])
    matrix2 = encode_transactions(transactions2)
    st.caption(f"Matriks transaksi hasil encoding: {matrix2.shape[0]:,} transaksi × {matrix2.shape[1]:,} item multidimensi")

    support_2 = st.number_input("Minimum support", min_value=0.0001, max_value=1.0, value=0.0036, step=0.0001, format="%.4f", key="s2_support")
    confidence_2 = st.number_input("Minimum confidence", min_value=0.01, max_value=1.0, value=0.55, step=0.01, format="%.2f", key="s2_conf")
    lift_2 = st.number_input("Minimum lift (aturan menggunakan lift > nilai ini)", min_value=0.0, max_value=20.0, value=1.10, step=0.05, format="%.2f", key="s2_lift")

    if st.button("Jalankan FP-Growth Multidimensi", type="primary", key="run_s2"):
        with st.spinner("Menjalankan FP-Growth dan membentuk association rules..."):
            start = time.perf_counter()
            itemsets2 = fpgrowth(matrix2, min_support=support_2, use_colnames=True)
            elapsed2 = time.perf_counter() - start
            rules2 = make_rules(itemsets2, confidence_2)

            if not rules2.empty:
                # Fokus aturan: antecedent memuat dimensi Product dan consequent memuat Payment/Spending.
                target_rules = rules2[
                    rules2["antecedents"].apply(lambda s: any(str(x).startswith("Product=") for x in s))
                    & rules2["consequents"].apply(lambda s: any(str(x).startswith(("Payment=", "Spending=")) for x in s))
                    & (rules2["lift"] > lift_2)
                ].copy()
            else:
                target_rules = pd.DataFrame()

        st.session_state["s2_results"] = {
            "itemsets": itemsets2,
            "rules": rules2,
            "target_rules": target_rules,
            "elapsed": elapsed2,
            "support": support_2,
            "confidence": confidence_2,
            "lift": lift_2,
        }

    result2 = st.session_state.get("s2_results")
    if result2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Frequent itemsets", f"{len(result2['itemsets']):,}")
        m2.metric("Seluruh association rules", f"{len(result2['rules']):,}")
        m3.metric("Aturan setelah filter", f"{len(result2['target_rules']):,}")
        st.metric("Waktu eksekusi FP-Growth", f"{result2['elapsed']:.4f} detik")

        tab1, tab2, tab3 = st.tabs(["Frequent Itemsets", "Seluruh Rules", "Rules Terfilter"])
        with tab1:
            sets_view = result2["itemsets"].copy()
            if not sets_view.empty:
                sets_view["itemsets"] = sets_view["itemsets"].apply(lambda x: ", ".join(sorted(x)))
            st.dataframe(sets_view, use_container_width=True, hide_index=True)
            st.download_button("Unduh frequent itemsets", sets_view.to_csv(index=False).encode("utf-8-sig"), "Hasil_Frequent_Itemsets_Skenario_2.csv", "text/csv")
        with tab2:
            display_rules_table(result2["rules"], "Skenario_2_Seluruh")
        with tab3:
            st.caption("Aturan ditampilkan jika antecedent mengandung Product, consequent mengandung Payment atau Spending, dan lift lebih besar dari ambang yang dipilih.")
            display_rules_table(result2["target_rules"], "Skenario_2_Terfilter")
    else:
        st.warning("Klik tombol Jalankan FP-Growth Multidimensi untuk menghasilkan frequent itemsets dan association rules.")

st.sidebar.divider()
st.sidebar.caption("Final Project Data Mining — Kelompok 6")
st.sidebar.caption("Hasil ditampilkan berdasarkan dataset yang disertakan dalam repository aplikasi.")
