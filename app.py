from pathlib import Path
import shutil, zipfile, textwrap, os

base = Path("/mnt/data/FP-Data-Mining-Kelompok-6")
data_dir = base / "data"
data_dir.mkdir(parents=True, exist_ok=True)

# Copy the available raw dataset as Scenario 1 input.
shutil.copy2("/mnt/data/Fashion_Retail_Sales.csv", data_dir / "Fashion_Retail_Sales.csv")
# User clarified both raw files are the same source; create the Scenario 2 named copy.
shutil.copy2("/mnt/data/Fashion_Retail_Sales.csv", data_dir / "Fashion_Retail_Sales2.csv")

app_code = r'''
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
# Konfigurasi aplikasi dan lokasi dataset
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Fashion Retail | Data Mining",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

RAW_S1 = DATA_DIR / "Fashion_Retail_Sales.csv"
RAW_S2 = DATA_DIR / "Fashion_Retail_Sales2.csv"
PREP_S1 = DATA_DIR / "Fashion_Retail_Scenario_1_Preprocessed.csv"
PREP_S2 = DATA_DIR / "Fashion_Retail_Scenario_2_Preprocessed.csv"

st.title("Final Project Data Mining")
st.caption("Analisis asosiasi pada data Fashion Retail dengan dua skenario penelitian.")


@st.cache_data
def read_csv_cached(path_string):
    return pd.read_csv(path_string)


def load_raw(path, fallback=None):
    """Membaca data mentah; fallback dipakai karena kedua file mentah identik."""
    if path.exists():
        return read_csv_cached(str(path)), path.name
    if fallback is not None and fallback.exists():
        return read_csv_cached(str(fallback)), fallback.name + " (salinan sumber yang sama)"
    return None, None


def load_preprocessed(path, uploaded_file):
    """Membaca output Data Preparation tanpa menjalankan preprocessing ulang."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if path.exists():
        return read_csv_cached(str(path))
    return None


def itemset_to_text(itemset):
    return ", ".join(sorted(map(str, itemset)))


def format_itemsets(itemsets):
    if itemsets is None or itemsets.empty:
        return pd.DataFrame(columns=["itemsets", "support", "length"])
    result = itemsets.copy()
    result["itemsets"] = result["itemsets"].apply(itemset_to_text)
    result["length"] = itemsets["itemsets"].apply(len)
    return result.sort_values(["length", "itemsets"]).reset_index(drop=True)


def format_rules(rules):
    if rules is None or rules.empty:
        return pd.DataFrame(columns=[
            "antecedents", "consequents", "support", "confidence", "lift"
        ])
    result = rules.copy()
    result["antecedents"] = result["antecedents"].apply(itemset_to_text)
    result["consequents"] = result["consequents"].apply(itemset_to_text)
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    return result[cols].sort_values(
        ["lift", "confidence"], ascending=False
    ).reset_index(drop=True)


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
        "Unggah file hasil Data Preparation melalui komponen unggah di bawah "
        "atau letakkan file tersebut pada folder `data/`."
    )


# ---------------------------------------------------------------------
# Navigasi
# ---------------------------------------------------------------------
pages = [
    "Dashboard",
    "EDA Skenario 1",
    "Modeling Skenario 1",
    "EDA Skenario 2",
    "Modeling Skenario 2",
]
page = st.sidebar.radio("Navigasi", pages)
st.sidebar.divider()
st.sidebar.caption(
    "Skenario 1: FP-Growth multidimensi\n\n"
    "Skenario 2: perbandingan Apriori dan FP-Growth"
)


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
if page == "Dashboard":
    st.header("Dashboard")
    st.write(
        "Aplikasi menyajikan eksplorasi data mentah dan hasil pemodelan dari "
        "dua skenario. Kedua skenario berasal dari sumber data mentah yang sama, "
        "tetapi menggunakan representasi transaksi dan hasil preprocessing "
        "yang berbeda."
    )

    raw1, raw1_name = load_raw(RAW_S1)
    raw2, raw2_name = load_raw(RAW_S2, fallback=RAW_S1)
    p1 = load_preprocessed(PREP_S1, None)
    p2 = load_preprocessed(PREP_S2, None)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris data mentah", f"{len(raw1):,}" if raw1 is not None else "Tidak tersedia")
    c2.metric("Transaksi Skenario 1", f"{len(p1):,}" if p1 is not None else "Belum tersedia")
    c3.metric("Transaksi Skenario 2", f"{len(p2):,}" if p2 is not None else "Belum tersedia")
    c4.metric("Atribut mentah", f"{len(raw1.columns)}" if raw1 is not None else "—")

    st.subheader("Gambaran kedua skenario")
    left, right = st.columns(2)
    with left:
        st.markdown("**Skenario 1 — Analisis asosiasi multidimensi**")
        st.write(
            "- Unit transaksi: satu baris kejadian pembelian.\n"
            "- Dimensi item: Product, Payment, dan Spending.\n"
            "- Algoritma: FP-Growth.\n"
            "- Input modeling: `Fashion_Retail_Scenario_1_Preprocessed.csv`."
        )
    with right:
        st.markdown("**Skenario 2 — Perbandingan algoritma**")
        st.write(
            "- Unit transaksi: satu pelanggan.\n"
            "- Dimensi item: Product.\n"
            "- Algoritma: Apriori dan FP-Growth.\n"
            "- Input modeling: `Fashion_Retail_Scenario_2_Preprocessed.csv`."
        )

    st.info(
        "Aplikasi tidak mengulang Data Preparation. Halaman modeling membaca "
        "langsung file CSV hasil preprocessing yang dihasilkan pada tahap sebelumnya."
    )


# ---------------------------------------------------------------------
# EDA Skenario 1
# ---------------------------------------------------------------------
elif page == "EDA Skenario 1":
    st.header("Exploratory Data Analysis — Skenario 1")
    df, source_name = load_raw(RAW_S1)
    if df is None:
        st.error(f"Dataset mentah {RAW_S1.name} tidak ditemukan.")
        st.stop()

    st.caption(f"Sumber data: {source_name}")
    st.write("Eksplorasi atribut produk, nominal pembelian, dan metode pembayaran.")
    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(df):,}")
    a.metric("Produk unik", f"{df['Item Purchased'].nunique():,}" if "Item Purchased" in df else "—")
    a.metric("Pelanggan unik", f"{df['Customer Reference ID'].nunique():,}" if "Customer Reference ID" in df else "—")

    st.subheader("Ringkasan data")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Distribusi produk")
    if "Item Purchased" in df:
        counts = df["Item Purchased"].value_counts().head(20)
        st.bar_chart(counts)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Metode pembayaran")
        if "Payment Method" in df:
            st.bar_chart(df["Payment Method"].value_counts())
    with col2:
        st.subheader("Nominal pembelian")
        if "Purchase Amount (USD)" in df:
            amount = pd.to_numeric(df["Purchase Amount (USD)"], errors="coerce").dropna()
            fig, ax = plt.subplots()
            ax.hist(amount, bins=20)
            ax.set_xlabel("Purchase Amount (USD)")
            ax.set_ylabel("Frekuensi")
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Kelengkapan data")
    missing = df.isna().sum().rename("Jumlah nilai kosong").to_frame()
    st.dataframe(missing, use_container_width=True)


# ---------------------------------------------------------------------
# Modeling Skenario 1
# ---------------------------------------------------------------------
elif page == "Modeling Skenario 1":
    st.header("Modeling — Skenario 1: FP-Growth")
    st.write(
        "Pemodelan menggunakan matriks biner multidimensi hasil Data Preparation. "
        "Setiap baris merepresentasikan satu kejadian pembelian."
    )

    uploaded = st.file_uploader(
        "Unggah hasil preprocessing Skenario 1 jika belum tersedia di folder data",
        type="csv",
        key="upload_s1",
    )
    data = load_preprocessed(PREP_S1, uploaded)
    if data is None:
        show_missing_file(PREP_S1)
        st.stop()

    st.caption(f"Input modeling: {PREP_S1.name if uploaded is None else uploaded.name}")
    st.metric("Jumlah transaksi", f"{len(data):,}")
    st.metric("Jumlah kolom item", f"{len(data.columns):,}")
    st.dataframe(data.head(10), use_container_width=True)

    with st.expander("Parameter pemodelan", expanded=True):
        support = st.number_input("Minimum support", min_value=0.0001, max_value=1.0,
                                  value=0.0036, step=0.0001, format="%.4f")
        confidence = st.number_input("Minimum confidence", min_value=0.0, max_value=1.0,
                                     value=0.55, step=0.01)
        min_lift = st.number_input("Minimum lift", min_value=0.0, max_value=20.0,
                                   value=1.10, step=0.05)

    if st.button("Jalankan FP-Growth", type="primary", key="run_s1"):
        with st.spinner("Menjalankan FP-Growth..."):
            matrix = data.astype(bool)
            start = perf_counter()
            freq = fpgrowth(matrix, min_support=support, use_colnames=True)
            mining_time = perf_counter() - start

            if freq.empty:
                st.warning("Tidak ditemukan frequent itemsets dengan minimum support tersebut.")
                st.stop()

            rules = association_rules(freq, metric="confidence", min_threshold=confidence)
            # Sesuai penyaringan penelitian: antecedent mengandung Product,
            # consequent mengandung Payment, dan lift melewati batas.
            rules = rules[
                rules["antecedents"].apply(
                    lambda x: any(str(item).startswith("Product=") for item in x)
                )
                & rules["consequents"].apply(
                    lambda x: any(str(item).startswith("Payment=") for item in x)
                )
                & (rules["lift"] > min_lift)
            ]

        st.success("Pemodelan selesai.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Frequent itemsets", f"{len(freq):,}")
        m2.metric("Association rules terpilih", f"{len(rules):,}")
        m3.metric("Waktu mining itemsets", f"{mining_time:.6f} detik")
        st.caption("Waktu di atas mengukur pencarian frequent itemsets, bukan pembentukan association rules.")

        itemsets_view = format_itemsets(freq)
        rules_view = format_rules(rules)
        st.subheader("Frequent Itemsets")
        st.dataframe(itemsets_view, use_container_width=True)
        display_download(itemsets_view, "Skenario_1_Frequent_Itemsets.csv", "Unduh frequent itemsets")

        st.subheader("Association Rules")
        if rules_view.empty:
            st.info("Tidak ada aturan yang memenuhi seluruh kriteria penyaringan.")
        else:
            st.dataframe(rules_view, use_container_width=True)
            display_download(rules_view, "Skenario_1_Association_Rules.csv", "Unduh association rules")


# ---------------------------------------------------------------------
# EDA Skenario 2
# ---------------------------------------------------------------------
elif page == "EDA Skenario 2":
    st.header("Exploratory Data Analysis — Skenario 2")
    df, source_name = load_raw(RAW_S2, fallback=RAW_S1)
    if df is None:
        st.error("Dataset mentah untuk EDA Skenario 2 tidak ditemukan.")
        st.stop()

    st.caption(
        f"Sumber data: {source_name}. Kedua nama file mentah merupakan salinan dari sumber yang sama."
    )
    st.write(
        "Eksplorasi difokuskan pada identitas pelanggan dan produk yang dibeli "
        "sebagai dasar pembentukan transaksi berbasis pelanggan."
    )

    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(df):,}")
    a.metric("Pelanggan unik", f"{df['Customer Reference ID'].nunique():,}" if "Customer Reference ID" in df else "—")
    c.metric("Produk unik", f"{df['Item Purchased'].nunique():,}" if "Item Purchased" in df else "—")

    st.subheader("Distribusi produk")
    if "Item Purchased" in df:
        st.bar_chart(df["Item Purchased"].value_counts().head(20))

    st.subheader("Jumlah catatan pembelian per pelanggan")
    if {"Customer Reference ID", "Item Purchased"}.issubset(df.columns):
        per_customer = df.groupby("Customer Reference ID")["Item Purchased"].count().sort_values(ascending=False)
        st.bar_chart(per_customer.head(20))

    st.subheader("Ringkasan atribut")
    selected = [c for c in ["Customer Reference ID", "Item Purchased"] if c in df.columns]
    st.dataframe(df[selected].describe(include="all").T, use_container_width=True)


# ---------------------------------------------------------------------
# Modeling Skenario 2
# ---------------------------------------------------------------------
elif page == "Modeling Skenario 2":
    st.header("Modeling — Skenario 2: Apriori dan FP-Growth")
    st.write(
        "Kedua algoritma dijalankan pada matriks biner hasil Data Preparation "
        "yang sama. Setiap baris merepresentasikan satu pelanggan dan kolom "
        "merepresentasikan produk."
    )

    uploaded = st.file_uploader(
        "Unggah hasil preprocessing Skenario 2 jika belum tersedia di folder data",
        type="csv",
        key="upload_s2",
    )
    data = load_preprocessed(PREP_S2, uploaded)
    if data is None:
        show_missing_file(PREP_S2)
        st.stop()

    st.caption(f"Input modeling: {PREP_S2.name if uploaded is None else uploaded.name}")
    a, b = st.columns(2)
    a.metric("Transaksi pelanggan", f"{len(data):,}")
    b.metric("Kolom produk", f"{len(data.columns):,}")
    st.dataframe(data.head(10), use_container_width=True)

    with st.expander("Parameter pemodelan", expanded=True):
        support = st.number_input("Minimum support", min_value=0.001, max_value=1.0,
                                  value=0.10, step=0.01, format="%.2f", key="s2_support")
        confidence = st.number_input("Minimum confidence", min_value=0.0, max_value=1.0,
                                     value=0.60, step=0.01, key="s2_confidence")

    if st.button("Jalankan Apriori dan FP-Growth", type="primary", key="run_s2"):
        matrix = data.astype(bool)
        with st.spinner("Menjalankan kedua algoritma..."):
            start_a = perf_counter()
            freq_a = apriori(matrix, min_support=support, use_colnames=True)
            time_a = perf_counter() - start_a

            start_f = perf_counter()
            freq_f = fpgrowth(matrix, min_support=support, use_colnames=True)
            time_f = perf_counter() - start_f

            rules_a = association_rules(freq_a, metric="confidence", min_threshold=confidence) if not freq_a.empty else pd.DataFrame()
            rules_f = association_rules(freq_f, metric="confidence", min_threshold=confidence) if not freq_f.empty else pd.DataFrame()

        st.success("Kedua algoritma selesai dijalankan.")
        comparison = pd.DataFrame({
            "Metrik": ["Jumlah frequent itemsets", "Jumlah association rules", "Waktu mining frequent itemsets (detik)"],
            "Apriori": [len(freq_a), len(rules_a), time_a],
            "FP-Growth": [len(freq_f), len(rules_f), time_f],
        })
        st.subheader("Perbandingan hasil")
        st.dataframe(comparison, use_container_width=True)

        set_a = {frozenset(x) for x in freq_a["itemsets"]} if not freq_a.empty else set()
        set_f = {frozenset(x) for x in freq_f["itemsets"]} if not freq_f.empty else set()
        only_a, only_f = set_a - set_f, set_f - set_a
        common = set_a & set_f
        st.subheader("Kesesuaian frequent itemsets")
        x, y, z = st.columns(3)
        x.metric("Itemsets identik/keduanya", f"{len(common):,}")
        y.metric("Khusus Apriori", f"{len(only_a):,}")
        z.metric("Khusus FP-Growth", f"{len(only_f):,}")

        st.caption(
            "Waktu eksekusi mengukur pencarian frequent itemsets masing-masing algoritma; "
            "waktu pembentukan association rules tidak termasuk."
        )

        tab_a, tab_f = st.tabs(["Apriori", "FP-Growth"])
        with tab_a:
            st.markdown("**Frequent Itemsets — Apriori**")
            view_a = format_itemsets(freq_a)
            st.dataframe(view_a, use_container_width=True)
            display_download(view_a, "Skenario_2_Apriori_Frequent_Itemsets.csv", "Unduh itemsets Apriori")
            st.markdown("**Association Rules — Apriori**")
            rules_a_view = format_rules(rules_a)
            st.dataframe(rules_a_view, use_container_width=True)
            display_download(rules_a_view, "Skenario_2_Apriori_Association_Rules.csv", "Unduh rules Apriori")

        with tab_f:
            st.markdown("**Frequent Itemsets — FP-Growth**")
            view_f = format_itemsets(freq_f)
            st.dataframe(view_f, use_container_width=True)
            display_download(view_f, "Skenario_2_FPGrowth_Frequent_Itemsets.csv", "Unduh itemsets FP-Growth")
            st.markdown("**Association Rules — FP-Growth**")
            rules_f_view = format_rules(rules_f)
            st.dataframe(rules_f_view, use_container_width=True)
            display_download(rules_f_view, "Skenario_2_FPGrowth_Association_Rules.csv", "Unduh rules FP-Growth")
'''

(base / "app.py").write_text(textwrap.dedent(app_code).strip() + "\n", encoding="utf-8")

requirements = """streamlit>=1.32
pandas>=2.0
matplotlib>=3.7
mlxtend>=0.23
"""
(base / "requirements.txt").write_text(requirements, encoding="utf-8")

readme = """# FP Data Mining — Fashion Retail

## Struktur
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: dependensi.
- `data/Fashion_Retail_Sales.csv`: data mentah untuk EDA Skenario 1.
- `data/Fashion_Retail_Sales2.csv`: salinan sumber data mentah untuk EDA Skenario 2.
- `data/Fashion_Retail_Scenario_1_Preprocessed.csv`: output Data Preparation Skenario 1.
- `data/Fashion_Retail_Scenario_2_Preprocessed.csv`: output Data Preparation Skenario 2.

## Penting: file hasil preprocessing
Aplikasi **tidak menjalankan preprocessing ulang**. Letakkan dua file hasil preprocessing dari proses penelitian ke dalam folder `data/` dengan nama yang tepat seperti di atas. Jika file belum tersedia, halaman modeling menyediakan fitur unggah CSV.

File hasil preprocessing tidak disertakan dalam paket ini karena belum tersedia pada berkas yang diberikan di percakapan ini. Jangan menggantinya dengan data mentah atau membuat ulang file tersebut dari aplikasi.

## Menjalankan secara lokal
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Catatan
Skenario 1 menjalankan FP-Growth pada matriks biner multidimensi. Skenario 2 menjalankan Apriori dan FP-Growth pada matriks biner transaksi berbasis pelanggan.
"""
(base / "README.md").write_text(readme, encoding="utf-8")

zip_path = Path("/mnt/data/FP_Data_Mining_Streamlit_App_Revised.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in base.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(base.parent))

print("Created:", base / "app.py")
print("ZIP:", zip_path)
print("Included files:")
for p in sorted(base.rglob("*")):
    if p.is_file():
        print("-", p.relative_to(base))
