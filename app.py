import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Prediksi Harga Rumah Ames", page_icon="🏠", layout="wide")

TARGET = "SalePrice"
# fitur -> label pada form
NUM = {
    "Overall Qual": "Kualitas keseluruhan (1-10)", "Overall Cond": "Kondisi keseluruhan (1-10)",
    "Gr Liv Area": "Luas ruang tinggal (sq ft)", "Total Bsmt SF": "Luas basement (sq ft)",
    "1st Flr SF": "Luas lantai 1 (sq ft)", "Lot Area": "Luas tanah (sq ft)",
    "Year Built": "Tahun dibangun", "Year Remod/Add": "Tahun renovasi",
    "Full Bath": "Kamar mandi penuh", "Bedroom AbvGr": "Kamar tidur",
    "TotRms AbvGrd": "Total ruangan", "Fireplaces": "Perapian",
    "Garage Cars": "Kapasitas garasi (mobil)", "Garage Area": "Luas garasi (sq ft)",
}
CAT = {
    "Neighborhood": "Lingkungan", "House Style": "Gaya rumah",
    "Kitchen Qual": "Kualitas dapur", "Central Air": "AC sentral",
}
FEATURES = list(NUM) + list(CAT)


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "AmesHousing.csv")
    return df.drop(columns=["Unnamed: 0", "Order", "PID"], errors="ignore")


def build(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(NUM)),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), list(CAT)),
    ])
    # harga miring ke kanan, jadi model belajar pada log(harga)
    return TransformedTargetRegressor(Pipeline([("prep", prep), ("model", model)]),
                                      func=np.log1p, inverse_func=np.expm1)


@st.cache_resource(show_spinner="Melatih model (sekali saja)...")
def train():
    df = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    candidates = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=42),
    }
    cv = KFold(5, shuffle=True, random_state=42)
    models, preds, rows = {}, {}, []
    for name, est in candidates.items():
        m = build(est)
        cv_rmse = -cross_val_score(m, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error").mean()
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        models[name], preds[name] = m, p
        rows.append({"Model": name, "RMSE CV": cv_rmse, "MAE uji": mean_absolute_error(y_te, p),
                     "RMSE uji": np.sqrt(mean_squared_error(y_te, p)), "R² uji": r2_score(y_te, p)})
    res = pd.DataFrame(rows).sort_values("RMSE CV").reset_index(drop=True)
    best = res.loc[0, "Model"]  # dipilih dari CV, bukan dari data uji
    imp = permutation_importance(models[best], X_te, y_te, n_repeats=5, random_state=42, scoring="r2")
    importance = pd.DataFrame({"Fitur": FEATURES, "Penurunan R²": imp.importances_mean}).sort_values("Penurunan R²")
    return models, preds, y_te, res, best, importance


df = load_data()
page = st.sidebar.radio("Menu", ["Beranda", "Data", "EDA", "Model & Metrik", "Prediksi"])
st.sidebar.caption("UAS Machine Learning · Dataset Ames Housing")


if page == "Beranda":
    st.title("🏠 Prediksi Harga Rumah di Ames, Iowa")
    st.write("Aplikasi regresi untuk memperkirakan harga jual rumah, dari eksplorasi data sampai prediksi.")

    a, b, c = st.columns(3)
    a.metric("Jumlah rumah", f"{len(df):,}")
    b.metric("Jumlah kolom", df.shape[1])
    c.metric("Harga median", f"${df[TARGET].median():,.0f}")

    st.markdown("**Alur:** Data → EDA → Preprocessing → Pelatihan 4 model → Evaluasi → Prediksi")

    st.subheader("Identitas Kelompok 13")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Anggota 1")
        st.write("**Nama:** Rahmat Dolly Fauzan Simbolon")
        st.write("**NIM:** 241011402987")

    with col2:
        st.markdown("### Anggota 2")
        st.write("**Nama:** Mila Nur Alisah")
        st.write("**NIM:** 241911491164")

    st.caption("UAS Machine Learning")

st.caption("Kelompok 13 · UAS Machine Learning")


elif page == "Data":
    st.title("Data")
    st.dataframe(df.head(100))
    st.subheader("Statistik deskriptif")
    st.dataframe(df.describe().T)
    st.subheader("Nilai kosong")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    st.dataframe(pd.DataFrame({"Jumlah": miss, "Persen": (miss / len(df) * 100).round(1)}))
    st.caption("Pada kolom seperti Pool QC, Alley, atau Fence, kosong berarti rumah tidak punya fasilitas itu.")

elif page == "EDA":
    st.title("Exploratory Data Analysis")
    t1, t2, t3, t4 = st.tabs(["Distribusi harga", "Numerik", "Kategori", "Korelasi"])
    with t1:
        st.plotly_chart(px.histogram(df, x=TARGET, nbins=60))
        st.plotly_chart(px.histogram(x=np.log1p(df[TARGET]), nbins=60, labels={"x": "log(SalePrice)"}))
        st.write(f"Skewness harga **{df[TARGET].skew():.2f}**, setelah log **{np.log1p(df[TARGET]).skew():.2f}**. "
                 "Karena itu target ditransformasi log saat pelatihan.")
    with t2:
        col = st.selectbox("Fitur numerik", list(NUM), index=2, format_func=NUM.get)
        st.plotly_chart(px.scatter(df, x=col, y=TARGET, opacity=0.4))
    with t3:
        col = st.selectbox("Fitur kategori", list(CAT), format_func=CAT.get)
        order = df.groupby(col)[TARGET].median().sort_values().index.tolist()
        st.plotly_chart(px.box(df, x=col, y=TARGET, category_orders={col: order}))
    with t4:
        corr = df[list(NUM) + [TARGET]].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1, aspect="auto", height=700))

elif page == "Model & Metrik":
    models, preds, y_te, res, best, importance = train()
    st.title("Model & Metrik")
    st.markdown(f"""
**Preprocessing:** {len(NUM)} fitur numerik (imputasi median, standardisasi) dan {len(CAT)} fitur kategori
(imputasi modus, one-hot encoding). Target ditransformasi log. Data dibagi 80% latih dan 20% uji.
Model terbaik dipilih dari **5-fold cross-validation** pada data latih, sehingga data uji tidak ikut memilih.
""")
    st.dataframe(res.style.format({"RMSE CV": "${:,.0f}", "MAE uji": "${:,.0f}",
                                   "RMSE uji": "${:,.0f}", "R² uji": "{:.3f}"}), hide_index=True)
    st.success(f"Model terbaik menurut CV: **{best}**")
    name = st.selectbox("Lihat detail model", res["Model"])
    a, b = st.columns(2)
    fig = px.scatter(x=y_te, y=preds[name], opacity=0.5, labels={"x": "Harga asli", "y": "Prediksi"},
                     title="Asli vs prediksi")
    fig.add_shape(type="line", x0=y_te.min(), y0=y_te.min(), x1=y_te.max(), y1=y_te.max(), line={"dash": "dash"})
    a.plotly_chart(fig)
    b.plotly_chart(px.histogram(x=y_te - preds[name], nbins=50, labels={"x": "Residual (asli - prediksi)"},
                                title="Distribusi residual"))
    st.subheader(f"Fitur paling berpengaruh ({best})")
    st.plotly_chart(px.bar(importance, x="Penurunan R²", y="Fitur", orientation="h", height=550))

else:
    models, preds, y_te, res, best, importance = train()
    st.title("Prediksi Harga")
    mae = res.loc[0, "MAE uji"]
    st.caption(f"Model: {best}. Rata-rata meleset pada data uji (MAE): ${mae:,.0f}.")
    single, batch = st.tabs(["Satu rumah", "Banyak rumah (CSV)"])
    with single:
        with st.form("form"):
            cols = st.columns(3)
            row = {}
            for i, (f, label) in enumerate(NUM.items()):
                s = df[f].dropna()
                row[f] = cols[i % 3].number_input(label, int(s.min()), int(s.max()), int(s.median()))
            for i, (f, label) in enumerate(CAT.items()):
                opts = sorted(df[f].dropna().unique())
                row[f] = cols[i % 3].selectbox(label, opts, index=opts.index(df[f].mode()[0]))
            go = st.form_submit_button("Prediksi harga", type="primary")
        if go:
            price = models[best].predict(pd.DataFrame([row]))[0]
            st.metric("Perkiraan harga jual", f"${price:,.0f}")
    with batch:
        st.download_button("Unduh contoh CSV", df[FEATURES].head(5).to_csv(index=False), "contoh.csv", "text/csv")
        up = st.file_uploader("Unggah CSV", type="csv")
        if up:
            try:
                data = pd.read_csv(up)
                missing = [c for c in FEATURES if c not in data.columns]
                if missing:
                    st.error("Kolom berikut belum ada: " + ", ".join(missing))
                else:
                    data["Prediksi Harga"] = models[best].predict(data[FEATURES]).round(0)
                    st.dataframe(data)
                    st.download_button("Unduh hasil", data.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
            except (ValueError, pd.errors.ParserError) as e:
                st.error(f"File tidak bisa diproses. Periksa isinya. Rincian: {e}")
