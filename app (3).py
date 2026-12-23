import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CabaiCast", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#6d1a1a;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] [role="radiogroup"] p {color:white;}
</style>""", unsafe_allow_html=True)

POLA_FILE = "Data_Mentah_Harga_Cabai*.csv"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
         "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def label(tgl):
    return f"{BULAN[tgl.month - 1]} {tgl.year}"


unggah = st.sidebar.file_uploader("📂 Unggah dataset CSV", type="csv")
berkas = sorted(Path(__file__).parent.glob(POLA_FILE))
sumber = unggah or (berkas[-1] if berkas else None)
st.title("CabaiCast: Peramalan Harga Cabai Rawit Merah")
if sumber is None:
    st.info("Unggah file CSV harga cabai di sidebar untuk memulai.")
    st.stop()

isi = sumber.getvalue() if unggah else sumber.read_bytes()
baris = isi.decode("utf-8-sig", errors="replace").splitlines()
# cari baris judul kolom (lewati judul dan keterangan di atasnya)
awal = next((i for i, b in enumerate(baris)
             if b.strip('"').startswith("Bulan")), None)
if awal is None:
    st.error("Baris judul kolom 'Bulan' tidak ditemukan.")
    st.stop()
pemisah = ";" if ";" in baris[awal] else ","
tabel_csv = pd.read_csv(io.StringIO("\n".join(baris[awal:])),
                        sep=pemisah, dtype=str)

nilai = {}
for kolom in tabel_csv.columns[1:]:
    tahun = re.search(r"20\d\d", kolom)
    if not tahun:
        continue
    for bulan, harga in zip(tabel_csv["Bulan"], tabel_csv[kolom]):
        if bulan in BULAN:
            tgl = pd.Timestamp(int(tahun[0]), BULAN.index(bulan) + 1, 1)
            # titik adalah pemisah ribuan: 58.000 berarti 58000
            angka = str(harga).replace(".", "")
            nilai[tgl] = pd.to_numeric(angka, errors="coerce")
y = pd.Series(nilai, dtype=float).sort_index().asfreq("MS")
kosong = int(y.isna().sum())
y = y.interpolate()
if len(y) < 24:
    st.error("Data minimal 24 bulan.")
    st.stop()


def dekomposisi(y):
    d = pd.DataFrame({"Harga": y})
    d["MA_12"] = y.rolling(12).mean()
    d["CMA"] = (d["MA_12"].shift(-5) + d["MA_12"].shift(-6)) / 2
    s = (y / d["CMA"]).groupby(y.index.month).mean()
    s = s * 12 / s.sum()
    d["S"] = s.reindex(y.index.month).values
    t = np.arange(1, len(y) + 1)
    b, a = np.polyfit(t, y / d["S"], 1)
    d["T"] = a + b * t
    d["C"] = d["CMA"] / d["T"]
    d["I"] = y / (d["T"] * d["S"] * d["C"])
    return d, s, a, b


def ramal(y, n):
    _, s, a, b = dekomposisi(y)
    tgl = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=n, freq="MS")
    t = np.arange(len(y) + 1, len(y) + n + 1)
    return pd.Series((a + b * t) * s.reindex(tgl.month).values,
                     index=tgl, name="Peramalan")


def tabel(df):
    st.dataframe(df.set_axis([label(i) for i in df.index]))


st.sidebar.header("NAVIGASI")
menu = st.sidebar.radio("Menu", [
    "🏠 Dashboard", "📁 Dataset", "🧹 Preprocessing", "📉 Moving Average",
    "📊 Centered Moving Average", "📈 Trend", "🔄 Cycle", "🗓️ Seasonal Index",
    "〰️ Irregular", "🔮 Forecast", "🎯 Evaluasi Model", "📥 Download Hasil"],
    label_visibility="collapsed")

d, s, a, b = dekomposisi(y)


def tampil(kolom, keterangan):
    st.write(keterangan)
    tabel(d[kolom])
    st.line_chart(d[kolom])


if menu.endswith("Dashboard"):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Harga terakhir", f"Rp{y.iloc[-1]:,.0f}")
    k2.metric("Rata-rata", f"Rp{y.mean():,.0f}")
    k3.metric("Tertinggi", f"Rp{y.max():,.0f}", label(y.idxmax()), delta_color="off")
    k4.metric("Terendah", f"Rp{y.min():,.0f}", label(y.idxmin()), delta_color="off")
    st.line_chart(y.rename("Harga (Rp/kg)"))
elif menu.endswith("Dataset"):
    tabel(y.to_frame("Harga (Rp/kg)"))
elif menu.endswith("Preprocessing"):
    st.write(f"Jumlah periode: {len(y)}. Bulan kosong yang diinterpolasi: {kosong}.")
    tabel(y.to_frame("Harga (Rp/kg)"))
elif menu.endswith("Centered Moving Average"):
    tampil(["MA_12", "CMA"], "CMA merata-ratakan dua MA 12 yang berdekatan.")
elif menu.endswith("Moving Average"):
    tampil(["Harga", "MA_12"], "Moving average 12 bulan.")
elif menu.endswith("Trend"):
    st.latex(rf"T = {a:.2f} + ({b:.2f})t")
    tampil(["Harga", "T"], "Trend linear dari harga tanpa pengaruh musiman.")
elif menu.endswith("Cycle"):
    tampil(["C"], "Indeks siklus = CMA / Trend.")
elif menu.endswith("Seasonal Index"):
    musim = pd.DataFrame({"Bulan": BULAN, "Indeks": s.values})
    st.dataframe(musim, hide_index=True)
    st.bar_chart(musim, x="Bulan", y="Indeks", sort=False)
    st.caption("Indeks di atas 1 berarti harga bulan itu cenderung di atas trend.")
elif menu.endswith("Irregular"):
    tampil(["I"], "Komponen acak = Harga / (T × S × C).")
elif menu.endswith("Forecast"):
    f = ramal(y, st.slider("Jumlah bulan diramal", 1, 24, 12))
    tabel(f.round(0).to_frame())
    st.line_chart(pd.concat([y.rename("Aktual"), f], axis=1))
elif menu.endswith("Evaluasi Model"):
    if len(y) < 36:
        st.warning("Evaluasi memerlukan minimal 36 bulan data.")
        st.stop()
    uji = y[-12:]
    pred = ramal(y[:-12], 12)
    e = uji - pred
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE", f"Rp{e.abs().mean():,.0f}")
    k2.metric("RMSE", f"Rp{np.sqrt((e ** 2).mean()):,.0f}")
    k3.metric("MAPE", f"{(e.abs() / uji).mean() * 100:.2f}%")
    hasil = pd.DataFrame({"Aktual": uji, "Prediksi": pred})
    tabel(hasil.round(0))
    st.line_chart(hasil)
else:
    hasil = d.join(ramal(y, 12), how="outer")
    tabel(hasil)
    st.download_button("Unduh CSV", hasil.to_csv(index_label="Tanggal"),
                       "hasil_peramalan_cabai.csv", "text/csv")
