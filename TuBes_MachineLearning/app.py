import base64
import json
import struct
from pathlib import Path

import altair as alt
import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# Kelas dan fungsi kustom harus dapat diimpor agar joblib bisa memuat pipeline
from vehicle_features import VehicleFeatureBuilder, expm1_dibatasi  # noqa: F401

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_msrp.joblib"
OPTIONS_PATH = BASE_DIR / "app_options.json"

_UBJSON_INT_FMTS = {
    "i": (">b", 1),
    "U": (">B", 1),
    "I": (">h", 2),
    "l": (">i", 4),
    "L": (">q", 8),
}
_UBJSON_FLOAT_FMTS = {"d": (">f", 4), "D": (">d", 8)}

SKENARIO_NYATA = [
    ("🚗 City Car", {"Make": "Toyota", "Model": "Corolla iM", "Year": 2017, "Engine HP": 137.0, "MSRP": 18750}),
    ("🚙 SUV Keluarga", {"Make": "Honda", "Model": "Pilot", "Year": 2015, "Engine HP": 250.0, "MSRP": 34720}),
    ("🚘 Luxury Sedan", {"Make": "BMW", "Model": "5 Series", "Year": 2016, "Engine HP": 255.0, "MSRP": 59650}),
    ("🏎️ Supercar", {"Make": "Lamborghini", "Model": "Gallardo", "Year": 2014, "Engine HP": 560.0, "MSRP": 202000}),
]

st.set_page_config(page_title="Prediksi Harga Kendaraan (MSRP)", page_icon="🚗", layout="wide")


def _decode_ubjson(buf: bytes):
    """Dekode payload UBJSON XGBoost untuk memulihkan model lintas OS (Linux -> Windows)."""
    pos = 0

    def read_fmt(fmt: str, size: int):
        nonlocal pos
        val = struct.unpack_from(fmt, buf, pos)[0]
        pos += size
        return val

    def read_int() -> int:
        nonlocal pos
        tag = chr(buf[pos])
        pos += 1
        fmt, size = _UBJSON_INT_FMTS[tag]
        return read_fmt(fmt, size)

    def read_str() -> str:
        nonlocal pos
        n = read_int()
        s = buf[pos : pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def read_container_header():
        nonlocal pos
        elem_type = None
        if buf[pos] == ord("$"):
            pos += 1
            elem_type = chr(buf[pos])
            pos += 1
        if buf[pos] == ord("#"):
            pos += 1
            return elem_type, read_int()
        return elem_type, None

    def decode_val(tag=None):
        nonlocal pos
        if tag is None:
            tag = chr(buf[pos])
            pos += 1
        if tag in ("Z", "N"):
            return None
        if tag == "T":
            return True
        if tag == "F":
            return False
        if tag in _UBJSON_INT_FMTS:
            return read_fmt(*_UBJSON_INT_FMTS[tag])
        if tag in _UBJSON_FLOAT_FMTS:
            return read_fmt(*_UBJSON_FLOAT_FMTS[tag])
        if tag == "C":
            ch = chr(buf[pos])
            pos += 1
            return ch
        if tag in ("S", "H"):
            return read_str()
        if tag == "{":
            elem_type, count = read_container_header()
            obj = {}
            if count is not None:
                for _ in range(count):
                    key = read_str()
                    obj[key] = decode_val(elem_type)
            else:
                while buf[pos] != ord("}"):
                    key = read_str()
                    obj[key] = decode_val()
                pos += 1
            return obj
        if tag == "[":
            elem_type, count = read_container_header()
            if count is not None:
                return [decode_val(elem_type) for _ in range(count)]
            arr = []
            while buf[pos] != ord("]"):
                arr.append(decode_val())
            pos += 1
            return arr
        raise ValueError(f"Tag UBJSON tidak dikenal: {tag!r}")

    return decode_val()


def _muat_model_lintas_os():
    """Muat pipeline joblib; tangani perbedaan rng_state std::mt19937 antara Linux dan Windows."""
    orig_setstate = xgb.Booster.__setstate__

    def safe_setstate(self, state):
        try:
            return orig_setstate(self, state)
        except xgb.core.XGBoostError as err:
            if "input stream corrupted" not in str(err):
                raise
            payload = _decode_ubjson(bytes(state["handle"]))
            booster = xgb.Booster()
            booster.load_model(bytearray(json.dumps(payload["Model"]), "utf-8"))
            cfg = payload["Config"]
            gp = cfg.get("learner", {}).get("generic_param", {})
            if "rng_state" in gp:
                fresh_cfg = json.loads(booster.save_config())
                gp["rng_state"] = fresh_cfg["learner"]["generic_param"]["rng_state"]
            booster.load_config(json.dumps(cfg))
            return orig_setstate(self, booster.__getstate__())

    xgb.Booster.__setstate__ = safe_setstate
    try:
        return joblib.load(MODEL_PATH)
    finally:
        xgb.Booster.__setstate__ = orig_setstate


@st.cache_resource
def muat_model():
    """Muat pipeline terlatih dengan fallback lintas sistem operasi."""
    try:
        return joblib.load(MODEL_PATH)
    except xgb.core.XGBoostError as err:
        if "input stream corrupted" not in str(err):
            raise
        return _muat_model_lintas_os()


@st.cache_data
def muat_opsi():
    """Muat konfigurasi dropdown, distribusi harga merek, dan metrik evaluasi."""
    with open(OPTIONS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _muat_df_opsi(opsi: dict) -> pd.DataFrame:
    """Bangun tabel kombinasi spesifikasi dari app_options.json, tanpa membaca CSV."""
    if "vehicle_options" not in opsi:
        raise ValueError(
            "app_options.json belum memiliki key 'vehicle_options'. "
            "Ekspor daftar kombinasi spesifikasi kendaraan dari Colab terlebih dahulu."
        )
    df = pd.DataFrame(opsi["vehicle_options"])
    return df


def _format_delta_dolar(nilai: float, persen: float | None = None, desimal_persen: int = 1) -> str:
    """Format selisih dolar dengan tanda +/- di depan simbol $ agar terbaca rapi di st.metric."""
    tanda = "+" if nilai >= 0 else "-"
    teks = f"{tanda}${abs(nilai):,.0f}"
    if persen is not None:
        teks += f" ({persen:+.{desimal_persen}f}%)"
    return teks


def _rapikan_nama_fitur(nama: str) -> str:
    """Hapus prefiks ColumnTransformer agar nama fitur pada grafik mudah dibaca."""
    for prefiks, label in (
        ("mc__MC_", "Kategori: "),
        ("high_cat__", ""),
        ("num__", ""),
        ("low_cat__", ""),
    ):
        if nama.startswith(prefiks):
            return label + nama[len(prefiks) :].replace("_", " ")
    return nama


def _prediksi_skenario(df: pd.DataFrame, kriteria: dict, model) -> dict:
    """Ambil satu baris nyata dari data.csv lalu bandingkan MSRP asli vs prediksi model."""
    mask = pd.Series(True, index=df.index)
    for kolom, nilai in kriteria.items():
        mask &= df[kolom] == nilai
    cocok = df.loc[mask]
    if cocok.empty:
        raise ValueError(
            f"Skenario {kriteria.get('Make')} {kriteria.get('Model')} "
            "tidak ditemukan pada vehicle_options di app_options.json."
        )
    baris = cocok.iloc[[0]].to_frame().T
    fitur = baris.drop(columns=["MSRP"])
    aktual = float(baris["MSRP"].iloc[0])
    prediksi = float(model.predict(fitur)[0])
    selisih = prediksi - aktual
    persen = (selisih / aktual) * 100.0
    row = baris.iloc[0]
    return {
        "make": str(row["Make"]),
        "model": str(row["Model"]),
        "year": int(row["Year"]),
        "fuel": str(row["Engine Fuel Type"]),
        "hp": int(row["Engine HP"]),
        "cyl": float(row["Engine Cylinders"]),
        "nama": f"{row['Make']} {row['Model']} ({int(row['Year'])})",
        "ringkasan": f"{int(row['Engine HP'])} HP • {row['Vehicle Style']} • {row['Engine Fuel Type']}",
        "aktual": aktual,
        "prediksi": prediksi,
        "selisih": selisih,
        "persen": persen,
    }


def _catat_riwayat(
    sumber: str,
    make: str,
    model_name: str,
    year: int,
    fuel: str,
    hp: int,
    cyl: float,
    prediksi: float,
    median_pasar: float,
    aktual: float | None = None,
):
    """Tambahkan entri simulasi terbaru ke tabel riwayat sesi."""
    st.session_state["riwayat_prediksi"].insert(0, {
        "Skenario": sumber,
        "Merek": make,
        "Model": model_name,
        "Tahun": year,
        "Bahan Bakar": fuel,
        "HP": hp,
        "Silinder": cyl,
        "Harga Asli ($)": f"${aktual:,.0f}" if aktual is not None else "—",
        "Prediksi ($)": round(prediksi),
        "vs Median Pasar ($)": round(prediksi - median_pasar),
    })


def _tampilkan_sidebar(opsi: dict, model):
    """Render tombol skenario kendaraan nyata dan perbandingan hasil di sidebar."""
    st.sidebar.header("🎯 Uji Skenario Nyata")
    st.sidebar.caption("Klik skenario untuk membandingkan prediksi dengan MSRP pada app_options.json.")
    median_pasar = float(opsi.get("market_median_msrp", 29995.0))

    for label, kriteria in SKENARIO_NYATA:
        if st.sidebar.button(label, width="stretch"):
            df = _muat_df_opsi(opsi)
            hasil = _prediksi_skenario(df, kriteria, model)
            hasil["skenario"] = label
            st.session_state["skenario_terpilih"] = hasil
            _catat_riwayat(
                sumber=label,
                make=hasil["make"],
                model_name=hasil["model"],
                year=hasil["year"],
                fuel=hasil["fuel"],
                hp=hasil["hp"],
                cyl=hasil["cyl"],
                prediksi=hasil["prediksi"],
                median_pasar=median_pasar,
                aktual=hasil["aktual"],
            )

    hasil = st.session_state.get("skenario_terpilih")
    if hasil:
        st.sidebar.divider()
        st.sidebar.subheader(hasil["skenario"])
        st.sidebar.markdown(f"**{hasil['nama']}**")
        st.sidebar.caption(hasil["ringkasan"])
        st.sidebar.metric("Harga Asli (Actual MSRP)", f"${hasil['aktual']:,.0f}")
        st.sidebar.metric(
            "Prediksi Model",
            f"${hasil['prediksi']:,.0f}",
            delta=_format_delta_dolar(hasil["selisih"], hasil["persen"], desimal_persen=2),
        )


def _grafik_distribusi_merek(make: str, opsi: dict, harga_prediksi: float | None = None):
    """Render histogram distribusi harga merek dari app_options.json dengan penanda prediksi."""
    daftar_harga = opsi.get("prices_per_make", {}).get(make, [])
    if not daftar_harga:
        st.info(f"Data distribusi harga untuk merek **{make}** belum tersedia.")
        return

    median_merek = float(opsi.get("make_median_msrp", {}).get(make, np.median(daftar_harga)))
    df_harga = pd.DataFrame({"MSRP": daftar_harga})
    max_bins = min(24, max(6, len(set(daftar_harga))))

    hist = (
        alt.Chart(df_harga)
        .mark_bar(color="#4c78a8", opacity=0.78)
        .encode(
            x=alt.X("MSRP:Q", bin=alt.Bin(maxbins=max_bins), title="Harga MSRP ($)", axis=alt.Axis(format="$,.0f")),
            y=alt.Y("count()", title="Jumlah Model/Varian"),
            tooltip=[
                alt.Tooltip("MSRP:Q", bin=alt.Bin(maxbins=max_bins), title="Rentang Harga ($)", format="$,.0f"),
                alt.Tooltip("count()", title="Jumlah Data"),
            ],
        )
    )

    lapisan = [hist]
    median_df = pd.DataFrame([{"MSRP": median_merek, "label": f"Median {make}: ${median_merek:,.0f}"}])
    lapisan.append(
        alt.Chart(median_df)
        .mark_rule(color="#6c757d", strokeDash=[5, 4], strokeWidth=2)
        .encode(x="MSRP:Q", tooltip=[alt.Tooltip("label:N", title="Acuan")])
    )

    if harga_prediksi is not None:
        pred_df = pd.DataFrame([{"MSRP": harga_prediksi, "label": f"Prediksi: ${harga_prediksi:,.0f}"}])
        lapisan.append(
            alt.Chart(pred_df)
            .mark_rule(color="#d62728", strokeWidth=3)
            .encode(x="MSRP:Q", tooltip=[alt.Tooltip("label:N", title="Posisi Prediksi")])
        )
        lapisan.append(
            alt.Chart(pred_df)
            .mark_text(align="left", dx=6, dy=-8, color="#d62728", fontWeight="bold")
            .encode(x="MSRP:Q", y=alt.value(14), text="label:N")
        )

    chart = alt.layer(*lapisan).properties(
        height=310,
        title=f"Distribusi Harga Merek {make} (n = {len(daftar_harga):,} unit, 2001–2017)",
    )
    st.altair_chart(chart, width="stretch")


def _nilai_urut(series: pd.Series):
    """Ambil pilihan unik dari dataset, urutkan angka/nilai teks, dan pertahankan nilai kosong."""
    nilai = series.dropna().unique().tolist()
    try:
        nilai = sorted(nilai)
    except TypeError:
        nilai = sorted(nilai, key=lambda x: str(x).lower())
    if series.isna().any():
        nilai.append(None)
    return nilai


def _label_nilai(nilai):
    return "(Kosong / tidak tersedia)" if pd.isna(nilai) else str(nilai)


def _filter_nilai(df: pd.DataFrame, kolom: str, nilai):
    """Filter nilai biasa maupun nilai kosong dari tabel opsi."""
    return df[df[kolom].isna()] if pd.isna(nilai) else df[df[kolom].eq(nilai)]


def _reset_spesifikasi():
    """Hapus pilihan spesifikasi agar terisi ulang saat Make/Model berubah."""
    for key in (
        "cascade_year", "cascade_fuel", "cascade_hp", "cascade_cyl",
        "cascade_trans", "cascade_drive", "cascade_doors", "cascade_category",
        "cascade_size", "cascade_style", "cascade_hwy", "cascade_city",
        "cascade_popularity",
    ):
        st.session_state.pop(key, None)


def _reset_model_dan_spesifikasi():
    """Reset Model dan seluruh spesifikasi ketika Make berubah."""
    st.session_state.pop("cascade_model", None)
    _reset_spesifikasi()


def _isi_dropdown_spesifikasi(df_model: pd.DataFrame, kolom: str, label: str, key: str):
    """Dropdown dengan opsi dari Make+Model terpilih dan nilai awal dari satu baris model."""
    pilihan = _nilai_urut(df_model[kolom])
    if not pilihan:
        st.error(f"Tidak ada pilihan yang tersedia untuk {label} pada model ini.")
        return None

    # Saat Make/Model baru dipilih, gunakan spesifikasi dari baris kendaraan pertama.
    if key not in st.session_state:
        nilai_awal = df_model.iloc[0][kolom]
        if pd.isna(nilai_awal):
            nilai_awal = None
        st.session_state[key] = nilai_awal if nilai_awal in pilihan else pilihan[0]
    elif st.session_state[key] not in pilihan:
        st.session_state[key] = pilihan[0]

    return st.selectbox(
        label,
        pilihan,
        format_func=_label_nilai,
        key=key,
    )


def _tampilkan_tab_simulasi(opsi: dict, model):
    """Form: Make/Model menentukan nilai awal spesifikasi; semua spesifikasi tetap bisa dipilih."""
    st.subheader("Simulasi Spesifikasi Kendaraan")
    st.caption(
        "Pilih merek dan model. Spesifikasi lainnya akan terisi otomatis sesuai kendaraan, "
        "tetapi setiap dropdown tetap bisa diubah."
    )

    kolom_fitur = [
        "Make", "Model", "Year", "Engine Fuel Type", "Engine HP",
        "Engine Cylinders", "Transmission Type", "Driven_Wheels",
        "Number of Doors", "Market Category", "Vehicle Size",
        "Vehicle Style", "highway MPG", "city mpg", "Popularity",
    ]
    kolom_spesifikasi = [
        ("Year", "Tahun kendaraan", "cascade_year"),
        ("Engine Fuel Type", "Bahan bakar", "cascade_fuel"),
        ("Engine HP", "Tenaga mesin (HP)", "cascade_hp"),
        ("Engine Cylinders", "Jumlah silinder", "cascade_cyl"),
        ("Transmission Type", "Transmisi", "cascade_trans"),
        ("Driven_Wheels", "Penggerak roda", "cascade_drive"),
        ("Number of Doors", "Jumlah pintu", "cascade_doors"),
        ("Market Category", "Kategori pasar (Market Category)", "cascade_category"),
        ("Vehicle Size", "Ukuran kendaraan", "cascade_size"),
        ("Vehicle Style", "Bentuk bodi", "cascade_style"),
        ("highway MPG", "Konsumsi jalan raya (highway MPG)", "cascade_hwy"),
        ("city mpg", "Konsumsi dalam kota (city MPG)", "cascade_city"),
        ("Popularity", "Popularitas", "cascade_popularity"),
    ]
    try:
        df = _muat_df_opsi(opsi).copy()
    except (KeyError, TypeError, ValueError) as err:
        st.error(str(err))
        return

    kolom_wajib = kolom_fitur + ["MSRP"]
    kolom_hilang = [kolom for kolom in kolom_wajib if kolom not in df.columns]
    if kolom_hilang:
        st.error(
            "Kolom berikut belum tersedia di vehicle_options pada app_options.json: "
            + ", ".join(kolom_hilang)
        )
        return

    # Make dan Model menjadi dasar pemilihan semua spesifikasi.
    make_options = _nilai_urut(df["Make"])
    make_default = opsi.get("defaults", opsi.get("default", {})).get("Make")
    if "cascade_make" not in st.session_state and make_default in make_options:
        st.session_state["cascade_make"] = make_default
    if "cascade_make" in st.session_state and st.session_state["cascade_make"] not in make_options:
        st.session_state.pop("cascade_make", None)

    kiri, kanan = st.columns(2)
    with kiri:
        make = st.selectbox(
            "Merek (Make)", make_options, format_func=_label_nilai,
            key="cascade_make", on_change=_reset_model_dan_spesifikasi,
        )

        df_make = df[df["Make"].eq(make)]
        model_options = _nilai_urut(df_make["Model"])
        if not model_options:
            st.warning("Tidak ada model untuk merek tersebut.")
            return
        if "cascade_model" in st.session_state and st.session_state["cascade_model"] not in model_options:
            st.session_state.pop("cascade_model", None)
        model_name = st.selectbox(
            "Model", model_options, format_func=_label_nilai,
            key="cascade_model", on_change=_reset_spesifikasi,
        )

    # Semua nilai spesifikasi diambil dari seluruh varian Make+Model ini.
    # Dengan begitu dropdown tetap menyediakan alternatif, bukan terkunci pada satu baris.
    df_model = df_make[df_make["Model"].eq(model_name)].copy()
    if df_model.empty:
        st.warning("Tidak ada data spesifikasi untuk kombinasi Make dan Model tersebut.")
        return

    spesifikasi = {}
    kolom_kiri = kolom_spesifikasi[:7]
    kolom_kanan = kolom_spesifikasi[7:]
    with kiri:
        for kolom, label, key in kolom_kiri:
            spesifikasi[kolom] = _isi_dropdown_spesifikasi(df_model, kolom, label, key)
    with kanan:
        for kolom, label, key in kolom_kanan:
            spesifikasi[kolom] = _isi_dropdown_spesifikasi(df_model, kolom, label, key)

    st.caption(
        f"Pilihan spesifikasi mengikuti {make} {model_name} "
        f"({len(df_model)} kombinasi/varian tersedia)."
    )

    baris_input = {"Make": make, "Model": model_name, **spesifikasi}
    baris = pd.DataFrame([baris_input], columns=kolom_fitur)

    median_pasar = float(opsi.get("market_median_msrp", 29995.0))
    test_mae = float(opsi.get("test_mae", opsi.get("model_evaluation", {}).get("test", {}).get("mae", 0.0)))

    if st.button("Prediksi harga", type="primary"):
        try:
            harga = float(model.predict(baris)[0])
            median_merek = float(opsi.get("make_median_msrp", {}).get(make, median_pasar))
            selisih_pasar = harga - median_pasar
            selisih_merek = harga - median_merek

            st.session_state["prediksi_terakhir"] = {
                "make": make,
                "model": model_name,
                "year": spesifikasi["Year"],
                "harga": harga,
                "median_pasar": median_pasar,
                "selisih_pasar": selisih_pasar,
                "persen_pasar": (selisih_pasar / median_pasar) * 100.0 if median_pasar else 0.0,
                "median_merek": median_merek,
                "selisih_merek": selisih_merek,
                "persen_merek": (selisih_merek / median_merek) * 100.0 if median_merek else 0.0,
                "batas_bawah": max(0.0, harga - test_mae),
                "batas_atas": harga + test_mae,
            }
            _catat_riwayat(
                sumber="Manual",
                make=make,
                model_name=model_name,
                year=int(spesifikasi["Year"]) if pd.notna(spesifikasi["Year"]) else 0,
                fuel=str(spesifikasi["Engine Fuel Type"]),
                hp=int(spesifikasi["Engine HP"]) if pd.notna(spesifikasi["Engine HP"]) else 0,
                cyl=float(spesifikasi["Engine Cylinders"]) if pd.notna(spesifikasi["Engine Cylinders"]) else 0.0,
                prediksi=harga,
                median_pasar=median_pasar,
            )
        except Exception as err:
            st.error(f"Prediksi gagal dilakukan: {err}")

    hasil = st.session_state.get("prediksi_terakhir")
    if hasil:
        st.divider()
        st.markdown(f"#### Hasil Prediksi: {hasil['make']} {hasil['model']} ({hasil['year']})")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Perkiraan Harga MSRP",
            f"${hasil['harga']:,.0f}",
            delta=f"{_format_delta_dolar(hasil['selisih_merek'], hasil['persen_merek'])} vs median {hasil['make']}",
        )
        c2.metric(
            f"Selisih vs Median Pasar (${hasil['median_pasar']:,.0f})",
            _format_delta_dolar(hasil["selisih_pasar"]),
            delta=f"{hasil['persen_pasar']:+.1f}% dari median pasar",
        )
        c3.metric(
            "Rentang Toleransi Estimasi",
            f"${hasil['batas_bawah']:,.0f} – ${hasil['batas_atas']:,.0f}",
            delta=f"Prediksi ± ${test_mae:,.0f} (Test MAE)",
            delta_color="off",
        )

    st.divider()
    hasil = st.session_state.get("prediksi_terakhir")
    merek_grafik = hasil["make"] if hasil and hasil["make"] == make else make
    harga_garis = hasil["harga"] if hasil and hasil["make"] == make else None
    _grafik_distribusi_merek(merek_grafik, opsi, harga_garis)
    st.caption("Garis merah menunjukkan posisi prediksi saat ini; garis abu-abu putus-putus menunjukkan median harga merek.")

    riwayat = st.session_state["riwayat_prediksi"]
    if riwayat:
        st.divider()
        kepala_kiri, kepala_kanan = st.columns([4, 1])
        kepala_kiri.markdown("#### Riwayat Simulasi Sesi Ini")
        if kepala_kanan.button("Hapus riwayat", width="stretch"):
            st.session_state["riwayat_prediksi"] = []
            st.session_state["prediksi_terakhir"] = None
            st.rerun()
        st.dataframe(pd.DataFrame(riwayat), width="stretch", hide_index=True)


def _gambar_actual_vs_predicted(opsi: dict):
    """Buat grafik statis Actual vs. Predicted pada skala log (Panel 2)."""
    avp = opsi["actual_vs_predicted"]
    aktual = np.asarray(avp["actual"], dtype=float)
    prediksi = np.asarray(avp["predicted"], dtype=float)
    test = opsi["model_evaluation"]["test"]

    fig, ax = plt.subplots(figsize=(15, 8))
    ax.scatter(aktual, prediksi, s=22, alpha=0.38, color="#1f77b4", edgecolors="none", label="Data uji (n = 1.967)")
    batas = [min(aktual.min(), prediksi.min()), max(aktual.max(), prediksi.max())]
    ax.plot(batas, batas, "r--", lw=1.6, label="Garis ideal (Actual = Predicted)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    formatter = mticker.FuncFormatter(lambda x, _: f"${x:,.0f}")
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlabel("Harga Asli / Actual MSRP ($)", fontsize=13, labelpad=10)
    ax.set_ylabel("Prediksi Model ($)", fontsize=13, labelpad=10)
    ax.set_title("Harga Aktual dibandingkan Hasil Prediksi", fontweight="bold", fontsize=18, pad=16)
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=11)
    ax.text(
        0.97,
        0.05,
        f"R² Log = {test['r2_log']:.3f}\nR² tanpa 1 outlier = {test['r2_no_outlier']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    return fig


def _gambar_top10_importance(model):
    """Buat Horizontal Bar Chart Top-10 Feature Importance dari XGBRegressor terlatih."""
    nama_fitur = model.named_steps["prep"].get_feature_names_out()
    bobot = model.named_steps["model"].regressor_.feature_importances_
    top10 = (
        pd.DataFrame({"fitur": [_rapikan_nama_fitur(n) for n in nama_fitur], "importance": bobot})
        .sort_values("importance", ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(15, 7.5))
    bars = ax.barh(top10["fitur"], top10["importance"], color="#2e8b57", height=0.68)
    ax.invert_yaxis()
    ax.set_xlabel("Skor Kepentingan Fitur", fontsize=14, labelpad=10)
    ax.set_title("10 Faktor yang Paling Berpengaruh pada Prediksi", fontweight="bold", fontsize=19, pad=18)
    ax.tick_params(axis="y", labelsize=13)
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_xlim(0, top10["importance"].max() * 1.18)
    for bar in bars:
        val = bar.get_width()
        ax.text(val + top10["importance"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=12)
    fig.tight_layout()
    return fig


def _tampilkan_tab_evaluasi(opsi: dict, model):
    """Halaman evaluasi dengan grafik dan tabel berukuran besar agar mudah dibaca."""
    evaluasi = opsi["model_evaluation"]
    train = evaluasi["train"]
    test = evaluasi["test"]

    st.subheader(f"Performa Model: {evaluasi['best_model']}")
    st.caption("Ringkasan hasil pengujian model pada data pelatihan dan data pengujian.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train R²", f"{train['r2']:.4f}", delta=f"R² Log: {train['r2_log']:.3f}", delta_color="off")
    c2.metric("Test R²", f"{test['r2']:.4f}", delta=f"Gap: {train['r2'] - test['r2']:.4f}", delta_color="off")
    c3.metric("Test MAE", f"${test['mae']:,.0f}", delta=f"Train: ${train['mae']:,.0f}", delta_color="off")
    c4.metric("Test RMSE", f"${test['rmse']:,.0f}", delta=f"Train: ${train['rmse']:,.0f}", delta_color="off")

    st.divider()
    st.markdown("### Kesesuaian Harga Aktual dan Prediksi")
    st.markdown('<p class="chart-note">Setiap titik mewakili kendaraan pada data uji. Semakin dekat titik dengan garis merah, semakin dekat hasil prediksi dengan harga sebenarnya.</p>', unsafe_allow_html=True)
    fig_avp = _gambar_actual_vs_predicted(opsi)
    st.pyplot(fig_avp, width="stretch")
    plt.close(fig_avp)

    st.divider()
    st.markdown("### Faktor yang Paling Berpengaruh")
    st.markdown('<p class="chart-note">Grafik menunjukkan tingkat kepentingan fitur yang digunakan model, bukan pengaruh sebab-akibat terhadap harga.</p>', unsafe_allow_html=True)
    fig_imp = _gambar_top10_importance(model)
    st.pyplot(fig_imp, width="stretch")
    plt.close(fig_imp)

    with st.expander("Lihat tabel evaluasi dan detail teknis model", expanded=False):
        st.markdown("#### Ringkasan metrik")
        ringkas_df = pd.DataFrame([
            {"Pembagian Data": "Data pelatihan", "Jumlah Data": 7864, "R² (Harga)": train["r2"], "R² (Log)": train["r2_log"], "MAE ($)": train["mae"], "RMSE ($)": train["rmse"]},
            {"Pembagian Data": "Data pengujian", "Jumlah Data": 1967, "R² (Harga)": test["r2"], "R² (Log)": test["r2_log"], "MAE ($)": test["mae"], "RMSE ($)": test["rmse"]},
        ])
        st.dataframe(
            ringkas_df.style.format({"R² (Harga)": "{:.4f}", "R² (Log)": "{:.3f}", "MAE ($)": "${:,.2f}", "RMSE ($)": "${:,.2f}"}),
            width="stretch", hide_index=True, height=150,
            column_config={
                "Pembagian Data": st.column_config.TextColumn(width="medium"),
                "Jumlah Data": st.column_config.NumberColumn(width="small", format="%d"),
            },
        )

        st.markdown("#### Perbandingan eksperimen 10 model")
        comp_df = pd.DataFrame(evaluasi["comparison"])
        format_comp = {c: "{:.4f}" for c in ["Train R2", "Test R2"] if c in comp_df.columns}
        format_comp.update({c: "${:,.2f}" for c in ["Test MAE ($)", "Test RMSE ($)"] if c in comp_df.columns})
        comp_config = {}
        for col in comp_df.columns:
            if col.lower() == "model":
                comp_config[col] = st.column_config.TextColumn("Nama Model", width="large")
            else:
                comp_config[col] = st.column_config.NumberColumn(width="medium")
        st.caption("Tabel ditampilkan selebar halaman agar nama model dan nilai evaluasi lebih mudah dibaca.")
        st.dataframe(
            comp_df.style.format(format_comp),
            width="stretch",
            hide_index=True,
            height=min(480, 46 + 38 * len(comp_df)),
            column_config=comp_config,
        )

        st.markdown("#### Arsitektur pipeline")
        for i, item in enumerate(opsi["architecture"], start=1):
            with st.container(border=True):
                st.markdown(f"**{i}. {item['tahap']}**")
                st.write(item["detail"])


def _muat_gambar_latar(nama_file: str) -> str:
    """Muat gambar dari folder aplikasi dan ubah menjadi data URI untuk CSS."""
    path_gambar = BASE_DIR / nama_file
    if not path_gambar.exists():
        return ""
    encoded = base64.b64encode(path_gambar.read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def _muat_latar_hero():
    return _muat_gambar_latar("autoprice_background.webp")


def _muat_latar_halaman():
    return _muat_gambar_latar("autoprice_page_background.webp")


def _terapkan_tampilan(latar_hero: str = "", latar_halaman: str = ""):
    """Gaya AutoPrice: foto latar tetap terlihat, konten dan teks tetap kontras."""
    css = r"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

      html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
      }

      /* FOTO LATAR HALAMAN: overlay dibuat tipis agar foto benar-benar terlihat */
      .stApp {
        background-image:
          linear-gradient(rgba(244,248,253,.42), rgba(244,248,253,.48)),
          url("__PAGE_BG__");
        background-position: center center;
        background-size: cover;
        background-attachment: fixed;
        background-repeat: no-repeat;
      }

      /* Header Streamlit tetap terang agar menu tidak tenggelam */
      [data-testid="stHeader"] {
        background: rgba(248,250,253,.88);
        backdrop-filter: blur(12px);
      }

      .block-container {
        max-width: 1500px;
        /* Beri ruang di atas agar header Streamlit tidak menutupi AutoPrice/Pengaturan */
        padding: 5.25rem clamp(1rem, 2.4vw, 2.5rem) 3rem !important;
      }

      /* Header aplikasi berada di bawah toolbar Streamlit, bukan tertimpa */
      [data-testid="stHorizontalBlock"] {
        scroll-margin-top: 5rem;
      }

      /* Warna teks dasar: gelap dan kontras */
      .stApp, .stApp p, .stApp label,
      .stApp [data-testid="stMarkdownContainer"] {
        color: #172b4d;
      }

      /* Caption: ubah warna teks saja, tanpa kotak/latar tambahan */
      div[data-testid="stCaptionContainer"],
      div[data-testid="stCaptionContainer"] p,
      div[data-testid="stCaptionContainer"] span,
      div[data-testid="stCaptionContainer"] * {
        color: #102a4c !important;
        -webkit-text-fill-color: #102a4c !important;
        opacity: 1 !important;
        font-weight: 600 !important;
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
        padding: 0 !important;
      }
      div[data-testid="stCaptionContainer"] {
        margin-top: 5px;
      }

      h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif;
        color: #102a4c !important;
        letter-spacing: -.025em;
      }
      h1 { font-weight: 800; }

      /* Header metrik */
      [data-testid="stMetric"] {
        background: rgba(255,255,255,.94);
        border: 1px solid #dce5ef;
        padding: 18px 20px;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(24,39,75,.08);
      }
      [data-testid="stMetricLabel"] { color: #475569 !important; }
      [data-testid="stMetricValue"] {
        color: #173b67 !important;
        font-family: 'Manrope', sans-serif;
      }

      /* Semua tombol: teks dipaksa kontras, termasuk elemen di dalam tombol */
      div.stButton > button {
        border-radius: 11px;
        min-height: 3.1rem;
        font-weight: 700;
        border: 1px solid #cbd8e7;
        cursor: pointer;
        background: #ffffff !important;
        color: #173b67 !important;
      }
      div.stButton > button p,
      div.stButton > button span,
      div.stButton > button div {
        color: inherit !important;
        -webkit-text-fill-color: currentColor !important;
      }
      div.stButton > button[kind="primary"],
      div.stButton > button[kind="primary"]:hover {
        background: #173b67 !important;
        color: #ffffff !important;
        border-color: #173b67 !important;
      }
      div.stButton > button[kind="primary"] p,
      div.stButton > button[kind="primary"] span,
      div.stButton > button[kind="primary"] div,
      div.stButton > button[data-testid="stBaseButton-primary"] p,
      div.stButton > button[data-testid="stBaseButton-primary"] span,
      div.stButton > button[data-testid="stBaseButton-primary"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
      }
      div.stButton > button:focus-visible {
        outline: 3px solid #93c5fd;
        outline-offset: 2px;
      }

      /* Label form */
      div[data-testid="stSelectbox"] > label,
      div[data-testid="stNumberInput"] > label,
      div[data-testid="stSlider"] > label {
        font-weight: 700;
        color: #243b5a !important;
      }

      /* Panel dan komponen data dibuat solid supaya grafik/tabel mudah dibaca */
      div[data-testid="stExpander"] {
        background: rgba(255,255,255,.96);
        border: 1px solid #dce5ef;
        border-radius: 13px;
      }
      div[data-testid="stTabs"] button { font-weight: 700; }
      [data-testid="stDataFrame"] {
        width: 100%;
        background: rgba(255,255,255,.98);
        border-radius: 12px;
      }
      [data-testid="stDataFrame"] [role="columnheader"] {
        font-size: .9rem !important;
        font-weight: 700 !important;
      }
      [data-testid="stDataFrame"] [role="gridcell"] {
        font-size: .9rem !important;
      }
      [data-testid="stTable"] { font-size: .92rem; }

      /* Keterangan: warna teks saja, tanpa kotak di belakangnya */
      .chart-note {
        color: #102a4c !important;
        font-size: .92rem;
        margin-top: -.45rem;
        margin-bottom: .8rem;
      }
      .section-note {
        color: #102a4c !important;
        -webkit-text-fill-color: #102a4c !important;
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
        display: block;
        padding: 0 !important;
        font-weight: 600 !important;
        margin-top: -8px;
        margin-bottom: 18px;
      }

      /* Banner utama */
      .hero {
        background-image:
          linear-gradient(90deg, rgba(7,22,43,.94) 0%, rgba(7,22,43,.82) 46%, rgba(7,22,43,.18) 100%),
          url("__BG__");
        background-position: center;
        background-size: cover;
        background-repeat: no-repeat;
        padding: 46px 42px;
        border-radius: 22px;
        color: #ffffff !important;
        margin: 8px 0 24px 0;
        min-height: 330px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 14px 34px rgba(15,35,65,.16);
      }
      .hero h1 {
        color: #ffffff !important;
        font-size: clamp(2rem, 3.2vw, 2.8rem);
        line-height: 1.18;
        margin: 0 0 12px 0;
        max-width: 680px;
      }
      .hero p {
        color: #f1f6fc !important;
        font-size: 1.05rem;
        margin: 0;
        max-width: 610px;
        line-height: 1.65;
      }
      .hero .eyebrow { color: #d5e7fa !important; }
      .eyebrow {
        color: #b9d7f2;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: 12px;
      }

      /* Kartu informasi dibuat putih solid agar teks selalu terbaca */
      .small-card {
        background: rgba(255,255,255,.96);
        border: 1px solid #dce5ef;
        border-radius: 16px;
        padding: 18px;
        min-height: 115px;
        box-shadow: 0 5px 18px rgba(24,39,75,.06);
      }
      .small-card b {
        color: #173b67 !important;
        font-size: 1rem;
      }
      .small-card span {
        color: #475569 !important;
        font-size: .9rem;
      }

      /* Popover pengaturan */
      [data-testid="stPopover"] button {
        background: rgba(255,255,255,.96) !important;
        color: #173b67 !important;
        border: 1px solid #dce5ef !important;
      }

      footer { visibility: hidden; }

      @media (max-width: 900px) {
        .block-container { padding: 4.75rem .8rem 2rem !important; }
        .hero { padding: 24px 22px; min-height: 270px; }
        .hero h1 { font-size: 1.7rem; }
      }
    </style>
    """
    css = css.replace("__BG__", latar_hero or "")
    css = css.replace("__PAGE_BG__", latar_halaman or "")
    st.markdown(css, unsafe_allow_html=True)


def _ke_halaman_prediksi():
    """Pindahkan pengguna ke halaman prediksi saat tombol beranda ditekan."""
    st.session_state["halaman_app"] = "Prediksi Harga"
    st.session_state["pilihan_halaman_app"] = "Prediksi Harga"


def _tampilkan_beranda():
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">AUTOPRICE · VEHICLE ESTIMATOR</div>
      <h1>Temukan estimasi harga<br>kendaraan dengan lebih mudah.</h1>
      <p>Masukkan spesifikasi kendaraan dan dapatkan perkiraan harga berdasarkan karakteristik kendaraan yang kamu pilih.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="small-card">🚘<br><b>Beragam kendaraan</b><br><span>Pilih merek dan model kendaraan.</span></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="small-card">📊<br><b>Estimasi berbasis data</b><br><span>Perkiraan harga dihitung dari spesifikasi kendaraan.</span></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="small-card">💡<br><b>Informasi yang mudah dibaca</b><br><span>Lihat hasil dan pembanding harga secara ringkas.</span></div>', unsafe_allow_html=True)

    st.write("")
    kiri, kanan = st.columns([1.15, 1])
    with kiri:
        st.subheader("Mulai dari spesifikasi kendaraan")
        st.markdown('<p class="section-note">Tidak perlu memahami istilah Machine Learning. Cukup isi informasi kendaraan yang tersedia.</p>', unsafe_allow_html=True)
        st.button(
            "Mulai prediksi harga  →",
            type="primary",
            use_container_width=True,
            on_click=_ke_halaman_prediksi,
            key="btn_mulai_prediksi",
        )
        st.caption("Hasil yang diberikan merupakan estimasi, bukan harga jual resmi.")
    with kanan:
        st.markdown("""
        <div class="small-card">
          <div style="font-size:2rem">🛣️</div>
          <b>Bandingkan sebelum memutuskan</b><br>
          <span>Gunakan estimasi sebagai informasi awal saat mengenali kisaran harga kendaraan.</span>
        </div>
        """, unsafe_allow_html=True)


def main():
    st.session_state.setdefault("riwayat_prediksi", [])
    st.session_state.setdefault("prediksi_terakhir", None)
    st.session_state.setdefault("skenario_terpilih", None)
    st.session_state.setdefault("halaman_app", "Beranda")

    _terapkan_tampilan(_muat_latar_hero(), _muat_latar_halaman())
    model = muat_model()
    opsi = muat_opsi()

    # Header dan menu pengaturan. Halaman evaluasi tidak ditampilkan secara default.
    kiri, kanan = st.columns([5, 1])
    with kiri:
        st.markdown("### 🚗 AutoPrice")
        st.caption("Vehicle Price Estimation")
    with kanan:
        with st.popover("⚙️ Pengaturan", use_container_width=True):
            st.markdown("**Navigasi aplikasi**")
            halaman = st.radio(
                "Pilih halaman",
                ["Beranda", "Prediksi Harga", "Pusat Evaluasi Model"],
                index=["Beranda", "Prediksi Harga", "Pusat Evaluasi Model"].index(st.session_state["halaman_app"]),
                key="pilihan_halaman_app",
                label_visibility="collapsed",
            )
            if halaman != st.session_state["halaman_app"]:
                st.session_state["halaman_app"] = halaman
                st.rerun()
            st.divider()

    st.divider()
    halaman = st.session_state["halaman_app"]

    if halaman == "Beranda":
        _tampilkan_beranda()
    elif halaman == "Prediksi Harga":
        st.title("Prediksi Harga Kendaraan")
        st.markdown('<p class="section-note">Lengkapi spesifikasi kendaraan untuk melihat estimasi harganya.</p>', unsafe_allow_html=True)
        _tampilkan_tab_simulasi(opsi, model)
    else:
        st.title("Pusat Evaluasi Model")
        st.markdown('<p class="section-note">Halaman teknis untuk melihat performa, faktor yang memengaruhi prediksi, dan proses pengembangan model.</p>', unsafe_allow_html=True)
        _tampilkan_tab_evaluasi(opsi, model)

    st.divider()
    st.caption("AutoPrice · Hasil prediksi bersifat estimasi dan dapat berbeda dari harga transaksi sebenarnya.")


main()
