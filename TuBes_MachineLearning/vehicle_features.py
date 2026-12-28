import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Batas atas harga yang masuk akal (data tertinggi sekitar $2,07 juta). Mencegah ledakan eksponensial
# ketika model log-linear mengekstrapolasi pada mobil super langka.
MSRP_MAKS = 2_500_000


def expm1_dibatasi(z):
    """Kebalikan log1p dengan batas atas harga, dipakai sebagai inverse_func TransformedTargetRegressor."""
    return np.expm1(np.clip(z, None, np.log1p(MSRP_MAKS)))


class VehicleFeatureBuilder(BaseEstimator, TransformerMixin):
    """Membersihkan fitur mentah kendaraan dan membuat fitur turunan.

    Semua nilai yang dipelajari dari data (median HP per grup, modus bahan bakar, tahun acuan,
    daftar kategori pasar) diambil di fit() dari DATA LATIH saja dan dipakai ulang di transform().
    Karena itu objek ini aman dimasukkan ke Pipeline, dan input mentah baru (misalnya dari aplikasi
    Streamlit) dapat langsung diproses tanpa langkah manual.
    """

    def fit(self, X, y=None):
        X = self._bersihkan(X.copy())
        self.fuel_mode_ = X["Engine Fuel Type"].mode()[0]
        X["Engine Fuel Type"] = X["Engine Fuel Type"].fillna(self.fuel_mode_)
        self.ref_year_ = int(X["Year"].max())
        self.hp_group_medians_ = X.groupby(["Make", "Engine Cylinders"])["Engine HP"].median()
        self.hp_global_median_ = X["Engine HP"].median()
        kategori = X["Market Category"].fillna("Standard").str.get_dummies(sep=",").columns
        self.market_categories_ = sorted(self._nama_mc(c) for c in kategori)
        return self

    @staticmethod
    def _nama_mc(c):
        return "MC_" + c.strip().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _bersihkan(X):
        # Silinder 0 untuk mobil listrik dan mesin rotari (Mazda RX-7/RX-8): bukan data hilang
        nol_silinder = X["Engine Cylinders"].isnull() & (
            (X["Engine Fuel Type"] == "electric") | (X["Model"].isin(["RX-7", "RX-8"]))
        )
        X.loc[nol_silinder, "Engine Cylinders"] = 0.0
        # Jumlah pintu dilengkapi dari bentuk bodi
        X.loc[X["Number of Doors"].isnull() & (X["Vehicle Style"] == "Sedan"), "Number of Doors"] = 4.0
        X.loc[X["Number of Doors"].isnull() & (X["Vehicle Style"] == "Coupe"), "Number of Doors"] = 2.0
        return X

    def transform(self, X):
        X = self._bersihkan(X.copy())
        X["Engine Fuel Type"] = X["Engine Fuel Type"].fillna(self.fuel_mode_)

        # Engine HP: median grup (Make, Cylinders) dari data latih, lalu median global
        kunci = pd.MultiIndex.from_frame(X[["Make", "Engine Cylinders"]])
        dari_grup = pd.Series(kunci.map(self.hp_group_medians_).to_numpy(dtype=float), index=X.index)
        X["Engine HP"] = X["Engine HP"].fillna(dari_grup).fillna(self.hp_global_median_)

        # Kategori pasar menjadi kolom biner dengan daftar kolom yang selalu sama
        mc = X["Market Category"].fillna("Standard").str.get_dummies(sep=",")
        mc.columns = [self._nama_mc(c) for c in mc.columns]
        mc = mc.reindex(columns=self.market_categories_, fill_value=0)

        X["Vehicle_Age"] = self.ref_year_ - X["Year"]
        X["Avg_MPG"] = (X["highway MPG"] + X["city mpg"]) / 2.0
        X["HP_per_Cylinder"] = X["Engine HP"] / (X["Engine Cylinders"] + 1.0)
        return pd.concat([X.drop(columns=["Market Category"]), mc], axis=1)
