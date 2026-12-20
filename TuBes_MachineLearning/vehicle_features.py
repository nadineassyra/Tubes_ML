
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MSRP_MAKS = 2_500_000


def expm1_dibatasi(z):
    return np.expm1(np.clip(z, None, np.log1p(MSRP_MAKS)))


class VehicleFeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = self._bersihkan(X.copy())

        self.fuel_mode_ = X["Engine Fuel Type"].mode()[0]
        X["Engine Fuel Type"] = X["Engine Fuel Type"].fillna(
            self.fuel_mode_
        )

        self.ref_year_ = int(X["Year"].max())

        self.hp_group_medians_ = X.groupby(
            ["Make", "Engine Cylinders"]
        )["Engine HP"].median()

        self.hp_global_median_ = X["Engine HP"].median()

        kategori = X["Market Category"].fillna(
            "Standard"
        ).str.get_dummies(sep=",").columns

        self.market_categories_ = sorted(
            self._nama_mc(c) for c in kategori
        )

        return self

    @staticmethod
    def _nama_mc(c):
        return "MC_" + c.strip().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _bersihkan(X):
        nol_silinder = X["Engine Cylinders"].isnull() & (
            (X["Engine Fuel Type"] == "electric")
            | X["Model"].isin(["RX-7", "RX-8"])
        )

        X.loc[nol_silinder, "Engine Cylinders"] = 0.0

        X.loc[
            X["Number of Doors"].isnull()
            & (X["Vehicle Style"] == "Sedan"),
            "Number of Doors"
        ] = 4.0

        X.loc[
            X["Number of Doors"].isnull()
            & (X["Vehicle Style"] == "Coupe"),
            "Number of Doors"
        ] = 2.0

        return X

    def transform(self, X):
        X = self._bersihkan(X.copy())

        X["Engine Fuel Type"] = X["Engine Fuel Type"].fillna(
            self.fuel_mode_
        )

        kunci = pd.MultiIndex.from_frame(
            X[["Make", "Engine Cylinders"]]
        )

        dari_grup = pd.Series(
            kunci.map(self.hp_group_medians_).to_numpy(dtype=float),
            index=X.index
        )

        X["Engine HP"] = (
            X["Engine HP"]
            .fillna(dari_grup)
            .fillna(self.hp_global_median_)
        )

        mc = X["Market Category"].fillna(
            "Standard"
        ).str.get_dummies(sep=",")

        mc.columns = [self._nama_mc(c) for c in mc.columns]

        mc = mc.reindex(
            columns=self.market_categories_,
            fill_value=0
        )

        X["Vehicle_Age"] = self.ref_year_ - X["Year"]

        X["Avg_MPG"] = (
            X["highway MPG"] + X["city mpg"]
        ) / 2.0

        X["HP_per_Cylinder"] = (
            X["Engine HP"] / (X["Engine Cylinders"] + 1.0)
        )

        return pd.concat(
            [X.drop(columns=["Market Category"]), mc],
            axis=1
        )
