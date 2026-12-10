# -*- coding: utf-8 -*-
"""
SEHİM MODÜLÜ — Eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretmesi gereken dosyalar:        modules/sehim/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sehim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "sehim"

PARAMETRELER = {
    "ridge_alpha": 1.0,
    "rf_n_estimators": 300,
    "rf_max_depth": 10,
    "rf_min_samples_leaf": 2,
    "gbr_n_estimators": 300,
    "gbr_learning_rate": 0.05,
    "gbr_max_depth": 4,
    "gbr_subsample": 0.8,
    "random_state": 42,
}

SINIRLAR = [
    "Eğitim verisindeki eleman boyutları, açıklık/kesit oranları, malzeme özellikleri ve yükleme aralıklarının dışındaki uç değerlerde sehim tahmin güvenilirliği düşebilir.",
    "Tahminler veri setindeki kayıtlarla sınırlıdır; ilgili yapısal tasarım yönetmelikleri ve detaylı sonlu eleman analizlerinin yerine geçmez.",
]


def _pozitif_sinirla(y):
    return np.maximum(0.0, np.asarray(y, dtype=float))


def _on_isleme_olustur(X, olcekli=False):
    sayisal_sutunlar = X.select_dtypes(include=["number"]).columns.tolist()
    kategorik_sutunlar = [c for c in X.columns if c not in sayisal_sutunlar]

    adimlar = []

    if sayisal_sutunlar:
        sayisal_adimlar = [("imputer", SimpleImputer(strategy="median"))]
        if olcekli:
            sayisal_adimlar.append(("scaler", StandardScaler()))
        adimlar.append(("sayisal", Pipeline(sayisal_adimlar), sayisal_sutunlar))

    if kategorik_sutunlar:
        kategorik_adimlar = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        adimlar.append(("kategorik", Pipeline(kategorik_adimlar), kategorik_sutunlar))

    return ColumnTransformer(transformers=adimlar, remainder="drop")


def _aday_olustur(ad, X):
    if ad == "ridge":
        temel = Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=True)),
            ("model", Ridge(
                alpha=PARAMETRELER["ridge_alpha"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    elif ad == "rf":
        temel = Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=False)),
            ("model", RandomForestRegressor(
                n_estimators=PARAMETRELER["rf_n_estimators"],
                max_depth=PARAMETRELER["rf_max_depth"],
                min_samples_leaf=PARAMETRELER["rf_min_samples_leaf"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    elif ad == "gbr":
        temel = Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=False)),
            ("model", GradientBoostingRegressor(
                n_estimators=PARAMETRELER["gbr_n_estimators"],
                learning_rate=PARAMETRELER["gbr_learning_rate"],
                max_depth=PARAMETRELER["gbr_max_depth"],
                subsample=PARAMETRELER["gbr_subsample"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    else:
        raise ValueError(f"Bilinmeyen aday: {ad}")

    return TransformedTargetRegressor(
        regressor=temel,
        func=_pozitif_sinirla,
        inverse_func=_pozitif_sinirla,
        check_inverse=False,
    )


def main():
    X, y, gruplar = veri_yukle(MODUL)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    taban_sonuc = taban_olc(MODUL, X, y, gruplar)

    aday_adlari = ["ridge", "rf", "gbr"]
    aday_modelleri = {ad: _aday_olustur(ad, X) for ad in aday_adlari}
    cv_sonuclari = {ad: cv_olc(MODUL, aday_modelleri[ad], X, y, gruplar) for ad in aday_adlari}

    skor_anahtari = "r2" if "r2" in next(iter(cv_sonuclari.values())) else next(iter(next(iter(cv_sonuclari.values())).keys()))
    en_iyi_ad = max(aday_adlari, key=lambda ad: cv_sonuclari[ad][skor_anahtari])
    en_iyi_model = aday_modelleri[en_iyi_ad]
    en_iyi_cv = cv_sonuclari[en_iyi_ad]

    en_iyi_model.fit(X, y)

    if en_iyi_ad == "gbr":
        algoritma_adi = "GradientBoostingRegressor"
        secilen_parametreler = {
            "n_estimators": PARAMETRELER["gbr_n_estimators"],
            "learning_rate": PARAMETRELER["gbr_learning_rate"],
            "max_depth": PARAMETRELER["gbr_max_depth"],
            "subsample": PARAMETRELER["gbr_subsample"],
            "random_state": PARAMETRELER["random_state"],
        }
    elif en_iyi_ad == "rf":
        algoritma_adi = "RandomForestRegressor"
        secilen_parametreler = {
            "n_estimators": PARAMETRELER["rf_n_estimators"],
            "max_depth": PARAMETRELER["rf_max_depth"],
            "min_samples_leaf": PARAMETRELER["rf_min_samples_leaf"],
            "random_state": PARAMETRELER["random_state"],
        }
    else:
        algoritma_adi = "Ridge"
        secilen_parametreler = {
            "alpha": PARAMETRELER["ridge_alpha"],
            "random_state": PARAMETRELER["random_state"],
        }

    model_kaydet(
        modul=MODUL,
        model=en_iyi_model,
        X=X,
        y=y,
        cv=en_iyi_cv,
        taban=taban_sonuc,
        algoritma=algoritma_adi,
        parametreler=secilen_parametreler,
        sinirlar=SINIRLAR,
    )


if __name__ == "__main__":
    main()
