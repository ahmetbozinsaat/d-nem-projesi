# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — Eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretmesi gereken dosyalar:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "hasar"

PARAMETRELER = {
    "lr_c": 1.0,
    "lr_max_iter": 1000,
    "rf_n_estimators": 300,
    "rf_max_depth": 8,
    "rf_min_samples_leaf": 3,
    "gbc_n_estimators": 300,
    "gbc_learning_rate": 0.05,
    "gbc_max_depth": 4,
    "gbc_subsample": 0.8,
    "random_state": 42,
}

SINIRLAR = [
    "Eğitim verisindeki yapısal özellikler, malzeme dayanımları ve sismik etki aralıklarının dışındaki uç değerlerde hasar sınıfı tahmin güvenilirliği düşebilir.",
    "Tahminler veri setindeki kayıtlarla sınırlıdır; sahaya özel hasar tespit raporları ve doğrusal/doğrusal olmayan yapısal analizlerin yerine geçmez.",
]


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
    if ad == "lr":
        return Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=True)),
            ("model", LogisticRegression(
                C=PARAMETRELER["lr_c"],
                max_iter=PARAMETRELER["lr_max_iter"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    if ad == "rf":
        return Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=False)),
            ("model", RandomForestClassifier(
                n_estimators=PARAMETRELER["rf_n_estimators"],
                max_depth=PARAMETRELER["rf_max_depth"],
                min_samples_leaf=PARAMETRELER["rf_min_samples_leaf"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    if ad == "gbc":
        return Pipeline([
            ("prep", _on_isleme_olustur(X, olcekli=False)),
            ("model", GradientBoostingClassifier(
                n_estimators=PARAMETRELER["gbc_n_estimators"],
                learning_rate=PARAMETRELER["gbc_learning_rate"],
                max_depth=PARAMETRELER["gbc_max_depth"],
                subsample=PARAMETRELER["gbc_subsample"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    raise ValueError(f"Bilinmeyen aday: {ad}")


def main():
    X, y, gruplar = veri_yukle(MODUL)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    taban_sonuc = taban_olc(MODUL, X, y, gruplar)

    aday_adlari = ["lr", "rf", "gbc"]
    aday_modelleri = {ad: _aday_olustur(ad, X) for ad in aday_adlari}
    cv_sonuclari = {ad: cv_olc(MODUL, aday_modelleri[ad], X, y, gruplar) for ad in aday_adlari}

    skor_anahtari = "f1_macro" if "f1_macro" in next(iter(cv_sonuclari.values())) else next(iter(next(iter(cv_sonuclari.values())).keys()))
    en_iyi_ad = max(aday_adlari, key=lambda ad: cv_sonuclari[ad][skor_anahtari])
    en_iyi_model = aday_modelleri[en_iyi_ad]
    en_iyi_cv = cv_sonuclari[en_iyi_ad]

    en_iyi_model.fit(X, y)

    if en_iyi_ad == "gbc":
        algoritma_adi = "GradientBoostingClassifier"
        secilen_parametreler = {
            "n_estimators": PARAMETRELER["gbc_n_estimators"],
            "learning_rate": PARAMETRELER["gbc_learning_rate"],
            "max_depth": PARAMETRELER["gbc_max_depth"],
            "subsample": PARAMETRELER["gbc_subsample"],
            "random_state": PARAMETRELER["random_state"],
        }
    elif en_iyi_ad == "rf":
        algoritma_adi = "RandomForestClassifier"
        secilen_parametreler = {
            "n_estimators": PARAMETRELER["rf_n_estimators"],
            "max_depth": PARAMETRELER["rf_max_depth"],
            "min_samples_leaf": PARAMETRELER["rf_min_samples_leaf"],
            "random_state": PARAMETRELER["random_state"],
        }
    else:
        algoritma_adi = "LogisticRegression"
        secilen_parametreler = {
            "C": PARAMETRELER["lr_c"],
            "max_iter": PARAMETRELER["lr_max_iter"],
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
