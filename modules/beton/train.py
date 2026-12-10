# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — Eğitim betiği.

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretmesi gereken dosyalar:        modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "beton"

PARAMETRELER = {
    # Aday 1: Doğrusal baseline (Ridge)
    "ridge_alpha": 10.0,
    # Aday 2: Yapay sinir ağı (hedef StandardScaler ile ölçeklendirilir)
    "mlp_hidden_layer_sizes": (64, 32),
    "mlp_alpha": 0.1,
    "mlp_learning_rate_init": 0.005,
    "mlp_max_iter": 1000,
    # Aday 3: Gradient Boosting (seçilen ana aday)
    "gbr_n_estimators": 400,
    "gbr_learning_rate": 0.05,
    "gbr_max_depth": 4,
    "gbr_subsample": 0.8,
    "gbr_min_samples_leaf": 5,
    # Ortak rastgelelik tohumu
    "random_state": 42,
}

SINIRLAR = [
    "Eğitim verisindeki karışım bileşenleri (çimento, cüruf, kül, su, süperakışkanlaştırıcı, agrega) ve kür yaşı aralıklarının dışındaki uç değerlerde tahmin güvenilirliği düşebilir.",
    "Dayanım yalnızca karışım oranları ve numune yaşına göre tahmin edilir; sahadaki sıkıştırma kalitesi, kür sıcaklığı/nemi veya test yükleme hızı gibi saha koşulları modele dahil değildir.",
]


def _aday_olustur(ad):
    if ad == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"], random_state=PARAMETRELER["random_state"])),
        ])
    if ad == "mlp":
        base_mlp = MLPRegressor(
            hidden_layer_sizes=PARAMETRELER["mlp_hidden_layer_sizes"],
            alpha=PARAMETRELER["mlp_alpha"],
            learning_rate_init=PARAMETRELER["mlp_learning_rate_init"],
            max_iter=PARAMETRELER["mlp_max_iter"],
            early_stopping=True,
            random_state=PARAMETRELER["random_state"],
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", TransformedTargetRegressor(
                regressor=base_mlp,
                transformer=StandardScaler(),
            )),
        ])
    if ad == "gbr":
        return Pipeline([
            ("model", GradientBoostingRegressor(
                n_estimators=PARAMETRELER["gbr_n_estimators"],
                learning_rate=PARAMETRELER["gbr_learning_rate"],
                max_depth=PARAMETRELER["gbr_max_depth"],
                subsample=PARAMETRELER["gbr_subsample"],
                min_samples_leaf=PARAMETRELER["gbr_min_samples_leaf"],
                random_state=PARAMETRELER["random_state"],
            )),
        ])
    raise ValueError(f"Bilinmeyen aday: {ad}")


def main():
    X, y, gruplar = veri_yukle(MODUL)

    # 1. Hiç öğrenmeyen taban model ölçümü
    taban_sonuc = taban_olc(MODUL, X, y, gruplar)

    # 2. Aday modellerin çapraz doğrulama ile karşılaştırılması
    aday_adlari = ["ridge", "mlp", "gbr"]
    aday_modelleri = {ad: _aday_olustur(ad) for ad in aday_adlari}
    cv_sonuclari = {ad: cv_olc(MODUL, aday_modelleri[ad], X, y, gruplar) for ad in aday_adlari}

    # 3. Çapraz doğrulama r2 skoruna göre en iyi adayı seç
    en_iyi_ad = max(aday_adlari, key=lambda ad: cv_sonuclari[ad]["r2"])
    en_iyi_model = aday_modelleri[en_iyi_ad]
    en_iyi_cv = cv_sonuclari[en_iyi_ad]

    # 4. Seçilen modeli TÜM eğitim verisiyle eğit ve kaydet
    en_iyi_model.fit(X, y)

    if en_iyi_ad == "gbr":
        algoritma_adi = "GradientBoostingRegressor"
        secilen_parametreler = {
            "n_estimators": PARAMETRELER["gbr_n_estimators"],
            "learning_rate": PARAMETRELER["gbr_learning_rate"],
            "max_depth": PARAMETRELER["gbr_max_depth"],
            "subsample": PARAMETRELER["gbr_subsample"],
            "min_samples_leaf": PARAMETRELER["gbr_min_samples_leaf"],
            "random_state": PARAMETRELER["random_state"],
        }
    elif en_iyi_ad == "mlp":
        algoritma_adi = "MLPRegressor + TransformedTargetRegressor(StandardScaler)"
        secilen_parametreler = {
            "hidden_layer_sizes": PARAMETRELER["mlp_hidden_layer_sizes"],
            "alpha": PARAMETRELER["mlp_alpha"],
            "learning_rate_init": PARAMETRELER["mlp_learning_rate_init"],
            "max_iter": PARAMETRELER["mlp_max_iter"],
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
