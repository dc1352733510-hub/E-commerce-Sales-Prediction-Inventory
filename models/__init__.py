from __future__ import annotations

from models.xgb_model import XGBLog1PModel
from models.lightgbm_model import LightGBMLog1PModel
from models.catboost_model import CatBoostLog1PModel
from models.linear_models import RidgeLog1PModel, ElasticNetLog1PModel, MultipleLinearLog1PModel
from models.auto_best_model import AutoBestModel

model_dict = {
    "XGBLog1P": XGBLog1PModel,
    "LightGBMLog1P": LightGBMLog1PModel,
    "CatBoostLog1P": CatBoostLog1PModel,
    "RidgeLog1P": RidgeLog1PModel,
    "ElasticNetLog1P": ElasticNetLog1PModel,
    "MultipleLinearLog1P": MultipleLinearLog1PModel,
    "AutoBest": AutoBestModel,
}

