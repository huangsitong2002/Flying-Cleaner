"""参数表：无人机、清洗单元与污渍模型、电站布局、语言接口默认设置。"""
import os

UAV = {"v": 5.0, "W_max": 25.0, "B_max": 1200.0, "T_refill": 60.0, "tau_0": 10.0}

TYPES = ["cemented", "organic", "dust", "clean"]
TYPE_P = [0.20, 0.30, 0.30, 0.20]
DOSE = {"cemented": 0.30, "organic": 0.20, "dust": 0.10}
LOSS_MEDIAN = {"cemented": 0.20, "organic": 0.10, "dust": 0.05}
LOSS_SIGMA, LOSS_LO, LOSS_HI = 0.5, 0.01, 0.60
CAND_LOSS = 0.02

UNIT_MODULES = 8
MODULE_W = 1.1
MODULE_AREA = 2.0
MODULE_P = 400.0
Q_SPRAY = 0.20

PITCH = (9.0, 5.0)
GAP = 2.0
SCALES = {"S": (5, 5), "M": (10, 10), "L": (20, 20)}
BLOCKS = {"S": (1, 1), "M": (2, 2), "L": (4, 4)}
ZONES = ["NW", "NE", "SW", "SE"]
CALIB_TARGET = 0.60
DP_RNG_OFFSET = 1_000_000

RHO_BOOST = 1.5
SIGMA_SHARE = 0.1

LLM_BASE_URL = os.getenv("FC_LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("FC_LLM_MODEL", "deepseek-v4-flash")
LLM_KEY_ENV = "DEEPSEEK_API_KEY"
