import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

WINDOW_SIZE = 512
SAMPLING_RATE = 100
TARGET_SAMPLES_PER_CLASS = 500
MILD_VOTE_WINDOW = 5
MILD_VOTE_REQUIRED = 3
SEVERE_VOTE_WINDOW = 3
SEVERE_VOTE_REQUIRED = 2
NORMAL_RESET_REQUIRED = 3
SEVERE_CONFIDENCE_THRESHOLD = 0.30
SEVERE_REPEAT_INTERVAL_SECONDS = 5 * 60
ALERT_HISTORY_LIMIT = 60
ALERT_EVENT_LIMIT = 20
HARDWARE_ONLINE_SECONDS = 10
HARDWARE_DELAY_SECONDS = 15
HARDWARE_MONITOR_INTERVAL_SECONDS = 1
MODE_CONFIRM_REQUIRED = 2

HARDWARE_FEATURE_COLS = [
    "max",
    "min",
    "mean",
    "sd",
    "rms",
    "skewness",
    "kurtosis",
    "crest",
    "form",
]


CLASS_LABELS = [
    "正常",
    "松动轻微",
    "松动严重",
    "偏心轻微",
    "偏心严重",
    "摩擦/卡滞轻微",
    "摩擦/卡滞严重",
    "冲击异常轻微",
    "冲击异常严重",
]

DEFAULT_DEVICE_TYPE = "motor"
DEVICE_TYPES = {
    "motor": {
        "name": "电机",
        "focus": "转轴、联轴器、轴承座、紧固件和同心度",
    },
    "fan": {
        "name": "风机叶片",
        "focus": "叶片积灰、变形、安装角、动平衡和外壳摩擦",
    },
    "conveyor": {
        "name": "传送带",
        "focus": "滚筒、托辊、皮带跑偏、张紧机构和异物卡滞",
    },
}
DEVICE_TYPE_ALIASES = {
    "1": "motor",
    "mode1": "motor",
    "motor": "motor",
    "电机": "motor",
    "2": "fan",
    "mode2": "fan",
    "fan": "fan",
    "风机": "fan",
    "风机叶片": "fan",
    "3": "conveyor",
    "mode3": "conveyor",
    "conveyor": "conveyor",
    "传送带": "conveyor",
}

DEVICE_FAULT_SUGGESTIONS = {
    "motor": {
        "松动": "电机场景下重点排查底座螺栓、端盖连接、轴承座固定和传感器安装面，必要时重新紧固后复测。",
        "偏心": "电机场景下重点排查转轴同心度、联轴器对中、轴承座安装偏移和转子不平衡。",
        "摩擦/卡滞": "电机场景下重点排查轴承润滑、转轴与外壳间隙、联轴器刮擦和异物进入。",
        "冲击异常": "电机场景下重点排查底座碰撞、联轴器间歇冲击、传感器松脱和轴承局部冲击。",
    },
    "fan": {
        "松动": "风机叶片场景下重点排查叶片固定螺钉、轮毂连接、外壳支架和传感器贴装是否松动。",
        "偏心": "风机叶片场景下重点排查叶片积灰、叶片变形、安装角不一致和动平衡偏移。",
        "摩擦/卡滞": "风机叶片场景下重点排查叶片与外壳刮擦、护罩干涉、轴承阻滞和异物卡入。",
        "冲击异常": "风机叶片场景下重点排查叶片周期性碰壳、外部敲击、固定件松脱和气流突变冲击。",
    },
    "conveyor": {
        "松动": "传送带场景下重点排查滚筒支架、托辊安装座、张紧机构和传感器固定是否松动。",
        "偏心": "传送带场景下重点排查滚筒偏摆、托辊偏心、皮带跑偏和张紧两侧不均衡。",
        "摩擦/卡滞": "传送带场景下重点排查皮带与挡板摩擦、托辊卡滞、异物夹入和张紧机构阻滞。",
        "冲击异常": "传送带场景下重点排查物料冲击、接头拍打、托辊局部跳动和异物周期性碰撞。",
    },
}

MODEL_PATH = os.getenv(
    "VIB_MODEL_PATH",
    os.path.join(MODEL_DIR, "fgta_net_best_final.pth"),
)
MEAN_PATH = os.path.join(DATA_DIR, "mean.npy")
STD_PATH = os.path.join(DATA_DIR, "std.npy")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
COLLECTION_DATA_PATH = os.getenv(
    "VIB_COLLECTION_DATA_PATH",
    os.path.join(DATA_DIR, "hardware_9class_512.csv"),
)
EVENT_LOG_PATH = os.path.join(LOG_DIR, "event_log.csv")
SYSTEM_EVENT_LOG_PATH = os.path.join(LOG_DIR, "system_event_log.csv")

MODEL_FEATURE_COLS = [
    "max", "min", "mean", "sd", "rms", "skewness", "kurtosis", "crest", "form",
    "ptp", "variance", "energy", "crest_margin", "impulse_factor",
    "clearance_factor", "skew_kurt", "feature_entropy", "freq_energy",
    "freq_impact", "freq_ratio", "energy_stability", "mean_diff", "rms_diff",
    "energy_diff", "kurt_diff", "mean_roll3", "rms_roll5", "energy_roll3",
    "kurt_roll5", "rms_std5", "energy_std5", "rms_ewm", "energy_ewm",
    "rms_kurt", "energy_entropy", "crest_sd", "kurt_energy",
    "rms_mean_ratio", "max_rms_ratio", "energy_mean_ratio", "time_gap",
]


