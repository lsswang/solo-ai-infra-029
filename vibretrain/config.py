"""固定常量：模型、数据、训练种子全部固定，不接受外部随机源。"""

# ---- 训练编排 ----
ROUNDS = 3                  # 模拟 3 轮
UPDATES_PER_ROUND = 6       # 每轮 6 次更新
BATCH_SIZE = 16             # 每轮 6 批 × 16 = 96 个有效使用身份
SEED_BASE = 20261210        # 固定主种子
ATOL = 1e-9                 # 双精度参考核对绝对容差
TIME_BUDGET_SECONDS = 18.0  # 中间一档训练 + 凭条复查时间限
MEMORY_BUDGET_BYTES = 1073741824  # 工作进程峰值常驻内存合计（1 GiB）

# ---- 振动数据 ----
N_SAMPLES = 240             # 台上同时处理 240 段
MAX_FRAMES = 64             # 每段不长于 64 帧
N_CHANNELS = 4              # 多路读数
N_CLASSES = 4               # 故障等级数
HIDDEN = 32
LR = 0.05                    # 固定学习率（SGD）

# ---- 标样版本与对照样本（固定，便于复核） ----
ZERO_FRAME_IDS = ("S007", "S153")                 # 零有效帧对照
CORRECTED_ID = "S042"                              # 被更正标样
CORRECT_VERSION = 2
CORRECT_ELIGIBLE_ROUND = 1                        # v2 自第 2 轮（r=1）起有资格
CORRUPTED_ID = "S099"                              # 输入损坏对照
CROSS_PROCESS_ID = "S010"                          # 跨进程同号身份对照（各轮均入选）
# 断电（已消费、复核尚不可见）对照，在 demo 中按轮注入；
# 须落在 A 分片（前半）且经确定性选批入选该轮，保证有训练收据
CRASH_ROUND = 1
CRASH_ID = "S003"

# 证据文件名
FN_REGISTRY = "registry.jsonl"
FN_WAL = "wal.jsonl"
FN_RECEIPTS = "receipts.jsonl"
FN_MANIFEST = "manifest_r{r}.json"
FN_STATE = "state.json"
RAW_DIR = "raw"
