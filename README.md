# vibretrain — 振动采集台小型 Torch 再训练与独立复核

## 要解决的问题

复核员按某次实际训练用过的信息重放标样，但标样在两个 CPU 工作进程之间交换或
进程重启后，**实际扰动变了，重放页面却仍显示两次一致**。根因是扰动派生隐含了
进程本地随机状态或到达顺序。

本项目的根治方式：

1. **扰动只由 `(轮次, 有效使用身份 uid)` 经 BLAKE2b 派生**，不读进程号、不读
   到达顺序、不持有跨重启随机状态。同轮同 uid 在任何进程、任何重送批次、任何
   续跑时点得到同一 `perturbation_id` 与逐位相同的扰动张量；轮次进入派生因子，
   下一轮全体换扰动。
2. **证据先行、登记与归账分离**。`registry/raw/WAL` 只表示登记；零有效帧、封条
   损坏一律拒绝且无凭条；训练收据 `receipts` 只有真正消费一次才追加，重复归账
   被拒绝。独立复核入口只读证据，不参与训练、不持有随机状态。

## 身份口径

| 概念 | 定义 |
| --- | --- |
| `sid` | 标样自然编号（跨轮稳定） |
| `version` | 原始采样版本，更正升版，旧版历史事实不可改写 |
| `uid` | 有效使用身份 `digest(round, sid, version)`，同轮同标样至多一个 |
| `perturbation_id` | `digest("perturb", 主种子, round, uid)` |

## 目录结构

```
vibretrain/
  config.py        固定常量（3 轮 × 6 更新、1e-9、18s、1GiB、对照样本）
  hashing.py       稳定哈希（禁用 Python 随机化 hash）
  samples.py       240 段固定合成振动（≤64 帧 ×4 路，float64）、更正/损坏
  perturbation.py  扰动标识与张量的确定性派生
  model.py         固定初始化的小型 MLP（双精度）、权重封条
  shard.py         分片文件交接（mmap），避免 spawn pickle 内存峰值
  worker.py        CPU 工作进程：摄取/封条校验/登记/WAL（不导入 torch）
  evidence.py      证据目录：registry/raw/wal/receipts/manifest
  training.py      确定性选批 + 6 次更新 + 收据归账（参考与台上共用纯函数）
  recovery.py      断电恢复：ingested 缺 visible 时补可见，不重放训练
  review.py        独立复核入口（CLI）
  reference.py     单进程参考实现与逐项核对
  pipeline.py      三种工作拓扑：split / shuffle / crash
  benchmark.py     预热 + 三遍计时、PSS 内存、证据体积、恢复耗时
tests/             14 条任务书逐条验收
```

## 三种工作拓扑（产出必须逐条一致）

- `split`：两个工作进程分片顺序到达，模拟合法迁移；
- `shuffle`：分片乱序、跨进程同号重送、进程分两段重启续跑；
- `crash`：标样 S003 在第 2 轮停在 `ingested`（训练已消费、复核尚不可见），
  续跑进程幂等重放后由 `recovery` 补 `visible`。

## 运行

```bash
python -m vibretrain.demo        # 端到端验收（秒级）
python -m vibretrain.benchmark   # 性能/内存/证据/恢复基准
python -m pytest tests/ -q       # 14 条验收测试

# 独立复核（只读证据目录）
python make_demo_store.py
python -m vibretrain.review /tmp/vibre_demo_crash 1 S003
```

## 验收结果（本机实测）

| 项目 | 要求 | 实测 |
| --- | --- | --- |
| 参考损失/权重/账/重放偏差 | abs ≤ 1e-9 | **0.000e+00**（逐位相同） |
| 中间档训练+凭条复查 | ≤ 18 s | **≈7.34 s** |
| 工作进程峰值常驻内存合计 | ≤ 1 GiB | PSS **≈340 MiB**（RSS 上界 ≈419 MiB） |
| 下一轮输入可验证变化 | ≥2 个标样 | 43 个 |
| 故障后可继续办理耗时 | 报告 | ≈2.1 ms |
| 证据总字节 | 报告 | ≈2.87 MB |

### 归账口径对照（均在测试中固化）

- **跨进程同号**（S010）：每轮仅一个 uid、一份登记、一张收据；
- **零有效帧**（S007/S153）：登记但 `zero_valid_frames` 拒绝，永无收据；
- **输入损坏**（S099）：SHA-256 封条不符，`checksum_mismatch` 拒绝，无收据；
- **断电窗口**（S003/r1）：训练已消费有收据、复核当时不可见；恢复只补
  `visible`，扰动标识与重放封条前后不变；
- **仅登记未选批**：约 141 个身份无收据；
- **更正标样**（S042）：r0 用 v1，r1 起用 v2；历史 r0 复核仍返回 v1 当时事实。

## 内存口径说明

工作进程顺序拉起、逐个退出，重启/续跑实例不与原进程同时存活。预算按
**每轮同时存活的两个进程**取峰值：PSS 为判定口径（共享页按分摊数计入），
RSS 同时给出作保守上界。工作进程不导入 torch，波形经 `mmap` 分片读取。
