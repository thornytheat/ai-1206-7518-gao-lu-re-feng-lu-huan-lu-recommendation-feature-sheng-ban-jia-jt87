# 高炉热风炉换炉特征工程规格契约 (`SPEC`)

## 1. 数据结构与特征向量契约

### 1.1 多代蓄热契约迁移 (`v1` -> `v2` -> `v3`)
| 版本 | 原始字段 | 单位与物理范围 | 向 `v3` 标准化映射规则 |
|---|---|---|---|
| `v1` | `vault_temp_f`, `checker_mid_c`, `flue_temp_c`, `wind_press_bar` | 华氏度 `°F` / `°C` / `bar` | `dome_temp_c = (vault_temp_f - 32) * 5/9`; `checker_upper_c = checker_mid_c + 0.35 * (dome_temp_c - checker_mid_c)`; `checker_lower_c = flue_temp_c`; `blast_pressure_kpa = wind_press_bar * 100.0` |
| `v2` | `dome_temp_c`, `checker_mid_c`, `checker_lower_c`, `blast_pressure_kpa` | `°C` / `kPa` | `checker_upper_c = checker_mid_c + 0.30 * (dome_temp_c - checker_mid_c)` |
| `v3` | `dome_temp_c`, `checker_upper_c`, `checker_lower_c`, `blast_pressure_kpa`, `blast_flow_km3h`, `gas_calorific_kj` | `°C` / `kPa` / `km3/h` / `kJ/Nm3` | 直接校验并计算派生特征 DAG |

### 1.2 因果截断契约
- 所有输入时刻统一解析为 UTC 纪元秒（支持 `Z`、`+08:00` 等显式偏移）。
- 严格因果不等式：$t_{\text{tick}} < t_{\text{decision}}$；等于或晚于 $t_{\text{decision}}$ 的记录直接丢弃并计入 `dropped_future_count`。
- 禁止字段清单（例如 `post_swap_drop_rate`、`future_blast_temp_c`、`next_cycle_drop_c`、`post_swap_pressure_kpa`、`realized_swap_outcome`、`future_label_temp`）无论时间戳如何均强制剥离。

## 2. 数学公式与数值容限

### 2.1 单趟 Welford 方差与标准化
设样本序列为 $x_1, \dots, x_n$：
$$\delta_1 = x_i - \mu_{i-1}, \quad \mu_i = \mu_{i-1} + \frac{\delta_1}{i}, \quad \delta_2 = x_i - \mu_i, \quad M_{2,i} = M_{2,i-1} + \delta_1 \delta_2$$
$$\sigma^2 = \max\left(0, \frac{M_{2,n}}{n}\right), \quad z = \frac{x - \mu_n}{\sqrt{\sigma^2 + \varepsilon}}, \quad \varepsilon = 10^{-8}$$
- 相对 50 位 `Decimal` 高精度参考实现的最大绝对误差：$\text{atol} < 10^{-8}$（包含 `1e5` 量级常偏置）。
- 常数零方差通道（$\sigma^2 = 0$）：输出严格有限值 $z = 0.0$。

### 2.2 三级热电偶断流兜底优先级
1. `LIVE_SENSOR`（权重 `1.0`）：传感值有限且处于物理安全域（温度 $[-50, 2200]\,^\circ\text{C}$，风压 $[0, 1200]\,\text{kPa}$）。
2. `ADJACENT_PROXY`（权重 `0.78`）：读取邻近风口/拱顶伴生热偶（`adjacent_dome_c`、`tuyere_bus_temp_c`）或耦合通道，通过契约耦合系数 $\alpha \cdot x_{\text{proxy}} + \beta$ 推算。
3. `STOVE_BASELINE`（权重 `0.52`）：回退至 `(furnace_id, stove_id, phase)` 炉座历史基线（未命中炉座则退回同炉型阶段基线）。

### 2.3 温度缩放校准与 Helmholtz 自由能 OOD 拒判
- 平移 LogSumExp：$\text{LSE}(z) = m + \ln \sum_k \exp(z_k - m)$，其中 $m = \max_k z_k$。
- 校准概率：$p_{\text{cal}} = \text{softmax}(z / T_{\text{cal}})$。
- 自由能判据：$F(z) = -T_{\text{ood}} \cdot \text{LSE}(z / T_{\text{ood}})$。当 $F(z) > \tau_{\text{ood}}$ 或加权 Z-范数超限时，置 `ood_rejected = true` 并附原因码 `OOD_FREE_ENERGY_REJECTED`。

### 2.4 批不变性与配置哈希
- 打包张量形状：`(batch_size, max_len, feature_dim)`，配合二值 `valid_mask`。所有掩码归约仅累加 `valid_mask == 1` 的元素；`batch=1` 与混合补齐 `batch=8` 输出差异 $< 10^{-9}$。
- `config_hash`：由 `{schema_version, binning_edges, ood_energy_threshold, calibration_temperature, proxy_coupling, derived_dag}` 规范化序列化后计算 SHA-256 十六进制串。

## 3. 退化与异常原因码

| 原因码 | 触发条件 | 处治行为 |
|---|---|---|
| `FUTURE_LEAK_STRIPPED` | 输入含未来时刻记录或禁用未来标签字段 | 丢弃越界记录并剥离标签字段 |
| `THERMO_OUTAGE_PROXY_USED` | 主热电偶断流但邻近伴生测点可用 | 启用二级相邻测点插值补偿 |
| `THERMO_OUTAGE_BASELINE_USED` | 主热电偶与伴生测点均不可用 | 启用三级炉座历史基线兜底 |
| `OOD_FREE_ENERGY_REJECTED` | Helmholtz 自由能或 Z-范数超出契约阈值 | 标记拒判并下调推荐置信度 |
| `DAG_CYCLE_DETECTED` | 派生特征配置存在循环依赖 | 拒绝求值并返回完整环路路径 |
| `STALE_CONTRACT_VERSION` | WAL 提交携带过期 `expected_version` | 事务回滚并拒绝覆盖生效契约 |
| `UNWRITABLE_DB_PATH` | 主 SQLite 路径所在父路径不可写或被文件占用 | 自动切换临时隔离数据库并置退化标记 |
| `EMPTY_SLICE` / `ALL_NEGATIVE_BUCKET` | 离线评测分片样本为空或全为负例 | 跳过除法并输出确定性零值与状态码 |
| `BATCH_CONTRACT_SKEW_DETECTED` | 多炉候选批次在途期间生效契约发生升版/回滚 | 记录偏斜事件，已算炉座按新门限复审，未算炉座置 `PENDING_RECOMPUTE`，不等待全量重算 |
| `CANDIDATE_IN_FLIGHT_DISQUALIFIED` | 已按旧契约算出的炉座在新规则下复审失败（自由能/Z-范数超新门限） | 置 `EXCLUDED_IN_FLIGHT_RULE`，禁止按旧结论进入可比集合 |
| `CANDIDATE_RESCREENED_PARTIAL` | 在途契约变更后炉座仍通过新门限 | 置 `COMPARABLE_PARTIAL`，标注未全量重算的处置依据后交付 |
| `CANDIDATE_PENDING_RECOMPUTE` | 契约变更时炉座尚无可比特征帧（空窗口/未计算） | 置 `PENDING_RECOMPUTE`，要求在新契约下重算，不阻塞本批交付 |
| `CANDIDATE_BATCH_IDEMPOTENT_REPLAY` | 同 `batch_id` 批次重试写入 | 复用既有批次头，炉座行幂等跳过，不重复入账 |
| `CANDIDATE_BATCH_STOVE_DEDUPED` | 重试携带已入账炉座 | 命中 `(batch_id, stove_id)` 唯一约束，计入 `already_booked_stove_ids` |

## 4. 多炉候选批次交付契约

### 4.1 同决策点同版契约
- 一次 `candidate-batch` 请求承载同一 `decision_ts` 下的多座炉遥测切片；进入编排时**一次性钉住（pin）生效契约**，批次内所有炉座的特征向量、分箱、DAG 与 OOD 门限均来自同一 `config_hash` 与 `contract_version`。
- 交付信封 `CandidateBatchReport` 同时返回 `pinned_config_hash`、`active_config_hash_at_delivery` 与每炉的 `computed_under_config_hash`，下游推荐服务可直接核验可比性。

### 4.2 在途契约偏斜处置（不等全量重算，且不容忍失效旧结论）
| 炉座状态 | 处置 disposition | 依据 |
|---|---|---|
| 契约变更前已算出且新门限下仍合格 | `COMPARABLE_PARTIAL` | 仅复审（rescreen）自由能与 Z-范数，不重算，附 `CANDIDATE_RESCREENED_PARTIAL` |
| 契约变更前已算出但新规则下失去资格 | `EXCLUDED_IN_FLIGHT_RULE` | 复审失败即剔除，附 `CANDIDATE_IN_FLIGHT_DISQUALIFIED`，**不得按旧结论推荐** |
| 变更时无有效特征帧（空窗口/尚未计算） | `PENDING_RECOMPUTE` | 不阻塞本次换炉交付，要求在新契约下重算 |
| 正常合格 / OOD 拒判 / 置信度不足 / 空窗口 | `COMPARABLE` / `EXCLUDED_OOD` / `EXCLUDED_LOW_CONFIDENCE` / `EXCLUDED_EMPTY_WINDOW` | 由 `EligibilityPolicy` 在钉住契约下确定性裁决 |
- 推荐服务只允许比较 `comparable_stove_ids`（`COMPARABLE` 与 `COMPARABLE_PARTIAL`）；`excluded_stove_ids` 与 `pending_stove_ids` 随处置依据一并交付。

### 4.3 幂等入账
- `batch_id` 缺省由 `{furnace_id, decision_ts, sorted(stove_ids)}` 的 SHA-256 摘要确定性派生，重试同一决策点自动收敛到同一批次。
- 持久化在单事务 `BEGIN IMMEDIATE` 内完成，`swap_candidate_bookings` 对 `(batch_id, stove_id)` 建唯一约束并以 `INSERT OR IGNORE` 写入；写入中断后重试只补记缺失炉座，已入账炉座绝不重复记入。
