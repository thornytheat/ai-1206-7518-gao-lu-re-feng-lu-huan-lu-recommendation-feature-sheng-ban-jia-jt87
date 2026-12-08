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
