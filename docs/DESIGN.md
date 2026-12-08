# 高炉热风炉换炉推荐特征升版兼容与风温兜底引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（炼铁高炉热风炉换炉推荐线上特征工程）
- 工程定位：纯 Python 3.11 标准库后端特征引擎，将多代蓄热室传感器流转化为严格无未来穿越、具备三级热电偶断流兜底、批不变性打包及版本可追溯的换炉特征帧。
- 目标场景：炼铁炉长与热风炉自控推荐系统在蓄热契约升级、部分热电偶断流或信号冻僵时，持续获得准确、稳定、可审计的候选炉座换炉特征向量。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `stove_stream_guard` | 时区统一、严格因果截断与未来标签剥离 | `CLI featurize` / `POST /api/v1/features/build` | `src/blast_stove_feats/stove_stream_guard/service.py` | `tests/test_stove_stream_guard.py` |
| `checker_schema_bridge` | v1/v2/v3 蓄热契约迁移、特征 DAG 环检与配置缓存 | `POST /api/v1/schema/migrate` | `src/blast_stove_feats/checker_schema_bridge/service.py` | `tests/test_checker_schema_bridge.py` |
| `blast_welford_stat` | 单趟 Welford 方差归约与抗偏移零方差标准化 | `POST /api/v1/features/build` | `src/blast_stove_feats/blast_welford_stat/service.py` | `tests/test_blast_welford_stat.py` |
| `thermo_outage_fallback` | 三级热电偶断流兜底、温度校准与自由能异常拒判 | `CLI degraded` / `POST /api/v1/features/build` | `src/blast_stove_feats/thermo_outage_fallback/service.py` | `tests/test_thermo_outage_fallback.py` |
| `swap_batch_packer` | 混长短补齐批处理与单条推理等价性保证 | `POST /api/v1/features/batch-check` | `src/blast_stove_feats/swap_batch_packer/service.py` | `tests/test_swap_batch_packer.py` |
| `stove_contract_vault` | WAL 乐观锁契约升版/回滚及三模块缓存失效广播 | `CLI contract` / `POST /api/v1/contract/upgrade` | `src/blast_stove_feats/stove_contract_vault/service.py` | `tests/test_stove_contract_vault.py` |
| `hotblast_feat_audit` | SHA-256 哈希链特征溯源台账与原子文件导出 | `GET /api/v1/audit/chain` / `POST /api/v1/audit/export` | `src/blast_stove_feats/hotblast_feat_audit/service.py` | `tests/test_hotblast_feat_audit.py` |
| `stove_leak_probe` | 离线穿越扫描、PSI 漂移计算与空片安全评测 | `CLI probe` / `POST /api/v1/probe/evaluate` | `src/blast_stove_feats/stove_leak_probe/service.py` | `tests/test_stove_leak_probe.py` |
| `swap_candidate_batch` | 同决策点多炉候选钉版计算、在途契约偏斜复审/挂起重算与幂等入账 | `CLI candidates` / `POST /api/v1/features/candidate-batch` | `src/blast_stove_feats/swap_candidate_batch/service.py` | `tests/test_swap_candidate_batch.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 换炉决策后风温压降记录提前进入窗口 | 未来标签或换炉后工况穿越进历史特征 | 严格 `tick_ts < decision_ts` 截断并剥离未来字段清单 | `src/blast_stove_feats/stove_stream_guard/service.py` | `tests/test_stove_stream_guard.py::TestStoveStreamGuard::test_future_records_never_mutate_historical_features` |
| 派生蓄热特征公式存在循环依赖 | 递归求值栈溢出或拓扑排序死循环 | 三色 DFS 环检测先于求值执行，抛出带完整环路径的错误 | `src/blast_stove_feats/checker_schema_bridge/service.py` | `tests/test_checker_schema_bridge.py::TestCheckerSchemaBridge::test_derived_dag_cycle_detected_with_path` |
| 遥测含 `1e5` 高基准偏置或全常数零方差通道 | 二阶矩相消产生负方差或零方差除零产生 `NaN` | 单趟 Welford 在线更新，且 `eps` 置于 `sqrt(var + eps)` 内部 | `src/blast_stove_feats/blast_welford_stat/service.py` | `tests/test_blast_welford_stat.py::TestBlastWelfordStat::test_large_offset_and_zero_variance_constant_rows` |
| 热电偶断流与极端超温分布外样本同时出现 | 未校准模型对异常热工况输出虚高推荐置信度 | 三级降级兜底后叠加温度缩放与 Helmholtz 自由能拒判 | `src/blast_stove_feats/thermo_outage_fallback/service.py` | `tests/test_thermo_outage_fallback.py::TestThermoOutageFallback::test_three_tier_fallback_and_ood_free_energy_rejection` |
| 混长短序列按 `batch=8` 补齐打包计算 | 填充位毒化噪声污染有效位置归约结果 | 逐样本独立掩码聚合，严格忽略 `valid_mask == 0` 槽位 | `src/blast_stove_feats/swap_batch_packer/service.py` | `tests/test_swap_batch_packer.py::TestSwapBatchPacker::test_batch1_equals_padded_batch8` |
| 并发契约升版或数据库目标父路径被文件阻塞 | 陈旧版本覆盖新契约，或无法建库直接崩溃 | `BEGIN IMMEDIATE` 校验 `expected_version`，不可写时退化兜底库 | `src/blast_stove_feats/stove_wal_db.py` | `tests/test_stove_contract_vault.py::TestStoveContractVault::test_optimistic_lock_and_unwritable_path_fallback` |
| 契约升版/回滚后下游继续复用旧缓存 | 分箱边界与特征版本错位 | 变更 `config_hash` 后同步失效桥接、兜底与审计三处缓存 | `src/blast_stove_feats/stove_contract_vault/service.py` | `tests/test_stove_contract_vault.py::TestStoveContractVault::test_upgrade_rollback_invalidates_three_caches` |
| 离线评测遇到空分片或全负样本分桶 | `PR-AUC` / `NDCG` 分母为零触发崩溃 | 显式区分 `EMPTY_SLICE` 与 `ALL_NEGATIVE_BUCKET` 并返回有限分值 | `src/blast_stove_feats/stove_leak_probe/service.py` | `tests/test_stove_leak_probe.py::TestStoveLeakProbe::test_empty_slice_and_all_negative_bucket_safe` |
| 多炉候选批次构建途中契约升版/回滚 | 等全部重算错过换炉窗口，或按旧结论推荐已失格炉座 | 钉住同版契约计算；在途变更时已算炉座按新门限复审（失格即剔除、仍合格标 PARTIAL），未算炉座置 `PENDING_RECOMPUTE`，随处置依据交付 | `src/blast_stove_feats/swap_candidate_batch/service.py` | `tests/test_swap_candidate_batch.py::TestSwapCandidateBatch::test_full_batch_detects_skew_and_reports_disposition_basis` |
| 批次写入中断后重试 | 同一炉座被重复入账污染推荐候选 | 单事务 `BEGIN IMMEDIATE` + `(batch_id, stove_id)` 唯一约束与 `INSERT OR IGNORE`，重试只补记缺失炉座 | `src/blast_stove_feats/stove_wal_db.py` | `tests/test_swap_candidate_batch.py::TestSwapCandidateBatch::test_idempotent_delivery_never_double_books_stoves` |

## 4. 核心一致性与工程不变式
- **因果与不可变性**：对于任意决策时刻 $t_d$，增量追加或篡改 $t \ge t_d$ 的传感记录不会改变 $[t_d - W, t_d)$ 特征帧的任何比特与哈希摘要。
- **批不变性**：单样本 `batch=1` 打包输出与含任意填充噪声的 `batch=8` 输出逐元素误差严格小于 $10^{-9}$。
- **契约与缓存一致性**：`config_hash` 由规范化 JSON 的 SHA-256 唯一决定；任何 `upgrade` / `rollback` 均在同一个事务提交后广播失效下游缓存。
- **台账可验证性**：审计记录满足 `prev_hash[k] == entry_hash[k-1]`，并通过临时文件 `fsync + os.replace` 保证导出文件完整。
- **同批同版可比性**：一个候选批次内所有炉座在同一钉住 `config_hash` 下计算；交付信封回传钉住版与交付时生效版，下游仅比较 `comparable_stove_ids`。
- **在途安全闸**：契约在途变更后，新规下失格炉座的旧结论一律不得进入可比集合；不阻塞本次换炉，未就绪炉座以 `PENDING_RECOMPUTE` 显式挂起。
- **入账幂等性**：`(batch_id, stove_id)` 唯一约束保证任意重试/中断恢复下每炉最多入账一次，溯源台账不产生重复条目。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库实现，零第三方依赖，原生支持 `linux/arm64` 与 `linux/amd64` 容器环境。
- 聚焦单座高炉群体热风炉的准在线特征组装、契约升版与离线探测，不包含分布式跨节点一致性协议或底层 PLC 现场总线驱动。
