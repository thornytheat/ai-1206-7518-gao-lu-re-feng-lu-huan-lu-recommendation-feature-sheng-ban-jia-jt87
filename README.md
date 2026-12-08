> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高炉热风炉换炉推荐特征升版兼容与风温兜底引擎 (`blast_stove_feats`)

面向炼铁高炉热风炉换炉推荐场景的纯 Python 3.11 标准库特征计算与契约治理后端。系统接收各座热风炉的拱顶温度、蓄热室格子砖温差、热风压力、风量与煤气热值流式遥测，在严格时间因果截断的前提下完成跨版本蓄热契约迁移、热电偶三级断流兜底与自由能异常拒判、单趟稳健归一化、批不变性特征帧打包、SQLite WAL 乐观锁换版及哈希链溯源导出。

## 子包结构

```text
src/blast_stove_feats/
├── stove_wal_db.py             # SQLite WAL 持久化、乐观锁事务与不可写路径退化兜底
├── pipeline.py                 # 八阶段特征编排管线与退化/正常演示入口
├── cli.py                      # 命令行入口（demo / degraded / featurize / contract / probe）
├── server.py                   # 标准库 ThreadingHTTPServer HTTP JSON API
├── stove_stream_guard/         # 严格因果截断窗口、混杂时区归约与未来标签剥离
├── checker_schema_bridge/      # v1/v2/v3 蓄热格子砖契约升版桥接、DAG 环检与配置哈希缓存
├── blast_welford_stat/         # 单趟 Welford 在线方差/Z-Score（抗 1e5 偏移与零方差除零）
├── thermo_outage_fallback/     # 热电偶三级断流兜底、温度缩放校准与自由能异常拒判
├── swap_batch_packer/          # 混长短补齐序列的批不变性特征帧打包与掩码隔离归约
├── stove_contract_vault/       # SQLite WAL 乐观锁升版/回滚与下游多模块缓存失效广播
├── hotblast_feat_audit/        # SHA-256 哈希链溯源台账、防篡改核验与原子替换导出
├── swap_candidate_batch/       # 同决策点多炉候选钉版批次、在途契约偏斜处置与幂等入账
└── stove_leak_probe/           # 离线穿越探测、PSI 分布漂移与空片/全负桶安全评测
```

## 快速运行（Python 3.11 零第三方依赖）

```bash
# 1. 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 运行 CLI 正常演示与脏数据退化演示
PYTHONPATH=src python3 -m blast_stove_feats.cli demo
PYTHONPATH=src python3 -m blast_stove_feats.cli degraded
PYTHONPATH=src python3 -m blast_stove_feats.cli featurize --input sample_data/stove_stream_mixed.json
PYTHONPATH=src python3 -m blast_stove_feats.cli candidates --input sample_data/stove_candidate_batch.json
PYTHONPATH=src python3 -m blast_stove_feats.cli contract --action inspect
PYTHONPATH=src python3 -m blast_stove_feats.cli probe --input sample_data/swap_eval_slices.json

# 3. 启动 HTTP 服务（默认 8000，Docker Compose 映射到 20018）
PYTHONPATH=src python3 -m blast_stove_feats.server --host 0.0.0.0 --port 8000
```

### 多炉候选批次（同一决策点一次交付可比炉座）

```bash
# 同批炉座在同一钉住契约版本下计算；重试同 batch_id 幂等，不重复入账
curl -s -X POST http://127.0.0.1:8000/api/v1/features/candidate-batch \
  -H 'Content-Type: application/json' \
  -d @sample_data/stove_candidate_batch.json
# 取回已交付批次（含每炉 disposition 与处置依据）
curl -s 'http://127.0.0.1:8000/api/v1/features/candidate-batch?batch_id=BF2-swap-2026-12-06T0830Z'
```

- `comparable_stove_ids`：推荐服务可直接比较的炉座（`COMPARABLE` / `COMPARABLE_PARTIAL`）。
- 构建途中契约升版/回滚：已算炉座按新门限复审，失格炉座进 `excluded_stove_ids`（`EXCLUDED_IN_FLIGHT_RULE`），未算炉座进 `pending_stove_ids`（`PENDING_RECOMPUTE`），不等全量重算也不推荐失效旧结论。
- 写入中断后重试：命中 `(batch_id, stove_id)` 唯一约束，已入账炉座进入 `already_booked_stove_ids`，缺失炉座才补记。

## Docker Compose 部署

```bash
docker compose up -d --build
curl -s http://127.0.0.1:20018/healthz
curl -s http://127.0.0.1:20018/routes
docker compose down --remove-orphans
```
