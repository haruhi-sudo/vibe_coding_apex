# APEX Agent 数据合成 Pipeline 设计文档

## 1. 设计目标

为长程 (long-horizon) agent 训练自动合成 `(task, gold_answer, rubric, trajectory)` 数据。核心特点:

1. **数据驱动出题** — 先用 LLM 模拟一名职业人若干天的工作产出 (邮件、文档、表格、日历事件、文件),把空 world 扩成一个富含真实物料的数字工作空间;再从这个已经"长出数据"的 world 中挖掘可被验证的长程任务。任务的答案天然落地在工作空间里、可机械重放。
2. **5 个应用统一模拟** — `file_system / email / calendar / docs / sheets`,每个应用独立 schema、独立 CRUD 工具、独立确定性模拟器。world 是 5 个应用 state 的纯 JSON 组合。
3. **LLM judge over binary rubric** — 评估由 LLM judge 完成。任务自带 3-6 条二元 criteria (形如 `{"criteria": "...", "verifier_id": "ver_<uuid>"}`),judge 按 evidence-first 模板对答案逐条判 PASS / FAIL。
4. **工具调用确定性** — 工具仍由内部 dispatcher 严格执行,纯函数式状态更新;答案是否落地仍可被机械校验 (chain replay + grounding)。
5. **自闭合可移植** — 整个目录可独立部署运行,不依赖任何外部代码;LLM 调用、env 加载、产出目录全部自包含。

## 2. 目录结构

```
.
├── .env                       # 公共环境变量 (低优先级)
├── .local.env                 # 本地覆盖 (高优先级,git ignore)
├── __init__.py
├── apps/                      # 5 个应用模拟器
│   ├── base.py                # AppSimulator 协议 + make_schema/ok/err/require
│   ├── file_system.py         # fs_list_dir / fs_read_file / fs_write_file / fs_move_file / fs_delete_file / fs_search_files
│   ├── email.py               # email_list / email_read / email_search / email_send / email_reply
│   ├── calendar.py            # cal_list_events / cal_get_event / cal_create_event / cal_update_event / cal_delete_event
│   ├── docs.py                # docs_list / docs_read / docs_create / docs_update_section / docs_append_section
│   ├── sheets.py              # sheets_list / sheets_create / sheets_read_range / sheets_write_range / sheets_append_row / sheets_compute_formula
│   └── registry.py            # initial_world() / all_tool_schemas() / lookup()
├── functions/
│   ├── call_llms.py           # ModelConfig + call_llm / call_llm_messages (自包含)
│   ├── env_loader.py          # 两级 .env 覆盖加载
│   ├── deterministic_dispatcher.py  # dispatch / replay / parse_tool_calls / parse_final_answer
│   ├── utils.py               # extract_json / world_diff / world_summary
│   ├── world_bootstrap.py     # persona → persona_context + seed world
│   ├── workday_simulator.py   # 一天工作的 mutations
│   ├── task_miner.py          # mine_task + repair_task
│   ├── chain_validator.py     # replay + grounding 校验
│   └── llm_judge.py           # judge_batch / judge_per_criterion
├── graph/
│   ├── gen_world_pipeline.py  # 单 persona 串联 bootstrap → workday × K → mine × M → validate
│   └── solve_task.py          # 两节点 LangGraph: reason_and_act ↔ mock_tools
├── configs/
│   ├── apex_data_gen.yaml
│   ├── apex_solve.yaml
│   └── apex_judge.yaml
├── outputs/                   # 全部产出落地于此
│   ├── data/<persona>/        # tasks.jsonl + rejected_tasks.jsonl + world_day_<n>.json + workday_<n>.json + bootstrap.json + summary.json
│   ├── solves/<persona>/<task>/   # solution.json + final_world.json + messages.json
│   ├── judged/<persona>/<task>/   # rubric_result.json
│   └── train/apex_sft.jsonl
├── docs/
│   └── design.md              # 本文档
├── run_gen_data.py
├── run_solve.py
├── run_judge.py
└── run_filter_train.py
```

## 3. 全景数据流

```
persona_5K.jsonl
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│ run_gen_data.py  (graph/gen_world_pipeline.py)              │
│                                                             │
│   bootstrap_world          # Day 0: 凭空生成工作空间          │
│        │                                                    │
│        ▼                                                    │
│   ┌───────────────────────────── K rounds ────────────────┐ │
│   │ workday_simulator       # 模拟一天工作,产出 mutations  │ │
│   │      │                                                │ │
│   │      ▼                                                │ │
│   │ task_miner × M          # 从扩库后的 world 挖 M 条任务  │ │
│   │      │                                                │ │
│   │      ▼                                                │ │
│   │ chain_validator         # 重放 + grounding 校验        │ │
│   │      │                                                │ │
│   │      ├── pass  → tasks.jsonl                          │ │
│   │      └── fail  → repair_task → 再校验 → tasks/reject   │ │
│   └───────────────────────────────────────────────────────┘ │
└────────────────────────┬────────────────────────────────────┘
                         │  outputs/data/<persona>/tasks.jsonl
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ run_solve.py  (graph/solve_task.py)                         │
│   reason_and_act ↔ mock_tools  (≤ max_steps, 默认 120)       │
└────────────────────────┬────────────────────────────────────┘
                         │  outputs/solves/<persona>/<task>/{solution,final_world,messages}.json
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ run_judge.py  (functions/llm_judge.py)                      │
│   judge_batch | judge_per_criterion (binary rubric)         │
└────────────────────────┬────────────────────────────────────┘
                         │  outputs/judged/<persona>/<task>/rubric_result.json
                         ▼
┌─────────────────────────────────────────────────────────────┐
│ run_filter_train.py                                         │
│   reward >= min_reward → outputs/train/apex_sft.jsonl       │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. 数据合成流程详解

数据合成是本项目的核心,分为 **Bootstrap → Workday Simulation → Task Mining → Chain Validation → Persist** 五段。
单条 persona 的完整生成周期由 [graph/gen_world_pipeline.py:generate_for_persona()](../graph/gen_world_pipeline.py) 串联,产出全部落在 `outputs/data/<persona_id>/` 下。

### 4.1 World 抽象与五个应用

合成全程操作同一个对象 — `world: dict[str, dict]`,5 个 key 对应 5 个应用:

| 应用 | state 关键结构 | 写入工具 (示例) |
|---|---|---|
| `file_system` | `{"files": {"/path": {content, size, created_at, modified_at, mime}}}` | `fs_write_file / fs_move_file / fs_delete_file` |
| `email` | `{"messages": [...], "next_id": int, "next_thread_id": int}` | `email_send / email_reply` |
| `calendar` | `{"events": [...], "next_id": int}` | `cal_create_event / cal_update_event / cal_delete_event` |
| `docs` | `{"documents": {"<doc_id>": {title, sections[]}}, "next_id": int}` | `docs_create / docs_update_section / docs_append_section` |
| `sheets` | `{"sheets": {"<sheet_id>": {title, cells: {"A1": "..."}}}, "next_id": int}` | `sheets_create / sheets_write_range / sheets_append_row` |

任意工具调用都先走 [functions/deterministic_dispatcher.py:dispatch()](../functions/deterministic_dispatcher.py):
- 通过 `apps/registry.py.lookup(tool_name)` 找到所属 app
- 深拷贝该 app 的 state,在副本上执行 `execute(tool_name, args, app_state)`
- 工具内任意失败 (参数缺失 / id 不存在 / 公式解析错) 一律返回 `{ok: False, error: ...}`,不抛异常
- 成功则把新 state 写回 world,返回 `(result_dict, new_world)`

这个不变量是后续所有阶段 (workday 扩库 / chain 重放 / agent 求解) 可以安全反复操作 world 的基础。

### 4.2 阶段 1: Bootstrap (Day 0)

**目标**: 给一段 persona 描述 (例如 `"a senior data engineer at a fintech start-up"`),凭空生成她的 Day 0 工作空间。

**实现**: [functions/world_bootstrap.py:bootstrap_world()](../functions/world_bootstrap.py)

LLM 一次出 JSON,两段输出:

```json
{
  "persona_context": {
    "role": "Senior Data Engineer",
    "industry": "Fintech",
    "company": "NorthBay Capital",
    "current_project": "Real-time fraud detection ETL revamp",
    "phase": "design review",
    "key_stakeholders": [
      {"name": "Alice Chen", "role": "Engineering Manager", "email": "alice.chen@northbaycapital.com"},
      ...
    ],
    "today_date": "2025-09-15"
  },
  "seed_mutations": [
    {"tool_name": "fs_write_file", "args": {"path": "/projects/fraud-etl/design-doc.md", "content": "..."}},
    {"tool_name": "email_send",    "args": {"to": "alice.chen@northbaycapital.com", ...}},
    ...
  ]
}
```

**约束 (Prompt 硬规则)**:
- 8-16 条 seed mutations,跨 ≥ 4 个应用
- 不允许 delete 操作 (Day 0 不应有"刚删过"的痕迹)
- 文件路径以 `/projects/<project-slug>/` 开头,slug 与 `company` 一致
- 邮件/文档/事件之间应能 cross-reference (邮件正文提到具体 file path,会议描述提到 doc title)
- `today_date` 设定为生成时点,后续 workday 在此基础上向后推进

**dispatcher 顺序执行 seed mutations** → 得到 Day 0 world。

**产出**:
- `outputs/data/<persona>/bootstrap.json` — 原始 persona + `persona_context` + 每条 seed 的执行结果 (含失败原因留痕)
- `outputs/data/<persona>/world_day_0.json` — 初始 world 快照

### 4.3 阶段 2: Workday Simulation (Day 1..K)

**目标**: 在 Day 0 之上模拟连续 K 天工作,让 world 自然生长出大量物料 (新邮件、追加的文档章节、表格行、会议、文件版本…),为后续挖题提供素材库。

**实现**: [functions/workday_simulator.py:simulate_workday()](../functions/workday_simulator.py)

每天 LLM 看到三块输入:
- `persona_context` (始终不变)
- `world_summary(world)` — 当前世界的压缩视图 (每个 app 的 top-N 物料 id + 简短摘要)
- 上一日的 `narrative` summary (给 LLM 提供"昨天发生过什么"的连贯性线索)

LLM 输出 JSON:

```json
{
  "day_label": "Day 3 — Sprint planning + vendor evaluation",
  "narrative": "Reviewed last week's fraud-rule false positive analysis with Alice ... drafted RFP for vendor X ...",
  "mutations": [
    {"tool_name": "email_read", "args": {...}, "rationale": "morning check-in"},
    {"tool_name": "docs_append_section", "args": {...}, "rationale": "add today's RFP draft"},
    ...
  ]
}
```

**约束**:
- 6-14 条 mutations,跨 ≥ 3 个应用
- 优先复用 snapshot 中已存在的 id/path/email_id (避免每天都新建孤立物料)
- 不要随意引入 `key_stakeholders` 之外的新人物
- 每条 mutation 都带一句 `rationale`,用于事后追溯

dispatcher 顺序执行 → 得到新 world → 计算 `world_diff(before, after)` (按 app 分桶的 added/removed/modified id 列表)。

**产出 (每一天)**:
- `outputs/data/<persona>/workday_<n>.json` — narrative + 全部 executed mutations + 当日 diff
- `outputs/data/<persona>/world_day_<n>.json` — 当日 world 快照
- `narrative` 作为下一日的 `previous_summary` 注入

K 天结束后,world 体量通常达到几十封邮件 / 十几份文档 / 几张表格 / 一打日历事件,具备挖深题的密度。

### 4.4 阶段 3: Task Mining (M tasks / day)

**目标**: 从当前 world 中挖出 M 条长程任务,每条任务的答案都可以仅靠 world 内数据用工具链推导出来。

**实现**: [functions/task_miner.py:mine_task()](../functions/task_miner.py)

LLM 看到:
- `persona_context`
- `world_summary(world)` — 全量压缩视图
- `recent_details` — 今天 diff 区物料的**完整内容** (邮件 body、文件内容前 400 字、文档 sections、表格 cells preview),用于让 LLM 把任务"挂"在具体的可校验事实上
- `tool_catalog` — 全部工具签名

LLM 输出 JSON:

```json
{
  "agent_task": "Tell me how much we exceeded Q3 marketing budget and who flagged it.",
  "expected_tool_chain": [
    {"step": 1, "tool_name": "fs_search_files",
     "args": {"query": "Q3 marketing budget"},
     "expected_output_keys": ["matches"],
     "purpose": "locate the budget sheet"},
    {"step": 2, "tool_name": "sheets_read_range", "args": {...},
     "expected_output_keys": ["values"], "purpose": "read planned vs actual"},
    {"step": 3, "tool_name": "sheets_compute_formula",
     "args": {"formula": "=SUB(C5,B5)"},
     "expected_output_keys": ["value"], "purpose": "compute overspend"},
    {"step": 4, "tool_name": "email_search",
     "args": {"query": "Q3 budget overrun"},
     "expected_output_keys": ["messages"], "purpose": "find who raised it"},
    ...
  ],
  "gold_final_answer": "Q3 marketing overspent by $12,340; flagged by Alice Chen on 2025-09-10.",
  "rubric": [
    {"criteria": "The final answer states the exact overspend amount $12,340."},
    {"criteria": "The final answer names Alice Chen as the person who flagged the overrun."},
    {"criteria": "The final answer mentions the date 2025-09-10 as the date the issue was raised."}
  ]
}
```

**Prompt 硬约束 (写在 [task_miner.py:SYSTEM_PROMPT](../functions/task_miner.py) 中)**:

1. **agent_task 必须 referential** — 用代词化引用 ("the budget sheet I sent to Marketing last week", "yesterday's status email"),**禁出现任何字面 id / file path / email subject / cell range**。Agent 必须自己通过工具发现这些标识符。
2. **gold_final_answer 必须含至少 1 个精确事实** (数字 / 日期 / 姓名 / id / enum)。纯定性总结 ("项目进展顺利") 被禁止。
3. **rubric 3-6 条,每条 binary** — 必须命名具体值,如 `"The final answer states the exact overspend amount $12,340."`;禁止主观措辞 ("agent reports comprehensively") 或过程性描述 ("agent uses the right tools")。
4. **expected_tool_chain 必须可在当前 world 上 replay**,使用真实 id/path (这些 id 只能进 args,不能进 task)。
5. **链长 ≥ `min_chain_length`**,跨 ≥ 2 个 app,**且至少 1 步引用 `recent_details` 之外的旧物料** — 强制任务跨多天。
6. **禁止弱任务模式**: 单步读、纯枚举 ("list all X")、纯计数 ("how many emails do I have")。必须组合至少 2 种 of {条件筛选, 跨实体连接, 聚合/计算, 优先级解决}。
7. `verifier_id` 由代码补 uuid (LLM 不需要填)。

**产出 (单条任务)**:

```json
{
  "id": "<persona_id>-d3-t1",
  "persona_id": "...",
  "day": 3,
  "persona_context": {...},
  "world": {...},                    // mine 时的 world 快照
  "agent_task": "...",
  "expected_tool_chain": [...],
  "gold_final_answer": "...",
  "rubric": [{"criteria": "...", "verifier_id": "ver_<uuid>"}, ...],
  "replay_step_outputs": [...]       // 由 chain_validator 填入
}
```

### 4.5 阶段 4: Chain Validation

**目标**: 在任务真正入库之前,确保 `expected_tool_chain` 在 `deepcopy(world)` 上能跑通,且 `gold_final_answer` 中的关键事实在某一步的工具 result 里真的出现 (grounding check)。

**实现**: [functions/chain_validator.py:validate_task()](../functions/chain_validator.py)

校验项 (任意一条不通过就 fail,带具体 issue):

1. **chain 长度 ≥ `min_chain_length`** (默认 8)
2. **每个 tool_name 都存在** + **跨 ≥ `min_apps_used` 个 app** (默认 2)
3. **逐步 dispatch 必须 ok=True**,且 result 含声明的 `expected_output_keys`
4. **grounding**: `gold_final_answer` 里出现的所有数字/日期 token,必须在某一步的 result 序列里能找到 (字符串字段做包含匹配)
5. **rubric 形态**: 3-6 条,每条 `{criteria, verifier_id}` 齐全

返回 `(passed: bool, issues: list[str], step_outputs: list[dict])`。

**失败处理 — 一轮修复循环**:

如果首轮校验失败,调用 [task_miner.py:repair_task()](../functions/task_miner.py),把:
- 上一版任务 JSON
- 校验 issues
- 当前 world snapshot
- 工具目录

打包丢回给 LLM,要它修正后再次校验。修复仍失败 → 落入 `rejected_tasks.jsonl` 留痕。

**产出**:
- 通过 → 追加进 `outputs/data/<persona>/tasks.jsonl`
- 不通过 → 追加进 `outputs/data/<persona>/rejected_tasks.jsonl`,带 issues 字段

### 4.6 阶段 5: Persist & Summary

每 persona 完整跑完 K 天后,生成 `outputs/data/<persona>/summary.json`:

```json
{
  "persona_id": "...",
  "ok": true,
  "workdays": [
    {"day": 1, "ok": true, "mutations": 9, "tasks_accepted": 2},
    {"day": 2, "ok": true, "mutations": 11, "tasks_accepted": 3},
    ...
  ],
  "tasks_accepted": 12,
  "tasks_rejected": 4
}
```

入口 `run_gen_data.py` 用 `ThreadPoolExecutor` 并发跑多 persona,通过 `outputs/data/_processed.jsonl` 记账实现断点续跑 — 同一 persona 不会被处理两次。

### 4.7 合成阶段失败容错原则

| 失败位置 | 处理 |
|---|---|
| bootstrap LLM JSON 解析失败 | 整 persona 失败,`bootstrap_error.json` 留痕 |
| seed mutation 单条 dispatch 失败 | 丢弃该条,继续后续 (bootstrap_log 留痕) |
| workday LLM JSON 解析失败 | 跳过该日 (summary.workdays[i].ok=false),后续天继续 |
| 单条 mutation 失败 | 丢弃该条,该天其他 mutation 继续 |
| task_miner JSON 失败 | 计入 rejected (reason=parse_failed) |
| chain_validator 失败 | 走 repair_task → 仍失败 → 计入 rejected |

整个 pipeline 不抛异常中断 — 哪怕某 persona 第 2 天 LLM 抽风,第 3 天仍照常推进。

---

## 5. Agent 求解 (run_solve.py)

读取 `outputs/data/<persona>/tasks.jsonl` 的每一条任务,把 agent 放进 world 里求解。

[graph/solve_task.py](../graph/solve_task.py) 是一个两节点 LangGraph:

```
reason_and_act ──pending_tool_calls──► mock_tools ──► reason_and_act
        │
        └──finished──► END
```

- `reason_and_act`: 调 LLM 生成下一步。识别 `<answer>...</answer>` → 终止;识别 `<tool_call>{...}</tool_call>` → 转 `mock_tools`;两者都没有 → 用 nudge 消息要求重试。
- `mock_tools`: 把 pending tool calls 走 dispatcher 执行,把每个工具结果包成 `<tool_response>...</tool_response>` 拼回 messages,追加 trajectory 步骤。
- system prompt 包含 `persona_context` + 当前 `world_snapshot` + 全部工具 catalog + 输出协议 (只允许 `<tool_call>` / `<answer>`,**不允许问用户**)。
- 单任务 step 上限默认 120 (可在 `apex_solve.yaml` 调)。

每个任务产出:
- `outputs/solves/<persona>/<task>/solution.json` — `{final_answer, step_count, terminated_reason, trajectory}`
- `outputs/solves/<persona>/<task>/final_world.json` — agent 跑完后的 world
- `outputs/solves/<persona>/<task>/messages.json` — 完整 chat history (训练数据用)

支持 `repeat_times > 1` (单任务多次采样),输出落入 `rep_<n>/` 子目录。

## 6. LLM Judge (run_judge.py)

[functions/llm_judge.py](../functions/llm_judge.py) 两种模式:
- `batch`: 一次给所有 criteria 出全部 verdicts (省成本,默认)
- `per_criterion`: 逐条调用 (信噪比更高)

System prompt 硬约束 (写在 `_BATCH_SYSTEM` / `_PER_SYSTEM`):

1. **EMPTY-ANSWER GUARD** — 空答 / 拒答 / 占位符 (TBD/N/A) → 全部 fail,STOP
2. **EVIDENCE-FIRST** — `rationale` 必须形如 `Evidence: "<verbatim quote>"; Verdict: <pass|fail> because <reason>`;无法引用 `agent_final_answer` 的 verbatim substring → fail + `Evidence: "<none>"`
3. **ANTI REWARD-HACKING** — agent 只复述 criterion 措辞而不给具体值 → fail (带反例)
4. **SEMANTIC EQUIVALENCE** — 数字/姓名/日期容差边界明确,vague approximations ("around 150k") FAIL
5. **trajectory 仅 cross-check** — 不能因调对工具就给 pass,verdict 必须基于 `agent_final_answer`
6. **OUTPUT SHAPE** — verdicts 数组与 rubric 一一对齐 (按 `verifier_id`)

输出 `outputs/judged/<persona>/<task>/rubric_result.json`:

```json
{
  "verdicts": [
    {"verifier_id": "ver_...", "criteria": "...",
     "pass": true,
     "rationale": "Evidence: \"...\"; Verdict: pass because ..."}
  ],
  "pass_count": 3,
  "total_count": 3,
  "reward": 1.0,
  "verdict": "PASS"
}
```

`verdict = "PASS"` 当且仅当全部 criteria 通过。

## 7. 训练数据筛选 (run_filter_train.py)

遍历 `outputs/judged/`,对 `reward >= --min-reward` (默认 1.0 = all PASS) 的样本,拼上对应 `messages.json` 与 `final_answer`,统一输出到 `outputs/train/apex_sft.jsonl`,每行:

```json
{
  "id": "<persona>/<task>[/<rep>]",
  "persona_id": "...", "task_id": "...",
  "reward": 1.0, "verdict": "PASS",
  "pass_count": 3, "total_count": 3,
  "agent_task": "...",
  "gold_final_answer": "...",
  "agent_final_answer": "...",
  "step_count": 47,
  "messages": [ {role, content}, ... ]
}
```

支持 `--include-failed` 把未通过样本也输出 (打 verdict=FAIL,用于失败案例分析或 DPO 负样本)。

---

## 8. 配置与环境

### 8.1 三份 yaml 配置

| 文件 | 角色 | 关键字段 |
|---|---|---|
| `configs/apex_data_gen.yaml` | 数据生成 | `step_models.{Bootstrap,Workday,TaskMiner}Agent` + `generation.{workday_rounds, tasks_per_round, min_chain_length, min_apps_used, workday_min_mutations, workday_max_mutations, enable_repair}` |
| `configs/apex_solve.yaml` | Agent 求解 | `step_models.SolveAgent` + `solve.max_steps` + `processing.repeat_times` |
| `configs/apex_judge.yaml` | LLM judge | `step_models.JudgeAgent` + `judge.mode` |

`api_configs.<model>` 只持有 env 变量名 (例 `api_base: "ADDRESS_bailian"`),真实值由 env 加载链路注入。

### 8.2 两级环境变量覆盖 (functions/env_loader.py)

`load_apex_env()` 在每个 `run_*.py` 的 `main()` 开头被调用,流程:

1. 先解析 `.env` (公共默认,可签入 git)
2. 再解析 `.local.env` (个人/本地覆盖,git ignore)
3. **同名 key 由 `.local.env` 覆盖**,合并结果写入 `os.environ` (同名也覆盖已有环境变量)
4. 控制台打印 `[apex/env] loaded X from .env (ok); Y from .local.env (ok); Z key(s) now in environ`

3 个 yaml 里所有云端 endpoint 统一引用 `ADDRESS_bailian` / `API_KEY_bailian` 两个变量。切换 endpoint/key 只需改一份 `.local.env`。

`Local` 条目走硬编码 `http://0.0.0.0:8000/v1` + `EMPTY`,方便本地 vllm 联调。

## 9. 运行入口

| 入口 | 主要参数 | 输出 |
|---|---|---|
| `python -m run_gen_data` | `--config configs/apex_data_gen.yaml` | `outputs/data/<persona>/{tasks,rejected_tasks}.jsonl + world_day_<n>.json + workday_<n>.json + bootstrap.json + summary.json` |
| `python -m run_solve` | `--config configs/apex_solve.yaml` | `outputs/solves/<persona>/<task>/[rep_<n>/]{solution,final_world,messages}.json` |
| `python -m run_judge` | `--config configs/apex_judge.yaml [--tasks-dir ...]` | `outputs/judged/<persona>/<task>/[rep_<n>/]rubric_result.json` |
| `python -m run_filter_train` | `--judged-dir ... --solves-dir ... --output ... --min-reward 1.0` | `outputs/train/apex_sft.jsonl` |

4 个入口都在 `main()` 开头调 `load_apex_env()`,断点续跑通过 `<output_root>/_processed.jsonl` 实现,并发通过 `ThreadPoolExecutor` 控制 `max_workers`。

## 10. 扩展指南

| 想做的事 | 入口 |
|---|---|
| 加一个应用 (例如 `tickets`) | 在 `apps/` 新建一文件,实现 3 个接口 (`initial_state` / `tool_schemas` / `execute`),在 `apps/registry.py.APPS` 登记 |
| 改 task 难度 (链长 / 跨 app 数) | `configs/apex_data_gen.yaml.generation.{min_chain_length, min_apps_used}` |
| 调整 workday 强度 | `generation.{workday_rounds, workday_min_mutations, workday_max_mutations}` |
| 关掉一轮修复 | `generation.enable_repair: false` |
| 换 judge 模型 / 模式 | `configs/apex_judge.yaml.step_models.JudgeAgent` + `judge.mode` |
| 加新模型 endpoint | `configs/apex_*.yaml.api_configs.<model>` 指向 env 名 + 在 `.local.env` 填实际值 |
| 单任务跑多次拿多条轨迹 | `configs/apex_solve.yaml.processing.repeat_times: 3` |
| 只筛部分通过的轨迹 | `python -m run_filter_train --min-reward 0.66 --include-failed` |

## 11. 设计原则回顾

- **数据驱动**: world 先长出真实物料,再从物料中挖题 — 避免"先写答案再编造证据"的人为感。
- **可机械验证**: 每条任务都先经 `chain_validator` 在 world 上 replay,确保至少存在一条可解路径;`gold_final_answer` 中的数字/日期 token 必须在某步 result 里 grounding。
- **失败留痕不中断**: 每一段 LLM/dispatch 失败都落到 `rejected_tasks.jsonl` / `error.json` / `bootstrap_error.json`,主管线不抛异常。
- **断点续跑**: 4 个入口都用 `_processed.jsonl` 记账,重启无重复消耗。
- **prompt 即合同**: task_miner 与 llm_judge 的 prompt 携带硬约束 (referential task / evidence-first verdict / anti reward-hacking),把可解释的质量门关在 LLM 出口而非靠下游过滤。
- **纯函数 world**: 5 个应用都把 state 视为不可变 dict,dispatcher 负责深拷贝;重放 / 校验 / replay-grounding 全部依赖这个不变量。
- **自闭合可移植**: 整个目录无外部代码依赖,LLM 调用 / env 加载 / 配置 / 产出都自包含,clone 即可运行。
