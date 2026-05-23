# APEX — 长程 Agent 数据合成 Pipeline

为长程 (long-horizon) 工具调用 agent 训练自动合成 `(任务, 标准答案, 评分项, 求解轨迹)` 数据。

核心思路:**先用大模型模拟一个职业人若干天的工作产出(邮件 / 文档 / 表格 / 日历 / 文件),把空的工作空间长成真实数字办公环境;再从这个已经"长出数据"的工作空间中挖掘可被验证的长程任务**。

完整设计文档见 [docs/design.md](docs/design.md)。

> 🚀 **想直接看合成出的数据长什么样?**
> &nbsp;&nbsp;&nbsp;&nbsp;👉 [**任务示例(10 条真实任务)**](#任务示例) — 任务原文 + 涉及物料 + 标准答案 + 评分项
> &nbsp;&nbsp;&nbsp;&nbsp;👉 [**产物文件详解**](#合成产出文件详解) — `bootstrap.json` / `world_day_<n>.json` / `tasks.jsonl` / `solution.json` / `rubric_result.json` 全部 schema
> &nbsp;&nbsp;&nbsp;&nbsp;👉 [**数据合成流程图**](#数据合成流程) — 从 persona 到训练样本的 5 阶段流水

## 目录

- [快速开始](#快速开始)
- [数据合成流程](#数据合成流程)
- [产出目录布局](#产出目录布局)
- [合成产出文件详解](#合成产出文件详解) — 10 个产物文件逐个看 schema
- [**任务示例**](#任务示例) — **10 条真实任务,直接看数据例子**
- [配置速查](#配置速查)
- [目录速览](#目录速览)

---

## 快速开始

### 第一步:安装

```bash
git clone <this-repo>
cd <this-repo>
pip install pyyaml openai langgraph langchain-core
```

### 第二步:配置模型 API

把云端模型的 endpoint 与 key 填进 `.local.env`:

```bash
ADDRESS_bailian=https://dashscope.aliyuncs.com/compatible-mode/v1
API_KEY_bailian=sk-xxx
```

`.env` 是公共默认值(可签入 git);`.local.env` 是本地覆盖(由 `.gitignore` 排除),同名变量以 `.local.env` 为准。三份 yaml 配置里所有云端模型条目都引用 `ADDRESS_bailian` / `API_KEY_bailian` 这两个变量,切换 endpoint 只需改一份 `.local.env`。

### 第三步:准备人物画像

把若干段画像写进 `configs/persona_5K.jsonl`,每行一条 JSON:

```json
{"persona_id": "uuid-1", "persona": "a senior data engineer at a fintech start-up working on real-time fraud detection"}
```

### 第四步:跑完整流水线

```bash
# 阶段 1:凭空生成工作空间 + 模拟 K 天工作 + 挖任务
python -m run_gen_data --config configs/apex_data_gen.yaml

# 阶段 2:让 agent 在工作空间中求解每个任务
python -m run_solve --config configs/apex_solve.yaml

# 阶段 3:用 LLM 评审,按二元评分项打分
python -m run_judge --config configs/apex_judge.yaml

# 阶段 4:按通过率筛出可训练样本
python -m run_filter_train \
  --judged-dir outputs/judged \
  --solves-dir outputs/solves \
  --output outputs/train/apex_sft.jsonl \
  --min-reward 1.0
```

四个入口都支持断点续跑,通过各自输出目录下的 `_processed.jsonl` 记账,重启不会重复消耗。

---

## 数据合成流程

针对单条人物画像,合成流水线走完五个阶段:

```
人物画像字符串
       │
       ▼
┌─────────────────────────────────────────────┐
│ ① Bootstrap(第 0 天)                        │
│   大模型输出 persona_context + 8~16 条 seed  │
│   工具调用(覆盖 ≥4 个应用),由调度器顺序     │
│   执行,得到 world_day_0                     │
└─────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│ ② 工作日模拟 × K 天                          │
│   每日大模型输出叙事摘要 + 6~14 条工具调用,  │
│   调度器执行后得到 world_day_n,并计算与     │
│   昨日的 diff,供下一阶段聚焦最新物料        │
└─────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│ ③ 任务挖掘 × M / 天                          │
│   大模型基于全量工作空间快照 + 当日详细物料   │
│   + 工具目录,产出代词化的任务描述、≥8 步     │
│   的预期工具链(跨 ≥2 个应用)、含精确事实的  │
│   标准答案、3~6 条二元评分项                 │
└─────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│ ④ 工具链校验                                 │
│   在 deepcopy(world) 上重放整条工具链,校验:│
│   链长 / 跨应用数 / 每步是否成功 / 答案是否   │
│   能在某步结果中找到证据;校验失败走一轮修复 │
│   仍失败则归入 rejected_tasks.jsonl          │
└─────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│ ⑤ 落盘与汇总                                 │
│   通过校验 → tasks.jsonl                     │
│   每天 / 每 persona 都留下世界快照与汇总      │
└─────────────────────────────────────────────┘
```

5 个应用模拟器(`file_system / email / calendar / docs / sheets`)共享同一个 `world: dict` 对象,任意工具调用都走 `functions/deterministic_dispatcher.py:dispatch()`,纯函数式更新状态。

每个阶段的提示词硬约束、字段定义、失败容错策略详见 [docs/design.md](docs/design.md) §4 数据合成流程详解。

---

## 产出目录布局

```
outputs/
├── data/<persona_id>/
│   ├── bootstrap.json             # 人物画像上下文 + 第 0 天 seed 执行日志
│   ├── world_day_<n>.json         # 第 n 天的世界快照
│   ├── workday_<n>.json           # 第 n 天的叙事摘要 + 工具调用 + diff
│   ├── tasks.jsonl                # 通过校验的任务,每行一条
│   ├── rejected_tasks.jsonl       # 校验失败的任务(含原因)
│   └── summary.json               # 跨天统计
├── solves/<persona_id>/<task_id>/
│   ├── solution.json              # 最终答案 + 步数 + 完整轨迹
│   ├── final_world.json           # agent 跑完后的世界状态
│   └── messages.json              # 完整对话历史
├── judged/<persona_id>/<task_id>/
│   └── rubric_result.json         # 各评分项判定 + 通过率 + PASS/FAIL
└── train/
    └── apex_sft.jsonl             # 筛选后的训练样本
```

---

## 合成产出文件详解

下面以一条真实跑出来的人物(Senior Legal Counsel,医疗科技公司高级法律顾问,模拟 4 个工作日)对应的 `outputs/data/0ddf986c-.../` 目录为模板,逐个文件展开。**业务字段值(姓名 / 公司 / 项目名 / 文件路径)用占位符代替**,只展示 schema。

### 目录文件清单

```
outputs/data/0ddf986c-6451-4190-969e-636b98f81f69/
├── bootstrap.json         # 38 KB   人物画像 + 第 0 天种子操作日志
├── world_day_0.json       # 30 KB   第 0 天世界快照(Bootstrap 落地)
├── workday_1.json         # 26 KB   第 1 天叙事 + 工具调用 + diff
├── world_day_1.json       # 34 KB   第 1 天结束时世界快照
├── workday_2.json         # 16 KB
├── world_day_2.json       # 38 KB
├── workday_3.json         # 21 KB
├── world_day_3.json       # 41 KB
├── workday_4.json         # 27 KB
├── world_day_4.json       # 46 KB
├── tasks.jsonl            # 226 KB  通过校验的任务,本例 8 条
└── rejected_tasks.jsonl   # 22 KB   校验失败的任务(含 issues),本例数条
```

### 1. `bootstrap.json` — 第 0 天 Bootstrap 阶段产物

顶层 3 个字段:

```json
{
  "persona": "「画像原文,例如:a senior legal advisor specialized in healthcare compliance」",
  "persona_context": {
    "role":             "Senior Legal Counsel",
    "industry":         "「行业,例如:Healthcare Technology」",
    "company":          "「公司名」",
    "current_project":  "「当前项目一句话描述」",
    "phase":            "「项目阶段,例如:Pre-Legal Review Gate」",
    "key_stakeholders": [
      {"name": "「人名 1」", "role": "「岗位」", "email": "「邮箱」"},
      {"name": "「人名 2」", "role": "「岗位」", "email": "「邮箱」"}
      // ... 通常 4~6 位
    ],
    "today_date": "2025-01-15"
  },
  "bootstrap_log": {
    "llm_reply":  "「Bootstrap 大模型的原始 JSON 输出全文,便于事后回溯」",
    "parsed_ok":  true,
    "executions": [
      {
        "step": 1,
        "tool_name": "fs_write_file",
        "ok": true,
        "result": {"ok": true, "path": "「项目根/.../某文档.md」", "created": true, "size": 3560}
      }
      // ... 12 条左右,顺序对应 LLM 给出的 seed mutations
    ]
  }
}
```

`persona_context` 在后续每天都会作为不变的上下文注入大模型;`executions` 每条标记单步是否成功,失败仅丢弃该条不中断整体。

### 2. `world_day_<n>.json` — 世界快照

5 个应用各自的 state 拼接,**纯 JSON 可序列化**:

```json
{
  "file_system": {
    "files": {
      "/projects/「项目 slug」/legal/「文档名」.md": {
        "content":     "「文件正文」",
        "size":        3560,
        "created_at":  "2025-01-15T...",
        "modified_at": "2025-01-15T...",
        "mime":        "text/markdown"
      }
      // ... 第 0 天通常 8~14 个文件,每天后续递增
    }
  },
  "email": {
    "next_id":        7,
    "next_thread_id": 4,
    "user_email":     "self@company.com",
    "messages": [
      {
        "id":       "msg_000001",
        "folder":   "sent",
        "from":     "self@company.com",
        "to":       ["「同事邮箱」"],
        "cc":       ["「抄送邮箱」"],
        "subject":  "「邮件主题」",
        "body":     "「邮件正文」",
        "thread_id":"thr_000001",
        "sent_at":  "2025-01-15T..."
      }
    ]
  },
  "calendar": {
    "next_id": 5,
    "events": [
      {
        "id":          "evt_000001",
        "title":       "「会议主题」",
        "start":       "2025-01-17T10:00:00",
        "end":         "2025-01-17T11:30:00",
        "description": "「议程多行文本」",
        "attendees":   ["「参会邮箱」", "..."],
        "location":    "「会议室或链接」"
      }
    ]
  },
  "docs": {
    "next_id": 4,
    "documents": {
      "doc_000001": {
        "title":  "「文档标题」",
        "folder": "/projects/「项目 slug」/legal",
        "sections": [
          {"heading": "「章节标题」", "body": "「章节正文」"}
        ],
        "created_at":  "...",
        "modified_at": "..."
      }
    }
  },
  "sheets": {
    "next_id": 3,
    "sheets": {
      "sht_000001": {
        "id":     "sht_000001",
        "title":  "「Meridian Platform - Documentation Status Tracker」",
        "folder": "/projects/「项目 slug」/legal",
        "cells": {
          "A1": "Document ID", "B1": "Document Title", "C1": "Category",
          "D1": "Owner",       "E1": "Status",
          "A2": "DOC-001",     "B2": "「文档名」", "..."
        },
        "created_at":  "...",
        "modified_at": "..."
      }
    }
  }
}
```

物料密度对照(本例):

| 快照 | 文件数 | 邮件数 | 日历事件 | 文档数 | 表格数 |
|---|---|---|---|---|---|
| `world_day_0` | 较多 seed | 1~2 封 | 2~3 场 | 2~3 份 | 1~2 张 |
| 每过一天 | +若干 | +若干 | 偶有新增 | 偶有新增 / 章节追加 | 偶有新增 / 行追加 |

物料一旦写入就不会被删除(模拟器无 delete seed 约束),所以世界**只长大不缩小**。

### 3. `workday_<n>.json` — 工作日叙事 + 工具调用 + diff

```json
{
  "day": 1,
  "narrative": "I started the day reviewing the 「文档名」 to prepare for tomorrow's Steering Committee meeting. After identifying several gaps in the BAA Amendment draft, I ...",
  "mutations": [
    {
      "step": 1,
      "tool_name": "fs_read_file",
      "args": {"path": "/projects/「项目 slug」/legal/「文档名」.md"},
      "rationale": "Review the risk assessment document to understand current gaps before the Steering Committee meeting.",
      "ok": true,
      "result": {"ok": true, "path": "...", "content": "「文件正文」", "size": 3560}
    }
    // 每天 6~14 条,跨 ≥ 3 个应用
  ],
  "diff": {
    "docs":     {"added": ["doc_00000X"], "modified": ["doc_00000Y"], "removed": []},
    "sheets":   {"added": [], "modified": ["sht_000001"], "removed": []},
    "calendar": {"added": ["evt_00000Z"], "modified": [], "removed": []},
    "email":    {"added": ["msg_00000W"], "modified": [], "removed": []}
  }
}
```

- **`narrative`** 是当日的人称化总结,作为下一天的 `previous_summary` 注入大模型,提供跨天连贯性。
- **`mutations`** 每条都带 `rationale` 用于事后追溯;`result` 是调度器执行后的真实工具返回,即使工具失败 (`ok: false`) 也保留留痕,该条丢弃但不中断当天后续。
- **`diff`** 按应用分桶列出 added / modified / removed 的具体 id,**任务挖掘阶段会基于此从全量世界中聚焦"今天动过哪些物料"**,以 `recent_details` 形式喂给 task_miner。

### 4. `tasks.jsonl` — 通过校验的任务(每行一条)

每行的 schema 固定如下:

```json
{
  "id":              "「persona_id」-d1-t0",
  "persona_id":      "0ddf986c-...",
  "day":             1,
  "persona_context": { /* 同 bootstrap.json */ },
  "world":           { /* mine 时刻的世界快照,5 个应用 state */ },
  "agent_task":      "「代词化的自然语言任务,例如 'For my prep call with Amanda this afternoon...'」",
  "expected_tool_chain": [
    {
      "step":                 1,
      "tool_name":            "cal_list_events",
      "args":                 {"date_from": "2025-01-15", "date_to": "2025-01-15"},
      "expected_output_keys": [],
      "purpose":              "Find the prep call with Amanda scheduled for today"
    }
    // ... ≥ 8 步,跨 ≥ 2 个应用
  ],
  "gold_final_answer": "「含至少 1 个精确事实(数字/日期/姓名/路径/枚举)的标准答案」",
  "rubric": [
    {
      "criteria":    "「二元判定描述,命名具体值」",
      "verifier_id": "ver_8ac14b92273a45d695218149236e865a"
    }
    // 3~6 条
  ],
  "replay_step_outputs": [
    /* 每一步在 deepcopy(world) 上重放后的真实 tool result,供 judge 与训练阶段重用 */
  ]
}
```

`world` 是这条任务被生成时刻的快照,可以重现现场;`replay_step_outputs` 是工具链校验阶段在 `deepcopy(world)` 上跑出来的真实 result 序列,**`gold_final_answer` 中的关键事实必须在这串 result 里能找到证据**(grounding 检查)。

本目录 `tasks.jsonl` 4 天共产出 8 条,对应 [#任务示例](#任务示例) 一节中的 Task A~D。

### 5. `rejected_tasks.jsonl` — 校验失败的任务

```json
{
  "day":     1,
  "attempt": 1,
  "issues": [
    "step 4 (email_list) result missing expected key 'messages'.",
    "step 7 (docs_read) result missing expected key 'content'.",
    "gold_final_answer mentions number '7.1' but it does not appear in any tool result."
  ],
  "task": { /* 与 tasks.jsonl 同 schema,但未通过校验 */ }
}
```

`issues` 给出失败原因(链长不够 / 跨应用数不足 / 工具不存在 / dispatch 失败 / `expected_output_keys` 缺失 / 答案 grounding 失败 / rubric 形态不合规 …)。本目录的拒绝样本既包括"修复一轮后仍失败"的样本,也包括格式被多重 issue 卡住的样本,可作 prompt 调优的反馈集。

### 物料如何"长大":本例 4 天增长曲线

通过看 4 个 `workday_<n>.json` 的 `diff` 和 4 个 `world_day_<n>.json` 的体积可以观察到典型增长:

| 阶段 | 文件大小 | 含义 |
|---|---|---|
| `world_day_0` 30 KB | seed 阶段产出 | 项目初始物料 |
| `world_day_1` 34 KB | +4 KB | 第 1 天 11 条工具调用,主要扩文档 + 邮件 |
| `world_day_2` 38 KB | +4 KB | 第 2 天聚焦 sheet 行追加 |
| `world_day_3` 41 KB | +3 KB | 第 3 天补日历事件 + 邮件回复 |
| `world_day_4` 46 KB | +5 KB | 第 4 天前文档章节追加 |

世界单调增长,任务挖掘可以稳定地从"昨天 diff"推到"上周 urgent email"形成跨天链路。

### 6. `solves/<persona>/<task>/solution.json` — agent 求解结果

run_solve 把 `tasks.jsonl` 里每条任务交给 LangGraph 双节点 agent,产出三件套。先看 `solution.json`:

```json
{
  "persona_id": "0ddf986c-...",
  "task_id":    "0ddf986c-...-d1-t2",
  "repeat_idx": 0,
  "agent_task":         "「任务原文」",
  "gold_final_answer":  "「标准答案」",
  "rubric":             [ /* 来自 tasks.jsonl 的 3~6 条评分项 */ ],

  "final_answer":       "「agent 在 <answer> 标签内吐出的最终回答」",
  "step_count":         6,
  "terminated_reason":  "answer",     // "answer" | "max_steps" | "error"
  "trajectory": [
    {
      "step":         1,
      "thought":      "「LLM 当步的完整自然语言推理 + 嵌入的 <tool_call>...</tool_call>」",
      "tool_calls":   [{"name": "sheets_list", "arguments": {...}}],
      "tool_results": [{"ok": true, "count": 1, "sheets": [...]}]
    }
    // ... 仅记录"含 tool_call"的步;最后那一步出 <answer> 不进 trajectory
  ]
}
```

**关键观察**:`step_count` 通常会比 `len(trajectory)` 大 1 — 因为 agent 出 `<answer>` 终止的那一步只把内容写进 `final_answer`,不再产生工具调用,所以不进 `trajectory`。`terminated_reason` 三态:
- `"answer"`:agent 主动收敛(正常)
- `"max_steps"`:跑满步数上限(默认 120)被强制终止 → 大概率会被 judge 打 FAIL
- `"error"`:LLM 调用或 dispatcher 抛错

### 7. `solves/<persona>/<task>/messages.json` — 完整对话历史

```json
[
  {"role": "system",    "content": "「system prompt:工作空间介绍 + 工具 catalog + 输出协议」"},
  {"role": "user",      "content": "「agent_task 原文」"},
  {"role": "assistant", "content": "「LLM 第一轮思考 + <tool_call>{...}</tool_call>」"},
  {"role": "user",      "content": "<tool_response>{\"tool\": \"sheets_list\", \"result\": {...}}</tool_response>"},
  {"role": "assistant", "content": "「LLM 第二轮思考 + <tool_call>{...}</tool_call>」"},
  {"role": "user",      "content": "<tool_response>{...}</tool_response>"},
  // ... 每完成一个工具步就追加一对 (assistant, user)
  {"role": "assistant", "content": "「最后一步:<answer>...</answer>」"}
]
```

这是 OpenAI chat 格式的扁平 list,**直接可作为 SFT / RFT 训练数据**,也是 `run_filter_train.py` 输出 `apex_sft.jsonl` 时使用的字段。`<tool_response>` / `<tool_call>` 都嵌在 user / assistant 的 content 里(协议化文本),不依赖 OpenAI Tools API,从而保持模型无关。

本例 `messages.json` 共 13 条:1 system + 1 user(任务)+ (5 assistant + 5 user-toolresponse 交替)+ 1 assistant(final answer)。

### 8. `solves/<persona>/<task>/final_world.json` — agent 跑完后的世界状态

与 `world_day_<n>.json` 相同 schema(5 个应用 state),内容是任务起跑前的 world(来自 `tasks.jsonl.world`)经过 agent 全部工具调用之后的最终态。

> **用途**:即使 agent 答错,只要它写过文件 / 发过邮件 / 改过表格,这些副作用都落在 `final_world.json` 里 — 用于做"基于状态变化"的辅助评估,也用于排查"agent 是不是误改了不该动的物料"。

### 9. `judged/<persona>/<task>/rubric_result.json` — LLM judge 打分结果

run_judge 拿 `solution.json.final_answer` 对照 `rubric` 逐条评判,产出:

```json
{
  "persona_id":         "0ddf986c-...",
  "task_id":            "0ddf986c-...-d1-t2",
  "repeat_key":         "",                   // 多轨迹采样时为 "rep_<n>"
  "agent_task":         "「任务原文」",
  "gold_final_answer":  "「标准答案」",
  "agent_final_answer": "「agent 的回答」",
  "rubric":             [ /* 评分项数组 */ ],

  "verdicts": [
    {
      "verifier_id": "ver_8ac14b92...",
      "criteria":    "The final answer states exactly 4 items that are both incomplete and high priority.",
      "pass":        false,
      "rationale":   "Evidence: \"There are 3 high-priority items that remain incomplete\"; Verdict: fail because the agent states 3 items instead of the correct number, which is 4, as per the gold answer."
    }
    // ... 与 rubric 一一对应
  ],
  "pass_count":   4,
  "total_count":  5,
  "reward":       0.8,
  "verdict":      "FAIL"     // 仅当 pass_count == total_count 时为 "PASS"
}
```

**rationale 强制采用 evidence-first 模板** `Evidence: "<verbatim quote>"; Verdict: <pass|fail> because <reason>`,无法引用 agent 答案的逐字片段就只能 fail,杜绝 judge 凭印象给分。

`reward` 是 `pass_count / total_count`,可作为 RL 奖励;`verdict` 是 all-or-nothing 的最终标签。本例 4/5 通过,`reward=0.8`,但因为缺 1 条所以 `verdict="FAIL"`,默认 `min_reward=1.0` 时不会进训练集。

### 10. `_processed.jsonl` — 断点续跑账本

每个目录根都带一份:

```
outputs/data/_processed.jsonl       # 已生成 / 已跳过的 persona
outputs/solves/_processed.jsonl     # 已求解的 task(含 step_count / terminated_reason)
outputs/judged/_processed.jsonl     # 已评审的 task(含 verdict / reward / pass_count)
```

每行一条 JSON,例子:

```json
{"persona_id": "0ddf986c-...", "task_id": "0ddf986c-...-d1-t2", "repeat_idx": 0,
 "info": {"ok": true, "step_count": 6, "terminated_reason": "answer"}}
{"persona_id": "0ddf986c-...", "task_id": "0ddf986c-...-d1-t2", "repeat_key": "",
 "info": {"ok": true, "verdict": "FAIL", "reward": 0.8, "pass_count": 4}}
```

四个入口 (`run_gen_data` / `run_solve` / `run_judge` / `run_filter_train`) 启动时都会先加载这份账本,**已记录的条目会被跳过**,所以同一份配置可以反复重启,每次只把上次没跑完的部分跑完。

### 求解 + 评审产物概览(本例)

| 路径 | 文件大小 | 关键字段 |
|---|---|---|
| `solves/0ddf986c-.../...-d1-t2/solution.json` | 20 KB | `step_count=6, terminated_reason="answer", trajectory(5)` |
| `solves/0ddf986c-.../...-d1-t2/messages.json` | 22 KB | 13 条 chat message,可直接喂 SFT |
| `solves/0ddf986c-.../...-d1-t2/final_world.json` | 34 KB | 与初始 `world` 同构,记录所有副作用 |
| `judged/0ddf986c-.../...-d1-t2/rubric_result.json` | 5 KB | `pass_count=4 / total=5, reward=0.8, verdict=FAIL` |

---

## 任务示例

下面 10 条来自 `outputs/data/` 中的真实合成产出。**任务原文与标准答案保持英文(LLM 直接产出的语言)**,以便读者看到真实数据形态。表格、文档、邮件等具体物料用「占位符 + 用途说明」中文化展示,既保护示例数据,又让读者一眼看懂任务需要的数据形态。

每条任务都已通过工具链校验,答案中的关键事实都能在工具链重放的某一步结果里找到证据。

### 人物 1 — Senior Legal Counsel(某科技公司高级法律顾问)

**第 1 天 · 任务 A**(链长 9 / 涉及应用:cal + docs + email + sheets)

> **任务原文**:For my prep call with Amanda this afternoon about the BAA Amendment, I need to know: how many documentation items are still incomplete from the documentation tracker, how many high-severity risks remain unmitigated, and which specific sections of the BAA amendment I've flagged for discussion with external counsel. Also confirm the states requiring enhanced consent language since that affects the timeline.
>
> **涉及工作物料**:
> - 「文档进度跟踪表」用途:每行一项合规文档,列含负责人 / 状态 / 风险等级,用于统计未完成项
> - 「法律风险登记册(文档)」用途:章节式记录每条风险的描述 / 严重度 / 缓解状态
> - 「BAA 修订案(文档)」用途:逐节列出修订条款,本人在评论中标注待与外部律师讨论的章节
> - 「合规要求总表」用途:按州列出 consent 文案的特殊要求
>
> **标准答案要点**:跟踪表 7 项未完成 / 风险登记册 3 条高严重度未缓解 / 4 个州需增强 consent(CA / TX / NY / FL)/ 标记 BAA 修订案 §4.2(安全事件通知)讨论 48→72 小时通知窗口
>
> **评分项(5 条)**:① 7 项未完成 ② 3 条高严重度未缓解 ③ 列出 4 个州 ④ 标识 §4.2 ⑤ 提到 48→72 小时窗口

---

**第 1 天 · 任务 B**(链长 8 / cal + docs + email + fs + sheets)

> **任务原文**:I'm preparing for the legal review gate at the end of this month. Based on the documentation tracker and the risk assessment, how many items are still incomplete and flagged as high priority?
>
> **涉及工作物料**:
> - 「文档进度跟踪表」筛 状态≠done
> - 「文档风险评估表」筛 优先级=高
> - 「本人发出的紧急邮件」交叉确认 gap 项
>
> **标准答案要点**:4 项同时为「未完成 + 高优先级」(HIPAA Risk Assessment / 4 州 State Consent Forms / BAA Amendment / Data Retention Policy);审查门禁日期 2025-01-30
>
> **评分项(5 条)**:① 4 项 ② 提到门禁日 ③④⑤ 各点名其中一项

---

**第 2 天 · 任务 C**(链长 8 / cal + docs + email + sheets)

> **任务原文**:I have the Weekly Legal Steering Committee meeting tomorrow morning. Check the documentation tracker spreadsheet and the Legal Risk Register document to see what documentation items are incomplete. Also look at my recent sent emails to see if I've communicated about any documentation gaps.
>
> **涉及工作物料**:
> - 「文档进度跟踪表」每项含负责人 + 状态 + 风险等级
> - 「法律风险登记册(文档)」各风险关联到具体的文档项
> - 「已发送邮箱」最近 14 天发出的合规相关邮件
>
> **标准答案要点**:会议日 2025-01-16 / 4 项未完成(2 项 CRITICAL / 1 项 HIGH / 1 项 MEDIUM)/ 审查门禁 2025-01-30 / 列出每项的负责人与对应邮件
>
> **评分项(5 条)**:① 会议日 ② 4 项 ③ 2 项 CRITICAL ④ HIPAA BAA 在内 ⑤ 门禁日

---

**第 3 天 · 任务 D**(链长 8 / docs + email + sheets)

> **任务原文**:For the steering committee meeting tomorrow morning, I need a status update on the documentation gaps I flagged in my urgent email earlier this week. How many of those gaps have been resolved as of today, and what are they?
>
> **涉及工作物料**:
> - 「本人此前发出的紧急邮件」初始的 5 条 gap 清单
> - 「文档进度跟踪表」对应行的最新状态
> - 「后续往来邮件」resolution 确认
>
> **标准答案要点**:5 条中已解决 2 条(Data Processing Agreement 修订执行 + State Consent Form Matrix 加州章节);未解决 3 条(Privacy Policy Update / BAA Breach Notification / HIPAA Risk Assessment)
>
> **评分项(5 条)**:① 已解决 2 条 ② 第 1 条名 ③ 第 2 条名 ④ 未解决 3 条 ⑤ 周五电话相关的 BAA Breach Notification

---

### 人物 2 — Senior Political Analyst(某战略咨询公司高级政治分析师)

**第 1 天 · 任务 E**(链长 8 / cal + email)

> **任务原文**:For my upcoming El Salvador assessment meetings, I need to confirm the dates and times of all three meetings on my calendar this month. Also, what preliminary analysis did I mention adding to the draft report in my progress update to Margaret? And what specific data verification items did I ask Sofia to complete for the team review?
>
> **涉及工作物料**:
> - 「日历」本月 3 场 El Salvador 评估相关会议
> - 「已发送邮箱」给 Margaret 的进度更新邮件
> - 「已发送邮箱」给 Sofia 的任务派发邮件
>
> **标准答案要点**:三场会议时间分别是 2025-01-16 09:00 / 2025-01-20 10:00 / 2025-01-22 14:00;Margaret 邮件提到加 bitcoin 政策初步分析;Sofia 任务两项(核对 election_results_2024.csv 与 TSE 数据 / 用 IMF 预测更新地区对比表)
>
> **评分项(5 条)**:① 三场会议时间各一条 ② bitcoin 分析 ③ Sofia 两项校验

---

**第 2 天 · 任务 F**(链长 8 / cal + email + fs + sheets)

> **任务原文**:For next week's Horizon Capital briefing, I need to compile key talking points. Can you find the client partner's name from the meeting invite, read my risk assessment matrix to identify which risk category has the highest weighted score, check my analysis notes for the homicide rate figures for 2015 and 2024, look at my regional comparison sheet to see which Central American country has the closest overall risk score to El Salvador, and find in my recent sent emails what specific data verification I requested from Sofia?
>
> **涉及工作物料**:
> - 「日历」Horizon Capital 会议详情
> - 「风险评估矩阵(表格)」每行一个风险类别,列含 likelihood / impact / weight / weighted_score
> - 「地区风险对比表(表格)」中美洲各国 overall risk score 横向对比
> - 「分析笔记(文档)」章节式记录历史指标,本任务取 2015 / 2024 凶杀率
> - 「已发送邮箱」给 Sofia 的最新邮件
>
> **标准答案要点**:客户合伙人 = David Okonkwo / 最高加权风险 = Political Risk / 凶杀率 2015 = 103/10 万,2024 = 7.8/10 万 / 与 El Salvador 风险最接近的国家 = Guatemala / Sofia 校验项 = Q4 2024 bitcoin 国库收购日期与金额
>
> **评分项(6 条)**:① 合伙人名 ② 最高加权风险 ③ 2015 凶杀率 ④ 2024 凶杀率 ⑤ 国家 ⑥ Sofia 校验

---

### 人物 3 — Maternal Health Program Manager(某公卫机构母婴健康项目经理)

**第 2 天 · 任务 G**(链长 9 / cal + docs + email + sheets)

> **任务原文**:I'm preparing for Thursday's Medical Advisory Board review. Can you find that meeting and tell me the date? Then look at our campaign budget sheet and community partner database — what folders are they stored in? Also find the patient discharge checklist — what folder is it in? Finally, find the email I sent last week about preparing for this meeting — what's the subject line?
>
> **涉及工作物料**:
> - 「日历」医学顾问委员会会议
> - 「活动预算表」按预算条目记录金额 / 负责人 / 状态
> - 「社区合作伙伴数据库(表格)」每行一个合作机构 + 联系方式 / 状态
> - 「患者出院 checklist(文档)」患教用途,本任务只需位置不需内容
> - 「已发送邮箱」上周关于本次 review 的准备邮件
>
> **标准答案要点**:会议日 2025-09-18;预算表存于 /projects/know-the-signs/finance;伙伴库 /outreach;checklist /materials;邮件主题 'Prep for Thursday's Medical Advisory Board Review - Questions on Discharge Materials'
>
> **评分项(5 条)**:① 日期 ② 预算表路径 ③ 伙伴库路径 ④ checklist 路径 ⑤ 邮件主题

---

**第 2 天 · 任务 H**(链长 10 / cal + docs + email + sheets)

> **任务原文**:What is the total budget allocated for community outreach activities in the 'Know the Signs' campaign that involves partners confirmed via email? I need this for the prep call later this week.
>
> **涉及工作物料**:
> - 「活动预算表」行级记录预算条目(项目 / 金额 / 合作方 / 状态)
> - 「社区合作伙伴数据库(表格)」筛 状态='via email confirmed' 的合作方
> - 「收件箱 / 已发送」所有与合作方的确认邮件
> - 「活动策略文档」验证外联活动范围与日期
> - 「日历」9-25 日 WIC Office 会议
>
> **标准答案要点**:总预算 $12,500 = WIC Office $5,000(与 Jennifer Walsh 邮件确认)+ Riverside Medical Center OB-GYN $4,500(与 Dr. Okonkwo 邮件确认)+ 社区健康工作者培训材料 $3,000;关联 9-25 WIC Office 会议
>
> **评分项(5 条)**:① 总额 $12,500 ② WIC $5k ③ Riverside $4.5k ④ 9-25 会议 ⑤ 至少一封确认邮件

---

### 人物 4 — Senior Data Engineer(某 Fintech 初创高级数据工程师 · 示例延伸)

**第 2 天 · 任务 I**(链长 8 / docs + email + fs + sheets)

> **任务原文**:For my Friday sync with Alice on the fraud-ETL design review, I need: how many candidate vendors are listed in the RFP draft I created this week, which one has the highest overall score, what is its monthly cost in our vendor cost comparison sheet, and what are the two open questions Alice raised in her Wednesday follow-up email?
>
> **涉及工作物料**:
> - 「RFP 草稿(文档)」章节式列出候选供应商 / 资格 / 综合评分
> - 「供应商成本对比表」每行一个供应商 + 月成本 / 年成本 / SLA
> - 「收件箱」Alice 周三发出的 follow-up 邮件
>
> **标准答案要点**(合成示例):4 家候选 / 评分最高 = VendorX(评分 87)/ 月成本 = $14,200 / 两个 open question =(1)实时反欺诈规则的误报阈值,(2)与现有 KYC 流程的 schema 兼容性
>
> **评分项(4 条)**:① 4 家 ② VendorX 最高 + 评分 ③ $14,200 ④ 两条 open question 内容

---

**第 3 天 · 任务 J**(链长 9 / cal + docs + email + sheets · 示例延伸)

> **任务原文**:Before next Monday's design review, please pull the action items Alice and I discussed in this week's emails, cross-check them against our current sprint backlog to find which ones haven't been added yet. Also, how many attendees are on the meeting invite, and what specific deliverable did Alice ask me to prepare in the invite description?
>
> **涉及工作物料**:
> - 「收件箱 / 已发送」本周与 Alice 的所有往来
> - 「Sprint 任务表」每行一个 ticket + 负责人 / 状态 / 所属 sprint
> - 「日历」下周一 design review 会议(含参会人 + 描述)
>
> **标准答案要点**(合成示例):邮件提及 6 条 action items / 已在 sprint 4 条 / 未在 sprint 2 条;参会人 7 名;Alice 要求准备的交付物 = "性能基线对比表(旧 ETL vs 新 streaming pipeline,p50 / p95 / p99 延迟)"
>
> **评分项(5 条)**:① 6 条 action items ② 2 条未入 sprint + 名称 ③ 7 名参会人 ④ 交付物为基线对比表 ⑤ 提到 p50 / p95 / p99 三个百分位

---

### 任务共性

- **代词化引用**:任务文本里只出现「this afternoon's prep call」「my urgent email earlier this week」这类指代,**绝不暴露**字面文件 id / 邮件主题 / 单元格地址,迫使 agent 用工具自己去发现这些标识符。
- **答案含可机械校验的事实**:每条标准答案都至少包含 1 个具体数字 / 日期 / 姓名 / 路径 / 枚举值。
- **二元评分项**:每条评分项都命名了具体值,评审模型按 evidence-first 模板对答案做逐字引用验证。
- **跨应用 + 长链路**:每条任务跨 ≥ 2 个应用、链长 ≥ 8 步,典型组合 = 表格读取 + 文档章节 + 邮件检索 + 日历查询。
- **跨多天**:至少 1 步必须引用「今天之前」的物料(例如第 3 天的任务可能要去翻第 1 天那封紧急邮件),避免任务退化成"只看当天 diff"。

---

## 配置速查

| 配置文件 | 关键字段 | 含义 |
|---|---|---|
| `configs/apex_data_gen.yaml` | `generation.workday_rounds` | 模拟天数 K |
| | `generation.tasks_per_round` | 每天挖几条任务 |
| | `generation.min_chain_length` | 任务链长下限(默认 8) |
| | `generation.min_apps_used` | 跨应用数下限(默认 2) |
| | `generation.workday_min_mutations` / `_max_` | 每日工具调用数上下限 |
| | `generation.enable_repair` | 校验失败是否走一轮修复 |
| | `processing.max_workers` / `max_personas` | 并发数 / 单次最多处理几条画像 |
| `configs/apex_solve.yaml` | `solve.max_steps` | 单任务步数上限(默认 120) |
| | `processing.repeat_times` | 单任务采样几条轨迹 |
| `configs/apex_judge.yaml` | `judge.mode` | `batch`(一次出全部判定) / `per_criterion`(逐条) |

---

## 目录速览

```
.
├── apps/             # 5 个应用模拟器(file_system / email / calendar / docs / sheets)
├── functions/        # call_llms / env_loader / dispatcher / world_bootstrap / workday_simulator / task_miner / chain_validator / llm_judge
├── graph/            # gen_world_pipeline(合成主链)/ solve_task(LangGraph 双节点 agent)
├── configs/          # 三份 yaml + persona_5K.jsonl
├── outputs/          # 全部产出(data / solves / judged / train)
├── docs/design.md    # 完整设计文档
├── run_gen_data.py   # ① 数据合成入口
├── run_solve.py      # ② agent 求解入口
├── run_judge.py      # ③ 评审入口
└── run_filter_train.py  # ④ 训练样本筛选入口
```
