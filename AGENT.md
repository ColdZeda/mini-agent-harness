# AGENT.md

> 给 AI 的第一页：**新会话先读完本文件再动代码。**
> 分工与进度看第 4 节；红线看第 2 节；给你的规矩看第 7 节。
> 本文档只可读，不可再增删改

---

## 1. 这是什么

用 Python 从零实现一个**最小可用 Agent**（笔试题的 vibe coding 部分）。

**核心 Agent Runtime 由我手写**（AI 只讲机制和 review）；
**外围模块由 AI 写**，我读懂后验收。

| 交付物 | 位置 |
|---|---|
| 代码 | `agent_harness/`，入口 `python -m agent_harness` |
| 测试 | `tests/`，`pytest -q` 全绿，且不需要 API key |
| README 三节 | `README.md`：运行方式 / 系统设计 / memory 的召回时机与放置方式 |
| AI 使用记录(我向你的对话，我用你做了什么事情等。简略记录即可) | `AI_LOG.md` |
| 架构设计题 5 篇 | `docs/architecture.md`（每模块选 1 题） |不用你写，待会我自己填写

**为什么做这个版本**（我自己的取舍，AI 不要改）：

<!-- TODO：我补 2-3 句。要点是：我读过一版 23 个文件的参考实现，知道它怎么运转；
     但面试会一行行问，所以按 14 项重写，核心 8 个文件我自己敲。 -->

---

## 2. 红线（违反即废）

- **绝不出现 LLM API key**：只从环境变量读，`.env` 被 `.gitignore` 挡住。
- **不用任何 agent 框架**：langgraph / openhands / openclaw / langchain AgentExecutor / autogen 一律不用。
  判据：**删掉那个库，agent 还敢转 → 可以用；不敢转 → 不能用。**
- **不复制任何现成实现的代码**：可以看设计思路，代码必须自己敲。
- **测试不 mock 被测逻辑**：只允许 fake LLM（脚本化响应）和 mock 外部网络。
- 不提交 `__pycache__` / `.venv` / `*.db` / `.sessions/` / `.env`。

---

## 3. 已定决策（我自己的决定，别推翻）

| 决策 | 选择 | 为什么 |
|---|---|---|
| 动作协议 | **原生 function calling** | 走 OpenAI 兼容接口，`tool_calls` 是接口自带能力；解析确定，不靠模型守格式。文本协议要自己从自由文本抠 JSON，容错会一路传染到 loop |
| 持久化 | **JSON 文件**（一 session 一文件） | 够用、可读、好测；不引入数据库 |
| context 压缩 | **截断**（丢最早，保留最近 N 条） | 题面只要基础压缩；摘要要额外调一次模型，成本和失败面都大 |
| 工具的会话上下文 | **`execute` 多传 `ctx`**，`session_id` 不进参数 schema | session 归属是安全边界。放进参数，模型就可能填错甚至填别的窗口，隔离被破坏；放进 `ctx` 后模型看不见也伪造不了 |

---

## 4. 文件分工与进度

**「我」= 不许给完整代码**，只讲：它在链上哪一步、三个最容易写错的点、怎么验收。我贴代码后你只 review。
**「AI」= 你写**，但一次只写一个，写完停下等我验收。

| # | 文件 | 约行数 | 谁写 | 状态 |
|---|---|---:|---|---|
| 1 | `agent_harness/protocol.py` | 111 | 我 | ☐ |
| 2 | `agent_harness/trace.py` | 86 | 我 | ☐ |
| 3 | `agent_harness/llm/base.py` | 30 | 我 | ☐ |
| 4 | `agent_harness/tools/base.py` | 66 | 我 | ☐ |
| 5 | `agent_harness/tools/registry.py` | 75 | 我 | ☐ |
| 6 | `agent_harness/llm/parser.py` | 28 | 我 | ☐ |
| 7 | `agent_harness/context.py` | 99 | 我 | ☐ |
| 8 | `agent_harness/session.py` | 115 | 我 | ☐ |
| 9 | `agent_harness/runtime.py` | 216 | 我 | ☐ |
| 10 | `agent_harness/llm/client.py` | 97 | AI | ☐ |
| 11 | `agent_harness/tools/builtin.py` + 4 个工具 | 336 | AI | ☐ |
| 12 | `agent_harness/memory.py` | 94 | AI | ☐ |
| 13 | `agent_harness/config.py` | 46 | AI | ☐ |
| 14 | `agent_harness/cli.py` | 118 | AI | ☐ |
| 15 | `tests/` | ~600 | AI | ☐ |

**合计：我写 9 个文件约 826 行（骨架那一半），AI 写约 1291 行（外围 + 测试）。**

### 第 3 行 `llm/base.py` 是专门加的，为了解开一个结

它只有三个东西，约 30 行，零项目内依赖：

- `RawCompletion`（dataclass）：供应商返回的原始内容，未解析
- `LLMClient`（Protocol）：runtime 依赖的最小接口，只有一个 `complete(messages, tools) -> RawCompletion`
- `LLMError`（Exception）：LLM 调用失败

**接口放 base，实现放 client。** 于是：

- `runtime.py` 只从 `llm.base` 取 `LLMClient` / `LLMError`
- `parser.py` 只从 `llm.base` 取 `RawCompletion`
- **`client.py` 一行都没有时，9 个核心文件也能全部 import 通过**

### 写入顺序（严格按这个走，别跳）

```
1 protocol.py → 2 trace.py → 3 llm/base.py → 4 tools/base.py → 5 tools/registry.py
→ 6 llm/parser.py → 7 context.py → 8 session.py → 9 runtime.py
```

原则：**先写"无依赖的词汇"（1-3），再写"用词汇的人"（4-8），最后写"把所有人串起来的人"（9）。**

每写完一个，立刻跑一次对应的 `python -c "from ... import ..."`，**别等全写完再跑**。

### 目标目录结构（照这个建，别自己加文件）

```
mini-agent-harness/
├── AGENT.md                     本文档（只读）
├── README.md                    运行方式 / 系统设计 / memory 召回时机与放置
├── AI_LOG.md                    AI 使用记录
├── requirements.txt             openai / pydantic / python-dotenv / pytest
├── pyproject.toml               只放 pytest 配置（依赖以 requirements 为准）
├── .env.example                 只有变量名，绝不写真实 key
├── .gitignore                   .env / .venv / __pycache__ / .sessions / *.db
├── docs/
│   └── architecture.md          架构题 5 篇（我自己填，AI 不写）
├── agent_harness/               源码
│   ├── __init__.py              包标记（可空）
│   ├── __main__.py              入口：转调 cli.main
│   ├── protocol.py          ★ 我  Message / ToolCall / Role / StopReason / ParsedResponse
│   ├── trace.py             ★ 我  Tracer：工具调用 + loop 步骤
│   ├── context.py           ★ 我  build / 轮次上限 / 截断压缩
│   ├── session.py           ★ 我  Session + SessionStore（原子写 + id 白名单）
│   ├── runtime.py           ★ 我  主循环（四步 + 三层错误防线）
│   ├── memory.py              AI  长期记忆：关键词召回
│   ├── config.py              AI  环境变量配置
│   ├── cli.py                 AI  交互入口（/new /switch /list /trace）
│   ├── llm/
│   │   ├── __init__.py          导出 base + parser（client 那行等批 2 再加）
│   │   ├── base.py          ★ 我  RawCompletion / LLMClient / LLMError
│   │   ├── parser.py        ★ 我  parse_completion（坏 JSON 不抛，只标记）
│   │   └── client.py          AI  OpenAI 兼容客户端（重试 + 拆 SDK 包裹）
│   └── tools/
│       ├── __init__.py          导出 base + registry（builtin 那行等批 2 再加）
│       ├── base.py          ★ 我  Tool / ToolContext / ToolError
│       ├── registry.py      ★ 我  注册 / 导出 schema / 按名分发 / 超时
│       ├── builtin.py         AI  组装 4 个工具
│       ├── calculator.py      AI  四则运算（ast 白名单，禁 eval）
│       ├── todo.py            AI  待办（按 ctx.session_id 隔离）
│       ├── weather.py         AI  mock 天气
│       └── remember.py        AI  写一条长期记忆
└── tests/                       AI  pytest，全绿且不需要 API key
    └── conftest.py              FakeLLM + 临时 session 目录
```

**★ = 我手写，AI 不许给完整代码。**

### 三个阶段坑（提前说清，别到时候炸）

1. `llm/__init__.py` 在 `client.py` 存在之前**不要**导出 `OpenAICompatibleClient`，
   否则 `import agent_harness.llm.base` 会被连带炸掉（导包会先跑 `__init__.py`）。
2. `tools/__init__.py` 同理：先不要导出 `build_default_registry`。
3. 我的阶段 `python -m agent_harness` 跑不起来（`cli.py` 还没写）——
   验收一律用 `python -c "from ... import ..."`。

---

## 5. 代码约定

- Python 3.10+，**全量类型注解**。
- 数据类优先 `dataclass`；**工具参数 schema 用 `pydantic`**（因为它同时要生成 JSON Schema 和做校验，一份定义两处用）。
- 每个工具三件套：`name` / `description` / 参数 schema；注册进 registry 才对模型可见。
- **每次工具调用必须落 trace**：名称、参数、耗时、结果、错误。
- 一次功能一次 commit；`AI_LOG.md` 同步更新。
- 新增依赖写进 `requirements.txt`，并说明理由。

---

## 6. 命令

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # 填自己的 key；.env 不会被提交
python -m agent_harness       # 交互式跑起来
pytest -q                     # 跑测试
```

---

## 7. 给 AI 的规矩

1. **第 4 节标「我」的 8 个文件：不要给完整代码。**
   只回答三件事：①它在整条链上的哪一步（谁调它、它调谁）②三个最容易写错的点（写错会出什么事）③怎么验收。
   我贴代码后你**只 review**：指出问题，不许重写、不许"顺手优化"。

2. **标「AI」的文件：你写，但一次只写一个**，写完停下等我验收。
   写之前**先读第 4 节里已完成的文件**，按**实际签名**写，不要凭想象编接口。

3. **不要主动改我没让你动的文件。**

4. 拿不准的设计：给两个方案 + 取舍，**等我拍板**，别替我选。

5. 每次产出后，用一句话说清**这个文件的边界**：谁调它、它不做什么。
