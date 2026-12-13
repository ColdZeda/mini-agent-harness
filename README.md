# mini-agent-harness

从零实现的最小可用 Agent：**LLM + 一个 while 循环 + 6 个工具**。不依赖任何 agent 框架。

- 源码 `agent_harness/` 约 2200 行、23 个文件；测试约 1900 行、185 个用例，跑测试不需要 API key
- 动作协议走 OpenAI 兼容的**原生 function calling**，已在 DeepSeek 上实测通过
- session 落盘为 JSON，一窗口一文件；context 超长时做截断压缩

另两份提交物：[`docs/AI_PROMPT.md`](docs/AI_PROMPT.md)（AI Prompt 与使用记录）、
[`docs/PROBLEM_SOLVING.md`](docs/PROBLEM_SOLVING.md)（问题解决记录）。
架构设计题 5 篇在 [`docs/ARCHITECTURE_ANSWERS.md`](docs/ARCHITECTURE_ANSWERS.md)。

---

## 运行方式

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env      # 然后填 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
python -m agent_harness --session w1
```

`.env` 已被 `.gitignore` 挡住，不会进仓库。配置项与 `.env.example` 一一对应：

| 变量 | 含义 |
|---|---|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | 任意 OpenAI 兼容端点 |
| `AGENT_MAX_TURNS` | 一次 run 最多几轮 LLM 往返（默认 8） |
| `AGENT_MAX_HISTORY` | 历史超过几条开始压缩（默认 40） |
| `AGENT_SESSION_DIR` | session 存放目录（默认 `.sessions`） |
| `AGENT_REQUEST_TIMEOUT` | 单次请求超时秒数（`.env.example` 里给 30，完全不设时兜底 60） |

跑测试（不需要 key，也不联网）：

```powershell
pytest
```

交互命令：`/new` 开新窗口、`/switch <id>` 切到已有窗口、`/list` 列窗口、`/trace` 看上一轮的 trace、`/exit` 退出。

### 一次真实的运行

```
[w1] > 帮我记一条待办：给客户回邮件
已记好：**#1 给客户回邮件** ✅
[工具调用 1 次（失败 0），累计 2.4ms，loop 4 步]

[w1] > 再记一条：周五交周报
已添加：**#2 周五交周报** ✅
当前清单：
1. 给客户回邮件
2. 周五交周报
```

关掉程序、重开同一个窗口，对话和待办都还在；换一个 `--session w2` 则对话和待办完全独立。
追问也不一定调工具——「我刚才让你算的那个式子等于多少」会直接答，`工具调用 0 次`、`loop 2 步`。

### 换个窗口，它还认得你

唯一的例外是**长期记忆**（`memory.py`）：它跟着用户走，不跟着窗口走。

还是在 `w1` 里，让它记两件关于你的事：

```
[w1] > 帮我记一下，我住在广州，平时做后端开发
已经记下两件事：

- 🏙️ 你住在**广州**
- 💻 你平时做**后端开发**

以后聊到相关话题时，我会记得这些背景。还有什么要补充的吗？
[工具调用 2 次（失败 0），累计 8.8ms，loop 5 步]
```

这两次 `remember` 落在 `.sessions/data/memory.json` 里，和 session 文件同目录、但不在任何一个窗口的历史里。

然后 `--session w2`。这个窗口此前的历史只有两句待办，一个字没提过住址和工作：

```
[w2] > 我住在哪个城市？
你住在**广州**。

需要我帮你查一下广州的天气吗？
[工具调用 0 次（失败 0），累计 0.0ms，loop 2 步]

[w2] > 我平时做什么工作？
你做**后端开发**工作。

需要我记住更多具体信息吗？比如你主要负责的语言/技术栈、所在项目，这样后面回答能更贴合你的情况。
[工具调用 0 次（失败 0），累计 0.0ms，loop 2 步]
```

`工具调用 0 次` 是关键：这两条事实不是现场查出来的，是召回后拼进 system prompt 的
（机制见下面「memory 的召回时机与放置方式」）。

问法也不必跟记下的原句一致。再开一个从没提过住址的窗口 `w3`：

```
[w3] > 你记得我住在那里吗
记得，你住在广州。

需要我帮你查一下广州现在的天气，或者做点别的吗？
[工具调用 0 次（失败 0），累计 0.0ms，loop 2 步]

[w3] > 我平时都是干什么工作的
你平时做后端开发工作。

我这边记的只有这一条大概信息，没有更具体的细节（比如主用语言、技术栈、在做的项目）。如果你想让我记住更细的，可以告诉我。
[工具调用 0 次（失败 0），累计 0.0ms，loop 2 步]
```

「你记得我住在那里吗」和记忆里存的「用户住在广州」只共用一个「住在」，
「我平时都是干什么工作的」和「用户平时做后端开发工作」只共用「平时」「工作」。
2-gram 打分有这么点重叠就够了，不需要分词库。

同一件事说第二遍本该只留一条，但 `MemoryStore.add` 的判重是**字符串全等**——
差一个句号就算两条。这是已知的小坑，记在 [`docs/PROBLEM_SOLVING.md`](docs/PROBLEM_SOLVING.md)
第三节，暂不修。

---

## 系统设计

### 分层

| 层 | 文件 | 职责 |
|---|---|---|
| 入口 | `__main__.py` / `cli.py` | 交互循环、命令、装配依赖 |
| **决策层** | `runtime.py` | **唯一的决策点**：直接回复还是调工具、继续还是收尾 |
| | `context.py` | 这一轮发给模型什么 + 超长时压缩 |
| | `session.py` | session 隔离与 JSON 原子写 |
| | `trace.py` | 记录工具调用与 loop 步骤 |
| | `protocol.py` | 内部数据结构：`Message` / `ToolCall` / `Role` / `StopReason` |
| 工具层 | `tools/base.py` / `registry.py` | 工具定义（name + description + pydantic schema）、注册与分发 |
| | 6 个工具文件 | `calculator` `search` `todo` `weather` `read_docs` `remember` |
| LLM 层 | `llm/client.py` | OpenAI 兼容请求 + 重试，只拆 SDK 包裹 |
| | `llm/parser.py` | 原始响应 → `ParsedResponse`，只搬字段不做判断 |
| 长期记忆 | `memory.py` | 跨 session 的记忆存取与关键词召回 |

依赖只朝下，没有反向依赖：`runtime` 认识所有下层，下层之间互不认识。
`protocol` 是公共词汇表，谁都可以依赖它。

### 一次 run 的调用链

```
cli → runtime.run(session, input)
        ├─ session.append(user 消息)
        ├─ context.compress()          ← 超阈值先瘦身
        ├─ memory.recall(query)        ← 召回长期记忆
        └─ 循环 trace.max_turns 次：
             ├─ context.build()  →  messages + registry.to_wire() → tools
             ├─ llm.complete()   →  RawCompletion
             ├─ parser.parse()   →  ParsedResponse
             ├─ session.append(assistant 消息)   ← 必须在判断之前
             ├─ 没有 tool_calls → 收尾，返回答案
             └─ 有 tool_calls   → registry.dispatch() 逐个执行
                                  → session.append(tool 消息)
        └─ store.save(session)
```

题面的四步循环就落在这个 while 上：Step 1 是 `append(user)`，Step 2 是「有没有 `tool_calls`」，
Step 3 是 `dispatch`，Step 4 是那个循环本身。

### 四条处于分叉口的设计决策

| 问题 | 选择 | 为什么不选另一条 |
|---|---|---|
| 动作协议 | **原生 function calling** | 文本协议要从自由文本里抠 JSON，容错一路传染到主循环 |
| 持久化 | **一个 session 一个 JSON 文件** | 够用、可读、好测；不值得为笔试引入数据库 |
| 工具怎么知道当前窗口 | **`ctx` 注入，`session_id` 不进参数 schema** | 参数对模型可见，模型就能填错甚至填别的窗口——窗口隔离不能靠模型自觉 |
| context 过长 | **截断，保留最近 N 条 + 一条规则化的省略说明** | 摘要要额外调一次模型，成本和失败面都大；题面只要求基础压缩 |

截断有个硬约束：切点不能落在「一条 assistant 带 `tool_calls`」和它对应的 `tool` 结果之间，
否则下一轮请求直接 400。`context._safe_cut` 负责把切点往前挪到安全位置。

### 工具调用出错：三层防线

工具执行永远不抛异常到主循环，错误一律变成一条 `tool` 消息回给模型，让它自己改：

| 层 | 情况 | 处理 |
|---|---|---|
| 1 | 模型给的参数不是合法 JSON | 不碰工具，直接回「参数不是合法 JSON，请重新输出」 |
| 2 | 工具主动抛 `ToolError`（未知工具、参数校验失败、超时） | 回错误文本 |
| 3 | 工具里任何意外异常 | 回 `异常类型: 消息` |

这是 agent 和「调 RPC」的本质区别：RPC 把错误码返回给调用方，agent 把错误喂给模型。

### 目录结构

```
mini-agent-harness/
├── agent_harness/            源码
│   ├── runtime.py            主循环（唯一的决策点）
│   ├── protocol.py           Message / ToolCall / Role / StopReason / ParsedResponse
│   ├── context.py            拼装 messages、轮次上限、截断压缩
│   ├── session.py            session 隔离与 JSON 原子写
│   ├── trace.py              工具调用与 loop 步骤记录
│   ├── memory.py             长期记忆：关键词召回
│   ├── config.py             环境变量配置
│   ├── cli.py                交互入口
│   ├── __main__.py           python -m agent_harness
│   ├── llm/                  client.py（请求 + 重试） / parser.py（响应解析）
│   └── tools/                base / registry / builtin + 6 个工具
├── tests/                    185 个用例，FakeLLM + 临时目录，不联网
├── docs/
│   ├── AI_PROMPT.md          AI Prompt 与使用记录
│   ├── PROBLEM_SOLVING.md    问题解决记录
│   └── ARCHITECTURE_ANSWERS.md  架构设计题（5 篇）
├── AGENT.md                  开发协作约定
├── requirements.txt / pyproject.toml / .env.example
```

### 已知限制

写完就知道哪里有天花板，比假装完整更可信：

1. **工具超时只放弃等待，不取消执行** —— Python 杀不掉线程。超时后工具线程仍在后台跑完，
   可能继续写文件。接真正的网络工具时要改成异步任务模型。
2. **压缩只保留最近窗口，不累积历史摘要** —— 几百轮的长对话需要分层摘要，这里只做基础压缩。
3. **`additionalProperties: false` 只是给模型的提示，接口并不强制** —— 没开 `strict: true`，
   真正的拦截靠 `Tool.execute` 里的显式拒绝，两处成对缺一不可。
4. **`/trace` 的 step 级耗时对工具步骤记为 0** —— 真实耗时在 `tool_calls[].elapsed_ms` 里。
5. **记忆去重靠字符串全等** —— 同一件事两次措辞差一个句号，就会存成两条；召回时两条一起进 system prompt。

---

## memory 的召回时机与放置方式

这里说的是**跨 session 的长期记忆**（`memory.py`），不是当前对话的历史（那是 `session.py`）。
区别：历史跟着窗口走，记忆跟着用户走。上面「换个窗口，它还认得你」那两条回答就是这一节的实际效果。

### 什么时候召回

**每轮 run 的开头，用户消息已经进 session、但 `context.build()` 还没执行之前。**

```python
session.append(Message.user(user_input))
compressed = self._maybe_compress(session, tracer)
memory = self._recall_memory(session, user_input, tracer)   # ← 这里
```

选这个时机的原因：召回要用**本轮的真实输入**当 query。放在上一轮结尾，query 就是上一轮的话题；
放在 `build` 之后，则塞不进这一轮的 system prompt。

### 召回什么、怎么排

按关键词打分，取前 3 条：

1. 英文/数字按词切（长度 ≥2）；**中文按 2-gram 切**，不依赖分词库——否则「周报」被切成「周」「报」就丢了意义
2. 记忆的 `text` 和 `tags` 一起参与，和 query 的词集求交集，交集大小就是分数
3. 分数为 0 的一律不要——宁可召回空，也不塞无关内容

### 放在哪

**拼进 system prompt，不是塞成一条 user 消息。**

```
system:
  你是一个能调用工具的助手。……（默认 system prompt）

  ## 关于用户的既有记忆
  - 用户喜欢简短回答
  - 用户在准备一个 agent 相关的项目
```

理由是记忆属于「关于用户和过往的既有事实」，是系统设定的一部分。塞成 user 消息会跟本轮真实输入
混在一起，模型容易把旧事实当成本轮的新要求；而 system 里的内容和接口要求的历史顺序也不冲突。

### 什么时候写入

不是 runtime 自动写，而是模型自己判断后调 `remember` 工具写一条。写入的粒度由模型控制，
runtime 只负责在下一轮的召回。

### 边界

| | 说明 |
|---|---|
| 当前实现 | 关键词 + 2-gram 打分，无向量、无时间衰减、无容量上限 |
| 记忆与本轮说法冲突 | 本轮 session 里的显式陈述优先——靠 prompt 约定，且召回内容只标「既有记忆」，不标「用户要求」 |
| 召回失败 | 不中断 run，记一条 trace 就继续（否则「写得进去、永远召不回」会没人发现） |
| 召回空 | 正常情况，不加「没有相关记忆」的占位文本，避免污染 system |

需要更强时，换掉 `MemoryStore.recall` 的实现即可——`runtime` 只依赖「给一个 query，还一段文本」这个形状。
