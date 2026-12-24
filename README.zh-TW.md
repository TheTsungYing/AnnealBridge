# AnnealBridge

[![CI](https://github.com/TheTsungYing/AnnealBridge/actions/workflows/ci.yml/badge.svg)](https://github.com/TheTsungYing/AnnealBridge/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/annealbridge.svg)](https://pypi.org/project/annealbridge/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | 繁體中文

**給 AI agent 使用的組合最佳化中介軟體。** agent 用結構化 JSON 描述
「要最佳化什麼」；AnnealBridge 決定「怎麼編碼與求解」，把每個答案拿回原始
問題重新檢查，再透過 [MCP](https://modelcontextprotocol.io)、CLI 或純 Python
回傳排名過、已驗證的解。

```mermaid
flowchart LR
    U[自然語言] --> A[AI agent]
    A -->|OptimizationProblem JSON<br/>只有 variables · objective · constraints| B
    subgraph B[AnnealBridge]
        direction LR
        V[驗證] --> C[編譯<br/>BQM / CQM] --> S[求解<br/>本地或遠端] --> R[對照原始問題<br/>重新驗證] --> K[排名]
    end
    B -->|SolveResult<br/>排名過、已驗證的解| A
    A --> N[自然語言答案]
```

## 可以拿來做什麼

不懂最佳化也能使用。以下頁面用日常用語說明該準備什麼、可以直接貼給 AI 助理的
需求，以及會得到什麼：

- [排班表](docs/scenarios/shift-scheduling.zh-TW.md)：誰上哪一班，兼顧休息規則
  與休假願望，並附上實測過的班表大小。
- [製造排程](docs/scenarios/factory-scheduling.zh-TW.md)：哪張訂單在什麼時候用
  哪台機器，工序依先後順序排好。

## 快速開始

```bash
pip install annealbridge
```

一個 0/1 背包問題：四個物品、容量 10、價值最大化。不需要任何檔案。

```python
from annealbridge import OptimizationProblem, OptimizationService

problem = OptimizationProblem.model_validate({
    "version": "1.0",
    "name": "knapsack",
    "variables": [{"name": n, "type": "binary"} for n in ["a", "b", "c", "d"]],
    "objective": {"direction": "maximize", "linear_terms": [
        {"variable": "a", "coefficient": 10}, {"variable": "b", "coefficient": 8},
        {"variable": "c", "coefficient": 7}, {"variable": "d", "coefficient": 6}]},
    "constraints": [{"id": "capacity", "type": "hard", "operator": "<=", "rhs": 10, "terms": [
        {"variable": "a", "coefficient": 6}, {"variable": "b", "coefficient": 5},
        {"variable": "c", "coefficient": 4}, {"variable": "d", "coefficient": 3}]}],
})

result = OptimizationService().solve(problem)
print(result.status)                        # success
print(result.solutions[0].variables)        # {'a': 1, 'b': 0, 'c': 1, 'd': 0}
print(result.solutions[0].objective_value)  # 17.0
```

問題本身的失敗（無效、不可行等）一律以結果回傳，不會丟出例外：
`result.status` 會是 `success`、`infeasible`、`invalid_problem`、
`resource_limit_exceeded`、`backend_unavailable`、`configuration_error` 或
`solver_error` 其中之一。見 [docs/output-format.md](docs/output-format.md)。

可選的 extras：

```bash
pip install "annealbridge[mcp]"       # + MCP server (annealbridge-mcp)
pip install "annealbridge[dwave]"     # + D-Wave cloud backends
pip install "annealbridge[all]"       # everything
pip install "annealbridge[gpu]"       # + PyTorch，讓 simulated_bifurcation 跑 CUDA
```

`[gpu]` 刻意**不**包含在 `[all]` 裡：PyTorch 體積很大，而且 Windows 上 PyPI
提供的是 CPU-only 版本，要真的用 GPU 必須先從 PyTorch 官方 index 安裝 CUDA 版
`torch` 再裝 extra — 見 [docs/backends.md](docs/backends.md#running-it-on-a-gpu)。

## 從 AI agent 使用（MCP）

裝好 [uv](https://docs.astral.sh/uv/) 之後，把 server 加進
`claude_desktop_config.json`（或你的 host 對應的設定檔），然後重新啟動
host；Claude Desktop、Claude Code 與 Codex 的設定檔位置見
[docs/mcp.md](docs/mcp.md#claude-desktop-stdio)。第一次啟動時 `uvx` 會把套件
抓進它自己的快取環境；這次下載包含 numpy、dimod、dwave-samplers 等，可能要
數十秒，久到 host 的啟動逾時會把 server 顯示成 disconnected。建議先在終端機跑一次：

```bash
uvx --from "annealbridge[mcp]" annealbridge-mcp --version
```

它會把環境準備好並印出版本；之後 host 啟動就只會用這份快取。

```json
{
  "mcpServers": {
    "annealbridge": {
      "command": "uvx",
      "args": ["--from", "annealbridge[mcp]", "annealbridge-mcp"]
    }
  }
}
```

Claude Code 一行就能註冊：

```bash
claude mcp add annealbridge -- uvx --from "annealbridge[mcp]" annealbridge-mcp
```

之後最佳化就是一段普通的聊天：

> **你：** 我最多能背 10 公斤。物品 A 價值 10、重 6，B 價值 8、重 5，C 價值
> 7、重 4，D 價值 6、重 3。我該帶哪些？

在回覆背後，agent 把這個要求寫成問題 JSON，然後呼叫 `solve_optimization`。
拿回來的每個解都對照原始限制式重新驗證過；在窮舉的 `exact` backend 上會帶著
`optimality_proven: true`。JSON 不合法時結果會是 `invalid_problem`，帶著每一
個錯誤與各自的修正建議，agent 改好之後再送一次。要用遠端 backend，或問題很
大的時候，agent 會先呼叫 `validate_optimization_problem`，這樣寫錯不會花到任
何費用；需要 backend 清單或完整 schema 時才呼叫
`get_optimization_capabilities`。

> **Agent：** 帶 A 和 C：價值 17，剛好 10 公斤。次佳是 A 加 D（16，9 公斤）
> 與 B 加 C（15，9 公斤）。這是已證明的最佳解。

措辭是 agent 的，數字來自工具結果。另一個工具 `recommend_backend` 會針對
問題把 backend 排名，僅供參考；若你沒有指名 backend，server instructions 會
要求 agent 直接使用排名第一且可用的本機 backend，並在答案中說明用了哪一個、
為什麼；只有要動用會花額度的遠端 backend，或你要求比較時，才會先詢問你。

如果你的 host 會在輸入選單列出 prompts，其中四個──`pick_subset`、`assign`、
`schedule_shifts` 與 `schedule_jobs`──各自帶著 agent 把你自己的句子寫成一種
日常請求類型的問題文件，再由它求解。server 同時提供 resources：
`annealbridge://examples/` 底下的九個範例文件、`annealbridge://schema` 的完整
問題 schema，以及 `annealbridge://guide` 的建模指引，agent 可以直接讀完整範例、
schema 或撰寫文件的規則，不必用猜的。

**它不適合什麼。** AnnealBridge 不處理連續（實數）變數、非線性目標函式或非
線性限制式。只有 `exact` 能證明一個答案是最佳解、或證明不存在可行解，而且它
編譯後的變數（含 slack bits）預設上限 24 個；其他本機 backend
（`simulated_annealing`、`tabu`、`simulated_bifurcation`）都是啟發式，找到的
最好答案未必是最佳解。見下方的
[求解器 backend](#求解器-backend) 表與 [docs/limitations.md](docs/limitations.md)。

任何支援 stdio 的 MCP host 用法都相同，另外
也有 streamable-http transport；`pipx` 或用 pip 安裝後以絕對路徑指定的
server 都可以取代 `uvx`。`uvx` 會沿用第一次解析出來的環境，因此既有安裝要先
`uv cache clean annealbridge` 再重啟 host 才會換到新版；見
[docs/mcp.md](docs/mcp.md)。

## 從命令列使用

先把[下方的問題 JSON](#問題-json)存成 `knapsack.json`，然後：

```bash
annealbridge solve knapsack.json
```

```text
Problem:   knapsack
Backend:   exact
Status:    success
Attempts:  1
Elapsed:   2.7 ms

Best solution (rank 1)
  objective (maximize):  17
  soft violation score:  0
  item_a = 1
  item_b = 0
  item_c = 1
  item_d = 0

Hard constraints: 1 / 1 satisfied
Soft constraints: 0 violations
Optimality proven: yes
```

`Elapsed` 是服務端量到的實際耗時，每次執行都不一樣。加上 `--json` 可以拿到
完整的 `SolveResult`，`--backend simulated_annealing` 可以覆寫 backend，也
可以試試 `validate`、`recommend`、`capabilities`、`example` 與 `export-schema`。見
[docs/cli.md](docs/cli.md)。

## 問題 JSON

這就是上面 MCP 與命令列範例背後的文件，也是
[examples/knapsack.json](examples/knapsack.json) 的精簡版：

```json
{
  "version": "1.0",
  "name": "knapsack",
  "variables": [
    {"name": "item_a", "type": "binary"},
    {"name": "item_b", "type": "binary"},
    {"name": "item_c", "type": "binary"},
    {"name": "item_d", "type": "binary"}
  ],
  "objective": {
    "direction": "maximize",
    "linear_terms": [
      {"variable": "item_a", "coefficient": 10},
      {"variable": "item_b", "coefficient": 8},
      {"variable": "item_c", "coefficient": 7},
      {"variable": "item_d", "coefficient": 6}
    ]
  },
  "constraints": [
    {
      "id": "capacity",
      "type": "hard",
      "terms": [
        {"variable": "item_a", "coefficient": 6},
        {"variable": "item_b", "coefficient": 5},
        {"variable": "item_c", "coefficient": 4},
        {"variable": "item_d", "coefficient": 3}
      ],
      "operator": "<=",
      "rhs": 10
    }
  ],
  "solver": {"backend": "exact"}
}
```

整數變數（`"type": "integer"` 加上 bounds、`"version": "1.1"`）、cardinality
限制式（在一組 binary 變數中恰好、最多或至少選 *k* 個；hard 的「最多選一個」
編譯時不需要 slack 變數；`"cardinality_constraints"`、`"version": "1.2"`）、
範本（在索引集合上把大型、規則的模型只寫一次，由 server 展開；
`"index_sets"`、`"parameters"`、`"variable_families"` 與各 `*_templates`
清單，`"version": "1.3"`）、二次目標項、帶權重的 soft constraint，以及各
backend 的 solver 偏好設定，都寫在
[docs/problem-format.md](docs/problem-format.md)。
`annealbridge export-schema` 會印出 JSON Schema，agent 可以拿它來做結構化
輸出。

repository 裡有九個可直接執行的範例：[背包問題](examples/knapsack.json)、
[指派問題](examples/assignment.json)、[TSP](examples/tsp.json)、
[整數背包問題](examples/integer_knapsack.json)、
[排班問題](examples/shift_scheduling.json)、
[考試排程](examples/exam_timetabling.json)（cardinality 限制式）、
[工廠排程](examples/factory_scheduling.json)（工序有先後順序）、
[範本版 TSP](examples/tsp_template.json)（在索引集合上只寫一次的 TSP；
`annealbridge expand` 會印出它展開後的樣子）與
[一週排班](examples/shift_scheduling_week.json)（六個人排七天，同樣用範本寫成）。
安裝好的套件也帶著同樣的檔案：
`annealbridge example` 會列出它們，`annealbridge example knapsack > knapsack.json`
可存下其中一個（或直接用 `annealbridge example knapsack | annealbridge solve -`
接給 `solve`）；MCP server 則以 `annealbridge://examples/` 底下的 resources
提供同樣這九個文件。

## 運作方式

agent 產生一個 `OptimizationProblem`：binary 或有界整數變數、線性或二次的
目標函式，以及 hard 或 soft 的線性限制式與 cardinality 限制式。就只有這些。接著 AnnealBridge 會
以確定性的步驟：

1. 先把範本展開成明確的項目，再**驗證**問題，一次收集所有錯誤；
2. **編譯**成 BQM 或 CQM，penalty、slack 與整數編碼都由它自己算出來；
3. 在本地或遠端 backend 上**求解**；
4. 把每個候選解拿去對照原始的 JSON **重新驗證**，絕不相信 solver 自己
   回報的 energy；
5. 把可行解**排名**，回傳前 K 名，並附上每條限制式的評估結果。

在非窮舉的 backend 上，只要問題含有 hard constraint，預設還會在排名前於原始
變數上修補並局部改善最好的幾個樣本（`solver.postprocess`，設為 `"none"` 可
關閉）；它產生的解同樣重新驗證，並以每個解的 `source` 標示來源。
選用的 `solver.wall_clock_limit_seconds` 可為本機啟發式 backend 的求解設定
牆鐘時間上限：時間到時回傳已完成的部分，同樣重新驗證並排名，並以
`wall_clock_limit_reached` 標明。MCP 客戶端取消求解時，求解會跟著停止，
不會在背景繼續跑完。

agent 永遠不必寫 QUBO 矩陣、penalty 權重、slack 變數或整數編碼，而且每一
步都能在沒有 AI、沒有網路、沒有廠商帳號的情況下測試。

## 求解器 backend

八個 backend 藏在同一套協定之後。

| Backend | 類型 | 路徑 | 說明 |
| --- | --- | --- | --- |
| `exact` | 本地 | BQM | 窮舉所有變數組合；編譯後變數預設上限 24 個（可設定） |
| `simulated_annealing` | 本地 | BQM | 啟發式；通用首選，三者中在小型或含硬限制的問題上最強，但排班、指派這類問題以 `tabu` 較好；支援 `num_reads`、`num_sweeps`、`seed` |
| `tabu` | 本地 | BQM | 啟發式多起點 tabu search，對稠密 QUBO 尤其強；稠密問題一旦夠大就優先選它，中等規模的排班、指派等問題也是；支援 `num_reads`、`seed` |
| `simulated_bifurcation` | 本地 | BQM | 啟發式稠密矩陣動力學（Goto et al. 2021），大型稠密且無限制的 QUBO 首選，對硬限制會編成 penalty 的問題較弱；支援 `num_reads`、`num_sweeps`、`seed`；可用 `[gpu]` 走 CUDA |
| `dwave_qpu` | 遠端 | BQM | 透過 `EmbeddingComposite` 使用 D-Wave 量子退火機 |
| `leap_hybrid_bqm` | 遠端 | BQM | D-Wave Leap hybrid BQM solver |
| `leap_hybrid_cqm` | 遠端 | CQM | D-Wave Leap hybrid CQM solver；原生限制式 |
| `fujitsu_da` | 遠端 | BQM | Fujitsu Digital Annealer，QUBO API V4 走 HTTPS，不需 SDK |

遠端 backend 需要對應的廠商憑證**以及**
`ANNEALBRIDGE_ALLOW_REMOTE=true`；少了任何一個都會回報
`backend_unavailable`。`annealbridge recommend` 會針對給定的問題把 backend
排名而不求解，而且絕不會改掉你指定的那一個。設定步驟與各 backend 的行為見
[docs/backends.md](docs/backends.md)。

## 設計保證

- **兩個方向都是業務層級的契約。** 輸入是變數、目標函式與限制式；輸出是排名
  過的解，附帶每條限制式的評估。兩個方向都不會洩漏 solver 內部細節。
- **兩條編譯路徑。** BQM（自動 penalty、binary slack、編碼後的整數）給退火
  機用；CQM（原生限制式與整數）給 Leap hybrid CQM solver 用。走哪一條由
  backend 宣告自己支援什麼來決定。
- **有界整數不外露。** `"version": "1.1"` 加入整數變數，編碼方式對 agent
  完全隱藏；`1.0` 的行為由 golden test 鎖定。
- **計數規則直接寫成計數。** `"version": "1.2"` 加入 cardinality 限制式──
  對 binary 變數的 one-hot、最多 *k* 個、至少 *k* 個──hard 的「最多選一個」
  編譯成不需 slack 變數的成對 penalty；`1.0` 與 `1.1` 的行為由相容性 golden
  鎖定。
- **大型模型只寫一次。** `"version": "1.3"` 加入索引集合、參數表、變數族與
  範本，由 server 先展開成一般的變數、目標項與限制式；錯誤會指回範本本身，
  超過規模上限時整份拒絕，絕不截斷。`1.0`～`1.2` 的行為由既有的 golden 鎖定。
- **結構化的失敗，不丟例外。** 每個結果都是帶 `status` 的 `SolveResult`；
  每個失敗都帶穩定的錯誤碼與 `recommended_action`。`infeasible` 是答案，
  不是失敗。
- **不會暗中替你做決定。** backend 不可用就如實回報，絕不偷偷換掉。參數超過
  上限就直接拒絕，絕不自動改成上限值。schema 沒宣告的欄位一律拒絕，絕不
  默默忽略。validator 的 warning 會跟著每個 solve 結果一起回來。
- **預設就安全。** 遠端執行與遠端重試在啟用前都是關閉的；每一項上限都是
  環境變數，超過就回報錯誤；廠商憑證會從結果、log 與錯誤訊息中遮蔽。
  streamable-http transport 沒有任何認證，請放在私有網路內。見
  [docs/security.md](docs/security.md) 與 [SECURITY.md](SECURITY.md)。
- **架構是被強制的。** import 邊界、「orchestration、validation 與介面層
  不出現 backend 名稱」、「新增 backend 不必動到求解流程」這些都是測試，
  不是慣例。

## 文件

以下頁面都在 [docs/](docs/README.md) 之下。

| 頁面 | 內容 |
| --- | --- |
| [docs/problem-format.md](docs/problem-format.md) | 輸入 JSON：變數、目標函式、限制式、solver 偏好設定 |
| [docs/output-format.md](docs/output-format.md) | `SolveResult` 以及它帶的每一個欄位 |
| [docs/errors.md](docs/errors.md) | 錯誤碼清單、warning code、reason code、exit code |
| [docs/cli.md](docs/cli.md) | `annealbridge` 命令列 |
| [docs/mcp.md](docs/mcp.md) | MCP server、工具、prompts、resources、host 設定、Inspector |
| [docs/backends.md](docs/backends.md) | 八個 backend、D-Wave 與 Fujitsu 設定、如何新增 backend |
| [docs/configuration.md](docs/configuration.md) | 每一個 `ANNEALBRIDGE_*` 變數與廠商憑證 |
| [docs/architecture.md](docs/architecture.md) | 分層、套件結構、設計原則 |
| [docs/security.md](docs/security.md) | 預設值、上限、憑證遮蔽、有哪些資料會送到廠商端 |
| [docs/testing.md](docs/testing.md) | 測試結構、golden test、live test、CI |
| [docs/limitations.md](docs/limitations.md) | 已知限制與哪些東西不在範圍內 |

## 開發

```bash
git clone https://github.com/TheTsungYing/AnnealBridge.git
cd AnnealBridge
pip install -e ".[all,dev]"
pytest
```

`pytest` 會跑完整組測試，沒有 skip、沒有 xfail，也完全不碰網路；對廠商的
live 測試要自己指定才會跑（`pytest -m remote`）。不用 checkout 也能安裝開發
版本：
`pip install "annealbridge[all] @ git+https://github.com/TheTsungYing/AnnealBridge.git"`。
架構規則、設計原則與 pull request 檢查清單都在
[CONTRIBUTING.md](CONTRIBUTING.md)。

版本 0.7.0：問題契約（`1.0` / `1.1` / `1.2` / `1.3`）、八個 backend、CLI 與
MCP 工具都已完成並有測試涵蓋。目前刻意不支援的項目列在
[docs/limitations.md](docs/limitations.md)；變更紀錄見
[CHANGELOG.md](CHANGELOG.md)。

## 授權

[MIT](LICENSE)
