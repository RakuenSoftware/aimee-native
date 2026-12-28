# Native CLI tools and hybrid execution

Agent harnesses spend most of their round-trip latency running read-only code
searches and memory lookups through external shell tools. `--native-tools`
moves those reads and `memory store` writes inside the `aimee-native` bridge so
they resolve mid-turn over mTLS against Aimee, without MCP server overhead or
shell process spawns.

Nothing in this path bypasses Aimee policy. Aimee defines the command catalog,
marks which commands are safe for in-runtime execution, and re-authorizes every
`/v1/commands/<group>.<verb>` and `/v1/memory/store` call independently.

## Command execution classes

Aimee's `POST /v1/native/tools` response classifies each CLI command as
`runtime_read` or `passthrough`. Inside `distribution/launcher/src/native_tools.rs`,
`is_runtime_executable` runs two categories in-runtime and passes everything
else straight back to the caller:

| Tag in Slot 1 | Server class / method | Execution path | Caching | Examples |
|---|---|---|---|---|
| **`[R]`** | `execution: "runtime_read"` | In-runtime via `POST /v1/commands/<method>` with `{"for_model": true}` | **15 s** TTL `ReadResultCache` (max **128** entries; errors never cached) | `index find`, `index structure`, `index span`, `index hybrid`, `memory search` |
| **`[W]`** | `method: "memory.store"` | In-runtime via `POST /v1/memory/store` | Never cached | `memory store <key> <value>` |
| **`[P]`** | `execution: "passthrough"` (other methods) | Never executed by the bridge; returned immediately to the caller | Not applicable | `git`, `delegate`, mutating workflows |

```mermaid
flowchart LR
  Call["Model emits tool call(s)"] --> Mixed{"Mixed with non-aimee_cli client tool?"}
  Mixed -->|"Yes (e.g. Bash + aimee_cli)"| Pass["Return full completion to caller untouched"]
  Mixed -->|"No (aimee_cli only)"| Lookup{"Every command is [R] or [W]?"}
  Lookup -->|"No (contains [P] or unknown)"| Pass
  Lookup -->|"Yes"| Exec["Execute batch concurrently in scoped threads"]
  Exec --> R["[R] runtime_read -> ReadResultCache -> POST /v1/commands/method"]
  Exec --> W["[W] memory.store -> POST /v1/memory/store (no cache)"]
  R --> Obs["Append observations and continue next hop"]
  W --> Obs
```

A mixed structured tool batch (for example a model emitting both `Bash` and
`aimee_cli` in the same assistant turn) is never partially swallowed. The
bridge checks `raw_tool_calls.len() == calls.len()` and returns mixed batches
to the caller untouched.

## Enabling native tools

Native CLI tool execution is built into the shared HTTP bridge
(`http_bridge.rs`) and can be enabled globally on `serve-radiance` or per
request via HTTP headers on any HTTP-bridged engine:

```sh
aimee-native --root /var/lib/aimee-native serve-radiance \
  --listen 127.0.0.1:8001 \
  --radiance-url http://127.0.0.1:8000 \
  --model qwen4-unbound-iq6r \
  --store all \
  --native-tools \
  --native-budget-tokens 16384
```

### Per-request HTTP headers

| Header | Accepted values | Effect |
|---|---|---|
| `X-Aimee-Native-Tools` | `1`, `true`, `yes`, `on` (any other value disables) | Overrides the `--native-tools` server default for this request |
| `X-Aimee-Native-Budget` | Integer **>= 512** | Overrides `--native-budget-tokens` (default **16,384**) for the combined Slot 0 + Slot 1 + Slot 2 token ceiling |
| `X-Aimee-Persona` | Non-empty string | Forwarded as `persona` to `/v1/native/primitive` (steers Slot 0) |
| `X-Aimee-Role` | Non-empty string | Forwarded as `role` to `/v1/native/primitive` (steers Slot 0) |
| `X-Aimee-Project` | Non-empty string | Forwarded as `project` to `/v1/native/primitive`, `/v1/commands/*`, and `/v1/memory/store` |
| `X-Aimee-Workspace` | Non-empty string | Forwarded as `workspace` to `/v1/native/primitive`, `/v1/commands/*`, and non-user `/v1/memory/store` |
| `X-Aimee-Cwd` | Non-empty path | Forwarded as `cwd` to `/v1/native/primitive`, `/v1/commands/*`, and `/v1/memory/store` |

### Automatic project and working-directory inference

When `X-Aimee-Project` or `X-Aimee-Cwd` is absent, `extract_project_hint` scans
request messages for common harness environment lines:

- `Primary working directory:`
- `Current working directory:`
- `Working directory:`
- `Project directory:`
- `Project root:`
- `Active workspace:`
- `Workspace:`

The parser strips leading markdown bullets (`-`, `*`, `•`, `>`), surrounding
quotes or backticks, and trailing slashes. If the path contains
`/.aimee/worktrees/`, it extracts the parent repository basename as `project`
while keeping the full worktree path as `cwd`. Generic directory names (`tmp`,
`home`, `root`, `var`, `opt`) are ignored as project names.

## Hybrid in-runtime execution loop

```mermaid
flowchart TD
  Start["Incoming POST /v1/chat/completions (native tools enabled)"]
  Start --> Fetch["POST /v1/native/tools (or fallback to cached Slot 1 bank)"]
  Fetch --> Prefetch["If project/workspace/cwd present: resolve up to 2 prefetch_hints into Slot 2"]
  Prefetch --> Render["Render Slot 1 in model dialect + check combined budget (HTTP 400 on overflow)"]
  Render --> Inject["Inject aimee_cli ([R]+[W] enum) if client sent tools[]; attach triggered EBNF grammar"]
  Inject --> Bank["Backend prepare_and_attach (warm/reuse Slot 0+1 static bank + ephemeral Slot 2 tail)"]
  Bank --> ForceNonStream["If client set stream:true, force stream:false internally for hop inspection"]
  ForceNonStream --> Upstream["POST upstream /v1/chat/completions"]
  Upstream --> Parse["Parse structured tool_calls[] or raw native dialect blocks"]
  Parse --> Any{"Any aimee_cli calls?"}
  Any -->|"No"| Respond["Return final JSON (or synthesize SSE chat.completion.chunk + [DONE])"]
  Any -->|"Yes"| AllRT{"Pure [R]/[W] batch (no client tools, no [P])?"}
  AllRT -->|"No"| Respond
  AllRT -->|"Yes"| Prune["Strip completed thought blocks if prune_completed_think=true"]
  Prune --> HopCheck{"guard.begin_hop() <= max_hops?"}
  HopCheck -->|"Exceeded"| RedirectHop["Append hop-limit redirect observation"]
  HopCheck -->|"Allowed"| Dedup["Per-call guard.check_dedup(); batch unique calls into scoped threads"]
  Dedup --> Batch["Execute batch concurrently (1 hop total); cache [R] hits for 15 s"]
  Batch --> Append["Append assistant turn + tool/user observations"]
  RedirectHop --> Append
  Append --> Upstream
```

Key mechanics inside `run_hybrid_cli_loop`:

- **First-class OpenAI `tools` injection.** When an agent harness (such as
  Claude Code or OpenCode) supplies its own `tools` array without `aimee_cli`,
  `inject_aimee_cli_tool` appends one `aimee_cli` function definition whose
  `command` JSON Schema `enum` contains only `[R]` and `[W]` commands. Every
  emitted `aimee_cli` call therefore resolves inside the bridge and never leaks
  an unknown tool name back to the client harness. The injection is idempotent.
- **Triggered EBNF grammar.** When Aimee returns `grammar_ebnf` and the request
  does not already specify `response_format` or `guided_grammar`, the bridge
  attaches `aimee_native_grammar: {"trigger": "<dialect-trigger>", "ebnf": ...}`
  so supporting samplers activate constrained decoding lazily only after the
  model enters a tool call.
- **Parallel fan-out counts as one hop.** Multiple `[R]` or `[W]` calls in a
  single assistant turn execute concurrently across scoped threads and consume
  **1** hop against `max_hops` (default **3**).
- **Exact-call deduplication.** Repeating the exact same `(command, args)`
  within a turn returns a redirect payload instead of hitting Aimee again,
  incrementing `dedup_intercepts`.
- **Completed-thought pruning.** When `prune_completed_think` is `true`
  (default), completed reasoning blocks are stripped from intermediate
  assistant turns before appending observations so multi-hop turns do not bloat
  context with stale scratchpad text.
- **Streaming compatibility.** When the client sets `stream: true`, the bridge
  runs internal hops with `stream: false` so it can inspect tool calls before
  emitting bytes, then converts the final completion into standard OpenAI SSE
  `chat.completion.chunk` frames terminated by `data: [DONE]`.

## Speculative Slot 2 prefetch

`/v1/native/primitive` may return `prefetch_hints` (items of
`{"kind": "path" | "symbol", "value": "..."}`). When native tools are active
and the request has a resolved `project`, `workspace`, or `cwd`, the bridge
resolves up to **2** hints before the first model call:

```mermaid
flowchart LR
  Hints["primitive.prefetch_hints (first 2)"] --> Gate{"project, workspace, or cwd set?"}
  Gate -->|"No"| Skip["Skip prefetch (avoid unscoped index 502)"]
  Gate -->|"Yes"| Map["path -> index structure; symbol -> index find"]
  Map --> Check{"Allowed as runtime_read in bank?"}
  Check -->|"Yes"| Run["execute_runtime_batch (512-token cap, 15 s ReadResultCache)"]
  Run --> Slot2["Append - [prefetch cmd args] lines to Slot 2 aimee-memory"]
```

Gating prefetch on `project`, `workspace`, or `cwd` avoids sending unscoped
index calls that Aimee would reject with HTTP **502**.

## Nine supported model tool dialects

`detect_dialect` selects the rendering, raw-output parser, grammar trigger,
stop token, and thought-block pruner from the model ID:

| Dialect (`ModelToolDialect`) | Model matcher | Slot 1 invocation format | Grammar trigger | Default stop token | Pruned thought tags |
|---|---|---|---|---|---|
| **`QwenXml`** | `*qwen*` | `<tool_call><function=aimee_cli><parameter=command>CMD</parameter><parameter=args>[...]</parameter></function></tool_call>` (parser also accepts Hermes JSON) | `<tool_call>` | `</tool_call>` | `<think>...</think>` |
| **`Gemma4`** | `*gemma4*`, `*gemma-4*`, `*gemma*` | `<\|tool_call>call:aimee_cli{command:"CMD",args:[...]}<tool_call\|>` | `<\|tool_call>` | `<tool_call\|>` | `<\|channel>thought...<channel\|>` |
| **`MuseAtem`** | `*muse*`, `*glimmer*`, `*atem*` | `<atem:function_calls><atem:invoke name="aimee_cli"><atem:parameter name="command">CMD</atem:parameter><atem:parameter name="args">[...]</atem:parameter></atem:invoke></atem:function_calls>` | `<atem:function_calls>` | `</atem:function_calls>` | `<\|start\|>assistant to=self<\|message\|>...<\|eom\|>` and `to=self<\|message\|>...<\|eom\|>` |
| **`MistralTekken`** | `*nemochonk*`, `*mistral*`, `*tekken*` | `[TOOL_CALLS]aimee_cli[ARGS]{"command":"CMD","args":[...]}` | `[TOOL_CALLS]` | `</s>` | `[THINK]...[/THINK]` |
| **`Inkling2`** | `*inkling*` | `<\|message_model\|>aimee_cli<\|content_invoke_tool_json\|>{"name":"aimee_cli","args":{"command":"CMD","args":[...]}}<\|end_message\|>` | `<\|content_invoke_tool_json\|>` | `<\|end_message\|>` | `<\|message_model\|><\|content_thinking\|>...<\|end_message\|>` and `<\|content_thinking\|>...<\|end_message\|>` |
| **`DeepSeekDsml`** | `*deepseek*` | `<｜DSML｜function_calls><｜DSML｜invoke name="aimee_cli"><｜DSML｜parameter name="command" string="true">CMD</｜DSML｜parameter><｜DSML｜parameter name="args" string="false">[...]</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>` | `<｜DSML｜function_calls>` | `</｜DSML｜function_calls>` | `<think>...</think>` |
| **`MiniMaxXml`** | `*minimax*` | `]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name="aimee_cli">]<]minimax[>[<command>CMD]<]minimax[>[</command>]<]minimax[>[<args>]<]minimax[>[<item>ARG]<]minimax[>[</item>]<]minimax[>[</args>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>` | `]<]minimax[>[<tool_call>` | `]<]minimax[>[</tool_call>` | `<mm:think>...</mm:think>` and `<think>...</think>` |
| **`GlmXml`** | `*glm-5*`, `*glm5*`, `*glm_5*` | `<tool_call>aimee_cli<arg_key>command</arg_key><arg_value>CMD</arg_value><arg_key>args</arg_key><arg_value>[...]</arg_value></tool_call>` | `<tool_call>` | `</tool_call>` | `<think>...</think>` |
| **`GenericJson`** | All other model names | `{"command":"CMD","args":[...]}` | `<tool_call>` | none | `<think>...</think>` |

Every raw parser tolerates stop-token-stripped outputs (for example Qwen4
ending at `</function>` after `</tool_call>` was stripped, Gemma4 missing
`<tool_call|>`, or ATEM missing `</atem:function_calls>`). Observations for
raw-text tool calls wrap in `<|tool_response>...<tool_response|>` on Gemma4 and
`<tool_response>...</tool_response>` on other dialects; structured OpenAI
`tool_calls` append standard `role: "tool"` messages matched by `tool_call_id`.

## In-runtime `memory store` syntax

When the model calls `aimee_cli` with `command: "memory store"`,
`build_memory_store_payload` parses positional arguments and flags into a
`POST /v1/memory/store` JSON body:

- **Positional form:** `["<key>", "<value word 1>", "<value word 2>", ...]`
  (remaining positional words join with spaces into `content`). Both `key` and
  `content` must be non-empty or the call fails closed before contacting Aimee.
- **Supported flags:** `--key`, `--content`, `--tier` (default `"L2"`),
  `--kind` (default `"fact"`), `--store` (default `"user"`), `--project`,
  `--workspace`, and `--scope` (accepting either `--flag value` or
  `--flag=value`).
- **Context inheritance:** Request-derived `project`, `workspace`, and `cwd`
  populate defaults automatically. When the effective `store` is `"user"`,
  `workspace` is omitted so personal memories stay scoped cleanly by `project`
  and `cwd`.

## Live telemetry (`GET /v1/native/telemetry`)

Every HTTP-bridged engine exposes live atomic counters on
`GET /v1/native/telemetry`:

```sh
curl -sf http://127.0.0.1:8001/v1/native/telemetry
```

```json
{
  "turns_total": 42,
  "runtime_read_hops": 19,
  "memory_writes": 3,
  "parallel_batches": 5,
  "dedup_intercepts": 1,
  "passthrough_returns": 4,
  "prefetch_hits": 11,
  "read_cache_hits": 8,
  "total_hop_latency_ms": 214
}
```

| Counter | Meaning |
|---|---|
| `turns_total` | Chat turns that entered `run_hybrid_cli_loop` |
| `runtime_read_hops` | In-runtime hops executed (one parallel batch increments by **1**) |
| `memory_writes` | `memory.store` calls sent to `POST /v1/memory/store` |
| `parallel_batches` | Hops containing **2 or more** concurrent calls |
| `dedup_intercepts` | Repeated identical calls blocked by `HybridLoopGuard` |
| `passthrough_returns` | Turns returned directly to the caller due to `[P]` commands or mixed client tools |
| `prefetch_hits` | Successful Slot 2 speculative prefetch lookups |
| `read_cache_hits` | `runtime_read` calls served from the **15 s** `ReadResultCache` |
| `total_hop_latency_ms` | Cumulative wall-clock milliseconds spent executing in-runtime batches |

## Related guides

- **Slot 0+1 static prefix and Slot 2 tail lifecycle:**
  [Architecture](architecture.md)
- **Wire contracts for `/v1/native/tools`, `/v1/commands/*`, and `/v1/memory/store`:**
  [Aimee compatibility](aimee-compatibility.md)
- **Radiance setup for Qwen4, Muse Glimmer, and NemoChonk:**
  [Radiance guide](radiance.md)
