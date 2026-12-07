/**
 * src/injector.ts — 注入主干：消息尾注入 + system 固定契约 + llm/stream 委托观测。
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * 关于 DESIGN.md §6.5「`ctx.on('llm/stream', …)` 只在 next() 之前追加消息」：
 *
 * 在本 DSH 上，`llm/stream` 收到的 `options` 是**深冻结**的：
 *   dsh-agent-loop/lib/index.js:1203-1212
 *     deepFreeze(header); … deepFreeze(message); Object.freeze(boundaryMessages);
 *     return markAgentLoopRequest(Object.freeze({ …header.config, messages: boundaryMessages, … }))
 *   dsh-llm/lib/types/types.d.ts:411-421
 *     「A LOOP-built request … carries the system prompt …」——该对象是会话日志的纯函数。
 *   dsh-llm/lib/index.js:2307
 *     `this.ctx.waterfall(this, "llm/stream", options, () => this.adapterStream(options, prepared))`
 *     ——waterfall 的 `next()` 不接受参数，终点闭包捕获的仍是那份冻结的 options。
 * 因此「在 llm/stream 里追加消息」在物理上不可能：push 抛异常，替换 options 无效。
 *
 * 落在**同一语义位置**（模型请求消息数组的尾部、assistant 回答之前）的唯一合规 seam 是
 * `agent/pre-step` 的 `{kind:'enter', messages}`——它返回的批次会被记入会话日志，
 * 从而成为 `deriveMessages()` 的末尾，也就是本轮模型请求的末尾。
 *   官方同类实现：dsh-tmux-context/lib/index.js:1510（prepend）、
 *   dsh-agent-instructions/lib/index.js:1270（spliced 到已 claim 批次之后）。
 *
 * 所以本插件**两处都注册**，各司其职：
 *   · `agent/pre-step` —— 真正决定“追加什么”，把注入块放到请求尾部（§6.2 的载体）。
 *   · `llm/stream`     —— **按 §6.5 必须注册的拦截点**：永远 `return next()` 委托，
 *                        在冻结请求上做只读审计（验收 #1/#2 的实测取证），
 *                        并作为“失败降级为不注入 + 记日志”的边界。
 * 二者都满足设计意图，且都不改写既有消息。
 * ═══════════════════════════════════════════════════════════════════════════
 */
import { createUserMessage, type MessageSource } from '@deepseek-ai/dsh-llm'
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import type { Config } from './config.js'
import { recordHurt, recordOmega, recordUsage, readUsageLedger, type UsageEntry } from './health.js'
import { hurtTargets } from './hurt.js'
import { BLOCK_CLOSE, continuationTail, DelegationExtras, renderInjection, renderRecallNotice, renderSkipNotice, renderWriteNudge } from './render.js'
import { embedHealth, formatEmbedEvent } from './embed-health.js'
import { coldTagSuggest, sameAxisHit, scanTagAxis } from './nudge-guide.js'
import { buildQueryField, candidateKey, type RecallCandidate, type RecallOptions, type RecallOutcome } from './recall.js'
import { rerankByDecision, scoreDecisionBatch, shouldSkipDecision, type DecisionBatchCandidate } from './decision.js'
import { federatedRecall } from './federate.js'
import { tuningValues } from './tuning.js'
import { getSession, peekSession, type SessionState } from './session.js'
import { workspacePaths, type Logger } from './runtime.js'
import { pendingQueueStats, type PendingQueueStats } from './drafts.js'
import { openInheritedBuckets, type WorkspaceRuntime } from './workspace.js'

/** 内容块 → 文本（只取带 text 的块；其它块类型忽略）。 */
export function messageText(message: unknown): string {
  if (!message || typeof message !== 'object') return ''
  const content = (message as { content?: unknown }).content
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  const parts: string[] = []
  for (const block of content) {
    if (block && typeof block === 'object' && typeof (block as { text?: unknown }).text === 'string') {
      parts.push((block as { text: string }).text)
    }
  }
  return parts.join('\n')
}

export function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

/** 最小结构类型：只声明本插件真正读取的字段（不复制 DSH 内部对象）。 */
export interface AgentLike {
  session: {
    id: string
    /** delegationDepth：DSH SessionFormatHeader 固有字段（dsh-subagent 派子代理时 +1 盖章持久化）；顶层缺省。 */
    header?: { cwd?: string; delegationDepth?: number }
    deriveMessages(): unknown[]
  }
}

export interface PreStepPayload {
  agent: AgentLike
  messages: unknown[]
  turn: number
  step: number
  signal?: { aborted?: boolean }
}

export type PreStepDecision = { kind: 'reject' } | { kind: 'enter'; messages: unknown[]; startsRequestSeries?: true }

export interface LlmStreamOptionsLike {
  messages: unknown[]
  sessionId?: string
}

export interface InjectorDeps {
  config: Config
  /** 按 cwd 取工作区运行期（工作区级共享，非会话级）。 */
  getWorkspace(cwd: string): WorkspaceRuntime
  /** 插件级日志（拿不到工作区时的兜底）。 */
  log(level: 'info' | 'warn' | 'error', message: string): void
}

/** 组装工作区的召回选项。 */
function recallOptions(config: Config, queryId: string, gateText = '', gateAssistantText = ''): RecallOptions {
  return {
    mode: config.inject.mode,
    k: config.inject.k,
    tokenBudget: config.inject.tokenBudget,
    dynamicK: config.inject.dynamicK,
    // 票 03：自适应 K——膨胀桶条数上限随候选池扩展（ratio=0 可回滚到固定 k）；预算截断不受影响
    adaptiveKRatio: config.inject.adaptiveKRatio,
    adaptiveKMax: config.inject.adaptiveKMax,
    // 票 04：选择循环有界权重（曝光抑制 + 同 Tag 去重 + 近因）——只走被动注入路径，
    // 主动 memo_recall 不接（显式 k 语义不变）；台账在读出侧共读一次（见 recall.ts §④.5）
    selectionWeights: {
      tagCap: config.inject.selectionTagCap,
      exposureCap: config.inject.selectionExposureCap,
      exposureHalfLifeHours: config.inject.selectionExposureHalfLifeHours,
      recencyCap: config.inject.selectionRecencyCap,
      recencyWindowHours: config.inject.selectionRecencyWindowHours,
    },
    recencyFloorDays: config.inject.recencyFloorDays,
    gate: config.inject.gate,
    gateThreshold: config.inject.gateThreshold,
    minKnnForReward: config.inject.minKnnForReward,
    queryId,
    gateText,
    gateAssistantText,
    // 票 01：注入路径嵌入短超时（只罩被动注入的拆批 embed——query 单发 + 锚合批并行；
    // 写侧/主动 recall 不传 → 宽松默认）
    embedTimeoutMs: config.inject.embedTimeoutMs,
  }
}
/** 解析会话的 cwd：header.cwd 优先，其次用已记住的，最后退回进程 cwd。 */
export function resolveCwd(agent: AgentLike, state: SessionState | null | undefined): string {
  const fromHeader = agent.session?.header?.cwd
  if (typeof fromHeader === 'string' && fromHeader) return fromHeader
  if (state?.cwd) return state.cwd
  return process.cwd()
}

/**
 * 只收“真正的对话回合”（人说的 / 模型说的），其余一律是生产者上下文。
 *
 * ★ 2026-10-14 定谳（D214）：这里原先是**黑名单**（只排 `plugin` / `tool`），
 *   而 0.1.7 的 v4 会话格式把 source.kind 换成**生产者自有名**——实测生产会话
 *   （session-df68235a）的 user/message kind 分布：
 *     `user`(真人) / `memo-river`(本插件的注入块与写提醒) / `compact-checkpoint`(压缩摘要 ×9)
 *     / `runtime-context` / `skill-catalog` / `acp-nudge` / `billion-context-dsh`(prune 墓碑)
 *     / `agent-instructions` / `user-approval` / `agent-message`(兄弟代理 relay)
 *   ——**一个 'plugin' 都没有**，黑名单一条都没拦住，上述全部进了查询场。
 *   同会话复算（lookback=6 + slice(-4000)）：
 *     · 用户说「还要加强验收阶段…」那轮：查询场 4000 字里 **3966 字（99.1%）是本插件
 *       上一轮自己的两块注入**，用户原话 34 字占 0.9%；
 *     · 用户说「如何参考之前的做法？…」那轮：压缩摘要占 85.6%，用户原话 21 字占 0.5%。
 *   ——正是下方那段注释警告的「用上一轮的召回结果去召回下一轮」，而守卫条件在 v4
 *   格式下早已失效（D147 离线复放规则写的「compact 摘要是 plugin 消息被过滤」同样过期）。
 *
 * 白名单而非黑名单的理由：新增上下文生产者会**自动被排除**（失败方向安全）；代价是
 * 新增「真人意图」来源时会被误排——故 `queryFieldExclusionStats()` 每次注入把被排除的
 * kind 计数落桶日志，漂移可观测，不会再静默。
 *
 * `agent-message` 必须留（dsh-subagent `createAgentMessage`，kind='agent-message'）：
 * 兄弟代理 relay 在子会话里就是「真人意图」，排掉等于子会话查询场失明。
 */
export const DIALOG_SOURCE_KINDS: ReadonlySet<string> = new Set(['user', 'model', 'agent-message'])

export function isDialogMessage(m: unknown): boolean {
  const msg = m as { role?: string; source?: { kind?: string } }
  if (msg.role !== 'user' && msg.role !== 'assistant') return false
  const kind = msg.source?.kind
  // 无 source（老会话 / 种子消息 / 测试夹具）= 对话；有 source 则必须在白名单内。
  return kind === undefined || DIALOG_SOURCE_KINDS.has(kind)
}

/** 被查询场排除的 user/assistant 消息按 source.kind 计数（只读审计）。null = 无可排除。 */
export function queryFieldExclusionStats(raw: readonly unknown[]): string | null {
  const counts = new Map<string, number>()
  for (const m of raw) {
    const msg = m as { role?: string; source?: { kind?: string } }
    if (msg.role !== 'user' && msg.role !== 'assistant') continue
    if (isDialogMessage(m)) continue
    const k = msg.source?.kind ?? '(anonymous)'
    counts.set(k, (counts.get(k) ?? 0) + 1)
  }
  if (counts.size === 0) return null
  return [...counts.entries()].map(([k, n]) => `${k}×${n}`).join(',')
}

/**
 * `claimed` 批次的过滤器 —— **只按角色，不看 source**。
 *
 * 对比 `isDialogMessage`：那个用来筛**历史**（必须排除自己的注入块与插件快照），
 * 这个用来筛**本步输入**。`payload.messages` 按 DSH 契约就是 `UserMessage[]`
 * （`preStep()` 里 `const claimed = this.inbox.claim(...)`），它**就是**这一步的内容。
 * 在这里再套一层 source 判断是危险的：一旦某条真实用户消息的 source.kind 不是 'user'
 * （命令、其它插件、未来的新来源），查询场会再次静默变空——正是刚在真实会话里踩过的坑。
 */
function isClaimedMessage(m: unknown): boolean {
  const role = (m as { role?: string })?.role
  return role === 'user' || role === 'assistant'
}

/**
 * Source kinds that are `role: 'user'` but are NOT the user speaking.
 *
 * `hasFreshUserInput` and `currentUserText` used to accept ANY user-role row,
 * so teammate messages, the clock snapshot, skill recommendations and
 * memo-river's own injections each looked like a fresh user turn. Live session
 * 4b71d96c (genshin-ts, 38 turns): 96 memory injections, 93 marked
 * `injectMode=interactive`; 55 of the 95 step-mapped injections fired in
 * mid-turn steps whose only "input" was an injected row (one step's claimed
 * batch was a single memo-river block). Injection was triggering injection.
 *
 * Unknown kinds stay REAL on purpose: a new real-user channel (command,
 * future source) must not silently lose its trigger. Extend this set instead
 * of narrowing `isRealUserMessage` to `kind === 'user'`.
 */
export const NON_USER_SOURCE_KINDS: ReadonlySet<string> = new Set([
  'tool',
  'memo-river',
  'time-context',
  'skill-rec',
  'skill-catalog',
  'skill-invocation',
  'agent-instructions',
  'preset-composer',
  'repeat-tool-reminder',
  'plugin:acp-nudge',
  'plugin:billion-context-dsh',
  'compact-checkpoint',
  'compact-basic',
  'runtime-context',
  'model-selection',
  'user-approval',
  'subagent-settled',
  'subagent-report',
  'agent-message',
  // Background job lifecycle notices (dsh job system). Caught live 2026-10-29:
  // as an unknown kind it stayed "real" and 6/53 post-deploy interactive
  // injections were fired by a ~300-char job notice.
  'tool-jobs',
])

export function isRealUserMessage(m: unknown): boolean {
  const msg = m as { role?: string; source?: { kind?: string } }
  if (msg.role !== 'user') return false
  const kind = msg.source?.kind
  return kind === undefined || !NON_USER_SOURCE_KINDS.has(kind)
}

/**
 * Query-field whitelist exceptions inside NON_USER_SOURCE_KINDS: teammate
 * relays and skill bodies are genuine CONTENT (a sub-session's only "user
 * intent" is an agent-message), they just must not count as "the user spoke".
 */
const QUERY_FIELD_CONTENT_KINDS: ReadonlySet<string> = new Set([
  'agent-message',
  'skill-invocation',
])
const QUERY_FIELD_EXCLUDED_KINDS: ReadonlySet<string> = new Set(
  [...NON_USER_SOURCE_KINDS].filter((kind) => !QUERY_FIELD_CONTENT_KINDS.has(kind)),
)

/** True for rows that may contribute to the retrieval query field. */
export function isQueryFieldMessage(m: unknown): boolean {
  const msg = m as { role?: string; source?: { kind?: string } }
  if (msg.role !== 'user' && msg.role !== 'assistant') return false
  const kind = msg.source?.kind
  return kind === undefined || !QUERY_FIELD_EXCLUDED_KINDS.has(kind)
}

/**
 * 「仍在上下文里」的注入条目键集（条目级去重的输入，2026-10-15）。
 *
 * 判据是**真消息在场**、不是轮数近似：把消息数组里每条文本的 sha256 反查 session 审计的
 * `blockHash`——命中说明那一块**还在这轮的请求里**，它的 `selectionKeys` 就不该再占席位。
 * 块被压缩折进摘要后就不在数组里 → 自动允许重注（不静默丢记忆；这正是
 * `dedupeRefreshTurns` 当初想用轮数近似的东西，现在由真可见性精确覆盖）。
 *
 * ⚠️ 调用方必须传**未过白名单**的消息（`rawHistory` + claimed）：`isDialogMessage`
 * （:164）会把 `kind==='memo-river'` 的注入块整个排掉，拿 `history` 当输入本函数
 * 永远返回空集、静默失效——这是本刀最容易踩的坑。
 *
 * 先按 `chars` 长度预筛再算 hash：非块消息（真人/模型/工具输出）绝大多数长度对不上，
 * 省掉逐条 sha256。零审计（会话刚开始）时直接早退。
 */
export function liveInjectedKeys(rawMsgs: readonly unknown[], state: SessionState): Set<string> {
  const keys = new Set<string>()
  const byHash = new Map<string, readonly string[]>()
  const lens = new Set<number>()
  for (const a of state.audits) {
    if (a.selectionKeys.length === 0) continue
    byHash.set(a.blockHash, a.selectionKeys)
    lens.add(a.chars)
  }
  if (byHash.size === 0) return keys
  for (const m of rawMsgs) {
    const text = messageText(m)
    if (!text || !lens.has(text.length)) continue
    const hit = byHash.get(sha256(text))
    if (!hit) continue
    for (const k of hit) keys.add(k)
  }
  return keys
}

/**
 * 条目级去重的纯函数核心：把 `liveKeys` 命中的入选条目剔出来（**只剔不补**）。
 *
 * 不补的理由见 `buildTailInjection` 里那段注释：回填席位 = 用更弱的新条目换掉一次跳过，
 * 总注入量不降反升，且会改写集合级去重与步维刷新的既有语义。
 *
 * 被剔的条目进 `duplicated`（而非静默丢弃）——渲染时它们会出现在「未注入明细」行里，
 * 附 `already-in-context` 归因，满足「不静默」不变量。
 */
export function filterLiveDuplicates(
  selected: readonly RecallCandidate[],
  liveKeys: ReadonlySet<string>,
  homeBucket: string,
): { kept: RecallCandidate[]; duplicated: Array<{ id: number; title: string; reason: string }> } {
  const kept: RecallCandidate[] = []
  const duplicated: Array<{ id: number; title: string; reason: string }> = []
  for (const c of selected) {
    if (liveKeys.has(candidateKey(c, homeBucket))) {
      duplicated.push({ id: c.id, title: c.title, reason: 'already-in-context' })
      continue
    }
    kept.push(c)
  }
  return { kept, duplicated }
}

/**
 * G3 语料有效性（2026-10-15）的纯函数核心：把**已被取代**的条目从这次注入里剔出来。
 *
 * 与 `filterLiveDuplicates` 的区别在**理由**，不在动作：那里剔的是「已经在眼前」（信息没丢），
 * 这里剔的是「结论已不是当前事实」（信息是错的）。后者更危险——过期结论被当事实注入，
 * 模型会基于一个已经不成立的世界做诊断（本桶现成的例子：D208/D214 讲「3s 嵌入硬顶 →
 * 45.3% 静默跳过」，而超时预算早已是 8s、端点也已换过）。
 *
 * 与去重一致：**只剔不补**，空出的席位不用后位候选回填（改席位分配语义会连坐
 * 自适应 K 与步维刷新的既有定标，上一刀的教训）。被剔项进 `dropped`，渲染时落在
 * 「未注入明细」行里带归因，不静默。
 *
 * 主动 `memo_recall` **不走这里**——它照常返回并在渲染端标注，语义见 RecallCandidate 注释。
 */
export function filterSuperseded(selected: readonly RecallCandidate[]): {
  kept: RecallCandidate[]
  duplicated: Array<{ id: number; title: string; reason: string }>
} {
  const kept: RecallCandidate[] = []
  const duplicated: Array<{ id: number; title: string; reason: string }> = []
  for (const c of selected) {
    if (c.supersededBy === undefined) {
      kept.push(c)
      continue
    }
    // 归因带**继任篇的 D 编号**（不是 fileId——两套编号混用会让模型去错篇）。
    duplicated.push({
      id: c.id,
      title: c.title,
      reason: c.supersededBy === null ? 'superseded-void' : `superseded-by-D${c.supersededByD ?? '?'}`,
    })
  }
  return { kept, duplicated }
}

/* ═══════════ §2/§4（2026-10-17 PLAN「两真会话注入通道工程优化」）选择链新滤刀 ═══════════
 * 三刀都遵循「只剔不补 + dropped 归因可见」的既有约定（回填席位 = 用更弱条目换跳过，
 * 总量不降反升——2026-10-15 首版实测 #12/#17 双红教训）。只作用于**本桶**候选
 * （c.srcBucket undefined）：台账/recentWrites 的 id 都在本桶编号空间，父桶同名 id 是
 * 另一篇日记，误伤概率虽小但零容忍。 */

/**
 * §2 修法3：写入回声冷却——本会话刚写入的条目在冷却窗内不占席位。
 *
 * 机理（11 例两会话实锤，PLAN §2）：memo_write 的 tool-call 参数携带全文 → 内容已在
 * 上下文里；但条目级去重只反查**注入块** blockHash，拦不住「写入→下个请求边界以
 * 召回形态注回」（D331 写入 7 秒注回）。写入行为本身推高时效/KNN 排名，密集产出期
 * 每次写入都触发一次纯冗余注入。冷却判据 = SessionState.recentWrites（**本会话自己的
 * 写入**；D334 反例：子代理写入对父会话是 delegation 目标，不冷却）。
 */
export function filterRecentWriteEcho(
  selected: readonly RecallCandidate[],
  state: SessionState,
  cooldownMs: number,
  now = Date.now(),
): { kept: RecallCandidate[]; echoed: Array<{ id: number; title: string }> } {
  const kept: RecallCandidate[] = []
  const echoed: Array<{ id: number; title: string }> = []
  if (cooldownMs <= 0 || state.recentWrites.length === 0) {
    return { kept: [...selected], echoed }
  }
  for (const c of selected) {
    if (c.srcBucket === undefined) {
      const inCooldown = state.recentWrites.some(
        // fileId>0 守卫：tools.ts 无 fileId 时记 -1 哨兵，不参与 fileId 匹配（chunkId 匹配仍精确）。
        (w) => now - w.at < cooldownMs && ((w.fileId > 0 && w.fileId === c.fileId) || w.chunkId === c.id),
      )
      if (inCooldown) {
        echoed.push({ id: c.id, title: c.title })
        continue
      }
    }
    kept.push(c)
  }
  return { kept, echoed }
}

/** §2 修法2：过注入判定窗（24h；本会话口径）。 */
export const OVER_INJECT_WINDOW_MS = 24 * 3_600_000
/** §2 修法2：主动使用豁免窗（7d 内被 memo_recall 主动召回过 = 证明有引用价值，不剔）。 */
export const OVER_INJECT_ACTIVE_EXEMPT_MS = 7 * 24 * 3_600_000

/**
 * §2 修法2：条目级注入频次上限——**本会话** 24h 窗内已注入 ≥2 次且 7d 无主动召回 → 不占席位。
 *
 * 计窗口径 = SessionState.audits（本会话每次真注入的 selectionKeys+at）——首版用桶级台账
 * recentP 计窗，验收实测**跨会话误伤**：同桶多会话互相累计（他会注入对「本会话重复」判据
 * 是噪声——别的会话注入过不代表本会话上下文里有）；生产目标形态是 D3@常识库**单会话**跨
 * 压缩 7 连注。台账（ledger）只承担「主动召回豁免」——active 是价值证明，跨会话成立。
 *
 * 「未产生引用」的工程代理：台账无真·引用追踪，近期主动召回过 = 模型曾为它深挖（价值已证）；
 * 纯被动反复出现 = 每次都是零收益重播。
 */
export function filterOverInjected(
  selected: readonly RecallCandidate[],
  state: SessionState,
  homeBucket: string,
  ledger: Map<number, UsageEntry> | null,
  now = Date.now(),
  windowMs = OVER_INJECT_WINDOW_MS,
  activeExemptMs = OVER_INJECT_ACTIVE_EXEMPT_MS,
): { kept: RecallCandidate[]; overInjected: Array<{ id: number; title: string }> } {
  const kept: RecallCandidate[] = []
  const overInjected: Array<{ id: number; title: string }> = []
  const windowKeys = new Map<string, number>()
  for (const a of state.audits) {
    if (now - a.at >= windowMs) continue
    for (const k of a.selectionKeys) windowKeys.set(k, (windowKeys.get(k) ?? 0) + 1)
  }
  if (windowKeys.size === 0) return { kept: [...selected], overInjected }
  for (const c of selected) {
    if (c.srcBucket === undefined) {
      const n = windowKeys.get(candidateKey(c, homeBucket)) ?? 0
      const e = ledger?.get(c.fileId)
      const activeExempt = !!e && e.active > 0 && e.lastActiveAt !== null && now - e.lastActiveAt < activeExemptMs
      if (n >= 2 && !activeExempt) {
        overInjected.push({ id: c.id, title: c.title })
        continue
      }
    }
    kept.push(c)
  }
  return { kept, overInjected }
}

export const WEAK_SIGNAL_KNN_GUARD = 0.7

/**
 * §4 修法③：无锚无拓扑且 knn 弱的条目不占席位（「搭主题便车」形态：D31/D33 在元操作期
 * 被查询场词汇带进池，anchor=+0.000 topology=+0.000）。护栏：本批 top-1 与 knnScore ≥
 * WEAK_SIGNAL_KNN_GUARD 的强命中豁免——纯 knn 的高价值命中（D323/D304 形态）不误杀。
 */
export function filterWeakSignal(
  selected: readonly RecallCandidate[],
): { kept: RecallCandidate[]; weak: Array<{ id: number; title: string }> } {
  const kept: RecallCandidate[] = []
  const weak: Array<{ id: number; title: string }> = []
  for (let i = 0; i < selected.length; i++) {
    const c = selected[i]!
    if (i > 0 && !c.floorPulled && c.anchorBonus <= 0 && c.topologyBonus <= 0 && c.knnScore < WEAK_SIGNAL_KNN_GUARD) {
      weak.push({ id: c.id, title: c.title })
      continue
    }
    kept.push(c)
  }
  return { kept, weak }
}

/** §4 修法①：元操作工具集（这些调用本身构成「会话管理」而非任务语义）。 */
export const META_TOOL_NAMES: ReadonlySet<string> = new Set([
  'compress',
  'decompress',
  'acp_status',
  'search_context',
])

/**
 * §4 修法①：元操作窗口判定——最近 lookback 条**带工具调用**的 assistant 消息里，
 * 工具调用全部属于元操作类（compress/acp_status/search_context/读 session 文件的 bash）
 * → true。出现任何一条任务语义工具即否决。证据：元操作期被动召回 0/4 命中（03:37 考古
 * D32/D301、行 5312 D31、13:15 context-loss-recovery 期 D33、D3@常识库 anchor=+0.000 入池）。
 */
export function isMetaOperationWindow(rawMsgs: readonly unknown[], lookback = 3): boolean {
  let seen = 0
  for (let i = rawMsgs.length - 1; i >= 0 && seen < lookback; i--) {
    const m = rawMsgs[i] as { role?: string; content?: unknown }
    if (m.role !== 'assistant') continue
    const content = m.content
    if (!Array.isArray(content)) continue
    const calls = content.filter(
      (b) => !!b && typeof b === 'object' && (b as { type?: string }).type === 'tool-call',
    )
    if (calls.length === 0) continue
    seen += 1
    for (const c of calls) {
      const name = String((c as { name?: string }).name ?? '')
      if (META_TOOL_NAMES.has(name)) continue
      if (name === 'bash') {
        const args = String(JSON.stringify((c as { arguments?: unknown }).arguments ?? ''))
        if (args.includes('.dsh/sessions')) continue // 会话考古（读 session 文件）也算元操作
      }
      return false
    }
  }
  return seen > 0
}

/** §3 修法5：等待窗口信号（job_id 可空——bash sleep 轮询没有 job 名）。 */
export interface WaitingSignal {
  jobId: string | null
}

/** §3 修法5：sleep 判定为「等待」的秒数下限（sleep 0.5 是正常节奏，sleep 30+ 是等后台）。 */
export const WAITING_SLEEP_SECONDS = 20

/** §3 修法5：等待锚的最小步距（距上次写入/提醒 ≥3 步才在等待窗口催——刚写完不连拍）。 */
export const WAITING_NUDGE_MIN_STEPS = 3

/**
 * §3 修法5：等待窗口检测——最近一条 assistant 消息的工具调用是 `job_output`（等待语义
 * 内建）或 bash 且命令含 ≥WAITING_SLEEP_SECONDS 秒的 sleep（轮询等待）→ 等待中。
 * 证据（PLAN §3 修法 5）：模型两次自发在等待窗口写日记（长会话 09:15 / 短会话 14:57），
 * 而虚高增量催写在同一窗口被无视——等待才是写日记的真时机。
 */
export function detectWaitingWindow(log: readonly unknown[]): WaitingSignal | null {
  for (let i = log.length - 1; i >= 0; i--) {
    const m = log[i] as { role?: string; content?: unknown }
    if (m.role !== 'assistant') continue
    const content = m.content
    if (!Array.isArray(content)) return null // 最近一条 assistant 无工具调用（纯汇报）→ 非等待
    const calls = content.filter(
      (b) => !!b && typeof b === 'object' && (b as { type?: string }).type === 'tool-call',
    )
    if (calls.length === 0) return null
    for (const c of calls) {
      const name = String((c as { name?: string }).name ?? '')
      if (name === 'job_output') {
        const jid = (c as { arguments?: { job_id?: unknown } }).arguments?.job_id
        return { jobId: typeof jid === 'string' && jid ? jid : null }
      }
      if (name === 'bash') {
        const args = (c as { arguments?: { command?: unknown } }).arguments
        const cmd = typeof args?.command === 'string' ? args.command : String(JSON.stringify(args ?? ''))
        if (/\bsleep\s+(\d+(?:\.\d+)?)/.test(cmd)) {
          const secs = Number(RegExp.$1)
          if (secs >= WAITING_SLEEP_SECONDS) return { jobId: null }
        }
      }
    }
    return null
  }
  return null
}

/**
 * 取消息流里最近一次 ACP 压缩的 compactionId（无则 null）。
 * 压缩消息 = user 角色、source.kind='plugin'、plugin='compact'、带 compactionId。
 * 新 id 出现 = 刚发生过压缩 → 旧注入块可能已被折进摘要，正是记忆最脆弱的时刻。
 */
function latestCompactionId(msgs: unknown[]): string | null {
  for (let i = msgs.length - 1; i >= 0; i--) {
    const src = (msgs[i] as { source?: { plugin?: string; compactionId?: string } })?.source
    if (src?.plugin === 'compact' && typeof src.compactionId === 'string' && src.compactionId) return src.compactionId
  }
  return null
}

/* ── 降级可见化（2026-10-14，D214）────────────────────────────────────────────
 * 基础设施失败（嵌入超时 / 跳闸 / 端点 400 / 查询场构造失败）会让整轮注入**静默消失**：
 * 模型只看到「这轮没有记忆」，既不知道失败了，也不会退而求其次主动 memo_recall。
 * 生产实锤（session-df68235a 15:28:21 / 15:29:48）：用户必须人工提醒「去记忆桶里查」
 * 才补上召回——沉默的代价就是这条人工提醒。
 *
 * 只对**基础设施失败**发；正常的选择性不注入（门控不过 / 同集合已注入 / 空库）不发。
 * 节流：回合首发必发（那正是「这轮没记忆」的时刻，静默它等于把老毛病原样留住）；
 * 自主态节律（每 N 步一次）按 RECALL_NOTICE_MIN_SPACING_MS 节流，防长任务里刷屏。 */
export const RECALL_NOTICE_MIN_SPACING_MS = 5 * 60_000

/** 该 fallbackReason 是否属「通道故障」（而非「按设计不注入」）。 */
export function isRecallInfrastructureFailure(reason: string | null | undefined): boolean {
  if (!reason) return false
  // 实测取值：'embed-timeout: …' / 'embed-failed: …'（含 embed-circuit-open、embed-not-configured）
  // / 'native-unavailable' / 'empty-query-field'（查询场构造异常 = 插件自身故障，同样不该沉默）。
  return reason.startsWith('embed-') || reason === 'native-unavailable' || reason === 'empty-query-field'
}

/** 记账：基础设施失败累加连续失败数（成功路径把它清零，见 buildTailInjection 末段）。 */
export function noteRecallFailure(state: SessionState, reason: string | null | undefined): void {
  if (isRecallInfrastructureFailure(reason)) state.recallFailureStreak += 1
}

/** 该不该发「召回未生效」通知；发则推进节流时钟并返回文案，否则 null。 */
export function recallFailureNotice(
  state: SessionState,
  bucket: string,
  isTurnStart: boolean,
  now = Date.now(),
): string | null {
  const reason = state.lastFallbackReason
  if (!isRecallInfrastructureFailure(reason)) return null
  if (
    !isTurnStart &&
    state.lastRecallNoticeAt > 0 &&
    now - state.lastRecallNoticeAt < RECALL_NOTICE_MIN_SPACING_MS
  ) {
    return null
  }
  state.lastRecallNoticeAt = now
  state.lastRecallNoticeReason = reason
  return renderRecallNotice(reason!, bucket, Math.max(1, state.recallFailureStreak))
}

/**
 * 产出一段尾注入文本；返回 `null` 表示**不注入**（门控不过 / 无候选 / 失败降级）。
 * 本函数永不抛——调用方（pre-step）另有 try/catch 兜底。
 *
 * `claimed` 必须传 `agent/pre-step` 载荷里的 `payload.messages`——见下方时序铁律。
 */export async function buildTailInjection(
  deps: InjectorDeps,
  agent: AgentLike,
  turn: number,
  step: number,
  claimed: unknown[] = [],
): Promise<string | null> {
  const sessionId = agent.session?.id
  if (!sessionId) return null
  const state = getSession(sessionId, agent.session?.header?.cwd ?? null)
  const cwd = resolveCwd(agent, state)
  const workspace = deps.getWorkspace(cwd)
  const logger: Logger = workspace.logger

  // 同一 (turn, step) 只做一次（并发会话各自独立，互不串扰）
  if (turn < state.lastTurn || (turn === state.lastTurn && step <= state.lastStep)) return null

  // ★ pre-step 时序铁律（试运行实测踩坑）：本轮 claimed 消息是在 `preStep()` **返回之后**
  //   才由 `step()` 写进会话日志的（dsh-agent-loop/lib/index.js:1028
  //   `if (firstAttempt) for (const message of decision.messages) this.session.append("user/message", message, ...)`）。
  //   所以 pre-step 瀑布期间 `deriveMessages()` 只有**历史**，不含当前这条：
  //     · 首轮 → 历史为空 → 查询场为空 → 永远 empty-query-field，一次都不注入；
  //     · 后续轮 → 门控跑在上一轮的话上，当前这句被整个忽略。
  //   正确取法 = 历史（deriveMessages）+ 本轮 claimed（payload.messages），两者不重叠。
  let history: unknown[] = []
  let rawHistory: unknown[] = []
  try {
    rawHistory = agent.session.deriveMessages() ?? []
    history = rawHistory.filter(isDialogMessage)
    // 漂移可观测（D214）：白名单一旦漏掉新的「真人意图」来源，查询场会变瘦却不报警。
    const exclusions = queryFieldExclusionStats(rawHistory)
    if (exclusions) logger.info(`query-field-excluded bucket=${workspace.paths.bucket} ${exclusions} session=${sessionId}`)
  } catch (e) {
    logger.warn(`derive-messages-failed: ${String((e as Error)?.message ?? e)}`)
    return null
  }
  const claimedMsgs = (claimed ?? []).filter(isClaimedMessage)

  /* ── 注入时机策略（docs/PLAN-2026-09-13-自主态记忆优化.md 第一刀）：
   *    回合首发（step=1 或 claimed 带新用户输入）/ 自主态节律（每 N 步）/ 压缩事件（立即+绕过去重）。
   *    「新用户输入」只认真人：注入行/队友 relay/时钟/技能推荐不是用户说话
   *    （见 NON_USER_SOURCE_KINDS；2026-10-28 会话 4b71d96c 实测 55/95 次注入
   *    由注入行触发，其中一步的 claimed 只有一条 memo-river 块）。 */
  const every = deps.config.inject.autonomousInjectEverySteps
  const hasFreshUserInput = (claimed ?? []).some(isRealUserMessage)
  const isTurnStart = step === 1 || hasFreshUserInput
  /* 票06（recall-quality-0916）：写侧会话形态信号——把本步 injectMode 持久化到
   * SessionState，写工具（memo_write/update/approve）execute 时可读，做 hub 闸门
   * 场景化（autonomous 会话写已枢纽化 Tag 升级处理）。放在时序闸（:191 同步去重）
   * 之后、节流闸（:223 无事早退）之前：无论本步是否真注入，形态都要最新。 */
  state.lastInjectMode = isTurnStart ? 'interactive' : 'autonomous'
  const compactionId = latestCompactionId([...rawHistory, ...(claimed ?? [])])
  const compactionFired = compactionId !== null && compactionId !== state.lastCompactionId
  if (compactionId !== null) state.lastCompactionId = compactionId
  const cadenceDue =
    every > 0 && !isTurnStart && (state.lastAutoTurn !== turn || step - state.lastAutoStep >= every)
  if (!isTurnStart && !cadenceDue && !compactionFired) return null
  /* §4 修法①（2026-10-17）：元操作窗口抑制——最近几步全在 compress/acp_status/会话考古时，
   * 查询场词汇就是元操作词汇，召回会被带偏（实测元操作期 0/4 命中：03:37 考古注入
   * D32/D301、行 5312 D31、13:15 context-loss-recovery 期 D33，全部零相关）。
   * 只压自主态节律与压缩重注（!isTurnStart）：回合首发带新用户输入 = 新任务语义，不压。
   * 在 federatedRecall 之前短路——省的正是这轮白花的 embed 调用。 */
  if (
    deps.config.inject.metaWindowSuppress &&
    !isTurnStart &&
    isMetaOperationWindow([...rawHistory, ...(claimed ?? [])])
  ) {
    state.skippedCount += 1
    state.lastFallbackReason = 'meta-window'
    logger.info(
      `inject-skip bucket=${workspace.paths.bucket} reason=meta-window turn=${turn} step=${step} session=${sessionId}`,
    )
    return null
  }
  if (!isTurnStart) state.autoAttemptsSinceInject += 1
  state.lastAutoTurn = turn
  state.lastAutoStep = step
  state.lastTurn = turn
  state.lastStep = step

  const msgs = [...history, ...claimedMsgs]
  // 票07：压缩事件触发时，查询锚取压缩消息之后的首段真实内容——压缩摘要概括整轮旧主题，
  // 相似度会被摊平、把选材钉在旧热点上（2026-09-14 生产实锤：压缩联动注入了昨日 GUI 族
  // 日记，漏掉 3 分钟前刚写的最相关篇）。压缩后无内容则退回全窗口。
  let queryMsgs = msgs
  if (compactionFired) {
    let ci = -1
    for (let i = msgs.length - 1; i >= 0; i--) {
      const src = (msgs[i] as { source?: { plugin?: string } })?.source
      if (src?.plugin === 'compact') {
        ci = i
        break
      }
    }
    if (ci >= 0 && ci + 1 < msgs.length) queryMsgs = msgs.slice(ci + 1)
  }
  const recent = queryMsgs.filter(isQueryFieldMessage).map(messageText)

  /** 门控专用（与检索窗口解耦）：优先本轮 claimed 里最后一条**真人**消息，其次回落到历史。
   *  这里必须排除注入行：claimed 里最后一条 user 常常是 time-context / agent-message /
   *  自己的回忆块，拿它当用户原文 = 门控锚漂移（2026-10-28 4b71d96c 实测）。 */
  let currentUserText = ''
  for (const pool of [claimedMsgs, history]) {
    for (let i = pool.length - 1; i >= 0; i--) {
      if (isRealUserMessage(pool[i])) {
        /* 长度上限（2026-12-07，实测 embed-http-400 的根因）：
         * 这条文本会作为**门控锚**原样送进嵌入端点（recall.ts 的 anchorTexts），
         * 而嵌入模型吃的是 **token** 不是字符——实测同一端点 bge-m3：
         *   中文 8,500 字（~8,500 tok）→ 200；中文 10,290 字 → **400**
         *   英文 50,000 字符（~9,000 tok）→ 200；英文 100,000 字符 → 400
         * 即上限落在 ~9k–10k token。中文几乎一字一 token，所以「上万字的用户消息」
         * 会直接把整轮注入打成 embed-failed（Promise.all 全有或全无）。
         * queryField 有 slice(-4000)、助手锚有 slice(0,1200)，唯独这里没有上限。
         * 取 8192：既覆盖本轮实测通过区（9,200 字仍 200），又留出足够余量；
         * 门控只需判断「这轮该不该注入」，最近 8192 字足够。保留尾部 = 越近越相关。 */
        currentUserText = messageText(pool[i]).trim().slice(-8192)
        break
      }
    }
    if (currentUserText) break
  }

  /** 票⑧ 助手锚：最近一条 >150 字助手消息的前 1200 字（校准口径 = probe-gate-calibration.mjs 的 gA）。 */
  let gateAssistantText = ''
  if (deps.config.inject.gateAssistantAnchor) {
    for (let i = msgs.length - 1; i >= 0; i--) {
      if ((msgs[i] as { role?: string }).role !== 'assistant') continue
      const t = messageText(msgs[i]).trim()
      if (t.length > 150) {
        gateAssistantText = t.slice(0, 1200)
        break
      }
    }
  }

  const queryField = buildQueryField(recent, deps.config.inject.queryLookback)
  if (!queryField) {
    state.skippedCount += 1
    state.lastFallbackReason = 'empty-query-field'
    noteRecallFailure(state, 'empty-query-field')
    // 带够诊断：这类“静默不注入”必须一次就能定位（§1 不变量 6）。
    logger.info(
      `${renderSkipNotice({ fallbackReason: 'empty-query-field' } as never, workspace.paths.bucket)} ` +
        `turn=${turn} step=${step} history=${history.length} claimed=${claimedMsgs.length} session=${sessionId}`,
    )
    return null
  }

  /* 桶继承（inherit-0928）：主桶照常全管线，父桶同一份 options 各自过自己门控后轮转补位。
   * 解析失败/无配置 → parents 为空，行为与单桶逐字一致。 */
  const inheritParents = openInheritedBuckets(workspace, deps.config)
  /* 条目级去重（2026-10-15）：所需的「仍在上下文里的条目键」在**渲染前**才算（见下方
   * 集合级 → 条目级的顺序注释）；这里不预先算，避免强刷时白算一轮。 */
  const fed = await federatedRecall(
    workspace,
    inheritParents,
    queryField,
    recallOptions(
      deps.config,
      `${sessionId}#${turn}.${step}`,
      deps.config.inject.gateOnCurrentMessage ? currentUserText : '',
      gateAssistantText,
    ),
  )
  const outcome = fed.outcome

  // §7.3 ③④：把 Ω 与召回足迹记进 kv_store（体检素材），无论是否注入——继承链上每桶各自记账。
  // SIGBUS 防护：recall 的闸已随其返回释放，这里裸写 store 可能撞上守护轮的原生重建，
  // 故每桶各持自己的工作区串行闸（fed.parts 可能跨桶）。
  // §2 修法2（2026-10-17）：顺路读回本桶使用台账（滑动窗注入频次判据）；读失败 → null，
  // 过注入滤刀降级为 no-op（绝不因台账问题丢注入）。
  let homeLedger: Map<number, UsageEntry> | null = null
  try {
    await workspace.withDb(async () => {
      homeLedger = readUsageLedger(workspace.store)
    })
    /* Critic 传感器（2026-10-19）：消费**上一轮**留下的待判集——若本轮用户提出纠偏，
     * 对上一轮真正注入的条目记一次 hurt。判定必须是 deterministic 的（`src/hurt.ts`）：
     * Ratchet 证明 LLM 裁判把失败判成通过会置换淘汰统计量且无法校正。 */
    const pending = state.pendingHurt
    if (pending) {
      try {
        const targets = hurtTargets(pending, currentUserText, turn)
        if (targets.length > 0) {
          await workspace.withDb(async () => {
            recordHurt(workspace.store, targets)
          })
          logger.info(
            `critic-hurt bucket=${workspace.paths.bucket} n=${targets.length} ` +
              `turn=${turn} ofTurn=${pending.turn} session=${sessionId}`,
          )
        }
      } catch (e) {
        logger.warn(`critic-hurt-failed: ${String((e as Error)?.message ?? e)}`)
      }
      /* 每轮只判一次：判定后立即清空（无论是否命中）。 */
      state.pendingHurt = null
    }

    for (const part of fed.parts) {
      await part.workspace.withDb(async () => {
        recordOmega(part.workspace.store, part.outcome.omega, part.outcome.regime ?? '')
        /* 注意：`passive` 记账**不在这里**——它必须发生在全部滤刀之后、渲染成功之后，
         * 否则台账记的是「入选」而不是「送进上下文的」（实测虚高 1.41×，
         * 见 UPGRADE-PLAN-v2 G1 与本文件下方 render 之后的记账点）。 */
      })
    }
  } catch (e) {
    logger.warn(`record-health-failed: ${String((e as Error)?.message ?? e)}`)
  }

  // 入选集合去重：同一组日记连续注入没有新信息，只是把同样的 700+ 字再堆一份。
  // 实测：`ids=D1,D2,D4` 在 40 分钟里连注 6 次（12:45→13:24），文本各不相同 ——
  // 只差 Ω 的小数位。**所以去重的键必须是入选集合，不是块文本**（按文本去重一次都
  // 省不下来）。
  // 但跳过有个前提：旧块还在上下文里。注入块会随会话日志一直留着，可**压缩会把它
  // 折进摘要** —— 那时再跳过就等于静默丢记忆（§1 不变量 6）。故加 dedupeRefreshTurns：
  // 即使集合没变，隔了这么多回合也强制重注一次。
  // 桶继承：键必须带桶名命名空间——各桶 id 独立自增，D1@本桶与D1@父桶是两篇日记。
  const selectionKey = outcome.selected
    .map((c) => candidateKey(c, workspace.paths.bucket))
    .sort()
    .join(',')
  const refreshDue =
    compactionFired ||
    (deps.config.inject.dedupeRefreshTurns > 0 &&
      (turn - state.lastInjectTurn >= deps.config.inject.dedupeRefreshTurns ||
        (!isTurnStart && state.autoAttemptsSinceInject >= deps.config.inject.dedupeRefreshTurns)))
  /* ★ 顺序即语义（2026-10-15；2026-10-17 §2 修法1 修订）：集合级判据**先于**条目级、也先于渲染。
   * 理由：两者会同时命中静态会话（集合不变 = 成员必然也在场），集合级是更省、理由更准
   * 的那条；让它先说话，「identical-selection」这条既有可观测语义才不会被条目级吞掉。
   * 强刷（refreshDue：压缩后 / 隔了 N 回合）只越过**集合级**短路——强刷是显式意图，
   * 但条目级在场判据（blockHash 反查真消息）对强刷同样成立：压缩真吃掉的块不在
   * rawHistory → 自动允许重注；还在请求里的条目被剔（§2 修法1：强刷不再整批重放，
   * 「压缩泵」25 次压缩=25 次强刷重注的循环由这一刀断开）。 */
  if (
    deps.config.inject.dedupeSelection &&
    selectionKey &&
    selectionKey === state.lastSelectionKey &&
    !refreshDue
  ) {
    state.skippedCount += 1
    state.lastFallbackReason = 'identical-selection'
    logger.info(
      `inject-skip bucket=${workspace.paths.bucket} reason=identical-selection ` +
        `ids=${outcome.selected.map((c) => (c.srcBucket ? `D${c.id}@${c.srcBucket}` : `D${c.id}`)).join(',')} ` +
        `chars=${renderInjection(outcome, workspace.paths.bucket)?.length ?? 0} ` +
        `sinceLastInject=${turn - state.lastInjectTurn} turns injectMode=${isTurnStart ? 'interactive' : 'autonomous'} session=${sessionId}`,
    )
    return null
  }

  /* 条目级去重（2026-10-15）：把**还在上下文里**的条目从这次注入里剔掉。
   *
   * 为什么还需要它：集合级判据只在入选集合**完全不变**时生效；集合一变
   * （{A,B,C} → {A,B,D}）它就失效，A、B 被整块重注一遍——HANDOFF 记的
   * 「同 3 条记忆一场会话被注 9 次」正是这个形状（每条重复都是零收益、全价成本）。
   *
   * ★ 只剔不补（**不**用后位候选回填空出的席位）：回填会把「跳过」变成「每轮注入更弱的
   * 新条目」，总注入量不降反升，正与本刀「停止为已在眼前的东西付费」的初衷相反；
   * 而且会改写集合级去重与步维刷新两条既有语义（2026-10-15 首版实测：主套件 #12/#17 双红）。
   * 真正要救的是**部分重叠**那一半：{A,B,C}→{A,B,D} 时只注入 D。
   *
   * 可见性判据是**真消息在场**（blockHash 反查），不是轮数近似——块被压缩折走后
   * 自动允许重注，不静默丢记忆。
   *
   * §2 修法1（2026-10-17）：**强刷（refreshDue）不再越过本刀**。旧语义在 refreshDue 时
   * liveKeys=null → 整批无条件重放——高频压缩会话里形成「压缩→强刷重注→再被压缩吃掉→
   * 再强刷」的泵（生产实证 25 次压缩=315 条次注入/去重 150 条，D3@常识库 7 连注）。
   * blockHash 反查对强刷同样精确：真被压缩吃掉的条目不在 rawHistory → 自然放行重注；
   * 还在请求里的条目被剔。 */
  const liveKeys = deps.config.inject.dedupeLiveEntries
    ? liveInjectedKeys([...rawHistory, ...(claimed ?? [])], state)
    : null
  const kept: { kept: RecallCandidate[]; duplicated: Array<{ id: number; title: string; reason: string }> } =
    liveKeys && liveKeys.size > 0
      ? filterLiveDuplicates(outcome.selected, liveKeys, workspace.paths.bucket)
      : { kept: [...outcome.selected], duplicated: [] }

  /* G3 语料有效性（2026-10-15）：**已被取代**的条目也不注入——它们不是「已在眼前」（信息没丢），
   * 而是「结论已不是当前事实」（信息是错的，更危险）。放在去重**之后**：
   * 两刀都在同一处收口，`dropped` 归因合并进同一条「未注入明细」行。
   * 强刷（refreshDue）**不**越过这一刀——与去重不同：强刷的理由是「在场判据可能漏判」，
   * 而「结论已过期」不会因为隔了 8 回合就重新成立。 */
  const live: { kept: RecallCandidate[]; duplicated: Array<{ id: number; title: string; reason: string }> } =
    kept.kept.some((c) => c.supersededBy !== undefined)
      ? filterSuperseded(kept.kept)
      : { kept: kept.kept, duplicated: [] }

  /* §2 修法3 + 修法2 + §4 修法③（2026-10-17）：回声冷却 → 过注入频次 → 弱信号护栏。
   * 三刀同遵循「只剔不补 + dropped 归因可见」；全部**无条件**生效（强刷也不豁免——
   * 回声的内容在本会话写入参数里在场、过注入的重复不因压缩重新有价、弱信号不因压缩变强）。 */
  const echoOut = filterRecentWriteEcho(live.kept, state, deps.config.inject.writeEchoCooldownMs)
  const overOut = deps.config.inject.overInjectSuppress
    ? filterOverInjected(echoOut.kept, state, workspace.paths.bucket, homeLedger)
    : { kept: echoOut.kept, overInjected: [] as Array<{ id: number; title: string }> }
  const weakOut = deps.config.inject.weakSignalFloorSuppress
    ? filterWeakSignal(overOut.kept)
    : { kept: overOut.kept, weak: [] as Array<{ id: number; title: string }> }
  const removed = [
    ...kept.duplicated,
    ...live.duplicated,
    ...echoOut.echoed.map((d) => ({ ...d, reason: 'recently-written-echo' })),
    ...overOut.overInjected.map((d) => ({ ...d, reason: 'over-injected-window' })),
    ...weakOut.weak.map((d) => ({ ...d, reason: 'no-anchor-no-topology' })),
  ]

  const effective: RecallOutcome =
    removed.length === 0
      ? outcome
      : {
          ...outcome,
          selected: weakOut.kept,
          dropped: [...outcome.dropped, ...removed],
        }

  /* ═══ P0b 判别式决策重排（2026-10-16）：8122 chinese-decision-0.8b 的轮内重排接缝 ═══
   *
   * 设计红线（docs/PLAN-2026-10-15 §P0b 实测判据）：
   * · **纯轮内重排**——不与检索分加权融合（RRF 0.333 vs 纯重排 0.431，11 个 RRF 列几乎全低）；
   * · **不当阈值/硬门**——p 只用于排序与日志（概率区间 [0.02,0.81]、8/9 问法分箱非单调）；
   * · **空上下文先判空**——短 state 跳过（61/185 state 空时 AUC 0.43-0.66）；
   * · **off = 逐字节旧行为**：off 时零副作用（不发请求、不打日志），
   *   `finalOutcome === effective` 同引用直通渲染。负对照 =
   *   scripts/acceptance-decision-rerank.mjs 用**改动前 lib** 录制的 fixture 逐位比对。
   *
   * 打分口径 = 逐候选 ⑥ 是非题（p「会改变我下一步做法吗」降序，与离线 gate2 逐字一致，
   * 见 src/decision.ts 头注释）；并发 ≤2、超时不重试、整批 deadline（延迟预算指令）。
   *
   * shadow（观测档）**绝不 await**：inject 行在打分完成前已打印，p 只能落**独立的
   * `inject-decision mode=shadow` 后续行**；on（生效档）await 重排后再渲染，inject 行
   * 行尾追加 `decisionP=… decisionRerank=on`（ids= 口径不动——off 逐位一致红线）。 */
  let finalOutcome: RecallOutcome = effective
  let decisionSuffix = ''
  const decisionMode = deps.config.inject.decisionRerank
  if (decisionMode !== 'off' && effective.selected.length > 1) {
    const stateText = queryField // buildQueryField 已是 tail-4000 定标口径（recall.ts:245-252）
    const keyOf = (c: RecallCandidate) => candidateKey(c, workspace.paths.bucket)
    const dForm = (c: RecallCandidate) => (c.srcBucket ? `D${c.id}@${c.srcBucket}` : `D${c.id}`)
    if (shouldSkipDecision(stateText)) {
      logger.info(
        `decision-skip bucket=${workspace.paths.bucket} mode=${decisionMode} reason=state-too-short chars=${stateText.trim().length} session=${sessionId}`,
      )
    } else {
      const top = effective.selected.slice(0, deps.config.inject.decisionTopN)
      const cands: DecisionBatchCandidate[] = top.map((c) => ({ key: keyOf(c), d: dForm(c), title: c.title, body: c.body }))
      // 保底泳道（2026-10-16 用户令）：apiUrl+model 齐才启用；key 空=沿用 embed 保底 key（同 openrouter 家族）。
      // 配置不完整（有 apiUrl 无 model）显式告警不启用，不静默。
      const dfb = deps.config.inject
      const decisionFallback =
        dfb.decisionFallbackApiUrl && dfb.decisionFallbackModel
          ? {
              apiUrl: dfb.decisionFallbackApiUrl,
              apiKey: dfb.decisionFallbackApiKey || deps.config.embed.fallbackApiKey,
              model: dfb.decisionFallbackModel,
              timeoutMs: dfb.decisionFallbackTimeoutMs,
            }
          : undefined
      if (dfb.decisionFallbackApiUrl && !decisionFallback) {
        logger.warn(
          `decision-fallback-unconfigured apiUrl 已给但 model 为空——保底不启用（补 inject.decisionFallbackModel）`,
        )
      }
      const clientOpts = {
        endpoint: deps.config.inject.decisionEndpoint,
        timeoutMs: deps.config.inject.decisionTimeoutMs,
        logger,
        fallback: decisionFallback,
      }
      if (decisionMode === 'shadow') {
        // fire-and-forget：失败已由客户端记 decision-error，这里不 await、绝不抛。
        const t0 = Date.now()
        void scoreDecisionBatch(stateText, cands, clientOpts)
          .then((res) => {
            if (res.answered === 0) return // 全失败已记因；answered>0 才有观测价值
            logger.info(
              `inject-decision bucket=${workspace.paths.bucket} mode=shadow ids=${top.map(dForm).join(',')} ` +
                `decisionP=${top.map((c) => res.probs[keyOf(c)]?.toFixed(2) ?? 'n/a').join('/')} ` +
                `asked=${res.asked}/${cands.length} viaFallback=${res.fallbackAnswered} elapsedMs=${Date.now() - t0} session=${sessionId}`,
            )
          })
          .catch(() => {
            /* 不可达（客户端不抛）；防御性兜底 */
          })
      } else {
        // on：await 重排。部分成功（answered>0 但 < cands.length）也重排——无分候选沉尾保序。
        try {
          const res = await scoreDecisionBatch(stateText, cands, clientOpts)
          if (res.answered > 0) {
            finalOutcome = { ...effective, selected: rerankByDecision(effective.selected, res.probs, keyOf) }
            decisionSuffix = ` decisionP=${top.map((c) => res.probs[keyOf(c)]?.toFixed(2) ?? 'n/a').join('/')} decisionRerank=on viaFallback=${res.fallbackAnswered}`
          } else {
            logger.warn(
              `decision-degraded bucket=${workspace.paths.bucket} mode=on 顺序保持原样（asked=${res.asked} answered=0，失败已在上行记因）session=${sessionId}`,
            )
          }
        } catch {
          /* 不可达：scoreDecisionBatch 任何失败都返回空结果；防御性兜底保渲染 */
        }
      }
    }
  }

  // 方法层第一刀：methodContract 关闭时传 false ⇒ 渲染逐字节等于改动前。
  const text = renderInjection(finalOutcome, workspace.paths.bucket, deps.config.inject.methodContract)
  if (!text) {
    // 门控不过 / 无候选 / 基础设施失败 / **选中的全都在场或全部过期** → 不注入，带 fallbackReason（§6.3）。
    // 其中**基础设施失败**另发一条模型可见的短通知（见 recallFailureNotice）；
    // 'all-selected-already-in-context' 不在那个谓词里（去重成功不是降级）；
    // §2/§4 滤刀（回声/过注入/弱信号）清空时归因 'all-selected-filtered'（同样非降级）。
    const reason =
      outcome.fallbackReason !== null
        ? outcome.fallbackReason
        : outcome.selected.length > 0 && weakOut.kept.length === 0
          ? live.kept.length === 0
            ? 'all-selected-already-in-context'
            : 'all-selected-filtered'
          : outcome.fallbackReason
    state.lastFallbackReason = reason
    noteRecallFailure(state, reason)
    state.skippedCount += 1
    logger.info(`${renderSkipNotice({ ...finalOutcome, fallbackReason: reason }, workspace.paths.bucket)} session=${sessionId}`)
    return null
  }

  /* 使用台账 `passive` 的**正确记账点**（2026-10-19，UPGRADE-PLAN-v2 G1）：
   * 必须在此处——全部滤刀（回声/过注入/弱信号/去重/取代）已过、`renderInjection`
   * 已返回非 null。记的集合 = `finalOutcome.selected`，即**真正进了那段文本的条目**。
   *
   * 之前记在滤刀之前（按 `part.injectedFileIds` = 入选池），实测虚高 1.41×：
   * 648 轮日志列出 4402 席位、各滤刀剔 1275、实际渲染约 3127。虚高的台账会
   * ①让「未覆盖率/常用 top」失真 ②让 `selectionExposureCap` 罚错对象。
   * 记账失败不阻断注入（观测不能伤害主流程）。 */
  try {
    /* **按桶分组**：`srcBucket === undefined` 归主桶，带 `@桶名` 的归父桶。
     * 只记主桶会漏掉继承条目——实测本桶 654 轮 `inherited=` 合计 546 条次 / 4463 席位
     * = 12.1% 的渲染内容失去召回足迹，父桶台账从此冻结（第一版就踩了这个坑）。 */
    const byBucket = new Map<string, number[]>()
    for (const c of finalOutcome.selected) {
      const b = c.srcBucket ?? workspace.paths.bucket
      const list = byBucket.get(b) ?? []
      list.push(c.fileId)
      byBucket.set(b, list)
    }
    for (const part of fed.parts) {
      const ids = byBucket.get(part.workspace.paths.bucket)
      if (!ids || ids.length === 0) continue
      await part.workspace.withDb(async () => {
        recordUsage(part.workspace.store, ids, 'passive')
      })
    }
    logger.info(
      `rendered bucket=${workspace.paths.bucket} n=${finalOutcome.selected.length} ` +
        `buckets=${byBucket.size} ofSeats=${outcome.selected.length} session=${sessionId}`,
    )
  } catch (e) {
    logger.warn(`record-rendered-failed: ${String((e as Error)?.message ?? e)}`)
  }

  state.lastInjectionText = text
  state.lastSelectionKey = selectionKey
  state.lastInjectTurn = turn
  /* Critic 待判集（2026-10-19）：本轮真正注入的条目挂到会话状态，下一轮 pre-step
   * 用「用户是否纠偏」判定是否记 hurt。只收本桶（srcBucket undefined）——
   * 跨桶 id 在各自桶的编号空间里指向不同日记，误记会污染别的桶的台账。 */
  state.pendingHurt = {
    /* 源必须是**渲染集**（`finalOutcome`），不是滤刀前的 `outcome`——
     * 否则「被回声/去重/过注入滤掉的条目」也会被算进待判集，
     * 用户纠偏时给从未出现在上下文里的条目记 hurt（假 hurt，见 UPGRADE-PLAN-v2 D5 失效模式）。
     * 只收本桶：跨桶 id 在各自桶的编号空间里指向不同日记。 */
    fileIds: finalOutcome.selected.filter((c) => c.srcBucket === undefined).map((c) => c.fileId),
    turn,
    at: Date.now(),
  }
  state.autoAttemptsSinceInject = 0
  state.lastFallbackReason = null
  state.recallFailureStreak = 0
  state.lastCandidates = outcome.candidates
  state.injectedCount += 1
  state.audits.push({
    turn,
    step,
    blockHash: sha256(text),
    chars: text.length,
    tailIndex: null,
    totalMessages: null,
    assistantAfter: null,
    // 条目级去重的反查表：下一轮 liveInjectedKeys() 靠 blockHash 找到这些键。
    // 用渲染集：键的含义是「这一块里**真正有**哪些条目」，用入选池会把滤掉的也算进去。
    selectionKeys: finalOutcome.selected.map((c) => candidateKey(c, workspace.paths.bucket)),
    at: Date.now(),
  })
  // 长会话有界：审计只服务「本会话最近注入块的可见性反查」，200 条远超实际同时在场的块数。
  if (state.audits.length > 200) state.audits.shift()
  logger.info(
    `inject bucket=${workspace.paths.bucket} ids=${outcome.selected.map((c) => (c.srcBucket ? `D${c.id}@${c.srcBucket}` : `D${c.id}`)).join(',')} ` +
      `omega=${outcome.omega === null ? 'n/a' : outcome.omega.toFixed(3)} regime=${outcome.regime ?? '-'} ` +
      `mode=${outcome.mode} chars=${text.length} candidates=${outcome.candidateCount} dropped=${effective.dropped.length} ` +
      // 条目级去重的可见量（2026-10-15）：被剔的条目只出现在渲染块的「未注入明细」行里，
      // 桶日志看不见就没法量化本刀收益（统计 inject 行时会漏掉「注了几条、剔了几条」）。
      `deduped=${kept.duplicated.length}${kept.duplicated.length > 0 ? ` dedupedIds=${kept.duplicated.map((d) => `D${d.id}`).join(',')}` : ''} ` +
      // G3：被「已被取代」剔掉的条数（含废止）。与 deduped 分开计数，便于分别定标。
      `superseded=${live.duplicated.length}${live.duplicated.length > 0 ? ` supersededIds=${live.duplicated.map((d) => `D${d.id}`).join(',')}` : ''} ` +
      // §2/§4（2026-10-17）：回声冷却 / 过注入频次 / 弱信号护栏的可见量（口径与 deduped 同族）。
      `echoed=${echoOut.echoed.length}${echoOut.echoed.length > 0 ? ` echoedIds=${echoOut.echoed.map((d) => `D${d.id}`).join(',')}` : ''} ` +
      `overInjected=${overOut.overInjected.length}${overOut.overInjected.length > 0 ? ` overInjectedIds=${overOut.overInjected.map((d) => `D${d.id}`).join(',')}` : ''} ` +
      `weak=${weakOut.weak.length}${weakOut.weak.length > 0 ? ` weakIds=${weakOut.weak.map((d) => `D${d.id}`).join(',')}` : ''} ` +
      `inherited=${outcome.selected.filter((c) => c.srcBucket).length} ` +
      `injectMode=${isTurnStart ? 'interactive' : 'autonomous'}${compactionFired ? ' trigger=compaction' : ''} ` +
      `session=${sessionId} gate={passed:${outcome.gate.passed},maxKnn:${outcome.gate.maxKnn.toFixed(4)},` +
      `threshold:${outcome.gate.threshold},gateVector:${outcome.gate.gateVector},retrievalMaxKnn:${outcome.gate.retrievalMaxKnn.toFixed(4)}} ` +
      // P0b：on 档同步重排后行尾追加 p 值（off/shadow 不追加 ⇒ off 逐位一致红线不破）。
      `elapsedMs=${outcome.elapsedMs}${decisionSuffix}`,
  )
  return text
}

/**
 * 注入消息的 `source`。`kind` 必须是**产出方自有的非空字符串**：0.1.7 明确拒绝通用包装
 * `kind: 'plugin'`（dsh-session-format-v3-to-v4/src/message-sources.ts:10 的
 * `assertV4SourceRowAdmission`——老会话走 `rewritePluginSource` 会被改写成 `plugin:<name>`，
 * 新会话则直接抛 `format v4 message requires a producer-owned source kind`）。
 * 官方同款写法见 dsh-agent-instructions：`{ kind: 'agent-instructions', form: 'instructions', changes }`。
 *
 * 0.1.5 的类型 `MessageSource` 仍把 `kind` 定成 `'model' | 'user' | 'plugin' | 'tool'` 封闭联合，
 * 但其运行时校验只覆盖 system/assistant/tool 三类消息
 * （dsh-session/lib/index.js:939-951，`user/message` 直接放行），故 `'memo-river'`
 * 在**两个版本的运行时都合法**。此处的断言只为让 0.1.5 的过时类型通过编译，不代表取值受限。
 */
function injectionSource(form: 'recall' | 'notice', extra: Record<string, unknown> = {}): MessageSource {
  return { kind: 'memo-river', form, ...extra } as unknown as MessageSource
}

/** 组装注入消息（`form: 'recall'`：素材是从别处会话/日志里取出的记忆）。 */
export function createInjectionMessage(text: string): unknown {
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: injectionSource('recall'),
  })
}

/** 组装写入节律提醒消息（`form: 'notice'`：插件通知，非召回素材）。 */
export function createWriteNudgeMessage(text: string): unknown {
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: injectionSource('notice', { summary: 'memo-river 写入节律提醒' }),
  })
}

/**
 * 组装「嵌入链路降级」通知消息（2026-10-15 用户令：失败必须在不挡事的前提下**看得见、可复制**）。
 * 内容是完整排障文本（谁失败/错误原文/回退到哪/怎么查），用户复制走即可开工；有冷却防刷屏。
 */
export function createEmbedHealthMessage(text: string): unknown {
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: injectionSource('notice', { summary: 'memo-river 嵌入链路通知' }),
  })
}

/** 组装「召回未生效」通知消息（同 `form: 'notice'`：插件通知，非召回素材——不冒充用户的话）。 */
export function createRecallNoticeMessage(text: string): unknown {
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: injectionSource('notice', { summary: 'memo-river 召回未生效通知' }),
  })
}

/** 识别消息里的 memo_write 工具调用（写入时钟的工程锚点——不靠模型承诺）。 */
function hasMemoWriteCall(message: unknown): boolean {
  const content = (message as { content?: unknown })?.content
  if (!Array.isArray(content)) return false
  return content.some(
    (block) =>
      !!block &&
      typeof block === 'object' &&
      (block as { type?: string }).type === 'tool-call' &&
      (block as { name?: string }).name === 'memo_write',
  )
}

/* ── 票05（recall-quality-0916）：委托场景探针 ──────────────────────────────
 * c9f838ba 取证：父 22:25 派 26 子代理前落的 D3/D4 成为它们的检索基底——扇出在飞时
 * 写入价值最大，nudge 要换「先落盘：兄弟代理可立即召回」变体。两个信号：
 *   ① session.header.delegationDepth > 0（本会话自身是被派的孩子——DSH 派发时盖章）；
 *   ② 会话日志增量里出现委托工具调用（subagent/workflow/send_message 等，DSH 默认
 *      toolName；与 memo_write 同形态的 tool-call 块）。
 * 闩锁语义：见委托调用 → delegationActive=true；见 memo_write（进展已落盘）→ false。
 * 与既有 memo_write 增量扫描（lastObservedLogLength 游标）共用范围，独立成趟——
 * 既有那趟撞到 memo_write 会 break，本趟必须看全序（先写后派的批次要正确再闩上）。 */
export const DELEGATION_TOOL_NAMES: ReadonlySet<string> = new Set([
  'subagent',
  'subagent_fork',
  'workflow',
  'send_message',
  'agent_send',
  'ralph',
  // 0.2.1 工具名：子代理续聊改 message_agent，Team 组建改 spawn_teammate
  'message_agent',
  'spawn_teammate',
])

function hasDelegationCall(message: unknown): boolean {
  const content = (message as { content?: unknown })?.content
  if (!Array.isArray(content)) return false
  return content.some(
    (block) =>
      !!block &&
      typeof block === 'object' &&
      (block as { type?: string }).type === 'tool-call' &&
      DELEGATION_TOOL_NAMES.has(String((block as { name?: string }).name ?? '')),
  )
}

/** 票12：压缩探针——上下文压缩调用（ACP compress）。与 memo_write 同构识别；
 * 观测到 → 累计 streak（自上次写入以来），nudge 据此带「抢救被压细节」提示。
 * 证据：c9f838ba 父会话 6 连压后写入细节损失、D5 诊断「压缩后写得更糟」——
 * 模型压缩后只能凭摘要写，被压掉的关键细节若不趁热落盘就永久丢失。 */
function hasCompressCall(message: unknown): boolean {
  const content = (message as { content?: unknown })?.content
  if (!Array.isArray(content)) return false
  return content.some(
    (block) =>
      !!block &&
      typeof block === 'object' &&
      (block as { type?: string }).type === 'tool-call' &&
      'compress' === String((block as { name?: string }).name ?? ''),
  )
}

/* ── 票05：增量锚的工具输出封顶（用户拍板 2026-09-14）──────────────────────────
 * 工具大输出（浏览器 DOM dump 等）不是概念进展，全额计入增量锚会在几分钟内攒满
 * 50K 反复触发（生产实锤：11:04:48/11:06:36/11:08:48 三连拍）。封顶口径：
 * 单次工具输出计入股 = min(实际长度, 本会话截尾均值)；均值 = 最近 ≤20 次工具输出
 * 长度去掉最高 10% 与最低 10% 后取平均（适应会话形态）；样本 <8 次用保守默认上限。
 * 助手产出与真实用户消息不封顶。 */
export const DEFAULT_TOOL_CAP_CHARS = 4000
export const WRITE_NUDGE_MIN_SPACING_MS = 5 * 60_000
const TOOL_LEN_SAMPLE_MAX = 20
const TOOL_LEN_WARMUP = 8

function trimmedMean(nums: number[]): number {
  const s = [...nums].sort((a, b) => a - b)
  const drop = Math.max(1, Math.floor(s.length * 0.1))
  const mid = s.slice(drop, s.length - drop)
  if (mid.length === 0) return s[Math.floor(s.length / 2)] ?? DEFAULT_TOOL_CAP_CHARS
  return mid.reduce((a, b) => a + b, 0) / mid.length
}

/** 单条工具输出计入增量锚的字符数（截尾均值封顶；导出供验收直接测）。 */
export function cappedToolChars(toolLens: number[], len: number): number {
  if (len <= DEFAULT_TOOL_CAP_CHARS) return len
  if (toolLens.length < TOOL_LEN_WARMUP) return Math.min(len, DEFAULT_TOOL_CAP_CHARS)
  return Math.min(len, Math.round(trimmedMean(toolLens)))
}

/** 工具结果消息（user 角色、source.kind='tool'）——增量锚只对这类文本封顶。 */
function isToolResultMsg(m: unknown): boolean {
  return (
    (m as { role?: string }).role === 'user' &&
    (m as { source?: { kind?: string } }).source?.kind === 'tool'
  )
}

/**
 * §3（2026-10-17 PLAN「两真会话注入通道工程优化」）：增量锚量尺——只计 assistant 产出的文本字符。
 * 旧口径=全量消息（含系统注入与工具输出）——生产实证开局 41s 把 54K 系统注入（AGENTS/
 * skill-catalog/召回/通知）误报成「模型增长」，13h 会话 37 次催写大多同类误报。
 * 导出供验收直接测（先例：cappedToolChars）。
 */
export function assistantGrowthChars(log: unknown[]): number {
  let chars = 0
  for (let i = 0; i < log.length; i++) {
    if ((log[i] as { role?: string }).role !== 'assistant') continue
    chars += messageText(log[i]).length
  }
  return chars
}

/**
 * 写入节律提醒（ACP nudge 移植）：工程触发 + 弹药 + 限流，让模型在正确的时机被提醒写日记。
 * 四锚触发（任一满足即提醒）：
 *   · 时间锚 writeNudgeEveryMinutes——距上次写入/提醒超 N 分钟（兜长任务）；
 *   · 汇报轮锚 writeNudgeEveryTurns——N 个「小轮」（实质汇报收尾的回合）未写（兜快节奏）；
 *   · 自主态步锚 writeNudgeEverySteps——距上次锚点 ≥N 步（oneshot 适配；不依赖 draft）；
 *   · 自主态增量锚 writeNudgeGrowthChars——上下文自锚点累计增长 ≥N 字符（同上）。
 * 交互锚（时间/轮）要求有未入河的回合进展（draft 比上次写入新）；自主锚（步/增量）不要求——
 * oneshot 单回合 turn-stopping 永不触发、lastDraftSummary 恒空，步数/增量本身就是进展信号。
 * 触发后四个锚点同时重置（防同一信号连拍）；自主态同回合可再触发（原「每回合≤1」只适用交互态）。
 */
export function evaluateWriteNudge(
  config: Config,
  state: SessionState,
  turn: number,
  now = Date.now(),
  step = 1,
  contextChars: number | null = null,
  /** 票05：草稿队列读数——懒取（只在确认要发提醒时求值一次，省每步目录 IO）。 */
  queueProvider?: () => PendingQueueStats | null,
  /** 票05（recall-quality-0916）：委托场景（delegationDepth>0 或探针闩上）→ 共享提示变体。 */
  delegation = false,
  /** 票12：接续锚——最近一篇日记末段一句的懒取（只在确认要发提醒时读一次盘）。 */
  tailProvider?: () => string | null,
  /** 票11：委托变体引导（冷门 Tag + 同轴合并）的懒取（仅 delegation 时调用一次）。 */
  extrasProvider?: (suggestedTags: string[]) => DelegationExtras | null,
  /** §3 修法5（2026-10-17）：等待窗口信号（detectWaitingWindow 的现取读数；null=非等待）。 */
  waiting: WaitingSignal | null = null,
): string | null {
  const t = tuningValues(config, state.sessionId)
  const everyMin = t.writeNudgeEveryMinutes
  const everyTurns = t.writeNudgeEveryTurns
  const everySteps = t.writeNudgeEverySteps
  const growthChars = t.writeNudgeGrowthChars
  if (everyMin <= 0 && everyTurns <= 0 && everySteps <= 0 && growthChars <= 0) return null
  // 票05：最小重发间隔——任何锚都不豁免（issue #108 教训：正反馈连拍）。
  // 上一发在 5 分钟内 → 无论步/增量/时间/轮锚是否到位都不再发。
  if (state.lastWriteNudgeAt > 0 && now - state.lastWriteNudgeAt < WRITE_NUDGE_MIN_SPACING_MS) return null
  // 自主锚：不依赖 draft
  const anchorStep = Math.max(state.lastDiaryWriteStep, state.lastWriteNudgeStep)
  const stepsSince = step >= anchorStep ? step - anchorStep : step // 新回合步号回卷 → 从回合起计
  const stepDue = everySteps > 0 && stepsSince >= everySteps
  if (state.nudgeAnchorChars <= 0 && contextChars !== null) state.nudgeAnchorChars = contextChars // 首个 pre-step 打底
  const growth = contextChars !== null ? contextChars - state.nudgeAnchorChars : 0
  const growthDue = growthChars > 0 && growth >= growthChars
  // 交互锚：要求未入河进展。时间锚只量「模型实际思考时间」（activeMs 增量，
  // llm/stream 流时长累计；工具执行与空闲不计入——2026-09-13 用户拍板：
  // 空闲一下午回来第一条消息不应把几小时的墙钟欠账一次性触发）。
  const draft = state.lastDraftSummary
  const progress = !!draft && draft.at > state.lastDiaryWriteAt
  const activeSinceMs = state.activeMs - state.activeMsAnchor
  const timeDue = everyMin > 0 && progress && activeSinceMs >= everyMin * 60_000
  const anchorTurn = Math.max(state.lastDiaryWriteTurn, state.lastWriteNudgeTurn)
  const turnsSince = draft ? draft.turn - anchorTurn : 0
  const turnsDue = everyTurns > 0 && progress && !!draft && draft.substantive && turnsSince >= everyTurns
  // §3 修法5（2026-10-17）：等待窗口锚——最近一步在等后台 job（job_output / 长 sleep 轮询）
  // 且距上次写入/提醒已有 ≥3 步进展 → 提醒。与增量数字脱钩（虚高增量在等待期是噪声）；
  // 证据：模型两次自发在等待窗口写日记（PLAN §3），同一窗口的虚高催写全被无视。
  const waitDue = waiting !== null && stepsSince >= WAITING_NUDGE_MIN_STEPS && !!state.lastAssistantDigest
  if (!stepDue && !growthDue && !timeDue && !turnsDue && !waitDue) return null
  state.lastWriteNudgeAt = now
  state.activeMsAnchor = state.activeMs
  state.lastWriteNudgeTurn = turn
  state.lastWriteNudgeStep = step
  if (contextChars !== null) state.nudgeAnchorChars = contextChars
  const reason = waitDue
    ? `等待中的后台任务${waiting!.jobId ? `「${waiting!.jobId}」` : ''}在跑——趁此窗口把刚才的产出入河（等待期无事可做，正是写日记的时机）`
    : stepDue
      ? `已 ${stepsSince} 步未写（自主态）`
      : growthDue
        ? `上下文自上次提醒已增 ${Math.round(growth / 1000)}K 字（自主态）`
        : turnsDue
          ? `已 ${turnsSince} 轮汇报未写入`
          : `已主动思考 ${Math.max(1, Math.round(activeSinceMs / 60_000))} 分钟未写`
  state.lastWriteNudgeReason = reason
  // 票05：digest 现取——自主态锚用观测循环里更新的最近助手实质文本首行（turn-stopping
  // 的 draft 存货在长自主回合里是旧战况，2026-09-14 实测收到引用上回合摘要的提醒）；
  // 交互态锚仍优先 draft（回合摘要含用户语境）。取不到各自的鲜货就互相兜底。
  const autonomous = stepDue || growthDue || waitDue
  const digest = autonomous
    ? state.lastAssistantDigest || draft?.digest || `自主任务进行中（step ${step}，上下文 +${Math.max(0, Math.round(growth / 1000))}K 字）`
    : draft?.digest || state.lastAssistantDigest || `自主任务进行中（step ${step}）`
  // 票05：队列读数只在真发提醒时取一次；读数失败（目录不可读等）不拖垮提醒本体。
  let queue: PendingQueueStats | null = null
  try {
    queue = queueProvider ? queueProvider() : null
  } catch {
    queue = null
  }
  // 票12①：接续锚（懒取——拿不到就省略，文案回落现状）；
  // 票12②：压缩联动——自上次写入以来有 compress 且晚于最后写入 → 带「抢救细节」提示。
  let tail: string | null = null
  try {
    tail = tailProvider ? tailProvider() : null
  } catch {
    tail = null
  }
  const compressed = state.compressStreak > 0 && state.lastCompressAt > state.lastDiaryWriteAt ? state.compressStreak : 0
  // 票11：委托变体引导（懒取——只在确认发提醒且 delegation 时扫一次盘；失败回落 null）。
  let delegationExtras: DelegationExtras | null = null
  if (delegation) {
    try {
      delegationExtras = extrasProvider ? extrasProvider(draft?.suggestedTags ?? []) : null
    } catch {
      delegationExtras = null
    }
  }
  return renderWriteNudge(
    reason,
    draft?.turn ?? turn,
    digest,
    draft?.suggestedTags ?? [],
    queue,
    delegation,
    tail,
    compressed,
    delegationExtras,
  )
}

/**
 * 注册注入 seam。返回 disposer 列表（调用方用 ctx.effect 包住）。
 */

/** 票12①/票11：会话对应桶的日记目录（纯路径解析，无副作用）。失败 → null。 */
function diaryDirFor(agent: unknown, wstate: SessionState): string | null {
  try {
    const cwd = resolveCwd(agent as never, wstate)
    const paths = workspacePaths(cwd)
    return join(paths.root, 'dailynote', paths.bucket)
  } catch {
    return null
  }
}

/** 票12①：接续锚——本桶最近一篇日记的末段一句（D10 复读机根因：无锚则复述；
 * 给「上一篇止于哪」比要求「别复述」有效）。纯路径直读磁盘（readdir+mtime 择新），
 * **不走 deps.getWorkspace**——实测其副作用会扰动注入用的工作区/嵌入实例
 * （#11/#25/#26/#31 五连红，双盲回退 injector 后复绿，定位于此）。失败/无日记 → null。 */
function lastDiaryTail(deps: InjectorDeps, agent: unknown, wstate: SessionState): string | null {
  void deps
  // §3（2026-10-17 PLAN）：本会话尚无写入（未观测到 memo_write）→ 不引用「上篇止于」。
  // 生产实证：跨会话首催引用的是**上一会话**的结尾话题（03:24 误引上会话锚），陈旧且误导。
  // 判据用 lastDiaryWriteTurn>0（初始 0；lastDiaryWriteAt 初始=Date.now() 是防开局误触的锚，不可判此）。
  if (wstate.lastDiaryWriteTurn <= 0) return null
  try {
    const dir = diaryDirFor(agent, wstate)
    if (!dir) return null
    const names = readdirSync(dir).filter((n) => n.endsWith('.md'))
    if (names.length === 0) return null
    let newest: { name: string; mtime: number } = { name: names[0]!, mtime: statSync(join(dir, names[0]!)).mtimeMs }
    for (const n of names.slice(1)) {
      const m = statSync(join(dir, n)).mtimeMs
      if (m > newest.mtime) newest = { name: n, mtime: m }
    }
    return continuationTail(readFileSync(join(dir, newest.name), 'utf8'))
  } catch {
    return null
  }
}

/** 票11：委托变体引导（堵改疏）——冷门 Tag 建议（剔枢纽 ≥1/3，不足从词汇表补齐）+
 * 同轴合并提示（近期高 Tag 重叠 → 优先 update/merge 而非新开篇）。纯路径扫描
 * （nudge-guide，无 getWorkspace 副作用）；失败/空桶 → null（文案回落票 05/12 形态）。 */
function delegationExtrasFor(agent: unknown, wstate: SessionState, suggested: string[]): DelegationExtras | null {
  try {
    const dir = diaryDirFor(agent, wstate)
    if (!dir) return null
    const scan = scanTagAxis(dir)
    if (!scan || scan.files === 0) return null
    return {
      coldTags: coldTagSuggest(suggested, scan).tags,
      sameAxis: sameAxisHit(scan, suggested),
    }
  } catch {
    return null
  }
}

export function installInjection(
  ctx: {
    on(event: 'agent/pre-step', listener: (payload: PreStepPayload, next: () => Promise<PreStepDecision>) => Promise<PreStepDecision>, options?: { prepend?: boolean }): () => void
    on(event: 'llm/stream', listener: (options: LlmStreamOptionsLike, next: () => unknown) => unknown): () => void
  },
  deps: InjectorDeps,
): void {
  const { config } = deps

  /* ── 主干：agent/pre-step（把注入块放到请求尾部） ── */
  ctx.on(
    'agent/pre-step',
    async (payload, next): Promise<PreStepDecision> => {
      // ① 永远先委托——不夺权、不改写别人的决策（§6.5）。
      const decision = await next()
      try {
        if (!config.enabled) return decision
        if (decision.kind !== 'enter') return decision
        if (payload.signal?.aborted) return decision
        // 写侧观测：扫到 memo_write 工具调用 → 重置写入时钟（工程识别「模型写了」，不靠承诺）。
        // 同一遍扫描顺带量模型产出字符总量（增量锚的量尺：deriveMessages 里 assistant 文本长度和）。
        const wstate = peekSession(payload.agent.session.id)
        let contextChars: number | null = null
        // §3 修法5：等待窗口信号（最近一条 assistant 是否在 job_output / 长 sleep 轮询）。
        let waiting: WaitingSignal | null = null
        if (wstate) {
          const log = (payload.agent.session?.deriveMessages?.() ?? []) as unknown[]
          // §3：量尺只计 assistant 产出（见 assistantGrowthChars 文档）。
          // 工具输出的封顶采样（toolLens/cappedToolChars）保留给既有探针引用，不再计入本量尺。
          contextChars = assistantGrowthChars(log)
          waiting = detectWaitingWindow(log)
          const from = Math.min(wstate.lastObservedLogLength, log.length)
          for (let i = from; i < log.length; i++) {
            const txt = messageText(log[i])
            if (isToolResultMsg(log[i]) && txt.length > 0) {
              wstate.toolLens.push(txt.length)
              if (wstate.toolLens.length > TOOL_LEN_SAMPLE_MAX) wstate.toolLens.shift()
            }
            // 票05：digest 现取——记最近一条 ≥150 字助手正文的首行（自主态 nudge 的鲜弹药）。
            if ((log[i] as { role?: string }).role === 'assistant' && txt.length >= 150) {
              const firstLine = txt.split('\n').map((x) => x.trim()).find((x) => x.length > 0) ?? ''
              if (firstLine) wstate.lastAssistantDigest = firstLine.slice(0, 80)
            }
            if (hasMemoWriteCall(log[i])) {
              wstate.lastDiaryWriteAt = Date.now()
              wstate.lastDiaryWriteTurn = payload.turn
              wstate.lastDiaryWriteStep = payload.step
              wstate.nudgeAnchorChars = contextChars ?? 0
              wstate.activeMsAnchor = wstate.activeMs
              break
            }
          }
          // 票05（recall-quality-0916）：委托闩锁——独立成趟（上一趟撞 memo_write 会 break，
          // 本趟必须看全序：先写后派的批次要正确再闩上，先派后写要正确回落）。
          // 票12：压缩计数同趟（同样需要全序；memo_write 观测即清零——进展已落盘，
          // 「抢救被压细节」的提示窗口关闭）。
          let delegationDelta: boolean | null = null
          for (let i = from; i < log.length; i++) {
            if (hasDelegationCall(log[i])) delegationDelta = true
            else if (hasCompressCall(log[i])) {
              wstate.lastCompressAt = Date.now()
              wstate.compressStreak++
            } else if (hasMemoWriteCall(log[i])) {
              delegationDelta = false
              wstate.compressStreak = 0
            }
          }
          if (delegationDelta !== null) wstate.delegationActive = delegationDelta
          wstate.lastObservedLogLength = log.length
          if ([...decision.messages, ...(payload.messages ?? [])].some(hasMemoWriteCall)) {
            wstate.lastDiaryWriteAt = Date.now()
            wstate.lastDiaryWriteTurn = payload.turn
            wstate.lastDiaryWriteStep = payload.step
            wstate.nudgeAnchorChars = contextChars ?? 0
            wstate.activeMsAnchor = wstate.activeMs
          }
        }
        // 读侧：注入时机（回合首发 / 自主态节律 / 压缩重注）由 buildTailInjection 全权裁定。
        const text = await buildTailInjection(deps, payload.agent, payload.turn, payload.step, payload.messages)
        // 写侧：写入节律提醒（独立于召回，可同拍并存；四锚：时间/汇报轮/步/增量）
        // 票05：提醒文案带本工作区草稿队列读数（懒取——evaluateWriteNudge 确认要发才扫目录）。
        // 票05（recall-quality-0916）：委托场景（header.delegationDepth>0 或探针闩上）→ 共享提示变体。
        const delegationDepth = payload.agent.session?.header?.delegationDepth ?? 0
        const delegation = delegationDepth > 0 || (wstate?.delegationActive ?? false)
        const nudge = wstate
          ? evaluateWriteNudge(config, wstate, payload.turn, Date.now(), payload.step, contextChars, () => {
              try {
                return pendingQueueStats(workspacePaths(resolveCwd(payload.agent, wstate)).pendingDir)
              } catch {
                return null // 路径解析失败 → 提醒不带队列行，不出数字
              }
            }, delegation, () => lastDiaryTail(deps, payload.agent, wstate), (suggested) => delegationExtrasFor(payload.agent, wstate, suggested), waiting)
          : null
        const extra: unknown[] = []
        if (text) extra.push(createInjectionMessage(text))
        else {
          /* ★ 必须重新 peek：handler 顶部那个 `wstate` 是**本步之前**取的，会话首个 pre-step 时
           * 它还是 undefined（SessionState 是 buildTailInjection 内的 getSession 现建的）——
           * 直接用它会漏掉「新会话第一轮召回失败」，而这正是最该通知模型的一轮（Q-4 逮住）。 */
          const noticeState = peekSession(payload.agent.session?.id ?? '')
          if (noticeState) {
            /* 降级可见化（D214）：buildTailInjection 返回 null 且原因是通道故障时，给模型一条短通知。
             * 只认「本步真的走过读路径」的情形——buildTailInjection 的节流早退（同一 turn.step 重入 /
             * 未到节律）不改 lastFallbackReason，靠 lastAutoTurn/Step 对齐 + 本步通知去重键双重把门。 */
            const stepped = noticeState.lastAutoTurn === payload.turn && noticeState.lastAutoStep === payload.step
            const noticeKey = `${payload.turn}.${payload.step}`
            if (stepped && noticeState.lastRecallNoticeKey !== noticeKey) {
              const noticeBucket = workspacePaths(resolveCwd(payload.agent, noticeState)).bucket
              const notice = recallFailureNotice(noticeState, noticeBucket, noticeState.lastInjectMode === 'interactive')
              if (notice) {
                noticeState.lastRecallNoticeKey = noticeKey
                extra.push(createRecallNoticeMessage(notice))
                const nudgeLine =
                  `recall-notice session=${noticeState.sessionId} turn=${payload.turn} step=${payload.step} ` +
                  `reason=${noticeState.lastRecallNoticeReason} streak=${noticeState.recallFailureStreak} ` +
                  `at=${noticeState.lastInjectMode === 'interactive' ? 'turn-start' : 'cadence'}`
                try {
                  deps.getWorkspace(resolveCwd(payload.agent, noticeState)).logger.info(nudgeLine)
                } catch {
                  deps.log('info', nudgeLine)
                }
              }
            }
          }
        }
        /* 嵌入链路降级可见化（2026-10-15 用户令）：主端点失败→回退、全链失败、恢复，都要让
         * 用户在浏览器页面看到且能复制。台账在 embed.ts 记，这里只播报（冷却与去重见 embed-health.ts）。 */
        const embedEvent = embedHealth.pending()
        if (embedEvent) {
          embedHealth.markAnnounced(embedEvent)
          extra.push(createEmbedHealthMessage(formatEmbedEvent(embedEvent)))
          try {
            deps.log(
              'info',
              `embed-health-notice kind=${embedEvent.kind} lane=${embedEvent.lane} reason=${String(embedEvent.reason).slice(0, 80)}`,
            )
          } catch {
            /* 日志失败不阻断注入 */
          }
        }
        if (nudge) {
          extra.push(createWriteNudgeMessage(nudge))
          // 票01：遥测落桶日志（memo-river.log）——deps.log 是宿主 logger，生产实测两处都看不到
          // （09-14 评估：composer 11 次投递、桶日志 0 行）。带触发理由与步号。
          // 票05（recall-quality-0916）：补 delegation 标记（depth/闩锁双来源），变体触发可归因。
          const delegationTag = ` delegation=${delegation ? 1 : 0}${delegation ? `(depth=${delegationDepth}${wstate?.delegationActive ? '+latch' : ''})` : ''}`
          try {
            const wsLog = deps.getWorkspace(resolveCwd(payload.agent, wstate)).logger
            wsLog.info(
              `write-nudge session=${wstate!.sessionId} turn=${payload.turn} step=${payload.step} reason=${wstate!.lastWriteNudgeReason}${delegationTag}`,
            )
          } catch {
            deps.log('info', `write-nudge session=${wstate!.sessionId} turn=${payload.turn} reason=${wstate!.lastWriteNudgeReason}${delegationTag}`)
          }
        }
        if (extra.length === 0) return decision
        // ② 追加到批次末尾 = 请求消息数组的尾部（在 assistant 回答之前）。
        return { ...decision, messages: [...decision.messages, ...extra] }
      } catch (e) {
        // ③ 失败降级为「不注入 + 记日志」，绝不阻塞主流程（§6.5）。
        const failMsg = `pre-step-inject-failed: ${String((e as Error)?.stack ?? e)}`
        deps.log('error', failMsg)
        // 票01/03：失败也要落桶日志——否则这类「静默不注入」在 memo-river.log 里无迹可寻
        // （09-14 排查 f23d80 空桶时正是缺这条线）。best-effort，cwd 解析失败不二次抛。
        try {
          const st = peekSession(payload.agent.session?.id ?? '')
          deps.getWorkspace(resolveCwd(payload.agent, st)).logger.error(failMsg)
        } catch {
          /* 双落失败则只剩 deps.log 一条腿 */
        }
        return decision
      }
    },
    { prepend: true },
  )

  /* ── DESIGN §6.5 点名的拦截点：只读观测 + 审计 + 永远 next() 委托 ──
     计时口径（2026-09-13 用户拍板）：时间锚只量「模型实际思考时间」——
     即 llm/stream 的真实流时长（next() 的执行跨度），工具执行与空闲不计入。 */
  ctx.on('llm/stream', (options, next) => {
    const t0 = Date.now()
    const accumulate = (): void => {
      try {
        const sid = (options as { sessionId?: string })?.sessionId
        const st = sid ? peekSession(sid) : undefined
        if (st) st.activeMs += Date.now() - t0
      } catch {
        /* 计时失败不影响主流程 */
      }
    }
    try {
      const sessionId = options?.sessionId
      const state = sessionId ? peekSession(sessionId) : undefined
      if (state) {
        // 验收 #2：system 段逐轮 hash（零动态）
        const system = options.messages.find((m) => (m as { role?: string }).role === 'system')
        state.systemHashes.push(sha256(messageText(system)))
        if (state.systemHashes.length > 32) state.systemHashes.shift()

        // 验收 #1：注入块是本请求消息数组的尾部，且其后没有 assistant 消息
        const audit = state.audits[state.audits.length - 1]
        if (audit && state.lastInjectionText) {
          const idx = options.messages.findIndex((m) => messageText(m).includes(BLOCK_CLOSE))
          audit.tailIndex = idx
          audit.totalMessages = options.messages.length
          audit.assistantAfter =
            idx < 0 ? null : options.messages.slice(idx + 1).some((m) => (m as { role?: string }).role === 'assistant')
        }
      }
    } catch (e) {
      deps.log('warn', `llm-stream-audit-failed: ${String((e as Error)?.message ?? e)}`)
    }
    try {
      const r = next() as unknown as { then?: unknown; finally?: unknown }
      if (r && typeof r === 'object' && typeof (r as { finally?: unknown }).finally === 'function') {
        return (r as unknown as Promise<unknown> & { finally(cb: () => void): unknown }).finally(accumulate)
      }
      accumulate()
      return r
    } catch (e) {
      accumulate()
      throw e
    }
  })
}
