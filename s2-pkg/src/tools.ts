/**
 * src/tools.ts — 工具面（DESIGN.md §7）。
 *
 *  · `memo_recall` 主动补证（§7.2）
 *  · `memo_write`  写作闭环硬契约（§7.1）
 *  · `memo_tags`   Tag 词汇表（§7.4）
 *  · `memo_stats`  四项体检（§7.3）
 *
 * `memo_write` 的执行顺序**不可省略**：回注 → 校验 → 新 Tag 闸门 → 写入 → 返回体检增量。
 */
import { defineTool } from '@deepseek-ai/dsh-tools'
import { existsSync, mkdirSync, readdirSync, renameSync, statSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { basename, join } from 'node:path'
import type { Config } from './config.js'
import {
  composeDiary,
  curateTags,
  listPending,
  matchDrafts,
  parseTagLine,
  PRECHECK_LABELS,
  readDraftStatus,
  resolveDraft,
  stripTagLine,
  TAG_MIN,
  workspaceFor,
  type DraftRecord,
} from './drafts.js'
import { cosine, WRITE_EMBED_OPTIONS, WRITE_EMBED_RETRIES, WRITE_EMBED_TIMEOUT_MS } from './embed.js'
import { formatHealth, healthReport, HUB_RATIO_LIMIT, KV_USAGE, readUsageLedger, recordUsage } from './health.js'
import { OBSERVATION_CAP, readObservations, recordObservation, summarizeArgs } from './observation.js'
import { formatVitals, vitalForConsolidation, vitalForCritic, vitalForTool } from './vitals.js'
import { excerpt } from './render.js'
import { patrolBucket } from './patrol.js'
import { makeDForm } from './dnum.js'
import { setTuning, tuningSnapshot, tuningDefaults, tuningValues } from './tuning.js'
import { tieBreakerParamsFrom } from './tiebreaker.js'
import { listSessions, noteRecentWrite, peekSession } from './session.js'
import type { RecallOptions } from './recall.js'
import type { Logger } from './runtime.js'
import { memoRiverRoot } from './runtime.js'
import { acquireBucketRuntime, listBuckets, readInheritConfig, resolveBucket, type WorkspaceRuntime } from './workspace.js'

const TEXT_OUTPUT = {
  schema: { type: 'string' as const },
  render: (_args: unknown, value: unknown) => [{ type: 'text' as const, text: String(value) }],
}

/** §7.1 校验常量（TAG_MIN 已下沉 drafts.ts：票06 预审与写路径共用一份口径）。 */
const TAG_MAX = 5
const TAG_NAME_MAX = 20
/** 与既有 Tag 余弦 > 0.92 视为同义漂移（§7.1 第 2 步）。 */
export const SYNONYM_COSINE = 0.92

/** 票 04：memo_approve 批量批准的有界并行度（模式同 embed.ts 的 TAG_VECTORIZE_CONCURRENCY）。
 * 09-15 实测：批准 33 篇草稿 ~25s/篇量级的串行等待，瓶颈是每篇一次写侧嵌入 RTT（1.2–1.45s）
 * ——逐篇串行改 worker-pool 并行后，N 篇 ≈ ⌈N/并行度⌉ × 单篇。 */
const APPROVE_CONCURRENCY = Number(process.env.MEMO_APPROVE_CONCURRENCY) || 5

export interface ToolDeps {
  config: Config
  getWorkspace(cwd: string): WorkspaceRuntime
  log(level: 'info' | 'warn' | 'error', message: string): void
}

/** 查看者视角：从工具执行上下文解析 sessionId + cwd + delegationDepth（票06 加）。 */
export function viewerOf(exec: unknown): { sessionId: string | null; cwd: string; delegationDepth: number } {
  const agent = (exec as { agent?: { session?: { id?: string; header?: { cwd?: string; delegationDepth?: number } } } })?.agent
  const depth = agent?.session?.header?.delegationDepth
  return {
    sessionId: agent?.session?.id ?? null,
    cwd: agent?.session?.header?.cwd ?? process.cwd(),
    delegationDepth: typeof depth === 'number' && Number.isFinite(depth) && depth > 0 ? depth : 0,
  }
}

/** 票06（recall-quality-0916）：写侧会话形态——探明的三个可用信号（按可信度排序）：
 *  ① header.delegationDepth>0：DSH 派发子代理时盖章持久化（SessionFormatHeader 固有
 *     字段），写工具的 exec 与 injector 的 payload 同源——c9f838ba 一夜 26 子代理
 *     推爆「千星官方课程」的正是这批会话；
 *  ② delegationActive 闩锁：本会话日志增量里出现过委托工具调用且进展未落盘
 *     （票05 的探针，父侧扇出在飞）；
 *  ③ lastInjectMode='autonomous'：injector 每 pre-step 持久化的注入形态
 *     （injectMode=autonomous 的写侧等价物——oneshot/长回合无新用户输入的节律步）。
 * 三者任一命中 = 「autonomous/delegation 会话」→ hub 闸门场景化生效；
 * 全不命中 = 交互会话，保持现状软警告（票面验收线）。 */
function writeSessionShape(exec: unknown): { scoped: boolean; source: string } {
  const v = viewerOf(exec)
  if (v.delegationDepth > 0) return { scoped: true, source: `delegationDepth=${v.delegationDepth}` }
  const st = v.sessionId ? peekSession(v.sessionId) : undefined
  if (st?.delegationActive) return { scoped: true, source: 'delegation-latch' }
  if (st?.lastInjectMode === 'autonomous') return { scoped: true, source: 'injectMode=autonomous' }
  return { scoped: false, source: 'interactive' }
}

/** folder 真路由共享块（recall/patrol 同语义；0916 手术现场发现 write/update/merge
 * 此前只把 folder 当 diary_name 过滤器用、工作区仍是 cwd 本桶——跨桶 merge 报
 * 「D-id 不在桶」、跨桶 write/update 会写错根目录）。不传/同名 → 原工作区。 */
function routeWorkspaceByFolder(
  folderArg: unknown,
  workspace: WorkspaceRuntime,
  config: Config,
): { ok: true; target: WorkspaceRuntime } | { ok: false; error: string } {
  const folder = typeof folderArg === 'string' && folderArg.trim() ? folderArg.trim() : null
  if (!folder || folder === workspace.paths.bucket) return { ok: true, target: workspace }
  const resolution = resolveBucket(folder)
  if (!resolution.ok) return { ok: false, error: resolution.error }
  if (resolution.entry.hash !== workspace.paths.hash) {
    return { ok: true, target: acquireBucketRuntime(resolution.entry, config) }
  }
  return { ok: true, target: workspace }
}

/** 票06：桶内 Tag 频次（name → 挂它的本桶文件数）+ 分母。分母只数本桶文件
 *  （tagFrequency() 是跨桶全局口径——多桶共用 sqlite 时会错分母）。 */
function bucketTagCounts(
  workspace: WorkspaceRuntime,
  bucket: string,
): { counts: Map<string, number>; files: number } {
  const counts = new Map<string, number>()
  const files = workspace.store.files(bucket)
  for (const f of files) {
    for (const t of workspace.store.fileTags(f.id)) {
      counts.set(t.name, (counts.get(t.name) ?? 0) + 1)
    }
  }
  return { counts, files: files.length }
}

/** 票06：词汇表内替代建议——优先按与被拒 Tag 的向量近邻（语义近的既有词），
 *  无向量（嵌入未配置/旧词缺向量）退回桶内高频非枢纽词。两者都排除已枢纽化 Tag。 */
function hubTagAlternatives(
  workspace: WorkspaceRuntime,
  rejected: string,
  counts: Map<string, number>,
  files: number,
  limit = 5,
): string[] {
  const isHub = (name: string): boolean => {
    const c = counts.get(name) ?? 0
    return files > 0 && c / files >= HUB_RATIO_LIMIT
  }
  const pool = [...counts.keys()].filter((n) => n !== rejected && !isHub(n))
  const rejVec = workspace.store.tags().find((t) => t.name === rejected)?.vector ?? null
  if (workspace.embed.configured && rejVec) {
    const scored: Array<{ name: string; score: number }> = []
    for (const t of workspace.store.tags()) {
      if (!pool.includes(t.name) || !t.vector) continue
      scored.push({ name: t.name, score: cosine(rejVec, t.vector.subarray(0, workspace.resolved.dimension)) })
    }
    scored.sort((a, b) => b.score - a.score)
    if (scored.length > 0) return scored.slice(0, limit).map((s) => s.name)
  }
  return pool
    .sort((a, b) => (counts.get(b) ?? 0) - (counts.get(a) ?? 0))
    .slice(0, limit)
}

/** memo_tuning（§6.6 调参面板的工具面：面板走 HTTP，模型/用户走工具）。 */
function registerMemoTuning(ctx: { tools: { register(tool: unknown): () => void } }, config: Config): void {
  ctx.tools.register(
    defineTool({
      name: 'memo_tuning',
      description:
        '读取/修改调参（写侧四锚：时间分钟/汇报轮/步数/上下文增量字符；读侧 tie-breaker 四参：开关/上界/饱和/半衰期）。' +
        'action=get 看当前值与来源；action=set 修改：scope=preset 预设级（落盘 tuning.json，全工作区持久生效）| ' +
        'scope=session 仅当前会话（进程内，实验用——票⑤ tie-breaker 实验通道）。改完即时生效，无需重启。面板：GET /memo-river/tuning/panel',
      parameters: {
        action: { type: 'string', description: 'get=读取当前值与来源；set=修改' },
        scope: { type: 'string', description: "set 的生效范围：preset=预设级（落盘 tuning.json，全工作区持久）；session=仅当前会话（进程内实验）。缺省 preset" },
        writeNudgeEveryMinutes: { type: 'number', description: '时间锚（分钟），0=关' },
        writeNudgeEveryTurns: { type: 'number', description: '汇报轮锚（小轮数），0=关' },
        writeNudgeEverySteps: { type: 'number', description: '步锚（步数），0=关' },
        writeNudgeGrowthChars: { type: 'number', description: '增量锚（字符），0=关' },
        tieBreakerEnabled: { type: 'number', description: '票⑤ 有界 tie-breaker 开关：1=开 0=关（默认 0=关）' },
        tieBreakerCap: { type: 'number', description: '强化上界（默认 0.05）' },
        tieBreakerTau: { type: 'number', description: 'tanh 饱和常数（默认 2）' },
        tieBreakerRecencyHalfLifeDays: { type: 'number', description: '主动召回半衰期天数（默认 30）' },
        hubGateMode: {
          type: 'number',
          description:
            '票06 hub 写入闸门：0=off（只软警告）1=suggest（缺省：autonomous/delegation 会话写枢纽 Tag 放行+观察日志+替代建议）2=enforce（场景内硬拒+替代建议）。交互会话任何档位都保持软警告',
        },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const viewer = viewerOf(exec)
        const SPEC_KEYS = ['writeNudgeEveryMinutes', 'writeNudgeEveryTurns', 'writeNudgeEverySteps', 'writeNudgeGrowthChars', 'tieBreakerEnabled', 'tieBreakerCap', 'tieBreakerTau', 'tieBreakerRecencyHalfLifeDays', 'hubGateMode']
        if (args.action === 'get') {
          const snap = tuningSnapshot(config, tuningDefaults(), listSessions)
          const mine = viewer.sessionId ? (snap.session[viewer.sessionId] ?? {}) : {}
          const lines = [
            `当前会话：${viewer.sessionId ?? '（无）'}`,
            ...snap.spec.map((s) => {
              const v = (mine as Record<string, number>)[s.key] ?? snap.preset[s.key] ?? snap.defaults[s.key] ?? 0
              const src = (mine as Record<string, number>)[s.key] !== undefined ? '会话覆盖' : snap.preset[s.key] !== undefined ? '预设覆盖' : '默认'
              return `· ${s.key} = ${v}（${src}）—— ${s.label}：${s.hint}`
            }),
            `会话级覆盖：${Object.keys(mine).length > 0 ? JSON.stringify(mine) : '无'}；预设级 tuning.json：${JSON.stringify(snap.preset)}`,
          ]
          return lines.join('\n')
        }
        const scope = args.scope === 'session' ? 'session' : 'preset'
        const values: Record<string, number> = {}
        for (const k of SPEC_KEYS) {
          const v = args[k]
          if (typeof v === 'number' && Number.isFinite(v)) values[k] = v
        }        const result = setTuning(config, scope, values, viewer.sessionId)
        const parts = [
          result.rejected.length > 0 ? `被拒：${result.rejected.map((r) => `${r.key}（${r.reason}）`).join('；')}` : null,
          Object.keys(result.applied).length > 0
            ? `已应用（${scope === 'preset' ? '预设级，落盘 ' + result.file : '会话级 ' + viewer.sessionId}）：${JSON.stringify(result.applied)}，即时生效`
            : null,
        ].filter(Boolean)
        if (parts.length === 0) return '没有任何变更（未给任何数值参数）'
        return parts.join('\n')
      },
    }),
  )
}

/* ────────────── Tag 行解析与规范化 ──────────────
 * 票06：定义已下沉 src/drafts.ts（预审与写路径共用一份口径；此处转口导出保持 API 路径不变）。 */
export { parseTagLine, stripTagLine } from './drafts.js'

/* ── 票 02 标题派生：正文首个非空行若是 `# ` 标题行 → 标题源（返回标题 + 剥掉该行后的正文）。
 * 旧版 titleFromContent 只回标题不剥行，写盘模板又拼一次 `# 标题` → 单标题行在 full 里出现两次。 */
function splitHeading(content: string): { title: string; body: string } | null {
  const lines = content.split(/\r?\n/)
  const idx = lines.findIndex((l) => l.trim().length > 0)
  if (idx === -1) return null
  const first = lines[idx]!.trim()
  if (!first.startsWith('# ')) return null
  const title = first.slice(2).trim()
  if (!title) return null // `# ` 后为空不算标题源（该行留在正文里）
  return { title, body: lines.filter((_, i) => i !== idx).join('\n') }
}

/** 旧版 `${date} 未命名` 兜底落下的残次标题——不算可保底标题：改写这种存量条目必须显式补
 *  新标题（一次性修复指引见 docs/GUIDE-未命名存量修复.md），否则闸门会把「未命名」一直续下去。 */
function isUntitledArtifact(title: string): boolean {
  return title === '未命名' || /^\d{4}-\d{2}-\d{2} 未命名$/.test(title)
}

function slugify(text: string): string {
  const s = text
    .replace(/[^\p{L}\p{N}]+/gu, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40)
  return s || 'diary'
}

/* ────────────── 语义相关旧日记（回注用） ────────────── */

/** 票12：近重复引导阈值——knn ≥ 此值的最近邻在写前回注里给「memo_update 并入」建议。
 * 低于拒绝线 0.95（那是硬闸门），0.80 是引导区：高度相似但未到拒绝——大概率同一主题的延续。 */
const MERGE_SUGGEST_KNN = 0.8

/* H7（2026-10-16，SPEC-决策模型记忆编目与时效治理 §6）：写入闸门 suggest 档——「推翻信号未结算」检测。
 * 机制依据：D309/D311 盲测——新篇正文明写「作废/证伪/推翻」的，误引率 78%→~0%（自声明是叙事记忆里
 * 最强的时效机制）；模型有 supersedes 工具却惰性不用（惰性三缺口②）。此闸门在写入成功时检测：
 * 正文含推翻信号词 + supersedes 声明为空 + 同主题旧篇在场（twin cos ≥ 阈值，复用 ④.5 去重扫描，
 * 零额外嵌入）→ 追加建议行（正文首行自声明 + memo_supersede 补账），不阻断（suggest 档）。
 * 阈值宽于 0.80 引导区：推翻性续写往往措辞变化大，先宽放攒精度数据（h7-supersede-suggest 日志）。 */
const SUPERSEDE_SIGNAL = /作废|证伪|推翻|勘误|取代|已修复|不再成立|翻案|定谳/
const H7_SUGGEST_MIN_COS = 0.6

async function relatedDiaries(
  workspace: WorkspaceRuntime,
  content: string,
  limit = 3,
): Promise<Array<{ id: number; title: string; score: number }>> {
  try {
    // 票 03：写路径嵌入预算（15s + 重试 1 次）——回注查询不再共用注入路径的 60s 宽松超时。
    const [vec] = await workspace.embed.embed([content.slice(0, 2000)], WRITE_EMBED_OPTIONS)
    if (!vec) return []
    /* SIGBUS 防护：本函数作为 preamble 在闸外并行在飞——store 读走 readSync 自旋
     * （不排队：闸内持有者可能正在 await 本 promise，入闸=循环等待死锁）。 */
    return workspace.readSync(() => {
      const chunks = workspace.store.chunks().filter((c) => c.vector !== null)
      const owners = workspace.store.chunkOwners()
      return chunks
        .map((c) => ({ id: c.id, score: cosine(vec, c.vector!.subarray(0, workspace.resolved.dimension)) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, limit)
        .map((c) => {
          const owner = owners.get(c.id)
          const title = owner ? (owner.path.replace(/\\/g, '/').split('/').pop() ?? '').replace(/\.[^.]+$/, '') : `D${c.id}`
          return { id: c.id, title, score: c.score }
        })
    })
  } catch {
    return []
  }
}

/** ① 写前回注（票 03 抽公共）：旧 Tag 词汇表 + 语义相关旧日记 + 枢纽警告。
 * write/update/merge 三入口此前各持一份复制拼装——口径漂移风险同 firstSentence/excerpt 同族教训，收敛为一份。
 * 返回 Promise：调用方**不要 await**，直接作为 writeDiaryCore 的 preamble 传入——
 * 回注嵌入（本函数内的 relatedDiaries）与 writeDiaryCore 启动的合批嵌入并行在飞。 */
async function composeReinjection(
  workspace: WorkspaceRuntime,
  content: string,
  lead: string[],
  bucket: string,
): Promise<string> {
  /* SIGBUS 防护：本函数作为 preamble 在闸外并行在飞——store 读走 readSync 自旋
   * （不排队，防循环等待死锁）；嵌入 await 天然在闸外（票 03 的并行墙钟优化保留）。 */
  const freq = await workspace.readSync(() => workspace.store.tagFrequency())
  const total = await workspace.readSync(() => workspace.store.files().length)
  const reinjectTop = freq.slice(0, 30).map((t) => `${t.name}×${t.count}`).join(', ') || '(空库)'
  const related = await relatedDiaries(workspace, content)
  const pre = await workspace.readSync(() => healthReport(workspace.store, bucket))
  const hubWarn =
    pre.hub && pre.hub.ratio >= HUB_RATIO_LIMIT
      ? `⚠️ 枢纽警告：「${pre.hub.name}」已出现 ${pre.hub.count}/${total} 篇（≥1/3），再堆它会让直接锚泛化`
      : `枢纽检查：当前最大 Tag 频次 ${pre.hub ? `${pre.hub.name}×${pre.hub.count}` : 'n/a'}（<1/3 ✅）`
  const relatedStr = related.map((c) => `D${c.id}「${c.title}」 knn=${c.score.toFixed(3)}`).join(' / ')
  // 票12③：正向四要素 + 近重复引导（去重从事后拒绝变事前引导；总增量 ≤300 字符红线）。
  const qualityAnchor = '【写前回注】质量四要素：写清——延续什么 / 转折什么 / 因果链 / 教训（读者是三个月后的自己或接手的兄弟代理）。'
  const top = related[0]
  const mergeHint =
    top && top.score >= MERGE_SUGGEST_KNN
      ? `【写前回注】最相似 D${top.id}《${top.title}》knn=${top.score.toFixed(2)}——延续优先 memo_update 并入；**推翻**其结论则声明 supersedes:[${top.id}]。`
      : ''
  /* 票03（corpus-governance-0926）：写前最后一句话——Tag 自检。上面那条 hubWarn 说的是**库的当前状态**，
   * 这条说的是**你该怎么写**：枢纽词会被写侧闸门拦下或警告（enforce 档硬拒 / 交互档软警告，见票 06 hubGateMode），
   * 不确定就写内容词（与 render.ts 的 nudge 内容词规则同口径）。计入回注 ≤300 字符预算（T-5 实测）。 */
  const tagSelfCheck =
    '【写前回注】Tag 自检：跨篇 ≥1/3 的枢纽词会被写侧闸门拦下或警告；不确定就写内容词（主题/机制/对象/判据）。'
  return [
    ...lead,
    `【写前回注】旧 Tag 词汇表（top ${Math.min(30, freq.length)}）：${reinjectTop}`,
    `【写前回注】语义相关旧日记：${relatedStr || '(无)'}`,
    `【写前回注】${hubWarn}；当前连通分量 = ${pre.components}（判据 =1）`,
    tagSelfCheck,
    qualityAnchor,
    /* §5 教训行为化（2026-10-17 PLAN）：D308/D310 双成功案例的共同形态 = 具体触发条件+明确动作；
     * 引导（不强制 schema，叙事类日记不误伤）。 */
    '【写前回注】涉教训类日记，末尾补一行「触发条件→动作」（何时检查 / 发现什么就停 / 做什么）——把教训写成可执行判据。',
    /* N7c：实测唯一真写入重试的根因是 Tag 行写成 `Tags:`——一行成本防一次拒绝往返。 */
    '【写前回注】Tag 行格式 `Tag: 名词, 名词`（Tag 单数无 s）——写成 `Tags:` 会被格式闸门拒绝。',
    ...(mergeHint ? [mergeHint] : []),
  ].join('\n')
}

/* ────────────── memo_recall ────────────── */

function parseTimeRange(raw: string | undefined): { from: string; to: string } | null {
  if (!raw) return null
  const m = raw.match(/^\s*(\d{4}-\d{2}-\d{2})\s*[~～-]\s*(\d{4}-\d{2}-\d{2})\s*$/)
  if (!m) return null
  return { from: m[1]!, to: m[2]! }
}

/** 从文件名前缀取日期（语料形如 `2026-09-10-20_10_00 开工：…`）。 */
function dateOf(path: string): string | null {
  const base = path.replace(/\\/g, '/').split('/').pop() ?? ''
  const m = base.match(/^(\d{4}-\d{2}-\d{2})/)
  return m ? m[1]! : null
}

/** 未入选明细的上限（与 render.ts 被动块同口径 8 条）：原因用计数，D 号只留给真被剔掉的那几条。 */
const RECALL_DROPPED_DETAIL_MAX = 8

/** 按原因聚合「未注入」：`k-limit×149` 这类纯上限溢出只报计数，不再把 149 个 D 号铺满一行。 */
function summarizeDropped(dropped: Array<{ id: number; title: string; reason: string }>): string {
  const groups = new Map<string, number[]>()
  for (const d of dropped) {
    const ids = groups.get(d.reason)
    if (ids) ids.push(d.id)
    else groups.set(d.reason, [d.id])
  }
  const parts: string[] = []
  for (const [reason, ids] of groups) {
    if (reason === 'k-limit') {
      parts.push(`k-limit×${ids.length}`)
      continue
    }
    const shown = ids.slice(0, RECALL_DROPPED_DETAIL_MAX).map((id) => `D${id}`).join(' ')
    const more = ids.length > RECALL_DROPPED_DETAIL_MAX ? ' …' : ''
    parts.push(`${reason}×${ids.length}${shown ? `（${shown}${more}）` : ''}`)
  }
  return parts.join(' · ')
}

export function formatRecallResult(
  workspace: WorkspaceRuntime,
  outcome: Awaited<ReturnType<WorkspaceRuntime['recall']>>,
  query: string,
  fullBody = false,
  debug = false,
): string {
  const lines: string[] = [`【记忆河流·memo_recall】「${query}」`]
  if (!outcome.injected && outcome.candidates.length === 0) {
    lines.push(`· 无结果：fallbackReason=${outcome.fallbackReason}`)
    lines.push(`· gate=${JSON.stringify(outcome.gate)}`)
    return lines.join('\n')
  }
  lines.push(
    `· Ω=${outcome.omega === null ? 'n/a' : outcome.omega.toFixed(3)} regime=${outcome.regime ?? '-'} mode=${outcome.mode} ` +
      `候选=${outcome.candidateCount} 注入=${outcome.selected.length}`,
  )
  /* 2026-10-17 修（用户报「主动调用给了不少无用信息」）：原先渲染 `candidates.slice(0, 12)`，
   * 与 k 无关——k=3 的调用会原样展出 12 条，其中 9 条紧接着又在「未注入」行里以 k-limit 出现；
   * 若用户只想要 3 条，多出的 9 条（含 120 字正文片段）就是纯噪声。现在只渲染**入选**条目（=k
   * 或预算允许的结果集），未入选的留在下面那一行的聚合计数里。 */
  const shown = outcome.selected
  if (shown.length === 0) {
    lines.push(`· 无入选：fallbackReason=${outcome.fallbackReason ?? 'none'}`)
  }
  for (const c of shown) {
    lines.push(
      `· D${c.id}「${c.title}」 score=${c.score.toFixed(4)} knn=${c.knnScore.toFixed(4)} role=${c.role} ` +
        `anchor=${c.anchorBonus.toFixed(3)} topology=${c.topologyBonus.toFixed(3)} ` +
        `omega=${c.omega === null ? 'n/a' : c.omega.toFixed(3)} regime=${c.riverRegime ?? '-'} ` +
        `tags=${c.matchedTags.join(',') || '-'}${c.rewardSuppressed ? ' [reward-suppressed]' : ''}` +
        /* G3（2026-10-15）：主动召回**照常返回**被取代条目，但要**标注出来**——
         * 用户问的往往正是「以前是怎么做的」，剔掉会丢决策史；可不说它已过期，
         * 模型就会把过期结论当当前事实用。标注是这一侧的义务。 */
        (c.supersededBy === undefined
          ? ''
          : c.supersededBy === null
            ? ' ⚠️已废止（曾被判定不再成立，无继任篇）'
            : ` ⚠️已被 D${c.supersededByD ?? '?'} 取代：结论可能已过期，先看继任篇`),
    )
    // `truncate` 的语义在这里落地。默认（未传）与 `true` 都给 120 字片段；
    // 只有**显式** `false` 才给全文——那是「深挖」路径，契约里写的正是
    // 「被动注入给线索，细节用 memo_recall 深挖」，而在此之前渲染端无条件
    // 截 120 字，把参数的效果整个盖掉（参数等于不存在）。
    const body = excerpt(c.body, fullBody ? Number.POSITIVE_INFINITY : 120)
    if (body) lines.push(`    ${body}`)
  }
  if (outcome.dropped.length > 0) {
    lines.push(`· 未注入 ${outcome.dropped.length} 条：${summarizeDropped(outcome.dropped)}`)
  }
  /* 完整 diagnostics（readoutDiagnostics / queryMorphology / selectionWeights…）≈1.4KB，
   * 是自检素材而不是补证素材；默认只留三个判读字段，深挖时传 debug:true 取全量。 */
  lines.push(
    debug
      ? `· diagnostics=${JSON.stringify(outcome.diagnostics)} fallbackReason=${outcome.fallbackReason ?? 'none'}`
      : `· 诊断：耗时=${outcome.elapsedMs}ms fallbackReason=${outcome.fallbackReason ?? 'none'} gate=${outcome.gate.gateVector}（完整 diagnostics 传 debug:true）`,
  )
  return lines.join('\n')
}

/* ────────────── G3 取代关系：D 编号 → fileId 的解析与落库（2026-10-15） ────────────── */

/**
 * 把「D 编号列表」解析成 fileId 并落取代关系；返回给人看的逐行报告（**不静默**）。
 *
 * 双口径：D 编号的**展示口径**是 chunk id（`memo_recall` 输出即此），但 `memo_update`
 * 历来也接受 fileId（D108 记过这个双口径），这里沿用同一兜底——先按 fileId 直接命中，
 * 再按 chunk id 反查。
 *
 * 逐条报出「不存在 / 指向自己 / 已应用」：静默丢掉一条取代声明 = 让过期结论继续被
 * 当作当前事实注入，正是本机制要治的病。解析 + 落库在同一次 `withDb` 内（SIGBUS 串行闸）。
 */
async function markSupersededByD(
  workspace: WorkspaceRuntime,
  newChunkId: number,
  ds: readonly number[],
  reason: string | null,
  markedBy: string,
): Promise<string[]> {
  return workspace.withDb(async () => {
    const files = workspace.store.files()
    const owners = workspace.store.chunkOwners()
    const newFileId = owners.get(newChunkId)?.fileId ?? files.find((f) => f.id === newChunkId)?.id ?? null
    if (newFileId === null) {
      return [`· ⚠️ 取代声明未生效：本篇（chunk D${newChunkId}）解析不到 fileId——请把这条异常报出来（不静默）`]
    }
    const lines: string[] = []
    const applied: string[] = []
    for (const d of ds) {
      const oldFileId = files.find((f) => f.id === d)?.id ?? owners.get(d)?.fileId ?? null
      if (oldFileId === null) {
        lines.push(`· ⚠️ supersedes D${d}：桶 ${workspace.paths.bucket} 里没有这个 D 编号（**未应用**）`)
        continue
      }
      if (oldFileId === newFileId) {
        lines.push(`· ⚠️ supersedes D${d}：指向本篇自己（已忽略）`)
        continue
      }
      workspace.store.markSuperseded({ oldFileId, newFileId, reason, markedBy })
      applied.push(`D${d}`)
    }
    if (applied.length > 0) {
      lines.unshift(
        `· 已声明取代：${applied.join(' ')} → 本篇（这些旧篇不再作为当前事实**被动注入**；主动 memo_recall 仍可见并标注）`,
      )
    }
    return lines
  })
}

/* ────────────── 写入核心（§7.1 硬契约 ②–⑤；memo_write 与 memo_approve 共用） ──────────────
 *
 * ⚠ 两个入口（手写 memo_write / 草稿一键批准 memo_approve）**必须共用这一份**校验与写入
 *   ——闸门逻辑一旦复制两份，口径迟早漂移（同族教训：firstSentence/excerpt 曾因两套
 *   过滤不一致导致注入块正文整行消失）。
 */
export interface WriteDiaryInput {
  /** 已定稿正文（含可选 Tag 行；tags 参数优先）。 */
  content: string
  /** 已定稿 Tag 列表（调用方负责来源：memo_write 从参数/Tag 行解析；approve 从词汇表策展）。 */
  tags: string[]
  /** 显式标题（空 → 正文 `#` 首行 → fallbackTitle → 拒绝；票 02 标题闸门，不再落「未命名」）。 */
  title: string
  /** 票 02：显式 title 与正文 `# ` 行皆无时的保底标题——memo_update 传改写目标原标题、
   *  memo_merge keep 模式传保留篇原标题（库内标题是强检索信号，改写不降级）。
   *  「未命名」残次品（isUntitledArtifact）不算保底 → 走 missing-title 拒绝。 */
  fallbackTitle?: string
  /** YYYY-MM-DD。 */
  date: string
  /** 桶名（diaryName）。 */
  bucket: string
  newTagReason: string
  /** 写入内容去重阈值（0=关；调用方从 config.write.dedupCosine 传入，核心默认 0.88）。 */
  dedupCosine?: number
  /** 票06：hub 闸门场景化——调用方解析的档位（tuningValues hubGateMode：0=off/1=suggest/2=enforce）
   * + 写侧会话形态（writeSessionShape）。不传（memo_merge）= 豁免：合并是去枢纽手术工具，
   * 源篇退役净文件数只减不增，拦它等于拦治疗。 */
  hubGate?: { mode: number; scoped: boolean; source: string }
  /** H7：调用方已声明的 supersedes 条数（memo_write 传 supersedeDs.length；update/merge/approve 缺省 0）。
   *  >0 时本闸门不触发——已结算的写入不需要再建议。 */
  supersedeDeclared?: number
  /** 拒绝/成功报告的前置段（memo_write 传写前回注；memo_approve 传草稿出处；memo_update 传改写目标+回注）。
   * 票 03：允许传 Promise——write/update/merge 传 composeReinjection(...) 的**在飞** Promise，
   * 让回注嵌入与 writeDiaryCore 的合批嵌入并行；memo_approve 仍传 string。 */
  preamble: string | Promise<string>
  /** §2 修法3（2026-10-17）：发起会话 id——写入成功时上报 SessionState.recentWrites
   *  （写入回声冷却判据）。缺省 = 不上报（冷却对该写入不生效）。 */
  sessionId?: string
  /** 改写模式（票 02）：按 D-id 定位目标，原路径重写、库内同路径 upsert（fileId 不变，
   *  使用台账足迹随之保留——同一篇记忆的刷新而非新记忆）。去重闸门自动豁免目标自身 chunk。 */
  updateOf?: { fileId: number; path: string }
  /** 去重闸门豁免集（票 03）：合并声明源的旧 chunk 不算孪生（豁免仅对声明源生效）。
   *  缺省 = updateOf 自身；未声明的第三篇近重复仍会被拒。 */
  exemptFileIds?: number[]
  /** 报告里的工具名（拒绝文案归属）。 */
  toolName: string
}

export interface WriteDiaryResult {
  status: 'written' | 'rejected'
  report: string
  chunkId?: number
  /** §2 修法3（2026-10-17）：写入成功时的 fileId（回声冷却的会话记账用；rejected 无）。 */
  fileId?: number
  filePath?: string
  title?: string
  tags?: string[]
}

export async function writeDiaryCore(
  workspace: WorkspaceRuntime,
  input: WriteDiaryInput,
): Promise<WriteDiaryResult> {
  // SIGBUS 防护：write/update/merge/approve 四入口全走这里，整段持工作区串行闸
  // （store 写 + embed await + rust 重建都在闸内；同工作区并发操作排队）。
  return workspace.withDb(() => writeDiaryCoreLocked(workspace, input))
}

async function writeDiaryCoreLocked(
  workspace: WorkspaceRuntime,
  input: WriteDiaryInput,
): Promise<WriteDiaryResult> {
  const logger: Logger = workspace.logger
  const { content, toolName, date, bucket } = input
  const tags = input.tags
  const healthLines: string[] = []

  /* 票 03：前置纯计算提前（newTags / full 的归一化不依赖任何 I/O）——让写侧合批嵌入
   * 立即启动，与调用方 preamble Promise 里的回注嵌入并行在飞。 */
  const existing = workspace.store.tags()
  const existingNames = new Set(existing.map((t) => t.name))
  const newTags = tags.filter((t) => !existingNames.has(t))
  /* 票 02 标题闸门（共用层一次覆盖 write/update/merge/approve 四入口）：
   * 派生链 = 显式 title > 正文首个 `# ` 标题行 > fallbackTitle（改写/合并保留篇原标题；
   * 「未命名」残次品不算保底）。三级皆无 → missing-title 拒绝——库内标题是强检索信号
   * （召回展示、memo_update/memo_merge 定位都吃它），宁拒不猜，不再自动落 `${date} 未命名`
   * （genshin-ts 存量实锤 + 2026-09-16 memo_update 活体复现，修复指引 docs/GUIDE-未命名存量修复.md）。
   * 附带修复：正文 `# ` 标题行一律从 body 剥掉——旧版 full 里标题行出现两次；
   * 2026-11-25 又实测到显式 title 分支漏剥（显式 title + 正文同一 `# 标题` 行 → 双标题）。 */
  const explicitTitle = input.title.trim()
  const heading = splitHeading(content)
  const fallbackTitle = (input.fallbackTitle ?? '').trim()
  const title =
    explicitTitle ||
    heading?.title ||
    (fallbackTitle && !isUntitledArtifact(fallbackTitle) ? fallbackTitle : '')
  // 标题行一律从 body 剥掉：无论标题源是显式参数还是正文 `# ` 行，模板都会再拼一次标题。
  // 旧式 `explicitTitle ? content : ...` 在「显式 title + 正文首行 `# 标题`」时保留标题行 →
  // full 里出现两个 `# 标题`（2026-11-25 实测，memo_read 照读两次）。heading 为空时 body 原样。
  const body = stripTagLine(heading ? heading.body : content)
  // heading 剥行后 body 以空行开头（原标题行后的空行），拼模板会得到双空行——压掉一个
  const bodyText = body.replace(/^[ \t]*\r?\n/, '')
  const full = title ? `# ${title}\n\n${bodyText}\n\nTag: ${tags.join(', ')}\n` : ''
  const dedupCosine = input.dedupCosine ?? 0.95 // 定标见 config.ts WriteConfig 注释

  /* 票 03 合批：原 newTags（同义漂移）/ full（去重+chunk 向量）/ tagVectors 三处串行单条 embed
   * → 一次批量请求 [...newTags, full]，写路径预算 15s + 失败重试 1 次（尾部硬顶 ~30s）。
   * 向量三用：③ 同义漂移检查 / ④.5 内容去重与 chunk 向量 / 新 Tag 向量（原 :396 调用点整个消掉）。
   * 票 02：标题源缺失时不起嵌入（马上要 missing-title 拒绝，省一次白飞的请求）。 */
  if (title && !workspace.embed.configured) {
    // 2026-09-29 实锤事故：嵌入未配置的会话连写 16 篇，chunk 向量全 NULL——KNN
    // 过滤 NULL 后这些日记从召回里**静默消失**，最宝贵的近期知识恰好隐身（D173–D195
    // SIGBUS 全系列）。NULL 向量不是可接受的降级，必须在工具结果里喊出来。
    healthLines.push(
      '· ⚠️ 嵌入未配置（apiUrl/apiKey 为空，config 与 config.env 都没给）：本篇 chunk 向量将落 NULL，KNN 召回不可见——知识隐身，配置恢复后需补嵌。',
    )
    logger.warn(`memo_write embed-unconfigured bucket=${bucket ?? '-'} chunk-vector=null（KNN 不可见）`)
  }
  const writeEmbed = title && workspace.embed.configured
    ? workspace.embed
        .embed([...newTags, full], WRITE_EMBED_OPTIONS)
        .then((v) => ({ ok: true as const, v }), (e: unknown) => ({ ok: false as const, e }))
    : null

  const preamble = await input.preamble // 回注嵌入此刻在飞；这里只是等前置段拼好
  const reject = (reason: string, extra = ''): WriteDiaryResult => ({
    status: 'rejected',
    report: `${preamble}\n\n❌ ${toolName} 被拒绝：${reason}${extra ? `\n${extra}` : ''}\n（拒绝即不落库；请修正后重试。）`,
  })

  /* ② 校验 */
  if (!content) return reject('content 为空')
  if (!title) {
    return reject(
      'missing-title：正文无 `# ` 标题行，也没有可用的标题来源',
      '库内标题是强检索信号，不再自动落「未命名」。修复：正文首行补 `# 标题`（memo_write 也可显式给 title 参数；' +
        'memo_update 改写「未命名」存量条目须在新正文首行给 `# 新标题`——存量一次性修复指引见 docs/GUIDE-未命名存量修复.md）。',
    )
  }
  if (tags.length === 0) {
    return reject(
      'missing-tag-line：必须有 Tag 行',
      '请在正文末尾加一行 `Tag: a, b, c`，或用 tags 参数给出 3–5 个 Tag。',
    )
  }
  if (tags.length > TAG_MAX) {
    return reject(`too-many-tags：${tags.length} 个 Tag 超过单篇上限 ${TAG_MAX}`, `Tags: ${tags.join(', ')}`)
  }
  if (tags.length < TAG_MIN) {
    return reject(`too-few-tags：${tags.length} 个 Tag 少于单篇下限 ${TAG_MIN}`, `Tags: ${tags.join(', ')}`)
  }
  const longTag = tags.find((t) => [...t].length > TAG_NAME_MAX)
  if (longTag) return reject(`tag-too-long：Tag 名 ≤${TAG_NAME_MAX} 字`, `「${longTag}」为 ${[...longTag].length} 字`)

  /* ②.5 票06：hub 闸门场景化——autonomous/delegation 会话写已枢纽化 Tag（桶内频次≥1/3）时
   * 从软警告升级：enforce 硬拒 + 词汇表内替代建议；suggest（缺省）放行但带观察段与日志行
   * （先观察后收紧——攒误伤证据再 memo_tuning hubGateMode=2）。交互会话不进这里（scoped=false），
   * 保持 composeReinjection 的现状软警告。频次口径 = 桶内跨篇数（tagFrequency() 是跨桶全局口径）。 */
  let hubObserve: { tag: string; count: number; files: number; advice: string[] } | null = null
  if (input.hubGate && input.hubGate.mode > 0 && input.hubGate.scoped) {
    const { counts, files: bucketFiles } = bucketTagCounts(workspace, bucket)
    if (bucketFiles > 0) {
      /* 改写目标已有的 Tag 不算「再堆」：它已计入跨篇数，改写不使频次 +1（拦它只会阻止修复）。 */
      const exempt = new Set(
        input.updateOf ? workspace.store.fileTags(input.updateOf.fileId).map((t) => t.name) : [],
      )
      const hubHit = tags.find((t) => !exempt.has(t) && (counts.get(t) ?? 0) / bucketFiles >= HUB_RATIO_LIMIT)
      if (hubHit) {
        const count = counts.get(hubHit) ?? 0
        const advice = hubTagAlternatives(workspace, hubHit, counts, bucketFiles)
        const where = `「${hubHit}」已挂 ${count}/${bucketFiles} 篇（≥1/3，桶=${bucket}），本会话形态=${input.hubGate.source}`
        if (input.hubGate.mode >= 2) {
          logger.info(
            `memo_write bucket=${bucket} rejected=hub-tag-scoped tag=${hubHit} ratio=${(count / bucketFiles).toFixed(3)} shape=${input.hubGate.source} alternatives=${advice.join(',')}`,
          )
          return reject(
            `hub-tag-scoped：${where}——autonomous/delegation 会话再堆枢纽 Tag 会把直接锚泛化（c9f838ba：26 子代理一夜推到 80.8%）`,
            `词汇表内替代建议：${advice.length > 0 ? advice.map((a) => `「${a}」×${counts.get(a) ?? 0}`).join(' ') : '（暂无非枢纽替代词——宁可少一个 Tag，或确认概念真变了再给 newTagReason）'}\n` +
              `交互会话不受此闸门约束（保持软警告）；档位来自 write.hubGateMode=2（enforce），可 memo_tuning 调回。`,
          )
        }
        hubObserve = { tag: hubHit, count, files: bucketFiles, advice }
      }
    }
  }

  /* 票 03 嵌入预算裁决：配置了嵌入但 15s×(1+重试) 后仍失败 → 整个写入以明确错误返回、不悬挂。
   * 不落无向量日记：chunk 向量为空的篇永不可 KNN 召回，旧文案许诺的「守护循环补算」并无对应代码
   * （grep daemon 无补算路径），且去重/同义闸门一旦空转就是复读机语料的污染入口（D10 教训）。
   * 未配置嵌入的环境不受影响——仍走原「跳过检查、向量留空」的离线路径。 */
  let writeVectors: Float32Array[] | null = null
  if (writeEmbed) {
    const r = await writeEmbed
    if (r.ok) {
      writeVectors = r.v
    } else {
      const err = String((r.e as Error)?.message ?? r.e)
      logger.warn(`${toolName} bucket=${bucket} rejected=embed-unavailable err=${err}`)
      return reject(
        `embed-unavailable：写路径嵌入在 ${WRITE_EMBED_TIMEOUT_MS / 1000}s 预算内重试 ${WRITE_EMBED_RETRIES} 次后仍失败`,
        `${err}\n本次写入已中止（未落库）；嵌入服务恢复后重试即可。`,
      )
    }
  }
  const fullVector: Float32Array | null = writeVectors ? (writeVectors[newTags.length] ?? null) : null
  const tagVectors: Float32Array[] = writeVectors ? newTags.map((_, i) => writeVectors![i]!) : []

  /* ③ 新 Tag 闸门 + 同义漂移检查（向量来自合批结果——同文本同端点，判定与串行版一致） */
  if (newTags.length > 0) {
    if (!input.newTagReason) {
      return reject(
        `unconfirmed-new-tags：引入库中不存在的 Tag 必须给 newTagReason`,
        `新 Tag：${newTags.join(', ')}\n若其中某个只是想表达已有概念，请复用：${[...existingNames].slice(0, 30).join(', ')}`,
      )
    }
    // 同义漂移：新 Tag 与既有 Tag 向量余弦 > 0.92 → 要求复用
    if (workspace.embed.configured) {
      for (let i = 0; i < newTags.length; i++) {
        const vec = tagVectors[i]!
        let best: { name: string; score: number } | null = null
        for (const tag of existing) {
          if (!tag.vector) continue
          const score = cosine(vec, tag.vector.subarray(0, workspace.resolved.dimension))
          if (!best || score > best.score) best = { name: tag.name, score }
        }
        if (best && best.score > SYNONYM_COSINE) {
          return reject(
            `synonym-of-existing-tag：新 Tag「${newTags[i]}」与既有 Tag「${best.name}」余弦 ${best.score.toFixed(4)} > ${SYNONYM_COSINE}`,
            '同义堆砌会造成 Tag 漂移——请复用既有 Tag（§1 语料治理）。',
          )
        }
      }
    } else {
      healthLines.push('· 同义漂移检查跳过（嵌入未配置）')
    }
  }

  /* ④ 写入（pre 必须在写入前取——⑤ 的「体检增量」是前后对比） */
  const pre = healthReport(workspace.store, bucket)
  const slug = slugify(title)

  /* ④.5 内容去重闸门（DESIGN §7.1 步 3.5）：新日记 vs 本桶既有 chunk 的最大余弦.
   * 写侧对称物 of inject.dedupeSelection——读侧防重复注入，写侧防重复入库。
   * 票 03：嵌入已在合批里算好（fullVector），此处不再二次 embed full。
   * twin 声明在块外（H7 复用）：去重扫描顺带产出「最相似旧篇」，供成功路径的推翻信号建议用。 */
  let twin: { path: string; score: number; chunkId: number } | null = null
  if (dedupCosine > 0 && fullVector) {
    const bucketChunks = workspace.store.chunks(bucket)
    const fileById = new Map(workspace.store.files(bucket).map((f) => [f.id, f.path]))
    /* 去重豁免（票 02/03）：改写目标与合并声明源自己的旧 chunk 不算孪生——
     * 「自我改写/合并文与原文相近」是合法用例；未声明的第三篇近重复仍受闸门约束。 */
    const exempt = new Set(input.exemptFileIds ?? (input.updateOf ? [input.updateOf.fileId] : []))
    /* twin.chunkId（H7）：D 编号展示口径=chunk id——报告行里指认「最相似旧篇」用。 */
    for (const c of bucketChunks) {
      if (exempt.has(c.file_id)) continue
      if (!c.vector) continue
      const score = cosine(fullVector, c.vector.subarray(0, workspace.resolved.dimension))
      if (!twin || score > twin.score) twin = { path: fileById.get(c.file_id) ?? `chunk#${c.id}`, score, chunkId: c.id }
    }
    if (twin && twin.score > dedupCosine) {
      logger.info(
        `memo_write bucket=${bucket} rejected=near-duplicate-diary cosine=${twin.score.toFixed(4)}>${dedupCosine} twin=${twin.path}`,
      )
      return reject(
        `near-duplicate-diary：与既有日记余弦 ${twin.score.toFixed(4)} > ${dedupCosine}`,
        `最像的一篇：${twin.path}\n被催出来的复读会把语料堆成回声室——写增量/转折，或合并进旧篇。`,
      )
    }
  }

  /* 改写模式：原路径重写（文件名保留首次写入时的日期-slug，路径即身份）；新建模式：新路径。
   * 护栏：目标路径在**工作区根之外**（导入语料常带源库绝对路径，如 VCP dailynote）→ 只更新库，
   * 不写磁盘——参照语料文件绝不能被工作区写路径触碰（票②实测教训）。 */
  const dir = join(workspace.paths.root, 'dailynote', slugify(bucket))
  mkdirSync(dir, { recursive: true })
  let filePath = input.updateOf ? input.updateOf.path : join(dir, `${date}-${Date.now().toString(36)}-${slug}.md`)
  const prevRow = input.updateOf
    ? (workspace.store.files().find((f) => f.id === input.updateOf!.fileId) ?? null)
    : null
  if (input.updateOf && !filePath.startsWith(workspace.paths.root)) {
    healthLines.push(`· 改写目标路径在工作区根之外，只更新库不落盘：${filePath}`)
    logger.warn(`memo_update path-outside-workspace bucket=${bucket} file=D${input.updateOf.fileId} path=${filePath}（库内已更新，磁盘未动）`)
  } else {
    writeFileSync(filePath, full)
  }

  const chunkVector: Float32Array | null = fullVector
  /* 票 03：tagVectors 已在合批结果里（writeVectors 前段）——原 :396 二次 embed 调用点删除。 */

  const tagIds: number[] = []
  tags.forEach((name, i) => {
    const isNew = !existingNames.has(name)
    tagIds.push(workspace.store.upsertTag(name, isNew ? (tagVectors[newTags.indexOf(name)] ?? null) : null))
    void i
  })
  const written = workspace.store.writeDiary({
    path: filePath,
    diaryName: bucket,
    checksum: createHash('sha256').update(full).digest('hex'),
    mtime: Date.now(),
    size: Buffer.byteLength(full, 'utf8'),
    content: full,
    chunkVector,
    tagIds,
  })
  logger.info(
    `memo_write bucket=${bucket} file=${filePath} chunk=D${written.chunkId} tags=${tags.join(',')} newTags=${newTags.join(',') || '-'}`,
  )
  /* 改写审计行（票 02）：哪篇、旧→新 checksum、改写后标题。 */
  if (input.updateOf) {
    logger.info(
      `memo_update bucket=${bucket} file=D${written.fileId} path=${filePath} ` +
        `checksum ${prevRow ? String(prevRow.checksum).slice(0, 12) : '?'}→${createHash('sha256').update(full).digest('hex').slice(0, 12)} ` +
        `title=${title} tags=${tags.join(',')}（原路径重写，fileId/台账足迹保留）`,
    )
  }
  /* 票06 suggest 档观察：放行但留痕——报告段 + hub-gate-observe 日志行（收紧的判据素材）。 */
  if (hubObserve) {
    logger.info(
      `hub-gate-observe bucket=${bucket} tag=${hubObserve.tag} ratio=${(hubObserve.count / hubObserve.files).toFixed(3)} ` +
        `shape=${input.hubGate!.source} mode=suggest alternatives=${hubObserve.advice.join(',')}（放行观察；收紧=memo_tuning hubGateMode=2）`,
    )
    healthLines.push(
      `· 【hub 闸门·观察】${hubObserve.tag} 已挂 ${hubObserve.count}/${hubObserve.files} 篇（≥1/3），本会话（${input.hubGate!.source}）又写它——已放行（hubGateMode=1 建议档）`,
      `· 替代建议：${hubObserve.advice.length > 0 ? hubObserve.advice.map((a) => `「${a}」`).join(' ') : '（暂无非枢纽替代词）'}；下次写增量换用替代词，或观察攒证后 memo_tuning hubGateMode=2 收紧为硬拒`,
    )
  }

  /* H7 suggest 档（2026-10-16，SPEC §6/H7）：推翻信号未结算检测——正文含信号词 + supersedes 未声明 +
   * 同主题旧篇在场（复用 ④.5 的 twin，零额外嵌入）→ 建议正文首行自声明 + memo_supersede 补账。
   * 机制依据 D309/D311：新篇正文明写推翻者误引骤降（78% vs 6%），折叠（L3）已验证 0% 误引——
   * 自声明是 L1 账目与 L3 折叠的共同前置。suggest 档不阻断；日志行供 G3 结算率统计
   * （建议出现次数 vs 实际补账次数——H7 上线后的回溯判据）。
   * v2（2026-10-16 用户判断）：H7 价值=写入时点的定向召回/注意力触发——把可能冲突的一对带进
   * 写入者视野即可，裁决与修复交给主模型（召回=再巩固窗口），精度次要。建议文案改三路裁决
   * 引导（推翻补账/延续并入/撞词忽略），触发逻辑与日志行不变。 */
  if (
    (input.supersedeDeclared ?? 0) === 0 &&
    twin !== null &&
    twin.score >= H7_SUGGEST_MIN_COS &&
    SUPERSEDE_SIGNAL.test(content)
  ) {
    logger.info(
      `h7-supersede-suggest bucket=${bucket} chunk=D${written.chunkId} cos=${twin.score.toFixed(2)} twin=D${twin.chunkId} superseded=none`,
    )
    healthLines.push(
      `· 【H7·推翻信号】正文含「作废/证伪/推翻」类信号但未声明 supersedes，且同主题旧篇在场：D${twin.chunkId}（cos=${twin.score.toFixed(2)}）——本条只负责把这对可能冲突的日记带到你眼前，是否成立由你裁决`,
      `  ① 确属推翻 → 正文首行自声明「推翻 D${twin.chunkId}…」（实测防误引 78% vs 6%，D309/D311）＋补账 memo_supersede(old=${twin.chunkId}, replacement=D${written.chunkId})，旧篇即不再作为当前事实被动注入`,
      `  ② 同题延续/推进（非推翻）→ memo_update 并入 D${twin.chunkId}，或本篇首行注明与它的关系`,
      `  ③ 仅撞词（引用/复盘他人的推翻用语）→ 忽略本条`,
    )
  }

  /* ⑤ 先算体检增量（同步快照，此刻无 AsyncTask 在飞），**再**放异步重建——顺序反了
   * 会让重建链的 ensureLoaded→recoverFromSqlite 抬高 nativeBusy，把下面的同步 store 读
   * 炸成 store-busy（实测：首写工作区，fire-and-forget 的同步前缀先跑）。
   * 快照语义不变：healthReport 读 files/file_tags，重建只写 rivermemo_artifacts，互不相干。 */
  const post = healthReport(workspace.store, bucket)
  const dNumWrite = makeDForm(workspace.store.chunkOwners())
  const inRiver = workspace.store
    .files()
    .filter((f) => f.id !== written.fileId)
    .map((f) => ({ id: f.id, tags: new Set(workspace.store.fileTags(f.id).map((t) => t.name)) }))
    .filter((f) => tags.some((t) => f.tags.has(t)))
    .map((f) => `D${dNumWrite(f.id)}`)

  /* 异步重建资产（fire-and-forget，不阻塞本次返回）：走 workspace.background
   * 脱离本函数的 ALS 闸上下文——否则其内部 engine 自闸经 ALS 直通，闸释放后
   * 变成闸外裸跑，与下一个持闸操作交错（护栏炸 store-busy）。 */
  /* 写入即置脏：无论后台重建是否跑到，下一次读都会自愈（见 native.ts artifactDirty）。 */
  workspace.engine.markArtifactDirty()
  workspace.background(async () => {
    try {
      if (await workspace.ensureLoaded()) {
        // ⚠ 顺序要紧：**先刷新原生日记索引，再重建资产**。
        // 只重建资产（旧写法）会让写入之后的召回全部跑在空索引上 ——
        // 实测 Ω 被压成 0.010 collapsed，直到进程重启才恢复 0.269 sparse。
        await workspace.engine.reloadDiaryIndex()
        await workspace.engine.ensureArtifact(true)
        logger.info(
          `memo_write artifact-rebuilt chunkIds=${workspace.engine.chunkIds.length}`,
        )
      } else {
        /* 不再静默：空库冷启动时 ensureLoaded() 为 false，旧代码在这里什么都不做、
         * 一行日志都不留，于是同进程内的召回全跑在空图上（Ω 0.010 collapsed）。 */
        logger.warn(
          'memo_write artifact-rebuild-skipped reason=not-loaded（已置脏，下一次召回会自愈重建）',
        )
      }
    } catch (e) {
      logger.warn(`memo_write artifact-rebuild-failed: ${String((e as Error)?.message ?? e)}`)
    }
  })
  // §2 修法3（2026-10-17）：写入成功 → 上报发起会话的写入足迹（写入回声冷却判据）。
  // 拿不到会话（运维件/无 exec 上下文）就跳过——冷却对该写入不生效，正确性不受影响。
  if (input.sessionId) {
    const st = peekSession(input.sessionId)
    if (st) noteRecentWrite(st, written.fileId, written.chunkId)
  }
  return {
    status: 'written',
    chunkId: written.chunkId,
    // §2 修法3（2026-10-17）：暴露 fileId 供调用方上报「本会话写入足迹」（回声冷却判据）。
    fileId: written.fileId,
    filePath,
    title,
    tags,
    report: [
      preamble,
      '',
      `✅ 已写入 D${written.chunkId}「${title}」 → ${filePath}`,
      `· 新 Tag：${newTags.length > 0 ? `${newTags.join(', ')}（理由：${input.newTagReason}）` : '无（全部复用既有 Tag）'}`,
      `· 该篇在河中的位置：与 ${inRiver.length} 篇既有日记共享 Tag${inRiver.length > 0 ? `（${inRiver.slice(0, 10).join(' ')}）` : ''}`,
      `· 新 Tag 频次：${tags.map((t) => `${t}×${post.counts.tags > 0 ? (workspace.store.tagFrequency().find((x) => x.name === t)?.count ?? 0) : 0}`).join(', ')}`,
      ...healthLines,
      '',
      formatHealth(post),
      post.components === 1 && pre.components === 1
        ? '· 体检增量：连通分量仍为 1 ✅'
        : `· 体检增量：连通分量 ${pre.components} → ${post.components}`,
    ].join('\n'),
  }
}

/* ────────────── 注册 ────────────── */

export function installTools(
  ctx: { tools: { register(tool: unknown): () => void } },
  deps: ToolDeps,
): void {
  const { config } = deps

  /* ────────────────────────────────────────────────────────────────────────────
   * **自我观测拦截器**（2026-10-19）
   *
   * 动机：本轮做的 `memo_read` 完工时只有探针 13/13，**没人知道它会不会被真实调用**。
   * 「工具存在」与「工具被用」之间隔着一条沟（对照 D345）。修法不是再加一个工具，
   * 而是让**每一次调用都留痕**——于是「有没有被用」变成一个可读的读数，而不是猜想。
   *
   * 形态：在这里包一层 `ctx.tools.register`，**14 个工具定义一行都不用改**。
   * 每个工具的 `execute` 被替换成「记开始 → 跑 → 记结束/错误」。
   *
   * 三条纪律（与 observation.ts 同）：
   *   ① 观测失败绝不抛（try/catch 包住，且不影响返回值）；
   *   ② 只记结构特征（`summarizeArgs` 把长文本压成 `len(N)`，不抄正文）；
   *   ③ 写 kv_store，不进 artifactSig。
   *
   * `memo_selfcheck` 自己**不记**（否则查观测会污染观测）。
   * ──────────────────────────────────────────────────────────────────────────── */
  const registeredToolNames = new Set<string>()
  const innerCtx = ctx /* 原始 ctx：拦截器必须调它注册，否则自我递归（实测爆栈） */
  const obsCtx = {
    tools: {
      register(tool: unknown): () => void {
        const t = tool as {
          name?: string
          execute?: (a: Record<string, unknown>, e: unknown) => unknown
        }
        if (t && typeof t.name === 'string') registeredToolNames.add(t.name)
        if (t && typeof t.name === 'string' && typeof t.execute === 'function' && t.name !== 'memo_selfcheck') {
          const inner = t.execute.bind(t)
          const toolName = t.name
          t.execute = async (args: Record<string, unknown>, exec: unknown) => {
            const started = Date.now()
            let failed = false
            try {
              return await inner(args, exec)
            } catch (e) {
              failed = true
              throw e
            } finally {
              try {
                const { cwd, sessionId } = viewerOf(exec)
                const ws = deps.getWorkspace(cwd)
                recordObservation(ws.store, {
                  tool: toolName,
                  at: started,
                  session: sessionId ?? undefined,
                  arg: summarizeArgs(args),
                  error: failed,
                  ms: Date.now() - started,
                })
              } catch {
                /* 观测失败绝不伤害主流程 */
              }
            }
          }
        }
        return innerCtx.tools.register(tool)
      },
    },
  }
  ctx = obsCtx as typeof ctx

  /* ── memo_tuning（§6.6） ── */
  registerMemoTuning(ctx, config)

  /* ── memo_recall（§7.2） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_recall',
      description:
        '主动补证：在记忆河流（VCPToolBox TagMemo/RiverMemo）里定向检索历史日记。被动注入给线索，本工具给细节。' +
        '返回**入选**候选（=k 条或预算内条数），每条两行：`· D<id>「<title>」 score= knn= role= anchor= topology= omega= regime= tags=[reward-suppressed]`，' +
        '下一行是其正文片段（默认 120 字；**显式** `truncate:false` 给全文，那是深挖的走法）。' +
        '末尾附 `· 未注入 N 条：k-limit×N · <其他原因>×N（D…）` 聚合行与一行诊断摘要；传 `debug:true` 取完整 diagnostics。',
      parameters: {
        query: { type: 'string', required: true, description: '检索意图（自然语言）。' },
        k: { type: 'number', description: '返回条数上限（缺省用注入配置的 k）。' },
        mode: {
          type: 'string',
          enum: ['tagmemo', 'rivermemo', 'dtsc', 'topology_v3'],
          description: '读出模式：topology_v3（默认，Ω/role 在这条上）/ dtsc / rivermemo / tagmemo（纯向量）。',
        },
        rerank: { type: 'boolean', description: '是否做原生重排（false = 只回 KNN 基线）。' },
        truncate: { type: 'boolean', description: '正文是否截断为首句。' },
        debug: {
          type: 'boolean',
          description: '附加完整 diagnostics（readoutDiagnostics/queryMorphology/selectionWeights 等自检字段）。诊断/复盘时用，日常补证不需要。',
        },
        timeRange: { type: 'string', description: '::Time 语义，如 2026-09-10~2026-09-11。' },
        folder: {
          type: 'string',
          description:
            '真路由：解析桶名→目标桶状态目录，直接在目标桶上执行检索（结果/诊断/使用台账均为目标桶口径——跨项目知识共享通道）。' +
            '缺省 = 当前工作区桶，行为不变。桶名同名冲突时可传 16 位工作区哈希消歧；目标桶不存在会报错并列出可用桶名。',
        },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        const query = String(args.query ?? '')
        const mode = (typeof args.mode === 'string' ? args.mode : config.inject.mode) as RecallOptions['mode']
        const rerank = args.rerank === undefined ? true : Boolean(args.rerank)
        const k = typeof args.k === 'number' && args.k > 0 ? args.k : config.inject.k
        const options: RecallOptions = {
          mode: rerank ? mode : 'tagmemo',
          k,
          tokenBudget: config.inject.tokenBudget,
          dynamicK: 1,
          gate: false, // 主动工具：不套被动门控（§1 不变量 2「主动工具负责定向核查」）
          gateThreshold: config.inject.gateThreshold,
          minKnnForReward: config.inject.minKnnForReward,
          queryId: `tool-recall-${Date.now()}`,
          // 票 05：会话级 tuning 注入（默认关——memo_tuning scope=session tieBreakerEnabled=1 可实验）。
          tieBreaker: tieBreakerParamsFrom(tuningValues(config, viewerOf(exec).sessionId)),
        }
        /* 票 01（recall-quality-0916）：folder 真路由——先解析桶名→状态目录，再把检索整体
         * 搬到目标桶上执行（旧实现是本桶检索后按 diaryName 事后过滤，跨桶查询必然 0 命中：
         * 目标条目根本不在本桶语料里）。不传 folder / folder=本桶名 → 行为完全不变。 */
        const folder = typeof args.folder === 'string' && args.folder.trim() ? args.folder.trim() : null
        let target = workspace
        if (folder && folder !== workspace.paths.bucket) {
          const resolution = resolveBucket(folder)
          if (!resolution.ok) return resolution.error
          // 解析回本桶根（桶名与 manifest 名不一致等情形）→ 走原工作区，等价缺省行为
          if (resolution.entry.hash !== workspace.paths.hash) target = acquireBucketRuntime(resolution.entry, config)
        }
        const outcome = await target.recall(query, options)
        // timeRange 过滤保留（在目标桶结果集上做，避免改原生载荷；folder 过滤随真路由消亡）
        // SIGBUS 防护：recall 的闸已随其返回释放，尾部 chunkOwners 读 + 台账写自行持目标桶闸。
        const range = parseTimeRange(typeof args.timeRange === 'string' ? args.timeRange : undefined)
        await target.withDb(async () => {
          if (range) {
            const owners = target.store.chunkOwners()
            const keep = (id: number): boolean => {
              const owner = owners.get(id)
              if (!owner) return false
              const d = dateOf(owner.path)
              return Boolean(d && d >= range.from && d <= range.to)
            }
            outcome.candidates = outcome.candidates.filter((c) => keep(c.id))
            outcome.selected = outcome.selected.filter((c) => keep(c.id))
            outcome.candidateCount = outcome.candidates.length
          }
          // 正文长度由 formatRecallResult 按「是否显式 truncate:false」决定；
          // 原来这里也截一次 120，与渲染端叠加后参数永远无效（见其调用点注释）。
          // 使用台账（票 01）：主动补证也是「使用」——只记工具**刻意呈现**的 selected（与被动注入同
          // 口径、同为预算内 k 条）。不记 candidates 列表：那是诊断溢出，11 篇语料下会把全库扫成
          // 「用过」，主动信号就失去「努力提取」的语义（testing effect 只认刻意检索）。
          // 票 01（recall-quality-0916）：跨桶召回的台账记在**目标桶**（target.store）——
          // 在哪条河里被捞起，足迹就留在哪条河。
          try {
            if (outcome.selected.length > 0) recordUsage(target.store, outcome.selected.map((c) => c.fileId), 'active')
          } catch {
            /* 台账失败静默：观测不能伤害补证 */
          }
        })
        const text = formatRecallResult(target, outcome, query, args.truncate === false, args.debug === true)
        return target === workspace
          ? text
          : `· 🔄 folder 路由 → 桶=${target.paths.bucket}@${target.paths.hash}（cwd=${target.paths.cwd}；检索/诊断/台账均为此桶口径）\n${text}`
      },
    }),
  )

  /* ── memo_tags（§7.4） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_tags',
      description: 'Tag 词汇表：按频次排序的既有 Tag 清单，供续写日记时复用（写前先看，避免同义 Tag 漂移）。',
      parameters: { limit: { type: 'number', description: '返回条数（缺省 30）。' } },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        const limit = typeof args.limit === 'number' && args.limit > 0 ? args.limit : 30
        /* SIGBUS 防护：词汇表读 store 走工作区串行闸。 */
        return workspace.withDb(async () => {
          const freq = workspace.store.tagFrequency()
          const total = workspace.store.files().length
          const lines = [`【记忆河流·memo_tags】桶=${workspace.paths.bucket} 共 ${freq.length} 个 Tag / ${total} 篇日记`]
          for (const t of freq.slice(0, limit)) {
            const ratio = total > 0 ? t.count / total : 0
            const flag = ratio >= HUB_RATIO_LIMIT ? '  ⚠️枢纽(≥1/3)' : ''
            lines.push(`· ${t.name}  ×${t.count}${flag}`)
          }
          if (freq.length > limit) lines.push(`· …还有 ${freq.length - limit} 个（提高 limit 查看）`)
          lines.push('· 写新日记时优先复用以上 Tag；只有概念真正变化时才创建新 Tag（需在 memo_write 里给出 newTagReason）。')
          return lines.join('\n')
        })
      },
    }),
  )

  /* ── memo_buckets（桶地图：本机全部记忆桶清单/规模/继承——folder 跨桶补证的正门。
   * 设计取舍：纯文件系统读（manifest + dailynote 目录），不开任何桶的 sqlite——
   * WAL 双库契约下为列桶跨 30 个桶开库是事故配方；篇数=文件数近似即可。 ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_buckets',
      description:
        '记忆桶地图：列出本机全部记忆桶（桶名/16位哈希/工作区路径/篇数/最近活动/继承的上级桶；★=当前会话本桶）。' +
        '记忆按工作区分桶，本桶≠全世界——环境、路径、全局裁决这类跨项目知识可能住在其他桶：' +
        '对这类主题下结论前先看地图，再用 memo_recall 的 folder=桶名 跨桶复核。',
      parameters: {},
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(_args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const me = deps.getWorkspace(cwd)
        const entries = listBuckets()
        if (entries.length === 0) return `【记忆河流·memo_buckets】状态根下没有桶（${memoRiverRoot()}）。`
        const lines = [`【记忆河流·memo_buckets】本机共 ${entries.length} 个桶（按最近活动排序；★=当前会话本桶）`]
        for (const e of entries.slice(0, 30)) {
          const diaryDir = join(e.root, 'dailynote', e.bucket)
          let count = 0
          let act = e.updatedAt
          try {
            const files = readdirSync(diaryDir).filter((f) => f.endsWith('.md') || f.endsWith('.txt'))
            count = files.length
            act = Math.max(act, statSync(diaryDir).mtimeMs)
          } catch {
            /* 目录缺失：篇数记 0 */
          }
          const when = act > 0 ? new Date(act).toISOString().slice(0, 16).replace('T', ' ') : '—'
          const inherit = readInheritConfig(e.root)
          const star = e.hash === me.paths.hash ? '★' : '·'
          lines.push(
            `${star} ${e.bucket}@${e.hash.slice(0, 16)}  ${count}篇  ${when}  ${e.cwd ?? e.root}` +
              (inherit.length > 0 ? `  继承→${inherit.join('、')}` : ''),
          )
        }
        if (entries.length > 30) lines.push(`· …还有 ${entries.length - 30} 个（folder 可传 16 位哈希点名访问）`)
        lines.push('· 跨桶补证：memo_recall folder=桶名或16位哈希（错名报错会列出全部可用桶）；跨项目事实写进权威桶，别散落子项目桶。')
        return lines.join('\n')
      },
    }),
  )

  /* ── memo_read（按 D 号读全文；只读，2026-10-19） ── */
  //
  /* 为什么需要：注入块与 memo_recall 只给「D 号 + 标题 + 摘要」，而 13 个 memo_* 工具里
   * 唯一接收 `id` 参数的是 `memo_update` —— 也就是**写路径**。模型拿到 D 号后，
   * 唯一能按号寻址的动作是「改写它」；想读全文只能重写 query 再赌一次召回。
   * 依据 research/bili-agi-2026-10-19/notes/UPGRADE-PLAN.md P1（Headroom 的 CCR 第三段 retrieve）。 */
  ctx.tools.register(
    defineTool({
      name: 'memo_read',
      description:
        '按 D 编号读取一篇日记的**完整正文**（只读，不修改）。' +
        '被动注入块与 memo_recall 只给摘要与 D 号；需要完整论证、精确数字或全部 Tag 时用本工具按号取全文。' +
        '找不到时明确报错，不静默返回空。',
      parameters: {
        id: { type: 'number', description: '目标 D-id（memo_recall/memo_stats/注入块里的 D 编号）。与 title 二选一。' },
        title: { type: 'string', description: '目标标题子串（匹配多篇时列出候选让你用 id 重试）。与 title 二选一。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        return workspace.withDb(async () => {
          const chunks = workspace.store.chunks()
          const owners = workspace.store.chunkOwners()
          /* 双口径解析。**顺序很重要**（2026-10-19 口径统一）：
           * `chunk.id` 是 AUTOINCREMENT 且 `memo_update` 走 DELETE+重插，会漂移；
           * `files.id` 稳定。旧实现先查 chunk id —— 对一个恰好等于某 chunk id 的 fileId
           * 会解析到**别的篇**（实测当前 0 条命中该交叉，但形状有雷）。
           * 现在先按 chunk id（展示口径，注入块与本工具都印它），再按 fileId 兜底；
           * 若两者指向**不同**条目，按展示口径走（因为用户看到的是 chunk id）。 */
          const resolveChunk = (n: number): { fileId: number; chunk: (typeof chunks)[number] } | null => {
            const byChunk = chunks.find((c) => c.id === n)
            if (byChunk) {
              const first = chunks.filter((c) => c.file_id === byChunk.file_id).sort((a, b) => a.chunk_index - b.chunk_index)[0]
              return { fileId: byChunk.file_id, chunk: first ?? byChunk }
            }
            const owner = owners.get(n)
            if (owner) {
              const first = chunks.filter((c) => c.file_id === owner.fileId).sort((a, b) => a.chunk_index - b.chunk_index)[0]
              return first ? { fileId: owner.fileId, chunk: first } : null
            }
            /* 最后：把它当 fileId 直接查（台账/其他视图可能印 fileId） */
            const byFileId = chunks.filter((c) => c.file_id === n).sort((a, b) => a.chunk_index - b.chunk_index)[0]
            return byFileId ? { fileId: n, chunk: byFileId } : null
          }
          const titleOf = (fileId: number): string => {
            const cs = chunks.filter((c) => c.file_id === fileId).sort((a, b) => a.chunk_index - b.chunk_index)
            const first = cs[0]?.content ?? ''
            const m = first.match(/^#\s+(.+)$/m)
            return m ? m[1]!.trim() : (cs[0] ? first.split('\n')[0]!.slice(0, 60) : `file#${fileId}`)
          }

          let hit: { fileId: number; chunk: (typeof chunks)[number] } | null = null
          if (typeof args.id === 'number') {
            hit = resolveChunk(args.id)
            if (!hit) {
              return `【记忆河流·memo_read】桶 ${workspace.paths.bucket} 里没有 D${args.id}。\n· 用 memo_recall 或 memo_stats 取有效 D 号。`
            }
          } else if (typeof args.title === 'string' && args.title.trim()) {
            const needle = args.title.trim()
            const fileIds = [...new Set(chunks.map((c) => c.file_id))]
            const hits = fileIds.filter((fid) => titleOf(fid).includes(needle))
            if (hits.length === 0) {
              return `【记忆河流·memo_read】桶 ${workspace.paths.bucket} 里没有标题含「${needle}」的日记。`
            }
            if (hits.length > 1) {
              const shown = hits.slice(0, 10).map((fid) => {
                const c = chunks.filter((x) => x.file_id === fid).sort((a, b) => a.chunk_index - b.chunk_index)[0]
                return `· D${c?.id ?? fid}「${titleOf(fid)}」`
              })
              return (
                `【记忆河流·memo_read】「${needle}」匹配 ${hits.length} 篇，请用 id 指定：\n` +
                shown.join('\n') +
                (hits.length > 10 ? `\n· …还有 ${hits.length - 10} 篇` : '')
              )
            }
            const fid = hits[0]!
            const first = chunks.filter((c) => c.file_id === fid).sort((a, b) => a.chunk_index - b.chunk_index)[0]
            hit = first ? { fileId: fid, chunk: first } : null
            if (!hit) return `【记忆河流·memo_read】D 编号解析失败（fileId=${fid}）。`
          } else {
            return '【记忆河流·memo_read】需要 id 或 title 之一。'
          }

          const body = chunks
            .filter((c) => c.file_id === hit!.fileId)
            .sort((a, b) => a.chunk_index - b.chunk_index)
            .map((c) => c.content)
            .join('\n')
          const tagNames = workspace.store.fileTags(hit.fileId).map((t) => t.name)
          const sup = workspace.store.supersessions()
          const dNumRead = makeDForm(workspace.store.chunkOwners())
          const supersededBy = sup.get(hit.fileId)
          const supersedes = [...sup.values()].filter((s) => s.newFileId === hit!.fileId)

          const head =
            `【记忆河流·memo_read】D${hit.chunk.id}「${titleOf(hit.fileId)}」\n` +
            `· 桶=${workspace.paths.bucket} 字数=${body.length}` +
            (tagNames.length > 0 ? ` Tag=${tagNames.join(', ')}` : '')
          const rel: string[] = []
          if (supersededBy) {
            rel.push(
              `· ⚠️ 本篇已被 D${supersededBy.newFileId === null ? '(废止)' : dNumRead(supersededBy.newFileId)} 取代` +
                (supersededBy.reason ? `（${supersededBy.reason}）` : '') +
                '——不再作为当前事实',
            )
          }
          if (supersedes.length > 0) rel.push(`· 本篇取代了 ${supersedes.map((s) => `D${dNumRead(s.oldFileId)}`).join('、')}`)
          /* 按号回读是**最强的刻意使用信号**（UPGRADE-PLAN-v2 D1-2）：读的是哪条就是哪条，
           * 唯一能唯一归因到单条的动作。之前这张工具体内没有任何记账，信号白躺在那里。
           * 记账失败不阻断读取（观测不能伤害主流程）。 */
          try {
            recordUsage(workspace.store, [hit.fileId], 'active')
          } catch {
            /* 静默：台账问题不得让读全文失败 */
          }
          return [head, ...rel, '', body].join('\n')
        })
      },
    }),
  )

  /* ── memo_selfcheck（生命体征自检；2026-10-19） ── */
  //
  /* 为什么需要这个工具：今天最大的发现是一个**形状**——本仓有好几处「以为在跑、其实空转」
   * 或者「建好了、没人用」的组件，而没有任何地方会说出来。
   * 压缩式遗忘引擎条件恒假却静默；hurt 传感器建了不印；memo_read 落地后没人知道它被调过几次。
   *
   * 它与 memo_stats 的分工：
   *   · memo_stats  = **语料**体检（数据长什么样：连通性/Tag 分布/覆盖）
   *   · memo_selfcheck = **系统**体检（组件是活着还是空转：四态 live/idle/inert/unknown）
   * 两者互补：语料可以很健康，而引擎全是空转。
   */
  ctx.tools.register(
    defineTool({
      name: 'memo_selfcheck',
      description:
        '记忆系统**生命体征自检**：逐个组件报「活着 / 还判断不了 / 空转 / 不知道」四态，' +
        '并给出判定依据与建议。区别于 memo_stats（那是语料体检）。' +
        '重点回答 spec 状问题：某个工具到底有没有被调过、遗忘引擎的阈值在当前规模还可达吗、Critic 的零是真的零还是没接上。',
      parameters: {
        rebuild: { type: 'boolean', description: '是否顺带重建原生资产（缺省 false）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        return workspace.withDb(async () => {
          const store = workspace.store
          const obs = readObservations(store)
          const now = Date.now()
          const spanHours =
            obs.length > 1 ? (now - Math.min(...obs.map((o) => o.at))) / 3_600_000 : 0
          const vitals = []

          /* ① 工具活跃度：每个已注册的 memo_* 工具各报一条。
           * 这是把「不知道有没有被用」变成读数的关键一步。 */
          for (const name of [...registeredToolNames].sort()) {
            vitals.push(vitalForTool(obs, name, 7 * 86_400_000, now))
          }

          /* ② Critic 传感器 */
          const ledger = [...readUsageLedger(store).values()]
          vitals.push(vitalForCritic(ledger, spanHours))

          /* ③ 压缩式遗忘引擎：现算「条件是否可达」（不读守护轮缓存，避免读到陈旧） */
          const files = store.files()
          const cfgCons = config.maintenance.consolidation
          let maxIdleDays = 0
          let maxPairCos = 0
          const stamps: number[] = []
          for (const e of ledger) {
            const t = Math.max(e.lastPassiveAt ?? 0, e.lastActiveAt ?? 0)
            if (t > 0) stamps.push(t)
          }
          if (stamps.length > 0) {
            const newest = Math.max(...stamps)
            const oldest = Math.min(...stamps)
            maxIdleDays = (newest - oldest) / 86_400_000
          }
          /* 两两最大余弦：只在样本足够算（>1 篇且有条目向量）时算，且限制在 120 篇内防 O(n²) 过慢。 */
          if (files.length > 1 && files.length <= 120) {
            const vecs = store
              .chunks()
              .map((c) => ({ fileId: c.file_id, v: c.vector }))
              .filter((x): x is { fileId: number; v: Float32Array } => !!x.v)
            for (let i = 0; i < vecs.length; i += 1) {
              for (let j = i + 1; j < vecs.length; j += 1) {
                if (vecs[i]!.fileId === vecs[j]!.fileId) continue
                const c = cosine(vecs[i]!.v, vecs[j]!.v)
                if (c > maxPairCos) maxPairCos = c
              }
            }
          }
          vitals.push(
            vitalForConsolidation({
              totalFiles: files.length,
              maxIdleDays,
              maxPairCos,
              minAgeDays: cfgCons.minAgeDays,
              overlapCosine: cfgCons.overlapCosine,
              candidates: 0,
            }),
          )

          const lines = [formatVitals(vitals)]
          lines.push(
            `· 观测环：${obs.length} 条 / 上限 ${OBSERVATION_CAP}，跨度 ${spanHours.toFixed(1)}h` +
              (obs.length === 0 ? '（**空** —— 说明拦截器还没跑过，或本桶确实没工具调用）' : ''),
          )
          if (args.rebuild === true) {
            const loaded = await workspace.ensureLoaded()
            if (loaded) {
              const state = await workspace.engine.ensureArtifact(true)
              lines.push(`· 原生资产已重建：sig=${state.artifactSig.slice(0, 24)}… 节点=${state.nodeCount} 边=${state.edgeCount}`)
            }
          }
          return lines.join('\n')
        })
      },
    }),
  )

  /* ── memo_stats（§7.3 四项体检） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_stats',
      description:
        '语料体检（四项判据）+ ⑤ 使用台账视图（最常被召回/从未使用/陈旧度，主动与被动分开；kv 观测，不进打分）。' +
        '①连通分量数（必须=1）②最大 Tag 频次/总篇数（<1/3）③Ω 分布（近 N 次，报分布不只报均值）④未覆盖率。',
      parameters: { rebuild: { type: 'boolean', description: '是否顺带强制重建原生资产（缺省 false，按 artifactSig 比对）。' } },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        /* SIGBUS 防护：体检读 store 与 ensureArtifact 的原生重建不得交错——整段持工作区串行闸
         * （ensureLoaded/engine.ensureArtifact 的自闸在闸内经 ALS 直通，不会二次排队）。 */
        return workspace.withDb(async () => {
          const report = healthReport(workspace.store, workspace.paths.bucket)
          const lines = [formatHealth(report)]
          const loaded = await workspace.ensureLoaded()
          if (loaded) {
            const state = await workspace.engine.ensureArtifact(args.rebuild === true)
            lines.push(
              `· 原生资产：artifactSig=${state.artifactSig.slice(0, 24)}… 节点=${state.nodeCount} 边=${state.edgeCount} ` +
                `persisted=${state.persisted} resident=${state.resident} 本次重建耗时=${state.elapsedMs}ms`,
            )
          } else {
            lines.push('· 原生资产：未载入（native-unavailable）')
          }
          return lines.join('\n')
        })
      },
    }),
  )

  /* ── memo_patrol（票 10：只读质量巡检 → 修正建议闭环的检出半边） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_patrol',
      description:
        '语料质量巡检（只读，票10）：检出三类已写入质量问题——①hub Tag 超限（频次≥1/3，直接锚泛化）②未命名/占位标题存量③同轴近重复簇（文件质心余弦≥0.80）' +
        '——输出具体修正建议（哪篇/什么问题/建议 memo_update 还是 memo_merge）。不代批、不静默手术：执行需在场者确认。',
      parameters: {
        folder: { type: 'string', description: '真路由桶名（缺省=当前工作区桶；跨桶巡检用，同 memo_recall 语义）。' },
        hubRatio: { type: 'number', description: 'hub 判定阈值（频次/篇数），缺省 0.333。' },
        nearDupCosine: { type: 'number', description: '近重复质心余弦阈值，缺省 0.80。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        /* 票 01 folder 真路由同款：解析桶名→状态目录，巡检整体在目标桶上执行。 */
        const folder = typeof args.folder === 'string' && args.folder.trim() ? args.folder.trim() : null
        let target: WorkspaceRuntime = workspace
        if (folder && folder !== workspace.paths.bucket) {
          const resolution = resolveBucket(folder)
          if (!resolution.ok) return resolution.error
          if (resolution.entry.hash !== workspace.paths.hash) target = acquireBucketRuntime(resolution.entry, config)
        }
        /* SIGBUS 防护：巡检整库扫描（files/chunks/向量）持目标桶的工作区串行闸。 */
        return target.withDb(async () => {
          const result = patrolBucket(target.store, target.paths.bucket, {
            hubRatio: typeof args.hubRatio === 'number' && args.hubRatio > 0 && args.hubRatio <= 1 ? args.hubRatio : undefined,
            nearDupCosine:
              typeof args.nearDupCosine === 'number' && args.nearDupCosine > 0 && args.nearDupCosine < 1
                ? args.nearDupCosine
                : undefined,
            dimension: target.resolved.dimension,
          })
          const patrolLogger: Logger = target.logger
          patrolLogger.info(
            `memo_patrol bucket=${target.paths.bucket} scanned=${result.scanned} findings=${result.findings.length} ` +
              `hub=${result.findings.filter((f) => f.kind === 'hub').length} untitled=${result.findings.filter((f) => f.kind === 'untitled').length} ` +
              `near-dup=${result.findings.filter((f) => f.kind === 'near-dup').length}`,
          )
          return result.text
        })
      },
    }),
  )

  /* ── memo_write（§7.1 硬契约） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_write',
      description:
        '写一篇日记进记忆河流。执行顺序固定：①回注旧 Tag 词汇表 + 语义相关旧日记 + 枢纽警告 ②校验（必须有 Tag 行、3–5 个 Tag、Tag ≤20 字、不得与既有 Tag 同义）' +
        '③新 Tag 闸门（引入库中不存在的 Tag 必须给 newTagReason）④写入 files/file_tags/tags/chunks + 嵌入 + 索引追加 + 资产重建 ⑤返回体检增量。' +
        '拒绝条件会明确报错，不静默。' +
        '**若本篇推翻了某篇旧日记的结论**（不是延续、不是补充，而是「以前那样做/那样说，现在不成立了」），' +
        '用 supersedes 声明那些旧篇的 D 编号——被取代的条目不再作为**当前事实**被被动注入，' +
        '主动 memo_recall 仍可见并标注「已被本篇取代」。只是主题相似/同一件事的续写，走 memo_update 并入，不要用 supersedes。',
      parameters: {
        content: { type: 'string', required: true, description: '正文（末尾可含 Tag 行）。写清四要素：延续什么/转折什么/因果链/教训。' },
        tags: { type: 'array', items: { type: 'string' }, description: 'Tag 列表（建议；缺省从正文 Tag 行解析）。' },
        title: { type: 'string', description: '标题（缺省取正文首行 # 标题；两者皆无会被拒——不再落「未命名」）。' },
        date: { type: 'string', description: '日期 YYYY-MM-DD（缺省今天）。' },
        folder: { type: 'string', description: '工作区桶名（缺省 = 当前工作区桶）。' },
        supersedes: {
          type: 'array',
          items: { type: 'number' },
          description:
            'G3：本篇**推翻**了哪些旧日记的结论（D 编号，可多个；也接受 fileId）。被声明的旧篇不再作为当前事实被动注入，' +
            '主动召回仍返回并标注。仅用于「结论被取代」；主题相似请改用 memo_update 并入。' +
            '纯撤回某篇而不指向继任篇（废止），用 memo_supersede。',
        },
        newTagReason: {
          type: 'string',
          description: '引入库中不存在的新 Tag 时，必须给出「概念确实变了」的理由，否则拒绝。',
        },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const viewer = viewerOf(exec)
        const { cwd } = viewer
        const baseWorkspace = deps.getWorkspace(cwd)
        const routed = routeWorkspaceByFolder(args.folder, baseWorkspace, config)
        if (!routed.ok) return routed.error
        const workspace = routed.target
        const content = String(args.content ?? '').trim()
        const bucket = workspace.paths.bucket // folder 语义已由 routeWorkspaceByFolder 真路由接管（哈希消歧时 folder≠桶名）
        const date = typeof args.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(args.date) ? args.date : new Date().toISOString().slice(0, 10)
        const newTagReason = typeof args.newTagReason === 'string' ? args.newTagReason.trim() : ''

        /* ① 回注：旧 Tag 词汇表 + 相关旧日记 + 枢纽警告（票 03：传 Promise 不 await——
         *    回注嵌入与 writeDiaryCore 的合批嵌入并行在飞，墙钟 ≈ 一次 RTT）。 */
        const reinjection = composeReinjection(workspace, content, [], bucket)

        /* ②–⑤ 校验 + 闸门 + 写入 + 体检：与 memo_approve 共用同一份核心（writeDiaryCore），
         *    闸门口径只此一份——两个入口漂移 = 静默 bug（firstSentence/excerpt 同族教训）。 */
        const fromArg = Array.isArray(args.tags) ? (args.tags as unknown[]).map((t) => String(t).trim()).filter(Boolean) : []
        const tags = fromArg.length > 0 ? fromArg : parseTagLine(content)
        const title = typeof args.title === 'string' ? args.title.trim() : ''
        /* G3 解析上移（H7）：writeDiaryCore 要用「已声明条数」决定是否触发推翻信号建议。 */
        const supersedeDs = Array.isArray(args.supersedes)
          ? [...new Set((args.supersedes as unknown[]).map((n) => Number(n)).filter((n) => Number.isFinite(n)))]
          : []
        const result = await writeDiaryCore(workspace, {
          content,
          tags,
          title,
          date,
          bucket,
          dedupCosine: config.write.dedupCosine,
          /* 票06：hub 闸门场景化——档位走 tuning（preset/session 均可调），形态来自 exec 头+SessionState。 */
          hubGate: {
            mode: tuningValues(config, viewer.sessionId).hubGateMode ?? config.write.hubGateMode,
            ...writeSessionShape(exec),
          },
          newTagReason,
          preamble: reinjection,
          /* H7：已声明 supersedes 的写入不再触发推翻信号建议。 */
          supersedeDeclared: supersedeDs.length,
          /* §2 修法3：上报本会话写入足迹（回声冷却）。 */
          sessionId: viewer.sessionId ?? undefined,
          toolName: 'memo_write',
        })
        /* G3（2026-10-15）：落「取代声明」——放在写入**成功之后**。写失败就不该产生取代关系，
         * 否则一次被拒的写入会留下悬空的取代边，把一篇好日记从被动注入里悄悄摘掉。 */
        if (supersedeDs.length === 0) return result.report
        const newChunkId = Number(result.chunkId)
        if (!Number.isFinite(newChunkId)) {
          return `${result.report}\n· ⚠️ 取代声明未生效：本篇 chunkId 不可得（写入返回里没有）——请把这条异常报出来（不静默）`
        }
        const g3 = await markSupersededByD(workspace, newChunkId, supersedeDs, null, 'write')
        return `${result.report}\n${g3.join('\n')}`
      },
    }),
  )

  /* ── memo_update（票 02：单篇原地改写，兑去重闸门「或合并进旧篇」的承诺） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_update',
      description:
        '改写一篇既有日记（原地更新，不是新建）：按 D-id 或标题子串定位目标，提交新全文，' +
        '走与 memo_write 完全一致的 Tag 闸门（同义漂移/新 Tag 理由/枢纽警告）与体检增量；' +
        '磁盘原路径重写、库内同路径 upsert（fileId 不变，使用台账足迹保留）；' +
        '改写目标自身豁免内容去重（自我改写与原文相近是合法用例），但与其他篇近重复仍会被拒。' +
        '新正文无 `# ` 标题行时保留目标原标题（标题是强检索信号，不降级「未命名」；改写「未命名」存量条目须在新正文首行补 `# 新标题`，否则 missing-title 拒绝）。' +
        '适用：修正错误、精简冗长、把新进展合并进旧篇（压缩式遗忘的单篇手动路径）。',
      parameters: {
        id: { type: 'number', description: '目标 D-id（memo_recall/memo_stats 输出里的 D 编号）。与 title 二选一。' },
        title: { type: 'string', description: '目标标题子串（匹配多篇时列出候选让你用 id 重试）。与 id 二选一。' },
        content: { type: 'string', required: true, description: '新全文（整篇替换；末尾可含 Tag 行）。' },
        tags: { type: 'array', items: { type: 'string' }, description: 'Tag 列表（建议；缺省从正文 Tag 行解析）。' },
        date: { type: 'string', description: '日期 YYYY-MM-DD（缺省保持今天；只影响正文，不改文件名）。' },
        folder: { type: 'string', description: '工作区桶名（缺省 = 当前工作区桶）。' },
        newTagReason: { type: 'string', description: '新 Tag 必须给「概念确实变了」的理由（同 memo_write）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const viewer = viewerOf(exec)
        const { cwd } = viewer
        const baseWorkspace = deps.getWorkspace(cwd)
        const routed = routeWorkspaceByFolder(args.folder, baseWorkspace, config)
        if (!routed.ok) return routed.error
        const workspace = routed.target
        const content = String(args.content ?? '').trim()
        const bucket = workspace.paths.bucket // folder 语义已由 routeWorkspaceByFolder 真路由接管（哈希消歧时 folder≠桶名）
        const date = typeof args.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(args.date) ? args.date : new Date().toISOString().slice(0, 10)
        const newTagReason = typeof args.newTagReason === 'string' ? args.newTagReason.trim() : ''

        /* ⓪ 目标解析：id / title 恰好给一个；标题匹配 chunk 首行（# 标题），歧义列出候选
         * SIGBUS 防护：前读（files/chunks）持闸；后续 1063 处的 chunk 兜底也用同一份快照。 */
        const hasId = typeof args.id === 'number' && Number.isFinite(args.id)
        const titleQuery = typeof args.title === 'string' ? args.title.trim() : ''
        if (hasId === Boolean(titleQuery)) {
          return '❌ memo_update：给 id（D 编号）或 title（标题子串）二者之一，恰好一个。'
        }
        const { bucketFiles, chunksSnapshot } = await workspace.withDb(async () => ({
          bucketFiles: workspace.store.files(bucket),
          chunksSnapshot: workspace.store.chunks(bucket).map((c) => ({
            id: Number(c.id),
            file_id: c.file_id,
            content: String(c.content ?? ''),
          })),
        }))
        const chunkTitle = new Map<number, string>()
        for (const c of chunksSnapshot) {
          const m = /^#\s+(.+)$/m.exec(c.content)
          if (m && !chunkTitle.has(c.file_id)) chunkTitle.set(c.file_id, m[1]!)
        }
        const chunkIdByFile = new Map<number, number>()
        for (const c of chunksSnapshot) if (!chunkIdByFile.has(c.file_id)) chunkIdByFile.set(c.file_id, c.id)
        const dNum = (fid: number) => chunkIdByFile.get(fid) ?? fid
        let target: (typeof bucketFiles)[number] | null = null
        if (hasId) {
          /* D 编号唯一口径 = chunk id（memo_recall 输出的即此）。这里 **chunk 优先**：
           * files 自增号会被失败的插入/删重插抽掉，与 chunks.id 错位；若仍按 fileId 优先，
           * 当 file id N 与 chunk id N 分属两篇时会静默改到另一篇（毁数据的静默错写）。 */
          const ch = chunksSnapshot.find((c) => c.id === args.id)
          if (ch) target = bucketFiles.find((f) => f.id === ch.file_id) ?? null
          if (!target) target = bucketFiles.find((f) => f.id === args.id) ?? null
          if (!target) return `❌ memo_update：桶 ${bucket} 里没有 D${args.id}（已按 chunk id 与 file id 两种口径解析；用 memo_stats 查看清单）。`
        } else {
          const hits = bucketFiles.filter(
            (f) => (chunkTitle.get(f.id) ?? '').includes(titleQuery) || f.path.includes(titleQuery),
          )
          if (hits.length === 0) {
            return `❌ memo_update：桶 ${bucket} 里没有标题/路径含「${titleQuery}」的日记（用 memo_stats 看清单）。`
          }
          if (hits.length > 1) {
            const list = hits.slice(0, 8).map((f) => `D${dNum(f.id)}《${chunkTitle.get(f.id) ?? f.path}》`).join('\n')
            return `❌ memo_update：「${titleQuery}」匹配 ${hits.length} 篇，请用 id 精确指定：\n${list}`
          }
          target = hits[0]!
        }

        /* ① 回注（与 memo_write 同构）+ 改写目标明示（票 03：Promise 传入，嵌入并行） */
        const reinjection = composeReinjection(
          workspace,
          content,
          [`【改写目标】D${dNum(target.id)}《${chunkTitle.get(target.id) ?? target.path}》——原路径重写，台账足迹保留`],
          bucket,
        )

        /* ②–⑤ 与 memo_write/memo_approve 同一份核心（writeDiaryCore），闸门口径只此一份 */
        const fromArg = Array.isArray(args.tags) ? (args.tags as unknown[]).map((t) => String(t).trim()).filter(Boolean) : []
        const tags = fromArg.length > 0 ? fromArg : parseTagLine(content)
        const result = await writeDiaryCore(workspace, {
          content,
          tags,
          title: '', // title 参数是查找串不是新标题；新标题取新正文 `#` 首行，无则保底目标原标题（票 02）
          fallbackTitle: chunkTitle.get(target.id) ?? '', // 票 02：无标题派生源时保留原标题；「未命名」残次品会被闸门拦下
          date,
          bucket,
          dedupCosine: config.write.dedupCosine,
          /* 票06：改写也走 hub 闸门（场景内给**别的**篇新挂枢纽 Tag 同样是推爆）；
           * 目标自身已有的 Tag 在核心里豁免（跨篇数不 +1，拦它只会阻止修复）。 */
          hubGate: {
            mode: tuningValues(config, viewer.sessionId).hubGateMode ?? config.write.hubGateMode,
            ...writeSessionShape(exec),
          },
          newTagReason,
          preamble: reinjection,
          /* §2 修法3：上报本会话写入足迹（回声冷却；改写刷新后的条目同样热）。 */
          sessionId: viewer.sessionId ?? undefined,
          toolName: 'memo_update',
          updateOf: { fileId: target.id, path: target.path },
        })
        return result.report
      },
    }),
  )

  /* ── memo_supersede（G3 语料有效性：事后标记「这条结论已被取代 / 已废止 / 解除」） ──
   *
   * 为什么需要它（而不只是 memo_write(supersedes)）：写的时候常常没想到某篇已经过期，
   * 是**事后**在诊断/巡检里才发现（本桶现成的例子：换了嵌入端点之后，讲旧端点劣化的
   * D208/D214 不再是当前事实）。这条通道也是**改回来**的唯一路径——误标、或继任篇自己
   * 又被推翻而旧篇重新成立，都要能解除。
   *
   * 边界：只动「有效性」这一维。不改正文（那是 memo_update）、不删条目（那是 memo_merge）、
   * 不碰使用台账。 */
  ctx.tools.register(
    defineTool({
      name: 'memo_supersede',
      description:
        'G3 语料有效性：把某篇旧日记的**结论**标成「已被取代」（给 replacement）、或「已废止」（void:true，无继任篇）、或解除标记（clear:true）。' +
        '被取代/废止的条目不再作为**当前事实**被动注入，但主动 memo_recall 仍会返回并标注。' +
        '适用：事后才发现某篇已经过期（换了端点/改了方案/结论被推翻）。' +
        '只动「有效性」这一维——改正文用 memo_update，删条目用 memo_merge，本工具不做那两件事。',
      parameters: {
        old: { type: 'number', required: true, description: '被取代/废止的目标 D 编号（memo_recall/memo_stats 输出里的 D 编号；也接受 fileId）。' },
        replacement: { type: 'number', description: '继任篇 D 编号。与 void 二选一。' },
        void: { type: 'boolean', description: 'true = 废止（本条结论不再成立且没有继任篇）。与 replacement 二选一。' },
        reason: { type: 'string', description: '为什么取代/废止（一到两句，写清**是什么变了**——三个月后靠它判断能不能解除）。' },
        clear: { type: 'boolean', description: 'true = 解除标记（误标；或继任篇又被推翻而本条重新成立）。' },
        folder: { type: 'string', description: '工作区桶名（缺省 = 当前工作区桶）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const viewer = viewerOf(exec)
        const { cwd } = viewer
        const baseWorkspace = deps.getWorkspace(cwd)
        const routed = routeWorkspaceByFolder(args.folder, baseWorkspace, config)
        if (!routed.ok) return routed.error
        const workspace = routed.target
        const bucket = workspace.paths.bucket

        const oldRaw = Number(args.old)
        if (!Number.isFinite(oldRaw)) return '❌ memo_supersede：必须给 old（被取代/废止的 D 编号）。'
        const clear = args.clear === true
        const wantVoid = args.void === true
        const replacementRaw = Number(args.replacement)
        const hasReplacement = Number.isFinite(replacementRaw)
        const reason = typeof args.reason === 'string' ? args.reason.trim() : ''
        if (!clear && !wantVoid && !hasReplacement) {
          return '❌ memo_supersede：给 replacement（继任篇 D 编号）／void:true（废止）／clear:true（解除标记）三者之一。'
        }
        if (wantVoid && hasReplacement) {
          return '❌ memo_supersede：replacement 与 void 互斥——「被取代」必须指继任篇，「废止」不该有继任篇。'
        }

        return workspace.withDb(async () => {
          const files = workspace.store.files()
          const owners = workspace.store.chunkOwners()
          /* 双口径（与 memo_update 同规则）：D 编号展示口径是 chunk id，但历史上也接受 fileId。 */
          /* chunk 优先（与 memo_update 同规则）：D 编号唯一口径 = chunk id。 */
          const resolve = (d: number): number | null => owners.get(d)?.fileId ?? files.find((f) => f.id === d)?.id ?? null
          const dOfFile = (fid: number): number | null => {
            for (const [cid, owner] of owners) if (owner.fileId === fid) return cid
            return null
          }

          const oldFileId = resolve(oldRaw)
          if (oldFileId === null) {
            return `❌ memo_supersede：桶 ${bucket} 里没有 D${oldRaw}（已按 fileId 与 chunk id 两种口径解析；用 memo_stats 看清单）。`
          }
          if (clear) {
            const n = workspace.store.clearSupersession(oldFileId)
            return n > 0
              ? `· ✅ 已解除 D${oldRaw} 的取代标记——它重新作为当前事实参与被动注入。`
              : `· D${oldRaw} 本来就没有取代标记，无需解除。`
          }
          const newFileId = wantVoid ? null : resolve(replacementRaw)
          if (!wantVoid && newFileId === null) {
            return `❌ memo_supersede：桶 ${bucket} 里没有继任篇 D${replacementRaw}（已按两种口径解析）。`
          }
          if (newFileId !== null && newFileId === oldFileId) {
            return `❌ memo_supersede：D${oldRaw} 不能取代它自己。`
          }
          workspace.store.markSuperseded({
            oldFileId,
            newFileId,
            reason: reason || null,
            markedBy: 'tool:memo_supersede',
          })
          const head =
            newFileId === null
              ? `· ✅ 已废止 D${oldRaw}：不再作为当前事实被动注入（主动 memo_recall 仍返回并标注）。`
              : `· ✅ 已标记 D${oldRaw} 被 D${dOfFile(newFileId) ?? replacementRaw} 取代：不再作为当前事实被动注入（主动 memo_recall 仍返回并标注）。`
          return [
            head,
            `· 理由：${reason || '(未给——建议补：三个月后靠它判断能不能解除)'}`,
            `· 解除：memo_supersede old=${oldRaw} clear:true`,
          ].join('\n')
        })
      },
    }),
  )

  /* ── memo_merge（票 03：多篇归一与归档退役——压缩式遗忘的执行通道） ── */
  ctx.tools.register(
    defineTool({
      name: 'memo_merge',
      description:
        '把多篇旧日记合并成一篇：给 sources（D-id 列表）与合并后新全文；保留篇（keep，缺省第一篇）' +
        '原路径 upsert 承载新全文（身份/路径/使用台账足迹保留），其余源篇归档退役——.md/.txt 移入 archive/ ' +
        '（人可读、保留原 Tag 行），库内行级清除（chunks/file_tags/files）；正文自动落「合并自 D…」溯源行。' +
        '去重豁免只对声明源生效；合并后召回只命中合并篇。600 token 注入预算下：语料变瘦、变响亮。',
      parameters: {
        sources: { type: 'array', items: { type: 'number' }, required: true, description: '源篇 D-id 列表（file 或 chunk 口径均可，≥2 篇）。' },
        keep: { type: 'number', description: '并入哪一篇（D-id，缺省 = sources[0]）——该篇身份保留。' },
        content: { type: 'string', required: true, description: '合并后新全文（整篇；末尾可含 Tag 行；自动追加溯源行）。' },
        tags: { type: 'array', items: { type: 'string' }, description: 'Tag 列表（建议；缺省从正文 Tag 行解析）。' },
        date: { type: 'string', description: '日期 YYYY-MM-DD（缺省今天）。' },
        folder: { type: 'string', description: '工作区桶名（缺省 = 当前工作区桶）。' },
        newTagReason: { type: 'string', description: '新 Tag 必须给理由（同 memo_write）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const baseWorkspace = deps.getWorkspace(cwd)
        const routed = routeWorkspaceByFolder(args.folder, baseWorkspace, config)
        if (!routed.ok) return routed.error
        const workspace = routed.target
        const content = String(args.content ?? '').trim()
        const bucket = workspace.paths.bucket // folder 语义已由 routeWorkspaceByFolder 真路由接管（哈希消歧时 folder≠桶名）
        const date = typeof args.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(args.date) ? args.date : new Date().toISOString().slice(0, 10)
        const newTagReason = typeof args.newTagReason === 'string' ? args.newTagReason.trim() : ''

        /* ⓪ 源解析：file-id 优先、chunk-id 兜底（与 memo_update 同口径）；去重为集合
         * SIGBUS 防护：前读（files/chunks）持闸。 */
        const rawIds = (Array.isArray(args.sources) ? args.sources : []).map(Number).filter(Number.isFinite)
        if (rawIds.length < 2) return '❌ memo_merge：sources 至少 2 篇（改写单篇用 memo_update）。'
        const { bucketFiles, bucketChunks } = await workspace.withDb(async () => ({
          bucketFiles: workspace.store.files(bucket),
          bucketChunks: workspace.store.chunks(bucket),
        }))
        /* chunk 优先（与 memo_update/memo_supersede 同规则）：D 编号唯一口径 = chunk id。 */
        const resolveFile = (id: number) => {
          const ch = bucketChunks.find((c) => Number(c.id) === id)
          if (ch) return bucketFiles.find((f) => f.id === Number(ch.file_id)) ?? null
          return bucketFiles.find((f) => f.id === id) ?? null
        }
        const srcMap = new Map<number, (typeof bucketFiles)[number]>()
        for (const id of rawIds) {
          const f = resolveFile(id)
          if (!f) return `❌ memo_merge：D${id} 不在桶 ${bucket}（已按 file/chunk 两种口径解析；用 memo_stats 查看清单）。`
          srcMap.set(f.id, f)
        }
        const srcs = [...srcMap.values()]
        if (srcs.length < 2) return '❌ memo_merge：解析后去重只剩 1 篇源，用 memo_update 即可。'
        /* 两种模式（票 03 契约）：缺省 = 新篇模式（全部源归档，合并篇走新文件路径——archive 留全部源文件）；
         * keep=D-id = 并入模式（保留篇 upsert 承载新全文，身份/台账足迹延续，其余源归档）。 */
        const keepId = Number(args.keep)
        const keepMode = Number.isFinite(keepId)
        if (keepMode && !srcMap.has(keepId)) return `❌ memo_merge：keep=D${keepId} 不在 sources 声明集里。`
        const keepRow = keepMode ? srcMap.get(keepId)! : null
        const retired = keepRow ? srcs.filter((f) => f.id !== keepRow.id) : srcs
        const titleOf = (f: (typeof bucketFiles)[number]) => {
          const ch = bucketChunks.find((c) => c.file_id === f.id)
          return (/^#\s+(.+)$/m.exec(String(ch?.content ?? '')) ?? [])[1] ?? basename(f.path)
        }
        const chunkIdByFileMerge = new Map<number, number>()
        for (const c of bucketChunks) {
          const fid = Number(c.file_id)
          if (!chunkIdByFileMerge.has(fid)) chunkIdByFileMerge.set(fid, Number(c.id))
        }
        const dNumMerge = (fid: number) => chunkIdByFileMerge.get(fid) ?? fid

        /* 溯源行：正文已有「合并自」则尊重原文，否则插在 Tag 行前（无 Tag 行则追加） */
        const prov = `> 合并自 ${srcs.map((f) => `D${dNumMerge(f.id)}`).join(', ')}（${date} 退役归档，原文见 archive/）`
        let full2 = content
        if (!content.includes('合并自')) {
          full2 = /^Tag:/m.test(content) ? content.replace(/^(Tag:.*)$/m, `${prov}\n$1`) : `${content}\n\n${prov}`
        }

        /* ① 回注（与 memo_write 同构）+ 合并源明示（票 03：Promise 传入，嵌入并行） */
        const reinjection = composeReinjection(
          workspace,
          full2,
          [
            keepRow
              ? `【合并源】${srcs.map((f) => `D${dNumMerge(f.id)}《${titleOf(f)}》`).join(' + ')} → 并入 D${dNumMerge(keepRow.id)}《${titleOf(keepRow)}》（保留篇身份/台账足迹）`
              : `【合并源】${srcs.map((f) => `D${dNumMerge(f.id)}《${titleOf(f)}》`).join(' + ')} → 新篇（全部源归档退役）`,
          ],
          bucket,
        )

        /* ②–⑤ 同一份核心；豁免集 = 全部声明源（未声明的第三篇近重复仍会被拒） */
        const fromArg = Array.isArray(args.tags) ? (args.tags as unknown[]).map((t) => String(t).trim()).filter(Boolean) : []
        const tags = fromArg.length > 0 ? fromArg : parseTagLine(full2)
        /* 票 02 标题闸门：keep 模式新全文无 `# ` 行时保底保留篇原库内标题（与 memo_update 同口径，
         * 只取 chunk `#` 首行、不拿文件名兜底）；新篇模式无保底——合并新全文应有自己的 `# ` 标题行，
         * 否则 missing-title 拒绝（指引文案由共用闸门给出）。 */
        const keepTitle = keepRow
          ? ((/^#\s+(.+)$/m.exec(String(bucketChunks.find((c) => c.file_id === keepRow.id)?.content ?? '')) ?? [])[1]?.trim() ?? '')
          : ''
        const result = await writeDiaryCore(workspace, {
          content: full2,
          tags,
          title: '',
          fallbackTitle: keepTitle,
          date,
          bucket,
          dedupCosine: config.write.dedupCosine,
          /* 票06：memo_merge 不传 hubGate = 豁免——合并把源篇退役归一，净文件数只减不增，
           * 是去枢纽的手术工具（与 perf-funnel 票08 存量手术衔接）；拦它等于拦治疗。 */
          newTagReason,
          preamble: reinjection,
          /* §2 修法3：上报本会话写入足迹（回声冷却；keep 篇承载合并新全文，同样热）。 */
          sessionId: viewerOf(exec).sessionId ?? undefined,
          toolName: 'memo_merge',
          updateOf: keepRow ? { fileId: keepRow.id, path: keepRow.path } : undefined,
          exemptFileIds: srcs.map((f) => f.id),
        })
        if (result.status === 'rejected') return result.report

        /* ⑥ 归档退役：先取原文（chunk 将被清），再磁盘归档（根内 move / 根外 copy），最后库内行级清除 + 台账清扫。
         * SIGBUS 防护：writeDiaryCore 的闸已随其返回释放，退役段（chunks 读 + 行级 DELETE + 台账写）
         * 自行持闸——中途被护栏打断会留下「磁盘已归档、库行未清」的半退役状态。 */
        const archived: string[] = []
        await workspace.withDb(async () => {
          const archiveDir = join(workspace.paths.root, 'archive')
          mkdirSync(archiveDir, { recursive: true })
          for (const f of retired) {
            const ch = workspace.store.chunks(bucket).find((c) => c.file_id === f.id)
            const origText = String(ch?.content ?? '')
            const dest = join(archiveDir, basename(f.path))
            if (f.path.startsWith(workspace.paths.root)) {
              try { renameSync(f.path, dest); archived.push(`${basename(f.path)}（移入）`) } catch { writeFileSync(dest, origText); archived.push(`${basename(f.path)}（复制兜底）`) }
            } else {
              writeFileSync(dest, origText || `(原文已不可得；源路径 ${f.path})`)
              archived.push(`${basename(f.path)}（源在工作区根外，原文复制归档、源文件未动）`)
            }
            workspace.store.run('DELETE FROM chunks WHERE file_id = ?', f.id)
            workspace.store.run('DELETE FROM file_tags WHERE file_id = ?', f.id)
            workspace.store.run('DELETE FROM files WHERE id = ?', f.id)
          }
          /* G3：归档退役会留下取代关系的悬挂行（源篇或继任篇已删）。本表读取时 JOIN files
           * 已能自动过滤悬挂行，这里顺手清掉——不然误标/解除时报的 D 编号会对不上。 */
          workspace.store.pruneSupersessions()
          if (retired.length > 0) {
            const ledger = readUsageLedger(workspace.store)
            for (const f of retired) ledger.delete(f.id)
            workspace.store.kvSet(KV_USAGE, JSON.stringify(Object.fromEntries([...ledger.entries()].map(([k, v]) => [String(k), v]))))
          }
        })
        workspace.logger.info(
          `memo_merge bucket=${bucket} ${keepRow ? `keep=D${dNumMerge(keepRow.id)}` : 'keep=new-file'} retired=${retired.map((f) => `D${dNumMerge(f.id)}`).join(',')} archive=${archived.length} 篇`,
        )
        return `${result.report}\n\n【归档】${archived.join('；')}\n（源篇已退役：召回不再命中，原文 archive/ 可溯。）`
      },
    }),
  )

  /* ── memo_drafts / memo_approve / memo_discard（§8.3 草稿消费通道，2026-09-12 用户拍板） ── */

  const selectDraftTargets = (
    args: Record<string, unknown>,
    exec: unknown,
  ): { targets: DraftRecord[]; error: string | null; scope: string; currentBucket: string } => {
    const { cwd } = viewerOf(exec)
    const current = deps.getWorkspace(cwd)
    const currentBucket = current.paths.bucket
    /* 票13：缺省作用域=本桶（对齐 memo_drafts 的缺省直觉）；跨桶必须显式 bucket。
     * 事故样本（2026-09-16）：memo_discard {all:true} 未带 bucket，旧语义「缺省全部桶」一次扫了
     * 66 篇——其中 48 篇是未复核的其他工作区草稿。破坏性操作的缺省必须是窄作用域；
     * 读取（memo_drafts）可以宽缺省，写入/丢弃不行——作用域不对称原则。 */
    const explicitBucket = typeof args.bucket === 'string' && args.bucket.trim() ? args.bucket.trim() : null
    const scope = explicitBucket ?? currentBucket
    const full = listPending(current.paths.root, true)
    const listing = full.filter((r) => r.bucket === scope)
    if (explicitBucket && listing.length === 0) {
      const buckets = [...new Set(full.map((r) => r.bucket))]
      return {
        targets: [],
        error: `桶「${explicitBucket}」没有待处理草稿${buckets.length > 0 ? `（有待处理草稿的桶：${buckets.join('、')}）` : '（全队列均空）'}`,
        scope,
        currentBucket,
      }
    }
    if (args.all === true) return { targets: listing, error: null, scope, currentBucket }
    const ids = Array.isArray(args.ids) ? (args.ids as unknown[]).map(String) : []
    if (ids.length === 0) return { targets: [], error: '给 ids（memo_drafts 列出的文件名子串）或 all: true。', scope, currentBucket }
    const { ok, errors } = matchDrafts(listing, ids)
    if (errors.length === 0) return { targets: ok, error: null, scope, currentBucket }
    /* #14 接口缺口修补：ids 在本桶未命中时不再让用户两步走（先 memo_drafts 看桶、再传 bucket）——
     * 镜像 memo_drafts 的 ids 跨桶扫描 + 歧义保护：全部 ids 都在**同一个**其它桶里**无歧义**
     * 命中 → 自动解析到该桶（scope 随之切换，approve/discard 输出自带 ⚠️ 跨桶操作行）；
     * 命中跨多个桶或任何歧义 → 报错列出候选桶，要求显式 bucket。
     * 作用域不对称原则（2026-09-16 事故后立）不破：all=true 仍窄缺省本桶，显式 bucket 仍硬指定。 */
    if (!explicitBucket && ok.length === 0) {
      const others = full.filter((r) => r.bucket !== scope)
      const cross = matchDrafts(others, ids)
      const crossBuckets = [...new Set(cross.ok.map((r) => r.bucket))]
      if (cross.ok.length > 0 && cross.errors.length === 0 && crossBuckets.length === 1) {
        return { targets: cross.ok, error: null, scope: crossBuckets[0]!, currentBucket }
      }
      if (crossBuckets.length > 1) {
        errors.push(`提示：ids 命中跨多个桶（${crossBuckets.join('、')}）——请显式传 bucket 收窄`)
      } else if (cross.ok.length > 0) {
        errors.push('提示：跨桶命中有歧义或未全命中——请显式传 bucket 后重试')
      }
    }
    if (ok.length === 0 && errors.length > 0) {
      errors.push(
        `提示：草稿匹配只查${explicitBucket ? `指定桶（${scope}）` : `本桶（${currentBucket}）`}；跨桶 ids 无歧义时自动解析，其余须显式传 bucket`,
      )
    }
    return { targets: ok, error: errors.join('；'), scope, currentBucket }
  }

  ctx.tools.register(
    defineTool({
      name: 'memo_drafts',
      description:
        '草稿队列：列出待确认草稿（守护循环落的回合摘要，pending/*.md）。缺省只看本工作区，all=true 扫全部工作区。' +
        '每篇带守护预审三态标记（可一键批/需人工/建议丢弃——只读预审，绝不代批；空用户+空助手的垃圾样本稳定标「建议丢弃」）。' +
        '批准入库用 memo_approve（一键、走 Tag 闸门）；丢弃用 memo_discard。',
      parameters: {
        all: { type: 'boolean', description: '扫全部工作区的 pending/（缺省只看本工作区）。' },
        limit: { type: 'number', description: '最多列出条数（缺省 30）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => true,
      execute(args: Record<string, unknown>, exec: unknown) {
        const { cwd } = viewerOf(exec)
        const workspace = deps.getWorkspace(cwd)
        const all = args.all === true
        const limit = typeof args.limit === 'number' && args.limit > 0 ? args.limit : 30
        const list = listPending(workspace.paths.root, all)
        /* 票06：预审三态分布（读伴随 .status.json；守护轮自动刷新）。 */
        const dist = { ok: 0, manual: 0, discard: 0, unchecked: 0 }
        const statusOf = new Map(list.map((r) => [r.path, readDraftStatus(r.path)]))
        for (const st of statusOf.values()) {
          if (st) dist[st.state] += 1
          else dist.unchecked += 1
        }
        const lines = [
          `【记忆河流·memo_drafts】待确认草稿 ${list.length} 篇（${all ? '全部工作区' : `桶=${workspace.paths.bucket}`}）`,
          `· 预审分布：可一键批 ${dist.ok} / 需人工 ${dist.manual} / 建议丢弃 ${dist.discard}` +
            (dist.unchecked > 0 ? ` / 未审 ${dist.unchecked}` : '') +
            '（守护循环只读预审，绝不代批）',
        ]
        if (list.length === 0) lines.push('· 队列为空（守护循环每 intervalMs 落一批新草稿）')
        for (const r of list.slice(0, limit)) {
          const head = (r.userText || r.assistantText || '(空)').replace(/\s+/g, ' ').slice(0, 60)
          const st = statusOf.get(r.path) ?? null
          lines.push(`· ${basename(r.path)}  桶=${r.bucket}  回合${r.turn}  [${st ? PRECHECK_LABELS[st.state] : '未审'}]`)
          if (st) lines.push(`    预审：${PRECHECK_LABELS[st.state]}——${st.reason}`)
          lines.push(`    用户/助手：${head}`)
          /* 票02：建议 Tag 走内容判定（结果在伴随状态文件里）；召回命中单列且明确标注「非建议 Tag」。 */
          const knn = st?.tagKnn ?? null
          lines.push(`    建议 Tag（内容判定）：${knn?.tags.join(', ') || r.suggestedTags.join(', ') || '（待守护预审）'}`)
          if (knn) lines.push(`      ${knn.reason}`)
          if (r.recalledTags.length > 0) lines.push(`    被动召回命中（非建议 Tag）：${r.recalledTags.join(', ')}`)
        }
        if (list.length > limit) lines.push(`· …还有 ${list.length - limit} 篇（提高 limit 查看）`)
        lines.push('· 批准：memo_approve { ids: ["文件名子串"] } 或 { all: true }；丢弃：memo_discard（同参数）。')
        return Promise.resolve(lines.join('\n'))
      },
    }),
  )

  ctx.tools.register(
    defineTool({
      name: 'memo_approve',
      description:
        '一键批准草稿入库：每篇草稿走 memo_write 同一套 Tag 校验闸门（writeDiaryCore），Tag 只复用既有词汇' +
        '（建议 Tag ∩ 词汇表，3–5 个）——可复用 Tag 不足 3 个的草稿自动跳过（待人工 memo_write 撰写）。' +
        '批准后草稿移入 approved/（可追溯）。批量按有界并行执行（缺省 5 并发，MEMO_APPROVE_CONCURRENCY 可调，' +
        '=1 即串行）：N 篇耗时 ≈ ⌈N/并发⌉ × 单篇；单篇失败/跳过不影响其余，结果逐篇回报。',
      parameters: {
        ids: { type: 'array', items: { type: 'string' }, description: '草稿文件名子串列表（memo_drafts 列出的文件名；跨桶 ids 无歧义命中单一桶时自动解析并明示）。' },
        all: { type: 'boolean', description: '批准本桶全部草稿（缺省只作用本工作区桶；跨桶须显式 bucket）。' },
        bucket: { type: 'string', description: '显式目标桶名：跨桶操作必须给出（缺省=本工作区桶，不再缺省全部桶——2026-09-16 事故后收紧）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { targets, error, scope, currentBucket } = selectDraftTargets(args, exec)
        if (error) return `❌ memo_approve：${error}`
        if (targets.length === 0) return '【记忆河流·memo_approve】队列为空，无可批准草稿。'
        const startedAt = Date.now()
        const lines = [
          `【记忆河流·memo_approve】待处理 ${targets.length} 篇` +
            (scope !== currentBucket ? `（⚠️ 跨桶操作：桶=${scope}，当前工作区桶=${currentBucket}）` : ''),
        ]
        /* 票06：批准会话的形态/档位解析一次（批准者是谁就按谁的场景算——机械批准污染
         * （D10 样本一）正是 autonomous/delegation 会话在无人把关时批量入库的场景内行为）。 */
        const viewer = viewerOf(exec)
        const hubGate = {
          mode: tuningValues(config, viewer.sessionId).hubGateMode ?? config.write.hubGateMode,
          ...writeSessionShape(exec),
        }

        /* 票 04：逐篇串行 → 有界并行（worker-pool，模式同 embed.ts 的 TAG_VECTORIZE_CONCURRENCY）。
         * 每篇仍走与串行版**同一份**闸门链：workspaceFor → curateTags（∩ 词汇表）→ TAG_MIN 跳过 →
         * writeDiaryCore（Tag 闸门/去重/写入）→ resolveDraft——代码零复制，闸门语义不变。
         * 单篇被拒不外溢（部分成功语义）；意外异常也只折算成该篇的失败行，绝不半途崩溃整批。
         * outcomes 按原下标落位：完成顺序乱，汇报顺序不乱（与逐篇串行的输出序一致）。
         * 并发安全性：同桶共享同一 WorkspaceRuntime（acquireWorkspace 按 cwd 缓存）——
         * better-sqlite3 全同步调用天然串行、ensureLoaded 单飞、engine.runExclusive 串行化
         * 资产重建；approve 路 newTags 恒空（curateTags 只复用既有词），无新 Tag 向量竞态。 */
        const approveOne = async (record: DraftRecord): Promise<string> => {
          const workspace = workspaceFor(record, config)
          if (!workspace) {
            return `· ⏭ ${basename(record.path)}：工作区缺 workspace.json（cwd 未知），跳过`
          }
          /* 票02：curateTags 改为**内容 kNN**（async：草稿正文嵌入 → 与词汇表向量比对 →
           * 剔枢纽），命中 <TAG_MIN 即跳过；缓存取自草稿旁 `.status.json`（与守护预审同一份）。
           * SIGBUS 防护：curateTags 的 store 读发生在 writeDiaryCore 的闸外，这里自行持闸
           * （闸内含嵌入 await——批准是人工触发的低频操作，接受串行代价）。 */
          const tags = await workspace.withDb(() => curateTags(record, workspace))
          if (tags.length < TAG_MIN) {
            return `· ⏭ ${basename(record.path)}：内容 Tag 命中 ${tags.length} 个（${tags.join(', ') || '无'}）< ${TAG_MIN}，待人工 memo_write 撰写后 memo_discard 本草稿`
          }
          const { title, content } = composeDiary(record)
          const date = /^\d{4}-\d{2}-\d{2}/.test(record.at) ? record.at.slice(0, 10) : new Date().toISOString().slice(0, 10)
          const result = await writeDiaryCore(workspace, {
            content,
            tags,
            title,
            date,
            bucket: record.bucket,
            dedupCosine: config.write.dedupCosine,
            hubGate,
            newTagReason: '',
            preamble: `【草稿批准】${basename(record.path)}（桶=${record.bucket}，回合${record.turn}；Tag 只复用既有词汇）`,
            /* §2 修法3：上报本会话写入足迹（回声冷却）。 */
            sessionId: viewerOf(exec).sessionId ?? undefined,
            toolName: 'memo_approve',
          })
          if (result.status === 'written') {
            if (resolveDraft(record, 'approved')) {
              workspace.logger.info(
                `draft-approved file=${basename(record.path)} chunk=D${result.chunkId} tags=${tags.join(',')}`,
              )
              return `· ✅ ${basename(record.path)} → D${result.chunkId}「${result.title}」（Tag：${tags.join(', ')}）→ approved/`
            }
            return `· ✅ ${basename(record.path)} → D${result.chunkId}「${result.title}」（⚠️ 已入库但移入 approved/ 失败，请手动清理 pending）`
          }
          const reason = result.report.split('\n').find((l) => l.includes('被拒绝')) ?? '写入被拒'
          return `· ❌ ${basename(record.path)}：${reason}`
        }

        const outcomes: Array<string | undefined> = new Array(targets.length)
        let approved = 0
        let skipped = 0
        let done = 0
        let cursor = 0
        const workers = Array.from({ length: Math.min(APPROVE_CONCURRENCY, targets.length) }, async () => {
          while (cursor < targets.length) {
            const index = cursor++
            const record = targets[index]!
            try {
              outcomes[index] = await approveOne(record)
              if (outcomes[index]!.startsWith('· ✅')) approved += 1
              else skipped += 1
            } catch (e) {
              /* 意外异常兜底：只折算该篇失败（留 pending/ 可重试），整批继续——部分成功语义 */
              outcomes[index] = `· ❌ ${basename(record.path)}：处理异常 ${String((e as Error)?.message ?? e)}（留在 pending/，可重试）`
              skipped += 1
            }
            done += 1
            deps.log('info', `memo_approve progress=${done}/${targets.length} file=${basename(record.path)}`)
          }
        })
        await Promise.all(workers)

        lines.push(...(outcomes.filter((l) => l !== undefined) as string[]))
        lines.push(`· 小计：批准 ${approved} / 跳过 ${skipped}（跳过项留在 pending/）`)
        lines.push(
          `· 耗时 ${((Date.now() - startedAt) / 1000).toFixed(1)}s（并行度 ${Math.min(APPROVE_CONCURRENCY, targets.length)}，` +
            `${APPROVE_CONCURRENCY > 1 ? '有界并行' : '串行模式（MEMO_APPROVE_CONCURRENCY=1）'}）`,
        )
        return lines.join('\n')
      },
    }),
  )

  ctx.tools.register(
    defineTool({
      name: 'memo_discard',
      description:
        '丢弃待确认草稿：移入 rejected/（不删文件、不入库，可追溯）。用于不值得入库的回合摘要，或人工 memo_write 撰写后清理原草稿。',
      parameters: {
        ids: { type: 'array', items: { type: 'string' }, description: '草稿文件名子串列表（跨桶 ids 无歧义命中单一桶时自动解析并明示）。' },
        all: { type: 'boolean', description: '丢弃本桶全部草稿（缺省只作用本工作区桶；跨桶须显式 bucket）。' },
        bucket: { type: 'string', description: '显式目标桶名：跨桶操作必须给出（缺省=本工作区桶，不再缺省全部桶——2026-09-16 事故后收紧）。' },
      },
      output: TEXT_OUTPUT,
      isConcurrencySafe: () => false,
      async execute(args: Record<string, unknown>, exec: unknown) {
        const { targets, error, scope, currentBucket } = selectDraftTargets(args, exec)
        if (error) return `❌ memo_discard：${error}`
        if (targets.length === 0) return '【记忆河流·memo_discard】队列为空，无可丢弃草稿。'
        const lines = [
          `【记忆河流·memo_discard】待处理 ${targets.length} 篇` +
            (scope !== currentBucket ? `（⚠️ 跨桶操作：桶=${scope}，当前工作区桶=${currentBucket}）` : ''),
        ]
        let done = 0
        for (const record of targets) {
          if (resolveDraft(record, 'rejected')) {
            done += 1
            lines.push(`· 🗑 ${basename(record.path)} → rejected/`)
          } else {
            lines.push(`· ⚠️ ${basename(record.path)}：移动失败（检查文件权限）`)
          }
        }
        lines.push(`· 小计：丢弃 ${done}/${targets.length}`)
        return lines.join('\n')
      },
    }),
  )

  if (existsSync(config.native.vcpRoot)) {
    deps.log('info', `tools-installed vcpRoot=${config.native.vcpRoot}`)
  }
}
