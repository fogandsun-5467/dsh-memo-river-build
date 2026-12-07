/**
 * src/native.ts — 复用 `/home/h/app/VCPToolBox/rust-vexus-lite` 原生内核。
 *
 * 生产链（与 `VCPToolBox/sandbox/classroom-flow/native.cjs` 逐调用对齐）：
 *   ① `rebuildMemoArtifact(dbPath, {modelSig, effectiveConfig})` → Rust 侧 CSR / 图资产
 *   ② `runMemoPipeline(dbPath, artifactSig, inputJson, qVec, ghostVec)`
 *        → EPA + 残差金字塔 + 门控 + Spike + 向量融合，一次 N-API 提交
 *   ③ `rerankMemoDtsc(...)` 或 `rerankRivermemoTopologyV3(...)` → 读出
 *
 * 一切向量/图/读出计算都在 Rust；本模块只做索引装载与载荷组装。
 */
import { createRequire } from 'node:module'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { KnowledgeStore } from './store.js'

/* ────────────── 原生绑定形状（照 rust-vexus-lite/index.d.ts） ────────────── */

export interface NativeMemoArtifactBuildResult {
  success: boolean
  artifactSig: string
  sourceArtifactSig: string
  graphGeneration: string
  databaseGeneration: string
  provenanceGeneration: string
  generation: number
  nodeCount: number
  edgeCount: number
  persisted: boolean
  resident: boolean
  elapsedMs: number
}

export interface MemoPipelineResult {
  metadataJson: string
  enhancedVector: Float32Array
}

export interface NativeVexusIndex {
  recoverFromSqlite(dbPath: string, tableType: string, filterDiaryName: string | null): Promise<unknown>
  addBatch(ids: number[], vectors: Float32Array): void
  rebuildMemoArtifact(dbPath: string, inputJson: string): Promise<NativeMemoArtifactBuildResult>
  runMemoPipeline(
    dbPath: string,
    artifactSig: string,
    inputJson: string,
    queryVector: Float32Array,
    ghostVectors: Float32Array,
  ): Promise<MemoPipelineResult>
  rerankMemoDtsc(dbPath: string, artifactSig: string, inputJson: string): Promise<string>
  rerankRivermemoTopologyV3(dbPath: string, artifactSig: string, inputJson: string): Promise<string>
  /** EPA 基底：Rust 侧只读计算（暂存内存）→ publishEpaBasisCache 短写落库。 */
  computeEpaBasis(dbPath: string, clusterCount: number, maxBasisDim: number): Promise<unknown>
  publishEpaBasisCache(dbPath: string): unknown
  /** V7/V9.1 矩阵内生残差预计算。 */
  computeIntrinsicResiduals(
    dbPath: string,
    maxSvdRank?: number | null,
    minNeighbors?: number | null,
    modelSig?: string | null,
    effectiveConfigJson?: string | null,
  ): Promise<unknown>
  /** V8.2 Tag 成对语义距离预计算（增量）。 */
  computePairwiseSimilarities(
    dbPath: string,
    modelSig: string,
    minSimilarity?: number | null,
    fullRebuild?: boolean | null,
  ): Promise<unknown>
  memoRuntimeStats?(): unknown
  clearMemoRuntime?(): void
  stats?(): unknown
}

export interface NativeKnowledgeRuntime {
  registerDiaryIndex(diaryName: string, diaryIndex: NativeVexusIndex): void
  unregisterDiaryIndex?(diaryName: string): void
  listDiaryIndices?(): unknown
  stats?(): unknown
  shutdown?(): void
}

export interface NativeVexusModule {
  VexusIndex: new (dim: number, capacity: number) => NativeVexusIndex
  NativeKnowledgeRuntime?: new (tagIndex: NativeVexusIndex) => NativeKnowledgeRuntime
  VexusWatcher?: unknown
  /**
   * VCP 2.0 P3 几何资产单点（reimpl 内核顶层导出；上游是 `runtime.computeMemoGeometry`，
   * 形状见 kernel/docs/reverse-geometry-9aa1f67.md）。一次任务同时产出：
   *   · `kv_store['epa_basis_cache']`（EPA 轴分析读它）
   *   · `tag_intrinsic_residuals(_status)`（fact matrix 的 residual 档）
   *   · `tagmemo_artifacts.asset_type='unified_geometry'` + 缓存命中行
   * 缺省配置（`{}`）即上游 KBM 缺省：local{maxNeighbors48,minNeighbors3,maxBasis4,minGain0.015}、
   * global{starNeighbors48,candidatePool512,kMax32,kSem8,priorMode:support}。
   */
  runMemoGeometry?(
    dbPath: string,
    modelSig: string,
    configJson: string,
    dimensions: number,
  ): Promise<NativeGeometryResult>
}

/** runMemoGeometry 的返回（napi camelCase；字段名对齐 kernel/src/memo_geometry.rs GeometryResult）。 */
export interface NativeGeometryResult {
  success: boolean
  artifactSig: string
  configHash: string
  algorithmVersion: string
  tagCount: number
  computedCount: number
  skippedCount: number
  vectorFallbackCount: number
  kEff: number
  coverage: number[]
  elapsedMs: number
  phaseSummary: string
}

const requireFromHere = createRequire(import.meta.url)

/** 加载原生内核——票11 切换面单点（kernel='vcp'：上游 rust-vexus-lite；'reimpl'：本仓 kernel/ 复刻）。 */
export function loadVexus(vcpRoot: string, kernel: string = 'vcp'): NativeVexusModule {
  let entry: string
  if (kernel === 'reimpl') {
    /* kernel/ 在插件根（src|lib 的上一级）；index.js 自带平台候选与装载报错。
     * 与上游同形：CJS require，契约校验同一道（VexusIndex 可构造）。 */
    entry = fileURLToPath(new URL('../kernel/index.js', import.meta.url))
  } else if (kernel === 'vcp') {
    entry = join(vcpRoot, 'rust-vexus-lite')
  } else {
    throw new Error(`native.kernel 未知取值 "${kernel}"（合法：vcp | reimpl）——拒绝静默回退`)
  }
  const mod = requireFromHere(entry) as NativeVexusModule
  if (typeof mod?.VexusIndex !== 'function') throw new Error(`vexus-lite 未导出 VexusIndex: ${entry}`)
  return mod
}

/** 读 rag_params.json 的 KnowledgeBaseManager（rebuildMemoArtifact 的 effectiveConfig）。 */
export function loadKnowledgeBaseManager(vcpRoot: string): Record<string, unknown> {
  const p = join(vcpRoot, 'rag_params.json')
  if (!existsSync(p)) return {}
  try {
    const parsed = JSON.parse(readFileSync(p, 'utf8')) as { KnowledgeBaseManager?: Record<string, unknown> }
    return parsed.KnowledgeBaseManager ?? {}
  } catch {
    return {}
  }
}

/* ────────────── pipelineConfig（逐字照 native.cjs 的组装） ────────────── */

type Bag = Record<string, unknown>
const bag = (v: unknown): Bag => (v && typeof v === 'object' ? (v as Bag) : {})
const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback)

export function pipelineConfig(kbm: Record<string, unknown>): Record<string, unknown> {
  const rm = bag(kbm.riverMemo)
  const local = bag(rm.localField)
  const transfer = bag(rm.transferField)
  const support = bag(rm.effectiveSupport)
  const lang = bag(kbm.languageCompensator)
  const source = bag(rm.sourceObservation)
  const activation = kbm.activationMultiplier
  const dynBoost = kbm.dynamicBoostRange
  const coreRange = kbm.coreBoostRange
  return {
    baseTagBoost: num(source.baseTagBoost, 0.6),
    coreBoostFactor: num(source.coreBoostFactor, 1.33),
    localAlpha: num(local.alpha, 0.15),
    transferAlpha: num(transfer.alpha, 0.55),
    fieldMaxIterations: Math.max(num(local.maxIterations, 80), num(transfer.maxIterations, 80)),
    localTolerance: num(local.tolerance, 1e-9),
    transferTolerance: num(transfer.tolerance, 1e-9),
    localMassRatio: num(support.localMassRatio, 0.8),
    transferMassRatio: num(support.transferMassRatio, 0.9),
    maxLevels: 3,
    pyramidTopK: 10,
    minEnergyRatio: 0.1,
    layerDecay: 0.7,
    activationMultiplier: Array.isArray(activation) ? activation : [0.5, 1.5],
    dynamicBoostRange: Array.isArray(dynBoost) ? dynBoost : [0.3, 2.0],
    coreBoostRange: Array.isArray(coreRange) ? coreRange : [1.2, 1.4],
    langConfidenceEnabled: true,
    langPenaltyUnknown: num(lang.penaltyUnknown, 0.05),
    langPenaltyCrossDomain: num(lang.penaltyCrossDomain, 0.1),
    deduplicationThreshold: num(kbm.deduplicationThreshold, 0.88),
    // ── VCP 2.0 四闸缺省翻转（P3 收官批，对齐 conservative-topology-v2.5）─────
    // P3 前的缺省（pairwise/legacy/0/false）是「四闸全暗 = 生产零变化」的 P3.1 决策；
    // P3 内核已对齐上游 9aa1f67，生产转发缺省同步翻转（与内核 install 同批部署）：
    //   · factMatrixMode: 上游唯一路径 vectors（pairwise 表已被 migrate_geometry_assets
    //     DROP，'pairwise' 兼容档仅在显式要求时使用——吃空表会退化为 low_fallback）。
    //   · similarityMode: 上游硬编码 cosine（上游 memo_pipeline.rs:699 口径）；
    //     'legacy' 保留为显式档。
    //   · maxProjectionNodes: 上游 KBM 缺省 256（effectiveSupport.maxProjectionNodes
    //     ?? 256）；0 仍表示全支撑投影（显式档）。
    //   · dynamicWormholes: 上游缺省 true；显式 false 才关。
    factMatrixMode: kbm.factMatrixMode ?? 'vectors',
    similarityMode: rm.similarityMode ?? 'cosine',
    maxProjectionNodes: Math.max(0, Math.floor(num(support.maxProjectionNodes, 256))),
    spikeRouting: {
      dynamicWormholes: bag(kbm.spikeRouting).dynamicWormholes !== false,
    },
  }
}

/* ────────────── 引擎 ────────────── */

export interface MemoEngineOptions {
  vcpRoot: string
  /** 票11：'vcp'（缺省，上游）| 'reimpl'（kernel/ 复刻）。透传 loadVexus。 */
  kernel?: string
  dimension: number
  modelSig: string
  diaryName: string
  store: KnowledgeStore
  /**
   * 工作区级串行闸（SIGBUS 防护，2026-09-28）：native AsyncTask 与 node:sqlite 访问
   * 必须互斥（进程内两份 sqlite 的 fcntl 锁盲区，见 store.ts 注释）。缺省恒等——
   * 独立脚本造的引擎无闸，行为与修复前一致。
   */
  gate?: <T>(fn: () => Promise<T>) => Promise<T>
}

export interface ArtifactState {
  artifactSig: string
  builtAt: number
  elapsedMs: number
  nodeCount: number
  edgeCount: number
  persisted: boolean
  resident: boolean
  sourceElapsedMs?: number
  /**
   * 除图资产外，生产链还依赖**派生资产**，`rebuildMemoArtifact` 本身不产出它们：
   *   · 旧（vcp 轨）三分：EPA 基底 / 内生残差 / Tag 成对距离——上游三件独立导出；
   *   · 新（reimpl 轨，VCP 2.0 P3）：一次 `runMemoGeometry` 的 AGS 统一几何同时产出
   *     EPA 基底缓存与内生残差，`pairwise` 表已退役（factMatrixMode 缺省 vectors）。
   * 实测（DESIGN 验收 #8）：缺派生资产时读出仍能跑，但近似并列处会翻转名次。
   */
  assets: {
    epaBasis: { ok: boolean; basisCount: number; error: string | null }
    residuals: { ok: boolean; computed: number; skipped: number; error: string | null }
    pairwise: { ok: boolean; stored: number; error: string | null }
    /** 仅 reimpl 轨（内核导出 runMemoGeometry）才有的几何诊断；vcp 轨为 undefined。 */
    geometry?: {
      ok: boolean
      artifactSig: string
      algorithm: string
      tagCount: number
      computed: number
      skipped: number
      /** 有有效向量的 tag 数（向量兜底档可用量，不是失败数）。 */
      vectorTags: number
      kEff: number
      elapsedMs: number
      phaseSummary: string
      error: string | null
    }
  }
}

/**
 * 原生引擎：持有 tag 索引 / 日记索引 / NativeKnowledgeRuntime，并管理 artifact 代。
 * 索引与 artifact 全部是**派生**资产（DESIGN.md §9），可随时从 SQLite 重建。
 */
export class MemoEngine {
  private mod: NativeVexusModule | null = null
  private tagIndex: NativeVexusIndex | null = null
  private diaryIndex: NativeVexusIndex | null = null
  private runtime: NativeKnowledgeRuntime | null = null
  private artifact: ArtifactState | null = null
  private readonly kbm: Record<string, unknown>
  private loadedChunkIds: number[] = []
  /**
   * 原生命令串行化队列（**并发正确性的关键**）。
   *
   * Rust 侧的 memo runtime 只认**一个**活动代际：`rebuildMemoArtifact` 会顶掉上一代，
   * 之后任何拿着旧 `artifactSig` 的 `runMemoPipeline` / `rerank*` 都会被拒：
   * `memo runtime artifact <sig> is not the active generation`。
   * 两个会话同时召回时，A 的 `ensureArtifact` 与 B 的流水线交错，B 的 sig 就作废了——
   * 实测症状是「串行两会话都注入、并发只注入一个」，且失败方的 fallbackReason 正是上面那句。
   *
   * 故：一个工作区一个引擎，引擎内**所有**碰原生的动作（建资产 / 跑流水线 / 读出）
   * 都排进同一条 promise 链，串行执行。队列是 per-engine 的，跨工作区不受影响，
   * 也不引入任何进程级全局状态（DESIGN §5.2 纪律）。
   */
  private queue: Promise<unknown> = Promise.resolve()
  /** 单飞：同一次资产构建被并发请求时只跑一遍（不是每个调用者各建一次）。 */
  private building: Promise<ArtifactState> | null = null
  /**
   * 派生资产「脏」标记（写入后置位）。
   *
   * 为什么要它：写入成功后会 fire-and-forget 起一个后台任务重建索引+资产，但那个任务
   * 被 `if (await workspace.ensureLoaded())` 包着——空库冷启动时该判断为 false，整段
   * **静默跳过**（实测：日志里连 `memo_write artifact-rebuilt` 都没有）。于是同进程内
   * 后续召回全跑在空图上，表现为 `Ω=0.010 collapsed`、`score === knn`（锚与拓扑加成皆 0），
   * 直到进程重启才恢复。作者在 native.ts:372 记过同一个 0.010 签名（当时修的是顺序，
   * 没堵「整段被跳过」这个口子）。
   *
   * 所以：写入即置脏，**读路径**在临界区内自愈（刷日记索引 + 强制重建），不再依赖那个
   * 后台任务恰好在召回之前且恰好成功。
   */
  private artifactDirty = false
  /** 在飞 native AsyncTask 计数（SIGBUS 防护：>0 时 store 访问被护栏拒绝）。 */
  nativeBusy = 0
  /** 工作区串行闸（缺省恒等——独立脚本造的引擎保持修复前行为）。 */
  private readonly gate: <T>(fn: () => Promise<T>) => Promise<T>

  constructor(private readonly options: MemoEngineOptions) {
    this.kbm = loadKnowledgeBaseManager(options.vcpRoot)
    this.gate = options.gate ?? ((fn) => fn())
  }

  /** native AsyncTask 在飞期间执行 fn——计数器进出严格包裹提交/落定。 */
  private async withNative<T>(fn: () => Promise<T>): Promise<T> {
    this.nativeBusy++
    try {
      return await fn()
    } finally {
      this.nativeBusy--
    }
  }

  /** 把一个临界区排进引擎串行队列。**不可重入**（临界区内部请调用 `*Locked` 变体）。 */
  runExclusive<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.then(fn, fn)
    // 队列本身永不带拒绝态，否则一次失败会毒化后续所有调用
    this.queue = next.then(
      () => undefined,
      () => undefined,
    )
    return next
  }

  get isLoaded(): boolean {
    return this.tagIndex !== null && this.diaryIndex !== null
  }

  get artifactState(): ArtifactState | null {
    return this.artifact
  }

  get runtimeAvailable(): boolean {
    return this.runtime !== null
  }

  /** 载入原生模块 + 重建两个索引（tag 走 recoverFromSqlite，日记走 addBatch）。自闸。 */
  async load(): Promise<void> {
    return this.gate(() => this.loadLocked())
  }

  /** load 的无闸变体——供已在 engine 临界区（runExclusive 体）内的调用方使用。
   *  死锁纪律：持 Q2（engine 队列）时拿 Q1（工作区闸）会与「持 Q1 等 Q2」互喂死锁。 */
  async loadLocked(): Promise<void> {
    const mod = loadVexus(this.options.vcpRoot, this.options.kernel)
    const dim = this.options.dimension
    const store = this.options.store

    const tagIndex = new mod.VexusIndex(dim, 512)
    await this.withNative(() => tagIndex.recoverFromSqlite(store.dbPath, 'tags', null))

    const diaryIndex = new mod.VexusIndex(dim, 128)
    const chunks = store.chunks(this.options.diaryName).filter((c) => c.vector !== null)
    const ids = chunks.map((c) => c.id)
    const flat = new Float32Array(ids.length * dim)
    chunks.forEach((c, i) => flat.set(c.vector!.subarray(0, dim), i * dim))
    if (ids.length > 0) diaryIndex.addBatch(ids, flat)

    this.mod = mod
    this.tagIndex = tagIndex
    this.diaryIndex = diaryIndex
    this.loadedChunkIds = ids

    if (typeof mod.NativeKnowledgeRuntime === 'function') {
      const runtime = new mod.NativeKnowledgeRuntime(tagIndex)
      runtime.registerDiaryIndex(this.options.diaryName, diaryIndex)
      this.runtime = runtime
    } else {
      this.runtime = null
    }
    this.artifact = null
  }

  /**
   * 重新载入原生日记索引 —— **写入之后必须调用**。
   *
   * 事故（实测）：`memo_write` 只重建 artifact，从不刷新本索引。于是写入之后的
   * 每一次召回都跑在一个**空索引**上 —— 日志里 `native-loaded chunkIds=0`，
   * Ω 被压成 `0.010 collapsed`；直到进程重启，`load()` 才第一次读到 4 个向量，
   * Ω 立刻回到 `0.269 sparse`。当时我把 Ω 低归因成「语料太小（4 篇）」，是错的：
   * 参考语料 11 篇能到 0.63，靠的正是启动时就载入了索引。
   *
   * 只重建 diary 索引 + 随之的 runtime；tag 索引与日记写入无关，保持不动
   * （它的 `recoverFromSqlite` 是整库扫描，没必要为一次写入付这个代价）。
   */
  async reloadDiaryIndex(): Promise<void> {
    if (!this.mod) return
    return this.gate(() => this.reloadDiaryIndexLocked())
  }

  /** reloadDiaryIndex 的无闸变体（临界区内用；本体现在不碰 native AsyncTask，纯内存）。 */
  /**
   * 重建 **tag 索引**（整库扫 `tags` 表）——与 `reloadDiaryIndexLocked` 是两件事。
   *
   * 为什么必须有它：`loadLocked` 只在**进程启动那一刻**录一次 tag 索引。作者当时的假设是
   * 「tag 索引与日记写入无关，保持不动」（见 reloadDiaryIndexLocked 注释），但**写入会创建新 Tag**。
   * 若进程启动时库是空的（新建库 / 清库 / 首次安装），内存 tag 索引就永远空着：
   * 查询侧匹配不到任何 Tag → 没有种子 → river 零节点零边 → `Ω=0.010 collapsed`、
   * `score === knn`。实测诊断：`artifactNodes=5`（图是好的）但 `queryTagSqlBatches=0`
   * （查询 Tag 一条都没取），重启进程后同一库同一查询立刻回到 `Ω=0.975 dense`。
   *
   * 代价：整表扫描；只在「脏」时触发（写入方置脏），不是每次读都付。
   */
  async reloadTagIndexLocked(): Promise<void> {
    if (!this.mod) return
    const mod = this.mod
    const dim = this.options.dimension
    const tagIndex = new mod.VexusIndex(dim, 512)
    await this.withNative(() => tagIndex.recoverFromSqlite(this.options.store.dbPath, 'tags', null))
    this.tagIndex = tagIndex
    if (typeof mod.NativeKnowledgeRuntime === 'function') {
      const runtime = new mod.NativeKnowledgeRuntime(tagIndex)
      if (this.diaryIndex) runtime.registerDiaryIndex(this.options.diaryName, this.diaryIndex)
      this.runtime = runtime
    }
    // 索引换代 ⇒ 下一次 ensureArtifact 重新比对。
    this.artifact = null
  }

  async reloadDiaryIndexLocked(): Promise<void> {
    if (!this.mod) return
    const mod = this.mod
    const dim = this.options.dimension
    const store = this.options.store

    const diaryIndex = new mod.VexusIndex(dim, 128)
    const chunks = store.chunks(this.options.diaryName).filter((c) => c.vector !== null)
    const ids = chunks.map((c) => c.id)
    const flat = new Float32Array(ids.length * dim)
    chunks.forEach((c, i) => flat.set(c.vector!.subarray(0, dim), i * dim))
    if (ids.length > 0) diaryIndex.addBatch(ids, flat)

    this.diaryIndex = diaryIndex
    this.loadedChunkIds = ids

    if (typeof mod.NativeKnowledgeRuntime === 'function' && this.tagIndex) {
      const runtime = new mod.NativeKnowledgeRuntime(this.tagIndex)
      runtime.registerDiaryIndex(this.options.diaryName, diaryIndex)
      this.runtime = runtime
    }
    // 索引换代 ⇒ 让下一次 ensureArtifact 重新比对，而不是拿旧 artifact 去跑。
    this.artifact = null
  }

  /** 写入后置脏：派生资产需要在下一次读之前重建。 */
  markArtifactDirty(): void {
    this.artifactDirty = true
  }

  /** 是否脏（读路径据此决定是否自愈）。 */
  get isArtifactDirty(): boolean {
    return this.artifactDirty
  }

  /** 已装载的 chunk id（与库中 chunks 对齐校验用）。 */
  get chunkIds(): readonly number[] {
    return this.loadedChunkIds
  }

  /**
   * ① 建/复用 Rust 侧图资产 + 三类派生资产。
   *
   * `artifactSig` 未变且非 force 时整体跳过（DESIGN §8.1「比对 artifactSig，
   * 不一致或不存在 → rebuild」。三类派生资产只在代际变化时重算）。
   * 任何一步失败都只记录在 `assets.*.error`，**保留上一代**，不抛。
   */
  async ensureArtifact(force = false): Promise<ArtifactState> {
    // 单飞 + 串行：并发调用共享同一次构建，且构建期间不会有别的原生命令插进来。
    if (this.building) return this.building
    const run = this.gate(() => this.runExclusive(() => this.ensureArtifactLocked(force)))
    this.building = run
    try {
      return await run
    } finally {
      if (this.building === run) this.building = null
    }
  }

  /** 队列内的真实构建体。调用方必须已经持有引擎临界区（`runExclusive` 或 `ensureArtifact`）。 */
  async ensureArtifactLocked(force = false): Promise<ArtifactState> {
    if (!this.tagIndex) throw new Error('engine-not-loaded')
    /* 资产脏时即便调用方没传 force 也强制重建——读路径自愈的兜底。
     * 且必须**连 tag 索引一起重建**：只重建资产不刷 tag 索引，查询侧仍然匹配不到 Tag
     * （queryTagSqlBatches=0），种子为空，Ω 依旧落地板。 */
    if (this.artifactDirty) {
      force = true
      await this.reloadTagIndexLocked()
    }
    const ti = this.tagIndex
    const input = JSON.stringify({ modelSig: this.options.modelSig, effectiveConfig: this.kbm })
    const t0 = Date.now()
    const dbPath = this.options.store.dbPath
    const modelSig = this.options.modelSig

    /* ── F2（P0-1）：几何必须**先于** rebuild ────────────────────────────────
     * builder 会拿 tagmemo_artifacts(unified_geometry).graph_generation 与当前
     * kbm_runtime_meta.memo_tag_facts 比对，不一致直接抛
     * DERIVED_DEPENDENCY_CONFLICT: geometry facts are stale。
     * 而写入会经触发器推进 memo_tag_facts → 几何若不先重算，rebuild 必失败。
     * 原顺序（rebuild 在前、几何在后）构成死锁：rebuild 要新几何才放行，
     * 几何却排在 rebuild 成功之后。
     * 代价：未换代时 runMemoGeometry 命中缓存（实测 2–9ms），可接受。
     * 失败不在此抛出：让 builder 给出它自己的诊断，避免掩盖真实原因。 */
    if (this.mod && typeof this.mod.runMemoGeometry === 'function') {
      try {
        await this.withNative(() =>
          this.mod!.runMemoGeometry!(
            dbPath,
            modelSig,
            JSON.stringify(bag(this.kbm.geometry)),
            this.options.dimension,
          ),
        )
      } catch {
        /* 见上：交由 rebuild 报出具体冲突 */
      }
    }

    const result = (await this.withNative(() =>
      ti.rebuildMemoArtifact(dbPath, input),
    )) as NativeMemoArtifactBuildResult
    const unchanged = !force && this.artifact?.artifactSig === result.artifactSig

    const assets: ArtifactState['assets'] = unchanged && this.artifact
      ? this.artifact.assets
      : {
          epaBasis: { ok: false, basisCount: 0, error: null },
          residuals: { ok: false, computed: 0, skipped: 0, error: null },
          pairwise: { ok: false, stored: 0, error: null },
        }

    if (!unchanged || force) {
      const mod = this.mod
      if (mod && typeof mod.runMemoGeometry === 'function') {
        /* ── reimpl 轨（VCP 2.0 P3）：几何资产单点 ──────────────────────────────
         * 内核把 EPA 基底 / 内生残差 / Tag 星团几何三件合成一次 AGS 任务；上游 2.0 里
         * `computeEpaBasis` / `computeIntrinsicResiduals` / `computePairwiseSimilarities`
         * 三个独立导出已退役（pairwise 表也由 migrate_geometry_assets DROP），
         * 还按旧 API 调只会拿到 "is not a function" 并把 assets 全标红。
         * 配置取 `rag_params.json` 的 `geometry` 段（无则 `{}` = 上游 KBM 缺省）。
         * 成本实测（1024 维）：30 tag ≈ 8ms、120 ≈ 25ms、300 ≈ 34ms、500 ≈ 51ms，
         * 命中缓存 2–9ms——只在 artifact 换代时跑，注入热路径可承受。 */
        try {
          const geo = (await this.withNative(() =>
            mod.runMemoGeometry!(
              dbPath,
              modelSig,
              JSON.stringify(bag(this.kbm.geometry)),
              this.options.dimension,
            ),
          )) as NativeGeometryResult
          const ok = geo?.success !== false
          assets.epaBasis = { ok, basisCount: geo?.kEff ?? 0, error: null }
          assets.residuals = { ok, computed: geo?.computedCount ?? 0, skipped: geo?.skippedCount ?? 0, error: null }
          /* P3 起 tag 成对相似度表退役（factMatrixMode 缺省 vectors，几何走星团/残差），
           * 字段保留只为诊断形状兼容——不是「失败」，别让 assets 报红。 */
          assets.pairwise = { ok, stored: 0, error: null }
          assets.geometry = {
            ok,
            artifactSig: geo?.artifactSig ?? '',
            algorithm: geo?.algorithmVersion ?? '',
            tagCount: geo?.tagCount ?? 0,
            computed: geo?.computedCount ?? 0,
            skipped: geo?.skippedCount ?? 0,
            vectorTags: geo?.vectorFallbackCount ?? 0,
            kEff: geo?.kEff ?? 0,
            elapsedMs: geo?.elapsedMs ?? 0,
            phaseSummary: geo?.phaseSummary ?? '',
            error: null,
          }
        } catch (e) {
          const error = String((e as Error)?.message ?? e)
          assets.epaBasis = { ok: false, basisCount: 0, error }
          assets.residuals = { ok: false, computed: 0, skipped: 0, error }
          assets.pairwise = { ok: false, stored: 0, error }
          assets.geometry = {
            ok: false, artifactSig: '', algorithm: '', tagCount: 0, computed: 0, skipped: 0,
            vectorTags: 0, kEff: 0, elapsedMs: 0, phaseSummary: '', error,
          }
        }
      } else {
        // EPA 基底：先只读计算，再短租约发布
        try {
          const epa = (await this.withNative(() => ti.computeEpaBasis(dbPath, 64, 64))) as {
            basisCount?: number
          }
          const published = this.tagIndex.publishEpaBasisCache(dbPath) as { success?: boolean; basisCount?: number }
          assets.epaBasis = {
            ok: published?.success !== false,
            basisCount: published?.basisCount ?? epa?.basisCount ?? 0,
            error: published?.success === false ? 'publish-failed' : null,
          }
        } catch (e) {
          assets.epaBasis = { ok: false, basisCount: 0, error: String((e as Error)?.message ?? e) }
        }
        // 内生残差（V7/V9.1）
        try {
          const res = (await this.withNative(() =>
            ti.computeIntrinsicResiduals(dbPath, null, null, modelSig, null),
          )) as {
            computedCount?: number
            skippedCount?: number
          }
          assets.residuals = { ok: true, computed: res?.computedCount ?? 0, skipped: res?.skippedCount ?? 0, error: null }
        } catch (e) {
          assets.residuals = { ok: false, computed: 0, skipped: 0, error: String((e as Error)?.message ?? e) }
        }
        // Tag 成对语义距离（V8.2，增量）
        try {
          const pair = (await this.withNative(() =>
            ti.computePairwiseSimilarities(dbPath, modelSig, null, false),
          )) as {
            storedCount?: number
          }
          assets.pairwise = { ok: true, stored: pair?.storedCount ?? 0, error: null }
        } catch (e) {
          assets.pairwise = { ok: false, stored: 0, error: String((e as Error)?.message ?? e) }
        }
      }
    }

    const state: ArtifactState = {
      artifactSig: result.artifactSig,
      builtAt: Date.now(),
      elapsedMs: unchanged ? 0 : Date.now() - t0,
      nodeCount: result.nodeCount,
      edgeCount: result.edgeCount,
      persisted: result.persisted,
      resident: result.resident,
      sourceElapsedMs: result.elapsedMs,
      assets,
    }
    this.artifact = state
    this.artifactDirty = false
    return state
  }

  /** ② runMemoPipeline：一次 N-API 提交拿观测包（enhancedVector + observationHandle）。 */
  async runPipeline(
    queryId: string,
    queryText: string,
    queryVector: Float32Array,
    coreTags: string[] = [],
    ghostTags: string[] = [],
  ): Promise<{ metadata: Record<string, unknown>; enhancedVector: Float32Array; elapsedMs: number }> {
    if (!this.tagIndex || !this.artifact) throw new Error('artifact-not-ready')
    const ti = this.tagIndex
    const activeSig = this.artifact.artifactSig
    const t0 = Date.now()
    const result = await this.gate(() =>
      this.withNative(() =>
        ti.runMemoPipeline(
          this.options.store.dbPath,
          activeSig,
          JSON.stringify({
            queryId,
            queryText,
            coreTags,
            ghostTags,
            config: pipelineConfig(this.kbm),
          }),
          queryVector,
          new Float32Array(0),
        ),
      ),
    )
    let metadata: Record<string, unknown> = {}
    try {
      metadata = JSON.parse(result.metadataJson || '{}') as Record<string, unknown>
    } catch {
      metadata = {}
    }
    return { metadata, enhancedVector: result.enhancedVector, elapsedMs: Date.now() - t0 }
  }

  /** ③-a DTSC 读出。 */
  async rerankDtsc(
    observationHandle: string,
    queryGeometryState: unknown,
    candidates: Array<{ id: number; score: number }>,
  ): Promise<Record<string, unknown>> {
    if (!this.tagIndex || !this.artifact) throw new Error('artifact-not-ready')
    const ti = this.tagIndex
    const activeSig = this.artifact.artifactSig
    const raw = await this.gate(() =>
      this.withNative(() =>
        ti.rerankMemoDtsc(
          this.options.store.dbPath,
          activeSig,
          JSON.stringify({
            dimension: this.options.dimension,
            observationHandle,
            queryGeometryState,
            topK: candidates.length,
            candidates,
            includeTrace: true,
          }),
        ),
      ),
    )
    return parseJsonObject(raw)
  }

  /** ③-b RiverMemo Topology V3 读出（Ω / specificity / rarity 在这条上）。 */
  async rerankTopologyV3(
    queryId: string,
    queryText: string,
    observationHandle: string,
    meta: Record<string, unknown>,
    candidates: Array<{ id: number; score: number }>,
  ): Promise<Record<string, unknown>> {
    if (!this.tagIndex || !this.artifact) throw new Error('artifact-not-ready')
    const ti = this.tagIndex
    const activeSig = this.artifact.artifactSig
    const raw = await this.gate(() =>
      this.withNative(() =>
        ti.rerankRivermemoTopologyV3(
          this.options.store.dbPath,
          activeSig,
          JSON.stringify({
            observationHandle,
            dimension: this.options.dimension,
            topK: candidates.length,
            includeTrace: true,
            // 生产形状见 KnowledgeBaseManager.js:1664：重数据留在 Rust（observationHandle），
            // JS 侧只递空占位场 + 查询几何状态。
            query: { text: queryText, vector: [] },
            queryState: {
              queryId,
              sourceField: [],
              localField: [],
              transferField: [],
              localDomain: { ids: [] },
              transferDomain: { ids: [] },
              queryRiverGraph: meta.queryRiverGraph ?? null,
              sourceObservation: {
                epa: meta.epa ?? {},
                pyramid: meta.pyramid ?? {},
                diagnostics: meta.diagnostics ?? {},
              },
              fieldDiagnostics: { backend: 'vexus-unified-memo-pipeline-handle' },
            },
            candidates,
          }),
        ),
      ),
    )
    return parseJsonObject(raw)
  }

  statsSnapshot(): unknown {
    try {
      return this.tagIndex?.memoRuntimeStats?.() ?? null
    } catch {
      return null
    }
  }

  dispose(): void {
    try {
      this.runtime?.shutdown?.()
    } catch {
      /* 释放失败静默 */
    }
    this.runtime = null
    this.tagIndex = null
    this.diaryIndex = null
    this.artifact = null
  }
}

function parseJsonObject(raw: unknown): Record<string, unknown> {
  if (typeof raw !== 'string') return (raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {})
  try {
    const parsed = JSON.parse(raw) as unknown
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}
