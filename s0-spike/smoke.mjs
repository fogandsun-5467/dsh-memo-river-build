#!/usr/bin/env node
/**
 * S0 smoke：上游 rust-vexus-lite 内核最小读写闭环。
 *
 * 目的：证明在「无 AVX」的 x86-64 基线上，
 *   ① 模块可加载（napi 绑定正常）
 *   ② 运行时指令集探测走标量回退而不崩溃
 *   ③ openAndInitStore 能建库并报 generation
 *   ④ commitIngestionBatch 能写入（单写者 actor）
 *   ⑤ 读路径能读回刚写入的事实
 *
 * 不依赖 VCPToolBox 的 JS 编排，只用 NAPI 契约（index.d.ts）。
 */
import { createRequire } from 'node:module'
import { mkdtempSync, rmSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createHash } from 'node:crypto'

const require = createRequire(import.meta.url)

const OUT = []
const rec = (msg) => { OUT.push(msg); console.log(msg) }
const t0 = Date.now()
const ms = () => Date.now() - t0

/** 结果汇总，最后整体打印便于 workflow 抓取 */
const results = []
function check(name, fn) {
  const start = Date.now()
  try {
    const value = fn()
    results.push({ name, ok: true, ms: Date.now() - start })
    rec(`  [PASS] ${name} (${Date.now() - start}ms)`)
    return value
  } catch (e) {
    results.push({ name, ok: false, ms: Date.now() - start, error: String(e && e.message || e) })
    rec(`  [FAIL] ${name}: ${e && e.message || e}`)
    return undefined
  }
}

async function checkAsync(name, fn) {
  const start = Date.now()
  try {
    const value = await fn()
    results.push({ name, ok: true, ms: Date.now() - start })
    rec(`  [PASS] ${name} (${Date.now() - start}ms)`)
    return value
  } catch (e) {
    results.push({ name, ok: false, ms: Date.now() - start, error: String(e && e.message || e) })
    rec(`  [FAIL] ${name}: ${e && e.message || e}`)
    return undefined
  }
}

rec('=== S0 smoke：上游内核最小读写闭环 ===')
rec(`node ${process.version} / ${process.platform}-${process.arch}`)

// 打印 CPU 指令集，确认本机是否真的没有 AVX
try {
  const cpuinfo = require('node:fs').readFileSync('/proc/cpuinfo', 'utf8')
  const flags = (cpuinfo.match(/^flags\s*:.*$/m) || [''])[0]
  const has = (f) => new RegExp('\\b' + f + '\\b').test(flags)
  rec(`CPU: ${(cpuinfo.match(/^model name\s*:.*$/m) || [''])[0].split(':')[1].trim()}`)
  rec(`指令集: avx=${has('avx')} avx2=${has('avx2')} avx512f=${has('avx512f')} fma=${has('fma')} sse4_2=${has('sse4_2')} popcnt=${has('popcnt')}`)
} catch { rec('CPU 信息读取失败（非 Linux？）') }

// ① 加载模块（S0_MODULE 可指向 mock，用于本地验证脚本逻辑）
const MODULE_PATH = process.env.S0_MODULE || './vexus-lite.linux-x64-gnu.node'
rec(`模块路径: ${MODULE_PATH}`)
const mod = check('加载 napi 模块', () => require(MODULE_PATH))
if (!mod) { rec('模块加载失败，终止'); process.exit(1) }
rec(`  导出类: ${Object.keys(mod).join(', ')}`)

const VexusIndex = mod.VexusIndex
const NativeKnowledgeRuntime = mod.NativeKnowledgeRuntime
if (!VexusIndex || !NativeKnowledgeRuntime) {
  rec('缺少 VexusIndex / NativeKnowledgeRuntime 导出，终止')
  process.exit(1)
}

const DIM = 64
const CAP = 128
const indexPath = join(mkdtempSync(join(tmpdir(), 's0-')), 'tag.vec')

// ② 构造索引与 runtime
const index = check('构造 VexusIndex', () => new VexusIndex(DIM, CAP))
const rt = check('构造 NativeKnowledgeRuntime', () => new NativeKnowledgeRuntime(index))
if (!rt) { rec('runtime 构造失败，终止'); process.exit(1) }

// ③ capabilities
const caps = check('capabilities()', () => rt.capabilities())
if (caps) rec(`  capabilities: ${JSON.stringify(caps).slice(0, 400)}`)

// ④ openAndInitStore
const dbDir = mkdtempSync(join(tmpdir(), 's0-db-'))
const dbPath = join(dbDir, 'knowledge_base.sqlite')
const options = JSON.stringify({
  readPoolSize: 2,
  mmapSize: 67108864,
  busyTimeoutMs: 30000,
  schemaVersion: 2,
})
const storeState = check('openAndInitStore', () => rt.openAndInitStore(dbPath, options))
if (storeState) {
  rec(`  storeState: ${JSON.stringify(storeState)}`)
  check('库文件已创建', () => {
    if (!existsSync(dbPath)) throw new Error('db 文件不存在: ' + dbPath)
    return true
  })
}

// ⑤ 写入一个文件 + 一个 chunk + 一个 tag（走单写者 actor）
const VEC = Array.from({ length: DIM }, (_, i) => Math.sin(i) * 0.1)
const chunkVectors = Float32Array.from(VEC)
const tagVectors = Float32Array.from(VEC.map((v) => v * 0.5))

const content = '# S0 smoke\n无 AVX 基线上的最小读写闭环验证。'
const plan = {
  operationId: 's0-op-1',
  batchId: 's0-batch-1',
  dimension: DIM,
  modelSig: 's0-smoke-model',
  files: [{
    path: 'dailynote/s0/smoke.md',
    diaryName: 's0',
    checksum: createHash('sha256').update(content).digest('hex'),
    mtime: Date.now(),
    expectedVersion: 0,
    size: Buffer.byteLength(content),
    chunkStart: 0,
    chunkCount: 1,
    tagStart: 0,
    tagCount: 1,
    tagsOnly: false,
    migrationCacheId: null,
    migrationSourceFileId: null,
  }],
  chunks: [{ content, chunkIndex: 0, vectorSlot: 0 }],
  tags: [{ name: 'S0冒烟', position: 1, vectorSlot: 0 }],
}

const commit = await checkAsync('commitIngestionBatch（单写者写入）', () =>
  rt.commitIngestionBatch(dbPath, JSON.stringify(plan), chunkVectors, tagVectors))
if (commit) {
  let parsed = commit
  try { parsed = JSON.parse(String(commit)) } catch {}
  rec(`  commit: ${JSON.stringify(parsed).slice(0, 600)}`)
}

// ⑥ 代际应被推进
const gen = check('databaseGeneration()', () => rt.databaseGeneration())
if (gen !== undefined) rec(`  generation=${gen}`)

// ⑦ KV 写入 + 读回（走 setKvVector / getKvVector）
const kvKey = 's0:smoke:vector'
const kvWrite = await checkAsync('setKvVector（KV 写入）', () => rt.setKvVector(dbPath, kvKey, Float32Array.from(VEC)))
const kvRead = await checkAsync('getKvVector（KV 读回）', () => rt.getKvVector(dbPath, kvKey))
if (kvRead !== undefined) rec(`  kvRead: ${String(JSON.stringify(kvRead)).slice(0, 300)}`)

// ⑧ 读快照（读池）—— 签名要求 (dbPath, modelSig, configHash)
const manifest = await checkAsync('getNativeMemoManifest（读池）', () =>
  rt.getNativeMemoManifest(dbPath, plan.modelSig, 's0-config-hash'))
if (manifest !== undefined) rec(`  manifest: ${String(typeof manifest === 'string' ? manifest : JSON.stringify(manifest)).slice(0, 300)}`)

// ⑨ 关闭
const shut = check('shutdown()', () => rt.shutdown())

// 汇总
rec('')
rec('=== 结果汇总 ===')
for (const r of results) rec(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}  ${r.ms}ms${r.error ? '  ' + r.error : ''}`)
const failed = results.filter((r) => !r.ok)
rec('')
rec(`总计 ${results.length} 项，通过 ${results.length - failed.length}，失败 ${failed.length}`)
rec(`总耗时 ${ms()}ms`)

try { rmSync(dbDir, { recursive: true, force: true }) } catch {}

if (failed.length > 0) {
  rec('SMOKE_RESULT=FAIL')
  process.exit(1)
}
rec('SMOKE_RESULT=PASS')
