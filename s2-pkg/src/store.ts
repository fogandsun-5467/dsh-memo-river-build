/**
 * src/store.ts — 工作区级知识库（S2b：全部读写经内核 NAPI，不再直连 node:sqlite）。
 *
 * 为什么改：BUG-0930 的根因是**同进程内两份独立编译的 SQLite**（node:sqlite 与
 * rust-vexus-lite 内置的 rusqlite）互不可见对方的 fcntl 锁。把连接所有权全部交给内核后，
 * 进程内只剩一个 SQLite 实例，该类问题从结构上消失。
 *
 * 对外契约不变：方法签名、返回类型、installGuard 语义都与改造前一致，
 * 因此 16 个工具与 5 条流程零改动。
 */
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const requireHere = createRequire(import.meta.url)

export interface TagRow {
  id: number
  name: string
  vector: Float32Array | null
}

/** 一行取代关系（`memo_supersessions`）。`newFileId=null` = 已废止（无继任篇）。 */
export interface SupersessionRow {
  oldFileId: number
  newFileId: number | null
  reason: string | null
  markedAt: number
  markedBy: string
}

export interface ChunkRow {
  id: number
  file_id: number
  chunk_index: number
  content: string
  vector: Float32Array | null
}

export interface FileRow {
  id: number
  path: string
  diary_name: string
  checksum: string
  mtime: number
  size: number
  updated_at: number | null
}

/** BLOB(base64) → Float32Array。 */
export function blobToVector(blob: unknown): Float32Array | null {
  if (typeof blob !== 'string' || blob.length === 0) return null
  const buf = Buffer.from(blob, 'base64')
  if (buf.byteLength % 4 !== 0) return null
  const copy = new Uint8Array(buf.byteLength)
  copy.set(buf)
  return new Float32Array(copy.buffer, 0, copy.byteLength / 4)
}

/** Float32Array → BLOB（小端，与 VCP 写入一致）。保留给外部调用方。 */
export function vectorToBlob(vec: Float32Array): Uint8Array {
  return new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength)
}

/** 内核 NAPI 面（只声明本模块用到的部分）。 */
interface NativeKernel {
  openAndInitStore(dbPath: string, optionsJson?: string | null): {
    dbPath: string
    schemaVersion: number
    databaseGeneration: number
    acceptingWrites: boolean
  }
  shutdownStore(dbPath: string): void
  listFiles(dbPath: string, diaryName?: string | null): string
  listChunks(dbPath: string, diaryName?: string | null): string
  listTags(dbPath: string): string
  listTagFrequency(dbPath: string): string
  listFileTags(dbPath: string, fileId: number): string
  listChunkOwners(dbPath: string): string
  listSupersessions(dbPath: string): string
  storeCounts(dbPath: string): string
  listFilePaths(dbPath: string): string
  getKvText(dbPath: string, key: string): string | null
  setKvText(dbPath: string, key: string, value: string): void
  markSuperseded(
    dbPath: string,
    oldFileId: number,
    newFileId: number | null,
    reason: string | null,
    markedBy: string,
    markedAt: number | null,
  ): void
  clearSupersession(dbPath: string, oldFileId: number): number
  pruneSupersessions(dbPath: string): number
  upsertTag(dbPath: string, name: string, vector: Float32Array): number
  commitDiaryWithTagIds(dbPath: string, planJson: string, chunkVector: Float32Array): string
  checkpointStore(dbPath: string): string
  rawQueryJson(dbPath: string, sql: string, paramsJson?: string | null): string
  rawExec(dbPath: string, sql: string, paramsJson?: string | null): number
}

let cachedKernel: NativeKernel | null = null

/** 懒加载内核（同进程只 require 一次）。 */
function kernel(): NativeKernel {
  if (cachedKernel) return cachedKernel
  const entry = fileURLToPath(new URL('../kernel/index.js', import.meta.url))
  cachedKernel = requireHere(entry) as NativeKernel
  return cachedKernel
}

export class KnowledgeStore {
  private accessGuard: (() => void) | null = null
  private closed = false

  constructor(readonly dbPath: string) {
    const k = kernel()
    try {
      k.openAndInitStore(dbPath, JSON.stringify({ readPoolSize: 4 }))
    } catch (e) {
      // 同一路径重复 open 会被单写者注册表拒绝（ALREADY_REGISTERED）——视为已就绪。
      const msg = String((e as Error)?.message ?? e)
      if (!msg.includes('ALREADY_REGISTERED')) throw e
    }
  }

  close(): void {
    if (this.closed) return
    this.closed = true
    try {
      kernel().shutdownStore(this.dbPath)
    } catch {
      /* 关闭失败静默 */
    }
  }

  /* ────────────── 访问闸（语义与改造前一致） ────────────── */

  setAccessGuard(check: (() => void) | null): void {
    this.accessGuard = check
  }

  /** 原生 SQL 通道（读）：走内核只读连接。 */
  allRows(sql: string, ...params: unknown[]): Array<Record<string, unknown>> {
    this.#guardCheck()
    const json = kernel().rawQueryJson(this.dbPath, sql, params.length ? JSON.stringify(params) : null)
    return JSON.parse(json) as Array<Record<string, unknown>>
  }

  /** 原生 SQL 通道（写）：走内核单写者。 */
  run(sql: string, ...params: unknown[]): { changes: number; lastInsertRowid: number | bigint } {
    this.#guardCheck()
    const changes = kernel().rawExec(this.dbPath, sql, params.length ? JSON.stringify(params) : null)
    return { changes, lastInsertRowid: 0 }
  }

  /** 原生 SQL 通道（DDL/多语句）：同样走单写者。 */
  exec(sql: string): void {
    this.#guardCheck()
    kernel().rawExec(this.dbPath, sql, null)
  }

  #guardCheck(): void {
    if (this.accessGuard) this.accessGuard()
  }

  /** 把原型上全部公有方法包上闸检查（实例级遮蔽）。close() 不设闸。 */
  static installGuard(store: KnowledgeStore, check: () => void): void {
    store.setAccessGuard(check)
    const proto = KnowledgeStore.prototype as unknown as Record<string, unknown>
    for (const name of Object.getOwnPropertyNames(proto)) {
      if (name === 'constructor' || name === 'close' || name === 'setAccessGuard') continue
      const desc = Object.getOwnPropertyDescriptor(proto, name)
      if (!desc || typeof desc.value !== 'function') continue
      const orig = desc.value as (this: KnowledgeStore, ...a: unknown[]) => unknown
      Object.defineProperty(store, name, {
        value(this: KnowledgeStore, ...args: unknown[]) {
          this.#guardCheck()
          return orig.call(this, ...args)
        },
        writable: true,
        enumerable: false,
        configurable: true,
      })
    }
  }

  /* ────────────── 读 ────────────── */

  files(diaryName?: string): FileRow[] {
    const rows = JSON.parse(kernel().listFiles(this.dbPath, diaryName ?? null)) as FileRow[]
    return rows.map((r) => ({ ...r, id: Number(r.id) }))
  }

  chunks(diaryName?: string): ChunkRow[] {
    const rows = JSON.parse(kernel().listChunks(this.dbPath, diaryName ?? null)) as Array<
      Omit<ChunkRow, 'vector'> & { vector: unknown }
    >
    return rows.map((r) => ({
      id: Number(r.id),
      file_id: Number(r.file_id),
      chunk_index: Number(r.chunk_index),
      content: String(r.content),
      vector: blobToVector(r.vector),
    }))
  }

  tags(): TagRow[] {
    const rows = JSON.parse(kernel().listTags(this.dbPath)) as Array<{
      id: number
      name: string
      vector: unknown
    }>
    return rows.map((r) => ({ id: Number(r.id), name: String(r.name), vector: blobToVector(r.vector) }))
  }

  tagNameToId(): Map<string, number> {
    return new Map(this.tags().map((t) => [t.name, t.id]))
  }

  tagFrequency(): Array<{ id: number; name: string; count: number }> {
    const rows = JSON.parse(kernel().listTagFrequency(this.dbPath)) as Array<{
      id: number
      name: string
      count: number
    }>
    return rows.map((r) => ({ id: Number(r.id), name: String(r.name), count: Number(r.count) }))
  }

  fileTags(fileId: number): Array<{ tag_id: number; name: string; position: number }> {
    const rows = JSON.parse(kernel().listFileTags(this.dbPath, fileId)) as Array<{
      tag_id: number
      name: string
      position: number
    }>
    return rows.map((r) => ({
      tag_id: Number(r.tag_id),
      name: String(r.name),
      position: Number(r.position),
    }))
  }

  chunkOwners(): Map<number, { fileId: number; path: string; diaryName: string; writtenAt: number | null }> {
    const rows = JSON.parse(kernel().listChunkOwners(this.dbPath)) as Array<{
      cid: number
      fid: number
      path: string
      diary: string
      updated: number | null
    }>
    return new Map(
      rows.map((r) => [
        Number(r.cid),
        {
          fileId: Number(r.fid),
          path: String(r.path),
          diaryName: String(r.diary),
          writtenAt: r.updated == null ? null : Number(r.updated),
        },
      ]),
    )
  }

  supersessions(): Map<number, SupersessionRow> {
    const rows = JSON.parse(kernel().listSupersessions(this.dbPath)) as Array<{
      o: number
      n: number | null
      reason: string | null
      at: number
      by: string
    }>
    return new Map(
      rows.map((r) => [
        Number(r.o),
        {
          oldFileId: Number(r.o),
          newFileId: r.n == null ? null : Number(r.n),
          reason: r.reason == null ? null : String(r.reason),
          markedAt: Number(r.at),
          markedBy: String(r.by),
        },
      ]),
    )
  }

  /** 强制 WAL checkpoint，返回诊断串（供 checkpointAllWorkspaces 记日志）。 */
  checkpoint(): string {
    return String(kernel().checkpointStore(this.dbPath))
  }

  counts(): { tags: number; files: number; chunks: number; fileTags: number } {
    return JSON.parse(kernel().storeCounts(this.dbPath)) as {
      tags: number
      files: number
      chunks: number
      fileTags: number
    }
  }

  filePaths(): Set<string> {
    const paths = JSON.parse(kernel().listFilePaths(this.dbPath)) as string[]
    return new Set(paths.map(String))
  }

  kvGet(key: string): string | null {
    const v = kernel().getKvText(this.dbPath, key)
    return v == null ? null : String(v)
  }

  kvSet(key: string, value: string): void {
    kernel().setKvText(this.dbPath, key, value)
  }

  /* ────────────── 写 ────────────── */

  markSuperseded(input: {
    oldFileId: number
    newFileId: number | null
    reason?: string | null
    markedBy: string
    markedAt?: number
  }): void {
    kernel().markSuperseded(
      this.dbPath,
      input.oldFileId,
      input.newFileId,
      input.reason ?? null,
      input.markedBy,
      input.markedAt ?? null,
    )
  }

  clearSupersession(oldFileId: number): number {
    return Number(kernel().clearSupersession(this.dbPath, oldFileId))
  }

  pruneSupersessions(): number {
    return Number(kernel().pruneSupersessions(this.dbPath))
  }

  upsertTag(name: string, vector?: Float32Array | null): number {
    return Number(kernel().upsertTag(this.dbPath, name, vector ?? new Float32Array(0)))
  }

  writeDiary(input: {
    path: string
    diaryName: string
    checksum: string
    mtime: number
    size: number
    content: string
    chunkVector: Float32Array | null
    tagIds: number[]
  }): { fileId: number; chunkId: number } {
    const plan = JSON.stringify({
      path: input.path,
      diaryName: input.diaryName,
      checksum: input.checksum,
      mtime: input.mtime,
      size: input.size,
      content: input.content,
      tagIds: input.tagIds,
    })
    const json = kernel().commitDiaryWithTagIds(
      this.dbPath,
      plan,
      input.chunkVector ?? new Float32Array(0),
    )
    const out = JSON.parse(json) as { fileId: number; chunkId: number }
    return { fileId: Number(out.fileId), chunkId: Number(out.chunkId) }
  }
}
