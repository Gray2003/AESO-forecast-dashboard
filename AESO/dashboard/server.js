/**
 * AESO/dashboard/server.js — Express API for the React dashboard.
 *
 * SQLite reads are delegated to query.py (Python process, stdlib sqlite3).
 * This avoids any native Node.js module compilation on Windows.
 *
 * Single endpoint: GET /api/all
 *   Returns { status, history, forecast, weather, signals }
 *   React fetches this once per 30s refresh cycle.
 */

import express    from 'express'
import { execFileSync } from 'child_process'
import { fileURLToPath } from 'url'
import path       from 'path'
import fs         from 'fs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const PORT      = 3001

// Resolve Python executable from project venv
const PYTHON = (() => {
  const candidates = [
    path.join(__dirname, '..', '..', 'venv', 'Scripts', 'python.exe'),  // Windows venv
    path.join(__dirname, '..', '..', 'venv', 'bin',     'python'),       // Unix venv
    'python',
  ]
  return candidates.find(p => {
    try { return fs.existsSync(p) || p === 'python' } catch { return false }
  }) ?? 'python'
})()

const QUERY_SCRIPT = path.join(__dirname, 'query.py')

const app = express()
app.use((_, res, next) => { res.setHeader('Access-Control-Allow-Origin', '*'); next() })

app.get('/api/all', (req, res) => {
  try {
    const out = execFileSync(PYTHON, [QUERY_SCRIPT], { encoding: 'utf8', timeout: 20_000 })
    res.setHeader('Content-Type', 'application/json')
    res.send(out)
  } catch (e) {
    const msg = e.stderr ?? e.message ?? String(e)
    console.error('[query.py error]', msg)
    res.status(500).json({ error: msg })
  }
})

app.listen(PORT, () => {
  console.log(`API  →  http://localhost:${PORT}/api/all`)
  console.log(`Python: ${PYTHON}`)
  console.log(`DB:     ${path.join(__dirname, '..', 'data', 'sqlite', 'cache.db')}`)
})
