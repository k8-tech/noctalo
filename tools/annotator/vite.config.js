import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import fs from 'node:fs'
import path from 'node:path'

const BASE = path.resolve(import.meta.dirname, '../../real/anno26')
const SAFE = /^[A-Za-z0-9_-]+$/
const read = (f) => (fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : null)

// Tiny file API: GET /api/batches, GET /api/image/<batch>/<name>, PUT /api/checked/<batch>/<name>
function api() {
  return {
    name: 'anno-api',
    configureServer(server) {
      server.middlewares.use('/api', (req, res) => {
        const [kind, batch, name] = req.url.split('?')[0].split('/').filter(Boolean)
        const send = (code, body) => { res.statusCode = code; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)) }
        try {
          if (kind === 'batches' && req.method === 'GET') {
            const batches = fs.readdirSync(BASE).filter((b) => SAFE.test(b) && fs.existsSync(path.join(BASE, b, 'draft'))).sort()
            return send(200, batches.map((b) => ({
              name: b,
              frames: fs.readdirSync(path.join(BASE, b, 'draft')).filter((f) => f.endsWith('.json')).sort().map((f) => ({
                draft: read(path.join(BASE, b, 'draft', f)),
                checked: read(path.join(BASE, b, 'checked', f)),
              })),
            })))
          }
          if (!SAFE.test(batch ?? '') || !SAFE.test(name ?? '')) return send(400, { error: 'bad name' })
          if (kind === 'image' && req.method === 'GET') {
            res.setHeader('Content-Type', 'image/jpeg')
            return fs.createReadStream(path.join(BASE, batch, 'images', name + '.jpg')).on('error', () => send(404, {})).pipe(res)
          }
          // JSON content type is required so that another web page cannot write here without a CORS preflight
          if (kind === 'checked' && req.method === 'PUT' && req.headers['content-type'] === 'application/json') {
            if (!fs.existsSync(path.join(BASE, batch, 'draft', name + '.json'))) return send(404, {})
            let body = ''
            req.on('data', (c) => { body += c; if (body.length > 1e5) req.destroy() })
            req.on('end', () => {
              try {
                const data = JSON.parse(body)
                if (!Array.isArray(data.points) || data.points.length !== 26) return send(400, { error: 'points' })
                const dir = path.join(BASE, batch, 'checked'); fs.mkdirSync(dir, { recursive: true })
                const file = path.join(dir, name + '.json')
                fs.writeFileSync(file + '.tmp', JSON.stringify(data)); fs.renameSync(file + '.tmp', file)
                send(200, { ok: true })
              } catch (e) { send(400, { error: String(e) }) }
            })
            return
          }
          send(404, {})
        } catch (e) { send(500, { error: String(e) }) }
      })
    },
  }
}

export default defineConfig({ plugins: [react(), tailwindcss(), api()], server: { host: 'localhost', port: 5199, strictPort: true } })
