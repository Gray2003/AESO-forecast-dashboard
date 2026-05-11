import { useState, useEffect, useCallback } from 'react'
import {
  ComposedChart, Line, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ReferenceLine, ResponsiveContainer,
} from 'recharts'

const REFRESH_MS         = 30_000
const SMP_REFRESH_MS     = 5 * 60 * 1000
const WEATHER_REFRESH_MS = 15 * 60 * 1000

const OPEN_METEO_URL =
  'https://api.open-meteo.com/v1/forecast' +
  '?latitude=51.0&longitude=-113.5' +
  '&current=temperature_2m,apparent_temperature,precipitation,snow_depth,' +
  'weather_code,cloud_cover,surface_pressure,wind_speed_10m,wind_speed_80m,' +
  'wind_direction_10m,wind_gusts_10m,shortwave_radiation,is_day' +
  '&timezone=America%2FEdmonton'

const LIVE_KEY = {
  temperature_2m:       'temperature_2m',
  apparent_temperature: 'apparent_temperature',
  wind_speed_10m:       'wind_speed_10m',
  wind_speed_80m:       'wind_speed_10m',
  shortwave_radiation:  'shortwave_radiation',
  cloud_cover:          'cloud_cover',
  snow_depth:           'snow_depth',
}

async function get(url) {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${r.status} ${url}`)
  return r.json()
}
async function fetchAll() { return get('/api/all') }
async function fetchSmp()  { return get('/api/smp')  }

const fmtPrice = v => v != null ? `$${Number(v).toFixed(2)}` : '—'
const fmtMW    = v => v != null ? `${Math.round(v).toLocaleString()} MW` : '—'
const fmtPct   = v => v != null ? `${Number(v).toFixed(1)}%` : '—'
const fmtTs    = ts => ts
  ? new Date(String(ts).replace(' ', 'T')).toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit', timeZone: 'America/Edmonton' })
  : '—'
const fmtChartTs = ts => {
  if (!ts) return ''
  const s = String(ts).slice(0, 16).replace('T', ' ')
  const [datePart = '', timePart = ''] = s.split(' ')
  const [, mm = '', dd = ''] = datePart.split('-')
  return `${mm}/${dd} ${timePart}`
}

const clampHours    = v => Math.max(6,  Math.min(168, Number.isFinite(v) ? v : 24))
const clampSmpHours = v => Math.max(1,  Math.min(48,  Number.isFinite(v) ? v : 12))

function ToggleLegend({ payload = [], onClick }) {
  return (
    <div className="chart-legend">
      {payload.map(item => (
        <button
          key={item.dataKey}
          type="button"
          className={`legend-chip ${item.inactive ? 'legend-chip-off' : ''}`}
          onClick={() => onClick?.(item)}
        >
          <span style={{ background: item.color }} />
          {item.value}
        </button>
      ))}
    </div>
  )
}

function SystemStatus({ checks }) {
  const issues = checks.filter(c => !c.ok)
  if (issues.length === 0) return null
  return (
    <div className="status-banner">
      <div className="status-banner-title">
        ⚠ Pipeline action required ({issues.length} issue{issues.length > 1 ? 's' : ''})
      </div>
      {issues.map(c => (
        <div key={c.id} className="status-item">
          <div className="status-item-header">
            <span className="status-label">{c.label}</span>
            <span className="status-detail">{c.detail}</span>
          </div>
          {c.command && <code className="status-cmd">{c.command}</code>}
        </div>
      ))}
    </div>
  )
}

function MetricCard({ title, value, sub, delta, deltaClass = 'delta-off' }) {
  return (
    <div className="metric-card">
      <div className="metric-card-title">{title}</div>
      <div className="metric-card-value">{value ?? '—'}</div>
      {sub   && <div className="metric-card-sub">{sub}</div>}
      {delta && <div className={`metric-card-delta ${deltaClass}`}>{delta}</div>}
    </div>
  )
}

function ChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null
  const d = payload[0]?.payload ?? {}
  const ts = d.ts ? fmtChartTs(d.ts) : '—'
  const row = (label, val, color) => (
    <div key={label} style={{ display: 'flex', justifyContent: 'space-between', gap: 16 }}>
      <span style={{ color: '#888' }}>{label}</span>
      <span style={{ color: val != null ? color : '#666', fontWeight: val != null ? 600 : 400 }}>
        {val != null ? `$${Number(val).toFixed(2)}` : '—'}
      </span>
    </div>
  )
  return (
    <div style={{
      background: '#13132a', border: '1px solid #2a2a4a', borderRadius: 8,
      padding: '10px 14px', fontSize: 12, color: '#ccc', minWidth: 190,
      boxShadow: '0 4px 16px rgba(0,0,0,0.5)',
    }}>
      <div style={{ color: '#fff', fontWeight: 700, marginBottom: 8, fontSize: 13 }}>{ts} MT</div>
      {row('Actual price',  d.price, '#42a5f5')}
      {row('AESO forecast', d.aeso,  '#ff9800')}
      <div style={{ borderTop: '1px solid #2a2a4a', margin: '6px 0' }} />
      {row('Model P90', d.p90, '#ffd600')}
      {row('Model P50', d.p50, '#ce93d8')}
      {row('Model P10', d.p10, '#ffd600')}
    </div>
  )
}

function PriceChart({ history, forecast, aesoForecast, hours, onHoursChange }) {
  const [hidden, setHidden] = useState({})
  const toMs = ts => new Date(String(ts).replace(' ', 'T')).getTime()
  const map = new Map()
  history.forEach(r => map.set(r.ts, { ts: r.ts, price: r.price }))
  aesoForecast?.forEach(fc => {
    const existing = map.get(fc.ts) ?? { ts: fc.ts }
    map.set(fc.ts, { ...existing, aeso: fc.forecastPrice })
  })
  const maxHistoryMs = history.length ? Math.max(...history.map(r => toMs(r.ts)).filter(Number.isFinite)) : 0
  const cutoffMs = maxHistoryMs ? maxHistoryMs - clampHours(hours) * 60 * 60 * 1000 : 0
  forecast.forEach(fc => {
    if (toMs(fc.ts) < cutoffMs) return
    const existing = map.get(fc.ts) ?? { ts: fc.ts }
    map.set(fc.ts, { ...existing, p10: fc.p10, p50: fc.p50, p90: fc.p90 })
  })
  const data = [...map.values()]
    .filter(d => toMs(d.ts) >= cutoffMs)
    .sort((a, b) => toMs(a.ts) - toMs(b.ts))
  const nowTs = new Date().toISOString()
  const toggle = item => setHidden(prev => ({ ...prev, [item.dataKey]: !prev[item.dataKey] }))
  const wheelZoom = e => {
    e.preventDefault()
    const step = e.deltaY > 0 ? 6 : -6
    onHoursChange?.(clampHours(Number(hours) + step))
  }
  return (
    <div onWheel={wheelZoom}>
      <ResponsiveContainer width="100%" height={320}>
        <ComposedChart data={data} margin={{ top: 4, right: 20, left: 10, bottom: 18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
          <XAxis dataKey="ts" tickFormatter={fmtChartTs} tick={{ fill: '#666', fontSize: 10 }} minTickGap={80} interval="preserveStartEnd" />
          <YAxis tick={{ fill: '#666', fontSize: 11 }} tickFormatter={v => `$${v}`} width={52} />
          <Tooltip content={<ChartTooltip />} />
          <Legend content={<ToggleLegend onClick={toggle} />} />
          <ReferenceLine x={nowTs} stroke="rgba(255,255,255,0.18)" strokeDasharray="4 3"
            label={{ value: 'now', fill: '#555', fontSize: 10, position: 'insideTopRight' }} />
          <Line type="monotone" dataKey="p90"   stroke="#ffd600" strokeWidth={1.5} strokeDasharray="3 3" strokeOpacity={0.7} dot={false} name="Model P90"     connectNulls hide={hidden.p90} />
          <Line type="monotone" dataKey="p10"   stroke="#ffd600" strokeWidth={1.5} strokeDasharray="3 3" strokeOpacity={0.7} dot={false} name="Model P10"     connectNulls hide={hidden.p10} />
          <Line type="monotone" dataKey="p50"   stroke="#ce93d8" strokeWidth={1.5} strokeDasharray="5 3" dot={false} activeDot={{ r: 5, fill: '#ce93d8' }}    name="Model P50"     connectNulls hide={hidden.p50} />
          <Line type="monotone" dataKey="aeso"  stroke="#ff9800" strokeWidth={2} dot={false} activeDot={{ r: 5 }} name="AESO Forecast" connectNulls hide={hidden.aeso} />
          <Line type="monotone" dataKey="price" stroke="#42a5f5" strokeWidth={2}   dot={false} activeDot={{ r: 5 }}                                            name="Pool Price"    connectNulls hide={hidden.price} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

function SmpChart({ smpData, hours, onHoursChange }) {
  const toMs    = ts => new Date(String(ts).replace(' ', 'T')).getTime()
  const allData = (smpData ?? []).map(r => ({ ts: r.ts, smp: r.smp }))
  const cutoffMs = Date.now() - clampSmpHours(hours) * 60 * 60 * 1000
  const data    = allData.filter(r => toMs(r.ts) >= cutoffMs)
  if (!allData.length) {
    return (
      <div style={{ color: '#555', fontSize: 12, padding: '40px 0', textAlign: 'center' }}>
        No SMP data — smp_live table empty
      </div>
    )
  }
  const latest = [...allData].reverse().find(r => r.smp != null)
  const wheelZoom = e => {
    e.preventDefault()
    onHoursChange?.(clampSmpHours(Number(hours) + (e.deltaY > 0 ? 2 : -2)))
  }
  return (
    <>
      {latest?.smp != null && (
        <div style={{ fontSize: 11, color: '#aaa', marginBottom: 6 }}>
          Latest SMP: <strong style={{ color: '#4dd0e1', fontSize: 13 }}>${Number(latest.smp).toFixed(2)}</strong>
          <span style={{ color: '#555', marginLeft: 8 }}>{fmtChartTs(latest.ts)} MT</span>
        </div>
      )}
      <div onWheel={wheelZoom}>
        <ResponsiveContainer width="100%" height={290}>
          <ComposedChart data={data} margin={{ top: 4, right: 12, left: 10, bottom: 18 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
            <XAxis dataKey="ts" tickFormatter={fmtChartTs} tick={{ fill: '#555', fontSize: 9 }} minTickGap={60} interval="preserveStartEnd" />
            <YAxis tick={{ fill: '#555', fontSize: 10 }} tickFormatter={v => `$${v}`} width={48} />
            <Tooltip
              contentStyle={{ background: '#13132a', border: '1px solid #2a2a4a', borderRadius: 6, fontSize: 11 }}
              formatter={(v, name) => [v != null ? `$${Number(v).toFixed(2)}` : '—', name]}
              labelFormatter={fmtChartTs}
            />
            <Legend wrapperStyle={{ fontSize: 11, paddingTop: 4 }} />
            <Line type="monotone" dataKey="smp" stroke="#4dd0e1" strokeWidth={1.5} dot={false} name="SMP (10-min)" connectNulls />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </>
  )
}

function GenMixCurrent({ genHistory }) {
  const latest = [...(genHistory ?? [])].reverse().find(
    r => r.windGen || r.solarGen || r.gasGen || r.hydroGen
  )
  if (!latest) {
    return <div style={{ color: '#555', fontSize: 12, padding: '20px 0' }}>No live CSD generation data</div>
  }
  const fuels = [
    { label: 'Gas',   value: latest.gasGen   ?? 0, color: '#ff9800' },
    { label: 'Wind',  value: latest.windGen  ?? 0, color: '#66bb6a' },
    { label: 'Hydro', value: latest.hydroGen ?? 0, color: '#42a5f5' },
    { label: 'Solar', value: latest.solarGen ?? 0, color: '#ffca28' },
  ]
  const total = fuels.reduce((s, f) => s + (f.value || 0), 0)
  return (
    <div>
      {latest.ail != null && (
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 12, paddingBottom: 8, borderBottom: '1px solid #1e1e2e' }}>
          <span style={{ color: '#777' }}>AIL Demand</span>
          <strong style={{ color: '#fff' }}>{fmtMW(latest.ail)}</strong>
        </div>
      )}
      {fuels.map(f => {
        const pct = total > 0 ? (f.value / total * 100) : 0
        return (
          <div key={f.label} style={{ marginBottom: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 3 }}>
              <span style={{ color: f.color, fontWeight: 600 }}>{f.label}</span>
              <span style={{ color: '#bbb' }}>
                {Math.round(f.value).toLocaleString()} MW
                <span style={{ color: '#555', marginLeft: 6 }}>{pct.toFixed(1)}%</span>
              </span>
            </div>
            <div style={{ background: '#1a1a2e', borderRadius: 4, height: 10, overflow: 'hidden' }}>
              <div style={{ background: f.color, width: `${pct}%`, height: '100%', opacity: 0.82, transition: 'width 0.6s ease' }} />
            </div>
          </div>
        )
      })}
      {latest.ts && (
        <div style={{ fontSize: 10, color: '#444', marginTop: 10, textAlign: 'right' }}>
          as of {fmtChartTs(latest.ts)} MT
        </div>
      )}
    </div>
  )
}

function IntertieMapV2({ current }) {
  const bc   = current?.bc   ?? null
  const matl = current?.matl ?? null
  const sk   = current?.sk   ?? null
  const net  = current?.net  ?? null
  const ts   = current?.ts   ?? null

  const RegionBox = ({ x, y, w, h, name, sub, value }) => {
    const isImport = value != null && value > 0
    const isExport = value != null && value < 0
    const bgFill   = isExport ? 'rgba(255,152,0,0.28)'  : isImport ? 'rgba(76,175,80,0.28)'  : '#141428'
    const stroke   = isExport ? '#ff9800'               : isImport ? '#4caf50'               : '#2a2a4a'
    const abs      = value != null ? Math.abs(Math.round(value)) : null
    const cx       = x + w / 2
    const cy       = y + h / 2
    return (
      <g>
        <rect x={x} y={y} width={w} height={h} rx={8} fill={bgFill} stroke={stroke} strokeWidth={1.5} />
        <text x={cx} y={cy - 10} textAnchor="middle" fill="#e0e0e0" fontSize={14} fontWeight={700}>{name}</text>
        <text x={cx} y={cy +  5} textAnchor="middle" fill="#888"    fontSize={10}>{sub}</text>
        {abs != null
          ? <text x={cx} y={cy + 22} textAnchor="middle" fill={stroke} fontSize={13} fontWeight={700}>{abs} MW</text>
          : <text x={cx} y={cy + 22} textAnchor="middle" fill="#444"   fontSize={11}>—</text>
        }
      </g>
    )
  }

  const totalImp = [bc, matl, sk].reduce((s, v) => s + (v != null && v > 0 ? v : 0), 0)
  const totalExp = [bc, matl, sk].reduce((s, v) => s + (v != null && v < 0 ? Math.abs(v) : 0), 0)
  const netVal   = totalImp - totalExp
  const netColor = netVal >= 0 ? '#66bb6a' : '#ff9800'
  const netDir   = netVal >= 0 ? 'Net Import' : 'Net Export'

  const rowStyle  = { display: 'grid', gridTemplateColumns: '1fr 100px', gap: '0 4px', padding: '4px 8px', alignItems: 'center' }
  const headStyle = { ...rowStyle, borderBottom: '1px solid rgba(255,255,255,0.1)', paddingBottom: 5, marginBottom: 2 }

  const paths = [
    { label: 'BC — British Columbia', val: bc   },
    { label: 'SK — Saskatchewan',     val: sk   },
    { label: 'MATL — Montana',        val: matl },
  ]

  return (
    <div className="intertie-wrap">
      <svg viewBox="0 0 560 300" className="intertie-svg" style={{ minHeight: 280 }}>
        <RegionBox x={28}  y={98} w={124} h={78} name="BC"   sub="British Columbia" value={bc}   />
        <rect x={208} y={68} width={144} height={122} rx={10} fill="#1a1a3a" stroke="#42a5f5" strokeWidth={1.8} />
        <text x={280} y={116} textAnchor="middle" fill="#fff"    fontSize={16} fontWeight={800}>ALBERTA</text>
        <text x={280} y={135} textAnchor="middle" fill="#8a8aa5" fontSize={12}>AIES Grid</text>
        {netVal != null && (
          <text x={280} y={158} textAnchor="middle" fill={netColor} fontSize={11} fontWeight={600}>
            {netDir} {Math.abs(Math.round(netVal))} MW
          </text>
        )}
        <RegionBox x={408} y={98} w={124} h={78} name="SK"   sub="Saskatchewan"    value={sk}   />
        <RegionBox x={218} y={228} w={124} h={64} name="MATL" sub="Montana"         value={matl} />
        <line x1={152} y1={137} x2={208} y2={137} stroke="#2a2a3a" strokeWidth={3} />
        <line x1={352} y1={137} x2={408} y2={137} stroke="#2a2a3a" strokeWidth={3} />
        <line x1={280} y1={190} x2={280} y2={228} stroke="#2a2a3a" strokeWidth={3} />
        {ts && <text x={552} y={14} textAnchor="end" fill="#666" fontSize={10}>{String(ts).slice(0, 16)} MT</text>}
      </svg>

      <div style={{ width: '100%', fontSize: 11 }}>
        <div style={headStyle}>
          <span style={{ color: '#555', fontWeight: 600 }}>Path</span>
          <span style={{ color: '#555', fontWeight: 600, textAlign: 'right' }}>Actual Flow</span>
        </div>
        {paths.map(({ label, val }) => {
          const imp   = val != null && val > 0
          const exp   = val != null && val < 0
          const color = imp ? '#66bb6a' : exp ? '#ff9800' : '#aaa'
          return (
            <div key={label} style={{ ...rowStyle, borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
              <span style={{ color: '#aaa' }}>{label}</span>
              <span style={{ textAlign: 'right', color, fontWeight: 700 }}>
                {val != null ? `${val > 0 ? '+' : ''}${Math.round(val)} MW` : '—'}
              </span>
            </div>
          )
        })}
        <div style={{ ...rowStyle, borderTop: '1px solid rgba(255,255,255,0.1)', marginTop: 3, paddingTop: 5 }}>
          <span style={{ color: '#777', fontWeight: 600 }}>Total Import</span>
          <span style={{ textAlign: 'right', color: '#66bb6a', fontWeight: 700 }}>{Math.round(totalImp)} MW</span>
        </div>
        <div style={rowStyle}>
          <span style={{ color: '#777', fontWeight: 600 }}>Total Export</span>
          <span style={{ textAlign: 'right', color: '#ff9800', fontWeight: 700 }}>{Math.round(totalExp)} MW</span>
        </div>
        <div style={{ ...rowStyle, borderTop: '1px solid rgba(255,255,255,0.08)', background: 'rgba(255,255,255,0.02)', borderRadius: 4, marginTop: 4 }}>
          <span style={{ color: '#ccc', fontWeight: 700 }}>Alberta Net</span>
          <span style={{ textAlign: 'right', color: netColor, fontWeight: 700 }}>{netVal >= 0 ? '+' : ''}{Math.round(netVal)} MW</span>
          <span style={{ color: '#555', fontSize: 10, gridColumn: 'span 4', paddingLeft: 4 }}>{netDir}</span>
        </div>
        <div style={{ padding: '4px 8px 0', color: '#3a3a5a', fontSize: 10, textAlign: 'right' }}>
          Actual = CSD live · TTC / ATC = AESO ITC API
        </div>
      </div>
    </div>
  )
}

function WeatherSignals({ signals, live }) {
  if (!signals?.length && !live) {
    return <div style={{ color: '#555', fontSize: 12, paddingTop: 8 }}>Fetching live weather…</div>
  }
  return (
    <div style={{ fontSize: 12 }}>
      <div style={{
        display: 'grid', gridTemplateColumns: '90px 70px 70px 44px 80px',
        gap: '0 6px', color: '#666', fontWeight: 600,
        paddingBottom: 4, borderBottom: '1px solid #2a2a2a', marginBottom: 4,
      }}>
        <span>Variable</span>
        <span style={{ textAlign: 'right' }}>Current</span>
        <span style={{ textAlign: 'right' }}>vs GFS fcst</span>
        <span style={{ textAlign: 'right' }}>Corr</span>
        <span style={{ textAlign: 'center' }}>Signal</span>
      </div>
      {signals.map(s => {
        const liveVal  = live ? live[LIVE_KEY[s.var]] : null
        const delta    = liveVal != null && s.todayFcst != null ? liveVal - s.todayFcst : null
        const z        = delta != null && s.std90d > 0 ? delta / s.std90d : null
        const impact   = z != null && s.corr != null ? Math.sign(s.corr) * Math.sign(delta) : 0
        const strength = z != null ? Math.abs(z) : 0
        const signalLabel = impact > 0 ? '▲ Bull' : impact < 0 ? '▼ Bear' : '—'
        const signalColor = impact > 0 ? '#4caf50' : impact < 0 ? '#f44336' : '#666'
        const opacity     = strength > 0 ? Math.min(1, 0.4 + strength * 0.3) : 1
        const fmtDelta    = delta != null
          ? `${delta > 0 ? '+' : ''}${Math.abs(delta) < 10 ? delta.toFixed(1) : Math.round(delta)}`
          : s.todayFcst != null ? `fcst ${Math.abs(s.todayFcst) < 10 ? s.todayFcst.toFixed(1) : Math.round(s.todayFcst)}` : '—'
        const fmtCurrent  = liveVal != null
          ? `${Math.abs(liveVal) < 10 ? liveVal.toFixed(1) : Math.round(liveVal)} ${s.unit}`
          : '—'
        return (
          <div key={s.var} style={{
            display: 'grid', gridTemplateColumns: '90px 70px 70px 44px 80px',
            gap: '0 6px', padding: '3px 0', borderBottom: '1px solid #1e1e1e', opacity,
          }}>
            <span style={{ color: '#aaa' }}>{s.label}</span>
            <span style={{ textAlign: 'right', color: '#ddd' }}>{fmtCurrent}</span>
            <span style={{ textAlign: 'right', color: delta > 0 ? '#e8a87c' : delta < 0 ? '#7eb8d4' : '#888' }}>
              {fmtDelta} {s.unit}
            </span>
            <span style={{ textAlign: 'right', color: '#888' }}>{s.corr != null ? s.corr.toFixed(2) : '—'}</span>
            <span style={{ textAlign: 'center', color: signalColor, fontWeight: 600 }}>{signalLabel}</span>
          </div>
        )
      })}
      {!signals.length && live && (
        <div style={{ color: '#555', fontSize: 11, paddingTop: 6 }}>Correlation data loading…</div>
      )}
    </div>
  )
}

function TabBar({ active, onChange }) {
  const tabs = [
    ['overview', 'Overview'],
    ['intertie', 'Intertie'],
  ]
  return (
    <div style={{ display: 'flex', borderBottom: '1px solid #222', margin: '4px 0 12px' }}>
      {tabs.map(([id, label]) => (
        <button key={id} onClick={() => onChange(id)} style={{
          background:   'none',
          border:       'none',
          borderBottom: active === id ? '2px solid #42a5f5' : '2px solid transparent',
          color:        active === id ? '#fff' : '#555',
          padding:      '7px 18px',
          fontSize:     13,
          cursor:       'pointer',
          fontFamily:   'inherit',
          marginBottom: -1,
        }}>
          {label}
        </button>
      ))}
    </div>
  )
}

export default function App() {
  const [data,          setData]          = useState(null)
  const [smpData,       setSmpData]       = useState([])
  const [isRefreshing,  setIsRefreshing]  = useState(false)
  const [error,         setError]         = useState(null)
  const [lastFetch,     setLast]          = useState(null)
  const [liveWeather,   setLiveWeather]   = useState(null)
  const [liveWeatherTs, setLiveWeatherTs] = useState(null)
  const [activeTab,     setActiveTab]     = useState('overview')
  const [priceHours,    setPriceHours]    = useState(24)
  const [smpHours,      setSmpHours]      = useState(12)

  const refresh = useCallback(async () => {
    try {
      const d = await fetchAll()
      setData(d)
      setError(null)
      setLast(new Date())
    } catch (e) {
      setError(e.message)
    }
  }, [])

  // Main data: 30s
  useEffect(() => {
    refresh()
    const id = setInterval(refresh, REFRESH_MS)
    return () => clearInterval(id)
  }, [refresh])

  // SMP: 5 min
  useEffect(() => {
    const doFetch = () =>
      fetchSmp()
        .then(d => setSmpData(Array.isArray(d) ? d : []))
        .catch(() => {})
    doFetch()
    const id = setInterval(doFetch, SMP_REFRESH_MS)
    return () => clearInterval(id)
  }, [])

  // Weather: 15 min
  useEffect(() => {
    const doFetch = () =>
      fetch(OPEN_METEO_URL)
        .then(r => r.json())
        .then(d => { setLiveWeather(d.current ?? null); setLiveWeatherTs(d.current?.time ?? null) })
        .catch(() => {})
    doFetch()
    const id = setInterval(doFetch, WEATHER_REFRESH_MS)
    return () => clearInterval(id)
  }, [])

  const handleForceRefresh = useCallback(async () => {
    setIsRefreshing(true)
    try {
      await Promise.all([
        refresh(),
        fetchSmp().then(d => setSmpData(Array.isArray(d) ? d : [])).catch(() => {}),
      ])
    } finally {
      setIsRefreshing(false)
    }
  }, [refresh])

  const nowStr = new Date().toLocaleString('en-CA', {
    dateStyle: 'short', timeStyle: 'short', timeZone: 'America/Edmonton',
  })

  if (!data && !error) {
    return (
      <div className="app" style={{ justifyContent: 'center', alignItems: 'center' }}>
        <div style={{ color: '#666' }}>Loading…</div>
      </div>
    )
  }

  if (error && !data) {
    return (
      <div className="app" style={{ justifyContent: 'center', alignItems: 'center' }}>
        <div className="status-banner">
          <div className="status-banner-title">Cannot reach API server</div>
          <div className="status-item">
            <span className="status-detail">{error}</span>
            <code className="status-cmd">cd AESO\dashboard && npm run dev</code>
          </div>
        </div>
      </div>
    )
  }

  const {
    status = [], history = [], forecast = [], aesoForecast = [],
    weatherSignals = [], signals = {},
    genHistory = [], intertie = {},
  } = data ?? {}

  const latest     = history.at(-1) ?? {}
  const prevRow    = history.at(-2) ?? {}
  // Gap-fill rows have null ail — use last row with real fundamentals for the grid panel
  const latestFull = [...history].reverse().find(r => r.ail != null) ?? latest
  const curPrice  = latest.price
  const prevPrice = prevRow.price
  const priceDiff = curPrice != null && prevPrice != null ? curPrice - prevPrice : null

  const fcs      = Object.fromEntries((forecast ?? []).map(f => [f.horizonH, f]))
  const fc1      = fcs[1]
  const fc2      = fcs[2]
  const fcTime   = fc1 ? fmtTs(fc1.predictedAt) : null
  const aesoByTs = Object.fromEntries((aesoForecast ?? []).map(f => [f.ts, f.forecastPrice]))
  const aeso1    = fc1 ? aesoByTs[fc1.ts] : null
  const aeso2    = fc2 ? aesoByTs[fc2.ts] : null

  const regime = signals.regime ?? '—'
  const spike  = signals.spikeProbability != null
    ? `${(signals.spikeProbability * 100).toFixed(1)}%`
    : '—'

  const featCheck  = status.find(c => c.id === 'features')
  const isOk       = featCheck?.ok ?? false
  const staleCheck = status.find(c => c.id === 'forecast' && !c.ok)
  const badgeClass = !isOk ? 'badge-red' : staleCheck ? 'badge-orange' : 'badge-green'
  const badgeText  = !isOk ? 'Data stale' : staleCheck ? 'Forecast stale' : 'Live'

  return (
    <div className="app">
      {/* Header */}
      <div className="header">
        <div className="header-title">⚡ <span>AESO</span> Live Dashboard</div>
        <div className="header-right">
          <span>{nowStr} MT</span>
          <span className={`badge ${badgeClass}`}>{badgeText}</span>
          {lastFetch && <span>Updated {fmtTs(lastFetch.toISOString())}</span>}
          <button
            onClick={handleForceRefresh}
            disabled={isRefreshing}
            style={{
              background:    isRefreshing ? '#131328' : '#1a2240',
              border:        '1px solid #42a5f5',
              borderRadius:  6,
              color:         isRefreshing ? '#555' : '#42a5f5',
              cursor:        isRefreshing ? 'not-allowed' : 'pointer',
              fontSize:      12,
              fontFamily:    'inherit',
              padding:       '4px 12px',
              transition:    'all 0.15s',
              letterSpacing: '0.02em',
            }}
          >
            {isRefreshing ? '⟳ Refreshing…' : '⟳ Refresh'}
          </button>
        </div>
      </div>

      <SystemStatus checks={status} />

      {/* Metric bar */}
      <div className="metric-bar">
        <MetricCard
          title="Pool Price"
          value={fmtPrice(curPrice)}
          delta={priceDiff != null ? `${priceDiff > 0 ? '+' : ''}${priceDiff.toFixed(2)} vs prev hr` : null}
          deltaClass={priceDiff > 0 ? 'delta-up' : 'delta-down'}
        />
        <MetricCard
          title={`1h Forecast${fcTime ? ` (pred ${fcTime})` : ''}`}
          value={fc1 ? fmtPrice(fc1.p50) : '— run predict'}
          sub={fc1 ? `P10 $${fc1.p10?.toFixed(0)} - P90 $${fc1.p90?.toFixed(0)} | AESO ${fmtPrice(aeso1)}` : null}
        />
        <MetricCard
          title="2h Forecast"
          value={fc2 ? fmtPrice(fc2.p50) : '—'}
          sub={fc2 ? `P10 $${fc2.p10?.toFixed(0)} - P90 $${fc2.p90?.toFixed(0)} | AESO ${fmtPrice(aeso2)}` : null}
        />
        <MetricCard
          title="Market Regime"
          value={regime}
          sub={signals.regimeTs ? fmtTs(signals.regimeTs) : null}
        />
        <MetricCard
          title="Spike Probability"
          value={spike}
          sub={signals.classifierTs ? fmtTs(signals.classifierTs) : null}
        />
      </div>

      {/* Tab bar */}
      <TabBar active={activeTab} onChange={setActiveTab} />

      {/* ── Overview tab ── */}
      {activeTab === 'overview' && (
        <>
          {/* Price + SMP side by side */}
          <div className="price-smp-grid">
            <div className="card">
              <div className="card-title chart-title-row">
                <span>Pool Price — history + ST model forecast</span>
                <label className="hours-control">
                  Hours
                  <input
                    type="number"
                    min="6"
                    max="168"
                    step="6"
                    value={priceHours}
                    onChange={e => setPriceHours(clampHours(Number(e.target.value)))}
                  />
                </label>
              </div>
              <PriceChart
                history={history}
                forecast={forecast}
                aesoForecast={aesoForecast}
                hours={priceHours}
                onHoursChange={setPriceHours}
              />
            </div>

            <div className="card">
              <div className="card-title chart-title-row">
                <span>SMP — 10-min dispatch price</span>
                <label className="hours-control">
                  Hours
                  <input
                    type="number"
                    min="1"
                    max="48"
                    step="1"
                    value={smpHours}
                    onChange={e => setSmpHours(clampSmpHours(Number(e.target.value)))}
                  />
                </label>
              </div>
              <SmpChart smpData={smpData} hours={smpHours} onHoursChange={setSmpHours} />
            </div>
          </div>

          {/* Bottom grid: gen mix | fundamentals | weather */}
          <div className="bottom-grid">
            <div className="card">
              <div className="card-title">Generation Mix — current</div>
              <GenMixCurrent genHistory={genHistory} />
            </div>

            <div className="card">
              <div className="card-title">Grid Fundamentals</div>
              <div className="kv-table">
                {[
                  ['AIL (Demand)',     fmtMW(latestFull.ail)],
                  ['Supply Cushion',   fmtMW(latestFull.supplyC)],
                  ['Ramp Deficit',     fmtMW(latestFull.rampDef)],
                  ['Load Ramp',        latestFull.loadRamp != null ? `${latestFull.loadRamp > 0 ? '+' : ''}${Math.round(latestFull.loadRamp)} MW/h` : '—'],
                  ['Wind Penetration', fmtPct(latestFull.windPct)],
                  ['Gas Share',        fmtPct(latestFull.gasPct)],
                ].map(([label, value]) => (
                  <div key={label} className="kv-row">
                    <span className="kv-label">{label}</span>
                    <span className="kv-value">{value}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <div className="card-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                <span>Live Weather</span>
                {liveWeatherTs && (
                  <span style={{ fontSize: 10, color: '#555', fontWeight: 400 }}>
                    {String(liveWeatherTs).slice(11, 16)} MT
                  </span>
                )}
              </div>
              <WeatherSignals signals={weatherSignals} live={liveWeather} />
            </div>
          </div>
        </>
      )}

      {/* ── Intertie tab ── */}
      {activeTab === 'intertie' && (
        <div className="card">
          <div className="card-title">Interconnection Map — current actual flows</div>
          <IntertieMapV2 current={intertie.current} />
        </div>
      )}

      {/* Footer */}
      <div className="footer">
        Dashboard every {REFRESH_MS / 1000}s &nbsp;·&nbsp;
        SMP every {SMP_REFRESH_MS / 60_000}min &nbsp;·&nbsp;
        Weather every {WEATHER_REFRESH_MS / 60_000}min &nbsp;·&nbsp;
        ST model: XGBoost quantile (P10/P50/P90) &nbsp;·&nbsp;
        All times Mountain
      </div>
    </div>
  )
}
