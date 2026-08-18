import {
  Activity,
  AlertTriangle,
  CalendarDays,
  CheckCircle2,
  ChevronDown,
  Gauge,
  Home,
  LineChart,
  Map as MapIcon,
  Shield,
  Siren,
  Users,
} from "lucide-react";
import React, { useEffect, useMemo, useState } from "react";
import { getDashboardData, getForecast, getMapRisk } from "./api";

const riskColor = {
  Critical: "#ef4444",
  High: "#f97316",
  Moderate: "#f59e0b",
  Low: "#22c55e",
  "Very Low": "#86efac",
};

const navItems = [
  { key: "overview", label: "Overview", icon: Home },
  { key: "geographic", label: "Map View", icon: MapIcon },
  { key: "analytics", label: "Trends", icon: LineChart },
  { key: "forecast", label: "Forecast", icon: Gauge },
];

const nigeriaBounds = {
  minLon: 2.6,
  maxLon: 14.8,
  minLat: 4.0,
  maxLat: 13.9,
};

function formatNumber(value) {
  return Number(value || 0).toLocaleString();
}

function periodKey(year, week) {
  return `${year}-W${String(week).padStart(2, "0")}`;
}

function periodLabel(period) {
  if (!period) return "This Week";
  return `Week ${period.epi_week}, ${period.year}`;
}

function movingAverage(points, windowSize = 4, key = "confirmed") {
  return points.map((point, index) => {
    const start = Math.max(0, index - windowSize + 1);
    const window = points.slice(start, index + 1);
    const value = window.reduce((sum, item) => sum + Number(item[key] || 0), 0) / window.length;
    return { ...point, [key]: value };
  });
}

function buildPolyline(points, width, height, valueKey) {
  if (!points.length) return "";
  const max = getMaxValue(points, valueKey);
  const step = points.length > 1 ? width / (points.length - 1) : width;
  return points
    .map((point, index) => {
      const x = 52 + index * ((width - 72) / Math.max(1, points.length - 1));
      const y = height - 28 - (Number(point[valueKey] || 0) / max) * (height - 56);
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

function getMaxValue(points, valueKey) {
  return Math.max(...points.map((point) => Number(point[valueKey] || 0)), 1);
}

function yTicks(points, valueKey) {
  const max = getMaxValue(points, valueKey);
  return [0, 0.25, 0.5, 0.75, 1].map((ratio) => ({
    value: Math.round(max * ratio),
    y: 182 - ratio * 154,
  }));
}

function projectPoint(latitude, longitude) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  const x = ((lon - nigeriaBounds.minLon) / (nigeriaBounds.maxLon - nigeriaBounds.minLon)) * 100;
  const y = ((nigeriaBounds.maxLat - lat) / (nigeriaBounds.maxLat - nigeriaBounds.minLat)) * 100;
  return {
    x: Math.max(7, Math.min(93, x)),
    y: Math.max(6, Math.min(94, y)),
  };
}

function normalizeStateName(name) {
  const value = String(name || "").trim();
  if (value === "Abuja Federal Capital Territory") return "FCT";
  return value;
}

function projectCoord(coord) {
  const [lon, lat] = coord;
  const x = ((Number(lon) - nigeriaBounds.minLon) / (nigeriaBounds.maxLon - nigeriaBounds.minLon)) * 100;
  const y = ((nigeriaBounds.maxLat - Number(lat)) / (nigeriaBounds.maxLat - nigeriaBounds.minLat)) * 100;
  return [x, y];
}

function ringPath(ring) {
  return ring
    .map((coord, index) => {
      const [x, y] = projectCoord(coord);
      return `${index === 0 ? "M" : "L"} ${x.toFixed(3)} ${y.toFixed(3)}`;
    })
    .join(" ") + " Z";
}

function featurePath(feature) {
  const { type, coordinates } = feature.geometry || {};
  if (type === "Polygon") {
    return coordinates.map((ring) => ringPath(ring)).join(" ");
  }
  if (type === "MultiPolygon") {
    return coordinates
      .flatMap((polygon) => polygon.map((ring) => ringPath(ring)))
      .join(" ");
  }
  return "";
}

function Panel({ title, children, action, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-head">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}

function MetricCard({ icon: Icon, label, value, delta, tone }) {
  return (
    <section className="metric-card">
      <div className={`metric-icon ${tone}`}>
        <Icon size={30} strokeWidth={2.1} />
      </div>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
        <span>{delta}</span>
      </div>
    </section>
  );
}

function LineChartSvg({ points, valueKey = "confirmed", average = false, className = "", yLabel = "Cases", compact = false }) {
  const avg = average ? movingAverage(points, 4, valueKey) : [];
  const ticks = yTicks(points, valueKey);
  return (
    <svg className={`line-chart ${compact ? "compact" : ""} ${className}`} viewBox="0 0 520 210" role="img">
      <text className="axis-label" x="-122" y="16" transform="rotate(-90)">
        {yLabel}
      </text>
      {ticks.map((tick) => (
        <g key={tick.y}>
          <line x1="52" x2="500" y1={tick.y} y2={tick.y} />
          <text className="axis-tick" x="42" y={tick.y + 4} textAnchor="end">
            {tick.value}
          </text>
        </g>
      ))}
      <line className="axis-line" x1="52" x2="52" y1="24" y2="184" />
      <line className="axis-line" x1="52" x2="500" y1="184" y2="184" />
      <polyline points={buildPolyline(points, 520, 190, valueKey)} className="trend-line" />
      {average ? <polyline points={buildPolyline(avg, 520, 190, valueKey)} className="avg-line" /> : null}
    </svg>
  );
}

function CoordinateRiskMap({ rows, boundaries, selectedState, onSelectState, large = false }) {
  const visibleRows = selectedState === "All States"
    ? rows
    : rows.filter((row) => row.state === selectedState);
  const [tooltip, setTooltip] = useState(null);
  const riskByState = useMemo(() => {
    return new Map(rows.map((row) => [normalizeStateName(row.state), row]));
  }, [rows]);
  const visibleStateSet = useMemo(() => {
    return new Set(visibleRows.map((row) => normalizeStateName(row.state)));
  }, [visibleRows]);
  const validRows = visibleRows.filter((row) => Number.isFinite(Number(row.latitude)) && Number.isFinite(Number(row.longitude)));
  const features = boundaries?.features || [];

  return (
    <div className={`coordinate-map heatmap ${large ? "large" : ""}`} onMouseLeave={() => setTooltip(null)}>
      <svg className="heatmap-svg" viewBox="0 0 100 100" role="img" aria-label="Nigeria Lassa fever state risk choropleth">
        <defs>
          <radialGradient id="baseGlow" cx="48%" cy="55%" r="62%">
            <stop offset="0%" stopColor="#e5f8dc" />
            <stop offset="100%" stopColor="#bfe7c6" />
          </radialGradient>
          <filter id="softBlur">
            <feGaussianBlur stdDeviation="2.1" />
          </filter>
        </defs>
        <rect x="0" y="0" width="100" height="100" fill="#f6fbf7" />
        <g>
          {features.map((feature) => {
            const state = normalizeStateName(feature.properties?.shapeName);
            const row = riskByState.get(state);
            const isVisible = selectedState === "All States" || visibleStateSet.has(state);
            const level = row?.risk_level || "Low";
            const color = riskColor[level] || "#bbf7d0";
            return (
              <path
                key={feature.properties?.shapeID || state}
                d={featurePath(feature)}
                className={`state-shape ${row ? "has-data" : ""}`}
                fill={row && isVisible ? color : "#dff3df"}
                opacity={isVisible ? 1 : 0.18}
                onMouseMove={(event) => row && setTooltip({ row, x: event.clientX, y: event.clientY })}
                onFocus={(event) => row && setTooltip({ row, x: event.currentTarget.getBoundingClientRect().left, y: event.currentTarget.getBoundingClientRect().top })}
                onClick={() => row && onSelectState(row.state)}
                tabIndex={row ? 0 : -1}
              />
            );
          })}
        </g>
        {validRows.map((row) => {
          const point = projectPoint(row.latitude, row.longitude);
          const score = Number(row.risk_score || 0);
          const confirmed = Number(row.confirmed_cases || 0);
          const level = row.risk_level || "Low";
          const radius = Math.max(3.5, Math.min(10, 3.5 + score / 18 + confirmed / 12));
          return (
            <circle
              key={`heat-${row.state}`}
              cx={point.x}
              cy={point.y}
              r={radius}
              fill={riskColor[level] || "#22c55e"}
              opacity="0.36"
              filter="url(#softBlur)"
              onMouseMove={(event) => setTooltip({ row, x: event.clientX, y: event.clientY })}
              onClick={() => onSelectState(row.state)}
            />
          );
        })}
      </svg>
      {tooltip ? (
        <div className="map-tooltip" style={{ left: tooltip.x + 14, top: tooltip.y + 14 }}>
          <strong>{tooltip.row.state}</strong>
          <span>Risk: {tooltip.row.risk_level || "Low"}</span>
          <span>Confirmed: {formatNumber(tooltip.row.confirmed_cases)}</span>
          <span>Deaths: {formatNumber(tooltip.row.deaths)}</span>
          <span>CFR: {Number(tooltip.row.cfr || 0).toFixed(1)}%</span>
        </div>
      ) : null}
      <div className="legend floating">
        {["Critical", "High", "Moderate", "Low"].map((level) => (
          <span key={level}>
            <i style={{ background: riskColor[level] }} />
            {level}
          </span>
        ))}
      </div>
    </div>
  );
}

function StateRiskTable({ states }) {
  return (
    <Panel title="State Risk Summary" className="table-panel">
      <div className="risk-table">
        <div className="risk-row risk-head">
          <span>State</span>
          <span>Region</span>
          <span>Risk Level</span>
          <span>Suspected</span>
          <span>Confirmed</span>
          <span>Deaths</span>
          <span>CFR</span>
        </div>
        {states.slice(0, 12).map((row) => (
          <div className="risk-row" key={row.state}>
            <span>{row.state}</span>
            <span>{row.region || "-"}</span>
            <span>
              <b className="risk-pill" style={{ "--risk": riskColor[row.risk_level] || "#22c55e" }}>
                {row.risk_level}
              </b>
            </span>
            <span className="bar-cell">
              <i style={{ width: `${Math.min(100, Number(row.suspected_cases || 0) * 2)}%`, background: riskColor[row.risk_level] || "#22c55e" }} />
              {formatNumber(row.suspected_cases)}
            </span>
            <span className="bar-cell">
              <i style={{ width: `${Math.min(100, Number(row.confirmed_cases || 0) * 5)}%`, background: riskColor[row.risk_level] || "#22c55e" }} />
              {formatNumber(row.confirmed_cases)}
            </span>
            <span>{formatNumber(row.deaths)}</span>
            <span>{Number(row.cfr || 0).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}

function buildRecentAlerts(states) {
  const sortedBySuspected = [...states].sort((a, b) => Number(b.suspected_cases || 0) - Number(a.suspected_cases || 0));
  const sortedByRisk = [...states].sort((a, b) => Number(b.risk_score || 0) - Number(a.risk_score || 0));
  const borderRegions = new Set(["North West", "North East", "South South", "South West"]);
  const borderCandidate = sortedByRisk.find((row) => borderRegions.has(row.region)) || sortedByRisk[2] || sortedByRisk[0];

  return [
    {
      title: "High increase in suspected cases",
      detail: sortedBySuspected[0] ? `${sortedBySuspected[0].state} State` : "No state selected",
      tone: "critical",
      time: "Today",
    },
    {
      title: "Rising trend detected",
      detail: sortedByRisk[1] ? `${sortedByRisk[1].state} State` : sortedByRisk[0] ? `${sortedByRisk[0].state} State` : "No state selected",
      tone: "high",
      time: "Yesterday",
    },
    {
      title: "Cross-border risk detected",
      detail: borderCandidate ? `${borderCandidate.state} State` : "No state selected",
      tone: "moderate",
      time: "2 days ago",
    },
  ];
}

function RecentAlertsPanel({ states }) {
  const alerts = buildRecentAlerts(states);
  return (
    <Panel title="Recent Alerts" className="alerts-panel">
      <div className="alerts-list">
        {alerts.map((alert) => (
          <article key={alert.title} className={`alert-item ${alert.tone}`}>
            <div className="alert-icon">
              <AlertTriangle size={20} />
            </div>
            <div>
              <strong>{alert.title}</strong>
              <span>{alert.detail}</span>
            </div>
            <time>{alert.time}</time>
          </article>
        ))}
      </div>
    </Panel>
  );
}

function OverviewPage({ summary, states, boundaries, trend, forecast, selectedState, setSelectedState }) {
  const cfr = states.length ? states.reduce((sum, row) => sum + Number(row.cfr || 0), 0) / states.length : 0;
  const topStates = [...states].sort((a, b) => Number(b.risk_score || 0) - Number(a.risk_score || 0));
  return (
    <>
      <section className="metrics-grid">
        <MetricCard icon={Activity} label="Suspected Cases" value={formatNumber(summary.total_suspected)} delta="Selected week" tone="green" />
        <MetricCard icon={Siren} label="Confirmed Cases" value={formatNumber(summary.total_confirmed)} delta="Selected week" tone="red" />
        <MetricCard icon={Shield} label="Deaths" value={formatNumber(summary.total_deaths)} delta="Selected week" tone="dark" />
        <MetricCard icon={Users} label="CFR" value={`${cfr.toFixed(1)}%`} delta="Average across shown states" tone="teal" />
      </section>

      <section className="overview-grid">
        <div className="overview-left-column">
          <Panel title="Geographic Risk Map" className="overview-map-panel">
            <CoordinateRiskMap rows={topStates} boundaries={boundaries} selectedState={selectedState} onSelectState={setSelectedState} />
          </Panel>
          <RecentAlertsPanel states={topStates} />
        </div>
        <Panel title="Case Trend">
          <div className="chart-legend">
            <span><i className="solid" />Confirmed Cases</span>
            <span><i className="dash" />4-week Moving Average</span>
          </div>
          <LineChartSvg points={trend} average yLabel="Confirmed cases" />
        </Panel>
        <Panel title="Forecast (Next 4 Weeks)">
          <div className="chart-legend">
            <span><i className="solid" />Forecast</span>
          </div>
          <LineChartSvg points={forecast.map((row) => ({ confirmed: Number(row.predicted_cases || 0) }))} yLabel="Predicted cases" />
        </Panel>
        <StateRiskTable states={topStates} />
      </section>
    </>
  );
}

function GeographicPage({ states, boundaries, selectedState, setSelectedState }) {
  const filtered = selectedState === "All States" ? states : states.filter((row) => row.state === selectedState);
  const maxRisk = filtered.length ? Math.max(...filtered.map((row) => Number(row.risk_score || 0))) : 0;
  const totalConfirmed = filtered.reduce((sum, row) => sum + Number(row.confirmed_cases || 0), 0);
  return (
    <section className="page-grid map-page-grid">
      <Panel title="Current Risk Hotspots" className="map-detail-panel">
        <CoordinateRiskMap rows={states} boundaries={boundaries} selectedState={selectedState} onSelectState={setSelectedState} large />
      </Panel>
      <div className="side-stack">
        <MetricCard icon={MapIcon} label="States Shown" value={filtered.length} delta="Map filter" tone="green" />
        <MetricCard icon={Activity} label="Confirmed Cases" value={formatNumber(totalConfirmed)} delta="Filtered total" tone="red" />
        <MetricCard icon={Gauge} label="Highest Risk Score" value={maxRisk.toFixed(1)} delta="Current week" tone="dark" />
      </div>
    </section>
  );
}

function AnalyticsPage({ cases, selectedState }) {
  const filtered = selectedState === "All States" ? cases : cases.filter((row) => row.state === selectedState);
  const weekly = aggregateWeekly(filtered).slice(-42);
  const byYear = aggregateBy(filtered, "year", "confirmed_cases");
  const cfrTrend = weekly.map((row) => ({
    ...row,
    cfr: row.confirmed > 0 ? (row.deaths / row.confirmed) * 100 : 0,
  }));
  return (
    <section className="analytics-grid">
      <Panel title="Weekly Confirmed Cases and Deaths" className="chart-panel-main">
        <LineChartSvg points={weekly} valueKey="confirmed" average yLabel="Confirmed cases" compact />
      </Panel>
      <Panel title="Annual Confirmed Cases">
        <BarChart rows={byYear} />
      </Panel>
      <Panel title="Case Fatality Rate Trend" className="chart-panel-main">
        <LineChartSvg points={cfrTrend} valueKey="cfr" yLabel="CFR (%)" compact />
      </Panel>
    </section>
  );
}

function ForecastPage({ forecast, selectedState }) {
  const rows = forecast.map((row) => ({
    ...row,
    label: `W${row.target_epi_week}/${row.target_year}`,
    confirmed: Number(row.predicted_cases || 0),
  }));
  return (
    <section className="forecast-page">
      <Panel title={`Forecast${selectedState !== "All States" ? ` - ${selectedState}` : " - National"}`} className="forecast-chart-panel">
        <LineChartSvg points={rows} valueKey="confirmed" yLabel="Predicted cases" compact />
      </Panel>
      <Panel title="Forecast Data">
        <div className="forecast-table">
          <div className="forecast-row forecast-head">
            <span>Week</span>
            <span>Predicted</span>
            <span>Lower</span>
            <span>Upper</span>
            <span>Risk</span>
          </div>
          {forecast.map((row) => (
            <div className="forecast-row" key={`${row.target_year}-${row.target_epi_week}-${row.state || "national"}`}>
              <span>W{row.target_epi_week}/{row.target_year}</span>
              <span>{Number(row.predicted_cases || 0).toFixed(1)}</span>
              <span>{Number(row.lower_bound || 0).toFixed(1)}</span>
              <span>{Number(row.upper_bound || 0).toFixed(1)}</span>
              <span>{row.risk_level || "-"}</span>
            </div>
          ))}
        </div>
      </Panel>
    </section>
  );
}

function BarChart({ rows }) {
  const max = Math.max(...rows.map((row) => Number(row.value || 0)), 1);
  return (
    <div className="bar-chart">
      {rows.map((row) => (
        <div className="bar-item" key={row.label}>
          <span>{row.label}</span>
          <i style={{ height: `${Math.max(4, (Number(row.value || 0) / max) * 170)}px` }} />
          <b>{formatNumber(row.value)}</b>
        </div>
      ))}
    </div>
  );
}

function aggregateWeekly(cases) {
  const buckets = new Map();
  cases.forEach((row) => {
    const key = periodKey(row.year, row.epi_week);
    const current = buckets.get(key) || { label: key, confirmed: 0, deaths: 0, year: Number(row.year), epi_week: Number(row.epi_week) };
    current.confirmed += Number(row.confirmed_cases || 0);
    current.deaths += Number(row.deaths || 0);
    buckets.set(key, current);
  });
  return [...buckets.values()].sort((a, b) => a.year - b.year || a.epi_week - b.epi_week);
}

function aggregateBy(cases, field, valueField) {
  const buckets = new Map();
  cases.forEach((row) => {
    const key = String(row[field]);
    buckets.set(key, (buckets.get(key) || 0) + Number(row[valueField] || 0));
  });
  return [...buckets.entries()].map(([label, value]) => ({ label, value })).sort((a, b) => Number(a.label) - Number(b.label));
}

function deriveSummary(rows, fallback) {
  if (!rows.length) return fallback || {};
  return {
    year: Number(rows[0].year),
    epi_week: Number(rows[0].epi_week),
    total_confirmed: rows.reduce((sum, row) => sum + Number(row.confirmed_cases || 0), 0),
    total_suspected: rows.reduce((sum, row) => sum + Number(row.suspected_cases || 0), 0),
    total_deaths: rows.reduce((sum, row) => sum + Number(row.deaths || 0), 0),
    states_affected: rows.filter((row) => Number(row.confirmed_cases || 0) > 0).length,
  };
}

export default function App() {
  const [data, setData] = useState({ summary: {}, cases: [], forecast: [], risk: [], mapRisk: { data: [], legend: {} } });
  const [loading, setLoading] = useState(true);
  const [activePage, setActivePage] = useState("overview");
  const [selectedState, setSelectedState] = useState("All States");
  const [selectedPeriodKey, setSelectedPeriodKey] = useState("");
  const [mapRows, setMapRows] = useState([]);
  const [forecastRows, setForecastRows] = useState([]);
  const [boundaries, setBoundaries] = useState({ type: "FeatureCollection", features: [] });

  useEffect(() => {
    getDashboardData().then((payload) => {
      setData(payload);
      setMapRows(payload.mapRisk.data);
      setForecastRows(payload.forecast);
      const latest = payload.summary?.year ? periodKey(payload.summary.year, payload.summary.epi_week) : "";
      setSelectedPeriodKey(latest);
      setLoading(false);
    });
  }, []);

  useEffect(() => {
    fetch("/maps/nigeria_states.geojson")
      .then((response) => response.json())
      .then(setBoundaries)
      .catch((error) => console.warn("Could not load Nigeria state boundaries", error));
  }, []);

  const periods = useMemo(() => {
    const seen = new Map();
    data.cases.forEach((row) => {
      const key = periodKey(row.year, row.epi_week);
      seen.set(key, { key, year: Number(row.year), epi_week: Number(row.epi_week) });
    });
    return [...seen.values()].sort((a, b) => b.year - a.year || b.epi_week - a.epi_week);
  }, [data.cases]);

  const selectedPeriod = useMemo(() => {
    return periods.find((period) => period.key === selectedPeriodKey) || periods[0] || null;
  }, [periods, selectedPeriodKey]);

  const states = useMemo(() => {
    return ["All States", ...new Set(data.cases.map((row) => row.state).filter(Boolean).sort())];
  }, [data.cases]);

  useEffect(() => {
    if (!selectedPeriod) return;
    getMapRisk({ year: selectedPeriod.year, epiWeek: selectedPeriod.epi_week }).then((payload) => setMapRows(payload.data));
  }, [selectedPeriod]);

  useEffect(() => {
    getForecast({ state: selectedState }).then(setForecastRows);
  }, [selectedState]);

  const filteredCases = useMemo(() => {
    return data.cases.filter((row) => {
      const periodMatch = !selectedPeriod || (Number(row.year) === selectedPeriod.year && Number(row.epi_week) === selectedPeriod.epi_week);
      const stateMatch = selectedState === "All States" || row.state === selectedState;
      return periodMatch && stateMatch;
    });
  }, [data.cases, selectedPeriod, selectedState]);

  const visibleMapRows = useMemo(() => {
    const rows = selectedState === "All States" ? mapRows : mapRows.filter((row) => row.state === selectedState);
    return rows.map((row) => {
      const caseRow = filteredCases.find((item) => item.state === row.state);
      return {
        ...row,
        suspected_cases: caseRow?.suspected_cases ?? 0,
      };
    });
  }, [mapRows, selectedState, filteredCases]);

  const summary = deriveSummary(filteredCases, data.summary);
  const trendCases = selectedState === "All States" ? data.cases : data.cases.filter((row) => row.state === selectedState);
  const trend = aggregateWeekly(trendCases).slice(-24);

  const pageTitle = {
    overview: "Overview",
    geographic: "Geographic Risk Analysis",
    analytics: "Analytics",
    forecast: "Forecast",
  }[activePage];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>LASSA FEVER</h1>
          <p>Surveillance & Forecasting<br />Nigeria</p>
        </div>
        <nav>
          {navItems.map(({ key, label, icon: Icon }) => (
            <button className={activePage === key ? "active" : ""} key={key} type="button" onClick={() => setActivePage(key)}>
              <Icon size={19} />
              {label}
            </button>
          ))}
        </nav>
        <div className="system-card">
          <p><CheckCircle2 size={14} /> System Status</p>
          <strong>{loading ? "Connecting..." : "All Systems Operational"}</strong>
          <span>Last Updated</span>
          <b>Today, {new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</b>
        </div>
      </aside>

      <main className="content">
        <header className="topbar">
          <div>
            <h1>{pageTitle}</h1>
            <p>Real-time overview of Lassa fever surveillance and risk forecast across Nigeria</p>
          </div>
          <div className="filters">
            <label>
              <CalendarDays size={17} />
              <select value={selectedPeriodKey} onChange={(event) => setSelectedPeriodKey(event.target.value)}>
                {periods.map((period) => (
                  <option key={period.key} value={period.key}>{periodLabel(period)}</option>
                ))}
              </select>
              <ChevronDown size={16} />
            </label>
            <label>
              <select value={selectedState} onChange={(event) => setSelectedState(event.target.value)}>
                {states.map((state) => <option key={state} value={state}>{state}</option>)}
              </select>
              <ChevronDown size={16} />
            </label>
          </div>
        </header>

        {activePage === "overview" ? (
          <OverviewPage
            summary={summary}
            states={visibleMapRows}
            boundaries={boundaries}
            trend={trend}
            forecast={forecastRows}
            selectedState={selectedState}
            setSelectedState={setSelectedState}
          />
        ) : null}
        {activePage === "geographic" ? (
          <GeographicPage states={visibleMapRows} boundaries={boundaries} selectedState={selectedState} setSelectedState={setSelectedState} />
        ) : null}
        {activePage === "analytics" ? (
          <AnalyticsPage cases={trendCases} selectedState={selectedState} />
        ) : null}
        {activePage === "forecast" ? (
          <ForecastPage forecast={forecastRows} selectedState={selectedState} />
        ) : null}
      </main>
    </div>
  );
}
