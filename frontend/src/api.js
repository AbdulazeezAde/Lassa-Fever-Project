const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function request(path, fallback) {
  try {
    const response = await fetch(`${API_BASE_URL}${path}`);
    if (!response.ok) throw new Error(`Request failed: ${response.status}`);
    return await response.json();
  } catch (error) {
    console.warn(error);
    return fallback;
  }
}

function query(params) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "" && value !== "All States") {
      search.set(key, value);
    }
  });
  const text = search.toString();
  return text ? `?${text}` : "";
}

export async function getMapRisk({ year, epiWeek } = {}) {
  const payload = await request(
    `/maps/risk-choropleth${query({ year, epi_week: epiWeek })}`,
    { data: [], legend: {} }
  );
  return {
    data: Array.isArray(payload.data) ? payload.data : [],
    legend: payload.legend && typeof payload.legend === "object" ? payload.legend : {},
  };
}

export async function getForecast({ state, modelName = "random_forest", period = "4w" } = {}) {
  const payload = await request(
    `/forecast/${query({ model_name: modelName, forecast_period: period, state })}`,
    []
  );
  return Array.isArray(payload) ? payload : [];
}

export async function getDashboardData() {
  const [summary, cases, forecast, risk, mapRisk] = await Promise.all([
    request("/cases/summary", {}),
    request("/cases/", []),
    getForecast(),
    request("/risk/", []),
    getMapRisk(),
  ]);

  return {
    summary: summary && typeof summary === "object" && !Array.isArray(summary) ? summary : {},
    cases: Array.isArray(cases) ? cases : [],
    forecast: Array.isArray(forecast) ? forecast : [],
    risk: Array.isArray(risk) ? risk : [],
    mapRisk,
  };
}
