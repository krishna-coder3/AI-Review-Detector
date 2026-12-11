// Analytics charts (Chart.js). Data comes from <script id="chart-data"> rendered by Flask.
(function () {
  const el = document.getElementById("chart-data");
  if (!el || typeof Chart === "undefined") return;
  const d = JSON.parse(el.textContent);
  const COLORS = ["#667eea", "#764ba2", "#f6a623", "#16a34a", "#dc2626", "#0ea5e9"];
  const SENT = { positive: "#16a34a", negative: "#dc2626", neutral: "#f59e0b" };
  const base = { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } };
  const axes = { y: { beginAtZero: true, ticks: { precision: 0 } } };

  function draw(id, hasData, config) {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    if (!hasData) { canvas.parentElement.innerHTML = '<div class="chart-empty">No data yet</div>'; return; }
    new Chart(canvas, config);
  }

  draw("chKinds", d.kinds.values.length, {
    type: "doughnut",
    data: { labels: d.kinds.labels, datasets: [{ data: d.kinds.values, backgroundColor: COLORS }] },
    options: base });

  draw("chDays", d.days.values.length, {
    type: "bar",
    data: { labels: d.days.labels, datasets: [{ label: "Checks", data: d.days.values, backgroundColor: "#667eea", borderRadius: 6 }] },
    options: { ...base, plugins: { legend: { display: false } }, scales: axes } });

  draw("chTrust", d.trust.length, {
    type: "line",
    data: { labels: d.trust.map((_, i) => i + 1), datasets: [{ label: "Trust score", data: d.trust, borderColor: "#764ba2",
            backgroundColor: "rgba(118,75,162,.15)", fill: true, tension: .3 }] },
    options: { ...base, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 100 } } } });

  draw("chSent", d.sentiment.values.length, {
    type: "pie",
    data: { labels: d.sentiment.labels, datasets: [{ data: d.sentiment.values,
            backgroundColor: d.sentiment.labels.map(l => SENT[l] || "#94a3b8") }] },
    options: base });
})();
