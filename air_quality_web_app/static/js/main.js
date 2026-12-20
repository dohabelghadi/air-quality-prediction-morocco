(function () {
  const themeToggle = document.getElementById("themeToggle");
  if (themeToggle) {
    themeToggle.addEventListener("click", function () {
      document.body.classList.toggle("low-glow");
      localStorage.setItem("airsense_low_glow", document.body.classList.contains("low-glow") ? "1" : "0");
    });

    if (localStorage.getItem("airsense_low_glow") === "1") {
      document.body.classList.add("low-glow");
    }
  }

  function parseData(value) {
    try {
      return JSON.parse(value || "[]");
    } catch (e) {
      return [];
    }
  }

  function buildCharts() {
    document.querySelectorAll("canvas[data-chart]").forEach(canvas => {
      const labels = parseData(canvas.dataset.labels);
      const values = parseData(canvas.dataset.values).map(Number);
      const chart = document.createElement("div");
      chart.className = "offline-bars";
      const max = Math.max(1, ...values.filter(Number.isFinite));
      labels.forEach((label, i) => {
        const row = document.createElement("div"), name = document.createElement("span"), bar = document.createElement("div"), fill = document.createElement("i"), value = document.createElement("strong");
        name.textContent = label; fill.style.width = Math.max(0, values[i]/max*100) + "%";
        bar.append(fill); value.textContent = Number.isFinite(values[i]) ? values[i].toFixed(2) : "—";
        row.append(name,bar,value); chart.append(row);
      }); canvas.replaceWith(chart);
    });
  }
  buildCharts();
})();
