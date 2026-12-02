/* Shared settings, stored only in this browser (localStorage). */
window.NeumannSettings = {
  DEFAULT_TEMP: 0.5,
  getTemp() { const v = parseFloat(localStorage.getItem("neumann-temp")); return isNaN(v) ? this.DEFAULT_TEMP : Math.min(1.2, Math.max(0, v)); },
  setTemp(v) { localStorage.setItem("neumann-temp", String(v)); },
  resetTemp() { localStorage.removeItem("neumann-temp"); },
  /* Off by default: a 30M model copies its own earlier replies, so one odd answer would poison the next ones. */
  getMemory() { return localStorage.getItem("neumann-memory") === "1"; },
  setMemory(on) { localStorage.setItem("neumann-memory", on ? "1" : "0"); }
};
