/* Shared settings, stored only in this browser (localStorage). */
window.NeumannSettings = {
  DEFAULT_TEMP: 0.5,
  getTemp() { const v = parseFloat(localStorage.getItem("neumann-temp")); return isNaN(v) ? this.DEFAULT_TEMP : Math.min(1.2, Math.max(0, v)); },
  setTemp(v) { localStorage.setItem("neumann-temp", String(v)); },
  resetTemp() { localStorage.removeItem("neumann-temp"); }
};
