/* F1 Pit Wall Intelligence — light / dark theme toggle (homepage and dashboard).
 * Loaded in <head> so the saved theme is applied before the page paints (no dark flash in light mode).
 * The choice is stored per browser in localStorage ("pitwall.theme"); default is dark.
 */
(function () {
  "use strict";
  const KEY = "pitwall.theme";
  const root = document.documentElement;
  let saved = null;
  try { saved = localStorage.getItem(KEY); } catch (_) { /* storage blocked */ }
  root.dataset.theme = saved === "light" ? "light" : "dark";

  window.THEME = {
    isLight: () => root.dataset.theme === "light",
    set(t) {
      root.dataset.theme = t;
      try { localStorage.setItem(KEY, t); } catch (_) { /* ignore */ }
      document.querySelectorAll(".theme-btn").forEach(paint);
      window.dispatchEvent(new CustomEvent("themechange", { detail: t }));
    },
    toggle() { this.set(this.isLight() ? "dark" : "light"); },
  };

  function paint(b) {
    const light = window.THEME.isLight();
    b.textContent = light ? "☾" : "☀";
    b.title = light ? "Switch to dark mode" : "Switch to light mode";
    b.setAttribute("aria-label", b.title);
    b.setAttribute("aria-pressed", String(light));
  }

  document.addEventListener("DOMContentLoaded", () => {
    const host = document.querySelector(".hdr-tools") || document.querySelector(".lp-nav");
    if (!host) return;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "theme-btn" + (host.classList.contains("hdr-tools") ? " icon-btn" : "");
    b.onclick = () => window.THEME.toggle();
    paint(b);
    host.prepend(b);
  });
})();
