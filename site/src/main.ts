import "@fontsource/space-grotesk/latin-400.css";
import "@fontsource/space-grotesk/latin-500.css";
import "@fontsource/space-mono/latin-400.css";
import "@fontsource/space-mono/latin-700.css";
import "./style.css";

// The replayer loads only when its section comes near the viewport.
const app = document.getElementById("app");
if (app) {
  let started = false;
  const start = () => {
    if (started) return;
    started = true;
    import("./replayer").then((m) => m.mount(app)).catch(() => {
      app.innerHTML = '<p class="empty">The replays did not load. Reload the page to try again.</p>';
    });
  };
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); start(); } }, { rootMargin: "300px" });
    io.observe(app);
  } else start();
  if (location.hash === "#try") start();
}
