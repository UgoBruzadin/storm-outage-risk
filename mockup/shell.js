// MOCKUP of the redesigned site: one top bar and one footer for every page, so the nav can't drift between pages.
// Load it as the first thing in <body>: it writes the bar in place, before the page's own scripts look for it.
"use strict";
(() => {
  const pages = [
    ["index.html", "Live"],
    ["track-record.html", "Track record"],
    ["replays.html", "Storm replays"],
    ["how-it-works.html", "How it works"],
    ["about.html", "About"],
  ];
  const here = location.pathname.split("/").pop() || "index.html";
  const nav = pages.map(([href, label]) =>
    `<a href="${href}"${href === here ? ' aria-current="page"' : ""}>${label}</a>`).join("");
  document.currentScript.insertAdjacentHTML("afterend", `
    <div class="mock-ribbon">Mockup: structure and navigation only. Placeholder blocks are dashed; the live map is real.</div>
    <header class="bar">
      <a class="home" href="index.html">⚡ Storm Outage Risk</a>
      <nav>${nav}</nav>
      <button class="theme" type="button" aria-label="Switch light or dark mode"></button>
    </header>`);

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelector("main")?.insertAdjacentHTML("beforeend", `
      <footer class="site-foot">
        <div><b>⚡ Storm Outage Risk</b><br>Built by Ugo Bruzadin Nunes, data scientist ·
          <a href="about.html">About</a></div>
        <div><a href="https://github.com/UgoBruzadin/storm-outage-risk">Code</a> ·
          <a href="https://huggingface.co/datasets/UgoNunes/storm-outage-live">Every forecast</a> ·
          <a href="../site/writeup/">Write-up</a></div>
        ${document.querySelector(".disclaimer") ? "" :
          `<div class="note">Experimental research forecast. Not from your utility or the National Weather Service.</div>`}
      </footer>`);
    const b = document.querySelector(".theme");
    const dark = () => (document.documentElement.dataset.theme ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
    const paint = () => { b.textContent = dark() ? "☀" : "☾"; };
    b.onclick = () => {
      document.documentElement.dataset.theme = dark() ? "light" : "dark";
      try { localStorage.setItem("theme", document.documentElement.dataset.theme); } catch (e) { /* private window */ }
      paint();
    };
    paint();
  });
})();
