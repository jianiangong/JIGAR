"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const menu = $("menu"), nav = $("nav");
  function openMenu(open) {
    nav.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
  }
  menu.onclick = () => openMenu(!nav.classList.contains("open"));
  document.addEventListener("click", e => { if (!menu.contains(e.target)) openMenu(false); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && nav.classList.contains("open")) {
      openMenu(false);
      menu.focus();
    }
  });
  const sections = [...nav.querySelectorAll("a")];
  sections.splice(1, 0, document.querySelector(".topbar .gallery"));
  function markSection() {
    const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
    const active = bottom ? sections.at(-1) : sections.filter(link => $(link.hash.slice(1)).getBoundingClientRect().top <= 110).pop();
    sections.forEach(link => {
      if (link === active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  addEventListener("scroll", markSection, {passive:true});
  addEventListener("resize", markSection);
  markSection();

  function choices(id, change) {
    const buttons = [...$(id).querySelectorAll("button")];
    const select = btn => {
      for (const b of buttons) b.setAttribute("aria-pressed", String(btn === b));
      change(btn.dataset.key, btn.textContent);
    };
    buttons.forEach(btn => { btn.onclick = () => select(btn); });
    select(buttons.find(b => b.getAttribute("aria-pressed") === "true"));
  }

  const dialog = $("detail");
  const detail = $("detail-image");
  const frame = $("detail-scroll");
  function zoom(inward) {
    frame.classList.toggle("large", inward);
    $("zoom").textContent = inward ? "Zoom out" : "Zoom in";
    frame.scrollTo(0,0);
  }
  function enlarge(img, title, figure = false) {
    $("detail-title").textContent = title;
    detail.src = img.src;
    detail.alt = img.alt;
    dialog.classList.toggle("wide", figure);
    if (!figure) detail.style.setProperty("--native", img.naturalWidth + "px");
    dialog.classList.toggle("photo", !figure);
    zoom(false);
    dialog.showModal();
  }
  $("zoom").onclick = () => zoom(!frame.classList.contains("large"));
  $("close").onclick = () => dialog.close();
  dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
  document.querySelectorAll(".diagram").forEach(btn => {
    btn.onclick = () => enlarge(btn.querySelector("img"),btn.dataset.title,true);
    const link = btn.parentElement.querySelector(".more");
    if (link) link.onclick = btn.onclick;
  });

  $("open-input").onclick = () => {
    const img = $("input-photo");
    if (img.complete && img.naturalWidth) enlarge(img, img.alt, false);
  };

  const data = window.JIGAR_RESULTS;
  const protocols = {
    hand: "We normalize scale using hand bone lengths, rigidly align the hand to the reference and apply that transform to the object. The scores measure both object shape and placement relative to the hand.",
    object: "After scale normalization, we align the object independently using similarity ICP. This accounts for rotation, translation and scale so the scores focus on object shape."
  };
  let protocol, dataset, name;
  function table() {
    if (!protocol || !name) return;
    $("protocol-text").textContent = protocols[protocol];
    $("valid").textContent = data.counts[dataset] + " of 500 frames";
    document.querySelector("table caption").textContent = name + ", " + protocol + "-aligned object reconstruction";
    const scores = Object.entries(data[protocol]).map(([method, sets]) => [method, ...sets[dataset]]);
    scores.sort((a,b) => a[1]-b[1]);
    const ranks = [1,2,3].map(col => {
      const distinct = [...new Set(scores.map(row => row[col]))];
      return distinct.sort((a,b) => col === 1 ? a-b : b-a);
    });
    $("rows").replaceChildren(...scores.map(([method, ...values]) => {
      const row = document.createElement("tr");
      if (method === "JIGAR") row.className = "ours";
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = method;
      row.append(heading);
      values.forEach((value, i) => {
        const td = document.createElement("td");
        td.textContent = value.toFixed(i === 0 ? 2 : 3);
        if (value === ranks[i][0]) td.className = "best";
        else if (value === ranks[i][1]) td.className = "second";
        row.append(td);
      });
      return row;
    }));
  }
  choices("alignment", key => {protocol = key; table();});
  choices("datasets", (key, label) => {dataset = Number(key); name = label; table();});

  const pub = window.JIGAR_PUBLICATION;
  const bib = pub.bibtex.trim();
  const links = [["arXiv", pub.arxivUrl], ["Code", pub.codeUrl], ["Weights", pub.weightsUrl]];
  for (const [label, url] of links) {
    if (!/^https?:\/\//.test(url.trim())) continue;
    const link = document.createElement("a");
    link.href = url.trim();
    link.textContent = label + " ↗";
    $("links").append(link);
    $("links").hidden = false;
  }
  if (bib) {
    const cite = document.createElement("a");
    cite.textContent = "BibTeX";
    cite.href = "#citation";
    cite.id = "cite-link";
    $("resources-top").append(cite);
  }
  if (pub.arxivUrl.trim() || bib) {
    $("pending").textContent = bib ? "" : "BibTeX will be available soon.";
  }
  if (!bib) return;
  document.querySelector(".bib").hidden = false;
  $("bibtex").textContent = bib;
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(bib);
      $("copied").textContent = "Copied.";
    } catch {
      const range = new Range();
      range.selectNodeContents($("bibtex"));
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      if (document.execCommand("copy")) {
        selection.removeAllRanges();
        $("copied").textContent = "Copied.";
      } else $("copied").textContent = "Text selected. Use your keyboard to copy.";
    }
  };
})();
