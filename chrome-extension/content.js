/* TruthLens AI — Manifest V3 Content Extractor
 * Only executed on explicit user click via chrome.scripting.executeScript.
 * Never reads password fields, hidden inputs, or private form data.
 */
(() => {
  window.__truthLensExtract = (mode) => {
    const selected = (window.getSelection ? window.getSelection().toString() : "").trim();
    const ogTitle = document.querySelector('meta[property="og:title"]')?.getAttribute("content") || "";
    const h1 = document.querySelector("h1")?.innerText?.trim() || "";
    const title = (h1 || ogTitle || document.title || "").trim().slice(0, 350);

    const ogImage = document.querySelector('meta[property="og:image"]')?.getAttribute("content") || "";
    const firstArticleImg = document.querySelector("article img")?.src || "";
    const rawImg = (ogImage || firstArticleImg || "").trim();
    const imageUrl = rawImg.startsWith("http://") || rawImg.startsWith("https://") ? rawImg : "";

    let text = "";
    if (mode === "selection") {
      text = selected;
    } else if (mode === "headline") {
      text = title;
    } else {
      const root = document.querySelector("article") || document.querySelector("main") || document.body;
      const paras = Array.from(root.querySelectorAll("p"))
        .map((p) => (p.innerText || "").replace(/\s+/g, " ").trim())
        .filter((t) => t.length >= 30);
      text = paras.join("\n").slice(0, 5000) || title;
    }

    return {
      mode,
      title,
      text: text.slice(0, 6000),
      page_url: window.location.href,
      image_url: imageUrl,
    };
  };
})();
