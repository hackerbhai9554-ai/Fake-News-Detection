/* TruthLens AI — Manifest V3 Background Service Worker */
chrome.runtime.onInstalled.addListener(() => {
  console.log("TruthLens AI extension installed. Analysis runs strictly on user action.");
});
