// Which library the page's search box searches: "demo" (someone's phone, app.js) or "yours" (the visitor's own
// videos, yours.js). The library that becomes the target hears it ("whenframe:target") and shows its results.

export const target = () => document.body.dataset.target || "demo";

export function setTarget(name) {
  if (target() === name) return;
  document.body.dataset.target = name;
  document.dispatchEvent(new CustomEvent("whenframe:target", { detail: name }));
}
