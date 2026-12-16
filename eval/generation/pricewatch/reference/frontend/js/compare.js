import { apiFetch, withQuery } from "./api.js";
import { clear, el, formatPrice, showMessage } from "./ui.js";

const results = document.getElementById("results");

function row(product, offer) {
  const cheapest = product.cheapest && product.cheapest.store === offer.store;
  const cls = [cheapest ? "cheapest" : "", offer.in_stock ? "" : "out"].join(" ").trim();
  return el("tr", { class: cls }, el("td", {}, offer.store),
    el("td", {}, el("a", { href: offer.url }, offer.title)), el("td", {}, formatPrice(offer.price_cents)));
}

document.getElementById("search").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const data = await apiFetch(withQuery("/api/compare", { q: document.getElementById("q").value }));
    clear(results);
    for (const error of data.errors) showMessage(`${error.store}: ${error.error}`, "error");
    for (const product of data.products) {
      results.append(el("h2", {}, product.title),
        el("table", {}, ...product.offers.map((offer) => row(product, offer))));
    }
  } catch (error) {
    showMessage(error.message, "error");
  }
});
