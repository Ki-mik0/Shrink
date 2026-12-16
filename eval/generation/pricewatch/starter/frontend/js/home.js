import { apiFetch } from "./api.js";
import { showMessage } from "./ui.js";

try {
  const { stores } = await apiFetch("/api/stores");
  document.getElementById("stores").textContent = `Stores: ${stores.join(", ")}`;
} catch (error) {
  showMessage(error.message, "error");
}
