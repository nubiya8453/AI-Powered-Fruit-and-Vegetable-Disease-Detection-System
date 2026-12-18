(() => {
  const searchInput = document.getElementById("historySearch");
  const table = document.getElementById("historyTable");
  if (!table) return;

  const rows = Array.from(table.querySelectorAll("tbody tr"));

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      for (const row of rows) {
        const hay = row.dataset.search || "";
        row.style.display = hay.includes(q) ? "" : "none";
      }
    });
  }

  table.addEventListener("click", async (e) => {
    const btn = e.target.closest(".delete-history-btn");
    if (!btn) return;
    const id = btn.dataset.id;
    if (!id) return;
    btn.disabled = true;
    try {
      const res = await fetch(`/api/history/${id}`, { method: "DELETE" });
      if (!res.ok) throw new Error("Failed to delete entry");
      const row = btn.closest("tr");
      if (row) row.remove();
    } catch (err) {
      btn.disabled = false;
      alert(err.message);
    }
  });
})();
