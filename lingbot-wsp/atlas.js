"use strict";

const taskBody = document.getElementById("atlas-rows");
const taskCount = document.getElementById("atlas-count");
const taskSearch = document.getElementById("task-search");
const taskOrder = document.getElementById("task-order");
const filters = document.querySelector(".atlas-filters");
filters.addEventListener("submit", event => event.preventDefault());

const orderBy = {
  rate: (a, b) => a.success_rate - b.success_rate || a.task.localeCompare(b.task),
  task: (a, b) => a.task.localeCompare(b.task),
  fails: (a, b) => b.failures - a.failures || a.task.localeCompare(b.task)
};

function renderTasks(tasks) {
  const query = taskSearch.value.trim().toLowerCase();
  const selected = tasks
    .filter(row => row.task.toLowerCase().includes(query))
    .sort(orderBy[taskOrder.value]);
  taskCount.textContent = "显示 " + selected.length + " / " + tasks.length + " 项任务";
  const fragment = document.createDocumentFragment();
  for (const row of selected) {
    const tr = document.createElement("tr");
    for (const value of [row.task, row.successes + " / " + row.episodes, (100 * row.success_rate).toFixed(1) + "%"]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tr.appendChild(cell);
    }
    fragment.appendChild(tr);
  }
  taskBody.replaceChildren(fragment);
}

fetch("data/atlas-tasks.json")
  .then(response => {
    if (!response.ok) throw new Error("atlas data unavailable");
    return response.json();
  })
  .then(tasks => {
    taskSearch.addEventListener("input", () => renderTasks(tasks));
    taskOrder.addEventListener("change", () => renderTasks(tasks));
    renderTasks(tasks);
  })
  .catch(() => { taskCount.textContent = "图谱暂时无法载入。可下载下方的逐任务 CSV。"; });
