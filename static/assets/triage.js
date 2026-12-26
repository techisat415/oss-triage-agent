const $ = (id) => document.getElementById(id);
const paths = {
  forward: "M4 12h16m-6-6 6 6-6 6",
  logo: "M12 2 2 7l10 5 10-5z M2 12l10 5 10-5 M2 17l10 5 10-5",
  user: "M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2",
  down: "m6 9 6 6 6-6",
  search: "M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0 M16 16l6 6",
  filters: "M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zM13 15h4v4h-4z",
  database:
    "M3 6a9 4 0 1 1 18 0 9 4 0 1 1-18 0v12a9 4 0 0 0 18 0V6M3 12a9 4 0 0 0 18 0",
  refresh: "M21 3v6h-6M3 21v-6h6M4 9a9 9 0 0 1 16-2M20 15a9 9 0 0 1-16 2",
  code: "m7 6-6 6 6 6m10-12 6 6-6 6M14 3l-4 18",
  arrow: "M5 19 19 5M5 5h14v14",
  layers: "M4 4h16v6H4zM4 14h16v6H4zM7 7h1m-1 10h1",
  check: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6",
};
function icon(key) {
  const ns = "http://www.w3.org/2000/svg",
    svg = document.createElementNS(ns, "svg"),
    p = document.createElementNS(ns, "path");
  for (const [k, v] of Object.entries({
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 1.7,
    "stroke-linejoin": "round",
    "stroke-linecap": "round",
    "aria-hidden": true,
  }))
    svg.setAttribute(k, v);
  p.setAttribute("d", paths[key]);
  svg.append(p);
  return svg;
}
document
  .querySelectorAll("[data-icon]")
  .forEach((e) => e.replaceWith(icon(e.dataset.icon)));
function el(tag, cls = "", ...children) {
  const node = document.createElement(tag);
  node.className = cls;
  node.append(...children);
  return node;
}
function button(label, action, cls = "") {
  const b = el("button", cls, label);
  b.type = "button";
  b.onclick = action;
  return b;
}
function link(label, url) {
  const a = el("a", "", label);
  if (/^https:\/\/github\.com\//i.test(url)) {
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
  return a;
}
function disclosure(title, ...children) {
  return el("details", "", el("summary", "", title), ...children);
}
function raw(title, data) {
  return disclosure(title, el("pre", "", JSON.stringify(data, null, 2)));
}
function tags(values, cls = "") {
  return el("div", "tags", ...values.map((x) => el("span", "tag " + cls, x)));
}
function wait(node, message) {
  node.replaceChildren(el("span", "spin"), message);
}
async function request(path, data, signal, timeout = 120000) {
  const controller = new AbortController(),
    cancel = () => controller.abort(),
    timer = setTimeout(cancel, timeout);
  signal?.addEventListener("abort", cancel);
  try {
    const res = await fetch(path, {
      signal: controller.signal,
      ...(data
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
          }
        : {}),
    });
    const value = await res.json().catch(() => null);
    if (!res.ok || !value)
      throw Error(
        typeof value?.detail === "string"
          ? value.detail
          : "Request failed. Check the input and try again.",
      );
    return value;
  } catch (e) {
    if (controller.signal.aborted)
      throw Error(
        signal?.aborted ? "Stopped waiting." : "Request timed out. Try again.",
      );
    throw e;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", cancel);
  }
}
function toggle(id, control, open) {
  $(id).hidden = !open;
  $(control).setAttribute("aria-expanded", open);
}
function grouped(profile) {
  const groups = {
      languages: [],
      frameworks: [],
      technologies: [],
      domains: [],
    },
    seen = new Set();
  function add(key, s) {
    if (typeof s !== "string" || !s.trim() || seen.has(s.toLowerCase())) return;
    seen.add(s.toLowerCase());
    groups[key].push(s);
  }
  for (const data of [profile.skill_groups, profile.groups]) {
    for (const key of Object.keys(groups))
      for (const s of data?.[key] || []) add(key, s);
  }
  for (const s of [
    ...(profile.inferred_skills || []),
    ...(profile.skills || []),
    ...[...(profile.projects || []), ...(profile.clusters || [])].flatMap(
      (p) => p.technologies || [],
    ),
  ]) {
    const key =
      /^(javascript|typescript|python|go|c\+\+|c#|c|java|kotlin|dart|swift|rust|ruby|php|scala|shell|html|css)$/i.test(
        s,
      )
        ? "languages"
        : /^(react|vue|next\.js|angular|django|express|fastapi|flask|spring|flutter|svelte)$/i.test(
              s,
            )
          ? "frameworks"
          : "technologies";
    add(key, s);
  }
  return groups;
}
let profile = null;
function avatar(name, size) {
  const img = el("img");
  img.width = img.height = size;
  img.alt = "";
  img.referrerPolicy = "no-referrer";
  img.onerror = () => img.replaceWith(icon("user"));
  img.src =
    "https://github.com/" + encodeURIComponent(name) + ".png?size=" + size * 2;
  return img;
}
function openDialog(id) {
  menu(false);
  if (id === "indexDialog" && !$("indexRepo").value)
    $("indexRepo").value = $("repo").value.trim();
  $(id).showModal();
}
document
  .querySelectorAll("[data-close]")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
document
  .querySelectorAll("[data-open]")
  .forEach((b) => (b.onclick = () => openDialog(b.dataset.open)));
function menu(open) {
  toggle("menu", "account", open);
}
$("account").onclick = () => menu($("menu").hidden);
document.addEventListener("click", (e) => {
  if (!e.target.closest(".account")) menu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("menu").hidden) {
    menu(false);
    $("account").focus();
  }
});
$("change").onclick = () => {
  openDialog("profileDialog");
  $("username").select();
};
$("resync").onclick = () => {
  openDialog("profileDialog");
  if (profile) {
    $("username").value = profile.username;
    $("profileForm").requestSubmit();
  }
};
function renderProfile(data) {
  const area = $("skills"),
    groups = grouped(data);
  const identity = el(
    "div",
    "row wrap",
    avatar(data.username, 44),
    link("@" + data.username + " ↗", "https://github.com/" + data.username),
  );
  if (data.synced_at)
    identity.append(
      el("small", "", "Synced " + new Date(data.synced_at).toLocaleString()),
    );
  area.replaceChildren(identity);
  if (data.bio) area.append(el("p", "", data.bio));
  const names = {
    languages: "Languages",
    frameworks: "Frameworks & libraries",
    technologies: "Databases & tools",
    domains: "Areas of experience",
  };
  for (const [key, items] of Object.entries(groups)) {
    if (!items.length) continue;
    area.append(el("h3", "", names[key]), tags(items.slice(0, 9)));
    if (items.length > 9)
      area.append(
        disclosure(
          "Show " + (items.length - 9) + " more",
          tags(items.slice(9)),
        ),
      );
  }
  if (data.projects?.length) area.append(el("h3", "", "Personal projects"));
  for (const p of data.projects || []) {
    area.append(
      el(
        "div",
        "entry",
        link(p.repository + " ↗", "https://github.com/" + p.repository),
        el("p", "", (p.description || "").slice(0, 260)),
        tags((p.technologies || []).slice(0, 7)),
      ),
    );
  }
  if (data.contributions?.length)
    area.append(el("h3", "", "Recent merged contributions"));
  for (const c of data.contributions || [])
    area.append(
      el(
        "div",
        "entry",
        el(
          "span",
          "meta",
          c.repository + " · " + (c.merged_at || "").slice(0, 10),
        ),
        link(c.title, c.url),
      ),
    );
  if (data.interests?.length)
    area.append(
      el("h3", "", "Interests from starred repositories"),
      tags(data.interests),
    );
  const hasSkills = Object.values(groups).some((g) => g.length);
  if (
    data.embedding_error ||
    data.warnings?.length ||
    (!hasSkills &&
      (data.projects?.length ||
        data.contributions?.length ||
        (!("projects" in data) && data.preferences_summary)))
  )
    return "Partial profile. Some skill or search data is unavailable.";
  return hasSkills
    ? "Profile synchronized."
    : "Profile synchronized. No public skill evidence was found.";
}
$("profileForm").onsubmit = async (e) => {
  e.preventDefault();
  if ($("sync").disabled) return;
  $("sync").disabled = $("username").disabled = true;
  const note = $("syncNote");
  note.className = "";
  wait(note, "Syncing developer profile…");
  try {
    const data = await request("/profile/github", {
      github_username: $("username").value.trim(),
    });
    note.textContent = renderProfile(data);
    profile = data;
    $("handle").textContent = profile.username;
    $("account").firstElementChild.replaceWith(avatar(profile.username, 25));
    $("sync").textContent = "Sync again";
  } catch (err) {
    note.className = "error";
    note.textContent =
      err.message + (profile ? " Showing the last successful profile." : "");
    $("sync").textContent = "Retry sync";
  } finally {
    $("sync").disabled = $("username").disabled = false;
  }
};
function metrics(values) {
  const list = el("dl", "metrics");
  for (const [name, value] of Object.entries(values))
    list.append(
      el("dt", "", name.replaceAll("_", " ")),
      el("dd", "", String(value ?? "—")),
    );
  return list;
}
function diagnostics(diag, list) {
  const trace = diag.performance || {};
  const box = disclosure(
    "Developer diagnostics",
    metrics({
      "Wall time": (trace.elapsed_ms ?? diag.latency_ms ?? "—") + " ms",
      "Unique candidates": diag.unique,
      "Sent for verification": diag.verification?.length,
      Verified: list.length,
      "GitHub calls": trace.calls?.github ?? 0,
      "Embedding calls": trace.calls?.embedding ?? 0,
    }),
  );
  for (const r of diag.retrieval_rounds || []) {
    box.append(
      disclosure(
        "Round " + r.round + " · " + r.retrieved + " retrieved",
        metrics({
          ...r.channels,
          discovered: r.discovered,
          ranked: r.ranked,
          sent: r.sent,
          verified: r.verified,
        }),
        el("small", "", "Rejections & duplicates"),
        metrics(r.rejections),
      ),
    );
  }
  box.append(
    el("small", "", "Rejections & duplicates across rounds"),
    metrics(diag.rejections || {}),
    disclosure(
      "Stage timings · ms",
      el("small", "", "Concurrent stages overlap. Times are not additive."),
      metrics(trace.stage_ms || {}),
    ),
    raw(
      "Retrieval scores",
      list.map(({ github_id, channels, dimensions, final_score }) => ({
        github_id,
        channels,
        dimensions,
        final_score,
      })),
    ),
    raw("Raw JSON", { diagnostics: diag, recommendations: list }),
  );
  box.append(
    disclosure(
      "Ranking decisions",
      ...(diag.final_ranking || []).map((r, i) =>
        disclosure(
          list[i]?.title || r.id,
          metrics({
            "Issue relevance": r.relevance.issue,
            "Repository support": r.relevance.repository,
            "Matched concepts": Object.keys(r.relevance.matches).join(", "),
            "Positive signals": r.actionability.positive.join(", "),
            Cautions: r.actionability.cautions.join(", "),
            "Final score": r.score.toFixed(3),
          }),
          el("small", "", "Weighted contributions"),
          metrics(
            Object.fromEntries(
              Object.entries(r.contributions).map(([k, v]) => [
                k,
                v.toFixed(3),
              ]),
            ),
          ),
        ),
      ),
      raw("Excluded candidates", diag.decisions || []),
    ),
  );
  return box;
}
function jobProgress(j) {
  const running = ["queued", "running"].includes(j.status);
  const bar = el(
    "div",
    "segments " + (running ? "moving" : j.status),
    ...Array.from({ length: 28 }, () => el("i")),
  );
  bar.setAttribute("aria-hidden", "true");
  $("progress").replaceChildren(
    bar,
    metrics({
      Fetched: j.fetched,
      Processed: j.processed,
      "New embeddings": j.embedded,
      Skipped: j.skipped,
      Elapsed: (j.elapsed_seconds ?? 0) + " s",
    }),
  );
  $("indicator").hidden = !running;
  if (running) wait($("indicator"), "Indexing");
}

let job;
const validRepo = (r) => /^[\w-]+\/[\w.-]+$/.test(r);
function updateIndexAction() {
  if ($("index").disabled) return;
  const repo = $("indexRepo").value.trim();
  const current = job?.repo === repo ? job : null;
  $("index").replaceChildren(
    icon("database"),
    sessionStorage.getItem("index:" + repo)
      ? "Check status"
      : current?.status === "failed"
        ? "Retry indexing"
        : current?.has_more
          ? "Continue indexing"
          : "Index repository",
  );
  $("job").hidden = !!job && !current;
  $("progress").hidden = !current;
}

$("indexRepo").oninput = updateIndexAction;
$("index").onclick = async () => {
  const repo = $("indexRepo").value.trim(),
    b = $("index"),
    note = $("job"),
    key = "index:" + repo;
  note.hidden = false;
  if (!validRepo(repo)) {
    note.textContent = "Use owner/repository.";
    return;
  }
  if (b.disabled) return;
  b.disabled = $("indexRepo").disabled = true;
  $("progress").hidden = false;
  $("progress").replaceChildren();
  wait(note, "Checking index…");
  b.textContent = "Indexing…";
  try {
    const [owner, name] = repo.split("/"),
      id = sessionStorage.getItem(key);
    job = id
      ? await request("/repos/jobs/" + id)
      : await request(
          job?.repo === repo && job.status === "failed"
            ? "/repos/jobs/" + job.job_id + "/retry"
            : "/repos/sync",
          { owner, name, max_pages: 2 },
        );
    sessionStorage.setItem(key, job.job_id);
    const end = Date.now() + 300000;
    while (!["completed", "failed"].includes(job.status)) {
      jobProgress(job);
      wait(
        note,
        repo + " · " + job.status + " · " + job.processed + " processed",
      );
      if (Date.now() > end)
        throw Error("Polling paused. Check status to resume.");
      await new Promise((done) => setTimeout(done, 1500));
      job = await request("/repos/jobs/" + job.job_id);
    }
    sessionStorage.removeItem(key);
    jobProgress(job);
    note.textContent =
      repo +
      " · " +
      (job.status === "failed"
        ? "Indexing failed. " + (job.error || "")
        : job.has_more
          ? "Batch complete. More pages available."
          : "Repository scan complete.");
  } catch (err) {
    if (err.message.includes("expired")) sessionStorage.removeItem(key);
    note.textContent = err.message;
  } finally {
    b.disabled = $("indexRepo").disabled = false;
    $("indicator").hidden = !sessionStorage.getItem(key);
    if (!$("indicator").hidden) $("indicator").textContent = "Check indexing";
    updateIndexAction();
    if (repo === $("indexRepo").value.trim()) note.hidden = false;
  }
};
$("advanced").onclick = () => toggle("target", "advanced", $("target").hidden);
$("repo").oninput = () => {
  $("repo").setCustomValidity("");
  const repo = $("repo").value.trim();
  $("size").disabled = !!repo;
  $("override").hidden = !repo;
  $("advanced").lastChild.textContent = repo
    ? "Target · " + repo
    : "Advanced filters";
};
for (const [name, text] of [
  ["code", "Beginner issues in React"],
  ["database", "Python issues involving machine learning"],
  ["layers", "Backend issues related to concurrency"],
]) {
  const b = button(
    text,
    () => {
      $("query").value = text;
      $("query").focus();
    },
    "example",
  );
  b.prepend(icon(name));
  b.append(icon("arrow"));
  $("examples").append(b);
}
const mobile = matchMedia("(max-width:820px)");
let returnY = 0,
  selected;
function back() {
  document.body.classList.remove("reading");
  selected?.focus({ preventScroll: true });
  window.scrollTo(0, returnY);
}
$("back").onclick = back;
$("home").onclick = () => {
  if (active) return;
  document.body.classList.remove("exploring", "reading");
  $("workspace").hidden = true;
  $("query").focus();
};
function verified(item) {
  const ok = item.verification?.status === "verified_actionable";
  return el(
    "span",
    ok ? "good small row" : "muted",
    ok ? icon("check") : "",
    ok ? "Live verified" : "Unverified",
  );
}
function excerpt(text) {
  const clean = (text || "")
    .replace(/<!--[\s\S]*?(?:-->|$)/g, "")
    .replace(/!\[[^\]]*\]\([^)]+\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/^\s*#{1,6}\s+/gm, "")
    .replace(/\*\*|\x60/g, "")
    .trim();
  if (!clean) return "See the original issue on GitHub for details.";
  const paragraphs = clean.split(/\n\s*\n/);
  const summary = paragraphs.slice(0, 2).join("\n\n");
  return summary.length <= 420
    ? summary
    : summary.slice(0, 420).replace(/\s+\S*$/, "") + "…";
}

function card(item) {
  const b = button("", () => selectIssue(item, b, true), "result");
  b.setAttribute("aria-pressed", "false");
  const info = [...(item.technologies || [])].slice(0, 2);
  if (item.estimated_difficulty !== "unknown")
    info.push(item.estimated_difficulty);
  b.replaceChildren(
    el(
      "span",
      "row between wrap meta",
      item.repo_full_name + " #" + item.issue_number,
      item.stars != null
        ? el("span", "", "☆ " + item.stars.toLocaleString())
        : "",
    ),
    el("strong", "", item.title),
    el("span", "row wrap meta", info.join(" · "), verified(item)),
    tags(item.labels.slice(0, 3)),
  );
  return b;
}
function selectIssue(item, b, fromUser = false) {
  selected?.setAttribute("aria-pressed", "false");
  b.setAttribute("aria-pressed", "true");
  selected = b;
  showing = item;
  $("detail").hidden = false;
  $("detail").scrollTop = 0;
  panel.replaceChildren();
  const terms = item.matched_terms || [];
  const why =
    item.explanation ||
    "Review the issue description for scope and requirements.";
  const action = button(
    "Generate patch plan",
    () => openPlan(item, action),
    "primary",
  );
  const concerns = [
    ...(item.verification?.blockers || []),
    ...(item.verification?.uncertainty || []),
  ];
  const termsInTitle = terms.filter((t) =>
    item.title.toLowerCase().includes(t.toLowerCase()),
  );
  const meta = [...(item.technologies || []), ...termsInTitle, ...item.labels];
  if (item.estimated_difficulty !== "unknown")
    meta.unshift(item.estimated_difficulty);
  $("issue").replaceChildren(
    el(
      "div",
      "row between wrap meta",
      item.repo_full_name + " #" + item.issue_number,
      link("Open on GitHub ↗", item.issue_url),
    ),
    el("h2", "", item.title),
    verified(item),
    tags([...new Set(meta)]),
    el("div", "eyebrow", "ISSUE SUMMARY"),
    el("p", "", excerpt(item.summary)),
    el("div", "eyebrow", "WHY IT MATCHES"),
    el("p", "", why),
  );
  if (concerns.length)
    $("issue").append(el("p", "warning", concerns.join(" · ")));
  $("issue").append(action);
  if (plans.has(item)) openPlan(item, action);
  if (mobile.matches && fromUser) {
    returnY = window.scrollY;
    document.body.classList.add("reading");
    window.scrollTo(0, 0);
    $("back").focus({ preventScroll: true });
  }
}
function showCount(data, found) {
  const { top_k } = lastSearch;
  const status = $("status");
  status.textContent =
    found +
    " of " +
    top_k +
    " requested " +
    (top_k === 1 ? "issue" : "issues") +
    " found" +
    (displayed.size > found ? " · " + displayed.size + " shown" : "");
  if (found < top_k)
    status.append(
      el(
        "p",
        "small",
        data.diagnostics.shortfall ||
          "No more verified matches in this search.",
      ),
    );
  if (displayed.size < 500)
    status.append(button("Find more", findMore, "quiet"));
}
let lastSearch;
const displayed = new Set();
async function findMore() {
  if (active) return;
  active = new AbortController();
  $("find").disabled = true;
  $("cancel").hidden = false;
  wait($("status"), "Finding more issues…");
  try {
    const data = await request(
      "/chat",
      { ...lastSearch, exclude_issue_ids: [...displayed] },
      active.signal,
    );
    let added = 0;
    for (const item of data.recommendations) {
      if (displayed.has(item.github_id)) continue;
      displayed.add(item.github_id);
      $("results").append(card(item));
      added++;
    }
    showCount(data, added);
    $("debug").replaceChildren(
      diagnostics(data.diagnostics, data.recommendations),
    );
  } catch (err) {
    $("status").replaceChildren(
      el("p", "error", err.message),
      button("Retry find more", findMore),
    );
  } finally {
    active = null;
    $("find").disabled = false;
    $("cancel").hidden = true;
  }
}

let active;
$("cancel").onclick = () => active?.abort();
$("query").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("search").requestSubmit();
  }
};
$("search").onsubmit = async (e) => {
  e.preventDefault();
  if (active) return;
  const repo = $("repo").value.trim(),
    status = $("status"),
    results = $("results"),
    count = Number($("count").value);
  if (repo && !validRepo(repo)) {
    toggle("target", "advanced", true);
    $("repo").setCustomValidity("Enter a target in owner/repository format.");
    $("repo").reportValidity();
    return;
  }
  document.body.classList.add("exploring");
  $("workspace").hidden = false;
  $("detail").hidden = true;
  showing = null;
  $("results").parentNode.scrollTop = 0;
  active = new AbortController();
  $("find").disabled = true;
  window.scrollTo(0, 0);
  $("cancel").hidden = false;

  $("debug").replaceChildren();
  wait(status, "Finding relevant issues…");
  results.replaceChildren(
    ...Array.from({ length: count }, () =>
      el(
        "div",
        "box skeleton",
        ...[32, 78, 50, 90, 38].map((n) => {
          const i = el("i");
          i.style.width = n + "%";
          return i;
        }),
      ),
    ),
  );
  try {
    lastSearch = {
      username: profile?.username || "default_dev",
      message: $("query").value.trim() || "Recommend issues",
      repo_full_name: repo || null,
      repo_size: repo ? "any" : $("size").value,
      difficulty: $("difficulty").value,
      top_k: count,
    };
    const data = await request("/chat", lastSearch, active.signal);
    const list = data.recommendations,
      diag = data.diagnostics;
    results.replaceChildren(...list.map(card));
    displayed.clear();
    for (const item of list) displayed.add(item.github_id);
    if (list.length) selectIssue(list[0], results.firstElementChild);
    if (list.length) showCount(data, list.length);
    else status.textContent = "0 of " + count + " requested issues found";
    if (
      diag.plan?.difficulty &&
      diag.plan.difficulty !== "any" &&
      $("difficulty").value === "any"
    )
      status.append(el("div", "small", "From query · " + diag.plan.difficulty));
    if (!list.length) {
      const incomplete =
        repo &&
        job?.repo === repo &&
        (job.has_more || ["running", "queued"].includes(job.status));
      results.append(
        el(
          "div",
          "box",
          el("p", "", data.reply),
          incomplete
            ? el(
                "p",
                "",
                "Indexing is incomplete. Continue indexing or retry when the job finishes.",
              )
            : "",
          incomplete
            ? button("View indexing", () => openDialog("indexDialog"), "quiet")
            : diag.retryable
              ? button(
                  "Retry search",
                  () => $("search").requestSubmit(),
                  "quiet",
                )
              : button("Edit search", () => $("query").focus(), "quiet"),
        ),
      );
    } else {
      if (diag.api_errors?.length)
        status.append(
          el(
            "p",
            "small",
            "Partial GitHub search. All shown issues were verified.",
          ),
        );
      if (diag.degraded)
        status.append(
          el(
            "p",
            "small",
            diag.degraded === "bm25_only"
              ? "Dense search unavailable. Using BM25 only."
              : "Some results rely on keyword matches.",
          ),
        );
    }
    $("debug").append(diagnostics(diag, list));
  } catch (err) {
    results.replaceChildren(
      button("Retry search", () => $("search").requestSubmit()),
    );
    status.replaceChildren(el("span", "error", err.message));
  } finally {
    active = null;
    $("find").disabled = false;
    $("cancel").hidden = true;
  }
};

const panel = $("planBody");
function copy(label, text) {
  const b = button(label, async () => {
    try {
      await navigator.clipboard.writeText(text);
      b.textContent = "Copied";
    } catch {
      b.textContent = "Copy unavailable";
      const area = el("textarea");
      area.value = text;
      area.readOnly = true;
      area.setAttribute("aria-label", "Select and copy");
      b.after(area);
      area.select();
      area.onblur = () => area.remove();
    }
    setTimeout(() => (b.textContent = label), 1800);
  });
  return b;
}
// Markdown subset built exclusively from text nodes and allowlisted elements.
// Raw HTML, images and executable link schemes never enter an HTML parser.
function markdown(value, reference) {
  const root = el("div", "prose");
  function inline(parent, line) {
    const tokens =
      /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|\[(E\d+)\]|\b(E\d+)\b/g;
    let start = 0;
    for (const m of line.matchAll(tokens)) {
      parent.append(line.slice(start, m.index));
      if (m[1]) parent.append(el("code", "", m[1]));
      else if (m[2] || m[3]) {
        const emphasis = el(m[2] ? "strong" : "em");
        inline(emphasis, m[2] || m[3]);
        parent.append(emphasis);
      } else if (m[4]) {
        const a = el("a", "", m[4]);
        a.href = m[5];
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        parent.append(a);
      } else parent.append(reference?.(m[6] || m[7]) || m[0]);
      start = m.index + m[0].length;
    }
    parent.append(line.slice(start));
  }
  let fence = null,
    block;
  for (const line of String(value).split(/\r?\n/)) {
    if (/^\s*```/.test(line)) {
      if (fence) root.append(el("pre", "", el("code", "", fence.join("\n"))));
      fence = fence ? null : [];
      block = null;
      continue;
    }
    if (fence) {
      fence.push(line);
      continue;
    }
    if (!line.trim()) {
      block = null;
      continue;
    }
    const prefix = line.match(/^\s*(#{1,6}|[-*+]|\d+\.|>)\s+/)?.[0] || "";
    const kind = !prefix
      ? "p"
      : prefix.includes("#")
        ? "h5"
        : prefix.includes(">")
          ? "blockquote"
          : /\d/.test(prefix)
            ? "ol"
            : "ul";
    if (block?.localName !== kind || kind === "h5") {
      block = el(kind);
      root.append(block);
    }
    let node = block;
    if (kind === "ol" || kind === "ul") {
      node = el("li");
      block.append(node);
    } else if (block.childNodes.length) node.append(" ");
    inline(node, line.slice(prefix.length));
  }
  if (fence) root.append(el("pre", "", el("code", "", fence.join("\n"))));
  return root;
}

function present(item, data, action) {
  const plan = data.patch_plan || {},
    status = data.status,
    verification = data.verification || {};
  const ready =
    {
      grounded: "Grounded",
      partially_grounded: "Partially grounded",
      needs_clarification: "Needs clarification",
      insufficient_evidence: "Insufficient evidence",
      abstained: "Plan withheld",
    }[status] || "Unavailable";
  const verified = verification.status === "verified_actionable";
  const availability = verified
    ? "Live verified"
    : verification.status === "blocked"
      ? "Blocked"
      : "Unverified";
  const issue = item.repo_full_name + " #" + item.issue_number;
  const md = [
    "# " + item.title,
    "[" + issue + "](" + item.issue_url + ")",
    availability + " · " + ready,
  ];
  action.hidden = true;
  panel.replaceChildren(
    el("h2", "", "Patch plan"),
    el(
      "div",
      "row wrap",
      el("span", verified ? "good" : "muted", availability),
      el("span", status === "grounded" ? "tag good" : "tag warning", ready),
    ),
  );
  const source = (e) =>
    "https://github.com/" +
    item.repo_full_name +
    "/blob/" +
    encodeURIComponent(e.sha) +
    "/" +
    e.path.split("/").map(encodeURIComponent).join("/") +
    "#L" +
    e.start +
    "-L" +
    e.end;
  const evidence = new Map((data.evidence || []).map((e) => [e.id, e]));
  const reference = (id) =>
    evidence.has(id) ? link("[" + id + "]", source(evidence.get(id))) : null;
  function cite(node, claim) {
    for (const id of new Set(claim?.evidence || [])) {
      const ref = reference(id);
      if (ref) node.append(" ", ref);
    }
  }
  function section(label, items, numbered = false) {
    const rows = items?.filter(Boolean);
    if (!rows?.length) return;
    const list = el(numbered ? "ol" : "ul", numbered ? "steps" : "");
    md.push("## " + label);
    rows.forEach((row, i) => {
      const text = row.text || row;
      const node = el("li", "", markdown(text, reference));
      cite(node, row);
      list.append(node);
      md.push((numbered ? i + 1 + ". " : "- ") + text);
    });
    if (["Edge cases", "Risks", "Limitations"].includes(label))
      panel.append(disclosure(label + " · " + rows.length, list));
    else panel.append(el("h3", "", label), list);
  }
  if (!data.reason && status === "insufficient_evidence")
    panel.append(
      el(
        "p",
        "warning",
        "The retrieved source did not establish a safe change.",
      ),
    );
  if (data.reason) {
    panel.append(el("div", "box", markdown(data.reason, reference)));
    md.push(data.reason);
  }
  section("Open questions", plan.unresolved_questions);
  section("Availability concerns", [
    ...(verification.blockers || []),
    ...(verification.uncertainty || []),
  ]);
  if (plan.issue_summary) {
    panel.append(
      el("h3", "", "Issue understanding"),
      markdown(plan.issue_summary, reference),
    );
    md.push(plan.issue_summary);
  }
  if (["grounded", "partially_grounded"].includes(status)) {
    panel.append(el("h3", "", "Technical analysis"));
    for (const [label, claim] of [
      ["Current Behaviour", plan.observed],
      ["Expected Behaviour", { text: plan.expected }],
      ["Proposed Approach", plan.hypothesis],
    ]) {
      if (!claim?.text) continue;
      const title = el("h4", "", label);
      cite(title, claim);
      panel.append(
        el("section", "analysis", title, markdown(claim.text, reference)),
      );
      md.push("### " + label, claim.text);
    }
    if (plan.target_files?.length) {
      panel.append(el("h3", "", "Target files"));
      md.push("## Target files");
      const files = el("ul", "targets");
      for (const t of plan.target_files) {
        const e = t.evidence
          .map((id) => evidence.get(id))
          .find((e) => e?.path === t.file_path);
        const path = el(
          "code",
          "",
          e ? link(t.file_path, source(e)) : t.file_path,
        );
        const title = el("div", "row wrap", el("span", "tag", t.action), path);
        if (t.symbol) title.append(el("code", "", t.symbol));
        cite(title, t);
        files.append(
          el(
            "li",
            "",
            title,
            markdown(t.expected_change + " " + t.reason, reference),
          ),
        );
        md.push(
          "- " +
            t.action +
            " " +
            t.file_path +
            (t.symbol ? " · " + t.symbol : "") +
            " — " +
            t.expected_change +
            " " +
            t.reason,
        );
      }
      panel.append(files);
    }
    section("Implementation steps", plan.implementation_steps, true);
    section("Testing strategy", plan.regression_tests);
    section("Edge cases", plan.edge_cases);
    section("Risks", plan.risks);
  }
  if (data.test_commands?.length) {
    panel.append(el("h3", "", "Testing commands"));
    md.push("## Testing commands (not run)");
    for (const c of data.test_commands) {
      const where = "Working directory · " + (c.working_directory || ".");
      panel.append(
        el(
          "div",
          "box",
          el("p", "small", where, " ", reference(c.evidence) || ""),
          el(
            "div",
            "row between wrap",
            el("code", "", c.command),
            copy("Copy", c.command),
          ),
          el("small", "", c.status + " · Not executed by the agent"),
        ),
      );
      md.push(
        where + " — " + c.status,
        "\x60\x60\x60sh\n" + c.command + "\n\x60\x60\x60",
      );
    }
  }
  section("Limitations", [
    ...(data.limitations || []),
    data.partial_tree ? "Repository tree was incomplete." : "",
  ]);
  const refs = disclosure("Source evidence · " + (data.evidence || []).length);
  if (data.evidence?.length) md.push("## Source evidence");
  for (const e of data.evidence || []) {
    const title =
      e.id +
      " · " +
      e.path +
      ":" +
      e.start +
      "–" +
      e.end +
      (e.symbol ? " · " + e.symbol : "");
    const usedBy = [
      ...(plan.implementation_steps || []).flatMap((s, i) =>
        s.evidence.includes(e.id) ? ["Step " + (i + 1)] : [],
      ),
      ...(plan.target_files || [])
        .filter((t) => t.evidence.includes(e.id))
        .map((t) => t.file_path),
    ];
    const pinned = source(e);
    refs.append(
      link(title, pinned),
      el("p", "small", e.sha.slice(0, 10) + " · " + usedBy.join(", ")),
      el("pre", "", e.snippet),
    );
    md.push("- [" + title + "](" + pinned + ") " + usedBy.join(", "));
  }
  if (status === "needs_clarification") {
    const input = el("textarea");
    input.rows = 3;
    input.maxLength = 1500;
    input.required = true;
    input.placeholder = "Describe the behavior or bottleneck to investigate…";
    input.setAttribute("aria-label", "Investigation scope");
    const old = plans.get(item)?.context || {};
    input.value = old.clarification || "";
    const refine = button(
      "Refine analysis",
      () => {
        const clarification = input.value.trim();
        if (!clarification || clarification === old.clarification) {
          input.focus();
          return;
        }
        const previous_analysis = [
          data.reason,
          ...(plan.unresolved_questions || []),
          plan.hypothesis?.text,
          old.clarification,
        ]
          .filter(Boolean)
          .join("\n")
          .slice(0, 1800);
        openPlan(item, action, false, {
          clarification,
          previous_analysis,
          previous_sha: data.sha || data.evidence?.[0]?.sha,
        });
      },
      "primary",
    );
    input.oninput = () => {
      refine.disabled =
        !input.value.trim() || input.value.trim() === old.clarification;
    };
    input.oninput();
    panel.append(el("h3", "", "Clarify the scope"), input, refine);
  } else if (status !== "grounded")
    panel.append(button("Retry analysis", () => openPlan(item, action, true)));
  panel.append(
    el("div", "row wrap", copy("Copy as Markdown", md.join("\n\n"))),
  );
  if (data.evidence?.length) panel.append(refs);
  panel.append(
    disclosure(
      "Plan diagnostics",
      copy("Copy JSON", JSON.stringify(data, null, 2)),
      raw("Performance", data.performance || {}),
      raw("Raw JSON", data),
    ),
  );
}
let showing;
const plans = new WeakMap();
async function openPlan(
  item,
  b,
  retry = false,
  context = plans.get(item)?.context || {},
) {
  showing = item;

  const key = JSON.stringify(context);
  if (retry || plans.get(item)?.key !== key) {
    const work = request(
      "/patch-plan",
      {
        repo_full_name: item.repo_full_name,
        issue_number: item.issue_number,
        ...context,
      },
      null,
      180000,
    );
    plans.set(item, { key, context, work });
  }
  const entry = plans.get(item);
  b.hidden = true;
  const loading = el("div", "loading");
  loading.setAttribute("role", "status");
  wait(loading, "Preparing patch plan…");
  panel.replaceChildren(loading);
  b.textContent = "Preparing…";
  b.disabled = true;
  try {
    const data = await entry.work;
    b.textContent = "View patch plan";
    if (showing === item && plans.get(item) === entry && b.isConnected)
      present(item, data, b);
  } catch (err) {
    if (plans.get(item) !== entry || !b.isConnected) return;
    plans.delete(item);
    b.onclick = () => openPlan(item, b, true, context);
    b.hidden = false;
    b.textContent = "Retry patch plan";
    if (showing === item)
      panel.replaceChildren(
        el("p", "error", err.message),
        button("Retry", () => openPlan(item, b, true, context)),
      );
  } finally {
    b.disabled = false;
  }
}
