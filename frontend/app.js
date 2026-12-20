// OkapiAI — logique de l'interface, reliée à l'API (backend FastAPI)
// Le visuel (Tailwind) est défini dans index.html ; ce fichier remplit la page avec les vraies données.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icons = () => window.lucide?.createIcons();

function localGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function localSet(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} }

const state = {
  token: localGet("okapi_token"),
  user: JSON.parse(localGet("okapi_user") || "null"),
  langs: [],
  features: { ai_conversation: false, speech_recognition: [] },
  minSimilar: 3,
  modes: {},
};
const langName = (c) => state.langs.find((l) => l.code === c)?.name || c;
const isCongolese = (c) => c && c !== "fr";
const withToken = (url) => (url && state.token ? `${url}?token=${encodeURIComponent(state.token)}` : url);

// ---------- API ----------
async function api(path, { method = "GET", json, form, signal } = {}) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let body;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  if (form) body = form;
  const res = await fetch(path, { method, headers, body, signal });
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (res.status === 401 && state.token) setSession(null);
  if (!res.ok) {
    const d = data?.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join(", ") : d || `Erreur ${res.status}`);
  }
  return data;
}

// ---------- Notifications ----------
function showToast(message, type = "info") {
  const colors = {
    success: "border-emerald-300 dark:border-emerald-500/40 bg-emerald-50/95 dark:bg-emerald-950/95 text-emerald-900 dark:text-emerald-200",
    info: "border-blue-300 dark:border-okapi-blue/50 bg-white/95 dark:bg-ink-900/95 text-slate-800 dark:text-slate-100",
    error: "border-rose-300 dark:border-okapi-red/50 bg-rose-50/95 dark:bg-rose-950/95 text-rose-900 dark:text-rose-200",
  };
  const icon = { success: "check-circle-2", info: "sparkles", error: "alert-circle" }[type] || "sparkles";
  const toast = document.createElement("div");
  toast.className = `pointer-events-auto flex items-center gap-3 px-4 py-3 rounded-xl border backdrop-blur-md shadow-xl text-xs sm:text-sm font-semibold transition-all duration-300 translate-y-2 opacity-0 ${colors[type] || colors.info}`;
  toast.innerHTML = `<i data-lucide="${icon}" class="w-4 h-4 flex-shrink-0 text-okapi-blue dark:text-okapi-cyan"></i><span>${esc(message)}</span>`;
  $("#toast-container").appendChild(toast);
  icons();
  requestAnimationFrame(() => toast.classList.remove("translate-y-2", "opacity-0"));
  setTimeout(() => { toast.classList.add("opacity-0", "translate-y-2"); setTimeout(() => toast.remove(), 300); }, 4000);
}

// ---------- Thème clair / sombre (mémorisé) ----------
function applyTheme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $('meta[name="theme-color"]')?.setAttribute("content", dark ? "#050a16" : "#f6f7fb");
  $("#theme-icon-moon").classList.toggle("hidden", dark);
  $("#theme-icon-sun").classList.toggle("hidden", !dark);
}
function initTheme() {
  applyTheme(localGet("okapi_theme") === "dark");
  $("#theme-toggle").addEventListener("click", () => {
    const dark = !document.documentElement.classList.contains("dark");
    applyTheme(dark);
    localSet("okapi_theme", dark ? "dark" : "light");
  });
}

// ---------- Session ----------
function setSession(data) {
  state.token = data?.token || null;
  state.user = data?.user || null;
  localSet("okapi_token", state.token);
  localSet("okapi_user", state.user ? JSON.stringify(state.user) : null);
  renderAccount();
}

function renderAccount() {
  const el = $("#account");
  if (state.user) {
    el.innerHTML = `
      <div class="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-blue-50 dark:bg-okapi-blue/10 border border-blue-200 dark:border-okapi-blue/25 text-xs">
        <span class="w-2 h-2 rounded-full bg-amber-500 dark:bg-okapi-yellow"></span>
        <span class="font-bold text-slate-800 dark:text-slate-200">${esc(state.user.username)}</span>
        ${state.user.is_admin ? `<span class="text-amber-600 dark:text-okapi-yellow font-extrabold ml-1">admin</span>` : ""}
      </div>
      <button id="logout" type="button" class="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-blue-50 hover:bg-blue-100 dark:bg-okapi-blue/15 dark:hover:bg-okapi-blue/25 border border-blue-200 dark:border-okapi-blue/30 text-xs sm:text-sm font-bold text-blue-800 dark:text-slate-100 transition-colors cursor-pointer">
        <i data-lucide="log-out" class="w-4 h-4 text-okapi-blue dark:text-okapi-cyan"></i><span>Déconnexion</span>
      </button>`;
    $("#logout").onclick = () => { setSession(null); showToast("Vous êtes déconnecté.", "info"); };
  } else {
    el.innerHTML = `
      <button id="login-btn" type="button" class="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-okapi-blue to-blue-600 text-white text-xs sm:text-sm font-bold shadow-md shadow-okapi-blue/25 transition-all cursor-pointer">
        <i data-lucide="log-in" class="w-4 h-4"></i><span>Connexion</span>
      </button>`;
    $("#login-btn").onclick = () => openLogin();
  }
  icons();
  const isAdmin = !!state.user?.is_admin;
  $("#admin-tab").classList.toggle("hidden", !isAdmin);
  if (!isAdmin && !$("#tab-admin").classList.contains("hidden") && !onAdminUrl()) activateTab("chat");
}

function openLogin(message = "", isError = false) {
  const msg = $("#login-msg");
  msg.textContent = message;
  msg.className = `text-xs min-h-[16px] ${isError ? "text-okapi-red" : "text-blue-700 dark:text-okapi-cyan"}`;
  if (!$("#login-dialog").open) $("#login-dialog").showModal();
}
function requireLogin() {
  if (state.user) return true;
  openLogin("Connectez-vous (ou créez un compte) pour contribuer.");
  return false;
}

function initLoginDialog() {
  const dialog = $("#login-dialog");
  $("#close-login-btn").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const action = e.submitter?.dataset.action === "register" ? "register" : "login";
    const f = new FormData(e.target);
    const fromAdmin = onAdminUrl();
    try {
      const data = await api(`/api/auth/${action}`, { method: "POST",
        json: { username: String(f.get("username")).trim(), password: f.get("password") } });
      setSession(data);
      dialog.close();
      e.target.reset();
      showToast(action === "register" ? `Bienvenue sur OkapiAI, ${data.user.username} !` : `Bon retour, ${data.user.username} !`, "success");
      if (fromAdmin) {
        if (state.user.is_admin) activateTab("admin");
        else showToast(`Le compte « ${state.user.username} » n'est pas administrateur.`, "error");
      }
      refreshCurrentTab();
    } catch (err) { openLogin(err.message, true); }
  });
}

// ---------- Navigation ----------
const tabLoaders = {};
function activateTab(tab) {
  $$(".nav-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tab));
  $$(".tab-section").forEach((sec) => sec.classList.toggle("hidden", sec.id !== `tab-${tab}`));
  const path = tab === "admin" ? "/admin" : "/";
  if (location.pathname !== path) history.replaceState(null, "", path);
  if (tab !== "voice") liveStop();  // quitter l'onglet coupe la conversation vocale
  tabLoaders[tab]?.();
}
function refreshCurrentTab() {
  const current = $$(".tab-section").find((s) => !s.classList.contains("hidden"))?.id.replace("tab-", "");
  if (current) tabLoaders[current]?.();
}
function initNavigation() {
  $$(".nav-btn").forEach((btn) => btn.addEventListener("click", () => activateTab(btn.dataset.tab)));
}

// ---------- Lien direct /admin ----------
const onAdminUrl = () => location.pathname.replace(/\/+$/, "") === "/admin";
function openAdminFromUrl() {
  if (state.user?.is_admin) return activateTab("admin");
  $$(".tab-section").forEach((sec) => sec.classList.toggle("hidden", sec.id !== "tab-admin"));
  loadAdmin();
  openLogin(state.user
    ? `Le compte « ${state.user.username} » n'est pas administrateur. Connectez-vous avec un compte admin.`
    : "Connectez-vous avec un compte administrateur pour accéder au panneau.");
}

// ---------- Modes (Converser / Traduire) ----------
function initModes() {
  $$("[data-modes]").forEach((group) => {
    const name = group.dataset.modes;
    const scope = group.closest("section");
    const buttons = $$(".mode-btn", group);
    const apply = (mode) => {
      state.modes[name] = mode;
      buttons.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
      $$(".translate-only", scope).forEach((el) => el.classList.toggle("hidden", mode !== "translate"));
      $$(".converse-only", scope).forEach((el) => el.classList.toggle("hidden", mode !== "converse"));
      group.dispatchEvent(new CustomEvent("modechange", { detail: mode }));
    };
    buttons.forEach((b) => b.addEventListener("click", () => apply(b.dataset.mode)));
    apply($(".mode-btn.active", group)?.dataset.mode || buttons[0].dataset.mode);
  });
}
const modeOf = (name) => state.modes[name];
function ensureCongolese(select) { if (!isCongolese(select.value)) select.value = "ln"; }

// ---------- Langues ----------
// Préférences du visiteur (peuvent être indisponibles : navigation privée…)
const prefGet = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const prefSet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* sans importance */ } };
function fillLangSelects() {
  const options = (filter) => state.langs.filter(filter)
    .map((l) => `<option value="${l.code}" class="bg-white dark:bg-ink-900 text-slate-900 dark:text-white">${esc(l.name)}</option>`).join("");
  $$(".lang-select").forEach((s) => (s.innerHTML = options(() => true)));
  $("#learn-lang").innerHTML = options((l) => isCongolese(l.code));
  $("#prop-filter").innerHTML = `<option value="" class="bg-white dark:bg-ink-900 text-slate-900 dark:text-white">Toutes</option>` + options((l) => isCongolese(l.code));
  $("#chat-src").value = "ln"; $("#chat-tgt").value = "fr";
  $("#contrib-form [name=source_lang]").value = "ln";
  $("#contrib-form [name=target_lang]").value = "fr";
}

// ---------- Bulles de discussion ----------
function appendUser(log, html, meta = "") {
  clearPlaceholder(log);
  const w = document.createElement("div");
  w.className = "flex items-start gap-3.5 justify-end";
  w.innerHTML = `<div class="bg-gradient-to-br from-okapi-blue to-blue-700 text-white font-medium rounded-2xl rounded-tr-sm px-4 py-3 text-[15px] shadow-md max-w-xl">
      <div class="u-body">${html}</div>
      ${meta ? `<span class="u-meta block text-[10px] text-okapi-yellow mt-1 font-bold">${esc(meta)}</span>` : ""}
    </div>`;
  log.appendChild(w);
  log.scrollTop = log.scrollHeight;
  return w;
}

function appendBot(log, html, meta = "") {
  clearPlaceholder(log);
  const w = document.createElement("div");
  w.className = "flex items-start gap-3.5 max-w-3xl";
  w.innerHTML = `<div class="w-9 h-9 rounded-xl bg-gradient-to-br from-okapi-blue to-blue-800 flex items-center justify-center text-okapi-yellow font-display font-bold text-xs flex-shrink-0 shadow-sm">AI</div>
    <div class="b-body min-w-0 bg-white dark:bg-ink-800/90 border border-slate-200 dark:border-okapi-blue/20 rounded-2xl rounded-tl-sm px-4 py-3 text-[15px] text-slate-800 dark:text-slate-100 leading-relaxed shadow-sm">
      ${meta ? `<span class="inline-block text-[10px] font-bold uppercase tracking-wider text-blue-700 dark:text-okapi-cyan mb-1">${esc(meta)}</span>` : ""}
      ${html}
    </div>`;
  log.appendChild(w);
  log.scrollTop = log.scrollHeight;
  icons();
  return $(".b-body", w);
}

function clearPlaceholder(log) { $(".log-placeholder", log)?.remove(); $(".border-dashed", log)?.remove(); }

// Phrases du dataset dites par de vrais locuteurs, proches du message (toutes les langues)
function recordingsBlock(list) {
  if (!list?.length) return "";
  const items = list.map((r) => `<li class="flex items-start gap-2 py-1.5">
      <button type="button" class="b-rec flex-shrink-0 w-7 h-7 rounded-full bg-amber-100 hover:bg-amber-200 dark:bg-okapi-yellow/15 dark:hover:bg-okapi-yellow/25 text-amber-800 dark:text-okapi-yellow flex items-center justify-center transition-colors cursor-pointer" data-url="${esc(r.audio_url)}" title="Écouter">
        <i data-lucide="play" class="w-3.5 h-3.5"></i></button>
      <span class="min-w-0"><span class="italic text-slate-800 dark:text-slate-200">« ${esc(r.text)} »</span>
        ${r.translation ? `<span class="block text-slate-500 dark:text-slate-400">${esc(r.translation)}</span>` : ""}
        <span class="block text-[10px] text-slate-400 dark:text-slate-500">${esc(r.source)}</span></span></li>`).join("");
  return `<details class="mt-2.5 rounded-lg border border-amber-200/80 dark:border-okapi-yellow/20 bg-amber-50/60 dark:bg-okapi-yellow/5 px-3 py-2 text-xs">
      <summary class="cursor-pointer font-semibold text-amber-800 dark:text-okapi-yellow">🎧 Dans le dataset · ${list.length} phrase${list.length > 1 ? "s" : ""} enregistrée${list.length > 1 ? "s" : ""}</summary>
      <ul class="mt-1 divide-y divide-amber-200/60 dark:divide-okapi-yellow/10">${items}</ul></details>`;
}
function bindRecordings(body) {
  $$(".b-rec", body).forEach((b) => (b.onclick = () => playUrl(b.dataset.url)));
}

const audioTag = (url) => (url ? `<audio controls preload="none" src="${esc(url)}" class="mt-2 h-8 w-full max-w-xs"></audio>` : "");
const smallBtn = "inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-blue-50 hover:bg-blue-100 dark:bg-okapi-blue/15 dark:hover:bg-okapi-blue/25 text-blue-800 dark:text-okapi-cyan border border-blue-200 dark:border-okapi-blue/30 text-xs font-bold transition-colors cursor-pointer";
const inputCls = "w-full bg-slate-50 dark:bg-ink-950 border border-slate-300 dark:border-okapi-blue/25 focus:border-okapi-blue rounded-lg px-3 py-1.5 text-sm text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none";

// Fait parler OkapiAI. Priorité : enregistrement validé > voix OkapiAI (serveur, langues
// nationales) > voix du navigateur (français / swahili). Résout quand la lecture est finie.
let currentAudio = null, speakToken = 0;
function stopSpeaking() {
  speakToken++;                       // arrête aussi une lecture phrase par phrase en cours
  currentAudio?.pause();
  currentAudio = null;
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}
// Une longue réponse est dite phrase par phrase : la 1re phrase se synthétise vite et commence
// à jouer pendant que la suivante se prépare (au lieu d'attendre toute la réponse).
function ttsChunks(shown, url) {
  if (!url?.startsWith("/api/tts?")) return url ? [url] : [];
  const params = new URLSearchParams(url.slice("/api/tts?".length));   // lang, voice… (le texte change)
  // le texte de l'URL garde les balises <fr>…</fr> (mots français dits par la même voix)
  const text = params.get("text") || shown || "";
  if (text.length < 180) return [url];
  const parts = text.match(/[^.!?…]+[.!?…]+["»”)]*\s*|[^.!?…]+$/g) || [text];
  const chunks = [];
  for (const p of parts.map((s) => s.trim()).filter(Boolean)) {
    // phrases courtes regroupées avec la suivante : évite les coupures hachées entre morceaux
    if (chunks.length && chunks[chunks.length - 1].length < 45) chunks[chunks.length - 1] += " " + p;
    else chunks.push(p);
  }
  return chunks.map((c) => { params.set("text", c.slice(0, 600)); return `/api/tts?${params}`; });
}
const BROWSER_VOICE = { fr: "fr-FR", sw: "sw-KE", ln: "fr-FR", lua: "fr-FR", kg: "fr-FR" };
const BrowserSR = window.SpeechRecognition || window.webkitSpeechRecognition || null;
const canBrowserSay = (lang) => "speechSynthesis" in window && lang in BROWSER_VOICE;
// Ce qu'il faut dire, morceau par morceau : [{url}] (voix OkapiAI) ou [{say, lang}] (voix du navigateur).
// `speech` (du serveur) : une réponse qui cite des mots français est dite par la voix française pour
// ces mots, puis la voix de la langue nationale reprend la suite.
function speechPlan(text, lang, url, speech) {
  if (speech?.length) {
    return speech.flatMap((s) => (s.tts_url ? ttsChunks(s.text, s.tts_url).map((u) => ({ url: u }))
      : canBrowserSay(s.lang) ? [{ say: s.text, lang: s.lang }] : []));
  }
  if (url) return ttsChunks(text, url).map((u) => ({ url: u }));
  return text && canBrowserSay(lang) ? [{ say: text, lang }] : [];
}
// Joue le plan à la suite ; l'audio suivant est déjà téléchargé pendant la lecture du précédent.
// `onAudio(a)` permet de brancher chaque lecteur (orbe animé) ; `isStopped()` arrête la suite.
async function playChunks(items, onAudio, isStopped) {
  const load = (it) => (it?.url ? Object.assign(new Audio(it.url), { preload: "auto" }) : null);
  let next = load(items[0]);
  for (let i = 0; i < items.length; i++) {
    const it = items[i], a = next;
    next = load(items[i + 1]);
    if (isStopped()) return;
    if (a) {
      onAudio(a);
      await new Promise((resolve) => { a.onended = a.onerror = resolve; a.play().catch(resolve); });
    } else {
      onAudio(null);
      await new Promise((resolve) => {
        const u = new SpeechSynthesisUtterance(it.say);
        u.lang = BROWSER_VOICE[it.lang] || "fr-FR";
        u.onend = u.onerror = resolve;
        speechSynthesis.speak(u);
        speechSynthesis.resume?.();
      });
    }
  }
}
function playUrl(url) {
  return new Promise((resolve) => {
    stopSpeaking();
    const a = new Audio(url);
    currentAudio = a;
    a.onended = a.onerror = () => resolve();
    a.play().catch(() => resolve());
  });
}

function speak(text, lang, ttsUrl, speech) {
  stopSpeaking();
  const token = speakToken;
  return playChunks(speechPlan(text, lang, ttsUrl, speech), (a) => (currentAudio = a), () => token !== speakToken);
}

// Réponse de traduction
function translationMeta(r) {
  const m = { dataset: "Dataset validé", modele: "Modèle IA", mot_a_mot: "Mot à mot (partiel)",
    lexique: "Dictionnaire", ia: "Traduction IA, peut contenir des erreurs" }[r.method];
  return m ? `${m}${r.confidence ? ` • ${Math.round(r.confidence * 100)} %` : ""}` : "";
}

// Traduction : seulement le texte traduit, sans voix de synthèse. Un bouton « Écouter » n'apparaît
// que si un vrai enregistrement existe dans le dataset (phrase entière ou mots isolés).
function renderTranslation(log, r) {
  if (!r.translation) {
    bindRecordings(appendBot(log, `<p>🤔 ${esc(r.reply)}</p>${recordingsBlock(r.recordings)}`));
    return;
  }
  const play = (url, label) => `<button type="button" class="b-rec ${smallBtn}" data-url="${esc(url)}">
      <i data-lucide="volume-2" class="w-3.5 h-3.5"></i>${label}</button>`;
  const wordAudio = (r.words || []).filter((w) => w.audio_url);
  const html = `<p class="text-lg font-semibold text-slate-900 dark:text-white">${esc(r.translation)}</p>
    ${r.alternatives?.length ? `<p class="mt-1 text-xs text-slate-500 dark:text-slate-400">On dit aussi : ${r.alternatives.map((w) => `« ${esc(w)} »`).join(", ")}</p>` : ""}
    ${r.pron ? `<p class="mt-0.5 text-xs text-slate-500 dark:text-slate-400">Avec les tons : <span class="italic">${esc(r.pron)}</span></p>` : ""}
    ${r.method === "mot_a_mot" ? `<p class="mt-1 text-xs text-slate-500 dark:text-slate-400">Traduction partielle : les mots entre [ ] sont encore inconnus.</p>` : ""}
    ${r.audio_url || r.tts_url || wordAudio.length ? `<div class="mt-2.5 flex flex-wrap gap-2">
      ${r.audio_url ? play(r.audio_url, "Écouter (voix d'un locuteur)") : r.tts_url ? play(r.tts_url, "Écouter") : ""}
      ${wordAudio.map((w) => play(w.audio_url, esc(w.traduction))).join("")}</div>` : ""}
    ${recordingsBlock(r.recordings)}`;
  bindRecordings(appendBot(log, html, [langName(r.target_lang), translationMeta(r)].filter(Boolean).join(" · ")));
}

// ---------- Conversation ----------
const convHistory = { chat: [], voice: [] };

function renderAnswer(log, lang, userMsg, a, key) {
  const meta = {
    dataset: "Réponse validée par la communauté",
    ia: "Réponse IA, peut contenir des erreurs",
    lexique: "Dictionnaire (Wiktionnaire · Wikipédia)",
    base: "Phrase de base, corrigez-la si besoin",
    inconnu: "Mot inconnu, apprenez-le au bot",
  }[a.method] || "";
  const trMeta = {
    dataset: "Traduction validée par la communauté",
    lexique: "Dictionnaire",
    ia: "Traduction IA, peut contenir des erreurs",
    modele: "Modèle de traduction",
    mot_a_mot: "Mot à mot (partiel)",
  }[a.method] || "";
  // Message écrit en français : la traduction, en texte. La voix seulement sur « Écouter ».
  const trHtml = a.kind === "traduction" && a.reply
    ? `<p class="text-sm text-slate-600 dark:text-slate-300">« ${esc(a.source)} » en ${esc(langName(lang).toLowerCase())}, c'est :</p>
       <p class="mt-0.5 text-lg font-semibold text-slate-900 dark:text-white">${esc(a.reply)}</p>
       ${a.alternatives?.length ? `<p class="mt-1 text-xs text-slate-500 dark:text-slate-400">On dit aussi : ${a.alternatives.map((w) => `« ${esc(w)} »`).join(", ")}</p>` : ""}
       ${a.pron ? `<p class="mt-0.5 text-xs text-slate-500 dark:text-slate-400">Avec les tons : <span class="italic">${esc(a.pron)}</span></p>` : ""}
       ${a.method === "mot_a_mot" ? `<p class="mt-1 text-xs text-slate-500 dark:text-slate-400">Traduction partielle : les mots entre [ ] sont encore inconnus.</p>` : ""}
       ${recordingsBlock(a.recordings)}`
    : null;
  const html = trHtml ?? (a.reply
    ? `<p class="text-base font-semibold">${esc(a.reply)}</p>
       ${a.reply_fr ? `<details class="mt-1 text-xs text-slate-500 dark:text-slate-400"><summary class="cursor-pointer text-blue-700 dark:text-okapi-cyan font-semibold">🇫🇷 En français</summary><p class="mt-1 italic">${esc(a.reply_fr)}</p></details>` : ""}
       ${audioTag(a.audio_url)}
       ${a.example ? `<div class="mt-2 p-2.5 rounded-lg bg-amber-50 dark:bg-okapi-yellow/10 border border-amber-200 dark:border-okapi-yellow/25 text-xs">
          <span class="font-bold text-amber-800 dark:text-okapi-yellow">📖 Exemple, lu par un locuteur :</span>
          <span class="italic text-slate-800 dark:text-slate-200">« ${esc(a.example.text)} »</span>
          <span class="block text-[10px] text-slate-500 dark:text-slate-400 mt-0.5">${esc(a.example.source)}</span>
          ${audioTag(a.example.audio_url)}</div>` : ""}
       ${recordingsBlock(a.recordings)}`
    : `<p>🤔 ${esc(a.hint || "Je ne sais pas encore répondre.")}</p>${recordingsBlock(a.recordings)}`);
  const listen = a.reply && (a.tts_url || a.audio_url || canBrowserSay(lang))
    ? `<button type="button" class="b-listen ${smallBtn}"><i data-lucide="volume-2" class="w-3.5 h-3.5"></i>${a.audio_url ? "Écouter (voix d'un locuteur)" : "Écouter"}</button>` : "";
  const body = appendBot(log, html + `<div class="mt-2.5 flex flex-wrap gap-2">${listen}<button type="button" class="b-teach ${smallBtn}">
      <i data-lucide="${a.reply ? "pencil" : "graduation-cap"}" class="w-3.5 h-3.5"></i>${a.reply ? "Corriger" : "Apprendre une réponse"}</button></div>`, trHtml ? trMeta : meta);
  $(".b-teach", body).onclick = () => showTeach(body, lang, userMsg, a.reply);
  bindRecordings(body);
  const say = () => (a.audio_url ? playUrl(a.audio_url) : speak(a.reply, lang, a.tts_url, a.speech));
  if ($(".b-listen", body)) $(".b-listen", body).onclick = say;
  if (!a.reply) return Promise.resolve();
  convHistory[key].push({ role: "user", text: userMsg }, { role: "assistant", text: a.reply });
  convHistory[key] = convHistory[key].slice(-20);
  // Pas de voix automatique dans le chat écrit : on écoute en cliquant sur « Écouter »
  return Promise.resolve();
}

function showTeach(body, lang, msg, current) {
  if ($(".teach", body)) return;
  const form = document.createElement("form");
  form.className = "teach mt-2.5 flex gap-2";
  form.innerHTML = `<input class="${inputCls}" placeholder="La bonne réponse en ${esc(langName(lang))}" value="${esc(current || "")}" required>
    <button class="px-3 py-1.5 rounded-lg bg-gradient-to-r from-okapi-blue to-blue-600 text-white text-xs font-bold cursor-pointer">Envoyer</button>`;
  body.appendChild(form);
  $("input", form).focus();
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (!requireLogin()) return;
    const reply = $("input", form).value.trim();
    if (!reply) return;
    try {
      const r = await api("/api/contributions/text", { method: "POST",
        json: { kind: "dialogue", source_lang: lang, source_text: msg, target_lang: lang, target_text: reply } });
      form.outerHTML = `<p class="mt-2 text-xs font-semibold text-emerald-600 dark:text-emerald-400">✓ ${esc(r.message)}</p>`;
      showToast("Merci ! Votre réponse a été ajoutée au dataset de collecte.", "success");
    } catch (err) { showToast(err.message, "error"); }
  };
}

async function sendConverse(log, lang, text, key) {
  try {
    const a = await api("/api/converse", { method: "POST", json: { lang, message: text, history: convHistory[key] } });
    return renderAnswer(log, lang, text, a, key);
  } catch (err) { appendBot(log, `<p>⚠️ ${esc(err.message)}</p>`); }
}

// ---------- Chat ----------
function initChat() {
  const log = $("#chat-log"), input = $("#chat-input"), src = $("#chat-src"), tgt = $("#chat-tgt");
  $("#chat-swap").addEventListener("click", () => { const t = src.value; src.value = tgt.value; tgt.value = t; });
  $$(".quick-prompt").forEach((chip) => chip.addEventListener("click", () => {
    if (modeOf("chat") !== "converse") $('[data-modes="chat"] [data-mode="converse"]')?.click();
    if (chip.dataset.lang && src.value !== chip.dataset.lang) {
      src.value = chip.dataset.lang;
      convHistory.chat = [];
      prefSet("okapi.chatLang", src.value);
    }
    input.value = chip.textContent.trim();
    $("#chat-form").requestSubmit();
  }));
  const savedSrc = prefGet("okapi.chatLang");
  if (savedSrc && [...src.options].some((o) => o.value === savedSrc)) src.value = savedSrc;
  src.addEventListener("change", () => {
    convHistory.chat = []; if (modeOf("chat") === "converse") ensureCongolese(src);
    prefSet("okapi.chatLang", src.value);
  });
  const onChatMode = (mode) => {
    if (mode === "converse") ensureCongolese(src);
    input.placeholder = mode === "converse"
      ? "Écrivez en lingala, swahili, kikongo ou tshiluba… ou demandez « que veut dire ndako ? »"
      : "Écrivez le mot ou la phrase à traduire…";
  };
  $('[data-modes="chat"]').addEventListener("modechange", (e) => onChatMode(e.detail));
  onChatMode(modeOf("chat"));  // état initial (le mode est appliqué avant cet écouteur)

  $("#chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    const converse = modeOf("chat") === "converse";
    appendUser(log, esc(text), converse ? langName(src.value) : `${langName(src.value)} → ${langName(tgt.value)}`);
    input.value = "";
    if (converse) return sendConverse(log, src.value, text, "chat");
    try {
      const r = await api("/api/chat", { method: "POST", json: { text, source_lang: src.value, target_lang: tgt.value } });
      renderTranslation(log, r);
    } catch (err) { appendBot(log, `<p>⚠️ ${esc(err.message)}</p>`); }
  });
}

// ---------- Enregistreur audio ----------
// Enregistreur micro. `onSilence` (optionnel) : appelé quand l'utilisateur a parlé puis
// s'est tu ~1,2 s (détection de fin de phrase pour le mode mains libres), ou après 20 s.
function makeRecorder() {
  let rec, chunks = [], stream, ctx, timer;
  return {
    get active() { return rec?.state === "recording"; },
    async start(onSilence) {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      const type = ["audio/webm", "audio/ogg", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported?.(t));
      rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      chunks = [];
      rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      rec.start();
      if (!onSilence) return;
      ctx = new AudioContext();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      ctx.createMediaStreamSource(stream).connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      const t0 = performance.now();
      let spoke = false, quietSince = null, noise = 0.01;
      timer = setInterval(() => {
        analyser.getFloatTimeDomainData(buf);
        const rms = Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length);
        const now = performance.now();
        if (now - t0 < 400) { noise = Math.max(noise, rms); return; }  // bruit de fond
        if (rms > Math.max(0.02, noise * 2.5)) { spoke = true; quietSince = null; }
        else if (spoke) quietSince ??= now;
        if ((spoke && quietSince && now - quietSince > 1200) || now - t0 > 20000) {
          clearInterval(timer); timer = null;
          onSilence(spoke);
        }
      }, 80);
    },
    stop() {
      clearInterval(timer); timer = null;
      ctx?.close(); ctx = null;
      return new Promise((resolve) => {
        if (!rec || rec.state !== "recording") return resolve(null);
        rec.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          resolve(new Blob(chunks, { type: (rec.mimeType || "audio/webm").split(";")[0] }));
        };
        rec.stop();
      });
    },
  };
}
const extFor = (blob) => ({ "audio/ogg": "ogg", "audio/mp4": "m4a" }[blob.type] || "webm");

// ---------- Voix live : conversation en direct avec OkapiAI ----------
// L'utilisateur a toujours la priorité : le micro reste ouvert en permanence et, dès qu'il
// parle, OkapiAI se tait (s'il parlait) ou abandonne sa réponse en cours (s'il réfléchissait)
// pour l'écouter. Le son est capté en continu : le début de la phrase n'est jamais perdu.
const LIVE_RATE = 16000;            // ce que la reconnaissance vocale attend
const LIVE_PREROLL_S = 0.6;         // son gardé avant le début détecté de la parole
const LIVE_END_SILENCE_MS = 850;    // fin de phrase (une pause plus longue est recollée par `carry`)
const live = {
  on: false, state: "idle", lang: "auto", history: [], start: null,
  stream: null, ctx: null, mic: null, proc: null, buf: null, noise: 0.01,
  ring: [], ringLen: 0,             // derniers instants de son (pré-écoute)
  utter: null, utterLen: 0,         // phrase en cours d'enregistrement
  carry: null,                      // phrase précédente, si l'utilisateur a complété pendant la réflexion
  speechMs: 0, quietMs: 0, idleMs: 0, spoke: false, echo: 0, bargeMs: 0,
  player: null, playAnalyser: null, stopPlayback: null, request: null, raf: null, sr: null,
};
const LIVE_STATUS = {
  idle: "Appuyez sur « Commencer » pour parler avec OkapiAI",
  listening: "Je vous écoute…",
  thinking: "OkapiAI réfléchit… (vous pouvez continuer à parler)",
  speaking: "OkapiAI parle… parlez quand vous voulez, il s'arrêtera",
  paused: "En pause. Parlez ou touchez l'orbe pour reprendre",
};

function liveSetState(s, text) {
  live.state = s;
  const orb = $("#live-orb");
  orb.dataset.state = s;
  if (s !== "speaking") orb.classList.remove("no-level");
  if (s !== "listening" && s !== "speaking") orb.style.setProperty("--lvl", 0);
  $("#live-status").textContent = text || LIVE_STATUS[s];
  $("#live-dot").classList.toggle("animate-pulse", live.on);
}

function liveCaption(user, bot, botFr) {
  if (user !== undefined) $("#live-user").textContent = user ? (user === "…" ? "…" : `« ${user} »`) : "";
  if (bot !== undefined) $("#live-bot").textContent = bot || "";
  if (botFr !== undefined) $("#live-bot-fr").textContent = botFr || "";
  $("#live-bot-fr").classList.toggle("hidden", !$("#live-fr").checked || !$("#live-bot-fr").textContent);
}

function liveLog(who, text, fr, lang, note) {
  if (!text) return;
  const row = document.createElement("div");
  row.className = who === "user" ? "text-right" : "";
  row.innerHTML = `<span class="inline-block max-w-[85%] px-3 py-2 rounded-xl ${who === "user"
      ? "bg-gradient-to-br from-okapi-blue to-blue-700 text-white"
      : "bg-slate-100 dark:bg-ink-800 text-slate-800 dark:text-slate-100"}">${esc(text)}
    ${fr ? `<span class="block text-[11px] opacity-70 italic mt-0.5">${esc(fr)}</span>` : ""}
    ${lang || note ? `<span class="block text-[10px] opacity-60 mt-0.5">${esc([lang && langName(lang), note].filter(Boolean).join(" · "))}</span>` : ""}</span>`;
  $("#live-history").appendChild(row);
  $("#live-history").scrollTop = $("#live-history").scrollHeight;
}

// ---- Son : capture continue, ré-échantillonnée à 16 kHz ----
function liveRms(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, x.length));
}
function liveResample(x, from) {
  if (from === LIVE_RATE) return Float32Array.from(x);
  const ratio = from / LIVE_RATE, n = Math.floor(x.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {            // moyenne sur la fenêtre : filtre anti-repliement simple
    const a = Math.floor(i * ratio), b = Math.min(x.length, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let j = a; j < b; j++) s += x[j];
    out[i] = s / Math.max(1, b - a);
  }
  return out;
}
function liveConcat(chunks, len) {
  const out = new Float32Array(len);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
function liveWav(samples) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, LIVE_RATE, true); v.setUint32(28, LIVE_RATE * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

function liveStartUtterance(withPreroll) {
  const pre = withPreroll ? live.ring.slice() : [];
  live.utter = pre;
  live.utterLen = pre.reduce((n, c) => n + c.length, 0);
  live.speechMs = 0; live.quietMs = 0; live.idleMs = 0;
  live.spoke = withPreroll;
}

// Appelé ~20 fois par seconde avec le son du micro : c'est ici que l'utilisateur prend la main
function liveOnAudio(raw, ms) {
  const chunk = liveResample(raw, live.ctx.sampleRate);
  live.ring.push(chunk); live.ringLen += chunk.length;
  while (live.ringLen - live.ring[0].length > LIVE_PREROLL_S * LIVE_RATE) live.ringLen -= live.ring.shift().length;
  if (!live.on) return;
  const level = liveRms(raw);

  if (live.state === "speaking") {
    // La voix d'OkapiAI revient un peu dans le micro (écho) : on apprend son niveau pour
    // ne réagir qu'à une vraie voix, plus forte que cet écho. Dès que l'utilisateur parle, il se tait.
    const threshold = Math.max(0.03, live.noise * 3, live.echo * 2.5);
    if (level > threshold) live.bargeMs += ms;
    else { live.bargeMs = 0; live.echo = live.echo * 0.97 + level * 0.03; }
    if (live.bargeMs >= 250) liveBargeIn();
    return;
  }
  if (live.state === "thinking") {
    // Pendant la transcription, on n'interrompt jamais : sinon un bruit ou un « allô ? » annulait
    // la demande en boucle et OkapiAI ne répondait jamais. Pendant que l'IA prépare sa réponse,
    // l'utilisateur peut compléter sa phrase, mais il faut vraiment parler (≥ 0,7 s).
    if (live.phase !== "answer") return;
    if (level > Math.max(0.035, live.noise * 3.5)) live.bargeMs += ms;
    else live.bargeMs = Math.max(0, live.bargeMs - ms);
    if (live.bargeMs >= 700) liveBargeIn();
    return;
  }
  if (live.state === "paused") {
    if (level > Math.max(0.02, live.noise * 2.5)) { live.speechMs += ms; if (live.speechMs > 150) liveListen(true); }
    else live.speechMs = 0;
    return;
  }
  if (live.state !== "listening" || !live.utter) return;

  live.utter.push(chunk); live.utterLen += chunk.length;
  const loud = level > Math.max(0.015, live.noise * 2.5);
  if (loud) { live.speechMs += ms; live.quietMs = 0; if (live.speechMs > 150) live.spoke = true; }
  else if (live.spoke) live.quietMs += ms;
  else live.idleMs += ms;
  if (live.spoke && live.quietMs > LIVE_END_SILENCE_MS) return liveEndUtterance();
  if (live.spoke && live.utterLen > 25 * LIVE_RATE) return liveEndUtterance();   // phrase très longue
  if (!live.spoke && live.idleMs > 15000) { live.utter = null; liveSetState("paused"); }
}

// L'utilisateur parle : OkapiAI lui laisse immédiatement la parole
function liveUsesServerAsr(lang) {
  const caps = state.voiceCaps || { asr: [], auto_detect: [] };
  if (lang === "auto") return (caps.auto_detect || []).length > 1;
  return (caps.asr || []).includes(lang);
}

function liveStopBrowserSR() {
  if (!live.sr) return;
  const sr = live.sr;
  live.sr = null;
  try { sr.abort(); } catch {}
}

function liveBargeIn() {
  const was = live.state;
  live.bargeMs = 0;
  liveStopBrowserSR();
  if (was === "speaking") live.stopPlayback?.({ interrupted: true });
  if (was === "thinking") {
    live.request?.abort();                 // la réponse en préparation est abandonnée…
    live.request = null;                   // …et ce que l'utilisateur ajoute complète sa phrase
  }
  liveListen(true);
}

function liveListen(fromSpeech = false) {
  if (!live.on) return;
  if (!liveUsesServerAsr(live.lang)) return liveBrowserListen();
  liveStartUtterance(fromSpeech);
  liveSetState("listening");
}

function liveBrowserListen() {
  if (!live.on || !BrowserSR) return;
  liveStopBrowserSR();
  const sr = new BrowserSR();
  sr.lang = live.lang === "sw" ? "sw-KE" : "fr-FR";
  sr.interimResults = true;
  sr.continuous = false;
  sr.maxAlternatives = 1;
  live.sr = sr;
  liveSetState("listening", live.lang === "sw"
    ? "Je vous écoute (swahili)…"
    : `Je vous écoute (parlez en français, OkapiAI répond en ${langName(live.lang).toLowerCase()})…`);
  let finalText = "", lastInterim = "";
  sr.onresult = (e) => {
    if (live.sr !== sr || !live.on) return;
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const t = e.results[i][0]?.transcript || "";
      if (e.results[i].isFinal) finalText += (finalText ? " " : "") + t.trim();
      else interim += t;
    }
    lastInterim = interim.trim();
    liveCaption((finalText + " " + interim).trim() || "…");
  };
  sr.onerror = (e) => {
    if (live.sr !== sr || !live.on) return;
    live.sr = null;
    if (e.error === "aborted") return;
    if (e.error === "no-speech") return liveSetState("paused", "Aucun son détecté. Touchez l'orbe pour parler");
    if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      showToast("Micro inaccessible : autorisez l'accès au micro dans le navigateur.", "error");
      return liveStop();
    }
    liveSetState("paused", `⚠️ Micro (${e.error}). Touchez l'orbe pour réessayer`);
  };
  sr.onend = () => {
    if (live.sr !== sr) return;
    live.sr = null;
    if (!live.on) return;
    const text = (finalText || lastInterim).trim();
    if (text) liveSendText(text, live.lang === "auto" ? "ln" : live.lang);
    else if (live.state === "listening") liveSetState("paused", "En pause. Touchez l'orbe pour parler");
  };
  try { sr.start(); }
  catch { live.sr = null; liveSetState("paused", "Touchez l'orbe pour parler"); }
}

async function liveSendText(transcript, lang) {
  if (!live.on) return;
  const ctrl = new AbortController();
  live.request = ctrl;
  live.phase = "answer";
  liveCaption(transcript, "", "");
  liveSetState("thinking", "OkapiAI réfléchit…");
  try {
    const a = await api("/api/converse", { method: "POST", signal: ctrl.signal,
      json: { lang, message: transcript.slice(0, 1000), history: live.history.slice(-20), voice: true } });
    if (live.request !== ctrl || !live.on) return;
    live.request = null;
    liveLog("user", transcript, null, null, null);
    if (!a?.reply) {
      const hint = a?.hint || "Je ne sais pas encore répondre à ça.";
      liveCaption(transcript, hint, "");
      liveLog("bot", hint);
      const interrupted = await liveSpeak(hint, "fr", null, null);
      if (!interrupted && live.on) liveListen();
      return;
    }
    live.history.push({ role: "user", text: transcript }, { role: "assistant", text: a.reply });
    liveCaption(transcript, a.reply, a.reply_fr);
    const interrupted = await liveSpeak(a.reply, lang, a.audio_url || a.tts_url, a.audio_url ? null : a.speech);
    liveLog("bot", a.reply, a.reply_fr, null, interrupted ? "interrompu" : null);
    if (!interrupted && live.on) liveListen();
  } catch (err) {
    if (err.name === "AbortError" || live.request !== ctrl) return;
    live.request = null;
    if (live.on) liveSetState("paused", `⚠️ ${err.message}. Touchez l'orbe pour réessayer`);
  }
}

function liveEndUtterance() {
  let pcm = liveConcat(live.utter, live.utterLen);
  live.utter = null;
  if (live.carry) {                        // phrase précédente + complément, avec une petite pause
    const gap = new Float32Array(Math.round(0.3 * LIVE_RATE));
    pcm = liveConcat([live.carry, gap, pcm], live.carry.length + gap.length + pcm.length);
  }
  // gardée tant que la réponse n'est pas arrivée (au plus 20 s, pour ne pas grossir sans fin)
  live.carry = pcm.length <= 20 * LIVE_RATE ? pcm : null;
  liveSend(pcm);
}

async function liveSend(pcm) {
  if (!live.on) return;
  const ctrl = new AbortController();
  live.request = ctrl;
  live.phase = "transcribe";
  liveSetState("thinking", "Je transcris ce que vous avez dit…");
  liveCaption("…", "", "");
  live.echo = 0; live.bargeMs = 0;
  const form = new FormData();
  form.append("audio", liveWav(pcm), "voix.wav");
  form.append("lang", live.lang);
  let r, a;
  try {
    r = await api("/api/voice/transcribe", { method: "POST", form, signal: ctrl.signal });
    if (live.request !== ctrl) return;
    const lang = r.lang || "ln";
    if (!r.transcript) {                   // rien compris : OkapiAI demande de répéter, dans la langue
      live.carry = null; live.request = null;
      const retry = live.start?.retry?.[lang] || live.start?.retry?.ln;
      liveCaption("", retry?.reply, retry?.reply_fr);
      if (await liveSpeak(retry?.reply, lang, retry?.tts_url)) return;
      return liveListen();
    }
    liveCaption(r.transcript, "", "");
    live.phase = "answer"; live.bargeMs = 0;
    liveSetState("thinking", "OkapiAI réfléchit… (vous pouvez continuer à parler)");
    a = await api("/api/converse", { method: "POST", signal: ctrl.signal,
      json: { lang, message: r.transcript.slice(0, 1000), history: live.history.slice(-20), voice: true } });
    if (live.request !== ctrl) return;
    live.request = null; live.carry = null;   // réponse reçue : la phrase est close
    // Prononciation approximative comprise quand même : on montre aussi ce qui a été entendu,
    // pour que l'apprenant voie la bonne forme
    liveLog("user", r.transcript, null, live.lang === "auto" ? lang : null,
      r.fixes?.length ? `entendu : « ${r.heard} »` : null);
    if (!a?.reply) {
      liveCaption(r.transcript, a?.hint || "Je ne sais pas encore répondre à ça.", "");
      liveLog("bot", a?.hint || "Je ne sais pas encore répondre.");
      return liveListen();
    }
    live.history.push({ role: "user", text: r.transcript }, { role: "assistant", text: a.reply });
    liveCaption(r.transcript, a.reply, a.reply_fr);
    const interrupted = await liveSpeak(a.reply, lang, a.audio_url || a.tts_url, a.audio_url ? null : a.speech);
    liveLog("bot", a.reply, a.reply_fr, null, interrupted ? "interrompu" : null);
    if (!interrupted) liveListen();
  } catch (err) {
    if (err.name === "AbortError" || live.request !== ctrl) return;   // l'utilisateur a repris la parole
    live.request = null; live.carry = null;
    if (live.on) liveSetState("paused", `⚠️ ${err.message}. Parlez ou touchez l'orbe pour réessayer`);
  }
}

// OkapiAI parle. Résout `true` si l'utilisateur l'a interrompu, `false` à la fin normale.
function liveSpeak(text, lang, url, speech) {
  if (!live.on || !text) return Promise.resolve(false);
  liveSetState("speaking");
  live.echo = 0; live.bargeMs = 0;
  return new Promise((resolve) => {
    let done = false;
    const finish = (how) => {
      if (done) return;
      done = true;
      live.player?.pause();
      live.player = null;
      if ("speechSynthesis" in window) speechSynthesis.cancel();
      live.stopPlayback = null;
      resolve(Boolean(how?.interrupted));
    };
    live.stopPlayback = finish;
    // phrase par phrase, et chaque morceau avec la voix de sa langue (mots français -> voix française)
    const plan = speechPlan(text, lang, url, speech);
    if (plan.length) {
      playChunks(plan, (a) => {
        live.player = a;
        if (!a || !live.ctx || !live.playAnalyser) return $("#live-orb").classList.add("no-level");    // voix du navigateur
        $("#live-orb").classList.remove("no-level");
        try { live.ctx.createMediaElementSource(a).connect(live.playAnalyser); }
        catch { $("#live-orb").classList.add("no-level"); }
      }, () => done).then(() => finish());
    } else {
      setTimeout(() => finish(), Math.min(6000, 400 + text.length * 55));  // pas de voix : temps de lecture
    }
  });
}

// ---- Orbe animé ----
function liveAnimate() {
  const orb = $("#live-orb");
  let lvl = 0;
  const level = (an) => { an.getFloatTimeDomainData(live.buf); return liveRms(live.buf); };
  if (live.state === "listening" && live.mic) lvl = Math.min(1, level(live.mic) * 9);
  if (live.state === "speaking" && live.playAnalyser && live.player) lvl = Math.min(1, level(live.playAnalyser) * 6);
  orb.style.setProperty("--lvl", lvl.toFixed(3));
  live.raf = requestAnimationFrame(liveAnimate);
}

async function liveOpenMic() {
  live.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  live.ctx = new AudioContext();
  const src = live.ctx.createMediaStreamSource(live.stream);
  live.mic = live.ctx.createAnalyser();
  live.mic.fftSize = 1024;
  live.buf = new Float32Array(live.mic.fftSize);
  src.connect(live.mic);
  live.playAnalyser = live.ctx.createAnalyser();
  live.playAnalyser.fftSize = 1024;
  live.playAnalyser.connect(live.ctx.destination);
  // capture continue du micro (le nœud doit être relié à la sortie pour fonctionner, à volume nul)
  live.proc = live.ctx.createScriptProcessor(2048, 1, 1);
  const mute = live.ctx.createGain();
  mute.gain.value = 0;
  src.connect(live.proc); live.proc.connect(mute); mute.connect(live.ctx.destination);
  const ms = (2048 / live.ctx.sampleRate) * 1000;
  live.ring = []; live.ringLen = 0;
  live.proc.onaudioprocess = (e) => liveOnAudio(e.inputBuffer.getChannelData(0), ms);
  // bruit de fond : mesuré pendant 0,5 s
  const t0 = performance.now();
  live.noise = 0.004;
  while (performance.now() - t0 < 500) {
    live.mic.getFloatTimeDomainData(live.buf);
    live.noise = Math.max(live.noise, liveRms(live.buf));
    await new Promise((r) => setTimeout(r, 40));
  }
}

function liveCloseMic() {
  cancelAnimationFrame(live.raf); live.raf = null;
  if (live.proc) live.proc.onaudioprocess = null;
  live.stream?.getTracks().forEach((t) => t.stop());
  live.ctx?.close();
  Object.assign(live, { stream: null, ctx: null, mic: null, proc: null, playAnalyser: null, utter: null, ring: [], ringLen: 0 });
}

async function liveBegin() {
  stopSpeaking();
  live.lang = $("#live-lang").value;
  const serverAsr = liveUsesServerAsr(live.lang);
  if (!live.lang || (!serverAsr && !BrowserSR)) {
    return showToast("La reconnaissance vocale n'est pas disponible ici : utilisez Chrome/Edge ou le chat écrit.", "error");
  }
  live.history = []; live.carry = null; live.request = null;
  $("#live-history").innerHTML = "";
  if (serverAsr) {
    try { await liveOpenMic(); }
    catch { return showToast("Micro inaccessible : autorisez l'accès au micro dans le navigateur.", "error"); }
  }
  live.on = true;
  $("#live-start").classList.add("hidden");
  $("#live-end").classList.remove("hidden");
  if (serverAsr) liveAnimate();
  try { live.start = await api(`/api/voice/start?lang=${encodeURIComponent(live.lang)}`); }
  catch { live.start = null; }
  if (!live.on) return;
  if (live.start?.reply) {
    live.history.push({ role: "assistant", text: live.start.reply });
    liveCaption("", live.start.reply, live.start.reply_fr);
    liveLog("bot", live.start.reply, live.start.reply_fr);
    if (await liveSpeak(live.start.reply, live.start.lang, live.start.tts_url)) return;  // interrompu : déjà à l'écoute
  }
  liveListen();
}

function liveStop() {
  if (!live.on && !live.stream && !live.sr) return;
  live.on = false;
  liveStopBrowserSR();
  live.request?.abort(); live.request = null; live.carry = null;
  live.stopPlayback?.();
  liveCloseMic();
  $("#live-start").classList.remove("hidden");
  $("#live-end").classList.add("hidden");
  liveSetState("idle", "Conversation terminée. Appuyez sur « Commencer » pour en démarrer une autre.");
}

function liveFillLangs() {
  const caps = state.voiceCaps || { asr: [], tts: [], auto_detect: [] };
  const opts = [];
  if ((caps.auto_detect || []).length > 1) opts.push(["auto", "🌍 Détection automatique"]);
  for (const l of state.langs.filter((x) => isCongolese(x.code) && (caps.asr.includes(x.code) || BrowserSR))) {
    opts.push([l.code, l.name]);
  }
  $("#live-lang").innerHTML = opts.map(([v, n]) =>
    `<option value="${v}" class="bg-white dark:bg-ink-900 text-slate-900 dark:text-white">${esc(n)}</option>`).join("");
  // Langue choisie la dernière fois, sinon le lingala (la détection automatique reste proposée)
  const saved = prefGet("okapi.liveLang");
  const pick = [saved, "ln", opts[0]?.[0]].find((v) => v && opts.some(([o]) => o === v));
  if (pick) $("#live-lang").value = pick;
  const names = (codes) => codes.filter(isCongolese).map(langName).join(", ") || "aucune";
  const serverAsr = (caps.asr || []).filter(isCongolese);
  const serverTts = (caps.tts || []).filter(isCongolese);
  if (serverAsr.length) {
    const fallback = state.langs.map((l) => l.code).filter((c) => isCongolese(c) && !caps.asr.includes(c));
    $("#live-info").textContent = `Reconnaissance serveur : ${names(serverAsr)} · Voix d'OkapiAI : ${names(serverTts)}. `
      + (fallback.length && BrowserSR ? `${fallback.map(langName).join(" et ")} : mode micro du navigateur.` : "");
  } else if (BrowserSR) {
    $("#live-info").textContent = "Serveur vocal hors ligne : mode micro du navigateur actif (parlez en français ou swahili, OkapiAI répond dans la langue choisie).";
  } else {
    $("#live-info").textContent = "La reconnaissance vocale n'est pas disponible sur ce navigateur/serveur : utilisez Chrome/Edge ou le chat écrit.";
  }
  $("#live-start").disabled = !opts.length;
  $("#live-start").classList.toggle("opacity-50", !opts.length);
}

function initLive() {
  liveFillLangs();
  // La langue se change aussi en pleine conversation : elle vaut dès la phrase suivante
  $("#live-lang").addEventListener("change", async (e) => {
    prefSet("okapi.liveLang", e.target.value);
    if (!live.on) return;
    const prevServer = liveUsesServerAsr(live.lang);
    live.lang = e.target.value; live.carry = null;
    const nextServer = liveUsesServerAsr(live.lang);
    liveStopBrowserSR();
    if (prevServer && !nextServer) liveCloseMic();
    else if (!prevServer && nextServer) {
      try { await liveOpenMic(); liveAnimate(); }
      catch { showToast("Micro inaccessible.", "error"); return liveStop(); }
    }
    showToast(`Langue de la conversation : ${e.target.selectedOptions[0]?.textContent || e.target.value}`);
    if (live.state === "listening" || live.state === "paused") liveListen();
  });
  $("#live-start").addEventListener("click", liveBegin);
  $("#live-end").addEventListener("click", liveStop);
  $("#live-fr").addEventListener("change", () => liveCaption(undefined, undefined, $("#live-bot-fr").textContent));
  $("#live-orb").addEventListener("click", () => {
    if (!live.on) return liveBegin();
    if (live.state === "speaking" || live.state === "thinking") return liveBargeIn();  // « laisse-moi parler »
    if (live.state === "paused") return liveListen();
    if (live.state === "listening") {
      if (live.sr) live.sr.stop();
      else if (live.spoke) liveEndUtterance();                                         // « j'ai fini »
    }
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) liveStop(); });
}

// ---------- Contribuer ----------
const contribRec = { rec: makeRecorder(), blob: null };
const STATUS_LABEL = { collecte: "En collecte", en_attente_admin: "En attente admin", approuve: "Approuvée", rejete: "Rejetée" };
const statusBadge = (s) => {
  const cls = s === "approuve" ? "bg-emerald-100 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
    : s === "rejete" ? "bg-rose-100 dark:bg-rose-500/15 text-rose-700 dark:text-rose-400"
    : "bg-amber-100 dark:bg-amber-500/15 text-amber-800 dark:text-amber-400";
  return `<span class="px-2 py-0.5 rounded-md text-[10px] font-bold whitespace-nowrap ${cls}">${STATUS_LABEL[s] || esc(s)}</span>`;
};
const progressBar = (n, req) => `<div class="w-full h-1.5 rounded-full bg-slate-200 dark:bg-ink-950 overflow-hidden">
  <div class="h-full drc-swoosh rounded-full transition-all" style="width:${Math.min(100, Math.round((n / req) * 100))}%"></div></div>`;
const pairLabel = (p) => p.kind === "dialogue" ? `💬 Dialogue · ${langName(p.source_lang)}` : `${langName(p.source_lang)} → ${langName(p.target_lang)}`;

function resetContribRecorder() {
  contribRec.blob = null;
  $("#contrib-audio").classList.add("hidden");
  $("#contrib-rec-status").textContent = "Optionnel, aide à entraîner la voix";
  $("#contrib-rec-status").classList.remove("text-emerald-600", "dark:text-emerald-400", "font-semibold");
  $("#contrib-rec-btn span").textContent = modeOf("contrib") === "converse"
    ? "Enregistrer la réponse à voix haute" : "Enregistrer la prononciation";
}

function initContribute() {
  $("#contrib-swap").addEventListener("click", () => {
    const src = $("#contrib-form [name=source_lang]");
    const tgt = $("#contrib-form [name=target_lang]");
    [src.value, tgt.value] = [tgt.value, src.value];
  });
  const recBtn = $("#contrib-rec-btn");
  recBtn.addEventListener("click", async () => {
    const label = $("span", recBtn);
    if (!contribRec.rec.active) {
      try { await contribRec.rec.start(); } catch { return showToast("Micro inaccessible.", "error"); }
      label.textContent = "Arrêter l'enregistrement";
      recBtn.classList.add("ring-2", "ring-okapi-red");
      return;
    }
    contribRec.blob = await contribRec.rec.stop();
    recBtn.classList.remove("ring-2", "ring-okapi-red");
    label.textContent = "Réenregistrer";
    const audio = $("#contrib-audio");
    audio.src = URL.createObjectURL(contribRec.blob);
    audio.classList.remove("hidden");
    $("#contrib-rec-status").textContent = "Voix attachée ✓";
    $("#contrib-rec-status").classList.add("text-emerald-600", "dark:text-emerald-400", "font-semibold");
  });

  $('[data-modes="contrib"]').addEventListener("modechange", (e) => {
    if (e.detail === "converse") ensureCongolese($("#contrib-form [name=source_lang]"));
    $("span", recBtn).textContent = e.detail === "converse" ? "Enregistrer la réponse à voix haute" : "Enregistrer la prononciation";
  });

  $("#contrib-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!requireLogin()) return;
    const f = new FormData(e.target);
    if (modeOf("contrib") === "converse") { f.set("kind", "dialogue"); f.set("target_lang", f.get("source_lang")); }
    else f.set("kind", "traduction");
    try {
      let res;
      if (contribRec.blob) {
        f.append("audio", contribRec.blob, `voix.${extFor(contribRec.blob)}`);
        res = await api("/api/contributions/voice", { method: "POST", form: f });
      } else {
        res = await api("/api/contributions/text", { method: "POST", json: Object.fromEntries(f) });
      }
      showToast(res.message, "success");
      $("#contrib-form [name=source_text]").value = "";
      $("#contrib-form [name=target_text]").value = "";
      resetContribRecorder();
      loadProposals(); loadMine();
    } catch (err) { showToast(err.message, "error"); }
  });
  $("#prop-filter").addEventListener("change", loadProposals);
}

async function loadProposals() {
  const el = $("#proposals");
  const lang = $("#prop-filter").value;
  try {
    const list = await api(`/api/contributions/proposals${lang ? `?lang=${lang}` : ""}`);
    el.innerHTML = list.length ? list.map((p) => `
      <div class="p-3.5 rounded-xl bg-slate-50 dark:bg-ink-900/80 border border-slate-200 dark:border-okapi-blue/15 space-y-2.5">
        <div class="flex items-center justify-between gap-2">
          <span class="text-[11px] font-bold text-blue-700 dark:text-okapi-cyan">${esc(pairLabel(p))}</span>
          <span class="text-[11px] text-slate-500 dark:text-slate-400 font-semibold">${p.support}/${p.required} personnes</span>
        </div>
        <div class="text-xs space-y-1">
          <p class="text-slate-900 dark:text-slate-200 font-semibold">« ${esc(p.source_text)} »</p>
          <p class="text-slate-600 dark:text-slate-400">→ ${p.kind === "dialogue" ? "réponse : " : ""}« ${esc(p.target_text)} »</p>
        </div>
        ${progressBar(p.support, p.required)}
        <div class="flex justify-end pt-1">
          ${p.voted
            ? `<span class="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400" title="Un seul vote par personne">✓ Déjà confirmé</span>`
            : `<button type="button" data-confirm="${p.id}" class="${smallBtn}">✓ Je confirme</button>`}
        </div>
      </div>`).join("")
      : `<p class="text-center py-6 text-xs text-slate-400 dark:text-slate-500 border border-dashed border-slate-300 dark:border-okapi-blue/25 rounded-xl">Aucune proposition en cours. Soyez le premier à contribuer !</p>`;
    $$("[data-confirm]", el).forEach((b) => (b.onclick = async () => {
      if (!requireLogin()) return;
      b.disabled = true;
      try {
        const r = await api(`/api/contributions/proposals/${b.dataset.confirm}/confirm`, { method: "POST", form: new FormData() });
        showToast(r.message, "success");
        loadProposals(); loadMine();
      } catch (err) { b.disabled = false; showToast(err.message, "error"); }
    }));
  } catch (err) { el.innerHTML = `<p class="text-xs text-okapi-red">⚠️ ${esc(err.message)}</p>`; }
}

async function loadMine() {
  const el = $("#mine");
  if (!state.user) {
    $("#mine-count").textContent = "0";
    el.innerHTML = `<p class="text-xs text-slate-500 dark:text-slate-400">Connectez-vous pour voir vos contributions.</p>`;
    return;
  }
  try {
    const list = await api("/api/contributions/mine");
    $("#mine-count").textContent = list.length;
    el.innerHTML = list.length ? list.map((c) => `
      <div class="p-3 rounded-xl bg-slate-50 dark:bg-ink-900/60 border border-slate-200 dark:border-white/5 flex items-center justify-between gap-3 text-xs">
        <div class="min-w-0">
          <p class="text-slate-800 dark:text-slate-200 font-semibold truncate">${c.type === "dialogue" ? "💬 " : ""}${c.kind === "voix" ? "🎙️ " : ""}${esc(c.source_text)}</p>
          <p class="text-slate-500 truncate">${esc(c.target_text)}</p>
          ${c.audio_url ? `<audio controls preload="none" src="${esc(withToken(c.audio_url))}" class="mt-1 h-7 max-w-[200px]"></audio>` : ""}
        </div>
        ${c.status === "collecte"
          ? `<span class="px-2 py-0.5 rounded-md text-[10px] font-bold whitespace-nowrap bg-amber-100 dark:bg-amber-500/15 text-amber-800 dark:text-amber-400">${c.support}/${c.required}</span>`
          : statusBadge(c.status)}
      </div>`).join("")
      : `<p class="text-xs text-slate-500 dark:text-slate-400">Vous n'avez encore rien envoyé.</p>`;
  } catch (err) { el.innerHTML = `<p class="text-xs text-okapi-red">⚠️ ${esc(err.message)}</p>`; }
}
tabLoaders.contribute = () => { loadProposals(); loadMine(); };

// ---------- Apprendre : cartes mémoire, quiz rapide, jeu de mémoire ----------
// Pas de voix automatique : on écoute en cliquant (phrase validée = voix d'un locuteur, sinon voix d'OkapiAI).
const learnState = { mode: "cards", cards: [], index: 0, flipped: false };
const learnLang = () => $("#learn-lang").value;
const learnTheme = () => $("#learn-theme").value;
const themeQS = () => (learnTheme() ? `&theme=${encodeURIComponent(learnTheme())}` : "");
const listenBtn = (url, label = "Écouter", extra = "") => (url
  ? `<button type="button" class="l-listen ${smallBtn} ${extra}" data-url="${esc(url)}"><i data-lucide="volume-2" class="w-3.5 h-3.5"></i>${label}</button>` : "");
const bindListen = (root) => $$(".l-listen", root).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); playUrl(b.dataset.url); }));
const bestKey = (game) => `okapi.best.${game}.${learnLang()}.${learnTheme() || "tous"}`;
const learnError = (msg) => {
  $("#learn-area").innerHTML = `<div class="text-center max-w-md space-y-3">
    <div class="mx-auto w-12 h-12 rounded-2xl bg-blue-100 dark:bg-okapi-blue/15 flex items-center justify-center text-okapi-blue dark:text-okapi-cyan"><i data-lucide="sprout" class="w-6 h-6"></i></div>
    <p class="font-display font-bold text-lg text-slate-900 dark:text-white">${esc(msg)}</p>
    <p class="text-sm text-slate-600 dark:text-slate-400">Choisissez un autre thème, ou contribuez pour ajouter des mots !</p></div>`;
  icons();
};
const learnBtn = "px-5 py-2.5 rounded-xl bg-gradient-to-r from-okapi-blue to-blue-600 text-white text-sm font-bold shadow-md shadow-okapi-blue/25 transition-colors cursor-pointer";
const learnBtn2 = "px-4 py-2.5 rounded-xl bg-white hover:bg-slate-100 dark:bg-white/5 dark:hover:bg-white/10 border border-slate-300 dark:border-okapi-blue/20 text-sm font-semibold text-slate-700 dark:text-slate-200 transition-colors cursor-pointer";

function setLearnMode(mode) {
  learnState.mode = mode;
  [["cards", "#learn-cards-btn"], ["quiz", "#learn-quiz-btn"], ["memory", "#learn-memory-btn"]]
    .forEach(([m, sel]) => $(sel).classList.toggle("active", m === mode));
}

async function loadThemes() {
  const sel = $("#learn-theme"), keep = sel.value;
  let list = [];
  try { list = await api(`/api/learn/themes?lang=${learnLang()}`); } catch { /* thèmes indisponibles : « Tous » */ }
  const optCls = 'class="bg-white dark:bg-ink-900 text-slate-900 dark:text-white"';
  sel.innerHTML = `<option value="" ${optCls}>Tous les thèmes</option>` +
    list.map((t) => `<option value="${esc(t.theme)}" ${optCls}>${esc(t.theme)} (${t.count})</option>`).join("");
  if (list.some((t) => t.theme === keep)) sel.value = keep;
}

// ----- Cartes mémoire -----
async function showCards() {
  setLearnMode("cards");
  try { learnState.cards = await api(`/api/learn/cards?lang=${learnLang()}&limit=20${themeQS()}`); }
  catch (err) { return learnError(err.message); }
  learnState.index = 0; learnState.flipped = false;
  if (!learnState.cards.length) return learnError(`Pas encore de mots en ${langName(learnLang())}`);
  renderCard();
}

function renderCard() {
  const area = $("#learn-area"), cards = learnState.cards, c = cards[learnState.index];
  const flipped = learnState.flipped;
  area.innerHTML = `<div class="w-full max-w-md space-y-6 text-center">
    <div class="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400 font-semibold">
      <span>Carte ${learnState.index + 1} sur ${cards.length}</span>
      <span class="text-amber-600 dark:text-amber-400">Cliquez sur la carte pour la retourner</span>
    </div>
    <div id="flashcard" class="cursor-pointer relative w-full min-h-56 rounded-2xl bg-gradient-to-br from-white via-blue-50/70 to-sky-100/80 dark:from-ink-800 dark:to-ink-950 border-2 border-blue-200 dark:border-okapi-blue/30 hover:border-okapi-blue dark:hover:border-okapi-yellow/60 p-6 flex flex-col items-center justify-center shadow-lg transition-all duration-300">
      <span class="text-[11px] uppercase tracking-widest font-extrabold text-amber-600 dark:text-okapi-yellow mb-3">${esc(langName(flipped ? c.meaning_lang : c.lang))}</span>
      <p class="font-display font-bold text-xl sm:text-2xl text-slate-900 dark:text-white">${esc(flipped ? c.meaning : c.text)}</p>
      ${c.source ? `<span class="mt-3 text-[10px] text-slate-400">${esc(c.source)}</span>` : ""}
    </div>
    <div>${listenBtn(c.audio_url || c.tts_url, c.audio_url ? "Écouter (voix d'un locuteur)" : "Écouter la prononciation")}</div>
    <div class="flex items-center justify-center gap-3">
      <button type="button" id="prev-card" class="${learnBtn2}">← Précédente</button>
      <button type="button" id="next-card" class="${learnBtn}">Suivante →</button>
    </div>
  </div>`;
  icons(); bindListen(area);
  $("#flashcard").onclick = () => { learnState.flipped = !learnState.flipped; renderCard(); };
  $("#prev-card").onclick = () => { learnState.index = (learnState.index - 1 + cards.length) % cards.length; learnState.flipped = false; renderCard(); };
  $("#next-card").onclick = () => { learnState.index = (learnState.index + 1) % cards.length; learnState.flipped = false; renderCard(); };
}

// ----- Quiz rapide -----
const quiz = { questions: [], i: 0, score: 0, streak: 0, bestStreak: 0, mistakes: [] };

function showQuizStart() {
  setLearnMode("quiz");
  const best = prefGet(bestKey("quiz"));
  $("#learn-area").innerHTML = `<div class="w-full max-w-md text-center space-y-5">
    <div class="mx-auto w-14 h-14 rounded-2xl bg-amber-100 dark:bg-okapi-yellow/15 flex items-center justify-center text-amber-700 dark:text-okapi-yellow"><i data-lucide="zap" class="w-7 h-7"></i></div>
    <div>
      <p class="font-display font-bold text-2xl text-slate-900 dark:text-white">Quiz rapide · ${esc(langName(learnLang()))}</p>
      <p class="mt-1 text-sm text-slate-600 dark:text-slate-400">10 questions : traduire un mot, trouver son sens, et reconnaître un mot <b>à l'oreille</b>.</p>
      <p class="mt-1 text-xs text-slate-500 dark:text-slate-400">Thème : ${esc(learnTheme() || "tous les thèmes")}${best ? ` · Meilleur score : ${esc(best)}/10` : ""}</p>
    </div>
    <button type="button" id="quiz-start" class="${learnBtn} text-base px-7 py-3">Commencer</button>
  </div>`;
  icons();
  $("#quiz-start").onclick = startQuiz;
}

async function startQuiz() {
  let r;
  try { r = await api(`/api/learn/quick-quiz?lang=${learnLang()}&n=10${themeQS()}`); }
  catch (err) { return learnError(err.message); }
  Object.assign(quiz, { questions: r.questions, i: 0, score: 0, streak: 0, bestStreak: 0, mistakes: [] });
  renderQuestion();
}

function renderQuestion() {
  const q = quiz.questions[quiz.i], n = quiz.questions.length, lang = langName(learnLang());
  const title = {
    traduire: `Comment dit-on <span class="text-blue-800 dark:text-okapi-yellow">« ${esc(q.prompt)} »</span> en ${esc(lang.toLowerCase())} ?`,
    sens: `Que veut dire <span class="text-blue-800 dark:text-okapi-yellow">« ${esc(q.prompt)} »</span> ?`,
    ecoute: "Écoutez, puis trouvez le sens",
  }[q.kind];
  const audio = q.audio_url || q.tts_url;
  $("#learn-area").innerHTML = `<div class="w-full max-w-lg space-y-5">
    <div class="flex items-center justify-between text-xs font-bold">
      <span class="text-slate-500 dark:text-slate-400">Question ${quiz.i + 1} / ${n}</span>
      <span class="flex gap-2">
        ${quiz.streak >= 2 ? `<span class="px-2.5 py-1 rounded-full bg-amber-100 dark:bg-okapi-yellow/15 text-amber-700 dark:text-okapi-yellow">🔥 ${quiz.streak} d'affilée</span>` : ""}
        <span class="px-2.5 py-1 rounded-full bg-emerald-100 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-400">Score : ${quiz.score}</span>
      </span>
    </div>
    <div class="h-1.5 rounded-full bg-slate-200 dark:bg-white/10 overflow-hidden"><div class="h-full bg-okapi-blue dark:bg-okapi-yellow transition-all" style="width:${(quiz.i / n) * 100}%"></div></div>
    <div class="p-6 rounded-2xl bg-blue-50/70 dark:bg-ink-900/90 border border-blue-200 dark:border-okapi-blue/25 text-center space-y-3">
      <h3 class="font-display font-bold text-xl text-slate-900 dark:text-white">${title}</h3>
      ${q.kind === "ecoute"
        ? `<button type="button" class="l-listen mx-auto w-16 h-16 rounded-full bg-okapi-blue hover:bg-blue-700 text-white flex items-center justify-center shadow-lg cursor-pointer" data-url="${esc(audio)}" title="Écouter"><i data-lucide="volume-2" class="w-7 h-7"></i></button>
           <p class="text-xs text-slate-500 dark:text-slate-400">Cliquez pour écouter, autant de fois que vous voulez</p>`
        : q.kind === "sens" ? listenBtn(audio) : ""}
    </div>
    <div class="grid sm:grid-cols-2 gap-2.5">${q.choices.map((c, i) => `
      <button type="button" data-i="${i}" class="quiz-opt w-full text-left p-4 rounded-xl bg-white hover:bg-blue-50 dark:bg-ink-900 dark:hover:bg-ink-800 border border-slate-200 dark:border-okapi-blue/20 hover:border-okapi-blue text-sm font-semibold text-slate-800 dark:text-slate-200 transition-all cursor-pointer"><span class="text-slate-400 mr-2">${i + 1}</span>${esc(c)}</button>`).join("")}
    </div>
    <div id="quiz-feedback"></div>
  </div>`;
  icons(); bindListen($("#learn-area"));
  $$(".quiz-opt").forEach((btn) => (btn.onclick = () => answerQuestion(btn)));
}

function answerQuestion(btn) {
  const q = quiz.questions[quiz.i], ok = q.choices[btn.dataset.i] === q.answer;
  $$(".quiz-opt").forEach((b) => {
    b.disabled = true; b.classList.remove("hover:bg-blue-50", "dark:hover:bg-ink-800", "cursor-pointer");
    if (q.choices[b.dataset.i] === q.answer) b.classList.add("!bg-emerald-100", "dark:!bg-emerald-500/20", "!border-emerald-500");
  });
  if (ok) { quiz.score += 1; quiz.streak += 1; quiz.bestStreak = Math.max(quiz.bestStreak, quiz.streak); }
  else { quiz.streak = 0; quiz.mistakes.push(q); btn.classList.add("!bg-rose-100", "dark:!bg-rose-500/20", "!border-rose-500"); }
  const last = quiz.i + 1 >= quiz.questions.length;
  $("#quiz-feedback").innerHTML = `<div class="p-4 rounded-xl ${ok ? "bg-emerald-50 dark:bg-emerald-500/10 border-emerald-200 dark:border-emerald-500/30" : "bg-rose-50 dark:bg-rose-500/10 border-rose-200 dark:border-rose-500/30"} border flex flex-wrap items-center justify-between gap-3">
      <div class="text-sm">
        <p class="font-bold ${ok ? "text-emerald-700 dark:text-emerald-400" : "text-rose-700 dark:text-rose-400"}">${ok ? "Bonne réponse !" : "Pas tout à fait."}</p>
        <p class="text-slate-700 dark:text-slate-200"><b>${esc(q.word)}</b> = ${esc(q.fr)}</p>
        <p class="text-[10px] text-slate-400">${esc(q.source)}</p>
      </div>
      <div class="flex gap-2">${listenBtn(q.audio_url || q.tts_url)}<button type="button" id="quiz-next" class="${learnBtn}">${last ? "Voir mon score" : "Suivante →"}</button></div>
    </div>`;
  icons(); bindListen($("#quiz-feedback"));
  $("#quiz-next").onclick = () => { quiz.i += 1; last ? quizResult() : renderQuestion(); };
  $("#quiz-next").focus();
}

function quizResult() {
  const n = quiz.questions.length, s = quiz.score, key = bestKey("quiz");
  const best = Number(prefGet(key) || 0), record = s > best;
  if (record) prefSet(key, String(s));
  const msg = s === n ? "Parfait !" : s >= n * 0.7 ? "Très bien !" : s >= n * 0.4 ? "Pas mal, continuez !" : "Courage, on recommence ?";
  $("#learn-area").innerHTML = `<div class="w-full max-w-lg text-center space-y-5">
    <p class="text-5xl">${s === n ? "🏆" : s >= n * 0.7 ? "🎉" : "💪"}</p>
    <div>
      <p class="font-display font-bold text-3xl text-slate-900 dark:text-white">${s} / ${n}</p>
      <p class="mt-1 font-semibold text-slate-700 dark:text-slate-200">${msg}</p>
      <p class="mt-1 text-xs text-slate-500 dark:text-slate-400">Meilleure série : ${quiz.bestStreak} d'affilée${record ? " · Nouveau record !" : best ? ` · Record : ${best}/${n}` : ""}</p>
    </div>
    ${quiz.mistakes.length ? `<div class="text-left rounded-2xl border border-slate-200 dark:border-okapi-blue/20 p-4">
      <p class="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">À revoir</p>
      <ul class="divide-y divide-slate-200 dark:divide-white/10">${quiz.mistakes.map((q) => `<li class="py-2 flex items-center justify-between gap-3 text-sm">
        <span><b class="text-slate-900 dark:text-white">${esc(q.word)}</b> <span class="text-slate-500 dark:text-slate-400">= ${esc(q.fr)}</span></span>
        ${listenBtn(q.audio_url || q.tts_url)}</li>`).join("")}</ul></div>` : ""}
    <div class="flex justify-center gap-3">
      <button type="button" id="quiz-again" class="${learnBtn}">Rejouer</button>
      <button type="button" id="quiz-memory" class="${learnBtn2}">Jeu de mémoire</button>
    </div>
  </div>`;
  icons(); bindListen($("#learn-area"));
  $("#quiz-again").onclick = startQuiz;
  $("#quiz-memory").onclick = showMemory;
}

// ----- Jeu de mémoire : retrouver les paires français / langue -----
const memo = { cards: [], open: [], found: 0, moves: 0, start: 0, timer: null, pairs: [] };

async function showMemory() {
  setLearnMode("memory");
  clearInterval(memo.timer);
  let r;
  try { r = await api(`/api/learn/memory?lang=${learnLang()}&pairs=6${themeQS()}`); }
  catch (err) { return learnError(err.message); }
  memo.pairs = r.pairs;
  memo.cards = r.pairs.flatMap((p) => [{ id: p.id, side: "fr", text: p.fr }, { id: p.id, side: "word", text: p.word }]);
  for (let i = memo.cards.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [memo.cards[i], memo.cards[j]] = [memo.cards[j], memo.cards[i]]; }
  Object.assign(memo, { open: [], found: 0, moves: 0, start: 0, lock: false });
  renderMemory();
}

function renderMemory() {
  const best = prefGet(bestKey("memory")), lang = langName(learnLang());
  $("#learn-area").innerHTML = `<div class="w-full max-w-2xl space-y-4">
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs font-bold">
      <span class="text-slate-500 dark:text-slate-400">Retrouvez chaque mot ${esc(lang.toLowerCase())} et son sens en français</span>
      <span class="flex gap-2">
        <span class="px-2.5 py-1 rounded-full bg-blue-100 dark:bg-okapi-blue/15 text-blue-800 dark:text-okapi-cyan">Coups : <span id="memo-moves">${memo.moves}</span></span>
        <span class="px-2.5 py-1 rounded-full bg-slate-100 dark:bg-white/10 text-slate-700 dark:text-slate-200">⏱ <span id="memo-time">0</span> s</span>
        ${best ? `<span class="px-2.5 py-1 rounded-full bg-amber-100 dark:bg-okapi-yellow/15 text-amber-700 dark:text-okapi-yellow">Record : ${esc(best)} coups</span>` : ""}
      </span>
    </div>
    <div id="memo-grid" class="grid grid-cols-3 sm:grid-cols-4 gap-2.5">${memo.cards.map((c, i) => `
      <button type="button" data-i="${i}" class="memo-card relative h-24 sm:h-28 rounded-xl border-2 border-blue-200 dark:border-okapi-blue/30 bg-gradient-to-br from-okapi-blue to-blue-800 text-white font-display font-bold text-2xl flex items-center justify-center p-2 transition-all cursor-pointer hover:scale-[1.02] shadow-sm">?</button>`).join("")}
    </div>
  </div>`;
  $$(".memo-card").forEach((b) => (b.onclick = () => flipMemo(Number(b.dataset.i))));
}

function showMemoFace(i, state) {
  const c = memo.cards[i], b = $(`.memo-card[data-i="${i}"]`);
  if (state === "hidden") {
    b.className = "memo-card relative h-24 sm:h-28 rounded-xl border-2 border-blue-200 dark:border-okapi-blue/30 bg-gradient-to-br from-okapi-blue to-blue-800 text-white font-display font-bold text-2xl flex items-center justify-center p-2 transition-all cursor-pointer hover:scale-[1.02] shadow-sm";
    b.innerHTML = "?";
    return;
  }
  const found = state === "found";
  b.className = `memo-card relative h-24 sm:h-28 rounded-xl border-2 flex flex-col items-center justify-center p-2 text-center transition-all shadow-sm ${found
    ? "border-emerald-500 bg-emerald-50 dark:bg-emerald-500/15" : "border-okapi-blue bg-white dark:bg-ink-800"}`;
  const pair = memo.pairs.find((p) => p.id === c.id);
  const pairAudio = pair?.audio_url || pair?.tts_url;
  b.innerHTML = `<span class="text-[9px] uppercase tracking-widest font-extrabold ${c.side === "fr" ? "text-slate-400" : "text-amber-600 dark:text-okapi-yellow"}">${c.side === "fr" ? "Français" : esc(langName(learnLang()))}</span>
    <span class="mt-1 text-sm sm:text-base font-bold leading-tight text-slate-900 dark:text-white break-words">${esc(c.text)}</span>
    ${found && c.side === "word" && pairAudio ? `<span class="l-listen absolute top-1 right-1 w-6 h-6 rounded-full bg-amber-100 dark:bg-okapi-yellow/20 text-amber-800 dark:text-okapi-yellow flex items-center justify-center cursor-pointer" data-url="${esc(pairAudio)}" title="Écouter"><i data-lucide="volume-2" class="w-3.5 h-3.5"></i></span>` : ""}`;
  icons(); bindListen(b);
}

function flipMemo(i) {
  const c = memo.cards[i];
  if (memo.lock || c.found || memo.open.includes(i)) return;
  if (!memo.start) {
    memo.start = Date.now();
    memo.timer = setInterval(() => { const t = $("#memo-time"); if (t) t.textContent = Math.round((Date.now() - memo.start) / 1000); }, 500);
  }
  memo.open.push(i);
  showMemoFace(i, "open");
  if (memo.open.length < 2) return;
  memo.moves += 1; $("#memo-moves").textContent = memo.moves;
  const [a, b] = memo.open.map((k) => memo.cards[k]);
  if (a.id === b.id && a.side !== b.side) {
    a.found = b.found = true;
    memo.open.forEach((k) => showMemoFace(k, "found"));
    memo.open = []; memo.found += 1;
    if (memo.found === memo.pairs.length) setTimeout(memoryResult, 500);
  } else {
    memo.lock = true;
    setTimeout(() => { memo.open.forEach((k) => showMemoFace(k, "hidden")); memo.open = []; memo.lock = false; }, 1000);
  }
}

function memoryResult() {
  clearInterval(memo.timer);
  const secs = Math.round((Date.now() - memo.start) / 1000), key = bestKey("memory");
  const best = Number(prefGet(key) || 0), record = !best || memo.moves < best;
  if (record) prefSet(key, String(memo.moves));
  const perfect = memo.moves === memo.pairs.length;
  $("#learn-area").innerHTML = `<div class="w-full max-w-lg text-center space-y-5">
    <p class="text-5xl">${perfect ? "🏆" : "🧠"}</p>
    <div>
      <p class="font-display font-bold text-2xl text-slate-900 dark:text-white">Bravo, toutes les paires trouvées !</p>
      <p class="mt-1 text-sm text-slate-600 dark:text-slate-300">${memo.moves} coups · ${secs} secondes${record ? " · Nouveau record !" : ` · Record : ${best} coups`}</p>
    </div>
    <div class="text-left rounded-2xl border border-slate-200 dark:border-okapi-blue/20 p-4">
      <p class="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">Les mots du jeu</p>
      <ul class="divide-y divide-slate-200 dark:divide-white/10">${memo.pairs.map((p) => `<li class="py-2 flex items-center justify-between gap-3 text-sm">
        <span><b class="text-slate-900 dark:text-white">${esc(p.word)}</b> <span class="text-slate-500 dark:text-slate-400">= ${esc(p.fr)}</span></span>
        ${listenBtn(p.audio_url || p.tts_url)}</li>`).join("")}</ul></div>
    <div class="flex justify-center gap-3">
      <button type="button" id="memo-again" class="${learnBtn}">Rejouer</button>
      <button type="button" id="memo-quiz" class="${learnBtn2}">Quiz rapide</button>
    </div>
  </div>`;
  icons(); bindListen($("#learn-area"));
  $("#memo-again").onclick = showMemory;
  $("#memo-quiz").onclick = showQuizStart;
}

const showLearn = () => ({ quiz: showQuizStart, memory: showMemory }[learnState.mode] || showCards)();

function initLearn() {
  $("#learn-cards-btn").addEventListener("click", showCards);
  $("#learn-quiz-btn").addEventListener("click", showQuizStart);
  $("#learn-memory-btn").addEventListener("click", showMemory);
  $("#learn-lang").addEventListener("change", async () => { await loadThemes(); showLearn(); });
  $("#learn-theme").addEventListener("change", showLearn);
}
tabLoaders.learn = async () => { clearInterval(memo.timer); await loadThemes(); showLearn(); };

// ---------- Admin ----------
const adminCard = "glass-panel rounded-2xl p-4 sm:p-5";
const EMPTY_ADMIN = {
  en_attente_admin: (s) => `Aucune proposition n'attend votre validation.<br>
    Une proposition arrive ici quand <b>${s.min_similar} personnes différentes</b> ont envoyé une traduction ou un dialogue similaire.
    ${s.propositions.collecte ? `<br>${s.propositions.collecte} proposition(s) en cours de collecte : choisissez « En collecte » pour les voir.`
      : "<br>Aucune contribution pour l'instant : commencez par l'onglet « Contribuer »."}`,
  collecte: () => "Aucune proposition en cours de collecte.",
  approuve: () => "Aucune proposition approuvée pour l'instant.",
  rejete: () => "Aucune proposition rejetée.",
};

async function loadAdmin() {
  if (!state.user?.is_admin) {
    $("#admin-stats").innerHTML = "";
    $("#admin-list").innerHTML = `<div class="${adminCard} text-center text-sm text-slate-600 dark:text-slate-300">🔒 Connectez-vous avec un compte administrateur pour accéder à ce panneau.</div>`;
    return;
  }
  $("#admin-list").innerHTML = `<div class="${adminCard} text-center text-sm text-slate-500">Chargement…</div>`;
  try { await renderAdmin(); }
  catch (err) {
    $("#admin-list").innerHTML = `<div class="${adminCard} text-center space-y-3">
      <p class="text-sm text-okapi-red font-semibold">⚠️ Impossible de charger le panneau admin : ${esc(err.message)}</p>
      <button type="button" id="admin-retry" class="${smallBtn}">Réessayer</button></div>`;
    $("#admin-retry").onclick = loadAdmin;
  }
}

async function renderAdmin() {
  const s = await api("/api/admin/stats");
  state.minSimilar = s.min_similar;
  const P = s.propositions;
  const stat = (label, value, color, sub) => `<div class="glass-panel rounded-2xl p-4">
      <p class="text-xs font-semibold text-slate-500 dark:text-slate-400">${label}</p>
      <p class="font-display font-black text-2xl ${color} mt-1">${value}</p>
      <span class="text-[11px] text-slate-500 dark:text-slate-400">${sub}</span></div>`;
  $("#admin-stats").innerHTML = [
    stat("Dataset de collecte", s.dataset_collecte, "text-slate-900 dark:text-white", `dont ${s.contributions_voix} avec voix`),
    stat("En attente admin", P.en_attente_admin, "text-amber-600 dark:text-okapi-yellow", `Seuil ≥ ${s.min_similar} atteint`),
    stat("Dataset d'entraînement", s.dataset_entrainement, "text-emerald-600 dark:text-emerald-400", "Prêt pour l'entraînement"),
    stat("Utilisateurs", s.users, "text-okapi-blue", `${P.collecte} proposition(s) en collecte`),
  ].join("");

  const status = $("#admin-status").value;
  const list = await api(`/api/admin/propositions?status=${status}`);
  const pending = status === "en_attente_admin";
  const field = "w-full bg-white dark:bg-ink-900 border border-slate-300 dark:border-okapi-blue/25 rounded-lg px-3 py-2 text-sm text-slate-900 dark:text-white focus:outline-none focus:border-okapi-blue";
  $("#admin-list").innerHTML = list.length ? list.map((p) => `
    <div class="${adminCard} space-y-3" data-pid="${p.id}">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="text-xs font-bold text-amber-600 dark:text-amber-400">#${p.id} · ${esc(pairLabel(p))}${p.kind === "dialogue" ? " (message → réponse)" : ""}</span>
        <span class="text-[11px] px-2 py-0.5 rounded-full bg-slate-100 dark:bg-white/5 text-slate-600 dark:text-slate-400 font-semibold">${p.support}/${p.required} contributeurs</span>
      </div>
      ${pending ? `<div class="grid gap-2"><input class="a-src ${field}" value="${esc(p.source_text)}"><input class="a-tgt ${field}" value="${esc(p.target_text)}"></div>`
        : `<div><p class="text-sm font-bold text-slate-900 dark:text-white">« ${esc(p.source_text)} »</p><p class="text-sm text-slate-600 dark:text-slate-400">→ « ${esc(p.target_text)} »</p></div>`}
      <p class="text-xs text-slate-500 dark:text-slate-400">Variantes : ${p.variants.map((v) => `« ${esc(v.source_text)} » → « ${esc(v.target_text)} » (×${v.count})`).join(" · ")}</p>
      ${p.audios.map((a) => `<div class="flex items-center gap-2 text-xs text-slate-500">🎙️ ${esc(a.user)} <audio controls preload="none" src="${esc(withToken(a.url))}" class="h-8"></audio></div>`).join("")}
      ${pending ? `<div class="flex flex-wrap gap-2 pt-1">
        <button type="button" data-act="approve" class="px-3.5 py-2 rounded-xl bg-emerald-100 hover:bg-emerald-200 dark:bg-emerald-500/20 dark:hover:bg-emerald-500/30 text-emerald-800 dark:text-emerald-400 border border-emerald-300 dark:border-emerald-500/30 text-xs font-bold transition-colors cursor-pointer">✓ Approuver → dataset d'entraînement</button>
        <button type="button" data-act="reject" class="px-3.5 py-2 rounded-xl bg-rose-100 hover:bg-rose-200 dark:bg-rose-500/15 dark:hover:bg-rose-500/25 text-rose-800 dark:text-rose-400 border border-rose-300 dark:border-rose-500/30 text-xs font-bold transition-colors cursor-pointer">✕ Rejeter</button>
      </div>` : ""}
    </div>`).join("")
    : `<div class="${adminCard} p-8 text-center text-sm text-slate-500 dark:text-slate-400 leading-relaxed">${EMPTY_ADMIN[status]?.(s) || "Rien à afficher."}</div>`;

  $$("#admin-list [data-act]").forEach((b) => (b.onclick = async () => {
    const card = b.closest("[data-pid]");
    let json;
    if (b.dataset.act === "approve") {
      json = { source_text: $(".a-src", card).value.trim(), target_text: $(".a-tgt", card).value.trim() };
      if (!json.source_text || !json.target_text) return showToast("Les deux textes sont obligatoires.", "error");
    } else {
      const note = prompt("Raison du rejet (optionnel) :", "");
      if (note === null) return;  // « Annuler » : on ne rejette pas
      json = { note: note.trim() || null };
    }
    $$("button", card).forEach((x) => (x.disabled = true));
    try {
      await api(`/api/admin/propositions/${card.dataset.pid}/${b.dataset.act}`, { method: "POST", json });
      showToast(b.dataset.act === "approve" ? "Ajoutée au dataset d'entraînement." : "Proposition rejetée.", b.dataset.act === "approve" ? "success" : "info");
    } catch (err) { showToast(err.message, "error"); }
    loadAdmin();
  }));
}

function initAdmin() {
  $("#admin-status").addEventListener("change", loadAdmin);
  $("#admin-export").addEventListener("click", async () => {
    const res = await fetch("/api/admin/export/entrainement.jsonl", { headers: { Authorization: `Bearer ${state.token}` } });
    if (!res.ok) return showToast(`Export impossible (erreur ${res.status}). Reconnectez-vous puis réessayez.`, "error");
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(await res.blob()), download: "okapi_entrainement.jsonl" });
    document.body.appendChild(a); a.click(); a.remove();
    showToast("Dataset d'entraînement exporté.", "success");
  });
}
tabLoaders.admin = loadAdmin;

// ---------- État du serveur ----------
function setApiStatus(ok) {
  const el = $("#api-status");
  el.className = `${ok ? "text-emerald-600 dark:text-emerald-400" : "text-okapi-red"} flex items-center gap-1.5 font-semibold`;
  el.innerHTML = `<span class="w-1.5 h-1.5 rounded-full ${ok ? "bg-emerald-500" : "bg-okapi-red"}"></span>${ok ? "API connectée" : "API injoignable"}`;
}

// ---------- Démarrage ----------
document.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  initLoginDialog();
  initNavigation();
  renderAccount();
  try {
    state.langs = await api("/api/languages");
    state.voiceCaps = await api("/api/voice/capabilities").catch(() => null);
    setApiStatus(true);
  } catch {
    setApiStatus(false);
    showToast("Le serveur OkapiAI ne répond pas.", "error");
    return;
  }
  fillLangSelects();
  initModes();
  initChat();
  initLive();
  initContribute();
  initLearn();
  initAdmin();
  icons();

  api("/api/features").then((f) => {
    state.features = f;
    if (f.min_similar) {
      state.minSimilar = f.min_similar;
      $$(".min-similar").forEach((el) => (el.textContent = String(f.min_similar)));
    }
    $("#ai-badge-text").textContent = f.ai_conversation ? "IA active" : "Réponses du dataset";
    $("#ai-badge").title = f.ai_conversation ? "Conversation libre avec OkapiAI, ancrée sur le dataset validé"
      : "Le bot répond avec les dialogues validés par la communauté";
  }).catch(() => {});

  const afterSession = () => { if (onAdminUrl()) openAdminFromUrl(); else activateTab("chat"); };
  if (state.token) {
    api("/api/auth/me").then((u) => setSession({ token: state.token, user: u })).catch(() => {}).finally(afterSession);
  } else afterSession();
});
