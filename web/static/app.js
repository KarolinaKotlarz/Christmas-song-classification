const LABELS = { lyrics: "Lyrics", cover: "Cover", audio: "Audio" };
const $ = (id) => document.getElementById(id);

$("cover").addEventListener("change", (e) => {
  const file = e.target.files[0];
  $("cover-preview").hidden = !file;
  if (file) $("cover-preview").src = URL.createObjectURL(file);
});

$("audio").addEventListener("change", (e) => {
  const file = e.target.files[0];
  $("audio-preview").hidden = !file;
  if (file) $("audio-preview").src = URL.createObjectURL(file);
});

$("form").addEventListener("reset", () => {
  $("cover-preview").hidden = true;
  $("audio-preview").hidden = true;
  $("result").hidden = true;
  $("status").textContent = "";
});

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = new FormData(e.target);
  if (!data.get("lyrics").trim() && !data.get("cover").size && !data.get("audio").size) {
    $("status").textContent = "Add lyrics, a cover or an audio file first.";
    return;
  }

  $("go").disabled = true;
  $("status").textContent = "Working...";
  try {
    const res = await fetch("/predict", { method: "POST", body: data });
    if (!res.ok) throw new Error(res.status === 413 ? "File too large." : "Server error.");
    show(await res.json());
    $("status").textContent = "";
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    $("go").disabled = false;
  }
});

function details(name, d) {
  if (name === "lyrics") {
    let text = `${d.known_words} known words.`;
    if (d.christmas_words?.length) text += ` Christmassy: ${d.christmas_words.join(", ")}.`;
    return text;
  }
  if (name === "cover") {
    const c = d.colour_percent;
    return `Red ${c.red}%, green ${c.green}%, gold ${c.gold}%, white ${c.white}%.`;
  }
  return `${d.sustained_sound_percent}% sustained sound, ${d.tempo_bpm} BPM, ${d.sounds_major ? "major" : "minor"} key.`;
}

function show(out) {
  const rows = $("rows");
  rows.innerHTML = "";

  for (const [name, r] of Object.entries(out.results)) {
    const pct = Math.round(r.score * 100);
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<strong></strong> <span class="pct"></span>
      <div class="bar"><span style="width:${pct}%"></span></div>
      <div class="details"></div>`;
    row.querySelector("strong").textContent = LABELS[name];
    row.querySelector(".pct").textContent = `${pct}% (${r.is_christmas ? "Christmas" : "not Christmas"})`;
    row.querySelector(".details").textContent = details(name, r.details);
    rows.appendChild(row);
  }

  for (const [name, msg] of Object.entries(out.errors)) {
    const row = document.createElement("p");
    row.className = "error";
    row.textContent = `${LABELS[name]}: ${msg}`;
    rows.appendChild(row);
  }

  if (out.combined) {
    const pct = Math.round(out.combined.score * 100);
    $("verdict").textContent = `${out.combined.is_christmas ? "Christmas song" : "Not a Christmas song"} (${pct}%)`;
  } else {
    $("verdict").textContent = "No result";
  }
  $("result").hidden = false;
}
