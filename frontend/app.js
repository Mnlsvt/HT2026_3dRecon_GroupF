import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- 3D viewer
const viewerEl = $("viewer");
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
viewerEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
scene.add(new SparkRenderer({ renderer }));

const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;

// VGGT works in OpenCV axes (y down, z forward). Rotate 180° about X so "up" is roughly +Y.
const root = new THREE.Group();
root.rotation.x = Math.PI;
scene.add(root);

const gizmo = new TransformControls(camera, renderer.domElement);
gizmo.addEventListener("dragging-changed", (e) => {
  orbit.enabled = !e.value;
  if (!e.value) saveLayout();  // a move/rotate/scale just ended
});
scene.add(gizmo.getHelper());

function resize() {
  const { clientWidth: w, clientHeight: h } = viewerEl;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

renderer.setAnimationLoop(() => {
  orbit.update();
  renderer.render(scene, camera);
});

// ---------------------------------------------------------------- app state
const state = {
  jobId: null,
  data: null,          // cameras.json contents
  frame: 0,
  clicks: [],          // {x, y, label}
  sceneMesh: null,
  sceneVersion: 0,
  objects: new Map(),  // instanceKey -> {group, mesh, info, initial}
  selected: null,
  polling: null,
};

const OPENCV_TO_GL = new THREE.Matrix4().makeScale(1, -1, -1);

// VGGT's world axes follow its first camera, which can be tilted or (for portrait video, which we
// feed it sideways) rolled 90°. OrbitControls keeps +Y as "up", so rotate the scene so that the true
// up direction becomes +Y. People rarely roll the phone, so the camera *right* vectors lie roughly in
// the horizontal plane: start from the cameras' average up and remove every component along a
// direction the right vectors actually span. Well-spread captures give the normal of the
// right-vector plane (level horizon even when looking down). Degenerate ones (single photo, pure
// slide) keep the average up minus the single right direction.
function symEig3(a) {  // Jacobi eigen-decomposition of a symmetric 3x3 -> {w: [3], v: columns}
  const A = a.map((r) => r.slice()), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 3; q++) off += A[p][q] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 3; q++) {
      if (Math.abs(A[p][q]) < 1e-15) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) {  // A = A * J
        const akp = A[k][p], akq = A[k][q];
        A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {  // A = J^T * A
        const apk = A[p][k], aqk = A[q][k];
        A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { w: [A[0][0], A[1][1], A[2][2]], v: V };
}

function estimateUp(frames) {
  const up = new THREE.Vector3();
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const f of frames) {
    const m = f.c2w;
    up.sub(new THREE.Vector3(m[0][1], m[1][1], m[2][1]));          // camera up = -y axis
    const r = [m[0][0], m[1][0], m[2][0]];                           // camera right = x axis
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i][j] += (r[i] * r[j]) / frames.length;
  }
  if (up.lengthSq() < 1e-8) return null;
  up.normalize();
  const mean = up.clone();
  const { w, v } = symEig3(M);
  for (let k = 0; k < 3; k++) {
    if (w[k] > 0.01) {
      const e = new THREE.Vector3(v[0][k], v[1][k], v[2][k]);
      up.addScaledVector(e, -up.dot(e));
    }
  }
  return up.lengthSq() < 1e-6 ? mean : up.normalize();
}

function alignSceneUp(frames) {
  const up = estimateUp(frames);
  if (!up) return;
  root.quaternion.setFromUnitVectors(up, new THREE.Vector3(0, 1, 0));
  root.updateMatrixWorld(true);
}

function setCameraToFrame(i) {
  const d = state.data;
  const f = d.frames[i];
  const c2w = new THREE.Matrix4().set(...f.c2w.flat());
  root.updateMatrixWorld();
  const m = root.matrixWorld.clone().multiply(c2w).multiply(OPENCV_TO_GL);
  const scale = new THREE.Vector3();
  m.decompose(camera.position, camera.quaternion, scale);
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(d.height / (2 * f.K[1][1])));
  camera.near = d.median_depth * 0.01;
  camera.far = d.median_depth * 100;
  camera.updateProjectionMatrix();
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  orbit.target.copy(camera.position).addScaledVector(forward, d.median_depth);
  orbit.update();
}

async function loadSceneMesh() {
  if (state.sceneMesh) {
    root.remove(state.sceneMesh);
    state.sceneMesh.dispose();
  }
  state.sceneVersion += 1;
  const mesh = new SplatMesh({ url: `/data/${state.jobId}/scene.ply?v=${state.sceneVersion}`, fileType: "ply" });
  root.add(mesh);
  state.sceneMesh = mesh;
  await mesh.initialized;
}

let instanceCounter = 0;
// transform: a saved layout entry {name, position, quaternion, scale} to restore instead of the pivot
async function addObject(info, { duplicateOf = null, transform = null } = {}) {
  const key = `obj-${++instanceCounter}`;
  const group = new THREE.Group();
  const src = duplicateOf ? state.objects.get(duplicateOf).group : null;
  let initial = null;
  if (transform) {
    group.position.fromArray(transform.position);
    group.quaternion.fromArray(transform.quaternion);
    group.scale.fromArray(transform.scale);
    // "Reset" goes back to where the object was cut out of the room
    initial = { p: new THREE.Vector3().fromArray(info.pivot), q: new THREE.Quaternion(), s: new THREE.Vector3(1, 1, 1) };
  } else if (src) {
    group.position.copy(src.position);
    group.quaternion.copy(src.quaternion);
    group.scale.copy(src.scale);
    // nudge the copy so it doesn't sit exactly on top of the original
    group.position.x += 0.1 * state.data.median_depth;
  } else {
    group.position.fromArray(info.pivot);
  }
  const mesh = new SplatMesh({ url: `/data/${state.jobId}/${info.url}`, fileType: "ply" });
  mesh.userData.key = key;
  group.add(mesh);
  root.add(group);
  state.objects.set(key, {
    group, mesh, info,
    name: transform?.name ?? (duplicateOf ? `${state.objects.get(duplicateOf).name} copy` : `Object ${info.id}`),
    initial: initial ?? { p: group.position.clone(), q: group.quaternion.clone(), s: group.scale.clone() },
  });
  renderObjectList();
  await mesh.initialized;
  return key;
}

function selectObject(key) {
  state.selected = key;
  if (key) gizmo.attach(state.objects.get(key).group);
  else gizmo.detach();
  renderObjectList();
}

function removeObject(key, { save = true } = {}) {
  const o = state.objects.get(key);
  if (state.selected === key) selectObject(null);
  root.remove(o.group);
  o.mesh.dispose();
  state.objects.delete(key);
  renderObjectList();
  if (save) saveLayout();
}

// ---------------------------------------------------------------- layout persistence
// Where each object instance sits (relative to the scene root, so independent of the viewer's
// up-alignment) is stored server-side in layout.json and restored when the scene is reopened.
function layoutPayload() {
  return {
    known: state.data.objects.map((o) => o.id),
    instances: [...state.objects.values()].map((o) => ({
      object: o.info.id, name: o.name,
      position: o.group.position.toArray(), quaternion: o.group.quaternion.toArray(), scale: o.group.scale.toArray(),
    })),
  };
}

let layoutTimer = null;
function saveLayout() {
  if (!state.data || !state.jobId) return;
  const jobId = state.jobId, body = JSON.stringify(layoutPayload());
  clearTimeout(layoutTimer);
  layoutTimer = setTimeout(async () => {
    const res = await fetch(`/api/jobs/${jobId}/layout`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body,
    }).catch(() => null);
    if (jobId === state.jobId) {
      $("layout-hint").textContent = res?.ok ? "Moves are saved automatically." : "Could not save the layout (server unreachable?)";
    }
  }, 300);
}

async function restoreObjects(sceneData) {
  const layout = sceneData.layout;
  const byId = new Map(sceneData.objects.map((o) => [o.id, o]));
  const known = new Set(layout?.known ?? []);
  for (const inst of layout?.instances ?? []) {
    const info = byId.get(inst.object);
    if (info) await addObject(info, { transform: inst });
  }
  // objects extracted after the layout was saved (or no layout yet) start at their pivot
  for (const o of sceneData.objects) if (!known.has(o.id)) await addObject(o);
}

function renderObjectList() {
  const ul = $("object-list");
  ul.innerHTML = "";
  for (const [key, o] of state.objects) {
    const li = document.createElement("li");
    li.className = key === state.selected ? "active" : "";
    li.innerHTML = `<span>${o.name} <small>(${o.info.count.toLocaleString()} splats)</small></span>`;
    const mk = (label, fn) => {
      const b = document.createElement("button");
      b.className = "secondary";
      b.textContent = label;
      b.onclick = (e) => { e.stopPropagation(); fn(); };
      li.appendChild(b);
    };
    mk("Reset", () => {
      o.group.position.copy(o.initial.p);
      o.group.quaternion.copy(o.initial.q);
      o.group.scale.copy(o.initial.s);
      saveLayout();
    });
    mk("Copy", async () => { await addObject(o.info, { duplicateOf: key }); saveLayout(); });
    mk("✕", () => removeObject(key));
    li.onclick = () => selectObject(key);
    ul.appendChild(li);
  }
  $("objects-section").classList.toggle("hidden", state.objects.size === 0);
}

// Click in 3D to select an object (ignore drags so orbiting doesn't change the selection)
let downPos = null;
renderer.domElement.addEventListener("pointerdown", (e) => (downPos = [e.clientX, e.clientY]));
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!downPos || Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]) > 4) return;
  if (gizmo.dragging) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1,
                                -((e.clientY - rect.top) / rect.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc, camera);
  const meshes = [...state.objects.values()].map((o) => o.mesh);
  const hit = ray.intersectObjects(meshes, false)[0];
  if (hit) selectObject(hit.object.userData.key);
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const modes = { w: "translate", e: "rotate", r: "scale" };
  if (modes[e.key]) setGizmoMode(modes[e.key]);
  if (e.key === "Escape") selectObject(null);
  if ((e.key === "Delete" || e.key === "Backspace") && state.selected) removeObject(state.selected);
});

function setGizmoMode(mode) {
  gizmo.setMode(mode);
  document.querySelectorAll("#toolbar [data-mode]").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === mode));
}
document.querySelectorAll("#toolbar [data-mode]").forEach((b) =>
  b.addEventListener("click", () => setGizmoMode(b.dataset.mode)));
$("toggle-scene").onclick = () => {
  if (!state.sceneMesh) return;
  state.sceneMesh.visible = !state.sceneMesh.visible;
  $("toggle-scene").textContent = state.sceneMesh.visible ? "Hide room" : "Show room";
};
$("reset-view").onclick = () => state.data && setCameraToFrame(state.frame);

// ---------------------------------------------------------------- upload + polling
$("num-frames").oninput = (e) => ($("nf-val").textContent = e.target.value);

$("upload-form").onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData();
  for (const f of $("files").files) fd.append("files", f);
  fd.append("num_frames", $("num-frames").value);
  fd.append("iterations", $("iterations").value);
  if ($("backend").value) fd.append("backend", $("backend").value);
  showStatus("Uploading…", 0);
  const res = await fetch("/api/jobs", { method: "POST", body: fd });
  if (!res.ok) return showStatus(`Upload failed: ${await res.text()}`, 0, true);
  const { id } = await res.json();
  openJob(id);
};

function showStatus(text, frac, error = false) {
  $("status").classList.remove("hidden");
  $("status").classList.toggle("error", error);
  $("status-text").textContent = text;
  $("status-bar").style.width = `${Math.round(frac * 100)}%`;
}

const STAGE_LABEL = {
  queued: "Queued", frames: "Extracting frames", reconstruct: "Reconstruction",
  train: "Training Gaussians", segment: "Tracking object", lift: "Lifting mask to 3D", done: "Done",
};

// Drop whatever scene is shown and load another job (or the same one again, e.g. after a retrain).
function teardown() {
  clearInterval(state.polling);
  clearTimeout(layoutTimer);
  selectObject(null);
  for (const key of [...state.objects.keys()]) removeObject(key, { save: false });
  if (state.sceneMesh) {
    root.remove(state.sceneMesh);
    state.sceneMesh.dispose();
    state.sceneMesh = null;
  }
  state.data = null;
  state.clicks = [];
  $("mask-img").removeAttribute("src");
  $("frame-strip").innerHTML = "";
  for (const id of ["select-section", "objects-section", "toolbar", "scene-actions", "status"]) $(id).classList.add("hidden");
  $("empty-hint").classList.remove("hidden");
  $("toggle-scene").textContent = "Hide room";
}

function openJob(id) {
  teardown();
  location.hash = id;
  startJob(id);
  renderJobList();
}

function startJob(id) {
  state.jobId = id;
  clearInterval(state.polling);
  state.polling = setInterval(poll, 1000);
  poll();
}

async function poll() {
  let res;
  try {
    res = await fetch(`/api/jobs/${state.jobId}`);
  } catch {
    // Server down: keep polling quietly; the server marks interrupted jobs when it comes back
    $("cancel-btn").classList.add("hidden");
    return showStatus("Server not reachable: is uvicorn running? Retrying…", 0, true);
  }
  if (!res.ok) {
    clearInterval(state.polling);
    history.replaceState(null, "", location.pathname);
    state.jobId = null;
    return showStatus("Job not found", 0, true);
  }
  const s = await res.json();
  const busy = s.state === "running" || s.state === "queued";
  $("cancel-btn").classList.toggle("hidden", !busy);
  $("cancel-btn").disabled = (s.message ?? "").startsWith("cancelling");
  if (s.state === "error") {
    clearInterval(state.polling);
    // A job that failed before producing a scene is dead: forget it so a reload starts clean
    if (!s.scene) history.replaceState(null, "", location.pathname);
    $("extract-btn").disabled = state.clicks.length === 0;
    return showStatus(`Error: ${s.error}`, s.progress ?? 0, true);
  }
  showStatus(`${STAGE_LABEL[s.stage] ?? s.stage}: ${s.message ?? ""}`, s.progress ?? 0);
  if (s.state !== "ready" || !s.scene) return;

  clearInterval(state.polling);
  const firstLoad = !state.data;
  const prevIds = new Set((state.data?.objects ?? []).map((o) => o.id));
  state.data = s.scene;
  state.meta = s.meta ?? {};
  if (firstLoad) {
    $("empty-hint").classList.add("hidden");
    $("toolbar").classList.remove("hidden");
    $("select-section").classList.remove("hidden");
    $("scene-actions").classList.remove("hidden");
    buildFrameStrip();
    setFrame(0);
    alignSceneUp(s.scene.frames);
    setCameraToFrame(0);
    await loadSceneMesh();
    await restoreObjects(s.scene);
  } else {
    // A new object was extracted: reload the room (now with a hole) and add the object
    await loadSceneMesh();
    for (const o of s.scene.objects) {
      if (!prevIds.has(o.id)) selectObject(await addObject(o));
    }
    saveLayout();
    state.clicks = [];
    drawClicks();
    $("mask-img").removeAttribute("src");
  }
  $("extract-btn").disabled = state.clicks.length === 0;
  renderJobList();
}

// ---------------------------------------------------------------- 2D frame picking
function buildFrameStrip() {
  const strip = $("frame-strip");
  strip.innerHTML = "";
  state.data.frames.forEach((f, i) => {
    const img = document.createElement("img");
    img.src = `/data/${state.jobId}/${f.image}`;
    img.onclick = () => setFrame(i);  // only picks the frame for segmentation; "Reset view" jumps there
    strip.appendChild(img);
  });
}

function setFrame(i) {
  state.frame = i;
  state.clicks = [];
  $("frame-img").src = `/data/${state.jobId}/${state.data.frames[i].image}`;
  $("mask-img").removeAttribute("src");
  [...$("frame-strip").children].forEach((el, j) => el.classList.toggle("active", i === j));
  $("extract-btn").disabled = true;
  drawClicks();
}

function drawClicks() {
  const c = $("click-canvas");
  const { width, height } = state.data;
  c.width = width; c.height = height;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  for (const p of state.clicks) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(4, width / 90), 0, Math.PI * 2);
    ctx.fillStyle = p.label ? "#3ddc84" : "#ff4d4d";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }
}

function addClick(e, label) {
  e.preventDefault();
  if (!state.data) return;
  const rect = $("frame-view").getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * state.data.width;
  const y = ((e.clientY - rect.top) / rect.height) * state.data.height;
  state.clicks.push({ x, y, label });
  drawClicks();
  $("extract-btn").disabled = false;
  requestPreview();
}
$("frame-view").addEventListener("click", (e) => addClick(e, e.shiftKey ? 0 : 1));
$("frame-view").addEventListener("contextmenu", (e) => addClick(e, 0));
$("clear-btn").onclick = () => {
  state.clicks = [];
  drawClicks();
  $("mask-img").removeAttribute("src");
  $("extract-btn").disabled = true;
};

function clickPayload() {
  return {
    frame: state.frame,
    points: state.clicks.map((p) => [p.x, p.y]),
    labels: state.clicks.map((p) => p.label),
  };
}

let previewSeq = 0;
async function requestPreview() {
  const seq = ++previewSeq;
  const res = await fetch(`/api/jobs/${state.jobId}/preview`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(clickPayload()),
  });
  if (!res.ok || seq !== previewSeq) return;
  $("mask-img").src = (await res.json()).mask;
}

$("cancel-btn").onclick = async () => {
  $("cancel-btn").disabled = true;
  await fetch(`/api/jobs/${state.jobId}/cancel`, { method: "POST" }).catch(() => {});
  poll();
};

$("extract-btn").onclick = async () => {
  $("extract-btn").disabled = true;
  const res = await fetch(`/api/jobs/${state.jobId}/extract`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(clickPayload()),
  });
  if (!res.ok) return showStatus(`Extract failed: ${await res.text()}`, 0, true);
  startJob(state.jobId);
};

// ---------------------------------------------------------------- saved scenes
async function renderJobList() {
  let list;
  try {
    list = await (await fetch("/api/jobs")).json();
  } catch {
    return;
  }
  const ul = $("job-list");
  ul.innerHTML = "";
  if (!list.length) ul.innerHTML = `<li class="disabled"><small>No saved scenes yet.</small></li>`;
  for (const j of list) {
    const li = document.createElement("li");
    li.className = j.id === state.jobId ? "active" : "";
    const busy = j.state === "running" || j.state === "queued";
    const when = j.created ? new Date(j.created).toLocaleString() : new Date(j.mtime * 1000).toLocaleString();
    const what = busy ? j.state : !j.has_scene ? (j.state === "error" ? "failed" : "no scene")
      : `${j.objects} object${j.objects === 1 ? "" : "s"}${j.recon ? ` · ${modelLabel(j.recon.backend)}` : ""}${j.train ? ` · ${j.train.trainer} ${j.train.iterations} it` : ""}`;
    const thumb = document.createElement(j.thumb ? "img" : "div");
    if (j.thumb) thumb.src = j.thumb;
    const info = document.createElement("div");
    info.className = "info";
    info.innerHTML = `<div></div><small></small>`;
    info.firstChild.textContent = j.name;
    info.lastChild.textContent = `${when} · ${what}`;
    li.append(thumb, info);
    const mk = (label, title, fn) => {
      const b = document.createElement("button");
      b.className = "secondary";
      b.textContent = label;
      b.title = title;
      b.disabled = busy;
      b.onclick = (e) => { e.stopPropagation(); fn(); };
      li.appendChild(b);
    };
    if (j.has_scene) mk("⤓", "Export as .zip", () => downloadExport(j.id));
    mk("✕", "Delete this scene from the server", async () => {
      if (!confirm(`Delete "${j.name}" and all its results? This can't be undone.`)) return;
      const res = await fetch(`/api/jobs/${j.id}`, { method: "DELETE" });
      if (!res.ok) return alert(await res.text());
      if (j.id === state.jobId) { teardown(); state.jobId = null; history.replaceState(null, "", location.pathname); }
      renderJobList();
    });
    li.onclick = () => j.id !== state.jobId && openJob(j.id);
    ul.appendChild(li);
  }
}

function downloadExport(id) {
  const a = document.createElement("a");
  a.href = `/api/jobs/${id}/export`;
  a.download = "";
  a.click();
}

$("import-file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("iterations", $("iterations").value);
  showStatus(`Importing ${file.name}…`, 0);
  const res = await fetch("/api/import", { method: "POST", body: fd }).catch(() => null);
  if (!res?.ok) return showStatus(`Import failed: ${res ? await res.text() : "server not reachable"}`, 0, true);
  openJob((await res.json()).id);
};

$("export-btn").onclick = () => state.jobId && downloadExport(state.jobId);

async function postAndReload(url, body) {
  const res = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}),
  }).catch(() => null);
  if (!res?.ok) return showStatus(`Failed: ${res ? await res.text() : "server not reachable"}`, 0, true);
  openJob(state.jobId);  // reload the scene from scratch once the task finishes
}

$("retrain-btn").onclick = () => {
  const it = $("iterations").value;
  if (!confirm(`Train the splats again from the saved VGGT result (${it} iterations, no VGGT inference)? ` +
               "Extracted objects and their layout are cleared.")) return;
  postAndReload(`/api/jobs/${state.jobId}/retrain`, { iterations: Number(it) });
};

$("reset-objects-btn").onclick = () => {
  if (!confirm("Put every extracted object back into the room and forget their positions?")) return;
  postAndReload(`/api/jobs/${state.jobId}/reset`);
};

// ---------------------------------------------------------------- reconstruction model picker
const MODEL_SHORT = { vggt: "VGGT-1B", omega: "VGGT-Ω", da3: "DA3" };
const modelLabel = (id) => MODEL_SHORT[id] ?? id;

async function loadBackends() {
  let info;
  try {
    info = await (await fetch("/api/backends")).json();
  } catch {
    return;
  }
  const sel = $("backend");
  sel.innerHTML = "";
  for (const b of info.backends) {
    const opt = document.createElement("option");
    opt.value = b.id;
    opt.textContent = b.available ? b.label : `${b.label} (unavailable)`;
    opt.disabled = !b.available;
    opt.title = b.reason ?? "";
    sel.appendChild(opt);
  }
  const saved = localStorage.getItem("backend");
  const ok = (id) => info.backends.some((b) => b.id === id && b.available);
  sel.value = ok(saved) ? saved : info.default;
  const missing = info.backends.filter((b) => !b.available);
  $("backend-hint").textContent = missing.map((b) => `${b.label}: ${b.reason}.`).join(" ");
  $("backend-hint").classList.toggle("hidden", !missing.length);
}
$("backend").onchange = (e) => localStorage.setItem("backend", e.target.value);

// ---------------------------------------------------------------- saved snapshots (no GPU needed)
function snapshotSummary(m) {
  const when = new Date(m.saved).toLocaleString();
  const parts = [when, `${m.frames} frames`];
  if (m.recon) parts.push(modelLabel(m.recon.backend));
  if (m.train) parts.push(`${m.train.trainer} ${m.train.iterations} it`);
  if (m.depth !== "rendered") parts.push("no GPU depth");
  return parts.join(" · ");
}

async function renderSavedList() {
  let list;
  try {
    list = await (await fetch("/api/saved")).json();
  } catch {
    return;
  }
  const ul = $("saved-list");
  ul.innerHTML = "";
  if (!list.length) ul.innerHTML = `<li class="disabled"><small>Nothing saved yet. Open a finished scene and press Save.</small></li>`;
  for (const m of list) {
    const li = document.createElement("li");
    const thumb = document.createElement(m.thumb ? "img" : "div");
    if (m.thumb) thumb.src = m.thumb;
    const info = document.createElement("div");
    info.className = "info";
    info.innerHTML = `<div></div><small></small>`;
    info.firstChild.textContent = m.name;
    info.lastChild.textContent = snapshotSummary(m);
    if (m.depth !== "rendered") {
      info.title = "Saved without GPU-rendered depth maps: object extraction on a CPU falls back to VGGT depth (less precise).";
    }
    li.append(thumb, info);
    const mk = (label, title, fn) => {
      const b = document.createElement("button");
      b.className = "secondary";
      b.textContent = label;
      b.title = title;
      b.onclick = (e) => { e.stopPropagation(); fn(); };
      li.appendChild(b);
    };
    mk("✎", "Rename", async () => {
      const name = prompt("New name:", m.name);
      if (!name?.trim()) return;
      const res = await fetch(`/api/saved/${m.id}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
      });
      if (!res.ok) return alert(await res.text());
      renderSavedList();
    });
    mk("✕", "Delete this saved scene", async () => {
      if (!confirm(`Delete the saved scene "${m.name}"? This can't be undone.`)) return;
      const res = await fetch(`/api/saved/${m.id}`, { method: "DELETE" });
      if (!res.ok) return alert(await res.text());
      renderSavedList();
    });
    li.onclick = async () => {
      showStatus(`Opening "${m.name}"…`, 0);
      const res = await fetch(`/api/saved/${m.id}/open`, { method: "POST" }).catch(() => null);
      if (!res?.ok) return showStatus(`Open failed: ${res ? await res.text() : "server not reachable"}`, 0, true);
      openJob((await res.json()).id);
    };
    ul.appendChild(li);
  }
}

$("save-btn").onclick = async () => {
  if (!state.jobId) return;
  const name = prompt("Save as:", state.meta?.name ?? state.jobId);
  if (name === null) return;
  const btn = $("save-btn");
  btn.disabled = true;
  showStatus("Saving (renders depth maps on the GPU first if needed)…", 0.5);
  const res = await fetch(`/api/jobs/${state.jobId}/save`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
  }).catch(() => null);
  btn.disabled = false;
  if (!res?.ok) return showStatus(`Save failed: ${res ? await res.text() : "server not reachable"}`, 0, true);
  const m = await res.json();
  showStatus(`Saved "${m.name}"${m.depth === "rendered" ? "" : " (without GPU depth maps: no CUDA here)"}.`, 1);
  renderSavedList();
};

// Resume a job from the URL hash (e.g. after a page reload)
loadBackends();
renderSavedList();
renderJobList();
if (location.hash.length > 1) openJob(location.hash.slice(1));
