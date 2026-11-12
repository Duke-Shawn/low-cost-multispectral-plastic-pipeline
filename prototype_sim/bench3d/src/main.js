// Virtual Lab Bench 3D - Prototype B (NIR LED scanner) for the PLA vs PET project.
// Units: 1 = 1 cm. x right, y up, z toward the viewer.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const D = window.BENCH_DATA;
const $ = (id) => document.getElementById(id);
const reduced = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

// ------------------------------------------------------------------ science (same as the 2D bench)
const BANDS = {
  b6: { label: '6 standard LEDs', short: 'Standard', names: D.b6, win: [[1188, 61], [1283, 68], [1453, 106], [1521, 99], [1630, 127], [1656, 184]] },
  b2: { label: '2 designed bands', short: 'Designed', names: D.b2, win: [[1675, 40], [1700, 40]] },
};
const randn = () => { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const pick = (a) => a[Math.floor(Math.random() * a.length)];
// One scan = FLASHES flashes per band, averaged, like the firmware (REPS = 5).
// The placement gain is fixed for the scan; LED flicker and read noise are redrawn on every flash.
const FLASHES = 5;
function noisy(vals, level) {
  const [g, d, n] = D.noise[level];
  const gain = 1 + g * randn();
  const m = vals.reduce((a, b) => a + b, 0) / vals.length;
  return vals.map((v) => {
    let sum = 0;
    for (let k = 0; k < FLASHES; k++) sum += v * gain * (1 + d * randn()) + n * m * randn();
    return Math.max(1e-4, sum / FLASHES);
  });
}
function predict(model, f) {
  const z = f.map((v, i) => (v - model.mean[i]) / model.scale[i]);
  if (model.kind === 'svm') { // RBF SVM + sigmoid calibration, exported from the notebook pipeline
    let s = model.b;
    for (let k = 0; k < model.sv.length; k++) {
      const sv = model.sv[k]; let d = 0;
      for (let i = 0; i < z.length; i++) { const t = sv[i] - z[i]; d += t * t; }
      s += model.coef[k] * Math.exp(-model.gamma * d);
    }
    return 1 / (1 + Math.exp(model.a * s + model.c));
  }
  let zz = model.b; for (let i = 0; i < z.length; i++) zz += model.w[i] * z[i];
  return 1 / (1 + Math.exp(-zz));
}
function verdict(p) { const conf = Math.max(p, 1 - p); return { label: conf < 0.7 ? 'UNSURE' : p >= 0.5 ? 'PLA' : 'PET', conf, p }; }
function measure(s, mode, level) {
  const r = noisy(pick(s[mode]), level);
  let f = r.map(Math.log);
  if (mode === 'b6') { const m = f.reduce((a, b) => a + b, 0) / f.length; f = f.map((v) => v - m); }
  return { r, v: verdict(predict(D.models[mode === 'b6' ? 'B6' : 'B2'][s.fold], f)) };
}

const state = {
  piece: null, mystery: false, loaded: false, noise: 'medium', mode: 'b2', busy: false,
  xray: false, exploded: false, cameraView: true, spectrum: true,
  tally: { b6: [0, 0, 0], b2: [0, 0, 0] }, scanNo: 0, log: [], lastReadings: null, race: null, quick: null,
  activeBand: -1,
};

// ------------------------------------------------------------------ renderer / scene
const canvas = $('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b2023);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const camera = new THREE.PerspectiveCamera(38, 1, 0.5, 600);
camera.position.set(6, 58, 78);
const controls = new OrbitControls(camera, canvas);
controls.target.set(6, 3, -1);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = 12;
controls.maxDistance = 170;

scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x2a2420, 0.55));
const sun = new THREE.DirectionalLight(0xfff3e2, 1.6);
sun.position.set(-35, 80, 45);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, { left: -75, right: 75, top: 50, bottom: -50, near: 10, far: 220 });
sun.shadow.bias = -0.0008;
sun.shadow.normalBias = 0.03;
scene.add(sun);
const fill = new THREE.DirectionalLight(0xbfd6ff, 0.35);
fill.position.set(60, 30, 60);
scene.add(fill);
// purple light that moves to whichever LED is on
const ledLight = new THREE.PointLight(0xc13ad6, 0, 14, 1.6);
scene.add(ledLight);

// ------------------------------------------------------------------ helpers
const std = (color, rough = 0.6, metal = 0, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal, ...extra });
function mesh(geo, mat, { cast = true, receive = false } = {}) { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = receive; return m; }
function box(w, h, d, mat, x = 0, y = 0, z = 0, opts) { const m = mesh(new THREE.BoxGeometry(w, h, d), mat, opts); m.position.set(x, y, z); return m; }
function canvasTex(w, h, draw, repeat) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }
  return t;
}
const pickables = [];
function reg(obj, name, what, action) {
  obj.traverse((m) => { m.userData.part = { name, what, action }; });
  pickables.push(obj);
  return obj;
}
function tube(points, radius, mat) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  return mesh(new THREE.TubeGeometry(curve, 64, radius, 8, false), mat);
}

// ------------------------------------------------------------------ materials
const woodTex = canvasTex(512, 512, (g, w, h) => {
  g.fillStyle = '#7a5537'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 260; i++) {
    g.strokeStyle = `rgba(${40 + Math.random() * 40},${25 + Math.random() * 20},10,${0.08 + Math.random() * 0.12})`;
    g.lineWidth = 1 + Math.random() * 3; const y = Math.random() * h;
    g.beginPath(); g.moveTo(0, y); for (let x = 0; x <= w; x += 32) g.lineTo(x, y + Math.sin(x / 60 + i) * 4); g.stroke();
  }
}, [3, 2]);
const matTex = canvasTex(512, 512, (g, w, h) => {
  g.fillStyle = '#3b5563'; g.fillRect(0, 0, w, h);
  g.strokeStyle = 'rgba(255,255,255,0.06)'; g.lineWidth = 1;
  for (let i = 0; i <= w; i += 32) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i, h); g.stroke(); g.beginPath(); g.moveTo(0, i); g.lineTo(w, i); g.stroke(); }
  for (let i = 0; i < 3000; i++) { g.fillStyle = `rgba(0,0,0,${Math.random() * 0.08})`; g.fillRect(Math.random() * w, Math.random() * h, 2, 2); }
}, [4, 2]);
const pegTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#c9c2b4'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#6f685d';
  for (let x = 16; x < w; x += 32) for (let y = 16; y < h; y += 32) { g.beginPath(); g.arc(x, y, 4, 0, Math.PI * 2); g.fill(); }
}, [14, 5]);
const breadTex = canvasTex(1024, 340, (g, w, h) => {
  g.fillStyle = '#f1efe8'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#d93a3a'; g.fillRect(20, 14, w - 40, 3); g.fillRect(20, h - 17, w - 40, 3);
  g.fillStyle = '#2f5fd0'; g.fillRect(20, 44, w - 40, 3); g.fillRect(20, h - 47, w - 40, 3);
  g.fillStyle = '#c9c6bc'; g.fillRect(20, h / 2 - 8, w - 40, 16);
  g.fillStyle = '#2b2b2b';
  const hole = (x, y) => g.fillRect(x, y, 7, 7);
  for (let x = 40; x < w - 30; x += 16) { hole(x, 24); hole(x, 32); hole(x, h - 39); hole(x, h - 31); }
  for (let x = 30; x < w - 20; x += 16) for (let r = 0; r < 5; r++) { hole(x, 70 + r * 16); hole(x, h / 2 + 20 + r * 16); }
});
const M = {
  wood: std(0xffffff, 0.75, 0, { map: woodTex }),
  mat: std(0xffffff, 0.92, 0, { map: matTex }),
  peg: std(0xffffff, 0.9, 0, { map: pegTex }),
  chamber: std(0x111315, 0.85, 0.05, { transparent: true }),
  chamberIn: std(0x050506, 1, 0, { transparent: true }),
  lid: std(0x101214, 0.85, 0.05, { transparent: true, envMapIntensity: 0.35 }),
  black: std(0x15171a, 0.5, 0.1),
  chip: std(0x101010, 0.35, 0.1),
  pcbBlue: std(0x0e4d6b, 0.42, 0.05),
  pcbGreen: std(0x1c5a36, 0.42, 0.05),
  pcbDark: std(0x1a1f24, 0.5, 0.05),
  metal: std(0xc9ccd0, 0.28, 1),
  gold: std(0xcaa24a, 0.3, 1),
  bread: std(0xffffff, 0.7, 0, { map: breadTex }),
  plastic: std(0xe9edf0, 0.15, 0, { transparent: true, opacity: 0.55 }),
  glass: std(0xa9d6e6, 0.04, 0, { transparent: true, opacity: 0.22, depthWrite: false }),
  filter: std(0x7b2a8a, 0.08, 0, { transparent: true, opacity: 0.55 }),
  laptop: std(0x2b2f33, 0.45, 0.6),
  keys: std(0x16181b, 0.7, 0.1),
  paper: std(0xb48a5c, 0.95, 0),
  cupMat: std(0xeef3f6, 0.1, 0, { transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide }),
  wireR: std(0xd23a32, 0.5), wireK: std(0x1d1d1d, 0.5), wireY: std(0xe0b62e, 0.5), wireG: std(0x2f9b4f, 0.5), wireB: std(0x2f6fd0, 0.5),
  cable: std(0x2a2c2f, 0.6), usb: std(0x8d9196, 0.5),
  photodiode: std(0x8a6f2a, 0.35, 0.6),
  pdWindow: std(0x14102a, 0.1, 0.2),
};

// ------------------------------------------------------------------ room and bench
const table = box(170, 4, 70, M.wood, 5, -2.2, -2, { cast: false, receive: true }); scene.add(table);
const esd = box(128, 0.25, 52, M.mat, 2, 0.05, 0, { cast: false, receive: true }); scene.add(esd);
const wall = mesh(new THREE.PlaneGeometry(260, 110), M.peg, { cast: false, receive: true }); wall.position.set(5, 40, -37); scene.add(wall);
const floor = mesh(new THREE.PlaneGeometry(400, 400), std(0x2a2d30, 0.95), { cast: false, receive: true }); floor.rotation.x = -Math.PI / 2; floor.position.y = -78; scene.add(floor);
// a few tools on the pegboard for scale and realism
(() => {
  const g = new THREE.Group();
  g.add(box(1.2, 18, 0.6, M.metal, -46, 30, -36.4)); g.add(box(4, 5, 1.2, std(0xd84b2a, 0.5), -46, 20, -36.2)); // screwdriver
  g.add(box(10, 1, 0.5, M.metal, -32, 34, -36.4)); g.add(box(0.8, 10, 0.5, M.metal, -27, 29, -36.4)); // square
  const spool = mesh(new THREE.CylinderGeometry(4, 4, 2.4, 32), std(0xd9b44a, 0.4, 0.7)); spool.rotation.x = Math.PI / 2; spool.position.set(60, 30, -35.4); g.add(spool);
  scene.add(g);
})();

// ------------------------------------------------------------------ the sample chamber (Prototype B)
const chamber = new THREE.Group(); scene.add(chamber);
const SAMPLE_Y = 5.35;
const SAMPLE_POS = new THREE.Vector3(0, SAMPLE_Y + 0.12, 0);
const PD_POS = new THREE.Vector3(0, 1.2, 0);
const body = new THREE.Group(); chamber.add(body);
const shell = mesh(new THREE.CylinderGeometry(7, 7, 8, 64, 1, true), M.chamber); shell.position.y = 4.15; body.add(shell);
const shellIn = mesh(new THREE.CylinderGeometry(6.6, 6.6, 7.9, 64, 1, true), M.chamberIn, { cast: false }); shellIn.material.side = THREE.BackSide; shellIn.position.y = 4.15; body.add(shellIn);
const rim = mesh(new THREE.TorusGeometry(6.8, 0.25, 12, 64), M.lid); rim.rotation.x = Math.PI / 2; rim.position.y = 8.15; body.add(rim);
const base = mesh(new THREE.CylinderGeometry(7.4, 7.6, 0.5, 64), M.lid); base.position.y = 0.3; body.add(base);
reg(body, 'Sample chamber', 'Matte black body keeps room light out, so the photodiode only sees LED light reflected from the flake.');

const ringBoard = new THREE.Group(); chamber.add(ringBoard);
const ringPcb = mesh(new THREE.CylinderGeometry(6.3, 6.3, 0.18, 48), M.pcbDark); ringPcb.position.y = 0.65; ringBoard.add(ringPcb);
const pd = new THREE.Group(); chamber.add(pd);
pd.add(box(1.1, 0.5, 1.1, M.photodiode, 0, 0.98, 0));
const pdWin = mesh(new THREE.CylinderGeometry(0.35, 0.35, 0.06, 24), M.pdWindow); pdWin.position.y = 1.25; pd.add(pdWin);
reg(pd, 'InGaAs photodiode', 'Sensitive from about 900 to 1700 nm. Turns the light reflected by the flake into a tiny current.');

function makeLed(angleDeg, radius) {
  const g = new THREE.Group();
  const mat = std(0x3d3542, 0.3, 0.1, { emissive: 0x000000, emissiveIntensity: 2.6 });
  const bodyM = mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.55, 20), mat); bodyM.rotation.x = Math.PI / 2; g.add(bodyM);
  const dome = mesh(new THREE.SphereGeometry(0.32, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2), mat); dome.rotation.x = Math.PI / 2; dome.position.z = 0.27; g.add(dome);
  const a = angleDeg * Math.PI / 180;
  g.position.set(radius * Math.cos(a), 1.15, radius * Math.sin(a));
  g.lookAt(SAMPLE_POS);
  g.userData.mat = mat;
  return g;
}
const glowTex = canvasTex(128, 128, (g, w, h) => {
  const gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.25, 'rgba(255,255,255,0.55)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
});
function makeGlow() {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0xd25ae6, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0 }));
  s.scale.set(3.2, 3.2, 1); s.renderOrder = 5; return s;
}
const ledSets = {};
for (const mode of ['b6', 'b2']) {
  const n = BANDS[mode].names.length;
  const grp = new THREE.Group();
  const leds = BANDS[mode].names.map((nm, i) => {
    const ang = n === 2 ? 210 + i * 120 : -90 + i * 360 / n;
    const led = makeLed(ang, 3.9);
    const glow = makeGlow(); glow.position.copy(led.localToWorld(new THREE.Vector3(0, 0, 0.45))); grp.add(glow);
    grp.add(led);
    return { led, glow, name: nm };
  });
  const filters = [];
  if (mode === 'b2') {
    leds.forEach(({ led }) => {
      const f = mesh(new THREE.CylinderGeometry(0.62, 0.62, 0.08, 24), M.filter);
      f.position.copy(led.localToWorld(new THREE.Vector3(0, 0, 0.75)));
      f.quaternion.copy(led.quaternion).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2));
      filters.push(f); grp.add(f);
    });
  }
  chamber.add(grp);
  ledSets[mode] = { grp, leds, filters };
}
const ledWhat = {
  b6: 'Six Plastic Scanner LEDs (1200 to 1720 nm, 60 to 180 nm wide). Each fires alone, giving one band per LED.',
  b2: 'Two 1650 nm LEDs. Each sits behind a bandpass filter that passes a 40 nm band at 1675 or 1700 nm.',
};
ledSets.b6.leds.forEach((l) => reg(l.led, 'NIR LED ' + l.name + ' nm', ledWhat.b6));
ledSets.b2.leds.forEach((l) => reg(l.led, 'NIR LED + filter ' + l.name + ' nm', ledWhat.b2));
ledSets.b2.filters.forEach((f, i) => reg(f, 'Bandpass filter ' + BANDS.b2.names[i] + ' nm', 'Passes only a narrow 40 nm band. PET has a sharp C–H dip near 1660 nm and PLA does not, so these two bands tell them apart.'));
reg(ringBoard, 'LED ring board', 'Holds the LEDs in a ring around the photodiode, all aimed at the flake.');

const stage = new THREE.Group(); chamber.add(stage);
const glassDisc = mesh(new THREE.CylinderGeometry(6.4, 6.4, 0.25, 48), M.glass, { cast: false }); glassDisc.position.y = SAMPLE_Y; stage.add(glassDisc);
const glassRim = mesh(new THREE.TorusGeometry(6.4, 0.18, 10, 64), M.metal); glassRim.rotation.x = Math.PI / 2; glassRim.position.y = SAMPLE_Y; stage.add(glassRim);
reg(stage, 'Glass sample window', 'The flake lies here, about 4 cm above the LEDs and the photodiode.');

const lidPivot = new THREE.Group(); lidPivot.position.set(0, 8.3, -7.1); chamber.add(lidPivot);
const lid = new THREE.Group(); lidPivot.add(lid);
const lidDisc = mesh(new THREE.CylinderGeometry(7.4, 7.4, 0.7, 64), M.lid); lidDisc.position.set(0, 0.35, 7.1); lid.add(lidDisc);
const knob = mesh(new THREE.CylinderGeometry(1, 1.2, 1, 24), M.metal); knob.position.set(0, 1.15, 7.1); lid.add(knob);
lid.add(box(3, 0.5, 0.9, M.metal, 0, 0.1, 0.2)); // hinge
reg(lid, 'Lid', 'Closes before every scan. Room light would swamp the tiny NIR signal.');
lidPivot.rotation.x = -1.9; // open

// light cones (x-ray light paths)
const coneMat = new THREE.MeshBasicMaterial({ color: 0xd25ae6, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
const cone = mesh(new THREE.CylinderGeometry(0.1, 1.4, 1, 24, 1, true), coneMat, { cast: false }); cone.renderOrder = 6; scene.add(cone);
const beamMat = coneMat.clone();
const beam = mesh(new THREE.CylinderGeometry(0.9, 0.25, 1, 24, 1, true), beamMat, { cast: false }); beam.renderOrder = 6; scene.add(beam);
function placeBeam(m, from, to) { // narrow (+y) end at "from"
  const dir = new THREE.Vector3().subVectors(from, to); const len = dir.length();
  m.position.copy(from).add(to).multiplyScalar(0.5); m.scale.set(1, len, 1);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}
placeBeam(beam, SAMPLE_POS, PD_POS.clone().add(new THREE.Vector3(0, 0.3, 0)));

// ------------------------------------------------------------------ flake
function flakeGeo() {
  const s = new THREE.Shape(); const n = 7;
  for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2; const r = 1.3 + Math.random() * 0.7; const x = Math.cos(a) * r * 1.2, y = Math.sin(a) * r; i ? s.lineTo(x, y) : s.moveTo(x, y); }
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.18, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.04, bevelSegments: 1 });
  g.rotateX(-Math.PI / 2); g.center(); return g;
}
const flake = mesh(flakeGeo(), M.plastic); flake.visible = false; scene.add(flake);
reg(flake, 'Plastic flake', 'A real PLA or PET piece from the Plastic Scanner dataset. Clear PLA and PET look identical to the eye.');

// ------------------------------------------------------------------ breadboard, amplifier, ADC
const elec = new THREE.Group(); elec.position.set(-26, 0, 6); scene.add(elec);
const bb = box(17, 1, 5.6, [M.metal, M.metal, M.bread, M.metal, M.metal, M.metal].map((m, i) => (i === 2 ? M.bread : std(0xe9e6de, 0.7))), 0, 0.7, 0);
elec.add(reg(bb, 'Breadboard', 'Holds the amplifier, the ADC and the LED switches. No soldering needed for a prototype.'));
const opamp = new THREE.Group(); opamp.add(box(1.0, 0.4, 0.75, M.chip, 0, 0, 0));
for (let i = 0; i < 3; i++) for (const s of [-1, 1]) opamp.add(box(0.08, 0.3, 0.12, M.metal, -0.3 + i * 0.3, -0.15, s * 0.42));
opamp.position.set(-4, 1.42, 0); elec.add(reg(opamp, 'Op-amp (transimpedance amplifier)', 'MCP6001. Converts the photodiode current into a voltage: V = I × Rf, with Rf about 1 MΩ.'));
const ads = new THREE.Group(); ads.add(box(2.8, 0.15, 1.8, M.pcbBlue, 0, 0, 0)); ads.add(box(0.7, 0.2, 0.5, M.chip, 0, 0.15, 0));
for (let i = 0; i < 6; i++) ads.add(box(0.12, 0.6, 0.12, M.gold, -1.1 + i * 0.44, -0.3, 0.75));
ads.position.set(3.5, 1.9, -0.5); elec.add(reg(ads, 'ADS1115 ADC', '16-bit analogue-to-digital converter. Measures the amplifier voltage and sends it to the Arduino over I2C.'));
const resistor = (x, z, bands) => { const g = new THREE.Group(); const b = mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.8, 12), std(0xd8c29a, 0.6)); b.rotation.z = Math.PI / 2; g.add(b); bands.forEach((c, i) => { const r = mesh(new THREE.CylinderGeometry(0.165, 0.165, 0.08, 12), std(c, 0.6)); r.rotation.z = Math.PI / 2; r.position.x = -0.25 + i * 0.17; g.add(r); }); g.add(box(1.8, 0.04, 0.04, M.metal, 0, 0, 0)); g.position.set(x, 1.45, z); return g; };
elec.add(reg(resistor(-4, 1.6, [0x5a3a1a, 0x111111, 0x2a7a2a, 0xc8a24a]), 'Feedback resistor Rf (1 MΩ)', 'Sets the amplifier gain. A larger Rf gives a bigger signal from the same light.'));
[[-1, -1.8], [0.5, -1.8]].forEach(([x, z], i) => elec.add(reg(resistor(x, z, [0x8a5a2a, 0xd23a32, 0x111111, 0xc8a24a]), 'LED resistor', 'Limits each LED\'s current to about 45 mA.')));
[[-6.5, -1.8], [-5.2, -1.8]].forEach(([x, z]) => { const t = new THREE.Group(); t.add(box(0.5, 0.6, 0.25, M.chip, 0, 0.3, 0)); t.position.set(x, 1.2, z); elec.add(reg(t, 'MOSFET switch (2N7000)', 'Lets an Arduino pin switch an LED on and off without carrying the LED current.')); });
const cap = mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.5, 12), std(0xd9a23a, 0.4)); cap.position.set(-2.4, 1.45, 1.6); elec.add(reg(cap, 'Capacitor (10 pF)', 'Sits across Rf to keep the amplifier stable and quiet.'));

// Arduino
const ard = new THREE.Group(); ard.position.set(-26, 0, -10); scene.add(ard);
ard.add(box(6.9, 0.16, 5.3, M.pcbBlue, 0, 0.75, 0));
for (const [x, z] of [[-3, -2.2], [3, -2.2], [-3, 2.2], [3, 2.2]]) ard.add(box(0.3, 0.6, 0.3, M.metal, x, 0.35, z, { cast: false }));
ard.add(box(3.6, 0.36, 0.95, M.chip, 0.6, 1.0, 1.2));
ard.add(box(1.2, 1.0, 1.6, M.metal, -3.1, 1.3, -1.3));
ard.add(box(1.3, 1.0, 1.0, M.black, -3.0, 1.3, 1.6));
for (const z of [-2.45, 2.45]) { ard.add(box(5.2, 0.8, 0.28, M.black, 0.6, 1.25, z)); }
ard.add(box(0.6, 0.25, 0.6, M.chip, -1, 0.95, -0.6));
reg(ard, 'Arduino Uno', 'Fires one LED at a time, reads the ADC, subtracts the LEDs-off reading and prints a CSV line over USB.');

// LCD + scan button
const lcdGroup = new THREE.Group(); lcdGroup.position.set(19, 0, 4); scene.add(lcdGroup);
lcdGroup.add(box(9.6, 0.6, 4.6, M.black, 0, 0.3, 0));
const lcdTilt = new THREE.Group(); lcdTilt.position.set(0, 0.6, -0.6); lcdTilt.rotation.x = -0.38; lcdGroup.add(lcdTilt);
lcdTilt.add(box(8.6, 3.8, 0.18, M.pcbGreen, 0, 2.1, 0));
lcdTilt.add(box(7.4, 2.6, 0.35, M.black, 0, 2.1, 0.2));
for (let i = 0; i < 16; i++) lcdTilt.add(box(0.12, 0.12, 0.5, M.gold, -3.6 + i * 0.3, 3.75, -0.2, { cast: false }));
lcdGroup.add(box(8, 0.35, 2.6, M.black, 0, 1.0, -1.9));
const lcdCanvas = document.createElement('canvas'); lcdCanvas.width = 640; lcdCanvas.height = 200;
const lcdTex = new THREE.CanvasTexture(lcdCanvas); lcdTex.colorSpace = THREE.SRGBColorSpace;
const lcdScreen = mesh(new THREE.PlaneGeometry(6.6, 1.95), new THREE.MeshBasicMaterial({ map: lcdTex, toneMapped: false }), { cast: false });
lcdScreen.position.set(0, 2.1, 0.39); lcdTilt.add(lcdScreen);
reg(lcdGroup, '16×2 character LCD', 'Shows each band reading during the scan and the final verdict.');
const btnGroup = new THREE.Group(); btnGroup.position.set(19, 0, 10.5); scene.add(btnGroup);
btnGroup.add(box(4, 0.3, 3, M.pcbGreen, 0, 0.25, 0));
btnGroup.add(box(1.6, 0.6, 1.6, M.black, 0, 0.7, 0));
const btnCap = mesh(new THREE.CylinderGeometry(0.55, 0.55, 0.5, 24), std(0x2a6fd8, 0.45)); btnCap.position.y = 1.15; btnGroup.add(btnCap);
reg(btnGroup, 'Scan button (pin D2)', 'Click or tap to scan the loaded flake.', 'scan');

// laptop
const laptop = new THREE.Group(); laptop.position.set(47, 0, -5); laptop.rotation.y = -0.5; scene.add(laptop);
laptop.add(box(30, 1.3, 20, M.laptop, 0, 0.75, 0));
laptop.add(box(27, 0.08, 10.2, M.keys, 0, 1.41, -2.6, { cast: false }));
(() => { // keycaps
  const keyGeo = new THREE.BoxGeometry(1.55, 0.22, 1.45); keyGeo.translate(0, 0.11, 0);
  const keyMat = std(0x26292d, 0.55, 0.2);
  const keys = new THREE.InstancedMesh(keyGeo, keyMat, 14 * 5); keys.castShadow = false;
  const m4 = new THREE.Matrix4(); let n = 0;
  for (let r = 0; r < 5; r++) for (let c = 0; c < 14; c++) { m4.makeTranslation(-12.05 + c * 1.85 + (r % 2) * 0.35, 1.45, -7.1 + r * 1.75); keys.setMatrixAt(n++, m4); }
  laptop.add(keys);
  laptop.add(box(10.5, 0.22, 1.45, keyMat, -0.5, 1.56, 1.65, { cast: false })); // space bar
  laptop.add(box(3.4, 0.22, 1.45, keyMat, -8.6, 1.56, 1.65, { cast: false }));
  laptop.add(box(3.4, 0.22, 1.45, keyMat, 7.6, 1.56, 1.65, { cast: false }));
})();
laptop.add(box(11, 0.05, 5.4, std(0x3b4046, 0.3, 0.5), 0, 1.42, 6.3, { cast: false })); // trackpad
laptop.add(box(11.3, 0.03, 5.7, std(0x1a1d20, 0.4, 0.5), 0, 1.405, 6.3, { cast: false }));
for (const [x, z] of [[-13, -8.5], [13, -8.5], [-13, 8.5], [13, 8.5]]) laptop.add(box(1.4, 0.2, 0.6, M.black, x, 0.08, z, { cast: false })); // feet
for (const z of [-4, -2.4, 0]) laptop.add(box(0.15, 0.4, 1.0, M.black, 15.02, 0.75, z, { cast: false })); // ports
laptop.add(box(0.15, 0.25, 0.6, std(0x2fb36a, 0.4, 0, { emissive: 0x2fb36a, emissiveIntensity: 1.5 }), 15.02, 0.75, 3, { cast: false })); // power light
for (const x of [-10, 10]) { const h = mesh(new THREE.CylinderGeometry(0.6, 0.6, 4, 16), M.laptop); h.rotation.z = Math.PI / 2; h.position.set(x, 1.4, -9.8); laptop.add(h); }
const screenPivot = new THREE.Group(); screenPivot.position.set(0, 1.4, -10); screenPivot.rotation.x = -0.22; laptop.add(screenPivot);
screenPivot.add(box(30, 19.5, 0.7, M.laptop, 0, 9.75, -0.1));
screenPivot.add(box(29.4, 18.9, 0.05, std(0x0b0d0f, 0.2, 0.3), 0, 9.75, 0.26, { cast: false })); // bezel
const cam = mesh(new THREE.SphereGeometry(0.16, 12, 8), std(0x050505, 0.1, 0.5)); cam.position.set(0, 18.95, 0.3); screenPivot.add(cam);
const logo = mesh(new THREE.CircleGeometry(1.4, 32), std(0x9aa3aa, 0.25, 0.9)); logo.position.set(0, 9.75, -0.46); logo.rotation.y = Math.PI; screenPivot.add(logo);
const lapCanvas = document.createElement('canvas'); lapCanvas.width = 1280; lapCanvas.height = 800;
const lapTex = new THREE.CanvasTexture(lapCanvas); lapTex.colorSpace = THREE.SRGBColorSpace; lapTex.anisotropy = 4;
const lapScreen = mesh(new THREE.PlaneGeometry(28.4, 17.75), new THREE.MeshBasicMaterial({ map: lapTex, toneMapped: false }), { cast: false });
lapScreen.position.set(0, 10.1, 0.3); screenPivot.add(lapScreen);
reg(laptop, 'Laptop', 'Receives the serial CSV over USB. In the real setup the Python model runs here.');

// sample tray
function textTex(text, bg, fg, w = 256, h = 128) {
  return canvasTex(w, h, (g) => { g.fillStyle = bg; g.fillRect(0, 0, w, h); g.fillStyle = fg; g.font = `600 ${h * 0.5}px Inter, Segoe UI, Arial, sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, w / 2, h / 2 + 4); });
}
function cup(x, z, label, color) {
  const g = new THREE.Group(); g.position.set(x, 0, z);
  const c = mesh(new THREE.CylinderGeometry(2.8, 2.4, 3.2, 40, 1, true), M.cupMat, { cast: false }); c.position.y = 1.75; g.add(c);
  const bottom = mesh(new THREE.CylinderGeometry(2.4, 2.4, 0.15, 40), M.cupMat, { cast: false }); bottom.position.y = 0.2; g.add(bottom);
  for (let i = 0; i < 9; i++) { const f = mesh(flakeGeo(), M.plastic); f.scale.setScalar(0.55); f.position.set((Math.random() - 0.5) * 2.6, 0.5 + Math.random() * 1.2, (Math.random() - 0.5) * 2.6); f.rotation.set(Math.random(), Math.random() * 6, Math.random()); g.add(f); }
  const tag = mesh(new THREE.PlaneGeometry(3.2, 1.6), new THREE.MeshBasicMaterial({ map: textTex(label, color, '#ffffff'), toneMapped: false }), { cast: false });
  tag.position.set(0, 1.8, 2.75); tag.rotation.x = -0.12; g.add(tag);
  scene.add(g); return g;
}
const cupPLA = cup(-12, 19, 'PLA', '#c4521f');
const cupPET = cup(-3, 19, 'PET', '#1f5fae');
reg(cupPLA, 'PLA pieces (8 real pieces)', 'Click or tap to load a random PLA piece into the chamber.', 'pla');
reg(cupPET, 'PET pieces (35 real pieces)', 'Click or tap to load a random PET piece into the chamber.', 'pet');
const bag = new THREE.Group(); bag.position.set(7, 0, 19.5); scene.add(bag);
const bagBody = mesh(new THREE.SphereGeometry(2.6, 24, 16), M.paper); bagBody.scale.set(1.1, 1.05, 0.8); bagBody.position.y = 2.4; bag.add(bagBody);
const bagNeck = mesh(new THREE.CylinderGeometry(0.6, 1.4, 1.6, 16), M.paper); bagNeck.position.y = 5.0; bag.add(bagNeck);
const bagTag = mesh(new THREE.PlaneGeometry(1.8, 1.8), new THREE.MeshBasicMaterial({ map: textTex('?', '#f4efe4', '#1b1b1b', 128, 128), toneMapped: false }), { cast: false }); bagTag.position.set(0, 2.6, 2.1); bag.add(bagTag);
reg(bag, 'Mystery bag', 'Click or tap to load a random piece without revealing whether it is PLA or PET.', 'mystery');

// cables
scene.add(reg(tube([[-6.6, 1.2, 1.5], [-12, 0.5, 3], [-17, 0.5, 5], [-21, 1.3, 6.5]], 0.32, M.cable), 'Ribbon cable', 'Carries LED power and the photodiode signal between the chamber and the breadboard.'));
scene.add(tube([[-30, 1.3, 4], [-31, 3, -1], [-29, 1.3, -7.5]], 0.12, M.wireR));
scene.add(tube([[-28, 1.3, 4], [-28.5, 2.5, -1], [-27, 1.3, -7.5]], 0.12, M.wireK));
scene.add(tube([[-22.5, 2.1, 5.5], [-23, 3.5, -1], [-24.5, 1.3, -7.5]], 0.12, M.wireY));
scene.add(tube([[-21.8, 2.1, 5.5], [-22, 3, -1], [-23.6, 1.3, -7.5]], 0.12, M.wireG));
scene.add(tube([[-22.6, 1.3, -10], [-15, 1.0, -14], [5, 0.6, -15], [17, 0.6, 0], [17.5, 1.0, 3]], 0.14, M.wireB));
scene.add(reg(tube([[18.6, 0.55, 9.2], [24, 0.45, 5], [25, 0.45, -3], [12, 0.45, -18], [-14, 0.45, -17], [-22.4, 1.3, -8.3]], 0.12, M.wireY), 'Button wire (to pin D2)', 'Carries the Scan button press to the Arduino.'));
scene.add(tube([[19.4, 0.55, 9.2], [24.6, 0.45, 5.2], [25.6, 0.45, -3.2], [12, 0.45, -18.6], [-14, 0.45, -17.6], [-21.9, 1.3, -8.3]], 0.12, M.wireK));
scene.add(reg(tube([[-29.1, 1.3, -11.3], [-36, 0.8, -18], [-10, 0.6, -24], [25, 0.6, -20], [34, 1.0, -9]], 0.28, M.usb), 'USB cable', 'Powers the Arduino and carries the serial CSV to the laptop.'));

// ------------------------------------------------------------------ floating spectrum
const specCanvas = document.createElement('canvas'); specCanvas.width = 1100; specCanvas.height = 520;
const specTex = new THREE.CanvasTexture(specCanvas); specTex.colorSpace = THREE.SRGBColorSpace;
const specPlane = mesh(new THREE.PlaneGeometry(26, 12.3), new THREE.MeshBasicMaterial({ map: specTex, transparent: true, depthWrite: false, toneMapped: false, opacity: 0 }), { cast: false });
specPlane.position.set(-22, 17, -17); specPlane.rotation.y = 0.32; specPlane.renderOrder = 8; scene.add(specPlane);
const meanSpec = (t) => { const ss = D.samples.filter((s) => s.type === t); return D.wl.map((_, j) => ss.reduce((a, s) => a + s.spec[j], 0) / ss.length); };
const MEAN = { PET: meanSpec('PET'), PLA: meanSpec('PLA') };
const shapeOf = (a) => { const m = a.reduce((p, v) => p + Math.log(v), 0) / a.length; return a.map((v) => Math.log(v) - m); };
function drawSpectrum() {
  const g = specCanvas.getContext('2d'), W = specCanvas.width, H = specCanvas.height;
  g.clearRect(0, 0, W, H);
  g.fillStyle = 'rgba(10,14,18,0.96)'; roundRect(g, 0, 0, W, H, 28); g.fill();
  g.strokeStyle = 'rgba(210,90,230,0.55)'; g.lineWidth = 3; roundRect(g, 1.5, 1.5, W - 3, H - 3, 27); g.stroke();
  if (!state.piece) return;
  const L = 80, R = 30, T = 70, B = 70, x0 = 1000, x1 = 1910;
  const series = [shapeOf(state.piece.spec), shapeOf(MEAN.PET), shapeOf(MEAN.PLA)];
  let lo = Math.min(...series.flat()), hi = Math.max(...series.flat()); const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const X = (w) => L + (w - x0) / (x1 - x0) * (W - L - R), Y = (v) => T + (hi - v) / (hi - lo) * (H - T - B);
  g.fillStyle = '#e8eef0'; g.font = '600 30px Inter, Segoe UI, Arial, sans-serif'; g.textAlign = 'left';
  g.fillText(state.mystery && state.scanNo === 0 ? 'Spectrum of the mystery piece' : `Spectrum of piece ${state.mystery ? '?' : state.piece.id}`, L, 46);
  g.font = '22px Inter, Segoe UI, Arial, sans-serif'; g.fillStyle = '#9fb0b6'; g.textAlign = 'right'; g.fillText('lab spectrometer, shape only', W - R, 46);
  BANDS[state.mode].win.forEach(([c, w], i) => {
    const active = i === state.activeBand;
    g.fillStyle = active ? 'rgba(210,90,230,0.55)' : 'rgba(210,90,230,0.18)';
    g.fillRect(X(c - w / 2), T, X(c + w / 2) - X(c - w / 2), H - T - B);
  });
  g.strokeStyle = 'rgba(255,255,255,0.08)'; g.lineWidth = 1; g.fillStyle = '#7f8e93'; g.font = '20px IBM Plex Mono, Consolas, monospace'; g.textAlign = 'center';
  for (let w = 1000; w <= 1900; w += 100) { g.beginPath(); g.moveTo(X(w), T); g.lineTo(X(w), H - B); g.stroke(); g.fillText(String(w), X(w), H - B + 30); }
  g.fillText('wavelength (nm)', (W + L) / 2, H - 14);
  const line = (arr, col, wd, glow) => { g.save(); if (glow) { g.shadowColor = col; g.shadowBlur = 18; } g.strokeStyle = col; g.lineWidth = wd; g.beginPath(); arr.forEach((v, j) => (j ? g.lineTo(X(D.wl[j]), Y(v)) : g.moveTo(X(D.wl[j]), Y(v)))); g.stroke(); g.restore(); };
  line(series[1], 'rgba(42,120,214,0.9)', 3); line(series[2], 'rgba(235,104,52,0.9)', 3); line(series[0], '#ffffff', 5, true);
  g.textAlign = 'left'; g.font = '20px Inter, Segoe UI, Arial, sans-serif';
  [['#ffffff', 'this piece'], ['#2a78d6', 'average PET'], ['#eb6834', 'average PLA']].forEach(([c, t], i) => { g.fillStyle = c; g.fillRect(L + i * 190, H - B + 44, 26, 5); g.fillStyle = '#c3ccd0'; g.fillText(t, L + 34 + i * 190, H - B + 52); });
  specTex.needsUpdate = true;
}
function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

// ------------------------------------------------------------------ LCD + laptop drawing
function lcd(l1, l2) {
  const g = lcdCanvas.getContext('2d'), W = lcdCanvas.width, H = lcdCanvas.height;
  g.fillStyle = '#b9cf3c'; g.fillRect(0, 0, W, H);
  const cw = (W - 30) / 16, ch = (H - 30) / 2;
  [l1, l2].forEach((l, r) => {
    const s = (l + ' '.repeat(16)).slice(0, 16);
    for (let i = 0; i < 16; i++) {
      g.fillStyle = '#a7bd30'; g.fillRect(15 + i * cw + 2, 15 + r * ch + 3, cw - 4, ch - 6);
      g.fillStyle = '#1d2a06'; g.font = `bold ${ch * 0.78}px Consolas, "Courier New", monospace`; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(s[i], 15 + i * cw + cw / 2, 15 + r * ch + ch / 2 + 2);
    }
  });
  lcdTex.needsUpdate = true;
}
function serial(line, kind = 'v') { state.log.push([line, kind]); if (state.log.length > 60) state.log.shift(); drawLaptop(); }
function drawLaptop() {
  const g = lapCanvas.getContext('2d'), W = lapCanvas.width, H = lapCanvas.height;
  g.fillStyle = '#10161a'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#1d262b'; g.fillRect(0, 0, W, 54);
  [['#e05a4f', 26], ['#d9a032', 52], ['#2fb36a', 78]].forEach(([c, x]) => { g.fillStyle = c; g.beginPath(); g.arc(x, 27, 8, 0, Math.PI * 2); g.fill(); });
  g.fillStyle = '#e8eef0'; g.font = '600 24px Inter, Segoe UI, Arial, sans-serif'; g.textAlign = 'left'; g.textBaseline = 'middle';
  g.fillText('PLA/PET scanner · Serial Monitor · COM4 · 115200 baud', 106, 28);
  g.fillStyle = '#0b0f12'; g.fillRect(0, H - 36, W, 36);
  g.fillStyle = '#6f8188'; g.font = '18px Inter, Segoe UI, Arial, sans-serif'; g.fillText('scanner_pipeline.py  ·  model: designed bands (held out)  ·  USB connected', 18, H - 18);
  g.textAlign = 'right'; g.fillText('11:42', W - 18, H - 18); g.textAlign = 'left';
  // serial log
  g.fillStyle = '#0a0e10'; g.fillRect(16, 70, 640, H - 122);
  g.font = '19px Consolas, "Courier New", monospace'; g.textBaseline = 'top';
  const lines = state.log.slice(-28);
  lines.forEach(([t, k], i) => { g.fillStyle = k === 'c' ? '#6f8c7a' : k === 'r' ? '#ffd27a' : '#b8e3c6'; g.fillText(t.length > 58 ? t.slice(0, 57) + '…' : t, 28, 82 + i * 23.5); });
  // right side
  const X0 = 680, Wr = W - X0 - 18;
  g.fillStyle = '#e8eef0'; g.font = '600 24px Inter, Segoe UI, Arial, sans-serif'; g.textBaseline = 'alphabetic';
  g.fillText('Band readings', X0, 102);
  g.font = '18px Inter, Segoe UI, Arial, sans-serif'; g.fillStyle = '#8fa0a6'; g.fillText(BANDS[state.mode].label + ' · reflectance', X0, 128);
  const names = BANDS[state.mode].names, r = state.lastReadings && state.lastReadings.mode === state.mode ? state.lastReadings.r : null;
  const bw = Wr / names.length, top = 150, h = 210;
  g.strokeStyle = '#2b363c'; g.beginPath(); g.moveTo(X0, top + h); g.lineTo(X0 + Wr, top + h); g.stroke();
  names.forEach((n, i) => {
    const val = r && i < r.length ? r[i] : 0, bh = Math.min(1, val / 2.6) * h;
    g.fillStyle = i === state.activeBand ? '#e27df2' : '#a43bb8'; g.fillRect(X0 + i * bw + bw * 0.18, top + h - bh, bw * 0.64, bh);
    g.fillStyle = '#c3ccd0'; g.font = '18px Consolas, monospace'; g.textAlign = 'center';
    g.fillText(n, X0 + i * bw + bw / 2, top + h + 24); if (val) g.fillText(val.toFixed(2), X0 + i * bw + bw / 2, top + h - bh - 8);
  });
  g.textAlign = 'left';
  // result / race / quick panel
  let y = 430;
  const panel = (title) => { g.fillStyle = '#e8eef0'; g.font = '600 24px Inter, Segoe UI, Arial, sans-serif'; g.fillText(title, X0, y); y += 36; };
  const vcol = (l) => (l === 'PLA' ? '#eb6834' : l === 'PET' ? '#4d94e8' : '#d9a032');
  if (state.quick && state.quick.kind === 'piece') {
    const { piece, said } = state.quick, t = piece.type;
    panel(`Piece ${piece.id} (${t}) scanned 20 times`);
    [['b6', 'Standard 6 LEDs'], ['b2', 'Designed 2 bands']].forEach(([m, lab]) => {
      const bw = Wr - 300, bx = X0 + 210, segs = [[said[m].PLA, '#eb6834'], [said[m].UNSURE, '#d9a032'], [said[m].PET, '#4d94e8']];
      g.fillStyle = '#c3ccd0'; g.font = '20px Inter, Segoe UI, Arial, sans-serif'; g.fillText(lab, X0, y);
      let x = bx; segs.forEach(([n, c]) => { g.fillStyle = c; g.fillRect(x, y - 18, bw * n / 20, 22); x += bw * n / 20; });
      g.fillStyle = '#e8eef0'; g.fillText(`${said[m][t]}/20`, X0 + Wr - 74, y); y += 38;
    });
    g.font = '17px Inter, Segoe UI, Arial, sans-serif';
    [['#eb6834', 'said PLA'], ['#d9a032', 'unsure'], ['#4d94e8', 'said PET']].forEach(([c, tx], i) => { g.fillStyle = c; g.fillRect(X0 + 210 + i * 120, y - 14, 14, 14); g.fillStyle = '#a9b6bb'; g.fillText(tx, X0 + 230 + i * 120, y - 2); });
    y += 40;
  } else if (state.quick) {
    const { res } = state.quick;
    panel('20 random pieces · number right');
    [['b6', 'Standard 6 LEDs'], ['b2', 'Designed 2 bands']].forEach(([m, lab]) => {
      const c = res[m].PLA[0] + res[m].PET[0], bw = Wr - 300, bx = X0 + 210;
      g.fillStyle = '#c3ccd0'; g.font = '20px Inter, Segoe UI, Arial, sans-serif'; g.fillText(lab, X0, y);
      g.fillStyle = '#3a454c'; g.fillRect(bx, y - 18, bw, 22); g.fillStyle = '#2fb36a'; g.fillRect(bx, y - 18, bw * c / 20, 22);
      g.fillStyle = '#e8eef0'; g.fillText(`${c}/20`, X0 + Wr - 74, y); y += 26;
      g.fillStyle = '#a9b6bb'; g.font = '17px Inter, Segoe UI, Arial, sans-serif';
      g.fillText(`PLA pieces ${res[m].PLA[0]}/${res[m].PLA[1]}  ·  PET pieces ${res[m].PET[0]}/${res[m].PET[1]}`, bx, y); y += 36;
    });
  }
  if (state.race) {
    panel('Race · same piece, both LED sets');
    state.race.forEach(({ mode, v, ok }) => {
      g.font = '20px Inter, Segoe UI, Arial, sans-serif'; g.fillStyle = '#c3ccd0'; g.fillText(BANDS[mode].label, X0, y);
      g.fillStyle = vcol(v.label); g.font = '600 22px Inter, Segoe UI, Arial, sans-serif'; g.fillText(`${v.label} ${(v.conf * 100).toFixed(0)}%`, X0 + 230, y);
      g.fillStyle = ok === true ? '#2fb36a' : ok === false ? '#e05a4f' : '#d9a032'; g.fillText(ok === true ? 'correct' : ok === false ? 'wrong' : 'unsure', X0 + 390, y); y += 34;
    });
  }
  const t2 = state.tally.b2, t6 = state.tally.b6;
  g.fillStyle = '#8fa0a6'; g.font = '18px Inter, Segoe UI, Arial, sans-serif';
  g.fillText(`Tally · designed ${t2[0]}/${t2[1]} · standard ${t6[0]}/${t6[1]} correct`, X0, H - 56);
  lapTex.needsUpdate = true;
}

// ------------------------------------------------------------------ tweens
const tweens = [];
const ease = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
function tween(ms, fn) { return new Promise((res) => { if (reduced) ms = Math.min(ms, 60); tweens.push({ t0: performance.now(), ms, fn, res }); }); }
const sleep = (ms) => new Promise((r) => setTimeout(r, reduced ? Math.min(ms, 40) : ms));
function flyCamera(pos, tgt, ms = 1100) {
  if (typeof hideTip === 'function') hideTip();
  const p0 = camera.position.clone(), t0 = controls.target.clone();
  return tween(ms, (k) => { const e = ease(k); camera.position.lerpVectors(p0, pos, e); controls.target.lerpVectors(t0, tgt, e); });
}
const PRESETS = {
  bench: () => [new THREE.Vector3(6, 58, 78), new THREE.Vector3(6, 3, -1)],
  chamber: () => [new THREE.Vector3(-4, 21, 46), new THREE.Vector3(-11, 12, -8)],
  electronics: () => [new THREE.Vector3(-20, 26, 26), new THREE.Vector3(-25, 1, -2)],
  lcd: () => [new THREE.Vector3(22, 11, 22), new THREE.Vector3(19, 2.8, 4)],
  laptop: () => {
    const c = lapScreen.getWorldPosition(new THREE.Vector3());
    const n = new THREE.Vector3(0, 0, 1).applyQuaternion(lapScreen.getWorldQuaternion(new THREE.Quaternion()));
    return [c.clone().add(n.multiplyScalar(38)), c];
  },
};

// ------------------------------------------------------------------ visual state
let ghostTarget = 0, ghost = 0; // 0 solid, 1 see-through
function applyGhost() {
  const op = 1 - 0.85 * ghost;
  for (const m of [M.chamber, M.chamberIn, M.lid]) { m.opacity = op; m.depthWrite = op > 0.98; }
}
function setLedSet(mode) {
  for (const k of ['b6', 'b2']) ledSets[k].grp.visible = k === mode;
}
function ledOn(mode, i, on) {
  const { led, glow } = ledSets[mode].leds[i];
  const show = on && state.cameraView;
  led.userData.mat.emissive.setHex(show ? 0xc13ad6 : 0x000000);
  glow.material.opacity = show ? 1 : 0;
  ledLight.intensity = show ? 60 : 0;
  if (on) ledLight.position.copy(glow.position);
  const showCone = on && state.cameraView;
  if (on) placeBeam(cone, ledSets[mode].leds[i].led.localToWorld(new THREE.Vector3(0, 0, 0.45)), SAMPLE_POS);
  coneMat.opacity = showCone ? 0.42 : 0; beamMat.opacity = showCone ? 0.5 : 0;
}
function allLedsOff() { for (const k of ['b6', 'b2']) ledSets[k].leds.forEach((_, i) => ledOn(k, i, false)); }

// exploded view: [object, y offset, label]
const explodeParts = [
  [lidPivot, 25, 'Lid · blocks room light'],
  [stage, 19, 'Glass window · flake rests here'],
  [ledSets.b2.grp, 14, null],
  [ledSets.b6.grp, 14, null],
  [pd, 11.5, 'InGaAs photodiode'],
  [ringBoard, 9, 'LED ring board'],
];
explodeParts.forEach((p) => { p.push(p[0].position.y); });
let explodeK = 0;
const explodeLabelsEl = $('xlabels');
const flakeHome = new THREE.Vector3();
function updateExplode(k) {
  explodeK = k;
  explodeParts.forEach(([o, dy, , y0]) => { o.position.y = y0 + dy * ease(k); });
  if (state.loaded) flake.position.y = SAMPLE_POS.y + 19 * ease(k);
}

// ------------------------------------------------------------------ UI wiring
const ui = {
  piece: $('piece'), result: $('result'), caption: $('caption'), tip: $('tip'),
};
function fillPieces() {
  for (const t of ['PLA', 'PET']) {
    const og = document.createElement('optgroup'); og.label = t + ' pieces';
    D.samples.filter((s) => s.type === t).forEach((s) => { const o = document.createElement('option'); o.value = s.id; o.textContent = `${t} · piece ${s.id}`; og.appendChild(o); });
    ui.piece.appendChild(og);
  }
}
function segment(id, key, onChange) {
  document.querySelectorAll(`#${id} button`).forEach((b) => b.addEventListener('click', () => {
    if (state.busy) return;
    document.querySelectorAll(`#${id} button`).forEach((x) => x.setAttribute('aria-pressed', x === b));
    onChange(b.dataset.k);
  }));
}
function setCaption(html) { ui.caption.innerHTML = html; ui.caption.hidden = !html; }
function eyeCaption() {
  setCaption(state.cameraView
    ? '<b>Camera view.</b> NIR light is invisible to the eye. A phone camera sees it as purple, which is how it is shown here.'
    : '<b>Eye view.</b> This is what you would actually see: nothing. 1675 to 1700 nm light is beyond what human eyes can detect.');
}
function lock(on) {
  state.busy = on;
  if (on && typeof hideTip === 'function') hideTip();
  document.querySelectorAll('[data-lock]').forEach((el) => { el.disabled = on; });
}
async function run(fn) { if (state.busy) return; lock(true); try { await fn(); } finally { lock(false); } }

async function loadPiece(s, mystery, from) {
  if (state.exploded) await toggleExplode(false);
  state.piece = s; state.mystery = mystery; state.scanNo = 0; state.race = null;
  document.querySelector('.title').classList.add('compact');
  ui.piece.value = mystery ? '' : s.id;
  const start = (from || cupPET).position.clone().add(new THREE.Vector3(0, 5, 0));
  flake.geometry.dispose(); flake.geometry = flakeGeo();
  flake.visible = true; state.loaded = true;
  const end = SAMPLE_POS.clone();
  await tween(900, (k) => {
    const e = ease(k);
    flake.position.lerpVectors(start, end, e); flake.position.y += Math.sin(Math.PI * e) * 14;
    flake.rotation.set((1 - e) * 2.4, e * 3, (1 - e) * 1.2);
  });
  lcd('READY', 'PIECE ' + (mystery ? '?' : s.id));
  ui.result.innerHTML = `<span class="muted">${mystery ? 'Mystery piece loaded.' : 'Piece ' + s.id + ' (' + s.type + ') loaded.'} Press Scan.</span>`;
  drawSpectrum();
}
async function lidTo(open, ms = 600) { const a0 = lidPivot.rotation.x, a1 = open ? -1.9 : 0; await tween(ms, (k) => { lidPivot.rotation.x = a0 + (a1 - a0) * ease(k); }); }

async function scanWith(mode, opts = {}) {
  const s = state.piece; const level = state.noise;
  state.scanNo++;
  setLedSet(mode); state.mode = mode; syncModeButtons();
  if (!state.refs) { serial('# Prototype B ready. Commands: d w m n h', 'c'); serial('> d', 'c'); serial('# dark ref stored', 'c'); serial('> w', 'c'); serial('# white ref stored', 'c'); state.refs = true; }
  if (state.headerMode !== mode) { serial('proto,sample,rep,units,' + BANDS[mode].names.map((n) => 'nm' + n).join(','), 'c'); state.headerMode = mode; }
  lcd('SCANNING  5x AVG', BANDS[mode].short.toUpperCase() + ' SET');
  await lidTo(false, 550);
  ghostTarget = 1;
  if (state.spectrum) specShow = 1;
  const m = measure(s, mode, level);
  state.lastReadings = { mode, r: [] };
  for (let i = 0; i < m.r.length; i++) {
    state.activeBand = i; drawSpectrum();
    ledOn(mode, i, true);
    state.lastReadings.r.push(m.r[i]); drawLaptop();
    lcd('LED ' + BANDS[mode].names[i] + ' NM', 'R=' + m.r[i].toFixed(3));
    await sleep(mode === 'b6' ? 420 : 700);
    ledOn(mode, i, false);
    await sleep(90);
  }
  state.activeBand = -1; drawSpectrum();
  const tag = state.mystery ? '?' : s.id;
  serial(`B,${tag},${state.scanNo},refl,` + m.r.map((v) => v.toFixed(4)).join(','), 'v');
  serial(`# P(PLA)=${m.v.p.toFixed(2)} -> ${m.v.label}`, 'r');
  const t = state.tally[mode]; t[1]++;
  const ok = m.v.label === 'UNSURE' ? null : m.v.label === s.type;
  if (ok) t[0]++; if (ok === null) t[2]++;
  lcd(m.v.label === 'UNSURE' ? 'UNSURE' : 'RESULT: ' + m.v.label, 'CONF ' + (m.v.conf * 100).toFixed(0).padStart(3) + '%  #' + String(state.scanNo).padStart(3, '0'));
  if (!state.xray) ghostTarget = 0;
  await lidTo(true, 550);
  drawLaptop();
  return { mode, v: m.v, ok };
}
function showVerdict(res) {
  const s = state.piece, { v, ok } = res;
  const okChip = ok === true ? '<span class="ok y">Correct</span>' : ok === false ? '<span class="ok n">Wrong</span>' : '<span class="ok u">Unsure, no answer given</span>';
  ui.result.innerHTML = `<span class="v ${v.label}">${v.label}</span><span class="muted">${(v.conf * 100).toFixed(0)}% confident · ${BANDS[res.mode].label}</span>${okChip}<span class="muted">${state.mystery ? 'It was ' + s.type + ' (piece ' + s.id + ').' : 'Truth: ' + s.type + '.'}</span>`;
}
async function scan() {
  if (!state.loaded) await loadPiece(pick(D.samples), true, bag);
  if (state.exploded) await toggleExplode(false);
  const res = await scanWith(state.mode);
  showVerdict(res);
}
async function race() {
  if (!state.loaded) await loadPiece(pick(D.samples), true, bag);
  if (state.exploded) await toggleExplode(false);
  state.quick = null; state.race = [];
  ui.result.innerHTML = '<span class="muted">Race: scanning with the 6 standard LEDs first…</span>';
  const a = await scanWith('b6'); state.race.push(a); drawLaptop();
  ui.result.innerHTML = '<span class="muted">Now swapping in the 2 designed bands…</span>';
  await sleep(350);
  const b = await scanWith('b2'); state.race.push(b); drawLaptop();
  const fmt = (r) => `<span class="v ${r.v.label}">${r.v.label}</span><span class="muted">${(r.v.conf * 100).toFixed(0)}%</span>${r.ok === true ? '<span class="ok y">Correct</span>' : r.ok === false ? '<span class="ok n">Wrong</span>' : '<span class="ok u">Unsure</span>'}`;
  ui.result.innerHTML = `<span class="muted">Standard 6 LEDs</span>${fmt(a)}<span class="sep"></span><span class="muted">Designed 2 bands</span>${fmt(b)}<span class="muted">Truth: ${state.piece.type}</span>`;
}
async function quickRun(kind) {
  if (kind === 'piece' && !state.loaded) await loadPiece(pick(D.samples), true, bag);
  const modes = ['b6', 'b2'];
  if (kind === 'piece') {
    const s = state.piece, said = { b6: { PLA: 0, PET: 0, UNSURE: 0 }, b2: { PLA: 0, PET: 0, UNSURE: 0 } };
    for (let i = 0; i < 20; i++) for (const m of modes) {
      const r = measure(s, m, state.noise); said[m][r.v.label]++;
      state.tally[m][1]++; if (r.v.label === s.type) state.tally[m][0]++; if (r.v.label === 'UNSURE') state.tally[m][2]++;
    }
    state.quick = { kind, piece: s, said }; state.race = null;
    serial(`# piece ${s.id} x20: std said ${s.type} ${said.b6[s.type]}/20, des ${said.b2[s.type]}/20`, 'r');
    lcd(`${s.type} PIECE x20`, `STD ${said.b6[s.type]}  DES ${said.b2[s.type]}`);
    const row = (m, t) => `<span class="muted">${t} said</span><b class="qn ${s.type}">${s.type} ${said[m][s.type]}/20</b>` +
      (said[m].UNSURE ? `<span class="muted">· unsure ${said[m].UNSURE}</span>` : '') +
      (said[m][s.type === 'PLA' ? 'PET' : 'PLA'] ? `<span class="muted">· ${s.type === 'PLA' ? 'PET' : 'PLA'} ${said[m][s.type === 'PLA' ? 'PET' : 'PLA']}</span>` : '');
    ui.result.innerHTML = `<span class="muted">${state.mystery ? 'The mystery piece was' : 'Piece ' + s.id + ' is'}</span><span class="v ${s.type}">${s.type}</span><span class="muted">scanned 20 times:</span>${row('b6', 'Standard 6 LEDs')}<span class="sep"></span>${row('b2', 'Designed 2 bands')}`;
  } else {
    const res = {}; modes.forEach((m) => { res[m] = { PLA: [0, 0], PET: [0, 0], unsure: 0 }; });
    for (let i = 0; i < 20; i++) {
      const s = pick(D.samples);
      for (const m of modes) {
        const r = measure(s, m, state.noise); res[m][s.type][1]++; state.tally[m][1]++;
        if (r.v.label === s.type) { res[m][s.type][0]++; state.tally[m][0]++; }
        if (r.v.label === 'UNSURE') { res[m].unsure++; state.tally[m][2]++; }
      }
    }
    state.quick = { kind, res }; state.race = null;
    const tot = (m) => res[m].PLA[0] + res[m].PET[0];
    serial(`# 20 random: std ${tot('b6')}/20 (PLA ${res.b6.PLA[0]}/${res.b6.PLA[1]}), des ${tot('b2')}/20 (PLA ${res.b2.PLA[0]}/${res.b2.PLA[1]})`, 'r');
    lcd('20 RANDOM', `STD ${tot('b6')}  DES ${tot('b2')}`);
    const row = (m, t) => `<span class="muted">${t}</span><b class="qn">${tot(m)}/20</b><span class="muted">· PLA pieces ${res[m].PLA[0]}/${res[m].PLA[1]} · PET pieces ${res[m].PET[0]}/${res[m].PET[1]}</span>`;
    ui.result.innerHTML = `<span class="muted">20 random pieces, number right:</span>${row('b6', 'Standard 6 LEDs')}<span class="sep"></span>${row('b2', 'Designed 2 bands')}`;
  }
  drawLaptop();
  await sleep(100);
}
let specShow = 0, specK = 0;
async function toggleExplode(on) {
  state.exploded = on; $('t-explode').setAttribute('aria-pressed', on);
  specShow = !on && state.spectrum && state.scanNo > 0 ? 1 : 0;
  ghostTarget = state.xray ? 1 : 0;
  if (on) { await Promise.all([flyCamera(new THREE.Vector3(38, 40, 64), new THREE.Vector3(0, 17, -2), 900), lidTo(false, 500)]); }
  const k0 = explodeK; await tween(900, (k) => updateExplode(k0 + ((on ? 1 : 0) - k0) * k));
  if (!on) await lidTo(true, 500);
}
function syncModeButtons() { document.querySelectorAll('#mode button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.k === state.mode)); }

// controls
fillPieces();
ui.piece.insertAdjacentHTML('afterbegin', '<option value="" disabled>Mystery piece</option>');
ui.piece.addEventListener('change', (e) => run(() => { const s = D.samples.find((x) => x.id === e.target.value); return loadPiece(s, false, s.type === 'PLA' ? cupPLA : cupPET); }));
$('b-pla').addEventListener('click', () => run(() => loadPiece(pick(D.samples.filter((s) => s.type === 'PLA')), false, cupPLA)));
$('b-pet').addEventListener('click', () => run(() => loadPiece(pick(D.samples.filter((s) => s.type === 'PET')), false, cupPET)));
$('b-mys').addEventListener('click', () => run(() => loadPiece(pick(D.samples), true, bag)));
$('b-scan').addEventListener('click', () => run(scan));
$('b-race').addEventListener('click', () => run(race));
$('b-quick').addEventListener('click', () => run(() => quickRun('piece')));
$('b-random').addEventListener('click', () => run(() => quickRun('random')));
segment('noise', 'noise', (k) => { state.noise = k; });
segment('mode', 'mode', (k) => { state.mode = k; setLedSet(k); state.race = null; drawSpectrum(); drawLaptop(); lcd(BANDS[k].label.toUpperCase().slice(0, 16), 'PRESS SCAN'); });
segment('view', 'view', (k) => { state.cameraView = k === 'camera'; allLedsOff(); eyeCaption(); });
$('t-xray').addEventListener('click', () => { if (state.busy) return; state.xray = !state.xray; $('t-xray').setAttribute('aria-pressed', state.xray); ghostTarget = state.xray || state.exploded ? 1 : 0; });
$('t-explode').addEventListener('click', () => run(() => toggleExplode(!state.exploded)));
$('t-spec').addEventListener('click', () => { state.spectrum = !state.spectrum; $('t-spec').setAttribute('aria-pressed', state.spectrum); specShow = state.spectrum && !state.exploded && (state.scanNo > 0 || state.loaded) ? 1 : 0; });
document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => { const [p, t] = PRESETS[b.dataset.preset](); flyCamera(p, t); }));
function setQuality(q) {
  const dpr = window.devicePixelRatio || 1;
  renderer.setPixelRatio(q === 'high' ? Math.min(dpr, 1.5) : q === 'medium' ? 1 : 0.75);
  renderer.shadowMap.enabled = q !== 'low'; sun.castShadow = q !== 'low';
  scene.traverse((o) => { if (o.material) { (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.needsUpdate = true; }); } });
  resize();
}
segment('quality', 'quality', setQuality);
$('panel-toggle').addEventListener('click', () => { const p = $('panel'); const hide = !p.classList.contains('collapsed'); p.classList.toggle('collapsed', hide); $('panel-toggle').setAttribute('aria-expanded', !hide); $('panel-toggle').textContent = hide ? 'Show controls' : 'Hide'; document.body.classList.toggle('panel-hidden', hide); resize(); });

// hover + click on parts
const ray = new THREE.Raycaster(); const ptr = new THREE.Vector2();
let downAt = null, tipTimer = null;
function hit(ev) {
  const r = canvas.getBoundingClientRect();
  ptr.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ptr, camera);
  const hits = ray.intersectObjects(pickables, true).filter((h) => h.object.visible && h.object.userData.part && isVisible(h.object));
  return hits.length ? hits[0].object.userData.part : null;
}
function isVisible(o) { while (o) { if (!o.visible) return false; o = o.parent; } return true; }
// Tooltip: content is rebuilt only when the hovered part changes; hit-testing runs at most once per frame.
// Labels show at once, disappear after TIP_SHOW_MS, and don't reappear on the same part until the pointer
// has moved to a different part. Hit-testing runs at most once per frame, and only after a real move.
const TIP_SHOW_MS = 2500;
let tipPart = null, tipW = 0, tipH = 0, tipIdle = null, hoverEv = null, hoverRAF = 0, dismissed = null, lastXY = [-99, -99];
function hideTip() {
  clearTimeout(tipIdle);
  if (!ui.tip.hidden) ui.tip.hidden = true;
  tipPart = null; canvas.style.cursor = '';
}
function showTip(part, x, y) {
  if (part !== dismissed) dismissed = null; // moved onto a different part (or empty space)
  if (!part || part === dismissed) { hideTip(); return; }
  if (part !== tipPart) {
    ui.tip.innerHTML = `<b>${part.name}</b><span>${part.what}</span>`;
    ui.tip.hidden = false;
    tipW = ui.tip.offsetWidth; tipH = ui.tip.offsetHeight; // measured once per part
    tipPart = part;
    canvas.style.cursor = part.action ? 'pointer' : 'help';
  }
  // keep the label off the control panel: flip it to the cursor's left when it would overlap
  const panel = $('panel'), pr = panel.classList.contains('collapsed') ? null : panel.getBoundingClientRect();
  const limit = pr && pr.width ? pr.left - 8 : window.innerWidth - 12;
  const left = x + 16 + tipW > limit ? Math.max(8, x - 16 - tipW) : x + 16;
  ui.tip.style.left = left + 'px';
  ui.tip.style.top = Math.max(8, Math.min(window.innerHeight - tipH - 12, y + 16)) + 'px';
  clearTimeout(tipIdle); tipIdle = setTimeout(() => { dismissed = tipPart; hideTip(); }, TIP_SHOW_MS);
}
canvas.addEventListener('pointermove', (ev) => {
  if (ev.pointerType !== 'mouse') return;
  if (ev.buttons || state.busy) { hideTip(); return; } // dragging the view or a scan running
  if (Math.abs(ev.clientX - lastXY[0]) + Math.abs(ev.clientY - lastXY[1]) < 4) return; // ignore tiny jitters
  lastXY = [ev.clientX, ev.clientY];
  hoverEv = ev;
  if (!hoverRAF) hoverRAF = requestAnimationFrame(() => {
    hoverRAF = 0;
    if (hoverEv && !state.busy) showTip(hit(hoverEv), hoverEv.clientX, hoverEv.clientY);
  });
});
canvas.addEventListener('pointerleave', () => { dismissed = null; hideTip(); });
canvas.addEventListener('wheel', hideTip, { passive: true });
// Track the pointer everywhere (capture phase, so nothing can swallow it). Off the 3D scene = no label.
let pointerXY = null, pointerOnScene = false;
window.addEventListener('pointermove', (ev) => {
  pointerXY = [ev.clientX, ev.clientY]; pointerOnScene = ev.target === canvas;
  if (!pointerOnScene && tipPart) hideTip();
}, { capture: true, passive: true });
document.addEventListener('mouseleave', hideTip);
// While a label is showing, re-check every frame that the pointer is still on that part.
function verifyTip() {
  if (!tipPart) return;
  if (!pointerOnScene || !pointerXY || state.busy) { hideTip(); return; }
  const part = hit({ clientX: pointerXY[0], clientY: pointerXY[1] });
  if (part !== tipPart) { hideTip(); if (part && part !== dismissed) showTip(part, pointerXY[0], pointerXY[1]); }
} // pointer over the panel or result bar
window.addEventListener('blur', hideTip);
canvas.addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; hideTip(); });
canvas.addEventListener('pointerup', (ev) => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 6) return;
  const part = hit(ev);
  if (ev.pointerType !== 'mouse' && !state.busy) { showTip(part, ev.clientX, ev.clientY); clearTimeout(tipTimer); tipTimer = setTimeout(hideTip, 3500); }
  if (!part || !part.action) return;
  if (part.action === 'scan') run(scan);
  if (part.action === 'pla') $('b-pla').click();
  if (part.action === 'pet') $('b-pet').click();
  if (part.action === 'mystery') $('b-mys').click();
});

// exploded labels (HTML, projected each frame)
const xl = explodeParts.filter((p) => p[2]).map((p) => {
  const el = document.createElement('div'); el.className = 'xlabel'; el.textContent = p[2]; explodeLabelsEl.appendChild(el); return { obj: p[0], el, dy: p[1] };
});
const filterLabel = document.createElement('div'); filterLabel.className = 'xlabel'; explodeLabelsEl.appendChild(filterLabel);
function updateLabels() {
  const show = explodeK > 0.95;
  const r = canvas.getBoundingClientRect();
  const place = (el, v, off = 9) => { v.project(camera); el.style.left = ((v.x + 1) / 2 * r.width + r.left) + 'px'; el.style.top = ((-v.y + 1) / 2 * r.height + r.top) + 'px'; el.style.setProperty('--off', off + 'px'); el.hidden = !show || v.z > 1; };
  xl.forEach(({ obj, el }) => {
    const wp = new THREE.Vector3();
    if (obj === lidPivot) lidDisc.getWorldPosition(wp); else if (obj === stage) glassDisc.getWorldPosition(wp); else if (obj === ringBoard) ringPcb.getWorldPosition(wp); else obj.getWorldPosition(wp).add(new THREE.Vector3(0, 1, 0));
    wp.x += 7.5; place(el, wp);
  });
  filterLabel.textContent = state.mode === 'b2' ? 'LEDs + bandpass filters (1675, 1700 nm)' : 'Six NIR LEDs (1200 to 1720 nm)';
  const fp = ledSets[state.mode].leds[0].led.getWorldPosition(new THREE.Vector3()); fp.x = 7.5 + 4; place(filterLabel, fp);
}

// ------------------------------------------------------------------ loop
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  // keep the scene centred in the space left of the control panel
  const off = !$('panel').classList.contains('collapsed') && w > 760 ? 320 : 0;
  camera.aspect = (w + off) / h;
  if (off) camera.setViewOffset(w + off, h, off, 0, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
let last = performance.now(), frames = 0, fpsT = last;
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  for (let i = tweens.length - 1; i >= 0; i--) {
    const tw = tweens[i]; const k = Math.min(1, (now - tw.t0) / tw.ms); tw.fn(k);
    if (k >= 1) { tweens.splice(i, 1); tw.res(); }
  }
  ghost += (ghostTarget - ghost) * Math.min(1, dt * 6); applyGhost();
  specK += (specShow - specK) * Math.min(1, dt * 5); specPlane.material.opacity = specK; specPlane.visible = specK > 0.01;
  controls.update();
  verifyTip();
  renderer.render(scene, camera);
  updateLabels();
  frames++; if (now - fpsT > 1000) { $('fps').textContent = frames + ' fps'; frames = 0; fpsT = now; }
}

// start
setLedSet(state.mode);
resize();
setQuality(window.devicePixelRatio > 1.6 ? 'medium' : 'high');
if (window.devicePixelRatio > 1.6) document.querySelectorAll('#quality button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.k === 'medium'));
lcd('PROTO B NIR LED', 'LOAD A PIECE');
drawLaptop(); drawSpectrum(); eyeCaption();
requestAnimationFrame(loop);
window.__bench = { state, tipVisible: () => !ui.tip.hidden, hitMs: (n = 200) => { const ev = { clientX: innerWidth * 0.35, clientY: innerHeight * 0.5 }; const t = performance.now(); for (let i = 0; i < n; i++) hit(ev); return (performance.now() - t) / n; }, led: (i, on) => { ghostTarget = 1; ledOn(state.mode, i, on); }, scan: () => run(scan), race: () => run(race), quick: () => run(() => quickRun('piece')), random: () => run(() => quickRun('random')), explode: (on) => run(() => toggleExplode(on)), load: (t) => run(() => loadPiece(pick(D.samples.filter((s) => s.type === t)), false, t === 'PLA' ? cupPLA : cupPET)), preset: (p) => { const [a, b] = PRESETS[p](); return flyCamera(a, b); } };
