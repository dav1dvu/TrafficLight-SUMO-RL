/**
 * Ngã tư Vọng 3D Digital Twin — Three.js WebGL Viewer powered by real SUMO simulation data.
 * Features real CC0 .glb 3D vehicle models (Kenney Car Kit + Train Kit) rendered via InstancedMesh
 * + detailed Vietnamese motorbike/rider geometry + 7-car coupled Thống Nhất train at 60 FPS offline.
 * Coordinate mapping: SUMO (x East, y North, z Up) -> Three.js (x, z, -y).
 */

import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { GLTFLoader } from "./vendor/GLTFLoader.js";
import { mergeGeometries } from "./vendor/BufferGeometryUtils.js";

const container = document.getElementById("canvas-container");
const overlay = document.getElementById("overlay-state");
const overlayTitle = document.getElementById("overlay-title");
const overlayMsg = document.getElementById("overlay-msg");
const overlaySpinner = document.getElementById("overlay-spinner");

// ---- 1. Three.js Renderer, Daylight Scene, Camera & OrbitControls ----
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xcde2f5);
scene.fog = new THREE.Fog(0xd8e8f6, 1600, 5200);

const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.8, 7800);
camera.position.set(-185, 130, 195);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 7, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.enableZoom = true;
controls.zoomSpeed = 1.25;
controls.enableRotate = true;
controls.rotateSpeed = 0.85;
controls.enablePan = true;
controls.panSpeed = 0.95;
controls.screenSpacePanning = false;
controls.minDistance = 16;
controls.maxDistance = 3600;
controls.maxPolarAngle = Math.PI * 0.49;
controls.mouseButtons = {
  LEFT: THREE.MOUSE.ROTATE,
  MIDDLE: THREE.MOUSE.DOLLY,
  RIGHT: THREE.MOUSE.PAN,
};
controls.update();

// Natural Hanoi daylight lighting
const hemiLight = new THREE.HemisphereLight(0xf2f8ff, 0x6b7280, 0.92);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff7e8, 1.48);
sunLight.position.set(220, 340, 180);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 40;
sunLight.shadow.camera.far = 980;
const dShadow = 360;
sunLight.shadow.camera.left = -dShadow;
sunLight.shadow.camera.right = dShadow;
sunLight.shadow.camera.top = dShadow;
sunLight.shadow.camera.bottom = -dShadow;
sunLight.shadow.bias = -0.0005;
scene.add(sunLight);

const baseGround = new THREE.Mesh(
  new THREE.PlaneGeometry(7600, 7600),
  new THREE.MeshStandardMaterial({ color: 0xb9c4b8, roughness: 0.95 })
);
baseGround.rotation.x = -Math.PI / 2;
baseGround.position.y = -7.5;
baseGround.receiveShadow = true;
scene.add(baseGround);

// Clean opaque surface terrain sheet at y = -0.22m so underground tunnels (-6m) NEVER bleed through
// surface intersections when satellite imagery is off; turns translucent automatically in X-ray mode (key X).
const surfaceGroundMat = new THREE.MeshStandardMaterial({
  color: 0xc2cbc0,
  roughness: 0.94,
  transparent: true,
  opacity: 1.0,
  depthWrite: true,
});
const surfaceGround = new THREE.Mesh(new THREE.PlaneGeometry(7600, 7600), surfaceGroundMat);
surfaceGround.rotation.x = -Math.PI / 2;
surfaceGround.position.y = -0.22;
surfaceGround.receiveShadow = true;
scene.add(surfaceGround);

const grpSatellite = new THREE.Group();
const grpRoads = new THREE.Group();
const grpTunnels = new THREE.Group();
const grpBuildings = new THREE.Group();
const grpPiers = new THREE.Group();
const grpSignals = new THREE.Group();
scene.add(grpSatellite, grpRoads, grpTunnels, grpBuildings, grpPiers, grpSignals);
let satMaterial = null;

function toThree(x, y, z = 0) {
  return new THREE.Vector3(x, z, -y);
}

// ---- Geometry Helpers for Seamless Mitered Roads, Markings & Buildings ----
function extendPolylineEnds(pts3d, extendDist) {
  const n = pts3d.length;
  if (n < 2 || extendDist <= 0) return pts3d;
  const out = pts3d.map((p) => [p[0], p[1], p[2]]);
  const d0x = out[1][0] - out[0][0];
  const d0y = out[1][1] - out[0][1];
  const l0 = Math.hypot(d0x, d0y);
  if (l0 > 0.2) {
    out[0][0] -= (d0x / l0) * extendDist;
    out[0][1] -= (d0y / l0) * extendDist;
  }
  const d1x = out[n - 1][0] - out[n - 2][0];
  const d1y = out[n - 1][1] - out[n - 2][1];
  const l1 = Math.hypot(d1x, d1y);
  if (l1 > 0.2) {
    out[n - 1][0] += (d1x / l1) * extendDist;
    out[n - 1][1] += (d1y / l1) * extendDist;
  }
  return out;
}

function computeMiterFrames(pts3d) {
  const n = pts3d.length;
  const segDirs = [];
  for (let i = 0; i < n - 1; i++) {
    const dx = pts3d[i + 1][0] - pts3d[i][0];
    const dy = pts3d[i + 1][1] - pts3d[i][1];
    const len = Math.hypot(dx, dy) || 1;
    segDirs.push([dx / len, dy / len]);
  }
  const frames = [];
  for (let i = 0; i < n; i++) {
    if (i === 0) {
      const [dx, dy] = segDirs[0];
      frames.push({ nx: -dy, ny: dx, miter: 1.0 });
    } else if (i === n - 1) {
      const [dx, dy] = segDirs[n - 2];
      frames.push({ nx: -dy, ny: dx, miter: 1.0 });
    } else {
      const [dx0, dy0] = segDirs[i - 1];
      const [dx1, dy1] = segDirs[i];
      const n0x = -dy0, n0y = dx0;
      const n1x = -dy1, n1y = dx1;
      let bx = n0x + n1x;
      let by = n0y + n1y;
      const blen = Math.hypot(bx, by);
      if (blen < 1e-4) {
        frames.push({ nx: n0x, ny: n0y, miter: 1.0 });
      } else {
        bx /= blen;
        by /= blen;
        const cosHalf = Math.max(0.55, bx * n0x + by * n0y);
        frames.push({ nx: bx, ny: by, miter: Math.min(1.55, 1.0 / cosHalf) });
      }
    }
  }
  return frames;
}

function offsetPolylineLateral(pts, latOffset, zExtra) {
  const n = pts.length;
  const frames = computeMiterFrames(pts);
  const out = [];
  for (let i = 0; i < n; i++) {
    const cur = pts[i];
    const { nx, ny, miter } = frames[i];
    const off = latOffset * miter;
    out.push([cur[0] + nx * off, cur[1] + ny * off, cur[2] + zExtra]);
  }
  return out;
}

function createRibbonGeometry(pts3d, width, yOffset, slabDepth = 0, extendEnd = 0) {
  const src = extendEnd > 0 ? extendPolylineEnds(pts3d, extendEnd) : pts3d;
  const n = src.length;
  if (n < 2) return null;
  const halfW = width * 0.5;
  const frames = computeMiterFrames(src);
  const leftTop = [];
  const rightTop = [];

  for (let i = 0; i < n; i++) {
    const cur = src[i];
    const { nx, ny, miter } = frames[i];
    const off = halfW * miter;
    const zTop = cur[2] + yOffset;
    leftTop.push([cur[0] + nx * off, zTop, -(cur[1] + ny * off)]);
    rightTop.push([cur[0] - nx * off, zTop, -(cur[1] - ny * off)]);
  }

  const positions = [];
  const normals = [];
  const pushTri = (a, b, c, nrm) => {
    positions.push(...a, ...b, ...c);
    normals.push(...nrm, ...nrm, ...nrm);
  };

  for (let i = 0; i < n - 1; i++) {
    const l0 = leftTop[i], r0 = rightTop[i];
    const l1 = leftTop[i + 1], r1 = rightTop[i + 1];
    // Flat clean upward normal on asphalt top (avoids dark diagonal shading across bridges!)
    pushTri(l0, r0, r1, [0, 1, 0]);
    pushTri(l0, r1, l1, [0, 1, 0]);

    if (slabDepth > 0.05) {
      const l0b = [l0[0], l0[1] - slabDepth, l0[2]];
      const r0b = [r0[0], r0[1] - slabDepth, r0[2]];
      const l1b = [l1[0], l1[1] - slabDepth, l1[2]];
      const r1b = [r1[0], r1[1] - slabDepth, r1[2]];
      // Exact outward side-wall normals per segment
      let sdx = src[i + 1][0] - src[i][0];
      let sdy = src[i + 1][1] - src[i][1];
      const slen = Math.hypot(sdx, sdy) || 1;
      sdx /= slen;
      sdy /= slen;
      const lnrm = [-sdy, 0, -sdx];
      const rnrm = [sdy, 0, sdx];
      pushTri(l0, l1, l1b, lnrm);
      pushTri(l0, l1b, l0b, lnrm);
      pushTri(r0, r1b, r1, rnrm);
      pushTri(r0, r0b, r1b, rnrm);
      pushTri(l0b, r1b, r0b, [0, -1, 0]);
      pushTri(l0b, l1b, r1b, [0, -1, 0]);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  return geom;
}

/**
 * Sample a 3D polyline at distance s along its 2D arc length.
 */
function samplePolyline(pts, cums, s) {
  const total = cums[cums.length - 1];
  const clamped = Math.max(0, Math.min(total, s));
  for (let i = 0; i < pts.length - 1; i++) {
    if (clamped >= cums[i] && clamped <= cums[i + 1]) {
      const seg = cums[i + 1] - cums[i];
      const f = seg > 1e-6 ? (clamped - cums[i]) / seg : 0;
      return [
        pts[i][0] + f * (pts[i + 1][0] - pts[i][0]),
        pts[i][1] + f * (pts[i + 1][1] - pts[i][1]),
        pts[i][2] + f * (pts[i + 1][2] - pts[i][2]),
      ];
    }
  }
  return pts[pts.length - 1];
}

function polylineCums(pts) {
  const cums = [0];
  for (let i = 0; i < pts.length - 1; i++) {
    cums.push(cums[i] + Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]));
  }
  return cums;
}

function createSkewedRoadGeometry(
  rightLanePts,
  leftLanePts,
  laneWidth,
  pad,
  yOffset,
  slabDepth = 0,
  extendEnd = 0,
  isRampAbutment = false
) {
  if (!rightLanePts || !leftLanePts || rightLanePts.length < 2 || leftLanePts.length < 2) return null;
  const rSrc = extendEnd > 0 ? extendPolylineEnds(rightLanePts, extendEnd) : rightLanePts;
  const lSrc = extendEnd > 0 ? extendPolylineEnds(leftLanePts, extendEnd) : leftLanePts;
  const halfLane = laneWidth * 0.5 + pad;
  const rEdge = offsetPolylineLateral(rSrc, -halfLane, yOffset);
  const lEdge = offsetPolylineLateral(lSrc, +halfLane, yOffset);

  const cr = polylineCums(rEdge);
  const cl = polylineCums(lEdge);
  const lenR = cr[cr.length - 1];
  const lenL = cl[cl.length - 1];
  if (lenR < 0.05 || lenL < 0.05) return null;

  // Merge normalized arc-length stations from both outer boundaries so exact skewed stop-bar corners match SUMO!
  const fracSet = new Set([0, 1]);
  for (const v of cr) fracSet.add(Math.round((v / lenR) * 10000) / 10000);
  for (const v of cl) fracSet.add(Math.round((v / lenL) * 10000) / 10000);
  const fracs = Array.from(fracSet).sort((a, b) => a - b);

  const leftTop = [];
  const rightTop = [];
  for (const f of fracs) {
    const pR = samplePolyline(rEdge, cr, f * lenR);
    const pL = samplePolyline(lEdge, cl, f * lenL);
    rightTop.push([pR[0], pR[2], -pR[1]]);
    leftTop.push([pL[0], pL[2], -pL[1]]);
  }

  const positions = [];
  const normals = [];
  const pushTri = (a, b, c, nrm) => {
    positions.push(...a, ...b, ...c);
    normals.push(...nrm, ...nrm, ...nrm);
  };

  for (let i = 0; i < leftTop.length - 1; i++) {
    const l0 = leftTop[i], r0 = rightTop[i];
    const l1 = leftTop[i + 1], r1 = rightTop[i + 1];
    pushTri(l0, r0, r1, [0, 1, 0]);
    pushTri(l0, r1, l1, [0, 1, 0]);

    if (slabDepth > 0.05) {
      const avgY0 = 0.5 * (l0[1] + r0[1]);
      const avgY1 = 0.5 * (l1[1] + r1[1]);
      // On sloped VĐ2 ramps (0.15m < y < 5.8m), extend concrete deck all the way to ground as solid abutment!
      const b0 = isRampAbutment && avgY0 < 5.8 ? -0.15 : avgY0 - slabDepth;
      const b1 = isRampAbutment && avgY1 < 5.8 ? -0.15 : avgY1 - slabDepth;
      const l0b = [l0[0], Math.min(l0[1] - 0.12, b0), l0[2]];
      const r0b = [r0[0], Math.min(r0[1] - 0.12, b0), r0[2]];
      const l1b = [l1[0], Math.min(l1[1] - 0.12, b1), l1[2]];
      const r1b = [r1[0], Math.min(r1[1] - 0.12, b1), r1[2]];
      let sdx = (l1[0] + r1[0] - l0[0] - r0[0]) * 0.5;
      let sdz = (l1[2] + r1[2] - l0[2] - r0[2]) * 0.5;
      const slen = Math.hypot(sdx, sdz) || 1;
      sdx /= slen;
      sdz /= slen;
      const lnrm = [sdz, 0, -sdx];
      const rnrm = [-sdz, 0, sdx];
      pushTri(l0, l1, l1b, lnrm);
      pushTri(l0, l1b, l0b, lnrm);
      pushTri(r0, r1b, r1, rnrm);
      pushTri(r0, r0b, r1b, rnrm);
      pushTri(l0b, r1b, r0b, [0, -1, 0]);
      pushTri(l0b, l1b, r1b, [0, -1, 0]);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  return geom;
}

function createExtrudedPolygon(pts2d, height, yBase = 0) {
  if (pts2d.length < 3) return null;
  const shape = new THREE.Shape();
  shape.moveTo(pts2d[0][0], pts2d[0][1]);
  for (let i = 1; i < pts2d.length; i++) shape.lineTo(pts2d[i][0], pts2d[i][1]);
  shape.closePath();
  const geom = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false });
  geom.rotateX(-Math.PI / 2);
  if (yBase !== 0) geom.translate(0, yBase, 0);
  return geom;
}

// ---- 2. Static 3-Level Scene ----
let tlsPhases = [];
let tlsCycle = 160.0;
const signalLamps = [];

function buildStaticScene(data) {
  if (data.satellite) {
    const sat = data.satellite;
    new THREE.TextureLoader().load(sat.file, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(16, renderer.capabilities.getMaxAnisotropy());
      satMaterial = new THREE.MeshStandardMaterial({
        map: tex,
        roughness: 0.92,
        metalness: 0.0,
        transparent: true,
        opacity: 1.0,
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(sat.w, sat.h), satMaterial);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set(sat.cx, -0.18, -sat.cy);
      mesh.receiveShadow = true;
      grpSatellite.add(mesh);
    });
  }

  const greenMat = new THREE.MeshStandardMaterial({ color: 0x5f9e5a, roughness: 0.95 });
  for (const g of data.greens || []) {
    const geom = createExtrudedPolygon(g.pts, 0.14, -0.10);
    if (geom) {
      const m = new THREE.Mesh(geom, greenMat);
      m.receiveShadow = true;
      grpRoads.add(m);
    }
  }
  const waterMat = new THREE.MeshStandardMaterial({ color: 0x3b82b6, roughness: 0.35, metalness: 0.1 });
  for (const w of data.waters || []) {
    const geom = createExtrudedPolygon(w.pts, 0.12, -0.14);
    if (geom) grpRoads.add(new THREE.Mesh(geom, waterMat));
  }

  // Level-matched junction asphalt patches with polygonOffset (zero visible seams or Z-fighting!)
  const juncGeomsByLevel = { 1: [], 2: [], 3: [] };
  for (const j of data.junctions || []) {
    const lvl = j.level === 3 ? 3 : j.level === 2 ? 2 : 1;
    const topZ = j.z + (lvl === 1 ? 0.118 : 0.078);
    const geom = createExtrudedPolygon(j.pts, 0.16, topZ - 0.16);
    if (!geom) continue;
    const gNon = geom.index ? geom.toNonIndexed() : geom;
    for (const k of Object.keys(gNon.attributes)) {
      if (k !== "position" && k !== "normal") gNon.deleteAttribute(k);
    }
    juncGeomsByLevel[lvl].push(gNon);
  }

/**
 * Build crisp QCVN 41 dashed white lane divider stripes (3.0m paint / 5.0m gap, 0.14m wide)
 * placed strictly on the midpoint BOUNDARY between adjacent lanes (never on lane centerlines).
 */
function buildDashedLaneDividers(roads) {
  const positions = [];
  const normals = [];
  const DASH_LEN = 3.0;
  const GAP_LEN = 5.0;
  const HALF_W = 0.07; // 0.14m standard painted lane stripe width

  const pushTri = (a, b, c) => {
    positions.push(...a, ...b, ...c);
    normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0);
  };

  for (const road of roads) {
    if (!road.lanes || road.lanes.length < 2) continue;
    const yOff = (road.level === 1 ? 0.12 : 0.08) + 0.035;

    for (let li = 0; li < road.lanes.length - 1; li++) {
      const lA = road.lanes[li];
      const lB = road.lanes[li + 1];
      if (lA.length < 2 || lB.length < 2) continue;
      const cA = polylineCums(lA);
      const cB = polylineCums(lB);
      const lenA = cA[cA.length - 1];
      const lenB = cB[cB.length - 1];
      const total = Math.min(lenA, lenB);
      if (total < 6.0) continue;

      // Start 2m after edge start, stop 2m before stop-bar
      for (let s = 2.0; s + DASH_LEN <= total - 2.0; s += DASH_LEN + GAP_LEN) {
        const f0 = s / total;
        const f1 = (s + DASH_LEN) / total;
        const a0 = samplePolyline(lA, cA, f0 * lenA);
        const b0 = samplePolyline(lB, cB, f0 * lenB);
        const a1 = samplePolyline(lA, cA, f1 * lenA);
        const b1 = samplePolyline(lB, cB, f1 * lenB);

        // Exact boundary midpoint between lane li and lane li+1
        const p0 = [(a0[0] + b0[0]) * 0.5, (a0[1] + b0[1]) * 0.5, (a0[2] + b0[2]) * 0.5 + yOff];
        const p1 = [(a1[0] + b1[0]) * 0.5, (a1[1] + b1[1]) * 0.5, (a1[2] + b1[2]) * 0.5 + yOff];

        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        const dlen = Math.hypot(dx, dy);
        if (dlen < 0.2) continue;
        dx /= dlen;
        dy /= dlen;
        const nx = -dy * HALF_W;
        const ny = dx * HALF_W;

        const q0 = [p0[0] + nx, p0[2], -(p0[1] + ny)];
        const q1 = [p0[0] - nx, p0[2], -(p0[1] - ny)];
        const q2 = [p1[0] - nx, p1[2], -(p1[1] - ny)];
        const q3 = [p1[0] + nx, p1[2], -(p1[1] + ny)];

        pushTri(q0, q1, q2);
        pushTri(q0, q2, q3);
      }
    }
  }

  if (!positions.length) return null;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  const mat = new THREE.MeshBasicMaterial({ color: 0xf1f5f9, side: THREE.DoubleSide });
  return new THREE.Mesh(geom, mat);
}

  const matTunnel = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.78 });
  const matTunnelGlow = new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide });
  const matGround = new THREE.MeshStandardMaterial({ color: 0x2f3640, roughness: 0.88 });
  const matGroundJunc = new THREE.MeshStandardMaterial({
    color: 0x2f3640,
    roughness: 0.88,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const matOverpass = new THREE.MeshStandardMaterial({ color: 0x3b434f, roughness: 0.82 });
  const matOverpassJunc = new THREE.MeshStandardMaterial({
    color: 0x3b434f,
    roughness: 0.82,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const matVd2 = new THREE.MeshStandardMaterial({ color: 0x454f5e, roughness: 0.78 });
  const matVd2Junc = new THREE.MeshStandardMaterial({
    color: 0x454f5e,
    roughness: 0.78,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const matConcreteDeck = new THREE.MeshStandardMaterial({ color: 0xc2c8cf, roughness: 0.85 });

  // Add batched level-matched junctions (3 draw calls total, identical RGB to connecting roads!)
  const juncMatMap = { 1: matGroundJunc, 2: matOverpassJunc, 3: matVd2Junc };
  for (const lvl of [1, 2, 3]) {
    if (!juncGeomsByLevel[lvl].length) continue;
    const mergedJ = mergeGeometries(juncGeomsByLevel[lvl], false);
    for (const g of juncGeomsByLevel[lvl]) g.dispose();
    if (mergedJ) {
      const jm = new THREE.Mesh(mergedJ, juncMatMap[lvl]);
      jm.receiveShadow = true;
      grpRoads.add(jm);
    }
  }

  // Build ONE unified seamless asphalt ribbon & concrete deck slab per road carriageway (eliminates inter-lane cracks!)
  const asphaltBuckets = { 0: [], 1: [], 2: [], 3: [] };
  const deckGeoms = [];
  const tunnelStripGeoms = [];
  const edgeLineGeoms = [];
  const yellowLineGeoms = [];

  for (const road of data.roads || []) {
    const isTunnel = road.level === 0;
    const isElevated = road.level >= 2;
    const yOff = isTunnel ? 0.06 : road.level === 1 ? 0.12 : 0.08;
    const slabH = road.level === 3 ? 1.35 : road.level === 2 ? 0.95 : 0;
    const centerPts = road.center && road.center.length >= 2 ? road.center : road.lanes[0];
    const totalWidth = road.nLanes * road.width + (isElevated ? 0.24 : 0.16);
    const pad = isElevated ? 0.12 : 0.08;
    const endExtend = road.internal ? 0.45 : isElevated ? 0.35 : 0.55;
    const useSkewed = !road.internal && road.lanes && road.lanes.length >= 2;

    // Detect sloped VĐ2 ramps (touches ground z<2m and climbs to z>8m) to render solid concrete abutment walls!
    let isRampAbutment = false;
    if (road.level === 3 && !road.internal && centerPts.length >= 2) {
      let minZ = Infinity;
      let maxZ = -Infinity;
      for (const p of centerPts) {
        if (p[2] < minZ) minZ = p[2];
        if (p[2] > maxZ) maxZ = p[2];
      }
      isRampAbutment = minZ < 2.0 && maxZ > 8.0;
    }

    const roadGeom = useSkewed
      ? createSkewedRoadGeometry(
          road.lanes[0],
          road.lanes[road.lanes.length - 1],
          road.width,
          pad,
          yOff,
          0,
          endExtend,
          false
        )
      : createRibbonGeometry(centerPts, totalWidth, yOff, 0, endExtend);
    if (roadGeom) asphaltBuckets[road.level].push(roadGeom);

    if (isTunnel) {
      const stripGeom = createRibbonGeometry(centerPts, 0.26, yOff + 0.05, 0, 0.15);
      if (stripGeom) tunnelStripGeoms.push(stripGeom);
    }

    if (isElevated) {
      const deckGeom =
        useSkewed || isRampAbutment
          ? createSkewedRoadGeometry(
              road.lanes[0],
              road.lanes[road.lanes.length - 1],
              road.width,
              pad + 0.23,
              yOff - 0.06,
              slabH,
              endExtend,
              isRampAbutment
            )
          : createRibbonGeometry(centerPts, totalWidth + 0.46, yOff - 0.06, slabH, endExtend);
      if (deckGeom) deckGeoms.push(deckGeom);
    }

    // QCVN 41:2019/BGTVT Road Markings:
    //  - YELLOW (#facc15) separating opposing directions (double yellow on >=2 lanes/dir, single yellow on 1 lane/dir)
    //    and yellow inner median-edge stripe on divided multi-lane highways.
    //  - WHITE (#e2e8f0) solid outer right shoulder line & white dashed same-direction lane dividers.
    if (!road.internal && centerPts.length >= 2) {
      const cums = polylineCums(centerPts);
      const roadLen = cums[cums.length - 1];
      if (roadLen >= 8.0) {
        const edgeOff = totalWidth * 0.5 - 0.14;
        if (road.yellowCenter) {
          // Undivided 2-way road: yellow centerline right on inner left edge (+n) between opposing directions
          const centerOffset = totalWidth * 0.5;
          if (road.nLanes >= 2) {
            // QCVN 41 vạch 1.3: double solid yellow line for wide 2-way streets (>= 4 lanes total)
            for (const d of [-0.11, 0.11]) {
              const yPts = offsetPolylineLateral(centerPts, centerOffset + d, yOff + 0.03);
              const yg = createRibbonGeometry(yPts, 0.11, 0.0, 0, 0);
              if (yg) yellowLineGeoms.push(yg);
            }
          } else {
            // QCVN 41 vạch 1.2: single solid yellow centerline for 2-lane bidirectional streets
            const yPts = offsetPolylineLateral(centerPts, centerOffset, yOff + 0.03);
            const yg = createRibbonGeometry(yPts, 0.15, 0.0, 0, 0);
            if (yg) yellowLineGeoms.push(yg);
          }
          // Outer right shoulder line in white
          const rPts = offsetPolylineLateral(centerPts, -edgeOff, yOff + 0.025);
          const rg = createRibbonGeometry(rPts, 0.12, 0.0, 0, 0);
          if (rg) edgeLineGeoms.push(rg);
        } else if (road.yellowPartner) {
          // Opposite half of undivided 2-way road: white outer right shoulder only (yellow centerline already drawn by partner)
          const rPts = offsetPolylineLateral(centerPts, -edgeOff, yOff + 0.025);
          const rg = createRibbonGeometry(rPts, 0.12, 0.0, 0, 0);
          if (rg) edgeLineGeoms.push(rg);
        } else if (road.nLanes >= 2 && roadLen >= 12.0) {
          // Divided carriageway (Giải Phóng, Trường Chinh, Đại La, VĐ2, Đại Cồ Việt, Xã Đàn, Kim Đồng):
          // Yellow inner median-edge line (+n) + white outer right shoulder line (-n)
          const lPts = offsetPolylineLateral(centerPts, edgeOff, yOff + 0.028);
          const lg = createRibbonGeometry(lPts, 0.14, 0.0, 0, 0);
          if (lg) yellowLineGeoms.push(lg);
          const rPts = offsetPolylineLateral(centerPts, -edgeOff, yOff + 0.025);
          const rg = createRibbonGeometry(rPts, 0.13, 0.0, 0, 0);
          if (rg) edgeLineGeoms.push(rg);
        }
      }
    }
  }

  const asphaltMatMap = { 0: matTunnel, 1: matGround, 2: matOverpass, 3: matVd2 };
  for (const lvl of [0, 1, 2, 3]) {
    if (!asphaltBuckets[lvl].length) continue;
    const merged = mergeGeometries(asphaltBuckets[lvl], false);
    for (const g of asphaltBuckets[lvl]) g.dispose();
    if (merged) {
      const m = new THREE.Mesh(merged, asphaltMatMap[lvl]);
      m.receiveShadow = true;
      if (lvl >= 2) m.castShadow = true;
      (lvl === 0 ? grpTunnels : grpRoads).add(m);
    }
  }
  if (deckGeoms.length) {
    const mergedDeck = mergeGeometries(deckGeoms, false);
    for (const g of deckGeoms) g.dispose();
    if (mergedDeck) {
      const dm = new THREE.Mesh(mergedDeck, matConcreteDeck);
      dm.castShadow = true;
      dm.receiveShadow = true;
      grpRoads.add(dm);
    }
  }
  if (tunnelStripGeoms.length) {
    const mergedStrip = mergeGeometries(tunnelStripGeoms, false);
    for (const g of tunnelStripGeoms) g.dispose();
    if (mergedStrip) grpTunnels.add(new THREE.Mesh(mergedStrip, matTunnelGlow));
  }
  if (edgeLineGeoms.length) {
    const mergedEdge = mergeGeometries(edgeLineGeoms, false);
    for (const g of edgeLineGeoms) g.dispose();
    if (mergedEdge) {
      const matEdgeLine = new THREE.MeshBasicMaterial({ color: 0xe2e8f0, side: THREE.DoubleSide });
      grpRoads.add(new THREE.Mesh(mergedEdge, matEdgeLine));
    }
  }
  if (yellowLineGeoms.length) {
    const mergedYellow = mergeGeometries(yellowLineGeoms, false);
    for (const g of yellowLineGeoms) g.dispose();
    if (mergedYellow) {
      const matYellowLine = new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide });
      grpRoads.add(new THREE.Mesh(mergedYellow, matYellowLine));
    }
  }

  // Add ONLY crisp dashed white lane dividers between adjacent lanes (skip internal connectors)
  const dashedMesh = buildDashedLaneDividers((data.roads || []).filter((r) => !r.internal));
  if (dashedMesh) grpRoads.add(dashedMesh);

  // Add 3D Concrete Parapets + Metallic Steel Safety Guardrails along BOTH outer & median edges
  // of Vành đai 2 trên cao (+14m, incl. 6 ramps) and Cầu vượt Ngã tư Vọng (+6m & NW overpasses).
  const concreteBarrierGeoms = [];
  const steelRailGeoms = [];

  for (const road of data.roads || []) {
    if (road.level < 2 || !road.lanes || !road.lanes.length) continue;
    const centerPts = road.center && road.center.length >= 2 ? road.center : road.lanes[0];
    if (centerPts.length < 2) continue;
    const totalWidth = road.nLanes * road.width + 0.24;
    const wallOffset = totalWidth * 0.5 + 0.16;
    const yBase = 0.08;
    const endExtend = road.internal ? 0.45 : 0.35;

    const edgeSpecs = [
      { sign: -1, hasSteel: true }, // Outer safety parapet + steel top rail
      { sign: 1, hasSteel: road.level === 3 }, // Median New Jersey parapet (+ steel rail on VĐ2)
    ];

    for (const sp of edgeSpecs) {
      const wallLine = offsetPolylineLateral(centerPts, sp.sign * wallOffset, yBase + 0.88);
      const wallGeom = createRibbonGeometry(wallLine, 0.30, 0.0, 0.96, endExtend);
      if (wallGeom) concreteBarrierGeoms.push(wallGeom);

      if (sp.hasSteel) {
        const railLine = offsetPolylineLateral(centerPts, sp.sign * wallOffset, yBase + 1.24);
        const railGeom = createRibbonGeometry(railLine, 0.11, 0.0, 0.10, endExtend);
        if (railGeom) steelRailGeoms.push(railGeom);

        // Vertical steel stanchions every 4.5m connecting concrete parapet (+0.88m) to top rail (+1.24m)
        const cums = polylineCums(wallLine);
        const totalLen = cums[cums.length - 1];
        for (let s = 2.0; s < totalLen - 1.5; s += 4.5) {
          const p = samplePolyline(wallLine, cums, s);
          const post = new THREE.BoxGeometry(0.09, 0.38, 0.09).toNonIndexed();
          post.translate(p[0], p[2] + 0.16, -p[1]);
          for (const k of Object.keys(post.attributes)) {
            if (k !== "position" && k !== "normal") post.deleteAttribute(k);
          }
          steelRailGeoms.push(post);
        }
      }
    }
  }

  if (concreteBarrierGeoms.length) {
    const mergedWall = mergeGeometries(concreteBarrierGeoms, false);
    for (const g of concreteBarrierGeoms) g.dispose();
    if (mergedWall) {
      const matParapet = new THREE.MeshStandardMaterial({ color: 0xd6dce3, roughness: 0.78, metalness: 0.05 });
      const wallMesh = new THREE.Mesh(mergedWall, matParapet);
      wallMesh.castShadow = true;
      wallMesh.receiveShadow = true;
      grpRoads.add(wallMesh);
    }
  }
  if (steelRailGeoms.length) {
    const mergedRail = mergeGeometries(steelRailGeoms, false);
    for (const g of steelRailGeoms) g.dispose();
    if (mergedRail) {
      const matGuardSteel = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.32, metalness: 0.72 });
      const railMesh = new THREE.Mesh(mergedRail, matGuardSteel);
      railMesh.castShadow = true;
      grpRoads.add(railMesh);
    }
  }

  // North-South Railway (batched smooth ballast + mitered twin steel rails)
  const matBallast = new THREE.MeshStandardMaterial({ color: 0x7a6f62, roughness: 0.96 });
  const matRailSteel = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.75, roughness: 0.3 });
  const ballastGeoms = [];
  const railSteelGeoms = [];
  for (const r of data.rails || []) {
    const bg = createRibbonGeometry(r.pts, 3.6, 0.08, 0, 0.35);
    if (bg) ballastGeoms.push(bg);
    for (const side of [-0.6, 0.6]) {
      const railPts = offsetPolylineLateral(r.pts, side, 0.20);
      const rg = createRibbonGeometry(railPts, 0.16, 0.0, 0.10, 0.35);
      if (rg) railSteelGeoms.push(rg);
    }
  }
  if (ballastGeoms.length) {
    const mb = mergeGeometries(ballastGeoms, false);
    for (const g of ballastGeoms) g.dispose();
    if (mb) grpRoads.add(new THREE.Mesh(mb, matBallast));
  }
  if (railSteelGeoms.length) {
    const mr = mergeGeometries(railSteelGeoms, false);
    for (const g of railSteelGeoms) g.dispose();
    if (mr) grpRoads.add(new THREE.Mesh(mr, matRailSteel));
  }

  // Batched 3D Urban Buildings (merged by palette bucket -> 5 draw calls for 4,700+ buildings = 60 FPS!)
  const bldgPalette = [0xd9cfc1, 0xcfc5b6, 0xe2d9cc, 0xc7bfb2, 0xd4cbc0];
  const bldgBuckets = bldgPalette.map(() => []);
  for (let i = 0; i < (data.buildings || []).length; i++) {
    const b = data.buildings[i];
    const geom = createExtrudedPolygon(b.pts, b.h, -0.1);
    if (!geom) continue;
    const gNon = geom.index ? geom.toNonIndexed() : geom;
    for (const k of Object.keys(gNon.attributes)) {
      if (k !== "position" && k !== "normal") gNon.deleteAttribute(k);
    }
    bldgBuckets[i % bldgPalette.length].push(gNon);
  }
  for (let bi = 0; bi < bldgPalette.length; bi++) {
    if (!bldgBuckets[bi].length) continue;
    const mergedBldg = mergeGeometries(bldgBuckets[bi], false);
    for (const g of bldgBuckets[bi]) g.dispose();
    if (!mergedBldg) continue;
    const mat = new THREE.MeshStandardMaterial({ color: bldgPalette[bi], roughness: 0.86, metalness: 0.02 });
    const mesh = new THREE.Mesh(mergedBldg, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    grpBuildings.add(mesh);
  }

  // Batched 3D Concrete Bridge Piers (1 draw call for all 101 piers!)
  const pierGeoms = [];
  for (const p of data.piers || []) {
    const geom = createExtrudedPolygon(p.pts, p.h, -0.1);
    if (!geom) continue;
    const gNon = geom.index ? geom.toNonIndexed() : geom;
    for (const k of Object.keys(gNon.attributes)) {
      if (k !== "position" && k !== "normal") gNon.deleteAttribute(k);
    }
    pierGeoms.push(gNon);
  }
  if (pierGeoms.length) {
    const mergedPiers = mergeGeometries(pierGeoms, false);
    for (const g of pierGeoms) g.dispose();
    if (mergedPiers) {
      const pierMat = new THREE.MeshStandardMaterial({ color: 0x9aa3ad, roughness: 0.84 });
      const mesh = new THREE.Mesh(mergedPiers, pierMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      grpPiers.add(mesh);
    }
  }

  // 4 Traffic Signal Pillars
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.5, roughness: 0.4 });
  const signalSpecs = [
    { x: -34, y: -15, group: "EW" },
    { x: 38, y: 12, group: "EW" },
    { x: 16, y: -38, group: "NS" },
    { x: -16, y: 36, group: "NS" },
  ];
  for (const sp of signalSpecs) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.28, 4.8, 8), poleMat);
    pole.position.set(sp.x, 2.4, -sp.y);
    pole.castShadow = true;
    grpSignals.add(pole);

    const lampMat = new THREE.MeshStandardMaterial({
      color: 0x22c55e,
      emissive: 0x22c55e,
      emissiveIntensity: 1.4,
      roughness: 0.2,
    });
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.85, 14, 14), lampMat);
    lamp.position.set(sp.x, 5.1, -sp.y);
    grpSignals.add(lamp);
    signalLamps.push({ mesh: lamp, mat: lampMat, group: sp.group });
  }

  tlsPhases = data.tlsPhases || [];
  tlsCycle = tlsPhases.reduce((acc, p) => acc + p.dur, 0) || 160.0;
}

// ---- 3. Real CC0 GLB Vehicle InstancedMesh Loader + Detailed Vietnamese Motorbike ----
const gltfLoader = new GLTFLoader();

/**
 * Load a single-material CC0 .glb model, bake child transforms, normalize bottom to y=0,
 * center on XZ, rotate to face -Z (Three.js North = SUMO angle 0), and scale to target length.
 */
async function loadGlbAsInstanced(
  url,
  targetLength,
  maxCount,
  flip180 = true,
  targetWidth = null,
  targetHeight = null,
  tintHex = null
) {
  const gltf = await gltfLoader.loadAsync(url);
  gltf.scene.updateMatrixWorld(true);

  const geoms = [];
  let sharedMat = null;

  gltf.scene.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    let g = obj.geometry.clone();
    g.applyMatrix4(obj.matrixWorld);
    if (g.index) g = g.toNonIndexed();
    for (const key of Object.keys(g.attributes)) {
      if (key !== "position" && key !== "normal" && key !== "uv") {
        g.deleteAttribute(key);
      }
    }
    if (!g.attributes.normal) g.computeVertexNormals();
    if (!g.attributes.uv) {
      const cnt = g.attributes.position.count;
      g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(cnt * 2), 2));
    }
    geoms.push(g);
    if (!sharedMat && obj.material) {
      sharedMat = Array.isArray(obj.material) ? obj.material[0].clone() : obj.material.clone();
    }
  });

  if (!geoms.length) throw new Error(`No mesh found in ${url}`);
  const merged = mergeGeometries(geoms, false);
  for (const g of geoms) g.dispose();

  if (flip180) {
    merged.rotateY(Math.PI);
  }
  merged.computeBoundingBox();
  const bb = merged.boundingBox;
  const cx = (bb.min.x + bb.max.x) * 0.5;
  const cz = (bb.min.z + bb.max.z) * 0.5;
  const minY = bb.min.y;
  merged.translate(-cx, -minY, -cz);

  const curW = Math.max(0.01, bb.max.x - bb.min.x);
  const curH = Math.max(0.01, bb.max.y - bb.min.y);
  const curL = Math.max(0.01, bb.max.z - bb.min.z);
  const sz = targetLength / curL;
  const sx = targetWidth ? targetWidth / curW : sz;
  const sy = targetHeight ? targetHeight / curH : sz;
  merged.scale(sx, sy, sz);
  merged.computeBoundingBox();

  const mat = sharedMat || new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.45 });
  if (tintHex !== null && mat.color) {
    mat.color.setHex(tintHex);
  }
  mat.roughness = Math.min(0.65, mat.roughness ?? 0.5);

  const inst = new THREE.InstancedMesh(merged, mat, maxCount);
  inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  inst.castShadow = true;
  inst.receiveShadow = true;
  inst.count = 0;
  inst.frustumCulled = false;
  scene.add(inst);

  return { mesh: inst, length: targetLength, maxCount };
}

/**
 * Build a detailed multi-part 3D Vietnamese motorbike + seated rider with helmet using
 * vertex colors in ONE merged BufferGeometry (faces -Z, wheels resting flush on y=0, length ~2.0m).
 */
function buildVietnameseMotorbikeInstanced(maxCount) {
  const parts = [];

  function addPart(geom, hexColor, tx, ty, tz, rx = 0, ry = 0, rz = 0) {
    let g = geom.index ? geom.toNonIndexed() : geom.clone();
    if (rx) g.rotateX(rx);
    if (ry) g.rotateY(ry);
    if (rz) g.rotateZ(rz);
    g.translate(tx, ty, tz);
    // Keep only position + normal, add vertex color
    for (const k of Object.keys(g.attributes)) {
      if (k !== "position" && k !== "normal") g.deleteAttribute(k);
    }
    if (!g.attributes.normal) g.computeVertexNormals();
    const c = new THREE.Color(hexColor);
    const n = g.attributes.position.count;
    const cols = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      cols[i * 3] = c.r;
      cols[i * 3 + 1] = c.g;
      cols[i * 3 + 2] = c.b;
    }
    g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    parts.push(g);
  }

  // Front & rear tires (radius 0.30m, thickness 0.14m)
  addPart(new THREE.CylinderGeometry(0.30, 0.30, 0.15, 10), 0x1e293b, 0, 0.30, -0.68, 0, 0, Math.PI / 2);
  addPart(new THREE.CylinderGeometry(0.30, 0.30, 0.15, 10), 0x1e293b, 0, 0.30, 0.65, 0, 0, Math.PI / 2);
  // Silver wheel hubs
  addPart(new THREE.CylinderGeometry(0.16, 0.16, 0.17, 8), 0xcbd5e1, 0, 0.30, -0.68, 0, 0, Math.PI / 2);
  addPart(new THREE.CylinderGeometry(0.16, 0.16, 0.17, 8), 0xcbd5e1, 0, 0.30, 0.65, 0, 0, Math.PI / 2);

  // Scooter/underbone body chassis & front apron (white-tinted so instance color tints cleanly!)
  addPart(new THREE.BoxGeometry(0.42, 0.36, 1.32), 0xffffff, 0, 0.56, 0.05);
  // Sloped front leg-shield (yếm xe)
  addPart(new THREE.BoxGeometry(0.50, 0.64, 0.24), 0xf8fafc, 0, 0.72, -0.52, -0.22, 0, 0);
  // Black seat
  addPart(new THREE.BoxGeometry(0.38, 0.14, 0.78), 0x1f2937, 0, 0.80, 0.22);
  // Handlebars + headlight
  addPart(new THREE.BoxGeometry(0.76, 0.07, 0.08), 0x334155, 0, 1.04, -0.46);
  addPart(new THREE.BoxGeometry(0.20, 0.14, 0.12), 0xfef08a, 0, 0.98, -0.60);
  // Taillight
  addPart(new THREE.BoxGeometry(0.22, 0.11, 0.08), 0xef4444, 0, 0.74, 0.72);
  // Exhaust pipe
  addPart(new THREE.CylinderGeometry(0.06, 0.07, 0.65, 6), 0x64748b, 0.24, 0.36, 0.42, Math.PI / 2, 0, 0);

  // Seated Rider (dark jeans + colored jacket + helmet)
  addPart(new THREE.BoxGeometry(0.38, 0.52, 0.28), 0xdbeafe, 0, 1.14, 0.12, 0.15, 0, 0); // jacket torso
  addPart(new THREE.BoxGeometry(0.32, 0.36, 0.26), 0x334155, 0, 0.78, -0.05); // legs
  addPart(new THREE.SphereGeometry(0.18, 10, 8), 0xf1f5f9, 0, 1.54, 0.08); // helmet

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.12,
  });

  const inst = new THREE.InstancedMesh(merged, mat, maxCount);
  inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  inst.castShadow = true;
  inst.receiveShadow = true;
  inst.count = 0;
  inst.frustumCulled = false;
  scene.add(inst);

  return { mesh: inst, length: 1.95, maxCount };
}

// Vehicle model registries (populated asynchronously in init())
let motoPool = null;
let carGroundPools = []; // Diverse real CC0 GLBs: sedan, hatchback, suv, taxi, van, suv-luxury, delivery, truck, police
let carVd2Pools = [];    // Elevated VĐ2 real CC0 GLBs
let busPool = null;      // Real CC0 urban bus
let trainLocoPool = null;
let trainCoachPool = null;

// Realistic Hanoi motorbike color tints (Applied via InstancedMesh.setColorAt)
const MOTO_COLORS = [
  new THREE.Color(0x38bdf8), // Wave blue
  new THREE.Color(0xf87171), // Honda red
  new THREE.Color(0xe2e8f0), // Pearl white
  new THREE.Color(0x94a3b8), // Metallic silver
  new THREE.Color(0x60a5fa), // Deep blue
  new THREE.Color(0xfbbf24), // Yellow/Grab accent
  new THREE.Color(0x4ade80), // Green jacket
];

/**
 * Build an authentic Hanoi Transerco urban bus (10.5m x 2.5m x 3.15m) with 4 tires,
 * yellow-red livery, panoramic dark tinted windows, roof AC pods, headlights & taillights.
 */
function buildHanoiBusInstanced(maxCount) {
  const parts = [];
  function addPart(geom, hexColor, tx, ty, tz, rx = 0, ry = 0, rz = 0) {
    let g = geom.index ? geom.toNonIndexed() : geom.clone();
    if (rx) g.rotateX(rx);
    if (ry) g.rotateY(ry);
    if (rz) g.rotateZ(rz);
    g.translate(tx, ty, tz);
    for (const k of Object.keys(g.attributes)) {
      if (k !== "position" && k !== "normal") g.deleteAttribute(k);
    }
    if (!g.attributes.normal) g.computeVertexNormals();
    const c = new THREE.Color(hexColor);
    const n = g.attributes.position.count;
    const cols = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      cols[i * 3] = c.r;
      cols[i * 3 + 1] = c.g;
      cols[i * 3 + 2] = c.b;
    }
    g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    parts.push(g);
  }

  // 4 Tires (radius 0.50m, width 0.32m) + silver rims
  for (const sx of [-1.14, 1.14]) {
    for (const sz of [-3.15, 2.95]) {
      addPart(new THREE.CylinderGeometry(0.50, 0.50, 0.30, 12), 0x1e293b, sx, 0.50, sz, 0, 0, Math.PI / 2);
      addPart(new THREE.CylinderGeometry(0.26, 0.26, 0.32, 10), 0xcbd5e1, sx, 0.50, sz, 0, 0, Math.PI / 2);
    }
  }
  // Lower Hanoi Transerco red-orange skirt + bumpers
  addPart(new THREE.BoxGeometry(2.48, 0.72, 10.4), 0xdc2626, 0, 0.86, 0);
  addPart(new THREE.BoxGeometry(2.52, 0.30, 0.45), 0x334155, 0, 0.62, -5.08);
  addPart(new THREE.BoxGeometry(2.52, 0.30, 0.45), 0x334155, 0, 0.62, 5.08);
  // Main bright yellow body
  addPart(new THREE.BoxGeometry(2.48, 1.72, 10.35), 0xfacc15, 0, 2.08, 0);
  // Panoramic tinted glass band (front windshield + sides + rear)
  addPart(new THREE.BoxGeometry(2.52, 0.96, 9.6), 0x1e293b, 0, 2.16, 0.1);
  addPart(new THREE.BoxGeometry(2.26, 1.18, 0.16), 0x0f172a, 0, 2.08, -5.16);
  // White roof + 2 roof AC pods
  addPart(new THREE.BoxGeometry(2.40, 0.14, 10.1), 0xf8fafc, 0, 2.98, 0);
  addPart(new THREE.BoxGeometry(1.55, 0.26, 2.1), 0xe2e8f0, 0, 3.16, -0.8);
  addPart(new THREE.BoxGeometry(1.45, 0.22, 1.6), 0xe2e8f0, 0, 3.14, 2.2);
  // Front headlights & destination LED board
  addPart(new THREE.BoxGeometry(0.36, 0.18, 0.10), 0xfef08a, -0.86, 0.96, -5.20);
  addPart(new THREE.BoxGeometry(0.36, 0.18, 0.10), 0xfef08a, 0.86, 0.96, -5.20);
  addPart(new THREE.BoxGeometry(1.20, 0.22, 0.08), 0xf97316, 0, 2.74, -5.19);
  // Rear taillights
  addPart(new THREE.BoxGeometry(0.34, 0.28, 0.10), 0xef4444, -0.92, 1.05, 5.20);
  addPart(new THREE.BoxGeometry(0.34, 0.28, 0.10), 0xef4444, 0.92, 1.05, 5.20);

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();

  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.42, metalness: 0.12 });
  const inst = new THREE.InstancedMesh(merged, mat, maxCount);
  inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  inst.castShadow = true;
  inst.receiveShadow = true;
  inst.count = 0;
  inst.frustumCulled = false;
  scene.add(inst);
  return { mesh: inst, length: 10.5, maxCount };
}

async function loadAllVehicleModels() {
  // 1. Detailed Vietnamese Motorbike + Rider & Authentic Hanoi Transerco Urban Bus (sized for 5-node network)
  motoPool = buildVietnameseMotorbikeInstanced(1600);
  busPool = buildHanoiBusInstanced(220);

  // 2. Load 12 real CC0 GLB models in parallel (100% offline from ./models/)
  const [
    sedan,
    sedanSports,
    hatchback,
    suv,
    suvLuxury,
    taxi,
    van,
    delivery,
    truck,
    police,
    trainLoco,
    trainCoach,
  ] = await Promise.all([
    loadGlbAsInstanced("./models/sedan.glb", 4.50, 260, true, 1.80, 1.48),
    loadGlbAsInstanced("./models/sedan-sports.glb", 4.50, 180, true, 1.82, 1.38),
    loadGlbAsInstanced("./models/hatchback.glb", 4.15, 180, true, 1.76, 1.48),
    loadGlbAsInstanced("./models/suv.glb", 4.70, 220, true, 1.90, 1.70),
    loadGlbAsInstanced("./models/suv-luxury.glb", 4.85, 180, true, 1.94, 1.74),
    loadGlbAsInstanced("./models/taxi.glb", 4.50, 160, true, 1.78, 1.52),
    loadGlbAsInstanced("./models/van.glb", 5.10, 120, true, 2.00, 2.15),
    loadGlbAsInstanced("./models/delivery.glb", 5.90, 100, true, 2.15, 2.80),
    loadGlbAsInstanced("./models/truck.glb", 5.80, 90, true, 2.15, 2.55),
    loadGlbAsInstanced("./models/police.glb", 4.60, 40, true, 1.82, 1.55),
    // Exact 1:1 railway proportions: 3.0m wide x 4.0m tall x 16.5m loco + 15.2m passenger coaches
    loadGlbAsInstanced("./models/train-loco.glb", 16.5, 8, true, 3.0, 4.0),
    loadGlbAsInstanced("./models/train-coach.glb", 15.2, 48, true, 2.95, 3.85),
  ]);

  carGroundPools = [
    sedan, suv, hatchback, taxi, sedanSports, suvLuxury, van,
    sedan, suv, delivery, taxi, truck, hatchback, police,
  ];
  carVd2Pools = [
    sedan, suvLuxury, sedanSports, suv, hatchback, taxi, van, delivery,
  ];
  trainLocoPool = trainLoco;
  trainCoachPool = trainCoach;

  allGlbPools = Array.from(new Set([
    ...carGroundPools,
    ...carVd2Pools,
    busPool,
    trainLocoPool,
    trainCoachPool,
  ]));
}

let allGlbPools = [];

// ---- 4. Replay State & Smooth 60 FPS Interpolation ----
let replayData = null;
let frameMaps = [];
let simTime = 100.0;
let isPlaying = true;
let playSpeed = 1.0;

const dummy = new THREE.Object3D();

function lerpAngleDeg(a, b, t) {
  let diff = ((b - a + 540) % 360) - 180;
  return a + diff * t;
}

function updateVehiclesAtTime(t) {
  if (!replayData || replayData.frames.length < 2 || !motoPool) return;
  const f0Idx = Math.max(0, Math.min(replayData.frames.length - 2, Math.floor(t - replayData.startTime)));
  const f1Idx = f0Idx + 1;
  const alpha = Math.max(0, Math.min(1, t - replayData.frames[f0Idx].t));

  const map0 = frameMaps[f0Idx];
  const map1 = frameMaps[f1Idx];

  // Reset instance counters
  let cMoto = 0, cCarTotal = 0, cBus = 0, cTrain = 0;
  const poolCounts = new Map();
  for (const p of allGlbPools) poolCounts.set(p, 0);

  for (const [vid, v0] of map0.entries()) {
    const typeIdx = v0[0];
    let x = v0[1], y = v0[2], z = v0[3], ang = v0[4];
    const v1 = map1.get(vid);
    if (v1) {
      x += (v1[1] - x) * alpha;
      y += (v1[2] - y) * alpha;
      z += (v1[3] - z) * alpha;
      ang = lerpAngleDeg(ang, v1[4], alpha);
    }

    const rad = (ang * Math.PI) / 180.0;
    const sinA = Math.sin(rad);
    const cosA = Math.cos(rad);
    const rotY = -rad;
    const yRoad = z + 0.14;

    if (typeIdx === 0) {
      if (cMoto < motoPool.maxCount) {
        const cx = x - 0.95 * sinA;
        const cy = y - 0.95 * cosA;
        dummy.position.set(cx, yRoad, -cy);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        motoPool.mesh.setMatrixAt(cMoto, dummy.matrix);
        motoPool.mesh.setColorAt(cMoto, MOTO_COLORS[vid % MOTO_COLORS.length]);
        cMoto++;
      }
    } else if (typeIdx === 1 || typeIdx === 2) {
      const list = typeIdx === 2 ? carVd2Pools : carGroundPools;
      const pool = list[vid % list.length];
      const idx = poolCounts.get(pool);
      if (idx < pool.maxCount) {
        const halfL = pool.length * 0.5;
        const cx = x - halfL * sinA;
        const cy = y - halfL * cosA;
        dummy.position.set(cx, yRoad, -cy);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        pool.mesh.setMatrixAt(idx, dummy.matrix);
        poolCounts.set(pool, idx + 1);
        cCarTotal++;
      }
    } else if (typeIdx === 3) {
      const idx = poolCounts.get(busPool);
      if (idx < busPool.maxCount) {
        const halfL = busPool.length * 0.5;
        const cx = x - halfL * sinA;
        const cy = y - halfL * cosA;
        dummy.position.set(cx, yRoad, -cy);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        busPool.mesh.setMatrixAt(idx, dummy.matrix);
        poolCounts.set(busPool, idx + 1);
        cBus++;
      }
    } else if (typeIdx === 4) {
      // Multi-car Thống Nhất Train: 1 Diesel Locomotive + 6 Coupled Passenger Coaches!
      const locoIdx = poolCounts.get(trainLocoPool);
      if (locoIdx < trainLocoPool.maxCount) {
        const lx = x - 8.2 * sinA;
        const ly = y - 8.2 * cosA;
        dummy.position.set(lx, z + 0.22, -ly);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        trainLocoPool.mesh.setMatrixAt(locoIdx, dummy.matrix);
        poolCounts.set(trainLocoPool, locoIdx + 1);
        cTrain++;

        for (let k = 0; k < 6; k++) {
          const cIdx = poolCounts.get(trainCoachPool);
          if (cIdx >= trainCoachPool.maxCount) break;
          const distBack = 24.4 + k * 15.8;
          const kx = x - distBack * sinA;
          const ky = y - distBack * cosA;
          dummy.position.set(kx, z + 0.22, -ky);
          dummy.rotation.set(0, rotY, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          trainCoachPool.mesh.setMatrixAt(cIdx, dummy.matrix);
          poolCounts.set(trainCoachPool, cIdx + 1);
        }
      }
    }
  }

  motoPool.mesh.count = cMoto;
  motoPool.mesh.instanceMatrix.needsUpdate = true;
  if (motoPool.mesh.instanceColor) motoPool.mesh.instanceColor.needsUpdate = true;

  for (const [pool, cnt] of poolCounts.entries()) {
    pool.mesh.count = cnt;
    pool.mesh.instanceMatrix.needsUpdate = true;
  }

  document.getElementById("cnt-moto").textContent = String(cMoto);
  document.getElementById("cnt-car").textContent = String(cCarTotal);
  document.getElementById("cnt-bus").textContent = String(cBus);
  document.getElementById("cnt-train").textContent = String(cTrain);
}

// ---- 5. Live 160s TLS Poles & HUD ----
const tlsLabelEl = document.getElementById("tls-label");
const tlsSubEl = document.getElementById("tls-sub");
const tlsDotEl = document.getElementById("tls-dot");

function updateSignalsAtTime(t) {
  if (!tlsPhases.length) return;
  let rem = ((t % tlsCycle) + tlsCycle) % tlsCycle;
  let active = tlsPhases[0];
  let phaseRem = active.dur;
  for (const ph of tlsPhases) {
    if (rem < ph.dur) {
      active = ph;
      phaseRem = ph.dur - rem;
      break;
    }
    rem -= ph.dur;
  }

  tlsLabelEl.textContent = active.label;
  tlsSubEl.textContent = `Chu kỳ ${Math.round(tlsCycle)}s • Còn ${Math.ceil(phaseRem)}s`;

  const code = active.code;
  const dotColor = code === "CLEAR" ? "#ef4444" : code.includes("FLUSH") ? "#fbbf24" : "#22c55e";
  tlsDotEl.style.background = dotColor;
  tlsDotEl.style.boxShadow = `0 0 8px ${dotColor}`;

  for (const lamp of signalLamps) {
    let hex = 0xef4444;
    if (lamp.group === "EW") {
      if (code === "EW_STRAIGHT" || code === "EW_LEFT") hex = 0x22c55e;
      else if (code === "EW_FLUSH") hex = 0xfbbf24;
    } else if (lamp.group === "NS") {
      if (code === "NS_STRAIGHT" || code === "NS_LEFT") hex = 0x22c55e;
      else if (code === "NS_FLUSH") hex = 0xfbbf24;
    }
    lamp.mat.color.setHex(hex);
    lamp.mat.emissive.setHex(hex);
  }
}

// ---- 6. Camera Presets & UI (Dynamic 5-Intersection Anchors) ----
const CAMERA_PRESETS = {
  ngatuvong: { pos: [-185, 130, 195], target: [0, 7, 0] },
  truongchinh: { pos: [-1490, 145, -165], target: [-1315, 7, -330] },
  daila: { pos: [310, 125, 290], target: [465, 7, 130] },
  kimlien: { pos: [-220, 155, -880], target: [15, -2, -1095] },
  kimdong: { pos: [-230, 155, 1780], target: [15, -2, 1560] },
  underpass: { pos: [-56, 17, 52], target: [4, 3, -2] },
  topdown: { pos: [-320, 2450, 180], target: [-320, 0, 150] },
};

function updateCameraPresetsFromMeta(meta) {
  const anc = meta && meta.intersections;
  if (!anc) return;
  if (anc.truongchinh_ltt_ttt) {
    const [x, y] = anc.truongchinh_ltt_ttt;
    CAMERA_PRESETS.truongchinh = { pos: [x - 190, 145, -y + 185], target: [x, 7, -y] };
  }
  if (anc.daila_trandainghia) {
    const [x, y] = anc.daila_trandainghia;
    CAMERA_PRESETS.daila = { pos: [x - 170, 125, -y + 170], target: [x, 7, -y] };
  }
  if (anc.kimlien) {
    const [x, y] = anc.kimlien;
    CAMERA_PRESETS.kimlien = { pos: [x - 230, 155, -y + 215], target: [x, -2, -y] };
  }
  if (anc.kimdong) {
    const [x, y] = anc.kimdong;
    CAMERA_PRESETS.kimdong = { pos: [x - 240, 160, -y + 220], target: [x, -2, -y] };
  }
}

let isTunnelXray = false;
function setTunnelXray(enabled) {
  isTunnelXray = enabled;
  const chk = document.getElementById("chk-xray");
  if (chk) chk.checked = enabled;
  if (satMaterial) {
    satMaterial.opacity = enabled ? 0.25 : 1.0;
    satMaterial.depthWrite = !enabled;
    satMaterial.needsUpdate = true;
  }
  surfaceGroundMat.opacity = enabled ? 0.18 : 1.0;
  surfaceGroundMat.depthWrite = !enabled;
  surfaceGroundMat.needsUpdate = true;
  grpRoads.traverse((obj) => {
    if (obj.isMesh && obj.material && obj.material !== satMaterial) {
      obj.material.transparent = enabled;
      obj.material.opacity = enabled ? 0.45 : 1.0;
      obj.material.needsUpdate = true;
    }
  });
}

let camAnim = null;

function flyToPreset(key) {
  const p = CAMERA_PRESETS[key];
  if (!p) return;
  document.querySelectorAll(".cam-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.cam === key);
  });
  camAnim = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...p.pos),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(...p.target),
    t: 0,
    dur: 0.75,
  };
}

controls.addEventListener("start", () => {
  camAnim = null;
});

const btnPlay = document.getElementById("btn-play");
const timeSlider = document.getElementById("time-slider");
const timeReadout = document.getElementById("time-readout");
const fpsReadout = document.getElementById("fps-readout");

function setPlaying(val) {
  isPlaying = val;
  btnPlay.textContent = isPlaying ? "Tạm dừng" : "Tiếp tục";
}

btnPlay.addEventListener("click", () => setPlaying(!isPlaying));

document.querySelectorAll(".spd-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    playSpeed = parseFloat(btn.dataset.spd);
    document.querySelectorAll(".spd-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });
});

timeSlider.addEventListener("input", () => {
  simTime = parseFloat(timeSlider.value);
  updateVehiclesAtTime(simTime);
  updateSignalsAtTime(simTime);
  timeReadout.textContent = `t = ${simTime.toFixed(1)}s`;
});

document.querySelectorAll(".cam-btn").forEach((btn) => {
  btn.addEventListener("click", () => flyToPreset(btn.dataset.cam));
});

document.getElementById("chk-sat").addEventListener("change", (e) => {
  grpSatellite.visible = e.target.checked;
});
document.getElementById("chk-xray").addEventListener("change", (e) => {
  setTunnelXray(e.target.checked);
});
document.getElementById("chk-bldg").addEventListener("change", (e) => {
  grpBuildings.visible = e.target.checked;
});
document.getElementById("chk-piers").addEventListener("change", (e) => {
  grpPiers.visible = e.target.checked;
});
document.getElementById("chk-tls").addEventListener("change", (e) => {
  grpSignals.visible = e.target.checked;
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") {
    e.preventDefault();
    setPlaying(!isPlaying);
  } else if (e.key === "1") flyToPreset("ngatuvong");
  else if (e.key === "2") flyToPreset("truongchinh");
  else if (e.key === "3") flyToPreset("daila");
  else if (e.key === "4") flyToPreset("kimlien");
  else if (e.key === "5") flyToPreset("kimdong");
  else if (e.key === "6") flyToPreset("underpass");
  else if (e.key === "7") flyToPreset("topdown");
  else if (e.key.toLowerCase() === "x") setTunnelXray(!isTunnelXray);
  else if (e.key.toLowerCase() === "r") flyToPreset("ngatuvong");
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Optional URL hash camera preset for reproducible captures (e.g. #underpass)
function applyHashPreset() {
  const h = window.location.hash.replace("#", "").trim();
  if (h && CAMERA_PRESETS[h]) {
    const p = CAMERA_PRESETS[h];
    camera.position.set(...p.pos);
    controls.target.set(...p.target);
    controls.update();
    document.querySelectorAll(".cam-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cam === h);
    });
  }
}

// ---- 7. Init & Animation Loop ----
async function init() {
  try {
    overlayMsg.textContent = "Đang nạp mô hình 3D phương tiện CC0 (.glb), 4.700+ tòa nhà và quỹ đạo SUMO 5 nút giao...";
    const [staticResp, replayResp] = await Promise.all([
      fetch("data/scene_static.json"),
      fetch("data/traffic_replay.json"),
    ]);
    if (!staticResp.ok || !replayResp.ok) {
      throw new Error("Không tìm thấy dữ liệu JSON. Hãy chạy python extension_ngatuvong/export_viewer_data.py trước.");
    }
    const [staticData, replay] = await Promise.all([staticResp.json(), replayResp.json()]);

    updateCameraPresetsFromMeta(staticData.meta);
    buildStaticScene(staticData);
    await loadAllVehicleModels();

    replayData = replay;
    frameMaps = replay.frames.map((f) => {
      const m = new Map();
      for (const v of f.v) m.set(v[0], [v[1], v[2], v[3], v[4], v[5]]);
      return m;
    });

    simTime = replay.startTime;
    timeSlider.min = String(replay.startTime);
    timeSlider.max = String(replay.endTime - 1);
    timeSlider.value = String(simTime);
    applyHashPreset();
    updateVehiclesAtTime(simTime);
    updateSignalsAtTime(simTime);

    overlay.classList.add("hidden");
  } catch (err) {
    overlaySpinner.style.display = "none";
    overlayTitle.textContent = "Lỗi nạp mô hình 3D phương tiện";
    overlayMsg.textContent = String(err.message || err);
    console.error(err);
  }
}

let prevNow = performance.now();
let fpsFrames = 0;
let fpsAccum = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (now - prevNow) / 1000);
  prevNow = now;

  if (camAnim) {
    camAnim.t += dt / camAnim.dur;
    const u = Math.min(1, camAnim.t);
    const ease = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (u >= 1) camAnim = null;
  }

  if (isPlaying && replayData && replayData.frames.length > 1) {
    simTime += dt * playSpeed;
    const maxT = replayData.endTime - 1.05;
    if (simTime >= maxT) simTime = replayData.startTime;
    timeSlider.value = simTime.toFixed(1);
    timeReadout.textContent = `t = ${simTime.toFixed(1)}s`;
    updateVehiclesAtTime(simTime);
    updateSignalsAtTime(simTime);
  }

  controls.update();
  renderer.render(scene, camera);

  fpsFrames++;
  fpsAccum += dt;
  if (fpsAccum >= 0.5) {
    fpsReadout.textContent = `${Math.round(fpsFrames / fpsAccum)} FPS`;
    fpsFrames = 0;
    fpsAccum = 0;
  }
}

init();
requestAnimationFrame(animate);
