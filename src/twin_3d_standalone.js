import * as THREE from "./vendor/three/three.module.js";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { GLTFLoader } from "./vendor/three/GLTFLoader.js";
import { embeddedTwinAssets } from "./twin_3d_embedded_assets.js";

const fallbackState = {
  frame_id: 1,
  source_type: "standalone_preview",
  decision: "execute_compensation",
  fsm_state: "NORMAL",
  Q: 0.993,
  dx_mm: 0.68,
  dy_mm: -2.91,
  dtheta_deg: -1.875,
  command_applied: {
    dx_command_mm: -0.613,
    dy_command_mm: 2.5,
    dtheta_command_deg: 1.826,
  },
  residual_before_mm: 2.983,
  residual_after_mm: 0.411,
  compensation_executed: true,
  plant_mode: "realistic",
};

const state = fallbackState;
const assets = embeddedTwinAssets;

const decisionText = {
  execute_compensation: "执行补偿",
  slowdown_recapture: "减速重拍",
  alarm_no_compensation: "禁止补偿",
  alarm_loading_anomaly: "上料异常报警",
  alarm_rotation_anomaly: "旋转异常报警",
};

const fsmText = {
  NORMAL: "正常",
  RECOVERING: "恢复中",
  RECATURE_REQUIRED: "需要重拍",
  ALARM_LOCKED: "报警锁定",
  MANUAL_CHECK_REQUIRED: "人工复核",
};

const canvas = document.getElementById("canvas");
const panelText = document.getElementById("panelText");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(canvas.clientWidth || 960, canvas.clientHeight || 420, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#f7fbff");

const camera = new THREE.PerspectiveCamera(42, (canvas.clientWidth || 960) / Math.max(canvas.clientHeight || 420, 1), 0.1, 1000);
camera.position.set(11, 9, 13);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.4, 0);
controls.enableDamping = true;
controls.minDistance = 8;
controls.maxDistance = 28;

scene.add(new THREE.AmbientLight("#ffffff", 1.35));
const dirLight = new THREE.DirectionalLight("#ffffff", 1.15);
dirLight.position.set(10, 15, 8);
scene.add(dirLight);
const fillLight = new THREE.DirectionalLight("#dbeafe", 0.75);
fillLight.position.set(-8, 10, -6);
scene.add(fillLight);

const grid = new THREE.GridHelper(24, 24, "#b7c5e8", "#dbe6ff");
grid.position.y = 0;
scene.add(grid);

const basePlate = new THREE.Mesh(
  new THREE.BoxGeometry(9.5, 0.5, 6.2),
  new THREE.MeshStandardMaterial({ color: "#dbe4f0", metalness: 0.15, roughness: 0.72 })
);
basePlate.position.set(0, 0.25, 0);
scene.add(basePlate);

const workpiece = new THREE.Mesh(
  new THREE.BoxGeometry(2.0, 0.12, 2.0),
  new THREE.MeshStandardMaterial({ color: "#6cc24a", metalness: 0.1, roughness: 0.85 })
);
workpiece.position.set(1.9, 0.63, 0.8);
scene.add(workpiece);

const nominalWorkpiece = new THREE.Mesh(
  new THREE.BoxGeometry(2.0, 0.04, 2.0),
  new THREE.MeshStandardMaterial({ color: "#94a3b8", transparent: true, opacity: 0.32 })
);
nominalWorkpiece.position.set(1.9, 0.61, 0.8);
scene.add(nominalWorkpiece);

const markBoard = new THREE.Mesh(
  new THREE.BoxGeometry(2.3, 0.08, 1.8),
  new THREE.MeshStandardMaterial({ color: "#f2cc60", metalness: 0.08, roughness: 0.88 })
);
markBoard.position.set(-1.8, 0.61, 0.8);
scene.add(markBoard);

const statusTower = new THREE.Group();
const towerStem = new THREE.Mesh(
  new THREE.CylinderGeometry(0.08, 0.08, 1.3, 18),
  new THREE.MeshStandardMaterial({ color: "#7b879a", metalness: 0.35, roughness: 0.5 })
);
towerStem.position.y = 0.65;
statusTower.add(towerStem);

const towerLamp = new THREE.Mesh(
  new THREE.SphereGeometry(0.22, 24, 18),
  new THREE.MeshStandardMaterial({ color: "#9ca3af", emissive: "#3f3f46", emissiveIntensity: 0.25 })
);
towerLamp.position.y = 1.46;
statusTower.add(towerLamp);
statusTower.position.set(3.6, 0.2, -2.0);
scene.add(statusTower);

const beforeArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(1.9, 0.9, 0.8), 0.1, 0xef4444, 0.24, 0.12);
scene.add(beforeArrow);
const commandArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(1.9, 1.15, 0.8), 0.1, 0x2563eb, 0.24, 0.12);
scene.add(commandArrow);

const loader = new GLTFLoader();
const dynamicObjects = {};

function decisionColor(frameState) {
  if (String(frameState.fsm_state) === "RECOVERING") return new THREE.Color("#34b8ff");
  if (String(frameState.decision).startsWith("alarm")) return new THREE.Color("#e9332b");
  if (String(frameState.decision) === "slowdown_recapture") return new THREE.Color("#f4c542");
  return new THREE.Color("#19a751");
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

async function loadModel(assetKey, options) {
  const url = assets[assetKey];
  if (!url) return;
  const gltf = await loader.loadAsync(url);
  const root = gltf.scene;
  root.position.copy(options.position || new THREE.Vector3());
  root.rotation.set(
    options.rotation?.x || 0,
    options.rotation?.y || 0,
    options.rotation?.z || 0
  );
  const scale = options.scale || 1;
  root.scale.set(scale, scale, scale);
  scene.add(root);
  dynamicObjects[assetKey] = root;
}

function updateScene(frameState) {
  const dx = Number(frameState.dx_mm || 0);
  const dy = Number(frameState.dy_mm || 0);
  const dthetaDeg = Number(frameState.dtheta_deg || 0);
  const cmd = frameState.command_applied || {};
  const cmdDx = Number(cmd.dx_command_mm || 0);
  const cmdDy = Number(cmd.dy_command_mm || 0);
  const cmdTheta = Number(cmd.dtheta_command_deg || 0);
  const exec = Boolean(frameState.compensation_executed);

  workpiece.position.x = 1.9 + dx * 0.36;
  workpiece.position.z = 0.8 + dy * 0.36;
  workpiece.rotation.y = THREE.MathUtils.degToRad(dthetaDeg);

  beforeArrow.setDirection(new THREE.Vector3(clamp(dx, -2.5, 2.5) || 0.001, 0, clamp(dy, -2.5, 2.5) || 0.001).normalize());
  beforeArrow.setLength(Math.max(Math.hypot(dx, dy) * 0.35, 0.12), 0.22, 0.1);

  commandArrow.visible = exec;
  if (exec) {
    commandArrow.setDirection(new THREE.Vector3(clamp(cmdDx, -2.5, 2.5) || 0.001, 0, clamp(cmdDy, -2.5, 2.5) || 0.001).normalize());
    commandArrow.setLength(Math.max(Math.hypot(cmdDx, cmdDy) * 0.35, 0.12), 0.22, 0.1);
  }

  const lampColor = decisionColor(frameState);
  towerLamp.material.color = lampColor;
  towerLamp.material.emissive = lampColor.clone();
  towerLamp.material.emissiveIntensity = 0.75;

  if (dynamicObjects.gantry_xy) {
    dynamicObjects.gantry_xy.position.x = cmdDx * 0.32;
    dynamicObjects.gantry_xy.position.z = cmdDy * 0.32;
    dynamicObjects.gantry_xy.rotation.y = THREE.MathUtils.degToRad(cmdTheta * 0.3);
  }

  if (dynamicObjects.top_camera) {
    dynamicObjects.top_camera.position.x = workpiece.position.x * 0.22;
    dynamicObjects.top_camera.position.z = workpiece.position.z * 0.22;
  }

  panelText.textContent =
    `帧号 ${frameState.frame_id ?? "-"} | ${decisionText[frameState.decision] || frameState.decision || "-"}\n` +
    `状态机 ${fsmText[frameState.fsm_state] || frameState.fsm_state || "-"} | Q=${Number(frameState.Q || 0).toFixed(3)}\n` +
    `数据源 ${frameState.source_type || "-"} | Plant=${frameState.plant_mode || "-"}`;

  document.getElementById("badgePose").innerHTML =
    `<strong>当前偏差</strong><br>ΔX=${dx.toFixed(3)} mm | ΔY=${dy.toFixed(3)} mm | Δθ=${dthetaDeg.toFixed(3)}°`;
  document.getElementById("badgeCommand").innerHTML =
    `<strong>补偿指令</strong><br>dx=${cmdDx.toFixed(3)} | dy=${cmdDy.toFixed(3)} | dθ=${cmdTheta.toFixed(3)}°`;
  document.getElementById("badgePlant").innerHTML =
    `<strong>残差/执行器</strong><br>前=${Number(frameState.residual_before_mm || 0).toFixed(3)} mm | 后=${frameState.residual_after_mm == null ? "未执行" : Number(frameState.residual_after_mm).toFixed(3) + " mm"}`;
}

function resize() {
  const width = canvas.clientWidth || 960;
  const height = canvas.clientHeight || 420;
  renderer.setSize(width, height, false);
  camera.aspect = width / Math.max(height, 1);
  camera.updateProjectionMatrix();
}

window.addEventListener("resize", resize);

try {
  panelText.textContent = "正在加载本地 3D 组件模型...";
  await loadModel("gantry_xy", {
    position: new THREE.Vector3(0, 0.52, 0),
    rotation: { x: 0, y: Math.PI, z: 0 },
    scale: 0.013,
  });
  await loadModel("top_camera", {
    position: new THREE.Vector3(-0.4, 1.75, 0.25),
    rotation: { x: -Math.PI / 2, y: 0, z: 0 },
    scale: 0.0085,
  });
  updateScene(state);
} catch (error) {
  console.error(error);
  panelText.textContent = `3D 视图加载失败：${error?.message || error}`;
}

resize();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

animate();
